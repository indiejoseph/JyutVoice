"""Features for S1 from rows that have only audio: JyutVoice dataset parquet rows (16 kHz FLAC bytes, columns id / source / duration / lang / audio) -> parts of the S1 cache
(scripts/precompute_s1_cache.py), the same recipe as the training shards (`scripts/prepare_dataset2.py`): 16 kHz audio -> CAMPPlus x-vector (`get_spk_embedding`), S3 tokens ->
CosyVoice2 flow encoder -> `decoder_h` (`extract_speech_token`, `get_decoder_hidden_state`, jyutvoice/utils/flow_features.py); the mel (fmax 8 kHz, so a 16 kHz source loses nothing) is taken
from the 16 kHz audio resampled to 24 kHz. Clips over 30 s are cut (the tokenizer's limit) for every feature.

    JV_ROOT=<code tree> python scripts/featurize_s1_rows.py --parquet cv_yue.parquet --name cv --out s1_cache --workers 8 --device cuda
The parquet's row groups are the unit of work (one part per row group, `<name>_<group>`; a finished part is skipped on a rerun). One tokenizer / speaker session per worker (ONNX, 1 thread), one
flow encoder per worker on `--device`.

Other layouts (Genkai's speech-dataset-final: 111 shards of Ogg Opus bytes, `seg_id` / `audio` / `src` / `dur_s`): `--parquet 'dir/*.parquet' --id-col seg_id --source-col src --duration-col dur_s --lang yue
--select ids.txt` (one id per line: only those rows are decoded; groups without one are not even read for audio). Units are (file, row group) and parts are `<name>_<file>_<group>`. Several jobs can fill one `--out`
at once with `--claim-dir DIR` (a unit is taken by `mkdir`; a job that dies leaves its claims behind: `--clear-stale-claims` removes those without a part, only when no job is running). The audio
may be raw bytes or {"bytes": ...}. Opus is decoded by ffmpeg (stdin) when libsndfile cannot read the bytes.
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precompute_s1_cache as pc  # noqa: E402

MAX_S = 30


def _ffmpeg_16k(data):
    """Any container ffmpeg reads (Ogg Opus ...) -> 16 kHz mono float32; raises when ffmpeg is missing or cannot decode."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("libsndfile cannot read the audio and ffmpeg is not on PATH")
    out = subprocess.run([exe, "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], input=data, capture_output=True, check=True).stdout
    a = np.frombuffer(out, dtype=np.float32).copy()
    if len(a) == 0:
        raise RuntimeError("ffmpeg decoded no samples")
    return a


def decode_clip(data):
    """FLAC / WAV / Opus bytes -> (16 kHz float32, 24 kHz float32 resampled from the 16 kHz one), mono. libsndfile first, ffmpeg when it cannot read the bytes."""
    import librosa
    import soundfile as sf

    try:
        a, sr = sf.read(io.BytesIO(data), dtype="float32")
        a = a.mean(1) if a.ndim > 1 else a
        if sr != 16000:
            a = librosa.resample(a, orig_sr=sr, target_sr=16000)
    except Exception:  # e.g. Ogg Opus with a libsndfile built without libopus
        a = _ffmpeg_16k(data)
    a16 = np.ascontiguousarray(a, dtype=np.float32)
    return a16, np.ascontiguousarray(librosa.resample(a16, orig_sr=16000, target_sr=24000), dtype=np.float32)


def process_rows(rows, featurize, mel_fn, min_frames):
    """rows: dicts with id, audio {"bytes"}, source, duration, lang. `featurize(a16) -> (decoder_h (T, 80), spk (192,))`. Returns (cache rows for `pc.write_part`, number of rows that failed)."""
    out, errors = [], 0
    for r in rows:
        try:
            a16, a24 = decode_clip(r["audio"]["bytes"])
            a16, a24 = a16[: MAX_S * 16000], a24[: MAX_S * 24000]
            h, spk = featurize(a16)
            a = pc.row_to_arrays(dict(audio=a24, decoder_h=h, spk_emb=spk), min_frames, mel_fn)
        except Exception as e:  # a clip the tokenizer / speaker model rejects: counted, not fatal
            errors += 1
            print(f"skip {r.get('id')}: {type(e).__name__}: {e}", flush=True)
            continue
        if a is not None:
            a.update(id=r["id"], source=r.get("source"), duration=r.get("duration"), lang=r.get("lang"))
            out.append(a)
    return out, errors


def list_units(pattern):
    """(path, row group) for every row group of every file matching the glob (a plain path is one file), files sorted: the unit index is stable between jobs."""
    import glob

    import pyarrow.parquet as pq

    paths = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    return [(p, g) for p in paths for g in range(pq.ParquetFile(p).num_row_groups)]


def read_unit(path, group, id_col="id", audio_col="audio", source_col="source", duration_col="duration", lang=None, select=None):
    """Rows of one row group as dicts (id, audio {"bytes"}, source, duration, lang). With `select` (a set of ids) only those rows; when none is selected the audio column is never read."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    ids = pf.read_row_group(group, columns=[id_col]).column(id_col).to_pylist()
    keep = list(range(len(ids))) if select is None else [i for i, x in enumerate(ids) if x in select]
    if not keep:
        return []
    cols = [c for c in (id_col, audio_col, source_col, duration_col, "lang") if c in names]
    t = pf.read_row_group(group, columns=list(dict.fromkeys(cols))).take(keep).to_pylist()
    out = []
    for r in t:
        a = r[audio_col]
        out.append(dict(id=r[id_col], audio=a if isinstance(a, dict) else {"bytes": a}, source=r.get(source_col), duration=r.get(duration_col), lang=lang or r.get("lang")))
    return out


def claim(directory, unit):
    """True when this caller owns `unit` (an atomic mkdir in `directory`); False when another job took it. No directory: always True."""
    if directory is None:
        return True
    os.makedirs(directory, exist_ok=True)
    try:
        os.mkdir(os.path.join(directory, unit))
        return True
    except FileExistsError:
        return False


_W = {}


def _init(device, cfg=None):
    import torch

    from jyutvoice.utils import flow_features as ff

    torch.set_num_threads(1)
    pre = (cfg or {}).get("pretrained") or os.path.join(ROOT, "pretrained_models")
    _W.update(ff=ff, tok=ff.load_speech_tokenizer(os.path.join(pre, "speech_tokenizer_v2.onnx")), spk=ff.load_spk_embedding_model(os.path.join(pre, "campplus.onnx")),
              fe=ff.load_flow_encoder(os.path.join(pre, "flow_encoder.pt"), device), device=device, mel=pc._mel_fn(), cfg=cfg or {})


def _featurize(a16):
    ff = _W["ff"]
    spk = np.asarray(ff.get_spk_embedding(a16, _W["spk"]), dtype=np.float32)
    tok, tl = ff.extract_speech_token(a16, _W["tok"])
    h = ff.get_decoder_hidden_state(tok, tl, _W["fe"], _W["device"])[0].float().cpu().numpy()
    return h, spk


def _job(args):
    path, group, prefix, min_frames, eval_mod = args
    cfg = _W["cfg"]
    if os.path.exists(prefix + ".meta.npz"):
        return group, "skip", 0, 0, 0
    if not claim(cfg.get("claim_dir"), os.path.basename(prefix)):
        return group, "claimed", 0, 0, 0
    rows = read_unit(path, group, cfg.get("id_col", "id"), cfg.get("audio_col", "audio"), cfg.get("source_col", "source"), cfg.get("duration_col", "duration"), cfg.get("lang"), cfg.get("select"))
    if not rows:
        return group, "empty", 0, 0, 0
    out, errors = process_rows(rows, _featurize, _W["mel"], min_frames)
    pc.write_part(prefix, out, eval_mod)
    return group, "ok", len(rows), len(out), errors


def clear_stale_claims(claim_dir, out, name_prefix=None):
    """Remove the claim directories whose part was never written (a job that died). Only safe when no job is running. Returns how many were removed."""
    n = 0
    if not os.path.isdir(claim_dir):
        return 0
    for u in sorted(os.listdir(claim_dir)):
        if not os.path.exists(os.path.join(out, u + ".meta.npz")) and (name_prefix is None or u.startswith(name_prefix)):
            os.rmdir(os.path.join(claim_dir, u))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="a parquet file or a glob of them")
    ap.add_argument("--name", required=True, help="part prefix and the set's name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-frames", type=int, default=250)
    ap.add_argument("--eval-mod", type=int, default=50)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--source-col", default="source")
    ap.add_argument("--duration-col", default="duration")
    ap.add_argument("--lang", default=None, help="fixed language tag; default: the `lang` column")
    ap.add_argument("--pretrained", default=None, help="directory with speech_tokenizer_v2.onnx, campplus.onnx, flow_encoder.pt (default <code tree>/pretrained_models)")
    ap.add_argument("--select", default=None, help="text file, one id per line: only these rows are featurised")
    ap.add_argument("--claim-dir", default=None, help="share --out with other jobs: a unit is taken by mkdir in this directory")
    ap.add_argument("--clear-stale-claims", action="store_true", help="remove claims without a part (no job may be running), then exit")
    ap.add_argument("--no-summary", action="store_true", help="skip the final scan of the whole cache (when several jobs share --out)")
    ap.add_argument("--max-units", type=int, default=0, help="only the first N units (benchmark)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.clear_stale_claims:
        print("removed", clear_stale_claims(a.claim_dir, a.out, a.name), "stale claims")
        return
    units = list_units(a.parquet)
    files = sorted({p for p, _ in units})
    fidx = {p: i for i, p in enumerate(files)}
    multi = len(files) > 1
    if a.max_units:
        units = units[: a.max_units]
    jobs = [(p, g, os.path.join(a.out, f"{a.name}_{fidx[p]:03d}_{g:04d}" if multi else f"{a.name}_{g:04d}"), a.min_frames, a.eval_mod) for p, g in units]
    select = {x.strip() for x in open(a.select, encoding="utf-8") if x.strip()} if a.select else None
    cfg = dict(id_col=a.id_col, audio_col=a.audio_col, source_col=a.source_col, duration_col=a.duration_col, lang=a.lang, select=select, claim_dir=a.claim_dir, pretrained=a.pretrained)
    print(f"{len(jobs)} units ({len(files)} files), {a.workers} workers on {a.device}" + (f", {len(select)} ids selected" if select else ""), flush=True)
    t0, done, seen, kept, err = time.time(), 0, 0, 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.device, cfg)) as pool:
        for g, status, s, k, e in pool.imap_unordered(_job, jobs):
            done += 1; seen += s; kept += k; err += e
            if done % 5 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} units  kept {kept} of {seen} rows, {err} failed  {time.time() - t0:.0f} s", flush=True)
    if a.no_summary:
        return
    cache = pc.S1Cache(a.out)
    summary = dict(parts=len(cache.parts), clips=cache.n_clips, hours=round(cache.hours, 2), train=len(cache.train_idx), eval=len(cache.eval_idx), by_source={s: sum(1 for x in cache.source if x == s) for s in sorted(set(cache.source))})
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
