"""Stage S2 of docs/intmeanflow-decoder-plan.md, data side: the three speaker-normalised RELATIVE contour channels of every clip of an S1 cache, written next to the cache parts.

Per clip, on the mel grid (50 Hz, one value per cache frame):
  f0_rel     semitones relative to the clip's median voiced F0, clipped to +-12 st, 0 on unvoiced frames   (no absolute register: that stays with the x-vector)
  voiced     1 on voiced frames, 0 elsewhere
  energy_rel frame energy in dB relative to the median over the voiced frames, clipped to +-20 dB          (no voiced frames: relative to the speech frames' median)
F0 is pyworld DIO + StoneMask on the 24 kHz audio (`jyutvoice.prosody.heatmap.extract_f0`, fast enough for hundreds of hours on a CPU), tracked from half a frame in so that its frames sit on the mel's frame centres.

Output, in its own directory (NEVER in the cache directory: `S1Cache` reads every `*.meta.npz` there), per cache part `<name>`: `<name>.ctr.npy` ((frames, 3) float16, the same row layout as the part's
`<name>.mel.npy`: clips end to end, `lens` from the part's meta) and `<name>.ctr.meta.npz`
(per clip: ok, lens, voiced_frames, f0_median_hz, f0_sd_st, energy_sd_db). `lens` repeats the part's clip lengths (a check against the cache's meta); `ok` is 0 for a clip that could not be decoded (its rows are zeros and S2 must not draw it) and 1 otherwise; a clip with too few voiced
frames to have a pitch is ok but has voiced_frames < MIN_VOICED (its f0 / voiced channels are zeros, the energy channel is still real).

The audio of the Genkai parts comes from the parquet shards (`--parquet` glob). Clips are FOUND BY ID (the id columns of all shards are scanned once), not by the file / row-group position the part name encodes: the
dataset version in the glob may have been rewritten since the cache was built (final_v32 -> final_v33), as long as the ids and the audio are the same. An id that is not in the shards gets zeros and ok = 0:

    PYTHONPATH=<pylibs with pyworld> JV_ROOT=<code tree> python scripts/build_s2_contours.py --parquet 'final_v32/*.parquet' --name s1ds --cache $ZR/s1/cache --out $ZR/s1/ctr --id-col seg_id --workers 4
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jyutvoice.prosody import heatmap as hm  # noqa: E402

HOP = hm.HOP  # 480 samples = 20 ms at 24 kHz: one cache frame
MIN_VOICED = 20  # voiced frames (0.4 s) below which a clip has no usable pitch
F0_CLIP_ST = 12.0
E_CLIP_DB = 20.0
MAX_S = 30  # the cache cuts clips at 30 s (the tokenizer's limit)
CHANNELS = ("f0_rel", "voiced", "energy_rel")


def contour_channels(audio, n_frames, f0_fn=hm.extract_f0, min_voiced=MIN_VOICED):
    """(n_frames, 3) float32 [f0_rel st, voiced, energy_rel dB] and a stats dict (voiced_frames, f0_median_hz, f0_sd_st, energy_sd_db) for one clip's 24 kHz audio.
    `f0_fn(audio) -> F0 in Hz per 20 ms frame, 0 where unvoiced` (any length: it is cut or zero-padded to `n_frames`)."""
    # DIO frame i is centred on sample i * HOP, the mel (and the energy frame) i on i * HOP + HOP / 2: tracking the audio from HOP / 2 on puts the pitch on the same centres
    hz = np.asarray(f0_fn(audio[HOP // 2 :]), dtype=np.float64)
    hz = hz[:n_frames] if len(hz) >= n_frames else np.pad(hz, (0, n_frames - len(hz)), constant_values=0.0)
    e_db = hm.frame_energy_db(audio, n_frames)
    voiced = np.isfinite(hz) & (hz > 0)
    out = np.zeros((n_frames, 3), dtype=np.float32)
    n_voiced = int(voiced.sum())
    if n_voiced >= min_voiced:
        st, med = hm.semitones(hz, clip=F0_CLIP_ST, min_voiced=min_voiced)
        out[voiced, 0] = st[voiced]
        out[:, 1] = voiced.astype(np.float32)
        ref = float(np.median(e_db[voiced]))
        f0_sd = float(np.std(st[voiced]))
    else:
        med, f0_sd = float("nan"), float("nan")
        speech = hm.speech_mask(e_db)
        ref = float(np.median(e_db[speech])) if speech.any() else float(np.median(e_db))
    out[:, 2] = np.clip(e_db - ref, -E_CLIP_DB, E_CLIP_DB)
    return out, dict(voiced_frames=n_voiced, f0_median_hz=med, f0_sd_st=f0_sd, energy_sd_db=float(np.std(out[:, 2])))


def write_part_contours(prefix, clips):
    """clips: list of (contour (T, 3), stats or None) in the part's clip order; stats None = the clip could not be decoded (its contour is zeros, `ok` = 0). Writes `<prefix>.ctr.npy` and
    `.ctr.meta.npz` atomically (the meta last: it marks the part as done)."""
    arr = np.concatenate([c for c, _ in clips]).astype(np.float16) if clips else np.zeros((0, 3), np.float16)
    np.save(prefix + ".ctr.tmp.npy", arr)
    os.replace(prefix + ".ctr.tmp.npy", prefix + ".ctr.npy")
    nan = float("nan")
    st = lambda k: np.array([s[k] if s else nan for _, s in clips], dtype=np.float32)  # noqa: E731
    np.savez(prefix + ".ctr.meta.tmp.npz", ok=np.array([s is not None for _, s in clips], dtype=np.uint8), lens=np.array([c.shape[0] for c, _ in clips], dtype=np.int32),
             voiced_frames=np.array([s["voiced_frames"] if s else 0 for _, s in clips], dtype=np.int32), f0_median_hz=st("f0_median_hz"), f0_sd_st=st("f0_sd_st"), energy_sd_db=st("energy_sd_db"))
    os.replace(prefix + ".ctr.meta.tmp.npz", prefix + ".ctr.meta.npz")


def part_layout(prefix):
    """(lens (rows in the part's mel array per clip), ids) from the part's meta."""
    m = np.load(prefix + ".meta.npz", allow_pickle=True)
    return [int(x) for x in m["lens"]], [str(x) for x in m["ids"]]


class Contours:
    """Read side of the `.ctr.npy` files: contour(prefix_index, start, n) as float32 (3, n), channel scales left raw (st, flag, dB). Memory-mapped, like the cache."""

    def __init__(self, directory):
        self.directory = directory

    @staticmethod
    def exists(prefix):
        return os.path.exists(prefix + ".ctr.meta.npz")

    @staticmethod
    def load_map(prefix):
        return np.load(prefix + ".ctr.npy", mmap_mode="r")

    @staticmethod
    def load_meta(prefix):
        return dict(np.load(prefix + ".ctr.meta.npz"))


# ---- the CLI: shards -> contours ---------------------------------------------------------------------------------------------------------------------------------------------------------------

_W = {}


def _init(cfg):
    _W["cfg"] = cfg
    import featurize_s1_rows as fr

    _W["fr"] = fr


def locate_ids(pattern, id_col, wanted):
    """{id: (path, row group)} for the ids in `wanted` found in the parquet files of the glob (only the id column of every row group is read)."""
    import pyarrow.parquet as pq

    loc = {}
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            for x in pf.read_row_group(g, columns=[id_col]).column(id_col).to_pylist():
                if x in wanted:
                    loc[x] = (path, g)
    return loc


def _job(args):
    prefix, where = args  # where: {id: (path, group)} for this part's ids that were found
    cfg, fr = _W["cfg"], _W["fr"]
    out_prefix = os.path.join(cfg["out"], os.path.basename(prefix))
    if Contours.exists(out_prefix):
        return prefix, "skip", 0, 0
    if not fr.claim(cfg.get("claim_dir"), os.path.basename(prefix)):
        return prefix, "claimed", 0, 0
    lens, ids = part_layout(prefix)
    by_unit = {}
    for cid in ids:
        if cid in where:
            by_unit.setdefault(where[cid], set()).add(cid)
    by_id = {}
    for (path, group), sel in by_unit.items():
        for r in fr.read_unit(path, group, cfg["id_col"], cfg["audio_col"], cfg["source_col"], cfg["duration_col"], cfg.get("lang"), sel):
            by_id[r["id"]] = r
    clips, bad = [], 0
    for cid, n in zip(ids, lens):
        r = by_id.get(cid)
        try:
            if r is None:
                raise KeyError("id not in the shards")
            _, a24 = fr.decode_clip(r["audio"]["bytes"])
            clips.append(contour_channels(a24[: MAX_S * 24000], n))
        except Exception as e:  # a clip that cannot be decoded: zeros in the array (the layout must stay intact), ok = 0
            bad += 1
            print(f"skip {cid}: {type(e).__name__}: {e}", flush=True)
            clips.append((np.zeros((n, 3), np.float32), None))
    write_part_contours(out_prefix, clips)
    return prefix, "ok", len(ids), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="glob of the shards that hold the audio")
    ap.add_argument("--name", required=True, help="part prefix of the cache parts to cover (`<name>_*`)")
    ap.add_argument("--cache", required=True, help="the S1 cache directory (read only)")
    ap.add_argument("--out", required=True, help="where the contour files go (a directory of their own)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--source-col", default="source")
    ap.add_argument("--duration-col", default="duration")
    ap.add_argument("--lang", default="yue")
    ap.add_argument("--claim-dir", default=None, help="several jobs share --out: a part is taken by mkdir in this directory")
    ap.add_argument("--max-parts", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prefixes = [p[: -len(".meta.npz")] for p in sorted(glob.glob(os.path.join(a.cache, f"{a.name}_*.meta.npz")))]
    if a.max_parts:
        prefixes = prefixes[: a.max_parts]
    layouts = {p: part_layout(p)[1] for p in prefixes}
    wanted = {i for ids in layouts.values() for i in ids}
    t0 = time.time()
    loc = locate_ids(a.parquet, a.id_col, wanted)
    print(f"{len(prefixes)} parts, {len(wanted)} ids, {len(loc)} found in the shards ({len(wanted) - len(loc)} missing), index {time.time() - t0:.0f} s", flush=True)
    jobs = [(p, {i: loc[i] for i in ids if i in loc}) for p, ids in layouts.items()]
    cfg = dict(id_col=a.id_col, audio_col=a.audio_col, source_col=a.source_col, duration_col=a.duration_col, lang=a.lang, claim_dir=a.claim_dir, out=a.out)
    t0, done, rows, bad = time.time(), 0, 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for prefix, status, n, b in pool.imap_unordered(_job, jobs):
            done += 1; rows += n; bad += b
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} parts  {rows} clips, {bad} failed  {time.time() - t0:.0f} s", flush=True)
    done_parts = sum(1 for p in prefixes if Contours.exists(os.path.join(a.out, os.path.basename(p))))
    print(json.dumps(dict(parts=len(prefixes), with_contours=done_parts, clips=rows, failed=bad, missing_ids=len(wanted) - len(loc), seconds=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
