"""Turn the zoengjyutgaai storytelling corpus (CanCLID/zoengjyutgaai, CC0: 張悦楷 telling 三國演義, 水滸傳, 鹿鼎記 and a Mao Zedong biography, 116,587 clips, 188 h,
one voice) into training shards in the layout `TextMelDataModule` reads, keeping the clips of 5 to 25 s.

    python scripts/build_zjg_dataset.py download --out-dir D/raw                       # login node / machine with internet: the parquet shards (6.7 GB)
    python scripts/build_zjg_dataset.py plan   --parquet 'D/raw/data/*.parquet' --out-dir D
    python scripts/build_zjg_dataset.py build  --out-dir D --pretrained pretrained_models --probe silence_probe.npz --workers 28
    python scripts/build_zjg_dataset.py verify --out-dir D

* plan:   reads the id / episode / duration / transcription columns (not the audio), keeps the clips inside --min-dur .. --max-dur, normalises the text (the text processor
          when WeTextProcessing is installed, else OpenCC s2hk alone: the transcripts are Traditional hanzi with the numbers already written out, so the number rules have
          nothing to do), requires hanzi and full-width marks only, and cuts it into words with pydips like the other training sets. Prints the clip and hour counts.
* build:  jyutvoice/data/zjg_build.py, one shard per task (a chunk of consecutive kept rows of one parquet file); resumable; CPU workers, one thread each.
* verify: reloads the shards and checks shapes, alignments, the plan and the silence flags.

The transcripts are the subtitle text and are not checked against an ASR transcript. Rows are lang "yue", source "zjg"; the speaker is one person, so every row has about the
same x-vector (mix the set with other speakers' rows, and mind its weight).
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch  # noqa: F401  (imported before pyarrow / datasets / scipy: the libstdc++ CXXABI clash)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from jyutvoice.data import zjg_build as zb  # noqa: E402

REPO = "CanCLID/zoengjyutgaai"


def plan_dir(a):
    return os.path.join(a.out_dir, "plan")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------------------------------------------------------- download


def download(a):
    from huggingface_hub import snapshot_download

    path = snapshot_download(REPO, repo_type="dataset", allow_patterns=["data/*.parquet", "README.md"], local_dir=a.out_dir)
    files = sorted(glob.glob(os.path.join(path, "data", "*.parquet")))
    print(f"{len(files)} parquet files in {path}: {sum(os.path.getsize(f) for f in files) / 1e9:.2f} GB")


# ----------------------------------------------------------------------------------------------------------------------------- plan

_WS = None
_NORMALIZE = None
_ARGS = None


def _init_planner():
    global _WS  # noqa: PLW0603
    import functools

    import torch

    torch.set_num_threads(1)
    if _ARGS.segmenter == "pydips":
        from pydips import BertModel

        _WS = BertModel()
        _WS.cut_batch = functools.partial(_WS.cut_batch, n_threads=1)  # pydips cuts with 8 native threads by default


def _segment(text):
    if _ARGS.segmenter == "none":
        return text
    from jyutvoice.text.text_processor import segment_mixed

    return " ".join(segment_mixed(text, lambda t: _WS.cut(t, mode="coarse")))


def make_normalizer(kind):
    """(function, name): the text processor when WeTextProcessing is installed (`auto`), else OpenCC s2hk alone. `normalize_text` itself only warns and returns its input
    when WeTextProcessing is missing, so availability is asked of `get_normalizer`."""
    if kind in ("auto", "text_processor"):
        from jyutvoice.text import text_processor as tp

        if tp.get_normalizer("yue", True) is not None:
            return (lambda t: tp.normalize_text(t, "yue", simple_to_traditional=True)), "text_processor"
        if kind == "text_processor":
            raise RuntimeError("WeTextProcessing is not installed")
        print("WeTextProcessing is not installed: OpenCC s2hk only", flush=True)
    if kind == "none":
        return (lambda t: t), "none"
    import opencc

    try:
        cc = opencc.OpenCC("s2hk")  # opencc-python-reimplemented
    except Exception:  # noqa: BLE001  the C++ binding of the `opencc` wheel names its configs with the suffix
        cc = opencc.OpenCC("s2hk.json")
    return cc.convert, "opencc_s2hk"


def _plan_chunk(clips):
    return zb.plan_turns(clips, segment=_segment, normalize=_NORMALIZE, min_dur=_ARGS.min_dur, max_dur=_ARGS.max_dur)


def plan(a):
    global _NORMALIZE, _ARGS  # noqa: PLW0603
    import pyarrow.parquet as pq

    _ARGS = a
    _NORMALIZE, normalizer = make_normalizer(a.normalizer)
    files = sorted(glob.glob(os.path.expanduser(a.parquet)))
    if not files:
        raise SystemExit(f"no parquet files match {a.parquet}")
    clips = []
    for shard, f in enumerate(files):
        t = pq.read_table(f, columns=["id", "episode_id", "audio_duration", "transcription"]).to_pydict()
        for row, (cid, ep, dur, text) in enumerate(zip(t["id"], t["episode_id"], t["audio_duration"], t["transcription"])):
            clips.append({"id": cid, "shard": shard, "row": row, "episode": int(ep), "duration": dur, "text": text})
    if a.limit:
        clips = clips[: a.limit]
    print(f"{len(clips)} clips in {len(files)} parquet files; normalizer {normalizer}, segmenter {a.segmenter}", flush=True)

    chunks = [clips[k : k + 200] for k in range(0, len(clips), 200)]
    turns, stats, t0 = [], {}, time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init_planner) as pool:
        for k, (tt, ss) in enumerate(pool.imap(_plan_chunk, chunks)):
            turns += tt
            for key, v in ss.items():
                stats[key] = stats.get(key, 0) + v
            if (k + 1) % 50 == 0:
                print(f"planned {(k + 1) * 200}/{len(clips)} clips ({(k + 1) * 200 / (time.time() - t0):.0f}/s)", flush=True)
    turns.sort(key=lambda t: (t["shard"], t["row"]))
    hours = sum(t["duration"] for t in turns) / 3600
    episodes = len({(t["id"].split("_")[0], t["episode"]) for t in turns})
    print(f"{stats}; kept {len(turns)} clips, {hours:.1f} h, {episodes} episodes", flush=True)

    tasks = zb.plan_tasks(turns, files, a.rows_per_shard)
    os.makedirs(plan_dir(a), exist_ok=True)
    with open(os.path.join(plan_dir(a), "turns.jsonl"), "w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    json.dump({"tasks": tasks, "stats": stats, "turns": len(turns), "hours": hours, "min_dur": a.min_dur, "max_dur": a.max_dur, "normalizer": normalizer, "segmenter": a.segmenter},
              open(os.path.join(plan_dir(a), "plan.json"), "w"), indent=1)
    print(f"plan written: {len(turns)} clips in {len(tasks)} shards")


# ----------------------------------------------------------------------------------------------------------------------------- build


def build(a):
    plan_json = json.load(open(os.path.join(plan_dir(a), "plan.json")))
    turns = {t["id"]: t for t in read_jsonl(os.path.join(plan_dir(a), "turns.jsonl"))}
    os.makedirs(os.path.join(a.out_dir, "shards"), exist_ok=True)
    ids = range(len(plan_json["tasks"])) if not a.shards else [int(s) for s in a.shards.split(",")]
    bad = [i for i in ids if not 0 <= i < len(plan_json["tasks"])]
    if bad:
        raise SystemExit(f"shards {bad} are not in the plan (it has {len(plan_json['tasks'])} shards, 0..{len(plan_json['tasks']) - 1})")
    tasks = []
    for i in ids:
        t = plan_json["tasks"][i]
        tasks.append((i, t["parquet"], {turns[c]["row"]: turns[c] for c in t["ids"]}, a.out_dir, a.limit_rows))
    print(f"{len(tasks)} shards, {a.workers} workers", flush=True)
    t0 = time.time()
    done_rows, failures = 0, {}
    with mp.get_context("fork").Pool(a.workers, initializer=zb.init_worker, initargs=(os.path.expanduser(a.pretrained), os.path.expanduser(a.probe))) as pool:
        for k, (sid, n, fail, sec) in enumerate(pool.imap_unordered(zb.build_shard, tasks)):
            done_rows += max(n, 0)
            for key, v in fail.items():
                failures[key] = failures.get(key, 0) + v
            print(f"[{k + 1}/{len(tasks)}] shard {sid}: " + ("already done" if n < 0 else f"{n} rows in {sec:.0f} s") + f"; elapsed {time.time() - t0:.0f} s", flush=True)
    print(f"build finished: {done_rows} rows written in {time.time() - t0:.0f} s; failures: {failures}")


# ----------------------------------------------------------------------------------------------------------------------------- verify


def verify(a):
    from datasets import load_from_disk

    paths = [p for p in sorted(glob.glob(os.path.join(a.out_dir, "shards", "shard_*"))) if not p.endswith(".tmp")]
    plan_json = json.load(open(os.path.join(plan_dir(a), "plan.json")))
    turns = {t["id"]: t for t in read_jsonl(os.path.join(plan_dir(a), "turns.jsonl"))}
    n_rows, seconds, ids, bad, silent, frames = 0, 0.0, set(), [], 0, 0
    for p in paths:
        ds = load_from_disk(p)
        n_rows += len(ds)
        seconds += float(sum(ds["duration"]))
        ids.update(ds["id"])
        for k in range(0, len(ds), max(1, len(ds) // a.sample)):
            row = ds[k]
            a24 = row["audio"]["array"]
            h = np.asarray(row["decoder_h"])
            sil = np.asarray(row["silence"])
            t = turns[row["id"]]
            problems = []
            if len(a24) != h.shape[0] * 480:
                problems.append(f"audio {len(a24)} samples vs decoder_h {h.shape[0]} frames")
            if h.shape[1] != 80 or len(row["spk_emb"]) != 192:
                problems.append(f"shapes decoder_h {h.shape}, spk {len(row['spk_emb'])}")
            if not np.isfinite(h).all():
                problems.append("non-finite values")
            if len(sil) != h.shape[0]:
                problems.append(f"silence {len(sil)} vs decoder_h {h.shape[0]} frames")
            if row["text"] != t["text"] or row["lang"] != "yue" or row["source"] != "zjg" or row["episode"] != t["episode"]:
                problems.append("text / lang / source / episode differ from the plan")
            if abs(len(a24) / 24000 - t["duration"]) > 0.3:
                problems.append(f"duration {len(a24) / 24000:.2f} vs clip {t['duration']:.2f}")
            if problems:
                bad.append((row["id"], problems))
            silent += int(sil.sum())
            frames += len(sil)
    print(f"{len(paths)} of {len(plan_json['tasks'])} shards, {n_rows} rows ({len(ids)} distinct ids), {seconds / 3600:.1f} h of {plan_json['hours']:.1f} h planned")
    print(f"checked a sample of rows per shard: {len(bad)} with problems" + ("" if not bad else f"; first: {bad[:3]}") + f"; {silent / max(1, frames):.1%} of the sampled frames are silent")
    missing = len(turns) - len(ids)
    print(f"clips without a row: {missing} ({100 * missing / max(1, len(turns)):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--out-dir", required=True)
    d.set_defaults(fn=download)
    p = sub.add_parser("plan")
    p.add_argument("--parquet", required=True, help="glob of the parquet shards (id, episode_id, audio, audio_duration, transcription)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-dur", type=float, default=zb.MIN_DUR)
    p.add_argument("--max-dur", type=float, default=zb.MAX_DUR)
    p.add_argument("--rows-per-shard", type=int, default=200)
    p.add_argument("--normalizer", choices=["auto", "text_processor", "opencc", "none"], default="auto")
    p.add_argument("--segmenter", choices=["pydips", "none"], default="pydips", help="none keeps the text unsegmented (smoke tests where pydips is not installed)")
    p.add_argument("--limit", type=int, default=0, help="testing: only the first N clips")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=plan)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--pretrained", default="pretrained_models")
    b.add_argument("--probe", required=True, help="silence_probe.npz (utils/silence_probe.py), the one of the teacher and MCE rows")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--shards", default="", help="comma-separated shard ids (default: all)")
    b.add_argument("--limit-rows", type=int, default=0, help="testing: rows per shard")
    b.set_defaults(fn=build)
    v = sub.add_parser("verify")
    v.add_argument("--out-dir", required=True)
    v.add_argument("--sample", type=int, default=5, help="rows checked per shard")
    v.set_defaults(fn=verify)
    args = ap.parse_args()
    args.fn(args)
