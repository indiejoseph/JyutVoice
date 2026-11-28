"""Stage 1 of the production-mu fine-tune data (docs/intmeanflow-decoder-plan.md): `mu` the way the SERVICE makes it, for (text, x-vector) pairs.

The S1 cache (`precompute_s1_cache.py`) holds `mu` from real speech tokens. The service feeds the flow decoder the acoustic model's output instead: text -> `prepare_text` (normaliser + pydips
segmentation) -> tokens -> ONNX text encoder + duration sampler + ProsodyCFM -> `mu_y`. The S1 student never saw that distribution, and on it the 1-step student loses 0.07 DNSMOS to the
teacher (0.036 on text without word segmentation). This builds it: for N pairs of
  * a sentence from the text pools (news summaries = text the acoustic models never saw, code-mixed and narration sentences), words cut by the real pydips,
  * an x-vector from the S1 cache (train voices for training pairs, held-out clips' voices for eval pairs; eval texts are held out by a hash of the text),
  * one of the acoustic ONNX models (set C and D-labels, mixed) with a length scale drawn from [0.95, 1.25],
one part `<out>/<name>.mu.npy` + `<name>.meta.npz` (mu as (frames, 80) fp16 laid end to end, plus text, prepared text, ids, source `pred_<pool>`, x-vector, eval flag, model, length scale).
`generate_s1_teacher_mel.py` then adds the teacher's own output as the mel the distillation needs (there is no real recording of these sentences).

    python scripts/build_s1_pred_cache.py inputs --out inputs --cache s1/cache --news hk_news/.../news_summarized_dedup.parquet --mce 'data/mce_noaudio/shard_*' --zjg 'data/zjg/shards/shard_*'
        (where the data lives: Genkai; writes pools.json + voices.npz)
    python scripts/build_s1_pred_cache.py build --inputs inputs --out stage1 --onnx d=onnx_models_d_labels c=onnx_models_zjg_full --n 30000 --workers 4
        (where the production front end lives: the API image, because WeTextProcessing (numbers, dates, money -> spoken Cantonese) is only there)
A part is complete when its meta file exists, so an interrupted run resumes by skipping finished parts (the pairs depend on --seed only).
"""
import argparse
import glob
import multiprocessing as mp
import os
import random
import re
import sys
import time
import zlib

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_URL = re.compile(r"https?://|www\.", re.I)
_MARKUP = re.compile(r"[<>`\\{}]")
_CJK = re.compile(r"[㐀-䶿一-鿿]")
_STOPS = "。！？"
_CLAUSE_STOPS = "，,、；;"
# what the acoustic models were set up for with the service's own defaults, apart from the length scale (drawn per pair)
ACOUSTIC_KW = dict(dp_temperature=0.3, dp_pause_temperature=1.0, prosody_temperature=0.5, prosody_strength=0.75, use_prosody=True)
MIN_FRAMES, MAX_FRAMES = 60, 1500


def usable_sentence(text):
    """Text worth reading aloud: no link or markup, and at least 4 Chinese characters."""
    return not (_URL.search(text) or _MARKUP.search(text)) and len(_CJK.findall(text)) >= 4


def _clauses(piece, max_chars):
    """`piece` cut at clause marks into runs of at most `max_chars` characters (a run with no mark is cut hard)."""
    parts = re.findall(r"[^%s]+[%s]?|[%s]" % (_CLAUSE_STOPS, _CLAUSE_STOPS, _CLAUSE_STOPS), piece)
    out, cur = [], ""
    for p in parts:
        while len(p) > max_chars:  # a single clause that is too long
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:max_chars])
            p = p[max_chars:]
        if len(cur) + len(p) > max_chars and cur:
            out.append(cur)
            cur = ""
        cur += p
    if cur:
        out.append(cur)
    return out


def split_sentences(text, min_chars=6, max_chars=60):
    """`text` -> sentences ending at 。！？ (or the end), a long one cut at its commas; pieces shorter than `min_chars` are dropped, none is longer than `max_chars`."""
    out = []
    for piece in re.findall(r"[^%s]+[%s]?" % (_STOPS, _STOPS), text.replace("\n", "")):
        piece = piece.strip()
        if not piece:
            continue
        for s in ([piece] if len(piece) <= max_chars else _clauses(piece, max_chars)):
            if min_chars <= len(s) <= max_chars:
                out.append(s)
    return out


def text_is_eval(text, mod):
    """About 1 text in `mod` is held out for evaluation (0 = none); a hash of the text, so it never moves."""
    return mod > 0 and zlib.crc32(text.encode("utf-8")) % mod == 0


def _shares(n, weights):
    """Integer shares of `n` proportional to `weights` (largest remainder)."""
    tot = float(sum(weights.values()))
    raw = {k: n * v / tot for k, v in weights.items()}
    out = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def sample_pairs(pools, weights, voices_train, voices_eval, n, seed, eval_mod=50, onnx_names=("d", "c"), length_scale=(0.95, 1.25)):
    """About `n` pairs, shuffled: {id, source `pred_<pool>`, text, voice (id), spk (192,), is_eval, onnx, length_scale, seed}. Pool shares follow `weights`; a text is used once (the first pool that has it);
    texts with `text_is_eval` become eval pairs (about n / eval_mod of them, voices from `voices_eval`), the rest train pairs (voices from `voices_train`). A pool with fewer texts than its share gives fewer pairs."""
    rng = random.Random(seed)
    seen, tr_texts, ev_texts = set(), {}, {}
    for name, texts in pools.items():
        for t in texts:
            if t in seen:
                continue
            seen.add(t)
            (ev_texts if text_is_eval(t, eval_mod) else tr_texts).setdefault(name, []).append(t)
    n_eval = int(round(n / eval_mod)) if eval_mod > 0 and voices_eval else 0
    shares_tr, shares_ev = _shares(n - n_eval, weights), (_shares(n_eval, weights) if n_eval else {k: 0 for k in weights})
    pairs = []
    for name in pools:
        k = 0
        for is_ev, texts, share, voices in ((False, tr_texts.get(name, []), shares_tr.get(name, 0), voices_train), (True, ev_texts.get(name, []), shares_ev.get(name, 0), voices_eval)):
            texts = sorted(texts)
            rng.shuffle(texts)
            for t in texts[:share]:
                vid, vec = voices[rng.randrange(len(voices))]
                pairs.append(dict(id=f"pred_{name}_{k:06d}", source=f"pred_{name}", text=t, voice=vid, spk=vec, is_eval=is_ev, onnx=rng.choice(list(onnx_names)),
                                  length_scale=round(rng.uniform(*length_scale), 3), seed=rng.randrange(2**31)))
                k += 1
    rng.shuffle(pairs)
    return pairs


# ---- stage 1 parts -------------------------------------------------------------------------------------------------------------------------------------------------------------------

def write_stage1(prefix, items):
    """items: dicts with id, source, text, prepared, onnx, length_scale, spk (192,), mu (frames, 80) fp16, is_eval. The meta file is written last: it marks the part complete."""
    mu = np.concatenate([i["mu"] for i in items]) if items else np.zeros((0, 80), np.float16)
    np.save(f"{prefix}.mu.tmp.npy", mu)
    os.replace(f"{prefix}.mu.tmp.npy", f"{prefix}.mu.npy")
    meta = dict(lens=np.array([i["mu"].shape[0] for i in items], dtype=np.int32), ids=np.array([i["id"] for i in items], dtype=object), source=np.array([i["source"] for i in items], dtype=object),
                text=np.array([i["text"] for i in items], dtype=object), prepared=np.array([i["prepared"] for i in items], dtype=object), onnx=np.array([i["onnx"] for i in items], dtype=object),
                length_scale=np.array([i["length_scale"] for i in items], dtype=np.float32), spk=np.stack([i["spk"] for i in items]) if items else np.zeros((0, 192), np.float32),
                is_eval=np.array([bool(i["is_eval"]) for i in items], dtype=np.uint8))
    np.savez(f"{prefix}.meta.tmp.npz", **meta)
    os.replace(f"{prefix}.meta.tmp.npz", f"{prefix}.meta.npz")


def read_stage1(prefix):
    m = np.load(prefix + ".meta.npz", allow_pickle=True)
    mu = np.load(prefix + ".mu.npy", mmap_mode="r")
    out, start = [], 0
    for j, n in enumerate(m["lens"]):
        out.append(dict(id=str(m["ids"][j]), source=str(m["source"][j]), text=str(m["text"][j]), prepared=str(m["prepared"][j]), onnx=str(m["onnx"][j]), length_scale=float(m["length_scale"][j]),
                        spk=m["spk"][j], mu=np.asarray(mu[start : start + int(n)]), is_eval=bool(m["is_eval"][j])))
        start += int(n)
    return out


# ---- text pools and voices (need the data on disk) ---------------------------------------------------------------------------------------------------------------------------------

def join_cjk_spaces(text):
    """A segmented text ('話說 喺 清朝 嘅 康熙') back to running text: spaces between two Chinese characters or marks go, spaces around Latin words stay."""
    return re.sub(r"(?<=[^\sA-Za-z0-9]) (?=[^\sA-Za-z0-9])", "", text)


def load_news(path, column="summary", min_chars=6, max_chars=60):
    import pandas as pd

    out = []
    for doc in pd.read_parquet(path, columns=[column])[column]:
        out += [s for s in split_sentences(str(doc), min_chars, max_chars) if usable_sentence(s)]
    return out


def load_shard_texts(pattern, per_shard=40, seed=0, lang="yue", max_chars=60):
    """Texts of the HF shards matching `pattern` (at most `per_shard` evenly spread rows of each), de-segmented."""
    import datasets

    out = []
    for path in sorted(glob.glob(pattern)):
        ds = datasets.load_from_disk(path).select_columns(["text", "lang"])
        idx = range(0, len(ds), max(1, len(ds) // per_shard))
        for i in list(idx)[:per_shard]:
            r = ds[i]
            if r["lang"] == lang:
                t = join_cjk_spaces(str(r["text"]).strip())
                if usable_sentence(t) and len(t) <= max_chars:
                    out.append(t)
    return out


def load_voices(cache_dir, n_train, n_eval, seed=0, source_temp=0.5, exclude_sources=("corpus_en",)):
    """[(clip id, x-vector)] for the training pairs (train clips) and for the eval pairs (held-out clips), drawn source -> recording -> clip like the training sampler; English-only sources left out."""
    import precompute_s1_cache as pc
    import train_s1 as t1

    cache = pc.S1Cache(cache_dir)
    out = []
    for idx, n in ((cache.train_idx, n_train), (cache.eval_idx, n_eval)):
        idx = [i for i in idx if cache.source[i] not in exclude_sources]
        sampler = t1.HierarchicalSampler(cache.ids, cache.source, idx, source_temp)
        rng, seen, picked = np.random.RandomState(seed), set(), []
        while len(picked) < min(n, len(idx)):
            for i in sampler.draw(256, rng):
                if cache.ids[i] not in seen and len(picked) < n:
                    seen.add(cache.ids[i])
                    picked.append((cache.ids[i], np.asarray(cache.spk(i), dtype=np.float32)))
        out.append(picked)
    return out[0], out[1]


def rotate_jobs(jobs, first):
    """`jobs` starting at index `first` and wrapping round (a second builder started in the middle meets the first one half way); `first` past the end: unchanged."""
    return list(jobs) if not 0 < first < len(jobs) else list(jobs[first:]) + list(jobs[:first])


def cap_pool(texts, n, seed=0):
    """At most `n` of `texts` (a deterministic random subset, order kept random); a smaller pool is returned as it is."""
    return list(texts) if len(texts) <= n else random.Random(seed).sample(list(texts), n)


def save_inputs(directory, pools, voices_train, voices_eval):
    """pools.json (name -> texts) and voices.npz (train / eval ids and x-vectors): what `build` needs, made where the data lives (Genkai) and read where the production front end runs."""
    import json

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "pools.json"), "w", encoding="utf-8") as f:
        json.dump(pools, f, ensure_ascii=False)
    np.savez(os.path.join(directory, "voices.npz"), train_ids=np.array([v for v, _ in voices_train]), train_spk=np.stack([x for _, x in voices_train]).astype(np.float32),
             eval_ids=np.array([v for v, _ in voices_eval]), eval_spk=np.stack([x for _, x in voices_eval]).astype(np.float32))


def load_inputs(directory):
    import json

    with open(os.path.join(directory, "pools.json"), encoding="utf-8") as f:
        pools = json.load(f)
    v = np.load(os.path.join(directory, "voices.npz"))
    return pools, list(zip(map(str, v["train_ids"]), v["train_spk"])), list(zip(map(str, v["eval_ids"]), v["eval_spk"]))


# ---- workers -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

_W = {}


def limit_pydips_threads(bert_cls, n=1):
    """pydips's native segmenter runs `cut_batch` with n_threads=8 by default, and `cut` (what `prepare_text` calls) cannot pass another count: 8 worker processes then spin up 64 native threads on 12
    cores (load average 40, one sentence in 10-30 s). Sets that default to `n` on the class; an explicit `n_threads=` still wins. False when `cut_batch` has no `n_threads` default."""
    f = getattr(bert_cls, "cut_batch", None)
    names = f.__code__.co_varnames[: f.__code__.co_argcount] if f is not None else ()
    if "n_threads" not in names or not f.__defaults__:
        return False
    k = len(names) - 1 - names.index("n_threads")  # position counted from the end of the defaults
    d = list(f.__defaults__)
    if k >= len(d):
        return False
    d[len(d) - 1 - k] = n
    f.__defaults__ = tuple(d)
    return True


def _init(onnx, threads):
    import torch

    torch.set_num_threads(1)
    try:
        from pydips import BertModel

        limit_pydips_threads(BertModel, 1)
    except ImportError:
        pass
    from jyutvoice.utils.onnx_synth import OnnxAcousticModel

    _W["models"] = {name: OnnxAcousticModel(path, use_gpu=False, threads=threads) for name, path in onnx.items()}


def make_mu(pair, models):
    """One pair -> {..., prepared, mu (frames, 80) fp16} or None when the sentence is too long / short for the acoustic model."""
    from jyutvoice.utils.onnx_infer import prepare_text
    from jyutvoice.utils.onnx_synth import text_tokens

    am = models[pair["onnx"]]
    prepared = prepare_text(pair["text"], "yue", "pydips", True)
    tokens = text_tokens(prepared, lang="yue", add_blank=am.add_blank)
    if tokens["x"].shape[1] > am.max_tokens:
        return None
    res = am(tokens["x"], tokens["lang"], tokens["tone"], tokens["word_pos"], tokens["syllable_pos"], pair["spk"][None].astype(np.float32), seed=pair["seed"], length_scale=pair["length_scale"], **ACOUSTIC_KW)
    mu = np.ascontiguousarray(res.mu_y[0].T).astype(np.float16)
    if not (MIN_FRAMES <= mu.shape[0] <= MAX_FRAMES):
        return None
    return dict(pair, prepared=prepared, mu=mu)


def _part_job(args):
    prefix, pairs = args
    if os.path.exists(prefix + ".meta.npz"):
        return prefix, "skip", len(pairs), 0
    items, bad = [], 0
    for p in pairs:
        try:
            r = make_mu(p, _W["models"])
        except Exception as e:  # one odd sentence must not stop a part
            print(f"  skip {p['id']}: {type(e).__name__}: {str(e)[:80]}", flush=True)
            r = None
        if r is None:
            bad += 1
        else:
            items.append(r)
    write_stage1(prefix, items)
    return prefix, "ok", len(pairs), len(items)


def cmd_inputs(a):
    t0 = time.time()
    pools = {}
    if a.news:
        pools["news"] = load_news(a.news)
    if a.mce:
        pools["mce"] = load_shard_texts(a.mce, per_shard=250, seed=a.seed)  # every row: the code-mixed pool is the small one
    if a.zjg:
        pools["zjg"] = load_shard_texts(a.zjg, seed=a.seed)
    if a.corpus:
        pools["corpus"] = load_shard_texts(a.corpus, per_shard=4000, seed=a.seed)
    pools = {k: cap_pool(v, a.max_per_pool, a.seed) for k, v in pools.items()}
    print({k: len(v) for k, v in pools.items()}, "texts", f"{time.time() - t0:.0f} s", flush=True)
    vt, ve = load_voices(a.cache, a.voices_train, a.voices_eval, a.seed)
    print(f"voices: {len(vt)} train, {len(ve)} eval {time.time() - t0:.0f} s", flush=True)
    save_inputs(a.out, pools, vt, ve)
    print("DONE", flush=True)


def cmd_build(a):
    t0 = time.time()
    pools, vt, ve = load_inputs(a.inputs)
    weights = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    weights = {k: v for k, v in weights.items() if k in pools}
    pairs = sample_pairs(pools, weights, vt, ve, a.n, a.seed, a.eval_mod, onnx_names=tuple(x.split("=")[0] for x in a.onnx))
    print(f"{len(pairs)} pairs ({sum(p['is_eval'] for p in pairs)} eval), weights {weights}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(os.path.join(a.out, f"stage_{k // a.part_size:04d}"), pairs[k : k + a.part_size]) for k in range(0, len(pairs), a.part_size)]
    jobs = rotate_jobs(jobs, a.first_part)
    if a.limit_parts:
        jobs = jobs[: a.limit_parts]
    onnx = dict(x.split("=", 1) for x in a.onnx)
    done = made = 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(onnx, a.threads)) as pool:
        for prefix, status, n_in, n_out in pool.imap_unordered(_part_job, jobs):
            done += 1
            made += n_out
            print(f"[{done}/{len(jobs)}] {os.path.basename(prefix)} {status} {n_out}/{n_in} clips, {made} so far, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inputs", help="where the data is: texts -> pools.json, voices (x-vectors of S1 cache clips) -> voices.npz")
    pi.add_argument("--out", required=True)
    pi.add_argument("--cache", required=True, help="S1 cache directory: the voices come from it")
    pi.add_argument("--news", default=None, help="parquet with a `summary` column (hk_news)")
    pi.add_argument("--mce", default=None, help="glob of HF shards with code-mixed `text`")
    pi.add_argument("--zjg", default=None, help="glob of HF shards with narration `text`")
    pi.add_argument("--corpus", default=None, help="HF dataset directory with `text` (general Cantonese)")
    pi.add_argument("--max-per-pool", type=int, default=60000)
    pi.add_argument("--voices-train", type=int, default=4000)
    pi.add_argument("--voices-eval", type=int, default=300)
    pi.add_argument("--seed", type=int, default=0)
    pb = sub.add_parser("build", help="where the production front end is (the API image): pairs -> mu parts")
    pb.add_argument("--inputs", required=True, help="the directory `inputs` wrote")
    pb.add_argument("--out", required=True)
    pb.add_argument("--onnx", nargs="+", required=True, help="name=dir of acoustic ONNX exports, e.g. d=onnx_models_d_labels c=onnx_models_zjg_full")
    pb.add_argument("--weights", default="news=0.5,mce=0.2,zjg=0.15,corpus=0.15")
    pb.add_argument("--n", type=int, default=30000)
    pb.add_argument("--eval-mod", type=int, default=50, help="about 1 text in this many is held out as an eval pair")
    pb.add_argument("--workers", type=int, default=4)
    pb.add_argument("--threads", type=int, default=1, help="ONNX Runtime threads per worker")
    pb.add_argument("--part-size", type=int, default=500)
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--first-part", type=int, default=0, help="start at this part and wrap round: a second builder with --first-part 30 meets the first one half way (a finished part is skipped)")
    pb.add_argument("--limit-parts", type=int, default=0, help="stop after this many parts (a smoke run)")
    a = ap.parse_args()
    (cmd_inputs if a.cmd == "inputs" else cmd_build)(a)


if __name__ == "__main__":
    main()
