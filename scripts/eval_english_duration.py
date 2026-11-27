"""Is the short English a property of the DATA (the MAS durations the duration sampler is trained on) or of the MODEL (the sampler under-predicts them)?
Same idea as the e / i vowel analysis of docs/duration-prosody-review.md section 7: put the real alignment next to the sampled durations, token by token.

    python scripts/eval_english_duration.py --config tmp/head/config.yaml --dataset-path "/home/joseph/data_local/xfer/mce_noaudio/shard_*" \\
        --cache tmp/head/cache_mce.pt --dp setC=checkpoints/zjg_full/zjg_full_flowdp_epoch019.ckpt --dp dlabels=checkpoints/d_labels/dp_lblonly_epoch018.ckpt \\
        --json tmp/eng_span_durations/model_vs_data.json

The stage-3 cache of scripts/build_prosody_cache.py has per row the token ids, the MAS durations `dur` and the x-vector but not the token's language, so the language
arrays are read from the same datamodule (row order and ids are checked against the cache). An "English run" is the stretch from the first to the last token of
language `en` of a phrase (blank tokens inside it count; an English phrase is kept whole by the front end); the Cantonese control is every token outside the English runs (blanks included).

Reported (rows of the validation split; the data side also over the train split):
  data   real frames per English phone token and per run, the share of English frames among rows that have English, tokens at the 1- / 2-frame floor,
         against the Cantonese tokens of the same rows
  model  per sampler (shipped temperatures 0.3 speech / 1.0 pause, length scale 1.0, per-token ceil as in inference, `--draws` draws per row, the row's own x-vector):
         sampled / real frames for English runs and for Cantonese tokens (sums), the per-run correlation with the real run, the same on train rows (is it fitted?)
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_duration_gates import load_setd, temps  # noqa: E402
from train_duration_cache import make_batch, punct_ids  # noqa: E402

EN, YUE = 2, 0  # jyutvoice.text LANGUAGE_CODES (the blank tokens carry language 0 too)


def read_langs(cfg_path, dataset_path, cache):
    """-> {split: (rows, langs, texts)} for the cache rows whose token ids equal the datamodule item's (a few rows differ: the datamodule draws some things at random);
    the number of rows left out is printed."""
    from hyperpyyaml import load_hyperpyyaml

    with open(cfg_path) as f:
        cfg = load_hyperpyyaml(f)
    dm = cfg["data"]
    if dataset_path:
        dm.hparams.dataset_path = [os.path.expanduser(p) for p in dataset_path]
    dm.setup()
    out = {}
    for split, ds in (("train", dm.trainset), ("valid", dm.validset)):
        rows = cache[split]
        assert len(ds) == len(rows), (split, len(ds), len(rows))
        keep, langs, texts = [], [], []
        for i, r in enumerate(rows):
            item = ds[i]
            x, lang = item["x"].long().reshape(-1), item["lang"].long().reshape(-1)
            if x.shape[0] != r["ids"].shape[0] or not bool((x == r["ids"].long()).all()):
                continue
            keep.append(r)
            langs.append(lang.numpy())
            texts.append(item.get("x_text"))
        print(f"{split}: {len(keep)} of {len(rows)} rows match the datamodule", flush=True)
        out[split] = (keep, langs, texts)
    return out


def runs_of(lang, ids, target):
    """Index ranges (first, last) of the stretches of `target`-language tokens, a blank (id 0) inside a stretch belonging to it."""
    idx = np.where(lang == target)[0]
    if len(idx) == 0:
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > 2:  # a blank at most between two tokens of one run
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return out


@torch.no_grad()
def sampled_counts(model, rows, device, punct, draws, seed0=0, bs=32):
    """(len(rows), draws) lists of per-token ceil durations (np arrays)."""
    order = np.argsort([r["x"].shape[0] for r in rows], kind="stable")
    res = [None] * len(rows)
    for s in range(0, len(rows), bs):
        sel = order[s : s + bs]
        b = make_batch([rows[i] for i in sel], device, punct)
        outs = []
        for d in range(draws):
            torch.manual_seed(seed0 + d)
            w = torch.exp(model(b["x"], b["mask"], g=b["spk"], temperature=temps(b), pause_mask=b["pause"], clause_pos=b["clause"])) * b["mask"]
            outs.append(torch.ceil(w).squeeze(1).cpu().numpy())
        for k, i in enumerate(sel):
            n = rows[i]["x"].shape[0]
            res[i] = [o[k, :n] for o in outs]
    return res


def data_stats(rows, langs):
    en_tok, yue_tok, en_run, share, floor1, floor2, phones = [], [], [], [], 0, 0, collections.defaultdict(list)
    for r, lang in zip(rows, langs):
        dur = r["dur"].numpy().astype(float)
        e = np.where(lang == EN)[0]
        if len(e) == 0:
            continue
        en_tok += list(dur[e])
        runs = runs_of(lang, r["ids"].numpy(), EN)
        outside = np.ones(len(dur), bool)
        for a, b in runs:
            outside[a : b + 1] = False
        yue_tok += list(dur[outside & (r["ids"].numpy() != 0)])
        en_run += [dur[a : b + 1].sum() for a, b in runs]
        share.append(dur[e].sum() / dur.sum())
        floor1 += int((dur[e] <= 1).sum())
        floor2 += int((dur[e] <= 2).sum())
        for i in e:
            phones[int(r["ids"][i])].append(dur[i])
    return {"rows_with_english": len(share), "english_tokens": len(en_tok), "english_runs": len(en_run), "real_frames_per_english_token": float(np.mean(en_tok)),
            "real_frames_per_non_english_nonblank_token_same_rows": float(np.mean(yue_tok)), "real_frames_per_english_run": float(np.mean(en_run)),
            "english_share_of_frames": float(np.mean(share)), "english_tokens_le1": floor1 / len(en_tok), "english_tokens_le2": floor2 / len(en_tok)}, phones


def model_stats(rows, langs, samples):
    real_en, samp_en, real_y, samp_y, rr, ss = 0.0, 0.0, 0.0, 0.0, [], []
    per_len = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for r, lang, draws in zip(rows, langs, samples):
        dur = r["dur"].numpy().astype(float)
        sd = np.mean(draws, 0)
        runs = runs_of(lang, r["ids"].numpy(), EN)
        if not runs:
            continue
        for a, b in runs:
            rr.append(dur[a : b + 1].sum())
            ss.append(sd[a : b + 1].sum())
            k = min(int((lang[a : b + 1] == EN).sum()), 12)
            per_len[k][0] += rr[-1]
            per_len[k][1] += ss[-1]
            per_len[k][2] += 1
        inside = np.zeros(len(dur), bool)
        for a, b in runs:
            inside[a : b + 1] = True
        real_en += dur[inside].sum(); samp_en += sd[inside].sum(); real_y += dur[~inside].sum(); samp_y += sd[~inside].sum()
    return {"english_sampled_over_real": samp_en / real_en, "cantonese_sampled_over_real": samp_y / real_y, "run_corr": float(np.corrcoef(rr, ss)[0, 1]),
            "n_runs": len(rr), "mean_real_run": float(np.mean(rr)), "mean_sampled_run": float(np.mean(ss)),
            "by_english_tokens_in_run": {k: {"n": v[2], "sampled_over_real": v[1] / v[0]} for k, v in sorted(per_len.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset-path", nargs="+")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dp", action="append", required=True, help="name=path of a Lightning checkpoint with dp. weights")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--train-rows", type=int, default=1500, help="train rows with English to score the samplers on (the data side uses all rows)")
    ap.add_argument("--json")
    a = ap.parse_args()
    cache = torch.load(a.cache, map_location="cpu", weights_only=False)
    got = read_langs(a.config, a.dataset_path, cache)
    rows_of = {k: v[0] for k, v in got.items()}
    langs = {k: v[1] for k, v in got.items()}
    texts = {k: v[2] for k, v in got.items()}
    punct = punct_ids()
    out = {"data": {}, "model": {}}
    for split in ("train", "valid"):
        out["data"][split], _ = data_stats(rows_of[split], langs[split])
    _, phones = data_stats(rows_of["train"] + rows_of["valid"], langs["train"] + langs["valid"])
    out["data"]["per_phone_real_mean_frames"] = {int(k): float(np.mean(v)) for k, v in phones.items() if len(v) >= 50}
    dev = torch.device("cpu")
    subsets = {"valid": [i for i, l in enumerate(langs["valid"]) if (l == EN).any()],
               "train": [i for i, l in enumerate(langs["train"]) if (l == EN).any()][: a.train_rows]}
    for spec in a.dp:
        name, path = spec.split("=", 1)
        model = load_setd(path, dev)
        out["model"][name] = {}
        for split, sel in subsets.items():
            rows = [rows_of[split][i] for i in sel]
            samp = sampled_counts(model, rows, dev, punct, a.draws)
            out["model"][name][split] = model_stats(rows, [langs[split][i] for i in sel], samp)
            out["model"][name][split]["rows"] = len(sel)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
