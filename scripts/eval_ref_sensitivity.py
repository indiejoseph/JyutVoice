"""How much does the output follow WHICH reference clip of a speaker was given? Render the same sentences with several reference clips per speaker.

    python scripts/eval_ref_sensitivity.py render --out tmp/refsens --refs refs.jsonl --config configs/synth_flowdp.yaml \\
        --model base=runs/dp_fa_full/ckpt/checkpoint_epoch=019.ckpt::runs/prosody_fa_full/prosody_cfm_best.pt \\
        --model swap=runs/dp_spkswap/ckpt/checkpoint_epoch=019.ckpt::runs/prosody_spkswap/prosody_cfm_best.pt [--decoder-spk ref|mean]
    python scripts/eval_ref_sensitivity.py pick-refs --tsv spk_swap.npz.tsv --source zjg='data/zjg/shards/shard_*' ... --speaker zjg_0=12 --speaker mce_9=8 --out refs.jsonl
    python scripts/eval_ref_sensitivity.py stats --dir tmp/refsens [--jobs 16]

Why: a clip's x-vector says who speaks AND how that clip was delivered. A model that copies the delivery gives different pace/pitch for the same text and
the same speaker depending on the reference clip. The speaker-level arm (scripts/build_spk_override.py) is meant to keep the speaker's voice and typical
pace but drop the clip-to-clip part. `stats` reports, per model, the spread ACROSS REFERENCES of the same speaker for the same sentence (length, speech
length without pauses, pause length, median F0 in semitones, F0 spread), averaged over speakers x sentences; next to it the spread BETWEEN speakers (of
the per-speaker means), which should stay: it is the speaker's own style.

Every render of one sentence uses the same seed (models, speakers and references alike), so only the x-vector differs. Sampling defaults are the API's
(api/config.py): duration temperature 0.3 / pauses 1.0, ProsodyCFM temperature 0.5 strength 0.75, length scale 1.1, 10 flow steps.
`--decoder-spk mean` gives the frozen flow decoder the speaker's mean x-vector for every reference, so differences across references come only from the
trained stages (encoder, duration sampler, ProsodyCFM); `ref` (default) is what the API does (one vector everywhere).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def pick_refs(a):
    """refs.jsonl rows {speaker, id, source, spk_emb}: N random clips per named speaker of the swap table, with their OWN stored x-vectors."""
    import datasets

    rng = np.random.default_rng(a.seed)
    want = dict((s.split("=")[0], int(s.split("=")[1])) for s in a.speaker)
    rows = {}
    for line in open(a.tsv, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[2] in want:
            rows.setdefault(f[2], []).append((f[0], f[1]))
    chosen = {}
    for spk, n in want.items():
        cand = rows.get(spk, [])
        assert len(cand) >= n, f"{spk}: only {len(cand)} rows"
        for i in rng.choice(len(cand), n, replace=False):
            chosen[cand[i][0]] = (spk, cand[i][1])
    sources = dict(s.split("=", 1) for s in a.source)
    out, seen = [], set()
    for src, pattern in sources.items():
        paths = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
        for p in paths:
            ds = datasets.load_from_disk(p).select_columns(["id", "spk_emb", "duration"] if "duration" in datasets.load_from_disk(p).column_names else ["id", "spk_emb"])
            ids = ds["id"]
            for j, rid in enumerate(ids):
                if rid in chosen and rid not in seen and chosen[rid][1] == src:
                    r = ds[j]
                    seen.add(rid)
                    out.append({"speaker": chosen[rid][0], "id": rid, "source": src, "spk_emb": [float(v) for v in r["spk_emb"]], "duration": r.get("duration")})
    missing = set(chosen) - seen
    assert not missing, f"not found: {sorted(missing)[:10]}"
    out.sort(key=lambda r: (r["speaker"], r["id"]))
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} references for {len(want)} speakers -> {a.out}")


def render(a):
    import soundfile as sf
    import torch

    from jyutvoice.text import _symbol_to_id, text_to_sequence
    from jyutvoice.text.cantonese.readings import cleaned, default_jyutping
    from jyutvoice.text.symbols import punctuations
    from jyutvoice.text.text_processor import normalize_text, segment_mixed
    from jyutvoice.utils.utils import intersperse
    from synth_compare import build_tts

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    refs = [json.loads(line) for line in open(a.refs, encoding="utf-8")]
    speakers = sorted({r["speaker"] for r in refs})
    mean_of = {}
    for s in speakers:
        v = np.stack([np.asarray(r["spk_emb"], np.float32) / np.linalg.norm(r["spk_emb"]) for r in refs if r["speaker"] == s]).mean(0)
        mean_of[s] = torch.from_numpy(v / np.linalg.norm(v)).unsqueeze(0)
    sentences = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip()][: a.n_sentences]
    from pydips import BertModel

    ws = BertModel()
    segmented = [" ".join(segment_mixed(normalize_text(s, "yue"), lambda t: ws.cut(t, mode="coarse"))) for s in sentences]
    punct_ids = torch.tensor(sorted({_symbol_to_id[p] for p in punctuations if p in _symbol_to_id}), device=device)
    feats = []
    for text in segmented:
        ids, tones, word_pos, syl_pos, lang = text_to_sequence(text, "yue")[:5]
        t = lambda v: torch.tensor([intersperse(v, 0)], device=device)  # noqa: E731
        x = t(ids)
        pm = torch.isin(x[0], punct_ids)
        pm[:3] = True
        pm[-3:] = True
        feats.append(dict(x=x, lang=t(lang), tone=t(tones), word_pos=t(word_pos), syllable_pos=t(syl_pos), pause=pm,
                          intended=[s for s in default_jyutping(cleaned(text)) if s not in punctuations]))  # fmt: skip

    os.makedirs(a.out, exist_ok=True)
    meta = {"args": vars(a), "speakers": speakers, "n_refs": len(refs), "sentences": sentences, "segmented": segmented}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    res = open(os.path.join(a.out, "results.jsonl"), "w", encoding="utf-8")
    hift = None
    from jyutvoice.models.prosody_cfm import ProsodyCFM

    for spec in a.model:
        name, rest = spec.split("=", 1)
        ckpt, pro, *dur = rest.split("::")  # optional third part: duration_best.pt of scripts/train_duration_cache.py, which replaces the checkpoint's duration sampler
        tts, cfg = build_tts(a.config, ckpt, a.flow_decoder, 0, device)
        if dur:
            from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor

            dc = torch.load(dur[0], map_location="cpu", weights_only=False)
            dp_new = FlowDurationPredictor(**dc["model_config"])
            dp_new.load_state_dict(dc["ema"])
            tts.dp = dp_new.eval().to(device)
            print(f"{name}: duration sampler from {dur[0]} (epoch {dc['epoch']}, val {dc['val']:.4f})", flush=True)
        pc = torch.load(pro, map_location="cpu", weights_only=False)
        pm_ = ProsodyCFM(**pc["model_config"])
        pm_.load_state_dict(pc["ema"])
        tts.prosody_cfm = pm_.eval().to(device)
        print(f"{name}: dp {ckpt}, prosody {pro} (epoch {pc['epoch']}, val {pc['val_loss']:.4f})", flush=True)
        if hift is None:
            hift = cfg["hift"].eval().to(device)
            hift.load_state_dict(torch.load(a.hift, map_location="cpu"))
        t0 = time.time()
        for r in refs:
            spk = torch.tensor([r["spk_emb"]], dtype=torch.float32, device=device)
            dec = mean_of[r["speaker"]].to(device) if a.decoder_spk == "mean" else None
            d = os.path.join(a.out, "wavs", name, r["speaker"], r["id"])
            os.makedirs(d, exist_ok=True)
            for k, f in enumerate(feats):
                torch.manual_seed(a.seed + k)
                with torch.no_grad():
                    out = tts.synthesise(
                        x=f["x"], x_lengths=torch.tensor([f["x"].shape[1]], device=device), lang=f["lang"], tone=f["tone"], word_pos=f["word_pos"],
                        syllable_pos=f["syllable_pos"], spk_embed=spk, n_timesteps=a.flow_steps, length_scale=a.length_scale,
                        dp_temperature=a.dp_temperature, dp_pause_temperature=a.dp_pause_temperature, dp_pause_mask=f["pause"].unsqueeze(0),
                        prosody_strength=a.prosody_strength, prosody_kwargs=dict(n_steps=10, cfg_scale=0.0, temperature=a.prosody_temperature),
                        decoder_spk_embed=dec,
                    )  # fmt: skip
                    wav, _ = hift.inference(out["mel"])
                dur_tok = out["attn"].squeeze(0).squeeze(0).sum(-1).cpu().numpy()  # frames per token
                pause_fr = float(dur_tok[f["pause"].cpu().numpy()].sum())
                path = os.path.join("wavs", name, r["speaker"], r["id"], f"s{k:02d}.wav")
                sf.write(os.path.join(a.out, path), wav.squeeze().cpu().numpy(), 24000)
                res.write(json.dumps({"model": name, "speaker": r["speaker"], "ref": r["id"], "sid": k, "frames": int(dur_tok.sum()), "pause_frames": pause_fr,
                                      "speech_frames": float(dur_tok.sum() - pause_fr), "intended": f["intended"], "wav": path}, ensure_ascii=False) + "\n")  # fmt: skip
            res.flush()
        print(f"{name}: {len(refs) * len(feats)} renders in {time.time() - t0:.0f} s", flush=True)
        del tts
        torch.cuda.empty_cache()
    res.close()


def _f0(path):
    import librosa

    y, _ = librosa.load(path, sr=16000)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    ok = voiced & ~np.isnan(f0)
    if ok.sum() < 30:
        return None
    st = 12 * np.log2(f0[ok] / 100.0)  # semitones re 100 Hz
    return float(np.median(st)), float(st.std())


def stats(a):
    import multiprocessing as mp

    rows = [json.loads(line) for line in open(os.path.join(a.dir, "results.jsonl"), encoding="utf-8")]
    cache = os.path.join(a.dir, "f0.json")
    f0 = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [r["wav"] for r in rows if r["wav"] not in f0]
    if todo:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        f0[todo[0]] = _f0(os.path.join(a.dir, todo[0]))  # compile librosa's numba kernels once here, before the workers start
        todo = todo[1:]

        # ProcessPoolExecutor, not Pool: a dead worker raises BrokenProcessPool instead of hanging map() forever (seen twice on winrex2)
        with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(_f0, os.path.join(a.dir, w)): w for w in todo}
            for n, fu in enumerate(as_completed(futs), 1):
                f0[futs[fu]] = fu.result()
                if n % 200 == 0:
                    print(f"f0 {n}/{len(todo)}", flush=True)
                    json.dump(f0, open(cache, "w"))
        json.dump(f0, open(cache, "w"))
    for r in rows:
        v = f0.get(r["wav"])
        r["f0_med"], r["f0_spread"] = (v if v else (np.nan, np.nan))
        r["sec"] = r["frames"] / 50
        r["speech_sec"] = r["speech_frames"] / 50
        r["pause_sec"] = r["pause_frames"] / 50
    models = list(dict.fromkeys(r["model"] for r in rows))
    speakers = sorted({r["speaker"] for r in rows})
    metrics = [("sec", "log"), ("speech_sec", "log"), ("pause_sec", "abs"), ("f0_med", "abs"), ("f0_spread", "abs")]
    report = {}
    for m in models:
        rep = {}
        for key, kind in metrics:
            within, between, per_spk = [], [], {}
            for s in speakers:
                by_sid = {}
                for r in rows:
                    if r["model"] == m and r["speaker"] == s and np.isfinite(r[key]):
                        by_sid.setdefault(r["sid"], []).append(np.log(max(r[key], 1e-3)) if kind == "log" else r[key])
                sds = [np.std(v, ddof=1) for v in by_sid.values() if len(v) >= 3]
                per_spk[s] = float(np.mean(sds)) if sds else np.nan
                within += sds
            # between speakers: per sentence, spread of the per-speaker means
            sids = sorted({r["sid"] for r in rows})
            for k in sids:
                means = []
                for s in speakers:
                    v = [np.log(max(r[key], 1e-3)) if kind == "log" else r[key] for r in rows if r["model"] == m and r["speaker"] == s and r["sid"] == k and np.isfinite(r[key])]
                    if v:
                        means.append(np.mean(v))
                if len(means) >= 2:
                    between.append(np.std(means, ddof=1))
            rep[key] = {"within_ref": float(np.mean(within)), "between_spk": float(np.mean(between)), "per_speaker": per_spk}
        report[m] = rep
    json.dump(report, open(os.path.join(a.dir, "stats.json"), "w"), indent=1)
    unit = {"sec": "x100 = % (sd of log)", "speech_sec": "x100 = %", "pause_sec": "s", "f0_med": "semitones", "f0_spread": "semitones"}
    print(f"{len(rows)} renders, {len(speakers)} speakers, models {models}")
    print(f"{'metric':12s} " + " ".join(f"{m + ' within':>14s} {m + ' between':>14s}" for m in models) + "   unit")
    for key, _ in metrics:
        print(f"{key:12s} " + " ".join(f"{report[m][key]['within_ref']:14.4f} {report[m][key]['between_spk']:14.4f}" for m in models) + f"   {unit[key]}")
    print("\nwithin-reference spread per speaker (sd of log length x100 | sd of median F0 in semitones):")
    for s in speakers:
        print(f"  {s:12s} " + "  ".join(f"{m}: {100 * report[m]['sec']['per_speaker'][s]:5.1f}% | {report[m]['f0_med']['per_speaker'][s]:.2f} st" for m in models))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick-refs")
    p.add_argument("--tsv", required=True)
    p.add_argument("--source", action="append", required=True)
    p.add_argument("--speaker", action="append", required=True, help="speaker=n")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("render")
    p.add_argument("--out", required=True)
    p.add_argument("--refs", required=True)
    p.add_argument("--model", action="append", required=True, help="name=dp_ckpt::prosody_pt[::duration_pt]")
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "synth_flowdp.yaml"))
    p.add_argument("--flow-decoder", default=os.path.join(ROOT, "pretrained_models", "flow_decoder.pt"))
    p.add_argument("--hift", default=os.path.join(ROOT, "pretrained_models", "hift.pt"))
    p.add_argument("--sentences", default=os.path.join(ROOT, "scripts", "synth_sentences_yue.txt"))
    p.add_argument("--n-sentences", type=int, default=1000)
    p.add_argument("--decoder-spk", choices=["ref", "mean"], default="ref")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--length-scale", type=float, default=1.1)
    p.add_argument("--dp-temperature", type=float, default=0.3)
    p.add_argument("--dp-pause-temperature", type=float, default=1.0)
    p.add_argument("--prosody-temperature", type=float, default=0.5)
    p.add_argument("--prosody-strength", type=float, default=0.75)
    p = sub.add_parser("stats")
    p.add_argument("--dir", required=True)
    p.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    {"pick-refs": pick_refs, "render": render, "stats": stats}[a.cmd](a)


if __name__ == "__main__":
    main()
