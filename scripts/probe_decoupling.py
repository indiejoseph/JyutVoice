"""Where does a reference clip's delivery live? Render flat target voices with a DRAMATIC clip's x-vector put into one trained stage at a time.

    python scripts/probe_decoupling.py render --out tmp/probe --config configs/synth_flowdp.yaml \\
        --model swap=runs/dp_spkswap/ckpt/checkpoint_epoch=019.ckpt::runs/prosody_spkswap/prosody_cfm_best.pt \\
        --target yue-low-2=voices/yue-low-2.wav --target yue-high-1=voices/yue-high-1.wav --style actor_b=voices/actor_b.wav \\
        --sentences story.txt --pretrained pretrained_models
    python scripts/probe_decoupling.py stats --dir tmp/probe

Conditions (same seed per sentence everywhere; the frozen flow decoder always gets the TARGET's x-vector, except `style_all`):
  own         target vector in every stage (what the API does)
  dp          style vector in the duration sampler only
  dp_pro      style vector in the duration sampler and ProsodyCFM
  enc_dp_pro  style vector in the text encoder, duration sampler and ProsodyCFM (the 2026-10-24 style swap)
  style_all   style vector everywhere, decoder too (the dramatic voice itself: the ceiling)
each (except style_all) without and with a decoder prompt: the target clip's own mel + flow-encoder states (`prompt_feat` / `prompt_h`), which gives the
frozen decoder the target's real voice in context.

`stats` reports per model x target x condition: length and pause time, speaking rate, median F0 (semitones re 55 Hz), F0 spread within the utterance
(sd of semitones over voiced frames) and its 10-90% range, energy spread (dB sd over voiced frames), CAMPPlus similarity to the target clip and to the
style clip. Reading: a stage that carries delivery moves pace / F0 spread when it gets the style vector; register leakage shows as median F0 moving toward
the style voice (that is the case for a 1-d `f0_ref`), timbre leakage as similarity moving from the target to the style clip.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

CONDITIONS = {  # name: stages that get the style vector
    "own": (),
    "dp": ("dp",),
    "dp_pro": ("dp", "prosody"),
    "enc_dp_pro": ("encoder", "dp", "prosody"),
    "style_all": ("encoder", "dp", "prosody", "decoder"),
}


def load_wav(path, sr):
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def voice_features(path, ff, models, max_prompt_sec):
    """x-vector (192,), and the decoder prompt (mel (T, 80), flow-encoder states (T, 80)) of one clip, cut to `max_prompt_sec`."""
    import torch

    from jyutvoice.utils.audio import mel_spectrogram

    a16 = load_wav(path, 16000)
    spk = np.asarray(ff.get_spk_embedding(a16, models["spk"]), np.float32)
    token, token_len = ff.extract_speech_token(a16, models["tok"])
    h = ff.get_decoder_hidden_state(token, token_len, models["flow"], "cpu").squeeze(0)
    n_tok = int(token.shape[1])
    a24 = load_wav(path, 24000)[: n_tok * 960]
    mel = mel_spectrogram(torch.from_numpy(a24).unsqueeze(0), 1920, 80, 24000, 480, 1920, 0, 8000, center=False).squeeze(0).T
    n = min(mel.shape[0], h.shape[0], int(max_prompt_sec * 50))
    return spk, mel[:n].float(), h[:n].float()


def _features_for(sentences, device):
    """Model inputs per sentence, built exactly as scripts/eval_ref_sensitivity.py builds them (pydips coarse segmentation, add_blank, pause mask)."""
    import torch

    from jyutvoice.text import _symbol_to_id, text_to_sequence
    from jyutvoice.text.cantonese.readings import cleaned, default_jyutping
    from jyutvoice.text.symbols import punctuations
    from jyutvoice.text.text_processor import normalize_text, segment_mixed
    from jyutvoice.utils.utils import intersperse
    from pydips import BertModel

    ws = BertModel()
    punct_ids = torch.tensor(sorted({_symbol_to_id[p] for p in punctuations if p in _symbol_to_id}), device=device)
    feats = []
    for s in sentences:
        text = " ".join(segment_mixed(normalize_text(s, "yue"), lambda t: ws.cut(t, mode="coarse")))
        ids, tones, word_pos, syl_pos, lang = text_to_sequence(text, "yue")[:5]
        t = lambda v: torch.tensor([intersperse(v, 0)], device=device)  # noqa: E731
        x = t(ids)
        pm = torch.isin(x[0], punct_ids)
        pm[:3] = True
        pm[-3:] = True
        feats.append(dict(x=x, lang=t(lang), tone=t(tones), word_pos=t(word_pos), syllable_pos=t(syl_pos), pause=pm, text=text,
                          n_syl=len([j for j in default_jyutping(cleaned(text)) if j not in punctuations])))  # fmt: skip
    return feats


def do_render(a):
    import soundfile as sf
    import torch

    from jyutvoice.models.prosody_cfm import ProsodyCFM
    from jyutvoice.utils import flow_features as ff
    from synth_compare import build_tts

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    models = dict(spk=ff.load_spk_embedding_model(os.path.join(a.pretrained, "campplus.onnx")),
                  tok=ff.load_speech_tokenizer(os.path.join(a.pretrained, "speech_tokenizer_v2.onnx")),
                  flow=ff.load_flow_encoder(os.path.join(a.pretrained, "flow_encoder.pt"), "cpu"))  # fmt: skip
    voices = {}
    for spec in a.target + [a.style]:
        name, path = spec.split("=", 1)
        voices[name] = dict(path=os.path.abspath(path), feat=voice_features(path, ff, models, a.prompt_sec))
    style = a.style.split("=", 1)[0]
    targets = [s.split("=", 1)[0] for s in a.target]
    sentences = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip()]
    feats = _features_for(sentences, device)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"args": vars(a), "sentences": sentences, "targets": targets, "style": style, "voices": {k: v["path"] for k, v in voices.items()},
               "conditions": CONDITIONS}, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)  # fmt: skip
    res = open(os.path.join(a.out, "results.jsonl"), "w", encoding="utf-8")
    hift = None
    vec = lambda n: torch.tensor(voices[n]["feat"][0], device=device).unsqueeze(0)  # noqa: E731
    for spec in a.model:
        mname, rest = spec.split("=", 1)
        ckpt, pro = rest.split("::")
        tts, cfg = build_tts(a.config, ckpt, a.flow_decoder, 0, device)
        pc = torch.load(pro, map_location="cpu", weights_only=False)
        pm = ProsodyCFM(**pc["model_config"])
        pm.load_state_dict(pc["ema"])
        tts.prosody_cfm = pm.eval().to(device)
        if hift is None:
            hift = cfg["hift"].eval().to(device)
            hift.load_state_dict(torch.load(a.hift, map_location="cpu"))
        t0 = time.time()
        for tgt in targets:
            _, p_mel, p_h = voices[tgt]["feat"]
            for cond, stages in CONDITIONS.items():
                for prompt in ((False,) if cond == "style_all" else (False, True)):
                    d = os.path.join(a.out, "wavs", mname, tgt, cond + ("+prompt" if prompt else ""))
                    os.makedirs(d, exist_ok=True)
                    kw = {f"{st}_spk_embed": vec(style) for st in stages}
                    if prompt:
                        kw.update(prompt_feat=p_mel.unsqueeze(0).to(device), prompt_h=p_h.unsqueeze(0).to(device))
                    for k, f in enumerate(feats):
                        torch.manual_seed(a.seed + k)
                        with torch.no_grad():
                            out = tts.synthesise(
                                x=f["x"], x_lengths=torch.tensor([f["x"].shape[1]], device=device), lang=f["lang"], tone=f["tone"], word_pos=f["word_pos"],
                                syllable_pos=f["syllable_pos"], spk_embed=vec(tgt), n_timesteps=a.flow_steps, length_scale=a.length_scale,
                                dp_temperature=a.dp_temperature, dp_pause_temperature=a.dp_pause_temperature, dp_pause_mask=f["pause"].unsqueeze(0),
                                prosody_strength=a.prosody_strength, prosody_kwargs=dict(n_steps=10, cfg_scale=0.0, temperature=a.prosody_temperature), **kw,
                            )  # fmt: skip
                            wav, _ = hift.inference(out["mel"])
                        dur_tok = out["attn"].squeeze(0).squeeze(0).sum(-1).cpu().numpy()
                        pause_fr = float(dur_tok[f["pause"].cpu().numpy()].sum())
                        path = os.path.join(os.path.relpath(d, a.out), f"s{k:02d}.wav")
                        sf.write(os.path.join(a.out, path), wav.squeeze().cpu().numpy(), 24000)
                        res.write(json.dumps({"model": mname, "target": tgt, "cond": cond, "prompt": prompt, "sid": k, "frames": int(dur_tok.sum()),
                                              "pause_frames": pause_fr, "n_syl": f["n_syl"], "wav": path}) + "\n")  # fmt: skip
                res.flush()
        print(f"{mname}: done in {time.time() - t0:.0f} s", flush=True)
        del tts
        torch.cuda.empty_cache()
    res.close()


def _measure(args):
    """(median F0 st re 55 Hz, F0 sd st, F0 10-90% range st, energy sd dB) over voiced frames of one wav."""
    import librosa

    path = args
    y, _ = librosa.load(path, sr=16000)
    f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    st = 12 * np.log2(f0[vflag & np.isfinite(f0)] / 55.0)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0][: len(vflag)]
    e = 20 * np.log10(rms[vflag[: len(rms)]] + 1e-5)
    if len(st) < 10:
        return [None] * 4
    return [float(np.median(st)), float(np.std(st)), float(np.percentile(st, 90) - np.percentile(st, 10)), float(np.std(e))]


def do_stats(a):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    from jyutvoice.utils import flow_features as ff

    meta = json.load(open(os.path.join(a.dir, "meta.json"), encoding="utf-8"))
    rows = [json.loads(line) for line in open(os.path.join(a.dir, "results.jsonl"), encoding="utf-8")]
    cache_p = os.path.join(a.dir, "measures.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    todo = sorted({r["wav"] for r in rows} - set(cache)) + [v for v in meta["voices"].values() if v not in cache]
    full = lambda w: w if os.path.isabs(w) else os.path.join(a.dir, w)  # noqa: E731
    _measure(full(todo[0]) if todo else next(iter(meta["voices"].values())))  # numba warm-up in the parent before the pool
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        for w, m in zip(todo, ex.map(_measure, [full(w) for w in todo])):
            cache[w] = m
    json.dump(cache, open(cache_p, "w"))
    spk = ff.load_spk_embedding_model(os.path.join(a.pretrained, "campplus.onnx"))
    emb = lambda p: (lambda v: v / np.linalg.norm(v))(np.asarray(ff.get_spk_embedding(load_wav(p, 16000), spk), np.float32))  # noqa: E731
    ref = {k: emb(v) for k, v in meta["voices"].items()}
    print("reference clips: median F0 st | F0 sd st | 10-90% range st | energy sd dB")
    for k, v in meta["voices"].items():
        m = cache[v]
        print(f"  {k:12s} " + " | ".join("-" if x is None else f"{x:5.2f}" for x in m))
    style = meta["style"]
    agg = {}
    for r in rows:
        key = (r["model"], r["target"], r["cond"] + ("+prompt" if r["prompt"] else ""))
        e = emb(os.path.join(a.dir, r["wav"]))
        m = cache[r["wav"]]
        g = agg.setdefault(key, {k: [] for k in ("sec", "pause", "rate", "f0med", "f0sd", "f0rng", "esd", "sim_t", "sim_s")})
        g["sec"].append(r["frames"] / 50)
        g["pause"].append(r["pause_frames"] / 50)
        g["rate"].append(r["n_syl"] / max(0.1, (r["frames"] - r["pause_frames"]) / 50))
        for k, x in zip(("f0med", "f0sd", "f0rng", "esd"), m):
            if x is not None:
                g[k].append(x)
        g["sim_t"].append(float(e @ ref[r["target"]]))
        g["sim_s"].append(float(e @ ref[style]))
    out = {"|".join(k): {kk: float(np.mean(v)) for kk, v in g.items()} for k, g in agg.items()}
    json.dump(out, open(os.path.join(a.dir, "stats.json"), "w"), indent=1)
    cols = ("sec", "pause", "rate", "f0med", "f0sd", "f0rng", "esd", "sim_t", "sim_s")
    print(f"\n{'model':10s} {'target':11s} {'condition':20s} " + " ".join(f"{c:>6s}" for c in cols))
    print("  (sec, pause = seconds; rate = syllables/s of speech; f0med/f0sd/f0rng = semitones; esd = dB; sim_t / sim_s = CAMPPlus to target / style clip)")
    order = lambda c: list(CONDITIONS).index(c.split("+")[0]) if c.split("+")[0] in CONDITIONS else len(CONDITIONS)  # noqa: E731  (steer conditions last)
    for (mname, tgt, cond), g in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], order(kv[0][2]), kv[0][2])):
        print(f"{mname:10s} {tgt:11s} {cond:20s} " + " ".join(f"{np.mean(g[c]):6.2f}" for c in cols))


def do_cross(a):
    """Resynthesis cross: the REAL flow-encoder states of each clip (no trained stage at all) decoded with each voice's x-vector. Answers whether the
    decoder features can carry a delivery (pitch movement) at all, or whether the frozen decoder takes it from the x-vector."""
    import soundfile as sf
    import torch
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.utils import flow_features as ff

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    models = dict(spk=ff.load_spk_embedding_model(os.path.join(a.pretrained, "campplus.onnx")),
                  tok=ff.load_speech_tokenizer(os.path.join(a.pretrained, "speech_tokenizer_v2.onnx")),
                  flow=ff.load_flow_encoder(os.path.join(a.pretrained, "flow_encoder.pt"), "cpu"))  # fmt: skip
    voices = {s.split("=", 1)[0]: s.split("=", 1)[1] for s in a.voice}
    feat = {k: voice_features(v, ff, models, 1e9) for k, v in voices.items()}
    with open(a.config) as f:
        cfg = load_hyperpyyaml(f)
    tts = cfg["tts"]
    tts.load_state_dict(torch.load(a.flow_decoder, map_location="cpu"), strict=False)
    tts = tts.eval().to(device)
    hift = cfg["hift"].eval().to(device)
    hift.load_state_dict(torch.load(a.hift, map_location="cpu"))
    os.makedirs(os.path.join(a.out, "cross"), exist_ok=True)
    rows = []
    for hv in voices:
        h = feat[hv][2].T.unsqueeze(0).to(device)  # (1, 80, T)
        for sv in voices:
            c = tts.spk_embed_affine_layer(torch.nn.functional.normalize(torch.tensor(feat[sv][0], device=device).unsqueeze(0), dim=1))
            torch.manual_seed(a.seed)
            with torch.no_grad():
                mel, _ = tts.decoder(mu=h, mask=torch.ones(1, 1, h.shape[2], device=device), spks=c, cond=torch.zeros_like(h), n_timesteps=10, temperature=1.0)
                wav, _ = hift.inference(mel)
            path = os.path.join("cross", f"h_{hv}__spk_{sv}.wav")
            sf.write(os.path.join(a.out, path), wav.squeeze().cpu().numpy(), 24000)
            rows.append((hv, sv, path))
    spk = models["spk"]
    emb = lambda p: (lambda v: v / np.linalg.norm(v))(np.asarray(ff.get_spk_embedding(load_wav(p, 16000), spk), np.float32))  # noqa: E731
    ref = {k: emb(v) for k, v in voices.items()}
    print("clip        : median F0 st | F0 sd | 10-90% range")
    for k, v in voices.items():
        m = _measure(v)
        print(f"  {k:12s} {m[0]:6.2f} {m[1]:6.2f} {m[2]:6.2f}")
    print(f"\n{'features of':12s} {'decoder voice':14s} {'f0med':>6s} {'f0sd':>6s} {'f0rng':>6s}  " + " ".join(f"sim_{k[:8]:>8s}" for k in voices))
    for hv, sv, path in rows:
        m = _measure(os.path.join(a.out, path))
        e = emb(os.path.join(a.out, path))
        print(f"{hv:12s} {sv:14s} {m[0]:6.2f} {m[1]:6.2f} {m[2]:6.2f}  " + " ".join(f"{float(e @ ref[k]):12.2f}" for k in voices))


def _clip_f0(args):
    """(id, F0 median st, F0 sd st) of one dataset clip given as (id, float32 array, sample rate)."""
    import librosa

    cid, y, sr = args
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    st = 12 * np.log2(f0[vflag & np.isfinite(f0)] / 55.0)
    return (cid, None, None) if len(st) < 50 else (cid, float(np.median(st)), float(np.std(st)))


def do_direction(a):
    """Within-speaker style direction from the actor's own clips: unit(mean(unit g) of the most varied F0 clips - mean(unit g) of the flattest).
    Same speaker on both sides, so identity cancels and what is left is the part of the x-vector that moves with delivery. A control direction from a
    random split of the same clips (same speaker, no delivery contrast) tells a delivery effect from a plain 'any nudge' effect."""
    import glob
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    from datasets import load_from_disk

    shards = sorted(glob.glob(os.path.join(a.shards, "shard_*")))[:: a.shard_step]
    ids, embs, todo = [], {}, []
    for sh in shards:
        d = load_from_disk(sh)
        for r in d:
            if not (a.min_sec <= r["duration"] <= a.max_sec):
                continue
            embs[r["id"]] = np.asarray(r["spk_emb"], np.float32)
            todo.append((r["id"], np.asarray(r["audio"]["array"], np.float32), r["audio"]["sampling_rate"]))
    print(f"{len(todo)} clips from {len(shards)} shards", flush=True)
    _clip_f0(todo[0])
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        res = [r for r in ex.map(_clip_f0, todo, chunksize=8) if r[1] is not None]
    ids = [r[0] for r in res]
    med = np.array([r[1] for r in res])
    sd = np.array([r[2] for r in res])
    G = np.stack([embs[i] / np.linalg.norm(embs[i]) for i in ids])
    lo_t, hi_t = np.quantile(sd, [a.quantile, 1 - a.quantile])
    hi, lo = sd >= hi_t, sd <= lo_t
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    drama = unit(G[hi].mean(0) - G[lo].mean(0))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ids))
    half = np.zeros(len(ids), bool)
    half[perm[: len(ids) // 2]] = True
    rand = unit(G[half].mean(0) - G[~half].mean(0))
    centre = unit(G.mean(0))
    proj = G @ drama
    print(f"F0 sd: all {sd.mean():.2f} | high group (>= {hi_t:.2f}) n={hi.sum()} mean {sd[hi].mean():.2f}, median F0 {np.median(med[hi]):.2f} st | "
          f"low group (<= {lo_t:.2f}) n={lo.sum()} mean {sd[lo].mean():.2f}, median F0 {np.median(med[lo]):.2f} st")  # fmt: skip
    print(f"|mean_high - mean_low| = {np.linalg.norm(G[hi].mean(0) - G[lo].mean(0)):.3f}, random-split gap {np.linalg.norm(G[half].mean(0) - G[~half].mean(0)):.3f}")
    print(f"cos(drama, actor centre) {drama @ centre:+.3f}, cos(drama, rand) {drama @ rand:+.3f}")
    print(f"corr(projection on drama, F0 sd) {np.corrcoef(proj, sd)[0, 1]:+.3f}, corr(projection, F0 median) {np.corrcoef(proj, med)[0, 1]:+.3f}")
    np.savez(a.out, drama=drama, rand=rand, centre=centre, ids=np.array(ids), f0sd=sd, f0med=med, proj=proj)


def do_steer(a):
    """Zero-training decoder levers. (a) g_dec = unit(unit(g_target) + alpha * direction) with the target's own vector in every trained stage, for the
    drama direction and the random-split control; (b) decoder prompts: the target's own clip at two lengths, and another voice's clip (cross-speaker)."""
    import soundfile as sf
    import torch

    from jyutvoice.models.prosody_cfm import ProsodyCFM
    from jyutvoice.utils import flow_features as ff
    from synth_compare import build_tts

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    models = dict(spk=ff.load_spk_embedding_model(os.path.join(a.pretrained, "campplus.onnx")),
                  tok=ff.load_speech_tokenizer(os.path.join(a.pretrained, "speech_tokenizer_v2.onnx")),
                  flow=ff.load_flow_encoder(os.path.join(a.pretrained, "flow_encoder.pt"), "cpu"))  # fmt: skip
    dirs = np.load(a.directions)
    paths = {s.split("=", 1)[0]: os.path.abspath(s.split("=", 1)[1]) for s in a.target + a.prompt_target + [a.style]}
    feats_v = {k: voice_features(p, ff, models, 1e9) for k, p in paths.items()}
    sentences = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip()]
    feats = _features_for(sentences, device)
    style = a.style.split("=", 1)[0]
    jobs = []  # (target, condition, decoder vector, prompt mel, prompt h)
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    for tgt in [s.split("=", 1)[0] for s in a.target]:
        g = unit(feats_v[tgt][0])
        for alpha in a.alphas:
            jobs.append((tgt, f"drama_a{alpha:.1f}", unit(g + alpha * dirs["drama"]), None, None))
        for alpha in a.rand_alphas:
            jobs.append((tgt, f"rand_a{alpha:.1f}", unit(g + alpha * dirs["rand"]), None, None))
        _, pm, ph = feats_v[tgt]
        n = int(a.prompt_sec[0] * 50)
        for alpha in a.prompt_alphas:
            jobs.append((tgt, f"drama_a{alpha:.1f}+prompt", unit(g + alpha * dirs["drama"]), pm[:n], ph[:n]))
    for tgt in [s.split("=", 1)[0] for s in a.prompt_target]:
        g = unit(feats_v[tgt][0])
        jobs.append((tgt, "own", g, None, None))
        _, pm, ph = feats_v[tgt]
        for sec in a.prompt_sec:
            n = min(int(sec * 50), pm.shape[0])
            jobs.append((tgt, f"prompt_own_{n / 50:.0f}s", g, pm[:n], ph[:n]))
        _, sm, sh = feats_v[style]
        n = int(a.prompt_sec[0] * 50)
        jobs.append((tgt, f"prompt_{style}_{n / 50:.0f}s", g, sm[:n], sh[:n]))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"args": vars(a), "sentences": sentences, "targets": sorted({j[0] for j in jobs}), "style": style, "voices": paths,
               "conditions": sorted({j[1] for j in jobs})}, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)  # fmt: skip
    ckpt, pro = a.model.split("::")
    tts, cfg = build_tts(a.config, ckpt, a.flow_decoder, 0, device)
    pc = torch.load(pro, map_location="cpu", weights_only=False)
    pmod = ProsodyCFM(**pc["model_config"])
    pmod.load_state_dict(pc["ema"])
    tts.prosody_cfm = pmod.eval().to(device)
    hift = cfg["hift"].eval().to(device)
    hift.load_state_dict(torch.load(a.hift, map_location="cpu"))
    res = open(os.path.join(a.out, "results.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    for tgt, cond, gdec, pm, ph in jobs:
        d = os.path.join(a.out, "wavs", tgt, cond)
        os.makedirs(d, exist_ok=True)
        kw = dict(decoder_spk_embed=torch.tensor(gdec, device=device).unsqueeze(0))
        if pm is not None:
            kw.update(prompt_feat=pm.unsqueeze(0).to(device), prompt_h=ph.unsqueeze(0).to(device))
        for k, f in enumerate(feats):
            torch.manual_seed(a.seed + k)
            with torch.no_grad():
                out = tts.synthesise(
                    x=f["x"], x_lengths=torch.tensor([f["x"].shape[1]], device=device), lang=f["lang"], tone=f["tone"], word_pos=f["word_pos"],
                    syllable_pos=f["syllable_pos"], spk_embed=torch.tensor(feats_v[tgt][0], device=device).unsqueeze(0), n_timesteps=10,
                    length_scale=a.length_scale, dp_temperature=0.3, dp_pause_temperature=1.0, dp_pause_mask=f["pause"].unsqueeze(0),
                    prosody_strength=0.75, prosody_kwargs=dict(n_steps=10, cfg_scale=0.0, temperature=0.5), **kw,
                )  # fmt: skip
                wav, _ = hift.inference(out["mel"])
            dur_tok = out["attn"].squeeze(0).squeeze(0).sum(-1).cpu().numpy()
            path = os.path.join("wavs", tgt, cond, f"s{k:02d}.wav")
            sf.write(os.path.join(a.out, path), wav.squeeze().cpu().numpy(), 24000)
            res.write(json.dumps({"model": "swap", "target": tgt, "cond": cond, "prompt": False, "sid": k, "frames": int(dur_tok.sum()),
                                  "pause_frames": float(dur_tok[f["pause"].cpu().numpy()].sum()), "n_syl": f["n_syl"], "wav": path}) + "\n")  # fmt: skip
        res.flush()
    res.close()
    print(f"steer: {len(jobs)} conditions in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("direction")
    p.add_argument("--shards", required=True, help="the actor's dataset shards (load_from_disk dirs with audio + spk_emb)")
    p.add_argument("--out", required=True, help=".npz")
    p.add_argument("--shard-step", type=int, default=8)
    p.add_argument("--min-sec", type=float, default=5.0)
    p.add_argument("--max-sec", type=float, default=15.0)
    p.add_argument("--quantile", type=float, default=0.2)
    p.add_argument("--jobs", type=int, default=40)
    p = sub.add_parser("steer")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, help="dp_ckpt::prosody_pt")
    p.add_argument("--directions", required=True, help=".npz from `direction`")
    p.add_argument("--target", action="append", required=True, help="name=wav: flat voices for the alpha sweep")
    p.add_argument("--prompt-target", action="append", default=[], help="name=wav: voices for the decoder-prompt test")
    p.add_argument("--style", required=True, help="name=wav: the actor clip (similarity reference and cross-speaker prompt)")
    p.add_argument("--sentences", required=True)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    p.add_argument("--rand-alphas", type=float, nargs="+", default=[0.4, 0.8])
    p.add_argument("--prompt-alphas", type=float, nargs="+", default=[0.0, 0.4, 0.8])
    p.add_argument("--prompt-sec", type=float, nargs="+", default=[6.0, 15.0])
    p.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "synth_flowdp.yaml"))
    p.add_argument("--flow-decoder", default=os.path.join(ROOT, "pretrained_models", "flow_decoder.pt"))
    p.add_argument("--hift", default=os.path.join(ROOT, "pretrained_models", "hift.pt"))
    p.add_argument("--length-scale", type=float, default=1.1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p = sub.add_parser("cross")
    p.add_argument("--out", required=True)
    p.add_argument("--voice", action="append", required=True, help="name=wav")
    p.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "synth_flowdp.yaml"))
    p.add_argument("--flow-decoder", default=os.path.join(ROOT, "pretrained_models", "flow_decoder.pt"))
    p.add_argument("--hift", default=os.path.join(ROOT, "pretrained_models", "hift.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p = sub.add_parser("render")
    p.add_argument("--out", required=True)
    p.add_argument("--model", action="append", required=True, help="name=dp_ckpt::prosody_pt")
    p.add_argument("--target", action="append", required=True, help="name=wav (a flat voice)")
    p.add_argument("--style", required=True, help="name=wav (the dramatic clip)")
    p.add_argument("--sentences", required=True)
    p.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"), help="campplus.onnx, speech_tokenizer_v2.onnx, flow_encoder.pt")
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "synth_flowdp.yaml"))
    p.add_argument("--flow-decoder", default=os.path.join(ROOT, "pretrained_models", "flow_decoder.pt"))
    p.add_argument("--hift", default=os.path.join(ROOT, "pretrained_models", "hift.pt"))
    p.add_argument("--prompt-sec", type=float, default=6.0)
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
    p.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    p.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    {"render": do_render, "stats": do_stats, "cross": do_cross, "direction": do_direction, "steer": do_steer}[a.cmd](a)


if __name__ == "__main__":
    main()
