"""Vocoded evaluation of an S1 student against the CFM teacher: the gates of docs/intmeanflow-decoder-plan.md section 3, per voice.

  render  the same acoustic output (same seed: same durations and ProsodyCFM draw) goes through the teacher decoder (`cfm10`, `cfm5`) and through the student decoder(s) (`s1_1@TAG` =
          one step, `s1_2@TAG` = two steps), then HiFT. Wavs land in <out>/wavs/<cond>/<voice>/<NN>.wav and one line per render in <out>/results.jsonl. A wav that exists is not rendered
          again, so the teacher conditions are rendered once and later checkpoints only add their own:

    python scripts/eval_s1_vocoded.py render --out tmp/s1_eval/run1 --student step4000=tmp/s1_eval/ckpt/student_step4000.pt --device cpu --threads 6

  score   per render: ASR character error rate against the input text (the public Qwen3-ASR endpoint; credentials from ~/projects/qwen3asr-analysis/.env, never printed; `--no-asr` skips it),
          CAMPPlus similarity to the voice's x-vector, DNSMOS (speechonnxmetrics), speech level, clipping, first / last 150 ms level, the mean log-mel difference to the same render of `cfm10` over
          mel bins 62-79 (4-8 kHz: the brightness gate) and over all bins, mel L1 to `cfm10`; then a per-condition and per-voice table and the gate verdicts (gates.json):

    python scripts/eval_s1_vocoded.py score --out tmp/s1_eval/run1

The voices are the plan's six distinct ones (yue-low-1, yue-high-1, yue-high-2, yue-low-2, zoeng, demo-1; `actor_b` is the same clip as zoeng) and the sentences the 20 Cantonese + 18 code-mixed lines of scripts/synth_sentences_*.txt.
A student is a state dict of the flow estimator with the `r` mixer: `ckpt.pt` of scripts/train_s1.py (key `student`) or its `student_estimator.pt`."""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

VOICES = {
    "yue-low-1": "playground/voices/yue-low-1.wav", "yue-high-1": "playground/voices/yue-high-1.wav", "yue-high-2": "playground/voices/yue-high-2.wav", "yue-low-2": "playground/voices/yue-low-2.wav",
    "zoeng": "playground/voices.local/zoeng.wav", "demo-1": "playground/voices.local/demo-1.wav",
}  # the plan's seventh voice `actor_b` (tmp/probe_decoupling/voices/actor_b.wav) is the SAME FILE as zoeng.wav (identical md5): six distinct voices, counted once
DB_PER_LOG_UNIT = 8.686  # natural-log magnitude mel: 20 log10(e) dB per unit
HF_FIRST_BIN = 62  # mel bin 62 of 80 (fmax 8 kHz) has its centre at 4.0 kHz (bin 40 would be 1.7 kHz)
GATES = dict(cer_points=0.3, dnsmos_margin=0.05, brightness_db=1.0, sim_drop=0.02, level_db=0.5, clip_extra=0.0005)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# metrics that need no model (tested in tests/test_eval_s1_vocoded.py)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def band_diff_db(mel, ref, first_bin=HF_FIRST_BIN):
    """Mean log-mel difference in dB between two (bins, frames) or (1, bins, frames) arrays over the bins from `first_bin` up (all frames of the shorter one); `first_bin=0` = all bins."""
    mel, ref = np.asarray(mel, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    mel, ref = mel.reshape(-1, mel.shape[-1]), ref.reshape(-1, ref.shape[-1])
    n = min(mel.shape[-1], ref.shape[-1])
    return float(DB_PER_LOG_UNIT * (mel[first_bin:, :n].mean() - ref[first_bin:, :n].mean()))


def speech_level_db(y, floor_db=-40.0):
    """RMS in dBFS of the samples within `floor_db` of the peak (speech, not the pauses)."""
    env = np.abs(np.asarray(y, dtype=np.float64))
    act = env[env > env.max() * 10 ** (floor_db / 20)] if env.size and env.max() > 0 else env
    return float(20 * np.log10(np.sqrt(np.mean(act**2)) + 1e-9)) if act.size else -180.0


def clip_fraction(y, limit=0.985):
    return float(np.mean(np.abs(np.asarray(y)) >= limit)) if len(y) else 0.0


def edge_levels_db(y, sr, ms=150):
    """(first, last) `ms` of the clip as RMS dBFS (a pad-frame breath shows up here)."""
    n = int(sr * ms / 1000)
    f = lambda x: float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-9)) if len(x) else -180.0  # noqa: E731
    return f(y[:n]), f(y[-n:])


def normalise_text(s):
    return "".join(ch.lower() for ch in s if ch.isalnum())


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def char_error_rate(reference, hypothesis):
    ref = normalise_text(reference)
    return edit_distance(ref, normalise_text(hypothesis)) / max(1, len(ref))


def bootstrap_ci(values, n=2000, seed=0):
    """(mean, 2.5%, 97.5%) of the mean of `values` by resampling."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, v.size).mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(rows, cond, ref_cond, field):
    """[(row[field] - ref_row[field])] for the rows of `cond` that have a `ref_cond` partner (same voice and sentence) and both values."""
    ref = {(r["voice"], r["sid"]): r for r in rows if r["cond"] == ref_cond}
    out = []
    for r in rows:
        if r["cond"] != cond:
            continue
        p = ref.get((r["voice"], r["sid"]))
        if p is not None and r.get(field) is not None and p.get(field) is not None:
            out.append(r[field] - p[field])
    return out


def gate_verdicts(rows, cond, base="cfm10", cheap="cfm5", gates=GATES):
    """The plan's section 3 gates for one student condition: dict of name -> (value, passed). `rows` carry cer, sim, dnsmos, hf4_db, rms_db, clip, t_decoder per render."""
    voices = sorted({r["voice"] for r in rows if r["cond"] == cond})
    out = {}
    d_cer = [100 * x for x in paired(rows, cond, base, "cer")]
    m, lo, hi = bootstrap_ci(d_cer)
    out["intelligibility: mean CER change vs cfm10 (points)"] = (m, bool(np.isfinite(m) and m <= gates["cer_points"]))
    d_mos = paired(rows, cond, base, "dnsmos")
    m, lo, hi = bootstrap_ci(d_mos)
    out[f"quality: DNSMOS overall change vs cfm10 (mean >= -{gates['dnsmos_margin']})"] = (m, bool(np.isfinite(m) and m >= -gates["dnsmos_margin"]))
    per_voice = {v: float(np.mean(paired([r for r in rows if r["voice"] == v], cond, base, "hf4_db") or [np.nan])) for v in voices}
    worst = max(per_voice.values(), key=abs) if per_voice else float("nan")
    out["brightness: worst voice, 4-8 kHz log-mel vs cfm10 (dB)"] = (worst, bool(np.isfinite(worst) and abs(worst) <= gates["brightness_db"]))
    sim = [r["sim"] for r in rows if r["cond"] == cond and r.get("sim") is not None]
    sim5 = [r["sim"] for r in rows if r["cond"] == cheap and r.get("sim") is not None]
    simb = [r["sim"] for r in rows if r["cond"] == base and r.get("sim") is not None]
    if sim and simb:
        m = float(np.mean(sim))
        out["timbre: similarity drop from cfm10 (and not below cfm5)"] = (float(np.mean(simb)) - m, bool(float(np.mean(simb)) - m <= gates["sim_drop"] and (not sim5 or m >= float(np.mean(sim5)))))
    d_lvl = paired(rows, cond, base, "rms_db")
    d_clip = paired(rows, cond, base, "clip")
    if d_lvl:
        out["level: speech level change vs cfm10 (dB) and no new clipping"] = (float(np.mean(d_lvl)), bool(abs(np.mean(d_lvl)) <= gates["level_db"] and np.mean(d_clip) <= gates["clip_extra"]))
    t = [r["t_decoder"] for r in rows if r["cond"] == cond and r.get("t_decoder")]
    tb = [r["t_decoder"] for r in rows if r["cond"] == base and r.get("t_decoder")]
    if t and tb:
        out["speed: decoder time ratio vs cfm10 (this machine)"] = (float(np.median(tb) / np.median(t)), bool(np.median(tb) / np.median(t) >= 2.0))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def load_student_state(path):
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd["student"] if isinstance(sd, dict) and "student" in sd else sd


def load_s2_estimator_state(path):
    """The estimator weights of an S2 model: `s2_estimator.pt` (a plain state dict), or a `ckpt.pt` / ContourEstimator state dict (keys `estimator.*`, the contour projection is dropped: no contour = no offset)."""
    import torch

    sd = torch.load(path, map_location="cpu")
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    if any(k.startswith("estimator.") for k in sd):
        sd = {k[len("estimator."):]: v for k, v in sd.items() if k.startswith("estimator.")}
    return sd


def render(a):
    import soundfile as sf
    import torch
    import torchaudio
    from hyperpyyaml import load_hyperpyyaml

    os.chdir(ROOT)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    from jyutvoice.text.text_processor import normalize_text, segment_mixed
    from jyutvoice.utils.onnx_infer import MeanFlowDecoder, extract_spk_embedding, load_flow_decoder, synthesise_wave, to_16k_mono
    from jyutvoice.utils.onnx_synth import OnnxAcousticModel, load_session, text_tokens

    cfg = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
    acoustic = OnnxAcousticModel(a.onnx_dir, use_gpu=False, threads=a.threads)
    add_blank = acoustic.manifest["add_blank"]
    teacher, affine = load_flow_decoder(cfg, "pretrained_models/flow_decoder.pt", dev)
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load("pretrained_models/hift.pt", map_location="cpu"))
    conds = {"cfm10": (teacher, 10), "cfm5": (teacher, 5)}
    for spec in a.student or []:
        tag, path = spec.split("=", 1)
        cfg_s = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
        dec, _ = load_flow_decoder(cfg_s, "pretrained_models/flow_decoder.pt", dev)
        dec.estimator.enable_meanflow().to(dev)
        dec.estimator.load_state_dict(load_student_state(path))
        dec.eval()
        for k in (int(x) for x in a.steps.split(",")):
            conds[f"s1_{k}@{tag}"] = (MeanFlowDecoder(dec), k)
    for spec in a.s2 or []:  # an S2 fine-tuned backbone used WITHOUT a contour (the product path: mu from the acoustic model), 10 steps like cfm10
        tag, path = spec.split("=", 1)
        cfg_s = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
        dec, _ = load_flow_decoder(cfg_s, "pretrained_models/flow_decoder.pt", dev)
        dec.estimator.load_state_dict(load_s2_estimator_state(path))
        dec.eval()
        conds[f"s2z@{tag}"] = (dec, 10)
    voices = {v: VOICES[v] for v in a.voices.split(",")} if a.voices else VOICES
    spk_model = load_session("pretrained_models/campplus.onnx", threads=1)
    xv = {}
    for v, p in voices.items():
        w, sr = torchaudio.load(os.path.join(ROOT, p))
        xv[v] = torch.nn.functional.normalize(extract_spk_embedding(spk_model, to_16k_mono(w, sr)), dim=1)
    read = lambda f, n: [l.strip() for l in open(os.path.join(ROOT, f), encoding="utf-8") if l.strip()][:n]  # noqa: E731
    sents = read("scripts/synth_sentences_yue.txt", a.n_yue) + read("scripts/synth_sentences_mixed.txt", a.n_mixed)
    prep = lambda t: " ".join(segment_mixed(normalize_text(t, "yue"), lambda s: [s]))  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "results.jsonl"), "a")
    t_start, n_new = time.time(), 0
    for v in voices:
        with torch.no_grad():
            c = affine(xv[v].to(dev))
        for si, s in enumerate(sents):
            tokens = text_tokens(prep(s), lang="yue", add_blank=add_blank)
            for cn, (dec, n_steps) in conds.items():
                path = os.path.join(a.out, "wavs", cn, v, "%02d.wav" % si)
                if os.path.exists(path):
                    continue
                wav, info = synthesise_wave(acoustic, dec, hift, xv[v], c, tokens, device=dev, seed=a.seed + si, n_timesteps=n_steps, length_scale=1.1, dp_temperature=0.3,
                                            dp_pause_temperature=1.0, prosody_temperature=0.5, prosody_strength=0.75, use_prosody=True, trim_edges=True)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                y = wav[0].cpu().numpy()
                sf.write(path, y, 24000)
                log.write(json.dumps(dict(cond=cn, voice=v, sid=si, text=s, frames=info["frames"], t_acoustic=info["t_acoustic"], t_decoder=info["t_decoder"], t_total=info["t_vocoder"],
                                          dur=len(y) / 24000, peak=float(np.abs(y).max()))) + "\n")
                log.flush()
                n_new += 1
        print(f"voice {v} done, {n_new} new renders, {time.time() - t_start:.0f} s", flush=True)
    print("DONE", flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

ASR_PUBLIC = "https://qwen3asr.argmax.tech/v1/audio/transcriptions"


def asr_transcribe(path, env, url=None, model="Qwen/Qwen3-ASR-1.7B"):
    """Transcribe one wav. Default: the public endpoint with the Cloudflare Access credentials in `env`; with `url` (a local server, e.g. the blackbox
    vLLM container on 127.0.0.1:18022 that serves the same R8 model as `qwen3-asr`) no credentials are sent."""
    import subprocess

    cmd = ["curl", "-s", "-m", "120", url or ASR_PUBLIC]
    if not url:
        cmd += ["-H", f"CF-Access-Client-Id: {env['CF_ACCESS_CLIENT_ID']}", "-H", f"CF-Access-Client-Secret: {env['CF_ACCESS_SECRET']}"]
    cmd += ["-F", f"file=@{path}", "-F", f"model={model}", "-F", "language=yue"]
    for _ in range(3):
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            return json.loads(r.stdout)["text"].strip()
        except Exception:  # noqa: BLE001
            pass
    return None


def score(a):
    import soundfile as sf
    import torch
    import torchaudio
    from concurrent.futures import ThreadPoolExecutor

    os.chdir(ROOT)
    from jyutvoice.utils.audio import mel_spectrogram
    from jyutvoice.utils.onnx_infer import extract_spk_embedding, to_16k_mono
    from jyutvoice.utils.onnx_synth import load_session

    latest = {}
    for line in open(os.path.join(a.out, "results.jsonl")):
        r = json.loads(line)
        latest[(r["cond"], r["voice"], r["sid"])] = r
    rows = [r for r in latest.values() if r["voice"] in VOICES]  # renders of a voice dropped from the list (actor_b = zoeng) are ignored
    wavp = lambda r: os.path.join(a.out, "wavs", r["cond"], r["voice"], "%02d.wav" % r["sid"])  # noqa: E731
    cache_p = os.path.join(a.out, "asr.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    if not a.no_asr:
        env = {}
        env_path = os.path.expanduser("~/projects/qwen3asr-analysis/.env")
        if os.path.exists(env_path):
            for line in open(env_path):
                if "=" in line and not line.startswith("#"):
                    k, v = line.strip().split("=", 1)
                    env[k] = v
        if a.asr_url or "CF_ACCESS_CLIENT_ID" in env:
            todo = [wavp(r) for r in rows if cache.get(wavp(r)) is None]  # a failed request (None) is retried, never kept
            with ThreadPoolExecutor(8) as ex:
                for p, t in zip(todo, ex.map(lambda p: asr_transcribe(p, env, a.asr_url, a.asr_model), todo)):
                    if t is not None:
                        cache[p] = t
            json.dump(cache, open(cache_p, "w"), ensure_ascii=False)
            print("ASR: %d transcripts missing after the run" % sum(cache.get(wavp(r)) is None for r in rows))
        else:
            print("no ASR credentials found: CER skipped")
    mos_p = os.path.join(a.out, "dnsmos.json")
    mos = json.load(open(mos_p)) if os.path.exists(mos_p) else {}
    if not a.no_dnsmos:
        from speechonnxmetrics import api as sm

        todo = [wavp(r) for r in rows if wavp(r) not in mos]
        for i in range(0, len(todo), 64):
            for p, s in zip(todo[i : i + 64], sm.score_batch(todo[i : i + 64], ["dnsmos"])):
                mos[p] = s.get("dnsmos.ovrl")
        json.dump(mos, open(mos_p, "w"))
    spk = load_session(os.path.join(ROOT, "pretrained_models/campplus.onnx"), threads=1)
    xv = {}
    for v in sorted({r["voice"] for r in rows}):
        w, sr = torchaudio.load(os.path.join(ROOT, VOICES[v]))
        xv[v] = torch.nn.functional.normalize(extract_spk_embedding(spk, to_16k_mono(w, sr)), dim=1)[0]
    mels = {}
    for r in rows:
        y, sr = sf.read(wavp(r), dtype="float32")
        t = torch.from_numpy(y)[None]
        mels[(r["cond"], r["voice"], r["sid"])] = mel_spectrogram(t)[0].numpy()
        e = torch.nn.functional.normalize(extract_spk_embedding(spk, to_16k_mono(t, sr)), dim=1)[0]
        r["sim"] = float(e @ xv[r["voice"]])
        r["rms_db"], r["clip"] = speech_level_db(y), clip_fraction(y)
        r["edge_first_db"], r["edge_last_db"] = edge_levels_db(y, sr)
        h = cache.get(wavp(r))
        r["cer"] = None if h is None else char_error_rate(r["text"], h)
        r["dnsmos"] = mos.get(wavp(r))
    for r in rows:
        ref = mels.get(("cfm10", r["voice"], r["sid"]))
        m = mels[(r["cond"], r["voice"], r["sid"])]
        if ref is None:
            r["hf4_db"] = r["level_db"] = r["mel_l1"] = None
            continue
        n = min(ref.shape[-1], m.shape[-1])
        r["hf4_db"], r["level_db"], r["mel_l1"] = band_diff_db(m, ref), band_diff_db(m, ref, 0), float(np.abs(ref[:, :n] - m[:, :n]).mean())
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cond"]].append(r)
    mean = lambda rs, k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else float("nan")  # noqa: E731
    print("%-18s %5s %7s %7s %7s %9s %7s %7s %8s %8s" % ("cond", "n", "CER%", "sim", "DNSMOS", "level dB", "clip%", "melL1", "hf4 dB", "dec s"))
    for cn in sorted(by, key=lambda c: (not c.startswith("cfm"), c)):
        rs = by[cn]
        print("%-18s %5d %7.2f %7.4f %7.3f %9.2f %7.3f %7.3f %+8.2f %8.3f" % (cn, len(rs), 100 * mean(rs, "cer"), mean(rs, "sim"), mean(rs, "dnsmos"), mean(rs, "rms_db"), 100 * mean(rs, "clip"),
              mean(rs, "mel_l1"), mean(rs, "hf4_db"), float(np.median([r["t_decoder"] for r in rs]))))
    voices = sorted({r["voice"] for r in rows})
    print("\nbrightness (4-8 kHz, mean log-mel vs the same render of cfm10, dB) per voice")
    print("%-18s " % "cond" + " ".join("%10s" % v for v in voices))
    for cn in sorted(by):
        if cn != "cfm10":
            print("%-18s " % cn + " ".join("%+10.2f" % mean([r for r in by[cn] if r["voice"] == v], "hf4_db") for v in voices))
    print("\nCER% per voice")
    print("%-18s " % "cond" + " ".join("%10s" % v for v in voices))
    for cn in sorted(by):
        print("%-18s " % cn + " ".join("%10.2f" % (100 * mean([r for r in by[cn] if r["voice"] == v], "cer")) for v in voices))
    verdicts = {}
    for cn in sorted(by):
        if cn.startswith("s1_"):
            verdicts[cn] = gate_verdicts(rows, cn)
            print(f"\ngates for {cn} (S1: within 0.3 CER points, DNSMOS CI contains 0, 4-8 kHz within 1 dB on every voice, timbre, level, >= 2x faster)")
            for name, (val, ok) in verdicts[cn].items():
                print("  %-4s %-66s %+9.3f" % ("PASS" if ok else ("N/A" if not np.isfinite(val) else "FAIL"), name, val))  # N/A: not scored (no ASR with --no-asr), neither a pass nor a fail
    json.dump(dict(rows=rows, gates={c: {k: [v[0], v[1]] for k, v in d.items()} for c, d in verdicts.items()}), open(os.path.join(a.out, "gates.json"), "w"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--out", required=True)
    r.add_argument("--student", action="append", help="TAG=PATH of a student state dict (repeatable)")
    r.add_argument("--s2", action="append", help="TAG=PATH of an S2 model (s2_estimator.pt or ckpt.pt): rendered as `s2z@TAG`, 10 steps, no contour (repeatable)")
    r.add_argument("--steps", default="1,2", help="student step counts to render")
    r.add_argument("--voices", default=None, help="comma-separated subset of the six")
    r.add_argument("--device", default="cpu")
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--n_yue", type=int, default=20)
    r.add_argument("--n_mixed", type=int, default=18)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--onnx_dir", default="onnx_models_zjg_full")
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--no-asr", action="store_true")
    s.add_argument("--asr-url", default=None, help="a local OpenAI-style transcription URL (no credentials); default = the public endpoint")
    s.add_argument("--asr-model", default="Qwen/Qwen3-ASR-1.7B", help="model name sent to the server (qwen3-asr for the local container)")
    s.add_argument("--no-dnsmos", action="store_true")
    a = ap.parse_args()
    render(a) if a.cmd == "render" else score(a)


if __name__ == "__main__":
    main()
