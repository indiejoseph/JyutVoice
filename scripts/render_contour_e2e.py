"""End-to-end test of the contour path on REAL TEXT, the one the S2 gate of docs/intmeanflow-decoder-plan.md section 3 (row 4) waited for: text -> the service's front end and
acoustic ONNX model (so `mu` is what production feeds the decoder) -> a contour sampled by the trained contour head (no speaker input) -> the contour-following decoder (T2 = the
S2 teacher, or an S3 student, 1-2 steps) -> HiFT, next to the production teacher (`cfm10`, no contour) on the same `mu`, x-vector and seed.

Two steps, because the front end (pydips, the Cantonese normaliser) lives in the API image and the contour head needs `lightning`, which only the dev environment has:

  plan    (in the API image, e.g. `docker run --rm --user $(id -u):$(id -g) --entrypoint python -v $PWD:/work -w /work -e PYTHONPATH=/work jyutvoice-api:cpu scripts/render_contour_e2e.py plan ...`)
          for every (voice, sentence): tokens, the acoustic model's `mu_y` / `mu_y_mean` / frame counts, the text encoder states and the x-vector -> <out>/plan/<voice>_<NN>.npz
  render  (dev environment) the contour head, the decoders and the vocoder over the plan -> <out>/wavs/<cond>/<voice>/<NN>.wav, <out>/results.jsonl (the layout of
          `scripts/eval_s1_vocoded.py score`), the sampled contours in <out>/ctr/<expr>/<voice>/<NN>.npy

Conditions of `render`: `cfm10` (production, no contour), `t2_<expr>` (T2, 10 steps, CFG 0.7), `s3<tag>_<expr>_<k>` (S3 student `tag`, k steps), where <expr> is `none` (no expressiveness
target), the target F0 sd in semitones, optionally `xg<gain>` (the f0 channel of the sampled contour times that gain, clamped to +-12 st like the training data), or `off` (no
contour is passed at all: the T2 / student decoder without its contour input, which must reproduce the teacher: a sanity condition).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ACOUSTIC_KW = dict(dp_temperature=0.3, dp_pause_temperature=1.0, prosody_temperature=0.5, prosody_strength=0.75, use_prosody=True)  # the API's defaults
VOICES = None  # filled lazily from eval_s1_vocoded (importing it is cheap, but only plan / render need it)


def voices():
    global VOICES
    if VOICES is None:
        from eval_s1_vocoded import VOICES as v

        VOICES = v
    return VOICES


def read_lines(path, n):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()][:n]


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def steer_vector(spk, d, alpha):
    """Unit x-vector shifted along the delivery direction `d` (scripts/steer_direction.py): normalize(spk + alpha * d); alpha 0 returns `spk` unchanged. Shapes (1, 192) and (192,)."""
    if alpha == 0:
        return spk
    v = spk + alpha * np.asarray(d, dtype=spk.dtype)[None]
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(spk.dtype)


def plan(a):
    import torch
    import torchaudio

    os.chdir(ROOT)
    torch.set_num_threads(a.threads)
    from jyutvoice.utils.onnx_infer import extract_spk_embedding, prepare_text, to_16k_mono
    from jyutvoice.utils.onnx_synth import ENCODER_OUTPUTS, OnnxAcousticModel, load_session, text_tokens

    am = OnnxAcousticModel(a.onnx_dir, use_gpu=False, threads=a.threads)
    spk_model = load_session("pretrained_models/campplus.onnx", threads=1)
    sents = read_lines(a.sentences, a.n)
    os.makedirs(os.path.join(a.out, "plan"), exist_ok=True)
    names = a.voices.split(",") if a.voices else list(voices())
    for v in names:
        w, sr = torchaudio.load(os.path.join(ROOT, voices()[v]))
        spk = torch.nn.functional.normalize(extract_spk_embedding(spk_model, to_16k_mono(w, sr)), dim=1).numpy().astype(np.float32)
        spk_orig = spk
        if a.steer:
            spk = steer_vector(spk, np.load(a.steer)["d_diff"], a.alpha)
        for si, text in enumerate(sents):
            path = os.path.join(a.out, "plan", f"{v}_{si:02d}.npz")
            if os.path.exists(path):
                continue
            tokens = text_tokens(prepare_text(text, "yue", "pydips", True), lang="yue", add_blank=am.add_blank)
            seed = a.seed + si
            res = am(tokens["x"], tokens["lang"], tokens["tone"], tokens["word_pos"], tokens["syllable_pos"], spk, seed=seed, length_scale=a.length_scale, **ACOUSTIC_KW)
            feed = {k: np.ascontiguousarray(tokens[k], dtype=np.int64) for k in ("x", "lang", "tone", "word_pos", "syllable_pos")}
            feed["x_lengths"] = np.array([tokens["x"].shape[1]], dtype=np.int64)
            feed["spk_embed"] = spk
            enc_out = am.encoder.run(list(ENCODER_OUTPUTS), feed)[0]  # deterministic: the same states the acoustic model used
            np.savez(path, x=tokens["x"], counts=res.counts, enc_out=enc_out, mu_y=res.mu_y, mu_y_mean=res.mu_y_mean, spk=spk, spk_orig=spk_orig, text=text, seed=seed)
        print("plan", v, "done", flush=True)
    print("DONE", flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def parse_expr(tok):
    """`none` | `4.5` | `4.5xg1.3` -> (target semitones or None, f0 gain)."""
    gain = 1.0
    if "xg" in tok:
        tok, g = tok.split("xg")
        gain = float(g)
    return (None if tok == "none" else float(tok)), gain


def build_contour_estimator(device, pretrained, hidden):
    """A ContourEstimator around the pretrained flow estimator (as `scripts/train_s2.py build_model`), with the decoder's fixed noise buffer and the speaker layer."""
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.flow.contour import ContourEstimator
    from jyutvoice.utils.onnx_infer import load_flow_decoder

    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    decoder, affine = load_flow_decoder(cfg, os.path.join(pretrained, "flow_decoder.pt"), device, unpadded_attention=False)
    model = ContourEstimator(decoder.estimator, mu_channels=80, hidden=hidden, freeze_backbone=False).to(device)
    model.rand_noise = decoder.rand_noise
    return model, affine.eval()


def load_t2(path, device, pretrained):
    import torch

    from jyutvoice.flow.contour import hidden_from_state

    sd = torch.load(path, map_location="cpu")
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model, _ = build_contour_estimator(device, pretrained, hidden_from_state(sd))
    model.load_state_dict(sd)
    return model.eval().requires_grad_(False)


def load_s3(directory, device, pretrained):
    import torch

    from jyutvoice.flow.contour import hidden_from_state

    proj = torch.load(os.path.join(directory, "contour_proj.pt"), map_location="cpu")
    model, _ = build_contour_estimator(device, pretrained, hidden_from_state({f"proj.{k}": v for k, v in proj.items()}))
    model.estimator.enable_meanflow().to(device)
    model.estimator.load_state_dict(torch.load(os.path.join(directory, "student_estimator.pt"), map_location="cpu"))
    model.proj.load_state_dict(proj)
    return model.eval().requires_grad_(False)


def student_sample(student, mu, mask, c, ctr, noise, k):
    """The student's k-step MeanFlow sample on a uniform grid, as `scripts/train_s3.py student_sample`."""
    import torch

    z, grid = noise, torch.linspace(0, 1, k + 1, device=mu.device)
    for a_, b_ in zip(grid[:-1], grid[1:]):
        z = z + (b_ - a_) * student(z, mask, mu, a_.view(1).expand(z.shape[0]), c, torch.zeros_like(mu), contour=ctr, r=b_.view(1).expand(z.shape[0])).float()
    return z


def contour_inputs(head, d, class_table, am_punct_ids, add_blank):
    """The head's inputs of one planned utterance (attention from the frame counts, punctuation and pause features, the encoder states)."""
    import torch

    from jyutvoice.models.prosody_cfm import mark_features
    from jyutvoice.prosody import contour_head as ch
    from jyutvoice.utils.onnx_synth import expand_frames, pause_token_mask

    counts = d["counts"].astype(np.int64)
    n_tok, n_fr = len(counts), int(counts.sum())
    attn = torch.zeros(1, n_tok, n_fr)
    start = np.cumsum(counts) - counts
    for i, (s, c) in enumerate(zip(start, counts)):
        attn[0, i, s : s + c] = 1.0
    x = torch.from_numpy(d["x"]).long()
    b = dict(attn=attn, y_mask=torch.ones(1, 1, n_fr), mu_y=torch.from_numpy(d["mu_y_mean"]), h_text_y=torch.from_numpy(expand_frames(d["enc_out"], counts)))
    b["mark_y"] = b["dist_y"] = None
    if head.use_mark:
        b["mark_y"], b["dist_y"] = mark_features(x, attn, class_table)
    pause_tok = torch.from_numpy(pause_token_mask(d["x"][0], am_punct_ids, add_blank))[None]
    b["pause_y"], b["clause_y"] = ch.frame_pause_features(attn, pause_tok, torch.ones(1, n_tok, dtype=torch.bool))
    return b


def sample_contour(head, b, spk, expr, gain, seed):
    """(1, 3, T) raw contour in the decoder's format for target F0 sd `expr` (None = no target); `gain` multiplies the f0 channel (clamped to +-12 st)."""
    import torch

    from jyutvoice.prosody import contour_head as ch

    torch.manual_seed(seed)
    with torch.no_grad():
        _, c = head.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=torch.from_numpy(spk), n_steps=10, temperature=0.5, mark_y=b["mark_y"], dist_y=b["dist_y"],
                           pause_y=b["pause_y"], clause_y=b["clause_y"], expr=None if expr is None else torch.tensor([float(expr)]), ctr_temperature=1.0)  # fmt: skip
    raw = ch.contour_for_decoder(c, b["y_mask"], strength=1.0)
    if gain != 1.0:
        raw = raw.clone()
        raw[:, 0] = (raw[:, 0] * gain).clamp(-12.0, 12.0) * raw[:, 1].gt(0.5)
    return raw


def render(a):
    import soundfile as sf
    import torch
    from hyperpyyaml import load_hyperpyyaml

    os.chdir(ROOT)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    from jyutvoice.models.prosody_cfm import ProsodyCFM, mark_class_table
    from jyutvoice.text.symbols import symbols
    from jyutvoice.flow import contour as ct
    from jyutvoice.utils.edge_trim import trim_pad_edges
    from jyutvoice.utils.onnx_infer import load_flow_decoder, load_student_decoder
    from jyutvoice.utils.onnx_synth import punctuation_ids

    ck = torch.load(a.head, map_location="cpu", weights_only=False)
    head = ProsodyCFM(**ck["model_config"])
    head.load_state_dict(ck["ema"])
    head = head.eval().to(dev)
    class_table = mark_class_table(symbols) if head.use_mark else None
    cfg = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
    teacher, affine = load_flow_decoder(cfg, "pretrained_models/flow_decoder.pt", dev)  # the service's decoder (mask-free attention)
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load("pretrained_models/hift.pt", map_location="cpu"))
    t2 = load_t2(a.t2, dev, "pretrained_models") if a.t2 else None
    s3 = {}
    for spec in a.s3 or []:
        tag, path = spec.split("=", 1)
        s3[tag] = load_s3(path, dev, "pretrained_models")
    exprs = a.exprs.split(",")
    conds = [("cfm10", "teacher", None, None)]
    s1 = {}
    for spec in a.s1 or []:  # an S1 speed student (no contour): conditions s1<TAG>_<k>
        tag, path = spec.split("=", 1)
        cfg_s = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
        base, _ = load_flow_decoder(cfg_s, "pretrained_models/flow_decoder.pt", dev)
        s1[tag] = load_student_decoder(base, path, dev)
        for k in (int(x) for x in a.student_steps.split(",")):
            conds.append((f"s1{tag}_{k}", "s1", None, (tag, k)))
    for e in exprs if (t2 is not None or s3) else []:
        if t2 is not None:
            conds.append((f"t2_{e}", "t2", e, 10))
        for tag in s3:
            for k in (int(x) for x in a.student_steps.split(",")):
                conds.append((f"s3{tag}_{e}_{k}", "s3", e, (tag, k)))
    print("conditions:", [c[0] for c in conds], flush=True)
    names = a.voices.split(",") if a.voices else sorted({os.path.basename(p).rsplit("_", 1)[0] for p in os.listdir(os.path.join(a.plan, "plan"))})
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "results.jsonl"), "a")
    punct = punctuation_ids()
    t_start, n_new = time.time(), 0
    for v in names:
        for fn in sorted(f for f in os.listdir(os.path.join(a.plan, "plan")) if f.startswith(v + "_")):
            si = int(fn[len(v) + 1 : -4])
            d = np.load(os.path.join(a.plan, "plan", fn), allow_pickle=False)
            text, seed = str(d["text"]), int(d["seed"])
            mu_np = d["mu_y"]
            mu = torch.from_numpy(mu_np).to(dev)
            n_fr = mu.shape[-1]
            mask = torch.ones(1, 1, n_fr, device=dev)
            spk = d["spk"]
            with torch.no_grad():
                c = affine(torch.from_numpy(spk).to(dev))
            noise = teacher.rand_noise[:, :, :n_fr].to(dev).to(mu.dtype)
            b = None
            ctrs = {}
            for cn, kind, e, extra in conds:
                path = os.path.join(a.out, "wavs", cn, v, f"{si:02d}.wav")
                if os.path.exists(path):
                    continue
                if kind not in ("teacher", "s1") and e != "off" and e not in ctrs:
                    if b is None:
                        b = contour_inputs(head, d, class_table, punct, True)
                    target, gain = parse_expr(e)
                    ctrs[e] = sample_contour(head, b, spk, target, gain, seed)
                    cpath = os.path.join(a.out, "ctr", e, v, f"{si:02d}.npy")
                    os.makedirs(os.path.dirname(cpath), exist_ok=True)
                    np.save(cpath, ctrs[e][0].numpy())
                t0 = time.time()
                with torch.no_grad():
                    if kind == "teacher":
                        mel, _ = teacher(mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=10, temperature=1.0, streaming=False)
                    elif kind == "s1":
                        tag, k = extra
                        mel, _ = s1[tag](mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=k, temperature=1.0, streaming=False)
                    elif kind == "t2":
                        mel = ct.sample(t2, mu, mask, c, None if e == "off" else ctrs[e].to(dev), noise, n_steps=extra, cfg=0.7, w_contour=1.0)
                    else:
                        tag, k = extra
                        mel = student_sample(s3[tag], mu, mask, c, None if e == "off" else ctrs[e].to(dev), noise, k)
                    t_dec = time.time() - t0
                    wav, _ = hift.inference(mel)
                wav, _ = trim_pad_edges(wav.float(), d["counts"], d["x"][0], punct)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                y = wav[0].cpu().numpy()
                sf.write(path, y, 24000)
                log.write(json.dumps(dict(cond=cn, voice=v, sid=si, text=text, frames=int(n_fr), t_acoustic=0.0, t_decoder=t_dec, t_total=time.time() - t0, dur=len(y) / 24000, peak=float(np.abs(y).max()))) + "\n")
                log.flush()
                n_new += 1
        print(f"voice {v} done, {n_new} new renders, {time.time() - t_start:.0f} s", flush=True)
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--onnx-dir", default="onnx_models_d_labels")
    p.add_argument("--voices", default=None, help="comma-separated subset of eval_s1_vocoded.VOICES")
    p.add_argument("--sentences", default="scripts/synth_sentences_yue.txt")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--length-scale", type=float, default=1.15)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steer", default=None, help="npz with `d_diff` (scripts/steer_direction.py): shift every voice's x-vector along it")
    p.add_argument("--alpha", type=float, default=0.0, help="steps along --steer: spk = normalize(spk + alpha * d_diff)")
    r = sub.add_parser("render")
    r.add_argument("--plan", required=True, help="directory that holds plan/ (the output of `plan`)")
    r.add_argument("--out", required=True)
    r.add_argument("--head", required=True, help="ProsodyCFM checkpoint with the contour head (scripts/eval_contour_head.py load_model format)")
    r.add_argument("--t2", default=None, help="S2 checkpoint (ckpt.pt with a `model` entry): condition t2_<expr>")
    r.add_argument("--s3", action="append", help="TAG=DIR of an S3 student (student_estimator.pt + contour_proj.pt): conditions s3<TAG>_<expr>_<k> (repeatable)")
    r.add_argument("--s1", action="append", help="TAG=PATH of an S1 speed student (student_estimator.pt / flow_student.pt), no contour: conditions s1<TAG>_<k>")
    r.add_argument("--exprs", default="none,4.5", help="comma-separated: none | target F0 sd in semitones | <sd>xg<gain>")
    r.add_argument("--student-steps", default="2")
    r.add_argument("--voices", default=None)
    r.add_argument("--device", default="cpu")
    r.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    {"plan": plan, "render": render}[a.cmd](a)


if __name__ == "__main__":
    main()
