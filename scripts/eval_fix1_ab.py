"""Objective gates + matched-pace blind A/B/C listening test comparing:
  - D-labels (shipped onnx_models_d_labels)
  - W0 (shared Stage-1 encoder on CV+EN+MCE+zjg + Pointwise DP & ProsodyCFM)
  - W1 (same shared Stage-1 encoder + Fix #1 Coupled ODE DP & ProsodyCFM + StyleFlowPrior)

Usage:
    python3 scripts/eval_fix1_ab.py \
        --enc-ckpt tmp/w2_ckpts/enc_best.ckpt \
        --w0-dp tmp/w2_ckpts/w0_dp.pt \
        --w0-pro tmp/w2_ckpts/w0_pro.pt \
        --w1-prior tmp/w2_ckpts/style_prior.pt \
        --w1-dp tmp/w2_ckpts/w1_dp.pt \
        --w1-pro tmp/w2_ckpts/w1_pro.pt \
        --out-dir tmp/listen_fix1_ab
"""
import argparse
import base64
import html
import json
import os
import random
import shutil
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from hyperpyyaml import load_hyperpyyaml
from omegaconf import DictConfig

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from api.audio import apply_level, level_gain, speech_rms, tensor_to_pcm16_bytes, wav_bytes_from_pcm  # noqa: E402
from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor, clause_position  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.style_flow import StyleFlowPrior  # noqa: E402
from jyutvoice.models.text_encoder import TextEncoder  # noqa: E402
from jyutvoice.utils.edge_trim import trim_pad_edges  # noqa: E402
from jyutvoice.utils.model import generate_path, sequence_mask  # noqa: E402
from jyutvoice.utils.onnx_infer import extract_spk_embedding, load_flow_decoder, to_16k_mono  # noqa: E402
from jyutvoice.utils.onnx_synth import OnnxAcousticModel, load_session, punctuation_ids, text_tokens  # noqa: E402

VOICES = {
    "demo-1": "playground/voices.local/demo-1.wav",
    "zoeng": "playground/voices.local/zoeng.wav",
    "yue-high-1": "playground/voices/yue-high-1.wav",
}

SENTENCES = [
    {
        "kind": "yue_short",
        "lang": "yue",
        "raw": "佢話呢個星期五會落雨，所以我哋改咗時間。",
        "prepared": "佢 話 呢個 星期五 會 落 雨 ， 所以 我哋 改咗 時間 。",
    },
    {
        "kind": "yue_long",
        "lang": "yue",
        "raw": "呢本書講述一個普通人點樣喺大時代入面堅持自己嘅夢想，最後改變咗成個社區嘅故事。",
        "prepared": "呢本 書 講述 一個 普通人 點樣 喺 大時代 入面 堅持 自己 嘅 夢想 ， 最後 改變咗 成個 社區 嘅 故事 。",
    },
    {
        "kind": "yue_story",
        "lang": "yue",
        "raw": "行到轉角嗰陣，佢突然停低咗腳步，望住前面條空無一人嘅橫巷，心入面有啲唔安樂。",
        "prepared": "行到 轉角 嗰陣 ， 佢 突然 停低咗 腳步 ， 望住 前面 條 空無一人 嘅 橫巷 ， 心入面 有啲 唔 安樂 。",
    },
    {
        "kind": "mixed",
        "lang": "yue",
        "raw": "呢間cafe嘅coffee好好飲，不過個價錢有啲貴，下次等有discount先再嚟。",
        "prepared": "呢間 cafe 嘅 coffee 好 好飲 ， 不過 個 價錢 有 啲 貴 ， 下次 等 有 discount 先 再 嚟 。",
    },
    {
        "kind": "en",
        "lang": "en",
        "raw": "After a long morning of meetings, we finally walked down to the harbor and watched the rain clear over the water.",
        "prepared": "After a long morning of meetings, we finally walked down to the harbor and watched the rain clear over the water.",
    },
]

TARGET_DBFS = -20.0
N_FLOW_STEPS = 10


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def load_encoder(ckpt_path: str, device: torch.device) -> TextEncoder:
    enc = TextEncoder(
        encoder_type="RoPE Encoder",
        encoder_params=DictConfig(
            dict(
                n_feats=80,
                n_channels=192,
                filter_channels=768,
                filter_channels_dp=256,
                n_heads=2,
                n_layers=6,
                kernel_size=3,
                p_dropout=0.1,
                gin_channels=192,
                prenet=True,
            )
        ),
        n_vocab=97,
        n_lang=4,
        n_tone=11,
        bert_dim=0,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = enc.load_state_dict(enc_sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    return enc.eval().to(device)


def load_stage23(path: str, cls, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = cls(**ck["model_config"])
    m.load_state_dict(ck["ema"])
    return m.eval().to(device), ck


def pause_mask_for(x_ids: torch.Tensor, punct: torch.Tensor, edge: int = 3) -> torch.Tensor:
    pm = torch.isin(x_ids, punct.to(x_ids.device))
    pm[:, :edge] = True
    pm[:, -edge:] = True
    return pm


@torch.no_grad()
def run_pt_acoustic(
    enc: TextEncoder,
    dp: FlowDurationPredictor,
    pro: ProsodyCFM,
    prior: StyleFlowPrior | None,
    toks: dict,
    spk_embed: torch.Tensor,
    punct: torch.Tensor,
    device: torch.device,
    seed: int,
    length_scale: float = 1.0,
    dp_temp: float = 0.5,
    dp_pause_temp: float = 1.0,
    pro_temp: float = 0.7,
    pro_strength: float = 0.75,
    dp_steps: int = 8,
    pro_steps: int = 8,
    style_temp: float = 0.8,
):
    x = torch.from_numpy(toks["x"]).long().to(device)
    lang = torch.from_numpy(toks["lang"]).long().to(device)
    tone = torch.from_numpy(toks["tone"]).long().to(device)
    wp = torch.from_numpy(toks["word_pos"]).long().to(device)
    sp = torch.from_numpy(toks["syllable_pos"]).long().to(device)
    xl = torch.tensor([x.shape[1]], dtype=torch.long, device=device)
    spk = spk_embed.to(device)

    x_enc, mu_x, x_mask = enc(x, xl, lang, tone, wp, sp, spk)
    pm = pause_mask_for(x, punct)
    cl = clause_position(pm, x_mask)

    torch.manual_seed(seed)
    style_z = prior.sample(x_enc, x_mask, n_steps=8, temperature=style_temp) if prior is not None else None

    if dp.velocity == "ode":
        temp = torch.full_like(x_mask, float(dp_temp))
        dp_kw = dict(
            n_steps=dp_steps,
            cfg_scale=0.0,
            temperature=temp,
            pause_mask=pm,
            clause_pos=cl,
            style_z=style_z,
        )
    else:
        temp = torch.where(pm.unsqueeze(1), torch.full_like(x_mask, float(dp_pause_temp)), torch.full_like(x_mask, float(dp_temp)))
        dp_kw = dict(n_steps=dp_steps, cfg_scale=0.0, temperature=temp)
    g_dp = spk if dp.spk_proj is not None else None
    logw = dp(x_enc, x_mask, g=g_dp, **dp_kw)
    w = torch.exp(logw) * x_mask
    w_ceil = torch.ceil(w) * float(length_scale)
    y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
    y_max = int(y_lengths.max().item())
    y_mask = sequence_mask(y_lengths, y_max).unsqueeze(1).to(x_mask.dtype)
    attn = generate_path(w_ceil.squeeze(1), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1)).unsqueeze(1)
    mu_mean = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
    h_text_y = torch.matmul(attn.squeeze(1).transpose(1, 2), x_enc.transpose(1, 2)).transpose(1, 2)

    g_pro = spk if pro.spk_proj is not None else None
    pro_kw = dict(n_steps=pro_steps, cfg_scale=0.0, temperature=pro_temp)
    if pro.style_dim > 0:
        pro_kw["style_z"] = style_z
    mu_pro = pro(mu_mean, h_text_y, attn, y_mask, g=g_pro, **pro_kw)
    mu_y = mu_mean + float(pro_strength) * (mu_pro - mu_mean)

    counts = w_ceil.squeeze(0).squeeze(0).round().long().cpu().numpy()
    pause_fr = int(counts[pm[0].cpu().numpy()].sum())
    return {
        "mu_y": mu_y,
        "mu_mean": mu_mean,
        "counts": counts,
        "frames": int(mu_y.shape[2]),
        "pause_frames": pause_fr,
        "style_z": style_z.cpu().numpy().tolist()[0] if style_z is not None else None,
    }


@torch.no_grad()
def measure_t1_coupling(dp: FlowDurationPredictor, pro: ProsodyCFM, style_dim: int, device: torch.device):
    """T1 gate: perturb half of x_0 by +1.0 and measure relative change in velocity on the unperturbed half."""
    B, T_txt, T_mel = 1, 64, 240
    x_enc = torch.randn(B, 192, T_txt, device=device)
    x_mask = torch.ones(B, 1, T_txt, device=device)
    g_dp = F.normalize(torch.randn(B, 192, device=device), dim=1) if dp.spk_proj is not None else None
    pause = torch.zeros(B, T_txt, dtype=torch.bool, device=device)
    pause[:, [0, 32, 63]] = True
    clause = clause_position(pause, x_mask)
    sz = torch.zeros(B, style_dim, device=device) if style_dim > 0 else None

    cond_dp = dp.extract_cond(x_enc, x_mask, None, g_dp, pause_mask=pause, clause_pos=clause)
    x0 = torch.randn(B, 1, T_txt, device=device)
    x0_p = x0.clone()
    x0_p[:, :, T_txt // 2 :] += 1.0
    t = torch.full((B,), 0.5, device=device)
    v0 = dp.forward_velocity(x0, t, cond_dp, x_mask, style_z=sz if dp.style_dim > 0 else None)
    v1 = dp.forward_velocity(x0_p, t, cond_dp, x_mask, style_z=sz if dp.style_dim > 0 else None)
    dp_rel = float((v1[:, :, : T_txt // 2] - v0[:, :, : T_txt // 2]).abs().mean() / (v0[:, :, : T_txt // 2].abs().mean() + 1e-6))

    mu_y = torch.randn(B, 80, T_mel, device=device)
    h_text_y = torch.randn(B, 192, T_mel, device=device)
    y_mask = torch.ones(B, 1, T_mel, device=device)
    tau = torch.full((B, 1, T_mel), 0.5, device=device)
    dur_f = torch.full((B, 1, T_mel), 4.0, device=device)
    g_pro = F.normalize(torch.randn(B, 192, device=device), dim=1) if pro.spk_proj is not None else None
    cond_pro = pro.extract_cond(mu_y, h_text_y, tau, dur_f, y_mask, g=g_pro)
    z0 = torch.randn(B, 80, T_mel, device=device)
    z0_p = z0.clone()
    z0_p[:, :, T_mel // 2 :] += 1.0
    u0 = pro.forward_velocity(z0, t, cond_pro, y_mask, style_z=sz if pro.style_dim > 0 else None)
    u1 = pro.forward_velocity(z0_p, t, cond_pro, y_mask, style_z=sz if pro.style_dim > 0 else None)
    pro_rel = float((u1[:, :, : T_mel // 2] - u0[:, :, : T_mel // 2]).abs().mean() / (u0[:, :, : T_mel // 2].abs().mean() + 1e-6))
    return {"dp_t1_rel": round(dp_rel, 4), "pro_t1_rel": round(pro_rel, 4)}


def move_device(m: torch.nn.Module, device):
    m = m.to(device)
    for sub in m.modules():
        if hasattr(sub, "cos_cached"):
            sub.cos_cached = None
            sub.sin_cached = None
    return m


@torch.no_grad()
def measure_cpu_latency(dp: FlowDurationPredictor, pro: ProsodyCFM, prior: StyleFlowPrior | None, n_steps: int = 8):
    """6-thread CPU latency on a 5-second utterance (T_txt=64, T_mel=250)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(6)
    dp_c = move_device(dp, "cpu").eval()
    pro_c = move_device(pro, "cpu").eval()
    pr_c = move_device(prior, "cpu").eval() if prior is not None else None

    x_enc = torch.randn(1, 192, 64)
    x_mask = torch.ones(1, 1, 64)
    pause = torch.zeros(1, 64, dtype=torch.bool)
    pause[:, [0, 32, 63]] = True
    clause = clause_position(pause, x_mask)
    spk = F.normalize(torch.randn(1, 192), dim=1)
    mu_y = torch.randn(1, 80, 250)
    h_text_y = torch.randn(1, 192, 250)
    y_mask = torch.ones(1, 1, 250)
    w_dummy = torch.full((1, 64), 250 // 64, dtype=torch.float32)
    w_dummy[:, -1] += 250 - int(w_dummy.sum())
    attn = generate_path(w_dummy, torch.ones(1, 64, 250)).unsqueeze(1)

    def bench(fn, reps=5):
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps * 1000.0

    sz = None
    t_prior = 0.0
    if pr_c is not None:
        t_prior = bench(lambda: pr_c.sample(x_enc, x_mask, n_steps=n_steps))
        sz = pr_c.sample(x_enc, x_mask, n_steps=n_steps)

    g_dp = spk if dp_c.spk_proj is not None else None
    if dp_c.velocity == "ode":
        t_dp = bench(lambda: dp_c(x_enc, x_mask, g=g_dp, n_steps=n_steps, pause_mask=pause, clause_pos=clause, style_z=sz))
    else:
        t_dp = bench(lambda: dp_c(x_enc, x_mask, g=g_dp, n_steps=n_steps))

    g_pro = spk if pro_c.spk_proj is not None else None
    t_pro = bench(lambda: pro_c(mu_y, h_text_y, attn, y_mask, g=g_pro, n_steps=n_steps, style_z=sz if pro_c.style_dim > 0 else None))
    torch.set_num_threads(prev_threads)
    return {
        "prior_ms": round(t_prior, 1),
        "dp_ms": round(t_dp, 1),
        "pro_ms": round(t_pro, 1),
        "total_ms": round(t_prior + t_dp + t_pro, 1),
    }


@torch.no_grad()
def measure_multiseed_spread(enc, dp, pro, prior, sent_tokens, spk_embed, punct, device, n_seeds=8):
    """Measure utterance length CV, pause CV, and 25-frame moving-average phrase prosody spread across seeds."""
    len_cvs, pause_cvs, phrase_ratios, phrase_stds = [], [], [], []
    for toks in sent_tokens:
        frames_list, pause_list = [], []
        # Run DP across seeds for length/pause spread
        for s in range(n_seeds):
            out = run_pt_acoustic(enc, dp, pro, prior, toks, spk_embed, punct, device, seed=100 + s, length_scale=1.0)
            frames_list.append(out["frames"])
            pause_list.append(out["pause_frames"])
        len_cvs.append(float(np.std(frames_list) / max(np.mean(frames_list), 1e-6)))
        pause_cvs.append(float(np.std(pause_list) / max(np.mean(pause_list), 1.0)))

        # Fix durations from seed 0 and sample ProsodyCFM (+ style_z) across n_seeds to measure 25-frame phrase spread
        x = torch.from_numpy(toks["x"]).long().to(device)
        lang = torch.from_numpy(toks["lang"]).long().to(device)
        tone = torch.from_numpy(toks["tone"]).long().to(device)
        wp = torch.from_numpy(toks["word_pos"]).long().to(device)
        sp = torch.from_numpy(toks["syllable_pos"]).long().to(device)
        xl = torch.tensor([x.shape[1]], dtype=torch.long, device=device)
        spk = spk_embed.to(device)
        x_enc, mu_x, x_mask = enc(x, xl, lang, tone, wp, sp, spk)
        pm = pause_mask_for(x, punct)
        cl = clause_position(pm, x_mask)

        torch.manual_seed(100)
        sz0 = prior.sample(x_enc, x_mask, n_steps=8, temperature=0.8) if prior is not None else None
        g_dp = spk if dp.spk_proj is not None else None
        if dp.velocity == "ode":
            logw = dp(x_enc, x_mask, g=g_dp, n_steps=8, temperature=0.5, pause_mask=pm, clause_pos=cl, style_z=sz0)
        else:
            logw = dp(x_enc, x_mask, g=g_dp, n_steps=8, temperature=0.5)
        w_ceil = torch.ceil(torch.exp(logw) * x_mask)
        y_len = torch.clamp_min(w_ceil.sum([1, 2]), 1).long()
        y_mask = sequence_mask(y_len, int(y_len.max())).unsqueeze(1).to(x_mask.dtype)
        attn = generate_path(w_ceil.squeeze(1), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1)).unsqueeze(1)
        mu_mean = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        h_text_y = torch.matmul(attn.squeeze(1).transpose(1, 2), x_enc.transpose(1, 2)).transpose(1, 2)

        devs = []
        g_pro = spk if pro.spk_proj is not None else None
        for s in range(n_seeds):
            torch.manual_seed(200 + s)
            sz = prior.sample(x_enc, x_mask, n_steps=8, temperature=0.8) if prior is not None else None
            mu_p = pro(mu_mean, h_text_y, attn, y_mask, g=g_pro, n_steps=8, cfg_scale=0.0, temperature=0.7, style_z=sz if pro.style_dim > 0 else None)
            devs.append((mu_p - mu_mean).squeeze(0).cpu())  # (80, T)
        devs = torch.stack(devs, dim=0)  # (S, 80, T)
        raw_sd = float(devs.std(dim=0).mean())
        if devs.shape[2] >= 25:
            sm = F.avg_pool1d(devs, kernel_size=25, stride=1)  # (S, 80, T-24)
            ph_sd = float(sm.std(dim=0).mean())
            phrase_stds.append(ph_sd)
            phrase_ratios.append(ph_sd / max(raw_sd, 1e-6))

    return {
        "len_seed_cv": round(float(np.mean(len_cvs)), 4),
        "pause_seed_cv": round(float(np.mean(pause_cvs)), 4),
        "phrase25_sd": round(float(np.mean(phrase_stds)), 4),
        "phrase25_to_raw_ratio": round(float(np.mean(phrase_ratios)), 4),
    }


def f0_stats_st(wav_24k: np.ndarray):
    try:
        import librosa

        f0, voiced, _ = librosa.pyin(wav_24k.astype(np.float32), fmin=55.0, fmax=600.0, sr=24000, hop_length=480)
        vals = f0[(voiced) & np.isfinite(f0) & (f0 > 0)]
        if len(vals) < 5:
            return None, None
        st = 12.0 * np.log2(vals / 55.0)
        return float(np.median(st)), float(np.std(st))
    except Exception:
        return None, None


def transcribe_qwen_asr(wav_bytes: bytes, url: str = "http://127.0.0.1:18022/v1/chat/completions") -> str | None:
    try:
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        payload = json.dumps(
            {
                "model": "qwen3-asr",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 256,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["choices"][0]["message"]["content"].strip()
        if "<asr_text>" in txt:
            txt = txt.split("<asr_text>", 1)[1].strip()
        return txt
    except Exception:
        return None


def decode_vocode_level(decoder, hift, mu_y, c, counts, x_ids, device, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        mask = torch.ones(1, 1, mu_y.shape[2], device=device, dtype=mu_y.dtype)
        mel, _ = decoder(mu=mu_y, mask=mask, spks=c, cond=torch.zeros_like(mu_y), n_timesteps=N_FLOW_STEPS, temperature=1.0, streaming=False)
        wav, _ = hift.inference(mel)
    wav, _ = trim_pad_edges(wav.float().cpu(), counts, x_ids, punctuation_ids())
    gain = level_gain(wav, TARGET_DBFS)
    wav_lvl = apply_level(wav, gain)
    return wav_lvl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc-ckpt", required=True)
    ap.add_argument("--w0-dp", required=True)
    ap.add_argument("--w0-pro", required=True)
    ap.add_argument("--w1-prior", default=None)
    ap.add_argument("--w1-dp", default=None)
    ap.add_argument("--w1-pro", default=None)
    ap.add_argument("--out-dir", default="tmp/listen_fix1_ab")
    ap.add_argument("--skip-asr", action="store_true")
    a = ap.parse_args()
    has_w1 = bool(a.w1_prior and a.w1_dp and a.w1_pro)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eval device: {device}", flush=True)

    with open(os.path.join(ROOT, "configs/onnx_infer.yaml"), "r") as f:
        configs = load_hyperpyyaml(f)

    acoustic_d = OnnxAcousticModel(os.path.join(ROOT, "onnx_models_d_labels"), threads=4)
    decoder, spk_affine = load_flow_decoder(configs, os.path.join(ROOT, "pretrained_models/flow_decoder.pt"), device)
    hift = configs["hift"].eval().to(device)
    hift.load_state_dict(torch.load(os.path.join(ROOT, "pretrained_models/hift.pt"), map_location="cpu"))
    hift.audio_limit = 100.0
    spk_model = load_session(os.path.join(ROOT, "pretrained_models/campplus.onnx"), threads=1)

    enc = load_encoder(a.enc_ckpt, device)
    w0_dp, w0_dp_ck = load_stage23(a.w0_dp, FlowDurationPredictor, device)
    w0_pro, w0_pro_ck = load_stage23(a.w0_pro, ProsodyCFM, device)
    w1_prior = w1_dp = w1_pro = None
    w1_pr_ck = w1_dp_ck = w1_pro_ck = {}
    if has_w1:
        w1_prior, w1_pr_ck = load_stage23(a.w1_prior, StyleFlowPrior, device)
        w1_dp, w1_dp_ck = load_stage23(a.w1_dp, FlowDurationPredictor, device)
        w1_pro, w1_pro_ck = load_stage23(a.w1_pro, ProsodyCFM, device)

    punct = torch.tensor(sorted(punctuation_ids()), dtype=torch.long)

    # 1. Param counts + CPU latency + T1 coupling
    summary = {
        "params": {"enc": count_params(enc), "w0_dp": count_params(w0_dp), "w0_pro": count_params(w0_pro)},
        "train_best_val": {"w0_dp": w0_dp_ck.get("val"), "w0_pro": w0_pro_ck.get("val")},
        "t1_coupling": {"w0": measure_t1_coupling(w0_dp, w0_pro, 0, device)},
        "cpu_latency_5s_6threads": {"w0": measure_cpu_latency(w0_dp, w0_pro, None)},
    }
    w0_dp, w0_pro = move_device(w0_dp, device), move_device(w0_pro, device)
    if has_w1:
        summary["params"].update(w1_prior=count_params(w1_prior), w1_dp=count_params(w1_dp), w1_pro=count_params(w1_pro))
        summary["train_best_val"].update(w1_prior=w1_pr_ck.get("val"), w1_dp=w1_dp_ck.get("val"), w1_pro=w1_pro_ck.get("val"))
        summary["t1_coupling"]["w1"] = measure_t1_coupling(w1_dp, w1_pro, w1_prior.style_dim, device)
        summary["cpu_latency_5s_6threads"]["w1"] = measure_cpu_latency(w1_dp, w1_pro, w1_prior)
        w1_prior, w1_dp, w1_pro = move_device(w1_prior, device), move_device(w1_dp, device), move_device(w1_pro, device)

    print("PARAMS:", json.dumps(summary["params"]), flush=True)
    print("T1 COUPLING:", json.dumps(summary["t1_coupling"]), flush=True)
    print("CPU LATENCY (5s, 6 threads):", json.dumps(summary["cpu_latency_5s_6threads"]), flush=True)

    # 2. Load voices + tokenize sentences
    pub_dir = os.path.join(a.out_dir, "pub")
    wav_dir = os.path.join(pub_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    voice_data = {}
    for vname, rel_path in VOICES.items():
        full_path = os.path.join(ROOT, rel_path)
        wav, sr = torchaudio.load(full_path)
        wav16 = to_16k_mono(wav, sr)
        spk_embed = F.normalize(extract_spk_embedding(spk_model, wav16), dim=1)
        with torch.no_grad():
            c = spk_affine(spk_embed.to(device))
        voice_data[vname] = {"spk_embed": spk_embed, "c": c}
        shutil.copy(full_path, os.path.join(wav_dir, f"ref_{vname}.wav"))

    sent_tokens = [text_tokens(s["prepared"], lang=s["lang"], add_blank=True) for s in SENTENCES]

    # 3. Multi-seed expressive spread (on demo-1)
    v0_spk = voice_data["demo-1"]["spk_embed"]
    summary["multiseed_spread"] = {
        "w0": measure_multiseed_spread(enc, w0_dp, w0_pro, None, sent_tokens, v0_spk, punct, device, n_seeds=8),
    }
    if has_w1:
        summary["multiseed_spread"]["w1"] = measure_multiseed_spread(enc, w1_dp, w1_pro, w1_prior, sent_tokens, v0_spk, punct, device, n_seeds=8)
    print("MULTISEED SPREAD:", json.dumps(summary["multiseed_spread"]), flush=True)

    # 4. Pace calibration: match W0 (and W1) average frame count to D-labels (length_scale=1.15)
    d_fr, w0_fr, w1_fr = [], [], []
    for sid, toks in enumerate(sent_tokens):
        res_d = acoustic_d(
            toks["x"], toks["lang"], toks["tone"], toks["word_pos"], toks["syllable_pos"],
            v0_spk.numpy(), seed=42 + sid, length_scale=1.15, dp_temperature=0.3, dp_pause_temperature=1.0,
            prosody_temperature=0.5, prosody_strength=0.75, use_prosody=True,
        )
        d_fr.append(int(res_d.mu_y.shape[2]))
        w0_fr.append(run_pt_acoustic(enc, w0_dp, w0_pro, None, toks, v0_spk, punct, device, seed=42 + sid, length_scale=1.0)["frames"])
        if has_w1:
            w1_fr.append(run_pt_acoustic(enc, w1_dp, w1_pro, w1_prior, toks, v0_spk, punct, device, seed=42 + sid, length_scale=1.0)["frames"])
    ls_w0 = round(float(np.mean(d_fr) / max(np.mean(w0_fr), 1.0)), 3)
    ls_w1 = round(float(np.mean(d_fr) / max(np.mean(w1_fr), 1.0)), 3) if has_w1 else None
    summary["pace_calibration"] = {
        "d_mean_frames_at_1.15": round(float(np.mean(d_fr)), 1),
        "w0_mean_frames_at_1.00": round(float(np.mean(w0_fr)), 1),
        "ls_w0": ls_w0,
    }
    if has_w1:
        summary["pace_calibration"].update(w1_mean_frames_at_1_00=round(float(np.mean(w1_fr)), 1), ls_w1=ls_w1)
    print("PACE CALIBRATION:", json.dumps(summary["pace_calibration"]), flush=True)

    # 5. Render 15 blind items (3 voices x 5 sentences)
    arm_names = ("d_labels", "w0_pointwise", "w1_ode_style") if has_w1 else ("d_labels", "w0_pointwise")
    labels = "XYZ" if has_w1 else "XY"
    rng = random.Random(20261203)
    q = lambda name, label, opts: f'<div class="q">{label} ' + "".join(f'<label><input type="radio" name="{name}" value="{o}"> {o}</label>' for o in opts) + "</div>"
    blocks, key, item_metrics = [], [], []
    item_idx = 0

    for vname in VOICES:
        vd = voice_data[vname]
        blocks.append(
            f'<h2>Voice: {html.escape(vname)}</h2>'
            f'<p>Reference: <audio controls preload="none" src="wavs/ref_{html.escape(vname)}.wav"></audio></p>'
        )
        for sid, sdict in enumerate(SENTENCES):
            item_idx += 1
            seed = 3000 + item_idx
            toks = sent_tokens[sid]
            x_ids = toks["x"][0]

            # D-labels
            res_d = acoustic_d(
                toks["x"], toks["lang"], toks["tone"], toks["word_pos"], toks["syllable_pos"],
                vd["spk_embed"].numpy(), seed=seed, length_scale=1.15, dp_temperature=0.3, dp_pause_temperature=1.0,
                prosody_temperature=0.5, prosody_strength=0.75, use_prosody=True,
            )
            wav_d = decode_vocode_level(decoder, hift, torch.from_numpy(res_d.mu_y).to(device), vd["c"], res_d.counts, x_ids, device, seed)

            # W0 (Pointwise)
            out_w0 = run_pt_acoustic(
                enc, w0_dp, w0_pro, None, toks, vd["spk_embed"], punct, device,
                seed=seed, length_scale=ls_w0, dp_temp=0.3, dp_pause_temp=1.0, pro_temp=0.5, pro_strength=0.75,
            )
            wav_w0 = decode_vocode_level(decoder, hift, out_w0["mu_y"], vd["c"], out_w0["counts"], x_ids, device, seed)

            arms = {"d_labels": wav_d, "w0_pointwise": wav_w0}
            if has_w1:
                out_w1 = run_pt_acoustic(
                    enc, w1_dp, w1_pro, w1_prior, toks, vd["spk_embed"], punct, device,
                    seed=seed, length_scale=ls_w1, dp_temp=0.5, pro_temp=0.7, pro_strength=0.75, style_temp=0.8,
                )
                arms["w1_ode_style"] = decode_vocode_level(decoder, hift, out_w1["mu_y"], vd["c"], out_w1["counts"], x_ids, device, seed)

            arm_stats = {}
            for aname, wav in arms.items():
                emb = F.normalize(extract_spk_embedding(spk_model, to_16k_mono(wav, 24000)), dim=1)
                sim = float((emb * vd["spk_embed"]).sum())
                f0_med, f0_sd = f0_stats_st(wav.squeeze().numpy())
                wb = wav_bytes_from_pcm(tensor_to_pcm16_bytes(wav))
                asr = None if a.skip_asr else transcribe_qwen_asr(wb)
                arm_stats[aname] = {
                    "sec": round(wav.shape[-1] / 24000.0, 2),
                    "sim": round(sim, 4),
                    "f0_med": round(f0_med, 2) if f0_med is not None else None,
                    "f0_sd": round(f0_sd, 2) if f0_sd is not None else None,
                    "asr": asr,
                }
            item_metrics.append({"item": item_idx, "voice": vname, "kind": sdict["kind"], "text": sdict["raw"], "arms": arm_stats})
            sec_s = " ".join(f"{k[:2].upper()}={arm_stats[k]['sec']:.2f}" for k in arm_names)
            f0_s = " ".join(f"{k[:2].upper()}={arm_stats[k]['f0_sd']}" for k in arm_names)
            sim_s = " ".join(f"{k[:2].upper()}={arm_stats[k]['sim']:.3f}" for k in arm_names)
            print(f"  [{item_idx:02d}] {vname:10s} {sdict['kind']:9s} | sec {sec_s} | F0sd {f0_s} | sim {sim_s}", flush=True)

            order = list(arm_names)
            rng.shuffle(order)
            cells = ""
            krow = {"item": item_idx, "voice": vname, "kind": sdict["kind"], "text": sdict["raw"]}
            for lab, aname in zip(labels, order):
                rel_wav = f"wavs/{item_idx:02d}_{lab}.wav"
                with open(os.path.join(pub_dir, rel_wav), "wb") as f:
                    f.write(wav_bytes_from_pcm(tensor_to_pcm16_bytes(arms[aname])))
                cells += f'<td><b>{lab}</b><br><audio controls preload="none" src="{rel_wav}"></audio></td>'
                krow[lab] = aname
            key.append(krow)

            if has_w1:
                qs = (
                    f'{q(f"best{item_idx}", "Most NATURAL / expressive:", ["X", "Y", "Z", "tie"])}'
                    f'{q(f"worst{item_idx}", "Most robotic / flat:", ["X", "Y", "Z", "none"])}'
                )
            else:
                qs = (
                    f'{q(f"nat{item_idx}", "More NATURAL / expressive:", ["X", "Y", "same"])}'
                    f'{q(f"pron{item_idx}", "Better pronunciation / phrasing:", ["X", "Y", "same"])}'
                )
            blocks.append(
                f'<div class="item"><h3>{item_idx}. {html.escape(vname)} <span class="meta">[{sdict["kind"]}]</span></h3>'
                f'<p class="text">{html.escape(sdict["raw"])}</p>'
                f'<table><tr>{cells}</tr></table>{qs}</div>'
            )

    # Aggregate audio metrics per arm
    agg = {}
    for aname in arm_names:
        sims = [m["arms"][aname]["sim"] for m in item_metrics]
        f0s = [m["arms"][aname]["f0_sd"] for m in item_metrics if m["arms"][aname]["f0_sd"] is not None]
        secs = [m["arms"][aname]["sec"] for m in item_metrics]
        agg[aname] = {
            "mean_sec": round(float(np.mean(secs)), 2),
            "mean_sim": round(float(np.mean(sims)), 4),
            "mean_f0_sd_st": round(float(np.mean(f0s)), 2) if f0s else None,
        }
    summary["audio_agg"] = agg
    summary["items"] = item_metrics
    print("\nAUDIO AGG:", json.dumps(agg, indent=2), flush=True)

    title = "Fix #1 A/B/C Blind Listening Test" if has_w1 else "D-labels vs W0 (CV+EN+MCE+zjg) Blind A/B Test"
    intro = (
        "Three models shuffled per item as <b>X / Y / Z</b>: shipped <code>D-labels</code>, <code>W0</code> (pointwise DP + ProsodyCFM on CV+EN+MCE+zjg), "
        "and <code>W1</code> (Fix #1 full-backbone coupled ODE DP + ProsodyCFM + StyleFlowPrior on the exact same encoder &amp; data)."
        if has_w1
        else "Two models shuffled per item as <b>X / Y</b>: shipped <code>D-labels</code> (zjg+mce+teacher) vs. <code>W0</code> (retrained Stage-1 encoder + pointwise DP + ProsodyCFM on CV+EN+MCE+zjg)."
    )
    collect_js = (
        "for(let n=1;n<=" + str(item_idx) + ";n++) o.push(n+' best '+g('best',n)+' | worst '+g('worst',n));"
        if has_w1
        else "for(let n=1;n<=" + str(item_idx) + ";n++) o.push(n+' nat '+g('nat',n)+' | pron '+g('pron',n));"
    )
    ls_key = "fix1_abc_v1_" if has_w1 else "w0_ab_v1_"

    page = f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;line-height:1.45}}
.item{{border-top:1px solid #ccc;padding:1em 0}}
.text{{font-size:1.15em;margin:0.4em 0}}
.meta{{font-weight:normal;font-size:0.75em;color:#666}}
td{{padding:4px 12px 4px 0}}
.q{{margin:6px 0}}
label{{margin-left:10px}}
textarea{{width:100%;height:16em;font-family:monospace}}
</style>
<h1>{title}</h1>
<p>{intro} Pace is calibrated across arms and every clip is levelled to -20 dBFS speech RMS.</p>
{"".join(blocks)}
<p><button onclick="collect()">Show my answers</button></p>
<textarea id="out" readonly></textarea>
<script>
const K='{ls_key}';
document.querySelectorAll('input').forEach(r=>{{
  if(localStorage.getItem(K+r.name+'|'+r.value)==='1') r.checked=true;
  r.onchange=()=>{{
    document.querySelectorAll(`input[name=${{r.name}}]`).forEach(o=>localStorage.removeItem(K+o.name+'|'+o.value));
    localStorage.setItem(K+r.name+'|'+r.value,'1');
  }};
}});
function collect(){{
  const g=(k,n)=>(document.querySelector(`input[name=${{k}}${{n}}]:checked`)||{{value:'-'}}).value;
  const o=[];
  {collect_js}
  document.getElementById('out').value=o.join('\\n');
}}
</script>"""

    with open(os.path.join(pub_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    with open(os.path.join(a.out_dir, "blind_key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nBuilt {item_idx} blind A/B/C items -> {pub_dir}/index.html (key in {a.out_dir}/blind_key.json)", flush=True)


if __name__ == "__main__":
    main()
