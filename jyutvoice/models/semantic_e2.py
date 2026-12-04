"""Arm E2 Semantic + Unpunctuated Prosodic-Boundary conditioning built directly on top of
Stage-3 caches (`--with-text`: id, text, lang, word2ph, dur, h, mu) + `final_v37`'s real
internal breath/pause timestamps (`pause_start`, `pause_dur`).

Reuses `jyutvoice.models.semantic.SemanticEncoder` and `jyutvoice.prosody.units.{unit_strings,position_units}`:
  - Per-unit targets (4 active heads of HEADS[:4] = energy, pitch, stretch, pause):
      0. energy  : utterance-relative RMS of (h - mu_y) on unit u's frames (prominence / emphasis)
      1. pitch   : utterance-relative frame-to-frame |diff(h - mu_y)| on unit u (melodic movement)
      2. stretch : log(unit_frames) - mean(log(unit_frames)) across speech units (lengthening)
      3. pause   : 1.0 if followed by a punctuation pause (>=4 frames) OR an unpunctuated internal
                   breath pause from `v37_meta.parquet` within +-0.15 s of unit u's end frame.
  - Feeds per-token `(unit, style)` (d_model + style_dim) into E2 Coupled ODE FlowDurationPredictor
    (via `bert_dim`) and per-frame `(unit, style)` into E2 Coupled ODE ProsodyCFM (via `sem_dim`).
"""
import json
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from jyutvoice.models.semantic import HEADS, SemanticEncoder, unit_to_frames
from jyutvoice.prosody.units import position_units
from jyutvoice.text.symbols import punctuations
from jyutvoice.text.units import SEPARATOR, unit_strings

PAD_TOK = "<pad>"
UNK_TOK = "<unk>"
BOS_TOK = "<bos>"
EOS_TOK = "<eos>"
PUNCT_SET = set(punctuations)


def row_unit_strings(text: str, lang: str, word2ph: Sequence[int]) -> List[str]:
    """Return unit strings of exact length `len(word2ph)` (falling back to pad/unk if mismatched)."""
    U = len(word2ph)
    if not text or U < 2:
        return [BOS_TOK] + [UNK_TOK] * max(0, U - 2) + [EOS_TOK]
    try:
        us = list(unit_strings(text, lang or "yue", padding=True))
        if len(us) == U:
            us[0], us[-1] = BOS_TOK, EOS_TOK
            return us
    except Exception:
        pass
    # Safe fallback: non-space chars padded/truncated to U - 2
    chars = [c for c in text if not c.isspace()]
    body = chars[: U - 2] + [UNK_TOK] * max(0, (U - 2) - len(chars))
    return [BOS_TOK] + body + [EOS_TOK]


def build_unit_vocab(rows: Sequence[Dict], min_count: int = 5, max_vocab: int = 12000) -> Dict[str, int]:
    cnt: Counter = Counter()
    for r in rows:
        w2p = r.get("word2ph")
        if w2p is None:
            continue
        for u in row_unit_strings(r.get("text") or "", r.get("lang") or "yue", w2p.tolist() if torch.is_tensor(w2p) else w2p):
            if u not in (PAD_TOK, UNK_TOK, BOS_TOK, EOS_TOK):
                cnt[u] += 1
    vocab = {PAD_TOK: 0, UNK_TOK: 1, BOS_TOK: 2, EOS_TOK: 3, SEPARATOR: 4}
    for tok, c in cnt.most_common(max_vocab):
        if c < min_count:
            break
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def load_v37_pause_map(v37_meta_parquet: Optional[str]) -> Dict[str, List[float]]:
    """Map seg_id -> list of internal pause start times (in seconds) where pause_dur >= 0.12 s."""
    if not v37_meta_parquet:
        return {}
    import pandas as pd

    df = pd.read_parquet(v37_meta_parquet, columns=["seg_id", "pause_start", "pause_dur"])
    out: Dict[str, List[float]] = {}
    for sid, ps, pdur in zip(df["seg_id"], df["pause_start"], df["pause_dur"]):
        if not ps or ps == "[]":
            continue
        starts = json.loads(ps) if isinstance(ps, str) else list(ps)
        durs = json.loads(pdur) if isinstance(pdur, str) else list(pdur)
        good = [float(s) for s, d in zip(starts, durs) if float(d) >= 0.12]
        if good:
            out[str(sid)] = good
    return out


def prepare_semantic_batch(
    rows: Sequence[Dict],
    vocab: Dict[str, int],
    b: Dict[str, torch.Tensor],
    device: torch.device,
    pause_map: Optional[Dict[str, List[float]]] = None,
    compute_targets: bool = True,
) -> Dict[str, torch.Tensor]:
    """Build unit_ids (B, U), unit_mask (B, U), unit_of_tok (B, T_text), and optional 7-head targets."""
    B = len(rows)
    T_text = b["x"].shape[-1]
    unk = vocab[UNK_TOK]

    unit_lists: List[List[int]] = []
    speech_lists: List[List[bool]] = []
    uot_list: List[torch.Tensor] = []
    for i, r in enumerate(rows):
        tt = int(b["x_lengths"][i].item())
        w2p = r.get("word2ph")
        if w2p is None:
            unit_lists.append([vocab[BOS_TOK], vocab[EOS_TOK]])
            speech_lists.append([False, False])
            uot_list.append(torch.zeros(tt, dtype=torch.long))
            continue
        w2p_l = w2p.tolist() if torch.is_tensor(w2p) else list(w2p)
        us = row_unit_strings(r.get("text") or "", r.get("lang") or "yue", w2p_l)
        unit_lists.append([vocab.get(u, unk) for u in us])
        speech_lists.append([u not in (PAD_TOK, BOS_TOK, EOS_TOK, SEPARATOR) and u not in PUNCT_SET for u in us])
        try:
            uot = position_units(w2p_l, tt)
        except Exception:
            uot = torch.zeros(tt, dtype=torch.long)
        uot_list.append(uot)

    U_max = max(len(u) for u in unit_lists)
    unit_ids = torch.zeros(B, U_max, dtype=torch.long)
    unit_mask = torch.zeros(B, U_max, dtype=torch.bool)
    speech_mask = torch.zeros(B, U_max, dtype=torch.bool)
    unit_of_tok = torch.zeros(B, T_text, dtype=torch.long)
    for i in range(B):
        u_len = len(unit_lists[i])
        unit_ids[i, :u_len] = torch.tensor(unit_lists[i], dtype=torch.long)
        unit_mask[i, :u_len] = True
        speech_mask[i, :u_len] = torch.tensor(speech_lists[i], dtype=torch.bool)
        uot = uot_list[i]
        unit_of_tok[i, : len(uot)] = uot.clamp(0, U_max - 1)

    out = {
        "unit_ids": unit_ids.to(device, non_blocking=True),
        "unit_mask": unit_mask.to(device, non_blocking=True),
        "speech_mask": speech_mask.to(device, non_blocking=True),
        "unit_of_tok": unit_of_tok.to(device, non_blocking=True),
    }
    if not compute_targets:
        return out

    # Compute 4 free per-unit prosody/boundary targets (energy, pitch_dyn, stretch, pause_boundary)
    # on CPU/GPU cleanly using cached dur + (h - mu_y) + optional v37 pause timestamps.
    target = torch.zeros(B, U_max, len(HEADS), dtype=torch.float32)
    tmask = torch.zeros(B, U_max, len(HEADS), dtype=torch.bool)
    dur_cpu = b["dur"].detach().cpu().numpy()
    has_mel = "h" in b and "mu_y" in b
    dev_rms_all = None
    dev_dyn_all = None
    if has_mel:
        dev = (b["h"] - b["mu_y"]).detach().float()  # (B, 80, T_mel)
        dev_rms_all = dev.pow(2).mean(dim=1).sqrt().cpu().numpy()  # (B, T_mel)
        diff = torch.zeros_like(dev)
        diff[:, :, 1:] = (dev[:, :, 1:] - dev[:, :, :-1]).abs()
        dev_dyn_all = diff.mean(dim=1).cpu().numpy()  # (B, T_mel)

    for i, r in enumerate(rows):
        u_len = len(unit_lists[i])
        if u_len <= 2:
            continue
        tt = int(b["x_lengths"][i].item())
        uot = uot_list[i].numpy()
        durs = dur_cpu[i, :tt]
        # Aggregate frame spans [start_fr, end_fr) per unit
        u_fr = np.zeros(u_len, dtype=np.float32)
        u_end = np.zeros(u_len, dtype=np.int64)
        u_start = np.full(u_len, -1, dtype=np.int64)
        cur = 0
        for tok_idx in range(tt):
            u = int(uot[tok_idx])
            df = int(durs[tok_idx])
            if 0 <= u < u_len:
                if u_start[u] < 0:
                    u_start[u] = cur
                u_fr[u] += df
                u_end[u] = cur + df
            cur += df

        sp_idx = [u for u in range(1, u_len - 1) if speech_lists[i][u] and u_fr[u] > 0]
        if len(sp_idx) < 2:
            continue

        # Head 2: stretch (relative log duration within utterance)
        log_d = np.log(np.maximum(u_fr[sp_idx], 1.0))
        mu_ld, sd_ld = float(log_d.mean()), max(float(log_d.std()), 0.15)
        for u, ld in zip(sp_idx, log_d):
            target[i, u, 2] = np.clip((ld - mu_ld) / sd_ld, -3.0, 3.0)
            tmask[i, u, 2] = True

        # Heads 0 & 1: prominence (energy) and melodic movement (pitch_dyn) from (h - mu_y)
        if has_mel:
            ty = int(b["y_lengths"][i].item())
            erms, edyn = [], []
            for u in sp_idx:
                s0, s1 = int(max(0, u_start[u])), int(min(ty, u_end[u]))
                if s1 > s0:
                    erms.append(float(dev_rms_all[i, s0:s1].mean()))
                    edyn.append(float(dev_dyn_all[i, s0:s1].mean()))
                else:
                    erms.append(0.0)
                    edyn.append(0.0)
            erms_a, edyn_a = np.array(erms), np.array(edyn)
            m0, s0 = float(erms_a.mean()), max(float(erms_a.std()), 1e-3)
            m1, s1 = float(edyn_a.mean()), max(float(edyn_a.std()), 1e-3)
            for u, v0, v1 in zip(sp_idx, erms_a, edyn_a):
                target[i, u, 0] = np.clip((v0 - m0) / s0, -3.0, 3.0)
                target[i, u, 1] = np.clip((v1 - m1) / s1, -3.0, 3.0)
                tmask[i, u, 0] = True
                tmask[i, u, 1] = True

        # Head 3: prosodic phrase boundary (punctuation pause OR unpunctuated v37 breath pause)
        p_times = pause_map.get(str(r.get("id") or ""), []) if pause_map else []
        for u in sp_idx:
            is_bnd = 0.0
            if u + 1 < u_len - 1 and (not speech_lists[i][u + 1]) and u_fr[u + 1] >= 4:
                is_bnd = 1.0
            elif p_times:
                end_sec = float(u_end[u]) / 50.0
                if any(abs(pt - end_sec) <= 0.15 for pt in p_times):
                    is_bnd = 1.0
            target[i, u, 3] = is_bnd
            tmask[i, u, 3] = True

    out["target"] = target.to(device, non_blocking=True)
    out["target_mask"] = tmask.to(device, non_blocking=True)
    return out


def semantic_to_token_cond(sem_out: Dict[str, torch.Tensor], unit_of_tok: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
    """Map SemanticEncoder output -> (B, T_text, d_model + style_dim) for FlowDurationPredictor `bert` input."""
    unit = sem_out["unit"]  # (B, U, d)
    style = sem_out["style"]  # (B, s)
    B, T_text = unit_of_tok.shape
    d = unit.shape[-1]
    per_tok = unit.gather(1, unit_of_tok.long().unsqueeze(-1).expand(-1, -1, d))  # (B, T_text, d)
    if style.shape[-1] > 0:
        per_tok = torch.cat([per_tok, style.unsqueeze(1).expand(-1, T_text, -1)], dim=-1)
    return per_tok * x_mask.transpose(1, 2).to(per_tok.dtype)


def semantic_to_frame_cond(sem_out: Dict[str, torch.Tensor], unit_of_tok: torch.Tensor, attn: torch.Tensor, y_mask: torch.Tensor) -> torch.Tensor:
    """Map SemanticEncoder output -> (B, d_model + style_dim, T_mel) for ProsodyCFM `sem_y` input."""
    unit_y = unit_to_frames(sem_out["unit"], unit_of_tok, attn)  # (B, d, T_mel)
    style = sem_out["style"]
    if style.shape[-1] > 0:
        unit_y = torch.cat([unit_y, style.unsqueeze(-1).expand(-1, -1, attn.shape[-1])], dim=1)
    return unit_y * y_mask.to(unit_y.dtype)
