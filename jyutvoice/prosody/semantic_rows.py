"""Cache rows for the semantic stream.

A row of the prosody cache (scripts/build_prosody_cache.py: x, mu, dur, h, spk, ids) gets, from `add_semantic_fields`:
    text, lang, norm          the source text and what the front end made of it
    units, w2p, uop           text units (one per word2ph entry), phones per unit, the unit of every phone position
    tone                      tone id per position (the pitch baseline is per tone)
    raw, summary              measured prosody per token (jyutvoice.prosody.heatmap.token_stats) and whole-utterance numbers; None without audio
    labels                    (U, 3) valence / arousal / emphasis per unit from the LLM, NaN where there is none; optional
Then `fit_all` fits what the targets are measured against (phone / tone baselines, per-channel mean and std), `attach_targets` turns raw + labels into per-unit
`tgt` (standardised) and `tmask` for the heads of `SemanticEncoder`, and `make_semantic_batch` pads a batch of rows.
"""
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from jyutvoice.models.semantic import HEADS
from jyutvoice.prosody import heatmap as hm
from jyutvoice.prosody.units import position_units, unit_strings
from jyutvoice.text.script_split import has_latin

SPECIAL = ("<pad>", "<unk>", "_", "<edge>")
_CH = {n: i for i, n in enumerate(HEADS)}


def _fit_len(hz: np.ndarray, n: int) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    if len(hz) >= n:
        return hz[:n]
    return np.pad(hz, (0, n - len(hz)), constant_values=0.0)


def frame_features(audio: np.ndarray, n_frames: int, f0_fn: Callable = hm.extract_f0):
    """(energy dB, F0 Hz) per frame on the grid of `n_frames` decoder states: the audio-heavy part of the extraction, done in the loader workers before the alignment
    is known (`TextMelDataset.audio_transform`)."""
    return hm.frame_energy_db(audio, n_frames), _fit_len(f0_fn(audio), n_frames)


def add_semantic_fields(
    row: Dict,
    *,
    text: str,
    lang: str,
    norm_text: str,
    word2ph: Sequence[int],
    tone: torch.Tensor,
    audio: Optional[np.ndarray] = None,
    frames=None,
    labels: Optional[np.ndarray],
    punct: Sequence[str],
    f0_fn: Callable = hm.extract_f0,
    margin_db: float = 30.0,
    en_words: Optional[Callable] = None,
) -> Dict:
    """Add the semantic fields to a cache row (in place, also returned). `audio` (a waveform at the model rate) or `frames` (`frame_features` of it) gives the measured
    prosody; neither: none. Raises when the text units do not line up with `word2ph` or the phone positions."""
    units = unit_strings(norm_text, punct, lang, en_words)
    assert len(units) == len(word2ph), f"{len(units)} units for {len(word2ph)} word2ph entries: {norm_text!r}"
    n_pos = row["ids"].shape[0]
    row.update(text=text, lang=lang, norm=norm_text, units=units, w2p=torch.as_tensor(list(word2ph), dtype=torch.int16))
    row["uop"] = position_units(word2ph, n_pos).to(torch.int16)
    row["tone"] = torch.as_tensor(tone).to(torch.int8)[:n_pos]
    assert row["tone"].shape[0] == n_pos
    row["raw"] = row["summary"] = None
    if frames is None and audio is not None:
        frames = frame_features(audio, row["h"].shape[0], f0_fn)
    if frames is not None:
        e_db, hz = frames
        st, _ = hm.semitones(hz, min_voiced=20)
        stats = hm.token_stats(e_db, st, row["dur"], margin_db)
        ref = stats.pop("ref_db")
        row["raw"] = {k: v.float() if k in ("e_sum", "f_sum") else v.to(torch.int16) for k, v in stats.items()}
        row["summary"] = {**hm.row_summary(e_db, hz, margin_db), "ref_db": ref}
    if labels is not None:
        labels = np.asarray(labels, dtype=np.float32)
        if labels.shape != (len(units), 3):
            raise ValueError(f"labels have shape {labels.shape}, expected {(len(units), 3)}")
        row["labels"] = torch.from_numpy(labels).half()
    return row


def is_pause_unit(u: str) -> bool:
    """A pad, an English word separator or a punctuation mark: a unit that is silence rather than speech."""
    return not any(c.isalnum() for c in u)  # "" and "_" have no letter or digit either


def unit_id(u: str, vocab: Dict[str, int]) -> int:
    if u == "":
        return vocab["<edge>"]
    if u == "_":
        return vocab["_"]
    return vocab.get(u.lower() if has_latin(u) else u, vocab["<unk>"])


def build_vocab(rows: Sequence[Dict], min_count: int = 2) -> Dict[str, int]:
    """Unit string -> id over the rows' units (English words lower-cased); ids 0-3 are `SPECIAL`; units seen fewer than `min_count` times are left to <unk>."""
    counts: Dict[str, int] = {}
    for r in rows:
        for u in r["units"]:
            if u in ("", "_"):
                continue
            key = u.lower() if has_latin(u) else u
            counts[key] = counts.get(key, 0) + 1
    vocab = {s: i for i, s in enumerate(SPECIAL)}
    for key, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_count:
            vocab[key] = len(vocab)
    return vocab


def encode_units(units: Sequence[str], vocab: Dict[str, int]) -> torch.Tensor:
    return torch.tensor([unit_id(u, vocab) for u in units], dtype=torch.long)


def _raw_targets(row: Dict, baselines: hm.Baselines):
    """(values (U, C), mask (U, C)) of one row before standardisation."""
    n_units = len(row["units"])
    val = torch.zeros(n_units, len(HEADS))
    msk = torch.zeros(n_units, len(HEADS), dtype=torch.bool)
    raw = row.get("raw")
    if raw is not None:
        tok = {"ids": row["ids"], "tone": row["tone"], "dur": row["dur"], **{k: raw[k] for k in ("e_sum", "ns", "f_sum", "nv", "nsil", "npause")}}
        t = hm.unit_targets(tok, row["uop"], n_units, baselines)
        pause_type = torch.tensor([is_pause_unit(u) for u in row["units"]])  # pads, separators, marks: silence, not speech
        for name in ("energy", "pitch", "stretch"):
            val[:, _CH[name]] = t[name]
            msk[:, _CH[name]] = t["mask_" + name] & ~pause_type
        val[:, _CH["pause"]] = torch.log1p(t["pause"])
        msk[:, _CH["pause"]] = True
    lab = row.get("labels")
    if lab is not None:
        lab = lab.float()
        ok = ~torch.isnan(lab).any(1)
        for k, name in enumerate(("valence", "arousal", "emphasis")):
            val[:, _CH[name]] = torch.where(ok, lab[:, k], torch.zeros_like(lab[:, k]))
            msk[:, _CH[name]] = ok
    return val, msk


def fit_all(rows: Sequence[Dict], shrink_frames: float = 50.0) -> Dict:
    """What the targets are measured against, fitted on the training rows: the phone / tone baselines (rows with audio) and the mean / std of every channel."""
    with_raw = [{"ids": r["ids"], "tone": r["tone"], "dur": r["dur"], **r["raw"]} for r in rows if r.get("raw") is not None]
    n_sym = max([int(r["ids"].max()) for r in rows] + [0]) + 1
    n_tone = max([int(r["tone"].max()) for r in rows] + [0]) + 1
    baselines = hm.fit_baselines(with_raw, n_sym, n_tone, shrink_frames) if with_raw else hm.Baselines.neutral(n_sym, n_tone)
    sums = torch.zeros(len(HEADS), dtype=torch.float64)
    sq = torch.zeros(len(HEADS), dtype=torch.float64)
    n = torch.zeros(len(HEADS), dtype=torch.float64)
    for r in rows:
        val, msk = _raw_targets(r, baselines)
        v, m = val.double(), msk.double()
        sums += (v * m).sum(0)
        sq += (v * v * m).sum(0)
        n += m.sum(0)
    mean = sums / n.clamp(min=1)
    std = ((sq / n.clamp(min=1)) - mean**2).clamp(min=0).sqrt()
    std = torch.where(n > 1, std, torch.ones_like(std)).clamp(min=1e-6)
    return {"baselines": baselines, "norm": {"mean": mean.float(), "std": std.float()}}


def attach_targets(rows: Sequence[Dict], fitted: Dict) -> None:
    """Set `tgt` (U, C) standardised targets and `tmask` (U, C) bool on every row."""
    mean, std = fitted["norm"]["mean"], fitted["norm"]["std"]
    for r in rows:
        val, msk = _raw_targets(r, fitted["baselines"])
        r["tgt"] = torch.where(msk, (val - mean) / std, torch.zeros_like(val))
        r["tmask"] = msk


def denormalise(tgt: torch.Tensor, norm: Dict) -> torch.Tensor:
    """Standardised head values -> their natural units (dB, semitones, log-ratio, log1p frames, label scales)."""
    return tgt * norm["std"] + norm["mean"]


def make_semantic_batch(rows: Sequence[Dict], vocab: Dict[str, int], device) -> Dict[str, torch.Tensor]:
    """Pad `rows`: unit_ids / unit_mask (B, U), speech_mask (B, U) (units that are spoken words, not pads, separators or marks), unit_of_tok (B, T) (token -> unit; padding
    tokens point at unit 0, their frames are empty), target / target_mask (B, U, C)."""
    B = len(rows)
    n_u = max(len(r["units"]) for r in rows)
    n_t = max(r["ids"].shape[0] for r in rows)
    unit_ids = torch.zeros(B, n_u, dtype=torch.long)
    unit_mask = torch.zeros(B, n_u, dtype=torch.bool)
    speech_mask = torch.zeros(B, n_u, dtype=torch.bool)
    unit_of_tok = torch.zeros(B, n_t, dtype=torch.long)
    target = torch.zeros(B, n_u, len(HEADS))
    target_mask = torch.zeros(B, n_u, len(HEADS), dtype=torch.bool)
    for i, r in enumerate(rows):
        u, t = len(r["units"]), r["ids"].shape[0]
        unit_ids[i, :u] = encode_units(r["units"], vocab)
        unit_mask[i, :u] = True
        speech_mask[i, :u] = torch.tensor([not is_pause_unit(x) for x in r["units"]])
        unit_of_tok[i, :t] = r["uop"].long()
        if "tgt" in r:
            target[i, :u], target_mask[i, :u] = r["tgt"], r["tmask"]
    return {k: v.to(device) for k, v in dict(unit_ids=unit_ids, unit_mask=unit_mask, speech_mask=speech_mask, unit_of_tok=unit_of_tok, target=target, target_mask=target_mask).items()}


def shuffle_sem_frames(sem_y: torch.Tensor, y_lengths: torch.Tensor) -> torch.Tensor:
    """Control: every row gets the semantic frames of the next row in the batch, stretched in time to its own length (zero beyond it). A model that uses the
    meaning of the right sentence does worse with this; one that only profits from having extra input does not."""
    B = sem_y.shape[0]
    if B < 2:
        return sem_y
    out = torch.zeros_like(sem_y)
    for i in range(B):
        j = (i + 1) % B
        li, lj = int(y_lengths[i]), int(y_lengths[j])
        donor = sem_y[j : j + 1, :, :lj]
        out[i : i + 1, :, :li] = torch.nn.functional.interpolate(donor, size=li, mode="linear", align_corners=False) if lj != li else donor
    return out
