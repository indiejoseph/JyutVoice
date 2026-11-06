"""Prosody measured from real speech, per text unit: the targets of the semantic prosody model ("heatmap": how loud, how high, how long, how much pause).

Everything is measured on the 50 Hz frame grid of the flow-encoder states (hop 480 at 24 kHz) and attached to the phone tokens through the
alignment (`dur`, frames per token), so the extraction needs no extra aligner:

    audio ──frame_energy_db──┐
                             ├─token_stats──►  per token: energy sum / speech frames / pitch sum / voiced frames / silent frames   (cache)
    f0 ──extract_f0/semitones┘
    tokens ──fit_baselines──► what the phone (energy, duration) and the tone (pitch) explain on average
    tokens ──unit_targets───► per unit (a character, an English word, a mark): energy and pitch above the baseline, stretch, pause

Why baselines: an /a/ is louder than an /s/ and tone 1 is higher than tone 4 whatever is meant, and the model already knows the phone and the tone. What it
is missing is the part that depends on the meaning, so that part is what the targets keep. The audio-dependent step (`token_stats`) is stored in the cache;
the baselines and the unit aggregation are cheap and are redone from the stored sums whenever the baselines change.

Energy is dB relative to the median speech level of the utterance (loudness of the recording drops out), pitch is semitones relative to the utterance's
median F0 (the speaker's range drops out), stretch is log(frames / frames the phones usually take) relative to the utterance's own pace.
"""
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import torch

HOP = 480  # 20 ms at 24 kHz: one frame per flow-encoder state
FLOOR_DB = -100.0


def frame_energy_db(audio: np.ndarray, n_frames: int, hop: int = HOP, eps: float = 1e-10) -> np.ndarray:
    """(n_frames,) mean-square power in dB per hop-sized frame; a short clip is padded with its last frame, a long one trimmed."""
    audio = np.asarray(audio, dtype=np.float64)
    n_avail = -(-len(audio) // hop)
    if n_avail == 0:
        return np.full(n_frames, FLOOR_DB)
    padded = np.zeros(n_avail * hop)
    padded[: len(audio)] = audio
    counts = np.full(n_avail, float(hop))
    counts[-1] = len(audio) - (n_avail - 1) * hop
    power = (padded.reshape(n_avail, hop) ** 2).sum(1) / counts
    e = 10.0 * np.log10(power + eps)
    if n_avail < n_frames:
        e = np.pad(e, (0, n_frames - n_avail), mode="edge")
    return e[:n_frames]


def extract_f0(audio: np.ndarray, sr: int = 24000, frame_ms: float = 20.0, f0_floor: float = 70.0, f0_ceil: float = 500.0) -> np.ndarray:
    """F0 in Hz on the 50 Hz grid, 0 where unvoiced (pyworld DIO + StoneMask: fast enough for hundreds of hours on a CPU, unlike pyin)."""
    import pyworld

    x = np.ascontiguousarray(audio, dtype=np.float64)
    f0, t = pyworld.dio(x, sr, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=frame_ms)
    return pyworld.stonemask(x, f0, t, sr)


def semitones(hz: np.ndarray, clip: float = 12.0, min_voiced: int = 3):
    """(semitones relative to the median voiced F0, that median in Hz); NaN where unvoiced; octave errors are clipped to +-`clip`.
    A clip with fewer than `min_voiced` voiced frames has no usable pitch: all NaN."""
    hz = np.asarray(hz, dtype=np.float64)
    voiced = np.isfinite(hz) & (hz > 0)
    if voiced.sum() < min_voiced:
        return np.full(len(hz), np.nan), float("nan")
    med = float(np.median(hz[voiced]))
    st = np.full(len(hz), np.nan)
    st[voiced] = np.clip(12.0 * np.log2(hz[voiced] / med), -clip, clip)
    return st, med


def speech_mask(energy_db: np.ndarray, margin_db: float = 30.0) -> np.ndarray:
    """Frames within `margin_db` of the utterance's loud level (90th percentile): the rest is silence or noise floor."""
    return energy_db > np.percentile(energy_db, 90) - margin_db


def silent_runs(speech: np.ndarray, min_frames: int) -> np.ndarray:
    """Bool per frame: non-speech and part of a run of at least `min_frames` non-speech frames (a pause; shorter dips are stop closures and the like)."""
    quiet = ~np.asarray(speech, dtype=bool)
    out = np.zeros(len(quiet), dtype=bool)
    start = None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= min_frames:
                out[start:i] = True
            start = None
    return out


def token_stats(energy_db: np.ndarray, st: np.ndarray, dur: torch.Tensor, margin_db: float = 30.0, min_pause_frames: int = 5) -> Dict:
    """Per-token sums over the token's frames (`dur` frames each, covering all of them):
        e_sum   sum of the energy relative to the median speech level, over the speech frames      ns    number of speech frames
        f_sum   sum of the semitones over the voiced speech frames                                 nv    number of those
        nsil    number of non-speech frames                                                        npause  of those, the ones in silent runs of `min_pause_frames` or more
        ref_db  the median speech level (dB), a float
    Sums and counts, not means, so that a unit's value is the exact frame-weighted mean of its tokens."""
    dur = torch.as_tensor(dur).long()
    n = len(energy_db)
    assert int(dur.sum()) == n and len(st) == n, f"{int(dur.sum())} aligned frames for {n} energy and {len(st)} pitch frames"
    speech = speech_mask(energy_db, margin_db)
    ref = float(np.median(energy_db[speech])) if speech.any() else float(np.percentile(energy_db, 90))
    rel = np.where(speech, energy_db - ref, 0.0)
    voiced = speech & np.isfinite(st)
    tok = torch.repeat_interleave(torch.arange(len(dur)), dur)
    t = len(dur)

    def total(values):
        return torch.zeros(t, dtype=torch.float64).index_add_(0, tok, torch.as_tensor(values, dtype=torch.float64))

    ns, nv = total(speech.astype(np.float64)), total(voiced.astype(np.float64))
    return {
        "e_sum": total(rel).float(),
        "ns": ns.long(),
        "f_sum": total(np.where(voiced, np.nan_to_num(st), 0.0)).float(),
        "nv": nv.long(),
        "nsil": (dur - ns.long()),
        "npause": total(silent_runs(speech, min_pause_frames).astype(np.float64)).long(),
        "ref_db": ref,
    }


def row_summary(energy_db: np.ndarray, hz: np.ndarray, margin_db: float = 30.0) -> Dict[str, float]:
    """Whole-utterance style numbers: speech level (dB), median F0 (Hz), pitch range (90th - 10th percentile of the semitone track)."""
    speech = speech_mask(energy_db, margin_db)
    st, med = semitones(hz)
    ok = np.isfinite(st)
    return {
        "loud_db": float(np.median(energy_db[speech])) if speech.any() else float("nan"),
        "f0_median_hz": med,
        "pitch_range_st": float(np.percentile(st[ok], 90) - np.percentile(st[ok], 10)) if ok.sum() >= 3 else float("nan"),
    }


@dataclass
class Baselines:
    """What the phone (energy, duration) and the tone (pitch) explain on average: energy dB per symbol id, semitones per tone id, frames per symbol id."""

    energy: torch.Tensor
    pitch: torch.Tensor
    duration: torch.Tensor

    @classmethod
    def neutral(cls, n_symbols: int, n_tones: int) -> "Baselines":
        return cls(torch.zeros(n_symbols), torch.zeros(n_tones), torch.ones(n_symbols))

    def to_dict(self) -> Dict[str, torch.Tensor]:
        return {"energy": self.energy, "pitch": self.pitch, "duration": self.duration}

    @classmethod
    def from_dict(cls, d: Dict[str, torch.Tensor]) -> "Baselines":
        return cls(d["energy"].float(), d["pitch"].float(), d["duration"].float())


def fit_baselines(rows: Sequence[Dict], n_symbols: int, n_tones: int, shrink_frames: float = 50.0) -> Baselines:
    """Frame-weighted mean energy per symbol and pitch per tone over `rows` (dicts with ids, tone, dur and the `token_stats` sums), each shrunk toward 0 by
    `shrink_frames` pseudo-frames so a rare symbol does not get a baseline from a handful of frames; mean duration per symbol (unseen: the global mean)."""
    e_sum, ns = torch.zeros(n_symbols, dtype=torch.float64), torch.zeros(n_symbols, dtype=torch.float64)
    f_sum, nv = torch.zeros(n_tones, dtype=torch.float64), torch.zeros(n_tones, dtype=torch.float64)
    d_sum, d_n = torch.zeros(n_symbols, dtype=torch.float64), torch.zeros(n_symbols, dtype=torch.float64)
    for r in rows:
        ids, tone = r["ids"].long(), r["tone"].long()
        e_sum.index_add_(0, ids, r["e_sum"].double())
        ns.index_add_(0, ids, r["ns"].double())
        f_sum.index_add_(0, tone, r["f_sum"].double())
        nv.index_add_(0, tone, r["nv"].double())
        d_sum.index_add_(0, ids, r["dur"].double())
        d_n.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float64))
    mean_dur = float(d_sum.sum() / d_n.sum().clamp(min=1)) if d_n.sum() > 0 else 1.0
    duration = torch.where(d_n > 0, d_sum / d_n.clamp(min=1), torch.full_like(d_sum, max(mean_dur, 1.0)))
    return Baselines((e_sum / (ns + shrink_frames)).float(), (f_sum / (nv + shrink_frames)).float(), duration.float())


def unit_targets(row: Dict, unit_of_pos: torch.Tensor, n_units: int, baselines: Baselines, min_speech: int = 2, min_voiced: int = 3) -> Dict:
    """Per unit (`unit_of_pos` maps every token of the row to its unit): energy and pitch above the phone / tone baseline, stretch against the phone durations
    relative to the utterance's pace (`rate`, the median unit), pause frames; masks say which targets exist (a pause unit has no energy, a mostly unvoiced one no
    pitch). Masked entries are 0."""
    pos = unit_of_pos.long()
    ids, tone = row["ids"].long(), row["tone"].long()
    ns, nv = row["ns"].double(), row["nv"].double()

    def per_unit(values):
        return torch.zeros(n_units, dtype=torch.float64).index_add_(0, pos, values.double())

    ns_u, nv_u = per_unit(ns), per_unit(nv)
    e_u = per_unit(row["e_sum"].double() - baselines.energy[ids].double() * ns)
    f_u = per_unit(row["f_sum"].double() - baselines.pitch[tone].double() * nv)
    mask_e, mask_p = ns_u >= min_speech, nv_u >= min_voiced
    energy = torch.where(mask_e, e_u / ns_u.clamp(min=1), torch.zeros_like(e_u))
    pitch = torch.where(mask_p, f_u / nv_u.clamp(min=1), torch.zeros_like(f_u))
    expected = per_unit(baselines.duration[ids]).clamp(min=1.0)
    raw = torch.log(ns_u.clamp(min=1.0) / expected)
    mask_s = mask_e
    rate = float(raw[mask_s].median()) if bool(mask_s.any()) else 0.0
    stretch = torch.where(mask_s, raw - rate, torch.zeros_like(raw))
    return {
        "energy": energy.float(), "pitch": pitch.float(), "stretch": stretch.float(), "pause": per_unit(row["npause"].double()).float(),
        "mask_energy": mask_e, "mask_pitch": mask_p, "mask_stretch": mask_s, "rate": rate,
    }  # fmt: skip
