"""Silence the pad frames at the two ends of a synthesised chunk.

The flow decoder renders the pad and blank tokens before the first and after the last sound (and the punctuation that closes the chunk) as a steady noise floor whose
level depends on the voice: for the clean voices it is 55 to 65 dB under the speech peak, for the default female voice about 31 dB, for a noisy reference clip 19 dB. At
-31 dB it is heard as a breath at the end of every chunk, and an SSML break cuts it to digital silence, which makes it obvious. Neither the prosody strength, the duration
temperatures nor the final punctuation change it (docs/decisions-and-known-issues.md).

`trim_pad_edges` finds the frames of the tokens before the first and after the last phone token (everything that is not the blank/pad 0 or punctuation), keeps the frames
among them that are still speech-like (within `threshold_db` of the chunk's loudest frame: the natural onset and decay of the neighbouring sound), and fades the rest out
(30 ms) or in (10 ms). Frames of phone tokens are never changed, so a quiet word-final stop or an English /s/ is safe.
"""
from typing import Sequence, Tuple

import numpy as np
import torch

SAMPLE_RATE = 24000  # HiFT
HOP = 480  # samples per mel frame (50 frames a second)
THRESHOLD_DB = 15.0  # a pad frame this far under the chunk's loudest frame is the noise floor, not the end of the sound
FADE_OUT_MS = 30.0
FADE_IN_MS = 10.0


def trim_pad_edges(
    wav: torch.Tensor,
    counts: np.ndarray,
    x: np.ndarray,
    punctuation_ids: Sequence[int],
    *,
    threshold_db: float = THRESHOLD_DB,
    fade_out_ms: float = FADE_OUT_MS,
    fade_in_ms: float = FADE_IN_MS,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """`wav` (1, T) from the vocoder, `counts` (T_text,) the frames of every token, `x` (T_text,) the token ids (blanks included). Returns the waveform with the leading and
    trailing pad frames silenced, and (leading, trailing): how many frames were silenced at each end. (0, 0) and `wav` itself when there is nothing to do: no phone token, or a
    waveform that is not exactly `HOP` samples a frame (the frames of the tokens could not be placed in it)."""
    counts = np.asarray(counts).reshape(-1).astype(np.int64)
    x = np.asarray(x).reshape(-1)
    frames = int(counts.sum())
    if wav.shape[-1] != frames * HOP or frames == 0 or x.shape[0] != counts.shape[0]:
        return wav, (0, 0)
    is_phone = (x != 0) & ~np.isin(x, np.asarray(list(punctuation_ids), dtype=x.dtype)) & (counts > 0)
    if not is_phone.any():
        return wav, (0, 0)
    ends = np.cumsum(counts)
    starts = ends - counts
    first = int(starts[is_phone][0])
    last = int(ends[is_phone][-1]) - 1

    power = wav[0].detach().float().reshape(frames, HOP).pow(2).mean(dim=1)
    level = 10.0 * torch.log10(power + 1e-12).cpu().numpy()
    floor = float(level.max()) - threshold_db
    after = np.nonzero(level[last + 1 :] >= floor)[0]
    keep_end = last + 1 + int(after[-1]) if after.size else last
    before = np.nonzero(level[:first] >= floor)[0]
    keep_start = int(before[0]) if before.size else first
    lead, tail = keep_start, frames - 1 - keep_end
    if lead == 0 and tail == 0:
        return wav, (0, 0)

    gain = torch.ones(wav.shape[-1], dtype=wav.dtype, device=wav.device)
    if tail:
        cut = (keep_end + 1) * HOP
        fade = min(int(fade_out_ms * SAMPLE_RATE / 1000), wav.shape[-1] - cut)
        gain[cut : cut + fade] = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, np.pi, int(fade_out_ms * SAMPLE_RATE / 1000), device=wav.device, dtype=wav.dtype)))[:fade]
        gain[cut + fade :] = 0.0
    if lead:
        edge = keep_start * HOP
        fade = min(int(fade_in_ms * SAMPLE_RATE / 1000), edge)
        gain[: edge - fade] = 0.0
        gain[edge - fade : edge] = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, np.pi, fade, device=wav.device, dtype=wav.dtype)))
    return wav * gain, (lead, tail)
