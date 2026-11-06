"""The edge trim: the flow decoder renders the pad tokens at the two ends of a chunk as a steady noise floor whose level depends on the voice (for the default female voice
about 31 dB under the speech peak, heard as a breath, and cut to digital silence by an SSML break). trim_pad_edges silences those frames, and only those: never a frame of
a phone token, and never a pad frame that is still speech-like (the natural decay of the last sound)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jyutvoice.text.symbols import symbols
from jyutvoice.utils.edge_trim import HOP, SAMPLE_RATE, trim_pad_edges
from jyutvoice.utils.onnx_infer import synthesise_wave
from jyutvoice.utils.onnx_synth import punctuation_ids

DOT = symbols.index(".")
P, Q = 40, 41  # two phone ids (anything that is not the pad/blank 0 and not punctuation)
FADE_OUT = int(0.030 * SAMPLE_RATE)
FADE_IN = int(0.010 * SAMPLE_RATE)


def db(a):
    return 20 * np.log10(a)


def amp(level_db):
    return 10 ** (level_db / 20)


def chunk(layout):
    """layout: [(token id, [level in dB of each frame]), ...] -> (wav (1, T) with a constant amplitude per frame, so that out / wav is the gain applied, counts, x)."""
    x = np.array([t for t, _ in layout])
    counts = np.array([len(f) for _, f in layout])
    wav = np.repeat(np.array([amp(level) for _, frames in layout for level in frames], dtype=np.float32), HOP)
    return torch.from_numpy(wav)[None], counts, x


def trim(layout, **kw):
    wav, counts, x = chunk(layout)
    out, frames = trim_pad_edges(wav, counts, x, punctuation_ids(), **kw)
    return wav, out, frames


# a short utterance: leading pad (5 frames), two phones, the blank between them, the 。, the blank after it and the final pad
def utterance(lead=(-45,) * 5, speech=-20.0, dot=(-22, -30), blank=(-45,) * 3, pad=(-45,) * 4):
    return [(0, list(lead)), (P, [speech] * 5), (0, [speech]), (Q, [speech] * 5), (0, [speech] * 2), (DOT, list(dot)), (0, list(blank)), (0, list(pad))]


def test_the_noise_plateau_after_the_last_sound_is_silenced_and_the_speech_is_untouched():
    wav, out, (lead, tail) = trim(utterance())
    n = wav.shape[1] // HOP
    keep_end = 5 + 5 + 1 + 5 + 2 + 2 - 1  # the last frame of the 。 token at -30 dB, 10 dB under the peak: still within 15 dB, kept
    cut = (keep_end + 1) * HOP
    assert out.shape == wav.shape
    assert torch.equal(out[:, (5 * HOP) : cut], wav[:, (5 * HOP) : cut])  # speech and the decay of the 。 token: bit-identical
    assert torch.all(out[:, cut + FADE_OUT :] == 0)  # the plateau is gone
    assert (lead, tail) == (5, n - 1 - keep_end)


def test_the_cut_is_a_smooth_fade_not_a_step():
    wav, out, _ = trim(utterance())
    cut = (5 + 5 + 1 + 5 + 2 + 2) * HOP
    gain = (out[0, cut : cut + FADE_OUT] / wav[0, cut : cut + FADE_OUT]).numpy()
    assert gain[0] == pytest.approx(1.0, abs=1e-3) and gain[-1] < 0.01
    assert np.all(np.diff(gain) <= 1e-6) and gain.min() >= 0.0  # monotone, a raised cosine


def test_the_leading_noise_is_silenced_with_a_short_fade_in():
    wav, out, _ = trim(utterance())
    start = 5 * HOP  # the first frame of the first phone
    assert torch.all(out[:, : start - FADE_IN] == 0)
    gain = (out[0, start - FADE_IN : start] / wav[0, start - FADE_IN : start]).numpy()
    assert gain[0] < 0.01 and gain[-1] > 0.99 and np.all(np.diff(gain) >= -1e-6)
    assert torch.equal(out[:, start : start + 5 * HOP], wav[:, start : start + 5 * HOP])


def test_a_pad_frame_that_is_still_speech_like_is_kept_with_everything_before_it():
    # the model's own onset in the last leading frame (-25 dB, 5 dB under the peak) and a decay in the trailing pad (-33 dB)
    layout = utterance(lead=(-45, -45, -45, -45, -25), blank=(-33, -45, -45), pad=(-45,) * 4)
    wav, out, (lead, tail) = trim(layout)
    assert lead == 4  # the frame at -25 dB stays, the four before it go
    keep_end = 5 + 5 + 1 + 5 + 2 + 2 + 0  # the first frame of the blank after the 。 (-33 dB, 13 dB under the peak)
    assert torch.equal(out[:, 4 * HOP : (keep_end + 1) * HOP], wav[:, 4 * HOP : (keep_end + 1) * HOP])  # the fade-in ends where frame 4 starts
    assert tail == wav.shape[1] // HOP - 1 - keep_end == 6


def test_frames_of_phone_tokens_are_never_touched_however_quiet():
    # a quiet closure inside the speech (-60 dB) and a last phone that is itself quiet (an unreleased final stop, -50 dB)
    layout = [(0, [-45] * 3), (P, [-20] * 3 + [-60] * 2), (0, [-20]), (Q, [-20] * 2 + [-50] * 3), (0, [-45] * 2), (DOT, [-45]), (0, [-45] * 6)]
    wav, out, (lead, tail) = trim(layout)
    first, last_end = 3 * HOP, (3 + 5 + 1 + 5) * HOP
    assert torch.equal(out[:, first:last_end], wav[:, first:last_end])
    assert lead == 3 and tail == wav.shape[1] // HOP - (3 + 5 + 1 + 5)


def test_nothing_to_cut_returns_the_waveform_unchanged():
    layout = utterance(lead=(-22,) * 2, dot=(-24, -28), blank=(-30,) * 3, pad=(-32,) * 4)  # every pad frame within 15 dB of the peak
    wav, out, frames = trim(layout)
    assert torch.equal(out, wav) and frames == (0, 0)


def test_the_threshold_is_relative_to_the_loudest_frame_of_the_chunk():
    quiet = [(t, [level - 30 for level in frames]) for t, frames in utterance()]  # the same chunk 30 dB lower
    wav, out, frames = trim(quiet)
    _, loud_out, loud_frames = trim(utterance())
    assert frames == loud_frames
    assert torch.allclose(out / wav.abs().max(), loud_out / chunk(utterance())[0].abs().max(), atol=1e-5)


def test_no_speech_token_or_a_length_that_does_not_fit_the_counts_is_left_alone():
    wav, counts, x = chunk([(0, [-45] * 3), (DOT, [-45] * 3), (0, [-45] * 3)])
    out, frames = trim_pad_edges(wav, counts, x, punctuation_ids())
    assert torch.equal(out, wav) and frames == (0, 0)
    wav, counts, x = chunk(utterance())
    out, frames = trim_pad_edges(wav[:, :-7], counts, x, punctuation_ids())  # a vocoder that did not give frames x hop samples
    assert torch.equal(out, wav[:, :-7]) and frames == (0, 0)


def test_the_input_is_not_modified():
    wav, counts, x = chunk(utterance())
    before = wav.clone()
    trim_pad_edges(wav, counts, x, punctuation_ids())
    assert torch.equal(wav, before)


# ---- synthesise_wave -----------------------------------------------------------------------------------------------------------------------------------


def fake_models(layout):
    wav, counts, x = chunk(layout)
    n = int(counts.sum())
    acoustic = lambda *a, **k: SimpleNamespace(mu_y=np.zeros((1, 80, n), dtype=np.float32), counts=counts)  # noqa: E731
    decoder = lambda mu, mask, spks, cond, n_timesteps, temperature, streaming: (torch.zeros(1, 80, n), None)  # noqa: E731
    hift = SimpleNamespace(inference=lambda mel: (wav.clone(), None))
    tokens = {k: x[None] for k in ("x", "lang", "tone", "word_pos", "syllable_pos")}
    return acoustic, decoder, hift, tokens, wav


def synth(layout, **kw):
    acoustic, decoder, hift, tokens, wav = fake_models(layout)
    out, info = synthesise_wave(acoustic, decoder, hift, torch.zeros(1, 192), torch.zeros(1, 80), tokens, device=torch.device("cpu"), seed=0, **kw)
    return wav, out, info


def test_synthesise_wave_trims_the_edges_by_default_and_reports_what_it_cut():
    wav, out, info = synth(utterance())
    assert torch.all(out[:, -HOP:] == 0) and torch.all(out[:, :HOP] == 0)
    assert info["trimmed_frames"] == (5, 7)  # the five leading frames; the three blank and four pad frames after the 。
    assert info["frames"] == wav.shape[1] // HOP


def test_trim_edges_false_gives_the_vocoders_waveform_as_it_was():
    wav, out, info = synth(utterance(), trim_edges=False)
    assert torch.equal(out, wav) and info["trimmed_frames"] == (0, 0)
