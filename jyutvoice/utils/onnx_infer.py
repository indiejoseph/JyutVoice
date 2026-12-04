"""What the ONNX command line (infer_onnx.py) and the API (api/service.py) share: the text front end, the speaker x-vector of a clip, and the step from the acoustic
model's output to a waveform (flow decoder + HiFT vocoder, PyTorch). The acoustic model itself is `jyutvoice.utils.onnx_synth.OnnxAcousticModel`."""
import contextlib
import copy
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

from jyutvoice.utils.edge_trim import trim_pad_edges
from jyutvoice.utils.onnx_synth import punctuation_ids

SPK_SAMPLE_RATE = 16000  # CAMPPlus
OUTPUT_SAMPLE_RATE = 24000  # HiFT

_segmenter: Optional[Callable[[str], list]] = None


def get_segmenter() -> Callable[[str], list]:
    """The pydips Cantonese word segmenter (coarse mode, as in training), loaded once."""
    global _segmenter
    if _segmenter is None:
        from pydips import BertModel

        model = BertModel()
        _segmenter = lambda text: model.cut(text, mode="coarse")  # noqa: E731
    return _segmenter


def prepare_text(text: str, lang: str = "yue", segmentation: str = "pydips", normalize: bool = True, jyutping: bool = False) -> str:
    """Raw sentence -> the word-segmented text g2p takes (see jyutvoice.text.text_processor): normalised (numbers, dates, money -> spoken Cantonese), then cut into
    words with pydips, English phrases whole. `segmentation="given"` leaves the words as written.
    `jyutping=True`: Jyutping syllables typed in the text (`nei5 hou2`) are neither normalised nor segmented but kept as separate words (the text between them is prepared as
    usual, run by run); `text_tokens(..., jyutping=True)` then reads them as syllables."""
    from jyutvoice.text.text_processor import has_chinese, normalize_text, segment_mixed

    if jyutping:
        from jyutvoice.text.jyutping_input import split_runs

        runs = split_runs(text)
        if any(kind == "jyutping" for kind, _ in runs):
            parts = [" ".join(value) if kind == "jyutping" else prepare_text(value.strip(), lang, segmentation, normalize) for kind, value in runs if kind == "jyutping" or value.strip()]
            return " ".join(p for p in parts if p)

    if normalize:
        text = normalize_text(text, lang)
    if segmentation == "pydips" and has_chinese(text):
        text = " ".join(segment_mixed(text, get_segmenter()))
    return text


def load_flow_decoder(configs: dict, checkpoint_path: str, device, unpadded_attention: bool = True) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """The CosyVoice2 flow decoder and its speaker layer (what turns the x-vector into the decoder's conditioning) from flow_decoder.pt; `configs` is configs/onnx_infer.yaml.
    `unpadded_attention=False` keeps the attention mask (the ONNX export needs it as an input)."""
    decoder = configs["decoder"].eval().to(device)
    decoder.estimator.unpadded_attention = unpadded_attention  # inference runs one unpadded utterance: the attention mask is all ones and is left out (same output, faster)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    prefix = "decoder."
    decoder.load_state_dict({k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)})
    affine = torch.nn.Linear(configs.get("spk_embed_dim", 192), configs.get("n_feats", 80)).to(device)
    prefix = "spk_embed_affine_layer."
    affine.load_state_dict({k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)})
    return decoder, affine.eval()


def load_meanflow_estimator(decoder: torch.nn.Module, checkpoint_path: str, device, affine: Optional[torch.nn.Module] = None) -> torch.nn.Module:
    """Replace the estimator of `decoder` (from `load_flow_decoder`) by a MeanFlow estimator (`decoder.estimator.*` incl. `time_embed_mixer.weight` of a MeanFlow flow checkpoint, e.g.
    the converted Chatterbox `s3gen_meanflow` that SoulX-Podcast ships), strictly: the tensors must match one for one. With `affine` the speaker layer is loaded from the same checkpoint
    (a MeanFlow student may have been tuned with its own). Sample it with `decoder(..., meanflow=True, n_timesteps=1)`; the CFM path stays available only on a separate decoder."""
    decoder.estimator.enable_meanflow().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    prefix = "decoder.estimator."
    decoder.estimator.load_state_dict({k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)})
    if affine is not None:
        prefix = "spk_embed_affine_layer."
        affine.load_state_dict({k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)})
    return decoder.eval()


class MeanFlowDecoder:
    """A flow decoder that samples with the MeanFlow solver, callable like the CFM decoder (`synthesise_wave` takes either): one estimator call per step with the interval end `r`,
    no classifier-free guidance (it is baked into the distilled weights)."""

    def __init__(self, decoder: torch.nn.Module):
        self.decoder = decoder

    def __call__(self, **kw):
        return self.decoder(**kw, meanflow=True)


def load_student_decoder(decoder: torch.nn.Module, path: str, device=None) -> MeanFlowDecoder:
    """The distilled few-step decoder (docs/intmeanflow-decoder-plan.md, S1): a COPY of `decoder` (from `load_flow_decoder`, which stays the CFM teacher) whose estimator is the S1
    student, i.e. the estimator tensors plus the `time_embed_mixer` of `student_estimator.pt` (or of a training checkpoint, key `student`), loaded strictly. Same speaker layer, same
    noise buffer as the teacher. Sample it with `n_timesteps` 1 or 2 (what was evaluated)."""
    student = copy.deepcopy(decoder)
    device = device if device is not None else next(student.estimator.parameters()).device
    student.estimator.enable_meanflow().to(device)
    state = torch.load(path, map_location=device)
    student.estimator.load_state_dict(state["student"] if isinstance(state, dict) and "student" in state else state)
    return MeanFlowDecoder(student.eval())


def to_16k_mono(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """(channels, samples) at `sample_rate` -> (1, samples) at 16 kHz."""
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != SPK_SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=SPK_SAMPLE_RATE)(waveform)
    return waveform


def extract_spk_embedding(spk_model, speech: torch.Tensor) -> torch.Tensor:
    """CAMPPlus x-vector (1, 192), not yet normalised, of a 16 kHz mono waveform (1, N); `spk_model` is an onnxruntime session of campplus.onnx."""
    feat = kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=SPK_SAMPLE_RATE)
    spk_feat = feat - feat.mean(dim=0, keepdim=True)
    embedding = spk_model.run(None, {spk_model.get_inputs()[0].name: spk_feat.unsqueeze(dim=0).cpu().numpy()})[0]
    return torch.from_numpy(embedding.reshape(1, -1).astype(np.float32))


def _autocast(device: torch.device, dtype: Optional[torch.dtype]):
    """torch.autocast to `dtype` on `device` (weights stay as they are, the matrix products and convolutions run in `dtype`); nothing for None."""
    return contextlib.nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)


def _sync(device: torch.device) -> None:
    """CUDA runs asynchronously: wait for it before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def insert_events(mu_y: np.ndarray, counts: np.ndarray, x: np.ndarray, events: Sequence[Tuple[str, np.ndarray, int]]):
    """Put event sounds into the acoustic model's output (docs/control-tags.md). `mu_y` (1, 80, T_mel) the features the flow decoder gets, `counts` (T_text,) frames of every token, `x` (T_text,)
    token ids (0 = pad or blank), `events` = (where, frames (T_e, 80), token id): "before" puts the frames ahead of the first phone (after the leading pads), "after" behind the last token
    and the blank that follows it (before the end pad); several events at one place keep their order. Returns (mu_y, counts, x) with one more token per event (the event's own id, so
    that `trim_pad_edges` sees a sound there and keeps it)."""
    counts = np.asarray(counts).reshape(-1).astype(np.int64)
    x = np.asarray(x).reshape(-1)
    if counts.shape[0] != x.shape[0] or int(counts.sum()) != mu_y.shape[-1]:
        raise ValueError(f"counts {counts.shape} / x {x.shape} do not describe mu_y {mu_y.shape}")
    phones = np.nonzero(x != 0)[0]
    first, last = (int(phones[0]), int(phones[-1])) if phones.size else (len(x), len(x))
    at = {"before": first, "after": min(last + 2, len(x)) if phones.size else len(x)}
    plan = {}
    for where, frames, token_id in events:
        plan.setdefault(at[where], []).append((np.ascontiguousarray(frames, dtype=np.float32).T[None], int(token_id), int(frames.shape[0])))
    bounds = np.concatenate([[0], np.cumsum(counts)])
    mu_parts, new_counts, new_x, prev = [], [], [], 0
    for pos in sorted(plan):
        mu_parts.append(mu_y[..., bounds[prev] : bounds[pos]]); new_counts.extend(counts[prev:pos]); new_x.extend(x[prev:pos])
        for block, token_id, n in plan[pos]:
            mu_parts.append(block.astype(mu_y.dtype)); new_counts.append(n); new_x.append(token_id)
        prev = pos
    mu_parts.append(mu_y[..., bounds[prev] :]); new_counts.extend(counts[prev:]); new_x.extend(x[prev:])
    return np.concatenate(mu_parts, axis=-1), np.asarray(new_counts, dtype=np.int64), np.asarray(new_x, dtype=x.dtype)


def synthesise_wave(
    acoustic, decoder, hift, spk_embed: torch.Tensor, c: torch.Tensor, tokens: Dict[str, np.ndarray], *, device, seed: int, n_timesteps: int = 10,
    decoder_dtype: Optional[torch.dtype] = None, vocoder_dtype: Optional[torch.dtype] = None, trim_edges: bool = True,
    events: Optional[Sequence[Tuple[str, np.ndarray, int]]] = None, contour: Optional[dict] = None, **acoustic_kwargs
) -> Tuple[torch.Tensor, dict]:
    """One utterance: tokens (`onnx_synth.text_tokens`) -> waveform (1, T) at 24 kHz, float32, on `device`.

    `spk_embed` (1, 192) is the L2-normalised x-vector (a CPU tensor: the acoustic model takes numpy), `c` the decoder's conditioning from it (the speaker layer applied to
    `spk_embed`, on `device`). `seed` seeds the sampling of the acoustic model (durations, ProsodyCFM) and the vocoder's source noise (`torch.manual_seed`); the flow decoder's
    own noise is a buffer that CausalConditionalCFM fills with seed 0 when it is built, the same in every run. So the same seed gives the same waveform in any process on the
    same device (with the same number of threads: sums are not associative; a GPU draws the vocoder's noise from its own generator, so its waveform differs from the CPU's
    for the same seed, its mel does not); `acoustic_kwargs` go to `OnnxAcousticModel.__call__` (length_scale, dp_temperature, ...).
    `decoder_dtype` / `vocoder_dtype` (torch.bfloat16, torch.float16 or None for float32) run the flow decoder / the vocoder under autocast: a gain on a GPU only.
    `events` = [(where, frames, token id)] real event sounds put into the features (`insert_events`).
    `contour` = {"head": ContourHead, "gain": float, "expressiveness": float | None} (jyutvoice.utils.contour_infer): the contour head samples the relative F0 / voiced / energy channels
    from the text side and `decoder` (a ContourStudentDecoder) renders the mel from them; needs ProsodyCFM output and cannot be combined with `events`.
    `trim_edges` silences the pad frames before the first and after the last sound, which the decoder renders as a voice-dependent noise floor (heard as a breath at the end of the
    chunk): see jyutvoice.utils.edge_trim. Returns the waveform and {"frames", "trimmed_frames", "t_acoustic", "t_decoder", "t_vocoder"} (frames of the mel; the frames silenced at the
    start and at the end; seconds spent in the acoustic model, in the flow decoder, and in the flow decoder plus vocoder together)."""
    t0 = time.time()
    res = acoustic(tokens["x"], tokens["lang"], tokens["tone"], tokens["word_pos"], tokens["syllable_pos"], spk_embed.numpy(), seed=seed, **acoustic_kwargs)
    t_acoustic = time.time() - t0
    mu_np, counts, x_ids = res.mu_y, res.counts, tokens["x"][0]
    if events:  # real event sounds (laugh, throat clear ...) go in after the acoustic model: see insert_events
        mu_np, counts, x_ids = insert_events(mu_np, counts, x_ids, events)
    mu_y = torch.from_numpy(mu_np).to(device)
    decoder_kw = {}
    if contour is not None:
        if events:
            raise ValueError("the contour decoder cannot be combined with event tags (<laugh> ...)")
        if res.mu_y_mean is None:
            raise ValueError("the contour decoder needs the ProsodyCFM output (prosody=true)")
        decoder_kw["contour"] = contour["head"].sample(
            tokens["x"], counts, res.enc_out, res.mu_y_mean, spk_embed, acoustic.add_blank, expressiveness=contour.get("expressiveness"), gain=contour.get("gain", 1.0), seed=seed,
        )  # fmt: skip
    t0 = time.time()
    torch.manual_seed(seed)
    with torch.no_grad():
        with _autocast(device, decoder_dtype):
            mel, _ = decoder(
                mu=mu_y, mask=torch.ones(1, 1, mu_y.shape[-1], device=device), spks=c, cond=torch.zeros_like(mu_y), n_timesteps=n_timesteps, temperature=1.0, streaming=False, **decoder_kw,
            )  # fmt: skip
        _sync(device)
        t_decoder = time.time() - t0
        with _autocast(device, vocoder_dtype):
            wav, _ = hift.inference(mel)
        _sync(device)
    wav, trimmed = trim_pad_edges(wav.float(), counts, x_ids, punctuation_ids()) if trim_edges else (wav.float(), (0, 0))
    return wav, {"frames": int(mu_y.shape[-1]), "trimmed_frames": trimmed, "t_acoustic": t_acoustic, "t_decoder": t_decoder, "t_vocoder": time.time() - t0}
