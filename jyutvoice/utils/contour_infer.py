"""The contour path of the API (docs/intmeanflow-decoder-plan.md sections 7-9): the contour head samples the three relative channels (F0 in semitones around the clip median, voiced flag, energy in dB) from the
text side only, and a contour-following distilled decoder (S3, 1-2 steps) renders the mel from them. Opt-in (`decoder: contour`), experimental: by ear it was not preferred over the default decoder (section 9).

  ContourHead              the torch ProsodyCFM with its `ctr_*` head (`contour_head.pt`, the model_config + EMA weights of `scripts/train_prosody_cfm.py --contour`); `sample` -> (1, 3, T) raw contour
  ContourStudentDecoder    the S3 student (`student_estimator.pt` + `contour_proj.pt`) behind the same call signature as the CFM decoder, plus `contour=`
  load_contour_student     builds it from a COPY of the CFM decoder (which stays the teacher)
"""
import copy
import os
from typing import Optional

import numpy as np
import torch

from jyutvoice.flow.contour import ContourEstimator, hidden_from_state
from jyutvoice.prosody import contour_head as ch
from jyutvoice.utils.onnx_synth import expand_frames, pause_token_mask, punctuation_ids


class ContourHead:
    """The contour head of a ProsodyCFM checkpoint on `device`. It has no speaker input of its own (the model's speaker vector only enters its decoder_h half, which is discarded here)."""

    def __init__(self, path: str, device):
        from jyutvoice.models.prosody_cfm import ProsodyCFM, mark_class_table
        from jyutvoice.text.symbols import symbols

        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = ProsodyCFM(**ck["model_config"])
        model.load_state_dict(ck["ema"])
        if not getattr(model, "contour", False):
            raise ValueError(f"{path} has no contour head (contour=False)")
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device
        self.class_table = mark_class_table(symbols) if self.model.use_mark else None
        self.punct = punctuation_ids()

    @torch.no_grad()
    def sample(self, x: np.ndarray, counts: np.ndarray, enc_out: np.ndarray, mu_y_mean: np.ndarray, spk_embed: torch.Tensor, add_blank: bool, *, expressiveness: Optional[float] = None,
               gain: float = 1.0, seed: int = 0, temperature: float = 0.5, steps: int = 10) -> torch.Tensor:
        """The contour for one utterance, (1, 3, T) raw units on `device`, in the format the S2 / S3 decoder was trained on (`contour_for_decoder`).
        `x` (1, T_text) token ids with the blanks in, `counts` (T_text,) frames per token, `enc_out` / `mu_y_mean` from `AcousticResult` (`enc_out` (1, C, T_text); `mu_y_mean` (1, 80, T) the encoder mean before ProsodyCFM),
        `spk_embed` (1, 192) the unit x-vector. `expressiveness`: the target F0 sd in semitones (None: no target); `gain` multiplies the F0 channel (clamped to +-12 st, voiced frames only)."""
        from jyutvoice.models.prosody_cfm import mark_features

        counts = counts.astype(np.int64)
        n_tok, n_fr = len(counts), int(counts.sum())
        attn = torch.zeros(1, n_tok, n_fr)
        start = np.cumsum(counts) - counts
        for i, (s, c) in enumerate(zip(start, counts)):
            attn[0, i, s : s + c] = 1.0
        dev = self.device
        mark_y = dist_y = None
        if self.model.use_mark:
            mark_y, dist_y = mark_features(torch.from_numpy(x).long(), attn, self.class_table)
        pause_tok = torch.from_numpy(pause_token_mask(x[0], self.punct, add_blank))[None]
        pause_y, clause_y = ch.frame_pause_features(attn, pause_tok, torch.ones(1, n_tok, dtype=torch.bool))
        y_mask = torch.ones(1, 1, n_fr)
        to = lambda t: None if t is None else t.to(dev)  # noqa: E731
        torch.manual_seed(seed)
        _, c = self.model.sample(
            torch.from_numpy(mu_y_mean).to(dev), torch.from_numpy(expand_frames(enc_out, counts)).to(dev), attn.to(dev), y_mask.to(dev), g=spk_embed.to(dev), n_steps=steps,
            temperature=temperature, mark_y=to(mark_y), dist_y=to(dist_y), pause_y=pause_y.to(dev), clause_y=clause_y.to(dev),
            expr=None if expressiveness is None else torch.tensor([float(expressiveness)], device=dev), ctr_temperature=1.0,
        )  # fmt: skip
        raw = ch.contour_for_decoder(c, y_mask.to(dev), strength=1.0)
        if gain != 1.0:
            raw = raw.clone()
            raw[:, 0] = (raw[:, 0] * gain).clamp(-12.0, 12.0) * raw[:, 1].gt(0.5)
        return raw


class ContourStudentDecoder:
    """The S3 student behind the CFM decoder's call signature: `decoder(mu=, mask=, spks=, cond=, n_timesteps=, temperature=, streaming=, contour=)` -> (mel, None). The sampler is the student's
    uniform-grid MeanFlow sampler on the decoder's fixed noise buffer (`scripts/train_s3.py student_sample`); `contour` None runs the student without a contour."""

    def __init__(self, student: ContourEstimator, rand_noise: torch.Tensor):
        self.student = student
        self.rand_noise = rand_noise

    def __call__(self, mu, mask, spks, cond=None, n_timesteps=2, temperature=1.0, streaming=False, contour=None, **_):
        z = self.rand_noise[:, :, : mu.shape[-1]].to(mu.device).to(mu.dtype) * temperature
        grid = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        zeros = torch.zeros_like(mu)
        for a, b in zip(grid[:-1], grid[1:]):
            v = self.student(z, mask, mu, a.view(1).expand(z.shape[0]), spks, zeros, contour=contour, r=b.view(1).expand(z.shape[0]))
            z = z + (b - a) * v.float()
        return z, None


def load_contour_student(decoder: torch.nn.Module, directory: str, device) -> ContourStudentDecoder:
    """The S3 student of `directory` (`student_estimator.pt`, `contour_proj.pt`) around a COPY of `decoder` (from `load_flow_decoder`, which stays the CFM teacher)."""
    proj = torch.load(os.path.join(directory, "contour_proj.pt"), map_location="cpu")
    copy_ = copy.deepcopy(decoder)
    model = ContourEstimator(copy_.estimator, mu_channels=80, hidden=hidden_from_state({f"proj.{k}": v for k, v in proj.items()}), freeze_backbone=False).to(device)
    model.estimator.enable_meanflow().to(device)
    model.estimator.load_state_dict(torch.load(os.path.join(directory, "student_estimator.pt"), map_location="cpu"))
    model.proj.load_state_dict(proj)
    return ContourStudentDecoder(model.eval().requires_grad_(False), copy_.rand_noise)
