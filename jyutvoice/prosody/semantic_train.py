"""The semantic stream as the ProsodyCFM trainer uses it: encoder + unit vocabulary + the fitted baselines of the targets, turning a batch of cache rows into the
frame-level conditioning (`sem_y`) and the auxiliary head loss, with the three conditions the comparison needs:

    real      the row's own text; with control channels, the heads' predicted energy and pitch                (what inference does)
    shuffle   another row's semantic frames, stretched to this row's length                                   (control: is it the right sentence that helps?)
    none      no semantic conditioning at all                                                                (what the baseline model sees)
    oracle    the row's own text and the MEASURED energy and pitch of its units (training; = real without control channels)

Control channels (`use_ctrl`): four extra frame channels [energy, pitch, energy known, pitch known] of the unit, standardised as the heads are. Training feeds the measured
values (`oracle`, with `ctrl_dropout` blanking whole rows so the model also works without them); inference feeds the heads' predictions, or whatever the user sets for a word.

`state()` / `from_state()` are what goes into a checkpoint next to the ProsodyCFM weights: everything inference needs to turn text into the same conditioning.
"""
from typing import Dict, Optional, Sequence

import torch

from jyutvoice.models.semantic import HEADS, SemanticEncoder, aux_loss, unit_to_frames
from jyutvoice.prosody import heatmap as hm
from jyutvoice.prosody import semantic_rows as sr

MODES = ("real", "shuffle", "none", "oracle")
CTRL = tuple(HEADS.index(n) for n in ("energy", "pitch"))  # the heads whose value can be handed to ProsodyCFM as control


class SemanticStream:
    def __init__(self, enc: SemanticEncoder, vocab: Dict[str, int], fitted: Dict, aux_weights: Sequence[float], use_ctrl: bool = False):
        self.enc, self.vocab, self.fitted, self.use_ctrl = enc, vocab, fitted, use_ctrl
        self.aux_weights = torch.as_tensor(list(aux_weights), dtype=torch.float32)

    @property
    def sem_dim(self) -> int:
        return self.enc.d_model + self.enc.style_dim + (4 if self.use_ctrl else 0)

    def condition(self, rows: Sequence[Dict], b: Dict[str, torch.Tensor], device, mode: str = "real", ctrl_dropout: float = 0.0, ctrl_shift: Optional[torch.Tensor] = None):
        """(sem_y (B, sem_dim, T_mel) or None, aux loss) for the rows of batch `b` (`train_prosody_cfm.make_batch`): every frame gets the vector of its unit and the style
        vector of its sentence (`ctrl_shift` adds to the control values). The aux loss is the heads' error on the rows' targets (0 for mode "none", where the encoder is not run)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if mode == "none":
            return None, torch.zeros((), device=device)
        sb = sr.make_semantic_batch(rows, self.vocab, device)
        out = self.enc(sb["unit_ids"], sb["unit_mask"])
        n_frames = b["attn"].shape[-1]
        unit = unit_to_frames(out["unit"], sb["unit_of_tok"], b["attn"])
        style = out["style"].unsqueeze(-1).expand(-1, -1, n_frames)
        parts = [unit, style]
        if self.use_ctrl:
            if mode == "oracle":
                value, known = sb["target"][..., list(CTRL)], sb["target_mask"][..., list(CTRL)]
            else:  # the heads' own prediction, for the speech units; no gradient: control is an input, the heads are trained by the aux loss
                value, known = out["heads"][..., list(CTRL)].detach(), sb["speech_mask"].unsqueeze(-1).expand(-1, -1, len(CTRL))
            if ctrl_shift is not None:  # a user's override: standardised units added to the unit's energy / pitch, (B, U, 2)
                value = value + ctrl_shift.to(value)
            ctrl_u = torch.cat([value * known, known.to(value.dtype)], -1)
            ctrl = unit_to_frames(ctrl_u, sb["unit_of_tok"], b["attn"])
            if ctrl_dropout > 0.0:
                ctrl = ctrl * (torch.rand(ctrl.shape[0], 1, 1, device=ctrl.device) >= ctrl_dropout).to(ctrl.dtype)
            parts.append(ctrl)
        sem_y = torch.cat(parts, 1) * b["y_mask"]
        aux = aux_loss(out["heads"], sb["target"], sb["target_mask"], self.aux_weights.to(device))
        if mode == "shuffle":
            sem_y = sr.shuffle_sem_frames(sem_y, b["y_lengths"])
        return sem_y, aux

    def state(self) -> Dict:
        return {
            "config": dict(self.enc.config), "encoder": self.enc.state_dict(), "vocab": dict(self.vocab), "heads": list(HEADS), "aux_weights": self.aux_weights.tolist(), "use_ctrl": self.use_ctrl,
            "fitted": {"baselines": self.fitted["baselines"].to_dict(), "norm": dict(self.fitted["norm"])},
        }  # fmt: skip

    @classmethod
    def from_state(cls, state: Dict, device=None) -> "SemanticStream":
        assert list(state["heads"]) == list(HEADS), f"checkpoint heads {state['heads']} differ from this code's {list(HEADS)}"
        enc = SemanticEncoder(**state["config"])
        enc.load_state_dict(state["encoder"])
        fitted = {"baselines": hm.Baselines.from_dict(state["fitted"]["baselines"]), "norm": dict(state["fitted"]["norm"])}
        return cls(enc.to(device) if device else enc, dict(state["vocab"]), fitted, state["aux_weights"], state.get("use_ctrl", False))
