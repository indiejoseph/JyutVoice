"""Text units of a g2p result, the grain at which semantic and prosodic information is attached to the phone sequence.

g2p returns `word2ph`, the number of phones of every text unit: one unit per Chinese character or mark, one per English word or mark, one "_"
separator between neighbouring English words, and a pad unit at each end. `unit_strings` rebuilds the string of every unit by following the
same splitting `jyutvoice.text.script_split.mixed_g2p` does, so `unit_strings(...)[i]` is the text of `word2ph[i]`. `position_units` maps every
position of the (possibly blank-interspersed) phone sequence to its unit, which is how a per-unit quantity reaches the phone tokens and, through
the alignment, the frames.
"""
from typing import Sequence

import torch

from jyutvoice.text.units import SEPARATOR, default_en_words, unit_strings  # noqa: F401  (they live in jyutvoice.text.units now; kept importable from here)


def position_units(word2ph: Sequence[int], n_positions: int) -> torch.Tensor:
    """(n_positions,) long: the unit each phone position belongs to. `n_positions` is P (no blanks) or 2P + 1 (blanks interspersed, bert-vits2's
    rule: a blank takes the unit of the phone before it, the leading blank the leading pad's). Raises when it fits neither."""
    from jyutvoice.text.bert_align import expand_for_sequence

    index = torch.arange(len(word2ph), dtype=torch.float32).unsqueeze(1)
    return expand_for_sequence(index, word2ph, n_positions).squeeze(1).long()
