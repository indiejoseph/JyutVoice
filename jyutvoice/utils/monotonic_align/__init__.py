import os

import numpy as np
import torch

from jyutvoice.utils.monotonic_align.core import maximum_path_c


def _gpu_impl():
    if os.environ.get("JYUTVOICE_MAS", "").lower() == "cpu":
        return None
    try:
        from jyutvoice.utils.monotonic_align.mas_triton import maximum_path_gpu
    except Exception:  # noqa: BLE001  (no triton: the Cython path)
        return None
    return maximum_path_gpu


def maximum_path(value, mask):
    """Monotonic alignment search. CUDA tensors: the Triton kernel (mas_triton.py, bit-identical path, no copy to the CPU); otherwise, or with
    JYUTVOICE_MAS=cpu, the Cython version.
    value: [b, t_x, t_y]
    mask: [b, t_x, t_y]
    """
    if value.is_cuda:
        gpu = _gpu_impl()
        if gpu is not None:
            return gpu(value, mask)
    value = value * mask
    device = value.device
    dtype = value.dtype
    value = value.data.cpu().numpy().astype(np.float32)
    path = np.zeros_like(value).astype(np.int32)
    mask = mask.data.cpu().numpy()

    t_x_max = mask.sum(1)[:, 0].astype(np.int32)
    t_y_max = mask.sum(2)[:, 0].astype(np.int32)
    maximum_path_c(path, value, t_x_max, t_y_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)


def fix_event_rows(path, value, mask, x, event_span):
    """Redo the alignment of the rows that carry an inserted event sound (docs/control-tags.md).

    path, value, mask: [b, t_x, t_y] as for maximum_path (path is its result); x [b, t_x] token ids; event_span [b, 2] frames [start, end) or -1 for no event.
    The row's event token (the one id >= the first event symbol, exactly one per row) owns exactly the frames of its span. Monotonicity then splits the problem in two: the
    tokens before it align over the frames before the span and the tokens after it over the frames after the span. (maximum_path itself reads only the sizes of the mask, so a
    mask cannot carry this.) Rows without an event keep their path.
    """
    from jyutvoice.text.symbols import symbol_to_id, event_symbols

    ev0 = symbol_to_id[event_symbols[0]]
    path = path.clone()
    for b in range(x.shape[0]):
        a, e = int(event_span[b, 0]), int(event_span[b, 1])
        if a < 0:
            continue
        n_x, n_y = int(mask[b, :, 0].sum()), int(mask[b, 0].sum())
        k = int((x[b] >= ev0).nonzero()[0])
        assert 1 <= k < n_x - 1 and 0 < a < e < n_y, ("event row: the event token needs a token on each side and its span must lie inside the clip", k, n_x, a, e, n_y)
        assert k <= a and n_x - k - 1 <= n_y - e, ("event row: not enough frames around the span for the other tokens", k, n_x, a, e, n_y)
        path[b] = 0
        path[b, k, a:e] = 1
        ones = lambda r, c: torch.ones(1, r, c, device=value.device, dtype=mask.dtype)
        path[b, :k, :a] = maximum_path(value[b : b + 1, :k, :a], ones(k, a))[0]
        path[b, k + 1 : n_x, e:n_y] = maximum_path(value[b : b + 1, k + 1 : n_x, e:n_y], ones(n_x - k - 1, n_y - e))[0]
    return path
