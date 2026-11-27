"""Monotonic alignment search on the GPU (Triton): the same algorithm and the same float32 operations as core.pyx, so the path is bit-identical.

Why: core.pyx runs on the CPU and needs the (B, T_text, T_mel) values copied over; in duration-sampler training on a 3080 it took 35% of a batch-16 step
and 77% of a batch-64 step (winrex, 2026-11-25), so larger batches got slower. Here one program handles one batch row: the forward pass walks the frames
(column y) in order with the text positions x as a vector, the backtrack walks back over the stored values exactly as core.pyx does (a strict `<` decides
the step, and index == y forces it).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mas_kernel(V, P, TX, TY, T_x, stride_b, neg, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    t_x = tl.load(TX + b)
    t_y = tl.load(TY + b)
    base = V + b * stride_b  # values laid out (T_y, T_x): frame y is a contiguous row
    xs = tl.arange(0, BLOCK)
    inside = xs < T_x
    for y in range(0, t_y):
        cur = tl.load(base + y * T_x + xs, mask=inside, other=0.0)
        has_prev = y > 0
        p = tl.load(base + (y - 1) * T_x + xs, mask=inside & has_prev, other=neg)  # value[x, y-1]
        pp = tl.load(base + (y - 1) * T_x + xs - 1, mask=inside & (xs >= 1) & has_prev, other=neg)  # value[x-1, y-1]
        pp = tl.where((xs == 0) & (y == 0), 0.0, pp)  # x == 0: v_prev = 0 at y == 0, else max_neg_val
        v_cur = tl.where(xs == y, neg, p)  # x == y: v_cur = max_neg_val
        new = tl.maximum(v_cur, pp) + cur
        lo = tl.maximum(t_x + y - t_y, 0)
        hi = tl.minimum(t_x, y + 1)
        tl.store(base + y * T_x + xs, new, mask=(xs >= lo) & (xs < hi))
        tl.debug_barrier()  # the next frame reads this one, including neighbouring x written by other threads
    pb = P + b * stride_b
    index = t_x - 1
    for k in range(0, t_y):
        y = t_y - 1 - k
        tl.store(pb + y * T_x + index, 1)
        ym = tl.maximum(y - 1, 0)
        a = tl.load(base + ym * T_x + index)
        c = tl.load(base + ym * T_x + tl.maximum(index - 1, 0))
        step = (y > 0) & (index != 0) & ((index == y) | (a < c))  # at y == 0 the path is already at x == 0 (index <= y always)
        index = index - step.to(tl.int32)


def maximum_path_gpu(value: torch.Tensor, mask: torch.Tensor, max_neg_val: float = -1e9) -> torch.Tensor:
    """value, mask: [b, t_x, t_y] on a CUDA device -> 0/1 path [b, t_x, t_y] in value's dtype (as monotonic_align.maximum_path)."""
    dtype = value.dtype
    v = (value * mask).float()  # core.pyx: value * mask, then float32
    B, T_x, T_y = v.shape
    t_x = mask.sum(1)[:, 0].to(torch.int32).contiguous()
    t_y = mask.sum(2)[:, 0].to(torch.int32).contiguous()
    vt = v.transpose(1, 2).contiguous()  # (B, T_y, T_x)
    path = torch.zeros_like(vt, dtype=torch.int32)
    if B and T_x and T_y:
        block = max(16, triton.next_power_of_2(T_x))
        _mas_kernel[(B,)](vt, path, t_x, t_y, T_x, T_x * T_y, max_neg_val, BLOCK=block, num_warps=4 if block <= 256 else 8)
    return path.transpose(1, 2).to(dtype)
