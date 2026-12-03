"""The CFM flow decoder on a GPU with its estimator compiled by torch.compile(mode="reduce-overhead"), i.e. replayed as CUDA graphs.

Why: the eager decoder on a GPU is limited by kernel launches (about 16k per 10-step request in bf16), not by the GPU's work. Benchmark on an RTX 3090, 10 steps, bf16
(tmp/compile_bench, 2026-12-03): eager 342-355 ms at 0.9-15.8 s of audio, compiled 52-146 ms; mel error against eager fp32 0.32-0.50% (eager bf16: 0.42-0.61%).

How:
- A CUDA graph has fixed shapes, so the mel length is padded up to one of a few buckets and the output cut back. The padded frames must be MASKED: with the mask-free attention of
  `unpadded_attention` the padding changes the real frames by 11-32% (measured); with the mask, by 0.00-0.02%. So the estimator runs with `unpadded_attention = False`, which also
  removes the data-dependent `bool(mask.all())` (a graph break and a GPU sync) from the compiled region.
- The noise of CausalConditionalCFM is a fixed buffer sliced to the length, so the first T frames of the padded noise are the unpadded noise.
- Every call runs on ONE worker thread: compiled CUDA graphs are recorded per thread, and the API calls the decoder from a pool of request threads. Autocast is per thread too,
  so the worker sets it from `dtype` itself.
- A length above the largest bucket runs the eager decoder (same weights, masked attention), on the same thread.
- The first call at each bucket compiles (about 40-50 s on the 3090): `warmup` does them all at start; TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR on a kept volume make later
  starts faster.
"""
import copy
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# mel frames (50 per second): a 100-character chunk is about 15-20 s (750-1000 frames); slow SSML rates go further, and above 2048 the eager decoder takes over
DEFAULT_BUCKETS = (128, 256, 384, 512, 768, 1024, 1536, 2048)


def bucket_for(frames: int, buckets: Sequence[int]) -> Optional[int]:
    """The smallest bucket that holds `frames`, or None when none does."""
    return next((b for b in sorted(buckets) if b >= frames), None)


class CompiledCFMDecoder:
    """Called like CausalConditionalCFM (`decoder(mu=, mask=, spks=, cond=, n_timesteps=, temperature=, streaming=False)` -> (mel, None)) for the plain CFM path.
    `decoder` is the CausalConditionalCFM from `load_flow_decoder`; its estimator is changed in place (`unpadded_attention = False`), so do not share it with an eager path that
    wants the mask-free attention. `compile=False` keeps the bucketing and the worker thread without compiling (tests)."""

    def __init__(self, decoder: torch.nn.Module, dtype: Optional[torch.dtype], buckets: Sequence[int] = DEFAULT_BUCKETS, compile: bool = True):
        self.decoder = decoder
        self.dtype = dtype
        self.buckets = tuple(sorted(buckets))
        decoder.estimator.unpadded_attention = False  # padded buckets need the mask; also keeps `bool(mask.all())` out of the graph
        self.padded = decoder
        if compile:
            import torch._dynamo

            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 4 * len(self.buckets))  # one graph per bucket (and per dtype)
            self.padded = copy.copy(decoder)
            self.padded._modules = dict(decoder._modules)  # a shallow copy shares the child dict: give it its own, so `decoder` keeps the eager estimator
            self.padded.estimator = torch.compile(decoder.estimator, mode="reduce-overhead", dynamic=False)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flow-decoder")

    def _autocast(self, device: torch.device):
        return torch.autocast(device_type=device.type, dtype=self.dtype, enabled=self.dtype is not None)

    def _run(self, mu, mask, spks, cond, n_timesteps, temperature):
        frames = mu.shape[-1]
        bucket = bucket_for(frames, self.buckets)
        with torch.inference_mode(), self._autocast(mu.device):
            if bucket is None:
                mel, _ = self.decoder(mu=mu, mask=mask, spks=spks, cond=cond, n_timesteps=n_timesteps, temperature=temperature, streaming=False)
                return mel
            pad = bucket - frames
            torch.compiler.cudagraph_mark_step_begin()  # a new request: the graphs' previous outputs are no longer needed (they were cut and copied)
            mel, _ = self.padded(
                mu=F.pad(mu, (0, pad)), mask=F.pad(mask, (0, pad)), spks=spks, cond=F.pad(cond, (0, pad)), n_timesteps=n_timesteps, temperature=temperature, streaming=False,
            )  # fmt: skip
            return mel[..., :frames].clone()

    def __call__(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, streaming=False, **kwargs):
        if streaming or kwargs:
            raise ValueError(f"CompiledCFMDecoder serves the plain CFM path only (streaming={streaming}, extra arguments {sorted(kwargs)})")
        cond = torch.zeros_like(mu) if cond is None else cond
        return self._worker.submit(self._run, mu, mask, spks, cond, n_timesteps, temperature).result(), None

    def warmup(self, spks: torch.Tensor, n_timesteps: int = 3) -> float:
        """Compile and record every bucket (a few estimator calls each: CUDA graph trees record on a later call than the first). Returns the seconds it took."""
        t0 = time.time()
        device = spks.device
        for b in self.buckets:
            tb = time.time()
            mu = torch.zeros(1, 80, b, device=device)
            self(mu=mu, mask=torch.ones(1, 1, b, device=device), spks=spks, cond=torch.zeros_like(mu), n_timesteps=n_timesteps, temperature=1.0)
            logger.info("compiled flow decoder: bucket %d frames ready in %.1f s", b, time.time() - tb)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.time() - t0
