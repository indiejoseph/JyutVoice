"""Stage 2 of the production-mu fine-tune data: the teacher's own output as the mel target for the `mu` of `build_s1_pred_cache.py`.

The distillation (`train_s1.py`) puts its training points on the data path z_t = (1 - (1 - sigma) t) z_0 + t x_1 and asks the teacher for the average velocity from there. For `mu` the
acoustic model made there is no recording to give x_1, so x_1 is what the TEACHER renders for that `mu` and x-vector: the production sampler (10 Euler steps on the cosine grid, CFG 0.7, the
decoder's fixed noise buffer, batch 1, mask-free attention), in fp32. The student then learns the teacher's own map on the input distribution the service produces.

Reads the stage-1 parts of `build_s1_pred_cache.py` and writes finished cache parts `<cache>/pred_<stage name>.{mel,mu,meta}` (readable by `S1Cache` / `train_s1.py` like any other part; the source
label is `pred_<pool>`, the eval flag the pair's). Resumable: a part whose meta file exists is skipped.

    JV_ROOT=<code tree> python scripts/generate_s1_teacher_mel.py --stage stage1 --cache s1/cache --pretrained pretrained_models [--shard k/n]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_s1_pred_cache as bp  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402


def fill_part(stage_prefix, out_prefix, teacher_fn):
    """Stage-1 part -> finished cache part with the teacher's output as `mel`. `teacher_fn(mu (80, T) float32, spk (192,)) -> mel (80, T)`. False when `out_prefix` is already there."""
    if os.path.exists(out_prefix + ".meta.npz"):
        return False
    rows = []
    for it in bp.read_stage1(stage_prefix):
        mu = np.asarray(it["mu"], dtype=np.float32).T
        mel = np.asarray(teacher_fn(mu, it["spk"]), dtype=np.float32)
        rows.append(dict(mel=np.ascontiguousarray(mel.T).astype(np.float16), mu=it["mu"].astype(np.float16), spk=np.asarray(it["spk"], dtype=np.float32), id=it["id"], source=it["source"],
                         duration=mu.shape[1] / 50.0, lang="yue", is_eval=it["is_eval"]))
    return pc.write_part(out_prefix, rows, eval_mod=0)


def select_shard(parts, spec):
    """`k/n` -> the parts whose index is k modulo n; `0/1` is all of them. Shards of one list never overlap and together are the whole list."""
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"shard {spec!r}: need 0 <= k < n")
    return parts[k::n]


def make_teacher_fn(device, pretrained, n_timesteps=10):
    import torch
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.utils.onnx_infer import load_flow_decoder

    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    teacher, affine = load_flow_decoder(cfg, os.path.join(pretrained, "flow_decoder.pt"), device)  # the service's decoder: mask-free attention
    teacher.eval().requires_grad_(False)
    affine.eval().requires_grad_(False)

    @torch.no_grad()
    def fn(mu, spk):
        m = torch.from_numpy(mu).unsqueeze(0).to(device)
        c = affine(torch.from_numpy(np.asarray(spk, dtype=np.float32)).unsqueeze(0).to(device))
        mel, _ = teacher(mu=m, mask=torch.ones(1, 1, m.shape[-1], device=device), spks=c, cond=torch.zeros_like(m), n_timesteps=n_timesteps, temperature=1.0, streaming=False)
        return mel[0].float().cpu().numpy()

    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="directory of the stage-1 parts")
    ap.add_argument("--cache", required=True, help="S1 cache directory the finished parts are written to")
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--shard", default="0/1", help="k/n: only the stage parts whose index is k modulo n (n jobs side by side, none writes a part another does)")
    ap.add_argument("--time-limit-s", type=float, default=0, help="stop cleanly after this many seconds (exit code 3): run it again to continue")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    fn = make_teacher_fn(torch.device(a.device), a.pretrained, a.steps)
    parts = sorted(p[: -len(".meta.npz")] for p in glob.glob(os.path.join(a.stage, "stage_*.meta.npz")))
    parts = select_shard(parts, a.shard)
    print(f"{len(parts)} stage parts (shard {a.shard}), teacher ready {time.time() - t0:.0f} s", flush=True)
    done = 0
    for p in parts:
        if a.time_limit_s and time.time() - t0 > a.time_limit_s:
            print("time limit: stopping, run again to continue", flush=True)
            sys.exit(3)
        out = os.path.join(a.cache, "pred_" + os.path.basename(p))
        ts = time.time()
        made = fill_part(p, out, fn)
        done += int(made)
        print(f"{os.path.basename(p)} {'written' if made else 'skip'} {time.time() - ts:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
    print(f"DONE {done} parts written", flush=True)


if __name__ == "__main__":
    main()
