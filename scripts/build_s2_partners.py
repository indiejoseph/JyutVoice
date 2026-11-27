"""S2 x-vector swap partners (scripts/train_s2.py): for each clip of an S1 cache, up to K other clips of the SAME SOURCE whose unit x-vector has cosine >= `--min-cos` with its own (most similar first). A clip alone in
its recording has no same-recording partner (the Genkai subset keeps at most 4 clips per recording, so about 77% of the samples had none); a near neighbour by x-vector is almost always the same speaker
(CAMPPlus cosines of one speaker are about 0.7+, of different speakers mostly below 0.4), in another recording or session.

    python scripts/build_s2_partners.py --cache $ZR/s1/cache --prefix s1ds --out $ZR/s1/ctr/partners.npz --k 8 --min-cos 0.7
Output npz: ids (n,), source (n,), nbr (n, K) int32 indices into ids (-1 = none), cos (n, K) float16.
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


def neighbours(spk, groups, k=8, min_cos=0.7, chunk=2048):
    """spk: (n, d) unit vectors; groups: (n,) labels (only clips with the same label are candidates). Returns (nbr (n, k) int32, -1 padded; cos (n, k) float32, 0 padded), most similar first, a clip is never its
    own neighbour."""
    import torch

    n = len(spk)
    nbr, cos = np.full((n, k), -1, np.int32), np.zeros((n, k), np.float32)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.nonzero(groups == g)[0]
        if len(idx) < 2:
            continue
        x = torch.from_numpy(np.ascontiguousarray(spk[idx], dtype=np.float32))
        kk = min(k, len(idx) - 1)
        for s in range(0, len(idx), chunk):
            sim = x[s : s + chunk] @ x.T
            sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2.0  # not itself
            v, j = sim.topk(kk, dim=1)
            v, j = v.numpy(), j.numpy()
            ok = v >= min_cos
            rows = idx[s : s + chunk]
            for c in range(kk):
                nbr[rows, c] = np.where(ok[:, c], idx[j[:, c]], -1)
                cos[rows, c] = np.where(ok[:, c], v[:, c], 0.0)
    return nbr, cos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--prefix", default="s1ds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-cos", type=float, default=0.7)
    a = ap.parse_args()
    ids, src, spk = [], [], []
    for meta in sorted(glob.glob(os.path.join(a.cache, f"{a.prefix}_*.meta.npz"))):
        m = np.load(meta, allow_pickle=True)
        ids += [str(x) for x in m["ids"]]; src += [str(x) for x in m["source"]]; spk.append(m["spk"])
    spk = np.concatenate(spk)
    t0 = time.time()
    nbr, cos = neighbours(spk, src, a.k, a.min_cos)
    have = (nbr >= 0).any(1)
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, ids=np.array(ids, dtype=object), source=np.array(src, dtype=object), nbr=nbr, cos=cos.astype(np.float16))
    os.replace(tmp, a.out)
    print(f"{len(ids)} clips, {have.mean() * 100:.1f}% have at least one neighbour with cos >= {a.min_cos}, mean {np.mean((nbr >= 0).sum(1)):.2f} neighbours, {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
