"""Train the duration-aware residual head (jyutvoice/models/duration_head.py) on cached encoder features (scripts/build_prosody_cache.py).

    python scripts/train_duration_head.py --cache tmp/head/cache_teacher.pt tmp/head/cache_mce.pt --repeat 1 2 --out-dir tmp/head/run1 --epochs 12 --device cuda

A cache row has the frozen encoder's per-token mean `mu` (T_text, 80) and hidden state `x` (T_text, 192), the real alignment `dur` (frames per token) and the real flow-encoder
states `h` (T_mel, 80). The head sees mu and x repeated for the frame counts plus per-frame duration features, and regresses `h` (mean squared error), so it learns what the
encoder's mean leaves out that depends on the counts. Half of the training rows get the real counts, the other half jittered counts (jyutvoice/prosody/duration_jitter.py: every
token's frames times a log-normal factor, `h` warped to the new grid), which is what teaches it how a phone looks when its duration is not the one of the real clip, the case at
inference, where the duration sampler's counts replace the real ones.

Validation (per cache, EMA-free): the head's MSE against the encoder mean's MSE (`base`), once with the real counts and once with fixed-seed jittered counts. Writes
<out-dir>/duration_head_best.pt (lowest mean validation MSE of the jittered rows) and duration_head_last.pt: {"model_config", "state", "epoch", "val"}.
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from jyutvoice.models.duration_head import DurationResidualHead, frame_features  # noqa: E402
from jyutvoice.prosody.duration_jitter import jitter_row  # noqa: E402


def make_item(row: dict):
    """cache row -> (mu_y (T, 80), h_text_y (T, 192), feats (N, T), target (T, 80)) as float32."""
    dur = row["dur"].long()
    mu_y = torch.repeat_interleave(row["mu"].float(), dur, dim=0)
    h_text = torch.repeat_interleave(row["x"].float(), dur, dim=0)
    target = row["h"].float()
    assert mu_y.shape[0] == target.shape[0], (mu_y.shape, target.shape)
    return mu_y, h_text, frame_features(dur), target


class JitteredRows(torch.utils.data.Dataset):
    """Training rows with jittered counts for a share `p` of them, built in the DataLoader workers (python's `random` is seeded per worker by torch)."""

    def __init__(self, rows, p, sigma):
        self.rows, self.p, self.sigma = rows, p, sigma

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return make_item(jitter_row(r, random, sigma=self.sigma) if random.random() < self.p else r)


def collate(items, device=None):
    T = max(i[0].shape[0] for i in items)
    B = len(items)
    mu = torch.zeros(B, 80, T)
    ht = torch.zeros(B, 192, T)
    ft = torch.zeros(B, items[0][2].shape[0], T)
    tg = torch.zeros(B, 80, T)
    mask = torch.zeros(B, 1, T)
    for b, (m, h, f, t) in enumerate(items):
        n = m.shape[0]
        mu[b, :, :n], ht[b, :, :n], ft[b, :, :n], tg[b, :, :n], mask[b, :, :n] = m.T, h.T, f, t.T, 1.0
    out = (mu, ht, ft, tg, mask)
    return [v.to(device) for v in out] if device is not None else list(out)


def masked_mse(a, b, mask):
    return (((a - b) ** 2) * mask).sum() / (mask.sum() * a.shape[1])


@torch.no_grad()
def evaluate(model, rows, device, jitter: bool, bs=32, seed=1234):
    model.eval()
    rng = random.Random(seed)
    items = [make_item(jitter_row(r, rng) if jitter else r) for r in rows]
    se_head = se_base = n = 0.0
    for i in range(0, len(items), bs):
        mu, ht, ft, tg, mask = collate(items[i:i + bs], device)
        out = model(mu, ht, ft, mask)
        se_head += float((((out - tg) ** 2) * mask).sum())
        se_base += float((((mu - tg) ** 2) * mask).sum())
        n += float(mask.sum()) * 80
    return se_head / n, se_base / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--repeat", nargs="+", type=int, default=None, help="times each cache's training rows are repeated per epoch (one number per cache)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--jitter-p", type=float, default=0.5, help="share of training rows that get jittered counts")
    ap.add_argument("--sigma", type=float, default=0.3, help="log-normal sigma of the count jitter")
    ap.add_argument("--max-valid", type=int, default=600, help="validation rows per cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-feats", action="store_true", help="control: zero the duration features (same inputs, no count information)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    rep = a.repeat or [1] * len(a.cache)
    train, valid = [], {}
    for path, r in zip(a.cache, rep):
        d = torch.load(path, map_location="cpu", weights_only=False)
        train += d["train"] * r
        valid[os.path.basename(path)] = d["valid"][: a.max_valid]
        print(f"{path}: {len(d['train'])} train rows x{r}, {len(valid[os.path.basename(path)])} valid", flush=True)
        del d
    model = DurationResidualHead(hidden=a.hidden, blocks=a.blocks, kernel=a.kernel, dropout=a.dropout, use_feats=not a.no_feats).to(dev)
    print("parameters %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(train) // a.batch_size
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + __import__("math").cos(__import__("math").pi * min(1.0, s / total))))
    loader = torch.utils.data.DataLoader(JitteredRows(train, a.jitter_p, a.sigma), batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers, collate_fn=collate,
                                         persistent_workers=a.workers > 0)
    t0 = time.time()
    best = 1e9
    step = 0
    log = []
    for ep in range(a.epochs):
        model.train()
        tl = 0.0
        for bi, batch in enumerate(loader):
            mu, ht, ft, tg, mask = [v.to(dev) for v in batch]
            loss = masked_mse(model(mu, ht, ft, mask), tg, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tl += float(loss)
            if bi % 200 == 0:
                print(f"ep {ep} step {bi}/{steps_per_epoch} loss {float(loss):.4f} ({time.time() - t0:.0f} s)", flush=True)
            if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
                break
        val = {}
        for name, rows in valid.items():
            for tag, jit in (("real", False), ("jit", True)):
                h, b = evaluate(model, rows, dev, jit)
                val[f"{name}:{tag}"] = {"head": h, "base": b}
        score = sum(v["head"] for k, v in val.items() if k.endswith(":jit")) / len(valid)
        print(f"== epoch {ep} train {tl / max(1, steps_per_epoch):.4f} | " + " | ".join(f"{k} head {v['head']:.4f} base {v['base']:.4f}" for k, v in val.items()), flush=True)
        ck = {"model_config": model.config, "state": model.state_dict(), "epoch": ep, "val": val}
        torch.save(ck, os.path.join(a.out_dir, "duration_head_last.pt"))
        if score < best:
            best = score
            torch.save(ck, os.path.join(a.out_dir, "duration_head_best.pt"))
        log.append({"epoch": ep, "train": tl / max(1, steps_per_epoch), "val": val})
        json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out_dir, "run.json"), "w"), indent=1)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            break


if __name__ == "__main__":
    main()
