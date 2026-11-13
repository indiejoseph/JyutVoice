"""Build an event library (jyutvoice/utils/event_library.py) from a table of candidate events.

    python scripts/build_event_library.py --events tmp/tagpilot/events_story --out onnx_models/events --keep laugh throat --min-score throat=0.6

`--events PREFIX` reads PREFIX.pt (list of (T, 80) tensors, flow-encoder frames) and PREFIX.json (one dict per event: tag, clip, a, b, frames, channel, ast = AST scores on the original
audio, ...), as written by tmp/tagpilot/build_story_events.py. `--keep` names the tags to write; `--min-score tag=x` keeps only the events whose AST score for that tag
(sigh, gasp, laugh, cry or throat_clear; `throat` -> `throat_clear`) is at least x. Every event keeps its source clip in library.json."""
import argparse
import collections
import json
import os

import numpy as np
import torch

AST_KEY = {"throat": "throat_clear", "laugh": "laugh", "sigh": "sigh", "cry": "cry"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--min-score", nargs="*", default=[], help="tag=value pairs")
    a = ap.parse_args()
    frames, meta = torch.load(a.events + ".pt"), json.load(open(a.events + ".json", encoding="utf-8"))
    floor = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.min_score}
    out_meta, arrays, count = [], {}, collections.Counter()
    for f, m in zip(frames, meta):
        t = m["tag"]
        if t not in a.keep or (t in floor and m["ast"].get(AST_KEY.get(t, t), 0.0) < floor[t]):
            continue
        key = "%s_%04d" % (t, count[t]); count[t] += 1
        arrays[key] = f.numpy().astype(np.float16)
        out_meta.append({"tag": t, "key": key, "frames": int(f.shape[0]), "source": m["clip"], "span": [m["a"], m["b"]], "channel": m.get("channel"), "ast": m.get("ast")})
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "library.npz"), **arrays)
    json.dump({"format": 1, "events": out_meta}, open(os.path.join(a.out, "library.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({t: n for t, n in count.items()}, "events ->", a.out, "(%.1f KB)" % (os.path.getsize(os.path.join(a.out, "library.npz")) / 1e3))


if __name__ == "__main__":
    main()
