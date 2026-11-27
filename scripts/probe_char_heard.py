"""How is one character labelled and how does run22 hear it? For every row with heard Jyutping (tmp/run22_label/heard_yue.jsonl), align the label syllables with the heard ones
(same difflib alignment as build_heard_override.py) and count (label, heard) for the given characters, by source (zjg / mce / corpus / teacher).

    python scripts/probe_char_heard.py --rows 'data/zjg/shards/shard_*' --heard heard_yue.jsonl --chars 咁 噉 [--base-override phone_override_run.json] [--examples 12]
"""
import torch  # noqa: F401
import argparse
import collections
import difflib
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--heard", required=True)
    ap.add_argument("--chars", nargs="+", required=True)
    ap.add_argument("--base-override")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--out")
    ap.add_argument("--context-out", help="jsonl: one row per aligned occurrence: char, label, heard, prev char, next char, previous token (punct or syllable), id")
    a = ap.parse_args()
    import datasets

    from jyutvoice.text.cantonese.readings import cleaned, jyutping_with_overrides
    from jyutvoice.text.symbols import punctuations

    heard = {}
    for line in open(a.heard, encoding="utf-8"):
        j = json.loads(line)
        if "heard" in j:
            heard[j["id"]] = j["heard"].split()
    base = json.load(open(a.base_override, encoding="utf-8")) if a.base_override else {}
    paths = sorted(glob.glob(a.rows)) if any(c in a.rows for c in "*?[") else [a.rows]
    n_rows, n_with_char, n_char = 0, 0, collections.Counter()
    ctx = open(a.context_out, "w", encoding="utf-8") if a.context_out else None
    pairs = collections.Counter()  # (char, label, heard or None for unaligned)
    ex = collections.defaultdict(list)
    for p in paths:
        ds = datasets.load_from_disk(p).select_columns(["id", "text", "lang", "phone"])
        for r in ds:
            n_rows += 1
            if not any(c in r["text"] for c in a.chars):
                continue
            n_with_char += 1
            norm = cleaned(r["text"])
            units = "".join(norm.split())
            phone = base.get(r["id"], r["phone"])
            try:
                toks = phone.split() if phone else jyutping_with_overrides(r["text"], {}).split()
            except Exception:  # noqa: BLE001
                continue
            if len(toks) != len(units):
                continue
            idx = [i for i, t in enumerate(toks) if t not in punctuations and t != "."]
            lab = [toks[i] for i in idx]
            for i in idx:
                if units[i] in a.chars:
                    n_char[(units[i], toks[i])] += 1
            h = heard.get(r["id"])
            if h is None:
                continue
            sm = difflib.SequenceMatcher(None, lab, h, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag not in ("equal", "replace") or i2 - i1 != j2 - j1:
                    for li in range(i1, i2):
                        if units[idx[li]] in a.chars:
                            pairs[(units[idx[li]], lab[li], None)] += 1
                    continue
                for li, hj in zip(range(i1, i2), range(j1, j2)):
                    c = units[idx[li]]
                    if c in a.chars:
                        pairs[(c, lab[li], h[hj])] += 1
                        if ctx:
                            k = idx[li]
                            ctx.write(json.dumps({"id": r["id"], "c": c, "label": lab[li], "heard": h[hj], "p": units[k - 1] if k else "", "n": units[k + 1] if k + 1 < len(units) else "",
                                                  "ptok": toks[k - 1] if k else "^", "ntok": toks[k + 1] if k + 1 < len(toks) else "$", "pos": k, "text": r["text"]}, ensure_ascii=False) + "\n")
                        if len(ex[(c, lab[li], h[hj])]) < a.examples:
                            ex[(c, lab[li], h[hj])].append((r["id"], r["text"]))
        print(f"{p}: rows {n_rows}, with the char {n_with_char}", flush=True)
    print(f"\nrows {n_rows}, rows with {a.chars}: {n_with_char}")
    print("label counts (char, label token): ", dict(n_char))
    tot = collections.Counter()
    for (c, L, H), n in pairs.items():
        tot[(c, L)] += n
    print("\nchar label -> heard (aligned occurrences):")
    for (c, L, H), n in sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
        print(f"  {c} {L} -> {H}: {n} ({100 * n / tot[(c, L)]:.1f}% of {tot[(c, L)]})")
    if a.out:
        json.dump({"pairs": [[c, L, H, n] for (c, L, H), n in pairs.items()], "examples": {"|".join(map(str, k)): v for k, v in ex.items()}}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
