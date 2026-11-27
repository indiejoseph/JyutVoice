"""Narrow reading corrections from run22's heard Jyutping: replace a label syllable only when run22 heard ANOTHER DICTIONARY READING OF THE SAME CHARACTER.

    python scripts/build_heard_override.py --rows 'data/zjg/shards/shard_*' --heard heard_yue.jsonl --out zjg_heard [--base-override phone_override.json]
        [--min-count 3] [--keep-mergers]

g2p (ToJyutping + colloquial.py) picks one reading per character; storytellers and readers often use the other one (平西王 ping4 not peng4, 大名 ming4
not meng2, 一聲 seng1 not sing1, 唧 zek1 not zik1). run22's transcript of the clip (scripts outside: tmp/run22_label/label_run22.py) is aligned with the
label syllables (difflib, whole syllables; only equal-length replace blocks are used) and a label syllable L of character c is replaced by the heard H when
  * H is one of ToJyutping's candidate readings of c (so H is a real reading of that character, not a recognition slip to another word),
  * L and H do not differ only by a Hong Kong merger (tone 3/6, 4/6, 2/5, onset n/l, ng/-, gw/g): the recogniser is least reliable there
    (--keep-mergers to allow them),
  * the triple (c, L, H) occurs at least --min-count times in this source (single slips are scattered; reading choices repeat).

The label is what training feeds: the row's `phone` string (or --base-override's string for that id: the existing corrected corpus labels), else
g2p's own readings (`readings.jyutping_with_overrides(text, {})`). Rows whose phones cannot be given as a string (code-mixed rows: the multilingual
front end takes no phoneme input) are counted and skipped.

Writes <out>.json ({row id: phone string}, merged over --base-override when given, for TextMelDataModule(phone_override=...)),
<out>_changes.parquet (one row per replaced syllable: id, unit, char, word, label, heard, text) and <out>_stats.txt.
"""
import torch  # noqa: F401  (before pyarrow / datasets: CXXABI on blackbox)
import argparse
import collections
import difflib
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


PARTICLES = set("呢吖啊嘞喇咯㗎啦囉噃喎嘅咩呀吓啫唧啩咋嘛")


def tier(ch, L, H, cr):
    """particle (sentence-final particles: their tone is partly intonation), tone (same onset and rime), onset (same rime), rime (anything else)."""
    if ch in PARTICLES:
        return "particle"
    p1, p2 = cr.parse(L), cr.parse(H)
    if not p1 or not p2:
        return "rime"
    if p1[:2] == p2[:2]:
        return "tone"
    return "onset" if p1[1] == p2[1] else "rime"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="dataset dir or glob of shard dirs (id, text, lang, phone)")
    ap.add_argument("--heard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-override")
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--keep-mergers", action="store_true")
    ap.add_argument("--tiers", default="rime,tone,onset,particle", help="kinds of change to apply (see tier())")
    ap.add_argument("--min-word-rate", type=float, default=0.0, help="apply only when run22 heard the new reading in at least this share of the word's occurrences")
    ap.add_argument("--min-word-count", type=int, default=1)
    ap.add_argument("--no-syllabic-nasal", action="store_true", help="skip changes to or from a syllabic nasal (吳 ng4 -> m4): a Hong Kong merger the merger rule cannot parse; ear check 2026-11-25: run22's m4 wrong 4/4")
    ap.add_argument("--max-reverse-share", type=float, default=None, help="skip (c, L, H) when (c, H, L) is proposed at least this share as often: free variation (嚟 lai4/lei4, 輕 hing1/heng1), no single right label")
    a = ap.parse_args()
    import datasets
    import pandas as pd
    import ToJyutping

    import correct_readings as cr
    from jyutvoice.text import text_to_sequence
    from jyutvoice.text.cantonese.readings import cleaned, jyutping_with_overrides
    from jyutvoice.text.symbols import punctuations

    heard = {}
    for line in open(a.heard, encoding="utf-8"):
        j = json.loads(line)
        if "heard" in j:
            heard[j["id"]] = j["heard"].split()
    base = json.load(open(a.base_override, encoding="utf-8")) if a.base_override else {}
    cand_cache = {}

    def candidates(ch):
        if ch not in cand_cache:
            try:
                cand_cache[ch] = set(ToJyutping.get_jyutping_candidates(ch)[0][1])
            except Exception:  # noqa: BLE001
                cand_cache[ch] = set()
        return cand_cache[ch]

    paths = sorted(glob.glob(a.rows)) if any(c in a.rows for c in "*?[") else [a.rows]
    st = collections.Counter()
    proposals = []  # (id, unit, char, word, L, H)
    rowinfo = {}  # id -> (text, lang, label tokens or None, units)
    word_total, word_heard, off_at = collections.Counter(), collections.Counter(), {}  # word-level consistency of a reading change
    for p in paths:
        ds = datasets.load_from_disk(p).select_columns(["id", "text", "lang", "phone"])
        for r in ds:
            st["rows"] += 1
            h = heard.get(r["id"])
            if h is None:
                continue
            if r["id"] in rowinfo:
                st["duplicate id"] += 1
                continue
            st["rows with heard"] += 1
            norm = cleaned(r["text"])
            units = "".join(norm.split())
            phone = base.get(r["id"], r["phone"])
            try:
                toks = phone.split() if phone else jyutping_with_overrides(r["text"], {}).split()
            except Exception:  # noqa: BLE001
                st["skip: g2p does not line up"] += 1
                continue
            if len(toks) != len(units):
                st["skip: label tokens != characters"] += 1
                continue
            if not phone:
                try:  # can this row take a phone string at all? (code-mixed rows cannot)
                    text_to_sequence(r["text"], r["lang"], " ".join(toks))
                except Exception:  # noqa: BLE001
                    st["skip: row takes no phone string (code-mixed)"] += 1
                    continue
            rowinfo[r["id"]] = (r["text"], r["lang"], phone, toks)
            # word of each unit, for the report
            word_of, off_of = [], []
            for w in norm.split():
                for o in range(len(w)):
                    word_of.append(w)
                    off_of.append(o)
            idx = [i for i, t in enumerate(toks) if t not in punctuations and t != "."]
            lab = [toks[i] for i in idx]
            sm = difflib.SequenceMatcher(None, lab, h, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag not in ("equal", "replace") or i2 - i1 != j2 - j1:
                    continue
                for li, hj in zip(range(i1, i2), range(j1, j2)):
                    u = idx[li]
                    L, H, ch = lab[li], h[hj], units[u]
                    word_total[(word_of[u], off_of[u], L)] += 1  # every aligned occurrence of this syllable of this word
                    if tag == "equal":
                        continue
                    st["aligned substitutions"] += 1
                    if H not in candidates(ch):
                        st["sub: heard is not a reading of the character"] += 1
                        continue
                    if not a.keep_mergers and cr.merger_only(L, H):
                        st["sub: merger-only difference (skipped)"] += 1
                        continue
                    proposals.append((r["id"], u, ch, word_of[u], L, H))
                    word_heard[(word_of[u], off_of[u], L, H)] += 1
                    off_at[(r["id"], u)] = off_of[u]
        print(f"{p}: {dict(st)}", flush=True)
    trip = collections.Counter((c, L, H) for _, _, c, _, L, H in proposals)
    st["proposals (reading of the same character)"] = len(proposals)
    allp = []
    for rid, u, c, w, L, H in proposals:
        o = off_at[(rid, u)]
        allp.append({"id": rid, "unit": u, "char": c, "word": w, "label": L, "heard": H, "tier": tier(c, L, H, cr), "triple_n": trip[(c, L, H)],
                     "word_n": word_total[(w, o, L)], "word_heard_n": word_heard[(w, o, L, H)], "word_rate": word_heard[(w, o, L, H)] / max(1, word_total[(w, o, L)])})
    import pandas as pd

    pd.DataFrame(allp).to_parquet(a.out + "_proposals.parquet")  # every proposal with its tier and word-level rate, for audits
    keep_tiers = set(a.tiers.split(","))
    kept = [(x["id"], x["unit"], x["char"], x["word"], x["label"], x["heard"]) for x in allp
            if x["triple_n"] >= a.min_count and x["tier"] in keep_tiers and x["word_rate"] >= a.min_word_rate and x["word_heard_n"] >= a.min_word_count
            and not (a.no_syllabic_nasal and (re.fullmatch(r"(ng|m)[1-6]", x["label"]) or re.fullmatch(r"(ng|m)[1-6]", x["heard"])))
            and not (a.max_reverse_share is not None and trip[(x["char"], x["heard"], x["label"])] >= a.max_reverse_share * x["triple_n"])]
    st[f"kept (tiers {a.tiers}, triple >= {a.min_count}, word rate >= {a.min_word_rate}, word count >= {a.min_word_count})"] = len(kept)
    by_id = collections.defaultdict(dict)
    for rid, u, ch, w, L, H in kept:
        by_id[rid][u] = H
    out, changes, failed = dict(base), [], 0
    for rid, ov in by_id.items():
        text, lang, phone, toks = rowinfo[rid]
        new = list(toks)
        for u, H in ov.items():
            new[u] = H
        s = " ".join(new)
        try:
            text_to_sequence(text, lang, s)
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        out[rid] = s
    st["rows changed"] = len(by_id) - failed
    st["rows failed the front-end check"] = failed
    for rid, u, ch, w, L, H in kept:
        if rid in out and rid in by_id:
            changes.append({"id": rid, "unit": u, "char": ch, "word": w, "label": L, "heard": H, "text": rowinfo[rid][0]})
    json.dump(out, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    df = pd.DataFrame(changes)
    df.to_parquet(a.out + "_changes.parquet")
    lines = [f"{k}: {v}" for k, v in st.items()]
    lines.append("\ntop (char, label -> heard):")
    for (c, L, H), n in collections.Counter((x["char"], x["label"], x["heard"]) for x in changes).most_common(40):
        lines.append(f"  {c} {L} -> {H}  {n}")
    lines.append("\nby kind of change:")
    kinds = collections.Counter()
    for x in changes:
        p1, p2 = cr.parse(x["label"]), cr.parse(x["heard"])
        if not p1 or not p2:
            kinds["unparsed"] += 1
            continue
        (o1, r1, t1), (o2, r2, t2) = p1, p2
        kinds["tone only" if (o1, r1) == (o2, r2) else "onset only" if r1 == r2 else "rime" + (" + tone" if t1 != t2 else "") + (" + onset" if o1 != o2 else "")] += 1
    lines += [f"  {k}: {v}" for k, v in kinds.most_common()]
    open(a.out + "_stats.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
