"""Label every word of the rows' sentences with valence, arousal and emphasis, using an OpenAI-compatible chat endpoint (a local vLLM, say).

    export LABEL_API_KEY=...        # only if the endpoint wants one; never passed on the command line
    python scripts/label_words_llm.py --dataset-path "~/data/ds/shards/shard_*" --out labels.jsonl \\
        --base-url http://127.0.0.1:8000/v1 --model <served model name> --workers 16 [--max-rows 2000]

The sentence is the front end's normalised text (so the labels line up with the text units of scripts/build_semantic_cache.py). The model segments and labels it
in one go; answers that do not spell the sentence are sent back with the error, then dropped (see jyutvoice/prosody/llm_labels.py). Output is a JSON-lines file,
one record per row id, appended as rows finish: stop and rerun to resume (`--retry-failed` asks again for rows that failed). Rows with the same text are asked once.
Reads only the id, text and language columns (no audio is decoded).
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    from jyutvoice.data.text_mel_datamodule import TextMelDataModule, column_values
    from jyutvoice.prosody import llm_labels as ll
    from jyutvoice.prosody.units import unit_strings
    from jyutvoice.text.cleaners import clean_text
    from jyutvoice.text.symbols import punctuations

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-path", required=True, nargs="+", help="datasets (globs allowed), as for the training data")
    ap.add_argument("--out", required=True, help="JSON-lines file of labels (appended; resumed when it exists)")
    ap.add_argument("--base-url", default=os.environ.get("LABEL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", required=True, help="the model name the endpoint serves")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tries", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, default=0, help="label at most this many rows (a random sample with --seed; 0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-units", type=int, default=3, help="skip sentences with fewer text units than this (pads excluded)")
    ap.add_argument("--max-units", type=int, default=120, help="skip longer sentences")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--id-column", default="id")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--lang-column", default="lang")
    a = ap.parse_args()

    parts = [TextMelDataModule.load_one(os.path.expanduser(p)) for p in a.dataset_path]
    cols = [a.id_column, a.text_column, a.lang_column]
    ids, texts, langs = [], [], []
    for ds in parts:
        have = [c for c in cols if c in ds.column_names]
        sub = ds.select_columns(have)
        ids += column_values(sub, a.id_column) if a.id_column in have else [f"{len(ids) + i}" for i in range(len(sub))]
        texts += column_values(sub, a.text_column)
        langs += column_values(sub, a.lang_column) if a.lang_column in have else ["yue"] * len(sub)
    order = list(range(len(ids)))
    if a.max_rows and a.max_rows < len(order):
        order = sorted(random.Random(a.seed).sample(order, a.max_rows))
    items, bad = [], 0
    for i in order:
        try:
            norm, *_rest, word2ph = clean_text(texts[i], lang=langs[i], padding=True, return_word2ph=True)
            units = unit_strings(norm, punctuations, langs[i])
            if len(units) != len(word2ph):
                raise ValueError("unit count differs from word2ph")
        except Exception:  # noqa: BLE001  g2p rejects some texts; training skips them as well
            bad += 1
            continue
        if a.min_units <= len(units) - 2 <= a.max_units:
            items.append((str(ids[i]), norm, units))
    print(f"{len(items)} sentences to label ({bad} rows the front end rejects, {len(order) - len(items) - bad} outside the length limits)", flush=True)

    post = ll.make_post(a.base_url, a.model, api_key=os.environ.get("LABEL_API_KEY"), max_tokens=a.max_tokens)
    t0 = time.time()
    stats = ll.run_labelling(items, post, a.out, a.workers, a.max_tries, a.retry_failed,
                             report=lambda s: print(f"{s} {time.time() - t0:.0f} s", flush=True))  # fmt: skip
    print(f"done: {stats} in {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
