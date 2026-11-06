"""Prosody cache (scripts/build_prosody_cache.py) plus what the semantic stream trains on: text units, measured prosody per token, LLM word labels.

    python scripts/build_semantic_cache.py --config configs/yue_en_encoder.yaml --ckpt checkpoints_yue_en/checkpoint_epoch=014.ckpt \\
        --dataset-path "~/data/ds/shards/shard_*" --labels labels.jsonl --out ~/data_local/semantic/cache_ds.pt --device cpu --workers 8

Everything build_prosody_cache.py stores (x, mu, dur, h, spk, ids) is stored the same way, so a cache from here trains the baseline ProsodyCFM as well. Added per row
(jyutvoice/prosody/semantic_rows.py has the details): text, norm, units, w2p, uop, tone; raw / summary, the energy, pitch and silence measured on the 50 Hz frames of
the row's audio and summed per token through the alignment (None for rows without audio); labels, the (units, 3) valence / arousal / emphasis of the row from
`--labels` (scripts/label_words_llm.py), only when the record was made for exactly this normalised text.

The audio-heavy part (frame energy, pitch with pyworld) runs in the loader workers; raise `--workers` on a multi-core machine. Rows whose text units cannot be lined
up with the phones are left out (counted). Resume is not supported: build per dataset shard group and train on several caches.
"""
import argparse
import os
import sys
import time

import torch
import torch.multiprocessing
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    from hyperpyyaml import load_hyperpyyaml
    from torch.utils.data import DataLoader

    from jyutvoice.data.text_mel_datamodule import TextMelBatchCollate
    from jyutvoice.prosody import llm_labels as ll
    from jyutvoice.prosody import semantic_rows as sr
    from jyutvoice.text.cleaners import clean_text
    from jyutvoice.text.symbols import punctuations

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset-path", nargs="+", help="use these datasets (globs allowed) instead of the config's data.dataset_path")
    ap.add_argument("--labels", help="JSON-lines word labels from scripts/label_words_llm.py")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=0, help="testing: first N rows of each split")
    ap.add_argument("--margin-db", type=float, default=30.0, help="frames this far below the loud level of the utterance count as silence")
    a = ap.parse_args()
    dev = torch.device(a.device)
    with open(a.config) as f:
        cfg = load_hyperpyyaml(f)
    tts, dm = cfg["tts"], cfg["data"]
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    state = state["state_dict"] if "state_dict" in state else state
    state = {k: v for k, v in state.items() if k.startswith(("encoder.", "spk_embed_affine_layer."))}
    missing, unexpected = tts.load_state_dict(state, strict=False)
    assert not [k for k in missing if k.startswith("encoder.")] and not unexpected, (missing, unexpected)
    tts = tts.eval().to(dev)
    if a.dataset_path:
        dm.hparams.dataset_path = [os.path.expanduser(p) for p in a.dataset_path]
    dm.setup()
    records = ll.read_records(a.labels) if a.labels else {}
    print(f"{len(records)} label records", flush=True)
    out = {"train": [], "valid": [], "meta": {"config": a.config, "ckpt": a.ckpt, "pause_bonus": float(getattr(tts, "pause_bonus", 0.0)), "semantic": True, "labels": a.labels, "margin_db": a.margin_db}}
    skipped = {"front end": 0, "no labels": 0}
    t0 = time.time()
    for split, ds in (("train", dm.trainset), ("valid", dm.validset)):
        ds.return_extras = True
        ds.audio_transform = sr.frame_features  # in the loader workers
        n = min(len(ds), a.max_rows) if a.max_rows else len(ds)
        sub = torch.utils.data.Subset(ds, range(n))
        for bi, b in enumerate(DataLoader(sub, batch_size=16, shuffle=False, num_workers=a.workers, collate_fn=TextMelBatchCollate())):
            extras = b.pop("extras")
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.no_grad():
                _, _, attn = tts(x=b["x"], x_lengths=b["x_lengths"], y=b["y"], y_lengths=b["y_lengths"], lang=b["lang"], tone=b["tone"], word_pos=b["word_pos"],
                                 syllable_pos=b["syllable_pos"], spk_embed=b["spk_embed"], decoder_h=b["decoder_h"], silence=b.get("silence"), pause_mask=b.get("pause_mask"))  # fmt: skip
                spk = F.normalize(b["spk_embed"], dim=1)
                x_enc, mu_x, _ = tts.encoder(b["x"], b["x_lengths"], b["lang"], b["tone"], b["word_pos"], b["syllable_pos"], spk)
            attn = attn.squeeze(1) if attn.dim() == 4 else attn
            for i in range(b["x"].shape[0]):
                tt, ty = int(b["x_lengths"][i]), int(b["y_lengths"][i])
                dur = attn[i, :tt, :ty].sum(-1)
                assert int(dur.sum()) == ty, (split, bi, i, int(dur.sum()), ty)
                row = {
                    "x": x_enc[i, :, :tt].T.half().cpu(), "mu": mu_x[i, :, :tt].T.half().cpu(), "dur": dur.round().to(torch.int16).cpu(),
                    "h": b["decoder_h"][i, :ty].half().cpu(), "spk": b["spk_embed"][i].float().cpu(), "ids": b["x"][i, :tt].to(torch.int16).cpu(),
                }  # fmt: skip
                ex = extras[i]
                try:
                    norm, *_rest, word2ph = clean_text(ex["text"], lang=ex["lang"], phoneme=ex["phone"], padding=True, return_word2ph=True)
                    labels = ll.labels_from_record(records.get(str(ex["id"])), norm, len(word2ph))
                    frames = ex["audio"]  # (energy, F0) per frame, from the loader worker
                    sr.add_semantic_fields(row, text=ex["text"], lang=ex["lang"], norm_text=norm, word2ph=word2ph, tone=b["tone"][i, :tt].cpu(), frames=frames,
                                           labels=labels, punct=punctuations, margin_db=a.margin_db)  # fmt: skip
                except (AssertionError, ValueError, KeyError):
                    skipped["front end"] += 1
                    continue
                skipped["no labels"] += labels is None
                out[split].append(row)
            if bi % 20 == 0:
                print(f"{split}: {len(out[split])}/{n} rows ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out["meta"]["skipped"] = skipped
    torch.save(out, a.out)
    frames_n = sum(r["h"].shape[0] for r in out["train"])
    with_raw = sum(r["raw"] is not None for r in out["train"])
    with_lab = sum("labels" in r for r in out["train"])
    print(f"saved {len(out['train'])} train + {len(out['valid'])} valid rows ({frames_n / 50 / 3600:.1f} h train; {with_raw} with measured prosody, {with_lab} with labels; skipped {skipped}) -> {a.out}, {os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
