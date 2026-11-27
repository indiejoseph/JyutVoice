#!/usr/bin/env python3
"""
ONNX inference for JyutVoice TTS (Cantonese and Cantonese-English code-mixing).

The text encoder, the duration model (flow-matching sampler, or the regression predictor) and ProsodyCFM run in ONNX Runtime (written by scripts/export_onnx.py,
driven by jyutvoice/utils/onnx_synth.py); the CosyVoice2 flow decoder and the HiFT vocoder run in PyTorch. The speaker is the x-vector of a reference clip (CAMPPlus); the
decoder gets no clip prompt (that needs the speech tokenizer and the flow encoder).

The sentence goes through the training front end: text normalisation (numbers, dates, money -> spoken Cantonese; WeTextProcessing), word segmentation (pydips; English phrases
stay whole), g2p. Without pydips (or with already prepared text) use --segmentation given: the text is then used as written, words separated by spaces.

Usage:
    python infer_onnx.py --onnx_dir onnx_models --text "我喺Zoom開會，但係個microphone有問題。" --ref_audio tmp/ref.wav --output output.wav
"""

import argparse
import os

import torch  # before onnxruntime (imported inside load_session): the other order picks up the system libstdc++, which scipy then rejects
import torchaudio
from hyperpyyaml import load_hyperpyyaml

import numpy as np

from jyutvoice.text.events import Event, split_events
from jyutvoice.text.symbols import symbol_to_id
from jyutvoice.utils.event_library import EventLibrary
from jyutvoice.utils.onnx_infer import (
    extract_spk_embedding,
    load_flow_decoder,
    prepare_text,
    synthesise_wave,
    to_16k_mono,
)
from jyutvoice.utils.onnx_synth import OnnxAcousticModel, load_session, text_tokens


def main():
    parser = argparse.ArgumentParser(description="JyutVoice TTS ONNX Inference", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--lang", default="yue", choices=["yue", "en"], help="yue: Cantonese, English words inside it are read in English; en: English only")
    parser.add_argument("--phone", default=None, help="Phonetic transcription (for Cantonese, optional)")
    parser.add_argument("--segmentation", default="pydips", choices=["pydips", "given"], help="pydips: cut the Chinese parts into words; given: the text is already word-segmented")
    parser.add_argument("--no_text_normalize", action="store_true", help="skip the WeTextProcessing stage (numbers, dates, money, symbols -> spoken Cantonese)")
    parser.add_argument("--ref_audio", required=True, help="Reference audio file for speaker embedding")
    parser.add_argument("--output", required=True, help="Output audio file path")
    parser.add_argument("--onnx_dir", default="onnx_models", help="Directory written by scripts/export_onnx.py (graphs and manifest.json)")
    parser.add_argument("--config", default="configs/onnx_infer.yaml", help="Configuration file path (for decoder and vocoder)")
    parser.add_argument("--flow_decoder_checkpoint", default="pretrained_models/flow_decoder.pt", help="Path to flow decoder weights")
    parser.add_argument("--campplus", default="pretrained_models/campplus.onnx", help="Path to CAMPPlus speaker embedding model")
    parser.add_argument("--hift", default="pretrained_models/hift.pt", help="Path to HiFT vocoder weights")
    parser.add_argument("--n_timesteps", type=int, default=10, help="Number of flow decoder steps")
    parser.add_argument("--length_scale", type=float, default=1.0, help="Speech pace: durations are multiplied by it (1.1 = 10%% slower, pauses too)")
    parser.add_argument("--rounding", choices=["ceil", "round", "cumulative"], help="how predicted durations become frames (default: the exported model's: cumulative for the flow sampler)")
    parser.add_argument("--dp_temperature", type=float, default=0.3, help="flow duration sampler: noise scale for speech tokens")
    parser.add_argument("--dp_pause_temperature", type=float, default=1.0, help="flow duration sampler: noise scale for pause tokens (punctuation, sentence edges)")
    parser.add_argument("--prosody_temperature", type=float, default=0.5, help="ProsodyCFM noise scale")
    parser.add_argument("--prosody_strength", type=float, default=0.75, help="How much ProsodyCFM detail to keep (1 = full, 0 = encoder mean)")
    parser.add_argument("--min_e_nucleus", type=int, default=0, help="Floor in frames for the nucleus of e before ng / k (0 = off; 3 or 4 fix e heard as i in geng, zeng, leng)")
    parser.add_argument("--no_prosody", action="store_true", help="skip ProsodyCFM: the decoder gets the encoder's mean")
    parser.add_argument("--no_trim_edges", action="store_true", help="keep the decoder's own pad frames at both ends (by default they are silenced: a voice-dependent noise floor, heard as a breath)")
    parser.add_argument("--events_dir", default=None, help="Real event sounds for the text tags <laugh> <throat> (default: <onnx_dir>/events when it exists); see docs/control-tags.md")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--use_gpu", action="store_true", help="Use GPU for ONNX inference if available")
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime intra-op threads on the CPU (0: its default)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    with open(args.config, "r") as f:
        configs = load_hyperpyyaml(f)

    print(f"Loading ONNX models from {args.onnx_dir}...")
    acoustic = OnnxAcousticModel(args.onnx_dir, use_gpu=args.use_gpu, threads=args.threads)
    m = acoustic.manifest
    print(f"  duration model: {acoustic.dp_kind}; ProsodyCFM: {'yes' if acoustic.has_prosody and not args.no_prosody else 'no'}; exported from {m['source']['checkpoint']}")

    print(f"Loading flow decoder from {args.flow_decoder_checkpoint} and HiFT vocoder from {args.hift}...")
    decoder, spk_embed_affine_layer = load_flow_decoder(configs, args.flow_decoder_checkpoint, device)
    hift = configs["hift"].eval().to(device)
    hift.load_state_dict(torch.load(args.hift, map_location="cpu"))

    print("Extracting speaker embedding from reference audio...")
    spk_model = load_session(args.campplus, threads=1)
    ref_audio, ref_sr = torchaudio.load(args.ref_audio)
    spk_embed = torch.nn.functional.normalize(extract_spk_embedding(spk_model, to_16k_mono(ref_audio, ref_sr)), dim=1)  # the model normalises it first
    with torch.no_grad():
        c = spk_embed_affine_layer(spk_embed.to(device))  # the flow decoder's speaker conditioning

    kwargs = dict(
        device=device, n_timesteps=args.n_timesteps, rounding=args.rounding, length_scale=args.length_scale, dp_temperature=args.dp_temperature,
        dp_pause_temperature=args.dp_pause_temperature, prosody_temperature=args.prosody_temperature, prosody_strength=args.prosody_strength, min_e_nucleus=args.min_e_nucleus,
        use_prosody=not args.no_prosody, trim_edges=not args.no_trim_edges,
    )  # fmt: skip
    # event tags (<laugh> ...) cut the text into runs; a tag next to a run becomes a real sound put into that run's features
    runs = split_events(args.text) if args.phone is None else [args.text]
    library = EventLibrary.maybe_load(args.events_dir or os.path.join(args.onnx_dir, "events"))
    pieces, info, pending, wavs = [], {"frames": 0, "t_acoustic": 0.0, "t_vocoder": 0.0}, [], []
    for run in runs:
        if isinstance(run, Event):
            if library is None or run.tag not in library.tags:
                raise SystemExit(f"<{run.tag}> is not available: event sounds {library.tags if library else 'none'}")
            (pieces[-1]["after"] if pieces else pending).append(run.tag)
        else:
            pieces.append({"text": run, "before": pending, "after": []})
            pending = []
    if not pieces:
        raise SystemExit("nothing to read (an event tag needs speech next to it)")
    for i, piece in enumerate(pieces):
        text = prepare_text(piece["text"], args.lang, args.segmentation, not args.no_text_normalize)
        print(f"Text: {piece['text']!r} -> {text!r}")
        tokens = text_tokens(text, lang=args.lang, phone=args.phone, add_blank=m["add_blank"])
        rng = np.random.default_rng(args.seed + 7919 * (i + 1))
        events = [(w, library.pick(t, rng), symbol_to_id["<%s>" % t]) for w, tags in (("before", piece["before"]), ("after", piece["after"])) for t in tags]
        wav, one = synthesise_wave(acoustic, decoder, hift, spk_embed, c, tokens, seed=args.seed + i, events=events or None, **kwargs)
        wavs.append(wav.cpu())
        info["frames"] += one["frames"]; info["t_acoustic"] += one["t_acoustic"]; info["t_vocoder"] += one["t_vocoder"]
        print(f"  {one['frames']} frames ({one['frames'] / 50:.2f} s) from {tokens['x'].shape[1]} tokens" + (f", {len(events)} event sound(s)" if events else ""))
    wav = torch.cat(wavs, dim=1)
    t_acoustic, t_vocoder = info["t_acoustic"], info["t_vocoder"]

    torchaudio.save(args.output, wav, 24000)
    dur = wav.shape[1] / 24000
    print(f"Saved {args.output}: {dur:.2f} s of audio")
    print(f"Synthesis time: ONNX acoustic model {t_acoustic:.2f} s + flow decoder and vocoder (PyTorch) {t_vocoder:.2f} s (RTF {(t_acoustic + t_vocoder) / dur:.2f})")


if __name__ == "__main__":
    main()
