"""The flow decoder's estimator without its attention mask (`CausalConditionalDecoder.unpadded_attention`).

At inference every row is one unpadded utterance, so the mask is all ones and the attention bias it builds is all zeros: skipping it gives the same output, faster (measured 1.12-1.20x on
the CPU). It is a flag, off by default, so training, streaming and the ONNX export (which traces with the mask as an input) keep the mask; `onnx_infer.load_flow_decoder` turns it on for
the command line and the API. With a padded row the flag does nothing (the mask is used).
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_flow_estimator_mask.py`.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("diffusers")
pytest.importorskip("conformer")
from jyutvoice.flow.decoder import CausalConditionalDecoder


def tiny_estimator():
    torch.manual_seed(0)
    est = CausalConditionalDecoder(
        in_channels=320, out_channels=80, channels=[32], dropout=0.0, attention_head_dim=16, n_blocks=1, num_mid_blocks=2, num_heads=2, act_fn="gelu",
        static_chunk_size=50, num_decoding_left_chunks=-1,
    ).eval()  # fmt: skip
    g = torch.Generator().manual_seed(7)
    for p in est.parameters():  # layers that start at zero would make every output equal
        if p.abs().max() == 0:
            p.data = torch.randn(p.shape, generator=g) * 0.1
    return est


def inputs(T, mask=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    return n(2, 80, T), torch.ones(2, 1, T) if mask is None else mask, n(2, 80, T), torch.rand(2, generator=g), n(2, 80), n(2, 80, T)


def run(est, args, flag, **kw):
    est.unpadded_attention = flag
    with torch.no_grad():
        return est(*args, **kw)


def test_the_flag_is_off_by_default():
    assert tiny_estimator().unpadded_attention is False


@pytest.mark.parametrize("T", [7, 64, 131])
def test_without_padding_the_output_is_the_same(T):
    est = tiny_estimator()
    args = inputs(T, seed=T)
    torch.testing.assert_close(run(est, args, True), run(est, args, False), atol=1e-6, rtol=0)


def test_the_mask_is_really_skipped_when_the_flag_is_on(monkeypatch):
    import jyutvoice.flow.decoder as dmod

    calls = []
    real = dmod.mask_to_bias
    monkeypatch.setattr(dmod, "mask_to_bias", lambda m, dtype: calls.append(1) or real(m, dtype))
    est = tiny_estimator()
    run(est, inputs(40), True)
    assert calls == []
    run(est, inputs(40), False)
    assert len(calls) == 1 + 2 + 1  # one per down, mid and up block


def test_a_padded_row_still_uses_the_mask_whatever_the_flag():
    est = tiny_estimator()
    mask = torch.ones(2, 1, 40)
    mask[1, :, 25:] = 0  # the second row is padded
    args = inputs(40, mask)
    with_flag, without = run(est, args, True), run(est, args, False)
    torch.testing.assert_close(with_flag, without, atol=1e-6, rtol=0)
    ones = run(est, inputs(40), True)
    assert not torch.allclose(with_flag[1], ones[1], atol=1e-4)  # the padding really changes row 1: the mask was honoured


def test_streaming_keeps_its_chunk_mask():
    est = tiny_estimator()
    args = inputs(120)
    torch.testing.assert_close(run(est, args, True, streaming=True), run(est, args, False, streaming=True), atol=1e-6, rtol=0)
    assert not torch.allclose(run(est, args, False, streaming=True), run(est, args, False, streaming=False), atol=1e-4)  # the chunked attention is a different computation


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "pretrained_models", "flow_decoder.pt")), reason="pretrained_models/flow_decoder.pt is not here")
def test_the_loaders_turn_it_on_for_inference_and_off_for_the_export():
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.utils.onnx_infer import load_flow_decoder

    ckpt = os.path.join(ROOT, "pretrained_models", "flow_decoder.pt")
    with open(os.path.join(ROOT, "configs", "onnx_infer.yaml")) as f:
        decoder, _ = load_flow_decoder(load_hyperpyyaml(f), ckpt, "cpu")
    assert decoder.estimator.unpadded_attention is True
    with open(os.path.join(ROOT, "configs", "onnx_infer.yaml")) as f:
        decoder, _ = load_flow_decoder(load_hyperpyyaml(f), ckpt, "cpu", unpadded_attention=False)
    assert decoder.estimator.unpadded_attention is False
    spec_path = os.path.join(ROOT, "scripts", "export_onnx.py")
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_onnx", spec_path)
    export_onnx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_onnx)
    est = export_onnx.load_estimator(os.path.join(ROOT, "configs", "onnx_infer.yaml"), ckpt)
    assert est.unpadded_attention is False  # the export traces the mask as an input and must keep it
