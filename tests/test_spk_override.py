"""Speaker-level x-vectors (scripts/build_spk_override.py) and the data module's `spk_override` table."""
import importlib.util
import os

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("bso", os.path.join(ROOT, "scripts", "build_spk_override.py"))
bso = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bso)

from jyutvoice.data.text_mel_datamodule import TextMelDataset, load_spk_override  # noqa: E402


def three_speakers(n=30, seed=0):
    rng = np.random.default_rng(seed)
    centres = bso.unit(rng.standard_normal((3, 192)))
    labels = np.repeat(np.arange(3), n)
    vecs = (centres[labels] + 0.03 * rng.standard_normal((3 * n, 192))).astype(np.float32) * 10  # same-speaker cosine ~0.85, as for real x-vectors
    return vecs, labels


def test_clustering_recovers_well_separated_speakers():
    vecs, labels = three_speakers()
    got = bso.cluster(bso.unit(vecs), threshold=0.5)
    assert len(set(got)) == 3
    for lab in range(3):
        assert len(set(got[labels == lab])) == 1


def test_swap_takes_another_clip_of_the_same_speaker_never_its_own():
    vecs, labels = three_speakers()
    labels[0] = 9  # a one-clip speaker keeps its own vector
    new, partner = bso.assign(labels, vecs, "swap", np.random.default_rng(1))
    assert partner[0] == -1 and np.array_equal(new[0], vecs[0])
    moved = np.flatnonzero(partner >= 0)
    assert len(moved) == len(vecs) - 1
    assert (partner[moved] != moved).all()
    assert (labels[partner[moved]] == labels[moved]).all()
    assert np.array_equal(new[moved], vecs[partner[moved]])


def test_mean_mode_gives_every_row_its_speaker_mean():
    vecs, labels = three_speakers()
    new, _ = bso.assign(labels, vecs, "mean", np.random.default_rng(0))
    for lab in range(3):
        np.testing.assert_allclose(new[labels == lab], np.broadcast_to(vecs[labels == lab].mean(0), new[labels == lab].shape), rtol=1e-6)


def test_dataset_reads_the_override_and_falls_back_to_the_row(tmp_path):
    p = tmp_path / "o.npz"
    v = np.arange(192, dtype=np.float32)
    np.savez(p, ids=np.array(["a"]), spk=v[None], speaker=np.array(["s0"]))
    table = load_spk_override(str(p))
    assert set(table) == {"a"} and np.array_equal(table["a"], v)
    assert load_spk_override(None) == {}
    ds = TextMelDataset.__new__(TextMelDataset)
    ds.spk_override = table
    assert torch.equal(torch.from_numpy(ds.spk_override["a"].copy()), torch.from_numpy(v))
