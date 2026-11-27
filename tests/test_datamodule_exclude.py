"""TextMelDataModule `exclude_ids`: rows listed in text files (one id per line) are left out of training and validation, and every other row stays on the side of the split it was on.

Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_datamodule_exclude.py`.
"""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("pycantonese")
try:  # before `datasets`: see test_datamodule_mix.py
    import jyutvoice.data.text_mel_datamodule as dm
except Exception as e:  # noqa: BLE001
    pytest.skip(f"datamodule imports unavailable: {e!r}", allow_module_level=True)
datasets = pytest.importorskip("datasets")

N = 40


def rows(n):
    return {
        "id": [f"mce_00_{i:05d}" for i in range(n)], "text": ["我 哋 去 食 飯 。"] * n, "lang": ["yue"] * n, "phone": [None] * n,
        "spk_emb": [[0.1] * 192] * n, "decoder_h": [[[0.0] * 80] * 10] * n,
    }  # fmt: skip


def make_module(path, exclude_ids=None):
    return dm.TextMelDataModule(
        name="t", dataset_path=path, batch_size=2, num_workers=0, pin_memory=False, dataset_valid_ratio=0.25, seed=1, load_durations=False,
        add_blank=True, n_fft=1920, n_feats=80, sample_rate=24000, hop_length=480, win_length=1920, f_min=0, f_max=8000, max_duration=None,
        exclude_ids=exclude_ids,
    )  # fmt: skip


@pytest.fixture()
def ds_path(tmp_path):
    p = str(tmp_path / "ds")
    datasets.Dataset.from_dict(rows(N)).save_to_disk(p)
    return p


def sides(m):
    return set(m.trainset.dataset["id"]), set(m.validset.dataset["id"])


def test_without_a_list_nothing_changes(ds_path):
    m = make_module(ds_path)
    m.setup()
    train, valid = sides(m)
    assert len(train) + len(valid) == N and not (train & valid)


def test_listed_rows_disappear_from_both_sides_and_the_rest_keeps_its_side(ds_path, tmp_path):
    base = make_module(ds_path)
    base.setup()
    train0, valid0 = sides(base)
    drop = sorted(train0)[:3] + sorted(valid0)[:2]  # some from each side
    f = tmp_path / "drop.txt"
    f.write_text("\n".join(drop) + "\n")
    m = make_module(ds_path, str(f))
    m.setup()
    train, valid = sides(m)
    assert not (set(drop) & (train | valid))
    assert train == train0 - set(drop) and valid == valid0 - set(drop)  # same side as without the list: validation stays comparable


def test_file_format_comments_blanks_suffix_and_several_files(tmp_path, ds_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("# a comment\n\nmce_00_00001.flac\nmce_00_00002  # trailing comment\n")
    b.write_text("mce_00_00003.wav\nmce_00_00004\n")
    assert dm.load_exclude_ids([str(a), str(b)]) == {f"mce_00_0000{i}" for i in (1, 2, 3, 4)}
    assert dm.load_exclude_ids(str(b)) == {"mce_00_00003", "mce_00_00004"}
    assert dm.load_exclude_ids(None) == set() and dm.load_exclude_ids([]) == set()


def test_ids_that_are_not_in_the_data_are_ignored(ds_path, tmp_path):
    f = tmp_path / "drop.txt"
    f.write_text("not_a_row\nyue_99999\n")
    m = make_module(ds_path, str(f))
    m.setup()
    train, valid = sides(m)
    assert len(train) + len(valid) == N
