"""Real event sounds put into the features at an event tag (docs/control-tags.md): the text split, the frame insertion, the library."""
import json

import numpy as np
import pytest

from jyutvoice.text.events import Event, has_events, split_events
from jyutvoice.utils.event_library import EventLibrary
from jyutvoice.utils.onnx_infer import insert_events


def test_split_events():
    assert split_events("你好， <laugh> 我係阿明") == ["你好， ", Event("laugh"), " 我係阿明"]
    assert split_events("<throat>你好") == [Event("throat"), "你好"]
    assert split_events("你好<laugh><laugh>") == ["你好", Event("laugh"), Event("laugh")]
    assert split_events("你好") == ["你好"]
    assert split_events("a < b and <notatag>") == ["a < b and <notatag>"]  # only the five tags
    assert has_events("好 <cough>") and not has_events("a < b")


def _toy():
    # blank-interleaved ids of "_ a , b _": pads and blanks are id 0, 5 = a, 3 = a comma (punctuation), 6 = b
    x = np.array([0, 0, 0, 5, 0, 3, 0, 6, 0, 0, 0])
    counts = np.array([1, 1, 1, 4, 1, 6, 1, 4, 1, 2, 1])
    mu = np.arange(int(counts.sum()), dtype=np.float32)[None, None, :].repeat(80, axis=1)  # every frame carries its own index
    return mu, counts, x


def test_insert_after_goes_behind_the_last_token_and_its_blank():
    mu, counts, x = _toy()
    ev = np.full((7, 80), -1.0, dtype=np.float32)
    mu2, c2, x2 = insert_events(mu, counts, x, [("after", ev, 99)])
    assert mu2.shape[-1] == mu.shape[-1] + 7 and int(c2.sum()) == mu2.shape[-1] and c2.shape == x2.shape
    k = int(np.nonzero(x2 == 99)[0][0])
    assert list(x2[:k]) == list(x[:9]) and list(x2[k + 1 :]) == list(x[9:])  # after "... b, blank", before the end pad and its blank
    start = int(c2[:k].sum())
    assert (mu2[0, :, start : start + 7] == -1).all()
    assert (mu2[0, 0, :start] == mu[0, 0, :start]).all() and (mu2[0, 0, start + 7 :] == mu[0, 0, start:]).all()


def test_insert_before_goes_ahead_of_the_first_phone_and_order_is_kept():
    mu, counts, x = _toy()
    a, b = np.full((3, 80), -1.0, dtype=np.float32), np.full((2, 80), -2.0, dtype=np.float32)
    mu2, c2, x2 = insert_events(mu, counts, x, [("before", a, 98), ("before", b, 99), ("after", a, 98)])
    assert list(x2[:5]) == [0, 0, 0, 98, 99] and x2[5] == 5  # first phone follows both events, in order
    assert x2[-3] == 98 and list(x2[-2:]) == [0, 0]  # the end pad and its blank stay last
    assert int(c2.sum()) == mu.shape[-1] + 3 + 2 + 3
    assert (mu2[0, :, 3 : 3 + 3] == -1).all() and (mu2[0, :, 6:8] == -2).all()


def test_insert_with_no_events_is_a_copy_and_mismatches_are_refused():
    mu, counts, x = _toy()
    mu2, c2, x2 = insert_events(mu, counts, x, [])
    assert (mu2 == mu).all() and (c2 == counts).all() and (x2 == x).all()
    with pytest.raises(ValueError):
        insert_events(mu[..., :-1], counts, x, [])


def test_library_round_trip_and_unknown_tag(tmp_path):
    frames = {"laugh_0000": np.ones((10, 80), np.float16), "laugh_0001": np.zeros((12, 80), np.float16), "throat_0000": np.full((8, 80), 2, np.float16)}
    np.savez(tmp_path / "library.npz", **frames)
    meta = [{"tag": k.split("_")[0], "key": k, "frames": v.shape[0], "source": "clip"} for k, v in frames.items()]
    (tmp_path / "library.json").write_text(json.dumps({"format": 1, "events": meta}))
    lib = EventLibrary.maybe_load(str(tmp_path))
    assert lib.tags == ["laugh", "throat"]
    picks = [lib.pick("laugh", np.random.default_rng(s)).shape[0] for s in range(20)]
    assert set(picks) == {10, 12}
    assert lib.pick("laugh", np.random.default_rng(3)).dtype == np.float32
    assert [lib.pick("laugh", np.random.default_rng(7)).shape for _ in range(3)] == [lib.pick("laugh", np.random.default_rng(7)).shape] * 3  # same seed, same event
    with pytest.raises(ValueError, match="no <cough>"):
        lib.pick("cough", np.random.default_rng(0))
    assert EventLibrary.maybe_load(str(tmp_path / "missing")) is None and EventLibrary.maybe_load(None) is None
