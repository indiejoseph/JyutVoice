"""LLM word labels (valence, arousal, emphasis): prompt text, tolerant parsing, alignment to the text units, retries, resumable output.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_llm_labels.py
"""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.prosody import llm_labels as ll  # noqa: E402

UNITS_YUE = ["", "我", "好", "高", "興", ",", "唔", "好", "嬲", ""]
UNITS_MIX = ["", "我", "哋", "book", "_", "咗", "Zoom", "_", "meeting", ""]


def test_render_units_joins_characters_and_spaces_english_words():
    assert ll.render_units(UNITS_YUE) == "我好高興,唔好嬲"
    assert ll.render_units(["", "Hello", "_", ",", "_", "nice", ""]) == "Hello , nice"
    assert ll.render_units(UNITS_MIX) == "我哋 book 咗 Zoom meeting"  # English words stand apart from Chinese characters, as a reader would write them


def test_prompt_contains_the_text_the_scales_and_asks_for_json():
    msgs = ll.build_messages("我好高興")
    joined = "\n".join(m["content"] for m in msgs)
    assert "我好高興" in joined and "valence" in joined and "arousal" in joined and "emphasis" in joined and "JSON" in joined
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user" and msgs[-1]["content"].endswith("我好高興")


def test_parse_plain_json_with_words_as_lists():
    r = ll.parse_response('{"utterance": {"valence": 0.6, "arousal": 0.7}, "words": [["我", 0, 0.2, 0], ["好高興", 0.8, 0.8, 0.5]]}')
    assert r["words"] == [("我", 0.0, 0.2, 0.0), ("好高興", 0.8, 0.8, 0.5)]
    assert r["utterance"] == (0.6, 0.7)


def test_parse_strips_code_fences_and_thinking():
    raw = '<think>let me see</think>\n```json\n{"words": [{"w": "好", "valence": 0.5, "arousal": 0.4, "emphasis": 0.1}]}\n```'
    r = ll.parse_response(raw)
    assert r["words"] == [("好", 0.5, 0.4, 0.1)] and r["utterance"] is None


def test_parse_finds_the_object_inside_chatter():
    r = ll.parse_response('Sure! Here is the result: {"words": [["好", 0.1, 0.1, 0.0]]} Hope it helps.')
    assert r["words"][0][0] == "好"


def test_parse_clamps_out_of_range_numbers():
    r = ll.parse_response('{"words": [["好", 3, -2, 9]]}')
    assert r["words"] == [("好", 1.0, 0.0, 1.0)]


@pytest.mark.parametrize(
    "raw",
    ["", "not json", '{"words": []}', '{"words": "好"}', '{"words": [["好", "high", 0, 0]]}', '{"words": [["好", 0, 0]]}', '{"nothing": 1}', '{"words": [["好", NaN, 0, 0]]}'],
)
def test_parse_rejects_malformed_answers(raw):
    with pytest.raises(ll.LabelError):
        ll.parse_response(raw)


def test_align_gives_every_character_of_a_word_the_word_label():
    words = [("我", 0.0, 0.2, 0.0), ("好高興", 0.8, 0.8, 0.5), (",", 0.0, 0.0, 0.0), ("唔好嬲", -0.7, 0.8, 0.6)]
    lab = ll.align_words(words, UNITS_YUE)
    assert lab.shape == (10, 3)
    assert np.isnan(lab[0]).all() and np.isnan(lab[-1]).all()  # pads carry no label
    assert lab[2].tolist() == lab[3].tolist() == lab[4].tolist() == pytest.approx([0.8, 0.8, 0.5])
    assert lab[6].tolist() == pytest.approx([-0.7, 0.8, 0.6]) and lab[8].tolist() == pytest.approx([-0.7, 0.8, 0.6])


def test_align_code_mixed_words_map_to_english_word_units_and_leave_separators_empty():
    words = [("我哋", 0.0, 0.3, 0.0), ("book", 0.2, 0.4, 0.1), ("咗", 0.0, 0.3, 0.0), ("Zoom meeting", 0.0, 0.5, 0.6)]
    lab = ll.align_words(words, UNITS_MIX)
    assert lab[3].tolist() == pytest.approx([0.2, 0.4, 0.1])  # book
    assert np.isnan(lab[4]).all() and np.isnan(lab[7]).all()  # separators
    assert lab[6].tolist() == lab[8].tolist() == pytest.approx([0.0, 0.5, 0.6])  # Zoom, meeting share the span label


def test_align_rejects_words_that_do_not_spell_the_text():
    with pytest.raises(ll.LabelError):
        ll.align_words([("我", 0, 0, 0), ("好", 0, 0, 0)], UNITS_YUE)  # too short
    with pytest.raises(ll.LabelError):
        ll.align_words([("我好高興,唔好惱", 0, 0, 0)], UNITS_YUE)  # a different character


def test_align_rejects_a_word_boundary_inside_an_english_word():
    with pytest.raises(ll.LabelError):
        ll.align_words([("我哋bo", 0, 0, 0), ("ok咗Zoom meeting", 0, 0, 0)], UNITS_MIX)


def test_align_ignores_whitespace_the_model_added_or_dropped():
    words = [("我 好高興", 0.1, 0.2, 0.3), (",唔好嬲", 0.0, 0.0, 0.0)]
    lab = ll.align_words(words, UNITS_YUE)
    assert not np.isnan(lab[1:-1]).any()


class FakePost:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.answers.pop(0)


GOOD = json.dumps({"utterance": {"valence": 0.4, "arousal": 0.5}, "words": [["我", 0, 0.1, 0], ["好高興", 0.8, 0.7, 0.4], [",", 0, 0, 0], ["唔好嬲", -0.6, 0.8, 0.5]]})


def test_label_units_returns_per_unit_labels_and_the_utterance_summary():
    post = FakePost([GOOD])
    rec = ll.label_units(UNITS_YUE, post, max_tries=3)
    assert rec["labels"].shape == (10, 3) and rec["utterance"] == (0.4, 0.5)
    assert len(post.calls) == 1


def test_label_units_retries_after_a_malformed_or_misaligned_answer():
    post = FakePost(["garbage", '{"words": [["我", 0, 0, 0]]}', GOOD])
    rec = ll.label_units(UNITS_YUE, post, max_tries=3)
    assert rec is not None and len(post.calls) == 3
    base = len(post.calls[0])
    assert len(post.calls[1]) == base + 2 and len(post.calls[2]) == base + 4  # each retry carries the failed answer and the error back
    assert post.calls[1][-2]["role"] == "assistant" and post.calls[1][-2]["content"] == "garbage" and "error" in post.calls[1][-1]["content"].lower()


def test_label_units_gives_up_after_max_tries():
    post = FakePost(["garbage"] * 5)
    assert ll.label_units(UNITS_YUE, post, max_tries=2) is None and len(post.calls) == 2


def test_label_units_skips_text_without_words():
    post = FakePost([])
    assert ll.label_units(["", ""], post) is None and post.calls == []


def test_jsonl_roundtrip_resume_and_tolerance_of_a_truncated_last_line(tmp_path):
    p = tmp_path / "labels.jsonl"
    ll.append_record(str(p), {"id": "a", "labels": [[0.1, 0.2, 0.3], None]})
    ll.append_record(str(p), {"id": "b", "labels": []})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"id": "c", "lab')  # a crash in the middle of a write
    assert ll.load_done(str(p)) == {"a", "b"}
    recs = ll.read_records(str(p))
    assert recs["a"]["labels"][0] == [0.1, 0.2, 0.3] and set(recs) == {"a", "b"}


def test_encode_labels_stores_nan_as_null_and_back():
    lab = np.array([[np.nan] * 3, [0.5, 0.25, 0.0]])
    enc = ll.encode_labels(lab)
    assert enc == [None, [0.5, 0.25, 0.0]]
    back = ll.decode_labels(enc)
    assert np.isnan(back[0]).all() and back[1].tolist() == [0.5, 0.25, 0.0]
    assert not any(isinstance(v, float) and math.isnan(v) for row in enc if row for v in row)


def test_http_client_posts_a_chat_completion_and_returns_the_message_text():
    import http.server
    import threading

    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        post = ll.make_post(f"http://127.0.0.1:{srv.server_port}/v1", "qwen-test", api_key=None)
        assert post([{"role": "user", "content": "hi"}]) == "hello"
    finally:
        srv.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] is None
    assert seen["body"]["model"] == "qwen-test" and seen["body"]["temperature"] == 0 and seen["body"]["messages"][0]["content"] == "hi"
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}  # a labelling pass has no use for a reasoning trace


def test_http_client_sends_the_key_as_a_bearer_token_only_when_given():
    import http.server
    import threading

    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen["auth"] = self.headers.get("Authorization")
            self.rfile.read(int(self.headers["Content-Length"]))
            out = json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ll.make_post(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="sekret")([{"role": "user", "content": "q"}])
    finally:
        srv.shutdown()
    assert seen["auth"] == "Bearer sekret"


def test_the_few_shot_examples_are_valid_answers_for_their_own_sentences():
    import re

    for text, answer in ll._EXAMPLES:
        units = [""] + re.findall(r"[A-Za-z]+|\S", text) + [""]
        parsed = ll.parse_response(json.dumps(answer, ensure_ascii=False))
        lab = ll.align_words(parsed["words"], units)
        assert not np.isnan(lab[1:-1]).any()


def test_labels_from_record_only_accepts_the_text_and_unit_count_it_was_made_for():
    lab = np.array([[np.nan] * 3, [0.5, 0.5, 0.0], [np.nan] * 3])
    rec = {"id": "a", "norm": "好", "labels": ll.encode_labels(lab)}
    got = ll.labels_from_record(rec, "好", 3)
    assert got.shape == (3, 3) and got[1].tolist() == [0.5, 0.5, 0.0]
    assert ll.labels_from_record(rec, "唔好", 3) is None  # labelled for another text
    assert ll.labels_from_record(rec, "好", 4) is None  # the front end now gives another number of units
    assert ll.labels_from_record(None, "好", 3) is None
    assert ll.labels_from_record({"id": "a", "norm": "好"}, "好", 3) is None  # the labeller gave up on this row: no labels field


def echo_post(calls):
    """Answers any sentence with one word per character, valence 0.5."""

    def post(messages):
        calls.append(messages)
        text = messages[-1]["content"].split("Sentence: ", 1)[1]
        return json.dumps({"words": [[c, 0.5, 0.5, 0.0] for c in text if not c.isspace()]}, ensure_ascii=False)

    return post


def items(n, same=False):
    return [(f"r{i}", "好好" if same else f"好{'嘢' * (i + 1)}", ["", "好"] + (["好"] if same else ["嘢"] * (i + 1)) + [""]) for i in range(n)]


def test_run_labelling_writes_a_record_per_item_and_resumes(tmp_path):
    out = str(tmp_path / "l.jsonl")
    calls = []
    stats = ll.run_labelling(items(5), echo_post(calls), out, workers=1)
    assert stats["labelled"] == 5 and stats["failed"] == 0 and len(calls) == 5
    recs = ll.read_records(out)
    assert set(recs) == {f"r{i}" for i in range(5)} and recs["r0"]["norm"] == "好嘢" and recs["r0"]["labels"][1] == [0.5, 0.5, 0.0]
    calls2 = []
    stats2 = ll.run_labelling(items(7), echo_post(calls2), out, workers=1)
    assert stats2["skipped"] == 5 and stats2["labelled"] == 2 and len(calls2) == 2  # only the two new rows were asked


def test_run_labelling_asks_once_per_distinct_text(tmp_path):
    out = str(tmp_path / "l.jsonl")
    calls = []
    stats = ll.run_labelling(items(4, same=True), echo_post(calls), out, workers=1)
    assert len(calls) == 1 and stats["labelled"] == 4 and stats["memo_hits"] == 3
    assert set(ll.read_records(out)) == {f"r{i}" for i in range(4)}


def test_failed_rows_are_recorded_and_only_retried_on_request(tmp_path):
    out = str(tmp_path / "l.jsonl")
    bad = lambda messages: "garbage"  # noqa: E731
    stats = ll.run_labelling(items(2), bad, out, workers=1, max_tries=2)
    assert stats["failed"] == 2 and all(r.get("failed") for r in ll.read_records(out).values())
    calls = []
    assert ll.run_labelling(items(2), echo_post(calls), out, workers=1)["skipped"] == 2 and calls == []
    assert ll.run_labelling(items(2), echo_post(calls), out, workers=1, retry_failed=True)["labelled"] == 2
    assert not any(r.get("failed") for r in ll.read_records(out).values())  # the later record replaces the failure


def test_run_labelling_with_threads_keeps_every_line_intact(tmp_path):
    out = str(tmp_path / "l.jsonl")
    stats = ll.run_labelling(items(40), echo_post([]), out, workers=8)
    assert stats["labelled"] == 40
    with open(out, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 40 and all(json.loads(line)["id"].startswith("r") for line in lines)
