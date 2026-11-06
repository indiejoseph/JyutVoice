"""SSML front end (jyutvoice/text/ssml.py): which tags are read, what they become (runs of speech with a rate and a volume, and pauses between them), and what is refused.
Pure: no models, no pydips, no WeTextProcessing."""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from jyutvoice.text.ssml import Pause, Speech, SSMLError, is_ssml, parse_ssml

# the example the feature was asked with: pretty-printed, pauses of one second and half a second
PAUSES = """<speak>
  你好 <break time="1s"/> 這是停頓一秒鐘後的語音。
  <break time="500ms"/> 這是停頓半秒鐘後的語音。
</speak>"""


def one(markup):
    """The only speech run of a document that has exactly one."""
    (item,) = parse_ssml(markup)
    return item


# ---- pauses -----------------------------------------------------------------------------------------------------------------------------------------------


def test_breaks_become_pauses_between_the_speech_around_them():
    assert parse_ssml(PAUSES) == [Speech("你好"), Pause(1000), Speech("這是停頓一秒鐘後的語音。"), Pause(500), Speech("這是停頓半秒鐘後的語音。")]


@pytest.mark.parametrize("time, ms", [("1s", 1000), ("500ms", 500), ("1.5s", 1500), ("0.25s", 250), ("250.4ms", 250), ("10s", 10000)])
def test_break_time_in_seconds_or_milliseconds(time, ms):
    assert parse_ssml(f'好<break time="{time}"/>好') == [Speech("好"), Pause(ms), Speech("好")]


@pytest.mark.parametrize("strength, ms", [("x-weak", 100), ("weak", 200), ("medium", 400), ("strong", 700), ("x-strong", 1000)])
def test_break_strength_is_a_fixed_pause(strength, ms):
    assert parse_ssml(f'好<break strength="{strength}"/>好') == [Speech("好"), Pause(ms), Speech("好")]


def test_a_break_without_attributes_is_medium_and_time_wins_over_strength():
    assert parse_ssml("好<break/>好") == [Speech("好"), Pause(400), Speech("好")]
    assert parse_ssml('好<break time="2s" strength="weak"/>好') == [Speech("好"), Pause(2000), Speech("好")]


def test_no_pause_means_one_run_of_speech():
    assert parse_ssml('你好<break strength="none"/>世界') == [Speech("你好世界")]
    assert parse_ssml('你好<break time="0s"/>世界') == [Speech("你好世界")]


def test_breaks_in_a_row_add_up_and_the_ends_of_the_document_keep_theirs():
    assert parse_ssml('好<break time="1s"/><break time="500ms"/>好') == [Speech("好"), Pause(1500), Speech("好")]
    assert parse_ssml('<break time="1s"/>好<break time="2s"/>') == [Pause(1000), Speech("好"), Pause(2000)]


@pytest.mark.parametrize("time", ["soon", "500", "-1s", "1m", "", "1s500ms", "NaN s"])
def test_a_break_time_has_to_be_a_non_negative_number_with_s_or_ms(time):
    with pytest.raises(SSMLError, match="time"):
        parse_ssml(f'好<break time="{time}"/>好')


def test_an_unknown_strength_is_refused_with_the_valid_ones():
    with pytest.raises(SSMLError, match="strength.*x-weak"):
        parse_ssml('好<break strength="huge"/>好')


def test_a_break_takes_no_content():
    for content in ("停", "<s/>", "<break/>"):
        with pytest.raises(SSMLError, match="break"):
            parse_ssml(f'好<break time="1s">{content}</break>好')
    assert parse_ssml('好<break time="1s">  \n </break>好') == [Speech("好"), Pause(1000), Speech("好")]  # white space is not content


def test_one_break_and_all_breaks_together_are_capped():
    with pytest.raises(SSMLError, match="longer than 10 s"):
        parse_ssml('好<break time="11s"/>好')
    assert parse_ssml('好<break time="10s"/>好')[1] == Pause(10000)
    with pytest.raises(SSMLError, match="longer than 2 s"):
        parse_ssml('好<break time="3s"/>好', max_break_ms=2000)
    with pytest.raises(SSMLError, match="total"):
        parse_ssml('好<break time="2s"/>好<break time="2s"/>好', max_break_ms=2000, max_total_ms=3000)
    assert parse_ssml('好<break time="2s"/>好<break time="1s"/>好', max_break_ms=2000, max_total_ms=3000)[1::2] == [Pause(2000), Pause(1000)]


# ---- the document ------------------------------------------------------------------------------------------------------------------------------------------


def test_the_speak_root_is_optional_and_its_attributes_are_ignored():
    assert parse_ssml("<speak>你好</speak>") == [Speech("你好")] == parse_ssml("你好")
    root = '<speak version="1.0" xml:lang="yue-HK" xmlns="http://www.w3.org/2001/10/synthesis">你好<break time="1s"/>世界</speak>'
    assert parse_ssml(root) == [Speech("你好"), Pause(1000), Speech("世界")]
    assert parse_ssml('<?xml version="1.0" encoding="UTF-8"?>\n<speak>你好</speak>') == [Speech("你好")]


def test_white_space_is_collapsed_and_trimmed_and_entities_are_read():
    assert one("<speak>\n   Hello \n\n   world,\t你好  \n</speak>") == Speech("Hello world, 你好")
    assert one("<speak>A &amp; B &lt; C</speak>") == Speech("A & B < C")


def test_an_empty_document_has_nothing_to_read():
    assert parse_ssml("<speak/>") == parse_ssml("<speak>  \n </speak>") == []


def test_paragraphs_and_sentences_are_line_breaks_between_their_texts():
    assert parse_ssml("<speak><p>你好。</p><p>再見。</p></speak>") == [Speech("你好。\n再見。")]
    assert parse_ssml("<speak><p><s>一</s> <s>二</s></p>\n<s>三</s></speak>") == [Speech("一\n二\n三")]


def test_malformed_xml_is_refused():
    for bad in ("<speak>好", "<speak>好</p>", "<speak><break time=1s/></speak>", "好 < 壞 <speak>"):
        with pytest.raises(SSMLError, match="malformed"):
            parse_ssml(bad)


def test_elements_nested_too_deeply_are_refused_instead_of_overflowing_the_stack():
    nested = lambda n: "<prosody>" * n + "好" + "</prosody>" * n  # noqa: E731
    assert one(nested(20)) == Speech("好")
    with pytest.raises(SSMLError, match="nested more than 20"):
        parse_ssml(nested(21))
    with pytest.raises(SSMLError, match="nested"):
        parse_ssml(nested(400))


def test_a_doctype_or_entity_declaration_is_refused():
    with pytest.raises(SSMLError, match="DOCTYPE"):
        parse_ssml('<!DOCTYPE x [<!ENTITY a "b">]><speak>&a;</speak>')


def test_speak_has_to_be_the_outermost_element():
    for bad in ("<speak>好</speak>再見", "<speak>好</speak><speak>再見</speak>", "<speak><speak>好</speak></speak>", "好<speak>再見</speak>"):
        with pytest.raises(SSMLError, match="speak"):
            parse_ssml(bad)


@pytest.mark.parametrize("tag", ["emphasis", "voice", "lang", "audio", "mark", "w", "token", "foo"])
def test_a_tag_that_is_not_supported_is_named_and_the_supported_ones_listed(tag):
    with pytest.raises(SSMLError, match=f"<{tag}>.*break.*phoneme.*prosody.*say-as.*sub"):
        parse_ssml(f"好<{tag}>你</{tag}>")


def test_an_unknown_attribute_is_refused_but_xml_lang_is_ignored():
    with pytest.raises(SSMLError, match="foo.*break"):
        parse_ssml('好<break time="1s" foo="x"/>好')
    assert one('<speak><p xml:lang="en-US">hello</p></speak>') == Speech("hello")


# ---- pronunciation, substitution, say-as ------------------------------------------------------------------------------------------------------------------


def test_phoneme_replaces_the_text_with_the_syllables_it_gives():
    markup = '<speak>你好，<phoneme alphabet="jyutping" ph="zyu3 ji3">注意</phoneme>安全。</speak>'
    assert one(markup) == Speech("你好， zyu3 ji3 安全。")
    assert one('<speak><phoneme alphabet="jyutping" ph="nei5"/></speak>') == Speech("nei5")
    assert one('<speak>好<phoneme alphabet="jyutping" ph=" nei5   hou2 "></phoneme></speak>') == Speech("好 nei5 hou2")
    assert one('<speak>好 <phoneme alphabet="jyutping" ph="nei5"/> 好</speak>') == Speech("好 nei5 好")  # the spaces of the text and the ones around the syllables are one


@pytest.mark.parametrize("alphabet", ["pinyin", "cmu", "ipa", "x-sampa"])
def test_only_the_jyutping_alphabet_is_read(alphabet):
    with pytest.raises(SSMLError, match=f"{alphabet}.*jyutping"):
        parse_ssml(f'<phoneme alphabet="{alphabet}" ph="nei5">你</phoneme>')


def test_phoneme_needs_an_alphabet_and_syllables_and_every_syllable_has_to_be_one():
    for bad in ('<phoneme ph="nei5">你</phoneme>', '<phoneme alphabet="jyutping">你</phoneme>', '<phoneme alphabet="jyutping" ph="  ">你</phoneme>'):
        with pytest.raises(SSMLError, match="phoneme"):
            parse_ssml(bad)
    for ph, token in [("nei5 hello", "hello"), ("nei 5", "nei"), ("nei5 hou7", "hou7"), ("g w ong2", "g")]:
        with pytest.raises(SSMLError, match=f"{token}.*syllable"):
            parse_ssml(f'<phoneme alphabet="jyutping" ph="{ph}">你</phoneme>')


def test_sub_reads_its_alias_instead_of_its_text():
    assert one('<speak>我住喺<sub alias="香港">HK</sub>。</speak>') == Speech("我住喺香港。")
    assert one('<sub alias="Hong Kong">HK</sub>') == Speech("Hong Kong")
    with pytest.raises(SSMLError, match="alias"):
        parse_ssml("<sub>HK</sub>")


def test_say_as_digits_and_telephone_read_every_digit():
    assert one('<say-as interpret-as="digits">1234</say-as>') == Speech("jat1 ji6 saam1 sei3")
    assert one('<say-as interpret-as="digits">5\n06 789</say-as>') == Speech("ng5 ling4 luk6 cat1 baat3 gau2")
    assert one('電話<say-as interpret-as="telephone">+852 2345-6789</say-as>') == Speech("電話 gaa1 baat3 ng5 ji6 ji6 saam1 sei3 ng5 luk6 cat1 baat3 gau2")
    assert one('<say-as interpret-as="telephone">(852) 0</say-as>') == Speech("baat3 ng5 ji6 ling4")


def test_every_digit_is_a_syllable_the_front_end_reads_as_typed_jyutping():
    from jyutvoice.text.jyutping_input import is_syllable

    spelled = one('<say-as interpret-as="telephone">+0123456789</say-as>').text.split()
    assert len(spelled) == 11 and all(is_syllable(s) for s in spelled)
    assert [s for s in spelled if s != "gaa1"] == ["ling4", "jat1", "ji6", "saam1", "sei3", "ng5", "luk6", "cat1", "baat3", "gau2"]  # 0 to 9 in order


def test_say_as_digits_refuses_anything_else_and_cardinal_is_the_normal_reading():
    with pytest.raises(SSMLError, match="digits.*a"):
        parse_ssml('<say-as interpret-as="digits">12a</say-as>')
    for text in ("+852", "12-34", "(1)"):
        with pytest.raises(SSMLError, match="digits"):
            parse_ssml(f'<say-as interpret-as="digits">{text}</say-as>')
    with pytest.raises(SSMLError, match="telephone.*x"):
        parse_ssml('<say-as interpret-as="telephone">12x</say-as>')
    assert one('<say-as interpret-as="cardinal">12</say-as>') == Speech("12") == one('<say-as interpret-as="number">12</say-as>')


@pytest.mark.parametrize("kind", ["date", "ordinal", "characters", "currency", "spell-out"])
def test_other_say_as_readings_are_refused_with_the_supported_ones(kind):
    with pytest.raises(SSMLError, match=f"{kind}.*digits.*telephone.*cardinal"):
        parse_ssml(f'<say-as interpret-as="{kind}">12</say-as>')
    with pytest.raises(SSMLError, match="interpret-as"):
        parse_ssml("<say-as>12</say-as>")


# ---- rate and volume --------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rate, factor",
    [("x-slow", 0.5), ("slow", 0.75), ("medium", 1.0), ("default", 1.0), ("fast", 1.25), ("x-fast", 1.5), ("80%", 0.8), ("+20%", 1.2), ("-25%", 0.75), ("150%", 1.5), ("0.8", 0.8), ("2", 2.0), ("4", 4.0), ("0.25", 0.25), ("400%", 4.0), ("-75%", 0.25)],
)
def test_prosody_rate_is_a_speed_factor(rate, factor):
    item = one(f'<prosody rate="{rate}">慢啲</prosody>')
    assert item.text == "慢啲" and item.rate == pytest.approx(factor) and item.volume_db == 0.0


@pytest.mark.parametrize("rate", ["very fast", "", "0%", "-100%", "500%", "0.1", "5", "fast%", "+-3%", "+2", "-2", "4.01", "0.24"])
def test_a_rate_outside_a_quarter_to_four_times_or_not_a_rate_is_refused(rate):
    with pytest.raises(SSMLError, match="rate"):
        parse_ssml(f'<prosody rate="{rate}">好</prosody>')


@pytest.mark.parametrize("volume, db", [("x-soft", -12), ("soft", -6), ("medium", 0), ("default", 0), ("loud", 6), ("x-loud", 12), ("+6dB", 6), ("-3dB", -3), ("1.5dB", 1.5), ("-24dB", -24), ("+24db", 24)])
def test_prosody_volume_is_a_gain_in_db(volume, db):
    item = one(f'<prosody volume="{volume}">大聲</prosody>')
    assert item.volume_db == pytest.approx(db) and item.rate == 1.0


@pytest.mark.parametrize("volume", ["silent", "50%", "+30dB", "-25dB", "loud!", "", "6"])
def test_a_volume_that_is_not_a_keyword_or_db_within_24_is_refused(volume):
    with pytest.raises(SSMLError, match="volume"):
        parse_ssml(f'<prosody volume="{volume}">好</prosody>')


@pytest.mark.parametrize("attribute", ["pitch", "range", "contour"])
def test_pitch_is_not_something_the_model_takes(attribute):
    with pytest.raises(SSMLError, match=f"{attribute}.*not supported"):
        parse_ssml(f'<prosody {attribute}="+2st">好</prosody>')
    with pytest.raises(SSMLError, match="foo"):
        parse_ssml('<prosody foo="1">好</prosody>')


def test_a_run_of_speech_ends_where_its_rate_or_volume_change():
    markup = '<speak>前面 <prosody rate="slow">慢慢講</prosody> 後面</speak>'
    assert parse_ssml(markup) == [Speech("前面"), Speech("慢慢講", rate=0.75), Speech("後面")]
    loud = '<speak>好<prosody volume="+6dB">大聲</prosody></speak>'
    assert parse_ssml(loud) == [Speech("好"), Speech("大聲", volume_db=6.0)]


def test_prosody_nests_rates_multiply_and_volumes_add():
    markup = '<prosody rate="slow" volume="-6dB">甲<prosody rate="fast" volume="+3dB">乙</prosody>丙</prosody>'
    assert parse_ssml(markup) == [Speech("甲", 0.75, -6.0), Speech("乙", 0.75 * 1.25, -3.0), Speech("丙", 0.75, -6.0)]
    with pytest.raises(SSMLError, match="rate"):
        parse_ssml('<prosody rate="x-slow"><prosody rate="x-slow"><prosody rate="x-slow">好</prosody></prosody></prosody>')  # 0.125 x
    with pytest.raises(SSMLError, match="volume"):
        parse_ssml('<prosody volume="+20dB"><prosody volume="+20dB">好</prosody></prosody>')


def test_a_prosody_without_attributes_changes_nothing_and_the_text_stays_one_run():
    assert parse_ssml("好<prosody>啲</prosody>") == [Speech("好啲")]
    assert parse_ssml('好<prosody rate="slow"/>啲') == [Speech("好啲")]


def test_a_pause_inside_prosody_keeps_the_prosody_of_the_speech_after_it():
    markup = '<prosody rate="slow">一<break time="1s"/>二</prosody>'
    assert parse_ssml(markup) == [Speech("一", rate=0.75), Pause(1000), Speech("二", rate=0.75)]


# ---- telling SSML from text -------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["<speak>你好</speak>", '  <speak version="1.0">好', '好<phoneme alphabet="jyutping" ph="nei5">你</phoneme>', '好<break time="1s"/>好', "好<break/>", '<prosody rate="slow">好</prosody>', '<sub alias="x">y</sub>', '<say-as interpret-as="digits">1</say-as>'],
)
def test_text_with_ssml_elements_is_ssml(text):
    assert is_ssml(text)


@pytest.mark.parametrize("text", ["你好", "1 < 2 and 3 > 2", "<b>bold</b>", "<speaker>", "<p>a</p>", "<s>a</s>", "a<breaking news>", "<subtitle>", "x <= y"])
def test_ordinary_text_and_other_markup_is_not(text):
    assert not is_ssml(text)
