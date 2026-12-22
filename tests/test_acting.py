"""B3: her Chinese becomes Japanese that he can trust, and is acted the way she means it."""

import json
from pathlib import Path

import pytest

from partnerai.adapters.acting import Acting, Script
from partnerai.core.japanese import Rules, clean, problems, unusable
from partnerai.core.models import Models, Priority
from partnerai.core.speech import Scene, Style
from tests.support import FakeEngine

SCRIPT = Script.read(Path(__file__).parent.parent / "character")
RULES = Rules(must=SCRIPT.must, never=SCRIPT.never, instead=SCRIPT.instead)

# ── The checks ──


@pytest.mark.parametrize(
    ("chinese", "japanese"),
    [
        ("明天下午三點半開會，別忘了。", "明日の午後三時半に会議だ。忘れるな。"),
        ("我等了你二十三分鐘耶。", "二十三分も待ったぞ。"),
        ("這兩件先收好。", "この二つは先に片付けておけ。"),
        ("要不要一起去吃宵夜？", "一緒に夜食でも食べに行くか？"),
        ("不過你今天表現不錯嘛。", "だが今日はよくやったな。"),
        ("一起走吧。", "一緒に行こう。"),
        ("Chrome 又當掉了喔。", "クロームがまた固まったぞ。"),
    ],
)
def test_a_good_translation_passes(chinese, japanese):
    assert problems(chinese, clean(japanese, chinese, RULES), RULES) == []


@pytest.mark.parametrize(
    ("chinese", "japanese", "flaw"),
    [
        ("我等了你二十三分鐘耶。", "ずいぶん待ったぞ。", "23"),
        ("我沒有生氣。", "怒っているぞ。", "否定"),
        ("你吃飯了嗎？", "ご飯を食べた。", "疑問"),
        ("今天先把這些檔案都整理好再休息。", "早く休め。", "短すぎる"),
        ("好啦好啦。", "はいはい、" * 8 + "わかった。", "長すぎる"),
        ("把影片傳給我。", "映画を送ってくれ。", "動画"),
        ("Chrome 又當掉了喔。", "Chromeがまた固まったぞ。", "カタカナ"),
        ("你累了吧。", "あなたは疲れただろう。", "お前"),
        ("你在這裡等。", "你はここで待て。", "中国語の字（你）"),
        ("早點睡。", "Go to bed.", "日本語"),
    ],
)
def test_what_he_would_notice_is_found(chinese, japanese, flaw):
    assert flaw in "".join(problems(chinese, japanese, RULES))


def test_small_things_are_repaired_without_asking():
    said = clean("*笑う* 「俺が『灰狸』を倒す。」（強気）", "我會打倒『灰狐』。", RULES)
    assert said == "私が『灰狐』を倒す。"


def test_chinese_read_with_a_japanese_voice_is_no_voice():
    assert unusable("你怎麼了？") and unusable("好。") and unusable("")
    assert unusable("明日動画送信、写真整理完了だ。")
    assert not any(map(unusable, ("ああ。", "当然だ。", "大丈夫だ。", "五十七秒だ。", "着ろ。")))


def test_every_line_for_a_click_and_every_example_is_right():
    pairs = [(q.shown, q.said) for quips in SCRIPT.quips().values() for q in quips]
    pairs += [pair for example in SCRIPT.examples for pair in example]
    assert len(pairs) > 25
    for chinese, japanese in pairs:
        assert clean(japanese, chinese, RULES) == japanese
        assert problems(chinese, japanese, RULES) == [], chinese
    touched = {"wave", "tilt", "bounce", "stretch", "dance", "jump"}  # controller.ts
    assert SCRIPT.quips().keys() == touched
    assert all(len(quips) > 1 for quips in SCRIPT.quips().values())


# ── The questions to the model ──


class Writer(FakeEngine):
    """Gives prepared answers and keeps what it was asked."""

    abilities = frozenset({"chat"})

    def __init__(self, *answers):
        super().__init__()
        self.answers, self.asked = list(answers), []

    async def write(self, messages, *, schema, **options):
        self.asked.append((messages, schema["properties"]))
        answer = self.answers.pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def acting(clock, *answers):
    writer = Writer(*answers)
    return writer, Acting(Models([writer], budget=1000, now=clock), SCRIPT)


async def test_each_sentence_is_a_field_and_knows_what_came_before(clock):
    writer, it = acting(clock, {"1": "動画を見ろ。", "2": "三分だ。"})
    before = [("過來。", "来い。")]
    assert await it.translate(["看影片。", "三分鐘。"], before, Priority.USER) == [
        "動画を見ろ。",
        "三分だ。",
    ]
    ((messages, fields),) = writer.asked
    assert list(fields) == ["1", "2"]
    assert messages[-3]["content"].endswith("1. 過來。")
    assert json.loads(messages[-2]["content"]) == {"1": "来い。"}
    assert "2. 三分鐘。" in messages[-1]["content"] and "影片＝動画" in messages[-1]["content"]


async def test_only_the_wrong_sentences_go_back_once(clock):
    writer, it = acting(clock, {"1": "映画を見ろ。", "2": "三分だ。"}, {"1": "動画を見ろ。"})
    assert await it.translate(["看影片。", "三分鐘。"], [], Priority.USER) == [
        "動画を見ろ。",
        "三分だ。",
    ]
    messages, fields = writer.asked[1]
    assert list(fields) == ["1"] and "動画" in messages[-1]["content"]


async def test_an_imperfect_sentence_is_spoken_but_chinese_never_is(clock):
    broken = {"1": "映画を見ろ。", "2": "快來。"}
    writer, it = acting(clock, broken, broken, {"2": "快來。"})
    said = await it.translate(["看影片。", "快來。"], [], Priority.USER)
    assert said == ["映画を見ろ。", ""] and len(writer.asked) == 3


async def test_the_acting_follows_the_conversation(clock):
    plan = {
        "feeling": "嬉しくて動揺している",
        "voice": "小さめ",
        "tones": ["shy", "shy"],
        "sound": "sigh",
    }
    writer, it = acting(clock, plan)
    talked = [("user", f"第{n}句") for n in range(8)]
    style = await it.act(Scene(talked, "calm"), "*別過頭* 才沒有。", Priority.USER)
    assert (style.tones, style.sound) == ("shy", "sigh")
    assert "嬉しくて動揺している" in style.acting and "小さめ" in style.acting
    prompt = writer.asked[0][0][-1]["content"]
    assert "第7句" in prompt and "第2句" not in prompt and prompt.endswith("*別過頭* 才沒有。")


async def test_an_answer_that_was_cut_off_uses_the_emotion_of_the_reply(clock):
    _, it = acting(clock, '{"feeling": "嬉しくて')
    assert await it.act(Scene([], "angry"), "走開。", Priority.USER) == Style(
        *SCRIPT.emotions["angry"]
    )
