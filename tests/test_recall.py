"""B4: what he mentions again is found in the conversation itself."""

from datetime import UTC, datetime, timedelta

import pytest

from partnerai.core.recall import PAST, Recall
from partnerai.core.turns import Said

START = datetime(2026, 9, 1, 12, tzinfo=UTC)
SMALL_TALK = [f"第{n}天，今天也去上班，晚上回家吃飯" for n in range(300)]


def conversation(*talks):
    """Every pair is one day: his words and her answer, or only one of the two."""
    said = []
    for day, (his, hers) in enumerate(talks):
        at = START + timedelta(days=day)
        lines = (("user", his), ("assistant", hers))
        said += [Said(role, text, at) for role, text in lines if text]
    return said


def among_small_talk(*talks):
    dull = [(line, "嗯，早點休息") for line in SMALL_TALK]
    return conversation(*dull[:100], *talks, *dull[100:])


NOODLES = ("我們今天在淡水吃的拉麵，湯也太鹹了吧", "哈，你還不是喝到見底。")
PENGUINS = ("今天動物園的企鵝走路超像我老闆", "下次我對著他也會想到企鵝。")


def test_the_rarest_words_lead_to_the_moment():
    said = among_small_talk(NOODLES, PENGUINS)
    recall = Recall(lambda lines: said[lines:])
    (memory,) = recall.find("還記得淡水那間拉麵嗎", known=8, least=2)
    assert (memory.said, memory.answer) == NOODLES
    assert memory.at == START + timedelta(days=100)
    assert recall.find("記得那次上班嗎", known=8) == [], "a word of every day says nothing"
    assert recall.find("還記得要繳電費嗎", known=8) == []


def test_other_words_for_the_same_thing_help():
    said = among_small_talk(NOODLES, PENGUINS)
    recall = Recall(lambda lines: said[lines:])
    assert recall.find("之前去看的那些鳥好可愛", known=8) == []
    (memory,) = recall.find("之前去看的那些鳥好可愛", known=8, related=["麻雀", "企鵝"])
    assert memory.said == PENGUINS[0]


def test_what_she_said_counts_less_than_what_he_said():
    said = among_small_talk(("雪山好玩嗎", "還行"), ("妳去哪了", "雪山。有個獵人送我毛帽"))
    recall = Recall(lambda lines: said[lines:])
    assert [m.said for m in recall.find("上次雪山那個", known=8)] == ["雪山好玩嗎", "妳去哪了"]
    said = among_small_talk(("雪山好玩嗎，那個獵人呢", "還行"), ("妳去哪了", "雪山。沒有獵人"))
    assert Recall(lambda lines: said[lines:]).find("雪山的獵人", known=8)[0].said.endswith("呢")


def test_the_model_sees_the_last_lines_anyway():
    said = conversation(("我買了一把二手吉他", "別吵到鄰居"), ("嗯", "嗯？"))
    recall = Recall(lambda lines: said[lines:])
    assert recall.find("記得那把吉他嗎", known=4) == []
    assert len(recall.find("記得那把吉他嗎", known=2)) == 1


def test_new_lines_are_read_once():
    said, reads = conversation(NOODLES), []

    def read(lines):
        reads.append(lines)
        return said[lines:]

    recall = Recall(read)
    recall.find("拉麵", known=0)
    said += conversation(("", "我買了企鵝玩偶"), PENGUINS)
    found = recall.find("那隻企鵝", known=0)
    assert reads == [0, 2]
    assert [(m.said, m.answer) for m in found] == [("", "我買了企鵝玩偶"), PENGUINS]


def test_he_calls_his_family_by_other_names():
    said = among_small_talk(("我妹妹小雯考上台大了", "你妹比你爭氣"))
    (memory,) = Recall(lambda lines: said[lines:]).find("記得我妹吧", known=8)
    assert "小雯" in memory.said


@pytest.mark.parametrize(
    "sentence",
    ["還記得那間麵店嗎", "妳記得我把鑰匙放哪嗎", "上次那部鬼片你還怕嗎", "我們之前那個約定還算數嗎",
     "之前去看的那些鳥好可愛", "那次淋雨真慘", "我跟你說過了吧", "以前妳都會等我"],
)  # fmt: skip
def test_he_speaks_of_the_past(sentence):
    assert PAST.search(sentence)


@pytest.mark.parametrize(
    "sentence",
    ["記得帶傘", "睡覺之前要關燈喔", "今天好累", "十點以前回家", "明天記得叫我", "我要去洗澡了"],
)
def test_he_does_not_speak_of_the_past(sentence):
    assert not PAST.search(sentence)
