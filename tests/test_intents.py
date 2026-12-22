"""B1: sentences that a rule may act on, and similar ones that it must leave alone."""

from datetime import datetime, timedelta, timezone

import pytest

from partnerai.core import intents, words
from partnerai.core.intents import Close, DropReminders, Move, Note, Remind, Steer

TAIPEI = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=TAIPEI)  # Tuesday


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=TAIPEI)


@pytest.mark.parametrize(
    ("text", "due", "what"),
    [
        ("二十分鐘後叫我關火", at(22, 10, 20), "關火"),
        ("三點半提醒我開會", at(22, 15, 30), "開會"),
        ("提醒我晚上九點吃藥", at(22, 21), "吃藥"),
        ("希亞，等一下三點叫我起床", at(22, 15), "起床"),
        ("你可以三點叫我嗎？", at(22, 15), "時間到了"),
        ("二十分鐘後關火，記得提醒我", at(22, 10, 20), "關火"),
        ("我半小時後要出門，提醒我一下", at(22, 10, 30), "出門"),
        ("幫我設十分鐘的計時器", at(22, 10, 10), "時間到了"),
        ("倒數三分鐘", at(22, 10, 3), "時間到了"),
        ("十五分鐘後提醒我買一點牛奶", at(22, 10, 15), "買一點牛奶"),
        ("今天下午五點提醒我去接小孩", at(22, 17), "接小孩"),
        ("五分鐘後提醒我會議開始", at(22, 10, 5), "會議開始"),
    ],
)
def test_reminders(text, due, what):
    assert intents.read(text, NOW) == Remind(due, what)


@pytest.mark.parametrize(
    "text",
    [
        "老闆叫我三點去開會",
        "你昨天三點叫我起床",
        "以後叫我阿傑就好",
        "鬧鐘響了我還是爬不起來",
        "七點的鬧鐘響了",
        "提醒我買牛奶",  # no time, so she asks when
        "好累喔，三點了還在上班",
        "晚一點再聊",
        "你記得上週三的事嗎",
        "你還記得 12/25 是什麼日子嗎？",
    ],
)
def test_left_to_the_conversation(text):
    assert intents.read(text, NOW) is None


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("提醒我明天早上十點開會", Note("todo", "開會", at(23, 10))),
        ("幫我記一下，下週三要交報告", Note("todo", "交報告", at(30, 23, 59))),
        ("記得週五繳電話費", Note("todo", "繳電話費", at(25, 23, 59))),
        ("12/25 要買蛋糕，幫我記下來", Note("todo", "買蛋糕", at(25, 23, 59))),
        ("待辦：買牛奶", Note("todo", "買牛奶")),
        ("把洗車加到待辦", Note("todo", "洗車")),
        ("記得週四準備會議資料", Note("todo", "準備會議資料", at(24, 23, 59))),
        ("記住，我不吃香菜", Note("fact", "我不吃香菜")),
    ],
)
def test_notes(text, note):
    assert intents.read(text, NOW) == note


def test_changes_and_control():
    assert intents.read("取消鬧鐘", NOW) == DropReminders()
    assert intents.read("提醒都不用了", NOW) == DropReminders()
    assert intents.read("牛奶買好了", NOW) == Close("牛奶買好了")
    assert intents.read("交報告改到週五", NOW) == Move("交報告", at(25, 23, 59))
    assert intents.read("先暫停一下", NOW) == Steer("pause")
    assert intents.read("好，繼續吧", NOW) == Steer("resume")
    assert intents.read("不玩了", NOW) == Steer("cancel")
    for text in ("不用看著它了", "別再盯了", "不用繼續顧著下載了"):
        assert intents.read(text, NOW) == Steer("cancel", "program.watch")
    assert intents.read("不要看著我啦", NOW) is None


def test_which_entry_is_meant():
    todos = {"a": "買牛奶", "b": "交報告", "c": "交房租"}
    assert intents.match(todos, "牛奶買好了") == "a"
    assert intents.match(todos, "報告弄好了") == "b"
    assert intents.match(todos, "交了") is None and intents.match({}, "交報告") is None


def test_words_that_are_no_times():
    assert words.soon("買一點牛奶", NOW) is None and words.soon("晚一點", NOW) is None
    assert words.soon("今晚一點叫我", NOW) is not None
    assert words.without("二十分鐘後關火") == "關火"
    assert words.without("明天早上十點開會") == "開會"
