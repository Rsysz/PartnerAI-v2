"""Times in everyday Chinese. The cases come from v1's test_hands.py and chat.day_in."""

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from partnerai.core import words

TAIPEI = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 18, 15, 20, tzinfo=TAIPEI)  # Friday


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("二十分鐘後叫我", "15:40"),
        ("半小時後提醒我", "15:50"),
        ("一個半小時後", "16:50"),
        ("三點半叫我", "15:30"),
        ("四點叫我", "16:00"),
        ("晚上九點", "21:00"),
        ("五點十五分叫我", "17:15"),
        ("30 秒後", "15:20"),
        ("12:30 叫我", "00:30"),
        ("早上七點叫我", "07:00"),
    ],
)
def test_soon(said, want):
    got = words.soon(said, NOW)
    assert got and f"{got:%H:%M}" == want and NOW < got <= NOW + timedelta(days=1)


@pytest.mark.parametrize("said", ["明天八點叫我", "等一下叫我", "叫我阿傑", "下週三提醒我"])
def test_not_a_timer(said):
    assert words.soon(said, NOW) is None


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("明天交報告", date(2026, 12, 19)),
        ("大後天看牙醫", date(2026, 12, 21)),
        ("週五開會", date(2026, 12, 18)),
        ("下週三出差", date(2026, 12, 23)),
        ("12/25 聚餐", date(2026, 12, 25)),
        ("1月3日回來", date(2027, 1, 3)),
        ("5號繳費", date(2027, 1, 5)),
        ("12/25（週五）聚餐", date(2026, 12, 25)),
        ("每週五開會", None),
        ("上週三去過了", None),
        ("昨天很累", None),
    ],
)
def test_day_in(said, want):
    assert words.day_in(said, NOW.date()) == want


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("下週三下午兩點開會", "12-23 14:00"),
        ("明晚八點看電影", "12-19 20:00"),
        ("明天交報告", "12-19 23:59"),
        ("晚上九點吃藥", "12-18 21:00"),
    ],
)
def test_moment(said, want):
    assert f"{words.moment(said, NOW):%m-%d %H:%M}" == want


def test_span_of_a_calendar_question():
    day = timedelta(days=1)
    midnight = NOW.replace(hour=0, minute=0)
    assert words.span("明天有什麼行程", NOW) == (midnight + day, midnight + 2 * day)
    assert words.span("今天還有會議嗎", NOW) == (NOW, midnight + day)
    assert words.span("下一場會議幾點", NOW) == (NOW, NOW + 7 * day)
    assert words.span("下週有什麼事", NOW) == (midnight + 3 * day, midnight + 10 * day)


def test_the_answer_keeps_the_time_zone():
    start, _ = words.span("明天", NOW)
    assert start.astimezone(UTC).hour == 16
