"""Times and dates in everyday Chinese. The program does the arithmetic, never the model."""

import re
from datetime import date, datetime, time, timedelta

DIGITS = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
WEEK = "一二三四五六日"
_N = r"\d{1,3}(?:\.5)?|[一二兩三四五六七八九十]{1,3}|半"
LENGTH = re.compile(rf"(?P<n>{_N})\s*個?(?P<half>半)?(?P<unit>小時|鐘頭|分鐘|分)(?P<more>半)?")
SECONDS = re.compile(r"(\d+|[一二兩三四五六七八九十]{1,3})\s*秒")
_PART = r"早上|上午|中午|下午|傍晚|晚上|半夜|凌晨"
CLOCK = re.compile(
    rf"(?P<part>{_PART})?\s*(?P<h>\d{{1,2}}|[一二兩三四五六七八九十]{{1,3}})"
    r"(?:[:：](?P<m>\d{2})|點(?:(?P<half>半)|(?P<q>\d{1,2}|[一二三四五六七八九十]{1,3})分?)?)"
)
DAY = re.compile(
    r"(?P<near>大後天|後天|明[天早晚]|今[天早晚])"
    r"|(?P<every>每個?|上上?個?)?(?P<next>下下|下|這|本)?個?(?:週|周|星期|禮拜)(?P<week>[一二三四五六日天])"
    r"|(?P<month>\d{1,2})(?:月|/)(?P<day>\d{1,2})[日號]?"
    r"|(?P<which>[上下這每]個?月)?(?P<only>\d{1,2})\s?[號日]"
)
LATER_DAY = re.compile(r"明天|明早|明晚|後天|下週|下星期|下禮拜|禮拜|星期|\d+月|\d+/\d+")
SOME = re.compile(
    r"(?:[買有快慢多少大小好差這那喝吃帶拿加留]|(?<![今明昨每當])[早晚])一點|一點[點也都兒]"
)
"""「買一點牛奶」 and 「晚一點」 are no times."""


def number(word: str) -> float:
    """「二十五」「十」「3.5」"""
    if word[0].isdigit():
        return float(word)
    tens, _, ones = word.rpartition("十")
    return (DIGITS.get(tens, 1) * 10 if "十" in word else 0) + (DIGITS.get(ones, 0) if ones else 0)


def length(text: str) -> timedelta | None:
    """「一個半小時」「二十分鐘」「30 秒」"""
    minutes = 0.0
    for part in LENGTH.finditer(text):
        value = 0.5 if part["n"] == "半" else number(part["n"])
        extra = 30 if part["half"] or part["more"] else 0
        minutes += value * 60 + extra if part["unit"] in ("小時", "鐘頭") else value
    seconds = sum(number(n) for n in SECONDS.findall(text))
    total = timedelta(minutes=minutes, seconds=seconds)
    return total or None


def _plain(text: str) -> str:
    return SOME.sub(lambda some: "＿" * len(some[0]), text)


def without(text: str) -> str:
    """The sentence without its times: 「二十分鐘後關火」 becomes 「關火」."""
    text = SOME.sub(lambda some: some[0].replace("一點", "\0"), text)
    for pattern in (LENGTH, SECONDS):
        text = re.sub(rf"(?:再過?|過)?(?:{pattern.pattern})(?:[之以]?後|以內|內)?", "", text)
    for pattern in (DAY, CLOCK):
        text = pattern.sub("", text)
    text = re.sub(rf"(?:{_PART})(?:的時候)?|^(?:的時候|[之以]?[前後]|整|的)", "", text)
    return text.replace("\0", "一點").strip(" 　，,。.、")


def soon(text: str, now: datetime) -> datetime | None:
    """「二十分鐘後」「三點半」「晚上九點」 to a moment within a day. Later days are to-dos."""
    if LATER_DAY.search(text):
        return None
    clock = CLOCK.search(_plain(text))  # before a length: 「五點十五分」 holds no 十五分
    if clock is None:
        wait = length(text)
        return now + wait if wait else None
    at = _clock(clock, now)
    if at is None or at > now:
        return at
    half_day = timedelta(hours=12)
    hour = int(number(clock["h"]))
    if not clock["part"] and hour <= 12 and at + half_day > now:
        return at + half_day
    return at + timedelta(days=1)


def _clock(match: re.Match[str], day: datetime) -> datetime | None:
    hour = int(number(match["h"]))
    minute = int(match["m"] or 0) or (30 if match["half"] else 0)
    if match["q"]:
        minute = int(number(match["q"]))
    if hour > 24 or minute > 59:
        return None
    part = match["part"]
    if (part in ("下午", "傍晚", "晚上") and hour < 12) or (part == "中午" and hour < 11):
        hour += 12
    return day.replace(hour=hour % 24, minute=minute, second=0, microsecond=0)


def day_in(text: str, today: date) -> date | None:
    """The one date a sentence names. Past, repeated or conflicting dates give None."""
    found = list(DAY.finditer(text))
    exact = {_day(match, today) for match in found if match["day"] or match["only"]}
    if len(exact) == 1 and (day := next(iter(exact))):  # 「12/25（週五）」 names one day
        named = WEEK[day.weekday()]
        found = [m for m in found if not (m["week"] and m["week"].replace("天", "日") == named)]
    days = {_day(match, today) for match in found}
    return days.pop() if len(days) == 1 else None


def _day(match: re.Match[str], today: date) -> date | None:
    if match["near"]:
        return today + timedelta(days={"大": 3, "後": 2, "明": 1, "今": 0}[match["near"][0]])
    if match["every"] or (match["which"] and match["which"][0] in "上每"):
        return None
    if match["week"]:
        ahead = WEEK.index(match["week"].replace("天", "日")) - today.weekday()
        if match["next"] in ("下", "下下"):
            ahead += 7 * len(match["next"])
        elif not match["next"] and ahead < 0:
            ahead += 7
        return today + timedelta(days=ahead) if ahead >= 0 else None
    start = 1 if match["which"] and match["which"][0] == "下" else 0
    for step in range(start, 13):  # a day that has passed means next month or next year
        year, month = divmod(today.year * 12 + today.month - 1 + step, 12)
        if match["month"] and month + 1 != int(match["month"]):
            continue
        try:
            day = date(year, month + 1, int(match["day"] or match["only"]))
        except ValueError:
            continue
        if day >= today:
            return day
    return None


def moment(text: str, now: datetime) -> datetime | None:
    """A day and, when given, a time: 「下週三下午兩點」. Without a time the day ends at 23:59."""
    day = day_in(text, now.date())
    if day is None:
        return soon(text, now)
    clock = CLOCK.search(DAY.sub(" ", _plain(text)))
    start = datetime.combine(day, time(0), now.tzinfo)
    if clock:
        part = clock["part"] or ("晚上" if re.search(r"[今明]晚", text) else None)
        at = _clock(clock, start)
        if at and part == "晚上" and at.hour < 12:
            at += timedelta(hours=12)
        return at
    return start.replace(hour=23, minute=59)


def day_name(at: datetime) -> str:
    """12/25（五）"""
    return f"{at:%m/%d}（{WEEK[at.weekday()]}）"


def when(at: datetime, now: datetime) -> str:
    """「10:20」 today, otherwise 「12/25（五）10:20」. 23:59 stands for a whole day."""
    clock = "" if (at.hour, at.minute) == (23, 59) else f"{at:%H:%M}"
    if at.date() == now.date():
        return clock or "今天"
    return f"{day_name(at)}{clock}"


def span(text: str, now: datetime) -> tuple[datetime, datetime]:
    """The range a calendar question means. Without a day it is from now until a week ahead."""
    day = day_in(text, now.date())
    midnight = datetime.combine(day or now.date(), time(0), now.tzinfo)
    if day is not None:
        return max(midnight, now) if day == now.date() else midnight, midnight + timedelta(days=1)
    if week := re.search(r"(?P<next>下下|下|這|本)個?(?:週|周|星期|禮拜)", text):
        monday = midnight - timedelta(days=now.weekday())
        monday += timedelta(days=7 * (len(week["next"]) if week["next"][0] == "下" else 0))
        return max(monday, now), monday + timedelta(days=7)
    return now, now + timedelta(days=7)
