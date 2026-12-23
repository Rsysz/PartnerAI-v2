"""B1 · What the user asks for in plain words, when a rule can decide it safely.

The program finds the time and does the arithmetic, never the model.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from . import words


@dataclass(frozen=True)
class Remind:
    """Ring at this moment, within a day."""

    due: datetime
    text: str


@dataclass(frozen=True)
class DropReminders:
    """Cancel every reminder that has not rung yet."""


@dataclass(frozen=True)
class Note:
    kind: Literal["todo", "fact"]
    text: str
    due: datetime | None = None


@dataclass(frozen=True)
class Close:
    """A to-do is done or no longer needed. `text` still has to match one."""

    text: str


@dataclass(frozen=True)
class Move:
    text: str
    due: datetime


@dataclass(frozen=True)
class Steer:
    """Pause, continue or stop what runs."""

    action: Literal["pause", "resume", "cancel"]
    skill_id: str = "game.play"


Intent = Remind | DropReminders | Note | Close | Move | Steer

PAST = re.compile(r"昨天|昨晚|前天|剛剛|剛才|上次|那時|以前|之前")
_LEAD = (
    r"(?:希亞|[你妳請]|麻煩|幫我|幫忙|記得|別忘了?|到時候?|時間到了?|要|再|可以|能不能|能|就|之後|然後"
    r"|那|等一?下|嗯|好|欸|喂|\s)*"
)
REMIND = re.compile(rf"^{_LEAD}(?:提醒|叫)我(?:一下|一聲)?(?P<what>.*)$")
TIMER = re.compile(r"鬧鐘|計時|倒數|定時")
SET = re.compile(r"[設訂定開]|幫我|倒數|計時(?!器)")
DROP = re.compile(
    r"(?:取消|關掉|不用|刪掉|停掉).{0,6}(?:提醒|計時器?|鬧鐘|倒數)|(?:提醒|計時器?|鬧鐘|倒數).{0,4}(?:取消|關掉|不用了|刪掉)"
)
NOTE = re.compile(
    r"(?:幫我)?(?:記一下|記下來?|寫下來|加(?:到|進|入)?(?:我的)?待辦(?:事項)?|新增待辦|待辦(?:事項)?\s*[:：])"
)
REMEMBER = re.compile(rf"^{_LEAD}記住[，,：:\s]*(?P<what>我.{{2,}})$")
DONE = re.compile(r"做完|完成|弄好|辦好|處理好|搞定|買好|交了|繳了|取消|不用[了做去]|刪掉|劃掉")
MOVED = re.compile(r"改[到成在]|延[到後]|提前")
PAUSE = re.compile(r"暫停|先停|停一下|等一下再[玩下]")
RESUME = re.compile(r"繼續|接著[玩下]")
MEDIA = re.compile(r"音樂|影片|歌曲|這首|電影|這部片|播放|放歌|繼續播|YouTube|Spotify", re.I)
STOP = re.compile(r"不玩了|別玩了|不要玩了|不下了|停止|結束(?:遊戲|這[局盤])")
UNWATCH = re.compile(r"(?:不用|不必|不要|別)再?(?:幫我|繼續)*(?:[看盯顧]著(?!我)|[盯顧]了)")
PIECE = r"(?:[那這][個件套])?(?:角色|衣服|外套|裙子)"
MAKING = re.compile(rf"(?:開始|繼續|接著|幫我)(?:製作|做){PIECE}|排好的?{PIECE}(?:和衣服)?做完")
STEER_MAKING = re.compile(rf"(別|不要|不用|停止|暫停|繼續|接著)(?:再|幫我|繼續)*(?:製作|做){PIECE}")
ASKING = re.compile(r"[?？]|嗎")


def read(text: str, now: datetime) -> Intent | None:
    """`now` is the user's local time."""
    if PAST.search(text):
        return None
    if DROP.search(text):
        return DropReminders()
    if found := _remind(text, now) or _note(text, now):
        return found
    if control := STEER_MAKING.search(text):
        if control[1] in ("繼續", "接著"):
            return Steer("resume", "character.make")
        return Steer("pause" if control[1] == "暫停" else "cancel", "character.make")
    if MAKING.search(text):  # 「把排好的角色做完」 does not close a to-do
        return None
    if change := _change(text, now):
        return change
    if UNWATCH.search(text):
        return Steer("cancel", "program.watch")
    if MEDIA.search(text):
        return None
    for pattern, action in ((STOP, "cancel"), (PAUSE, "pause"), (RESUME, "resume")):
        if pattern.search(text):
            return Steer(action)  # type: ignore[arg-type]
    return None


def _remind(text: str, now: datetime) -> Remind | Note | None:
    """「二十分鐘後叫我關火」. A later day becomes a to-do, which both sides keep."""
    due = words.moment(text, now)
    if due is None:
        return None
    clauses = [words.without(clause) for clause in re.split(r"[，。！？,!?；;\n]", text)]
    asked = next((m for clause in clauses if (m := REMIND.match(clause))), None)
    if asked is None and not (TIMER.search(text) and SET.search(text) and "響" not in text):
        return None
    rest = [clause for clause in clauses if clause and not (asked and clause == asked.string)]
    what = _task(asked["what"]) if asked else ""
    what = what or next((t for clause in rest if (t := _task(clause))), "")
    if words.day_in(text, now.date()) in (None, now.date()):
        return Remind(due, what or "時間到了")
    return Note("todo", what, due) if what else None


def _task(clause: str) -> str:
    """The thing itself: 「我等等要關火」 becomes 「關火」."""
    clause = re.sub(r"幫我|[設訂定開]?(?:一?個)?的?(?:計時器?|鬧鐘|倒數|定時)", "", clause)
    clause = re.sub(
        r"^(?:我|把|等等|等一?下|待會|要|得|該|會(?!議)|去(?=\S{2}))+", "", clause.strip()
    )
    return re.sub(r"(?:一下|好嗎|好不好|可以嗎|嗎|喔|哦|啊|吧|啦)+$", "", clause).strip()[:60]


def _note(text: str, now: datetime) -> Note | None:
    if fact := REMEMBER.match(text):
        return Note("fact", fact["what"].rstrip("。！!"))
    noted = NOTE.search(text)
    dated = re.match(rf"^{_LEAD}", text)
    reminded = bool(dated and "記得" in dated[0] and words.day_in(text, now.date()))
    if not noted and (not reminded or ASKING.search(text)):
        return None
    clauses = re.split(r"[，。！？,!?；;\n]", NOTE.sub("，", text))
    whats = [_task(re.sub(rf"^{_LEAD}", "", words.without(clause))) for clause in clauses]
    what = "，".join(w for w in whats if w)
    return Note("todo", what, words.moment(text, now)) if what else None


def _change(text: str, now: datetime) -> Close | Move | None:
    if MOVED.search(text) and (due := words.moment(text, now)):
        return Move(words.without(MOVED.sub("", text)), due)
    if DONE.search(text) and not ASKING.search(text):
        return Close(text)
    return None


def match(texts: dict[str, str], said: str) -> str | None:
    """The ID of the one entry that this sentence is about."""
    scores = {key: _shared(text, said) for key, text in texts.items()}
    best = max(scores.values(), default=0)
    found = [key for key, score in scores.items() if score == best]
    return found[0] if best >= 2 and len(found) == 1 else None


def _shared(a: str, b: str) -> int:
    """Length of the longest common piece."""
    return max(
        (
            j - i
            for i in range(len(a))
            for j in range(i + 1, len(a) + 1)
            if a[i:j] in b
        ),
        default=0,
    )  # fmt: skip
