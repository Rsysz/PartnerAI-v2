"""B2 · One turn at a time, from the first cue to the last word.

The user always comes first and may cut in. The agent opens a turn of its own only when it really
has something to show, and announces it to the desktop before anything else.
"""

import asyncio
import logging
import re
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal, Protocol

from .catalog import Spoken
from .commands import Commands, Deed
from .contracts import (
    CharacterCue,
    Emotion,
    Notice,
    OutfitChange,
    Reply,
    RigAbilities,
    ToDesktop,
    TurnOpened,
    TurnSource,
    UserInput,
)
from .models import Priority, Unavailable
from .policy import Proposal
from .records import Record

log = logging.getLogger(__name__)

REMEMBER = 24  # messages, as in v1
STEP = 8
"""Old messages leave eight at a time. The model can then reuse its cache for most turns (v1)."""
MOOD_OF = 8
CLOTHES = re.compile(r"穿|脫|換裝|衣服|換衣|外套|配件|飾品|戴上|拿掉")


@dataclass(frozen=True)
class Said:
    """One line of the private conversation. It stays on this PC."""

    role: Literal["user", "assistant"]
    text: str
    at: datetime
    emotion: Emotion | None = None


class History(Protocol):
    def add(self, said: Said) -> int:
        """The number of messages so far."""

    def recent(self, limit: int) -> list[Said]:
        """Oldest first."""

    def count(self) -> int: ...


@dataclass(frozen=True)
class Clothes:
    """For a sentence about clothes, so that her words fit what he sees."""

    worn: Mapping[str, bool]
    """Every piece that she can change, and whether she had it on when he spoke."""
    change: OutfitChange | None
    """What he asked for. The program does it with her first word."""


@dataclass(frozen=True)
class Talk:
    """Everything the model may know for one turn."""

    now: datetime
    priority: Priority
    history: Sequence[Said]
    records: Sequence[Record]
    mood: Emotion | None = None
    text: str | None = None
    """The user's words, or None when the agent starts."""
    about: str | None = None
    """What happened, when the agent starts."""
    facts: str | None = None
    """The program adds this text after the words. They lead to it and may not contradict it."""
    deed: Deed | None = None
    """What the program just did for this sentence."""
    clothes: Clothes | None = None
    animations: Sequence[str] = ()


@dataclass(frozen=True)
class Draft:
    """The reply so far. Everything but the text is settled in the first one."""

    text: str
    emotion: Emotion = "calm"
    animation: str | None = None


class Speaker(Protocol):
    async def wanted(self, text: str, skills: Mapping[str, Spoken[Any, Any]]) -> str | None:
        """The skill that the user asks for, or None when the sentence only mentions it."""

    async def dress(self, text: str, outfits: Sequence[str]) -> OutfitChange | None:
        """The piece that she shall put on or take off, or None when he only talks about it."""

    async def speak(self, talk: Talk, show: Callable[[Draft], None]) -> Draft:
        """Call `show` while the text grows. Raises Unavailable when no model can answer."""


def mood(said: Sequence[Said]) -> Emotion | None:
    """The feeling that lasted: at least two and 40 % of the last eight lines (v1)."""
    felt = [s.emotion for s in said if s.role == "assistant" and s.emotion][-MOOD_OF:]
    lasting = [e for e in felt if e not in ("calm", "surprised")]
    best = max(set(lasting), key=lasting.count, default=None)
    return best if best and lasting.count(best) >= max(2, 0.4 * len(felt)) else None


@dataclass(eq=False)
class _Turn:
    turn_id: str
    source: TurnSource | None
    """None for a turn that the user started."""
    seq: int = 0
    cued: bool = False
    outfit: OutfitChange | None = None
    shown: str = ""
    emotion: Emotion = "calm"
    work: asyncio.Task[bool] | None = None


PROBLEMS = {
    "load_failed": "聊天模型沒有啟動成功，細節在紀錄檔裡",
    "no_model": "找不到聊天模型，請檢查設定",
}


class Turns:
    def __init__(
        self,
        speaker: Speaker,
        commands: Commands,
        history: History,
        *,
        records: Callable[[], Sequence[Record]],
        abilities: Callable[[], RigAbilities | None],
        send: Callable[[ToDesktop], None],
        changed: Callable[[bool], None],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        """`changed` hears when a turn begins and ends."""
        self._speaker = speaker
        self._commands = commands
        self._history = history
        self._records = records
        self._abilities = abilities
        self._send = send
        self._changed = changed
        self._now = now
        self._new_id = new_id
        self._turn: _Turn | None = None

    # ── The user ──

    def hear(self, message: UserInput) -> None:
        """Whatever is being said stops, and this sentence gets its answer."""
        self._stop()
        turn = _Turn(message.turn_id, None)
        self._begin(turn, self._answer(turn, message.text))

    def cancel(self, turn_id: str) -> None:
        if self._turn and self._turn.turn_id == turn_id:
            self._stop()

    # ── The agent ──

    async def deliver(self, proposal: Proposal) -> bool:
        """Say what P4 let through. False when the user speaks or there is nothing to show."""
        if self._turn:
            silent = self._turn.source is not None and not self._turn.cued
            if proposal.kind != "reminder" or not silent:
                return False
            self._stop()  # a remark that has not begun yet can wait for the reminder
        turn = _Turn(self._new_id(), proposal.kind)
        work = self._begin(turn, self._volunteer(turn, proposal))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            if not work.cancelled():  # P4 itself was stopped
                self._stop()
                raise
            return turn.cued

    async def close(self) -> None:
        work = self._turn.work if self._turn else None
        self._stop()
        if work:
            await asyncio.gather(work, return_exceptions=True)

    # ── One turn ──

    def _begin(self, turn: _Turn, body: Coroutine[Any, Any, bool]) -> asyncio.Task[bool]:
        self._turn = turn
        self._changed(True)
        turn.work = asyncio.create_task(self._guard(turn, body), name=f"turn {turn.turn_id}")
        return turn.work

    async def _guard(self, turn: _Turn, body: Coroutine[Any, Any, bool]) -> bool:
        try:
            return await body
        except Exception:
            log.exception("turn %s failed", turn.turn_id)
            if turn.source is None:
                self._apologize(turn, "這句沒有回成，再說一次試試")
            elif turn.cued and self._turn is turn:
                self._reply(turn, final=True)
            return turn.cued
        finally:
            if self._turn is turn:
                self._turn = None
                self._changed(False)

    def _stop(self) -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        if turn.work:
            turn.work.cancel()
        if turn.shown:  # the user read this much
            self._history.add(Said("assistant", turn.shown, self._now(), turn.emotion))
        self._changed(False)

    async def _answer(self, turn: _Turn, text: str) -> bool:
        before = self._recent()
        self._history.add(Said("user", text, self._now()))
        try:
            deed = self._commands.direct(text) or await self._skill(text)
            if deed and deed.state != "started":
                level: Literal["info", "problem"] = "info" if deed.state == "done" else "problem"
                self._send(Notice(text=deed.what, level=level))
            clothes = await self._dress(text)
            turn.outfit = clothes.change if clothes else None
            rig = self._abilities()
            talk = Talk(
                now=self._now(),
                priority=Priority.USER,
                history=before,
                records=self._records(),
                mood=mood(before),
                text=text,
                deed=deed,
                clothes=clothes,
                animations=rig.animations if rig else (),
            )
            draft = await self._speaker.speak(talk, lambda draft: self._show(turn, draft))
        except Unavailable as err:
            code = str(err).partition(":")[0]
            log.warning("no model for a reply: %s", err)
            self._apologize(turn, PROBLEMS.get(code, "聊天模型現在不能用"))
            return False
        self._show(turn, draft)
        self._finish(turn, draft)
        return True

    async def _skill(self, text: str) -> Deed | None:
        """Decide first and act, then speak. The words can then never promise something else."""
        maybe = self._commands.cues(text)
        wanted = await self._speaker.wanted(text, maybe) if maybe else None
        return self._commands.start(wanted, text) if wanted else None

    async def _dress(self, text: str) -> Clothes | None:
        """The same for clothes. None when the sentence has nothing to do with them."""
        rig = self._abilities()
        if rig is None or not rig.outfits or not CLOTHES.search(text):
            return None
        change = await self._speaker.dress(text, rig.outfits)
        return Clothes({name: name in rig.worn for name in rig.outfits}, change)

    async def _volunteer(self, turn: _Turn, proposal: Proposal) -> bool:
        draft = Draft(proposal.text or "", proposal.emotion, proposal.animation)
        if proposal.about:
            before, rig = self._recent(), self._abilities()
            answer = proposal.kind == "answer"
            talk = Talk(
                now=self._now(),
                priority=Priority.TASK if answer else Priority.OBSERVATION,
                history=before,
                records=self._records(),
                mood=mood(before),
                about=proposal.about,
                facts=proposal.text,
                animations=rig.animations if rig else (),
            )
            try:
                said = await self._speaker.speak(talk, lambda draft: self._show(turn, draft))
                draft = replace(said, text=f"{said.text}\n{draft.text}".strip())
            except Unavailable as err:
                log.info("no model for an own remark: %s", err)
        if not draft.text and not draft.animation:
            return turn.cued
        self._show(turn, draft)
        self._finish(turn, draft)
        return True

    # ── Output. Nothing leaves for a turn that is over ──

    def _show(self, turn: _Turn, draft: Draft) -> None:
        if self._turn is not turn:
            return
        if not turn.cued:
            turn.cued, turn.emotion = True, draft.emotion
            if turn.source:
                self._send(TurnOpened(turn_id=turn.turn_id, source=turn.source))
            self._cue(turn, draft)
        if draft.text != turn.shown:
            turn.shown = draft.text
            self._reply(turn, final=False)

    def _cue(self, turn: _Turn, draft: Draft) -> None:
        rig = self._abilities()
        known = draft.animation if rig and draft.animation in rig.animations else None
        change = turn.outfit
        outfit = change if rig and change and change.name in rig.outfits else None
        self._send(
            CharacterCue(
                turn_id=turn.turn_id,
                seq=self._next(turn),
                intent=turn.source or "reply",
                emotion=draft.emotion,
                animation=known,
                outfit=outfit,
            )
        )

    def _finish(self, turn: _Turn, draft: Draft) -> None:
        if self._turn is not turn:
            return
        self._reply(turn, final=True)
        if draft.text:
            self._history.add(Said("assistant", draft.text, self._now(), draft.emotion))

    def _apologize(self, turn: _Turn, problem: str) -> None:
        if self._turn is not turn:
            return
        self._send(Notice(text=problem, level="problem"))
        self._reply(turn, final=True)

    def _reply(self, turn: _Turn, *, final: bool) -> None:
        self._send(Reply(turn_id=turn.turn_id, seq=self._next(turn), text=turn.shown, final=final))

    @staticmethod
    def _next(turn: _Turn) -> int:
        turn.seq += 1
        return turn.seq - 1

    def _recent(self) -> list[Said]:
        extra = self._history.count() % STEP
        return self._history.recent(REMEMBER - STEP + extra)
