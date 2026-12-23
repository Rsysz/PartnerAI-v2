"""B2 · One turn at a time, from the first cue to the last word, also to the last one heard.

The user always comes first and may cut in. The agent opens a turn of its own only when it really
has something to show, and announces it to the desktop before anything else.
"""

import asyncio
import logging
import re
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal, Protocol

from .catalog import Spoken
from .commands import Commands, Deed
from .contracts import (
    CharacterCue,
    Emotion,
    Notice,
    OutfitChange,
    PlaybackStatus,
    Reply,
    RigAbilities,
    ToDesktop,
    TurnOpened,
    TurnSource,
    UserInput,
)
from .models import Priority, Unavailable
from .policy import Proposal
from .recall import PAST, Memory, Recall
from .records import Record
from .speech import Playback, Scene, Sound, Speech, Voice
from .touch import Quip

log = logging.getLogger(__name__)

REMEMBER = 24  # messages, as in v1
STEP = 8
"""Old messages leave eight at a time. The model can then reuse its cache for most turns (v1)."""
MOOD_OF = 8
CLOTHES = re.compile(r"穿|脫|換上|換裝|衣服|換衣|外套|裙子|聖誕裝|配件|飾品|鹿角|耳環|戴上|拿掉")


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

    def amend(self, text: str) -> None:
        """Give his newest message another text."""

    def recent(self, limit: int) -> list[Said]:
        """Oldest first."""

    def after(self, lines: int) -> list[Said]:
        """Everything behind the first so many lines."""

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
    spoken: bool = False
    """He said them aloud."""
    image: str | None = field(default=None, repr=False)
    about: str | None = None
    """What happened, when the agent starts."""
    facts: str | None = None
    """The program adds this text after the words. They lead to it and may not contradict it."""
    deed: Deed | None = None
    """What the program just did for this sentence."""
    clothes: Clothes | None = None
    memories: Sequence[Memory] | None = None
    """What she found when he spoke of the past. None when he did not."""
    animations: Sequence[str] = ()


@dataclass(frozen=True)
class Draft:
    """The reply so far. Everything but the text is settled in the first one."""

    text: str
    emotion: Emotion = "calm"
    animation: str | None = None
    picture: str = ""
    """What she saw in his picture."""


class Speaker(Protocol):
    async def wanted(self, text: str, skills: Mapping[str, Spoken[Any, Any]]) -> str | None:
        """The skill that the user asks for, or None when the sentence only mentions it."""

    async def dress(self, text: str, outfits: Sequence[str]) -> OutfitChange | None:
        """The piece that she shall put on or take off, or None when he only talks about it."""

    async def related(self, text: str) -> Sequence[str]:
        """Other words for what he means, for example 「拉麵」 when he says 「那間麵店」."""

    async def meant(self, text: str, memories: Sequence[Memory]) -> Sequence[Memory]:
        """Which of them he speaks of. Often it is none."""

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
    send: Callable[[ToDesktop], None]
    scene: Sequence[tuple[Literal["user", "assistant"], str]] = ()
    """What was said before her answer."""
    patient: bool = True
    """Her voice may load a model first."""
    seq: int = 0
    cued: bool = False
    outfit: OutfitChange | None = None
    shown: str = ""
    emotion: Emotion = "calm"
    told: bool = False
    """Everything is written, and the history has what it shall have."""
    speech: Speech | None = None
    work: asyncio.Task[bool] | None = None

    def __post_init__(self) -> None:
        self.playback = Playback(self.turn_id, self.number, self.send)

    @property
    def priority(self) -> Priority:
        if self.source is None:
            return Priority.USER
        return Priority.TASK if self.source in ("reminder", "answer") else Priority.OBSERVATION

    def number(self) -> int:
        """Every message of the turn has its own, whoever sends it."""
        self.seq += 1
        return self.seq - 1


PROBLEMS = {
    "load_failed": "聊天模型沒有啟動成功，細節在紀錄檔裡",
    "no_model": "找不到聊天模型，請檢查設定",
    "no_vision": "我現在沒辦法看圖片。",
}


class Turns:
    def __init__(
        self,
        speaker: Speaker,
        commands: Commands,
        history: History,
        voice: Voice,
        *,
        records: Callable[[], Sequence[Record]],
        abilities: Callable[[], RigAbilities | None],
        send: Callable[[ToDesktop], None],
        changed: Callable[[bool], None],
        speaking: Callable[[bool], None],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        """`changed` hears when a turn begins and ends, and `speaking` when she has written
        everything but can still be heard."""
        self._speaker = speaker
        self._commands = commands
        self._history = history
        self._recall = Recall(history.after)
        self._voice = voice
        self._records = records
        self._abilities = abilities
        self._send = send
        self._changed = changed
        self._speaking = speaking
        self._now = now
        self._new_id = new_id
        self._turn: _Turn | None = None

    # ── The user ──

    def hear(self, message: UserInput) -> None:
        """Whatever is being said stops, and this sentence gets its answer."""
        self._stop()
        turn = _Turn(message.turn_id, None, self._send)
        self._begin(turn, self._answer(turn, message))

    def cancel(self, turn_id: str) -> None:
        if self._turn and self._turn.turn_id == turn_id:
            self._stop()

    def played(self, message: PlaybackStatus) -> None:
        if self._turn and self._turn.turn_id == message.turn_id:
            self._turn.playback.heard(message.seq, message.state)

    def touched(self, quip: Quip, sound: Sound | None) -> None:
        """A click gets its answer when nothing else is going on."""
        if self._turn is None:
            turn = _Turn(self._new_id(), "touch", self._send, told=True)
            self._begin(turn, self._react(turn, quip, sound))

    def hush(self) -> None:
        """He does not want to hear her any more. What she writes goes on."""
        if self._turn and self._turn.speech:
            self._turn.speech.hush()

    # ── The agent ──

    async def deliver(self, proposal: Proposal) -> bool:
        """Say what P4 let through. False when the user speaks or there is nothing to show."""
        if self._turn:
            silent = self._turn.source is not None and not self._turn.cued
            if proposal.kind != "reminder" or not (silent or self._turn.told):
                return False
            self._stop()  # a remark that has not begun yet can wait, and so can her voice
        # Words that are ready are shown at once, and heard only if her voice is ready too.
        patient = proposal.about is not None
        turn = _Turn(self._new_id(), proposal.kind, self._send, patient=patient)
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
                self._reply(turn, final=True, caption=None)
            return turn.cued
        finally:
            if turn.speech:
                await turn.speech.close()
            if self._turn is turn:
                self._turn = None
                self._changed(False)

    def _stop(self) -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        if turn.work:
            turn.work.cancel()
        if turn.shown and not turn.told:  # the user read this much
            self._history.add(Said("assistant", turn.shown, self._now(), turn.emotion))
        self._changed(False)

    async def _answer(self, turn: _Turn, message: UserInput) -> bool:
        text, before = message.text, self._recent()
        turn.scene = [*((s.role, s.text) for s in before), ("user", text)]
        note = "" if message.image is None else "（附了一張圖片）"
        self._history.add(Said("user", text + note, self._now()))
        try:
            deed = self._commands.direct(text) or await self._skill(text)
            if deed and deed.state != "started":
                level: Literal["info", "problem"] = "problem" if deed.state == "failed" else "info"
                self._send(Notice(text=deed.what[:300], level=level))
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
                spoken=message.spoken,
                image=message.image,
                deed=deed,
                clothes=clothes,
                memories=None if deed else await self._remember(text, len(before) + 1),
                animations=rig.animations if rig else (),
            )
            draft = await self._speaker.speak(talk, lambda draft: self._show(turn, draft))
        except Unavailable as err:
            code = str(err).partition(":")[0]
            if code == "no_model" and message.image is not None:
                code = "no_vision"
            log.warning("no model for a reply: %s", err)
            self._apologize(turn, PROBLEMS.get(code, "聊天模型現在不能用"))
            return False
        if draft.picture:  # His next question may be about it, and by then the picture is gone.
            self._history.amend(f"{text}（附了一張圖片：{draft.picture}）")
        self._show(turn, draft)
        await self._finish(turn, draft)
        return True

    async def _skill(self, text: str) -> Deed | None:
        """Decide first and act, then speak. The words can then never promise something else."""
        maybe = self._commands.cues(text)
        wanted = await self._speaker.wanted(text, maybe) if maybe else None
        return await self._commands.start(wanted, text) if wanted else None

    async def _dress(self, text: str) -> Clothes | None:
        """The same for clothes. None when the sentence has nothing to do with them."""
        rig = self._abilities()
        if rig is None or not rig.outfits:
            return None
        if not CLOTHES.search(text) and not any(name in text for name in rig.outfits):
            return None
        change = await self._speaker.dress(text, rig.outfits)
        return Clothes({name: name in rig.worn for name in rig.outfits}, change)

    async def _remember(self, text: str, known: int) -> Sequence[Memory] | None:
        """His own words first. The model only has to think of others when they lead nowhere."""
        if not PAST.search(text):
            return None
        found = self._recall.find(text, known=known, least=2)
        if not found:
            words = await self._speaker.related(text)
            found = self._recall.find(text, known=known, related=words)
        return await self._speaker.meant(text, found) if found else ()

    async def _volunteer(self, turn: _Turn, proposal: Proposal) -> bool:
        draft = Draft(proposal.text or "", proposal.emotion, proposal.animation)
        before, facts = self._recent(), ""
        turn.scene = [(s.role, s.text) for s in before]
        if proposal.about:
            draft, facts = replace(draft, text=""), draft.text
            rig = self._abilities()
            talk = Talk(
                now=self._now(),
                priority=turn.priority,
                history=before,
                records=self._records(),
                mood=mood(before),
                about=proposal.about,
                facts=proposal.text,
                animations=rig.animations if rig else (),
            )
            try:
                draft = await self._speaker.speak(talk, lambda draft: self._show(turn, draft))
            except Unavailable as err:
                log.info("no model for an own remark: %s", err)
        if not (draft.text or facts or draft.animation):
            return turn.cued
        self._show(turn, draft)
        await self._finish(turn, draft, facts)
        return True

    async def _react(self, turn: _Turn, quip: Quip, sound: Sound | None) -> bool:
        self._open(turn, Draft(quip.shown, quip.emotion))
        turn.shown = quip.shown
        if sound is None:
            self._reply(turn, final=True, caption=None)
            return True
        self._speaking(True)
        self._reply(turn, final=True, caption=quip.shown)
        try:
            await turn.playback.play(sound, quip.shown)
            await turn.playback.end()
        except OSError as problem:
            self._voice.failed(problem)
            self._reply(turn, final=True, caption=None)
        finally:
            self._speaking(False)
        return True

    # ── Output. Nothing leaves for a turn that is over ──

    def _show(self, turn: _Turn, draft: Draft) -> None:
        if self._turn is not turn:
            return
        if not turn.cued:
            self._open(turn, draft)
            scene = Scene(turn.scene, draft.emotion)
            turn.speech = self._voice.begin(turn.playback, scene, turn.priority, wait=turn.patient)
        if draft.text != turn.shown:
            turn.shown = draft.text
            caption = turn.speech.write(draft.text, final=False) if turn.speech else None
            self._reply(turn, final=False, caption=caption)

    def _open(self, turn: _Turn, draft: Draft) -> None:
        turn.cued, turn.emotion = True, draft.emotion
        if turn.source:
            self._send(TurnOpened(turn_id=turn.turn_id, source=turn.source))
        rig = self._abilities()
        known = draft.animation if rig and draft.animation in rig.animations else None
        change = turn.outfit
        outfit = change if rig and change and change.name in rig.outfits else None
        self._send(
            CharacterCue(
                turn_id=turn.turn_id,
                seq=turn.number(),
                intent=turn.source or "reply",
                emotion=draft.emotion,
                animation=known,
                outfit=outfit,
            )
        )

    async def _finish(self, turn: _Turn, draft: Draft, facts: str = "") -> None:
        """The text is complete, and the turn lasts until she has said it. The program adds
        `facts` behind her words. They are only shown, because a translation could change them."""
        if self._turn is not turn:
            return
        caption = turn.speech.write(draft.text, final=True) if turn.speech else None
        turn.shown = f"{draft.text}\n{facts}".strip()
        if caption is not None:
            self._speaking(True)
        self._reply(turn, final=True, caption=caption)
        if turn.shown:
            self._history.add(Said("assistant", turn.shown, self._now(), draft.emotion))
        turn.told = True
        if turn.speech and caption is not None:
            try:
                heard = await turn.speech.end()
            finally:
                self._speaking(False)
            if facts or not heard:
                self._reply(turn, final=True, caption=None)

    def _apologize(self, turn: _Turn, problem: str) -> None:
        if self._turn is not turn:
            return
        self._send(Notice(text=problem, level="problem"))
        self._reply(turn, final=True, caption=None)

    def _reply(self, turn: _Turn, *, final: bool, caption: str | None) -> None:
        self._send(
            Reply(
                turn_id=turn.turn_id,
                seq=turn.number(),
                text=turn.shown,
                final=final,
                caption=caption,
            )
        )

    def _recent(self) -> list[Said]:
        extra = self._history.count() % STEP
        return self._history.recent(REMEMBER - STEP + extra)
