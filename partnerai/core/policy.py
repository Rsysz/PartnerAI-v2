import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

from .contracts import Emotion, Place, TurnSource

log = logging.getLogger(__name__)

BETWEEN_OBSERVATIONS = timedelta(minutes=20)
JUST_TALKED = timedelta(minutes=5)
BETWEEN_REMARKS = timedelta(seconds=45)
LOOKING_AT_THE_SCREEN = timedelta(seconds=60)
SAME_TOPIC_AGAIN_AFTER = timedelta(hours=6)
RANG_LATE_AFTER = timedelta(minutes=1)
RETRY_DECLINED_AFTER = timedelta(seconds=30)
SILENCE = "lull"
TOPICS_WITH_THEIR_OWN_TIMING = {"lull", "outside"}
MOST_IMPORTANT_FIRST = ("late", "outside", "long", "back", "new")


def _habit(topic: str) -> str:
    return topic if topic in (*MOST_IMPORTANT_FIRST, SILENCE) else "seen"


@dataclass(frozen=True)
class Proposal:
    kind: TurnSource
    topic: str
    expires_at: datetime | None = None
    text: str | None = None
    about: str | None = None
    emotion: Emotion = "calm"
    animation: str | None = None
    source: str | None = None
    due: datetime | None = None
    once: bool = False


class KeyValue(Protocol):
    def load(self, name: str) -> dict[str, Any] | None: ...

    def save(self, name: str, value: dict[str, Any]) -> None: ...


COUNTS_AS_REPLY_WITHIN = timedelta(minutes=5)
IGNORED_BEFORE_A_REST = 4
LONGEST_REST_DAYS = 14
PACE, QUICKEST, SLOWEST = timedelta(minutes=20), timedelta(minutes=8), timedelta(hours=3)
HUSH_LASTS = timedelta(hours=2)
QUIET = re.compile(
    r"(你|妳)?安靜一?[點下]|別吵|不要吵|好吵|吵死|閉嘴|不要一直(講|說|找我|吵)|(你|妳)?(話)?少(講|說)一?點|話好多|讓我(專心|靜一靜)"
)
CHATTY = re.compile(
    r"多(跟我|陪我)?(講|說|聊)一?點|多陪我聊|多找我(聊|說話)|可以多(講|說)話|(你|妳)?(太|好)安靜了"
)


class Habit:
    def __init__(self, store: KeyValue, now: Callable[[], datetime]) -> None:
        self._store = store
        self._now = now
        saved = store.load("habit") or {}
        self._rows: dict[str, tuple[int, float]] = {
            topic: (int(row[0]), float(row[1])) for topic, row in saved.get("topics", {}).items()
        }
        self.every = timedelta(seconds=saved.get("every", PACE.total_seconds()))
        self._hushed = float(saved.get("hushed", 0))
        self._open: tuple[str, datetime] | None = None

    def said(self, topic: str) -> None:
        self._settle()
        self._open = (topic, self._now())

    def answered(self) -> None:
        self._settle()
        if self._open:
            topic = self._open[0]
            if topic == SILENCE:
                self.every = max(QUICKEST, self.every * 0.85)
            self._rows[topic] = (0, self._now().timestamp())
            self._open = None
            self._save()

    def heard(self, text: str) -> None:
        if CHATTY.search(text):
            self.every, self._hushed = max(QUICKEST, self.every / 2), 0.0
        elif QUIET.search(text):
            self.every = min(SLOWEST, self.every * 2)
            self._hushed = (self._now() + HUSH_LASTS).timestamp()
            self._open = None
        else:
            return
        self._save()

    @property
    def hushed(self) -> bool:
        return self._now().timestamp() < self._hushed

    def tired(self, topic: str) -> bool:
        self._settle()
        missed, at = self._rows.get(topic, (0, 0.0))
        if missed < IGNORED_BEFORE_A_REST:
            return False
        rest = timedelta(days=min(LONGEST_REST_DAYS, 1 << (missed - IGNORED_BEFORE_A_REST)))
        return self._now().timestamp() - at < rest.total_seconds()

    def silence(self) -> timedelta | None:
        if self.hushed or self.tired(SILENCE):
            return None
        missed = self._rows.get(SILENCE, (0, 0.0))[0]
        return min(SLOWEST, self.every * 1.5**missed)

    def _settle(self) -> None:
        if self._open and self._now() - self._open[1] > COUNTS_AS_REPLY_WITHIN:
            topic, at = self._open
            missed = self._rows.get(topic, (0, 0.0))[0]
            self._rows[topic] = (missed + 1, at.timestamp())
            self._open = None
            self._save()

    def _save(self) -> None:
        self._store.save(
            "habit",
            {
                "topics": {topic: list(row) for topic, row in self._rows.items()},
                "every": self.every.total_seconds(),
                "hushed": self._hushed,
            },
        )


@dataclass
class Situation:
    place: Place | None = None
    idle: timedelta = timedelta(0)
    full: bool = False
    speak_first: bool = True
    focus_until: datetime | None = None
    talked_at: datetime | None = None
    in_turn: bool = False


Verdict = Literal["now", "wait", "phone", "drop"]


@dataclass(eq=False)
class _Waiting:
    proposal: Proposal
    since: datetime
    shown: asyncio.Future[bool] = field(repr=False)
    phoned: bool = False
    not_before: datetime | None = None


class Policy:
    def __init__(
        self,
        situation: Situation,
        habit: Habit,
        *,
        deliver: Callable[[Proposal], Awaitable[bool]],
        phone: Callable[[str], Awaitable[bool]] | None,
        already: Callable[[Proposal], bool],
        spoke: Callable[[str], None],
        now: Callable[[], datetime],
    ) -> None:
        self._at = situation
        self._habit = habit
        self._deliver = deliver
        self._phone = phone
        self._already = already
        self._spoke = spoke
        self._now = now
        self._queue: list[_Waiting] = []
        self._said: datetime | None = None
        self._remarked: datetime | None = None
        self._news = asyncio.Event()
        self._speaking: asyncio.Task[None] | None = None

    def offer(self, proposal: Proposal) -> asyncio.Future[bool]:
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        for waiting in self._queue:
            old = waiting.proposal
            if (old.kind, old.topic) == (proposal.kind, proposal.topic) and old.kind in (
                "observation",
                "remark",
            ):
                self._leave(waiting, shown=False)
                break
        self._queue.append(_Waiting(proposal, self._now(), future))
        self._news.set()
        return future

    def poke(self) -> None:
        self._news.set()

    def heard(self, text: str) -> None:
        self._at.talked_at = self._now()
        self._habit.answered()
        self._habit.heard(text)

    async def run(self) -> None:
        try:
            while True:
                self._news.clear()
                await self.step()
                try:
                    async with asyncio.timeout(1):
                        await self._news.wait()
                except TimeoutError:
                    pass
        finally:
            if self._speaking:
                self._speaking.cancel()
                await asyncio.gather(self._speaking, return_exceptions=True)

    async def step(self) -> None:
        for waiting in list(self._queue):
            if waiting.shown.cancelled():
                self._leave(waiting, shown=False)
        self._break_silence()
        for waiting in sorted(self._queue, key=self._rank):
            if waiting.not_before and self._now() < waiting.not_before:
                continue
            verdict = self.judge(waiting.proposal)
            if verdict == "drop":
                self._leave(waiting, shown=False)
            elif verdict == "phone":
                await self._send_to_phone(waiting)
            elif verdict == "now" and waiting.proposal.kind == "reminder":
                await self._hand_over(waiting)
            elif verdict == "now" and self._speaking is None:
                self._speaking = asyncio.create_task(self._hand_over(waiting))
                self._speaking.add_done_callback(self._spoken)

    def judge(self, proposal: Proposal) -> Verdict:
        now, at = self._now(), self._at
        if proposal.expires_at and now >= proposal.expires_at:
            return "drop"
        if proposal.kind == "reminder":
            return "phone" if at.place == "away" else "now"
        if at.place == "away":
            return "phone" if proposal.kind == "answer" else "wait"
        if at.in_turn or at.full:
            return "wait"
        if proposal.kind == "answer":
            return "now"
        if at.focus_until and now < at.focus_until:
            return "wait"
        if proposal.kind == "remark":
            calm = self._remarked is None or now - self._remarked >= BETWEEN_REMARKS
            return "now" if calm else "wait"
        return self._judge_observation(proposal, now)

    def _judge_observation(self, proposal: Proposal, now: datetime) -> Verdict:
        at = self._at
        if not at.speak_first or self._habit.hushed or self._habit.tired(_habit(proposal.topic)):
            return "drop"
        if proposal.topic != SILENCE and self._already(proposal):
            return "drop"
        if at.idle > LOOKING_AT_THE_SCREEN or (at.talked_at and now - at.talked_at <= JUST_TALKED):
            return "wait"
        rested = self._said is None or now - self._said >= BETWEEN_OBSERVATIONS
        return "now" if rested or proposal.topic in TOPICS_WITH_THEIR_OWN_TIMING else "wait"

    async def _hand_over(self, waiting: _Waiting) -> None:
        if await self._deliver(self._punctual(waiting.proposal)):
            self._delivered(waiting)
        elif waiting.proposal.kind != "reminder":
            waiting.not_before = self._now() + RETRY_DECLINED_AFTER

    def _spoken(self, task: asyncio.Task[None]) -> None:
        self._speaking = None
        if not task.cancelled() and (err := task.exception()):
            log.error("could not deliver", exc_info=err)

    def _rank(self, waiting: _Waiting) -> tuple[int, int, datetime]:
        kinds = ("reminder", "answer", "remark", "observation")
        topic = waiting.proposal.topic
        return (
            kinds.index(waiting.proposal.kind),
            MOST_IMPORTANT_FIRST.index(topic)
            if topic in MOST_IMPORTANT_FIRST
            else len(MOST_IMPORTANT_FIRST),
            waiting.since,
        )

    def _delivered(self, waiting: _Waiting) -> None:
        now, proposal = self._now(), waiting.proposal
        if proposal.kind == "observation":
            self._said = now
            self._habit.said(_habit(proposal.topic))
            self._spoke(proposal.topic)
        elif proposal.kind == "remark":
            self._remarked = now
        self._leave(waiting, shown=True)

    def _leave(self, waiting: _Waiting, *, shown: bool) -> None:
        if waiting in self._queue:
            self._queue.remove(waiting)
        if not waiting.shown.done():
            waiting.shown.set_result(shown)

    async def _send_to_phone(self, waiting: _Waiting) -> None:
        if waiting.phoned or self._phone is None:
            return
        waiting.phoned = True
        text = waiting.proposal.text or waiting.proposal.about
        if text and await self._phone(text):
            self._leave(waiting, shown=True)

    def _punctual(self, proposal: Proposal) -> Proposal:
        due = proposal.due
        if proposal.kind != "reminder" or not due or self._now() - due <= RANG_LATE_AFTER:
            return proposal
        note = f"（應該在 {due:%H:%M} 叫你，剛剛沒辦法說）"
        return replace(proposal, text=f"{proposal.text}{note}")

    def _break_silence(self) -> None:
        at, now, every = self._at, self._now(), self._habit.silence()
        if (
            every is None
            or any(w.proposal.kind == "observation" for w in self._queue)
            or not at.speak_first
            or at.place != "active"
            or at.idle > LOOKING_AT_THE_SCREEN
        ):
            return
        quiet_since = max((t for t in (self._said, at.talked_at) if t), default=None)
        if quiet_since is None or now - quiet_since < every:
            return
        self.offer(
            Proposal(
                kind="observation",
                topic=SILENCE,
                expires_at=now + timedelta(minutes=1),
                about="你們有一陣子沒說話了，他還在電腦前。挑一件輕鬆的事自然地開個話頭。",
            )
        )
