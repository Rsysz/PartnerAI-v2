import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal, Protocol

from .contracts import ObservationPlan, Rect, Sample, SampleRequest, Source
from .models import Unavailable
from .policy import Proposal

log = logging.getLogger(__name__)

SHORTEST_WAIT, LONGEST_WAIT = timedelta(seconds=15), timedelta(minutes=30)
HOURLY_IMAGES = 60
READ_LIMIT = timedelta(seconds=10)
RULE_GAPS = {"activity": timedelta(minutes=1), "window": timedelta(minutes=10)}
RULE_GAPS["screen"] = RULE_GAPS["window"]


@dataclass(frozen=True)
class Seen:
    app: str
    title: str
    idle: timedelta
    full: bool
    locked: bool = False
    box: Rect | None = None


@dataclass(frozen=True)
class Look:
    observation_id: str
    source: Source
    at: datetime
    image: str | None = field(default=None, repr=False)
    seen: Seen | None = None


State = Literal["running", "done", "failed", "waiting", "plain"]


@dataclass(frozen=True)
class Memo:
    source_id: str
    at: datetime
    note: str
    state: State | None = None


class PlanModel(Protocol):
    async def plan(
        self, sources: Sequence[Source], memos: Sequence[Memo]
    ) -> tuple[str, timedelta]: ...


class Planner:
    def __init__(
        self,
        model: PlanModel,
        *,
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        self._model = model
        self._now = now
        self._new_id = new_id
        self._last_read: dict[str, datetime] = {}
        self._images: deque[datetime] = deque()

    async def next(self, sources: Sequence[Source], memos: Sequence[Memo]) -> ObservationPlan:
        by_id = {source.source_id: source for source in sources}
        try:
            source_id, wait = await self._model.plan(sources, memos)
            if source_id not in by_id:
                raise Unavailable(f"the model chose an unknown source: {source_id}")
        except Unavailable as err:
            log.debug("planning by rule: %s", err)
            source_id, wait = self._rule(sources)
        wait = min(max(wait, SHORTEST_WAIT), LONGEST_WAIT)
        if by_id[source_id].kind != "activity":
            wait = max(wait, self._budget())
        return ObservationPlan(
            observation_id=self._new_id(),
            source_id=source_id,
            after_ms=int(wait.total_seconds() * 1000),
        )

    def read(self, source: Source) -> None:
        self._last_read[source.source_id] = self._now()
        if source.kind != "activity":
            self._images.append(self._now())

    def _rule(self, sources: Sequence[Source]) -> tuple[str, timedelta]:
        oldest = datetime.min.replace(tzinfo=self._now().tzinfo)
        source = min(
            sources,
            key=lambda s: (s.kind != "activity", self._last_read.get(s.source_id, oldest)),
        )
        return source.source_id, RULE_GAPS[source.kind]

    def _budget(self) -> timedelta:
        hour_ago = self._now() - timedelta(hours=1)
        while self._images and self._images[0] <= hour_ago:
            self._images.popleft()
        if len(self._images) < HOURLY_IMAGES:
            return timedelta(0)
        return self._images[0] - hour_ago


class DesktopView(Protocol):
    def look(self) -> Seen: ...

    def is_private(self, source: Source) -> bool: ...


class Reader:
    def __init__(
        self,
        *,
        grants: Callable[[], Mapping[str, Source]],
        request: Callable[[SampleRequest], Awaitable[Sample]],
        view: DesktopView,
        now: Callable[[], datetime],
    ) -> None:
        self._grants = grants
        self._request = request
        self._view = view
        self._now = now

    async def read(self, plan: ObservationPlan) -> Look | None:
        source = self._grants().get(plan.source_id)
        if source is None or self._view.is_private(source):
            return None
        request = SampleRequest(
            observation_id=plan.observation_id,
            source_id=plan.source_id,
            capture=source.kind != "activity",
        )
        with suppress(TimeoutError):
            async with asyncio.timeout(READ_LIMIT.total_seconds()):
                sample = await self._request(request)
                return self._accept(plan, source, sample)
        return None

    def _accept(self, plan: ObservationPlan, source: Source, sample: Sample) -> Look | None:
        same = (sample.observation_id, sample.source_id) == (plan.observation_id, plan.source_id)
        if not same or sample.problem or self._grants().get(plan.source_id) != source:
            return None
        look = Look(plan.observation_id, source, self._now())
        if source.kind == "activity":
            return replace(look, seen=self._view.look())
        if not sample.image or self._view.is_private(source):
            return None
        return replace(look, image=sample.image)


@dataclass(frozen=True)
class Judgement:
    note: str
    state: State


class JudgeModel(Protocol):
    async def judge(self, look: Look) -> Judgement: ...


NEWS: dict[State, str] = {
    "done": "跑完了",
    "failed": "失敗了",
    "waiting": "停下來等他回應",
}


GONE_AFTER = timedelta(minutes=15)
LONG_STRETCH = timedelta(minutes=90)
REAL_BREAK = timedelta(minutes=5)
LATE_HOURS = range(1, 5)
PC_SLEPT_IF_LONGER = timedelta(minutes=2, seconds=30)
REMARK_LIFE = timedelta(minutes=10)
SYSTEM_APPS = frozenset(
    {
        "",
        "applicationframehost.exe",
        "electron.exe",
        "explorer.exe",
        "lockapp.exe",
        "partnerai.exe",
        "searchhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "taskmgr.exe",
        "textinputhost.exe",
    }
)


class ActivityRules:
    def __init__(self, user: str) -> None:
        self._user = user
        self._app = ""
        self._away = timedelta(0)
        self._last: datetime | None = None
        self._used: dict[str, tuple[timedelta, datetime]] = {}
        self._told: set[str] = set()
        self._today: tuple[object, set[str]] = (None, set())
        self._late: object = None

    def notice(self, seen: Seen, at: datetime) -> tuple[str, str] | None:
        self._count(seen, at)
        if seen.idle >= GONE_AFTER:
            self._away = max(self._away, seen.idle)
            return None
        if self._away:
            minutes, self._away = self._away.total_seconds() / 60, timedelta(0)
            return "back", (
                f"{self._user} 離開電腦大約 {minutes:.0f} 分鐘後回來了，現在開著 {_named(seen)}。"
            )
        if fresh := self._new_app(seen, at):
            return fresh
        used, _ = self._used.get(seen.app, (timedelta(0), at))
        if used >= LONG_STRETCH and seen.app not in self._told:
            self._told.add(seen.app)
            hours, minutes = divmod(int(used.total_seconds() // 60), 60)
            return "long", f"{self._user} 已經連續用 {_named(seen)} {hours} 小時 {minutes} 分了。"
        if at.hour in LATE_HOURS and self._late != at.date():
            self._late = at.date()
            return "late", f"已經 {at:%H:%M} 了，{self._user} 還在用 {_named(seen)}。"
        return None

    def _new_app(self, seen: Seen, at: datetime) -> tuple[str, str] | None:
        if self._today[0] != at.date():
            self._today = (at.date(), set())
        apps = self._today[1]
        if seen.app in SYSTEM_APPS or seen.app == self._app:
            return None
        self._app = seen.app
        if seen.app in apps:
            return None
        apps.add(seen.app)
        if len(apps) == 1:
            return None
        return "new", f"{self._user} 打開了今天第一次用的 {_named(seen)}。"

    def _count(self, seen: Seen, at: datetime) -> None:
        passed = at - self._last if self._last else timedelta(0)
        self._last = at
        if seen.idle >= GONE_AFTER:
            self._used, self._told = {}, set()
            return
        self._used = {a: u for a, u in self._used.items() if at - u[1] <= REAL_BREAK}
        self._told &= set(self._used)
        if seen.app in SYSTEM_APPS:
            return
        used, _ = self._used.get(seen.app, (timedelta(0), at))
        self._used[seen.app] = (
            used + (passed if passed <= PC_SLEPT_IF_LONGER else timedelta(0)),
            at,
        )


def _named(seen: Seen) -> str:
    if not seen.app:
        return "一個你看不到內容的視窗"
    return f"{seen.app}「{seen.title}」" if seen.title else seen.app


class Interpreter:
    def __init__(
        self, user: str, model: JudgeModel, *, local: Callable[[datetime], datetime]
    ) -> None:
        self._user = user
        self._rules = ActivityRules(user)
        self._model = model
        self._local = local

    async def judge(self, look: Look, memos: Sequence[Memo]) -> tuple[Memo, Proposal | None]:
        memo = Memo(look.source.source_id, look.at, "沒有特別的事")
        if look.seen is not None:
            if found := self._rules.notice(look.seen, self._local(look.at)):
                return replace(memo, note=found[0]), self._proposal(look, *found)
            return memo, None
        try:
            judged = await self._model.judge(look)
        except Unavailable:
            return replace(memo, note="沒有模型可以看"), None
        memo = replace(memo, note=judged.note, state=judged.state)
        earlier = [m.state for m in memos if m.source_id == memo.source_id and m.state]
        news = NEWS.get(judged.state)
        if not news or earlier[-1:] != ["running"]:
            return memo, None
        about = f"{self._user} 的「{look.source.label}」{news}：{judged.note}"
        return memo, self._proposal(look, f"seen.{judged.state}", about)

    @staticmethod
    def _proposal(look: Look, topic: str, about: str) -> Proposal:
        return Proposal(
            kind="observation",
            topic=topic,
            once=True,
            expires_at=look.at + REMARK_LIFE,
            about=about,
            source=look.observation_id,
        )


MEMOS_KEPT = 12
JOIN_EVENTS_WITHIN = timedelta(seconds=5)


class Observer:
    def __init__(
        self,
        planner: Planner,
        reader: Reader,
        interpreter: Interpreter,
        *,
        sources: Callable[[], Sequence[Source]],
        offer: Callable[[Proposal], object],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        self._planner = planner
        self._reader = reader
        self._interpreter = interpreter
        self._sources = sources
        self._offer = offer
        self._now = now
        self._new_id = new_id
        self._memos: deque[Memo] = deque(maxlen=MEMOS_KEPT)
        self._wake = asyncio.Event()
        self._changed: set[str] = set()
        self._cycle: asyncio.Task[None] | None = None

    def reconsider(self) -> None:
        if self._cycle:
            self._cycle.cancel()
        self._changed.clear()
        self._wake.set()

    def changed(self, source_id: str) -> None:
        self._changed.add(source_id)
        self._wake.set()

    async def run(self) -> None:
        try:
            while True:
                self._wake.clear()
                if not self._sources():
                    self._changed.clear()
                    await self._wake.wait()
                    continue
                cycle = self._cycle = asyncio.create_task(self._once())
                try:
                    await asyncio.wait([cycle])
                finally:
                    cycle.cancel()
                    await asyncio.gather(cycle, return_exceptions=True)
                if not cycle.cancelled() and (err := cycle.exception()):
                    log.error("observation failed", exc_info=err)
                    await asyncio.sleep(SHORTEST_WAIT.total_seconds())
        finally:
            self._cycle = None

    async def _once(self) -> None:
        plan = await self._planner.next(self._sources(), list(self._memos))
        plan = await self._wait(plan)
        look = await self._reader.read(plan)
        source = next((s for s in self._sources() if s.source_id == plan.source_id), None)
        if look is None:
            self._memos.append(Memo(plan.source_id, self._now(), "看不到"))
            return
        if source:
            self._planner.read(source)
        memo, proposal = await self._interpreter.judge(look, list(self._memos))
        self._memos.append(memo)
        if proposal:
            self._offer(proposal)

    async def _wait(self, plan: ObservationPlan) -> ObservationPlan:
        due = self._now() + timedelta(milliseconds=plan.after_ms)
        while (left := (due - self._now()).total_seconds()) > 0:
            try:
                async with asyncio.timeout(left):
                    await self._wake.wait()
            except TimeoutError:
                break
            self._wake.clear()
            granted = {s.source_id for s in self._sources()}
            early = sorted(self._changed & granted)
            self._changed.clear()
            if early:
                await asyncio.sleep(JOIN_EVENTS_WITHIN.total_seconds())
                self._changed.clear()
                self._wake.clear()
                return ObservationPlan(
                    observation_id=self._new_id(), source_id=early[0], after_ms=0
                )
        return plan
