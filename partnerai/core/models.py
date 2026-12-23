"""B5 · Which model may work now, and which one has to leave the GPU for it.

One scheduler owns the GPU. The user comes first: an observation stops at once and a long
background job pauses at its next checkpoint. It goes on when he has been quiet for a while.
Loaded models never exceed the memory budget. When another program needs the GPU, only the user
and running tasks may still load a model.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import IntEnum
from typing import Any, Literal, Protocol, cast

log = logging.getLogger(__name__)

TIDY = timedelta(seconds=15)
SOON = timedelta(minutes=2)
"""After a reply his next sentence may follow (v1). A game that needs the GPU leaves the model there
for so long, and a long job does not begin yet."""


class Priority(IntEnum):
    """Lower goes first. Observations and background work give way to everything else."""

    USER = 0
    TASK = 1
    OBSERVATION = 2
    BACKGROUND = 3


class Unavailable(Exception):
    """No model can answer now. The message is the reason."""


class Engine(Protocol):
    """One model program behind its adapter."""

    name: str
    abilities: frozenset[str]
    memory: int
    """MiB of GPU memory while loaded. 0 means that it runs on the CPU, beside the GPU work."""
    slots: int
    keep: timedelta
    """Unload it after this long without work."""

    @property
    def alive(self) -> bool:
        """False when a loaded program has crashed."""

    async def load(self) -> None: ...

    async def unload(self) -> None:
        """Also cleans up after a crash or a load that was cut short."""


@dataclass(frozen=True)
class Ability[E]:
    """What a caller needs. The type parameter is the interface that its engines offer."""

    name: str


@dataclass(eq=False)
class _Room:
    engine: Engine
    leases: set["Lease[object]"] = field(default_factory=set)
    loading: asyncio.Task[None] | None = None
    ready: bool = False
    leaving: bool = False
    used: float = 0.0

    @property
    def here(self) -> bool:
        """Its memory is taken."""
        return self.ready or self.loading is not None


@dataclass(eq=False)
class Lease[E]:
    """Permission to use one engine until the `async with` block ends."""

    _models: "Models"
    ability: str
    priority: Priority
    order: int
    load: bool
    pausable: bool
    expires_at: datetime | None
    go: asyncio.Future[None]
    room: _Room | None = None
    loading: asyncio.Task[None] | None = None
    limit: asyncio.Timeout | None = None
    wanted: bool = False
    """Someone more important waits."""

    @property
    def engine(self) -> E:
        assert self.room is not None, "the lease is over"
        return cast(E, self.room.engine)

    async def checkpoint(self) -> None:
        """A safe place for a long job to give way. It continues when the GPU is free again."""
        if self.wanted:
            await self._models._pause(cast("Lease[object]", self))


Status = Literal["idle", "loading", "thinking", "yielding"]


class Models:
    def __init__(
        self,
        engines: Iterable[Engine],
        *,
        budget: int,
        now: Callable[[], datetime],
        changed: Callable[[Status], None] = lambda status: None,
    ) -> None:
        self._rooms = [_Room(engine) for engine in engines]
        self._budget = budget
        self._now = now
        self._changed = changed
        self._status: Status = "idle"
        self._waiting: list[Lease[object]] = []
        self._moving = asyncio.Lock()  # one model moves at a time, so memory is never counted twice
        self._chores: set[asyncio.Task[None]] = set()
        self._orders = 0
        self._talked = -SOON.total_seconds()
        """When the user or a task last needed a model."""
        self._later: asyncio.TimerHandle | None = None
        self._closed = asyncio.Event()
        self.pressure: str | None = None
        for room in self._rooms:
            if room.engine.memory > budget:
                raise ValueError(f"{room.engine.name} needs more GPU memory than allowed")

    @asynccontextmanager
    async def use[E](
        self,
        ability: Ability[E],
        priority: Priority,
        *,
        load: bool = True,
        pausable: bool = False,
        expires_at: datetime | None = None,
    ) -> AsyncIterator[Lease[E]]:
        """Wait for a turn on a suitable engine. Raises Unavailable, also when it has to stop.

        `load=False` only uses a model that is loaded anyway. A `pausable` job is never stopped,
        but it has to call `checkpoint()` between its steps."""
        self._orders += 1
        lease = Lease[object](
            self,
            ability.name,
            priority,
            self._orders,
            load,
            pausable,
            expires_at,
            asyncio.get_running_loop().create_future(),
        )
        try:
            await self._enter(lease)
            async with asyncio.timeout(None) as lease.limit:
                if lease.wanted and not pausable:
                    raise Unavailable("preempted")
                await self._loaded(lease)
                yield cast(Lease[E], lease)
        except TimeoutError:
            if lease.limit and lease.limit.expired():
                raise Unavailable("preempted") from None
            raise
        finally:
            self._leave(lease)

    def step_back(self, reason: str | None) -> None:
        """P5 reports a program that needs the GPU, or None when it is gone."""
        if reason == self.pressure:
            return
        self.pressure = reason
        if reason:
            for room in self._gpu():
                if self._idle(room):
                    self._send_away(room)
            for lease in self._active():
                if lease.priority >= Priority.OBSERVATION:
                    self._ask_to_stop(lease)
        self._dispatch()

    async def run(self) -> None:
        """Unload what nobody has used for a while."""
        while True:
            await asyncio.sleep(TIDY.total_seconds())
            now = asyncio.get_running_loop().time()
            for room in self._rooms:
                keep = room.engine.keep
                if self.pressure and room.engine.memory:
                    keep = min(keep, SOON)
                if self._idle(room) and now - room.used >= keep.total_seconds():
                    self._send_away(room)

    async def until_closed(self) -> None:
        """An outside borrower may still hold a lease when she quits."""
        await self._closed.wait()

    async def close(self) -> None:
        self._closed.set()
        if self._later:
            self._later.cancel()
        for lease in list(self._waiting):
            self._refuse(lease, "closed")
        loading = [room.loading for room in self._rooms if room.loading]
        for task in loading:
            task.cancel()
        await asyncio.gather(*loading, *self._chores, return_exceptions=True)
        await asyncio.sleep(0)  # let holders leave
        for room in self._rooms:
            if room.here:
                await self._empty(room)

    def offers(self, ability: Ability[Any]) -> bool:
        return any(ability.name in room.engine.abilities for room in self._rooms)

    def loaded(self, ability: Ability[Any]) -> bool:
        return any(r.ready and ability.name in r.engine.abilities for r in self._rooms)

    def prepare(self, ability: Ability[Any], priority: Priority) -> None:
        """Load it already, because somebody needs it in a moment."""

        async def go() -> None:
            with suppress(Unavailable):  # whoever needs it hears the reason
                async with self.use(ability, priority):
                    pass

        self._start_chore(go())

    # ── Order ──

    def _dispatch(self) -> None:
        """Start every waiting lease that may start now. Nobody passes a more important one."""
        for gpu in (True, False):
            active = min((x.priority for x in self._active() if self._on_gpu(x) == gpu), default=9)
            for lease in sorted(self._waiting, key=lambda x: (x.priority, x.order)):
                if self._on_gpu(lease) != gpu or lease.go.done():
                    continue
                if gpu and self.pressure and lease.priority >= Priority.OBSERVATION:
                    if not lease.pausable:
                        self._refuse(lease, "yielding")
                    continue
                if gpu and lease.priority == Priority.OBSERVATION and self._long_job():
                    self._refuse(lease, "yielding")  # a look is not worth hours of work
                    continue
                if gpu and lease.pausable and not self._quiet():
                    continue
                if gpu:
                    self._make_way(lease)
                    if active < lease.priority:
                        break
                if not lease.load and not any(r.here for r in self._rooms_for(lease)):
                    self._refuse(lease, "not_loaded")
                    continue
                if not self._start(lease):
                    break
                active = min(active, lease.priority)
        self._report()

    def _long_job(self) -> bool:
        return any(lease.pausable for lease in self._active())

    def _quiet(self) -> bool:
        """He has said nothing for a while. Otherwise this looks again when that is so."""
        loop = asyncio.get_running_loop()
        end = self._talked + SOON.total_seconds()
        if loop.time() >= end:
            return True
        if self._later:
            self._later.cancel()
        self._later = loop.call_at(end, self._dispatch)
        return False

    def _start(self, lease: Lease[object]) -> bool:
        for room in sorted(self._rooms_for(lease), key=lambda r: not r.here):
            if room.leaving or len(room.leases) >= room.engine.slots:
                continue
            if room.ready and not room.engine.alive:
                if room.leases:  # they are about to fail and leave
                    continue
                room.ready = False
            if not room.here:
                idle = self._to_unload(room.engine.memory) if lease.load else None
                if idle is None:
                    continue
                for other in idle:
                    other.leaving = True
                room.loading = asyncio.create_task(self._bring(room, idle))
                room.loading.add_done_callback(lambda task: task.cancelled() or task.exception())
            lease.room, lease.loading = room, room.loading
            room.leases.add(lease)
            lease.go.set_result(None)
            return True
        return False

    def _to_unload(self, memory: int) -> list[_Room] | None:
        """The idle models that have to go, least recently used first. None means not possible."""
        taken = sum(r.engine.memory for r in self._rooms if r.here and not r.leaving)
        missing = taken + memory - self._budget
        out: list[_Room] = []
        for room in sorted(self._gpu(), key=lambda r: r.used):
            if missing <= 0:
                break
            if self._idle(room):
                out.append(room)
                missing -= room.engine.memory
        for room in list(out):  # a small one may stay if a large one went after it
            if missing + room.engine.memory <= 0:
                out.remove(room)
                missing += room.engine.memory
        return out if missing <= 0 else None

    def _make_way(self, lease: Lease[object]) -> None:
        for other in self._active():
            gives_way = other.priority >= Priority.OBSERVATION
            if gives_way and other.priority > lease.priority and self._on_gpu(other):
                self._ask_to_stop(other)

    @staticmethod
    def _ask_to_stop(lease: Lease[object]) -> None:
        if lease.wanted:
            return
        lease.wanted = True
        if lease.limit and not lease.pausable:
            lease.limit.reschedule(asyncio.get_running_loop().time())

    # ── One lease ──

    async def _enter(self, lease: Lease[object]) -> None:
        if self._closed.is_set():
            raise Unavailable("closed")
        if not self._rooms_for(lease):
            raise Unavailable(f"no_model:{lease.ability}")
        left = (lease.expires_at - self._now()).total_seconds() if lease.expires_at else None
        if left is not None and left <= 0:
            raise Unavailable("expired")
        self._waiting.append(lease)
        self._dispatch()
        try:
            async with asyncio.timeout(left):
                await lease.go
        except TimeoutError:
            raise Unavailable("expired") from None
        finally:
            self._waiting.remove(lease)

    @staticmethod
    async def _loaded(lease: Lease[object]) -> None:
        """Loading goes on if this lease has to leave, because the next one often needs it too."""
        if lease.loading:
            try:
                await asyncio.shield(lease.loading)
            except asyncio.CancelledError:
                if lease.loading.cancelled():
                    raise Unavailable("closed") from None
                raise

    async def _pause(self, lease: Lease[object]) -> None:
        self._leave(lease)
        lease.go = asyncio.get_running_loop().create_future()
        lease.wanted = False
        await self._enter(lease)
        await self._loaded(lease)

    def _leave(self, lease: Lease[object]) -> None:
        room, lease.room = lease.room, None
        if room:
            room.leases.remove(lease)
            room.used = asyncio.get_running_loop().time()
            if lease.priority <= Priority.TASK:
                self._talked = room.used
            if self._closed.is_set():
                return
            if self.pressure and lease.priority >= Priority.OBSERVATION and self._idle(room):
                self._send_away(room)
        self._dispatch()

    @staticmethod
    def _refuse(lease: Lease[object], reason: str) -> None:
        if not lease.go.done():
            lease.go.set_exception(Unavailable(reason))

    # ── Loading ──

    async def _bring(self, room: _Room, idle: list[_Room]) -> None:
        engine = room.engine
        try:
            async with self._moving:
                for other in idle:
                    await self._empty(other)
                log.info("loading %s", engine.name)
                try:
                    await engine.load()
                except BaseException:
                    await engine.unload()
                    raise
            room.ready = True
        except Exception as err:
            log.exception("could not load %s", engine.name)
            raise Unavailable(f"load_failed:{engine.name}") from err
        finally:
            room.loading = None
            room.used = asyncio.get_running_loop().time()
            if not self._closed.is_set():
                self._dispatch()

    def _send_away(self, room: _Room) -> None:
        async def go() -> None:
            async with self._moving:
                await self._empty(room)
            self._dispatch()

        room.leaving = True
        self._start_chore(go())

    def _start_chore(self, work: Coroutine[Any, Any, None]) -> None:
        chore = asyncio.create_task(work)
        self._chores.add(chore)
        chore.add_done_callback(self._chores.discard)

    @staticmethod
    async def _empty(room: _Room) -> None:
        log.info("unloading %s", room.engine.name)
        room.leaving = True
        try:
            await room.engine.unload()
        finally:
            room.ready = room.leaving = False

    # ── Views ──

    def _rooms_for(self, lease: Lease[object]) -> list[_Room]:
        return [r for r in self._rooms if lease.ability in r.engine.abilities]

    def _on_gpu(self, lease: Lease[object]) -> bool:
        return any(room.engine.memory for room in self._rooms_for(lease))

    @staticmethod
    def _idle(room: _Room) -> bool:
        return room.ready and not room.leaving and not room.leases

    def _gpu(self) -> list[_Room]:
        return [room for room in self._rooms if room.engine.memory]

    def _active(self) -> list[Lease[object]]:
        return [lease for room in self._rooms for lease in room.leases]

    def _report(self) -> None:
        """What the desktop shows. Observations stay invisible."""
        busy = [x for x in self._active() if x.priority <= Priority.TASK]
        status: Status = "idle"
        if any(x.room and x.room.loading for x in busy):
            status = "loading"
        elif any(x.priority == Priority.USER for x in busy):
            status = "thinking"
        elif self.pressure:
            status = "yielding"
        if status != self._status:
            self._status = status
            self._changed(status)
