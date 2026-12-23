"""B7 and X1 · Tasks that outlast a chat turn, on the side that runs them and the side that asked.

Every change of state is journaled before anyone hears about it. After a restart an interrupted
task is `uncertain`: the skill checks what really happened, and nothing repeats on its own.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from .catalog import AnySkill, Catalog, Fields
from .contracts import (
    FINAL,
    CrossSide,
    Data,
    FinalState,
    Side,
    TaskCancel,
    TaskPause,
    TaskProgress,
    TaskRequest,
    TaskResult,
    TaskResume,
    TaskState,
    TaskStatus,
)

log = logging.getLogger(__name__)

Key = tuple[Side, str]
Verdict = Literal["approved", "declined", "expired"]


@dataclass(frozen=True)
class Task:
    """One row of the journal. `requester` and `task_id` together identify it."""

    requester: Side
    task_id: str
    skill_id: str
    executor: Side
    inputs: Data
    state: TaskState
    created_at: datetime
    changed_at: datetime
    seq: int = 0
    note: str = ""
    output: Data = field(default_factory=dict)
    reason: str | None = None
    saved: Data | None = None
    """What the skill stored to find its place again after a restart."""

    @property
    def key(self) -> Key:
        return self.requester, self.task_id

    @property
    def final(self) -> bool:
        return self.state in FINAL


class Journal(Protocol):
    def add(self, task: Task) -> bool:
        """False when the key already exists. Nothing is written then."""

    def get(self, key: Key) -> Task | None: ...

    def put(self, task: Task) -> None: ...

    def open(self) -> list[Task]:
        """Every task without a final state, oldest first."""


class Refused(Exception):
    """The skill cannot do this. The message is the reason the requester reads."""


class Uncertain(Exception):
    """An outside action started and nobody knows how it ended."""


class Postponed(Exception):
    """Nothing has happened yet, and it has to wait for something outside this program.
    The task stays open and starts again with the program. The message says what is missing."""


@dataclass(frozen=True)
class Finished:
    """The interrupted work was in fact complete."""

    output: Fields


@dataclass(frozen=True)
class Continue:
    """The real state is known, so the task can go on from what it saved."""

    saved: Data


@dataclass(frozen=True)
class Unknown:
    """Nobody can tell what happened. The user has to look."""

    reason: str


class Worker[I: Fields, O: Fields](Protocol):
    """The code behind one skill on the side that runs it."""

    async def run(self, inputs: I, context: "Context") -> O: ...

    async def recover(self, inputs: I, saved: Data | None) -> Finished | Continue | Unknown:
        """Check the real outcome of an interrupted run. Never act here."""


class Context:
    """What a running skill may use. It never sees the runner or the host."""

    def __init__(self, runner: "Runner", key: Key, saved: Data | None) -> None:
        self._runner = runner
        self._key = key
        self.requester = key[0]
        self.saved = saved
        self._go = asyncio.Event()
        self._go.set()
        self._pause = asyncio.Event()
        self._acting = False
        self._cancelled = False
        self._limit: asyncio.Timeout | None = None

    def progress(self, note: str) -> None:
        self._runner.step(self._key, "running", note)

    @property
    def key(self) -> Key:
        """The same work after a restart."""
        return self._key

    def save(self, data: Data) -> None:
        """Durable before it returns. Call it before and after an outside action."""
        self.saved = data
        self._runner.save(self._key, data)

    async def wait_paused(self) -> None:
        """Wake a worker that has to release the PC before its next checkpoint."""
        await self._pause.wait()

    async def checkpoint(self) -> None:
        """A safe place to stop. Waits here while the task is paused."""
        self._stop_if_cancelled()
        if not self._go.is_set():
            self._runner.step(self._key, "paused", "已暫停")
            async with self._off_the_clock():
                await self._go.wait()
            self._stop_if_cancelled()
            self._runner.step(self._key, "running", "繼續")

    @asynccontextmanager
    async def acting(self) -> AsyncIterator[None]:
        """An outside action is under way. Cancelling waits until its outcome is known."""
        await self.checkpoint()
        self._acting = True
        try:
            yield
        finally:
            self._acting = False
        self._stop_if_cancelled()

    def remark(self, topic: str, text: str) -> None:
        """Offer something to say. The interruption policy decides whether and when."""
        self._runner.remark(self._key, topic, text)

    async def approve(self, target: str) -> None:
        """Ask the user for one more exact action, or stop with a reason."""
        async with self._off_the_clock():
            await self._runner.approve(self._key, target)

    @asynccontextmanager
    async def _off_the_clock(self) -> AsyncIterator[None]:
        """Waiting for the user does not count toward the time limit."""
        limit, clock = self._limit, asyncio.get_running_loop().time
        end = limit.when() if limit else None
        if limit is None or end is None:
            yield
            return
        began = clock()
        limit.reschedule(None)
        yield
        limit.reschedule(end + clock() - began)

    def _stop_if_cancelled(self) -> None:
        if self._cancelled:
            raise asyncio.CancelledError


Ask = Callable[[Side, str, str], Awaitable[Verdict]]
"""(who wants it, action ID, exact target) to the user's answer."""


class Runner:
    """Runs the skills of this side, for its own user and for the other side."""

    def __init__(
        self,
        side: Side,
        catalog: Catalog,
        workers: Mapping[str, Worker[Any, Any]],
        journal: Journal,
        *,
        send: Callable[[CrossSide], None],
        ask: Ask,
        permissions: Callable[[], frozenset[str]],
        now: Callable[[], datetime],
        changed: Callable[[Task], None] = lambda task: None,
        remark: Callable[[Key, str, str], None] = lambda key, topic, text: None,
    ) -> None:
        self.remark = remark
        self._side = side
        self._catalog = catalog
        self._workers = workers
        self._journal = journal
        self._send = send
        self._ask = ask
        self._permissions = permissions
        self._now = now
        self._changed = changed
        self._closing = False
        self._running: dict[Key, tuple[asyncio.Task[None], Context]] = {}

    # ── From either side ──

    def accept(self, request: TaskRequest, sender: Side) -> Task | None:
        """Start the task once. Return None when it was refused, with the reason already sent."""
        if request.requester != sender:
            log.warning("refused a task that claims to come from %s", request.requester)
            return None
        key = (request.requester, request.task_id)
        known = self._journal.get(key)
        if known:
            self._report(known)
            return known
        try:
            return self._admit(request)
        except Refused as refusal:
            self._refuse(key, str(refusal))
            return None

    def begin(self, skill_id: str, inputs: Fields, task_id: str) -> Task:
        """A task for this side's own user. Raises Refused with the reason."""
        return self._admit(
            TaskRequest(
                requester=self._side,
                task_id=task_id,
                skill_id=skill_id,
                inputs=inputs.model_dump(mode="json"),
                catalog=self._catalog.version,
            )
        )

    async def wait(self, key: Key) -> Task:
        """An interrupted conversation stops waiting, but the task still runs to its end."""
        if running := self._running.get(key):
            await asyncio.wait({running[0]})
        task = self._journal.get(key)
        assert task is not None
        return task

    def _admit(self, request: TaskRequest) -> Task:
        skill = self._check(request)
        now = self._now()
        task = Task(
            requester=request.requester,
            task_id=request.task_id,
            skill_id=skill.skill_id,
            executor=self._side,
            inputs=request.inputs,
            state="queued",
            created_at=now,
            changed_at=now,
        )
        self._journal.add(task)
        self._report(task)
        self._changed(task)
        self._start(task)
        return task

    def control(
        self, message: TaskCancel | TaskPause | TaskResume | TaskStatus, sender: Side
    ) -> None:
        key = (message.requester, message.task_id)
        task = self._journal.get(key)
        if sender not in (message.requester, self._side):
            log.warning("refused control of a task that belongs to %s", message.requester)
            return
        if task is None or task.executor != self._side:
            if isinstance(message, TaskStatus):
                self._refuse(key, "unknown_task")
            return
        if isinstance(message, TaskStatus) or task.final:
            self._report(task)
            return
        running = self._running.get(key)
        if running is None:
            if isinstance(message, TaskCancel):  # it was postponed
                self._finish(key, "cancelled", reason="cancelled")
            return
        work, context = running
        if isinstance(message, TaskPause):
            context._go.clear()
            context._pause.set()
        elif isinstance(message, TaskResume):
            context._pause.clear()
            context._go.set()
        elif context._acting:
            context._cancelled = True
            context._go.set()
        else:
            work.cancel()

    # ── Lifetime ──

    async def recover(self) -> None:
        """Call once after a start, before any new message is read."""
        for task in self._journal.open():
            if task.executor != self._side:
                continue
            if task.state in ("queued", "waiting"):  # nothing has happened yet
                self._start(task)
                continue
            await self._check_outcome(task)

    async def rest(self) -> None:
        """Until nothing runs in this process any more."""
        while running := [work for work, _ in self._running.values()]:
            await asyncio.wait(running)
            await asyncio.sleep(0)

    async def close(self) -> None:
        """Stop without inventing an outcome. The journal still says what was running."""
        running = [work for work, _ in self._running.values()]
        self._closing = True
        for work in running:
            work.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    # ── Used by the context ──

    def step(self, key: Key, state: TaskState, note: str) -> None:
        self._write(key, state=state, note=note)

    def save(self, key: Key, data: Data) -> None:
        task = self._journal.get(key)
        assert task is not None
        self._journal.put(replace(task, saved=data, changed_at=self._now()))

    async def approve(self, key: Key, target: str) -> None:
        task = self._write(key, state="waiting", note="等你同意")
        verdict = await self._ask(task.requester, task.skill_id, target)
        if verdict != "approved":
            raise Refused("declined" if verdict == "declined" else "approval_expired")
        self._write(key, state="running", note="")

    # ── Inside ──

    def _check(self, request: TaskRequest) -> AnySkill:
        """Everything that has to hold before the task may exist."""
        if request.catalog != self._catalog.version:
            raise Refused("catalog_mismatch")
        skill = self._catalog.get(request.skill_id)
        if skill is None:
            raise Refused("unknown_skill")
        if skill.executor != self._side or skill.skill_id not in self._workers:
            raise Refused("wrong_executor")
        if skill.permission and skill.permission not in self._permissions():
            raise Refused(f"permission_missing:{skill.permission}")
        try:
            skill.inputs.model_validate(request.inputs)
        except ValidationError as err:
            place = ".".join(str(part) for part in err.errors()[0]["loc"]) or "inputs"
            raise Refused(f"invalid_input:{place}") from None
        return skill

    def _start(self, task: Task) -> None:
        context = Context(self, task.key, task.saved)
        work = asyncio.create_task(self._work(task, context), name=f"task {task.task_id}")
        self._running[task.key] = (work, context)
        work.add_done_callback(lambda work: self._ended(task.key, work))

    def _ended(self, key: Key, work: asyncio.Task[None]) -> None:
        self._running.pop(key, None)
        if work.cancelled() and not self._closing:  # before its first step, so nothing noted it
            self._finish(key, "cancelled", reason="cancelled")

    async def _work(self, task: Task, context: Context) -> None:
        skill = self._catalog.get(task.skill_id)
        assert skill is not None
        inputs = skill.inputs.model_validate(task.inputs)
        ask_first = skill.approval == "always" or (
            skill.approval == "remote" and task.requester != self._side
        )
        try:
            if ask_first and task.saved is None:
                await self.approve(task.key, skill.describe(inputs))
            if skill.permission and skill.permission not in self._permissions():
                raise Refused(f"permission_missing:{skill.permission}")
            await context.checkpoint()
            self._write(task.key, state="running", note="")
            async with asyncio.timeout(skill.time_limit.total_seconds()) as context._limit:
                output = await self._workers[skill.skill_id].run(inputs, context)
            data = skill.output.model_validate(output.model_dump()).model_dump(mode="json")
            self._finish(task.key, "completed", output=data)
        except Refused as refusal:
            self._finish(task.key, "failed", reason=str(refusal))
        except Uncertain as doubt:
            self._finish(task.key, "uncertain", reason=str(doubt))
        except Postponed as missing:
            self._write(task.key, state="waiting", note=str(missing))
        except asyncio.CancelledError:
            if self._closing:
                raise
            self._finish(task.key, "cancelled", reason="cancelled")
        except TimeoutError:
            self._broken(task.key, context, "time_limit")
        except Exception as err:
            log.exception("skill %s failed", task.skill_id)
            self._broken(task.key, context, f"internal_error:{type(err).__name__}")

    def _broken(self, key: Key, context: Context, reason: str) -> None:
        """A failure in the middle of an outside action leaves its outcome open."""
        self._finish(key, "uncertain" if context._acting else "failed", reason=reason)

    async def _check_outcome(self, task: Task) -> None:
        """Interrupted means uncertain until the skill has looked at the real result."""
        skill = self._catalog.get(task.skill_id)
        worker = self._workers.get(task.skill_id)
        found: Finished | Continue | Unknown = Unknown("interrupted")
        if skill and worker:
            try:
                found = await worker.recover(skill.inputs.model_validate(task.inputs), task.saved)
            except Exception as err:
                log.exception("could not check the outcome of %s", task.task_id)
                found = Unknown(f"internal_error:{type(err).__name__}")
        if isinstance(found, Finished):
            self._finish(task.key, "completed", output=found.output.model_dump(mode="json"))
        elif isinstance(found, Continue):
            task = self._write(task.key, state="running", note="接著做")
            self._start(replace(task, saved=found.saved))
        else:
            self._finish(task.key, "uncertain", reason=found.reason)

    def _write(self, key: Key, *, state: TaskState, note: str) -> Task:
        task = self._journal.get(key)
        assert task is not None
        task = replace(task, state=state, note=note, seq=task.seq + 1, changed_at=self._now())
        self._journal.put(task)
        self._report(task)
        self._changed(task)
        return task

    def _finish(
        self, key: Key, state: FinalState, *, output: Data | None = None, reason: str | None = None
    ) -> None:
        task = self._journal.get(key)
        assert task is not None
        task = replace(
            task,
            state=state,
            note="",
            seq=task.seq + 1,
            output=output or {},
            reason=reason,
            changed_at=self._now(),
        )
        self._journal.put(task)
        self._report(task)
        self._changed(task)

    def _report(self, task: Task) -> None:
        requester, task_id = task.key
        if task.final:
            self._tell(
                task.key,
                TaskResult(
                    requester=requester,
                    task_id=task_id,
                    state=task.state,  # type: ignore[arg-type]
                    output=task.output,
                    reason=task.reason,
                ),
            )
        else:
            self._tell(
                task.key,
                TaskProgress(
                    requester=requester,
                    task_id=task_id,
                    seq=task.seq,
                    state=task.state,
                    note=task.note[:300],
                ),
            )

    def _refuse(self, key: Key, reason: str) -> None:
        self._tell(key, TaskResult(requester=key[0], task_id=key[1], state="failed", reason=reason))

    def _tell(self, key: Key, message: TaskProgress | TaskResult) -> None:
        if key[0] != self._side:
            self._send(message)


class Requests:
    """Tasks that this side asked for and the other side runs."""

    def __init__(
        self,
        side: Side,
        catalog: Catalog,
        journal: Journal,
        *,
        send: Callable[[CrossSide], None],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
        changed: Callable[[Task], None] = lambda task: None,
    ) -> None:
        self._side = side
        self._catalog = catalog
        self._journal = journal
        self._send = send
        self._now = now
        self._new_id = new_id
        self._changed = changed

    def start(self, skill_id: str, inputs: Fields, task_id: str | None = None) -> Task:
        skill = self._catalog.get(skill_id)
        if skill is None or skill.executor == self._side:
            raise ValueError(f"{skill_id} does not run on the other side")
        now = self._now()
        task = Task(
            requester=self._side,
            task_id=task_id or self._new_id(),
            skill_id=skill_id,
            executor=skill.executor,
            inputs=inputs.model_dump(mode="json"),
            state="queued",
            created_at=now,
            changed_at=now,
        )
        self._journal.add(task)
        self._send(self.message(task))
        self._changed(task)
        return task

    def message(self, task: Task) -> TaskRequest:
        return TaskRequest(
            requester=self._side,
            task_id=task.task_id,
            skill_id=task.skill_id,
            inputs=task.inputs,
            catalog=self._catalog.version,
        )

    def receive(self, message: TaskProgress | TaskResult, sender: Side) -> None:
        """Late and repeated messages change nothing."""
        task = self._journal.get((message.requester, message.task_id))
        if task is None or message.requester != self._side or task.executor != sender:
            return
        # A real result still counts after an uncertain one, or when the request looked lost.
        settled = task.final and task.state != "uncertain" and task.reason != "not_collected"
        if isinstance(message, TaskProgress):
            if task.final or message.seq <= task.seq:
                return
            task = replace(task, state=message.state, note=message.note, seq=message.seq)
        else:
            if settled or (task.state == "uncertain" and message.state == "uncertain"):
                return
            task = replace(
                task, state=message.state, note="", output=message.output, reason=message.reason
            )
        task = replace(task, changed_at=self._now())
        self._journal.put(task)
        self._changed(task)

    def undelivered(self, request: TaskRequest) -> None:
        """The other side never collected the request, so nothing ran."""
        self.receive(
            TaskResult(
                requester=request.requester,
                task_id=request.task_id,
                state="failed",
                reason="not_collected",
            ),
            sender="muse" if self._side == "pc" else "pc",
        )

    def control(self, task: Task, action: Literal["pause", "resume", "cancel", "status"]) -> None:
        kind = {
            "pause": TaskPause,
            "resume": TaskResume,
            "cancel": TaskCancel,
            "status": TaskStatus,
        }[action]
        self._send(kind(requester=task.requester, task_id=task.task_id))

    def open(self) -> list[Task]:
        """Requests without an answer yet. After a restart their status is asked again."""
        return [t for t in self._journal.open() if t.requester == self._side != t.executor]
