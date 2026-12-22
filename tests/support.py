"""Small fakes shared by the quick tests."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path

from partnerai.adapters.tictactoe import TicTacToe
from partnerai.core.contracts import TaskRequest
from partnerai.core.tasks import Requests, Runner, Task
from partnerai.skills import CATALOG
from partnerai.skills.calendar import CalendarWorker, Denied, Event
from partnerai.skills.game import PERMISSION, GameWorker, Move


class MemoryJournal:
    def __init__(self) -> None:
        self.rows: dict = {}

    def add(self, task: Task) -> bool:
        if task.key in self.rows:
            return False
        self.rows[task.key] = task
        return True

    def get(self, key):
        return self.rows.get(key)

    def put(self, task: Task) -> None:
        self.rows[task.key] = task

    def open(self):
        return [t for t in self.rows.values() if not t.final]


class FakeCalendar:
    def __init__(self, *events: Event, denied: bool = False) -> None:
        self.found = events
        self.denied = denied
        self.reads = 0

    async def events(self, start, end):
        if self.denied:
            raise Denied
        self.reads += 1
        return self.found


async def first_free(position, trouble):
    """A player without a model."""
    cells = position.actions[0].schema["properties"]["cell"]["enum"]
    return Move("place", {"cell": cells[0]})


class Desk:
    """One side with its runner and its requests. `sent` holds what would go to the other side."""

    def __init__(self, side, clock, *, journal=None, catalog=CATALOG, workers=None, **options):
        self.side = side
        self.clock = clock
        self.journal = journal or MemoryJournal()
        self.sent: list = []
        self.asked: list = []
        self.remarks: list = []
        self.verdict = "approved"
        self.granted = {PERMISSION, "calendar.read"}
        self.changes: list[Task] = []
        self.ids = iter(range(1, 1000))
        self.runner = Runner(
            side,
            catalog,
            workers or {},
            self.journal,
            send=self.sent.append,
            ask=options.get("ask", self.answer),
            permissions=lambda: frozenset(self.granted),
            now=clock,
            changed=self.changes.append,
            remark=lambda key, topic, text: self.remarks.append((topic, text)),
        )
        self.requests = Requests(
            side,
            catalog,
            self.journal,
            send=self.sent.append,
            now=clock,
            new_id=lambda: f"t-{next(self.ids)}",
        )
        self.catalog = catalog

    async def answer(self, requester, action, target):
        self.asked.append((requester, action, target))
        return self.verdict

    def request(self, skill_id, task_id="task-42", requester="muse", **inputs) -> TaskRequest:
        return TaskRequest(
            requester=requester,
            task_id=task_id,
            skill_id=skill_id,
            inputs=inputs,
            catalog=self.catalog.version,
        )

    def results(self):
        return [m for m in self.sent if m.type == "TaskResult"]


def pc(clock, path: Path, *, choose=first_free, act=None, **options) -> Desk:
    async def connect():
        return TicTacToe(path)

    async def do(game, move):
        return await game.act(move.name, move.data)

    return Desk(
        "pc", clock, workers={"game.play": GameWorker(connect, choose, act or do)}, **options
    )


def muse(clock, calendar: FakeCalendar | None = None, **options) -> Desk:
    worker = CalendarWorker(calendar or FakeCalendar())
    return Desk("muse", clock, workers={"calendar.lookup": worker}, **options)


class Brain:
    """A model that answers every kind of question the prompts ask, without understanding any."""

    name, memory, slots, keep, alive = "fake", 100, 3, timedelta(minutes=10), True
    abilities = frozenset({"chat", "vision"})

    def __init__(self) -> None:
        self.words = "嗯"
        self.skill = "none"
        self.states: list[str] = []
        """What the next pictures show."""
        self.asked: list = []
        self.loads = self.unloads = 0

    async def load(self) -> None:
        self.loads += 1

    async def unload(self) -> None:
        self.unloads += 1

    async def write(self, messages, *, schema, on_text=lambda text: None, **options) -> str:
        await asyncio.sleep(0.5)
        fields = (schema["oneOf"][0] if "oneOf" in schema else schema)["properties"]
        self.asked.append((list(fields), messages[-1]["content"]))
        answer = {name: self._fill(name, field) for name, field in fields.items()}
        text = json.dumps(answer, ensure_ascii=False)
        on_text(text)
        return text

    def _fill(self, name, field):
        if name in ("text", "skill"):
            return {"text": self.words, "skill": self.skill}[name]
        if name == "state":
            return self.states.pop(0) if self.states else "plain"
        if name == "data":
            return {key: value["enum"][0] for key, value in field.get("properties", {}).items()}
        if "enum" in field:
            return field["enum"][0]
        return field.get("const", field.get("minimum", ""))


async def until(check, limit=20.0) -> None:
    """Wait for something real, such as another program."""
    async with asyncio.timeout(limit):
        while not check():  # noqa: ASYNC110
            await asyncio.sleep(0.02)


async def settle() -> None:
    """Let everything that can run without waiting run."""
    for _ in range(50):
        await asyncio.sleep(0)
