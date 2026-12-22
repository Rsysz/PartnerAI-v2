"""Small fakes shared by the quick tests."""

import asyncio
import base64
import json
from datetime import timedelta
from pathlib import Path

from partnerai.adapters.tictactoe import TicTacToe
from partnerai.core.contracts import AudioChunk, PlaybackStatus, TaskRequest
from partnerai.core.speech import SAMPLE, Sound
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


class FakeEngine:
    """A model that needs no time to load."""

    name, memory, slots, keep, alive = "fake", 100, 3, timedelta(minutes=10), True
    abilities: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.loads = self.unloads = 0

    async def load(self) -> None:
        self.loads += 1

    async def unload(self) -> None:
        self.unloads += 1


JAPANESE = "ああ、そうではないだろう？"


class Brain(FakeEngine):
    """A model that answers every kind of question the prompts ask, without understanding any."""

    abilities = frozenset({"chat", "vision"})

    def __init__(self) -> None:
        super().__init__()
        self.words = "嗯"
        self.skill = "none"
        self.states: list[str] = []
        """What the next pictures show."""
        self.asked: list = []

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
        if name.isdigit():
            return JAPANESE
        if field.get("type") == "array":
            return [field["items"]["enum"][0]]
        if name == "data":
            return {key: value["enum"][0] for key, value in field.get("properties", {}).items()}
        if "enum" in field:
            return field["enum"][0]
        return field.get("const", field.get("minimum", ""))


class Mouth(FakeEngine):
    """Her voice. Each letter lasts 0.2 seconds, and a sentence is ready after 0.3 seconds."""

    name, slots, abilities = "voice", 1, frozenset({"speak"})

    def __init__(self) -> None:
        super().__init__()
        self.said: list[str] = []
        self.styles: list[tuple[str, int]] = []
        self.fails: Exception | None = None

    async def say(self, text, style, seed) -> Sound:
        await asyncio.sleep(0.3)
        if self.fails:
            raise self.fails
        self.said.append(text)
        self.styles.append((style, seed))
        return Sound(bytes(SAMPLE * 200 * len(text.rpartition("]")[2])), 1000)


class Ears(FakeEngine):
    name, memory, slots, abilities = "ears", 0, 1, frozenset({"hear"})

    def __init__(self) -> None:
        super().__init__()
        self.heard = "嗨"
        self.got: list = []

    async def hear(self, sound, names) -> str:
        await asyncio.sleep(0.5)
        if isinstance(self.heard, Exception):
            raise self.heard
        self.got.append((sound, names))
        return self.heard


class Player:
    """The desktop's side of her voice: it plays one piece after the other and reports each."""

    def __init__(self, report) -> None:
        self.report = report
        self.heard: list[str] = []
        """The captions, each from its first sound on."""
        self.waiting = 0
        self.most = 0
        """The largest number of pieces that waited at the same time."""
        self.broken = False
        self._free = 0.0
        self._timers: list[asyncio.TimerHandle] = []

    def play(self, piece: AudioChunk) -> None:
        if self.broken:
            return self._tell(piece, "failed")
        loop = asyncio.get_running_loop()
        self.waiting += 1
        begin = max(loop.time(), self._free)
        self._free = begin + len(base64.b64decode(piece.audio)) / SAMPLE / piece.rate
        self._timers += [
            loop.call_at(begin, self._tell, piece, "started"),
            loop.call_at(self._free, self._tell, piece, "finished"),
        ]
        self.most = max(self.most, self.waiting - (begin <= loop.time()))

    def stop(self) -> None:
        for timer in self._timers:
            timer.cancel()
        self.waiting, self._free = 0, 0.0

    def _tell(self, piece: AudioChunk, state) -> None:
        if state == "started":
            self.waiting -= 1
            self.heard.append(piece.caption)
        self.report(PlaybackStatus(turn_id=piece.turn_id, seq=piece.seq, state=state))


async def until(check, limit=20.0) -> None:
    """Wait for something real, such as another program."""
    async with asyncio.timeout(limit):
        while not check():  # noqa: ASYNC110
            await asyncio.sleep(0.02)


async def settle() -> None:
    """Let everything that can run without waiting run."""
    for _ in range(50):
        await asyncio.sleep(0)
