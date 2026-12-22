"""MUSE's entry point. Nothing stays on there, so the MUSE agent calls this program.

Every call reads what waits, does what it can and prints one JSON report for the agent:
`python -m partnerai.muse --data FOLDER sync`
"""

import argparse
import asyncio
import json
import logging
import secrets
import sys
import tomllib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from .adapters.database import Database
from .adapters.direct import dial
from .adapters.gate import Gate
from .adapters.relay import GitBoxes, Relay
from .core.contracts import ApprovalAnswer, ApprovalRequest, RecordKind, Side, complaint
from .core.endpoint import Endpoint, Mismatch
from .core.records import Record
from .core.tasks import Postponed, Refused, Task, Verdict
from .skills import CATALOG
from .skills.calendar import CalendarWorker, Denied, Event
from .skills.companion import SayInputs
from .skills.game import GameInputs

log = logging.getLogger(__name__)

Address = Annotated[str, Field(pattern=r"^[\w.-]+:\d+$")]


class Config(BaseModel):
    """`config.toml` in the Skill's own folder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relay: str | None = None
    my_box: str = "box-muse"
    their_box: str = "box-pc"
    pc: Address | None = None
    """Normally the PC's box in the relay tells its current address."""
    proxy: str | None = None
    """The way out of MUSE's computer into the private network."""

    @classmethod
    def read(cls, folder: Path) -> "Config":
        file = folder / "config.toml"
        return cls.model_validate(
            tomllib.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        )


# ── M2 ──


class Reading(BaseModel):
    """What the MUSE agent read with its own calendar tool, for one range."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: AwareDatetime
    end: AwareDatetime
    events: tuple[Event, ...] = ()
    denied: bool = False


class HandedIn:
    """The calendar belongs to the MUSE agent. This program cannot call it, so it asks for a
    reading in its report and goes on when the next call brings one."""

    def __init__(self, reading: Reading | None) -> None:
        self._reading = reading
        self.wanted: list[tuple[datetime, datetime]] = []

    async def events(self, start: datetime, end: datetime) -> Sequence[Event]:
        found = self._reading
        if found is None or start < found.start or found.end < end:
            self.wanted.append((start, end))
            raise Postponed("等 MUSE 讀行事曆")
        if found.denied:
            raise Denied
        return found.events


# ── M3 ──


class Muse:
    """The Skill's side of the shared interfaces, for the length of one call."""

    def __init__(
        self,
        database: Database,
        calendar: HandedIn,
        *,
        now: Callable[[], datetime],
        new_id: Callable[[], str],
        agreed: bool = False,
    ) -> None:
        """`agreed` means that the user just said in the chat that this record may be shared."""
        self._now = now
        self._database = database
        self._calendar = calendar
        self._agreed = agreed
        self._ended: list[Task] = []
        self.problems: list[str] = []
        self.pc: Literal["connected", "relay", "offline"] = "offline"
        self.end = Endpoint(
            "muse",
            CATALOG,
            {"calendar.lookup": CalendarWorker(calendar)},
            database.stores,
            ask=self._ask,
            share=self._share,
            questions=self,
            permissions=lambda: frozenset({"calendar.read"}),  # MUSE itself may still refuse
            now=now,
            new_id=new_id,
            changed=self._changed,
            notice=self.problems.append,
        )

    async def _ask(self, asked_by: Side, action: str, target: str) -> Verdict:
        raise Refused("approval_unsupported")  # no skill on MUSE needs it yet

    async def _share(self, record: Record) -> bool:
        return self._agreed

    def _changed(self, task: Task) -> None:
        if task.final:
            self._ended.append(task)

    # ── Questions from the PC, which the agent asks in the chat ──

    def ask(self, question: ApprovalRequest) -> None:
        open_now = self._questions()
        open_now[question.approval_id] = question
        self._keep(open_now)

    def answered(self, answer: ApprovalAnswer) -> None:
        log.warning("an answer without a question")

    def answer(self, approval_id: str, approved: bool) -> None:
        open_now = self._questions()
        question = open_now.pop(approval_id, None)
        if question is None:
            self.problems.append("這個問題已經過期或回答過了")
            return
        self._keep(open_now)
        self.end.exchange.post(
            ApprovalAnswer(approval_id=approval_id, digest=question.digest, approved=approved)
        )

    def _questions(self) -> dict[str, ApprovalRequest]:
        saved = self._database.notes.load("questions") or {}
        found = {key: ApprovalRequest.model_validate_json(text) for key, text in saved.items()}
        return {key: asked for key, asked in found.items() if asked.expires_at > self._now()}

    def _keep(self, questions: dict[str, ApprovalRequest]) -> None:
        texts = {key: question.model_dump_json() for key, question in questions.items()}
        self._database.notes.save("questions", texts)

    # ── The routes ──

    async def meet(self, config: Config, folder: Path, wait: float) -> None:
        """Bring the messages across. A task may need the PC for longer, at most `wait` seconds."""
        relay: Relay | None = None
        if config.relay:
            boxes = GitBoxes(folder / "relay.git", config.relay, config.my_box, config.their_box)
            relay = Relay(self.end, boxes, now=self._now)
        await self._round(relay)
        if await self._talk(config, relay, wait):
            await self._round(relay)
            self.pc = "connected"

    async def _round(self, relay: Relay | None) -> None:
        if relay is None:
            return
        try:
            await relay.round()
            await self.end.runner.rest()  # a request that just arrived may be answered already
            await relay.round()
            self.pc = "relay"
        except (OSError, Mismatch) as err:
            self.problems.append(f"中繼站：{err}")

    async def _talk(self, config: Config, relay: Relay | None, wait: float) -> bool:
        box = relay.theirs if relay else None
        address = config.pc or (box.direct if box else None)
        gate = Gate(box.gate, config.proxy) if box and box.gate else None
        needed = bool(self.end.requests.open())
        if address is None or (not needed and not self.end.exchange.waiting()):
            return False
        if (
            gate
            and needed
            and await gate.state() == "asleep"
            and await gate.wake() not in ("ready", "awake")  # awake: v2 may use another port
        ):
            self.problems.append("電腦叫不醒")
            return False
        try:
            async with dial(self.end, address, config.proxy) as talk:
                await self._until_done(talk, wait)
        except (OSError, Mismatch) as err:
            self.problems.append(str(err))
            return False
        return True

    async def _until_done(self, talk: asyncio.Task[None], wait: float) -> None:
        """Raises what ended the conversation too early, for example another version."""
        end = asyncio.get_running_loop().time() + wait
        while asyncio.get_running_loop().time() < end:
            await asyncio.wait({talk}, timeout=0.2)
            if talk.done():
                return await talk
            if not self.end.requests.open() and not self.end.exchange.waiting():
                return

    # ── The report ──

    def report(self) -> dict[str, Any]:
        presence = self.end.initiative.place
        return {
            "pc": self.pc,
            "user_at_pc": presence,
            "ended": [_told(task) for task in self._ended],
            "running": [_told(task) for task in self._database.tasks.open()],
            "read_calendar": [
                {"start": start.isoformat(), "end": end.isoformat()}
                for start, end in self._calendar.wanted
            ],
            "questions": [
                {"id": q.approval_id, "action": q.action, "target": q.target,
                 "until": q.expires_at.isoformat()}
                for q in self._questions().values()
            ],
            "records": [
                {"id": r.record_id, "kind": r.kind, "text": r.text,
                 "due": r.due.isoformat() if r.due else None}
                for r in self.end.records.live()
            ],
            "problems": self.problems,
        }  # fmt: skip


def _told(task: Task) -> dict[str, Any]:
    skill = CATALOG.get(task.skill_id)
    what = skill.describe(skill.inputs.model_validate(task.inputs)) if skill else task.skill_id
    row = {"id": task.task_id, "from": task.requester, "what": what, "state": task.state}
    more = {"note": task.note, "reason": task.reason, "output": task.output}
    return {**row, **{key: value for key, value in more.items() if value}}


# ── The program ──


def _now() -> datetime:
    return datetime.now(UTC)


def _moment(text: str) -> datetime:
    at = datetime.fromisoformat(text)
    if at.tzinfo is None:
        raise ValueError("needs a time zone, for example 2026-12-25T10:00+08:00")
    return at


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="partnerai.muse", description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="the Skill's own folder")
    parser.add_argument("--wait", type=float, default=60, help="seconds for a task on the PC")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="only bring messages across")
    play = commands.add_parser("play", help="let the PC play a game")
    play.add_argument("--rounds", type=int, default=1)
    say = commands.add_parser("say", help="the character on the PC says this line")
    say.add_argument("text")
    say.add_argument("--topic", default="muse")
    note = commands.add_parser("note", help="add a record")
    note.add_argument("kind", choices=["todo", "milestone", "rule", "follow_up", "fact"])
    note.add_argument("text")
    note.add_argument("--due", type=_moment)
    note.add_argument("--agreed", action="store_true", help="the user agreed to share it")
    change = commands.add_parser("change", help="correct a to-do, a rule or a follow-up")
    change.add_argument("id")
    change.add_argument("text")
    change.add_argument("--due", type=_moment)
    change.add_argument("--agreed", action="store_true", help="the user agreed to share it")
    drop = commands.add_parser("drop", help="remove a record on both sides")
    drop.add_argument("id")
    answer = commands.add_parser("answer", help="the user's answer to a question")
    answer.add_argument("id")
    answer.add_argument("verdict", choices=["yes", "no"])
    calendar = commands.add_parser("calendar", help="hand in what the calendar tool returned")
    calendar.add_argument("file", type=Path)
    return parser


async def carry_out(muse: Muse, args: argparse.Namespace) -> None:
    match args.command:
        case "play":
            muse.end.requests.start("game.play", GameInputs(rounds=args.rounds))
        case "say":
            muse.end.requests.start("companion.say", SayInputs(text=args.text, topic=args.topic))
        case "note":
            kind: RecordKind = args.kind
            await muse.end.records.add(kind, args.text, args.due)
        case "change":
            await muse.end.records.correct(args.id, args.text, args.due)
        case "drop":
            muse.end.records.withdraw(args.id)
        case "answer":
            muse.answer(args.id, args.verdict == "yes")


async def call(args: argparse.Namespace) -> dict[str, Any]:
    config = Config.read(args.data)
    reading = None
    if args.command == "calendar":
        reading = Reading.model_validate_json(args.file.read_text(encoding="utf-8"))
    database = Database(args.data / "muse.db")
    muse = Muse(
        database,
        HandedIn(reading),
        now=_now,
        new_id=lambda: secrets.token_hex(8),
        agreed=getattr(args, "agreed", False),
    )
    try:
        await muse.end.start()
        await carry_out(muse, args)
        await muse.meet(config, args.data, args.wait)
        return muse.report()
    finally:
        await muse.end.close()
        database.close()


def main() -> int:
    args = arguments().parse_args()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        report = asyncio.run(call(args))
    except KeyError as err:
        report = {"problems": [f"找不到這筆紀錄：{err.args[0]}"]}
    except (ValidationError, tomllib.TOMLDecodeError, ValueError) as err:
        report = {"problems": [complaint(err)]}
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
