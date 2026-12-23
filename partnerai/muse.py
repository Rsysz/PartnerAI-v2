"""MUSE's entry point. Nothing stays on there, so the MUSE agent calls this program.

Every call reads what waits, does what it can and prints one JSON report for the agent:
`python -m partnerai.muse --data FOLDER sync`
"""

import argparse
import asyncio
import json
import logging
import os
import secrets
import sys
import tomllib
import urllib.parse
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

from .adapters.database import Database
from .adapters.direct import Offline, dial
from .adapters.gate import Gate
from .adapters.relay import GitBoxes, Relay
from .core.contracts import (
    ApprovalAnswer,
    ApprovalRequest,
    Id,
    Presence,
    RecordKind,
    Side,
    Spoke,
    complaint,
    dump,
)
from .core.endpoint import Endpoint, Mismatch
from .core.records import Record
from .core.tasks import Postponed, Refused, Task, Verdict
from .skills import CATALOG
from .skills.calendar import CalendarWorker, Denied, Event
from .skills.companion import SayInputs
from .skills.condition import StatusInputs
from .skills.game import GameInputs
from .skills.opening import OpenInputs
from .skills.sound import ACTIONS, STEP, MediaInputs, VolumeInputs

log = logging.getLogger(__name__)

PROFILE = Path(__file__).resolve().parent.parent / "character/profile.json"
QUIET = 2.0
"""Seconds without another message until the PC has told everything."""
ONCE = timedelta(hours=20)
"""A to-do that somebody mentioned rests until the next day."""


def _address(value: str) -> str:
    if not 1 <= int(value.rpartition(":")[2]) <= 65535:
        raise ValueError("port out of range")
    return value


Address = Annotated[str, Field(pattern=r"^[\w.-]+:[0-9]+$"), AfterValidator(_address)]
HEARD: TypeAdapter[Spoke | Presence] = TypeAdapter(Spoke | Presence)


class Config(BaseModel):
    """`config.toml` in the Skill's own folder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pc: Address | None = None
    """The PC in Tailscale. If there is a relay, the PC's box tells its address too."""
    gate: Address | None = None
    """The Mac that can wake the PC. Also in the PC's box."""
    proxy_port: int | None = Field(default=None, ge=1, le=65535, strict=True)
    """MUSE's web proxy leads into the private network too, but on this port (v1)."""
    relay: str | None = None
    """Only if messages shall also wait somewhere while the two are never on together."""
    my_box: str = "box-muse"
    their_box: str = "box-pc"

    @classmethod
    def read(cls, folder: Path) -> "Config":
        file = folder / "config.toml"
        return cls.model_validate(
            tomllib.loads(file.read_text(encoding="utf-8-sig")) if file.exists() else {}
        )

    def way_out(self) -> str | None:
        proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
        if self.proxy_port is None or not proxy:
            return None
        parts = urllib.parse.urlsplit(proxy)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("expected an HTTP proxy")
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ValueError("unexpected proxy path")
        host = parts.netloc.rsplit(":", 1)[0] if parts.port is not None else parts.netloc
        return parts._replace(netloc=f"{host}:{self.proxy_port}").geturl()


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
        zone: tzinfo = UTC,
        agreed: bool = False,
    ) -> None:
        """`zone` is where the user lives. `agreed` means that they just said in the chat that
        this record may be shared."""
        self._now = now
        self._zone = zone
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
        for line in (database.notes.load("initiative") or {}).get("known", ()):
            self.end.initiative.heard(HEARD.validate_json(line))

    async def close(self) -> None:
        known = [dump(message) for message in self.end.initiative.known()]
        self._database.notes.save("initiative", {"known": known})
        await self.end.close()

    def told(self, topic: str) -> None:
        """The agent just brought this up, so the PC does not repeat it."""
        self.end.exchange.post(self.end.initiative.spoke(topic))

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
        mac = config.gate or (box.gate if box else None)
        needed = bool(self.end.requests.open())
        sending = needed or bool(self.end.exchange.waiting())
        if address is None and relay is None:
            self.problems.append("還不知道電腦在哪裡，請在 data/config.toml 填 pc")
        if address is None or (self.pc == "relay" and not sending):
            return False
        try:
            proxy = config.way_out()
        except ValueError:
            self.problems.append("代理位址有誤，請檢查 HTTP_PROXY 的格式和連接埠")
            return False
        if config.proxy_port is not None and not proxy:
            self.problems.append("找不到代理，請確認 MUSE 有設定 HTTP_PROXY 或 http_proxy")
            return False
        gate = Gate(mac, proxy) if mac else None
        state = await gate.state() if gate else None
        if gate and state is None:
            self.problems.append("連不上 Mac，請檢查代理、gate 的位址，以及 Mac 准不准這台裝置")
        if gate and state == "asleep":
            if not needed:
                return False  # nothing here is worth waking it, and it has the rest for later
            if await gate.wake() not in ("ready", "awake"):  # awake: v2 may use another port
                self.problems.append("電腦叫不醒，請確認電腦的電源和 Mac")
                return False
        try:
            async with dial(self.end, address, proxy) as talk:
                await self._until_done(talk, wait)
        except (OSError, Mismatch) as err:
            if needed or state == "ready" or not isinstance(err, Offline):
                self.problems.append(str(err))
            return False
        return True

    async def _until_done(self, talk: asyncio.Task[None], wait: float) -> None:
        """Until both have told everything. Raises what ended the conversation too early."""
        time = asyncio.get_running_loop().time
        end, exchange = time() + wait, self.end.exchange
        arrivals, last = exchange.arrivals, time()
        while time() < end:
            await asyncio.wait({talk}, timeout=0.2)
            if talk.done():
                await talk
                raise ConnectionAbortedError  # Even a clean close here cut the exchange short.
            # A question has to reach the user first. The next call brings the answer.
            busy = self.end.requests.open() and not self._questions()
            if exchange.arrivals != arrivals or busy or exchange.waiting():
                arrivals, last = exchange.arrivals, time()
            elif time() - last >= QUIET:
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
            "due": [_noted(record) for record in self._due()],
            "records": [_noted(record) for record in self.end.records.live()],
            "problems": self.problems,
        }  # fmt: skip

    def _due(self) -> list[Record]:
        """What is due today or late, and what nobody has mentioned yet today."""
        today = self._now().astimezone(self._zone).date()
        return [
            r
            for r in self.end.records.live("todo", "follow_up")
            if r.due
            and r.due.astimezone(self._zone).date() <= today
            and not self.end.initiative.already(r.record_id, ONCE)
        ]


def _noted(record: Record) -> dict[str, Any]:
    due = record.due.isoformat() if record.due else None
    return {"id": record.record_id, "kind": record.kind, "text": record.text, "due": due}


def _told(task: Task) -> dict[str, Any]:
    skill = CATALOG.get(task.skill_id)
    what = skill.describe(skill.inputs.model_validate(task.inputs)) if skill else task.skill_id
    row = {"id": task.task_id, "from": task.requester, "what": what, "state": task.state}
    more = {"note": task.note, "reason": task.reason, "output": task.output}
    return {**row, **{key: value for key, value in more.items() if value}}


# ── The program ──


def _now() -> datetime:
    return datetime.now(UTC)


def _zone() -> tzinfo:
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    return timezone(timedelta(hours=profile["utc_offset"]))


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
    launch = commands.add_parser("open", help="open a program, folder or site on the PC")
    launch.add_argument("name")
    search = commands.add_parser("search", help="search the web on the PC")
    search.add_argument("words")
    search.add_argument("--on", choices=["google", "youtube"], default="google")
    volume = commands.add_parser("volume", help="adjust the PC's volume")
    volume.add_argument("level", metavar="N|up|down|mute|unmute")
    media = commands.add_parser("media", help="ask or control the PC's player")
    media.add_argument("action", choices=list(ACTIONS))
    commands.add_parser("status", help="ask about the PC's current state")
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
    told = commands.add_parser("told", help="you just brought this up on your own")
    told.add_argument("topic", type=TypeAdapter(Id).validate_python, help="a record's ID or a word")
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
        case "open":
            muse.end.requests.start("pc.open", OpenInputs(name=args.name))
        case "search":
            muse.end.requests.start("pc.open", OpenInputs(name=args.words, on=args.on))
        case "volume":
            if args.level in ("up", "down"):
                volume = VolumeInputs(action=args.level, amount=STEP)
            elif args.level in ("mute", "unmute"):
                volume = VolumeInputs(action=args.level)
            else:
                volume = VolumeInputs(action="set", amount=int(args.level))
            muse.end.requests.start("pc.volume", volume)
        case "media":
            muse.end.requests.start("pc.media", MediaInputs(action=args.action))
        case "status":
            muse.end.requests.start("pc.status", StatusInputs())
        case "say":
            muse.end.requests.start("companion.say", SayInputs(text=args.text, topic=args.topic))
        case "note":
            kind: RecordKind = args.kind
            await muse.end.records.add(kind, args.text, args.due)
        case "change":
            await muse.end.records.correct(args.id, args.text, args.due)
        case "drop":
            muse.end.records.withdraw(args.id)
        case "told":
            muse.told(args.topic)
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
        zone=_zone(),
        agreed=getattr(args, "agreed", False),
    )
    try:
        await muse.end.start()
        await carry_out(muse, args)
        await muse.meet(config, args.data, args.wait)
        return muse.report()
    finally:
        await muse.close()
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
