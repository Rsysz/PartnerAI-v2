"""MUSE's side: every call is a new program, and only the files stay."""

import asyncio
import json
import re
import socket
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone

import pytest

from partnerai.adapters.database import Database
from partnerai.adapters.direct import DirectServer
from partnerai.adapters.relay import GitBoxes, Relay
from partnerai.core.approvals import seal
from partnerai.core.contracts import (
    PROTOCOL,
    ApprovalAnswer,
    ApprovalRequest,
    Envelope,
    Presence,
    dump,
)
from partnerai.core.observing import Seen
from partnerai.muse import HandedIn, Muse, Reading, arguments, call
from partnerai.skills.calendar import CalendarInputs, Event
from tests.bench import Side
from tests.support import settle, until
from tests.test_app import Desk
from tests.test_routes import remote  # noqa: F401


class Phone:
    """The user's phone: the agent there calls the program again and again."""

    def __init__(self, clock, folder):
        self.clock, self.folder = clock, folder
        self.numbers = iter(range(1, 1000))

    @asynccontextmanager
    async def call(self, reading=None, agreed=False):
        database = Database(self.folder / "muse.db")
        muse = Muse(
            database, HandedIn(reading), now=self.clock, agreed=agreed,
            zone=timezone(timedelta(hours=8)), new_id=lambda: f"m-{next(self.numbers)}",
        )  # fmt: skip
        await muse.end.start()
        try:
            yield muse
        finally:
            await muse.close()
            database.close()


async def meet(pc: Side, muse: Muse) -> None:
    for _ in range(4):
        for a, b in ((pc.end, muse.end), (muse.end, pc.end)):
            for envelope in a.exchange.waiting():
                if b.exchange.take(Envelope.model_validate_json(dump(envelope))):
                    a.exchange.confirmed(envelope.message_id)
        await settle()


@pytest.fixture
def phone(clock, tmp_path):
    return Phone(clock, tmp_path)


async def test_the_calendar_is_read_by_the_agent_between_two_calls(sides, phone, clock):
    pc = sides[0]
    day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    async with phone.call() as muse:
        await meet(pc, muse)
        (wanted,) = muse.report()["read_calendar"]
        assert datetime.fromisoformat(wanted["start"]) == day.start
        assert pc.db.tasks.open()[0].state == "waiting", "the PC knows that it takes longer"
    short = Reading(start=day.start, end=day.start + timedelta(hours=1))
    async with phone.call(short) as muse:
        await settle()
        assert len(muse.report()["read_calendar"]) == 1, "this reading covers too little"
    events = (Event(title="週會", start=clock() + timedelta(hours=2)),)
    async with phone.call(Reading(start=day.start, end=day.end, events=events)) as muse:
        await meet(pc, muse)
        assert muse.report()["ended"][0]["state"] == "completed"
    assert pc.finished[-1].output["events"][0]["title"] == "週會"


async def test_a_refused_calendar_is_a_reason(sides, phone, clock):
    pc = sides[0]
    day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    async with phone.call(Reading(start=day.start, end=day.end, denied=True)) as muse:
        await meet(pc, muse)
    assert [(t.state, t.reason) for t in pc.finished] == [("failed", "calendar_denied")]


async def test_a_postponed_task_ends_when_it_is_cancelled(sides, phone, clock):
    pc = sides[0]
    day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
    task = pc.end.requests.start("calendar.lookup", day)
    async with phone.call() as muse:
        await meet(pc, muse)
        pc.end.requests.control(task, "cancel")
        await meet(pc, muse)
    assert [(t.state, t.reason) for t in pc.finished] == [("cancelled", "cancelled")]


async def test_a_question_waits_for_the_next_call(sides, phone, clock):
    pc = sides[0]
    ends = clock() + timedelta(minutes=10)
    parts = ("q-1", "muse", "game.play", "在電腦上玩 1 局遊戲", ends)
    question = ApprovalRequest(
        approval_id="q-1", asked_by="muse", action=parts[2], target=parts[3],
        digest=seal(*parts), expires_at=ends,
    )  # fmt: skip
    pc.end.exchange.post(question)
    async with phone.call() as muse:
        await meet(pc, muse)
        assert muse.report()["questions"][0]["target"] == "在電腦上玩 1 局遊戲"
    async with phone.call() as muse:
        muse.answer("q-1", True)
        muse.answer("q-1", True)
        await meet(pc, muse)
        assert muse.report()["questions"] == [] and len(muse.problems) == 1
    (answer,) = [q for q in pc.questions if isinstance(q, ApprovalAnswer)]
    assert answer.approved and answer.digest == question.digest
    pc.end.exchange.post(question.model_copy(update={"approval_id": "q-2"}))
    async with phone.call() as muse:
        await meet(pc, muse)
        await asyncio.sleep(601)
        assert muse.report()["questions"] == [], "an old question is not asked any more"


async def test_a_fact_crosses_only_after_the_user_agreed(sides, phone):
    pc = sides[0]
    async with phone.call() as muse:
        await muse.end.records.add("fact", "他對蝦過敏")
        await muse.end.records.add("todo", "買蛋糕")
        await meet(pc, muse)
    async with phone.call(agreed=True) as muse:
        await muse.end.records.add("fact", "他不吃香菜")
        await meet(pc, muse)
        assert len(muse.report()["records"]) == 3
    assert {r.text for r in pc.end.records.live()} == {"買蛋糕", "他不吃香菜"}


async def test_a_to_do_is_brought_up_once_on_its_day(sides, phone, clock):
    """On the day where he lives. For the clock of MUSE's computer it is still yesterday."""
    pc = sides[0]
    evening = clock().replace(hour=15, minute=30)  # 23:30 where he lives
    await pc.end.records.add("todo", "面試", evening + timedelta(hours=9))
    await pc.end.records.add("todo", "買蛋糕")
    await asyncio.sleep((evening - clock()).total_seconds() % 86400)
    async with phone.call() as muse:
        await meet(pc, muse)
        assert muse.report()["due"] == []
    await asyncio.sleep(3600)
    async with phone.call() as muse:
        (due,) = muse.report()["due"]
        assert due["text"] == "面試"
        muse.told(due["id"])
        await meet(pc, muse)
    assert pc.end.initiative.already(due["id"], timedelta(hours=6), over_there=True)
    async with phone.call() as muse:
        assert muse.report()["due"] == [], "the next call still knows it"


async def test_the_next_call_still_knows_where_he_is(sides, phone, clock):
    pc = sides[0]
    pc.end.exchange.post(Presence(place="full", since=clock(), seen_at=clock()))
    async with phone.call() as muse:
        await meet(pc, muse)
    async with phone.call() as muse:
        assert muse.report()["user_at_pc"] == "full"
    await asyncio.sleep(13 * 60)
    async with phone.call() as muse:
        assert muse.report()["user_at_pc"] is None


# ── Both real programs ──


def real_now() -> datetime:
    return datetime.now(UTC)


@pytest.fixture
def boxes(remote, tmp_path):  # noqa: F811
    """The PC's way to the repository."""
    return GitBoxes(tmp_path / "pc.git", str(remote), "box-pc", "box-muse")


@pytest.fixture
def program(remote, tmp_path):  # noqa: F811
    """`python -m partnerai.muse`, called by the agent on the phone."""
    folder = tmp_path / "phone"
    folder.mkdir()
    relay = f"relay = '{remote.as_posix()}'"

    async def run(*words, config=relay):
        (folder / "config.toml").write_text(config, encoding="utf-8")
        args = arguments().parse_args(["--data", str(folder), "--wait", "5", *words])
        return json.loads(json.dumps(await call(args)))

    return run


@asynccontextmanager
async def listening(end, port=0, *, allowed=None, met=lambda: None, notice=lambda text: None):
    """The PC's direct route, without Tailscale."""

    async def loopback():
        return "127.0.0.1"

    async def anybody(caller):
        return True

    server = DirectServer(
        end, address=loopback, port=port, allowed=allowed or anybody, met=met, notice=notice
    )
    work = asyncio.create_task(server.run())
    try:
        await until(lambda: server.open_at)
        yield server.open_at
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)


@pytest.mark.integration
async def test_the_private_network_is_enough(program, tmp_path):
    """Without a relay the PC's messages wait on the PC until MUSE's schedule comes by."""
    pc = Side("pc", real_now, tmp_path)
    day = CalendarInputs(start=real_now(), end=real_now() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    async with listening(pc.end) as address:
        config = f"pc = '{address}'"
        first = await program("sync", config=config)
        (wanted,) = first["read_calendar"]
        event = {"title": "週會", "start": wanted["start"]}
        entries = tmp_path / "entries.json"
        entries.write_text(json.dumps({**wanted, "events": [event]}), encoding="utf-8")
        last = await program("calendar", str(entries), config=config)
    assert [first["pc"], last["pc"]] == ["connected"] * 2
    assert first["problems"] == last["problems"] == []
    assert pc.finished[-1].output["events"][0]["title"] == "週會"
    report = await program("sync", config=config)
    assert (report["pc"], report["problems"]) == ("offline", []), "a PC that is off is no problem"
    pc.db.close()


@pytest.mark.integration
async def test_a_question_for_the_phone_comes_back_at_once(program, tmp_path):
    """Nobody is at the PC, so the agent has to ask. It must not wait for its own answer."""
    desk = Desk(real_now, tmp_path)
    desk.seen = Seen("code.exe", "", timedelta(minutes=6), False)
    async with desk.running(), listening(desk.agent.end) as address:
        async with asyncio.timeout(20):
            first = await program("--wait", "60", "play", config=f"pc = '{address}'")
        (question,) = first["questions"]
        assert question["target"] == "在電腦上玩 1 局遊戲" and first["ended"] == []
        last = await program("answer", question["id"], "yes", config=f"pc = '{address}'")
    assert [t["state"] for t in last["ended"]] == ["completed"] and last["questions"] == []


@pytest.mark.integration
async def test_the_way_leads_through_muses_own_proxy(program, tmp_path, monkeypatch):
    asked = []

    async def pipe(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
        writer.close()

    async def proxy(reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        method, target, _ = head.split(maxsplit=2)
        asked.append((method, target))
        far_reader, far_writer = await asyncio.open_connection(*target.split(":"))
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        await asyncio.gather(pipe(reader, far_writer), pipe(far_reader, writer))

    pc = Side("pc", real_now, tmp_path)
    async with (
        await asyncio.start_server(proxy, "127.0.0.1", 0) as server,
        listening(pc.end) as address,
    ):
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        report = await program("play", config=f"pc = '{address}'\nproxy_port = {port}")
    assert report["problems"] == [] and [t["state"] for t in report["ended"]] == ["completed"]
    assert asked == [("CONNECT", address)]
    pc.db.close()


@pytest.mark.integration
async def test_a_game_from_the_phone_over_the_relay(boxes, program, tmp_path):
    async def phone(*words):
        report = await program(*words)
        assert report["problems"] == []
        return report

    desk = Desk(real_now, tmp_path)
    async with desk.running() as screen:
        station = Relay(desk.agent.end, boxes, now=desk.clock)
        first = await phone("play", "--rounds", "1")
        assert [t["state"] for t in first["running"]] == ["queued"] and first["pc"] == "relay"
        await station.round()
        await until(lambda: screen.of("ApprovalRequest"))
        desk.answer(screen.of("ApprovalRequest")[0])
        await until(lambda: desk.database.tasks.open() == [])
        await station.round()
        last = await phone("sync")
        assert last["ended"][0]["output"]["game"] == "井字棋" and last["running"] == []
        await phone("note", "todo", "買蛋糕", "--due", "2026-12-25T10:00+08:00")
        await station.round()
        assert [r.text for r in desk.agent.end.records.live()] == ["買蛋糕"]


class Mac:
    """The always-on Mac. It answers like v1's gate.py and notes what it was asked."""

    def __init__(self, wake):
        self.asked, self._wake = [], wake

    async def serve(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        length = re.search(r"content-length: (\d+)", head.lower())
        await reader.readexactly(int(length[1]) if length else 0)
        method, path, _ = head.split(maxsplit=2)
        self.asked.append((method, path))
        state = await self._wake() if path == "/wake" else "asleep"
        body = json.dumps({"state": state, "text": "", "direct": None}).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        await writer.drain()
        writer.close()


@pytest.mark.integration
@pytest.mark.parametrize("seen", ["ready", "awake"])
async def test_the_mac_wakes_the_pc_and_the_game_runs_once(boxes, program, tmp_path, seen):
    """The PC stays asleep the first time and comes up the second time. The Mac may look at
    another port and only see that the PC is on. Then the address in the relay still counts."""
    pc = Side("pc", real_now, tmp_path)
    asleep = True
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async with AsyncExitStack() as awake:

        async def wake():
            if asleep:
                return "asleep"
            await awake.enter_async_context(listening(pc.end, port))
            return seen

        mac = Mac(wake)
        async with await asyncio.start_server(mac.serve, "127.0.0.1", 0) as server:
            gate = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
            await Relay(
                pc.end, boxes, now=real_now, direct=lambda: f"127.0.0.1:{port}", gate=gate
            ).round()
            first = await program("play")
            assert "電腦叫不醒" in first["problems"][0] and first["pc"] == "relay"
            assert [t["state"] for t in first["running"]] == ["queued"] and pc.finished == []
            asleep = False
            last = await program("sync")
    assert last["problems"] == [] and last["pc"] == "connected"
    assert [t["state"] for t in last["ended"]] == ["completed"] and last["running"] == []
    assert len(pc.finished) == 1 and mac.asked == [("GET", "/pc"), ("POST", "/wake")] * 2
    pc.db.close()


@pytest.mark.integration
async def test_a_schedule_lets_the_pc_sleep(program):
    async def wake():
        raise AssertionError("nothing here is worth waking it")

    mac = Mac(wake)
    async with await asyncio.start_server(mac.serve, "127.0.0.1", 0) as server:
        gate = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
        report = await program("note", "todo", "買蛋糕", config=f"pc = 'pc:1'\ngate = '{gate}'")
    assert (report["pc"], report["problems"]) == ("offline", [])
    assert mac.asked == [("GET", "/pc")]


@pytest.mark.integration
async def test_a_newer_program_on_the_pc_is_said(program, tmp_path):
    pc = Side("pc", real_now, tmp_path)
    hello = pc.end.hello().model_copy(update={"protocol": PROTOCOL + 1})
    pc.end.hello = lambda: hello
    async with listening(pc.end) as address:
        report = await program("play", config=f"pc = '{address}'")
    assert report["pc"] == "offline" and "版本不同" in report["problems"][0]
    assert [t["state"] for t in report["running"]] == ["queued"] and pc.asked == []
    report = await program("sync", config=f"pc = '{address}'")
    assert report["pc"] == "offline" and report["problems"][0].startswith("直連不通")
    pc.db.close()
