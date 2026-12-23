"""T1 and T2: a dropped connection, a side that sleeps, and somebody else's box."""

import asyncio
import contextlib
import subprocess
from datetime import UTC, datetime, timedelta

import pytest

from partnerai.adapters import tailscale
from partnerai.adapters.direct import DirectServer, converse, dial
from partnerai.adapters.gate import Gate
from partnerai.adapters.relay import GitBoxes, Relay, RelayError
from partnerai.core.contracts import PROTOCOL
from partnerai.core.endpoint import Mismatch
from partnerai.skills.calendar import CalendarInputs
from partnerai.skills.game import GameInputs
from tests.bench import Side
from tests.support import settle, until

# ── T1 with a simulated connection ──


class Wire:
    """One end of a connection in memory."""

    def __init__(self):
        self.arrived: asyncio.Queue = asyncio.Queue()
        self.far: Wire
        self.log = []

    async def send(self, text):
        self.log.append(text)
        self.far.arrived.put_nowait(text)

    async def recv(self):
        return await self.arrived.get()

    async def __aiter__(self):
        while (text := await self.arrived.get()) is not None:
            yield text


@contextlib.asynccontextmanager
async def connected(a, b):
    left, right = Wire(), Wire()
    left.far, right.far = right, left
    talks = [asyncio.create_task(converse(end, wire)) for end, wire in ((a, left), (b, right))]
    try:
        yield left, right
    finally:
        for wire in (left, right):
            wire.arrived.put_nowait(None)
        await asyncio.gather(*talks, return_exceptions=True)


async def test_a_dropped_connection_loses_nothing(sides):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs(rounds=2))
    async with connected(pc.end, muse.end) as (to_muse, _):
        await asyncio.sleep(0.001)
        to_muse.far = Wire()  # the PC still sends, but nothing arrives any more
        await settle()
    assert pc.db.tasks.open() == [] and muse.finished == []
    async with connected(pc.end, muse.end):
        await settle()
    assert [t.state for t in muse.finished] == ["completed"] and len(pc.asked) == 1
    assert pc.end.exchange.waiting() == [] and muse.end.exchange.waiting() == []


async def test_requests_cross_in_both_directions_at_the_same_time(sides, clock):
    pc, muse = sides
    async with connected(pc.end, muse.end):
        await settle()
        muse.end.requests.start("game.play", GameInputs(rounds=3))
        day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
        for _ in range(3):
            pc.end.requests.start("calendar.lookup", day)
        await asyncio.sleep(1)
    assert len(muse.finished) == 4 and len(pc.finished) == 4


async def test_another_version_ends_the_conversation(sides):
    pc, muse = sides
    hello = muse.end.hello().model_copy(update={"protocol": PROTOCOL + 1})
    muse.end.hello = lambda: hello
    wire = Wire()
    wire.far = Wire()
    wire.arrived.put_nowait(hello.model_dump_json())
    with pytest.raises(Mismatch):
        await converse(pc.end, wire)
    wire.arrived.put_nowait('{"type":"Hello","unknown":1}')
    with pytest.raises(Mismatch):
        await converse(pc.end, wire)


async def test_she_says_once_why_muse_cannot_connect_and_gives_tailscale_time_to_start(sides):
    pc, _ = sides
    host = None

    async def address():
        return host

    async def busy(address):
        raise OSError("port in use")

    server = DirectServer(
        pc.end, address=address, port=8713, allowed=None, notice=pc.notices.append
    )
    server._listen = busy
    work = asyncio.create_task(server.run())
    try:
        await asyncio.sleep(50)
        assert pc.notices == []
        await asyncio.sleep(300)
        assert len(pc.notices) == 1 and "Tailscale" in pc.notices[0]
        host = "127.0.0.1"
        await asyncio.sleep(300)
        assert len(pc.notices) == 2 and "8713" in pc.notices[-1]
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)


# ── T2 with simulated boxes ──


class Shelf:
    """Both branches in memory."""

    def __init__(self):
        self.boxes = {}
        self.writes = 0
        self.broken = False

    def at(self, mine, theirs):
        shelf, seen = self, []

        class Boxes:
            async def own(self):
                return shelf.boxes.get(mine)

            async def read(self):
                if shelf.broken:
                    raise RelayError("沒有網路")
                text = shelf.boxes.get(theirs)
                if text is None or text in seen[-1:]:
                    return None
                seen.append(text)
                return text

            async def write(self, text):
                shelf.boxes[mine] = text
                shelf.writes += 1

        return Boxes()


def relay(side: Side, shelf: Shelf, **options) -> Relay:
    return Relay(
        side.end, shelf.at(side.side, side.end.other), now=side.clock,
        notice=side.notices.append, **options,
    )  # fmt: skip


async def test_incompatible_boxes_cannot_start_work_or_confirm_delivery(sides):
    pc, muse = sides
    shelf = Shelf()
    await pc.end.records.add("todo", "買蛋糕")
    station = relay(pc, shelf)
    await station.round()
    muse.end.requests.start("game.play", GameInputs())
    newer = muse.end.hello().model_copy(update={"protocol": PROTOCOL + 1})
    muse.end.hello = lambda: newer
    await relay(muse, shelf).round()
    with pytest.raises(Mismatch):
        await station.round()
    await settle()
    assert pc.asked == [] and pc.end.exchange.waiting()


async def test_the_task_runs_once_even_if_the_pc_starts_twice(sides):
    pc, muse = sides
    shelf = Shelf()
    muse.end.requests.start("game.play", GameInputs())
    await relay(muse, shelf).round()
    for _ in range(2):
        await pc.restart()
        station = relay(pc, shelf)
        await station.round()
        await settle()
        await station.round()
    await relay(muse, shelf).round()
    assert len(pc.asked) == 1 and [t.state for t in muse.finished] == ["completed"]


async def test_boxes_are_only_written_when_something_changed(sides):
    pc, muse = sides
    shelf = Shelf()
    stations = relay(pc, shelf), relay(muse, shelf)
    await muse.end.records.add("todo", "買蛋糕")
    for _ in range(10):
        for station in stations:
            await station.round()
            await asyncio.sleep(1)
    writes = shelf.writes
    for _ in range(10):
        for station in stations:
            await station.round()
    assert shelf.writes == writes <= 6
    assert pc.end.records.live("todo")[0].text == "買蛋糕"
    assert '"envelopes":[],"acks":[]' in shelf.boxes["muse"], "nothing stays behind"
    assert '"envelopes":[],"acks":[]' in shelf.boxes["pc"]


async def test_a_restarted_side_does_not_write_the_same_box_again(sides):
    pc, _ = sides
    shelf = Shelf()
    await relay(pc, shelf).round()
    await relay(pc, shelf).round()
    assert shelf.writes == 1


async def test_a_failing_network_is_said_once_and_tried_again(sides, clock):
    pc, muse = sides
    shelf = Shelf()
    shelf.broken = True
    work = asyncio.create_task(relay(pc, shelf, every=30).run())
    await asyncio.sleep(600)
    assert pc.notices == ["中繼站：沒有網路"]
    shelf.broken = False
    await asyncio.sleep(900)
    await muse.end.records.add("todo", "買蛋糕")
    await relay(muse, shelf).round()
    await asyncio.sleep(31)
    assert pc.end.records.live("todo") != []
    before = shelf.writes
    await pc.end.records.add("todo", "倒垃圾")
    await asyncio.sleep(4)
    assert shelf.writes == before + 1, "news leaves at once, not after the next look"
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


# ── Real sockets and real git ──


def real_now() -> datetime:
    return datetime.now(UTC)


@contextlib.asynccontextmanager
async def closed_door():
    """An address that hangs up at once. A closed port would take two seconds on Windows."""
    server = await asyncio.start_server(lambda _, writer: writer.close(), "127.0.0.1", 0)
    async with server:
        yield f"127.0.0.1:{server.sockets[0].getsockname()[1]}"


@pytest.fixture
def real_sides(tmp_path):
    pc, muse = Side("pc", real_now, tmp_path), Side("muse", real_now, tmp_path)
    yield pc, muse
    pc.db.close()
    muse.db.close()


@pytest.mark.integration
async def test_real_websocket(real_sides):
    pc, muse = real_sides
    callers = []

    async def loopback():
        return "127.0.0.1"

    async def allowed(address):
        callers.append(address)
        return len(callers) > 1

    server = DirectServer(pc.end, address=loopback, port=0, allowed=allowed)
    work = asyncio.create_task(server.run())
    await until(lambda: server.open_at)
    muse.end.requests.start("game.play", GameInputs(rounds=2))
    with pytest.raises(OSError, match="muse_device"):
        async with dial(muse.end, server.open_at):
            pass
    assert pc.asked == [], "an unknown device gets nothing"
    async with dial(muse.end, server.open_at) as talk:
        await until(lambda: muse.finished)
        assert server.connections == 1 and not talk.done()
    await until(lambda: server.connections == 0)
    assert callers == ["127.0.0.1"] * 2 and muse.finished[0].state == "completed"
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)
    assert server.open_at is None
    async with closed_door() as address:
        with pytest.raises(OSError, match="直連不通"):
            async with dial(muse.end, address):
                pass


def git(folder, *args):
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, check=True)
    return done.stdout.decode()


@pytest.fixture
def remote(tmp_path):
    path = tmp_path / "remote.git"
    path.mkdir()
    git(path, "init", "--quiet", "--bare")
    return path


@pytest.mark.integration
async def test_real_git_boxes(real_sides, remote, tmp_path):
    pc, muse = real_sides

    def boxes(mine, theirs):
        return GitBoxes(tmp_path / f"{mine}.git", str(remote), f"box-{mine}", f"box-{theirs}")

    here, there = boxes("pc", "muse"), boxes("muse", "pc")
    stations = [Relay(side.end, box, now=real_now) for side, box in ((pc, here), (muse, there))]
    muse.end.requests.start("game.play", GameInputs())
    await pc.end.records.add("todo", "買蛋糕")
    for _ in range(3):
        for station in stations:
            await station.round()
            await settle()
    assert [t.state for t in muse.finished] == ["completed"]
    assert muse.end.records.live("todo")[0].text == "買蛋糕"
    assert git(remote, "ls-tree", "--name-only", "box-pc").split() == ["box.json"]
    assert git(remote, "rev-list", "--count", "box-pc").strip() == "1", "no history piles up"
    await here.write("{}")
    intruder = GitBoxes(tmp_path / "other.git", str(remote), "box-pc", "box-muse")
    await intruder.write('{"from": "somebody else"}')
    with pytest.raises(RelayError):
        await here.write("{}")


@pytest.mark.integration
async def test_the_box_of_the_old_version_is_left_alone(remote, tmp_path):
    work = tmp_path / "work"
    git(tmp_path, "clone", "--quiet", str(remote), "work")
    (work / "events.jsonl").write_text("{}", encoding="utf-8")
    git(work, "add", ".")
    git(work, "-c", "user.name=x", "-c", "user.email=x@x", "commit", "--quiet", "-m", "v1")
    git(work, "push", "--quiet", "origin", "HEAD:refs/heads/box-pc")
    before = git(remote, "rev-parse", "box-pc")
    boxes = GitBoxes(tmp_path / "new.git", str(remote), "box-pc", "box-muse")
    with pytest.raises(RelayError, match="別的內容"):
        await boxes.write("{}")
    assert git(remote, "rev-parse", "box-pc") == before and await boxes.read() is None


@pytest.mark.integration
async def test_an_address_with_a_token_never_reaches_a_message(tmp_path):
    async with closed_door() as address:
        boxes = GitBoxes(tmp_path / "x.git", f"http://secret-token@{address}/x.git", "a", "b")
        with pytest.raises(RelayError) as err:
            await boxes.read()
    assert address in str(err.value) and "secret-token" not in str(err.value)


@pytest.mark.integration
async def test_the_gate_and_tailscale_answer_or_stay_silent():
    async with closed_door() as address:
        assert await Gate(address).state() is None
    assert await tailscale.is_device("127.0.0.1", "muse") is False
