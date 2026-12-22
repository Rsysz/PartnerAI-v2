"""The whole PC side at once, with a fake desktop, a fake model and simulated time."""

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import pytest

from partnerai.adapters.database import Database
from partnerai.adapters.dialogue import Character
from partnerai.adapters.tictactoe import TicTacToe
from partnerai.app import BROKEN_SETTINGS, Agent, Config
from partnerai.core.approvals import seal
from partnerai.core.contracts import (
    ApprovalAnswer,
    ApprovalRequest,
    MemoryEvent,
    Presence,
    RigAbilities,
    Sample,
    Settings,
    Source,
    SourceGrants,
    TaskControl,
    TaskRequest,
    Touched,
    UserInput,
)
from partnerai.core.observing import Seen
from partnerai.skills import CATALOG
from tests.support import Brain

CHARACTER = Character.read(Path(__file__).parent.parent / "character")
BUILD = Source(source_id="window:7", kind="window", label="build")


class Screen:
    """The desktop program: it shows what it gets and answers with what the test sends."""

    def __init__(self):
        self.shown = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.pictures = False

    def send(self, message):
        self.shown.append(message)
        if message.type == "SampleRequest" and self.pictures:
            ids = {"observation_id": message.observation_id, "source_id": message.source_id}
            self.inbox.put_nowait(Sample(image="QUJD", **ids))

    async def messages(self):
        while (message := await self.inbox.get()) is not None:
            yield message

    def of(self, kind):
        return [m for m in self.shown if m.type == kind]

    @property
    def said(self):
        return [m.text for m in self.of("Reply") if m.final]


class Desk:
    def __init__(self, clock, folder):
        self.clock, self.folder = clock, folder
        self.brain, self.phoned = Brain(), []
        self.seen = Seen("code.exe", "home.py", timedelta(0), False)
        self.numbers = iter(range(1, 10_000))
        self.linked = True
        self.aloud = False

    def look(self):
        if isinstance(self.seen, Exception):
            broken, self.seen = self.seen, Seen("code.exe", "", timedelta(0), False)
            raise broken
        return self.seen

    def is_private(self, source):
        return False

    @asynccontextmanager
    async def running(self):
        """The program from its start to the moment the desktop hangs up."""

        async def game():
            return TicTacToe(self.folder / "game.json")

        async def phone(text):
            self.phoned.append(text)
            return True

        self.screen, self.database = Screen(), Database(self.folder / "agent.db")
        self.agent = Agent(
            self.screen, self.database, CHARACTER, [self.brain], self,
            gpu_memory=1000, connect_game=game, phone=phone, polish=lambda text: text,
            linked=self.linked, now=self.clock, new_id=lambda: f"n-{next(self.numbers)}",
        )  # fmt: skip
        work = asyncio.create_task(self.agent.run())
        allowed = {"observe": True, "speak_first": True, "speak_aloud": self.aloud}
        self.tell(Settings(**allowed, permissions=["game.control"]))
        rig = {"animations": ["wave", "nod"], "emotions": [], "outfits": ["coat"], "worn": []}
        self.tell(RigAbilities(version="v1", **rig))
        await asyncio.sleep(1)
        try:
            yield self.screen
        finally:
            self.screen.inbox.put_nowait(None)
            await work
            self.database.close()

    def tell(self, message):
        self.screen.inbox.put_nowait(message)

    def say(self, text, turn_id="t-1"):
        self.tell(UserInput(turn_id=turn_id, text=text))

    def answer(self, question, approved=True):
        ids = {"approval_id": question.approval_id, "digest": question.digest}
        self.tell(ApprovalAnswer(approved=approved, **ids))

    def posted(self, kind):
        return [e.body for e in self.database.outbox.all() if isinstance(e.body, kind)]


@pytest.fixture
def desk(clock, tmp_path):
    return Desk(clock, tmp_path)


async def test_it_starts_answers_and_leaves_nothing_behind(desk):
    async with desk.running() as screen:
        assert [m.type for m in screen.shown[:2]] == ["Ready", "Tasks"]
        desk.say("嗨")
        await asyncio.sleep(2)
        assert screen.said == ["嗯"] and desk.brain.loads == 1
        states = [m.state for m in screen.of("Activity")]
        assert states == ["loading", "thinking", "idle"]
    assert desk.brain.unloads == 1, "the model leaves with the program"
    async with desk.running():
        assert [s.text for s in desk.database.said.recent(9)] == ["嗨", "嗯"]


async def test_a_reminder_survives_a_restart_and_rings_without_a_model(desk):
    async with desk.running() as screen:
        desk.say("二十分鐘後叫我關火")
        await asyncio.sleep(60)
        assert [m.text for m in screen.of("Notice")] == ["已設提醒：10:20 關火"]
    desk.brain.asked.clear()
    async with desk.running() as screen:
        await asyncio.sleep(20 * 60)
        opened, cue = screen.of("TurnOpened")[0], screen.of("CharacterCue")[0]
        assert opened.source == "reminder" and cue.animation == "wave"
        assert screen.said[0] == "關火，時間到了！" and desk.brain.asked == []
        assert desk.database.reminders.all() == []


async def test_away_from_the_pc_the_phone_gets_the_reminder(desk):
    async with desk.running() as screen:
        desk.say("二十分鐘後叫我關火")
        await asyncio.sleep(5)
        desk.seen = Seen("code.exe", "", timedelta(minutes=6), False)
        await asyncio.sleep(20 * 60)
        assert desk.phoned == ["關火，時間到了！"] and "時間到了" not in "".join(screen.said)


async def test_a_build_that_ends_is_noticed(desk):
    desk.brain.states = ["running", "running", "done"]
    async with desk.running() as screen:
        screen.pictures = True
        desk.tell(SourceGrants(sources=[BUILD]))
        await asyncio.sleep(3600)
        looks = screen.of("SampleRequest")
        assert len(looks) >= 3 and {m.source_id for m in looks} == {"window:7"}
        (turn,) = [m for m in screen.of("TurnOpened") if m.source == "observation"][:1]
        assert screen.shown.index(turn) > screen.shown.index(looks[2])
        about = next(text for fields, text in desk.brain.asked if "「build」跑完了" in str(text))
        assert "這是你自己注意到的" in about
        desk.tell(SourceGrants(sources=[]))
        await asyncio.sleep(5)
        count = len(screen.of("SampleRequest"))
        await asyncio.sleep(3600)
        assert len(screen.of("SampleRequest")) == count, "revoked means never read again"


async def test_he_starts_a_game_and_hears_the_score(desk):
    desk.brain.skill = "game.play"
    async with desk.running() as screen:
        desk.say("陪我玩一局")
        await asyncio.sleep(1.2)
        (row,) = screen.of("Tasks")[-1].tasks
        assert (row.title, row.executor) == ("在電腦上玩 1 局遊戲", "pc")
        await asyncio.sleep(60)
        assert screen.of("Tasks")[-1].tasks[0].state == "completed"
        assert "敗" in screen.said[-1] or "勝" in screen.said[-1]
        assert screen.of("ApprovalRequest") == [], "he asked for it himself"


def muse_wants_a_game(rounds=1):
    return TaskRequest(
        requester="muse", task_id="m-1", skill_id="game.play",
        inputs={"rounds": rounds}, catalog=CATALOG.version,
    )  # fmt: skip


async def test_a_request_from_muse_asks_on_the_screen(desk):
    async with desk.running() as screen:
        desk.agent.end.runner.accept(muse_wants_a_game(), "muse")
        await asyncio.sleep(1)
        (question,) = screen.of("ApprovalRequest")
        assert (question.asked_by, question.target) == ("muse", "在電腦上玩 1 局遊戲")
        desk.answer(question)
        await asyncio.sleep(60)
        assert screen.of("ApprovalClosed")[0].approval_id == question.approval_id
        assert desk.database.tasks.get(("muse", "m-1")).state == "completed"


async def test_nobody_at_the_pc_means_the_question_goes_to_the_phone(desk):
    async with desk.running() as screen:
        desk.seen = Seen("code.exe", "", timedelta(minutes=6), False)
        await asyncio.sleep(90)
        desk.agent.end.runner.accept(muse_wants_a_game(), "muse")
        await asyncio.sleep(1)
        (question,) = desk.posted(ApprovalRequest)
        assert screen.of("ApprovalRequest") == []
        yes = {"approval_id": question.approval_id, "digest": question.digest, "approved": True}
        desk.agent.answered(ApprovalAnswer(**yes))
        await asyncio.sleep(60)
        assert desk.database.tasks.get(("muse", "m-1")).state == "completed"


async def test_a_fact_only_leaves_after_he_agrees(desk):
    async with desk.running() as screen:
        for n, agrees in enumerate((False, True)):
            desk.say("記住，我不吃香菜", f"t-{n}")
            await asyncio.sleep(2)
            question = screen.of("ApprovalRequest")[-1]
            assert (question.action, question.target) == ("memory.share", "我不吃香菜")
            assert desk.posted(MemoryEvent) == []
            desk.answer(question, agrees)
            await asyncio.sleep(1)
        assert [e.text for e in desk.posted(MemoryEvent)] == ["我不吃香菜"]


async def test_without_muse_he_is_not_asked_until_it_is_connected(desk):
    desk.linked = False
    async with desk.running() as screen:
        desk.say("記住，我不吃香菜")
        await asyncio.sleep(120)
        assert screen.of("ApprovalRequest") == [] and desk.posted(MemoryEvent) == []
        assert [r.text for r in desk.agent.end.records.live("fact")] == ["我不吃香菜"]
    desk.linked = True
    async with desk.running() as screen:
        (question,) = screen.of("ApprovalRequest")
        desk.answer(question)
        await asyncio.sleep(1)
        assert [e.text for e in desk.posted(MemoryEvent)] == ["我不吃香菜"]


async def test_a_question_from_muse_is_answered_here(desk, clock):
    async with desk.running() as screen:
        ends = clock() + timedelta(minutes=1)
        parts = ("q-1", "muse", "calendar.write", "新增「看牙醫」", ends)
        asked = ApprovalRequest(
            approval_id=parts[0], asked_by="muse", action=parts[2], target=parts[3],
            digest=seal(*parts), expires_at=ends,
        )  # fmt: skip
        desk.agent.ask(asked)
        await asyncio.sleep(1)
        desk.answer(screen.of("ApprovalRequest")[0])
        await asyncio.sleep(1)
        assert [a.approved for a in desk.posted(ApprovalAnswer)] == [True]
        assert len(screen.of("ApprovalClosed")) == 1
        desk.agent.ask(asked.model_copy(update={"approval_id": "q-2"}))
        await asyncio.sleep(120)
        assert len(screen.of("ApprovalClosed")) == 2, "an old question leaves the screen"


async def test_muse_learns_where_he_is_but_never_what_he_does(desk):
    async with desk.running():
        assert [p.place for p in desk.posted(Presence)] == ["active"]
        first = desk.posted(Presence)[0]
        await asyncio.sleep(700)
        assert desk.posted(Presence)[0].seen_at > first.seen_at, "repeated before it is forgotten"
        desk.seen = Seen("secret.exe", "日記", timedelta(minutes=6), False)
        await asyncio.sleep(70)
        assert [p.place for p in desk.posted(Presence)] == ["away"]
        assert "secret" not in str(desk.database.outbox.all())


async def test_a_full_screen_game_gets_the_gpu(desk):
    async with desk.running():
        desk.say("嗨")
        await asyncio.sleep(3)
        desk.seen = Seen("game.exe", "", timedelta(0), True)
        await asyncio.sleep(3)
        assert desk.brain.unloads == 0, "a short glance changes nothing"
        await asyncio.sleep(5)
        assert desk.brain.unloads == 1
        desk.say("還在嗎", "t-2")
        await asyncio.sleep(3)
        assert desk.brain.loads == 2, "he still gets an answer"


async def test_a_locked_pc_is_nobody_at_home_and_not_a_game(desk):
    async with desk.running() as screen:
        desk.say("二分鐘後叫我關火")
        await asyncio.sleep(3)
        desk.seen = Seen("lockapp.exe", "", timedelta(0), False, locked=True)
        await asyncio.sleep(130)
        assert [p.place for p in desk.posted(Presence)] == ["away"]
        assert desk.phoned == ["關火，時間到了！"] and "時間到了" not in "".join(screen.said)
        assert desk.brain.unloads == 0


async def test_a_broken_part_starts_again_and_the_rest_goes_on(desk):
    async with desk.running() as screen:
        desk.seen = RuntimeError("broken")
        await asyncio.sleep(2)
        assert [m.level for m in screen.of("Notice")] == ["problem"]
        desk.say("嗨")
        await asyncio.sleep(2)
        assert screen.said == ["嗯"]
        desk.seen = Seen("code.exe", "", timedelta(minutes=6), False)
        await asyncio.sleep(90)
        assert [p.place for p in desk.posted(Presence)] == ["away"]


async def test_a_task_can_be_stopped_from_the_tray(desk):
    async with desk.running() as screen:
        desk.agent.end.runner.accept(muse_wants_a_game(10), "muse")
        await asyncio.sleep(1)
        desk.answer(screen.of("ApprovalRequest")[0])
        await asyncio.sleep(3)
        desk.tell(TaskControl(requester="muse", task_id="m-1", action="cancel"))
        desk.tell(TaskControl(requester="muse", task_id="unknown", action="cancel"))
        desk.tell(Touched())
        await asyncio.sleep(3)
        assert desk.database.tasks.get(("muse", "m-1")).state == "cancelled"


# ── The real program ──


def start(folder, text=b""):
    env = {**os.environ, "PARTNERAI_DATA": str(folder)}
    command = [sys.executable, "-m", "partnerai.app"]
    done = subprocess.run(command, input=text, capture_output=True, env=env, timeout=60)
    return done.returncode, [json.loads(line) for line in done.stdout.splitlines()]


@pytest.mark.integration
def test_the_program_starts_and_ends_with_the_desktop(tmp_path):
    code, lines = start(tmp_path, b'{"broken"\n')
    assert code == 0 and [m["type"] for m in lines][:2] == ["Ready", "Tasks"]
    log = (tmp_path / "logs/agent.log").read_text(encoding="utf-8")
    assert "unreadable message" in log and "broken" not in log


@pytest.mark.integration
def test_broken_settings_are_explained(tmp_path):
    (tmp_path / "config.toml").write_text('chat_modle = "x"', encoding="utf-8")
    code, lines = start(tmp_path)
    assert code == BROKEN_SETTINGS and "chat_modle" in lines[0]["text"]


def test_the_routes_stay_closed_until_they_are_set_up(tmp_path):
    config = Config.read(tmp_path)
    assert (config.muse_device, config.relay) == (None, None)
    assert [(e.name, e.memory <= config.gpu_memory) for e in config.engines()] == [
        ("chat", True), ("vision", True),
    ]  # fmt: skip
