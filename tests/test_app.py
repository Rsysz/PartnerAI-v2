"""The whole PC side at once, with a fake desktop, a fake model and simulated time."""

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from partnerai.adapters.acting import Script
from partnerai.adapters.database import Database
from partnerai.adapters.dialogue import Character
from partnerai.adapters.shelf import Shelf
from partnerai.adapters.tictactoe import TicTacToe
from partnerai.app import BROKEN_SETTINGS, Agent, Config
from partnerai.core.approvals import seal
from partnerai.core.contracts import (
    ApprovalAnswer,
    ApprovalRequest,
    MemoryEvent,
    Presence,
    Recording,
    Rect,
    RigAbilities,
    Sample,
    Settings,
    Source,
    SourceGrants,
    TaskControl,
    TaskRequest,
    TaskResult,
    Touched,
    UserInput,
)
from partnerai.core.observing import Seen
from partnerai.skills import CATALOG
from partnerai.skills.making import Made
from partnerai.skills.opening import Target
from partnerai.skills.sound import Volume, VolumeOutput
from partnerai.skills.watching import Program
from tests.support import Brain, Ears, Mouth, Player

HOME = Path(__file__).parent.parent / "character"
CHARACTER, SCRIPT = Character.read(HOME), Script.read(HOME)
BUILD = Source(source_id="window:7", kind="window", label="build")


class Screen:
    """The desktop program: it shows what it gets and answers with what the test sends."""

    def __init__(self):
        self.shown = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.player = Player(self.inbox.put_nowait)
        self.pictures = False

    def send(self, message):
        self.shown.append(message)
        if message.type == "AudioChunk":
            self.player.play(message)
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
        self.brain, self.mouth, self.ears = Brain(), Mouth(), Ears()
        self.phoned = []
        self.seen = Seen("code.exe", "home.py", timedelta(0), False)
        self.numbers = iter(range(1, 10_000))
        self.linked = True
        self.hands = AsyncMock()
        self.aloud = False

    def look(self):
        if isinstance(self.seen, Exception):
            broken, self.seen = self.seen, Seen("code.exe", "", timedelta(0), False)
            raise broken
        return self.seen

    def is_private(self, source):
        return False

    async def candidates(self, *, front):
        return [Program(name="npm build", key=42, started=0)], None

    async def wait(self, program):
        await asyncio.sleep(120)
        return program.ended(120_000_000_000, 0)

    async def make(self, batch, tell):
        tell("毛衣短裙：畫圖（1/11）")
        await asyncio.sleep(3600)
        return [Made(name="毛衣短裙", state="made", version="abcdef123456")]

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
            self.screen, self.database, CHARACTER, SCRIPT, Shelf(self.folder / "lines", "v1"),
            [self.brain, self.mouth, self.ears], self,
            gpu_memory=1000, connect_game=game, programs=self, hands=self.hands,
            workshop=self, lend_card=lambda models: asyncio.Event().wait(),
            phone=phone, polish=lambda text: text,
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
    async with desk.running() as screen:
        said = screen.of("Ready")[0].said
        assert [(s.role, s.text) for s in said] == [("user", "嗨"), ("assistant", "嗯")]


async def test_a_picture_reaches_the_model_and_only_words_survive_a_restart(desk, caplog):
    caplog.set_level("INFO")
    async with desk.running() as screen:
        desk.tell(UserInput(turn_id="t-1", text="哪一隻？", image="/9j/4AAQ", spoken=True))
        await asyncio.sleep(2)
        assert screen.said == ["嗯"]
        picture, words = desk.brain.asked[-1][1]
        assert picture["image_url"]["url"] == "data:image/jpeg;base64,/9j/4AAQ"
        assert words["text"].startswith("哪一隻？\n") and "他是用說的" in words["text"]
        assert "/9j/4AAQ" not in repr(screen.shown) and "/9j/4AAQ" not in caplog.text
    async with desk.running() as screen:
        said = screen.of("Ready")[0].said
        assert [s.text for s in said] == ["哪一隻？（附了一張圖片）", "嗯"]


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


async def test_the_notice_and_her_only_answer_follow_the_real_volume(desk):
    desk.brain.skill = "pc.volume"
    desk.brain.words = "好啦，現在 34。"
    desk.hands.volume.return_value = VolumeOutput(
        before=Volume(level=50, muted=False), after=Volume(level=34, muted=False)
    )
    async with desk.running() as screen:
        desk.say("音樂小聲一點")
        await asyncio.sleep(10)
        (notice,) = screen.of("Notice")
        assert notice.text == "電腦音量從 50 調到 34" and notice.level == "info"
        assert notice.text in desk.brain.asked[-1][1]
        assert screen.said == ["好啦，現在 34。"] and not screen.of("TurnOpened")
        assert not screen.of("ApprovalRequest")
        assert not any(m.tasks for m in screen.of("Tasks"))
        (task,) = desk.database.tasks.latest(1)
        assert task.state == "completed" and task.output["after"]["level"] == 34


async def test_a_quick_failure_is_explained_once_and_nothing_is_retried(desk):
    desk.brain.skill = "pc.media"
    desk.hands.media.side_effect = OSError
    async with desk.running() as screen:
        desk.say("下一首")
        await asyncio.sleep(10)
        (notice,) = screen.of("Notice")
        assert notice.level == "problem" and notice.text == "我連不上播放器"
        assert notice.text in desk.brain.asked[-1][1] and len(screen.said) == 1
        assert desk.hands.media.await_count == 1 and not desk.database.tasks.open()


@pytest.mark.parametrize("approved", [True, False])
async def test_even_the_start_menu_waits_for_his_answer_to_muse(desk, approved):
    request = TaskRequest(
        requester="muse", task_id="m-1", skill_id="pc.open",
        inputs={"name": "Discord"}, catalog=CATALOG.version,
    )  # fmt: skip
    desk.hands.apps.return_value = ["Discord"]
    async with desk.running() as screen:
        desk.agent.end.runner.accept(request, "muse")
        await asyncio.sleep(1)
        (question,) = screen.of("ApprovalRequest")
        assert question.target == "在電腦上打開「Discord」" and not desk.hands.mock_calls
        assert screen.of("Tasks")[-1].tasks[0].state == "waiting"
        desk.answer(question, approved)
        await asyncio.sleep(1)
        (result,) = desk.posted(TaskResult)
        if approved:
            assert result.state == "completed" and result.output == {"opened": "Discord"}
            desk.hands.open.assert_awaited_once_with(Target(kind="app", value="Discord"))
        else:
            assert result.reason == "declined" and not desk.hands.mock_calls
        assert screen.said == []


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


@pytest.mark.parametrize("away", [False, True])
async def test_she_tells_him_when_the_build_finishes_wherever_he_is(desk, away):
    desk.brain.skill = "program.watch"
    async with desk.running() as screen:
        desk.say("幫我看著這個程式，跑完告訴我")
        await asyncio.sleep(3)
        (row,) = screen.of("Tasks")[-1].tasks
        assert row.state == "running" and "npm build" in row.note
        assert not screen.of("ApprovalRequest") and not screen.of("SampleRequest")
        if away:
            desk.seen = replace(desk.seen, idle=timedelta(minutes=6))
        await asyncio.sleep(125)
        assert screen.of("Tasks")[-1].tasks[0].state == "completed"
        facts = "npm build 跑完了，成功，花了 2 分鐘。"
        if away:
            assert desk.phoned == [facts] and facts not in "".join(screen.said)
        else:
            assert not desk.phoned and screen.said[-1] == f"嗯\n{facts}"
            assert screen.of("TurnOpened")[-1].source == "answer"


def muse_wants_a_game(rounds=1):
    return TaskRequest(
        requester="muse", task_id="m-1", skill_id="game.play",
        inputs={"rounds": rounds}, catalog=CATALOG.version,
    )  # fmt: skip


async def test_stopping_a_game_leaves_the_newer_watch_alone(desk):
    async with desk.running() as screen:
        desk.agent.end.runner.accept(muse_wants_a_game(10), "muse")
        await asyncio.sleep(1)
        desk.answer(screen.of("ApprovalRequest")[0])
        desk.brain.skill = "program.watch"
        desk.say("幫我盯著 npm")
        await asyncio.sleep(3)
        desk.say("不玩了", "t-2")
        await asyncio.sleep(3)
        assert desk.database.tasks.get(("muse", "m-1")).state == "cancelled"
        (watch,) = desk.database.tasks.open()
        assert watch.skill_id == "program.watch" and watch.state == "running"
        desk.say("不用看著了啦", "t-3")
        await asyncio.sleep(3)
        assert desk.database.tasks.open() == []
        assert screen.of("Notice")[-1].text == "不再看著 npm build"


async def test_he_asks_once_and_she_tells_him_where_to_look_before_approval(desk):
    desk.brain.skill = "character.make"
    async with desk.running() as screen:
        desk.say("繼續做角色")
        await asyncio.sleep(3)
        (row,) = screen.of("Tasks")[-1].tasks
        assert (row.title, row.note) == ("把排好的角色和衣服做完", "毛衣短裙：畫圖（1/11）")
        assert not screen.of("ApprovalRequest")
        await asyncio.sleep(3605)
        assert screen.of("Tasks")[-1].tasks[0].state == "completed"
        assert "data/library/reviews/abcdef123456" in screen.said[-1]
        assert "approve abcdef123456" in screen.said[-1]
        assert "publish abcdef123456" in screen.said[-1]


@pytest.mark.parametrize("stop", ["先別做角色了", "不要做角色了"])
async def test_he_can_pause_resume_and_stop_making_without_a_final_report(desk, stop):
    desk.brain.skill = "character.make"
    async with desk.running() as screen:
        steps = [
            ("把排好的角色做完", "running"),
            ("暫停做角色", "paused"),
            ("繼續做角色", "running"),
            (stop, "cancelled"),
        ]
        for n, (words, state) in enumerate(steps):
            desk.say(words, f"t-{n}")
            await asyncio.sleep(4)
            (row,) = screen.of("Tasks")[-1].tasks
            assert row.state == state
        await asyncio.sleep(3605)
        assert not [turn for turn in screen.of("TurnOpened") if turn.source == "answer"]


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


async def test_the_desktop_learns_where_the_front_window_is(desk):
    async with desk.running() as screen:
        box = Rect(x=10, y=400, width=800, height=500)
        desk.seen = replace(desk.seen, box=box)
        await asyncio.sleep(3)
        desk.seen = replace(desk.seen, box=None)
        await asyncio.sleep(3)
        assert [m.box for m in screen.of("FrontWindow")] == [box, None]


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


# ── Her voice and the microphone ──


async def test_she_is_heard_and_the_desktop_knows_until_when(desk):
    desk.aloud, desk.brain.words = True, "我在這裡等你很久了。" * 4
    async with desk.running() as screen:
        desk.say("我回來了")
        await asyncio.sleep(3)
        assert screen.of("Activity")[-1].state == "speaking"
        await asyncio.sleep(20)
        assert "".join(screen.player.heard) == desk.brain.words
        assert screen.player.most == 1, "one piece waits while another is heard"
        states = [m.state for m in screen.of("Activity")]
        assert states[-1] == "idle" and states.count("speaking") == 1
        numbers = [m.seq for m in screen.shown if getattr(m, "turn_id", "") == "t-1"]
        assert numbers == sorted(set(numbers))


async def test_no_old_sound_follows_when_he_cuts_in(desk):
    desk.aloud, desk.brain.words = True, "這件事說來話長，你先坐好。" * 6
    async with desk.running() as screen:
        desk.say("說個故事")
        await asyncio.sleep(4)
        assert screen.player.heard and screen.of("Activity")[-1].state == "speaking"
        before = len(screen.shown)
        desk.say("等一下", "t-2")
        screen.player.stop()
        await asyncio.sleep(40)
        later = [m.turn_id for m in screen.shown[before:] if hasattr(m, "turn_id")]
        assert set(later) == {"t-2"} and screen.player.heard[-1]
        told = [s.text for s in desk.database.said.recent(9) if s.role == "assistant"]
        assert told == [desk.brain.words] * 2, "he can still read all of it"


async def test_the_voice_can_be_switched_off_in_the_middle(desk):
    desk.aloud, desk.brain.words = True, "這件事說來話長，你先坐好。" * 6
    async with desk.running() as screen:
        desk.say("說個故事")
        await asyncio.sleep(4)
        sounds = len(screen.of("AudioChunk"))
        desk.tell(Settings(observe=False, speak_first=False, speak_aloud=False))
        await asyncio.sleep(1)
        last = screen.of("Reply")[-1]
        assert last.final and last.caption is None and last.text == desk.brain.words
        assert screen.of("Activity")[-1].state == "idle"
        desk.say("繼續", "t-2")
        await asyncio.sleep(20)
        assert len(screen.of("AudioChunk")) == sounds
        assert screen.of("Reply")[-1].turn_id == "t-2"


async def test_without_her_voice_he_reads_everything_and_hears_of_it_once(desk):
    async def broken():
        raise OSError("no such file")

    desk.aloud, desk.mouth.load = True, broken
    async with desk.running() as screen:
        for number in (1, 2):
            desk.say("嗨", f"t-{number}")
            await asyncio.sleep(10)
            last = screen.of("Reply")[-1]
            assert (last.turn_id, last.text, last.caption) == (f"t-{number}", "嗯", None)
        assert [m.level for m in screen.of("Notice")] == ["problem"]


async def test_what_he_says_aloud_takes_the_way_of_typed_text(desk):
    async with desk.running() as screen:
        desk.ears.heard = "幫我記一下，二十分鐘後叫我關火"
        desk.tell(Recording(recording_id="r-1", audio="AAAA" * 4000))
        await asyncio.sleep(1)
        words = screen.of("Transcript")[-1]
        assert (words.recording_id, words.text, words.problem) == ("r-1", desk.ears.heard, None)
        assert not screen.of("Reply"), "the desktop decides what to do with the words"
        desk.tell(UserInput(turn_id="t-1", text=words.text, spoken=True))
        await asyncio.sleep(5)
        assert [m.text for m in screen.of("Notice")] == ["已設提醒：10:20 關火"]
        assert [s.text for s in desk.database.said.recent(9)] == [desk.ears.heard, "嗯"]


async def test_a_click_is_answered_aloud_after_the_first_conversation(desk):
    desk.aloud = True
    async with desk.running() as screen:
        desk.tell(Touched(animation="wave"))
        await asyncio.sleep(1)
        assert not screen.of("AudioChunk") and desk.mouth.loads == 0, "nothing is loaded for it"
        assert screen.of("Reply")[-1].caption is None
        desk.say("嗨")
        await asyncio.sleep(120)
        answer = len(screen.of("AudioChunk"))
        desk.tell(Touched(animation="wave"))
        await asyncio.sleep(0.1)
        assert len(screen.of("AudioChunk")) == answer + 1, "the sound was already made"
        await asyncio.sleep(10)
        assert screen.of("Activity")[-1].state == "idle"
        assert [s.text for s in desk.database.said.recent(9)] == ["嗨", "嗯"]
    asked = len(desk.mouth.said)
    async with desk.running() as screen:
        desk.tell(Touched(animation="wave"))
        await asyncio.sleep(1)
        assert screen.of("AudioChunk") and len(desk.mouth.said) == asked, "kept for the next start"


# ── The program itself ──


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
    memory = {engine.name: engine.memory for engine in config.engines(tmp_path)}
    assert list(memory) == ["chat", "vision", "voice", "ears"]
    assert memory["vision"] + memory["voice"] <= config.gpu_memory, "both at the same time"
