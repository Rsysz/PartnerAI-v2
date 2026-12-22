"""X1 and B7: delegation in both directions, exactly once, also across restarts."""

import asyncio
import logging
from datetime import timedelta

import pytest

from partnerai.core.catalog import Catalog
from partnerai.core.contracts import (
    TaskCancel,
    TaskPause,
    TaskProgress,
    TaskRequest,
    TaskResult,
    TaskResume,
    TaskStatus,
)
from partnerai.core.tasks import Finished
from partnerai.skills import CATALOG
from partnerai.skills.calendar import CALENDAR, Event
from partnerai.skills.companion import SAY
from partnerai.skills.game import GAME, GameOutput, Move, Outcome
from tests.support import FakeCalendar, MemoryJournal, first_free, muse, pc, settle

TASK = {"requester": "muse", "task_id": "task-42"}


def hours(clock, start, end):
    return {
        "start": (clock() + timedelta(hours=start)).isoformat(),
        "end": (clock() + timedelta(hours=end)).isoformat(),
    }


# ── Both directions ──


async def test_muse_asks_the_pc_to_play(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    desk.runner.accept(desk.request("game.play", rounds=2), "muse")
    await settle()
    (result,) = desk.results()
    assert result.state == "completed"
    assert result.output["game"] == "井字棋"
    assert result.output["wins"] + result.output["losses"] + result.output["draws"] == 2
    assert desk.asked == [("muse", "game.play", "在電腦上玩 2 局遊戲")]


async def test_the_pc_asks_muse_for_the_calendar(clock):
    meeting = Event(title="週會", start=clock() + timedelta(minutes=30), end=clock())
    calendar = FakeCalendar(meeting)
    here, there = muse(clock, calendar), pc(clock, None)
    inputs = CALENDAR.inputs(
        start=clock(), end=clock() + timedelta(hours=8), limit=1, details=("start",)
    )
    task = there.requests.start("calendar.lookup", inputs)
    (request,) = there.sent
    here.runner.accept(request, "pc")
    await settle()
    for message in here.sent:
        there.requests.receive(message, "muse")
    done = there.journal.get(task.key)
    assert done.state == "completed"
    (event,) = done.output["events"]
    assert event["start"] and event["title"] is None, "only the requested detail crosses"
    assert here.asked == [], "reading needs no question"


async def test_a_local_task_needs_no_second_question(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    task = desk.runner.accept(desk.request("game.play", requester="pc"), "pc")
    await settle()
    assert desk.journal.get(task.key).state == "completed"
    assert desk.asked == [] and desk.sent == [], "nothing crosses for a local task"


# ── Exactly once ──


async def test_a_repeated_request_runs_once(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    for _ in range(2):
        desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    assert len(desk.asked) == 1
    first, again = desk.results()
    assert first == again, "the repeat only gets the stored result"


async def test_the_same_id_from_the_other_side_is_another_task(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    desk.runner.accept(desk.request("game.play"), "muse")
    desk.runner.accept(desk.request("game.play", requester="pc"), "pc")
    await settle()
    assert set(desk.journal.rows) == {("muse", "task-42"), ("pc", "task-42")}


async def test_late_and_repeated_news_changes_nothing(clock):
    here = pc(clock, None)
    inputs = CALENDAR.inputs(start=clock(), end=clock() + timedelta(hours=1))
    task = here.requests.start("calendar.lookup", inputs)
    key = {"requester": "pc", "task_id": task.task_id}
    news = [
        TaskProgress(**key, seq=2, state="running", note="看行事曆"),
        TaskProgress(**key, seq=1, state="queued"),
        TaskResult(**key, state="completed", output={"events": []}),
        TaskProgress(**key, seq=3, state="running"),
        TaskResult(**key, state="failed", reason="late"),
    ]
    states = []
    for message in news:
        here.requests.receive(message, "muse")
        states.append(here.journal.get(task.key).state)
    assert states == ["running", "running", "completed", "completed", "completed"]


async def test_only_the_executor_may_report(clock):
    here = pc(clock, None)
    inputs = CALENDAR.inputs(start=clock(), end=clock() + timedelta(hours=1))
    task = here.requests.start("calendar.lookup", inputs)
    forged = TaskResult(requester="pc", task_id=task.task_id, state="completed")
    here.requests.receive(forged, "pc")
    assert here.journal.get(task.key).state == "queued"


async def test_a_request_nobody_collected_is_reported_and_a_late_answer_still_counts(clock):
    here = pc(clock, None)
    inputs = CALENDAR.inputs(start=clock(), end=clock() + timedelta(hours=1))
    task = here.requests.start("calendar.lookup", inputs)
    here.requests.undelivered(here.requests.message(task))
    lost = here.journal.get(task.key)
    assert (lost.state, lost.reason) == ("failed", "not_collected")
    here.requests.receive(
        TaskResult(requester="pc", task_id=task.task_id, state="completed"), "muse"
    )
    assert here.journal.get(task.key).state == "completed"


# ── Refusals ──


async def test_refusals_have_their_own_reason_and_nothing_runs(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    old = Catalog([GAME, SAY])
    asks = {
        "unknown_skill": desk.request("cooking.lunch", "a"),
        "wrong_executor": desk.request("calendar.lookup", "b", **hours(clock, 0, 1)),
        "invalid_input:rounds": desk.request("game.play", "c", rounds=99),
        "catalog_mismatch": TaskRequest(
            requester="muse", task_id="d", skill_id="game.play", catalog=old.version
        ),
    }
    for request in asks.values():
        assert desk.runner.accept(request, "muse") is None
    desk.granted.clear()
    desk.runner.accept(desk.request("game.play", "e"), "muse")
    await settle()
    assert [r.reason for r in desk.results()] == [*asks, "permission_missing:game.control"]
    assert desk.journal.rows == {} and desk.asked == []


async def test_a_forged_requester_is_dropped(clock, tmp_path, caplog):
    desk = pc(clock, tmp_path / "game.json")
    with caplog.at_level(logging.WARNING):
        assert desk.runner.accept(desk.request("game.play", requester="pc"), "muse") is None
    await settle()
    assert desk.journal.rows == {} and "claims to come from pc" in caplog.text


async def test_the_same_request_runs_after_the_catalogs_match_again(clock, tmp_path):
    journal = MemoryJournal()
    old = pc(clock, tmp_path / "game.json", journal=journal, catalog=Catalog([GAME]))
    old.runner.accept(TaskRequest(**TASK, skill_id="game.play", catalog=CATALOG.version), "muse")
    assert old.results()[0].reason == "catalog_mismatch"
    updated = pc(clock, tmp_path / "game.json", journal=journal)
    updated.runner.accept(updated.request("game.play"), "muse")
    await settle()
    assert [r.state for r in updated.results()] == ["completed"]


@pytest.mark.parametrize(
    ("verdict", "reason"), [("declined", "declined"), ("expired", "approval_expired")]
)
async def test_no_permission_from_the_user_means_no_move(clock, tmp_path, verdict, reason):
    desk = pc(clock, tmp_path / "game.json")
    desk.verdict = verdict
    desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    (result,) = desk.results()
    assert (result.state, result.reason) == ("failed", reason)
    assert not (tmp_path / "game.json").exists(), "the game was never touched"


async def test_a_denied_calendar_is_reported_without_a_read(clock):
    calendar = FakeCalendar(denied=True)
    desk = muse(clock, calendar)
    desk.runner.accept(desk.request("calendar.lookup", requester="pc", **hours(clock, 0, 1)), "pc")
    await settle()
    (result,) = desk.results()
    assert (result.state, result.reason, calendar.reads) == ("failed", "calendar_denied", 0)


# ── Pause, resume, cancel ──


def slow(moves: list, seconds: float = 10):
    async def choose(position, trouble):
        await asyncio.sleep(seconds)
        move = await first_free(position, trouble)
        moves.append(move.data["cell"])
        return move

    return choose


async def test_pause_stops_the_moves_and_resume_continues_the_same_match(clock, tmp_path):
    played: list = []

    async def act(game, move):
        played.append(move.data["cell"])
        return await game.act(move.name, move.data)

    desk = pc(clock, tmp_path / "game.json", choose=slow([]), act=act)
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(15)
    desk.runner.control(TaskPause(**TASK), "muse")
    await asyncio.sleep(3600)
    assert played == [1], "nothing was played during the pause"
    assert desk.journal.get(("muse", "task-42")).state == "paused"
    desk.runner.control(TaskResume(**TASK), "muse")
    await asyncio.sleep(600)
    assert desk.results()[0].state == "completed", "an hour of pause does not hit the time limit"
    assert len(played) >= 3 and len(set(played[:3])) == 3, "the same match went on"


async def test_cancel_during_a_move_waits_for_its_outcome(clock, tmp_path):
    played: list = []

    async def act(game, move):
        await asyncio.sleep(5)
        played.append(move.data["cell"])
        return await game.act(move.name, move.data)

    desk = pc(clock, tmp_path / "game.json", act=act)
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    desk.runner.control(TaskCancel(**TASK), "muse")
    await asyncio.sleep(1)
    assert desk.results() == [], "the outcome is still open"
    await asyncio.sleep(60)
    assert desk.results()[0].state == "cancelled" and played == [1]


async def test_cancel_while_waiting_for_the_user(clock, tmp_path):
    closed = asyncio.Event()

    async def ask(requester, action, target):
        try:
            await asyncio.sleep(90)
        finally:
            closed.set()
        return "expired"

    desk = pc(clock, tmp_path / "game.json", ask=ask)
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    desk.runner.control(TaskCancel(**TASK), "muse")
    await settle()
    assert desk.results()[0].state == "cancelled" and closed.is_set()


async def test_muse_cannot_control_a_task_of_the_pc(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json", choose=slow([]))
    desk.runner.accept(desk.request("game.play", requester="pc"), "pc")
    await asyncio.sleep(1)
    desk.runner.control(TaskCancel(requester="pc", task_id="task-42"), "muse")
    await settle()
    assert desk.journal.get(("pc", "task-42")).state == "running"
    desk.runner.control(TaskCancel(requester="pc", task_id="task-42"), "pc")
    await settle()
    assert desk.journal.get(("pc", "task-42")).state == "cancelled"


async def test_status_of_a_known_and_an_unknown_task(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json", choose=slow([]))
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    desk.sent.clear()
    desk.runner.control(TaskStatus(**TASK), "muse")
    desk.runner.control(TaskStatus(requester="muse", task_id="other"), "muse")
    known, unknown = desk.sent
    assert known.state == "running" and unknown.reason == "unknown_task"
    await desk.runner.close()


async def test_a_task_that_takes_too_long_ends_with_a_reason(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json", choose=slow([], seconds=7200))
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(7200)
    (result,) = desk.results()
    assert (result.state, result.reason) == ("failed", "time_limit")


# ── Restart ──


async def test_after_a_crash_the_match_continues_from_the_real_position(clock, tmp_path):
    journal, moves = MemoryJournal(), []
    desk = pc(clock, tmp_path / "game.json", journal=journal, choose=slow(moves))
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(25)
    await desk.runner.close()
    assert journal.get(("muse", "task-42")).state == "running", "the journal invents no outcome"

    again = pc(clock, tmp_path / "game.json", journal=journal, choose=slow(moves))
    await again.runner.recover()
    await asyncio.sleep(600)
    assert [r.state for r in again.results()] == ["completed"]
    assert again.asked == [], "the user already approved this task"
    assert len(moves[:3]) == len(set(moves[:3])), "no move was played twice"


async def test_an_interrupted_action_without_an_answer_stays_uncertain(clock, tmp_path):
    journal = MemoryJournal()

    async def act(game, move):
        await asyncio.sleep(3600)

    desk = pc(clock, tmp_path / "game.json", journal=journal, act=act)
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    await desk.runner.close()

    async def unreachable():
        raise ConnectionRefusedError

    again = pc(clock, tmp_path / "game.json", journal=journal)
    again.runner._workers["game.play"]._connect = unreachable
    await again.runner.recover()
    await again.runner.recover()
    (result,) = again.results()
    assert (result.state, result.reason) == ("uncertain", "game_unreachable")


async def test_a_waiting_task_runs_once_after_a_restart(clock, tmp_path):
    journal = MemoryJournal()

    async def ask(requester, action, target):
        await asyncio.sleep(3600)

    desk = pc(clock, tmp_path / "game.json", journal=journal, ask=ask)
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    await desk.runner.close()
    again = pc(clock, tmp_path / "game.json", journal=journal)
    await again.runner.recover()
    await settle()
    assert len(again.asked) == 1 and [r.state for r in again.results()] == ["completed"]


async def test_a_finished_outcome_is_adopted(clock, tmp_path):
    journal = MemoryJournal()
    desk = pc(clock, tmp_path / "game.json", journal=journal, choose=slow([]))
    desk.runner.accept(desk.request("game.play"), "muse")
    await asyncio.sleep(1)
    await desk.runner.close()

    async def done(inputs, saved):
        return Finished(GameOutput(game="井字棋", wins=1, losses=0, draws=0))

    again = pc(clock, tmp_path / "game.json", journal=journal)
    again.runner._workers["game.play"].recover = done
    await again.runner.recover()
    assert again.results()[0].output["wins"] == 1


# ── The game's own rules ──


async def test_an_illegal_move_is_explained_and_never_sent(clock, tmp_path):
    tried, played = [], []

    async def choose(position, trouble):
        tried.append(trouble)
        if not trouble:
            return Move("place", {"cell": 42})
        if len(tried) == 2:
            return Move("surrender")
        return await first_free(position, trouble)

    async def act(game, move):
        played.append(move)
        return await game.act(move.name, move.data)

    desk = pc(clock, tmp_path / "game.json", choose=choose, act=act)
    desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    assert "cell 只能是" in tried[1] and "沒有 surrender" in tried[2]
    assert all(m.name == "place" and m.data["cell"] <= 9 for m in played)


async def test_a_game_that_does_not_answer_is_uncertain_and_not_repeated(clock, tmp_path):
    calls = []

    async def act(game, move):
        calls.append(move)
        return Outcome(None)

    desk = pc(clock, tmp_path / "game.json", act=act)
    desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    (result,) = desk.results()
    assert (result.state, result.reason, len(calls)) == ("uncertain", "game_did_not_answer", 1)


async def test_a_remark_goes_to_the_interruption_policy(clock, tmp_path):
    async def choose(position, trouble):
        move = await first_free(position, trouble)
        return Move(move.name, move.data, remark="看我的")

    desk = pc(clock, tmp_path / "game.json", choose=choose)
    desk.runner.accept(desk.request("game.play"), "muse")
    await settle()
    assert ("game", "看我的") in desk.remarks


async def test_a_task_cancelled_before_its_first_step_is_noted(clock, tmp_path):
    desk = pc(clock, tmp_path / "game.json")
    desk.runner.accept(desk.request("game.play"), "muse")
    desk.runner.control(TaskCancel(requester="muse", task_id="task-42"), "muse")
    await settle()
    assert [(r.state, r.reason) for r in desk.results()] == [("cancelled", "cancelled")]
    assert desk.journal.open() == []
