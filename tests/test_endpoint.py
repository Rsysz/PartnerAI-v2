"""X1 to X3 between two complete endpoints, over two simulated routes and real databases."""

import asyncio
import json
from datetime import timedelta

import pytest

from partnerai.core.approvals import seal
from partnerai.core.catalog import Catalog
from partnerai.core.contracts import (
    PROTOCOL,
    ApprovalRequest,
    Envelope,
    Hello,
    Presence,
    TaskRequest,
    dump,
)
from partnerai.core.endpoint import Mismatch
from partnerai.core.tasks import Requests
from partnerai.skills import CATALOG
from partnerai.skills.calendar import CALENDAR, CalendarInputs
from partnerai.skills.game import GameInputs
from tests.bench import Side, carry, meet
from tests.support import settle


async def test_both_sides_delegate_to_each_other(sides, clock):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs(rounds=1))
    tomorrow = clock() + timedelta(days=1)
    pc.end.requests.start("calendar.lookup", CalendarInputs(start=clock(), end=tomorrow))
    await meet(pc, muse)
    assert [t.state for t in muse.finished if t.requester == "muse"] == ["completed"]
    assert [t.state for t in pc.finished if t.requester == "pc"] == ["completed"]
    assert pc.asked == [("muse", "game.play", "在電腦上玩 1 局遊戲")]


async def test_the_same_request_on_both_routes_runs_once(sides):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs(rounds=1))
    carry(muse, pc, confirm=False)  # the confirmation got lost
    carry(muse, pc, confirm=False)
    await meet(pc, muse)
    assert len(pc.asked) == 1 and len([t for t in muse.finished if t.executor == "pc"]) == 1
    played = json.loads((pc.folder / "game.json").read_text(encoding="utf-8"))["results"]
    assert len(played) == 1


async def test_a_question_waits_for_a_side_that_is_not_running(sides, clock):
    pc, muse = sides
    day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    await pc.restart()
    await asyncio.sleep(12 * 3600)
    await meet(pc, muse)
    assert [t.state for t in pc.finished] == ["completed"] and muse.calendar.reads == 1


async def test_nobody_collected_it_in_time(sides, clock):
    pc, muse = sides
    day = CalendarInputs(start=clock(), end=clock() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    await asyncio.sleep(13 * 3600 + 1)
    pc.end.exchange.tidy()
    assert [t.reason for t in pc.finished] == ["not_collected"]
    assert carry(pc, muse) == 0 and muse.calendar.reads == 0


async def test_an_expired_message_that_still_arrives_does_nothing(sides, clock):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs())
    (late,) = muse.end.exchange.waiting()
    await asyncio.sleep(3 * 3600)
    assert pc.end.exchange.take(late) and pc.db.tasks.open() == []


async def test_after_a_lost_answer_the_state_is_asked_again(sides):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs())
    carry(muse, pc)
    await settle()
    for envelope in pc.end.exchange.waiting():
        pc.end.exchange.confirmed(envelope.message_id)  # as if it was lost on the way
    muse.end.ask_about_open_tasks()
    await meet(pc, muse)
    assert [t.state for t in muse.finished] == ["completed"] and len(pc.asked) == 1


async def test_a_request_lost_before_it_was_queued_is_sent_again(sides, monkeypatch):
    pc, muse = sides
    with monkeypatch.context() as crash:
        crash.setattr(Requests, "message", lambda self, task: exec("raise SystemExit"))
        with pytest.raises(SystemExit):
            muse.end.requests.start("game.play", GameInputs())
    await muse.restart()
    muse.end.ask_about_open_tasks()
    muse.end.ask_about_open_tasks()
    assert len(muse.end.exchange.waiting()) == 1
    await meet(pc, muse)
    assert [t.state for t in muse.finished] == ["completed"]


async def test_only_the_latest_progress_travels(sides):
    pc, muse = sides
    muse.end.requests.start("game.play", GameInputs(rounds=3))
    carry(muse, pc)
    await settle()
    types = [e.body.type for e in pc.end.exchange.waiting()]
    assert types == ["TaskResult"]


async def test_different_catalogs_report_a_mismatch_and_run_nothing(clock, tmp_path):
    pc = Side("pc", clock, tmp_path)
    muse = Side("muse", clock, tmp_path, Catalog([s for s in CATALOG if s is not CALENDAR]))
    pc.end.greet(muse.end.hello())
    pc.end.greet(muse.end.hello())
    assert pc.notices == ["MUSE 和電腦的技能清單不同，請用電腦上的新版壓縮檔更新 MUSE"]
    muse.end.requests.start("game.play", GameInputs())
    await meet(pc, muse)
    assert [t.reason for t in muse.finished] == ["catalog_mismatch"] and pc.db.tasks.open() == []
    with pytest.raises(Mismatch):
        pc.end.greet(muse.end.hello().model_copy(update={"protocol": PROTOCOL + 1}))
    with pytest.raises(Mismatch):
        pc.end.greet(pc.end.hello())


# ── X2 and X3 ──


async def test_a_todo_reaches_the_other_side_and_the_later_change_wins(sides, clock):
    pc, muse = sides
    todo = await muse.end.records.add("todo", "買蛋糕", clock() + timedelta(days=3))
    await meet(pc, muse)
    await asyncio.sleep(60)
    await pc.end.records.correct(todo.record_id, "買草莓蛋糕")
    await asyncio.sleep(60)
    await muse.end.records.correct(todo.record_id, "買巧克力蛋糕")
    await meet(pc, muse)
    texts = [[r.text for r in side.end.records.live("todo")] for side in sides]
    assert texts == [["買巧克力蛋糕"], ["買巧克力蛋糕"]]
    assert pc.end.records.digest() == muse.end.records.digest()


async def test_a_private_fact_never_leaves(sides):
    pc, muse = sides
    pc.share = False
    await pc.end.records.add("fact", "他怕打雷")
    assert carry(pc, muse) == 0
    pc.end.greet(muse.end.hello())
    pc.end.records.send_all()
    assert carry(pc, muse) == 0 and pc.end.records.live("fact")[0].text == "他怕打雷"


async def test_a_difference_is_repaired_once(sides):
    pc, muse = sides
    await muse.end.records.add("todo", "買蛋糕")
    for envelope in muse.end.exchange.waiting():
        muse.end.exchange.confirmed(envelope.message_id)  # lost
    muse.end.greet(pc.end.hello())
    muse.end.greet(pc.end.hello())
    assert len(muse.end.exchange.waiting()) == 1
    await meet(pc, muse)
    assert pc.end.records.digest() == muse.end.records.digest()
    muse.end.greet(pc.end.hello())
    assert muse.end.exchange.waiting() == []


async def test_the_other_side_knows_where_the_user_is(sides, clock):
    pc, muse = sides
    for place in ("active", "away"):
        pc.end.exchange.post(Presence(place=place, since=clock(), seen_at=clock()))
        await asyncio.sleep(1)
    assert carry(pc, muse) == 1, "only the latest state travels"
    assert muse.end.initiative.place == "away"
    pc.end.exchange.post(pc.end.initiative.spoke("late"))
    carry(pc, muse)
    assert muse.end.initiative.already("late", timedelta(hours=6), over_there=True)


async def test_a_question_only_shows_the_text_it_is_bound_to(sides, clock):
    pc, muse = sides
    until = clock() + timedelta(minutes=10)
    parts = ("a-1", "muse", "game.play", "在電腦上玩 1 局遊戲")
    question = ApprovalRequest(
        approval_id=parts[0], asked_by=parts[1], action=parts[2], target=parts[3],
        digest=seal(*parts, until), expires_at=until,
    )  # fmt: skip
    pc.end.exchange.post(question.model_copy(update={"target": "沒什麼"}))
    pc.end.exchange.post(question)
    carry(pc, muse)
    assert [q.target for q in muse.questions] == ["在電腦上玩 1 局遊戲"]


async def test_a_message_that_claims_the_wrong_origin(sides, clock):
    pc, _ = sides
    forged = TaskRequest(
        requester="pc", task_id="t-1", skill_id="game.play", catalog=CATALOG.version
    )
    envelope = Envelope(
        message_id="m-1", sender="muse", sent_at=clock(),
        expires_at=clock() + timedelta(hours=1), body=forged,
    )  # fmt: skip
    pc.end.exchange.take(envelope)
    assert pc.db.tasks.open() == [] and pc.asked == []
    assert not pc.end.exchange.take(envelope.model_copy(update={"sender": "pc"}))


async def test_the_greeting_is_plain_data(sides):
    pc, _ = sides
    assert Hello.model_validate_json(dump(pc.end.hello())) == pc.end.hello()
