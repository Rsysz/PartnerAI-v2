"""X2, X3 and approvals: what crosses, who wins, and which answer counts."""

import asyncio
from datetime import timedelta

import pytest

from partnerai.core.approvals import Approvals, Device
from partnerai.core.contracts import ApprovalAnswer, Presence
from partnerai.core.presence import Initiative, Whereabouts
from partnerai.core.records import Records
from tests.support import settle


class MemoryStore:
    def __init__(self):
        self.rows = {}

    def get(self, record_id):
        return self.rows.get(record_id)

    def put(self, record):
        self.rows[record.record_id] = record

    def all(self):
        return sorted(self.rows.values(), key=lambda r: r.created_at)


class Memory:
    def __init__(self, side, clock):
        self.sent, self.asked, self.allow = [], [], True
        self.ids = iter(range(1, 100))
        self.store = MemoryStore()
        self.records = Records(
            side,
            self.store,
            send=self.sent.append,
            ask=self.ask,
            now=clock,
            new_id=lambda: f"{side}-{next(self.ids)}",
        )

    async def ask(self, record):
        self.asked.append(record.text)
        await asyncio.sleep(0)
        return self.allow

    def texts(self):
        return [r.text for r in self.records.live()]


def deliver(source: Memory, target: Memory, *, again: bool = False) -> None:
    side = "pc" if source.records._side == "pc" else "muse"
    for message in source.sent:
        target.records.receive(message, side)
    if not again:
        source.sent.clear()


async def test_a_milestone_crosses_once_without_a_question(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    await pc.records.add("milestone", "完成第一個 Spine 骨架")
    deliver(pc, muse, again=True)
    deliver(pc, muse)
    assert muse.texts() == ["完成第一個 Spine 骨架"]
    assert pc.asked == [] and muse.sent == []
    assert pc.records.digest() == muse.records.digest()


async def test_a_preference_waits_for_the_user_and_shows_its_exact_text(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    pc.allow = False
    await pc.records.add("preference", "不吃香菜")
    assert pc.asked == ["不吃香菜"] and pc.sent == []
    assert pc.texts() == ["不吃香菜"], "it stays here"
    pc.allow = True
    await pc.records.add("preference", "咖啡要冰的")
    deliver(pc, muse)
    assert muse.texts() == ["咖啡要冰的"]


async def test_the_later_correction_wins_on_both_sides(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    todo = await pc.records.add("todo", "週五交報告")
    deliver(pc, muse)
    await asyncio.sleep(60)
    await pc.records.correct(todo.record_id, "週四交報告")
    await asyncio.sleep(60)
    await muse.records.correct(todo.record_id, "週三交報告")
    from_pc, from_muse = list(pc.sent), list(muse.sent)
    for message in from_muse:
        pc.records.receive(message, "muse")
    for message in from_pc:
        muse.records.receive(message, "pc")
    assert pc.texts() == muse.texts() == ["週三交報告"]
    assert pc.records.digest() == muse.records.digest()


async def test_only_correctable_kinds_change(clock):
    pc = Memory("pc", clock)
    milestone = await pc.records.add("milestone", "看完第一季")
    with pytest.raises(ValueError):
        await pc.records.correct(milestone.record_id, "看完第二季")


async def test_a_withdrawal_removes_the_text_and_an_old_copy_cannot_restore_it(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    todo = await pc.records.add("todo", "訂旅館")
    old_copy = pc.sent[0]
    deliver(pc, muse)
    await asyncio.sleep(60)
    muse.records.withdraw(todo.record_id)
    deliver(muse, pc)
    assert pc.records.receive(old_copy, "pc") is False
    assert muse.records.receive(old_copy, "pc") is False
    assert pc.texts() == muse.texts() == []
    assert all("訂旅館" not in repr(m.store.rows) for m in (pc, muse))
    assert pc.records.digest() == muse.records.digest()


async def test_a_refused_correction_removes_the_outdated_text_over_there(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    rule = await pc.records.add("rule", "晚上不要傳訊息")
    deliver(pc, muse)
    await asyncio.sleep(60)
    pc.allow = False
    await pc.records.correct(rule.record_id, "十一點後不要傳訊息")
    deliver(pc, muse)
    assert pc.texts() == ["十一點後不要傳訊息"] and muse.texts() == []
    assert pc.records.digest() == muse.records.digest()


async def test_a_lost_message_is_repaired(clock):
    pc, muse = Memory("pc", clock), Memory("muse", clock)
    first = await pc.records.add("todo", "繳電話費")
    deliver(pc, muse)
    await asyncio.sleep(1)
    pc.records.withdraw(first.record_id)
    await pc.records.add("todo", "買貓砂")
    pc.sent.clear()  # both messages get lost
    assert pc.records.digest() != muse.records.digest()
    pc.records.send_all()
    muse.records.send_all()
    deliver(pc, muse)
    deliver(muse, pc)
    assert pc.texts() == muse.texts() == ["買貓砂"]
    assert pc.records.digest() == muse.records.digest()


async def test_an_open_question_is_asked_again_after_a_restart(clock):
    pc = Memory("pc", clock)
    never = asyncio.Event()

    async def hang(record):
        await never.wait()

    pc.records._ask = hang
    work = asyncio.create_task(pc.records.add("fact", "妹妹五號來"))
    await settle()
    work.cancel()
    pc.records._ask = pc.ask
    await pc.records.resume()
    assert pc.asked == ["妹妹五號來"] and len(pc.sent) == 1


# ── Presence ──


async def test_a_new_place_counts_after_a_minute(clock):
    here = Whereabouts(clock)
    assert here.saw(idle=timedelta(0), full=False), "the first look counts at once"
    assert not here.saw(idle=timedelta(0), full=True)
    await asyncio.sleep(30)
    here.saw(idle=timedelta(0), full=False)
    await asyncio.sleep(40)
    assert not here.saw(idle=timedelta(0), full=False) and here.place == "active"
    here.saw(idle=timedelta(0), full=True)
    await asyncio.sleep(61)
    assert here.saw(idle=timedelta(0), full=True) and here.place == "full"
    assert (clock() - here.since).total_seconds() == 61, "since says when it really began"


async def test_behind_the_lock_screen_nobody_is_there(clock):
    here = Whereabouts(clock)
    here.saw(idle=timedelta(0), full=False)
    here.saw(idle=timedelta(0), full=False, locked=True)
    await asyncio.sleep(61)
    assert here.saw(idle=timedelta(0), full=False, locked=True) and here.place == "away"


async def test_an_old_report_says_nothing_about_now(clock):
    muse = Initiative("muse", clock)
    muse.heard(Presence(place="active", since=clock(), seen_at=clock()))
    assert muse.place == "active"
    await asyncio.sleep(13 * 60)
    assert muse.place is None


async def test_a_topic_one_side_raised_is_known_on_the_other(clock):
    pc, muse = Initiative("pc", clock), Initiative("muse", clock)
    muse.heard(pc.spoke("report.due"))
    assert muse.already("report.due", timedelta(hours=1))
    assert not muse.already("lunch", timedelta(hours=1))
    await asyncio.sleep(2 * 3600)
    assert not muse.already("report.due", timedelta(hours=1))


# ── Approvals ──


def approvals(clock, shown, closed, life=90):
    ids = iter(range(1, 100))
    return Approvals(
        now=clock,
        new_id=lambda: f"a-{next(ids)}",
        device=lambda: Device(timedelta(seconds=life), shown.append, closed.append),
    )


async def test_an_answer_counts_once_and_only_for_that_action(clock):
    shown, closed = [], []
    desk = approvals(clock, shown, closed)
    asking = asyncio.create_task(desk.ask("muse", "game.play", "玩 1 局"))
    await settle()
    (request,) = shown
    assert desk.open == request
    forged = ApprovalAnswer(approval_id=request.approval_id, digest="0" * 64, approved=True)
    real = ApprovalAnswer(approval_id=request.approval_id, digest=request.digest, approved=True)
    assert not desk.answer(forged)
    assert desk.answer(real)
    assert not desk.answer(real), "the same answer does not count twice"
    assert await asking == "approved" and closed == ["a-1"] and desk.open is None
    second = asyncio.create_task(desk.ask("muse", "game.play", "玩 1 局"))
    await settle()
    assert not desk.answer(real), "an old answer does not approve the next question"
    await asyncio.sleep(91)
    assert await second == "expired"


async def test_questions_come_one_at_a_time(clock):
    shown, closed = [], []
    desk = approvals(clock, shown, closed)
    both = asyncio.gather(desk.ask("pc", "a", "第一件"), desk.ask("pc", "b", "第二件"))
    await settle()
    assert [r.target for r in shown] == ["第一件"]
    await asyncio.sleep(100)
    assert [r.target for r in shown] == ["第一件", "第二件"]
    assert shown[1].expires_at - clock() == timedelta(seconds=80), "its time starts when shown"
    assert await both == ["expired", "expired"]
