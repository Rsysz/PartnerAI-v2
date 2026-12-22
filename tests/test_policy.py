"""P4: reminders on time, observations with restraint, remarks in between."""

import asyncio
from datetime import timedelta

import pytest

from partnerai.core.policy import GAP, SILENCE, Habit, Policy, Proposal, Situation
from partnerai.core.timers import Reminder, Reminders


class Values:
    def __init__(self):
        self.saved = {}

    def load(self, name):
        return self.saved.get(name)

    def save(self, name, value):
        self.saved[name] = value


class Room:
    def __init__(self, clock, phone=True):
        self.clock = clock
        self.said, self.phoned, self.spoken = [], [], []
        self.raised: set[str] = set()
        self.tried: list[str] = []
        self.accept, self.takes = True, 0.0
        self.at = Situation(place="active")
        self.values = Values()
        self.habit = Habit(self.values, clock)
        self.policy = Policy(
            self.at,
            self.habit,
            deliver=self.deliver,
            phone=self.phone if phone else None,
            already=lambda p: p.topic in self.raised,
            spoke=self.spoken.append,
            now=clock,
        )

    async def deliver(self, proposal):
        words = proposal.text or proposal.topic
        self.tried.append(words)
        if self.takes:
            await asyncio.sleep(self.takes)
        if self.accept:
            self.said.append(words)
        return self.accept

    async def phone(self, text):
        self.phoned.append(text)
        return True

    def observe(self, topic="new", minutes=10, **more):
        return self.policy.offer(
            Proposal(
                kind="observation",
                topic=topic,
                about=topic,
                expires_at=self.clock() + timedelta(minutes=minutes),
                **more,
            )
        )

    def remind(self, text="關火"):
        return self.policy.offer(
            Proposal(kind="reminder", topic="timer", text=text, due=self.clock())
        )

    async def for_(self, seconds):
        work = asyncio.create_task(self.policy.run())
        await asyncio.sleep(seconds)
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)


async def test_focus_holds_an_observation_but_not_a_reminder(clock):
    room = Room(clock)
    room.at.focus_until = clock() + timedelta(minutes=5)
    room.observe("build.done")
    room.remind()
    await room.for_(60)
    assert room.said == ["關火"]
    await room.for_(300)
    assert room.said == ["關火", "build.done"], "one fresh proposal after the focus ends"
    room.raised.add("build.done")
    again = room.observe("build.done")
    await room.for_(3)
    assert room.said == ["關火", "build.done"] and again.result() is False


async def test_a_reminder_rings_in_full_screen_and_an_observation_waits(clock):
    room = Room(clock)
    room.at.full, room.at.place = True, "full"
    room.observe()
    room.remind()
    await room.for_(10)
    assert room.said == ["關火"]
    room.at.full, room.at.place = False, "active"
    await room.for_(2)
    assert room.said == ["關火", "new"]


async def test_away_means_the_phone_and_only_once(clock):
    room = Room(clock)
    room.at.place = "away"
    room.observe()
    shown = room.remind()
    await room.for_(120)
    assert room.phoned == ["關火"] and room.said == [] and shown.result() is True


async def test_without_a_phone_a_reminder_waits_and_says_when_it_was(clock):
    room = Room(clock, phone=False)
    room.at.place = "away"
    room.remind()
    await room.for_(1800)
    assert room.said == []
    room.at.place = "active"
    await room.for_(2)
    assert room.said == ["關火（應該在 02:00 叫你，剛剛沒辦法說）"]


async def test_at_most_one_observation_in_twenty_minutes(clock):
    room = Room(clock)
    room.observe("new")
    room.observe("back", minutes=60)
    await room.for_(5)
    assert room.said == ["back"], "the more important one first"
    room.observe("new", minutes=60)
    await room.for_(GAP.total_seconds() - 10)
    assert room.said == ["back"]
    await room.for_(10)
    assert room.said == ["back", "new"]


async def test_not_while_they_are_talking_or_nobody_is_there(clock):
    room = Room(clock)
    room.at.talked_at = clock()
    room.observe(minutes=30)
    await room.for_(290)
    assert room.said == []
    room.at.idle = timedelta(seconds=90)
    await room.for_(60)
    assert room.said == []
    room.at.idle = timedelta(0)
    room.at.in_turn = True
    await room.for_(60)
    assert room.said == []
    room.at.in_turn = False
    await room.for_(2)
    assert room.said == ["new"]


async def test_old_news_is_dropped(clock):
    room = Room(clock)
    room.at.full = True
    shown = room.observe(minutes=10)
    await room.for_(601)
    room.at.full = False
    await room.for_(5)
    assert room.said == [] and shown.result() is False


async def test_the_turn_coordinator_may_decline(clock):
    room = Room(clock)
    room.accept = False
    room.observe()
    room.remind()
    await room.for_(5)
    assert room.tried == ["關火", "new", *["關火"] * 4], "the reminder tries every second"
    room.accept = True
    await room.for_(2)
    assert room.said == ["關火"]
    await room.for_(30)
    assert room.said == ["關火", "new"]


async def test_a_slow_remark_does_not_hold_up_a_reminder(clock):
    room = Room(clock)
    room.takes = 20
    room.observe()
    await room.for_(5)
    work = asyncio.create_task(room.policy.run())
    await asyncio.sleep(3)
    room.takes = 0
    room.remind()
    await asyncio.sleep(1)
    assert room.said == ["關火"]
    await asyncio.sleep(20)
    assert room.said == ["關火", "new"]
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


async def test_what_the_other_side_said_is_not_repeated(clock):
    room = Room(clock)
    room.raised.add("late")
    shown = room.observe("late")
    await room.for_(2)
    assert room.said == [] and shown.result() is False


async def test_switched_off_means_only_reminders(clock):
    room = Room(clock)
    room.at.speak_first = False
    room.at.talked_at = clock()
    room.observe()
    room.remind()
    await room.for_(4 * 3600)
    assert room.said == ["關火"]


async def test_remarks_have_their_own_short_cooldown(clock):
    room = Room(clock)
    for text in ("第一句", "第二句", "第三句"):
        room.policy.offer(
            Proposal(
                kind="remark",
                topic="game",
                text=text,
                expires_at=clock() + timedelta(minutes=2),
            )
        )
        await room.for_(2)
    assert room.said == ["第一句"]
    await room.for_(45)
    assert room.said == ["第一句", "第三句"], "a newer remark replaces the waiting one"


async def test_an_answer_waits_for_the_end_of_full_screen(clock):
    room = Room(clock)
    room.at.full = True
    room.policy.offer(Proposal(kind="answer", topic="calendar", text="10:30 週會"))
    await room.for_(600)
    assert room.said == []
    room.at.full = False
    await room.for_(2)
    assert room.said == ["10:30 週會"]


async def test_a_withdrawn_offer_is_never_said(clock):
    room = Room(clock)
    room.at.full = True
    offer = room.observe()
    offer.cancel()
    await room.for_(2)
    room.at.full = False
    await room.for_(2)
    assert room.said == []


# ── Habit ──


async def test_an_ignored_topic_rests_and_an_answer_brings_it_back(clock):
    room = Room(clock)
    for _ in range(4):
        room.habit.said("new")
        await asyncio.sleep(6 * 60)
    assert room.habit.tired("new") and not room.habit.tired("back")
    assert Habit(room.values, clock).tired("new"), "remembered after a restart"
    await asyncio.sleep(86400)
    assert not room.habit.tired("new"), "one more try after a day"
    room.habit.said("new")
    room.habit.answered()
    room.habit.said("new")
    await asyncio.sleep(6 * 60)
    assert not room.habit.tired("new")


async def test_quiet_please(clock):
    room = Room(clock)
    room.habit.heard("你好吵，安靜一點")
    shown = room.observe()
    await room.for_(2)
    assert room.said == [] and shown.result() is False
    assert room.habit.silence() is None
    await asyncio.sleep(2 * 3600)
    assert room.habit.silence() == timedelta(minutes=40)
    room.habit.heard("多跟我聊一點")
    assert room.habit.silence() == timedelta(minutes=20)


async def test_a_long_silence_is_broken(clock):
    room = Room(clock)
    room.at.talked_at = clock()
    await room.for_(19 * 60)
    assert room.said == []
    await room.for_(2 * 60)
    assert room.said == [SILENCE]
    room.at.idle = timedelta(minutes=2)
    await room.for_(3 * 3600)
    assert room.said == [SILENCE], "nobody is there"


# ── P5 · Reminders ──


class Shelf:
    def __init__(self):
        self.rows = {}

    def add(self, reminder):
        self.rows[reminder.reminder_id] = reminder

    def remove(self, reminder_id):
        self.rows.pop(reminder_id, None)

    def all(self):
        return sorted(self.rows.values(), key=lambda r: r.due)


def reminders(clock, shelf, rung):
    ids = iter(range(1, 100))

    async def ring(reminder: Reminder):
        rung.append((round((clock() - clock.start).total_seconds()), reminder.text))

    return Reminders(shelf, ring=ring, now=clock, new_id=lambda: f"r-{next(ids)}")


@pytest.mark.parametrize("restart", [False, True])
async def test_a_reminder_rings_once_on_time_also_after_a_restart(clock, restart):
    shelf, rung = Shelf(), []
    desk = reminders(clock, shelf, rung)
    work = asyncio.create_task(desk.run())
    await asyncio.sleep(1)
    desk.set(clock() + timedelta(minutes=3), "泡麵")
    await asyncio.sleep(60)
    if restart:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        work = asyncio.create_task(reminders(clock, shelf, rung).run())
    await asyncio.sleep(600)
    assert rung == [(181, "泡麵")] and shelf.all() == []
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


async def test_an_earlier_reminder_is_noticed_while_waiting(clock):
    shelf, rung = Shelf(), []
    desk = reminders(clock, shelf, rung)
    work = asyncio.create_task(desk.run())
    desk.set(clock() + timedelta(minutes=30), "後面的")
    await asyncio.sleep(1)
    desk.set(clock() + timedelta(seconds=9), "前面的")
    await asyncio.sleep(20)
    assert rung == [(10, "前面的")]
    assert desk.cancel_all() == 1
    await asyncio.sleep(3600)
    assert len(rung) == 1
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)
