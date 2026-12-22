"""P1 to P3: the agent decides when to look, reads only what is granted, and may stay quiet."""

import asyncio
from datetime import timedelta

import pytest

from partnerai.core.contracts import ObservationPlan, Sample, Source
from partnerai.core.models import Unavailable
from partnerai.core.observing import (
    HOURLY_IMAGES,
    ActivityRules,
    Interpreter,
    Judgement,
    Observer,
    Planner,
    Reader,
    Seen,
)
from tests.support import settle

BUILD = Source(source_id="window:7", kind="window", label="build")
SCREEN = Source(source_id="screen:1", kind="screen", label="主螢幕")
ACTIVITY = Source(source_id="activity", kind="activity", label="使用中的程式")
SECOND, MINUTE = timedelta(seconds=1), timedelta(minutes=1)


def seen(app="code.exe", title="home.py", idle=0.0, full=False) -> Seen:
    return Seen(app, title, timedelta(seconds=idle), full)


class Model:
    """Plans and judgements in advance. `None` means that no model is loaded."""

    def __init__(self, plans=(), judgements=()):
        self.plans, self.judgements = list(plans), list(judgements)
        self.offered, self.judged = [], []

    async def plan(self, sources, memos):
        self.offered.append([s.source_id for s in sources])
        if not self.plans or self.plans[0] is None:
            raise Unavailable
        return self.plans.pop(0)

    async def judge(self, look):
        self.judged.append(look)
        if not self.judgements:
            return Judgement("建置中", "running")
        found = self.judgements.pop(0)
        if found is None:
            raise Unavailable
        return found


class World:
    def __init__(self, clock, model, *sources):
        self.clock, self.model = clock, model
        self.granted = {s.source_id: s for s in sources}
        self.requests, self.offers, self.private = [], [], set()
        self.now_seen = seen()
        self.problem = None
        self.delay = 0.0
        self.on_request = lambda: None
        ids = iter(range(1, 10_000))
        new_id = lambda: f"o-{next(ids)}"  # noqa: E731
        self.observer = Observer(
            Planner(model, now=clock, new_id=new_id),
            Reader(grants=lambda: self.granted, request=self.request, view=self, now=clock),
            Interpreter("Jack", model, local=lambda at: at),
            sources=lambda: list(self.granted.values()),
            offer=self.offers.append,
            now=clock,
            new_id=new_id,
        )

    async def request(self, message):
        self.requests.append((round(self.clock.start.timestamp()), message))
        self.on_request()
        if self.delay:
            await asyncio.sleep(self.delay)
        return Sample(
            observation_id=message.observation_id,
            source_id=message.source_id,
            image="anBlZw==" if message.capture and not self.problem else None,
            problem=self.problem,
        )

    def look(self):
        return self.now_seen

    def is_private(self, source):
        return source.source_id in self.private

    def asked(self):
        return [message.source_id for _, message in self.requests]

    async def for_(self, seconds):
        work = asyncio.create_task(self.observer.run())
        await asyncio.sleep(seconds)
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)


# ── P1 and the loop ──


async def test_the_model_chooses_source_and_time_without_any_event(clock):
    model = Model([(BUILD.source_id, 30 * SECOND), (BUILD.source_id, 45 * SECOND)])
    world = World(clock, model, SCREEN, BUILD)
    await world.for_(31)
    assert world.asked() == ["window:7"], "read once, after 30 s, and never the screen"
    again = World(clock, Model([(BUILD.source_id, 30 * SECOND)] * 9), SCREEN, BUILD)
    await again.for_(29)
    assert again.asked() == []


async def test_unchanged_frames_cause_another_plan_and_no_proposal(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)] * 3)
    world = World(clock, model, BUILD)
    await world.for_(61)
    assert len(world.requests) == 2 and len(model.offered) == 3 and world.offers == []


RUNNING, DONE = Judgement("建置中", "running"), Judgement("建置成功", "done")
FAILED, PLAIN = Judgement("找不到名稱", "failed"), Judgement("看文章", "plain")


async def test_work_that_was_seen_running_is_news_when_it_ends(clock):
    world = World(clock, Model([(BUILD.source_id, 30 * SECOND)] * 2, [RUNNING, DONE]), BUILD)
    await world.for_(61)
    (offer,) = world.offers
    assert (offer.kind, offer.topic, offer.text) == ("observation", "seen.done", None)
    assert offer.about == "Jack 的「build」跑完了：建置成功"
    assert offer.source == world.requests[1][1].observation_id, "its origin is known"
    assert offer.expires_at - clock.start == timedelta(seconds=60) + timedelta(minutes=10)


@pytest.mark.parametrize(
    ("states", "news"),
    [
        ([DONE, DONE], []),  # it ended before anybody looked
        ([RUNNING, DONE, DONE, DONE], ["seen.done"]),
        ([RUNNING, None, FAILED], ["seen.failed"]),  # no model in between
        ([RUNNING, RUNNING, PLAIN, DONE], []),  # he already looked at something else
        ([RUNNING, DONE, RUNNING, FAILED], ["seen.done", "seen.failed"]),
        ([PLAIN, PLAIN], []),
    ],
)
async def test_only_a_change_is_news(clock, states, news):
    looks = [(BUILD.source_id, 30 * SECOND)] * len(states)
    world = World(clock, Model(looks, states), BUILD)
    await world.for_(30 * len(states) + 1)
    assert [offer.topic for offer in world.offers] == news


async def test_two_windows_do_not_mix_their_states(clock):
    looks = [(BUILD.source_id, 30 * SECOND), (SCREEN.source_id, 30 * SECOND)]
    world = World(clock, Model(looks, [RUNNING, DONE]), BUILD, SCREEN)
    await world.for_(61)
    assert world.offers == []


@pytest.mark.parametrize("choice", [None, ("window:99", 30 * SECOND)])
async def test_without_a_usable_plan_fixed_rules_pick_a_granted_source(clock, choice):
    world = World(clock, Model([choice] * 9), SCREEN, ACTIVITY)
    await world.for_(61)
    assert world.asked() == ["activity"]
    assert world.requests[0][1].capture is False, "activity needs no picture"


async def test_the_wait_stays_within_its_limits(clock):
    planner = Planner(
        Model([(BUILD.source_id, timedelta(0)), (BUILD.source_id, timedelta(days=9))]),
        now=clock,
        new_id=lambda: "o-1",
    )
    assert [(await planner.next([BUILD], [])).after_ms for _ in range(2)] == [15_000, 1_800_000]


async def test_images_have_an_hourly_budget_and_activity_does_not(clock):
    model = Model([(BUILD.source_id, 15 * SECOND)] * 9)
    planner = Planner(model, now=clock, new_id=lambda: "o-1")
    for _ in range(HOURLY_IMAGES):
        planner.read(BUILD)
    await asyncio.sleep(600)
    assert (await planner.next([BUILD], [])).after_ms == 50 * 60 * 1000
    model.plans = [(ACTIVITY.source_id, 15 * SECOND)]
    assert (await planner.next([ACTIVITY], [])).after_ms == 15_000


async def test_an_event_wakes_the_plan_early_but_only_for_a_granted_source(clock):
    world = World(clock, Model([(BUILD.source_id, 600 * SECOND)] * 9), BUILD, ACTIVITY)
    work = asyncio.create_task(world.observer.run())
    await asyncio.sleep(1)
    world.observer.changed("page")
    await asyncio.sleep(30)
    assert world.asked() == [], "an ungranted source is not read"
    for _ in range(10):
        world.observer.changed("activity")
        await asyncio.sleep(0.2)
    await asyncio.sleep(10)
    assert world.asked() == ["activity"], "a burst causes one read"
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


# ── P2 ──


async def test_revoking_before_the_timer_means_no_read(clock):
    world = World(clock, Model([(BUILD.source_id, 30 * SECOND)] * 9), BUILD)
    work = asyncio.create_task(world.observer.run())
    await asyncio.sleep(20)
    world.granted.clear()
    world.observer.reconsider()
    await asyncio.sleep(3600)
    assert world.requests == []
    world.granted[BUILD.source_id] = BUILD
    world.observer.reconsider()
    await asyncio.sleep(31)
    assert world.asked() == ["window:7"], "granting it again continues"
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


async def test_revoking_during_a_read_drops_the_result(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)] * 9)
    world = World(clock, model, BUILD)
    world.on_request = world.granted.clear
    world.delay = 1
    await world.for_(40)
    assert len(world.requests) == 1 and model.judged == []


async def test_a_closed_window_is_not_replaced_by_the_screen(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)])
    world = World(clock, model, SCREEN, BUILD)
    world.problem = "closed"
    await world.for_(35)
    assert world.asked() == ["window:7"] and model.judged == []


async def test_a_private_window_is_never_requested(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)] * 9)
    world = World(clock, model, BUILD)
    world.private.add(BUILD.source_id)
    await world.for_(200)
    assert world.requests == [] and model.judged == []


async def test_a_window_that_turns_private_during_the_read_is_dropped(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)])
    world = World(clock, model, BUILD)
    world.on_request = lambda: world.private.add(BUILD.source_id)
    await world.for_(35)
    assert len(world.requests) == 1 and model.judged == []


async def test_a_desktop_that_does_not_answer_is_no_sample(clock):
    reader = Reader(
        grants=lambda: {BUILD.source_id: BUILD},
        request=lambda message: asyncio.sleep(3600),
        view=World(clock, Model()),
        now=clock,
    )
    plan = ObservationPlan(observation_id="o-1", source_id=BUILD.source_id, after_ms=0)
    assert await reader.read(plan) is None


async def test_a_sample_for_another_observation_does_not_count(clock):
    async def stale(message):
        return Sample(observation_id="o-0", source_id=message.source_id, image="anBlZw==")

    reader = Reader(
        grants=lambda: {BUILD.source_id: BUILD},
        request=stale,
        view=World(clock, Model()),
        now=clock,
    )
    plan = ObservationPlan(observation_id="o-1", source_id=BUILD.source_id, after_ms=0)
    assert await reader.read(plan) is None


async def test_a_failing_model_does_not_end_the_loop(clock):
    model = Model([(BUILD.source_id, 30 * SECOND)] * 9)

    async def broken(look):
        raise RuntimeError("no answer")

    world = World(clock, model, BUILD)
    model.judge = broken
    await world.for_(100)
    assert len(world.requests) == 2


# ── P3 · v1's watch.py cases ──


class Day:
    """Feeds one look per minute, like the fixed plan does."""

    def __init__(self, clock):
        self.rules = ActivityRules("Jack")
        self.at = clock.start.replace(hour=12)
        self.step(seen())  # the first program after a start

    def step(self, look, after=MINUTE):
        self.at += after
        return self.rules.notice(look, self.at)

    def use(self, minutes, **what):
        found = [self.step(seen(**what)) for _ in range(minutes)]
        return [f for f in found if f]


def test_coming_back_after_a_while(clock):
    day = Day(clock)
    assert day.step(seen(idle=20 * 60)) is None
    topic, about = day.step(seen(app="chrome.exe", title="YouTube"))
    assert topic == "back" and "20 分鐘後回來" in about and "YouTube" in about


def test_a_new_program_only_once_a_day(clock):
    day = Day(clock)
    assert day.step(seen(app="blender.exe"))[0] == "new"
    assert day.step(seen()) is None and day.step(seen(app="blender.exe")) is None
    day.at += timedelta(days=1)
    day.step(seen())
    assert day.step(seen(app="blender.exe"))[0] == "new"


def test_one_program_for_too_long_is_said_once(clock):
    found = Day(clock).use(200)
    assert [topic for topic, _ in found] == ["long"] and "1 小時 30 分" in found[0][1]


def test_a_quick_look_elsewhere_still_counts_as_the_same_stretch(clock):
    day = Day(clock)
    day.use(60)
    day.use(3, app="chrome.exe")
    assert day.use(35)[0][0] == "long"


def test_a_long_time_elsewhere_or_away_or_asleep_starts_over(clock):
    day = Day(clock)
    day.use(80)
    day.use(10, app="chrome.exe")
    assert day.use(60) == []
    day.step(seen(idle=20 * 60))
    assert [t for t, _ in day.use(60)] == ["back"]
    day.step(seen(), after=timedelta(hours=8))
    assert day.use(25) == [], "a sleeping PC is not time in use"


def test_late_at_night_once(clock):
    day = Day(clock)
    day.at = clock.start.replace(hour=1, minute=30)
    assert [topic for topic, _ in day.use(40)] == ["late"]


def test_her_own_window_and_a_hidden_one(clock):
    day = Day(clock)
    assert day.step(seen(app="electron.exe", title="PartnerAI")) is None
    assert day.step(seen(app="", title="")) is None
    day.step(seen(idle=20 * 60))
    assert "看不到內容" in day.step(seen(app="", title=""))[1]


async def test_settle_leaves_nothing_running(clock):
    await settle()
