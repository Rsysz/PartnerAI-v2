"""B5: one scheduler owns the GPU. The user goes first and memory never runs over."""

import asyncio
from datetime import timedelta

import pytest

from partnerai.core.card import Card, Loan
from partnerai.core.models import Ability, Models, Priority, Unavailable
from tests.support import settle

CHAT: Ability["Fake"] = Ability("chat")
VISION: Ability["Fake"] = Ability("vision")
DRAW: Ability["Fake"] = Ability("draw")
HEAR: Ability["Fake"] = Ability("hear")
SPEAK: Ability["Fake"] = Ability("speak")
USER, TASK, LOOK, SPARE = Priority


class Fake:
    """A model program that takes ten seconds to load."""

    def __init__(self, name, *abilities, memory=7000, slots=2, keep=600, broken=False):
        self.name, self.abilities = name, frozenset(abilities)
        self.memory, self.slots, self.keep = memory, slots, timedelta(seconds=keep)
        self.alive, self.broken = False, broken
        self.log = []

    async def load(self):
        self.log.append("load")
        await asyncio.sleep(10)
        if self.broken:
            raise OSError("no such file")
        self.alive = True

    async def unload(self):
        await asyncio.sleep(1)
        self.alive = False
        self.log.append("unload")


class Bench:
    def __init__(self, clock, *engines, budget=12_000):
        self.engines, self.done, self.states = engines, [], []
        self.models = Models(engines, budget=budget, now=clock, changed=self.states.append)
        self.jobs = []

    def job(self, name, ability, priority, seconds=5.0, steps=1, **options):
        async def work():
            try:
                async with self.models.use(ability, priority, **options) as lease:
                    self.done.append(f"{name}:{lease.engine.name}")
                    assert sum(e.memory for e in self.engines if e.alive) <= 12_000
                    for _ in range(steps):
                        await asyncio.sleep(seconds)
                        await lease.checkpoint()
                    assert lease.engine.alive
                    self.done.append(f"{name} done")
            except Unavailable as err:
                self.done.append(f"{name} {err}")

        self.jobs.append(asyncio.create_task(work()))
        return self.jobs[-1]

    async def finish(self):
        await asyncio.gather(*self.jobs)
        await self.models.close()


async def test_one_load_serves_everyone_in_the_free_slots(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    for name in "abc":
        bench.job(name, CHAT, USER)
    await bench.finish()
    assert bench.done == ["a:chat", "b:chat", "a done", "b done", "c:chat", "c done"]
    assert chat.log == ["load", "unload"]


async def test_the_user_stops_an_observation_but_not_a_running_task(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    bench.job("move", CHAT, TASK, 30)
    bench.job("look", CHAT, LOOK)
    await asyncio.sleep(20)
    bench.job("hi", CHAT, USER, 5)
    bench.job("next", CHAT, TASK, 5)
    await bench.finish()
    assert bench.done == [
        "move:chat", "hi:chat", "hi done", "next:chat", "next done", "move done", "look:chat",
        "look done",
    ]  # fmt: skip


async def test_a_running_observation_is_stopped_at_once(clock):
    bench = Bench(clock, Fake("chat", "chat", slots=1))
    bench.job("look", CHAT, LOOK, 60)
    await asyncio.sleep(15)
    began = clock()
    await bench.job("hi", CHAT, USER, 0)
    assert clock() == began, "no waiting for the observation"
    await bench.finish()
    assert bench.done == ["look:chat", "look preempted", "hi:chat", "hi done"]


async def test_a_long_job_gives_way_at_its_checkpoint_and_continues(clock):
    draw, chat = Fake("draw", "draw", slots=1), Fake("chat", "chat")
    bench = Bench(clock, draw, chat)
    bench.job("picture", DRAW, SPARE, 20, steps=3, pausable=True)
    await asyncio.sleep(15)  # in the first step
    bench.job("hi", CHAT, USER, 5)
    await bench.finish()
    assert bench.done == ["picture:draw", "hi:chat", "hi done", "picture done"]
    assert draw.log == ["load", "unload", "load", "unload"], "both do not fit into 12 GB"


async def test_the_whole_card_is_lent_only_after_two_quiet_minutes(clock):
    chat = Fake("chat", "chat")
    models = Models([chat, Card(12000)], budget=12000, now=clock)
    loan = Loan(models)
    async with models.use(CHAT, USER):
        pass
    assert await loan.want() == "wait"
    await asyncio.sleep(119)
    assert chat.alive and await loan.want() == "wait"
    await asyncio.sleep(2)  # one second to unload
    assert not chat.alive and await loan.want() == "go"
    with pytest.raises(Unavailable, match="yielding"):
        async with models.use(CHAT, LOOK):
            pytest.fail("a look interrupted the drawing")
    assert await loan.want() == "go"
    models.prepare(CHAT, USER)
    await settle()
    assert await loan.want() == "give" and not chat.alive
    await loan.free()
    await asyncio.sleep(11)
    assert chat.alive and await loan.want() == "wait"
    await models.close()


async def test_quitting_ends_a_loan_even_while_the_card_is_out(clock):
    models = Models([Card(12000)], budget=12000, now=clock)
    loan = Loan(models)
    assert await loan.want() == "go"
    await models.close()


async def test_the_least_recently_used_model_leaves_first(clock):
    old, new = Fake("old", "chat", memory=4000), Fake("new", "vision", memory=4000)
    big = Fake("big", "draw", memory=8000)
    bench = Bench(clock, old, new, big)
    await bench.job("a", CHAT, USER)
    await bench.job("b", VISION, USER)
    await bench.job("c", DRAW, USER)
    assert (old.alive, new.alive, big.alive) == (False, True, True)
    await bench.finish()


async def test_a_loaded_engine_with_the_ability_is_preferred(clock):
    small, large = Fake("small", "chat"), Fake("large", "chat", "vision", memory=9000)
    bench = Bench(clock, small, large)
    await bench.job("picture", VISION, USER)
    await bench.job("text", CHAT, USER)
    await bench.finish()
    assert bench.done[2] == "text:large" and small.log == []


async def test_a_small_model_stays_when_the_large_one_makes_room(clock):
    voice, chat = Fake("voice", "speak", memory=2000), Fake("chat", "chat", memory=7000)
    bench = Bench(clock, voice, chat, Fake("eyes", "vision", memory=8000), budget=10_000)
    await bench.job("say", SPEAK, USER, 1)
    await bench.job("hi", CHAT, USER, 1)
    await bench.job("look", VISION, USER, 1)
    assert voice.alive and not chat.alive, "it was used longest ago, but it is not in the way"
    await bench.finish()


async def test_a_model_that_is_needed_soon_loads_already(clock):
    voice = Fake("voice", "speak", memory=2000)
    bench = Bench(clock, voice, Fake("draw", "draw", broken=True))
    assert bench.models.offers(SPEAK) and not bench.models.offers(HEAR)
    bench.models.prepare(SPEAK, USER)
    bench.models.prepare(HEAR, USER)
    bench.models.prepare(DRAW, USER)
    await asyncio.sleep(25)
    assert voice.alive and bench.models.loaded(SPEAK), "the other two fail in silence"
    bench.job("say", SPEAK, USER, 1)
    await asyncio.sleep(1.5)
    assert bench.done == ["say:voice", "say done"]
    await bench.finish()


async def test_a_busy_model_is_never_unloaded(clock):
    chat, draw = Fake("chat", "chat"), Fake("draw", "draw")
    bench = Bench(clock, chat, draw)
    bench.job("move", CHAT, TASK, 30)
    await asyncio.sleep(12)
    bench.job("picture", DRAW, USER, 5)
    await bench.finish()
    assert bench.done == ["move:chat", "move done", "picture:draw", "picture done"]


async def test_planning_never_loads_a_model(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    await bench.job("plan", CHAT, LOOK, load=False)
    await bench.job("hi", CHAT, USER)
    await bench.job("plan", CHAT, LOOK, load=False)
    assert bench.done == ["plan not_loaded", "hi:chat", "hi done", "plan:chat", "plan done"]
    await bench.finish()


async def test_expired_work_is_skipped(clock):
    bench = Bench(clock, Fake("chat", "chat", slots=1))
    bench.job("hi", CHAT, USER, 60)
    bench.job("look", CHAT, LOOK, expires_at=clock() + timedelta(seconds=30))
    bench.job("late", CHAT, USER, expires_at=clock())
    await asyncio.sleep(31)
    assert bench.done == ["late expired", "hi:chat", "look expired"]
    await bench.finish()


async def test_another_program_needs_the_gpu(clock):
    chat, hear = Fake("chat", "chat"), Fake("hear", "hear", memory=0)
    bench = Bench(clock, chat, hear)
    bench.job("look", CHAT, LOOK, 60)
    await asyncio.sleep(15)
    bench.models.step_back("遊戲")
    await asyncio.sleep(2)
    assert not chat.alive and bench.done == ["look:chat", "look preempted"]
    await bench.job("look", CHAT, LOOK)
    assert bench.done[-1] == "look yielding"
    await bench.job("listen", HEAR, SPARE)
    assert bench.done[-1] == "listen done", "the CPU is not affected"
    work = asyncio.create_task(bench.models.run())
    await bench.job("hi", CHAT, USER)
    assert bench.done[-1] == "hi done" and chat.alive, "the user is always answered"
    await asyncio.sleep(100)
    assert chat.alive, "another sentence may follow"
    await asyncio.sleep(40)
    assert not chat.alive
    bench.models.step_back(None)
    await bench.job("look", CHAT, LOOK)
    assert bench.done[-1] == "look done"
    work.cancel()
    await bench.finish()
    await asyncio.gather(work, return_exceptions=True)


async def test_unused_models_leave_after_a_while(clock):
    chat = Fake("chat", "chat", keep=600)
    bench = Bench(clock, chat)
    work = asyncio.create_task(bench.models.run())
    await bench.job("hi", CHAT, USER)
    await asyncio.sleep(590)
    assert chat.alive
    await asyncio.sleep(30)
    assert not chat.alive
    work.cancel()
    await bench.finish()
    await asyncio.gather(work, return_exceptions=True)


async def test_a_failed_load_frees_the_gpu(clock):
    broken, chat = Fake("broken", "vision", broken=True), Fake("chat", "chat")
    bench = Bench(clock, broken, chat)
    await bench.job("picture", VISION, USER)
    await bench.job("hi", CHAT, USER)
    assert bench.done == ["picture load_failed:broken", "hi:chat", "hi done"]
    assert broken.log == ["load", "unload"]
    await bench.finish()


async def test_a_failure_inside_a_job_frees_the_gpu(clock):
    bench = Bench(clock, Fake("chat", "chat", slots=1))
    with pytest.raises(ValueError):
        async with bench.models.use(CHAT, USER):
            raise ValueError
    await bench.job("hi", CHAT, USER)
    assert bench.done == ["hi:chat", "hi done"]
    await bench.finish()


async def test_a_crashed_model_is_loaded_again(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    await bench.job("a", CHAT, USER)
    chat.alive = False
    await bench.job("b", CHAT, USER)
    assert bench.done[-1] == "b done" and chat.log == ["load", "load"]
    await bench.finish()


async def test_loading_goes_on_when_the_first_asker_leaves(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    bench.job("look", CHAT, LOOK)
    await asyncio.sleep(5)
    bench.job("hi", CHAT, USER)
    await bench.finish()
    assert bench.done == ["look preempted", "hi:chat", "hi done"]
    assert chat.log == ["load", "unload"]


async def test_cancelling_the_caller_gives_the_place_back(clock):
    bench = Bench(clock, Fake("chat", "chat", slots=1))
    first = bench.job("a", CHAT, USER, 60)
    waiting = bench.job("b", CHAT, USER)
    await asyncio.sleep(15)
    waiting.cancel()
    first.cancel()
    await asyncio.gather(first, waiting, return_exceptions=True)
    bench.jobs.clear()
    await bench.job("c", CHAT, USER)
    assert bench.done == ["a:chat", "c:chat", "c done"]
    await bench.finish()


async def test_closing_while_a_model_loads(clock):
    chat = Fake("chat", "chat")
    bench = Bench(clock, chat)
    bench.job("hi", CHAT, USER)
    await asyncio.sleep(5)
    await bench.models.close()
    await settle()
    assert bench.done == ["hi closed"] and chat.log == ["load", "unload"]
    await bench.job("late", CHAT, USER)
    assert bench.done[-1] == "late closed"


async def test_the_desktop_learns_what_the_user_waits_for(clock):
    bench = Bench(clock, Fake("chat", "chat"))
    bench.job("look", CHAT, LOOK, 1)
    await asyncio.sleep(12)
    assert bench.states == [], "observations stay invisible"
    await bench.job("hi", CHAT, USER)
    bench.models.step_back("遊戲")
    await bench.job("hi", CHAT, USER)
    assert bench.states == ["thinking", "idle", "yielding", "loading", "thinking", "yielding"]
    await bench.finish()


def test_a_model_larger_than_the_gpu_is_refused():
    with pytest.raises(ValueError):
        Models([Fake("huge", "chat", memory=20_000)], budget=12_000, now=lambda: None)
