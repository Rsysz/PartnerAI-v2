"""B1, B2 and B6: one turn at a time, the user first, and only checked actions."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import Field

from partnerai.core.catalog import Fields
from partnerai.core.commands import Commands, Deed
from partnerai.core.contracts import OutfitChange, RigAbilities, TaskResult, UserInput
from partnerai.core.models import Models, Priority, Unavailable
from partnerai.core.policy import Proposal
from partnerai.core.records import Records
from partnerai.core.speech import Sound, Style, Voice
from partnerai.core.tasks import Refused, Uncertain
from partnerai.core.timers import Reminders
from partnerai.core.tools import Tool, Tools
from partnerai.core.touch import Quip
from partnerai.core.turns import Clothes, Draft, Said, Turns, mood
from partnerai.skills import CATALOG
from partnerai.skills.sound import MEDIA, MediaOutput, SoundWorker
from partnerai.skills.sound import Player as Music
from tests.support import Desk, Mouth, Player, first_free, pc, settle

TAIPEI = timezone(timedelta(hours=8))
RIG = RigAbilities(
    version="v1",
    animations=["wave", "nod", "bow"],
    emotions=[],
    outfits=["coat", "accessories"],
    worn=["coat"],
)


class Speaker:
    """Answers with fixed drafts, one second apart."""

    def __init__(self):
        self.talks = []
        self.next = [Draft("嗨", "happy", "wave"), Draft("嗨，回來啦", "happy", "wave")]
        self.fails = None
        self.skill = None
        self.change = None
        self.offered = []
        self.words, self.right = [], lambda memory: True

    async def wanted(self, text, skills):
        self.offered.append(list(skills))
        return self.skill

    async def dress(self, text, outfits):
        self.offered.append(outfits)
        return self.change

    async def related(self, text):
        self.offered.append(text)
        return self.words

    async def meant(self, text, memories):
        return [memory for memory in memories if self.right(memory)]

    async def speak(self, talk, show):
        self.talks.append(talk)
        if self.fails:
            raise self.fails
        for draft in self.next:
            await asyncio.sleep(1)
            show(draft)
        return self.next[-1]


class History:
    def __init__(self):
        self.rows = []

    def add(self, said):
        self.rows.append(said)
        return len(self.rows)

    def amend(self, text):
        last = max(i for i, said in enumerate(self.rows) if said.role == "user")
        self.rows[last] = replace(self.rows[last], text=text)

    def recent(self, limit):
        return self.rows[-limit:] if limit else []

    def after(self, lines):
        return self.rows[lines:]

    def count(self):
        return len(self.rows)


class Shelf:
    """Keeps reminders or records in memory."""

    def __init__(self):
        self.rows = {}

    def add(self, reminder):
        self.rows[reminder.reminder_id] = reminder

    def remove(self, reminder_id):
        self.rows.pop(reminder_id, None)

    def get(self, record_id):
        return self.rows.get(record_id)

    def put(self, record):
        self.rows[record.record_id] = record

    def all(self):
        return list(self.rows.values())


class Room:
    """Everything around the turns. She is only heard after `aloud` was set."""

    def __init__(self, clock, path, choose=first_free, linked=True, *, desk=None):
        self.desk = desk or pc(clock, path / "game.json", choose=choose)
        self.sent, self.busy, self.speaking = [], [], []
        self.aloud, self.mouth = False, Mouth()
        self.models = Models([self.mouth], budget=1000, now=clock)
        self.player = Player(lambda status: self.turns.played(status))
        self.reminders, self.notes = Shelf(), Shelf()
        self.asked = []
        ids = iter(range(1, 1000))

        def new_id():
            return f"n-{next(ids)}"

        async def ask(record):
            self.asked.append(record.text)
            await asyncio.sleep(60)
            return True

        async def ring(reminder):
            raise AssertionError("nothing rings here")

        self.abilities = RIG
        self.records = Records(
            "pc", self.notes, send=self.desk.sent.append, ask=ask, now=clock, new_id=new_id
        )
        self.commands = Commands(
            "pc",
            CATALOG,
            runner=self.desk.runner,
            requests=self.desk.requests,
            journal=self.desk.journal,
            reminders=Reminders(self.reminders, ring=ring, now=clock, new_id=new_id),
            records=self.records,
            linked=linked,
            local=lambda: clock().astimezone(TAIPEI),
            new_id=new_id,
        )
        self.speaker, self.history = Speaker(), History()
        voice = Voice(
            self.models, self, aloud=lambda: self.aloud, notice=self.sent.append, new_seed=lambda: 7
        )
        self.turns = Turns(
            self.speaker,
            self.commands,
            self.history,
            voice,
            records=self.records.live,
            abilities=lambda: self.abilities,
            send=self.send,
            changed=self.busy.append,
            speaking=self.speaking.append,
            now=clock,
            new_id=new_id,
        )

    def send(self, message):
        """What the desktop gets."""
        self.sent.append(message)
        if message.type == "AudioChunk":
            self.player.play(message)
        elif message.type == "TurnOpened" or (message.type == "Reply" and not message.caption):
            self.player.stop()

    # The director of her voice, without a model

    def ready(self):
        return True

    async def translate(self, lines, before, priority):
        return ["は" * len(line) for line in lines]

    async def act(self, scene, line, priority):
        return Style("calm", "")

    def say(self, text, turn_id="t-1", *, image=None):
        self.player.stop()
        self.turns.hear(UserInput(turn_id=turn_id, text=text, image=image))

    def types(self):
        return [m.type for m in self.sent]

    def notices(self):
        return [m.text for m in self.sent if m.type == "Notice"]


@pytest.fixture
def room(clock, tmp_path):
    return Room(clock, tmp_path)


async def test_the_gesture_comes_first_and_the_text_grows(room):
    room.say("嗨")
    await asyncio.sleep(3)
    assert room.types() == ["CharacterCue", "Reply", "Reply", "Reply"]
    cue, *replies = room.sent
    assert (cue.turn_id, cue.seq, cue.emotion, cue.animation) == ("t-1", 0, "happy", "wave")
    assert [(r.seq, r.text, r.final) for r in replies] == [
        (1, "嗨", False), (2, "嗨，回來啦", False), (3, "嗨，回來啦", True),
    ]  # fmt: skip
    assert [(s.role, s.text) for s in room.history.rows] == [
        ("user", "嗨"),
        ("assistant", "嗨，回來啦"),
    ]
    assert room.busy == [True, False]
    talk = room.speaker.talks[0]
    assert (talk.text, talk.priority, talk.history) == ("嗨", Priority.USER, [])
    assert list(talk.animations) == ["wave", "nod", "bow"], "only what the character can do"


async def test_she_sees_his_picture_once_and_keeps_what_she_saw_in_words(room):
    words = "二十分鐘後叫我關火"
    room.speaker.next = [Draft("嗨", picture="一鍋湯"), Draft("嗨，回來啦", picture="一鍋湯")]
    room.say(words, image="/9j/4AAQ")
    await asyncio.sleep(3)
    (reminder,) = room.reminders.all()
    assert reminder.text == "關火" and room.notices() == ["已設提醒：10:20 關火"]
    room.speaker.next = [Draft("嗨"), Draft("嗨，回來啦")]
    room.say("謝啦", "t-2")
    await asyncio.sleep(3)
    first, second = room.speaker.talks
    assert (first.text, first.image) == (words, "/9j/4AAQ")
    assert first.image not in repr(first)
    assert second.image is None
    assert [s.text for s in second.history] == [f"{words}（附了一張圖片：一鍋湯）", "嗨，回來啦"]
    assert room.history.rows[-2].text == "謝啦"


async def test_she_remembers_what_he_mentions_again(room, clock):
    old = ["我們今天在淡水吃的拉麵，湯也太鹹了吧", "你還不是喝到見底", *["今天也去上班", "嗯"] * 20]
    for text, role in zip(old, ["user", "assistant"] * 21, strict=True):
        room.history.add(Said(role, text, clock()))

    async def said(text):
        room.speaker.offered.clear()
        room.say(text)
        await asyncio.sleep(3)
        found = room.speaker.talks[-1].memories
        return room.speaker.offered, found and [m.said for m in found]

    assert await said("今天好累") == ([], None), "nothing is looked up for an ordinary sentence"
    assert await said("還記得淡水那間拉麵嗎") == ([], [old[0]]), "his own words were enough"
    room.speaker.words = ["拉麵", "湯頭"]
    assert await said("那間麵店我還想再去一次") == (["那間麵店我還想再去一次"], [old[0]])
    room.speaker.right = lambda memory: False
    assert (await said("還記得淡水那間拉麵嗎"))[1] == [], "then she says that she forgot"
    asked = "二十分鐘後提醒我再去那間拉麵店"
    assert await said(asked) == ([], None), "the program did what he asked for"


async def test_cutting_in_stops_the_first_reply(room):
    room.say("第一句")
    await asyncio.sleep(1.5)
    room.say("第二句", "t-2")
    await asyncio.sleep(5)
    assert [m.turn_id for m in room.sent] == ["t-1", "t-1", "t-2", "t-2", "t-2", "t-2"]
    assert [s.text for s in room.history.rows] == ["第一句", "嗨", "第二句", "嗨，回來啦"]


async def test_cancel_means_silence(room):
    room.say("嗨")
    await asyncio.sleep(0.5)
    room.turns.cancel("t-0")
    room.turns.cancel("t-1")
    await asyncio.sleep(5)
    assert room.sent == [] and [s.text for s in room.history.rows] == ["嗨"]


async def test_a_turn_of_her_own_is_announced(room):
    shown = await room.turns.deliver(
        Proposal(kind="observation", topic="build.done", text="跑完了！", animation="wave")
    )
    assert shown and room.types() == ["TurnOpened", "CharacterCue", "Reply", "Reply"]
    opened = room.sent[0]
    assert opened.source == "observation" and {m.turn_id for m in room.sent} == {opened.turn_id}
    assert room.speaker.talks == [], "the words were ready"
    assert room.history.rows[-1].text == "跑完了！"


async def test_an_event_gets_its_words_from_the_model(room):
    shown = await room.turns.deliver(Proposal(kind="observation", topic="back", about="他回來了"))
    talk = room.speaker.talks[0]
    assert shown and (talk.text, talk.about) == (None, "他回來了")
    assert talk.priority == Priority.OBSERVATION and room.sent[-1].text == "嗨，回來啦"


async def test_nothing_opens_without_something_to_show(room):
    room.speaker.fails = Unavailable("not_loaded")
    assert not await room.turns.deliver(
        Proposal(kind="observation", topic="back", about="他回來了")
    )
    assert room.sent == [] and room.busy == [True, False]


async def test_the_user_wins_against_a_proposal(room):
    offer = asyncio.create_task(
        room.turns.deliver(Proposal(kind="observation", topic="back", about="他回來了"))
    )
    await asyncio.sleep(0.5)
    room.say("在嗎")
    assert await offer is False, "nothing was shown, so it may come again"
    assert not await room.turns.deliver(Proposal(kind="observation", topic="new", text="喔？"))
    await asyncio.sleep(5)
    assert {m.turn_id for m in room.sent} == {"t-1"}


async def test_a_remark_that_was_seen_counts_even_if_the_user_cuts_in(room):
    offer = asyncio.create_task(
        room.turns.deliver(Proposal(kind="observation", topic="back", about="他回來了"))
    )
    await asyncio.sleep(1.5)
    room.say("在嗎")
    assert await offer is True
    await asyncio.sleep(5)


async def test_a_reminder_replaces_a_remark_that_has_not_begun(room):
    offer = asyncio.create_task(
        room.turns.deliver(Proposal(kind="observation", topic="back", about="他回來了"))
    )
    await asyncio.sleep(0.5)
    assert await room.turns.deliver(Proposal(kind="reminder", topic="r-1", text="關火"))
    assert await offer is False and room.sent[-1].text == "關火"


# ── Her voice ──

STORY = ("你回來啦，今天比較早喔。", "要不要先去洗澡？", "我去把飯熱一熱。")
QUIP = Quip("喂，別鬧。", "おい、よせ。", "shy", Style("shy", ""))
ANSWER = Proposal(kind="answer", topic="task", about="看明天的行程", text="10:00 看牙醫")


@pytest.fixture
def aloud(room):
    """She tells the story sentence by sentence, one each second."""
    room.aloud = True
    room.speaker.next = [Draft("".join(STORY[:n]), "happy") for n in (1, 2, 3)]
    return room


def last(room):
    return [m for m in room.sent if m.type == "Reply"][-1]


async def test_she_begins_to_speak_while_she_still_writes(aloud):
    aloud.say("我回來了")
    await asyncio.sleep(60)
    kinds = aloud.types()
    assert kinds.index("AudioChunk") < len(kinds) - 1 - kinds[::-1].index("Reply")
    assert aloud.player.heard == [STORY[0], STORY[1] + STORY[2]] and aloud.player.most == 1
    captions = [m.caption for m in aloud.sent if m.type == "Reply"]
    assert set(captions) == {STORY[0]}, "the bubble waits for her voice"
    assert last(aloud).final and last(aloud).text == "".join(STORY)
    numbers = [m.seq for m in aloud.sent]
    assert numbers == list(range(len(numbers))), "the desktop drops everything out of order"
    assert aloud.speaking == [True, False] and aloud.busy == [True, False]
    assert [s.text for s in aloud.history.rows] == ["我回來了", "".join(STORY)]


async def test_his_next_sentence_ends_her_voice_for_good(aloud):
    aloud.say("我回來了")
    await asyncio.sleep(3.5)
    assert aloud.speaking == [True] and aloud.player.heard == [STORY[0]]
    aloud.say("等一下", "t-2")
    before = len(aloud.sent)
    await asyncio.sleep(60)
    assert {m.turn_id for m in aloud.sent[before:]} == {"t-2"}
    assert aloud.speaking == [True, False, True, False]
    said = [s.text for s in aloud.history.rows]
    assert said == ["我回來了", "".join(STORY), "等一下", "".join(STORY)]


@pytest.mark.parametrize("why", ["the voice", "the speakers", "the translation"])
async def test_without_sound_the_whole_text_stays(aloud, why):
    if why == "the voice":
        aloud.mouth.fails = OSError("speech worker ended")
    elif why == "the speakers":
        aloud.player.broken = True
    else:
        aloud.translate = aloud.act = None
    aloud.say("我回來了")
    await asyncio.sleep(60)
    assert (last(aloud).text, last(aloud).final, last(aloud).caption) == (
        "".join(STORY),
        True,
        None,
    )
    assert aloud.player.heard == [] and aloud.busy == [True, False]
    assert [s.text for s in aloud.history.rows] == ["我回來了", "".join(STORY)]


async def test_facts_are_shown_but_never_spoken(aloud):
    assert await aloud.turns.deliver(ANSWER)
    shown = f"{''.join(STORY)}\n{ANSWER.text}"
    assert "".join(aloud.player.heard) == "".join(STORY)
    assert (last(aloud).text, last(aloud).caption) == (shown, None), "to read when she has ended"
    assert aloud.history.rows[-1].text == shown
    aloud.sent.clear()
    aloud.speaker.fails = Unavailable("yielding")
    assert await aloud.turns.deliver(ANSWER)
    assert last(aloud).text == ANSWER.text and "AudioChunk" not in aloud.types()


async def test_a_reminder_cuts_into_her_voice_but_not_into_her_writing(aloud):
    reminder = Proposal(kind="reminder", topic="r-1", text="關火，時間到了！")
    aloud.say("我回來了")
    await asyncio.sleep(2.5)
    assert not await aloud.turns.deliver(reminder)
    await asyncio.sleep(1)
    assert await aloud.turns.deliver(reminder)
    assert aloud.player.heard == [STORY[0], reminder.text]
    assert [s.text for s in aloud.history.rows][1:] == ["".join(STORY), reminder.text]


async def test_a_reminder_does_not_wait_for_her_voice_to_load(aloud):
    assert await aloud.turns.deliver(Proposal(kind="reminder", topic="r-1", text="關火！"))
    assert last(aloud).caption is None and aloud.mouth.loads == 0


async def test_he_can_turn_her_voice_off_in_the_middle(aloud):
    aloud.say("我回來了")
    await asyncio.sleep(3.5)
    aloud.turns.hush()
    await asyncio.sleep(60)
    assert aloud.player.heard == [STORY[0]] and last(aloud).caption is None
    assert aloud.busy == [True, False] and len(aloud.history.rows) == 2


async def test_a_click_is_answered_aloud_and_forgotten(aloud):
    aloud.turns.touched(QUIP, Sound(bytes(4000), 1000))
    await asyncio.sleep(1)
    aloud.turns.touched(QUIP, Sound(bytes(4000), 1000))  # she is still speaking
    await asyncio.sleep(10)
    assert aloud.types() == ["TurnOpened", "CharacterCue", "Reply", "AudioChunk"]
    assert aloud.sent[0].source == "touch" and aloud.player.heard == [QUIP.shown]
    assert aloud.speaking == [True, False]
    aloud.turns.touched(QUIP, None)
    await asyncio.sleep(1)
    assert (last(aloud).text, last(aloud).caption) == (QUIP.shown, None)
    aloud.turns.touched(QUIP, Sound(bytes(4000), 1000))
    await asyncio.sleep(1)
    aloud.say("好啦")
    await asyncio.sleep(60)
    assert [s.text for s in aloud.history.rows] == ["好啦", "".join(STORY)]


async def test_unknown_gestures_and_clothes_are_left_out(room):
    room.speaker.next = [Draft("好", "calm", "backflip")]
    room.speaker.change = OutfitChange(name="swimsuit", on=True)
    room.say("換件衣服")
    await asyncio.sleep(2)
    assert (room.sent[0].animation, room.sent[0].outfit) == (None, None)


async def test_clothes_change_with_the_first_word_and_only_when_he_asks(room):
    off = room.speaker.change = OutfitChange(name="coat", on=False)
    for text in ("今天外面好冷", "把外套脫掉"):
        room.say(text)
        await asyncio.sleep(3)
    first, second = room.speaker.talks
    assert first.clothes is None and room.speaker.offered == [["coat", "accessories"]]
    assert second.clothes == Clothes({"coat": True, "accessories": False}, off)
    cues = [m for m in room.sent if m.type == "CharacterCue"]
    assert [cue.outfit for cue in cues] == [None, off]


async def test_the_name_that_he_gave_to_clothes_is_enough(room):
    room.abilities = RIG.model_copy(update={"outfits": ["貓耳"], "worn": []})
    on = room.speaker.change = OutfitChange(name="貓耳", on=True)
    for text in ("今天好冷", "貓耳呢"):
        room.say(text)
        await asyncio.sleep(3)
    assert [talk.clothes for talk in room.speaker.talks] == [None, Clothes({"貓耳": False}, on)]


async def test_a_missing_model_is_said_out_loud(room):
    room.speaker.fails = Unavailable("load_failed:chat")
    room.say("嗨")
    await settle()
    assert room.types() == ["Notice", "Reply"] and room.sent[1].final
    assert "沒有啟動成功" in room.sent[0].text


async def test_without_vision_she_tells_him_and_ends_the_turn(room):
    room.speaker.fails = Unavailable("no_model:vision")
    room.say("看看這張圖", image="QUJD")
    await settle()
    assert room.notices() == ["我現在沒辦法看圖片。"]
    assert room.history.rows[-1].text == "看看這張圖（附了一張圖片）"
    assert last(room).final and not last(room).text and room.busy == [True, False]
    room.speaker.fails = Unavailable("no_model:chat")
    room.say("在嗎", "t-2")
    await settle()
    assert room.notices()[-1] == "找不到聊天模型，請檢查設定"


async def test_a_crash_in_a_turn_still_ends_it(room):
    room.speaker.fails = RuntimeError("broken")
    room.say("嗨")
    await settle()
    assert room.types() == ["Notice", "Reply"] and room.busy == [True, False]
    room.speaker.fails = None
    room.say("嗨", "t-2")
    await asyncio.sleep(3)
    assert room.sent[-1].final and room.sent[-1].turn_id == "t-2"


# ── What the user asks for ──


async def test_a_reminder_is_set_by_the_program_not_by_the_model(room):
    room.say("二十分鐘後叫我關火")
    await asyncio.sleep(3)
    (reminder,) = room.reminders.all()
    assert reminder.due.astimezone(TAIPEI) == datetime(2026, 12, 22, 10, 20, tzinfo=TAIPEI)
    assert room.notices() == ["已設提醒：10:20 關火"]
    assert room.speaker.talks[0].deed == Deed("done", "已設提醒：10:20 關火")
    assert room.speaker.offered == [], "a rule decided, so the model is not asked"
    room.say("取消提醒")
    await settle()
    assert room.notices()[-1] == "已取消 1 個提醒" and room.reminders.all() == []
    await asyncio.sleep(3)


async def test_a_todo_crosses_by_rule_and_a_fact_asks_first(room):
    room.say("提醒我明天早上十點開會")
    await settle()
    (event,) = room.desk.sent
    assert (event.type, event.kind, event.text) == ("MemoryEvent", "todo", "開會")
    room.say("記住，我不吃香菜")
    await asyncio.sleep(5)
    assert len(room.desk.sent) == 1 and room.asked == ["我不吃香菜"]
    assert room.sent[-1].final, "the conversation does not wait for the answer"
    await asyncio.sleep(60)
    assert room.desk.sent[-1].kind == "fact"


async def test_a_todo_can_be_moved_and_finished_in_words(room):
    room.say("記得週五交報告")
    await asyncio.sleep(3)
    room.say("報告改到下週一")
    await asyncio.sleep(3)
    room.say("報告做完了")
    await asyncio.sleep(3)
    assert room.notices() == [
        "已記到待辦：交報告（12/25（五））",
        "待辦「交報告」改到 12/28（一）",
        "已劃掉待辦：交報告",
    ]
    assert [m.type for m in room.desk.sent] == [
        "MemoryEvent", "MemoryCorrection", "MemoryWithdrawal",
    ]  # fmt: skip


async def test_the_model_starts_a_skill_with_inputs_from_the_program(room):
    room.speaker.next, room.speaker.skill = [Draft("我去問問")], "calendar.lookup"
    room.say("我明天有什麼行程")
    await asyncio.sleep(3)
    assert room.speaker.offered == [["calendar.lookup"]] and room.notices() == []
    assert room.speaker.talks[0].deed == Deed("started", "查看 12/23 00:00 到 12/24 00:00 的行程")
    (request,) = room.desk.sent
    assert request.type == "TaskRequest" and request.inputs["start"] == "2026-12-23T00:00:00+08:00"
    room.desk.requests.receive(
        TaskResult(
            requester="pc",
            task_id=request.task_id,
            state="completed",
            output={"events": [{"title": "週會", "start": "2026-12-23T02:30:00Z"}]},
        ),
        "muse",
    )
    proposal = room.commands.outcome(room.desk.journal.get(("pc", request.task_id)))
    assert proposal.text == "12/23（三）的行程：\n• 10:30 週會"
    room.speaker.next = [Draft("問到了")]
    assert await room.turns.deliver(proposal)
    assert room.speaker.talks[-1].facts == proposal.text, "the words may not contradict it"
    assert room.sent[-1].text == "問到了\n12/23（三）的行程：\n• 10:30 週會"


async def test_without_muse_the_calendar_is_refused_at_once(clock, tmp_path):
    room = Room(clock, tmp_path, linked=False)
    room.speaker.skill = "calendar.lookup"
    room.say("我明天有什麼行程")
    await asyncio.sleep(3)
    assert room.speaker.talks[0].deed.state == "failed" and "還沒接上" in room.notices()[0]
    assert room.desk.sent == [] and room.desk.journal.open() == []


async def test_only_a_cue_word_costs_a_question(room):
    room.say("今天好累")
    await asyncio.sleep(3)
    assert room.speaker.offered == []
    room.say("會議終於開完了")
    await asyncio.sleep(3)
    assert room.speaker.offered == [["calendar.lookup"]] and room.desk.sent == []
    assert [t.deed for t in room.speaker.talks] == [None, None], "mentioning it starts nothing"


@pytest.mark.parametrize("interrupt", [True, False])
async def test_she_waits_for_the_player_but_he_can_interrupt_her(clock, tmp_path, interrupt):
    async def player(inputs):
        await asyncio.sleep(2)
        return MediaOutput(player=Music(state="Playing", title="海", artist="某人"))

    tool = Tool("pc.media", MEDIA.inputs, player, MEDIA.describe)
    tools = Tools([tool], ask=None, permissions=frozenset)
    desk = Desk("pc", clock, workers={"pc.media": SoundWorker(MEDIA, tools)})
    room = Room(clock, tmp_path, desk=desk)
    room.speaker.skill = "pc.media"
    room.say("現在在放什麼" if not interrupt else "下一首")
    await asyncio.sleep(1)
    (task,) = desk.journal.open()
    assert not room.speaker.talks and not room.notices()
    if interrupt:
        room.say("嗨", "t-2")
    await asyncio.sleep(5)
    ended = desk.journal.get(task.key)
    assert ended.state == "completed" and room.commands.outcome(ended) is None
    (talk,) = room.speaker.talks
    if interrupt:
        assert talk.text == "嗨" and not room.notices()
    else:
        assert talk.deed == Deed("found", "正在播放「海」（某人）")
        assert room.notices() == [talk.deed.what] and room.sent[0].level == "info"


async def test_a_game_starts_here_and_words_control_it(clock, tmp_path):
    async def slow(position, trouble):
        await asyncio.sleep(2)
        return await first_free(position, trouble)

    room = Room(clock, tmp_path, slow)
    room.speaker.next, room.speaker.skill = [Draft("來啊")], "game.play"
    room.say("陪我玩三局")
    await asyncio.sleep(4)
    (task,) = room.desk.journal.open()
    assert task.inputs == {"rounds": 3} and room.desk.asked == [], "he asked for it himself"
    room.speaker.next = [Draft("好")]
    room.say("先暫停")
    await asyncio.sleep(5)
    paused = room.desk.journal.get(task.key)
    await asyncio.sleep(60)
    assert paused.state == "paused" and room.desk.journal.get(task.key) == paused
    room.say("繼續")
    await asyncio.sleep(60)
    done = room.desk.journal.get(task.key)
    assert done.state == "completed"
    assert "勝" in room.commands.outcome(done).text


async def test_a_missing_permission_is_explained(room):
    room.desk.granted.clear()
    room.speaker.next, room.speaker.skill = [Draft("等你開權限")], "game.play"
    room.say("陪我玩一局")
    await asyncio.sleep(2)
    assert room.notices() == ["還沒有「操作遊戲」的權限"] and room.desk.journal.open() == []
    assert room.speaker.talks[0].deed.state == "failed", "and she says so herself"


async def test_failures_are_explained_and_cancelled_tasks_stay_quiet(room):
    await room.commands.start("calendar.lookup", "明天的會議")
    (task,) = room.desk.journal.open()
    room.desk.requests.undelivered(room.desk.requests.message(task))
    text = room.commands.outcome(room.desk.journal.get(task.key)).text
    assert "手機那邊一直沒有來收" in text


def test_the_mood_is_what_lasted():
    def felt(*names):
        return [Said("assistant", "…", datetime.now(TAIPEI), name) for name in names]

    assert mood(felt("calm", "shy", "calm", "shy")) == "shy"
    assert mood(felt("happy", "calm", "calm", "calm", "calm", "happy")) is None
    assert mood([]) is None


# ── B6 ──


class Press(Fields):
    key: str = Field(max_length=5)


@pytest.fixture
def tools():
    pressed, answers = [], ["approved"]

    async def press(inputs):
        pressed.append(inputs.key)
        if inputs.key == "hang":
            await asyncio.sleep(3600)
        return True

    async def ask(side, action, target):
        return answers[0]

    allowed = {"keys"}
    made = Tools(
        [Tool("press", Press, press, lambda i: f"按 {i.key}", permission="keys", ask=True)],
        ask=ask,
        permissions=lambda: frozenset(allowed),
    )
    made.pressed, made.answers, made.allowed = pressed, answers, allowed
    return made


@pytest.mark.parametrize(
    ("tool", "inputs", "answer", "reason"),
    [
        ("shell", {"key": "a"}, "approved", "unknown_tool:shell"),
        ("press", {"key": "too long"}, "approved", "invalid_input:key"),
        ("press", {"key": "a", "force": True}, "approved", "invalid_input:force"),
        ("press", {"key": "a"}, "declined", "declined"),
        ("press", {"key": "a"}, "expired", "approval_expired"),
    ],
)
async def test_nothing_runs_without_every_check(tools, tool, inputs, answer, reason):
    tools.answers[0] = answer
    with pytest.raises(Refused, match=reason):
        await tools.call(tool, inputs, "pc")
    assert tools.pressed == []


async def test_a_tool_runs_once_and_silence_is_no_success(tools):
    assert await tools.call("press", {"key": "a"}, "pc") is True
    with pytest.raises(Uncertain):
        await tools.call("press", {"key": "hang"}, "pc")
    tools.allowed.clear()
    with pytest.raises(Refused, match="permission_missing"):
        await tools.call("press", {"key": "b"}, "pc")
    assert tools.pressed == ["a", "hang"]
