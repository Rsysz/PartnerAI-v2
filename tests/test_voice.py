"""B1 and B3: what is spoken when, what the bubble shows meanwhile, and the answers to a click."""

import asyncio
import base64
import itertools
import re

import pytest

from partnerai.adapters.shelf import Shelf
from partnerai.core.contracts import Recording
from partnerai.core.hearing import Hearing
from partnerai.core.models import Models, Priority, Unavailable
from partnerai.core.speech import (
    PATIENCE,
    SPEAK,
    Line,
    Playback,
    Scene,
    Sound,
    Style,
    Voice,
    lines,
    opening,
    pieces,
)
from partnerai.core.touch import Quip, Quips
from tests.support import Ears, Mouth, Player, settle

# ── What she says ──


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("*點頭* 嗯。今天好嗎？", ["嗯。", "今天好嗎？"]),
        ("他說「不要！快走！」就跑了。真的！？～", ["他說「不要！快走！」就跑了。", "真的！？～"]),
        ("才、才沒有……哼。*別過頭*", ["才、才沒有……哼。"]),
        ("第一行\n第二行", ["第一行", "第二行"]),
        ("*揮手*", []),
    ],
)
def test_only_words_are_spoken_but_every_letter_is_shown(text, said):
    rows = lines(text, final=True)
    assert [row.said for row in rows] == said
    assert "".join(row.shown for row in rows) == (text if rows else "")


@pytest.mark.parametrize(
    ("so_far", "said"),
    [
        ("好啦。你先", ["好啦。"]),
        ("好啦。", []),  # a 「」」 or a 「～」 may follow
        ("好啦。*揉揉", ["好啦。"]),
        ("他說「好啦。", []),
        ("*揉揉眼睛。*", []),
    ],
)
def test_a_sentence_that_she_still_writes_waits(so_far, said):
    assert [row.said for row in lines(so_far, final=False)] == said


def test_a_short_opening_takes_the_next_sentence_with_it():
    short, long, more = (Line(text, text) for text in ("哼。", "你又這麼晚才回來。", "坐。"))
    assert opening([short, long, more]) == [short, long]
    assert opening([long, more]) == [long]
    assert opening([short]) == [short], "that is all she says"


def test_every_word_that_is_shown_belongs_to_a_sound():
    rows = [Line(text, text) for text in (f"{n}號的事情都說完了。" for n in "一二三四")]
    found = pieces(rows, ["あ" * 20, "", "い" * 30, "う" * 40], first=True)
    assert [piece.said for piece in found] == ["あ" * 20, "い" * 30, "う" * 40]
    assert "".join(piece.caption for piece in found) == "".join(row.shown for row in rows)
    assert found[0].caption == rows[0].shown + rows[1].shown, "one that cannot be said is shown"
    together = pieces(rows, ["あ" * 20, "い" * 10, "う" * 10, ""], first=False)
    assert [piece.said for piece in together] == ["あ" * 20 + "い" * 10 + "う" * 10]


def test_a_sentence_without_end_is_cut_at_a_comma():
    said = "、".join(["これはとても長い話だ"] * 12) + "。"
    parts = [piece.said for piece in pieces([Line("長。", "長。")], [said], first=True)]
    assert max(map(len, parts)) <= 75 and all(part.endswith("。") for part in parts)
    assert re.sub("[、。]", "", "".join(parts)) == re.sub("[、。]", "", said)


# ── How she says it ──


class Stage:
    """Her voice with a fake model, a fake desktop and a director without ideas."""

    def __init__(self, clock):
        self.mouth, self.told = Mouth(), []
        self.models = Models([self.mouth], budget=1000, now=clock)
        self.on, self.wait = True, 0.0
        self.style = Style("calm", "そっと", "sigh")
        self.voice = Voice(
            self.models,
            self,
            aloud=lambda: self.on,
            notice=self.told.append,
            new_seed=itertools.count(1).__next__,
        )
        numbers = itertools.count()
        self.playback = Playback("t-1", lambda: next(numbers), self.send)
        self.player = Player(lambda status: self.playback.heard(status.seq, status.state))
        self.asked = []

    def send(self, message):
        self.player.play(message)

    def begin(self, priority=Priority.USER, *, wait=True):
        return self.voice.begin(self.playback, Scene([("user", "嗨")], "calm"), priority, wait=wait)

    def ready(self):
        return True

    async def translate(self, lines, before, priority):
        self.asked.append((list(lines), before))
        await asyncio.sleep(self.wait)
        return [f"「{line}」" for line in lines]

    async def act(self, scene, line, priority):
        await asyncio.sleep(self.wait)
        return self.style


@pytest.fixture
def stage(clock):
    return Stage(clock)


LONG = "今天天氣真的很不錯。我們等一下出去走走吧。"


async def test_one_reply_has_one_voice_and_sighs_only_once(stage):
    speech = stage.begin()
    speech.write(LONG[:12], final=False)
    await asyncio.sleep(1)
    speech.write(LONG, final=True)
    assert await speech.end()
    first, second = LONG[:10], LONG[10:]
    assert stage.mouth.said == [f"[sigh][calm]「{first}」", f"[calm]「{second}」"]
    assert stage.mouth.styles == [("そっと", 1)] * 2
    assert stage.asked == [([first], []), ([second], [(first, f"「{first}」")])]
    await speech.close()


async def test_the_bubble_grows_until_there_is_enough_to_say(stage):
    speech = stage.begin()
    texts = ("哼。", "哼。你又", "哼。你又這麼晚才回來。", "哼。你又這麼晚才回來。快")
    shown = [speech.write(text, final=False) for text in texts]
    assert shown == ["哼。", "哼。你又", "哼。你又這麼晚才回來。", "哼。你又這麼晚才回來。"]
    await speech.close()
    await settle()


async def test_a_gesture_alone_makes_no_sound(stage):
    speech = stage.begin()
    assert speech.write("*點頭*", final=True) is None
    await speech.end()
    await settle()
    assert stage.mouth.said == []


async def test_a_desktop_that_never_answers_does_not_hold_her(stage):
    stage.send = stage.playback._send = lambda message: None
    speech, began = stage.begin(), asyncio.get_running_loop().time()
    speech.write(LONG, final=True)
    assert not await speech.end()
    assert asyncio.get_running_loop().time() - began < 0.2 * len(LONG) + PATIENCE + 2


async def test_stopping_leaves_the_model_free_at_once(stage):
    stage.wait = 1
    for moment in (0.5, 1.1, 2):  # translating, speaking, playing
        speech = stage.begin()
        speech.write(LONG, final=True)
        await asyncio.sleep(moment)
        await speech.close()
        async with asyncio.timeout(0.1), stage.models.use(SPEAK, Priority.USER):
            await settle()


async def test_she_is_silent_when_he_or_another_program_wants_it(stage):
    assert stage.begin(wait=False) is None, "nothing is loaded for a reminder"
    stage.on = False
    assert stage.begin() is None
    stage.on = True
    stage.models.step_back("full_screen")
    assert stage.begin() is None
    stage.models.step_back(None)
    speech = stage.begin()
    speech.write(LONG, final=True)
    assert await speech.end()
    speech = stage.begin(wait=False)
    await speech.close()


async def test_a_voice_that_does_not_load_is_mentioned_once(stage):
    async def broken():
        raise FileNotFoundError("her.voice.gguf")

    load, stage.mouth.load = stage.mouth.load, broken
    for _ in range(3):
        speech = stage.begin()
        speech.write(LONG, final=True)
        assert not await speech.end()
    assert len(stage.told) == 1
    stage.mouth.load = load
    speech = stage.begin()
    speech.write(LONG, final=True)
    assert await speech.end()


# ── A click ──

QUIPS = {
    "tilt": [Quip(f"別摸{n}。", f"触るな{n}。", "shy", Style("shy", "照れて")) for n in "一二三"],
    "jump": [Quip("喂！", "おい！", "surprised", Style("startled", ""))],
}


@pytest.fixture
def quips(stage, tmp_path):
    return Quips(QUIPS, Shelf(tmp_path / "lines", "v1"), stage.voice, choose=lambda rows: rows[0])


def test_the_same_line_never_comes_twice_in_a_row(quips):
    first, second, third = (quips.pick("tilt")[0].shown for _ in range(3))
    assert first == third != second
    assert quips.pick("jump") and quips.pick("jump") is None, "rather nothing than that again"
    assert quips.pick(None) is None and quips.pick("wave") is None


async def test_the_sounds_are_made_once_while_her_voice_is_loaded_anyway(stage, quips, tmp_path):
    work = asyncio.create_task(quips.run())
    quips.poke()
    await asyncio.sleep(10)
    assert stage.mouth.loads == 0 and quips.pick("jump")[1] is None
    async with stage.models.use(SPEAK, Priority.USER):
        quips.poke()
        await asyncio.sleep(10)
        assert stage.mouth.said == [], "his turn comes first"
    await asyncio.sleep(10)
    assert sorted(stage.mouth.said) == sorted(
        f"[{quip.style.tones}]{quip.said}" for rows in QUIPS.values() for quip in rows
    )
    assert quips.pick("tilt")[1].seconds == pytest.approx(0.2 * len("触るな一。"))
    stage.on = False
    assert quips.pick("tilt")[1] is None, "he does not want to hear her"
    stage.on = True
    count = len(stage.mouth.said)
    next((tmp_path / "lines").iterdir()).unlink()
    quips.poke()
    await asyncio.sleep(10)
    assert len(stage.mouth.said) == count + 1, "one that he deleted is made again"
    work.cancel()
    await asyncio.wait({work})


async def test_a_line_that_does_not_work_out_holds_up_no_other(stage, quips):
    say, tried = stage.mouth.say, []

    async def sometimes(text, style, seed):
        tried.append(text)
        if "一" in text:
            raise OSError("no usable sound")
        return await say(text, style, seed)

    stage.mouth.say = sometimes
    work = asyncio.create_task(quips.run())
    async with stage.models.use(SPEAK, Priority.USER):
        pass
    quips.poke()
    await asyncio.sleep(10)
    assert len(tried) == 4 and len(stage.mouth.said) == 3
    work.cancel()
    await asyncio.wait({work})


def test_another_voice_or_another_way_to_say_it_needs_another_sound(tmp_path):
    quip = QUIPS["jump"][0]
    shelf, sound = Shelf(tmp_path, "v1"), Sound(bytes(range(200)), 48000)
    shelf.put(quip, sound)
    assert shelf.get(quip) == sound and quip in shelf
    assert quip not in Shelf(tmp_path, "v2")
    angry = Quip(quip.shown, quip.said, "angry", Style("angry", ""))
    assert angry not in shelf and shelf.get(angry) is None
    next(tmp_path.glob("*.wav")).write_bytes(b"RIFF")
    assert shelf.get(quip) is None, "a broken file is only a missing sound"


# ── What he says ──


@pytest.fixture
def hearing(clock):
    ears, sent = Ears(), []
    models = Models([ears], budget=0, now=clock)

    def polish(text):
        return text.replace("灯", "燈").replace("关", "關")

    made = Hearing(models, names=["希亞", "Jack"], polish=polish, send=sent.append)
    made.ears, made.sent = ears, sent
    return made


SPOKEN = Recording(recording_id="r-1", audio=base64.b64encode(b"\1\0" * 16000).decode())


async def test_his_words_come_back_in_traditional_characters(hearing):
    hearing.ears.heard = "把灯关掉"
    hearing.take(SPOKEN)
    await asyncio.sleep(1)
    (answer,) = hearing.sent
    assert (answer.recording_id, answer.text, answer.problem) == ("r-1", "把燈關掉", None)
    ((sound, names),) = hearing.ears.got
    assert (sound.seconds, names) == (1, ["希亞", "Jack"])


@pytest.mark.parametrize("heard", ["", "希亞、Jack。"])
async def test_a_recording_without_words_is_empty(hearing, heard):
    hearing.ears.heard = heard
    hearing.take(SPOKEN)
    await asyncio.sleep(1)
    assert (hearing.sent[0].text, hearing.sent[0].problem) == ("", None)


@pytest.mark.parametrize(
    ("heard", "problem"), [(OSError("ended"), "failed"), (Unavailable("gone"), "unavailable")]
)
async def test_he_learns_why_nothing_was_understood(hearing, heard, problem):
    hearing.ears.heard = heard
    hearing.take(SPOKEN)
    await asyncio.sleep(1)
    assert (hearing.sent[0].text, hearing.sent[0].problem) == ("", problem)


async def test_leaving_drops_a_recording(hearing):
    hearing.take(SPOKEN)
    await asyncio.sleep(0.1)
    await hearing.close()
    assert hearing.sent == []
