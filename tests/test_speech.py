"""Speaking and listening through a local speech worker."""

import asyncio
import base64
import json
import logging
from array import array
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from partnerai.adapters.speech import Hearing, Limits, Voice, _Answer, _file
from partnerai.core.models import Models, Priority
from partnerai.core.speech import HEAR, SPEAK, Sound
from tests.fake_speech import EARS, VOICE, command, models
from tests.support import until


def voice(folder, **limits):
    file = folder / "her voice.gguf"
    file.touch()
    return Voice(command(folder), VOICE, file, memory=2100, limits=Limits(**limits))


def expect(folder, **request):
    file = folder / "expect.json"
    file.write_text(json.dumps(request))
    return file


@asynccontextmanager
async def loaded(engine):
    try:
        await engine.load()
        yield engine
    finally:
        await engine.unload()


def test_each_engine_keeps_one_place_for_ten_minutes(tmp_path):
    mouth = Voice(tmp_path, VOICE, tmp_path, memory=2100)
    ears = Hearing(tmp_path, EARS)
    assert (mouth.name, mouth.memory, mouth.abilities) == ("voice", 2100, {SPEAK.name})
    assert (ears.name, ears.memory, ears.abilities) == ("ears", 0, {HEAR.name})
    assert mouth.slots == ears.slots == 1
    assert mouth.keep == ears.keep == timedelta(minutes=10)


def test_the_default_file_wins_but_only_if_it_is_really_here(tmp_path):
    other, default = (tmp_path / f"{VOICE}-{kind}.gguf" for kind in ("f16", "q8_0"))
    other.touch()
    listing = models(tmp_path)
    default.touch()
    assert _file(listing, VOICE) == other  # the download is not finished
    listing = models(tmp_path)
    assert _file(listing, VOICE) == default
    default.unlink()
    assert _file(listing, VOICE) == other
    other.unlink()
    with pytest.raises(FileNotFoundError, match=VOICE):
        _file(listing, VOICE)


async def test_missing_files_are_named_without_the_users_folder(tmp_path):
    program, file = tmp_path / "speech.exe", tmp_path / "her.gguf"
    mouth = Voice(program, VOICE, file, memory=1)
    for missing in (program, file):
        with pytest.raises(FileNotFoundError, match=missing.name) as error:
            await mouth.load()
        assert str(tmp_path) not in str(error.value)
        missing.touch()


async def test_as_long_as_there_is_progress_a_sentence_can_take_more_than_a_minute():
    answer = _Answer()
    waiting = asyncio.create_task(answer.wait(60))
    await asyncio.sleep(45)
    answer.lines.put_nowait({"type": "progress", "done": 0.5})
    await asyncio.sleep(45)
    answer.lines.put_nowait({"type": "chunk", "seq": 0, "pcm": "AQD//w=="})
    await asyncio.sleep(45)
    answer.lines.put_nowait({"type": "end", "samples": 2})
    assert (await waiting)["samples"] == 2 and answer.pcm == b"\x01\x00\xff\xff"


@pytest.mark.integration
async def test_unknown_and_unfetched_models_never_reach_the_worker(tmp_path):
    program = command(tmp_path)
    for name in ("unknown", "away"):
        with pytest.raises(FileNotFoundError, match=name):
            await Hearing(program, name).load()


@pytest.mark.integration
async def test_one_sentence_comes_back_whole_even_in_megabyte_lines(tmp_path, caplog):
    text = "[sigh][calm]" + "おかえり。" * 42
    expected = expect(
        tmp_path, type="synthesize", text=text, voice="her", seed=42, instructions="そっと"
    )
    caplog.set_level(logging.INFO)
    async with loaded(voice(tmp_path)) as mouth:
        sound = await mouth.say(text, "そっと", 42)
        assert sound.rate == 48000 and sound.seconds == 25.2
        samples = array("h", sound.pcm)
        assert sum(samples[i] <= 0 < samples[i + 1] for i in range(48000)) == 440
        expected.unlink()
        assert (await mouth.say("ん", "", 0)).seconds == 0.4
    assert not mouth.alive and (tmp_path / "closed").exists()
    assert "voice model ready" in caplog.text and "25.20 s" in caplog.text
    for private in ("おかえり", "そっと", str(tmp_path)):
        assert private not in caplog.text


@pytest.mark.integration
async def test_a_sentence_that_stops_in_the_middle_of_a_word_is_said_again(tmp_path):
    async with loaded(voice(tmp_path)) as mouth:
        assert (await mouth.say("!cut", "", 1)).pcm
        with pytest.raises(OSError, match="usable"):
            await mouth.say("!cut", "", 0)


@pytest.mark.integration
async def test_another_voice_plays_at_the_rate_its_model_announced(tmp_path):
    (tmp_path / "start.txt").write_text("24000")
    async with loaded(voice(tmp_path)) as mouth:
        sound = await mouth.say("ん", "", 1)
        assert sound.rate == 24000 and sound.seconds == 0.4


@pytest.mark.integration
async def test_hearing_sends_even_the_last_sample_and_helps_with_names(tmp_path, caplog):
    heard = tmp_path / "heard.txt"
    sound = Sound(bytes(range(256)) * 1300 + b"\xff\x00", 16000)
    expected = expect(
        tmp_path,
        type="transcribe",
        sample_rate=16000,
        language="zh",
        prompt="希亞、Jack",
        pcm=base64.b64encode(sound.pcm).decode(),
    )
    caplog.set_level(logging.INFO)
    async with loaded(Hearing(command(tmp_path), EARS)) as ears:
        assert await ears.hear(sound, ["希亞", "Jack"]) == "嗨，wave"
        expected.unlink()
        heard.write_text(" \n  歡迎回來。 \t", encoding="utf-8")
        assert await ears.hear(sound, []) == "歡迎回來。"
    assert "ears model ready" in caplog.text and "10.40 s" in caplog.text
    for private in ("希亞", "Jack", "wave", "歡迎回來", str(tmp_path)):
        assert private not in caplog.text


@pytest.mark.integration
async def test_a_refusal_says_why_without_quoting_any_words(tmp_path, caplog, capfd):
    caplog.set_level(logging.INFO)
    async with loaded(voice(tmp_path)) as mouth:
        with pytest.raises(OSError, match=r"out_of_range.*text") as error:
            await mouth.say("秘密 !error", "", 3)
        assert "秘密" not in str(error.value) + caplog.text + capfd.readouterr().err
        with pytest.raises(OSError, match="cancelled"):
            await mouth.say("!cancelled", "", 3)
        with pytest.raises(OSError):
            await mouth.say("!empty", "", 3)
        assert (await mouth.say("はい", "", 3)).pcm


@pytest.mark.integration
@pytest.mark.parametrize("speaking", [True, False])
async def test_stopping_never_waits_and_the_late_answer_does_not_stop_the_next(speaking, tmp_path):
    heard = tmp_path / "heard.txt"
    sound = Sound(b"\x00\x00" * 16000, 16000)
    engine = voice(tmp_path) if speaking else Hearing(command(tmp_path), EARS)
    async with loaded(engine):
        heard.write_text("!hang", encoding="utf-8")
        task = asyncio.create_task(
            engine.say("!hang", "", 1) if speaking else engine.hear(sound, [])
        )
        await until((tmp_path / "waiting").exists, limit=2)
        task.cancel()
        await asyncio.wait({task}, timeout=1)
        assert task.cancelled()
        heard.unlink()
        async with asyncio.timeout(2):
            if speaking:
                assert (await engine.say("次", "", 2)).seconds == 0.4
            else:
                assert await engine.hear(sound, []) == "嗨，wave"


@pytest.mark.integration
@pytest.mark.parametrize("word", ["!broken", "!array"])
async def test_a_line_that_is_not_a_json_object_ends_the_worker(tmp_path, word):
    async with loaded(voice(tmp_path)) as mouth, asyncio.timeout(2):
        with pytest.raises(OSError, match="ended"):
            await mouth.say(word, "", 1)
        assert not mouth.alive
        with pytest.raises(OSError, match="gone"):
            await mouth.say("次", "", 2)


@pytest.mark.integration
async def test_silence_costs_the_worker_its_place(tmp_path):
    async with loaded(voice(tmp_path, answer=0.2)) as mouth, asyncio.timeout(2):
        with pytest.raises(TimeoutError, match="answering"):
            await mouth.say("!hang", "", 1)
        assert not mouth.alive


@pytest.mark.integration
@pytest.mark.parametrize(
    ("start", "reason"),
    [
        ("exit", "ended"),
        ("fatal", "fatal.*invalid_argument.*model"),
        ("old", "protocol 3"),
        ("broken", "JSON"),
        ("wait", "timed out"),
    ],
)
async def test_a_failed_start_says_what_happened_and_leaves_nothing(tmp_path, start, reason):
    (tmp_path / "start.txt").write_text(start)
    mouth = voice(tmp_path, start=1 if start == "wait" else 5)
    with pytest.raises(OSError, match=reason) as error:
        await mouth.load()
    assert "fake_speech.py" not in str(error.value)
    await mouth.unload()
    assert not mouth.alive


@pytest.mark.integration
async def test_stopping_during_warmup_closes_the_workers_input(tmp_path):
    (tmp_path / "start.txt").write_text("wait")
    mouth = voice(tmp_path)
    task = asyncio.create_task(mouth.load())
    await until((tmp_path / "starting").exists, limit=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await mouth.unload()
    assert not mouth.alive and (tmp_path / "closed").exists()


@pytest.mark.integration
async def test_unloading_ends_even_a_worker_that_ignores_the_closed_pipe(tmp_path):
    (tmp_path / "start.txt").write_text("stay")
    mouth = voice(tmp_path, stop=0.1)
    await mouth.load()
    async with asyncio.timeout(2):
        await mouth.unload()
    assert not mouth.alive and not (tmp_path / "closed").exists()


@pytest.mark.integration
async def test_after_a_crash_the_scheduler_can_speak_again(tmp_path, clock):
    mouth = voice(tmp_path)
    manager = Models([mouth], budget=2100, now=clock)
    try:
        async with manager.use(SPEAK, Priority.USER) as lease:
            assert (await lease.engine.say("ただいま", "", 1)).pcm
            async with asyncio.timeout(2):
                with pytest.raises(OSError, match="ended"):
                    await lease.engine.say("!crash", "", 1)
                assert not mouth.alive
                with pytest.raises(OSError, match="gone"):
                    await lease.engine.say("次", "", 1)
        async with manager.use(SPEAK, Priority.USER) as lease:
            assert (await lease.engine.say("おかえり", "", 1)).seconds == 0.48
    finally:
        await manager.close()
    assert not mouth.alive
