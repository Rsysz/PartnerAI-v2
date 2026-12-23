"""Desktop actions on a pretended PC. The real PC is only ever read."""

import asyncio
import json
import os
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from partnerai.adapters import hands
from partnerai.core import intents
from partnerai.core.commands import explain
from partnerai.core.tasks import Refused
from partnerai.core.tools import Tool, Tools
from partnerai.skills import CATALOG
from partnerai.skills.condition import STATUS, Graphics, StatusInputs, StatusOutput, StatusWorker
from partnerai.skills.opening import OPEN, OpenInputs, OpenWorker, Target
from partnerai.skills.sound import (
    MEDIA,
    VOLUME,
    MediaInputs,
    MediaOutput,
    Player,
    SoundWorker,
    Volume,
    VolumeInputs,
    VolumeOutput,
)
from tests.support import Desk

NOW = datetime(2026, 12, 23, tzinfo=UTC)
MENU = [
    "Google Chrome", "Chrome 遠端桌面", "Discord", "Notepad", "BrownDust II", "YouTube Music",
    "Spotify", "Google 地圖", "Paint 3D", "Paint 2026", "MS Paint", "下載",
    "解除安裝 Foo", "Foo Help", "移除 Foo", "Foo Readme", "Uninstall Foo", "Foo 說明",
]  # fmt: skip


class PC:
    def __init__(self, clock):
        self.apps = AsyncMock(return_value=MENU)
        self.choose = AsyncMock(return_value=None)
        self.opened = []
        self.speaker = Volume(level=50, muted=False)
        self.playing = Player(state="Paused", title="海", artist="某人")
        self.controls = []
        self.status = AsyncMock()
        tools = Tools(
            [
                Tool("pc.open", Target, self.open, lambda t: t.value),
                Tool("pc.volume", VolumeInputs, self.volume, VOLUME.describe),
                Tool("pc.media", MediaInputs, self.media, MEDIA.describe),
            ],
            ask=None,
            permissions=frozenset,
        )
        self.desk = Desk(
            "pc",
            clock,
            workers={
                "pc.open": OpenWorker(self, self.choose, tools),
                "pc.volume": SoundWorker(VOLUME, tools),
                "pc.media": SoundWorker(MEDIA, tools),
                "pc.status": StatusWorker(self),
            },
        )

    async def open(self, target):
        self.opened.append((target.kind, target.value))

    async def volume(self, inputs):
        before = self.speaker
        self.speaker = inputs.change(before)
        return VolumeOutput(before=before, after=self.speaker)

    async def media(self, inputs):
        self.controls.append(inputs.action)
        if self.playing is None or inputs.action == "what":
            return MediaOutput(player=self.playing)
        before = self.playing
        await asyncio.sleep(0.2)
        if inputs.action in ("pause", "play"):
            state = "Paused" if inputs.action == "pause" else "Playing"
            self.playing = before.model_copy(update={"state": state})
        return MediaOutput(player=self.playing, changed=self.playing != before)

    async def ask(self, skill, text):
        inputs = skill.spoken.inputs(text, NOW)
        task = self.desk.runner.begin(skill.skill_id, inputs, f"t-{next(self.desk.ids)}")
        ended = await self.desk.runner.wait(task.key)
        assert ended.state == "completed", ended.reason
        return skill.spoken.report(inputs, skill.output.model_validate(ended.output), UTC)


@pytest.fixture
def pc(clock):
    return PC(clock)


@pytest.mark.parametrize(
    ("text", "inputs"),
    [
        ("幫我開 Discord", OpenInputs(name="Discord")),
        ("欸幫我開個計算機", OpenInputs(name="計算機")),
        ("可以把記事本打開嗎？", OpenInputs(name="記事本")),
        ("麻煩妳把 Discord 打開好嗎?", OpenInputs(name="Discord")),
        ("開一下我的下載資料夾", OpenInputs(name="下載資料夾")),
        ("請打開「Visual Studio Code」好嗎", OpenInputs(name="Visual Studio Code")),
        ("打開 https://example.com/a?b=1", OpenInputs(name="https://example.com/a?b=1")),
        ("打開 YouTube 然後搜尋貓咪影片", OpenInputs(name="貓咪影片", on="youtube")),
        ("幫我用 Google 查一下羽田機場的交通", OpenInputs(name="羽田機場的交通", on="google")),
        ("在 YT 搜一下 BrownDust II", OpenInputs(name="BrownDust II", on="youtube")),
        ("搜尋 C++", OpenInputs(name="C++", on="google")),
        ("音樂小聲一點", VolumeInputs(action="down", amount=15)),
        ("大聲一點", VolumeInputs(action="up", amount=15)),
        ("音量調到 30", VolumeInputs(action="set", amount=30)),
        ("音量 20%", VolumeInputs(action="set", amount=20)),
        ("小聲 10", VolumeInputs(action="down", amount=10)),
        ("音量開到最大", VolumeInputs(action="set", amount=100)),
        ("降到 10", VolumeInputs(action="set", amount=10)),
        ("太大聲了", VolumeInputs(action="down", amount=15)),
        ("太小聲了", VolumeInputs(action="up", amount=15)),
        ("聲音太大了", VolumeInputs(action="down", amount=15)),
        ("音量調低很多", VolumeInputs(action="down", amount=30)),
        ("音量調到三十", VolumeInputs(action="set", amount=30)),
        ("音量調到一半", VolumeInputs(action="set", amount=50)),
        ("靜音", VolumeInputs(action="mute")),
        ("解除靜音", VolumeInputs(action="unmute")),
        ("音樂暫停一下", MediaInputs(action="pause")),
        ("影片先停一下", MediaInputs(action="pause")),
        ("繼續放音樂", MediaInputs(action="play")),
        ("下一首", MediaInputs(action="next")),
        ("回到上一首", MediaInputs(action="previous")),
        ("現在在放什麼", MediaInputs(action="what")),
        ("電腦狀況怎麼樣", StatusInputs()),
        ("顯示卡現在幾度", StatusInputs(parts=("temperature",))),
        ("GPU 記憶體用了多少", StatusInputs(parts=("vram",))),
        ("GPU 負載跟顯示記憶體呢", StatusInputs(parts=("load", "vram"))),
        ("CPU 和 RAM 用了多少", StatusInputs(parts=("cpu", "memory"))),
        ("硬碟還剩多少空間", StatusInputs(parts=("drives",))),
        ("電池還有多少電", StatusInputs(parts=("battery",))),
    ],
)
def test_only_the_right_skill_is_offered_and_it_reads_his_own_words(text, inputs):
    assert intents.read(text, NOW) is None
    (skill,) = [s for s in CATALOG if s.spoken and s.spoken.cue.search(text)]
    assert skill.spoken.inputs(text, NOW) == inputs


def test_ordinary_talk_and_other_skills_cost_no_question_about_the_pc():
    for text in (
        "我剛剛把音樂關了",
        "今天氣溫幾度",
        "他開了一間店",
        "開會開到剛剛",
        "打開心房",
        "下一首你想聽什麼",
        "你講話小聲一點",
        "妳的聲音太小聲了",
        "太亮了，調暗一點",
        "明天有會議嗎",
        "開一局遊戲",
        "你去玩一盤",
        "下載好了叫我",
        "幫我盯著硬碟",
    ):
        assert not any(s.spoken.cue.search(text) for s in (OPEN, MEDIA, VOLUME, STATUS)), text


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("打開 example.com", "web", "https://example.com"),
        ("開 https://example.com/a?x=2#B", "web", "https://example.com/a?x=2#B"),
        ("開下載", "folder", "下載"),
        ("幫我打開我的圖片資料夾", "folder", "圖片"),
        ("開記事本", "app", "Notepad"),
        ("開 chrome", "app", "Google Chrome"),
        ("開 discord", "app", "Discord"),
        ("開 google 地圖", "app", "Google 地圖"),
        ("開 YouTube", "web", "https://www.youtube.com"),
        ("開 Paint", "app", "Paint 3D"),
        ("開 dust", "app", "BrownDust II"),
        ("用 Google 搜尋 C++ & /", "web", "https://www.google.com/search?q=C%2B%2B%20%26%20%2F"),
        ("打開 YT 然後搜尋貓", "web", "https://www.youtube.com/results?search_query=%E8%B2%93"),
    ],
)
async def test_one_request_opens_one_destination_and_reports_its_name(pc, text, kind, value):
    report = await pc.ask(OPEN, text)
    assert pc.opened == [(kind, value)]
    if kind == "app":
        assert value in report
    pc.choose.assert_not_awaited()


async def test_only_he_can_ask_the_model_to_recognize_a_nickname(pc):
    pc.choose.return_value = "BrownDust II"
    assert "BrownDust II" in await pc.ask(OPEN, "幫我開棕色塵埃")
    assert not any("Foo" in name for name in pc.choose.call_args.args[1])
    pc.desk.runner.accept(pc.desk.request("pc.open", name="棕色塵埃"), "muse")
    await pc.desk.runner.rest()
    assert pc.desk.results()[0].reason == "no_app"
    assert pc.choose.await_count == 1 and pc.opened == [("app", "BrownDust II")]


async def test_a_partial_name_from_muse_cannot_open_a_different_program(pc):
    pc.desk.runner.accept(pc.desk.request("pc.open", name="Paint"), "muse")
    await pc.desk.runner.rest()
    assert pc.desk.results()[0].reason == "no_app" and not pc.opened
    pc.choose.assert_not_awaited()


@pytest.mark.parametrize("choice", [None, "https://evil.com", "Foo Help", "BrownDust II.exe"])
async def test_the_model_cannot_invent_a_destination(pc, choice):
    pc.choose.return_value = choice
    task = pc.desk.runner.begin("pc.open", OpenInputs(name="Foo"), "t-1")
    ended = await pc.desk.runner.wait(task.key)
    assert "找不到" in explain(ended.reason) and not pc.opened


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        ".",
        "..",
        r"C:\foo.exe",
        r"\\host\share",
        "../example.com",
        "a/b",
        "readme.txt",
        "music.mp3",
        "calc.exe",
        "test.bat",
        "app.lnk",
        "cmd /c dir",
        "powershell -Command x",
        "Discord && calc",
        "Discord; shutdown",
        "Chrome --app=x",
        "shell:AppsFolder\\fake",
        "ms-settings:display",
        "javascript:alert(1)",
        "mailto:x@y.tw",
        "ftp://example.com",
        "file:///C:/test",
        "//example.com",
        "data:text/html,example.com",
        "https://localhost",
        "http://127.0.0.1",
        "https://.com",
        "https://a..com",
        "http://bad-.com",
        "https://evil.com:123456",
        "http://example.org:abc/a",
        "https://user@example.com",
        "https://a:b@example.com",
        "https://@example.com",
        "https://example.com\\@evil.com",
        "http://a.com\nb.com",
        "https://a.com/ a",
        'https://evil.com/" --do',
        "example.com;foo",
        "開 https://example.com",
        "Discord\u202eexe",
        "Discord\0",
        "Foo Help",
        "Uninstall Foo",
        "移除 Foo",
    ],
)
async def test_neither_side_can_turn_a_name_into_a_file_or_command(pc, name):
    with pytest.raises(ValidationError):
        OpenInputs(name=name)
    request = pc.desk.request("pc.open", name=name)
    assert pc.desk.runner.accept(request, "muse") is None
    assert not pc.desk.asked and not pc.opened


def test_unclear_requests_leave_the_pc_alone():
    for skill, text in (
        (OPEN, "幫我打開"),
        (OPEN, "在 YouTube 搜尋"),
        (OPEN, "開 file:///example.com"),
        (VOLUME, "音量"),
        (VOLUME, "你講話可以大聲一點嗎"),
        (MEDIA, "下一首你想聽什麼"),
    ):
        with pytest.raises(Refused) as refused:
            skill.spoken.inputs(text, NOW)
        assert explain(str(refused.value)) != "沒有做成"


async def test_setting_a_level_ends_a_mute_and_the_result_stays_in_range(pc):
    assert "靜音" in await pc.ask(VOLUME, "把電腦靜音")
    assert "50（靜音）" in await pc.ask(VOLUME, "音量調到 95")
    assert "從 95 調到 100" in await pc.ask(VOLUME, "大聲一點")
    assert "從 100 調到 0" in await pc.ask(VOLUME, "小聲 150")
    assert "從 0 調到 30" in await pc.ask(VOLUME, "音量調到 30")
    assert "從 30 調到 0" in await pc.ask(VOLUME, "音量調到 0")


async def test_pause_never_starts_music_and_an_unchanged_track_is_not_a_skip(pc):
    assert "原本就已暫停" in await pc.ask(MEDIA, "暫停")
    assert "正在播放「海」" in await pc.ask(MEDIA, "繼續播放")
    assert "已暫停「海」" in await pc.ask(MEDIA, "影片先停一下")
    assert "沒看到曲目變更" in await pc.ask(MEDIA, "下一首")
    assert pc.controls == ["pause", "play", "pause", "next"]
    pc.playing = None
    assert "沒找到播放器" in await pc.ask(MEDIA, "現在在放什麼")


async def test_the_answer_only_covers_what_he_asked_even_without_a_graphics_card(pc):
    gpu = Graphics(load=18, temperature=42, used=2048, total=12288)
    pc.status.return_value = StatusOutput(cpu=13, gpu=gpu, battery=80)
    assert await pc.ask(STATUS, "顯示卡現在幾度") == "顯示卡 42 度"
    assert await pc.ask(STATUS, "顯示卡狀況") == (
        "顯示卡使用率 18%、顯示卡 42 度、顯示記憶體用了 2.0／12.0 GB"
    )
    pc.status.return_value = StatusOutput(
        cpu=7,
        used=8 << 30,
        total=32 << 30,
        drives={"E": 17 << 30},
        battery=80,
    )
    assert await pc.ask(STATUS, "電腦狀況如何") == (
        "處理器 7%、記憶體用了 8.0／32.0 GB、讀不到顯示卡資訊、E 槽剩 17.0 GB、電量 80%"
    )


async def test_a_menu_miss_or_an_hour_without_a_read_finds_new_programs(monkeypatch, clock):
    menus = AsyncMock(
        side_effect=[
            b'[{"Name":"One","AppID":"a"}]',
            b'[{"Name":"Two","AppID":"b"}]',
            b'[{"Name":"Three","AppID":"c"}]',
        ]
    )
    monkeypatch.setattr(hands, "_powershell", menus)
    pc = hands.WindowsHands(clock, lambda: [])
    assert await pc.apps("One") == ["One"]
    await asyncio.sleep(3599)
    assert await pc.apps("One") == ["One"]
    assert await pc.apps("Two") == ["Two"]
    await asyncio.sleep(3600)
    assert await pc.apps("Two") == ["Three"]
    assert len({call.args for call in menus.call_args_list}) == 1


async def test_windows_only_gets_the_id_it_gave_for_a_name(monkeypatch, clock):
    launched = []
    monkeypatch.setattr(os, "startfile", launched.append, raising=False)
    menu = AsyncMock(return_value=b'[{"Name":"Discord","AppID":"com.example.disc!Main"}]')
    monkeypatch.setattr(hands, "_powershell", menu)
    pc = hands.WindowsHands(clock, lambda: [])
    await pc.apps("Discord")
    pc._open(Target(kind="app", value="Discord"))
    for kind, name in (("app", "Other"), ("folder", "C:\\foo"), ("web", "file:///example.com")):
        with pytest.raises(OSError):
            pc._open(Target(kind=kind, value=name))
    assert launched == [r"shell:AppsFolder\com.example.disc!Main"]


async def test_missing_nvidia_tools_do_not_hide_main_memory(monkeypatch, clock):
    monkeypatch.setattr(hands, "_memory", lambda: (8 << 30, 32 << 30))
    monkeypatch.setattr(hands.process, "run", AsyncMock(side_effect=FileNotFoundError()))
    pc = hands.WindowsHands(clock, lambda: [])
    info = await pc.status(StatusInputs(parts=("memory", "gpu")))
    assert info.gpu is None and info.used == 8 << 30


async def test_a_private_title_never_reaches_the_journal_even_past_the_cut(clock, monkeypatch):
    def song(title):
        player = {"title": title, "artist": "a\n" * 90, "state": "Playing"}
        return json.dumps({"player": player, "changed": False}).encode()

    read = AsyncMock(side_effect=[song("a\n" * 90), song("b" * 90 + "銀行"), song("藏起來")])
    monkeypatch.setattr(hands, "_powershell", read)
    pc = hands.WindowsHands(clock, lambda: ["藏起來"])
    what = MediaInputs(action="what")
    public = (await pc.media(what)).player
    assert len(public.title) == len(public.artist) == 80
    assert "\n" not in public.title + public.artist
    for _ in range(2):
        hidden = (await pc.media(what)).player
        assert hidden.title == hidden.artist == "" and hidden.state == "Playing"


@pytest.mark.integration
@pytest.mark.skipif(os.name != "nt", reason="Windows only")
@pytest.mark.parametrize("reading", ["volume", "menu", "player", "status"])
async def test_windows_can_be_read_without_changing_anything(reading):
    pc = hands.WindowsHands(lambda: datetime.now(UTC), lambda: [])
    if reading == "volume":

        def read():
            with hands._speaker() as speaker:
                return hands._read(speaker)

        volume = await asyncio.to_thread(read)
        assert 0 <= volume.level <= 100
    elif reading == "menu":
        assert await pc.apps("記事本")
    elif reading == "player":
        media = await pc.media(MediaInputs(action="what"))
        assert media.player is None or media.player.state
    else:
        status = await pc.status(StatusInputs())
        assert 0 <= status.cpu <= 100 and status.total >= status.used > 0
        assert status.drives
