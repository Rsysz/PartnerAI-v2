"""The PC's speakers and the player Windows knows about."""

import re
from datetime import datetime, timedelta, tzinfo
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, model_validator

from ..core import words
from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.tasks import Context, Refused, Unknown
from ..core.tools import Tools

Percent = Annotated[int, Field(strict=True, ge=0, le=100)]
STEP = 15
VOICE = r"[你妳](?:的?(?:聲音|音量)|講話?|說話?|出聲)|[說講]話|[大小]聲[說講喊罵]"
VOLUME_CUE = re.compile(
    rf"^(?!.*(?:{VOICE}))(?=.*(?:音量|大聲|小聲|太吵|靜音|聲音[太調開關大小]|[關調開].{{0,3}}聲音"
    r"|[升降]到\s*\d|(?:音樂|影片|聲音).{0,3}(?:調[高低大小]|[大小]一點)))"
)
NUMBER = re.compile(r"-?\d+|一百|[一二兩三四五六七八九十]{1,3}(?![點下])|零")


class VolumeInputs(Fields):
    action: Literal["set", "up", "down", "mute", "unmute"]
    amount: Percent | None = None

    @model_validator(mode="after")
    def check_amount(self) -> Self:
        if (self.action in ("set", "up", "down")) != (self.amount is not None):
            raise ValueError("only a level or a step needs a number")
        return self

    def change(self, before: "Volume") -> "Volume":
        if self.amount is None:
            return Volume(level=before.level, muted=self.action == "mute")
        level = self.amount
        if self.action == "up":
            level = min(100, before.level + level)
        elif self.action == "down":
            level = max(0, before.level - level)
        return Volume(level=level, muted=False)


class Volume(Fields):
    level: Percent
    muted: bool


class VolumeOutput(Fields):
    before: Volume
    after: Volume


def volume(text: str, now: datetime) -> VolumeInputs:
    if not VOLUME_CUE.search(text):
        raise Refused("which_volume")
    if re.search(r"(?:取消|解除|關掉|不要)靜音|有聲音|恢復|打?開聲音", text):
        return VolumeInputs(action="unmute")
    if re.search(r"靜音|關掉?聲音|沒聲音|聲音關", text):
        return VolumeInputs(action="mute")
    for pattern, level in (("最大|最高|開到底|全開", 100), ("最小|最低", 5), ("一半", 50)):
        if re.search(pattern, text):
            return VolumeInputs(action="set", amount=level)
    text = re.sub(r"太大聲?|太吵|太高", "調小", text)
    text = re.sub(r"太小聲?|太低", "調大", text)
    down = re.search(r"小聲|低|小一?點|調小|降|減", text)
    up = re.search(r"大聲|高|大一?點|調大|升|加", text)
    if n := NUMBER.search(text):
        value = n[0]
        if value.isdecimal() or value.startswith("-"):
            number = int(value)
        else:
            number = 100 if value == "一百" else int(words.number(value))
        step = min(100, max(0, number))
        exact = re.search(r"[到成為剩]\s*$", text[: n.start()]) or re.match(
            r"\s*[%％趴]", text[n.end() :]
        )
        if exact or not (up or down):
            return VolumeInputs(action="set", amount=step)
    else:
        step = 30 if re.search(r"很多|超|大幅", text) else STEP
    if down or up:
        return VolumeInputs(action="down" if down else "up", amount=step)
    raise Refused("which_volume")


def describe_volume(inputs: VolumeInputs) -> str:
    match inputs.action:
        case "mute":
            return "把電腦靜音"
        case "unmute":
            return "解除電腦靜音"
        case "set":
            return f"把電腦音量調到 {inputs.amount}"
        case "up":
            return f"把電腦音量調高 {inputs.amount}"
        case "down":
            return f"把電腦音量調低 {inputs.amount}"


def report_volume(inputs: VolumeInputs, output: VolumeOutput, zone: tzinfo) -> str:
    def reading(value: Volume) -> str:
        return f"{value.level}（靜音）" if value.muted else str(value.level)

    before, after = output.before, output.after
    if before == after:
        return f"電腦音量維持在 {reading(after)}"
    return f"電腦音量從 {reading(before)} 調到 {reading(after)}"


VOLUME = Skill(
    skill_id="pc.volume",
    executor="pc",
    inputs=VolumeInputs,
    output=VolumeOutput,
    describe=describe_volume,
    approval="remote",
    time_limit=timedelta(seconds=15),
    collect_within=timedelta(minutes=30),
    spoken=Spoken(
        cue=VOLUME_CUE,
        what="調整電腦音量、靜音或解除靜音",
        asks=("音樂小聲一點", "電腦音量調到 30", "太大聲了", "幫我靜音"),
        mentions=("你講話小聲一點", "我剛剛把音樂關了", "我覺得音量剛剛好"),
        inputs=volume,
        report=report_volume,
        quick="done",
    ),
)


# ── The player ──

Action = Literal["pause", "play", "next", "previous", "what"]
ACTIONS: dict[Action, str] = {
    "pause": "暫停正在播的音樂或影片",
    "play": "繼續播放音樂或影片",
    "next": "切到下一首或下一部影片",
    "previous": "切到上一首或上一部影片",
    "what": "查看電腦正在播放什麼",
}
TRACK = r"(?:音樂|歌曲|這首|影片|電影|這部片|播放器|YouTube|Spotify|播放|放歌)"
MEDIA_CUE = re.compile(
    rf"^(?!.*(?:想聽什麼|遊戲|這局|這盤|下棋))(?=.*(?:[上下前]一[首部集]|跳過這首"
    rf"|{TRACK}.{{0,6}}(?:停|繼續)|(?:停|繼續|接著).{{0,6}}{TRACK}"
    r"|(?:在放|播放|在播|現在播|聽的).{0,4}(?:什麼|哪|誰)|這首.{0,3}(?:什麼歌|誰唱)"
    r"|(?:幫我|先|^)(?:暫停|播放|繼續播)(?:一下|吧|[。！ ]|$)))",
    re.I,
)


class MediaInputs(Fields):
    action: Action


class Player(Fields):
    state: str
    title: str
    artist: str


class MediaOutput(Fields):
    player: Player | None
    changed: bool = False
    """Whether the playback state or, for a skip, the track really changed."""


def media(text: str, now: datetime) -> MediaInputs:
    if not MEDIA_CUE.search(text):
        raise Refused("which_media")
    if re.search(r"下一|跳過", text):
        return MediaInputs(action="next")
    if re.search(r"[上前]一", text):
        return MediaInputs(action="previous")
    if "停" in text:
        return MediaInputs(action="pause")
    if re.search(r"什麼|哪|誰", text):
        return MediaInputs(action="what")
    if re.search(r"繼續|接著|播放", text):
        return MediaInputs(action="play")
    raise Refused("which_media")


def report_media(inputs: MediaInputs, output: MediaOutput, zone: tzinfo) -> str:
    player = output.player
    if player is None:
        return "電腦上沒找到播放器"
    state = {"Playing": "正在播放", "Paused": "已暫停", "Stopped": "已停止"}.get(
        player.state, "看不出播放狀態"
    )
    if player.title:
        state += f"「{player.title}」"
        if player.artist:
            state += f"（{player.artist}）"
    if inputs.action == "what":
        return state
    if inputs.action in ("next", "previous"):
        return ("已切換，" if output.changed else "沒看到曲目變更，") + state
    expected = "Playing" if inputs.action == "play" else "Paused"
    if player.state != expected:
        return "播放器沒有照做，" + state
    return state if output.changed else "原本就" + state


class MediaSpoken(Spoken[MediaInputs, MediaOutput]):
    def reply(self, inputs: MediaInputs) -> Literal["done", "found"]:
        return "found" if inputs.action == "what" else "done"


MEDIA = Skill(
    skill_id="pc.media",
    executor="pc",
    inputs=MediaInputs,
    output=MediaOutput,
    describe=lambda i: ACTIONS[i.action],
    approval="remote",
    time_limit=timedelta(seconds=15),
    collect_within=timedelta(minutes=30),
    spoken=MediaSpoken(
        cue=MEDIA_CUE,
        what="控制播放器，暫停、繼續、換上一首或下一首，或查正在播放什麼",
        asks=("音樂暫停一下", "繼續放音樂", "下一首", "現在在放什麼"),
        mentions=("我剛剛把音樂關了", "下一首你想聽什麼", "幫我放一首周杰倫的歌"),
        inputs=media,
        report=report_media,
        quick="done",
    ),
)


class Sound(Protocol):
    async def volume(self, inputs: VolumeInputs) -> VolumeOutput: ...

    async def media(self, inputs: MediaInputs) -> MediaOutput: ...


class SoundWorker[I: Fields, O: Fields]:
    def __init__(self, skill: Skill[I, O], tools: Tools) -> None:
        self._skill = skill
        self._tools = tools

    async def run(self, inputs: I, context: Context) -> O:
        try:
            async with context.acting():
                output = await self._tools.call(
                    self._skill.skill_id, inputs.model_dump(), context.requester
                )
            return self._skill.output.model_validate(output)
        except OSError:
            code = "speaker_unavailable" if self._skill is VOLUME else "media_unavailable"
            raise Refused(code) from None

    async def recover(self, inputs: I, saved: Data | None) -> Unknown:
        return Unknown("interrupted")
