"""Watch a program or a download until it ends, also across a restart."""

import asyncio
import re
from collections.abc import Sequence
from datetime import datetime, timedelta, tzinfo
from typing import Annotated, Protocol

from pydantic import Field

from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.tasks import Context, Continue, Refused


class WatchInputs(Fields):
    text: Annotated[str, Field(min_length=1, max_length=200)]


class WatchOutput(Fields):
    name: str
    seconds: int | None
    code: int | None
    """0 also stands for a download whose file is complete."""
    download: bool


def asked(text: str, now: datetime) -> WatchInputs:
    return WatchInputs(text=text[:200])


def duration(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} 小時" + (f" {minutes} 分" if minutes else "")
    return f"{minutes} 分鐘" if minutes else f"{seconds} 秒"


def report(inputs: WatchInputs, output: WatchOutput, zone: tzinfo) -> str:
    name, code = output.name, output.code
    took = duration(output.seconds) if output.seconds is not None else None
    ran = f"，跑了 {took}" if took else ""
    if output.download and code == 0:
        return f"{name} 下載好了{ran}。"
    if output.download:
        return f"{name} 的下載停了，可是我沒看到完成的檔案。可能取消了，也可能存到別的地方去了。"
    if code is None:
        return f"{name} 結束了{ran}。成不成功我看不出來。"
    if code == 0:
        return f"{name} 跑完了，成功，花了 {took}。"
    if code & 0xFFFFFFFF == 0xC000013A:
        return f"{name} 被關掉了{ran}。"
    return f"{name} 出錯了，代碼 {code}{ran}。"


WATCH = Skill(
    skill_id="program.watch",
    executor="pc",
    inputs=WatchInputs,
    output=WatchOutput,
    describe=lambda i: f"在電腦上看著程式或下載「{i.text}」",
    approval="remote",
    time_limit=timedelta(hours=24),
    spoken=Spoken(
        cue=re.compile(
            r"看著|盯著|顧著|^(?=.*(?:跑完|好了|結束|完成))(?=.*(?:告訴我|跟我說|叫我|通知我|說一聲))",
            re.S,
        ),
        what="幫他看著電腦上正在跑的程式或下載，結束時通知他",
        asks=("幫我看著這個程式，跑完告訴我", "盯著 ffmpeg", "下載好了叫我"),
        mentions=("我一直盯著進度條", "他說下載好了會通知我", "不用看著它了"),
        inputs=asked,
        report=report,
    ),
)


class Program(Fields):
    name: str
    key: int | str
    """A process ID or the path of a partial download."""
    started: int
    """Nanoseconds since the epoch. Keep every digit to recognize a reused process ID."""
    tree: int | None = Field(default=None, exclude=True)
    """The shell that started this tree. Only needed when choosing."""
    inside: bool = Field(default=False, exclude=True)
    """It runs in the window in front, for example in the terminal of an editor."""
    file: int | None = None
    """The number of a partial download. It stays when the file gets its final name."""

    def ended(self, at: int | None = None, code: int | None = None) -> WatchOutput:
        seconds = max(0, (at - self.started) // 1_000_000_000) if at is not None else None
        return WatchOutput(
            name=self.name, seconds=seconds, code=code, download=isinstance(self.key, str)
        )


class Programs(Protocol):
    async def candidates(self, *, front: bool) -> tuple[Sequence[Program], Program | None]:
        """Shell programs and downloads, and separately the program in front if asked for."""

    async def wait(self, program: Program) -> WatchOutput:
        """Returns at once if it has ended before."""


THIS = "這"


def choose(text: str, found: Sequence[Program], front: Program | None) -> Program:
    text = text.casefold()

    def mentioned(name: str) -> bool:
        return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(name.casefold())}(?![a-z0-9_-])", text))

    named = [p for p in found if mentioned(p.name)]
    if not named:
        named = [p for p in found if any(mentioned(word) for word in p.name.split())]
    if not named and "下載" in text:
        named = [p for p in found if isinstance(p.key, str)]
    if not named and THIS in text:
        named = [p for p in found if p.inside]
        if not named and front:
            return front
    choices = named or found
    if not choices:
        raise Refused("no_program")
    if named or not re.search(r"[a-z]{3}", text):  # or he means one that is not there
        if len(choices) == 1:
            return choices[0]
        tree = choices[0].tree
        if tree is not None and all(p.tree == tree for p in choices):
            return max(choices, key=lambda p: p.started)
    names = list(dict.fromkeys(p.name for p in choices))
    raise Refused("which_program:" + "、".join(names[:3]))


class WatchWorker:
    def __init__(self, programs: Programs) -> None:
        self._programs = programs

    async def run(self, inputs: WatchInputs, context: Context) -> WatchOutput:
        try:
            if context.saved:
                program = Program.model_validate(context.saved)
            else:
                found, front = await self._programs.candidates(front=THIS in inputs.text)
                program = choose(inputs.text, found, front)
                context.save(program.model_dump(mode="json"))
            context.progress(f"看著 {program.name}")
            return await self._wait(program, context)
        except OSError:
            raise Refused("program_unavailable") from None

    async def _wait(self, program: Program, context: Context) -> WatchOutput:
        """While paused the PC can still collect the exit code and go back to sleep."""
        waiting = asyncio.create_task(self._programs.wait(program))
        try:
            while not waiting.done():
                await asyncio.wait({waiting}, timeout=2)
                await context.checkpoint()
            return waiting.result()
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)

    async def recover(self, inputs: WatchInputs, saved: Data | None) -> Continue:
        """Watching changes nothing, and waiting for what has ended takes no time."""
        return Continue(saved or {})
