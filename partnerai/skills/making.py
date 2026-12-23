"""Finish the characters and clothes he has queued on his PC."""

import asyncio
from collections.abc import Callable
from datetime import timedelta, tzinfo
from typing import Literal, Protocol

from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.intents import MAKING
from ..core.tasks import Context, Continue, Refused

COMMAND = "npm run character --"


class Made(Fields):
    name: str
    state: Literal["made", "choose", "stuck"]
    version: str = ""
    problem: str = ""

    def next_step(self) -> str:
        if self.state == "choose":
            return (
                f"「{self.name}」畫好了四張，在 data/characters/{self.name}/choices.png。"
                f'挑好就在專案資料夾執行 {COMMAND} pick "{self.name}" 編號，再叫我繼續做。'
            )
        if self.state == "stuck":
            return f"「{self.name}」卡住了：{self.problem}。"
        short = self.version[:12]
        return (
            f"「{self.name}」做好了，圖片在 data/library/reviews/{self.version}。"
            f"你看過覺得可以，就在專案資料夾執行 {COMMAND} approve {short}，"
            f"再執行 {COMMAND} publish {short} 換上。"
        )


class MakeOutput(Fields):
    made: list[Made]


def report(inputs: Fields, output: MakeOutput, zone: tzinfo) -> str:
    return "\n".join(one.next_step() for one in output.made)


MAKE = Skill(
    skill_id="character.make",
    executor="pc",
    inputs=Fields,
    output=MakeOutput,
    describe=lambda i: "把排好的角色和衣服做完",
    approval="remote",
    time_limit=timedelta(days=7),
    spoken=Spoken(
        cue=MAKING,
        what="在電腦上把排好的角色和衣服做完，通知他挑圖或核准",
        asks=("把排好的角色做完", "開始做角色", "繼續做那件外套"),
        mentions=("我在想要做什麼角色", "這個角色做得好漂亮", "角色做好了嗎"),
        inputs=lambda text, now: Fields(),
        report=report,
    ),
)


class Maker(Protocol):
    async def make(self, batch: str, tell: Callable[[str], None]) -> list[Made]:
        """Cancelling stops the program and everything it started."""


class MakeWorker:
    def __init__(self, workshop: Maker) -> None:
        self._workshop = workshop

    async def run(self, inputs: Fields, context: Context) -> MakeOutput:
        batch = ":".join(context.key)
        while True:
            await context.checkpoint()
            work = asyncio.create_task(self._workshop.make(batch, context.progress))
            pause = asyncio.create_task(context.wait_paused())
            try:
                await asyncio.wait({work, pause}, return_when=asyncio.FIRST_COMPLETED)
                if work.done():
                    if not (made := work.result()):
                        raise Refused("nothing_to_make")
                    return MakeOutput(made=made)
            finally:
                pause.cancel()
                work.cancel()
                await asyncio.gather(work, pause, return_exceptions=True)

    async def recover(self, inputs: Fields, saved: Data | None) -> Continue:
        """The queue keeps the last whole picture and the next step."""
        return Continue({})
