"""MUSE hands a line to the character on the PC while the user is there (v1's `link.py pet`)."""

from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Annotated

from pydantic import StringConstraints

from ..core.catalog import Fields, Skill
from ..core.contracts import Data, Emotion, Id
from ..core.tasks import Context, Unknown


class SayInputs(Fields):
    text: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    topic: Id
    emotion: Emotion = "calm"


class SayOutput(Fields):
    shown: bool
    """False when the user was busy until the line had lost its point."""


SAY = Skill(
    skill_id="companion.say",
    executor="pc",
    inputs=SayInputs,
    output=SayOutput,
    describe=lambda i: f"讓桌面上的角色說：「{i.text}」",
    time_limit=timedelta(minutes=30),
    collect_within=timedelta(minutes=30),
)

Offer = Callable[[SayInputs], Awaitable[bool]]


class SayWorker:
    def __init__(self, offer: Offer) -> None:
        self._offer = offer

    async def run(self, inputs: SayInputs, context: Context) -> SayOutput:
        return SayOutput(shown=await self._offer(inputs))

    async def recover(self, inputs: SayInputs, saved: Data | None) -> Unknown:
        """Saying it twice is worse than not knowing."""
        return Unknown("interrupted")
