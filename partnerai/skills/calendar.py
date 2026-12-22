"""S1 · Calendar lookup. MUSE runs it with the connected account, which never leaves MUSE."""

import re
from collections.abc import Sequence
from datetime import datetime, timedelta, tzinfo
from typing import Annotated, Literal, Protocol

from pydantic import AwareDatetime, Field, model_validator

from ..core import words
from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.tasks import Context, Continue, Refused

LONGEST = timedelta(days=31)
Detail = Literal["title", "start", "end"]


class CalendarInputs(Fields):
    """An exact range with a time zone, so MUSE does not have to guess what "tomorrow" means."""

    start: AwareDatetime
    end: AwareDatetime
    limit: Annotated[int, Field(ge=1, le=20)] = 5
    details: tuple[Detail, ...] = ("title", "start")

    @model_validator(mode="after")
    def _range(self) -> "CalendarInputs":
        if not timedelta(0) < self.end - self.start <= LONGEST:
            raise ValueError("the range must be positive and at most 31 days")
        return self


class Event(Fields):
    title: str | None = None
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None


class CalendarOutput(Fields):
    events: tuple[Event, ...]
    more: bool = False
    """There were further events in the range."""


def asked(text: str, now: datetime) -> CalendarInputs:
    start, end = words.span(text, now)
    return CalendarInputs(start=start, end=end, limit=10)


def report(inputs: CalendarInputs, output: CalendarOutput, zone: tzinfo) -> str:
    start, end = inputs.start.astimezone(zone), inputs.end.astimezone(zone)
    last = end - timedelta(seconds=1)
    one_day = start.date() == last.date()
    when = words.day_name(start) if one_day else f"{words.day_name(start)}到{words.day_name(last)}"
    if not output.events:
        return f"{when}沒有行程。"
    rows = [f"{when}的行程："]
    for event in output.events:
        at = event.start.astimezone(zone) if event.start else None
        clock = (
            f"{at:%H:%M} " if at and one_day else f"{words.day_name(at)} {at:%H:%M} " if at else ""
        )
        rows.append(f"• {clock}{event.title or '（沒有標題）'}")
    if output.more:
        rows.append("後面還有。")
    return "\n".join(rows)


CALENDAR = Skill(
    skill_id="calendar.lookup",
    executor="muse",
    inputs=CalendarInputs,
    output=CalendarOutput,
    describe=lambda i: f"查看 {i.start:%m/%d %H:%M} 到 {i.end:%m/%d %H:%M} 的行程",
    permission="calendar.read",
    time_limit=timedelta(minutes=2),
    collect_within=timedelta(hours=13),
    spoken=Spoken(
        cue=re.compile(
            r"行程|行事曆|日曆|會議|開會|有空|沒空|有約|沒約|有事嗎|有沒有(?:事|約|安排)"
            r"|什麼(?:事|安排)|面試|約會|預約|看診"
        ),
        what="查他自己的行程、會議、有沒有空",
        asks=("明天有會嗎", "這週哪天有空"),
        mentions=("會開好久", "你有空嗎"),
        inputs=asked,
        report=report,
    ),
)


class Denied(Exception):
    """The account owner or the platform refused the access."""


class CalendarTool(Protocol):
    """M2. One read with the connected account."""

    async def events(self, start: AwareDatetime, end: AwareDatetime) -> Sequence[Event]: ...


class CalendarWorker:
    def __init__(self, tool: CalendarTool) -> None:
        self._tool = tool

    async def run(self, inputs: CalendarInputs, context: Context) -> CalendarOutput:
        try:
            found = await self._tool.events(inputs.start, inputs.end)
        except Denied:
            raise Refused("calendar_denied") from None
        inside = sorted(
            (e for e in found if e.start and inputs.start <= e.start < inputs.end),
            key=lambda e: e.start or inputs.start,
        )
        asked = inside[: inputs.limit]
        return CalendarOutput(
            events=tuple(Event(**{d: getattr(e, d) for d in inputs.details}) for e in asked),
            more=len(inside) > len(asked),
        )

    async def recover(self, inputs: CalendarInputs, saved: Data | None) -> Continue:
        """Reading again changes nothing."""
        return Continue(saved or {})
