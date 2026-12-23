import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, tzinfo
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .contracts import Side

Approval = Literal["never", "remote", "always"]


class Fields(BaseModel):
    __doc__ = "Base for the inputs and outputs of a skill."

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class Spoken[I: Fields, O: Fields]:
    cue: re.Pattern[str]
    what: str
    asks: tuple[str, ...]
    mentions: tuple[str, ...]
    inputs: Callable[[str, datetime], I]
    report: Callable[[I, O, tzinfo], str]
    quick: Literal["done", "found"] | None = None

    def reply(self, inputs: I) -> Literal["done", "found"] | None:
        return self.quick


@dataclass(frozen=True)
class Skill[I: Fields, O: Fields]:
    skill_id: str
    executor: Side
    inputs: type[I]
    output: type[O]
    describe: Callable[[I], str] = field(repr=False)
    permission: str | None = None
    approval: Approval = "never"
    time_limit: timedelta = timedelta(minutes=5)
    collect_within: timedelta = timedelta(hours=24)
    spoken: Spoken[I, O] | None = field(default=None, repr=False)

    def signature(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "executor": self.executor,
            "permission": self.permission,
            "approval": self.approval,
            "time_limit": self.time_limit.total_seconds(),
            "collect_within": self.collect_within.total_seconds(),
            "inputs": self.inputs.model_json_schema(),
            "output": self.output.model_json_schema(),
        }


AnySkill = Skill[Any, Any]


class Catalog:
    def __init__(self, skills: Iterable[AnySkill]) -> None:
        self._skills: dict[str, AnySkill] = {}
        for skill in skills:
            if skill.skill_id in self._skills:
                raise ValueError(f"skill registered twice: {skill.skill_id}")
            self._skills[skill.skill_id] = skill
        signatures = [self._skills[key].signature() for key in sorted(self._skills)]
        self.version = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()

    def __iter__(self) -> Iterator[AnySkill]:
        return iter(self._skills.values())

    def get(self, skill_id: str) -> AnySkill | None:
        return self._skills.get(skill_id)
