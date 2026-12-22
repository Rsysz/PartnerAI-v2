"""S2 · Gameplay. The session owns the match, checks every move and confirms every outcome.

The rules come from v1's Neuro protocol: offer the legal actions, explain a refusal and choose
again, and never repeat an action whose result is unknown.
"""

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
from typing import Annotated, Any, Literal, Protocol

from pydantic import Field

from ..core import words
from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.tasks import Context, Continue, Refused, Uncertain, Unknown

TRIES = 4  # choices for one position before giving up, as in v1
PERMISSION = "game.control"


class GameInputs(Fields):
    rounds: Annotated[int, Field(ge=1, le=10)] = 1


class GameOutput(Fields):
    game: str
    wins: int
    losses: int
    draws: int


ROUNDS = re.compile(r"(\d+|[一二兩三四五六七八九十]{1,3})\s*[局盤把場]")


def asked(text: str, now: datetime) -> GameInputs:
    found = ROUNDS.search(text)
    return GameInputs(rounds=min(max(int(words.number(found[1])), 1), 10) if found else 1)


def report(inputs: GameInputs, output: GameOutput, zone: tzinfo) -> str:
    return f"{output.game}：{output.wins} 勝 {output.losses} 敗 {output.draws} 和"


GAME = Skill(
    skill_id="game.play",
    executor="pc",
    inputs=GameInputs,
    output=GameOutput,
    describe=lambda i: f"在電腦上玩 {i.rounds} 局遊戲",
    permission=PERMISSION,
    approval="remote",
    time_limit=timedelta(minutes=30),
    collect_within=timedelta(hours=2),
    spoken=Spoken(
        cue=re.compile(r"玩|下棋|[一二兩三四五六七八九十\d]\s*[局盤]|井字|圈圈叉叉|遊戲"),
        what="開一局遊戲來玩",
        asks=("來一局", "你去玩一盤"),
        mentions=("這遊戲真難", "我要跟朋友去玩", "你愛玩什麼"),
        inputs=asked,
        report=report,
    ),
)

Result = Literal["win", "loss", "draw"]


@dataclass(frozen=True)
class Action:
    name: str
    about: str
    schema: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Position:
    """Everything the game shows. `mark` identifies this exact position."""

    text: str
    actions: tuple[Action, ...]
    results: tuple[Result, ...]
    """Finished rounds since the session began."""
    mark: str


@dataclass(frozen=True)
class Move:
    name: str
    data: Any = None
    remark: str | None = None
    """What the character would like to say about it."""


@dataclass(frozen=True)
class Outcome:
    done: bool | None
    """None means the game did not answer, so nobody knows."""
    note: str = ""


class Game(Protocol):
    name: str

    async def look(self) -> Position: ...

    async def act(self, name: str, data: Any) -> Outcome: ...


Choose = Callable[[Position, str], Awaitable[Move]]
"""(position, why the last choice failed) to a move. The model sits behind this."""
Act = Callable[[Game, Move], Awaitable[Outcome]]
"""The guarded way to touch the game (B6)."""


class GameWorker:
    def __init__(self, connect: Callable[[], Awaitable[Game]], choose: Choose, act: Act) -> None:
        self._connect = connect
        self._choose = choose
        self._act = act

    async def run(self, inputs: GameInputs, context: Context) -> GameOutput:
        game = await self._open()
        position = await game.look()
        saved = context.saved or {}
        skip = saved.get("skip")
        first = skip if isinstance(skip, int) else len(position.results)
        context.save({"skip": first, "mark": position.mark})
        played = position.results[first:]
        while len(played) < inputs.rounds:
            context.progress(f"{game.name}：第 {len(played) + 1} 局")
            position = await self._move(game, position, context, first)
            ended = position.results[first:]
            if len(ended) > len(played):
                context.progress(f"{game.name}：{score(ended)}")
            played = ended
        return GameOutput(
            game=game.name,
            wins=played.count("win"),
            losses=played.count("loss"),
            draws=played.count("draw"),
        )

    async def _open(self) -> Game:
        try:
            return await self._connect()
        except OSError:
            raise Refused("game_unreachable") from None

    async def _move(self, game: Game, position: Position, context: Context, first: int) -> Position:
        trouble = ""
        for _ in range(TRIES):
            await context.checkpoint()
            move = await self._choose(position, trouble)
            trouble = problem(position, move) or ""
            if trouble:
                continue
            context.save({"skip": first, "mark": position.mark, "move": move.name})
            async with context.acting():
                outcome = await self._act(game, move)
            if outcome.done is None:
                raise Uncertain("game_did_not_answer")
            after = await game.look()
            if outcome.done and after.mark != position.mark:
                context.save({"skip": first, "mark": after.mark})
                if move.remark:
                    context.remark("game", move.remark)
                return after
            trouble = outcome.note or "這個動作沒有成功"
        raise Refused("no_legal_move")

    async def recover(self, inputs: GameInputs, saved: Data | None) -> Continue | Unknown:
        """The position itself tells whether the last move counted, so ask the game."""
        if not saved:
            return Continue({})
        try:
            game = await self._connect()
            await game.look()
        except OSError:
            return Unknown("game_unreachable")
        return Continue(saved)


def score(results: tuple[Result, ...]) -> str:
    return f"{results.count('win')} 勝 {results.count('loss')} 敗 {results.count('draw')} 和"


def problem(position: Position, move: Move) -> str | None:
    """Why this move is not allowed, in words the model can use for its next choice."""
    action = next((a for a in position.actions if a.name == move.name), None)
    if action is None:
        return f"沒有 {move.name} 這個動作，只能選 {'、'.join(a.name for a in position.actions)}"
    return mismatch(move.data, action.schema) if action.schema else None


KINDS: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "null": type(None),
}


def mismatch(value: Any, schema: Mapping[str, Any], where: str = "data") -> str | None:
    """Check the common JSON Schema rules, as v1 did. The game checks everything again."""
    if "const" in schema and value != schema["const"]:
        return f"{where} 要是 {schema['const']}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} 只能是 {json.dumps(schema['enum'], ensure_ascii=False)}"
    wanted = schema.get("type") or []
    wanted = wanted if isinstance(wanted, list) else [wanted]
    if wanted and not any(_is(value, kind) for kind in wanted):
        return f"{where} 的型別要是 {'、'.join(wanted)}"
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                return f"{where} 少了 {name}"
        for name, rule in schema.get("properties", {}).items():
            if name in value and (wrong := mismatch(value[name], rule, f"{where}.{name}")):
                return wrong
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            if wrong := mismatch(item, schema["items"], f"{where}[{i}]"):
                return wrong
    if isinstance(value, int | float) and not isinstance(value, bool):
        low, high = schema.get("minimum", value), schema.get("maximum", value)
        if not low <= value <= high:
            return f"{where} 要在 {low} 到 {high} 之間"
    return None


def _is(value: Any, kind: str) -> bool:
    if isinstance(value, bool):
        return kind == "boolean"
    return isinstance(value, KINDS.get(kind, object))
