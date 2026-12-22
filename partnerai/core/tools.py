"""B6 · The only way to act outside this program: known tools, checked inputs, one run.

A tool runs because a skill or the user asked for it. Observed text never reaches this module.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import ValidationError

from .catalog import Fields
from .contracts import Side
from .tasks import Ask, Refused, Uncertain

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool[I: Fields, O]:
    tool_id: str
    inputs: type[I]
    run: Callable[[I], Awaitable[O]]
    describe: Callable[[I], str]
    permission: str | None = None
    ask: bool = False
    """Ask the user about exactly this action, every time."""
    time_limit: timedelta = timedelta(seconds=30)


class Tools:
    def __init__(
        self,
        tools: Iterable[Tool[Any, Any]],
        *,
        ask: Ask,
        permissions: Callable[[], frozenset[str]],
    ) -> None:
        self._tools = {tool.tool_id: tool for tool in tools}
        self._ask = ask
        self._permissions = permissions

    async def call(self, tool_id: str, inputs: dict[str, Any], asked_by: Side) -> Any:
        """Run it once. Raises Refused before anything happened, Uncertain when nobody knows."""
        tool = self._tools.get(tool_id)
        if tool is None:
            raise Refused(f"unknown_tool:{tool_id}")
        try:
            checked = tool.inputs.model_validate(inputs)
        except ValidationError as err:
            place = ".".join(str(part) for part in err.errors()[0]["loc"]) or "inputs"
            raise Refused(f"invalid_input:{place}") from None
        self._check(tool)
        if tool.ask:
            verdict = await self._ask(asked_by, tool_id, tool.describe(checked))
            if verdict != "approved":
                raise Refused("declined" if verdict == "declined" else "approval_expired")
            self._check(tool)  # the user may have changed the settings meanwhile
        clock = asyncio.get_running_loop().time
        began = clock()
        try:
            async with asyncio.timeout(tool.time_limit.total_seconds()):
                result = await tool.run(checked)
        except TimeoutError:
            log.warning("tool %s: no answer", tool_id)
            raise Uncertain("tool_did_not_answer") from None
        log.info("tool %s: done in %.2f s", tool_id, clock() - began)
        return result

    def _check(self, tool: Tool[Any, Any]) -> None:
        if tool.permission and tool.permission not in self._permissions():
            raise Refused(f"permission_missing:{tool.permission}")
