"""Small programs that run in the background without a window."""

import asyncio
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

HIDDEN: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Output:
    code: int
    out: bytes
    err: str


async def run(
    command: Sequence[str],
    *,
    data: bytes = b"",
    env: Mapping[str, str] | None = None,
    limit: float = 60,
) -> Output:
    """Run to the end. It always gets its own input, or git would wait for ours (v1)."""
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, **(env or {})},
        creationflags=HIDDEN,
    )
    try:
        async with asyncio.timeout(limit):
            out, err = await process.communicate(data)
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    return Output(process.returncode or 0, out, err.decode("utf-8", "replace").strip())
