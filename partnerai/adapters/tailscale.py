"""Who is calling over the private network. Tailscale proves the device, X1 decides the rest."""

import json
import os
import shutil
from pathlib import Path

from .process import run


def _program() -> str | None:
    installed = (
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Tailscale/tailscale.exe"
    )
    return shutil.which("tailscale") or (str(installed) if installed.exists() else None)


async def _ask(*args: str) -> str | None:
    program = _program()
    if program is None:
        return None
    try:
        result = await run([program, *args], limit=10)
    except (OSError, TimeoutError):
        return None
    return result.out.decode("utf-8", "replace") if result.code == 0 else None


async def own_address() -> str | None:
    """This PC's address in the private network, or None while Tailscale is off."""
    return next(iter((await _ask("ip", "-4") or "").split()), None)


async def is_device(address: str, name: str) -> bool:
    try:
        node = json.loads(await _ask("whois", "--json", address) or "null")["Node"]
        found = node.get("ComputedName") or node.get("Name") or ""
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
    return bool(found) and found.split(".")[0].lower() == name.lower()
