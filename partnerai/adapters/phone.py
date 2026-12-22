"""A short notice on the phone while the user is away (v1's night.py). Discord or ntfy."""

import asyncio
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


class Phone:
    def __init__(self, address: Path, name: str) -> None:
        """`address` holds one https address. It works like a password, so nobody else sees it."""
        self._address = address
        self._name = name

    async def send(self, text: str) -> bool:
        """False when it is not set up or did not work."""
        try:
            lines = self._address.read_text(encoding="utf-8-sig").split()
        except (OSError, ValueError):
            return False
        if not lines:
            return False
        try:
            await asyncio.to_thread(self._post, lines[0], text)
        except (OSError, ValueError) as err:
            log.warning("no phone notice: %s", getattr(err, "code", type(err).__name__))
            return False
        return True

    def _post(self, address: str, text: str) -> None:
        parts = urllib.parse.urlsplit(address)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError("only https")
        if parts.hostname in ("discord.com", "discordapp.com"):
            content = {"content": f"{self._name}：{text}", "allowed_mentions": {"parse": []}}
            data, kind = json.dumps(content).encode(), "application/json"
        else:
            data, kind = text.encode(), "text/plain; charset=utf-8"
        headers = {"Content-Type": kind, "User-Agent": "PartnerAI"}
        request = urllib.request.Request(address, data, headers)
        urllib.request.urlopen(request, timeout=15).close()
