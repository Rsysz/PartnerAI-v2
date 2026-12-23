"""T3 · MUSE asks the always-on Mac about the PC and lets it wake the PC (v1's gate.py)."""

import asyncio
import base64
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Literal

log = logging.getLogger(__name__)

State = Literal["ready", "awake", "asleep"]


@dataclass(frozen=True)
class Gate:
    address: str
    proxy: str | None = None

    async def state(self) -> State | None:
        """None means that the Mac does not answer either."""
        return await asyncio.to_thread(self._call, "/pc", None, 30)

    async def wake(self, wait: int = 90) -> State | None:
        """Send a wake signal and wait until the PC can be reached or the time is over."""
        return await asyncio.to_thread(self._call, "/wake", {"wait": wait}, wait + 30)

    def _call(self, path: str, body: dict[str, int] | None, limit: float) -> State | None:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"http://{self.address}{path}", data, {"Content-Type": "application/json"}
        )
        if self.proxy:  # not by a ProxyHandler, which would leave it out for hosts in NO_PROXY
            way = urllib.parse.urlsplit(self.proxy)
            login, _, host = way.netloc.rpartition("@")
            if login:
                token = base64.b64encode(urllib.parse.unquote_to_bytes(login)).decode()
                request.add_unredirected_header("Proxy-Authorization", f"Basic {token}")
            request.set_proxy(host, way.scheme)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(2):  # the first call after a while has to find its way through Tailscale
            try:
                with opener.open(request, timeout=limit) as response:
                    state = json.loads(response.read())["state"]
                    return state if state in ("ready", "awake", "asleep") else None
            except urllib.error.HTTPError as err:
                log.warning("the gate refused: %s", err.code)
                return None
            except (OSError, ValueError, KeyError, TypeError) as err:
                log.info("the gate does not answer: %s", type(err).__name__)
        return None
