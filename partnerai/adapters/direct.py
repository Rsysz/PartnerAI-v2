"""T1 · The fast route while the PC is awake. MUSE opens the connection, then both sides talk."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Protocol

from pydantic import ValidationError
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import WebSocketException
from websockets.http11 import Request, Response

from ..core.contracts import Ack, Envelope, Hello, complaint, dump, frame, load
from ..core.endpoint import Endpoint, Mismatch

log = logging.getLogger(__name__)

GREETING = 10
RETRY = 60


class Socket(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...

    def __aiter__(self) -> AsyncIterator[str | bytes]: ...


async def converse(end: Endpoint, socket: Socket) -> None:
    """Greet, then move messages in both directions until the connection ends."""
    await _greet(end, socket)
    await _move(end, socket)


async def _greet(end: Endpoint, socket: Socket) -> None:
    await socket.send(dump(end.hello()))
    async with asyncio.timeout(GREETING):
        first = _read(await socket.recv())
    if not isinstance(first, Hello):
        raise Mismatch("對方沒有先打招呼")
    end.greet(first)
    end.ask_about_open_tasks()


async def _move(end: Endpoint, socket: Socket) -> None:
    with end.exchange.listening() as news:
        sending = asyncio.create_task(_send(end, socket, news))
        try:
            async for raw in socket:
                message = _read(raw)
                if isinstance(message, Envelope):
                    if end.exchange.take(message):
                        await socket.send(dump(Ack(message_id=message.message_id)))
                elif isinstance(message, Ack):
                    end.exchange.confirmed(message.message_id)
        finally:
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)


async def _send(end: Endpoint, socket: Socket, news: asyncio.Event) -> None:
    sent: set[str] = set()
    while True:
        news.clear()
        for envelope in end.exchange.waiting():
            if envelope.message_id not in sent:
                sent.add(envelope.message_id)
                await socket.send(dump(envelope))
        await news.wait()


def _read(raw: str | bytes) -> Hello | Envelope | Ack:
    try:
        return load(frame, raw)
    except (ValidationError, ValueError) as err:
        log.warning("unreadable message: %s", complaint(err))
        raise Mismatch("收到看不懂的訊息，兩邊的版本可能不同") from None


class DirectServer:
    """The PC's side. It only listens on the private address, and only for one named device."""

    def __init__(
        self,
        end: Endpoint,
        *,
        address: Callable[[], Awaitable[str | None]],
        port: int,
        allowed: Callable[[str], Awaitable[bool]],
        changed: Callable[[], None] = lambda: None,
        notice: Callable[[str], None] = lambda text: None,
    ) -> None:
        self._end = end
        self._address = address
        self._port = port
        self._allowed = allowed
        self._changed = changed
        self._notice = notice
        self.open_at: str | None = None
        """`host:port` while it listens."""
        self.connections = 0

    async def run(self) -> None:
        """Tailscale may start later than this program, or stop for a while."""
        while True:
            host = await self._address()
            if host:
                try:
                    await self._listen(host)
                except OSError as err:
                    log.warning("cannot listen on %s: %s", host, err)
                finally:
                    self._set(None)
            await asyncio.sleep(RETRY)

    async def _listen(self, host: str) -> None:
        async with serve(self._meet, host, self._port, process_request=self._check) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            self._set(f"{host}:{port}")
            while True:
                await asyncio.sleep(RETRY)
                if await self._address() != host:
                    return

    def _set(self, open_at: str | None) -> None:
        if self.open_at != open_at:
            self.open_at = open_at
            log.info("direct route: %s", open_at or "closed")
            self._changed()

    async def _check(self, connection: ServerConnection, request: Request) -> Response | None:
        caller = str(connection.remote_address[0])
        if await self._allowed(caller):
            return None
        log.warning("refused a connection from %s", caller)
        return connection.respond(HTTPStatus.FORBIDDEN, "not allowed\n")

    async def _meet(self, connection: ServerConnection) -> None:
        self.connections += 1
        try:
            await converse(self._end, connection)
        except Mismatch as err:
            self._notice(str(err))
        except (TimeoutError, WebSocketException) as err:
            log.info("direct connection ended: %s", err)
        finally:
            self.connections -= 1


@asynccontextmanager
async def dial(
    end: Endpoint, address: str, proxy: str | None = None
) -> AsyncIterator[asyncio.Task[None]]:
    """MUSE's side. Both have greeted when the block begins. Messages move while it runs, or
    until the yielded task ends. Raises OSError when nobody answers."""
    try:
        async with connect(f"ws://{address}/", proxy=proxy, open_timeout=30) as socket:
            await _greet(end, socket)
            talk = asyncio.create_task(_move(end, socket))
            try:
                yield talk
            finally:
                talk.cancel()
                await asyncio.gather(talk, return_exceptions=True)
    except (OSError, WebSocketException) as err:
        raise OSError(f"直連不通：{type(err).__name__}") from err
