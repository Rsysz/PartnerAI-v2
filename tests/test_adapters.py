"""The thin layers around Windows, the model server and the desktop program."""

import asyncio
import io
import json
import logging
import os
import tracemalloc
from datetime import timedelta
from pathlib import Path

import pytest

from partnerai.adapters import windows
from partnerai.adapters.llama import LlamaServer
from partnerai.adapters.phone import Phone
from partnerai.adapters.stdio import Desktop
from partnerai.core.contracts import Notice, Source, UserInput, dump
from tests.support import until

ON_WINDOWS = pytest.mark.skipif(os.name != "nt", reason="needs Windows")

# ── Windows ──


@ON_WINDOWS
@pytest.mark.parametrize(
    ("written", "wanted"),
    [
        ("你后面的信息", "你後面的訊息"),
        ("这里面有什么", "這裡面有什麼"),
        ("皇后和影后", "皇后和影后"),
        ("早就是繁體了", "早就是繁體了"),
        ("", ""),
    ],
)
def test_simplified_characters_become_traditional(written, wanted):
    assert windows.traditional(written) == wanted


@pytest.mark.parametrize(
    ("app", "title", "hidden"),
    [
        ("keepass.exe", "", True),
        ("chrome.exe", "玉山銀行 - Google Chrome", True),
        ("chrome.exe", "新無痕式分頁", True),
        ("chrome.exe", "Bankai 角色介紹", False),
        ("code.exe", "home.py", False),
        ("line.exe", "小明", True),
    ],
)
def test_private_windows_have_no_name(app, title, hidden):
    assert windows.private(app, title, ["小明"]) is hidden


def test_the_private_list_belongs_to_the_user(tmp_path):
    file = tmp_path / "private.txt"
    assert windows.words_in(file) == []
    file.write_text("小明\n\n  Diary \n", encoding="utf-8-sig")
    assert windows.words_in(file) == ["小明", "diary"]


@ON_WINDOWS
@pytest.mark.integration
async def test_windows_answers_about_the_foreground():
    here = windows.Windows(lambda: [])
    seen = here.look()
    assert seen.idle >= timedelta(0) and not (seen.locked and seen.full)
    activity = Source(source_id="activity", kind="activity", label="")
    unknown = Source(source_id="window:x", kind="window", label="")
    assert not here.is_private(activity) and here.is_private(unknown)


# ── Phone ──


async def test_without_an_address_nothing_is_sent(tmp_path):
    address = tmp_path / "phone.txt"
    phone = Phone(address, "希亞")
    assert await phone.send("嗨") is False
    address.write_text("\n", encoding="utf-8")
    assert await phone.send("嗨") is False


@pytest.mark.integration
async def test_an_address_without_encryption_is_refused(tmp_path, caplog):
    address = tmp_path / "phone.txt"
    address.write_text("http://example.org/secret", encoding="utf-8")
    assert await Phone(address, "希亞").send("嗨") is False
    assert "secret" not in caplog.text, "the address works like a password"


# ── The desktop program ──


@pytest.mark.integration
async def test_one_message_per_line_in_both_directions(caplog):
    to_us, from_desktop = os.pipe()
    to_desktop, from_us = os.pipe()
    with (
        os.fdopen(to_us, "rb") as source, os.fdopen(from_us, "wb") as sink,
        os.fdopen(to_desktop, "rb") as reads,
    ):  # fmt: skip
        with os.fdopen(from_desktop, "wb") as writes:
            line = Desktop(source, sink)
            for text in (
                '{"schema_version":1,"type":"UserInput","turn_id":"t-1","text":"你好"}',
                "",
                '{"schema_version":1,"type":"UserInput","turn_id":"t-2","text":["秘密"]}',
                '{"type":"Cancel","turn_id":"t-1"}',
                '{"schema_version":1,"type":"Cancel","turn_id":"t-1"}',
            ):
                writes.write(text.encode() + b"\n")
        with caplog.at_level(logging.ERROR):
            found = [message async for message in line.messages()]
        assert [m.type for m in found] == ["UserInput", "Cancel"] and found[0].text == "你好"
        assert len(caplog.records) == 2 and "秘密" not in caplog.text
        line.send(Notice(text="哈囉"))
        line.close()
        assert json.loads(reads.readline())["text"] == "哈囉"


@pytest.mark.integration
async def test_a_picture_does_not_stay_in_memory_until_the_next_message():
    to_us, from_desktop = os.pipe()
    message = UserInput(turn_id="t-1", text="這是什麼？", image="A" * 5_000_000)
    assert "AAAA" not in repr(message)
    line = dump(message).encode() + b"\n"
    del message
    with (
        os.fdopen(to_us, "rb") as source, os.fdopen(from_desktop, "wb") as writes,
        io.BytesIO() as sink,
    ):  # fmt: skip
        tracemalloc.start()
        try:
            messages = Desktop(source, sink).messages()
            await asyncio.to_thread(writes.write, line)
            writes.flush()
            assert len((await anext(messages)).image) == 5_000_000
            waiting = asyncio.ensure_future(anext(messages, None))
            await asyncio.sleep(0.1)
            assert tracemalloc.get_traced_memory()[0] < 1_000_000
        finally:
            tracemalloc.stop()
        writes.close()
        assert await waiting is None


# ── The model server ──


class Server:
    """Answers like llama-server, in pieces that end anywhere."""

    def __init__(self, status="200 OK", body=b"", cut=False):
        self.status, self.body, self.cut = status, body, cut
        self.request = b""
        self.left = asyncio.Event()

    async def __call__(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
        self.request = head + await reader.readexactly(size)
        writer.write(f"HTTP/1.1 {self.status}\r\nTransfer-Encoding: chunked\r\n\r\n".encode())
        for i in range(0, len(self.body), 7):
            piece = self.body[i : i + 7]
            writer.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            await writer.drain()
        if not self.cut:
            writer.write(b"0\r\n\r\n")
        elif await reader.read() == b"":
            self.left.set()
        writer.close()


def stream(*texts, end=True):
    parts = [
        json.dumps({"choices": [{"delta": {"content": t}}]}, ensure_ascii=False) for t in texts
    ]
    return "".join(f"data: {p}\n\n" for p in [*parts, *(["[DONE]"] if end else [])]).encode()


async def ask(server, **options):
    async with await asyncio.start_server(server, "127.0.0.1", 0) as listening:
        model = LlamaServer(Path("x"), Path("y"), memory=1)
        model._port = listening.sockets[0].getsockname()[1]
        return await model.write([{"role": "user", "content": "嗨"}], **options)


@pytest.mark.integration
async def test_the_answer_grows_while_the_model_writes():
    server, seen = Server(body=stream("你", "好", "啊")), []
    text = await ask(server, on_text=seen.append, schema={"type": "object"}, temperature=0.5)
    assert text == "你好啊" and seen == ["你", "你好", "你好啊"]
    body = json.loads(server.request.partition(b"\r\n\r\n")[2])
    assert body["temperature"] == 0.5 and body["response_format"]["type"] == "json_schema"
    assert b"Authorization: Bearer" in server.request


@pytest.mark.integration
async def test_half_an_answer_is_an_error():
    with pytest.raises(ConnectionError, match="in the middle"):
        await ask(Server(body=stream("你", end=False)))
    with pytest.raises(ConnectionError, match="busy"):
        await ask(Server(status="503 Service Unavailable", body=b'{"error":"busy"}'))


@pytest.mark.integration
async def test_stopping_closes_the_connection():
    """That is how the server learns that nobody waits for the rest."""
    server = Server(body=stream("你", end=False), cut=True)
    seen: list[str] = []
    work = asyncio.create_task(ask(server, on_text=seen.append))
    await until(lambda: seen)
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)
    await asyncio.wait_for(server.left.wait(), 5)


@pytest.mark.integration
async def test_a_missing_model_file_is_named(tmp_path):
    model = LlamaServer(tmp_path / "server.exe", tmp_path / "model.gguf", memory=1)
    with pytest.raises(FileNotFoundError, match=r"server\.exe"):
        await model.load()
    assert not model.alive
