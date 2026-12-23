"""B5 · ComfyUI, which paints the character and splits the paintings into layers."""

import json
import os
import secrets
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from .process import HIDDEN
from .windows import end_all, end_with_us

START_LIMIT = 180
RENDER_LIMIT = 600


class Comfy:
    """Uses a ComfyUI that already runs, or starts one that ends together with this program."""

    def __init__(self, address: str, folder: Path, go_on: Callable[[], None]) -> None:
        """`go_on` is called while it waits, and raises when it shall not wait any longer."""
        self.address = address.rstrip("/")
        self._folder = folder
        self._go_on = go_on
        self._process: subprocess.Popen[bytes] | None = None
        self._job: object = None

    def __enter__(self) -> "Comfy":
        if not self._answers():
            self._start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._process:
            end_all(self._job)
            self._job = None
            self._process.kill()
            self._process.wait()
            self._process = None
        else:
            with suppress(OSError):
                self.free()  # a server he started himself stays up

    def upload(self, picture: bytes, name: str) -> None:
        """Into the input folder, where `LoadImage` finds it. The same name replaces the old one."""
        mark = f"partnerai{secrets.token_hex(8)}"
        head = (
            f'--{mark}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
            f'--{mark}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        )
        body = head.encode() + picture + f"\r\n--{mark}--\r\n".encode()
        self._call("/upload/image", body, f"multipart/form-data; boundary={mark}")

    def render(self, workflow: dict[str, Any]) -> bytes:
        """The picture that the node `save` shows."""
        job = json.loads(self._post("/prompt", {"prompt": workflow}))["prompt_id"]
        end = time.monotonic() + RENDER_LIMIT
        while time.monotonic() < end:
            try:
                self._go_on()
            except BaseException:
                if not self._process:
                    with suppress(OSError):
                        self._post("/interrupt", {"prompt_id": job})
                raise
            done = json.loads(self._call(f"/history/{job}")).get(job)
            if done:
                if done["status"]["status_str"] != "success":
                    problem = json.dumps(done["status"]["messages"][-1], ensure_ascii=False)
                    raise ConnectionError(f"出圖失敗：{problem[:800]}")
                image = done["outputs"]["save"]["images"][0]
                return self._call("/view?" + urllib.parse.urlencode(image))
            time.sleep(0.5)
        raise ConnectionError("出圖逾時")

    def free(self) -> None:
        """The next model needs the memory of the graphics card."""
        self._post("/free", {"unload_models": True, "free_memory": True})

    # ── The program ──

    def _start(self) -> None:
        python = self._folder / ".venv/Scripts/python.exe"
        if not python.exists():
            raise FileNotFoundError(f"找不到 ComfyUI：{python}")
        where = urllib.parse.urlsplit(self.address)
        self._process = subprocess.Popen(
            [python, "main.py", "--listen", str(where.hostname), "--port", str(where.port),
             "--disable-auto-launch"],
            cwd=self._folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=HIDDEN,
        )  # fmt: skip
        end = time.monotonic() + START_LIMIT
        try:
            if os.name == "nt":
                self._job = end_with_us(self._process.pid)
            while not self._answers():
                self._go_on()
                if self._process.poll() is not None or time.monotonic() > end:
                    raise ConnectionError(f"ComfyUI 開不起來：{self._folder}")
                time.sleep(1)
        except BaseException:
            self.__exit__()
            raise

    def _answers(self) -> bool:
        try:
            self._call("/system_stats", limit=3)
        except OSError:
            return False
        return True

    # ── HTTP ──

    def _post(self, path: str, body: dict[str, Any]) -> bytes:
        return self._call(path, json.dumps(body).encode(), "application/json")

    def _call(
        self, path: str, body: bytes | None = None, kind: str = "", limit: float = 60
    ) -> bytes:
        request = urllib.request.Request(
            self.address + path, body, {"Content-Type": kind} if kind else {}
        )
        try:
            with urllib.request.urlopen(request, timeout=limit) as response:
                answer: bytes = response.read()
                return answer
        except urllib.error.HTTPError as err:
            problem = err.read().decode("utf-8", "replace")[:800]
            raise ConnectionError(f"ComfyUI 拒絕：{problem}") from None
