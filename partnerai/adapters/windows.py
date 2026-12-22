"""What Python itself asks Windows: the foreground program, the private list and text conversion.

Only system calls, no screenshots. A window from the private list has no name for anyone else.
The calls and the list come from v1's watch.py and chat.py.
"""

import ctypes
import os
import re
from collections.abc import Callable, Sequence
from ctypes import wintypes
from datetime import timedelta
from pathlib import Path

from ..core.contracts import Rect, Source
from ..core.observing import Seen

PRIVATE = re.compile(
    r"1password|keepass|bitwarden|dashlane|lastpass|enpass|proton ?pass"
    r"|inprivate|incognito|private browsing|無痕|隱私瀏覽|私密瀏覽"
    r"|銀行|網銀|\bbank(ing)?\b|郵局|證券|密碼|password",
    re.I,
)
DESKTOP = ("Progman", "WorkerW", "Shell_TrayWnd", "")
LOCKED = 1  # or a screen saver. The lock screen covers the monitor, but it needs no GPU
FULL_STATES = (2, 3, 4)  # busy, a full-screen game, a presentation


def words_in(file: Path) -> list[str]:
    """The user's own words for private windows, one per line. Read again on every look."""
    try:
        text = file.read_text(encoding="utf-8-sig")
    except (OSError, ValueError):
        return []
    return [line.strip().lower() for line in text.splitlines() if line.strip()]


def private(app: str, title: str, words: Sequence[str]) -> bool:
    text = f"{app} {title}".lower()
    return bool(PRIVATE.search(text)) or any(word in text for word in words)


class Windows:
    """The PC's side of P2: `look` for structured activity, `is_private` before any picture."""

    def __init__(self, words: Callable[[], Sequence[str]]) -> None:
        self._words = words
        self._user = ctypes.WinDLL("user32")
        self._kernel = ctypes.WinDLL("kernel32")
        self._shell = ctypes.WinDLL("shell32")
        self._dwm = ctypes.WinDLL("dwmapi")
        self._user.GetForegroundWindow.restype = wintypes.HWND
        self._user.MonitorFromWindow.restype = wintypes.HANDLE
        self._kernel.OpenProcess.restype = wintypes.HANDLE

    def look(self) -> Seen:
        window = wintypes.HWND(self._user.GetForegroundWindow())
        app, title = self._names(window)
        hidden = private(app, title, self._words())
        if hidden:
            app = title = ""
        state = self._state()
        locked = state == LOCKED
        full = not locked and (state in FULL_STATES or self._covers_monitor(window))
        box = None if hidden or full or locked else self._frame(window)
        return Seen(app, title, self._idle(), full, locked, box)

    def is_private(self, source: Source) -> bool:
        """For a screen, any visible private window counts, on whichever monitor it is."""
        words = self._words()
        if source.kind == "activity":
            return False
        if source.kind == "window":
            handle = source.source_id.split(":")[1:2]
            if not handle or not handle[0].isdigit():
                return True  # it cannot be checked, so it is not read
            return private(*self._names(wintypes.HWND(int(handle[0]))), words)
        return any(private(*self._names(window), words) for window in self._visible())

    # ── One window ──

    def _names(self, window: wintypes.HWND) -> tuple[str, str]:
        title = ctypes.create_unicode_buffer(300)
        self._user.GetWindowTextW(window, title, 300)
        owner = wintypes.DWORD()
        self._user.GetWindowThreadProcessId(window, ctypes.byref(owner))
        return self._program(owner.value).lower(), title.value.strip()[:120]

    def _program(self, process_id: int) -> str:
        process = self._kernel.OpenProcess(0x1000, False, process_id)  # only its name
        if not process:
            return ""
        try:
            name, size = ctypes.create_unicode_buffer(400), wintypes.DWORD(400)
            ok = self._kernel.QueryFullProcessImageNameW(
                wintypes.HANDLE(process), 0, name, ctypes.byref(size)
            )
            return os.path.basename(name.value) if ok else ""
        finally:
            self._kernel.CloseHandle(wintypes.HANDLE(process))

    def _visible(self) -> list[wintypes.HWND]:
        found: list[wintypes.HWND] = []

        def each(handle: int, _: int) -> bool:
            window = wintypes.HWND(handle)
            if self._user.IsWindowVisible(window) and not self._user.IsIconic(window):
                hidden = wintypes.DWORD()  # a window on another virtual desktop is "cloaked"
                self._dwm.DwmGetWindowAttribute(window, 14, ctypes.byref(hidden), 4)
                if not hidden.value:
                    found.append(window)
            return True

        callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        self._user.EnumWindows(callback(each), 0)
        return found

    def _idle(self) -> timedelta:
        class LastInput(ctypes.Structure):
            _fields_ = [("size", wintypes.UINT), ("time", wintypes.DWORD)]

        last = LastInput(ctypes.sizeof(LastInput))
        self._user.GetLastInputInfo(ctypes.byref(last))
        passed = (self._kernel.GetTickCount() - last.time) & 0xFFFFFFFF
        return timedelta(milliseconds=passed)

    def _state(self) -> int:
        state = ctypes.c_int()
        failed = self._shell.SHQueryUserNotificationState(ctypes.byref(state))
        return 0 if failed else state.value

    def _frame(self, window: wintypes.HWND) -> Rect | None:
        """Where the user sees the window, without its invisible border (v1)."""
        if self._is_desktop(window) or self._user.IsZoomed(window) or self._user.IsIconic(window):
            return None
        box = wintypes.RECT()
        if self._dwm.DwmGetWindowAttribute(window, 9, ctypes.byref(box), ctypes.sizeof(box)):
            return None
        width, height = box.right - box.left, box.bottom - box.top
        return Rect(x=box.left, y=box.top, width=width, height=height)

    def _is_desktop(self, window: wintypes.HWND) -> bool:
        name = ctypes.create_unicode_buffer(64)
        self._user.GetClassNameW(window, name, 64)
        return name.value in DESKTOP

    def _covers_monitor(self, window: wintypes.HWND) -> bool:
        """A borderless game or a video. The desktop itself does not count."""
        if self._is_desktop(window):
            return False

        class MonitorInfo(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("monitor", wintypes.RECT),
                ("work", wintypes.RECT),
                ("flags", wintypes.DWORD),
            ]

        info, box = MonitorInfo(ctypes.sizeof(MonitorInfo)), wintypes.RECT()
        monitor = wintypes.HANDLE(self._user.MonitorFromWindow(window, 2))
        if not self._user.GetWindowRect(window, ctypes.byref(box)):
            return False
        if not self._user.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return False
        whole = info.monitor
        return bool(
            box.left <= whole.left
            and box.top <= whole.top
            and box.right >= whole.right
            and box.bottom >= whole.bottom
        )


# ── Text ──

WORDS = (
    ("屏幕", "螢幕"), ("視頻", "影片"), ("信息", "訊息"),
    ("怎么", "怎麼"), ("什么", "什麼"), ("那么", "那麼"), ("这么", "這麼"), ("這么", "這麼"),
    ("多么", "多麼"), ("要么", "要麼"), ("里面", "裡面"), ("這里", "這裡"), ("那里", "那裡"),
    ("哪里", "哪裡"), ("心里", "心裡"), ("只眼", "隻眼"),
)  # fmt: skip


AFTER = re.compile(r"(?<![皇太王天母影歌封])后")  # 皇后 and 影后 are correct


def traditional(text: str) -> str:
    """Small models slip into simplified characters. Windows knows the mapping (v1)."""
    if os.name == "nt" and text:
        out = ctypes.create_unicode_buffer(len(text) * 2 + 2)
        size = ctypes.WinDLL("kernel32").LCMapStringEx(
            "zh-TW", 0x04000000, text, len(text), out, len(out), None, None, 0
        )
        text = ctypes.wstring_at(out, size) if size else text
    for simplified, wanted in WORDS:
        text = text.replace(simplified, wanted)
    return AFTER.sub("後", text)


# ── Child programs ──


def end_with_us(process_id: int) -> object:
    """However this program ends, Windows also ends the child. Keep the returned handle (v1)."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]  # fmt: skip
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    info = (ctypes.c_byte * 144)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    ctypes.c_uint32.from_buffer(info, 16).value = 0x2000  # KILL_ON_JOB_CLOSE
    process = kernel.OpenProcess(0x0101, False, process_id)  # terminate and set quota
    try:
        ok = kernel.SetInformationJobObject(job, 9, info, len(info))
        if not ok or not kernel.AssignProcessToJobObject(job, process):
            raise OSError(ctypes.get_last_error(), "could not tie the child to this program")
    finally:
        kernel.CloseHandle(process)
    return job


def end_all(job: object) -> None:
    """Whatever still runs in there ends when its handle closes."""
    if job is not None:
        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(job))  # type: ignore[arg-type]
