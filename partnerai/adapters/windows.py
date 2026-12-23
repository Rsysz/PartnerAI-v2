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
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_TERMINATE, PROCESS_SET_QUOTA = 0x0001, 0x0100
LCMAP_TRADITIONAL_CHINESE = 0x04000000
JOB_EXTENDED_LIMITS, JOB_EXTENDED_LIMITS_BYTES, JOB_LIMIT_FLAGS_AT = 9, 144, 16
KILL_ON_JOB_CLOSE = 0x2000
SCREEN_IS_LOCKED = 1
BUSY_OR_FULL_SCREEN = (2, 3, 4)


def words_in(file: Path) -> list[str]:
    try:
        text = file.read_text(encoding="utf-8-sig")
    except (OSError, ValueError):
        return []
    return [line.strip().lower() for line in text.splitlines() if line.strip()]


def private(app: str, title: str, words: Sequence[str]) -> bool:
    text = f"{app} {title}".lower()
    return bool(PRIVATE.search(text)) or any(word in text for word in words)


class Windows:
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
        locked = state == SCREEN_IS_LOCKED
        full = not locked and (state in BUSY_OR_FULL_SCREEN or self._covers_monitor(window))
        box = None if hidden or full or locked else self._frame(window)
        return Seen(app, title, self._idle(), full, locked, box)

    def is_private(self, source: Source) -> bool:
        words = self._words()
        if source.kind == "activity":
            return False
        if source.kind == "window":
            handle = source.source_id.split(":")[1:2]
            if not handle or not handle[0].isdigit():
                return True
            return private(*self._names(wintypes.HWND(int(handle[0]))), words)
        return any(private(*self._names(window), words) for window in self._visible())

    def _names(self, window: wintypes.HWND) -> tuple[str, str]:
        title = ctypes.create_unicode_buffer(300)
        self._user.GetWindowTextW(window, title, 300)
        owner = wintypes.DWORD()
        self._user.GetWindowThreadProcessId(window, ctypes.byref(owner))
        return self._program(owner.value).lower(), title.value.strip()[:120]

    def _program(self, process_id: int) -> str:
        process = self._kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, process_id)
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
                hidden = wintypes.DWORD()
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


WORDS = (
    ("屏幕", "螢幕"), ("視頻", "影片"), ("信息", "訊息"),
    ("怎么", "怎麼"), ("什么", "什麼"), ("那么", "那麼"), ("这么", "這麼"), ("這么", "這麼"),
    ("多么", "多麼"), ("要么", "要麼"), ("里面", "裡面"), ("這里", "這裡"), ("那里", "那裡"),
    ("哪里", "哪裡"), ("心里", "心裡"), ("只眼", "隻眼"),
)  # fmt: skip


MEANS_AFTER = re.compile(r"(?<![皇太王天母影歌封])后")


def traditional(text: str) -> str:
    if os.name == "nt" and text:
        out = ctypes.create_unicode_buffer(len(text) * 2 + 2)
        size = ctypes.WinDLL("kernel32").LCMapStringEx(
            "zh-TW", LCMAP_TRADITIONAL_CHINESE, text, len(text), out, len(out), None, None, 0
        )
        text = ctypes.wstring_at(out, size) if size else text
    for simplified, wanted in WORDS:
        text = text.replace(simplified, wanted)
    return MEANS_AFTER.sub("後", text)


def end_with_us(process_id: int) -> object:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]  # fmt: skip
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    info = (ctypes.c_byte * JOB_EXTENDED_LIMITS_BYTES)()
    ctypes.c_uint32.from_buffer(info, JOB_LIMIT_FLAGS_AT).value = KILL_ON_JOB_CLOSE
    process = kernel.OpenProcess(PROCESS_TERMINATE | PROCESS_SET_QUOTA, False, process_id)
    try:
        ok = kernel.SetInformationJobObject(job, JOB_EXTENDED_LIMITS, info, len(info))
        if not ok or not kernel.AssignProcessToJobObject(job, process):
            raise OSError(ctypes.get_last_error(), "could not tie the child to this program")
    finally:
        kernel.CloseHandle(process)
    return job


def end_all(job: object) -> None:
    if job is not None:
        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(job))  # type: ignore[arg-type]
