"""Windows processes and unfinished downloads. Only a short name leaves the command line."""

import asyncio
import contextlib
import ctypes
import ntpath
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from ..core.observing import DesktopView
from ..skills.watching import Program, WatchOutput

SHELLS = {"cmd", "powershell", "pwsh", "bash", "zsh", "sh", "fish", "nu"}
TERMINALS = SHELLS | {
    "conhost", "openconsole", "windowsterminal", "wt", "ssh-agent", "tmux", "less",
    "mintty", "alacritty", "wezterm-gui",
}  # fmt: skip
PARTIAL = {".crdownload", ".part", ".opdownload"}
SCRIPT = re.compile(r"\.(?:pyw?|[cm]?[jt]s|ps1|sh|bat|cmd|rb|pl|jar)$", re.I)
ARGUMENT = re.compile(r"[A-Za-z][\w-]{0,19}|[\w-]+(?:\.[\w-]+)+")
ACCESS = 0x00100000 | 0x1000  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
CONTINUOUS, SYSTEM_REQUIRED = 0x80000000, 1
EPOCH = 116444736000000000  # 100 ns intervals from 1601 to 1970


def short_name(exe: str, arguments: Iterable[str]) -> str:
    """An option can take a password that looks just like a subcommand."""
    parts = [exe]
    value = False
    for index, arg in enumerate(arguments):
        if arg.startswith(("-", "/")):
            module = arg == "-m" and exe.startswith("py")
            value = "=" not in arg and not module
            continue
        name = ntpath.basename(arg)
        hidden, value = value and not SCRIPT.search(name), False
        if hidden or "://" in arg or "@" in arg or "=" in arg or arg == "run":
            continue
        if index == 0 and exe == "node" and name.lower() == "npm-cli.js":
            parts = ["npm"]
            continue
        if ARGUMENT.fullmatch(name) and (name == arg or "." in name):
            parts.append(name)
            if len(parts) == 3:
                break
    return " ".join(parts)[:50]


def downloads() -> Path:
    """The Downloads folder can be moved away from the user profile."""
    folder = UUID("374de290-123f-4565-9164-39c4925e467b").bytes_le
    path = wintypes.LPWSTR()
    shell = ctypes.WinDLL("shell32")
    try:
        if shell.SHGetKnownFolderPath(folder, 0, None, ctypes.byref(path)) or path.value is None:
            raise OSError("could not find Downloads")
        return Path(path.value)
    finally:
        ctypes.WinDLL("ole32").CoTaskMemFree(path)


def _partials(folder: Path) -> Iterator[Program]:
    try:
        for file in folder.iterdir():
            if file.suffix.lower() not in PARTIAL:
                continue
            try:
                info = file.stat()
                if stat.S_ISREG(info.st_mode):
                    yield Program(
                        name=file.stem[:50], key=str(file), started=info.st_birthtime_ns,
                        file=info.st_ino,
                    )  # fmt: skip
            except FileNotFoundError:
                pass  # renamed as the download finished
    except FileNotFoundError:
        pass


def _downloaded(program: Program) -> WatchOutput:
    """The browser gives the complete file its real name in the same folder."""
    with contextlib.suppress(OSError):
        for file in Path(str(program.key)).parent.iterdir():
            info = file.stat()
            if info.st_ino == program.file:
                end = info.st_mtime_ns if info.st_mtime_ns > program.started else None
                return program.model_copy(update={"name": file.name[:50]}).ended(end, 0)
    return program.ended()


class _Entry(ctypes.Structure):
    """PROCESSENTRY32W"""

    _fields_ = [
        ("size", wintypes.DWORD),
        ("usage", wintypes.DWORD),
        ("pid", wintypes.DWORD),
        ("heap", ctypes.c_size_t),
        ("module", wintypes.DWORD),
        ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD),
        ("priority", wintypes.LONG),
        ("flags", wintypes.DWORD),
        ("exe", wintypes.WCHAR * 260),
    ]


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.USHORT),
        ("capacity", wintypes.USHORT),
        ("buffer", ctypes.c_void_p),
    ]


@dataclass(frozen=True)
class Process:
    parent: int
    name: str


def _ancestors(pid: int, processes: dict[int, Process]) -> Iterator[int]:
    seen: set[int] = set()
    while pid in processes and pid and pid not in seen:
        seen.add(pid)
        yield pid
        pid = processes[pid].parent


def eligible(
    processes: dict[int, Process], agent: int, front: int | None
) -> Iterator[tuple[int, int | None, bool]]:
    """Each candidate PID, its outermost shell and whether it runs in the window in front. The
    program of that window itself may have no shell."""
    parents = list(_ancestors(agent, processes))
    ours = set()
    for pid in parents:
        if processes[pid].name in SHELLS or processes[pid].name == "explorer":
            break
        ours.add(pid)
    for pid, process in processes.items():
        if pid in parents or process.name in TERMINALS or process.name in {"explorer", "partnerai"}:
            continue
        parent = processes.get(process.parent)
        shell = parent and parent.name in SHELLS
        if not shell and pid != front:
            continue
        family = list(_ancestors(pid, processes))
        if not ours.isdisjoint(family):
            continue
        tree = next(p for p in reversed(family) if processes[p].name in SHELLS) if shell else None
        yield pid, tree, front in family


class WindowsPrograms:
    def __init__(
        self, view: DesktopView, folder: Callable[[], Path], now: Callable[[], int]
    ) -> None:
        self._view = view
        self._folder = folder
        self._now = now
        self._waiting = 0
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        self._kernel.OpenProcess.restype = wintypes.HANDLE
        self._user = ctypes.WinDLL("user32")
        self._user.GetForegroundWindow.restype = wintypes.HWND
        self._shell = ctypes.WinDLL("shell32")
        self._shell.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
        self._nt = ctypes.WinDLL("ntdll")

    async def candidates(self, *, front: bool) -> tuple[list[Program], Program | None]:
        return await asyncio.to_thread(self._list, front)

    def _list(self, front: bool) -> tuple[list[Program], Program | None]:
        owner = self._foreground() if front else None
        now = self._now()
        processes = self._snapshot()
        found, window = [], None
        for pid, tree, inside in eligible(processes, os.getpid(), owner):
            try:
                with self._open(pid) as handle:
                    if not handle or self._done(handle):
                        continue
                    started, _ = self._times(handle)
                    if started > now:  # the PID has changed hands since the snapshot
                        continue
                    name = processes[pid].name
                    if tree is not None and now - started >= 5_000_000_000:
                        name = self._name(handle, name)
                        found.append(
                            Program(name=name, key=pid, started=started, tree=tree, inside=inside)
                        )
                    if pid == owner:
                        window = Program(name=name[:50], key=pid, started=started)
            except OSError:
                continue  # a process we cannot query
        found.extend(_partials(self._folder()))
        return found, window

    def _foreground(self) -> int | None:
        window = self._user.GetForegroundWindow()
        seen = self._view.look()
        if not seen.app or seen.locked or window != self._user.GetForegroundWindow():
            return None
        pid = wintypes.DWORD()
        self._user.GetWindowThreadProcessId(wintypes.HWND(window), ctypes.byref(pid))
        return pid.value

    def _snapshot(self) -> dict[int, Process]:
        raw = self._kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
        if raw == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        snapshot = wintypes.HANDLE(raw)
        try:
            entry = _Entry(ctypes.sizeof(_Entry))
            found = {}
            more = self._kernel.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                name = entry.exe.lower().removesuffix(".exe")
                found[entry.pid] = Process(entry.parent, name)
                more = self._kernel.Process32NextW(snapshot, ctypes.byref(entry))
            return found
        finally:
            self._kernel.CloseHandle(snapshot)

    def _name(self, handle: wintypes.HANDLE, exe: str) -> str:
        size = wintypes.ULONG()
        query = self._nt.NtQueryInformationProcess
        query(handle, 60, None, 0, ctypes.byref(size))  # ProcessCommandLineInformation
        if not size.value:
            return exe[:50]
        block = ctypes.create_string_buffer(size.value)
        if query(handle, 60, block, size, None):
            return exe[:50]
        line = _UnicodeString.from_buffer(block)
        count = ctypes.c_int()
        args = self._shell.CommandLineToArgvW(ctypes.c_void_p(line.buffer), ctypes.byref(count))
        if not args:
            return exe[:50]
        try:
            return short_name(exe, (args[i] for i in range(1, count.value)))
        finally:
            self._kernel.LocalFree(args)

    @contextlib.contextmanager
    def _open(self, pid: int) -> Iterator[wintypes.HANDLE | None]:
        handle = wintypes.HANDLE(self._kernel.OpenProcess(ACCESS, False, pid))
        if not handle:
            error = ctypes.get_last_error()
            if error != 87:  # ERROR_INVALID_PARAMETER means the PID no longer exists
                raise ctypes.WinError(error)
            yield None
            return
        try:
            yield handle
        finally:
            self._kernel.CloseHandle(handle)

    def _times(self, handle: wintypes.HANDLE) -> tuple[int, int]:
        start, end, kernel, user = (ctypes.c_uint64() for _ in range(4))
        if not self._kernel.GetProcessTimes(
            handle, ctypes.byref(start), ctypes.byref(end), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return (start.value - EPOCH) * 100, (end.value - EPOCH) * 100

    def _done(self, handle: wintypes.HANDLE) -> bool:
        result: int = self._kernel.WaitForSingleObject(handle, 0)
        if result not in (0, 258):  # WAIT_OBJECT_0 or WAIT_TIMEOUT
            raise ctypes.WinError(ctypes.get_last_error())
        return result == 0

    async def wait(self, program: Program) -> WatchOutput:
        if isinstance(program.key, str):
            while await asyncio.to_thread(Path(program.key).is_file):  # noqa: ASYNC110
                await asyncio.sleep(2)
            return await asyncio.to_thread(_downloaded, program)
        with self._open(program.key) as handle:
            if not handle or self._times(handle)[0] != program.started:
                return program.ended()
            with self._awake():
                while not self._done(handle):  # noqa: ASYNC110
                    await asyncio.sleep(2)
                code = wintypes.DWORD()
                known = self._kernel.GetExitCodeProcess(handle, ctypes.byref(code))
                _, end = self._times(handle)
                return program.ended(end, code.value if known else None)

    @contextlib.contextmanager
    def _awake(self) -> Iterator[None]:
        """Both calls belong to the event loop thread, even with several watches."""
        if not self._waiting:
            self._kernel.SetThreadExecutionState(CONTINUOUS | SYSTEM_REQUIRED)
        self._waiting += 1
        try:
            yield
        finally:
            self._waiting -= 1
            if not self._waiting:
                self._kernel.SetThreadExecutionState(CONTINUOUS)
