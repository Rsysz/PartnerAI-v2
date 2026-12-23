"""Windows Start menu, speakers, media sessions and system counters."""

import asyncio
import contextlib
import ctypes
import json
import os
import string
from collections.abc import Callable, Iterator, Sequence
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID

from ..skills.condition import ALL, GRAPHICS, Graphics, StatusInputs, StatusOutput
from ..skills.opening import EXCLUDE, SITES, Target, address, best
from ..skills.sound import MediaInputs, MediaOutput, Player, Volume, VolumeInputs, VolumeOutput
from . import process
from .windows import private

FOLDERS = {
    "下載": "374de290-123f-4565-9164-39c4925e467b",
    "桌面": "b4bfcc3a-db2c-424c-b029-7fe99a87c641",
    "文件": "fdd39ad0-238f-46af-adb4-6c85480369c7",
    "圖片": "33e28130-4e1e-4676-835a-98395c3bc3bb",
    "音樂": "4bd8d571-6d19-48d3-be97-422220080e43",
    "影片": "18989b1d-99b5-455b-841c-ab7c74e4ddfc",
}
MENU = "ConvertTo-Json -InputObject @(Get-StartApps | Select-Object Name,AppID) -Compress"


async def _powershell(script: str) -> bytes:
    command = "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8;\n"
    result = await process.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command + script],
        limit=10,
    )
    if result.code:
        raise OSError("PowerShell failed")
    return result.out


def _folder(name: str) -> str:
    folder = UUID(FOLDERS[name]).bytes_le
    path = wintypes.LPWSTR()
    try:
        shell = ctypes.WinDLL("shell32")
        if shell.SHGetKnownFolderPath(folder, 0, None, ctypes.byref(path)) or not path.value:
            raise OSError("unknown folder")
        if not Path(path.value).is_dir():
            raise OSError("not a folder")
        return path.value
    finally:
        ctypes.WinDLL("ole32").CoTaskMemFree(path)


class WindowsHands:
    def __init__(self, now: Callable[[], datetime], words: Callable[[], Sequence[str]]) -> None:
        self._now = now
        self._words = words
        self._menu: dict[str, str] = {}
        self._read: datetime | None = None

    async def apps(self, want: str) -> Sequence[str]:
        if (
            self._read is None
            or self._now() - self._read >= timedelta(hours=1)
            or (want.casefold() not in SITES and not best(want, list(self._menu)))
        ):
            try:
                rows = json.loads(await _powershell(MENU))
            except ValueError:
                raise OSError("could not read Start menu") from None
            self._menu = {
                row["Name"]: row["AppID"]
                for row in rows
                if row["AppID"] and row["Name"] and not EXCLUDE.search(row["Name"])
            }
            self._read = self._now()
        return list(self._menu)

    async def open(self, target: Target) -> None:
        await asyncio.to_thread(self._open, target)

    def _open(self, target: Target) -> None:
        name = target.value
        if target.kind == "app" and name in self._menu:
            os.startfile("shell:AppsFolder\\" + self._menu[name])
        elif target.kind == "folder" and name in FOLDERS:
            os.startfile(_folder(name))
        elif target.kind == "web" and address(name) == name:
            os.startfile(name)
        else:
            raise OSError("unknown target")

    async def volume(self, inputs: VolumeInputs) -> VolumeOutput:
        return await asyncio.to_thread(_volume, inputs)

    async def media(self, inputs: MediaInputs) -> MediaOutput:
        script = SESSIONS + CONTROLS[inputs.action] + READ_BACK
        try:
            data = json.loads(await _powershell(script))
        except ValueError:
            raise OSError("could not read the player") from None
        if data is None:
            return MediaOutput(player=None)
        player = Player.model_validate(data["player"])
        title, artist = player.title, player.artist
        if private("", f"{title} {artist}", self._words()):
            title = artist = ""
        shown = Player(
            state=player.state,
            title=" ".join(title.split())[:80],
            artist=" ".join(artist.split())[:80],
        )
        return MediaOutput(player=shown, changed=data["changed"])

    async def status(self, inputs: StatusInputs) -> StatusOutput:
        parts = inputs.parts or ALL
        cpu = used = total = battery = gpu = None
        drives = {}
        if "cpu" in parts:
            idle, ticks = _times()
            await asyncio.sleep(0.2)
            later, end = _times()
            cpu = round(100 * (1 - (later - idle) / (end - ticks)))
        if "memory" in parts:
            used, total = _memory()
        if not GRAPHICS.isdisjoint(parts):
            gpu = await _graphics()
        if "drives" in parts:
            drives = await asyncio.to_thread(_drives)
        if "battery" in parts:
            battery = _battery()
        return StatusOutput(
            cpu=cpu, used=used, total=total, gpu=gpu, drives=drives, battery=battery
        )


# ── IAudioEndpointVolume ──


def _method(this: ctypes.c_void_p, index: int, *types: type) -> Callable[..., int]:
    table = ctypes.cast(this, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    result = ctypes.c_ulong if index == 2 else ctypes.HRESULT  # IUnknown.Release returns a count
    call = ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *types)(table[index])
    return lambda *args: call(this, *args)


@contextlib.contextmanager
def _speaker() -> Iterator[ctypes.c_void_p]:
    """Acquire, use and release all three interfaces on the same thread."""
    ole = ctypes.OleDLL("ole32")
    finder, device, volume = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    pointer = ctypes.POINTER(ctypes.c_void_p)
    ole.CoInitializeEx(None, 0)
    try:
        ole.CoCreateInstance(
            UUID("bcde0395-e52f-467c-8e3d-c4579291692e").bytes_le, None, 1,
            UUID("a95664d2-9614-4f35-a746-de8db63617e6").bytes_le, ctypes.byref(finder),
        )  # fmt: skip
        _method(finder, 4, ctypes.c_int, ctypes.c_int, pointer)(0, 1, ctypes.byref(device))
        activate = _method(device, 3, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, pointer)
        activate(
            UUID("5cdf2c82-841e-4546-9722-0cf74078229a").bytes_le, 1, None, ctypes.byref(volume)
        )
        yield volume
    finally:
        for interface in (volume, device, finder):
            if interface:
                _method(interface, 2)()
        ctypes.WinDLL("ole32").CoUninitialize()


def _read(speaker: ctypes.c_void_p) -> Volume:
    level, muted = ctypes.c_float(), wintypes.BOOL()
    _method(speaker, 9, ctypes.POINTER(ctypes.c_float))(ctypes.byref(level))
    _method(speaker, 15, ctypes.POINTER(wintypes.BOOL))(ctypes.byref(muted))
    return Volume(level=round(level.value * 100), muted=bool(muted.value))


def _volume(inputs: VolumeInputs) -> VolumeOutput:
    with _speaker() as speaker:
        before = _read(speaker)
        wanted = inputs.change(before)
        if inputs.amount is not None:
            _method(speaker, 7, ctypes.c_float, ctypes.c_void_p)(wanted.level / 100, None)
        _method(speaker, 14, wintypes.BOOL, ctypes.c_void_p)(int(wanted.muted), None)
        return VolumeOutput(before=before, after=_read(speaker))


# ── Keep the same Windows session from the first look through the last ──

SESSIONS = (
    r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await-Result($operation, $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    if (!$task.Wait(3000)) { throw 'No answer' }
    $task.Result
}
"""
    + (
        "[void][Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,"
        "Windows.Media.Control,ContentType=WindowsRuntime]"
    )
    + """
$manager = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]
$all = Await-Result ($manager::RequestAsync()) $manager
$session = $all.GetCurrentSession()
if (!$session -or $session.GetPlaybackInfo().PlaybackStatus -ne 'Playing') {
    foreach ($item in $all.GetSessions()) {
        if (!$session) { $session = $item }
        if ($item.GetPlaybackInfo().PlaybackStatus -eq 'Playing') {
            $session = $item
            break
        }
    }
}
if (!$session) { 'null'; return }
function Read-Player {
    $info = Await-Result ($session.TryGetMediaPropertiesAsync()) (
        [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties]
    )
    @{
        state = [string]$session.GetPlaybackInfo().PlaybackStatus
        title = [string]$info.Title
        artist = [string]$info.Artist
    }
}
$before = $after = Read-Player
$sent = $null
$skip = $false
"""
)
CONTROLS = {
    "what": "",
    "pause": """
if ($before.state -eq 'Playing') { $sent = Await-Result ($session.TryPauseAsync()) ([bool]) }
""",
    "play": """
if ($before.state -ne 'Playing') { $sent = Await-Result ($session.TryPlayAsync()) ([bool]) }
""",
    "next": "$skip = $true; $sent = Await-Result ($session.TrySkipNextAsync()) ([bool])",
    "previous": "$skip = $true; $sent = Await-Result ($session.TrySkipPreviousAsync()) ([bool])",
}
READ_BACK = """
$changed = $false
if ($null -ne $sent) {
    for ($i = 0; $i -lt 6; $i++) {
        Start-Sleep -Milliseconds 120
        $after = Read-Player
        if ($skip) {
            $changed = ($after.title -or $after.artist) -and
                ($before.title -cne $after.title -or $before.artist -cne $after.artist)
        } else {
            $changed = $before.state -ne $after.state
        }
        if ($changed -or !$sent) { break }
    }
}
@{ player = $after; changed = $changed } | ConvertTo-Json -Compress
"""


# ── System counters ──


def _times() -> tuple[int, int]:
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if not ctypes.WinDLL("kernel32").GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise OSError("GetSystemTimes")
    return idle.value, kernel.value + user.value


def _memory() -> tuple[int, int]:
    class Memory(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("load", wintypes.DWORD),
            ("total", ctypes.c_uint64), ("free", ctypes.c_uint64),
            ("other", ctypes.c_uint64 * 5),
        ]  # fmt: skip

    memory = Memory(ctypes.sizeof(Memory))
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("GlobalMemoryStatusEx")
    return memory.total - memory.free, memory.total


async def _graphics() -> Graphics | None:
    fields = "utilization.gpu,memory.used,memory.total,temperature.gpu"
    with contextlib.suppress(OSError, ValueError):
        result = await process.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], limit=4
        )
        if not result.code:
            line = result.out.partition(b"\n")[0]
            load, used, total, hot = (int(n) for n in line.split(b","))
            return Graphics(load=load, used=used, total=total, temperature=hot)
    return None


def _drives() -> dict[str, int]:
    kernel = ctypes.WinDLL("kernel32")
    drives = {}
    present = kernel.GetLogicalDrives()
    for index, letter in enumerate(string.ascii_uppercase):
        path = letter + ":\\"
        if present & (1 << index) and kernel.GetDriveTypeW(path) == 3:  # DRIVE_FIXED
            free = ctypes.c_uint64()
            if kernel.GetDiskFreeSpaceExW(path, ctypes.byref(free), None, None):
                drives[letter] = free.value
    return drives


def _battery() -> int | None:
    class Power(ctypes.Structure):
        _fields_ = [
            ("ac", wintypes.BYTE), ("flag", wintypes.BYTE),
            ("percent", ctypes.c_ubyte), ("saver", wintypes.BYTE),
            ("left", wintypes.DWORD), ("full", wintypes.DWORD),
        ]  # fmt: skip

    power = Power()
    if ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(power)) and power.percent <= 100:
        return int(power.percent)
    return None
