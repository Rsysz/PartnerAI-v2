"""What he wants to know about the PC right now."""

import re
from datetime import datetime, timedelta, tzinfo
from typing import Literal, Protocol

from pydantic import Field

from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.tasks import Context, Refused, Unknown

Part = Literal["cpu", "memory", "gpu", "temperature", "load", "vram", "drives", "battery"]
PARTS: dict[Part, str] = {
    "cpu": "處理器",
    "memory": "記憶體",
    "gpu": "顯示卡",
    "temperature": "顯示卡溫度",
    "load": "顯示卡使用率",
    "vram": "顯示記憶體",
    "drives": "硬碟空間",
    "battery": "電池",
}
ALL: tuple[Part, ...] = ("cpu", "memory", "gpu", "drives", "battery")
GRAPHICS = {"gpu", "load", "temperature", "vram"}
CPU = r"處理器|cpu"
MEMORY = r"記憶體|(?<![a-z])ram(?![a-z])"
GPU = r"顯示卡|顯卡|gpu"
VRAM = rf"(?:(?:{GPU}|顯示?)的?\s*)記憶體|顯存|vram"
DRIVES = r"硬碟|磁碟|[a-z]\s*槽|儲存空間|ssd"
BATTERY = r"電池|電量"
CUE = re.compile(
    rf"^(?!.*(?:氣溫|體溫|發燒|看著|盯著|顧著))(?=.*(?:{CPU}|{MEMORY}|{GPU}|{VRAM}|"
    rf"{DRIVES}|{BATTERY}|電腦.{{0,6}}(?:狀況|狀態|負載|如何|怎樣|怎麼樣|空間|用量)))",
    re.I,
)


class StatusInputs(Fields):
    parts: tuple[Part, ...] = Field(default=(), max_length=len(PARTS))


class Graphics(Fields):
    load: int
    temperature: int
    used: int
    total: int
    """MiB of video memory."""


class StatusOutput(Fields):
    cpu: int | None = None
    used: int | None = None
    total: int | None = None
    """Bytes of main memory."""
    gpu: Graphics | None = None
    drives: dict[str, int] = Field(default_factory=dict)
    """Free bytes by drive letter."""
    battery: int | None = None


def asked(text: str, now: datetime) -> StatusInputs:
    if not CUE.search(text):
        raise Refused("status_unavailable")
    parts: list[Part] = []
    if re.search(CPU, text, re.I):
        parts.append("cpu")
    if re.search(MEMORY, re.sub(VRAM, "", text, flags=re.I), re.I):
        parts.append("memory")
    if re.search(f"{GPU}|{VRAM}", text, re.I):
        start = len(parts)
        if re.search("溫度|幾度|多熱|多燙", text):
            parts.append("temperature")
        if re.search("負載|使用率|利用率|佔用率", text):
            parts.append("load")
        if re.search(VRAM, text, re.I):
            parts.append("vram")
        if start == len(parts):
            parts.append("gpu")
    if re.search(f"{DRIVES}|空間", text, re.I):
        parts.append("drives")
    if re.search(BATTERY, text):
        parts.append("battery")
    return StatusInputs(parts=tuple(parts))


def describe(inputs: StatusInputs) -> str:
    return "查看電腦的" + ("、".join(PARTS[p] for p in inputs.parts) or "狀況")


def report(inputs: StatusInputs, output: StatusOutput, zone: tzinfo) -> str:
    rows = []
    parts = inputs.parts or ALL
    if "cpu" in parts and output.cpu is not None:
        rows.append(f"處理器 {output.cpu}%")
    if "memory" in parts and output.used is not None and output.total is not None:
        rows.append(f"記憶體用了 {output.used / 2**30:.1f}／{output.total / 2**30:.1f} GB")
    if gpu := output.gpu:
        if "gpu" in parts or "load" in parts:
            rows.append(f"顯示卡使用率 {gpu.load}%")
        if "gpu" in parts or "temperature" in parts:
            rows.append(f"顯示卡 {gpu.temperature} 度")
        if "gpu" in parts or "vram" in parts:
            rows.append(f"顯示記憶體用了 {gpu.used / 1024:.1f}／{gpu.total / 1024:.1f} GB")
    elif not GRAPHICS.isdisjoint(parts):
        rows.append("讀不到顯示卡資訊")
    if "drives" in parts:
        for drive, free in output.drives.items():
            rows.append(f"{drive} 槽剩 {free / 2**30:.1f} GB")
    if "battery" in parts and output.battery is not None:
        rows.append(f"電量 {output.battery}%")
    elif "battery" in inputs.parts:
        rows.append("讀不到電量")
    return "、".join(rows) or "讀不到電腦的狀況"


STATUS = Skill(
    skill_id="pc.status",
    executor="pc",
    inputs=StatusInputs,
    output=StatusOutput,
    describe=describe,
    approval="remote",
    time_limit=timedelta(seconds=15),
    collect_within=timedelta(minutes=30),
    spoken=Spoken(
        cue=CUE,
        what="查這台電腦現在的處理器、記憶體、顯示卡、硬碟空間或電量",
        asks=("電腦狀況怎麼樣", "顯示卡現在幾度", "硬碟還剩多少空間"),
        mentions=("這張顯示卡買得好貴", "今天氣溫幾度", "我想換顆硬碟"),
        inputs=asked,
        report=report,
        quick="found",
    ),
)


class Computer(Protocol):
    async def status(self, inputs: StatusInputs) -> StatusOutput: ...


class StatusWorker:
    def __init__(self, pc: Computer) -> None:
        self._pc = pc

    async def run(self, inputs: StatusInputs, context: Context) -> StatusOutput:
        try:
            return await self._pc.status(inputs)
        except OSError:
            raise Refused("status_unavailable") from None

    async def recover(self, inputs: StatusInputs, saved: Data | None) -> Unknown:
        return Unknown("interrupted")
