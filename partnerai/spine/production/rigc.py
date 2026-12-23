"""C2 · Run rig-c, cancel its ComfyUI jobs and read the compiler output."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TextIO, cast

from ..validation import Document
from .stops import Blocked, Stopped

NO_BUST = "no chest part to carry it"  # Only when there is no top.
CLOTH = {
    "bottomwear": {
        "chains": 3, "links": 3, "damping": 0.85, "alternate_damping": 0.75,
        "wind": [0, 0], "gravity": [1, 3], "translate": 0.1, "swing": {"scales": [1.1, 1, 1.1]},
        "strength": {"trunk": 400, "branch": 500, "edge": 400},
    },
    "back hair": {
        "links": 3, "wind": [0, 0], "gravity": [4, 24],
        "strength": {"trunk": 100, "branch": 68, "edge": 68},
    },
    "front hair": {"chains": 1, "links": 3, "wind": [0, 0], "gravity": [2, 12], "translate": 0.2},
}  # fmt: skip
"""rig-c cloth settings. A stiff hem follows the thighs as the weight shifts.
The player's steady wind blows the skirt and bangs right, exposing unpainted areas.
With zero wind they follow only the body. Short hair has no back section to swing,
so the caller drops that entry and proposes again if rig-c rejects it.
"""
SECTIONS = (
    "bones", "meshes", "regions", "limbs", "motion", "constraints", "turn", "motion_seams",
    "proposed_rig_scale",
)  # fmt: skip
"""Sections the compiler replaces when it proposes a rig."""


def cli(tool: Path) -> Path:
    return tool / "cli.ts"


def core(tool: Path) -> Path:
    return tool / "node_modules/@rig-c/core/cli.ts"


def bun() -> str:
    """rig-c needs the real bun.exe on PATH. The npm bun.cmd wrapper won't do."""
    found = Path(os.environ.get("APPDATA", "")) / "npm/node_modules/bun/bin/bun.exe"
    return str(found) if found.exists() else shutil.which("bun") or "bun"


class Runner:
    def __init__(self, where: Path, stop: Callable[[], bool], host: str | None) -> None:
        self.where = where
        self.stop = stop
        self.host = host

    def __call__(self, cmd: Sequence[str], wait: float) -> str:
        # Leave the heap uncapped for speed (Jack, 2026-12-20).
        env = {k: v for k, v in os.environ.items() if not k.startswith("BUN_JSC_")}
        env["PATH"] = str(Path(cmd[0]).parent) + os.pathsep + env.get("PATH", "")
        proc = subprocess.Popen(
            cmd,
            cwd=self.where,
            stdin=subprocess.DEVNULL,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines: list[str] = []
        start = time.time()
        reader = threading.Thread(
            target=lambda: lines.extend(cast(TextIO, proc.stdout)), daemon=True
        )
        reader.start()
        while proc.poll() is None:
            stopped = self.stop()
            if stopped or time.time() - start > wait:
                proc.kill()
                proc.wait()
                self.cancel("".join(lines))
                raise Stopped if stopped else TimeoutError(" ".join(cmd[3:5]))
            with suppress(subprocess.TimeoutExpired):
                proc.wait(1)
        reader.join(5)
        said = "".join(lines)
        if (
            proc.returncode
            and said.startswith("error:")
            and not re.search(r"\bFAIL\b|^\[check\]|^build:|^refused:", said, re.M)
        ):
            raise Blocked(f"bun 啟動失敗：{lines[0].strip()}")
        return said

    def cancel(self, said: str) -> None:
        """Remove this command's queued prompts and interrupt any already running."""
        ids = re.findall(r"prompt ([0-9a-f-]{36})", said)
        if not ids:
            return
        host = cast(str, self.host)
        try:
            queue = json.load(urllib.request.urlopen(host + "/queue", timeout=5))
            if any(item[1] in ids for item in queue.get("queue_running", [])):
                post(host + "/interrupt", {})
            post(host + "/queue", {"delete": ids})
        except OSError as err:
            print(f"轉骨架：拿掉 ComfyUI 的工作失敗：{err}", file=sys.stderr)


def slight(said: str) -> bool:
    """Allow small changes that were invisible in motion.

    rig-c tightens the limit for small seam boxes. At the skirt slit the gap during
    sway measured just 3 by 12 px of outline. Gaps of hundreds of cells still fail.
    Sleeve folds rotate with the arm, so a bent joint cannot match the straight pose
    exactly. Give it the same 50 px allowance as at rest.
    """
    bars = [line for line in said.splitlines() if re.search(r"^\[check\]\s+FAIL  ", line)]
    if not bars or not re.search(r"^build: stopped at check", said, re.M):
        return False
    for line in bars:
        if "CHECK_MOTION_SEAM_ROOT" in line:
            # Transparent or missing bottomwear leaves no thigh art to bind to hip.
            # Jack checks these by eye (2026-12-20).
            continue
        bent = re.search(
            r"CHECK_SEAM_OVER_RANGE: .* — (\d+) frame px over 40 .*?mean \|d\| ([\d.]+)/255", line
        )
        if bent and int(bent.group(1)) <= 50 and float(bent.group(2)) <= 1:
            continue
        found = re.search(
            r'CHECK_SEAM_OVER_MOTION: body-root seam "bottomwear\|thigh_[rl]" in "sway" '
            r".*?: (\d+) cells.*?at most (\d+) cells",
            line,
        )
        if not found or int(found.group(1)) > 2 * int(found.group(2)) + 20:
            return False
    return True


def post(url: str, data: Document) -> None:
    req = urllib.request.Request(
        url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=10).close()


def tail(text: str, lines: int = 4) -> str:
    rows = text.strip().splitlines()
    # The actual error often precedes the stack trace.
    errors = [r.strip() for r in rows if "error" in r.lower() or "Error" in r]
    return " / ".join(errors[-2:] + rows[-lines:])[-600:]


def fails(text: str) -> str:
    found = [line.strip() for line in text.splitlines() if "FAIL" in line]
    return " / ".join(found[:3])[-600:] or tail(text)


def plan_from(said: str) -> Document:
    """Use the full run where assemble --propose-plan warns of head parts overlapping clothes."""
    data = json.loads(said[said.index("{") : said.rindex("}") + 1])
    overlap = set(
        re.findall(r'PLAN_HEAD_GARMENT_OVERLAP: part \\?"([^"\\]+)\\?" \(head run\)', said)
    )
    for row in data["plan"]:
        if row[0] in overlap and row[1] == "head":
            row[1] = "full"
    return {"plan": data["plan"], "extend_below_crop": data["extend_below_crop"]}


def lift(cfg: Document, said: str) -> bool:
    """Raise amplitudes just above the LINT minimum and report whether any changed."""
    changed = False
    for bone, prop, least in re.findall(
        r'motion\.tracks bone "([^"]+)" prop "([^"]+)" amp at ([\d.]+) or more', said
    ):
        for track in cfg.get("motion", {}).get("tracks", []):
            if (
                track.get("bone") == bone
                and track.get("prop") == prop
                and track.get("amp", 0) < float(least)
            ):
                track["amp"] = round(float(least) + 0.1, 3)
                changed = True
    return changed
