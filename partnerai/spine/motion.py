"""C2 · Gestures as curves. Only numbers: no file, model or player is touched here.

Timing, angles and limits come from v1, where they were tuned by eye.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

Clip = dict[str, Any]
Shape = Literal["raise", "hold", "pulse", "swing"]

FRAMES = 24
FURTHEST = {
    "sleeve_r0": 6, "sleeve_l0": 6, "sleeve_r1": 130, "sleeve_l1": 130,
    "head": 14, "chest": 12, "hip": 10, "bun": 16,
}  # fmt: skip
"""Degrees. Beyond them a seam opens."""
FASTEST, HARDEST, WIDEST = 560, 9000, 140
"""Degrees per second, its change per second, and degrees between two joined bones."""
JOINED = (
    ("sleeve_r0", "sleeve_r1"),
    ("sleeve_l0", "sleeve_l1"),
    ("chest", "head"),
    ("head", "bun"),
)
LATE = {
    "hip": 0.0, "chest": 0.05, "head": 0.09, "bun": 0.15,
    "sleeve_r0": 0.02, "sleeve_l0": 0.02, "sleeve_r1": 0.06, "sleeve_l1": 0.06,
}  # fmt: skip
"""Bones further out follow later. A share of the whole gesture."""
EDGE = {"raise": 0.22, "hold": 0.32, "swing": 0.15}


@dataclass(frozen=True)
class Part:
    bone: str
    degrees: float
    shape: Shape
    hertz: float = 0


GESTURES: dict[str, tuple[float, tuple[Part, ...]]] = {
    "wave": (2.4, (
        Part("sleeve_r0", -4, "raise"),
        Part("sleeve_r1", -112, "raise"),
        Part("sleeve_r1", 14, "swing", 3.2),
        Part("head", 4, "raise"),
        Part("chest", 1.5, "raise"),
    )),
    "hello": (2.6, (
        Part("sleeve_r0", -4, "raise"),
        Part("sleeve_r1", -118, "raise"),
        Part("sleeve_r1", 16, "swing", 2.6),
        Part("head", 5, "raise"),
        Part("chest", 2, "raise"),
        Part("bun", 3, "raise"),
    )),
    "bow": (2.6, (
        Part("chest", 9, "hold"),
        Part("head", 7, "hold"),
        Part("bun", 5, "hold"),
        Part("sleeve_r0", -3, "hold"),
        Part("sleeve_l0", 3, "hold"),
    )),
    "nod": (1.4, (
        Part("head", 8, "pulse"),
        Part("bun", 4, "pulse"),
        Part("chest", 1, "pulse"),
    )),
    "look": (2.0, (
        Part("head", 10, "hold"),
        Part("chest", 3, "hold"),
        Part("bun", 4, "hold"),
    )),
    "shrug": (1.6, (
        Part("sleeve_r0", -5, "pulse"),
        Part("sleeve_l0", 5, "pulse"),
        Part("head", 3, "pulse"),
        Part("chest", 2, "pulse"),
    )),
    "swaystep": (2.8, (
        Part("hip", 4, "swing", 0.9),
        Part("chest", -2, "swing", 0.9),
        Part("head", 2, "swing", 0.9),
        Part("bun", 3, "swing", 0.9),
    )),
}  # fmt: skip
"""Seconds, and what each bone does. One bone may have several parts, such as raise and wave."""


def generate(name: str, bones: Collection[str], scale: float = 1.0) -> Clip:
    seconds, parts = GESTURES[name]
    count = int(seconds * FRAMES)
    curves: dict[str, list[float]] = {}
    for part in parts:
        if part.bone not in bones:
            continue
        late = LATE.get(part.bone, 0.05)
        curve = curves.setdefault(part.bone, [0.0] * (count + 1))
        for i in range(count + 1):
            at = max(0.0, min(1.0, (i / count - late) / (1 - late)))
            curve[i] = round(
                curve[i] + round(part.degrees * scale * _level(at, part, seconds), 3), 3
            )
    if not curves:
        raise ValueError(f"{name}：骨架沒有這個動作需要的骨頭")
    times = [round(i / FRAMES, 4) for i in range(count + 1)]
    return {
        "bones": {
            bone: {"rotate": [{"time": t, "value": v} for t, v in zip(times, curve, strict=True)]}
            for bone, curve in curves.items()
        }
    }


def fit(name: str, bones: Collection[str], tries: int = 12) -> tuple[Clip, float]:
    """The largest version that stays within the limits, and its scale."""
    scale, problems = 1.0, [""]
    for _ in range(tries):
        clip = generate(name, bones, scale)
        problems = check(clip)
        if not problems:
            return clip, scale
        scale *= 0.85
    raise ValueError(f"{name}：{'、'.join(problems)}")


def check(clip: Clip) -> list[str]:
    """What would look broken. Empty when the gesture is fine."""
    curves = {
        bone: [k["value"] for k in tracks["rotate"]] for bone, tracks in clip["bones"].items()
    }
    problems = []
    for bone, curve in curves.items():
        if (peak := max(map(abs, curve))) > FURTHEST.get(bone, math.inf):
            problems.append(f"{bone} 轉了 {peak:.0f}°，上限是 {FURTHEST[bone]}°")
        speed = [abs(b - a) * FRAMES for a, b in pairwise(curve)]
        jerk = [abs(b - a) * FRAMES for a, b in pairwise(speed)]
        if max(speed, default=0) > FASTEST:
            problems.append(f"{bone} 太快（每秒 {max(speed):.0f}°）")
        if max(jerk, default=0) > HARDEST:
            problems.append(f"{bone} 會抖（{max(jerk):.0f}°/s²）")
    for a, b in JOINED:
        if a in curves and b in curves:
            apart = max(abs(x - y) for x, y in zip(curves[a], curves[b], strict=True))
            if apart > WIDEST:
                problems.append(f"{a} 和 {b} 差了 {apart:.0f}°")
    return problems


def _level(at: float, part: Part, seconds: float) -> float:
    """From 0 to 1 and back, with a little swing before the start and after the end."""
    if part.shape == "pulse":
        value = math.sin(math.pi * at) ** 2
    else:
        edge = EDGE[part.shape]
        value = _smooth(at / edge) * (1 - _smooth((at - (1 - edge)) / edge))
        if part.shape == "swing":
            value *= math.sin(2 * math.pi * part.hertz * seconds * at)
    before = -0.04 * math.sin(math.pi * at / 0.18) if at < 0.18 else 0
    rest = at - 0.82
    after = 0.03 * math.sin(2 * math.pi * 2.2 * rest) * math.exp(-6 * rest) if rest > 0 else 0
    return value + before + after


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)
