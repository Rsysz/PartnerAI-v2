"""C2 · Turn key poses into Spine gestures for any outfit and character size.

The player adds gestures to idle. The looping alive layer blinks, looks around and breathes.
Each part lists seconds and values. Head, body and gaze axes run from -1 to 1, right and up
positive. Lids go from open to closed. Head and chest tilt left in degrees. Arms 0, 1 and 2
lift upper arms, forearms and palms outward, with r0, l1 etc. for one side.
Hands take a named reach or a target tuple, with None for rest. Shape keys select available
hand pictures, with "" for open. Shortening a forearm makes it point toward the viewer.
Front lists the arms to draw in front, with "" to restore their order. Jump height, crouch,
leg tuck, hip shift, chest lift and brow lift are fractions of standing height.
"""

import math
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

from .relief import AIM, height, relief
from .weights import Document, Placed, _place

Point = tuple[float, float]
Key = tuple[float, float, float, float]
Target = tuple[str, float, float, float, str]
Gesture = dict[str, list[Any]]


def arc(start: float, end: float, high: float) -> list[Point | Key]:
    """Full speed at takeoff and landing keeps a parabolic jump from looking floaty."""
    speed = 4 * high / (end - start)
    return [(0, 0), (start, 0, 0, speed), (end, 0, -speed, 0)]


def blinks(*times: float) -> list[Point]:
    return [key for t in times for key in ((t, 0), (t + 0.07, 1), (t + 0.12, 1), (t + 0.27, 0))]


BOOK: dict[str, Gesture] = {
    # Twenty seconds fit six idle breaths. Blinks vary and the head trails the eyes.
    "alive": {
        "lids": [(0, 0), *blinks(1.7, 5.15, 5.5, 9.6, 13.3, 17.2), (20, 0)],
        "gaze_x": [
            (0, 0), (3.1, 0), (3.18, 0.55), (5.15, 0.55), (5.25, 0), (8.3, 0), (8.38, -0.6),
            (9.6, -0.6), (9.7, 0), (15, 0), (15.08, 0.2), (17.2, 0.2), (17.3, 0), (20, 0),
        ],
        "gaze_y": [
            (0, 0), (3.1, 0), (3.18, 0.2), (5.15, 0.2), (5.25, 0), (12, 0), (12.08, -0.6),
            (13.3, -0.6), (13.4, 0), (20, 0),
        ],
        "head_x": [
            (0, 0.04), (2.6, -0.03), (3.9, 0.2), (5.1, 0.18), (6.4, -0.02), (9, -0.2),
            (10.6, -0.04), (14, 0.06), (16.4, 0.12), (18.4, 0), (20, 0.04),
        ],
        "head_y": [
            (0, 0.02), (2.2, -0.05), (4.2, 0.08), (6.6, -0.03), (9.4, 0.06), (12.6, -0.14),
            (14.2, 0.02), (17, 0.07), (20, 0.02),
        ],
        "head": [(0, 0.5), (4, -0.9), (7.5, 0.7), (11.5, 1.4), (15.5, -0.8), (20, 0.5)],
        "body_x": [(0, 0), (4.6, 0.2), (9.4, -0.22), (14.4, 0.14), (18, -0.08), (20, 0)],
        "body_y": [
            key for i in range(6) for key in ((i * 10 / 3, -0.02), (i * 10 / 3 + 1.4, 0.3))
        ] + [(20, -0.02)],
    },
    # Lift before nodding. The second nod is smaller and the lids follow.
    "nod": {
        "head_y": [(0, 0), (0.14, 0.14), (0.42, -0.8), (0.72, 0.06), (0.98, -0.42), (1.4, 0)],
        "body_y": [(0, 0), (0.18, 0.15), (0.5, -0.1), (0.8, 0.02), (1.06, -0.05), (1.5, 0)],
        "lids": [(0, 0), (0.16, 0), (0.4, 0.62), (0.68, 0.05), (0.96, 0.35), (1.25, 0)],
        "brow": [(0, 0), (0.14, 0.003), (0.42, -0.002), (0.75, 0.001), (1.3, 0)],
    },
    # Inhale, lead with the head and pause. The head comes up last.
    "bow": {
        "head_y": [
            (0, 0), (0.22, 0.2), (0.66, -0.6), (1.05, -1), (1.75, -1), (2.3, -0.35), (2.75, 0.1),
            (3.1, 0),
        ],
        "body_y": [(0, 0), (0.24, 0.4), (0.98, -1), (1.7, -1), (2.5, 0.1), (2.75, 0.3), (3.1, 0)],
        "lids": [(0, 0), (0.42, 0), (0.7, 1), (2.15, 1), (2.5, 0)],
        "arms0": [(0, 0), (0.28, 2), (1.05, -3), (1.75, -3), (2.5, 2), (3, 0)],
        "arms1": [(0, 0), (0.36, 2), (1.15, -5), (1.8, -5), (2.58, 3), (3.1, 0)],
        "arms2": [(0, 0), (0.44, 2), (1.25, -6), (1.86, -6), (2.66, 4), (3.1, 0)],
    },
    # Crouch, push off, land softly and settle. Swing the arms down before lifting.
    "jump": {
        "crouch": [
            (0, 0), (0.28, 0.036), (0.39, 0, -0.62, 0), (0.83, 0, 0, 0.62), (0.96, 0.04),
            (1.3, -0.003), (1.55, 0),
        ],
        "air": arc(0.39, 0.83, 0.07),
        "tuck": [(0, 0), (0.42, 0), (0.62, 0.014), (0.82, 0)],
        "head_y": [
            (0, 0), (0.26, -0.4), (0.46, 0.4), (0.66, 0.25), (0.84, 0.1), (0.99, -0.5),
            (1.32, 0.08), (1.6, 0),
        ],
        "body_y": [
            (0, 0), (0.27, -0.3), (0.45, 0.9), (0.8, 0.3), (0.97, -0.28), (1.34, 0.25), (1.65, 0),
        ],
        "arms0": [(0, 0), (0.27, -5), (0.5, 38), (0.7, 42), (0.92, 20), (1.12, -3), (1.45, 0)],
        "arms1": [(0, 0), (0.3, -6), (0.55, 62), (0.75, 74), (0.99, 22), (1.2, -7), (1.55, 0)],
        "arms2": [(0, 0), (0.34, -8), (0.6, 10), (0.84, 16), (1.05, -8), (1.3, 4), (1.65, 0)],
        "brow": [(0, 0), (0.26, -0.002), (0.48, 0.005), (0.85, 0.003), (1.2, 0)],
        "lids": [(0, 0), (0.12, 0), (0.27, 0.35), (0.42, 0), (0.86, 0), (0.98, 0.5), (1.2, 0)],
    },
}  # fmt: skip

REACH: dict[str, Target] = {
    "lap": ("hip", 0.012, -0.112, 0.94, "low"),
    "belly": ("hip", -0.01, 0.0, 0.9, "low"),
    "waist": ("hip", 0.066, 0.018, 0.86, "low"),
    "heart": ("chest", -0.004, 0.028, 0.74, "low"),
    "clap": ("chest", 0.006, 0.03, 0.72, "low"),
    "chin": ("mouth", 0.012, -0.03, 0.7, "low"),
    "mouth": ("mouth", 0.012, -0.006, 0.7, "low"),
    "cheek": ("mouth", 0.036, -0.006, 0.72, "low"),
    "temple": ("eye", 0.03, 0.014, 0.9, "high"),
    "crown": ("eye", 0.0, 0.085, 0.9, "high"),
    "sky": ("eye", 0.075, 0.2, 1.0, "high"),
}
"""Anchor, outward and upward reach in heights, apparent upper arm length and elbow position."""

SIDES = {"r": -1, "l": 1}  # Sign of an outward turn.
STAND = {"r0": -13, "l0": -12, "r1": -3, "l1": -5}
"""Lower the arms at rest. They were spread for easier cutting in the source art."""


class Curve:
    """Cubic keys give time and value, optionally followed by incoming and outgoing speeds."""

    def __init__(self, keys: Iterable[Point | Key]) -> None:
        keys = sorted(keys, key=lambda key: key[0])
        t, v = [key[0] for key in keys], [key[1] for key in keys]
        rate = [(b - a) / (n - m) for a, b, m, n in zip(v, v[1:], t, t[1:], strict=False)]
        self.keys: list[Key] = []
        for i, key in enumerate(keys):
            slope = 0.0
            # Stop at ends and reversals. A harmonic mean avoids overshoot between them.
            if 0 < i < len(keys) - 1 and rate[i - 1] * rate[i] > 0:
                a, b = t[i] - t[i - 1], t[i + 1] - t[i]
                slope = 3 * (a + b) / ((2 * b + a) / rate[i - 1] + (b + 2 * a) / rate[i])
            speeds = key[2:] or (slope, slope)
            self.keys.append((t[i], v[i], *speeds))

    def at(self, t: float) -> tuple[float, float, float]:
        """Value and speeds just before and after t."""
        first, last = self.keys[0], self.keys[-1]
        if t <= first[0]:
            return first[1:] if t == first[0] else (first[1], 0.0, 0.0)
        if t >= last[0]:
            return last[1], last[2] if t == last[0] else 0.0, 0.0
        (a, x, _, out), (b, y, into, after) = next(
            pair for pair in pairwise(self.keys) if t <= pair[1][0]
        )
        if t == b:
            return y, into, after
        w, s = b - a, (t - a) / (b - a)
        value = x + (y - x) * s * s * (3 - 2 * s) + w * s * (1 - s) * (out * (1 - s) - into * s)
        speed = 6 * (y - x) * s * (1 - s) / w + out * (1 - s) * (1 - 3 * s) - into * s * (2 - 3 * s)
        return value, speed, speed

    def times(self, much: float) -> "Curve":
        out = Curve([])
        out.keys = [(t, v * much, a * much, b * much) for t, v, a, b in self.keys]
        return out

    def plus(self, other: "Curve") -> "Curve":
        """The sum is cubic between successive keys so no sampling is needed."""
        out = Curve([])
        for t in sorted({key[0] for key in self.keys + other.keys}):
            x, a, b = self.at(t)
            y, c, d = other.at(t)
            out.keys.append((t, x + y, a + c, b + d))
        return out

    def json(self, base: float = 0.0) -> list[Document]:
        """A single scalar track in Spine."""
        rows = []
        for i, (t, v, _, out) in enumerate(self.keys):
            row: Document = ({"time": round(t, 4)} if t else {}) | {"value": round(base + v, 4)}
            if i + 1 < len(self.keys):
                end, goal, into, _ = self.keys[i + 1]
                w = (end - t) / 3
                if abs(goal - v) > 1e-6 or abs(out) + abs(into) > 1e-6:
                    controls = (t + w, base + v + out * w, end - w, base + goal - into * w)
                    row["curve"] = [round(n, 4) for n in controls]
            rows.append(row)
        return rows


class Arm:
    """Solve for a palm position on one side."""

    def __init__(
        self, side: str, bones: dict[str, Document], places: dict[str, Placed], unit: float
    ) -> None:
        self.side, self.places, self.unit, self.way = side, places, unit, SIDES[side]
        shoulder, elbow, wrist = (places[f"sleeve_{side}{i}"] for i in range(3))
        self.root, self.turn = (shoulder.x, shoulder.y), (shoulder.degrees, elbow.degrees)
        self.long = math.dist(self.root, (elbow.x, elbow.y))
        c, s = math.cos(math.radians(wrist.degrees)), math.sin(math.radians(wrist.degrees))
        half = 0.42 * bones[f"sleeve_{side}2"].get("length", 0)
        palm = wrist.x + c * half, wrist.y + s * half
        self.fore = math.dist((elbow.x, elbow.y), palm)
        # Offset from the forearm bone to the centre of the palm.
        self.bent = math.degrees(math.atan2(palm[1] - elbow.y, palm[0] - elbow.x)) - elbow.degrees

    def reach(self, where: str | Target | None) -> tuple[float, float, float]:
        """Upper and lower arm turns from rest, and how much the upper arm shortens."""
        if where is None:
            return 0.0, 0.0, 0.0
        bone, out, up, short, way = REACH[where] if isinstance(where, str) else where
        anchor = self.places[f"eye_{self.side}" if bone == "eye" else bone]
        x = anchor.x + self.way * out * self.unit - self.root[0]
        y = anchor.y + up * self.unit - self.root[1]
        upper, far = (
            short * self.long,
            min(math.hypot(x, y), 0.999 * (short * self.long + self.fore)),
        )
        far = max(far, 1.001 * abs(upper - self.fore))
        spread = math.degrees(math.acos((upper**2 + far**2 - self.fore**2) / (2 * upper * far)))
        first = math.degrees(math.atan2(y, x)) + self.way * spread * (1 if way == "low" else -1)
        ex, ey = (upper * f(math.radians(first)) for f in (math.cos, math.sin))
        bend = math.degrees(math.atan2(y - ey, x - ex)) - self.bent - first
        bend = math.radians((bend + 180) % 360 - 180)
        # Compensate for the skew from shortening the upper arm.
        bend = math.degrees(math.atan2(short * math.sin(bend), math.cos(bend)))
        rest = [STAND.get(f"{self.side}{i}", 0) * self.way for i in (0, 1)]
        return (
            (first - self.turn[0] - rest[0] + 180) % 360 - 180,
            (bend - (self.turn[1] - self.turn[0]) - rest[1] + 180) % 360 - 180,
            1 - short,
        )


def score(
    gesture: Gesture, bones: dict[str, Document], unit: float, places: dict[str, Placed]
) -> dict[str, dict[str, Curve]]:
    """Build tracks for the bones present on this rig."""
    made: dict[str, dict[str, Curve]] = {}

    def add(bone: str, track: str, curve: Curve) -> None:
        if bone in bones and curve.keys:
            some = made.setdefault(bone, {})
            some[track] = some[track].plus(curve) if track in some else curve

    legs = [name for name in ("leg_r0", "leg_r1", "leg_l0", "leg_l1") if name in bones]
    long = sum(bones[name].get("length", 0) for name in legs) / 2 or 1
    # Shortening needs the elbow angle, so it comes last.
    for part, keys in sorted(gesture.items(), key=lambda item: item[0].startswith("short")):
        if part in ("front", "shape_r", "shape_l"):
            continue
        if part.startswith("hand"):
            for side in SIDES if part == "hands" else part[-1]:
                if f"sleeve_{side}2" not in bones:
                    continue
                arm = Arm(side, bones, places, unit)
                upper, fore, short = zip(*(arm.reach(where) for _, where in keys), strict=True)
                times = [time for time, _ in keys]
                add(f"sleeve_{side}0", "rotate", Curve(zip(times, upper, strict=True)))
                add(f"sleeve_{side}1", "rotate", Curve(zip(times, fore, strict=True)))
                add(f"sleeve_{side}0", "scalex", Curve(zip(times, short, strict=True)).times(-1))
            continue
        curve = Curve(keys)
        if part in ("head_x", "head_y", "body_x", "body_y", "gaze_x", "gaze_y"):
            add(f"{part[:-2]}_aim", f"translate{part[-1]}", curve.times(AIM))
        elif part == "lids":
            add("lids_aim", "translatey", curve.times(-AIM))
        elif part in ("head", "chest"):
            add(part, "rotate", curve)
        elif part[:-1] in ("arms", *SIDES):
            for side in SIDES if part.startswith("arms") else part[0]:
                add(f"sleeve_{side}{part[-1]}", "rotate", curve.times(SIDES[side]))
        elif part == "air":
            add("root", "translatey", curve.times(unit))
        elif part in ("crouch", "tuck"):
            # Knees bend forward. From the front the legs shorten without folding sideways.
            if part == "crouch":  # Lower the body while keeping the feet planted.
                add("root", "translatey", curve.times(-unit))
            for foot in ("ankle_r_ik", "ankle_l_ik"):
                add(foot, "translatey", curve.times(unit))
            for leg in legs:
                add(leg, "scalex", curve.times(-unit / long))
        elif part in ("hip_x", "hip_y", "chest_y"):
            add(part[:-2], f"translate{part[-1]}", curve.times(unit))
        elif part == "brow":
            for side in SIDES:
                add(f"brow_{side}", "translatey", curve.times(unit))
        elif part in ("short_r", "short_l"):
            bone = f"sleeve_{part[-1]}1"
            _shorten(add, bones.get(bone), curve, made.get(bone, {}).get("rotate"), unit)
        else:
            raise ValueError(f"動作書裡沒有這個聲部：{part}")
    return made


def _shorten(
    add: Callable[[str, str, Curve], None],
    forearm: Document | None,
    curve: Curve,
    turn: Curve | None,
    unit: float,
) -> None:
    """Shift back to cover the gap outside the elbow as its round end flattens."""
    if not forearm:
        return
    add(forearm["name"], "scalex", curve.times(-1))
    end = curve.keys[-1][0]
    steps = [i / 30 for i in range(int(end * 30) + 1)] + [end]
    for axis, way in (("x", math.cos), ("y", math.sin)):
        points = []
        for t in dict.fromkeys(steps):
            offset = -0.027 * unit * curve.at(t)[0]
            angle = forearm.get("rotation", 0) + (turn.at(t)[0] if turn else 0)
            points.append((t, offset * way(math.radians(angle))))
        add(forearm["name"], f"translate{axis}", Curve(points))


def _front(keys: list[tuple[float, str]], slots: list[str]) -> list[Document]:
    """Bring hands and forearms forward. Keep shoulders behind the clothes."""
    rows = []
    for time, sides in keys:
        arms = [
            i
            for i, name in enumerate(slots)
            if any(f"{part}_{side}" in name for side in sides for part in ("hand", "forearm"))
        ]
        first = len(slots) - len(arms)
        row: Document = {"time": time}
        if arms:
            row["offsets"] = [
                {"slot": slots[i], "offset": first + k - i} for k, i in enumerate(arms)
            ]
        rows.append(row)
    return rows


def gestures(skeleton: Document, unit: float, book: dict[str, Gesture] = BOOK) -> list[str]:
    """Add missing gestures in place on rigs with depth controls. Unit is standing height."""
    bones = {bone["name"]: bone for bone in skeleton["bones"]}
    if "head_aim" not in bones:
        return []
    # Reaching toward the viewer shortens the upper arm. Keep forearm and hand intact.
    for name in ("sleeve_r1", "sleeve_r2", "sleeve_l1", "sleeve_l2"):
        if name in bones:
            bones[name]["inherit"] = "noScale"
    places = dict(zip(bones, _place(skeleton["bones"]), strict=True))
    hands = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    clips = skeleton.setdefault("animations", {})
    made = []
    for name, gesture in book.items():
        if name in clips:
            continue
        tracks = score(gesture, bones, unit, places)
        curves = {
            bone: {track: curve.json(track.startswith("scale")) for track, curve in some.items()}
            for bone, some in tracks.items()
        }
        clips[name] = {"bones": curves}
        for side in SIDES:
            slot, keys = f"hand_{side}", gesture.get(f"shape_{side}")
            if keys and all(
                not shape or f"{shape}_{slot}" in hands.get(slot, {}) for _, shape in keys
            ):
                clips[name].setdefault("slots", {})[slot] = {
                    "attachment": [
                        {"time": time, "name": f"{shape}_{slot}" if shape else slot}
                        for time, shape in keys
                    ]
                }
        if "front" in gesture:
            clips[name]["drawOrder"] = _front(
                gesture["front"], [slot["name"] for slot in skeleton["slots"]]
            )
        made.append(name)
    # A smaller weight shift keeps the tops of the thighs from separating.
    for track, much in (("translatex", 0.45), ("translatey", 0.35)):
        for key in clips.get("sway", {}).get("bones", {}).get("hip", {}).get(track, []):
            key["value"] = round(key.get("value", 0) * much, 4)
    idle = clips.get("idle", {}).get("bones", {})
    # Idle squashed the eyes at the same instant each loop. Let alive blink instead.
    if "alive" in made and "lids_aim" in bones:
        for name in ("eye_r", "eye_l", "brow_r", "brow_l"):
            idle.pop(name, None)
    for part, angle in STAND.items():
        for key in idle.get(f"sleeve_{part}", {}).get("rotate", []):
            lower = angle * SIDES[part[0]]
            key["value"] = round(key.get("value", 0) + lower, 4)
            if isinstance(key.get("curve"), list):
                key["curve"][1::2] = [round(n + lower, 4) for n in key["curve"][1::2]]
    return made


def enliven(
    skeleton: Document, atlas: str, picture: Path, bust: Document | None = None
) -> list[str]:
    """Add depth and gestures once to a freshly compiled skeleton and return the new gestures."""
    count = len(skeleton["bones"])
    relief(skeleton, atlas, picture, bust)
    if len(skeleton["bones"]) == count:
        return []
    return gestures(skeleton, height(skeleton))
