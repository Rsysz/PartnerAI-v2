"""C2 · Turn key poses into Spine gestures for any outfit and character size.

The player adds gestures to idle. The looping alive layer blinks, looks around and breathes.
Each part lists seconds and values. Head, body and gaze axes run from -1 to 1, right and up
positive. Lids go from open to closed. Head, chest and hip tilt left in degrees. Arms 0, 1 and 2
lift upper arms, forearms and palms outward, with r0, l1 etc. for one side.
Hands take a named reach or a target tuple, with None for rest. Shape keys select available
hand pictures, with "" for open. Shortening a forearm makes it point toward the viewer.
Fingers go from spread (-0.4) over open (0) to closed (1).
Front lists the arms to draw in front, with "" to restore their order. Jump height, crouch,
leg tuck, hip shift, chest lift, brow lift and the way of a foot to the right or off the ground
are fractions of standing height.
"""

import math
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path

from .book import BOOK, BREATH, PALMS, REACH, Gesture, Key, Point, Target
from .fingers import FINGERS, fingers
from .mesh import pictures
from .mouth import mouth
from .relief import AIM, has_face, height, relief
from .shape import SKIN
from .weights import Document, Placed, _place

LATER = 0.045
"""Seconds from one finger to the next."""
DRAWN = {"peace", "point", "thumb", "ok"}
"""Shapes that fingers cannot bend into. Without the picture there is no such gesture."""
SWING = 0.4
"""How much shorter the forearm looks on its way in front of her."""
GLANCE = 0.2
FLIP = 0.1
"""Seconds. A shape shown for less than the first is left out, and turning takes twice this."""
LONGEST = 0.16
"""Seconds. A tenth of it is about one picture on the screen."""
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

    def later(self, lag: float) -> "Curve":
        """Everything between the first and the last key comes a little later."""
        end = self.keys[-1][0]
        soft = 4 * lag or 1
        return Curve([(t + lag * min(1, t / soft, (end - t) / soft), v) for t, v, *_ in self.keys])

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
        # With a low elbow the forearm comes up in front of the body, with a high one beside it.
        middle = 90 * self.way * (-1 if way == "low" else 1)
        bend -= self.turn[1] - self.turn[0] + rest[1] + middle
        return (
            (first - self.turn[0] - rest[0] + 180) % 360 - 180,
            (bend + 180) % 360 - 180 + middle,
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
                add(f"sleeve_{side}0", "rotate", Curve(zip(times, _short_way(upper), strict=True)))
                add(f"sleeve_{side}1", "rotate", Curve(zip(times, fore, strict=True)))
                add(f"sleeve_{side}0", "scalex", Curve(zip(times, short, strict=True)).times(-1))
                if swing := _swing(keys):
                    turn = made[f"sleeve_{side}1"]["rotate"]
                    _shorten(add, bones[f"sleeve_{side}1"], swing, turn, unit)
            continue
        curve = Curve(keys)
        if part.startswith("fingers"):
            for side in SIDES if part == "fingers" else part[-1]:
                _curl(add, side, curve, places)
        elif part in ("head_x", "head_y", "body_x", "body_y", "gaze_x", "gaze_y"):
            add(f"{part[:-2]}_aim", f"translate{part[-1]}", curve.times(AIM))
        elif part == "lids":
            add("lids_aim", "translatey", curve.times(-AIM))
        elif part in ("head", "chest", "hip"):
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
        elif part[:-1] in ("foot_", "lift_"):
            axis = "x" if part.startswith("foot") else "y"
            add(f"ankle_{part[-1]}_ik", f"translate{axis}", curve.times(unit))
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


def _swing(keys: list[tuple[float, str | Target | None]]) -> Curve | None:
    """Between hanging down and a place in front of her the forearm points at the viewer for a
    moment, and so the hand passes beside the hip and not low across the skirt."""

    def low(where: str | Target | None) -> bool:
        return where is not None and (REACH[where] if isinstance(where, str) else where)[4] == "low"

    points: list[Point] = [(keys[0][0], 0.0)]
    for (t, a), (u, b) in pairwise(keys):
        if (a is None and low(b)) or (b is None and low(a)):
            points.append(((t + u) / 2, SWING))
        points.append((u, 0.0))
    return Curve(points) if any(v for _, v in points) else None


def _short_way(turns: Iterable[float]) -> list[float]:
    """From one pose to the next without going around the shoulder. At rest nothing is turned."""
    out = [0.0]
    for turn in turns:
        out.append(turn + 360 * round((out[-1] - turn) / 360) if turn else 0.0)
    return out[1:]


def _curl(
    add: Callable[[str, str, Curve], None], side: str, curve: Curve, places: dict[str, Placed]
) -> None:
    """Bent fingers point toward the viewer and look shorter, and they move together. The little
    finger leads and the thumb comes last."""
    for kind in FINGERS:
        if names := sorted(name for name in places if name.startswith(f"{kind}_{side}")):
            _bend(add, names, curve, places)


def _bend(
    add: Callable[[str, str, Curve], None],
    names: list[str],
    curve: Curve,
    places: dict[str, Placed],
) -> None:
    thumb, *others = names
    rows = [math.radians(places[name].degrees) for name in others]
    ahead = math.degrees(math.atan2(sum(map(math.sin, rows)), sum(map(math.cos, rows))))
    for i, name in enumerate(names):
        late = curve.later(LATER * (len(names) - 1 - i))
        lean = (places[name].degrees - ahead + 180) % 360 - 180
        add(name, "rotate", late.times(-(0.3 if name == thumb else 0.6) * lean))
        add(name, "scalex", late.times(-0.2 if name == thumb else -0.36))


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


def _shown(gesture: Gesture, side: str, rest: str, drawn: set[str]) -> list[tuple[float, str]]:
    """What the hand shows from when on: "" is the open palm, and `rest` is what hangs down."""

    def facing(where: str | Target | None) -> str:
        return "" if isinstance(where, str) and where in PALMS else rest

    keys = gesture.get(f"hand_{side}") or gesture.get("hands") or [(0, None)]
    # Halfway to the next place the hand is fastest, and there it turns.
    turns = [(0.0, facing(keys[0][1]))]
    turns += [(round((t + u) / 2, 3), facing(there)) for (t, _), (u, there) in pairwise(keys)]
    made = [(-1.0, "")] + [
        (t, shape if shape in drawn else "palm" if shape else "")
        for t, shape in gesture.get(f"shape_{side}", [])
    ]
    shown: list[tuple[float, str]] = []
    for time in sorted({t for t, _ in turns + made if t >= 0}):
        own, asked = (next(v for t, v in reversed(some) if t <= time) for some in (turns, made))
        now = "" if asked == "palm" else asked or own
        if len(shown) > 1 and time - shown[-1][0] < GLANCE:  # nobody would see that one
            time = shown.pop()[0]
        if not shown or now != shown[-1][1]:
            shown.append((time, now))
    return shown


def _flip(shown: list[tuple[float, str]], rest: str, end: float) -> Curve | None:
    """From the palm to the back a hand turns around the forearm, so for a moment it is narrow."""
    turns = [t for (_, a), (t, b) in pairwise(shown) if rest and (a == rest) != (b == rest)]
    if not turns:
        return None
    keys: dict[float, float] = {0: 0, end: 0}
    for t in turns:
        keys |= {max(0, t - FLIP): 0, t: -0.75, min(end, t + FLIP): 0}
    return Curve(keys.items())


def _other(hand: str, keys: list[tuple[float, str]], first: int) -> dict[str, Document]:
    """Another picture over the hand, which cannot be seen meanwhile."""
    return {
        f"{hand}_shape": {
            "attachment": [
                {"time": time, "name": f"{shape}_{hand}" if shape else None} for time, shape in keys
            ]
        },
        hand: {
            "alpha": [{"value": first, "curve": "stepped"}]
            + [{"time": time, "value": 0 if shape else 1, "curve": "stepped"}
               for time, shape in keys]
        },
    }  # fmt: skip


def _over_skirt(slots: list[Document]) -> None:
    """Hanging arms belong in front of the legs and the skirt, still behind the top. Otherwise a
    hand on its way to the body goes behind the skirt and jumps out."""
    names = [slot["name"] for slot in slots]
    if not {"bottomwear", "topwear"} <= set(names):
        return
    after = slots[names.index("bottomwear")]
    arms = [slot for slot in slots[: names.index("bottomwear")]
            if slot["name"].startswith(("hand_", "forearm_", "upperarm_"))]  # fmt: skip
    slots[:] = [slot for slot in slots if slot not in arms]
    at = slots.index(after) + 1
    slots[at:at] = arms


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
    _over_skirt(skeleton["slots"])
    places = dict(zip(bones, _place(skeleton["bones"]), strict=True))
    hands = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    # What each hand shows at rest: its back once that is painted, else the open palm.
    rest = {
        side: "back" if f"back_hand_{side}" in hands.get(f"hand_{side}_shape", {}) else ""
        for side in SIDES
    }
    for slot in skeleton["slots"]:
        for side in filter(rest.get, SIDES):
            if slot["name"] == f"hand_{side}":
                slot["color"] = "ffffff00"
            elif slot["name"] == f"hand_{side}_shape":
                slot["attachment"] = f"back_hand_{side}"
    clips = skeleton.setdefault("animations", {})
    made = []
    for name, gesture in book.items():
        if name in clips:
            continue
        wanted = {
            (f"hand_{side}_shape", f"{shape}_hand_{side}")
            for side in SIDES
            for _, shape in gesture.get(f"shape_{side}", [])
            if shape
        }
        absent = {picture for slot, picture in wanted if picture not in hands.get(slot, {})}
        if any(picture.split("_")[0] in DRAWN for picture in absent):
            continue
        tracks = score(gesture, bones, unit, places)
        end = max(keys[-1][0] for keys in gesture.values())
        shows = {}
        for side in SIDES:
            shapes = {
                picture.split("_")[0]
                for picture in hands.get(f"hand_{side}_shape", {})
            }  # fmt: skip
            shows[side] = _shown(gesture, side, rest[side], shapes)
            if f"sleeve_{side}2" in bones and (turn := _flip(shows[side], rest[side], end)):
                tracks.setdefault(f"sleeve_{side}2", {})["scaley"] = turn
        curves = {
            bone: {track: curve.json(track.startswith("scale")) for track, curve in some.items()}
            for bone, some in tracks.items()
        }
        clips[name] = {"bones": curves}
        for side in SIDES:
            if len(shows[side]) > 1:
                slots = _other(f"hand_{side}", shows[side][1:], int(not rest[side]))
                clips[name].setdefault("slots", {}).update(slots)
        if "front" in gesture:
            clips[name]["drawOrder"] = _front(
                gesture["front"], [slot["name"] for slot in skeleton["slots"]]
            )
        made.append(name)
    # A smaller weight shift keeps the tops of the thighs from separating.
    for track, much in (("translatex", 0.45), ("translatey", 0.35)):
        hip = clips.get("sway", {}).get("bones", {}).get("hip", {})
        if track in hip:
            hip[track] = _loop([(k.get("time", 0), much * k.get("value", 0)) for k in hip[track]])
    idle = clips.get("idle", {}).get("bones", {})
    # Idle squashed the eyes at the same instant each loop. Let alive blink instead.
    if "alive" in made and "lids_aim" in bones:
        for name in ("eye_r", "eye_l", "brow_r", "brow_l"):
            idle.pop(name, None)
        _breathe(idle)
    for part, angle in STAND.items():
        for key in idle.get(f"sleeve_{part}", {}).get("rotate", []):
            lower = angle * SIDES[part[0]]
            key["value"] = round(key.get("value", 0) + lower, 4)
            if isinstance(key.get("curve"), list):
                key["curve"][1::2] = [round(n + lower, 4) for n in key["curve"][1::2]]
    return made


def _breathe(idle: Document) -> None:
    """rig-c lets her breathe at its own pace. Both have to breathe together."""
    rows = [keys for tracks in idle.values() for keys in tracks.values()]
    end = max((keys[-1].get("time", 0) for keys in rows), default=0)
    if not end:
        return
    for key in (key for keys in rows for key in keys):
        key["time"] = round(key.get("time", 0) * BREATH / end, 5)
        if isinstance(key.get("curve"), list):
            key["curve"][::2] = [round(n * BREATH / end, 5) for n in key["curve"][::2]]


def _loop(points: list[Point]) -> list[Document]:
    """rig-c turns the hip back at sharp corners. The end also has to run into the start."""
    end = points[-1][0]
    before, after = ([(t + shift, v) for t, v in points] for shift in (-end, end))
    whole = Curve(before[:-1] + points + after[1:])
    whole.keys = [key for key in whole.keys if 0 <= key[0] <= end]
    return whole.json()


def finer(clips: Document) -> None:
    """The player draws every curve as ten straight lines. That shows in a long one, so it
    becomes several short ones of exactly the same shape."""
    for clip in clips.values():
        for tracks in clip.get("bones", {}).values():
            for track, keys in tracks.items():
                usual = 1.0 if track.startswith("scale") else 0.0
                cut = [row for pair in pairwise(keys) for row in _pieces(*pair, usual)]
                tracks[track] = cut + keys[-1:]


def _pieces(key: Document, after: Document, usual: float) -> list[Document]:
    curve = key.get("curve")
    if not isinstance(curve, list) or len(curve) != 4:
        return [key]
    start, end = ((row.get("time", 0.0), row.get("value", usual)) for row in (key, after))
    points = [start, tuple(curve[:2]), tuple(curve[2:]), end]
    count, out = math.ceil((end[0] - start[0]) / LONGEST - 1e-6), []
    for left in range(count, 0, -1):
        # De Casteljau: the first part of what is left, and then the rest.
        rows = [points]
        while len(rows[-1]) > 1:
            rows.append([
                tuple(a + (b - a) / left for a, b in zip(p, q, strict=True))
                for p, q in pairwise(rows[-1])
            ])  # fmt: skip
        (time, value), *handles = (row[0] for row in rows[:3])
        out.append({"time": round(time, 5), "value": round(value, 4),
                    "curve": [round(n, 5) for point in handles for n in point]})  # fmt: skip
        points = [row[-1] for row in reversed(rows)]
    return out


def enliven(
    skeleton: Document,
    atlas: str,
    picture: Path,
    bust: Document | None = None,
    sets: Document | None = None,
) -> list[str]:
    """Add depth and gestures once to a freshly compiled skeleton and return the new gestures."""
    if not has_face(skeleton):
        return []
    art = pictures(atlas, picture)
    charts = pictures(atlas, picture, "B") if SKIN in art else None
    relief(skeleton, art, bust, charts)
    mouth(skeleton, atlas, picture, sets or {})
    fingers(skeleton, art)
    return gestures(skeleton, height(skeleton))
