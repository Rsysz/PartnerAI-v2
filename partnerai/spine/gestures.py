import math
import re
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path

import numpy as np

from .book import BOOK, BREATH_S, REACH, SHOWS_THE_PALM, Gesture, Key, Point, Target
from .fingers import FINGER_BONES, add_fingers
from .head import ease
from .legs import bend_legs
from .mesh import pictures, xy
from .mouth import add_mouth
from .relief import AIM_DISTANCE, add_depth, has_face, standing_height
from .shape import SKIN
from .weights import Document, Placed, _place

HEIGHT_IN_THE_BOOK = 0.9101
NEXT_FINGER_AFTER_S = 0.045
NEXT_JOINT_AFTER_S = 0.03
FINGERS = ("thumb", "index", "middle", "ring", "little")
FINGER_JOINTS_SHORTEN_BY = {"": 0.2, "_1": 0.32, "_2": 0.4}
THUMB_JOINTS_SHORTEN_BY = {"": 0.08, "_1": 0.2, "_2": 0.24}
STRETCHED_FINGERS_GET_LONGER_BY = 0.12
NEEDS_A_PICTURE = {"peace", "point", "thumb", "ok"}
FOREARM_SHORTENS_BY = 0.4
SHORTEST_SHOWN_S = 0.2
HALF_FLIP_S = 0.1
LONGEST_CURVE_S = 0.16
OUTWARD = {"r": -1, "l": 1}
SHOULDER_FOLLOWS_AN_ARM_RAISED = 25, 150
SHOULDER_FOLLOWS_BY = 0.6
ARMS_LOWERED_AT_REST = {"r0": -13, "l0": -12, "r1": -3, "l1": -5}


class Curve:
    def __init__(self, keys: Iterable[Point | Key]) -> None:
        keys = sorted(keys, key=lambda key: key[0])
        t, v = [key[0] for key in keys], [key[1] for key in keys]
        rate = [(b - a) / (n - m) for a, b, m, n in zip(v, v[1:], t, t[1:], strict=False)]
        self.keys: list[Key] = []
        for i, key in enumerate(keys):
            slope = 0.0
            if 0 < i < len(keys) - 1 and rate[i - 1] * rate[i] > 0:
                a, b = t[i] - t[i - 1], t[i + 1] - t[i]
                slope = 3 * (a + b) / ((2 * b + a) / rate[i - 1] + (b + 2 * a) / rate[i])
            speeds = key[2:] or (slope, slope)
            self.keys.append((t[i], v[i], *speeds))

    def at(self, t: float) -> tuple[float, float, float]:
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

    def added_to(self, other: "Curve") -> "Curve":
        out = Curve([])
        for t in sorted({key[0] for key in self.keys + other.keys}):
            x, a, b = self.at(t)
            y, c, d = other.at(t)
            out.keys.append((t, x + y, a + c, b + d))
        return out

    def later(self, lag: float) -> "Curve":
        end = self.keys[-1][0]
        soft = 4 * lag or 1
        return Curve([(t + lag * min(1, t / soft, (end - t) / soft), v) for t, v, *_ in self.keys])

    def json(self, base: float = 0.0) -> list[Document]:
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
    def __init__(
        self, side: str, bones: dict[str, Document], places: dict[str, Placed], unit: float
    ) -> None:
        self.side, self.places, self.unit, self.way = side, places, unit, OUTWARD[side]
        shoulder, elbow, wrist = (places[f"sleeve_{side}{i}"] for i in range(3))
        self.root, self.turn = (shoulder.x, shoulder.y), (shoulder.degrees, elbow.degrees)
        self.long = math.dist(self.root, (elbow.x, elbow.y))
        c, s = math.cos(math.radians(wrist.degrees)), math.sin(math.radians(wrist.degrees))
        half = 0.42 * bones[f"sleeve_{side}2"].get("length", 0)
        palm = wrist.x + c * half, wrist.y + s * half
        self.fore = math.dist((elbow.x, elbow.y), palm)
        self.bent = math.degrees(math.atan2(palm[1] - elbow.y, palm[0] - elbow.x)) - elbow.degrees

    def turns_to_reach(self, where: str | Target | None) -> tuple[float, float, float]:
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
        bend = math.degrees(math.atan2(short * math.sin(bend), math.cos(bend)))
        rest = [ARMS_LOWERED_AT_REST.get(f"{self.side}{i}", 0) * self.way for i in (0, 1)]
        middle = 90 * self.way * (-1 if way == "low" else 1)
        bend -= self.turn[1] - self.turn[0] + rest[1] + middle
        return (
            (first - self.turn[0] - rest[0] + 180) % 360 - 180,
            (bend + 180) % 360 - 180 + middle,
            1 - short,
        )


def tracks_of(
    gesture: Gesture, bones: dict[str, Document], unit: float, places: dict[str, Placed]
) -> dict[str, dict[str, Curve]]:
    made: dict[str, dict[str, Curve]] = {}

    def add(bone: str, track: str, curve: Curve) -> None:
        if bone in bones and curve.keys:
            some = made.setdefault(bone, {})
            some[track] = some[track].added_to(curve) if track in some else curve

    legs = [name for name in ("leg_r0", "leg_r1", "leg_l0", "leg_l1") if name in bones]
    long = sum(bones[name].get("length", 0) for name in legs) / 2 or 1
    for part, keys in sorted(gesture.items(), key=lambda item: item[0].startswith("short")):
        if part in ("front", "shape_r", "shape_l"):
            continue
        if part.startswith("hand"):
            for side in OUTWARD if part == "hands" else part[-1]:
                if f"sleeve_{side}2" not in bones:
                    continue
                arm = Arm(side, bones, places, unit)
                upper, fore, short = zip(
                    *(arm.turns_to_reach(where) for _, where in keys), strict=True
                )
                times = [time for time, _ in keys]
                add(f"sleeve_{side}0", "rotate", Curve(zip(times, _short_way(upper), strict=True)))
                add(f"sleeve_{side}1", "rotate", Curve(zip(times, fore, strict=True)))
                add(f"sleeve_{side}0", "scalex", Curve(zip(times, short, strict=True)).times(-1))
                if swing := _forearm_points_at_viewer(keys):
                    turn = made[f"sleeve_{side}1"]["rotate"]
                    _shorten_forearm(add, bones[f"sleeve_{side}1"], swing, turn, unit)
            continue
        curve = Curve(keys)
        if part.startswith("fingers"):
            for side in OUTWARD if part == "fingers" else part[-1]:
                _curl_fingers(add, side, curve, places)
        elif part[:-2] in FINGERS:
            _curl_fingers(add, part[-1], curve, places, part[:-2])
        elif part in ("head_x", "head_y", "body_x", "body_y", "gaze_x", "gaze_y"):
            add(f"{part[:-2]}_aim", f"translate{part[-1]}", curve.times(AIM_DISTANCE))
        elif part == "lids":
            add("lids_aim", "translatey", curve.times(-AIM_DISTANCE))
        elif part in ("head", "chest", "hip"):
            add(part, "rotate", curve)
        elif part[:-1] in ("arms", *OUTWARD):
            for side in OUTWARD if part.startswith("arms") else part[0]:
                add(f"sleeve_{side}{part[-1]}", "rotate", curve.times(OUTWARD[side]))
        elif part == "air":
            add("root", "translatey", curve.times(unit))
        elif part == "crouch" or part.startswith("tuck"):
            if part == "crouch":
                add("root", "translatey", curve.times(-unit))
            for side in part[-1] if part.startswith("tuck_") else OUTWARD:
                add(f"ankle_{side}_ik", "translatey", curve.times(unit))
                for leg in (some for some in legs if some.startswith(f"leg_{side}")):
                    add(leg, "scalex", curve.times(-unit / long))
        elif part[:-1] in ("foot_", "lift_"):
            axis = "x" if part.startswith("foot") else "y"
            add(f"ankle_{part[-1]}_ik", f"translate{axis}", curve.times(unit))
        elif part.startswith("knee"):
            for side in OUTWARD if part == "knees" else part[-1]:
                for bone, longer in _knee_goes_inward(side, places, curve.times(unit)).items():
                    add(bone, "scalex", longer)
        elif part.startswith("toe"):
            for side in OUTWARD if part == "toes" else part[-1]:
                add(f"foot_{side}", "scaley", curve)
        elif part.startswith("shoulder"):
            for side in OUTWARD if part == "shoulders" else part[-1]:
                add(f"shoulder_{side}_aim", "translatey", curve.times(AIM_DISTANCE))
        elif part in ("hip_x", "hip_y", "chest_y"):
            add(part[:-2], f"translate{part[-1]}", curve.times(unit))
        elif part == "brow":
            for side in OUTWARD:
                add(f"brow_{side}", "translatey", curve.times(unit))
        elif part in ("short_r", "short_l"):
            bone = f"sleeve_{part[-1]}1"
            _shorten_forearm(add, bones.get(bone), curve, made.get(bone, {}).get("rotate"), unit)
        else:
            raise ValueError(f"動作書裡沒有這個聲部：{part}")
    for side in OUTWARD:
        if arm_turn := made.get(f"sleeve_{side}0", {}).get("rotate"):
            lift = _shoulder_follows_the_arm(arm_turn, side)
            add(f"shoulder_{side}_aim", "translatey", lift.times(AIM_DISTANCE))
    return made


def _shoulder_follows_the_arm(turn: Curve, side: str) -> Curve:
    low, high = SHOULDER_FOLLOWS_AN_ARM_RAISED
    raised = np.array([(OUTWARD[side] * v - low) / (high - low) for _, v, *_ in turn.keys])
    lifts = SHOULDER_FOLLOWS_BY * ease(raised)
    return Curve((key[0], float(lift)) for key, lift in zip(turn.keys, lifts, strict=True))


def _knee_goes_inward(side: str, places: dict[str, Placed], curve: Curve) -> dict[str, Curve]:
    names = [f"leg_{side}0", f"leg_{side}1"]
    if not {*names, f"foot_{side}"} <= places.keys():
        return {}
    hip, knee, ankle = (np.array(xy(places[name])) for name in (*names, f"foot_{side}"))
    thigh, shin, leg = knee - hip, ankle - knee, ankle - hip
    beside = abs(leg[0] * thigh[1] - leg[1] * thigh[0]) / math.hypot(*leg)
    long = math.hypot(*thigh), math.hypot(*shin)
    slack = (1 / long[0] + 1 / long[1]) / 2 / sum(long)
    longer = [(t, slack * (max(beside + v, 0) ** 2 - beside**2)) for t, v, *_ in curve.keys]
    return dict.fromkeys(names, Curve(longer))


def _forearm_points_at_viewer(keys: list[tuple[float, str | Target | None]]) -> Curve | None:
    def low(where: str | Target | None) -> bool:
        return where is not None and (REACH[where] if isinstance(where, str) else where)[4] == "low"

    points: list[Point] = [(keys[0][0], 0.0)]
    for (t, a), (u, b) in pairwise(keys):
        if (a is None and low(b)) or (b is None and low(a)):
            points.append(((t + u) / 2, FOREARM_SHORTENS_BY))
        points.append((u, 0.0))
    return Curve(points) if any(v for _, v in points) else None


def _short_way(turns: Iterable[float]) -> list[float]:
    out = [0.0]
    for turn in turns:
        out.append(turn + 360 * round((out[-1] - turn) / 360) if turn else 0.0)
    return out[1:]


def _curl_fingers(
    add: Callable[[str, str, Curve], None],
    side: str,
    curve: Curve,
    places: dict[str, Placed],
    only: str | None = None,
) -> None:
    for kind in FINGER_BONES:
        names = sorted(name for name in places if re.fullmatch(rf"{kind}_{side}\d", name))
        if names:
            _bend_fingers(add, names, curve, places, only)


def _bend_fingers(
    add: Callable[[str, str, Curve], None],
    names: list[str],
    curve: Curve,
    places: dict[str, Placed],
    only: str | None,
) -> None:
    thumb, *others = names
    rows = [math.radians(places[name].degrees) for name in others]
    ahead = math.degrees(math.atan2(sum(map(math.sin, rows)), sum(map(math.cos, rows))))
    for i, (name, called) in enumerate(zip(names, FINGERS, strict=False)):
        if only not in (None, called):
            continue
        late = curve if only else curve.later(NEXT_FINGER_AFTER_S * (len(names) - 1 - i))
        lean = (places[name].degrees - ahead + 180) % 360 - 180
        add(name, "rotate", late.times(-(0.3 if name == thumb else 0.5) * lean))
        shorter = THUMB_JOINTS_SHORTEN_BY if name == thumb else FINGER_JOINTS_SHORTEN_BY
        for number, (joint, much) in enumerate(shorter.items()):
            bend = late.later(NEXT_JOINT_AFTER_S * number)
            add(f"{name}{joint}", "scalex", _foreshortened(bend, much))
            if joint and name != thumb:
                add(f"{name}{joint}", "rotate", bend.times(-0.12 * lean))


def _foreshortened(curve: Curve, much: float) -> Curve:
    return Curve(
        (t, -v * (much if v > 0 else STRETCHED_FINGERS_GET_LONGER_BY * much))
        for t, v, *_ in curve.keys
    )


def _shorten_forearm(
    add: Callable[[str, str, Curve], None],
    forearm: Document | None,
    curve: Curve,
    turn: Curve | None,
    unit: float,
) -> None:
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


def _shapes_shown(
    gesture: Gesture, side: str, rest: str, drawn: set[str]
) -> list[tuple[float, str]]:
    def facing(where: str | Target | None) -> str:
        return "" if isinstance(where, str) and where in SHOWS_THE_PALM else rest

    keys = gesture.get(f"hand_{side}") or gesture.get("hands") or [(0, None)]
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
        if len(shown) > 1 and time - shown[-1][0] < SHORTEST_SHOWN_S:
            time = shown.pop()[0]
        if not shown or now != shown[-1][1]:
            shown.append((time, now))
    return shown


def _narrow_while_turning(shown: list[tuple[float, str]], rest: str, end: float) -> Curve | None:
    turns = [t for (_, a), (t, b) in pairwise(shown) if rest and (a == rest) != (b == rest)]
    if not turns:
        return None
    keys: dict[float, float] = {0: 0, end: 0}
    for t in turns:
        keys |= {max(0, t - HALF_FLIP_S): 0, t: -0.75, min(end, t + HALF_FLIP_S): 0}
    return Curve(keys.items())


def _swap_picture(hand: str, keys: list[tuple[float, str]], first: int) -> dict[str, Document]:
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


def _arms_over_skirt(slots: list[Document]) -> None:
    names = [slot["name"] for slot in slots]
    if not {"bottomwear", "topwear"} <= set(names):
        return
    after = slots[names.index("bottomwear")]
    arms = [slot for slot in slots[: names.index("bottomwear")]
            if slot["name"].startswith(("hand_", "forearm_", "upperarm_"))]  # fmt: skip
    slots[:] = [slot for slot in slots if slot not in arms]
    at = slots.index(after) + 1
    slots[at:at] = arms


def _bring_arms_forward(keys: list[tuple[float, str]], slots: list[str]) -> list[Document]:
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


def add_gestures(skeleton: Document, unit: float, book: dict[str, Gesture] = BOOK) -> list[str]:
    bones = {bone["name"]: bone for bone in skeleton["bones"]}
    if "head_aim" not in bones:
        return []
    for name in ("sleeve_r1", "sleeve_r2", "sleeve_l1", "sleeve_l2"):
        if name in bones:
            bones[name]["inherit"] = "noScale"
    _arms_over_skirt(skeleton["slots"])
    places = dict(zip(bones, _place(skeleton["bones"]), strict=True))
    hands = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    rest = {
        side: "back" if f"back_hand_{side}" in hands.get(f"hand_{side}_shape", {}) else ""
        for side in OUTWARD
    }
    for slot in skeleton["slots"]:
        for side in filter(rest.get, OUTWARD):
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
            for side in OUTWARD
            for _, shape in gesture.get(f"shape_{side}", [])
            if shape
        }
        absent = {picture for slot, picture in wanted if picture not in hands.get(slot, {})}
        if any(picture.split("_")[0] in NEEDS_A_PICTURE for picture in absent):
            continue
        tracks = tracks_of(gesture, bones, unit, places)
        end = max(keys[-1][0] for keys in gesture.values())
        shows = {}
        for side in OUTWARD:
            shapes = {
                picture.split("_")[0]
                for picture in hands.get(f"hand_{side}_shape", {})
            }  # fmt: skip
            shows[side] = _shapes_shown(gesture, side, rest[side], shapes)
            if f"sleeve_{side}2" in bones and (
                turn := _narrow_while_turning(shows[side], rest[side], end)
            ):
                tracks.setdefault(f"sleeve_{side}2", {})["scaley"] = turn
        curves = {
            bone: {track: curve.json(track.startswith("scale")) for track, curve in some.items()}
            for bone, some in tracks.items()
        }
        clips[name] = {"bones": curves}
        for side in OUTWARD:
            if len(shows[side]) > 1:
                slots = _swap_picture(f"hand_{side}", shows[side][1:], int(not rest[side]))
                clips[name].setdefault("slots", {}).update(slots)
        if "front" in gesture:
            clips[name]["drawOrder"] = _bring_arms_forward(
                gesture["front"], [slot["name"] for slot in skeleton["slots"]]
            )
        made.append(name)
    for track, much in (("translatex", 0.45), ("translatey", 0.35)):
        hip = clips.get("sway", {}).get("bones", {}).get("hip", {})
        if track in hip:
            hip[track] = _round_loop(
                [(k.get("time", 0), much * k.get("value", 0)) for k in hip[track]]
            )
    idle = clips.get("idle", {}).get("bones", {})
    if "alive" in made and "lids_aim" in bones:
        for name in ("eye_r", "eye_l", "brow_r", "brow_l"):
            idle.pop(name, None)
        _breathe_with_alive(idle)
    for part, angle in ARMS_LOWERED_AT_REST.items():
        for key in idle.get(f"sleeve_{part}", {}).get("rotate", []):
            lower = angle * OUTWARD[part[0]]
            key["value"] = round(key.get("value", 0) + lower, 4)
            if isinstance(key.get("curve"), list):
                key["curve"][1::2] = [round(n + lower, 4) for n in key["curve"][1::2]]
    return made


def _breathe_with_alive(idle: Document) -> None:
    rows = [keys for tracks in idle.values() for keys in tracks.values()]
    end = max((keys[-1].get("time", 0) for keys in rows), default=0)
    if not end:
        return
    for key in (key for keys in rows for key in keys):
        key["time"] = round(key.get("time", 0) * BREATH_S / end, 5)
        if isinstance(key.get("curve"), list):
            key["curve"][::2] = [round(n * BREATH_S / end, 5) for n in key["curve"][::2]]


def _round_loop(points: list[Point]) -> list[Document]:
    end = points[-1][0]
    before, after = ([(t + shift, v) for t, v in points] for shift in (-end, end))
    whole = Curve(before[:-1] + points + after[1:])
    whole.keys = [key for key in whole.keys if 0 <= key[0] <= end]
    return whole.json()


def split_long_curves(clips: Document) -> None:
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
    count, out = math.ceil((end[0] - start[0]) / LONGEST_CURVE_S - 1e-6), []
    for left in range(count, 0, -1):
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
    if not has_face(skeleton):
        return []
    art = pictures(atlas, picture)
    charts = pictures(atlas, picture, "B") if SKIN in art else None
    add_depth(skeleton, art, bust, charts)
    add_mouth(skeleton, atlas, picture, sets or {})
    add_fingers(skeleton, art)
    bend_legs(skeleton, art, sets or {})
    return add_gestures(skeleton, HEIGHT_IN_THE_BOOK * standing_height(skeleton))
