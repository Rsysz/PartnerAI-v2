import math
from collections.abc import Callable
from functools import partial
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .closeup import DEPTH_SLOT, SIDE_HAIR
from .eyes import Eye
from .hair import ROOTS_GO_FARTHER_BY, Root, hang_hair
from .head import Face, ease
from .mesh import Array, Mask, Mesh, Sheet, Weights, turning, xy
from .shape import HAIR, SKIN, Frame, Shape
from .weights import Document, Placed, _place

Profile = NDArray[np.float32]
Part = tuple[str, str]
Motion = Callable[[Array, Array, float], tuple[Array, Array]]

FULL_TRAVEL = {
    "head_x": (-24, 24),
    "head_y": (-14, 14),
    "body_x": (-20, 20),
    "body_y": (-9, 42),
    "shoulder_r_y": (-1, 1),
    "shoulder_l_y": (-1, 1),
    "gaze_x": (-0.055, 0.055),
    "gaze_y": (-0.03, 0.03),
    "lids": (0, 1),
}
AIM_DISTANCE = 100
KEYS_PER_TURN = 8
HEAD_CELL = 16
FACE_CELL = 12
LONGEST_BODY_EDGE = 45
EYE_CELL = 3
DEPTH_BEND = 2
CAMERA_DISTANCE = 8000
SKULL_AHEAD_OF_NECK = 0.8
WAIST_BENDS_OVER_HIP_TO_CHEST = 1.3
HEAD_PARTS = (
    "hair_back", "ear", "face", "eyewhite", "mouth", "iris", "lash", "brow", "hair_front", "shine",
    "headwear", "earwear",
)  # fmt: skip
TORSO_PARTS = ("neck", "topwear", "bottomwear", "upperarm")
EYE_PARTS = ("eyewhite", "iris", "lash")
SKIN_PARTS = ("mouth", "brow", "ear")
LEAN_AT_FULL_TURN = -1.45
SIDE_HAIR_SHOWS_FULLY_AT = 10
LIDS_FOLLOW_THE_LOOK_DOWN = 0.25
SHOULDER_RISES_BY, SHOULDER_SINKS_BY = 32, 13


class Body:
    def __init__(
        self, hip: Array, chest: Array, apexes: list[Array], radius: float, outline: Array
    ) -> None:
        self.hip, self.chest, self.apexes, self.radius = hip, chest, apexes, radius
        self.rows, self.half = self.half_width(outline)

    def half_width(self, at: Array) -> tuple[int, Profile]:
        low, high = int(at[:, 1].min()), int(at[:, 1].max()) + 1
        half = np.zeros(high - low, np.float32)
        np.maximum.at(
            half,
            (at[:, 1] - low).astype(int).clip(0, len(half) - 1),
            np.abs(at[:, 0] - self.hip[0]),
        )
        smooth = cv2.GaussianBlur(
            cv2.erode(cv2.dilate(half[:, None], np.ones((41, 1))), np.ones((41, 1))),
            (1, 0),
            14,
            sigmaY=14,
            borderType=cv2.BORDER_REPLICATE,
        )
        return low, np.maximum(cast(Profile, smooth)[:, 0], 20)

    def depth(self, at: Array, rows: int, half: Profile, lift: float = 0.0) -> Array:
        def wide(low: int, some: Profile) -> Array:
            return np.interp(at[:, 1], low + np.arange(len(some)), some)

        side: Array = np.clip(np.abs(at[:, 0] - self.hip[0]) / wide(rows, half), 0, 1)
        deep = 0.6 * wide(self.rows, self.half) * (1 - side**2)
        for apex in self.apexes:
            far = ((at - apex) ** 2).sum(1) / (0.75 * self.radius) ** 2
            deep = deep + 0.35 * self.radius * np.exp(-far)
        return deep + lift * (1 - side**4)

    def twist(self, at: Array, z: Array, yaw: float) -> tuple[Array, Array]:
        rise = np.clip((at[:, 1] - self.hip[1]) / (self.chest[1] - self.hip[1]), 0, 1)
        turn = np.radians(yaw) * (0.3 + 0.7 * rise * rise * (3 - 2 * rise))
        move = np.zeros_like(at)
        side = at[:, 0] - self.hip[0]
        move[:, 0] = z * np.sin(turn) + 0.6 * side * (np.cos(turn) - 1)
        return move, 1 - side * np.sin(turn) / 2000

    def bend(self, at: Array, z: Array, pitch: float) -> tuple[Array, Array]:
        soft = WAIST_BENDS_OVER_HIP_TO_CHEST * (self.chest[1] - self.hip[1])
        a = math.radians(pitch) or 1e-6
        s = np.maximum(at[:, 1] - self.hip[1], 0)
        k = np.minimum(s, soft)
        angle = a * k / soft
        up = soft / a * np.sin(angle) + (s - k) * math.cos(a)
        out = soft / a * (1 - np.cos(angle)) + (s - k) * math.sin(a)
        up, out = up - z * np.sin(angle), out + z * (np.cos(angle) - 1)
        grow = CAMERA_DISTANCE / (CAMERA_DISTANCE - out)
        move = np.zeros_like(at)
        move[:, 0] = (at[:, 0] - self.hip[0]) * (grow - 1)
        move[:, 1] = up * grow - s
        return move, grow


class Shoulder:
    def __init__(self, neck: Array, joint: Array, waist: Array) -> None:
        self.joint, self.waist = joint, waist
        self.root = 0.9 * neck[0] + 0.1 * joint[0]
        self.reach = joint[0] - self.root

    def sink(self, at: Array, z: Array, much: float) -> tuple[Array, Array]:
        angle = -math.radians(much * (SHOULDER_SINKS_BY if much > 0 else SHOULDER_RISES_BY))
        wide, high = abs(self.reach), self.joint[1]
        chest = ease((at[:, 1] - high + 1.6 * wide) / (1.5 * wide))
        belly = ease((at[:, 1] - self.waist[1]) / (high - self.waist[1]))
        share = np.clip((at[:, 0] - self.root) / self.reach, 0, 1) ** 1.5
        share = share * (0.8 * chest + 0.2 * belly)
        way = np.array([self.reach * (math.cos(angle) - 1), wide * math.sin(angle)])
        return share[:, None] * way, np.ones(len(at))


def _angles(name: str) -> list[tuple[float, float]]:
    low, high = FULL_TRAVEL[name]
    half = KEYS_PER_TURN // 2
    return [
        (round(0.5 + 0.5 * k / half, 4), (high if k > 0 else -low) * k / half)
        for k in range(-half, half + 1)
    ]


def _family(slot: str, names: tuple[str, ...]) -> str | None:
    return next(
        (
            name
            for name in names
            if slot == name or slot.startswith(f"{name}_") or slot.endswith(f"_{name}")
        ),
        None,
    )


def _meshes(
    skin: Document,
    slots: dict[str, Document],
    index: dict[str, int],
    places: list[Placed],
    art: dict[str, Mask],
) -> tuple[dict[Part, Mesh], dict[Part, Sheet]]:
    meshes: dict[Part, Mesh] = {}
    sheets: dict[Part, Sheet] = {}
    for slot, some in skin.items():
        head, torso = _family(slot, HEAD_PARTS), _family(slot, TORSO_PARTS)
        if not head and not torso:
            continue
        for name, item in some.items():
            mesh = meshes[slot, name] = Mesh(item, index[slots[slot]["bone"]], places)
            sheets[slot, name] = Sheet(art[item.get("path", name)], mesh)
    return meshes, sheets


def _refine_meshes(
    meshes: dict[Part, Mesh], face: Face, shape: Shape, eyes: dict[Part, Eye]
) -> dict[Part, Array]:
    creases = {}
    for (slot, name), mesh in meshes.items():
        head, eye = _family(slot, HEAD_PARTS), eyes.get((slot, name))
        if mesh.item.get("type", "region") != "region":
            mesh.bisect_long_edges(HEAD_CELL if head else LONGEST_BODY_EDGE)
        elif head == "face":
            mesh.follow_face(face, FACE_CELL)
        elif head in ("hair_front", "hair_back"):
            mesh.follow_hair(face, FACE_CELL)
        elif head == "lash" and eye:
            creases[slot, name] = eye.lay_lash_mesh(mesh)
        else:
            mesh.grid(
                EYE_CELL
                if head in EYE_PARTS
                else FACE_CELL
                if head in SKIN_PARTS
                else HEAD_CELL
                if head
                else LONGEST_BODY_EDGE
            )
        if head in ("face", "hair_front"):
            mesh.bisect_long_edges(math.inf, partial(_depth_bends, shape, head))
    return creases


def _depth_bends(shape: Shape, family: str, a: Array, b: Array) -> NDArray[np.bool_]:
    ends, middle = (shape.depth(family, *shape.frame.seat(at)) for at in (np.r_[a, b], (a + b) / 2))
    return np.asarray(np.abs(ends.reshape(2, -1).mean(0) - middle) > DEPTH_BEND)


def has_face(skeleton: Document) -> bool:
    names = {bone["name"] for bone in skeleton["bones"]}
    slots = {slot["name"] for slot in skeleton.get("slots", [])}
    return {"head", "chest", "hip", "eye_r", "eye_l"} <= names and {"face", "topwear"} <= slots


def add_depth(
    skeleton: Document,
    art: dict[str, Mask],
    bust: Document | None = None,
    charts: dict[str, Mask] | None = None,
) -> None:
    names = [bone["name"] for bone in skeleton["bones"]]
    index = {name: i for i, name in enumerate(names)}
    slots = {slot["name"]: slot for slot in skeleton.get("slots", [])}
    places = _place(skeleton["bones"])
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    meshes, sheets = _meshes(skin, slots, index, places, art)

    def base(slot: str) -> Part:
        return slot, slots[slot]["attachment"]

    drawn = [
        sheets[base(slot)].opaque_points() for slot in ("hair_front", "hair_back") if slot in slots
    ]
    face = Face(
        [np.array(xy(places[index[f"eye_{side}"]])) for side in "rl"],
        sheets[base("face")].opaque_points(),
        np.concatenate(drawn) if drawn else None,
    )
    shape = Shape.without_measurement(face)
    if charts:
        square = Mesh(skin[DEPTH_SLOT][SKIN], index[slots[DEPTH_SLOT]["bone"]], places)
        shape = Shape.measured(face, charts[SKIN], charts[HAIR], Frame.around(square.at))
    eyes = _eye_of_each_picture(shape.frame, sheets)
    creases = _refine_meshes(meshes, face, shape, eyes)
    hair = hang_hair(skeleton, meshes, places, face)
    outline = np.concatenate(
        [sheets[base(slot)].opaque_points() for slot in ("topwear", "bottomwear") if slot in slots]
    )
    hip, chest = (np.array(xy(places[index[name]])) for name in ("hip", "chest"))
    apexes = [np.array(xy(places[index[name]])) for name in ("boob_r", "boob_l") if name in index]
    body = Body(hip, chest, apexes, (bust or {}).get("radius", 0) or 1, outline)

    bends: dict[str, Motion] = {"body_x": body.twist, "body_y": body.bend}
    bends |= {
        f"shoulder_{side}_y": Shoulder(chest, np.array(xy(places[index[joint]])), hip).sink
        for side in "rl"
        if (joint := f"sleeve_{side}0") in index
    }

    _ears_behind_face(skeleton["slots"])
    joints = Joints(skeleton["bones"], places, {"head": SKULL_AHEAD_OF_NECK * face.wide})
    order = list(slots)
    clips: dict[str, Document] = {
        name: {"bones": {}, "attachments": {"default": {}}} for name in FULL_TRAVEL
    }

    def carried(root: Root, clip: str, angle: float) -> Array:
        x, y = shape.frame.seat(root.at[None])
        more = ROOTS_GO_FARTHER_BY * math.sin(math.radians(angle)) if clip == "head_x" else 0
        way: Array = shape.move(root.slot, x, y, *_yaw_and_pitch(clip, angle))[0]
        return way + more * face.wide * face.axis

    def turned(
        clip: str, family: str, seat: tuple[Array, Array], held: dict[str, Array], angle: float
    ) -> Array:
        way = shape.move(family, *seat, *_yaw_and_pitch(clip, angle))
        for root, share in held.items():
            way = way - share[:, None] * carried(hair.roots[root], clip, angle)
        return way

    for (slot, name), mesh in meshes.items():
        family = _family(slot, HEAD_PARTS) or ("neck" if slot == "neck" else None)
        moves: dict[str, Callable[[float], Array]] = {}
        if family:
            x, y = shape.frame.seat(mesh.at)
            if family == "earwear":
                x, y = (np.full(len(x), some[mesh.at[:, 1].argmax()]) for some in (x, y))
            z = shape.depth(family, x, y)
            held = hair.held.get((slot, name), {})
            for clip in ("head_x", "head_y"):
                moves[clip] = partial(turned, clip, family, (x, y), held)
        if family is None or family == "neck":
            sides = body.half_width(sheets[slot, name].opaque_points())
            lift = 8.0 * (order.index(slot) > order.index("topwear"))
            z = body.depth(mesh.at, *sides, lift=lift)
            much: float | Array = 1
            if _family(slot, ("upperarm",)):
                z, much = (
                    np.zeros(len(z)),
                    _shoulder_blend(mesh.at, np.array(xy(places[mesh.bone]))),
                )
            share = joints.weights_of(mesh.weights)
            for clip, way in bends.items():
                moves[clip] = partial(_without_bone_motion, way, mesh.at, z, joints, share, much)
            z = z + 0.6 * mesh.at[:, 1]
        mesh.draw_near_last(z)
        skin[slot][name] = mesh.json()
        closing = _closing(eyes.get((slot, name)), mesh.at, creases.get((slot, name)))
        for clip, move in moves.items():
            _deform_track(
                clips[clip], mesh, slot, name, [(time, move(at)) for time, at in _angles(clip)]
            )
        if closing:
            steps = [
                (k / KEYS_PER_TURN, closing(k / KEYS_PER_TURN)) for k in range(KEYS_PER_TURN + 1)
            ]
            _deform_track(clips["lids"], mesh, slot, name, steps)
        if family == "iris":
            for clip, along in (("gaze_x", face.axis), ("gaze_y", face.down)):
                steps = [
                    (time, np.tile(along * far * face.wide, (len(z), 1)))
                    for time, far in _angles(clip)
                ]
                _deform_track(clips[clip], mesh, slot, name, steps)

    for clip, way in bends.items():
        clips[clip]["bones"] = joints.keys(clip, way)
    lean = [
        {"time": time, "value": round(LEAN_AT_FULL_TURN * angle / FULL_TRAVEL["head_x"][1], 3)}
        for time, angle in _angles("head_x")
    ]
    clips["head_x"]["bones"]["head"] = {"rotate": lean}
    clips["head_x"]["slots"] = {
        slot: {"alpha": _shown_while_near(way)} for slot, way in SIDE_HAIR.items() if slot in slots
    }
    if clips["lids"]["attachments"]["default"]:
        clips["head_y"]["bones"][_control_of("lids")[0]] = {
            "translatey": [
                {},
                {"time": 0.5},
                {"time": 1, "value": -AIM_DISTANCE * LIDS_FOLLOW_THE_LOOK_DOWN},
            ]
        }
    for bone, root in hair.roots.items():
        for clip in ("head_x", "head_y"):
            ways = [
                (time, carried(root, clip, angle) @ turning(root.turned))
                for time, angle in _angles(clip)
            ]
            clips[clip]["bones"][bone] = {
                "translate": [
                    {"time": time, "x": round(float(x), 3), "y": round(float(y), 3)}
                    for time, (x, y) in ways
                ]
            }
    _add_sliders(skeleton, names[0], clips)


def _yaw_and_pitch(clip: str, angle: float) -> tuple[float, float]:
    return (angle, 0.0) if clip == "head_x" else (0.0, -angle)


def _shown_while_near(way: int) -> list[Document]:
    shown = SIDE_HAIR_SHOWS_FULLY_AT / (FULL_TRAVEL["head_x"][1] - FULL_TRAVEL["head_x"][0])
    keys = [(0.5, 0), (0.5 + way * shown, 1), (0.5 + way * 0.5, 1)]
    ends = [(0.0, 0)] if way > 0 else [(1.0, 0)]
    return [{"time": round(time, 5), "value": value} for time, value in sorted(keys + ends)]


def _closing(eye: Eye | None, at: Array, crease: Array | None) -> Callable[[float], Array] | None:
    if eye is None:
        return None
    if crease is None:
        return partial(eye.close_eyeball, at)
    return partial(eye.close_lashes, at, crease)


def _ears_behind_face(slots: list[Document]) -> None:
    names = [slot["name"] for slot in slots]
    face = names.index("face")
    late = [s for s in slots[face:] if s["name"] in ("ear_r", "ear_l")]
    sides = {ear["name"][-1] for ear in late}
    late += [s for s in slots[face:] if s["name"] in {f"earwear_{side}" for side in sides}]
    rest = [slot for slot in slots if slot not in late]
    slots[:] = [*rest[:face], *late, *rest[face:]]


def _add_sliders(skeleton: Document, root: str, clips: dict[str, Document]) -> None:
    clips = {
        name: clip
        for name, clip in clips.items()
        if clip["bones"] or clip["attachments"]["default"]
    }
    skeleton.setdefault("animations", {}).update(clips)
    skeleton["bones"] += [
        {"name": name, "parent": root}
        for name in dict.fromkeys(_control_of(clip)[0] for clip in clips)
    ]
    skeleton["constraints"] = [
        {
            "type": "slider",
            "name": clip,
            "animation": clip,
            "additive": True,
            "bone": bone,
            "property": axis,
            "local": True,
            "to": middle,
            "scale": scale / AIM_DISTANCE,
        }
        for clip in clips
        for bone, axis, middle, scale in [_control_of(clip)]
    ] + skeleton.get("constraints", [])


def _control_of(clip: str) -> tuple[str, str, float, float]:
    if clip == "lids":
        return "lids_aim", "y", 0, -1
    return f"{clip[:-2]}_aim", clip[-1], 0.5, 0.5 if clip[-1] == "x" else -0.5


def _deform_track(
    clip: Document, mesh: Mesh, slot: str, name: str, moves: list[tuple[float, Array]]
) -> None:
    keys = []
    for time, move in moves:
        flat = np.round(mesh.local_offsets(move), 2).ravel()
        keys.append(
            {"time": time}
            | ({"vertices": [float(n) for n in flat]} if np.abs(flat).max() > 0.02 else {})
        )
    if any("vertices" in key for key in keys):
        clip["attachments"]["default"].setdefault(slot, {})[name] = {"deform": keys}


def _eye_of_each_picture(frame: Frame, sheets: dict[Part, Sheet]) -> dict[Part, Eye]:
    found = {}
    for (slot, name), white in sheets.items():
        if _family(slot, HEAD_PARTS) != "eyewhite" or white.solid.sum() < 60:
            continue
        side, mood = slot[-1], name.split("eyewhite")[0]
        lash = sheets.get((f"lash_{side}", f"{mood}lash_{side}")) or sheets.get(
            (f"lash_{side}", f"lash_{side}")
        )
        if lash:
            found[side, mood] = Eye(frame, white, lash)
    return {
        (slot, name): eye
        for slot, name in sheets
        if (family := _family(slot, HEAD_PARTS)) in EYE_PARTS
        and (eye := found.get((slot[-1], name.split(family)[0])) or found.get((slot[-1], "")))
    }


def _without_bone_motion(
    way: Motion,
    at: Array,
    z: Array,
    joints: "Joints",
    held: Array,
    much: float | Array,
    angle: float,
) -> Array:
    return (way(at, z, angle)[0] - held @ way(joints.at, joints.deep, angle)[0]) * much


def _shoulder_blend(at: Array, joint: Array) -> Array:
    x: Array = np.clip((at[:, 1] - joint[1]) / max(0.8 * (at[:, 1].max() - joint[1]), 1), 0, 1)
    return (x * x * (3 - 2 * x))[:, None]


class Joints:
    NAMES = ("chest", "neck", "head", "sleeve_r0", "sleeve_l0")

    def __init__(self, bones: list[Document], places: list[Placed], deep: dict[str, float]) -> None:
        index = {bone["name"]: i for i, bone in enumerate(bones)}
        self.names = [name for name in self.NAMES if name in index]
        self.at = np.array([xy(places[index[name]]) for name in self.names])
        self.deep = np.array([deep.get(name, 0.0) for name in self.names])
        self.holder: list[int | None] = []
        for bone in bones:
            name, above = bone["name"], bone.get("parent")
            if name in self.names:
                self.holder.append(self.names.index(name))
            else:
                self.holder.append(self.holder[index[above]] if above else None)
        parents = [index[bones[index[name]]["parent"]] for name in self.names]
        self.above, self.turned = (
            [self.holder[i] for i in parents],
            [turning(places[i].degrees) for i in parents],
        )

    def weights_of(self, weights: list[Weights]) -> Array:
        out = np.zeros((len(weights), len(self.names)))
        for i, some in enumerate(weights):
            for bone, w in some.items():
                if self.holder[bone] is not None:
                    out[i, self.holder[bone]] += w
        return out

    def keys(self, clip: str, way: Motion) -> Document:
        rows: dict[str, dict[str, list[Document]]] = {
            name: {"translate": [], "scale": []} for name in self.names
        }
        for time, angle in _angles(clip):
            move, grow = way(self.at, self.deep, angle)
            for i, name in enumerate(self.names):
                x, y = (
                    move[i] - (0 if self.above[i] is None else move[self.above[i]])
                ) @ self.turned[i]
                size = 1 if name in ("chest", "neck") else round(float(grow[i]), 4)
                rows[name]["translate"].append(
                    {"time": time, "x": round(float(x), 3), "y": round(float(y), 3)}
                )
                rows[name]["scale"].append({"time": time, "x": size, "y": size})
        moved = {
            name: {
                kind: keys
                for kind, keys in some.items()
                if any(abs(key[axis] - (kind == "scale")) > 1e-3 for key in keys for axis in "xy")
            }
            for name, some in rows.items()
        }
        return {name: some for name, some in moved.items() if some}


def standing_height(skeleton: Document) -> float:
    index = {bone["name"]: i for i, bone in enumerate(skeleton["bones"])}
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    places = _place(skeleton["bones"])
    worn = [
        (slot, skin.get(slot["name"], {}).get(slot.get("attachment"))) for slot in skeleton["slots"]
    ]
    high = [
        Mesh(item, index[slot["bone"]], places).at[:, 1]
        for slot, item in worn
        if item and item.get("type", "region") in ("region", "mesh")
    ]
    return float(max(some.max() for some in high) - min(some.min() for some in high))
