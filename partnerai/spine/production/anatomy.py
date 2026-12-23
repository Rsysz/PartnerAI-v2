import json
import math
from itertools import pairwise
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..validation import Document

Joints = dict[str, tuple[float, float]]
Art = NDArray[np.uint8]
Part = tuple[int, int, Art]
Vector = NDArray[np.float64]

BUST_PHYSICS = {
    "x": 0.5, "y": 1, "inertia": 0.2, "strength": 160, "damping": 0.88, "mass": 1.5, "mix": 1,
}  # fmt: skip
SWAY_S = 6.6667
HIDES_THE_CUT = {"cap_shape": "disc", "edge": "feather"}
RIM_PIXELS = 8
TESTED_ANGLES = {
    "elbow_r": [-135, 15],
    "elbow_l": [-15, 135],
    "wrist_r": [-35, 35],
    "wrist_l": [-35, 35],
}


def layout(rig: Path) -> tuple[dict[str, Part], list[int], float]:
    parts = json.loads((rig / "parts.json").read_text(encoding="utf-8"))
    found = {}
    for part in parts["parts"]:
        with Image.open(rig / "parts" / f"{part['name']}.png") as im:
            found[part["name"]] = (part["x"], part["y"], np.array(im.convert("RGBA")))
    return found, parts["rig_size"], 1 / parts["scale_rig_per_source"]


def opaque_stretches(row: NDArray[np.bool_], least: int = 4) -> list[tuple[int, int]]:
    xs = np.flatnonzero(row)
    if not len(xs):
        return []
    cut = np.flatnonzero(np.diff(xs) > 1)
    starts, ends = np.r_[xs[0], xs[cut + 1]], np.r_[xs[cut], xs[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True) if b - a >= least]


def keypoints(rig: Path, joints: Joints) -> Document:
    _, size, back = layout(rig)
    return {
        "spec": "spine-parts-keypoints/1",
        "space": {"units": "painting-px", "origin": "top-left", "y": "down"},
        "width": round(size[0] * back),
        "height": round(size[1] * back),
        "source": "partnerai: measured on the parts",
        "people": [
            {
                "id": "a",
                "joints": {
                    name: {"state": "observed", "at": [round(x * back, 1), round(y * back, 1)]}
                    for name, (x, y) in joints.items()
                },
            }
        ],
    }


def limb_centre(solid: NDArray[np.bool_], at: Vector, along: Vector) -> tuple[Vector, float] | None:
    across = np.array([-along[1], along[0]]) / np.hypot(*along)
    steps = np.arange(-solid.shape[1], solid.shape[1] + 1)
    xs, ys = (np.round(at[i] + across[i] * steps).astype(int) for i in (0, 1))
    inside = (xs >= 0) & (xs < solid.shape[1]) & (ys >= 0) & (ys < solid.shape[0])
    on = np.zeros(len(steps), bool)
    on[inside] = solid[ys[inside], xs[inside]]
    near = [(a, b) for a, b in opaque_stretches(on) if steps[a] - 15 <= 0 <= steps[b] + 15]
    if not near:
        return None
    a, b = max(near, key=lambda run: run[1] - run[0])
    return np.array(at) + across * (steps[a] + steps[b]) / 2, (b - a) / 2


def arm_joints(rig: Path, pose: Document) -> Joints:
    found, size, _ = layout(rig)
    joints: Joints = {}
    for side in "rl":
        if f"handwear_{side}" not in found:
            continue
        x0, y0, art = found[f"handwear_{side}"]
        solid = art[..., 3] > 128
        origin = (x0, y0)
        shoulder, elbow, wrist = (
            np.array(pose["points"][f"{side}_{joint}"]) * size[0] / pose["width"] - origin
            for joint in ("shoulder", "elbow", "wrist")
        )
        long = np.hypot(*(wrist - elbow))
        lower = (wrist - elbow) / long
        bend = limb_centre(solid, elbow, (elbow - shoulder) / np.hypot(*(elbow - shoulder)) + lower)
        thin = [
            spot
            for step in range(-round(0.2 * long), 1)
            if (spot := limb_centre(solid, wrist + lower * step, lower))
        ]
        if not bend or not thin:
            continue
        slim = min(half for _, half in thin)
        elbow, wrist = bend[0], [middle for middle, half in thin if half <= 1.15 * slim][-1]
        joints |= {
            f"{side}_{joint}": tuple(at + origin)
            for joint, at in (("shoulder", shoulder), ("elbow", elbow), ("wrist", wrist))
        }
    return joints


def arm_points(pose: Document) -> dict[str, list[list[float]]]:
    return {
        f"handwear_{side}": [
            [v / pose["width"] for v in pose["points"][f"{side}_{joint}"]]
            for joint in ("shoulder", "elbow", "wrist")
        ]
        for side in "rl"
    }


def shoulder_discs(pose: Document) -> dict[str, list[tuple[float, ...]]]:
    return {
        part: [(*shoulder, math.dist(shoulder, elbow) * 0.22)]
        for part, (shoulder, elbow, _) in arm_points(pose).items()
    }


def set_up_limbs(cfg: Document, rig: Path) -> None:
    found, _, _ = layout(rig)
    depths = cfg.get("turn", {}).get("depths", {})
    depths.update(
        {ear: depths["face"] for ear in ("ear_r", "ear_l") if ear in depths and "face" in depths}
    )
    for side in "rl":
        limb = cfg.get("limbs", {}).get(f"arm_{side}")
        chain = next((b for b in cfg["bones"] if b.get("chain") == f"sleeve_{side}"), None)
        if not limb or not chain or len(chain["points"]) != 2:
            continue
        x0, y0, art = found[limb["segments"][-1]["from"]]
        elbow, wrist = np.array(chain["points"][1], float), np.array(chain["tip"], float)
        ys, xs = np.nonzero(art[..., 3] > 128)
        past = np.stack([xs + x0, ys + y0], 1) - wrist
        past = past[past @ (wrist - elbow) > 0]
        if len(past) < 30:
            continue
        middle = past.mean(0)
        tip = wrist + middle / np.hypot(*middle) * np.percentile(
            np.hypot(past[:, 0], past[:, 1]), 99
        )
        chain["points"].append(chain["tip"])
        chain["tip"] = [round(float(v), 1) for v in tip]
        limb["segments"].append(
            {
                "part": f"hand_{side}",
                "from": limb["segments"][-1]["from"],
                "bone": f"sleeve_{side}2",
                "joint": "wrist",
            }
        )
        cfg["regions"][f"hand_{side}"] = f"sleeve_{side}2"
        if f"forearm_{side}" in depths:
            depths[f"hand_{side}"] = depths[f"forearm_{side}"]
        for track in cfg["motion"]["tracks"]:
            if track.get("chain") == f"sleeve_{side}":
                track["amps"] = [0.2, 0.6, 1.2] if side == "r" else [-0.2, -0.6, -1.2]
    for limb in cfg.get("limbs", {}).values():
        shin, foot = limb["segments"][-2:]
        if foot.get("joint") == "ankle":
            limb["layout"] = {"parts": [foot["part"]], "after": {"part": shin["part"]}}
        for segment in limb["segments"][1:]:
            segment.update(HIDES_THE_CUT)
            swing = TESTED_ANGLES.get(f"{segment['joint']}_{segment['part'][-1]}")
            if swing:
                segment["range"] = swing


def joint_outlines(cfg: Document, rig: Path, out: Path) -> None:
    found, _, _ = layout(rig)
    places = {
        f"{b['chain']}{i}": pair
        for b in cfg["bones"]
        if "chain" in b
        for i, pair in enumerate(pairwise([*b["points"], b["tip"]]))
    }
    out.mkdir(exist_ok=True)
    for limb in cfg.get("limbs", {}).values():
        for before, segment in pairwise(limb["segments"]):
            segment.pop("cap", None)
            if segment["joint"] == "ankle" or segment["from"] not in found:
                continue
            (at, end), start = places[segment["bone"]], places[before["bone"]][0]
            ring = _joint_outline(found[segment["from"]], start, at, end)
            if ring is not None:
                Image.fromarray(ring).save(out / f"{segment['part']}.png")
                segment["cap"] = f"{out.name}/{segment['part']}.png"


def _joint_outline(part: Part, start: list[float], at: list[float], end: list[float]) -> Art | None:
    x0, y0, art = part
    axis = sum(
        (np.subtract(b, a) / np.hypot(*np.subtract(b, a)) for a, b in ((start, at), (at, end))),
        np.zeros(2),
    )
    axis /= np.hypot(*axis)

    def seat(ys: NDArray[np.intp], xs: NDArray[np.intp]) -> tuple[Vector, Vector]:
        dx, dy = xs + x0 + 0.5 - at[0], ys + y0 + 0.5 - at[1]
        return dx * axis[0] + dy * axis[1], dy * axis[0] - dx * axis[1]

    along, side = seat(*np.nonzero(art[..., 3] > 8))
    line = np.sort(side[np.abs(along) <= 0.5])
    if not len(line) or np.abs(line).min() > 1:
        return None
    middle, breaks = int(np.abs(line).argmin()), np.flatnonzero(np.diff(line) > 1.5)
    low = line[max([0, *(breaks[breaks < middle] + 1)])]
    high = line[min([len(line) - 1, *breaks[breaks >= middle]])]
    radius = round(float(min(high + 0.5, 0.5 - low)), 3)
    left, top = (int(np.ceil(v - radius - 0.5)) for v in at)
    right, bottom = (int(np.floor(v + radius - 0.5)) for v in at)
    ys, xs = np.mgrid[top - y0 : bottom - y0 + 1, left - x0 : right - x0 + 1]
    inside = (ys >= 0) & (ys < art.shape[0]) & (xs >= 0) & (xs < art.shape[1])
    own = np.where(
        inside[..., None], art[ys.clip(0, art.shape[0] - 1), xs.clip(0, art.shape[1] - 1)], 0
    ).astype(np.float32)

    solid = cv2.copyMakeBorder(
        (art[..., 3] > 128).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT
    )
    deep = cv2.distanceTransform(solid, cv2.DIST_L2, 5)[1:-1, 1:-1]
    along, side = seat(*np.indices(deep.shape))
    edge = []
    for close in (np.abs(side - low) < 2.5 * RIM_PIXELS, np.abs(side - high) < 2.5 * RIM_PIXELS):
        near = close & (np.abs(along) < 2 * RIM_PIXELS)
        layers = [
            art[near & (deep > step + 0.5) & (deep <= step + 1.5)] for step in range(RIM_PIXELS)
        ]
        edge.append(
            None
            if any(len(some) < 3 for some in layers)
            else np.array([np.median(some, axis=0) for some in layers], np.float32)
        )
    if edge[0] is None or edge[1] is None:
        return None
    along, side = seat(ys, xs)
    depth = radius - np.hypot(along, side)
    turn = np.clip(side / radius / 2 + 0.5, 0, 1)[..., None]
    first, second = (
        np.stack([np.interp(depth, np.arange(RIM_PIXELS) + 0.5, some[:, c]) for c in range(4)], -1)
        for some in (edge[0], edge[1])
    )
    drawn = first * (1 - turn) + second * turn
    fade = np.clip(2 - 2 * depth / RIM_PIXELS, 0, 1)[..., None]
    mask = (depth >= 0) & (depth < RIM_PIXELS) & (along <= 0) & (own[..., 3] > 0)
    rgb = own[..., :3] * (1 - fade) + drawn[..., :3] * fade
    alpha = np.minimum(np.minimum(own, drawn)[..., 3:], 254)
    ring = np.where(mask[..., None], np.concatenate([rgb, alpha], -1), 0)
    if (ring[..., 3] > 0).any():
        return np.round(ring).astype(np.uint8)
    return None


def leg_joints(rig: Path, waist: float, pose: Document) -> Joints:
    found, size, _ = layout(rig)
    if "legwear" not in found:
        return {}
    x0, y0, art = found["legwear"]
    solid = art[..., 3] > 128
    rows = [y for y in range(solid.shape[0]) if solid[y].any()]
    top, bottom = rows[0], rows[-1]
    ankle = bottom - 5
    if "shoes" in found:
        ankle = min(ankle, found["shoes"][1] - y0)
    hip = top + round(0.07 * (bottom - top))
    knee_y = min(
        max(pose["points"]["r_knee"][1] * size[0] / pose["width"] - y0, hip + 5), ankle - 5
    )

    def middle(y: int) -> list[float] | None:
        pieces = opaque_stretches(solid[y])
        return [(a + b) / 2 + x0 for a, b in pieces] if len(pieces) == 2 else None

    at = {y: middle(y) for y in (hip, round(knee_y), ankle)}
    if None in at.values():
        return {}
    joints: Joints = {}
    for side, i in (("r", 0), ("l", 1)):
        heights = (
            ("hip", hip, min(waist, hip + y0)),
            ("knee", round(knee_y), knee_y + y0),
            ("ankle", ankle, ankle + y0),
        )
        joints |= {f"{side}_{name}": (cast(list[float], at[row])[i], y) for name, row, y in heights}
    return joints


def bust_points(rig: Path, pose: Document) -> Document | None:
    found, rig_size, _ = layout(rig)
    if "topwear" not in found:
        return None
    x0, y0, art = found["topwear"]
    solid = art[..., 3] > 128
    rows = [y for y in range(solid.shape[0]) if solid[y].any()]
    if len(rows) < 20:
        return None

    def width(y: int) -> int:
        pieces = opaque_stretches(solid[y])
        return pieces[-1][1] - pieces[0][0] if pieces else 0

    shoulder, hip = (
        pose["points"][name][1] * rig_size[0] / pose["width"] - y0
        for name in ("r_shoulder", "r_hip")
    )
    upper = [y for y in rows if 0.08 < (y - shoulder) / (hip - shoulder) < 0.45]
    if not upper:
        return None
    widest = max(width(y) for y in upper)
    near = [y for y in upper if width(y) >= widest * 0.95]
    best = near[len(near) // 2]
    waist = min(w for y in rows if y >= best and (w := width(y)) > 0.5 * width(best))
    ratio = width(best) / max(1, waist)
    size = max(0.0, min(1.0, (ratio - 1.05) / 0.55))
    pieces = opaque_stretches(solid[best])
    left, right = pieces[0][0], pieces[-1][1]
    mid, half = (left + right) / 2, (right - left) / 2
    return {
        "apex_r": [round(x0 + mid - half / 2), y0 + best],
        "apex_l": [round(x0 + mid + half / 2), y0 + best],
        "size": round(size, 3),
        "radius": round(half * (0.55 + 0.45 * size)),
        "physics": {
            "x": 0.5,
            "y": 1,
            "inertia": round(0.15 + 0.2 * size, 3),
            "strength": round(200 - 70 * size),
            "damping": round(0.92 - 0.08 * size, 3),
            "mass": round(1 + size, 3),
            "mix": 1,
        },
    }


def set_up_body(cfg: Document, where: Path, pose: Document, bust: Document | None = None) -> None:
    bones = {b.get("name") or b.get("chain"): b for b in cfg["bones"]}
    cfg.setdefault("constraints", [])
    names = {c["name"] for c in cfg["constraints"]}
    if "leg_r" in bones and "leg_l" in bones:
        roots = leg_joints(where / "work/rig", float("inf"), pose)
        for side in ("r", "l"):
            leg, target = bones[f"leg_{side}"], f"ankle_{side}_ik"
            if roots:
                leg["points"][0] = [round(v, 1) for v in roots[f"{side}_hip"]]
            points = *leg["points"], leg["tip"]
            (hx, hy), (kx, ky), (ax, ay) = points
            if target not in bones:
                cfg["bones"].append({"name": target, "parent": "root", "at": leg["tip"]})
            if f"leg_{side}_ik" not in names:
                cfg["constraints"].append(
                    {
                        "type": "ik",
                        "name": f"leg_{side}_ik",
                        "bones": [f"leg_{side}0", f"leg_{side}1"],
                        "target": target,
                        "bendPositive": kx < hx + (ax - hx) * (ky - hy) / (ay - hy),
                    }
                )
        height = bones["leg_r"]["tip"][1] - bones["leg_r"]["points"][0][1]
        (where / "sway.json").write_text(
            json.dumps(_weight_shift(height), indent=1), encoding="utf-8"
        )
        cfg["motion"]["animations_from"] = "sway.json"
    physics = (bust or {}).get("physics") or BUST_PHYSICS
    for side in ("r", "l"):
        bone = bones.get(f"boob_{side}")
        if bone and bust:
            scale = json.loads((where / "work/rig/parts.json").read_text(encoding="utf-8"))[
                "scale_rig_per_source"
            ]
            want = bust["radius"] * scale
            if "length" in bone:
                bone["length"] = max(bone["length"], round(want, 1))
            elif "tip" in bone and "at" in bone:
                dx, dy = bone["tip"][0] - bone["at"][0], bone["tip"][1] - bone["at"][1]
                now = (dx * dx + dy * dy) ** 0.5 or 1
                if want > now:
                    bone["tip"] = [
                        round(bone["at"][0] + dx / now * want, 1),
                        round(bone["at"][1] + dy / now * want, 1),
                    ]
        if bone and f"boob_{side}_phys" not in names:
            cfg["constraints"].append(
                {"type": "physics", "name": f"boob_{side}_phys", "bone": f"boob_{side}", **physics}
            )


def _weight_shift(height: float) -> Document:
    shift, sink = round(height * 0.003, 2), round(height * 0.003, 2)
    quarter = SWAY_S / 4
    times = (0, quarter, 2 * quarter, 3 * quarter, SWAY_S)
    tracks = [
        {
            "bone": "hip",
            "property": prop,
            "keys": [{"t": t, "v": [v]} for t, v in zip(times, values, strict=True)],
        }
        for prop, values in (
            ("translatex", (0, shift, 0, -shift, 0)),
            ("translatey", (0, -sink, 0, -sink, 0)),
        )
    ]
    return {
        "spec": "rigc-motion/1",
        "animations": {"sway": {"duration": SWAY_S, "loop": True, "tracks": tracks}},
    }
