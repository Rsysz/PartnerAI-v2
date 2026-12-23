import math
from itertools import pairwise
from typing import cast

import cv2
import numpy as np

from .mesh import Array, Mask, Mesh, Sheet, Weights
from .weights import Document, _place

FINGER_BONES = ("finger", "knuckle")
BRUSH_PER_PALM = 0.52
SMALLEST_FINGER = 0.25
MESH_CELL = 10
JOINTS = 0.0, 0.42, 0.72
JOINT_BENDS_OVER = 0.24
SAME_HAND_OVERLAP = 0.85


def add_fingers(skeleton: Document, art: dict[str, Mask]) -> None:
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    for side in "rl":
        slot = next((s for s in skeleton["slots"] if s["name"] == f"hand_{side}"), None)
        if slot and slot.get("attachment") in skin.get(slot["name"], {}):
            _hand(skeleton, side, FINGER_BONES[0], slot["attachment"], skin[slot["name"]], art)
        back = f"back_hand_{side}"
        if back in (shapes := skin.get(f"hand_{side}_shape", {})):
            _hand(skeleton, side, FINGER_BONES[1], back, shapes, art)


def _hand(
    skeleton: Document,
    side: str,
    kind: str,
    usual: str,
    items: dict[str, Document],
    art: dict[str, Mask],
) -> None:
    names = [bone["name"] for bone in skeleton["bones"]]
    places = _place(skeleton["bones"])
    wrist = names.index(f"sleeve_{side}2")

    def read(name: str) -> tuple[Mesh, Sheet]:
        mesh = Mesh(items[name], wrist, places)
        return mesh, Sheet(art[items[name].get("path", name)], mesh)

    _, sheet = read(usual)
    joint = np.array([places[wrist].x, places[wrist].y])
    found = _find_fingers(sheet, joint)
    if not found:
        return
    parts, ends = found
    holder = _carrier(Mesh(items[usual], wrist, places).weights)
    first = len(names)
    for i, (start, tip) in enumerate(ends):
        x, y = places[holder].inside(*start)
        turn = math.degrees(math.atan2(*(tip - start)[::-1])) - places[holder].degrees
        long = float(math.dist(start, tip))
        lengths = [round(long * (b - a), 1) for a, b in pairwise([*JOINTS, 1.0])]
        skeleton["bones"].append(
            {
                "name": f"{kind}_{side}{i}",
                "parent": names[holder],
                "x": round(x, 3),
                "y": round(y, 3),
                "rotation": round((turn + 180) % 360 - 180, 3),
                "length": lengths[0],
            }
        )
        for joint_number in range(1, len(JOINTS)):
            skeleton["bones"].append(
                {
                    "name": f"{kind}_{side}{i}_{joint_number}",
                    "parent": skeleton["bones"][-1]["name"],
                    "x": lengths[joint_number - 1],
                    "length": lengths[joint_number],
                }
            )
    places = _place(skeleton["bones"])
    points = sheet.opaque_points()
    for name in items:
        mesh, own = read(name)
        if not _is_same_hand(points, own):
            continue
        if items[name].get("type", "region") == "region":
            mesh.grid(MESH_CELL)
        else:
            mesh.bisect_long_edges(MESH_CELL)
        mesh.weights = _tie_to_fingers(mesh, sheet, parts, ends, first)
        items[name] = mesh.json()


def _carrier(weights: list[Weights]) -> int:
    total: Weights = {}
    for some in weights:
        for bone, w in some.items():
            total[bone] = total.get(bone, 0) + w
    return max(total, key=lambda bone: total[bone])


def _is_same_hand(points: Array, other: Sheet) -> bool:
    h, w = other.solid.shape
    x, y = (np.c_[points, np.ones(len(points))] @ other.map).round().astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    both = int(other.solid[y[inside], x[inside]].sum())
    return both / max(len(points), int(other.solid.sum())) > SAME_HAND_OVERLAP


def _find_fingers(sheet: Sheet, wrist: Array) -> tuple[Mask, list[tuple[Array, Array]]] | None:
    solid = np.pad(sheet.solid, 1).astype(np.uint8)
    solid = cast(Mask, cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    radius = float(cv2.distanceTransform(solid, cv2.DIST_L2, 5).max())
    size = 2 * round(BRUSH_PER_PALM * radius) + 1
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    palm = cast(Mask, cv2.morphologyEx(solid, cv2.MORPH_OPEN, brush))
    count, label, stats, _ = cv2.connectedComponentsWithStats(solid & (1 - palm), connectivity=4)
    near_palm = cv2.dilate(palm, np.ones((5, 5), np.uint8))
    centre = np.argwhere(palm)[:, ::-1].mean(0)

    def world(pixel: Array) -> Array:
        return cast(Array, np.array([*(pixel - 1), 1.0]) @ sheet.back)

    found = []
    for i in range(1, count):
        mine = label == i
        root = np.argwhere(mine & (near_palm > 0))[:, ::-1]
        if stats[i, cv2.CC_STAT_AREA] < SMALLEST_FINGER * radius**2 or not len(root):
            continue
        start, ends = root.mean(0), np.argwhere(mine)[:, ::-1]
        tip = ends[np.hypot(*(ends - start).T).argmax()]
        if math.dist(start, tip) > 0.5 * radius:
            found.append((i, world(start), world(tip)))
    if len(found) < 2:
        return None
    middle = world(centre)
    thumb = min(found, key=lambda f: math.dist(f[1], wrist))
    around = math.atan2(*(thumb[1] - middle)[::-1])

    def order(f: tuple[int, Array, Array]) -> float:
        turn = math.atan2(*(f[1] - middle)[::-1]) - around
        return abs((turn + math.pi) % math.tau - math.pi)

    found.sort(key=order)
    parts = np.zeros(label.shape, np.uint8)
    for number, (i, *_) in enumerate(found, 1):
        parts[label == i] = number
    return parts[1:-1, 1:-1], [(start, tip) for _, start, tip in found]


def _eased(part: float) -> float:
    t = min(1.0, max(0.0, part))
    return t * t * (3 - 2 * t)


def _tie_to_fingers(
    mesh: Mesh, sheet: Sheet, parts: Mask, ends: list[tuple[Array, Array]], first: int
) -> list[Weights]:
    far = np.stack(
        [
            cv2.distanceTransform((parts != i).astype(np.uint8), cv2.DIST_L2, 5)
            for i in range(1, len(ends) + 1)
        ]
    )
    h, w = parts.shape
    x, y = (np.c_[mesh.at, np.ones(len(mesh.at))] @ sheet.map).round().astype(int).T
    mine = far[:, y.clip(0, h - 1), x.clip(0, w - 1)].argmin(0)
    out = []
    for at, old, number in zip(mesh.at, mesh.weights, mine, strict=True):
        start, tip = ends[number]
        along = float((at - start) @ (tip - start) / ((tip - start) @ (tip - start)))
        share = _eased((along + 0.08) / 0.33)
        some = {bone: v * (1 - share) for bone, v in old.items()}
        bone = first + int(number) * len(JOINTS)
        for i, beyond in enumerate([*JOINTS[1:], math.inf]):
            farther = _eased((along - beyond) / JOINT_BENDS_OVER + 0.5)
            some[bone + i] = share * (1 - farther)
            share *= farther
        out.append({bone: v for bone, v in some.items() if v > 0.004})
    return out
