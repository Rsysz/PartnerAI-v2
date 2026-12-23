"""C2 · Gives painted hands fingers that can bend and spread.

rig-c leaves each hand as one stiff piece. Fingers are the narrow parts of an open hand, so an
opening with a brush that is wider than a finger leaves the palm, and the rest are the fingers.
Those that touch each other move together.
"""

import math
from typing import cast

import cv2
import numpy as np

from .relief import Array, Mask, Mesh, Sheet, Weights
from .weights import Document, _place

FINGERS = ("finger", "knuckle")
"""Bones of the open hand, seen from the palm and from the back."""
BRUSH = 0.52
"""Of the radius of the palm. Half a finger is about a third of it."""
SMALLEST = 0.25
"""Of the palm's radius squared. Smaller pieces are corners of the palm."""
CELL = 13
ALIKE = 0.85
"""Overlap with the open hand, as when only the sleeve is another one."""


def fingers(skeleton: Document, art: dict[str, Mask]) -> None:
    """Adds the bones finger_r0, finger_r1 … in place, the thumb first. The back of the hand is
    another picture with fingers of its own, knuckle_r0, knuckle_r1 …"""
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    for side in "rl":
        slot = next((s for s in skeleton["slots"] if s["name"] == f"hand_{side}"), None)
        if slot and slot.get("attachment") in skin.get(slot["name"], {}):
            _hand(skeleton, side, FINGERS[0], slot["attachment"], skin[slot["name"]], art)
        back = f"back_hand_{side}"
        if back in (shapes := skin.get(f"hand_{side}_shape", {})):
            _hand(skeleton, side, FINGERS[1], back, shapes, art)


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
    found = _find(sheet, joint)
    if not found:
        return
    parts, ends = found
    # The bone that carries most of the hand also carries the fingers.
    holder = _carrier(Mesh(items[usual], wrist, places).weights)
    first = len(names)
    for i, (start, tip) in enumerate(ends):
        x, y = places[holder].inside(*start)
        turn = math.degrees(math.atan2(*(tip - start)[::-1])) - places[holder].degrees
        skeleton["bones"].append(
            {
                "name": f"{kind}_{side}{i}",
                "parent": names[holder],
                "x": round(x, 3),
                "y": round(y, 3),
                "rotation": round((turn + 180) % 360 - 180, 3),
                "length": round(float(math.dist(start, tip)), 1),
            }
        )
    places = _place(skeleton["bones"])
    points = sheet.points()
    for name in items:
        mesh, own = read(name)
        if not _alike(points, own):
            continue
        if items[name].get("type", "region") == "region":
            mesh.grid(CELL)
        else:
            mesh.split(CELL)
        mesh.weights = _tie(mesh, sheet, parts, ends, first)
        items[name] = mesh.json()


def _carrier(weights: list[Weights]) -> int:
    total: Weights = {}
    for some in weights:
        for bone, w in some.items():
            total[bone] = total.get(bone, 0) + w
    return max(total, key=lambda bone: total[bone])


def _alike(points: Array, other: Sheet) -> bool:
    h, w = other.solid.shape
    x, y = (np.c_[points, np.ones(len(points))] @ other.map).round().astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    both = int(other.solid[y[inside], x[inside]].sum())
    return both / max(len(points), int(other.solid.sum())) > ALIKE


def _find(sheet: Sheet, wrist: Array) -> tuple[Mask, list[tuple[Array, Array]]] | None:
    """A picture with the number of the finger at each pixel, and where each starts and ends."""
    solid = np.pad(sheet.solid, 1).astype(np.uint8)
    solid = cast(Mask, cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    radius = float(cv2.distanceTransform(solid, cv2.DIST_L2, 5).max())
    size = 2 * round(BRUSH * radius) + 1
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
        if stats[i, cv2.CC_STAT_AREA] < SMALLEST * radius**2 or not len(root):
            continue
        start, ends = root.mean(0), np.argwhere(mine)[:, ::-1]
        tip = ends[np.hypot(*(ends - start).T).argmax()]
        if math.dist(start, tip) > 0.5 * radius:
            found.append((i, world(start), world(tip)))
    if len(found) < 2:
        return None
    # The thumb starts nearest to the wrist. The others follow around the palm.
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


def _tie(
    mesh: Mesh, sheet: Sheet, parts: Mask, ends: list[tuple[Array, Array]], first: int
) -> list[Weights]:
    """Each point belongs to the nearest finger, from the knuckle on."""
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
        t = min(1.0, max(0.0, (along + 0.08) / 0.33))
        share = t * t * (3 - 2 * t)
        some = {bone: v * (1 - share) for bone, v in old.items()} | {first + int(number): share}
        out.append({bone: v for bone, v in some.items() if v > 0.004})
    return out
