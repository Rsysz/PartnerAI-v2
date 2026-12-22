"""C2 · Keep clothes and shoulders aligned during jumps.

rig-c leaves coats still and gives the base mesh a steep falloff that can fold it over.
A gentler profile moves both layers together. Removing hip pull above the apex keeps
the shoulders with the arms, while a faster falloff below keeps the hem at the waist.
"""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

Document = dict[str, Any]
Influence = tuple[int, float, float, float]
"""Bone, x and y in the space of that bone, weight."""

PROFILE = (
    (0, 1.0),
    (25, 0.92),
    (50, 0.75),
    (75, 0.55),
    (100, 0.35),
    (125, 0.18),
    (150, 0.06),
    (175, 0.0),
)
"""Distance from the nearer apex, and the share of the chest."""
APART = 203
"""Distance between the two apexes on the rig where the profile was measured."""
BELOW = 1.2
BLEND = 30
WAIST = 100


@dataclass(frozen=True)
class Placed:
    """A bone in the setup pose."""

    x: float
    y: float
    degrees: float

    def outside(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(math.radians(self.degrees)), math.sin(math.radians(self.degrees))
        return self.x + x * c - y * s, self.y + x * s + y * c

    def inside(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(math.radians(self.degrees)), math.sin(math.radians(self.degrees))
        dx, dy = x - self.x, y - self.y
        return dx * c + dy * s, dy * c - dx * s


def soften(skeleton: Document) -> list[str]:
    """Reweight a freshly compiled skeleton in place once and return the changed meshes."""
    names: list[str] = [bone["name"] for bone in skeleton["bones"]]
    if not {"chest", "boob_r", "boob_l"} <= set(names):
        return []
    placed = _place(skeleton["bones"])
    apexes = [placed[names.index(f"boob_{side}")] for side in "rl"]
    a, b = apexes
    scale = (math.hypot(a.x - b.x, a.y - b.y) or APART) / APART
    changed = []
    for skin in skeleton.get("skins", []):
        for slot, attachments in skin.get("attachments", {}).items():
            meshes = {n: v for n, mesh in attachments.items() if (v := influences(mesh))}
            used = {
                bone for vertices in meshes.values() for vertex in vertices for bone, *_ in vertex
            }
            right, left = (
                next((i for i in used if names[i].endswith(f"boob_{side}")), None) for side in "rl"
            )
            if right is None or left is None:
                continue
            chest = (right, left)
            rest = next((i for i in used if names[i].endswith("chest")), names.index("chest"))
            for name, vertices in meshes.items():
                attachments[name]["vertices"] = [
                    number
                    for vertex in vertices
                    for number in _flat(_tie(vertex, placed, apexes, chest, scale, names, rest))
                ]
                changed.append(f"{slot}/{name}")
    return changed


def influences(attachment: Document) -> list[list[Influence]] | None:
    """The bones of each vertex, or None when the attachment is not a weighted mesh."""
    data, uvs = attachment.get("vertices", []), attachment.get("uvs", [])
    if attachment.get("type") != "mesh" or len(data) == len(uvs):
        return None
    vertices, i = [], 0
    while i < len(data):
        count = int(data[i])
        end = i + 1 + 4 * count
        if count < 1 or end > len(data):
            raise ValueError("網格的骨頭權重壞了")
        vertices.append(
            [(int(data[k]), data[k + 1], data[k + 2], data[k + 3]) for k in range(i + 1, end, 4)]
        )
        i = end
    if len(vertices) != len(uvs) // 2:
        raise ValueError("網格的骨頭權重壞了")
    return vertices


def _place(bones: list[Document]) -> list[Placed]:
    """Parents come first, which the validation has checked."""
    placed: dict[str, Placed] = {}
    for bone in bones:
        if bone.get("scaleX", 1) != 1 or bone.get("scaleY", 1) != 1:
            raise ValueError(f"骨頭 {bone['name']} 有縮放，沒辦法補胸部權重")
        x, y, turn = bone.get("x", 0), bone.get("y", 0), bone.get("rotation", 0)
        if parent := bone.get("parent"):
            over = placed[parent]
            x, y = over.outside(x, y)
            turn += over.degrees
        placed[bone["name"]] = Placed(x, y, turn)
    return list(placed.values())


def _tie(
    vertex: list[Influence],
    placed: list[Placed],
    apexes: list[Placed],
    chest: tuple[int, int],
    scale: float,
    names: list[str],
    rest: int,
) -> list[Influence]:
    points = [(*placed[bone].outside(lx, ly), w) for bone, lx, ly, w in vertex]
    x = sum(px * w for px, _, w in points)
    y = sum(py * w for _, py, w in points)
    right, left = (
        math.hypot(x - a.x, (y - a.y) * (BELOW if y < a.y else 1)) / scale for a in apexes
    )
    share = _profile(min(right, left))
    nearer = 1 / (1 + math.exp((right - left) / BLEND))
    hip_fraction = min(1.0, max(0.0, (min(a.y for a in apexes) - y) / scale / WAIST))

    body = {rest: 0.0}
    for bone, _, _, weight in vertex:
        if bone not in chest:
            kept = weight * hip_fraction if names[bone].endswith("hip") else weight
            body[bone] = body.get(bone, 0.0) + kept
            body[rest] += weight - kept
    total = sum(body.values())
    if total:
        body = {bone: w / total * (1 - share) for bone, w in body.items()}
    else:
        body = {rest: 1 - share}
    body[chest[0]], body[chest[1]] = share * nearer, share * (1 - nearer)
    body = {bone: w for bone, w in body.items() if w > 0.004}
    total = sum(body.values())
    return [(bone, *placed[bone].inside(x, y), w / total) for bone, w in body.items()]


def _profile(distance: float) -> float:
    for (near, high), (far, low) in pairwise(PROFILE):
        if distance <= far:
            return high + (low - high) * (distance - near) / (far - near)
    return 0.0


def _flat(vertex: list[Influence]) -> list[float]:
    return [len(vertex), *(number for influence in vertex for number in influence)]
