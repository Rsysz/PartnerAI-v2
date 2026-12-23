"""C2 · Hair that hangs from the head and follows it a little later.

Every lock is a short chain of bones that hangs straight down. A physics constraint pulls each link
back into place, so the tips trail behind and swing on after a turn. The roots stay with the head,
or bare skin would open up at the temples.

A turn only bends the drawing of the head, and bones would never notice. So the turn also carries
the roots along, a little farther than the head goes, and `relief.py` takes the same way back out of
the drawing.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .head import Face, ease
from .mesh import Mesh
from .weights import Document, Placed

Array = NDArray[np.float64]

LOOSE = 0.3
"""Hair beside the face hangs free from here on down, in half face widths below the eyes."""
FRINGE = -1.0
"""The same for the fringe."""
TEMPLE = (0.55, 0.9)
"""Between these the fringe passes into the hair beside the face."""
GAP = 0.6
"""Distance between two chains."""
LINK = 0.42
"""Length of a bone."""
SHORT = 0.25
"""Hair that hangs down less than this does not swing."""
DRIVE = 0.5
"""How much farther than the head a turn carries the roots, times its sine."""


@dataclass(frozen=True)
class Spring:
    """How a link returns. Gravity keeps the hair upright when the head tilts."""

    strength: float
    gravity: float
    damping: float
    inertia: float
    """The share of the way that it stays behind."""


BACK = (Spring(75, 150, 0.88, 0.5), Spring(45, 90, 0.91, 0.45), Spring(32, 70, 0.92, 0.4))
LOCK = (Spring(75, 150, 0.88, 0.3), Spring(45, 90, 0.91, 0.28), Spring(32, 70, 0.92, 0.25))
TIPS = (Spring(170, 80, 0.86, 0.2), Spring(130, 60, 0.88, 0.2))
"""From the root down. Hair beside the face must not sweep across it, and the fringe hardly moves.
In Brown Dust 2 the tips stay behind by 5 to 9 percent of the height of the face."""
FAST = 110
"""Pixels in a second. Hair does not notice what goes beyond, or it would fly when she shakes her
head."""


@dataclass(frozen=True)
class Chain:
    u: float
    top: float
    low: float
    springs: tuple[Spring, ...]

    @property
    def links(self) -> int:
        return max(1, min(4, round((self.low - self.top) / LINK)))


@dataclass(frozen=True)
class Root:
    """The first bone of a chain."""

    slot: str
    at: Array
    turned: float
    """The angle of its parent in the world."""


@dataclass
class Hair:
    """What the turn of the head has to know about the chains."""

    roots: dict[str, Root] = field(default_factory=dict)
    held: dict[tuple[str, str], dict[str, Array]] = field(default_factory=dict)
    """How much of each vertex hangs on each chain."""


def hang(
    skeleton: Document, meshes: "dict[tuple[str, str], Mesh]", places: list[Placed], face: Face
) -> Hair:
    """Adds the bones to the skeleton and to `places` and hangs the drawn hair on them."""
    hair, before = Hair(), set[int]()
    names = [bone["name"] for bone in skeleton["bones"]]
    made: list[Document] = []
    for slot in ("hair_back", "hair_front"):
        some = {part: mesh for part, mesh in meshes.items() if part[0] == slot}
        if not some:
            continue
        seats = [face.seat(mesh.at) for mesh in some.values()]
        u, v = (np.concatenate([seat[i] for seat in seats]) for i in (0, 1))
        behind = slot == "hair_back"
        sides = _chains(u, v, LOOSE, (-9, 9) if behind else None, BACK if behind else LOCK)
        above = v < LOOSE
        fringe = (
            [] if behind else _chains(u[above], v[above], FRINGE, (-TEMPLE[0], TEMPLE[0]), TIPS)
        )
        parent = _main(next(iter(some.values())))
        first = {}
        for chain in (*sides, *fringe):
            first[chain] = len(places)
            name = f"{slot}_{len(first)}"
            at = face.place(np.array([chain.u]), np.array([chain.top]))[0]
            hair.roots[f"{name}_0"] = Root(slot, at, places[parent].degrees)
            made += _bones(skeleton, places, face, chain, name, names[parent])
        for part, mesh in some.items():
            before |= {bone for weights in mesh.weights for bone in weights} - {parent}
            seat = face.seat(mesh.at)
            beside = np.maximum(
                ease((np.abs(seat[0]) - TEMPLE[0]) / (TEMPLE[1] - TEMPLE[0])), ease(seat[1] / LOOSE)
            )
            shares = _shares(sides, first, *seat, np.ones(len(beside)) if not fringe else beside)
            shares |= _shares(fringe, first, *seat, 1 - beside)
            held = np.sum(list(shares.values()), axis=0) if shares else np.zeros(len(beside))
            mesh.weights = [
                {parent: 1 - float(held[i])}
                | {bone: float(share[i]) for bone, share in shares.items() if share[i] > 1e-3}
                for i in range(len(held))
            ]
            hair.held[part] = {
                f"{slot}_{i + 1}_0": np.sum([shares[bone + k] for k in range(chain.links)], axis=0)
                for i, (chain, bone) in enumerate(first.items())
                if bone in shares
            }
    gone = {names[bone] for bone in before}
    skeleton["constraints"] = [
        rule
        for rule in skeleton.get("constraints", [])
        if rule["type"] != "physics" or rule["bone"] not in gone
    ] + made
    return hair


def _main(mesh: Mesh) -> int:
    """The bone that carries most of it."""
    total: dict[int, float] = {}
    for weights in mesh.weights:
        for bone, weight in weights.items():
            total[bone] = total.get(bone, 0) + weight
    return max(total, key=lambda bone: total[bone])


def _chains(
    u: Array, v: Array, top: float, among: tuple[float, float] | None, springs: tuple[Spring, ...]
) -> list[Chain]:
    """Evenly across the hair that hangs below `top`, or one on each side of the face."""
    if among is None:
        beside = _chains(u, v, top, (-9, -TEMPLE[1]), springs)[:1]
        return beside + _chains(u, v, top, (TEMPLE[1], 9), springs)[-1:]
    low, high = among
    below = (v > top) & (u >= low) & (u <= high)
    if not below.any() or v[below].max() < top + SHORT:
        return []
    left, right = float(u[below].min()), float(u[below].max())
    count = max(1, round((right - left) / GAP))
    edges = np.linspace(left, right, count + 1)
    found = []
    for a, b in pairwise(edges.tolist()):
        mine = v[below & (u >= a - 0.05) & (u <= b + 0.05)]
        if len(mine) and mine.max() > top + SHORT:
            found.append(Chain((a + b) / 2, top, float(mine.max()), springs))
    return found


def _bones(
    skeleton: Document, places: list[Placed], face: Face, chain: Chain, name: str, parent: str
) -> list[Document]:
    """One bone per link and the constraints that move them."""
    over = places[[bone["name"] for bone in skeleton["bones"]].index(parent)]
    length = (chain.low - chain.top) / chain.links * face.wide
    x, y = face.place(np.array([chain.u]), np.array([chain.top]))[0].tolist()
    rules = []
    for k in range(chain.links):
        at = over.inside(x, y - k * length) if k == 0 else (length, 0.0)
        skeleton["bones"].append(
            {
                "name": f"{name}_{k}", "parent": parent if k == 0 else f"{name}_{k - 1}",
                "x": round(at[0], 3), "y": round(at[1], 3), "length": round(length, 3),
            }
            | ({"rotation": round(-90 - over.degrees, 4)} if k == 0 else {})
        )  # fmt: skip
        places.append(Placed(x, y - k * length, -90))
        spring = chain.springs[min(k, len(chain.springs) - 1)]
        rules.append(
            {
                "type": "physics", "name": f"{name}_{k}", "bone": f"{name}_{k}", "rotate": 1,
                "strength": spring.strength, "gravity": spring.gravity, "damping": spring.damping,
                "inertia": spring.inertia, "limit": FAST,
            }
        )  # fmt: skip
    return rules


def _shares(
    chains: list[Chain], first: dict[Chain, int], u: Array, v: Array, much: Array
) -> dict[int, Array]:
    """The weight of every link. Each point hangs between two chains and between two links."""
    shares = {}
    for i, chain in enumerate(chains):
        across = np.interp(u, [some.u for some in chains], np.eye(len(chains))[i])
        far = (v - chain.top) / (chain.low - chain.top) * chain.links
        nodes = np.arange(-1, chain.links) + 0.5
        for k in range(chain.links):
            along = np.interp(far, nodes, np.eye(chain.links + 1)[k + 1])
            shares[first[chain] + k] = much * across * along
    return shares
