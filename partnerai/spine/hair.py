from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .head import Face, ease
from .mesh import Mesh
from .weights import Document, Placed

Array = NDArray[np.float64]

LOOSE_FROM = 0.3
FRINGE_LOOSE_FROM = -1.0
FRINGE_ENDS_BETWEEN = (0.55, 0.9)
BETWEEN_CHAINS = 0.6
BONE_LENGTH = 0.42
SHORTEST_THAT_SWINGS = 0.25
ROOTS_GO_FARTHER_BY = 0.5


@dataclass(frozen=True)
class Spring:
    strength: float
    gravity: float
    damping: float
    inertia: float


BACK_SPRINGS = (Spring(75, 150, 0.88, 0.5), Spring(45, 90, 0.91, 0.45), Spring(32, 70, 0.92, 0.4))
LOCK_SPRINGS = (Spring(75, 150, 0.88, 0.3), Spring(45, 90, 0.91, 0.28), Spring(32, 70, 0.92, 0.25))
FRINGE_SPRINGS = (Spring(170, 80, 0.86, 0.2), Spring(130, 60, 0.88, 0.2))
FASTEST_FELT = 110


@dataclass(frozen=True)
class Chain:
    u: float
    top: float
    low: float
    springs: tuple[Spring, ...]

    @property
    def links(self) -> int:
        return max(1, min(4, round((self.low - self.top) / BONE_LENGTH)))


@dataclass(frozen=True)
class Root:
    slot: str
    at: Array
    turned: float


@dataclass
class Hair:
    roots: dict[str, Root] = field(default_factory=dict)
    held: dict[tuple[str, str], dict[str, Array]] = field(default_factory=dict)


def hang_hair(
    skeleton: Document, meshes: "dict[tuple[str, str], Mesh]", places: list[Placed], face: Face
) -> Hair:
    hair, before = Hair(), set[int]()
    names = [bone["name"] for bone in skeleton["bones"]]
    made: list[Document] = []
    for slot in ("hair_back", "hair_front"):
        some = {part: mesh for part, mesh in meshes.items() if part[0].startswith(slot)}
        if not some:
            continue
        seats = [face.seat(mesh.at) for mesh in some.values()]
        u, v = (np.concatenate([seat[i] for seat in seats]) for i in (0, 1))
        behind = slot == "hair_back"
        sides = _place_chains(
            u, v, LOOSE_FROM, (-9, 9) if behind else None, BACK_SPRINGS if behind else LOCK_SPRINGS
        )
        above = v < LOOSE_FROM
        fringe = (
            []
            if behind
            else _place_chains(
                u[above],
                v[above],
                FRINGE_LOOSE_FROM,
                (-FRINGE_ENDS_BETWEEN[0], FRINGE_ENDS_BETWEEN[0]),
                FRINGE_SPRINGS,
            )
        )
        parent = _main_bone(next(iter(some.values())))
        first = {}
        for chain in (*sides, *fringe):
            first[chain] = len(places)
            name = f"{slot}_{len(first)}"
            at = face.place(np.array([chain.u]), np.array([chain.top]))[0]
            hair.roots[f"{name}_0"] = Root(slot, at, places[parent].degrees)
            made += _add_links(skeleton, places, face, chain, name, names[parent])
        for part, mesh in some.items():
            before |= {bone for weights in mesh.weights for bone in weights} - {parent}
            seat = face.seat(mesh.at)
            beside = np.maximum(
                ease(
                    (np.abs(seat[0]) - FRINGE_ENDS_BETWEEN[0])
                    / (FRINGE_ENDS_BETWEEN[1] - FRINGE_ENDS_BETWEEN[0])
                ),
                ease(seat[1] / LOOSE_FROM),
            )
            shares = _link_weights(
                sides, first, *seat, np.ones(len(beside)) if not fringe else beside
            )
            shares |= _link_weights(fringe, first, *seat, 1 - beside)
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


def _main_bone(mesh: Mesh) -> int:
    total: dict[int, float] = {}
    for weights in mesh.weights:
        for bone, weight in weights.items():
            total[bone] = total.get(bone, 0) + weight
    return max(total, key=lambda bone: total[bone])


def _place_chains(
    u: Array, v: Array, top: float, among: tuple[float, float] | None, springs: tuple[Spring, ...]
) -> list[Chain]:
    if among is None:
        beside = _place_chains(u, v, top, (-9, -FRINGE_ENDS_BETWEEN[1]), springs)[:1]
        return beside + _place_chains(u, v, top, (FRINGE_ENDS_BETWEEN[1], 9), springs)[-1:]
    low, high = among
    below = (v > top) & (u >= low) & (u <= high)
    if not below.any() or v[below].max() < top + SHORTEST_THAT_SWINGS:
        return []
    left, right = float(u[below].min()), float(u[below].max())
    count = max(1, round((right - left) / BETWEEN_CHAINS))
    edges = np.linspace(left, right, count + 1)
    found = []
    for a, b in pairwise(edges.tolist()):
        mine = v[below & (u >= a - 0.05) & (u <= b + 0.05)]
        if len(mine) and mine.max() > top + SHORTEST_THAT_SWINGS:
            found.append(Chain((a + b) / 2, top, float(mine.max()), springs))
    return found


def _add_links(
    skeleton: Document, places: list[Placed], face: Face, chain: Chain, name: str, parent: str
) -> list[Document]:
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
                "inertia": spring.inertia, "limit": FASTEST_FELT,
            }
        )  # fmt: skip
    return rules


def _link_weights(
    chains: list[Chain], first: dict[Chain, int], u: Array, v: Array, much: Array
) -> dict[int, Array]:
    shares = {}
    for i, chain in enumerate(chains):
        across = np.interp(u, [some.u for some in chains], np.eye(len(chains))[i])
        far = (v - chain.top) / (chain.low - chain.top) * chain.links
        nodes = np.arange(-1, chain.links) + 0.5
        for k in range(chain.links):
            along = np.interp(far, nodes, np.eye(chain.links + 1)[k + 1])
            shares[first[chain] + k] = much * across * along
    return shares
