import numpy as np

from .head import ease
from .mesh import Array, Mask, Mesh, Weights
from .weights import Document, Placed, _place

MESH_CELL = 30
JOINT_BENDS_OVER = 0.15
SHIN_GOES_ON_INTO_THE_SHOE = 0.13
RAGGED_END = 9
CLEAN_ROW = 0.9
GAP_ABOVE_THE_SHOE = 0.5


def bend_legs(skeleton: Document, art: dict[str, Mask]) -> None:
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    slots = {slot["name"]: slot for slot in skeleton["slots"]}
    names = [bone["name"] for bone in skeleton["bones"]]
    places = _place(skeleton["bones"])
    for side in "rl":
        parts = [f"{part}_{side}" for part in ("thigh", "shin", "foot")]
        joints = [f"leg_{side}0", f"leg_{side}1", f"foot_{side}"]
        if not {*parts} <= slots.keys() or not {*joints} <= {*names}:
            continue
        leg = Leg([places[names.index(name)] for name in joints])
        thigh, shin, foot = (names.index(slots[part]["bone"]) for part in parts)
        for slot, bone in zip(parts, (thigh, shin, foot), strict=True):
            for name, item in skin.get(slot, {}).items():
                if item.get("type", "region") != "region":
                    continue
                picture = art[item.get("path", name)]
                mesh = Mesh(item, bone, places)
                if slot == parts[2]:
                    mesh.grid(MESH_CELL, drawn=(_below_the_piece_of_stocking(picture), 1))
                else:
                    if slot == parts[1]:
                        end = _last_clean_row(picture)
                        longer = SHIN_GOES_ON_INTO_THE_SHOE * leg.shin / item["height"]
                        mesh.grid(MESH_CELL, drawn=(0, end), reaching=(0, end + longer))
                    else:
                        mesh.grid(MESH_CELL)
                    mesh.weights = leg.weights(mesh.at, thigh, shin, foot)
                skin[slot][name] = mesh.json()


class Leg:
    def __init__(self, joints: list[Placed]) -> None:
        _, self.knee, self.ankle = (np.array([joint.x, joint.y]) for joint in joints)
        self.shin = float(np.hypot(*(self.knee - self.ankle)))

    def weights(self, at: Array, thigh: int, shin: int, foot: int) -> list[Weights]:
        over = JOINT_BENDS_OVER * self.shin
        below = [
            ease(0.5 + (joint[1] - at[:, 1]) / (2 * over)) for joint in (self.knee, self.ankle)
        ]
        shares = {thigh: 1 - below[0], shin: below[0] * (1 - below[1]), foot: below[0] * below[1]}
        return [
            {bone: float(share[i]) for bone, share in shares.items() if share[i] > 0.002}
            for i in range(len(at))
        ]


def _below_the_piece_of_stocking(picture: Mask) -> float:
    wide = (picture > 128).sum(1)[: len(picture) // 2]
    gap = np.flatnonzero(wide < GAP_ABOVE_THE_SHOE * np.maximum.accumulate(wide))
    return float(gap[-1] + 1) / len(picture) if len(gap) else 0.0


def _last_clean_row(picture: Mask) -> float:
    wide = (picture > 128).sum(1)
    usual = np.median(wide[np.flatnonzero(wide)[-4 * RAGGED_END :]])
    clean = np.flatnonzero(np.abs(wide - usual) < (1 - CLEAN_ROW) * usual)
    return float(clean[-1] + 1 - RAGGED_END) / len(picture)
