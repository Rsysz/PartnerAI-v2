from collections.abc import Callable
from functools import partial

import numpy as np

from .head import ease
from .mesh import Array, Mask, Mesh, Span, Weights
from .weights import Document, Placed, _place

MESH_CELL = 30
JOINT_BENDS_OVER = 0.15
SHIN_GOES_ON_INTO_THE_SHOE = 0.13
RAGGED_END = 9
CLEAN_ROW = 0.9
GAP_ABOVE_THE_SHOE = 0.5
A_BARE_FOOT_REACHES_UP_THE_SHIN = 0.08
A_BARE_ANKLE_BENDS_DOWN_TO = 0.32
SOLID = 250
WITHOUT_SHOES = "_without_shoes"


def bend_legs(
    skeleton: Document, art: dict[str, Mask], sets: dict[str, Document] | None = None
) -> None:
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    slots = {slot["name"]: slot for slot in skeleton["slots"]}
    names = [bone["name"] for bone in skeleton["bones"]]
    places = _place(skeleton["bones"])
    for side in "rl":
        thigh, shin, foot = parts = [f"{part}_{side}" for part in ("thigh", "shin", "foot")]
        joints = [f"leg_{side}0", f"leg_{side}1", f"foot_{side}"]
        if not {*parts} <= slots.keys() or not {*joints} <= {*names}:
            continue
        bones = [names.index(slots[part]["bone"]) for part in parts]
        leg = Leg([places[names.index(name)] for name in joints], bones)
        drawn = {
            part: {
                name: (partial(Mesh, item, bone, places), art[item.get("path", name)])
                for name, item in skin.get(part, {}).items()
                if item.get("type", "region") == "region"
            }
            for part, bone in zip(parts, bones, strict=True)
        }
        for name, (mesh, _) in drawn[thigh].items():
            skin[thigh][name] = leg.bent(mesh())
        barefoot = {name for name, some in drawn[foot].items() if leg.has_an_ankle(*some)}
        for name, (mesh, picture) in drawn[foot].items():
            if name in barefoot:
                skin[foot][name] = leg.bent(mesh(), barefoot=True)
            else:
                skin[foot][name] = _shoe(mesh(), picture)
        for name, (mesh, picture) in drawn[shin].items():
            end = _last_clean_row(picture)
            longer = SHIN_GOES_ON_INTO_THE_SHOE * leg.shin / skin[shin][name]["height"]
            skin[shin][name] = leg.bent(mesh(), drawn=(0, end), reaching=(0, end + longer))
            if barefoot:
                solid = min(_first_solid_height(*drawn[foot][name]) for name in barefoot)
                end = min(end, _share_above(mesh(), solid))
                bare = leg.bent(mesh(), drawn=(0, end), barefoot=True)
                skin[shin][name + WITHOUT_SHOES] = {"path": name} | bare
        for some in (sets or {}).values():
            worn = some.get("slots", {})
            if worn.get(foot) in barefoot:
                worn[shin] = worn.get(shin, slots[shin]["attachment"]) + WITHOUT_SHOES


class Leg:
    def __init__(self, joints: list[Placed], bones: list[int]) -> None:
        _, self.knee, self.ankle = (np.array([joint.x, joint.y]) for joint in joints)
        self.bones = bones
        self.shin = float(np.hypot(*(self.knee - self.ankle)))

    def has_an_ankle(self, foot: Callable[[], Mesh], picture: Mask) -> bool:
        high = foot().at[:, 1]
        top = high.max() - _below_the_piece_of_stocking(picture) * np.ptp(high)
        return bool(top - self.ankle[1] > A_BARE_FOOT_REACHES_UP_THE_SHIN * self.shin)

    def bent(
        self,
        mesh: Mesh,
        *,
        drawn: Span = (0, 1),
        reaching: Span | None = None,
        barefoot: bool = False,
    ) -> Document:
        mesh.grid(MESH_CELL, drawn=drawn, reaching=reaching)
        mesh.weights = self._weights(mesh.at[:, 1], barefoot)
        return mesh.json()

    def _weights(self, height: Array, barefoot: bool) -> list[Weights]:
        over = JOINT_BENDS_OVER * self.shin
        until = A_BARE_ANKLE_BENDS_DOWN_TO * self.shin if barefoot else over
        below_the_knee = ease((self.knee[1] + over - height) / (2 * over))
        below_the_ankle = ease((self.ankle[1] + over - height) / (over + until))
        shares = [
            1 - below_the_knee,
            below_the_knee * (1 - below_the_ankle),
            below_the_knee * below_the_ankle,
        ]
        return [
            {
                bone: float(share[i])
                for bone, share in zip(self.bones, shares, strict=True)
                if share[i] > 0.002
            }
            for i in range(len(height))
        ]


def _first_solid_height(foot: Callable[[], Mesh], picture: Mask) -> float:
    high = foot().at[:, 1]
    row = int(np.flatnonzero(picture.max(1) > SOLID)[0])
    return float(high.max() - row / len(picture) * np.ptp(high))


def _share_above(mesh: Mesh, height: float) -> float:
    high = mesh.at[:, 1]
    return float((high.max() - height) / np.ptp(high))


def _shoe(mesh: Mesh, picture: Mask) -> Document:
    mesh.grid(MESH_CELL, drawn=(_below_the_piece_of_stocking(picture), 1))
    return mesh.json()


def _below_the_piece_of_stocking(picture: Mask) -> float:
    wide = (picture > 128).sum(1)[: len(picture) // 2]
    gap = np.flatnonzero(wide < GAP_ABOVE_THE_SHOE * np.maximum.accumulate(wide))
    return float(gap[-1] + 1) / len(picture) if len(gap) else 0.0


def _last_clean_row(picture: Mask) -> float:
    wide = (picture > 128).sum(1)
    usual = np.median(wide[np.flatnonzero(wide)[-4 * RAGGED_END :]])
    clean = np.flatnonzero(np.abs(wide - usual) < (1 - CLEAN_ROW) * usual)
    return float(clean[-1] + 1 - RAGGED_END) / len(picture)
