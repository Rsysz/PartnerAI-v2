"""C2 · A drawn head that turns like a solid one, on an oval face under a round bob."""

import math

import numpy as np
import pytest

from partnerai.spine.hair import hang
from partnerai.spine.head import FULL, Array, Face
from partnerai.spine.mesh import Mesh
from partnerai.spine.weights import _place

WIDE = 100
"""Half a face, in rig units."""


def oval(wide: float, top: float, low: float) -> Array:
    """Points all over an oval, with y up and the eyes at the origin."""
    x, y = np.meshgrid(np.arange(-wide, wide + 1, 2.0), np.arange(low, top + 1, 2.0))
    middle, high = (top + low) / 2, (top - low) / 2
    keep = (x / wide) ** 2 + ((y - middle) / high) ** 2 <= 1
    return np.c_[x[keep], y[keep]]


@pytest.fixture(scope="module")
def face() -> Face:
    eyes = [np.array([-45.0, 0]), np.array([45.0, 0])]
    return Face(eyes, oval(WIDE, 110, -130), oval(165, 190, -190))


def moved(face: Face, family: str, at: list[tuple[float, float]], yaw: float, pitch: float = 0):
    """Where points in half face widths go, v down."""
    u, v = np.array(at, float).T
    way = face.move(family, u, v, yaw, pitch, np.ones(len(u)))
    return np.c_[u, v] + way * [1, -1] / face.wide


def test_a_turn_moves_the_nose_most_and_both_sides_alike(face: Face) -> None:
    at = [(0.0, 0.5), (0.9, 0.0), (-0.9, 0.0)]
    right, left = moved(face, "face", at, FULL), moved(face, "face", at, -FULL)
    way = right[:, 0] - [u for u, _ in at]
    assert way[0] > way[1] and way[0] > 0.5, "the middle goes farther than the sides"
    np.testing.assert_allclose(right[0, 0], -left[0, 0], atol=0.02)
    np.testing.assert_allclose(right[1, 0], -left[2, 0], atol=0.03)


@pytest.mark.parametrize("yaw", [-FULL, -12, 12, FULL])
@pytest.mark.parametrize("family", ["face", "hair_front"])
def test_nothing_folds_over(face: Face, family: str, yaw: float) -> None:
    for v in (-1.2, -0.4, 0.3, 0.9):
        row = [(float(u), v) for u in np.linspace(-1.6, 1.6, 65)]
        assert (np.diff(moved(face, family, row, yaw)[:, 0]) > 0).all()


def test_the_skull_stays_nearly_as_wide(face: Face) -> None:
    """Bent like a flat card, a full turn left it only 0.82 as wide, and the crown got pointed."""
    for v in (-1.3, -0.8, 0.0):
        left, right = (float(side[0]) for side in face.hair.at(np.array([v])))
        some = moved(face, "hair_front", [(left, v), (right, v)], FULL)[:, 0]
        assert 0.88 < (some[1] - some[0]) / (right - left) < 1.02
        assert some[0] >= left - 0.02, "the side she turns away from does not swell"


def test_looking_up_and_down_moves_the_features_and_not_the_neck(face: Face) -> None:
    for pitch, sign in ((25, 1), (-20, -1)):
        nose, collar = moved(face, "face", [(0, 0.5)], 0, pitch), moved(face, "neck", [(0, 1.6)], 0)
        assert (nose[0, 1] - 0.5) * sign > 0.1
        np.testing.assert_allclose(collar[0], (0, 1.6), atol=1e-6)


def test_a_draped_mesh_shows_the_same_picture(face: Face) -> None:
    picture = {"type": "region", "width": 400, "height": 420}
    mesh = Mesh(picture, 0, _place([{"name": "root"}]))
    corners = mesh.at.copy()
    mesh.drape(face, 16)
    assert mesh.uvs.min() == 0 and mesh.uvs.max() == 1
    np.testing.assert_allclose(mesh.at.min(0), corners.min(0), atol=0.5)
    np.testing.assert_allclose(mesh.at.max(0), corners.max(0), atol=0.5)
    np.testing.assert_allclose(mesh.at, (mesh.uvs - 0.5) * [400, -420], atol=0.5)


def test_hair_hangs_on_chains_and_the_roots_stay(face: Face) -> None:
    bones = [{"name": "root"}, {"name": "head", "parent": "root", "y": -120}]
    skeleton = {"bones": bones}
    places = _place(bones)
    mesh = Mesh({"type": "region", "width": 330, "height": 380}, 1, places)
    mesh.drape(face, 16)
    hair = hang(skeleton, {("hair_front", "hair_front"): mesh}, places, face)
    chains = {bone["name"].rsplit("_", 1)[0] for bone in bones[2:]}
    assert len(chains) >= 4 and set(hair.roots) == {f"{name}_0" for name in chains}
    rules = skeleton["constraints"]
    assert {rule["bone"] for rule in rules} == {bone["name"] for bone in bones[2:]}
    _, v = face.seat(mesh.at)
    for low, weights in zip(v, mesh.weights, strict=True):
        assert math.isclose(sum(weights.values()), 1, abs_tol=5e-3 * len(weights))
        if low < -1.2:
            assert set(weights) == {1}, "the crown belongs to the head"
    assert max(hair.held["hair_front", "hair_front"]) > 0.99
