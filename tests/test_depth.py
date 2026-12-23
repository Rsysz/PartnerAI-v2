from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from partnerai.spine.production import depth, shine, splitting
from partnerai.spine.production.jobs import Queue
from partnerai.spine.production.painting import Drawing, Painter, png
from partnerai.spine.production.work import Tools, Work
from partnerai.spine.shape import (
    AXIS_BELOW_EYES,
    DEPTH_OF_BLACK,
    DEPTH_OF_WHITE,
    EYE_BESIDE_NOSE,
    EYE_DEPTH,
    EYE_SLOPE,
    HAIR,
    SKIN,
    SQUARE_SIDE,
)

SIZE = 400
UNIT = 0.25
MIDDLE = 200, 180


def canvas() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    return (x - MIDDLE[0]) / UNIT, (y - MIDDLE[1]) / UNIT


def art(colour: tuple[int, int, int], where: np.ndarray) -> depth.Art:
    return np.full((SIZE, SIZE, 3), colour, np.float32), where.astype(np.float32)


def drawn_head() -> dict[str, depth.Art]:
    x, y = canvas()
    eyes = {
        f"iris_{s}": art((90, 30, 60), np.hypot(x - at, y) < 36)
        for s, at in (("r", -EYE_BESIDE_NOSE), ("l", EYE_BESIDE_NOSE))
    }
    face = (np.abs(x) < 250 - np.maximum(y, 0) * 0.6) & (y > -380) & (y < 311)
    hair = (np.hypot(x / 380, (y + 160) / 370) < 1) & (y < -60)
    return {"face": art((200, 210, 244), face), **eyes, "hair_front": art((90, 50, 50), hair)}


@pytest.fixture(scope="module")
def layers() -> dict[str, depth.Art]:
    return drawn_head()


def test_the_models_see_the_bare_head_and_the_whole_one(layers) -> None:
    shown = depth.pictures_to_measure(layers)
    assert (shown[SKIN][0, 0] == depth.GREY).all() and (shown[HAIR][0, 0] == depth.GREY).all()
    assert (shown[SKIN][140, 200] == (200, 210, 244)).all()
    assert (shown[HAIR][140, 200] == (90, 50, 50)).all()


def measured(layers, light: float = 1) -> dict[str, np.ndarray]:
    x, y = canvas()
    x, y = x / 520, (y - 60) / 620
    ball = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    way = (np.dstack([ball, -y, -x]) + 1) * 127.5
    seen = np.clip(ball * 200 * light, 0, 255).astype(np.uint8)
    looks = {name: np.dstack([seen] * 3) for name in (SKIN, HAIR)}
    return depth.charts(layers, looks, {name: way.astype(np.uint8) for name in looks})


def at(picture: np.ndarray, x: float, y: float) -> np.ndarray:
    scale = depth.CHART_PIXELS / SQUARE_SIDE
    column, row = (
        round((x + SQUARE_SIDE / 2) * scale),
        round((y - AXIS_BELOW_EYES + SQUARE_SIDE / 2) * scale),
    )
    return picture[row - 1 : row + 2, column - 1 : column + 2].reshape(-1, 3).mean(0)


def test_the_eyes_lie_where_the_skeleton_puts_them(layers) -> None:
    skin = measured(layers)[SKIN]
    for x in (-EYE_BESIDE_NOSE - 30, EYE_BESIDE_NOSE, EYE_BESIDE_NOSE + 40):
        there = DEPTH_OF_BLACK + at(skin, x, 5)[0] / 255 * (DEPTH_OF_WHITE - DEPTH_OF_BLACK)
        assert there == pytest.approx(EYE_DEPTH - EYE_SLOPE * (abs(x) - EYE_BESIDE_NOSE), abs=8)
    assert at(skin, 0, 88)[0] > at(skin, 0, 0)[0] > at(skin, 200, 0)[0], "the nose stands out"


def test_she_is_measured_once_and_the_next_split_forgets_it(layers, tmp_path, monkeypatch) -> None:
    asked = []

    class Models:
        def depth(self, head: Image.Image) -> bytes:
            asked.append(head.getpixel((200, 140)))
            return png(head)

        normals = depth

        def rest(self) -> None:
            asked.append("rest")

        def wanted(self) -> bool:
            return False

    where = Queue(tmp_path).new("毛衣", "sweater", Drawing(checkpoint="", who="", body=""))
    Image.new("RGB", (SIZE, SIZE)).save(where / splitting.HEAD_PICTURE)
    monkeypatch.setattr(splitting, "_clean_head_layers", lambda folder: layers)
    models = Models()
    tools = Tools(models, models, None, None, tmp_path, "")
    splitting.measure(Work(where, tools))
    skin, hair = (244, 210, 200), (50, 50, 90)
    assert asked == [skin, hair, skin, hair, "rest"]
    splitting.measure(Work(where, tools))
    assert len(asked) == 5
    Work(where, tools).fresh("layers/head")
    splitting.measure(Work(where, tools))
    assert len(asked) == 10


def test_every_step_of_a_measurement_gets_what_another_one_makes() -> None:
    class Canvas:
        flows: ClassVar[list] = []

        def upload(self, picture: bytes, name: str) -> None:
            self.name = name

        def render(self, flow: dict) -> bytes:
            self.flows.append(flow)
            assert flow["base"]["inputs"]["image"] == self.name
            return b""

    painter = Painter(Canvas(), Drawing(checkpoint="", who="", body=""))
    painter.depth(Image.new("RGB", (8, 8)))
    painter.normals(Image.new("RGB", (8, 8)))
    for flow in Canvas.flows:
        used = {some[0] for node in flow.values() for some in node["inputs"].values()
                if isinstance(some, list)}  # fmt: skip
        assert used == set(flow) - {"save"}


def test_hair_over_the_face_lies_in_front_of_it(layers) -> None:
    made = measured(layers)
    assert at(made[HAIR], 100, -110)[0] > at(made[SKIN], 100, -110)[0]


def test_the_range_of_the_model_does_not_matter(layers) -> None:
    full, half = measured(layers), measured(layers, 0.5)
    inside = np.s_[200:420, 260:460]
    for name in (SKIN, HAIR):
        far = full[name][inside].astype(int) - half[name][inside]
        assert np.percentile(np.abs(far), 95) <= 4


def test_red_is_right_and_green_is_up(layers) -> None:
    skin = measured(layers)[SKIN]
    (_, _, right), (_, _, left) = at(skin, 180, 0), at(skin, -180, 0)
    assert right > 150 and left < 105
    assert at(skin, 90, -200)[1] > 140 and at(skin, 90, 250)[1] < 115


def test_the_shine_leaves_the_hair_and_together_they_are_the_painting() -> None:
    x, y = canvas()
    hair, alpha = art((80, 45, 45), np.hypot(x / 380, (y + 160) / 370) < 1)
    line = (np.abs(y + 290) < 8) & (np.abs(x) < 200)
    hair[line] = (250, 220, 200)
    (plain, solid), (light, much) = shine.off_the_hair((hair, alpha), MIDDLE, UNIT)
    assert (solid == alpha).all()
    assert plain[line].mean() < 90 and much[line].mean() > 0.4
    assert not much[(y > -150) | (np.abs(x) > 330)].any()
    both = plain + light * much[..., None]
    np.testing.assert_allclose(both[line].mean(0), (250, 220, 200), atol=14)


def test_the_iris_loses_its_white_rim_and_the_white_is_even_below_it() -> None:
    x, y = canvas()
    far = np.hypot(x, y)
    colour, whole = art((240, 240, 240), far < 60)
    colour[far < 44] = (150, 40, 80)
    behind, white = art((236, 232, 230), (np.abs(x) < 110) & (np.abs(y) < 60))
    behind[far < 60] = (150, 150, 190)
    (tone, solid), (_, alpha) = shine.clear_eye((behind, white), (colour, whole))
    assert alpha[far < 38].min() > 0.95 and alpha[far > 57].max() < 0.1
    assert (solid == white).all()
    np.testing.assert_allclose(tone[far < 30].mean(0), (236, 232, 230), atol=4)
