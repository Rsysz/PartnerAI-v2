import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from partnerai.spine import closeup, texture
from partnerai.spine.production import closeup as cleaning
from partnerai.spine.production.layers import face_mask
from partnerai.spine.weights import Document, _place

SIDE = 400
SKIN, SHADOW, HAIR, LINE = (190, 205, 235), (120, 130, 170), (60, 30, 35), (40, 40, 90)


def shape(draw: str, *where: object) -> np.ndarray:
    mask = np.zeros((SIDE, SIDE), np.uint8)
    getattr(cv2, draw)(mask, *where, 255, -1)
    return mask.astype(np.float32) / 255


def flat(colour: tuple[int, int, int]) -> np.ndarray:
    return np.full((SIDE, SIDE, 3), colour, np.float32)


def head() -> tuple[np.ndarray, dict[str, cleaning.Art]]:
    face = shape("ellipse", (200, 190), (90, 120), 0, 0, 360)
    neck = shape("rectangle", (165, 280), (235, 380))
    back = shape("rectangle", (90, 100), (310, 330))
    front = shape("rectangle", (90, 60), (310, 150))
    lock = shape("rectangle", (311, 60), (340, 300))
    eye = shape("rectangle", (150, 180), (170, 200))
    skin = flat(SKIN)
    inner = cv2.erode(face, np.ones((5, 5), np.uint8))
    skin[(face > 0) & (inner == 0)] = LINE
    painting = flat((255, 255, 255))
    for colour, alpha in (
        (flat((200, 90, 90)), back), (flat(SHADOW), neck), (skin, face),
        (flat((90, 20, 20)), eye), (flat(HAIR), front), (flat(HAIR), lock),
    ):  # fmt: skip
        painting = painting + (colour - painting) * alpha[..., None]
    tinted = skin.copy()
    tinted[:165][inner[:165] > 0] = SHADOW
    return painting.astype(np.float32), {
        "hair_back": (flat((230, 200, 200)), back),
        "neck": (flat(SHADOW), neck),
        "face": (tinted, face),
        "iris_r": (flat((90, 20, 20)), eye),
        "hair_front": (flat(HAIR), front),
    }


def test_the_skin_has_no_shadows_and_keeps_its_outline() -> None:
    painting, raw = head()
    made = cleaning.clean_layers(painting, raw)
    skin = made["face"][0]
    for row in (90, 120, 160, 230):
        np.testing.assert_allclose(skin[row, 200], SKIN, atol=6)
    jaw = np.flatnonzero(raw["face"][1][:, 200])[-1]
    assert skin[jaw - 1, 200].sum() < sum(SKIN) * 0.6, "the drawn line of the chin"
    np.testing.assert_allclose(made["neck"][0][360, 200], SKIN, atol=6)


def test_forgotten_hair_belongs_to_the_hair_in_front() -> None:
    painting, raw = head()
    colour, alpha = cleaning.clean_layers(painting, raw)["hair_front"]
    assert raw["hair_front"][1][200, 325] == 0 and alpha[200, 325] > 0.95
    np.testing.assert_allclose(colour[200, 325], HAIR, atol=8)
    assert alpha[200, 200] == 0 and alpha[350, 325] == 0


def test_hair_behind_the_neck_continues_what_shows_and_gets_dark() -> None:
    painting, raw = head()
    colour = cleaning.clean_layers(painting, raw)["hair_back"][0]
    np.testing.assert_allclose(colour[250, 97], (200, 90, 90), atol=8)
    assert colour[200, 200].sum() < 0.75 * 380


def test_the_whole_face_may_be_repainted_although_hair_lies_behind_it(tmp_path: Path) -> None:
    (tmp_path / "parts").mkdir()
    layers = []
    for tag, box in (("back hair", (0, 0, 80, 80)), ("face", (20, 20, 60, 70)),
                     ("front hair", (10, 10, 70, 35))):  # fmt: skip
        Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), "red").save(
            tmp_path / f"parts/{tag}.png"
        )
        layers.append({"name": tag, "left": box[0], "top": box[1]})
    meta = {"width": 80, "height": 80, "layers": layers}
    (tmp_path / "layers.json").write_text(json.dumps(meta), encoding="utf-8")
    plan = [["hair_back", "head", "back hair"], ["face", "head", "face"],
            ["hair_front", "head", "front hair"]]  # fmt: skip
    mask = np.asarray(face_mask(tmp_path, plan))
    assert mask[50, 40] == 255 and mask[30, 40] == 0 and mask[50, 10] == 0


def test_a_lid_that_closes_takes_no_skin_along() -> None:
    painting, raw = head()
    lash = shape("rectangle", (140, 170), (180, 176))
    colour = flat(LINE)
    colour[174:] = (180, 196, 228)
    raw["lash_r"] = colour, lash
    painting = painting + (colour - painting) * lash[..., None]
    made = cleaning.clean_layers(painting, raw)
    (skin, _), (ink, alpha) = made["face"], made["lash_r"]
    assert alpha[172, 145] > 0.95 and alpha[175, 145] < 0.25
    seen = skin + (ink - skin) * alpha[..., None]
    np.testing.assert_allclose(seen[171:174, 142:148], colour[171:174, 142:148], atol=10)


def test_every_face_has_the_same_skin_and_nose_and_its_own_blush() -> None:
    usual, other = flat(SKIN), flat(SKIN) * (0.9, 1, 1.02)
    usual[208:212, 198:203] = 255
    other[205:214, 190:200] = 90
    other[190:230, 270:290] = (150, 150, 240)
    face, eyes = shape("ellipse", (200, 200), (130, 170), 0, 0, 360), {}
    for side, x in (("r", 150), ("l", 250)):
        eyes[f"iris_{side}"] = flat(LINE), shape("rectangle", (x - 9, 171), (x + 9, 189))
    made = cleaning.match_usual_face(
        {"face": (other.astype(np.float32), face)},
        {"face": (usual, face), **eyes, "hair_front": (usual, 0 * face)},
    )["face"][0]
    np.testing.assert_allclose(made[300, 200], SKIN, atol=2)
    np.testing.assert_allclose(made[195:225, 185:215], usual[195:225, 185:215], atol=4)
    assert made[210, 280, 2] - made[210, 280, 1] > 80, "she still blushes"


def test_the_neck_goes_on_behind_the_jaw() -> None:
    painting, raw = head()
    alpha = cleaning.clean_layers(painting, raw)["neck"][1]
    assert raw["neck"][1][240, 200] == 0 and alpha[240, 200] == 1
    assert alpha[240, 150] == 0 and alpha[200, 200] == 0


def test_the_collar_loses_the_outline_of_the_hair(tmp_path: Path) -> None:
    art = np.zeros((90, 100, 4), np.uint8)
    art[40:, 20:80] = 255
    art[25:40, 30:32] = 200
    art[70:, 5:10] = 90
    path = tmp_path / "上衣.png"
    cv2.imencode(".png", art)[1].tofile(str(path))
    large = np.zeros((SIDE, SIDE), np.float32)
    large[150:, :300] = 1
    cleaning.without_scraps(path, (10, 20), large, (30, 30, 130, 130), line=85)
    made = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    assert not made[25:40, 30:32].any()
    assert made[60, 50].all() and made[75, 7].all()


ATLAS = (
    "skeleton.png\nsize: 60, 50\nfilter: Linear, Linear\npma: false\n"
    "face\nbounds: 4, 4, 20, 20\nhand\nbounds: 30, 4, 20, 20\n"
)


def compiled() -> Document:
    return {
        "bones": [{"name": "root"}, {"name": "head", "parent": "root", "y": 150, "rotation": 7}],
        "slots": [
            {"name": "face", "bone": "head", "attachment": "face"},
            {"name": "hair_front", "bone": "head", "attachment": "hair_front"},
        ],
        "skins": [{"name": "default", "attachments": {"face": {"face": {"width": 20}}}}],
    }


def project(tmp_path: Path) -> tuple[Path, Path]:
    where, stage = tmp_path / "project", tmp_path / "stage"
    (where / "close").mkdir(parents=True)
    stage.mkdir()
    Image.new("RGB", (100, 200)).save(where / "painting.png")
    (stage / "skeleton.atlas").write_text(ATLAS, encoding="utf-8")
    Image.new("RGBA", (60, 50), "teal").save(stage / "skeleton.png")
    alpha = shape("rectangle", (100, 100), (299, 299))
    sets = {"": {part: (flat(SKIN), alpha) for part in ("face", "brow_r", "hair_front")},
            "happy": {part: (flat(LINE), alpha) for part in ("face", "hair_front")}}  # fmt: skip
    cleaning.save(where / "close", sets, (30, 20, 70, 60))
    return where, stage


def test_the_large_pictures_take_the_place_of_the_small_ones(tmp_path: Path) -> None:
    where, stage = project(tmp_path)
    skeleton = compiled()
    closeup.add(where, skeleton, stage)
    assert [slot["name"] for slot in skeleton["slots"]] == ["face", "brow_r", "hair_front"]
    skin = skeleton["skins"][0]["attachments"]
    assert set(skin["face"]) == {"face", "happy_face"} and set(skin["hair_front"]) == {"hair_front"}
    item, bone = skin["face"]["face"], _place(skeleton["bones"])[1]
    assert (item["width"], item["height"]) == pytest.approx((20.4, 20.4))
    assert bone.outside(item["x"], item["y"]) == pytest.approx((0, 160), abs=0.06)
    assert item["rotation"] == pytest.approx(-7)

    lines = (stage / "skeleton.atlas").read_text(encoding="utf-8").splitlines()
    assert lines.count("face") == 1 and lines.count("hand") == 1
    x, y, w, h = map(int, lines[lines.index("face") + 1].removeprefix("bounds:").split(","))
    assert (w, h) == (204, 204) and x >= 60, "beside what was there"
    with Image.open(stage / "skeleton.png") as page:
        assert page.getpixel((x + 100, y + 100)) == (*SKIN[::-1], 255)
        assert page.getpixel((35, 10)) == (0, 128, 128, 255)


def test_a_side_of_the_hair_is_finer_and_waits_unseen(tmp_path: Path) -> None:
    where, stage = project(tmp_path)
    alpha = shape("rectangle", (100, 100), (299, 299))
    lock = np.zeros((2 * SIDE, 2 * SIDE, 4), np.uint8)
    lock[300:400, 500:560] = 255
    cleaning.save(
        where / "close",
        {"": {part: (flat(SKIN), alpha) for part in ("face", "hair_front")}},
        (30, 20, 70, 60),
        beside={"hair_front_l": lock},
    )
    skeleton = compiled()
    closeup.add(where, skeleton, stage)
    assert [slot["name"] for slot in skeleton["slots"]] == ["face", "hair_front", "hair_front_l"]
    assert skeleton["slots"][-1]["color"] == closeup.INVISIBLE
    item = skeleton["skins"][0]["attachments"]["hair_front_l"]["hair_front_l"]
    assert (item["width"], item["height"]) == pytest.approx((3.2, 5.2), abs=0.3)
    x, y = _place(skeleton["bones"])[1].outside(item["x"], item["y"])
    assert (x, y) == pytest.approx((6.5, 162.5), abs=0.2)


def test_a_person_without_large_layers_stays_as_she_is(tmp_path: Path) -> None:
    where, stage = project(tmp_path)
    (where / closeup.INDEX).unlink()
    skeleton = compiled()
    closeup.add(where, skeleton, stage)
    assert skeleton == compiled() and closeup.files(where) == []
    assert (stage / "skeleton.atlas").read_text(encoding="utf-8") == ATLAS


def test_a_full_side_goes_on_below(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(texture, "TEXTURE_SIDE", 120)
    (tmp_path / "skeleton.atlas").write_text(ATLAS, encoding="utf-8")
    Image.new("RGBA", (60, 50), "teal").save(tmp_path / "skeleton.png")
    atlas = texture.add_pictures(
        {name: Image.new("RGBA", (36, 30), "red") for name in ("a", "b", "c", "d")}, tmp_path
    )
    lines = atlas.splitlines()
    boxes = [
        tuple(map(int, lines[lines.index(name) + 1].removeprefix("bounds:").split(",")))
        for name in ("a", "b", "c", "d")
    ]
    assert boxes[0][0] >= 60 and boxes[0][1] < 50 and all(box[1] >= 50 for box in boxes[1:])
    for i, (x, y, w, h) in enumerate(boxes):
        for a, b, c, d in boxes[i + 1 :]:
            assert x + w <= a or a + c <= x or y + h <= b or b + d <= y
    with Image.open(tmp_path / "skeleton.png") as page:
        assert f"size: {page.width}, {page.height}" in lines and page.width <= 120
