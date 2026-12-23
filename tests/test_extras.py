"""C2 · Other hand shapes and accessories on a compiled rig."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from partnerai.spine import extras
from partnerai.spine.validation import regions, validate
from partnerai.spine.weights import Document, _place

ATLAS = (
    "skeleton.png\nsize: 64, 40\nfilter: Linear, Linear\npma: false\nhand_r\nbounds: 8, 8, 20, 20\n"
)
FIST = {"name": "fist_r", "shape": "fist", "side": "r", "at": [20, 120], "turn": 140}
HORNS = {
    "name": "horns", "slot": "headwear", "bone": "head", "over": "hair", "set": "antlers",
    "at": [50, 12],
}  # fmt: skip


def rig() -> Document:
    return {
        "skeleton": {"spine": "4.3.13"},
        "bones": [
            {"name": "root"},
            {"name": "head", "parent": "root", "y": 170, "rotation": 5},
            {"name": "sleeve_r2", "parent": "root", "x": -30, "y": 90, "rotation": -130},
        ],
        "slots": [
            {"name": "hand_r", "bone": "sleeve_r2", "attachment": "hand_r"},
            {"name": "hair", "bone": "head"},
            {"name": "hat", "bone": "head"},
        ],
        "skins": [
            {"name": "default", "attachments": {"hand_r": {"hand_r": {"width": 20, "height": 20}}}}
        ],
    }


def put(tmp_path: Path, *pieces: dict[str, Any], **more: Any) -> tuple[Path, Path]:
    """A project with these pieces, and a stage with the texture that rig-c packed."""
    project, stage = tmp_path / "project", tmp_path / "stage"
    (project / "extras").mkdir(parents=True)
    stage.mkdir()
    for i, piece in enumerate(pieces):
        picture = Image.new("RGBA", (40, 12 + i), (0, 0, 0, 0))
        picture.paste((200, 30 * i, 20, 255), (4, 4, 36, 8 + i))
        picture.save(project / f"extras/{piece['name']}.png")
    document = {"canvas": [100, 200], "pieces": list(pieces)} | more
    (project / "extras/extras.json").write_text(json.dumps(document), encoding="utf-8")
    (stage / "skeleton.atlas").write_text(ATLAS, encoding="utf-8")
    Image.new("RGBA", (64, 40), "teal").save(stage / "skeleton.png")
    return project, stage


def test_each_piece_stands_where_it_was_painted(tmp_path: Path) -> None:
    project, stage = put(tmp_path, FIST, HORNS)
    skeleton, sets = rig(), {"sets": {}}
    atlas = extras.add(project, skeleton, sets, stage)
    validate(skeleton, sets, regions(atlas))
    assert [slot["name"] for slot in skeleton["slots"]] == [
        "hand_r", "hand_r_shape", "hair", "headwear", "hat",
    ]  # fmt: skip
    assert sets == {"sets": {"antlers": {"slots": {"headwear": "horns"}}}}
    places = dict(zip(("root", "head", "wrist"), _place(skeleton["bones"]), strict=True))
    worn = skeleton["skins"][0]["attachments"]
    for item, bone, at, turn in (
        (worn["hand_r_shape"]["fist_hand_r"], "wrist", (20 - 50, 200 - 120), 140),
        (worn["headwear"]["horns"], "head", (50 - 50, 200 - 12), 0),
    ):
        assert places[bone].outside(item["x"], item["y"]) == pytest.approx(at, abs=0.01)
        assert math.remainder(item["rotation"] + places[bone].degrees - turn, 360) == (
            pytest.approx(0, abs=0.01)
        )


def test_the_texture_grows_beside_and_nothing_old_moves(tmp_path: Path) -> None:
    project, stage = put(tmp_path, FIST, HORNS)
    atlas = extras.add(project, rig(), {"sets": {}}, stage)
    assert atlas == (stage / "skeleton.atlas").read_text(encoding="utf-8")
    assert atlas.startswith(ATLAS.replace("64, 40", "168, 40"))
    with Image.open(stage / "skeleton.png") as image:
        page = np.asarray(image)
    assert page.shape == (40, 168, 4) and (page[:, :64] == page[0, 0]).all()
    lines = atlas.splitlines()
    x, y, w, h = map(int, lines[lines.index("horns") + 1].removeprefix("bounds:").split(","))
    assert (w, h) == (40, 13)
    cut = page[y : y + h, x : x + w]
    assert tuple(cut[6, 20]) == (200, 30, 20, 255)
    assert tuple(cut[0, 0]) == (200, 30, 20, 0), "its colour goes on under the transparent rim"


def test_a_costume_and_a_missing_bone(tmp_path: Path) -> None:
    project, stage = put(tmp_path, HORNS, costumes={"santa": ["antlers"]})
    sets: Document = {"sets": {}}
    extras.add(project, rig(), sets, stage)
    assert sets["sets"]["santa"] == {"pieces": ["antlers"]}
    bare = rig()
    del bare["slots"][1]
    with pytest.raises(ValueError, match="horns：這個骨架沒有 hair"):
        extras.add(project, bare, sets, stage)


def test_a_project_without_extras_stays_as_it_is(tmp_path: Path) -> None:
    project, stage = put(tmp_path, HORNS)
    assert extras.files(project) == [extras.EXTRAS, Path("extras/horns.png")]
    (project / extras.EXTRAS).unlink()
    skeleton, before = rig(), (stage / "skeleton.png").read_bytes()
    assert extras.add(project, skeleton, {"sets": {}}, stage) == ATLAS
    assert skeleton == rig() and extras.files(project) == []
    assert (stage / "skeleton.png").read_bytes() == before
