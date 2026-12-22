"""The selected texture travels with its atlas and skeleton."""

import pytest
from PIL import Image

from partnerai.spine.build import digest, rebuild, source, write


def make_rig(folder, size):
    folder.mkdir(parents=True)
    write(
        folder / "skeleton.json", {"skeleton": {"spine": "4.3.0"}, "bones": [{"name": folder.name}]}
    )
    (folder / "skeleton.atlas").write_text(f"skeleton.png\n{folder.name}\n", encoding="utf-8")
    Image.new("RGBA", (size, size)).save(folder / "skeleton.png")


@pytest.mark.parametrize("packed", [True, False])
def test_the_build_uses_the_packed_rig_when_it_has_a_skeleton(tmp_path, packed):
    original, spaced = tmp_path / "out/check/build", tmp_path / "out/packed"
    make_rig(original, 8)
    write(original / "run.json", {"package": {"name": "rig-c", "version": "3.0"}})
    make_rig(spaced, 16)
    if not packed:
        (spaced / "skeleton.json").unlink()

    chosen, stage = spaced if packed else original, tmp_path / "stage"
    info = source(tmp_path)
    assert info["compiler"] == "rig-c 3.0"
    assert info["files"] == {
        path.relative_to(tmp_path).as_posix(): digest(path) for path in chosen.glob("skeleton.*")
    }
    stage.mkdir()
    assert rebuild(tmp_path, stage).skeleton["bones"] == [{"name": chosen.name}]
    for name in ("skeleton.atlas", "skeleton.png"):
        assert (stage / name).read_bytes() == (chosen / name).read_bytes()
