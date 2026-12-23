import shutil
import sys
from pathlib import Path

import pytest

from partnerai.spine import build
from partnerai.spine.book import BOOK
from partnerai.spine.library import Library

NAME = "毛衣短裙新版"
SOURCE = Path(__file__).parent.parent / "data/characters" / NAME

needed = pytest.mark.skipif(not SOURCE.exists(), reason=f"no character in {SOURCE}")


def copy(folder: Path) -> Path:
    for path in (*build.sources(SOURCE), build.COMPILER):
        if (SOURCE / path).is_file():
            target = folder / NAME / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / path, target)
    return folder / NAME


def versions(library: Library) -> tuple[str, str]:
    original = library.add(SOURCE)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(BOOK, "wave", BOOK["nod"])
        return original, library.add(SOURCE)


def for_desktop(folder: Path) -> None:
    inputs = build.source(SOURCE)
    code = Path(build.__file__).parent
    inputs["builder"] = {path.name: build.digest(path) for path in code.glob("*.py")}
    stamp = folder / "inputs.json"
    if build.read(stamp, otherwise={}) == inputs and all(
        (folder / name).is_file() for name in build.FILES
    ):
        return
    folder.mkdir(parents=True, exist_ok=True)
    stamp.unlink(missing_ok=True)
    build.rebuild(SOURCE, folder)
    build.write(stamp, inputs)


if __name__ == "__main__":
    for_desktop(Path(sys.argv[1]))
