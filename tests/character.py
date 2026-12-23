import shutil
from pathlib import Path

import pytest

NAME = "透膚連身衣外套"
SOURCE = Path(__file__).parent.parent / "data/characters" / NAME

needed = pytest.mark.skipif(not SOURCE.exists(), reason=f"no character in {SOURCE}")


def copy(folder: Path) -> Path:
    shutil.copytree(SOURCE, folder / NAME)
    return folder / NAME
