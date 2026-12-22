"""The real character for the tests. On a simpler figure nobody would see a seam or a stiff coat.

Its files are personal and not in git. Without them these tests are skipped.
"""

import shutil
from pathlib import Path

import pytest

NAME = "透膚連身衣外套"
SOURCE = Path(__file__).parent.parent / "data/characters" / NAME

needed = pytest.mark.skipif(not SOURCE.exists(), reason=f"no character in {SOURCE}")


def copy(folder: Path) -> Path:
    """The tests change a copy, never the character itself."""
    shutil.copytree(SOURCE, folder / NAME)
    return folder / NAME
