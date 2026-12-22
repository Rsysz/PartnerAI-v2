"""Puts everything that MUSE needs into one file: `npm run skill` → dist/partnerai-skill.zip.

It holds the program for MUSE, the Skill text and the starting character. Nothing from `data/`
goes in, and nothing leaves this PC. The user hands the file over.
"""

import sys
import zipfile
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
TEXTS = ("muse/SKILL.md", "muse/INSTALL.md")
FILES = (
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "character/persona.md",
    "character/profile.json",
    "partnerai/__init__.py",
    "partnerai/muse.py",
    *(f"partnerai/adapters/{name}.py" for name in (
        "__init__", "database", "direct", "gate", "process", "relay",
    )),
)  # fmt: skip
FOLDERS = ("partnerai/core", "partnerai/skills")


def pack(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    found = [HOME / name for name in FILES]
    found += [path for folder in FOLDERS for path in sorted((HOME / folder).glob("*.py"))]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in TEXTS:
            archive.write(HOME / name, Path(name).name)
        for path in found:
            archive.write(path, path.relative_to(HOME))


if __name__ == "__main__":
    file = HOME / "dist/partnerai-skill.zip"
    pack(file)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(f"已打包：{file}")
