"""C3 · Pictures of a version for a person to look at, and what changed since the one in use.

The desktop's own code draws them. So a version that the player cannot load fails here already.
"""

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from .build import write
from .library import SHEET, Library

ROOT = Path(__file__).resolve().parent.parent.parent
LIMIT = 60
CHANGES = "changes.png"
GREY = (96, 110, 120)
"""Neither a light nor a dark seam disappears on it."""
TALL = 420
ACROSS = 7
LABEL = 26
VISIBLE = 24
"""Smaller differences of a colour are rounding."""
NOTEWORTHY = 0.002
"""Share of her pixels. Less than this comes from smoothing at the edges."""


def review(library: Library, version: str) -> dict[str, float]:
    """Draw everything. Returns the poses that differ from the version in use, and how much."""
    library.check(version)
    current = library.current
    before = current.version if current and current.version != version else None
    reviews = library.folder / "reviews"
    reviews.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=reviews, prefix=".drawing-") as temporary:
        folders = {v: Path(temporary) / v[:12] for v in (version, before) if v}
        with ThreadPoolExecutor() as pool:
            for _ in pool.map(lambda v: _draw(library, v, folders[v]), folders):
                pass
        new = _poses(folders[version])
        old = _poses(folders[before]) if before else {}
        changed = {name: share for name in new if (share := _changed(old.get(name), new[name]))}
        target = library.pictures(version)
        target.mkdir(exist_ok=True)
        for stale in target.glob("*.png"):
            stale.unlink()
        if before and changed:
            pairs = [(f"{name} {side}", files.get(name)) for name in changed
                     for side, files in (("before", old), ("after", new))]  # fmt: skip
            _sheet(pairs, across=6).save(target / CHANGES)
        # The sheet comes last, because it is what a decision needs.
        rows = [
            (f"{n}  {changed[n]:.1%} new" if before and n in changed else n, new[n]) for n in new
        ]
        for name, picture in new.items():
            picture.replace(target / f"pose-{name}.png")
        rows = [(label, target / f"pose-{path.name}") for label, path in rows]
        _sheet(rows, across=ACROSS).save(target / SHEET)
    write(target / "report.json", {"compared_with": before, "changed": changed if before else {}})
    return changed if before else {}


def _draw(library: Library, version: str, folder: Path) -> None:
    folder.mkdir()
    try:
        done = _electron("review", library, version, folder, limit=LIMIT)
    except subprocess.TimeoutExpired:
        raise ValueError(f"播放器畫了 {LIMIT} 秒還沒畫完") from None
    if done.returncode or not any(folder.glob("*.png")):
        raise ValueError(f"播放器畫不出這個版本：{_problem(done)}")


def open_window(library: Library, version: str, names: dict[str, dict[str, str]]) -> None:
    """Try every gesture, face and piece by hand. Returns when he closes the window."""
    library.check(version)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        done = _electron("window", library, version, folder, json.dumps(names))
    if done.returncode:
        raise ValueError(f"播放器打不開這個版本：{_problem(done)}")


def _electron(
    program: str, library: Library, version: str, *words: str | Path, limit: float | None = None
) -> subprocess.CompletedProcess[bytes]:
    script, package = ROOT / f"dist/{program}.cjs", ROOT / "node_modules/electron"
    if not script.exists() or not (package / "path.txt").exists():
        raise ValueError("桌面程式還沒建置，請先執行 npm run build")
    electron = package / "dist" / (package / "path.txt").read_text(encoding="utf-8").strip()
    # VS Code's terminal sets this, and Electron would then be Node.
    env = {name: value for name, value in os.environ.items() if name != "ELECTRON_RUN_AS_NODE"}
    command = [electron, script, library.folder.resolve(), version, *words]
    return subprocess.run(command, capture_output=True, timeout=limit, env=env)


def _problem(done: subprocess.CompletedProcess[bytes]) -> str:
    lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
    return lines[-1] if lines else "沒有說明原因"


def _poses(folder: Path) -> dict[str, Path]:
    return dict(sorted((path.stem, path) for path in folder.glob("*.png")))


def _changed(before: Path | None, after: Path) -> float:
    """The visible difference as a share of her pixels. A new pose counts as all of them."""
    if before is None:
        return 1.0
    with Image.open(before) as first, Image.open(after) as second:
        size = (max(first.width, second.width), max(first.height, second.height))
        old, new = (_stand(image, size) for image in (first, second))
    covered = ImageChops.lighter(old.getchannel("A"), new.getchannel("A"))
    different = ImageChops.difference(_flat(old), _flat(new)).convert("L")
    count = sum(different.histogram()[VISIBLE + 1 :])
    share = count / max(1, sum(covered.histogram()[1:]))
    return round(share, 4) if share > NOTEWORTHY else 0.0


def _stand(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """On a canvas of this size, with the feet at the same place."""
    canvas = Image.new("RGBA", size)
    canvas.paste(image.convert("RGBA"), ((size[0] - image.width) // 2, size[1] - image.height))
    return canvas


def _flat(image: Image.Image) -> Image.Image:
    ground = Image.new("RGBA", image.size, GREY)
    ground.alpha_composite(image)
    return ground.convert("RGB")


def _sheet(rows: Sequence[tuple[str, Path | None]], *, across: int) -> Image.Image:
    cells = []
    for label, path in rows:
        if path is None:
            cells.append((label, Image.new("RGB", (TALL // 3, TALL), GREY)))
            continue
        with Image.open(path) as picture:
            width = round(picture.width * TALL / picture.height)
            cells.append((label, _flat(picture.convert("RGBA")).resize((width, TALL))))
    wide = max(image.width for _, image in cells) + 8
    lines = -(-len(cells) // across)
    sheet = Image.new("RGB", (wide * min(across, len(cells)), (TALL + LABEL) * lines), GREY)
    pen, font = ImageDraw.Draw(sheet), ImageFont.load_default(16)
    for i, (label, image) in enumerate(cells):
        x, y = (i % across) * wide, (i // across) * (TALL + LABEL)
        sheet.paste(image, (x + (wide - image.width) // 2, y + LABEL))
        colour = "#ffd08a" if label.endswith("new") else "white"
        pen.text((x + 6, y + 4), label, fill=colour, font=font)
    return sheet
