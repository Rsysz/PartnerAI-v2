import hashlib
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

from ..build import read, write
from ..extras import EXTRAS, Extras, Piece
from .painting import png


def exchange(
    person: Path,
    canvas: tuple[int, int],
    gone: Callable[[Piece], bool],
    new: Iterable[tuple[Piece, Image.Image]],
) -> None:
    path = person / EXTRAS
    path.parent.mkdir(exist_ok=True)
    extras = Extras.model_validate(read(path, otherwise={"canvas": canvas, "pieces": []}))
    old = {piece.name for piece in extras.pieces}
    kept = [piece for piece in extras.pieces if not gone(piece)]
    with ExitStack() as undo:
        for piece, picture in new:
            data = png(picture)
            key = hashlib.sha256(piece.set.encode() + data).hexdigest()[:16]
            name = f"{piece.name}_{key}"
            if name not in old:
                target = path.with_name(f"{name}.png")
                undo.callback(target.unlink, missing_ok=True)
                target.write_bytes(data)
            kept.append(piece.model_copy(update={"name": name}))
        updated = extras.model_copy(update={"pieces": kept})
        write(path, updated.model_dump(mode="json", exclude_unset=True), sort=False)
        undo.pop_all()
    for name in old - {piece.name for piece in kept}:
        path.with_name(f"{name}.png").unlink(missing_ok=True)
