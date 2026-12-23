"""The commands for the character, from a description to the version in use:
`python -m partnerai.spine --help`."""

import argparse
import asyncio
import json
import os
import signal
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path
from typing import get_args

from ..adapters.comfy import Comfy
from ..adapters.dialogue import EMOTIONS, GESTURES, OUTFITS
from ..adapters.studio import Borrowed, Studio, door
from ..adapters.workshop import BUSY_EXIT
from ..app import Config
from ..core.contracts import Emotion
from .build import read
from .library import SHEET, Library
from .motion import GESTURES as DRAWN
from .production.dressing import HEMS, PARTS
from .production.hands import SHAPES
from .production.jobs import PERSON, Busy, Queue, load, state, wear
from .production.judging import Score, judge
from .production.painting import Drawing, Painter
from .production.pipeline import run
from .production.rigc import Runner, bun
from .production.stops import Stopped
from .production.work import Tools, Work
from .review import CHANGES, ROOT, open_window, review
from .validation import Document

DRAWING = ROOT / "character/drawing.json"


def main(words: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    given = _parser().parse_args(words)
    library, queue = Library(given.data / "library"), Queue(given.data / "characters")
    try:
        COMMANDS[given.command](given, library, queue)
    except (ValueError, OSError) as err:
        print(f"沒有完成：{err}", file=sys.stderr)
        return BUSY_EXIT if isinstance(err, Busy) else 1
    return 0


# ── C1 and C2 · Making ──


def _new(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    drawing = Drawing.model_validate(read(given.drawing))
    if given.no_faces:
        drawing = drawing.model_copy(update={"faces": {}})
    print(f"排好了：{queue.new(given.name, given.costume, drawing, given.seed)}")
    print("接著執行 run")


def _dress(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    queue.dress(
        given.person, given.name, given.part, given.costume, given.avoid, given.alias,
        given.hem, given.tint,
    )  # fmt: skip
    print("排好了，接著執行 run。畫好四張以後請你挑一張")


def _face(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    where = queue.face(given.person, given.feeling, given.words)
    print(f"排好了：{where.name}。執行 run 會畫四張，再用 pick 挑一張")


def _hand(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    where = queue.hand(given.person, given.shape, given.words)
    print(f"排好了：{where.name}。執行 run 會畫四張，再用 pick 挑一張")


def _hands(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    shapes = queue.hands(given.person, given.other)
    print(f"「{given.person}」有了 {'、'.join(shapes)}，接著執行 run")


def _pick(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    queue.pick(given.name, given.number)
    print(f"用第 {given.number} 張，接著執行 run")


def _wear(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    wear(queue.where(given.person), queue.where(given.other), given.outfit, given.parts)
    print(f"「{given.person}」加上 {given.outfit}，接著執行 run")


def _redo(given: argparse.Namespace, _: Library, queue: Queue) -> None:
    drawing = Drawing.model_validate(read(given.drawing)) if given.drawing else None
    queue.redo(given.name, given.step, drawing)
    print(f"「{given.name}」排回 {given.step}，接著執行 run")


def _retry(_: argparse.Namespace, __: Library, queue: Queue) -> None:
    names = queue.retry()
    print(f"重新排好 {'、'.join(names)}，接著執行 run" if names else "沒有卡住的工作")


def _run(given: argparse.Namespace, library: Library, queue: Queue) -> None:
    """Everything that waits. A finished person becomes a version with pictures to look at."""
    stopping = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    if given.report:
        _reported(library, queue, given.data, stopping)
        return
    with queue.alone():
        _make(library, queue, given.data, stopping, _once(print))
    if stopping.is_set():
        print("停下來了，再執行一次 run 會從同一步接著做")
    else:
        _list(given, library, queue)


def _reported(library: Library, queue: Queue, data: Path, stopping: threading.Event) -> None:
    """For the desktop companion, which starts this in the background: a JSON object per line.
    She closes the input when it shall stop."""
    out, sys.stdout = sys.stdout, sys.stderr

    def say(**fields: object) -> None:
        print(json.dumps(fields, ensure_ascii=False), file=out, flush=True)

    def listen() -> None:
        # A daemon holding the buffered reader's lock can hang Python on exit.
        while os.read(sys.stdin.fileno(), 1024):
            pass
        stopping.set()

    threading.Thread(target=listen, daemon=True).start()
    with queue.alone():
        made = _make(library, queue, data, stopping, _once(lambda text: say(note=text)))
        if not stopping.is_set():
            say(made=made)


def _once(say: Callable[[str], None]) -> Callable[[str], None]:
    """While it waits, the same thing comes again and again."""
    last = ""

    def tell(text: str) -> None:
        nonlocal last
        if text != last:
            last = text
            say(text)

    return tell


def _make(
    library: Library,
    queue: Queue,
    data: Path,
    stopping: threading.Event,
    tell: Callable[[str], None],
) -> list[dict[str, str]]:
    """What became of each job, as `Made` in partnerai/skills/making.py wants it."""
    config = Config.read(data)
    card = Borrowed(door(data))

    def stop() -> bool:
        return stopping.is_set() or card.wanted()

    def go_on() -> None:
        if stop():
            raise Stopped

    comfy = Comfy(config.comfy, config.comfy_folder, go_on)

    def start(where: Path) -> Work:
        tools = Tools(
            studio=Studio(card, comfy),
            artist=Painter(comfy, load(where).drawing),
            judge=_judge(config, go_on),
            run=Runner(where, stop, comfy.address),
            rigc=config.rigc,
            comfy=comfy.address,
            bun=bun(),
        )
        return Work(where, tools, stopping.is_set, tell)

    batch = os.getenv("PARTNERAI_BATCH", "")
    return run(queue, start, lambda where: _version(library, where), batch)


def _judge(config: Config, go_on: Callable[[], None]) -> Callable[[Sequence[Path]], list[Score]]:
    """The model only stays loaded while it looks, because everything else here needs its room."""

    async def look(paintings: Sequence[Path]) -> list[Score]:
        model = config.eyes()
        if model is None:
            raise ValueError("看臉需要視覺模型，請在 config.toml 填 vision_projector")

        async def ask(messages: list[Document], schema: Document) -> str:
            return await model.write(messages, schema=schema, temperature=0, max_tokens=200)

        async def score() -> list[Score]:
            await model.load()
            return await judge(paintings, ask)

        scoring = asyncio.create_task(score())
        try:
            while not scoring.done():
                go_on()
                await asyncio.wait({scoring}, timeout=0.5)
            return scoring.result()
        finally:
            scoring.cancel()
            await asyncio.gather(scoring, return_exceptions=True)
            await model.unload()

    return lambda paintings: asyncio.run(look(paintings))


# ── C2, C3, D1 and D2 · Versions ──


def _build(given: argparse.Namespace, library: Library, queue: Queue) -> None:
    project = queue.folder / given.name
    if not project.is_dir():
        raise ValueError(f"{queue.folder} 裡沒有「{given.name}」")
    _version(library, project, given.gesture)


def _version(library: Library, project: Path, gestures: Sequence[str] = ()) -> str:
    version = library.add(project, gestures)
    manifest, current = library.check(version), library.current
    print(f"{version[:12]} 建好了")
    print(f"動作 {len(manifest.animations)} 個：{'、'.join(manifest.animations)}")
    print(f"表情：{'、'.join(manifest.expressions) or '只有原本的臉'}")
    print(f"穿搭：{'、'.join(manifest.outfits) or '沒有'}")
    if current:
        before = library.check(current.version)
        old, new = ({*it.animations, *it.expressions, *it.outfits} for it in (before, manifest))
        if lost := sorted(old - new):
            print(f"比使用中的版本少了：{'、'.join(lost)}")
    _pictures(library, version)
    return version


def _review(given: argparse.Namespace, library: Library, _: Queue) -> None:
    _pictures(library, library.find(given.version))


def _try(given: argparse.Namespace, library: Library, queue: Queue) -> None:
    names = {"animations": GESTURES, "emotions": EMOTIONS, "outfits": OUTFITS}
    project = queue.folder / given.version
    if not project.is_dir():
        open_window(library, library.find(given.version), names)
        return
    # While somebody works on a gesture, no version of each attempt shall stay.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        own = Library(Path(folder))
        open_window(own, own.add(project), names)


def _pictures(library: Library, version: str) -> None:
    changed, folder = review(library, version), library.pictures(version)
    print(f"所有姿勢：{folder / SHEET}")
    if changed:
        print(f"跟使用中的版本不同的 {len(changed)} 個：{folder / CHANGES}")
    print(f"親自試動作：try {version[:12]}")
    print(f"看過之後：approve {version[:12]}，或 reject {version[:12]} --note 原因")


def _decide(given: argparse.Namespace, library: Library, _: Queue) -> None:
    version, approved = library.find(given.version), given.command == "approve"
    library.decide(version, approved=approved, note=given.note, now=datetime.now(UTC))
    print(f"{version[:12]} {'核准了，可以 publish' if approved else '退回了'}")


def _publish(given: argparse.Namespace, library: Library, _: Queue) -> None:
    version = library.find(given.version)
    library.publish(version)
    print(f"現在使用 {version[:12]}")


def _rollback(_: argparse.Namespace, library: Library, __: Queue) -> None:
    print(f"回到 {library.roll_back()[:12]}")


def _list(_: argparse.Namespace, library: Library, queue: Queue) -> None:
    for where in queue.jobs():
        job = load(where)
        print(f"{where.name}：{state(job)}" + (f"（{job.error}）" if job.error else ""))
    current = library.current
    for version in library.versions():
        decision = library.decision(version)
        if current and version == current.version:
            stands = "使用中"
        elif current and version == current.previous:
            stands = "上一版"
        elif decision is None:
            stands = "還沒看過"
        else:
            stands = "核准" if decision.approved else "退回"
        made_from = library.check(version).source["project"]
        print(f"{version[:12]}  {stands}  {made_from}  {decision.note if decision else ''}")


COMMANDS: dict[str, Callable[[argparse.Namespace, Library, Queue], None]] = {
    "new": _new,
    "dress": _dress,
    "face": _face,
    "hand": _hand,
    "hands": _hands,
    "pick": _pick,
    "wear": _wear,
    "run": _run,
    "redo": _redo,
    "retry": _retry,
    "build": _build,
    "review": _review,
    "try": _try,
    "approve": _decide,
    "reject": _decide,
    "publish": _publish,
    "rollback": _rollback,
    "list": _list,
}


def _parser() -> argparse.ArgumentParser:
    data = Path(os.environ.get("PARTNERAI_DATA") or ROOT / "data")
    parser = argparse.ArgumentParser(prog="partnerai.spine", description="做出、檢查並換上角色")
    parser.add_argument(
        "--data", type=Path, default=data, help="資料夾，裡面有 characters 和 library"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser("new", help="排一個新角色，從畫圖開始")
    new.add_argument("name", help="角色的名稱，也是資料夾的名稱")
    new.add_argument("costume", help="身上穿什麼，用英文描述")
    new.add_argument("--drawing", type=Path, default=DRAWING, help="她是誰、用什麼模型畫")
    new.add_argument("--seed", type=int, help="第一張圖的種子，沒寫就隨機")
    new.add_argument("--no-faces", action="store_true", help="先不畫表情")

    dress = commands.add_parser("dress", help="替做好的角色畫衣服或配件")
    dress.add_argument("person", help="做好的角色")
    dress.add_argument("name", help="工作的名稱。同一個名稱再排一次會另外畫四張")
    dress.add_argument("part", choices=sorted(PARTS), help="外套、裙子或配件")
    dress.add_argument("costume", help="用英文描述整身穿搭，配件只要描述頭飾和耳環")
    dress.add_argument("--avoid", default="", help="不要出現的東西")
    dress.add_argument("--as", dest="alias", help="選單上的名稱，最多 20 個字，同名會取代舊的")
    dress.add_argument("--hem", choices=HEMS, help="裙子蓋到膝蓋、小腿或腳踝，沒寫就是原本的長度")
    dress.add_argument("--tint", help="長裙的底色，例如 #a02030，沒寫就用她現在裙子的顏色")

    face = commands.add_parser("face", help="替做好的角色多畫一種表情，或重畫一種")
    face.add_argument("person", help="做好的角色")
    face.add_argument("feeling", choices=get_args(Emotion), help="表情的名稱")
    face.add_argument("words", nargs="?", default="", help="用英文描述，沒寫就用原本的描述")

    hand = commands.add_parser("hand", help="替做好的角色畫另一種手勢，左右手一起")
    hand.add_argument("person", help="做好的角色")
    hand.add_argument("shape", choices=sorted(SHAPES), help="手勢的名稱")
    hand.add_argument("words", nargs="?", default="", help="用英文描述，沒寫就用內建的描述")

    same = commands.add_parser("hands", help="沿用另一個做好的角色的手勢圖，只重接手腕，不用畫")
    same.add_argument("person", help="做好的角色")
    same.add_argument("other", help="已經有手勢圖的角色")

    pick = commands.add_parser("pick", help="從畫好的四張圖挑一張")
    pick.add_argument("name")
    pick.add_argument("number", type=int, help="choices.png 上的編號")

    put_on = commands.add_parser("wear", help="把同一個人另一張圖上的部位變成可以穿脫的衣服")
    put_on.add_argument("person")
    put_on.add_argument("other", help="另一張圖，要已經拆完全身")
    put_on.add_argument("outfit", help="這套衣服的名稱，例如 shoes")
    put_on.add_argument("parts", nargs="+", help="部位，例如 shoes legwear")

    run = commands.add_parser("run", help="做完所有排好的工作，角色做好會自動建成版本並畫出姿勢")
    run.add_argument("--report", action="store_true", help=argparse.SUPPRESS)
    redo = commands.add_parser("redo", help="回到某一步重做")
    redo.add_argument("name")
    redo.add_argument("step", choices=[*PERSON, "wear"])
    redo.add_argument("--drawing", type=Path, help="改用這份描述，例如多加一種表情")
    commands.add_parser("retry", help="失敗太多次的工作，從失敗的那一步接著做")

    build = commands.add_parser("build", help="重新建出一個版本，不用再畫圖或編譯")
    build.add_argument("name")
    build.add_argument(
        "--gesture", action="append", default=[], choices=sorted(DRAWN), help="重新計算這個動作"
    )
    for name, text in (
        ("review", "畫出所有姿勢，並跟使用中的版本比對"),
        ("try", "開視窗親自試每個動作、表情和穿搭，不會改到使用中的版本"),
        ("approve", "看過畫面，這個版本可以用"),
        ("reject", "看過畫面，這個版本不能用"),
        ("publish", "換上核准過的版本"),
    ):
        command = commands.add_parser(name, help=text)
        first = "版本編號的前幾個字，至少六個"
        command.add_argument("version", help=first + ("，或角色的名稱" if name == "try" else ""))
        if name in ("approve", "reject"):
            command.add_argument("--note", default="", help="原因或備註")
    commands.add_parser("rollback", help="回到上一版")
    commands.add_parser("list", help="列出每個角色做到哪裡，以及所有版本")
    return parser


if __name__ == "__main__":
    sys.exit(main())
