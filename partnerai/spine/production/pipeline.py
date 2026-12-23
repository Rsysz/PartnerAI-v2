"""C1 and C2 · Work through the queue until every job is finished or needs somebody."""

import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

from . import rigging, splitting
from .jobs import CANDIDATES, TRIES, Job, Queue, load
from .stops import Blocked, Stopped
from .work import Work

STEPS: dict[str, Callable[[Work], None]] = {
    "paint": splitting.paint,
    "finish": splitting.finish,
    "full": splitting.full,
    "head_box": splitting.head_box,
    "head": splitting.head,
    "measure": splitting.measure,
    "plan": splitting.plan,
    "faces": splitting.faces,
    "touchup": splitting.touchup,
    "assemble": rigging.assemble,
    "propose": rigging.propose,
    "build": rigging.build,
    "pack": rigging.pack,
    "wear": splitting.put_on,
}
PAINTS = ("paint", "finish", "full", "head", "measure", "faces")
"""These need the graphics card, the others only the processor."""
WORDS = {
    "paint": "畫圖",
    "finish": "細修和畫頭",
    "full": "拆全身",
    "head_box": "找出頭",
    "head": "拆頭",
    "measure": "測頭的深度",
    "plan": "安排圖層",
    "faces": "畫表情",
    "touchup": "修圖層",
    "assemble": "組部件",
    "propose": "放骨頭",
    "build": "編譯骨架",
    "pack": "排貼圖",
    "wear": "交給她穿",
}
SETTINGS = ("CONFIG_", "ASSEMBLE_ALT_")
"""What rig-c says when the settings are wrong. Another painting would not help."""


def run(
    queue: Queue, start: Callable[[Path], Work], review: Callable[[Path], str], batch: str = ""
) -> list[dict[str, str]]:
    """Check the queue again after each job. He may have picked a picture or ordered more."""
    made: dict[Path, Job] = {}
    if batch:
        for where in queue.jobs():
            job = load(where)
            if job.batch == batch and (job.done or job.choose or job.tries >= TRIES):
                made[where] = job
    while waiting := [w for w in queue.waiting() if load(w) != made.get(w)]:
        where = waiting[0]
        work = start(where)
        work.job.batch = batch
        make(work, review)
        if work.stop():
            return []
        if not work.changed():
            made[where] = work.job
    return [_result(w.name, job) for w, job in made.items() if not (job.garment and job.done)]


def _result(name: str, job: Job) -> dict[str, str]:
    if job.done:
        return {"name": name, "state": "made", "version": job.version}
    if job.choose:
        return {"name": name, "state": "choose"}
    again = (
        "先執行 npm run character -- retry，再叫我繼續做"
        if job.tries >= TRIES
        else "處理好再叫我繼續做"
    )
    return {"name": name, "state": "stuck", "problem": f"{job.error[:250]}。{again}"}


def make(work: Work, review: Callable[[Path], str] | None = None) -> bool:
    """False when it stopped before the end. The job says why, and what to do is up to the user."""
    where = work.where
    while not (job := work.job).done:
        if job.choose or work.stop():
            return False
        step = job.step
        number = job.steps.index(step) + 1
        work.place = f"{where.name}：{WORDS[step]}（{number}/{len(job.steps)}）"
        paints = step in PAINTS and (step != "faces" or bool(job.drawing.faces))
        try:
            with work.tools.studio.open(work.waits) if paints else nullcontext():
                if work.stop() or work.changed():
                    return False
                work.tell(work.place)
                began = time.monotonic()
                STEPS[step](work)
                # A shutdown while drawing the review must leave the person in the queue.
                if step == "pack" and review and not work.changed():
                    work.go_on()
                    work.tell(f"{where.name}：建版本、畫姿勢")
                    try:
                        job.version = review(where)
                    except (ValueError, OSError) as err:
                        raise Blocked(f"沒有建成版本：{err}") from err
        except Stopped:
            if work.stop() or work.changed():
                return False
            continue
        except Exception as err:
            known = isinstance(err, RuntimeError | ValueError | OSError)
            problem = f"{step}：{err if known else repr(err)}"[:500]
            print(f"{where.name}：{problem}", file=sys.stderr)
            job.error, job.failed = problem, step
            # A garment has its painting chosen by the user, and nothing outside this program
            # gets better with another painting. Everything finished stays.
            stays = job.garment or isinstance(err, Blocked | OSError)
            if stays or any(word in problem for word in SETTINGS):
                work.save()
                return False
            job.tries, job.seed, job.step = job.tries + 1, job.seed + CANDIDATES, job.steps[0]
            if not work.save() or job.tries >= TRIES:
                return False
            continue
        print(f"{where.name}：{step} 好了，{time.monotonic() - began:.0f} 秒", flush=True)
        job.error = job.failed = ""
        if not job.choose:
            job.done = number == len(job.steps)
            job.step = step if job.done else job.steps[number]
        if not work.save():
            return False
    return True
