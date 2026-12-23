"""C1 and C2 · Runs the steps of one job until it is finished or needs somebody."""

import sys
import time
from collections.abc import Callable
from contextlib import nullcontext

from . import rigging, splitting
from .jobs import CANDIDATES, TRIES
from .stops import Blocked, Stopped
from .work import Work

STEPS: dict[str, Callable[[Work], None]] = {
    "paint": splitting.paint,
    "full": splitting.full,
    "head_box": splitting.head_box,
    "head": splitting.head,
    "plan": splitting.plan,
    "faces": splitting.faces,
    "touchup": splitting.touchup,
    "assemble": rigging.assemble,
    "propose": rigging.propose,
    "build": rigging.build,
    "pack": rigging.pack,
    "wear": splitting.put_on,
}
PAINTS = ("paint", "full", "head", "faces")
"""These need the graphics card, the others only the processor."""
WORDS = {
    "paint": "畫圖",
    "full": "拆全身",
    "head_box": "找出頭",
    "head": "拆頭",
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


def make(work: Work) -> bool:
    """False when it stopped before the end. The job says why, and what to do is up to the user."""
    where = work.where
    while not (job := work.job).done:
        if job.choose:
            return False
        step = job.step
        number = job.steps.index(step) + 1
        work.place = f"{where.name}：{WORDS[step]}（{number}/{len(job.steps)}）"
        paints = step in PAINTS and (step != "faces" or bool(job.drawing.faces))
        try:
            with work.tools.studio.open(work.waits) if paints else nullcontext():
                work.tell(work.place)
                began = time.monotonic()
                STEPS[step](work)
        except Stopped:
            if work.stop():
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
            work.save()
            if work.job.tries >= TRIES:
                return False
            continue
        print(f"{where.name}：{step} 好了，{time.monotonic() - began:.0f} 秒", flush=True)
        job.error = job.failed = ""
        if not job.choose:
            job.done = number == len(job.steps)
            job.step = step if job.done else job.steps[number]
        work.save()
    return True
