"""C1 and C2 · Runs the steps of one job until it is finished or needs somebody."""

import sys
import time
from collections.abc import Callable

from . import rigging, splitting
from .jobs import CANDIDATES, TRIES, save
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
SETTINGS = ("CONFIG_", "ASSEMBLE_ALT_")
"""What rig-c says when the settings are wrong. Another painting would not help."""


def make(work: Work) -> bool:
    """False when it stopped before the end. The job says why, and what to do is up to the user."""
    job, where = work.job, work.where
    while not job.done:
        if job.choose:
            return False
        step, began = job.step, time.monotonic()
        try:
            STEPS[step](work)
        except Stopped:
            return False
        except Exception as err:
            known = isinstance(err, RuntimeError | ValueError | OSError)
            problem = f"{step}：{err if known else repr(err)}"[:500]
            print(f"{where.name}：{problem}", file=sys.stderr)
            job.error, job.failed = problem, step
            # A garment has its painting chosen by the user, and nothing outside this program
            # gets better with another painting. Everything finished stays.
            stays = job.garment or isinstance(err, Blocked | OSError)
            if stays or any(word in problem for word in SETTINGS):
                save(where, job)
                return False
            job.tries, job.seed, job.step = job.tries + 1, job.seed + CANDIDATES, job.steps[0]
            save(where, job)
            if job.tries >= TRIES:
                return False
            continue
        print(f"{where.name}：{step} 好了，{time.monotonic() - began:.0f} 秒", flush=True)
        job.error = job.failed = ""
        following = job.steps.index(step) + 1
        if not job.choose:
            job.done = following == len(job.steps)
            job.step = step if job.done else job.steps[following]
        save(where, job)
    return True
