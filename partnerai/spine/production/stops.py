"""C2 · Reasons to resume production at the current step."""


class Stopped(Exception):
    """The user returned. Start the unfinished step again next time."""


class Blocked(RuntimeError):
    """A new seed cannot fix a locked file (EPERM) or a failed See-through split.

    Wait for someone to fix the environment, then resume here and keep earlier work.
    """
