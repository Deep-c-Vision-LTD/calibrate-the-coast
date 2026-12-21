"""Shared MPS lock: an atomic mkdir lock that other local GPU jobs also use.

Protocol (PLAN.md section 10): take the lock by creating the directory, wait
while it exists, release it in a ``finally`` block, never break another job's
lock. Only the bare directory is created and removed (no files are written
inside it), so the lock stays compatible with the other jobs that use it.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from . import rule


class LockBusy(RuntimeError):
    pass


@contextmanager
def mps_lock(path: str | os.PathLike = rule.MPS_LOCK, wait: bool = True, poll_s: float = 30.0,
             timeout_s: Optional[float] = None, log: Callable[[str], None] = print):
    """Hold the MPS lock for the duration of the ``with`` block."""
    p = Path(path)
    if not p.parent.is_dir():
        raise FileNotFoundError(f"lock parent folder missing: {p.parent} (not created here)")
    t0 = time.monotonic()
    announced = False
    while True:
        try:
            os.mkdir(p)
            break
        except FileExistsError:
            if not wait:
                raise LockBusy(f"MPS lock busy: {p}")
            if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"MPS lock still held after {timeout_s} s: {p}")
            if not announced:
                log(f"waiting for MPS lock {p}")
                announced = True
            time.sleep(poll_s)
    try:
        yield p
    finally:
        try:
            os.rmdir(p)
        except FileNotFoundError:
            log(f"warning: MPS lock {p} vanished while held")
