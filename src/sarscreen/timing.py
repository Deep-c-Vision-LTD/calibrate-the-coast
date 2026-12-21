"""End-to-end timing harness on one machine (ANALYSIS_RULE_v2.md sections 8.8-8.10).

End to end = from the call that decodes the first JPEG a pipeline needs (file
already in the OS page cache) to merged, post-filtered detections in scene
coordinates in host memory. Included: decode of every polarisation the
pipeline uses, the whole screen (land mask, CFAR and scoring, or classifier /
detector-pass forward passes) and the threshold comparison, window cropping,
host-to-device copies, detector passes, NMS and device-to-host copies, merge
and post-filter. Excluded: model loading, warm-up, offline calibration,
evaluation.

Protocol: one discarded warm-up run per pipeline, then ``repeats`` timed runs
per (pipeline, scene), the order of all (pipeline, scene) pairs shuffled per
repeat round with seed 7; 1-minute load average < 2.0 before each round;
``sync`` (``torch.mps.synchronize``) at every stage boundary; thread counts
fixed at 10. Reported: per-scene median and IQR. GPU sessions must run inside
``mpslock.mps_lock`` for their whole duration.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable, Optional, Sequence

import numpy as np

from . import rule
from .evaluate import median_iqr

STAGES = ("decode", "screen", "detector", "merge")


class Stopwatch:
    """Stage timer; calls ``sync`` before reading the clock at each stage boundary."""

    def __init__(self, sync: Optional[Callable[[], None]] = None):
        self.sync = sync
        self.times = {s: 0.0 for s in STAGES}
        self._t_start: Optional[float] = None
        self._t_end: Optional[float] = None

    @contextmanager
    def stage(self, name: str):
        if self.sync is not None:
            self.sync()
        t0 = time.perf_counter()
        if self._t_start is None:
            self._t_start = t0
        try:
            yield
        finally:
            if self.sync is not None:
                self.sync()
            t1 = time.perf_counter()
            self.times[name] = self.times.get(name, 0.0) + (t1 - t0)
            self._t_end = t1

    @property
    def total(self) -> float:
        if self._t_start is None or self._t_end is None:
            return 0.0
        return self._t_end - self._t_start

    def result(self) -> dict:
        d = dict(self.times)
        d["total"] = self.total
        return d


def mps_sync() -> None:
    import torch

    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def set_threads(n: int = rule.TIMING_THREADS) -> None:
    import cv2

    cv2.setNumThreads(n)
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


def load_average() -> float:
    return float(os.getloadavg()[0])


def wait_for_load(max_load: float = rule.TIMING_MAX_LOADAVG, poll_s: float = 15.0, timeout_s: float = 1800.0,
                  log: Callable[[str], None] = print) -> float:
    t0 = time.monotonic()
    la = load_average()
    while la >= max_load:
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"1-minute load average still {la:.2f} >= {max_load}")
        log(f"load average {la:.2f} >= {max_load}; waiting")
        time.sleep(poll_s)
        la = load_average()
    return la


def warm_page_cache(paths: Sequence[str | os.PathLike], chunk: int = 1 << 24) -> int:
    """Read files once so that timed decodes start from the OS page cache."""
    n = 0
    for p in paths:
        with open(p, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                n += len(b)
    return n


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # pragma: no cover - environment dependent
        return f"unavailable: {type(e).__name__}"


def environment_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "load_average": os.getloadavg(),
    }
    if platform.system() == "Darwin":
        info["cpu_brand"] = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["mem_bytes"] = _cmd(["sysctl", "-n", "hw.memsize"])
        info["power_source"] = _cmd(["pmset", "-g", "ps"]).splitlines()[:1]
        lp = [ln.strip() for ln in _cmd(["pmset", "-g"]).splitlines() if "lowpowermode" in ln.lower()]
        info["low_power_mode"] = lp
    for mod in ("numpy", "scipy", "cv2", "torch", "ultralytics"):
        try:
            m = __import__(mod)
            info[f"{mod}_version"] = getattr(m, "__version__", "?")
        except ImportError:
            info[f"{mod}_version"] = None
    return info


Pipeline = Callable[[object], tuple[object, dict]]


def run_session(pipelines: dict, scenes: Sequence, repeats: int = rule.TIMING_REPEATS,
                warmup: int = rule.TIMING_WARMUP, seed: int = rule.TIMING_ORDER_SEED,
                max_load: Optional[float] = rule.TIMING_MAX_LOADAVG, log: Callable[[str], None] = print,
                keep_outputs: bool = False) -> dict:
    """Time every pipeline on every scene.

    pipelines: {name: fn(scene) -> (output, stage_times)} where stage_times is
    ``Stopwatch.result()``. Returns raw runs, per-(pipeline, scene) summaries
    and the environment."""
    names = list(pipelines)
    for name in names:
        for _ in range(warmup):
            pipelines[name](scenes[0])
    rng = np.random.default_rng(seed)
    pairs = [(n, s) for n in names for s in scenes]
    runs = defaultdict(list)
    outputs = {}
    loads = []
    for r in range(repeats):
        if max_load is not None:
            loads.append(wait_for_load(max_load, log=log))
        for pi in rng.permutation(len(pairs)):
            n, s = pairs[pi]
            out, times = pipelines[n](s)
            times = dict(times)
            times["round"] = r
            runs[(n, s)].append(times)
            if keep_outputs and r == 0:
                outputs[(n, s)] = out
    summary = {}
    for (n, s), lst in runs.items():
        summary.setdefault(n, {})[str(s)] = {
            "total": median_iqr([t["total"] for t in lst]),
            **{st: median_iqr([t.get(st, 0.0) for t in lst]) for st in STAGES},
        }
    return {"runs": {f"{n}|{s}": v for (n, s), v in runs.items()}, "summary": summary,
            "round_loads": loads, "environment": environment_info(), "outputs": outputs}


def medians(summary: dict, pipeline: str) -> dict:
    """{scene key (str): median total seconds} for one pipeline of a session summary."""
    return {s: v["total"]["median"] for s, v in summary[pipeline].items()}
