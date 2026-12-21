"""The timing harness of the speed test (code round R7, P2-10 of xview3_dev/PHASE2_PLAN.md, for steps P2-33 and P2-35;
rule section 8 items 9 and 10; QD1, DEC21 items 3 to 6, DEC31 items 3, 4 and 7). The order of the timed runs, the
append-only session file, the loop of warm-ups, rounds and runs, the checks of the file and its per-place medians, the
earlier session files of an opening, the conditions of section 8.9, the process list and the 10-minute load trace. No
torch, no labels, no clock and no machine reader of its own: the pipelines, the readers and the clock come from the
script (scripts/x_timing.py).

A scene is named by its place k (1 to 10) in the timing subset, never by its T scene ID (the start line of the session
file, written by the script, maps k to the ID: place k = index + 1 of its "scenes").
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from . import evaluate, rule, rule_v3, timing, xp2run, xrun

TRACE_S = 600  # DEC21 item 5: a 10-minute load trace before session and cpu ...
TRACE_EVERY_S = 5  # ... read every 5 s (the P2-02 trace), so 121 readings ...
TOP_EVERY_S = 60  # ... and the top processes once a minute
TRACE_MEDIAN_BELOW = 1.5  # DEC21 item 5: the session starts only if the trace median is below 1.5
FLAGGED = ("mediaanalysisd", "mds", "mdworker")  # DEC21 item 5: flagged when a top name starts with one of these
LOAD_WAIT_S = 1800  # QD1: a load wait over 30 minutes voids the session (timing.wait_for_load)
LOAD_POLL_S = 15  # timing.wait_for_load: the load is read again every 15 s
THREADS_AS_S8_9 = (10, 14)  # DEC21 item 3, DEC31 item 3: (torch, OpenCV) threads after timing.set_threads(10)
LINE_KINDS = ("start", "warmup", "round", "run", "check", "void", "end")  # the "kind" of every session line


def timing_order(rows: Sequence[str], scenes: Sequence, *, repeats: int = rule_v3.TIMING_REPEATS,
                 seed: int = rule_v3.TIMING_ORDER_SEED) -> list:
    """[(round, row, scene)]: the order of the timed calls of timing.run_session (rule section 8.9, QD1): one
    numpy.random.default_rng(seed), pairs = [(row, scene) for row in rows for scene in scenes], and for each of the
    ``repeats`` rounds its own permutation of the pairs. The script passes the places 1 to 10 as ``scenes``. ``rows``
    must be timed rows in Table I order (row 4o is not timed, rule section 8.9): else xrun.RunRefused."""
    timed = [r for r in rule_v3.TABLE_ROWS if r not in rule_v3.UNTIMED_ROWS]
    for r in rows:
        if r not in timed:
            raise xrun.RunRefused(f"row {r} is not timed (rule section 8.9: the rows of Table I but 4o)")
    if list(rows) != [r for r in timed if r in rows]:
        raise xrun.RunRefused("the timed rows are given once each and in Table I order")
    rng = np.random.default_rng(seed)
    pairs = [(r, s) for r in rows for s in scenes]
    return [(k, *pairs[i]) for k in range(repeats) for i in rng.permutation(len(pairs))]


class SessionFile:
    """The append-only session file of one session or cpu run (QD1 "logged"). ``SessionFile(path)``: after
    xrun.guard_path, os.open(O_WRONLY | O_CREAT | O_EXCL | O_APPEND, 0o644), so an existing name is refused
    (FileExistsError) and never written. ``append(obj)`` writes one JSON line (sorted keys, no spaces, no NaN) with
    os.write and os.fsync and keeps a running SHA-256 and byte count of what it wrote; a short write raises OSError.
    No seek, no truncate, no rewrite. ``final()``, before ``close()``: the descriptor and the path must name the same
    file and the bytes at the path must hash to the running hash, else the stop result_file_changed; it returns those
    bytes. ``path`` is the file's path, ``bytes`` the count written."""

    def __init__(self, path: Path):
        self.path = xrun.guard_path(path, "session file")
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
        self._sha, self.bytes = hashlib.sha256(), 0

    def append(self, obj: Mapping) -> None:
        data = (json.dumps(xrun.jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
            "ascii")
        n = os.write(self._fd, data)
        if n != len(data):
            raise OSError(f"short write to the session file ({n} of {len(data)} bytes)")
        os.fsync(self._fd)
        self._sha.update(data)
        self.bytes += n

    def close(self) -> None:
        os.close(self._fd)

    def final(self) -> bytes:
        held, data = os.fstat(self._fd), None
        try:
            now = os.stat(self.path)
            if (now.st_dev, now.st_ino) == (held.st_dev, held.st_ino):
                data = self.path.read_bytes()
        except OSError:
            pass
        expected, found = self._sha.hexdigest(), (None if data is None else xrun.sha256_bytes(data))
        if found != expected:
            key = f"{xrun.RESULTS_ROOT_REL}/{self.path.parent.name}/{self.path.name}"
            raise xrun.RunStop(f"the session file {self.path.name} is no longer the file this command wrote (moved, "
                               f"replaced or changed): stop and ask the author", record_fields={
                                   "reason": "result_file_changed",
                                   "files": [{"name": key, "expected": expected, "found": found}]})
        return data


def wait_load(*, loadavg: Callable[[], Sequence[float]], clock: Callable[[], float], sleep: Callable[[float], None],
              log: Callable[[str], None], max_load: float = rule.TIMING_MAX_LOADAVG, poll_s: float = LOAD_POLL_S,
              timeout_s: float = LOAD_WAIT_S) -> float:
    """timing.wait_for_load with injected readers (it calls time and os itself): ``loadavg()`` as os.getloadavg, its
    first value the 1-minute load; while that is >= max_load (2.0, rule section 8.9) it logs, sleeps poll_s and reads
    again, and raises TimeoutError once more than timeout_s (1,800 s, QD1) passed on ``clock``. Returns the load."""
    t0 = clock()
    la = float(loadavg()[0])
    while la >= max_load:
        if clock() - t0 > timeout_s:
            raise TimeoutError(f"1-minute load average still {la:.2f} >= {max_load}")
        log(f"load average {la:.2f} >= {max_load}; waiting")
        sleep(poll_s)
        la = float(loadavg()[0])
    return la


def run_timing(pipelines: Mapping[str, Callable], scenes: Sequence, order: Sequence[tuple], *, out: SessionFile,
               before_run: Callable, wait: Callable, conditions: Callable, threads: Callable, check: Callable,
               at: dict, extra: Optional[Callable[[], Mapping]] = None) -> dict:
    """The warm-ups, rounds and runs of one session (rule section 8.9, QD1, DEC31 items 3 and 4) after the start line
    that the script wrote. ``pipelines`` {row: fn(scene) -> (output, stage_times of timing.Stopwatch.result())};
    ``scenes`` the TimedScenes in place order (place k = scenes[k - 1]); ``order`` = timing_order(rows, places)
    with entries (round, row, place); ``out`` the SessionFile; ``before_run(row, scene)`` outside the timed region
    (page cache, threads); ``wait()`` -> the 1-minute load (TimeoutError after 30 minutes); ``conditions()`` -> the
    dict of xnet.run_conditions; ``threads()`` -> (torch, OpenCV) thread counts; ``check(row, scene, output)`` -> the
    dict of xtiming.check_outputs; ``at`` the end fields of the command (ctx.end), where at["at"] = {"round", "row",
    "place"} names the run under way and is removed after it (round "warmup" for a warm-up); ``extra()`` -> a dict
    whose items go on the run line (the cpu step's NNPACK check and {"nnpack": False}: DEC21 item 4, "logs it per
    run"; review finding C3), None for none; the line's own fields win over a key of the same name.

    First one untimed warm-up per pipeline on scenes[0], in pipelines order (a warmup line each; no extra). Then per
    round: wait() (TimeoutError: void "load_wait"), conditions() (not "conditions_met": void "conditions"), a round
    line, and its runs in ``order``: before_run, the timed call, threads() (not THREADS_AS_S8_9: void "threads"),
    extra(), a run line, and in round 0 check() with a check line; an exact value that is not true is the stop
    timed_output_differs (QD5 (a)). An end line at the end. Returns {"void": None, "runs": n}, or after a void line
    {"void": reason, "rounds_done", "runs_done"}; nothing else is caught."""
    for row, fn in pipelines.items():
        at["at"] = {"round": "warmup", "row": row, "place": 1}
        before_run(row, scenes[0])
        fn(scenes[0])
        out.append({"kind": "warmup", "row": row, "place": 1})
        del at["at"]
    runs = 0
    for done, k in enumerate(dict.fromkeys(r for r, _, _ in order)):
        try:
            load = wait()
        except TimeoutError:
            return _void(out, at, "load_wait", done, runs)
        power = conditions()
        if power.get("conditions_met") is not True:
            return _void(out, at, "conditions", done, runs)
        out.append({"kind": "round", "round": k, "load_1min": load, "power": power.get("power_source")})
        for _, row, place in (x for x in order if x[0] == k):
            scene = scenes[place - 1]
            at["at"] = {"round": k, "row": row, "place": place}
            before_run(row, scene)
            output, times = pipelines[row](scene)
            counts = tuple(threads())
            if counts != THREADS_AS_S8_9:
                return _void(out, at, "threads", done, runs)
            more = {} if extra is None else dict(extra())  # outside the timed call (DEC21 item 4)
            out.append({**more, "kind": "run", "round": k, "row": row, "place": place,
                        **{s: times[s] for s in ("total", *timing.STAGES)}, "threads": list(counts)})
            runs += 1
            if k == 0:
                res = check(row, scene, output)
                out.append({"kind": "check", "row": row, "place": place, "exact": res["exact"],
                            "logged": res["logged"]})
                bad = [name for name, v in res["exact"].items() if v is not True]
                if bad:
                    raise xrun.RunStop(f"the timed run of row {row} at place {place} of the timing subset gives "
                                       f"another {', '.join(bad)} than the evaluated pipeline (QD5 (a)): stop and ask "
                                       f"the author", record_fields={
                                           "reason": "timed_output_differs", "row": row, "place": place, "check": bad,
                                           "session_file": out.path.name})
            del at["at"]
    out.append({"kind": "end", "runs": runs})
    return {"void": None, "runs": runs}


def _void(out: SessionFile, at: dict, reason: str, rounds_done: int, runs_done: int) -> dict:
    """A void session (QD1, DEC31 items 3 and 4): its line, no end line; restarted whole later."""
    at.pop("at", None)
    out.append({"kind": "void", "reason": reason, "rounds_done": rounds_done, "runs_done": runs_done})
    return {"void": reason, "rounds_done": rounds_done, "runs_done": runs_done}


def read_session(lines: Sequence[Mapping], kind: str) -> None:
    """Checks the parsed lines of a session file (``kind`` "timing_session", 5 rounds, or "timing_cpu", 1 round, both
    with seed 7): one start line first; one warmup line per row in the start line's order, at place 1; per round a
    round line and the run lines exactly in timing_order(rows, places, repeats, seed); every run line of a cpu file
    with nnpack False and no run line of a session file with nnpack (DEC21 item 4: NNPACK off logged per run; review
    finding C3); a check line after every run of round 0 with every exact value true; an end line last with the
    number of runs; nothing else (no void line). Else ValueError whose text names the line number and the field,
    never a value."""
    if kind not in ("timing_session", "timing_cpu"):
        raise ValueError("the kind of a session file is timing_session or timing_cpu")
    repeats = rule_v3.TIMING_REPEATS if kind == "timing_session" else 1

    def bad(i: int, field: str, why: str = "") -> ValueError:
        return ValueError(f"line {i + 1}: field {field}" + (f": {why}" if why else ""))

    start = lines[0] if lines else None
    if not isinstance(start, Mapping) or start.get("kind") != "start":
        raise bad(0, "kind", "no start line first")
    rows, scenes = start.get("rows"), start.get("scenes")
    if not isinstance(rows, list) or not all(isinstance(r, str) for r in rows):
        raise bad(0, "rows")
    if not isinstance(scenes, list) or not scenes:
        raise bad(0, "scenes")
    for field, want in (("repeats", repeats), ("seed", rule_v3.TIMING_ORDER_SEED)):
        if start.get(field) != want:
            raise bad(0, field)
    try:
        order = timing_order(rows, range(1, len(scenes) + 1), repeats=repeats, seed=rule_v3.TIMING_ORDER_SEED)
    except xrun.RunRefused:
        raise bad(0, "rows") from None
    want = [("warmup", {"row": r, "place": 1}) for r in rows]
    for k in range(repeats):
        want.append(("round", {"round": k}))
        for _, r, p in (x for x in order if x[0] == k):
            want.append(("run", {"round": k, "row": r, "place": p}))
            want += [("check", {"row": r, "place": p})] if k == 0 else []
    want.append(("end", {"runs": len(order)}))
    for i, (line_kind, fields) in enumerate(want, start=1):
        line = lines[i] if i < len(lines) else None
        if line is None:
            raise bad(i, "kind", "the line is missing")
        if not isinstance(line, Mapping) or line.get("kind") != line_kind:
            raise bad(i, "kind")
        for field, v in fields.items():
            if line.get(field) != v:
                raise bad(i, field)
        for field in (("total", *timing.STAGES) if line_kind == "run" else ()):
            if type(line.get(field)) not in (int, float):
                raise bad(i, field)
        if line_kind == "run" and (line.get("nnpack") is not False if kind == "timing_cpu" else "nnpack" in line):
            raise bad(i, "nnpack")
        exact = line.get("exact") if line_kind == "check" else {}
        if not isinstance(exact, Mapping) or any(v is not True for v in exact.values()):
            raise bad(i, "exact", "not every exact check is true")
    if len(lines) > len(want) + 1:
        raise bad(len(want) + 1, "kind", "a line after the end line")


def summarise(lines: Sequence[Mapping]) -> dict:
    """The per-place medians of a session file that read_session accepted (rule section 8.9: T_{row, k} = median):
    {"scenes": the start line's scenes, "rows", "T": {row: {k: median total}}, "runs": {row: {k: evaluate.median_iqr
    of the totals}}, "stages": {row: {stage: {k: median}}}, "stages_label"} with k the int place 1 to 10; the stage
    medians are labelled "per-stage medians" and are no split of T."""
    start = lines[0]
    rows, places = list(start["rows"]), range(1, len(start["scenes"]) + 1)
    got = {r: {s: {k: [] for k in places} for s in ("total", *timing.STAGES)} for r in rows}
    for x in lines:
        if x["kind"] == "run":
            for s in ("total", *timing.STAGES):
                got[x["row"]][s][x["place"]].append(x[s])
    runs = {r: {k: evaluate.median_iqr(v) for k, v in got[r]["total"].items()} for r in rows}
    return {"scenes": list(start["scenes"]), "rows": rows,
            "T": {r: {k: m["median"] for k, m in runs[r].items()} for r in rows}, "runs": runs,
            "stages": {r: {s: {k: evaluate.median_iqr(v)["median"] for k, v in got[r][s].items()}
                           for s in timing.STAGES} for r in rows},
            "stages_label": "per-stage medians"}


def earlier_sessions(folder: Path, prefix: str, *, exclude) -> dict:
    """{name: {"sha256", "bytes", "last_line", "reason", "rounds", "runs"}} of every file <prefix>*.jsonl of ``folder``
    but the name ``exclude`` (None: none left out), each read once (QD1, DEC31 item 4: "with its checksum and how far
    it got"): last_line = the "kind" of the last line when it parses as a JSON object, None for an empty file,
    "unreadable" otherwise; reason = the reason of a void line, else None; rounds and runs = the number of lines of
    kind "round" and of kind "run" among the lines that parse as JSON objects (review finding C5). The folder goes
    through xrun.guard_path."""
    out = {}
    for p in sorted(xrun.guard_path(folder, "results folder").glob(f"{prefix}*.jsonl")):
        if p.name == exclude:
            continue
        data = p.read_bytes()
        objs = []
        for raw in data.splitlines():
            try:
                objs.append(json.loads(raw))
            except ValueError:
                objs.append(None)
        kind = objs[-1].get("kind") if objs and isinstance(objs[-1], dict) else None
        voids = [o.get("reason") for o in objs if isinstance(o, dict) and o.get("kind") == "void"]
        kinds = [o.get("kind") for o in objs if isinstance(o, dict)]
        out[p.name] = {"sha256": xrun.sha256_bytes(data), "bytes": len(data),
                       "last_line": None if not data else (kind if isinstance(kind, str) else "unreadable"),
                       "reason": voids[-1] if voids else None, "rounds": kinds.count("round"),
                       "runs": kinds.count("run")}
    return out


def preflight(*, machine: Mapping, macos: Mapping, powermode: Mapping, conditions: Mapping, lock_present: bool,
              processes: Sequence[str]) -> list:
    """The refusal texts of the conditions of rule section 8.9 (empty: all hold); pure. ``machine`` of
    xp2run.read_machine, ``macos`` of xrun.macos_build, ``powermode`` of xp2run.read_powermode, ``conditions`` of
    xnet.run_conditions, ``lock_present`` = os.path.lexists of the MPS lock folder, ``processes`` of parse_ps."""
    out = []
    if machine.get("matches_s8_9") is not True:
        out.append(f"the machine is not the one of rule section 8.9 ({rule_v3.TIMING_MACHINE}): found "
                   f"{machine.get('chip')}, {machine.get('cpu_cores')} CPU cores ({machine.get('performance_cores')} "
                   f"performance, {machine.get('efficiency_cores')} efficiency), {machine.get('memory_gib')} GiB")
    if macos.get("matches_s8_9") is not True:
        out.append(f"macOS {macos.get('product_version')} (build {macos.get('build')}) is not {rule_v3.TIMING_OS} of "
                   f"rule section 8.9 (QD7): ask the author")
    if powermode.get("powermode") != "2":
        out.append(f"pmset powermode is {powermode.get('powermode')}, not 2 (DEC21 item 6): ask the author")
    if conditions.get("on_mains") is not True:
        out.append(f"not on mains power (power source {conditions.get('power_source')}; rule section 8.9)")
    if conditions.get("low_power_mode") is not False:
        out.append("Low Power Mode is on or cannot be read (rule section 8.9)")
    if lock_present:
        out.append("the MPS lock folder is there, so another job holds it or a killed run left it; the author decides "
                   "about the folder")
    if processes:
        out.append(f"{len(processes)} other process(es) of the project run ({', '.join(processes)}): end them first")
    return out


def parse_ps(ok: bool, text: str, *, me: int) -> list:
    """The other processes of the project in the output of ``ps -A -o pid=,ppid=,args=`` (xp2run.system_output gives
    ``ok`` and ``text``): the base name of the first argument of each process that is a file of the project's scripts
    folder or is pytest, this process (pid ``me``), its ancestors and its own caffeinate left out. ``caffeinate CMD``
    becomes CMD and leaves a child that is named caffeinate and has the whole command line (seen on this Mac on 20 Dec
    2026); the caffeinate of another process counts. An unreadable list is a refusal (fail closed). Only base names
    leave the function."""
    def refused() -> xrun.RunRefused:
        return xrun.RunRefused("the process list cannot be read (ps): nothing is timed")

    if not ok:
        raise refused()
    table = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if parts and (len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit())):
            raise refused()
        if parts:
            table.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) == 3 else ""))
    parent, mine, pid = {p: pp for p, pp, _ in table}, {me}, me
    while pid in parent and parent[pid] not in mine:
        pid = parent[pid]
        mine.add(pid)
    mine |= {p for p, pp, args in table if pp == me and os.path.basename(args.split(" ", 1)[0]) == "caffeinate"}
    scripts = {p.name for p in (xrun.REAL_PROJECT / "scripts").iterdir() if p.is_file()}
    out = []
    for p, _, args in table:
        hit = next((n for n in map(os.path.basename, args.split()) if n in scripts or n == "pytest"), None)
        if p not in mine and hit is not None:
            out.append(hit)
    return out


def load_trace(*, loadavg: Callable[[], Sequence[float]], clock: Callable[[], float], sleep: Callable[[float], None],
               top: Callable, log: Callable[[str], None]) -> dict:
    """The 10-minute load trace of DEC21 item 5: 121 readings of the 1-minute load every 5 s on ``clock``, and every
    60 s ``top()`` -> [(base name, cpu)] or "unreadable". Returns {"median", "min", "max", "n", "flagged", "top"}; a
    median of 1.5 or more is a refusal (postpone and ask the author)."""
    every = TOP_EVERY_S // TRACE_EVERY_S
    t0, loads, tops = clock(), [], []
    for i in range(TRACE_S // TRACE_EVERY_S + 1):
        ahead = t0 + i * TRACE_EVERY_S - clock()
        if ahead > 0:
            sleep(ahead)
        loads.append(float(loadavg()[0]))
        if i % every == 0:
            got = top()
            tops.append("unreadable" if got == "unreadable" else [[xp2run._raw(str(n)), float(c)] for n, c in got])
            if i:
                log(f"load trace, minute {i // every} of {TRACE_S // TOP_EVERY_S}: 1-minute load {loads[-1]:.2f}")
    flagged = sorted({n for t in tops if t != "unreadable" for n, _ in t if n.startswith(FLAGGED)})
    median = float(np.median(loads))
    if median >= TRACE_MEDIAN_BELOW:
        named = f"; flagged: {', '.join(flagged)}" if flagged else ""
        raise xrun.RunRefused(f"the 10-minute load median is {median:.2f}, not below {TRACE_MEDIAN_BELOW} (DEC21 item "
                              f"5): postpone and ask the author{named}")
    return {"median": median, "min": min(loads), "max": max(loads), "n": len(loads), "flagged": flagged, "top": tops}
