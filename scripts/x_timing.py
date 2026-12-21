"""The speed test: the timed session, its decisions, the CPU run, the GFLOPs and the check of their files (code round R7
of xview3_dev/PHASE2_PLAN.md, P2-10 and P2-11, steps P2-33 to P2-35; rule version 4.0 sections 8.8 to 8.11, E2, K1, G5
and 13.5; DEC20 QD1 to QD9, DEC21, DEC31; contract: INTERFACES.md section 20.32). Code round R8a (R8A_SHEET.md section
7): the carry of an earlier opening's timing (DEC31 item 5, DEC33 item 5), the kill check (decision 20, DEC33 item 11)
and the contour stop (DEVIATIONS entry 34 (j)).

Subcommands, in the order of the plan. Each refuses first while the folder of the MPS lock is there (DEC31 item 7), then
runs the freeze, x_outcome.start, the disk check of the start and the refusal of a second run; it reads the result files
that it needs against their records. Its files lie beside those of x_calib.py and x_table1.py, its record under (kind,
SHA-256 of the gate report) in the phase2 section, written last and once. A record, stop, event or printed line names a
timing scene by its place k (1 to 10) in the timing subset, never by its ID: the start line of a session file maps k to
the ID. Older messages of shared code keep the T scene ID (DEC30 item 5), such as the stops network_output and
learned_score_not_finite.

  preflight  the conditions of rule section 8.9 that a session needs; no file, no record
             (reads thresholds.json and the decisions record)
  session    the 10-minute load trace, then under the MPS lock one warm-up per row and 5 rounds of the 13 timed rows on
             the 10 timing scenes; round 0 compared with the sealed T caches and the Table I keep sets (QD5 (a))
             (reads thresholds.json and the decisions record; writes timing_session_<UTC>.jsonl and, for a C-X3 scene,
             timing_contour_<k>.npy)
  decide     T, E2, K1, G5, the fastest learned row and S_row (reads the session file; writes timing.json, e2.json)
  cpu        rows 2, 9 and the fastest learned row on the CPU, one repeat, NNPACK off (exploratory 3; QD9)
             (reads e2.json, thresholds.json and the contour files of the session record; writes
             timing_cpu_<UTC>.jsonl)
  gflops     the GFLOPs of every timed row on every T scene and their spread on the timing subset (QD8)
             (reads thresholds.json; writes gflops.json)
  verify     every file that the four records name against its record, and both session files read again

The carry (DEC31 item 5, DEC33 item 5): session and cpu first compare the earlier record (session: the session record
of another opening with the greatest utc; cpu: the cpu record of the opening whose session this one kept) with this
opening: the timed code, the thresholds, the binding (T caches and public labels record), the label store and the
weights. All equal: its files are compared with it (x_outcome.earlier_results) and copied byte for byte, and the record
is the earlier one's timing with carried_from; nothing is timed: no load or clock is read, the MPS lock is not taken and
no condition of section 8.9 is read. Otherwise the step times as now and its record names the opening and what differs
(earlier_opening).

The kill check (decision 20, DEC33 item 11): after a recorded K2 kill (any decisions record of x_table1.py decide)
session, cpu and gflops, after a K1 kill (any timing_decisions record) cpu and gflops, are refused unless
--go-ahead-after-kill gives the UTC time of the author's go-ahead, later than the latest such record and not later than
now; it goes into the record and the summary. Right after the start and the refusal of a second run, before a result
file is read or written. preflight, decide and verify always run.

How a run ends (exit codes as x_phase2.py; DEC28 item 1):

  0     done; also a K1 kill or E2 "not met": the last line of decide then asks for the author (P2-34); also a kept
        session or cpu run.
  2     refused, nothing timed: the folder of the MPS lock is there; the refusals of x_outcome.start; its own record
        stands; a record that it needs is missing; a file of a timing scene is missing; a condition of the preflight
        (the build, QD7, and the power mode, DEC21 item 6, ask the author); ps unreadable; another project process
        (before or under the lock); x_phase2.DEVICE is not "mps"; two runs void for the thread count (ask the author,
        DEC31 item 3); a trace median at or above 1.5 (postpone and ask the author, DEC21 item 5); thread counts other
        than (10, 14) before the warm-ups; MPS missing; a recorded kill without the go-ahead, or a go-ahead that is
        not later than the latest kill, lies in the future or has no kill; a folder of an earlier opening that is a
        link or named in another letter case. Remove the cause and give the same command.
  3     disk pause; Ctrl-C; internal error (an NMS cut included); a void session or cpu run (load wait over 30 minutes,
        mains or Low Power Mode lost at a round, a thread count off in a run: the timing_void event). The same command
        later starts whole with a new file and lists the old one (QD1); no stop, no deviation (DEC31 item 4).
  4     stop, a hold until x_phase2.py release: timed_output_differs (round 0 differs from the sealed values, QD5 (a));
        result_file_changed (also a file of the earlier opening that a carry reads, and a file of this opening with
        other bytes than the command writes, such as a contour file after a void run); network_output,
        mps_lock_not_intact, learned_score_not_finite. Ask the author; the entry first, the fix, then the release; a
        code fix gives a new gate report and so a new opening.
  kill  SIGKILL or SIGTERM: no record, the lock folder stays; the author removes it after checking that no x_timing.py
        runs (plan risk 25); the old file stays and is listed as void.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_cachelist  # noqa: E402
import x_calib  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_table1  # noqa: E402
import x_tlabels  # noqa: E402
from sarscreen import (calibrate, evaluate, rule_v3, timing, xgates, xguard, xnet, xp1cache, xp2cache,  # noqa: E402
                       xp2calib, xp2labels, xp2run, xp2table, xroot, xrun, xsession, xtiming, xview3)

SESSION, DECISIONS, CPU, GFLOPS, VERIFY, VOID = xrun.R7_RECORD_KINDS  # the record kinds and the event
KIND = {"session": SESSION, "decide": DECISIONS, "cpu": CPU, "gflops": GFLOPS, "verify": VERIFY}
_THRESHOLDS = {x_calib.DESIGNS: ("thresholds.json",)}
#: the result files that a command reads, {record kind: names}; decide and verify take the names from the records,
#: cpu also the contour files of the session record
READS: Mapping[str, Mapping[str, Sequence[str]]] = {
    "preflight": {**_THRESHOLDS, x_table1.DECISIONS: ()}, "session": {**_THRESHOLDS, x_table1.DECISIONS: ()},
    "cpu": {DECISIONS: ("e2.json",), **_THRESHOLDS}, "gflops": _THRESHOLDS}
#: the four networks of the timed rows (sheet section 6): {name: (weight file, detector window or None for S-CLS)}
NETWORKS = {"CLS800": ("x_scls_800.pt", None), "CLS400": ("x_scls_400.pt", None),
            "det800": (x_phase2.DETECTOR_FILE, 800), "det896": (x_phase2.DETECTOR_FILE, 896)}
FOLD_ROWS = tuple(r for r in xtiming.TIMED_ROWS if r in xp2table.ROW_ENTRY or r == "7")  # rows 4 to 10 (QD2)
SEALED = ("geometry", "landmask", "groups", "cfar_cells", "scls", "sdet", "det800", "det896")
LOCKED = "an MPS job or a timing session holds the lock: give this command after it"
#: DEC31 item 5 in the order of DEC33 item 5: what must be byte for byte the same for a later opening to keep a timing
CONDITIONS = ("code", "thresholds", "binding", "label_store", "weights")
#: the timing fields of a kept record, as the earlier record holds them (the fields of _session_or_cpu)
TIMED_FIELDS = {k: ("session_file", "runs", "thresholds_sha256", "weights", "timed_code", "timed_code_unchanged", *more)
                for k, more in ((SESSION, ("mps",)), (CPU, ("rows", "device", "nnpack")))}
#: the fields of the earlier record that a kept record holds under carried_from (R8A_SHEET.md section 7); a kept record
#: kept again brings its own carried_from along, with the trace and the preflight of the timed day
CARRIED = ("gate_report_sha256", "utc", "environment", "files", "inputs", "binding", "void_sessions", "trace",
           "preflight", "carried_from")
#: the kills that hold a step until the author's go-ahead (decision 20, DEC33 item 11): {step: ((record kind, field))}
KILLS = {"session": ((x_table1.DECISIONS, "k2"),),
         **dict.fromkeys(("cpu", "gflops"), ((x_table1.DECISIONS, "k2"), (DECISIONS, "k1_kill")))}
ASK = "ask the author (P2-34)"
S_ROW = "measured S_row (s8.10); quoted in text only with the E2 level and per-scene range (s13.5)"
#: the convention that gflops.json carries (QD8 (a), DEC31 item 6; review finding C1): the whole text of R7_SHEET.md
#: section 3.2 from "- network_flops" to "on a small geometry.", then the readings of sarscreen.xtiming where the
#: convention is silent, then the two counts of DEC32 item 1 (counted differently from DEC31 item 6)
CONVENTION = (
    "- `network_flops(model, size) -> int`: torch.utils.flop_counter.FlopCounterMode around one forward of a (1, 3, "
    "size, size) float32 zero input on the CPU, the model as predict runs it (eval, fused as\n"
    "  Ultralytics fuses it); torch imported inside. Called for (det896, 896), (det800, 800), (cls800, 800), (cls400, "
    "400).\n"
    "- `pass_counts(row, keep, um, geom) -> dict`: detector windows = |keep| (row 1: all units, at 800); S-CLS passes "
    "= units (rows 5, 5b); S-DET tiles = len(xp2infer.tiles_of(um, f)[0]) (rows 6, 6b); and for\n"
    "  each mapping kind the total of in-raster pixels mapped (xdetect.network_window maps only pixels inside H x W; "
    "the rest of a window is a fill).\n"
    "- `ANALYTIC`: one function per counted step, each a formula in the geometry, strip_rows, halo, workers and the "
    "counts, giving the total and, for S-CFAR and the land mask, the count per pixel (the rule's words):\n"
    "  - S-CFAR (label \"s8.11\"): block_max_x3 with the primary statistic and xcfar.cfar_cells through anchor_800 "
    "(exclusion blocks, visible blocks, the ratios and cell scores), as the code computes them;\n"
    "  - the V1 land mask (label \"s8.11\"): block sums with their in-step validity, grey values, nearest-valid fill, "
    "7 x 7 median, Otsu, classes, opening, components;\n"
    "  - the input mapping on the in-raster pixels of pass_counts, 3 channels (label \"s8.11\"): detector windows that "
    "ran (at most |K_r| x 896^2; row 1 U x 800^2), S-CLS cores of rows 5 and 5b (at most U x 800^2),\n"
    "    S-DET tiles that ran (at most T_f x (f x 896)^2; entry 31 (h): per tile that ran);\n"
    "  - marked as additions beyond s8.11 (QD8; label \"beyond s8.11\"): the 400 px resize of row 5b (U cores) and the "
    "S-DET downsampling of rows 6 and 6b ((f x 896)^2 source pixels per tile that ran).\n"
    "  Convention [DEC31 6]: every add, subtract, multiply, divide, comparison, maximum or minimum, every exp, log, "
    "sqrt or power, and every isfinite test and rounding counts 1, on the elements the code computes:\n"
    "  the rows of strips, chunks and median bands with their halos included (a formula in strip_rows, halo, "
    "xcfar._CHUNK_PX_ROWS and the land mask's workers, xp1cache.LANDMASK_WORKERS), not only the padded grid. Steps "
    "inside a library get these models: cv2.boxFilter\n"
    "  (unnormalised) = running sums, 2 add or subtract per axis per output element; cv2.sepFilter2D with unit 3-tap "
    "kernels (xcfar._box3) = direct three-term sums, 2 adds per axis per output element (the\n"
    "  multiplies by the unit weights are not counted); a median of k values = k comparisons per output element (a "
    "stated lower bound); the Euclidean distance transform with indices = 10 per block (5 per axis);\n"
    "  a 3 x 3 binary dilation, erosion = 8 per block each (opening 16, the exclusion blocks of cfar_cells 8); "
    "component labelling = 5 per block (4 neighbour tests and the size test); Otsu as xmask.otsu_exact and\n"
    "  seamask.bin_index compute it (a formula per block and per bin read from that code); a resize (as the code calls "
    "it) = 1 add per source pixel and channel plus 1 multiply per output pixel and channel; a cast,\n"
    "  gather, fill or copy = 0. Not counted: argument checks (the tests that raise ValueError), groups, f_land and "
    "S-SEA, the threshold comparison, the decode's scene_validity, merge and post-filter,\n"
    "  xnet.scls_input normalisation, Ultralytics pre- and post-processing and NMS. Each formula is written in its "
    "docstring as entry 34 will hold it; tests compare each with a hand count on a small geometry."
    "\n"
    "Readings of sarscreen.xtiming where the convention is silent: the logical operations (and, or, not) count 0; a "
    "sum, count or maximum over n elements counts n; scalar operations (one value per chunk, band or scene) are not "
    "counted but for the Otsu bins; seamask.bin_index's searchsorted over 257 edges counts 9 comparisons per value; "
    "the RuntimeError check of cfar_cells is not counted; per pixel is the total over H x W of the raster; \"total\" "
    "includes the additions marked \"beyond s8.11\"."
    "\n"
    "Counted differently from DEC31 item 6 (\"as the code computes it\"), as DEC32 item 1 decided: S-CFAR is counted "
    "on its direct linear path (the log-domain path of a chunk with a valid value above 60 dB is not modelled); the "
    "land mask counts every step as run over every block of the padded grid, an upper bound (Otsu sees only the "
    "blocks outside N; the classes do not run when the mask ends at Otsu, and the opening and components do not run "
    "when it ends at Otsu, eta, contrast or cap).")

# hooks for tests (tests/conftest.py makes the readers refuse); ps and top run through xp2run.system_output
LOADAVG = os.getloadavg
SLEEP = time.sleep
CLOCK = time.monotonic
SET_THREADS = timing.set_threads
SYNC = timing.mps_sync
PS = ("/bin/ps", "-A", "-o", "pid=,ppid=,args=")
TOP = ("/bin/ps", "-A", "-r", "-o", "pcpu=,comm=")


def _nnpack_off() -> Callable[[], None]:
    """NNPACK off for the CPU run (DEC21 item 4); returns the check that it stays off."""
    import torch

    torch.backends.nnpack.set_flags(False)

    def check() -> None:
        if torch._C._get_nnpack_enabled():
            raise RuntimeError("NNPACK is on in the CPU run (DEC21 item 4)")
    return check


def _threads() -> Tuple[int, int]:
    """(torch, OpenCV) thread counts."""
    import cv2
    import torch

    return torch.get_num_threads(), cv2.getNumThreads()


NNPACK_OFF = _nnpack_off
THREADS = _threads


# ------------------------------------------------------------------ small parts


def _say(line: str) -> None:
    print(xrun.scrub_text(line), flush=True)


def _key(token, name: str) -> str:
    return f"{xrun.RESULTS_ROOT_REL}/{xp2calib.results_dir(token).name}/{name}"


def _alpha(row: str) -> Optional[float]:
    return xtiming.TIMING_ALPHA if row in xp2table.ROW_ENTRY else None


def _timing(ctx) -> List[str]:
    """The timing subset: the first 10 scenes of T in T order, as the t_sets record holds it (rule section 1)."""
    return list(ctx.log.get("t_sets")["timing"])


def _top() -> object:
    """The five processes with the highest share of the CPU as [(base name, %CPU)], or "unreadable"."""
    ok, text = xp2run.system_output(TOP)
    try:
        rows = [line.split(None, 1) for line in text.splitlines() if line.strip()][:5]
        return [(os.path.basename(comm.strip()), float(cpu)) for cpu, comm in rows] if ok else "unreadable"
    except ValueError:
        return "unreadable"


def _processes() -> list:
    ok, text = xp2run.system_output(PS)
    return xsession.parse_ps(ok, text, me=os.getpid())


def _conditions(ctx) -> dict:
    """The conditions of rule section 8.9 (xsession.preflight); one refusal for all that do not hold."""
    seen = {"machine": ctx.env["machine"], "macos": ctx.env["macos"], "powermode": xp2run.read_powermode(),
            "conditions": xnet.run_conditions(run=x_phase2.COND_RUN, loadavg=LOADAVG),
            "lock_present": os.path.lexists(xnet.mps_lock_path(None)), "processes": _processes()}
    refusals = xsession.preflight(**seen)
    if refusals:
        raise xrun.RunRefused("; ".join(refusals))
    return seen


def _preflight_fields(seen: Mapping[str, object]) -> dict:
    return {"powermode": seen["powermode"], "conditions": seen["conditions"],
            "machine": seen["machine"]["matches_s8_9"], "macos": seen["macos"]["matches_s8_9"],
            "processes": len(seen["processes"])}


def _earlier(folder: Path, step: str) -> dict:
    """The earlier files timing_<step>_*.jsonl of this opening (QD1). Refused after a second void for the thread count
    in the opening (DEC31 item 3): the thread voids of the session and of the cpu step are counted together, and the
    refusal says how many of each."""
    found = xsession.earlier_sessions(folder, f"timing_{step}_", exclude=None)
    other = "cpu" if step == "session" else "session"
    threads = {s: sum(v["reason"] == "threads" for v in files.values())
               for s, files in ((step, found), (other, xsession.earlier_sessions(folder, f"timing_{other}_",
                                                                                  exclude=None)))}
    if threads["session"] + threads["cpu"] >= 2:
        raise xrun.RunRefused(f"two runs of this opening were void for the thread count (sessions "
                              f"{threads['session']}, cpu runs {threads['cpu']}): ask the author")
    for v in found.values():
        if v["last_line"] == "end":
            _say(f"an earlier complete {'session' if step == 'session' else 'cpu'} file has no record and is kept "
                 "as void (QD1)")
    return found


def _timed_code() -> Dict[str, str]:
    """{file: SHA-256} of every loaded module of src/sarscreen and scripts of the project, this script included
    (DEC31 item 5)."""
    names = {"scripts/x_timing.py"}
    folders = {(PROJECT / top).resolve(): top for top in ("src/sarscreen", "scripts")}
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if isinstance(f, str) and f.endswith(".py") and Path(f).resolve().parent in folders:
            names.add(f"{folders[Path(f).resolve().parent]}/{Path(f).name}")
    return xrun.module_hashes(sorted(names), project=PROJECT)


def _stamp() -> str:
    return xguard.utc_now().translate(str.maketrans("", "", "-:"))  # 2026-12-20T12:00:00Z -> 20261220T120000Z


def _put(token, path: Path, data: bytes) -> Dict[str, dict]:
    """Write one result file once (xrun.atomic_write_bytes, identical_ok) and return {key: {"sha256", "bytes"}}. A file
    there with other bytes is the stop result_file_changed (DEC29 item 4; DEVIATIONS entry 34 (j)), not the refusal of
    the write, which points to an option that x_timing.py does not have."""
    try:
        done = xrun.atomic_write_bytes(path, data, what="result file", identical_ok=True)
    except xrun.WriteOnceRefused:
        found = None
        with contextlib.suppress(OSError):
            if path.is_file() and not path.is_symlink():
                found = xrun.sha256_file(path)
        x_phase2._stop(f"the result file {path.name} of this opening holds other bytes than those that this command "
                       f"writes; nothing is timed", "result_file_changed",
                       files=[{"name": _key(token, path.name), "expected": xrun.sha256_bytes(data), "found": found}])
    return {_key(token, path.name): {"sha256": done["sha256"], "bytes": done["bytes"]}}


def _go_ahead(ctx) -> Tuple[dict, List[str]]:
    """The author's go-ahead after a kill for the record and the summary (DEC33 item 11), or nothing."""
    go = getattr(ctx.args, "go_ahead_after_kill", None)
    if go is None:
        return {}, []
    return {"go_ahead_after_kill": go}, [f"the author's go-ahead after the kill: {go} (decision 20)"]


def _after_kill(ctx, cmd: str) -> None:
    """The kill check (decision 20, DEC33 item 11; R8A_SHEET.md sections 6 and 7): a kill of KILLS[cmd] in any record of
    the log holds ``cmd`` unless --go-ahead-after-kill is a UTC time later than the latest such record and not later
    than now; a go-ahead without a kill is refused too. Before any result file is read or written."""
    section, go = ctx.log.read(), ctx.args.go_ahead_after_kill
    kills = [(r["utc"], kind, g) for kind, field in KILLS[cmd] for g, r in (section.get(kind) or {}).items()
             if r.get(field) is True]
    if not kills:
        if go is not None:
            raise xrun.RunRefused(f"no kill is recorded that holds x_timing.py {cmd}: give it without "
                                  f"--go-ahead-after-kill")
        return
    utc, kind, gate = max(kills)
    what = f"{'K2' if kind == x_table1.DECISIONS else 'K1'} in the {kind} record of the opening {gate[:12]} at {utc}"
    if go is None:
        raise xrun.RunRefused(f"a kill is recorded ({what}): x_timing.py {cmd} runs only after the author's go-ahead "
                              f"(decision 20): give --go-ahead-after-kill with the UTC time of that go-ahead")
    try:
        xguard.parse_utc(go)
    except ValueError as e:
        raise xrun.RunRefused(f"--go-ahead-after-kill: {e}") from None
    if go > xguard.utc_now():
        raise xrun.RunRefused(f"--go-ahead-after-kill {go} lies in the future")
    if go <= utc:
        raise xrun.RunRefused(f"--go-ahead-after-kill {go} is not later than the latest kill record ({what})")


# ------------------------------------------------------------------ the timing scenes (sheet sections 3.3 and 3.4)


def _located(ctx, token, scenes: Sequence[str]) -> List[Tuple[xview3.SceneFiles, bool, Optional[Path], dict]]:
    """[(files, C-X3, contour file or None, {key: {"sha256", "bytes"}} of the contour file)] of the timing scenes in
    place order. Every raster that a timed row reads is gate-checked and a regular file; for a C-X3 scene the vertices
    of the sealed official.npz are written once as timing_contour_<k>.npy (float64 (n, 2) of (row, col), file order);
    a contour file there with other bytes (after a void run) is the stop result_file_changed (entry 34 (j))."""
    reader, folder, out = x_tlabels._reader(token), xp2calib.results_dir(token), []
    for k, sid in enumerate(scenes, 1):
        arrays, meta = x_tlabels._sealed(reader, sid, "official")
        cx3, contour, files_written = bool(meta["cx3"]), None, {}
        try:
            files = xview3.locate_scene(ctx.gate.root, rule_v3.T_SPLIT, sid, gate=ctx.gate)
        except (FileNotFoundError, ValueError):
            files = None
        for kind in ("vv", "vh") + (() if cx3 else ("bathymetry",)):
            if files is None or getattr(files, kind) is None:
                raise xrun.RunRefused(f"timing scene {k}: {rule_v3.SCENE_FILES[kind]} is missing or no regular file: "
                                      f"run x_phase2.py check --rasters")
        if cx3:
            buf = io.BytesIO()
            np.save(buf, np.concatenate([np.zeros((0, 2)), *xp1cache.contours_from_cache(arrays)]).astype(np.float64),
                    allow_pickle=False)
            contour = xrun.guard_path(folder / f"timing_contour_{k}.npy", "result file")
            files_written = _put(token, contour, buf.getvalue())  # other bytes there: a stop (entry 34 (j))
        out.append((files, cx3, contour, files_written))
    return out


def _fold(folds: Sequence[calibrate.Fold], k: int, scene: int, row: str) -> dict:
    """The thresholds of the one fold whose evaluation scenes hold the scene (QD2)."""
    held = [f for f in folds if scene in f.eval_scenes]
    if len(held) != 1:
        raise ValueError(f"row {row}: {len(held)} folds hold timing scene {k}, not one")
    thr = held[0].thresholds
    if row in ("7", "8") and thr[calibrate.OPEN].t != thr[calibrate.COASTAL].t:
        raise ValueError(f"row {row}: the two thresholds of timing scene {k} differ")
    return thr


def _fastest(sums: Mapping[str, Fraction]) -> str:
    """The learned row with the smallest sum, a tie to the first in Table I order (QD9)."""
    return min(xtiming.LEARNED_ROWS, key=lambda r: (sums[r], rule_v3.TABLE_ROWS.index(r)))


def _expected(ctx, token, j, store, thresholds: Mapping, located: Sequence[tuple]) -> List[xtiming.TimedScene]:
    """The TimedScenes in place order: folds (rows 4, 5, 5b, 6, 6b, 8, 9, 10 their (b') fold, 9b its design (a) fold,
    7 the nominal fold; sheet section 3.3), the sealed group grid and S-ORACLE of row 10 (QD3), and the values that
    round 0 is compared with (QD5 (a)): the sealed caches, the Table I keep sets at TIMING_ALPHA and their
    detections."""
    reader, scenes = x_tlabels._reader(token), _timing(ctx)
    folds = {r: (xp2table.nominal_folds(token, j, "b_prime", rule_v3.NOMINAL_PFA_TABLE) if r == "7" else
                 xp2table.row_folds(token, j, r, xtiming.TIMING_ALPHA, thresholds))[1] for r in FOLD_ROWS}
    kept = {r: xp2table.kept_t(token, j, r, _alpha(r), thresholds) for r in xtiming.TIMED_ROWS}
    of_t = np.isin(j.table.scene, j.scene_sets["T"])
    out = []
    for k, (sid, (files, cx3, contour, _)) in enumerate(zip(scenes, located, strict=True), 1):
        caches = {kind: x_tlabels._sealed(reader, sid, kind) for kind in SEALED}
        geom = xp1cache.geometry_from_cache(*caches["geometry"])
        index = j.table.scenes.index(sid)
        mine = j.table.scene[of_t] == index
        cell = (j.table.r[of_t][mine] - 1, j.table.c[of_t][mine] - 1)

        def grid(values, fill, dtype):
            g = np.full((geom.R, geom.C), fill, dtype)
            g[cell] = values
            return g
        group = np.asarray(caches["groups"][0]["group"], np.int8)
        scene_t = xp2table.table_scene(token, j, sid, {**{n: caches[n] for n in xp2table.TABLE_KINDS},
                                                       "labels": store.caches[sid]})
        expected = xtiming.Expected(
            L=xp2cache.landmask_t_from_cache(*caches["landmask"], geom), group=group,
            score_cfar=np.asarray(caches["cfar_cells"][0]["score_CFAR"], np.float64),
            keep={r: grid(kept[r][mine], False, bool) for r in xtiming.TIMED_ROWS},
            grids={g: np.asarray(caches[n][0][g], np.float64) for n, g in (("scls", "CLS800"), ("scls", "CLS400"),
                                                                           ("sdet", "DET2"), ("sdet", "DET4"))},
            dets={r: xp2table.row_detections_t(token, scene_t, r, kept[r]) for r in xtiming.TIMED_ROWS})
        out.append(xtiming.TimedScene(
            place=k, files=files, geom=geom, cx3=cx3, contour=contour,
            folds={r: _fold(folds[r], k, index, r) for r in FOLD_ROWS}, group=group,
            oracle=grid(j.table.scores["ORACLE"][of_t][mine], -np.inf, np.float64), expected=expected))
    return out


# ------------------------------------------------------------------ the timed runs of session and cpu


def _timed_run(ctx, token, *, step: str, rows: Sequence[str], repeats: int, thresholds: Mapping, located: list,
               trace: dict) -> dict:
    """Under the lock and while labels are in memory: the TimedScenes, the networks, the thread check, the session file
    and run_timing; returns what the record or the void event needs."""
    j, store = x_calib.joined(ctx, token)
    scenes = _expected(ctx, token, j, store, thresholds, located)
    check = NNPACK_OFF() if step == "cpu" else None
    loaded, weights = x_phase2._networks(ctx, NETWORKS)
    nets = xtiming.Nets(loaded["det800"], loaded["det896"], cls800=loaded["CLS800"], cls400=loaded["CLS400"],
                        device=x_phase2.DEVICE)
    nets = nets.checked(check) if check is not None else nets
    xp2run.mps_ready(x_phase2.DEVICE)
    code = _timed_code()
    SET_THREADS(rule_v3.TIMING_THREADS)
    if tuple(THREADS()) != xsession.THREADS_AS_S8_9:
        raise xrun.RunRefused(f"after timing.set_threads(10) the thread counts (torch, OpenCV) are {tuple(THREADS())}, "
                              f"not {xsession.THREADS_AS_S8_9} (DEC31 item 3): nothing is timed")
    others = _processes()
    if others:
        raise xrun.RunRefused(f"{len(others)} other process(es) of the project run ({', '.join(others)}): nothing is "
                              f"timed")
    made = xtiming.make_pipelines(nets, gate=ctx.gate, sync=SYNC)
    pipelines = {r: made[r] for r in rows}
    places = list(range(1, len(scenes) + 1))
    order = xsession.timing_order(rows, places, repeats=repeats, seed=rule_v3.TIMING_ORDER_SEED)
    name = f"timing_{'session' if step == 'session' else 'cpu'}_{_stamp()}.jsonl"
    sha = ctx.log.read()[x_calib.DESIGNS][token.gate_report_sha256]["files"][_key(token, "thresholds.json")]["sha256"]
    mps = xp2run.mps_facts(x_phase2.DEVICE)
    out = xsession.SessionFile(xp2calib.results_dir(token) / name)
    rounds = iter(range(1, repeats + 1))

    def wait() -> float:
        load = xsession.wait_load(loadavg=LOADAVG, clock=CLOCK, sleep=SLEEP, log=_say)
        _say(f"round {next(rounds)} of {repeats}: load {load:.2f}")
        return load

    def before_run(row: str, scene) -> None:
        timing.warm_page_cache(scene.paths(row))
        SET_THREADS(rule_v3.TIMING_THREADS)

    def nnpack() -> dict:
        """After each timed cpu run: the check raises while NNPACK is on, then it goes on the run line (DEC21 item 4,
        "logs it per run")."""
        check()
        return {"nnpack": False}
    try:
        out.append({"kind": "start", "rows": list(rows), "scenes": _timing(ctx), "repeats": repeats,
                    "seed": rule_v3.TIMING_ORDER_SEED, "device": x_phase2.DEVICE, "alpha": xtiming.TIMING_ALPHA,
                    "thresholds_sha256": sha, "mps": mps, "trace": trace, **({"nnpack": False} if check else {})})
        result = xsession.run_timing(
            pipelines, scenes, order, out=out, before_run=before_run, wait=wait,
            conditions=lambda: xnet.run_conditions(run=x_phase2.COND_RUN, loadavg=LOADAVG), threads=THREADS,
            check=lambda row, scene, output: xtiming.check_outputs(row, output, scene.expected), at=ctx.end,
            extra=nnpack if check is not None else None)
        raw = out.final()  # also on a void: a session file changed under the command is a stop (sheet section 7)
    finally:
        out.close()
    if result["void"] is None:
        xsession.read_session([json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()],
                              SESSION if step == "session" else CPU)
    return {"name": name, "raw": raw, "result": result, "weights": weights, "code": code, "sha": sha, "mps": mps,
            "inputs": x_calib._inputs(ctx, token, store), "repeats": repeats}


def _kept(ctx, token, step: str) -> Optional[dict]:
    """The earlier record that ``step`` keeps if nothing differs (DEC31 item 5, DEC33 item 5): for session the session
    record of another opening with the greatest utc, for cpu the cpu record of the opening whose session this opening
    kept (none when it timed its own session). None: no such record, the step times as now. Else {"gate", "record",
    "differs": the CONDITIONS that are not equal, "inputs": this opening's}; the label store is read by its reader."""
    section, gate = ctx.log.read(), token.gate_report_sha256
    if step == "session":
        others = [(r["utc"], g) for g, r in (section.get(SESSION) or {}).items() if g != gate]
        earlier = max(others)[1] if others else None
    else:
        earlier = ((section.get(SESSION) or {}).get(gate) or {}).get("carried_from", {}).get("gate_report_sha256")
    record = (section.get(SESSION if step == "session" else CPU) or {}).get(earlier)
    if record is None:
        return None
    inputs = x_calib._inputs(ctx, token, xp2labels.load_t_labels(token, section))
    verified = x_cachelist.latest_verification(ctx.phase1)[1]["cache_hashes"]["files"]
    thresholds = section[x_calib.DESIGNS][gate]["files"][_key(token, "thresholds.json")]["sha256"]
    code = record["timed_code_unchanged"] is True and not xrun.stale_modules(record["timed_code"], project=PROJECT)
    same = {"code": code, "thresholds": record["thresholds_sha256"] == thresholds,
            "binding": record["binding"] == xp2labels.binding(token),
            "label_store": all(record["inputs"][k] == inputs[k] for k in ("t_label_seal_sha256", "t_label_opening")),
            "weights": record["weights"] == {f: verified[f"weights/{f}"] for f, _ in NETWORKS.values()}}
    return {"gate": earlier, "record": record, "differs": [c for c in CONDITIONS if not same[c]], "inputs": inputs}


def _carry(ctx, token, step: str, rows: Sequence[str], kept: Mapping) -> Tuple[int, str]:
    """Keep the earlier record (DEC31 item 5): its files compared with it (x_outcome.earlier_results) and written byte
    for byte into this opening's folder, then the record: the earlier timing fields; utc, gate report, environment,
    inputs, binding, files (keyed to this folder) and the voids of this folder this opening's own; the earlier ones
    under carried_from. Nothing is timed. The rows of a kept cpu run follow from the kept session: checked, not a
    condition (R8A_SHEET.md section 7)."""
    kind, record, gate = SESSION if step == "session" else CPU, kept["record"], kept["gate"]
    if step == "cpu" and list(rows) != record["rows"]:
        raise RuntimeError(f"the kept cpu run timed the rows {record['rows']}, not {list(rows)} of this opening")
    names = [k.rsplit("/", 1)[1] for k in record["files"]]
    data = x_outcome.earlier_results(ctx, token, gate, {kind: names})
    folder = xp2calib.results_dir(token)
    xrun.pre_write_check(folder, sum(map(len, data.values())), step=step)
    files: Dict[str, dict] = {}
    for name in names:
        files.update(_put(token, folder / name, data[name]))
    extra, lines = _go_ahead(ctx)
    x_calib._record(ctx, token, kind, **{k: record[k] for k in TIMED_FIELDS[kind]}, files=files,
                    void_sessions=xsession.earlier_sessions(folder, f"timing_{step}_", exclude=record["session_file"]),
                    binding=xp2labels.binding(token), inputs=kept["inputs"],
                    carried_from={k: record[k] for k in CARRIED if k in record}, **extra)
    return x_phase2.EXIT_OK, ctx.log.write_summary(f"x_timing {step}", [
        f"kept the {'session' if step == 'session' else 'cpu run'} of opening {gate[:12]} (DEC31 item 5); nothing "
        f"timed", *lines])


def _session_or_cpu(ctx, token, step: str, rows: Sequence[str], thresholds: Mapping, repeats: int) -> Tuple[int, str]:
    """The checks before the lock, the lock, the timed run, then the record or the void event (sheet section 6); after
    the contour files and before the conditions the carry of an earlier opening (R8A_SHEET.md section 7)."""
    kind = SESSION if step == "session" else CPU
    with x_outcome.no_label_text():  # a reader's error text may name a T scene: class and place only
        located = _located(ctx, token, _timing(ctx))
        kept = _kept(ctx, token, step)
    if kept is not None and not kept["differs"]:
        return _carry(ctx, token, step, rows, kept)
    seen = _conditions(ctx)
    if step == "session" and x_phase2.DEVICE != xnet.DEFAULT_DEVICE:
        raise xrun.RunRefused(f"x_phase2.DEVICE is {x_phase2.DEVICE!r}, not {xnet.DEFAULT_DEVICE!r}: the session times "
                              f"the networks on MPS (rule section 7.3)")
    folder = xp2calib.results_dir(token)
    void = _earlier(folder, step)
    trace = xsession.load_trace(loadavg=LOADAVG, clock=CLOCK, sleep=SLEEP, top=_top, log=_say)  # DEC21 item 5
    xrun.pre_write_check(folder, x_calib.PLANNED_BYTES, step=step)
    if step == "session":
        os.environ.update(xp2run.MPS_LIMITS)
    xnet.offline_env()
    with x_phase2._mps(f"timing-{step}", ctx.log.append_event), xnet.network_guard():
        x_calib._refuse_second(ctx, token, kind)
        with x_outcome.no_label_text():
            got = _timed_run(ctx, token, step=step, rows=rows, repeats=repeats, thresholds=thresholds,
                             located=located, trace=trace)
    result, name = got["result"], got["name"]
    extra, lines = _go_ahead(ctx)
    if result["void"] is not None:
        ctx.log.append_event(xrun.make_record(VOID, step=step, session_file=name, reason=result["void"],
                                              rounds_done=result["rounds_done"], runs_done=result["runs_done"]))
        return 3, ctx.log.write_summary(f"x_timing {step}", [
            f"{step} void ({result['void']}): nothing is held; run x_timing.py {step} again later; the void file "
            f"stays", *lines])
    files = {_key(token, name): {"sha256": xrun.sha256_bytes(got["raw"]), "bytes": len(got["raw"])}}
    for *_, written in (located if step == "session" else ()):
        files.update(written)
    fields = {"files": files, "session_file": name, "runs": result["runs"], "thresholds_sha256": got["sha"],
              "weights": got["weights"], "trace": trace, "preflight": _preflight_fields(seen), "void_sessions": void,
              "timed_code": got["code"], "timed_code_unchanged": _timed_code() == got["code"],
              "binding": xp2labels.binding(token), "inputs": got["inputs"], **extra,
              **({"earlier_opening": {"gate_report_sha256": kept["gate"], "differs": kept["differs"]}} if kept else {})}
    if step == "session":
        x_calib._record(ctx, token, SESSION, mps=got["mps"], **fields)
    else:
        x_calib._record(ctx, token, CPU, rows=list(rows), device="cpu", nnpack=False, **fields)
    return x_phase2.EXIT_OK, ctx.log.write_summary(f"x_timing {step}", [
        f"{step}: {result['runs']} timed runs of {len(rows)} rows on {len(located)} timing scenes, {got['repeats']} "
        f"round(s); round 0 equals the sealed values",
        *([f"{len(void)} earlier file(s) of this opening listed as void (QD1)"] if void else []), *lines])


# ------------------------------------------------------------------ the subcommands


def run_preflight(ctx, token) -> Tuple[int, str]:
    x_calib._refuse_second(ctx, token, SESSION)
    x_outcome.results(ctx, token, READS["preflight"])
    seen = _conditions(ctx)
    c, pm = seen["conditions"], seen["powermode"]
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_timing preflight", [
        f"machine as rule section 8.9: {'yes' if seen['machine']['matches_s8_9'] else 'no'}; macOS as rule section "
        f"8.9: {'yes' if seen['macos']['matches_s8_9'] else 'no'}; powermode {pm['powermode']}",
        f"power source {c['power_source']}, Low Power Mode {'on' if c['low_power_mode'] else 'off'}, 1-minute load "
        f"{c['load_1min']:.2f}; the MPS lock folder is absent; other project processes: {len(seen['processes'])}",
        "session and cpu take the 10-minute load trace themselves (DEC21 item 5)"])


def run_session(ctx, token) -> Tuple[int, str]:
    read = x_outcome.results(ctx, token, READS["session"])
    return _session_or_cpu(ctx, token, "session", xtiming.TIMED_ROWS, read["thresholds.json"], rule_v3.TIMING_REPEATS)


def run_decide(ctx, token) -> Tuple[int, str]:
    record = (ctx.log.read().get(SESSION) or {}).get(token.gate_report_sha256) or {}
    name = record.get("session_file")
    read = x_outcome.results(ctx, token, {SESSION: (name,) if name else ()})
    xsession.read_session(read[name], SESSION)
    summary = xsession.summarise(read[name])
    T = summary["T"]
    e2 = evaluate.speedup(T["2"], T["9"])
    level = evaluate.e2_level(e2)
    k1 = xgates.k1_kill_v4(T["2"], {r: T[r] for r in rule_v3.K1_ROWS})
    g5 = xgates.g5(level)
    sums = {r: sum(Fraction(t) for t in T[r].values()) for r in summary["rows"]}
    fastest = _fastest(sums)
    s_row = {"label": S_ROW, "rows": {r: evaluate.speedup(T["2"], T[r]) for r in summary["rows"]}}
    files = x_calib._write(token, {"timing.json": summary, "e2.json": {
        "e2": {**e2, "level": level}, "k1": k1, "g5": g5, "fastest_learned": fastest, "s_row": s_row}})
    x_calib._record(ctx, token, DECISIONS, files=files, level=level, S_9=e2["S"], min_per_scene=e2["min_per_scene"],
                    k1_kill=k1["kill"], survivors=k1["survivors"], g5=g5, fastest_learned=fastest)
    per = e2["per_scene"].values()
    lines = [*[f"row {r}: sum of the 10 medians {float(sums[r]):.4g} s" for r in summary["rows"]],
             f"S_9 {e2['S']!r} (per scene {min(per)!r} to {max(per)!r}): E2 {level}",  # every digit (review C4)
             f"K1: {'kill' if k1['kill'] else 'no kill; survivors ' + ', '.join(k1['survivors'])}",
             "G5: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in g5.items()),
             f"fastest learned row: {fastest}", *([ASK] if k1["kill"] or level == "not met" else [])]
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_timing decide", lines)


def run_cpu(ctx, token) -> Tuple[int, str]:
    # the C-X3 contour files of the session record are read against it before anything is written: a changed or
    # missing one is the stop result_file_changed (DEC29 item 4; review finding RB-08), not the refusal of the write
    session = (ctx.log.read().get(SESSION) or {}).get(token.gate_report_sha256) or {}
    names = (k.rsplit("/", 1)[1] for k in session.get("files", {}))
    contours = tuple(n for n in names if n.startswith("timing_contour_"))
    read = x_outcome.results(ctx, token, {**READS["cpu"], **({SESSION: contours} if contours else {})})
    fastest = read["e2.json"]["fastest_learned"]
    rows = tuple(r for r in xtiming.TIMED_ROWS if r in {"2", "9", fastest})
    device = x_phase2.DEVICE
    x_phase2.DEVICE = "cpu"
    try:
        return _session_or_cpu(ctx, token, "cpu", rows, read["thresholds.json"], 1)
    finally:
        x_phase2.DEVICE = device


def _spread(items: Sequence[object]) -> object:
    """Median, minimum and maximum of every number over the timing scenes, in the shape of one scene's dict."""
    first = items[0]
    if isinstance(first, Mapping):
        return {k: _spread([d[k] for d in items]) for k in first}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return {"median": float(np.median(items)), "min": min(items), "max": max(items)}
    return first


def run_gflops(ctx, token) -> Tuple[int, str]:
    read = x_outcome.results(ctx, token, READS["gflops"])
    timing_scenes = _timing(ctx)
    xnet.offline_env()
    device = x_phase2.DEVICE
    x_phase2.DEVICE = "cpu"
    try:
        with xnet.network_guard(), x_outcome.no_label_text():
            j, _ = x_calib.joined(ctx, token)
            loaded, weights = x_phase2._networks(ctx, NETWORKS)
            flops = {"det896": xtiming.network_flops(loaded["det896"], 896),
                     "det800": xtiming.network_flops(loaded["det800"], 800),
                     "cls800": xtiming.network_flops(loaded["CLS800"], 800),
                     "cls400": xtiming.network_flops(loaded["CLS400"], 400)}
            kept = {r: xp2table.kept_t(token, j, r, _alpha(r), read["thresholds.json"]) for r in xtiming.TIMED_ROWS}
            reader, of_t = x_tlabels._reader(token), np.isin(j.table.scene, j.scene_sets["T"])
            per_scene = {r: [] for r in xtiming.TIMED_ROWS}
            for sid in ctx.t:
                geom = xp1cache.geometry_from_cache(*x_tlabels._sealed(reader, sid, "geometry"))
                mine = j.table.scene[of_t] == j.table.scenes.index(sid)
                cell = (j.table.r[of_t][mine] - 1, j.table.c[of_t][mine] - 1)
                um = np.zeros((geom.R, geom.C), bool)
                um[cell] = True
                for r in xtiming.TIMED_ROWS:
                    keep = np.zeros((geom.R, geom.C), bool)
                    keep[cell] = kept[r][mine]
                    per_scene[r].append(xtiming.scene_gflops(r, xtiming.pass_counts(r, keep, um, geom), flops, geom))
            places = [list(ctx.t).index(s) for s in timing_scenes]
    finally:
        x_phase2.DEVICE = device
    subset = {r: _spread([per_scene[r][i] for i in places]) for r in xtiming.TIMED_ROWS}
    files = x_calib._write(token, {"gflops.json": {"per_scene": per_scene, "scenes": list(ctx.t),
                                                   "timing_subset": subset, "networks": flops,
                                                   "convention": CONVENTION}})
    extra, lines = _go_ahead(ctx)
    x_calib._record(ctx, token, GFLOPS, files=files, weights=weights, n_scenes=len(ctx.t), **extra)
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_timing gflops", [
        *[f"row {r}: total GFLOPs on the {len(places)} timing scenes: median {s['total']['median']:.4g}, minimum "
          f"{s['total']['min']:.4g}, maximum {s['total']['max']:.4g}" for r, s in subset.items()], *lines])


def run_verify(ctx, token) -> Tuple[int, str]:
    section, gate = ctx.log.read(), token.gate_report_sha256
    records = {k: (section.get(k) or {}).get(gate) for k in (SESSION, DECISIONS, CPU, GFLOPS)}
    read = x_outcome.results(ctx, token, {k: tuple(n.rsplit("/", 1)[1] for n in (r or {"files": {}})["files"])
                                          for k, r in records.items()})
    for kind in (SESSION, CPU):
        xsession.read_session(read[records[kind]["session_file"]], kind)
    files = {n: f["sha256"] for r in records.values() for n, f in r["files"].items()}
    x_calib._record(ctx, token, VERIFY, files=files, n_files=len(files))
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_timing verify", [
        f"{len(files)} files of the four timing records equal their records; both session files read again",
        "the timing records verify; the macOS update pause may end (QE5 (a))"])


# ------------------------------------------------------------------ command line


RUNNERS: Dict[str, Callable[..., Tuple[int, str]]] = {
    "preflight": run_preflight, "session": run_session, "decide": run_decide, "cpu": run_cpu, "gflops": run_gflops,
    "verify": run_verify}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The speed test of rule sections 8.8 to 8.11 (code round R7).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase2._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    for cmd, text in (("preflight", "the conditions of rule section 8.9"),
                      ("session", "the timed session on MPS (P2-33)"), ("decide", "T, E2, K1, G5 and S_row"),
                      ("cpu", "rows 2, 9 and the fastest learned row on the CPU (P2-35)"),
                      ("gflops", "the GFLOPs of every timed row (QD8)"), ("verify", "the files of the timing records")):
        p = sub.add_parser(cmd, parents=[common], help=text)
        if cmd in KILLS:
            p.add_argument("--go-ahead-after-kill", default=None, metavar="UTC",
                           help="after a recorded kill: the UTC time of the author's go-ahead, YYYY-MM-DDTHH:MM:SSZ "
                                "(decision 20, DEC33 item 11)")
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    if os.path.lexists(xnet.mps_lock_path(None)):
        raise xrun.RunRefused(LOCKED)
    xroot.verify_freeze(project)
    ctx, token = x_outcome.start(args, project, log, env)
    xrun.start_guard(xp2run.results_root(), x_calib.PLANNED_BYTES, step=args.cmd)
    if args.cmd in KIND:
        x_calib._refuse_second(ctx, token, KIND[args.cmd])
    if args.cmd in KILLS:
        _after_kill(ctx, args.cmd)  # before any result file is read or written (DEC33 item 11)
    return RUNNERS[args.cmd](ctx, token)


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests only; the
    command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else x_phase2.EXIT_REFUSED
    try:
        log = xp2run.Phase2Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_timing: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
