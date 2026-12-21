"""Run records of phase 2 (code rounds R4a and R5 of xview3_dev/PHASE2_PLAN.md, P2-04 and P2-06).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 1, 12, 14 and 15), the author decisions on the phase-2 plan (DEC20:
questions QA5, QA7, QA16 and QA19), on the P2-02 measurements (DEC21 decisions 2 and 6), on the R4 design (DEC22
items 1, 9, 10 and 15 (g)) and on the R5 design (DEC25 item 3), with the resolutions C5, C6, C7, M7, M12, M13, M14 and
M17 of the R4 design critique. Names and fields: INTERFACES.md section 20 (20.3 to 20.6 and 20.11 to 20.14). Not a
producer: no cache content depends on this file.

* QA7, the phase-2 log: ``Phase2Log`` writes the "phase2" section of the T log (logs/x_phase2_checks.json, rule
  section 12; x_holds.default_log("public") read at call time) through x_g0x.update_log(path, fn,
  section="phase2"), which holds the log's lock file around every update (DEC22 item 11), so the "g0x" section of
  the same file is never written here. It is xrun.Phase1Log with its own section, wording, summary file and Trash
  prefix (M12): write-once keys, re-runs with a logged reason and fix under a new gate report, a changed verdict is
  a stop, a stop is an open hold until a release names it. A path named like the validation log is refused.
* Roots (C7): the T caches, the D fine cells, the T labels and the results, read from the xrun.DEFAULT_* attributes
  at call time (tests/conftest.py redirects them) and checked by xrun.guard_path (string-only, before any file
  call); generation k >= 1 of the T root and of the D fine-cell root is the sibling "<base>_gen<k>" (DEC22 items 3
  and 4: a re-run rebuilds both as one unit). ``cache_project`` is the folder that holds every phase-1 and phase-2
  root at its cache-list name (M8).
* QA5 as narrowed by DEC22 item 1: ``P2_PRODUCERS``, the A7 producers of the pass-t caches and the D fine cells, are
  the 16 files of xrun.PRODUCERS, src/sarscreen/xp2cache.py and scripts/x_phase2.py (18). DEC25 item 3 (k): the four
  learned kinds (``INFER_KINDS``) have ``INFER_PRODUCERS``, those 18 and xdetect.py, xnet.py and xp2infer.py (21), so
  an edit of xp2infer.py makes no other cache stale. ``producers_of(kind)`` is the list of a kind, and
  ``p2_provenance`` records it.
* DEC21 decision 2, for the steps that run the networks: ``MPS_LIMITS``, both watermark variables at 1.0, which the
  driver puts into the environment before the networks are loaded; ``mps_ready`` refuses a step on "mps" where torch
  finds no MPS; ``mps_facts`` is the MPS block of a scene record and ``mps_empty_cache`` follows it. All three take the
  torch that the networks have loaded from sys.modules (this module never imports it) and ask it nothing on another
  device.
* DEC21 decision 6 and DEC22 item 9 (C5): every record of the phase2 section carries "power", the raw pmset -g
  powermode and lowpowermode values as printed, read when the record is written, and "peak_rss_bytes", ru_maxrss of
  the process (DEC22 item 15 (g), M7: logged, no stop). Both are VOLATILE_FIELDS, ignored by ``strip_volatile`` in a
  resume comparison. ``run_environment`` adds the s8.9 machine read through sysctl. pmset and sysctl run through one
  injected runner (SYSTEM_RUN); while a test runs and no runner is set, the real one is refused before anything
  runs. Neither xnet nor timing.py is used (both unchanged).
* C6 and DEC22 item 10 (M13): ``guarded_main`` is the one exit mapper of the phase-2 tools: the table of x_phase1's
  _body plus Ctrl-C, which writes an interrupted record and exits 3 (no hold; a later run resumes as after a pause).
  A Ctrl-C after the step has ended (while its stop record waits for the log lock, for example), or while it unwinds
  from a stop, never replaces that end: the record is written again if it is missing and the exit code stays.
  Exit codes: 0 done, 2 refused (no record), 3 disk pause, internal error or interrupt (with its record), 4 stop
  (with its record, an open hold until released).
* QA16 and QA19 (LR-7): every phase-2 step that writes calls xrun.start_guard on its root at its start (63 GiB free
  after the planned write) and xrun.pre_write_check before each file (60 GiB); a breach is a disk_pause record and
  exit 3 through guarded_main, never a cut and never a hold, and a re-run resumes. A gate run after streaming first
  passes ``gate_run_disk_check`` (75 GiB, the C-X2 level, after about 8.1 GB of temporary files).

Imports: the package only (rule_v3, xroot, xrun, xview3). The script-side modules (x_g0x with pandas, scipy and cv2,
x_holds, x_draw, x_download, x_cachelist) and sarscreen.xphase1 are imported at call time, when a phase-2 log is used
or an exception is mapped (M17, the xrun._scripts pattern), so the constants, roots, power-mode and producer code
stays light. No record, message or exception text carries a link or an absolute path (rail 8).
"""

from __future__ import annotations

import os
import re
import resource
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import rule_v3, xroot, xrun, xview3

GiB = xrun.GiB
PHASE2_SECTION = "phase2"  # the section of the T log (logs/x_phase2_checks.json) that holds the phase-2 records
SUMMARY_SUFFIX = "_phase2_summary.txt"
TRASH_PREFIX = "x_phase2_superseded_"

EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP = xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP
EXIT_INTERNAL = xrun.EXIT_INTERNAL

#: the A7 producers of the pass-t caches and the D fine cells (DEC22 item 1): the phase-1 producers (xp1cache with its
#: package imports and the decode chain), then the T cache producer and the driver; the driver's helpers (this module,
#: xphase2, xguard, scripts/x_tcachelist.py) and the run plumbing (xrun, xroot) are not producers
P2_PRODUCERS: Tuple[str, ...] = tuple(xrun.PRODUCERS) + ("src/sarscreen/xp2cache.py", "scripts/x_phase2.py")
#: the learned T cache kinds (T_INFER_KINDS of scripts/x_tcachelist.py) and their A7 producers (DEC25 item 3 (k)): the
#: 18 above, the image mapping (xdetect), the networks (xnet) and the passes that make the arrays (xp2infer)
INFER_KINDS: Tuple[str, ...] = ("scls", "det800", "det896", "sdet")
INFER_PRODUCERS: Tuple[str, ...] = P2_PRODUCERS + (
    "src/sarscreen/xdetect.py", "src/sarscreen/xnet.py", "src/sarscreen/xp2infer.py")

#: (accessor, xrun attribute, project-relative name) of the phase-2 roots (names of scripts/x_tcachelist.py)
PHASE2_ROOTS: Tuple[Tuple[str, str, str], ...] = (
    ("t_cache_root", "DEFAULT_T_CACHE_ROOT", xrun.T_CACHE_ROOT_REL),
    ("d_cells_root", "DEFAULT_DCELLS_ROOT", xrun.DCELLS_ROOT_REL),
    ("t_label_root", "DEFAULT_TLABEL_ROOT", xrun.TLABEL_ROOT_REL),
    ("results_root", "DEFAULT_RESULTS_ROOT", xrun.RESULTS_ROOT_REL),
)
#: the phase-1 roots of scripts/x_phase1.py CACHE_PROJECT_ROOTS (xrun accessor, scripts/x_cachelist.py name)
PHASE1_PROJECT_ROOTS: Tuple[Tuple[str, str], ...] = (
    ("cache_root", xrun.CACHE_ROOT_REL), ("quicklook_root", xrun.QUICKLOOK_ROOT_REL),
    ("crop_root", xrun.CROP_ROOT_REL), ("detector_cache_root", xrun.DETECTOR_CACHE_ROOT_REL),
    ("weights_root", xrun.WEIGHTS_ROOT_REL))

#: fields a resumed record may differ in (C5; x_phase1's _RESUME_IGNORED plus the stamped and measured fields)
VOLATILE_FIELDS: Tuple[str, ...] = ("utc", "gate_report_sha256", "power", "peak_rss_bytes", "seconds", "disk")

# DEC21 decision 6: the raw power mode, and the s8.9 machine, read in new phase-2 code (not xnet, not timing.py)
PMSET = "/usr/bin/pmset"
SYSCTL = "/usr/sbin/sysctl"
SYSTEM_TIMEOUT_S = 10
#: the system runner, (argv) -> (return code, stdout); None: the real one (refused while a test runs)
SYSTEM_RUN: Optional[Callable[[Sequence[str]], Tuple[int, str]]] = None
POWERMODE_SOURCE = "pmset -g"
_POWERMODE_RE = re.compile(r"^\s*powermode\s+(\S+)\s*$", re.MULTILINE)
_LOWPOWERMODE_RE = re.compile(r"^\s*lowpowermode\s+(\S+)\s*$", re.MULTILINE)
#: machine field -> sysctl key (one sysctl -n call per key)
SYSCTL_KEYS: Mapping[str, str] = MappingProxyType({
    "chip": "machdep.cpu.brand_string", "cpu_cores": "hw.ncpu", "performance_cores": "hw.perflevel0.physicalcpu",
    "efficiency_cores": "hw.perflevel1.physicalcpu", "memory_bytes": "hw.memsize"})
_UINT_RE = re.compile(r"^[0-9]+$")

# DEC22 item 10: the interrupted record of a Ctrl-C
INTERRUPTED_MESSAGE = "interrupted by the operator (KeyboardInterrupt)"
RULE_STOP_REASON = "t_walk"  # the stop reason of an x_g0x.RuleStop unless the caller names another
_REASON_RE = re.compile(r"^[a-z][a-z0-9_]*$")

#: DEC21 decision 2: the environment of the steps that run the networks, set before torch is loaded
MPS_LIMITS: Mapping[str, str] = MappingProxyType({
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.0"})

# QA19 (a): the free disk before a gate run after streaming, and the agents' rails (procedure in the round briefs)
#: temporary files during a full gate run (DEC33 item 4, DEC35 item 17: R8a gate peak 5,129,342,976 B x 1.25 growth x
#: 1.25 margin, rounded up to 0.1 GB)
GATE_RUN_TEMP_BYTES = 8_100_000_000
GATE_RUN_FLOOR_GIB = rule_v3.CX2_MIN_FREE_AFTER_SCENE_GIB  # 75 GiB, the C-X2 level
AGENT_RAIL_GIB_BEFORE_STREAMING = 100
AGENT_RAIL_GIB_AFTER_STREAMING = 85


# ------------------------------------------------------------------ roots and generations


def _generation(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"a generation is an integer 0 or more (got a {type(k).__name__})")
    if k < 0:
        raise ValueError(f"a generation is an integer 0 or more (got {k})")
    return int(k)


def _phase2_root(arg, attr: str, what: str, generation: int = 0) -> Path:
    k = _generation(generation)
    base = Path(os.fspath(arg)) if arg is not None else Path(getattr(xrun, attr))
    root = base if k == 0 else base.with_name(f"{base.name}_gen{k}")
    return xrun.guard_path(root, f"phase-2 {what} root")


def t_cache_root(arg=None, *, generation: int = 0) -> Path:
    """The T cache root (cache/xview3_t; generation k >= 1: cache/xview3_t_gen<k>)."""
    return _phase2_root(arg, "DEFAULT_T_CACHE_ROOT", "T cache", generation)


def d_cells_root(arg=None, *, generation: int = 0) -> Path:
    """The D fine-cell root (cache/xview3_dcells; generation k >= 1: cache/xview3_dcells_gen<k>)."""
    return _phase2_root(arg, "DEFAULT_DCELLS_ROOT", "D fine-cell", generation)


def t_label_root(arg=None) -> Path:
    """The T label root (cache/xview3_tlabels; no generations)."""
    return _phase2_root(arg, "DEFAULT_TLABEL_ROOT", "T label")


def results_root(arg=None) -> Path:
    """The results root (results/xview3; no generations)."""
    return _phase2_root(arg, "DEFAULT_RESULTS_ROOT", "results")


def cache_project() -> Path:
    """The folder P that holds the phase-1 roots and the phase-2 roots at their cache-list names (P/cache/xview3,
    ..., P/weights, P/cache/xview3_t, P/cache/xview3_dcells, P/cache/xview3_tlabels, P/results/xview3; xrun's
    defaults read at call time, string-only). Roots in different folders are a refusal: the names of a
    cache_hashes block would not resolve (M8)."""
    proj = xrun.cache_root(None).parent.parent
    roots = [(rel, getattr(xrun, fn)(None)) for fn, rel in PHASE1_PROJECT_ROOTS]
    roots += [(rel, globals()[fn]()) for fn, _attr, rel in PHASE2_ROOTS]
    bad = [rel for rel, root in roots if root != proj.joinpath(*rel.split("/"))]
    if bad:
        raise xrun.RunRefused(f"the phase-1 and phase-2 roots do not lie in one project folder as the cache lists "
                              f"name them ({bad}): the T seal check cannot resolve its names")
    return proj


# ------------------------------------------------------------------ producers (A7, QA5, DEC22 item 1, DEC25 item 3 (k))


def producers_of(kind: str) -> Tuple[str, ...]:
    """The producers of a phase-2 cache kind: INFER_PRODUCERS for a learned kind, P2_PRODUCERS for every other one."""
    return INFER_PRODUCERS if kind in INFER_KINDS else P2_PRODUCERS


def p2_provenance(kind: str, *, gate_report_sha256: str, project=None) -> dict:
    """The provenance of a phase-2 cache: xrun.provenance with files=producers_of(kind) (never anything else; the
    input cache hashes of the D fine cells and the weight files of the learned kinds go into the cache meta and the
    record, DEC22 item 15 (b) and DEC25 item 3 (f))."""
    return xrun.provenance(kind, gate_report_sha256=gate_report_sha256, project=project, files=producers_of(kind))


# ------------------------------------------------------------------ power mode, machine, environment


def _real_run(argv: Sequence[str]) -> Tuple[int, str]:
    r = subprocess.run(list(argv), capture_output=True, text=True, timeout=SYSTEM_TIMEOUT_S, check=False)
    return r.returncode, r.stdout


def _system(cmd: Sequence[str], run: Optional[Callable] = None) -> Tuple[bool, str]:
    """(ok, stdout) of a system command through ``run``, else SYSTEM_RUN, else the real runner. While a test runs
    the real runner is refused (RuntimeError) before anything runs. A failing command (an OSError, a time-out, a
    non-zero return code, an answer that is not (int, str)) is (False, "") and never raises."""
    runner = run if run is not None else SYSTEM_RUN
    if runner is None:
        if xrun.is_testing():
            raise RuntimeError("a test reached the real pmset or sysctl runner; tests pass their own stand-in "
                               "(xp2run.SYSTEM_RUN or run=)")
        runner = _real_run
    try:
        rc, out = runner(list(cmd))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return False, ""
    if isinstance(rc, bool) or not isinstance(rc, int) or rc != 0 or not isinstance(out, str):
        return False, ""
    return True, out


#: the same runner under a public name (code round R7: the process list of scripts/x_timing.py)
system_output = _system


def _raw(text: str) -> str:
    """A raw value as printed, or xrun.WITHHELD when it cannot enter a record (rail 8)."""
    return text if xrun._bad_text(text) is None else xrun.WITHHELD


def read_powermode(*, run: Optional[Callable] = None) -> dict:
    """The raw power mode of pmset -g (DEC21 decision 6): every value of the lines "powermode <value>" and
    "lowpowermode <value>" as printed (strings, never converted); "powermode" and "lowpowermode" are the value
    when exactly one line holds the key, else None. An unreadable pmset gives pmset_ok False, never an exception
    (except the refusal of the real runner while a test runs)."""
    ok, out = _system((PMSET, "-g"), run)
    pm = [_raw(v) for v in _POWERMODE_RE.findall(out)] if ok else []
    lpm = [_raw(v) for v in _LOWPOWERMODE_RE.findall(out)] if ok else []
    return {"source": POWERMODE_SOURCE, "pmset_ok": ok, "powermode": pm[0] if len(pm) == 1 else None,
            "powermode_values": pm, "lowpowermode": lpm[0] if len(lpm) == 1 else None, "lowpowermode_values": lpm}


def _sysctl(key: str, run: Optional[Callable]) -> Optional[str]:
    ok, out = _system((SYSCTL, "-n", key), run)
    text = out.strip() if ok else ""
    return text or None


def _uint(text: Optional[str]) -> Optional[int]:
    return int(text) if text is not None and _UINT_RE.match(text) else None


def read_machine(*, run: Optional[Callable] = None) -> dict:
    """The machine of rule section 8.9 from sysctl (one call per key of SYSCTL_KEYS), compared with
    rule_v3.TIMING_MACHINE; logged, never refused in code round R4 (R7's preflight decides)."""
    chip = _sysctl(SYSCTL_KEYS["chip"], run)
    chip = None if chip is None else _raw(chip)
    cpu = _uint(_sysctl(SYSCTL_KEYS["cpu_cores"], run))
    perf = _uint(_sysctl(SYSCTL_KEYS["performance_cores"], run))
    eff = _uint(_sysctl(SYSCTL_KEYS["efficiency_cores"], run))
    mem = _uint(_sysctl(SYSCTL_KEYS["memory_bytes"], run))
    gib = round(mem / GiB, 3) if mem is not None else None
    described = None
    if None not in (chip, cpu, perf, eff, gib):
        described = f"{chip}, {cpu} CPU cores ({perf} performance, {eff} efficiency), {gib:g} GiB"
    return {"chip": chip, "cpu_cores": cpu, "performance_cores": perf, "efficiency_cores": eff,
            "memory_bytes": mem, "memory_gib": gib, "s8_9": rule_v3.TIMING_MACHINE,
            "matches_s8_9": described == rule_v3.TIMING_MACHINE}


def peak_rss_bytes(*, getrusage: Optional[Callable] = None, platform: Optional[str] = None) -> int:
    """ru_maxrss of this process in bytes (bytes on macOS, KiB elsewhere; DEC22 item 15 (g))."""
    usage = (getrusage if getrusage is not None else resource.getrusage)(resource.RUSAGE_SELF)
    value = int(usage.ru_maxrss)
    return value if (platform if platform is not None else sys.platform) == "darwin" else value * 1024


def run_environment(*, version_of: Optional[Callable[[str], str]] = None, run: Optional[Callable] = None,
                    system_run: Optional[Callable] = None) -> dict:
    """xrun.run_environment (pins, a PinMismatch refuses; macOS build; Python; seeds) plus "machine" (s8.9). The
    power mode is not part of it: it is stamped into each record (a power-mode change is no resume mismatch)."""
    return {**xrun.run_environment(version_of=version_of, run=run), "machine": read_machine(run=system_run)}


def strip_volatile(record: Mapping[str, object]) -> dict:
    """``record`` without the VOLATILE_FIELDS (top level only), for the comparison of a resumed record (C5)."""
    if not isinstance(record, Mapping):
        raise TypeError("a record is a mapping")
    return {k: v for k, v in record.items() if k not in VOLATILE_FIELDS}


# ------------------------------------------------------------------ the GPU of the learned steps (DEC21 decision 2)


def mps_ready(device: str) -> None:
    """RunRefused when ``device`` is "mps" and torch finds no MPS; nothing on another device. The driver asks after it
    has loaded the networks and before the first scene: the detector library would fall back to the CPU without a
    word, and rule section 7.3 fixes MPS."""
    if device == "mps" and not sys.modules["torch"].backends.mps.is_available():
        raise xrun.RunRefused("MPS is not available to torch, and the networks run on MPS only (rule section 7.3; the "
                              "detector library would fall back to the CPU without a word): nothing is computed")


def mps_facts(device: str) -> dict:
    """The MPS block of a scene record: the device, the memory that the driver holds now with its cached part and the
    recommended maximum (both None on another device), and the variables of MPS_LIMITS as they stand. torch has no
    peak counter for MPS, so the driver takes this one reading after the passes of a scene, before mps_empty_cache."""
    mps = sys.modules["torch"].mps if device == "mps" else None
    return {"device": device, "driver_allocated_bytes": None if mps is None else int(mps.driver_allocated_memory()),
            "recommended_max_bytes": None if mps is None else int(mps.recommended_max_memory()),
            **{name: os.environ.get(name) for name in MPS_LIMITS}}


def mps_empty_cache(device: str) -> None:
    """torch.mps.empty_cache() after a scene (DEC21 decision 2); nothing on another device."""
    if device == "mps":
        sys.modules["torch"].mps.empty_cache()


# ------------------------------------------------------------------ the phase-2 log (QA7)


class Phase2Log(xrun.Phase1Log):
    """The "phase2" section of the T G0-X log (default: x_holds.default_log("public"), read at call time). Every
    write goes through x_g0x.update_log(path, fn, section="phase2"); "g0x" is never touched. Every record carries
    the power block and the peak RSS read when it is written (``_stamp_fields``)."""

    SECTION = PHASE2_SECTION
    LOG_SPLIT = "public"
    SUMMARY_SUFFIX = SUMMARY_SUFFIX
    WHAT = "phase-2 log"
    TRASH_PREFIX = TRASH_PREFIX

    def __init__(self, path=None) -> None:
        if path is not None:
            x_holds, _ = xrun._scripts()
            name = Path(os.fspath(path)).name
            validation = Path(x_holds.G0X_LOG_REL[x_holds.VALIDATION]).name
            if name.casefold() == validation.casefold():
                raise xrun.RunRefused(f"the phase-2 log is never the validation G0-X log {validation}; the phase2 "
                                      f"section belongs to the T log "
                                      f"{Path(x_holds.G0X_LOG_REL[x_holds.PUBLIC]).name}")
        super().__init__(path)

    def _stamp_fields(self) -> dict:
        return {"power": read_powermode(), "peak_rss_bytes": peak_rss_bytes()}

    def stale_reasons(self) -> Dict[str, List[dict]]:
        """A7's logged reasons of the phase2 section, {module: [entry, ...]} (xrun.stale_reasons_of)."""
        return xrun.stale_reasons_of(self.read())


def default_phase2_log() -> Phase2Log:
    return Phase2Log()


# ------------------------------------------------------------------ the exit mapper (C6, DEC22 item 10)


def _tools() -> SimpleNamespace:
    """The script-side modules and the exception classes of the mapping, imported at call time (M17)."""
    x_holds, x_g0x = xrun._scripts()  # puts the scripts folder on sys.path
    import x_cachelist  # noqa: E402
    import x_download  # noqa: E402
    import x_draw  # noqa: E402
    from . import xphase1
    return SimpleNamespace(x_holds=x_holds, x_g0x=x_g0x, x_cachelist=x_cachelist, x_download=x_download,
                           x_draw=x_draw, Disagreement=xphase1.Disagreement,
                           LabelValueError=x_g0x.xlabels.LabelValueError)


def _differences_text(diffs, limit: int = 6) -> str:
    diffs = [d for d in diffs or [] if isinstance(d, Mapping)]
    out = [f"{d.get('category')} {d.get('field')}: logged {d.get('logged')!r}, now {d.get('now')!r}"
           for d in diffs[:limit]]
    more = len(diffs) - limit
    return "; ".join(out) + (f"; and {more} more" if more > 0 else "")


def map_exception(e: BaseException, *, rule_stop_reason: str = RULE_STOP_REASON) -> Optional[Exception]:
    """The exception that xrun.guarded_run maps for ``e`` (the x_phase1 _body table, C6): a RunRefused (exit 2, no
    record) for the rail and tool refusals, a RunStop (exit 4, a stop record) for x_g0x.RuleStop (caught before
    its base x_g0x.Refused), an integrity disagreement, a contour format error and a label value error; None for
    what guarded_run maps itself (DiskPause, RunStop, RunRefused, DataAccessRefused) and for everything else (an
    internal error, exit 3)."""
    if isinstance(e, (xrun.DiskPause, xrun.RunStop, xrun.RunRefused, xroot.DataAccessRefused)):
        return None
    if isinstance(e, xrun.ProjectPathRefused):
        return xrun.RunRefused(str(e))
    t = _tools()
    if isinstance(e, (t.x_holds.RealLogRefused, t.x_holds.HoldLogError, t.x_cachelist.RealProjectRefused)):
        return xrun.RunRefused(str(e))
    if isinstance(e, t.x_g0x.RuleStop):
        return xrun.RunStop(str(e), record_fields={"reason": rule_stop_reason})
    if isinstance(e, (t.x_g0x.Refused, t.x_draw.DrawRefused, t.x_download.Refused)):
        return xrun.RunRefused(str(e))
    if isinstance(e, t.Disagreement):
        diffs = getattr(e, "differences", [])
        return xrun.RunStop(f"{e} ({_differences_text(diffs)}): stop and ask the author (A5)",
                            record_fields={"reason": "disagreement", "differences": diffs})
    if isinstance(e, (xview3.ContourFormatError, t.LabelValueError)):
        return xrun.RunStop(f"{e}: stop and ask the author", record_fields={"reason": type(e).__name__})
    return None


class _EndLog:
    """The log that guarded_main gives to xrun.guarded_run, which calls only ``append_event`` on it, for the record of
    an end. A second call (the same end written again after a Ctrl-C) writes nothing when the first one had reached
    the log: one end leaves one record, and a stop one hold."""

    def __init__(self, log) -> None:
        self._log = log
        self._before: Optional[int] = None

    def append_event(self, record: Mapping[str, object]) -> dict:
        events = self._log.read().get("events") or []
        if self._before is None:
            self._before = len(events)
        want = strip_volatile(xrun.jsonable(record))
        for e in events[self._before:]:
            if isinstance(e, Mapping) and all(k in e and e[k] == v for k, v in want.items()):
                return dict(e)
        return self._log.append_event(record)


def guarded_main(step: str, body: Callable[[], Tuple[int, str]], *, log: Phase2Log,
                 env: Optional[Mapping[str, object]] = None, emit: Optional[Callable[..., None]] = None,
                 rule_stop_reason: str = RULE_STOP_REASON) -> int:
    """Run ``body`` (which writes its own records and returns (exit code, summary)) through xrun.guarded_run with
    the phase-2 exit mapping, always writing the record before the message is emitted:

    KeyboardInterrupt -> interrupted record {step, message, env fields}, 3 (no hold); DiskPause -> disk_pause, 3;
    RunStop -> stop (unless already written), 4; x_g0x.RuleStop -> stop with reason ``rule_stop_reason``, 4; the
    refusals of map_exception -> no record, 2; a disagreement, a contour format error or a label value error ->
    stop, 4; any other exception -> internal_error, 3. ``env`` (read when an end record is written, so a preflight
    may fill it later) holds the fields added to the end records, for example {"environment": ...}.

    Only a Ctrl-C that interrupts ``body`` is an interrupted run. Once ``body`` has ended, a Ctrl-C (while the end
    record is written or waits for the log lock, or while the summary is printed) never replaces that end: its text
    is shown at once and the end goes through guarded_run once more, with one record in all and its own exit code. The
    same holds for a Ctrl-C while ``body`` unwinds from a stop (in a finally block, or a with block that waits for
    worker threads) or handles one: the stop is the end (``_stop_behind``). A second Ctrl-C there gives up the record:
    exit 3, as for every end record that cannot be written, with a message that names the end and asks for the
    author; an end that leaves no record of its own (``_code_without_record``) keeps its exit code."""
    if not isinstance(rule_stop_reason, str) or not _REASON_RE.match(rule_stop_reason):
        raise ValueError(f"the rule stop reason must be a plain lower-case name, got {rule_stop_reason!r}")
    out = emit if emit is not None else xrun._default_emit

    def more() -> dict:
        return dict(env) if env is not None else {}

    ended: list = []  # how the body ended: its result, or the exception that left it and its traceback at that time

    def wrapped() -> Tuple[int, str]:
        if not ended:
            try:
                ended.append(body())
            except Exception as e:  # noqa: BLE001  (mapped, or left to guarded_run as an internal error)
                ended.extend((e, e.__traceback__))
        if not isinstance(ended[0], Exception):
            return ended[0]
        mapped = map_exception(ended[0], rule_stop_reason=rule_stop_reason)
        if mapped is None:  # with its first traceback: an internal_error record made twice is the same record
            raise ended[0].with_traceback(ended[1])
        raise mapped from None

    end_log = _EndLog(log)
    try:
        return xrun.guarded_run(step, wrapped, log=end_log, emit=out, extra=more)
    except KeyboardInterrupt as e:
        if not ended:
            stop = _stop_behind(e, rule_stop_reason)
            if stop is None:
                return _interrupted(step, log, out, more)
            ended.extend((stop, stop.__traceback__))
    head = f"Ctrl-C after step {step} had ended ({_end_text(ended[0])})"
    try:
        out(f"{head}: the end stays as it is; its record is written again if it is missing, also when that has to wait "
            f"for the log lock", err=True)
        return xrun.guarded_run(step, wrapped, log=end_log, emit=out, extra=more)
    except KeyboardInterrupt as e:
        code = _code_without_record(ended[0], rule_stop_reason)
        if code is not None:
            out(f"{head}, twice: step {step} had ended with exit code {code}; only the printing of its message was "
                f"interrupted", err=True)
            return code
        out(f"{head}, twice: the end record could not be written, or not confirmed ({type(e).__name__}); without it no "
            f"hold keeps a later run back: read the phase-2 log and ask the author before any later run", err=True)
        return EXIT_INTERNAL


def _stop_behind(e: BaseException, rule_stop_reason: str) -> Optional[Exception]:
    """The stop that the step was unwinding from, or handling, when the Ctrl-C ``e`` came: the nearest exception of its
    __context__ chain that is a RunStop or maps to one (``map_exception``); None for an interrupted run."""
    node = e.__context__
    while node is not None:
        if isinstance(node, xrun.RunStop) or isinstance(map_exception(node, rule_stop_reason=rule_stop_reason),
                                                        xrun.RunStop):
            return node
        node = node.__context__
    return None


def _code_without_record(end, rule_stop_reason: str) -> Optional[int]:
    """The exit code of an end that leaves no record of its own: a returned result (its code), a refusal (2) or a stop
    that the step had written already (4); None for an end whose record may be missing."""
    if not isinstance(end, Exception):
        return int(end[0])
    mapped = map_exception(end, rule_stop_reason=rule_stop_reason) or end
    if isinstance(mapped, (xrun.RunRefused, xroot.DataAccessRefused)):
        return EXIT_REFUSED
    return EXIT_STOP if isinstance(mapped, xrun.RunStop) and mapped.record_written else None


def _end_text(end) -> str:
    """One line on how a step ended, for the messages of a Ctrl-C that came after it."""
    if isinstance(end, BaseException):
        return f"{type(end).__name__}: {xrun.scrub_text(str(end))}"
    return "it had returned; nothing is left to record"


def _interrupted(step: str, log, out: Callable[..., None], more: Callable[[], dict]) -> int:
    """The end of a run interrupted by Ctrl-C: the interrupted record (exit 3), never a hold."""
    text = (f"interrupted at step {step}: {INTERRUPTED_MESSAGE}; no hold, a later run resumes as after a pause")
    try:
        try:
            extra = {k: v for k, v in more().items() if k not in ("step", "message")}
        except Exception:  # noqa: BLE001  (the record is written without the extra fields)
            extra = {}
        log.append_event(xrun.safe_record("interrupted", step=step, message=INTERRUPTED_MESSAGE, **extra))
    except (Exception, KeyboardInterrupt) as e2:  # a second Ctrl-C included: say so, the exit stays 3
        out(f"{text} (the end record could not be written: {type(e2).__name__}: {xrun.scrub_text(str(e2))})",
            err=True)
        return EXIT_INTERNAL
    out(text, err=True)
    return EXIT_INTERNAL


# ------------------------------------------------------------------ disk rails (QA16, QA19)


def gate_run_disk_check(free_bytes: int, *, temp_bytes: int = GATE_RUN_TEMP_BYTES) -> dict:
    """QA19 (a): a full gate run after streaming may start only if the free disk minus its temporary files stays at
    the C-X2 level, free - temp >= 75 GiB; the main session aborts and asks the author otherwise."""
    free = xrun._check_bytes(free_bytes, "free disk")
    temp = xrun._check_bytes(temp_bytes, "gate-run temporary bytes")
    after = free - temp
    return {"ok": after >= GATE_RUN_FLOOR_GIB * GiB, "free_gib": round(free / GiB, 3),
            "after_gib": round(after / GiB, 3), "floor_gib": int(GATE_RUN_FLOOR_GIB)}
