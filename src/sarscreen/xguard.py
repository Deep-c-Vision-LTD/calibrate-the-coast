"""The s0.3 guard of phase 2 (code round R4b of xview3_dev/PHASE2_PLAN.md, P2-04).

Rule version 4.0 (ANALYSIS_RULE_v4.md), section 0.3: on T no result combines labels with scores, thresholds or
detections before the synthetic tests pass and the code that produces Table I is complete (DEVIATIONS.md entry 2),
after the label-free caches are sealed and the labels were read with geometry only. The conditions are the eight of
question QA1 (DEC20), with the author decisions on the R4 design (DEC22 items 5 to 8, 12 and 13) and on the R4a rules
(DEC23); INTERFACES.md section 20.26 fixes the names, section 20.6 the guard_open record. Not a producer: no cache
content depends on this file.

Every condition fails closed: an input that is missing, malformed or unreadable is a problem, never a pass. Each
problem has one name, and PROBLEMS maps the name to its QA1 condition (0: the guard itself):

  (1) freeze, draw, pins               both rule hash files, the manifest and the draw record verify, the pins hold
  (2) gate_report                      junit_status of the standard report, with required=xroot.REQUIRED_TEST_FILES
      phase2_tests_not_required        a file of PLANNED_TEST_FILES is not in that tuple
  (3) outcome_script_missing, outcome_tests_missing, outcome_script_uncovered, report_stale
  (4) table1_flag                      --table1-code-complete was not given
  (5) t_log, t_incomplete, t_items_undecided, contingents_unlogged, d_order, shoreline_item9, raster_check,
      restream_pending, hold, t_caches_unsealed
      t_caches_stale                   a producing module other than LABEL_TOOL_FILES changed since the T seal (DEC22
                                       item 3, DEC23 item 10): rerun, or the author, comes first
  (6) labels_record_missing, labels_record_stops, labels_items_undecided, labels_before_seal, labels_not_bound,
      labels_read_open
      labels_tool_changed              a file of the label tool is not the one that made the labels record any more
  (7) guard_not_open, code_changed, outcome_script_changed, t_seal_changed, labels_record_changed
                                       (current_token: what guard_open bound is not what is there now)
  (8) entry37_missing                  no entry from GUARD_ENTRY on that is later than the public labels record
      approval_missing, approval_in_future, approval_before_labels, approval_before_raster_check,
      approval_before_seal, approval_before_entry37, approval_before_report

  guard_facts(project, log, *, gate) -> GuardFacts     the only reader: plain values, nothing written, no label file;
      the T log and the downloader logs are read again after the sealed caches are hashed, and a change is a problem
      ("t_log"; the rule of DEC23 item 4): the same command given again judges what another tool logged
  problems_of(facts, *, table1_code_complete, approved, now)          pure: every condition of an opening
  guard_problems(project, log, *, gate, table1_code_complete, approved)   the two together, now read at the call
  open_outcome_gate(project, log, *, gate, table1_code_complete, approved, environment) -> OutcomeToken
      refused (GuardRefused, nothing written) with any problem; otherwise the write-once record
      phase2.guard_open.<gate report SHA-256>. A later gate report needs its own opening (QA1 (7)) under a new key;
      the records of earlier openings stay as they are.
  current_token(project, log, *, gate) -> OutcomeToken
      at the start of every guarded run: every condition (1) to (3), (5) and (6) again, and the report, the code, the
      outcome scripts, the seal with its hashes and the labels record equal to what guard_open bound. The approval
      and entry 37 belong to the opening: DEVIATIONS.md may grow after it.
  require_token(token, what)           every function that combines T labels with anything calls it
  t_state(...), t_item_problems(...), cx3_problems(...)   the pure T helpers shared with scripts/x_phase2.py (C15)

A hold, a pending re-stream or any other problem is a refusal (GuardRefused, an xrun.RunRefused: exit 2, no record;
INTERFACES.md section 20.19). The six outcome scripts exist since code round R8b: R6a added the first two, R6b the
third, R7 the fourth (scripts/x_timing.py), R8a the fifth (scripts/x_secondary.py) and R8b the sixth
(scripts/x_report.py); nothing is switched on here.

Times are UTC texts YYYY-MM-DDTHH:MM:SSZ, compared strictly (the same second is not later); file times are floored
to whole seconds. Tests: open_outcome_gate and current_token refuse while PYTEST_ENV (this module's own attribute) is
set, before any file call; guard_facts refuses the project folder while a test runs (xrun.guard_path).

Imports: xroot and xrun; the script modules at call time. Never imported: xexit (C12; parse_utc and utc_now are copies
that a test compares), the label modules and the cache producers.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from . import xroot, xrun

#: The scripts that compute results with T labels (PHASE2_PLAN.md P2-04), in plan order, each with its test files.
OUTCOME_TEST_FILES: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "scripts/x_tlabels.py": ("tests/test_x_tlabels_script.py", "tests/test_xp2labels.py"),
    "scripts/x_calib.py": ("tests/test_x_calib_script.py", "tests/test_xp2calib.py", "tests/test_xgates.py"),
    "scripts/x_table1.py": ("tests/test_x_table1_script.py", "tests/test_xp2table.py"),
    "scripts/x_timing.py": ("tests/test_x_timing_script.py", "tests/test_xtiming.py",
                            "tests/test_xsession.py"),  # R7: the harness has its own module (DEC31)
    "scripts/x_secondary.py": ("tests/test_x_secondary_script.py", "tests/test_xp2secondary.py"),
    "scripts/x_report.py": ("tests/test_x_report_script.py", "tests/test_xp2report.py",
                            "tests/test_phase2_rehearsal.py"),
})
OUTCOME_SCRIPTS: Tuple[str, ...] = tuple(OUTCOME_TEST_FILES)
#: Every phase-2 test file of plan section 10, the three extras of DEC22 item 15 (d) (C2), tests/test_xsession.py
#: (code round R7: the harness has its own module, sarscreen.xsession) and tests/test_x_tcheck_script.py (code round
#: R8b: the label-free checks of DEC26, DEC33 item 2).
PLANNED_TEST_FILES: Tuple[str, ...] = tuple(sorted(
    {f for files in OUTCOME_TEST_FILES.values() for f in files}
    | {"tests/test_xguard.py", "tests/test_xp2cache.py", "tests/test_xphase2.py", "tests/test_x_phase2_script.py",
       "tests/test_xp2infer.py", "tests/test_x_phase2_infer.py",
       "tests/test_xp2run.py", "tests/test_x_tcachelist.py", "tests/test_x_g0x_binding.py",
       "tests/test_x_tcheck_script.py"}))
GUARD_KIND = "guard_open"
#: the DEVIATIONS.md entry appended before the guard opens (plan P2-26); its number shifts up when a contingent entry
#: comes first
GUARD_ENTRY = 37
#: the producing modules whose change leaves the T caches as sealed (DEC23 item 10): a copy of xphase2.LABEL_TOOL_FILES
LABEL_TOOL_FILES: Tuple[str, ...] = ("src/sarscreen/xg0x.py", "src/sarscreen/xlabels.py")
WHAT = "the s0.3 guard"
PYTEST_ENV = "PYTEST_CURRENT_TEST"  # read at call time; a test renames it here only
#: The results of a complete public labels record: G0-X items 10 to 14 as (item, check) -> decided consequence.
LABEL_RESULTS: Mapping[Tuple[int, str], str] = MappingProxyType({
    (10, ""): "none", (11, ""): "log", (12, "label_join"): "none", (12, ""): "log", (13, ""): "none", (14, ""): "log"})
PROBLEMS: Mapping[str, int] = MappingProxyType({
    "pytest": 0, "token": 0, "already_open": 0, "not_checked": 0,
    "freeze": 1, "draw": 1, "pins": 1,
    "gate_report": 2, "phase2_tests_not_required": 2,
    "outcome_script_missing": 3, "outcome_tests_missing": 3, "outcome_script_uncovered": 3, "report_stale": 3,
    "table1_flag": 4,
    "t_log": 5, "t_incomplete": 5, "t_items_undecided": 5, "contingents_unlogged": 5, "d_order": 5,
    "shoreline_item9": 5, "raster_check": 5, "restream_pending": 5, "hold": 5, "t_caches_unsealed": 5,
    "t_caches_stale": 5,
    "labels_record_missing": 6, "labels_record_stops": 6, "labels_items_undecided": 6, "labels_before_seal": 6,
    "labels_not_bound": 6, "labels_read_open": 6, "labels_tool_changed": 6,
    "guard_not_open": 7, "code_changed": 7, "outcome_script_changed": 7, "t_seal_changed": 7,
    "labels_record_changed": 7,
    "entry37_missing": 8, "approval_missing": 8, "approval_in_future": 8, "approval_before_labels": 8,
    "approval_before_raster_check": 8, "approval_before_seal": 8, "approval_before_entry37": 8,
    "approval_before_report": 8})
MAX_LISTED = 5
GATE_CONFIG_FILES = ("conftest.py", "pytest.ini")  # in the project folder: they decide what the gate run collects
_STALE_TEXT = "JUnit report is not newer than"  # how xroot.junit_status words a stale report
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
Pair = Tuple[str, str]  # (problem name, detail)


class GuardProblem(NamedTuple):
    condition: int  # the QA1 condition, PROBLEMS[name]
    name: str
    detail: str  # safe to print and to log (rail 8)


class GuardRefused(xrun.RunRefused):
    """The guard refuses (exit 2, no record). ``problems``: every GuardProblem; the message has one line for each."""

    def __init__(self, problems: Sequence[GuardProblem]) -> None:
        self.problems: List[GuardProblem] = list(problems)
        super().__init__("\n".join([f"{WHAT} refuses (rule section 0.3)"]
                                   + [f"condition ({p.condition}) {p.name}: {p.detail}" for p in self.problems]))


# ------------------------------------------------------------------ times and small readers


def parse_utc(text) -> str:
    """``text`` if it is a UTC time of the decision files, YYYY-MM-DDTHH:MM:SSZ (no fraction, no offset, a real
    calendar time); ValueError otherwise. A copy of sarscreen.xexit.parse_utc (C12)."""
    if not isinstance(text, str) or not _UTC_RE.match(text):
        raise ValueError("a time is written YYYY-MM-DDTHH:MM:SSZ (UTC, whole seconds)")
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError(f"{text} is not a calendar time") from None
    return text


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _later(a, b) -> bool:
    """Whether both are UTC times and ``a`` is strictly later than ``b``."""
    try:
        return parse_utc(a) > parse_utc(b)
    except ValueError:
        return False


def _floor_utc(seconds: float) -> str:
    return datetime.fromtimestamp(int(seconds // 1), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scripts() -> SimpleNamespace:
    """The script-side modules, imported at call time, so that this module imports from src alone."""
    x_holds, x_g0x = xrun._scripts()  # puts the scripts folder on sys.path
    import x_cachelist  # noqa: E402
    import x_download  # noqa: E402
    import x_draw  # noqa: E402
    import x_tcachelist  # noqa: E402
    return SimpleNamespace(x_holds=x_holds, x_g0x=x_g0x, x_cachelist=x_cachelist, x_download=x_download,
                           x_draw=x_draw, x_tcachelist=x_tcachelist)


def _get(node, *keys):
    """The value under ``keys``, or None where one is missing or a node on the way is not an object."""
    for k in keys:
        node = node.get(k) if isinstance(node, Mapping) else None
    return node


def _some(texts: Sequence[str]) -> str:
    more = f" (and {len(texts) - MAX_LISTED} more)" if len(texts) > MAX_LISTED else ""
    return "; ".join(texts[:MAX_LISTED]) + more


def _named(pairs: Sequence[Pair]) -> List[GuardProblem]:
    """One GuardProblem per name, in PROBLEMS order (so by condition), its details joined. "not_checked" says that a
    fact is missing although nothing explains it; beside a problem that does it is left out."""
    by: Dict[str, List[str]] = {}
    for name, detail in pairs:
        by.setdefault(name, []).append(detail)
    if len(by) > 1:
        by.pop("not_checked", None)
    order = list(PROBLEMS)
    return [GuardProblem(PROBLEMS[n], n, xrun.scrub_text("; ".join(by[n]))) for n in sorted(by, key=order.index)]


# ------------------------------------------------------------------ the T state, shared with x_phase2.py (C15)


class TState(NamedTuple):
    t_order: List[str]
    t_end: str
    d_order: List[str]
    generation: int  # the newest generation of the T caches: the highest one a t_rerun opened, 0 without one
    open_holds: List[int]  # the phase2 event indices of the open driver holds
    pending: List[str]  # the T scenes whose re-stream waits for check --rasters
    seal_index: Optional[int]  # the phase2 event index of the latest t_read_only
    seal_intact: bool  # its record still holds (nothing is hashed here)
    labels_read: bool  # a public labels record or a read of the public label file exists


def _events(section) -> List[Mapping]:
    """The events of a phase2 section; ValueError when the section or its events are out of form."""
    if not isinstance(section, Mapping):
        raise ValueError("the phase2 section of the T log is not a JSON object")
    ev = section.get("events", [])
    if not (isinstance(ev, list) and all(isinstance(e, Mapping) for e in ev)):
        raise ValueError("the events of the phase2 section are not a list of records")
    return ev


def t_state(*, t_order: Sequence[str], t_end: str, d_order: Sequence[str], states: Mapping[str, object],
            phase2_section: Mapping, public_log: Mapping) -> TState:
    """The state of T from what was read already (no file call): the T and D orders with how T ended
    (x_g0x.complete_t, the phase-1 d_sets record), the downloader states, the phase2 section ({} for a log without
    one) and the whole JSON object of the T log. A section out of form, or an order that x_tcachelist refuses, is a
    ValueError or TypeError: the callers refuse, they never go on."""
    s = _scripts()
    opened = [e.get("generation") for e in _events(phase2_section) if e.get("kind") == s.x_tcachelist.RERUN_KIND]
    if not all(isinstance(g, int) and not isinstance(g, bool) and g >= 1 for g in opened):
        raise ValueError("a t_rerun record of the phase2 section names no generation 1 or more")
    seal = s.x_tcachelist.latest_t_read_only(phase2_section)
    # without rehash the project is compared with the project folder and not used, so any other folder serves
    broken = s.x_tcachelist.t_seal_problems(os.sep, phase2_section, t_order=t_order, d_order=d_order, rehash=False)
    try:
        read = s.x_g0x.public_labels_read(public_log)
    except s.x_g0x.Refused as e:
        raise ValueError(str(e)) from None
    return TState(list(t_order), t_end, list(d_order), max(opened, default=0),
                  s.x_tcachelist.phase2_open_holds(phase2_section),
                  s.x_download.pending_t_restreams(states, list(t_order), phase2_section),
                  None if seal is None else seal[0], broken == [], read)


def _item(record, item: int) -> Mapping:
    """The one result of a G0-X item in a scene record of the g0x section; {} when there is none or more than one."""
    results = _get(record, "results")
    results = results if isinstance(results, list) else []
    found = [r for r in results if isinstance(r, Mapping) and r.get("item") == item]
    return found[0] if len(found) == 1 else {}


def t_item_problems(t_order: Sequence[str], *, public_g0x, outcomes: Mapping[str, str]) -> List[Tuple[str, str]]:
    """(scene, problem) for every T scene whose G0-X items 2 to 8 are not decided, [] when all are. Items 2 to 5:
    ``outcomes`` ({scene: x_download.SceneState.outcome()}) is "passed". Items 6 to 8: the scene record of
    ``public_g0x`` (the "g0x" section of the T log) holds item 6 passed, item 7 decided (none or C-X3) and item 8
    with its value counts. Pure."""
    out: List[Tuple[str, str]] = []
    for sid in t_order:
        rec = _get(public_g0x, "scenes", sid)
        r6, r7 = _item(rec, 6), _item(rec, 7)
        counts = _get(_item(rec, 8), "details", "counts")
        if outcomes.get(sid) != "passed":
            out.append((sid, f"items 2 to 5 are not passed (the downloader logs say {outcomes.get(sid)})"))
        if not (r6.get("passed") is True and r6.get("consequence") == "none"):
            out.append((sid, f"item 6 is not passed (consequence {r6.get('consequence')})"))
        if r7.get("consequence") not in ("none", "C-X3"):
            out.append((sid, f"item 7 is not decided (consequence {r7.get('consequence')})"))
        if not (isinstance(counts, Mapping) and counts):
            out.append((sid, "item 8 has no value counts"))
    return out


def cx3_problems(t_order: Sequence[str], *, public_g0x, pass_t) -> List[Tuple[str, str]]:
    """(scene, problem) for every T scene whose pass_t_scene record in ``pass_t`` (one generation) says another C-X3
    state than G0-X item 7 now, [] when none does. Pure."""
    return [(sid, "the pass_t_scene record and G0-X item 7 differ on C-X3") for sid in t_order
            if _get(pass_t, sid, "cx3")
            is not (_item(_get(public_g0x, "scenes", sid), 7).get("consequence") == "C-X3")]


# ------------------------------------------------------------------ the facts


@dataclass(frozen=True)
class GuardFacts:
    """What guard_facts read, as plain values. ``found`` holds the problems of the inputs themselves (an input
    that could not be read is one of them, and its value is None here)."""

    found: Tuple[Pair, ...]
    report_sha256: Optional[str]
    report_utc: Optional[str]  # the modification time of the gate report
    outcome_scripts: Mapping[str, str]  # {script: SHA-256} of those that exist
    code_digest: Optional[str]
    deviations: Optional[Mapping[str, object]]  # sha256, entries, mtime_utc of DEVIATIONS.md
    g0x: Optional[Mapping]  # the "g0x" section of the T log
    phase2: Optional[Mapping]  # its "phase2" section
    outcomes: Optional[Mapping[str, str]]  # {T scene: SceneState.outcome()}
    state: Optional[TState]
    stale_modules: Tuple[str, ...]  # producers changed since the seal; LABEL_TOOL_FILES alone are no problem
    label_tool_changed: Optional[Tuple[str, ...]]  # LABEL_TOOL_FILES changed since the labels record; None: not known


def _names_script(test_file: Path, script: str) -> bool:
    """Whether a test file imports the script or names its file in a string."""
    stem, base = Path(script).stem, Path(script).name
    for node in ast.walk(ast.parse(test_file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(a.name == stem for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == stem:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and base in node.value:
            return True
    return False


def _script_pairs(project: Path) -> List[Pair]:
    """The part of condition (3) that reads code files only (scripts/ and tests/): every outcome script exists, with
    its test files, one of which imports or names it."""
    out: List[Pair] = []
    missing = [s for s in OUTCOME_SCRIPTS if not (project / s).is_file()]
    tests = {s: [t for t in OUTCOME_TEST_FILES[s] if (project / t).is_file()] for s in OUTCOME_SCRIPTS}
    absent = [t for s in OUTCOME_SCRIPTS for t in OUTCOME_TEST_FILES[s] if t not in tests[s]]
    bare = [s for s in OUTCOME_SCRIPTS if s not in missing and tests[s]
            and not any(_names_script(project / t, s) for t in tests[s])]
    if missing:
        out.append(("outcome_script_missing", f"{len(missing)} of {len(OUTCOME_SCRIPTS)} missing: "
                                              f"{', '.join(missing)}"))
    if absent:
        out.append(("outcome_tests_missing", ", ".join(absent)))
    if bare:
        out.append(("outcome_script_uncovered", f"no test file imports or names {', '.join(bare)}"))
    return out


def code_digest(project) -> str:
    """SHA-256 over every *.py of xroot.SOURCE_DIRS, as junit_status lists them, and GATE_CONFIG_FILES: one line
    "<name><tab><SHA-256>" per file in name order. It sees an edit whose modification time was put back."""
    proj = Path(os.fspath(project))
    names = sorted([p.relative_to(proj).as_posix() for d in xroot.SOURCE_DIRS for p in (proj / d).rglob("*.py")
                    if "__pycache__" not in p.parts] + [n for n in GATE_CONFIG_FILES if (proj / n).is_file()])
    h = hashlib.sha256()
    for n in names:
        h.update(f"{n}\t{hashlib.sha256((proj / n).read_bytes()).hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


def _checked_draw(project: Path, s: SimpleNamespace) -> Tuple[dict, Dict[str, List[str]]]:
    """The frozen manifest and the split orders of the draw record, recomputed (x_download.checked_draw)."""
    check = s.x_draw.verify_freeze(project)
    manifest, manifest_sha, _ = s.x_draw.read_frozen_manifest(project, check)
    data = (project / s.x_draw.DRAW_RECORD_REL).read_bytes()
    draw = s.x_download.checked_draw(manifest, manifest_sha, json.loads(data.decode("utf-8")), check,
                                     hashlib.sha256(data).hexdigest())
    return manifest, {k: list(draw["splits"][k]["order"]) for k in (s.x_holds.PUBLIC, s.x_holds.VALIDATION)}


def _phase1_d(s: SimpleNamespace) -> List[str]:
    d = _get(s.x_g0x.read_log(s.x_holds.default_log(s.x_holds.VALIDATION)), "phase1", "d_sets", "D")
    if not (isinstance(d, list) and d and all(isinstance(x, str) for x in d)):
        raise ValueError("the phase1 section of the validation log holds no d_sets record with the D order")
    return d


def _deviations(project: Path, s: SimpleNamespace) -> dict:
    p = project / s.x_g0x.DEVIATIONS_NAME
    data = p.read_bytes()
    mtime = p.stat().st_mtime  # after the read, so an append in between can only make the approval too early
    return {"sha256": hashlib.sha256(data).hexdigest(), "mtime_utc": _floor_utc(mtime),
            "entries": s.x_tcachelist.deviation_entry_numbers(data.decode("utf-8"))}


def _stale_modules(phase2, project: Path, s: SimpleNamespace) -> List[str]:
    seal = s.x_tcachelist.latest_t_read_only(phase2)
    if seal is None:
        return []  # no seal: a problem of its own
    recorded = seal[1].get("producer_hashes")
    if not (isinstance(recorded, Mapping) and recorded):
        raise ValueError("the t_read_only record holds no producer_hashes")
    return xrun.stale_modules(recorded, project=project)


def _label_tool_changed(g0x, project: Path) -> Optional[Tuple[str, ...]]:
    """The files of the label tool that differ from those that made the public labels record; None when the record does
    not name exactly those files."""
    made_by = _get(g0x, "labels", "public", "label_tool_hashes")
    if not isinstance(made_by, Mapping) or set(made_by) != set(LABEL_TOOL_FILES):
        return None
    return tuple(xrun.stale_modules(made_by, project=project))


def guard_facts(project, log, *, gate: xroot.Gate) -> GuardFacts:
    """Everything the conditions need. ``project``: the folder with the code, the frozen files, the gate
    report, DEVIATIONS.md and the cache roots (xp2run.cache_project() of a real run); ``log``: the xp2run.Phase2Log;
    ``gate``: the read gate of the data root that holds the downloader logs. The sealed caches are hashed again
    (minutes on the real data); after that the T log and the downloader states must still be the ones read before it,
    as in a public labels run (DEC23 item 4). While a test runs, the project folder is refused before any file call."""
    proj = xrun.guard_path(project, "the project of the guard")
    s = _scripts()
    found: List[Pair] = []

    def read(name: str, fn: Callable):
        """``fn()``, or None with the problem ``name`` when the input cannot be read, whatever the reason."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  (fail-closed: no exception of a reader opens the guard)
            found.append((name, f"{type(e).__name__}: {e}"))
            return None

    frozen = read("freeze", lambda: xroot.verify_freeze(proj))
    draw = None if frozen is None else read("draw", lambda: _checked_draw(proj, s))
    read("pins", xrun.check_pins)

    report = read("gate_report", lambda: xroot.junit_status(xroot.standard_report(proj), proj,
                                                            required=xroot.REQUIRED_TEST_FILES)) or {}
    if report and report["ok"] is not True:
        stale = [p for p in report["problems"] if p.startswith(_STALE_TEXT)]
        other = [p for p in report["problems"] if p not in stale]
        found += [("report_stale", p) for p in stale]
        if other or not stale:
            found.append(("gate_report", _some(other) or "the report is not ok"))
    if report.get("mtime") is not None:  # junit_status compares the report with the *.py of SOURCE_DIRS only
        found += [("report_stale", f"{_STALE_TEXT} {n}: re-run the tests") for n in read("report_stale", lambda: [
            n for n in GATE_CONFIG_FILES if (proj / n).stat().st_mtime >= report["mtime"]]) or []]
    unrequired = sorted(set(PLANNED_TEST_FILES) - set(xroot.REQUIRED_TEST_FILES))
    if unrequired:
        found.append(("phase2_tests_not_required", f"not in xroot.REQUIRED_TEST_FILES: {', '.join(unrequired)}"))
    found += read("outcome_script_uncovered", lambda: _script_pairs(proj)) or []
    scripts = read("outcome_script_missing", lambda: xrun.module_hashes(
        [x for x in OUTCOME_SCRIPTS if (proj / x).is_file()], project=proj)) or {}
    digest = read("code_changed", lambda: code_digest(proj))
    deviations = read("entry37_missing", lambda: _deviations(proj, s))

    data = read("t_log", lambda: s.x_g0x.read_log(log.path))
    g0x, phase2 = (None, None) if data is None else (data.get("g0x", {}), data.get("phase2", {}))
    d_order = read("d_order", lambda: _phase1_d(s))
    states = t = outcomes = state = None
    if draw is not None:
        manifest, orders = draw
        public, validation = orders[s.x_holds.PUBLIC], orders[s.x_holds.VALIDATION]
        states = read("t_incomplete", lambda: s.x_g0x.scene_states(gate.root, manifest, gate=gate))
    if states is not None:
        t = read("t_incomplete", lambda: s.x_g0x.complete_t(public, states, gate.root, gate=gate))
        held = read("hold", lambda: s.x_g0x.held_in_order(states, s.x_g0x.received_in_order(states, public), log.path,
                                                          s.x_holds.PUBLIC))
        if held:
            found.append(("hold", f"received public scene(s) with an open G0-X stop: {', '.join(held)}"))
        hold = read("hold", lambda: s.x_holds.phase_two_hold(states, validation, WHAT, read=s.x_g0x.read_log))
        if hold:
            found.append(("hold", hold))
    if t is not None and d_order is not None and data is not None:
        outcomes = {sid: states[sid].outcome() for sid in t[0]}
        state = read("t_log", lambda: t_state(t_order=t[0], t_end=t[1], d_order=d_order, states=states,
                                              phase2_section=phase2, public_log=data))
        broken = read("t_caches_unsealed", lambda: s.x_tcachelist.t_seal_problems(proj, phase2, t_order=t[0],
                                                                                  d_order=d_order))
        if broken:
            found.append(("t_caches_unsealed", "; ".join(broken)))
        unchanged = read("t_log", lambda: s.x_g0x.read_log(log.path) == data and s.x_g0x.scene_states(
            gate.root, manifest, gate=gate) == states)
        if unchanged is False:
            found.append(("t_log", "the T log or the downloader logs changed during the checks (another tool wrote to "
                                   "them): give the same command again"))
    modules = read("t_caches_unsealed", lambda: _stale_modules(phase2, proj, s)) or []
    tool = read("labels_tool_changed", lambda: _label_tool_changed(g0x, proj))
    mtime = report.get("mtime")
    return GuardFacts(tuple(found), report.get("report_sha256"), None if mtime is None else _floor_utc(mtime), scripts,
                      digest, deviations, g0x, phase2, outcomes, state, tuple(modules), tool)


# ------------------------------------------------------------------ the conditions


def _labels(f: GuardFacts):
    return _get(f.g0x, "labels", "public")


def _t_pairs(f: GuardFacts, s: SimpleNamespace) -> Iterator[Pair]:
    """Condition (5) from the logs (the G0-X holds and the seal are problems of guard_facts already)."""
    st, k = f.state, f.state.generation
    if _get(f.phase2, "t_sets", "T_order") != st.t_order or _get(f.phase2, "t_sets", "D") != st.d_order:
        yield "t_incomplete", "the t_sets record is missing or names another T or D than the logs"
    undecided = [f"{sid}: {text}" for sid, text in t_item_problems(st.t_order, public_g0x=f.g0x, outcomes=f.outcomes)]
    undecided += [f"{sid}: no passing t_item8_completion record" for sid in st.t_order
                  if _get(f.phase2, s.x_tcachelist.gen_key("t_item8_completion", k), sid, "passed") is not True]
    if undecided:
        yield "t_items_undecided", _some(undecided)
    unlogged = []
    if _get(f.phase2, "t_sets", "T_end") != st.t_end:
        unlogged.append(f"t_sets does not say how T ended ({st.t_end})")
    unlogged += [f"{sid}: {text}" for sid, text in cx3_problems(
        st.t_order, public_g0x=f.g0x, pass_t=_get(f.phase2, s.x_tcachelist.gen_key("pass_t", k)))]
    if unlogged:
        yield "contingents_unlogged", _some(unlogged)
    if _get(s.x_g0x.latest_item9(f.g0x, "shoreline", "public"), "passed") is not True:
        yield "shoreline_item9", "the latest item 9 record of shoreline/public is missing or not passed"
    if st.open_holds:
        yield "hold", f"{len(st.open_holds)} open driver hold(s), the first at phase2 event {st.open_holds[0]}"
    if st.pending:
        yield "restream_pending", s.x_download.restream_pending_text(st.pending, WHAT)


def _raster_pairs(f: GuardFacts, s: SimpleNamespace) -> Iterator[Pair]:
    """Plan P2-26 step 1: the newest raster check entry of every T scene is good and later than the labels run."""
    newest: Dict[str, Mapping] = {}
    for e in f.phase2.get("events", []):
        if e.get("kind") == s.x_download.RASTER_CHECK_KIND:
            scenes = e.get("scenes")
            if not (isinstance(scenes, list) and all(isinstance(_get(x, "scene"), str) for x in scenes)):
                yield "raster_check", "a t_raster_check record is out of form"
                return
            newest.update({x["scene"]: x for x in scenes})
    rec = _labels(f)
    bad = [sid for sid in f.state.t_order if _get(newest, sid, "ok") is not True
           or (rec is not None and not _later(newest[sid].get("utc"), _get(rec, "checked_utc")))]
    if bad:
        yield "raster_check", ("no passing check --rasters after the public labels run for " + _some(bad))


def _label_pairs(f: GuardFacts, s: SimpleNamespace) -> Iterator[Pair]:
    """Condition (6): the public labels record itself, complete, without a stop, later than the seal and bound to it,
    to T and to the label file that item 9 passed (QA3, DEC22 items 5, 12 and 13), and made by the present label tool,
    which the outcome scripts use as well."""
    rec = _labels(f)
    if not isinstance(rec, Mapping):
        yield "labels_record_missing", "the T log holds no public labels record (x_g0x.py labels --split public)"
        return
    results = rec.get("results")
    results = results if isinstance(results, list) and all(isinstance(r, Mapping) for r in results) else []
    stops = [r for r in results if r.get("consequence") in s.x_holds.STOP_CONSEQUENCES]
    if stops:
        yield "labels_record_stops", "stopping result(s) of item(s) " + ", ".join(str(r.get("item")) for r in stops)
    elif len(results) != len(LABEL_RESULTS) or not all(
            (item, check, want) in [(r.get("item"), r.get("check"), r.get("consequence")) for r in results]
            for (item, check), want in LABEL_RESULTS.items()):
        yield "labels_items_undecided", "the record does not hold one decided result for each of items 10 to 14"
    seal = s.x_tcachelist.latest_t_read_only(f.phase2)
    if seal is not None and not _later(rec.get("checked_utc"), seal[1].get("utc")):
        yield "labels_before_seal", "the record is not later than the latest t_read_only"
    item9 = s.x_g0x.latest_item9(f.g0x, "label", "public") or {}
    loose = [what for what, ok in (
        ("the accepted scenes are not T", rec.get("accepted") == f.state.t_order),
        ("the latest item 9 record of label/public is missing or not passed", item9.get("passed") is True),
        ("the label file is not the one of the latest item 9 record",
         None not in (rec.get("label_file"), rec.get("label_file_sha256"))
         and rec.get("label_file") == _get(item9, "details", "file")
         and rec.get("label_file_sha256") == _get(item9, "details", "sha256")),
        ("the record does not name the latest t_read_only",
         seal is None or rec.get("t_read_only_index") == seal[0])) if not ok]
    if loose:
        yield "labels_not_bound", "; ".join(loose)
    if f.label_tool_changed is None:
        yield "labels_tool_changed", "the label tool that made the record is not known or cannot be compared"
    elif f.label_tool_changed:
        yield "labels_tool_changed", (f"{', '.join(f.label_tool_changed)} changed since the labels record was made: "
                                      f"take the change back, or go the way of INTERFACES.md section 20.27 (after an "
                                      f"item 13 or join stop the labels run with --rerun-after-fix)")
    try:
        reads = [i for i, _ in s.x_g0x.public_label_reads({"g0x": f.g0x})]
    except s.x_g0x.Refused as e:
        yield "labels_read_open", str(e)
        return
    if rec.get("label_read_index") not in reads or max(reads) != rec.get("label_read_index"):
        yield "labels_read_open", ("the latest read of the public label file is not the one of the labels record (a "
                                   "labels run ended without its record)")


def _standing_pairs(f: GuardFacts) -> Iterator[Pair]:
    """The conditions that hold at an opening and at every guarded run after it."""
    yield from f.found
    stale = sorted(set(f.stale_modules) - set(LABEL_TOOL_FILES))
    if stale:
        yield "t_caches_stale", (f"{', '.join(stale)} changed since the T caches were sealed: x_phase2.py verify names "
                                 f"the way out")
    if f.report_sha256 is None or f.code_digest is None or f.deviations is None or f.state is None:
        yield "not_checked", "the gate report, the code, DEVIATIONS.md or the state of T was not read"
    if f.state is not None:
        s = _scripts()
        yield from _t_pairs(f, s)
        yield from _raster_pairs(f, s)
        yield from _label_pairs(f, s)


def _guard_entry(f: GuardFacts) -> Optional[int]:
    """The number of the DEVIATIONS.md entry of plan P2-26, which logs the public label read: the first one from
    GUARD_ENTRY on that is later than the labels record, whose deviations_last_entry is the last one before it. The
    entry of a fix that the labels run answered is not it. None: no such entry, or a record without that number."""
    rec = _labels(f)
    last = GUARD_ENTRY - 1 if rec is None else _get(rec, "deviations_last_entry")  # no record: a problem of its own
    if type(last) is not int:
        return None
    return min((n for n in f.deviations["entries"] if n >= GUARD_ENTRY and n > last), default=None)


def _opening_pairs(f: GuardFacts, table1_code_complete, approved, now: str) -> Iterator[Pair]:
    """Conditions (4) and (8), and one opening per gate report."""
    opened = _get(f.phase2, GUARD_KIND)
    if opened is not None and (not isinstance(opened, Mapping) or f.report_sha256 in opened):
        yield "already_open", "guard_open holds a record for this gate report (or is out of form)"
    if table1_code_complete is not True:
        yield "table1_flag", "--table1-code-complete was not given (DEVIATIONS.md entry 2)"
    if f.deviations is not None and _guard_entry(f) is None:
        yield "entry37_missing", (f"DEVIATIONS.md has no entry with a number of {GUARD_ENTRY} or more that is later "
                                  f"than the public labels record (plan P2-26)")
    try:
        parse_utc(approved)
    except ValueError as e:
        yield "approval_missing", f"--approved: {e}"
        return
    if approved > parse_utc(now):
        yield "approval_in_future", f"the approval ({approved}) is later than now ({now})"
    s = _scripts()
    raster = s.x_tcachelist._latest(f.phase2, s.x_download.RASTER_CHECK_KIND)
    seal = s.x_tcachelist.latest_t_read_only(f.phase2)
    for name, what, t in (
            ("approval_before_labels", "the public labels record", _get(_labels(f), "checked_utc")),
            ("approval_before_raster_check", "the latest t_raster_check", raster and raster[1].get("utc")),
            ("approval_before_seal", "the latest t_read_only", seal and seal[1].get("utc")),
            ("approval_before_entry37", "the last change of DEVIATIONS.md", _get(f.deviations, "mtime_utc")),
            ("approval_before_report", "the gate report", f.report_utc)):
        if t is None:
            yield "not_checked", f"the approval against {what}"
        elif not _later(approved, t):
            yield name, f"the approval ({approved}) is not later than {what} ({t})"


def problems_of(facts: GuardFacts, *, table1_code_complete: bool, approved: Optional[str],
                now: str) -> List[GuardProblem]:
    """Every condition of an opening on facts read before: [] only when all hold. No file call; the same facts give
    the same list, in PROBLEMS order."""
    return _named([*_standing_pairs(facts), *_opening_pairs(facts, table1_code_complete, approved, now)])


def guard_problems(project, log, *, gate: xroot.Gate, table1_code_complete: bool,
                   approved: Optional[str]) -> List[GuardProblem]:
    """problems_of the facts read now. Like xroot.junit_status it may run under pytest on a synthetic project."""
    facts = guard_facts(project, log, gate=gate)
    return problems_of(facts, table1_code_complete=table1_code_complete, approved=approved, now=utc_now())


# ------------------------------------------------------------------ the token


TOKEN_FIELDS: Tuple[str, ...] = ("gate_report_sha256", "approved", "code_digest", "t_read_only_index", "generation",
                                 "t_cache_hashes_sha256", "labels_record_sha256")


class _TokenKey:
    """Module-private proof that a token came from this module, bound to its values (so dataclasses.replace cannot
    move it to another gate report or turn a synthetic token real)."""

    __slots__ = ("values",)

    def __init__(self, values: tuple) -> None:
        self.values = values


@dataclass(frozen=True)
class OutcomeToken:
    """Admission to the T outcomes. Never construct directly: open_outcome_gate, current_token or synthetic_token."""

    real: bool  # False only from synthetic_token
    gate_report_sha256: str  # the key of its guard_open record
    approved: str
    code_digest: str
    t_read_only_index: int
    generation: int
    t_cache_hashes_sha256: str
    labels_record_sha256: str
    _key: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not _genuine(self):
            raise GuardRefused(_named([("token", "an OutcomeToken comes only from sarscreen.xguard")]))

    def as_dict(self) -> dict:
        """The plain object that guard_open stores."""
        return {n: getattr(self, n) for n in TOKEN_FIELDS}


def _genuine(token) -> bool:
    key = getattr(token, "_key", None)
    return (type(token) is OutcomeToken and type(key) is _TokenKey
            and key.values == tuple(getattr(token, n, None) for n in ("real",) + TOKEN_FIELDS))


def _make_token(real: bool, values: Mapping[str, object]) -> OutcomeToken:
    args = {n: values[n] for n in TOKEN_FIELDS}
    return OutcomeToken(real=real, **args, _key=_TokenKey((real, *args.values())))


def _refuse_under_pytest(what: str) -> None:
    if PYTEST_ENV in os.environ:
        raise GuardRefused(_named([("pytest", f"{what} is refused during a pytest run")]))


def synthetic_token(**fields) -> OutcomeToken:
    """A token for tests (real False, placeholder values unless given): refused unless a pytest run is on."""
    if PYTEST_ENV not in os.environ:
        raise GuardRefused(_named([("token", "a synthetic token exists only during a pytest run")]))
    unknown = sorted(set(fields) - set(TOKEN_FIELDS))
    if unknown:
        raise TypeError(f"unknown token field(s) {unknown}")
    return _make_token(False, {"gate_report_sha256": "0" * 64, "approved": "2026-01-01T00:00:00Z",
                               "code_digest": "0" * 64, "t_read_only_index": 0, "generation": 0,
                               "t_cache_hashes_sha256": "0" * 64, "labels_record_sha256": "0" * 64, **fields})


def require_token(token, what: str) -> OutcomeToken:
    """``token`` if it admits ``what`` to the T outcomes: made by this module and unchanged, a real one outside pytest,
    a synthetic one inside. GuardRefused otherwise."""
    testing = PYTEST_ENV in os.environ
    if not _genuine(token):
        why = "no token of the s0.3 guard was given (xguard.current_token)"
    elif token.real and testing:
        why = "a real token is refused during a pytest run"
    elif not token.real and not testing:
        why = "a synthetic token is refused outside a pytest run"
    else:
        return token
    raise GuardRefused(_named([("token", f"{what}: {why}")]))


# ------------------------------------------------------------------ opening and using the guard


def _sealed_hashes(f: GuardFacts, s: SimpleNamespace):
    """The cache_hashes block of the verification that the latest t_read_only names, or None."""
    seal = s.x_tcachelist.latest_t_read_only(f.phase2)
    index = None if seal is None else _get(seal[1], "verification", "index")
    ev = f.phase2["events"] if seal is not None else []
    return ev[index].get("cache_hashes") if isinstance(index, int) and 0 <= index < len(ev) else None


def _bound(f: GuardFacts, s: SimpleNamespace) -> dict:
    """The token values of the facts but the approval; None where a fact is missing."""
    block, labels = _sealed_hashes(f, s), _labels(f)
    return {"gate_report_sha256": f.report_sha256, "code_digest": f.code_digest,
            "t_read_only_index": None if f.state is None else f.state.seal_index,
            "generation": None if f.state is None else f.state.generation,
            "t_cache_hashes_sha256": None if block is None else s.x_cachelist.record_sha256(block),
            "labels_record_sha256": None if labels is None else s.x_cachelist.record_sha256(labels)}


def open_outcome_gate(project, log, *, gate: xroot.Gate, table1_code_complete: bool, approved: Optional[str],
                      environment: Mapping[str, object]) -> OutcomeToken:
    """Open the s0.3 guard: refused under pytest before anything else; GuardRefused with every problem, and nothing
    written, unless all conditions hold; otherwise one write-once record phase2.guard_open.<gate report SHA-256> with
    the fields of INTERFACES.md section 20.6 and the evidence (the outcome scripts, the code digest, the hashes of the
    sealed caches, DEVIATIONS.md, the producers changed since the seal). ``environment``: xp2run.run_environment()."""
    _refuse_under_pytest("open_outcome_gate")
    f = guard_facts(project, log, gate=gate)
    problems = problems_of(f, table1_code_complete=table1_code_complete, approved=approved, now=utc_now())
    if problems:
        raise GuardRefused(problems)
    s = _scripts()
    token = _make_token(True, {**_bound(f, s), "approved": approved})
    rec = xrun.make_record(
        GUARD_KIND, gate_report_sha256=f.report_sha256, approved=approved, table1_code_complete=True,
        labels_checked_utc=_labels(f)["checked_utc"], labels_record_sha256=token.labels_record_sha256,
        t_read_only_index=f.state.seal_index,
        t_raster_check_index=s.x_tcachelist._latest(f.phase2, s.x_download.RASTER_CHECK_KIND)[0],
        entry37=_guard_entry(f), generation=f.state.generation, token=token.as_dict(), environment=dict(environment),
        outcome_scripts=dict(f.outcome_scripts), code_digest=f.code_digest, t_cache_hashes=_sealed_hashes(f, s),
        deviations={"sha256": f.deviations["sha256"], "last_entry": max(f.deviations["entries"]),
                    "mtime_utc": f.deviations["mtime_utc"]},
        stale_modules=list(f.stale_modules))
    try:
        log.write_once((GUARD_KIND, f.report_sha256), rec)
    except xrun.WriteOnceRefused as e:  # another opening was faster
        raise GuardRefused(_named([("already_open", str(e))])) from None
    return token


def current_token(project, log, *, gate: xroot.Gate) -> OutcomeToken:
    """The token of the opening that cites the current gate report, at the start of every guarded run: refused under
    pytest before anything else; GuardRefused unless the standing conditions hold again and everything that guard_open
    bound is unchanged (QA1 (7)). A hold that was released does not need a new opening."""
    _refuse_under_pytest("current_token")
    f = guard_facts(project, log, gate=gate)
    pairs = list(_standing_pairs(f))
    rec = _get(f.phase2, GUARD_KIND, f.report_sha256)
    stored = _get(rec, "token")
    if not (isinstance(stored, Mapping) and set(stored) == set(TOKEN_FIELDS)):
        pairs.append(("guard_not_open", "no guard_open record for the current gate report: a changed .py file or a new "
                                        "gate run needs a new opening with the author's approval (QA1 (7))"))
        raise GuardRefused(_named(pairs))
    now = _bound(f, _scripts())
    changed = {n for n in now if now[n] is None or now[n] != stored[n]}
    if "code_digest" in changed:
        pairs.append(("code_changed", "a .py file of src/sarscreen, scripts or tests, conftest.py or pytest.ini "
                                      "differs from the opening"))
    if dict(f.outcome_scripts) != rec.get("outcome_scripts"):
        pairs.append(("outcome_script_changed", "an outcome script differs from the opening"))
    if changed & {"t_read_only_index", "generation", "t_cache_hashes_sha256"}:
        pairs.append(("t_seal_changed", "the T caches were sealed again after the opening"))
    if "labels_record_sha256" in changed:
        pairs.append(("labels_record_changed", "the public labels record differs from the opening"))
    if "gate_report_sha256" in changed:
        pairs.append(("guard_not_open", "the guard_open record names another gate report than its key"))
    if pairs:
        raise GuardRefused(_named(pairs))
    return _make_token(True, stored)
