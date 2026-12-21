"""The phase-1 exit checklist (code round R3 of xview3_dev/PHASE1_PLAN.md, section 7; P1-22, P1-24 and P1-26).

Author decision 6 of 10 Dec 2026 (DEC11): ``x_phase1.py exit-report`` fills the 21 items of the checklist of plan
section 7 from the logs, writes one report file logs/x_phase1_exit_report_<UTC>.md per run (its SHA-256 in the
exit_report record) and carries the author's confirmations forward. The items that rest on author actions outside
any log take a confirmation, ``--confirmed N=<the author's chat answer time>``, for N in CONFIRMABLE (2: the
modification-time comparison; 3: the contingent entries and answer times; 17: no public parse; 20: Trash emptied,
no local snapshot, the T dry run; 21: the Spotlight list and paused updates). Item 13 counts caches accepted as
stale with a logged reason as met but lists them (the R1 caches of part p1 and the learning records of part
learning of the verification record); item 16 checks the disk readings of the phase1 section only.
Before the removal of D (no remove_d record) items 19 to 21 are pending.

Pure: this module opens no file and imports the standard library only. The driver scripts/x_phase1.py reads the
logs, the frozen files, the gate report, DEVIATIONS.md and the caches, fills ``ExitInputs`` and calls
``evaluate`` and ``render``. In src/ and scripts/ it is imported directly by scripts/x_phase1.py and
scripts/x_report.py (deviations_entries) only (outside them only tests import it), and it is on no
producer list of sarscreen.xrun (A7), so it may change in a later round without making a cache stale.

Statuses: "met"; "not_met" (the machine part fails); "needs_confirmation" (the machine part holds and the item
waits for the author's confirmation); "pending" (items 19 to 21 before the removal of D). ``remove-d`` requires
items 1 to 18 to be met in the exit report the author approved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: the 21 items of plan section 7 (number, short title), in order
CHECKLIST: Tuple[Tuple[int, str], ...] = (
    (1, "frozen rule files verify, unchanged and read-only"),
    (2, "gate report fresh for the final code"),
    (3, "DEVIATIONS entries 25 to 27 and the R3 entry with their data state"),
    (4, "no held G0-X stop and no open driver hold"),
    (5, "G0-X for D complete"),
    (6, "the C1 record written before any training"),
    (7, "C-X3 scenes, reasons and count, alignment medians and member log"),
    (8, "the C2-X record complete, the variant frozen"),
    (9, "groups and S-CFAR cells cached"),
    (10, "the G1 record complete"),
    (11, "the detector chain complete"),
    (12, "the S-CLS chain complete"),
    (13, "the verification record complete, assembly passed, no refused stale provenance"),
    (14, "the caches are read-only"),
    (15, "software versions, seeds and the macOS build logged and equal to the pins"),
    (16, "free disk never below 60 GiB"),
    (17, "no public file parsed"),
    (18, "S1 (2), (3), (4), (5), (7), (8), (9), (15) and (13) built, tested and in the gate report"),
    (19, "the author's approval of this checklist recorded"),
    (20, "the 20 D folders moved to the Trash, the Trash emptied, 78 GiB free, the phase-2 start check passes"),
    (21, "item 9 for the public files, the Spotlight privacy list and paused updates"),
)
TITLES: Mapping[int, str] = dict(CHECKLIST)
STATUSES: Tuple[str, ...] = ("met", "not_met", "pending", "needs_confirmation")
CONFIRMABLE: Tuple[int, ...] = (2, 3, 17, 20, 21)
#: the S1 items of plan section 8 whose passing tests (test_s1_<n>_*) item 18 looks for in the gate report
S1_TESTS: Tuple[int, ...] = (2, 3, 4, 5, 7, 8, 9, 15, 13)
#: the items remove-d requires to be met in the approved exit report (author decision 5 of 10 Dec 2026)
REMOVE_D_ITEMS: Tuple[int, ...] = tuple(range(1, 19))
#: the items that stay pending until the remove_d record exists
AFTER_REMOVAL: Tuple[int, ...] = (19, 20, 21)
#: DEVIATIONS entries of item 3 (entry 27 was taken by P1-01; R3's entry is the first entry from 28 naming R3)
DEVIATION_ENTRIES: Tuple[int, ...] = (25, 26, 27)
R3_ENTRY_FROM = 28
GiB = 1 << 30
FLOOR_BYTES = 60 * GiB  # rule section 1 Acquisition (rule_v3.MIN_FREE_GIB)
#: S1 (3): 60 + 15 + 3 GiB free before the first T position (x_download.PHASE2_START_FREE_BYTES, passed by the driver)
PHASE_TWO_FREE_BYTES = 78 * GiB
#: kinds of the training steps item 6 compares the C1 record with (records and events)
TRAINING_KEYS: Tuple[str, ...] = ("detector_dry_run", "detector_training", "scls_800", "scls_400", "scls_half")
TRAINING_EVENTS: Tuple[str, ...] = ("mps_lock", "detector_epoch", "infra_restart", "scls_epoch", "scls_800",
                                    "scls_400", "scls_half", "scls_core_store")
SCENE_ITEMS: Tuple[int, ...] = (3, 4, 5, 6, 8)  # G0-X items of a scene record that must be present and not stop
LABEL_ITEMS: Tuple[int, ...] = (10, 11, 12, 13, 14)

_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_ENTRY_RE = re.compile(r"^\*\*(\d+)\.\s*(.*)$")
_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ItemResult:
    """One checklist item: its status (STATUSES), the evidence in words (no path, no link) and, for a confirmable
    item, the time of the author's confirmation in force (None without one)."""

    item: int
    title: str
    status: str
    evidence: str
    confirmed_utc: Optional[str] = None

    def __post_init__(self) -> None:
        if self.item not in TITLES:
            raise ValueError(f"checklist item {self.item!r} is not one of 1 to 21")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    def as_record(self) -> dict:
        return {"item": self.item, "title": self.title, "status": self.status, "evidence": self.evidence,
                "confirmed_utc": self.confirmed_utc}


@dataclass(frozen=True)
class ExitInputs:
    """What the driver read for the checklist (every value plain data; the driver opened the files).

    section: the phase1 section of the validation G0-X log; g0x: its g0x section; public_g0x: the g0x section of
    the public G0-X log ({} when there is none). frozen_files: frozen file name -> True if it has a write bit
    (item 1: every file listed in both hash files and both hash files themselves). gate: the facts of the read
    gate ({"real": bool, ...}). deviations: deviations_entries of
    DEVIATIONS.md. chain: the final chain of the driver ({"verification": index or None, "read_only": index or
    None, "refusals", "changed", "writable": lists of problems}). sealed_writable: sealed names (folders and crop
    files) that have a write bit now. testcases: (file, qualified test name, passed) of the gate report.
    d_folders_present: D scenes whose folder is still under the data root (read after the removal only).
    free_bytes: free bytes of the cache-root volume now. phase_two_problems: the downloader's phase-2 start check
    (None before the removal). confirmations: item -> UTC of the author's confirmation in force.
    core_file_in_place: the B6 store record of a temporary core file without its cleanup record. open_holds: the
    open driver holds of the section as xrun.open_holds_of gives them (the logic of the driver's hold check; None:
    not read, item 4 not met). Item 4 has no input for held G0-X scenes: the driver's D-state check stops on one
    before any report is written. expected_env: the run environment of this run (its pins passed
    xrun.check_pins, A12; its seeds are the constants of rule section 15). software: the pins of rule section 15
    (rule_v3.SOFTWARE); version_matches: the pin comparison of the driver (xrun._version_matches; None: exact
    equality), the reference of item 15."""

    d: Tuple[str, ...]
    section: Mapping[str, object]
    g0x: Mapping[str, object]
    public_g0x: Mapping[str, object] = field(default_factory=dict)
    freeze_ok: bool = False
    frozen_files: Mapping[str, bool] = field(default_factory=dict)
    gate: Mapping[str, object] = field(default_factory=dict)
    deviations: Mapping[int, Mapping[str, object]] = field(default_factory=dict)
    chain: Mapping[str, object] = field(default_factory=dict)
    sealed_writable: Tuple[str, ...] = ()
    testcases: Tuple[Tuple[str, str, bool], ...] = ()
    required_files: Tuple[str, ...] = ()
    d_folders_present: Tuple[str, ...] = ()
    free_bytes: Optional[int] = None
    phase_two_problems: Optional[Tuple[str, ...]] = None
    confirmations: Mapping[int, str] = field(default_factory=dict)
    core_file_in_place: bool = False
    open_holds: Optional[Tuple[Mapping[str, object], ...]] = None
    stop_consequences: Tuple[str, ...] = ("stop", "C-X1")
    expected_env: Mapping[str, object] = field(default_factory=dict)
    software: Mapping[str, str] = field(default_factory=dict)
    version_matches: Optional[Callable[[str, str, str], bool]] = None
    floor_bytes: int = FLOOR_BYTES
    phase_two_free_bytes: int = PHASE_TWO_FREE_BYTES


# ------------------------------------------------------------------ small parsers


def parse_utc(text) -> str:
    """``text`` if it is a UTC time of the decision files, YYYY-MM-DDTHH:MM:SSZ (no fraction, no offset, a real
    calendar time); ValueError otherwise."""
    if not isinstance(text, str) or not _UTC_RE.match(text):
        raise ValueError("a time is written YYYY-MM-DDTHH:MM:SSZ (UTC, whole seconds)")
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError(f"{text} is not a calendar time") from None
    return text


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def deviations_entries(text: str) -> Dict[int, dict]:
    """The bold numbered entries of DEVIATIONS.md ("**N. title ...**" at the start of a line): {N: {"title": the
    first line of the entry without the number and the bold marks, "has_data_state": whether the entry's text
    holds "data state" (any case)}}. An entry runs to the next entry line."""
    out: Dict[int, dict] = {}
    cur: Optional[int] = None
    body: List[str] = []

    def close() -> None:
        if cur is not None and cur not in out:
            joined = "\n".join(body)
            out[cur] = {"title": body[0].replace("**", "").strip() if body else "",
                        "has_data_state": "data state" in joined.casefold()}

    for line in str(text).splitlines():
        m = _ENTRY_RE.match(line)
        if m:
            close()
            cur, body = int(m.group(1)), [m.group(2)]
        elif cur is not None:
            body.append(line)
    close()
    return out


def r3_entry(entries: Mapping[int, Mapping[str, object]]) -> Optional[int]:
    """The DEVIATIONS entry of code round R3: the first entry numbered R3_ENTRY_FROM or later whose title names
    R3 (a word), or None."""
    for n in sorted(entries):
        if n >= R3_ENTRY_FROM and re.search(r"\bR3\b", str(entries[n].get("title") or "")):
            return n
    return None


def _events(section: Mapping[str, object]) -> List[object]:
    ev = section.get("events") if isinstance(section, Mapping) else None
    return list(ev) if isinstance(ev, (list, tuple)) else []


def _last(ev: Sequence[object], kind: str, *, after: int = -1, stage: Optional[str] = None) -> Optional[int]:
    for i in range(len(ev) - 1, after, -1):
        e = ev[i]
        if isinstance(e, Mapping) and e.get("kind") == kind and (stage is None or e.get("stage") == stage):
            return i
    return None


def chain_indices(section: Mapping[str, object]) -> Dict[str, Optional[int]]:
    """The links of the final chain by event index (never by time: two events of the same second keep their log
    order): "verification" the last verification event of stage all; "read_only" the last read_only event after
    it; "exit_report" the last exit_report event after that read_only event (None where a link is missing)."""
    ev = _events(section)
    vi = _last(ev, "verification", stage="all")
    ri = _last(ev, "read_only", after=vi) if vi is not None else None
    ei = _last(ev, "exit_report", after=ri) if ri is not None else None
    return {"verification": vi, "read_only": ri, "exit_report": ei}


def free_readings(value) -> List[int]:
    """Every "free_bytes" integer of the mappings anywhere in ``value`` (the disk readings of the records)."""
    out: List[int] = []
    if isinstance(value, Mapping):
        fb = value.get("free_bytes")
        if isinstance(fb, int) and not isinstance(fb, bool):
            out.append(fb)
        for v in value.values():
            out.extend(free_readings(v))
    elif isinstance(value, (list, tuple)):
        for v in value:
            out.extend(free_readings(v))
    return out


def environment_records(value, where: str = "phase1") -> List[Tuple[str, Mapping[str, object]]]:
    """(where, environment) of every mapping anywhere in ``value`` that carries an "environment" mapping."""
    out: List[Tuple[str, Mapping[str, object]]] = []
    if isinstance(value, Mapping):
        env = value.get("environment")
        if isinstance(env, Mapping):
            out.append((where, env))
        for k, v in value.items():
            if k != "environment":
                out.extend(environment_records(v, f"{where}.{k}"))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            out.extend(environment_records(v, f"{where}[{i}]"))
    return out


def _names(items: Sequence[object], limit: int = 4) -> str:
    items = [str(x) for x in items]
    more = len(items) - limit
    return ", ".join(items[:limit]) + (f" and {more} more" if more > 0 else "")


def _map(section: Mapping[str, object], key: str) -> Mapping[str, object]:
    v = section.get(key) if isinstance(section, Mapping) else None
    return v if isinstance(v, Mapping) else {}


# ------------------------------------------------------------------ the items


def _confirmable(n: int, inp: ExitInputs, problems: List[str], evidence: str) -> Tuple[str, str, Optional[str]]:
    conf = inp.confirmations.get(n)
    if problems:
        return "not_met", "; ".join(problems), conf
    if conf is None:
        return "needs_confirmation", f"{evidence}; waits for the author's confirmation (--confirmed {n}=UTC)", None
    return "met", f"{evidence}; confirmed by the author at {conf}", conf


def _item1(inp: ExitInputs) -> Tuple[str, str]:
    writable = sorted(n for n, w in inp.frozen_files.items() if w)
    if not inp.freeze_ok:
        return "not_met", "the freeze check did not pass"
    if not inp.frozen_files:
        return "not_met", "no frozen file was checked"
    if writable:
        return "not_met", f"{len(writable)} frozen file(s) have a write bit (first: {writable[0]})"
    return "met", (f"both hash files verify; {len(inp.frozen_files)} frozen files without a write bit (the listed "
                   f"files and both hash files)")


def _item2(inp: ExitInputs) -> Tuple[str, str, Optional[str]]:
    g = inp.gate
    problems = [] if g.get("real") is True else ["the gate is not a real read gate (xroot.open_gate)"]
    return _confirmable(2, inp, problems, f"real read gate, {g.get('tests')} tests, report SHA-256 "
                                          f"{str(g.get('junit_sha256'))[:12]}...")


def _item3(inp: ExitInputs) -> Tuple[str, str, Optional[str]]:
    ent = inp.deviations
    problems = []
    for n in DEVIATION_ENTRIES:
        if n not in ent:
            problems.append(f"DEVIATIONS entry {n} is missing")
        elif not ent[n].get("has_data_state"):
            problems.append(f"DEVIATIONS entry {n} has no data state")
    r3 = r3_entry(ent)
    if r3 is None:
        problems.append(f"no DEVIATIONS entry from {R3_ENTRY_FROM} names R3")
    elif not ent[r3].get("has_data_state"):
        problems.append(f"DEVIATIONS entry {r3} (R3) has no data state")
    ev = _events(inp.section)
    counts = {k: sum(1 for e in ev if isinstance(e, Mapping) and e.get("kind") == k)
              for k in ("infra_restart", "supersede", "stale_reason", "release")}
    dry = _map(inp.section, "detector_dry_run")
    contingent = [f"{k} {v}" for k, v in counts.items()] + [
        f"c10 {'yes' if inp.section.get('c10') is not None else 'no'}",
        f"dry-run rerun {'yes' if (dry.get('b8_rerun') or (dry.get('attempt') or 1) != 1) else 'no'}",
        f"reruns {len(inp.section.get('reruns') or [])}"]
    return _confirmable(3, inp, problems, f"entries 25, 26, 27 and {r3} with their data state; contingent: "
                                          + ", ".join(contingent))


def _item4(inp: ExitInputs) -> Tuple[str, str]:
    """The open driver holds the driver read (xrun.open_holds_of). A held G0-X scene stops the driver's D-state
    check before any report is written, so a report exists only without one."""
    if inp.open_holds is None:
        return "not_met", "the open driver holds were not read"
    holds = list(inp.open_holds)
    if holds:
        first = holds[0] if isinstance(holds[0], Mapping) else {}
        return "not_met", (f"{len(holds)} open driver hold(s) (first: phase1 event {first.get('index')}, reason "
                           f"{first.get('reason')})")
    return "met", ("no open driver hold; no held G0-X scene (the D-state check of this run stops on one before the "
                   "report)")


def _results(scene: Mapping[str, object], item: int) -> List[Mapping[str, object]]:
    """Every result of a G0-X item in a scene record (an item may log several checks)."""
    return [r for r in scene.get("results") or [] if isinstance(r, Mapping) and r.get("item") == item]


def _item9_passed(files: Mapping[str, object], key: str) -> bool:
    recs = [r for r in (files.get(key) or []) if isinstance(r, Mapping) and r.get("item") == 9]
    return bool(recs) and recs[-1].get("passed") is True


def _item5(inp: ExitInputs) -> Tuple[str, str]:
    sec, stops = inp.section, tuple(inp.stop_consequences)
    scenes = _map(inp.g0x, "scenes")
    comp7, comp8 = _map(sec, "item7_completion"), _map(sec, "item8_completion")
    problems = []
    for s in inp.d:
        rec = scenes.get(s)
        if not isinstance(rec, Mapping):
            problems.append(f"{s}: no G0-X scene record")
            continue
        bad = [n for n in SCENE_ITEMS if not _results(rec, n) or any(r.get("consequence") in stops
                                                                     for r in _results(rec, n))]
        if bad:
            problems.append(f"{s}: G0-X item(s) {bad} missing or stopping")
        r7 = _results(rec, 7)
        decided = bool(r7) and (r7[-1].get("consequence"), r7[-1].get("passed")) in (("none", True), ("C-X3", False))
        if not decided and not isinstance(comp7.get(s), Mapping):
            problems.append(f"{s}: item 7 neither decided nor completed")
        if not isinstance(comp8.get(s), Mapping):
            problems.append(f"{s}: no item 8 completion")
    files = _map(inp.g0x, "files")
    for key in ("label/validation", "shoreline/validation"):
        if not _item9_passed(files, key):
            problems.append(f"no passing item 9 record of {key}")
    lab = _map(_map(inp.g0x, "labels"), "validation")
    res = [r for r in lab.get("results") or [] if isinstance(r, Mapping)]
    missing = [n for n in LABEL_ITEMS if not any(r.get("item") == n for r in res)]
    if not lab or missing:
        problems.append(f"the labels record of D lacks item(s) {missing or list(LABEL_ITEMS)}")
    if any(r.get("consequence") in stops for r in res):
        problems.append("the labels record of D holds a stopping result")
    if not isinstance(sec.get("item15"), Mapping):
        problems.append("no item 15 record")
    if problems:
        return "not_met", f"{len(problems)} gap(s): " + "; ".join(problems[:6])
    return "met", (f"items 3 to 8 for all {len(inp.d)} D scenes (item 7 decided or completed, item 8 completed), item "
                   f"9 of the validation files, items 10 to 14, item 15")


def _utc_of(rec) -> Optional[str]:
    u = rec.get("utc") if isinstance(rec, Mapping) else None
    return u if isinstance(u, str) and _UTC_RE.match(u) else None


def _item6(inp: ExitInputs) -> Tuple[str, str]:
    sec = inp.section
    c1 = _map(sec, "c1")
    if c1.get("consequence") != "none" or _utc_of(c1) is None:
        return "not_met", "no C1 record deciding C1 not in force"
    times = [(k, _utc_of(sec.get(k))) for k in TRAINING_KEYS if _utc_of(sec.get(k))]
    times += [(str(e.get("kind")), _utc_of(e)) for e in _events(sec)
              if isinstance(e, Mapping) and e.get("kind") in TRAINING_EVENTS and _utc_of(e)]
    if not times:
        return "met", f"C1 record at {c1['utc']}; no training record yet"
    first = min(times, key=lambda kt: kt[1])
    if not c1["utc"] < first[1]:
        return "not_met", f"the C1 record ({c1['utc']}) is not before the first training record ({first[0]} at {first[1]})"
    return "met", f"C1 record at {c1['utc']}, before the first training record ({first[0]} at {first[1]})"


def _item7(inp: ExitInputs) -> Tuple[str, str]:
    sec = inp.section
    pa = _map(sec, "pass_a")
    problems = []
    for s in inp.d:
        r = pa.get(s)
        if not isinstance(r, Mapping) or "cx3" not in r or "cx3_reason" not in r \
                or not isinstance(r.get("item7"), Mapping) or "alignment" not in r["item7"]:
            problems.append(f"{s}: no pass-A record with C-X3, reason and item 7 alignment")
    covered = set()
    for e in _events(sec):
        if isinstance(e, Mapping) and e.get("kind") == "member_log":
            covered |= {x.get("scene") for x in e.get("scenes") or [] if isinstance(x, Mapping)}
    if not set(inp.d) <= covered:
        problems.append(f"the member log misses {len(set(inp.d) - covered)} D scene(s)")
    if problems:
        return "not_met", "; ".join(problems[:6])
    cx3 = [s for s in inp.d if pa[s].get("cx3")]
    reasons = sorted({str(pa[s].get("cx3_reason")) for s in cx3})
    return "met", f"{len(cx3)} C-X3 scene(s) ({_names(cx3)}; reasons {_names(reasons)}); {len(inp.d)} alignments; member log"


def _item8(inp: ExitInputs) -> Tuple[str, str]:
    c2x = _map(inp.section, "c2x")
    if not c2x:
        return "not_met", "no c2x record"
    problems = []
    crit = c2x.get("criteria") if isinstance(c2x.get("criteria"), Mapping) else {}
    for v in ("V1", "V2", "V3"):
        c = crit.get(v)
        if not isinstance(c, Mapping) or "ship_on_land" not in c or "kappa" not in c:
            problems.append(f"{v} lacks criterion (i) or (ii)")
    if c2x.get("variant") not in ("V1", "V2", "V3") or not c2x.get("reason"):
        problems.append("no variant or reason")
    ql = c2x.get("quicklooks") if isinstance(c2x.get("quicklooks"), Mapping) else {}
    files = ql.get("files") if isinstance(ql.get("files"), Mapping) else {}
    if not files or not all(isinstance(v, str) and _HEX_RE.match(v) for v in files.values()):
        problems.append("the quicklook SHA-256 values are missing")
    if problems:
        return "not_met", "; ".join(problems)
    return "met", f"criteria (i) and (ii) for V1, V2 and V3; chose {c2x['variant']} ({c2x['reason']}); {len(files)} quicklooks"


def _complete(inp: ExitInputs) -> bool:
    ch = inp.chain
    return ch.get("verification") is not None and not ch.get("refusals") and not ch.get("changed")


def _verification(inp: ExitInputs) -> Mapping[str, object]:
    vi = inp.chain.get("verification")
    ev = _events(inp.section)
    return ev[vi] if isinstance(vi, int) and 0 <= vi < len(ev) and isinstance(ev[vi], Mapping) else {}


def _item9(inp: ExitInputs) -> Tuple[str, str]:
    if not _complete(inp):
        return "not_met", "no complete final verification record"
    rec = _verification(inp)
    files = _map(_map(rec, "cache_hashes"), "files")
    p1 = _map(_map(rec, "parts"), "p1")
    missing = [f"{s}/{k}" for s in inp.d for k in ("groups", "cfar_cells")
               if f"cache/xview3/{s}/{k}.npz" not in files]
    if p1.get("ok") is not True or missing:
        return "not_met", f"part p1 not ok or {len(missing)} groups or cfar_cells cache(s) not verified"
    return "met", f"groups and cfar_cells caches verified for all {len(inp.d)} D scenes"


def _item10(inp: ExitInputs) -> Tuple[str, str]:
    g1 = _map(inp.section, "g1")
    desc = _map(g1, "descriptive")
    gate = _map(g1, "gate")
    problems = []
    if g1.get("verdict") not in ("pass", "fail"):
        problems.append("no verdict")
    if not gate or not _map(desc, "i_marginal") or not _map(desc, "ii_db"):
        problems.append("forms (i) and (ii) are not both recorded")
    for name, form in (("gate", gate), ("i", _map(desc, "i_marginal")), ("ii", _map(desc, "ii_db"))):
        if form and not ("n_ak_ship_bearing" in form and "n_no_sea_ship_bearing" in form):
            problems.append(f"form {name} lacks the AK or no-sea ship-bearing count")
    if problems:
        return "not_met", "; ".join(problems)
    return "met", f"G1 {g1['verdict']}; forms (i) and (ii); AK {gate['n_ak_ship_bearing']} and no-sea " \
                  f"{gate['n_no_sea_ship_bearing']} ship-bearing units"


def _item11(inp: ExitInputs) -> Tuple[str, str]:
    sec = inp.section
    crops, prep, dry = _map(sec, "crops"), _map(sec, "detector_prepare"), _map(sec, "detector_dry_run")
    train, g2, cf1 = _map(sec, "detector_training"), _map(sec, "g2"), _map(sec, "c_f1")
    problems = []
    if not crops.get("manifest_sha256"):
        problems.append("no crops record with its manifest")
    if not prep.get("sha256") or not prep.get("origin"):
        problems.append("no prepare record with the COCO SHA-256 and origin")
    if not dry or "epochs" not in dry or "patience" not in dry or "conditions" not in dry:
        problems.append("no dry-run record with E, patience and conditions")
    if not train or not isinstance(train.get("timeout"), bool) or not isinstance(train.get("resumed"), bool) \
            or not isinstance(train.get("best_epoch"), int) or not _map(train, "frozen").get("sha256"):
        problems.append("no training record with timeout and resume flags, best epoch and frozen SHA-256")
    if not g2 or not _map(g2, "cache").get("sha256"):
        problems.append("no G2 record with its cached detections")
    if train.get("phase") == "retrain" and not isinstance(sec.get("c10"), Mapping):
        problems.append("a retrain without its C10 record")
    if not cf1 or "c_f1" not in cf1:
        problems.append("no c_F1 record")
    if problems:
        return "not_met", "; ".join(problems)
    return "met", (f"crops, COCO copy ({prep['origin']}), one dry run (E {dry['epochs']}, patience {dry['patience']}), "
                   f"training (best epoch {train['best_epoch']}, timeout {train['timeout']}, resumed "
                   f"{train['resumed']}), G2 {g2.get('verdict')}, C10 {'yes' if sec.get('c10') else 'no'}, c_F1 "
                   f"{cf1['c_f1']}")


def _item12(inp: ExitInputs) -> Tuple[str, str]:
    sec = inp.section
    problems = []
    if not _map(sec, "c11"):
        problems.append("no C11 record")
    for tag in ("800", "400", "half"):
        r = _map(sec, f"scls_{tag}")
        if not _map(r, "weights").get("sha256") or not _map(r, "auc_log").get("sha256"):
            problems.append(f"scls_{tag} lacks its weights or AUC log SHA-256")
    if not _map(sec, "scls_d2_scores"):
        problems.append("no D2 score record")
    ev = _events(sec)
    if not any(isinstance(e, Mapping) and e.get("kind") == "scls_core_store" for e in ev):
        problems.append("no scls_core_store record (the B6 store choice)")
    if inp.core_file_in_place:
        problems.append("the temporary core file has no cleanup record (still in place)")
    if problems:
        return "not_met", "; ".join(problems)
    discard = [i for i, e in enumerate(ev) if isinstance(e, Mapping) and e.get("kind") == "scls_cleanup"
               and e.get("step") == "discard-core"]
    return "met", ("C11, three models with weights and AUC logs, D2 scores, the store choice; the core file is not in "
                   "place" + (f" (moved by discard-core, phase1 event {discard[-1]})" if discard else ""))


def _item13(inp: ExitInputs) -> Tuple[str, str]:
    ch = inp.chain
    if ch.get("verification") is None or ch.get("refusals") or ch.get("changed"):
        probs = list(ch.get("refusals") or []) + list(ch.get("changed") or [])
        return "not_met", "; ".join(probs[:3]) or "no verification record of stage all"
    rec = _verification(inp)
    p1 = _map(_map(rec, "parts"), "p1")
    if _map(p1, "assembly").get("ok") is not True:
        return "not_met", "the assembly check of the final verification did not pass"
    # caches accepted as stale with a logged reason: the R1 caches of part p1 and the learning records of part
    # learning (DEC11 decision 6: met, but listed)
    stale = sorted(_map(p1, "stale")) + sorted(_map(_map(_map(rec, "parts"), "learning"), "stale"))
    return "met", (f"final verification at phase1 event {ch['verification']} complete and unchanged; assembly passed; "
                   + (f"{len(stale)} cache(s) accepted as stale with a logged reason: {_names(stale)}" if stale
                      else "no stale cache"))


def _item14(inp: ExitInputs) -> Tuple[str, str]:
    ch = inp.chain
    ri, vi = ch.get("read_only"), ch.get("verification")
    if ri is None or vi is None or ri < vi:
        return "not_met", "no read_only record after the final verification"
    writable = list(ch.get("writable") or []) + [f"{n} has a write bit" for n in inp.sealed_writable]
    if writable:
        return "not_met", "; ".join(writable[:3])
    return "met", f"read_only record at phase1 event {ri}; every sealed file and folder without a write bit"


def _same_version(pin: str, wanted: str, got: str) -> bool:
    return got == wanted


def _pins_match(pins: Mapping[str, object], software: Mapping[str, str], matches) -> bool:
    """A pins block of a run environment ({"ok", "pins", "installed"} of xrun.check_pins) against the pins of rule
    section 15: checked, the same pins, and for every pin exactly one installed distribution whose version matches
    the pin."""
    if pins.get("ok") is not True or not isinstance(pins.get("pins"), Mapping) or dict(pins["pins"]) != software:
        return False
    inst = _map(pins, "installed")
    for pin, wanted in software.items():
        found = inst.get(pin)
        if not isinstance(found, Mapping) or len(found) != 1:
            return False
        got = next(iter(found.values()))
        if not isinstance(got, str) or not matches(pin, wanted, got):
            return False
    return True


def _item15(inp: ExitInputs) -> Tuple[str, str]:
    """Every environment the phase1 records carry (design EXIT-3 item 15): pins equal to rule_v3.SOFTWARE (each
    installed version through the driver's xrun._version_matches), the macOS build of section 8.9 and the seeds of
    this run (the constants of rule section 15). Installed versions other than this run's that still match the pins
    are counted in the evidence only."""
    software = dict(inp.software)
    if not software:
        return "not_met", "no software pins (rule section 15) to compare with"
    matches = inp.version_matches if inp.version_matches is not None else _same_version
    want = inp.expected_env
    seeds = want.get("seeds") if isinstance(want, Mapping) else None

    def env_ok(env: Mapping[str, object]) -> bool:
        return (_pins_match(_map(env, "pins"), software, matches) and _map(env, "macos").get("matches_s8_9") is True
                and isinstance(seeds, Mapping) and bool(seeds) and env.get("seeds") == seeds)

    if not env_ok(want):
        return "not_met", "the environment of this run does not match the pins, the macOS build and the seeds"
    recs = environment_records(inp.section)
    if not recs:
        return "not_met", "no record carries the run environment"
    bad = [where for where, env in recs if not env_ok(env)]
    if bad:
        return "not_met", f"{len(bad)} of {len(recs)} records with another environment (first: {bad[0]})"
    mine = _map(_map(want, "pins"), "installed")
    other = sum(1 for _where, env in recs if _map(_map(env, "pins"), "installed") != mine)
    text = f"{len(recs)} records with the pins of rule section 15, the seeds and the macOS build of section 8.9"
    return "met", text + (f"; {other} with installed versions other than this run's, within the pins" if other else "")


def _item16(inp: ExitInputs) -> Tuple[str, str]:
    vals = free_readings(inp.section)
    pauses = sum(1 for e in _events(inp.section) if isinstance(e, Mapping) and e.get("kind") == "disk_pause")
    if not vals:
        return "not_met", "no disk reading in the phase1 section"
    low = min(vals)
    text = f"{len(vals)} disk readings, minimum {low / GiB:.3f} GiB; {pauses} disk pause(s)"
    return ("met", text) if low >= inp.floor_bytes else ("not_met", text + f" (below {inp.floor_bytes / GiB:.0f} GiB)")


def _item17(inp: ExitInputs) -> Tuple[str, str, Optional[str]]:
    pub = inp.public_g0x
    problems = []
    if _map(pub, "labels"):
        problems.append("the public G0-X log holds a labels record")
    if _map(pub, "scenes"):
        problems.append("the public G0-X log holds a scene record")
    return _confirmable(17, inp, problems, "the public G0-X log holds item 9 hashes at most")


def _item18(inp: ExitInputs) -> Tuple[str, str]:
    req = set(inp.required_files)
    missing = [n for n in S1_TESTS if not any(p and f in req and name.split(".")[-1].startswith(f"test_s1_{n}_")
                                              for f, name, p in inp.testcases)]
    if missing:
        return "not_met", f"no passing test_s1_<n>_* in a required file of the gate report for n in {missing}"
    return "met", "a passing test_s1_<n>_* test in the gate report for each of " + ", ".join(map(str, S1_TESTS))


def _item19(inp: ExitInputs) -> Tuple[str, str]:
    rd = _map(inp.section, "remove_d")
    if not rd:
        return "pending", "before the removal of D (no remove_d record)"
    er = _map(rd, "exit_report")
    ok = isinstance(rd.get("approved_utc"), str) and isinstance(er.get("utc"), str) and rd["approved_utc"] >= er["utc"]
    return ("met", f"approved at {rd.get('approved_utc')}, after the exit report of {er.get('utc')}") if ok else \
        ("not_met", "the remove_d record names no approval after its exit report")


def _item20(inp: ExitInputs) -> Tuple[str, str, Optional[str]]:
    rd = _map(inp.section, "remove_d")
    if not rd:
        return "pending", "before the removal of D (no remove_d record)", inp.confirmations.get(20)
    problems = []
    n = len(inp.d)
    if rd.get("n_moved") != n or len(rd.get("moves") or []) != n:
        problems.append(f"the remove_d record does not list {n} moves")
    if inp.d_folders_present:
        problems.append(f"{len(inp.d_folders_present)} D folder(s) still under the data root (first: "
                        f"{inp.d_folders_present[0]})")
    if inp.free_bytes is None or inp.free_bytes < inp.phase_two_free_bytes:
        got = "unknown" if inp.free_bytes is None else f"{inp.free_bytes / GiB:.3f} GiB"
        problems.append(f"free disk {got}, below {inp.phase_two_free_bytes / GiB:.0f} GiB")
    if inp.phase_two_problems is None:
        problems.append("the phase-2 start check was not run")
    elif inp.phase_two_problems:
        problems.append("the phase-2 start check refuses: " + "; ".join(inp.phase_two_problems[:3]))
    conf = inp.confirmations.get(20)
    if conf is not None and isinstance(rd.get("utc"), str) and conf < rd["utc"]:
        problems.append(f"the confirmation ({conf}) is earlier than the removal ({rd['utc']})")
    free = "unknown" if inp.free_bytes is None else f"{inp.free_bytes / GiB:.3f} GiB"
    return _confirmable(20, inp, problems, f"{n} D folders moved and gone; {free} free; the phase-2 start check passes")


def _item21(inp: ExitInputs) -> Tuple[str, str, Optional[str]]:
    if not _map(inp.section, "remove_d"):
        return "pending", "before the removal of D (no remove_d record)", inp.confirmations.get(21)
    files = _map(inp.public_g0x, "files")
    problems = [f"no passing item 9 record of {k}" for k in ("label/public", "shoreline/public")
                if not _item9_passed(files, k)]
    return _confirmable(21, inp, problems, "item 9 passed for the public label file and shoreline archive")


_RULES = {1: _item1, 2: _item2, 3: _item3, 4: _item4, 5: _item5, 6: _item6, 7: _item7, 8: _item8, 9: _item9,
          10: _item10, 11: _item11, 12: _item12, 13: _item13, 14: _item14, 15: _item15, 16: _item16, 17: _item17,
          18: _item18, 19: _item19, 20: _item20, 21: _item21}


def evaluate(inputs: ExitInputs) -> List[ItemResult]:
    """The 21 items of the checklist, in order. A confirmable item is met only with its machine part and a
    confirmation; items 19 to 21 are pending until the remove_d record exists."""
    if not isinstance(inputs, ExitInputs):
        raise TypeError("evaluate takes ExitInputs")
    out = []
    for n, title in CHECKLIST:
        got = _RULES[n](inputs)
        status, evidence = got[0], got[1]
        conf = got[2] if len(got) > 2 else None
        out.append(ItemResult(n, title, status, evidence, conf))
    return out


def counts(results: Sequence[ItemResult]) -> Dict[str, int]:
    return {s: sum(1 for r in results if r.status == s) for s in STATUSES}


def render(results: Sequence[ItemResult], header: Mapping[str, object]) -> str:
    """The report text: ASCII Markdown, one line per header field, then one line per item (no path, no link)."""
    lines = ["# Phase-1 exit checklist (plan section 7)", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    c = counts(results)
    lines += ["", f"met {c['met']}, not met {c['not_met']}, needs confirmation {c['needs_confirmation']}, pending "
                  f"{c['pending']}", "", "| item | status | evidence |", "|---|---|---|"]
    for r in results:
        ev = r.evidence.replace("|", "/") + (f" (confirmed {r.confirmed_utc})" if r.confirmed_utc and
                                              "confirmed" not in r.evidence else "")
        lines.append(f"| {r.item}. {r.title} | {r.status} | {ev} |")
    text = "\n".join(lines) + "\n"
    if not text.isascii():
        text = text.encode("ascii", "replace").decode("ascii")
    return text


__all__ = ["AFTER_REMOVAL", "CHECKLIST", "CONFIRMABLE", "ExitInputs", "ItemResult", "REMOVE_D_ITEMS", "S1_TESTS",
           "STATUSES", "TITLES", "chain_indices", "counts", "deviations_entries", "environment_records", "evaluate",
           "free_readings", "parse_utc", "r3_entry", "render", "utc_now"]
