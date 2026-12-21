"""Data root, freeze gate and data-blindness rail of the xView3 code (rule version 4.0).

ANALYSIS_RULE_v4.md section 15, test (19): "during the test run, every xView3 script's data root
defaults to a temporary non-existent folder, and the loader refuses the real xView3 data root and
the folder that holds the author's download lists before touching them (outside the tests, access
to them goes through the freeze gate of the Integrity item below ...)". DEVIATIONS.md entries 11 and 13: no
code may read any xView3 raster or label until tests (1) to (21) all pass in a JUnit report newer
than every source file (the entry 2 mechanism); G0-X item 9 (hashing the label files and shoreline
archives) may run before then. Section 15 Integrity of version 4.0: every xView3 script refuses to
run unless ``ANALYSIS_RULE_v4.sha256`` verifies; ``ANALYSIS_RULE_v3.sha256`` is not edited and keeps
verifying (``verify_freeze`` checks both).

This module is the single place that names the real data root and the author's list folder. Every
function that opens a path under a data root (``LOADERS``) takes a keyword-only ``gate`` without a
default and calls ``gate.check(path)`` before any file-system call. ``Gate.check`` is string-only
(``os.path.normpath(os.path.abspath(...))``): it never touches the file system, so a refused path
is never opened, listed or stat'ed. Gates are made only by ``synthetic_gate`` (test data under a
root that neither is, nor lies under, nor contains the real folders) and ``open_gate`` (real data:
refused whenever ``PYTEST_CURRENT_TEST`` is set; requires the version 4.0 hashes, with the version
3.0 record still verifying, and, to read rasters, labels or contours, a complete passing JUnit report
newer than every source file, at the standard path <project>/logs/x_synthetic_tests.xml only:
``open_gate`` refuses any report that does not resolve there, author decision Q4 of 8 Dec 2026, while
``junit_status`` can check a report at any path). "Complete" (``junit_status``): a passing testcase marked
``@pytest.mark.s15(n)`` for every section 15 test n = 1..21 in each file of ``S15_TEST_FILES[n]``, for
test (21) a passing testcase named ``test_s15_21_<letter>_...`` for every case letter a to j
(``S15_SUBCASES``), a testcase for every test function of the source scan, and a collection record
(tests/_gateplugin.py) with nothing deselected.

``DEFAULT_DATA_ROOT`` is read at call time by ``data_root(None)``; ``tests/conftest.py`` replaces it
with a non-existent temporary folder for every test. ``REAL_DATA_ROOT`` and ``REAL_LISTS_DIR`` are
never replaced, so the refusals hold whatever a test does to the default.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import rule_v4

PROJECT: Path = Path(__file__).resolve().parents[2]
REAL_DATA_ROOT: Path = PROJECT / "data" / "xview3"  # never monkeypatched
REAL_LISTS_DIR: Path = Path.home() / "Downloads" / "xview3_lists"  # never monkeypatched
DEFAULT_DATA_ROOT: Path = REAL_DATA_ROOT  # tests/conftest.py replaces it for every test (test 19)
JUNIT_REPORT_PARTS: Tuple[str, str] = ("logs", "x_synthetic_tests.xml")  # the gate report under the project root
JUNIT_REPORT: Path = PROJECT.joinpath(*JUNIT_REPORT_PARTS)

# Section 15 test -> project-relative test files that hold it (xview3_dev/INTERFACES.md section 10.2).
# junit_status needs a passing testcase marked @pytest.mark.s15(n) in every file listed for n. Tests (5)
# to (8) are required in both forms: the version 2.0 test and its version 3.0 analog (tests (12) to (14)).
# Test (21) (ANALYSIS_RULE_v4.md section 15, [A3]) lives in its own file, cases (a) to (j) below.
S15_TEST_FILES: Mapping[int, Tuple[str, ...]] = MappingProxyType({
    1: ("tests/test_calibrate.py",),
    2: ("tests/test_calibrate.py",),
    3: ("tests/test_cfar.py",),
    4: ("tests/test_evaluate.py",),
    5: ("tests/test_cfar.py", "tests/test_xcfar.py"),
    6: ("tests/test_calibrate.py", "tests/test_xcfar.py"),
    7: ("tests/test_seamask.py", "tests/test_xmask.py"),
    8: ("tests/test_screens_pipeline.py", "tests/test_xview3.py"),
    9: ("tests/test_geotiff.py",),
    10: ("tests/test_x_tooling.py",),
    11: ("tests/test_x_tooling.py",),
    12: ("tests/test_xcfar.py",),
    13: ("tests/test_xview3.py",),
    14: ("tests/test_xmask.py",),
    15: ("tests/test_geo.py",),
    16: ("tests/test_xdetect.py",),
    17: ("tests/test_xlabels.py",),
    18: ("tests/test_xcalibrate.py",),
    19: ("tests/test_xroot.py",),
    20: ("tests/test_xcalibrate.py", "tests/test_xstats.py"),
    21: ("tests/test_xmask_v4.py",),
})
# Section 15 test -> case letters that each need a passing testcase marked s15(n) whose test function is
# named test_s15_<n>_<letter>_... in a file of S15_TEST_FILES[n] (one passing case cannot stand for all).
S15_SUBCASES: Mapping[int, Tuple[str, ...]] = MappingProxyType(
    {n: tuple(v) for n, v in rule_v4.SECTION15_SUBCASES.items()})
# Test files of the phase-1 driver (code round R1 of xview3_dev/PHASE1_PLAN.md, section 3 P1-03): the run
# helpers (sarscreen.xrun) and the frozen cache list (scripts/x_cachelist.py), and the pure phase-1 helpers
# (sarscreen.xphase1), and the driver scripts/x_phase1.py on synthetic scenes; code round R2a (P1-04) adds the
# learning infrastructure (sarscreen.xnet), the detector crop store (scripts/x_crops.py) and the detector
# driver (scripts/x_detector.py); code round R2b (P1-05) adds the S-CLS part of sarscreen.xnet
# (tests/test_xnet_scls.py), the S-CLS driver scripts/x_scls.py (tests/test_x_scls_script.py) and the
# verifier of the S-CLS caches (tests/test_x_scls_verify.py); code round R3 adds the exit tools of the driver
# and the driver side of S1 (13) (tests/test_x_phase1_exit.py). Required files like the others, so the gate
# needs them to pass. Sorted.
PHASE1_TEST_FILES: Tuple[str, ...] = ("tests/test_x_crops_script.py", "tests/test_x_detector_script.py",
                                      "tests/test_x_phase1_exit.py", "tests/test_x_phase1_script.py",
                                      "tests/test_x_scls_script.py",
                                      "tests/test_x_scls_verify.py", "tests/test_xnet.py", "tests/test_xnet_scls.py",
                                      "tests/test_xphase1.py", "tests/test_xrun.py")
# Test files of phase 2 (xview3_dev/PHASE2_PLAN.md, section 3 P2-04). Code round R4a: the T seal re-hash
# (scripts/x_tcachelist.py), the labels and shoreline binding, the item 10 record and the log lock of
# scripts/x_g0x.py, and the phase-2 run helpers (sarscreen.xp2run). Code round R4b: the T driver
# (scripts/x_phase2.py), the s0.3 guard (sarscreen.xguard), the producer of the T caches (sarscreen.xp2cache)
# and the pure phase-2 helpers (sarscreen.xphase2). Code round R5 (P2-06): the learned scores and detector passes
# (sarscreen.xp2infer) and the driver steps that run them (tests/test_x_phase2_infer.py). Code round R6a (P2-08): the T
# label store (sarscreen.xp2labels, scripts/x_tlabels.py), the calibration runner (sarscreen.xp2calib,
# scripts/x_calib.py) and the decision functions (sarscreen.xgates). Code round R6b (P2-09): the rows of Table I and the
# confirmatory family (sarscreen.xp2table, scripts/x_table1.py). Code round R7 (P2-10): the timing (sarscreen.xtiming,
# sarscreen.xsession, scripts/x_timing.py). Code round R8a (P2-12): the secondary and exploratory analyses
# (sarscreen.xp2secondary, scripts/x_secondary.py). Code round R8b (P2-12): the report, the final checks and the DEC26
# commands (sarscreen.xp2report, scripts/x_report.py, scripts/x_tcheck.py, the rehearsal). Sorted.
PHASE2_TEST_FILES: Tuple[str, ...] = ("tests/test_phase2_rehearsal.py",
                                      "tests/test_x_calib_script.py", "tests/test_x_g0x_binding.py",
                                      "tests/test_x_phase2_infer.py", "tests/test_x_phase2_script.py",
                                      "tests/test_x_report_script.py", "tests/test_x_secondary_script.py",
                                      "tests/test_x_table1_script.py", "tests/test_x_tcachelist.py",
                                      "tests/test_x_tcheck_script.py",
                                      "tests/test_x_timing_script.py", "tests/test_x_tlabels_script.py",
                                      "tests/test_xgates.py", "tests/test_xguard.py", "tests/test_xp2cache.py",
                                      "tests/test_xp2calib.py", "tests/test_xp2infer.py", "tests/test_xp2labels.py",
                                      "tests/test_xp2report.py",
                                      "tests/test_xp2run.py", "tests/test_xp2secondary.py",
                                      "tests/test_xp2table.py", "tests/test_xphase2.py",
                                      "tests/test_xsession.py", "tests/test_xtiming.py")
# Required files of the gate report: every file of S15_TEST_FILES, the constants check, the G0-X items
# (INTERFACES section 10.2 names both as required files), the phase-1 and the phase-2 test files. Deleting
# one closes the gate. The default of ``required`` of junit_status is bound to this tuple when the module is
# imported (open_gate uses that default), so every list joins the union here, above junit_status, and a
# monkeypatched REQUIRED_TEST_FILES does not reach it.
REQUIRED_TEST_FILES: Tuple[str, ...] = tuple(sorted(
    {f for files in S15_TEST_FILES.values() for f in files}
    | {"tests/test_rule_v3.py", "tests/test_rule_v4.py", "tests/test_xg0x.py"}
    | set(PHASE1_TEST_FILES) | set(PHASE2_TEST_FILES)))
# Dotted names of every function that opens a path under a data root (test 19 inspects them).
LOADERS: Tuple[str, ...] = (
    "sarscreen.xview3.locate_scene",
    "sarscreen.xview3.read_headers",
    "sarscreen.xview3.decode_scene",
    "sarscreen.xview3.load_bathymetry",
    "sarscreen.xview3.owi_value_counts",
    "sarscreen.xview3.read_contour_file",
    "sarscreen.xview3.read_contour_from_archive",
    "sarscreen.xview3.read_contours_from_archive",
    "sarscreen.xview3.read_contour_members",
    "sarscreen.xlabels.read_label_file",
    "sarscreen.xg0x.item9_file_hash",
    "sarscreen.xg0x.append_scene_result",
)
# Dotted names of the functions with a gate parameter that open no path under a data root themselves: they only
# hand the gate on to LOADERS and to the script readers (code round R4b). Test 19 (b) checks their gate like that
# of LOADERS; test 19 (c) has nothing to call here.
GATE_CALLERS: Tuple[str, ...] = (
    "sarscreen.xguard.guard_facts",
    "sarscreen.xguard.guard_problems",
    "sarscreen.xguard.open_outcome_gate",
    "sarscreen.xguard.current_token",
    "sarscreen.xp2cache.pass_t_compute",
    "sarscreen.xtiming.make_pipelines",  # R7: hands its gate to xview3.decode_scene and load_bathymetry
)
PURPOSES = ("read", "hash")  # "read": rasters, labels, contours; "hash": G0-X item 9 byte hashing only
PYTEST_ENV = "PYTEST_CURRENT_TEST"
SOURCE_DIRS = ("src/sarscreen", "scripts", "tests")  # the report must be newer than every *.py here
# Records that tests/_gateplugin.py writes into the JUnit report (junit_status requires them):
S15_PROPERTY = "s15"  # testcase property, one per number of @pytest.mark.s15(n, ...)
COLLECTED_PROPERTY = "gate_collected"  # testsuite property: items collected before any deselection
DESELECTED_PROPERTY = "gate_deselected"  # testsuite property: items removed by -k, -m, --deselect, --lf
# pytest's default collection rules (pytest.ini overrides none of them; tests/test_xroot.py checks the
# source scan below against the real collection of the running session).
TEST_FILE_GLOBS = ("test_*.py", "*_test.py")
TEST_FUNCTION_PREFIX = "test"
TEST_CLASS_PREFIX = "Test"

_HASH_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(\S.*)$")  # the line form of scripts/x_draw.py
_FROZEN_AT_RE = re.compile(r"^#\s*frozen_at_utc:\s*(\S+)")


class DataAccessRefused(PermissionError):
    """The rail refused a path or a gate. Raised before any file-system call on the refused path."""


# ------------------------------------------------------------------ string-only path tests


def _norm(path) -> str:
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return os.path.normpath(os.path.abspath(p))


def is_under(path, root) -> bool:
    """True iff ``path`` equals ``root`` or lies below it, compared as normalised absolute strings
    (os.path.normpath(os.path.abspath(...))); never touches the file system."""
    a, r = _norm(path), _norm(root)
    if r == os.sep:
        return True
    return a == r or a.startswith(r + os.sep)


def _forms(path) -> Tuple[str, ...]:
    """The path as given and with '~' expanded (both string operations)."""
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return (p, os.path.expanduser(p)) if p.startswith("~") else (p,)


def _touches(path, root) -> bool:
    """Case-insensitive is_under (the macOS default volume is case-insensitive), on every form of the path."""
    r = _norm(root).casefold()
    for p in _forms(path):
        a = _norm(p).casefold()
        if r == os.sep or a == r or a.startswith(r + os.sep):
            return True
    return False


def _real_folders() -> Tuple[Tuple[str, Path], ...]:
    return (("the real xView3 data root", REAL_DATA_ROOT), ("the author's download-list folder", REAL_LISTS_DIR))


def refuse_real(path, what: str = "path") -> Path:
    """Raise DataAccessRefused if ``path`` lies under the real data root or the list folder (string-only).
    For writers and readers outside the data root (caches) that need no gate."""
    for name, folder in _real_folders():
        if _touches(path, folder):
            raise DataAccessRefused(f"{what} lies under {name}; refused before any file-system call")
    return Path(os.fspath(path))


def data_root(arg=None) -> Path:
    """``arg`` as a Path, or DEFAULT_DATA_ROOT read at call time (never captured at import)."""
    return Path(os.fspath(arg)) if arg is not None else Path(DEFAULT_DATA_ROOT)


# ------------------------------------------------------------------ gates


class _Token:
    """Module-private proof that a Gate came from synthetic_gate or open_gate, bound to its fields
    (so dataclasses.replace cannot move a gate to another root or turn a synthetic gate real)."""

    __slots__ = ("root", "real", "purpose")

    def __init__(self, root: str, real: bool, purpose: str) -> None:
        self.root, self.real, self.purpose = root, real, purpose


@dataclass(frozen=True)
class Gate:
    """Admission to one tree of files (test 19). Never construct directly: use synthetic_gate or open_gate."""

    root: Path  # the only tree this gate admits
    real: bool  # True only from open_gate
    purpose: str  # "read" (parse rasters, labels, contours) or "hash" (G0-X 9 byte hashing)
    record: Mapping[str, object]  # what was verified: hash-file SHA-256, JUnit path, mtime, counts
    _key: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        k = self._key
        if (type(k) is not _Token or k.root != _norm(self.root) or k.real is not self.real
                or k.purpose != self.purpose):
            raise DataAccessRefused("a Gate comes only from xroot.synthetic_gate or xroot.open_gate")

    def check(self, path, *, purpose: str = "read") -> Path:
        """Return Path(path) or raise DataAccessRefused, before any file-system call.

        Refuses: an unknown purpose; a "hash" gate used for "read"; any path under REAL_LISTS_DIR;
        for a synthetic gate any path under REAL_DATA_ROOT; any path outside self.root; for a real
        gate any call while PYTEST_CURRENT_TEST is set (re-checked at every call)."""
        if purpose not in PURPOSES:
            raise DataAccessRefused(f"unknown gate purpose {purpose!r}")
        if self.purpose == "hash" and purpose == "read":
            raise DataAccessRefused("a hash gate (G0-X item 9) does not admit reading rasters, labels or contours")
        if _touches(path, REAL_LISTS_DIR):
            raise DataAccessRefused("the author's download-list folder is never read by the xView3 loaders")
        if self.real:
            if PYTEST_ENV in os.environ:
                raise DataAccessRefused("real data gate used during a pytest run (test 19)")
        elif _touches(path, REAL_DATA_ROOT):
            raise DataAccessRefused("a synthetic gate refuses the real xView3 data root (test 19)")
        if not all(is_under(p, self.root) for p in _forms(path)):
            raise DataAccessRefused("path outside the gate's root")
        return Path(os.fspath(path))


def _make_gate(root, real: bool, purpose: str, record: Mapping[str, object]) -> Gate:
    if purpose not in PURPOSES:
        raise DataAccessRefused(f"unknown gate purpose {purpose!r}")
    r = _norm(root)
    return Gate(root=Path(r), real=real, purpose=purpose, record=MappingProxyType(dict(record)),
                _key=_Token(r, real, purpose))


def synthetic_gate(root, *, purpose: str = "read") -> Gate:
    """Gate for synthetic data under ``root``. Refuses a root that equals, lies under or contains
    REAL_DATA_ROOT or REAL_LISTS_DIR (string-only)."""
    for name, folder in _real_folders():
        if _touches(root, folder) or _touches(folder, root):
            raise DataAccessRefused(f"a synthetic gate root may not equal, lie under or contain {name}")
    return _make_gate(root, False, purpose, {"kind": "synthetic"})


# ------------------------------------------------------------------ freeze checks


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_rule_hashes(project: Path = PROJECT, hash_file: str = rule_v4.RULE_HASH_FILE,
                       required: Sequence[str] = rule_v4.RULE_HASHED_FILES) -> dict:
    """Recompute every SHA-256 of one frozen hash file (s15 Integrity; default the current freeze,
    rule_v4.RULE_HASH_FILE with rule_v4.RULE_HASHED_FILES); raise DataAccessRefused on any problem.
    The checks of scripts/x_draw.py: '<sha256>  <file>' lines (comments and blank lines ignored),
    relative names without '..', no name twice, every listed file present with its hash, at least one
    file, and every file of ``required`` listed. A listed name under the real data root or list folder
    is refused before it is read. Returns {"hash_file", "hash_file_sha256", "files", "ok",
    "frozen_at_utc", "checked_at_utc"}."""
    project = Path(project)
    name_hf = str(hash_file)
    hf = project / name_hf
    if not hf.is_file():
        raise DataAccessRefused(f"{name_hf} not found in the project folder: no xView3 run before the freeze")
    files: Dict[str, dict] = {}
    problems: List[str] = []
    frozen_at = None
    for n, line in enumerate(hf.read_text(encoding="utf-8").splitlines(), 1):
        m_at = _FROZEN_AT_RE.match(line.strip())
        if m_at and frozen_at is None:
            frozen_at = m_at.group(1)
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _HASH_LINE_RE.match(line.strip())
        if not m:
            problems.append(f"line {n} is not '<sha256>  <file>'")
            continue
        digest, name = m.group(1).lower(), m.group(2).strip()
        if Path(name).is_absolute() or ".." in Path(name).parts:
            problems.append(f"line {n}: file name must be relative to the project folder")
            continue
        if name in files:
            problems.append(f"{name} listed twice")
            continue
        f = project / name
        refuse_real(f, f"{name_hf} entry")
        actual = _sha256(f) if f.is_file() else None
        ok = actual == digest
        files[name] = {"sha256": digest, "ok": ok}
        if not ok:
            problems.append(f"{name}: {'missing' if actual is None else 'hash differs'}")
    if not files and not problems:
        problems.append("no file listed")
    missing = [r for r in required if r not in files]
    if missing:
        problems.append(f"{name_hf} does not list {', '.join(missing)}")
    if problems:
        raise DataAccessRefused(f"frozen rule check failed ({name_hf}): {'; '.join(problems)}")
    return {"hash_file": name_hf, "hash_file_sha256": _sha256(hf), "files": files, "ok": True,
            "frozen_at_utc": frozen_at,
            "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def verify_freeze(project: Path = PROJECT) -> dict:
    """The freeze check of the gate (ANALYSIS_RULE_v4.md section 15 Integrity): ``ANALYSIS_RULE_v4.sha256``
    verifies with every file of rule_v4.RULE_HASHED_FILES, and ``ANALYSIS_RULE_v3.sha256`` (not edited,
    "keeps verifying") verifies with every file of rule_v4.V3_RULE_HASHED_FILES, and the scene manifest
    has the same line in both. Returns the result of the version 4.0 file (``verify_rule_hashes``) with
    the version 3.0 result under "v3_record"; raises DataAccessRefused if either check fails. The v4 file
    is checked first, so a project without it is refused with "ANALYSIS_RULE_v4.sha256 not found"."""
    v4 = verify_rule_hashes(project, rule_v4.RULE_HASH_FILE, rule_v4.RULE_HASHED_FILES)
    v3 = verify_rule_hashes(project, rule_v4.V3_RULE_HASH_FILE, rule_v4.V3_RULE_HASHED_FILES)
    m = rule_v4.SCENE_MANIFEST
    if v4["files"][m]["sha256"] != v3["files"][m]["sha256"]:
        raise DataAccessRefused(f"the line of {m} differs between {rule_v4.RULE_HASH_FILE} and "
                                f"{rule_v4.V3_RULE_HASH_FILE}")
    out = dict(v4)
    out["v3_record"] = v3
    return out


def scan_test_functions(project: Path = PROJECT) -> Dict[str, Tuple[str, ...]]:
    """{project-relative test file: sorted qualified names of its test functions} by a source scan (ast;
    nothing is imported or run). Files: tests/**/test_*.py and tests/**/*_test.py. Names, as pytest's
    default rules collect them: module-level functions named test* ("test_x"), and methods named test*
    of classes named Test* without __init__, nested classes included ("TestK.test_x"); definitions
    inside if / try / with blocks at those levels count too. Parametrised functions appear once."""
    project = Path(project)
    base = project / "tests"
    out: Dict[str, Tuple[str, ...]] = {}
    if not base.is_dir():
        return out
    paths: Set[Path] = set()
    for pattern in TEST_FILE_GLOBS:
        paths.update(p for p in base.rglob(pattern) if "__pycache__" not in p.parts and p.is_file())
    for path in sorted(paths):
        names: Set[str] = set()

        def visit(body, prefix: str) -> None:
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name.startswith(TEST_FUNCTION_PREFIX):
                        names.add(prefix + node.name)
                elif isinstance(node, ast.ClassDef):
                    has_init = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"
                                   for n in node.body)
                    if node.name.startswith(TEST_CLASS_PREFIX) and not has_init:
                        visit(node.body, prefix + node.name + ".")
                elif isinstance(node, ast.If):
                    visit(node.body, prefix)
                    visit(node.orelse, prefix)
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    visit(node.body, prefix)
                elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
                    visit(node.body, prefix)
                    for h in node.handlers:
                        visit(h.body, prefix)
                    visit(node.orelse, prefix)
                    visit(node.finalbody, prefix)

        visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body, "")
        out[path.relative_to(project).as_posix()] = tuple(sorted(names))
    return out


def _testcase_key(case: ET.Element, known: Set[str]) -> Tuple[Optional[str], str]:
    """(project-relative file, qualified test name) of a JUnit testcase.

    pytest writes classname 'tests.test_x' or 'tests.test_x.TestK' (module path, then classes) and
    name 'test_y' or 'test_y[param]'; the file is the longest module path that names a known test file
    (otherwise 'tests/<second part>.py'); the qualified name is 'test_y' or 'TestK.test_y'."""
    parts = [s for s in (case.get("classname") or "").split(".") if s]
    base = (case.get("name") or "").split("[", 1)[0]
    f = case.get("file")
    if f:  # xunit1 reports carry the file
        f = Path(f).as_posix()
        mod = f[:-3].split("/") if f.endswith(".py") else []
        classes = parts[len(mod):] if mod and parts[:len(mod)] == mod else []
        return f, ".".join(classes + [base])
    for i in range(len(parts), 0, -1):
        cand = "/".join(parts[:i]) + ".py"
        if cand in known:
            return cand, ".".join(parts[i:] + [base])
    if len(parts) >= 2 and parts[0] == "tests" and parts[1]:
        return f"tests/{parts[1]}.py", ".".join(parts[2:] + [base])
    return None, base


def _passed(case: ET.Element) -> bool:
    return all(case.find(k) is None for k in ("failure", "error", "skipped"))


def junit_status(report: Path = JUNIT_REPORT, project: Path = PROJECT,
                 required: Sequence[str] = REQUIRED_TEST_FILES,
                 s15_files: Mapping[int, Sequence[str]] = S15_TEST_FILES,
                 s15_subcases: Mapping[int, Sequence[str]] = S15_SUBCASES) -> dict:
    """State of a pytest JUnit report as the gate needs it (DEVIATIONS.md entries 11 and 13: tests (1) to
    (21) all pass in a report newer than every source file).

    Returns {"ok", "problems", "tests", "failures", "errors", "skipped", "files", "mtime"} plus "report",
    "report_sha256", "newest_source", "s15" ({n: passing testcases marked s15(n)}), "collected",
    "deselected" and "missing_tests". ok iff all of these hold:

    - the report exists, is valid XML and is newer than every *.py in src/sarscreen, scripts and tests;
    - tests > 0 and failures = errors = skipped = 0 (each the larger of the suite attributes and the
      testcase children, so a report edited in one place cannot hide a failure);
    - every required file and every test file present holds at least one testcase, and no testcase
      belongs to a test file that is not present;
    - section 15: for every number n of ``s15_files`` some passing testcase carries the property
      s15 = n (written by tests/_gateplugin.py for ``@pytest.mark.s15(n)``), in each file that
      ``s15_files[n]`` names;
    - section 15 cases: for every number n of ``s15_subcases`` that ``s15_files`` holds and every letter
      x of ``s15_subcases[n]``, some passing testcase marked s15(n) in a file of ``s15_files[n]`` whose
      test function is named ``test_s15_<n>_<x>_...`` (test (21), cases (a) to (j));
    - completeness: every test function found by ``scan_test_functions`` has a testcase (a run with
      -k, --deselect or a list of node IDs fails), and the report's collection record says that no
      item was deselected and that the number of testcases equals the number of collected items (one
      parametrisation left out fails)."""
    report, project = Path(report), Path(project)
    out = {"ok": False, "problems": [], "tests": 0, "failures": 0, "errors": 0, "skipped": 0, "files": {},
           "mtime": None, "report": str(report), "report_sha256": None, "newest_source": None,
           "s15": {}, "collected": None, "deselected": None, "missing_tests": []}
    problems: List[str] = out["problems"]
    if not report.is_file():
        problems.append("JUnit report missing")
        return out
    st = report.stat()
    out["mtime"] = st.st_mtime
    newest_ns, newest = -1, None
    for d in SOURCE_DIRS:
        base = project / d
        if not base.is_dir():
            continue
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            t = p.stat().st_mtime_ns
            if t > newest_ns:
                newest_ns, newest = t, p
    if newest is not None:
        out["newest_source"] = newest.relative_to(project).as_posix()
        if newest_ns >= st.st_mtime_ns:
            problems.append(f"JUnit report is not newer than {out['newest_source']}: re-run the tests")
    try:
        root = ET.parse(report).getroot()
    except ET.ParseError as e:
        problems.append(f"JUnit report is not valid XML ({e})")
        return out
    out["report_sha256"] = _sha256(report)
    suites = [root] if root.tag == "testsuite" else [s for s in root.iter("testsuite")]
    attr = {k: sum(int(float(s.get(k, 0) or 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    cases = [c for s in suites for c in s.iter("testcase")]
    counted = {"tests": len(cases),
               "failures": sum(1 for c in cases if c.find("failure") is not None),
               "errors": sum(1 for c in cases if c.find("error") is not None),
               "skipped": sum(1 for c in cases if c.find("skipped") is not None)}
    for k in counted:
        out[k] = max(attr[k], counted[k])
    scan = scan_test_functions(project)
    present = set(scan)
    known = present | set(required) | {f for v in s15_files.values() for f in v}
    files: Dict[str, int] = {}
    seen: Set[Tuple[str, str]] = set()
    s15_where: Dict[int, Set[str]] = {}
    s15_count: Dict[int, int] = {}
    s15_named: Dict[int, Set[Tuple[str, str]]] = {}  # n -> {(file, function name)} of passing s15(n) cases
    for c in cases:
        f, qual = _testcase_key(c, known)
        if f is None:
            continue
        files[f] = files.get(f, 0) + 1
        seen.add((f, qual))
        if not _passed(c):
            continue
        for prop in c.findall("./properties/property"):
            if prop.get("name") != S15_PROPERTY:
                continue
            try:
                n = int(prop.get("value", ""))
            except ValueError:
                problems.append(f"testcase {f}::{qual} has a malformed s15 property {prop.get('value')!r}")
                continue
            s15_where.setdefault(n, set()).add(f)
            s15_count[n] = s15_count.get(n, 0) + 1
            s15_named.setdefault(n, set()).add((f, qual.rsplit(".", 1)[-1]))
    out["files"] = dict(sorted(files.items()))
    out["s15"] = {n: s15_count.get(n, 0) for n in sorted(s15_files)}
    if out["tests"] <= 0:
        problems.append("no test case in the report")
    for k in ("failures", "errors", "skipped"):
        if out[k]:
            problems.append(f"{out[k]} {k}")
    for f in sorted(set(required) | present):
        if not files.get(f):
            problems.append(f"no test case of {f}")
    orphans = sorted(set(files) - present)
    if orphans:
        problems.append(f"test cases of files not present in tests/: {', '.join(orphans)}")
    for n in sorted(s15_files):
        where = s15_where.get(n, set())
        if not where:
            problems.append(f"no passing test case marked s15({n}) (section 15 test ({n}))")
            continue
        for f in s15_files[n]:
            if f not in where:
                problems.append(f"no passing test case of {f} marked s15({n})")
    for n in sorted(s15_subcases):
        if n not in s15_files:
            continue
        allowed = set(s15_files[n])
        for letter in s15_subcases[n]:
            prefix = f"test_s15_{n}_{letter}_"
            if not any(f in allowed and name.startswith(prefix) for f, name in s15_named.get(n, set())):
                problems.append(f"no passing test case named {prefix}... marked s15({n}) in "
                                f"{', '.join(s15_files[n])} (section 15 test ({n}), case ({letter}))")
    missing = [f"{f}::{q}" for f in sorted(scan) for q in scan[f] if (f, q) not in seen]
    out["missing_tests"] = missing
    if missing:
        shown = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        problems.append(f"{len(missing)} test functions in tests/ have no test case in the report "
                        f"(deselected or not run): {shown}")
    record: Dict[str, int] = {}
    malformed = False
    for s in suites:
        for prop in s.findall("./properties/property"):
            name = prop.get("name")
            if name in (COLLECTED_PROPERTY, DESELECTED_PROPERTY):
                try:
                    record[name] = record.get(name, 0) + int(prop.get("value", ""))
                except ValueError:
                    malformed = True
    collected, deselected = record.get(COLLECTED_PROPERTY), record.get(DESELECTED_PROPERTY)
    out["collected"], out["deselected"] = collected, deselected
    if malformed or collected is None or deselected is None or collected < 0:
        problems.append("the report has no valid collection record (gate_collected, gate_deselected; "
                        "written by tests/_gateplugin.py through tests/conftest.py)")
    else:
        if deselected:
            problems.append(f"{deselected} collected tests were deselected")
        if collected != len(cases):
            problems.append(f"the report holds {len(cases)} test cases but {collected} tests were collected")
    out["ok"] = not problems
    return out


def standard_report(project=None) -> Path:
    """The gate report of a project: <project>/logs/x_synthetic_tests.xml (project defaults to PROJECT,
    read at call time). The only report open_gate accepts (author decision Q4 of 8 Dec 2026)."""
    return Path(PROJECT if project is None else project).joinpath(*JUNIT_REPORT_PARTS)


def is_standard_report(report, project=None) -> bool:
    """True iff report resolves (os.path.realpath: symbolic links, '..' and relative spellings followed)
    to <real project root>/logs/x_synthetic_tests.xml. A link at the standard path that points elsewhere,
    or a logs folder that is a link, does not resolve to it. A path under the real data root or the
    list folder is False before any file-system call (string-only, as ``refuse_real``)."""
    if any(_touches(report, folder) for _name, folder in _real_folders()):
        return False
    base = os.path.realpath(os.fspath(PROJECT if project is None else project))
    return os.path.realpath(os.fspath(report)) == os.path.join(base, *JUNIT_REPORT_PARTS)


def open_gate(root=None, *, purpose: str = "read", report: Optional[Path] = None) -> Gate:
    """The only way to a real gate (DEVIATIONS.md entry 11, s15 Integrity).

    Refuses while PYTEST_CURRENT_TEST is set (no override); refuses any report that does not resolve to
    the standard path ``standard_report(PROJECT)`` = <project>/logs/x_synthetic_tests.xml, PROJECT read
    at call time (author decision Q4 of 8 Dec 2026; ``is_standard_report``; checked before any report is
    read, for either purpose; report None means the standard path); requires verify_freeze(PROJECT) (the
    version 4.0 hash file, and the version 3.0 record still verifying); for purpose "read" also
    junit_status(standard_report(PROJECT), PROJECT)["ok"]. junit_status can still check a report at any
    path, but no other path opens the gate. Purpose "hash" (G0-X item 9: SHA-1 and SHA-256 of the label
    files and shoreline archives, allowed before the rail opens) needs the hashes only. root defaults to
    data_root(None); a root that is, lies under or contains the list folder is refused."""
    if PYTEST_ENV in os.environ:
        raise DataAccessRefused("open_gate is refused during a pytest run (test 19)")
    if purpose not in PURPOSES:
        raise DataAccessRefused(f"unknown gate purpose {purpose!r}")
    project = PROJECT
    std = standard_report(project)
    given = std if report is None else report
    if not is_standard_report(given, project):  # also a link at the standard path that points elsewhere
        raise DataAccessRefused(f"open_gate accepts only the standard gate report "
                                f"<project>/{'/'.join(JUNIT_REPORT_PARTS)} (author decision Q4, 8 Dec 2026); the "
                                f"report given ({Path(os.fspath(given)).name}) does not resolve to it")
    r = data_root(root)
    if _touches(r, REAL_LISTS_DIR) or _touches(REAL_LISTS_DIR, r):
        raise DataAccessRefused("a data gate root may not equal, lie under or contain the author's list folder")
    hashes = verify_freeze(project)
    record: Dict[str, object] = {"kind": "real", "hash_file": hashes["hash_file"],
                                 "hash_file_sha256": hashes["hash_file_sha256"],
                                 "frozen_at_utc": hashes.get("frozen_at_utc"), "checked_at_utc": hashes["checked_at_utc"],
                                 "v3_hash_file_sha256": hashes["v3_record"]["hash_file_sha256"],
                                 "rule_version": rule_v4.RULE_VERSION}
    if purpose == "read":
        status = junit_status(std, project)  # the standard path, as accepted above
        if not status["ok"]:
            raise DataAccessRefused("synthetic tests have not all passed in a fresh JUnit report: "
                                    + "; ".join(status["problems"]))
        record.update({"junit_report": status["report"], "junit_sha256": status["report_sha256"],
                       "junit_mtime": status["mtime"], "tests": status["tests"]})
    return _make_gate(r, True, purpose, record)
