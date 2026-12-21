"""Tests of sarscreen.xroot: the data-blindness rail (rule version 4.0, section 15 test (19)).

Rule text: "during the test run, every xView3 script's data root defaults to a temporary
non-existent folder, and the loader refuses the real xView3 data root and the folder that holds the
author's download lists before touching them". Items (a) to (h) follow xview3_dev/INTERFACES.md
section 12, item 5. Nothing here opens, lists or stats the real folders: the refusal tests run
under a spy that raises (without delegating) on any file-system call naming them.

Gate report (INTERFACES section 12, item 7): ``junit_status`` refusals on synthetic reports (s15
markers, source scan, collection record), the ``@pytest.mark.s15`` markers in the project's test
files, the plugin of tests/_gateplugin.py on real pytest runs of a synthetic project, and the
x-modules importing from src in a fresh isolated interpreter with the real ``xtypes`` module.
"""

from __future__ import annotations

import ast
import configparser
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import io
import os
import re
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import _gateplugin as gp
import _xsynth as xs
from sarscreen import rule_v3, rule_v4, xlabels, xroot, xview3

REAL = (xroot.REAL_DATA_ROOT, xroot.REAL_LISTS_DIR)
# Loader modules written by another implementation task: their names are checked once the module
# exists (the gate report requires tests/test_xg0x.py, so the gate stays closed until then). Once
# tests/test_xg0x.py exists, sarscreen.xg0x must exist too.
ABSENT_OK = set() if (xroot.PROJECT / "tests" / "test_xg0x.py").is_file() else {"sarscreen.xg0x"}


_under_real = xs.names_real_folder
_SpyHit = xs.RealFolderTouched


@pytest.fixture
def spy(monkeypatch):
    """Records and refuses (never delegates) every spied call whose path names a real folder."""
    return xs.real_folder_spy(monkeypatch)


# ------------------------------------------------------------------ (a) default data root


@pytest.mark.s15(19)
def test_s15_19_a_default_data_root_is_a_temporary_nonexistent_folder(tmp_path_factory):
    root = xroot.data_root(None)
    assert xroot.is_under(root, tmp_path_factory.getbasetemp()), (
        "tests/conftest.py lacks the autouse fixture of xview3_dev/INTERFACES.md section 12 item 2 "
        "(xroot.DEFAULT_DATA_ROOT must point to a non-existent temporary folder in every test)")
    assert not _under_real(root)  # string-only check first: exists() must never see a real folder
    assert not root.exists()
    assert xroot.REAL_DATA_ROOT == xroot.PROJECT / "data" / "xview3"  # never replaced
    assert xroot.REAL_LISTS_DIR == Path.home() / "Downloads" / "xview3_lists"


def test_data_root_reads_the_default_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setattr(xroot, "DEFAULT_DATA_ROOT", tmp_path / "other")
    assert xroot.data_root(None) == tmp_path / "other"
    assert xroot.data_root(tmp_path / "x") == tmp_path / "x" and xroot.data_root(str(tmp_path)) == tmp_path


# ------------------------------------------------------------------ (b) loader signatures


def _gate_functions():
    """Every function of src/sarscreen/x*.py with a parameter named gate (source scan, no import)."""
    found = set()
    for p in sorted((xroot.PROJECT / "src" / "sarscreen").glob("x*.py")):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                if any(a.arg == "gate" for a in args):
                    found.add(f"sarscreen.{p.stem}.{node.name}")
    return found


@pytest.mark.s15(19)
def test_s15_19_b_loaders_take_a_keyword_only_gate_without_default():
    # LOADERS open paths under a data root (test (c) exercises each); GATE_CALLERS only hand the gate on (R4b)
    assert xroot.GATE_CALLERS == ("sarscreen.xguard.guard_facts", "sarscreen.xguard.guard_problems",
                                  "sarscreen.xguard.open_outcome_gate", "sarscreen.xguard.current_token",
                                  "sarscreen.xp2cache.pass_t_compute", "sarscreen.xtiming.make_pipelines")
    listed = xroot.LOADERS + xroot.GATE_CALLERS
    assert len(set(listed)) == len(listed)  # no name twice and none in both
    unlisted = _gate_functions() - set(listed)
    assert not unlisted, f"functions with a gate parameter missing from xroot.LOADERS: {sorted(unlisted)}"
    checked = 0
    for dotted in listed:
        mod, name = dotted.rsplit(".", 1)
        if importlib.util.find_spec(mod) is None:
            assert mod in ABSENT_OK, f"{mod} does not exist"
            continue
        fn = getattr(importlib.import_module(mod), name)
        p = inspect.signature(fn).parameters["gate"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty, dotted
        checked += 1
    assert checked >= 9 + len(xroot.GATE_CALLERS)  # every xview3 and xlabels loader, and the callers


# ------------------------------------------------------------------ (c) refusal before any file-system call


def _loader_calls(base: Path, gate):
    vv = base / "validation" / "s0001v" / "VV_dB.tif"
    files = xview3.SceneFiles("s0001v", "validation", vv.parent, vv, vv.with_name("VH_dB.tif"),
                              vv.with_name("bathymetry.tif"), vv.with_name("owiMask.tif"))
    calls = {
        "sarscreen.xview3.locate_scene": lambda: xview3.locate_scene(base, "validation", "s0001v", gate=gate),
        "sarscreen.xview3.read_headers": lambda: xview3.read_headers(files, gate=gate),
        "sarscreen.xview3.decode_scene": lambda: xview3.decode_scene(files, {}, gate=gate),
        "sarscreen.xview3.load_bathymetry": lambda: xview3.load_bathymetry(files, {}, gate=gate),
        "sarscreen.xview3.owi_value_counts": lambda: xview3.owi_value_counts(files, {}, gate=gate),
        "sarscreen.xview3.read_contour_file": lambda: xview3.read_contour_file(base / "s0001v_shoreline.npy",
                                                                               gate=gate),
        "sarscreen.xview3.read_contour_from_archive": lambda: xview3.read_contour_from_archive(
            base / "validation.tar.gz", "s0001v", gate=gate),
        "sarscreen.xview3.read_contours_from_archive": lambda: xview3.read_contours_from_archive(
            base / "public.tar.gz", ["s0001v"], gate=gate),
        "sarscreen.xview3.read_contour_members": lambda: xview3.read_contour_members(
            base / "validation.tar.gz", ["s0001v"], gate=gate),
        "sarscreen.xlabels.read_label_file": lambda: xlabels.read_label_file(base / "validation.csv", gate=gate),
    }
    if importlib.util.find_spec("sarscreen.xg0x") is not None:
        xg0x = importlib.import_module("sarscreen.xg0x")
        calls["sarscreen.xg0x.item9_file_hash"] = lambda: xg0x.item9_file_hash(
            base / "validation.csv", rule_v3.LABEL_FILE_SHA1["validation"], gate=gate)
        calls["sarscreen.xg0x.append_scene_result"] = lambda: xg0x.append_scene_result(
            base, {"scene": "s0001v", "split": "validation", "passed": True, "failed_items": []}, gate=gate)
    return calls


def test_spy_detects_calls_on_the_real_folders_without_touching_them(spy):
    for call in (lambda: open(xroot.REAL_LISTS_DIR / "validation.txt"),
                 lambda: np.load(xroot.REAL_DATA_ROOT / "x.npy"),
                 lambda: (xroot.REAL_DATA_ROOT / "validation").is_dir(),
                 lambda: os.listdir(str(xroot.REAL_LISTS_DIR).upper()),
                 lambda: pd.read_csv(xroot.REAL_DATA_ROOT / "validation.csv")):
        with pytest.raises(_SpyHit):
            call()
    assert len(spy) == 5
    spy.clear()


@pytest.mark.s15(19)
def test_s15_19_c_loaders_refuse_the_real_folders_before_touching_them(spy, tmp_path):
    names = set(xroot.LOADERS) - {d for d in xroot.LOADERS if d.rsplit(".", 1)[0] in ABSENT_OK
                                  and importlib.util.find_spec(d.rsplit(".", 1)[0]) is None}
    tricky = tmp_path / os.path.relpath(xroot.REAL_DATA_ROOT, tmp_path)  # tmp prefix, '..' back to the real root
    for gate in (xroot.synthetic_gate(tmp_path), xroot.synthetic_gate(tmp_path, purpose="hash")):
        for base in REAL + (tricky,):
            calls = _loader_calls(base, gate)
            assert set(calls) == names  # every listed loader is exercised
            for dotted, call in calls.items():
                with pytest.raises(xroot.DataAccessRefused):
                    call()
    assert spy == [], f"file-system calls on a real folder: {spy}"


def test_gate_check_rules(tmp_path, monkeypatch):
    g = xroot.synthetic_gate(tmp_path)
    assert not g.real and g.purpose == "read" and g.root == tmp_path and g.record["kind"] == "synthetic"
    assert g.check(tmp_path / "a" / "b.tif") == tmp_path / "a" / "b.tif"
    assert g.check(str(tmp_path / "x"), purpose="hash") == tmp_path / "x"
    for bad in (tmp_path.parent / "elsewhere", tmp_path / ".." / "outside", "relative/path", "~/Downloads/x"):
        with pytest.raises(xroot.DataAccessRefused):
            g.check(bad)
    for real in (xroot.REAL_DATA_ROOT / "validation", str(xroot.REAL_LISTS_DIR).upper() + "/public.txt",
                 "~/Downloads/xview3_lists/validation.txt"):
        with pytest.raises(xroot.DataAccessRefused):
            g.check(real)
    with pytest.raises(xroot.DataAccessRefused):
        g.check(tmp_path / "x", purpose="write")
    h = xroot.synthetic_gate(tmp_path, purpose="hash")
    assert h.check(tmp_path / "v.csv", purpose="hash") == tmp_path / "v.csv"
    with pytest.raises(xroot.DataAccessRefused):
        h.check(tmp_path / "v.csv")  # a hash gate never admits reading
    with pytest.raises(xroot.DataAccessRefused):
        xroot.synthetic_gate(tmp_path, purpose="write")
    # direct construction and dataclasses.replace are refused
    with pytest.raises(xroot.DataAccessRefused):
        xroot.Gate(root=tmp_path, real=True, purpose="read", record={}, _key=object())
    for change in (dict(root=tmp_path.parent), dict(real=True), dict(purpose="hash")):
        with pytest.raises(xroot.DataAccessRefused):
            dataclasses.replace(g, **change)
    # a real gate (made here through the private constructor) refuses every path during the run
    real_gate = xroot._make_gate(tmp_path, True, "read", {})
    assert os.environ.get(xroot.PYTEST_ENV)
    with pytest.raises(xroot.DataAccessRefused):
        real_gate.check(tmp_path / "x")


def test_is_under_and_refuse_real_are_string_only(spy, tmp_path):
    assert xroot.is_under("/a/b/c", "/a/b") and xroot.is_under("/a/b", "/a/b/") and xroot.is_under("/x", "/")
    assert not xroot.is_under("/a/bc", "/a/b") and not xroot.is_under("/a", "/a/b")
    assert xroot.is_under("/a/b/../b/c", "/a/b") and not xroot.is_under("/a/b/../c", "/a/b")
    assert xroot.is_under(Path("rel/x"), Path.cwd())
    for p in REAL + (xroot.REAL_DATA_ROOT / "public" / "x.tif",):
        with pytest.raises(xroot.DataAccessRefused):
            xroot.refuse_real(p)
    assert xroot.refuse_real(tmp_path / "c.npz") == tmp_path / "c.npz"
    assert spy == []


# ------------------------------------------------------------------ (d) synthetic gate roots


@pytest.mark.s15(19)
def test_s15_19_d_synthetic_gate_refuses_roots_at_under_or_above_the_real_folders(spy, tmp_path):
    roots = [xroot.REAL_DATA_ROOT, xroot.REAL_DATA_ROOT / "validation", xroot.REAL_DATA_ROOT.parent,
             xroot.PROJECT, xroot.REAL_LISTS_DIR, xroot.REAL_LISTS_DIR / "sub", xroot.REAL_LISTS_DIR.parent,
             Path.home(), Path("/"), str(xroot.REAL_DATA_ROOT).upper(), "~/Downloads/xview3_lists",
             tmp_path / os.path.relpath(xroot.REAL_LISTS_DIR, tmp_path)]
    for r in roots:
        with pytest.raises(xroot.DataAccessRefused):
            xroot.synthetic_gate(r)
    assert spy == []


# ------------------------------------------------------------------ (e) open_gate during the run


@pytest.mark.s15(19)
def test_s15_19_e_open_gate_refuses_during_the_run(monkeypatch, tmp_path):
    assert os.environ.get(xroot.PYTEST_ENV)

    def must_not_run(*a, **k):
        raise AssertionError("open_gate went past the pytest refusal")

    monkeypatch.setattr(xroot, "verify_freeze", must_not_run)
    monkeypatch.setattr(xroot, "verify_rule_hashes", must_not_run)
    monkeypatch.setattr(xroot, "junit_status", must_not_run)
    for kw in (dict(), dict(purpose="hash"), dict(root=tmp_path), dict(root=tmp_path, purpose="read",
                                                                       report=tmp_path / "r.xml")):
        with pytest.raises(xroot.DataAccessRefused, match="pytest"):
            xroot.open_gate(**kw)


# ------------------------------------------------------------------ (f) JUnit report status

# A synthetic project: two test files whose functions the source scan finds, a helper and a sub folder
# that are not test files, and one source file in each folder the report must be newer than.
_SYNTH_SOURCES = {
    "src/sarscreen/a.py": "x = 1\n",
    "scripts/b.py": "x = 1\n",
    "tests/test_a.py": ("def test_one():\n    pass\n\n\nclass TestK:\n    def test_two(self):\n        pass\n\n\n"
                        "def helper():\n    pass\n"),
    "tests/test_b.py": ("import pytest\n\n\n@pytest.mark.parametrize('x', [0.05, 0.1])\ndef test_three(x):\n"
                        "    pass\n"),
    "tests/test_c.py": "".join(f"def test_s15_21_{x}_case():\n    pass\n\n\n" for x in "abcdefghij"),
    "tests/_helper.py": "def test_not_collected():\n    pass\n",  # not a test file
    "tests/sub/c.py": "x = 1\n",
}


def _source_project(tmp_path):
    proj = tmp_path / "proj"
    for rel, text in _SYNTH_SOURCES.items():
        p = proj / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    t0 = 1_700_000_000
    for p in proj.rglob("*.py"):
        os.utime(p, (t0, t0))
    (proj / "logs").mkdir()
    return proj, t0


def _report(path, cases, t, attrs=None, wrap=True, record=None):
    """A pytest-like JUnit report: cases are (classname, name, outcome or None, s15 numbers); record is
    the collection record of tests/_gateplugin.py (default: every case collected, none deselected;
    False: no record)."""
    counts = {"tests": len(cases), "failures": sum(c[2] == "failure" for c in cases),
              "errors": sum(c[2] == "error" for c in cases), "skipped": sum(c[2] == "skipped" for c in cases)}
    counts.update(attrs or {})
    suite = ET.Element("testsuite", name="pytest", **{k: str(v) for k, v in counts.items()})
    if record is not False:
        record = {xroot.COLLECTED_PROPERTY: len(cases), xroot.DESELECTED_PROPERTY: 0} if record is None else record
        props = ET.SubElement(suite, "properties")
        for k, v in record.items():
            ET.SubElement(props, "property", name=k, value=str(v))
    for cls, name, kind, numbers in cases:
        c = ET.SubElement(suite, "testcase", classname=cls, name=name, time="0.001")
        if numbers:
            props = ET.SubElement(c, "properties")
            for n in numbers:
                ET.SubElement(props, "property", name=xroot.S15_PROPERTY, value=str(n))
        if kind:
            ET.SubElement(c, kind, message="synthetic")
    root = suite
    if wrap:
        root = ET.Element("testsuites", name="pytest tests")
        root.append(suite)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    os.utime(path, (t, t))
    return path


GOOD = [("tests.test_a", "test_one", None, tuple(range(1, 11))),
        ("tests.test_a.TestK", "test_two", None, tuple(range(11, 20))),
        ("tests.test_b", "test_three[0.05]", None, (20,)),
        ("tests.test_b", "test_three[0.1]", None, ())] + [
        ("tests.test_c", f"test_s15_21_{x}_case", None, (21,)) for x in "abcdefghij"]
N_GOOD = len(GOOD)  # 14
REQ = ("tests/test_a.py",)
S15 = {**{n: ("tests/test_a.py",) for n in range(1, 20)}, 20: ("tests/test_b.py",), 21: ("tests/test_c.py",)}


@pytest.mark.s15(19)
def test_s15_19_f_junit_status_complete_fresh_report(tmp_path):
    proj, t0 = _source_project(tmp_path)
    r = _report(proj / "logs" / "r.xml", GOOD, t0 + 10)
    st = xroot.junit_status(r, proj, REQ, S15)
    assert st["ok"] and st["problems"] == [] and st["tests"] == N_GOOD
    assert (st["failures"], st["errors"], st["skipped"]) == (0, 0, 0)
    assert st["files"] == {"tests/test_a.py": 2, "tests/test_b.py": 2, "tests/test_c.py": 10}
    assert st["mtime"] == t0 + 10
    assert st["report_sha256"] == hashlib.sha256(r.read_bytes()).hexdigest()
    assert st["s15"] == {**{n: 1 for n in range(1, 21)}, 21: 10}
    assert (st["collected"], st["deselected"]) == (N_GOOD, 0)
    assert st["missing_tests"] == []
    r2 = _report(proj / "logs" / "r2.xml", GOOD, t0 + 10, wrap=False)  # a bare <testsuite> root
    assert xroot.junit_status(r2, proj, REQ, S15)["ok"]
    assert set(st) >= {"ok", "problems", "tests", "failures", "errors", "skipped", "files", "mtime"}


@pytest.mark.s15(19)
@pytest.mark.parametrize("case", ["missing", "stale", "same_mtime", "failure", "error", "skipped", "attr_failure",
                                  "required_absent", "file_without_cases", "invalid_xml", "no_tests",
                                  "s15_missing", "s15_only_on_a_failing_case", "s15_only_on_a_skipped_case",
                                  "s15_not_in_the_mapped_file", "s15_malformed", "subset_by_node_ids",
                                  "deselected_by_k", "parametrisation_left_out", "no_collection_record",
                                  "malformed_collection_record", "orphan_file", "test_added_to_the_source",
                                  "s15_21_case_missing", "s15_21_case_failing", "s15_21_case_unmarked",
                                  "s15_21_case_in_another_file", "s15_21_missing"])
def test_s15_19_f_junit_status_refusals(tmp_path, case):
    proj, t0 = _source_project(tmp_path)
    path = proj / "logs" / "r.xml"
    req, cases, t, attrs, record = REQ, list(GOOD), t0 + 10, None, None
    if case == "failure":
        cases[1] = ("tests.test_a.TestK", "test_two", "failure", ())
    elif case == "error":
        cases[2] = ("tests.test_b", "test_three[0.05]", "error", ())
    elif case == "skipped":
        cases[0] = ("tests.test_a", "test_one", "skipped", ())
    elif case == "attr_failure":
        attrs = {"failures": 1}
    elif case == "required_absent":
        req = REQ + ("tests/test_zz.py",)
    elif case == "file_without_cases":
        cases = cases[:2]
    elif case == "no_tests":
        cases = []
    elif case == "same_mtime":
        t = t0
    elif case == "s15_missing":  # one section 15 number has no marked test case
        cases[0] = ("tests.test_a", "test_one", None, (1, 2, 3, 4, 5, 6, 8, 9, 10))
    elif case == "s15_only_on_a_failing_case":
        cases[2] = ("tests.test_b", "test_three[0.05]", "failure", (20,))
    elif case == "s15_only_on_a_skipped_case":
        cases[2] = ("tests.test_b", "test_three[0.05]", "skipped", (20,))
    elif case == "s15_not_in_the_mapped_file":  # s15(20) passes, but not in the file S15 names for it
        cases[0] = ("tests.test_a", "test_one", None, tuple(range(1, 11)) + (20,))
        cases[2] = ("tests.test_b", "test_three[0.05]", None, ())
    elif case == "s15_malformed":
        cases[3] = ("tests.test_b", "test_three[0.1]", None, ("x",))
    elif case == "subset_by_node_ids":  # pytest run on a list of node IDs: nothing deselected, a test absent
        cases = [cases[0], cases[2], cases[3]] + cases[4:]
    elif case == "deselected_by_k":
        cases = [cases[0], cases[2], cases[3]] + cases[4:]
        record = {xroot.COLLECTED_PROPERTY: N_GOOD, xroot.DESELECTED_PROPERTY: 1}
    elif case == "parametrisation_left_out":  # every function present, one item not in the report
        cases = cases[:3] + cases[4:]
        record = {xroot.COLLECTED_PROPERTY: N_GOOD, xroot.DESELECTED_PROPERTY: 0}
    elif case == "s15_21_case_missing":  # case (j) of test (21) absent from the source and the report
        cases = cases[:-1]
        p = proj / "tests" / "test_c.py"
        p.write_text("".join(f"def test_s15_21_{x}_case():\n    pass\n\n\n" for x in "abcdefghi"))
        os.utime(p, (t0, t0))
    elif case == "s15_21_case_failing":
        cases[-1] = ("tests.test_c", "test_s15_21_j_case", "failure", (21,))
    elif case == "s15_21_case_unmarked":  # named for case (j) but not marked s15(21)
        cases[-1] = ("tests.test_c", "test_s15_21_j_case", None, ())
    elif case == "s15_21_case_in_another_file":  # case (j) passes, but in a file S15 does not name for 21
        cases[-1] = ("tests.test_c", "test_s15_21_j_case", None, ())
        cases[0] = ("tests.test_a", "test_one", None, tuple(range(1, 11)) + (21,))
        cases.append(("tests.test_a", "test_s15_21_j_other", None, (21,)))
    elif case == "s15_21_missing":  # no passing test case marked s15(21) at all
        cases = cases[:4] + [(c[0], c[1], None, ()) for c in cases[4:]]
    elif case == "no_collection_record":
        record = False
    elif case == "malformed_collection_record":
        record = {xroot.COLLECTED_PROPERTY: "four", xroot.DESELECTED_PROPERTY: 0}
    elif case == "orphan_file":
        cases.append(("tests.test_gone", "test_x", None, ()))
    elif case == "test_added_to_the_source":
        p = proj / "tests" / "test_b.py"
        p.write_text(p.read_text() + "\n\ndef test_four():\n    pass\n")
        os.utime(p, (t0, t0))
    if case == "invalid_xml":
        path.write_text("<testsuites><testsuite")
        os.utime(path, (t, t))
    elif case != "missing":
        _report(path, cases, t, attrs, record=record)
    if case == "stale":
        os.utime(proj / "tests" / "sub" / "c.py", (t0 + 20, t0 + 20))
    st = xroot.junit_status(path, proj, req, S15)
    assert not st["ok"] and st["problems"]
    text = "; ".join(st["problems"])
    expect = {"missing": "missing", "stale": "tests/sub/c.py", "same_mtime": "not newer", "failure": "1 failures",
              "error": "1 errors", "skipped": "1 skipped", "attr_failure": "1 failures",
              "required_absent": "tests/test_zz.py", "file_without_cases": "no test case of tests/test_b.py",
              "invalid_xml": "not valid XML", "no_tests": "no test case in the report",
              "s15_missing": "no passing test case marked s15(7)",
              "s15_only_on_a_failing_case": "no passing test case marked s15(20)",
              "s15_only_on_a_skipped_case": "no passing test case marked s15(20)",
              "s15_not_in_the_mapped_file": "no passing test case of tests/test_b.py marked s15(20)",
              "s15_malformed": "malformed s15 property",
              "subset_by_node_ids": "tests/test_a.py::TestK.test_two",
              "deselected_by_k": "1 collected tests were deselected",
              "parametrisation_left_out": f"holds {N_GOOD - 1} test cases but {N_GOOD} tests were collected",
              "no_collection_record": "no valid collection record",
              "malformed_collection_record": "no valid collection record",
              "orphan_file": "files not present in tests/: tests/test_gone.py",
              "test_added_to_the_source": "tests/test_b.py::test_four",
              "s15_21_case_missing": "case (j)", "s15_21_case_failing": "case (j)",
              "s15_21_case_unmarked": "case (j)", "s15_21_case_in_another_file": "case (j)",
              "s15_21_missing": "no passing test case marked s15(21)"}[case]
    assert expect in text
    if case in ("subset_by_node_ids", "deselected_by_k"):
        assert st["missing_tests"] == ["tests/test_a.py::TestK.test_two"]
        assert "no passing test case marked s15(11)" in text


@pytest.mark.s15(19)
def test_s15_19_f_gate_report_constants():
    assert tuple(sorted(xroot.S15_TEST_FILES)) == rule_v4.SECTION15_TESTS == tuple(range(1, 22))
    files = {f for v in xroot.S15_TEST_FILES.values() for f in v}
    # phase-1 run helpers (code round R1 of xview3_dev/PHASE1_PLAN.md): their test files are required too
    assert "tests/test_xrun.py" in xroot.PHASE1_TEST_FILES
    # phase-2 test files (code rounds R4a to R8b of xview3_dev/PHASE2_PLAN.md): exactly these twenty-five
    assert xroot.PHASE2_TEST_FILES == tuple(f"tests/test_{t}.py" for t in (
        "phase2_rehearsal", "x_calib_script", "x_g0x_binding", "x_phase2_infer", "x_phase2_script",
        "x_report_script", "x_secondary_script", "x_table1_script", "x_tcachelist", "x_tcheck_script",
        "x_timing_script", "x_tlabels_script", "xgates", "xguard", "xp2cache", "xp2calib", "xp2infer", "xp2labels",
        "xp2report", "xp2run", "xp2secondary", "xp2table", "xphase2", "xsession", "xtiming"))
    assert xroot.PHASE2_TEST_FILES == tuple(sorted(xroot.PHASE2_TEST_FILES)) and len(xroot.PHASE2_TEST_FILES) == 25
    assert not set(xroot.PHASE2_TEST_FILES) & (set(xroot.PHASE1_TEST_FILES) | files)
    assert set(xroot.REQUIRED_TEST_FILES) == files | {
        "tests/test_rule_v3.py", "tests/test_rule_v4.py",
        "tests/test_xg0x.py"} | set(xroot.PHASE1_TEST_FILES) | set(xroot.PHASE2_TEST_FILES)
    for f in xroot.REQUIRED_TEST_FILES:
        assert (xroot.PROJECT / f).is_file(), f
    assert xroot.S15_TEST_FILES[21] == ("tests/test_xmask_v4.py",)
    assert dict(xroot.S15_SUBCASES) == {21: tuple("abcdefghij")} == dict(rule_v4.SECTION15_SUBCASES)
    assert list(xroot.REQUIRED_TEST_FILES) == sorted(set(xroot.REQUIRED_TEST_FILES))
    assert xroot.S15_TEST_FILES[13] == ("tests/test_xview3.py",) and xroot.S15_TEST_FILES[17] == ("tests/test_xlabels.py",)
    assert xroot.S15_TEST_FILES[19] == ("tests/test_xroot.py",)
    assert xroot.S15_TEST_FILES[20] == ("tests/test_xcalibrate.py", "tests/test_xstats.py")
    for n, v3 in ((5, "tests/test_xcfar.py"), (6, "tests/test_xcfar.py"), (7, "tests/test_xmask.py"),
                  (8, "tests/test_xview3.py")):  # version 2.0 test and its version 3.0 analog
        assert len(xroot.S15_TEST_FILES[n]) == 2 and xroot.S15_TEST_FILES[n][1] == v3
    for f in sorted(files):
        assert (xroot.PROJECT / f).is_file(), f
    assert xroot.JUNIT_REPORT == xroot.PROJECT / "logs" / "x_synthetic_tests.xml"
    # the default of ``required`` is bound when xroot is imported, so every list joins the union above junit_status
    assert inspect.signature(xroot.junit_status).parameters["required"].default is xroot.REQUIRED_TEST_FILES
    assert inspect.signature(xroot.junit_status).parameters["s15_files"].default is xroot.S15_TEST_FILES
    assert inspect.signature(xroot.junit_status).parameters["s15_subcases"].default is xroot.S15_SUBCASES


def test_scan_test_functions_follows_pytest_default_rules(tmp_path):
    proj = tmp_path / "scan"
    (proj / "tests" / "sub").mkdir(parents=True)
    (proj / "tests" / "test_rules.py").write_text(
        "import sys\n\n\ndef test_plain():\n    def test_nested_is_not_collected():\n        pass\n\n\n"
        "async def test_async():\n    pass\n\n\ndef testing_prefix_counts():\n    pass\n\n\n"
        "def helper():\n    pass\n\n\nclass TestOuter:\n    def test_m(self):\n        pass\n\n"
        "    class TestInner:\n        def test_n(self):\n            pass\n\n    def helper(self):\n        pass\n\n\n"
        "class TestWithInit:\n    def __init__(self):\n        pass\n\n    def test_never(self):\n        pass\n\n\n"
        "class Helper:\n    def test_not_a_test_class(self):\n        pass\n\n\n"
        "if sys.platform:\n    def test_in_if():\n        pass\nelse:\n    def test_in_else():\n        pass\n\n"
        "try:\n    def test_in_try():\n        pass\nexcept ImportError:\n    pass\n")
    (proj / "tests" / "sub" / "check_test.py").write_text("def test_suffix_file():\n    pass\n")
    (proj / "tests" / "helper.py").write_text("def test_not_a_test_file():\n    pass\n")
    (proj / "tests" / "conftest.py").write_text("def test_conftest_is_not_scanned():\n    pass\n")
    assert xroot.scan_test_functions(proj) == {
        "tests/sub/check_test.py": ("test_suffix_file",),
        "tests/test_rules.py": ("TestOuter.TestInner.test_n", "TestOuter.test_m", "test_async", "test_in_else",
                                "test_in_if", "test_in_try", "test_plain", "testing_prefix_counts")}
    assert xroot.scan_test_functions(tmp_path / "nothing") == {}


def test_testcase_key_maps_classnames_to_files():
    known = {"tests/test_a.py", "tests/sub/test_c.py"}

    def key(**attrs):
        return xroot._testcase_key(ET.Element("testcase", **attrs), known)

    assert key(classname="tests.test_a", name="test_x[1-2]") == ("tests/test_a.py", "test_x")
    assert key(classname="tests.test_a.TestK.TestL", name="test_y") == ("tests/test_a.py", "TestK.TestL.test_y")
    assert key(classname="tests.sub.test_c.TestK", name="test_z") == ("tests/sub/test_c.py", "TestK.test_z")
    assert key(classname="tests.test_gone", name="test_q") == ("tests/test_gone.py", "test_q")  # unknown file
    assert key(classname="tests.test_a.TestK", name="test_w", file="tests/test_a.py") == ("tests/test_a.py",
                                                                                        "TestK.test_w")
    assert key(classname="other", name="test_v") == (None, "test_v")


# ------------------------------------------------------------------ (f) the gate plugin and the s15 markers


def _s15_marks_in_source():
    """{n: test files whose decorators or pytestmark hold pytest.mark.s15(..., n, ...)} (ast scan of
    tests/test_*.py; marker objects built inside a test body are not markers of a test)."""
    found = {}
    for p in sorted((xroot.PROJECT / "tests").glob("test_*.py")):
        rel = p.relative_to(xroot.PROJECT).as_posix()
        exprs = []
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                exprs += node.decorator_list
            elif isinstance(node, ast.Assign) and any(getattr(x, "id", None) == "pytestmark" for x in node.targets):
                exprs += list(node.value.elts) if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
        for e in exprs:
            f = e.func if isinstance(e, ast.Call) else e
            if not (isinstance(f, ast.Attribute) and f.attr == "s15" and isinstance(f.value, ast.Attribute)
                    and f.value.attr == "mark"):
                continue
            assert isinstance(e, ast.Call) and e.args and not e.keywords, f"{rel}:{e.lineno}: write @pytest.mark.s15(n)"
            for a in e.args:
                assert isinstance(a, ast.Constant) and type(a.value) is int, f"{rel}:{e.lineno}: literal ints only"
                found.setdefault(a.value, set()).add(rel)
    return found


@pytest.mark.s15(19)
def test_s15_19_f_every_number_is_marked_in_each_mapped_file():
    found = _s15_marks_in_source()
    assert set(found) == set(rule_v4.SECTION15_TESTS)
    for n, files in xroot.S15_TEST_FILES.items():
        for f in files:
            assert f in found[n], f"no @pytest.mark.s15({n}) in {f}"


@pytest.mark.s15(19)
def test_s15_19_f_every_case_of_test_21_has_a_named_test_function():
    """Every case letter of S15_SUBCASES has a test function test_s15_<n>_<letter>_... in a file of
    S15_TEST_FILES[n] (source scan; the gate report then requires each to pass, marked s15(n))."""
    scan = xroot.scan_test_functions(xroot.PROJECT)
    for n, letters in xroot.S15_SUBCASES.items():
        names = [q.rsplit(".", 1)[-1] for f in xroot.S15_TEST_FILES[n] for q in scan.get(f, ())]
        for x in letters:
            assert any(name.startswith(f"test_s15_{n}_{x}_") for name in names), (n, x)


@pytest.mark.s15(19)
def test_s15_19_f_test_names_and_markers_agree(request):
    """A test named test_s15_NN_... carries @pytest.mark.s15(NN) (checked on this session's collection)."""
    st = request.config.stash[gp.STATE_KEY]
    assert st["items"], "tests/_gateplugin.py hooks are not active in tests/conftest.py"
    named = 0
    for nodeid, numbers in st["items"].items():
        m = re.match(r"test_s15_(\d+)_", nodeid.split("::")[-1])
        if m:
            named += 1
            assert int(m.group(1)) in numbers, f"{nodeid} lacks @pytest.mark.s15({int(m.group(1))})"
    assert request.node.nodeid in st["items"] and named >= 1


def test_source_scan_equals_the_pytest_collection(request):
    """xroot.scan_test_functions finds exactly the functions pytest collected in this session (files
    selected by node ID on the command line are checked one way only)."""
    st = request.config.stash[gp.STATE_KEY]
    by_file = {}
    for nodeid in st["items"]:
        path, *names = nodeid.split("::")
        names[-1] = names[-1].split("[", 1)[0]
        by_file.setdefault(path, set()).add(".".join(names))
    partial = set()
    for a in request.config.args:
        if "::" in a:
            p = (Path(request.config.invocation_params.dir) / a.split("::", 1)[0]).resolve()
            if xroot.is_under(p, request.config.rootpath):
                partial.add(p.relative_to(request.config.rootpath).as_posix())
    scan = xroot.scan_test_functions(xroot.PROJECT)
    assert by_file and set(by_file) <= set(scan)
    for path, names in sorted(by_file.items()):
        assert names <= set(scan[path]), (path, sorted(names - set(scan[path])))
        if path not in partial:
            assert names == set(scan[path]), (path, sorted(set(scan[path]) - names))


def test_gate_plugin_constants_and_pytest_ini(request):
    assert gp.S15_NUMBERS == rule_v4.SECTION15_TESTS
    assert (gp.S15_PROPERTY, gp.COLLECTED_PROPERTY, gp.DESELECTED_PROPERTY) == (
        xroot.S15_PROPERTY, xroot.COLLECTED_PROPERTY, xroot.DESELECTED_PROPERTY)
    ini = configparser.ConfigParser()
    ini.read(xroot.PROJECT / "pytest.ini", encoding="utf-8")
    assert ini["pytest"].getboolean("strict_markers")  # the ini option (pytest 9 ignores --strict-markers in addopts)
    for key in ("python_files", "python_functions", "python_classes", "junit_family", "junit_suite_name"):
        assert key not in ini["pytest"], key  # the source scan and the report parser assume the defaults
    assert any(m.startswith("s15(n, ...):") for m in request.config.getini("markers"))
    assert request.config.getini("strict_markers") is True
    assert request.config.getoption("junitprefix", None) is None
    # code round R8a (DEC33 item 4): a passing test's tmp_path goes at teardown; only the newest earlier basetemp stays
    assert (ini["pytest"]["tmp_path_retention_policy"], ini["pytest"]["tmp_path_retention_count"]) == ("failed", "1")
    assert (request.config.getini("tmp_path_retention_policy"), request.config.getini("tmp_path_retention_count")) == (
        "failed", "1")


def test_s15_marker_arguments_are_validated():
    def item(*marks):
        return SimpleNamespace(nodeid="tests/test_q.py::test_q", iter_markers=lambda name: [m.mark for m in marks])

    assert gp.s15_numbers(item()) == ()
    assert gp.s15_numbers(item(pytest.mark.s15(12, 5), pytest.mark.s15(5))) == (5, 12)
    assert gp.s15_numbers(item(pytest.mark.s15(7, 14, 21))) == (7, 14, 21)
    for bad in (pytest.mark.s15(), pytest.mark.s15(22), pytest.mark.s15(0), pytest.mark.s15("3"),
                pytest.mark.s15(3.0), pytest.mark.s15(True), pytest.mark.s15(3, n=4)):
        with pytest.raises(pytest.UsageError):
            gp.s15_numbers(item(bad))


_E2E_TESTS = '''import pytest


@pytest.mark.s15(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
def test_marked_low():
    pass


@pytest.mark.s15(11, 12, 13, 14, 15, 16, 17, 18, 19)
@pytest.mark.parametrize("x", [1, 2])
def test_p(x):
    assert x in (1, 2)


class TestGroup:
    @pytest.mark.s15(20)
    def test_in_class(self):
        pass


def test_plain():
    pass
''' + "".join(f"""

@pytest.mark.s15(21)
def test_s15_21_{x}_case():
    pass
""" for x in "abcdefghij")


def _e2e_project(tmp_path):
    """A project with the real pytest.ini and tests/_gateplugin.py, imported by its conftest as ours is."""
    proj = tmp_path / "e2e"
    (proj / "tests").mkdir(parents=True)
    shutil.copyfile(xroot.PROJECT / "pytest.ini", proj / "pytest.ini")
    shutil.copyfile(Path(gp.__file__), proj / "tests" / "_gateplugin.py")
    (proj / "tests" / "conftest.py").write_text(
        "from _gateplugin import gate_collection_record, pytest_collection_modifyitems, pytest_deselected  "
        "# noqa: F401\n")
    (proj / "tests" / "test_m.py").write_text(_E2E_TESTS)
    t0 = 1_700_000_000
    for p in proj.rglob("*.py"):
        os.utime(p, (t0, t0))
    return proj


def _run_pytest(proj, *args):
    report = proj / "report.xml"
    if report.exists():
        report.unlink()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = subprocess.run([sys.executable, "-I", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        f"--junitxml={report}", *args], cwd=proj, env=env, capture_output=True, text=True,
                       timeout=120)
    return r, report


@pytest.mark.s15(19)
def test_s15_19_f_gate_plugin_end_to_end_with_real_pytest_runs(tmp_path):
    """Real pytest runs on a synthetic project: a complete run opens junit_status; -k, --deselect and a
    list of node IDs do not; a malformed s15 marker and an unregistered marker stop the run."""
    proj = _e2e_project(tmp_path)
    s15 = {n: ("tests/test_m.py",) for n in rule_v4.SECTION15_TESTS}
    req = ("tests/test_m.py",)
    r, report = _run_pytest(proj)
    assert r.returncode == 0, r.stdout + r.stderr
    st = xroot.junit_status(report, proj, req, s15)
    assert st["ok"], st["problems"]
    assert (st["tests"], st["collected"], st["deselected"]) == (15, 15, 0)
    assert st["s15"] == {n: (2 if 11 <= n <= 19 else 10 if n == 21 else 1) for n in rule_v4.SECTION15_TESTS}
    case = next(c for c in ET.parse(report).getroot().iter("testcase") if c.get("name") == "test_in_class")
    assert case.get("classname") == "tests.test_m.TestGroup"
    assert [(p.get("name"), p.get("value")) for p in case.iter("property")] == [("s15", "20")]
    for args, needles in ((("-k", "not test_plain"), ("1 collected tests were deselected", "test_m.py::test_plain")),
                          (("--deselect", "tests/test_m.py::test_p[2]"), ("1 collected tests were deselected",)),
                          (("tests/test_m.py::test_marked_low",), ("test_m.py::TestGroup.test_in_class",
                                                                   "no passing test case marked s15(20)"))):
        r, report = _run_pytest(proj, *args)
        assert r.returncode == 0, r.stdout + r.stderr
        st = xroot.junit_status(report, proj, req, s15)
        assert not st["ok"], args
        text = "; ".join(st["problems"])
        assert all(n in text for n in needles), (args, text)
    (proj / "tests" / "test_m.py").unlink()
    (proj / "tests" / "test_bad.py").write_text("import pytest\n\n\n@pytest.mark.s15(22)\ndef test_x():\n    pass\n")
    r, _ = _run_pytest(proj)
    assert r.returncode == pytest.ExitCode.USAGE_ERROR and "1..21" in r.stdout + r.stderr
    (proj / "tests" / "test_bad.py").write_text("import pytest\n\n\n@pytest.mark.s51(3)\ndef test_x():\n    pass\n")
    r, _ = _run_pytest(proj)
    assert r.returncode != 0 and "s51" in r.stdout + r.stderr


# ------------------------------------------------------------------ production imports (gate integrity)

X_MODULES = ("sarscreen.xview3", "sarscreen.xcfar", "sarscreen.xmask", "sarscreen.xcalibrate", "sarscreen.xstats",
             "sarscreen.xdetect", "sarscreen.xlabels", "sarscreen.xroot")


def test_xtypes_is_the_project_module():
    """sarscreen.xtypes resolves to src/sarscreen/xtypes.py (no test stand-in), and the helper refuses one."""
    expected = (xroot.PROJECT / "src" / "sarscreen" / "xtypes.py").resolve()
    mod = importlib.import_module("sarscreen.xtypes")
    assert Path(mod.__file__).resolve() == expected
    assert Path(importlib.util.find_spec("sarscreen.xtypes").origin).resolve() == expected
    assert sys.modules["sarscreen.xtypes"] is mod and xs.ensure_xtypes() is mod
    fake = types.ModuleType("sarscreen.xtypes")
    fake.__file__ = str(xroot.PROJECT / "xview3_dev" / "INTERFACES.md")
    sys.modules["sarscreen.xtypes"] = fake  # restored below (monkeypatch would undo it too late)
    try:
        with pytest.raises(ImportError, match="stand-ins are not allowed"):
            xs.ensure_xtypes()
    finally:
        sys.modules["sarscreen.xtypes"] = mod
    assert xs.ensure_xtypes() is mod


def test_production_modules_import_in_an_isolated_interpreter(tmp_path):
    """The x-modules import from src alone in a fresh isolated interpreter (no conftest, no test helper).
    'python -I' ignores PYTHONPATH, so the src folder is put on sys.path by the command itself."""
    src = xroot.PROJECT / "src"
    mods = X_MODULES + (("sarscreen.xg0x",) if (src / "sarscreen" / "xg0x.py").is_file() else ())
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            f"import {', '.join(mods)}; import sarscreen.xtypes as t; print(t.__file__); "
            "print(sorted(m for m in sys.modules if m in ('conftest', '_xsynth', '_gateplugin', '_tiffwrite')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    env["PYTHONPATH"] = "src"
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(src)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert Path(out[0]).resolve() == (src / "sarscreen" / "xtypes.py").resolve() and out[1] == "[]"


# ------------------------------------------------------------------ (g) hash verification


def _hash_lines(proj: Path, names, frozen_at: str, variant: str = "good"):
    """Lines of a synthetic hash file over ``names`` (files created with synthetic content if absent)."""
    lines = ["# Frozen pre-registration hashes (synthetic)", f"# frozen_at_utc: {frozen_at}", ""]
    for i, name in enumerate(names):
        p = proj / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(f"synthetic content {name}\n".encode())
        if variant == "required_missing" and name == "PLAN.md":
            continue
        star = "*" if (variant == "binary_marker" and i == 0) else ""
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {star}{name}")
    return lines


def _hash_project(tmp_path, variant: str, hash_file: str = rule_v4.RULE_HASH_FILE,
                  names=rule_v4.RULE_HASHED_FILES, frozen_at: str = rule_v4.FREEZE_UTC) -> Path:
    proj = tmp_path / variant
    proj.mkdir(parents=True, exist_ok=True)
    lines = _hash_lines(proj, names, frozen_at, variant)
    if variant == "tampered":
        (proj / "AMENDMENT_2.md").write_bytes(b"edited after the freeze\n")
    extra = {"extra_file": None, "listed_not_created": f"{'1' * 64}  notes/absent.md",
             "malformed": "this is not a hash line", "absolute": f"{'0' * 64}  /abs/file.md",
             "dotdot": f"{'0' * 64}  ../outside.md", "duplicate": lines[-1]}
    if variant == "extra_file":
        (proj / "extra.md").write_bytes(b"x")
        lines.append(f"{hashlib.sha256(b'x').hexdigest()}  extra.md")
    elif variant in extra:
        lines.append(extra[variant])
    if variant == "only_comments":
        lines = lines[:3]
    if variant != "no_hash_file":
        (proj / hash_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return proj


HASH_VARIANTS = ["good", "binary_marker", "extra_file", "tampered", "listed_not_created", "no_hash_file", "malformed",
                 "absolute", "dotdot", "duplicate", "required_missing", "only_comments"]


@pytest.mark.s15(19)
@pytest.mark.parametrize("pair", ["v4", "v3"])
@pytest.mark.parametrize("variant", HASH_VARIANTS)
def test_s15_19_g_verify_rule_hashes_agrees_with_x_draw(tmp_path, variant, pair):
    """xroot.verify_rule_hashes and x_draw.verify_rule_hashes (same name, same (project, hash_file, required)
    parameters) agree on the version 4.0 hash file (the default) and on the version 3.0 record."""
    import x_draw

    if pair == "v4":
        hf, req, at = rule_v4.RULE_HASH_FILE, rule_v4.RULE_HASHED_FILES, rule_v4.FREEZE_UTC
    else:
        hf, req, at = rule_v3.RULE_HASH_FILE, rule_v3.RULE_HASHED_FILES, rule_v3.FREEZE_UTC
    proj = _hash_project(tmp_path, variant, hf, req, at)
    ours = theirs = None
    try:
        ours = xroot.verify_rule_hashes(proj) if pair == "v4" else xroot.verify_rule_hashes(proj, hf, req)
    except xroot.DataAccessRefused:
        pass
    try:
        theirs = x_draw.verify_rule_hashes(proj) if pair == "v4" else x_draw.verify_rule_hashes(proj, hf, req)
    except x_draw.DrawRefused:
        pass
    assert (ours is None) == (theirs is None)
    assert (ours is not None) == (variant in ("good", "binary_marker", "extra_file"))
    if ours is not None:
        for k in ("hash_file", "hash_file_sha256", "files", "ok"):
            assert ours[k] == theirs[k]
        assert ours["frozen_at_utc"] == at and ours["hash_file"] == hf


def _freeze_project(tmp_path, name="fz"):
    """A synthetic project with both hash files written as the freeze of version 4.0 wrote them."""
    proj = tmp_path / name
    proj.mkdir(parents=True)
    v3 = _hash_lines(proj, rule_v4.V3_RULE_HASHED_FILES, rule_v3.FREEZE_UTC)
    (proj / rule_v4.V3_RULE_HASH_FILE).write_text("\n".join(v3) + "\n", encoding="utf-8")
    v4 = _hash_lines(proj, rule_v4.RULE_HASHED_FILES, rule_v4.FREEZE_UTC)
    (proj / rule_v4.RULE_HASH_FILE).write_text("\n".join(v4) + "\n", encoding="utf-8")
    return proj


@pytest.mark.s15(19)
def test_s15_19_g_verify_freeze_needs_the_v4_file_and_the_v3_record(tmp_path):
    proj = _freeze_project(tmp_path)
    r = xroot.verify_freeze(proj)
    assert r["hash_file"] == rule_v4.RULE_HASH_FILE and r["frozen_at_utc"] == rule_v4.FREEZE_UTC
    assert r["v3_record"]["hash_file"] == rule_v4.V3_RULE_HASH_FILE and r["v3_record"]["ok"]
    assert list(r["files"]) == list(rule_v4.RULE_HASHED_FILES)
    # the v4 file missing although the v3 record verifies: refused (no xView3 run under version 3.0)
    p2 = _freeze_project(tmp_path, "no_v4")
    (p2 / rule_v4.RULE_HASH_FILE).unlink()
    xroot.verify_rule_hashes(p2, rule_v4.V3_RULE_HASH_FILE, rule_v4.V3_RULE_HASHED_FILES)
    with pytest.raises(xroot.DataAccessRefused, match="ANALYSIS_RULE_v4.sha256 not found"):
        xroot.verify_freeze(p2)
    # a v4 file without AMENDMENT_3.md or ANALYSIS_RULE_v4.md listed: refused
    for omit in (rule_v4.AMENDMENT_FILE, rule_v4.RULE_FILE):
        p3 = _freeze_project(tmp_path, f"omit_{omit}")
        lines = [ln for ln in (p3 / rule_v4.RULE_HASH_FILE).read_text().splitlines() if not ln.endswith(omit)]
        (p3 / rule_v4.RULE_HASH_FILE).write_text("\n".join(lines) + "\n")
        with pytest.raises(xroot.DataAccessRefused, match=omit):
            xroot.verify_freeze(p3)
    # the v3 record edited, or missing: refused
    p4 = _freeze_project(tmp_path, "v3_edited")
    (p4 / rule_v4.V3_RULE_HASH_FILE).write_text((p4 / rule_v4.V3_RULE_HASH_FILE).read_text().replace("ANALYSIS_RULE_v3.md", "x.md"))
    with pytest.raises(xroot.DataAccessRefused, match="ANALYSIS_RULE_v3.sha256"):
        xroot.verify_freeze(p4)
    p5 = _freeze_project(tmp_path, "v3_missing")
    (p5 / rule_v4.V3_RULE_HASH_FILE).unlink()
    with pytest.raises(xroot.DataAccessRefused, match="ANALYSIS_RULE_v3.sha256 not found"):
        xroot.verify_freeze(p5)
    # the manifest line differs between the two hash files (a manifest changed after the v3 freeze)
    p6 = _freeze_project(tmp_path, "manifest")
    (p6 / rule_v4.SCENE_MANIFEST).write_bytes(b"changed manifest\n")
    v4 = _hash_lines(p6, rule_v4.RULE_HASHED_FILES, rule_v4.FREEZE_UTC)
    (p6 / rule_v4.RULE_HASH_FILE).write_text("\n".join(v4) + "\n", encoding="utf-8")
    with pytest.raises(xroot.DataAccessRefused):
        xroot.verify_freeze(p6)


def _gate_project(tmp_path, name="gp"):
    """A synthetic project that passes verify_freeze (both hash files) and holds the sources of
    _SYNTH_SOURCES (mtime t0), with an empty logs folder: the gate's project root in the open_gate tests."""
    proj = _freeze_project(tmp_path, name)
    for rel, text in _SYNTH_SOURCES.items():
        p = proj / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    t0 = 1_700_000_000
    for p in proj.rglob("*.py"):
        os.utime(p, (t0, t0))
    (proj / "logs").mkdir()
    return proj, t0


@pytest.mark.s15(19)
def test_s15_19_e_open_gate_accepts_only_the_standard_report_path(tmp_path, monkeypatch, spy):
    """Author decision Q4 of 8 Dec 2026: open_gate refuses any report that does not resolve to
    <project>/logs/x_synthetic_tests.xml (<project> = the gate's project root, xroot.PROJECT read at call
    time), before the report is read; junit_status still checks a report anywhere. A complete synthetic
    report elsewhere (another name in logs/, the same name in another folder, the same last two parts
    logs/x_synthetic_tests.xml under another project folder, a link at the standard path to a complete
    report elsewhere) cannot open the gate, for either purpose; at the standard path it can. The pytest guard is
    switched off for these calls by renaming the variable it reads, and the gate root is a temporary
    folder; the synthetic project stands in for the real one through xroot.PROJECT."""
    proj, t0 = _gate_project(tmp_path)
    std = proj / "logs" / "x_synthetic_tests.xml"
    (proj / "logs" / "sub").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "other_proj" / "logs").mkdir(parents=True)  # the right last two parts, the wrong project
    others = [proj / "logs" / "other.xml", proj / "x_synthetic_tests.xml",
              proj / "logs" / "sub" / "x_synthetic_tests.xml", tmp_path / "elsewhere" / "x_synthetic_tests.xml",
              tmp_path / "other_proj" / "logs" / "x_synthetic_tests.xml"]
    real_status = xroot.junit_status
    for p in others:
        _report(p, GOOD, t0 + 10)
        assert real_status(p, proj, REQ, S15)["ok"], p  # each one is complete for the checker
    assert xroot.standard_report(proj) == std and xroot.standard_report() == xroot.JUNIT_REPORT
    monkeypatch.setattr(xroot, "PROJECT", proj)
    monkeypatch.setattr(xroot, "PYTEST_ENV", "X_ROOT_TEST_NO_SUCH_VARIABLE")
    read = []

    def status(report, project=None, *a, **k):  # the synthetic project's required files and s15 mapping
        read.append(Path(report))
        return real_status(report, proj if project is None else project, REQ, S15)

    monkeypatch.setattr(xroot, "junit_status", status)
    root = tmp_path / "gate_root"
    for p in others:
        for purpose in ("read", "hash"):
            with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
                xroot.open_gate(root, purpose=purpose, report=p)
    for real in (xroot.REAL_LISTS_DIR, xroot.REAL_DATA_ROOT):  # refused string-only, before any file-system call
        with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
            xroot.open_gate(root, purpose="read", report=real / "logs" / "x_synthetic_tests.xml")
    assert spy == []
    std.symlink_to(others[0])  # a link at the standard path does not resolve to it
    with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
        xroot.open_gate(root, purpose="read")
    assert read == []  # refused before any report was read
    std.unlink()
    with pytest.raises(xroot.DataAccessRefused, match="JUnit report missing"):
        xroot.open_gate(root, purpose="read")
    _report(std, GOOD, t0 + 10)
    for kw in (dict(), dict(report=std), dict(report=proj / "logs" / "sub" / ".." / "x_synthetic_tests.xml")):
        g = xroot.open_gate(root, purpose="read", **kw)
        assert g.real and g.root == root and g.purpose == "read" and Path(g.record["junit_report"]) == std, kw
    monkeypatch.chdir(proj)
    assert xroot.open_gate(root, purpose="read", report=Path("logs") / "x_synthetic_tests.xml").real
    assert read == [std] * 5  # the missing report, three spellings and the relative one: always the standard path
    assert xroot.open_gate(root, purpose="hash").purpose == "hash" and read == [std] * 5  # hash reads no report
    os.utime(proj / "scripts" / "b.py", (t0 + 20, t0 + 20))  # the standard report is older than a source
    with pytest.raises(xroot.DataAccessRefused, match="not newer"):
        xroot.open_gate(root, purpose="read")
    # the standard report stays complete: another project's report of the same name still cannot open the gate
    os.utime(std, (t0 + 30, t0 + 30))
    assert xroot.open_gate(root, purpose="read").real
    for purpose in ("read", "hash"):
        with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
            xroot.open_gate(root, purpose=purpose, report=others[-1])


@pytest.mark.s15(19)
def test_s15_19_e_open_gate_resolves_a_project_root_reached_through_a_link(tmp_path, monkeypatch, spy):
    """Q4 (mutation review S6): both sides of the comparison are resolved, so with xroot.PROJECT spelled
    through a symbolic link to the synthetic project the standard report (given or by default, through the
    link or not) opens the gate, and a report elsewhere is still refused."""
    proj, t0 = _gate_project(tmp_path)
    std = proj / "logs" / "x_synthetic_tests.xml"
    _report(std, GOOD, t0 + 10)
    link = tmp_path / "link_to_proj"
    link.symlink_to(proj)
    monkeypatch.setattr(xroot, "PROJECT", link)
    monkeypatch.setattr(xroot, "PYTEST_ENV", "X_ROOT_TEST_NO_SUCH_VARIABLE")
    real_status = xroot.junit_status
    monkeypatch.setattr(xroot, "junit_status",
                        lambda report, project=None, *a, **k: real_status(report, proj, REQ, S15))
    root = tmp_path / "gate_root"
    for kw in (dict(), dict(report=std), dict(report=link / "logs" / "x_synthetic_tests.xml")):
        assert xroot.open_gate(root, purpose="read", **kw).real, kw
    other = tmp_path / "other.xml"
    _report(other, GOOD, t0 + 10)
    with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
        xroot.open_gate(root, purpose="read", report=other)
    assert spy == []


@pytest.mark.s15(19)
def test_s15_19_g_real_project_hashes_verify_like_x_draw():
    """The frozen rule files and the scene manifest (no data file is listed or read): the version 4.0 hash
    file verifies like x_draw's check, and the version 3.0 record still verifies."""
    import x_draw

    ours = xroot.verify_rule_hashes(xroot.PROJECT)
    theirs = x_draw.verify_rule_hashes(x_draw.PROJECT)
    assert ours["files"] == theirs["files"] and ours["hash_file_sha256"] == theirs["hash_file_sha256"]
    assert ours["hash_file"] == rule_v4.RULE_HASH_FILE
    assert set(ours["files"]) == set(rule_v4.RULE_HASHED_FILES) and ours["frozen_at_utc"] == rule_v4.FREEZE_UTC
    v3 = xroot.verify_rule_hashes(xroot.PROJECT, rule_v3.RULE_HASH_FILE, rule_v3.RULE_HASHED_FILES)
    assert v3["frozen_at_utc"] == rule_v3.FREEZE_UTC and set(v3["files"]) == set(rule_v3.RULE_HASHED_FILES)
    fz = xroot.verify_freeze(xroot.PROJECT)
    assert fz["v3_record"]["hash_file_sha256"] == v3["hash_file_sha256"]
    assert fz["files"][rule_v4.SCENE_MANIFEST] == v3["files"][rule_v3.SCENE_MANIFEST]


# ------------------------------------------------------------------ (h) source scan


@pytest.mark.s15(19)
def test_s15_19_h_only_xroot_names_the_real_folders():
    pat = re.compile(r"xview3_lists|data/xview3|[\"']data[\"']\s*[/,]\s*[\"']xview3[\"']")
    src = xroot.PROJECT / "src" / "sarscreen"
    files = sorted(src.glob("*.py")) + sorted((xroot.PROJECT / "scripts").glob("*.py"))
    offenders = [p.relative_to(xroot.PROJECT).as_posix() for p in files
                 if p != src / "xroot.py" and pat.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    assert pat.search((src / "xroot.py").read_text(encoding="utf-8"))
    for p in sorted((xroot.PROJECT / "scripts").glob("x_*.py")):
        text = p.read_text(encoding="utf-8")
        if "--root" in text:
            assert "data_root(" in text, f"{p.name}: --root must default to xroot.data_root(None) at call time"
