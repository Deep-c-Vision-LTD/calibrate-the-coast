"""Tests of sarscreen.xguard, the s0.3 guard of phase 2 (code round R4b of xview3_dev/PHASE2_PLAN.md, P2-04).

Rule section 0.3, DEVIATIONS.md entry 2, question QA1 of DEC20, DEC22 items 5 to 8, 12 and 13, DEC23. The guard opens
here only on synthetic projects under tmp_path: stand-in frozen files with their hash files, a manifest of four
public and three validation scenes with its draw record, stub outcome scripts and test files, a synthetic gate report,
small sealed T caches, synthetic logs in the temporary log folder of tests/conftest.py, and a synthetic gate. The base
world meets every condition; each single fault gives exactly its named problems, for the checker and for an opening,
which then writes nothing. On the real code tree only _script_pairs runs (code files only).
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest

import x_cachelist
import x_download
import x_draw
import x_g0x
import x_holds
import x_tcachelist as tc
from _xstandin import run_child
from sarscreen import xexit, xg0x, xguard, xp2run, xphase2, xroot, xrun
from test_x_g0x_binding import _block, _set_modes
from test_xp2run import SEP, _all_imports, _no_file_calls

SRC_FILE = xroot.PROJECT / "src" / "sarscreen" / "xguard.py"
PUB = [f"p{i}" for i in range(4)]
VAL = [f"v{i}" for i in range(3)]
PRODUCER = "src/sarscreen/xcfar.py"  # a stand-in producer of the synthetic project
LABEL_TOOL = "src/sarscreen/xlabels.py"  # one that DEC23 item 10 lets change after the seal
NO_VARIABLE = "X_GUARD_TEST_NO_SUCH_VARIABLE"
ENV = {"python": "3.12", "power": {"powermode": "2"}}
# the times of the base world, in order
SOURCES, REPORT = "2026-01-01T00:00:00Z", "2026-01-01T06:00:00Z"
VERIFIED, SEALED = "2026-01-02T00:00:00Z", "2026-01-02T00:05:00Z"
READ, LABELS = "2026-01-03T00:00:00Z", "2026-01-03T00:10:00Z"
RASTER, RASTER_EVENT = "2026-01-04T00:00:00Z", "2026-01-04T00:30:00Z"
ENTRY37, APPROVED, AFTER = "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", "2026-01-07T00:00:00Z"
_SEALED_ROOTS: list = []


@pytest.fixture(autouse=True)
def _write_bits_back():
    """The sealed caches are read-only; their write bits are given back after each test."""
    yield
    while _SEALED_ROOTS:
        top = _SEALED_ROOTS.pop()
        if top.exists():
            _set_modes(top, 0o644, 0o755)


# ------------------------------------------------------------------ the synthetic world


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path, text: str, utc: str = SOURCES) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return _touch(path, utc)


def _touch(path: Path, utc: str, fraction: float = 0.0) -> Path:
    t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() + fraction
    os.utime(path, (t, t))
    return path


def _keeping_mtime(path: Path, text: str) -> None:
    st = path.stat()
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def _freeze(proj: Path, draw_sha=None) -> None:
    """Both hash files over the stand-in frozen files, the version 4.0 one with the comment lines of the freeze."""
    def lines(names):
        return [f"{_sha(proj / n)}  {n}" for n in names]
    _write(proj / x_draw.V3_HASH_FILE, "\n".join(["# synthetic"] + lines(x_draw.V3_REQUIRED_LISTED)) + "\n")
    head = [f"# {x_draw.V3_HASH_FILE} (unchanged): {_sha(proj / x_draw.V3_HASH_FILE)}"]
    if draw_sha:
        head.append(f"# {x_draw.DRAW_RECORD_REL} (synthetic): {draw_sha}")
    _write(proj / x_draw.HASH_FILE, "\n".join(head + lines(x_draw.REQUIRED_LISTED)) + "\n")


def _report(proj: Path, utc: str = REPORT, *, fail=None, leave_out=None, note="one") -> str:
    """The synthetic gate report: one test case per stub test file; returns its SHA-256."""
    files = sorted(p.stem for p in (proj / "tests").glob("test_*.py") if p.stem != leave_out)
    suite = ET.Element("testsuite", name=note, tests=str(len(files)), failures=str(int(fail is not None)), errors="0",
                       skipped="0")
    props = ET.SubElement(suite, "properties")
    for k, v in ((xroot.COLLECTED_PROPERTY, len(files)), (xroot.DESELECTED_PROPERTY, 0)):
        ET.SubElement(props, "property", name=k, value=str(v))
    for stem in files:
        case = ET.SubElement(suite, "testcase", classname=f"tests.{stem}", name="test_stub")
        if stem == fail:
            ET.SubElement(case, "failure", message="synthetic")
    path = xroot.standard_report(proj)
    ET.ElementTree(suite).write(path, encoding="utf-8")
    _touch(path, utc)
    return _sha(path)


def _scene_record(split: str, cx3: bool) -> dict:
    return {"split": split, "checked_utc": SOURCES, "line": {"stop": False}, "note": "", "results": [
        xg0x.G0XResult(6, True, "none").to_dict(),
        xg0x.G0XResult(7, not cx3, "C-X3" if cx3 else "none").to_dict(),
        xg0x.G0XResult(8, None, "log", {"counts": {"n_valid": 10}}).to_dict()]}


def _label_results() -> list:
    return [xg0x.G0XResult(10, True, "none").to_dict(), xg0x.G0XResult(11, None, "log").to_dict(),
            xg0x.G0XResult(12, True, "none", check="label_join").to_dict(),
            xg0x.G0XResult(12, None, "log").to_dict(), xg0x.G0XResult(13, True, "none").to_dict(),
            xg0x.G0XResult(14, None, "log").to_dict()]


def _item9(name: str, *, passed=True, sha="5" * 64) -> dict:
    res = xg0x.G0XResult(9, passed, "none" if passed else "stop", {"file": name, "sha256": sha, "sha1": "4" * 40})
    return dict(res.to_dict(), checked_utc=SOURCES)


def _lines(path: Path, *records) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _raster(scenes, utc=RASTER, event_utc=RASTER_EVENT, ok=True) -> dict:
    return {"kind": "t_raster_check", "utc": event_utc, "all_ok": ok,
            "scenes": [{"scene": s, "ok": ok, "utc": utc, "decode_seconds": 1.0, "differences": []} for s in scenes]}


@dataclasses.dataclass
class World:
    proj: Path
    root: Path
    gate: xroot.Gate
    log: xp2run.Phase2Log
    order: list  # the public order
    t: list
    d: list
    k: int = 0

    def problems(self, approved=APPROVED, flag=True) -> list:
        return xguard.guard_problems(self.proj, self.log, gate=self.gate, table1_code_complete=flag, approved=approved)

    def open(self, approved=APPROVED, flag=True, environment=ENV):
        return xguard.open_outcome_gate(self.proj, self.log, gate=self.gate, table1_code_complete=flag,
                                        approved=approved, environment=environment)

    def token(self):
        return xguard.current_token(self.proj, self.log, gate=self.gate)

    def facts(self):
        return xguard.guard_facts(self.proj, self.log, gate=self.gate)

    def edit(self, fn, section="g0x", split="public") -> None:
        x_g0x.update_log(x_holds.default_log(split), fn, section=section)

    def event(self, rec: dict) -> None:
        self.edit(lambda sec: sec["events"].append(rec), "phase2")

    def labels(self, **fields) -> None:
        self.edit(lambda sec: sec["labels"]["public"].update(fields))

    def data(self) -> dict:
        return json.loads(self.log.path.read_text(encoding="utf-8"))

    def cache(self, kind="sea") -> Path:
        return self.proj.joinpath(*tc.t_cache_path(self.t[0], kind, self.k).split("/"))


def _seal(w: World, *, before=None, stage=tc.SEAL_STAGE, sealed=True, rerun=None, v_fields=None, ro_fields=None,
          at=(VERIFIED, SEALED)) -> None:
    """The T caches of generation w.k with their phase2 records, the verification, and the seal (read-only files).
    ``before`` edits the records before they are hashed; ``at``: the times of the verification and the seal."""
    files = [tc.t_cache_path(s, kind, w.k) for s in w.t for kind in tc.STAGE_KINDS[tc.SEAL_STAGE]]
    files += [tc.d_cells_path(s, kind, w.k) for s in w.d for kind in tc.D_CELL_KINDS]
    for rel in files:
        _write(w.proj / rel, rel)

    def fn(sec):
        ev = sec.setdefault("events", [])
        sec["t_sets"] = {"kind": "t_sets", "T_order": w.t, "T_size": len(w.t), "T_end": "complete", "D": w.d}
        sec["locations"] = {"kind": "locations", "n_locations": 5}
        sec[tc.gen_key("pass_t", w.k)] = {s: {"kind": "pass_t_scene", "cx3": s == w.t[1]} for s in w.t}
        sec[tc.gen_key("t_item8_completion", w.k)] = {s: {"kind": "t_item8_completion", "passed": True} for s in w.t}
        sec[tc.gen_key("d_cells", w.k)] = {s: {"kind": "d_cells_scene"} for s in w.d}
        for group in ("scls_t", "det_t", "sdet_t"):
            sec[tc.gen_key(group, w.k)] = {s: {"kind": f"{group}_scene"} for s in w.t}
        if before:
            before(sec)
        if rerun is not None:
            ev.append({"kind": "t_rerun", "utc": at[0], "generation": rerun})
        block = _block(w.proj, sec, {"t_order": w.t, "d_order": w.d, "generation": w.k})
        ev.append({"kind": "t_verification", "utc": at[0], "stage": stage, "ok": True, "n_problems": 0,
                   "generation": w.k, "gate_report_sha256": "a" * 64, "cache_hashes": block, **(v_fields or {})})
        if sealed:
            ev.append({"kind": "t_read_only", "utc": at[1], "generation": w.k,
                       "verification": {"index": len(ev) - 1, "utc": at[0], "gate_report_sha256": "a" * 64},
                       "files": {n: {"sha256": h} for n, h in block["files"].items()},
                       "producer_hashes": {m: _sha(w.proj / m) for m in (PRODUCER, LABEL_TOOL)},
                       "deviations_last_entry": 36,
                       **(ro_fields or {})})

    w.edit(fn, "phase2")
    for rel in (tc.t_root_rel(w.k), tc.dcells_root_rel(w.k)):
        _SEALED_ROOTS.append(w.proj / rel)
        _set_modes(w.proj / rel, 0o444, 0o555)


def _tool(proj) -> dict:
    """The label_tool_hashes of a labels record made now."""
    return {m: _sha(proj / m) for m in xguard.LABEL_TOOL_FILES}


def build(tmp_path, mp, *, k: int = 0, **seal) -> World:
    """The world that meets every condition."""
    proj, root = tmp_path / "proj", tmp_path / "data"
    # the code: stub scripts, stub test files (those of an outcome script import it) and two producers
    for script, tests in xguard.OUTCOME_TEST_FILES.items():
        _write(proj / script, "X = 1\n")
        for t in tests:
            _write(proj / t, f"import {Path(script).stem}\n\n\ndef test_stub():\n    pass\n")
    for t in xguard.PLANNED_TEST_FILES:
        if not (proj / t).exists():
            _write(proj / t, "def test_stub():\n    pass\n")
    for m in (PRODUCER, *xguard.LABEL_TOOL_FILES):
        _write(proj / m, "Y = 1\n")
    for name in ("conftest.py", "pytest.ini"):
        _write(proj / name, f"# stand-in of {name}\n")
    # the freeze, the manifest and the draw record
    for name in {*x_draw.REQUIRED_LISTED, *x_draw.V3_REQUIRED_LISTED} - {x_draw.MANIFEST_REL}:
        _write(proj / name, f"stand-in of {name}\n")
    sha1 = {s: hashlib.sha1(s.encode()).hexdigest() for s in PUB + VAL}
    split_of = {**{s: "public" for s in PUB}, **{s: "validation" for s in VAL}}
    manifest = {"scenes": [{"split": split_of[s], "scene_id": s, "sha1": sha1[s]} for s in PUB + VAL]}
    _write(proj / x_draw.MANIFEST_REL, json.dumps(manifest))
    _freeze(proj)
    sizes = {"d_size": 2, "t_size": 3, "timing_size": 1, "expected_counts": None}
    draw = {"rule_check": x_draw.verify_rule_hashes(proj, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED),
            "manifest_sha256": _sha(proj / x_draw.MANIFEST_REL), **x_draw.draw(manifest, **sizes)}
    _freeze(proj, _sha(_write(proj / x_draw.DRAW_RECORD_REL, json.dumps(draw))))
    _write(proj / "DEVIATIONS.md", "# Deviations\n\n**36. Labels run**\n\n**37. The guard**\n")
    _touch(proj / "DEVIATIONS.md", ENTRY37, 0.7)
    _report(proj)
    mp.setattr(x_download, "DRAW_PARAMS", sizes)
    mp.setattr(x_g0x, "T_SIZE", 3)
    mp.setattr(x_g0x, "T_MIN", 2)
    mp.setattr(xroot, "REQUIRED_TEST_FILES", tuple(xguard.PLANNED_TEST_FILES))
    real_status = xroot.junit_status
    mp.setattr(xroot, "junit_status", lambda report, project, *, required: real_status(  # no section 15 markers
        report, project, required, {}, {}))
    # the downloader logs: T is the first three public scenes, all passed
    order, d = x_g0x.split_order(manifest, "public"), x_g0x.split_order(manifest, "validation")[:2]
    t = order[:3]
    root.mkdir()
    _lines(root / x_download.LOG_NAME, *[{"status": "accepted", "scene": s, "split": split_of[s], "sha1": sha1[s],
                                          "started_utc": SOURCES, "accepted_utc": SOURCES} for s in t + d])
    _lines(root / x_download.G0X_LOG_NAME, *[{"scene": s, "split": split_of[s], "failed_items": [], "stop": False}
                                             for s in t + d])
    w = World(proj, root, xroot.synthetic_gate(root), xp2run.Phase2Log(), order, t, d, k)
    # the logs
    x_g0x.update_log(x_holds.default_log("validation"), lambda sec: sec.update(
        labels={"validation": {"results": _label_results()}}))
    x_g0x.update_log(x_holds.default_log("validation"), lambda sec: sec.update(d_sets={"kind": "d_sets", "D": d}),
                     section="phase1")
    _seal(w, **seal)
    index = len(w.data()["phase2"]["events"]) - 1
    w.event(_raster(t))
    read = {"kind": "label_read", "utc": READ, "t_read_only_index": index, "t_read_only_utc": SEALED,
            "gate_report_sha256": "a" * 64}

    def g0x(sec):
        sec["scenes"] = {s: _scene_record("public", s == t[1]) for s in t}
        sec["files"] = {"label/public": [_item9("public.csv")], "shoreline/public": [_item9("shore.tar.gz")]}
        sec["label_reads"] = {"public": [read]}
        sec["labels"] = {"public": {"checked_utc": LABELS, "accepted": t, "label_file": "public.csv",
                                    "label_file_sha256": "5" * 64, "results": _label_results(),
                                    "t_read_only_index": index, "label_read_index": 0,
                                    "deviations_last_entry": 36, "label_tool_hashes": _tool(proj)}}

    w.edit(g0x)
    return w


def _names(problems) -> set:
    return {p.name for p in problems}


@pytest.fixture
def w(tmp_path, monkeypatch) -> World:
    return build(tmp_path, monkeypatch)


@pytest.fixture
def outside(monkeypatch) -> None:
    """open_outcome_gate and current_token as outside pytest: xguard's own variable renamed, every other rail on."""
    monkeypatch.setattr(xguard, "PYTEST_ENV", NO_VARIABLE)


# ------------------------------------------------------------------ the constants and the real tree


def test_the_outcome_constants_are_those_of_plan_section_10():
    assert xguard.OUTCOME_SCRIPTS == ("scripts/x_tlabels.py", "scripts/x_calib.py", "scripts/x_table1.py",
                                      "scripts/x_timing.py", "scripts/x_secondary.py", "scripts/x_report.py")
    stems = {"x_tlabels": "x_tlabels_script xp2labels", "x_calib": "x_calib_script xp2calib xgates",
             "x_table1": "x_table1_script xp2table", "x_timing": "x_timing_script xtiming xsession",
             "x_secondary": "x_secondary_script xp2secondary", "x_report": "x_report_script xp2report phase2_rehearsal"}
    assert dict(xguard.OUTCOME_TEST_FILES) == {
        f"scripts/{s}.py": tuple(f"tests/test_{t}.py" for t in names.split()) for s, names in stems.items()}
    others = ("xguard xp2cache xphase2 x_phase2_script xp2infer x_phase2_infer "  # R4 and R5
              "xp2run x_tcachelist x_g0x_binding "  # DEC22 item 15 (d)
              "x_tcheck_script")  # DEC33 item 2
    assert list(xguard.PLANNED_TEST_FILES) == sorted(
        f"tests/test_{t}.py" for names in [*stems.values(), others] for t in names.split())
    assert len(xguard.PLANNED_TEST_FILES) == 25 and xguard.GUARD_ENTRY == 37
    assert set(xroot.PHASE2_TEST_FILES) == set(xguard.PLANNED_TEST_FILES)  # every planned file is required since R8b
    assert xguard.LABEL_TOOL_FILES == xphase2.LABEL_TOOL_FILES  # a copy: xguard imports no cache producer
    assert "src/sarscreen/xguard.py" not in xp2run.P2_PRODUCERS


def test_the_real_tree_has_every_outcome_script_and_its_tests():
    """The state after R8b (read-only, code files only): the six outcome scripts and their test files exist, and one
    test file of each names it, so this part of condition (3) holds on the project."""
    assert xguard._script_pairs(xroot.PROJECT) == []
    assert all((xroot.PROJECT / s).is_file() for s in xguard.OUTCOME_SCRIPTS)


def test_the_times_are_those_of_xexit():
    """C12: copies, since the phase-1 driver and x_report import xexit, xguard does not."""
    for text in ("2026-01-01T00:00:00Z", "2026-02-30T00:00:00Z", "2026-01-01T00:00:00", "2026-01-01T00:00:00+00:00",
                 "2026-01-01 00:00:00Z", "2026-01-01T00:00:00.5Z", "2026-01-01T00:00:60Z", " 2026-01-01T00:00:00Z", "",
                 "2026-01-01T00:00:00Z\n", None, 3, b"2026-01-01T00:00:00Z"):
        results = []
        for mod in (xexit, xguard):
            try:
                results.append(mod.parse_utc(text))
            except ValueError as e:
                results.append(("refused", str(e)))
        assert results[0] == results[1], text
    a, b, c = xexit.utc_now(), xguard.utc_now(), xexit.utc_now()
    assert a <= b <= c and xguard.parse_utc(b) == b


# ------------------------------------------------------------------ every condition, met and broken


def test_the_complete_world_has_no_problem(w):
    assert w.problems() == []
    st = w.facts().state
    assert st == xguard.TState(w.t, "complete", w.d, 0, [], [], 1, True, True)


def test_a_sealed_generation_1_has_no_problem(tmp_path, monkeypatch):
    w = build(tmp_path, monkeypatch, k=1, rerun=1)
    assert w.problems() == [] and w.facts().state.generation == 1


def _drop_line(path: Path, scene: str) -> None:
    lines = [x for x in path.read_text().splitlines() if json.loads(x)["scene"] != scene]
    path.write_text("\n".join(lines) + "\n")


def _result(scene_results: list, item: int, **fields) -> None:
    next(r for r in scene_results if r["item"] == item).update(fields)


def _scene_result(item: int, **fields):
    return lambda w: w.edit(lambda sec: _result(sec["scenes"][w.t[0]]["results"], item, **fields))


def _label_result(item: int, check="", **fields):
    def fn(w):
        w.edit(lambda sec: next(r for r in sec["labels"]["public"]["results"]
                                if (r["item"], r["check"]) == (item, check)).update(fields))
    return fn


def _restream(w, utc="2026-01-04T12:00:00Z"):
    line = json.loads((w.root / x_download.LOG_NAME).read_text().splitlines()[0])
    _lines(w.root / x_download.LOG_NAME, dict(line, restream=True, restream_reason="cache", accepted_utc=utc))


def _hold_scene(split):
    def fn(w):
        s = w.t[0] if split == "public" else w.d[0]
        _lines(w.root / x_download.G0X_LOG_NAME, {"scene": s, "split": split, "failed_items": [], "stop": True})
    return fn


def _hold_outside_t(w):
    """A fourth public scene, received after T was complete, whose G0-X line stops."""
    sid = w.order[3]
    line = json.loads((w.root / x_download.LOG_NAME).read_text().splitlines()[0])
    _lines(w.root / x_download.LOG_NAME, dict(line, scene=sid, sha1=hashlib.sha1(sid.encode()).hexdigest()))
    _lines(w.root / x_download.G0X_LOG_NAME, {"scene": sid, "split": "public", "failed_items": [], "stop": True})


def _hold_validation_labels(w):
    w.edit(lambda sec: _result(sec["labels"]["validation"]["results"], 13, passed=False, consequence="stop"),
           split="validation")


def _flip_byte(w, kind="sea"):
    p = w.cache(kind)
    os.chmod(p, 0o644)
    p.write_bytes(p.read_bytes() + b"x")
    os.chmod(p, 0o444)


def _remove_cache(w):
    os.chmod(w.cache().parent, 0o755)
    os.rename(w.cache(), w.proj / "elsewhere.npz")
    os.chmod(w.cache().parent, 0o555)


def _seal_again(utc):
    def fn(w):
        old = next(e for e in w.data()["phase2"]["events"] if e["kind"] == "t_read_only")
        w.event(dict(old, utc=utc))
    return fn


def _item9_again(kind, **kw):
    return lambda w: w.edit(lambda sec: sec["files"][f"{kind}/public"].append(_item9("public.csv", **kw)))


def _no_raster(w):
    w.edit(lambda sec: sec.update(events=[e for e in sec["events"] if e["kind"] != "t_raster_check"]), "phase2")


def _later_read(w):
    def fn(sec):
        reads = sec["label_reads"]["public"]
        reads += [dict(reads[0], utc=AFTER), {"kind": "label_read_ended", "utc": AFTER, "read_index": 1}]
    w.edit(fn)


def _bare_tests(w):
    for t in xguard.OUTCOME_TEST_FILES["scripts/x_table1.py"]:
        _keeping_mtime(w.proj / t, "def test_stub():\n    pass\n")


def _away(rel):
    return lambda w: os.rename(w.proj / rel, w.proj / "away.txt")


AFTER_FAULTS = {
    # condition (1)
    "freeze": ({"freeze"}, lambda w: _write(w.proj / "AMENDMENT_2.md", "edited after the freeze\n")),
    "manifest": ({"freeze"}, lambda w: _write(w.proj / x_draw.MANIFEST_REL, "{}")),
    "draw": ({"draw"}, lambda w: _write(w.proj / x_draw.DRAW_RECORD_REL, "{}")),
    "draw_missing": ({"draw"}, _away(x_draw.DRAW_RECORD_REL)),
    # condition (2)
    "report_missing": ({"gate_report"}, _away("logs/x_synthetic_tests.xml")),
    "report_failing": ({"gate_report"}, lambda w: _report(w.proj, fail="test_xguard")),
    "report_incomplete": ({"gate_report"}, lambda w: _report(w.proj, leave_out="test_xp2infer")),
    "report_not_xml": ({"gate_report"}, lambda w: _write(xroot.standard_report(w.proj), "no xml", REPORT)),
    # condition (3)
    **{f"no_{Path(s).stem}": ({"outcome_script_missing"}, _away(s)) for s in xguard.OUTCOME_SCRIPTS},
    "no_test_file": ({"outcome_tests_missing", "gate_report"}, _away("tests/test_xgates.py")),
    "uncovered": ({"outcome_script_uncovered"}, _bare_tests),
    "test_file_not_python": ({"gate_report"}, lambda w: _keeping_mtime(
        w.proj / "tests/test_xp2table.py", "def (\n")),
    "py_file_unreadable": ({"gate_report", "code_changed"}, lambda w: os.symlink(
        "nowhere", w.proj / "scripts" / "x_new.py")),
    "report_older": ({"report_stale"}, lambda w: _touch(w.proj / "scripts/x_report.py", AFTER)),
    "root_conftest_newer": ({"report_stale"}, lambda w: _touch(w.proj / "conftest.py", AFTER)),
    "pytest_ini_same_time": ({"report_stale"}, lambda w: _touch(w.proj / "pytest.ini", REPORT)),
    "root_conftest_missing": ({"report_stale"}, lambda w: os.rename(w.proj / "conftest.py", w.proj / "moved.txt")),
    "report_same_time": ({"report_stale"}, lambda w: _touch(w.proj / PRODUCER, REPORT)),
    "report_older_and_failing": ({"report_stale", "gate_report"}, lambda w: (
        _report(w.proj, fail="test_xguard"), _touch(w.proj / PRODUCER, REPORT))),
    # condition (5): the logs, T and its items
    "log_not_json": ({"t_log", "hold"}, lambda w: w.log.path.write_text("{")),
    "log_missing": ({"t_caches_unsealed", "t_incomplete", "t_items_undecided", "contingents_unlogged",
                     "shoreline_item9", "raster_check", "labels_record_missing"}, lambda w: os.rename(
                         w.log.path, w.proj / "away.json")),
    "events_not_a_list": ({"t_log", "t_caches_unsealed"}, lambda w: w.edit(lambda sec: sec.update(events={}),
                                                                           "phase2")),
    "rerun_without_generation": ({"t_log", "t_caches_unsealed"}, lambda w: w.event({"kind": "t_rerun"})),
    "labels_out_of_form": ({"t_log"}, lambda w: w.edit(lambda sec: sec.update(labels=[]))),
    "t_not_complete": ({"t_incomplete"}, lambda w: _drop_line(w.root / x_download.LOG_NAME, w.t[2])),
    "t_unchecked": ({"t_incomplete"}, lambda w: _drop_line(w.root / x_download.G0X_LOG_NAME, w.t[2])),
    "no_d_order": ({"d_order"}, lambda w: w.edit(lambda sec: sec.pop("d_sets"), "phase1", "validation")),
    "item6_stop": ({"t_items_undecided"}, _scene_result(6, passed=False, consequence="C-X1")),
    "item7_pending": ({"t_items_undecided"}, _scene_result(7, passed=None, consequence="pending")),
    "item7_stop": ({"t_items_undecided"}, _scene_result(7, passed=False, consequence="stop")),
    "item8_no_counts": ({"t_items_undecided"}, _scene_result(8, details={})),
    "no_scene_record": ({"t_items_undecided"}, lambda w: w.edit(lambda sec: sec["scenes"].pop(w.t[0]))),
    "cx3_differs": ({"contingents_unlogged"}, _scene_result(7, passed=False, consequence="C-X3")),
    "shoreline_failed": ({"shoreline_item9"}, _item9_again("shoreline", passed=False)),
    "shoreline_missing": ({"shoreline_item9"}, lambda w: w.edit(lambda sec: sec["files"].pop("shoreline/public"))),
    "no_raster_check": ({"raster_check"}, _no_raster),
    "raster_scene_left_out": ({"raster_check"}, lambda w: (_no_raster(w), w.event(_raster(w.t[:2])))),
    "raster_newest_failed": ({"raster_check"}, lambda w: w.event(_raster(w.t[2:], "2026-01-04T01:00:00Z", ok=False))),
    "raster_ok_not_true": ({"raster_check"}, lambda w: w.event(_raster(w.t[:1], "2026-01-04T01:00:00Z", ok="yes"))),
    "raster_newest_before_labels": ({"raster_check"}, lambda w: w.event(_raster(w.t[:1], LABELS))),
    "raster_out_of_form": ({"raster_check"}, lambda w: w.event({"kind": "t_raster_check", "utc": RASTER_EVENT,
                                                                "scenes": ["p1"]})),
    "raster_without_time": ({"approval_before_raster_check"}, lambda w: w.event(dict(_raster(w.t), utc="soon"))),
    "restream_pending": ({"restream_pending"}, _restream),
    # condition (5): the holds
    "phase2_stop": ({"hold", "t_caches_unsealed"}, lambda w: w.event({"kind": "stop", "utc": AFTER, "step": "x"})),
    "public_scene_stop": ({"hold"}, _hold_scene("public")),
    "public_scene_stop_outside_t": ({"hold"}, _hold_outside_t),
    "public_scene_without_line": ({"hold"}, lambda w: w.edit(lambda sec: sec["scenes"][w.t[0]].update(line=None))),
    "validation_scene_stop": ({"hold"}, _hold_scene("validation")),
    "validation_labels_stop": ({"hold"}, _hold_validation_labels),
    "validation_log_not_json": ({"hold", "d_order"}, lambda w: x_holds.default_log("validation").write_text("{")),
    # condition (5): the seal
    "cache_changed": ({"t_caches_unsealed"}, _flip_byte),
    "learned_cache_changed": ({"t_caches_unsealed"}, lambda w: _flip_byte(w, "scls")),
    "learned_record_missing": ({"t_caches_unsealed"}, lambda w: w.edit(lambda sec: sec["det_t"].pop(w.t[1]), "phase2")),
    "cache_writable": ({"t_caches_unsealed"}, lambda w: os.chmod(w.cache(), 0o644)),
    "cache_folder_writable": ({"t_caches_unsealed"}, lambda w: os.chmod(w.cache().parent, 0o755)),
    "cache_missing": ({"t_caches_unsealed"}, _remove_cache),
    "d_cells_writable": ({"t_caches_unsealed"}, lambda w: os.chmod(
        w.proj.joinpath(*tc.d_cells_path(w.d[0], "cfar_cells_160").split("/")), 0o644)),
    "record_changed": ({"t_caches_unsealed"}, lambda w: w.edit(lambda sec: sec["locations"].update(n_locations=6),
                                                               "phase2")),
    "verified_again": ({"t_caches_unsealed"}, lambda w: w.event({"kind": "t_verification", "utc": AFTER, "ok": True})),
    # condition (6)
    "no_labels_record": ({"labels_record_missing"}, lambda w: w.edit(lambda sec: sec.pop("labels"))),
    "item13_stop": ({"labels_record_stops"}, _label_result(13, passed=False, consequence="stop")),
    "join_stop": ({"labels_record_stops"}, _label_result(12, "label_join", passed=False, consequence="stop")),
    "item10_stop_alone": ({"labels_record_stops"}, lambda w: w.labels(results=[
        xg0x.G0XResult(10, False, "stop", check="columns").to_dict()])),
    "no_item13": ({"labels_items_undecided"}, lambda w: w.labels(results=[
        r for r in _label_results() if r["item"] != 13])),
    "item13_twice": ({"labels_items_undecided"}, lambda w: w.labels(results=_label_results() + _label_results()[4:5])),
    "item14_pending": ({"labels_items_undecided"}, _label_result(14, consequence="pending")),
    "results_not_a_list": ({"labels_items_undecided"}, lambda w: w.labels(results={})),
    "labels_at_the_seal": ({"labels_before_seal"}, lambda w: w.labels(checked_utc=SEALED)),
    "sealed_again_before_labels": ({"labels_not_bound"}, _seal_again("2026-01-02T12:00:00Z")),
    "sealed_again_after_labels": ({"labels_not_bound", "labels_before_seal"}, _seal_again("2026-01-04T12:00:00Z")),
    "labels_of_another_file": ({"labels_not_bound"}, lambda w: w.labels(label_file_sha256="6" * 64)),
    "labels_of_another_name": ({"labels_not_bound"}, lambda w: w.labels(label_file="other.csv")),
    "labels_without_hash": ({"labels_not_bound"}, lambda w: (
        w.labels(label_file_sha256=None), _item9_again("label", sha=None)(w))),
    "label_file_hashed_again": ({"labels_not_bound"}, _item9_again("label", sha="6" * 64)),
    "label_file_failed_again": ({"labels_not_bound"}, _item9_again("label", passed=False)),
    "labels_of_another_t": ({"labels_not_bound"}, lambda w: w.labels(accepted=w.t[:2])),
    "labels_of_another_seal": ({"labels_not_bound"}, lambda w: w.labels(t_read_only_index=0)),
    "read_after_the_record": ({"labels_read_open"}, _later_read),
    "reads_out_of_form": ({"labels_read_open"}, lambda w: w.edit(lambda sec: sec.update(label_reads=[]))),
    "record_without_its_read": ({"labels_read_open"}, lambda w: w.labels(label_read_index=None)),
    "label_parser_changed_since": ({"labels_tool_changed"}, lambda w: _keeping_mtime(w.proj / LABEL_TOOL, "Y = 2\n")),
    "label_checks_changed_since": ({"labels_tool_changed"}, lambda w: _keeping_mtime(
        w.proj / "src/sarscreen/xg0x.py", "Y = 2\n")),
    "labels_of_another_tool": ({"labels_tool_changed"}, lambda w: w.labels(
        label_tool_hashes=dict(_tool(w.proj), **{LABEL_TOOL: "7" * 64}))),
    "labels_without_their_tool": ({"labels_tool_changed"}, lambda w: w.labels(label_tool_hashes=None)),
    "labels_with_half_their_tool": ({"labels_tool_changed"}, lambda w: w.labels(
        label_tool_hashes={LABEL_TOOL: _sha(w.proj / LABEL_TOOL)})),
    "label_tool_gone": ({"labels_tool_changed"}, _away(LABEL_TOOL)),
    "label_tool_unreadable": ({"labels_tool_changed", "code_changed", "t_caches_unsealed"}, lambda w: os.chmod(
        w.proj / LABEL_TOOL, 0)),
    # condition (8)
    "no_entry37": ({"entry37_missing"}, lambda w: _write(w.proj / "DEVIATIONS.md", "**36. Labels run**\n")),
    "no_entries": ({"entry37_missing"}, lambda w: _write(w.proj / "DEVIATIONS.md", "# Deviations\n")),
    "no_deviations": ({"entry37_missing"}, _away("DEVIATIONS.md")),
    "deviations_changed_at_the_approval": ({"approval_before_entry37"},
                                           lambda w: _touch(w.proj / "DEVIATIONS.md", APPROVED, 0.7)),
    "report_at_the_approval": ({"approval_before_report"}, lambda w: _report(w.proj, APPROVED)),
    "raster_at_the_approval": ({"approval_before_raster_check"}, lambda w: w.event(_raster(w.t, event_utc=APPROVED))),
    "entry37_is_the_one_of_a_fix": ({"entry37_missing"}, lambda w: w.labels(deviations_last_entry=37)),
    "a_later_entry_below_37": ({"entry37_missing"}, lambda w: (
        _write(w.proj / "DEVIATIONS.md", "**35. Labels run**\n\n**36. Another one**\n"),
        w.labels(deviations_last_entry=35))),
    "labels_without_a_last_entry": ({"entry37_missing"}, lambda w: w.labels(deviations_last_entry=None)),
    "labels_last_entry_no_number": ({"entry37_missing"}, lambda w: w.labels(deviations_last_entry="36")),
    # caches of superseded code (DEC22 item 3, DEC23 item 10)
    "producer_changed": ({"t_caches_stale"}, lambda w: _keeping_mtime(w.proj / PRODUCER, "Y = 2\n")),
    "producer_gone": ({"t_caches_stale"}, _away(PRODUCER)),
    "producer_and_label_tool_changed": ({"t_caches_stale", "labels_tool_changed"}, lambda w: [
        _keeping_mtime(w.proj / m, "Y = 2\n") for m in (PRODUCER, LABEL_TOOL)]),
    # an opening of this gate report
    "already_open": ({"already_open"}, lambda w: w.edit(lambda sec: sec.update(
        guard_open={_sha(xroot.standard_report(w.proj)): {"kind": "guard_open"}}), "phase2")),
    "openings_out_of_form": ({"already_open"}, lambda w: w.edit(lambda sec: sec.update(guard_open=[]), "phase2")),
}


def _set(record, **fields):
    return lambda sec: sec[record].update(fields)


BEFORE_FAULTS = {  # records under the seal: the fault is made before the caches are verified and sealed
    "no_t_sets": ({"t_incomplete", "contingents_unlogged", "t_caches_unsealed"}, {"before": lambda s: s.pop("t_sets")}),
    "t_sets_of_another_t": ({"t_incomplete"}, {"before": _set("t_sets", T_order=["p9"])}),
    "t_sets_of_another_d": ({"t_incomplete"}, {"before": _set("t_sets", D=["v9"])}),
    "t_sets_without_end": ({"contingents_unlogged"}, {"before": _set("t_sets", T_end=None)}),
    "cx3_not_logged": ({"contingents_unlogged"}, {"before": lambda s: [r.pop("cx3") for r in s["pass_t"].values()]}),
    "item8_not_completed": ({"t_items_undecided"}, {"before": lambda s: s["t_item8_completion"].update(
        {next(iter(s["t_item8_completion"])): {"passed": False}})}),
    "verified_at_t_pass": ({"t_caches_unsealed"}, {"stage": "t-pass"}),
    "verification_failed": ({"t_caches_unsealed"}, {"v_fields": {"ok": False}}),
    "not_sealed": ({"t_caches_unsealed"}, {"sealed": False}),
    "seal_without_producers": ({"t_caches_unsealed"}, {"ro_fields": {"producer_hashes": {}}}),
    "seal_without_time": ({"t_caches_unsealed", "labels_before_seal", "approval_before_seal"}, {"ro_fields": {
        "utc": "once"}}),
    "generation_1_without_rerun": ({"t_caches_unsealed", "t_items_undecided", "contingents_unlogged"}, {"k": 1}),
    "generation_0_after_rerun": ({"t_caches_unsealed", "t_items_undecided", "contingents_unlogged"}, {"rerun": 1}),
}
FAULTS = {**{k: (names, {}, fn) for k, (names, fn) in AFTER_FAULTS.items()},
          **{k: (names, kw, None) for k, (names, kw) in BEFORE_FAULTS.items()}}


@pytest.mark.parametrize("fault", FAULTS)
def test_each_broken_condition_is_named_and_nothing_opens(tmp_path, monkeypatch, outside, fault):
    """One fault in the complete world gives exactly its named problems, with their QA1 conditions and details safe
    for a record; an opening is refused with the same ones and leaves the log as it was, byte for byte."""
    names, kw, after = FAULTS[fault]
    w = build(tmp_path, monkeypatch, **kw)
    if after:
        after(w)
    raw = w.log.path.read_bytes() if w.log.path.exists() else None
    problems = w.problems()
    assert _names(problems) == names, problems
    assert all(p.condition == xguard.PROBLEMS[p.name] and p.detail for p in problems)
    xrun.make_record("stop", message="; ".join(p.detail for p in problems))  # rail 8
    with pytest.raises(xguard.GuardRefused) as e:
        w.open()
    assert e.value.problems == problems
    assert (w.log.path.read_bytes() if w.log.path.exists() else None) == raw


@pytest.mark.parametrize("text, covers", [
    ("import x_table1\n", True), ("from x_table1 import main\n", True), ("def f():\n    import x_table1 as m\n", True),
    ("SCRIPT = 'scripts/x_table1.py'\n", True), ("# import x_table1, scripts/x_table1.py\n", False),
    ("import x_table10\nfrom x_table import x_table1\n", False), ("SCRIPT = 'x_table1'\n", False)])
def test_a_script_is_covered_by_a_test_file_that_imports_or_names_it(w, text, covers):
    first, second = xguard.OUTCOME_TEST_FILES["scripts/x_table1.py"]
    _write(w.proj / first, "X = 1\n")
    _write(w.proj / second, text)
    problems = xguard._named(xguard._script_pairs(w.proj))
    assert _names(problems) == (set() if covers else {"outcome_script_uncovered"})
    assert covers or "scripts/x_table1.py" in problems[0].detail


def test_pins_and_the_required_list_are_read_at_call_time(w, monkeypatch):
    def differ():
        raise xrun.PinMismatch("numpy differs")

    with monkeypatch.context() as mp:
        mp.setattr(xrun, "check_pins", differ)
        assert _names(w.problems()) == {"pins"}
    seen = []
    status = xroot.junit_status
    monkeypatch.setattr(xroot, "junit_status", lambda *a, required: seen.append(required) or status(
        *a, required=required))
    short = tuple(f for f in xguard.PLANNED_TEST_FILES if f != "tests/test_xp2infer.py")
    monkeypatch.setattr(xroot, "REQUIRED_TEST_FILES", short)
    problems = w.problems()
    assert _names(problems) == {"phase2_tests_not_required"} and "tests/test_xp2infer.py" in problems[0].detail
    assert seen == [short]
    monkeypatch.setattr(xroot, "REQUIRED_TEST_FILES", tuple(xguard.PLANNED_TEST_FILES))
    monkeypatch.setattr(xroot, "junit_status", lambda *a, required: dict(status(*a, required=required), ok=False))
    assert _names(w.problems()) == {"gate_report"}  # not ok is enough, also without a named problem


@pytest.mark.parametrize("flag", [False, None, 1, "yes"])
def test_the_table1_flag_must_be_given(w, outside, flag):
    assert _names(w.problems(flag=flag)) == {"table1_flag"}
    with pytest.raises(xguard.GuardRefused, match="table1_flag"):
        w.open(flag=flag)


@pytest.mark.parametrize("approved, names", [
    (None, {"approval_missing"}), ("2026-01-06", {"approval_missing"}), ("2026-01-06T00:00:00", {"approval_missing"}),
    ("2026-02-30T00:00:00Z", {"approval_missing"}), (1, {"approval_missing"}), ("2999-01-01T00:00:00Z",
                                                                                {"approval_in_future"}),
    (ENTRY37, {"approval_before_entry37"}), ("2026-01-05T00:00:01Z", set()),
    (RASTER_EVENT, {"approval_before_entry37", "approval_before_raster_check"}),
    (LABELS, {"approval_before_entry37", "approval_before_raster_check", "approval_before_labels"}),
    (SEALED, {"approval_before_entry37", "approval_before_raster_check", "approval_before_labels",
              "approval_before_seal"}),
    (REPORT, {"approval_before_entry37", "approval_before_raster_check", "approval_before_labels",
              "approval_before_seal", "approval_before_report"})])
def test_the_approval_is_later_than_everything_it_answers(w, approved, names):
    """DEC22 item 6, sheet R8 and R10: the same second is not later; the modification time of DEVIATIONS.md (here
    00:00:00.7) is floored."""
    assert _names(w.problems(approved=approved)) == names


def test_the_approval_may_be_given_in_the_second_of_the_opening(w):
    facts = w.facts()
    kw = {"table1_code_complete": True, "approved": APPROVED}
    assert xguard.problems_of(facts, now=APPROVED, **kw) == []
    assert _names(xguard.problems_of(facts, now="2026-01-05T23:59:59Z", **kw)) == {"approval_in_future"}


def test_problems_of_is_pure_ordered_and_fails_closed(w):
    """No file call; the same facts give the same list in PROBLEMS order; a fact that is missing without a problem that
    explains it is a problem."""
    w.event({"kind": "stop", "utc": AFTER, "step": "x"})
    facts = w.facts()
    kw = {"table1_code_complete": False, "approved": None, "now": AFTER}
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        first, second = xguard.problems_of(facts, **kw), xguard.problems_of(facts, **kw)
    assert hits == [] and first == second
    assert [p.name for p in first] == ["table1_flag", "hold", "t_caches_unsealed", "approval_missing"]
    assert list(xguard.PROBLEMS.values())[4:] == sorted(list(xguard.PROBLEMS.values())[4:])


def test_a_missing_fact_is_never_a_pass(w):
    facts = w.facts()
    kw = {"table1_code_complete": True, "approved": APPROVED, "now": AFTER}
    assert xguard.problems_of(facts, **kw) == []
    for name in ("report_sha256", "report_utc", "code_digest", "deviations", "state"):
        assert _names(xguard.problems_of(dataclasses.replace(facts, **{name: None}), **kw)) == {"not_checked"}, name
    empty = xguard.GuardFacts((), None, None, {}, None, None, None, None, None, None, (), None)
    assert _names(xguard.problems_of(empty, **kw)) == {"not_checked"}


def test_a_gate_or_a_log_that_is_none_is_a_problem(w):
    assert _names(xguard.guard_problems(w.proj, w.log, gate=None, table1_code_complete=True, approved=APPROVED)) == {
        "t_incomplete"}
    assert _names(xguard.guard_problems(w.proj, None, gate=w.gate, table1_code_complete=True, approved=APPROVED)) == {
        "t_log", "hold"}


def test_guard_facts_refuses_the_project_while_a_test_runs(w, outside, monkeypatch):
    """xrun's rail, before any file call, also while xguard's own variable is renamed."""
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        for call in (lambda p: xguard.guard_facts(p, w.log, gate=w.gate),
                     lambda p: xguard.guard_problems(p, w.log, gate=w.gate, table1_code_complete=True,
                                                     approved=APPROVED),
                     lambda p: xguard.open_outcome_gate(p, w.log, gate=w.gate, table1_code_complete=True,
                                                        approved=APPROVED, environment={}),
                     lambda p: xguard.current_token(p, w.log, gate=w.gate)):
            for project in (xroot.PROJECT, str(xroot.PROJECT / "cache")):
                with pytest.raises(xrun.ProjectPathRefused, match="the project of the guard"):
                    call(project)
    assert hits == []


def test_details_hold_no_path_and_no_link(w, monkeypatch):
    def refuse(project):
        raise xroot.DataAccessRefused(f"{project}/AMENDMENT_2.md differs, see https{SEP}example.org/x?key=1")

    monkeypatch.setattr(xroot, "verify_freeze", refuse)
    (p,) = w.problems()
    assert p.name == "freeze" and "AMENDMENT_2.md" in p.detail
    assert str(w.proj) not in p.detail and SEP not in p.detail


# ------------------------------------------------------------------ the opening


def test_an_opening_writes_one_record_with_everything_it_binds(w, outside):
    _keeping_mtime(w.proj / LABEL_TOOL, "Y = 2\n")  # fixed after the seal and before the labels: no condition (R13)
    w.labels(label_tool_hashes=_tool(w.proj))
    before = w.data()
    token = w.open()
    after = w.data()
    sha = _sha(xroot.standard_report(w.proj))
    assert list(after["phase2"].pop("guard_open")) == [sha]
    assert {k: v for k, v in after["phase2"].items() if k != "updated_utc"} == {
        k: v for k, v in before["phase2"].items() if k != "updated_utc"} and after["g0x"] == before["g0x"]
    rec = w.log.get("guard_open", sha)
    xrun.check_record(rec)
    labels_sha = x_cachelist.record_sha256(before["g0x"]["labels"]["public"])
    block = before["phase2"]["events"][0]["cache_hashes"]
    digest = xguard.code_digest(w.proj)
    want = {"kind": "guard_open", "gate_report_sha256": sha, "approved": APPROVED, "table1_code_complete": True,
            "labels_checked_utc": LABELS, "labels_record_sha256": labels_sha, "t_read_only_index": 1,
            "t_raster_check_index": 2, "entry37": 37, "generation": 0, "environment": ENV,
            "outcome_scripts": {s: _sha(w.proj / s) for s in sorted(xguard.OUTCOME_SCRIPTS)}, "code_digest": digest,
            "t_cache_hashes": block, "stale_modules": [LABEL_TOOL],
            "deviations": {"sha256": _sha(w.proj / "DEVIATIONS.md"), "last_entry": 37, "mtime_utc": ENTRY37},
            "token": {"gate_report_sha256": sha, "approved": APPROVED, "code_digest": digest, "t_read_only_index": 1,
                      "generation": 0, "t_cache_hashes_sha256": x_cachelist.record_sha256(block),
                      "labels_record_sha256": labels_sha}}
    assert {k: rec[k] for k in want} == want
    assert set(rec) - set(want) == {"utc", "rule_version", "power", "peak_rss_bytes"}
    assert token.real is True and token.as_dict() == rec["token"]


def test_the_entry_of_the_guard_is_the_first_one_after_the_labels_record(w, outside):
    """The numbers shift when a contingent entry comes first (plan P2-24, P2-26): entry 37 is then a fix of the label
    tool, and the labels record that followed it knows it. What was appended later does not change the number."""
    _write(w.proj / "DEVIATIONS.md", "**36. Labels**\n**37. A fix**\n**38. The guard**\n**39. More**\n", ENTRY37)
    w.labels(deviations_last_entry=37)
    w.open()
    rec = w.log.get("guard_open", _sha(xroot.standard_report(w.proj)))
    assert (rec["entry37"], rec["deviations"]["last_entry"]) == (38, 39)


def test_a_second_opening_for_the_same_report_is_refused(w, outside, monkeypatch):
    w.open()
    raw = w.log.path.read_bytes()
    with pytest.raises(xguard.GuardRefused) as e:
        w.open()
    assert _names(e.value.problems) == {"already_open"} and w.log.path.read_bytes() == raw
    # another opening was faster: the checks passed, and the write-once key is refused under the log lock
    real = xguard.problems_of
    monkeypatch.setattr(xguard, "problems_of", lambda *a, **k: [p for p in real(*a, **k) if p.name != "already_open"])
    with pytest.raises(xguard.GuardRefused) as e:
        w.open()
    assert _names(e.value.problems) == {"already_open"} and w.log.path.read_bytes() == raw


def test_a_new_gate_report_needs_a_new_opening_and_keeps_the_old_record(w, outside):
    w.open()
    old_sha = _sha(xroot.standard_report(w.proj))
    old = w.log.get("guard_open", old_sha)
    new_sha = _report(w.proj, AFTER, note="two")
    assert new_sha != old_sha
    with pytest.raises(xguard.GuardRefused) as e:  # the approval given before the new report does not serve again
        w.open()
    assert _names(e.value.problems) == {"approval_before_report"}
    token = w.open(approved="2026-01-08T00:00:00Z")
    assert set(w.log.get("guard_open")) == {old_sha, new_sha} and w.log.get("guard_open", old_sha) == old
    assert token.gate_report_sha256 == new_sha and w.token() == token
    assert _report(w.proj, note="one") == old_sha  # each report finds the record of its own opening
    assert w.token().as_dict() == old["token"]


def test_a_reopening_after_a_t_rerun_binds_the_newest_records(w, outside):
    """QA17 and QA1 (7): after an opening a producer is fixed under a new gate, generation 1 is built, verified and
    sealed, the labels run again, the rasters are checked again and the author approves again. The second record names
    the seal, the verification, the raster check and the labels record of generation 1; the first one stays."""
    first, old_sha = w.open(), _sha(xroot.standard_report(w.proj))
    old = w.log.get("guard_open", old_sha)
    _write(w.proj / PRODUCER, "Y = 2\n", AFTER)
    new_sha = _report(w.proj, "2026-01-07T06:00:00Z", note="two")
    w.k = 1
    _seal(w, rerun=1, at=("2026-01-08T00:00:00Z", "2026-01-08T00:05:00Z"))
    index = len(w.data()["phase2"]["events"]) - 1
    kw = {"approved": "2026-01-11T00:00:00Z"}
    assert _names(w.problems(**kw)) == {"labels_before_seal", "labels_not_bound"}

    def labels_again(sec):
        sec["label_reads"]["public"].append(dict(sec["label_reads"]["public"][0], utc="2026-01-09T00:00:00Z",
                                                 t_read_only_index=index, gate_report_sha256=new_sha))
        previous = sec["labels"]["public"]
        sec["labels"]["public"] = dict(previous, checked_utc="2026-01-09T00:10:00Z", t_read_only_index=index,
                                       label_read_index=1, previous=previous)

    w.edit(labels_again)
    assert _names(w.problems(**kw)) == {"raster_check"}
    w.event(_raster(w.t, "2026-01-10T00:00:00Z", "2026-01-10T00:30:00Z"))
    with pytest.raises(xguard.GuardRefused) as e:
        w.token()
    assert _names(e.value.problems) == {"guard_not_open"}
    token = w.open(**kw)
    rec, data = w.log.get("guard_open", new_sha), w.data()
    block = data["phase2"]["events"][index - 1]["cache_hashes"]
    assert block["args"]["generation"] == 1 and rec["t_cache_hashes"] == block
    assert (rec["generation"], rec["t_read_only_index"], rec["t_raster_check_index"], rec["stale_modules"]) == (
        1, index, index + 1, [])
    assert (token.generation, token.t_read_only_index, token.t_cache_hashes_sha256, token.labels_record_sha256) == (
        1, index, x_cachelist.record_sha256(block), x_cachelist.record_sha256(data["g0x"]["labels"]["public"]))
    assert set(w.log.get("guard_open")) == {old_sha, new_sha} and w.log.get("guard_open", old_sha) == old
    assert w.token() == token != first


def test_under_pytest_neither_opens_nor_gives_a_token_before_any_file_call(w, monkeypatch):
    """Their first statement, with xguard's own variable: renaming that of xroot changes nothing."""
    monkeypatch.setattr(xroot, "PYTEST_ENV", NO_VARIABLE)
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        mp.setattr(xguard, "guard_facts", lambda *a, **k: pytest.fail("the facts were read"))
        for call in (w.open, w.token, lambda: xguard.open_outcome_gate(
                None, None, gate=None, table1_code_complete=None, approved=None, environment=None)):
            with pytest.raises(xguard.GuardRefused, match="refused during a pytest run") as e:
                call()
            assert _names(e.value.problems) == {"pytest"}
    assert hits == [] and w.log.get("guard_open") is None


def test_a_refusal_is_exit_2_without_a_record(w, outside):
    raw, said = w.log.path.read_bytes(), []
    code = xp2run.guarded_main("open-guard", lambda: w.open(approved=None, flag=False), log=w.log,
                               emit=lambda text, **k: said.append(text))
    assert code == 2 and w.log.path.read_bytes() == raw
    assert "condition (4) table1_flag" in "\n".join(said) and "condition (8) approval_missing" in "\n".join(said)


# ------------------------------------------------------------------ current_token


def test_current_token_gives_the_token_of_the_opening(w, outside):
    token = w.open()
    got = w.token()
    assert got == token and got.real is True and xguard.require_token(got, "a runner") is got


def test_current_token_before_any_opening_is_refused(w, outside):
    with pytest.raises(xguard.GuardRefused) as e:
        w.token()
    assert _names(e.value.problems) == {"guard_not_open"}


def _edit_code(rel):
    return lambda w: _keeping_mtime(w.proj / rel, (w.proj / rel).read_text() + "# edited\n")


def _guard_record(fn):
    return lambda w: w.edit(lambda sec: fn(sec["guard_open"][_sha(xroot.standard_report(w.proj))]), "phase2")


CHANGES = {
    "new_gate": ({"guard_not_open"}, lambda w: _report(w.proj, AFTER, note="two")),
    "py_newer_than_the_report": ({"report_stale"}, lambda w: _touch(w.proj / PRODUCER, AFTER)),
    "outcome_script": ({"code_changed", "outcome_script_changed"}, _edit_code("scripts/x_table1.py")),
    "producer": ({"code_changed", "t_caches_stale"}, _edit_code(PRODUCER)),
    "label_tool": ({"code_changed", "labels_tool_changed"}, _edit_code(LABEL_TOOL)),
    "test_file": ({"code_changed"}, _edit_code("tests/test_xguard.py")),
    "root_conftest": ({"code_changed"}, _edit_code("conftest.py")),
    "pytest_ini": ({"code_changed"}, _edit_code("pytest.ini")),
    "new_script": ({"code_changed"}, lambda w: _write(w.proj / "scripts" / "x_new.py", "X = 1\n")),
    "pins": ({"pins"}, None),
    "raster_check_failed": ({"raster_check"}, lambda w: w.event(_raster(w.t[:1], AFTER, AFTER, ok=False))),
    "cache_byte": ({"t_caches_unsealed"}, _flip_byte),
    "verified_again": ({"t_caches_unsealed"}, lambda w: w.event({"kind": "t_verification", "utc": AFTER, "ok": True})),
    "write_bit": ({"t_caches_unsealed"}, lambda w: os.chmod(w.cache(), 0o644)),
    "sealed_again": ({"t_seal_changed", "labels_not_bound", "labels_before_seal"}, _seal_again(AFTER)),
    "labels_bound_to_a_new_seal": ({"t_seal_changed", "labels_record_changed"}, lambda w: (
        _seal_again(SEALED)(w), w.labels(t_read_only_index=len(w.data()["phase2"]["events"]) - 1))),
    "labels_record": ({"labels_record_changed"}, _label_result(14, details={"n_ships": 1})),
    "labels_record_gone": ({"labels_record_changed", "labels_record_missing"}, lambda w: w.edit(
        lambda sec: sec.pop("labels"))),
    "labels_read_again": ({"labels_read_open"}, _later_read),
    "phase2_hold": ({"hold", "t_caches_unsealed"}, lambda w: w.event({"kind": "stop", "utc": AFTER, "step": "x"})),
    "public_hold": ({"hold"}, _hold_scene("public")),
    "validation_hold": ({"hold"}, _hold_scene("validation")),
    "pending_restream": ({"restream_pending"}, _restream),
    "record_without_token": ({"guard_not_open"}, _guard_record(lambda r: r.pop("token"))),
    "record_of_another_report": ({"guard_not_open"}, _guard_record(lambda r: r["token"].update(
        gate_report_sha256="9" * 64))),
    "record_without_scripts": ({"outcome_script_changed"}, _guard_record(lambda r: r.pop("outcome_scripts"))),
    "record_of_another_generation": ({"t_seal_changed"}, _guard_record(lambda r: r["token"].update(generation=1))),
    "record_of_other_hashes": ({"t_seal_changed"}, _guard_record(lambda r: r["token"].update(
        t_cache_hashes_sha256="9" * 64))),
}


@pytest.mark.parametrize("change", CHANGES)
def test_current_token_refuses_after_each_change(w, outside, monkeypatch, change):
    names, fn = CHANGES[change]
    w.open()
    if fn is None:
        monkeypatch.setattr(xrun, "check_pins", lambda: (_ for _ in ()).throw(xrun.PinMismatch("numpy differs")))
    else:
        fn(w)
    raw = w.log.path.read_bytes()
    with pytest.raises(xguard.GuardRefused) as e:
        w.token()
    assert _names(e.value.problems) == names, e.value.problems
    assert w.log.path.read_bytes() == raw


# ------------------------------------------------------------------ what another tool logs during the checks


DURING = {  # name -> (what the other tool writes, some of what the same command then refuses for; None: not judged)
    "phase2_stop": (lambda w: w.event({"kind": "stop", "utc": AFTER, "step": "x"}), {"hold", "t_caches_unsealed"}),
    "t_rerun": (lambda w: w.event({"kind": "t_rerun", "utc": AFTER, "generation": 1}),
                {"t_caches_unsealed", "t_items_undecided", "contingents_unlogged"}),
    "label_read": (_later_read, {"labels_read_open"}),
    "g0x_stop_line": (_hold_scene("public"), {"hold"}),  # the downloader logs alone
    "restream": (_restream, {"restream_pending"}),  # the downloader logs alone
    "log_not_json": (lambda w: w.log.path.write_text("{"), None),
}


def _while_hashing(mp, fn) -> None:
    """``fn()`` runs right after the sealed T caches were hashed again, before t_seal_problems gives its answer."""
    real = tc.t_seal_problems

    def during(*args, rehash=True, **kw):
        out = real(*args, rehash=rehash, **kw)
        if rehash:
            fn()
        return out

    mp.setattr(tc, "t_seal_problems", during)


@pytest.mark.parametrize("what", DURING)
@pytest.mark.parametrize("opened", [False, True], ids=["open_outcome_gate", "current_token"])
def test_a_log_that_changes_during_the_checks_is_never_passed_over(w, outside, monkeypatch, opened, what):
    """The rule of DEC23 item 4 for the guard: the logs are read before the sealed caches are hashed again (minutes on
    the real data). What another tool logs in that time refuses the opening and the token, nothing is written, and the
    same command given again judges it."""
    write, judged = DURING[what]
    call = w.open
    if opened:
        w.open()
        call = w.token
    with monkeypatch.context() as mp:
        _while_hashing(mp, lambda: write(w))
        mp.setattr(xp2run.Phase2Log, "write_once", lambda *a, **k: pytest.fail("a record was written"))
        with pytest.raises(xguard.GuardRefused) as e:
            call()
    assert _names(e.value.problems) == {"t_log"}, e.value.problems
    if judged:
        assert "give the same command again" in str(e.value)
        with pytest.raises(xguard.GuardRefused) as e:
            call()
        assert judged <= _names(e.value.problems), e.value.problems


def test_the_opening_stays_valid_after_a_release_a_check_and_a_later_entry(w, outside):
    """A released hold, a later passing raster check that answers a re-stream, and a later DEVIATIONS.md entry need no
    new opening."""
    token = w.open()
    n = len(w.data()["phase2"]["events"])
    w.event({"kind": "stop", "utc": AFTER, "step": "x"})
    with pytest.raises(xguard.GuardRefused):
        w.token()
    w.event({"kind": "release", "utc": AFTER, "stop_index": n})
    assert w.token() == token
    _restream(w, AFTER)
    with pytest.raises(xguard.GuardRefused):
        w.token()
    w.event(_raster(w.t[:1], "2026-01-07T01:00:00Z", "2026-01-07T01:00:00Z"))
    _touch(_write(w.proj / "DEVIATIONS.md", "**37. The guard**\n\n**38. Results**\n"), "2026-01-08T00:00:00Z")
    assert w.token() == token


# ------------------------------------------------------------------ the token


def test_a_synthetic_token_exists_only_under_pytest(monkeypatch):
    token = xguard.synthetic_token(approved=APPROVED)
    assert token.real is False and token.approved == APPROVED and token.gate_report_sha256 == "0" * 64
    assert set(token.as_dict()) == set(xguard.TOKEN_FIELDS)
    assert xguard.require_token(token, "a runner") is token
    with pytest.raises(TypeError, match="real"):
        xguard.synthetic_token(real=True)
    monkeypatch.setattr(xguard, "PYTEST_ENV", NO_VARIABLE)
    with pytest.raises(xguard.GuardRefused, match="only during a pytest run"):
        xguard.synthetic_token()
    with pytest.raises(xguard.GuardRefused, match="a runner: a synthetic token is refused outside a pytest run"):
        xguard.require_token(token, "a runner")


def test_a_real_token_is_refused_under_pytest(w, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(xguard, "PYTEST_ENV", NO_VARIABLE)
        token = w.open()
    with pytest.raises(xguard.GuardRefused, match="a runner: a real token is refused during a pytest run"):
        xguard.require_token(token, "a runner")


def test_a_token_cannot_be_forged():
    token = xguard.synthetic_token()
    for bad in (None, object(), token.as_dict(), xguard.OutcomeToken, True, "token"):
        with pytest.raises(xguard.GuardRefused, match="the label join: no token of the s0.3 guard") as e:
            xguard.require_token(bad, "the label join")
        assert _names(e.value.problems) == {"token"}
    for key in (None, object(), token):
        with pytest.raises(xguard.GuardRefused, match="comes only from sarscreen.xguard"):
            xguard.OutcomeToken(real=True, **token.as_dict(), _key=key)
    for change in ({"real": True}, {"approved": APPROVED}, {"generation": 1}, {"gate_report_sha256": "1" * 64}):
        with pytest.raises(xguard.GuardRefused, match="comes only from sarscreen.xguard"):
            dataclasses.replace(token, **change)
    bare = object.__new__(xguard.OutcomeToken)  # no __post_init__
    for n, v in {"real": False, **token.as_dict()}.items():
        object.__setattr__(bare, n, v)
    object.__setattr__(token, "real", True)  # the key keeps the values it was made for
    for bad in (bare, token):
        with pytest.raises(xguard.GuardRefused, match="no token of the s0.3 guard"):
            xguard.require_token(bad, "the label join")


# ------------------------------------------------------------------ the T helpers shared with x_phase2.py


def _states(*scenes, **restream):
    rec = {"accepted_utc": SOURCES, **restream}
    return {s: x_download.SceneState(s, accepted=rec, g0x={"failed_items": []}) for s in scenes}


def test_t_state_reads_the_logs_as_the_tools_do():
    kw = {"t_order": ["p1", "p2"], "t_end": "complete", "d_order": ["v1"], "states": _states("p1", "p2")}
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        assert xguard.t_state(**kw, phase2_section={}, public_log={}) == xguard.TState(
            ["p1", "p2"], "complete", ["v1"], 0, [], [], None, False, False)
        events = [{"kind": "t_rerun", "generation": 2}, {"kind": "stop"}, {"kind": "t_rerun", "generation": 1},
                  {"kind": "t_read_only"}, {"kind": "stop"}, {"kind": "release", "stop_index": 1}]
        kw["states"] = _states("p1", "p2", restream=True, restream_reason="cache")
        st = xguard.t_state(**kw, phase2_section={"events": events}, public_log={"g0x": {"labels": {"public": {}}}})
        assert (st.generation, st.open_holds, st.pending, st.seal_index, st.seal_intact, st.labels_read) == (
            2, [4], ["p1", "p2"], 3, False, True)
    assert hits == []


def test_t_state_refuses_a_section_out_of_form():
    kw = {"t_order": ["p1"], "t_end": "complete", "d_order": ["v1"], "states": {}}
    for section in (None, [], "x", {"events": {}}, {"events": None}, {"events": ["x"]},
                    *({"events": [{"kind": "t_rerun", "generation": g}]} for g in (0, None, True, "1", 1.0))):
        with pytest.raises(ValueError):
            xguard.t_state(**kw, phase2_section=section, public_log={})
    for log in ({"g0x": []}, {"g0x": {"labels": []}}, {"g0x": {"label_reads": {"public": [{}]}}}):
        with pytest.raises(ValueError):
            xguard.t_state(**kw, phase2_section={}, public_log=log)
    for bad in ({"t_order": []}, {"d_order": []}, {"d_order": ["p1"]}):
        with pytest.raises(ValueError):
            xguard.t_state(**{**kw, **bad}, phase2_section={}, public_log={})
    for bad in ({"t_order": "p1"}, {"d_order": "v1"}, {"t_order": None}):  # never split into letters
        with pytest.raises(TypeError, match="is a list of scene IDs"):
            xguard.t_state(**{**kw, **bad}, phase2_section={}, public_log={})


def test_t_item_problems_names_every_undecided_scene():
    def problems(g0x, outcome="passed"):
        return xguard.t_item_problems(["p1"], public_g0x=g0x, outcomes={"p1": outcome})

    def with_item(item, **fields):
        rec = _scene_record("public", False)
        _result(rec["results"], item, **fields)
        return {"scenes": {"p1": rec}}

    good = {"scenes": {"p1": _scene_record("public", False)}}
    assert problems(good) == [] and problems({"scenes": {"p1": _scene_record("public", True)}}) == []
    for outcome in ("received", "failed_g0x", "failed_item2", "not_received", "open", None):
        assert [s for s, _ in problems(good, outcome)] == ["p1"], outcome
    assert xguard.t_item_problems(["p1"], public_g0x=good, outcomes={}) != []
    for item, fields in ((6, {"passed": False, "consequence": "C-X1"}), (6, {"passed": None}),
                         (6, {"consequence": "pending"}),
                         (7, {"consequence": "pending"}), (7, {"consequence": "stop"}), (8, {"details": {}}),
                         (8, {"details": None}), (8, {"details": {"counts": {}}}), (8, {"details": {"counts": 3}})):
        (p,) = problems(with_item(item, **fields))
        assert p[0] == "p1" and f"item {item}" in p[1], (item, fields)
    twice = _scene_record("public", False)
    twice["results"].append(dict(twice["results"][0]))
    assert len(problems({"scenes": {"p1": twice}})) == 1
    for g0x in (None, [], {}, {"scenes": []}, {"scenes": {"p1": None}}, {"scenes": {"p1": {"results": {}}}},
                {"scenes": {"p1": {"results": ["x"]}}}):
        assert len(problems(g0x)) == 3, g0x  # items 6, 7 and 8


# ------------------------------------------------------------------ the code digest and the source


def test_the_code_digest_covers_names_and_contents_of_every_py_file(tmp_path):
    def put(rel, text):
        _write(tmp_path / rel, text)
        return xguard.code_digest(tmp_path)

    seen = [put("src/sarscreen/a.py", "1"), put("scripts/b.py", "1"), put("tests/c.py", "1"),
            put("tests/sub/d.py", "1"),
            put("tests/c.py", "2")]
    os.rename(tmp_path / "tests" / "c.py", tmp_path / "tests" / "e.py")
    seen.append(xguard.code_digest(tmp_path))
    seen += [put("conftest.py", "1"), put("pytest.ini", "1"), put("pytest.ini", "2")]
    assert len(set(seen)) == 9
    assert put("tests/__pycache__/c.py", "1") == put("tests/c.txt", "1") == put("logs/x.py", "1") == seen[-1]
    lines = "".join(f"{n}\t{_sha(tmp_path / n)}\n" for n in ("conftest.py", "pytest.ini", "scripts/b.py", "src/sarscreen/a.py",
                                                            "tests/e.py", "tests/sub/d.py"))
    assert seen[-1] == hashlib.sha256(lines.encode()).hexdigest()


def test_xguard_imports_no_label_module_no_producer_and_no_script_at_import(tmp_path):
    names = _all_imports(SRC_FILE)
    assert not names & {"xexit", "xlabels", "xp2labels", "xp2calib", "xcalibrate", "xmask", "xcfar", "xp1cache",
                        "xp2cache", "xphase1", "xphase2", "pandas", "numpy"}
    top = {a.name for n in ast.parse(SRC_FILE.read_text(encoding="utf-8")).body
           if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not {n for n in top if n.startswith("x_")}
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sarscreen.xguard; "
            "print(sorted(m for m in sys.modules if m.startswith('x_') or m in ('pandas', 'cv2', 'torch')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(xroot.PROJECT / "src")], cwd=tmp_path, env=env, capture_output=True, text=True,
                  timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


def test_the_gate_is_keyword_only_without_a_default():
    """The rule of test (19) (b) for every function that takes a gate (these four pass it on to x_g0x)."""
    with_gate = {n: inspect.signature(f).parameters["gate"] for n, f in vars(xguard).items()
                 if inspect.isfunction(f) and "gate" in inspect.signature(f).parameters}
    assert set(with_gate) == {"guard_facts", "guard_problems", "open_outcome_gate", "current_token"}
    assert all(p.kind is p.KEYWORD_ONLY and p.default is p.empty for p in with_gate.values())


def test_xguard_source_rails():
    """Rail 6 and the data-blindness scans (M14)."""
    text = SRC_FILE.read_text(encoding="utf-8")
    assert text.isascii() and chr(0x2014) not in text and SEP not in text
    for banned in ("data" + "/xview3", "xview3" + "_lists", "/" + "Users/", "~" + "/", "public" + ".csv"):
        assert banned not in text, banned
