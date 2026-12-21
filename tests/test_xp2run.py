"""Tests of sarscreen.xp2run, the run records of phase 2 (code round R4a of xview3_dev/PHASE2_PLAN.md, P2-04).

Author decisions DEC20 (QA5, QA7, QA16, QA19), DEC21 decision 6 and DEC22 items 1, 9, 10 and 15 (g), with the
resolutions C5, C6, C7, M7, M12, M13, M14 and M17 of the R4 design critique; names and fields of INTERFACES.md
section 20: Phase2Log (the "phase2" section of the T log, written through x_g0x.update_log), the four phase-2 roots
and their generations, P2_PRODUCERS and the INFER_PRODUCERS of the learned kinds (code round R5, DEC25 item 3 (k)),
the MPS limits and facts of the learned steps (DEC21 decision 2; a stand-in torch, never the real one), the raw pmset
powermode and the peak RSS stamped into every phase-2 record, the s8.9 machine reading, the exit mapper guarded_main
(Ctrl-C included) and the disk rails.

Synthetic only: temporary folders laid out like the project (tests/conftest.py redirects every root and the G0-X
logs), a synthetic pmset and sysctl runner (tests/conftest.py, or a runner passed by the test), no xView3 file, list,
log or cache. No test runs pmset or sysctl. The tests that write a Phase2Log, map an exception or compare with the
phase-1 driver need the script side (scripts/x_g0x.py with pandas, scipy and cv2, the label code, xphase1): they
take it from the fixture ``side``, which imports it when such a test starts. The constants, roots, power-mode, rails
and producer tests need only xp2run and the names of scripts/x_tcachelist.py (standard library), so importing this
file imports neither pandas nor any other script (test_importing_this_file_stays_light; tests/conftest.py itself
brings sarscreen.xnet and cv2). New module: proven by targeted mutation kills.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import x_tcachelist as tcl
from sarscreen import rule_v3, xroot, xrun, xview3
from sarscreen import xp2run

ROOT = Path(__file__).resolve().parents[1]
SRC_FILE = ROOT / "src" / "sarscreen" / "xp2run.py"
GiB = 1 << 30
SEP = ":" + "//"  # the scheme separator of a link, never written out whole in this file
GATE_A, GATE_B, GATE_C = "a" * 64, "b" * 64, "c" * 64
PMSET_2 = "System-wide power settings:\nCurrently in use:\n standby              1\n powermode            2\n"
S8_9 = {"machdep.cpu.brand_string": "Apple M4 Pro", "hw.ncpu": "14", "hw.perflevel0.physicalcpu": "10",
        "hw.perflevel1.physicalcpu": "4", "hw.memsize": str(48 * GiB)}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _runner(pmset: str = PMSET_2, sysctl=None, *, rc: int = 0, calls=None):
    """A system runner (argv) -> (return code, stdout) for pmset -g and sysctl -n KEY."""
    values = dict(S8_9 if sysctl is None else sysctl)

    def run(argv):
        argv = list(argv)
        if calls is not None:
            calls.append(argv)
        if argv == [xp2run.PMSET, "-g"]:
            return rc, pmset
        if argv[:2] == [xp2run.SYSCTL, "-n"] and len(argv) == 3:
            return (rc, values[argv[2]] + "\n") if argv[2] in values else (1, "")
        raise AssertionError(f"unexpected command {argv!r}")
    return run


@pytest.fixture
def side() -> SimpleNamespace:
    """The script side that xp2run imports at call time (M17), the label code and xphase1, imported before the test
    that needs them starts (so a test that refuses every file call meets no import either)."""
    import x_cachelist
    import x_download
    import x_draw
    import x_g0x
    import x_holds
    from sarscreen import xlabels, xphase1
    return SimpleNamespace(x_cachelist=x_cachelist, x_download=x_download, x_draw=x_draw, x_g0x=x_g0x,
                           x_holds=x_holds, xlabels=xlabels, xphase1=xphase1)


def _public_log() -> Path:
    import x_holds
    return x_holds.default_log("public")


def _seed_g0x(path: Path) -> dict:
    """A g0x section in the public log (as x_g0x.py scenes leaves it), written through x_g0x.update_log."""
    import x_g0x

    def fn(sec):
        sec["accepted"] = ["t1", "t2"]
        sec["scenes"] = {"t1": {"split": "public", "line": {"stop": False}}}
    x_g0x.update_log(path, fn)
    return json.loads(path.read_text(encoding="utf-8"))["g0x"]


def _events(log) -> list:
    return log.read().get("events", [])


# ------------------------------------------------------------------ constants, exit codes, producers (light)


def test_phase2_constants_and_exit_codes():
    """INTERFACES.md sections 20.2, 20.5 and 20.11 to 20.14: the section, summary and Trash names, the exit codes
    re-exported from xrun (plan line 216), the volatile fields of a resume comparison and the system readers."""
    assert xp2run.PHASE2_SECTION == tcl.PHASE2_SECTION == "phase2"
    assert xp2run.SUMMARY_SUFFIX == "_phase2_summary.txt" and xp2run.TRASH_PREFIX == "x_phase2_superseded_"
    assert (xp2run.EXIT_OK, xp2run.EXIT_REFUSED, xp2run.EXIT_PAUSE, xp2run.EXIT_STOP, xp2run.EXIT_INTERNAL) == (
        xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP, xrun.EXIT_INTERNAL) == (0, 2, 3, 4, 3)
    assert xp2run.VOLATILE_FIELDS == ("utc", "gate_report_sha256", "power", "peak_rss_bytes", "seconds", "disk")
    assert (xp2run.PMSET, xp2run.SYSCTL, xp2run.SYSTEM_TIMEOUT_S) == ("/usr/bin/pmset", "/usr/sbin/sysctl", 10)
    assert xp2run.POWERMODE_SOURCE == "pmset -g"
    assert xp2run.INTERRUPTED_MESSAGE == "interrupted by the operator (KeyboardInterrupt)"
    assert xp2run.RULE_STOP_REASON == "t_walk"


def test_p2_producers_are_the_phase1_producers_xp2cache_and_the_driver():
    """DEC22 item 1 (C14): the 16 files of xrun.PRODUCERS, then src/sarscreen/xp2cache.py and scripts/x_phase2.py,
    18 in all, in that order; the helper modules of the driver (xp2run, xphase2, xguard, x_tcachelist) and the run
    plumbing (xrun, xroot) are not producers."""
    want = tuple(xrun.PRODUCERS) + ("src/sarscreen/xp2cache.py", "scripts/x_phase2.py")
    assert xp2run.P2_PRODUCERS == want and len(want) == 18 == len(set(want)) and len(xrun.PRODUCERS) == 16
    assert all(xrun._MODULE_RE.match(f) for f in want)
    assert all((ROOT / f).is_file() for f in xrun.PRODUCERS)
    for not_producer in ("src/sarscreen/xrun.py", "src/sarscreen/xroot.py", "src/sarscreen/xp2run.py",
                         "src/sarscreen/xguard.py", "src/sarscreen/xphase2.py", "src/sarscreen/xphase1.py",
                         "scripts/x_phase1.py", "scripts/x_g0x.py", "scripts/x_tcachelist.py",
                         "scripts/x_cachelist.py"):
        assert not_producer not in xp2run.P2_PRODUCERS


def test_p2_provenance_hashes_every_producer_and_enters_a_cache(tmp_path):
    """Every phase-2 cache records the SHA-256 of the 18 producers (xrun.provenance with files=P2_PRODUCERS; DEC22
    item 15 (b): never anything else, the D input hashes go into the meta); write_cache_npz accepts it and still
    refuses an extra provenance key."""
    proj, short = tmp_path / "proj", tmp_path / "short"
    for f in xp2run.P2_PRODUCERS:
        for top in (proj, short):
            p = top.joinpath(*f.split("/"))
            p.parent.mkdir(parents=True, exist_ok=True)
            if not (top is short and f == "scripts/x_phase2.py"):
                p.write_bytes(f.encode())
    prov = xp2run.p2_provenance("cfar_cells_400", gate_report_sha256=GATE_A, project=proj)
    assert prov == xrun.provenance("cfar_cells_400", gate_report_sha256=GATE_A, project=proj,
                                   files=xp2run.P2_PRODUCERS)
    assert set(prov["modules"]) == set(xp2run.P2_PRODUCERS) and prov["kind"] == "cfar_cells_400"
    assert prov["modules"]["scripts/x_phase2.py"] == _sha(b"scripts/x_phase2.py")
    assert prov["modules"]["src/sarscreen/xp2cache.py"] == _sha(b"src/sarscreen/xp2cache.py")
    assert prov["gate_report_sha256"] == GATE_A and prov["rule_version"] == xrun.RULE_VERSION
    rel = tcl.t_cache_path("t1", "cfar_cells_400")
    target = xp2run.t_cache_root() / "t1" / "cfar_cells_400.npz"
    out = xrun.write_cache_npz(target, {"a": np.zeros(2)}, {"scene": "t1"}, provenance=prov, record_name=rel)
    assert out["provenance"] == prov and out["file"] == rel
    with pytest.raises(ValueError):
        xrun.write_cache_npz(target.with_name("cfar_cells_160.npz"), {"a": np.zeros(2)}, {},
                             provenance={**prov, "inputs": {}}, record_name=tcl.t_cache_path("t1", "cfar_cells_160"))
    with pytest.raises(FileNotFoundError):  # a producer that does not exist is never hashed as absent
        xp2run.p2_provenance("cfar_cells_400", gate_report_sha256=GATE_A, project=short)
    with pytest.raises(ValueError):
        xp2run.p2_provenance("cfar_cells_400", gate_report_sha256="not a hash", project=proj)


def test_infer_producers_add_the_networks_and_the_learned_functions():
    """DEC25 item 3 (k): the four learned kinds have 21 producers, the 18 of the other kinds, then xdetect.py, xnet.py
    and xp2infer.py; every other T kind and the D fine cells keep the 18. What writes, gates, locks or checks is no
    producer, and neither are the three version 2.0 modules that xp2infer does without."""
    want = xp2run.P2_PRODUCERS + ("src/sarscreen/xdetect.py", "src/sarscreen/xnet.py", "src/sarscreen/xp2infer.py")
    assert xp2run.INFER_PRODUCERS == want and len(want) == 21 == len(set(want))
    assert all(xrun._MODULE_RE.match(f) for f in want)
    assert xp2run.INFER_KINDS == tcl.T_INFER_KINDS == ("scls", "det800", "det896", "sdet")
    for not_producer in ("xrun", "xroot", "mpslock", "xp2run", "xphase2", "xguard", "screens", "windows", "lsssdd"):
        assert f"src/sarscreen/{not_producer}.py" not in want
    for kind in tcl.T_INFER_KINDS:
        assert xp2run.producers_of(kind) == xp2run.INFER_PRODUCERS, kind
    for kind in tcl.T_SCENE_KINDS + tcl.D_CELL_KINDS:
        assert xp2run.producers_of(kind) == xp2run.P2_PRODUCERS, kind


def test_p2_provenance_of_a_learned_kind_hashes_the_21_producers(tmp_path):
    """A learned cache names the SHA-256 of the 21 producers and nothing else (the weight files go into the metadata
    and the record, DEC25 item 3 (f)); the other kinds do not depend on the three files of R5."""
    for f in xp2run.INFER_PRODUCERS[:-1]:  # all but xp2infer.py
        p = tmp_path.joinpath(*f.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f.encode())
    for kind in xp2run.INFER_KINDS:
        with pytest.raises(FileNotFoundError):  # a producer that does not exist is never hashed as absent
            xp2run.p2_provenance(kind, gate_report_sha256=GATE_A, project=tmp_path)
    assert set(xp2run.p2_provenance("sea", gate_report_sha256=GATE_A, project=tmp_path)["modules"]) == set(
        xp2run.P2_PRODUCERS)
    (tmp_path / "src/sarscreen/xp2infer.py").write_bytes(b"the passes")
    for kind in xp2run.INFER_KINDS:
        prov = xp2run.p2_provenance(kind, gate_report_sha256=GATE_A, project=tmp_path)
        assert prov == xrun.provenance(kind, gate_report_sha256=GATE_A, project=tmp_path, files=xp2run.INFER_PRODUCERS)
        assert set(prov["modules"]) == set(xp2run.INFER_PRODUCERS) and prov["kind"] == kind
        assert prov["modules"]["src/sarscreen/xp2infer.py"] == _sha(b"the passes")


# ------------------------------------------------------------------ the GPU facts of the learned steps (light)


def _fake_torch(monkeypatch, *, available: bool = True) -> list:
    """A stand-in for the loaded torch in sys.modules; returns the calls of empty_cache."""
    calls: list = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)),
        mps=SimpleNamespace(driver_allocated_memory=lambda: 5 * GiB, recommended_max_memory=lambda: 37 * GiB,
                            empty_cache=lambda: calls.append("empty_cache"))))
    return calls


def _no_torch(monkeypatch) -> None:
    """Nothing to ask and nothing to import: "import torch" raises ModuleNotFoundError."""
    monkeypatch.setitem(sys.modules, "torch", None)


def test_mps_limits_are_the_two_watermarks_at_one(monkeypatch):
    """DEC21 decision 2: both watermark variables at 1.0, as strings that os.environ.update takes."""
    assert dict(xp2run.MPS_LIMITS) == {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0",
                                       "PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.0"}
    with pytest.raises(TypeError):
        xp2run.MPS_LIMITS["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
    for name in xp2run.MPS_LIMITS:
        monkeypatch.setenv(name, "1.7")
    os.environ.update(xp2run.MPS_LIMITS)
    assert all(os.environ[name] == "1.0" for name in xp2run.MPS_LIMITS)


def test_mps_ready_refuses_a_missing_gpu_and_asks_nothing_for_another_device(monkeypatch):
    """The detector library falls back to the CPU without a word, so a step on "mps" is refused (exit 2, no record)
    where torch finds no MPS; torch is the one that the networks have loaded, never imported here."""
    _fake_torch(monkeypatch)
    assert xp2run.mps_ready("mps") is None
    _fake_torch(monkeypatch, available=False)
    with pytest.raises(xrun.RunRefused, match="MPS is not available"):
        xp2run.mps_ready("mps")
    log, out = xp2run.Phase2Log(), []
    assert xp2run.guarded_main("scls-t", lambda: (xp2run.mps_ready("mps"), "done"), log=log,
                               emit=lambda t, err=False: out.append(t)) == 2
    assert _events(log) == [] and "MPS is not available" in out[-1]
    assert xp2run.mps_ready("cpu") is None  # whatever torch says
    _no_torch(monkeypatch)
    assert xp2run.mps_ready("cpu") is None
    monkeypatch.delitem(sys.modules, "torch")
    with pytest.raises(KeyError):  # no network was loaded: an error, not a silent pass
        xp2run.mps_ready("mps")


def test_mps_facts_are_one_reading_and_the_variables_as_they_stand(monkeypatch):
    """DEC21 decision 2 and DEC25 item 3 (l): one memory reading, the recommended maximum, the device and both watermark
    variables with the values they have; null numbers on another device; the block enters a record."""
    _fake_torch(monkeypatch)
    high, low = xp2run.MPS_LIMITS
    monkeypatch.setenv(high, "1.0")
    monkeypatch.setenv(low, "0.7")
    got = xp2run.mps_facts("mps")
    assert got == {"device": "mps", "driver_allocated_bytes": 5 * GiB, "recommended_max_bytes": 37 * GiB,
                   "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.7"}
    assert xrun.make_record("scls_t_scene", mps=got)["mps"] == got
    _no_torch(monkeypatch)
    monkeypatch.delenv(low)
    assert xp2run.mps_facts("cpu") == {"device": "cpu", "driver_allocated_bytes": None, "recommended_max_bytes": None,
                                       "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0",
                                       "PYTORCH_MPS_LOW_WATERMARK_RATIO": None}


def test_mps_empty_cache_calls_torch_on_mps_only(monkeypatch):
    calls = _fake_torch(monkeypatch)
    xp2run.mps_empty_cache("mps")
    assert calls == ["empty_cache"]
    xp2run.mps_empty_cache("cpu")
    assert calls == ["empty_cache"]
    _no_torch(monkeypatch)
    xp2run.mps_empty_cache("cpu")


# ------------------------------------------------------------------ roots and generations (light)


@pytest.mark.s15(19)
def test_phase2_roots_are_temporary_and_named_as_x_tcachelist_names(tmp_path_factory, tmp_path):
    """C7: the four phase-2 roots are xrun attributes in DEFAULT_ROOTS (redirected by tests/conftest.py) whose names
    equal those of scripts/x_tcachelist.py; the accessors read them at call time and take an argument instead; the
    T root and the sealed phase-1 root are siblings, neither under the other."""
    base = os.path.realpath(tmp_path_factory.getbasetemp())
    pairs = ((xp2run.t_cache_root, "DEFAULT_T_CACHE_ROOT", tcl.T_CACHE_ROOT),
             (xp2run.d_cells_root, "DEFAULT_DCELLS_ROOT", tcl.DCELLS_ROOT),
             (xp2run.t_label_root, "DEFAULT_TLABEL_ROOT", tcl.TLABEL_ROOT),
             (xp2run.results_root, "DEFAULT_RESULTS_ROOT", tcl.RESULTS_ROOT))
    for fn, attr, rel in pairs:
        assert xrun.DEFAULT_ROOTS[attr] == rel
        p = getattr(xrun, attr)
        assert os.path.realpath(p).startswith(base + os.sep) and Path(p).as_posix().endswith("/" + rel), attr
        assert not xroot.is_under(p, xrun.REAL_PROJECT)
        assert fn() == Path(p) and fn(None) == Path(p) and fn(tmp_path / "x") == tmp_path / "x"
        assert fn(str(tmp_path / "y")) == tmp_path / "y"
    t, d, c = xp2run.t_cache_root(), xp2run.d_cells_root(), xrun.cache_root()
    assert t != c and not xroot.is_under(t, c) and not xroot.is_under(c, t) and not xroot.is_under(d, c)
    assert xp2run.results_root().parent.name == "results" and xp2run.t_label_root().parent == c.parent
    assert xp2run.PHASE2_ROOTS == (("t_cache_root", "DEFAULT_T_CACHE_ROOT", tcl.T_CACHE_ROOT),
                                   ("d_cells_root", "DEFAULT_DCELLS_ROOT", tcl.DCELLS_ROOT),
                                   ("t_label_root", "DEFAULT_TLABEL_ROOT", tcl.TLABEL_ROOT),
                                   ("results_root", "DEFAULT_RESULTS_ROOT", tcl.RESULTS_ROOT))


def test_generation_roots_are_siblings_of_the_base(tmp_path):
    """DEC22 items 3 and 4 (C7): generation k >= 1 of the T root and of the D fine-cell root is the sibling
    "<base>_gen<k>" (cache/xview3_t_gen1, ...), from the default or from the argument; 0 is the base; a bool, a
    negative number or a non-int is a ValueError; the labels and results roots take no generation."""
    t, d = xp2run.t_cache_root(), xp2run.d_cells_root()
    assert xp2run.t_cache_root(generation=0) == t and xp2run.d_cells_root(generation=0) == d
    for k in (1, 3, 12):
        g = xp2run.t_cache_root(generation=k)
        assert g.parent == t.parent and g.name == f"xview3_t_gen{k}"
        assert g.as_posix().endswith("/" + tcl.t_root_rel(k))
        h = xp2run.d_cells_root(generation=k)
        assert h.parent == d.parent and h.name == f"xview3_dcells_gen{k}"
        assert h.as_posix().endswith("/" + tcl.dcells_root_rel(k))
    assert xp2run.t_cache_root(tmp_path / "tt", generation=2) == tmp_path / "tt_gen2"
    for bad in (True, False, -1, "1", 1.0, None, np.int64(1)):
        for fn in (xp2run.t_cache_root, xp2run.d_cells_root):
            with pytest.raises(ValueError):
                fn(generation=bad)
    for fn in (xp2run.t_label_root, xp2run.results_root):
        with pytest.raises(TypeError):
            fn(generation=1)


def _no_file_calls(monkeypatch) -> list:
    """Records every file-system call (and refuses it) while active."""
    hits: list = []

    def wrap(owner, attr):
        def guarded(*a, **k):
            hits.append((attr, a[:1]))
            raise AssertionError(f"{attr} called")
        monkeypatch.setattr(owner, attr, guarded)

    for owner, attr in ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat"), (os, "lstat"),
                        (os, "listdir"), (os, "scandir"), (os, "mkdir"), (os, "makedirs"), (os.path, "exists"),
                        (os.path, "lexists"), (os.path, "isfile"), (os.path, "isdir")):
        wrap(owner, attr)
    return hits


@pytest.mark.s15(19)
def test_phase2_root_accessors_refuse_the_project_and_the_real_data_root_before_any_file_call(monkeypatch):
    """Each accessor calls xrun.guard_path itself: with its default put back on the project it raises
    ProjectPathRefused, and a path under the real data root or the list folder raises DataAccessRefused, all by
    string comparison before any file-system call (generation roots included)."""
    proj = xrun.REAL_PROJECT
    for _, attr, rel in xp2run.PHASE2_ROOTS:
        monkeypatch.setattr(xrun, attr, proj.joinpath(*rel.split("/")))
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        for call in (xp2run.t_cache_root, xp2run.d_cells_root, xp2run.t_label_root, xp2run.results_root,
                     lambda: xp2run.t_cache_root(generation=1), lambda: xp2run.d_cells_root(generation=4)):
            with pytest.raises(xrun.ProjectPathRefused) as e:
                call()
            assert "phase-2" in str(e.value)
        for fn in (xp2run.t_cache_root, xp2run.d_cells_root, xp2run.t_label_root, xp2run.results_root):
            with pytest.raises(xroot.DataAccessRefused):
                fn(xroot.REAL_DATA_ROOT / "public" / "x")
            with pytest.raises(xroot.DataAccessRefused):
                fn(xroot.REAL_LISTS_DIR / "x")
            with pytest.raises(xrun.ProjectPathRefused):
                fn(xrun.REAL_TRASH / "x")
    assert hits == []


def test_every_default_root_attribute_of_xrun_is_redirected():
    """A root constant added to xrun without joining DEFAULT_ROOTS would point into the project in every test."""
    names = [n for n in vars(xrun) if re.fullmatch(r"DEFAULT_[A-Z_]*_ROOT", n)]
    assert len(names) >= 10 and set(names) <= set(xrun.DEFAULT_ROOTS)
    for _, attr, _rel in xp2run.PHASE2_ROOTS:
        assert attr in names


def test_the_root_conftest_ignores_every_output_folder():
    """The root conftest's collect_ignore holds every top-level output folder, results/ included (results/xview3
    holds the outcome results of phase 2): pytest's collection never looks inside them."""
    tree = ast.parse((ROOT / "conftest.py").read_text(encoding="utf-8"))
    ignore = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["collect_ignore"]:
            ignore = ast.literal_eval(n.value)
    assert ignore is not None
    assert {"data", "logs", "cache", "weights", "amendment_work", "results"} <= set(ignore)
    assert {rel.split("/")[0] for rel in xrun.DEFAULT_ROOTS.values()} <= set(ignore)


def test_cache_project_is_the_folder_of_the_phase1_and_phase2_roots(tmp_path, monkeypatch):
    """M8: the project P of the seal check holds the five phase-1 roots of PHASE1_PROJECT_ROOTS and the four phase-2
    roots at their x_cachelist and x_tcachelist names; any root elsewhere is a refusal."""
    proj = tmp_path / "p"
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        monkeypatch.setattr(xrun, attr, proj.joinpath(*rel.split("/")))
    assert xp2run.cache_project() == proj
    for attr in ("DEFAULT_WEIGHTS_ROOT", "DEFAULT_T_CACHE_ROOT", "DEFAULT_DCELLS_ROOT", "DEFAULT_TLABEL_ROOT",
                 "DEFAULT_RESULTS_ROOT"):
        old = getattr(xrun, attr)
        monkeypatch.setattr(xrun, attr, tmp_path / "elsewhere" / Path(old).name)
        with pytest.raises(xrun.RunRefused, match="one project folder"):
            xp2run.cache_project()
        monkeypatch.setattr(xrun, attr, old)
    assert xp2run.cache_project() == proj


# ------------------------------------------------------------------ power mode, machine, environment (light)


def test_read_powermode_keeps_the_raw_value():
    """DEC21 decision 6: the raw pmset value as printed (a string, never converted), read through the runner."""
    calls: list = []
    got = xp2run.read_powermode(run=_runner(calls=calls))
    assert got == {"source": "pmset -g", "pmset_ok": True, "powermode": "2", "powermode_values": ["2"],
                   "lowpowermode": None, "lowpowermode_values": []}
    assert calls == [[xp2run.PMSET, "-g"]]
    for raw in ("3", "0", "02", "high"):
        got = xp2run.read_powermode(run=_runner(f"Currently in use:\n powermode     {raw}\n"))
        assert got["powermode"] == raw and got["powermode_values"] == [raw] and isinstance(got["powermode"], str)


def test_read_powermode_does_not_take_lowpowermode_for_powermode():
    got = xp2run.read_powermode(run=_runner("Currently in use:\n lowpowermode         1\n"))
    assert got["powermode"] is None and got["powermode_values"] == [] and got["lowpowermode"] == "1"
    got = xp2run.read_powermode(run=_runner(" lowpowermode 0\n powermode 1\n"))
    assert (got["powermode"], got["lowpowermode"]) == ("1", "0")
    assert got["powermode_values"] == ["1"] and got["lowpowermode_values"] == ["0"]


def test_read_powermode_unreadable_or_ambiguous():
    """A failing pmset (return code, OSError, time-out, a malformed runner answer) gives pmset_ok False and no
    value, never an exception; two powermode lines give no single value and both raw values."""
    def raising(exc):
        def run(argv):
            raise exc
        return run

    for run in (_runner(rc=1), raising(OSError("no pmset")), raising(subprocess.TimeoutExpired("pmset", 10)),
                lambda argv: None, lambda argv: (True, PMSET_2), lambda argv: (0, b"powermode 2"),
                lambda argv: (0,)):
        got = xp2run.read_powermode(run=run)
        assert got == {"source": "pmset -g", "pmset_ok": False, "powermode": None, "powermode_values": [],
                       "lowpowermode": None, "lowpowermode_values": []}
    got = xp2run.read_powermode(run=_runner(" powermode 2\n powermode 1\n"))
    assert got["pmset_ok"] is True and got["powermode"] is None and got["powermode_values"] == ["2", "1"]


def test_read_powermode_withholds_a_value_that_cannot_enter_a_record():
    """Rail 8: a pmset token that holds a link or a path is recorded as xrun.WITHHELD, so the record stays valid."""
    got = xp2run.read_powermode(run=_runner(" powermode /tmp/x\n lowpowermode 0\n"))
    assert got["powermode"] == xrun.WITHHELD and got["lowpowermode"] == "0"
    xrun.make_record("p2_env", power=got)


def test_the_real_pmset_and_sysctl_are_refused_while_tests_run(monkeypatch):
    """tests/conftest.py installs the synthetic runner (powermode 2, the s8.9 machine); without it xp2run refuses
    the real runner while a test runs, before anything runs (no subprocess call)."""
    assert xp2run.SYSTEM_RUN is not None
    assert xp2run.read_powermode()["powermode"] == "2" and xp2run.read_machine()["matches_s8_9"] is True
    seen: list = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: seen.append(a) or SimpleNamespace(returncode=0,
                                                                                             stdout="powermode 2"))
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", None)
    for call in (xp2run.read_powermode, xp2run.read_machine, lambda: xp2run._system(("x",), None)):
        with pytest.raises(RuntimeError, match="real pmset or sysctl"):
            call()
    assert seen == []
    assert xp2run.read_powermode(run=_runner())["powermode"] == "2"  # a runner passed by the caller is used


def test_the_real_runner_outside_tests_has_a_time_out_and_ignores_a_failure(monkeypatch):
    """Outside a test run (and with no runner set) the reader runs the command itself: a list, captured text, a
    10 s time-out, no exception on a non-zero return code."""
    monkeypatch.setattr(xrun, "TEST_ENV", "X_P2RUN_TEST_NO_SUCH_VARIABLE")
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", None)
    seen: list = []

    def fake(argv, **kw):
        seen.append((argv, kw))
        return SimpleNamespace(returncode=0 if argv[0] == xp2run.PMSET else 1, stdout=" powermode 2\n")

    monkeypatch.setattr(subprocess, "run", fake)
    assert xp2run.read_powermode()["powermode"] == "2"
    assert seen == [([xp2run.PMSET, "-g"], {"capture_output": True, "text": True, "timeout": 10, "check": False})]
    m = xp2run.read_machine()
    assert m["chip"] is None and m["matches_s8_9"] is False and len(seen) == 6
    assert [a for a, _ in seen[1:]] == [[xp2run.SYSCTL, "-n", k] for k in xp2run.SYSCTL_KEYS.values()]


def test_read_machine_and_the_phase2_run_environment():
    """s8.9 machine from sysctl (one call per key), compared with rule_v3.TIMING_MACHINE (logged, never refused);
    run_environment = xrun.run_environment plus "machine", with no power field (the power is stamped per record)."""
    calls: list = []
    m = xp2run.read_machine(run=_runner(calls=calls))
    assert m == {"chip": "Apple M4 Pro", "cpu_cores": 14, "performance_cores": 10, "efficiency_cores": 4,
                 "memory_bytes": 48 * GiB, "memory_gib": 48, "s8_9": rule_v3.TIMING_MACHINE, "matches_s8_9": True}
    assert calls == [[xp2run.SYSCTL, "-n", k] for k in ("machdep.cpu.brand_string", "hw.ncpu",
                                                         "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu",
                                                         "hw.memsize")]
    m12 = xp2run.read_machine(run=_runner(sysctl={**S8_9, "hw.perflevel0.physicalcpu": "12"}))
    assert m12["performance_cores"] == 12 and m12["matches_s8_9"] is False
    m64 = xp2run.read_machine(run=_runner(sysctl={**S8_9, "hw.memsize": str(64 * GiB)}))
    assert m64["memory_gib"] == 64 and m64["matches_s8_9"] is False
    chip = xp2run.read_machine(run=_runner(sysctl={**S8_9, "machdep.cpu.brand_string": "Apple M4 Max"}))
    assert chip["matches_s8_9"] is False
    bad = xp2run.read_machine(run=_runner(sysctl={**S8_9, "hw.ncpu": "fourteen", "hw.memsize": "-1"}))
    assert bad["cpu_cores"] is None and bad["memory_bytes"] is None and bad["memory_gib"] is None
    assert bad["matches_s8_9"] is False
    none = xp2run.read_machine(run=_runner(rc=1))
    assert set(none) == set(m) and none["chip"] is None and none["matches_s8_9"] is False
    for field, key in xp2run.SYSCTL_KEYS.items():  # one key that cannot be read: its field is None, nothing raises
        one = xp2run.read_machine(run=_runner(sysctl={k: v for k, v in S8_9.items() if k != key}))
        lost = {field, "memory_gib"} if field == "memory_bytes" else {field}
        assert {k for k in m if one[k] is None} == lost and one["matches_s8_9"] is False, field
        assert {k: v for k, v in one.items() if k not in lost | {"matches_s8_9"}} == {
            k: v for k, v in m.items() if k not in lost | {"matches_s8_9"}}
    path = xp2run.read_machine(run=_runner(sysctl={**S8_9, "machdep.cpu.brand_string": "/tmp/chip"}))
    assert path["chip"] == xrun.WITHHELD
    vo = {"numpy": "2.4.6", "scipy": "1.17.1", "opencv-python": "4.13.0.92", "torch": "2.12.0",
          "torchvision": "0.27.0", "ultralytics": "8.4.66", "scikit-learn": "1.8.0", "pandas": "2.3.3"}

    def version_of(d):
        if d not in vo:
            raise importlib.metadata.PackageNotFoundError(d)
        return vo[d]

    def sw_vers(argv, **kw):
        return SimpleNamespace(returncode=0, stdout="ProductVersion:\t26.1\nBuildVersion:\t25B78\n")

    env = xp2run.run_environment(version_of=version_of, run=sw_vers, system_run=_runner())
    assert env == {**xrun.run_environment(version_of=version_of, run=sw_vers), "machine": m}
    assert "power" not in env and "power" not in json.dumps(env)
    with pytest.raises(xrun.PinMismatch):
        xp2run.run_environment(version_of=lambda d: "0", run=sw_vers, system_run=_runner())


def test_peak_rss_bytes_is_ru_maxrss_in_bytes():
    """DEC22 item 15 (g) (M7): ru_maxrss of this process, bytes on macOS, KiB times 1024 elsewhere; no stop."""
    usage = lambda who: SimpleNamespace(ru_maxrss=123)  # noqa: E731
    assert xp2run.peak_rss_bytes(getrusage=usage, platform="darwin") == 123
    assert xp2run.peak_rss_bytes(getrusage=usage, platform="linux") == 123 * 1024
    now = xp2run.peak_rss_bytes()
    assert isinstance(now, int) and not isinstance(now, bool) and now > 0


def test_strip_volatile_ignores_the_volatile_fields_only():
    """C5: two records that differ only in time, gate report, power, peak RSS, seconds or disk numbers are equal
    after strip_volatile (top level only); a difference elsewhere stays."""
    a = {"kind": "pass_t_scene", "scene": "t1", "cx3": False, "environment": {"python": "3.12"},
         "utc": "2026-12-20T00:00:00Z", "gate_report_sha256": GATE_A, "power": {"powermode": "2"},
         "peak_rss_bytes": 1, "seconds": 3.5, "disk": {"free_bytes": 1}}
    b = {**a, "utc": "2026-12-21T00:00:00Z", "gate_report_sha256": GATE_B, "power": {"powermode": "1"},
         "peak_rss_bytes": 2, "seconds": 9.0, "disk": {"free_bytes": 2}}
    assert xp2run.strip_volatile(a) == xp2run.strip_volatile(b) and a != b
    assert set(xp2run.strip_volatile(a)) == {"kind", "scene", "cx3", "environment"}
    assert xp2run.strip_volatile({**a, "cx3": True}) != xp2run.strip_volatile(a)
    assert xp2run.strip_volatile({**a, "environment": {"python": "3.13"}}) != xp2run.strip_volatile(a)
    nested = {**a, "member": {"utc": "x"}}
    assert xp2run.strip_volatile(nested)["member"] == {"utc": "x"}
    with pytest.raises(TypeError):
        xp2run.strip_volatile(["utc"])


# ------------------------------------------------------------------ disk rails (QA16, QA19)


def test_gate_run_disk_check_uses_the_c_x2_level():
    """QA19 (a): a gate run after streaming needs free - 8.1e9 bytes >= 75 GiB (the C-X2 level; DEC33 item 4, DEC35 item
    17: the figure from the measured peak); the agent rails."""
    assert xp2run.GATE_RUN_TEMP_BYTES == 8_100_000_000 and isinstance(xp2run.GATE_RUN_TEMP_BYTES, int)
    assert xp2run.GATE_RUN_FLOOR_GIB == rule_v3.CX2_MIN_FREE_AFTER_SCENE_GIB == 75
    assert (xp2run.AGENT_RAIL_GIB_BEFORE_STREAMING, xp2run.AGENT_RAIL_GIB_AFTER_STREAMING) == (100, 85)
    assert (xrun.START_GUARD_GIB, xrun.FLOOR_GIB) == (63, 60)  # unchanged for phase 2 (LR-7)
    edge = 8_100_000_000 + 75 * GiB
    ok = xp2run.gate_run_disk_check(edge)
    assert ok == {"ok": True, "free_gib": round(edge / GiB, 3), "after_gib": 75.0, "floor_gib": 75}
    assert xp2run.gate_run_disk_check(edge - 1)["ok"] is False
    assert xp2run.gate_run_disk_check(100 * GiB, temp_bytes=25 * GiB) == {"ok": True, "free_gib": 100.0,
                                                                          "after_gib": 75.0, "floor_gib": 75}
    assert xp2run.gate_run_disk_check(100 * GiB, temp_bytes=25 * GiB + 1)["ok"] is False
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError):
            xp2run.gate_run_disk_check(bad)
        with pytest.raises(ValueError):
            xp2run.gate_run_disk_check(200 * GiB, temp_bytes=bad)


# ------------------------------------------------------------------ the script side (the fixture ``side`` from here on)


def test_the_phase1_project_roots_are_those_of_the_phase1_driver(side):
    """M8: PHASE1_PROJECT_ROOTS is the copy of x_phase1.CACHE_PROJECT_ROOTS (x_phase1 is never imported by xp2run)."""
    import x_phase1
    assert xp2run.PHASE1_PROJECT_ROOTS == x_phase1.CACHE_PROJECT_ROOTS and len(xp2run.PHASE1_PROJECT_ROOTS) == 5


# ------------------------------------------------------------------ Phase2Log


def test_phase2_log_writes_only_its_section_of_the_public_log(monkeypatch, side):
    """QA7: every write of Phase2Log goes through x_g0x.update_log(path, fn, section="phase2") on the public T log
    (x_holds.default_log("public"), read at call time); the g0x section of the same file stays byte-identical and
    the phase-1 log stays where it was."""
    x_g0x, x_holds = side.x_g0x, side.x_holds
    path = _public_log()
    before = _seed_g0x(path)
    seen = []
    real_update = x_g0x.update_log

    def spy(log_path, fn, **kw):
        seen.append((Path(log_path), kw))
        return real_update(log_path, fn, **kw)

    monkeypatch.setattr(x_g0x, "update_log", spy)
    log = xp2run.Phase2Log()
    assert log.path == path == xp2run.default_phase2_log().path and path.name == "x_phase2_checks.json"
    assert xrun.Phase1Log().path == x_holds.default_log("validation")
    assert (log.SECTION, log.LOG_SPLIT, log.SUMMARY_SUFFIX, log.WHAT, log.TRASH_PREFIX) == (
        "phase2", "public", "_phase2_summary.txt", "phase-2 log", "x_phase2_superseded_")
    log.write_once("t_sets", xrun.make_record("t_sets", T_size=2))
    log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1"))
    stop = log.append_event(xrun.make_record("stop", step="pass-t", reason="item7", scene="t1"))
    log.release(0, reason="decided", fix="deviations:31")
    assert seen == [(path, {"section": "phase2"})] * 4
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"g0x", "phase2"} and data["g0x"] == before
    sec = data["phase2"]
    assert sec["t_sets"]["T_size"] == 2 and sec["pass_t"]["t1"]["scene"] == "t1" and sec["events"][0] == stop
    assert log.read() == sec and log.get("pass_t", "t1") == sec["pass_t"]["t1"] and log.get("locations") is None
    assert not x_holds.default_log("validation").exists()


def test_phase2_log_refuses_the_validation_log_before_any_file_call(monkeypatch, tmp_path, side):
    """A path named like the validation G0-X log (x_day1_checks.json, any case) is refused (RunRefused) by string
    comparison before any file-system call; the phase1 section is never written by Phase2Log."""
    with pytest.MonkeyPatch.context() as mp:
        hits = _no_file_calls(mp)
        for name in ("x_day1_checks.json", "X_DAY1_Checks.json"):
            with pytest.raises(xrun.RunRefused, match="validation G0-X log"):
                xp2run.Phase2Log(tmp_path / "logs" / name)
    assert hits == []
    other = xp2run.Phase2Log(tmp_path / "logs" / "x_phase2_checks.json")
    assert other.path == tmp_path / "logs" / "x_phase2_checks.json"
    monkeypatch.setattr(side.x_holds, "DEFAULT_LOG_ROOT", side.x_holds.PROJECT)
    with pytest.raises(xrun.ProjectPathRefused, match="phase-2 log"):
        xp2run.Phase2Log()


def test_phase2_write_once_rerun_and_changed_verdict_as_in_phase1():
    """The write-once rules of Phase1Log hold for phase 2: a second write is refused and the log is unchanged; a
    re-run needs a new gate report; equal verdicts move the old record to phase2.reruns; a changed verdict keeps
    the old record and appends a stop (with the power block) to phase2.events, never to a phase1 section."""
    path = _public_log()
    log = xp2run.Phase2Log()
    log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=False,
                                                      gate_report_sha256=GATE_A), verdict_fields=("cx3",))
    raw = path.read_bytes()
    with pytest.raises(xrun.WriteOnceRefused):
        log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=False))
    fix = xrun.Rerun("halo fix", "stale_reason:4")
    with pytest.raises(xrun.WriteOnceRefused):
        log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=False,
                                                          gate_report_sha256=GATE_A), rerun=fix,
                       verdict_fields=("cx3",))
    assert path.read_bytes() == raw
    out = log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=False,
                                                            gate_report_sha256=GATE_B), rerun=fix,
                         verdict_fields=("cx3",))
    assert out["rerun"] is True and out["previous"]["gate_report_sha256"] == GATE_A
    sec = log.read()
    assert [(r["key"], r["fix"]) for r in sec["reruns"]] == [(["pass_t", "t1"], "stale_reason:4")]
    with pytest.raises(xrun.ChangedOnRerun):
        log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=True,
                                                          gate_report_sha256=GATE_C), rerun=fix,
                       verdict_fields=("cx3",))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"phase2"}
    sec = data["phase2"]
    assert sec["pass_t"]["t1"]["cx3"] is False and sec["pass_t"]["t1"]["gate_report_sha256"] == GATE_B
    stop = sec["events"][-1]
    assert stop["kind"] == "stop" and stop["reason"] == "changed_on_rerun" and stop["key"] == ["pass_t", "t1"]
    assert stop["power"]["powermode"] == "2" and isinstance(stop["peak_rss_bytes"], int)
    assert [h["index"] for h in log.open_holds()] == [len(sec["events"]) - 1]


def test_phase2_holds_and_release_read_the_phase2_events_only(side):
    """open_holds and release read the phase2 events: a stop in a phase1 section of the same file is not a phase-2
    hold; release names "phase2 event"; a disk_pause or an interrupted record is never a hold."""
    path = _public_log()
    side.x_g0x.update_log(path, lambda sec: sec.setdefault("events", []).append(
        xrun.make_record("stop", step="pass-a", reason="item7")), section="phase1")
    log = xp2run.Phase2Log()
    assert log.open_holds() == []
    log.append_event(xrun.DiskPause(guard="start", step="pass-t", free=1, planned=0, required=2).record())
    log.append_event(xrun.make_record("interrupted", step="pass-t", message=xp2run.INTERRUPTED_MESSAGE))
    log.append_event(xrun.make_record("stop", step="pass-t t1", reason="item7", scene="t1"))
    assert [(h["index"], h["reason"], h["scene"]) for h in log.open_holds()] == [(2, "item7", "t1")]
    for bad, msg in ((0, "phase2 event 0 is not a stop record"), (7, "phase2 event 7 is not a stop record"),
                     (True, "a release names the index of a stop record in the phase2 events")):
        with pytest.raises(xrun.RunRefused) as e:
            log.release(bad, reason="seen", fix="deviations:31")
        assert str(e.value) == msg
    rec = log.release(2, reason="decided", fix="deviations:31")
    assert rec["kind"] == "release" and rec["stop"]["reason"] == "item7" and log.open_holds() == []
    with pytest.raises(xrun.RunRefused, match="the stop record at phase2 event 2 is released already"):
        log.release(2, reason="again", fix="deviations:32")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["phase1"]["events"]) == 1 and [h["index"] for h in xrun.open_holds_of(data["phase1"])] == [0]


def test_phase2_summary_reserved_keys_and_stale_reasons():
    """The summary goes to <log stem>_phase2_summary.txt; reserved keys are refused naming the phase2 section;
    stale_reasons() reads the phase2 stale_reason events."""
    log = xp2run.Phase2Log()
    text = log.write_summary("phase-2 check", ["line one"])
    p = log.path.with_name("x_phase2_checks_phase2_summary.txt")
    assert log.summary_path() == p and p.read_text(encoding="utf-8").startswith(text.splitlines()[0])
    assert not xrun.phase1_summary_path(log.path).exists()
    for key in ("events", "reruns", "g0x", "stale_reasons", "rule_version", "updated_utc"):
        with pytest.raises(ValueError, match=f"'{key}' is reserved in the phase2 section"):
            log.write_once(key, xrun.make_record("t_sets", T_size=1))
    e = {"old_sha256": "1" * 64, "new_sha256": "2" * 64, "reason": "r", "fix": "f", "kinds": ["cfar_cells_400"]}
    log.append_event(xrun.make_record("stale_reason", module="src/sarscreen/xp2cache.py", entries=[e]))
    got = log.stale_reasons()
    assert list(got) == ["src/sarscreen/xp2cache.py"] and got["src/sarscreen/xp2cache.py"][0]["kinds"] == [
        "cfar_cells_400"]


def test_phase2_supersede_goes_to_the_trash_with_the_phase2_prefix():
    log = xp2run.Phase2Log()
    name = tcl.t_cache_path("t1", "bmax")
    p = xp2run.t_cache_root() / "t1" / "bmax.npz"
    xrun.atomic_write_bytes(p, b"old")
    rec = xrun.supersede_file(p, supersede=True, reason="halo fix", fix="stale_reason:2", record_name=name,
                              scene="t1", log=log)
    assert rec["moved_to"].startswith("Trash/x_phase2_superseded_t1_bmax_") and not p.exists()
    assert (xrun.trash_dir() / rec["moved_to"].split("/", 1)[1]).read_bytes() == b"old"
    assert log.read()["events"] == [rec] and rec["power"]["powermode"] == "2"


def test_every_phase2_record_carries_the_power_block_and_the_peak_rss(monkeypatch, side):
    """DEC21 decision 6, DEC22 items 9 and 15 (g): every record that Phase2Log writes (append_event, write_once,
    release, the changed_on_rerun stop, and guarded_main's disk_pause, stop, internal_error and interrupted end
    records) carries the raw power block read when it was written and ru_maxrss; a caller's own power block is
    kept; pmset is read once per write, before the log is locked; Phase1Log records carry neither."""
    x_g0x = side.x_g0x
    order: list = []
    calls: list = []
    real_update = x_g0x.update_log

    def spy(log_path, fn, **kw):
        order.append("update")
        return real_update(log_path, fn, **kw)

    def run(argv):
        order.append("pmset")
        return _runner(calls=calls)(argv)

    monkeypatch.setattr(xp2run, "SYSTEM_RUN", run)
    monkeypatch.setattr(x_g0x, "update_log", spy)
    log = xp2run.Phase2Log()
    recs = [log.append_event(xrun.make_record("member_log", step="pass-t"))]
    assert order == ["pmset", "update"] and calls == [[xp2run.PMSET, "-g"]]
    recs.append(log.write_once("t_sets", xrun.make_record("t_sets", T_size=2))["record"])
    recs.append(log.append_event(xrun.make_record("stop", step="pass-t", reason="item7")))
    recs.append(log.release(1, reason="decided", fix="deviations:31"))
    log.write_once("locations", xrun.make_record("locations", n=1, gate_report_sha256=GATE_A),
                   verdict_fields=("n",))
    with pytest.raises(xrun.ChangedOnRerun):
        log.write_once("locations", xrun.make_record("locations", n=2, gate_report_sha256=GATE_B),
                       rerun=xrun.Rerun("r", "deviations:31"), verdict_fields=("n",))
    recs.append(log.read()["events"][-1])
    assert len(order) == 12 and order == ["pmset", "update"] * 6

    def pause():
        raise xrun.DiskPause(guard="start", step="pass-t", free=1, planned=0, required=2)

    def stop():
        raise xrun.RunStop("a stop", record_fields={"reason": "item8_grid"})

    def crash():
        raise RuntimeError("boom")

    def interrupt():
        raise KeyboardInterrupt

    for body in (pause, stop, crash, interrupt):
        assert xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: None) in (3, 4)
        recs.append(log.read()["events"][-1])
    assert [r["kind"] for r in recs] == ["member_log", "t_sets", "stop", "release", "stop", "disk_pause", "stop",
                                         "internal_error", "interrupted"]
    for r in recs:
        assert r["power"] == {"source": "pmset -g", "pmset_ok": True, "powermode": "2", "powermode_values": ["2"],
                              "lowpowermode": None, "lowpowermode_values": []}, r["kind"]
        assert isinstance(r["peak_rss_bytes"], int) and r["peak_rss_bytes"] > 0, r["kind"]
    own = log.append_event(xrun.make_record("member_log", step="pass-t", power={"powermode": "mine"}))
    assert own["power"] == {"powermode": "mine"} and "peak_rss_bytes" in own
    p1 = xrun.Phase1Log()
    rec = p1.append_event(xrun.make_record("member_log", step="pass-a"))
    assert "power" not in rec and "peak_rss_bytes" not in rec


def test_a_phase2_record_is_written_with_the_power_mode_of_its_time(monkeypatch):
    """The stamp is read per record: a power-mode change during a long pass shows in the next record."""
    log = xp2run.Phase2Log()
    a = log.append_event(xrun.make_record("member_log", step="pass-t"))
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", _runner(" powermode 1\n"))
    b = log.append_event(xrun.make_record("member_log", step="pass-t"))
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", _runner(rc=1))
    c = log.append_event(xrun.make_record("member_log", step="pass-t"))
    assert (a["power"]["powermode"], b["power"]["powermode"], c["power"]["powermode"]) == ("2", "1", None)
    assert c["power"]["pmset_ok"] is False


# ------------------------------------------------------------------ guarded_main (C6, DEC22 item 10)


def test_phase2_exit_codes_and_end_records(tmp_path):
    """Plan line 216: 0 done (summary emitted); 2 refused, no record (no log created when absent); 3 internal
    error or disk pause with its record; 4 stop with a record that open_holds lists. Each record is in the log
    before its message is emitted; the env fields enter the end records."""
    log = xp2run.Phase2Log()
    seen = []

    def emit(text, err=False):
        seen.append((len(_events(log)) if log.path.exists() else None, text, err))

    env = {"environment": {"python": "3.12"}}

    def refused():
        raise xrun.RunRefused("an open phase-2 hold")

    assert xp2run.guarded_main("pass-t", refused, log=log, env=env, emit=emit) == 2
    assert not log.path.exists() and seen[-1] == (None, "refused at step pass-t: an open phase-2 hold", True)
    assert xp2run.guarded_main("check", lambda: (0, "done"), log=log, env=env, emit=emit) == 0
    assert seen[-1] == (None, "done", False) and not log.path.exists()

    def crash():
        raise ValueError(f"bad value at {tmp_path / 'x.npz'} via " + "https" + SEP + "h.invalid/q")

    assert xp2run.guarded_main("pass-t", crash, log=log, env=env, emit=emit) == 3
    rec = _events(log)[-1]
    assert rec["kind"] == "internal_error" and rec["error_type"] == "ValueError" and rec["step"] == "pass-t"
    assert rec["environment"] == {"python": "3.12"} and seen[-1][0] == 1
    assert str(tmp_path) not in json.dumps(rec) and SEP not in json.dumps(rec) and SEP not in seen[-1][1]

    def stop():
        raise xrun.RunStop("item 8 grid differs", record_fields={"reason": "item8_grid", "scene": "t1"})

    assert xp2run.guarded_main("pass-t", stop, log=log, env=env, emit=emit) == 4
    rec = _events(log)[-1]
    assert (rec["kind"], rec["reason"], rec["scene"], rec["step"]) == ("stop", "item8_grid", "t1", "pass-t")
    assert rec["environment"] == {"python": "3.12"} and seen[-1][0] == 2
    assert [h["index"] for h in log.open_holds()] == [1]
    assert xp2run.guarded_main("check", lambda: (4, "a stop already logged"), log=log, emit=emit) == 4
    with pytest.raises(ValueError):
        xp2run.guarded_main("check", lambda: (1, "no such code"), log=log, emit=emit)


@pytest.mark.parametrize("make, code, reason", [
    (lambda s: xrun.ProjectPathRefused("a project path"), 2, None),
    (lambda s: xroot.DataAccessRefused("the data root"), 2, None),
    (lambda s: s.x_holds.RealLogRefused("the real log"), 2, None),
    (lambda s: s.x_holds.HoldLogError("not a log"), 2, None),
    (lambda s: s.x_cachelist.RealProjectRefused("the real project"), 2, None),
    (lambda s: s.x_g0x.Refused("refused by x_g0x"), 2, None),
    (lambda s: s.x_draw.DrawRefused("refused by x_draw"), 2, None),
    (lambda s: s.x_download.Refused("refused by x_download"), 2, None),
    (lambda s: xrun.PinMismatch("a pin"), 2, None),
    (lambda s: s.x_g0x.RuleStop("a rule stop"), 4, "t_walk"),
    (lambda s: s.xphase1.Disagreement("counts differ", [{"category": "item8", "field": "n", "logged": 1,
                                                         "now": 2}]), 4, "disagreement"),
    (lambda s: xview3.ContourFormatError("odd contour"), 4, "ContourFormatError"),
    (lambda s: s.xlabels.LabelValueError("no column"), 4, "LabelValueError"),
    (lambda s: KeyError("x"), 3, None),
    (lambda s: OSError("disk gone"), 3, None),
])
def test_rail_and_tool_exceptions_map_to_refusals_stops_or_internal_errors(side, make, code, reason):
    """C6: the x_phase1 _body table in one mapper. Rail and tool refusals are exit 2 with no record; x_g0x.RuleStop
    (a subclass of x_g0x.Refused, caught first) is a stop with the reason rule_stop_reason ("t_walk"); an
    integrity disagreement, a contour format error and a label value error are stops; anything else is an
    internal error (exit 3) with its record."""
    log = xp2run.Phase2Log()
    exc = make(side)

    def body():
        raise exc

    out: list = []
    assert xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: out.append(t)) == code
    if code == 2:
        assert not log.path.exists() and out[-1].startswith("refused at step pass-t: ")
        return
    rec = _events(log)[-1]
    if code == 4:
        assert rec["kind"] == "stop" and rec["reason"] == reason and rec["step"] == "pass-t"
        assert [h["index"] for h in log.open_holds()] == [0]
        if reason == "disagreement":
            assert rec["differences"] == [{"category": "item8", "field": "n", "logged": 1, "now": 2}]
            assert "item8 n: logged 1, now 2" in rec["message"]
    else:
        assert rec["kind"] == "internal_error" and rec["error_type"] == type(exc).__name__
        assert log.open_holds() == []


def test_a_rule_stop_takes_the_reason_of_the_caller(side):
    log = xp2run.Phase2Log()

    def body():
        raise side.x_g0x.RuleStop("item 7 undecided")

    assert xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: None,
                               rule_stop_reason="item7_crs_undecided") == 4
    assert _events(log)[-1]["reason"] == "item7_crs_undecided"
    for bad in ("", "Item 7", 3, None):
        with pytest.raises(ValueError):
            xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: None, rule_stop_reason=bad)
    assert len(_events(log)) == 1


def test_keyboard_interrupt_leaves_an_interrupted_record_and_no_hold():
    """DEC22 item 10 (M13): Ctrl-C ends the run with exit 3 and an interrupted record {step, message, environment}
    written before the message; it is no hold, so a later run resumes as after a pause."""
    log = xp2run.Phase2Log()
    seen = []

    def emit(text, err=False):
        seen.append((len(_events(log)) if log.path.exists() else 0, text, err))

    def body():
        raise KeyboardInterrupt

    try:
        code = xp2run.guarded_main("pass-t", body, log=log, env={"environment": {"python": "3.12"}}, emit=emit)
    except KeyboardInterrupt:  # pragma: no cover  (a mutant that lets it through must fail here, not stop pytest)
        pytest.fail("guarded_main let the KeyboardInterrupt through")
    assert code == 3 == xrun.exit_code_for("interrupted")
    rec = _events(log)[-1]
    assert rec["kind"] == "interrupted" and rec["step"] == "pass-t" and rec["message"] == xp2run.INTERRUPTED_MESSAGE
    assert rec["environment"] == {"python": "3.12"} and rec["power"]["powermode"] == "2"
    assert log.open_holds() == [] and seen[-1][0] == 1 and seen[-1][2] is True
    assert "interrupted" in seen[-1][1] and "pass-t" in seen[-1][1]


def test_an_interrupted_record_that_cannot_be_written_is_reported(monkeypatch):
    log = xp2run.Phase2Log()
    out: list = []

    def broken(record):
        raise OSError("log volume gone")

    monkeypatch.setattr(log, "append_event", broken)

    def body():
        raise KeyboardInterrupt

    try:
        code = xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: out.append(t))
    except KeyboardInterrupt:  # pragma: no cover
        pytest.fail("guarded_main let the KeyboardInterrupt through")
    assert code == 3 and "the end record could not be written" in out[-1]


@pytest.mark.parametrize("where", ["stamp", "append"])
def test_a_second_ctrl_c_while_the_interrupted_record_is_written_is_reported(monkeypatch, where):
    """DEC22 item 10: a second Ctrl-C inside _interrupted, while the power mode of the record is read or while the
    record is appended, does not pass through guarded_main: the exit stays 3, the message says that the end record
    could not be written and names the KeyboardInterrupt, and no half record is left."""
    log = xp2run.Phase2Log()
    log.append_event(xrun.make_record("member_log", step="pass-t"))
    before, hits = log.path.read_bytes(), []

    def again(*a, **k):
        hits.append(where)
        raise KeyboardInterrupt

    if where == "stamp":
        monkeypatch.setattr(xp2run, "SYSTEM_RUN", again)
    else:
        monkeypatch.setattr(log, "append_event", again)

    def body():
        raise KeyboardInterrupt

    out: list = []
    try:
        code = xp2run.guarded_main("pass-t", body, log=log, emit=lambda t, err=False: out.append((t, err)))
    except KeyboardInterrupt:  # pragma: no cover  (a mutant that lets it through must fail here, not stop pytest)
        pytest.fail("guarded_main let the second KeyboardInterrupt through")
    assert code == 3 and hits == [where] and len(out) == 1 and out[0][1] is True
    assert "interrupted at step pass-t" in out[0][0]
    assert "the end record could not be written: KeyboardInterrupt" in out[0][0]
    assert log.path.read_bytes() == before and log.open_holds() == []


# a Ctrl-C after the step has ended: DEC22 item 10 is about an interrupted run, not about one that has stopped


def _run_interrupted(body, log, **kw):
    """(exit code, [(text, err)]) of guarded_main for ``body``; a KeyboardInterrupt that leaves it fails the test."""
    out: list = []
    try:
        code = xp2run.guarded_main("pass-t", body, log=log, emit=kw.pop("emit", None) or (
            lambda t, err=False: out.append((t, err))), **kw)
    except KeyboardInterrupt:  # pragma: no cover  (a mutant that lets it through must fail here, not stop pytest)
        pytest.fail("guarded_main let the KeyboardInterrupt through")
    return code, out


def _interrupt_at(monkeypatch, log, where: str, times: int = 1) -> list:
    """A KeyboardInterrupt, ``times`` times, while the end record is written: when its power mode is read ("stamp"),
    before the record is appended ("append") or after it has reached the log ("appended")."""
    hits: list = []
    if where == "stamp":
        good = xp2run.SYSTEM_RUN

        def run(argv):
            if len(hits) < times:
                hits.append(where)
                raise KeyboardInterrupt
            return good(argv)

        monkeypatch.setattr(xp2run, "SYSTEM_RUN", run)
        return hits
    real = log.append_event

    def append_event(record):
        if where == "appended":
            real(record)
        if len(hits) < times:
            hits.append(where)
            raise KeyboardInterrupt
        return real(record)

    monkeypatch.setattr(log, "append_event", append_event)
    return hits


def _raise(exc):
    def body():
        raise exc
    return body


@pytest.mark.parametrize("where", ["stamp", "append", "appended"])
def test_a_ctrl_c_while_a_stop_record_is_written_does_not_replace_the_stop(monkeypatch, where):
    """A stop of the analysis is not lost to a Ctrl-C that comes while its record is written (the power mode is read,
    the log lock is waited for, nothing is printed yet): the record is written again, exactly one stop is in the log
    and holds phase 2, the exit is 4 and the stop text is printed; no interrupted record, no word of a resume."""
    log, ran = xp2run.Phase2Log(), []
    hits = _interrupt_at(monkeypatch, log, where)

    def body():
        ran.append(1)
        raise xrun.RunStop("n_valid differs from item 8", record_fields={"reason": "item8_value_counts", "scene": "t1"})

    code, out = _run_interrupted(body, log, env={"environment": {"python": "3.12"}})
    assert code == 4 and hits == [where] and ran == [1]  # only the record is written again, the step does not run again
    (rec,) = _events(log)
    assert (rec["kind"], rec["reason"], rec["scene"], rec["environment"]) == (
        "stop", "item8_value_counts", "t1", {"python": "3.12"})
    assert [h["index"] for h in log.open_holds()] == [0]
    assert out[-1] == ("stop for the author at step pass-t: n_valid differs from item 8", True)
    assert len(out) == 2 and "n_valid differs from item 8" in out[0][0] and "resumes" not in str(out)


def test_a_ctrl_c_while_the_stop_waits_for_the_log_lock_keeps_the_stop(side, monkeypatch):
    """The same with a real SIGINT while another run holds the lock of the T log: the operator sees the stop at once,
    and the record is in the log once the lock is free."""
    path, log = _public_log(), xp2run.Phase2Log()
    _seed_g0x(path)
    held = _try_lock(side.x_g0x.lock_path(path))
    assert held >= 0
    waiting, real = threading.Event(), fcntl.flock

    def flock(fd, op):
        waiting.set()
        return real(fd, op)

    monkeypatch.setattr(side.x_g0x, "fcntl", SimpleNamespace(flock=flock, LOCK_EX=fcntl.LOCK_EX))
    out: list = []

    def operator():  # Ctrl-C while the stop waits; the other run ends once the operator has been answered
        waiting.wait(10)
        threading.Event().wait(0.1)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        for _ in range(100):
            if out:
                break
            threading.Event().wait(0.02)
        os.close(held)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    t = threading.Thread(target=operator, daemon=True)
    t.start()
    try:
        code, _ = _run_interrupted(_raise(xrun.RunStop("a stop", record_fields={"reason": "item8_grid"})), log,
                                   emit=lambda text, err=False: out.append(text))
    finally:
        t.join(10)
        signal.signal(signal.SIGINT, before)
    assert code == 4 and [(e["kind"], e["reason"]) for e in _events(log)] == [("stop", "item8_grid")]
    assert "a stop" in out[0] and out[-1] == "stop for the author at step pass-t: a stop"


@pytest.mark.parametrize("where", ["stamp", "append"])
def test_a_second_ctrl_c_while_the_stop_is_written_names_the_stop(monkeypatch, where):
    """When the second writing is interrupted too, no record is claimed: exit 3 as for every end record that cannot be
    written, and the last message holds the stop and says that the author must be asked."""
    log = xp2run.Phase2Log()
    log.append_event(xrun.make_record("member_log", step="pass-t"))
    before, hits = log.path.read_bytes(), _interrupt_at(monkeypatch, log, where, times=2)
    code, out = _run_interrupted(_raise(xrun.RunStop("n_valid differs from item 8")), log)
    assert code == 3 and hits == [where] * 2 and log.path.read_bytes() == before
    text, err = out[-1]
    assert err is True and "n_valid differs from item 8" in text and "KeyboardInterrupt" in text
    assert "the end record could not be written" in text and "ask the author" in text and "resumes" not in text


@pytest.mark.parametrize("make, code, kind, word", [
    (lambda s: xrun.DiskPause(guard="start", step="pass-t", free=1, planned=0, required=2), 3, "disk_pause", "pausing"),
    (lambda s: RuntimeError("boom"), 3, "internal_error", "internal error at step pass-t: RuntimeError: boom"),
    (lambda s: s.x_g0x.RuleStop("the walk stopped"), 4, "stop", "stop for the author"),
], ids=["disk_pause", "internal_error", "rule_stop"])
@pytest.mark.parametrize("where", ["stamp", "append", "appended"])
def test_a_ctrl_c_keeps_every_other_end_that_has_a_record(side, monkeypatch, where, make, code, kind, word):
    """A disk pause, an internal error and a mapped rule stop keep their record and their text too: one record, also
    when the Ctrl-C comes after it has reached the log."""
    log = xp2run.Phase2Log()
    _interrupt_at(monkeypatch, log, where)
    got, out = _run_interrupted(_raise(make(side)), log)
    assert got == code and [e["kind"] for e in _events(log)] == [kind] and word in out[-1][0]
    if kind == "stop":
        assert _events(log)[0]["reason"] == "t_walk"


@pytest.mark.parametrize("body, code, word", [
    (lambda: (0, "all scenes done"), 0, "all scenes done"), (lambda: (4, "a stop already logged"), 4, "already logged"),
    (_raise(xrun.RunRefused("an open hold")), 2, "refused at step pass-t: an open hold")],
    ids=["done", "stopped", "refused"])
def test_a_ctrl_c_while_the_summary_is_printed_keeps_the_exit_code(body, code, word):
    """Nothing is left to record when the step has returned or was refused: no interrupted record, the same exit."""
    log, calls, ran = xp2run.Phase2Log(), [], []

    def emit(text, err=False):
        calls.append(text)
        if len(calls) == 1:
            raise KeyboardInterrupt

    got, _ = _run_interrupted(lambda: ran.append(1) or body(), log, emit=emit)
    assert got == code and word in calls[-1] and not log.path.exists() and ran == [1]


@pytest.mark.parametrize("depth", [0, 1, 3, 9])
def test_a_ctrl_c_in_the_print_of_an_internal_error_leaves_one_record(depth):
    """The record is in the log when its text is printed. The end is raised again with its first traceback, so the
    second writing is the same record ("where" holds the last eight frames) at every depth of the failing call."""
    log, calls = xp2run.Phase2Log(), []

    def fail(n):
        if n:
            return fail(n - 1)
        raise RuntimeError("boom")

    def emit(text, err=False):
        calls.append(text)
        if len(calls) == 1:
            raise KeyboardInterrupt

    code, _ = _run_interrupted(lambda: fail(depth), log, emit=emit)
    assert code == 3 and [e["kind"] for e in _events(log)] == ["internal_error"], _events(log)
    assert calls[-1] == "internal error at step pass-t: RuntimeError: boom"


def test_a_record_written_again_in_a_later_second_is_one_record(monkeypatch):
    """The second writing has another time and another power mode than the first one, which had reached the log: it is
    the same end all the same (strip_volatile)."""
    log, clock = xp2run.Phase2Log(), iter(range(60))
    monkeypatch.setattr(xrun, "_utc", lambda: f"2026-12-15T10:00:{next(clock):02d}Z")
    hits = _interrupt_at(monkeypatch, log, "appended")
    code, _ = _run_interrupted(_raise(xrun.RunStop("a stop", record_fields={"reason": "item8_grid"})), log)
    assert code == 4 and hits == ["appended"] and next(clock) >= 2  # the record was made twice, at two times
    assert [(e["kind"], e["reason"]) for e in _events(log)] == [("stop", "item8_grid")]


def test_the_same_stop_after_its_release_is_a_new_stop():
    """Only what this run has written counts as its record: a stop like an earlier one that the author has released
    is written again and holds."""
    log, body = xp2run.Phase2Log(), _raise(xrun.RunStop("a stop", record_fields={"reason": "item8_grid"}))
    assert _run_interrupted(body, log)[0] == 4
    log.release(0, reason="the author's answer", fix="none needed")
    assert log.open_holds() == []
    assert _run_interrupted(body, log)[0] == 4
    assert [e["kind"] for e in _events(log)] == ["stop", "release", "stop"]
    assert [h["index"] for h in log.open_holds()] == [2]


def test_the_text_shown_at_once_after_a_late_ctrl_c_is_scrubbed(tmp_path, monkeypatch):
    """Rail 8: the text of the end in the messages of a late Ctrl-C holds no absolute path and no link."""
    log = xp2run.Phase2Log()
    _interrupt_at(monkeypatch, log, "stamp", times=2)
    link = "https" + SEP + "h.invalid/q"
    _, out = _run_interrupted(_raise(xrun.RunStop(f"odd file {tmp_path / 'x.npz'} from {link}")), log)
    assert len(out) == 2 and all("odd file x.npz from <link>" in text for text, _ in out), out
    assert str(tmp_path) not in str(out) and SEP not in str(out)


@contextlib.contextmanager
def _waits_for_workers(exc):
    """A with block whose clean-up waits, as a pool of worker threads does; ``exc`` is raised while it waits."""
    try:
        yield
    finally:
        raise exc


def _unwinds(end, how: str):
    """A body that ends with ``end`` and gets a Ctrl-C while it unwinds from it."""
    def body():
        if how == "with":
            with _waits_for_workers(KeyboardInterrupt()):
                raise end
        try:
            raise end
        finally:
            if how == "signal":
                signal.raise_signal(signal.SIGINT)
            elif how == "nested":  # the clean-up fails too, and the Ctrl-C comes while that is handled
                try:
                    raise OSError("a worker is gone")
                except OSError:
                    raise KeyboardInterrupt
            raise KeyboardInterrupt
    return body


@pytest.mark.parametrize("how", ["finally", "with", "nested", "signal"])
def test_a_ctrl_c_while_the_body_unwinds_from_a_stop_keeps_the_stop(how):
    """The step has met its stop and waits in clean-up code (a finally block, worker threads) when Ctrl-C comes: the
    stop is the end of the step, with its record, its hold and exit 4, never an interrupted run that may resume."""
    log = xp2run.Phase2Log()
    end = xrun.RunStop("n_valid differs from item 8", record_fields={"reason": "item8_value_counts", "scene": "t1"})
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code, out = _run_interrupted(_unwinds(end, how), log)
    finally:
        signal.signal(signal.SIGINT, before)
    assert code == 4 and [(e["kind"], e["reason"], e["scene"]) for e in _events(log)] == [
        ("stop", "item8_value_counts", "t1")]
    assert [h["index"] for h in log.open_holds()] == [0] and "resumes" not in str(out)
    assert out[-1] == ("stop for the author at step pass-t: n_valid differs from item 8", True)


@pytest.mark.parametrize("make, code, kind, reason", [
    (lambda s: s.x_g0x.RuleStop("the walk stopped"), 4, "stop", "t_walk"),
    (lambda s: s.xphase1.Disagreement("counts differ", []), 4, "stop", "disagreement"),
    (lambda s: s.xlabels.LabelValueError("no column"), 4, "stop", "LabelValueError"),
    (lambda s: xrun.DiskPause(guard="start", step="pass-t", free=1, planned=0, required=2), 3, "interrupted", None),
    (lambda s: xrun.RunRefused("an open hold"), 3, "interrupted", None),
    (lambda s: RuntimeError("boom"), 3, "interrupted", None)],
    ids=["rule_stop", "disagreement", "label_value", "disk_pause", "refused", "internal_error"])
def test_only_a_stop_outlives_a_ctrl_c_in_the_clean_up(side, make, code, kind, reason):
    """Every exception that maps to a stop counts; an end without a hold stays an interrupted run."""
    log = xp2run.Phase2Log()
    got, _ = _run_interrupted(_unwinds(make(side), "finally"), log)
    (rec,) = _events(log)
    assert (got, rec["kind"], rec.get("reason")) == (code, kind, reason)


def test_a_stop_already_in_the_log_is_not_written_again_after_a_ctrl_c_in_the_clean_up():
    log = xp2run.Phase2Log()

    def body():
        try:
            log.append_event(xrun.stop_record("pass-t", "changed_on_rerun"))
            raise xrun.RunStop("changed", record_written=True)
        finally:
            raise KeyboardInterrupt

    code, out = _run_interrupted(body, log)
    assert code == 4 and [e["kind"] for e in _events(log)] == ["stop"] and "changed" in out[-1][0]


@pytest.mark.parametrize("body, code", [
    (lambda: (0, "all scenes done"), 0), (lambda: (4, "a stop already logged"), 4),
    (_raise(xrun.RunRefused("an open hold")), 2), (_raise(xroot.DataAccessRefused("the data root")), 2),
    (_raise(xrun.RunStop("changed", record_written=True)), 4)],
    ids=["done", "stopped", "refused", "data_refused", "stop_written"])
def test_a_second_ctrl_c_while_the_summary_is_printed_keeps_the_exit_code_too(body, code):
    """An end that leaves no record of its own has nothing to lose: the last message says how the step ended and asks
    for nothing, and the exit code is its own."""
    log, calls = xp2run.Phase2Log(), []

    def emit(text, err=False):
        calls.append(text)
        if len(calls) <= 2:
            raise KeyboardInterrupt

    got, _ = _run_interrupted(body, log, emit=emit)
    assert got == code and len(calls) == 3 and not log.path.exists()
    assert f"step pass-t had ended with exit code {code}" in calls[-1], calls[-1]
    assert "could not be written" not in calls[-1] and "ask the author" not in calls[-1]


def test_the_end_records_read_env_when_they_are_written():
    """``env`` may be filled by the step's preflight after guarded_main was called (the contract for code round R4b)."""
    log, env = xp2run.Phase2Log(), {}

    def body(end):
        def run():
            env["environment"] = {"python": "3.12"}
            raise end
        return run

    for end, code, kind in ((xrun.RunStop("a stop"), 4, "stop"), (RuntimeError("boom"), 3, "internal_error"),
                            (KeyboardInterrupt(), 3, "interrupted")):
        env.clear()
        got, _ = _run_interrupted(body(end), log, env=env)
        rec = _events(log)[-1]
        assert got == code and rec["kind"] == kind and rec["environment"] == {"python": "3.12"}


# ------------------------------------------------------------------ the log lock (DEC22 item 11), with the real x_g0x


def _try_lock(lock: Path) -> int:
    """A descriptor holding a shared lock of ``lock``, or -1 when another descriptor holds the exclusive one. It is
    shared, so that a writer that took only a shared lock would neither be seen here nor wait for it."""
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return -1
    return fd


def test_guarded_main_writes_its_records_under_the_real_log_lock(side):
    """Seam of xp2run and x_g0x: the end record of guarded_main waits while another process (here another descriptor)
    holds the lock of the T log, is written once the lock is free, and the lock is free again afterwards, after a
    stop, an internal error and an interrupt alike; the lock file stays beside the log and stays empty."""
    path, log = _public_log(), xp2run.Phase2Log()
    before = _seed_g0x(path)
    lock = side.x_g0x.lock_path(path)
    held = _try_lock(lock)
    assert held >= 0
    codes: list = []

    def stop():
        raise xrun.RunStop("a stop", record_fields={"reason": "item8_grid"})

    t = threading.Thread(target=lambda: codes.append(
        xp2run.guarded_main("pass-t", stop, log=log, emit=lambda text, err=False: None)), daemon=True)
    try:
        t.start()
        t.join(0.5)
        assert t.is_alive() and codes == [] and "phase2" not in json.loads(path.read_text(encoding="utf-8"))
    finally:
        os.close(held)
    t.join(10)
    assert not t.is_alive() and codes == [4] and [e["kind"] for e in _events(log)] == ["stop"]

    def crash():
        raise RuntimeError("boom")

    def interrupt():
        raise KeyboardInterrupt

    for body, kind in ((crash, "internal_error"), (interrupt, "interrupted")):
        assert xp2run.guarded_main("pass-t", body, log=log, emit=lambda text, err=False: None) == 3
        assert _events(log)[-1]["kind"] == kind
        fd = _try_lock(lock)
        assert fd >= 0, kind
        os.close(fd)
    assert lock.stat().st_size == 0 and json.loads(path.read_text(encoding="utf-8"))["g0x"] == before
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name, lock.name]


def test_a_g0x_write_and_a_phase2_write_never_lose_each_other(side):
    """DEC22 item 11 end to end: while x_g0x.update_log is between its read and its replace, a Phase2Log write of the
    same file waits; both changes are in the file afterwards."""
    path, log = _public_log(), xp2run.Phase2Log()
    _seed_g0x(path)
    inside, done = threading.Event(), threading.Event()
    waited = []

    def slow(sec):  # the log was read: a writer that does not wait writes now and is lost at the replace
        inside.set()
        waited.append(not done.wait(0.5))
        sec["late"] = 1

    def phase2():
        inside.wait(10)
        log.append_event(xrun.make_record("member_log", step="pass-t"))
        done.set()

    t = threading.Thread(target=phase2, daemon=True)
    t.start()
    side.x_g0x.update_log(path, slow)
    t.join(10)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert not t.is_alive() and waited == [True] and data["g0x"]["late"] == 1
    assert [e["kind"] for e in data["phase2"]["events"]] == ["member_log"]


def test_a_lock_path_that_is_a_link_is_a_refusal_of_phase_2_too(side, tmp_path):
    """The refusal of the lock (a link at the lock path: x_g0x.Refused, passed on by the log as a RunRefused) is exit 2
    through guarded_main when the step's own write meets it, with nothing written; a stop whose record meets it is
    reported with exit 3, never passed over."""
    path, log = _public_log(), xp2run.Phase2Log()
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "target").write_bytes(b"")
    os.symlink(tmp_path / "target", side.x_g0x.lock_path(path))
    out: list = []

    def writes():
        log.append_event(xrun.make_record("member_log", step="pass-t"))
        return 0, "done"

    assert xp2run.guarded_main("pass-t", writes, log=log, emit=lambda text, err=False: out.append(text)) == 2
    assert out[-1].startswith("refused at step pass-t: ") and "lock file" in out[-1] and not path.exists()

    def stop():
        raise xrun.RunStop("a stop", record_fields={"reason": "item8_grid"})

    assert xp2run.guarded_main("pass-t", stop, log=log, emit=lambda text, err=False: out.append(text)) == 3
    assert "stop for the author at step pass-t" in out[-1] and "could not be written: RunRefused" in out[-1]
    assert not path.exists() and (tmp_path / "target").read_bytes() == b""


def test_a_phase2_disk_breach_is_a_pause_with_its_record_and_exit_3():
    """QA16 (a): a compute step guarded by xrun.start_guard on a phase-2 root (63 GiB after the planned write)
    pauses with exit 3 and a disk_pause record in the phase2 section (power stamped), never a hold; at exactly
    63 GiB it runs; the g0x section of the T log is untouched."""
    path = _public_log()
    before = _seed_g0x(path)
    log = xp2run.Phase2Log()
    planned = 5 * GiB

    def step(free):
        def body():
            xrun.start_guard(xp2run.t_cache_root(), planned, step="pass-t", reader=lambda p: free)
            return 0, "done"
        return body

    out: list = []
    assert xp2run.guarded_main("pass-t", step(planned + 63 * GiB - 1), log=log,
                               emit=lambda t, err=False: out.append(t)) == 3
    rec = _events(log)[-1]
    assert rec["kind"] == "disk_pause" and rec["guard"] == "start" and rec["step"] == "pass-t"
    assert rec["free_bytes"] == planned + 63 * GiB - 1 and rec["planned_bytes"] == planned
    assert rec["required_free_after_bytes"] == 63 * GiB and rec["power"]["powermode"] == "2"
    assert log.open_holds() == [] and "pausing" in out[-1]
    assert xp2run.guarded_main("pass-t", step(planned + 63 * GiB), log=log, emit=lambda t, err=False: None) == 0
    assert len(_events(log)) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["g0x"] == before


def test_pre_write_check_boundary_in_phase2():
    """The pre-write check before each phase-2 file: free - planned == 60 GiB passes, one byte less pauses."""
    log = xp2run.Phase2Log()
    planned = 300 << 20

    def body(free):
        def run():
            xrun.pre_write_check(xp2run.d_cells_root(generation=1), planned, step="d-cells cfar_cells_400",
                                 reader=lambda p: free)
            return 0, "written"
        return run

    assert xp2run.guarded_main("d-cells", body(planned + 60 * GiB), log=log, emit=lambda t, err=False: None) == 0
    assert xp2run.guarded_main("d-cells", body(planned + 60 * GiB - 1), log=log,
                               emit=lambda t, err=False: None) == 3
    rec = _events(log)[-1]
    assert rec["kind"] == "disk_pause" and rec["guard"] == "pre_write" and rec["step"] == "d-cells cfar_cells_400"
    assert log.open_holds() == []


# ------------------------------------------------------------------ imports and source rails


def _all_imports(path: Path) -> set:
    """Every module an import statement of ``path`` names (function-level imports included): "x" for "import x",
    the package module for "from . import x" and "from sarscreen import x"."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            parts = mod.split(".")
            if n.level == 1:
                out.update([parts[0]] if mod else [a.name for a in n.names])
            elif parts[0] == "sarscreen":
                out.update([parts[1]] if len(parts) > 1 else [a.name for a in n.names])
            else:
                out.add(parts[0])
    return out


def test_xp2run_imports_neither_xnet_nor_timing_nor_the_label_code():
    """DEC21 decision 6 and C5: the power and machine readers are new phase-2 code (xnet and timing.py unchanged
    and not imported); xp2run imports no label module, no learning code and no xexit; the script-side modules are
    imported at call time only (M17)."""
    names = _all_imports(SRC_FILE)
    for banned in ("xnet", "timing", "xlabels", "xp2labels", "torch", "ultralytics", "xexit", "xp2cache",
                   "x_phase1", "xdetect", "pandas", "cv2"):
        assert banned not in names, banned
    tree = ast.parse(SRC_FILE.read_text(encoding="utf-8"))
    top = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            top.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            top.update([a.name for a in n.names] if n.level == 1 else [(n.module or "").split(".")[0]])
    assert not top & {"x_g0x", "x_holds", "x_draw", "x_download", "x_cachelist", "x_tcachelist", "xphase1"}


def test_xp2run_imports_from_src_alone_without_the_script_side(tmp_path):
    """M17: sarscreen.xp2run imports in an isolated interpreter from src alone, without x_g0x (pandas, cv2) or any
    other script, so its constants, roots, power-mode and producer tests stay light."""
    src = ROOT / "src"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sarscreen.xp2run as r; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('conftest', '_gateplugin', 'x_holds', "
            "'x_g0x', 'x_download', 'x_draw', 'x_cachelist', 'x_tcachelist', 'x_phase1', 'pandas', 'cv2', 'torch', "
            "'ultralytics') or m in ('sarscreen.xnet', 'sarscreen.timing', 'sarscreen.xlabels', "
            "'sarscreen.xphase1', 'sarscreen.xg0x')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(src)], cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


def test_importing_this_file_stays_light(tmp_path):
    """DEC11 decision 13 and M17 for the tests: importing this module in an isolated interpreter (src, scripts and
    tests on the path, as tests/conftest.py puts them) loads no pandas, no cv2, no torch, no label code and no script
    but x_tcachelist with its x_cachelist, so the constants, roots, power-mode and producer tests stay light; the
    others take the script side from the fixture ``side``."""
    code = ("import sys; sys.path[:0] = sys.argv[1:]; import test_xp2run; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('pandas', 'cv2', 'torch', 'ultralytics') "
            "and '.' not in m or m.startswith('x_') or m in ('sarscreen.xnet', 'sarscreen.xlabels', "
            "'sarscreen.xphase1', 'sarscreen.xg0x')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT / "src"), str(ROOT / "scripts"),
                        str(ROOT / "tests")], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "['x_cachelist', 'x_tcachelist']", (r.stdout, r.stderr)


def test_xp2run_source_rails():
    """Rail 6 and the data-blindness scans (M14): ASCII, no em-dash, no link, no real data or list folder name, no
    absolute user path."""
    text = SRC_FILE.read_text(encoding="utf-8")
    assert text.isascii() and chr(0x2014) not in text and SEP not in text
    for banned in ("data" + "/xview3", "xview3" + "_lists", "/" + "Users/", "~" + "/"):  # never written whole here
        assert banned not in text, banned
