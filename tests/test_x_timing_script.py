"""scripts/x_timing.py (code round R7 of xview3_dev/PHASE2_PLAN.md, P2-10 and P2-11; R7_SHEET.md sections 6, 7 and 8.3;
DEC20 QD1 to QD9, DEC21, DEC31): the speed test from the sealed caches and the result files of x_calib.py to the session
files, the decisions, the CPU run, the GFLOPs and their records.

The world is world R of tests/test_x_table1_script.py after the three commands of x_calib.py, with the decisions record
of x_table1.py decide put in by hand, the timing subset in its t_sets record and stand-in rasters for the 10 timing
scenes. ``x_outcome.start`` is the hand-made context of tests/test_x_calib_script.py with a synthetic gate and the
machine of rule section 8.9. Every reader of the machine is a stand-in: a fake clock that the fake sleep moves on, the
load, the thread counts, ps and top through xp2run.SYSTEM_RUN, pmset through x_phase2.COND_RUN. The timed pipelines are
stand-ins that give known stage times; the harness (sarscreen.xsession) and the expected values (sealed caches, Table I
keep sets) are the real ones. The last test runs the real guard and token in the raster world. No torch, no network, no
sleep, no reading of the machine.
"""

import ast
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import conftest
import test_x_calib_script as cs
import test_x_phase2_script as ps
import test_x_table1_script as t1
import test_x_tcachelist as tl
import test_x_tlabels_script as lt
import test_xp2table as table
import x_calib
import x_outcome
import x_phase2
import x_timing
from _xstandin import SW_VERS, run_child, standin_sw_vers as sw_vers  # the R7 text and runner (DEC33 item 3)
from sarscreen import (calibrate, rule_v3, timing, xnet, xp1cache, xp2calib, xp2labels, xp2run, xp2table, xroot, xrun,
                       xtiming)
from test_x_calib_script import larger_d, made as files_r, route  # noqa: F401
from test_x_table1_script import calibrated, made, world_r  # noqa: F401
from test_x_tlabels_script import opened  # noqa: F401
from test_xp2calib import CX3, G, T

PROJECT = Path(__file__).resolve().parents[1]
CHILD = Path(__file__).resolve().parent / "_xtiming_child.py"
REAL_CHECK = xtiming.check_outputs
LEARNED_GRID = {"5": "CLS800", "5b": "CLS400", "6": "DET2", "6b": "DET4"}  # the sealed grid of each learned row
SOURCE = (PROJECT / "scripts/x_timing.py").read_text(encoding="utf-8")
GiB = 1024 ** 3
T10 = T[:10]  # the timing subset of world R: the first 10 scenes of T
PLACE_CX3 = T10.index(CX3) + 1  # 6
COMMANDS = ("preflight", "session", "decide", "cpu", "gflops", "verify")
KIND = {"session": "timing_session", "decide": "timing_decisions", "cpu": "timing_cpu", "gflops": "timing_gflops",
        "verify": "timing_verify"}
RASTERS = ("VV_dB.tif", "VH_dB.tif", "bathymetry.tif")
WEIGHTS = ("x_scls_800.pt", "x_scls_400.pt", x_phase2.DETECTOR_FILE)
LOCKED = "an MPS job or a timing session holds the lock: give this command after it"
FACTORS = (1.0, 2.0, 0.5, 4.0, 0.25)  # the five rounds of a (row, place): the median is the base time
T_ID = re.compile(r"\bt\d\d\b")


# ------------------------------------------------------------------ the world


@pytest.fixture(scope="module", autouse=True)
def _no_sw_vers_and_no_load():
    """Before every other fixture of this module (the worlds of the route test included, whose x_outcome.start reaches
    xrun.macos_build through xp2run.run_environment, and whose MPS lock reads the load): sw_vers and the machine's
    load are stand-ins, so no test of this file runs sw_vers or reads the load."""
    real = xrun.macos_build

    def refuse(argv, **kw):
        raise AssertionError(f"a test of tests/test_x_timing_script.py reached subprocess.run of {argv!r}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xrun, "macos_build", lambda *, run=None: real(run=run or sw_vers))
        mp.setattr(os, "getloadavg", lambda: (1.0, 1.0, 1.0))
        mp.setattr(subprocess, "run", refuse)
        yield


@pytest.fixture(scope="module")
def timed(calibrated, tmp_path_factory):  # noqa: F811
    """World R after gate-v, e1 and designs, with the decisions record of x_table1.py decide (by hand: its verdicts do
    not matter here, entry 33 (j)) and the timing subset in the t_sets record."""
    top = tmp_path_factory.mktemp("x_timing_world")
    with pytest.MonkeyPatch.context() as mp:
        cs.copied(*calibrated, top / "proj", mp)
        t1.edit(lambda s: s["t_sets"].update(timing=list(T10)) or s.update(decisions={G: {"files": {}, "k2": False}}))
    yield top / "proj", calibrated[1]
    tl._set_modes(top, 0o644, 0o755)


class Machine:
    """The machine of one test: a fake clock that sleep moves on, the 1-minute load, the thread counts, ps and top."""

    def __init__(self):
        self.now, self.load, self.threads, self.calls = 1000.0, 1.0, (10, 14), []
        self.ps_ok, self.project_ps, self.powermode, self.chip, self.build = True, [], "2", "Apple M4 Pro", "26B131"

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def loadavg(self):
        return self.load, self.load, self.load

    def set_threads(self, n=rule_v3.TIMING_THREADS):
        self.calls.append(("set_threads", n))

    def thread_counts(self):
        return self.threads

    def nnpack_off(self):
        self.calls.append("nnpack_off")
        return lambda: self.calls.append("nnpack_check")

    def weights_loader(self, path, *, sha256, device):
        tag = {"x_scls_800.pt": "800", "x_scls_400.pt": "400"}[path.name]
        self.calls.append(("loaded", tag, {n: os.environ.get(n) for n in xp2run.MPS_LIMITS}))
        return Scls(tag, device, sha256, lambda x: self.calls.append("forward"))

    def detector_factory(self, path, *, sha256, input_size, device, runs_root):
        return Det(input_size, device, sha256, self.calls)

    def system(self, argv):
        argv = list(argv)
        if argv == list(x_timing.PS):
            self.calls.append("ps")
            lines = [f"{os.getpid()} {os.getppid()} python -I -m pytest -q", "1 0 /sbin/launchd"]
            more = self.project_ps.pop(0) if self.project_ps else []
            return (0, "\n".join(lines + more) + "\n") if self.ps_ok else (1, "")
        if argv == list(x_timing.TOP):
            self.calls.append("top")
            return 0, " 12.5 /usr/libexec/mediaanalysisd\n  3.0 /usr/sbin/cfprefsd\n"
        if argv == [xp2run.PMSET, "-g"]:
            return 0, f"System-wide power settings:\nCurrently in use:\n powermode            {self.powermode}\n"
        if argv == [xp2run.SYSCTL, "-n", "machdep.cpu.brand_string"]:
            return 0, self.chip + "\n"
        return conftest._synthetic_system(xp2run)(argv)

    def sw_vers(self, argv, **kw):
        return SimpleNamespace(returncode=0, stdout=SW_VERS.replace("26B131", self.build), stderr="")


class Pipes:
    """xtiming.make_pipelines in place of the real one: each row gives stage times of a quarter of its total, the base
    time of (row, place) times the factor of its round; a warm-up takes 1,024 s. ``fail(row, scene, n)`` runs before
    the times (n: the round, -1 for a warm-up)."""

    def __init__(self, base=None, fail=None):
        self.base = base or {r: {k: 1.0 for k in range(1, 11)} for r in xtiming.TIMED_ROWS}
        self.fail, self.calls, self.made = fail, [], []
        self.output = lambda row, place: SimpleNamespace(row=row)

    def __call__(self, nets, *, gate, sync):
        self.made.append((nets, gate, sync))
        self.calls = []
        return {r: self.fn(r, nets) for r in xtiming.TIMED_ROWS}

    def fn(self, row, nets):
        def run(scene):
            n = self.calls.count((row, scene.place)) - (scene.place == 1)
            self.calls.append((row, scene.place))
            if self.fail is not None:
                self.fail(row, scene, n)
            nets.det896.predict(None)  # one forward of a network per run
            t = 1024.0 if n < 0 else self.base[row][scene.place] * FACTORS[n]
            return self.output(row, scene.place), {"decode": t / 4, "screen": t / 4, "detector": t / 4,
                                                         "merge": t / 4, "total": t}
        return run


def check_outputs(row, out, expected):
    return {"exact": {"L": True}, "logged": {"dets_equal": True}}


@dataclasses.dataclass(frozen=True)
class Scls:
    """A loaded S-CLS model as xnet.load_scls_weights gives it (the fields that the script and Nets.checked read)."""

    tag: str
    device: str
    sha: str
    model: object


@dataclasses.dataclass
class Det:
    size: int
    device: str
    sha: str
    calls: list

    def predict(self, images):
        self.calls.append("forward")
        return []


def world(source, base, mp, pipes=None):
    """A copy of ``source`` (project, phase1) in ``base``, with x_timing.py behind ``run``, its stand-ins and a lock
    folder of its own; ``w.root`` holds the rasters of the 10 timing scenes."""
    proj = base / "proj"
    w = cs.copied(*source, proj, mp)
    w.base, w.m, w.pipes, w.root = base, Machine(), pipes or Pipes(), base / "data"
    w.run = lambda *argv: x_timing.main([str(a) for a in argv], project=proj)
    w.lock = base / "locks" / ".mps_lock"
    w.lock.parent.mkdir()
    for sid in T10:
        folder = w.root / rule_v3.T_SPLIT / sid
        folder.mkdir(parents=True)
        for name in RASTERS:
            (folder / name).write_bytes(f"{sid} {name}".encode())
    w.phase1["events"][1]["cache_hashes"]["files"].update({f"weights/{f}": f"{k}" * 64 for k, f in enumerate(WEIGHTS)})
    start = w.start

    def real_start(args, project, log, env):
        ctx, token = start(args, project, log, env)
        ctx.gate = xroot.synthetic_gate(w.root)
        ctx.env.update(machine=xp2run.read_machine(), macos=xrun.macos_build(run=w.m.sw_vers))
        return ctx, token
    mp.setattr(x_outcome, "start", real_start)
    mp.setattr(xrun, "DEFAULT_ULTRALYTICS_CONFIG", conftest.SESSION_ULTRALYTICS_CONFIG)
    mp.setattr(xrun, "DEFAULT_ULTRALYTICS_RUNS", conftest.SESSION_ULTRALYTICS_RUNS)
    for name in (*xp2run.MPS_LIMITS, *ps.YOLO_VARIABLES):
        mp.setenv(name, os.environ.get(name, ""))
    mp.setattr(xnet, "DEFAULT_MPS_LOCK", str(w.lock))
    mp.setattr(os, "getloadavg", w.m.loadavg)  # read by the conditions of the MPS lock
    for name, value in (("DEVICE", "mps"), ("WEIGHTS_LOADER", w.m.weights_loader),
                        ("DETECTOR_FACTORY", w.m.detector_factory), ("COND_RUN", ps.power())):
        mp.setattr(x_phase2, name, value)
    for name, value in (("LOADAVG", w.m.loadavg), ("CLOCK", w.m.clock), ("SLEEP", w.m.sleep),
                        ("SET_THREADS", w.m.set_threads), ("THREADS", w.m.thread_counts), ("SYNC", lambda: None),
                        ("NNPACK_OFF", w.m.nnpack_off)):
        mp.setattr(x_timing, name, value)
    mp.setattr(xp2run, "SYSTEM_RUN", w.m.system)
    mp.setattr(xp2run, "mps_ready", lambda device: w.m.calls.append(("mps_ready", device)))
    mp.setattr(xp2run, "mps_facts", lambda device: {"device": device, "recommended_max_bytes": 32 * GiB,
                                                    **{n: os.environ.get(n) for n in xp2run.MPS_LIMITS}})
    mp.setattr(xtiming, "make_pipelines", w.pipes)
    mp.setattr(xtiming, "check_outputs", check_outputs)
    w.lines = lambda name: [json.loads(x) for x in (w.folder() / name).read_text().splitlines() if x.strip()]
    w.events = lambda: w.section()["events"]
    return w


@pytest.fixture
def w(timed, tmp_path, monkeypatch):
    yield world(timed, tmp_path, monkeypatch)
    tl._set_modes(tmp_path, 0o644, 0o755)


def after(steps, source="timed"):
    """A fixture of the module: the project after ``steps(world)`` on ``source``, made once (the tests take copies)."""
    @pytest.fixture(scope="module")
    def once(request, tmp_path_factory):
        made_before = request.getfixturevalue(source)
        top = tmp_path_factory.mktemp("x_timing_after")
        with pytest.MonkeyPatch.context() as mp:
            steps(world(made_before, top, mp))
        yield top / "proj", made_before[1]
        tl._set_modes(top, 0o644, 0o755)
    return once


def copy_of(source):
    @pytest.fixture
    def one(request, tmp_path, monkeypatch):
        yield world(request.getfixturevalue(source), tmp_path, monkeypatch)
        tl._set_modes(tmp_path, 0o644, 0o755)
    return one


def ran(w, *argv, code=0):
    got = w.run(*argv)
    assert got == code, (argv, got, w.events()[-3:])
    return w


def session_name(w, kind="timing_session"):
    return w.record(kind)["session_file"]


def refused(w, capsys, text, *argv):
    """Exit 2 with ``text``; no record, no event and no file changed but the C-X3 contour file of sheet section 3.4,
    which session and cpu write before their conditions."""
    before = w.state()
    capsys.readouterr()
    code, err = w.run(*argv), capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    def other(files):
        return {p: v for p, v in files.items() if not p.name.startswith("timing_contour_")}
    files, section = w.state()
    assert section == before[1] and other(files) == other(before[0])
    return err


def stopped(w, *argv):
    """Exit 4 with one stop event among the new events (the lock's events around it), returned."""
    n = len(w.events())
    assert w.run(*argv) == 4
    (event,) = [e for e in w.events()[n:] if e["kind"] == "stop"]
    assert event["step"] == argv[0] and w.events()[-1] is not None
    return event


def lock_cycle(w, n_before):
    """The events after ``n_before``: the lock was taken and given back, and its folder is gone."""
    kinds = [(e["kind"], e.get("event")) for e in w.events()[n_before:]]
    assert ("mps_lock", "acquire") in kinds and ("mps_lock", "release") in kinds, kinds
    assert kinds.index(("mps_lock", "acquire")) < kinds.index(("mps_lock", "release"))
    assert not os.path.lexists(w.lock)
    return kinds


def by_place(values):
    return {r: {k: float(v) for k, v in enumerate(values[r] if isinstance(values[r], list) else [values[r]] * 10, 1)}
            for r in values}


#: base times (seconds) of the decide world: S_9 = 80 / 20 = 4, rows 5b and 6 tie as the fastest learned row
DECIDE = by_place({**dict.fromkeys(xtiming.TIMED_ROWS, 16.0), "2": 8.0, "9": 2.0, "5": 4.0, "5b": [1.0, 3.0] * 5,
                   "6": [3.0, 1.0] * 5, "6b": 6.0})
#: row 4 faster than row 2 on exactly 7 of 10 scenes with the smaller sum, every other row slower: a K1 kill
KILL = by_place({**dict.fromkeys(xtiming.TIMED_ROWS, 16.0), "2": 8.0, "4": [1.0] * 7 + [16.0] * 3})
#: a K1 kill alone: row 9 faster than row 2 on 7 places and equal on 3 (S_9 80 / 38, per scene at least 1.0: E2
#: secondary; E2 primary needs row 9 faster on every place, so it never meets a K1 kill), every other K1 row slower
K1_ONLY = by_place({**dict.fromkeys(xtiming.TIMED_ROWS, 16.0), "2": 8.0, "9": [2.0] * 7 + [8.0] * 3})
#: E2 "not met" alone (S_9 = 0.5) while row 4 survives K1
E2_ONLY = by_place({**dict.fromkeys(xtiming.TIMED_ROWS, 16.0), "2": 8.0, "4": 1.0})
#: S_9 = 1.99996 with the smallest per-scene speed-up 1.49996 (E2 secondary; review finding C4), and the learned rows
#: 5 and 5b whose sums are equal in floats (1.0) but not exactly: ten times Fraction(0.1) is above 1, the halves of
#: row 5b sum to 1 exactly (QD9; review finding RB-10)
NEAR = by_place({**dict.fromkeys(xtiming.TIMED_ROWS, 1.0), "9": [1 / 1.49996] + [(10 / 1.99996 - 1 / 1.49996) / 9] * 9,
                 "5": 0.1, "5b": [0.5 ** k for k in range(1, 10)] + [0.5 ** 9]})


def sessioned_with(base):
    return lambda w: (setattr(w.pipes, "base", base), ran(w, "session"))


sessioned = after(sessioned_with(DECIDE))
killed_session = after(sessioned_with(KILL))
k1_only_session, e2_only_session, near_session = (after(sessioned_with(b)) for b in (K1_ONLY, E2_ONLY, NEAR))
decided = after(lambda w: ran(w, "decide"), "sessioned")
all_four = after(lambda w: (stub_gflops(w.mp), ran(w, "cpu"), ran(w, "gflops")), "decided")
after_session, after_decide, after_four = copy_of("sessioned"), copy_of("decided"), copy_of("all_four")
after_k1_only, after_e2_only, after_near = (copy_of(s) for s in ("k1_only_session", "e2_only_session", "near_session"))


# ------------------------------------------------------------------ the command line and the source


def test_the_five_records_of_x_outcome_and_the_runners():
    assert {k: v for k, v in x_outcome.COMMANDS.items() if v.startswith("x_timing.py ")} == {
        "timing_session": "x_timing.py session", "timing_decisions": "x_timing.py decide",
        "timing_cpu": "x_timing.py cpu", "timing_gflops": "x_timing.py gflops", "timing_verify": "x_timing.py verify"}
    assert tuple(x_timing.RUNNERS) == COMMANDS
    assert xrun.R7_RECORD_KINDS == (*KIND.values(), "timing_void")
    for cmd in COMMANDS:
        assert x_timing._parser().parse_args([cmd]).root is None
        assert x_timing._parser().parse_args([cmd, "--root", "/x"]).root == Path("/x")


@pytest.mark.parametrize("argv", [(), ("session", "--supersede"), ("cpu", "--rows", "2"), ("time",),
                                  ("preflight", "--go-ahead-after-kill", "2026-12-20T11:30:00Z")])
def test_another_option_or_command_is_refused(w, capsys, argv):
    assert w.run(*argv) == 2 and w.calls == []


def test_the_source():
    tree = ast.parse(SOURCE)
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body")
    assert [ast.unparse(n) for n in body.body[:2]] == [
        "if os.path.lexists(xnet.mps_lock_path(None)):\n    raise xrun.RunRefused(LOCKED)",
        "xroot.verify_freeze(project)"]
    hooks = {n.targets[0].id: ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name)}
    assert {k: hooks[k] for k in ("LOADAVG", "SLEEP", "CLOCK", "SET_THREADS", "SYNC", "NNPACK_OFF", "THREADS", "PS",
                                  "TOP")} == {
        "LOADAVG": "os.getloadavg", "SLEEP": "time.sleep", "CLOCK": "time.monotonic",
        "SET_THREADS": "timing.set_threads", "SYNC": "timing.mps_sync", "NNPACK_OFF": "_nnpack_off",
        "THREADS": "_threads",
        "PS": "('/bin/ps', '-A', '-o', 'pid=,ppid=,args=')", "TOP": "('/bin/ps', '-A', '-r', '-o', 'pcpu=,comm=')"}
    assert x_timing.LOCKED == LOCKED
    doc = ast.get_docstring(tree)
    assert "xroot.data_root(None)" in doc and "timed_output_differs" in doc and "kill" in doc
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"unlink", "rename", "replace", "rmtree", "remove", "rmdir", "write_text", "write_bytes"} & names
    assert "import torch" not in SOURCE.split("def _nnpack_off")[0]


# ------------------------------------------------------------------ the start of every command


@pytest.mark.parametrize("cmd", COMMANDS)
def test_the_lock_folder_is_a_refusal_before_the_freeze_and_the_start(w, capsys, cmd):
    w.lock.mkdir()
    before = w.state()
    capsys.readouterr()
    assert w.run(cmd) == 2 and LOCKED in capsys.readouterr().err
    assert w.calls == [] and w.state() == before and w.lock.is_dir()


@pytest.mark.parametrize("cmd, missing, text", [
    ("preflight", "decisions", "run x_table1.py decide first"),
    ("session", "decisions", "run x_table1.py decide first"),
    ("session", "designs", "run x_calib.py designs first"), ("decide", None, "run x_timing.py session first"),
    ("cpu", None, "run x_timing.py decide first"), ("gflops", "designs", "run x_calib.py designs first"),
    ("verify", None, "run x_timing.py session first")])
def test_a_record_that_a_command_needs_is_a_refusal(w, capsys, cmd, missing, text):
    if missing:
        t1.edit(lambda s: s.pop(missing) and None)
    cs.refused(w, capsys, text, cmd)
    assert w.calls[:2] == ["freeze", "start"] and not os.path.lexists(w.lock)


def test_a_changed_thresholds_file_is_a_stop_before_the_lock(w):
    path = w.folder() / "thresholds.json"
    path.write_bytes(path.read_bytes() + b"\n")
    n = len(w.events())
    stop = stopped(w, "session")
    assert stop["reason"] == "result_file_changed" and stop["files"][0]["name"].endswith("/thresholds.json")
    assert not [e for e in w.events()[n:] if e["kind"] == "mps_lock"] and "ps" not in w.m.calls
    assert w.record("timing_session") is None and not list(w.folder().glob("timing_*"))


# ------------------------------------------------------------------ preflight


def test_preflight_prints_the_conditions_and_writes_nothing(w, capsys):
    before = w.state()
    capsys.readouterr()
    assert w.run("preflight") == 0
    out = capsys.readouterr().out
    assert "powermode 2" in out and "other project processes: 0" in out and "load trace, minute" not in out
    assert w.state() == before and not w.lock.exists() and "top" not in w.m.calls and w.m.now == 1000.0
    assert w.record("timing_session") is None and not T_ID.search(out)


@pytest.mark.parametrize("cmd", ["preflight", "session", "cpu"])
def test_a_condition_of_the_preflight_is_a_refusal(w, capsys, cmd):
    if cmd == "cpu":
        decided_by_hand(w, "5")
    w.m.powermode = "1"
    refused(w, capsys, "powermode", cmd)
    assert not [e for e in w.events() if e["kind"] == "mps_lock"]


@pytest.mark.parametrize("what, text", [("chip", "Apple M4 Max"), ("build", "26C5")])
def test_another_machine_or_macos_build_is_a_refusal(w, capsys, what, text):
    setattr(w.m, what, text)
    err = refused(w, capsys, "rule section 8.9", "session")
    assert text in err and "ps" in w.m.calls


def test_an_unreadable_process_list_is_a_refusal(w, capsys):
    w.m.ps_ok = False
    refused(w, capsys, "the process list cannot be read", "session")


def test_another_project_process_is_a_refusal(w, capsys):
    w.m.project_ps = [[f"4242 1 python {PROJECT}/scripts/x_phase2.py pass-t"]]
    capsys.readouterr()
    assert w.run("session") == 2
    err = capsys.readouterr().err
    assert "x_phase2.py" in err and str(PROJECT) not in err and "pass-t" not in err
    assert not [e for e in w.events() if e["kind"] == "mps_lock"]


# ------------------------------------------------------------------ session: refusals


def test_a_session_on_the_cpu_is_a_refusal(w, capsys, monkeypatch):
    monkeypatch.setattr(x_phase2, "DEVICE", "cpu")
    refused(w, capsys, "mps", "session")


@pytest.mark.parametrize("place, name", [(3, "VH_dB.tif"), (1, "VV_dB.tif"), (2, "bathymetry.tif")])
def test_a_missing_file_of_a_timing_scene_is_a_refusal_naming_its_place(w, capsys, place, name):
    (w.root / rule_v3.T_SPLIT / T10[place - 1] / name).unlink()
    capsys.readouterr()
    assert w.run("session") == 2
    err = capsys.readouterr().err
    assert f"timing scene {place}" in err and name in err and "x_phase2.py check --rasters" in err
    assert not T_ID.search(err) and not list(w.folder().glob("timing_*"))


def test_a_reader_error_naming_a_timing_scene_prints_class_and_place_only(w, capsys, monkeypatch):
    real = x_timing.x_tlabels._sealed

    def sealed(reader, sid, kind):
        if kind == "official" and sid == T10[2]:
            raise ValueError(f"{sid}: the official cache is damaged")
        return real(reader, sid, kind)
    monkeypatch.setattr(x_timing.x_tlabels, "_sealed", sealed)
    capsys.readouterr()
    assert w.run("session") == 3
    said = "".join(capsys.readouterr()) + json.dumps(w.events()[-1])
    assert w.events()[-1]["kind"] == "internal_error" and "ValueError at" in said
    assert not T_ID.search(said) and str(w.base) not in said and not list(w.folder().glob("timing_session_*"))


def test_the_cx3_scene_needs_no_bathymetry(w):
    (w.root / rule_v3.T_SPLIT / CX3 / "bathymetry.tif").unlink()
    ran(w, "session")


def test_a_trace_at_1_5_is_a_refusal_and_1_49_passes(w, capsys):
    w.m.load = 1.5
    refused(w, capsys, "postpone and ask the author", "session")
    assert w.m.calls.count("top") == 11 and not [e for e in w.events() if e["kind"] == "mps_lock"]
    w.m.load = 1.49
    ran(w, "session")


def test_two_sessions_void_for_the_thread_count_are_a_refusal(w, capsys):
    for n in (1, 2):
        w.m.threads = (10, 14)
        w.m.now += 3600.0
        cs.at(w.mp, f"2026-12-20T12:0{n}:00Z")
        w.pipes.fail = lambda row, scene, k: setattr(w.m, "threads", (8, 14)) if k == 1 else None
        assert w.run("session") == 3
    w.pipes.fail = None
    w.m.threads = (10, 14)
    cs.at(w.mp, "2026-12-20T12:03:00Z")
    refused(w, capsys, "two runs of this opening were void for the thread count (sessions 2, cpu runs 0): ask the "
            "author", "session")


def test_two_cpu_runs_void_for_the_thread_count_are_a_refusal_that_names_the_cpu_runs(w, capsys):
    """DEC31 item 3 for the cpu step: the refusal says how many voids of each step it counted (review finding
    RB-09)."""
    decided_by_hand(w, "5")
    for name in ("timing_cpu_20261219T090000Z.jsonl", "timing_cpu_20261219T100000Z.jsonl"):
        void_file(w, name, "threads")
    refused(w, capsys, "two runs of this opening were void for the thread count (sessions 0, cpu runs 2): ask the "
            "author", "cpu")


@pytest.mark.parametrize("step", ["session", "cpu"])
def test_a_session_and_a_cpu_run_void_for_the_thread_count_together_refuse(w, capsys, step):
    """DEC31 item 3: "after a second thread-count void in an opening the command refuses", whichever step had the
    first: one void of each refuses both commands (DEC32 check findings la-1, lb-1)."""
    decided_by_hand(w, "5")
    for name in ("timing_session_20261219T090000Z.jsonl", "timing_cpu_20261219T100000Z.jsonl"):
        void_file(w, name, "threads")
    refused(w, capsys, "two runs of this opening were void for the thread count (sessions 1, cpu runs 1): ask the "
            "author", step)


@pytest.mark.parametrize("threads", [(10, 1), (8, 14), (10, 10)])
def test_threads_other_than_10_and_14_before_the_warm_ups_are_a_refusal_under_the_lock(w, capsys, threads):
    w.m.threads = threads
    n = len(w.events())
    capsys.readouterr()
    assert w.run("session") == 2 and "(10, 14)" in capsys.readouterr().err
    lock_cycle(w, n)
    assert w.pipes.calls == [] and ("set_threads", 10) in w.m.calls and not list(w.folder().glob("timing_session_*"))


def test_a_project_process_seen_under_the_lock_is_a_refusal_before_the_warm_ups(w, capsys):
    w.m.project_ps = [[], [f"4243 1 python {PROJECT}/scripts/x_phase2.py detect-t"]]
    n = len(w.events())
    capsys.readouterr()
    assert w.run("session") == 2 and "x_phase2.py" in capsys.readouterr().err
    lock_cycle(w, n)
    assert w.m.calls.count("ps") == 2 and w.pipes.calls == [] and not list(w.folder().glob("timing_session_*"))


def test_mps_missing_is_a_refusal_under_the_lock(w, capsys, monkeypatch):
    def none(device):
        raise xrun.RunRefused("MPS is not available to torch")
    monkeypatch.setattr(xp2run, "mps_ready", none)
    n = len(w.events())
    capsys.readouterr()
    assert w.run("session") == 2 and "MPS is not available" in capsys.readouterr().err
    lock_cycle(w, n)
    assert w.pipes.calls == [] and not list(w.folder().glob("timing_session_*"))


def test_preflight_after_a_complete_session_is_a_refusal(after_session, capsys):
    cs.refused(after_session, capsys, "the timing_session record of this opening stands already", "preflight")


def test_top_gives_the_first_five_base_names_or_unreadable(monkeypatch):
    lines = "".join(f" {50 - k}.5 /usr/sbin/p{k}\n" for k in range(7))
    answers = iter([(0, lines), (1, ""), (0, " 12.5 /usr/sbin/a\n high /usr/sbin/b\n")])
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", lambda argv: next(answers) if list(argv) == list(x_timing.TOP) else None)
    assert x_timing._top() == [(f"p{k}", 50 - k + 0.5) for k in range(5)]
    assert x_timing._top() == "unreadable" and x_timing._top() == "unreadable"


def test_the_spread_over_the_timing_scenes():
    scenes = [{"total": t, "networks": {"windows": {"network": "det896", "passes": p}}, "flag": True}
              for t, p in ((3.0, 4), (1.0, 2), (2.0, 9))]
    assert x_timing._spread(scenes) == {"total": {"median": 2.0, "min": 1.0, "max": 3.0}, "flag": True,
                                        "networks": {"windows": {"network": "det896",
                                                                 "passes": {"median": 4.0, "min": 2, "max": 9}}}}


def test_a_second_session_over_a_complete_one_is_a_refusal(after_session, capsys):
    cs.refused(after_session, capsys, "stands already: the results of an opening are never overwritten", "session")


# ------------------------------------------------------------------ session: a whole run


def test_the_session_record_and_its_files(after_session):
    w = after_session
    rec, name = w.record("timing_session"), session_name(w)
    folder = f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}"
    contour = f"timing_contour_{PLACE_CX3}.npy"
    assert set(rec["files"]) == {f"{folder}/{name}", f"{folder}/{contour}"}
    for key, f in rec["files"].items():
        p = w.proj / key
        assert f == {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
    assert re.fullmatch(r"timing_session_\d{8}T\d{6}Z\.jsonl", name)
    assert rec["runs"] == 650 and rec["void_sessions"] == {} and rec["timed_code_unchanged"] is True
    designs = w.record("designs")["files"][f"{folder}/thresholds.json"]["sha256"]
    assert rec["thresholds_sha256"] == designs
    assert rec["weights"] == {f: f"{k}" * 64 for k, f in enumerate(WEIGHTS)}
    assert rec["trace"]["n"] == 121 and rec["preflight"]["processes"] == 0
    assert rec["mps"]["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "1.0" and rec["mps"]["recommended_max_bytes"] == 32 * GiB
    assert rec["binding"] == {k: cs.BINDING[k] for k in rec["binding"]} and rec["inputs"]["token"]["generation"] == 1
    assert {"scripts/x_timing.py", "src/sarscreen/xtiming.py", "src/sarscreen/xsession.py", "scripts/x_calib.py",
            "src/sarscreen/xp2table.py"} <= set(rec["timed_code"])
    assert rec["timed_code"]["scripts/x_timing.py"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    start = w.lines(name)[0]
    assert start["kind"] == "start" and start["scenes"] == list(T10) and start["rows"] == list(xtiming.TIMED_ROWS)
    assert (start["repeats"], start["seed"], start["device"], start["alpha"]) == (5, 7, "mps", 0.05)
    assert w.lines(name)[-1] == {**w.lines(name)[-1], "kind": "end", "runs": 650}
    assert not T_ID.search(json.dumps(rec)) and str(w.base) not in json.dumps(rec)
    assert str(w.base) not in (w.folder() / name).read_text() and "/" not in json.dumps(start["scenes"])


def test_the_contour_file_holds_the_sealed_vertices_in_file_order(after_session):
    w = after_session
    data = (w.folder() / f"timing_contour_{PLACE_CX3}.npy").read_bytes()
    assert data[:6] == b"\x93NUMPY"
    got = np.load(w.folder() / f"timing_contour_{PLACE_CX3}.npy", allow_pickle=False)
    assert got.dtype == np.float64 and got.tolist() == [[0.0, 0.0], [0.0, 9.0]]
    assert [p.name for p in w.folder().glob("timing_contour_*")] == [f"timing_contour_{PLACE_CX3}.npy"]


def test_the_session_ran_every_pipeline_as_the_harness_says(timed, tmp_path, monkeypatch, capsys):
    w = world(timed, tmp_path, monkeypatch)
    capsys.readouterr()
    ran(w, "session")
    out = capsys.readouterr().out
    assert len(w.pipes.calls) == 13 + 650 and w.pipes.calls[:13] == [(r, 1) for r in xtiming.TIMED_ROWS]
    nets, gate, sync = w.pipes.made[0]
    assert isinstance(nets, xtiming.Nets) and nets.device == "mps"
    assert (nets.det800.size, nets.det896.size) == (800, 896)
    assert (nets.cls800.tag, nets.cls400.tag) == ("800", "400") and gate.root == w.root and sync is x_timing.SYNC
    assert w.m.calls.count(("set_threads", 10)) == 1 + 13 + 650 and ("mps_ready", "mps") in w.m.calls
    limits = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.0"}  # DEC21 item 2
    assert [c for c in w.m.calls if c[0] == "loaded"] == [("loaded", "800", limits), ("loaded", "400", limits)]
    rounds = [x for x in out.splitlines() if x.startswith("round ")]
    assert rounds == [f"round {r} of 5: load 1.00" for r in range(1, 6)]
    assert not T_ID.search(out) and str(tmp_path) not in out
    assert os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "1.0"


def test_the_page_cache_is_warmed_with_the_paths_of_the_row_right_before_each_run(w, monkeypatch):
    """Sheet section 4 (QD1): before every warm-up and every timed run, outside the timed call, timing.warm_page_cache
    reads scene.paths(row) of that (row, place) (review finding RB-05)."""
    log = []
    monkeypatch.setattr(timing, "warm_page_cache", lambda paths: log.append(("warm", tuple(paths))))
    w.pipes.fail = lambda row, scene, n: log.append((row, scene.place, scene.paths(row)))  # the start of the call
    ran(w, "session")
    assert len(log) == 2 * (13 + 650)
    for warm, (row, place, paths) in zip(log[::2], log[1::2]):
        assert warm == ("warm", paths), (row, place)
    names = {(row, place): [p.name for p in paths] for row, place, paths in log[1::2]}
    assert names[("2", 1)] == ["VV_dB.tif", "VH_dB.tif"] and names[("9", 1)] == [*RASTERS]
    assert names[("9", PLACE_CX3)] == ["VV_dB.tif", "VH_dB.tif", f"timing_contour_{PLACE_CX3}.npy"]


def test_the_record_is_written_after_the_lock_is_given_back(w, monkeypatch):
    seen, real = [], x_calib._record

    def spy(ctx, token, kind, **fields):
        seen.append((kind, os.path.lexists(w.lock), w.events()[-1].get("event")))
        return real(ctx, token, kind, **fields)
    monkeypatch.setattr(x_calib, "_record", spy)
    ran(w, "session")
    assert seen == [("timing_session", False, "release")]


def test_every_file_of_a_session_is_written_once(w, monkeypatch):
    written, real = [], xrun.atomic_write_bytes
    monkeypatch.setattr(xrun, "atomic_write_bytes", lambda path, data, **k: written.append(Path(path).name) or real(
        path, data, **k))
    ran(w, "session")
    assert [n for n in written if n.startswith("timing_")] == [f"timing_contour_{PLACE_CX3}.npy"]
    name = session_name(w)
    assert [p.name for p in w.folder().glob("timing_session_*")] == [name]


# ------------------------------------------------------------------ session: the other ends under the lock


def raises(error):
    def fail(row, scene, n):
        if row == "10" and n == 0:
            raise error(scene)
    return fail


@pytest.mark.parametrize("fail, code, kind", [
    (raises(lambda s: ValueError(f"oracle {s.oracle.tolist()}")), 3, "internal_error"),
    (raises(lambda s: KeyboardInterrupt()), 3, "interrupted"),
    (raises(lambda s: xrun.DiskPause(guard="pre-write", step="session", free=1, planned=2, required=3)), 3,
     "disk_pause"),
    (raises(lambda s: xrun.RunRefused("refused under the lock")), 2, None)])
def test_every_end_under_the_lock_gives_the_lock_back(w, capsys, fail, code, kind):
    w.pipes.fail = fail
    n = len(w.events())
    capsys.readouterr()
    assert w.run("session") == code
    said = "".join(capsys.readouterr())
    kinds = lock_cycle(w, n)
    if kind is not None:
        assert kinds[-1] == (kind, None) and kinds.index(("mps_lock", "release")) < len(kinds) - 1
        assert w.events()[-1]["at"] == {"round": 0, "row": "10", "place": w.events()[-1]["at"]["place"]}
    assert w.record("timing_session") is None and "oracle" not in json.dumps(w.events()[n:])
    assert "-inf" not in said and "oracle [" not in said and not T_ID.search(said)
    if kind == "internal_error":
        assert "ValueError at" in said


def test_an_output_that_differs_is_the_stop_timed_output_differs(w, monkeypatch):
    monkeypatch.setattr(xtiming, "check_outputs", lambda row, out, expected: {
        "exact": {"L": row != "9"}, "logged": {}})
    n = len(w.events())
    stop = stopped(w, "session")
    lock_cycle(w, n)
    assert stop["reason"] == "timed_output_differs" and stop["row"] == "9" and 1 <= stop["place"] <= 10
    name = stop["session_file"]
    assert (w.folder() / name).is_file() and w.record("timing_session") is None
    assert not T_ID.search(json.dumps(stop))


@pytest.mark.parametrize("void, reason", [("threads", "threads"), ("load", "load_wait"), ("power", "conditions")])
def test_a_void_session_is_an_event_exit_3_and_its_file_stays(w, capsys, monkeypatch, void, reason):
    def fail(row, scene, n):
        if n == 1 and row == "1" and scene.place == 1:
            if void == "threads":
                w.m.threads = (8, 14)
            elif void == "load":
                w.m.load = 2.5
            else:
                monkeypatch.setattr(x_phase2, "COND_RUN", ps.power(battery=True))
    w.pipes.fail = fail
    n = len(w.events())
    capsys.readouterr()
    assert w.run("session") == 3
    out = "".join(capsys.readouterr())
    lock_cycle(w, n)
    event = w.events()[-1]
    assert event["kind"] == "timing_void" and event["step"] == "session" and event["reason"] == reason
    assert (w.folder() / event["session_file"]).is_file() and w.record("timing_session") is None
    line = w.lines(event["session_file"])[-1]  # how far it got: the event repeats the void line (review finding RB-07)
    assert line["kind"] == "void" and (event["rounds_done"], event["runs_done"]) == (line["rounds_done"],
                                                                                     line["runs_done"])
    if void != "threads":  # lost before round 2: rounds 0 and 1 done, 2 x 130 runs
        assert (event["rounds_done"], event["runs_done"]) == (2, 260)
    assert f"session void ({reason}): nothing is held; run x_timing.py session again later; the void file stays" in out
    assert not [e for e in w.events()[n:] if e["kind"] in ("stop", "internal_error")]


def void_file(w, name, reason):
    """An earlier void file of this opening written by hand (QD1): its start line and its void line."""
    (w.folder() / name).write_text("".join(json.dumps(x) + "\n" for x in (
        {"kind": "start"}, {"kind": "void", "reason": reason, "rounds_done": 0, "runs_done": 0})))


def test_load_wait_and_conditions_voids_do_not_count_toward_the_thread_void_limit(w, monkeypatch):
    """DEC31 item 3: only voids for the thread count lead to the refusal; a session after a load-wait void and a
    conditions void runs and lists both (review finding RB-06)."""
    def load(row, scene, n):
        if n < 0:  # after the trace, before the first round
            w.m.load = 2.5

    def battery(row, scene, n):
        if n < 0:
            monkeypatch.setattr(x_phase2, "COND_RUN", ps.power(battery=True))
    voids = []
    for k, fail in enumerate((load, battery), 1):
        cs.at(w.mp, f"2026-12-20T12:0{k}:00Z")
        w.pipes.fail = fail
        assert w.run("session") == 3
        voids.append(w.events()[-1]["session_file"])
        w.m.load = 1.0
        monkeypatch.setattr(x_phase2, "COND_RUN", ps.power())
    w.pipes.fail = None
    cs.at(w.mp, "2026-12-20T12:03:00Z")
    ran(w, "session")
    listed = w.record("timing_session")["void_sessions"]
    assert {n: v["reason"] for n, v in listed.items()} == {voids[0]: "load_wait", voids[1]: "conditions"}


def test_a_new_session_after_a_void_lists_the_void_file(w, capsys):
    w.pipes.fail = lambda row, scene, n: setattr(w.m, "threads", (8, 14)) if n == 2 else None
    assert w.run("session") == 3
    void = w.events()[-1]["session_file"]
    w.pipes.fail, w.m.threads = None, (10, 14)
    cs.at(w.mp, "2026-12-20T12:30:00Z")
    ran(w, "session")
    listed = w.record("timing_session")["void_sessions"]
    assert set(listed) == {void} and listed[void]["reason"] == "threads" and listed[void]["last_line"] == "void"
    assert listed[void]["sha256"] == xrun.sha256_file(w.folder() / void)


def test_complete_killed_and_empty_files_without_a_record_are_listed(w, capsys):
    ran(w, "session")
    complete = session_name(w)
    data = (w.folder() / complete).read_bytes()
    t1.edit(lambda s: s.pop("timing_session") and None)
    (w.folder() / "timing_session_20261220T110000Z.jsonl").write_bytes(data[:len(data) // 2])
    (w.folder() / "timing_session_20261220T100000Z.jsonl").write_bytes(b"")
    cs.at(w.mp, "2026-12-20T13:00:00Z")
    capsys.readouterr()
    ran(w, "session")
    out = capsys.readouterr().out
    listed = w.record("timing_session")["void_sessions"]
    assert listed[complete] == {"sha256": xrun.sha256_bytes(data), "bytes": len(data), "last_line": "end",
                                "reason": None, "rounds": 5, "runs": 650}  # how far it got (DEC31 item 4)
    assert listed["timing_session_20261220T110000Z.jsonl"]["last_line"] == "unreadable"
    assert listed["timing_session_20261220T100000Z.jsonl"]["last_line"] is None
    assert out.count("an earlier complete session file has no record and is kept as void (QD1)") == 1


def test_timed_code_turns_false_when_a_loaded_file_changes(w, monkeypatch, tmp_path):
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    (code / "src" / "sarscreen").mkdir(parents=True)
    shutil.copy2(PROJECT / "scripts/x_timing.py", code / "scripts/x_timing.py")
    mod = code / "src" / "sarscreen" / "stand_in.py"
    mod.write_text("A = 1\n")
    monkeypatch.setitem(__import__("sys").modules, "sarscreen.stand_in", SimpleNamespace(__file__=str(mod)))
    monkeypatch.setattr(x_timing, "PROJECT", code)
    w.pipes.fail = lambda row, scene, n: mod.write_text("A = 2\n") if (row, n) == ("10", 4) else None
    ran(w, "session")
    rec = w.record("timing_session")
    assert set(rec["timed_code"]) == {"scripts/x_timing.py", "src/sarscreen/stand_in.py"}
    assert rec["timed_code"]["src/sarscreen/stand_in.py"] == xrun.sha256_bytes(b"A = 1\n")
    assert rec["timed_code_unchanged"] is False


def test_outputs_equal_to_the_expected_values_pass_the_real_check(w, monkeypatch):
    """xtiming.check_outputs as it is, on outputs made of each scene's expected values (what a correct timed run
    gives): every exact check of round 0 is true and the detections are logged as equal."""
    monkeypatch.setattr(xtiming, "check_outputs", REAL_CHECK)

    def echo(row, scene, n):
        e = scene.expected
        d = e.dets[row]
        boxes = np.concatenate([d.xy - 10.0, d.xy + 10.0], axis=1)
        score = e.score_cfar if row in xtiming.CFAR_ROWS else e.grids.get(LEARNED_GRID.get(row))
        scene_out = xtiming.TimedOutput(row, d.unit, boxes, d.conf, e.keep[row],
                                        e.L if row in xtiming.MASK_ROWS else None,
                                        e.group if row in xtiming.GROUP_THREAD_ROWS or row == "10" else None, score)
        w.outputs[(row, scene.place)] = scene_out
    w.outputs, w.pipes.fail = {}, echo
    w.pipes.output = lambda row, place: w.outputs[(row, place)]
    ran(w, "session")
    checks = [x for x in w.lines(session_name(w)) if x["kind"] == "check"]
    assert len(checks) == 130 and all(all(c["exact"].values()) and c["logged"]["dets_equal"] for c in checks)
    assert {c["row"]: sorted(c["exact"]) for c in checks if c["place"] == 1} == {
        "1": [], "2": [], "3": ["L", "keep"], "4": ["L", "group", "keep"], "5": ["L", "group"],
        "5b": ["L", "group"], "6": ["L", "group"], "6b": ["L", "group"], "7": ["L", "keep", "score_cfar"],
        "8": ["L", "keep", "score_cfar"], "9": ["L", "group", "keep", "score_cfar"],
        "9b": ["L", "group", "keep", "score_cfar"], "10": ["L", "keep"]}


# ------------------------------------------------------------------ the expected values (sheet sections 3.3 and 3.4)


def expected_of(w, thresholds):
    """The TimedScenes of the 10 timing scenes from ``thresholds`` (the content of thresholds.json)."""
    args = x_timing._parser().parse_args(["session"])
    ctx, token = x_outcome.start(args, w.proj, xp2run.Phase2Log(), {})
    located = x_timing._located(ctx, token, list(T10))
    with x_outcome.no_label_text():
        j, store = x_calib.joined(ctx, token)
        return x_timing._expected(ctx, token, j, store, thresholds, located), j


def test_every_row_gets_the_fold_of_its_design(w):
    """QD2: the fold whose evaluation scenes hold the timing scene. The second fold (T[5:], places 6 to 10) is 1
    higher than the first, so every place shows which fold it got in every row but 7, whose nominal fold is the
    same everywhere (recheck finding kc-1, check finding kx-1)."""
    pairs = {"4": (0.5, 0.25), "5": (2.0, 3.0), "5b": (4.0, 5.0), "6": (6.0, 7.0), "6b": (8.0, 9.0),
             "9": (130.0, 30.0), "9b": (100.0, 10.0), "8": (50.0, 50.0), "10": (1.0, 1.0)}
    thresholds = table.given(pairs, folds=(T[:5], T[5:]))
    for e in thresholds["entries"]:  # only the keep sets at alpha 0.05 are timed (s9 E2, s12 K1)
        for i, f in enumerate(e["folds"]):
            if e["alpha"] != 0.05:
                f["open_sea"]["t"] = f["coastal"]["t"] = 1e9
            elif i == 1:
                for g in ("open_sea", "coastal"):
                    if isinstance(f[g]["t"], float):  # row 4o (not timed) keeps "-inf"
                        f[g]["t"] += 1.0
    scenes, j = expected_of(w, thresholds)
    assert [s.place for s in scenes] == list(range(1, 11)) and scenes[PLACE_CX3 - 1].cx3
    nominal = rule_v3.nominal_threshold(rule_v3.NOMINAL_PFA_TABLE)
    for s in scenes:
        d = 0.0 if s.place <= 5 else 1.0
        t = {r: (f[calibrate.OPEN].t, f[calibrate.COASTAL].t) for r, f in s.folds.items()}
        assert t == {**{r: (a + d, b + d) for r, (a, b) in pairs.items()}, "7": (nominal, nominal)}, s.place
    # the keep sets differ on a unit of a timing scene: S-CFAR 127 (open sea) is kept by (a) and dropped by (b')
    s = scenes[0]
    assert np.flatnonzero(s.expected.keep["9b"] & ~s.expected.keep["9"]).tolist() == [1, 7]  # 127 and 27
    assert s.expected.keep["9"].tolist() == [[False, False, True, True, False, True]] * 2


def test_an_empty_member_is_written_as_a_0_by_2_array(w, monkeypatch):
    """Sheet sections 3.4 and 8.1: an empty member gives a float64 (0, 2) array, by the script's own writer
    (recheck finding kc-2)."""
    monkeypatch.setattr(xp1cache, "contours_from_cache", lambda arrays: [])
    args = x_timing._parser().parse_args(["session"])
    ctx, token = x_outcome.start(args, w.proj, xp2run.Phase2Log(), {})
    (contour,) = [c for _, cx3, c, _ in x_timing._located(ctx, token, list(T10)) if cx3]
    v = np.load(contour, allow_pickle=False)
    assert v.shape == (0, 2) and v.dtype == np.float64


def test_the_expected_values_are_the_sealed_ones(w):
    thresholds = w.result("thresholds.json")
    scenes, j = expected_of(w, thresholds)
    s = scenes[0]
    assert s.geom.R == 2 and s.geom.C == 6 and s.files.vv.name == "VV_dB.tif" and s.contour is None
    assert scenes[PLACE_CX3 - 1].contour.name == f"timing_contour_{PLACE_CX3}.npy"
    assert s.expected.L.shape == (100, 300) and int(s.expected.L.sum()) == 1  # the land block of world R in t00
    assert s.group.tolist() == [[0] * 6, [1] * 6] and np.array_equal(s.expected.group, s.group)
    assert s.expected.score_cfar[0, 4] == 5.2 and s.expected.grids["CLS800"][1, 4] == 12.0
    assert s.oracle.tolist() == [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    assert set(s.expected.keep) == set(xtiming.TIMED_ROWS) and s.expected.keep["1"].all()
    for row in xtiming.TIMED_ROWS:
        alpha = 0.05 if row in xp2table.ROW_ENTRY else None
        kept = xp2table.kept_t(cs.base.token(**cs.BINDING), j, row, alpha, thresholds)
        assert np.array_equal(s.expected.keep[row].ravel(), kept[:12]), row
    assert [len(s.expected.dets[r].conf) for r in ("1", "2")] == [4 + 2, 4 + 2 + 2]  # ships, columns 3 and 4


def thresholds(open_sea, coastal):
    return {calibrate.OPEN: SimpleNamespace(t=open_sea), calibrate.COASTAL: SimpleNamespace(t=coastal)}


def test_the_fold_of_a_scene_is_the_one_that_holds_it():
    folds = [SimpleNamespace(eval_scenes=(0, 3), thresholds=thresholds(1.0, 2.0)),
             SimpleNamespace(eval_scenes=(1, 2), thresholds=thresholds(3.0, 4.0))]
    assert x_timing._fold(folds, 4, 2, "9")[calibrate.COASTAL].t == 4.0
    assert x_timing._fold(folds, 1, 0, "9b")[calibrate.OPEN].t == 1.0
    with pytest.raises(ValueError, match=r"^row 9: 0 folds hold timing scene 5, not one$"):
        x_timing._fold(folds, 5, 4, "9")
    with pytest.raises(ValueError, match=r"^row 9: 2 folds hold timing scene 2, not one$"):
        x_timing._fold([*folds, folds[1]], 2, 1, "9")
    for row in ("7", "8"):
        with pytest.raises(ValueError, match=rf"^row {row}: the two thresholds of timing scene 3 differ$"):
            x_timing._fold(folds, 3, 3, row)
    assert x_timing._fold([SimpleNamespace(eval_scenes=(3,), thresholds=thresholds(5.0, 5.0))], 3, 3, "7")


# ------------------------------------------------------------------ decide


def test_decide_gives_t_e2_k1_g5_the_fastest_learned_row_and_s_row(after_session, capsys):
    w = after_session
    capsys.readouterr()
    ran(w, "decide")
    out = capsys.readouterr().out
    summary, e2 = w.result("timing.json"), w.result("e2.json")
    assert summary["T"]["2"] == {str(k): 8.0 for k in range(1, 11)} and summary["T"]["5b"]["2"] == 3.0
    assert e2["e2"] == {"S": 4.0, "per_scene": {str(k): 4.0 for k in range(1, 11)}, "min_per_scene": 4.0,
                        "level": "primary"}
    assert e2["k1"]["kill"] is False and e2["k1"]["survivors"] == ["5", "5b", "6", "6b", "9"]
    assert e2["g5"] == {"two_x_title": True, "two_x_abstract": True, "s9_abstract": True, "labelled_secondary": False}
    assert e2["fastest_learned"] == "5b"
    assert {r: e2["s_row"]["rows"][r]["S"] for r in ("2", "9", "5", "6b", "10")} == {
        "2": 1.0, "9": 4.0, "5": 2.0, "6b": 80 / 60, "10": 0.5}
    assert "measured S_row (s8.10)" in e2["s_row"]["label"]
    rec = w.record("timing_decisions")
    assert {k: rec[k] for k in ("level", "S_9", "min_per_scene", "k1_kill", "survivors", "fastest_learned")} == {
        "level": "primary", "S_9": 4.0, "min_per_scene": 4.0, "k1_kill": False,
        "survivors": ["5", "5b", "6", "6b", "9"], "fastest_learned": "5b"}
    assert rec["g5"] == e2["g5"] and set(rec["files"]) == {
        f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/{n}" for n in ("timing.json", "e2.json")}
    assert "ask the author" not in out and "fastest learned row: 5b" in out and "S_9 4" in out


def test_the_tie_goes_to_the_first_row_of_the_table():
    sums = {"5": Fraction(40), "5b": Fraction(20), "6": Fraction(20), "6b": Fraction(60)}
    assert x_timing._fastest(sums) == "5b"
    assert x_timing._fastest({**sums, "5": Fraction(20)}) == "5"


@pytest.fixture
def after_kill(killed_session, tmp_path, monkeypatch):
    yield world(killed_session, tmp_path, monkeypatch)
    tl._set_modes(tmp_path, 0o644, 0o755)


def test_a_k1_kill_and_e2_not_met_end_with_0_and_ask_the_author(after_kill, capsys):
    w = after_kill
    capsys.readouterr()
    ran(w, "decide")
    lines = capsys.readouterr().out.strip().splitlines()
    e2 = w.result("e2.json")
    assert e2["k1"]["kill"] is True and e2["k1"]["survivors"] == [] and e2["k1"]["rows"]["4"]["faster"] == 7
    assert e2["e2"]["level"] == "not met" and e2["e2"]["S"] == 0.5 and e2["fastest_learned"] == "5"
    assert e2["g5"] == dict.fromkeys(("two_x_title", "two_x_abstract", "s9_abstract", "labelled_secondary"), False)
    assert "ask the author" in lines[-1] and w.record("timing_decisions")["k1_kill"] is True


@pytest.mark.parametrize("copy, level, survivors", [
    ("after_session", "primary", ["5", "5b", "6", "6b", "9"]), ("after_k1_only", "secondary", []),
    ("after_e2_only", "not met", ["4"])])
def test_decide_asks_the_author_on_a_k1_kill_alone_and_on_e2_not_met_alone(request, capsys, copy, level, survivors):
    """Sheet section 6 (P2-34): the last line asks for the author on a K1 kill or on E2 "not met", each alone (review
    finding RB-02); a K1 kill under E2 primary cannot occur (E2 primary makes row 9 faster on every place), so the
    kill alone is shown under E2 secondary. Neither: no such line."""
    w = request.getfixturevalue(copy)
    capsys.readouterr()
    ran(w, "decide")
    lines = capsys.readouterr().out.strip().splitlines()
    e2 = w.result("e2.json")
    assert (e2["e2"]["level"], e2["k1"]["kill"], e2["k1"]["survivors"]) == (level, survivors == [], survivors)
    if level == "primary":
        assert not [x for x in lines if "ask the author" in x]
    else:
        assert lines[-1] == x_timing.ASK


def test_decide_prints_s_9_and_its_per_scene_range_with_every_digit(after_near, capsys):
    """S_9 = 1.99996 and the smallest per-scene speed-up 1.49996 are E2 secondary; the printed line shows them as they
    are, never rounded to 2 and 1.5 (review finding C4)."""
    w = after_near
    capsys.readouterr()
    ran(w, "decide")
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("S_9 ")]
    assert "1.99996" in line and "1.49996" in line and line.endswith(": E2 secondary"), line
    assert w.record("timing_decisions")["level"] == "secondary"


def test_the_fastest_learned_row_comes_from_exact_sums(after_near):
    """Rows 5 and 5b sum to 1.0 in floats (a tie that the table order would give to row 5) but row 5's exact sum of
    ten times 0.1 is above 1 and row 5b's halves sum to 1 exactly: the exact Fraction sums pick 5b (QD9; review
    finding RB-10)."""
    w = after_near
    ran(w, "decide")
    assert w.result("e2.json")["fastest_learned"] == "5b"
    assert sum(float(t) for t in NEAR["5"].values()) == sum(float(t) for t in NEAR["5b"].values()) == 1.0


def test_decide_reads_the_session_file_against_its_record(after_session):
    w = after_session
    path = w.folder() / session_name(w)
    path.write_bytes(path.read_bytes().replace(b'"runs":650', b'"runs":651'))
    stop = stopped(w, "decide")
    assert stop["reason"] == "result_file_changed" and w.record("timing_decisions") is None


# ------------------------------------------------------------------ cpu


def decided_by_hand(w, fastest):
    """The timing_decisions record with an e2.json that names ``fastest`` (no session record: cpu reads no contour
    file)."""
    token = cs.base.token(gate_report_sha256=G, **cs.BINDING)
    files = x_calib._write(token, {"e2.json": {"fastest_learned": fastest}})
    t1.edit(lambda s: s.update(timing_decisions={G: {"files": files}}))


@pytest.mark.parametrize("fastest, rows", [("6b", ["2", "6b", "9"]), ("5", ["2", "5", "9"])])
def test_cpu_times_rows_2_9_and_the_fastest_learned_row_in_table_order(w, fastest, rows):
    decided_by_hand(w, fastest)
    ran(w, "cpu")
    rec = w.record("timing_cpu")
    lines = w.lines(rec["session_file"])
    assert lines[0]["rows"] == rows and lines[0]["device"] == "cpu" and lines[0]["nnpack"] is False
    assert lines[0]["repeats"] == 1 and rec["runs"] == 30 and rec["rows"] == rows and rec["device"] == "cpu"
    assert rec["nnpack"] is False and re.fullmatch(r"timing_cpu_\d{8}T\d{6}Z\.jsonl", rec["session_file"])
    nets = w.pipes.made[0][0]
    assert nets.device == "cpu" and nets.det896.net.device == "cpu" and nets.cls400.device == "cpu"
    assert x_phase2.DEVICE == "mps" and "mps" not in rec and rec["preflight"]["processes"] == 0
    assert w.m.calls.index("nnpack_off") < w.m.calls.index(("set_threads", 10))
    assert len(w.pipes.calls) == 3 + 30 and w.pipes.calls[:3] == [(r, 1) for r in rows]
    assert set(rec["files"]) == {f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/{rec['session_file']}"}


def test_cpu_turns_nnpack_off_before_any_network_loads(w, monkeypatch):
    """Sheet section 6: NNPACK_OFF() before the networks load (recheck finding kc-7)."""
    decided_by_hand(w, "5")
    for name in ("WEIGHTS_LOADER", "DETECTOR_FACTORY"):
        monkeypatch.setattr(x_phase2, name, lambda path, _f=getattr(x_phase2, name), **k:
                            w.m.calls.append(("load", path.name)) or _f(path, **k))
    ran(w, "cpu")
    loads = [i for i, c in enumerate(w.m.calls) if isinstance(c, tuple) and c[0] == "load"]
    assert len(loads) == 4 and w.m.calls.index("nnpack_off") < loads[0]


def test_cpu_puts_the_device_back_after_a_stop(w, monkeypatch):
    decided_by_hand(w, "5")
    monkeypatch.setattr(xtiming, "check_outputs", lambda row, out, expected: {"exact": {"L": False}, "logged": {}})
    seen, loader = [], w.m.weights_loader
    monkeypatch.setattr(x_phase2, "WEIGHTS_LOADER", lambda path, **k: seen.append(x_phase2.DEVICE) or loader(path, **k))
    n = len(w.events())
    assert stopped(w, "cpu")["reason"] == "timed_output_differs"
    lock_cycle(w, n)
    assert seen == ["cpu", "cpu"] and x_phase2.DEVICE == "mps" and w.record("timing_cpu") is None


def test_cpu_checks_nnpack_around_every_forward_and_logs_it_per_run(w):
    """DEC21 item 4: the check before and after every forward, and once more after each of the 30 timed runs (not the
    3 warm-ups), whose run line then holds "nnpack": false (review finding C3)."""
    decided_by_hand(w, "5")
    ran(w, "cpu")
    seen = [c for c in w.m.calls if c in ("nnpack_off", "nnpack_check", "forward")]
    around = ["nnpack_check", "forward", "nnpack_check"]
    assert seen == ["nnpack_off"] + around * 3 + (around + ["nnpack_check"]) * 30
    lines = w.lines(w.record("timing_cpu")["session_file"])
    runs = [x for x in lines if x["kind"] == "run"]
    assert len(runs) == 30 and all(x["nnpack"] is False for x in runs)
    assert [x["kind"] for x in lines if "nnpack" in x] == ["start"] + ["run"] * 30


def test_the_session_does_not_touch_nnpack(w):
    ran(w, "session")
    assert "nnpack_off" not in w.m.calls and w.m.calls.count("forward") == 13 + 650
    assert not [x for x in w.lines(session_name(w)) if "nnpack" in x]  # no start or run line of a session holds it


def test_cpu_lists_only_its_own_earlier_files(after_decide, capsys):
    """QD1 for the cpu step: its record lists the earlier timing_cpu_ files only, not the session files (the recorded
    complete one prints no QD1 line); one void for the thread count in the opening is no refusal yet, and a void
    session for the load wait does not count (review finding RB-01; DEC31 item 3)."""
    w = after_decide
    void_file(w, "timing_cpu_20261219T090000Z.jsonl", "threads")
    void_file(w, "timing_session_20261219T090000Z.jsonl", "load_wait")
    capsys.readouterr()
    ran(w, "cpu")
    out = capsys.readouterr().out
    listed = w.record("timing_cpu")["void_sessions"]
    assert all(k.startswith("timing_cpu_") for k in listed) and list(listed) == ["timing_cpu_20261219T090000Z.jsonl"]
    assert listed["timing_cpu_20261219T090000Z.jsonl"]["reason"] == "threads"
    assert "has no record and is kept as void" not in out and "1 earlier file(s) of this opening listed as void" in out


def test_cpu_after_one_session_void_for_the_thread_count_runs(after_decide, capsys):
    """DEC31 item 3: one thread void in the opening is no refusal, also when it is a session's (a void session, then a
    complete one, then cpu): cpu runs and lists none of the session files (check findings vA-1, vB-1)."""
    w = after_decide
    void_file(w, "timing_session_20261219T090000Z.jsonl", "threads")
    capsys.readouterr()
    ran(w, "cpu")
    assert w.record("timing_cpu")["void_sessions"] == {}
    assert "has no record and is kept as void" not in capsys.readouterr().out


def test_two_session_voids_for_the_thread_count_also_refuse_cpu(w, capsys):
    """DEC31 item 3: the cpu step counts the thread voids of the sessions too, all of them (check of DEC32 list v2,
    mutants M12 and M15)."""
    decided_by_hand(w, "5")
    for name in ("timing_session_20261219T090000Z.jsonl", "timing_session_20261219T100000Z.jsonl"):
        void_file(w, name, "threads")
    refused(w, capsys, "two runs of this opening were void for the thread count (sessions 2, cpu runs 0): ask the "
            "author", "cpu")


def test_cpu_names_an_earlier_complete_cpu_file_as_a_cpu_file(after_decide, capsys):
    """QD1 for the cpu step: a complete timing_cpu_ file without a record (a run killed after its end line) is
    printed as a cpu file, not as a session file (fix check finding CK-1)."""
    w = after_decide
    (w.folder() / "timing_cpu_20261219T090000Z.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        {"kind": "start"}, {"kind": "end", "runs": 0})))
    capsys.readouterr()
    ran(w, "cpu")
    out = capsys.readouterr().out
    assert out.count("an earlier complete cpu file has no record and is kept as void (QD1)") == 1
    assert "complete session file" not in out
    assert w.record("timing_cpu")["void_sessions"]["timing_cpu_20261219T090000Z.jsonl"]["last_line"] == "end"


def test_cpu_after_a_changed_contour_file_is_the_stop_result_file_changed(after_decide):
    """DEC29 item 4: the C-X3 contour file is a file of the session record; cpu reads it against that record before
    anything is written, so a changed one is the stop result_file_changed, not a refusal (review finding RB-08)."""
    w = after_decide
    path = w.folder() / f"timing_contour_{PLACE_CX3}.npy"
    path.write_bytes(path.read_bytes() + b"\n")
    files, n = w.state()[0], len(w.events())
    stop = stopped(w, "cpu")
    assert stop["reason"] == "result_file_changed" and [f["name"].rsplit("/", 1)[1] for f in stop["files"]] == [
        path.name] and stop["files"][0]["found"] == xrun.sha256_file(path)
    assert w.state()[0] == files and not os.path.lexists(w.lock) and w.record("timing_cpu") is None
    assert not [e for e in w.events()[n:] if e["kind"] == "mps_lock"] and "ps" not in w.m.calls


# ------------------------------------------------------------------ gflops


def stub_gflops(mp, n=None, printed=None):
    """network_flops and scene_gflops in place of the real ones (they need torch and real networks): the flops of a pass
    are a power of two, the numbers of a scene its place in T order."""
    flops = {896: 1 << 20, 800: 1 << 18, "cls800": 1 << 16, "cls400": 1 << 14}
    mp.setattr(xtiming, "network_flops", lambda model, size: flops["cls800" if getattr(model, "tag", "") == "800" else
                                                                     "cls400" if getattr(model, "tag", "") == "400"
                                                                     else size])
    mp.setattr(xtiming, "pass_counts", lambda row, keep, um, geom: {"windows": int(np.count_nonzero(keep & um))})
    mp.setattr(xtiming, "scene_gflops", lambda row, counts, f, geom: {"total": float(counts["windows"]),
                                                                      "label": "analytic, s8.11"})


def many_t(w, mp, n):
    """T of ``n`` scenes of 2 x 6 units (the first 10 are the timing subset), each with the number of its place in T
    order as kept windows."""
    ids = [f"t{k:02d}" for k in range(n)]
    start = x_outcome.start

    def bigger(args, project, log, env):
        ctx, token = start(args, project, log, env)
        ctx.t = list(ids)
        return ctx, token
    mp.setattr(x_outcome, "start", bigger)
    tab = SimpleNamespace(scenes=tuple(ids), scene=np.repeat(np.arange(n), 12), r=np.tile([1] * 6 + [2] * 6, n),
                          c=np.tile(list(range(1, 7)) * 2, n))
    mp.setattr(x_calib, "joined", lambda ctx, token: (SimpleNamespace(table=tab, scene_sets={"T": tuple(range(n))}),
                                                       None))
    keep = np.zeros(12 * n, bool)
    for k in range(n):
        keep[12 * k:12 * k + (k % 12) + 1] = True
    mp.setattr(xp2table, "kept_t", lambda token, j, row, alpha, thresholds: keep)
    geoms = {s: xp1cache.geometry_cache(table.geometry(s, 2, 6)) for s in ids}
    real = x_timing.x_tlabels._sealed
    mp.setattr(x_timing.x_tlabels, "_sealed", lambda reader, sid, kind: geoms[sid] if kind == "geometry" else real(
        reader, sid, kind))
    return ids


#: R7_SHEET.md section 3.2 from "- network_flops" to "on a small geometry." as the sheet holds it (DEC31 item 6; review
#: finding C1): the convention that gflops.json carries, with the readings of sarscreen.xtiming below
SHEET_3_2 = (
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
)
READINGS = (
    "the logical operations (and, or, not) count 0", "a sum, count or maximum over n elements counts n",
    "scalar operations (one value per chunk, band or scene) are not counted but for the Otsu bins",
    "seamask.bin_index's searchsorted over 257 edges counts 9 comparisons per value",
    "the RuntimeError check of cfar_cells is not counted",
    "per pixel is the total over H x W of the raster", "\"total\" includes the additions marked \"beyond s8.11\"")
DEC32_ITEM_1 = (
    "S-CFAR is counted on its direct linear path (the log-domain path of a chunk with a valid value above 60 dB is not "
    "modelled)",
    "the land mask counts every step as run over every block of the padded grid, an upper bound (Otsu sees only the "
    "blocks outside N; the classes do not run when the mask ends at Otsu, and the opening and components do not run "
    "when it ends at Otsu, eta, contrast or cap)")


def test_the_convention_of_gflops_json_is_the_sheet_text_the_readings_and_the_counts_of_dec32_item_1():
    """The readings where the sheet is silent, then the two counts that differ from DEC31 item 6 under their own
    heading (DEC32 item 1; check finding vC-6)."""
    conv = x_timing.CONVENTION
    assert conv.startswith(SHEET_3_2 + "\n") and conv.isascii()
    readings, _, looser = conv.partition("\nCounted differently from DEC31 item 6 (\"as the code computes it\"), as "
                                         "DEC32 item 1 decided: ")
    assert looser and "Readings of sarscreen.xtiming where the convention is silent: " in readings
    for reading in READINGS:
        assert reading in readings and reading not in looser, reading
    for count in DEC32_ITEM_1:
        assert count in looser and count not in readings, count


@pytest.mark.parametrize("n", [30, 20])
def test_gflops_per_scene_and_on_the_timing_subset(w, capsys, monkeypatch, n):
    stub_gflops(monkeypatch)
    ids = many_t(w, monkeypatch, n)
    capsys.readouterr()
    ran(w, "gflops")
    out = capsys.readouterr().out
    g = w.result("gflops.json")
    assert g["scenes"] == ids and set(g["per_scene"]) == set(xtiming.TIMED_ROWS)
    assert [d["total"] for d in g["per_scene"]["9"]] == [float((k % 12) + 1) for k in range(n)]
    assert g["timing_subset"]["9"]["total"] == {"median": 5.5, "min": 1.0, "max": 10.0}
    assert g["networks"] == {"det896": 1 << 20, "det800": 1 << 18, "cls800": 1 << 16, "cls400": 1 << 14}
    assert "s8.11" in g["convention"] and g["convention"] == x_timing.CONVENTION
    rec = w.record("timing_gflops")
    assert rec["n_scenes"] == n and set(rec["files"]) == {f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/gflops.json"}
    assert not T_ID.search(out) and len([x for x in out.splitlines() if x.startswith("row ")]) == 13
    assert x_phase2.DEVICE == "mps" and not [e for e in w.events() if e["kind"] == "mps_lock"]


def test_gflops_loads_the_networks_on_the_cpu(w, monkeypatch):
    """Sheet section 6: the four networks loaded on the CPU, DEVICE swapped as in cpu (recheck finding kc-3, check
    finding kx-2)."""
    stub_gflops(monkeypatch)
    seen = []
    for name in ("WEIGHTS_LOADER", "DETECTOR_FACTORY"):
        monkeypatch.setattr(x_phase2, name, lambda path, _f=getattr(x_phase2, name), **k:
                            seen.append(k["device"]) or _f(path, **k))
    ran(w, "gflops")
    assert seen == ["cpu"] * 4 and x_phase2.DEVICE == "mps"


def test_gflops_with_the_real_counts_on_world_r(w, monkeypatch):
    """pass_counts and scene_gflops of sarscreen.xtiming as they are (network_flops stubbed: it needs torch): on the 14
    T scenes of world R (2 x 6 units, every unit valid) row 1 runs 12 windows of det800 and row 2 12 of det896 on every
    scene, row 5 12 S-CLS passes of cls800 besides its windows; the subset spread of a constant is that constant."""
    flops = {896: 3 << 20, 800: 1 << 18, "800": 1 << 16, "400": 1 << 14}
    monkeypatch.setattr(xtiming, "network_flops", lambda model, size: flops[getattr(model, "tag", size)])
    ran(w, "gflops")
    g = w.result("gflops.json")
    assert g["scenes"] == list(T) and [len(g["per_scene"][r]) for r in xtiming.TIMED_ROWS] == [14] * 13
    one, two, five = (g["per_scene"][r][0]["networks"] for r in ("1", "2", "5"))
    assert one == {"windows": {"network": "det800", "passes": 12, "gflops_per_pass": (1 << 18) / 1e9,
                               "gflops": 12 * (1 << 18) / 1e9}}
    assert two["windows"]["passes"] == 12 and two["windows"]["gflops"] == 12 * (3 << 20) / 1e9
    assert five["S-CLS"] == {"network": "cls800", "passes": 12, "gflops_per_pass": (1 << 16) / 1e9,
                             "gflops": 12 * (1 << 16) / 1e9}
    assert g["timing_subset"]["1"]["networks"]["windows"]["passes"] == {"median": 12.0, "min": 12, "max": 12}
    assert g["timing_subset"]["1"]["networks"]["windows"]["network"] == "det800"
    assert g["networks"] == {"det896": 3 << 20, "det800": 1 << 18, "cls800": 1 << 16, "cls400": 1 << 14}


# ------------------------------------------------------------------ verify


def test_verify_after_the_four_records(after_four, capsys):
    w = after_four
    capsys.readouterr()
    ran(w, "verify")
    out = capsys.readouterr().out
    rec = w.record("timing_verify")
    named = {k: f["sha256"] for kind in ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops")
             for k, f in w.record(kind)["files"].items()}
    assert rec["files"] == named and rec["n_files"] == len(named) == 2 + 2 + 1 + 1
    assert out.rstrip().endswith("the timing records verify; the macOS update pause may end (QE5 (a))")


@pytest.mark.parametrize("name", ["session", "contour"])
def test_verify_finds_a_changed_session_or_contour_file(after_four, name):
    w = after_four
    path = w.folder() / (session_name(w) if name == "session" else f"timing_contour_{PLACE_CX3}.npy")
    path.write_bytes(path.read_bytes() + b"\n")
    stop = stopped(w, "verify")
    assert stop["reason"] == "result_file_changed" and stop["files"][0]["name"].endswith(path.name)
    assert w.record("timing_verify") is None


def test_verify_needs_all_four_records(after_decide, capsys):
    cs.refused(after_decide, capsys, "run x_timing.py cpu first", "verify")


# ------------------------------------------------------------------ R8a: the carry (R8A_SHEET.md 7; DEC33 item 5)


G2 = cs.G2  # the gate report of a later opening of the same world
LATER = "2026-12-20T13:00:00Z"  # the clock of the later opening (the records of G are those of NOON)
#: the fields of a kept record that are the earlier record's timing fields, by kind (scripts/x_timing.py:449-456)
FIELDS = ("session_file", "runs", "thresholds_sha256", "weights", "timed_code", "timed_code_unchanged")
TIMED = {"timing_session": (*FIELDS, "mps"), "timing_cpu": (*FIELDS, "rows", "device", "nnpack")}
#: the fields of the earlier record that a kept record holds under carried_from (sheet section 7, note 3 section 6.1)
CARRIED = ("gate_report_sha256", "utc", "environment", "files", "inputs", "binding", "void_sessions", "trace",
           "preflight")
BASE = {"kind", "utc", "rule_version", "gate_report_sha256", "environment", "power", "peak_rss_bytes"}


def opened_again(w, monkeypatch, utc=LATER, gate=G2):
    """The later opening ``gate`` of the same world (a fix in code that the timing does not load): thresholds.json and
    its designs record are those of the opening before (equal numbers give equal bytes), the decisions record by hand;
    the clock at ``utc``."""
    raw = (w.folder() / "thresholds.json").read_bytes()
    w.gate = gate
    w.folder().mkdir(parents=True)
    (w.folder() / "thresholds.json").write_bytes(raw)
    key = f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/thresholds.json"
    files = {key: {"sha256": xrun.sha256_bytes(raw), "bytes": len(raw)}}
    t1.edit(lambda s: [s["designs"].update({gate: {"files": files}}),
                       s["decisions"].update({gate: {"files": {}, "k2": False}})] and None)
    cs.at(monkeypatch, utc)
    return w


def no_machine(monkeypatch):
    """Every reader of a timed run fails the test: the load (the script's hook and os.getloadavg, which the conditions
    of the MPS lock read), the clock and the sleep of the trace and the rounds."""
    for mod, name in ((x_timing, "LOADAVG"), (x_timing, "CLOCK"), (x_timing, "SLEEP"), (os, "getloadavg")):
        monkeypatch.setattr(mod, name, lambda *a, _n=name: pytest.fail(f"{_n} was called by a carry"))


def edit_record(kind, gate, change):
    t1.edit(lambda s: [change(s[kind][gate])] and None)


def test_a_later_opening_keeps_the_session_and_the_cpu_run_when_the_five_are_equal(after_four, monkeypatch, capsys):
    """DEC31 item 5, DEC33 item 5: the code, the thresholds, the binding, the label store and the weights equal those of
    the session of G, so session copies its files byte for byte into the folder of G2 and records them there, without
    the load, the clock, the process list, the MPS lock or a timed run, also under another macOS build (the conditions
    of section 8.9 are not read). The kept record: the timing fields of G, this opening's utc, gate, environment,
    inputs and binding, files keyed to the folder of G2, the voids of that folder (none), and G's own under
    carried_from. decide, cpu (kept too: its session was kept), gflops and verify of G2 then pass."""
    w = opened_again(after_four, monkeypatch)
    edit_record("timing_session", G, lambda r: r["void_sessions"].update({"timing_session_20261220T110000Z.jsonl": {
        "sha256": "1" * 64, "bytes": 2, "last_line": "void", "reason": "threads", "rounds": 1, "runs": 9}}))
    earlier = {k: w.record(k, G) for k in ("timing_session", "timing_cpu")}
    old, new = w.folder(G), w.folder()
    w.m.build = "26C5"  # another macOS build: a carry reads no condition of section 8.9
    stub_gflops(monkeypatch)
    no_machine(monkeypatch)
    n = len(w.events())
    capsys.readouterr()
    ran(w, "session")
    out = capsys.readouterr().out
    rec, first = w.record("timing_session"), earlier["timing_session"]
    assert f"kept the session of opening {G[:12]} (DEC31 item 5); nothing timed" in out and not T_ID.search(out)
    names = sorted(k.rsplit("/", 1)[1] for k in first["files"])
    assert names == sorted([first["session_file"], f"timing_contour_{PLACE_CX3}.npy"])
    for name in names:
        assert (new / name).read_bytes() == (old / name).read_bytes(), name
    assert rec["files"] == {f"{xrun.RESULTS_ROOT_REL}/{new.name}/{name}": first["files"][
        f"{xrun.RESULTS_ROOT_REL}/{old.name}/{name}"] for name in names}
    assert {k: rec[k] for k in TIMED["timing_session"]} == {k: first[k] for k in TIMED["timing_session"]}
    assert rec["carried_from"] == {k: first[k] for k in CARRIED}
    assert set(rec) - BASE == {*TIMED["timing_session"], "files", "inputs", "binding", "void_sessions", "carried_from"}
    assert (rec["gate_report_sha256"], rec["utc"], rec["void_sessions"]) == (G2, LATER, {})
    assert rec["environment"]["macos"]["build"] == "26C5" and first["environment"]["macos"]["build"] == "26B131"
    assert rec["inputs"]["token"]["gate_report_sha256"] == G2 and first["inputs"]["token"]["gate_report_sha256"] == G
    store = ("t_label_seal_sha256", "t_label_opening")
    assert {k: rec["inputs"][k] for k in store} == {k: first["inputs"][k] for k in store}
    assert rec["binding"] == first["binding"]
    assert not [e for e in w.events()[n:] if e["kind"] == "mps_lock"] and w.pipes.made == []
    assert not {"ps", "top"} & {c for c in w.m.calls if isinstance(c, str)}
    # decide, the cpu run (kept: rows 2, 9 and the fastest learned row of G2's own e2.json), gflops and verify
    ran(w, "decide")
    assert w.result("e2.json") == w.result("e2.json", G) and w.result("timing.json") == w.result("timing.json", G)
    capsys.readouterr()
    ran(w, "cpu")
    cpu, second = w.record("timing_cpu"), earlier["timing_cpu"]
    assert f"kept the cpu run of opening {G[:12]} (DEC31 item 5); nothing timed" in capsys.readouterr().out
    assert (new / second["session_file"]).read_bytes() == (old / second["session_file"]).read_bytes()
    assert cpu["files"] == {f"{xrun.RESULTS_ROOT_REL}/{new.name}/{second['session_file']}": second["files"][
        f"{xrun.RESULTS_ROOT_REL}/{old.name}/{second['session_file']}"]}
    assert {k: cpu[k] for k in TIMED["timing_cpu"]} == {k: second[k] for k in TIMED["timing_cpu"]}
    assert cpu["carried_from"] == {k: second[k] for k in CARRIED} and cpu["void_sessions"] == {}
    ran(w, "gflops")
    ran(w, "verify")
    assert w.record("timing_verify")["n_files"] == 6 and not [e for e in w.events()[n:] if e["kind"] == "mps_lock"]
    assert w.pipes.made == [] and not os.path.lexists(w.lock)


def test_a_kept_session_lists_the_voids_of_its_own_folder(after_session, monkeypatch):
    """Sheet section 7: the kept record lists this folder's own voids (an earlier void file of G2, here by hand), none
    from the copy; those of G stand under carried_from."""
    w = opened_again(after_session, monkeypatch)
    void_file(w, "timing_session_20261220T123000Z.jsonl", "threads")
    raw = (w.folder() / "timing_session_20261220T123000Z.jsonl").read_bytes()
    ran(w, "session")
    rec = w.record("timing_session")
    assert "carried_from" in rec and rec["void_sessions"] == {"timing_session_20261220T123000Z.jsonl": {
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "last_line": "void", "reason": "threads",
        "rounds": 0, "runs": 0}}


def test_a_kept_session_is_kept_again_by_a_third_opening_with_its_chain(after_session, monkeypatch):
    """A third opening keeps the latest earlier session (that of G2, itself kept from G): the timing fields stay those
    of G, the files are read in the folder of G2, and the carried_from of G2 stands inside the new carried_from, so the
    trace and the preflight of the timed day stay in the record (stricter than the sheet, which is silent on a
    chain)."""
    w = opened_again(after_session, monkeypatch)
    ran(w, "session")
    middle, first = w.record("timing_session"), w.record("timing_session", G)
    g3 = "a" * 64
    opened_again(w, monkeypatch, "2026-12-20T14:00:00Z", g3)
    ran(w, "session")
    rec = w.record("timing_session")
    assert rec["carried_from"]["gate_report_sha256"] == G2 and rec["carried_from"]["files"] == middle["files"]
    assert rec["carried_from"]["carried_from"] == middle["carried_from"]
    assert rec["carried_from"]["carried_from"]["trace"] == first["trace"]
    assert {k: rec[k] for k in TIMED["timing_session"]} == {k: first[k] for k in TIMED["timing_session"]}
    for name in (k.rsplit("/", 1)[1] for k in first["files"]):
        assert (w.folder() / name).read_bytes() == (w.folder(G) / name).read_bytes()


@pytest.mark.parametrize("change, name", [
    (lambda r: r.update(timed_code_unchanged=False), "code"),
    (lambda r: r["timed_code"].update({"scripts/x_timing.py": "0" * 64}), "code"),
    (lambda r: r.update(thresholds_sha256="0" * 64), "thresholds"),
    (lambda r: r["binding"].update(labels_record_sha256="0" * 64), "binding"),
    (lambda r: r["inputs"].update(t_label_seal_sha256="0" * 64), "label_store"),
    (lambda r: r["inputs"].update(t_label_opening=G2), "label_store"),
    (lambda r: r["weights"].update({"x_scls_800.pt": "9" * 64}), "weights")],  # the world's is "0" * 64
    ids=["code_unchanged", "code", "thresholds", "binding", "label_seal", "label_opening", "weights"])
def test_each_of_the_five_changed_alone_gives_a_new_timing_that_names_it(after_session, monkeypatch, change, name):
    """DEC31 item 5 "if and only if": one condition that differs (here in the record of G) and session times as now,
    with the lock, its own file and earlier_opening = {gate of G, [the name]} (critic L). The thresholds case kills the
    mutant of a carry that skips the thresholds check (sheet section 7)."""
    w = opened_again(after_session, monkeypatch)
    edit_record("timing_session", G, change)
    n = len(w.events())
    ran(w, "session")
    rec = w.record("timing_session")
    lock_cycle(w, n)
    assert rec["earlier_opening"] == {"gate_report_sha256": G, "differs": [name]} and "carried_from" not in rec
    assert rec["runs"] == 650 and rec["session_file"] != w.record("timing_session", G)["session_file"]
    assert {n.rsplit("/", 1)[1] for n in rec["files"]} == {rec["session_file"], f"timing_contour_{PLACE_CX3}.npy"}
    assert not (w.folder() / w.record("timing_session", G)["session_file"]).exists()


def test_the_earlier_session_is_the_latest_one_of_another_opening(after_session, monkeypatch):
    """Note 3 section 6.1: of the session records of other openings the one with the greatest utc; here a record of a
    third opening at 12:30 whose thresholds differ, so G2 times as now and names that opening."""
    w = opened_again(after_session, monkeypatch)
    g3 = "a" * 64
    t1.edit(lambda s: s["timing_session"].update({g3: {**json.loads(json.dumps(s["timing_session"][G])),
                                                       "utc": "2026-12-20T12:30:00Z", "thresholds_sha256": "0" * 64}})
            and None)
    ran(w, "session")
    assert w.record("timing_session")["earlier_opening"] == {"gate_report_sha256": g3, "differs": ["thresholds"]}


def test_the_first_opening_times_as_now_without_earlier_opening(after_session):
    rec = after_session.record("timing_session")
    assert "earlier_opening" not in rec and "carried_from" not in rec


def test_cpu_is_kept_only_with_its_session_and_names_what_differs(after_four, monkeypatch):
    """Sheet section 7: cpu is kept only if this opening's session record has carried_from. A session timed as now: cpu
    times as now and compares nothing (the session record names why)."""
    w = opened_again(after_four, monkeypatch)
    edit_record("timing_session", G, lambda r: r.update(thresholds_sha256="0" * 64))
    w.pipes.base = DECIDE  # the times of G: decide holds no kill
    ran(w, "session")
    ran(w, "decide")
    n = len(w.events())
    ran(w, "cpu")
    cpu = w.record("timing_cpu")
    lock_cycle(w, n)
    assert "carried_from" not in cpu and "earlier_opening" not in cpu and cpu["runs"] == 30


def test_a_cpu_run_is_timed_again_when_the_kept_session_has_another_cpu_record(after_four, monkeypatch):
    w = opened_again(after_four, monkeypatch)
    edit_record("timing_cpu", G, lambda r: r["weights"].update({"x_scls_400.pt": "9" * 64}))
    ran(w, "session")
    assert w.record("timing_session")["carried_from"]["gate_report_sha256"] == G
    ran(w, "decide")
    n = len(w.events())
    ran(w, "cpu")
    cpu = w.record("timing_cpu")
    lock_cycle(w, n)
    assert cpu["earlier_opening"] == {"gate_report_sha256": G, "differs": ["weights"]} and "carried_from" not in cpu


def test_the_rows_of_a_kept_cpu_run_are_checked(after_four, monkeypatch):
    """Sheet section 7: the rows of the kept cpu run equal rows 2, 9 and the fastest learned row of this opening by
    construction; the check is an internal assertion (exit 3, internal_error), before anything is written."""
    w = opened_again(after_four, monkeypatch)
    ran(w, "session")
    ran(w, "decide")
    edit_record("timing_cpu", G, lambda r: r.update(rows=["2", "6b", "9"]))
    before = sorted(p.name for p in w.folder().iterdir())
    assert w.run("cpu") == 3
    assert w.events()[-1]["kind"] == "internal_error" and w.record("timing_cpu") is None
    assert sorted(p.name for p in w.folder().iterdir()) == before


@pytest.mark.parametrize("what", ["changed", "missing"])
def test_a_changed_or_lost_file_of_the_earlier_opening_is_the_stop_result_file_changed(after_session, monkeypatch,
                                                                                    what):
    """DEC29 item 4 through x_outcome.earlier_results: every file of the earlier record is compared before a byte is
    copied; the stop names the earlier folder and each bad file; nothing is copied, timed or recorded."""
    w = opened_again(after_session, monkeypatch)
    first = w.record("timing_session", G)
    path = w.folder(G) / (first["session_file"] if what == "changed" else f"timing_contour_{PLACE_CX3}.npy")
    key = f"{xrun.RESULTS_ROOT_REL}/{w.folder(G).name}/{path.name}"
    if what == "changed":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        path.unlink()
    n = len(w.events())
    stop = stopped(w, "session")
    assert stop["reason"] == "result_file_changed" and f"results/xview3/{w.folder(G).name}" in stop["message"]
    assert stop["files"] == [{"name": key, "expected": first["files"][key]["sha256"],
                              "found": xrun.sha256_file(path) if what == "changed" else None}]
    assert not [e for e in w.events()[n:] if e["kind"] == "mps_lock"] and w.record("timing_session") is None
    assert not list(w.folder().glob("timing_session_*")) and w.pipes.made == []


@pytest.mark.parametrize("how", ["link", "case"])
def test_a_linked_or_case_variant_earlier_folder_is_refused(after_session, monkeypatch, capsys, how):
    """Sheet section 7: x_outcome.earlier_results refuses the folder of the earlier opening when it is a link (the
    files behind it would be read where no record or copy sees them) or is there only under another letter case of
    its name (the disk ignores case); nothing is read, copied or recorded."""
    w = opened_again(after_session, monkeypatch)
    old = w.folder(G)
    if how == "link":
        old.rename(old.with_name("aside"))
        old.symlink_to("aside", target_is_directory=True)
    else:
        old.rename(old.with_name(old.name.upper()))
    capsys.readouterr()
    assert w.run("session") == 2
    err = capsys.readouterr().err
    assert f"results/xview3/{old.name} is a link, lies behind one or is named in another letter case" in err, err
    assert w.record("timing_session") is None and not list(w.folder().glob("timing_session_*"))


def test_a_copy_over_a_file_of_other_bytes_is_the_stop_result_file_changed(after_session, monkeypatch):
    """A file in the folder of G2 under the name of a copied one, with other bytes: the stop, not the write refusal."""
    w = opened_again(after_session, monkeypatch)
    name = w.record("timing_session", G)["session_file"]
    (w.folder() / name).write_bytes(b"{}\n")
    stop = stopped(w, "session")
    assert stop["reason"] == "result_file_changed" and stop["files"] == [{
        "name": f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/{name}",
        "expected": xrun.sha256_file(w.folder(G) / name), "found": xrun.sha256_bytes(b"{}\n")}]
    assert w.record("timing_session") is None


def test_a_carry_without_room_on_the_disk_is_a_pause_before_the_copy(after_session, monkeypatch):
    """Review finding RD-5 (QA16): the carry checks the disk for the bytes it copies before the first copy. Here only
    that check of the session sees 60 GiB free (the real check, its reader replaced): the disk pause, exit 3 with no
    hold, no session file copied, no record, no lock; with room again the same command keeps the session."""
    w = opened_again(after_session, monkeypatch)
    real, n = xrun.pre_write_check, len(w.events())
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "pre_write_check", lambda path, planned, *, step, reader=None: real(
            path, planned, step=step, reader=(lambda p: 60 * GiB) if step == "session" else reader))
        assert w.run("session") == 3
    event = w.events()[-1]
    assert (event["kind"], event["guard"], event["step"]) == ("disk_pause", "pre_write", "session")
    assert w.record("timing_session") is None and not list(w.folder().glob("timing_session_*"))
    assert not [e for e in w.events()[n:] if e["kind"] == "mps_lock"] and w.pipes.made == []
    assert not xp2run.Phase2Log().open_holds()
    ran(w, "session")
    assert w.record("timing_session")["carried_from"]["gate_report_sha256"] == G


def test_no_link_covers_every_entry_of_the_results_folder(tmp_path, monkeypatch):
    """Sheet section 7 (critic M I-6): x_outcome._no_link refuses a link among the entries of results/xview3, the result
    folders of earlier openings that a carry reads, whatever the letter case of the name, and a link of any name."""
    for rel in ("results/xview3/open_x", "results/xview3/open_y", "cache/xview3_tlabels/open_x"):
        (tmp_path / rel).mkdir(parents=True)
    monkeypatch.setattr(xp2run, "cache_project", lambda: tmp_path)
    monkeypatch.setattr(xp2calib, "results_dir", lambda token: tmp_path / "results/xview3/open_x")
    monkeypatch.setattr(xp2labels, "store_root", lambda token: tmp_path / "cache/xview3_tlabels/open_x")
    x_outcome._no_link(None)
    top = tmp_path / "results/xview3"
    (top / "open_y").rename(top / "y_aside")
    for name in ("open_y", "OPEN_y", "latest"):
        (top / name).symlink_to("y_aside", target_is_directory=True)
        with pytest.raises(xrun.RunRefused, match=f"^results/xview3/{name} is a link or lies behind one"):
            x_outcome._no_link(None)
        (top / name).unlink()
    x_outcome._no_link(None)


# ------------------------------------------------------------------ R8a: the kill check (DEC33 item 11; decision 20)


GO = "2026-12-20T11:30:00Z"  # a go-ahead after the kill records of 11:00 (K2) and 11:15 (K1), before NOON
K2, K1 = "2026-12-20T11:00:00Z", "2026-12-20T11:15:00Z"
OTHER = "a" * 64  # another opening, whose timing_decisions record holds the K1 kill


def killed(w, *kills):
    """The kill records by hand: K2 in the decisions record of this opening, K1 in the timing_decisions record of
    another opening (every record of the log counts, sheet section 6)."""
    k1 = {OTHER: {"files": {}, "k1_kill": True, "utc": K1}}
    t1.edit(lambda s: [s["decisions"][G].update(k2=True, utc=K2) if "k2" in kills else None,
                       s.setdefault("timing_decisions", {}).update(k1) if "k1" in kills else None] and None)


@pytest.mark.parametrize("cmd, kill", [("session", "k2"), ("cpu", "k2"), ("cpu", "k1"), ("gflops", "k2"),
                                       ("gflops", "k1")])
def test_a_recorded_kill_refuses_without_the_go_ahead(w, capsys, cmd, kill):
    """DEC33 item 11: after a recorded K2 kill session, cpu and gflops refuse, after a K1 kill cpu and gflops; exit 2,
    nothing written (no contour file either), the record and the option named."""
    if cmd == "cpu":
        decided_by_hand(w, "5")
    killed(w, kill)
    cs.refused(w, capsys, f"x_timing.py {cmd} runs only after the author's go-ahead (decision 20): give "
                          f"--go-ahead-after-kill", cmd)
    assert not [e for e in w.events() if e["kind"] == "mps_lock"]


def test_a_k1_kill_alone_does_not_hold_the_session(w):
    killed(w, "k1")
    ran(w, "session")
    assert "go_ahead_after_kill" not in w.record("timing_session")


@pytest.mark.parametrize("copy, cmd", [("w", "preflight"), ("after_session", "decide"), ("after_four", "verify")])
def test_preflight_decide_and_verify_run_after_a_kill(request, cmd, copy):
    w = request.getfixturevalue(copy)
    killed(w, "k2", "k1")
    ran(w, cmd)


@pytest.mark.parametrize("cmd, kills", [("session", ("k2",)), ("cpu", ("k1",)), ("gflops", ("k2", "k1"))])
def test_the_go_ahead_is_recorded_and_printed(w, monkeypatch, capsys, cmd, kills):
    if cmd == "cpu":
        decided_by_hand(w, "5")
    stub_gflops(monkeypatch)
    killed(w, *kills)
    capsys.readouterr()
    ran(w, cmd, "--go-ahead-after-kill", GO)
    assert w.record(KIND[cmd])["go_ahead_after_kill"] == GO
    assert f"the author's go-ahead after the kill: {GO} (decision 20)" in capsys.readouterr().out


def test_a_kept_session_after_a_kill_records_the_go_ahead(after_session, monkeypatch, capsys):
    """DEC33 item 11 on the carry: a K2 kill of the opening G holds the session of G2 too; with the go-ahead the
    session is kept, and the kept record and its last line hold the go-ahead."""
    killed(after_session, "k2")
    w = opened_again(after_session, monkeypatch)
    cs.refused(w, capsys, "runs only after the author's go-ahead", "session")
    ran(w, "session", "--go-ahead-after-kill", GO)
    out = capsys.readouterr().out
    rec = w.record("timing_session")
    assert "carried_from" in rec and rec["go_ahead_after_kill"] == GO
    assert out.strip().splitlines()[-1] == f"the author's go-ahead after the kill: {GO} (decision 20)"


@pytest.mark.parametrize("cmd, go, text", [
    ("cpu", K1, "is not later than the latest kill record"), ("cpu", "2026-12-20T11:10:00Z", "is not later than"),
    ("session", K2, "is not later than"), ("session", "2026-12-20T10:59:59Z", "is not later than"),
    ("gflops", "2026-12-20T12:00:01Z", "lies in the future"), ("cpu", "2026-12-20 11:30:00", "YYYY-MM-DDTHH:MM:SSZ")])
def test_a_go_ahead_not_after_the_latest_kill_or_in_the_future_is_refused(w, capsys, cmd, go, text):
    """The go-ahead is later than the latest kill record that holds the command (cpu: K1 at 11:15 after K2 at 11:00) and
    not later than now (NOON); exit 2, nothing written."""
    decided_by_hand(w, "5")
    killed(w, "k2", "k1")
    cs.refused(w, capsys, text, cmd, "--go-ahead-after-kill", go)


def test_the_session_counts_only_k2_for_its_go_ahead(w):
    """Between the two kills: later than K2, so the session runs; cpu would need a time after K1."""
    killed(w, "k2", "k1")
    ran(w, "session", "--go-ahead-after-kill", "2026-12-20T11:10:00Z")


def test_a_go_ahead_without_a_kill_is_refused(w, capsys):
    """Stricter than the sheet, which is silent: a go-ahead that no kill asks for would stand in the record."""
    text = "no kill is recorded that holds x_timing.py session: give it without --go-ahead-after-kill"
    cs.refused(w, capsys, text, "session", "--go-ahead-after-kill", GO)
    killed(w, "k1")  # a K1 kill does not hold the session: the text does not say that no kill is recorded at all
    cs.refused(w, capsys, text, "session", "--go-ahead-after-kill", GO)


def test_the_kill_check_comes_before_any_result_file_is_read(w, capsys):
    """Sheet section 7: right after the start and the refusal of a second run, before RUNNERS: a changed thresholds.json
    is no stop while the kill holds the command."""
    killed(w, "k2")
    path = w.folder() / "thresholds.json"
    path.write_bytes(path.read_bytes() + b"\n")
    cs.refused(w, capsys, "runs only after the author's go-ahead", "session")


# ------------------------------------------------------------------ R8a: the contour stop (DEVIATIONS entry 34 (j))


def test_a_session_given_again_after_a_void_with_a_changed_contour_file_is_the_stop_result_file_changed(w):
    """Entry 34 (j): the contour file of the void run has other bytes when the session is given again: the stop
    result_file_changed (as R7 did for cpu), not the refusal of the write that points to an option x_timing.py does not
    have; nothing is timed or locked."""
    w.pipes.fail = lambda row, scene, n: setattr(w.m, "threads", (8, 14)) if n == 1 else None
    assert w.run("session") == 3
    path = w.folder() / f"timing_contour_{PLACE_CX3}.npy"
    good = path.read_bytes()
    path.write_bytes(good + b"\n")
    w.pipes.fail, w.m.threads = None, (10, 14)
    cs.at(w.mp, "2026-12-20T12:30:00Z")
    n, voids = len(w.events()), sorted(p.name for p in w.folder().glob("timing_session_*"))
    stop = stopped(w, "session")
    assert stop["reason"] == "result_file_changed" and stop["files"] == [{
        "name": f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/{path.name}", "expected": xrun.sha256_bytes(good),
        "found": xrun.sha256_file(path)}]
    assert "supersede" not in stop["message"] and not [e for e in w.events()[n:] if e["kind"] == "mps_lock"]
    assert sorted(p.name for p in w.folder().glob("timing_session_*")) == voids


# ------------------------------------------------------------------ one route with the real token


def test_the_route_to_preflight_and_the_lock_refusal_with_the_real_token(route, monkeypatch, capsys):  # noqa: F811
    """After open-guard, the labels, gate V, E1, the designs and the five commands of x_table1.py (tests/
    test_x_table1_script.py), x_timing.py preflight passes behind the real start, guard and token; a lock folder
    refuses every command before the start."""
    w, gate = route, lt.gate_of(route)
    t1.few(monkeypatch)
    for run, argv in ((lt.tlabels, lt.labels_argv(w)), (lt.tlabels, ("seal-labels",)), *[(cs.calib, (c,)) for c in (
            "gate-v", "e1", "designs")], *[(t1.tab, (c,)) for c in t1.COMMANDS]):
        assert run(w, *argv) == 0, w.phase2()["events"][-1]
    m = Machine()
    monkeypatch.setattr(xp2run, "SYSTEM_RUN", m.system)
    monkeypatch.setattr(x_timing, "LOADAVG", m.loadavg)
    capsys.readouterr()
    assert x_timing.main(["preflight"], project=w.proj) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert "other project processes: 0" in out and not [s for s in w.t if s in out]
    assert cs.intact(w) == gate
    lock = Path(xnet.mps_lock_path(None))
    lock.mkdir()
    for cmd in COMMANDS:
        before = ps.tree(w.proj, w.root)
        assert x_timing.main([cmd], project=w.proj) == 2 and LOCKED in capsys.readouterr().err
        assert ps.tree(w.proj, w.root) == before
    lock.rmdir()


# ------------------------------------------------------------------ the child (R7_SHEET.md section 8.4)


def _run_child(mode: str, tmp_path: Path, timeout: float = 600.0) -> dict:
    (tmp_path / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_path / "tmp")
    env.pop("PYTHONPATH", None)
    r = run_child([str(CHILD), mode, str(tmp_path), str(PROJECT / "src")], library_helpers_ok=True, cwd=str(tmp_path),
                  env=env, capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("XTIMING_CHILD ")]
    assert r.returncode == 0 and lines, (r.returncode, r.stdout[-3000:], r.stderr[-6000:])
    return json.loads(lines[-1][len("XTIMING_CHILD "):])


def test_the_child_threads_flops_and_nnpack(tmp_path):
    """Ultralytics imported, then timing.set_threads(10): (10, 14) (DEC21 item 3), also after a second predict when a
    detector can be built offline (else the main session records the class that stopped it); network_flops of a conv
    and a linear layer by hand: 2 x (8 x 16 x 16 x 3 x 3 x 3 + 2,048 x 4) = 126,976; NNPACK_OFF's check passes with
    NNPACK off and raises with it on (DEC21 item 4)."""
    threads = _run_child("threads", tmp_path / "threads")
    assert threads["after_import"] == [10, 14] and threads["refused"] == []
    assert threads.get("after_second_predict", [10, 14]) == [10, 14], threads
    assert _run_child("flops", tmp_path / "flops") == {"flops": 2 * (8 * 16 * 16 * 3 * 3 * 3 + 2048 * 4), "refused": []}
    assert _run_child("nnpack", tmp_path / "nnpack") == {"off": False, "on": "raised", "refused": []}


# ------------------------------------------------------------------ join (the joiner of R7; R7_SHEET.md 8.3 and 8.5)


def test_join_the_record_kinds_of_r7_are_new_and_made_by_their_commands():
    """Sheet sections 2.1 items 1 and 2 and 8.5: the six kinds of R7 follow the R6b kinds in xrun.RECORD_KINDS (code
    round R8a appends its own after them), none twice and none
    of x_calib.py or x_table1.py; each but the event timing_void is written by the x_timing.py command that
    x_outcome.COMMANDS names for it; none is the name of a module of the project or of a function that the caller scans
    of tests/test_xp2calib.py look for (they count string constants)."""
    import test_xp2calib as scans

    kinds = xrun.R7_RECORD_KINDS
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    n = xrun.RECORD_KINDS.index(xrun.R6B_RECORD_KINDS[-1]) + 1  # the offset form of tests/test_xrun.py (code round R8a)
    assert xrun.RECORD_KINDS[n - len(xrun.R6B_RECORD_KINDS):n] == xrun.R6B_RECORD_KINDS
    assert xrun.RECORD_KINDS[n:n + len(kinds)] == kinds
    assert not set(kinds) & {x_calib.GATE_V, x_calib.ACCEPTED, x_calib.E1, x_calib.DESIGNS, *t1.KIND.values()}
    assert "timing_void" not in x_outcome.COMMANDS
    for kind in kinds[:-1]:
        script, cmd = x_outcome.COMMANDS[kind].split(" ")
        assert script == "x_timing.py" and x_timing.KIND[cmd] == kind and cmd in x_timing.RUNNERS
    stems = {p.stem for top in ("src/sarscreen", "scripts") for p in (PROJECT / top).glob("*.py")}
    named = {f for table in scans.CALLERS.values() for f in table} | set(scans.CALLERS)
    assert not set(kinds) & (stems | named) and {"xtiming", "xsession", "x_timing"} <= stems


def test_join_importing_xtiming_xsession_and_x_timing_loads_no_torch(tmp_path):
    """Sheet section 8.5: in a plain child interpreter in which torch, torchvision and Ultralytics cannot be imported
    (each attempt is noted, then refused), importing the three modules of R7 tries none of them and loads none."""
    code = ("import sys\nTRIED = []\n\n\nclass NoTorch:\n    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('torch', 'torchvision', 'ultralytics'):\n"
            "            TRIED.append(name)\n            raise ImportError(name)\n\n\n"
            "sys.meta_path.insert(0, NoTorch())\nsys.path[:0] = sys.argv[1:]\n"
            "import sarscreen.xtiming, sarscreen.xsession, x_timing\n"
            "print(TRIED, sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'torchvision', "
            "'ultralytics')), "
            "x_timing.xtiming is sarscreen.xtiming and x_timing.xsession is sarscreen.xsession)\n")
    r = run_child(["-c", code, str(PROJECT / "src"), str(PROJECT / "scripts")], cwd=str(tmp_path),
                  env={**os.environ, "TMPDIR": str(tmp_path)}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[] [] True", (r.stdout, r.stderr[-3000:])


class _ClsModel:
    """An S-CLS model as xnet.scls_logits runs it (eval, then one call per batch): the logit of a core is that of the
    stand-in networks of tests/test_x_phase2_script.py, which made the sealed scls caches of the route."""

    def __init__(self, tag):
        self.tag = tag

    def eval(self):
        return self

    def __call__(self, cores):
        return cores.mean(axis=(1, 2, 3)) / 100 + ps.Networks.OFFSET[self.tag]


def _cls_logits(model, store, positions, *, size, batch, device):
    """xnet.scls_logits without torch, on the raw cores of each batch (what the stand-in reads)."""
    model.eval()
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    return np.concatenate([np.zeros(0)] + [np.asarray(model(store.batch(pos[b:b + batch])), np.float64)
                                            for b in range(0, pos.size, batch)])


@pytest.fixture
def own_scenes(larger_d, opened, tmp_path, monkeypatch):  # noqa: F811
    """The route of tests/test_x_calib_script.py with its own copy of the T scene folders: the timed runs read the
    rasters through the gate of the data root."""
    world = opened.copy(tmp_path / "w", share_scenes=False)
    lt.guard_env(monkeypatch, world)
    yield world
    ps.write_bits_back(tmp_path)


def test_join_the_route_of_the_six_commands_with_the_real_token_and_the_timed_pipelines(own_scenes, monkeypatch,
                                                                                        capsys):
    """Sheet section 8.3 (the route) and the joins of sections 3, 4 and 6. After open-guard, the labels, the three
    commands of x_calib.py and the five of x_table1.py, the six commands of x_timing.py run behind the real start, guard
    and token, with make_pipelines and check_outputs of sarscreen.xtiming as they are on the rasters of the three T
    scenes (the timing subset of this world; the second is under C-X3) and the stand-in networks that made the sealed
    learned caches. The stopwatch reads a fake clock of one tick per reading: T is 5 s in rows 1 and 2 and 7 s in the
    others, so E2 is not met, K1 kills (rule_v3.TIMING_SIZE is the 3 timing scenes of this world while decide runs)
    and row 5 is the fastest learned row by the tie rule; cpu and gflops then run with the author's go-ahead after the
    K1 kill, which their records hold (DEC33 item 11). Round 0 equals the sealed values exactly, and its logged
    detections, keep sets and learned scores equal them too. A changed session file is the stop result_file_changed in
    decide and in verify; it is put back and the stop released. At the end the token holds, every result file is that
    of its record, a second run of each command is refused before a label is read, the MPS lock folder is gone, and no
    record, event, summary, printed line or session line but the start line holds a T scene ID, a label position or a
    label value (timing.json and gflops.json list the T IDs under "scenes", sheet sections 4 and 6)."""
    import csv
    import itertools

    from sarscreen import timing, xsession

    w, gate = own_scenes, lt.gate_of(own_scenes)
    t1.few(monkeypatch)
    for run, argv in ((lt.tlabels, lt.labels_argv(w)), (lt.tlabels, ("seal-labels",)), *[(cs.calib, (c,)) for c in (
            "gate-v", "e1", "designs")], *[(t1.tab, (c,)) for c in t1.COMMANDS]):
        assert run(w, *argv) == 0, w.phase2()["events"][-1]
    m, ticks, loader = Machine(), itertools.count(), x_phase2.WEIGHTS_LOADER

    def weights(path, **k):
        got = loader(path, **k)
        return dataclasses.replace(got, model=_ClsModel(got.tag))
    for mod, name, value in (
            (timing, "time", SimpleNamespace(perf_counter=lambda: float(next(ticks)))),
            (xp2run, "SYSTEM_RUN", m.system),
            (x_timing, "LOADAVG", m.loadavg), (x_timing, "CLOCK", m.clock), (x_timing, "SLEEP", m.sleep),
            (x_timing, "SET_THREADS", m.set_threads), (x_timing, "THREADS", m.thread_counts),
            (x_timing, "SYNC", lambda: None), (x_timing, "NNPACK_OFF", m.nnpack_off), (x_phase2, "DEVICE", "mps"),
            (x_phase2, "WEIGHTS_LOADER", weights), (xnet, "scls_logits", _cls_logits),
            (xp2run, "mps_ready", lambda device: m.calls.append(("mps_ready", device))),
            (xp2run, "mps_facts", lambda device: {"device": device, "recommended_max_bytes": 32 * GiB,
                                                  **{n: os.environ.get(n) for n in xp2run.MPS_LIMITS}}),
            (xtiming, "network_flops", lambda model, size: (1 << 16 if model.tag == "800" else 1 << 14) if isinstance(
                model, xnet.SclsWeights) else size << 10)):
        monkeypatch.setattr(mod, name, value)
    folder, summary, n0, said = w.path(f"results/xview3/open_{gate[:12]}"), xp2run.Phase2Log().summary_path(), len(
        w.phase2()["events"]), []
    start = summary.stat().st_size

    def timed(*argv, code=0):
        n = len(w.phase2()["events"])
        capsys.readouterr()
        got = x_timing.main([str(a) for a in argv], project=w.proj)
        text = capsys.readouterr()
        said.append(text.out + text.err)
        assert got == code, (argv, got, text.err, w.phase2()["events"][n:])
        return [e for e in w.phase2()["events"][n:] if e["kind"] in ("stop", "internal_error", "interrupted")]

    def lines(name):
        return [json.loads(x) for x in (folder / name).read_text(encoding="utf-8").splitlines()]

    def changed_session_file_stops(cmd, path):
        good = path.read_bytes()
        path.write_bytes(good + b"\n")
        (stop,) = timed(cmd, code=4)
        assert stop["reason"] == "result_file_changed" and [f["name"].rsplit("/", 1)[1] for f in stop["files"]] == [
            path.name]
        path.write_bytes(good)
        ps.release_last(w)

    # preflight and session: round 0 equals the sealed T caches and the Table I keep sets
    assert timed("preflight") == [] and timed("session") == []
    sec = w.phase2()
    rec = sec["timing_session"][gate]
    got = lines(rec["session_file"])
    assert got[0]["scenes"] == list(w.t) and rec["runs"] == 13 * 3 * 5 == len([x for x in got if x["kind"] == "run"])
    assert {n.rsplit("/", 1)[1] for n in rec["files"]} == {rec["session_file"], "timing_contour_2.npy"}
    assert {x["kind"]: sorted(x) for x in got} == {  # the line fields of sheet section 4
        "start": sorted(["kind", "rows", "scenes", "repeats", "seed", "device", "alpha", "thresholds_sha256", "mps",
                         "trace"]), "warmup": ["kind", "place", "row"],
        "round": ["kind", "load_1min", "power", "round"],
        "run": sorted(["kind", "round", "row", "place", "decode", "screen", "detector", "merge", "total", "threads"]),
        "check": ["exact", "kind", "logged", "place", "row"], "end": ["kind", "runs"]}
    checks = [x for x in got if x["kind"] == "check"]
    assert len(checks) == 13 * 3 and all(all(c["exact"].values()) for c in checks)
    assert {c["row"]: sorted(c["exact"]) for c in checks if c["place"] == 2} == {
        "1": [], "2": [], "3": ["L", "keep"], "4": ["L", "group", "keep"], "5": ["L", "group"], "5b": ["L", "group"],
        "6": ["L", "group"], "6b": ["L", "group"], "7": ["L", "keep", "score_cfar"], "8": ["L", "keep", "score_cfar"],
        "9": ["L", "group", "keep", "score_cfar"], "9b": ["L", "group", "keep", "score_cfar"], "10": ["L", "keep"]}
    for c in checks:
        log = c["logged"]
        assert log["dets_equal"] is True and log["dets_timed"] == log["dets_expected"], c
        assert c["row"] not in xtiming.LEARNED_ROWS or (log["keep_differ"], log["score_max_abs"]) == (0, 0.0), c
    assert sum(c["logged"]["dets_timed"] for c in checks) > 0
    assert xsession.summarise(got)["T"] == {r: dict.fromkeys((1, 2, 3), 5.0 if r in ("1", "2") else 7.0)
                                            for r in xtiming.TIMED_ROWS}
    assert ("mps_ready", "mps") in m.calls and m.calls.count(("set_threads", 10)) == 1 + 13 + 13 * 3 * 5
    # decide: first on a changed session file, then on the one of its record
    session_file = folder / rec["session_file"]
    changed_session_file_stops("decide", session_file)
    with monkeypatch.context() as mp:
        mp.setattr(rule_v3, "TIMING_SIZE", len(w.t))
        assert timed("decide") == []
    e2 = json.loads((folder / "e2.json").read_text(encoding="utf-8"))
    assert e2["e2"] == {"S": 15.0 / 21.0, "per_scene": dict.fromkeys(("1", "2", "3"), 5.0 / 7.0),
                        "min_per_scene": 5.0 / 7.0, "level": "not met"}
    assert sorted(e2) == ["e2", "fastest_learned", "g5", "k1", "s_row"] and e2["s_row"]["rows"]["9"]["S"] == 15 / 21
    assert e2["k1"]["kill"] is True and e2["k1"]["survivors"] == [] and e2["fastest_learned"] == "5"
    assert not any(e2["g5"].values()) and "ask the author" in said[-1].strip().splitlines()[-1]
    # cpu: rows 2, 5 and 9, NNPACK checked around every forward
    go = ps.at(monkeypatch, 14)  # the go-ahead after the kill record of decide (DEC33 item 11)
    assert timed("cpu", "--go-ahead-after-kill", go) == []
    cpu = w.phase2()["timing_cpu"][gate]
    got_cpu = lines(cpu["session_file"])
    assert cpu["rows"] == ["2", "5", "9"] and cpu["runs"] == 9 and got_cpu[0]["device"] == "cpu"
    assert all(all(c["exact"].values()) and c["logged"]["dets_equal"] for c in got_cpu if c["kind"] == "check")
    assert m.calls.count("nnpack_off") == 1 and (m.calls.count("nnpack_check") - 9) % 2 == 0 < m.calls.count(
        "nnpack_check") - 9  # a pair around every forward and one after each of the 9 runs (DEC21 item 4)
    assert [x["nnpack"] for x in got_cpu if x["kind"] == "run"] == [False] * 9 and all(
        x["nnpack"] is False for x in got_cpu if x["kind"] == "run")
    # gflops on the three T scenes: 4, 4 and 3 units
    assert timed("gflops", "--go-ahead-after-kill", go) == []
    g = json.loads((folder / "gflops.json").read_text(encoding="utf-8"))
    assert sorted(g) == ["convention", "networks", "per_scene", "scenes", "timing_subset"] and sorted(
        g["timing_subset"]) == sorted(xtiming.TIMED_ROWS)
    assert g["scenes"] == list(w.t) and [len(g["per_scene"][r]) for r in xtiming.TIMED_ROWS] == [3] * 13
    assert [s["networks"]["windows"]["passes"] for s in g["per_scene"]["1"]] == [4, 4, 3]
    assert [s["networks"]["S-CLS"]["passes"] for s in g["per_scene"]["5b"]] == [4, 4, 3]
    assert g["networks"] == {"det896": 896 << 10, "det800": 800 << 10, "cls800": 1 << 16, "cls400": 1 << 14}
    # verify: first on a changed session file, then on the files of the four records
    changed_session_file_stops("verify", session_file)
    assert timed("verify") == []
    sec = w.phase2()
    timing_kinds = ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops")
    named = {n: f for kind in ("gate_v", "e1", "designs", *t1.KIND.values(), *timing_kinds)
             for n, f in sec[kind][gate]["files"].items()}
    assert named == {p.relative_to(w.proj).as_posix(): {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
                     for p in folder.rglob("*")} and len(named) == 10 + 6
    assert sec["timing_verify"][gate] == {**sec["timing_verify"][gate], "n_files": 6, "files": {
        n: f["sha256"] for kind in timing_kinds for n, f in sec[kind][gate]["files"].items()}}
    assert cs.intact(w) == gate and not os.path.lexists(xnet.mps_lock_path(None))
    # the record fields of sheet section 6, the carry fields (DEC31 item 5) equal in the session and the cpu record
    base, run = {"kind", "utc", "rule_version", "gate_report_sha256", "environment", "power", "peak_rss_bytes"}, {
        "files", "session_file", "runs", "thresholds_sha256", "weights", "trace", "preflight", "void_sessions",
        "timed_code", "timed_code_unchanged", "binding", "inputs"}
    assert {k: set(sec[k][gate]) - base for k in KIND.values() if k in sec} == {
        "timing_session": run | {"mps"}, "timing_cpu": run | {"rows", "device", "nnpack", "go_ahead_after_kill"},
        "timing_decisions": {"files", "level", "S_9", "min_per_scene", "k1_kill", "survivors", "g5", "fastest_learned"},
        "timing_gflops": {"files", "weights", "n_scenes", "go_ahead_after_kill"}, "timing_verify": {"files", "n_files"}}
    assert sec["timing_cpu"][gate]["go_ahead_after_kill"] == sec["timing_gflops"][gate]["go_ahead_after_kill"] == go
    rec, cpu = sec["timing_session"][gate], sec["timing_cpu"][gate]
    assert rec["timed_code_unchanged"] is cpu["timed_code_unchanged"] is True and rec["timed_code"] == cpu["timed_code"]
    assert {"scripts/x_timing.py", "src/sarscreen/xtiming.py", "src/sarscreen/xsession.py"} <= set(rec["timed_code"])
    assert rec["inputs"] == cpu["inputs"] == sec["designs"][gate]["inputs"] and rec["binding"] == cpu["binding"]
    assert (cpu["device"], cpu["nnpack"], sec["timing_gflops"][gate]["n_scenes"]) == ("cpu", False, len(w.t))
    # no T scene ID, label position or label value but in the start lines (and the scenes lists of two result files)
    with lt.csv_of(w).open(encoding="utf-8", newline="") as f:
        values = {r[k] for r in csv.DictReader(f) if r["scene_id"] in w.t for k in ("detect_lat", "detect_lon") if r[k]}
    assert len(values) >= 2 * 3 * 9
    pairs = [rf"\b{r}, ?{c}\b" for r, c, *_ in lt.ROWS]  # a label position as a list, a tuple or text
    texts = [*said, summary.read_bytes()[start:].decode("utf-8"), json.dumps([sec[k][gate] for k in KIND.values()]),
             json.dumps(sec["events"][n0:]), json.dumps(got[1:]), json.dumps(got_cpu[1:]),
             (folder / "e2.json").read_text(encoding="utf-8"),
             json.dumps({k: v for k, v in g.items() if k != "scenes"}),
             json.dumps({k: v for k, v in json.loads((folder / "timing.json").read_text()).items() if k != "scenes"})]
    for text in texts:
        assert not [s for s in w.t if s in text] and not [v for v in values if v in text], text[:500]
        assert not re.search(r"\b797\b", text) and not [rc for rc in pairs if re.search(rc, text)], text[:500]
    assert got_cpu[0]["scenes"] == list(w.t) and json.loads((folder / "timing.json").read_text())["scenes"] == list(w.t)
    # a second run of each command is refused before a label is read
    for mod, name in ((x_calib, "joined"), (x_timing.x_tlabels, "_reader"), (x_timing.x_tlabels, "_sealed")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("a label or a sealed T cache was read"))
    for cmd in COMMANDS:
        before = ps.tree(w.proj, w.root)
        capsys.readouterr()
        assert x_timing.main([cmd], project=w.proj) == 2
        err = capsys.readouterr().err
        assert "stands already: the results of an opening are never overwritten" in err and ps.tree(
            w.proj, w.root) == before, (cmd, err)
    assert not os.path.lexists(xnet.mps_lock_path(None))


@pytest.mark.parametrize("cmd", ["session", "cpu"])
def test_join_a_session_file_changed_under_a_void_run_is_the_stop_result_file_changed(w, cmd):
    """Sheet sections 6 and 7: SessionFile.final() follows run_timing also when the run is void, so a session file
    changed under the command is the stop result_file_changed (exit 4) and no void (exit 3); the file stays."""
    if cmd == "cpu":
        decided_by_hand(w, "5")

    def fail(row, scene, n):
        if (n, row, scene.place) == (0, "2", 1):
            (path,) = w.folder().glob(f"timing_{cmd}_*.jsonl")
            with path.open("ab") as f:
                f.write(b"\n")
            w.m.threads = (8, 14)
    w.pipes.fail = fail
    n = len(w.events())
    stop = stopped(w, cmd)
    lock_cycle(w, n)
    (path,) = w.folder().glob(f"timing_{cmd}_*.jsonl")
    assert stop["reason"] == "result_file_changed" and [f["name"] for f in stop["files"]] == [
        f"{xrun.RESULTS_ROOT_REL}/{w.folder().name}/{path.name}"]
    assert stop["files"][0]["found"] == xrun.sha256_file(path) != stop["files"][0]["expected"]
    assert not [e for e in w.events()[n:] if e["kind"] == "timing_void"] and w.record(KIND[cmd]) is None
