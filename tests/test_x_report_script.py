"""scripts/x_report.py (code round R8b of xview3_dev/PHASE2_PLAN.md, P2-12; DEC33 item 2, DEC35; R8B_SHEET.md sections
5 and 7): the report on the results, the figures, the seal of the results folder and check-text; the final
verification and the exit report are in part V below.

The route world is the raster world of tests/test_x_calib_script.py behind the real guard, token and start, after every
command of P2-27 to P2-36 with few bootstrap draws (the chain and the items of tests/test_x_secondary_script.py); the
timed session and the CPU run of P2-33 and P2-35 are session files written by hand, and decide, gflops and verify of
x_timing.py read them. Each test works on its own copy. No torch, no matplotlib, no network.
"""

import ast
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

import test_x_calib_script as cs
import test_x_g0x_binding as gb
import test_x_phase2_script as ps
import test_x_secondary_script as xs2
import test_x_tlabels_script as lt
import x_cachelist
import x_download
import x_g0x
import x_outcome
import x_report
import x_secondary
import x_tcachelist as tcl
import x_timing
from _xstandin import run_child
from sarscreen import rule_v3, xguard, xnet, xp2calib, xp2report, xp2run, xroot, xrun, xsession, xtiming
from test_x_calib_script import larger_d  # noqa: F401
from test_x_table1_script import calibrated, made, world_r  # noqa: F401
from test_x_tlabels_script import opened  # noqa: F401

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (PROJECT / "scripts/x_report.py").read_text(encoding="utf-8")
#: the records that the report reads and the two that it writes before the seal, written out (note 3 PN3)
RESULT_KINDS = ("gate_v", "e1", "designs", "table1_rows", "table1_match", "table1_f1", "family", "decisions",
                "timing_session", "timing_decisions", "timing_cpu", "timing_gflops", "timing_verify", *xs2.KINDS)
REPORT_KINDS = ("results_report", "results_figures")
GUARDED = ("results", "figures", "seal-results")
RECORD = dict(zip(GUARDED, (*REPORT_KINDS, "results_read_only")))
#: seconds of the timed runs by hand: {row: the median at places 1, 2 and 3}; every other timed row 4 s everywhere
SECONDS = {"1": (10.0, 10.0, 10.0), "2": (8.0, 8.0, 8.0), "9": (2.0, 2.0, 2.5)}
SPLIT = {"decode": 0.5, "screen": 0.25, "merge": 0.25}  # the detector takes the rest
ROUNDS = (0.0, 0.25, 0.5, -0.25, -0.5)  # what each round adds to the total: the median stays, the IQR is 0.5 s
VOID_NAME = "timing_session_20261219T060000Z.jsonl"
#: the marker lines of the QC12 values, written out (the README and INTERFACES 20.34 show the same two lines)
BEGIN, END = "<!-- QC12 published values: begin -->", "<!-- QC12 published values: end -->"
PAIR = f"{BEGIN}\nF1 0.604 (challenge winner)\n{END}\n"
TOP = "---\n\n## Phase 2\n\nState: no label of T was read.\n\n"  # what a house-style draft holds above its entry


# ------------------------------------------------------------------ the worlds


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def session_lines(rows, scenes, sha, *, cpu=False, seconds=SECONDS):
    """The lines of a complete session file (cpu: one round, NNPACK off) in the order of the timing code."""
    n = 1 if cpu else rule_v3.TIMING_REPEATS
    lines = [{"kind": "start", "rows": list(rows), "scenes": list(scenes), "repeats": n, "seed": 7,
              "device": "cpu" if cpu else "mps", "alpha": 0.05, "thresholds_sha256": sha, "mps": {}, "trace": {},
              **({"nnpack": False} if cpu else {})}]
    lines += [{"kind": "warmup", "row": r, "place": 1} for r in rows]
    order = xsession.timing_order(rows, range(1, len(scenes) + 1), repeats=n, seed=7)
    for k in range(n):
        lines.append({"kind": "round", "round": k, "load_1min": 1.0, "power": "AC Power"})
        for _, r, p in (x for x in order if x[0] == k):
            total = seconds.get(r, (4.0, 4.0, 4.0))[p - 1] + ROUNDS[k]
            lines.append({"kind": "run", "round": k, "row": r, "place": p, "total": total, **SPLIT,
                          "detector": total - 1.0, "threads": [10, 14], **({"nnpack": False} if cpu else {})})
            lines += [{"kind": "check", "row": r, "place": p, "exact": {}, "logged": {}}] if k == 0 else []
    return [*lines, {"kind": "end", "runs": len(order)}]


def put_file(w, name, data):
    """A file of the results folder of this opening; returns its entry for a record's files map."""
    key = f"{out(w)}/{name}"
    w.path(key).write_bytes(data)
    return {key: {"sha256": xrun.sha256_bytes(data), "bytes": len(data)}}


def put_record(w, kind, **fields):
    gate = lt.gate_of(w)
    xp2run.Phase2Log().write_once((kind, gate), xrun.make_record(
        kind, gate_report_sha256=gate, environment=xp2run.run_environment(), **fields))


def timed_by_hand(w, kind, rows, name, seconds=SECONDS):
    """The record and the session file of a timed session or CPU run (x_timing.py: _session_or_cpu), with one void
    session file of the same morning beside the session."""
    sec, gate = w.phase2(), lt.gate_of(w)
    sha = sec["designs"][gate]["files"][f"{out(w)}/thresholds.json"]["sha256"]
    lines = session_lines(rows, sec["t_sets"]["timing"], sha, cpu=kind == "timing_cpu", seconds=seconds)
    void = {}
    if kind == "timing_session":
        data = json_bytes(lines[0]) + json_bytes({"kind": "void", "reason": "conditions", "rounds_done": 0,
                                                  "runs_done": 0})
        put_file(w, VOID_NAME, data)
        void = xsession.earlier_sessions(w.path(out(w)), "timing_session_", exclude=None)
        assert list(void) == [VOID_NAME]
    more = {"mps": {}} if kind == "timing_session" else {"rows": list(rows), "device": "cpu", "nnpack": False}
    put_record(w, kind, files=put_file(w, name, b"".join(map(json_bytes, lines))), session_file=name,
               runs=lines[-1]["runs"], thresholds_sha256=sha, weights={}, trace={}, preflight={}, void_sessions=void,
               timed_code={}, timed_code_unchanged=True, binding={}, inputs={}, **more)


def timing(w, mp, seconds=SECONDS, *go):
    """The five timing records: the two timed runs by hand, decide, gflops and verify by x_timing.py with the timing
    subset of this world (3 scenes) and network counts by hand."""
    timed_by_hand(w, "timing_session", xtiming.TIMED_ROWS, "timing_session_20261219T070000Z.jsonl", seconds)
    mp.setattr(rule_v3, "TIMING_SIZE", len(w.t))
    mp.setattr(rule_v3, "K1_MIN_FASTER_SCENES", len(w.t))
    mp.setattr(xtiming, "network_flops", lambda model, size: size << 20)
    assert x_timing.main(["decide"], project=w.proj) == 0, w.phase2()["events"][-1]
    fastest = w.phase2()["timing_decisions"][lt.gate_of(w)]["fastest_learned"]
    rows = [r for r in xtiming.TIMED_ROWS if r in ("2", fastest, "9")]
    timed_by_hand(w, "timing_cpu", rows, "timing_cpu_20261219T090000Z.jsonl", seconds)
    for argv in (["gflops", *go], ["verify"]):
        assert x_timing.main(argv, project=w.proj) == 0, w.phase2()["events"][-1]


def guard(mp, w, hours=13):
    """lt.guard_env with every default that the function fixtures of conftest.py set, so a world built once per module
    has them as well (sheet section 2 item 7), and the timing places of the 3 scenes of this world for the report."""
    lt.guard_env(mp, w, hours)
    for mod in (x_g0x, x_download):
        mp.setattr(mod, "DEFAULT_TRASH", w.base / "Trash")
    mp.setattr(x_report, "PLOTTER", None)
    mp.setattr(xp2report, "PLACES", ("1", "2", "3"))


def out(w, gate=None) -> str:
    return f"results/xview3/open_{(gate or lt.gate_of(w))[:12]}"


@pytest.fixture(scope="module")
def route_world(larger_d, opened, tmp_path_factory):  # noqa: F811
    """Plan P2-27 to P2-36 done in one opening, no kill: every record of RESULT_KINDS, t_item15 and t_labels_read_only
    stand; results, figures and seal-results are still to run. Never changed: a test takes a copy (``world``)."""
    w = opened.copy(tmp_path_factory.mktemp("x_report_route") / "w")
    with pytest.MonkeyPatch.context() as mp:
        guard(mp, w)
        w.edit("validation", cx3_of_d)
        xs2.chain(w, mp)
        timing(w, mp)
        xs2.few_draws(mp)
        assert xs2.sec_run(w, "all", "--b", 2000) == 0, w.phase2()["events"][-1]
    yield w
    ps.write_bits_back(w.base)


def cx3_of_d(data):
    """The C-X3 count of D in the c2x record, as x_phase1.py c2x writes it, bound in the phase-1 verification."""
    p = data["phase1"]
    p["c2x"].update(n_cx3=2)
    (v,) = [e for e in p["events"] if e.get("kind") == "verification" and e.get("stage") == "all"]
    v["cache_hashes"]["records"]["phase1.c2x"] = x_cachelist.record_sha256(p["c2x"])


def k1_kill(section):
    """A K1 kill in the timing_decisions record of every opening that has one."""
    for rec in section["timing_decisions"].values():
        rec.update(k1_kill=True, survivors=[])


@pytest.fixture(scope="module")
def k1_world(route_world, tmp_path_factory):
    """The route world with a K1 kill: one edited timing_decisions record, its time that of the decide run."""
    w = route_world.copy(tmp_path_factory.mktemp("x_report_k1") / "w")
    w.edit("public", lambda data: k1_kill(data["phase2"]))
    yield w
    ps.write_bits_back(w.base)


def taken(source, tmp_path, mp, hours=14):
    """A copy of a module world for one test, an hour later by the world's clock."""
    w = source.copy(tmp_path / "w")
    guard(mp, w, hours)
    return w


@pytest.fixture
def world(route_world, tmp_path, monkeypatch):
    yield taken(route_world, tmp_path, monkeypatch)
    ps.write_bits_back(tmp_path)


@pytest.fixture
def killed(k1_world, tmp_path, monkeypatch):
    yield taken(k1_world, tmp_path, monkeypatch)
    ps.write_bits_back(tmp_path)


def run(w, *argv) -> int:
    return x_report.main([str(a) for a in argv], project=w.proj)


def test_the_worlds(route_world, k1_world):
    """What the fixtures promise to the tests of both parts."""
    for w in (route_world, k1_world):
        sec, gate = w.phase2(), lt.gate_of(w)
        assert all(list(sec[k]) == [gate] for k in (*RESULT_KINDS, "t_item15", "t_labels_read_only"))
        assert not {*RECORD.values()} & set(sec) and sec["decisions"][gate]["k2"] is False
        files = {k: f["sha256"] for kind in RESULT_KINDS if kind != "timing_verify"
                 for k, f in sec[kind][gate]["files"].items()}
        assert sorted(files) == sorted(p.relative_to(w.proj).as_posix() for p in w.path(out(w)).iterdir()
                                       if p.name != VOID_NAME)
        assert files == {k: xrun.sha256_file(w.path(k)) for k in files}
    assert route_world.phase2()["timing_decisions"][gate]["level"] == "primary"
    assert [w.phase2()["timing_decisions"][gate]["k1_kill"] for w in (route_world, k1_world)] == [False, True]


# ------------------------------------------------------------------ the command line and the starts


A_TIME = "2026-12-19T20:00:00Z"


def closed(w, capsys, text, *argv):
    """Exit 2 with ``text``; not one file of the project or the data root changed. Returns what was printed."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    code = run(w, *argv)
    said = capsys.readouterr()
    assert code == 2 and text in said.err, (code, said.err)
    assert ps.tree(w.proj, w.root) == before
    return said.out + said.err


def ended(w, code, kind, *argv):
    """The run ends with ``code`` and one event of ``kind``; no other record and no result file is new."""
    before, n = ps.tree(w.path("results"), w.path("cache")), len(w.phase2()["events"])
    sec = {k: v for k, v in w.phase2().items() if k not in ("events", "updated_utc")}
    assert run(w, *argv) == code
    now = w.phase2()
    (event,) = now["events"][n:]
    assert (event["kind"], event["step"]) == (kind, argv[0]), event
    assert {k: v for k, v in now.items() if k not in ("events", "updated_utc")} == sec
    assert ps.tree(w.path("results"), w.path("cache")) == before
    return event


def test_the_kinds_the_commands_and_the_planned_bytes():
    assert (*RESULT_KINDS, *REPORT_KINDS) == (*xp2report.RESULT_KINDS, *xp2report.REPORT_KINDS)
    assert x_report.RECORDS == RECORD and tuple(x_report.RUNNERS) == GUARDED
    assert x_report.COMMANDS == {**x_outcome.COMMANDS, "t_item15": "x_tlabels.py item15-t",
                                 "gate_v_accepted": "x_calib.py accept-v", "results_report": "x_report.py results",
                                 "results_figures": "x_report.py figures",
                                 "results_read_only": "x_report.py seal-results"}
    assert not {*RECORD.values()} & set(x_outcome.COMMANDS)  # the timed code keeps its table (note 3 MT3)
    assert set(RESULT_KINDS) == set(x_outcome.COMMANDS) and x_report.PLANNED_BYTES == 67_108_864


def test_the_command_line(tmp_path, capsys):
    p = x_report._parser()
    for bad in ([], ["report"], ["results", "--confirmed", "1=x"], ["verify-all", "--go-ahead-after-kill", A_TIME],
                ["exit-report", "--go-ahead-after-kill", A_TIME], ["exit-report", "--confirmed"], ["results", "x"],
                ["check-text", "--root", "x"], ["figures", "--go-ahead-after-kill"], ["seal-results", "--file", "x"],
                ["check-text"]):
        capsys.readouterr()
        assert x_report.main(bad, project=tmp_path) == 2, bad
        assert "error:" in capsys.readouterr().err, bad
    assert x_report.main(["--help"], project=tmp_path) == 0 and list(tmp_path.iterdir()) == []
    for cmd in (*GUARDED, "verify-all", "exit-report"):
        assert p.parse_args([cmd]).root is None
    assert p.parse_args(["results", "--go-ahead-after-kill", A_TIME]).go_ahead_after_kill == A_TIME
    args = p.parse_args(["exit-report", "--confirmed", f"1={A_TIME}", "--confirmed", "x"])
    assert args.confirmed == [f"1={A_TIME}", "x"] and p.parse_args(["exit-report"]).confirmed == []
    args = p.parse_args(["check-text", "--file", "a.md"])
    assert (args.file, args.qc12) == ("a.md", False) and p.parse_args(["check-text", "--qc12"]).qc12 is True


@pytest.mark.parametrize("argv", [[c] for c in (*GUARDED, "verify-all", "exit-report")] + [
    ["check-text", "--file", "a.md"], ["check-text", "--qc12"]])
def test_every_command_starts_with_the_real_freeze_check(tmp_path, capsys, argv):
    """Nothing is replaced here: a project without the frozen files is refused and gets no file."""
    assert x_report.main(argv, project=tmp_path) == 2
    assert capsys.readouterr().err and list(tmp_path.iterdir()) == []


def test_the_source():
    tree = ast.parse(SOURCE)
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body")
    assert ast.unparse(body.body[1] if ast.get_docstring(body) else body.body[0]) == "xroot.verify_freeze(project)"
    assert "xroot.data_root(None)" in ast.get_docstring(tree)
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"replace_bytes", "unlink", "rename", "rmtree", "remove", "write_text"} & names
    assert "x_timing" not in xs2.imported(PROJECT / "scripts/x_report.py")  # critic L cut 5
    assert {"xexit", "x_tcachelist", "xp2report"} <= xs2.imported(PROJECT / "scripts/x_report.py")


def spies(mp, calls, *specs):
    for mod, name, what in specs:
        real = getattr(mod, name)
        mp.setattr(mod, name, lambda *a, _r=real, _w=what, **k: calls.append(_w(*a, **k)) or _r(*a, **k))


@pytest.mark.parametrize("cmd", GUARDED)
def test_the_order_of_the_three_guarded_commands(world, monkeypatch, cmd):
    """Start (a) of sheet 5.1: the freeze by name, x_outcome.start, the disk check, the kill check, gate V, no second
    record, then the command; the kill text names the three commands."""
    calls = []
    real = x_outcome.start

    def start(*a):
        calls.append("start")
        with monkeypatch.context() as mp:  # the freeze of x_outcome.start's own preflight is not the first one
            mp.setattr(xroot, "verify_freeze", freeze)
            return real(*a)
    freeze = xroot.verify_freeze
    monkeypatch.setattr(x_outcome, "start", start)
    spies(monkeypatch, calls, (xroot, "verify_freeze", lambda p: ("freeze", p == world.proj)),
          (xrun, "start_guard", lambda path, n, *, step: (path, n, step)),
          (x_secondary, "_go_ahead", lambda ctx, *, what: what),
          (xp2calib, "require_gate_v", lambda token, section: "gate V"),
          (x_report.x_calib, "_refuse_second", lambda ctx, token, kind: kind))
    monkeypatch.setattr(x_report, "RUNNERS", {cmd: lambda ctx, token, go: calls.append((
        type(ctx).__name__, token.gate_report_sha256, go)) or "said"})
    assert run(world, cmd) == 0
    assert calls == [("freeze", True), "start", (xp2run.results_root(), 64 * 1024 ** 2, cmd),
                     "each of the x_report.py commands results, figures and seal-results", "gate V", RECORD[cmd],
                     ("Ctx", lt.gate_of(world), None)]


def test_verify_all_and_the_exit_report_start_without_the_checks_of_the_results(killed, monkeypatch):
    """Starts (b) and (c): verify-all gets the token and no kill check, no check of gate V and no second-run check; the
    exit report gets the preflight alone, so a hold, a failed gate V or a closed guard does not stop it."""
    calls = []
    for mod, name in ((x_secondary, "_go_ahead"), (xp2calib, "require_gate_v"), (x_report.x_calib, "_refuse_second"),
                      (xrun, "start_guard")):
        monkeypatch.setattr(mod, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} was called"))
    monkeypatch.setattr(x_report, "run_verify_all", lambda ctx, token, args: calls.append(
        (ctx.t == killed.t, token.gate_report_sha256, args.cmd)) or (0, "verified"))
    monkeypatch.setattr(x_report, "run_exit_report", lambda ctx, args: calls.append(
        (ctx.t, ctx.gate_sha, args.confirmed)) or (0, "reported"))
    gate = lt.gate_of(killed)
    assert run(killed, "verify-all") == 0 and run(killed, "verify-all") == 0
    assert calls == [(True, gate, "verify-all")] * 2
    killed.edit("public", lambda data: data["phase2"].pop("guard_open"))
    assert run(killed, "verify-all") == 2 and len(calls) == 2
    with monkeypatch.context() as mp:
        mp.setattr(x_outcome, "start", lambda *a: pytest.fail("the exit report asked for a token"))
        assert run(killed, "exit-report", "--confirmed", "1=x") == 0
    assert calls[2:] == [([], gate, ["1=x"])]


# ------------------------------------------------------------------ the kill, gate V and the records


@pytest.mark.parametrize("cmd", GUARDED)
def test_after_a_kill_the_three_commands_wait_for_the_go_ahead(killed, capsys, monkeypatch, cmd):
    """Decision 20, DEC33 item 11 (note 3 SR11): no go-ahead, one at the time of the kill, one in the future: refused
    before a result file is read."""
    monkeypatch.setattr(x_report, "RUNNERS", {cmd: lambda *a: pytest.fail("the command ran")})
    w, gate, after = killed, lt.gate_of(killed), ps.at(monkeypatch, 15)
    ps.at(monkeypatch, 14)
    killed_at = w.phase2()["timing_decisions"][gate]["utc"]
    kill = f"the timing_decisions record of the opening {gate[:12]} holds a kill (k1_kill, {killed_at})"
    closed(w, capsys, f"{kill}: after a kill each of the x_report.py commands results, figures and seal-results needs "
                      f"the author's go-ahead, --go-ahead-after-kill YYYY-MM-DDTHH:MM:SSZ later than it (decision 20)",
           cmd)
    closed(w, capsys, f"--go-ahead-after-kill {killed_at} is not later than the latest kill", cmd,
           "--go-ahead-after-kill", killed_at)
    closed(w, capsys, "lies in the future", cmd, "--go-ahead-after-kill", after)


def test_a_go_ahead_without_a_kill_is_refused(world, capsys):
    closed(world, capsys, "--go-ahead-after-kill: no kill is recorded", "results", "--go-ahead-after-kill", A_TIME)


@pytest.mark.parametrize("cmd", GUARDED)
def test_the_three_commands_wait_for_gate_v_and_run_once(world, capsys, monkeypatch, cmd):
    monkeypatch.setattr(x_report, "RUNNERS", {cmd: lambda *a: pytest.fail("the command ran")})
    gate = lt.gate_of(world)
    put_record(world, RECORD[cmd], files={f"{out(world)}/x": {}})
    closed(world, capsys, f"the {RECORD[cmd]} record of this opening stands already", cmd)
    world.edit("public", lambda data: data["phase2"]["gate_v"][gate].update(passed=False))
    closed(world, capsys, "gate V of this opening did not pass", cmd)


def test_too_little_disk_is_a_pause_before_the_command(world, monkeypatch):
    monkeypatch.setattr(x_report, "RUNNERS", {"results": lambda *a: pytest.fail("the command ran")})
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * 1024 ** 3 + 64 * 1024 ** 2 - 1)
    assert ended(world, 3, "disk_pause", "results")["guard"] == "start"


# ------------------------------------------------------------------ the shared helpers


@pytest.fixture
def ctx_token(world):
    """The context and the token of one guarded start of the world."""
    args = x_report._parser().parse_args(["results"])
    return x_outcome.start(args, world.proj, xp2run.Phase2Log(), {})


def test_need_names_the_command_of_the_first_missing_record(world, ctx_token):
    ctx, token = ctx_token
    section = x_report._need(ctx, token, RESULT_KINDS)
    assert section == world.phase2()
    for kind, command in (("gate_v", "x_calib.py gate-v"), ("timing_cpu", "x_timing.py cpu"),
                          ("t_item15", "x_tlabels.py item15-t"), ("secondary_far", "x_secondary.py far")):
        world.edit("public", lambda data: data["phase2"].pop(kind))
        with pytest.raises(xrun.RunRefused) as e:
            x_report._need(ctx, token, (*RESULT_KINDS, "t_item15") if kind != "t_item15" else ("t_item15",))
        first = next(k for k in (*RESULT_KINDS, "t_item15") if k not in world.phase2()) if kind != "t_item15" else kind
        command = x_report.COMMANDS[first] if first != kind else command
        assert str(e.value) == f"no {first} record of this opening of the guard: run {command} first"
    with pytest.raises(xrun.RunRefused, match="no results_figures record of this opening .* run x_report.py figures"):
        x_report._need(ctx, token, ("results_figures",))


def test_compare_reads_the_bytes_and_stops_once_for_every_bad_file(world, ctx_token):
    """DEC29 item 4: missing, changed, a link with the right bytes, a folder: one stop that names them all."""
    ctx, token = ctx_token
    top = out(world)
    names = ["e1.json", "h1.json", "designs.json", "family.json", "decisions.json"]
    listed = {f"{top}/{n}": xrun.sha256_file(world.path(f"{top}/{n}")) for n in names}
    got = x_report._compare(ctx, listed)
    assert got == {k: world.path(k).read_bytes() for k in listed}
    e1, h1, designs, family, _ = (world.path(k) for k in listed)
    e1.unlink()
    h1.write_bytes(h1.read_bytes() + b" ")
    designs.rename(world.base / "designs.json")
    designs.symlink_to(world.base / "designs.json")
    family.unlink()
    family.mkdir()
    with pytest.raises(xrun.RunStop) as e:
        x_report._compare(ctx, listed)
    fields = e.value.record_fields
    assert fields["reason"] == "result_file_changed" and "of this opening" in str(e.value)
    assert [(f["name"].rsplit("/", 1)[1], f["expected"] == listed[f["name"]], f["found"]) for f in fields["files"]] == [
        ("designs.json", True, None), ("e1.json", True, None), ("family.json", True, None),
        ("h1.json", True, xrun.sha256_file(h1))]


def test_t_ids_hold_t_and_every_public_scene_of_the_log(world, ctx_token):
    """Replaced scenes included (a public scene that failed G0-X stands in the log and not in T); without a t_sets
    record and with an empty context (the exit report before T) the log alone."""
    ctx, _ = ctx_token
    logged = set(world.log("public")["g0x"]["scenes"])
    assert set(world.t) < logged and set(x_report._t_ids(ctx)) == logged
    world.edit("public", lambda data: data["g0x"]["scenes"].clear())
    assert x_report._t_ids(ctx) == world.t
    world.edit("public", lambda data: data["phase2"].pop("t_sets") and data["g0x"]["scenes"].update(abc={}))
    assert x_report._t_ids(dataclasses.replace(ctx, t_log={}, t=[])) == ["abc"]


def test_a_summary_that_names_a_public_scene_is_an_error_and_is_not_written(world, ctx_token):
    ctx, _ = ctx_token
    assert x_report._summary(ctx, "results", ["two files"]).startswith("x_report results (")
    before = xp2run.Phase2Log().summary_path().read_bytes()
    other = next(s for s in world.log("public")["g0x"]["scenes"] if s not in world.t)
    for sid in (world.t[1], other):
        with pytest.raises(ValueError) as e:
            x_report._summary(ctx, "results", ["two files", f"of {sid}"])
        assert sid not in str(e.value)
    assert xp2run.Phase2Log().summary_path().read_bytes() == before


def test_the_json_bytes_are_those_of_the_result_files(world, ctx_token):
    """The encoding of x_calib._write (note 1 section 3.5): equal bytes for one content."""
    ctx, token = ctx_token
    content = {"b": [1.5, None, float("inf"), np.float64(0.1), np.int64(3)], "a": {"x": True, "y": -float("inf")}}
    raw = x_report._json_bytes("made.json", content)
    assert raw == b'{"a":{"x":true,"y":"-inf"},"b":[1.5,null,"inf",0.1,3]}\n'
    x_report.x_calib._write(token, {"made.json": content})
    assert world.path(f"{out(world)}/made.json").read_bytes() == raw
    with pytest.raises(ValueError) as e:
        x_report._json_bytes("made.json", {"a": float("nan")})
    assert str(e.value) == "made.json: an undefined number is not null; nothing is written"


def test_write_files_checks_the_disk_once_and_takes_equal_files_only(world, ctx_token, monkeypatch):
    ctx, token = ctx_token
    guards = []
    spies(monkeypatch, guards, (xrun, "pre_write_check", lambda path, n, *, step: (path, n, step)))
    data = {"b.pdf": b"%PDF", "a.json": b"{}\n"}
    top = world.path(out(world))
    want = {f"{out(world)}/{n}": {"sha256": xrun.sha256_bytes(b), "bytes": len(b)} for n, b in data.items()}
    assert x_report._write_files(token, data) == want and list(x_report._write_files(token, data)) == sorted(want)
    assert guards == [(top, 7, "result files")] * 2 and (top / "b.pdf").read_bytes() == b"%PDF"
    (top / "c.md").write_bytes(b"other")
    with pytest.raises(xrun.WriteOnceRefused):
        x_report._write_files(token, {"c.md": b"mine"})
    assert (top / "c.md").read_bytes() == b"other"
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 60 * 1024 ** 3 + 1)
    with pytest.raises(xrun.DiskPause):
        x_report._write_files(token, {"d.md": b"dd", "e.md": b"ee"})
    assert not (top / "d.md").exists() and not (top / "e.md").exists()


# ------------------------------------------------------------------ seal-results


def reported(w):
    """The records and files of results and figures by hand, a PDF among them, so seal-results has what it needs."""
    for kind, names in (("results_report", ("phase2_results.json", "phase2_results.md")),
                        ("results_figures", ("fig1.json", "fig1.pdf", "fig2_left.json", "fig2_left.pdf"))):
        files = {}
        for name in names:
            files.update(put_file(w, name, name.encode()))
        put_record(w, kind, files=files)


@pytest.fixture
def ready(world):
    reported(world)
    return world


def folder(w) -> Path:
    return w.path(out(w))


def mode(p) -> str:
    return f"{p.stat().st_mode & 0o7777:04o}"


def test_seal_results_makes_the_named_files_and_the_folder_read_only(ready, capsys):
    """Note 1 section 3.4: every file that a record of the opening names, the void session file and the PDFs included,
    then the folder; .DS_Store keeps its mode; nothing of the label store (its seal is of x_tlabels.py); the T seal and
    the opening hold, and the command runs once."""
    w, gate, top = ready, lt.gate_of(ready), folder(ready)
    (top / ".DS_Store").write_bytes(b"finder")
    files = {p.name: p for p in top.iterdir() if p.name != ".DS_Store"}
    files["e1.json"].chmod(0o444)
    others, bytes_before = ps.tree(w.path("cache"), w.root), {n: p.read_bytes() for n, p in files.items()}
    capsys.readouterr()
    assert run(w, "seal-results") == 0, w.phase2()["events"][-1]
    said = capsys.readouterr().out
    rec = w.phase2()["results_read_only"][gate]
    assert len(files) == 34 and {VOID_NAME, "fig1.pdf", "phase2_results.md"} < set(files)
    assert rec["files"] == {f"{out(w)}/{n}": {
        "sha256": xrun.sha256_bytes(bytes_before[n]), "mode_before": "0444" if n == "e1.json" else "0644",
        "mode_after": "0444"} for n in files}
    assert rec["folders"] == {out(w): {"mode_before": "0755", "mode_after": "0555"}}
    assert rec["tolerated"] == [{"name": f"{out(w)}/.DS_Store", "mode": "0644"}]
    assert (rec["n_files"], rec["already_read_only"], rec["gate_report_sha256"]) == (34, 1, gate)
    assert "go_ahead_after_kill" not in rec and said.splitlines()[1] == (
        "34 files and 1 folder are read-only (1 were already)")
    assert {n: (p.read_bytes(), mode(p)) for n, p in files.items()} == {n: (b, "0444") for n, b in bytes_before.items()}
    assert mode(top) == "0555" and mode(top / ".DS_Store") == "0644"
    assert ps.tree(w.path("cache"), w.root) == others and cs.intact(w) == gate
    closed(w, capsys, "the results_read_only record of this opening stands already", "seal-results")


@pytest.mark.parametrize("kind, command", [
    ("gate_v", "x_calib.py gate-v"), ("timing_verify", "x_timing.py verify"),
    ("secondary_frontier", "x_secondary.py frontier"), ("results_report", "x_report.py results"),
    ("results_figures", "x_report.py figures")])
def test_seal_results_needs_every_record_of_the_results_and_of_the_report(ready, capsys, kind, command):
    ready.edit("public", lambda data: data["phase2"].pop(kind))
    closed(ready, capsys, f"run {command} first", "seal-results")


@pytest.mark.parametrize("plant, names", [
    (lambda top, t: (top / "notes.txt").write_text("x"), ["notes.txt"]),
    (lambda top, t: (top / ".hidden").write_text("x"), [".hidden"]),
    (lambda top, t: (top / ".e1.json.123.abcd.partial").write_text("x"), [".e1.json.123.abcd.partial"]),
    (lambda top, t: (top / "old").mkdir(), ["old"]),
    (lambda top, t: (top / "old").mkdir() or (top / "old" / "e1.json").write_text("x"), ["old"]),
    (lambda top, t: (top / ".DS_Store").mkdir(), [".DS_Store"]),
    (lambda top, t: (top / "a.txt").write_text("x") and (top / f"{t}.png").write_text("x"),
     ["a name holding a T scene ID", "a.txt"])])
def test_a_name_that_no_record_names_refuses_the_seal(ready, capsys, plant, names):
    """DEC35 item 12 (note 3 SR07): the names, counted once each, beside a tolerated .DS_Store; nothing is sealed."""
    top = folder(ready)
    if names != [".DS_Store"]:
        (top / ".DS_Store").write_bytes(b"finder")
    plant(top, ready.t[0])
    said = closed(ready, capsys, f"{len(names)} name(s) in the results folder of this opening that no record names "
                                 f"({'; '.join(names)}): nothing is sealed", "seal-results")
    assert not [s for s in ready.t if s in said]


@pytest.mark.parametrize("name, fault", [("e1.json", "changed"), ("fig1.pdf", "missing"), (VOID_NAME, "changed"),
                                         ("phase2_results.md", "changed")])
def test_a_changed_or_missing_result_file_is_a_stop_and_nothing_is_sealed(ready, name, fault):
    """DEC29 item 4, and the way back: the file from the copy, the release with the entry, the same command."""
    w, p = ready, folder(ready) / name
    good = p.read_bytes()
    p.write_bytes(good + b"\n") if fault == "changed" else p.unlink()
    event = ended(w, 4, "stop", "seal-results")
    assert event["reason"] == "result_file_changed" and "of this opening" in event["message"]
    (bad,) = event["files"]
    assert bad["name"] == f"{out(w)}/{name}" and bad["expected"] == xrun.sha256_bytes(good)
    assert run(w, "seal-results") == 2  # the stop is a hold
    p.write_bytes(good)
    ps.release_last(w)
    assert run(w, "seal-results") == 0


def test_a_mode_that_cannot_be_changed_is_a_stop_and_the_command_goes_on(ready, monkeypatch):
    w, real, seen = ready, xrun.make_read_only, []

    def broken(path, **k):
        seen.append(path.name)
        if len(seen) == 3:
            raise PermissionError(1, "not permitted")
        return real(path, **k)
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "make_read_only", broken)
        assert run(w, "seal-results") == 4
    event = w.phase2()["events"][-1]
    assert (event["kind"], event["reason"], event["n_done"], event["n_left"]) == ("stop", "read_only_failed", 2, 33)
    assert event["name"] == f"{out(w)}/{seen[2]}" and "PermissionError" in event["message"]
    assert seen == sorted(seen) and "results_read_only" not in w.phase2()
    assert [mode(folder(w) / n) for n in seen] == ["0444", "0444", "0644"]
    ps.release_last(w)
    assert run(w, "seal-results") == 0
    assert w.phase2()["results_read_only"][lt.gate_of(w)]["already_read_only"] == 2


def test_the_seal_after_a_kill_holds_the_go_ahead(killed, capsys, monkeypatch):
    reported(killed)
    go = ps.at(monkeypatch, 14)
    ps.at(monkeypatch, 15)
    assert run(killed, "seal-results", "--go-ahead-after-kill", go) == 0
    assert killed.phase2()["results_read_only"][lt.gate_of(killed)]["go_ahead_after_kill"] == go
    assert f"after the recorded kill, with the author's go-ahead of {go}" in capsys.readouterr().out


def test_after_the_seal_no_command_of_the_opening_writes_into_the_folder(ready, capsys):
    """Critic T3: every command whose record stands refuses before it opens a file."""
    assert run(ready, "seal-results") == 0
    closed(ready, capsys, "stands already", "results")
    closed(ready, capsys, "stands already", "figures")


# ------------------------------------------------------------------ results


READ_BY_RESULTS = ("e1.json", "h1.json", "table1_rows.json", "table1_match.json", "official_f1.json", "family.json",
                   "decisions.json", "timing.json", "e2.json", "gflops.json", "secondary_designs.json",
                   "secondary_ak.json", "secondary_f1.json", "timing_session_20261219T070000Z.jsonl")
FLAGS = ("w1", "w2", "w3", "w4", "w5", "w7", "w8", "w9", "k3_pivot")
TWO = ("phase2_results.json", "phase2_results.md")


def content(w) -> tuple:
    """(the parsed phase2_results.json, the text of phase2_results.md)."""
    return json.loads((folder(w) / TWO[0]).read_bytes()), (folder(w) / TWO[1]).read_text(encoding="ascii")


def names_of(w, data) -> list:
    """The public and validation scene IDs, locations and label positions that ``data`` (text) holds."""
    ids = [*w.log("public")["g0x"]["scenes"], *w.log("validation")["g0x"]["scenes"]]
    return [s for s in ids if s in data]


def lines_of(report) -> list:
    return [x for sec in report["sections"] for block in sec["blocks"] for x in block["lines"]]


def test_results_writes_two_files_and_one_record(world, capsys):
    """SR01, SR12, SR15: the two files and the record of sheet 3.11a, read from the files and the logs of the world;
    nothing else changes but the logs; no scene ID anywhere; the command runs once."""
    w, gate, top = world, lt.gate_of(world), folder(world)
    others, n_events = ps.tree(w.path("results"), w.path("cache"), w.root), len(w.phase2()["events"])
    capsys.readouterr()
    assert run(w, "results") == 0, w.phase2()["events"][-1]
    said = capsys.readouterr()
    now = ps.tree(w.path("results"), w.path("cache"), w.root)
    assert {k: v for k, v in now.items() if k in others and k != str(top)} == {
        k: v for k, v in others.items() if k != str(top)}
    assert sorted(set(now) - set(others)) == [str(top / n) for n in TWO] and len(w.phase2()["events"]) == n_events
    rec, (data, md), sec = w.phase2()["results_report"][gate], content(w), w.phase2()
    files = {f"{out(w)}/{n}": {"sha256": xrun.sha256_file(top / n), "bytes": (top / n).stat().st_size} for n in TWO}
    deviations = (w.proj / "DEVIATIONS.md").read_bytes()
    started = sec["gate_v"][gate]["started_utc"]
    assert rec["files"] == files and set(rec["inputs"]) == {"token", "phase1_verification_index", "files_read",
                                                            "records_read"}
    assert rec["inputs"]["files_read"] == {f"{out(w)}/{n}": xrun.sha256_file(top / n) for n in READ_BY_RESULTS}
    assert rec["inputs"]["records_read"] == {k: x_cachelist.record_sha256(sec[k][gate]) for k in RESULT_KINDS}
    assert rec["inputs"]["token"] == sec["guard_open"][gate]["token"]
    assert rec["inputs"]["phase1_verification_index"] == 0
    assert rec["n_numbers"] == len(data["numbers"]) > 100 and tuple(sorted(rec["flags"])) == tuple(sorted(FLAGS))
    assert rec["duties"] == list(xp2report.DUTY_NAMES) and rec["flags"] == data["flags"]
    assert (rec["t_size"], rec["cx3"]["D"]) == (3, 2)
    (pre,) = [e for e in sec["events"] if e["kind"] == "p2_preconditions"][-1:]
    assert rec["cx3"]["T"] == len(pre["cx3_scenes"])
    largest = [r["details"]["bands"][b]["max_valid"] for s in w.t
               for r in w.log("public")["g0x"]["scenes"][s]["results"] if r["item"] == 8 for b in ("vv", "vh")]
    top_db = max(x for x in largest if x is not None)
    assert rec["check_60db"] == {"n_t_scenes": 3, "n_above": 0, "max_valid_db": top_db} and top_db <= 60
    assert rec["gate_v_first_start"] == {"utc": started, "opening": gate[:12], "source": "gate_v record"}
    assert rec["deviations_sha256"] == xrun.sha256_bytes(deviations)
    assert rec["deviations_last_entry"] == gb.last_entry(w.proj) and "go_ahead_after_kill" not in rec
    assert rec["qc12"] == {"entry": None, "n_markers": 0, "n_entries": 0, "n_lines": 0, "prefix_found": True,
                           "opening": gate[:12], "later": []}
    assert not names_of(w, json.dumps(rec) + json.dumps(data) + md + said.out + said.err)
    assert max(map(len, md.splitlines())) <= 120 and "QC12: 0 marker lines in 0 entries" in md.replace("\n  ", " ")
    assert said.out.splitlines()[1:-1] == [
        *(f"{n}: {files[f'{out(w)}/{n}']['bytes']} bytes, SHA-256 {files[f'{out(w)}/{n}']['sha256']}" for n in TWO),
        "E1: approximately holds (stays near alpha)", "rejected under Holm: none", "K2: no kill; K3: no pivot",
        "headline: miss control no, coastal part no", "E2: primary",
        f"0 of 3 T scenes have a valid value above 60 dB; the largest valid value of T is {top_db:g} dB",
        "QC12: values not copied: stop and ask the author (README step 26)",
        f"{len(xp2report.DUTY_NAMES)} reporting duties met"]
    closed(w, capsys, "the results_report record of this opening stands already", "results")


@pytest.mark.parametrize("kind", ["e1", "timing_session", "timing_verify", "secondary_far"])
def test_results_needs_every_record_whose_files_the_report_cites(world, capsys, kind):
    """SR02, DEC35 item 14: after a kill too, every held step must have run."""
    world.edit("public", lambda data: data["phase2"].pop(kind))
    closed(world, capsys, f"run {x_outcome.COMMANDS[kind]} first", "results")


@pytest.mark.parametrize("cmd, name", [
    ("results", "table1_rows.json"), ("results", "timing_session_20261219T070000Z.jsonl"),
    ("figures", "secondary_frontier.json"), ("figures", "designs.json")])
def test_a_cited_file_that_changed_is_a_stop_and_nothing_is_written(world, cmd, name):
    """SR03, DEC29 item 4."""
    p = folder(world) / name
    good = p.read_bytes()
    p.write_bytes(good + b" ")
    event = ended(world, 4, "stop", cmd)
    assert event["reason"] == "result_file_changed" and [f["name"] for f in event["files"]] == [f"{out(world)}/{name}"]
    p.write_bytes(good)
    ps.release_last(world)
    assert run(world, cmd) == 0


def test_only_the_cited_files_are_parsed(world):
    """Critic L cut 3: a file that the report does not cite is compared by seal-results and verify-all."""
    good = {p: p.read_bytes() for p in folder(world).iterdir()}
    for cmd, cited in (("results", READ_BY_RESULTS), ("figures", (
            "designs.json", "table1_rows.json", "secondary_locations.json", "secondary_frontier.json"))):
        others = [p for p in good if p.name not in cited]
        assert len(others) == len(good) - len(cited) > 10 and folder(world) / VOID_NAME in others
        for p, raw in good.items():
            p.write_bytes(b"not JSON" if p in others else raw)
        assert run(world, cmd) == 0, cmd


def edit_file(w, kind, name, fn):
    """A result file changed with the SHA-256 in its record."""
    p, gate = folder(w) / name, lt.gate_of(w)
    data = json.loads(p.read_bytes())
    fn(data)
    p.write_bytes(json_bytes(data))
    entry = {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
    w.edit("public", lambda log: log["phase2"][kind][gate]["files"].update({f"{out(w)}/{name}": entry}))


def test_the_numbers_are_read_and_not_computed_again(world):
    """MT4, rail 5: another r* in table1_match.json, its record bound to it, is shown as it stands there."""
    edit_file(world, "table1_match", "table1_match.json", lambda data: data.update(r_star=0.8125))
    assert run(world, "results") == 0
    data, md = content(world)
    (number,) = [x for x in data["numbers"].values() if x.get("file") == "table1_match.json" and x["at"] == "r_star"]
    assert number["value"] == 0.8125 and "0.8125" in md
    assert number["sha256"] == xrun.sha256_file(folder(world) / "table1_match.json")


def test_the_order_of_results(world, monkeypatch):
    """Sheet 5.2: the records, the compared files, the log facts, DEVIATIONS.md once, the report, the rendering and its
    check, the scan for scene IDs on both texts, then one disk check, the two files and the record last."""
    calls, w, real = [], world, Path.read_bytes
    values = {split: r["details"] for split in ("validation", "public")
              for r in w.log(split)["g0x"]["labels"][split]["results"] if r["item"] == 10}
    assert values["validation"] != values["public"]
    spies(monkeypatch, calls, (x_report, "_need", lambda ctx, token, kinds: ("need", tuple(kinds))),
          (x_outcome, "results", lambda ctx, token, wanted: ("read", sorted(n for x in wanted.values() for n in x))),
          (xp2report, "log_facts", lambda section, gate, **k: (
              "facts", k["limit_db"], sorted(k["item8_t"]) == sorted(w.t), k["item10"] == values)),
          (xp2report, "report", lambda *a, **k: ("report", k["go_ahead"])),
          (xp2report, "render", lambda r: "render"),
          (xp2report, "check_rendering", lambda md, *a: "check"),
          (xp2report, "no_t_id", lambda text, ids: ("scan", text[:1], set(w.t) <= set(ids))),
          (xrun, "pre_write_check", lambda path, n, *, step: ("disk", step)),
          (xrun, "atomic_write_bytes", lambda path, raw, **k: ("write", Path(path).name)),
          (x_report.x_calib, "_record", lambda ctx, token, kind, **k: ("record", kind)))
    monkeypatch.setattr(Path, "read_bytes", lambda p: (p.name == "DEVIATIONS.md" and calls.append("DEVIATIONS.md"))
                        or real(p))
    assert run(w, "results") == 0
    first = calls.index(("need", RESULT_KINDS))
    got = [c for c in calls[first:] if c not in (("disk", "log"),) and c[:1] != "x"]
    last = got.index(("record", "results_report"))
    assert [c for c in got[:last + 1] if c[0] != "write" or c[1] in TWO] == [
        ("need", RESULT_KINDS), ("read", sorted(READ_BY_RESULTS)), ("facts", 60.0, True, True), "DEVIATIONS.md",
        ("report", None), "render", "check", ("scan", "#", True), ("scan", "{", True), ("disk", "result files"),
        ("write", TWO[0]), ("write", TWO[1]), ("record", "results_report")]


def broken_at_write(w, text, *argv):
    """The command ends as an internal error whose text holds ``text``: exit 3, one event, nothing written."""
    event = ended(w, 3, "internal_error", *argv)
    assert text in event["error_type"] + event["message"] and not names_of(w, json.dumps(event)), event
    return event


def test_a_rendering_that_lost_a_title_is_an_internal_error(world, monkeypatch):
    """Sheet 3.8: the md is compared with a fresh rendering of the titles, the QC12 lines and the GFLOPs convention
    before any file is written."""
    real = xp2report.render
    for old in ("A fix of the label tool", "Convention [DEC31 6]"):
        def lost(report):
            md = real(report)
            assert old in md
            return md.replace(old, old[:-1])
        monkeypatch.setattr(xp2report, "render", lost)
        broken_at_write(world, "ValueError", "results")


def test_a_scene_id_in_a_result_text_is_an_internal_error(world, monkeypatch):
    """SR12: in the md, then in the JSON text alone; the error names no scene."""
    real, report = xp2report.render, xp2report.report
    other = next(s for s in world.log("public")["g0x"]["scenes"] if s not in world.t)
    for sid in (world.t[0], other):
        with monkeypatch.context() as mp:
            mp.setattr(xp2report, "render", lambda r: real(r) + f"{sid}\n")
            mp.setattr(xp2report, "check_rendering", lambda *a: None)
            broken_at_write(world, "ValueError", "results")
        with monkeypatch.context() as mp:
            mp.setattr(xp2report, "report", lambda *a, **k: {**report(*a, **k), "more": sid})
            broken_at_write(world, "ValueError", "results")


def test_a_t_size_that_is_not_the_number_of_t_scenes_is_an_internal_error(world, monkeypatch):
    real = xp2report.log_facts
    monkeypatch.setattr(xp2report, "log_facts", lambda *a, **k: {**real(*a, **k), "t_size": 4})
    broken_at_write(world, "T_size", "results")


def test_an_equal_file_of_an_interrupted_run_is_taken_and_another_one_is_refused(world, capsys, monkeypatch):
    """A run that ended between the files and the record is repeated; a leftover with other bytes is a refusal that
    names the file (README step 26)."""
    def interrupt(*a, **k):
        raise KeyboardInterrupt
    for cmd, name in (("results", TWO[0]), ("figures", "fig1.json")):
        with monkeypatch.context() as mp:
            mp.setattr(x_report.x_calib, "_record", interrupt)
            assert run(world, cmd) == 3
        p = folder(world) / name
        raw = p.read_bytes()
        assert world.phase2()["events"][-1]["kind"] == "interrupted" and RECORD[cmd] not in world.phase2()
        p.write_bytes(b"other")
        assert name in closed(world, capsys, "refused", cmd)
        p.write_bytes(raw)
        assert run(world, cmd) == 0 and p.read_bytes() == raw


@pytest.mark.parametrize("cmd", ["results", "figures"])
def test_the_report_after_a_kill_holds_the_go_ahead(killed, capsys, monkeypatch, cmd):
    """SR11: in the record, in the summary and in the report."""
    go = ps.at(monkeypatch, 14)
    ps.at(monkeypatch, 15)
    capsys.readouterr()
    assert run(killed, cmd, "--go-ahead-after-kill", go) == 0, killed.phase2()["events"][-1]
    assert killed.phase2()[RECORD[cmd]][lt.gate_of(killed)]["go_ahead_after_kill"] == go
    assert f"after the recorded kill, with the author's go-ahead of {go}" in capsys.readouterr().out
    if cmd == "results":
        data, md = content(killed)
        killed_at = killed.phase2()["timing_decisions"][lt.gate_of(killed)]["utc"]
        assert data["go_ahead_after_kill"] == go != killed_at and go in md and killed_at in md
        assert "Stop the letter; internal report" in " ".join(md.split())


# ------------------------------------------------------------------ QC12 in the report


def entry(n, title="An entry", body="") -> str:
    return f"\n**{n}. {title}**\n\n{body}"


def qc12(w, opened_with, added="", *, sha=None, earlier=None):
    """DEVIATIONS.md = its text in the world + ``opened_with`` at the first opening + ``added`` later; ``earlier`` =
    the text of an opening before that of the world, under a key that sorts after it. Runs ``results``; returns the
    record field, the report and the md."""
    p, gate = w.proj / "DEVIATIONS.md", lt.gate_of(w)
    base = p.read_bytes()
    first, second = (x.encode("utf-8") if isinstance(x, str) else x for x in (opened_with, added))
    p.write_bytes(base + first + second)

    def edit(data):
        rec = data["phase2"]["guard_open"][gate]
        rec["deviations"]["sha256"] = sha or xrun.sha256_bytes(base + first)
        if earlier is not None:
            older = json.loads(json.dumps(rec))
            older["utc"] = "2026-12-01T00:00:00Z"
            older["deviations"]["sha256"] = xrun.sha256_bytes(base + earlier.encode("utf-8"))
            data["phase2"]["guard_open"]["f" * 64] = older
    w.edit("public", edit)
    assert run(w, "results") == 0, w.phase2()["events"][-1]
    data, md = content(w)
    field = w.phase2()["results_report"][gate]["qc12"]
    assert field == data["qc12"]
    return field, data, md


COPIED = "F1 0.604 (challenge winner)"


@pytest.mark.parametrize("n", [36, 37])
def test_the_published_values_of_the_first_opening_are_copied(world, capsys, n):
    """DEC35 item 8 (kc-5, nc-2, qa-4): the pair in the guard entry, or in another entry written before the opening."""
    field, data, md = qc12(world, entry(36, body=PAIR if n == 36 else "") + entry(37, body=PAIR if n == 37 else ""),
                           entry(38, body=f"The pair `{BEGIN}` stands above.\n"))
    assert field == {"entry": n, "n_markers": 2, "n_entries": 1, "n_lines": 1, "prefix_found": True,
                     "opening": lt.gate_of(world)[:12], "later": []}
    assert COPIED in md and f"entry {n}" in md and "values not copied" not in md
    said = capsys.readouterr().out.splitlines()
    assert [x for x in said if "QC12" in x] == [f"QC12: 1 line(s) copied from entry {n}"]
    assert COPIED in [q for x in lines_of(data) for q in x["quoted"]]


@pytest.mark.parametrize("first, n_markers, n_entries", [
    (entry(36, body=PAIR) + entry(37, body=PAIR), 4, 2), (entry(37, body=PAIR + PAIR), 4, 1),
    (entry(37, body=f"{END}\n{COPIED}\n{BEGIN}\n"), 2, 1), (entry(37, body=f"{BEGIN}\n{COPIED}\n"), 1, 1),
    (entry(37, body=f"{BEGIN}\n{END}\n"), 2, 1), (entry(37, body=f"{BEGIN}\n\n  \n{END}\n"), 2, 1)])
def test_published_values_out_of_form_are_not_copied(world, first, n_markers, n_entries):
    """No refusal: the report is written and says so; exit item 20 is then not met. A pair without a value between its
    markers is out of form."""
    field, _, md = qc12(world, first)
    assert (field["entry"], field["n_markers"], field["n_entries"], field["n_lines"]) == (None, n_markers, n_entries, 0)
    assert COPIED not in md and "values not copied" in " ".join(md.split()) and field["prefix_found"] is True
    assert f"QC12: {n_markers} marker lines in {n_entries} entries of DEVIATIONS.md" in " ".join(md.split())
    assert "published values, quoted" not in " ".join(md.split())


@pytest.mark.parametrize("added, later", [
    (entry(38, body=PAIR), [38]), (PAIR, [37]), (entry(38, body=PAIR) + entry(39, body=f"{END}\n"), [38, 39])])
def test_a_pair_written_after_the_first_opening_is_named_and_not_copied(world, added, later):
    """qa-1, qe-4: with and without an entry line of its own."""
    field, _, md = qc12(world, entry(37), added)
    assert (field["entry"], field["n_markers"], field["later"]) == (None, 0, later)
    assert COPIED not in md and f"entry {later[0]}, text after the first opening: not copied" in " ".join(md.split())


def test_the_earliest_opening_fixes_the_text_of_the_published_values(world):
    """lb-1, nc-10: the opening with the earliest time, not the first key; a pair that only the guard entry of the
    second opening holds is not copied."""
    field, _, md = qc12(world, entry(37) + entry(40, body=PAIR), earlier=entry(37))
    assert (field["entry"], field["opening"], field["later"]) == (None, "f" * 12, [40]) and COPIED not in md


def test_a_deviations_file_changed_in_place_gives_no_published_values(world):
    """qa-5, qc-5: no prefix has the SHA-256 of the opening."""
    field, _, md = qc12(world, entry(37, body=PAIR), sha="0" * 64)
    assert field == {"entry": None, "n_markers": None, "n_entries": None, "n_lines": 0, "prefix_found": False,
                     "opening": lt.gate_of(world)[:12], "later": field["later"]}
    assert COPIED not in md and ("DEVIATIONS.md changed other than by appending since the first opening; values not "
                                 "copied") in " ".join(md.split())


@pytest.mark.parametrize("text", [entry(37, body=PAIR).replace("\n", "\r\n"), entry(37, body=PAIR).rstrip("\n")])
def test_the_prefix_is_found_on_the_raw_bytes(world, text):
    """qa-6: CRLF line ends; a file without a final newline at the opening."""
    field, _, md = qc12(world, text, "\n" + entry(38))
    assert (field["entry"], field["prefix_found"], field["n_lines"]) == (37, True, 1) and COPIED in md


def test_scene_ids_in_a_title_and_in_a_published_line_become_places(world):
    """kr-21, nc-8, qb-4: the four orders; nothing but the text of the operator held them."""
    w, log = world, world.log("public")["g0x"]["scenes"]
    other = next(s for s in log if s not in w.t)
    pair = f"{BEGIN}\nF1 0.5 on {w.t[2]} and {other} and {w.d[0]}\n{END}\n"
    field, data, md = qc12(world, entry(40, f"A fix for {w.t[1]}", pair))
    assert field["entry"] == 40 and not names_of(w, md + json.dumps(data))
    assert re.search(r"F1 0\.5 on T place 3 and public place \d+ and D place 1\n", md)
    assert "number 40: A fix for T place 2\n" in md


# ------------------------------------------------------------------ figures


FOUR = ("fig1.json", "fig1.pdf", "fig2_left.json", "fig2_left.pdf")
LAYOUTS = {"fig1": "A: strip plot by run (DEC35 item 1)",
           "fig2_left": "A: one row, two group panels (DEC35 item 2; row 8 grey, the screens by the names of the rule: "
                        "author, 19 Dec 2026)"}


def test_figures_without_a_plotter_writes_the_data_files(world, capsys):
    """SR04, QE2 (b): the two data files, the C8 check, a record that says that nothing was plotted."""
    w, gate, top, sec = world, lt.gate_of(world), folder(world), world.phase2()
    others = ps.tree(w.path("results"), w.path("cache"), w.root)
    capsys.readouterr()
    assert run(w, "figures") == 0, w.phase2()["events"][-1]
    said = capsys.readouterr().out
    now, rec = ps.tree(w.path("results"), w.path("cache"), w.root), w.phase2()["results_figures"][gate]
    names = ("fig1.json", "fig2_left.json")
    assert sorted(set(now) - set(others)) == [str(top / n) for n in names]
    files = {f"{out(w)}/{n}": {"sha256": xrun.sha256_file(top / n), "bytes": (top / n).stat().st_size} for n in names}
    read = {"designs": "designs.json", "table1_rows": "table1_rows.json",
            "secondary_locations": "secondary_locations.json", "secondary_frontier": "secondary_frontier.json"}
    assert {k: rec[k] for k in ("files", "c8", "layouts", "plotter")} == {
        "files": files, "c8": ["fig1", "fig2_left"], "layouts": LAYOUTS, "plotter": None}
    assert rec["inputs"]["files_read"] == {f"{out(w)}/{n}": xrun.sha256_file(top / n) for n in read.values()}
    assert rec["inputs"]["records_read"] == {k: x_cachelist.record_sha256(sec[k][gate]) for k in read}
    assert said.splitlines()[1:-1] == [
        *(f"{n}: {files[f'{out(w)}/{n}']['bytes']} bytes, SHA-256 {files[f'{out(w)}/{n}']['sha256']}" for n in names),
        "C8 check passed for fig1, fig2_left; matplotlib is not installed: the data files only (QE2 (b))"]
    texts = "".join((top / n).read_text(encoding="ascii") for n in names)
    assert not names_of(w, texts + json.dumps(rec) + said) and "go_ahead_after_kill" not in rec
    (rows,) = [r["per_location"] for r in json.loads((top / "secondary_locations.json").read_bytes())["runs"]
               if [r[k] for k in ("design", "screen", "form", "alpha", "method")] == [
                   "b", "CFAR", "groupwise", 0.05, "crc"]]
    (drawn_run,) = [s for s in json.loads((top / names[0]).read_bytes())["series"]
                    if (s["panel"], s["series"]) == ("coastal", "row 9, alpha 0.05")]
    assert drawn_run["x"] == list(range(1, len(rows) + 1)) and drawn_run["y"] == [
        x["smr_coastal"] for x in sorted(rows, key=lambda x: x["location"])]
    closed(w, capsys, "the results_figures record of this opening stands already", "figures")


@pytest.mark.parametrize("kind", ["designs", "table1_rows", "secondary_locations", "secondary_frontier"])
def test_figures_needs_the_records_of_its_files(world, capsys, kind):
    world.edit("public", lambda data: data["phase2"].pop(kind))
    closed(world, capsys, f"run {x_outcome.COMMANDS[kind]} first", "figures")


def test_figures_plots_the_checked_documents(world, capsys, monkeypatch):
    """QE2 (a): the plotter gets what the data files hold, after both checks; its bytes are the PDFs."""
    calls, real = [], x_report.importlib.metadata.version
    spies(monkeypatch, calls, (xp2report, "c8_check", lambda doc, figure: ("C8", figure)))
    monkeypatch.setattr(x_report, "PLOTTER",
                        lambda doc, figure: calls.append((figure, doc)) or f"%PDF of {figure}".encode())
    monkeypatch.setattr(x_report.importlib.metadata, "version", lambda n: "9.9" if n == "matplotlib" else real(n))
    assert run(world, "figures") == 0, world.phase2()["events"][-1]
    top, rec = folder(world), world.phase2()["results_figures"][lt.gate_of(world)]
    assert calls[:2] == [("C8", "fig1"), ("C8", "fig2_left")]
    assert calls[2:] == [(n, json.loads((top / f"{n}.json").read_bytes())) for n in ("fig1", "fig2_left")]
    assert [(top / f"{n}.pdf").read_bytes() for n in ("fig1", "fig2_left")] == [b"%PDF of fig1", b"%PDF of fig2_left"]
    assert rec["plotter"] == {"library": "matplotlib", "version": "9.9", "backend": "pdf"}
    assert sorted(rec["files"]) == [f"{out(world)}/{n}" for n in FOUR]
    assert "C8 check passed for fig1, fig2_left; plotted with matplotlib 9.9" in capsys.readouterr().out


def test_a_figure_that_fails_the_c8_check_or_the_plotter_writes_nothing(world, monkeypatch):
    monkeypatch.setattr(x_report, "PLOTTER", lambda doc, figure: pytest.fail("a figure was plotted"))
    real = xp2report.fig2
    with monkeypatch.context() as mp:
        mp.setattr(xp2report, "fig2", lambda *a: {**real(*a), "pixels": [[0.5]]})
        broken_at_write(world, "ValueError", "figures")

    def broken(doc, figure):
        if figure == "fig2_left":
            raise RuntimeError("no font")
        return b"%PDF"
    monkeypatch.setattr(x_report, "PLOTTER", broken)
    broken_at_write(world, "no font", "figures")


def test_the_plotter_is_matplotlib_where_it_is_installed(monkeypatch):
    """kc-18: by a fresh import under another name; nothing of matplotlib is imported by it."""
    def fresh():
        spec = importlib.util.spec_from_file_location("x_report_fresh", PROJECT / "scripts/x_report.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    real = importlib.util.find_spec
    for found in (object(), None):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: found if name == "matplotlib" else real(
            name, *a))
        mod = fresh()
        assert mod.PLOTTER is (mod._matplotlib_pdf if found else None)
    assert x_report.PLOTTER is None and "matplotlib" not in x_report.sys.modules


class Drawn:
    """A stand-in for every matplotlib object: each call is kept as (method, arguments, keywords)."""

    def __init__(self, *args, **kw):
        self.made, self.calls = (args, kw), []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, a, k)) or Drawn()

    def subplots(self, *a, **k):
        self.calls.append(("subplots", a, k))
        self.axes = [Drawn() for _ in range(a[0] * a[1])]
        return self.axes

    def savefig(self, out, **k):
        self.calls.append(("savefig", (), k))
        out.write(b"%PDF made")

    def of(self, name) -> list:
        return [(a, k) for n, a, k in self.calls if n == name]


PLOT_CHILD = """import hashlib, json, os, sys
from pathlib import Path
base = Path(sys.argv[1])
sys.path[:0] = sys.argv[2:4]
from sarscreen import xrun
for attr, rel in xrun.DEFAULT_ROOTS.items():
    setattr(xrun, attr, base / rel)
import x_report
plot = x_report.PLOTTER
assert plot is x_report._matplotlib_pdf and "matplotlib" not in sys.modules
out = {}
for figure in ("fig1", "fig2_left"):
    doc = json.loads((base / f"{figure}.json").read_bytes())
    made = [plot(doc, figure) for _ in range(2)]
    assert made[0] == made[1]
    (base / f"{figure}_{sys.argv[4]}.pdf").write_bytes(made[0])
    out[figure] = hashlib.sha256(made[0]).hexdigest()
import matplotlib
out["folders"] = [matplotlib.get_configdir(), matplotlib.get_cachedir()]
print("PLOT_CHILD " + json.dumps(out))
"""


def test_the_real_plotter_in_a_child_gives_equal_pdfs_with_truetype_fonts(world, tmp_path):
    """SR16 (DEC35 item 16): the real matplotlib on the two checked documents of the route world, twice in each of two
    children. The bytes are equal, with a font cache that the first child builds (system_profiler and fc-list are
    refused and listed there) and one that the second finds; every font is embedded as TrueType, no PDF holds a date,
    and the settings and cache folder of matplotlib lies under the base folder of the children."""
    assert run(world, "figures") == 0
    base = tmp_path / "plots"
    (base / "tmp").mkdir(parents=True)
    for name in (xp2report.FIG1, xp2report.FIG2):
        shutil.copyfile(folder(world) / name, base / name)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MPLCONFIGDIR", "MPLBACKEND")}
    env["TMPDIR"] = str(base / "tmp")
    said = []
    for turn in ("1", "2"):
        r = run_child(["-c", PLOT_CHILD, str(base), str(PROJECT / "src"), str(PROJECT / "scripts"), turn],
                      library_helpers_ok=True, cwd=str(base), env=env, capture_output=True, text=True, timeout=600)
        lines = [x for x in r.stdout.splitlines() if x.startswith("PLOT_CHILD ")]
        assert r.returncode == 0 and len(lines) == 1, (r.returncode, r.stdout[-2000:], r.stderr[-4000:])
        said.append((json.loads(lines[0][len("PLOT_CHILD "):]), r.standin_listed))
    (one, _), (two, listed) = said
    assert one == two and listed == ()  # the second child finds the font cache and starts nothing
    config = (base / xrun.DEFAULT_ROOTS["DEFAULT_ULTRALYTICS_CONFIG"] / xnet.MPL_SUBDIR).resolve()
    assert [Path(x).resolve() for x in one["folders"]] == [config, config] and list(config.glob("fontlist-*.json"))
    for figure in ("fig1", "fig2_left"):
        raw = (base / f"{figure}_1.pdf").read_bytes()
        assert raw == (base / f"{figure}_2.pdf").read_bytes() and raw.startswith(b"%PDF-")
        assert b"/Type3" not in raw and b"/CIDFontType2" in raw and b"/FontFile2" in raw
        assert b"CreationDate" not in raw and b"/Producer" not in raw and b"/Creator" not in raw


@pytest.fixture
def drawn(monkeypatch):
    """draw(doc, figure) -> (the figure, its two axes, the settings, the steps of the first import): _matplotlib_pdf
    on a stand-in of matplotlib; the real one is never imported here (SR16 does it in a child)."""
    seen, figures = [], []
    mpl = types.ModuleType("matplotlib")
    mpl.rcParams = {"left": "alone"}
    mpl.rcdefaults = lambda: seen.append("defaults")
    mpl.use = lambda backend: seen.append((backend, x_report.os.environ.get("MPLCONFIGDIR")))
    figure, lines = types.ModuleType("matplotlib.figure"), types.ModuleType("matplotlib.lines")
    figure.Figure = lambda *a, **k: figures.append(Drawn(*a, **k)) or figures[-1]
    lines.Line2D = Drawn
    mpl.figure, mpl.lines = figure, lines
    for mod in (mpl, figure, lines):
        monkeypatch.setitem(x_report.sys.modules, mod.__name__, mod)
    monkeypatch.setenv("MPLCONFIGDIR", "elsewhere")

    def draw(doc, name):
        assert x_report._matplotlib_pdf(doc, name) == b"%PDF made"
        return figures[-1], figures[-1].axes, mpl.rcParams, seen
    return draw


TICKS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]


def shared_settings(fig, rc, seen, size):
    """What both figures share: the project's config folder before the first use, TrueType fonts, no date in the PDF."""
    config = xnet.config_root() / "matplotlib"
    assert 0 < SOURCE.index('os.environ["MPLCONFIGDIR"] = ') < SOURCE.index("    import matplotlib\n")
    assert seen[-2:] == [("Agg", str(config)), "defaults"] and "elsewhere" not in str(config)
    assert (rc["font.family"], rc["font.size"], rc["pdf.fonttype"]) == ("DejaVu Sans", 8, 42)
    assert fig.made[1]["figsize"] == size
    assert fig.of("savefig") == [((), {"format": "pdf", "metadata": {"CreationDate": None, "Creator": None,
                                                                     "Producer": None}})]


def test_the_layout_of_figure_1(drawn):
    """DEC35 item 1 on a document by hand: 5 locations, so the dots of a column stand at -0.3, -0.15, 0, 0.15, 0.3 of
    it; None is not drawn; a short line at alpha over each CRC column only; 0 and 1 lie inside the axis."""
    series = [{"panel": p, "series": str(i), "x": [1, 2, 3, 4, 5], "y": [0.0, None, 0.1 * (i % 3), 1.0, 0.5]}
              for p in ("open_sea", "coastal") for i in range(9)]
    fig, axes, rc, seen = drawn({"figure": "fig1", "meta": {}, "series": series}, "fig1")
    shared_settings(fig, rc, seen, (7.16, 2.6))
    assert len(axes) == 2 and [ax.of("set_title")[0][0] for ax in axes] == [("open sea",), ("coastal",)]
    for ax in axes:
        dots = ax.of("plot")
        assert len(dots) == 9
        for i, ((x, y, *_), k) in enumerate(dots):
            assert x == pytest.approx([i - 0.3, i, i + 0.15, i + 0.3]) and y == [0.0, 0.1 * (i % 3), 1.0, 0.5]
            assert k["clip_on"] is False and k["linestyle"] == "none"
        assert [(a[0], a[1:3]) for a, _ in ax.of("hlines")] == [
            (alpha, (pytest.approx(3 + i - 0.4), pytest.approx(3 + i + 0.4)))
            for i, alpha in enumerate((0.02, 0.05, 0.10, 0.02, 0.05, 0.10))]
        assert ax.of("set_yscale") == [(("symlog",), {"linthresh": 0.01})]
        (((low, high),), _), = ax.of("set_ylim")
        (((left, right),), _), = ax.of("set_xlim")
        assert low < 0 and high > 1 and (left, right) == (-0.5, 8.5)
        assert ax.of("set_yticks")[0][0][0] == TICKS and ax.of("set_xticks")[0][0][0] == list(range(9))
        assert ax.of("set_xticks")[0][0][1] == ["1e-4", "1e-6\nnominal Pfa", "1e-8", "0.02", "0.05\nmarginal, alpha",
                                               "0.10", "0.02", "0.05\ngroup-wise, alpha", "0.10"]
        assert [a[0] for a, _ in ax.of("axvline")] == [2.5, 5.5]


def test_the_layout_of_figure_2_left(drawn):
    """DEC35 item 2 on a document by hand: every screen in each panel, S-CFAR solid black, the oracle dotted, the other
    six grey with different dashes; marker by alpha, filled for (b'), open for (a), light grey for row 8 (the author, 19
    Dec 2026); row 7 as crosses; the screens by the names of the rule."""
    def point(panel, design, screen, y, row="9"):
        return {"panel": panel, "kind": "points", "series": "p", "screen": screen, "design": design, "row": row,
                "at": [0.02, 0.05, 0.1], "x": [0.0, None, 0.3], "y": [y, 0.5, 0.2], "n_eval_scenes": 3}
    screens = ("SEA", "SEA_O", "CLS800", "CLS400", "DET2", "DET4", "CFAR", "ORACLE")
    assert tuple(xp2report.FRONTIER_SCREENS) == screens
    curve = {"kind": "curve", "design": None, "row": None, "at": None, "n_eval_scenes": 3}
    series = [s for p in ("open_sea", "coastal") for s in (
        *({**curve, "panel": p, "series": n, "screen": n, "x": [1.0, None, 0.0], "y": [0.0, 0.5, 1.0]}
          for n in screens),
        point(p, "b_prime", "CLS800", 0.9), point(p, "a", "CFAR", 0.8), point(p, "b_prime", "CFAR", 0.7, "8"),
        point(p, "b_prime", "CFAR", 0.6),
        {"panel": p, "kind": "nominal", "series": "row 7 (CFAR, nominal)", "screen": "CFAR", "design": None, "row": "7",
         "at": [1e-4, 1e-6, 1e-8], "x": [0.1, 0.2, 0.4], "y": [0.9, 0.6, 0.1], "n_eval_scenes": 3})]
    fig, axes, rc, seen = drawn({"figure": "fig2_left", "meta": {}, "series": series}, "fig2_left")
    shared_settings(fig, rc, seen, (7.16, 2.8))
    assert len(axes) == 2 and [ax.of("set_title")[0][0] for ax in axes] == [("open sea",), ("coastal",)]
    for ax in axes:
        plots = ax.of("plot")
        curves, points = [p for p in plots if p[1].get("marker") is None], [p for p in plots if p[1].get("marker")]
        assert [(list(a[0]), list(a[1])) for a, _ in curves] == [([1.0, 0.0], [0.0, 1.0])] * 8
        styles = [(k["color"], k["linestyle"]) for _, k in curves]
        assert styles[6] == ("black", "-") and styles[7][1] == ":" and len(set(styles)) == 8
        assert len({c for c, _ in styles[:6]}) == 1 and styles[0][0] not in ("black", "white")
        got = [(list(a[0]), list(a[1]), k["marker"], k["markerfacecolor"]) for a, k in points]
        grey = styles[2][0]
        assert got == [([0.0], [0.9], "^", grey), ([0.3], [0.2], "s", grey), ([0.0], [0.8], "^", "white"),
                       ([0.3], [0.2], "s", "white"), ([0.0], [0.7], "^", "0.7"), ([0.3], [0.2], "s", "0.7"),
                       ([0.0], [0.6], "^", "black"), ([0.3], [0.2], "s", "black"),
                       ([0.1, 0.2, 0.4], [0.9, 0.6, 0.1], "x", "black")]
        assert [k["markeredgecolor"] for _, k in points[:8]] == [grey] * 2 + ["black"] * 6
        assert all(k["clip_on"] is False for _, k in plots)
        assert [(a[0], k["linestyle"]) for a, k in ax.of("axvline")] == [(0.02, "--"), (0.05, "--"), (0.10, "--")]
        assert ax.of("set_xscale") == [(("symlog",), {"linthresh": 0.01})] and ax.of("set_xticks")[0][0][0] == TICKS
        for name in ("set_xlim", "set_ylim"):
            (((low, high),), _), = ax.of(name)
            assert low < 0 and high > 1
    ((handles, labels), k), = fig.of("legend")
    assert labels == ["S-SEA", "S-SEA-O", "S-CLS 800 px", "S-CLS 400 px", "S-DET at 1/2", "S-DET at 1/4", "S-CFAR",
                      "S-ORACLE", "alpha 0.02", "alpha 0.05", "alpha 0.10", "row 8, marginal CRC", "design (a)",
                      "row 7, nominal Pfa"]
    assert [(h.made[1]["color"], h.made[1]["linestyle"]) for h in handles[:8]] == styles and "lower" in k["loc"]
    assert [(h.made[1]["marker"], h.made[1].get("markerfacecolor")) for h in handles[8:]] == [
        ("^", None), ("o", None), ("s", None), ("o", "0.7"), ("o", "white"), ("x", None)]


# ------------------------------------------------------------------ check-text


@pytest.fixture
def checked(world, tmp_path, monkeypatch, capsys):
    """check(text or None, *options) -> (exit code, output): check-text on a draft outside the project; nothing in the
    world changes, the logs included, whatever the end is (sheet section 7, qc-6)."""
    def check(text, *options, file=None):
        argv = ["check-text", *options]
        if text is not None or file is not None:
            path = Path(file) if file is not None else tmp_path / "draft.md"
            if text is not None:
                path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
            argv += ["--file", path]
        before = ps.tree(world.proj, world.root, tmp_path)
        capsys.readouterr()
        try:
            code = run(world, *argv)
        except KeyboardInterrupt:
            pytest.fail("Ctrl-C went through check-text")
        said = capsys.readouterr()
        assert ps.tree(world.proj, world.root, tmp_path) == before
        check.err = said.err
        return code, said.out
    monkeypatch.setattr(xp2run, "guarded_main", lambda *a, **k: pytest.fail("check-text ran under guarded_main"))
    monkeypatch.setattr(xp2run, "Phase2Log", lambda *a, **k: pytest.fail("check-text opened the phase-2 log"))
    check.w = world
    return check


def test_check_text_lists_lines_by_number_and_key_only(checked):
    """DEC35 item 7: with every flag false each claim sentence and each word of the closed list is listed."""
    text = ("Table S1 gives the kept fractions.\n\nOur screen keeps fewer windows.\nrejected under Holm\n"
            "H2 and H3 are in Table S2.\nRow 9: 2x, not met.\nThe 95% CI of design (c) is 0.1 to 0.2.\n"
            "The confidence interval of Design (C).\nThe 95% CI of design (b) is 0.1 to 0.2.\nguaranteed\n")
    code, said = checked(text)
    lines = said.splitlines()
    assert code == 2 and checked.err == "" and lines[-1] == "7 line(s) to judge by hand"
    assert [int(re.match(r"line (\d+): \S", x).group(1)) for x in lines[:-1]] == [3, 4, 5, 6, 7, 8, 10]
    by_line = dict(x.split(": ", 1) for x in lines[:-1])
    assert "fewer" in by_line["line 3"] and "two hypotheses" in by_line["line 5"] and "met" in by_line["line 6"]
    assert by_line["line 7"] == by_line["line 8"] == "interval of design (c)"
    assert not [w for w in ("windows", "Table", "0.1", "Row") if w in said]
    assert checked("Table S1 gives the kept fractions.\n\nRow 9 keeps 0.31 of the windows.\n") == (
        0, "no line is listed\n")


def test_the_titles_of_the_deviations_list_are_taken_out_of_a_line(checked):
    """A title may hold any word; only the title itself is taken out, the longer one first."""
    gb.add_entry(checked.w.proj, 38, "Row 5 keeps fewer windows")
    gb.add_entry(checked.w.proj, 39, "Row 5 keeps fewer windows, not faster ones")
    good = "Entry 38: Row 5 keeps fewer windows.\nEntry 39: Row 5 keeps fewer windows, not faster ones.\n"
    assert checked(good) == (0, "no line is listed\n")
    code, said = checked(good + "Entry 38: Row 5 keeps fewer windows; fewer still.\n")
    assert code == 2 and said.startswith("line 3: ") and len(said.splitlines()) == 2


def test_check_text_reads_no_file_inside_the_project(checked, tmp_path):
    """By its real path: directly, through a link, in another letter case (the disk ignores it)."""
    proj = checked.w.proj
    (proj / "notes.md").write_text("fewer\n")
    link = tmp_path / "link.md"
    link.symlink_to(proj / "notes.md")
    for options in ((), ("--qc12",)):
        for file in (proj / "notes.md", link, proj / "missing.md", proj / ".." / proj.name / "notes.md"):
            code, said = checked(None, *options, file=file)
            assert (code, said) == (2, "") and "x_report: refused: " in checked.err
            assert "lies in the project folder" in checked.err, file


def test_an_error_of_check_text_prints_its_class_and_place_only(checked, monkeypatch, tmp_path):
    code, said = checked(b"fewer \xff\n")
    assert (code, said) == (3, "") and re.match(r"x_report: UnicodeDecodeError at .*x_report\.py:\d+:", checked.err)
    assert checked(None, file=tmp_path / "missing.md") == (3, "") and "missing.md" not in checked.err

    def interrupt(*a):
        raise KeyboardInterrupt("fewer")
    monkeypatch.setattr(xp2report, "line_faults", interrupt)
    assert checked("fewer\n") == (3, "") and checked.err.startswith("x_report: KeyboardInterrupt at ")
    assert "fewer" not in checked.err
    monkeypatch.setattr(xp2report, "qc12_lines", interrupt)
    assert checked("**40. A**\n", "--qc12")[0] == 3 and checked(None, "--qc12")[0] == 3


JUDGED = "judged on DEVIATIONS.md as it is now"


@pytest.mark.parametrize("draft, n, fault", [
    ("**38. An entry**\n\nIts text names `" + BEGIN + "` inside a sentence.\n", 0, None),
    (f"**38. An entry**\n\n{PAIR}\nThe end.\n", 2, None),
    (f"{TOP}**38. An entry**\n\n{PAIR}", 2, None),
    (f"**38. An entry** \r\n{PAIR}".replace("\n", "\r\n"), 2, None),
    (f"**38. An entry**\n\n{PAIR}{PAIR}", 4, "out of form"),
    (f"**38. An entry**\n{BEGIN}\n{BEGIN}\nx\n{END}\n", 3, "out of form"),
    (f"**38. An entry**\n{END}\nx\n{BEGIN}\n", 2, "out of form"),
    (f"**38. An entry**\n{BEGIN}\nx\n", 1, "out of form"),
    (f"**38. An entry**\n{BEGIN}\n{END}\n", 2,
     "the marker lines are out of form: the first, then the values, then the second, each marker once"),
    (f"**38. An entry**\n{BEGIN}\n\n \t\n{END}\n", 2, "out of form: the first, then the values, then the second"),
    (f"{TOP}{PAIR}**38. An entry**\n", 2, "above the entry line"),
    (f"{TOP}{BEGIN}\n**38. An entry**\n{END}\n", 2, "above the entry line"),
    (f"**38. An entry**\n{BEGIN}\nF1 0.604 \u00b1 0.01\n{END}\n", 2, "a character that is not ASCII"),
    (f"**38. An entry**\n{BEGIN}\nF1 0.604\u2028x\n{END}\n", 2, "a character that is not ASCII"),
    (f"**38. An entry \u00b1**\n\nText \u00b1 \\ here.\n{PAIR}After \u00b1.\n", 2, None),
    (f"**38. An entry**\n{BEGIN}\nF1 0.604 \\\n{END}\n", 2, "a backslash"),
    (f"**38. An entry**\n{BEGIN}\n**0.604** F1\n{END}\n", 2, "2 entry lines"),
    (f"**38. An entry**\n{BEGIN}\n**604. F1**\n{END}\n", 2, "2 entry lines"),
    ("**38. An entry**\n\n**39. Another**\n", 0, "2 entry lines"),
    (PAIR, 2, "0 entry lines"), ("An entry without its line.\n", 0, "0 entry lines"), ("", 0, "0 entry lines")])
def test_the_marker_lines_of_an_entry_draft(checked, draft, n, fault):
    """check-text --file DRAFT --qc12 (sheet 5.1 (d); qa-2, qb-1, qc-2, qd-2): one entry per draft, the pair below its
    first line, in order, ASCII without a backslash; the counts and the fixed line always."""
    code, said = checked(draft, "--qc12")
    lines = said.splitlines()
    assert lines[:2] == [f"marker lines: {n} in the draft, 0 in DEVIATIONS.md", JUDGED]
    assert (code, checked.err) == (0 if fault is None else 2, "")
    assert (fault is None) == (len(lines) == 2) and (fault is None or fault in " ".join(lines[2:]))
    assert "0.604" not in said and "An entry" not in said


def test_a_pair_in_a_draft_while_the_project_holds_a_marker_line(checked):
    gb.add_entry(checked.w.proj, 38, "Values")
    with open(checked.w.proj / "DEVIATIONS.md", "a", encoding="utf-8") as f:
        f.write(f"{BEGIN}\n")
    code, said = checked(f"**39. An entry**\n{PAIR}", "--qc12")
    assert code == 2 and said.startswith("marker lines: 2 in the draft, 1 in DEVIATIONS.md\n")
    assert "already holds" in said
    assert checked("**39. An entry**\n", "--qc12") == (
        0, f"marker lines: 0 in the draft, 1 in DEVIATIONS.md\n{JUDGED}\n")


@pytest.mark.parametrize("added, code, said", [
    ("", 2, "marker lines: 0 in 0 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{PAIR}", 0, "marker lines: 2 in 1 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{PAIR}\n**39. More**\n{PAIR}", 2, "marker lines: 4 in 2 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{PAIR}{PAIR}", 2, "marker lines: 4 in 1 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{PAIR}\n**39. More**\n{END}\n", 2, "marker lines: 3 in 2 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{BEGIN}\n", 2, "marker lines: 1 in 1 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{BEGIN}\n{END}\n", 2, "marker lines: 2 in 1 entries of DEVIATIONS.md"),
    (f"\n**38. Values**\n{BEGIN}\n \n{END}\n", 2, "marker lines: 2 in 1 entries of DEVIATIONS.md")])
def test_the_pair_of_the_project_before_the_first_opening(checked, added, code, said):
    """check-text --qc12 with no file (README step 20; qc-3): exactly one entry with exactly one pair in form."""
    with open(checked.w.proj / "DEVIATIONS.md", "a", encoding="utf-8") as f:
        f.write(added)
    got = checked(None, "--qc12")
    want = [said, JUDGED, *(["the pair stands in entry 38"] if code == 0 else ["not exactly one pair in form"])]
    assert got == (code, "\n".join(want) + "\n") and checked.err == ""


def test_a_pair_before_the_first_entry_is_in_no_entry(checked):
    p = checked.w.proj / "DEVIATIONS.md"
    p.write_text(PAIR + p.read_text(encoding="utf-8"), encoding="utf-8")
    code, said = checked(None, "--qc12")
    assert code == 2 and said.endswith("not exactly one pair in form\n")


# ------------------------------------------------------------------ the documents


def step(n: int) -> str:
    """The text of step ``n`` of the README, up to the next step or the list of the holds."""
    text = (PROJECT / "README.md").read_text(encoding="utf-8")
    return re.split(r"\n\d+\. |\nHolds and ways on:", text.split(f"\n{n}. ", 1)[1], maxsplit=1)[0]


def test_the_marker_lines_stand_in_the_readme_and_in_the_interfaces():
    """Sheet 5.1 (d), 8: both lines once, each alone on its line, in this order; the constants are these two."""
    assert (xp2report.QC12_BEGIN, xp2report.QC12_END) == (BEGIN, END)
    interfaces = (PROJECT / "xview3_dev/INTERFACES.md").read_text(encoding="utf-8")
    for text in (step(19), interfaces.split("\n### 20.34 ", 1)[1].split("\n### ", 1)[0]):
        assert [x.strip() for x in text.splitlines() if "<!-- QC12" in x] == [BEGIN, END]


def test_the_entry_stands_before_the_label_read_and_the_pair_check_before_the_opening():
    """Sheet D1 to D3: step 18 in two blocks with entry 36 between them; step 20; the words that every entry needs."""
    _, first, between, second, _ = step(18).split("```")
    assert "x_tcheck.py summary" in first and "x_g0x.py" not in first and "x_phase2.py" not in first
    assert "stat -x" in first and "stat -x" not in second  # the times before the label read cannot be taken afterwards
    assert "entry 36" in between and "Only then" in between
    assert "x_tcheck.py" not in second and "env --before labels" in second and "x_g0x.py labels" in second
    blocks = step(20).split("```")[1::2]
    assert ["check-text --qc12" in b for b in blocks] == [True, False]
    assert ["open-guard" in b for b in blocks] == [False, True]
    text = (PROJECT / "README.md").read_text(encoding="utf-8")
    assert '"data state"' in text.split("Rails of every step: ", 1)[1].split("\n\n", 1)[0]


def test_every_stop_and_every_command_of_the_three_stands_in_step_26():
    """SR14, DEC28 item 1: a way on for every stop that x_report.py raises itself."""
    reasons = {n.args[1].value for n in ast.walk(ast.parse(SOURCE)) if isinstance(n, ast.Call)
               and getattr(n.func, "attr", "") == "_stop"}
    assert reasons == {"result_file_changed", "read_only_failed"}
    assert all(f"`{reason}`" in step(26) for reason in reasons)
    for cmd in GUARDED:
        assert f'$PY -I scripts/x_report.py {cmd} --root "$DEST"' in step(26)


# ------------------------------------------------------------------ verify-all and exit-report (part V; sheet 5.5, 5.6)

VA_ENTRIES = "".join(f"\n**{n}. 2026-12-{n - 15}, entry {n}**\n\nData state: synthetic.\n" for n in range(30, 39))
VA_REQUIRED = ("t_item15", "gate_v", "e1", "designs", "table1_rows", "table1_match", "table1_f1", "family", "decisions")
VA_HELD = ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops", "timing_verify", "secondary_designs",
           "secondary_locations", "secondary_detection", "secondary_rule_a", "secondary_ak", "secondary_losses",
           "secondary_g1", "secondary_f1", "secondary_regions", "secondary_far", "exploratory_cells",
           "secondary_frontier", "results_report", "results_figures", "results_read_only")


def va_entries(w, text=VA_ENTRIES):
    (w.proj / "DEVIATIONS.md").write_text(text, encoding="utf-8")


def va_finish(w):
    """The records of results, figures and seal-results in the fields of sheet 3.11a, by hand, with their files, then
    the results folder of this opening read-only; DEVIATIONS.md with the entries 30 to 38 (38 after the report)."""
    va_entries(w)
    put_record(w, "results_report", files={**put_file(w, "phase2_results.json", b"{}\n"),
                                           **put_file(w, "phase2_results.md", b"# results\n")},
               n_numbers=7, duties=list(xp2report.DUTY_NAMES), deviations_last_entry=37,
               flags={k: True for k in ("w1", "w2", "w3", "w4", "w5", "w7", "w8", "w9", "k3_pivot")},
               qc12={"entry": 37, "n_markers": 2, "n_entries": 1, "n_lines": 3})
    put_record(w, "results_figures", c8=["fig1", "fig2_left"],
               files={**put_file(w, "fig1.json", b"[1]\n"), **put_file(w, "fig2_left.json", b"2\n"),
                      **put_file(w, "fig1.pdf", b"a stand-in")})  # compared, never parsed
    files = {}
    for p in sorted(w.path(out(w)).iterdir()):
        files[f"{out(w)}/{p.name}"] = {"sha256": xrun.sha256_file(p), "mode_before": "0644", "mode_after": "0444"}
        xrun.make_read_only(p)
    xrun.make_read_only(w.path(out(w)))
    put_record(w, "results_read_only", files=files, folders={out(w): {"mode_before": "0755", "mode_after": "0555"}},
               tolerated=[], already_read_only=0, n_files=len(files))


@pytest.fixture(scope="module")
def finished_world(route_world, tmp_path_factory):
    """The route world after results, figures and seal-results. Never changed: a test takes a copy (``finished``)."""
    w = route_world.copy(tmp_path_factory.mktemp("x_report_finished") / "w")
    with pytest.MonkeyPatch.context() as mp:
        guard(mp, w, 14)
        va_finish(w)
    yield w
    ps.write_bits_back(w.base)


@pytest.fixture
def finished(finished_world, tmp_path, monkeypatch):
    yield taken(finished_world, tmp_path, monkeypatch, 15)
    ps.write_bits_back(tmp_path)


def va_stream_day(w):
    """What the route world lacks of the steps before T, by hand: the p2_env record before the stream, and entry 36 at
    the labels record (after verify-all: the guard holds the SHA-256 of that record)."""
    def change(data):
        data["phase2"]["events"].append(xrun.make_record("p2_env", before="stream"))
        data["g0x"]["labels"]["public"]["deviations_last_entry"] = 36
    w.edit("public", change)


def va_clean(w, *texts):
    """No scene ID of the world, public or validation, in what a command wrote or printed."""
    for text in texts:
        assert not [s for s in (*w.order, *w.d) if s in text]


def va_kill(w, kind, field, gone):
    """A kill in the record ``kind`` of this opening, and without the records ``gone``; returns the time of the kill."""
    gate = lt.gate_of(w)

    def change(data):
        data["phase2"][kind][gate][field] = True
        for k in gone:
            data["phase2"].pop(k, None)
    w.edit("public", change)
    return w.phase2()[kind][gate]["utc"]


def va_reports(w):
    return sorted(p for p in (w.proj / "logs").iterdir() if p.name.startswith("x_phase2_exit_report_"))


def va_utc(w, i):
    return w.phase2()["events"][i]["utc"]


def va_exit(w, *argv):
    """One exit report: exit 0, one event, one new file, nothing else of the results and the caches changed; returns
    ({item: (status, evidence)}, the event, the text of the report)."""
    before, files, n = ps.tree(w.path("results"), w.path("cache"), w.root), va_reports(w), len(w.phase2()["events"])
    sec = {k: v for k, v in w.phase2().items() if k not in ("events", "updated_utc")}
    assert run(w, "exit-report", *argv) == 0
    now = w.phase2()
    (event,) = now["events"][n:]
    assert event["kind"] == "p2_exit_report" and event["gate_report_sha256"] == lt.gate_of(w)
    assert {k: v for k, v in now.items() if k not in ("events", "updated_utc")} == sec
    assert ps.tree(w.path("results"), w.path("cache"), w.root) == before
    (new,) = set(va_reports(w)) - set(files)
    raw = new.read_bytes()
    assert (event["report_file"], event["report_sha256"]) == (new.name, xrun.sha256_bytes(raw))
    text = raw.decode("ascii")
    va_clean(w, text, json.dumps(event))
    assert [x["item"] for x in event["items"]] == list(range(1, 23))
    assert event["counts"] == {s: sum(x["status"] == s for x in event["items"]) for s in xp2report.EXIT_STATUSES}
    assert all(f"| {x['status']} | {x['evidence'].replace('|', '/')} |" in text for x in event["items"])
    return {x["item"]: (x["status"], x["evidence"]) for x in event["items"]}, event, text


# ------------------------------------------------------------------ verify-all


def test_verify_all_on_the_finished_route(finished, capsys):
    """SR08: exit 0 and one event per run; nothing else is written; the seal of the T caches stays as it was (SR09)."""
    w, gate = finished, lt.gate_of(finished)
    before, sec = ps.tree(w.path("results"), w.path("cache")), w.phase2()
    (w.path(out(w))).chmod(0o755)
    (w.path(out(w)) / ".DS_Store").write_bytes(b"x")  # tolerated, with its write bit
    (w.path(out(w))).chmod(0o555)
    capsys.readouterr()
    for n in (1, 2):
        assert run(w, "verify-all") == 0, w.phase2()["events"][-1]
        event = w.events("t_final_verification")[-1]
        assert len(w.events("t_final_verification")) == n
    said = capsys.readouterr()
    va_clean(w, said.out, said.err, json.dumps(event))
    assert {k: v for k, v in event.items() if k not in ("kind", "utc", "rule_version", "power", "peak_rss_bytes",
                                                        "environment")} == {
        "gate_report_sha256": gate, "t_read_only_index": sec["guard_open"][gate]["t_read_only_index"], "generation": 0,
        "labels_opening": gate[:12], "n_label_files": 3, "held": [],
        "kinds": ["t_labels", "t_labels_read_only", *VA_REQUIRED, *VA_HELD],
        "n_result_files": len(list(w.path(out(w)).iterdir())) - 1}
    assert event["environment"] == xp2run.run_environment()
    assert {k: v for k, v in w.phase2().items() if k not in ("events", "updated_utc")} == {
        k: v for k, v in sec.items() if k not in ("events", "updated_utc")}
    now = ps.tree(w.path("results"), w.path("cache"))
    assert {k: v for k, v in now.items() if ".DS_Store" not in k} == before
    assert tcl.t_seal_problems(w.proj, w.phase2(), t_order=w.t, d_order=w.d) == []


def test_verify_all_names_the_command_of_a_missing_record(finished, capsys):
    """Every record of the run book is asked for; gate_v_accepted only where gate V did not pass."""
    w, gate = finished, lt.gate_of(finished)
    good = w.log()
    for kind in (*VA_REQUIRED, *VA_HELD):
        w.edit("public", lambda data: data["phase2"][kind].pop(gate))
        said = closed(w, capsys, f"no {kind} record of this opening of the guard: run {x_report.COMMANDS[kind]} first",
                      "verify-all")
        va_clean(w, said)
        w.put(good)
    w.edit("public", lambda data: data["phase2"]["gate_v"][gate].update(passed=False))
    closed(w, capsys, "no gate_v_accepted record of this opening of the guard: run x_calib.py accept-v first",
           "verify-all")
    put_record(w, "gate_v_accepted", entry=38)
    assert run(w, "verify-all") == 0


def test_verify_all_is_refused_by_the_guard_as_every_outcome_command(finished, capsys):
    """An open hold and a changed T cache are refusals of x_outcome.start with their older texts (sheet 5.7): no event,
    the log unchanged. These texts may name a T scene (DEC30 item 5): the hold, the seal problems of the T caches, a
    pending re-stream (restream_pending) and the stop t_labels_changed."""
    w = finished
    good = w.log()
    xp2run.Phase2Log().append_event(xrun.make_record("stop", step="figures", reason="read_only_failed", message="m"))
    closed(w, capsys, "hold", "verify-all")
    w.put(good)
    p = w.path(tcl.t_cache_path(w.t[0], "geometry", 0))
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"\0")
    p.chmod(0o444)
    closed(w, capsys, "geometry.npz", "verify-all")
    assert w.log() == good


@pytest.mark.parametrize("open_file,open_folder,stray,n_writable,n_other", [
    (True, False, None, 1, 0), (False, True, None, 1, 0), (False, False, "file", 0, 1), (False, False, "hidden", 0, 1),
    (False, False, "folder", 0, 1), (False, False, "subfolder", 0, 1), (True, True, "hidden", 2, 1)])
def test_verify_all_refuses_a_write_bit_and_a_foreign_name(finished, capsys, open_file, open_folder, stray, n_writable,
                                                           n_other):
    """DEC35 item 12 and SR07: exit 2 with the counts alone (a foreign name may hold anything); the folder is read
    once, so one name counts once."""
    w = finished
    folder = w.path(out(w))
    if open_file:
        (folder / "e1.json").chmod(0o644)
    folder.chmod(0o755)
    if stray in ("file", "hidden"):
        (folder / f"{'.' if stray == 'hidden' else ''}{w.t[0]}.partial").write_bytes(b"x")
    elif stray:
        (folder / w.t[0]).mkdir()
        if stray == "subfolder":
            (folder / w.t[0] / "e1.json").write_bytes(b"x")
    folder.chmod(0o755 if open_folder else 0o555)
    va_clean(w, closed(w, capsys, f"{n_writable} name(s) of the sealed results folder of this opening are writable, "
                                  f"{n_other} stand in no record", "verify-all"))


@pytest.mark.parametrize("name", ["e1.json", "phase2_results.md", "timing_session_20261219T060000Z.jsonl",
                                  "timing_session_20261219T070000Z.jsonl"])
@pytest.mark.parametrize("gone", [False, True])
def test_verify_all_stops_on_a_changed_or_lost_result_file(finished, capsys, name, gone):
    """DEC29 item 4: one stop and a hold, for the void session file of the folder and the files of the report too."""
    w = finished
    p = w.path(f"{out(w)}/{name}")
    p.parent.chmod(0o755)
    p.chmod(0o644)
    p.unlink() if gone else p.write_bytes(p.read_bytes() + b" ")
    event = ended(w, 4, "stop", "verify-all")
    assert event["reason"] == "result_file_changed" and [f["name"] for f in event["files"]] == [f"{out(w)}/{name}"]
    assert "of this opening" in event["message"] and "earlier opening" not in event["message"]
    va_clean(w, json.dumps(event))
    closed(w, capsys, "hold", "verify-all")


def test_verify_all_reads_the_label_store_again(finished, capsys):
    """A changed label file is the older stop t_labels_changed; a write bit in the store is a refusal that names no
    path (the folders and files of the store carry T scene IDs)."""
    w = finished
    p = w.path(lt.name_of(w, w.t[1]))
    p.chmod(0o644)
    said = closed(w, capsys, "1 name(s) of the T label store are writable", "verify-all")
    va_clean(w, said)
    p.parent.chmod(0o755)
    assert "2 name(s) of the T label store are writable" in closed(w, capsys, "2 name(s)", "verify-all")
    p.write_bytes(p.read_bytes() + b"\0")
    p.chmod(0o444)
    p.parent.chmod(0o555)
    assert ended(w, 4, "stop", "verify-all")["reason"] == "t_labels_changed"


def test_verify_all_withholds_the_text_of_an_error_at_the_label_store(finished, monkeypatch, capsys):
    """An error while the T labels are read can hold a label value: neither the screen nor the event repeats it."""
    def fail(*a, **k):
        raise ValueError("MARKERWORD at row 17")
    monkeypatch.setattr(x_report.xp2labels, "load_t_labels", fail)
    capsys.readouterr()
    event = ended(finished, 3, "internal_error", "verify-all")
    said = capsys.readouterr()
    assert "MARKERWORD" not in said.out + said.err + json.dumps(event)


@pytest.mark.parametrize("kind,field,first", [("decisions", "k2", 0), ("timing_decisions", "k1_kill", 2)])
def test_verify_all_after_a_kill_without_a_go_ahead(finished, capsys, kind, field, first):
    """SR11 and DEC33 item 11: no go-ahead is asked for; the records that the kill holds may be absent and are listed
    with it, the others may not; a record that is there is checked as ever."""
    w, gate = finished, lt.gate_of(finished)
    utc = va_kill(w, kind, field, VA_HELD[first:])
    assert run(w, "verify-all") == 0
    event = w.events("t_final_verification")[-1]
    assert event["held"] == [{"kind": k, "kill_kind": kind, "kill_utc": utc, "kill_opening": gate[:12]}
                             for k in VA_HELD[first:]]
    assert event["kinds"] == ["t_labels", "t_labels_read_only", *VA_REQUIRED, *VA_HELD[:first]]
    assert f"held by {'K2' if field == 'k2' else 'K1'}" in capsys.readouterr().out
    if field == "k1_kill":  # K1 holds neither the session nor the decision itself
        w.edit("public", lambda data: data["phase2"].pop("timing_session"))
        closed(w, capsys, "no timing_session record of this opening", "verify-all")
    else:
        w.path(f"{out(w)}/family.json").chmod(0o644)  # the seal is held too: its write bits are not looked at
        assert run(w, "verify-all") == 0


def test_verify_all_and_exit_report_on_the_k1_world(killed):
    """The world as a K1 kill leaves it: no results, figures or seal, every other record stands."""
    w, gate = killed, lt.gate_of(killed)
    assert run(w, "verify-all") == 0
    event = w.events("t_final_verification")[-1]
    assert [h["kind"] for h in event["held"]] == ["results_report", "results_figures", "results_read_only"]
    assert {h["kill_kind"] for h in event["held"]} == {"timing_decisions"}
    va_entries(w)
    items, _, _ = va_exit(w)
    assert "results_report, results_figures, results_read_only: not run after K1" in items[20][1]
    assert (items[18][0], items[19][0], items[22][0]) == ("needs_confirmation", "met", "pending")


def test_verify_all_keeps_the_seal_checks_after_a_kill_when_the_seal_stands(finished, capsys):
    """A kill recorded after the steps were run holds nothing: every record stands and is checked as ever."""
    w = finished
    va_kill(w, "timing_decisions", "k1_kill", ())
    w.path(f"{out(w)}/family.json").chmod(0o644)
    closed(w, capsys, "1 name(s) of the sealed results folder", "verify-all")


def test_verify_all_in_a_later_opening_that_kept_the_label_store(finished, monkeypatch, capsys):
    """The store is that of the earlier opening and is named by it; a K2 kill of the earlier opening holds the records
    of this one; the records of the earlier opening stand for nothing."""
    w, old = finished, lt.gate_of(finished)
    lt.opening(w, monkeypatch, 20, 39, "another gate report")
    ps.at(monkeypatch, 22)
    new = lt.gate_of(w)
    closed(w, capsys, "no t_item15 record of this opening", "verify-all")

    def copied(data):
        sec = data["phase2"]
        for kind in (*VA_REQUIRED, *VA_HELD):
            sec[kind][new] = json.loads(json.dumps(sec[kind][old]).replace(old, new).replace(old[:12], new[:12]))
        sec["gate_v"][new]["inputs"]["t_label_opening"] = old
    w.edit("public", copied)
    shutil.copytree(w.path(out(w, old)), w.path(out(w)))
    assert run(w, "verify-all") == 0
    event = w.events("t_final_verification")[-1]
    assert (event["labels_opening"], event["n_label_files"]) == (old[:12], 3)
    assert event["kinds"] == [*VA_REQUIRED, *VA_HELD] and event["held"] == []
    assert f"label store of the opening {old[:12]}, " in va_exit(w)[0][11][1]

    def killed_before(data):
        data["phase2"]["decisions"][old]["k2"] = True
        for kind in VA_HELD:
            data["phase2"][kind].pop(new)
    w.edit("public", killed_before)
    assert run(w, "verify-all") == 0
    held = w.events("t_final_verification")[-1]["held"]
    assert [h["kind"] for h in held] == list(VA_HELD) and {h["kill_opening"] for h in held} == {old[:12]}
    w.path(lt.name_of(w, w.t[0], old)).chmod(0o644)
    closed(w, capsys, f"1 name(s) of the T label store are writable (folder open_{old[:12]})", "verify-all")


# ------------------------------------------------------------------ exit-report


def test_exit_report_on_the_finished_route(finished, monkeypatch, capsys):
    """RP21: before verify-all item 21 is not met; after it every item is met or waits for the author. Twice in one
    second: a second file beside the first (the suffix of the phase-1 report)."""
    w, gate = finished, lt.gate_of(finished)
    monkeypatch.setattr(rule_v3, "TIMING_SIZE", len(w.t))
    items, event, text = va_exit(w)
    assert items[21][0] == "not_met" and "run x_report.py verify-all" in items[21][1]
    ps.at(monkeypatch, 16)
    assert run(w, "verify-all") == 0
    va_stream_day(w)
    ps.at(monkeypatch, 17)
    capsys.readouterr()
    items, event, text = va_exit(w)
    said = capsys.readouterr()
    va_clean(w, said.out, said.err)
    waits = {n for n, (status, _) in items.items() if status == "needs_confirmation"}
    assert waits == {1, 2, 7, 18, 22}, items
    assert {n: x for n, x in items.items() if x[0] not in ("met", "needs_confirmation")} == {}
    assert event["counts"] == {"met": 17, "not_met": 0, "pending": 0, "needs_confirmation": 5}
    assert (event["confirmations"], event["kills"]) == ({}, []) and event["environment"] == xp2run.run_environment()
    assert "1 replaced (public place 2: fail)" in items[3][1] and "T size 3" in items[3][1]
    assert "1 C-X3 scene(s) (T place 2)" in items[3][1]
    assert "entry 38 (2026-12-23, entry 38)" in items[22][1]
    assert f"- gate report SHA-256: {gate}" in text.splitlines()
    assert "met 17, not met 0, needs confirmation 5, pending 0" in said.out and event["report_file"] in said.out
    xp2run.Phase2Log().append_event(xrun.make_record("internal_error", step="exit-report", error_type="ValueError"))
    again, second, _ = va_exit(w)  # RP26: an end record of a run that failed changes no item
    assert again == items and second["report_file"] == event["report_file"].replace(".md", "_1.md")


def test_the_five_commands_on_the_route_world(world, monkeypatch):
    """P2-37 and P2-38 with every file and record as the real commands write them. DEVIATIONS.md of this world was
    written anew after the opening, so the published values are not copied: the one thing that item 20 misses."""
    w = world
    va_entries(w, VA_ENTRIES.split("\n**38.")[0] + "\n")
    for cmd in (*GUARDED, "verify-all"):
        assert run(w, cmd) == 0, w.phase2()["events"][-1]
    assert w.events("t_final_verification")[-1]["n_result_files"] == len(list(w.path(out(w)).iterdir()))
    va_stream_day(w)
    monkeypatch.setattr(rule_v3, "TIMING_SIZE", len(w.t))
    items, _, _ = va_exit(w)
    assert items[22] == ("pending", "no entry later than entry 37, the last one that the results report saw")
    va_entries(w)
    items, _, _ = va_exit(w)
    assert items[20][1].startswith("QC12 values not copied (DEVIATIONS.md changed other than by appending since the "
                                   "first opening); ") and items[20][1].count(";") == 2, items[20]
    assert {n: s for n, (s, _) in items.items() if s != "met"} == {
        20: "not_met", **{n: "needs_confirmation" for n in (1, 2, 7, 18, 22)}}


def test_exit_report_confirmations(finished, monkeypatch, capsys):
    """RP24: refused (nothing written) when it names no confirmable item, one twice, or no time between the gate report
    and now; carried by later reports under the same gate report and dropped under another one."""
    w = finished
    va_stream_day(w)
    ok, later = ps.at(monkeypatch, 16), ps.at(monkeypatch, 18)
    ps.at(monkeypatch, 17)
    for text, *argv in (("one of", f"3={ok}"), ("YYYY-MM-DDTHH:MM:SSZ", "1=today"), ("future", f"1={later}"),
                        ("not later than the gate report", "1=2020-01-01T00:00:00Z"), ("N=YYYY", "1"),
                        ("twice", f"1={ok}", f"1={ok}")):
        closed(w, capsys, text, "exit-report", *(x for a in argv for x in ("--confirmed", a)))
    assert va_reports(w) == []
    items, event, _ = va_exit(w, "--confirmed", f"1={ok}", "--confirmed", f"7={ok}")
    assert (items[1][0], items[2][0], items[7][0]) == ("met", "needs_confirmation", "met")
    assert event["confirmations"] == {"1": ok, "7": ok}
    items, event, _ = va_exit(w, "--confirmed", f"2={ok}")
    assert event["confirmations"] == {"1": ok, "2": ok, "7": ok} and items[2][0] == "met"
    lt.opening(w, monkeypatch, 20, 39, "another gate report")
    ps.at(monkeypatch, 22)
    items, event, _ = va_exit(w)
    assert event["confirmations"] == {} and items[1][0] == "needs_confirmation"
    assert items[13][0] == "not_met" and items[13][1].count("gate V passed") == 1  # the chain of both openings
    assert items[13][1].count("gate V none") == 1


BEFORE_38 = VA_ENTRIES.split("\n**38.")[0] + "\n"


def test_a_confirmation_given_before_what_it_confirms_is_refused(finished, monkeypatch, capsys):
    """7, 18 and 22 wait for the first labels record, timing_verify and the results report of this opening, 22 also for
    an entry after that report: exit 2, no file and no event, also beside good answers. Later ones are taken; 1 and 2
    as ever; an early 22 never counts for the entry that comes later."""
    w, gate = finished, lt.gate_of(finished)
    w.edit("public", lambda data: data["g0x"]["labels"]["public"].update(
        deviations_last_entry=36, checked_utc=data["phase2"]["guard_open"][gate]["utc"]))
    sec = w.phase2()
    labels, timed, report = (sec["guard_open"][gate]["utc"], sec["timing_verify"][gate]["utc"],
                             sec["results_report"][gate]["utc"])
    assert labels <= timed < report
    now = ps.at(monkeypatch, 17)
    for n, what, utc in ((7, "the first labels record", labels), (18, "timing_verify of this opening", timed),
                         (22, "results_report of this opening", report)):
        said = closed(w, capsys, f"--confirmed {n} waits for {what}: {utc} is not later than {utc}", "exit-report",
                      "--confirmed", f"1={now}", "--confirmed", f"{n}={utc}")
        va_clean(w, said)
    va_entries(w, BEFORE_38)
    closed(w, capsys, "--confirmed 22 waits for the entry with the exit approval: no entry later than entry 37, the "
                      "last one that the results report saw", "exit-report", *(
                          x for n in (1, 2, 7, 18, 22) for x in ("--confirmed", f"{n}={now}")))
    items, event, _ = va_exit(w, "--confirmed", f"1={labels}", "--confirmed", f"2={labels}", "--confirmed",
                              f"7={now}", "--confirmed", f"18={now}")
    assert event["confirmations"] == {"1": labels, "2": labels, "7": now, "18": now} and items[22][0] == "pending"
    va_entries(w)
    ps.at(monkeypatch, 20)
    assert va_exit(w)[0][22][0] == "needs_confirmation"
    items, event, _ = va_exit(w, "--confirmed", f"22={now}")
    assert items[22][0] == "met" and event["confirmations"]["22"] == now
    items, again, _ = va_exit(w)  # a carried answer is not asked again
    assert items[22][0] == "met" and again["confirmations"] == event["confirmations"]
    va_entries(w, BEFORE_38)  # a carried answer is not judged again: the report is written and says what is missing
    items, again, _ = va_exit(w)
    assert items[22][0] == "pending" and again["confirmations"] == event["confirmations"]


def test_a_confirmation_without_its_record_is_refused(world, capsys, monkeypatch):
    """After a kill, or before the steps were run: no results report, no timing_verify of this opening."""
    w = world
    va_entries(w)
    now = ps.at(monkeypatch, 17)
    closed(w, capsys, "--confirmed 22 waits for the entry with the exit approval: no results report of this opening",
           "exit-report", "--confirmed", f"22={now}")
    w.edit("public", lambda data: data["phase2"].pop("timing_verify"))
    closed(w, capsys, "--confirmed 18 waits for timing_verify of this opening: no such record", "exit-report",
           "--confirmed", f"18={now}")


def test_exit_report_after_a_stop_of_a_later_verify_all(finished, monkeypatch):
    """verify-all passed, a result file changed, verify-all stopped, the stop was released: item 21 is not met, with
    the hold and without it, until verify-all passes again."""
    w = finished
    monkeypatch.setattr(rule_v3, "TIMING_SIZE", len(w.t))
    ps.at(monkeypatch, 16)
    assert run(w, "verify-all") == 0
    assert va_exit(w)[0][21][0] == "met"
    p = w.path(f"{out(w)}/e1.json")
    good = p.read_bytes()
    p.chmod(0o644)
    p.write_bytes(good + b" ")
    ps.at(monkeypatch, 17)
    assert ended(w, 4, "stop", "verify-all")["reason"] == "result_file_changed"
    n = len(w.phase2()["events"]) - 1
    text = f"a stop after the final verification (event {n}): run x_report.py verify-all again"
    items, _, _ = va_exit(w)
    assert items[21][0] == "not_met" and text in items[21][1] and "1 hold(s)" in items[21][1]
    assert ps.run(w, "release", "--stop-index", n, "--reason", "the copy was put back", "--fix", "deviations:38") == 0
    items, _, _ = va_exit(w)
    assert items[21][0] == "not_met" and items[21][1].startswith(text) and "no open hold" in items[21][1]
    p.write_bytes(good)
    p.chmod(0o444)
    ps.at(monkeypatch, 18)
    assert run(w, "verify-all") == 0
    assert va_exit(w)[0][21][0] == "met"


def test_exit_report_under_holds(finished, capsys):
    """SR10 and sheet 5.6: every kind of hold is counted with its place, never with the refusal text that names the
    scene; the report is written; a driver stop that was released is listed with the words of the operator, where a
    replaced public scene, a T scene and validation scenes stand as their places."""
    w = finished
    t2, replaced = w.t[1], w.order[1]
    log = xp2run.Phase2Log()
    n = len(w.phase2()["events"])
    for scene in (t2, w.d[2]):
        log.append_event(xrun.make_record("stop", step="pass-t", reason="raster_counts", scene=scene, message=scene))
    assert ps.run(w, "release", "--stop-index", n, "--reason", f"{w.d[0]} and {replaced} read again", "--fix",
                  "deviations:38") == 0
    w.edit("public", lambda data: data["g0x"]["scenes"][replaced].update(line=None))
    w.edit("validation", lambda data: data["g0x"]["scenes"][w.d[1]].update(line=None))
    ps.hold_validation(w)
    first = next(r for r in map(json.loads, (w.root / x_download.LOG_NAME).read_text().splitlines())
                 if r["scene"] == t2)
    ps.add_line(w, x_download.LOG_NAME, **{**first, "restream": True, "restream_reason": "cache",
                                           "accepted_utc": xguard.utc_now()})
    capsys.readouterr()
    items, event, text = va_exit(w)
    said = capsys.readouterr()
    va_clean(w, said.out, said.err)
    for k in (3, 21):
        assert items[k][0] == "not_met"
        for part in (f"4 hold(s) (G0-X stop at D place 2, validation labels record: item 12, G0-X stop at public place "
                     f"2, phase2 event {n + 1}: raster_counts at D place 3)",
                     "1 re-streamed T scene(s) without a passing raster check since (T place 2)"):
            assert part in items[k][1], items[k][1]
    assert "re-stream of T place 2 without its approved_utc" in items[21][1]
    assert (f"- event {n} ({va_utc(w, n)}, pass-t): raster_counts at T place 2; released by event {n + 2} "
            f"({va_utc(w, n + 2)}, deviations:38): D place 1 and public place 2 read again") in text.splitlines()
    assert run(w, "verify-all") == 2
    order = json.loads((w.proj / "logs/x_draw.json").read_text())["splits"]["validation"]["order"]
    w.edit("validation", lambda data: data["phase1"]["d_sets"].update(D=[s for s in w.d if s != w.d[1]]))
    assert f"(G0-X stop at validation place {order.index(w.d[1]) + 1}, " in va_exit(w)[0][3][1]  # no scene of D


def test_exit_report_with_an_unreadable_hold_state(finished):
    """km-7: a validation labels record out of form is "hold state unreadable", never "no hold"; the driver holds are
    still listed. A G0-X log that is no JSON at all is the refusal of the logs (exit 2)."""
    w = finished
    xp2run.Phase2Log().append_event(xrun.make_record("stop", step="pass-t", reason="t_walk", message="m"))
    w.edit("validation", lambda data: data["g0x"].__setitem__("labels", {"validation": []}))
    items, _, _ = va_exit(w)
    for k in (3, 21):
        assert items[k][0] == "not_met" and "hold state unreadable" in items[k][1] and "1 hold(s)" in items[k][1]
        assert "no open hold" not in items[k][1]
    w.log_path("validation").write_text("{", encoding="utf-8")
    before = va_reports(w)
    assert run(w, "exit-report") == 2 and va_reports(w) == before


def test_exit_report_prints_the_cut_that_fixed_t(finished):
    """Sheet section 4 item 3: the earliest cut of the public order, though another record stands first in the file;
    its free space only where the record holds it."""
    w = finished

    def cut(scene, utc, **numbers):
        ps.add_line(w, x_download.FAIL_LOG_NAME, status="failed", kind="disk", split="public", scene=scene, utc=utc,
                    stream_started=False, **numbers)
    cut(w.order[4], "2026-12-10T11:00:00Z", free_gib=70.5)
    assert "C-X2" not in va_exit(w)[0][3][1]  # T was complete before that scene
    end = "cut under contingent C-X2"

    def change(data):
        data["phase2"]["t_sets"]["T_end"] = end
        for e in data["phase2"]["events"]:
            if e["kind"] == "p2_preconditions":
                e["t_end"] = end
    w.edit("public", change)
    assert "C-X2 cut at public place 5 (2026-12-10T11:00:00Z; 70.5 GiB free)" in va_exit(w)[0][3][1]
    cut(w.order[3], "2026-12-10T12:00:00Z")
    items, _, _ = va_exit(w)
    assert items[3][0] == "met"
    assert "C-X2 cut at public place 4 (2026-12-10T12:00:00Z; free space not recorded)" in items[3][1]


def test_exit_report_prints_the_free_space_of_the_second_record(finished):
    w = finished
    for scene, utc, free in ((w.order[4], "2026-12-10T11:00:00Z", 70.5), (w.order[3], "2026-12-10T12:00:00Z", 71.25)):
        ps.add_line(w, x_download.FAIL_LOG_NAME, status="failed", kind="disk", split="public", scene=scene, utc=utc,
                    stream_started=False, free_gib=free)
    w.edit("public", lambda data: data["phase2"]["t_sets"].update(T_end="cut under contingent C-X2"))
    items, _, _ = va_exit(w)
    assert "C-X2 cut at public place 4 (2026-12-10T12:00:00Z; 71.25 GiB free)" in items[3][1]
    (w.root / x_download.FAIL_LOG_NAME).unlink()
    items, _, _ = va_exit(w)
    assert items[3][0] == "not_met" and "the failure log holds no C-X2 record" in items[3][1]


def test_exit_report_after_a_failed_gate_v(world):
    """No results report and gate V failed: item 13 not met, 20 not met, 22 pending; an entry without a data state
    still shows and wins (la-10)."""
    w, gate = world, lt.gate_of(world)
    va_entries(w)
    w.edit("public", lambda data: data["phase2"]["gate_v"][gate].update(passed=False))
    items, _, _ = va_exit(w)
    assert items[13][0] == "not_met" and "neither passed nor was accepted" in items[13][1]
    assert items[20][0] == "not_met" and items[22] == ("pending", "no results report of this opening")
    va_entries(w, VA_ENTRIES.replace("entry 34**\n\nData state: synthetic.", "entry 34**\n\nNo state."))
    assert va_exit(w)[0][22][0] == "not_met"


@pytest.mark.parametrize("kind,field,first,held", [("decisions", "k2", 0, (12, 17, 18, 19, 20)),
                                                   ("timing_decisions", "k1_kill", 2, (12, 18, 19, 20))])
def test_exit_report_after_a_kill_without_a_go_ahead(finished, kind, field, first, held):
    w, gate = finished, lt.gate_of(finished)
    utc = va_kill(w, kind, field, VA_HELD[first:])
    assert run(w, "verify-all") == 0
    items, event, text = va_exit(w)
    name = {"k2": "K2", "k1_kill": "K1"}[field]
    why = f"not run after {name} of the opening {gate[:12]} at {utc}; no go-ahead recorded"
    assert tuple(n for n, (status, evidence) in items.items() if why in evidence and status == "not_met") == held
    assert [(k["kind"], k["opening"], k["utc"]) for k in event["kills"]] == [(kind, gate[:12], utc)]
    assert f"- {name} ({kind}) of the opening {gate[:12]} at {utc}" in text.splitlines()
    assert f"- results_report ({kind} of the opening {gate[:12]} at {utc})" in text.splitlines()


def test_exit_report_names_the_place_of_an_undecided_scene(finished):
    """Item 4 asks the guard's reader (xguard.t_item_problems) for the G0-X items 2 to 8 of every T scene."""
    w = finished
    w.edit("public", lambda data: data["g0x"]["scenes"].pop(w.t[2]))
    items, _, _ = va_exit(w)
    assert items[4][0] == "not_met" and "G0-X items 2 to 8 are not decided for T place 3;" in items[4][1]


def test_exit_report_without_an_opening_under_this_gate_report(finished, monkeypatch):
    """A new gate report and no opening: the report is written all the same, with nothing met that needs a record of
    the opening."""
    w = finished
    w.edit("public", lambda data: data["phase2"].pop("guard_open"))
    items, _, _ = va_exit(w)
    assert all(items[n][0] == "not_met" for n in (1, 6, 9, 10, 11))


def test_exit_report_names_no_scene_of_an_entry(finished):
    """kh-3 and ra-9: an entry's first line holds a T scene and a replaced public scene."""
    w = finished
    va_entries(w, VA_ENTRIES.replace("entry 38**", f"about {w.t[2]} and {w.order[1]}**"))
    items, _, _ = va_exit(w)
    assert "entry 38 (2026-12-23, about T place 3 and public place 2)" in items[22][1]


@pytest.mark.parametrize("where", ["report", "event"])
def test_exit_report_stops_before_it_writes_a_scene_id(finished, monkeypatch, capsys, where):
    """The last look at the text and at the event: an ID that slips through is an internal error; no file, no
    p2_exit_report event, and the error text counts and does not name it."""
    w = finished
    va_entries(w, VA_ENTRIES.replace("entry 38**", f"about {w.t[2]}**"))
    monkeypatch.setattr(xp2report, "t_places", lambda text, *orders: text)
    if where == "event":
        monkeypatch.setattr(xp2report, "render_exit", lambda *a: "clean\n")
    else:
        real = xrun.make_record
        monkeypatch.setattr(xrun, "make_record", lambda kind, **f: real(kind, **(
            {**f, "items": []} if kind == "p2_exit_report" else f)))
    capsys.readouterr()
    assert run(w, "exit-report") == 3 and va_reports(w) == [] and w.events("p2_exit_report") == []
    assert w.phase2()["events"][-1]["error_type"] == "ValueError"
    said = capsys.readouterr()
    va_clean(w, said.out, said.err, json.dumps(w.phase2()["events"][-1]))


def test_exit_report_pauses_without_disk(finished, monkeypatch):
    w = finished
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 60 * 1024 ** 3)
    assert run(w, "exit-report") == 3 and va_reports(w) == []
    assert w.phase2()["events"][-1]["kind"] == "disk_pause"


def test_exit_report_refuses_a_damaged_draw(finished, capsys):
    """Sheet 5.6: a refusal of the manifest or draw part stays a refusal."""
    w = finished
    (w.proj / "logs/x_draw.json").write_text("{", encoding="utf-8")
    closed(w, capsys, "x_draw.json is not valid JSON", "exit-report")


def test_step_27_names_both_commands_the_stops_and_every_confirmation():
    """SR14 for part V, and sheet section 8: each confirmation is written out."""
    text = step(27)
    for cmd in ("verify-all", "exit-report"):
        assert f'$PY -I scripts/x_report.py {cmd} --root "$DEST"' in text
    assert "`result_file_changed`" in text and "`t_labels_changed`" in text
    assert text.count("--confirmed ") == 5 and all(
        f"--confirmed {n}=YYYY-MM-DDTHH:MM:SSZ" in text for n in xp2report.P2_CONFIRMABLE)
