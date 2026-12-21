"""scripts/x_calib.py (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; DEC27): gate V, the author's acceptance, E1
with H1 and the designs, from sealed caches to result files and records.

The world is W20 of tests/test_xp2calib.py as files: the phase-1 caches of D with their records and verification, the T
caches at generation 1 ONLY with a sealed verification, and the T label store written by sarscreen.xp2labels.
``x_outcome.start`` is replaced by a hand-made context and a synthetic token; like the real one it refuses while a hold
is open. The last part joins both scripts of code round R6a behind the real guard, token and start, in the raster world
of tests/test_x_phase2_script.py. No torch, no network.
"""

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import _xsynth as xs
import conftest
import test_x_g0x_binding as gb
import test_x_phase2_script as ps
import test_x_tcachelist as tl
import test_x_tlabels_script as lt
import test_xp2calib as base
import x_cachelist
import x_calib
import x_g0x
import x_holds
import x_phase2
import x_tcachelist as tcl
from sarscreen import xguard, xlabels, xp1cache, xp2calib, xp2labels, xp2run, xphase1, xroot, xrun, xview3
from test_x_tlabels_script import opened  # noqa: F401  (the fixture: its world after open-guard)
from test_xp2calib import CX3, D, D2, G, LOCATION, T

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (PROJECT / "scripts/x_calib.py").read_text(encoding="utf-8")
GiB = 1024 ** 3
G2 = "f" * 64  # the gate report of a later opening
OLD = "c" * 64  # the gate report of the caches
BINDING = {"generation": 1, "t_read_only_index": 2, "t_cache_hashes_sha256": "d" * 64, "labels_record_sha256": "e" * 64}
NOON, LATER = "2026-12-20T12:00:00Z", "2026-12-20T13:00:00Z"
D_KINDS = xp1cache.PASS_A_KINDS + xp1cache.PASS_B_KINDS
COMMANDS = ("gate-v", "e1", "designs")
GOOD = ("accept-v", "--entry", 38, "--approved", "2026-12-20T12:30:00Z")
JOINED = x_calib.joined


def point(mp, proj):
    """Every root and log of the tools into ``proj``, and the rails of conftest.py that a fixture of this module would
    run before: no real data root, Trash or system command."""
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        mp.setattr(xrun, attr, proj.joinpath(*rel.split("/")))
    mp.setattr(xroot, "DEFAULT_DATA_ROOT", proj.parent / "no_data")
    mp.setattr(xrun, "DEFAULT_TRASH", proj.parent / "Trash")
    mp.setattr(xp2run, "SYSTEM_RUN", conftest._synthetic_system(xp2run))
    mp.setattr(x_holds, "DEFAULT_LOG_ROOT", proj)
    mp.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)


def at(mp, utc):
    for mod, name in ((xguard, "utc_now"), (xrun, "_utc"), (x_g0x, "_utc")):
        mp.setattr(mod, name, lambda: utc)


def entries(proj, last, utc):
    """DEVIATIONS.md with the entries 30 to ``last``, changed at ``utc``."""
    p = proj / "DEVIATIONS.md"
    p.write_text("# Deviations\n\n" + "".join(f"**{n}. Entry.** Text.\n\n" for n in range(30, last + 1)))
    t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    os.utime(p, (t, t))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """(project, phase1 section) with every file and the phase2 section in its log."""
    proj = tmp_path_factory.mktemp("x_calib") / "proj"
    proj.mkdir()
    phase1 = {"d_sets": {"D": [*D], "D1": [*D[:3]], "D2": [*D2]}, "pass_a": {}, "pass_b": {}, "events": []}
    with pytest.MonkeyPatch.context() as mp:
        point(mp, proj)
        at(mp, "2026-12-20T09:00:00Z")
        prov, files, store = {}, {}, {}

        def write(name, kind, arrays, meta):
            prov.setdefault(kind, xrun.provenance(kind, gate_report_sha256=OLD, files=xrun.PRODUCERS))
            return xrun.write_cache_npz(proj / name, arrays, meta, provenance=prov[kind], record_name=name)["sha256"]

        for sid in D + T:
            caches, half = base.scene_caches("W20", sid)
            if sid in T:
                store[sid] = caches.pop("labels")
                for kind, c in caches.items():
                    write(tcl.t_cache_path(sid, kind, 1), kind, *c)
                for kind in set(tcl.STAGE_KINDS[tcl.SEAL_STAGE]) - set(caches):  # the calibration never reads them
                    (proj / tcl.t_cache_path(sid, kind, 1)).write_bytes(b"not read here")
                continue
            shas = {k: write(xphase1.scene_cache_name(sid, k), k, *caches[k]) for k in D_KINDS}
            files.update({xphase1.scene_cache_name(sid, k): sha for k, sha in shas.items()})
            for group, kinds in (("pass_a", xp1cache.PASS_A_KINDS), ("pass_b", xp1cache.PASS_B_KINDS)):
                phase1[group][sid] = {"caches": {k: {"sha256": shas[k]} for k in kinds}}
            for kind in tcl.D_CELL_KINDS:
                p = proj / tcl.d_cells_path(sid, kind, 1)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"not read here")
            if half is not None:
                write(f"{xrun.CACHE_ROOT_REL}/{sid}/scls_half.npz", "scls_half", {"scores": half}, {})
        phase1["events"] = [{"kind": "verification", "stage": "pass-a"},
                            {"kind": "verification", "stage": "all", "ok": True, "cache_hashes": {"files": files}},
                            {"kind": "read_only"}]
        token = base.token(**BINDING)
        sec = {"events": [{"kind": "t_rerun", "utc": "2026-12-20T07:00:00Z", "generation": 1, "previous": 0,
                           "trigger": "gate_v", "fix": "deviations:30"}],
               "t_sets": {"T_order": [*T], "D": [*D]}, "locations": {"location_of": LOCATION}}
        for group in tcl.RECORD_GROUPS:
            sec[tcl.gen_key(group, 1)] = {s: {"scene": s} for s in (D if group == "d_cells" else T)}
        block = tl._block(proj, sec, {"t_order": [*T], "d_order": [*D], "generation": 1})
        sec["events"].append({"kind": "t_verification", "utc": "2026-12-20T08:00:00Z", "stage": tcl.SEAL_STAGE,
                              "ok": True, "n_problems": 0, "problems": [], "generation": 1,
                              "gate_report_sha256": OLD, "cache_hashes": block})
        sec["events"].append({"kind": "t_read_only", "utc": "2026-12-20T08:30:00Z", "generation": 1,
                              "verification": {"index": 1, "utc": "2026-12-20T08:00:00Z", "gate_report_sha256": OLD},
                              "files": {n: {"sha256": h} for n, h in block["files"].items()}})
        for rel in (tcl.t_root_rel(1), tcl.dcells_root_rel(1)):
            tl._set_modes(proj / rel, 0o444, 0o555)
        sec[xp2labels.STORE] = {G: {"utc": "2026-12-20T09:00:00Z", "t_order": [*T], **BINDING,
                                    "caches": xp2labels.write_t_labels(token, store),
                                    "producer_hashes": xrun.module_hashes(xp2labels.P2_LABEL_PRODUCERS)}}
        sec[xp2labels.SEAL] = {G: {"utc": "2026-12-20T09:30:00Z", "by": G}}
        x_g0x.update_log(x_holds.default_log("public"), lambda s: s.update(sec), section="phase2")
        entries(proj, 37, "2026-12-20T09:00:00Z")
    assert not (proj / tcl.t_root_rel(0)).exists()
    yield proj, phase1
    tl._set_modes(proj, 0o644, 0o755)


class World:
    def __init__(self, proj, phase1, mp):
        self.proj, self.phase1, self.mp, self.gate, self.calls = proj, phase1, mp, G, []
        self.manual = {"validation": False, "public": True}

    def start(self, args, project, log, env):
        self.calls.append("start")
        if log.open_holds():
            raise xrun.RunRefused("an open driver hold")
        env["environment"] = {"python": "stand-in"}
        labels = {s: {"results": [{"item": 10, "check": "", "details": {"manual_available": m}}]}
                  for s, m in self.manual.items()}
        ctx = x_phase2.Ctx(
            args=args, project=project, log=log, gate=None, gate_sha="9" * 64, gate_utc=NOON, freeze={}, rule_check={},
            env=env["environment"], modules={}, end=env, d=[*D], t=[*T],
            v_log={"g0x": {"labels": {"validation": labels["validation"]}}, "phase1": self.phase1},
            t_log={"g0x": {"labels": {"public": labels["public"]}}})
        return ctx, base.token(gate_report_sha256=self.gate, approved=NOON, **BINDING)

    def run(self, *argv):
        return x_calib.main([str(a) for a in argv], project=self.proj)

    def section(self):
        return xp2run.Phase2Log().read()

    def record(self, kind, gate=None):
        return (self.section().get(kind) or {}).get(gate or self.gate)

    def folder(self, gate=None):
        return self.proj / "results" / "xview3" / f"open_{(gate or self.gate)[:12]}"

    def result(self, name, gate=None):
        return json.loads((self.folder(gate) / name).read_text(encoding="utf-8"))

    def state(self):
        """Every result file and record, without the times of the log."""
        files = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted((self.proj / "results").rglob("*"))
                 if p.is_file()} if (self.proj / "results").exists() else {}
        return files, {k: v for k, v in self.section().items() if k != "updated_utc"}

    def release(self):
        log = xp2run.Phase2Log()
        (hold,) = log.open_holds()
        log.release(hold["index"], reason="looked into", fix="deviations:38")

    def fails_v(self, kind=32):
        """The table of world C in place of the caches: r = 32 fails V by chance, r = 525 also on the new seeds."""
        self.mp.setattr(x_calib, "joined", lambda ctx, token: (base.world(kind), JOINED(ctx, token)[1]))


def copied(source, phase1, proj, mp):
    """A copy of a world with the clock at NOON."""
    shutil.copytree(source, proj)
    point(mp, proj)
    at(mp, NOON)
    world = World(proj, json.loads(json.dumps(phase1)), mp)
    mp.setattr(x_calib.x_outcome, "start", world.start)
    mp.setattr(x_calib.xroot, "verify_freeze", lambda project: world.calls.append("freeze"))
    return world


@pytest.fixture
def w(made, tmp_path, monkeypatch):
    yield copied(*made, tmp_path / "proj", monkeypatch)
    tl._set_modes(tmp_path, 0o644, 0o755)


def after(steps):
    """A fixture of the module: the project after ``steps(world)``, made once (the tests take copies)."""
    @pytest.fixture(scope="module")
    def once(made, tmp_path_factory):
        top = tmp_path_factory.mktemp("x_calib_after")
        with pytest.MonkeyPatch.context() as mp:
            world = copied(*made, top / "proj", mp)
            steps(world)
        yield world.proj, made[1]
        tl._set_modes(top, 0o644, 0o755)
    return once


def all_three(world):
    assert [world.run(c) for c in COMMANDS] == [0, 0, 0], world.section()["events"][3:]


def by_chance(world):
    world.fails_v()
    stopped(world, "gate-v")


finished, missed = after(all_three), after(by_chance)


@pytest.fixture
def done(finished, tmp_path, monkeypatch):
    """After the three commands, which ended well."""
    yield copied(*finished, tmp_path / "proj", monkeypatch)
    tl._set_modes(tmp_path, 0o644, 0o755)


@pytest.fixture
def held(missed, tmp_path, monkeypatch):
    """After a gate V that failed by chance at NOON, its hold open, the entry 38 written; it is LATER."""
    world = copied(*missed, tmp_path / "proj", monkeypatch)
    entries(world.proj, 38, "2026-12-20T12:10:00Z")
    at(monkeypatch, LATER)
    yield world
    tl._set_modes(tmp_path, 0o644, 0o755)


@pytest.fixture
def failed(held):
    """The same with the hold released."""
    held.release()
    return held


def refused(w, capsys, text, *argv):
    """Exit 2 with ``text``; no file and no record changed."""
    before = w.state()
    capsys.readouterr()
    code, err = w.run(*argv), capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    assert w.state() == before


def stopped(w, *argv):
    """Exit 4 with one stop event, returned."""
    n = len(w.section()["events"])
    assert w.run(*argv) == 4
    (event,) = w.section()["events"][n:]
    assert event["kind"] == "stop" and event["step"] == argv[0]
    return event


# ------------------------------------------------------------------ a whole run


def test_the_three_commands_write_the_known_answers(done):
    """From the caches of generation 1 and the real label store to the result files and the records."""
    w = done
    assert sorted(p.name for p in w.folder().iterdir()) == ["designs.json", "e1.json", "gate_v.json", "h1.json",
                                                            "thresholds.json"]
    v, e, h, de, th = (w.record("gate_v"), w.result("e1.json"), w.result("h1.json"), w.result("designs.json"),
                       w.result("thresholds.json"))
    assert (v["passed"], v["failed"], v["recheck_clean"], v["started_utc"], v["deviations_last_entry"]) == (
        True, [], None, NOON, 37)
    assert "recheck" not in w.result("gate_v.json") and w.result("gate_v.json")["passed"] is True
    assert (e["category"], e["groups"]["coastal"]["smr"], e["pooled"]["smr_all_coastal"]) == ("holds", 2 / 60, 2 / 61)
    assert e["manual"]["groups"]["open_sea"] == {"smr": 0.1, "num": 2, "den": 20}
    assert (h["num"], h["den"], round(h["p"] * 10001)) == (5, 60, 2242)
    assert (len(de["entries"]), len(th["entries"]), th["scene_sets"]["T_4o"]) == (246, 246, [s for s in T if s != CX3])
    half = base.entry(de, "a", "CLS800_HALF", "groupwise", 0.10)["pooled"]
    assert (half["smr"], half["n_ship_bearing_coastal"], round(half["kept_fraction"] * 168)) == (0, 41, 136)
    row = base.entry(de, "b_prime", "SEA_O", "groupwise", 0.05)["pooled"]
    assert (row["smr"], row["n_ship_bearing"], round(row["kept_fraction"] * 156)) == (2 / 74, 74, 111)
    r = w.record("e1")
    assert (r["category"], r["g3"], r["undefined_groups"]) == ("holds", {"proceed": True, "wording": None}, [])
    assert r["groups"] == {n: {"smr": 2 / 60, "p95": e["groups"][n]["p95"]} for n in ("open_sea", "coastal")}
    assert r["h1"] == {"smr": 5 / 60, "delta": h["delta"], "p": h["p"]} and w.record("designs")["n_entries"] == 246


def test_the_results_equal_those_of_the_module_byte_for_byte(done):
    """The files hold the content of sarscreen.xp2calib on the same world made without caches, and nothing else."""
    want = dict(zip(("thresholds.json", "designs.json"), base.designs()), **{
        "gate_v.json": base.gate()[0], "e1.json": xp2calib.run_e1(base.token(), base.world("W20")),
        "h1.json": xp2calib.run_h1(base.token(), base.world("W20"))})
    for name, content in want.items():
        text = json.dumps(xrun.jsonable(content), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        assert (done.folder() / name).read_bytes() == text.encode(), name
        for word in ("utc", "gate_report", "environment", "/private", "2026-12"):
            assert word not in text, (name, word)


def test_the_records_name_the_files_and_the_inputs(done):
    w, token = done, base.token(gate_report_sha256=G, approved=NOON, **BINDING)
    seal = x_cachelist.record_sha256(w.section()[xp2labels.SEAL][G])
    for kind, names in (("gate_v", ["gate_v.json"]), ("e1", ["e1.json", "h1.json"]),
                        ("designs", ["designs.json", "thresholds.json"])):
        rec = w.record(kind)
        assert rec["kind"] == kind and rec["gate_report_sha256"] == G and set(w.section()[kind]) == {G}
        paths = [f"results/xview3/open_{G[:12]}/{n}" for n in names]
        assert rec["files"] == {n: {"sha256": xrun.sha256_file(w.proj / n), "bytes": (w.proj / n).stat().st_size}
                                for n in paths}
        assert rec["inputs"] == {"token": token.as_dict(), "phase1_verification_index": 1, "t_label_seal_sha256": seal,
                                 "t_label_opening": G}
        assert rec["environment"] == {"python": "stand-in"}
        assert kind == "gate_v" or rec["gate"] == "passed"


def test_the_freeze_comes_first_then_the_start_then_the_disk(w, monkeypatch):
    real = xrun.start_guard
    monkeypatch.setattr(xrun, "start_guard", lambda path, n, *, step: w.calls.append((path, n, step)) or real(
        path, n, step=step))
    monkeypatch.setattr(x_calib, "joined", lambda ctx, token: w.calls.append("labels") or pytest.fail("enough"))
    with pytest.raises(BaseException):
        w.run("gate-v")
    assert w.calls == ["freeze", "start", (xp2run.results_root(), 16 * 1024 ** 2, "gate-v"), "labels"]


def test_too_little_disk_is_a_pause(w, monkeypatch):
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * GiB)
    monkeypatch.setattr(x_calib, "joined", lambda *a: pytest.fail("labels were read"))
    assert w.run("gate-v") == 3
    assert w.section()["events"][-1]["kind"] == "disk_pause" and w.record("gate_v") is None


def test_too_little_disk_before_the_files_is_a_pause_too(w, monkeypatch):
    """QA16: asked once for all files of a command, before the first one is written."""
    free = iter([500 * GiB, 60 * GiB])
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "FREE_DISK_READER", lambda p: next(free))
        assert w.run("gate-v") == 3
    event = w.section()["events"][-1]
    assert (event["kind"], event["guard"], event["step"]) == ("disk_pause", "pre_write", "result files")
    assert w.record("gate_v") is None and not w.folder().exists() and not xp2run.Phase2Log().open_holds()
    assert w.run("gate-v") == 0


def test_the_write_check_counts_every_file_of_the_command(w, monkeypatch):
    asked, real = [], xrun.pre_write_check
    monkeypatch.setattr(xrun, "pre_write_check", lambda path, n, *, step: asked.append((path, n)) or real(
        path, n, step=step))
    files = x_calib._write(base.token(gate_report_sha256=G), {"a.json": {"x": 1}, "b.json": [2, None]})
    assert asked == [(w.folder(), len('{"x":1}\n') + len("[2,null]\n"))]
    assert sorted(f["bytes"] for f in files.values()) == [8, 9]


def test_an_undefined_number_that_is_not_null_is_never_written(w):
    """xrun.jsonable makes the text "nan" of it; the error names the file alone, and no file is written."""
    with pytest.raises(ValueError, match="b.json") as e:
        x_calib._write(base.token(gate_report_sha256=G), {"a.json": {"x": 43.39}, "b.json": {"y": [43.39, float("nan")]}})
    assert "43.39" not in str(e.value) and not w.folder().exists()


def test_the_t_seal_holds_after_every_command(done):
    """No event at all, and no T cache touched."""
    assert len(done.section()["events"]) == 3
    assert tcl.t_seal_problems(done.proj, done.section(), t_order=[*T], d_order=[*D]) == []


def test_the_t_seal_holds_after_an_accepted_failure(failed):
    assert failed.run(*GOOD) == 0
    assert tcl.t_seal_problems(failed.proj, failed.section(), t_order=[*T], d_order=[*D]) == []


# ------------------------------------------------------------------ what the caches give


def test_a_changed_d_cache_is_a_stop(w):
    p = w.proj / xphase1.scene_cache_name("d1", "groups")
    p.write_bytes(p.read_bytes() + b"x")
    event = stopped(w, "gate-v")
    assert (event["reason"], event["scene"]) == ("phase1_cache_changed", "d1") and w.record("gate_v") is None


def test_the_label_store_is_read_by_its_reader(w, capsys):
    name = next(iter(w.section()[xp2labels.STORE][G]["caches"]))
    p = w.proj / name
    p.write_bytes(p.read_bytes() + b"x")
    assert stopped(w, "gate-v")["reason"] == "t_labels_changed"
    w.release()
    x_g0x.update_log(x_holds.default_log("public"), lambda s: s.pop(xp2labels.SEAL), section="phase2")
    refused(w, capsys, "has no seal", "gate-v")


def test_a_learned_score_that_is_not_finite_is_a_stop(w):
    p = w.proj / f"{xrun.CACHE_ROOT_REL}/d4/scls_half.npz"
    arrays, meta = xrun.read_cache_npz(p)
    arrays["scores"][0, 0] = float("nan")
    p.write_bytes(xp1cache.npz_bytes(arrays, meta))
    event = stopped(w, "gate-v")
    assert {k: event[k] for k in ("reason", "kind", "cache_kind", "scene", "count")} == {
        "reason": "learned_score_not_finite", "kind": "stop", "cache_kind": "scls_half", "scene": "d4", "count": 1}
    assert "withheld_fields" not in event


@pytest.mark.parametrize("cmd, where, name", [("gate-v", "x_calib", "joined"), ("gate-v", "xp2calib", "run_gate_v"),
                                              ("e1", "x_calib", "joined"), ("e1", "xp2calib", "run_h1"),
                                              ("designs", "x_calib", "joined"), ("designs", "xp2calib", "run_designs")])
@pytest.mark.parametrize("error", [ValueError, xlabels.LabelValueError])
def test_an_error_while_labels_are_in_memory_is_recorded_by_class_and_place_alone(w, capsys, cmd, where, name, error):
    """As in x_tlabels.py, also for a LabelValueError, which xp2run.guarded_main would make a stop with its text."""
    def fail(*a, **k):
        raise error("a ship at 43.396819117")
    w.mp.setattr(x_calib.xp2calib, "require_gate_v", lambda *a: "passed")
    w.mp.setattr(x_calib if where == "x_calib" else x_calib.xp2calib, name, fail)
    if where == "xp2calib":
        w.mp.setattr(x_calib, "joined", lambda *a: (base.world("W20"), None))
    assert w.run(cmd) == 3
    event = w.section()["events"][-1]
    text = json.dumps(event) + "".join(capsys.readouterr())
    assert event["kind"] == "internal_error" and error.__name__ in event["message"] and ":fail" in event["message"]
    assert "43.39" not in text and "a ship at" not in text and not w.folder().exists()


def test_the_start_of_gate_v_is_in_the_record_of_every_end(w):
    """The entry on the results takes the first start, interrupted runs included."""
    real, two = xp2calib.run_gate_v, "2026-12-20T14:00:00Z"

    def interrupted(token, j):
        at(w.mp, LATER)
        raise KeyboardInterrupt

    def slow(token, j):
        at(w.mp, two)
        return real(token, j)
    with w.mp.context() as mp:
        mp.setattr(x_calib.xp2calib, "run_gate_v", interrupted)
        assert w.run("gate-v") == 3
    event = w.section()["events"][-1]
    assert (event["kind"], event["started_utc"], event["utc"]) == ("interrupted", NOON, LATER)
    w.mp.setattr(x_calib.xp2calib, "run_gate_v", slow)
    assert w.run("gate-v") == 0
    assert (w.record("gate_v")["started_utc"], w.record("gate_v")["utc"]) == (LATER, two)


@pytest.mark.parametrize("validation, public, want", [(False, False, False), (True, False, True), (False, True, True)])
def test_manual_is_available_if_either_label_file_has_it(w, validation, public, want):
    w.manual = {"validation": validation, "public": public}
    seen = []
    w.mp.setattr(x_calib.xp2calib, "run_gate_v",
                 lambda token, j: seen.append(j.manual_available) or pytest.fail("enough"))
    with pytest.raises(BaseException):
        w.run("gate-v")
    assert seen == [want]


# ------------------------------------------------------------------ the order of the commands


def test_e1_and_designs_wait_for_gate_v(w, capsys):
    w.mp.setattr(x_calib, "joined", lambda *a: pytest.fail("labels were read"))
    for cmd in ("e1", "designs"):
        refused(w, capsys, "run x_calib.py gate-v first", cmd)
    refused(w, capsys, "no gate_v record of this opening", "accept-v", "--entry", 37, "--approved", NOON)


def test_a_failed_gate_v_is_a_record_a_stop_and_a_closed_door(w, capsys):
    """The record and the file come before the stop; a released hold opens nothing."""
    w.fails_v(525)
    event = stopped(w, "gate-v")
    assert event["reason"] == "gate_v_failed" and event["recheck_clean"] is False
    rec = w.record("gate_v")
    assert (rec["passed"], rec["recheck_clean"], rec["failed"]) == (False, False, event["failed"])
    assert w.result("gate_v.json")["recheck"]["clean"] is False and rec["files"]
    for cmd in ("e1", "designs", "gate-v"):
        refused(w, capsys, "open driver hold", cmd)
    w.release()
    for cmd in ("e1", "designs"):
        refused(w, capsys, "did not pass", cmd)
    refused(w, capsys, "stands already (not passed, the recheck is not clean)", "gate-v")
    entries(w.proj, 38, "2026-12-20T12:10:00Z")
    at(w.mp, LATER)
    refused(w, capsys, "recheck of gate V is not clean", *GOOD)


def test_an_accepted_gate_v_opens_e1_and_the_designs(failed):
    w = failed
    stop = w.section()["events"][3]
    assert stop["reason"] == "gate_v_failed" and stop["recheck_clean"] is True and len(stop["failed"]) == 2
    assert w.run(*GOOD) == 0
    rec = w.record("gate_v_accepted")
    assert {k: rec[k] for k in ("entry", "approved", "gate_v_utc", "gate_report_sha256")} == {
        "entry": 38, "approved": "2026-12-20T12:30:00Z", "gate_v_utc": NOON, "gate_report_sha256": G}
    assert w.record("gate_v")["passed"] is False  # the verdict stays
    for cmd in ("e1", "designs"):  # from the caches again
        assert w.run(cmd) == 0 and w.record(cmd)["gate"] == "accepted"


def test_accept_v_refuses_a_gate_v_that_passed(done, capsys):
    entries(done.proj, 38, "2026-12-20T12:10:00Z")
    at(done.mp, LATER)
    refused(done, capsys, "passed", *GOOD)


def test_accept_v_is_given_once(failed, capsys):
    assert failed.run(*GOOD) == 0
    refused(failed, capsys, "the gate_v_accepted record of this opening stands already: the results of an opening are "
                            "never overwritten\n", *GOOD)


@pytest.mark.parametrize("cmd", ["e1", "designs"])
def test_two_copies_at_once_get_the_refusal_of_a_second_run(w, capsys, monkeypatch, cmd):
    """The other copy writes its record between the refusal of a second run and the record of this one: the write-once
    refusal of the log becomes the text of a second run of the same command (INTERFACES.md section 20.30)."""
    real = xp2run.Phase2Log.write_once

    def other_copy_first(log, key, record, **kw):
        if key[0] == cmd:
            real(log, key, record, **kw)
        return real(log, key, record, **kw)
    assert w.run("gate-v") == 0
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", other_copy_first)
    capsys.readouterr()
    assert w.run(cmd) == 2
    err, files = capsys.readouterr().err, ", ".join(sorted(w.record(cmd)["files"]))
    assert err.endswith(f"the {cmd} record of this opening stands already: the results of an opening are never "
                        f"overwritten ({files})\n"), err


@pytest.mark.parametrize("last, entry, text", [(38, 37, "last entry"), (39, 38, "last entry"), (38, 39, "last entry"),
                                               (37, 37, "later than gate V")])
def test_accept_v_needs_a_new_last_entry(failed, capsys, last, entry, text):
    """Entry 37 stood when gate V ended: it is that of the opening, so it does not speak of the failure."""
    entries(failed.proj, last, "2026-12-20T12:10:00Z")
    refused(failed, capsys, text, "accept-v", "--entry", entry, "--approved", "2026-12-20T12:30:00Z")


@pytest.mark.parametrize("approved, text", [
    ("2026-12-20 12:30:00", "YYYY-MM-DDTHH:MM:SSZ"), ("2026-12-32T12:30:00Z", "calendar"),
    ("2026-12-20T13:00:01Z", "future"), (NOON, "gate_v record"), ("2026-12-20T11:00:00Z", "gate_v record"),
    ("2026-12-20T12:10:00Z", "DEVIATIONS.md"), ("2026-12-20T12:05:00Z", "DEVIATIONS.md")])
def test_accept_v_needs_an_approval_after_the_entry(failed, capsys, approved, text):
    refused(failed, capsys, text, "accept-v", "--entry", 38, "--approved", approved)


def test_accept_v_waits_for_the_release_of_the_hold(held, capsys):
    refused(held, capsys, "open driver hold", *GOOD)


def test_a_later_opening_needs_its_own_gate_v_and_approval(failed, capsys):
    w = failed
    assert w.run(*GOOD) == 0
    w.gate = G2
    w.fails_v()
    refused(w, capsys, "no gate_v record", *GOOD)
    refused(w, capsys, "run x_calib.py gate-v first", "e1")
    stopped(w, "gate-v")  # the same table fails in the same way
    w.release()
    refused(w, capsys, "did not pass", "e1")
    refused(w, capsys, "later than gate V", *GOOD)


# ------------------------------------------------------------------ written once


def test_a_second_run_is_refused_before_labels_are_read(done, capsys):
    done.mp.setattr(x_calib, "joined", lambda *a: pytest.fail("labels were read"))
    for cmd, names in zip(COMMANDS, (["gate_v.json"], ["e1.json", "h1.json"], ["designs.json", "thresholds.json"])):
        refused(done, capsys, "stands already: the results of an opening are never overwritten (" + ", ".join(
            f"results/xview3/open_{G[:12]}/{n}" for n in names) + ")", cmd)


@pytest.mark.parametrize("cmd, names", [("gate-v", ["gate_v.json"]), ("e1", ["e1.json", "h1.json"]),
                                        ("designs", ["designs.json", "thresholds.json"])])
def test_a_run_that_ends_between_the_files_and_the_record_is_given_again(done, cmd, names):
    """The same opening without the record of the command and without its files."""
    w, kind = done, cmd.replace("-", "_")
    x_g0x.update_log(x_holds.default_log("public"), lambda s: s.pop(kind), section="phase2")
    for n in names:
        (w.folder() / n).unlink()
    if cmd != "gate-v":
        assert w.record("gate_v")["passed"]
    with w.mp.context() as mp:
        def interrupted(*a, **k):
            raise KeyboardInterrupt
        mp.setattr(xp2run.Phase2Log, "write_once", interrupted)
        assert w.run(cmd) == 3
    assert w.record(kind) is None and w.section()["events"][-1]["kind"] == "interrupted"
    left = {n: (w.folder() / n).stat().st_mtime_ns for n in names}
    assert w.run(cmd) == 0
    assert {n: (w.folder() / n).stat().st_mtime_ns for n in names} == left and w.record(kind)


def test_a_leftover_with_other_bytes_is_never_replaced(w, capsys):
    w.folder().mkdir(parents=True)
    (w.folder() / "gate_v.json").write_text("{}\n")
    refused(w, capsys, "gate_v.json exists", "gate-v")


def test_two_openings_give_two_folders_with_equal_bytes(done):
    """The second opening reads the label store of the first one (the same T caches and labels record)."""
    w = done
    w.gate = G2
    assert [w.run(c) for c in COMMANDS] == [0, 0, 0]
    names = sorted(p.name for p in w.folder(G).iterdir())
    assert len(names) == 5 and w.folder(G) != w.folder(G2)
    for n in names:
        assert (w.folder(G) / n).read_bytes() == (w.folder(G2) / n).read_bytes(), n
    assert w.record("e1", G2)["inputs"]["t_label_opening"] == G


def test_the_generation_of_the_token_is_the_one_read(w):
    """The T caches lie at generation 1 alone: a runner that reads generation 0 finds none."""
    real, seen = x_calib.xphase2.TFolderReader, []

    def reader(t, d, *, generation):
        seen.append((t.name, d.name, generation))
        return real(t, d, generation=generation)
    w.mp.setattr(x_calib.xphase2, "TFolderReader", reader)
    assert w.run("gate-v") == 0
    assert seen == [(Path(tcl.t_root_rel(1)).name, Path(tcl.dcells_root_rel(1)).name, 1)]


# ------------------------------------------------------------------ the command line and the source


def test_the_command_line():
    for argv in ([], ["verify"], ["gate-v", "--entry", "3"], ["accept-v"], ["accept-v", "--entry", "38"],
                 ["accept-v", "--approved", NOON], ["accept-v", "--entry", "x", "--approved", NOON], ["e1", "--force"]):
        assert x_calib.main(argv) == 2
    assert x_calib.main(["--help"]) == 0


@pytest.mark.parametrize("argv", [("gate-v",), ("e1",), ("designs",), GOOD])
def test_every_command_starts_with_the_real_freeze_check(tmp_path, capsys, argv):
    """Nothing is replaced here: a project without the frozen files is refused and gets no file."""
    assert x_calib.main([str(a) for a in argv], project=tmp_path) == 2
    assert capsys.readouterr().err and list(tmp_path.iterdir()) == []


def test_the_source_writes_no_event_that_breaks_the_seal_and_replaces_nothing():
    tree = ast.parse(SOURCE)
    text = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not {"supersede", "stale_reason", "t_rerun", "t_verification"} & text
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"replace_bytes", "append_event", "unlink", "rename", "replace"} & names
    assert not [k for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "rerun"]
    assert isinstance(x_calib._parser(), argparse.ArgumentParser)
    assert "xroot.data_root(None)" in ast.get_docstring(tree)


# ------------------------------------------------------------------ one route with the real token

#: D of that world: ten scenes of D1 and one of D2, at eleven places; the scene of T that shares the first one stays
D_SITES = {("v", i): (0.0, xs.Y0 + 20000.0 * i, xs.EPSG) for i in range(11)}
HALF = [[0.5, -1.0], [2.0, 1.5]]  # the half-split S-CLS of the D2 scene


@pytest.fixture(scope="module")
def larger_d():
    """The world of tests/test_x_phase2_script.py with the D_SITES, the validation labels run of the real x_g0x.py, and
    all eight caches of a D scene by the phase-1 builders, which that world fills with stand-ins where phase 2 read
    none of them; the label rows are those of tests/test_x_tlabels_script.py."""
    scenes, frames, real_scene, real_phase1, real_write = {}, {}, xs.write_scene, ps._phase1, ps.p1._write
    n = len(D_SITES)

    def scene(root, split, sid, **kw):
        scenes[sid] = real_scene(root, split, sid, **kw)
        return scenes[sid]

    def phase1(w, gate):
        csv = xs.write_label_csv(w.root / "validation.csv", *[lt.rich_rows(scenes[s]) for s in w.d])
        public, w.sha1["label"] = w.sha1["label"], hashlib.sha1(csv.read_bytes()).hexdigest()
        assert x_g0x.run_hash(csv, "label", "validation", gate=xroot.synthetic_gate(w.root, purpose="hash"),
                              log_path=x_holds.default_log("validation"))[0] == 0
        assert x_g0x.main(["labels", "--split", "validation", "--root", str(w.root), "--labels", str(csv)],
                          project=w.proj) == 0
        w.sha1["label"] = public
        frames["df"] = xlabels.read_label_file(csv, gate=gate)
        with pytest.MonkeyPatch.context() as m:  # that world has no D2 scene, so it asks for no provenance of this kind
            m.setattr(xrun, "CACHE_PRODUCERS", {**xrun.CACHE_PRODUCERS,
                                                "scls_half": xrun.LEARNING_PRODUCERS["scls_half"]})
            real_phase1(w, gate)

    def caches(files, infos, geom, gate):
        contours, sid = ps.contours(), geom.scene_id
        dec = xview3.decode_scene(files, infos, gate=gate, **xp1cache.DECODE_KWARGS)
        val = xp1cache.scene_validity(dec, geom)
        bathy = xview3.load_bathymetry(files, infos, gate=gate)
        rec7 = xp1cache.item7_of_scene(geom, bathy, contours, infos, None)
        a = xp1cache.pass_a_caches(geom, val, dec.value_counts, xp1cache.scene_masks(dec, val, geom), rec7, contours,
                                   xp1cache.scene_bmax(dec, geom),
                                   xp1cache.scene_label_rows(frames["df"], sid, geom, dec, val))
        b = xp1cache.pass_b_compute(geom, a, "V1", bathy, contours, infos)
        return {**a, **xp1cache.pass_b_caches(geom, b, "V1", xp1cache.official_from_cache(a["official"][0]))}

    def write(path, data):
        half = Path(path).name == "scls_half.npz"
        return real_write(path, xp1cache.npz_bytes({"scores": np.array(HALF)}, {}) if half else data)

    with pytest.MonkeyPatch.context() as mp:
        for mod, name, value in (
                (ps, "D_IDS", [f"{0xa1 + i:016x}v" for i in range(n)]), (ps, "SITE", {**ps.SITE, **D_SITES}),
                (ps, "LIST_COUNTS", {**ps.LIST_COUNTS, "validation": n}),
                (ps, "DRAW_PARAMS", {**ps.DRAW_PARAMS, "d_size": n}), (xs, "write_scene", scene),
                (ps, "_phase1", phase1), (ps, "_sealed_builders", caches), (ps.p1, "_write", write)):
            mp.setattr(mod, name, value)
        yield


@pytest.fixture
def by_chance_table():
    """Made before ``route``: outside pytest, where that fixture puts the guard, there is no synthetic token."""
    return base.world(32)


@pytest.fixture
def route(larger_d, opened, tmp_path, monkeypatch):  # noqa: F811
    """A copy of the world after open-guard (tests/test_x_tlabels_script.py), 13 hours after it was made."""
    world = opened.copy(tmp_path / "w")
    lt.guard_env(monkeypatch, world)
    yield world
    ps.write_bits_back(tmp_path)


def calib(w, *argv):
    return x_calib.main([str(a) for a in argv], project=w.proj)


def shut(w, capsys, text, *argv):
    """Exit 2 with ``text``; not one file of the project or the data root changed."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    code, err = calib(w, *argv), capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    assert ps.tree(w.proj, w.root) == before


def intact(w):
    """The T seal complete and the token accepted again; returns the SHA-256 of its gate report."""
    assert tcl.t_seal_problems(w.proj, w.phase2(), t_order=w.t, d_order=w.d) == []
    token = xguard.current_token(w.proj, xp2run.Phase2Log(), gate=xroot.synthetic_gate(w.root))
    assert token.real
    return token.gate_report_sha256


def as_recorded(w, gate):
    """The files of the results folder of one opening are those of its records, with their SHA-256 and size."""
    folder, sec = w.path(f"results/xview3/open_{gate[:12]}"), w.phase2()
    named = {n: f for kind in ("gate_v", "e1", "designs") for n, f in ((sec.get(kind) or {}).get(gate) or {
        "files": {}})["files"].items()}
    assert named == {p.relative_to(w.proj).as_posix(): {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
                     for p in folder.rglob("*")}
    return sorted(Path(n).name for n in named)


def test_the_route_of_both_scripts_with_the_real_token(route, monkeypatch, capsys):
    """Plan P2-27 to P2-30 after open-guard: labels-t, seal-labels, item15-t, gate-v, e1, designs. Gate V passes in
    this world. Per scene the ships lie in three of the four units: (0, 0) and (1, 0) in open sea, (0, 1) coastal; the
    unit (1, 0) of the third T scene does not exist: 11 x 2 + 2 x 2 + 1 = 27 and 14. Group-wise at 0.05 the folds of
    design (b) calibrate on 23 to 26 units in open sea, where no miss is allowed, so only the lowest unit of all falls
    below its threshold; the 12 or 13 coastal ones are too few for any threshold."""
    w, first, seen, real = route, lt.gate_of(route), [], xp2calib.join
    monkeypatch.setattr(xp2calib, "join", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    assert intact(w) == first
    steps = [(lt.tlabels, lt.labels_argv(w), "has its T label store"),
             (lt.tlabels, ("seal-labels",), "is sealed already"), (lt.tlabels, ("item15-t",), "has its item 15"),
             *[(calib, (c,), "stands already") for c in COMMANDS]]
    for run, argv, _ in steps:
        assert run(w, *argv) == 0, (argv, w.phase2()["events"][-1])
        assert intact(w) == first
    j, sec = seen[0], w.phase2()
    assert not [e for e in sec["events"] if e["kind"] in ("stop", "internal_error")]
    assert dict(j.scene_sets) == {"D": tuple(range(11)), "D2": (10,), "T": (11, 12, 13), "D_T": tuple(range(14)),
                                  "T_4o": (11, 13)}
    assert j.table.scores["CLS800_HALF"][j.table.scene == 10].tolist() == [x for row in HALF for x in row]
    assert as_recorded(w, first) == ["designs.json", "e1.json", "gate_v.json", "h1.json", "thresholds.json"]

    def result(name):
        return json.loads(w.path(f"results/xview3/open_{first[:12]}/{name}").read_text(encoding="utf-8"))
    e, h, th, de = (result(n) for n in ("e1.json", "h1.json", "thresholds.json", "designs.json"))
    assert {n: (g["num"], g["den"]) for n, g in e["groups"].items()} == {"open_sea": (1, 27), "coastal": (0, 14)}
    assert (e["n_locations"], h["den"], e["groups"]["coastal"]["folds_kept_whole"]) == (13, 14, 13)
    assert {n: g["den"] for n, g in e["manual"]["groups"].items()} == {"open_sea": 14, "coastal": 0}
    for screen, n in (("CFAR", 33), ("CLS800_HALF", 3)):  # design (a): D and D2
        (fold,) = base.entry(th, "a", screen, "marginal", 0.10)["folds"]
        assert (fold["open_sea"]["n"], fold["eval"]) == (n, w.t)
    assert base.entry(de, "b_prime", "SEA_O", "marginal", 0.05)["pooled"]["n_ship_bearing"] == 5  # without C-X3
    for kind in ("gate_v", "e1", "designs"):
        inputs = sec[kind][first]["inputs"]
        assert inputs["token"] == sec["guard_open"][first]["token"] and inputs["t_label_opening"] == first
        assert inputs["t_label_seal_sha256"] == x_cachelist.record_sha256(sec["t_labels_read_only"][first])
    # every command once
    for run, argv, text in steps:
        (lt.closed if run is lt.tlabels else shut)(w, capsys, text, *argv)
    shut(w, capsys, "passed: there is nothing to accept", "accept-v", "--entry", 37, "--approved", NOON)
    # a later opening: its own results from the label store of the first one
    second = lt.opening(w, monkeypatch, 20, 38, "two")
    shut(w, capsys, "run x_calib.py gate-v first", "e1")
    assert [calib(w, c) for c in COMMANDS] == [0, 0, 0] and intact(w) == second != first
    for name in as_recorded(w, second):
        assert w.path(f"results/xview3/open_{second[:12]}/{name}").read_bytes() == w.path(
            f"results/xview3/open_{first[:12]}/{name}").read_bytes(), name
    assert as_recorded(w, first) and w.phase2()["e1"][second]["inputs"]["t_label_opening"] == first


def test_the_route_after_a_gate_v_that_fails_by_chance(by_chance_table, route, monkeypatch, capsys):
    """Gate V passes in the raster world, so the unit table of gate-v alone is world C (r = 32: it fails by chance). The
    rest is real: the stop and its hold, the entry, the release by x_phase2.py, the approval, accept-v, then e1 and
    designs from the caches."""
    w, gate = route, lt.gate_of(route)
    assert lt.labels_t(w) == lt.tlabels(w, "seal-labels") == 0
    with monkeypatch.context() as mp:
        mp.setattr(x_calib, "joined", lambda ctx, token: (by_chance_table, JOINED(ctx, token)[1]))
        assert calib(w, "gate-v") == 4
    stop = w.phase2()["events"][-1]
    assert (stop["kind"], stop["reason"], stop["recheck_clean"]) == ("stop", "gate_v_failed", True)
    assert len(stop["failed"]) == 2
    assert as_recorded(w, gate) == ["gate_v.json"]
    entry = ps.NOW.timestamp() + 14 * 3600
    gb.add_entry(w.proj, 38, "Gate V failed by chance")
    os.utime(w.proj / "DEVIATIONS.md", (entry, entry))
    approved = ps.at(monkeypatch, 15)
    accept = ("accept-v", "--entry", 38, "--approved", approved)
    ps.at(monkeypatch, 16)
    for argv in (accept, ("e1",), ("designs",)):
        shut(w, capsys, "open driver hold", *argv)
    assert ps.run(w, "release", "--stop-index", len(w.phase2()["events"]) - 1, "--reason", "by chance, see the entry",
                  "--fix", "deviations:38") == 0
    shut(w, capsys, "did not pass", "e1")
    assert intact(w) == gate
    assert calib(w, *accept) == 0, capsys.readouterr()
    shut(w, capsys, "stands already", *accept)
    shut(w, capsys, "stands already (not passed, the recheck is clean)", "gate-v")
    for cmd in ("e1", "designs"):
        assert calib(w, cmd) == 0 and w.phase2()[cmd][gate]["gate"] == "accepted"
        shut(w, capsys, "stands already", cmd)
    assert intact(w) == gate and len(as_recorded(w, gate)) == 5
    assert w.phase2()["gate_v"][gate]["passed"] is False


def test_a_damaged_label_file_is_put_back_as_the_readme_says(route, monkeypatch):
    """The commands of the README, no code path: the copy of the sealed label folder (step 21), the block that puts a
    sealed file back, the release. The store is then the sealed one again, with its modes."""
    w, gate, copy = route, lt.gate_of(route), route.base / "copy"
    copy.mkdir()
    blocks = (PROJECT / "README.md").read_text(encoding="utf-8").split("```")[1::2]  # the fenced blocks, never prose
    make, back = (next(b for b in blocks if text in b) for text in ("$COPY/xview3_tlabels", "chmod u+w"))

    def shell(block, **env):
        done = subprocess.run(["/bin/zsh", "-f", "-c", "\n".join(block.splitlines()[1:])], check=True, cwd=w.proj,
                              env={"COPY": str(copy), "PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True)
        assert done.stdout == done.stderr == ""
    assert lt.labels_t(w) == lt.tlabels(w, "seal-labels") == 0
    sealed = ps.tree(w.proj / "cache/xview3_tlabels")
    shell(make)
    name = lt.name_of(w, w.t[1])
    p = w.path(name)
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"x")
    p.chmod(0o444)
    assert calib(w, "gate-v") == 4 and w.phase2()["events"][-1]["files"] == [name]
    shell(back, F=name)
    assert ps.tree(w.proj / "cache/xview3_tlabels") == sealed
    ps.release_last(w)
    assert lt.tlabels(w, "item15-t") == 0 and intact(w) == gate
