"""The learned steps scls-t, detect-t and sdet-t of scripts/x_phase2.py (code round R5 of xview3_dev/PHASE2_PLAN.md,
P2-06), alone and inside verify, seal-t, stale-reason and rerun.

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 4, 7.1 to 7.4 and 7.6), the author decisions DEC21 items 1 and 2, DEC22
items 3, 4 and 15 (a) and DEC25. The world, its snapshots and the stand-in networks are those of
tests/test_x_phase2_script.py; what the passes compute is tested in tests/test_xp2infer.py and what verify finds in
tests/test_xphase2.py. CPU only; no test here imports torch or Ultralytics.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest

import test_x_phase1_script as p1
import test_x_phase2_script as ps
import x_cachelist
import x_phase2
import x_tcachelist as tcl
from _xstandin import run_child
from sarscreen import rule_v3, xdetect, xnet, xp1cache, xp2cache, xp2infer, xp2run, xphase2, xroot, xrun, xview3
from sarscreen.xtypes import SceneGeometry
from test_x_phase2_script import (GATE, GiB, INFER, SUPER, VERIFY, dw, dw_own, networks, power,  # noqa: F401
                                  refused, run, sealed, stopped, tree, worlds)

XP2INFER = "src/sarscreen/xp2infer.py"
KINDS = {cmd: tcl.GROUP_KINDS[group] for cmd, group in INFER.items()}
YOLO, SCLS = "x_yolo11s_best.pt", ("x_scls_800.pt", "x_scls_400.pt", "x_scls_half.pt")
#: the networks of each step in the order in which they are loaded: (weight file, input size)
LOADS = {"scls-t": [(SCLS[0], 800), (SCLS[1], 400), (SCLS[2], 800)], "detect-t": [(YOLO, 800), (YOLO, 896)],
         "sdet-t": [(YOLO, 896)]}
BATCHES = {"scls-t": 3, "detect-t": 2, "sdet-t": 2}  # network batches of one scene of the world (at most 4 units)


def unscored(w: ps.World) -> ps.World:
    """The world as d-cells left it: without the records, the files and the events of the three learned steps."""
    def fn(data):
        sec = data["phase2"]
        for cmd, group in INFER.items():
            for sid in sec.pop(group):
                for kind in KINDS[cmd]:
                    w.path(tcl.t_cache_path(sid, kind)).unlink()
        sec["events"] = [e for e in sec["events"] if e["kind"] != "mps_lock"]
    w.edit("public", fn)
    return w


@pytest.fixture
def uw(dw):  # noqa: F811
    return unscored(dw)


@pytest.fixture
def uw_own(dw_own):  # noqa: F811
    return unscored(dw_own)


def torch_stub(mp: pytest.MonkeyPatch, *, available: bool = True) -> list:
    """The driver on "mps" with a stand-in for the loaded torch; returns the calls of its MPS functions in order."""
    calls: list = []
    mp.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: calls.append("available") or available)),
        mps=SimpleNamespace(driver_allocated_memory=lambda: calls.append("memory") or 5 * GiB,
                            recommended_max_memory=lambda: 37 * GiB, empty_cache=lambda: calls.append("empty"))))
    mp.setattr(x_phase2, "DEVICE", "mps")
    return calls


def files_of(w: ps.World, cmd: str, k: int = 0) -> Dict[str, List[str]]:
    """{scene: the cache files of the step that are there}."""
    return {s: [n for n in (tcl.t_cache_path(s, kind, k) for kind in KINDS[cmd]) if w.path(n).exists()] for s in w.t}


def none_of(w: ps.World, cmd: str, *scenes: str) -> bool:
    """No record and no cache file of the step for these scenes."""
    done = w.phase2().get(INFER[cmd]) or {}
    return not any(s in done or files_of(w, cmd)[s] for s in scenes)


def locks(w: ps.World) -> list:
    return [(e["event"], e["step"]) for e in w.events("mps_lock")]


def load(w: ps.World, sid: str, kind: str, k: int = 0) -> tuple:
    return xrun.read_cache_npz(w.path(tcl.t_cache_path(sid, kind, k)))


def scene(w: ps.World, sid: str) -> tuple:
    """(VV, VH, geometry, unit mask) of a T scene without the driver."""
    gate = xroot.synthetic_gate(w.root)
    files = xview3.locate_scene(w.root, "public", sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    geom = xview3.scene_geometry(infos["vv"], sid, "public")
    dec = xview3.decode_scene(files, infos, gate=gate, **xp2cache.T_DECODE_KWARGS)
    return dec.vv, dec.vh, geom, xp1cache.scene_validity(dec, geom).unit_mask


def by_hand(w: ps.World, sid: str) -> Dict[str, tuple]:
    """{kind: (arrays, {pass: (raw list, windows that ran)})} of a scene: the logit of every unit window by window, the
    detector passes by direct calls of the library on new stand-ins."""
    vv, vh, geom, um = scene(w, sid)
    nets = ps.Networks()

    def detector(size):
        return nets.detector(w.path(f"weights/{YOLO}"), sha256=p1._sha256(w.path(f"weights/{YOLO}")), device="cpu",
                             input_size=size, runs_root=w.base)

    grids = {}
    for name, number in (("CLS800", 1.0), ("CLS400", 2.0), ("CLS800_HALF", 3.0)):
        grids[name] = np.full((geom.R, geom.C), -np.inf)
        for r, c in zip(*np.nonzero(um)):
            core = xdetect.network_window(vv, vh, 800 * r, 800 * c, 800)
            grids[name][r, c] = core[None].mean(axis=(1, 2, 3))[0] / 100 + number
    out = {"scls": (grids, {})}
    for kind, margin in (("det800", 0), ("det896", 48)):
        raw = xp2infer.detect_scene(vv, vh, geom, um, detector(800 + 2 * margin), margin=margin)
        own = xp2infer.merge(raw)
        out[kind] = ({"unit": own.cell, "box": own.box, "conf": own.conf}, {kind: (raw, int(um.sum()))})
    arrays, passes = {}, {}
    for f in (2, 4):
        raw = xp2infer.sdet_scene(vv, vh, geom, um, detector(896), f)
        arrays |= {f"DET{f}": xp2infer.sdet_grid(raw, um, f), f"tile_{f}": raw.cell, f"box_{f}": raw.box,
                   f"conf_{f}": raw.conf}
        passes[f"tile_{f}"] = (raw, 1)  # the 2 x 2 cells of a scene of the world lie in one tile
    out["sdet"] = (arrays, passes)
    return out


# ------------------------------------------------------------------ the three steps


def test_every_step_writes_the_caches_of_direct_calls(uw, monkeypatch):
    """P2-06: each network loaded once (the detector once per input size, DEC25 item 3 (g)) on MPS, with both watermarks
    set before (DEC21 item 2), under the lock and the network guard; per scene the caches of the group, one record, one
    memory reading after the last batch and one empty_cache; the Ultralytics variables only for the steps that use it
    (DEC25 item 3 (l)). Lock and guard are held at the load and at every batch."""
    w, want = uw, {s: by_hand(uw, s) for s in uw.t}
    units = {s: int(scene(w, s)[3].sum()) for s in w.t}
    assert units == dict(zip(w.t, (4, 4, 3)))  # one cell of the last scene is no unit
    hashes = {f: p1._sha256(w.path(f"weights/{f}")) for f in (*SCLS, YOLO)}
    old = tree(w.proj / "cache")
    for i, cmd in enumerate(INFER):
        calls, nets = torch_stub(monkeypatch), networks(monkeypatch)
        monkeypatch.setattr(x_phase2, "DEVICE", "mps")
        for name in (*xp2run.MPS_LIMITS, *ps.YOLO_VARIABLES):
            monkeypatch.setenv(name, "unset")
        nets.before = lambda what, x: calls.append("batch")
        assert run(w, cmd) == 0
        assert [(m["file"], m["size"]) for m in nets.made] == LOADS[cmd]
        for m in nets.made:
            assert m["device"] == "mps" and m["held"] == (True, True)
            assert [m[k] for k in xp2run.MPS_LIMITS] == ["1.0", "1.0"]
            assert (m["YOLO_OFFLINE"], m["YOLO_AUTOINSTALL"]) == (
                ("unset", "unset") if cmd == "scls-t" else ("true", "false"))
            assert cmd == "scls-t" or m["runs_root"] == xnet.runs_root()
        assert {(r[3], *r[5:]) for r in nets.runs} == {("mps", True, True)} and len(nets.runs) == 3 * BATCHES[cmd]
        assert calls == ["available"] + 3 * [*BATCHES[cmd] * ["batch"], "memory", "empty"]
        assert locks(w)[2 * i:] == [("acquire", cmd), ("release", cmd)] and not os.path.lexists(xnet.DEFAULT_MPS_LOCK)
        recs = w.phase2()[INFER[cmd]]
        assert set(recs) == set(w.t)
        for s, rec in recs.items():
            ps.check_fields(rec)
            assert rec["kind"] == f"{INFER[cmd]}_scene" and (rec["scene"], rec["generation"]) == (s, 0)
            assert rec["weights"] == {f: hashes[f] for f, _ in LOADS[cmd]} and rec["units"] == units[s]
            assert rec["mps"] == {"device": "mps", "driver_allocated_bytes": 5 * GiB,
                                  "recommended_max_bytes": 37 * GiB, **xp2run.MPS_LIMITS}
            assert list(rec["caches"]) == list(KINDS[cmd]) and set(rec["disk"]["pre_write"]) == set(KINDS[cmd])
            grids, passes = {}, {}
            for kind in KINDS[cmd]:
                arrays, meta = load(w, s, kind)
                name = tcl.t_cache_path(s, kind)
                assert rec["caches"][kind] == {"path": name, "sha256": p1._sha256(w.path(name))}
                assert set(arrays) == set(want[s][kind][0])
                assert all(a.dtype == want[s][kind][0][n].dtype and np.array_equal(a, want[s][kind][0][n])
                           for n, a in arrays.items()), (s, kind)
                assert meta["weights"] == rec["weights"]
                assert meta["units_sha256"] == xp2infer.units_sha256(s, load(w, s, "validity")[0]["unit_mask"])
                assert meta["provenance"]["modules"] == xrun.module_hashes(xp2run.INFER_PRODUCERS)
                grids |= {n: [float(a[np.isfinite(a)].min()), float(a.max())] for n, a in arrays.items()
                          if n in xp2infer.GRIDS[kind]}
                for name, (raw, n) in want[s][kind][1].items():
                    each = [int((raw.cell == c).sum()) for c in set(raw.cell.tolist())]
                    passes[name] = {"windows": n, "windows_empty": n - len(each),
                                    "windows_at_max_det": sum(x == 300 for x in each), "detections": sum(each),
                                    "owned": len(xp2infer.merge(raw).conf),
                                    "max_conf": float(max(raw.conf)) if each else None}
            assert rec["grids"] == grids and rec["passes"] == passes
    now = tree(w.proj / "cache")
    assert old.items() <= now.items() and len(now) == len(old) + 3 * 4
    seen = [p for r in w.phase2()["det_t"].values() for p in r["passes"].values()]
    assert any(p["windows_empty"] for p in seen) and any(p["windows_at_max_det"] for p in seen)
    assert any(p["owned"] < p["detections"] for p in seen)


def test_the_default_networks_are_those_of_xnet(uw, monkeypatch):
    """Without the hooks of the tests the driver calls xnet.load_scls_weights and xnet.XDetector, with arguments that
    the real signatures take."""
    nets = networks(monkeypatch)

    def bound(real, stand_in):
        signature = inspect.signature(real)

        def call(*args, **kwargs):
            signature.bind(*args, **kwargs)
            return stand_in(*args, **kwargs)
        return call
    monkeypatch.setattr(xnet, "load_scls_weights", bound(xnet.load_scls_weights, nets.weights))
    monkeypatch.setattr(xnet, "XDetector", bound(xnet.XDetector, nets.detector))
    monkeypatch.setattr(x_phase2, "WEIGHTS_LOADER", None)
    monkeypatch.setattr(x_phase2, "DETECTOR_FACTORY", None)
    assert [run(uw, cmd) for cmd in INFER] == [0, 0, 0]
    assert [(m["file"], m["size"]) for m in nets.made] == [x for cmd in INFER for x in LOADS[cmd]]


@pytest.mark.parametrize("cmd", INFER)
def test_a_second_run_loads_nothing(dw, monkeypatch, capsys, cmd):  # noqa: F811
    """Scenes with a record are skipped: no lock, no network, no event."""
    nets, before = networks(monkeypatch), dw.phase2()
    monkeypatch.setattr(x_phase2, "COND_RUN", power(battery=True))
    assert run(dw, cmd) == 0 and nets.made == [] and dw.phase2() == before
    assert f"{cmd} done for 3 of 3 T scenes (generation 0)" in capsys.readouterr().out


def test_the_planes_are_released_before_the_s_cls_models_run(uw, monkeypatch):
    """Two float32 planes of a real scene are about 6 GB; the models read the compressed cores alone."""
    real, refs, nets = xp2infer.scene_cores, [], networks(monkeypatch)

    def cores(vv, vh, *a):
        refs.extend([weakref.ref(vv), weakref.ref(vh)])
        return real(vv, vh, *a)
    monkeypatch.setattr(xp2infer, "scene_cores", cores)
    alive = []
    nets.before = lambda what, x: alive.append(sum(r() is not None for r in refs))
    assert run(uw, "scls-t") == 0 and alive == [0] * 9 and len(refs) == 6


def test_sdet_t_keeps_the_raw_tile_lists():
    """Rule section 4: the cache holds what the detector gave, the ownership merge belongs to the scores. In the worlds
    every tile holds its whole scene, so here a bright patch lies across the border of two tiles of f = 2."""
    geom = SceneGeometry("t_1", rule_v3.T_SPLIT, 1600, 2400, (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32631)
    um, planes = np.ones((2, 3), bool), [np.full((1600, 2400), -30, np.float32) for _ in range(2)]
    for plane in planes:
        plane[790:810, 1580:1620] = 20
    net = SimpleNamespace(predict=lambda images: [ps.Networks()._detections(a) for a in images])
    arrays, passes = x_phase2._sdet(planes, geom, um, {"sdet": net})
    for f in (2, 4):
        raw = xp2infer.sdet_scene(*planes, geom, um, net, f)
        got = [arrays["sdet"][f"{k}_{f}"] for k in ("tile", "box", "conf")]
        assert all(np.array_equal(a, b) for a, b in zip(got, (raw.cell, raw.box, raw.conf), strict=True))
        assert passes[f"tile_{f}"]["detections"] == len(raw.conf) > 0
    assert [passes[f"tile_{f}"]["windows"] for f in (2, 4)] == [2, 1]
    assert set(arrays["sdet"]["tile_2"]) == {0, 1} and passes["tile_2"]["owned"] == passes["tile_2"]["detections"] / 2


def test_sdet_t_scores_every_confidence():
    """Rule section 4: the S-DET score of a unit is its largest confidence, however low. No filter at c_F1 comes before
    the scores: one bright pixel of the tile at f = 2 and one of the tile at f = 4 give about 0.06."""
    geom = SceneGeometry("t_1", rule_v3.T_SPLIT, 1600, 1600, (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32631)
    um, planes = np.ones((2, 2), bool), [np.full((1600, 1600), -30, np.float32) for _ in range(2)]
    for plane in planes:
        plane[100:102, 104:106] = plane[1200:1204, 408:412] = 20
    net = SimpleNamespace(predict=lambda images: [ps.Networks()._detections(a) for a in images])
    arrays, _ = x_phase2._sdet(planes, geom, um, {"sdet": net})
    p = np.float64(np.float32(0.0011 + 1 / 17))
    for f, unit in ((2, (0, 0)), (4, (1, 0))):
        got = arrays["sdet"][f"DET{f}"]
        assert np.array_equal(got, xp2infer.sdet_grid(xp2infer.sdet_scene(*planes, geom, um, net, f), um, f))
        assert got[unit] == np.log(p) - np.log1p(-p)


@pytest.mark.parametrize("cmd", INFER)
def test_a_scene_without_a_unit_gives_empty_results(uw, monkeypatch, cmd):
    real, nets = x_phase2._decode_checked, networks(monkeypatch)

    def no_unit(ctx, sid):
        dec, geom, validity, *rest = real(ctx, sid)
        return dec, geom, replace(validity, unit_mask=np.zeros_like(validity.unit_mask)), *rest
    monkeypatch.setattr(x_phase2, "_decode_checked", no_unit)
    assert run(uw, cmd) == 0 and nets.runs == []
    nothing = {"windows": 0, "windows_empty": 0, "windows_at_max_det": 0, "detections": 0, "owned": 0, "max_conf": None}
    for s, rec in uw.phase2()[INFER[cmd]].items():
        assert rec["units"] == 0 and set(rec["grids"].values()) <= {None}
        assert set(rec["grids"]) == {g for k in KINDS[cmd] for g in xp2infer.GRIDS[k]}
        assert list(rec["passes"]) == {"scls-t": [], "detect-t": ["det800", "det896"],
                                       "sdet-t": ["tile_2", "tile_4"]}[cmd]
        assert all(p == nothing for p in rec["passes"].values())
        for kind in KINDS[cmd]:
            arrays = load(uw, s, kind)[0]
            assert all(np.isneginf(arrays[g]).all() for g in xp2infer.GRIDS[kind])
            assert all(len(arrays[n]) == 0 for n in xp2infer.LISTS[kind])


# ------------------------------------------------------------------ refusals and stops before the first scene


def no_pass_t(w, mp):
    w.edit("public", lambda data: data["phase2"]["pass_t"].pop(w.t[1]))
    return f"1 T scene(s) have no pass_t record of generation 0 ({w.t[1]}): run x_phase2.py pass-t to its end first"


def other_validity(w, mp):
    p = w.path(tcl.t_cache_path(w.t[2], "validity"))
    p.write_bytes(p.read_bytes() + b"\0")
    return (f"{tcl.t_cache_path(w.t[2], 'validity')} is not the file of the pass_t record: if pass-t --scene {w.t[2]} "
            f"--supersede was interrupted, give that command again first; otherwise run x_phase2.py verify")


def no_geometry(w, mp):
    w.path(tcl.t_cache_path(w.t[0], "geometry")).unlink()
    return f"{tcl.t_cache_path(w.t[0], 'geometry')} is not the file of the pass_t record"


def on_battery(w, mp):
    mp.setattr(x_phase2, "COND_RUN", power(battery=True))
    return "run conditions of B9 not met"


def lock_there(w, mp):
    """A folder that a killed run left looks like one that another job holds: it is never waited for or removed."""
    import time
    os.mkdir(xnet.DEFAULT_MPS_LOCK)
    mp.setattr(time, "sleep", lambda s: pytest.fail("the step waits for the lock"))
    return ("the MPS lock is held by another job (not waiting; the lock is left as it is): its folder is there, so "
            "another job holds it or a killed run left it; the author decides about the folder")


def no_lock_parent(w, mp):
    os.rmdir(os.path.dirname(xnet.DEFAULT_MPS_LOCK))
    return "the folder of the MPS lock does not exist (not created here)"


def no_sets(w, mp):
    w.edit("public", lambda data: data["phase2"].pop("t_sets"))
    return "run x_phase2.py sets first"


def no_check(w, mp):
    w.edit("public", lambda data: data["phase2"]["events"].pop(0))
    return "run x_phase2.py check first"


@pytest.mark.parametrize("cmd", INFER)
@pytest.mark.parametrize("case", [no_pass_t, other_validity, no_geometry, on_battery, lock_there, no_lock_parent,
                                  no_sets, no_check], ids=lambda f: f.__name__)
def test_a_step_is_refused_before_a_network_is_loaded(uw, monkeypatch, capsys, case, cmd):
    """Exit 2 with nothing written, no lock event included, and no network loaded; a lock folder stays."""
    nets = networks(monkeypatch)
    text = case(uw, monkeypatch)
    refused(uw, capsys, text, cmd)
    assert nets.made == [] and os.path.lexists(xnet.DEFAULT_MPS_LOCK) is (case is lock_there)
    assert ("the author decides" in text) is (case is lock_there)


def test_a_missing_lock_parent_names_no_other_job(uw, monkeypatch, capsys):
    no_lock_parent(uw, monkeypatch)
    assert run(uw, "scls-t") == 2 and "the author decides" not in capsys.readouterr().err


@pytest.mark.parametrize("cmd", INFER)
def test_without_mps_no_scene_is_computed(uw, monkeypatch, capsys, cmd):
    """The detector library would fall back to the CPU without a word (rule section 7.3)."""
    nets = networks(monkeypatch)
    torch_stub(monkeypatch, available=False)
    assert run(uw, cmd) == 2 and "MPS is not available" in capsys.readouterr().err
    assert len(nets.made) == len(LOADS[cmd]) and nets.runs == [] and none_of(uw, cmd, *uw.t)
    assert [e["kind"] for e in uw.phase2()["events"]][-2:] == ["mps_lock", "mps_lock"] and not uw.events("stop")
    assert not os.path.lexists(xnet.DEFAULT_MPS_LOCK)


def weight_file(w, cmd):
    p = w.path(f"weights/{LOADS[cmd][-1][0]}")
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"\0")


def c1_lost(w, cmd):
    w.edit("validation", lambda data: data["phase1"].pop("c1"))


@pytest.mark.parametrize("cmd", INFER)
@pytest.mark.parametrize("damage, reason", [(weight_file, "phase1_caches_changed"), (c1_lost, "c1_in_force")])
def test_the_stops_of_the_writers_hold_for_the_learned_steps(uw, monkeypatch, cmd, damage, reason):
    nets = networks(monkeypatch)
    damage(uw, cmd)
    stopped(uw, reason, cmd)
    assert nets.made == []


@pytest.mark.parametrize("cmd", INFER)
def test_a_network_is_loaded_with_the_hash_that_phase_1_verified(uw, monkeypatch, capsys, cmd):
    """The loader compares the file with the record of phase 1, so a file exchanged after the check of S1 (13) is
    refused, not recorded under its own hash."""
    nets, mains = networks(monkeypatch), power()

    def exchanged(argv, **kw):  # the run conditions are read after that check
        if argv[-1] == "batt":
            weight_file(uw, cmd)
        return mains(argv, **kw)
    monkeypatch.setattr(x_phase2, "COND_RUN", exchanged)
    assert run(uw, cmd) == 2 and "has another SHA-256" in capsys.readouterr().err
    assert nets.runs == [] and none_of(uw, cmd, *uw.t)


@pytest.mark.parametrize("cmd", INFER)
def test_a_full_disk_pauses_before_the_lock(uw, monkeypatch, cmd):
    """A11: 63 GiB must stay free after the planned 64 MiB of every scene to do."""
    nets, plan = networks(monkeypatch), 3 * x_phase2.INFER_SCENE_PLANNED
    assert x_phase2.INFER_SCENE_PLANNED == 64 << 20
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * GiB + plan - 1)
    assert run(uw, cmd) == 3 and nets.made == [] and uw.events("mps_lock") == []
    assert uw.phase2()["events"][-1]["kind"] == "disk_pause" and xp2run.Phase2Log().open_holds() == []
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * GiB + plan)
    assert run(uw, cmd) == 0
    assert uw.phase2()[INFER[cmd]][uw.t[0]]["disk"]["start"]["planned_bytes"] == plan


@pytest.mark.parametrize("tag, other", [("800", "half"), ("400", "800"), ("half", "800")])
def test_a_model_of_another_tag_is_an_error_before_the_first_scene(uw, monkeypatch, capsys, tag, other):
    """Two S-CLS files with each other's names would give the half-split scores to the screen CLS800."""
    nets = networks(monkeypatch)

    def weights(path, **kw):
        got = nets.weights(path, **kw)
        return replace(got, tag=other) if got.tag == tag else got
    monkeypatch.setattr(x_phase2, "WEIGHTS_LOADER", weights)
    assert run(uw, "scls-t") == 3 and f"x_scls_{tag}.pt holds the model {other!r}" in capsys.readouterr().err
    rec = uw.phase2()["events"][-1]
    assert (rec["kind"], rec["error_type"]) == ("internal_error", "RuntimeError") and "at" not in rec
    assert nets.runs == [] and none_of(uw, "scls-t", *uw.t) and xp2run.Phase2Log().open_holds() == []


# ------------------------------------------------------------------ what goes wrong in a scene


@pytest.mark.parametrize("cmd, damage", [("scls-t", ps.one_pixel), ("detect-t", ps.truncated),
                                         ("sdet-t", ps.folder_gone)])
def test_a_raster_that_changed_since_g0x_is_a_stop(uw_own, worlds, monkeypatch, cmd, damage):  # noqa: F811
    """The scenes before it are done; of this one nothing is written; a re-stream and the same command end it."""
    w, nets = uw_own, networks(monkeypatch)
    first, sid = w.t[:2]
    saved = {p: p.read_bytes() for p in w.folder(sid).rglob("*") if p.is_file()}
    damage(w, sid)
    assert run(w, cmd) == 4
    stop = w.phase2()["events"][-1]
    assert (stop["kind"], stop["reason"], stop["scene"]) == ("stop", "raster_counts", sid)
    assert stop["at"] == {"scene": sid, "step": cmd} and f"check --rasters --scene {sid}" in stop["message"]
    assert len(nets.runs) == BATCHES[cmd] and list(w.phase2()[INFER[cmd]]) == [first] and none_of(w, cmd, *w.t[1:])
    assert xp2run.Phase2Log().open_holds()[-1]["scene"] == sid
    for p, data in saved.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    ps.release_last(w)
    assert run(w, cmd) == 0
    same = [tcl.t_cache_path(s, k) for s in w.t for k in KINDS[cmd]]
    assert [p1._sha256(w.path(n)) for n in same] == [p1._sha256(worlds["done"].path(n)) for n in same]


@pytest.mark.parametrize("cmd", INFER)
def test_a_bad_output_is_a_stop_with_its_scene(uw, monkeypatch, cmd):
    """DEC21 item 1 and DEC25 item 3 (h): a logit, box or confidence that is not finite is a stop the first time."""
    nets, sid = networks(monkeypatch), uw.t[1]

    def bad(what, x):
        nets.shift = np.nan if len(nets.runs) == 2 * BATCHES[cmd] else 0.0  # the last batch of the second scene
    nets.before = bad
    assert run(uw, cmd) == 4
    stop = uw.phase2()["events"][-1]
    assert (stop["kind"], stop["reason"], stop["scene"], stop["at"]) == (
        "stop", "network_output", sid, {"scene": sid, "step": cmd})
    assert "not finite" in stop["message"] and len(nets.runs) == 2 * BATCHES[cmd]
    assert list(uw.phase2()[INFER[cmd]]) == uw.t[:1] and none_of(uw, cmd, *uw.t[1:])
    assert [h["reason"] for h in xp2run.Phase2Log().open_holds()] == ["network_output"]
    assert locks(uw)[-1] == ("release", cmd) and not os.path.lexists(xnet.DEFAULT_MPS_LOCK)


def cut_nms(nets):
    logging.getLogger("ultralytics").warning("WARNING NMS time limit 2.800s exceeded")


def ctrl_c(nets):
    raise KeyboardInterrupt


@pytest.mark.parametrize("cmd, fault, kind", [("detect-t", cut_nms, "internal_error"),
                                              ("sdet-t", cut_nms, "internal_error"),
                                              ("scls-t", ctrl_c, "interrupted"), ("detect-t", ctrl_c, "interrupted")])
def test_a_scene_that_breaks_off_leaves_nothing_and_the_same_command_ends_it(
        uw, worlds, monkeypatch, cmd, fault, kind):  # noqa: F811
    """DEC25 item 2: exit 3, no hold, a record that names the scene; all kinds of a scene are computed before the first
    file (the fault is in the last pass of the second scene)."""
    nets, sid = networks(monkeypatch), uw.t[1]
    nets.before = lambda what, x: fault(nets) if len(nets.runs) == 2 * BATCHES[cmd] else None
    assert run(uw, cmd) == 3
    rec = uw.phase2()["events"][-1]
    assert rec["kind"] == kind and rec["at"] == {"scene": sid, "step": cmd} and rec["step"] == cmd
    assert kind == "interrupted" or "NMS" in rec["message"]
    assert list(uw.phase2()[INFER[cmd]]) == uw.t[:1] and none_of(uw, cmd, *uw.t[1:])
    assert xp2run.Phase2Log().open_holds() == [] and not os.path.lexists(xnet.DEFAULT_MPS_LOCK)
    again = networks(monkeypatch)
    assert run(uw, cmd) == 0 and len(again.runs) == 2 * BATCHES[cmd]
    assert ps.records_of(uw, INFER[cmd]).keys() == ps.records_of(worlds["done"], INFER[cmd]).keys()
    assert ps.cache_files(uw).items() <= ps.cache_files(worlds["done"]).items()


def test_an_end_between_scenes_names_no_scene(uw, monkeypatch):
    """``at`` is taken away when the record of a scene is written."""
    monkeypatch.setattr(xp2run.Phase2Log, "write_summary", lambda *a: (_ for _ in ()).throw(OSError("no summary")))
    assert run(uw, "scls-t") == 3
    rec = uw.phase2()["events"][-1]
    assert rec["kind"] == "internal_error" and "at" not in rec and len(uw.phase2()["scls_t"]) == 3


def interrupt_after_first_write(mp: pytest.MonkeyPatch) -> None:
    """Ctrl-C between the first cache file of a scene and its record."""
    real = xrun.write_cache_npz

    def broken(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt
    mp.setattr(xrun, "write_cache_npz", broken)


@pytest.mark.parametrize("cmd", INFER)
def test_a_file_without_a_record_stays_when_the_result_is_the_same(uw, worlds, monkeypatch, cmd):  # noqa: F811
    with monkeypatch.context() as m:
        interrupt_after_first_write(m)
        assert run(uw, cmd) == 3
    (left,), (stat,) = files_of(uw, cmd)[uw.t[0]], [uw.path(n).stat() for n in files_of(uw, cmd)[uw.t[0]]]
    assert uw.phase2()["events"][-1]["kind"] == "interrupted" and INFER[cmd] not in uw.phase2()
    assert run(uw, cmd) == 0 and uw.path(left).stat().st_mtime_ns == stat.st_mtime_ns
    assert ps.cache_files(uw).items() <= ps.cache_files(worlds["done"]).items()


@pytest.mark.parametrize("other", ["numbers", "gate"])
@pytest.mark.parametrize("cmd", INFER)
def test_a_file_without_a_record_that_differs_needs_the_recompute_mode(uw, monkeypatch, capsys, cmd, other):
    """DEC25: MPS results are not equal bit for bit, and a new gate report stands in every file. Before the seal the
    logged recompute mode makes the scene again, without another gate report, since the scene has no record."""
    with monkeypatch.context() as m:
        interrupt_after_first_write(m)
        assert run(uw, cmd) == 3
    nets, sid = networks(monkeypatch), uw.t[0]
    if other == "gate":
        ps.add_gate(uw)
    else:
        nets.shift = 1e-3
    (left,) = files_of(uw, cmd)[sid]
    old = p1._sha256(uw.path(left))
    capsys.readouterr()
    assert run(uw, cmd) == 2
    err = capsys.readouterr().err
    assert "is written once" in err
    assert "give the command again with --scene ID --supersede --reason TEXT --fix REF" in err
    assert p1._sha256(uw.path(left)) == old and INFER[cmd] not in uw.phase2()
    assert run(uw, cmd, "--scene", sid, *SUPER) == 0 and list(uw.phase2()[INFER[cmd]]) == [sid]
    (ev,) = uw.events("supersede")
    assert (ev["file"], ev["old_sha256"], ev["scene"]) == (left, old, sid)
    assert run(uw, cmd) == 0 and set(uw.phase2()[INFER[cmd]]) == set(uw.t)


def test_code_that_changes_while_a_step_runs_gets_no_advice_to_supersede(uw, monkeypatch, capsys):
    ps.own_code(uw)
    nets = networks(monkeypatch)
    nets.before = lambda what, x: len(nets.runs) == 1 and ps.change(uw, XP2INFER)
    assert run(uw, "sdet-t") == 2
    err = capsys.readouterr().err
    assert f"{XP2INFER} changed while this step ran" in err and "--supersede" not in err
    assert none_of(uw, "sdet-t", *uw.t)


# ------------------------------------------------------------------ one scene again, verify, seal, stale reasons


def test_one_scene_again_in_each_step_leaves_the_other_caches_valid(dw, monkeypatch, capsys):  # noqa: F811
    """A7 before the seal. After pass-t --supersede with the same units the learned caches stay valid too. A recompute
    that was interrupted between two files is ended by the same command."""
    w, sid = dw, dw.t[1]
    before = ps.cache_files(w)
    refused(w, capsys, "the gate report is unchanged since its scls_t record", "scls-t", "--scene", sid, *SUPER)
    refused(w, capsys, f"--scene {w.d[0]} is not a scene of sdet-t", "sdet-t", "--scene", w.d[0], *SUPER)
    ps.add_gate(w)
    for cmd in INFER:
        nets = networks(monkeypatch)
        nets.shift = 1e-3  # a second result of the networks
        if cmd == "detect-t":
            with monkeypatch.context() as m:
                interrupt_after_first_write(m)
                assert run(w, cmd, "--scene", sid, *SUPER) == 3
            assert files_of(w, cmd)[sid] == [tcl.t_cache_path(sid, "det800")]
        assert run(w, cmd, "--scene", sid, *SUPER) == 0
        assert [r["key"] for r in w.phase2()["reruns"]][-1] == [INFER[cmd], sid]
    now = ps.cache_files(w)
    changed = {n for n in now if now[n] != before[n]}
    assert set(now) == set(before) and changed == {tcl.t_cache_path(sid, k) for k in xp2infer.INFER_KINDS}
    assert ps.pass_t(w, "--scene", w.t[0], *SUPER) == 0
    assert run(w, *VERIFY) == 0, capsys.readouterr()


@pytest.mark.parametrize("cmd", INFER)
def test_a_recompute_that_stops_keeps_the_old_caches(dw, monkeypatch, cmd):  # noqa: F811
    """The old files go to the Trash only when the whole scene is computed: until then the record names files that are
    there."""
    ps.add_gate(dw)
    before, nets = ps.cache_files(dw), networks(monkeypatch)

    def bad(what, x):
        nets.shift = np.nan if len(nets.runs) == BATCHES[cmd] else 0.0
    nets.before = bad
    assert run(dw, cmd, "--scene", dw.t[1], *SUPER) == 4
    assert ps.cache_files(dw) == before and not dw.events("supersede")


@pytest.mark.parametrize("cmd", INFER)
@pytest.mark.parametrize("mode", ["plain", "interrupted", "recompute"])
def test_a_command_that_ended_before_the_lock_was_taken_is_not_done_again(uw, monkeypatch, capsys, mode, cmd):
    """Two equal commands overlap: the first ends, or is interrupted in its second scene, between the checks of the
    second and its lock, with other numbers. The second is refused before it loads a network or moves a file."""
    w, argv, text = uw, (cmd,), f"another x_phase2.py command has written {INFER[cmd]} records"
    if mode == "recompute":
        assert run(w, cmd) == 0
        ps.add_gate(w)
        argv, text = (cmd, "--scene", w.t[1], *SUPER), f"the gate report is unchanged since its {INFER[cmd]} record"
    real, second, after_first = xnet.mps_session, networks(monkeypatch), {}

    def session(*a, **kw):
        if not after_first:
            with monkeypatch.context() as m:
                m.setattr(xnet, "mps_session", real)
                first = networks(m)
                first.shift = 1e-3
                if mode == "interrupted":
                    first.before = lambda what, x: ctrl_c(first) if len(first.runs) > BATCHES[cmd] else None
                assert run(w, *argv) == (3 if mode == "interrupted" else 0)
            after_first.update(ps.cache_files(w))
        return real(*a, **kw)
    monkeypatch.setattr(xnet, "mps_session", session)
    capsys.readouterr()
    code, recs = run(w, *argv), w.phase2()[INFER[cmd]]
    assert len(recs) == (1 if mode == "interrupted" else 3)
    assert all(p1._sha256(w.path(c["path"])) == c["sha256"] for rec in recs.values() for c in rec["caches"].values())
    assert second.made == [] and ps.cache_files(w) == after_first and code == 2
    assert text in capsys.readouterr().err and (mode == "recompute" or run(w, *argv) == 0)


def forge(w: ps.World, sid: str, kind: str, fn) -> None:
    """``fn`` applied to the arrays and metadata of a learned cache; the file and the SHA-256 in its record agree."""
    arrays, meta = load(w, sid, kind)
    arrays = {k: a.copy() for k, a in arrays.items()}
    fn(arrays, meta)
    name, group = tcl.t_cache_path(sid, kind), next(g for g, kinds in tcl.GROUP_KINDS.items() if kind in kinds)
    w.path(name).write_bytes(xrun.npz_bytes(arrays, meta))
    w.edit("public", lambda data: data["phase2"][group][sid]["caches"][kind].__setitem__(
        "sha256", p1._sha256(w.path(name))))


def another_unit(arrays, meta):
    """The units of another mask with the same count: one cell gained, one lost."""
    um = np.isfinite(arrays["CLS800"]) if "CLS800" in arrays else np.array([[True, True], [False, True]])
    um = um[::-1]
    assert um.sum() == 3
    meta["units_sha256"] = xp2infer.units_sha256(meta["scene_id"], um)
    for k, a in arrays.items():
        if k.startswith("CLS"):
            arrays[k] = a[::-1].copy()


def score_off_the_units(arrays, meta):
    arrays["CLS400"][~np.isfinite(arrays["CLS400"])] = 0.5


def score_lost(arrays, meta):
    arrays["CLS800_HALF"][0, 0] = -np.inf


def centre_outside(arrays, meta):
    arrays["box"][0] += 2000


def other_order(arrays, meta):
    for k in ("unit", "box", "conf"):
        arrays[k] = arrays[k][::-1].copy()


def other_det2(arrays, meta):
    arrays["DET2"][0, 0] += 1e-9


def other_sha(arrays, meta):
    meta["weights"][YOLO] = "0" * 64


def other_weights(arrays, meta):
    meta["weights"] = {"x_scls_800.pt": "0" * 64}


@pytest.mark.parametrize("kind, fn, text", [
    ("scls", another_unit, "scls.npz: units_sha256 is not that of the validity cache"),
    ("det896", another_unit, "det896.npz: units_sha256 is not that of the validity cache"),
    ("scls", score_off_the_units, "scls.npz: CLS400 is not finite at the units"),
    ("scls", score_lost, "scls.npz: CLS800_HALF is not finite at the units"),
    ("det800", centre_outside, "det800.npz: a box centre outside the core of its window"),
    ("det896", other_order, "det896.npz: the windows are not in row-major order"),
    ("sdet", other_det2, "sdet.npz, f = 2: DET2 differs from its recomputation"),
    ("det896", other_sha, "det896.npz: the weight files are not those of the det_t record"),
    ("scls", other_weights, "weights")], ids=lambda v: getattr(v, "__name__", None))
def test_verify_finds_a_damaged_learned_cache(dw, capsys, kind, fn, text):  # noqa: F811
    """At stage t-scores; stage t-pass does not read it."""
    forge(dw, dw.t[2], kind, fn)
    assert run(dw, "verify", "--stage", "t-pass") == 0
    assert run(dw, *VERIFY) == 4
    (rec,) = [e for e in dw.events("t_verification") if not e["ok"]]
    assert any(text in p and dw.t[2] in p for p in rec["problems"]), rec["problems"]
    assert "cache_hashes" not in rec and dw.events("stop")[-1]["reason"] == "verification_failed"


def test_t_scores_needs_every_learned_record_and_t_pass_none(uw, monkeypatch, capsys):
    """DEC25 item 3 (e): the checks of the learned caches run at the final stage, and only that stage can be sealed. The
    hint on names that the list does not hold belongs to that stage: at t-pass the score caches are no strays."""
    w = uw
    assert run(w, "verify", "--stage", "t-pass") == 0
    refused(w, capsys, f"9 scene record(s) of generation 0 are missing (scls_t {w.t[0]}; ", *VERIFY)
    assert run(w, "scls-t") == 0
    refused(w, capsys, "6 scene record(s) of generation 0 are missing", *VERIFY)
    assert [run(w, "detect-t"), run(w, "sdet-t")] == [0, 0]
    assert run(w, *VERIFY) == 0
    capsys.readouterr()
    assert run(w, "verify", "--stage", "t-pass") == 0 and "seal-t will refuse" not in capsys.readouterr().out
    refused(w, capsys, "run x_phase2.py verify --stage t-scores first", "seal-t")
    assert run(w, *VERIFY) == 0 and run(w, "seal-t") == 0
    rec = w.events("t_read_only")[-1]
    assert {tcl.t_cache_path(s, k) for s in w.t for k in xp2infer.INFER_KINDS} <= set(rec["files"])
    assert rec["producer_hashes"] == xrun.module_hashes(xp2run.INFER_PRODUCERS)


def test_a_change_of_the_learned_code_makes_only_the_learned_kinds_stale(dw, monkeypatch, capsys):  # noqa: F811
    """A7: xp2infer.py made the four learned kinds and nothing else."""
    w, four = dw, [x for k in xp2infer.INFER_KINDS for x in ("--kind", k)]
    ps.own_code(w)
    ps.change(w, XP2INFER)
    why = ("--reason", "a comment", "--fix", "deviations:31")
    assert run(w, "verify", "--stage", "t-pass") == 0
    assert run(w, *VERIFY) == 4
    rec = w.events("t_verification")[-1]
    assert rec["problems"] and all(XP2INFER in p for p in rec["problems"])
    ps.release_last(w)
    refused(w, capsys, "no cache of the kinds ['geometry', 'landmask'] is stale", "stale-reason", "--kind", "geometry",
            "--kind", "landmask", *why)
    assert run(w, "stale-reason", *four, *why) == 0
    (ev,) = w.events("stale_reason")
    assert ev["module"] == XP2INFER and ev["entries"][0]["kinds"] == list(xp2infer.INFER_KINDS)
    assert run(w, *VERIFY) == 0, capsys.readouterr()


# ------------------------------------------------------------------ the re-run after the seal


def test_a_rerun_makes_the_learned_caches_again_and_goes_on_after_a_break(sealed, monkeypatch, capsys):  # noqa: F811
    """DEC22 item 4 and DEC25 item 1: a fix of xp2infer.py after the seal. The power and the lock are asked before the
    first write; a break in scls-t is ended by the same command; the sealed generation stays as it is."""
    w = sealed
    fix = ps.fixed(w, XP2INFER)
    approved = ps.at(monkeypatch, 3)
    ps.at(monkeypatch, 4)
    argv = ps.rerun_argv(w, approved, "other", fix)
    old = tree(w.path(tcl.t_root_rel(0)), w.path(tcl.dcells_root_rel(0)))
    for case in (on_battery, lock_there):
        with monkeypatch.context() as m:
            refused(w, capsys, case(w, m), *argv)
    os.rmdir(xnet.DEFAULT_MPS_LOCK)
    start = len(w.events("mps_lock"))
    nets = networks(monkeypatch)
    nets.before = lambda what, x: ctrl_c(nets) if len(nets.runs) == 4 else None
    assert run(w, *argv) == 3
    rec = w.phase2()["events"][-1]
    assert (rec["kind"], rec["step"], rec["at"]) == ("interrupted", "rerun", {"scene": w.t[1], "step": "scls-t"})
    assert len(w.phase2()["pass_t_gen1"]) == 3 and len(w.phase2()["d_cells_gen1"]) == 2 and not w.events("t_rerun")
    assert list(w.phase2()["scls_t_gen1"]) == w.t[:1]
    nets = networks(monkeypatch)
    assert run(w, *argv) == 0, capsys.readouterr()
    assert len(nets.runs) == 2 * BATCHES["scls-t"] + 3 * BATCHES["detect-t"] + 3 * BATCHES["sdet-t"]
    assert locks(w)[start:] == [(e, s) for s in ("scls-t", *INFER) for e in ("acquire", "release")]
    (ev,) = w.events("t_rerun")
    assert ev["changed_modules"] == [XP2INFER] and [f["name"] for f in ev["files"]] == ps.listed_files(w, 1)
    for group in INFER.values():
        for r in w.phase2()[f"{group}_gen1"].values():
            ps.check_fields(r, "rerun")
            assert r["generation"] == 1 and r["rerun"]["fix"] == fix
    for s in w.t:
        for kind in xp2infer.INFER_KINDS:
            (a, _), (b, meta) = load(w, s, kind), load(w, s, kind, 1)
            assert all(np.array_equal(a[k], b[k]) for k in a) and meta["provenance"]["modules"] == xrun.module_hashes(
                xp2run.INFER_PRODUCERS)
    assert tree(w.path(tcl.t_root_rel(0)), w.path(tcl.dcells_root_rel(0))) == old
    assert run(w, *VERIFY) == 0 and w.events("t_verification")[-1]["generation"] == 1
    assert run(w, "seal-t") == 0


def test_a_file_without_a_record_in_a_rerun_needs_a_new_approval(sealed, monkeypatch, capsys):  # noqa: F811
    """S2 row 2 of the sheet: there is no recompute mode in a re-run, so the next generation is opened."""
    w = sealed
    fix = ps.fixed(w, XP2INFER)
    approved = ps.at(monkeypatch, 3)
    ps.at(monkeypatch, 4)
    argv = ps.rerun_argv(w, approved, "other", fix)
    with monkeypatch.context() as m:
        real = xrun.write_cache_npz

        def broken(path, *a, **k):
            out = real(path, *a, **k)
            if str(path).endswith("sdet.npz"):
                raise KeyboardInterrupt
            return out
        m.setattr(xrun, "write_cache_npz", broken)
        assert run(w, *argv) == 3
    networks(monkeypatch).shift = 1e-3
    capsys.readouterr()
    assert run(w, *argv) == 2
    err = capsys.readouterr().err
    assert "is written once" in err and "give rerun again with a new --approved" in err and "--supersede" not in err
    approved = ps.at(monkeypatch, 5)
    ps.at(monkeypatch, 6)
    assert run(w, *ps.rerun_argv(w, approved, "other", fix)) == 0, capsys.readouterr()
    (ev,) = w.events("t_rerun")
    assert ev["generation"] == 2 and ev["abandoned"] == [1]


@pytest.mark.parametrize("damage", [os.unlink, lambda p: p.write_bytes(p.read_bytes() + b"\0")],
                         ids=["gone", "changed"])
def test_a_damaged_pass_t_file_in_a_rerun_needs_a_new_approval(sealed, monkeypatch, capsys, damage):  # noqa: F811
    """The re-run compares the files of its own generation with its pass_t records, and names the way that leads on: the
    recompute mode is closed after the seal, and verify looks at the sealed generation."""
    w = sealed
    fix = ps.fixed(w, XP2INFER)
    approved = ps.at(monkeypatch, 3)
    ps.at(monkeypatch, 4)
    argv = ps.rerun_argv(w, approved, "other", fix)
    nets = networks(monkeypatch)
    nets.before = lambda what, x: ctrl_c(nets)
    assert run(w, *argv) == 3
    nets = networks(monkeypatch)
    name = tcl.t_cache_path(w.t[1], "validity", 1)
    damage(w.path(name))
    capsys.readouterr()
    assert run(w, *argv) == 2 and nets.made == []
    err = capsys.readouterr().err
    assert f"{name} is not the file of the pass_t record" in err and "give rerun again with a new --approved" in err
    assert "--supersede" not in err and "x_phase2.py verify" not in err
    approved = ps.at(monkeypatch, 5)
    ps.at(monkeypatch, 6)
    assert run(w, *ps.rerun_argv(w, approved, "other", fix)) == 0, capsys.readouterr()
    assert w.events("t_rerun")[-1]["generation"] == 2 and run(w, *VERIFY) == 0 and run(w, "seal-t") == 0


# ------------------------------------------------------------------ the module


def test_the_driver_loads_no_network_library_and_runs_on_mps():
    """In a child interpreter: the device is MPS (rule section 7.3), the hooks of the tests are empty, and importing the
    driver loads neither torch nor Ultralytics, so the watermarks and the offline state are set before both."""
    code = (f"import sys; sys.path[:0] = {[str(ps.PROJECT / 'src'), str(ps.PROJECT / 'scripts')]!r}; "
            "import x_phase2 as x; print(x.DEVICE, x.DETECTOR_FACTORY, x.WEIGHTS_LOADER, x.COND_RUN, "
            "sorted({'torch', 'torchvision', 'ultralytics'} & set(sys.modules)))")
    out = run_child(["-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "mps None None None []", out.stderr


def test_the_steps_name_the_kinds_networks_and_margins_of_the_library():
    """One table: the groups and record kinds of the log, the weight files of every kind of the group, the sizes."""
    assert list(x_phase2.INFER_STEPS) == list(INFER) and set(x_phase2.INFER_STEPS) <= set(x_phase2.RUNNERS)
    for cmd, (group, kind, nets, _) in x_phase2.INFER_STEPS.items():
        assert group == INFER[cmd] and kind == f"{group}_scene" in xrun.R5_RECORD_KINDS
        assert x_phase2.GROUPS[group][0] == KINDS[cmd]
        assert all({f for f, _ in nets.values()} == set(xp2infer.WEIGHTS[k]) for k in KINDS[cmd])
        assert [(f, size) for f, size in nets.values()] == [
            (f, None if cmd == "scls-t" else size) for f, size in LOADS[cmd]]
    assert {f"weights/{f}" for k in xp2infer.INFER_KINDS for f in xp2infer.WEIGHTS[k]} <= set(
        x_cachelist.required_files(["d_1", "d_2"], ["d_2"]))
    assert list(x_phase2.GROUPS) == [g for g, kinds in tcl.GROUP_KINDS.items() if kinds]
    assert rule_v3.ROW1_MARGIN == 0 and rule_v3.WINDOW_MARGIN == 48 and GATE == "gate_report_sha256"
    assert set(xphase2._KINDS) == set(tcl.STAGE_KINDS[tcl.SEAL_STAGE])
