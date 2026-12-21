"""Tests of scripts/x_tcachelist.py, the T cache names and the T seal re-hash (code round R4a, DEC22 items 4, 7, 12;
code round R5: the four learned kinds and their three record groups in the final stage).

Synthetic only: a small fake project in a temporary folder with T and D fine-cell cache files of a few bytes, and a
phase2 section built here the way the writers of scripts/x_phase2.py build it (INTERFACES.md sections 20.6 and
20.7: a passing t_verification at stage t-scores with its cache_hashes block, then a t_read_only that names it). No
xView3 file, list, log or cache is used; the real project folder is refused by the rail of x_cachelist.
"""

from __future__ import annotations

import ast
import os
import stat
from pathlib import Path

import pytest

import x_cachelist
import x_holds
import x_tcachelist as tc
from _xstandin import run_child
from sarscreen import rule_v3

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
GATE = "a" * 64
V_UTC, R_UTC = "2026-12-20T12:00:00Z", "2026-12-20T12:05:00Z"
T, D = ["t1", "t2"], ["d1"]
#: the learned kinds of R5 with the record group of each (written out here, not read from the module)
LEARNED = (("scls_t", "scls"), ("det_t", "det800"), ("det_t", "det896"), ("sdet_t", "sdet"))
LEARNED_GROUPS = ("scls_t", "det_t", "sdet_t")
R4_LIST_ID = "x_tcachelist 1 (code round R4, rule version 4.0)"


# ------------------------------------------------------------------ the synthetic sealed world


def _resolve(section, key):
    node = section
    for part in key.split(".")[1:]:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _block(proj: Path, sec: dict, args: dict) -> dict:
    files, folders, records = {}, {}, {}
    for e in tc.t_entries(args):
        if e.form == "file":
            files[e.path] = x_cachelist.sha256_file(proj.joinpath(*e.path.split("/")))
        elif e.form == "folder":
            n, sha = x_cachelist.folder_digest(proj.joinpath(*e.path.split("/")))
            folders[e.path] = {"n_files": n, "sha256": sha}
        else:
            records[e.key] = x_cachelist.record_sha256(_resolve(sec, e.key))
    return {"list_id": tc.T_LIST_ID, "args": args, "files": files, "folders": folders, "records": records}


def _set_modes(top: Path, file_mode: int, dir_mode: int) -> None:
    for dirpath, dirnames, filenames in os.walk(top, topdown=False):
        for n in filenames:
            os.chmod(os.path.join(dirpath, n), file_mode)
        os.chmod(dirpath, dir_mode)


@pytest.fixture
def world(tmp_path):
    """build(t, d, k, stage, seal, read_only) -> (project, phase2 section); write bits are given back at the end."""
    made = []

    def build(t=tuple(T), d=tuple(D), k=0, *, stage="t-scores", seal=True, read_only=True):
        proj = tmp_path / f"proj{len(made)}"
        made.append(proj)
        for s in t:
            for kind in tc.STAGE_KINDS[tc.SEAL_STAGE]:
                p = proj.joinpath(*tc.t_cache_path(s, kind, k).split("/"))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f"{s} {kind} {k}".encode())
        for s in d:
            for kind in tc.D_CELL_KINDS:
                p = proj.joinpath(*tc.d_cells_path(s, kind, k).split("/"))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f"{s} {kind} {k}".encode())
        sec = {"rule_version": "4.0", "events": [],
               "t_sets": {"kind": "t_sets", "T_order": list(t), "D": list(d)},
               "locations": {"kind": "locations", "n_locations": len(t) + len(d)}}
        for s in t:
            sec.setdefault(tc.gen_key("pass_t", k), {})[s] = {"kind": "pass_t_scene", "scene": s, "generation": k}
            sec.setdefault(tc.gen_key("t_item8_completion", k), {})[s] = {"kind": "t_item8_completion", "scene": s,
                                                                          "passed": True}
        for s in d:
            sec.setdefault(tc.gen_key("d_cells", k), {})[s] = {"kind": "d_cells_scene", "scene": s, "generation": k}
        for group in LEARNED_GROUPS:
            sec[tc.gen_key(group, k)] = {s: {"kind": f"{group}_scene", "scene": s, "generation": k} for s in t}
        for g in range(1, k + 1):
            sec["events"].append({"kind": "t_rerun", "utc": f"2026-12-20T11:0{g}:00Z", "generation": g,
                                  "previous": g - 1, "trigger": "gate_v", "fix": "deviations:31"})
        args = {"t_order": list(t), "d_order": list(d), "generation": k}
        block = _block(proj, sec, args)
        sec["events"].append({"kind": "t_verification", "utc": V_UTC, "rule_version": "4.0", "stage": stage,
                              "ok": True, "n_files": len(block["files"]), "n_files_ok": len(block["files"]),
                              "n_problems": 0, "problems": [], "generation": k, "gate_report_sha256": GATE,
                              "cache_hashes": block})
        vi = len(sec["events"]) - 1
        if seal:
            sec["events"].append({
                "kind": "t_read_only", "utc": R_UTC, "rule_version": "4.0", "tool": "x_phase2.py seal-t",
                "verification": {"index": vi, "utc": V_UTC, "gate_report_sha256": GATE}, "generation": k,
                "files": {n: {"sha256": h, "mode_before": "0644", "mode_after": "0444"}
                          for n, h in block["files"].items()},
                "deviations_last_entry": 30, "gate_report_sha256": GATE})
        if read_only:
            for base in (tc.t_root_rel(k), tc.dcells_root_rel(k)):
                _set_modes(proj.joinpath(*base.split("/")), 0o444, 0o555)
        return proj, sec

    yield build
    for proj in made:
        if proj.exists():
            _set_modes(proj, 0o644, 0o755)


def _problems(proj, sec, t=tuple(T), d=tuple(D), **kw):
    return tc.t_seal_problems(proj, sec, t_order=list(t), d_order=list(d), **kw)


def _writable(path: Path):
    """Give ``path`` (a file or folder) its owner write bit for an edit, and return a function that clears it."""
    mode = stat.S_IMODE(os.lstat(path).st_mode)
    os.chmod(path, mode | stat.S_IWUSR)
    return lambda: os.chmod(path, mode)


# ------------------------------------------------------------------ names, roots and generations


def test_names_constants_and_the_seal_stage():
    assert (tc.T_CACHE_ROOT, tc.DCELLS_ROOT, tc.TLABEL_ROOT, tc.RESULTS_ROOT) == (
        "cache/xview3_t", "cache/xview3_dcells", "cache/xview3_tlabels", "results/xview3")
    assert tc.GENERATION_BASES == (tc.T_CACHE_ROOT, tc.DCELLS_ROOT)
    assert tc.PHASE2_LOG == rule_v3.G0X_LOG["T"] == x_holds.G0X_LOG_REL["public"] and tc.PHASE2_SECTION == "phase2"
    assert tc.SEAL_STAGE == "t-scores" and tc.T_STAGES == ("t-pass", "t-scores") and tc.SEAL_STAGE in tc.T_STAGES
    assert tc.T_LIST_ID == "x_tcachelist 2 (code round R5, rule version 4.0)" and tc.ROUND == "R5"
    assert tc.T_LIST_ID not in (x_cachelist.LIST_ID, R4_LIST_ID)
    assert tc.T_ARGS_FIELDS == ("t_order", "d_order", "generation")
    assert tc.T_SCENE_KINDS == ("geometry", "validity", "landmask", "official", "groups", "bmax", "cfar_cells",
                                "cfar_cells_400", "cfar_cells_160", "sea")
    assert tc.D_CELL_KINDS == ("cfar_cells_400", "cfar_cells_160") and set(tc.D_CELL_KINDS) < set(tc.T_SCENE_KINDS)
    assert tc.GLOBAL_RECORDS == ("t_sets", "locations")
    assert (tc.VERIFICATION_KIND, tc.READ_ONLY_KIND, tc.RERUN_KIND) == ("t_verification", "t_read_only", "t_rerun")
    assert tc.FIX_KINDS == ("stale_reason", "deviations")
    for name in (tc.T_CACHE_ROOT, tc.DCELLS_ROOT, tc.TLABEL_ROOT, tc.RESULTS_ROOT):
        assert not name.startswith(x_cachelist.CACHE_ROOT + "/") and name != x_cachelist.CACHE_ROOT


def test_the_stages_the_record_groups_and_the_kinds_of_each():
    """Code round R5 (DEC22 item 7, DEC25 item 3 (e)): the final stage t-scores holds the ten pass-t kinds and the four
    learned kinds of each T scene and the records of their three groups, appended after those of R4; t-pass stays the
    list of R4. The kinds of a stage follow the order of its record groups; the D fine cells are no T kinds."""
    r4 = ("pass_t", "t_item8_completion", "d_cells")
    assert tc.T_INFER_KINDS == tuple(kind for _, kind in LEARNED) and not set(tc.T_INFER_KINDS) & set(tc.T_SCENE_KINDS)
    assert tc.RECORD_GROUPS == r4 + LEARNED_GROUPS
    assert dict(tc.GROUP_KINDS) == {"pass_t": tc.T_SCENE_KINDS, "t_item8_completion": (), "d_cells": tc.D_CELL_KINDS,
                                    "scls_t": ("scls",), "det_t": ("det800", "det896"), "sdet_t": ("sdet",)}
    assert dict(tc.STAGE_GROUPS) == {"t-pass": r4, "t-scores": r4 + LEARNED_GROUPS}
    assert tuple(tc.STAGE_GROUPS) == tuple(tc.STAGE_KINDS) == tc.T_STAGES
    assert dict(tc.STAGE_KINDS) == {"t-pass": tc.T_SCENE_KINDS, "t-scores": tc.T_SCENE_KINDS + tc.T_INFER_KINDS}
    assert [len(tc.STAGE_KINDS[stage]) for stage in tc.T_STAGES] == [10, 14]
    for mapping in (tc.GROUP_KINDS, tc.STAGE_GROUPS, tc.STAGE_KINDS):
        with pytest.raises(TypeError):
            mapping["t-x"] = ()  # read-only mapping


def test_generation_names():
    assert tc.gen_rel(tc.T_CACHE_ROOT, 0) == tc.t_root_rel() == tc.t_root_rel(0) == "cache/xview3_t"
    assert tc.gen_rel(tc.T_CACHE_ROOT, 1) == tc.t_root_rel(1) == "cache/xview3_t_gen1"
    assert tc.dcells_root_rel(0) == "cache/xview3_dcells" and tc.dcells_root_rel(12) == "cache/xview3_dcells_gen12"
    assert tc.gen_key("pass_t", 0) == "pass_t" and tc.gen_key("pass_t", 3) == "pass_t_gen3"
    assert tc.gen_key("d_cells", 2) == "d_cells_gen2" and tc.gen_key("t_item8_completion") == "t_item8_completion"
    assert tc.t_cache_path("t1", "sea") == "cache/xview3_t/t1/sea.npz"
    assert tc.t_cache_path("t1", "geometry", 2) == "cache/xview3_t_gen2/t1/geometry.npz"
    assert tc.d_cells_path("d1", "cfar_cells_160", 1) == "cache/xview3_dcells_gen1/d1/cfar_cells_160.npz"
    assert tc.record_key("pass_t", 1, "t1") == "phase2.pass_t_gen1.t1"
    assert tc.record_key("d_cells", 0, "d1") == "phase2.d_cells.d1"
    for group, kind in LEARNED:
        assert tc.t_cache_path("t1", kind) == f"cache/xview3_t/t1/{kind}.npz"
        assert tc.t_cache_path("t1", kind, 2) == f"cache/xview3_t_gen2/t1/{kind}.npz"
        assert tc.gen_key(group) == group and tc.record_key(group, 3, "t1") == f"phase2.{group}_gen3.t1"
    for bad in (True, False, 1.0, "1", None):
        with pytest.raises(TypeError):
            tc.t_root_rel(bad)
    for bad in (-1, -7):
        with pytest.raises(ValueError):
            tc.gen_key("pass_t", bad)
    for call in (lambda: tc.gen_rel(tc.TLABEL_ROOT, 1), lambda: tc.gen_rel(tc.RESULTS_ROOT, 0),
                 lambda: tc.gen_rel("cache/xview3", 1), lambda: tc.gen_key("t_sets", 0),
                 lambda: tc.gen_key("locations", 1), lambda: tc.t_cache_path("t1", "labels"),
                 lambda: tc.t_cache_path("t1", "det"), lambda: tc.d_cells_path("d1", "scls"),
                 lambda: tc.gen_key("scls", 0),
                 lambda: tc.d_cells_path("d1", "sea"), lambda: tc.t_cache_path("../x", "sea"),
                 lambda: tc.t_cache_path("t1/x", "sea"), lambda: tc.record_key("pass_t", 0, "a.b")):
        with pytest.raises(ValueError):
            call()


def test_t_entries_names_every_cache_folder_and_record_in_order():
    args = {"t_order": ["t2", "t1"], "d_order": ["d1"], "generation": 1}
    e = tc.t_entries(args)
    files = [x.path for x in e if x.form == "file"]
    kinds = tc.T_SCENE_KINDS + tuple(kind for _, kind in LEARNED)
    assert files == ([f"cache/xview3_t_gen1/t2/{k}.npz" for k in kinds]
                     + [f"cache/xview3_t_gen1/t1/{k}.npz" for k in kinds]
                     + ["cache/xview3_dcells_gen1/d1/cfar_cells_400.npz", "cache/xview3_dcells_gen1/d1/cfar_cells_160.npz"])
    assert [x.path for x in e if x.form == "folder"] == ["cache/xview3_t_gen1", "cache/xview3_dcells_gen1"]
    assert [x.key for x in e if x.form == "log_key"] == [
        "phase2.t_sets", "phase2.locations", "phase2.pass_t_gen1.t2", "phase2.pass_t_gen1.t1",
        "phase2.t_item8_completion_gen1.t2", "phase2.t_item8_completion_gen1.t1", "phase2.d_cells_gen1.d1",
        "phase2.scls_t_gen1.t2", "phase2.scls_t_gen1.t1", "phase2.det_t_gen1.t2", "phase2.det_t_gen1.t1",
        "phase2.sdet_t_gen1.t2", "phase2.sdet_t_gen1.t1"]
    assert [x.form for x in e] == ["file"] * len(files) + ["folder"] * 2 + ["log_key"] * 13
    assert all(isinstance(x, x_cachelist.CacheEntry) and x.stage == "t-scores" and x.round == "R5" for x in e)
    assert all(x.path == tc.PHASE2_LOG for x in e if x.form == "log_key")
    assert {(x.scene, x.kind) for x in e if x.form == "file"} >= {("t2", "sea"), ("d1", "cfar_cells_160")}
    learned = {*LEARNED_GROUPS, *(kind for _, kind in LEARNED)}  # no learned cache and no record of one at t-pass
    assert tc.t_entries(args, stage="t-pass") == tuple(x._replace(stage="t-pass") for x in e if x.kind not in learned)
    g0 = tc.t_entries({"t_order": ["t1"], "d_order": ["d1"], "generation": 0})
    assert g0[0].path == "cache/xview3_t/t1/geometry.npz" and g0[-1].key == "phase2.sdet_t.t1"


@pytest.mark.parametrize("args, err", [
    ({"t_order": ["t1"], "d_order": ["d1"]}, ValueError),
    ({"t_order": ["t1"], "d_order": ["d1"], "generation": 0, "d2": []}, ValueError),
    ({"t_order": "t1", "d_order": ["d1"], "generation": 0}, TypeError),
    ({"t_order": ["t1"], "d_order": "d1", "generation": 0}, TypeError),
    ({"t_order": [], "d_order": ["d1"], "generation": 0}, ValueError),
    ({"t_order": ["t1"], "d_order": [], "generation": 0}, ValueError),
    ({"t_order": ["t1", "t1"], "d_order": ["d1"], "generation": 0}, ValueError),
    ({"t_order": ["t1", "d1"], "d_order": ["d1"], "generation": 0}, ValueError),
    ({"t_order": ["t 1"], "d_order": ["d1"], "generation": 0}, ValueError),
    ({"t_order": [1], "d_order": ["d1"], "generation": 0}, TypeError),
    ({"t_order": ["t1"], "d_order": ["d1"], "generation": True}, TypeError),
    ({"t_order": ["t1"], "d_order": ["d1"], "generation": -1}, ValueError),
    (["t1"], TypeError)])
def test_t_entries_refuses_list_arguments_out_of_form(args, err):
    with pytest.raises(err):
        tc.t_entries(args)


def test_t_entries_refuses_an_unknown_stage():
    with pytest.raises(ValueError):
        tc.t_entries({"t_order": ["t1"], "d_order": ["d1"], "generation": 0}, stage="all")


# ------------------------------------------------------------------ readers


def test_latest_readers_pick_the_last_event_of_their_kind():
    ev = [{"kind": "t_verification", "stage": "t-pass", "n": 0}, {"kind": "t_read_only", "n": 1},
          {"kind": "t_verification", "stage": "t-scores", "n": 2}, {"kind": "stop", "n": 3}, "junk",
          {"kind": "t_verification", "stage": "t-pass", "ok": False, "n": 5}, {"kind": "t_read_only", "n": 6}]
    sec = {"events": ev}
    assert tc.latest_t_verification(sec) == (5, ev[5])
    assert tc.latest_t_verification(sec, stage="t-scores") == (2, ev[2])
    assert tc.latest_t_verification(sec, "t-pass") == (5, ev[5]) and tc.latest_t_verification(sec, "all") is None
    assert tc.latest_t_read_only(sec) == (6, ev[6])
    got = tc.latest_t_read_only(sec)[1]
    got["n"] = 99
    assert ev[6]["n"] == 6  # a copy
    for bad in (None, [], "x", {}, {"events": None}, {"events": "abc"}, {"events": {"0": ev[0]}}, {"events": []}):
        assert tc.latest_t_verification(bad) is None and tc.latest_t_read_only(bad) is None


def test_phase2_open_holds_are_the_unreleased_stops():
    ev = [{"kind": "stop"}, {"kind": "stop"}, {"kind": "release", "stop_index": 0}, {"kind": "release",
                                                                                     "stop_index": 3},
          {"kind": "stop"}, {"kind": "release", "stop_index": True}]
    assert tc.phase2_open_holds({"events": ev}) == [1, 4]
    assert tc.phase2_open_holds(None) == [] and tc.phase2_open_holds({}) == []


# ------------------------------------------------------------------ the seal check


def test_a_complete_seal_has_no_problem(world):
    proj, sec = world()
    assert _problems(proj, sec) == [] and _problems(proj, sec, rehash=False) == []
    proj1, sec1 = world(k=1)
    assert _problems(proj1, sec1) == []
    proj2, sec2 = world(t=("t3",), d=("d1", "d2"), k=2)
    assert _problems(proj2, sec2, t=("t3",), d=("d1", "d2")) == []


@pytest.mark.parametrize("group, kind", LEARNED)
@pytest.mark.parametrize("k", [0, 1])
def test_the_seal_covers_each_learned_cache_and_its_record(world, tmp_path, group, kind, k):
    """Code round R5: each of the four learned caches of a T scene and the record of its group belong to the T seal,
    so the label tool and the guard (which ask t_seal_problems) refuse without them."""
    proj, sec = world(k=k)
    rel, key = f"{tc.t_root_rel(k)}/t2/{kind}.npz", tc.record_key(group, k, "t2")
    undo = _writable(proj / rel)
    (proj / rel).write_bytes(b"other scores")
    undo()
    assert _problems(proj, sec) == [f"2 listed T cache(s) differ from the sealed verification (first: {rel})"]
    folder = _writable((proj / rel).parent)
    os.rename(proj / rel, tmp_path / "moved.npz")
    folder()
    assert f"1 listed T cache(s) missing or not regular files (first: {rel})" in _problems(proj, sec)

    proj, sec = world(k=k)
    sec[tc.gen_key(group, k)]["t2"]["units"] = 4
    assert _problems(proj, sec) == [f"1 listed T cache(s) differ from the sealed verification (first: {key})"]
    del sec[tc.gen_key(group, k)]["t2"]
    assert _problems(proj, sec) == [f"1 listed T cache(s) missing or not regular files (first: {key})"]

    proj, sec = world(k=k)
    del _v(sec)["cache_hashes"]["files"][rel], _ro(sec)["files"][rel], _v(sec)["cache_hashes"]["records"][key]
    got = _problems(proj, sec)
    assert len(got) == 1 and f"2 listed cache(s) without a hash in cache_hashes (first: {rel})" in got[0], got


def test_no_seal_is_its_own_problem(world):
    proj, sec = world(seal=False)
    assert _problems(proj, sec) == [tc.NO_SEAL] == [
        "no t_read_only record in the phase2 section (x_phase2.py verify --stage t-scores, then seal-t)"]
    for bad in (None, {}, {"events": []}, {"events": "x"}, []):
        assert _problems(proj, bad) == [tc.NO_SEAL]


def _ro(sec):
    return next(e for e in reversed(sec["events"]) if e["kind"] == "t_read_only")


def _v(sec):
    return next(e for e in reversed(sec["events"]) if e["kind"] == "t_verification")


def _later(sec, rec):
    sec["events"].append(rec)


def _before_the_seal(sec, rec):
    """``rec`` between the verification and the seal that names it (the seal moves one place on)."""
    r = sec["events"].index(_ro(sec))
    assert sec["events"][r - 1] is _v(sec) and _ro(sec)["verification"]["index"] == r - 1
    sec["events"].insert(r, rec)


def _before_the_verification(sec, *recs):
    """``recs`` before the verification and its seal (the index of the verification in the seal moves with it)."""
    i = sec["events"].index(_v(sec))
    sec["events"][i:i] = list(recs)
    _ro(sec)["verification"]["index"] += len(recs)


def _generation_1(sec, *recs):
    """The verification and the seal name generation 1; ``recs`` come before them."""
    _v(sec)["cache_hashes"]["args"]["generation"] = _v(sec)["generation"] = _ro(sec)["generation"] = 1
    _before_the_verification(sec, *recs)


def _rerun(generation, utc="2026-12-20T11:00:00Z"):
    return {"kind": "t_rerun", "utc": utc, "generation": generation, "trigger": "gate_v", "fix": "deviations:31"}


INCOMPLETE = {
    "t_pass_stage": (lambda s: _v(s).__setitem__("stage", "t-pass"), "stage is 't-pass', not the seal stage 't-scores'"),
    "not_ok": (lambda s: _v(s).__setitem__("ok", False), "ok is not true"),
    "ok_is_1": (lambda s: _v(s).__setitem__("ok", 1), "ok is not true"),
    "problems": (lambda s: _v(s).__setitem__("n_problems", 1), "n_problems is not 0"),
    "problems_false": (lambda s: _v(s).__setitem__("n_problems", False), "n_problems is not 0"),
    "no_block": (lambda s: _v(s).pop("cache_hashes"), "no cache_hashes block"),
    "list_id": (lambda s: _v(s)["cache_hashes"].__setitem__("list_id", x_cachelist.LIST_ID),
                "cache_hashes names another cache list"),
    "list_id_of_r4": (lambda s: _v(s)["cache_hashes"].__setitem__("list_id", R4_LIST_ID),
                      "cache_hashes names another cache list"),
    "bad_args": (lambda s: _v(s)["cache_hashes"]["args"].__setitem__("d2", []), "the list arguments are not valid"),
    "t_missing": (lambda s: _v(s)["cache_hashes"]["args"].__setitem__("t_order", ["t1"]),
                  "args.t_order differs from the T order"),
    "t_order": (lambda s: _v(s)["cache_hashes"]["args"].__setitem__("t_order", ["t2", "t1"]),
                "args.t_order differs from the T order"),
    "d_order": (lambda s: _v(s)["cache_hashes"]["args"].__setitem__("d_order", ["d9"]),
                "args.d_order differs from the D order"),
    "ro_generation": (lambda s: _ro(s).__setitem__("generation", 1), "the generations of the verification"),
    "v_generation": (lambda s: _v(s).__setitem__("generation", True), "the generations of the verification"),
    "no_rerun": (lambda s: [_v(s)["cache_hashes"]["args"].__setitem__("generation", 1),
                            _v(s).__setitem__("generation", 1), _ro(s).__setitem__("generation", 1)],
                 "generation 1 has no earlier t_rerun record"),
    # the t-pass verification of the new generation is no t_rerun record, nor is the t_rerun of another generation
    "no_rerun_but_t_pass": (lambda s: _generation_1(s, {"kind": "t_verification", "utc": "2026-12-20T11:30:00Z",
                                                        "stage": "t-pass", "ok": True, "generation": 1}),
                            "generation 1 has no earlier t_rerun record"),
    "rerun_of_generation_2": (lambda s: _generation_1(s, _rerun(2)), "generation 1 has no earlier t_rerun record"),
    # a seal of a generation that a t_rerun has replaced (t_rerun of 1, then a new verification and seal of 0)
    "old_generation": (lambda s: _before_the_verification(s, _rerun(1)),
                       "generation 0 is replaced by the t_rerun at phase2 event 0"),
    "old_generation_1": (lambda s: _generation_1(s, _rerun(1), _rerun(2)),
                         "generation 1 is replaced by the t_rerun at phase2 event 1"),
    # the highest generation any t_rerun opened counts, not that of the last one
    "older_rerun_after_a_newer_one": (lambda s: _generation_1(s, _rerun(2), _rerun(1)),
                                      "generation 1 is replaced by the t_rerun at phase2 event 0"),
    "rerun_no_generation": (lambda s: _before_the_verification(s, _rerun(None)),
                            "the t_rerun record at phase2 event 0 names no generation 1 or more"),
    "rerun_generation_true": (lambda s: _generation_1(s, _rerun(1), _rerun(True)),
                              "the t_rerun record at phase2 event 1 names no generation 1 or more"),
    "rerun_generation_0": (lambda s: _before_the_verification(s, _rerun(0)),
                           "the t_rerun record at phase2 event 0 names no generation 1 or more"),
    "hash_missing": (lambda s: _v(s)["cache_hashes"]["files"].pop("cache/xview3_t/t2/sea.npz"),
                     "1 listed cache(s) without a hash in cache_hashes (first: cache/xview3_t/t2/sea.npz)"),
    "hash_extra": (lambda s: _v(s)["cache_hashes"]["records"].__setitem__("phase2.extra", "0" * 64),
                   "1 name(s) in cache_hashes that the list does not name (first: phase2.extra)"),
    "hash_form": (lambda s: _v(s)["cache_hashes"]["folders"]["cache/xview3_t"].__setitem__("n_files", -1),
                  "1 hash value(s) in cache_hashes not in the expected form (first: cache/xview3_t)"),
    "ro_files": (lambda s: _ro(s)["files"].pop("cache/xview3_t/t1/sea.npz"),
                 "the t_read_only record does not seal exactly the verified files"),
    "ro_sha": (lambda s: _ro(s)["files"]["cache/xview3_t/t1/sea.npz"].__setitem__("sha256", "0" * 64),
               "the t_read_only record does not seal exactly the verified files"),
    "ro_utc_ref": (lambda s: _ro(s)["verification"].__setitem__("utc", "2026-12-20T11:00:00Z"),
                   "the t_read_only record does not match phase2 event"),
    "ro_gate_ref": (lambda s: _ro(s)["verification"].__setitem__("gate_report_sha256", "b" * 64),
                    "the t_read_only record does not match phase2 event"),
    "v_after_ro": (lambda s: _ro(s).__setitem__("utc", "2026-12-20T11:59:59Z"),
                   "the seal has no time, or the verification is later than it (utc)"),
    "v_no_utc": (lambda s: [_v(s).pop("utc"), _ro(s)["verification"].pop("utc")],
                 "the verification record has no time (utc)"),
    "ro_no_utc": (lambda s: _ro(s).pop("utc"), "the seal has no time, or the verification is later than it (utc)"),
    "hold": (lambda s: _later(s, {"kind": "stop", "step": "check", "reason": "raster_counts"}),
             "1 open driver hold(s) in the phase2 section (first: phase2 event"),
    "supersede": (lambda s: _later(s, {"kind": "supersede", "utc": R_UTC}), "a supersede record follows it"),
    "stale_reason": (lambda s: _later(s, {"kind": "stale_reason", "utc": R_UTC}),
                     "a stale_reason record follows it"),
    "t_rerun": (lambda s: _later(s, {"kind": "t_rerun", "utc": R_UTC, "generation": 1}),
                "a t_rerun record follows it"),
    "t_verification": (lambda s: _later(s, {"kind": "t_verification", "utc": R_UTC, "stage": "t-pass"}),
                       "a t_verification record follows it"),
    # the same four between the verification and the seal: a seal over caches already stale or superseded
    "supersede_before_seal": (lambda s: _before_the_seal(s, {"kind": "supersede", "utc": V_UTC}),
                              "a supersede record follows it (phase2 event 1)"),
    "stale_reason_before_seal": (lambda s: _before_the_seal(s, {"kind": "stale_reason", "utc": V_UTC}),
                                 "a stale_reason record follows it (phase2 event 1)"),
    "t_rerun_before_seal": (lambda s: _before_the_seal(s, _rerun(1, V_UTC)),
                            "a t_rerun record follows it (phase2 event 1)"),
    "t_verification_before_seal": (lambda s: _before_the_seal(s, {"kind": "t_verification", "utc": V_UTC,
                                                                  "stage": "t-pass"}),
                                   "a t_verification record follows it (phase2 event 1)"),
    "rerun_late": (lambda s: s.__setitem__("reruns", [{"key": ["t_sets"], "utc": V_UTC}]),
                   "1 write-once record(s) re-run at or after it"),
    "rerun_no_utc": (lambda s: s.__setitem__("reruns", [{"key": ["t_sets"]}]),
                     "1 write-once record(s) re-run at or after it"),
    "rerun_empty_utc": (lambda s: s.__setitem__("reruns", [{"key": ["t_sets"], "utc": "2026-12-20T11:00:00Z"},
                                                           {"key": ["t_sets"], "utc": ""}]),
                        "1 write-once record(s) re-run at or after it"),
    "reruns_form": (lambda s: s.__setitem__("reruns", {"a": 1}), "the reruns of the phase2 section are not a list"),
}


@pytest.mark.parametrize("case", sorted(INCOMPLETE))
def test_an_incomplete_seal_is_one_problem_and_nothing_is_hashed(world, monkeypatch, case):
    proj, sec = world()
    change, want = INCOMPLETE[case]
    change(sec)

    def refuse(*a, **k):
        raise AssertionError("hashed although the seal is incomplete")

    monkeypatch.setattr(x_cachelist, "sha256_file", refuse)
    monkeypatch.setattr(x_cachelist, "folder_digest", refuse)
    monkeypatch.setattr(x_cachelist, "record_sha256", refuse)
    got = _problems(proj, sec)
    assert len(got) == 1 and got[0].startswith("the T seal (t_read_only at phase2 event ") and want in got[0], got
    assert " is incomplete: " in got[0]


def test_a_released_hold_and_earlier_events_do_not_spoil_the_seal(world):
    proj, sec = world()
    sec["events"][0:0] = [{"kind": "stale_reason", "utc": "2026-12-19T10:00:00Z"},
                          {"kind": "supersede", "utc": "2026-12-19T10:00:00Z"}]
    for e in sec["events"]:
        if e["kind"] == "t_read_only":
            e["verification"]["index"] += 2
    sec["events"].append({"kind": "stop", "step": "check"})
    sec["events"].append({"kind": "release", "stop_index": len(sec["events"]) - 1})
    sec["reruns"] = [{"key": ["t_sets"], "utc": "2026-12-20T11:59:59Z"}]
    sec["events"].append({"kind": "t_raster_check", "utc": "2026-12-21T09:00:00Z", "scenes": [], "all_ok": True})
    assert _problems(proj, sec) == []


def test_a_verification_and_its_seal_in_the_same_second_are_accepted(world):
    """The clock has one-second steps: a seal of the same second is not older than its verification."""
    proj, sec = world()
    _ro(sec)["utc"] = V_UTC
    assert _problems(proj, sec) == []


def test_the_newest_generation_seals_after_every_earlier_one(world):
    """Only the generation of the newest t_rerun counts: generation 2 holds after the t_rerun records of 1 and 2 (also
    when a generation was opened a second time), and no longer once a t_rerun of 3 comes before its verification."""
    proj, sec = world(k=2)
    _before_the_verification(sec, _rerun(2))
    assert _problems(proj, sec) == []
    _before_the_verification(sec, _rerun(3))
    got = _problems(proj, sec)
    assert len(got) == 1 and "generation 2 is replaced by the t_rerun at phase2 event 3" in got[0], got


def test_the_seal_names_an_earlier_verification_record(world):
    proj, sec = world()
    ro = _ro(sec)
    base = {"utc": V_UTC, "gate_report_sha256": GATE}
    for bad in (None, {}, "0", dict(base), dict(base, index="0"), dict(base, index=True), dict(base, index=-1),
                dict(base, index=99), dict(base, index=1)):
        ro["verification"] = bad
        got = _problems(proj, sec)
        assert len(got) == 1 and "names no earlier t_verification record" in got[0], (bad, got)
    sec["events"].append(dict(_v(sec)))  # a copy of the verification after the seal is no verification of it
    ro["verification"] = dict(base, index=len(sec["events"]) - 1)
    got = _problems(proj, sec)
    assert len(got) == 1 and "names no earlier t_verification record" in got[0], got
    sec["events"].pop()
    sec["events"].insert(0, {"kind": "t_raster_check", "utc": V_UTC})
    ro["verification"] = {"index": 0, "utc": V_UTC, "gate_report_sha256": GATE}
    got = _problems(proj, sec)
    assert len(got) == 1 and "names no earlier t_verification record" in got[0]


def test_more_than_five_reasons_are_counted(world):
    proj, sec = world()
    v = _v(sec)
    v.update(ok=False, n_problems=2, stage="t-pass")
    for kind in ("stop", "supersede", "stale_reason", "t_rerun"):
        _later(sec, {"kind": kind})
    got = _problems(proj, sec)
    assert len(got) == 1 and got[0].endswith(" (and 2 more)") and got[0].count("; ") == 4, got


def test_a_changed_missing_or_writable_cache_is_found_by_the_re_hash(world, tmp_path):
    proj, sec = world()
    f = proj / "cache/xview3_t/t2/bmax.npz"
    undo = _writable(f)
    f.write_bytes(b"other")
    undo()
    assert _problems(proj, sec) == ["2 listed T cache(s) differ from the sealed verification "
                                    "(first: cache/xview3_t/t2/bmax.npz)"]  # the file and the folder of T
    assert _problems(proj, sec, rehash=False) == []

    proj, sec = world()
    folder = proj / "cache/xview3_dcells/d1"
    undo = _writable(folder)
    os.rename(folder / "cfar_cells_400.npz", tmp_path / "moved_400.npz")
    undo()
    got = _problems(proj, sec)
    assert got == ["1 listed T cache(s) differ from the sealed verification (first: cache/xview3_dcells)",
                   "1 listed T cache(s) missing or not regular files (first: "
                   "cache/xview3_dcells/d1/cfar_cells_400.npz)"], got

    proj, sec = world()
    os.chmod(proj / "cache/xview3_t/t1/sea.npz", 0o644)  # the file and the T root folder that holds it
    assert _problems(proj, sec) == ["2 listed T cache(s) still writable although sealed at phase2 event 1 (first: "
                                    "cache/xview3_t/t1/sea.npz)"]

    proj, sec = world()
    os.chmod(proj / "cache/xview3_t/t2", 0o755)
    assert _problems(proj, sec) == ["1 listed T cache(s) still writable although sealed at phase2 event 1 (first: "
                                    "cache/xview3_t)"]

    proj, sec = world()
    os.chmod(proj / "cache/xview3_dcells", 0o755)
    assert _problems(proj, sec) == ["1 listed T cache(s) still writable although sealed at phase2 event 1 (first: "
                                    "cache/xview3_dcells)"]

    proj, sec = world(read_only=False)
    got = _problems(proj, sec)
    n = len(tc.STAGE_KINDS[tc.SEAL_STAGE]) * len(T) + len(tc.D_CELL_KINDS) * len(D) + 2  # and the two root folders
    assert len(got) == 1 and got[0].startswith(f"{n} listed T cache(s) still writable") and \
        got[0].endswith("(first: cache/xview3_t/t1/geometry.npz)"), got


def test_an_extra_file_a_link_or_a_changed_record_is_found(world, tmp_path):
    proj, sec = world()
    top = proj / "cache/xview3_t"
    undo = _writable(top)
    (top / "notes.txt").write_bytes(b"x")
    os.chmod(top / "notes.txt", 0o444)
    undo()
    assert _problems(proj, sec) == ["1 listed T cache(s) differ from the sealed verification (first: cache/xview3_t)"]
    undo = _writable(top)
    (top / ".DS_Store").write_bytes(b"finder")
    os.chmod(top / ".DS_Store", 0o644)
    os.rename(top / "notes.txt", tmp_path / "notes.txt")
    undo()
    assert _problems(proj, sec) == []  # .DS_Store is neither hashed nor a writable cache

    proj, sec = world()
    scene = proj / "cache/xview3_t/t1"
    undo = _writable(scene)
    os.rename(scene / "sea.npz", tmp_path / "sea.npz")
    os.symlink(tmp_path / "sea.npz", scene / "sea.npz")
    undo()
    got = _problems(proj, sec)
    assert got == ["2 listed T cache(s) missing or not regular files (first: cache/xview3_t/t1/sea.npz)"], got

    proj, sec = world()
    sec["pass_t"]["t2"]["cx3"] = True
    assert _problems(proj, sec) == ["1 listed T cache(s) differ from the sealed verification (first: "
                                    "phase2.pass_t.t2)"]
    del sec["pass_t"]["t2"]
    assert _problems(proj, sec) == ["1 listed T cache(s) missing or not regular files (first: phase2.pass_t.t2)"]
    proj, sec = world()
    sec["locations"] = {"kind": "locations", "n_locations": 9}
    sec["d_cells"] = {}
    assert _problems(proj, sec) == [
        "1 listed T cache(s) differ from the sealed verification (first: phase2.locations)",
        "1 listed T cache(s) missing or not regular files (first: phase2.d_cells.d1)"]


def test_the_rail_and_the_orders_come_first(world, monkeypatch):
    proj, sec = world()

    def refuse(*a, **k):
        raise AssertionError("a file-system call before the rail")

    got = []
    with monkeypatch.context() as m:  # only around the calls, so a failure is still reported
        for name in ("lstat", "stat", "open", "scandir"):
            m.setattr(os, name, refuse)
        for p in (x_cachelist.REAL_PROJECT, x_cachelist.REAL_PROJECT / "cache", str(x_cachelist.REAL_PROJECT).upper()):
            try:
                tc.t_seal_problems(p, sec, t_order=T, d_order=D)
                got.append("not refused")
            except x_cachelist.RealProjectRefused:
                got.append("refused")
            except BaseException as e:  # noqa: BLE001  (reported after the patches are undone)
                got.append(repr(e))
    assert got == ["refused"] * 3, got
    for t, d, err in ((["t1"] * 2, D, ValueError), ("t1", D, TypeError), (T, [], ValueError), (T, ["t1"], ValueError),
                      ([], D, ValueError), (T, ["d 1"], ValueError)):
        with pytest.raises(err):
            tc.t_seal_problems(proj, sec, t_order=t, d_order=d)
    with pytest.raises(ValueError):
        tc.t_seal_problems(proj, {}, t_order=T, d_order=["t2"])  # checked before the record is looked for
    assert tc.t_seal_problems(proj, sec, t_order=tuple(T), d_order=tuple(D)) == []  # a tuple is an order too
    for bad in (set(T), {"t1": 0, "t2": 1}, iter(T)):  # no order in these
        with pytest.raises(TypeError):
            tc.t_seal_problems(proj, sec, t_order=bad, d_order=D)


# ------------------------------------------------------------------ fix references (DEC22 item 12)


def test_fix_references_parse_and_postdate_the_seal():
    assert tc.parse_fix_ref("stale_reason:4") == ("stale_reason", 4)
    assert tc.parse_fix_ref("deviations:31") == ("deviations", 31)
    for bad in ("stale_reason:", "deviations:x", "deviation:31", "entry 31", "stale_reason:-1", " deviations:3",
                "deviations:3 ", "DEVIATIONS:3", ""):
        with pytest.raises(ValueError):
            tc.parse_fix_ref(bad)
    with pytest.raises(TypeError):
        tc.parse_fix_ref(31)
    text = "## 2026-12-15, entry 30\n\n**30. R4 design**\ntext **31. not at a line start\n**31. A fix chain\n" \
           " **32. indented\n**33.no space\n**34 no dot\n"
    assert tc.deviation_entry_numbers(text) == [30, 31, 33]
    ev = [{"kind": "stale_reason", "utc": "2026-12-20T12:00:00Z"}, {"kind": "stop", "utc": "2026-12-21T00:00:00Z"},
          {"kind": "stale_reason", "utc": "2026-12-21T09:00:00Z"}, {"kind": "stale_reason"},
          {"kind": "stale_reason", "utc": "2026-12-20T12:05:00Z"}]
    sec = {"events": ev}

    def probs(fix, floor=30, nums=(29, 30, 31)):
        return tc.fix_ref_problems(sec, fix, sealed_utc="2026-12-20T12:05:00Z", deviations_floor=floor,
                                   deviation_numbers=list(nums))

    assert probs("stale_reason:2") == [] and probs("deviations:31") == []
    assert probs("stale_reason:0") == ["the stale_reason record at phase2 event 0 does not postdate the sealed "
                                       "generation (sealed at 2026-12-20T12:05:00Z)"]
    assert probs("stale_reason:3") == ["the stale_reason record at phase2 event 3 does not postdate the sealed "
                                       "generation (sealed at 2026-12-20T12:05:00Z)"]
    assert probs("stale_reason:4") == ["the stale_reason record at phase2 event 4 does not postdate the sealed "
                                       "generation (sealed at 2026-12-20T12:05:00Z)"]  # the second of the seal
    assert probs("stale_reason:1") == ["phase2 event 1 is not a stale_reason record"]
    assert probs("stale_reason:9") == ["phase2 event 9 is not a stale_reason record"]
    assert probs("deviations:30") == ["DEVIATIONS entry 30 does not postdate the sealed generation (the seal "
                                      "recorded entries up to 30)"]
    assert probs("deviations:32") == ["DEVIATIONS.md has no entry 32"]
    assert probs("deviations:31", floor=31) != [] and probs("deviations:31", nums=()) != []
    assert probs("deviations:1", floor=0, nums=(1,)) == [] and probs("deviations:0", floor=0, nums=(0,)) != []
    assert len(probs("free text")) == 1 and "stale_reason:<" in probs("free text")[0]
    assert tc.fix_ref_problems(None, "stale_reason:0", sealed_utc="2026-12-20T12:05:00Z", deviations_floor=30,
                               deviation_numbers=[]) == ["phase2 event 0 is not a stale_reason record"]
    for kw in ({"sealed_utc": "2026-12-20 12:05"}, {"deviations_floor": True}, {"deviations_floor": -1}):
        args = dict(sealed_utc="2026-12-20T12:05:00Z", deviations_floor=30, deviation_numbers=[31])
        args.update(kw)
        with pytest.raises((TypeError, ValueError)):
            tc.fix_ref_problems(sec, "deviations:31", **args)


# ------------------------------------------------------------------ module rails


def test_x_tcachelist_is_standard_library_only_and_has_no_entry_point(tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); before = set(sys.modules); import x_tcachelist; "
            "new = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in ('numpy', 'sarscreen', 'torch', "
            "'x_download', 'x_g0x', 'x_holds', 'x_draw', 'x_phase1', 'x_lists', 'pandas')); print(new); "
            "print('x_cachelist' in sys.modules)")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(SCRIPTS)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.split("\n")[:2] == ["[]", "True"], (r.stdout, r.stderr)
    src = (SCRIPTS / "x_tcachelist.py").read_text(encoding="utf-8")
    assert src.isascii() and "if __name__" not in src and "import x_cachelist  # noqa: E402" in src
    for word in ("data/xview3", "xview3_lists", "://", "\u2014", "--root"):
        assert word not in src, word
    imported = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported == {"__future__", "os", "re", "stat", "sys", "pathlib", "types", "typing", "x_cachelist"}
    assert tc.x_cachelist is x_cachelist
