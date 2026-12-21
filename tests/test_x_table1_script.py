"""scripts/x_table1.py (code round R6b of xview3_dev/PHASE2_PLAN.md, P2-09a; DEC29): Table I, the family and the
decisions from sealed caches and earlier result files to result files and records, with the reader of result files and
the filter for error texts in scripts/x_outcome.py.

The world is that of tests/test_x_calib_script.py with world R of tests/test_xp2table.py in place of W20, after the
three commands of x_calib.py: there the five commands run on real files, with a hand-made context and a synthetic token.
Where only the way of a command counts, hand-made contents stand in for those of sarscreen.xp2table. The last part runs
all commands behind the real guard, token and start in the raster world. Gate V runs twice: once for the module and once
on the route; every other verdict of gate V is put into the log by hand. No torch, no network.
"""

import ast
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_x_calib_script as cs
import test_x_g0x_binding as gb
import test_x_phase2_script as ps
import test_x_tcachelist as tl
import test_x_tlabels_script as lt
import test_x_tooling as tool
import test_xp2calib as base
import test_xp2table as table
import x_cachelist
import x_calib
import x_g0x
import x_holds
import x_outcome
import x_table1
import x_tcachelist as tcl
import x_tlabels
from sarscreen import xgates, xlabels, xp2calib, xp2labels, xp2run, xp2table, xroot, xrun, xstats
from test_x_calib_script import G2, larger_d, made as files_r, refused, route, stopped  # noqa: F401
from test_x_tlabels_script import opened  # noqa: F401
from test_xp2calib import D, G, T

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (PROJECT / "scripts/x_table1.py").read_text(encoding="utf-8")
GiB = 1024 ** 3
COMMANDS = ("rows", "match", "f1", "family", "decide")
KIND = {"rows": "table1_rows", "match": "table1_match", "f1": "table1_f1", "family": "family", "decide": "decisions"}
FILE = {"rows": "table1_rows.json", "match": "table1_match.json", "f1": "official_f1.json", "family": "family.json",
        "decide": "decisions.json"}
WITH_LABELS = COMMANDS[:4]
#: (command, record kind that it needs, file that it reads, the command that makes it)
PAIRS = [("rows", "designs", "thresholds.json", "x_calib.py designs"),
         ("match", "designs", "thresholds.json", "x_calib.py designs"),
         ("f1", "designs", "thresholds.json", "x_calib.py designs"), ("family", "e1", "h1.json", "x_calib.py e1"),
         ("family", "table1_rows", "table1_rows.json", "x_table1.py rows"),
         ("family", "table1_match", "table1_match.json", "x_table1.py match"),
         ("decide", "e1", "e1.json", "x_calib.py e1"), ("decide", "designs", "designs.json", "x_calib.py designs"),
         ("decide", "family", "family.json", "x_table1.py family")]
C_F1 = {"kind": "c_f1", "c_f1": 0.32}
ASK = "ask the author before any timing"
T_ID = re.compile(r"\bt\d\d\b")


# ------------------------------------------------------------------ the worlds


@pytest.fixture(scope="module", autouse=True)
def world_r():
    """World R in place of W20 wherever this module makes caches, and the c_f1 record of phase 1 in the raster world,
    bound in its verification."""
    real = ps._phase1

    def phase1(w, gate):
        def with_c_f1(data):
            data["phase1"]["c_f1"] = dict(C_F1)
            block = data["phase1"]["events"][0]["cache_hashes"]["records"]
            assert "phase1.c_f1" in block
            block["phase1.c_f1"] = tool._vc_record_sha(C_F1)
        real(w, gate)
        w.edit("validation", with_c_f1)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(base, "scene_caches", lambda kind, sid: table.caches_r(sid))
        mp.setattr(ps, "_phase1", phase1)
        yield


@pytest.fixture(scope="module")
def made(files_r):  # noqa: F811
    """The world of tests/test_x_calib_script.py on world R, with the c_f1 record of phase 1."""
    files_r[1]["c_f1"] = dict(C_F1)
    return files_r


calibrated = cs.after(cs.all_three)


def tabled(source, proj, mp):
    """A copy of a world with x_table1.py behind ``run``."""
    w = cs.copied(*source, proj, mp)
    w.run = lambda *argv: x_table1.main([str(a) for a in argv], project=proj)
    return w


def few(mp, draws=200):
    """The bootstrap of the family with ``draws`` in place of 10,000."""
    real = xstats.location_kept_bootstrap
    mp.setattr(xstats, "location_kept_bootstrap", lambda *a, **k: real(*a, **{**k, "B": draws}))


@pytest.fixture(scope="module")
def finished(calibrated, tmp_path_factory):
    """After the five commands, the family with its 10,000 draws."""
    top = tmp_path_factory.mktemp("x_table1_finished")
    with pytest.MonkeyPatch.context() as mp:
        w = tabled(calibrated, top / "proj", mp)
        assert [w.run(c) for c in COMMANDS] == [0] * 5, w.section()["events"][3:]
    yield w.proj, calibrated[1]
    tl._set_modes(top, 0o644, 0o755)


def _world(source):
    @pytest.fixture
    def world(request, tmp_path, monkeypatch):
        made_before = request.getfixturevalue(source)  # with its own number of draws
        few(monkeypatch)
        yield tabled(made_before, tmp_path / "proj", monkeypatch)
        tl._set_modes(tmp_path, 0o644, 0o755)
    return world


ready, done = _world("calibrated"), _world("finished")


def edit(fn):
    x_g0x.update_log(x_holds.default_log("public"), fn, section="phase2")


def again(w, *commands):
    """Back to the state before ``commands``: without their records and files."""
    edit(lambda s: [s.pop(KIND[c]) for c in commands] and None)
    for c in commands:
        (w.folder() / FILE[c]).unlink()
    return w


def no_labels(mp):
    mp.setattr(x_calib, "joined", lambda *a: pytest.fail("labels were read"))
    mp.setattr(x_tlabels, "_reader", lambda *a: pytest.fail("the T caches were read"))


def summary(w):
    return (w.proj / "logs" / "x_phase2_checks_phase2_summary.txt").read_text(encoding="utf-8")


# ------------------------------------------------------------------ hand-made contents


def run_of(row, alpha, **fields):
    return {"row": row, "alpha": alpha, "n_eval_scenes": 14, **fields}


POOLED = {"kept_fraction": 0.5, "kept_fraction_open_sea": 0.25, "kept_fraction_coastal": None, "smr_open_sea": 0.0125,
          "smr_coastal": None}
AT = {"reached": True, "tau": 0.5, "fp": 27, "fp_per_scene": 27 / 14, "recall": 0.65}
MISSED = {"reached": False, "tau": None, "fp": None, "fp_per_scene": None, "recall": None}
#: at 0.60 and at 0.70, other numbers than at r* = 0.65
AT_60, AT_70 = {**AT, "fp": 14, "fp_per_scene": 1.0, "recall": 0.6}, {**AT, "fp": 41, "fp_per_scene": 41 / 14}


def match_run(row, alpha, recall, at=AT, ap=0.625):
    return run_of(row, alpha, n_objects=110, max_recall=recall, at_r_star=at,
                  at_r_secondary=AT_60 if at is AT else at, at_r_primary=AT_70 if at is AT else at, ap_pt=ap,
                  ap_pt_kept=1.0)


def hypothesis(**fields):
    return {"delta": 0.25, "ci": [0.125, 0.5], "p": 0.0078125, "n_undefined": 0, "p_holm": 0.03125, "reject": True,
            **fields}


F1_BLOCK = {"tp": 3, "fp": 1, "fn": 2, "f1": 2 / 3}
HAND = {
    "row_metrics": {"manual_available": True, "nominal": [], "rows": [
        run_of("2", None, windows_per_scene=12.0, kept_open_sea=84, kept_coastal=84, losses={},
               pooled={**POOLED, "kept_fraction": 1.0}),
        run_of("9", 0.05, windows_per_scene=9.571428, kept_open_sea=67, kept_coastal=67, losses={}, pooled=POOLED)]},
    "row_matching": {
        "r_star": 0.65, "not_reached": ["6"], "r_star_set_by": ["8", "9"], "r_primary_exploratory": True,
        "row_4o_scenes_left_out": [], "rows": [  # C4: 0.68 is the smallest that is reached; rows 7 and 4o never set
            match_run("2", None, 0.9), match_run("7", None, 0.1), match_run("4o", 0.05, 0.1),
            match_run("6", 0.05, 0.3, MISSED), match_run("8", 0.05, 0.68), match_run("9", 0.05, 0.68, ap=None),
            match_run("9", 0.02, 0.2)]},
    "official_rows": {"c_f1": 0.32, "n_placeholder_gt": 0, "rows": [{
        "row": "9", "vessel_recall": None, "f1_s": {**F1_BLOCK, "f1": 0.5, "n_counted": 3},
        "f1_d": {**F1_BLOCK, "unscored": {"no_prediction": ["t03", "t04"], "no_ground_truth": ["t07"]},
                 "all_dropped": []}}]},
    "run_family": {"r_star": 0.65, "B": 200, "seed": 20261129, "hypotheses": {
        "H1": hypothesis(), "H2": hypothesis(kept_a=67, kept_b=39, n_units=84),
        "H3": hypothesis(kept_a=67, kept_b=81, n_units=84, reject=False),
        "H4": hypothesis(kept_a=0, kept_b=0, n_units=0, delta=None, ci=None, p=1.0, reject=False),
        "H5": hypothesis(delta=float("inf"), ci=[-1.5, float("inf")], reject=False, fp_a=None, fp_b=27 / 14,
                         delta_blocks=-29 / 14, difference=None, n_plus_inf=45, both_unreached=0)}}}


def by_hand(mp, **contents):
    """HAND in place of what the functions of sarscreen.xp2table compute; returns {function: its arguments}."""
    seen = {}
    for name, content in {**HAND, **contents}.items():
        mp.setattr(xp2table, name, lambda *a, _n=name, _c=content: seen.__setitem__(_n, a) or _c)
    mp.setattr(xp2table, "table_scene", lambda token, j, sid, caches: (sid, caches))
    return seen


# ------------------------------------------------------------------ a whole run


@lru_cache(maxsize=None)
def by_the_module():
    """The contents of the five files by the functions of the module on world R, made without a file or a log; the
    family with 200 draws."""
    token, caches, inputs = base.token(), {}, {}
    for sid in D + T:
        caches[sid], half = table.caches_r(sid)
        inputs[sid] = xp2calib.scene_inputs(token, sid, caches[sid], half=half)
    j = base.joined(inputs)
    thresholds, designs = (base.strict(c) for c in xp2calib.run_designs(token, j))
    scenes = {s: xp2table.table_scene(token, j, s, caches[s]) for s in T}
    out = {"rows": xp2table.row_metrics(token, j, thresholds),
           "match": xp2table.row_matching(token, j, thresholds, scenes),
           "f1": xp2table.official_rows(token, j, thresholds, scenes, {
               s: caches[s]["official"][0]["contour_rc"] for s in T}, 0.32)}
    with pytest.MonkeyPatch.context() as mp:
        few(mp)
        out["family"] = xp2table.run_family(token, j, scenes, base.strict(out["rows"]), base.strict(out["match"]),
                                            base.strict(xp2calib.run_h1(token, j)))
    word, h = xp2calib.run_e1(token, j)["category"], out["family"]["hypotheses"]
    out["decide"] = {
        "gate_v": "passed", "e1": word, "g3": xgates.g3(word),
        "k2": xgates.k2(word, designs["e1_rule_descriptive"]["category"]),
        "k3": xgates.k3(h["H2"]["reject"], h["H3"]["reject"], {
            g: (h[x]["kept_a"], h[x]["kept_b"], h[x]["n_units"]) for g, x in (("open_sea", "H2"), ("coastal", "H3"))}),
        "headline": xgates.headline(word, h["H1"]["reject"])}
    return out


def test_the_files_equal_those_of_the_module_byte_for_byte(done):
    w = again(done, "family", "decide")
    assert [w.run("family"), w.run("decide")] == [0, 0]
    for cmd, content in by_the_module().items():
        text = json.dumps(xrun.jsonable(content), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        assert (w.folder() / FILE[cmd]).read_bytes() == text.encode(), cmd
        for word in ("utc", "gate_report", "environment", "/private", "2026-12"):
            assert word not in text, (cmd, word)


def run_in(content, row, alpha=None):
    (got,) = [r for r in content["rows"] if r["row"] == row and r.get("alpha") == alpha]
    return got


def test_the_five_commands_write_the_known_answers(done):
    """World R: 84 units per group, 110 objects, 14 scenes. The numbers come from plain loops, not from the functions
    under test (design probes of this round); the kept units and the differences of the family also by hand."""
    w = done
    rows, match, f1, family, decisions = (w.result(FILE[c]) for c in COMMANDS)
    assert (len(rows["rows"]), len(rows["nominal"]), len(match["rows"]), [r["row"] for r in f1["rows"]]) == (
        34, 6, 34, ["2", "3", "9"])
    kept = {"1": (84, 84), "2": (84, 84), "3": (84, 84), "4": (67, 76), "4o": (62, 49), "5": (39, 81), "5b": (67, 53),
            "6": (81, 81), "6b": (81, 67), "7": (82, 68), "8": (68, 65), "9": (67, 67), "9b": (68, 82), "10": (40, 41)}
    false = {"1": (28, 28), "2": (56, 28), "3": (55, 27), "4": (38, 38), "4o": (25, 25), "5": (28, 28), "5b": (13, 13),
             "6": (55, 27), "6b": (41, 27), "7": (41, 27), "8": (27, 27), "9": (27, 27), "9b": (41, 27),
             "10": (0, 0)}
    for row, units in kept.items():
        alpha = None if row in ("1", "2", "3", "7") else 0.05
        r, m = run_in(rows, row, alpha), run_in(match, row, alpha)
        assert (r["kept_open_sea"], r["kept_coastal"], r["n_eval_scenes"]) == (*units, 13 if row == "4o" else 14), row
        assert (m["at_r_star"]["fp"], m["at_r_secondary"]["fp"]) == false[row], row
        assert (m["n_objects"], m["at_r_primary"]) == (101 if row == "4o" else 110, m["at_r_star"]), row
    assert (match["r_star"], match["not_reached"]) == (0.7, [])
    # row 8 at 0.05 finds 78 of the 110 objects, the fewest of the setters (plain loops of the joiner): above 0.70, so
    # no row has set r*
    assert (match["r_star_set_by"], match["r_primary_exploratory"], match["row_4o_scenes_left_out"]) == (
        [], False, ["t05"])
    assert round(run_in(match, "9", 0.05)["ap_pt"], 6) == 0.625557
    assert [(r["f1_d"]["tp"], r["f1_d"]["fp"], r["f1_d"]["fn"], r["f1_s"]["n_counted"]) for r in f1["rows"]] == [
        (82, 56, 28, 0), (82, 55, 28, 0), (79, 27, 31, 0)]
    assert f1["c_f1"] == 0.32
    h = family["hypotheses"]
    assert (family["B"], family["r_star"], set(h)) == (10000, 0.7, {"H1", "H2", "H3", "H4", "H5"})
    assert [(h[x]["kept_a"], h[x]["kept_b"], h[x]["n_units"]) for x in ("H2", "H3", "H4")] == [
        (67, 39, 84), (67, 81, 84), (134, 162, 168)]
    assert h["H5"]["delta"] == pytest.approx(-2) and h["H5"]["delta_blocks"] == pytest.approx(-29 / 14)
    assert (h["H1"]["delta"], round(h["H1"]["p"] * 10001), h["H1"]["reject"]) == (5 / 60 - 0.05, 2242, False)
    assert decisions == {"gate_v": "passed", "e1": "holds", "g3": {"proceed": True, "wording": None}, "k2": False,
                         "k3": False, "headline": {"miss_control": True, "coastal": False}}


def test_the_records_name_the_files_the_inputs_and_the_verdicts(done):
    w, token = done, base.token(gate_report_sha256=G, approved=cs.NOON, **cs.BINDING).as_dict()
    seal = x_cachelist.record_sha256(w.section()[xp2labels.SEAL][G])
    h = w.result("family.json")["hypotheses"]
    own = {"rows": {"n_runs": 34}, "match": {"r_star": 0.7, "r_star_set_by": [], "not_reached": []},
           "f1": {"c_f1": 0.32},
           "family": {"hypotheses": {x: {k: h[x][k] for k in ("delta", "p", "p_holm", "reject")} for x in h}},
           "decide": {k: w.result("decisions.json")[k] for k in ("k2", "k3", "headline")}}
    for cmd in COMMANDS:
        assert set(w.section()[KIND[cmd]]) == {G}
        rec, path = w.record(KIND[cmd]), w.folder() / FILE[cmd]
        assert {k: rec.pop(k) for k in own[cmd]} == own[cmd], cmd
        assert rec.pop("files") == {f"results/xview3/open_{G[:12]}/{FILE[cmd]}": {
            "sha256": xrun.sha256_file(path), "bytes": path.stat().st_size}}
        assert rec.pop("inputs") == ({"token": token} if cmd == "decide" else {
            "token": token, "phase1_verification_index": 1, "t_label_seal_sha256": seal, "t_label_opening": G})
        assert (rec.pop("gate"), rec.pop("environment"), rec.pop("gate_report_sha256")) == (
            "passed", {"python": "stand-in"}, G)
        assert (rec.pop("kind"), set(rec)) == (KIND[cmd], {"utc", "rule_version", "power", "peak_rss_bytes"})
    assert sorted(p.name for p in w.folder().iterdir()) == sorted([
        *FILE.values(), "designs.json", "e1.json", "gate_v.json", "h1.json", "thresholds.json"])


def test_the_t_seal_holds_after_every_command(done):
    """No event at all, no hold and no T cache touched."""
    assert len(done.section()["events"]) == 3 and not xp2run.Phase2Log().open_holds()
    assert tcl.t_seal_problems(done.proj, done.section(), t_order=[*T], d_order=[*D]) == []


def test_no_t_scene_is_named_in_a_record_or_a_summary(done, capsys):
    """The label store and the T records of the world name them; what this script adds does not."""
    text = json.dumps([done.record(k) for k in KIND.values()]) + summary(done)
    assert all(f"x_table1 {c} (" in text for c in COMMANDS) and not T_ID.search(text)
    again(done, "f1")
    by_hand(done.mp)
    capsys.readouterr()
    assert done.run("f1") == 0 and T_ID.search((done.folder() / FILE["f1"]).read_text())
    assert not T_ID.search(json.dumps(done.record("table1_f1")) + "".join(capsys.readouterr()) + summary(done))


# ------------------------------------------------------------------ what is read, and in which order


def needed(cmd):
    return {k: [f for c, kind, f, _ in PAIRS if (c, kind) == (cmd, k)] for c, k, *_ in PAIRS if c == cmd}


@pytest.mark.parametrize("cmd", COMMANDS)
def test_the_order_of_every_command(done, cmd):
    w = again(done, cmd)
    by_hand(w.mp)

    def spy(mod, name, what):
        real = getattr(mod, name)
        w.mp.setattr(mod, name, lambda *a, **k: w.calls.append(what(*a, **k)) or real(*a, **k))
    spy(xrun, "start_guard", lambda path, n, *, step: (path, n, step))
    spy(xp2calib, "require_gate_v", lambda token, section: "gate V")
    spy(x_calib, "_refuse_second", lambda ctx, token, kind: kind)
    spy(x_outcome, "results", lambda ctx, token, wanted: {k: list(v) for k, v in wanted.items()})
    spy(x_calib, "joined", lambda ctx, token: "labels")
    spy(x_calib, "_write", lambda token, contents: list(contents))
    spy(x_calib, "_record", lambda ctx, token, kind, **f: "record")
    spy(xp2run.Phase2Log, "write_summary", lambda log, title, lines: title)
    assert w.run(cmd) == 0
    assert w.calls == ["freeze", "start", (xp2run.results_root(), 16 * 1024 ** 2, cmd), "gate V", KIND[cmd],
                       needed(cmd), *(["labels"] if cmd != "decide" else []), [FILE[cmd]], "record", f"x_table1 {cmd}"]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_each_command_asks_for_what_it_reads_and_nothing_else(done, cmd):
    w, keep = again(done, cmd), {"gate_v", *needed(cmd)}
    files = {f for names in needed(cmd).values() for f in names}
    edit(lambda s: [s.pop(k) for k in ("e1", "designs", *KIND.values()) if k in s and k not in keep] and None)
    for p in w.folder().iterdir():
        if p.name not in files:
            p.unlink()
    if cmd == "decide":
        no_labels(w.mp)
    assert w.run(cmd) == 0 and w.record(KIND[cmd])


def test_the_caches_of_t_are_read_scene_by_scene_and_the_contours_come_from_the_sealed_files(ready):
    w, seen, real = ready, [], x_tlabels._sealed
    got = by_hand(w.mp)
    w.mp.setattr(x_tlabels, "_sealed", lambda reader, sid, kind: seen.append((sid, kind)) or real(reader, sid, kind))
    tables = [(s, k) for s in T for k in ("geometry", "landmask", "det800", "det896")]
    for cmd, want in (("rows", []), ("match", tables), ("f1", tables + [(s, "official") for s in T]),):
        assert w.run(cmd) == 0 and seen == want, cmd
        seen.clear()
    assert w.run("family") == 0 and seen == tables
    for name, args in got.items():
        assert args[0].gate_report_sha256 == G and args[1].table.scenes == (*D, *T), name
        for part in args[2:]:
            assert name == "row_metrics" or not isinstance(part, dict) or "t00" not in part or list(part) == [*T]
    _, _, thresholds, scenes, contours, c_f1 = got["official_rows"]
    assert thresholds == w.result("thresholds.json") and c_f1 == 0.32
    for sid in T:
        want, (name, caches) = table.caches_r(sid)[0], scenes[sid]
        assert name == sid and set(caches) == {"geometry", "landmask", "det800", "det896", "labels"}
        np.testing.assert_array_equal(contours[sid], want["official"][0]["contour_rc"])
        np.testing.assert_array_equal(caches["det896"][0]["conf"], want["det896"][0]["conf"])
        np.testing.assert_array_equal(caches["labels"][0]["row"], want["labels"][0]["row"])
    _, _, _, rows, match, h1 = got["run_family"]
    assert (rows, match, h1) == (w.result(FILE["rows"]), w.result(FILE["match"]), w.result("h1.json"))


def test_c_f1_is_the_number_of_the_phase_1_record(done):
    w = again(done, "f1")
    w.phase1["c_f1"]["c_f1"] = 0.7
    assert w.run("f1") == 0
    assert (w.result(FILE["f1"])["c_f1"], w.record("table1_f1")["c_f1"]) == (0.7, 0.7)
    assert run_in(w.result(FILE["f1"]), "2")["f1_d"]["fp"] == 28  # the false positives of .8 alone


def test_the_decisions_take_their_fields_from_three_files(done, monkeypatch):
    """K2: the two E1 categories. K3: H2 in open sea and H3 at the coast. Headline: E1 of design (b) and H1."""
    w, seen = again(done, "decide"), []
    no_labels(monkeypatch)
    hyp = {"H1": {"reject": "h1"}, "H2": {"reject": "h2", "kept_a": 1, "kept_b": 2, "n_units": 3},
           "H3": {"reject": "h3", "kept_a": 4, "kept_b": 5, "n_units": 6},
           "H4": {"reject": "h4", "kept_a": 7, "kept_b": 8, "n_units": 9}, "H5": {"reject": "h5"}}
    monkeypatch.setattr(x_outcome, "results", lambda *a: {
        "e1.json": {"category": "approximately holds"}, "family.json": {"hypotheses": hyp},
        "designs.json": {"e1_rule_descriptive": {"category": "fails"}}})
    for name, out in (("k2", False), ("k3", False), ("headline", {"miss_control": False, "coastal": False})):
        monkeypatch.setattr(xgates, name, lambda *a, _n=name, _o=out: seen.append((_n, *a)) or _o)
    assert w.run("decide") == 0
    assert sorted(seen) == [("headline", "approximately holds", "h1"), ("k2", "approximately holds", "fails"),
                            ("k3", "h2", "h3", {"open_sea": (1, 2, 3), "coastal": (4, 5, 6)})]
    assert (w.result("decisions.json")["e1"], w.result("decisions.json")["g3"]) == (
        "approximately holds", {"proceed": True, "wording": "near alpha"})


# ------------------------------------------------------------------ gate V


def test_every_command_waits_for_gate_v(done, capsys):
    """Before gate V and after one that did not pass, whatever else stands."""
    again(done, *COMMANDS)
    no_labels(done.mp)
    edit(lambda s: s["gate_v"][G].update(passed=False, recheck_clean=True))
    for cmd in COMMANDS:
        refused(done, capsys, "did not pass", cmd)
    edit(lambda s: s.pop("gate_v"))
    for cmd in COMMANDS:
        refused(done, capsys, "run x_calib.py gate-v first", cmd)


def test_an_accepted_gate_v_opens_every_command_and_the_word_stands_everywhere(ready):
    w = ready
    edit(lambda s: s["gate_v"][G].update(passed=False, recheck_clean=True))
    edit(lambda s: s.update(gate_v_accepted={G: {"utc": cs.NOON, "entry": 38}}))
    assert [w.run(c) for c in COMMANDS] == [0] * 5
    assert {w.record(k)["gate"] for k in KIND.values()} == {"accepted"}
    assert w.result("decisions.json")["gate_v"] == "accepted" and "gate V accepted" in summary(w)


# ------------------------------------------------------------------ out of order, twice, interrupted


@pytest.mark.parametrize("cmd, kind, name, maker", PAIRS)
def test_a_missing_record_is_refused_with_the_command_that_makes_it(done, capsys, cmd, kind, name, maker):
    """The file alone does not serve."""
    again(done, cmd)
    no_labels(done.mp)
    edit(lambda s: s.pop(kind) and None)
    refused(done, capsys, f"no {kind} record of this opening of the guard: run {maker} first", cmd)
    assert (done.folder() / name).is_file()


def test_a_second_run_is_refused_before_a_file_or_a_label_is_read(done, capsys):
    """Also when a file that the command read has changed since: it has nothing to do, so it does not stop."""
    no_labels(done.mp)
    for p in done.folder().iterdir():
        p.write_bytes(b"{}\n")
    for cmd in COMMANDS:
        refused(done, capsys, "stands already: the results of an opening are never overwritten "
                              f"(results/xview3/open_{G[:12]}/{FILE[cmd]})", cmd)


@pytest.mark.parametrize("cmd", COMMANDS)
def test_a_leftover_with_other_bytes_is_never_replaced(done, capsys, cmd):
    again(done, cmd)
    (done.folder() / FILE[cmd]).write_text("{}\n")
    refused(done, capsys, f"{FILE[cmd]} exists", cmd)


@pytest.mark.parametrize("cmd", COMMANDS)
def test_a_run_that_ends_between_the_file_and_the_record_is_given_again(done, cmd):
    w = again(done, cmd)
    with w.mp.context() as mp:
        def interrupted(*a, **k):
            raise KeyboardInterrupt
        mp.setattr(xp2run.Phase2Log, "write_once", interrupted)
        assert w.run(cmd) == 3
    assert w.record(KIND[cmd]) is None and w.section()["events"][-1]["kind"] == "interrupted"
    left = (w.folder() / FILE[cmd]).stat().st_mtime_ns
    assert w.run(cmd) == 0 and w.record(KIND[cmd])
    assert (w.folder() / FILE[cmd]).stat().st_mtime_ns == left


@pytest.mark.parametrize("cmd, name", zip(COMMANDS, (*HAND, "k2")))
def test_ctrl_c_while_a_command_computes_leaves_nothing_and_holds_nothing(done, cmd, name):
    w = again(done, cmd)
    with w.mp.context() as mp:
        def interrupted(*a):
            raise KeyboardInterrupt
        mp.setattr(xgates if cmd == "decide" else xp2table, name, interrupted)
        assert w.run(cmd) == 3
    event = w.section()["events"][-1]
    assert (event["kind"], event["step"]) == ("interrupted", cmd) and w.record(KIND[cmd]) is None
    assert not (w.folder() / FILE[cmd]).exists() and not xp2run.Phase2Log().open_holds()
    assert w.run(cmd) == 0


def test_too_little_disk_is_a_pause_at_the_start_and_before_the_file(ready):
    w = ready
    by_hand(w.mp)
    for free, guard in ((iter([63 * GiB]), "start"), (iter([500 * GiB, 60 * GiB]), "pre_write")):
        with w.mp.context() as mp:
            mp.setattr(xrun, "FREE_DISK_READER", lambda p: next(free))
            assert w.run("rows") == 3
        event = w.section()["events"][-1]
        assert (event["kind"], event["guard"]) == ("disk_pause", guard)
        assert w.record("table1_rows") is None and not (w.folder() / FILE["rows"]).exists()
    assert w.run("rows") == 0


def test_a_second_opening_has_its_own_folder_with_equal_bytes(ready, capsys):
    """The calibration of the second opening is that of the first one under its own keys. No file or record of the
    first opening serves the second."""
    w, first = ready, ready.folder(G)
    shutil.copytree(first, w.folder(G2))
    edit(lambda s: [s[k].update({G2: json.loads(json.dumps(s[k][G]).replace(G[:12], G2[:12]))}) for k in (
        "gate_v", "e1", "designs")] and None)
    assert [w.run(c) for c in COMMANDS] == [0] * 5
    before, w.gate = w.state()[0], G2
    for cmd, maker in (("family", "x_table1.py rows"), ("decide", "x_table1.py family")):
        refused(w, capsys, f"run {maker} first", cmd)
    assert [w.run(c) for c in COMMANDS] == [0] * 5
    for cmd in COMMANDS:
        assert (first / FILE[cmd]).read_bytes() == (w.folder(G2) / FILE[cmd]).read_bytes(), cmd
        assert set(w.section()[KIND[cmd]]) == {G, G2}
        assert list(w.record(KIND[cmd], G2)["files"]) == [f"results/xview3/open_{G2[:12]}/{FILE[cmd]}"]
    assert {p: v for p, v in w.state()[0].items() if G2[:12] not in str(p)} == {
        p: v for p, v in before.items() if G2[:12] not in str(p)}


# ------------------------------------------------------------------ earlier result files (x_outcome.results)


@pytest.mark.parametrize("cmd, kind, name, maker", PAIRS)
def test_one_changed_byte_is_a_stop_a_hold_and_the_way_back(done, capsys, cmd, kind, name, maker):
    """The file is put back, the hold released with the entry, the same command given again."""
    w, p = again(done, cmd), done.folder() / name
    good = p.read_bytes()
    bad = good[:-2] + bytes([good[-2] ^ 1]) + good[-1:]
    p.write_bytes(bad)
    with w.mp.context() as mp:
        no_labels(mp)
        event = stopped(w, cmd)
        assert event["reason"] == "result_file_changed" and "withheld_fields" not in event
        assert event["files"] == [{"name": f"results/xview3/open_{G[:12]}/{name}", "expected": xrun.sha256_bytes(good),
                                   "found": xrun.sha256_bytes(bad)}]
        assert name in event["message"] and w.record(KIND[cmd]) is None and not (w.folder() / FILE[cmd]).exists()
        refused(w, capsys, "open driver hold", cmd)
    p.write_bytes(good)
    w.release()
    assert w.run(cmd) == 0 and w.record(KIND[cmd])


def test_a_missing_record_comes_before_a_changed_file_of_another_kind(done, capsys):
    """x_outcome.results asks for every record before it compares a file: the refusal, no stop and no hold."""
    w = again(done, "family", "decide")
    no_labels(w.mp)
    p = w.folder() / "e1.json"
    p.write_bytes(p.read_bytes()[:-1] + b" \n")
    refused(w, capsys, "no family record of this opening of the guard: run x_table1.py family first", "decide")
    assert not xp2run.Phase2Log().open_holds()


def read(wanted, gate=G):
    return x_outcome.results(SimpleNamespace(log=xp2run.Phase2Log()), base.token(gate_report_sha256=gate), wanted)


FAMILY = {"e1": ["h1.json"], "table1_rows": ["table1_rows.json"], "table1_match": ["table1_match.json"]}


def test_results_are_parsed_from_the_bytes_that_were_compared(done, monkeypatch):
    """One read per file, and the bare names as keys."""
    count, real = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: count.append(p.name) or real(p))
    got = read(FAMILY)
    assert list(got) == ["h1.json", "table1_rows.json", "table1_match.json"]
    assert [count.count(n) for n in got] == [1, 1, 1] and not {*count} - {*got, "x_phase2_checks.json"}
    for name, content in got.items():
        assert content == json.loads((done.folder() / name).read_text())
    th = read({"designs": ["thresholds.json"]})["thresholds.json"]
    assert th["entries"][0]["folds"][0]["open_sea"]["t"] == "-inf"


def unreadable(p, aside):
    p.chmod(0)


def missing(p, aside):
    p.rename(aside)


def link(p, aside):
    p.rename(aside)
    p.symlink_to(aside)


def folder(p, aside):
    p.rename(aside)
    p.mkdir()


@pytest.mark.parametrize("fault", [missing, link, folder, unreadable])
def test_what_is_no_readable_regular_file_is_the_same_stop_with_nothing_found(done, tmp_path, fault):
    """A link to the right bytes is no result file either."""
    p = done.folder() / "h1.json"
    expected = xrun.sha256_file(p)
    fault(p, tmp_path / "aside.json")
    with pytest.raises(xrun.RunStop) as e:
        read(FAMILY)
    assert e.value.record_fields == {"reason": "result_file_changed", "files": [
        {"name": f"results/xview3/open_{G[:12]}/h1.json", "expected": expected, "found": None}]}


def test_a_results_folder_that_cannot_be_opened_is_the_stop_too(done):
    folder_ = done.folder()
    folder_.chmod(0)
    try:
        with pytest.raises(xrun.RunStop) as e:
            read(FAMILY)
    finally:
        folder_.chmod(0o755)
    assert [f["found"] for f in e.value.record_fields["files"]] == [None] * 3


def test_two_bad_files_are_one_stop_and_nothing_is_parsed_before(done, monkeypatch):
    again(done, "family")
    (done.folder() / "h1.json").unlink()
    (done.folder() / "table1_match.json").write_bytes(b"no json")
    real = json.loads  # the log is parsed from text, a result file from its bytes
    monkeypatch.setattr(x_outcome.json, "loads", lambda text, **k: pytest.fail("a result file was parsed")
                        if isinstance(text, bytes) else real(text, **k))
    event = stopped(done, "family")
    assert [(f["name"].rpartition("/")[2], f["found"]) for f in event["files"]] == [
        ("h1.json", None), ("table1_match.json", xrun.sha256_bytes(b"no json"))]
    assert "2 result file(s)" in event["message"] and len(xp2run.Phase2Log().open_holds()) == 1


def test_the_record_of_another_opening_alone_does_not_serve(done):
    """Its files lie in the folder of this opening here, with the right bytes."""
    shutil.copytree(done.folder(G), done.folder(G2))
    with pytest.raises(xrun.RunRefused, match="no table1_rows record of this opening .* run x_table1.py rows first"):
        read({"table1_rows": ["table1_rows.json"]}, G2)


def test_a_file_is_compared_with_the_record_of_its_own_opening(done):
    """Two openings with other numbers: each file against its own record."""
    key = f"results/xview3/open_{G2[:12]}/table1_rows.json"
    done.folder(G2).mkdir()
    (done.folder(G2) / "table1_rows.json").write_bytes(b"[2]\n")
    edit(lambda s: s["table1_rows"].update({G2: {"files": {key: {"sha256": xrun.sha256_bytes(b"[2]\n")}}}}))
    wanted = {"table1_rows": ["table1_rows.json"]}
    assert read(wanted, G2) == {"table1_rows.json": [2]} and len(read(wanted)["table1_rows.json"]["rows"]) == 34
    (done.folder(G2) / "table1_rows.json").write_bytes((done.folder(G) / "table1_rows.json").read_bytes())
    with pytest.raises(xrun.RunStop):
        read(wanted, G2)


def test_the_commands_named_in_a_refusal_exist():
    """One for every record that holds result files, with the command line that makes it."""
    ours = {k: v for k, v in x_outcome.COMMANDS.items()  # R7, R8a: x_timing.py and x_secondary.py in their own tests
            if not v.startswith(("x_timing.py ", "x_secondary.py "))}
    assert ours == {"gate_v": "x_calib.py gate-v", "e1": "x_calib.py e1", "designs": "x_calib.py designs",
                    **{KIND[c]: f"x_table1.py {c}" for c in COMMANDS}}
    for text in ours.values():
        script, cmd = text.split(" ")
        assert cmd in {"x_calib.py": x_calib, "x_table1.py": x_table1}[script].RUNNERS


# ------------------------------------------------------------------ no label in an error text


LABEL_TEXT = "a ship at 43.396819117 of t03"


@pytest.mark.parametrize("error", [ValueError, xlabels.LabelValueError])
@pytest.mark.parametrize("cmd, where, name", [
    *[(c, x_calib, "joined") for c in WITH_LABELS], *[(c, xp2table, "table_scene") for c in WITH_LABELS[1:]],
    ("f1", x_tlabels, "_sealed"), *[(c, xp2table, f) for c, f in zip(WITH_LABELS, HAND)]])
def test_an_error_while_labels_are_in_memory_keeps_its_class_and_place_alone(done, capsys, cmd, where, name, error):
    real = x_tlabels._sealed

    def fail(*a, **k):
        if name == "_sealed" and a[2] != "official":  # the first files are read, the contours are not
            return real(*a)
        raise error(LABEL_TEXT)
    w = again(done, cmd)
    by_hand(w.mp)
    w.mp.setattr(where, name, fail)
    capsys.readouterr()
    assert w.run(cmd) == 3
    event = w.section()["events"][-1]
    text = json.dumps(event) + "".join(capsys.readouterr())
    assert event["kind"] == "internal_error" and error.__name__ in event["message"] and ":fail" in event["message"]
    assert "43.39" not in text and "a ship at" not in text and not T_ID.search(text)
    assert w.record(KIND[cmd]) is None and not (w.folder() / FILE[cmd]).exists()


def test_the_filter_lets_refusals_stops_and_pauses_pass_and_takes_the_text_of_the_rest():
    for e in (xrun.RunRefused("r"), xrun.RunStop("s", record_fields={"reason": "t_walk"}), xroot.DataAccessRefused("d"),
              xrun.DiskPause(guard="pre_write", step="x", free=1, planned=1, required=1), xrun.ProjectPathRefused("p"),
              KeyboardInterrupt()):
        with pytest.raises(type(e)) as got:
            with x_outcome.no_label_text():
                raise e
        assert got.value is e
    for error in (ValueError, KeyError, xlabels.LabelValueError, AssertionError):
        with pytest.raises(x_outcome.LabelsError) as got:
            with x_outcome.no_label_text():
                raise error(LABEL_TEXT)
        assert str(got.value).startswith(f"{error.__name__} at ") and "left out" in str(got.value)
        assert "43.39" not in f"{got.value!r} {got.value.__context__!r}" and got.value.__suppress_context__
    with x_outcome.no_label_text():
        pass


def test_a_named_stop_of_the_readers_stays_what_it_is(ready):
    p = ready.proj / next(iter(ready.section()[xp2labels.STORE][G]["caches"]))
    p.write_bytes(p.read_bytes() + b"x")
    assert stopped(ready, "match")["reason"] == "t_labels_changed"


# ------------------------------------------------------------------ what is printed


def printed(w, capsys, cmd):
    """The lines of the command on the screen, which are those of the summary file too."""
    capsys.readouterr()
    assert w.run(cmd) == 0
    out = capsys.readouterr().out
    head, *lines = out.strip().splitlines()
    assert head.startswith(f"x_table1 {cmd} (") and out.strip() in summary(w)
    return lines


def test_the_summaries_by_hand(ready, capsys):
    w = ready
    by_hand(w.mp)
    assert printed(w, capsys, "rows") == [
        "row 2: kept 1 (open sea 0.25, coastal undefined), SMR open sea 0.0125, coastal undefined, 12 windows per "
        "scene", "row 9 at 0.05: kept 0.5 (open sea 0.25, coastal undefined), SMR open sea 0.0125, coastal undefined, "
        "9.571 windows per scene"]
    assert printed(w, capsys, "match") == [
        "r* = 0.65, set by row(s) 8, 9; not reached: 6",
        "row 2: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt 0.625",
        "row 7: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt 0.625",
        "row 4o at 0.05: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt 0.625",
        "row 6 at 0.05: undefined false positives per scene at r*, undefined at 0.70 (exploratory), AP_pt 0.625",
        "row 8 at 0.05: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt 0.625",
        "row 9 at 0.05: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt undefined",
        "row 9 at 0.02: 1.929 false positives per scene at r*, 2.929 at 0.70 (exploratory), AP_pt 0.625"]
    assert ({k: v for k, v in w.record("table1_match").items() if k.startswith(("r_", "not_"))}) == {
        "r_star": 0.65, "r_star_set_by": ["8", "9"], "not_reached": ["6"]}
    assert printed(w, capsys, "f1") == ["row 9: F1_D 0.6667, F1_S 0.5, vessel recall undefined; scenes not scored: 2 "
                                        "without a prediction, 1 without an object"]
    assert printed(w, capsys, "family") == [
        "H1: delta 0.25, interval 0.125 to 0.5, p 0.007812, adjusted p 0.03125, rejected",
        "H2: delta 0.25, interval 0.125 to 0.5, p 0.007812, adjusted p 0.03125, rejected",
        "H3: delta 0.25, interval 0.125 to 0.5, p 0.007812, adjusted p 0.03125, not rejected",
        "H4: delta undefined, interval undefined, p 1, adjusted p 0.03125, not rejected",
        "H5: delta inf, in the blocks -2.071, interval -1.5 to inf, p 0.007812, adjusted p 0.03125, not rejected"]
    assert w.record("family")["hypotheses"]["H5"]["delta"] == "inf"
    assert printed(w, capsys, "decide") == ["gate V passed; E1: holds", "K2: no kill; K3: no pivot",
                                            "headline: miss control yes, coastal part yes"]


def test_the_summary_of_family_without_a_block_point(ready, capsys):
    """H5 with neither point nor interval: the line says "in the blocks undefined"."""
    family, five = HAND["run_family"], {"delta": None, "delta_blocks": None, "ci": None, "p": 1.0}
    by_hand(ready.mp, run_family={**family, "hypotheses": {**family["hypotheses"],
                                                           "H5": {**family["hypotheses"]["H5"], **five}}})
    assert [ready.run(cmd) for cmd in ("rows", "match")] == [0, 0]
    assert printed(ready, capsys, "family")[-1] == (
        "H5: delta undefined, in the blocks undefined, interval undefined, p 1, adjusted p 0.03125, not rejected")


def test_the_summary_of_match_without_r_star(ready, capsys):
    """No object in T: no recall, so no row sets r*."""
    rows = [match_run("2", None, None, MISSED, None)]
    by_hand(ready.mp, row_matching={"r_star": None, "not_reached": ["2"], "r_star_set_by": [],
                                    "r_primary_exploratory": True, "row_4o_scenes_left_out": [], "rows": rows})
    assert printed(ready, capsys, "match") == [
        "r* = undefined, set by row(s) none; not reached: 2",
        "row 2: undefined false positives per scene at r*, undefined at 0.70 (exploratory), AP_pt undefined"]
    assert [ready.record("table1_match")[k] for k in ("r_star", "r_star_set_by", "not_reached")] == [None, [], ["2"]]


def test_the_summary_of_match_at_0_70(ready, capsys):
    """r* = 0.70: no row has set it, and the numbers at 0.70 are those at r*, the line says it once."""
    rows = [match_run("8", 0.05, 0.72, AT_70)]
    by_hand(ready.mp, row_matching={"r_star": 0.7, "not_reached": [], "r_star_set_by": [],
                                    "r_primary_exploratory": False, "row_4o_scenes_left_out": ["t05"], "rows": rows})
    assert printed(ready, capsys, "match") == [
        "r* = 0.7, set by row(s) none; not reached: none",
        "row 8 at 0.05: 2.929 false positives per scene at r*, AP_pt 0.625"]


@pytest.mark.parametrize("gate, line", [("k2", "K2: kill; K3: no pivot"), ("k3", "K2: no kill; K3: pivot")])
def test_a_kill_and_a_pivot_end_with_0_and_hold_nothing(done, monkeypatch, capsys, gate, line):
    w, n = again(done, "decide"), len(done.section()["events"])
    monkeypatch.setattr(xgates, gate, lambda *a: True)
    lines = printed(w, capsys, "decide")
    assert line in lines and lines[-1] == ASK
    assert (w.result("decisions.json")[gate], w.record("decisions")[gate]) == (True, True)
    assert len(w.section()["events"]) == n and not xp2run.Phase2Log().open_holds()


def test_the_line_for_the_author_stands_only_after_a_kill_or_a_pivot(done):
    assert ASK not in summary(done)


# ------------------------------------------------------------------ the command line and the source


def test_the_command_line():
    for argv in ([], ["verify"], ["gate-v"], ["rows", "--alpha", "0.05"], ["family", "--B", "200"],
                 ["match", "--force"], ["f1", "--shoreline", "x"], ["decide", "x"]):
        assert x_table1.main(argv) == 2
    assert x_table1.main(["--help"]) == 0 and tuple(x_table1.RUNNERS) == COMMANDS


@pytest.mark.parametrize("script, cmd", [(x_table1, "rows"), (x_calib, "e1")])
@pytest.mark.parametrize("error", [xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused])
def test_a_log_that_cannot_be_opened_is_a_refusal(tmp_path, monkeypatch, capsys, error, script, cmd):
    def log():
        raise error("not this log")
    monkeypatch.setattr(xp2run, "Phase2Log", log)
    assert script.main([cmd], project=tmp_path) == 2
    assert capsys.readouterr().err == f"{script.__name__}: refused: not this log\n" and list(tmp_path.iterdir()) == []


def test_the_root_of_the_command_line_reaches_the_start(ready, capsys):
    w, seen, real = ready, [], ready.start
    w.mp.setattr(x_outcome, "start", lambda args, *a: seen.append(args.root) or real(args, *a))
    refused(w, capsys, "run x_table1.py family first", "decide", "--root", w.proj.parent / "elsewhere")
    assert seen == [w.proj.parent / "elsewhere"]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_every_command_starts_with_the_real_freeze_check(tmp_path, capsys, cmd):
    """Nothing is replaced here: a project without the frozen files is refused and gets no file."""
    assert x_table1.main([cmd], project=tmp_path) == 2
    assert capsys.readouterr().err and list(tmp_path.iterdir()) == []


def test_the_source_writes_no_event_that_breaks_the_seal_and_replaces_nothing():
    tree = ast.parse(SOURCE)
    text = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not {"supersede", "stale_reason", "t_rerun", "t_verification"} & text
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"replace_bytes", "append_event", "unlink", "rename", "replace", "write_once", "write_text"} & names
    assert not [k for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "rerun"]
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body")
    assert ast.unparse(body.body[0]) == "xroot.verify_freeze(project)"
    assert "xroot.data_root(None)" in ast.get_docstring(tree)
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120


# ------------------------------------------------------------------ one route with the real token


def tab(w, *argv):
    return x_table1.main([str(a) for a in argv], project=w.proj)


def shut(w, capsys, text, *argv):
    """Exit 2 with ``text``; not one file of the project or the data root changed."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    code, err = tab(w, *argv), capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    assert ps.tree(w.proj, w.root) == before


def blocks_of_the_readme(w, copy):
    """(the copy of the result files, the way back of one of them), the commands of the README as functions."""
    texts = (PROJECT / "README.md").read_text(encoding="utf-8").split("```")[1::2]  # the fenced blocks, never prose
    make, back = (next(b for b in texts if x in b) for x in ('cp -Rpn "results/xview3/open_$G12"',
                                                             '"$COPY/xview3_results/$F"'))

    def shell(block, **env):
        done = subprocess.run(["/bin/zsh", "-f", "-c", "\n".join(block.splitlines()[1:])], cwd=w.proj, text=True,
                              env={"COPY": str(copy), "PATH": "/usr/bin:/bin", **env}, capture_output=True)
        return done.returncode, done.stdout + done.stderr
    return lambda: shell(make), lambda name: shell(back, F=name)


def test_the_route_of_the_five_commands_with_the_real_token(route, monkeypatch, capsys):  # noqa: F811
    """Plan P2-27 to P2-31 after open-guard. T has three scenes of four units; one unit of the third does not exist: 11
    units, and 7 without the second scene, which is under C-X3. The label rows of a scene give 6 objects, 5 in the third
    one. Between the commands the copies of the README; the family file is damaged and put back as the README says."""
    w, gate, copy = route, lt.gate_of(route), route.base / "copy"
    copy.mkdir()
    make, back = blocks_of_the_readme(w, copy)
    few(monkeypatch)
    for run, argv in ((lt.tlabels, lt.labels_argv(w)), (lt.tlabels, ("seal-labels",)), (cs.calib, ("gate-v",))):
        assert run(w, *argv) == 0, w.phase2()["events"][-1]
    shut(w, capsys, "run x_calib.py designs first", "rows")
    assert [cs.calib(w, "e1"), cs.calib(w, "designs")] == [0, 0]
    out = f"results/xview3/open_{gate[:12]}"
    for i, cmd in enumerate(COMMANDS):
        if cmd == "decide":
            good = w.path(f"{out}/family.json").read_bytes()
            w.path(f"{out}/family.json").write_bytes(good + b"\n")
            assert tab(w, cmd) == 4 and w.phase2()["events"][-1]["reason"] == "result_file_changed"
            shut(w, capsys, "open driver hold", cmd)
            assert back(f"open_{gate[:12]}/family.json") == (0, "")
            assert w.path(f"{out}/family.json").read_bytes() == good
            ps.release_last(w)
        assert tab(w, cmd) == 0, (cmd, w.phase2()["events"][-1])
        assert cs.intact(w) == gate
        assert make()[1] == "" and (copy / "xview3_results" / f"open_{gate[:12]}" / FILE[cmd]).read_bytes() == w.path(
            f"{out}/{FILE[cmd]}").read_bytes()
    sec = w.phase2()
    assert [e["kind"] for e in sec["events"] if e["kind"] in ("stop", "internal_error", "interrupted")] == ["stop"]
    named = {n: f for kind in ("gate_v", "e1", "designs", *KIND.values()) for n, f in sec[kind][gate]["files"].items()}
    assert named == {p.relative_to(w.proj).as_posix(): {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
                     for p in w.path(out).rglob("*")} and len(named) == 10
    rows, match, f1, family, decisions = (json.loads(w.path(f"{out}/{FILE[c]}").read_text()) for c in COMMANDS)
    for row, scenes, units, objects in (("2", 3, 11, 17), ("4o", 2, 7, 11)):
        alpha = None if row == "2" else 0.05
        r, m = run_in(rows, row, alpha), run_in(match, row, alpha)
        assert (r["n_eval_scenes"], r["pooled"]["n_units"], m["n_objects"]) == (scenes, units, objects)
    assert run_in(rows, "2")["kept_open_sea"] + run_in(rows, "2")["kept_coastal"] == 11
    assert f1["c_f1"] == sec["table1_f1"][gate]["c_f1"] == 0.32 and family["B"] == 200
    assert decisions == {**decisions, "gate_v": "passed", "k2": False}
    text = json.dumps([sec[k][gate] for k in KIND.values()])
    assert not [s for s in w.t if s in text] and sec["decisions"][gate]["inputs"] == {
        "token": sec["guard_open"][gate]["token"]}
    for cmd in COMMANDS:
        shut(w, capsys, "stands already", cmd)


def test_a_lost_and_a_changed_result_file_on_the_route(route, monkeypatch, capsys):  # noqa: F811
    """README "A lost or changed result file" in its order, before a command that reads labels: the stop, the entry,
    both files from the copy, the release with this entry, the same command, the rest. No label is read before the
    release, nor by a second run of any command; the opening and the T seal hold to the end."""
    w, gate, copy = route, lt.gate_of(route), route.base / "copy"
    copy.mkdir()
    make, back = blocks_of_the_readme(w, copy)
    few(monkeypatch)
    for run, argv in ((lt.tlabels, lt.labels_argv(w)), (lt.tlabels, ("seal-labels",)), *[(cs.calib, (c,)) for c in (
            "gate-v", "e1", "designs")], *[(tab, (c,)) for c in COMMANDS[:3]]):
        assert run(w, *argv) == 0, w.phase2()["events"][-1]
    assert make() == (0, "")
    rel = f"results/xview3/open_{gate[:12]}"
    lost, changed = (w.path(f"{rel}/{n}") for n in ("h1.json", "table1_match.json"))
    good = {p.name: p.read_bytes() for p in (lost, changed)}
    bad = good[changed.name].replace(b'"reached":false', b'"reached":true ', 1)
    lost.unlink()
    changed.write_bytes(bad)
    before = ps.tree(w.path("results"), w.path("cache"))
    with monkeypatch.context() as mp:
        no_labels(mp)
        capsys.readouterr()
        assert tab(w, "family") == 4
        said, stop = "".join(capsys.readouterr()), w.phase2()["events"][-1]
        assert (stop["kind"], stop["step"], stop["reason"]) == ("stop", "family", "result_file_changed")
        assert stop["files"] == [{"name": f"{rel}/{n}", "expected": xrun.sha256_bytes(good[n]), "found": found}
                                 for n, found in ((lost.name, None), (changed.name, xrun.sha256_bytes(bad)))]
        assert ps.tree(w.path("results"), w.path("cache")) == before
        assert not [s for s in w.t if s in said + json.dumps(stop)]
        for cmd in COMMANDS:
            shut(w, capsys, "open driver hold", cmd)
    written = ps.NOW.timestamp() + 14 * 3600
    gb.add_entry(w.proj, 38, "Two result files put back from the copy")
    os.utime(w.proj / "DEVIATIONS.md", (written, written))
    ps.at(monkeypatch, 15)
    assert [back(f"open_{gate[:12]}/{n}") for n in good] == [(0, "")] * 2
    assert {n: w.path(f"{rel}/{n}").read_bytes() for n in good} == good
    assert [p.read_bytes() for p in copy.glob("damaged.*/*")] == [bad]
    assert ps.run(w, "release", "--stop-index", len(w.phase2()["events"]) - 1, "--reason", "put back, see the entry",
                  "--fix", "deviations:38") == 0
    assert [tab(w, "family"), tab(w, "decide")] == [0, 0] and make()[1] == ""
    assert cs.intact(w) == gate
    sec, kinds = w.phase2(), ("gate_v", "e1", "designs", *KIND.values())
    files = {n: f["sha256"] for kind in kinds for n, f in sec[kind][gate]["files"].items()}
    assert files == {p.relative_to(w.proj).as_posix(): xrun.sha256_file(p) for p in w.path(rel).iterdir()}
    assert len(files) == 10 and [e["kind"] for e in sec["events"][-2:]] == ["stop", "release"]
    no_labels(monkeypatch)
    for cmd in COMMANDS:
        shut(w, capsys, f"stands already: the results of an opening are never overwritten ({rel}/{FILE[cmd]})", cmd)


def linked(w, rel):
    """The folder ``rel`` of the project moved beside itself and a link to it in its place; returns the way back."""
    p = w.path(rel)
    aside = p.with_name(f"{p.name}_aside")
    p.rename(aside)
    p.symlink_to(aside.name, target_is_directory=True)

    def back():
        p.unlink()
        aside.rename(p)
    return back


def test_a_link_on_the_way_to_the_results_or_the_label_store_is_a_refusal(route, monkeypatch, capsys):  # noqa: F811
    """x_outcome.start after the token: each of the six folders on the way to the results and to the label store of the
    opening as a link, to a folder beside it in the project, is a refusal of every script that names the folder, exit
    2, no file and no record; no label, raster or score is read. In plain folders the same commands go on."""
    w, gate = route, lt.gate_of(route)
    g12 = f"open_{gate[:12]}"
    few(monkeypatch)
    scripts = {"x_tlabels": lt.tlabels, "x_calib": cs.calib, "x_table1": tab}
    assert lt.tlabels(w, *lt.labels_argv(w)) == 0
    for folders, commands, after in (
            (("cache", "cache/xview3_tlabels", f"cache/xview3_tlabels/{g12}"),
             (("x_tlabels", "seal-labels"), ("x_calib", "gate-v"), ("x_table1", "rows")),
             (("x_tlabels", "seal-labels"), ("x_calib", "gate-v"), ("x_calib", "e1"))),
            (("results", "results/xview3", f"results/xview3/{g12}"),
             (("x_tlabels", "item15-t"), ("x_calib", "designs"), ("x_table1", "rows")),
             (("x_tlabels", "item15-t"), ("x_calib", "designs"), ("x_table1", "rows")))):
        for rel in folders:
            back = linked(w, rel)
            with monkeypatch.context() as mp:
                no_labels(mp)
                lt.no_parse(mp)
                mp.setattr(xp2labels, "load_t_labels", lambda *a, **k: pytest.fail("the label store was read"))
                for script, cmd in commands:
                    before, events = ps.tree(w.proj, w.root), len(w.phase2()["events"])
                    capsys.readouterr()
                    code, err = scripts[script](w, cmd), capsys.readouterr().err
                    assert code == 2 and f"{rel} is a link" in err, (rel, script, cmd, code, err)
                    assert ps.tree(w.proj, w.root) == before and len(w.phase2()["events"]) == events
            back()
        for script, cmd in after:
            assert scripts[script](w, cmd) == 0, (script, cmd, w.phase2()["events"][-1])
    assert cs.intact(w) == gate


def test_a_project_reached_through_a_link_passes_and_a_link_inside_it_does_not(tmp_path, monkeypatch):
    """The folders are compared with the real path of the project folder (/var is /private/var on this machine). A link
    to a folder beside it and a link to itself (a loop, which has no real path) are refused at each folder on the way,
    and at the store folder of an earlier opening (open_y), which a later opening may read, also when its name differs
    in letter case only (OPEN_y; the disk ignores case, so the label paths of the opening y lead through it), and at a
    link of any other name; also in a later opening without a store of its own, the state in which it reads open_y."""
    for rel in ("results/xview3/open_x", "cache/xview3_tlabels/open_x", "cache/xview3_tlabels/open_y"):
        (tmp_path / "real" / rel).mkdir(parents=True)
    top = tmp_path / "via"
    top.symlink_to("real", target_is_directory=True)
    monkeypatch.setattr(xp2run, "cache_project", lambda: top)
    monkeypatch.setattr(xp2calib, "results_dir", lambda token: top / "results/xview3/open_x")
    monkeypatch.setattr(xp2labels, "store_root", lambda token: top / "cache/xview3_tlabels/open_x")
    x_outcome._no_link(None)
    for rel in ("results", "results/xview3", "results/xview3/open_x", "cache", "cache/xview3_tlabels",
                "cache/xview3_tlabels/open_x", "cache/xview3_tlabels/open_y"):
        p = tmp_path / "real" / rel
        for target in ("aside", p.name):
            p.rename(p.with_name("aside"))
            p.symlink_to(target, target_is_directory=True)
            with pytest.raises(xrun.RunRefused, match=f"^{rel} is a link or lies behind one"):
                x_outcome._no_link(None)
            p.unlink()
            p.with_name("aside").rename(p)
    x_outcome._no_link(None)
    store = tmp_path / "real/cache/xview3_tlabels"
    (store / "open_y").rename(store / "y_aside")
    (store / "OPEN_y").symlink_to("y_aside", target_is_directory=True)
    with pytest.raises(xrun.RunRefused, match="^cache/xview3_tlabels/OPEN_y is a link or lies behind one"):
        x_outcome._no_link(None)
    (store / "OPEN_y").unlink()
    (store / "y_aside").rename(store / "open_y")
    (store / "latest").symlink_to("open_y", target_is_directory=True)  # a link of any other name
    with pytest.raises(xrun.RunRefused, match="^cache/xview3_tlabels/latest is a link or lies behind one"):
        x_outcome._no_link(None)
    (store / "latest").unlink()
    (store / "open_x").rename(store / "x_aside")  # a later opening without a store of its own reads that of y
    for name in ("open_y", "OPEN_y"):
        (store / "open_y").rename(store / "y_aside")
        (store / name).symlink_to("y_aside", target_is_directory=True)
        with pytest.raises(xrun.RunRefused, match=f"^cache/xview3_tlabels/{name} is a link or lies behind one"):
            x_outcome._no_link(None)
        (store / name).unlink()
        (store / "y_aside").rename(store / "open_y")
    x_outcome._no_link(None)


def test_the_link_check_comes_right_after_the_token(monkeypatch):
    """x_outcome.start: _no_link right after the token, before the checks of the logs, of phase 1 and of T, so that a
    refused link leaves even the phase-1 caches unhashed (INTERFACES.md section 20.29)."""
    calls = []
    ctx = SimpleNamespace(gate=0)
    monkeypatch.setattr(x_outcome.x_phase2, "_preflight", lambda *a: calls.append("preflight") or ctx)
    monkeypatch.setattr(x_outcome.xguard, "current_token", lambda *a, **k: calls.append("token") or "token")
    for name in ("_logs_state", "_phase1_state", "_t_complete"):
        monkeypatch.setattr(x_outcome.x_phase2, name, lambda ctx, name=name: calls.append(name))

    def no_link(token):
        calls.append("no_link")
        raise xrun.RunRefused("a link")
    monkeypatch.setattr(x_outcome, "_no_link", no_link)
    with pytest.raises(xrun.RunRefused, match="^a link$"):
        x_outcome.start(None, None, None, {})
    assert calls == ["preflight", "token", "no_link"]
