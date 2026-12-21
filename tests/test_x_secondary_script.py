"""scripts/x_secondary.py (code round R8a of xview3_dev/PHASE2_PLAN.md, P2-12; DEC33; R8A_SHEET.md sections 6, 8 and 9;
X01 to X09 of design note 4 without X08): the secondary and exploratory analyses from earlier result files, records
and sealed caches to result files and records behind the outcome guard.

The world is that of tests/test_x_table1_script.py after its five commands (world R in place of W20, the family with
200 draws), with the records that the items read and that this world lacks put in by hand. Small stand-ins take the
place of the twelve item functions of sarscreen.xp2secondary and keep what they are given. The last part runs the
commands behind the real guard, token and start in the raster world of tests/test_x_calib_script.py: once with the
stand-ins, once with the item functions themselves at 200 draws (skipped while they are the stubs of the build;
R8A_SHEET.md section 9). No torch, no network.
"""

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import test_x_calib_script as cs
import test_x_phase2_script as ps
import test_x_table1_script as t1
import test_x_tcachelist as tl
import test_x_tlabels_script as lt
import x_cachelist
import x_calib
import x_outcome
import x_secondary
import x_table1
import x_tcachelist as tcl
import x_timing
from sarscreen import rule_v3, xguard, xp1cache, xp2calib, xp2run, xp2secondary, xphase1, xrun, xstats
from sarscreen.xtypes import SceneGeometry, ValidityGrid
from test_x_calib_script import G2, larger_d, made as files_r, refused, route, stopped  # noqa: F401
from test_x_table1_script import calibrated, made, world_r  # noqa: F401
from test_x_tlabels_script import opened  # noqa: F401
from test_xp2calib import D, G, T

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (PROJECT / "scripts/x_secondary.py").read_text(encoding="utf-8")
#: the record kinds of code round R8a in their order, written out (critic L: not derived from COMMANDS)
KINDS = ("secondary_designs", "secondary_locations", "secondary_detection", "secondary_rule_a", "secondary_ak",
         "secondary_losses", "secondary_g1", "secondary_f1", "secondary_regions", "secondary_far", "exploratory_cells",
         "secondary_frontier")
SUBS = ("designs", "locations", "detection", "rule-a", "ak", "losses", "g1", "f1", "regions", "far", "cells",
        "frontier")
KIND = dict(zip(SUBS, KINDS))
ITEM = dict(zip(SUBS, ("run_designs", "run_locations", "run_detection", "run_rule_a", "run_ak", "run_losses", "run_g1",
                       "run_f1", "run_regions", "run_far", "run_cells", "run_frontier")))
FILE = {s: f"{KIND[s]}.json" for s in SUBS}
OUT = f"results/xview3/open_{G[:12]}"
TH, DE, GV, ROWS, MATCH, F1, E1 = ("thresholds.json", "designs.json", "gate_v.json", "table1_rows.json",
                                   "table1_match.json", "official_f1.json", "e1.json")
#: {subcommand: {record kind: the result files that it reads}} beside the decisions record, which every one needs
NEEDS = {"designs": {"designs": [TH, DE], "gate_v": [GV], "table1_rows": [ROWS]},
         "locations": {"designs": [TH, DE], "table1_rows": [ROWS]},
         "detection": {"designs": [TH], "table1_match": [MATCH]}, "rule-a": {"designs": [TH]},
         "ak": {"table1_rows": [ROWS], "e1": [E1]}, "losses": {"designs": [TH], "table1_rows": [ROWS], "e1": [E1]},
         "g1": {}, "f1": {"designs": [TH], "table1_f1": [F1]},
         "regions": {"designs": [TH, DE], "table1_rows": [ROWS]}, "far": {"e1": [E1], "table1_rows": [ROWS]},
         "cells": {}, "frontier": {"table1_rows": [ROWS]}}
MAKER = {"designs": "x_calib.py designs", "e1": "x_calib.py e1", "table1_rows": "x_table1.py rows",
         "table1_match": "x_table1.py match", "table1_f1": "x_table1.py f1"}
#: the records beside those of NEEDS whose SHA-256 a record holds
MORE = {"ak": ["t_item15", "t_item8_completion", "phase1.pass_b", "phase1.item15"], "g1": ["phase1.g1"],
        "regions": ["locations"], "far": ["t_item15"]}
T_ID = t1.T_ID
KILL_AT, SOON, NOW = "2026-12-20T12:10:00Z", "2026-12-20T12:30:00Z", cs.LATER

# what the items read and the world of tests/test_x_calib_script.py lacks, by hand
G1 = {"kind": "g1", "verdict": "pass", "gate": {"pass": True, "smr": 0.04}, "descriptive": {"i_marginal": {},
      "ii_db": {}}, "descriptive_never_gates": True, "max_kept": 0.5, "target_smr": 0.05, "grouping": "primary",
      "ship_set": "ship", "label_errors_excluded": True, "n_units": 44, "rule_version": "4.0"}  # xphase1.g1_record
ITEM15_D = {"kind": "item15", "item15": {"item": 15, "details": {"total": {"units": 1, "ships": 2}}}}
ITEM15_T = {"total": {"units": 0, "ships": 0}}
SEC13 = {s: {"n_ships": 2, "n_far": 1} for s in T}
COUNTS_D = {"n_units": 4, "n_ak_units": 1, "n_no_sea_units": 0}
COUNTS_T = {"n_cells": 4, "n_units": 3, "n_ak_units": 0, "n_no_sea_units": 1, "n_land": 2}
N_DISTANCE = 3


def argv(sub, *more):
    return [sub, *(("--b", 2000) if sub in ("detection", "all") else ()), *more]


@pytest.fixture(scope="module")
def decided(calibrated, tmp_path_factory):  # noqa: F811
    """(project, phase1 section) after the five commands of x_table1.py (no kill), with the t_item8_completion counts
    and the t_item15 record of this opening in the phase2 section and G1, item 15 and the pass_b counts in phase 1."""
    top = tmp_path_factory.mktemp("x_secondary")
    with pytest.MonkeyPatch.context() as mp:
        t1.few(mp)
        w = t1.tabled(calibrated, top / "proj", mp)
        assert [w.run(c) for c in t1.COMMANDS] == [0] * 5, w.section()["events"][3:]
        assert (w.record("decisions")["k2"], w.record("decisions")["utc"]) == (False, cs.NOON)
        t1.edit(lambda s: s.update({tcl.gen_key("t_item8_completion", 1): {
            sid: {"scene": sid, "counts": dict(COUNTS_T)} for sid in T}, "t_item15": {G: {
                "utc": cs.NOON, "item15": ITEM15_T, "secondary13": SEC13}}}))
    phase1 = json.loads(json.dumps(calibrated[1]))
    phase1.update(g1=G1, item15=ITEM15_D)
    for sid in D:
        phase1["pass_b"][sid].update(COUNTS_D)
    phase1["events"][1]["cache_hashes"]["records"] = {"phase1.g1": x_cachelist.record_sha256(G1)}
    yield w.proj, phase1
    tl._set_modes(top, 0o644, 0o755)


def by_hand(mp, w):
    """Stand-ins for the twelve item functions: each keeps its arguments in ``w.seen`` and its name in ``w.order`` and
    gives {"item": its name, "per_t_scene": {"t03": 1}} (a result file may key numbers by T scene); the cell caches
    of this world are bytes, so what exploratory 2 reads from them is a stand-in too."""
    w.seen, w.order = {}, []
    for name in ITEM.values():
        mp.setattr(xp2secondary, name, lambda *a, _n=name: w.seen.__setitem__(_n, a) or w.order.append(_n) or {
            "item": _n, "per_t_scene": {"t03": 1}})
    mp.setattr(x_secondary, "_cell_inputs", lambda ctx, token, store: ("cells", "entering", "ships", "geo"))


def secondary(source, proj, mp):
    """A copy of a world with x_secondary.py behind ``run``, G0-X item 11 of T in the context and the stand-ins."""
    w = cs.copied(*source, proj, mp)
    w.run = lambda *a: x_secondary.main([str(x) for x in a], project=proj)
    real = w.start

    def start(args, project, log, env):
        ctx, token = real(args, project, log, env)
        ctx.t_log["g0x"]["labels"]["public"]["results"].append(
            {"item": 11, "check": "", "details": {"n_distance_placeholder": N_DISTANCE}})
        return ctx, token
    mp.setattr(x_outcome, "start", start)
    by_hand(mp, w)
    return w


@pytest.fixture
def w(decided, tmp_path, monkeypatch):
    yield secondary(decided, tmp_path / "proj", monkeypatch)
    tl._set_modes(tmp_path, 0o644, 0o755)


def result(w, sub, gate=G):
    return json.loads((w.folder(gate) / FILE[sub]).read_text(encoding="utf-8"))


def fail_on_labels(mp):
    t1.no_labels(mp)
    mp.setattr(x_outcome, "results", lambda *a: pytest.fail("a result file was read"))


# ------------------------------------------------------------------ names and the command line


def test_the_twelve_kinds_their_commands_and_the_kills():
    assert KINDS == xrun.R8A_RECORD_KINDS == xp2secondary.KINDS == tuple(x_secondary.SUBCOMMANDS.values())
    assert tuple(x_secondary.SUBCOMMANDS) == SUBS and len(set(KINDS)) == 12
    assert {k: x_outcome.COMMANDS[k] for k in KINDS} == {k: f"x_secondary.py {s}" for s, k in KIND.items()}
    assert {k: xp2secondary.FILES[k] for k in KINDS} == {k: f"{k}.json" for k in KINDS}
    assert x_secondary.KILLS == {x_table1.DECISIONS: "k2", x_timing.DECISIONS: "k1_kill"} == {
        "decisions": "k2", "timing_decisions": "k1_kill"}
    assert xp2secondary.DETECTION_B == (10_000, 2_000) and rule_v3.BOOTSTRAP_B == 10_000


def test_the_command_line(tmp_path, capsys):
    """--b only on detection and all, there required and one of 10,000 and 2,000 (DEC33 item 7); refused by the parser
    itself, before the project is looked at."""
    p = x_secondary._parser()
    for bad in ([], ["stages"], ["detection"], ["all"], ["detection", "--b", "5000"], ["all", "--b", "1000"],
                ["detection", "--b", "x"], ["designs", "--b", "2000"], ["cells", "--b", "10000"],
                ["far", "--B", "2000"], ["g1", "x"], ["ak", "--go-ahead-after-kill"]):
        with pytest.raises(SystemExit) as e:
            p.parse_args(bad)
        assert e.value.code == 2 and x_secondary.main(bad, project=tmp_path) == 2, bad
        assert "error:" in capsys.readouterr().err
    assert x_secondary.main(["--help"], project=tmp_path) == 0 and list(tmp_path.iterdir()) == []
    for sub in (*SUBS, "all"):
        args = p.parse_args([str(a) for a in argv(sub)])
        assert (args.cmd, getattr(args, "b", None), args.go_ahead_after_kill, args.root) == (
            sub, 2000 if sub in ("detection", "all") else None, None, None)
    assert p.parse_args(["all", "--b", "10000", "--go-ahead-after-kill", SOON]).go_ahead_after_kill == SOON
    assert p.parse_args(["detection", "--b", "10000"]).b == 10_000


@pytest.mark.parametrize("sub", [*SUBS, "all"])
def test_every_command_starts_with_the_real_freeze_check(tmp_path, capsys, sub):
    """Nothing is replaced here: a project without the frozen files is refused and gets no file."""
    assert x_secondary.main([str(a) for a in argv(sub)], project=tmp_path) == 2
    assert capsys.readouterr().err and list(tmp_path.iterdir()) == []


def test_the_source():
    tree = ast.parse(SOURCE)
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body")
    assert ast.unparse(body.body[0]) == "xroot.verify_freeze(project)"
    assert "xroot.data_root(None)" in ast.get_docstring(tree)
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120
    low = SOURCE.lower()
    assert not [w for w in ("reject", "significant", "\u2014") if w in low] and not T_ID.search(SOURCE)
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"replace_bytes", "append_event", "unlink", "rename", "replace", "write_once", "write_text"} & names


# ------------------------------------------------------------------ the import graph of the timing day (section 4)


def imported(path: Path) -> set:
    """The names of the modules that a file imports, every import statement (also inside a function)."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[1] if a.name.startswith("sarscreen.") else a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if n.level or mod == "sarscreen":  # from . import x, from .x import y, from sarscreen import x
                out |= {a.name for a in n.names} | ({mod.split(".")[-1]} if mod and mod != "sarscreen" else set())
            else:
                out.add(mod.split(".")[1] if mod.startswith("sarscreen.") else mod.split(".")[0])
    return out


def reachable(project: Path, start: str) -> set:
    """The project's own modules and scripts that ``start`` reaches through its imports, transitively."""
    files = {p.stem: p for folder in (project / "scripts", project / "src" / "sarscreen") for p in folder.glob("*.py")}
    seen, todo = set(), [Path(start).stem]
    while todo:
        name = todo.pop()
        if name in seen or name not in files:
            continue
        seen.add(name)
        todo += sorted(imported(files[name]))
    return seen


def test_the_timing_script_reaches_no_secondary_or_report_code():
    scripts, src = ({p.stem for p in (PROJECT / f).glob("*.py")} for f in ("scripts", "src/sarscreen"))
    assert not scripts & src  # one name, one file
    got = reachable(PROJECT, "scripts/x_timing.py")
    assert {"x_timing", "x_outcome", "x_table1", "x_calib", "x_phase2", "xp2calib", "xp2table", "xrun", "x_holds",
            "x_g0x", "timing", "xmask"} <= got
    assert not {"xp2secondary", "x_secondary", "xp2report", "x_report", "x_tcheck"} & got


def test_the_walk_follows_imports_in_functions_and_relative_ones(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src" / "sarscreen").mkdir(parents=True)
    for rel, text in (("scripts/a.py", "import b\n"), ("scripts/b.py", "def f():\n    from sarscreen import c\n"),
                      ("src/sarscreen/c.py", "from . import d\nfrom .e import x\n"), ("src/sarscreen/d.py", ""),
                      ("src/sarscreen/e.py", "import sarscreen.f\n"), ("src/sarscreen/f.py", "import numpy\n"),
                      ("src/sarscreen/g.py", "")):
        (tmp_path / rel).write_text(text, encoding="utf-8")
    assert reachable(tmp_path, "scripts/a.py") == {"a", "b", "c", "d", "e", "f"}


# ------------------------------------------------------------------ the frame


@pytest.mark.parametrize("sub", SUBS)
def test_the_order_of_every_command(w, sub):
    def spy(mod, name, what):
        real = getattr(mod, name)
        w.mp.setattr(mod, name, lambda *a, **k: w.calls.append(what(*a, **k)) or real(*a, **k))
    spy(xrun, "start_guard", lambda path, n, *, step: (path, n, step))
    spy(x_secondary, "_go_ahead", lambda ctx: "kill check")
    spy(x_secondary, "_detection_b", lambda ctx, b: ("B", b))
    spy(xp2calib, "require_gate_v", lambda token, section: "gate V")
    spy(x_calib, "_refuse_second", lambda ctx, token, kind: kind)
    spy(x_outcome, "results", lambda ctx, token, wanted: {k: list(v) for k, v in wanted.items()})
    spy(x_calib, "joined", lambda ctx, token: "labels")
    spy(x_calib, "_write", lambda token, contents: list(contents))
    spy(x_calib, "_record", lambda ctx, token, kind, **f: "record")
    spy(xp2run.Phase2Log, "write_summary", lambda log, title, lines: title)
    assert w.run(*argv(sub)) == 0
    assert w.calls == ["freeze", "start", (xp2run.results_root(), 16 * 1024 ** 2, sub), "kill check",
                       *([("B", 2000)] if sub == "detection" else []), "gate V", KIND[sub],
                       {"decisions": [], **NEEDS[sub]}, *(["labels"] if sub != "g1" else []), [FILE[sub]], "record",
                       f"x_secondary {sub}"]
    assert w.order == [ITEM[sub]]


@pytest.mark.parametrize("sub", SUBS)
def test_each_command_writes_its_file_and_one_record_and_runs_once(w, capsys, sub):
    """X01: the file, then one record with its SHA-256, the inputs and the SHA-256 of every file and record read."""
    assert w.run(*argv(sub)) == 0
    p, sec = w.folder() / FILE[sub], w.section()
    rec = w.record(KIND[sub])
    assert result(w, sub) == {"item": ITEM[sub], "per_t_scene": {"t03": 1}}
    assert rec["files"] == {f"{OUT}/{FILE[sub]}": {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}}
    assert (rec["gate_report_sha256"], rec["inputs"]["token"]["gate_report_sha256"]) == (G, G)
    assert rec["inputs"]["phase1_verification_index"] == 1
    if sub != "g1":
        assert rec["inputs"]["t_label_opening"] == G
    assert rec["inputs"]["files_read"] == {f"{OUT}/{n}": xrun.sha256_file(w.folder() / n)
                                           for names in NEEDS[sub].values() for n in names}

    def record(name):
        if name.startswith("phase1."):
            return w.phase1[name[7:]]
        return sec[tcl.gen_key(name, 1)] if name == "t_item8_completion" else sec[name] if name == "locations" else \
            sec[name][G]
    assert rec["inputs"]["records_read"] == {n: x_cachelist.record_sha256(record(n)) for n in [
        "decisions", *NEEDS[sub], *MORE.get(sub, [])]}
    assert ("B" in rec, rec.get("B")) == ((True, 2000) if sub == "detection" else (False, None))
    assert "go_ahead_after_kill" not in rec and w.order == [ITEM[sub]]
    refused(w, capsys, f"the {KIND[sub]} record of this opening stands already: the results of an opening are never "
                       f"overwritten ({OUT}/{FILE[sub]})", *argv(sub))
    assert w.order == [ITEM[sub]]


def test_every_item_gets_what_it_reads(w):
    """The parsed files, the records and the readers of the labels and of the sealed caches."""
    assert w.run(*argv("all")) == 0
    s, sec, files = w.seen, w.section(), {n: json.loads((w.folder() / n).read_text()) for n in (
        TH, DE, GV, ROWS, MATCH, F1, E1)}
    j = s["run_designs"][1]
    for name, args in s.items():
        assert args[0].gate_report_sha256 == G and (name == "run_g1" or args[1].table.scenes == (*D, *T)), name
    assert s["run_designs"][2:] == (files[TH], files[DE], files[GV], files[ROWS])
    assert s["run_locations"][2:] == (files[TH], files[DE], files[ROWS])
    th, scenes, match, b = s["run_detection"][2:]
    assert (th, list(scenes), match, b) == (files[TH], [*T], files[MATCH], 2000)
    th, groups_b = s["run_rule_a"][2:]
    cx3 = [k for k, c in enumerate(j.table.cx3_of_scene) if c]
    assert th == files[TH] and sorted(groups_b) == cx3 and cx3
    assert {status for _, status in groups_b.values()} <= set(xp1cache.GROUP_B_STATUSES)
    assert s["run_ak"][2:] == (files[ROWS], files[E1], {sid: COUNTS_D for sid in D}, {sid: COUNTS_T for sid in T},
                               ITEM15_D, ITEM15_T)
    assert s["run_losses"][2:] == (files[TH], files[ROWS], files[E1])
    assert s["run_g1"][1:] == (G1, x_cachelist.record_sha256(G1))
    th, scenes, contours, official, n = s["run_f1"][2:]
    assert (th, list(scenes), list(contours), official, n) == (files[TH], [*T], [*T], files[F1], N_DISTANCE)
    for sid in T:
        np.testing.assert_array_equal(contours[sid], t1.table.caches_r(sid)[0]["official"][0]["contour_rc"])
    assert s["run_regions"][2:] == (files[TH], files[DE], files[ROWS], sec["locations"])
    (row9,) = [r for r in files[ROWS]["rows"] if r["row"] == "9" and r["alpha"] == 0.05]
    want = {n: {k: p[k] for k in ("smr", "smr_open_sea", "smr_coastal")} for n, p in (
        ("e1", files[E1]["pooled"]), ("row_9_b_prime", row9["pooled"]))}
    assert s["run_far"][2:] == (SEC13, want)
    assert s["run_cells"][2:] == ("cells", "entering", "ships", "geo")
    assert s["run_frontier"][2:] == (files[ROWS],)


def test_the_calibration_draws_need_no_argument(w):
    """B 10,000 inside the items (rule_v3.BOOTSTRAP_B); only the detection item is given the B of --b."""
    assert w.run(*argv("all")) == 0
    for name, args in w.seen.items():
        given = [a for a in args if isinstance(a, int) and not isinstance(a, bool) and a in (2000, 10_000)]
        assert given == ([2000] if name == "run_detection" else []), name


# ------------------------------------------------------------------ all, and the way on after an interruption (X02)


def test_all_runs_the_items_in_order_and_skips_what_stands(w, capsys):
    assert w.run("designs") == w.run(*argv("detection")) == 0
    w.order.clear()
    before = {n: (w.folder() / FILE[n]).stat().st_mtime_ns for n in ("designs", "detection")}
    capsys.readouterr()
    assert w.run(*argv("all")) == 0
    out = capsys.readouterr().out
    assert w.order == [ITEM[s] for s in SUBS if s not in ("designs", "detection")]
    assert all(w.record(k) for k in KINDS) and {n: (w.folder() / FILE[n]).stat().st_mtime_ns for n in before} == before
    lines = t1.summary(w).split("x_secondary all (")[1].strip().splitlines()[1:]
    assert lines == [f"{k}: {'stands already' if k in ('secondary_designs', 'secondary_detection') else 'written'}"
                     for k in KINDS]
    assert "secondary_designs: stands already" in out
    w.order.clear()
    assert w.run(*argv("all")) == 0 and w.order == []
    assert t1.summary(w).split("x_secondary all (")[-1].strip().splitlines()[1:] == [
        f"{k}: stands already" for k in KINDS]


def test_all_after_an_interruption_finishes_the_rest_without_remaking_a_done_item(w):
    with w.mp.context() as mp:
        def interrupted(*a):
            raise KeyboardInterrupt
        mp.setattr(xp2secondary, "run_ak", interrupted)
        assert w.run(*argv("all")) == 3
    done = SUBS[:SUBS.index("ak")]
    assert [s for s in SUBS if w.record(KIND[s])] == list(done)
    assert w.section()["events"][-1]["kind"] == "interrupted" and not (w.folder() / FILE["ak"]).exists()
    before = {s: (w.folder() / FILE[s]).stat().st_mtime_ns for s in done}
    w.order.clear()
    assert w.run(*argv("all")) == 0
    assert w.order == [ITEM[s] for s in SUBS[len(done):]] and all(w.record(k) for k in KINDS)
    assert {s: (w.folder() / FILE[s]).stat().st_mtime_ns for s in done} == before


def test_all_stands_a_kind_only_on_a_record_of_this_opening(w):
    """Review finding RD-3: records of designs and detection of an earlier opening (G2, the same B) do not stand for
    this one; all writes every kind here, each with its record and file."""
    earlier = {"utc": "2026-12-20T11:00:00Z", "files": {}}
    t1.edit(lambda s: s.update(secondary_designs={G2: earlier}, secondary_detection={G2: {**earlier, "B": 2000}}))
    assert w.run(*argv("all")) == 0
    assert w.order == [ITEM[s] for s in SUBS]
    assert all(w.record(KIND[s]) and (w.folder() / FILE[s]).is_file() for s in SUBS)
    lines = t1.summary(w).split("x_secondary all (")[1].strip().splitlines()[1:]
    assert lines == [f"{k}: written" for k in KINDS]
    assert w.section()["secondary_designs"][G2] == earlier


# ------------------------------------------------------------------ order and earlier results (X03, X04)


@pytest.mark.parametrize("sub", [*SUBS, "all"])
def test_nothing_runs_before_the_decisions_record_of_table_1(w, capsys, sub):
    """X03: refused before a label or a result file is read, naming the command that makes the record."""
    t1.edit(lambda s: s.pop("decisions") and None)
    t1.no_labels(w.mp)
    refused(w, capsys, "no decisions record of this opening of the guard: run x_table1.py decide first", *argv(sub))
    assert w.order == []


@pytest.mark.parametrize("sub, kind", [(s, k) for s in SUBS for k in NEEDS[s] if k != "gate_v"])
def test_a_missing_record_is_refused_with_the_command_that_makes_it(w, capsys, sub, kind):
    t1.edit(lambda s: s.pop(kind) and None)
    t1.no_labels(w.mp)
    refused(w, capsys, f"no {kind} record of this opening of the guard: run {MAKER[kind]} first", *argv(sub))


@pytest.mark.parametrize("sub", ["ak", "far"])
def test_a_missing_t_item15_record_is_refused_before_labels_are_read(w, capsys, sub):
    t1.edit(lambda s: s.pop("t_item15") and None)
    t1.no_labels(w.mp)
    refused(w, capsys, "no t_item15 record of this opening of the guard: run x_tlabels.py item15-t first", sub)


@pytest.mark.parametrize("missing, text", [
    ("table1_f1", "no table1_f1 record of this opening of the guard: run x_table1.py f1 first"),
    ("t_item15", "no t_item15 record of this opening of the guard: run x_tlabels.py item15-t first")])
def test_all_looks_for_the_records_of_every_kind_before_its_first_file(w, capsys, missing, text):
    """Review finding RD-1: a record that only a later kind needs (f1: table1_f1; ak and far: t_item15) is missing, so
    all is refused before the first kind: exit 2, no file and no record (``refused``), no item run."""
    t1.edit(lambda s: s.pop(missing) and None)
    refused(w, capsys, text, *argv("all"))
    assert w.order == []


@pytest.mark.parametrize("sub", SUBS)
def test_every_command_waits_for_gate_v(w, capsys, sub):
    t1.no_labels(w.mp)
    t1.edit(lambda s: s["gate_v"][G].update(passed=False, recheck_clean=True))
    refused(w, capsys, "did not pass", *argv(sub))
    t1.edit(lambda s: s.pop("gate_v"))
    refused(w, capsys, "run x_calib.py gate-v first", *argv(sub))


def test_all_waits_for_gate_v_before_it_looks_for_the_records_of_every_kind(w, capsys):
    """Check finding CF2-1: gate V did not pass and no decisions record stands (a gate_v_failed stop released without
    accept-v), so all is refused as each command is, naming gate V before the missing record; nothing is written."""
    t1.no_labels(w.mp)
    t1.edit(lambda s: s["gate_v"][G].update(passed=False, recheck_clean=True) or s.pop("decisions") and None)
    refused(w, capsys, "did not pass", *argv("all"))
    assert w.order == []


@pytest.mark.parametrize("fault", ["changed", "missing"])
@pytest.mark.parametrize("sub, name", [("designs", GV), ("locations", DE), ("detection", MATCH), ("ak", E1),
                                       ("f1", F1), ("frontier", ROWS), ("losses", TH)])
def test_a_changed_or_missing_earlier_file_is_a_stop_a_hold_and_the_way_back(w, capsys, sub, name, fault):
    """X04 (DEC29 item 4): the stop result_file_changed, its hold, the file put back, the release, the same command."""
    p = w.folder() / name
    good = p.read_bytes()
    if fault == "changed":
        p.write_bytes(good[:-2] + bytes([good[-2] ^ 1]) + good[-1:])
    else:
        p.unlink()
    with w.mp.context() as mp:
        t1.no_labels(mp)
        event = stopped(w, *argv(sub))
        assert event["reason"] == "result_file_changed" and name in event["message"]
        assert [f["name"] for f in event["files"]] == [f"{OUT}/{name}"]
        assert w.record(KIND[sub]) is None and not (w.folder() / FILE[sub]).exists()
        for other in (sub, "g1", "all"):
            refused(w, capsys, "open driver hold", *argv(other))
    p.write_bytes(good)
    w.release()
    assert w.run(*argv(sub)) == 0 and w.record(KIND[sub]) and w.order == [ITEM[sub]]


@pytest.mark.parametrize("sub", ["designs", "detection", "g1"])
def test_a_leftover_with_other_bytes_is_never_replaced(w, capsys, sub):
    (w.folder() / FILE[sub]).write_text("{}\n")
    refused(w, capsys, f"{FILE[sub]} exists", *argv(sub))


# ------------------------------------------------------------------ the detection B (X05, DEC33 item 7)


def test_the_detection_b_is_in_the_record_and_the_summary(w):
    assert w.run("detection", "--b", 10000) == 0
    assert w.record("secondary_detection")["B"] == 10_000 and w.seen["run_detection"][-1] == 10_000
    assert "detection intervals at B 10000" in t1.summary(w)


def test_another_detection_b_than_that_of_this_opening_is_refused(w, capsys):
    assert w.run("detection", "--b", 2000) == 0
    for other in (("detection", "--b", 10000), ("all", "--b", 10000)):
        refused(w, capsys, f"--b 10000: the detection B in force is 2000, of the secondary_detection record of the "
                           f"opening {G[:12]} ({cs.NOON}); it is never changed (DEC33 item 7)", *other)
    assert w.order == ["run_detection"]
    assert w.run("all", "--b", 2000) == 0 and len(w.order) == 12


def test_another_detection_b_than_that_of_an_earlier_opening_is_refused(w, capsys):
    t1.edit(lambda s: s.update(secondary_detection={G2: {"utc": "2026-12-20T11:00:00Z", "B": 10_000, "files": {}}}))
    t1.no_labels(w.mp)
    for other in (("detection", "--b", 2000), ("all", "--b", 2000)):
        refused(w, capsys, f"--b 2000: the detection B in force is 10000, of the secondary_detection record of the "
                           f"opening {G2[:12]} (2026-12-20T11:00:00Z)", *other)


def test_the_b_of_an_earlier_opening_is_kept(w):
    t1.edit(lambda s: s.update(secondary_detection={G2: {"utc": "2026-12-20T11:00:00Z", "B": 10_000, "files": {}}}))
    assert w.run("detection", "--b", 10000) == 0 and w.record("secondary_detection")["B"] == 10_000
    assert w.section()["secondary_detection"][G2]["B"] == 10_000


# ------------------------------------------------------------------ after a kill (decision 20; DEC33 item 11)


def k2(s):
    s["decisions"][G]["k2"] = True  # x_table1.py decide at NOON


def k1(s):  # an earlier opening, at KILL_AT
    s["timing_decisions"] = {G2: {"utc": KILL_AT, "k1_kill": True}, "0" * 64: {"utc": SOON, "k1_kill": False}}


KILL_TEXT = {"k2": f"the decisions record of the opening {G[:12]} holds a kill (k2, {cs.NOON})",
             "k1": f"the timing_decisions record of the opening {G2[:12]} holds a kill (k1_kill, {KILL_AT})"}


@pytest.mark.parametrize("sub", [*SUBS, "all"])
@pytest.mark.parametrize("kill", ["k2", "k1"])
def test_after_a_kill_every_command_waits_for_the_go_ahead(w, capsys, sub, kill):
    """Refused right after the start: no result file, record or label read."""
    t1.edit(k2 if kill == "k2" else k1)
    cs.at(w.mp, NOW)
    fail_on_labels(w.mp)
    refused(w, capsys, f"{KILL_TEXT[kill]}: after a kill every x_secondary.py command needs the author's go-ahead, "
                       f"--go-ahead-after-kill YYYY-MM-DDTHH:MM:SSZ later than it (decision 20)", *argv(sub))
    assert w.calls == ["freeze", "start"] and w.order == []


@pytest.mark.parametrize("given, text", [
    (cs.NOON, f"--go-ahead-after-kill {cs.NOON} is not later than the latest kill: {KILL_TEXT['k1']}"),
    ("2026-12-20T12:05:00Z", f"is not later than the latest kill: {KILL_TEXT['k1']}"),
    (KILL_AT, f"--go-ahead-after-kill {KILL_AT} is not later than the latest kill"),
    ("2026-12-20T13:00:01Z", "--go-ahead-after-kill 2026-12-20T13:00:01Z lies in the future"),
    ("2026-12-20 12:30:00", "--go-ahead-after-kill:"), ("2026-12-20T12:30:00+00:00", "--go-ahead-after-kill:")])
def test_a_go_ahead_must_follow_the_latest_kill_and_not_lie_in_the_future(w, capsys, given, text):
    t1.edit(lambda s: k2(s) or k1(s))
    cs.at(w.mp, NOW)
    fail_on_labels(w.mp)
    for sub in ("designs", "all"):
        refused(w, capsys, text, *argv(sub, "--go-ahead-after-kill", given))


def test_a_go_ahead_without_a_kill_is_refused(w, capsys):
    cs.at(w.mp, NOW)
    fail_on_labels(w.mp)
    refused(w, capsys, "--go-ahead-after-kill: no kill is recorded", *argv("g1", "--go-ahead-after-kill", SOON))


@pytest.mark.parametrize("given", [SOON, NOW])
def test_the_go_ahead_goes_into_every_record_and_summary(w, given):
    t1.edit(lambda s: k2(s) or k1(s))
    cs.at(w.mp, NOW)
    assert w.run("g1", "--go-ahead-after-kill", given) == 0
    assert w.run(*argv("all", "--go-ahead-after-kill", given)) == 0
    assert {k: w.record(k)["go_ahead_after_kill"] for k in KINDS} == dict.fromkeys(KINDS, given)
    text = t1.summary(w)
    assert text.count(f"after the recorded kill, with the author's go-ahead of {given}") == 12


def test_a_kill_without_true_is_no_kill(w):
    t1.edit(lambda s: s["decisions"][G].update(k2="yes") or s.update(timing_decisions={G2: {"utc": KILL_AT}}))
    cs.at(w.mp, NOW)
    assert w.run("g1") == 0 and "go_ahead_after_kill" not in w.record("secondary_g1")


# ------------------------------------------------------------------ errors and texts


@pytest.mark.parametrize("sub", ["designs", "detection", "g1", "far", "cells"])
def test_an_identity_mismatch_is_an_internal_error_with_nothing_written(w, capsys, sub):
    def mismatch(*a):
        raise xp2secondary.IdentityMismatch("the sums 0.4 and 0.41 of t03 differ")
    w.mp.setattr(xp2secondary, ITEM[sub], mismatch)
    capsys.readouterr()
    assert w.run(*argv(sub)) == 3
    event, said = w.section()["events"][-1], "".join(capsys.readouterr())
    assert (event["kind"], event["step"]) == ("internal_error", sub) and "IdentityMismatch" in event["message"]
    assert not T_ID.search(json.dumps(event) + said) and "0.41" not in json.dumps(event) + said
    assert w.record(KIND[sub]) is None and not (w.folder() / FILE[sub]).exists()
    assert not xp2run.Phase2Log().open_holds()


def test_no_t_scene_is_named_in_a_record_a_summary_or_a_printed_line(w, capsys):
    capsys.readouterr()
    assert w.run(*argv("all")) == 0
    said = "".join(capsys.readouterr())
    assert all(T_ID.search((w.folder() / FILE[s]).read_text()) for s in SUBS)
    text = json.dumps([w.record(k) for k in KINDS]) + t1.summary(w) + said
    assert all(f"x_secondary {s} (" in text for s in (*SUBS, "all")) and not T_ID.search(text)


def test_too_little_disk_is_a_pause_at_the_start_and_before_the_file(w, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * 1024 ** 3)
        t1.no_labels(mp)
        assert w.run("designs") == 3 and w.section()["events"][-1]["kind"] == "disk_pause" and w.order == []
        free = iter([500 * 1024 ** 3, 60 * 1024 ** 3])
        mp.setattr(xrun, "FREE_DISK_READER", lambda p: next(free))
        assert w.run("g1") == 3
    event = w.section()["events"][-1]
    assert (event["kind"], event["guard"], event["step"]) == ("disk_pause", "pre_write", "result files")
    assert w.record("secondary_g1") is None and not (w.folder() / FILE["g1"]).exists()
    assert not xp2run.Phase2Log().open_holds() and w.run("g1") == 0


# ------------------------------------------------------------------ the cells of exploratory 2


def test_the_cells_that_enter_exploratory_2():
    """Inside a unit and with one block not in N (rule section 11, exploratory 2); counted here by plain loops."""
    geom = SceneGeometry(scene_id="d00", split="validation", H=1600, W=800, geotransform=(0, 1, 0, 0, 0, -1), epsg=4326)
    n = np.ones((100, 50), bool)
    for r, c in ((0, 0), (30, 49), (60, 10), (24, 24), (25, 25)):
        n[r, c] = False
    um = np.array([[True], [False]])
    v = ValidityGrid(valid_count=np.zeros((100, 50), np.int32), N=n, unit_mask=um,
                     rblock_raw=np.zeros((2, 1), np.int32))
    for cell in (400, 160):
        want = np.zeros((1600 // cell, 800 // cell), bool)
        for r in range(want.shape[0]):
            for c in range(want.shape[1]):
                blocks = [n[br, bc] for br in range(r * cell // 16, (r + 1) * cell // 16)
                          for bc in range(c * cell // 16, (c + 1) * cell // 16)]
                want[r, c] = um[r * cell // 800, c * cell // 800] and not all(blocks)
        got = x_secondary._entering(v, geom, cell)
        assert got.dtype == bool and got.shape == want.shape
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(x_secondary._entering(v, geom, 400), [[1, 0], [0, 1], [0, 0], [0, 0]])
    assert np.flatnonzero(x_secondary._entering(v, geom, 160)).tolist() == [0, 12, 19]


# ------------------------------------------------------------------ the raster world with the real token


def sec_run(w, *a):
    return x_secondary.main([str(x) for x in a], project=w.proj)


def shut(w, capsys, text, *a):
    """Exit 2 with ``text``; not one file of the project or the data root changed."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    code, err = sec_run(w, *a), capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    assert ps.tree(w.proj, w.root) == before


def test_the_token_without_an_opening_and_under_pytest(route, capsys, monkeypatch):  # noqa: F811
    """X06: the real token path refuses under pytest and without a guard_open record."""
    w = route
    with monkeypatch.context() as mp:
        mp.setattr(xguard, "PYTEST_ENV", "PYTEST_CURRENT_TEST")
        shut(w, capsys, "refused during a pytest run", "g1")
    w.edit("public", lambda d: d["phase2"].pop("guard_open"))
    for sub in ("g1", "all"):
        shut(w, capsys, "no guard_open record for the current gate report", *argv(sub))


def test_an_unreadable_label_store_folder_ends_with_exit_3(route):  # noqa: F811
    """X09 (DEVIATIONS entry 32 (h)): the same path as the older scripts."""
    w = route
    assert lt.labels_t(w) == 0
    store = w.path(tcl.TLABEL_ROOT)
    store.chmod(0o000)
    try:
        assert sec_run(w, "g1") == 3
    finally:
        store.chmod(0o755)
    event = w.phase2()["events"][-1]
    assert (event["kind"], event["step"]) == ("internal_error", "g1") and "Permission denied" in event["message"]
    assert "secondary_g1" not in w.phase2()


def d_counts(w):
    """{D scene: the counts of its pass_b record} as x_phase1.py makes them: the units of validity.npz, of them the AK
    and the no-sea ones of cfar_cells.npz."""
    out = {}
    for sid in w.d:
        um = xrun.read_cache_npz(w.path(xphase1.scene_cache_name(sid, "validity")))[0]["unit_mask"]
        cf = xrun.read_cache_npz(w.path(xphase1.scene_cache_name(sid, "cfar_cells")))[0]
        out[sid] = {"n_units": int(um.sum()), "n_ak_units": int((cf["ak"] & um).sum()),
                    "n_no_sea_units": int((cf["no_sea"] & um).sum())}
    return out


def chain(w, mp):
    """Plan P2-27 to P2-31 after open-guard (the family with 200 draws), then what the phase-1 section of this world
    does not hold, by hand: the pass_b counts, the item 15 record and a G1 record, bound in the verification."""
    t1.few(mp)
    for run, a in ((lt.tlabels, lt.labels_argv(w)), (lt.tlabels, ("seal-labels",)), (lt.tlabels, ("item15-t",)),
                   *[(cs.calib, (c,)) for c in cs.COMMANDS], *[(t1.tab, (c,)) for c in t1.COMMANDS]):
        assert run(w, *a) == 0, (a, w.phase2()["events"][-1])
    counts = d_counts(w)

    def phase1(data):
        p = data["phase1"]
        p.update(item15=ITEM15_D, g1=G1)
        for sid in w.d:
            p["pass_b"][sid].update(counts[sid])
        (v,) = [e for e in p["events"] if e.get("kind") == "verification" and e.get("stage") == "all"]
        v["cache_hashes"]["records"]["phase1.g1"] = x_cachelist.record_sha256(G1)
    w.edit("validation", phase1)
    return counts


def test_the_route_of_every_command_with_the_real_token(route, monkeypatch, capsys):  # noqa: F811
    """After the five commands of Table I: a changed D cell cache is refused, all with the stand-ins writes the twelve
    files and records from the real readers of the sealed caches and the label store; the seal and the opening hold."""
    w, gate = route, lt.gate_of(route)
    counts = chain(w, monkeypatch)
    seen = {}
    for name in ITEM.values():
        monkeypatch.setattr(xp2secondary, name, lambda *a, _n=name: seen.__setitem__(_n, a) or {"item": _n})
    p = w.path(tcl.d_cells_path(w.d[3], "cfar_cells_400", 0))
    good, mode = p.read_bytes(), p.stat().st_mode
    for data in (good + b"\0", None):  # X07: read-only again, the start compares every sealed cache with the seal
        if data is None:
            shut(w, capsys, "t_caches_unsealed", "cells")
            data = good
        p.chmod(0o644)
        p.write_bytes(data)
        p.chmod(mode)
    capsys.readouterr()
    assert sec_run(w, "all", "--b", 2000) == 0, w.phase2()["events"][-1]
    said, sec = "".join(capsys.readouterr()), w.phase2()
    assert cs.intact(w) == gate and seen.keys() == set(ITEM.values())
    out = f"results/xview3/open_{gate[:12]}"
    named = {n: f for k in KINDS for n, f in sec[k][gate]["files"].items()}
    assert named == {f"{out}/{k}.json": {"sha256": xrun.sha256_file(w.path(f"{out}/{k}.json")),
                                         "bytes": w.path(f"{out}/{k}.json").stat().st_size} for k in KINDS}
    text = json.dumps([sec[k][gate] for k in KINDS]) + said
    assert not [s for s in w.t if s in text] and sec["secondary_detection"][gate]["B"] == 2000
    j = seen["run_designs"][1]
    assert j.table.scenes == (*w.d, *w.t)
    cells, entering, ships, geoms = seen["run_cells"][2:]
    assert list(cells) == list(entering) == list(ships) == list(geoms) == [*w.d, *w.t]
    for sid, geom in geoms.items():
        assert isinstance(geom, SceneGeometry) and geom.scene_id == sid
        for px in (400, 160):
            assert cells[sid][px].shape == entering[sid][px].shape == (geom.Hp // px, geom.Wp // px)
            assert entering[sid][px].dtype == bool
        rows, cols = ships[sid]
        assert len(rows) == len(cols) and rows.dtype == cols.dtype == np.int64
    d_got, t_counts, item15_d, item15_t = seen["run_ak"][4:]
    assert d_got == counts and sum(c["n_units"] for c in counts.values()) > len(w.d)
    item8 = sec[tcl.gen_key("t_item8_completion", 0)]
    assert t_counts == {sid: item8[sid]["counts"] for sid in w.t} and item15_d == ITEM15_D
    assert item15_t == sec["t_item15"][gate]["item15"] and seen["run_far"][2] == sec["t_item15"][gate]["secondary13"]
    verified = w.log("validation")["phase1"]["events"]
    hashes = [e for e in verified if e.get("kind") == "verification" and e.get("stage") == "all"][-1]["cache_hashes"]
    assert seen["run_g1"][1:] == (G1, hashes["records"]["phase1.g1"]) == (G1, x_cachelist.record_sha256(G1))
    groups_b = seen["run_rule_a"][3]
    assert sorted(groups_b) == [k for k, c in enumerate(j.table.cx3_of_scene) if c] and len(w.d) + 1 in groups_b
    item11 = xphase1.g0x_item(w.log("public")["g0x"]["labels"]["public"], 11)["details"]
    assert seen["run_f1"][-1] == item11["n_distance_placeholder"] and list(seen["run_f1"][4]) == [*w.t]
    for sub in SUBS:
        shut(w, capsys, "stands already", *argv(sub))
    before = ps.tree(w.path("results"), w.path("cache"))
    assert sec_run(w, *argv("all")) == 0 and capsys.readouterr().out.count("stands already") == 12
    assert ps.tree(w.path("results"), w.path("cache")) == before and {k: w.phase2()[k] for k in KINDS} == {
        k: sec[k] for k in KINDS}


STUBS = [n for n in ITEM.values() if "raise NotImplementedError" in inspect.getsource(getattr(xp2secondary, n))]
FEW = 200  # the draws of every bootstrap in the route with the item functions themselves


def few_draws(mp):
    """Every bootstrap of the items at FEW draws, as t1.few does for the family (``chain``): the draw sets and the
    location clusters, and the two engines that make their B rows themselves (the official F1 and design (b'))."""
    draws, cluster = xstats.block_draws_ragged, xstats.location_cluster_bootstrap
    f1, recalibrated = xp2secondary.f1_bootstrap, xp2secondary.location_recalibrated_bootstrap
    mp.setattr(xstats, "block_draws_ragged", lambda n, B=None, seed=rule_v3.BOOTSTRAP_SEED: draws(n, FEW, seed))
    mp.setattr(xstats, "location_cluster_bootstrap",
               lambda num, den, B=None, seed=rule_v3.BOOTSTRAP_SEED: cluster(num, den, FEW, seed))
    mp.setattr(xp2secondary, "f1_bootstrap", lambda *a, **k: f1(*a, **{**k, "B": FEW}))
    mp.setattr(xp2secondary, "location_recalibrated_bootstrap", lambda *a, **k: recalibrated(*a, **{**k, "B": FEW}))


@pytest.mark.skipif(bool(STUBS), reason=f"the item functions {STUBS} are the stubs of the build until the join")
def test_the_route_with_the_item_functions_themselves(route, monkeypatch, capsys):  # noqa: F811
    """all with the twelve item functions themselves on the objects that the real readers build, every draw at FEW
    (what the route proves does not depend on B; the R8a review of the script): exit 0, the identity checks hold, every
    record names its file with the SHA-256 and size on disk, no T scene in a record or printed line, no word of a
    test decision in a file; each command given again is refused and all again writes nothing. The run at B 10,000
    (about 600 s) is the joiner's scratch evidence of code round R8a (evidence_j/route_b10000.txt)."""
    w, gate = route, lt.gate_of(route)
    chain(w, monkeypatch)
    few_draws(monkeypatch)
    capsys.readouterr()
    assert sec_run(w, "all", "--b", 2000) == 0, w.phase2()["events"][-1]
    said, sec = "".join(capsys.readouterr()), w.phase2()
    assert cs.intact(w) == gate and all(gate in sec[k] for k in KINDS)
    out = f"results/xview3/open_{gate[:12]}"
    for k in KINDS:
        p = w.path(f"{out}/{k}.json")
        assert sec[k][gate]["files"] == {f"{out}/{k}.json": {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}}
    assert sec["secondary_detection"][gate]["B"] == 2000
    assert not [k for k in KINDS if k != "secondary_detection" and "B" in sec[k][gate]]
    texts = [w.path(f"{out}/{k}.json").read_text(encoding="utf-8") for k in KINDS]
    assert not [x for x in ("reject", "significant") if x in "".join(texts).lower()]
    assert not [s for s in w.t if s in json.dumps([sec[k][gate] for k in KINDS]) + said]
    for sub in SUBS:
        shut(w, capsys, "stands already", *argv(sub))
    before = ps.tree(w.path("results"), w.path("cache"))
    assert sec_run(w, *argv("all")) == 0 and capsys.readouterr().out.count("stands already") == 12
    assert ps.tree(w.path("results"), w.path("cache")) == before and {k: w.phase2()[k] for k in KINDS} == {
        k: sec[k] for k in KINDS}
    assert cs.intact(w) == gate
