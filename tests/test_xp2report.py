"""sarscreen.xp2report (code round R8b, P2-12; DEC35; R8B_SHEET.md sections 3 and 7): tracing, the wording flags and the
line check, the duties, DEVIATIONS.md and QC12, the rendering, the figure data and the helpers of sheet 3.11.

Every expected number is a literal written by hand, a value looked up in the parsed files by plain loops, or the result
of a plain loop in this file, never of the module under test. The inputs of ``files``: table1_rows.json,
table1_match.json (world R of tests/test_xp2table.py), e1.json (world W20), official_f1.json (world P) as their writers
make them, the other files written out by hand in the shapes of their writers. The T scene IDs of this file (TIDS) stand
in every place where a result file holds scene IDs, so a leak shows.
"""

import ast
import copy
import hashlib
import inspect
import itertools
import json
import math
import re
from functools import lru_cache

import pytest

import test_xp2calib as base
import test_xp2secondary as secondary
import test_xp2table as table
import x_cachelist
import x_tcachelist
from sarscreen import (evaluate, rule_v3, timing, xcalibrate, xexit, xp2report, xp2secondary, xp2table, xphase2, xroot,
                       xrun, xsession)
from sarscreen.xp2report import Line, LogSource, Orders, Source
from test_xp2secondary import s1_fast  # noqa: F401  (fixture: small B for the real secondary_locations.json)

rep = xp2report
PROJECT = xroot.PROJECT
SOURCE = (PROJECT / "src/sarscreen/xp2report.py").read_text(encoding="utf-8")
INF = float("inf")
G = "ab" * 32  # the gate report of this opening
OLD, OLDER = "cd" * 32, "0f" * 32  # two earlier openings
FOLDER = f"results/xview3/open_{G[:12]}"
TIDS = [f"{k:015x}at" for k in range(1, 15)]  # 14 T scenes (world R has 14)
PIDS = [f"{k:015x}bt" for k in range(1, 4)] + TIDS + [f"{k:015x}ct" for k in range(1, 4)]  # the public order
DIDS = [f"{k:015x}av" for k in range(1, 4)]
VIDS = [f"{k:015x}bv" for k in range(1, 3)] + DIDS
ORDERS = Orders(TIDS, PIDS, DIDS, VIDS)
TIMED = ["1", "2", "3", "4", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10"]
B, E = rep.QC12_BEGIN, rep.QC12_END


def plain(content):
    """``content`` as its result file holds it (the encoding of x_calib._write)."""
    return json.loads(json.dumps(xrun.jsonable(content), allow_nan=False))


# ------------------------------------------------------------------ the synthetic results


@lru_cache(maxsize=None)
def _writers():
    """The files that the writers of rounds R6a and R6b make from the worlds of their own tests, as text."""
    match = copy.deepcopy(table.as_file(table.match_r()))
    match["row_4o_scenes_left_out"] = [TIDS[4]]
    (ten,) = [x for x in match["rows"] if (x["row"], x["alpha"]) == ("10", .05)]
    ten["at_r_primary"] = {"reached": False, "tau": None, "fp": None, "fp_per_scene": None, "recall": None}
    f1 = copy.deepcopy(secondary.s1_official()[-1])
    f1["rows"][0]["f1_d"]["unscored"] = {"no_prediction": [TIDS[0], TIDS[1]], "no_ground_truth": [TIDS[2]]}
    f1["rows"][0]["f1_d"]["all_dropped"] = [TIDS[3]]
    return json.dumps({"table1_rows.json": table.as_file(table.rows_r()), "table1_match.json": match,
                       "e1.json": secondary.s1_e1(), "official_f1.json": f1})


def kept_test(delta=-.2, ci=(-.3, -.1), reject=True, a=40, b=60, n=100, **kw):
    return {"kept_a": a, "kept_b": b, "n_units": n, "delta": delta, "ci": None if ci is None else list(ci), "p": .004,
            "n_undefined": 0, "p_holm": .02, "reject": reject, **kw}


def h5_test(delta=-7.5, ci=(-9.0, -2.0), reject=True, fp_a=1.25, fp_b=8.75, **kw):
    return {"fp_a": fp_a, "fp_b": fp_b, "delta": delta, "delta_blocks": -7.25, "difference": -.25,
            "ci": None if ci is None else list(ci), "p": .004, "n_undefined": 0, "n_plus_inf": 3, "both_unreached": 0,
            "p_holm": .016, "reject": reject, **kw}


def session_lines(rows=TIMED, repeats=5, places=10):
    """The run lines of a session file (and its start line with the scene IDs): total 10 x row index + place + 0.01 x
    round ^ 2 seconds, the stages a fixed share of it."""
    out = [{"kind": "start", "scenes": TIDS[:places], "rows": list(rows)}]
    for (i, r), k, q in itertools.product(enumerate(rows), range(1, places + 1), range(repeats)):
        total = 10 * (i + 1) + k + .01 * q * q
        out.append({"kind": "run", "round": q, "row": r, "place": k, "total": total, "decode": .5 * total,
                    "screen": .25 * total, "detector": .125 * total, "merge": .125 * total, "threads": [10, 14]})
    return out


def convention():
    """CONVENTION of scripts/x_timing.py, read from its source (the script is not imported)."""
    tree = ast.parse((PROJECT / "scripts/x_timing.py").read_text(encoding="utf-8"))
    (node,) = [n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "CONVENTION"]
    return ast.literal_eval(node.value)


def stat(m, lo=None, hi=None):
    return {"median": m, "min": m if lo is None else lo, "max": m if hi is None else hi}


def gflops_content():
    """gflops.json in the shape of x_timing.run_gflops; row 5 with two networks, row 9 with two analytic steps."""
    def row(r):
        net = {"windows": {"network": "det800" if r == "1" else "det896", "passes": stat(40.0, 10, 90),
                           "gflops_per_pass": stat(32.5), "gflops": stat(1300.0, 325.0, 2925.0)}}
        if r in ("5", "5b"):
            net["S-CLS"] = {"network": "cls800", "passes": stat(600.0, 500, 700), "gflops_per_pass": stat(15.3),
                            "gflops": stat(9180.0, 7650.0, 10710.0)}
        one = {"input mapping": {"gflops": stat(.5)}}
        if r in ("7", "8", "9", "9b"):
            one["S-CFAR"] = {"gflops": stat(61.5, 50.5, 70.25), "per_pixel": stat(101.0)}
            one["land mask"] = {"gflops": stat(12.5), "per_pixel": stat(21.5)}
        return {"networks": net, "analytic, s8.11": one,
                "beyond s8.11": {"400 px resize": {"gflops": stat(.75)}} if r == "5b" else {}, "total": stat(1374.5)}
    return {"per_scene": {}, "scenes": list(TIDS), "timing_subset": {r: row(r) for r in TIMED},
            "networks": {"det896": 32500000000, "det800": 26000000000, "cls800": 15300000000, "cls400": 3900000000},
            "convention": convention()}


def speed(s, low, high):
    per = {str(k): low + (high - low) * (k - 1) / 9 for k in range(1, 11)}
    per["10"] = high
    return {"S": s, "per_scene": per, "min_per_scene": low}


def e2_content(level="secondary", s=1.75, low=1.25, high=2.5, kill=False):
    g5 = {"primary": (True, True, True, False), "secondary": (False, False, True, True),
          "not met": (False, False, False, False)}[level]
    return {"e2": {**speed(s, low, high), "level": level},
            "k1": {"kill": kill, "survivors": [] if kill else ["8", "9"], "sum_ref": 255.0, "rows": {}},
            "g5": dict(zip(("two_x_title", "two_x_abstract", "s9_abstract", "labelled_secondary"), g5)),
            "fastest_learned": "6b",
            "s_row": {"label": "measured S_row (s8.10); quoted in text only with the E2 level and per-scene range "
                               "(s13.5)",
                      "rows": {r: speed(s, low, high) if r == "9" else speed(1.5, 1.125, 1.875) for r in TIMED}}}


METHODS = ("location-cluster over the region's locations, thresholds fixed",
           "stratified resampling-block with recalibration, the region's scenes pooled")


def files(*, category="holds", level="secondary", k3=False, k2=False, gate_v="passed", manual=True, r_star=.65,
          h=None, kill_k1=False):
    """{file name: parsed content}."""
    read = json.loads(_writers())
    e1 = read["e1.json"]
    e1["category"] = category
    read["h1.json"] = {"smr_coastal": .0833, "num": 5.0, "den": 60, "delta": .0333, "p": .001, "ci": [-.01, .2],
                       "level": .95, "B": 10000, "B_defined": 9993, "n_undefined": 7, "seed": 20261129,
                       "sided": "one-sided"}
    tests = {"H1": {"delta": .0333, "ci": [-.01, .2], "p": .001, "n_undefined": 7, "p_holm": .005, "reject": True},
             "H2": kept_test(), "H3": kept_test(a=30, b=55), "H4": kept_test(delta=.01, ci=(-.02, .05), reject=False),
             "H5": h5_test(), **(h or {})}
    read["family.json"] = plain({"r_star": r_star, "B": 10000, "seed": 20261129, "hypotheses": tests})
    read["decisions.json"] = {"gate_v": gate_v, "e1": {"category": category, "undefined_groups": []},
                              "g3": {"proceed": category != "fails", "wording": None}, "k2": k2, "k3": k3,
                              "headline": {"miss_control": category == "holds",
                                           "coastal": category == "holds" and tests["H1"]["reject"]}}
    read["table1_match.json"].update(r_star=r_star, r_star_set_by=["5b"], not_reached=["10"],
                                     r_primary_exploratory=r_star is None or r_star < .7)
    if not manual:
        read["table1_rows.json"]["manual_available"] = False
        for x in read["table1_rows.json"]["rows"]:
            x["losses"]["manual"] = None
        e1["manual"] = {"available": False}
    read["timing.json"] = plain(xsession.summarise(session_lines()))
    read["e2.json"] = e2_content(level, kill=kill_k1)
    read["gflops.json"] = gflops_content()
    read["secondary_designs.json"] = {"entries": [
        {"design": d, "screen": "CFAR", "form": "groupwise", "alpha": a, "method": "crc",
         "folds_infeasible": {"open_sea": 0, "coastal": 1 if d == "d_b" else 0},
         **({"revisited": {"n_scenes": 9, "point": {}, "ci": {}}, "new": {"n_scenes": 5, "point": {}, "ci": {}}}
            if d == "a" else {})} for d in ("a", "b", "b_prime", "d_a", "d_b") for a in (.02, .05, .1)]}
    read["secondary_ak.json"] = {
        "counts": {}, "ship_bearing_no_sea": {},
        "runs": [{"row": r, "alpha": a, "point": {}, "per_region": {}, "per_region_method": METHODS[r in ("8", "9")]}
                 for r, a in (("7", None), ("8", .05), ("9", .05), ("9b", .05))],
        "nominal": [{"design": "b", "pfa": 1e-4, "point": {}, "per_region": {}, "per_region_method": METHODS[0]}],
        "e1": {"point": {}, "per_region": {}, "per_region_method": METHODS[0]}}
    read["secondary_f1.json"] = {"n_distance_placeholder_public_file": 17, "n_placeholder_gt": 1, "n_t_scenes": 14}
    read["session_1.jsonl"] = session_lines()
    return read


NAMES = {"gate_v": ("gate_v.json", "gate_v_splits.npz"), "e1": ("e1.json", "h1.json"),
         "designs": ("designs.json", "thresholds.json"), "table1_rows": ("table1_rows.json",),
         "table1_match": ("table1_match.json",), "table1_f1": ("official_f1.json",), "family": ("family.json",),
         "decisions": ("decisions.json",), "timing_session": ("session_1.jsonl", "timing_contour_03.npy"),
         "timing_decisions": ("timing.json", "e2.json"), "timing_cpu": ("cpu_1.jsonl",),
         "timing_gflops": ("gflops.json",),
         **{k: (f"{k}.json",) for k in xrun.R8A_RECORD_KINDS}}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def records(**extra):
    """{kind: record} of this opening with the files maps of the writers."""
    out = {k: {"kind": k, "utc": "2027-01-10T10:00:00Z",
               "files": {f"{FOLDER}/{n}": {"sha256": sha(n), "bytes": 10} for n in names}}
           for k, names in NAMES.items()}
    out["gate_v"].update(started_utc="2027-01-09T08:00:00Z", passed=True)
    out["timing_session"].update(session_file="session_1.jsonl", void_sessions={
        "session_0.jsonl": {"sha256": sha("void 0"), "bytes": 5, "last_line": "void", "reason": "load", "rounds": 1,
                            "runs": 3}}, environment={"macos": {"build": "26B131"}})
    out["timing_cpu"].update(session_file="cpu_1.jsonl", void_sessions={}, environment={"macos": {"build": "26B131"}})
    out["timing_verify"] = {"kind": "timing_verify", "utc": "2027-01-10T11:00:00Z", "n_files": 5, "files": {
        f"{FOLDER}/{n}": sha(n) for k in ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops")
        for n in NAMES[k]}}
    out["decisions"]["k2"], out["timing_decisions"]["k1_kill"] = False, False
    for k, fields in extra.items():
        out[k] = {**out.get(k, {"kind": k, "utc": "2027-01-10T12:00:00Z"}), **fields}
    return out


def section(recs=None, **more):
    """The phase2 section with the records of this opening, t_sets, two p2_preconditions events and a guard_open."""
    recs = records() if recs is None else recs
    return {**{k: {G: r} for k, r in recs.items()},
            "t_sets": {"kind": "t_sets", "T_order": TIDS, "T_size": 14, "T_end": "cut under contingent C-X2",
                       "timing": TIDS[:10]},
            "events": [{"kind": "p2_preconditions", "t_size": 13, "cx3_scenes": [TIDS[0]]},
                       {"kind": "p2_preconditions", "t_size": 14, "cx3_scenes": [TIDS[4], TIDS[6]]},
                       {"kind": "stop", "step": "gate-v", "started_utc": "2027-01-09T07:00:00Z"},
                       {"kind": "stop", "step": "designs"}], **more}


ITEM8 = {s: {"bands": {"vv": {"max_valid": 20.5 + k}, "vh": {"max_valid": None}}} for k, s in enumerate(TIDS)}
ITEM10 = {"validation": {"source_raw": {"ais": 100, "ais/manual": 30}, "source_normalised": {}},
          "public": {"source_raw": {"ais": 90, "Manual": 4}, "source_normalised": {}}}


def facts(sec=None, item8=ITEM8):
    return rep.log_facts(section() if sec is None else sec, G, c2x={"kind": "c2x", "n_cx3": 1}, item8_t=item8,
                         limit_db=60.0, item10=ITEM10, record_sha256=x_cachelist.record_sha256)


DEV = (f"# DEVIATIONS\n\nrules\n\n**1. The first entry.** text\n\n**2. A title with {TIDS[6]} in it.** text\n"
       f"State.\n\n**37. The raster check.** text\n{B}\nF1_D 0.75 (table 2) \u00b1 0.01\nF1_S 0.5\n{E}\n\n")


def deviation_inputs(text=DEV, opened=None):
    data = text.encode("utf-8")
    entries = {n: {"title": t, "has_data_state": False} for n, t in titles(text).items()}
    return (rep.deviations_state(data, entries, x_tcachelist.deviation_entry_numbers(text), ORDERS),
            rep.qc12_state(data, opened or {G: {"utc": "2027-01-08T00:00:00Z", "deviations": {"sha256": sha(text)}}},
                           ORDERS))


def titles(text):
    return {n: e["title"] for n, e in xexit.deviations_entries(text).items()}


def build(read=None, fact=None, text=DEV, opened=None, go_ahead=None, recs=None):
    """(report, quotable) of the synthetic inputs."""
    read = files() if read is None else read
    dev, qc12 = deviation_inputs(text, opened)
    fact = fact or facts()
    got = rep.report(read, rep.file_sources(recs or records(), x_cachelist.record_sha256), fact, dev, qc12,
                     gate_report_sha256=G, go_ahead=go_ahead)
    return got, rep.quotables(read, fact, dev, qc12)


def lines_of(report, tag=None, subject=None):
    out = [Line(x["tag"], x["subject"], x["text"], tuple(x["quoted"]), tuple(x["numbers"]))
           for s in report["sections"] for b in s["blocks"] for x in b["lines"]]
    return [x for x in out if tag in (None, x.tag) and subject in (None, x.subject)]


@lru_cache(maxsize=None)
def standard():
    return build()


# ------------------------------------------------------------------ the module itself


def drawn_from_the_guard_or_the_calibration(tree):
    """The ways in which a module could call design_c or a function of the guard past the name set of xguard below:
    design_c as an attribute, a name or an imported name, and a name imported out of xguard or xcalibrate."""
    out = []
    for n in ast.walk(tree):
        names = ([a.name for a in n.names] if isinstance(n, (ast.Import, ast.ImportFrom)) else
                 [n.attr] if isinstance(n, ast.Attribute) else [n.id] if isinstance(n, ast.Name) else [])
        out += ["design_c"] if "design_c" in names else []
        if isinstance(n, ast.ImportFrom) and (n.module or "").rpartition(".")[2] in ("xguard", "xcalibrate"):
            out.append(f"from {n.module}")
    return out


@pytest.mark.parametrize("planted, want", [
    ("from .xcalibrate import design_c\n", ["design_c", "from xcalibrate"]),
    ("from .xcalibrate import design_c as c\n", ["design_c", "from xcalibrate"]),
    ("from . import xcalibrate as q\n\n\ndef f(u, g):\n    return q.design_c(u, 1, g, True)\n", ["design_c"]),
    ("def f(u, g):\n    return xcalibrate.design_c(u, 1, g, True)\n", ["design_c"]),
    ("def f(u, g):\n    return design_c(u, 1, g, True)\n", ["design_c"]),
    ("from .xcalibrate import GROUP_NAMES\n", ["from xcalibrate"]),
    ("from .xguard import open_outcome_gate\n", ["from xguard"]),
    ("from sarscreen.xguard import open_outcome_gate\n", ["from sarscreen.xguard"]),
    ("X = {'design_c': 1}\n", [])])
def test_the_purity_check_refuses_each_planted_form(planted, want):
    assert drawn_from_the_guard_or_the_calibration(ast.parse(planted)) == want


def test_the_module_is_pure():
    """R8B_SHEET.md section 3: no file call, no clock, no token, no label module, xexit never, and only the imports of
    note 1 section 1 with the four that the sheet's own functions need (evaluate, xp2calib, xrun, xp2secondary). The
    exit part takes a table, the time reader and the order of times from xguard; "design_c" is a tag, no call (by
    AST: the caller scan of tests/test_xp2calib.py leaves this module out)."""
    tree = ast.parse(SOURCE)
    got = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level for a in n.names}
    assert got >= {"calibrate", "evaluate", "rule_v3", "xcalibrate", "xgates", "xp2calib", "xp2secondary", "xp2table",
                   "xrun"}
    assert not got & {"xexit", "xlabels", "xp2labels", "xroot", "xg0x", "timing", "xtiming", "xsession"}
    assert set(re.findall(r"\bxguard\.(\w+)", SOURCE)) == {"LABEL_RESULTS", "_later", "parse_utc"}
    assert drawn_from_the_guard_or_the_calibration(tree) == []
    plain_imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not plain_imports & {"os", "time", "datetime", "pathlib", "numpy", "matplotlib", "torch", "random"}
    for word in ("open(", "Path(", "token", "print(", "/Users/", "://"):
        assert word not in re.sub(r'""".*?"""|#[^\n]*', "", SOURCE, flags=re.S) or word == "token", word
    assert "require_token" not in SOURCE and "xp2secondary._FRONTIER_NAME" in SOURCE
    assert SOURCE.count("xp2secondary.") == 1
    assert SOURCE.isascii() and max(map(len, SOURCE.splitlines())) <= 120


def test_the_constants():
    assert rep.RESULT_KINDS == ("gate_v", "e1", "designs", "table1_rows", "table1_match", "table1_f1", "family",
                                "decisions", "timing_session", "timing_decisions", "timing_cpu", "timing_gflops",
                                "timing_verify", *xrun.R8A_RECORD_KINDS)
    assert len(xrun.R8A_RECORD_KINDS) == 12 and set(rep.RESULT_KINDS) < set(xrun.RECORD_KINDS)
    assert (*rep.REPORT_KINDS, "results_read_only") == xrun.R8B_RECORD_KINDS[:3]
    assert rep.FIG1_RUNS == (("7", 1e-4), ("7", 1e-6), ("7", 1e-8), ("8", .02), ("8", .05), ("8", .10), ("9", .02),
                             ("9", .05), ("9", .10))
    assert rep.FRONTIER_SCREENS == ("SEA", "SEA_O", "CLS800", "CLS400", "DET2", "DET4", "CFAR", "ORACLE")
    assert rep.FRONTIER_NAME == xp2secondary._FRONTIER_NAME and rep.PANELS == ("open_sea", "coastal")
    assert rep.STAGES == timing.STAGES and list(rep.TIMED_ROWS) == TIMED and rep.CFAR_ROWS == ("7", "8", "9", "9b")
    assert rep.HELD_BY_KILL["k2"] == (
        "timing_session", "timing_decisions", "timing_cpu", "timing_gflops", "timing_verify", *xrun.R8A_RECORD_KINDS,
        "results_report", "results_figures", "results_read_only")
    assert rep.HELD_BY_KILL["k1"] == rep.HELD_BY_KILL["k2"][2:] and set(rep.HELD_BY_KILL) == {"k1", "k2"}
    assert rep.LOCAL_LINE.count("no figure contains imagery") == 1
    assert "always-kept sub-images left out" in rep.UNITS_TEXT and "(b)" in rep.UNITS_TEXT
    assert rep.S8_12_NOTE in (PROJECT / "ANALYSIS_RULE_v4.md").read_text(encoding="utf-8")
    for part in ("Paolo et al.", "10.52202/068431-2726", "CC BY-NC-SA 4.0", "modified Copernicus Sentinel data (2020)"):
        assert part in rep.DATA_PARAGRAPH
    assert len(set(rep.DUTY_NAMES)) == len(rep.DUTY_NAMES) and isinstance(rep.DUTY_NAMES, tuple)


def test_the_kill_consequences_are_those_of_the_rule():
    """The Consequence column of the rows K1 and K2 of rule section 12 (lines 346 and 347)."""
    rule = (PROJECT / "ANALYSIS_RULE_v4.md").read_text(encoding="utf-8").splitlines()
    assert rep.K_CONSEQUENCE == {k.lower(): rule[n - 1].strip().strip("|").split("|")[-1].strip()
                                 for k, n in (("K1", 346), ("K2", 347))}
    assert all(rule[n - 1].startswith(f"| {k} ") for k, n in (("K1", 346), ("K2", 347)))


# ------------------------------------------------------------------ tracing


def test_num():
    assert [rep.num(x) for x in (3, .1, "inf", "-inf", None, 0)] == [3, .1, INF, -INF, None, 0]
    for bad in (True, False, "nan", "0.1", "", [1], {}):
        with pytest.raises(ValueError):
            rep.num(bad)


DOC = {"rows": [{"row": "9", "alpha": .05, "v": 1.5}, {"row": "9", "alpha": .1, "v": 2.5},
                {"row": "7", "alpha": None, "v": 3.5}, {"row": "8", "alpha": .05, "v": 4.5},
                {"row": "8", "alpha": .05, "v": 5.5}],
       "a.b, c": {"land mask": [1, 2]}, "0.0001": 7, "T": {"9": {"10": .25}}, "secret": "hush"}


@pytest.mark.parametrize("path, want", [
    ("rows[row=9,alpha=0.05].v", 1.5), ("rows[alpha=0.1].v", 2.5), ("rows[row=7,alpha=None].v", 3.5),
    ('"a.b, c"."land mask"', [1, 2]), ('"a.b, c".land mask', [1, 2]), ('"0.0001"', 7), ("T.9.10", .25),
    ("rows[v=2.50].alpha", .1)])
def test_at_reads_by_key_and_by_fields(path, want):
    assert rep.at(DOC, path) == want


@pytest.mark.parametrize("path", [
    "rows[row=8,alpha=0.05].v", "rows[row=10].v", "rows[0].v", "rows.0.v", "rows[1].v", "nothing", "T.9.11", "T.9.10.x",
    "rows[row=9].w", "rows", "", "T..9", 'T."9', "secret[row=9]", "rows[row=None,alpha=None].v", "secret.x",
    "rows[].v", "rows[row].v", "rows[row=7,method=crc].v"])
def test_at_refuses_two_none_a_position_and_a_missing_key(path):
    if path == "rows":
        assert rep.at(DOC, path) is DOC["rows"]
        return
    with pytest.raises(ValueError) as e:
        rep.at(DOC, path)
    assert repr(path) in str(e.value) and "hush" not in str(e.value) and "1.5" not in str(e.value)


def test_a_reordered_list_moves_no_number():
    back = {**DOC, "rows": DOC["rows"][::-1]}
    assert rep.at(back, "rows[row=9,alpha=0.05].v") == 1.5


def test_the_number_entries():
    src = Source("table1_rows", "t.json", "s" * 64, "r" * 64)
    got = rep.number({"t.json": DOC}, {"t.json": src}, "x", "t.json", "rows[row=9,alpha=0.1].v")
    assert got == {"id": "x", "value": 2.5, "file": "t.json", "at": "rows[row=9,alpha=0.1].v", "kind": "table1_rows",
                   "sha256": "s" * 64, "record_sha256": "r" * 64}
    for read, sources in (({}, {"t.json": src}), ({"t.json": DOC}, {})):
        with pytest.raises(ValueError):
            rep.number(read, sources, "x", "t.json", "T.9.10")
    assert rep.log_number("t_size", LogSource("log", "what", None), 30) == {
        "id": "t_size", "value": 30, "log": "log", "what": "what", "record_sha256": None}
    got = rep.derived("seconds_9", "seconds_<row>", ["t_9_1"], {"median": 1.0})
    assert got == {"id": "seconds_9", "value": {"median": 1.0}, "derived": rep.DERIVED["seconds_<row>"],
                   "from": ["t_9_1"]}
    with pytest.raises(ValueError):
        rep.derived("x", "another formula", [], 1)


def test_the_sources_by_file_name():
    got = rep.file_sources(records(), x_cachelist.record_sha256)
    assert got["h1.json"] == Source("e1", "h1.json", sha("h1.json"), x_cachelist.record_sha256(records()["e1"]))
    assert set(got) == {n for names in NAMES.values() for n in names}
    assert "timing_verify" not in {s.kind for s in got.values()} and got["gflops.json"].kind == "timing_gflops"
    twice = records(family={"files": {f"{FOLDER}/e1.json": {"sha256": sha("e1.json"), "bytes": 10}}})
    with pytest.raises(ValueError):
        rep.file_sources(twice, x_cachelist.record_sha256)


def run_of(rows, row, alpha):
    (x,) = [r for r in rows if r["row"] == row and r["alpha"] == alpha]
    return x


MAIN_ROWS = [(r, None if r in ("1", "2", "3", "7") else .05) for r in
             ("1", "2", "3", "4", "4o", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")]


def test_every_path_resolves_and_gives_the_stored_value():
    """Known answers: the same fields looked up here by plain loops over the parsed files."""
    read = files()
    paths = rep.main_paths(read)
    got = {n: rep.at(read[f], p) for n, (f, p) in paths.items()}
    rows, match = read["table1_rows.json"]["rows"], read["table1_match.json"]["rows"]
    for r, a in MAIN_ROWS:
        x, m = run_of(rows, r, a), run_of(match, r, a)
        assert got[f"windows_per_scene_{r}"] == x["windows_per_scene"]
        assert got[f"n_eval_scenes_{r}"] == x["n_eval_scenes"]
        assert got[f"kept_fraction_{r}"] == x["pooled"]["kept_fraction"]
        assert got[f"ship_weighted_miss_{r}"] == x["pooled"]["ship_weighted_miss"]
        for g in ("open_sea", "coastal"):
            assert got[f"smr_{r}_{g}"] == x["pooled"][f"smr_{g}"]
            assert got[f"smr_num_{r}_{g}"] == x["pooled"][f"smr_num_{g}"]
            assert got[f"n_ship_bearing_{r}_{g}"] == x["pooled"][f"n_ship_bearing_{g}"]
            assert got[f"kept_fraction_{r}_{g}"] == x["pooled"][f"kept_fraction_{g}"]
            assert got[f"manual_smr_{r}_{g}"] == x["losses"]["manual"][f"smr_{g}"]
            assert (f"n_ak_{r}_{g}" in got) is (r in ("7", "8", "9", "9b"))
        for field, want in (("r_star", "at_r_star"), ("060", "at_r_secondary"), ("070", "at_r_primary")):
            assert got[f"fp_{field}_{r}"] == m[want]["fp_per_scene"]
            assert got[f"reached_{field}_{r}"] is m[want]["reached"]
    for g in ("open_sea", "coastal"):
        assert got[f"e1_smr_{g}"] == read["e1.json"]["groups"][g]["smr"]
        assert got[f"e1_ci95_{g}"] == read["e1.json"]["groups"][g]["ci95"]
        assert got[f"e1_n_ship_bearing_all_{g}"] == read["e1.json"]["pooled"][f"n_ship_bearing_all_{g}"]
        assert got[f"e1_manual_smr_{g}"] == .1
    assert (got["h1_smr_coastal"], got["h1_num"], got["h1_den"]) == (.0833, 5.0, 60)
    assert (got["H2_delta"], got["H2_p_holm"], got["H5_fp_a"], got["H5_n_plus_inf"]) == (-.2, .02, 1.25, 3)
    assert got["f1_d_9"] == read["official_f1.json"]["rows"][2]["f1_d"]["f1"] == 0.761904761904762
    assert (got["f1_s_2"], got["vessel_recall_9"], got["c_f1"]) == (.8, .75, .32)
    assert [got[f"f1_s_counted_{r}"] for r in ("2", "3", "9")] == [2, 2, 1]
    assert got["t_2_3"] == 23.04 and got["run_median_2_3"] == 23.04 and got["stage_9_screen_10"] == .25 * 120.04
    assert got["e2_s"] == 1.75 and got["s_row_5"] == 1.5 and got["k1_survivors"] == ["8", "9"]
    assert got["gflops_total_9"] == {"median": 1374.5, "min": 1374.5, "max": 1374.5}
    assert got["gflops_analytic_9"]["land mask"]["per_pixel"]["median"] == 21.5
    assert got["gflops_beyond_5b"] == {"400 px resize": {"gflops": stat(.75)}} and got["gflops_beyond_9"] == {}
    assert got["network_flops"]["det896"] == 32500000000
    assert (got["n_revisited"], got["n_new"], got["n_placeholder_public_file"]) == (9, 5, 17)
    assert got["headline_coastal"] is True and got["k3"] is False and got["gate_v"] == "passed"


def test_the_list_of_main_is_closed():
    """By hand: per run of Table I 13 + 4 numbers of table1_rows.json and 6 of table1_match.json; the S-CFAR rows 6
    more; per F1 row 4; per timed row and place 3 totals and 4 stages; per timed row 2 speedups with their places and 4
    GFLOPs entries."""
    read = files()
    paths = rep.main_paths(read)
    table1 = 14 * 13 + 14 * 4 + 4 * 6 + 1
    match, f1 = 14 * 6 + 4, 4 * 3 + 2 + 1
    e1 = 3 + 2 * (6 + 4) + 2 * 2 + 3  # h1.json in the last term
    family, decisions = 5 * 6 + 3 * 3 + 6, 7
    times, e2, gflops = 13 * 10 * (3 + 4) + 1, 4 + 2 + 4 + 1 + 1 + 13 * 3, 13 * 4 + 2
    assert len(paths) == table1 + match + f1 + e1 + family + decisions + times + e2 + gflops + 2 == 1466
    assert {f for f, _ in paths.values()} == {n for names in rep.READ.values() for n in names} - {"secondary_ak.json"}
    without = rep.main_paths(files(manual=False))
    assert set(paths) - set(without) == {f"{k}_{g}" for g in rep.PANELS for k in (
        *(f"manual_smr_{r}" for r, _ in MAIN_ROWS), *(f"manual_n_{r}" for r, _ in MAIN_ROWS), "e1_manual_smr",
        "e1_manual_n")}


def test_no_path_leads_to_a_place_with_scene_ids():
    read = files()
    text = json.dumps([rep.at(read[f], p) for f, p in rep.main_paths(read).values()])
    assert not any(t in text for t in TIDS) and any(t in json.dumps(read) for t in TIDS)


# ------------------------------------------------------------------ the log facts


def test_check_60db_counts_strictly_above():
    up = math.nextafter(60.0, INF)
    one = lambda vv, vh: {"bands": {"vv": {"max_valid": vv}, "vh": {"max_valid": vh}}}  # noqa: E731
    assert rep.check_60db({"a": one(60.0, 12.0)}, 60.0) == {"n_t_scenes": 1, "n_above": 0, "max_valid_db": 60.0}
    assert rep.check_60db({"a": one(1.0, up)}, 60.0) == {"n_t_scenes": 1, "n_above": 1, "max_valid_db": up}
    assert rep.check_60db({"a": one(up, 1.0)}, 60.0)["n_above"] == 1  # any band, not the last one
    got = rep.check_60db({"a": one(61.0, 62.5), "b": one(None, 60.5), "c": one(None, None)}, 60.0)
    assert got == {"n_t_scenes": 3, "n_above": 2, "max_valid_db": 62.5}
    assert rep.check_60db({"c": one(None, None)}, 60.0)["max_valid_db"] is None
    with pytest.raises(ValueError) as e:
        rep.check_60db({TIDS[0]: {"other": 1}}, 60.0)
    assert TIDS[0] not in str(e.value)


def test_the_log_facts():
    got = facts()
    sec = section()
    assert (got["t_size"], got["cx3"]) == (14, {"D": 1, "T": 2})
    assert got["numbers"]["t_size"]["record_sha256"] == x_cachelist.record_sha256(sec["t_sets"])
    assert got["numbers"]["cx3_t"]["record_sha256"] == x_cachelist.record_sha256(sec["events"][1])
    assert got["numbers"]["cx3_t"]["value"] == 2 and got["numbers"]["cx3_d"]["value"] == 1
    assert got["check_60db"] == {"n_t_scenes": 14, "n_above": 0, "max_valid_db": 33.5}
    assert got["numbers"]["max_valid_db_t"]["value"] == 33.5 and got["numbers"]["n_60db_above"]["value"] == 0
    assert got["sources_logged"] == {"validation": ["ais", "ais/manual"], "public": ["Manual", "ais"]}
    assert got["gate_v_accepted"] is None and got["session_file"] == "session_1.jsonl" and got["kills"] == []
    assert got["gate_v_first_start"] == {"utc": "2027-01-09T07:00:00Z", "opening": None, "source": "unfinished run"}
    assert got["timed_day"] == {"timing_session": None, "timing_cpu": None}
    assert not any(t in json.dumps(got) for t in TIDS)
    accepted = section(records(gate_v_accepted={"approved": "2027-01-09T12:00:00Z"}))
    assert facts(accepted)["gate_v_accepted"] == "2027-01-09T12:00:00Z"
    gone = section()
    del gone["t_sets"]
    for bad in (gone, {**section(), "events": []}, {k: v for k, v in section().items() if k != "timing_session"}):
        with pytest.raises(ValueError):
            facts(bad)


def test_a_timing_kept_twice_names_its_timed_day():
    """The innermost carried_from, the first level without one (ra-2): the gate, the time and the macOS build."""
    first = {"gate_report_sha256": OLDER, "utc": "2027-01-01T09:00:00Z",
             "environment": {"macos": {"build": "BUILD-OF-THE-DAY"}}}
    second = {"gate_report_sha256": OLD, "utc": "2027-01-05T09:00:00Z", "environment": {"macos": {"build": "LATER"}},
              "carried_from": first}
    got = facts(section(records(timing_session={"carried_from": second}, timing_cpu={"carried_from": first})))
    want = {"opening": OLDER[:12], "utc": "2027-01-01T09:00:00Z", "macos_build": "BUILD-OF-THE-DAY"}
    assert got["timed_day"] == {"timing_session": want, "timing_cpu": want}
    r, _ = build(fact=got)
    (line,) = [x for x in lines_of(r) if "BUILD-OF-THE-DAY" in x.text and "timing_session" in x.text]
    assert OLDER[:12] in line.text and "2027-01-01T09:00:00Z" in line.text
    assert "BUILD" not in rep.render(standard()[0])


# ------------------------------------------------------------------ the wording flags


def test_w1_guaranteed_only_for_design_c_crc_and_the_keys_of_the_theorem():
    yes = {(d, m, f, k) for d, m, f, k in itertools.product(
        ("a", "b", "b_prime", "c", "d_a", "d_b"), ("crc", "ltt"), ("marginal", "groupwise"),
        ("smr", "smr_open_sea", "smr_coastal", "kept_fraction", "ship_weighted_miss"))
        if rep.w1_guaranteed(d, m, f, k)}
    assert yes == {("c", "crc", "marginal", "smr"), ("c", "crc", "groupwise", "smr"),
                   ("c", "crc", "groupwise", "smr_open_sea"), ("c", "crc", "groupwise", "smr_coastal")}
    for bad in (("e", "crc", "marginal", "smr"), ("c", "hb", "marginal", "smr"), ("c", "crc", "both", "smr")):
        with pytest.raises(ValueError):
            rep.w1_guaranteed(*bad)


def test_w2_the_category_sets_the_verb():
    assert rep.w2_e1_verb("holds", []) == {"verb": "holds", "undefined_note": False}
    assert rep.w2_e1_verb("approximately holds", ["coastal"]) == {"verb": "stays near alpha", "undefined_note": True}
    assert rep.w2_e1_verb("fails", []) == {"verb": "does not hold", "undefined_note": False}
    for bad in ("met", "Holds", "", None):
        with pytest.raises(ValueError):
            rep.w2_e1_verb(bad, [])


@pytest.mark.parametrize("ci, want", [
    ([-.05, .05], True), ([.01, .03], True), ([-.049, .049], True), ([-.05, math.nextafter(.05, 1)], False),
    ([math.nextafter(-.05, -1), 0.0], False), (None, False), (["-inf", .01], False), ([.0, "inf"], False)])
def test_w3_matches_at_the_boundary(ci, want):
    assert rep.w3_matches_open_sea({"ci": ci, "n_undefined": 4}) is want
    assert rep.w3_matches_open_sea(json.loads(json.dumps({"ci": ci}))) is want


def case(c, word=None, rejected=True, disagree=False):
    return {"case": c, "word": word, "rejected": rejected, "disagree": disagree}


@pytest.mark.parametrize("delta, ci, reject, want", [
    (-.12, (-.2, -.01), True, case(1, "fewer")), (.2, (.1, .3), True, case(1, "more")),
    (-.004, (.018242, .041739), True, case(2, disagree=True)), (.004, (-.04, -.01), True, case(2, disagree=True)),
    (-.12, (-.2, 0.0), True, case(2)), (.2, (0.0, .3), True, case(2)), (-.12, (-.2, .1), True, case(2)),
    (0.0, (-.2, -.1), True, case(2)), (None, None, True, case(2)), (-.12, None, True, case(2)),
    (-.12, (-.2, -.01), False, case(3, rejected=False)), (-.12, (-.2, -.01), 1, case(3, rejected=False)),
    (-.12, (-.2, -.01), None, case(3, rejected=False))])
def test_w3_direction_cases(delta, ci, reject, want):
    h = {"delta": delta, "ci": None if ci is None else list(ci), "reject": reject}
    assert rep.w3_kept_direction(h) == want


@pytest.mark.parametrize("delta, ci, reject, want", [
    ("-inf", ("-inf", -2.0), True, case(0)), ("-inf", ("-inf", "inf"), False, case(0, rejected=False)),
    (-7.5, (-9.0, -2.0), True, case(1, "reduces")), (-7.5, ("-inf", -2.0), True, case(1, "reduces")),
    (-7.5, (-9.0, 0.0), True, case(2)), (-7.5, (1.0, 2.0), True, case(2, disagree=True)),
    (7.5, (2.0, 9.0), True, case(2)), (7.5, (-9.0, -2.0), True, case(2, disagree=True)), ("inf", (1.0, "inf"), True,
    case(2)), (0.0, (-1.0, 1.0), True, case(2)), (-0.0, (-2.0, -1.0), True, case(2)), (None, None, True, case(2)),
    (None, None, False, case(3, rejected=False)), (-40.0, (-50.0, -30.0), False, case(3, rejected=False))])
def test_w4_cases_of_h5(delta, ci, reject, want):
    h = {"delta": delta, "ci": None if ci is None else list(ci), "reject": reject}
    assert rep.w4_false_positives(h) == want


def test_w4_refuses_a_bool_delta():
    with pytest.raises(ValueError):
        rep.w4_false_positives({"delta": True, "ci": [-1.0, -.5], "reject": True})


def test_w5_the_level_word_and_the_2x_permission():
    assert rep.w5_speed("primary") == {"two_x_title": True, "two_x_abstract": True, "s9_abstract": True,
                                       "labelled_secondary": False, "level": "primary", "two_x": True, "label": None}
    second, third = rep.w5_speed("secondary"), rep.w5_speed("not met")
    assert (second["two_x"], second["label"]) == (False, "secondary")
    assert (third["two_x"], third["label"], third["s9_abstract"]) == (False, None, False)
    with pytest.raises(ValueError):
        rep.w5_speed("tertiary")


def test_w7_the_scope_of_a_design():
    assert rep.w7_scope("a") == rep.w7_scope("d_a") == "revisited and new locations"
    assert rep.w7_scope("b") == rep.w7_scope("d_b") == "new locations"
    assert "new locations for calibration only" in rep.w7_scope("b_prime")
    assert "trained on D, which may share locations with T" in rep.w7_scope("b_prime")
    with pytest.raises(ValueError):
        rep.w7_scope("c")


def test_w8_the_s_cfar_rows():
    assert [r for r in (*rule_v3.TABLE_ROWS, "E1") if rep.w8_ak_rows(r)] == ["7", "8", "9", "9b", "E1"]


def test_the_k3_pivot():
    """Under K3 the points of H2 and H3 lie above 0: S-CFAR keeps more. The H2 and H3 sentence needs case 1 in both."""
    more = kept_test(delta=.3, ci=(.2, .4), a=80, b=50)
    touch = kept_test(delta=.3, ci=(0.0, .4), a=80, b=50)
    five = {"smr_open_sea": math.nextafter(.05, 1), "smr_coastal": .05}
    assert rep.k3_pivot(False, five, more, more) is None
    assert rep.k3_pivot(True, five, more, more) == {"open_sea": "above", "coastal": "equal to", "h2_h3": True}
    low = {"smr_open_sea": math.nextafter(.05, 0), "smr_coastal": None}
    assert rep.k3_pivot(True, low, more, touch) == {"open_sea": "below", "coastal": None, "h2_h3": False}
    assert rep.k3_pivot(True, five, touch, more)["h2_h3"] is False
    assert rep.k3_pivot(True, five, kept_test(), kept_test())["h2_h3"] is False  # "fewer" is the other direction


# ------------------------------------------------------------------ claims and the line check


def flags(**kw):
    """The flags under which every claim of one direction is allowed (H2, H3, H4 "fewer"), changed by ``kw``."""
    out = {"w1": {"design_c": {"marginal": ["smr"], "groupwise": ["smr", "smr_open_sea", "smr_coastal"]}},
           "w2": {"category": "holds", "verb": "holds", "undefined_note": False, "h1_rejected": True,
                  "headline": {"miss_control": True, "coastal": True}},
           "w3": {"matches": True, "H2": case(1, "fewer"), "H3": case(1, "fewer"), "H4": case(1, "fewer")},
           "w4": case(1, "reduces"), "w5": {"level": "primary", "two_x": True, "label": None},
           "k3_pivot": {"open_sea": "above", "coastal": "below", "h2_h3": True}}
    return {**out, **kw}


QUOTABLE = {"duty": frozenset({"An entry that rejects"}), "gflops": frozenset({"an upper bound"}),
            "e1": frozenset({"holds"}), "speed": frozenset({"primary"}), "table": frozenset({"primary"}),
            "secondary": frozenset({rep.FRONTIER_NAME})}


def faults(text, tag="table", subject="-", fl=None, quoted=()):
    return rep.line_faults(Line(tag, subject, text, tuple(quoted)), flags() if fl is None else fl, QUOTABLE)


#: the lines of design/probes/critic_honesty_phrases_out.txt, section 4
CRITIC_H = ("row 9 gives fewer false positives than row 3 at r*", "row 9 lowers the false positives at r*",
            "S-CFAR has fewer windows than S-CLS 800 in open sea", "S-CFAR keeps less than S-CLS 800",
            "S-CFAR is on par with the learned screen in open sea", "CFAR is equivalent to the learned screen",
            "CFAR is comparable to the learned screen in open sea", "S_9 shows a twofold speedup", "a 2-fold speedup",
            "row 9 doubles the speed of row 2", "row 9 halves the time of row 2",
            "marginal CRC under-covers coastal sub-images", "the miss rate stays below alpha",
            "the limit is met for row 5", "S_9 = 2.0x (secondary level)")
#: one sample per key of sheet 3.6 step (3)
KEYS = ("the rate is guaranteed", "a guarantee", "an upper bound", "it is bounded", "the limit holds",
        "the limit does not hold", "near alpha", "S-CFAR matches it", "they match", "S-CFAR keeps fewer windows",
        "S-CFAR keeps more windows", "it reduces false positives", "2x", "twice", "a two-fold gain", "H2 is rejected",
        "a rejection", "a significant difference", "significance", "the holdout split", "the hold-out split",
        "on xView3-SAR as a whole", "fewer", "more", "less", "lower", "lowers", "higher", "highest is higher",
        "smaller", "larger", "greater", "it exceeds", "exceeding", "faster", "slower", "better", "worse",
        "it outperforms", "it beats", "a reduction", "reducing", "it decreases", "it increases", "an improvement",
        "doubled", "tripled", "half of it", "it halves", "10-fold", "twofold", "tenfold", "2.5-fold", "equal",
        "equals", "equally", "the same", "similar", "similarly", "identical", "indistinguishable", "comparable",
        "equivalent", "on par", "hold", "holds", "met", "under-covers", "over-coverage", "undercovers",
        "overcoverage", "below alpha", "above alpha", "within alpha", "under alpha", "at most alpha", "1.8x", "1.8 x",
        "10 times", "1.5 times", "x2 faster", "x2", "x 2", "LOWER", "Faster",
        "2\u00d7", "a speedup of 1.5 \u00d7", r"2\times", r"S_9 is 1.5$\times$ row 2",
        r"a speedup of $\times2$", r"2\times3", r"$1.5\times_9$", r"N\times M", r"2{\times}3")


@pytest.mark.parametrize("text", [*CRITIC_H, *KEYS])
def test_the_refused_words(text):
    """Under all-true flags, on a line whose subject allows no claim, and with the words alone on every tag."""
    assert faults(text) != []
    for tag in rep.TAGS:
        assert faults(text, tag=tag) != [], tag
    with pytest.raises(ValueError) as e:
        rep.check_line(Line("table", "row 9", "secret 0.123: " + text), flags(), QUOTABLE)
    assert "secret" not in str(e.value) and "0.123" not in str(e.value)
    assert "'table'" in str(e.value) and "'row 9'" in str(e.value) and repr(faults(text)[0]) in str(e.value)


DB60 = ("S-CFAR GFLOPs counted on the direct linear path: {} of 30 T scenes have a valid value above 60 dB; the "
        "largest valid value of T is {} dB")


@pytest.mark.parametrize("text", [
    DB60.format(0, 33.5), DB60.format(1, 60.5), DB60.format(12, 71.25), "T ends: cut under contingent C-X2",
    "C-X3 scenes: 0 of D and 2 of T", "design (d), fold holdout_03: 19 folds, the fold has no threshold",
    "number 22: 2 entries; the first is listed", "not guaranteed", rep.K3_FALLBACK,
    "QC12: 3 marker lines in 2 entries of DEVIATIONS.md as it stood at the first opening; values not copied",
    "entry 38, text after the first opening: not copied",
    "DEVIATIONS.md changed other than by appending since the first opening; values not copied",
    "rejected", "unmatched at r*; matched recall; cut; drop; 400 by 400 px; results/xview3; 800 px"])
def test_the_templates_that_every_tag_may_hold(text):
    for tag in rep.TAGS:
        if text == "rejected":
            assert faults(text, tag=tag) == ["reject*"]
        else:
            assert faults(text, tag=tag) == [], (tag, text)


@pytest.mark.parametrize("name", ["DATA_PARAGRAPH", "LOCAL_LINE", "LABELLED_SET", "S8_12_NOTE", "S8_11_LINE",
                                  "UNITS_TEXT", "NNPACK_NOTE", "FRONTIER_NAME", "K3_FALLBACK", "QC12_BEGIN",
                                  "QC12_END"])
def test_every_constant_passes_the_line_check(name):
    assert faults(getattr(rep, name), tag="duty") == []


def test_the_other_texts_pass_the_line_check():
    for text in (*rep.K_CONSEQUENCE.values(), *rep.DUTY_NAMES, *map(rep.w7_scope, ("a", "b", "b_prime", "d_a", "d_b")),
                 *(x for w in rep.SECONDARY_WORDING.values() for x in w), *rep.DERIVED.values()):
        assert faults(text, tag="secondary") == [], text
    assert set(rep.SECONDARY_WORDING) >= {*xrun.R8A_RECORD_KINDS, "timing_decisions", "timing_gflops", "timing_cpu",
                                          "table1_rows", "table1_match"}
    assert rep.SECONDARY_WORDING["table1_rows"][1] == "secondary, s11.1 (alpha 0.02 and 0.10)"
    assert rep.SECONDARY_WORDING["table1_match"][1] == "secondary, s11.4 (r = 0.60)"
    assert faults(r"\timeslot \otimes") == []  # commands that only begin or end like the times sign


def test_a_claim_sentence_stands_for_itself():
    """Every claim sentence is found as itself wherever it stands: the few that hold no refused word too."""
    assert len(set(rep.CLAIMS.values())) == len(rep.CLAIMS)
    bare = [k for k, s in rep.CLAIMS.items()
            if not any(re.search(p, s, re.I) for p in rep.REFUSED.values())]
    assert bare == ["row 3 unreached", *(f"pivot {g} {w}" for g in rep.PANELS for w in ("above", "below"))]
    for key in (*bare, "rejected", "H2 fewer", "headline coastal", "pivot H2 H3", "2x"):
        assert faults("so " + rep.CLAIMS[key] + ".", "secondary") == [key]


@pytest.mark.parametrize("tag, subject, want", [
    ("e1", "E1", {"E1 holds"}), ("e1", "H1", set()), ("e1", "-", set()),
    ("holm", "H1", {"rejected"}), ("holm", "H2", {"rejected", "matches", "H2 fewer"}),
    ("holm", "H3", {"rejected", "H3 fewer"}), ("holm", "H4", {"rejected", "H4 fewer"}),
    ("holm", "H5", {"rejected", "H5 reduces"}), ("holm", "-", set()), ("holm", "E1", set()),
    ("headline", "headline", {"headline miss control", "headline coastal"}), ("headline", "-", set()),
    ("pivot", "pivot", {"pivot open_sea above", "pivot coastal below", "pivot H2 H3"}), ("speed", "row 9", {"2x"}),
    ("speed", "row 5", set()), ("design_c", "-", {"design (c)"}), ("table", "row 9", set()),
    ("secondary", "-", set()), ("exploratory", "-", set()), ("duty", "-", set()), ("data", "-", set()),
    ("header", "-", set()), ("gflops", "-", set())])
def test_the_allowed_claims_of_a_subject(tag, subject, want):
    assert rep.allowed_claims(tag, subject, flags()) == want | {"not guaranteed"}
    assert rep.allowed_claims(tag, subject, rep.NO_FLAGS) - {"not rejected"} == {"not guaranteed"}


def test_an_unknown_tag_is_refused():
    with pytest.raises(ValueError):
        rep.allowed_claims("title", "-", flags())


def test_the_claims_follow_the_flag_of_their_own_subject():
    c = rep.CLAIMS
    mixed = flags(w3={"matches": False, "H2": case(1, "fewer"), "H3": case(2), "H4": case(1, "more")})
    assert faults(c["H2 fewer"], "holm", "H2", mixed) == []
    for key in ("H3 fewer", "H3 more", "H2 fewer", "H4 more", "matches", "H5 reduces", "row 3 unreached"):
        assert faults(c[key], "holm", "H3", mixed) == [key]
    assert faults("H2: " + c["not rejected"], "holm", "H2") == ["not rejected"]
    off = flags(w3={"matches": True, "H2": case(3, rejected=False), "H3": case(1, "more"), "H4": case(1, "more")})
    assert faults("H2: " + c["not rejected"] + "; " + c["matches"], "holm", "H2", off) == []
    assert faults("H2: " + c["rejected"], "holm", "H2", off) == ["rejected"]
    assert faults("H2: " + c["H2 more"], "holm", "H2", off) == ["H2 more"]
    near = flags(w2={"verb": "stays near alpha", "headline": {"miss_control": False, "coastal": False},
                     "h1_rejected": False})
    assert faults("E1 holds", "e1", "E1", near) == ["E1 holds"]
    assert faults("E1 stays near alpha", "e1", "E1", near) == []
    assert faults("E1 does not hold", "e1", "E1", near) == ["E1 does not hold"]
    assert faults(c["headline coastal"], "headline", "headline", near) == ["headline coastal"]
    zero = flags(w4=case(0))
    assert faults(c["row 3 unreached"] + ", " + c["rejected"], "holm", "H5", zero) == []
    assert faults(c["H5 reduces"], "holm", "H5", zero) == ["H5 reduces"]
    assert faults(c["row 3 unreached"], "holm", "H5") == ["row 3 unreached"]
    second = flags(w5={"level": "secondary", "two_x": False, "label": "secondary"})
    assert faults(c["2x"], "speed", "row 9", second) == ["2x"] and faults(c["2x"], "speed", "row 9") == []
    pivot = flags(k3_pivot={"open_sea": "below", "coastal": None, "h2_h3": False})
    assert faults(c["pivot open_sea below"], "pivot", "pivot", pivot) == []
    for key in ("pivot open_sea above", "pivot coastal below", "pivot coastal equal to", "pivot H2 H3"):
        assert faults(c[key], "pivot", "pivot", pivot) == [key]
        assert faults(c[key], "pivot", "pivot", flags(k3_pivot=None)) == [key]
    assert faults(c["design (c)"], "design_c", "-") == [] and faults(c["design (c)"], "secondary", "-") != []


def test_the_longest_claim_is_found_first_and_the_rest_is_scanned():
    c = rep.CLAIMS
    assert faults(c["pivot H2 H3"], "pivot", "pivot") == []  # it holds "rejected under Holm" and names H2 and H3
    assert faults(c["H2 fewer"] + " and fewer", "holm", "H2") == ["fewer"]
    assert faults("H2: " + c["H2 fewer"] + "; H3 not shown", "holm", "H2") == ["two hypotheses"]
    assert faults("H2 and H3", "holm", "H2") == ["two hypotheses"] == faults("H1, H5", "table")
    assert faults("H2, H2", "holm", "H2") == []
    assert faults("H2 not guaranteed", "holm", "H2") == []


def test_the_interval_words_are_refused_for_design_c_only():
    for text in ("95% CI [0.1, 0.2]", "a confidence interval"):
        assert faults(text, "design_c") == ["95% CI" if "95%" in text else "confidence interval"]
        assert faults(text, "holm", "H2") == [] == faults(text, "secondary")


def test_a_quoted_string_must_be_held_for_its_tag():
    assert faults("entry: {0}", "duty", quoted=["An entry that rejects"]) == []
    assert faults("S_row: {0}", "speed", "row 9", quoted=["An entry that rejects"]) == ["quoted"]
    assert faults("H2: {0}", "holm", "H2", quoted=["holds"]) == ["quoted"]
    assert faults("{0}", "e1", "E1", quoted=["holds "]) == ["quoted"]
    assert faults("{0}", "gflops", quoted=["an upper bound"]) == []
    assert faults("{0}", "table", quoted=["an upper bound"]) == ["quoted"]
    for tag in ("holm", "headline", "pivot", "design_c", "exploratory", "data", "header"):
        assert faults("{0}", tag, quoted=["primary"]) == ["quoted"]


def test_every_fault_of_a_line_is_listed():
    got = faults("E1 holds; it is faster and 2x; H2 and H3", "secondary", quoted=["zz"], fl=rep.NO_FLAGS)
    assert set(got) == {"quoted", "E1 holds", "faster", "2x", "two hypotheses"} and len(got) == 5
    assert rep.check_line(Line("secondary", "-", "a plain line"), rep.NO_FLAGS, {}) is None


def deviations_head():
    """The project's DEVIATIONS.md before its first entry numbered above 34 (a cut by position; qe-1, vf-1)."""
    out = []
    for line in (PROJECT / "DEVIATIONS.md").read_text(encoding="utf-8").splitlines(keepends=True):
        m = re.match(r"\*\*(\d+)\.", line)
        if m and int(m.group(1)) > 34:
            break
        out.append(line)
    return "".join(out)


def test_the_titles_of_the_first_34_entries_pass_as_quoted_lines():
    got = titles(deviations_head())
    assert sorted(got) == list(range(1, 35)) and max(map(len, got.values())) <= 113
    for n, title in got.items():
        line = Line("duty", "-", f"number {n}: {{0}}", (title,))
        assert rep.line_faults(line, rep.NO_FLAGS, {"duty": frozenset(got.values())}) == []
        assert rep.line_faults(line._replace(tag="speed"), flags(), {"duty": frozenset(got.values())}) == ["quoted"]
    assert any(faults(t) for t in got.values())  # entry 7 holds "rejected": unquoted it would be refused


# ------------------------------------------------------------------ DEVIATIONS.md and QC12


def test_no_line_of_the_first_34_entries_is_a_marker():
    text = deviations_head()
    assert not {B, E} & {x.rstrip() for x in text.splitlines()}
    assert rep.qc12_lines(text) == {"n_markers": 0, "in_form": True, "lines": []}


def test_the_entry_texts_follow_the_entry_rule():
    text = "head\n**1. a** x\n** 2. no**\n**2 no\n**10. b**\n**10. c**\r\nz\f**3. d**\nlast"
    got = rep.deviation_entry_texts(text)
    assert got == [(None, "head\n"), (1, "**1. a** x\n** 2. no**\n**2 no\n"), (10, "**10. b**\n"),
                   (10, "**10. c**\r\nz\f"), (3, "**3. d**\nlast")]
    for t in (text, "", "**5. x", "no entry", (PROJECT / "DEVIATIONS.md").read_text(encoding="utf-8")):
        got = rep.deviation_entry_texts(t)
        assert "".join(x for _, x in got) == t
        assert [n for n, _ in got if n is not None] == x_tcachelist.deviation_entry_numbers(t)
        assert [n for n, _ in got][0] is None and [n for n, _ in got].count(None) == 1


@pytest.mark.parametrize("marks, n, in_form, lines", [
    ([], 0, True, []), ([B, "a", "b", E], 2, True, ["a", "b"]), ([B], 1, False, []),
    ([B, E], 2, False, []), ([B, "", " \t", E], 2, False, []), ([B, "", "a", E], 2, True, ["", "a"]),  # no value
    ([E], 1, False, []), ([E, "a", B], 2, False, []), ([B, B, "a", E], 3, False, []), ([B, "a", B], 2, False, []),
    ([B, "a", E, B, "b", E], 4, False, []), ([B + "  ", "a ", E + "\t"], 2, True, ["a "]),
    ([" " + B, "a", E], 1, False, []), (["see " + B + " below", "x"], 0, True, [])])
def test_the_markers_of_one_piece(marks, n, in_form, lines):
    assert rep.qc12_lines("\n".join(["before", *marks, "after"])) == {"n_markers": n, "in_form": in_form,
                                                                     "lines": lines}


def test_the_prefix_of_the_first_opening():
    data = "a\u00b1\nbb\n\nccc\nd".encode()
    for k in (0, 3, 4, 6, 7, 8, 11, 12, 13):
        want = k if k in (3, 4, 6, 7, 8, 11, 12, 13) else None  # 0 is no state of the file: it does not start with \n
        assert rep.opening_prefix(data, hashlib.sha256(data[:k]).hexdigest()) == want, k
    for k in (1, 2, 5, 9, 10):
        assert rep.opening_prefix(data, hashlib.sha256(data[:k]).hexdigest()) is None
    assert rep.opening_prefix(data, "0" * 64) is None
    assert rep.opening_prefix(b"", hashlib.sha256(b"").hexdigest()) == 0


PAIR = f"{B}\nF1_D 0.75\n{E}\n"


def qc12(*parts, opened=None, openings=None):
    """qc12_state of the joined parts; the first opening saw the first ``opened`` of them."""
    text = "".join(parts)
    seen = "".join(parts[:len(parts) if opened is None else opened])
    return rep.qc12_state(text.encode(), openings or {G: {"utc": "2027-01-08T00:00:00Z",
                                                          "deviations": {"sha256": sha(seen)}}}, ORDERS)


def test_qc12_copies_the_one_pair_that_stood_at_the_first_opening():
    got = qc12("head\n", "**36. a**\n", "**37. b**\n" + PAIR, "**38. c**\n", opened=3)
    assert got["lines"] == ["F1_D 0.75"] and got["notes"] == []
    assert got["record"] == {"entry": 37, "n_markers": 2, "n_entries": 1, "n_lines": 1, "prefix_found": True,
                             "opening": G[:12], "later": []}


@pytest.mark.parametrize("parts, opened, entry", [
    (("**35. a**\n", "**36. the release entry**\n" + PAIR, "**37. b**\n"), None, 36),
    (("**37. b**\n" + PAIR, "**38. after a labels re-run**\n"), None, 37),
    (("**37. b**\n" + PAIR[:-1], "\n**38. c**\n"), 1, 37),  # no newline at the end of the file at the opening
    (("**37. b**\n", PAIR.replace(E, E + "  "), "State.\n"), None, 37)])
def test_qc12_copies_the_pair_of_any_entry_that_stood_at_the_first_opening(parts, opened, entry):
    got = qc12(*parts, opened=opened)
    assert (got["lines"], got["notes"], got["record"]["entry"]) == (["F1_D 0.75"], [], entry)


def test_qc12_reads_a_file_with_carriage_returns():
    got = qc12(*(x.replace("\n", "\r\n") for x in ("**37. b**\n" + PAIR, "**38. c**\n" + PAIR)), opened=1)
    assert got["lines"] == ["F1_D 0.75"] and got["record"]["later"] == [38] and got["record"]["prefix_found"] is True


NOT = "QC12: {} marker lines in {} entries of DEVIATIONS.md as it stood at the first opening; values not copied"


@pytest.mark.parametrize("parts, opened, counts, later, notes", [
    (("**37. b**\n", "**38. c**\n"), None, (0, 0), [], [NOT.format(0, 0)]),
    (("**37. b**\n" + PAIR, "**38. c**\n" + PAIR), None, (4, 2), [], [NOT.format(4, 2)]),
    (("**37. b**\n" + B + "\n" + PAIR,), None, (3, 1), [], [NOT.format(3, 1)]),
    (("**37. b**\n" + PAIR, "**38. c**\n" + E + "\n"), None, (3, 2), [], [NOT.format(3, 2)]),
    (("**37. b**\n", "**38. c**\n" + PAIR, "**39. d**\n" + B + "\n"), 1, (0, 0), [38, 39],
     [NOT.format(0, 0), "entry 38, text after the first opening: not copied"]),
    (("**37. b**\n", PAIR), 1, (0, 0), [37],
     [NOT.format(0, 0), "entry 37, text after the first opening: not copied"]),
    (("**37. b**\n", "**36. again**\n" + PAIR), 1, (0, 0), [36],
     [NOT.format(0, 0), "entry 36, text after the first opening: not copied"]),
    (("head\n" + PAIR, "**37. b**\n"), None, (2, 1), [], [NOT.format(2, 1)]),
    ((f"**37. b**\n{B}\n{E}\n",), None, (2, 1), [], [NOT.format(2, 1)]),  # no value stands between the markers
    ((f"**37. b**\n{B}\n\n  \n{E}\n",), None, (2, 1), [], [NOT.format(2, 1)])])
def test_qc12_copies_nothing_else(parts, opened, counts, later, notes):
    got = qc12(*parts, opened=opened)
    assert got["lines"] == [] and got["notes"] == notes
    r = got["record"]
    assert (r["entry"], r["n_lines"], r["prefix_found"]) == (None, 0, True)
    assert ((r["n_markers"], r["n_entries"]), r["later"]) == (counts, later)


@pytest.mark.parametrize("between", ["", "\n \n"])
def test_a_pair_without_a_value_is_not_quoted_and_leaves_item_20_open(between):
    """The report says that nothing was copied, never "published values, quoted" over an empty place; exit item 20 is
    not met with the same record field."""
    r, _ = build(text=f"**37. b**\n{B}\n{between}{E}\n")
    text = section_text(r, "Official F1")
    assert NOT.format(2, 1) in text and "published values, quoted" not in text and r["qc12"]["entry"] is None
    facts_ = exit_facts()
    exit_rec(facts_, "results_report")["qc12"] = r["qc12"]
    got = exit_item(facts_, 20)
    assert got["status"] == "not_met" and "QC12 values not copied (2 marker line(s) in 1 entries" in got["evidence"]


def test_qc12_names_text_after_the_opening_beside_a_copied_pair():
    got = qc12("**37. b**\n" + PAIR, "**38. c**\n" + PAIR, opened=1)
    assert got["lines"] == ["F1_D 0.75"] and got["record"]["entry"] == 37 and got["record"]["later"] == [38]
    assert got["notes"] == ["entry 38, text after the first opening: not copied"]


def test_qc12_takes_the_opening_with_the_earliest_time_and_the_file_as_it_stood_then():
    text = "**36. a**\n" + "**37. b**\n" + PAIR
    openings = {G: {"utc": "2027-01-08T00:00:00Z", "deviations": {"sha256": sha(text)}},
                OLD: {"utc": "2027-01-07T00:00:00Z", "deviations": {"sha256": sha("**36. a**\n")}}}
    got = qc12(text, openings=openings)
    assert got["record"]["opening"] == OLD[:12] and got["record"]["later"] == [37] and got["lines"] == []
    changed = {G: {"utc": "2027-01-08T00:00:00Z", "deviations": {"sha256": "0" * 64}}}
    got = qc12(text, openings=changed)
    assert got["notes"] == ["DEVIATIONS.md changed other than by appending since the first opening; values not copied"]
    assert got["record"] == {"entry": None, "n_markers": None, "n_entries": None, "n_lines": 0, "prefix_found": False,
                             "opening": G[:12], "later": []}


def test_qc12_lines_and_titles_go_through_t_places():
    got = qc12(f"**37. b**\n{B}\nscene {TIDS[1]} and {DIDS[0]}\n{E}\n")
    assert got["lines"] == ["scene T place 2 and D place 1"]
    dev, _ = deviation_inputs()
    assert dev["entries"] == [[1, "The first entry. text", 1], [2, "A title with T place 7 in it. text", 1],
                              [37, "The raster check. text", 1]]
    assert dev["sha256"] == sha(DEV) and dev["last"] == 37


def test_scene_ids_of_a_qc12_line_reach_no_output():
    r, _ = build(text=DEV.replace("F1_S 0.5", f"F1_S 0.5 on {TIDS[2]} and {PIDS[0]}"))
    md = rep.render(r)
    assert "F1_S 0.5 on T place 3 and public place 1" in md.split("\n")
    for text in (md, json.dumps(r)):
        assert rep.no_t_id(text, TIDS) is None and PIDS[0] not in text


def test_the_deviations_list_keeps_the_file_order_and_counts_repeats():
    text = "**2. b**\n**1. a**\n**2. c**\n**40. d**\n**40. e**\n**40. f**\n"
    entries = {n: {"title": t} for n, t in titles(text).items()}
    got = rep.deviations_state(text.encode(), entries, [2, 1, 2, 40, 40, 40], ORDERS)
    assert got["entries"] == [[2, "b", 2], [1, "a", 1], [40, "d", 3]] and got["last"] == 40
    for numbers in ([2, 1, 2], [2, 1, 40, 41], []):
        with pytest.raises(ValueError):
            rep.deviations_state(text.encode(), entries, numbers, ORDERS)


# ------------------------------------------------------------------ the report


def md_text(md):
    """The md with the wrapped lines of a list item joined again (a continued line starts with two spaces)."""
    return re.sub(r"\n  (?=\S)", " ", md)


def test_the_report_is_traced():
    r, _ = standard()
    read = files()
    shas = {n: sha(n) for names in NAMES.values() for n in names}
    for nid, x in r["numbers"].items():
        assert x["id"] == nid
        if "file" in x:
            assert x["sha256"] == shas[x["file"]] and len(x["record_sha256"]) == 64
            assert repr(rep.at(read[x["file"]], x["at"])) == repr(x["value"])
        elif "log" in x:
            assert x["what"] and set(x) == {"id", "value", "log", "what", "record_sha256"}
        else:
            assert x["derived"] in rep.DERIVED.values()
            assert all(i in r["numbers"] or i in shas or i.startswith("G0-X") for i in x["from"]) and x["from"]
    used = {n for x in lines_of(r) for n in x.numbers}
    assert used <= set(r["numbers"]) and all(faults(s["title"], tag="duty") == [] for s in r["sections"])
    assert r == json.loads(json.dumps(r, allow_nan=False)) and build()[0] == r
    assert {"derived", "log", "file"} <= {k for x in r["numbers"].values() for k in x}
    assert r["opening"] == G[:12] and r["gate_report_sha256"] == G
    assert r["sources"]["e1.json"] == {"kind": "e1", "sha256": sha("e1.json"),
                                       "record_sha256": x_cachelist.record_sha256(records()["e1"])}
    assert set(rep.RECORD_FIELDS) <= set(r)


def test_a_stored_number_is_never_computed_again():
    """The stored SMR of row 9 does not follow from its stored counts: the report shows the stored value (rail 5)."""
    read = files()
    run_of(read["table1_rows.json"]["rows"], "9", .05)["pooled"]["smr_open_sea"] = .777
    read["e2.json"]["s_row"]["rows"]["9"]["min_per_scene"] = 1.0625
    r, _ = build(read)
    assert r["numbers"]["smr_9_open_sea"]["value"] == .777 and "0.777 (1.0 of 40" in md_text(rep.render(r))
    assert r["numbers"]["s_row_min_9"]["value"] == 1.0625


def test_the_shares_of_the_always_kept():
    """Row 9 of world R: 14 of 84 coastal units always kept, 1 of 41 ship-bearing ones left out; open sea none."""
    r, _ = standard()
    n = r["numbers"]
    assert n["ak_share_9_coastal"]["value"] == {"n_ak": 14, "n_units": 84, "share_all": 14 / 84, "n_left_out": 1,
                                                "n_ship_bearing_all": 41, "share_left_out": 1 / 41}
    assert n["ak_share_9_open_sea"]["value"]["share_all"] == 0.0
    assert n["e1_ak_share_coastal"]["value"] == {"n_ak": 22, "n_units": 132, "share_all": 22 / 132, "n_left_out": 1,
                                                 "n_ship_bearing_all": 61, "share_left_out": 1 / 61}
    assert "ak_share_5_coastal" not in n
    read = files()
    run_of(read["table1_rows.json"]["rows"], "9", .05)["pooled"].update(n_units_coastal=0, n_ak_coastal=0)
    got = build(read)[0]
    assert got["numbers"]["ak_share_9_coastal"]["value"]["share_all"] is None
    (line,) = [x for x in lines_of(got, "table", "row 9") if "ak_share_9_coastal" in x.numbers]
    assert "no units" in line.text


def test_the_derived_numbers_of_the_timing():
    """Totals 10 i + k + 0.01 q^2 for q = 0 to 4: offsets 0, .01, .04, .09, .16, median .04, quartiles .01 and .09."""
    r, _ = standard()
    n = r["numbers"]
    assert n["seconds_2"]["value"] == {"median": 25.54, "min": 21.04, "max": 30.04}
    assert n["screen_seconds_2"]["value"]["median"] == pytest.approx(.25 * 25.54, rel=1e-12)
    assert n["stage_iqr_2_decode_1"]["value"] == pytest.approx(.5 * .08, rel=1e-9)
    assert n["run_iqr_2_1"]["value"] == pytest.approx(.08, rel=1e-9)
    assert n["s_row_max_9"]["value"] == {"value": 2.5, "place": 10} == n["e2_max_per_scene"]["value"]
    assert n["s_row_max_5"]["value"] == {"value": 1.875, "place": 10}
    assert n["unscored_2"]["value"] == {"no_prediction": 2, "no_ground_truth": 1, "all_dropped": 1, "scored": 11}
    read = files()
    read["e2.json"]["e2"]["per_scene"].update({"3": 2.5, "10": 1.0})
    assert build(read)[0]["numbers"]["e2_max_per_scene"]["value"] == {"value": 2.5, "place": 3}


def test_a_stage_median_that_the_session_file_does_not_give_is_an_error():
    read = files()
    held = read["timing.json"]["stages"]["9"]["screen"]
    held["4"] = math.nextafter(held["4"], 0)
    with pytest.raises(ValueError) as e:
        build(read)
    assert "stage" in str(e.value)
    read = files()
    read["session_1.jsonl"] = [x for x in read["session_1.jsonl"] if (x.get("row"), x.get("place")) != ("9", 4)]
    with pytest.raises(ValueError):
        build(read)


def boundary_worlds():
    """Every flag at each of its states: (name, the keyword arguments of ``files``)."""
    up, down = kept_test(delta=.3, ci=(.2, .4), a=80, b=50), kept_test()
    off, odd = kept_test(reject=False), kept_test(delta=-.01, ci=(.02, .04))
    zero = h5_test(delta="-inf", ci=("-inf", -2.0), fp_b=None, delta_blocks="-inf", difference=None)
    both = h5_test(delta=None, ci=None, reject=False, fp_a=None, fp_b=None, delta_blocks=None, difference=None, p=1.0,
                   p_holm=1.0)
    return [("plain", {}), ("near", {"category": "approximately holds", "level": "primary"}),
            ("fails", {"category": "fails", "level": "not met", "h": {"H2": off, "H3": off, "H4": up, "H5": zero}}),
            ("k3", {"k3": True, "h": {"H2": up, "H3": up, "H4": odd, "H5": h5_test(reject=False)}}),
            ("k3 no direction", {"k3": True, "h": {"H2": up, "H3": kept_test(delta=.3, ci=(0.0, .4)), "H5": both}}),
            ("matches", {"h": {"H2": kept_test(delta=.01, ci=(-.05, .05), reject=False), "H4": odd,
                               "H5": h5_test(delta=3.0, ci=(1.0, 4.0), fp_a=11.75)}}),
            ("no manual", {"manual": False, "gate_v": "accepted", "r_star": None, "h": {"H3": down}}),
            ("row 3 unreached", {"h": {"H5": {**zero, "reject": False, "p_holm": .3}}}),
            ("r 0.70", {"r_star": .7, "h": {"H5": h5_test(delta="inf", ci=(1.0, "inf"), fp_a=None, delta_blocks="inf",
                                                          difference=None, reject=False)}})]


@pytest.mark.parametrize("name, kw", boundary_worlds(), ids=[n for n, _ in boundary_worlds()])
def test_every_line_of_a_full_report_passes_under_boundary_flags(name, kw):
    read = files(**kw)
    r, quotable = build(read)
    assert r["duties"] == list(rep.DUTY_NAMES)
    for line in lines_of(r):
        rep.check_line(line, r["flags"], quotable)
        assert line.tag in rep.TAGS and line.text.isascii()
        assert len(line.quoted) == len(set(re.findall(r"\{(\d)\}", line.text)))
        speedups = [n for n in line.numbers if n.startswith(("e2_", "s_row_"))]
        assert not speedups or line.tag in ("speed", "table"), line
    md = rep.render(r)
    assert md.isascii() and max(map(len, md.split("\n"))) <= 120 and md.endswith("\n")
    for t in (*TIDS, *PIDS, *DIDS, *VIDS):
        assert t not in md and t not in json.dumps(r)
    assert "nan" not in md.lower().split() and "None" not in md


def holm(r, h):
    """The line of hypothesis h in the section of the Holm family."""
    (s,) = [s for s in r["sections"] if s["title"].startswith("Holm")]
    (x,) = [x for b in s["blocks"] for x in b["lines"] if x["subject"] == h]
    return x["text"]


def claims_in(text):
    out = []
    for key, s in sorted(rep.CLAIMS.items(), key=lambda x: -len(x[1])):
        if s in text:
            out.append(key)
            text = text.replace(s, "")
    return sorted(out)


def test_the_holm_lines_hold_exactly_their_claims():
    worlds = {n: build(files(**kw))[0] for n, kw in boundary_worlds()}
    want = {("plain", "H1"): ["rejected"], ("plain", "H2"): ["H2 fewer", "rejected"],
            ("plain", "H3"): ["H3 fewer", "rejected"], ("plain", "H4"): ["not rejected"],
            ("plain", "H5"): ["H5 reduces", "rejected"], ("fails", "H2"): ["not rejected"],
            ("fails", "H4"): ["H4 more", "rejected"], ("fails", "H5"): ["rejected", "row 3 unreached"],
            ("row 3 unreached", "H5"): ["not rejected", "row 3 unreached"],
            ("k3", "H2"): ["H2 more", "rejected"], ("k3", "H4"): ["rejected"], ("k3", "H5"): ["not rejected"],
            ("k3 no direction", "H3"): ["rejected"], ("k3 no direction", "H5"): ["not rejected"],
            ("matches", "H2"): ["matches", "not rejected"], ("matches", "H4"): ["rejected"],
            ("matches", "H5"): ["rejected"], ("r 0.70", "H5"): ["not rejected"]}
    for (name, h), keys in want.items():
        assert claims_in(holm(worlds[name], h)) == keys, (name, h)
    odd = "rejected under Holm; point and interval disagree in sign; no direction stated"
    none = "rejected under Holm; no direction stated"
    assert odd in holm(worlds["k3"], "H4") and odd in holm(worlds["matches"], "H4")
    assert none in holm(worlds["k3 no direction"], "H3") and none in holm(worlds["matches"], "H5")
    assert "no direction stated" not in holm(worlds["plain"], "H2") + holm(worlds["plain"], "H4")
    text = holm(worlds["fails"], "H5")
    assert "row 9 1.25" in text and "row 3 not reached" in text and "[-inf, -2.0]" in text and "-inf" in text
    assert "p 0.004" in text and "Holm p 0.016" in text
    text = holm(worlds["plain"], "H2")
    for part in ("delta -0.2", "[-0.3, -0.1]", "p 0.004", "Holm p 0.02", "40", "60", "100", "undefined replicates 0"):
        assert part in text


def section_text(r, start):
    (s,) = [s for s in r["sections"] if s["title"].startswith(start)]
    return "\n".join(x["text"].format(*x["quoted"]) for b in s["blocks"] for x in b["lines"])


def test_the_headline_and_the_pivot():
    c = rep.CLAIMS
    worlds = {n: build(files(**kw))[0] for n, kw in boundary_worlds()}
    assert claims_in(section_text(worlds["plain"], "Headline")) == ["headline coastal", "headline miss control"]
    assert claims_in(section_text(worlds["near"], "Headline")) == []
    one = build(files(h={"H1": {"delta": .01, "ci": [-.1, .1], "p": .4, "n_undefined": 0, "p_holm": .4,
                                "reject": False}}))[0]
    assert claims_in(section_text(one, "Headline")) == ["headline miss control"]
    text = section_text(worlds["k3"], "Headline")
    five = run_of(files()["table1_rows.json"]["rows"], "5", .05)["pooled"]
    side = {g: "above" if five[f"smr_{g}"] > .05 else "below" for g in rep.PANELS}
    assert claims_in(text) == sorted(["pivot H2 H3", *(f"pivot {g} {side[g]}" for g in rep.PANELS)])
    assert repr(five["smr_coastal"]) in text and repr(five["kept_fraction"]) in text and "manual-only" in text
    assert "trained on D, which may share locations with T" in text and rep.K3_FALLBACK not in text
    text = section_text(worlds["k3 no direction"], "Headline")
    assert rep.K3_FALLBACK in text and c["pivot H2 H3"] not in text
    assert "H2: delta 0.3" in text and "H3: delta 0.3" in text
    for r in worlds.values():
        assert ("stays near alpha" in section_text(r, "E1")) == (r["flags"]["w2"]["verb"] == "stays near alpha")


def test_the_e1_section():
    for category, verb in (("holds", "E1 holds"), ("approximately holds", "E1 stays near alpha"),
                           ("fails", "E1 does not hold")):
        r, _ = build(files(category=category))
        (line,) = [x for x in lines_of(r, "e1", "E1") if claims_in(x.text)]
        assert verb in line.text and line.quoted == (category,) and category not in line.text.replace(verb, "")
    read = files(category="approximately holds")
    read["e1.json"]["undefined_groups"] = ["coastal"]
    read["e1.json"]["groups"]["coastal"].update(smr=None, p95=None, ci95=None)
    text = section_text(build(read)[0], "E1")
    assert "no defined SMR" in text and "coastal" in text
    assert "no defined SMR" not in section_text(standard()[0], "E1")
    text = section_text(standard()[0], "E1")
    for part in ("0.0333", "2.0 of 60", "0.06666666666666667", "over scorable ship-bearing sub-images", "22 of 132",
                 "1 of 61", "manual-only SMR 0.1", "H1", "0.0833", "5.0 of 60"):
        assert part in text, part


def test_the_numbers_that_the_rule_asks_for_beside_a_point():
    """The 95th percentile over all replicates (not over the defined ones), the CI and the undefined replicates of E1;
    the block estimate of H5 with its difference (s10, DEC30 item 4); the unadjusted p of H1 (s10); the ship-weighted
    miss rate of every run (s2.8); the score that a scope line names."""
    read = files()
    for g, p in (("open_sea", .0711), ("coastal", .0722)):
        read["e1.json"]["groups"][g].update(p95=p, p95_defined=.0699, n_undefined=3, ci95=[.0101, .0808])
    r, _ = build(read)
    text = section_text(r, "E1")
    for p in (.0711, .0722):
        assert f"95th percentile of the bootstrap {p}; 95% CI [0.0101, 0.0808]; undefined replicates 3" in text
    assert "0.0699" not in text
    assert "from the blocks -7.25, difference -0.25" in holm(r, "H5")
    assert "p 0.001 (one-sided), Holm p 0.005" in holm(r, "H1")
    for row, alpha in MAIN_ROWS:
        x = run_of(read["table1_rows.json"]["rows"], row, alpha)["pooled"]
        (line,) = [y for y in lines_of(r, "table", f"row {row}") if f"ship_weighted_miss_{row}" in y.numbers]
        assert line.text.endswith(f" | {x['ship_weighted_miss']!r}")
    assert "row 2: F1_D counts 11 of the 14 T scenes" in section_text(r, "Official F1")


def test_the_table_of_the_main_text():
    r, _ = standard()
    text, md = section_text(r, "Table I"), md_text(rep.render(r))
    rows = files()["table1_rows.json"]["rows"]
    for row, alpha in MAIN_ROWS:
        x = run_of(rows, row, alpha)
        assert (f"{row} | {x['n_eval_scenes']} | {x['windows_per_scene']!r} | {x['pooled']['kept_fraction_open_sea']!r}"
                f" | {x['pooled']['kept_fraction_coastal']!r}") in text
        for g in rep.PANELS:
            (line,) = [y for y in lines_of(r, "table", f"row {row}") if f"smr_{row}_{g}" in y.numbers]
            scorable = "over scorable ship-bearing sub-images" in line.text
            assert scorable is (row in ("7", "8", "9", "9b")) is ("always kept" in line.text)
            assert repr(x["pooled"][f"smr_{g}"]) in line.text and "manual-only SMR" in line.text
    assert "r* = 0.65, set by: 5b; rows left out because they reach no level of C4: 10; the numbers at" in text
    assert "10 | 0.0 | 0.0 | not reached" in text and "recall 0.70 are exploratory" in text
    assert "9 revisited and 5 new" in text and "not guaranteed" in text and "ship-weighted" in text
    assert "| 9 | 14 | 9.571428571428571 |" in md
    assert "new locations for calibration only" in text and "9 | seconds | 115.54 | 111.04 | 120.04" in text
    assert "9 | screen seconds | 28.885 | 27.76 | 30.01" in text and "9 | GFLOPs | 1374.5 | 1374.5 | 1374.5" in text
    none = section_text(build(files(r_star=None))[0], "Table I")
    assert "r* = undefined" in none and "\n9 | no r* | " in none
    assert "recall 0.70 are exploratory" not in section_text(build(files(r_star=.7))[0], "Table I")


def test_without_a_start_of_gate_v_no_time_is_said():
    lines = [x.text for x in lines_of(build(fact={**facts(), "gate_v_first_start": None})[0])]
    assert not any("Outcome data were seen" in x for x in lines)
    assert sum("Outcome data were seen" in x.text for x in lines_of(standard()[0])) == 1


def test_the_manual_only_numbers_follow_the_flag_of_their_own_file():
    read = files()
    read["table1_rows.json"]["manual_available"] = False
    got = rep.main_paths(read)
    assert "e1_manual_smr_coastal" in got and "manual_smr_9_coastal" not in got


def test_the_manual_source_that_is_missing_is_named():
    r, _ = build(files(manual=False))
    text = "\n".join(x.text for x in lines_of(r))
    assert "manual-only SMR" in text and "unavailable" in text
    (line,) = [x for x in lines_of(r, "header") if x.quoted]
    assert line.quoted == ("validation: ais, ais/manual; public: Manual, ais",)
    assert line.text.endswith("the source values that G0-X item 10 logged are {0}")
    assert r["flags"]["w9"] == {"table1": False, "e1": False}
    assert not any("ais/manual" in x.text + "".join(x.quoted) for x in lines_of(standard()[0]))


@pytest.mark.parametrize("name, shown", [
    ("<NA>", "<NA>"), ("a{b}", "a{b}"), ("{0}", "{0}"), ("holdout", "holdout"), ("matched more", "matched more"),
    ("rs x2", "rs x2"), ("na\u00efve", "na\\u00efve"), ("\U0001d538", "\\U0001d538")])
def test_a_logged_source_name_is_held_and_printed_as_it_is(name, shown):
    """A missing source is logged as "<NA>" (xlabels.NA_KEY): no name is read as a number id, a format field or a claim
    word; a character outside ASCII is its escape."""
    r, quotable = build(files(manual=False), {**facts(), "sources_logged": {"validation": ["ais", name],
                                                                            "public": ["ais"]}})
    held = f"validation: ais, {shown}; public: ais"
    assert quotable["header"] == {held} and f"item 10 logged are {held}" in md_text(rep.render(r))
    (line,) = [x for x in lines_of(r, "header") if x.quoted]
    with pytest.raises(ValueError, match="quoted"):
        rep.check_line(line._replace(quoted=("validation: another",)), r["flags"], quotable)


def test_the_speed_lines():
    for level, claim in (("primary", ["2x"]), ("secondary", []), ("not met", [])):
        r, _ = build(files(level=level))
        (line,) = [x for x in lines_of(r, "speed", "row 9") if "e2_s" in x.numbers]
        assert line.quoted == (level,) and {"e2_min_per_scene", "e2_max_per_scene"} <= set(line.numbers)
        assert "1.75" in line.text and "1.25" in line.text and "2.5" in line.text and "place 10" in line.text
        assert claims_in(section_text(r, "Speed")) == claim
        table_rows = [x for x in lines_of(r, "table") if any(n.startswith("s_row_") for n in x.numbers)]
        assert len(table_rows) >= 13 and all(x.quoted == (level,) for x in table_rows)
        (note,) = [x for x in lines_of(r, "table") if "s_row_label" in x.numbers]  # the level is that of row 9 alone
        assert note.text.endswith("; E2 level of S_9 (row 9 alone): {0}") and note.quoted == (level,)
        (head,) = [x for x in lines_of(r, "table") if x.text.startswith("row | S_row | ")]
        assert head.text.split(" | ")[-1] == "E2 level of S_9"
        assert r["numbers"]["s_row_label"]["value"] in section_text(r, "Speed")
    assert "S_row" in section_text(r, "Speed") and "K1" in section_text(r, "Speed")
    assert "called secondary" in section_text(build(files(level="secondary"))[0], "Speed")


def test_the_official_f1_section():
    r, _ = standard()
    text = section_text(r, "Official F1")
    assert rep.S8_12_NOTE in text and "14 T scenes" in text and "0.32" in text
    assert "F1_D 0.75 (table 2) \u00b1 0.01" in text and "entry 37" in text
    assert "2 without a submitted detection" in text and "1 without" in text and "11" in text  # 14 less the 3 unscored
    assert "17" in text
    read = files()  # the two scores rest on other numbers of scenes: each is said for each row (s13.7)
    read["official_f1.json"]["rows"][2]["f1_s"]["n_counted"] = 7
    got = section_text(build(read)[0], "Official F1")
    for row, scored, shore in (("2", 11, 2), ("3", 14, 2), ("9", 14, 7)):
        (line,) = [x for x in got.split("\n") if x.startswith(f"row {row}: ")]
        assert line.startswith(f"row {row}: F1_D counts {scored} of the 14 T scenes (") and line.endswith(
            f"; F1_S counts {shore} of the 14 T scenes (those with a near-shore HIGH or MEDIUM row and a near-shore "
            "detection)")
    none = build(text="**1. a**\n")[0]
    assert NOT.format(0, 0) in section_text(none, "Official F1") and none["qc12"]["entry"] is None


def test_the_stage_and_gflops_section():
    r, _ = standard()
    text = section_text(r, "Stage times")
    n = r["numbers"]
    assert "per-stage medians" in text and rep.S8_11_LINE in text
    assert f"9 | 4 | {n['stage_9_decode_4']['value']!r} | {n['stage_9_screen_4']['value']!r}" in text
    assert f"9 | 4 | {n['stage_iqr_9_decode_4']['value']!r} | {n['stage_iqr_9_screen_4']['value']!r}" in text
    assert "analytic, s8.11" in text and "beyond s8.11" in text and "61.5" in text and "101.0" in text
    assert "1300.0 (325.0 to 2925.0) GFLOPs" in text and "61.5 (50.5 to 70.25) GFLOPs, 101.0 (" in text
    assert "FLOPs per pixel of the raster" in text
    assert "32500000000" in text and "have a valid value above 60 dB" in text and "0 of 14 T scenes" in text
    assert "33.5 dB" in text and sha(convention()) in text and "wrapped, not changed" in text
    up = {**ITEM8, TIDS[3]: {"bands": {"vv": {"max_valid": 71.25}, "vh": {"max_valid": None}}}}
    assert "1 of 14 T scenes have a valid value above 60 dB; the largest valid value of T is 71.25 dB" in section_text(
        build(fact=facts(item8=up))[0], "Stage times")


def test_the_flag_of_w1_names_the_guaranteed_keys_of_each_form():
    assert standard()[0]["flags"]["w1"] == {"design_c": {
        "marginal": ["smr"], "groupwise": ["smr", "smr_open_sea", "smr_coastal"]}}


def test_the_supplement_list():
    r, _ = standard()
    text = section_text(r, "Files for the supplement")
    for kind, (_, label, _) in rep.SECONDARY_WORDING.items():
        for name in NAMES[kind]:
            assert name in text and sha(name) in text and label in text, name
    assert "folds_infeasible" in text and rep.NNPACK_NOTE in text and rep.FRONTIER_NAME in text
    (line,) = [x for x in lines_of(r, "secondary") if len(x.quoted) == 2]
    assert set(line.quoted) == set(METHODS)
    both = line.text.format(*line.quoted)
    assert re.search(re.escape(METHODS[1]) + r": row 8 at 0.05, row 9 at 0.05[;.]?", both)
    assert "row 9b at 0.05" in both and "E1" in both
    (design_c,) = lines_of(r, "design_c")
    assert claims_in(design_c.text) == ["design (c)", "not guaranteed"]
    read = files()
    del read["secondary_designs.json"]["entries"][3]["folds_infeasible"]
    with pytest.raises(ValueError):
        build(read)


@pytest.mark.parametrize("marginal, groupwise, covered, left", [
    (["smr"], ["smr", "smr_open_sea", "smr_coastal"], "marginal: smr; groupwise: smr, smr_open_sea, smr_coastal",
     ", under marginal CRC smr_open_sea and smr_coastal"),
    (["smr", "smr_coastal"], ["smr", "smr_open_sea", "smr_coastal"],
     "marginal: smr, smr_coastal; groupwise: smr, smr_open_sea, smr_coastal", ", under marginal CRC smr_open_sea"),
    (["smr"], ["smr", "smr_open_sea"], "marginal: smr; groupwise: smr, smr_open_sea",
     ", under marginal CRC smr_open_sea and smr_coastal, under groupwise CRC smr_coastal"),
    (["smr", "smr_open_sea", "smr_coastal"], ["smr", "smr_open_sea", "smr_coastal"],
     "marginal: smr, smr_open_sea, smr_coastal; groupwise: smr, smr_open_sea, smr_coastal", "")])
def test_the_design_c_line_names_what_the_theorem_covers(monkeypatch, marginal, groupwise, covered, left):
    """s13.6 and entry 1: "guaranteed" for the columns of w1 alone, per form; the ship-weighted rate, the kept fractions
    and what w1 leaves out of a form are "not guaranteed". A changed w1 changes the line, which passes the line check
    (``build`` runs it). Nothing is said on the smr_all columns."""
    real, w1 = rep.make_flags, {"design_c": {"marginal": marginal, "groupwise": groupwise}}
    assert real(files(), 14)["w1"] == {"design_c": {"marginal": ["smr"],
                                                    "groupwise": ["smr", "smr_open_sea", "smr_coastal"]}}
    monkeypatch.setattr(rep, "make_flags", lambda *a: {**real(*a), "w1": w1})
    (line,) = lines_of(build()[0], "design_c")
    assert line.text == (
        f"secondary_designs.json, design (c) with CRC, the columns that the theorem covers ({covered}): guaranteed in "
        f"expectation under design (c); not guaranteed: the ship-weighted miss rate, the kept fractions{left}; its "
        "numbers are the spread over the 200 splits")


def test_the_kills_and_the_go_ahead():
    sec = section()
    sec["decisions"][OLD] = {"kind": "decisions", "utc": "2027-01-02T00:00:00Z", "k2": True}
    sec["timing_decisions"][G]["k1_kill"] = True
    r, _ = build(fact=facts(sec), go_ahead="2027-01-12T00:00:00Z")
    text = section_text(r, "Scope")
    assert rep.K_CONSEQUENCE["k1"] in text and rep.K_CONSEQUENCE["k2"] in text and "2027-01-12T00:00:00Z" in text
    assert OLD[:12] in text and r["go_ahead_after_kill"] == "2027-01-12T00:00:00Z" and len(r["kills"]) == 2
    assert not any(v in section_text(standard()[0], "Scope") for v in rep.K_CONSEQUENCE.values())


def test_the_start_of_gate_v_and_an_accepted_gate_v():
    text = section_text(standard()[0], "Scope")
    assert "2027-01-09T07:00:00Z" in text and "unfinished run" in text and "leaves no record" in text
    assert "accepted" not in text
    got = build(files(gate_v="accepted"), facts(section(records(gate_v_accepted={"approved": "2027-01-09T12:00:00Z"}))))
    (line,) = [x for x in lines_of(got[0], "header") if x.text.startswith("Gate V: ")]
    assert line.text == ("Gate V: not passed; accepted as a deviation, approval of the author 2027-01-09T12:00:00Z; it "
                         "counts as passed for every later step") and line.numbers == ("gate_v",)
    assert got[0]["gate_v_accepted"] == "2027-01-09T12:00:00Z"
    (line,) = [x for x in lines_of(standard()[0], "header") if x.text.startswith("Gate V: ")]
    assert line.text == "Gate V: passed" and line.numbers == ("gate_v",)


def test_the_scope_of_the_numbers():
    """s13.7: detection on the T scenes, calibration on D and T, the E1 locations new; where the numbers come from."""
    heads = [x.text for x in lines_of(standard()[0], "header")]
    assert ("Detection and kept windows: on the 14 T scenes of the public split; calibration: on the D and T scenes of "
            "the xView3-SAR validation and public splits") in heads
    (line,) = [x for x in lines_of(standard()[0], "e1", "E1") if claims_in(x.text)]
    assert "design (b): new locations; realised on D and T)" in line.text
    assert heads[0].endswith("; every number is read from the files and records that phase2_results.json names, or "
                             "derived from them where it says so")


# ------------------------------------------------------------------ duties


def without(report, test):
    """``report`` without every line for which ``test`` is true."""
    out = copy.deepcopy(report)
    n = 0
    for s in out["sections"]:
        for b in s["blocks"]:
            n += len(b["lines"])
            b["lines"] = [x for x in b["lines"] if not test(x)]
            n -= len(b["lines"])
    assert n
    return out


def drop_ids(prefix):
    def change(report):
        out = copy.deepcopy(report)
        for s in out["sections"]:
            for b in s["blocks"]:
                for x in b["lines"]:
                    x["numbers"] = [i for i in x["numbers"] if not i.startswith(prefix)]
        return out
    return change


FAULTS = [
    ("local only (s16)", lambda r: without(r, lambda x: x["text"] == rep.LOCAL_LINE)),
    ("labelled set (s13.9)", lambda r: without(r, lambda x: x["text"] == rep.LABELLED_SET)),
    ("data paragraph (s13.10)", lambda r: without(r, lambda x: x["text"] == rep.DATA_PARAGRAPH)),
    ("deviations list (s0.2)", lambda r: without(r, lambda x: x["text"].startswith("number 2:"))),
    ("deviations list (s0.2)", lambda r: without(r, lambda x: x["text"].startswith("number 37:"))),
    ("public-split note (s8.12)", lambda r: without(r, lambda x: rep.S8_12_NOTE in x["text"])),
    ("published values (QC12)", lambda r: without(r, lambda x: "QC12" in x["text"])),
    ("C-X3 counts (s14)", lambda r: {**r, "cx3": {"D": 1, "T": None}}),
    ("C-X3 counts (s14)", lambda r: without(r, lambda x: "cx3_t" in x["numbers"])),
    ("architecture numbers (s8.11)", lambda r: without(r, lambda x: rep.S8_11_LINE in x["text"])),
    ("GFLOPs convention (DEC32 item 1)",
     lambda r: without(r, lambda x: x["quoted"] and "Otsu sees only" in x["quoted"][0])),
    ("60 dB check (DEC32 item 1)", lambda r: without(r, lambda x: "n_60db_above" in x["numbers"])),
    ("infeasible groups (C6)", lambda r: without(r, lambda x: "folds_infeasible" in x["text"])),
    ("NNPACK note (exploratory 3)", lambda r: without(r, lambda x: rep.NNPACK_NOTE in x["text"])),
    ("speedup with level and range (s13.5)", drop_ids("s_row_max_9")),
    ("speedup with level and range (s13.5)", drop_ids("e2_min_per_scene")),
    ("always-kept shares (s13.8)", drop_ids("ak_share_9_coastal")),
    ("always-kept shares (s13.8)", drop_ids("e1_ak_share_open_sea")),
    ("manual-only SMR (s9, s13.9)", drop_ids("manual_smr_9_open_sea")),
    ("manual-only SMR (s9, s13.9)", drop_ids("e1_manual_smr_coastal"))]


@pytest.mark.parametrize("name, change", FAULTS, ids=[f"{i} {n}" for i, (n, _) in enumerate(FAULTS)])
def test_a_missing_duty_is_an_error(name, change):
    r = standard()[0]
    assert rep.duties(r) == list(rep.DUTY_NAMES)
    with pytest.raises(ValueError) as e:
        rep.duties(change(r))
    assert name in str(e.value)


def test_the_duty_of_a_kill():
    sec = section()
    sec["timing_decisions"][G]["k1_kill"] = True
    r, _ = build(fact=facts(sec), go_ahead="2027-01-12T00:00:00Z")
    assert rep.duties(r) == list(rep.DUTY_NAMES)
    with pytest.raises(ValueError) as e:
        rep.duties(without(r, lambda x: rep.K_CONSEQUENCE["k1"] in x["text"]))
    assert "kill consequence" in str(e.value)


def test_the_level_word_belongs_to_every_speedup_line():
    r = copy.deepcopy(standard()[0])
    for s in r["sections"]:
        for b in s["blocks"]:
            for x in b["lines"]:
                if "s_row_9" in x["numbers"]:
                    x["quoted"] = []
    with pytest.raises(ValueError):
        rep.duties(r)


def test_the_largest_speedup_is_at_the_smallest_place_of_a_tie():
    assert rep._largest({"1": 1.5, "10": 3.25, "2": 3.25, "3": 2.0}) == {"value": 3.25, "place": 2}


def test_a_speedup_stands_on_a_speed_or_a_table_line_only():
    r = copy.deepcopy(standard()[0])
    (line,) = [x for s in r["sections"] for b in s["blocks"] for x in b["lines"] if "e2_s" in x["numbers"]]
    assert line["tag"] == "speed" and line["quoted"]
    line["tag"] = "e1"
    with pytest.raises(ValueError):
        rep.duties(r)


def test_the_duties_every_name_is_tested():
    assert {n for n, _ in FAULTS} | {"kill consequence (K1, K2)"} == set(rep.DUTY_NAMES)


def test_band_values_of_another_number_of_scenes_end_the_report():
    with pytest.raises(ValueError):
        build(fact=facts(item8={k: ITEM8[k] for k in TIDS[1:]}))


def test_a_missed_duty_ends_the_report(monkeypatch):
    monkeypatch.setattr(rep, "_supplement", lambda *a: [])
    with pytest.raises(ValueError) as e:
        build()
    assert "misses the duty" in str(e.value)


def test_a_line_that_the_check_refuses_ends_the_report(monkeypatch):
    monkeypatch.setattr(rep, "S8_11_LINE", "row 9 is faster")
    with pytest.raises(ValueError) as e:
        build()
    assert "faster" in str(e.value)


# ------------------------------------------------------------------ rendering

LONGEST = ("Amendment 3 (rule change, decisions by the author on 7 and 8 Dec 2026). Full text, reasons, the author's "
           "decision")  # entry 13
QC12_300 = ("F1_D 0.75 \u00b1 0.01 and \U0001d465 = 0.5; " * 12)[:300]


def joined_pieces(lines):
    """A plain rejoin in the test: marks dropped, escapes undone by the codec."""
    text = "".join(x[:-2] if x.endswith(" \\") else x + "\n" for x in lines)[:-1]
    return text.encode("ascii").decode("unicode_escape")


@pytest.mark.parametrize("line", [QC12_300, "- number 100: " + LONGEST, "y" * 488, "z" * 118, "z" * 119, "", "a b",
                                  "q" * 115 + "\u00b1" + "r", "q" * 108 + "\U0001d465" + "r" * 3])
def test_a_quoted_line_is_cut_and_joined_again(line):
    assert len(LONGEST) == 113 and len(QC12_300) == 300
    got = rep.wrap_quoted(line)
    assert all(x.isascii() and len(x) <= 120 for x in got)
    assert [x.endswith(" \\") for x in got] == [True] * (len(got) - 1) + [False]
    assert all(re.fullmatch(r"(?:[^\\]|\\u[0-9a-f]{4}|\\U[0-9a-f]{8})*", x[:-2] if x.endswith(" \\") else x)
               for x in got)  # no escape is cut
    assert rep.unwrap_quoted(got) == line == joined_pieces(got)
    if line.isascii():
        assert len(got) == max(1, -(-len(line) // 118))
    two = rep.wrap_quoted(line) + rep.wrap_quoted("tail")
    assert rep.unwrap_quoted(two) == line + "\ntail"


def test_the_convention_is_printed_whole():
    text = convention()
    stored = text.split("\n")
    assert len(stored) == 20 and len(text) == 4394 and max(map(len, stored)) == 488 and text.isascii()
    assert not any(x.endswith(" \\") for x in stored) and "\\" not in text
    md = rep.render(standard()[0]).split("\n")
    first = md.index(rep.wrap_quoted(stored[0])[0])
    assert md[first - 1].startswith("```")
    last = md.index("```", first)
    assert joined_pieces(md[first:last]) == text == rep.unwrap_quoted(md[first:last])
    assert hashlib.sha256(text.encode()).hexdigest() in "\n".join(md)


def long_world():
    text = DEV + f"**100. {LONGEST}**\n**99. \u00b1 title**\n**99. again**\n"
    return text.replace("F1_S 0.5\n", QC12_300 + "\n")


def test_titles_and_qc12_lines_in_the_md():
    text = long_world()
    r, _ = build(text=text)
    md = rep.render(r)
    lines = md.split("\n")
    assert md.isascii() and max(map(len, lines)) <= 120
    k = lines.index(rep.wrap_quoted("- number 100: " + LONGEST)[0])
    assert lines[k].endswith(" \\") and joined_pieces(lines[k:k + 2]) == "- number 100: " + LONGEST
    assert "- number 99: \\u00b1 title" in lines and "- number 99: 2 entries; the first is listed" in lines
    assert "- number 2: A title with T place 7 in it. text" in lines
    start = lines.index(rep.wrap_quoted(QC12_300)[0])
    assert joined_pieces(lines[start:start + len(rep.wrap_quoted(QC12_300))]) == QC12_300
    assert "\\uXXXX" in md
    dev, state = deviation_inputs(text)
    assert rep.check_rendering(md, dev, state, convention()) is None


@pytest.mark.parametrize("change", [
    lambda md: md.replace("- number 1: The first", "- number 1: A first"),
    lambda md: md.replace("F1_D 0.75", "F1_D 0.76"),
    lambda md: md.replace("strip_rows, halo, workers", "strip_rows, halo, worker"),
    lambda md: md.replace(hashlib.sha256(convention().encode()).hexdigest(), "0" * 64),
    lambda md: "\n".join(x for x in md.split("\n") if not x.startswith("- number 37"))])
def test_a_rendering_that_differs_from_the_bytes_is_an_error(change):
    text = long_world()
    md = rep.render(build(text=text)[0])
    dev, state = deviation_inputs(text)
    assert change(md) != md
    with pytest.raises(ValueError):
        rep.check_rendering(change(md), dev, state, convention())


def test_pieces_of_the_convention_that_do_not_join_are_an_error(monkeypatch):
    real = rep.wrap_quoted
    monkeypatch.setattr(rep, "wrap_quoted", lambda x: [y.replace("strip_rows", "strip_row") for y in real(x)])
    md = rep.render(build()[0])
    dev, state = deviation_inputs(DEV)
    with pytest.raises(ValueError) as e:
        rep.check_rendering(md, dev, state, convention())
    assert "join" in str(e.value)


def test_the_md_comes_from_the_json_alone():
    r, _ = standard()
    again = json.loads(json.dumps(r, sort_keys=True))
    assert rep.render(again) == rep.render(r)
    md = rep.render(r)
    for title in (s["title"] for s in r["sections"]):
        assert f"## {title}" in md.split("\n")
    assert list(inspect.signature(rep.render).parameters) == ["report"]


def test_a_table_row_that_is_too_long_is_an_error():
    r = copy.deepcopy(standard()[0])
    (b, *_) = [b for s in r["sections"] for b in s["blocks"] if b["kind"] == "table"]
    b["lines"][1]["text"] += " | " + "9" * 100
    with pytest.raises(ValueError):
        rep.render(r)


# ------------------------------------------------------------------ figures


def locations(L=4):
    """secondary_locations.json by hand: L locations with IDs 70, 60, ... (stored in falling order); the SMR of a run is
    run index / 100 + location rank / 10, coastal None at the first location in ascending order."""
    def per(i):
        return [{"location": 10 * (L - k), "n_scenes": 2, "n_units": 20, "kept": 5, "n_ship_bearing": 6, "n_ships": 9,
                 "smr": .5, "smr_open_sea": i / 100 + (L - k) / 10, "smr_coastal": None if L - k == 1 else i / 100,
                 "ci": {}} for k in range(L)]
    runs = [{"design": d, "screen": s, "form": f, "alpha": a, "method": m, "cal_pool": "D_T",
             "per_location": per(i) if (d, s, m) == ("b", "CFAR", "crc") else [], "per_t_scene": {TIDS[0]: {}}}
            for d in ("b_prime", "b") for s in ("SEA", "CFAR") for m in ("ltt", "crc")
            for i, (f, a) in enumerate(itertools.product(("groupwise", "marginal"), (.1, .05, .02)))]
    nominal = [{"design": d, "pfa": p, "per_location": per(7 + i) if d == "b" else [], "per_t_scene": {}}
               for d in ("b", "b_prime") for i, p in enumerate((1e-4, 1e-6, 1e-8))]
    return plain({"B": 10000, "seed": 1, "runs": runs, "nominal": nominal})


def fig_designs():
    """designs.json entries of (b), S-CFAR: n_ak = 3 of 30 coastal units, 1 of 11 ship-bearing ones left out."""
    pooled = {"n_ak_open_sea": 0, "n_units_open_sea": 50, "n_ship_bearing_open_sea": 20,
              "n_ship_bearing_all_open_sea": 20, "n_ak_coastal": 3, "n_units_coastal": 30, "n_ship_bearing_coastal": 10,
              "n_ship_bearing_all_coastal": 11}
    return {"entries": [{"design": d, "screen": "CFAR", "form": f, "alpha": a, "method": m, "cal_pool": "D_T",
                         "pooled": pooled} for d in ("b", "b_prime") for f in ("marginal", "groupwise")
                        for a in (.02, .05, .1) for m in ("crc", "ltt")]}


def fig_rows():
    pooled = {**fig_designs()["entries"][0]["pooled"], "n_ak_coastal": 4}
    return {"nominal": [{"design": d, "pfa": p, "pooled": pooled} for d in ("b", "b_prime")
                        for p in (1e-4, 1e-6, 1e-8)]}


FIG_SOURCES = {n: Source(k, n, sha(n), "r" * 64) for n, k in (
    ("secondary_locations.json", "secondary_locations"), ("designs.json", "designs"),
    ("table1_rows.json", "table1_rows"), ("secondary_frontier.json", "secondary_frontier"))}


def make_fig1(loc=None, designs=None, rows=None):
    return rep.fig1(locations() if loc is None else loc, fig_designs() if designs is None else designs,
                    fig_rows() if rows is None else rows, FIG_SOURCES)


def test_fig1_of_the_hand_case():
    doc = make_fig1()
    assert len(doc["series"]) == 18 and doc["figure"] == "fig1"
    names = ["row 7, Pfa 0.0001", "row 7, Pfa 1e-06", "row 7, Pfa 1e-08", "row 8, alpha 0.02", "row 8, alpha 0.05",
             "row 8, alpha 0.1", "row 9, alpha 0.02", "row 9, alpha 0.05", "row 9, alpha 0.1"]
    assert [(s["panel"], s["series"]) for s in doc["series"]] == [(p, n) for p in rep.PANELS for n in names]
    by = {(s["panel"], s["series"]): s for s in doc["series"]}
    assert all(s["x"] == [1, 2, 3, 4] for s in doc["series"])
    # groupwise, alpha .05 is run index 1: .01 + rank / 10 in the order of the location IDs 10, 20, 30, 40
    assert by["open_sea", "row 9, alpha 0.05"]["y"] == [1 / 100 + k / 10 for k in (1, 2, 3, 4)]
    assert by["coastal", "row 8, alpha 0.02"]["y"] == [None, .05, .05, .05]
    assert by["open_sea", "row 7, Pfa 1e-08"]["y"][0] == 9 / 100 + 1 / 10
    m = doc["meta"]
    assert (m["design"], m["units"], m["n_locations"]) == ("b", rep.UNITS_TEXT, 4)
    assert m["n_locations_without"] == {"open_sea": 0, "coastal": 1}
    assert m["ak"]["coastal"]["row 9, alpha 0.05"] == {"n_ak": 3, "n_units": 30, "share_all": .1, "n_left_out": 1,
                                                       "n_ship_bearing_all": 11, "share_left_out": 1 / 11}
    assert m["ak"]["coastal"]["row 7, Pfa 1e-06"]["n_ak"] == 4 and m["ak"]["open_sea"]["row 8, alpha 0.1"]["n_ak"] == 0
    assert m["source_sha256"] == {n: sha(n) for n in ("secondary_locations.json", "designs.json", "table1_rows.json")}
    assert doc == json.loads(json.dumps(doc)) and rep.c8_check(doc, "fig1") is None
    assert not any(t in json.dumps(doc) for t in TIDS) and "location" not in doc["series"][0]


def test_fig1_refuses_runs_that_are_missing_double_or_of_other_locations():
    loc = locations()
    b = [r for r in loc["runs"] if (r["design"], r["screen"], r["method"]) == ("b", "CFAR", "crc")]
    for bad in ({**loc, "runs": [r for r in loc["runs"] if r is not b[1]]}, {**loc, "runs": [*loc["runs"], b[1]]},
                {**loc, "nominal": loc["nominal"][1:]}):
        with pytest.raises(ValueError):
            make_fig1(bad)
    for change in (lambda p: p.pop(), lambda p: p[0].update(location=99), lambda p: p.append(dict(p[0]))):
        bad = copy.deepcopy(loc)
        (r,) = [r for r in bad["runs"] if (r["design"], r["screen"], r["method"], r["form"], r["alpha"]) == (
            "b", "CFAR", "crc", "marginal", .1)]
        change(r["per_location"])
        with pytest.raises(ValueError) as e:
            make_fig1(bad)
        assert "99" not in str(e.value)
    bad = copy.deepcopy(loc)
    bad["nominal"][0]["per_location"][3]["smr_coastal"] = .5  # a location with a unit in one run and none in another
    with pytest.raises(ValueError):
        make_fig1(bad)


def doc1():
    return make_fig1()


def change_series(i, key, value):
    def f(d):
        d["series"][i][key] = value
    return f


def put(d, *path, value):
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value


FIG1_BAD = [
    ("a 2-D y", change_series(0, "y", [[.1, .2], [.3, .4]])),
    ("a pixel column", change_series(0, "x", [1, 2, 3, 4000])),
    ("a NaN", change_series(0, "y", [.1, .2, .3, float("nan")])),
    ("above 1", change_series(0, "y", [.1, .2, .3, 1.0000001])),
    ("below 0", change_series(0, "y", [.1, .2, .3, -1e-9])), ("a bool y", change_series(0, "y", [.1, .2, .3, True])),
    ("an extra key", change_series(0, "x_px", [1, 2, 3, 4])),
    ("a scene ID as series", change_series(0, "series", TIDS[0])),
    ("a missing series", lambda d: d["series"].pop()), ("a list as n_locations", lambda d: put(
        d, "meta", "n_locations", value=[4])), ("float x", change_series(0, "x", [1.0, 2.0, 3.0, 4.0])),
    ("a short y", change_series(0, "y", [.1, .2, .3])), ("a tuple y", change_series(0, "y", (.1, .2, .3, .4))),
    ("bytes", change_series(0, "y", b"1234")), ("a string y", change_series(0, "y", [.1, .2, .3, "0.4"])),
    ("inf", change_series(0, "y", [.1, .2, .3, INF])), ("another panel", change_series(0, "panel", "lat")),
    ("two equal series", change_series(1, "series", "row 7, Pfa 0.0001")), ("another units text", lambda d: put(
        d, "meta", "units", value="x")), ("a design", lambda d: put(d, "meta", "design", value="a")),
    ("a meta key", lambda d: put(d, "meta", "lat", value=1)), ("a top key", lambda d: put(d, "lat", value=1)),
    ("a short sha", lambda d: put(d, "meta", "source_sha256", "designs.json", value="ab")),
    ("a source", lambda d: put(d, "meta", "source_sha256", "x.json", value="ab" * 32)),
    ("no locations", lambda d: put(d, "meta", "n_locations", value=0)),
    ("too many locations", lambda d: put(d, "meta", "n_locations", value=51)),
    ("a bool count", lambda d: put(d, "meta", "n_locations_without", "coastal", value=True)),
    ("a wrong count", lambda d: put(d, "meta", "n_locations_without", "coastal", value=2)),
    ("a share", lambda d: put(d, "meta", "ak", "coastal", "row 9, alpha 0.05", "share_all", value=.2)),
    ("an AK count", lambda d: put(d, "meta", "ak", "coastal", "row 9, alpha 0.05", "n_ak", value=3.0)),
    ("an AK key", lambda d: put(d, "meta", "ak", "coastal", "row 9, alpha 0.05", "row_px", value=3)),
    ("an AK series", lambda d: put(d, "meta", "ak", "coastal", "row 1", value={})),
    ("a full AK series", lambda d: put(d, "meta", "ak", "coastal", "row 1", value=rep._share(1, 2, 3, 4))),
    ("no AK count", lambda d: d["meta"]["ak"]["coastal"]["row 9, alpha 0.05"].pop("n_ak")),
    ("a panel of the AK counts", lambda d: put(d, "meta", "ak", "lat", value={})),
    ("a panel of the counts without", lambda d: put(d, "meta", "n_locations_without", "lat", value=0)),
    ("no panel", lambda d: d["meta"]["ak"].pop("coastal")),
    ("the figure", lambda d: put(d, "figure", value="fig2_left")), ("a None x", change_series(3, "x", None))]


@pytest.mark.parametrize("name, change", FIG1_BAD, ids=[n for n, _ in FIG1_BAD])
def test_c8_refuses_what_fig1_does_not_declare(name, change):
    doc = doc1()
    change(doc)
    with pytest.raises(ValueError) as e:
        rep.c8_check(doc, "fig1")
    for secret in ("4000", TIDS[0], "1.0000001", "0.4", "1234"):
        assert secret not in str(e.value)


def test_c8_takes_50_locations_and_refuses_51():
    def grown(n):
        doc = doc1()
        doc["meta"].update(n_locations=n, n_locations_without={g: 0 for g in rep.PANELS})
        for s in doc["series"]:
            s.update(x=list(range(1, n + 1)), y=[.5] * n)
        return doc
    assert rep.c8_check(grown(50), "fig1") is None
    with pytest.raises(ValueError) as e:
        rep.c8_check(grown(51), "fig1")
    assert "meta.n_locations" in str(e.value)


def frontier():
    """secondary_frontier.json by hand: every curve of 3 points, S-CFAR with its three nominal points (extra)."""
    nominal = {"0.0001": 6.5, "1e-06": 8.25, "1e-08": 9.75}

    def curve(g, cfar):
        extra = [6.5, 8.25, 9.75] if cfar else []
        n = 3 + len(extra)
        return {"threshold": [1.0, *extra, 12.0, 14.0], "kept_fraction": [1 - k / (2 * n) - g / 100 for k in range(n)],
                "smr": [None if g and k == 0 else k / 10 for k in range(n)],
                "extra": [False, *[True] * len(extra), False, False], "n_units": 100, "n_scorable_ship_bearing": 40}
    screens = {s: {"n_eval_scenes": 13 if s == "SEA_O" else 14, "groups": {
        n: curve(g, s == "CFAR") for g, n in enumerate(("open_sea", "coastal"))}} for s in rep.FRONTIER_SCREENS}
    points = [{"row": r, "alpha": a, "design": d, "screen": s, "form": f, "kept_fraction_open_sea": .5 + a,
               "kept_fraction_coastal": .6 + a, "smr_open_sea": a / 2, "smr_coastal": a / 4}
              for r, (d, s, f) in xp2table.ROW_ENTRY.items() for a in (.02, .05, .1)]
    return plain({"name": rep.FRONTIER_NAME, "nominal_thresholds": nominal, "screens": screens,
                  "operating_points": points[::-1]})


def test_fig2_of_the_hand_case():
    doc = rep.fig2(frontier(), FIG_SOURCES)
    kinds = [s["kind"] for s in doc["series"]]
    assert (kinds.count("curve"), kinds.count("points"), kinds.count("nominal")) == (16, 20, 2)
    by = {(s["panel"], s["series"]): s for s in doc["series"]}
    assert len(by) == 38
    c = by["coastal", "CFAR"]
    assert c["x"] == [None, .1, .2, .3, .4, .5] and c["y"][0] == 1 - .01 and c["n_eval_scenes"] == 14
    assert by["open_sea", "SEA_O"]["n_eval_scenes"] == 13 and c["design"] is None and c["at"] is None
    p = by["open_sea", "row 9b (CFAR, design a)"]
    assert (p["design"], p["at"], p["x"], p["y"]) == ("a", [.02, .05, .1], [.01, .025, .05], [.52, .55, .6])
    assert by["coastal", "row 4o (SEA_O, design b_prime)"]["n_eval_scenes"] == 13
    n = by["open_sea", "row 7 (CFAR, nominal)"]
    assert (n["at"], n["x"], n["design"], n["row"]) == ([1e-4, 1e-6, 1e-8], [.1, .2, .3], None, "7")
    p, n = by["coastal", "row 9b (CFAR, design a)"], by["coastal", "row 7 (CFAR, nominal)"]  # the numbers of its group
    assert (p["x"], p["y"]) == ([.005, .0125, .025], [.62, .65, .7])
    assert (n["x"], n["y"]) == ([.1, .2, .3], c["y"][1:4]) and c["y"] != by["open_sea", "CFAR"]["y"]
    assert doc["meta"] == {"name": rep.FRONTIER_NAME,
                           "source_sha256": {"secondary_frontier.json": sha("secondary_frontier.json")}}
    assert not any("threshold" in s or "extra" in s for s in doc["series"]) and rep.c8_check(doc, "fig2_left") is None
    assert doc == json.loads(json.dumps(doc))


def test_fig2_refuses_another_name_and_a_nominal_point_that_is_not_there():
    def bad(f):
        d = frontier()
        f(d)
        with pytest.raises(ValueError) as e:
            rep.fig2(d, FIG_SOURCES)
        return str(e.value)
    assert "another curve" not in bad(lambda d: d.update(name="another curve"))
    assert "nominal threshold" in bad(lambda d: d["nominal_thresholds"].update({"1e-06": math.nextafter(8.25, 9)}))
    bad(lambda d: d["screens"]["CFAR"]["groups"]["coastal"]["extra"].__setitem__(2, False))
    bad(lambda d: d["screens"]["CFAR"]["groups"]["open_sea"]["threshold"].__setitem__(1, 8.25))
    bad(lambda d: d["operating_points"].pop())
    bad(lambda d: d["operating_points"].append(d["operating_points"][0]))
    bad(lambda d: d["screens"].pop("ORACLE"))
    bad(lambda d: d["operating_points"][0].update(design="b"))


FIG2_BAD = [
    ("a threshold key", change_series(0, "threshold", [1.0])), ("a 2-D x", change_series(0, "x", [[.1]] * 3)),
    ("x above 1", change_series(0, "x", [.1, .2, 400.0])), ("a bool y", change_series(0, "y", [.1, True, .3])),
    ("a missing series", lambda d: d["series"].pop()), ("another kind", change_series(0, "kind", "labels")),
    ("another screen", change_series(0, "screen", TIDS[0])), ("another name", change_series(0, "series", "x")),
    ("another curve name", lambda d: put(d, "meta", "name", value="a curve")),
    ("a meta key", lambda d: put(d, "meta", "lat", value=1)), ("a source", lambda d: put(
        d, "meta", "source_sha256", "x.json", value="ab" * 32)),
    ("a short sha", lambda d: put(d, "meta", "source_sha256", "secondary_frontier.json", value="ab")),
    ("lengths", change_series(0, "y", [.1, .2])), ("no scenes", change_series(0, "n_eval_scenes", 0)),
    ("too many scenes", change_series(0, "n_eval_scenes", 31)),
    ("a bool count", change_series(0, "n_eval_scenes", True)),
    ("a float count", change_series(0, "n_eval_scenes", 14.0)), ("an alpha", change_series(8, "at", [.02, .05, .2])),
    ("the order of the alphas", change_series(8, "at", [.05, .02, .1])),
    ("a design", change_series(8, "design", "c")), ("a nominal design", change_series(18, "design", "b")),
    ("a NaN", change_series(18, "x", [.1, float("nan"), .2])), ("two points", change_series(18, "x", [.1, .2])),
    ("a curve longer than its grid", lambda d: d["series"][0].update(x=[.1] * 100000, y=[.1] * 100000))]


@pytest.mark.parametrize("name, change", FIG2_BAD, ids=[n for n, _ in FIG2_BAD])
def test_c8_refuses_what_fig2_does_not_declare(name, change):
    doc = rep.fig2(frontier(), FIG_SOURCES)
    assert [s["kind"] for s in doc["series"][:19]] == ["curve"] * 8 + ["points"] * 10 + ["nominal"]
    change(doc)
    with pytest.raises(ValueError) as e:
        rep.c8_check(doc, "fig2_left")
    assert TIDS[0] not in str(e.value) and "400.0" not in str(e.value)


def test_c8_refuses_another_figure_and_the_length_bound_is_the_grid():
    with pytest.raises(ValueError):
        rep.c8_check(doc1(), "fig3")
    with pytest.raises(ValueError) as e:
        rep.c8_check({**doc1(), "figure": "fig3"}, "fig3")
    assert "no declared figure" in str(e.value)
    doc = rep.fig2(frontier(), FIG_SOURCES)
    (i,) = [i for i, s in enumerate(doc["series"]) if (s["panel"], s["series"]) == ("open_sea", "CFAR")]
    from sarscreen import xp2calib
    n = xp2calib._grid("CFAR").size + 3
    doc["series"][i].update(x=[.5] * n, y=[.5] * n)
    assert rep.c8_check(doc, "fig2_left") is None
    doc["series"][i].update(x=[.5] * (n + 1), y=[.5] * (n + 1))
    with pytest.raises(ValueError):
        rep.c8_check(doc, "fig2_left")


def test_the_figures_on_the_files_of_their_writers(s1_fast):  # noqa: F811
    """secondary_locations.json and secondary_frontier.json as sarscreen.xp2secondary makes them (world W20)."""
    j, thresholds, designs, rows = secondary.s1_files()
    token = base.token()
    loc = plain(xp2secondary.run_locations(token, j, thresholds, designs, rows))
    doc = rep.fig1(loc, designs, rows, FIG_SOURCES)
    assert rep.c8_check(doc, "fig1") is None and doc["meta"]["n_locations"] == 20
    (nine,) = [r for r in loc["runs"] if (r["design"], r["screen"], r["form"], r["alpha"], r["method"]) == (
        "b", "CFAR", "groupwise", .05, "crc")]
    want = [x["smr_coastal"] for x in sorted(nine["per_location"], key=lambda x: x["location"])]
    (got,) = [s for s in doc["series"] if (s["panel"], s["series"]) == ("coastal", "row 9, alpha 0.05")]
    assert got["y"] == want
    front = plain(xp2secondary.run_frontier(token, j, rows))
    doc = rep.fig2(front, FIG_SOURCES)
    assert rep.c8_check(doc, "fig2_left") is None
    (got,) = [s for s in doc["series"] if (s["panel"], s["series"]) == ("open_sea", "CFAR")]
    assert got["x"] == front["screens"]["CFAR"]["groups"]["open_sea"]["smr"]


# ------------------------------------------------------------------ the helpers of sheet 3.11


def test_the_listed_result_files():
    recs = records(results_report={"files": {f"{FOLDER}/phase2_results.json": {"sha256": "1" * 64, "bytes": 1}}},
                   results_figures={"files": {f"{FOLDER}/fig1.json": {"sha256": "2" * 64, "bytes": 1}}})
    sec = section(recs, t_labels_read_only={G: {"files": {"store/x.npz": {"sha256": "3" * 64}}}})
    sec["family"][OLD] = {"files": {f"results/xview3/open_{OLD[:12]}/family.json": {"sha256": "4" * 64}}}
    got = rep.listed_result_files(sec, G)
    want = {f"{FOLDER}/{n}": sha(n) for names in NAMES.values() for n in names}
    want.update({f"{FOLDER}/phase2_results.json": "1" * 64, f"{FOLDER}/fig1.json": "2" * 64,
                 f"{FOLDER}/session_0.jsonl": sha("void 0")})
    assert got == want
    sealed = {k: {"sha256": v, "mode_before": "0o644", "mode_after": "0o444"} for k, v in want.items()}
    assert rep.listed_result_files({**sec, "results_read_only": {G: {"files": sealed}}}, G) == want
    first = next(iter(sealed))
    for files_ in ({**sealed, first: {"sha256": "9" * 64}}, {k: v for k, v in sealed.items() if k != first},
                   {**sealed, f"{FOLDER}/other": {"sha256": "9" * 64}}):
        with pytest.raises(ValueError):
            rep.listed_result_files({**sec, "results_read_only": {G: {"files": files_}}}, G)
    assert rep.listed_result_files({"events": []}, G) == {}


@pytest.mark.parametrize("kind, fields", [
    ("family", {"files": {"results/xview3/other/family.json": {"sha256": "1" * 64}}}),
    ("family", {"files": {f"{FOLDER}/../family.json": {"sha256": "1" * 64}}}),
    ("family", {"files": {f"{FOLDER}/sub/family.json": {"sha256": "1" * 64}}}),
    ("family", {"files": {f"results/xview3/open_{OLD[:12]}/family.json": {"sha256": "1" * 64}}}),
    ("family", {"files": {f"{FOLDER}/e1.json": {"sha256": "1" * 64}}}),
    ("timing_verify", {"files": {f"{FOLDER}/e2.json": "1" * 64}}),
    ("timing_cpu", {"void_sessions": {"session_1.jsonl": {"sha256": "1" * 64}}})])
def test_a_listed_file_outside_the_folder_or_with_two_hashes_is_an_error(kind, fields):
    with pytest.raises(ValueError):
        rep.listed_result_files(section(records(**{kind: fields})), G)


def test_the_first_start_of_gate_v():
    f = rep.gate_v_first_start
    assert f({"events": []}) is None and f({}) is None
    v = {G: {"started_utc": "2027-01-09T08:00:00Z"}, OLD: {"started_utc": "2027-01-05T08:00:00Z"}}
    assert f({"gate_v": v}) == {"utc": "2027-01-05T08:00:00Z", "opening": OLD[:12], "source": "gate_v record"}
    for kind in ("stop", "disk_pause", "interrupted", "internal_error"):
        got = f({"gate_v": v, "events": [{"kind": kind, "step": "result files", "started_utc": "2027-01-04T00:00:00Z"},
                                         {"kind": kind, "started_utc": "2027-01-04T00:00:01Z"}]})
        assert got == {"utc": "2027-01-04T00:00:00Z", "opening": None, "source": "unfinished run"}
    # a failed gate V writes its record, then a stop with the same time: the record wins
    got = f({"events": [{"kind": "stop", "started_utc": "2027-01-05T08:00:00Z"}], "gate_v": v})
    assert got["source"] == "gate_v record" and got["opening"] == OLD[:12]
    other = [{"kind": "p2_env", "started_utc": "2027-01-01T00:00:00Z"}, {"kind": "stop", "utc": "2027-01-01T00:00:00Z"}]
    assert f({"gate_v": v, "events": other})["utc"] == "2027-01-05T08:00:00Z"
    assert f({"gate_v": {G: {"utc": "x"}}, "events": other}) is None


def test_no_t_id_names_the_count_only():
    assert rep.no_t_id("T place 3", TIDS) is None and rep.no_t_id("", []) is None
    with pytest.raises(ValueError) as e:
        rep.no_t_id(f"x{TIDS[0]}y {TIDS[0]} {TIDS[5]}", TIDS)
    assert "3" in str(e.value) and not any(t in str(e.value) for t in TIDS)


def test_the_places_of_the_four_orders():
    text = f"{TIDS[0]}, {TIDS[12]}; {PIDS[0]} {PIDS[-1]} {DIDS[2]} ({VIDS[1]})x{TIDS[1]}x"
    assert rep.t_places(text, *ORDERS) == ("T place 1, T place 13; public place 1 public place 20 D place 3 "
                                           "(validation place 2)xT place 2x")
    assert rep.t_places(text, TIDS, PIDS) == text.replace(TIDS[0], "T place 1").replace(
        TIDS[12], "T place 13").replace(PIDS[0], "public place 1").replace(PIDS[-1], "public place 20").replace(
        TIDS[1], "T place 2")
    assert rep.t_places("aab aa", ["aa"], ["aa", "aab"]) == "public place 2 T place 1"  # the longest ID first
    assert rep.t_places("", [], []) == "" and rep.t_places("T place 1", [], []) == "T place 1"


def test_the_kill_records():
    sec = {"decisions": {G: {"utc": "2027-01-03T00:00:00Z", "k2": True}, OLD: {"utc": "2027-01-01T00:00:00Z", "k2": 1},
                         OLDER: {"utc": "2027-01-01T00:00:00Z", "k2": False}},
           "timing_decisions": {OLD: {"utc": "2027-01-02T00:00:00Z", "k1_kill": True, "k2": True},
                                G: {"utc": "2027-01-04T00:00:00Z"}}, "events": []}
    assert rep.kills(sec) == [
        {"kind": "timing_decisions", "opening": OLD[:12], "field": "k1_kill", "utc": "2027-01-02T00:00:00Z"},
        {"kind": "decisions", "opening": G[:12], "field": "k2", "utc": "2027-01-03T00:00:00Z"}]
    assert rep.kills({}) == []


# ------------------------------------------------------------------ the exit part

# ------------------------------------------------------------------ the exit report (part V; R8B_SHEET.md section 4)

EXIT_G, EXIT_E = "a1" * 32, "b2" * 32  # the gate report of this opening and of an earlier one
EXIT_G12, EXIT_E12 = "a1a1a1a1a1a1", "b2b2b2b2b2b2"
EXIT_P = [f"ex{i:02d}{'0' * 11}p" for i in range(1, 15)]  # the public order: 14 scenes
EXIT_T = EXIT_P[:2] + EXIT_P[3:13]  # 12 scenes of T: public place 3 failed, place 14 never reached
EXIT_V = [f"ex{i:02d}{'0' * 11}v" for i in range(1, 6)]
EXIT_D = [EXIT_V[0], EXIT_V[2]]
EXIT_ORDERS = (EXIT_T, EXIT_P, EXIT_D, EXIT_V)
EXIT_FOLDER = f"results/xview3/open_{EXIT_G12}"
EXIT_SECONDARY = ("secondary_designs", "secondary_locations", "secondary_detection", "secondary_rule_a", "secondary_ak",
                  "secondary_losses", "secondary_g1", "secondary_f1", "secondary_regions", "secondary_far",
                  "exploratory_cells", "secondary_frontier")


def exit_utc(day: int, hour: int = 0) -> str:
    return f"2027-03-{day:02d}T{hour:02d}:00:00Z"


def exit_env(**machine) -> dict:
    return {"pins": {"ok": True}, "macos": {"build": "26B131", "matches_s8_9": True},
            "machine": {"chip": "Apple M4 Pro", "matches_s8_9": True, **machine}}


def exit_facts() -> dict:
    """The arguments of one xp2report.ExitFacts with 17 items met and the five confirmable ones waiting, as plain
    nested data that a test changes in place."""
    def rec(day, **fields):
        return {EXIT_G: {"utc": exit_utc(day), "gate_report_sha256": EXIT_G, **fields}}

    section = {
        "events": [
            {"kind": "p2_env", "utc": exit_utc(1), "before": "stream"},
            {"kind": "p2_preconditions", "utc": exit_utc(3), "t_order": list(EXIT_T), "t_end": "complete",
             "t_size": 12, "cx3_scenes": [EXIT_T[1], EXIT_T[4]], "lists": {"passed": True}},
            {"kind": "t_verification", "utc": exit_utc(4), "stage": "t-scores", "ok": True, "n_problems": 0},
            {"kind": "t_read_only", "utc": exit_utc(5), "generation": 0, "verification": {"index": 2}},
            {"kind": "t_raster_check", "utc": exit_utc(7), "all_ok": True, "scenes": []},
            {"kind": "t_final_verification", "utc": exit_utc(25), "gate_report_sha256": EXIT_G, "held": []}],
        "t_sets": {"T_order": list(EXIT_T), "T_size": 12, "T_end": "complete", "timing": EXIT_T[:10], "D": EXIT_D},
        "locations": {"n_locations": 3},
        "t_item8_completion": {s: {"passed": True} for s in EXIT_T},
        "guard_open": rec(8, approved=exit_utc(8), table1_code_complete=True, labels_record_sha256="c" * 64,
                          outcome_scripts={"scripts/x_report.py": "d" * 64}, code_digest="e" * 64,
                          t_read_only_index=3, t_raster_check_index=4, entry37=37),
        "t_labels": rec(9), "t_labels_read_only": rec(9, files={}),
        "t_item15": rec(9, secondary13={}),
        "gate_v": rec(10, passed=True, started_utc=exit_utc(10), inputs={"t_label_opening": EXIT_G}),
        "e1": rec(11, category="met", g3={"proceed": True}, h1={"p": 0.2}),
        "designs": rec(12, n_entries=246, files={f"{EXIT_FOLDER}/thresholds.json": {"sha256": "f" * 64, "bytes": 9}}),
        "table1_rows": rec(13, n_runs=34), "table1_match": rec(13, r_star=0.65, r_star_set_by=["10"]),
        "table1_f1": rec(13, c_f1=0.3),
        "family": rec(14, hypotheses={h: {"p": 0.5, "p_holm": 1.0} for h in ("H1", "H2", "H3", "H4", "H5")}),
        "decisions": rec(14, k2=False, k3=False, headline={"miss_control": False, "coastal": False}),
        "timing_session": rec(15, runs=650, timed_code_unchanged=True, thresholds_sha256="f" * 64,
                              environment=exit_env()),
        "timing_decisions": rec(15, level="met", k1_kill=False, g5={"title": True}),
        "timing_cpu": rec(16), "timing_gflops": rec(16), "timing_verify": rec(17),
        **{k: rec(18) for k in EXIT_SECONDARY},
        "results_report": rec(19, duties=list(xp2report.DUTY_NAMES),
                              flags={k: True for k in ("w1", "w2", "w3", "w4", "w5", "w7", "w8", "w9", "k3_pivot")},
                              qc12={"entry": 37, "n_markers": 2, "n_entries": 1}, deviations_last_entry=37),
        "results_figures": rec(19, c8=["fig1", "fig2_left"]), "results_read_only": rec(20, files={})}
    results = [{"item": 10, "check": "", "passed": True, "consequence": "none"},
               {"item": 11, "check": "", "passed": None, "consequence": "log"},
               {"item": 12, "check": "label_join", "passed": True, "consequence": "none"},
               {"item": 12, "check": "", "passed": None, "consequence": "log"},
               {"item": 13, "check": "", "passed": True, "consequence": "none",
                "details": {"larger": 0.9875, "convention": "centre"}},
               {"item": 14, "check": "", "passed": None, "consequence": "log"}]
    g0x = {"labels": {"public": {"checked_utc": exit_utc(6), "label_file_sha256": "9" * 64, "results": results,
                                 "deviations_last_entry": 36}}}
    entries = {n: {"title": f"2027-03-0{n - 29}, title {n}", "has_data_state": True} for n in range(30, 39)}
    return {"section": section, "g0x": g0x, "gate_sha256": EXIT_G, "entries": {1: {"title": "x"}, **entries},
            "numbers": [1, *range(30, 39)], "item9_sha256": "9" * 64, "orders": EXIT_ORDERS,
            "state": {"holds": [], "unreadable": False, "pending": [], "restreams": [], "undecided": [],
                      "replaced": [{"place": "public place 3", "result": "fail"}], "cut": None},
            "confirmations": {}}


def exit_item(facts: dict, n: int) -> dict:
    items = xp2report.exit_items(xp2report.ExitFacts(**facts))
    assert [x["item"] for x in items] == list(range(1, 23))
    return items[n - 1]


def exit_rec(facts: dict, kind: str) -> dict:
    return facts["section"][kind][EXIT_G]


def exit_kill(facts: dict, kind: str, field: str, day: int, opening: str = EXIT_E) -> None:
    facts["section"].setdefault(kind, {})[opening] = {"utc": exit_utc(day), field: True}


#: the records behind the 13 items for which xphase2.CHECKLIST names none, written out from the item functions
EXIT_RECORDS = {
    2: ("p2_env",), 7: ("g0x.labels.public",),
    11: ("gate_v", "t_labels", "t_labels_read_only", "guard_open", "t_read_only"), 12: ("t_item15", "secondary_far"),
    13: ("gate_v", "gate_v_accepted", "guard_open", "stop", "disk_pause", "interrupted", "internal_error"),
    14: ("e1", "designs"), 15: ("table1_rows", "table1_match", "table1_f1"), 16: ("family", "decisions"),
    17: ("timing_session", "timing_decisions", "designs"), 18: ("timing_cpu", "timing_gflops", "timing_verify"),
    19: EXIT_SECONDARY, 20: ("results_report", "results_figures", "results_read_only"), 22: ("results_report",)}


def test_exit_records_of_the_items_without_one_in_the_checklist():
    assert dict(xp2report.EXIT_RECORDS) == EXIT_RECORDS
    assert sorted(EXIT_RECORDS) == [n for n, (_, r) in enumerate(xphase2.CHECKLIST, start=1) if not r]


def test_exit_statuses_and_kinds():
    assert xp2report.EXIT_STATUSES == xexit.STATUSES  # one set of words for both phases
    assert xp2report.P2_CONFIRMABLE == (1, 2, 7, 18, 22)
    # the outcome records of an opening: every kind of the rounds R6a to R8b but the three events
    kinds = (*xrun.R6A_RECORD_KINDS, *xrun.R6B_RECORD_KINDS, *xrun.R7_RECORD_KINDS, *xrun.R8A_RECORD_KINDS,
             *xrun.R8B_RECORD_KINDS)
    assert set(kinds) - set(xp2report.OUTCOME_KINDS) == {"timing_void", "t_final_verification", "p2_exit_report"}
    assert xp2report.OUTCOME_KINDS[0] == "t_labels" and xp2report.OUTCOME_KINDS[-1] == "results_read_only"
    assert len(set(xp2report.OUTCOME_KINDS)) == len(xp2report.OUTCOME_KINDS) == 32


def test_exit_items_of_a_complete_phase():
    """Every item met but the five that the author confirms; with the five confirmations all 22 are met."""
    facts = exit_facts()
    items = xp2report.exit_items(xp2report.ExitFacts(**facts))
    assert [x["item"] for x in items if x["status"] != "met"] == [1, 2, 7, 18, 22]
    assert {x["status"] for x in items} == {"met", "needs_confirmation"}
    assert [x["records"] for x in items] == [list(r) or list(EXIT_RECORDS[n]) for n, (_, r) in enumerate(
        xphase2.CHECKLIST, start=1)] and all(x["records"] for x in items)
    assert all(set(x) == {"item", "status", "records", "evidence"} for x in items)
    facts["confirmations"] = {n: exit_utc(26) for n in (1, 2, 7, 18, 22)}
    items = xp2report.exit_items(xp2report.ExitFacts(**facts))
    assert [x["status"] for x in items] == ["met"] * 22
    assert all((f"confirmed by the author at {exit_utc(26)}" in x["evidence"]) == (x["item"] in (1, 2, 7, 18, 22))
               for x in items)
    assert not any(s in x["evidence"] for x in items for s in EXIT_P + EXIT_V)


def test_exit_items_of_an_empty_log():
    """No record of this opening (guard_open included): the report is still made; nothing is met but what needs no
    record of the opening."""
    facts = exit_facts()
    facts["section"], facts["g0x"] = {}, {}
    items = xp2report.exit_items(xp2report.ExitFacts(**facts))
    assert [x["item"] for x in items if x["status"] == "not_met"] == list(range(1, 22))
    assert items[21]["status"] == "pending" and "no results report of this opening" in items[21]["evidence"]


def _pop(*path):
    def change(f):
        node = f
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]
    return change


def _set(value, *path):
    def change(f):
        node = f
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return change


_S, _L = ("section",), ("g0x", "labels", "public")
EXIT_NOT_MET = [
    (1, _pop("entries", 30), "entry 30 is not in DEVIATIONS.md"),
    (1, _pop("entries", 35), "entry 35 is not in DEVIATIONS.md"),
    (1, _set(False, *_S, "guard_open", EXIT_G, "table1_code_complete"), "Table I"),
    (1, _set(EXIT_E, *_S, "guard_open", EXIT_G, "gate_report_sha256"), "another gate report"),
    (1, _pop(*_S, "guard_open", EXIT_G), "guard_open: no record of this opening"),
    (2, _set("labels", *_S, "events", 0, "before"), "no p2_env record before a stream"),
    (3, _set(list(reversed(EXIT_T)), *_S, "events", 1, "t_order"), "t_order"),
    (3, _set("public order exhausted", *_S, "events", 1, "t_end"), "t_end"),
    (3, _set(11, *_S, "events", 1, "t_size"), "t_size"),
    (3, _set(["driver stop at event 9 (raster_counts, T place 2)"], "state", "holds"), "1 hold(s)"),
    (3, _set(["T place 4"], "state", "pending"), "without a passing raster check since (T place 4)"),
    (3, _set("cut under contingent C-X2", *_S, "t_sets", "T_end"), "no C-X2 record"),
    (4, _set(["T place 7"], "state", "undecided"), "T place 7"),
    (4, _set(False, *_S, "t_item8_completion", EXIT_T[2], "passed"), "T place 3"),
    (4, _pop(*_S, "t_item8_completion", EXIT_T[11]), "T place 12"),
    (4, _pop(*_S, "t_sets"), "no t_sets record"),
    (5, _set(False, *_S, "events", 1, "lists", "passed"), "G0-X item 1"),
    (5, _pop(*_S, "locations"), "no locations record"),
    (5, _set(EXIT_T[1:11], *_S, "t_sets", "timing"), "first 10 scenes of T"),
    (6, _set(2, *_S, "guard_open", EXIT_G, "t_read_only_index"), "no t_read_only record"),
    (6, _set("t-validity", *_S, "events", 2, "stage"), "no passing verification"),
    (6, _set(False, *_S, "events", 2, "ok"), "no passing verification"),
    (6, _set(1, *_S, "events", 2, "n_problems"), "no passing verification"),
    (6, _set(exit_utc(6), *_S, "events", 3, "utc"), "not earlier than the labels record"),
    (6, _set(exit_utc(6), *_S, "events", 2, "utc"), "not earlier than the labels record"),
    (7, _set(35, *_L, "deviations_last_entry"), "no entry from 36 on"),
    (7, _pop(*_L, "deviations_last_entry"), "no entry from 36 on"),
    (7, _set(False, "entries", 36, "has_data_state"), "entry 36 has no data state"),
    (8, _set("stop", *_L, "results", 4, "consequence"), "item 13"),
    (8, _pop(*_L, "results", 2), "item 12 (label_join)"),
    (8, _set("8" * 64, "item9_sha256"), "item 9"),
    (8, _set(None, *_L, "label_file_sha256"), "item 9"),
    (9, _set(False, *_S, "events", 4, "all_ok"), "no passing t_raster_check"),
    (9, _set(exit_utc(6), *_S, "events", 4, "utc"), "not later than the labels record"),
    (9, _pop("entries", 37), "entry 37"),
    (9, _set(False, "entries", 37, "has_data_state"), "entry 37"),
    (10, _pop(*_S, "guard_open", EXIT_G, "code_digest"), "guard_open holds no code_digest"),
    (10, _set(exit_utc(7), *_S, "t_labels", EXIT_G, "utc"), "t_labels"),
    (11, _pop(*_S, "t_labels", EXIT_G), "t_labels"),
    (11, _pop(*_S, "t_labels_read_only", EXIT_G), "t_labels_read_only"),
    (11, _set(exit_utc(5), *_S, "t_labels", EXIT_G, "utc"), "not older than the label store"),
    (12, _pop(*_S, "t_item15", EXIT_G, "secondary13"), "t_item15 holds no secondary13"),
    (12, _pop(*_S, "secondary_far", EXIT_G), "secondary_far: no record of this opening"),
    (13, _set(False, *_S, "gate_v", EXIT_G, "passed"), "gate V of this opening neither passed nor was accepted"),
    (13, _pop(*_S, "gate_v", EXIT_G), "gate_v: no record of this opening"),
    (14, _pop(*_S, "e1", EXIT_G, "h1"), "e1 holds no h1"),
    (14, _set(245, *_S, "designs", EXIT_G, "n_entries"), "245 of 246"),
    (14, _set({}, *_S, "designs", EXIT_G, "files"), "thresholds.json"),
    (15, _set(33, *_S, "table1_rows", EXIT_G, "n_runs"), "33 of 34"),
    (15, _pop(*_S, "table1_match", EXIT_G, "r_star_set_by"), "r_star_set_by"),
    (15, _pop(*_S, "table1_match", EXIT_G, "r_star"), "table1_match holds no r_star"),
    (15, _pop(*_S, "table1_f1", EXIT_G), "table1_f1"),
    (16, _pop(*_S, "family", EXIT_G, "hypotheses", "H4"), "H4"),
    (16, _pop(*_S, "family", EXIT_G, "hypotheses", "H2", "p_holm"), "H2"),
    (16, _pop(*_S, "decisions", EXIT_G, "headline"), "headline"),
    (17, _set(649, *_S, "timing_session", EXIT_G, "runs"), "649 of 650"),
    (17, _set(False, *_S, "timing_session", EXIT_G, "timed_code_unchanged"), "timed code"),
    (17, _set("0" * 64, *_S, "timing_session", EXIT_G, "thresholds_sha256"), "thresholds.json"),
    (17, _set(False, *_S, "timing_session", EXIT_G, "environment", "machine", "matches_s8_9"), "machine"),
    (17, _set(False, *_S, "timing_session", EXIT_G, "environment", "macos", "matches_s8_9"), "macos"),
    (17, _set(False, *_S, "timing_session", EXIT_G, "environment", "pins", "ok"), "pins"),
    (17, _pop(*_S, "timing_decisions", EXIT_G, "g5"), "g5"),
    (18, _pop(*_S, "timing_gflops", EXIT_G), "timing_gflops"),
    (19, _pop(*_S, "secondary_ak", EXIT_G), "secondary_ak: no record of this opening"),
    (20, _pop(*_S, "results_report", EXIT_G, "flags", "w3"), "w3"),
    (20, _set([], *_S, "results_report", EXIT_G, "duties"), "duties"),
    (20, _set(["fig1"], *_S, "results_figures", EXIT_G, "c8"), "C8"),
    (20, _pop(*_S, "results_read_only", EXIT_G), "results_read_only"),
    (21, _pop(*_S, "events", 5), "run x_report.py verify-all"),
    (21, _set(EXIT_E, *_S, "events", 5, "gate_report_sha256"), "run x_report.py verify-all"),
    (21, _set(exit_utc(26), *_S, "results_read_only", EXIT_G, "utc"), "later than the final verification"),
    (21, _set(["validation G0-X stop at D place 1"], "state", "holds"), "1 hold(s)"),
    (21, _set([{"place": "T place 2", "reason": "cache", "approved_utc": None, "accepted_utc": exit_utc(6)}],
              "state", "restreams"), "T place 2"),
    (21, lambda f: f["section"]["events"].append({"kind": "t_rerun", "utc": exit_utc(5), "trigger": "crs"}),
     "without approved"),
    (21, lambda f: f["section"]["events"].append({"kind": "t_rerun", "utc": exit_utc(5), "approved": exit_utc(5)}),
     "without trigger"),
    (22, _set(False, "entries", 34, "has_data_state"), "entry 34"),
    (22, _set([1, *range(30, 39), 38], "numbers"), "number 38"),
]


@pytest.mark.parametrize("n,change,text", EXIT_NOT_MET, ids=[f"{n}-{i}" for i, (n, *_) in enumerate(EXIT_NOT_MET)])
def test_exit_item_not_met(n, change, text):
    """One broken fact: its item is not_met and says why; a confirmation does not cover it."""
    facts = exit_facts()
    facts["confirmations"] = {k: exit_utc(26) for k in xp2report.P2_CONFIRMABLE}
    assert exit_item(facts, n)["status"] == "met"
    change(facts)
    got = exit_item(facts, n)
    assert got["status"] == "not_met" and text in got["evidence"]


def test_exit_item_3_prints_t():
    facts = exit_facts()
    got = exit_item(facts, 3)
    assert got["status"] == "met"
    for text in ("T size 12", "T end complete", "2 C-X3 scene(s) (T place 2, T place 5)", "public place 3: fail"):
        assert text in got["evidence"], text
    assert "C-X2" not in got["evidence"]
    for e in (facts["section"]["events"][1], facts["section"]["t_sets"]):
        e["t_end" if "t_end" in e else "T_end"] = "cut under contingent C-X2"
    facts["state"]["cut"] = {"place": "public place 14", "utc": exit_utc(2), "free_gib": None}
    got = exit_item(facts, 3)
    assert got["status"] == "met"
    assert f"C-X2 cut at public place 14 ({exit_utc(2)}; free space not recorded)" in got["evidence"]
    facts["state"]["cut"]["free_gib"] = 71.25
    assert f"C-X2 cut at public place 14 ({exit_utc(2)}; 71.25 GiB free)" in exit_item(facts, 3)["evidence"]


def test_exit_item_3_reads_the_latest_preconditions():
    facts = exit_facts()
    events = facts["section"]["events"]
    events[0] = {**copy.deepcopy(events[1]), "t_size": 11, "cx3_scenes": []}  # an earlier check, before T was full
    assert "2 C-X3 scene(s)" in exit_item(facts, 3)["evidence"] and exit_item(facts, 3)["status"] == "met"


def test_exit_item_8_without_a_label_file():
    """No SHA-256 in the labels record and no passing item 9: two absent values are no match."""
    facts = exit_facts()
    facts["g0x"]["labels"]["public"]["label_file_sha256"] = facts["item9_sha256"] = None
    assert exit_item(facts, 8)["status"] == "not_met"


def test_exit_item_4_takes_the_sealed_generation():
    """After a re-run the completion records of the sealed generation count, not those of generation 0."""
    facts = exit_facts()
    facts["section"]["events"][3]["generation"] = 2
    assert exit_item(facts, 4)["status"] == "not_met"
    facts["section"]["t_item8_completion_gen2"] = {s: {"passed": True} for s in EXIT_T}
    facts["section"]["t_item8_completion"] = {}
    got = exit_item(facts, 4)
    assert got["status"] == "met" and "generation 2" in got["evidence"]


def test_exit_item_7_by_role():
    """The entry that stood at the first labels record, found through "previous" after re-runs and whatever its number
    (a contingent entry came before it); a T scene in its title is printed as its place."""
    facts = exit_facts()
    first = facts["g0x"]["labels"]["public"]
    first["deviations_last_entry"] = 38
    facts["entries"][38]["title"] = f"2027-03-06, the stat times; scene {EXIT_T[2]} and {EXIT_P[2]}"
    for last in (40, 41):
        facts["g0x"]["labels"]["public"] = {**copy.deepcopy(first), "deviations_last_entry": last,
                                            "previous": facts["g0x"]["labels"]["public"]}
    got = exit_item(facts, 7)
    assert got["status"] == "needs_confirmation"
    assert "entry 38 (2027-03-06, the stat times; scene T place 3 and public place 3)" in got["evidence"]


def test_exit_item_8_prints_the_share():
    assert "item 13 share 0.9875 (centre)" in exit_item(exit_facts(), 8)["evidence"]


def test_exit_item_11_store_of_an_earlier_opening():
    facts = exit_facts()
    exit_rec(facts, "gate_v")["inputs"]["t_label_opening"] = EXIT_E
    assert exit_item(facts, 11)["status"] == "not_met"
    for kind in ("t_labels", "t_labels_read_only"):
        facts["section"][kind] = {EXIT_E: facts["section"][kind][EXIT_G]}
    got = exit_item(facts, 11)
    assert got["status"] == "met" and EXIT_E12 in got["evidence"]


def test_exit_item_13_openings_and_first_start():
    """An accepted gate V counts as passed; the earliest start is printed, and one line per opening."""
    facts = exit_facts()
    s = facts["section"]
    s["guard_open"][EXIT_E] = {"utc": exit_utc(2), "approved": exit_utc(2, 1)}
    s["guard_open"]["c3" * 32] = {"utc": exit_utc(3), "approved": exit_utc(3, 1)}
    s["gate_v"][EXIT_E] = {"utc": exit_utc(2, 5), "started_utc": exit_utc(2, 4), "passed": False}
    exit_rec(facts, "gate_v")["passed"] = False
    s["gate_v_accepted"] = {EXIT_G: {"utc": exit_utc(10, 5)}}
    got = exit_item(facts, 13)
    assert got["status"] == "met"
    assert f"outcome data first seen at {exit_utc(2, 4)} (gate_v record, opening {EXIT_E12})" in got["evidence"]
    assert (f"opening {EXIT_E12} (approved {exit_utc(2, 1)}): gate V failed; opening c3c3c3c3c3c3 (approved "
            f"{exit_utc(3, 1)}): gate V none; opening {EXIT_G12} (approved {exit_utc(8)}): gate V accepted"
            ) in got["evidence"]
    s["events"].append({"kind": "interrupted", "step": "gate-v", "utc": exit_utc(1, 3), "started_utc": exit_utc(1, 2)})
    assert (f"outcome data first seen at {exit_utc(1, 2)} (unfinished run, opening not recorded)"
            ) in exit_item(facts, 13)["evidence"]


def test_exit_item_17_environment_of_the_timed_day():
    """A record kept twice: the environment of the innermost carried_from counts, not that of the run that kept it."""
    facts = exit_facts()
    r = exit_rec(facts, "timing_session")
    assert "Apple M4 Pro, macOS build 26B131, pins ok" in exit_item(facts, 17)["evidence"]
    timed = exit_env(chip="Apple M4 Pro timed")
    r["environment"] = exit_env(matches_s8_9=False)
    r["carried_from"] = {"environment": exit_env(matches_s8_9=False), "carried_from": {"environment": timed}}
    got = exit_item(facts, 17)
    assert got["status"] == "met" and "Apple M4 Pro timed" in got["evidence"]
    timed["machine"]["matches_s8_9"] = False
    r["environment"] = r["carried_from"]["environment"] = exit_env()
    assert exit_item(facts, 17)["status"] == "not_met"


def test_exit_item_20_without_the_qc12_values():
    facts = exit_facts()
    exit_rec(facts, "results_report")["qc12"] = {"entry": None, "n_markers": 3, "n_entries": 2}
    got = exit_item(facts, 20)
    assert got["status"] == "not_met"
    assert "QC12 values not copied (3 marker line(s) in 2 entries" in got["evidence"]
    exit_rec(facts, "results_report")["qc12"].update(n_markers=None, n_entries=None)  # no prefix matched (sheet 3.7)
    assert "QC12 values not copied (DEVIATIONS.md changed other than by appending" in exit_item(facts, 20)["evidence"]
    assert 's13 item 6 is held by w1 and the refused word "guaranteed"' in got["evidence"]


def test_exit_item_21_hold_state_and_re_streams():
    facts = exit_facts()
    facts["state"]["unreadable"] = True
    for n in (3, 21):
        got = exit_item(facts, n)
        assert got["status"] == "not_met" and "hold state unreadable" in got["evidence"]
        assert "no open hold" not in got["evidence"]
    facts["state"]["unreadable"] = False
    facts["state"]["restreams"] = [{"place": "T place 2", "reason": "cache", "approved_utc": exit_utc(6),
                                    "accepted_utc": exit_utc(6, 1)}]
    facts["section"]["events"].append({"kind": "t_rerun", "utc": exit_utc(5), "trigger": "crs",
                                       "approved": exit_utc(4, 5)})
    got = exit_item(facts, 21)
    assert got["status"] == "met" and "no open hold" in got["evidence"]
    assert "1 t_rerun record(s)" in got["evidence"] and "1 re-streamed T scene(s) (T place 2" in got["evidence"]
    # a later record of this opening asks for verify-all again; one in the same second does not
    exit_rec(facts, "results_read_only")["utc"] = exit_utc(25)
    assert exit_item(facts, 21)["status"] == "met"
    # an interrupted or failed run of this command is no hold
    facts["section"]["events"] += [{"kind": "interrupted", "step": "exit-report", "utc": exit_utc(26)},
                                   {"kind": "internal_error", "step": "exit-report", "utc": exit_utc(26)}]
    assert exit_item(facts, 21)["status"] == "met"


def test_exit_item_21_takes_the_latest_final_verification():
    """verify-all given again after a later record: the second one counts, not the first."""
    facts = exit_facts()
    exit_rec(facts, "results_read_only")["utc"] = exit_utc(26)
    got = exit_item(facts, 21)
    assert got["status"] == "not_met" and "later than the final verification: results_read_only" in got["evidence"]
    facts["section"]["events"].append({"kind": "t_final_verification", "utc": exit_utc(27),
                                       "gate_report_sha256": EXIT_G, "held": []})
    got = exit_item(facts, 21)
    assert got["status"] == "met" and f"final verification {exit_utc(27)}" in got["evidence"]


def test_exit_item_21_after_a_later_stop():
    """Any stop after the latest final verification of this gate report, released or not, of any step: item 21 waits for
    another one; a stop before it and a verification of another gate report change nothing."""
    facts = exit_facts()
    events, again = facts["section"]["events"], "run x_report.py verify-all again"
    events.insert(5, {"kind": "stop", "utc": exit_utc(7), "step": "check", "reason": "t_walk"})
    events.insert(6, {"kind": "release", "utc": exit_utc(7, 1), "stop_index": 5})
    assert events[7]["kind"] == "t_final_verification" and exit_item(facts, 21)["status"] == "met"
    events += [{"kind": "stop", "utc": exit_utc(26), "step": "verify-all", "reason": "result_file_changed"},
               {"kind": "release", "utc": exit_utc(26, 1), "stop_index": 8},
               {"kind": "stop", "utc": exit_utc(26, 2), "step": "seal-t", "reason": "read_only_failed"},
               {"kind": "t_final_verification", "utc": exit_utc(27), "gate_report_sha256": EXIT_E, "held": []}]
    got = exit_item(facts, 21)
    assert got["status"] == "not_met" and got["evidence"].startswith(
        f"a stop after the final verification (event 8): {again}; a stop after the final verification (event 10): "
        f"{again}; final verification {exit_utc(25)}")
    events.append({"kind": "t_final_verification", "utc": exit_utc(27), "gate_report_sha256": EXIT_G, "held": []})
    assert exit_item(facts, 21)["status"] == "met"


def test_exit_item_22_by_role():
    """Pending until an entry is later than the last one of the results report; then each later entry is named for the
    author, with a T scene in its title as its place; not_met wins over both."""
    facts = exit_facts()
    exit_rec(facts, "results_report")["deviations_last_entry"] = 38  # a contingent entry came before the report
    got = exit_item(facts, 22)
    assert got["status"] == "pending" and "no entry later than entry 38" in got["evidence"]
    facts["entries"][39] = {"title": f"2027-03-22, results; {EXIT_T[0]}", "has_data_state": True}
    facts["entries"][40] = {"title": "2027-03-23, exit approval", "has_data_state": True}
    facts["numbers"] += [39, 40]
    got = exit_item(facts, 22)
    assert got["status"] == "needs_confirmation"
    assert "entry 39 (2027-03-22, results; T place 1), entry 40 (2027-03-23, exit approval)" in got["evidence"]
    facts["confirmations"] = {22: exit_utc(27)}
    assert exit_item(facts, 22)["status"] == "met"
    facts["entries"][30]["has_data_state"] = False
    assert exit_item(facts, 22)["status"] == "not_met"
    del facts["section"]["results_report"]  # no report: the data states are still looked at
    assert exit_item(facts, 22)["status"] == "not_met"
    facts["entries"][30]["has_data_state"] = True
    got = exit_item(facts, 22)
    assert got["status"] == "pending" and "no results report of this opening" in got["evidence"]
    facts["entries"][29] = {"title": "phase 1", "has_data_state": False}  # entries before 30 are phase 1's
    facts["numbers"] = [2, 2, *facts["numbers"]]
    assert exit_item(facts, 22)["status"] == "pending"


@pytest.mark.parametrize("kind,field,name,items", [("decisions", "k2", "K2", (12, 17, 18, 19, 20)),
                                                   ("timing_decisions", "k1_kill", "K1", (12, 18, 19, 20))])
def test_exit_items_held_by_a_kill(kind, field, name, items):
    """DEC35 item 14: after a kill of any opening the absent records that it holds make their items not_met with the
    kill as the reason; a record that is there counts as ever."""
    facts = exit_facts()
    exit_kill(facts, kind, field, 2)
    assert exit_item(facts, items[1])["status"] in ("met", "needs_confirmation")  # every held step was run
    for k in xp2report.HELD_BY_KILL[name.lower()]:
        del facts["section"][k][EXIT_G]
    got = {x["item"]: x for x in xp2report.exit_items(xp2report.ExitFacts(**facts))}
    why = f"not run after {name} of the opening {EXIT_E12} at {exit_utc(2)}; no go-ahead recorded"
    assert tuple(n for n, x in got.items() if why in x["evidence"]) == items
    assert all(got[n]["status"] == "not_met" for n in items)
    assert got[22]["status"] == "pending"
    if name == "K1":
        assert got[17]["status"] == "met"


def test_held_by_names_the_latest_kill():
    facts = exit_facts()
    assert xp2report.held_by(facts["section"]) == {}
    exit_kill(facts, "decisions", "k2", 2)
    exit_kill(facts, "timing_decisions", "k1_kill", 3)
    held = xp2report.held_by(facts["section"])
    assert set(held) == set(xp2report.HELD_BY_KILL["k2"])
    assert (held["timing_session"]["field"], held["timing_cpu"]["field"]) == ("k2", "k1_kill")


# ------------------------------------------------------------------ the confirmations


def test_bind_confirmations():
    """RP24: the author's answers of this command and those of the latest report under the same gate report; never
    those of another one."""
    gate, now = exit_utc(10), exit_utc(20)

    def event(sha, **conf):
        return {"kind": "p2_exit_report", "gate_report_sha256": sha,
                "confirmations": {k.removeprefix("n"): v for k, v in conf.items()}}

    def bind(new, events=()):
        return xp2report.bind_confirmations(new, events, EXIT_G, gate, now)
    assert bind([]) == {}
    assert bind([f"1={exit_utc(11)}", f"22={exit_utc(20)}"]) == {1: exit_utc(11), 22: exit_utc(20)}
    events = [event(EXIT_G, n1=exit_utc(11), n2=exit_utc(11)), {"kind": "stop"}, event(EXIT_G, n1=exit_utc(12)),
              event(EXIT_E, n7=exit_utc(13))]
    assert bind([], events) == {1: exit_utc(12)}  # the latest one of this gate report alone
    assert bind([f"1={exit_utc(14)}", f"18={exit_utc(15)}"], events) == {1: exit_utc(14), 18: exit_utc(15)}
    for bad, text in ((["3=" + exit_utc(11)], "one of"), (["1"], "N=YYYY"), (["x=" + exit_utc(11)], "one of"),
                      (["1=2027-03-11"], "YYYY-MM-DDTHH:MM:SSZ"), (["1=2027-02-30T00:00:00Z"], "calendar"),
                      (["1=" + exit_utc(21)], "future"), (["1=" + gate], "not later than the gate report"),
                      (["1=" + exit_utc(9)], "not later than the gate report"),
                      (["1=" + exit_utc(11), "1=" + exit_utc(12)], "twice")):
        with pytest.raises(xrun.RunRefused, match=text):
            bind(bad)


def early(facts, **given):
    """The refusal of ``given`` = {n<item>: UTC}, "" when it passes."""
    try:
        xp2report.refuse_early({int(k[1:]): v for k, v in given.items()}, xp2report.ExitFacts(**facts))
        return ""
    except xrun.RunRefused as e:
        return str(e)


def test_a_confirmation_comes_after_what_it_confirms():
    """7 after the first labels record, 18 after timing_verify, 22 after the results report and only with a later entry;
    strictly later, one second is enough; 1 and 2 have no such record."""
    facts = exit_facts()
    for n, what, day in ((7, "the first labels record", 6), (18, "timing_verify of this opening", 17),
                         (22, "results_report of this opening", 19)):
        for utc in (exit_utc(day - 1), exit_utc(day)):
            assert early(facts, **{f"n{n}": utc}) == (
                f"--confirmed {n} waits for {what}: {utc} is not later than {exit_utc(day)}")
        assert early(facts, **{f"n{n}": f"2027-03-{day:02d}T00:00:01Z"}) == ""
    assert early(facts, n1=exit_utc(1), n2=exit_utc(1)) == early(facts) == ""
    assert early(facts, n1=exit_utc(1), n7=exit_utc(20), n18=exit_utc(18), n22=exit_utc(18)).startswith(
        "--confirmed 22 waits for results_report")


def test_confirmation_22_waits_for_an_entry_after_the_results_report():
    facts = exit_facts()
    exit_rec(facts, "results_report")["deviations_last_entry"] = 38
    waits = "--confirmed 22 waits for the entry with the exit approval: "
    assert early(facts, n22=exit_utc(26)) == (
        waits + "no entry later than entry 38, the last one that the results report saw")
    assert early(facts, n18=exit_utc(26)) == ""
    facts["entries"][39] = {"title": "results", "has_data_state": True}
    assert early(facts, n22=exit_utc(26)) == ""
    del facts["section"]["results_report"]
    assert early(facts, n22=exit_utc(26)) == waits + "no results report of this opening"


def test_a_confirmation_without_its_record_is_refused_and_7_takes_the_first_labels_record():
    facts = exit_facts()
    del facts["section"]["timing_verify"][EXIT_G]
    facts["section"]["timing_verify"][EXIT_E] = {"utc": exit_utc(2)}  # another opening's record is none
    assert early(facts, n18=exit_utc(26)) == "--confirmed 18 waits for timing_verify of this opening: no such record"
    label = facts["g0x"]["labels"]
    label["public"] = {**label["public"], "checked_utc": exit_utc(9), "previous": {
        **label["public"], "checked_utc": exit_utc(7), "previous": label["public"]}}  # two re-runs of the labels
    assert early(facts, n7=exit_utc(6, 1)) == ""
    assert early(facts, n7=exit_utc(6)) == (
        f"--confirmed 7 waits for the first labels record: {exit_utc(6)} is not later than {exit_utc(6)}")
    facts["g0x"] = {}
    assert early(facts, n7=exit_utc(26)) == "--confirmed 7 waits for the first labels record: no such record"


# ------------------------------------------------------------------ kills, stops, re-runs and the report text


def test_kills_and_stops():
    """Every kill, go-ahead, held kind, stop with its release and re-run; scenes and operator texts as places."""
    facts = exit_facts()
    s = facts["section"]
    exit_kill(facts, "decisions", "k2", 2)
    exit_rec(facts, "secondary_ak")["go_ahead_after_kill"] = exit_utc(17, 5)
    s["events"][5]["held"] = [{"kind": "timing_session", "kill_kind": "decisions", "kill_utc": exit_utc(2),
                               "kill_opening": EXIT_E12}]
    s["events"] += [
        {"kind": "stop", "utc": exit_utc(6), "step": "pass-t", "reason": "raster_counts", "scene": EXIT_T[3]},
        {"kind": "stop", "utc": exit_utc(6, 1), "step": "d-cells", "reason": "cell_anchors", "scene": EXIT_D[1]},
        {"kind": "release", "utc": exit_utc(6, 2), "stop_index": 6, "fix": "deviations:39",
         "reason": f"public {EXIT_P[2]}, validation {EXIT_V[1]} | t"},
        {"kind": "stop", "utc": exit_utc(6, 3), "step": "check", "reason": "t_walk"},
        {"kind": "t_rerun", "utc": exit_utc(6, 4), "generation": 1, "previous": 0, "trigger": "crs",
         "approved": exit_utc(6), "fix": "deviations:39", "reason": f"scene {EXIT_T[0]}", "deviation": False,
         "note": "not a deviation (s0.2)"},
        {"kind": "t_final_verification", "utc": exit_utc(26), "gate_report_sha256": EXIT_E, "held": [
            {"kind": "secondary_ak", "kill_kind": "decisions", "kill_utc": exit_utc(2), "kill_opening": EXIT_E12}]}]
    got = xp2report.kills_and_stops(s, EXIT_G, EXIT_ORDERS)
    assert list(got) == ["kills", "go-aheads", "held", "stops", "re-runs"]
    assert got["kills"] == [f"K2 (decisions) of the opening {EXIT_E12} at {exit_utc(2)}"]
    assert got["go-aheads"] == [f"secondary_ak at {exit_utc(17, 5)}"]
    assert got["held"] == [f"timing_session (decisions of the opening {EXIT_E12} at {exit_utc(2)})"]
    assert got["stops"] == [
        f"event 6 ({exit_utc(6)}, pass-t): raster_counts at T place 4; released by event 8 ({exit_utc(6, 2)}, "
        f"deviations:39): public public place 3, validation validation place 2 | t",
        f"event 7 ({exit_utc(6, 1)}, d-cells): cell_anchors at D place 2; open",
        f"event 9 ({exit_utc(6, 3)}, check): t_walk; open"]
    assert got["re-runs"] == [
        f"event 10 ({exit_utc(6, 4)}): generation 1 after 0, trigger crs, approved {exit_utc(6)}, fix deviations:39, "
        f"not a deviation (s0.2): scene T place 1"]
    assert xp2report.kills_and_stops({}, EXIT_G, EXIT_ORDERS) == {k: [] for k in got}


def test_exit_texts_are_ascii_and_scrubbed(tmp_path):
    facts = exit_facts()
    facts["entries"][36]["title"] = f"le caf\xe9 \u2014 at {tmp_path / 'file'}"
    evidence = exit_item(facts, 7)["evidence"]
    assert evidence.isascii() and str(tmp_path) not in evidence and "caf" in evidence


def test_render_exit():
    facts = exit_facts()
    facts["entries"][36]["title"] = "a | b"
    items = xp2report.exit_items(xp2report.ExitFacts(**facts))
    items[0]["status"] = "pending"
    text = xp2report.render_exit(items, {"gate report SHA-256": EXIT_G}, {"kills": [], "stops": ["event 6 | x"]})
    lines = text.splitlines()
    assert text.isascii() and text.endswith("\n") and lines[0].startswith("# Phase-2 exit checklist")
    assert f"- gate report SHA-256: {EXIT_G}" in lines
    assert "met 17, not met 0, needs confirmation 4, pending 1" in lines
    assert xp2report.exit_counts(items) == {"met": 17, "not_met": 0, "pending": 1, "needs_confirmation": 4}
    rows = [x for x in lines if x.startswith("| ") and not x.startswith("| item")]
    assert len(rows) == 22 and all(r.count("|") == 4 for r in rows)
    assert rows[6].startswith("| 7. " + xphase2.CHECKLIST[6][0] + " | needs_confirmation | ") and "a / b" in rows[6]
    at = lines.index("## Kills, go-aheads, stops and re-runs")
    assert [x for x in lines[at + 1:] if x] == ["kills:", "- none", "stops:", "- event 6 | x"]
