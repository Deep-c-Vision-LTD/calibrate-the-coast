"""The results report and the figure data of phase 2 as pure functions (code round R8b of xview3_dev/PHASE2_PLAN.md,
P2-12, for steps P2-37 and P2-38; rule sections 8, 13, 14 and 16, rule version 4.0; DEC35; R8B_SHEET.md section 3).

Nothing here computes a result: every number is read from a compared result file or a log record at a named path
(``number``, ``log_number``), or comes from the closed list DERIVED (``derived``). The wording flags w1 to w9 of rule
section 13 decide which sentences of CLAIMS a line may hold, and ``check_line`` refuses every other claim word, so a
template can print no claim that its flag does not allow. ``duties`` are the reporting duties (s0.2, s8.11, s8.12, s13,
s14, s16, DEC32 item 1, C6, K1, K2).

No file is opened here, and there is no clock, no token, no label and no raster: scripts/x_report.py reads, compares and
parses the files and passes them in. No returned text or number holds a T scene ID: a T scene is "T place k"
(``t_places``). scripts/x_timing.py never reaches this module. The exit part (the 22 exit items of P2-38) stands at the
end.
"""

from __future__ import annotations

import hashlib
import itertools
import re
import textwrap
from collections import Counter
from functools import partial
from typing import Callable, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from . import (calibrate, evaluate, rule_v3, xcalibrate, xgates, xguard, xp2calib, xp2secondary, xp2table, xphase1,
               xphase2, xrun)

# ------------------------------------------------------------------ constants (sheet 3.1)

RESULTS_JSON, RESULTS_MD = "phase2_results.json", "phase2_results.md"
FIG1, FIG2 = "fig1.json", "fig2_left.json"
PLOTS = {FIG1: "fig1.pdf", FIG2: "fig2_left.pdf"}
#: the records whose files the report cites, in the order of the pipeline; every one must stand before `results`
RESULT_KINDS: Tuple[str, ...] = (
    "gate_v", "e1", "designs", "table1_rows", "table1_match", "table1_f1", "family", "decisions", "timing_session",
    "timing_decisions", "timing_cpu", "timing_gflops", "timing_verify", *xrun.R8A_RECORD_KINDS)
REPORT_KINDS = ("results_report", "results_figures")
#: the files that ``report`` parses, {record kind: names}; besides, the session file of the timing_session record
READ: Mapping[str, Tuple[str, ...]] = {
    "e1": ("e1.json", "h1.json"), "table1_rows": ("table1_rows.json",), "table1_match": ("table1_match.json",),
    "table1_f1": ("official_f1.json",), "family": ("family.json",), "decisions": ("decisions.json",),
    "timing_decisions": ("timing.json", "e2.json"), "timing_gflops": ("gflops.json",),
    "secondary_designs": ("secondary_designs.json",), "secondary_ak": ("secondary_ak.json",),
    "secondary_f1": ("secondary_f1.json",)}
#: the files that ``fig1`` and ``fig2`` take
READ_FIGURES: Mapping[str, Tuple[str, ...]] = {
    "designs": ("designs.json",), "table1_rows": ("table1_rows.json",),
    "secondary_locations": ("secondary_locations.json",), "secondary_frontier": ("secondary_frontier.json",)}
#: the kill fields (the rule of x_secondary._go_ahead): {record kind: field}
KILL_FIELDS: Mapping[str, str] = {"decisions": "k2", "timing_decisions": "k1_kill"}
_REPORT_RECORDS = (*REPORT_KINDS, "results_read_only")
#: the records that a kill holds until the author's go-ahead (DEC33 item 11; DEC35 item 14): {"k2" | "k1": kinds}
HELD_BY_KILL: Mapping[str, Tuple[str, ...]] = {
    "k2": ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops", "timing_verify",
           *xrun.R8A_RECORD_KINDS, *_REPORT_RECORDS),
    "k1": ("timing_cpu", "timing_gflops", "timing_verify", *xrun.R8A_RECORD_KINDS, *_REPORT_RECORDS)}

A = rule_v3.PRIMARY_ALPHA
PANELS: Tuple[str, ...] = tuple(xcalibrate.GROUP_NAMES.values())  # open_sea, coastal
GROUP_WORDS = {"open_sea": "open sea", "coastal": "coastal"}
STAGES = ("decode", "screen", "detector", "merge")  # s8.8, timing.STAGES (a test compares; timing imports torch code)
TIMED_ROWS: Tuple[str, ...] = tuple(r for r in rule_v3.TABLE_ROWS if r not in rule_v3.UNTIMED_ROWS)
PLACES: Tuple[str, ...] = tuple(str(k) for k in range(1, rule_v3.TIMING_SIZE + 1))
#: the runs of the main text: every row of Table I at alpha 0.05, rows 1, 2, 3 and 7 without alpha
MAIN_RUNS: Tuple[Tuple[str, Optional[float]], ...] = tuple((r, a) for r, a in xp2table.RUNS if a in (None, A))
CFAR_ROWS: Tuple[str, ...] = ("7", *(r for r, (_, s, _) in xp2table.ROW_ENTRY.items() if s == "CFAR"))  # 7, 8, 9, 9b
#: Fig. 1 (QE1 (a)): row 7 at three Pfa, rows 8 and 9 at three alphas, all under design (b)
FIG1_RUNS: Tuple[Tuple[str, float], ...] = (
    *(("7", p) for p in rule_v3.NOMINAL_PFAS), *(("8", a) for a in rule_v3.ALPHAS), *(("9", a) for a in rule_v3.ALPHAS))
FRONTIER_SCREENS: Tuple[str, ...] = tuple(dict.fromkeys(s for _, s, _ in xp2table.ROW_ENTRY.values()))
FRONTIER_NAME = xp2secondary._FRONTIER_NAME

DATA_PARAGRAPH = ("Data: xView3-SAR (Paolo et al., NeurIPS 2022, DOI 10.52202/068431-2726), licensed CC BY-NC-SA "
                  "4.0; the data contain modified Copernicus Sentinel data (2020).")  # s13.10, s16.3
LOCAL_LINE = ("These numbers stay local: results/xview3 is not part of the public repository (s16.5 to s16.7, "
              "QE3 (a)); no figure contains imagery, a pixel, a label position or a label-derived marker (s16.4, C8).")
LABELLED_SET = ("Every miss rate is relative to the labelled set (HIGH and MEDIUM vessels); vessels that neither "
                "AIS matching nor the analysts found are outside it (s13.9).")
S8_12_NOTE = "this study covers at most 30 of the 150 public scenes"  # s8.12, verbatim
S8_11_LINE = ("every architecture number (the network GFLOPs per pass) is re-measured from the shipped checkpoints "
              "at writing time (s8.11)")
UNITS_TEXT = ("realised SMR per held-out location, design (b): no threshold saw the location; units are scorable "
              "ship-bearing sub-images of the group (always-kept sub-images left out)")  # fig1 meta, for the caption
#: the Consequence column of K1 and K2 (rule lines 346 and 347), verbatim; public copy: k2 shortened
K_CONSEQUENCE = {"k1": "Stop the letter; internal report",
                 "k2": "Fallback (PLAN section 8)"}
NNPACK_NOTE = ("exploratory 3 ran on the CPU with NNPACK off at the batches of the timed pipelines (a clarification, "
               "entries 30 and 34)")
#: the two marker lines of the published public-split values in DEVIATIONS.md (QC12; DEC35 item 8; README step 19)
QC12_BEGIN = "<!-- QC12 published values: begin -->"
QC12_END = "<!-- QC12 published values: end -->"
HYPOTHESES = ("H1", "H2", "H3", "H4", "H5")
#: H2 to H4 (rule section 10): (the other screen, the units)
OTHER_SCREEN = {"H2": ("S-CLS 800", "in open sea"), "H3": ("S-CLS 800", "in coastal sub-images"),
                "H4": ("S-DET at 1/2 scale", "over all units")}
K3_FALLBACK = "K3 applies (rule line 348); no direction stated"  # DEC35 item 4
DESIGNS = ("a", "b", "b_prime", "c", "d_a", "d_b")  # rule section 6
TAGS = ("e1", "holm", "headline", "pivot", "table", "speed", "gflops", "design_c", "secondary", "exploratory", "duty",
        "data", "header")
#: the duties in the order in which ``duties`` checks them
DUTY_NAMES: Tuple[str, ...] = (
    "local only (s16)", "labelled set (s13.9)", "data paragraph (s13.10)", "deviations list (s0.2)",
    "public-split note (s8.12)", "published values (QC12)", "C-X3 counts (s14)", "architecture numbers (s8.11)",
    "GFLOPs convention (DEC32 item 1)", "60 dB check (DEC32 item 1)", "infeasible groups (C6)",
    "kill consequence (K1, K2)", "NNPACK note (exploratory 3)", "speedup with level and range (s13.5)",
    "always-kept shares (s13.8)", "manual-only SMR (s9, s13.9)")
#: the derived numbers (sheet 3.4; rail 5: no result file holds one of them): {id form: formula}
DERIVED: Mapping[str, str] = {
    "ak_share_<row>_<G>": "always kept = n_ak_G / n_units_G; left out of the rate = (n_ship_bearing_all_G - "
                          "n_ship_bearing_G) / n_ship_bearing_all_G",
    "e1_ak_share_<G>": "as ak_share_<row>_<G>, from e1.json pooled",
    "stage_iqr_<row>_<stage>_<k>": "interquartile range over the run lines of the session file",
    "s_row_max_<row>": "the largest per-scene speedup with its place",
    "e2_max_per_scene": "the largest per-scene speedup with its place",
    "seconds_<row>": "median, minimum and maximum over the 10 timing places of T_row,k",
    "screen_seconds_<row>": "median, minimum and maximum over the 10 timing places of the screen stage medians",
    "unscored_<row>": "the number of T scenes that metric.py does not score, by reason, of the scenes that it scores "
                      "(|T| minus the former) and of all-dropped scenes",
    "n_60db_above": "the number of T scenes with a valid value above the limit of the direct path",
    "max_valid_db_t": "the largest valid value of T in dB"}
#: the secondary files for the supplement (QE3 (a)): {record kind: (tag, label, note)}
SECONDARY_WORDING: Mapping[str, Tuple[str, str, str]] = {
    "table1_rows": ("secondary", "secondary, s11.1 (alpha 0.02 and 0.10)", "the runs at 0.05 are the main text"),
    "table1_match": ("secondary", "secondary, s11.4 (r = 0.60)", "AP_pt and AP_pt kept of every run"),
    "timing_decisions": ("secondary", "primary E2 and K1; stage times s11.7", "per place of the timing subset"),
    "timing_gflops": ("secondary", "secondary, s11.7", "with the convention text"),
    "timing_cpu": ("exploratory", "exploratory 3", "one repeat on the CPU"),
    "secondary_designs": ("secondary", "secondary, s11.1 and s11.3; exploratory 1 where labelled",
                          "every design but (c): realised"),
    "secondary_locations": ("secondary", "secondary, s11.2", "per held-out location and T scene; realised"),
    "secondary_detection": ("secondary", "secondary, s11.4", "detection on the T scenes; 9b split revisited and new"),
    "secondary_rule_a": ("secondary", "secondary, s11.5", "descriptive, outside Holm"),
    "secondary_ak": ("secondary", "secondary, s11.8", "the paper names the method of each interval"),
    "secondary_losses": ("secondary", "secondary, s11.9", "the losses (i) to (iii)"),
    "secondary_g1": ("secondary", "secondary, s11.10", "never gates"),
    "secondary_f1": ("secondary", "secondary, s11.11", "with the s8.12 note"),
    "secondary_regions": ("secondary", "secondary, s11.12", "design (b), per region"),
    "secondary_far": ("secondary", "secondary, s11.13", "descriptive only"),
    "exploratory_cells": ("exploratory", "exploratory 2", "LTT Hoeffding-Bentkus"),
    "secondary_frontier": ("secondary", "Fig. 2 data", "computed on the T units")}
#: the fields of the results_report record that are copied from ``report`` as they are (sheet 3.11a)
RECORD_FIELDS = ("flags", "duties", "qc12", "check_60db", "cx3", "t_size", "gate_v_first_start",
                 "deviations_last_entry", "deviations_sha256")

# ------------------------------------------------------------------ tracing (sheet 3.2)


class Source(NamedTuple):
    """One result file of this opening: its record kind, its name, the SHA-256 of the record's files map (compared with
    the bytes by x_outcome.results before the file is parsed) and x_cachelist.record_sha256 of the record."""

    kind: str
    file: str
    sha256: str
    record_sha256: str


class LogSource(NamedTuple):
    """A number that the logs hold, no result file: the log, the record and field in words (never a scene ID), and
    x_cachelist.record_sha256 of the record where one record holds it."""

    log: str
    what: str
    record_sha256: Optional[str]


class Line(NamedTuple):
    """One rendered line. ``text`` is scanned by ``check_line``; "{0}", "{1}", ... in it stand for ``quoted``, held
    strings that are printed as they are and never scanned; ``numbers`` are the ids of the numbers that it shows."""

    tag: str  # one of TAGS
    subject: str  # "E1", "H1" to "H5", "headline", "pivot", "row <id>" or "-"
    text: str
    quoted: Tuple[str, ...] = ()
    numbers: Tuple[str, ...] = ()


class Orders(NamedTuple):
    """The four scene orders of ``t_places``: T, the public order, D and the validation order."""

    t: Sequence[str]
    p: Sequence[str]
    d: Sequence[str] = ()
    v: Sequence[str] = ()


_STEP_RE = re.compile(r'(?:"([^"]+)"|([^."\[\]]+))(?:\[([^\[\]]+)\])?')


def num(x):
    """A stored number as a number: "inf" and "-inf" (xrun.jsonable) as float infinities, None kept, every int and float
    as it is. A bool, another text or another type is ValueError."""
    if isinstance(x, str) and x in ("inf", "-inf"):
        return float(x)
    if x is None or (isinstance(x, (int, float)) and not isinstance(x, bool)):
        return x
    raise ValueError(f"a {type(x).__name__} is no stored number")


def _selected(value, text: str) -> bool:
    """Whether a stored field equals the text of a selector."""
    if value is None or isinstance(value, (bool, str)):
        return text == str(value)
    try:
        return isinstance(value, (int, float)) and float(text) == value
    except ValueError:
        return False


def at(doc, path: str):
    """The value at ``path`` in a parsed JSON value. Steps are joined by "."; a step is a key, in double quotes when
    it holds ".", ",", "[" or "]" (timing_subset.9."analytic, s8.11"), and may carry a selector of exactly one list
    element by its fields (rows[row=9,alpha=0.05]; null is written None; numbers compare as stored floats). A missing
    key, no element or two elements is ValueError naming the path and the fault, never the value. Never an index by
    position: a reordered list cannot move a number."""
    def fault(text: str) -> ValueError:
        return ValueError(f"{path!r}: {text}")
    pos, value = 0, doc
    while True:
        m = _STEP_RE.match(path, pos)
        if not m:
            raise fault("no path")
        key, pos = m[1] or m[2], m.end()
        if not isinstance(value, Mapping) or key not in value:
            raise fault(f"no key {key!r}")
        value = value[key]
        if m[3]:
            fields = [f.partition("=") for f in m[3].split(",")]
            if not isinstance(value, list) or not all(eq for _, eq, _ in fields):
                raise fault(f"[{m[3]}] selects from a list by fields")
            found = [x for x in value if all(f in x and _selected(x[f], text) for f, _, text in fields)]
            if len(found) != 1:
                raise fault(f"{len(found)} elements with [{m[3]}]")
            value = found[0]
        if pos == len(path):
            return value
        if path[pos] != ".":
            raise fault("no path")
        pos += 1


def number(read: Mapping[str, object], sources: Mapping[str, Source], nid: str, file: str, path: str) -> dict:
    """{"id", "value", "file", "at", "kind", "sha256", "record_sha256"}: the value as stored, never computed again
    (rail 5)."""
    if file not in read or file not in sources:
        raise ValueError(f"{nid}: {file} is not among the files that were read")
    s = sources[file]
    return {"id": nid, "value": at(read[file], path), "file": file, "at": path, "kind": s.kind, "sha256": s.sha256,
            "record_sha256": s.record_sha256}


def log_number(nid: str, source: LogSource, value) -> dict:
    """{"id", "value", "log", "what", "record_sha256"}."""
    return {"id": nid, "value": value, **source._asdict()}


def derived(nid: str, form: str, inputs: Sequence[str], value) -> dict:
    """{"id", "value", "derived": the formula of DERIVED[form], "from": the ids (or files) that it comes from}. A form
    outside DERIVED is ValueError."""
    if form not in DERIVED:
        raise ValueError(f"{nid}: {form!r} is no derived number of the closed list")
    return {"id": nid, "value": value, "derived": DERIVED[form], "from": list(inputs)}


def file_sources(records: Mapping[str, Mapping], record_sha256: Callable[[Mapping], str]) -> Dict[str, Source]:
    """{file name: Source} over ``records`` = {kind: record of this opening}. timing_verify is left out (its files map
    is flat and names the files of the other timing records). One name in two records is ValueError."""
    out: Dict[str, Source] = {}
    for kind, record in records.items():
        if kind == "timing_verify":
            continue
        for key, f in record["files"].items():
            name = key.rsplit("/", 1)[-1]
            if name in out:
                raise ValueError(f"{name} is named by two records ({out[name].kind}, {kind})")
            out[name] = Source(kind, name, f["sha256"], record_sha256(record))
    return out


def main_paths(read: Mapping[str, object]) -> Dict[str, Tuple[str, str]]:
    """{number id: (file, path)} of every number that the report reads (sheet 3.3). The list is closed; only the
    manual-only SMRs depend on ``read``: they exist where the file says that the category is available."""
    out: Dict[str, Tuple[str, str]] = {}
    f, manual = "table1_rows.json", at(read["table1_rows.json"], "manual_available")
    out["manual_available"] = (f, "manual_available")
    for r, a in MAIN_RUNS:
        x = f"rows[row={r},alpha={a}]"
        out.update({f"windows_per_scene_{r}": (f, f"{x}.windows_per_scene"),
                    f"n_eval_scenes_{r}": (f, f"{x}.n_eval_scenes"),
                    f"kept_fraction_{r}": (f, f"{x}.pooled.kept_fraction"),
                    f"ship_weighted_miss_{r}": (f, f"{x}.pooled.ship_weighted_miss"),
                    f"n_ships_{r}": (f, f"{x}.pooled.n_ships")})
        fields = ("kept_fraction", "smr", "smr_num", "n_ship_bearing",
                  *(("n_ak", "n_units", "n_ship_bearing_all") if w8_ak_rows(r) else ()))
        out.update({f"{n}_{r}_{g}": (f, f"{x}.pooled.{n}_{g}") for n in fields for g in PANELS})
        if manual:
            out.update({f"{i}_{r}_{g}": (f, f"{x}.losses.manual.{n}_{g}") for g in PANELS
                        for i, n in (("manual_smr", "smr"), ("manual_n", "n_ship_bearing"))})
    f = "table1_match.json"
    out.update({n: (f, n) for n in ("r_star", "r_star_set_by", "not_reached", "r_primary_exploratory")})
    for (r, a), (i, level) in itertools.product(MAIN_RUNS, (("r_star", "at_r_star"), ("060", "at_r_secondary"),
                                                            ("070", "at_r_primary"))):
        x = f"rows[row={r},alpha={a}].{level}"
        out.update({f"fp_{i}_{r}": (f, f"{x}.fp_per_scene"), f"reached_{i}_{r}": (f, f"{x}.reached")})
    f = "official_f1.json"
    out.update({n: (f, n) for n in ("c_f1", "n_placeholder_gt")})
    for r in rule_v3.F1_ROWS:
        out.update({f"f1_d_{r}": (f, f"rows[row={r}].f1_d.f1"), f"f1_s_{r}": (f, f"rows[row={r}].f1_s.f1"),
                    f"f1_s_counted_{r}": (f, f"rows[row={r}].f1_s.n_counted"),
                    f"vessel_recall_{r}": (f, f"rows[row={r}].vessel_recall")})
    out["n_placeholder_public_file"] = ("secondary_f1.json", "n_distance_placeholder_public_file")
    f = "e1.json"
    out.update({"e1_category": (f, "category"), "e1_undefined_groups": (f, "undefined_groups"),
                "e1_manual_available": (f, "manual.available")})
    for g in PANELS:
        out.update({f"e1_{n}_{g}": (f, f"groups.{g}.{n}") for n in ("smr", "num", "den", "p95", "ci95", "n_undefined")})
        out.update({f"e1_{n}_{g}": (f, f"pooled.{n}_{g}") for n in ("n_ak", "n_units", "n_ship_bearing",
                                                                    "n_ship_bearing_all")})
        if at(read[f], "manual.available"):
            out.update({f"e1_manual_{i}_{g}": (f, f"manual.groups.{g}.{n}") for i, n in (("smr", "smr"), ("n", "den"))})
    out.update({f"h1_{n}": ("h1.json", n) for n in ("smr_coastal", "num", "den")})
    for h in HYPOTHESES:
        more = ("kept_a", "kept_b", "n_units") if h in OTHER_SCREEN else (
            "fp_a", "fp_b", "delta_blocks", "difference", "n_plus_inf", "both_unreached") if h == "H5" else ()
        out.update({f"{h}_{n}": ("family.json", f"hypotheses.{h}.{n}") for n in (
            "delta", "ci", "p", "n_undefined", "p_holm", "reject", *more)})
    out.update({n.replace(".", "_"): ("decisions.json", n) for n in (
        "gate_v", "g3.proceed", "g3.wording", "k2", "k3", "headline.miss_control", "headline.coastal")})
    f = "timing.json"
    out["stages_label"] = (f, "stages_label")
    for r, k in itertools.product(TIMED_ROWS, PLACES):
        out.update({f"t_{r}_{k}": (f, f"T.{r}.{k}"), f"run_median_{r}_{k}": (f, f"runs.{r}.{k}.median"),
                    f"run_iqr_{r}_{k}": (f, f"runs.{r}.{k}.iqr"),
                    **{f"stage_{r}_{s}_{k}": (f, f"stages.{r}.{s}.{k}") for s in STAGES}})
    f = "e2.json"
    out.update({"e2_level": (f, "e2.level"), "e2_s": (f, "e2.S"), "e2_min_per_scene": (f, "e2.min_per_scene"),
                "e2_per_scene": (f, "e2.per_scene"), "k1_kill": (f, "k1.kill"), "k1_survivors": (f, "k1.survivors"),
                "fastest_learned": (f, "fastest_learned"), "s_row_label": (f, "s_row.label"),
                **{f"g5_{n}": (f, f"g5.{n}") for n in ("two_x_title", "two_x_abstract", "s9_abstract",
                                                       "labelled_secondary")}})
    for r in TIMED_ROWS:
        x = f"s_row.rows.{r}"
        out.update({f"s_row_{r}": (f, f"{x}.S"), f"s_row_min_{r}": (f, f"{x}.min_per_scene"),
                    f"s_row_per_scene_{r}": (f, f"{x}.per_scene")})
        x = f"timing_subset.{r}"
        out.update({f"gflops_{i}_{r}": ("gflops.json", f"{x}.{n}") for i, n in (
            ("total", "total"), ("networks", "networks"), ("analytic", '"analytic, s8.11"'),
            ("beyond", '"beyond s8.11"'))})
    out.update({"network_flops": ("gflops.json", "networks"), "gflops_convention": ("gflops.json", "convention")})
    x = f"entries[design=a,screen=CFAR,form=groupwise,alpha={A},method=crc]"
    out.update({f"n_{n}": ("secondary_designs.json", f"{x}.{n}.n_scenes") for n in ("revisited", "new")})
    return out


# ------------------------------------------------------------------ the log facts (sheet 3.3, 3.7)


def check_60db(item8_t: Mapping[str, Mapping], limit_db: float) -> dict:
    """{"n_t_scenes", "n_above", "max_valid_db"} over the G0-X item 8 details of every T scene (DEC32 item 1): a scene
    counts when the max_valid of any band lies strictly above ``limit_db``; a band without a valid pixel (None) is
    skipped. Count and largest value only. A scene without "bands" is ValueError."""
    if not all("bands" in d for d in item8_t.values()):
        raise ValueError("a T scene without the band values of G0-X item 8")
    tops = [[v for v in (num(b["max_valid"]) for b in d["bands"].values()) if v is not None] for d in item8_t.values()]
    return {"n_t_scenes": len(tops), "n_above": sum(any(v > limit_db for v in t) for t in tops),
            "max_valid_db": max((v for t in tops for v in t), default=None)}


def _timed_day(record: Mapping) -> Optional[dict]:
    """The day on which a kept timing was measured: the innermost carried_from, the first level without one (a record
    kept again nests the earlier carry, scripts/x_timing.py CARRIED); None for a timing of this opening."""
    day = record.get("carried_from")
    while day and day.get("carried_from"):
        day = day["carried_from"]
    return day and {"opening": day["gate_report_sha256"][:12], "utc": day["utc"],
                    "macos_build": day["environment"]["macos"]["build"]}


def log_facts(section: Mapping, gate_sha256: str, *, c2x: Mapping, item8_t: Mapping[str, Mapping], limit_db: float,
              item10: Mapping[str, Mapping], record_sha256: Callable[[Mapping], str]) -> dict:
    """What ``report`` takes from the logs, as plain values: ``section`` = the phase2 section (ctx.log.read()), ``c2x``
    = the phase-1 record c2x, ``item8_t`` = ctx.item8_t, ``limit_db`` = xcfar._DIRECT_POWER_MAX_DB, ``item10`` =
    {"validation", "public": the details of G0-X item 10 of the labels record of the split}, ``record_sha256`` =
    x_cachelist.record_sha256. The keys: "numbers" (t_size, cx3_t, cx3_d, n_60db_above, max_valid_db_t), "t_size", "cx3"
    {"D", "T"}, "check_60db", "sources_logged" {split: names}, "gate_v_accepted" (the approval time or None),
    "gate_v_first_start", "timed_day" {kind: None or {"opening", "utc", "macos_build"}}, "session_file", "kills".
    A missing record is ValueError (x_report refuses before)."""
    def record(kind: str) -> Mapping:
        got = (section.get(kind) or {}).get(gate_sha256)
        if got is None:
            raise ValueError(f"no {kind} record of this opening")
        return got
    sets, events = section.get("t_sets"), [e for e in section.get("events") or [] if e["kind"] == "p2_preconditions"]
    if not sets or not events:
        raise ValueError("no t_sets record or no p2_preconditions event")
    item8, cx3 = check_60db(item8_t, limit_db), {"D": c2x["n_cx3"], "T": len(events[-1]["cx3_scenes"])}
    numbers = [
        log_number("t_size", LogSource("phase2", "t_sets.T_size", record_sha256(sets)), sets["T_size"]),
        log_number("cx3_t", LogSource("phase2", "the length of cx3_scenes of the latest p2_preconditions event",
                                      record_sha256(events[-1])), cx3["T"]),
        log_number("cx3_d", LogSource("phase1", "c2x.n_cx3", record_sha256(c2x)), cx3["D"]),
        *(derived(i, i, ["G0-X item 8, bands.<band>.max_valid of every T scene"], item8[k]) for i, k in (
            ("n_60db_above", "n_above"), ("max_valid_db_t", "max_valid_db")))]
    return {"numbers": {n["id"]: n for n in numbers}, "t_size": sets["T_size"], "cx3": cx3, "check_60db": item8,
            "sources_logged": {s: sorted(d["source_raw"]) for s, d in item10.items()},
            "gate_v_accepted": ((section.get("gate_v_accepted") or {}).get(gate_sha256) or {}).get("approved"),
            "gate_v_first_start": gate_v_first_start(section),
            "timed_day": {k: _timed_day(record(k)) for k in ("timing_session", "timing_cpu")},
            "session_file": record("timing_session")["session_file"], "kills": kills(section)}


# ------------------------------------------------------------------ the wording flags of s13 (sheet 3.5)


def w1_guaranteed(design: str, method: str, form: str, key: str) -> bool:
    """s13.1, s13.6: "guaranteed" for a number only under design "c" with method "crc" and a key of
    calibrate.guaranteed_keys of the form; every other number is "realised" (DEC35 item 3: design (d) too). Another
    design, method or form is ValueError."""
    if design not in DESIGNS or method not in ("crc", "ltt") or form not in xgates.FORMS:
        raise ValueError(f"no design, method or form ({design!r}, {method!r}, {form!r})")
    return design == "c" and method == "crc" and key in calibrate.guaranteed_keys(form == "groupwise")


def w2_e1_verb(category: str, undefined_groups: Sequence[str]) -> dict:
    """s13.2: {"verb": "holds" | "stays near alpha" | "does not hold", "undefined_note": bool}; the note when a group
    has no defined SMR (QC15 (a)). Another category is ValueError."""
    verbs = {"holds": "holds", "approximately holds": "stays near alpha", "fails": "does not hold"}
    if category not in verbs:
        raise ValueError("no E1 category")
    return {"verb": verbs[category], "undefined_note": bool(undefined_groups)}


def w3_matches_open_sea(h2: Mapping) -> bool:
    """s13.3, first sentence: the 95% CI of the H2 Delta lies inside [-0.05, 0.05], both ends included, as stored."""
    m = rule_v3.H2_EQUIVALENCE_MARGIN
    return h2["ci"] is not None and -m <= num(h2["ci"][0]) and num(h2["ci"][1]) <= m


def _direction(h: Mapping, below: Optional[str], above: Optional[str]) -> dict:
    """The cases 1 to 3 of DEC35 item 4: ``below`` and ``above`` are the words for a point below and above 0."""
    delta, rejected = num(h["delta"]), h["reject"] is True
    side = 0 if delta is None else (delta > 0) - (delta < 0)
    low, high = (0, 0) if h["ci"] is None else map(num, h["ci"])
    whole = (low > 0) - (high < 0)
    word = {-1: below, 1: above}.get(side) if rejected and side == whole else None
    return {"case": 1 if word else 2 if rejected else 3, "word": word, "rejected": rejected,
            "disagree": rejected and side * whole < 0}


def w3_kept_direction(h: Mapping) -> dict:
    """s13.3, second sentence, for H2 to H4 (DEC35 item 4): {"case": 1 | 2 | 3, "word": "fewer" | "more" | None,
    "rejected": bool, "disagree": bool}. Case 1: ``reject is True`` and the whole interval on the side of the point
    (ci[1] < 0 "fewer", ci[0] > 0 "more": what S-CFAR keeps); case 2: rejected otherwise, "disagree" when the whole
    interval lies on the other side of 0; case 3: not rejected."""
    return _direction(h, "fewer", "more")


def w4_false_positives(h5: Mapping) -> dict:
    """s13.4 for H5, in the form of ``w3_kept_direction`` (DEC35 items 4 and 5). Case 0: delta "-inf" (row 3 does not
    reach r*); case 1 ("reduces"): rejected with delta < 0 and ci[1] < 0; cases 2 and 3 as there."""
    out = _direction(h5, "reduces", None)
    return {**out, "case": 0, "word": None, "disagree": False} if num(h5["delta"]) == float("-inf") else out


def w5_speed(level: str) -> dict:
    """s13.5 and G5: xgates.g5(level) with "level", "two_x" (primary only) and "label" ("secondary" at that level, else
    None)."""
    g5 = xgates.g5(level)
    return {**g5, "level": level, "two_x": g5["two_x_title"],
            "label": "secondary" if g5["labelled_secondary"] else None}


def w7_scope(design: str) -> str:
    """s13.7: where the locations of a design lie: "revisited and new locations" for a and d_a, "new locations" for b
    and d_b, new for calibration only for b_prime. Another design is ValueError."""
    both, new = "revisited and new locations", "new locations"
    words = {"a": both, "d_a": both, "b": new, "d_b": new,
             "b_prime": f"{new} for calibration only (the learned screens and the detector were trained on D, which "
                        "may share locations with T)"}
    if design not in words:
        raise ValueError(f"no scope for design {design!r}")
    return words[design]


def w8_ak_rows(row: str) -> bool:
    """s13.8: True for the S-CFAR rows 7, 8, 9 and 9b and for "E1": their rates are over scorable ship-bearing
    sub-images and carry the always-kept shares."""
    return row in (*CFAR_ROWS, "E1")


def k3_pivot(k3: bool, row5: Mapping, h2: Mapping, h3: Mapping) -> Optional[dict]:
    """None without K3; else (DEC29 item 3, DEC35 item 4) {"open_sea", "coastal": "above" | "below" | "equal to" | None
    (undefined): the realised SMR of row 5 (its ``pooled`` dict) beside 0.05, the stored float; "h2_h3": True when H2
    and H3 are both in case 1 with "more" (S-CFAR keeps more, so the learned screen keeps fewer)}."""
    if not k3:
        return None
    out: dict = {}
    for g in PANELS:
        smr = num(row5[f"smr_{g}"])
        out[g] = None if smr is None else "above" if smr > A else "below" if smr < A else "equal to"
    return {**out, "h2_h3": all(w3_kept_direction(h)["word"] == "more" for h in (h2, h3))}


def make_flags(read: Mapping[str, object], t_size: int) -> dict:
    """{"w1", "w2", "w3", "w4", "w5", "w7", "w8", "w9", "k3_pivot"} of the parsed files: the allowed words and values
    (sheet 3.11a). w2 also holds "h1_rejected" and the two conditions of the headline (decisions.json), w3 one entry per
    hypothesis H2 to H4 and "matches", w7 the scopes and the held counts of revisited and new T scenes."""
    e1, h = read["e1.json"], read["family.json"]["hypotheses"]
    decisions, designs = read["decisions.json"], "entries[design=a,screen=CFAR,form=groupwise,alpha={},method=crc].{}"
    five = at(read["table1_rows.json"], f"rows[row=5,alpha={A}].pooled")
    return {
        "w1": {"design_c": {f: [k for k in calibrate.guaranteed_keys(True) if w1_guaranteed("c", "crc", f, k)]
                            for f in xgates.FORMS}},
        "w2": {"category": e1["category"], **w2_e1_verb(e1["category"], e1["undefined_groups"]),
               "h1_rejected": h["H1"]["reject"] is True,
               "headline": {k: decisions["headline"][k] is True for k in ("miss_control", "coastal")}},
        "w3": {"matches": w3_matches_open_sea(h["H2"]), **{i: w3_kept_direction(h[i]) for i in OTHER_SCREEN}},
        "w4": w4_false_positives(h["H5"]), "w5": w5_speed(at(read["e2.json"], "e2.level")),
        "w7": {"scopes": {d: w7_scope(d) for d in DESIGNS if d != "c"}, "t_size": t_size,
               **{n: at(read["secondary_designs.json"], designs.format(A, n) + ".n_scenes") for n in (
                   "revisited", "new")}},
        "w8": {"rows": [r for r in (*rule_v3.TABLE_ROWS, "E1") if w8_ak_rows(r)]},
        "w9": {"table1": read["table1_rows.json"]["manual_available"], "e1": e1["manual"]["available"]},
        "k3_pivot": k3_pivot(decisions["k3"] is True, five, h["H2"], h["H3"])}


#: flags that allow no claim but "not guaranteed" on a line of tag "secondary" (x_report.py check-text)
NO_FLAGS: Mapping[str, object] = {
    "w1": {"design_c": {}}, "w2": {"verb": None, "h1_rejected": False,
                                   "headline": {"miss_control": False, "coastal": False}},
    "w3": {"matches": False, **{h: {"case": 3, "word": None, "rejected": False} for h in OTHER_SCREEN}},
    "w4": {"case": 3, "word": None, "rejected": False}, "w5": {"two_x": False}, "k3_pivot": None}

# ------------------------------------------------------------------ claims and the line check (sheet 3.6)

#: every claim sentence that the report can make
CLAIMS: Mapping[str, str] = {
    "not guaranteed": "not guaranteed",  # entry 1, PLAN column 3: every tag
    **{f"E1 {v}": f"E1 {v}" for v in ("holds", "stays near alpha", "does not hold")},  # s13.2
    "rejected": "rejected under Holm", "not rejected": "not rejected under Holm",
    "matches": "S-CFAR matches the learned screen in open sea",  # s13.3
    **{f"{h} {w}": f"S-CFAR keeps {w} windows than {screen} {where}" for h, (screen, where) in OTHER_SCREEN.items()
       for w in ("fewer", "more")},
    "H5 reduces": "row 9 reduces false positives at matched recall relative to row 3",  # s13.4
    "row 3 unreached": "row 3 does not reach r*; row 9 does",  # DEC35 item 5
    "headline miss control": "the calibrated miss control holds in both groups",  # s9
    "headline coastal": "marginal CRC under-covers coastal units",
    **{f"pivot {g} {w}": f"the realised SMR of row 5 is {w} 0.05 in the {GROUP_WORDS[g]} group" for g in PANELS
       for w in ("above", "below", "equal to")},  # DEC29 item 3
    "pivot H2 H3": "row 5 keeps fewer windows than the CFAR screen (H2 and H3, both rejected under Holm)",
    "2x": 'the title and the abstract may say "2x"',  # s13.5, G5
    "design (c)": "guaranteed in expectation under design (c)"}  # s13.1
#: {key: pattern}: what no text outside a claim sentence may hold (a closed list)
REFUSED: Mapping[str, str] = {
    **{f"{s}*": rf"\b{s}\w*" for s in (
        "guarantee", "reject", "significan", "lower", "higher", "exceed", "outperform", "beat", "reduc", "decreas",
        "increas", "improv", "double", "tripl", "equal", "similar", "under-cover", "over-cover", "undercover",
        "overcover")},
    **{w: rf"\b{w}\b" for w in (
        "fewer", "more", "less", "smaller", "larger", "greater", "faster", "slower", "better", "worse", "twice", "half",
        "halves", "same", "identical", "indistinguishable", "comparable", "equivalent", "on par", "match", "matches",
        "hold", "holds", "met", "as a whole")},
    "bound": r"\bbound(?:s|ed)?\b", "holdout": r"\bhold-?out\b",
    **{f"{w} alpha": rf"\b{w}\s+alpha\b" for w in ("near", "below", "above", "within", "under", "at most")},
    "fold": r"\b(?:\d+(?:\.\d+)?|[a-z]+)-?fold\b",  # 10-fold, twofold; "fold" alone is a design (d) word
    "2x": r"\d\s?x(?!\w)", "times": r"\d\s?times\b", "x2": r"(?<![A-Za-z0-9-])x\s?\d",
    "times sign": r"\u00d7|\\times(?![A-Za-z])"}  # the author, 19 Dec 2026: for drafts; the report itself is ASCII
#: refused on the tag design_c only: the spread over the 200 splits is no interval (s13.1)
REFUSED_DESIGN_C: Mapping[str, str] = {"95% CI": r"\b95\s?% ci\b", "confidence interval": r"\bconfidence intervals?\b"}
_CLAIM_KEYS = {s: k for k, s in CLAIMS.items()}
_CLAIM_RE = re.compile("|".join(map(re.escape, sorted(_CLAIM_KEYS, key=len, reverse=True))))  # the longest first


def allowed_claims(tag: str, subject: str, flags: Mapping) -> FrozenSet[str]:
    """The keys of CLAIMS that the flag of this subject allows on a line of this tag; never the union over subjects. An
    unknown tag is ValueError."""
    if tag not in TAGS:
        raise ValueError(f"no tag {tag!r}")
    w2, w3, w4, pivot = flags["w2"], flags["w3"], flags["w4"], flags["k3_pivot"]
    out = {"not guaranteed"}
    if tag == "e1" and subject == "E1" and w2["verb"]:
        out.add(f"E1 {w2['verb']}")
    elif tag == "holm" and subject in HYPOTHESES:
        h = {"H5": w4, **{i: w3[i] for i in OTHER_SCREEN}}.get(subject, {"word": None})
        rejected = w2["h1_rejected"] if subject == "H1" else h["rejected"]
        out.add("rejected" if rejected else "not rejected")
        out |= {f"{subject} {h['word']}"} if h["word"] else set()
        out |= {"matches"} if subject == "H2" and w3["matches"] else set()
        out |= {"row 3 unreached"} if subject == "H5" and w4["case"] == 0 else set()
    elif tag == subject == "headline":
        out |= {f"headline {k.replace('_', ' ')}" for k, yes in w2["headline"].items() if yes}
    elif tag == subject == "pivot" and pivot:
        out |= {f"pivot {g} {pivot[g]}" for g in PANELS if pivot[g]} | ({"pivot H2 H3"} if pivot["h2_h3"] else set())
    elif tag == "speed" and subject == "row 9" and flags["w5"]["two_x"]:
        out.add("2x")
    elif tag == "design_c" and any(flags["w1"]["design_c"].values()):
        out.add("design (c)")
    return frozenset(out)


def _methods(ak: Mapping) -> Dict[str, List[str]]:
    """{per_region_method of secondary_ak.json: the runs that use it}, in file order (DEC34)."""
    runs = [("E1", ak["e1"]), *((f"row {x['row']}" + ("" if x["alpha"] is None else f" at {x['alpha']!r}"), x)
                                for x in ak["runs"]),
            *((f"nominal Pfa {x['pfa']!r} of design {x['design']}", x) for x in ak["nominal"])]
    out: Dict[str, List[str]] = {}
    for name, x in runs:
        out.setdefault(x["per_region_method"], []).append(name)
    return out


def _logged(facts: Mapping) -> str:
    """The source names that G0-X item 10 logged, per split, as one held string in ASCII."""
    return _escaped("; ".join(f"{s}: {', '.join(x)}" for s, x in facts["sources_logged"].items()))


def quotables(read: Mapping[str, object], facts: Mapping, deviations: Mapping, qc12: Mapping
              ) -> Dict[str, FrozenSet[str]]:
    """{tag: the held strings that a line of the tag may quote}: duty = the titles of ``deviations`` and the QC12 lines,
    both after t_places; gflops = the lines of the convention; e1 = the E1 category; speed and table = the E2 level;
    secondary = the per_region_method strings of secondary_ak.json and FRONTIER_NAME; header = the logged source names
    (``_logged``)."""
    level = frozenset({at(read["e2.json"], "e2.level")})
    return {"duty": frozenset({*(e[1] for e in deviations["entries"]), *qc12["lines"]}),
            "gflops": frozenset(read["gflops.json"]["convention"].split("\n")),
            "e1": frozenset({read["e1.json"]["category"]}), "speed": level, "table": level,
            "secondary": frozenset({*_methods(read["secondary_ak.json"]), FRONTIER_NAME}),
            "header": frozenset({_logged(facts)})}


def line_faults(line: Line, flags: Mapping, quotable: Mapping[str, FrozenSet[str]]) -> List[str]:
    """The keys of everything in ``line`` that its tag, its subject and ``flags`` do not allow, [] for a good line:
    "quoted" (a quoted string that is not held for the tag), a key of CLAIMS, a key of REFUSED, "two hypotheses"."""
    allowed = allowed_claims(line.tag, line.subject, flags)
    faults = ["quoted"] if set(line.quoted) - quotable.get(line.tag, frozenset()) else []
    faults += [k for k in dict.fromkeys(_CLAIM_KEYS[s] for s in _CLAIM_RE.findall(line.text)) if k not in allowed]
    rest = _CLAIM_RE.sub(" ", line.text)
    refused = {**REFUSED, **(REFUSED_DESIGN_C if line.tag == "design_c" else {})}
    faults += [k for k, p in refused.items() if re.search(p, rest, re.IGNORECASE)]
    return faults + (["two hypotheses"] if len(set(re.findall(r"\bH[1-5]\b", rest))) > 1 else [])


def check_line(line: Line, flags: Mapping, quotable: Mapping[str, FrozenSet[str]]) -> None:
    """ValueError naming the key, the tag and the subject (never the text) for the first fault of ``line_faults``."""
    faults = line_faults(line, flags, quotable)
    if faults:
        raise ValueError(f"{faults[0]!r} is not allowed on a line of tag {line.tag!r} and subject {line.subject!r}")


# ------------------------------------------------------------------ the duties, DEVIATIONS.md and QC12 (sheet 3.7)


def deviation_entry_texts(text: str) -> List[Tuple[Optional[int], str]]:
    """The entries of DEVIATIONS.md in file order, repeats kept: (number, text) from each line that starts "**N." (the
    rule of x_tcachelist.deviation_entry_numbers) to the next such line or the end; the text before the first entry is
    numbered None. The texts joined give ``text``."""
    out: List[Tuple[Optional[int], List[str]]] = [(None, [])]
    for line in text.splitlines(keepends=True):
        m = re.match(r"\*\*(\d+)\.", line)
        if m:
            out.append((int(m[1]), []))
        out[-1][1].append(line)
    return [(n, "".join(x)) for n, x in out]


def qc12_lines(text: str) -> dict:
    """{"n_markers", "in_form", "lines"} of one piece of text: the lines equal to QC12_BEGIN or QC12_END after rstrip()
    are its markers; in form with no marker, or with exactly BEGIN then END and at least one line that is not blank
    between them, and ``lines`` are those between."""
    lines = text.splitlines()
    marks = [k for k, x in enumerate(lines) if x.rstrip() in (QC12_BEGIN, QC12_END)]
    pair = [lines[k].rstrip() for k in marks] == [QC12_BEGIN, QC12_END] and any(
        x.strip() for x in lines[marks[0] + 1:marks[1]])
    return {"n_markers": len(marks), "in_form": pair or not marks,
            "lines": lines[marks[0] + 1:marks[1]] if pair else []}


def opening_prefix(data: bytes, sha256: str) -> Optional[int]:
    """The length of the prefix of ``data`` whose SHA-256 is ``sha256``, or None: the file as it stood, if it was only
    appended to since. One pass; a prefix may end just before or just after a newline, or at the end."""
    digest, length = hashlib.sha256(), 0
    for piece in re.split(rb"(\n)", data):
        digest.update(piece)
        length += len(piece)
        if digest.hexdigest() == sha256:
            return length
    return None


def qc12_state(data: bytes, guard_open: Mapping[str, Mapping], orders: Orders) -> dict:
    """The published values of QC12 (DEC35 item 8) from the bytes of DEVIATIONS.md and the guard_open records {gate
    report SHA-256: record}: {"record": the field qc12 of sheet 3.11a, "lines": the copied lines after t_places,
    "notes": the sentences for what was not copied}. The text searched is the file as it stood at the first opening;
    the lines are copied when exactly one entry of it holds marker lines and it is in form. With no matching prefix
    n_markers and n_entries are None (not known)."""
    gate, first = min(guard_open.items(), key=lambda x: x[1]["utc"])
    end = opening_prefix(data, first["deviations"]["sha256"])
    record = {"entry": None, "n_markers": None, "n_entries": None, "n_lines": 0, "prefix_found": end is not None,
              "opening": gate[:12], "later": []}
    if end is None:
        return {"record": record, "lines": [], "notes": [
            "DEVIATIONS.md changed other than by appending since the first opening; values not copied"]}
    seen = data[:end].decode("utf-8")
    marked = [(n, x) for n, x in ((n, qc12_lines(t)) for n, t in deviation_entry_texts(seen)) if x["n_markers"]]
    record.update(n_markers=sum(x["n_markers"] for _, x in marked), n_entries=len(marked))
    start, lines, notes = 0, [], []
    for n, t in deviation_entry_texts(data.decode("utf-8")):
        if qc12_lines(t[max(0, len(seen) - start):])["n_markers"]:
            record["later"].append(n)
        start += len(t)
    if len(marked) == 1 and marked[0][1]["in_form"] and marked[0][0] is not None:
        lines = [t_places(x, *orders) for x in marked[0][1]["lines"]]
        record.update(entry=marked[0][0], n_lines=len(lines))
    else:
        notes.append(f"QC12: {record['n_markers']} marker lines in {record['n_entries']} entries of DEVIATIONS.md as "
                     "it stood at the first opening; values not copied")
    if record["later"]:
        notes.append(f"entry {record['later'][0]}, text after the first opening: not copied")
    return {"record": record, "lines": lines, "notes": notes}


def deviations_state(data: bytes, entries: Mapping[int, Mapping], numbers: Sequence[int], orders: Orders) -> dict:
    """The list of s0.2: {"sha256": of ``data``, "last": the largest number, "entries": [[number, title after t_places,
    how many entries carry the number], ...] in file order, each number once}. ``entries`` = xexit.deviations_entries,
    ``numbers`` = x_tcachelist.deviation_entry_numbers of the same text; numbers that differ are ValueError."""
    if set(numbers) != set(entries) or not numbers:
        raise ValueError("DEVIATIONS.md has no entry, or its two readings give other entry numbers")
    return {"sha256": hashlib.sha256(data).hexdigest(), "last": max(numbers),
            "entries": [[n, t_places(entries[n]["title"], *orders), numbers.count(n)] for n in dict.fromkeys(numbers)]}


def duties(report: Mapping) -> List[str]:
    """list(DUTY_NAMES) when ``report`` (the content of phase2_results.json) meets every duty; the first one that it
    misses is ValueError: the renderer is wrong then, not the data."""
    blocks = [b for s in report["sections"] for b in s["blocks"]]
    lines = [x for b in blocks for x in b["lines"]]
    shown = [set(x["numbers"]) for x in lines]
    flags, qc12 = report["flags"], report["qc12"]

    def said(text: str) -> bool:
        return any(text in x["text"] for x in lines)

    def quoted(tag: str) -> List[str]:
        return [x["quoted"][0] for b in blocks if b["kind"] == "fenced" for x in b["lines"] if x["tag"] == tag]

    def together(pairs: Mapping[str, Sequence[str]]) -> bool:
        """Every number of ``pairs`` is shown, and each line that shows it shows its companions too."""
        return all(any(i in s for s in shown) and all(s >= set(more) for s in shown if i in s)
                   for i, more in pairs.items())

    speeds = {"e2_s": ("e2_min_per_scene", "e2_max_per_scene"),
              **{f"s_row_{r}": (f"s_row_min_{r}", f"s_row_max_{r}") for r in TIMED_ROWS}}
    rates = [f"{r}_{g}" for r, _ in MAIN_RUNS for g in PANELS]
    met = (
        said(LOCAL_LINE), said(LABELLED_SET), said(DATA_PARAGRAPH),
        [x for b in blocks if b["kind"] == "titles" for x in b["lines"]] == [
            _plain(x) for x in _title_lines(report["deviations"])],
        said(S8_12_NOTE),
        any(x["text"].startswith(("QC12: ", "DEVIATIONS.md changed ")) for x in lines) and len(
            quoted("duty")) == qc12["n_lines"],
        None not in report["cx3"].values() and together({"cx3_d": ("cx3_t",)}),
        said(S8_11_LINE), "\n".join(quoted("gflops")) == report["numbers"]["gflops_convention"]["value"],
        together({"n_60db_above": ("max_valid_db_t", "t_size")}), said("folds_infeasible"),
        all(said(K_CONSEQUENCE[k["field"][:2]]) for k in report["kills"]), said(NNPACK_NOTE),
        together(speeds) and all(x["tag"] in ("speed", "table") and x["quoted"] == [flags["w5"]["level"]]
                                 for x in lines if set(x["numbers"]) & set(speeds)),
        together({**{f"smr_{r}_{g}": (f"ak_share_{r}_{g}",) for r in CFAR_ROWS for g in PANELS},
                  **{f"e1_smr_{g}": (f"e1_ak_share_{g}",) for g in PANELS}}),
        (not flags["w9"]["table1"] or together({f"smr_{i}": (f"manual_smr_{i}",) for i in rates}))
        and (not flags["w9"]["e1"] or together({f"e1_smr_{g}": (f"e1_manual_smr_{g}",) for g in PANELS}))
        and all("manual-only SMR" in x["text"] for x in lines
                if any(i.startswith(("smr_", "e1_smr_")) for i in x["numbers"])))
    for name, good in zip(DUTY_NAMES, met, strict=True):
        if not good:
            raise ValueError(f"the report misses the duty {name!r}")
    return list(DUTY_NAMES)


# ------------------------------------------------------------------ the report (sheet 3.8)

_WIDTH, _CUT = 120, " \\"  # the md width; the mark of a cut line
_PIECE = _WIDTH - len(_CUT)  # 118


def _escaped(text: str) -> str:
    """``text`` with every non-ASCII character as its escape: \\uXXXX, above U+FFFF \\UXXXXXXXX."""
    return "".join(c if c.isascii() else f"\\u{ord(c):04x}" if ord(c) <= 0xffff else f"\\U{ord(c):08x}" for c in text)


def wrap_quoted(line: str) -> List[str]:
    """One rendered line of a quoted text as md lines: ``_escaped``, then pieces of at most 118 characters, never cut
    inside an escape, every piece but the last followed by a space and a backslash."""
    pieces = [""]
    for token in re.findall(r"\\u[0-9a-f]{4}|\\U[0-9a-f]{8}|.", _escaped(line), re.DOTALL):
        if len(pieces[-1]) + len(token) > _PIECE:
            pieces.append("")
        pieces[-1] += token
    return [*(x + _CUT for x in pieces[:-1]), pieces[-1]]


def unwrap_quoted(lines: Sequence[str]) -> str:
    """The inverse of ``wrap_quoted`` over the md lines of one or more stored lines (joined by newlines)."""
    text = "".join(x[:-len(_CUT)] if x.endswith(_CUT) else x + "\n" for x in lines)[:-1]
    return re.sub(r"\\u([0-9a-f]{4})|\\U([0-9a-f]{8})", lambda m: chr(int(m[1] or m[2], 16)), text)


_ID_RE = re.compile(r"<(\w+)(?:\.(\w+))?>")


def _show(value) -> str:
    """A stored value as the md prints it: floats by repr (every digit), None "undefined"."""
    if value is None:
        return "undefined"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        if all(isinstance(x, str) and x not in ("inf", "-inf") for x in value):
            return ", ".join(value) or "none"
        return f"[{', '.join(map(_show, value))}]"
    return value if isinstance(value, str) else repr(value)


def _line(numbers: Mapping, tag: str, subject: str, template: str, quoted: Sequence[str] = (),
          also: Sequence[str] = ()) -> Line:
    """The line of ``template``: each "<id>" or "<id.field>" in it becomes the value of that number, and the line names
    the number; ``also`` are ids that the line shows in another way."""
    ids = []

    def put(m) -> str:
        ids.append(m[1])
        value = numbers[m[1]]["value"]
        return _show(value[m[2]] if m[2] else value)
    text = _ID_RE.sub(put, template)
    return Line(tag, subject, text, tuple(quoted), tuple(dict.fromkeys([*ids, *also])))


def _plain(line: Line) -> dict:
    """A line as phase2_results.json holds it."""
    return {**line._asdict(), "quoted": list(line.quoted), "numbers": list(line.numbers)}


def _share(n_ak: int, n_units: int, n_ship_bearing: int, n_ship_bearing_all: int) -> dict:
    """The two always-kept shares with their counts (s13.8; DEC35 item 6); None with a zero denominator."""
    out = n_ship_bearing_all - n_ship_bearing
    return {"n_ak": n_ak, "n_units": n_units, "share_all": n_ak / n_units if n_units else None, "n_left_out": out,
            "n_ship_bearing_all": n_ship_bearing_all,
            "share_left_out": out / n_ship_bearing_all if n_ship_bearing_all else None}


def _summary(values: Sequence[float]) -> dict:
    """The seconds of one row over the timing places (DEC35 item 9)."""
    return {"median": evaluate.median_iqr(values)["median"], "min": min(values), "max": max(values)}


def _largest(per_scene: Mapping[str, float]) -> dict:
    """The largest per-scene speedup and its place, the smallest place on a tie."""
    place = min(per_scene, key=lambda k: (-per_scene[k], int(k)))
    return {"value": per_scene[place], "place": int(place)}


def _stage_iqrs(runs: Sequence[Mapping], numbers: Mapping, session_file: str) -> List[dict]:
    """The interquartile range of every stage, row and place over the run lines of the session (s11.7); their median
    must be the stage median that timing.json holds."""
    values: Dict[tuple, list] = {}
    for x in runs:
        if x["kind"] == "run":
            for s in STAGES:
                values.setdefault((x["row"], s, str(x["place"])), []).append(x[s])
    out = []
    for r, s, k in itertools.product(TIMED_ROWS, STAGES, PLACES):
        held, got = f"stage_{r}_{s}_{k}", values.get((r, s, k))
        stat = evaluate.median_iqr(got) if got else None
        if stat is None or stat["median"] != numbers[held]["value"]:
            raise ValueError(f"{held}: the session file gives another stage median than timing.json")
        out.append(derived(f"stage_iqr_{r}_{s}_{k}", "stage_iqr_<row>_<stage>_<k>", [session_file, held], stat["iqr"]))
    return out


def _numbers(read: Mapping[str, object], sources: Mapping[str, Source], facts: Mapping) -> Dict[str, dict]:
    """{id: number}: every number of ``main_paths``, of the logs and of the closed list DERIVED."""
    out = {i: number(read, sources, i, f, p) for i, (f, p) in main_paths(read).items()}
    out.update(facts["numbers"])

    def values(ids: Sequence[str]) -> list:
        return [out[i]["value"] for i in ids]
    more = _stage_iqrs(read[facts["session_file"]], out, facts["session_file"])
    for g in PANELS:
        for r in CFAR_ROWS:
            ids = [f"{n}_{r}_{g}" for n in ("n_ak", "n_units", "n_ship_bearing", "n_ship_bearing_all")]
            more.append(derived(f"ak_share_{r}_{g}", "ak_share_<row>_<G>", ids, _share(*values(ids))))
        ids = [f"e1_{n}_{g}" for n in ("n_ak", "n_units", "n_ship_bearing", "n_ship_bearing_all")]
        more.append(derived(f"e1_ak_share_{g}", "e1_ak_share_<G>", ids, _share(*values(ids))))
    for r in TIMED_ROWS:
        for name, ids in (("seconds", [f"t_{r}_{k}" for k in PLACES]),
                          ("screen_seconds", [f"stage_{r}_screen_{k}" for k in PLACES])):
            more.append(derived(f"{name}_{r}", f"{name}_<row>", ids, _summary(values(ids))))
        (per,) = values([f"s_row_per_scene_{r}"])
        more.append(derived(f"s_row_max_{r}", "s_row_max_<row>", [f"s_row_per_scene_{r}"], _largest(per)))
    more.append(derived("e2_max_per_scene", "e2_max_per_scene", ["e2_per_scene"],
                        _largest(out["e2_per_scene"]["value"])))
    for r in rule_v3.F1_ROWS:
        f1_d = at(read["official_f1.json"], f"rows[row={r}].f1_d")
        n = {why: len(x) for why, x in {**f1_d["unscored"], "all_dropped": f1_d["all_dropped"]}.items()}
        more.append(derived(f"unscored_{r}", "unscored_<row>", ["official_f1.json", "t_size"], {
            **n, "scored": facts["t_size"] - n["no_prediction"] - n["no_ground_truth"]}))
    out.update({x["id"]: x for x in more})
    return out


Block = Tuple[str, List[Line]]  # ("list" | "table" | "titles" | "fenced", lines)


def _ak(i: str, numbers: Mapping) -> str:
    """The template of the always-kept shares of a rate (s13.8)."""
    all_, out = ("no units" if numbers[i]["value"][k] is None else f"share <{i}.{k}>" for k in (
        "share_all", "share_left_out"))
    return (f"; always kept <{i}.n_ak> of <{i}.n_units> sub-images of the group ({all_}); left out of the rate "
            f"<{i}.n_left_out> of <{i}.n_ship_bearing_all> ship-bearing sub-images of the group ({out})")


def _manual(available: bool, smr: str, n: str) -> str:
    """The template of the manual-only SMR beside a primary SMR (s9, s13.9)."""
    return (f"; manual-only SMR <{smr}> (of <{n}>)" if available else
            "; manual-only SMR unavailable (no row has the source manual, G0-X item 10)")


def _row_rate(r: str, g: str, numbers: Mapping, flags: Mapping) -> str:
    """The template of the SMR of row ``r`` in group ``g``."""
    ak = w8_ak_rows(r)
    return (f"SMR <smr_{r}_{g}> (<smr_num_{r}_{g}> of <n_ship_bearing_{r}_{g}>"
            + (", over scorable ship-bearing sub-images)" if ak else " ship-bearing sub-images)")
            + _manual(flags["w9"]["table1"], f"manual_smr_{r}_{g}", f"manual_n_{r}_{g}")
            + (_ak(f"ak_share_{r}_{g}", numbers) if ak else ""))


def _scope(n: Mapping, flags: Mapping, facts: Mapping, opening: str, go_ahead: Optional[str]) -> List[Block]:
    say, start = partial(_line, n), facts["gate_v_first_start"]
    out = [say("header", "-", f"Opening {opening} (the first 12 digits of the SHA-256 of its gate report); analysis "
                              "rule version 4.0; every number is read from the files and records that "
                              f"{RESULTS_JSON} names, or derived from them where it says so"),
           say("duty", "-", LOCAL_LINE), say("duty", "-", LABELLED_SET), say("data", "-", DATA_PARAGRAPH),
           say("header", "-", "Detection and kept windows: on the <t_size> T scenes of the public split; calibration: "
                              "on the D and T scenes of the xView3-SAR validation and public splits"),
           say("duty", "-", "C-X3 scenes (s14): <cx3_d> of D and <cx3_t> of T"),
           say("header", "-", "Gate V: not passed; accepted as a deviation, approval of the author "
                              f"{facts['gate_v_accepted']}; it counts as passed for every later step"
               if facts["gate_v_accepted"] else "Gate V: <gate_v>", also=("gate_v",)),
           say("header", "-", "G3 (rule line 344): proceed <g3_proceed>; K2: kill <k2>; K3: pivot <k3>")]
    if start:
        where = f"{start['source']} of opening {start['opening']}" if start["opening"] else start["source"]
        out.append(say("header", "-", f"Outcome data were seen from {start['utc']} on, the first start of gate V "
                                      f"({where}); a killed run leaves no record, so the author's own note of the time "
                                      "can be earlier"))
    for k in facts["kills"]:
        rule = k["field"][:2]
        out.append(say("header", "-", f"{rule.upper()} kill recorded in opening {k['opening']} at {k['utc']}; its "
                                      f"consequence (rule section 12): {K_CONSEQUENCE[rule]}"))
    if go_ahead:
        out.append(say("header", "-", f"The work after the kill runs with the author's go-ahead of {go_ahead}"))
    if not all(flags["w9"].values()):
        out.append(say("header", "-", "The manual-only SMR is unavailable: no row has the source manual; the source "
                                      "values that G0-X item 10 logged are {0}", (_logged(facts),)))
    return [("list", out)]


def _kept_line(h: str, n: Mapping, tag: str, end: str = "") -> Line:
    """The numbers of H2, H3 or H4."""
    screen, where = OTHER_SCREEN[h]
    return _line(n, tag, h, f"{h}: delta <{h}_delta> (kept fraction of S-CFAR minus that of {screen}, {where}), 95% CI "
                            f"<{h}_ci>, p <{h}_p>, Holm p <{h}_p_holm>, undefined replicates <{h}_n_undefined>; kept "
                            f"sub-images: S-CFAR <{h}_kept_a>, {screen} <{h}_kept_b>, of <{h}_n_units>{end}",
                 also=(f"{h}_reject",))


def _headline(n: Mapping, flags: Mapping) -> List[Block]:
    pivot = flags["k3_pivot"]
    if not pivot:
        said = [CLAIMS[f"headline {k.replace('_', ' ')}"] for k, yes in flags["w2"]["headline"].items() if yes]
        also = ("headline_miss_control", "headline_coastal")
        return [("list", [_line(n, "headline", "headline", x, also=also) for x in said or [
            "No headline sentence: the E1 category and the test of H1 allow none"]])]
    say = partial(_line, n, "pivot", "pivot")
    out = [say("K3 pivot (rule line 348): the calibrated learned screen leads, row 5 at the 5 percent limit; the "
               "classifier was trained on D, which may share locations with T", also=("k3",)),
           say("row 5: kept fraction <kept_fraction_5> of all sub-images")]
    for g in PANELS:
        verdict = (CLAIMS[f"pivot {g} {pivot[g]}"] if pivot[g] else
                   f"the realised SMR of row 5 is undefined in the {GROUP_WORDS[g]} group")
        out.append(say(f"{verdict}: {_row_rate('5', g, n, flags)}; kept fraction <kept_fraction_5_{g}>"))
    if pivot["h2_h3"]:
        return [("list", [*out, say(CLAIMS["pivot H2 H3"], also=("H2_reject", "H3_reject"))])]
    return [("list", [*out, say(K3_FALLBACK), *(_kept_line(h, n, "pivot") for h in ("H2", "H3"))])]


def _e1(n: Mapping, flags: Mapping) -> List[Block]:
    say, w2 = partial(_line, n), flags["w2"]
    out = [say("e1", "E1", f"{CLAIMS['E1 ' + w2['verb']]} (S-CFAR, group-wise CRC at alpha 0.05, design (b): "
                           f"{flags['w7']['scopes']['b']}; realised on D and T); recorded category: {{0}}",
               (w2["category"],), ("e1_category",))]
    if w2["undefined_note"]:
        out.append(say("e1", "E1", "no defined SMR (no scorable ship-bearing sub-image) in: <e1_undefined_groups>"))
    for g in PANELS:
        out.append(say("e1", "E1", f"{GROUP_WORDS[g]}: SMR <e1_smr_{g}> (<e1_num_{g}> of <e1_den_{g}>, over scorable "
                                   f"ship-bearing sub-images); 95th percentile of the bootstrap <e1_p95_{g}>; 95% CI "
                                   f"<e1_ci95_{g}>; undefined replicates <e1_n_undefined_{g}>"
                       + _manual(flags["w9"]["e1"], f"e1_manual_smr_{g}", f"e1_manual_n_{g}")
                       + _ak(f"e1_ak_share_{g}", n)))
    out.append(say("e1", "H1", "H1 (S-CFAR, marginal CRC at alpha 0.05, design (b)): coastal SMR <h1_smr_coastal> "
                               "(<h1_num> of <h1_den>, over scorable ship-bearing sub-images; the always-kept "
                               "sub-images are those of E1)", also=("e1_ak_share_coastal",)))
    return [("list", out)]


def _verdict(h: str, flag: Mapping, matches: bool = False) -> str:
    """The end of a Holm line: DEC35 items 4 and 5."""
    out = "; " + CLAIMS["rejected" if flag["rejected"] else "not rejected"]
    if flag["case"] == 0:
        out += f"; {CLAIMS['row 3 unreached']}"
    elif flag["case"] == 1:
        out += f": {CLAIMS[h + ' ' + flag['word']]}"
    elif flag["case"] == 2:
        out += ("; point and interval disagree in sign" if flag["disagree"] else "") + "; no direction stated"
    return out + (f"; {CLAIMS['matches']} (the interval lies inside [-0.05, 0.05])" if matches else "")


def _holm(n: Mapping, flags: Mapping) -> List[Block]:
    say, w3 = partial(_line, n), flags["w3"]
    h1 = CLAIMS["rejected" if flags["w2"]["h1_rejected"] else "not rejected"]
    nine, three = ("not reached" if n[f"H5_fp_{x}"]["value"] is None else f"<H5_fp_{x}>" for x in "ab")
    return [("list", [
        say("holm", "H1", "H1: delta <H1_delta> (coastal SMR minus 0.05), 95% CI <H1_ci>, p <H1_p> (one-sided), Holm p "
                          f"<H1_p_holm>, undefined replicates <H1_n_undefined>; {h1}", also=("H1_reject",)),
        *(_kept_line(h, n, "holm", _verdict(h, w3[h], h == "H2" and w3["matches"])) for h in OTHER_SCREEN),
        say("holm", "H5", f"H5: false positives per scene at r*: row 9 {nine}, row 3 {three}; delta <H5_delta>, from "
                          "the blocks <H5_delta_blocks>, difference <H5_difference>, 95% CI <H5_ci>, p <H5_p>, Holm p "
                          "<H5_p_holm>; replicates: undefined <H5_n_undefined>, +inf <H5_n_plus_inf>, with r* reached "
                          f"by neither row <H5_both_unreached>{_verdict('H5', flags['w4'])}",
            also=("H5_fp_a", "H5_fp_b", "H5_reject"))])]


def _table1(n: Mapping, flags: Mapping) -> List[Block]:
    say, rows, w7 = partial(_line, n), [r for r, _ in MAIN_RUNS], flags["w7"]
    of = {d: ", ".join(r for r, e in xp2table.ROW_ENTRY.items() if e[0] == d) for d in ("b_prime", "a")}

    def table(head: str, lines: Sequence[Line]) -> Block:
        return "table", [say("table", "-", head), *lines]

    def fp(r: str, level: str) -> str:
        if level == "r_star" and n["r_star"]["value"] is None:
            return "no r*"
        return f"<fp_{level}_{r}>" if n[f"reached_{level}_{r}"]["value"] else "not reached"
    levels = ("r_star", "060", "070")
    return [
        ("list", [
            say("table", "-", "Every rate of this table is a realised rate on T; not guaranteed"),
            say("table", "-", f"rows {of['b_prime']}, design (b_prime): {w7['scopes']['b_prime']}"),
            say("table", "-", f"row {of['a']}, design (a): {w7['scopes']['a']}, <n_revisited> revisited and <n_new> "
                              "new T scenes"),
            say("table", "-", "r* = <r_star>, set by: <r_star_set_by>; rows left out because they reach no level of "
                              "C4: <not_reached>"
                + ("; the numbers at recall 0.70 are exploratory" if n["r_primary_exploratory"]["value"] else ""),
                also=("r_primary_exploratory",))]),
        table("row | scenes | windows per scene | kept fraction, open sea | kept fraction, coastal | "
              "ship-weighted miss",
              [say("table", f"row {r}", f"{r} | <n_eval_scenes_{r}> | <windows_per_scene_{r}> | "
                                        f"<kept_fraction_{r}_open_sea> | <kept_fraction_{r}_coastal> | "
                                        f"<ship_weighted_miss_{r}>") for r in rows]),
        ("list", [say("table", f"row {r}", f"row {r}, {GROUP_WORDS[g]}: {_row_rate(r, g, n, flags)}")
                  for r in rows for g in PANELS]),
        table("row | false positives per scene at r* | at recall 0.60 | at recall 0.70", [
            say("table", f"row {r}", " | ".join([r, *(fp(r, x) for x in levels)]),
                also=[f"{i}_{x}_{r}" for i in ("fp", "reached") for x in levels]) for r in rows]),
        table("row | over the 10 timing places | median | minimum | maximum", [
            say("table", f"row {r}", f"{r} | {name} | <{i}_{r}.median> | <{i}_{r}.min> | <{i}_{r}.max>")
            for r in TIMED_ROWS for name, i in (("seconds", "seconds"), ("screen seconds", "screen_seconds"),
                                                ("GFLOPs", "gflops_total"))])]


def _speed(n: Mapping, flags: Mapping, facts: Mapping) -> List[Block]:
    say, w5 = partial(_line, n), flags["w5"]
    level = (w5["level"],)
    out = [say("speed", "row 9", "S_9 = <e2_s> (row 2 over row 9, s9 E2), per-scene range <e2_min_per_scene> to "
                                 "<e2_max_per_scene.value> (the maximum at place <e2_max_per_scene.place>); E2 level: "
                                 "{0}"
               + (f"; {CLAIMS['2x']}" if w5["two_x"] else "")
               + ("; S_9 is called secondary in the abstract" if w5["label"] else ""), level,
               ("e2_level", "g5_two_x_title", "g5_two_x_abstract", "g5_labelled_secondary")),
           say("speed", "-", "G5 (rule line 349): S_9 may stand in the abstract: <g5_s9_abstract>"),
           say("speed", "-", "K1 (rule line 346): kill <k1_kill>; calibrated rows that pass: <k1_survivors>"),
           say("speed", "-", "exploratory 3 timed row <fastest_learned> as the fastest learned screen"),
           say("table", "-", "<s_row_label>; E2 level of S_9 (row 9 alone): {0}", level)]
    for kind, day in facts["timed_day"].items():
        if day:
            out.append(say("header", "-", f"{kind}: the seconds were measured in opening {day['opening']} at "
                                          f"{day['utc']} on macOS build {day['macos_build']} and kept"))
    rows = [say("table", f"row {r}", f"{r} | <s_row_{r}> | <s_row_min_{r}> | <s_row_max_{r}.value> | "
                                     f"<s_row_max_{r}.place> | {{0}}", level) for r in TIMED_ROWS]
    head = say("table", "-", "row | S_row | minimum per scene | maximum per scene | at place | E2 level of S_9")
    return [("list", out), ("table", [head, *rows])]


def _f1(n: Mapping, qc12: Mapping) -> List[Block]:
    say, r12 = partial(_line, n), qc12["record"]
    rows = rule_v3.F1_ROWS
    out = [say("table", "-", f"Official F1 on the <t_size> T scenes; {S8_12_NOTE}; detections at or above the "
                             "confidence c_F1 = <c_f1>"),
           *(say("table", f"row {r}", f"row {r}: F1_D counts <unscored_{r}.scored> of the <t_size> T scenes (metric.py "
                                      f"leaves out <unscored_{r}.no_prediction> without a submitted detection and "
                                      f"<unscored_{r}.no_ground_truth> without a HIGH or MEDIUM row); scenes whose "
                                      f"every detection was dropped: <unscored_{r}.all_dropped>; F1_S counts "
                                      f"<f1_s_counted_{r}> of the <t_size> T scenes (those with a near-shore HIGH or "
                                      "MEDIUM row and a near-shore detection)") for r in rows),
           say("table", "-", "Distance placeholders: <n_placeholder_gt> HIGH and MEDIUM rows of T, left out of F1_S, "
                             "and <n_placeholder_public_file> rows of the whole public label file")]
    blocks: List[Block] = [("list", out), ("table", [say("table", "-", "row | F1_D | F1_S | vessel recall"), *(
        say("table", f"row {r}", f"{r} | <f1_d_{r}> | <f1_s_{r}> | <vessel_recall_{r}>") for r in rows)])]
    notes = [say("duty", "-", x) for x in qc12["notes"]]
    if r12["entry"] is not None:
        notes.insert(0, say("duty", "-", f"QC12: published values, quoted from entry {r12['entry']} of DEVIATIONS.md "
                                         f"as it stood at the first opening ({r12['opening']}); {_ESCAPES}"))
    blocks.append(("list", notes))
    return blocks + ([("fenced", [say("duty", "-", "{0}", (x,)) for x in qc12["lines"]])] if qc12["lines"] else [])


def _stat(x: Mapping) -> str:
    """A {median, min, max} of gflops.json."""
    return f"{x['median']!r} ({x['min']!r} to {x['max']!r})"


def _stages(n: Mapping) -> List[Block]:
    say = partial(_line, n)

    def table(head: str, cells: Callable[[str, str], Sequence[str]]) -> Block:
        return "table", [say("table", "-", head), *(
            say("table", f"row {r}", " | ".join([r, k, *cells(r, k)])) for r in TIMED_ROWS for k in PLACES)]
    parts = []
    for r in TIMED_ROWS:
        nets = n[f"gflops_networks_{r}"]["value"]
        parts.append(say("gflops", f"row {r}", f"row {r}, measured networks: " + "; ".join(
            f"{role}: {x['network']}, {_stat(x['passes'])} passes, {_stat(x['gflops_per_pass'])} GFLOPs per pass, "
            f"{_stat(x['gflops'])} GFLOPs" for role, x in nets.items()), also=(f"gflops_networks_{r}",)))
        for i, head in (("analytic", "analytic, s8.11"), ("beyond", "beyond s8.11")):
            steps = n[f"gflops_{i}_{r}"]["value"]
            if steps:
                parts.append(say("gflops", f"row {r}", f"row {r}, {head}: " + "; ".join(
                    f"{step}: {_stat(x['gflops'])} GFLOPs"
                    + (f", {_stat(x['per_pixel'])} FLOPs per pixel of the raster" if "per_pixel" in x else "")
                    for step, x in steps.items()), also=(f"gflops_{i}_{r}",)))
    text, nets = n["gflops_convention"]["value"], n["network_flops"]["value"]
    return [
        ("list", [say("table", "-", "Seconds per row and place: the median over the repeats and its interquartile "
                                    "range, then the stages (<stages_label>) and their interquartile ranges")]),
        table("row | place | seconds, median | seconds, IQR",
              lambda r, k: (f"<run_median_{r}_{k}>", f"<run_iqr_{r}_{k}>")),
        table("row | place | " + " | ".join(STAGES), lambda r, k: [f"<stage_{r}_{s}_{k}>" for s in STAGES]),
        table("row | place | " + " | ".join(f"{s}, IQR" for s in STAGES),
              lambda r, k: [f"<stage_iqr_{r}_{s}_{k}>" for s in STAGES]),
        ("list", [say("gflops", "-", "GFLOPs per scene on the 10 timing scenes, each number as median (minimum to "
                                     "maximum)"), *parts,
                  say("gflops", "-", "FLOPs per pass of the networks: " + ", ".join(
                      f"{k} {v!r}" for k, v in nets.items()) + f"; {S8_11_LINE}", also=("network_flops",)),
                  say("gflops", "-", "S-CFAR GFLOPs counted on the direct linear path: <n_60db_above> of <t_size> T "
                                     "scenes have a valid value above 60 dB; the largest valid value of T is "
                                     "<max_valid_db_t> dB"),
                  say("gflops", "-", _convention_line(text), also=("gflops_convention",))]),
        ("fenced", [say("gflops", "-", "{0}", (x,)) for x in text.split("\n")])]


_ESCAPES = ("a character outside ASCII is written as its escape (\\uXXXX, above U+FFFF \\UXXXXXXXX) and a long line is "
            "cut, with a space and a backslash at each cut")


def _convention_line(text: str) -> str:
    """The line above the convention block, with the SHA-256 of the stored text."""
    return (f"The convention text of gflops.json, SHA-256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}, wrapped, "
            "not changed (a space and a backslash at each cut)")


def _design_c(w1: Mapping[str, Sequence[str]]) -> str:
    """The text on design (c) from ``w1`` = flags["w1"]["design_c"] (s13.1, s13.6; entry 1, PLAN column 3): the columns
    of secondary_designs.json that the theorem covers per form, then what it does not cover. The smr_all columns are in
    neither list: s2.6 bounds them, w1 does not name them."""
    covered = "; ".join(f"{form}: {_show(keys)}" for form, keys in w1.items())
    left = {form: [k for k in calibrate.guaranteed_keys(True) if k not in keys] for form, keys in w1.items()}
    without = ["the ship-weighted miss rate", "the kept fractions",
               *(f"under {form} CRC {' and '.join(keys)}" for form, keys in left.items() if keys)]
    return (f"design (c) with CRC, the columns that the theorem covers ({covered}): {CLAIMS['design (c)']}; "
            f"{CLAIMS['not guaranteed']}: {', '.join(without)}; its numbers are the spread over the "
            f"{rule_v3.POOLED_SPLITS} splits")


def _supplement(read: Mapping, n: Mapping, flags: Mapping, sources: Mapping[str, Source]) -> List[Block]:
    say, out = partial(_line, n), []
    if any(set(e.get("folds_infeasible", ())) != set(PANELS) for e in read["secondary_designs.json"]["entries"]):
        raise ValueError("an entry of secondary_designs.json does not name its infeasible folds per group (C6)")
    methods = _methods(read["secondary_ak.json"])
    more = {"secondary_designs": "; every entry names its infeasible folds per group (folds_infeasible, C6)",
            "timing_cpu": f"; {NNPACK_NOTE}", "secondary_frontier": ": {0}",
            "secondary_ak": "; methods: " + "; ".join(
                f"{{{k}}}: {', '.join(x)}" for k, x in enumerate(methods.values()))}
    quoted = {"secondary_frontier": (FRONTIER_NAME,), "secondary_ak": tuple(methods)}
    for kind, (tag, label, note) in SECONDARY_WORDING.items():
        for s in sources.values():
            if s.kind == kind:
                out.append(say(tag, "-", f"{s.file}: {label}; {note}{more.get(kind, '')}; SHA-256 {s.sha256}",
                               quoted.get(kind, ())))
        if kind == "secondary_designs":
            out.append(say("design_c", "-", f"secondary_designs.json, {_design_c(flags['w1']['design_c'])}"))
    return [("list", [say("header", "-", "The supplement is built at writing from these files"), *out])]


def _title_lines(deviations: Mapping) -> List[Line]:
    """The list of s0.2 (sheet 3.7): one line per entry number, a repeated number marked."""
    out = []
    for n, title, k in deviations["entries"]:
        out.append(Line("duty", "-", f"number {n}: {{0}}", (title,)))
        if k > 1:
            out.append(Line("duty", "-", f"number {n}: {k} entries; the first is listed"))
    return out


def report(read: Mapping[str, object], sources: Mapping[str, Source], facts: Mapping, deviations: Mapping,
           qc12: Mapping, *, gate_report_sha256: str, go_ahead: Optional[str] = None) -> dict:
    """The content of phase2_results.json (README and INTERFACES 20.34 give its shape): plain JSON types, no clock value
    (the same inputs give the same bytes). ``read`` = {file name: content} of READ and the session file, ``sources`` =
    ``file_sources``, ``facts`` = ``log_facts``, ``deviations`` = ``deviations_state``, ``qc12`` = ``qc12_state``.
    ``check_line`` runs on every line, then ``duties``; a fault is ValueError (exit 3, nothing written)."""
    if facts["check_60db"]["n_t_scenes"] != facts["t_size"]:
        raise ValueError("the G0-X records give the band values of another number of scenes than |T|")
    opening, n = gate_report_sha256[:12], _numbers(read, sources, facts)
    flags = make_flags(read, facts["t_size"])
    entries = [Line("duty", "-", f"DEVIATIONS.md, SHA-256 {deviations['sha256']}, last entry {deviations['last']}; "
                                 f"{_ESCAPES}")]
    sections: List[Tuple[str, List[Block]]] = [
        ("Scope and state", _scope(n, flags, facts, opening, go_ahead)),
        ("Headline", _headline(n, flags)), ("E1 and H1", _e1(n, flags)), ("Holm family", _holm(n, flags)),
        ("Table I at alpha 0.05", _table1(n, flags)), ("Speed", _speed(n, flags, facts)),
        ("Official F1", _f1(n, qc12)), ("Stage times and GFLOPs", _stages(n)),
        ("Files for the supplement", _supplement(read, n, flags, sources)),
        ("DEVIATIONS.md entries", [("list", entries), ("titles", _title_lines(deviations))])]
    quotable = quotables(read, facts, deviations, qc12)
    for line in (x for _, blocks in sections for _, lines in blocks for x in lines):
        check_line(line, flags, quotable)
    out = {"opening": opening, "gate_report_sha256": gate_report_sha256,
           "sources": {f: {k: v for k, v in s._asdict().items() if k != "file"} for f, s in sources.items()},
           "numbers": n, "flags": flags,
           "sections": [{"title": title, "blocks": [{"kind": kind, "lines": list(map(_plain, lines))}
                                                    for kind, lines in blocks]} for title, blocks in sections],
           **{k: facts[k] for k in ("check_60db", "cx3", "t_size", "gate_v_first_start", "gate_v_accepted", "kills")},
           "deviations": deviations, "deviations_last_entry": deviations["last"],
           "deviations_sha256": deviations["sha256"], "qc12": qc12["record"], "go_ahead_after_kill": go_ahead}
    return {**out, "duties": duties(out)}


def _block_md(kind: str, lines: Sequence[str]) -> List[str]:
    """The md lines of one block from its filled lines."""
    if kind == "titles":
        return [y for x in lines for y in wrap_quoted(f"- {x}")]
    if kind == "fenced":
        return ["```text", *(y for x in lines for y in wrap_quoted(x)), "```"]
    if kind == "table":
        rows = [f"| {x} |" for x in lines]
        return [rows[0], "|" + "---|" * (lines[0].count(" | ") + 1), *rows[1:]]
    return [y for x in lines for y in textwrap.wrap(f"- {x}", _WIDTH, subsequent_indent="  ", break_long_words=False,
                                                    break_on_hyphens=False)]


def render(report: Mapping) -> str:
    """phase2_results.md from the content of phase2_results.json alone: ASCII, lines of at most 120 characters."""
    out = ["# Results of phase 2", ""]
    for s in report["sections"]:
        out += [f"## {s['title']}", ""]
        for b in s["blocks"]:
            out += [*_block_md(b["kind"], [x["text"].format(*x["quoted"]) for x in b["lines"]]), ""]
    if any(len(x) > _WIDTH or not x.isascii() for x in out):
        raise ValueError(f"the md has a line of more than {_WIDTH} characters or outside ASCII")
    return "\n".join(out)


def check_rendering(md: str, deviations: Mapping, qc12: Mapping, convention: str) -> None:
    """ValueError unless ``md`` holds the list of the DEVIATIONS titles, the QC12 lines and the GFLOPs convention as a
    fresh rendering gives them, and the pieces of the convention join to ``convention`` byte for byte (sheet 3.8)."""
    titles = _block_md("titles", [x.text.format(*x.quoted) for x in _title_lines(deviations)])
    text = _block_md("fenced", convention.split("\n"))
    parts = {"the list of DEVIATIONS.md": titles, "the convention text": text,
             "its SHA-256": _block_md("list", [_convention_line(convention)])}
    if qc12["lines"]:
        parts["the QC12 lines"] = _block_md("fenced", qc12["lines"])
    for name, lines in parts.items():
        if "\n".join(["", *lines, ""]) not in md:
            raise ValueError(f"the md does not hold {name} as a fresh rendering gives it")
    if unwrap_quoted(text[1:-1]) != convention:
        raise ValueError("the pieces of the convention text do not join to it")


# ------------------------------------------------------------------ the figure data (sheet 3.9)

_FIG1_FILES = ("secondary_locations.json", "designs.json", "table1_rows.json")
_FIG2_FILES = ("secondary_frontier.json",)
_FIG2_KEYS = ("panel", "kind", "series", "screen", "design", "row", "at")


def _fig2_series() -> List[dict]:
    """The declared series of fig2_left.json in order, without their values."""
    nominal = ("nominal", "row 7 (CFAR, nominal)", "CFAR", None, "7", list(rule_v3.NOMINAL_PFAS))
    return [dict(zip(_FIG2_KEYS, (g, *x))) for g in PANELS for x in (
        *(("curve", s, s, None, None, None) for s in FRONTIER_SCREENS),
        *(("points", f"row {r} ({s}, design {d})", s, d, r, list(rule_v3.ALPHAS))
          for r, (d, s, _) in xp2table.ROW_ENTRY.items()), nominal)]


def fig1_series(row: str, value: float) -> str:
    """The name of a series of Fig. 1: "row 7, Pfa 0.0001" or "row 9, alpha 0.05"."""
    return f"row {row}, {'Pfa' if row == '7' else 'alpha'} {value!r}"


def fig1(locations: Mapping, designs: Mapping, rows: Mapping, sources: Mapping[str, Source]) -> dict:
    """fig1.json: the realised SMR per held-out location under design (b) for FIG1_RUNS, per group; x = the place of the
    location in ascending order of its ID, no ID, name or coordinate. ``locations``, ``designs``, ``rows`` =
    secondary_locations.json, designs.json, table1_rows.json (the always-kept counts of the same runs)."""
    order, ak, missing = None, {g: {} for g in PANELS}, {}
    ys: Dict[tuple, list] = {}
    for row, value in FIG1_RUNS:
        name = fig1_series(row, value)
        if row == "7":
            run = at(locations, f"nominal[design=b,pfa={value}]")
            pooled = at(rows, f"nominal[design=b,pfa={value}].pooled")
        else:
            fields = f"[design=b,screen=CFAR,form={xp2table.ROW_ENTRY[row][2]},alpha={value},method=crc]"
            run, pooled = at(locations, f"runs{fields}"), at(designs, f"entries{fields}.pooled")
        by = {x["location"]: x for x in run["per_location"]}
        order = sorted(by) if order is None else order
        if sorted(by) != order or len(by) != len(run["per_location"]):
            raise ValueError(f"{name}: the run does not give each held-out location of the first run once")
        for g in PANELS:
            ys[g, name] = y = [by[k][f"smr_{g}"] for k in order]
            if missing.setdefault(g, [v is None for v in y]) != [v is None for v in y]:
                raise ValueError(f"{name}, {g}: the SMR is undefined at other locations than in the first run")
            ak[g][name] = _share(*(pooled[f"{n}_{g}"] for n in (
                "n_ak", "n_units", "n_ship_bearing", "n_ship_bearing_all")))
    return {"figure": "fig1", "meta": {
        "design": "b", "units": UNITS_TEXT, "n_locations": len(order),
        "n_locations_without": {g: sum(x) for g, x in missing.items()}, "ak": ak,
        "source_sha256": {f: sources[f].sha256 for f in _FIG1_FILES}},
        "series": [{"panel": g, "series": fig1_series(*run), "x": list(range(1, len(order) + 1)),
                    "y": ys[g, fig1_series(*run)]} for g in PANELS for run in FIG1_RUNS]}


def fig2(frontier: Mapping, sources: Mapping[str, Source]) -> dict:
    """fig2_left.json from secondary_frontier.json: per group the curve of every screen of FRONTIER_SCREENS (x = SMR,
    y = kept fraction), the calibrated operating points by row and the three nominal points of row 7. Thresholds are not
    copied. Another curve name than FRONTIER_NAME is ValueError."""
    if frontier["name"] != FRONTIER_NAME:
        raise ValueError("secondary_frontier.json gives the curve another name")
    out = []
    for s in _fig2_series():
        g, screen = s["panel"], at(frontier, f"screens.{s['screen']}")
        curve = at(screen, f"groups.{g}")
        if s["kind"] == "curve":
            x, y = curve["smr"], curve["kept_fraction"]
        elif s["kind"] == "points":
            points = [at(frontier, f"operating_points[row={s['row']},alpha={a},design={s['design']}]") for a in s["at"]]
            x, y = [p[f"smr_{g}"] for p in points], [p[f"kept_fraction_{g}"] for p in points]
        else:
            places = [[k for k, (t, extra) in enumerate(zip(curve["threshold"], curve["extra"])) if extra is True
                       and num(t) == num(at(frontier, f'nominal_thresholds."{p!r}"'))] for p in s["at"]]
            if any(len(k) != 1 for k in places):
                raise ValueError(f"{g}: a nominal threshold of row 7 is not one marked point of the S-CFAR curve")
            x, y = ([curve[f][k] for (k,) in places] for f in ("smr", "kept_fraction"))
        out.append({**s, "x": x, "y": y, "n_eval_scenes": screen["n_eval_scenes"]})
    return {"figure": "fig2_left", "series": out, "meta": {
        "name": FRONTIER_NAME, "source_sha256": {f: sources[f].sha256 for f in _FIG2_FILES}}}


def _need(good: bool, path: str, fault: str) -> None:
    if not good:
        raise ValueError(f"C8: {path}: {fault}")


def _need_keys(x, keys: Sequence[str], path: str) -> None:
    _need(isinstance(x, dict) and set(x) == set(keys), path, "not the declared keys")


def _need_int(x, low: int, high: Optional[int], path: str) -> None:
    _need(type(x) is int and low <= x and (high is None or x <= high), path, "no declared integer")


def _need_fractions(x, sizes: range, path: str) -> None:
    _need(isinstance(x, list) and len(x) in sizes, path, "no list of the declared length")
    _need(all(v is None or (type(v) in (int, float) and 0 <= v <= 1) for v in x), path, "a value outside [0, 1]")


def _need_sources(x, files: Sequence[str], path: str) -> None:
    _need_keys(x, files, path)
    _need(all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in x.values()), path, "no SHA-256")


def c8_check(doc: Mapping, figure: str) -> None:
    """C8 (s16.4) as a closed-world check of fig1.json ("fig1") or fig2_left.json ("fig2_left"): exactly the declared
    keys, strings of the declared vocabulary, x and y in their ranges, the declared number of series. Anything else is
    ValueError naming the key path and the fault, never the value."""
    _need(figure in ("fig1", "fig2_left"), "figure", "no declared figure")
    _need_keys(doc, ("figure", "meta", "series"), "the file")
    _need(doc["figure"] == figure, "figure", "another figure")
    meta, series = doc["meta"], doc["series"]
    names = ([{"panel": g, "series": fig1_series(*run)} for g in PANELS for run in FIG1_RUNS] if figure == "fig1" else
             _fig2_series())
    _need(isinstance(series, list) and len(series) == len(names), "series", "not the declared number of series")
    extra = ("x", "y") if figure == "fig1" else ("x", "y", "n_eval_scenes")
    for k, (s, name) in enumerate(zip(series, names)):
        _need_keys(s, (*name, *extra), f"series {k + 1}")
        _need({i: s[i] for i in name} == name, f"series {k + 1}", "not the declared series of this place")
    if figure == "fig2_left":
        _need_keys(meta, ("name", "source_sha256"), "meta")
        _need(meta["name"] == FRONTIER_NAME, "meta.name", "another name")
        _need_sources(meta["source_sha256"], _FIG2_FILES, "meta.source_sha256")
        for k, s in enumerate(series):
            sizes = (range(1, xp2calib._grid(s["screen"]).size + 4) if s["kind"] == "curve" else
                     range(len(s["at"]), len(s["at"]) + 1))
            for i in ("x", "y"):
                _need_fractions(s[i], sizes, f"series {k + 1}.{i}")
            _need(len(s["x"]) == len(s["y"]), f"series {k + 1}", "x and y of other lengths")
            _need_int(s["n_eval_scenes"], 1, rule_v3.T_SIZE, f"series {k + 1}.n_eval_scenes")
        return
    _need_keys(meta, ("design", "units", "n_locations", "n_locations_without", "ak", "source_sha256"), "meta")
    _need((meta["design"], meta["units"]) == ("b", UNITS_TEXT), "meta", "another design or units text")
    _need_int(meta["n_locations"], 1, rule_v3.MAX_LOCATIONS, "meta.n_locations")
    _need_sources(meta["source_sha256"], _FIG1_FILES, "meta.source_sha256")
    for i in ("n_locations_without", "ak"):
        _need_keys(meta[i], PANELS, f"meta.{i}")
    for g in PANELS:
        _need_int(meta["n_locations_without"][g], 0, meta["n_locations"], f"meta.n_locations_without.{g}")
        _need_keys(meta["ak"][g], [fig1_series(*run) for run in FIG1_RUNS], f"meta.ak.{g}")
        for name, x in meta["ak"][g].items():
            path = f"meta.ak.{g}.{name}"
            _need_keys(x, _share(0, 0, 0, 0), path)
            for i in ("n_ak", "n_units", "n_left_out", "n_ship_bearing_all"):
                _need_int(x[i], 0, None, f"{path}.{i}")
            n = x["n_ship_bearing_all"]
            _need(x == _share(x["n_ak"], x["n_units"], n - x["n_left_out"], n), path,
                  "shares that the counts do not give")
    size = meta["n_locations"]
    for k, s in enumerate(series):
        _need(isinstance(s["x"], list) and all(type(v) is int for v in s["x"]) and s["x"] == list(range(1, size + 1)),
              f"series {k + 1}.x", "not the places of the locations")
        _need_fractions(s["y"], range(size, size + 1), f"series {k + 1}.y")
        _need(sum(v is None for v in s["y"]) == meta["n_locations_without"][s["panel"]], f"series {k + 1}.y",
              "another number of undefined values than meta gives")


# ------------------------------------------------------------------ helpers of x_report and the exit part (sheet 3.11)


_END_KINDS = ("stop", "disk_pause", "interrupted", "internal_error")  # the end records of a run


def listed_result_files(section: Mapping, gate_sha256: str) -> Dict[str, str]:
    """{key: SHA-256} of every file that a record of RESULT_KINDS or REPORT_KINDS of this opening names, and the void
    session files of timing_session and timing_cpu. When the results_read_only record stands, it must name the same keys
    with the same SHA-256. A key outside results/xview3/open_<G12>/ or one key with two SHA-256 is ValueError."""
    folder, out = f"results/xview3/open_{gate_sha256[:12]}/", {}

    def add(key: str, sha256: str) -> None:
        if not key.startswith(folder) or "/" in key[len(folder):]:
            raise ValueError("a record names a result file outside the results folder of its opening")
        if out.setdefault(key, sha256) != sha256:
            raise ValueError(f"{key[len(folder):]}: two records name it with two SHA-256")
    records = {k: (section.get(k) or {}).get(gate_sha256) or {} for k in (
        *RESULT_KINDS, *REPORT_KINDS, "results_read_only")}
    sealed = records.pop("results_read_only")
    for kind, r in records.items():
        for key, f in r.get("files", {}).items():
            add(key, f if kind == "timing_verify" else f["sha256"])
        for name, f in r.get("void_sessions", {}).items():
            add(folder + name, f["sha256"])
    if sealed and {k: f["sha256"] for k, f in sealed["files"].items()} != out:
        raise ValueError("the results_read_only record does not name the listed result files with their SHA-256")
    return out


def gate_v_first_start(section: Mapping) -> Optional[dict]:
    """{"utc", "opening", "source"}: the earliest started_utc of every gate_v record of every opening ("gate_v record",
    opening = G12) and of every end record of a run that did not finish ("unfinished run", opening None); on equal times
    the gate_v record. None when there is none (DEC35 item 10)."""
    starts = [(r["started_utc"], 0, k[:12], "gate_v record") for k, r in (section.get("gate_v") or {}).items()
              if "started_utc" in r]
    starts += [(e["started_utc"], 1, None, "unfinished run") for e in section.get("events") or []
               if e["kind"] in _END_KINDS and "started_utc" in e]
    if not starts:
        return None
    utc, _, opening, source = min(starts, key=lambda x: x[:2])
    return {"utc": utc, "opening": opening, "source": source}


def no_t_id(text: str, t_ids: Sequence[str]) -> None:
    """ValueError, with the number of hits only, when ``text`` holds one of ``t_ids``."""
    hits = sum(text.count(t) for t in t_ids)
    if hits:
        raise ValueError(f"the text holds T scene IDs ({hits} hits)")


def t_places(text: str, t_order: Sequence[str], p_order: Sequence[str], d_order: Sequence[str] = (),
             v_order: Sequence[str] = ()) -> str:
    """``text`` with every scene ID replaced: "T place k" for a scene of ``t_order``, "public place j" for another one
    of ``p_order``, "D place k" for one of ``d_order``, "validation place j" for another one of ``v_order`` (from 1)."""
    places: Dict[str, str] = {}
    for word, order in (("T place", t_order), ("public place", p_order), ("D place", d_order),
                        ("validation place", v_order)):
        for k, s in enumerate(order, 1):
            places.setdefault(s, f"{word} {k}")
    if not places:
        return text
    return re.sub("|".join(map(re.escape, sorted(places, key=len, reverse=True))), lambda m: places[m[0]], text)


def kills(section: Mapping) -> List[dict]:
    """[{"kind", "opening" (G12), "field", "utc"}] of every K2 and K1 kill record of any opening, sorted by time (the
    rule of x_secondary._go_ahead)."""
    found = [{"kind": kind, "opening": gate[:12], "field": field, "utc": r["utc"]}
             for kind, field in KILL_FIELDS.items() for gate, r in (section.get(kind) or {}).items()
             if r.get(field) is True]
    return sorted(found, key=lambda k: k["utc"])


# ------------------------------------------------------------------ the exit report (P2-38; R8B_SHEET.md section 4)

#: exit items whose machine part the author confirms with --confirmed N=UTC
P2_CONFIRMABLE = (1, 2, 7, 18, 22)
EXIT_STATUSES = ("met", "not_met", "pending", "needs_confirmation")  # = xexit.STATUSES
#: the outcome records of an opening in the order of the run book (guard_open and the three events left out)
OUTCOME_KINDS: Tuple[str, ...] = tuple(
    k for k in (*xrun.R6A_RECORD_KINDS, *xrun.R6B_RECORD_KINDS, *xrun.R7_RECORD_KINDS, *xrun.R8A_RECORD_KINDS,
                *xrun.R8B_RECORD_KINDS) if k not in ("timing_void", "t_final_verification", "p2_exit_report"))
#: what the items read whose records xphase2.CHECKLIST does not name (kinds of INTERFACES 20.6, as there), for the
#: event alone; the kill records that ``_exit_lack`` names beside an absent record are left out
EXIT_RECORDS: Mapping[int, Tuple[str, ...]] = {
    2: ("p2_env",), 7: ("g0x.labels.public",),
    11: ("gate_v", "t_labels", "t_labels_read_only", "guard_open", "t_read_only"), 12: ("t_item15", "secondary_far"),
    13: ("gate_v", "gate_v_accepted", "guard_open", *_END_KINDS), 14: ("e1", "designs"),
    15: ("table1_rows", "table1_match", "table1_f1"), 16: ("family", "decisions"),
    17: ("timing_session", "timing_decisions", "designs"), 18: ("timing_cpu", "timing_gflops", "timing_verify"),
    19: xrun.R8A_RECORD_KINDS, 20: _REPORT_RECORDS, 22: ("results_report",)}
_EXIT_FLAGS = ("w1", "w2", "w3", "w4", "w5", "w7", "w8", "w9", "k3_pivot")  # the flags of results_report (3.11a)
_EXIT_TIMED_ROWS = [r for r in rule_v3.TABLE_ROWS if r not in rule_v3.UNTIMED_ROWS]  # s8.9


class ExitFacts(NamedTuple):
    """What scripts/x_report.py read for the 22 exit items: plain data, nothing is opened here. ``section``: the phase2
    section; ``g0x``: the g0x section of the public G0-X log; ``gate_sha256``: the gate report of this run, whose
    opening is evaluated; ``entries`` (xexit.deviations_entries) and ``numbers`` (x_tcachelist.deviation_entry_numbers,
    repeats kept) of DEVIATIONS.md; ``item9_sha256``: the public label file in the latest G0-X item 9 record;
    ``orders``: the T, public, D and validation orders of ``t_places``; ``state``: x_report._exit_state, which names
    scenes by their places alone; ``confirmations``: {item: UTC} from ``bind_confirmations``."""

    section: Mapping[str, object]
    g0x: Mapping[str, object]
    gate_sha256: str
    entries: Mapping[int, Mapping[str, object]]
    numbers: Sequence[int]
    item9_sha256: Optional[str]
    orders: Tuple[Sequence[str], ...]
    state: Mapping[str, object]
    confirmations: Mapping[int, str]


def held_by(section: Mapping[str, object]) -> Dict[str, dict]:
    """{record kind: the latest kill, of any opening, that holds it} (HELD_BY_KILL; DEC33 item 11)."""
    return {kind: k for k in kills(section) for kind in HELD_BY_KILL[k["field"][:2]]}


def exit_text(text, orders) -> str:
    """A free text (an entry's title, the words of an operator) as the exit report prints it: scenes as their places,
    no link or absolute path, ASCII."""
    return xrun.scrub_text(t_places(str(text), *orders)).encode("ascii", "backslashreplace").decode("ascii")


# one function per item: (what is not met, the evidence in words)


def _exit_rec(f: ExitFacts, kind: str) -> Mapping[str, object]:
    return xphase2._get(f.section, kind, f.gate_sha256) or {}


def _exit_events(f: ExitFacts, kind: str) -> List[Mapping[str, object]]:
    return [e for e in f.section.get("events") or [] if e.get("kind") == kind]


def _exit_event(f: ExitFacts, index, kind: str) -> Mapping[str, object]:
    """The event ``index`` of the phase2 section when it is of ``kind``, else {}."""
    events = f.section.get("events") or []
    e = events[index] if isinstance(index, int) and 0 <= index < len(events) else {}
    return e if e.get("kind") == kind else {}


def _exit_lack(f: ExitFacts, kinds: Mapping[str, Sequence[str]]) -> List[str]:
    """The records of this opening that are absent (with the kill that holds them, DEC35 item 14), then the named
    fields that a record lacks."""
    held, absent = held_by(f.section), {}
    for kind in kinds:
        if not _exit_rec(f, kind):
            k = held.get(kind)
            why = "no record of this opening" if k is None else (
                f"not run after {k['field'][:2].upper()} of the opening {k['opening']} at {k['utc']}; no go-ahead "
                f"recorded")
            absent.setdefault(why, []).append(kind)
    return [f"{', '.join(names)}: {why}" for why, names in absent.items()] + [
        f"{kind} holds no {name}" for kind, names in kinds.items() for name in names
        if _exit_rec(f, kind) and _exit_rec(f, kind).get(name) is None]


def _exit_holds(f: ExitFacts) -> List[str]:
    """Every hold of phase 2 that x_report._exit_state found (R8B_SHEET.md section 5.6)."""
    s = f.state
    return (["hold state unreadable"] if s["unreadable"] else []) + [
        _exit_n(what, s[k]) for what, k in (
            ("hold(s)", "holds"), ("re-streamed T scene(s) without a passing raster check since", "pending")) if s[k]]


def _exit_entry(f: ExitFacts, n: int) -> str:
    return f"entry {n} ({exit_text(f.entries[n]['title'], f.orders)})"


def _exit_t(f: ExitFacts) -> Sequence[str]:
    return xphase2._get(f.section, "t_sets", "T_order") or []


def _exit_places(f: ExitFacts, scenes: Sequence[str]) -> str:
    return ", ".join(t_places(s, *f.orders) for s in scenes)


def _exit_n(what: str, found: Sequence[str]) -> str:
    return f"{len(found)} {what}" + (f" ({', '.join(found)})" if found else "")


def _exit_1(f: ExitFacts) -> Tuple[List[str], str]:
    g = _exit_rec(f, "guard_open")
    bad = [f"entry {n} is not in DEVIATIONS.md" for n in range(30, 36) if n not in f.entries]
    bad += _exit_lack(f, {"guard_open": ("approved",)})
    if g and g.get("table1_code_complete") is not True:
        bad.append("guard_open does not say that the Table I code is complete")
    if g and g.get("gate_report_sha256") != f.gate_sha256:
        bad.append("guard_open cites another gate report")
    return bad, f"guard_open approved {g.get('approved')}"


def _exit_2(f: ExitFacts) -> Tuple[List[str], str]:
    found = [e for e in _exit_events(f, "p2_env") if e.get("before") == "stream"]
    return [] if found else ["no p2_env record before a stream"], f"{len(found)} p2_env record(s) before a stream"


def _exit_3(f: ExitFacts) -> Tuple[List[str], str]:
    sets, state = f.section.get("t_sets") or {}, f.state
    check = (_exit_events(f, "p2_preconditions") or [{}])[-1]
    bad = [] if sets else ["no t_sets record"]
    bad += [f"the latest p2_preconditions and t_sets differ on {a}" for a, b in (
        ("t_order", "T_order"), ("t_end", "T_end"), ("t_size", "T_size")) if check.get(a) != sets.get(b)]
    cut, end = state["cut"], sets.get("T_end")
    if cut is None and end == "cut under contingent C-X2":
        bad.append("T was cut, but the failure log holds no C-X2 record")
    cx3 = check.get("cx3_scenes") or []
    free = "free space not recorded" if not cut or cut["free_gib"] is None else f"{cut['free_gib']} GiB free"
    return bad + _exit_holds(f), "; ".join([
        f"T size {sets.get('T_size')}", f"T end {end}", _exit_n("C-X3 scene(s)", [_exit_places(f, [s]) for s in cx3]),
        _exit_n("replaced", [f"{r['place']}: {r['result']}" for r in state["replaced"]]),
        *([f"C-X2 cut at {cut['place']} ({cut['utc']}; {free})"] if cut else [])])


def _exit_4(f: ExitFacts) -> Tuple[List[str], str]:
    tc, t = xphase2._tcachelist(), _exit_t(f)
    seal = tc.latest_t_read_only(f.section)
    k = seal[1].get("generation") if seal else 0
    done = f.section.get(tc.gen_key("t_item8_completion", k)) or {}
    lack = [s for s in t if xphase2._get(done, s, "passed") is not True]
    bad = ([] if t else ["no t_sets record"]) + (
        [f"G0-X items 2 to 8 are not decided for {', '.join(f.state['undecided'])}"] if f.state["undecided"] else [])
    bad += [f"no passing item 8 completion for {_exit_places(f, lack)}"] if lack else []
    return bad, f"{len(t)} T scenes, generation {k} of the T caches (mask variant V1 only)"


def _exit_5(f: ExitFacts) -> Tuple[List[str], str]:
    bad = [f"no {k} record" for k in ("t_sets", "locations") if not f.section.get(k)]
    check = (_exit_events(f, "p2_preconditions") or [{}])[-1]
    if xphase2._get(check, "lists", "passed") is not True:
        bad.append("the latest p2_preconditions holds no passing G0-X item 1")
    size = rule_v3.TIMING_SIZE
    if xphase2._get(f.section, "t_sets", "timing") != list(_exit_t(f))[:size]:
        bad.append(f"the timing subset is not the first {size} scenes of T")
    return bad, f"p2_preconditions of {check.get('utc')}; timing subset of {size} scenes"


def _exit_labels(f: ExitFacts) -> Mapping[str, object]:
    return xphase2._get(f.g0x, "labels", "public") or {}


def _exit_first_labels(f: ExitFacts) -> Mapping[str, object]:
    """The first labels record: a re-run nests the record before it under "previous"."""
    rec = _exit_labels(f)
    while isinstance(rec.get("previous"), Mapping):
        rec = rec["previous"]
    return rec


def _exit_6(f: ExitFacts) -> Tuple[List[str], str]:
    g, labels = _exit_rec(f, "guard_open"), _exit_labels(f).get("checked_utc")
    seal = _exit_event(f, g.get("t_read_only_index"), "t_read_only")
    check = _exit_event(f, xphase2._get(seal, "verification", "index"), "t_verification")
    bad = [] if seal else ["no t_read_only record at the index of guard_open"]
    if not (check.get("stage") == "t-scores" and check.get("ok") is True and check.get("n_problems") == 0):
        bad.append("no passing verification of stage t-scores behind the seal")
    bad += [f"the {what} is not earlier than the labels record ({labels})"
            for what, e in (("seal", seal), ("verification", check)) if not xguard._later(labels, e.get("utc"))]
    return bad, f"verified {check.get('utc')}, sealed {seal.get('utc')}, labels record {labels}"


def _exit_7(f: ExitFacts) -> Tuple[List[str], str]:
    """By role, not by number: the last entry that stood at the first labels record."""
    rec = _exit_first_labels(f)
    n = rec.get("deviations_last_entry")
    if not isinstance(n, int) or n < 36 or n not in f.entries:
        return ["no entry from 36 on stood at the first labels record"], ""
    return ([] if f.entries[n]["has_data_state"] else [f"entry {n} has no data state"],
            f"the last entry at the first labels record ({rec.get('checked_utc')}): {_exit_entry(f, n)}")


def _exit_8(f: ExitFacts) -> Tuple[List[str], str]:
    rec = _exit_labels(f)
    bad = [f"item {n}{f' ({check})' if check else ''} is not decided as {want}"
           for (n, check), want in xguard.LABEL_RESULTS.items()
           if (xphase1.g0x_item(rec, n, check) or {}).get("consequence") != want]
    if rec.get("label_file_sha256") is None or rec.get("label_file_sha256") != f.item9_sha256:
        bad.append("the label file is not the one of the latest item 9 record")
    share = (xphase1.g0x_item(rec, 13) or {}).get("details") or {}
    return bad, f"item 13 share {share.get('larger')} ({share.get('convention')})"


def _exit_9(f: ExitFacts) -> Tuple[List[str], str]:
    g, labels = _exit_rec(f, "guard_open"), _exit_labels(f).get("checked_utc")
    check, n = _exit_event(f, g.get("t_raster_check_index"), "t_raster_check"), g.get("entry37")
    bad = [] if check.get("all_ok") is True else ["no passing t_raster_check at the index of guard_open"]
    if not xguard._later(check.get("utc"), labels):
        bad.append(f"the raster check is not later than the labels record ({labels})")
    if not (f.entries.get(n) or {}).get("has_data_state"):
        bad.append(f"the entry that guard_open found (entry {n}) is missing or has no data state")
    return bad, f"raster check {check.get('utc')}; guard_open {g.get('utc')} found entry {n}"


def _exit_10(f: ExitFacts) -> Tuple[List[str], str]:
    g = _exit_rec(f, "guard_open")
    bad = _exit_lack(f, {"guard_open": ("gate_report_sha256", "approved", "labels_record_sha256", "outcome_scripts",
                                        "code_digest")})
    early = [k for k in OUTCOME_KINDS if _exit_rec(f, k) and xguard._later(g.get("utc"), _exit_rec(f, k).get("utc"))]
    return bad + ([f"older than guard_open: {', '.join(early)}"] if early else []), (
        f"guard_open of {g.get('utc')}, approved {g.get('approved')}")


def _exit_11(f: ExitFacts) -> Tuple[List[str], str]:
    """The store that gate V of this opening read; labels-t stops on unequal totals, so its record carries them."""
    bad = _exit_lack(f, {"gate_v": ("inputs",)})
    opening = xphase2._get(_exit_rec(f, "gate_v"), "inputs", "t_label_opening")
    store, seal = (xphase2._get(f.section, k, opening) or {} for k in ("t_labels", "t_labels_read_only"))
    bad += [f"no {k} record of the store" for k, r in (("t_labels", store), ("t_labels_read_only", seal)) if not r]
    caches = _exit_event(f, _exit_rec(f, "guard_open").get("t_read_only_index"), "t_read_only")
    if not xguard._later(store.get("utc"), caches.get("utc")):
        bad.append("the seal of the T caches is not older than the label store")
    return bad, (f"label store of the opening {str(opening)[:12]}, made {store.get('utc')}; T caches sealed "
                 f"{caches.get('utc')}")


def _exit_12(f: ExitFacts) -> Tuple[List[str], str]:
    return _exit_lack(f, {"t_item15": ("secondary13",), "secondary_far": ()}), "; ".join(
        f"{k} {_exit_rec(f, k).get('utc')}" for k in ("t_item15", "secondary_far"))


def _exit_gate_v(f: ExitFacts, opening: str) -> str:
    rec = xphase2._get(f.section, "gate_v", opening)
    return ("none" if not rec else "passed" if rec.get("passed") is True
            else "accepted" if xphase2._get(f.section, "gate_v_accepted", opening) else "failed")


def _exit_13(f: ExitFacts) -> Tuple[List[str], str]:
    """An accepted gate V counts as passed (entry 32 (h)); the openings show the stop and fix chain."""
    state, first = _exit_gate_v(f, f.gate_sha256), gate_v_first_start(f.section)
    bad = _exit_lack(f, {"gate_v": ()})
    if state == "failed":
        bad.append("gate V of this opening neither passed nor was accepted")
    seen = "no gate V has started" if first is None else (
        f"outcome data first seen at {first['utc']} ({first['source']}, opening "
        f"{first['opening'] or 'not recorded'})")
    return bad, "; ".join([seen, *(
        f"opening {g[:12]} (approved {r.get('approved')}): gate V {_exit_gate_v(f, g)}"
        for g, r in sorted((f.section.get("guard_open") or {}).items(), key=lambda x: str(x[1].get("utc"))))])


def _exit_14(f: ExitFacts) -> Tuple[List[str], str]:
    bad, n = _exit_lack(f, {"e1": ("category", "g3", "h1"), "designs": ("files",)}), len(xp2calib.ENTRIES)
    designs = _exit_rec(f, "designs")
    if designs and designs.get("n_entries") != n:
        bad.append(f"designs holds {designs.get('n_entries')} of {n} entries")
    if designs and _exit_thresholds(f) is None:
        bad.append("designs names no thresholds.json")
    return bad, f"E1 {_exit_rec(f, 'e1').get('category')}; {designs.get('n_entries')} design entries"


def _exit_thresholds(f: ExitFacts) -> Optional[str]:
    """The SHA-256 of thresholds.json in the designs record of this opening."""
    files = _exit_rec(f, "designs").get("files") or {}
    return next((v["sha256"] for k, v in files.items() if k.endswith("/thresholds.json")), None)


def _exit_15(f: ExitFacts) -> Tuple[List[str], str]:
    bad, n = _exit_lack(f, {"table1_rows": ("n_runs",), "table1_match": ("r_star_set_by",), "table1_f1": ("c_f1",)}), (
        len(xp2table.RUNS))
    rows, match = _exit_rec(f, "table1_rows"), _exit_rec(f, "table1_match")
    if rows and rows.get("n_runs") != n:
        bad.append(f"table1_rows holds {rows.get('n_runs')} of {n} runs")
    if match and "r_star" not in match:  # null when no row reaches a level
        bad.append("table1_match holds no r_star")
    return bad, f"{rows.get('n_runs')} runs; r* {match.get('r_star')}, set by rows {match.get('r_star_set_by')}"


def _exit_16(f: ExitFacts) -> Tuple[List[str], str]:
    bad = _exit_lack(f, {"family": ("hypotheses",), "decisions": ("k2", "k3", "headline")})
    tests, d = _exit_rec(f, "family").get("hypotheses") or {}, _exit_rec(f, "decisions")
    lack = [h for h in rule_v3.HOLM_FAMILY if None in (xphase2._get(tests, h, "p"), xphase2._get(tests, h, "p_holm"))]
    if lack:
        bad.append(f"family holds no p and p_holm for {', '.join(lack)}")
    return bad, f"K2 {d.get('k2')}, K3 {d.get('k3')}, headline {d.get('headline')}"


def _exit_17(f: ExitFacts) -> Tuple[List[str], str]:
    """The environment is that of the day on which the session was timed: the innermost carried_from of a kept
    record."""
    bad = _exit_lack(f, {"timing_session": (), "timing_decisions": ("level", "k1_kill", "g5")})
    rec, n = _exit_rec(f, "timing_session"), (
        len(_EXIT_TIMED_ROWS) * rule_v3.TIMING_SIZE * rule_v3.TIMING_REPEATS)
    timed = rec
    while timed.get("carried_from"):
        timed = timed["carried_from"]
    env = timed.get("environment") or {}
    if rec:
        bad += [text for text, ok in (
            (f"timing_session holds {rec.get('runs')} of {n} runs", rec.get("runs") == n),
            ("the timed code changed during the session", rec.get("timed_code_unchanged") is True),
            ("its thresholds are not those of thresholds.json in the designs record",
             rec.get("thresholds_sha256") is not None and rec["thresholds_sha256"] == _exit_thresholds(f)),
            *((f"the environment of the timed day: {a} is not as rule section {s} has it",
               xphase2._get(env, a, b) is True) for a, b, s in (
                ("machine", "matches_s8_9", "8.9"), ("macos", "matches_s8_9", "8.9"), ("pins", "ok", "15")))
        ) if not ok]
    d = _exit_rec(f, "timing_decisions")
    return bad, (f"{rec.get('runs')} runs; {xphase2._get(env, 'machine', 'chip')}, macOS build "
                 f"{xphase2._get(env, 'macos', 'build')}, pins "
                 f"{'ok' if xphase2._get(env, 'pins', 'ok') is True else 'not ok'}; E2 {d.get('level')}, K1 "
                 f"{d.get('k1_kill')}")


def _exit_18(f: ExitFacts) -> Tuple[List[str], str]:
    return (_exit_lack(f, {k: () for k in ("timing_cpu", "timing_gflops", "timing_verify")}),
            f"timing_verify {_exit_rec(f, 'timing_verify').get('utc')}")


def _exit_19(f: ExitFacts) -> Tuple[List[str], str]:
    return (_exit_lack(f, {k: () for k in xrun.R8A_RECORD_KINDS}),
            "s11 item 7 is cited from timing.json and gflops.json (the records of exit item 18)")


def _exit_20(f: ExitFacts) -> Tuple[List[str], str]:
    bad = _exit_lack(f, {"results_report": ("duties", "flags", "qc12"), "results_figures": ("c8",),
                         "results_read_only": ()})
    rec, fig = _exit_rec(f, "results_report"), _exit_rec(f, "results_figures")
    qc12 = rec.get("qc12") or {}
    if rec and rec.get("duties") != list(DUTY_NAMES):
        bad.append("the reporting duties of results_report are not the closed list")
    lack = [k for k in _EXIT_FLAGS if k not in (rec.get("flags") or {})]
    if rec and lack:
        bad.append(f"results_report holds no flag {', '.join(lack)}")
    if rec and qc12.get("entry") is None:
        why = "DEVIATIONS.md changed other than by appending since the first opening" if qc12.get("n_markers") is None \
            else (f"{qc12['n_markers']} marker line(s) in {qc12.get('n_entries')} entries of DEVIATIONS.md as it stood "
                  f"at the first opening")
        bad.append(f"QC12 values not copied ({why})")
    if fig and fig.get("c8") != ["fig1", "fig2_left"]:
        bad.append("the C8 check did not cover both figures")
    return bad, (f"{rec.get('n_numbers')} numbers traced; s13 item 6 is held by w1 and the refused word "
                 f"\"guaranteed\"")


def _exit_21(f: ExitFacts) -> Tuple[List[str], str]:
    """The gate part holds by itself: the report refuses a stale gate report before it reads the log. A stop after the
    latest final verification, released or not, asks for a new one."""
    events = list(enumerate(f.section.get("events") or []))
    done = [(i, e) for i, e in events if e.get("kind") == "t_final_verification"
            and e.get("gate_report_sha256") == f.gate_sha256][-1:]
    last = [e for _, e in done]
    reruns, restreams, bad = _exit_events(f, "t_rerun"), f.state["restreams"], _exit_holds(f)
    if not last:
        bad.append("no t_final_verification of this opening: run x_report.py verify-all")
    late = [k for k in OUTCOME_KINDS if last and xguard._later(_exit_rec(f, k).get("utc"), last[0].get("utc"))]
    if late:
        bad.append(f"later than the final verification: {', '.join(late)}; run x_report.py verify-all again")
    bad += [f"a stop after the final verification (event {i}): run x_report.py verify-all again" for i, e in events
            if e.get("kind") == "stop" and done and i > done[0][0]]
    bad += [f"t_rerun of {e.get('utc')} without {what}" for e in reruns for what in ("trigger", "approved")
            if not e.get(what)]
    bad += [f"re-stream of {r['place']} without its {what}" for r in restreams for what in ("reason", "approved_utc")
            if not r[what]]
    return bad, "; ".join([
        f"final verification {last[0].get('utc') if last else None}", *([] if _exit_holds(f) else ["no open hold"]),
        "the gate report is fresh", f"{len(reruns)} t_rerun record(s)",
        _exit_n("re-streamed T scene(s)", [f"{r['place']}, approved {r['approved_utc']}" for r in restreams])])


def _exit_22(f: ExitFacts) -> Tuple[List[str], str]:
    bad = [f"entry {n} has no data state" for n, e in sorted(f.entries.items()) if n >= 30 and not e["has_data_state"]]
    bad += [f"the number {n} stands at {k} entries" for n, k in sorted(Counter(f.numbers).items()) if n >= 30 and k > 1]
    later = _exit_later(f)
    return bad, "later than the results report: " + (", ".join(_exit_entry(f, n) for n in later) or "no entry")


def _exit_later(f: ExitFacts) -> List[int]:
    """The entries after the last one that the results report of this opening saw."""
    last = _exit_rec(f, "results_report").get("deviations_last_entry")
    return [] if last is None else [n for n in sorted(f.entries) if n > last]


def _exit_pending(f: ExitFacts) -> Optional[str]:
    """Why item 22 still waits, or None."""
    rec = _exit_rec(f, "results_report")
    if not rec:
        return "no results report of this opening"
    return None if _exit_later(f) else (
        f"no entry later than entry {rec.get('deviations_last_entry')}, the last one that the results report saw")


_EXIT_ITEMS = {1: _exit_1, 2: _exit_2, 3: _exit_3, 4: _exit_4, 5: _exit_5, 6: _exit_6, 7: _exit_7, 8: _exit_8,
               9: _exit_9, 10: _exit_10, 11: _exit_11, 12: _exit_12, 13: _exit_13, 14: _exit_14, 15: _exit_15,
               16: _exit_16, 17: _exit_17, 18: _exit_18, 19: _exit_19, 20: _exit_20, 21: _exit_21, 22: _exit_22}


def exit_items(facts: ExitFacts) -> List[dict]:
    """The 22 items of xphase2.CHECKLIST, {"item", "status", "records", "evidence"} each ("records" from EXIT_RECORDS
    where CHECKLIST names none). A failing machine part wins over a wait (item 22) and over a missing confirmation; a
    confirmation never covers it."""
    out = []
    for x in xphase2.checklist_skeleton():
        n = x["item"]
        bad, evidence = _EXIT_ITEMS[n](facts)
        wait = _exit_pending(facts) if n == 22 else None
        answer = facts.confirmations.get(n) if n in P2_CONFIRMABLE else None
        if bad:
            status, evidence = "not_met", "; ".join([*bad, *([evidence] if evidence else [])])
        elif wait:
            status, evidence = "pending", wait
        elif n in P2_CONFIRMABLE and answer is None:
            status = "needs_confirmation"
            evidence += f"; waits for the author's confirmation (--confirmed {n}=UTC)"
        else:
            status = "met"
        if answer is not None:
            evidence += f"; confirmed by the author at {answer}"
        out.append({"item": n, "status": status, "records": x["records"] or list(EXIT_RECORDS[n]),
                    "evidence": evidence})
    return out


def exit_counts(items: Sequence[Mapping[str, object]]) -> Dict[str, int]:
    return {s: sum(x["status"] == s for x in items) for s in EXIT_STATUSES}


def bind_confirmations(new: Sequence[str], events: Sequence[Mapping[str, object]], gate_sha256: str, gate_utc: str,
                       now: str) -> Dict[int, str]:
    """{item: UTC} in force: the confirmations of the latest p2_exit_report event under the same gate report (never
    those of another one, DEVIATIONS entry 30 (h)), then the texts N=UTC of this command. A text that names no item of
    P2_CONFIRMABLE, one twice, or no calendar time in (gate_utc, now] is refused."""
    last = [e for e in events if e.get("kind") == "p2_exit_report" and e.get("gate_report_sha256") == gate_sha256][-1:]
    out = {int(n): utc for e in last for n, utc in e["confirmations"].items()}
    given: Dict[int, str] = {}
    for text in new:
        n, sep, utc = text.partition("=")
        if not sep:
            raise xrun.RunRefused("--confirmed takes N=YYYY-MM-DDTHH:MM:SSZ")
        if n not in map(str, P2_CONFIRMABLE):
            raise xrun.RunRefused(f"--confirmed takes N=UTC with N one of {list(P2_CONFIRMABLE)}")
        try:
            xguard.parse_utc(utc)
        except ValueError as e:
            raise xrun.RunRefused(f"--confirmed {n}: {e}") from None
        if utc > now:
            raise xrun.RunRefused(f"--confirmed {n}: {utc} lies in the future")
        if utc <= gate_utc:
            raise xrun.RunRefused(f"--confirmed {n}: {utc} is not later than the gate report ({gate_utc})")
        if int(n) in given:
            raise xrun.RunRefused(f"--confirmed names item {n} twice")
        given[int(n)] = utc
    return {**out, **given}


def refuse_early(given: Mapping[int, str], f: ExitFacts) -> None:
    """RunRefused when an answer of this command, ``given`` = {item: UTC}, came before what it confirms: 7 the first
    labels record, 18 timing_verify (the update pause, QE5), 22 the results report and an entry after it. Each of these
    records is written once, so an answer that passed here stays good in every later report."""
    if 22 in given and _exit_pending(f):
        raise xrun.RunRefused(f"--confirmed 22 waits for the entry with the exit approval: {_exit_pending(f)}")
    waits = {7: ("the first labels record", _exit_first_labels(f).get("checked_utc")),
             18: ("timing_verify of this opening", _exit_rec(f, "timing_verify").get("utc")),
             22: ("results_report of this opening", _exit_rec(f, "results_report").get("utc"))}
    for n, (what, utc) in waits.items():
        if n in given and not xguard._later(given[n], utc):
            raise xrun.RunRefused(f"--confirmed {n} waits for {what}: "
                                  + (f"{given[n]} is not later than {utc}" if utc else "no such record"))


def kills_and_stops(section: Mapping[str, object], gate_sha256: str, orders: Sequence[Sequence[str]]
                    ) -> Dict[str, List[str]]:
    """The section "Kills, go-aheads, stops and re-runs" of the exit report as lines, from the log alone: every kill of
    any opening, the go-aheads in the records of this one, what its latest final verification found held, every stop
    with the release that closed it, every re-run of the T caches. Scenes are named by their places, in the words of
    the operator too."""
    events = list(enumerate(section.get("events") or []))
    release = {e.get("stop_index"): (i, e) for i, e in events if e.get("kind") == "release"}

    def closed(i: int) -> str:
        if i not in release:
            return "open"
        j, e = release[i]
        return f"released by event {j} ({e.get('utc')}, {e.get('fix')}): {e.get('reason')}"
    lines = {
        "kills": [f"{k['field'][:2].upper()} ({k['kind']}) of the opening {k['opening']} at {k['utc']}"
                  for k in kills(section)],
        "go-aheads": [f"{k} at {r['go_ahead_after_kill']}" for k in OUTCOME_KINDS
                      for r in [xphase2._get(section, k, gate_sha256) or {}] if r.get("go_ahead_after_kill")],
        "held": [f"{h['kind']} ({h['kill_kind']} of the opening {h['kill_opening']} at {h['kill_utc']})" for h in next((
            e["held"] for _, e in reversed(events) if e.get("kind") == "t_final_verification"
            and e.get("gate_report_sha256") == gate_sha256), [])],
        "stops": [f"event {i} ({e.get('utc')}, {e.get('step')}): {e.get('reason')}"
                  f"{' at ' + e['scene'] if e.get('scene') else ''}; {closed(i)}"
                  for i, e in events if e.get("kind") == "stop"],
        "re-runs": [f"event {i} ({e.get('utc')}): generation {e.get('generation')} after {e.get('previous')}, trigger "
                    f"{e.get('trigger')}, approved {e.get('approved')}, fix {e.get('fix')}, {e.get('note')}: "
                    f"{e.get('reason')}" for i, e in events if e.get("kind") == "t_rerun"]}
    return {name: [exit_text(x, orders) for x in found] for name, found in lines.items()}


def render_exit(items: Sequence[Mapping[str, object]], header: Mapping[str, object],
                lines: Mapping[str, Sequence[str]]) -> str:
    """The exit report: ASCII Markdown in the form of the phase-1 one (xexit.render), then the lines of
    ``kills_and_stops``."""
    n = exit_counts(items)
    out = ["# Phase-2 exit checklist (plan section 7)", "", *(f"- {k}: {v}" for k, v in header.items()), "",
           f"met {n['met']}, not met {n['not_met']}, needs confirmation {n['needs_confirmation']}, pending "
           f"{n['pending']}", "", "| item | status | evidence |", "|---|---|---|"]
    out += ["| {}. {} | {} | {} |".format(x["item"], xphase2.CHECKLIST[x["item"] - 1][0].replace("|", "/"), x["status"],
                                          x["evidence"].replace("|", "/")) for x in items]
    out += ["", "## Kills, go-aheads, stops and re-runs"]
    for name, found in lines.items():
        out += ["", f"{name}:", "", *(f"- {x}" for x in found or ["none"])]
    return "\n".join(out) + "\n"
