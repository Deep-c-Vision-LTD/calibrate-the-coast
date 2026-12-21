"""The report on the results, the figures, the seal of the results folder, the final verification and the exit report
(code round R8b of xview3_dev/PHASE2_PLAN.md, P2-12, run at P2-37, P2-38 and P2-40; DEC33 item 2, DEC35; rule version
4.0 sections 0.3, 9, 13, 14 and 16; contract: R8B_SHEET.md section 5; the pure part is sarscreen.xp2report).

Subcommands:

  results       reads every result file of this opening that the report cites, through x_outcome.results (each is
                compared with its record before it is parsed), DEVIATIONS.md and the numbers of the logs, and writes
                phase2_results.json and phase2_results.md; nothing is computed again (rail 5)
  figures       the data of Fig. 1 and Fig. 2 (left) from the result files of xp2report.READ_FIGURES, after the C8
                check, and the two PDFs when matplotlib is installed (QE2)
  seal-results  compares every file that a record of this opening names, refuses a name that no record names, and makes
                the files and the folder results/xview3/open_<G12> read-only
  verify-all    the final verification (P2-38): every record and every result file, the seals; one t_final_verification
                event per run
  exit-report   the exit report of phase 2 (P2-38), one p2_exit_report event and one report file per run
  check-text    the line check of sarscreen.xp2report on a text written by hand (--file), and the check of the marker
                lines of the QC12 values (--qc12); it writes no record and no file

results, figures and seal-results start with the freeze, x_outcome.start (the checks of x_phase2.py and the token of
the opening that cites the current gate report) and the disk check of the start; then the kill check of x_secondary.py
(decision 20; DEC33 item 11): after a K2 or K1 kill of any opening each needs --go-ahead-after-kill with the UTC time
of the author's go-ahead; then gate V of this opening, passed or accepted, and no second record of the command.
verify-all has the freeze and x_outcome.start alone, exit-report the freeze and the preflight of x_phase2.py alone (it
runs under a hold, after a kill and with gate V failed). One record per command and opening (results_report,
results_figures, results_read_only, under the SHA-256 of the gate report); the files are written first and the record
last, each once. No record, summary, printed line, error text or file of this script holds a T scene ID, a label
position or a label value (the texts of older refusals and stops pass as they are: DEC30 item 5).

How a run ends (exit codes as x_phase2.py; DEC28 item 1):

  0  done.
  2  refused, nothing written: freeze, pins, guard or hold (x_outcome.start); a kill without a valid go-ahead; gate V
     neither passed nor accepted; a record that the command needs is missing (named with the command that makes it);
     its own record stands; a leftover file with other bytes; seal-results: a name in the folder that no record names;
     exit-report: a --confirmed that is out of form or older than what it confirms; check-text: lines to judge by
     hand, or marker lines that are not as the form asks.
  3  disk pause, Ctrl-C or internal error, no hold. An internal error means a fault of the report code (the files were
     compared before): do not repeat the command, ask the author.
  4  stop, a hold until x_phase2.py release: those of x_outcome.start; result_file_changed (DEC29 item 4): a result
     file of this opening is missing or differs from its record; seal-results: read_only_failed.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_cachelist  # noqa: E402
import x_calib  # noqa: E402
import x_download  # noqa: E402
import x_draw  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_secondary  # noqa: E402
import x_tcachelist  # noqa: E402
from sarscreen import (rule_v3, xcfar, xexit, xguard, xnet, xp2calib, xp2labels, xp2report, xp2run,  # noqa: E402
                       xphase2, xroot, xrun)

REPORT, FIGURES, READ_ONLY = "results_report", "results_figures", "results_read_only"
#: {subcommand: the record that it writes once per opening}
RECORDS: Mapping[str, str] = {"results": REPORT, "figures": FIGURES, "seal-results": READ_ONLY}
#: {record kind: the command that makes it}, for the refusals; x_outcome.COMMANDS stays as the timed code has it
COMMANDS: Mapping[str, str] = {**x_outcome.COMMANDS, "t_item15": "x_tlabels.py item15-t",
                               "gate_v_accepted": "x_calib.py accept-v", REPORT: "x_report.py results",
                               FIGURES: "x_report.py figures", READ_ONLY: "x_report.py seal-results"}
#: the approved layouts (DEC35 items 1 and 2)
LAYOUTS: Mapping[str, str] = {"fig1": "A: strip plot by run (DEC35 item 1)",
                              "fig2_left": "A: one row, two group panels (DEC35 item 2; row 8 grey, the screens by the "
                                           "names of the rule: author, 19 Dec 2026)"}
PLANNED_BYTES = 64 * 2 ** 20  # the start guard of results, figures and seal-results
#: the fixed line of check-text --qc12: what it judges is the file at this moment, not the one at an opening
QC12_JUDGED = "judged on DEVIATIONS.md as it is now"
#: the refusals of a command that has no log to write to
_REFUSALS = (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused)


# ------------------------------------------------------------------ shared helpers


def _need(ctx, token, kinds: Sequence[str]) -> dict:
    """The phase2 section, with a record of every one of ``kinds`` at this opening; a missing one is the refusal that
    names its command."""
    section = ctx.log.read()
    for kind in kinds:
        if token.gate_report_sha256 not in (section.get(kind) or {}):
            raise xrun.RunRefused(f"no {kind} record of this opening of the guard: run {COMMANDS[kind]} first")
    return section


def _compare(ctx, listed: Mapping[str, str]) -> Dict[str, bytes]:
    """{key: bytes} of the result files ``listed`` = {"results/xview3/open_<G12>/<name>": SHA-256} (the form of
    xp2report.listed_result_files). A file that is missing, a link, no regular file, unreadable or different is the
    stop result_file_changed, one stop for all of them (DEC29 item 4; the way on is a deviation, DEC28 item 1)."""
    project, data, bad = xp2run.cache_project(), {}, []
    for key, expected in sorted(listed.items()):
        path, found = xrun.guard_path(project.joinpath(*key.split("/")), "result file"), None
        with contextlib.suppress(OSError):
            if path.is_file() and not path.is_symlink():
                data[key] = path.read_bytes()
                found = xrun.sha256_bytes(data[key])
        if found != expected:
            bad.append({"name": key, "expected": expected, "found": found})
    if bad:
        x_phase2._stop(f"{len(bad)} result file(s) of this opening are missing or differ from their record "
                       f"({x_phase2._some([b['name'] for b in bad])})", "result_file_changed", files=bad)
    return data


def _t_ids(ctx) -> List[str]:
    """Every public scene ID that no output may hold: T_order of the t_sets record and every scene of the public G0-X
    log, replaced scenes included."""
    scenes = (x_g0x.read_log(x_holds.default_log(x_holds.PUBLIC)).get(x_g0x.LOG_KEY) or {}).get("scenes") or {}
    return list(dict.fromkeys([*(ctx.log.get("t_sets") or {}).get("T_order", []), *scenes]))


def _summary(ctx, command: str, lines: Sequence[str]) -> str:
    """The summary of a command, written and returned, after no_t_id on its lines."""
    xp2report.no_t_id("\n".join(lines), _t_ids(ctx))
    return ctx.log.write_summary(f"x_report {command}", lines)


def _json_bytes(name: str, content) -> bytes:
    """The bytes of a JSON result file, in the encoding of x_calib._write."""
    text = json.dumps(xrun.jsonable(content), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if '"nan"' in text:
        raise ValueError(f"{name}: an undefined number is not null; nothing is written")
    return text.encode("utf-8")


def _write_files(token, data: Mapping[str, bytes]) -> Dict[str, dict]:
    """{"results/xview3/open_<G12>/<name>": {"sha256", "bytes"}} of the files ``data`` = {name: bytes}, each written
    once: one disk check for all files of the command (QA16), then xrun.atomic_write_bytes in name order. An equal file
    of an interrupted run is taken; one with other bytes is refused (WriteOnceRefused)."""
    folder, out = xp2calib.results_dir(token), {}
    xrun.pre_write_check(folder, sum(map(len, data.values())), step="result files")
    for name, raw in sorted(data.items()):
        done = xrun.atomic_write_bytes(folder / name, raw, what="result file", identical_ok=True)
        out[f"{xrun.RESULTS_ROOT_REL}/{folder.name}/{name}"] = {"sha256": done["sha256"], "bytes": done["bytes"]}
    return out


def _went_ahead(go: Optional[str]) -> dict:
    """The record field of the author's go-ahead after a kill (DEC33 item 11)."""
    return {} if go is None else {"go_ahead_after_kill": go}


def _go_line(go: Optional[str]) -> List[str]:
    return [] if go is None else [f"after the recorded kill, with the author's go-ahead of {go}"]


# ------------------------------------------------------------------ results


def _item10(log: Mapping, split: str) -> Mapping:
    """The details of G0-X item 10 (the values of the column source, s2.7 (iii)) in the labels record of a split."""
    results = log[x_g0x.LOG_KEY]["labels"][split]["results"]
    return next(r["details"] for r in results if r["item"] == 10)


def _inputs(section: Mapping, token, kinds: Sequence[str], read: Sequence[str]) -> dict:
    """{"files_read", "records_read"} of a command: the files ``read`` as the records of ``kinds`` hold them
    (x_outcome.results compared them), and the records."""
    records = {k: section[k][token.gate_report_sha256] for k in kinds}
    return {"files_read": {key: f["sha256"] for k in kinds if k != "timing_verify"  # its files map is flat
                           for key, f in records[k]["files"].items() if Path(key).name in read},
            "records_read": {k: x_cachelist.record_sha256(rec) for k, rec in records.items()}}


def _file_lines(files: Mapping[str, Mapping]) -> List[str]:
    return [f"{Path(key).name}: {f['bytes']} bytes, SHA-256 {f['sha256']}" for key, f in sorted(files.items())]


def run_results(ctx, token, go: Optional[str]) -> str:
    """P2-37: the report on the results. Every record of RESULT_KINDS of this opening stands (DEC35 item 14); the files
    that the report cites are compared and parsed; the numbers of the logs; DEVIATIONS.md, read once; then the report,
    its rendering from the JSON text, the check of the quoted lines against a fresh rendering (sheet 3.8) and the scan
    for scene IDs, all before the two files are written; the record last. Nothing is computed again (rail 5), and no
    label is read."""
    section, gate = _need(ctx, token, xp2report.RESULT_KINDS), token.gate_report_sha256
    read = x_outcome.results(ctx, token, {
        **xp2report.READ, "timing_session": (section["timing_session"][gate]["session_file"],)})
    records = {k: section[k][gate] for k in xp2report.RESULT_KINDS}
    facts = xp2report.log_facts(
        section, gate, c2x=ctx.phase1["c2x"], item8_t=ctx.item8_t, limit_db=xcfar._DIRECT_POWER_MAX_DB,
        item10={"validation": _item10(ctx.v_log, "validation"), "public": _item10(ctx.t_log, "public")},
        record_sha256=x_cachelist.record_sha256)
    if facts["t_size"] != len(ctx.t):
        raise ValueError(f"T_size of the t_sets record is {facts['t_size']}, but T holds {len(ctx.t)} scenes")
    raw = (ctx.project / "DEVIATIONS.md").read_bytes()
    text, orders = raw.decode("utf-8"), xp2report.Orders(ctx.t, ctx.p_order, ctx.d, ctx.v_order)

    def quoted() -> tuple:
        return (xp2report.deviations_state(raw, xexit.deviations_entries(text),
                                           x_tcachelist.deviation_entry_numbers(text), orders),
                xp2report.qc12_state(raw, section["guard_open"], orders))
    content = xp2report.report(read, xp2report.file_sources(records, x_cachelist.record_sha256), facts, *quoted(),
                               gate_report_sha256=gate, go_ahead=go)
    data = _json_bytes(xp2report.RESULTS_JSON, content)
    md = xp2report.render(json.loads(data))
    xp2report.check_rendering(md, *quoted(), read["gflops.json"]["convention"])
    for out in (md, data.decode("utf-8")):
        xp2report.no_t_id(out, _t_ids(ctx))
    files = _write_files(token, {xp2report.RESULTS_JSON: data, xp2report.RESULTS_MD: md.encode("ascii")})
    x_calib._record(
        ctx, token, REPORT, files=files, n_numbers=len(content["numbers"]),
        inputs={"token": token.as_dict(), "phase1_verification_index": x_cachelist.latest_verification(ctx.phase1)[0],
                **_inputs(section, token, xp2report.RESULT_KINDS, read)},
        **{k: content[k] for k in xp2report.RECORD_FIELDS}, **_went_ahead(go))
    return _summary(ctx, "results", [*_file_lines(files), *_result_lines(content), *_go_line(go)])


def _result_lines(content: Mapping) -> List[str]:
    """What ``results`` prints of the decisions, in the words of x_table1.py decide and x_timing.py decide."""
    flags, number = content["flags"], {k: n["value"] for k, n in content["numbers"].items()}
    held = {"H1": flags["w2"]["h1_rejected"], **{h: flags["w3"][h]["rejected"] for h in ("H2", "H3", "H4")},
            "H5": flags["w4"]["rejected"]}
    head, db, q = flags["w2"]["headline"], content["check_60db"], content["qc12"]
    return [f"E1: {number['e1_category']} ({flags['w2']['verb']})",
            f"rejected under Holm: {', '.join(h for h, yes in held.items() if yes) or 'none'}",
            f"K2: {'a kill' if number['k2'] else 'no kill'}; K3: {'the pivot' if number['k3'] else 'no pivot'}",
            f"headline: miss control {_yes(head['miss_control'])}, coastal part {_yes(head['coastal'])}",
            f"E2: {number['e2_level']}",
            f"{db['n_above']} of {db['n_t_scenes']} T scenes have a valid value above 60 dB; the largest valid value "
            f"of T is {db['max_valid_db']:g} dB",
            "QC12: values not copied: stop and ask the author (README step 26)" if q["entry"] is None else
            f"QC12: {q['n_lines']} line(s) copied from entry {q['entry']}",
            f"{len(content['duties'])} reporting duties met"]


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


# ------------------------------------------------------------------ figures


#: the miss-rate axis of both figures: linear from 0 to 0.01, logarithmic above; nothing is clipped (DEC35 items 1, 2)
_LINEAR_TO, _SMR_TICKS, _SMR_LIMITS = 0.01, [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1], (-0.001, 1.15)
_MARKERS: Mapping[float, str] = dict(zip(rule_v3.ALPHAS, ("^", "o", "s")))
#: the six screens that are neither S-CFAR nor the oracle: long; long and short; short; short, spaced; one dot; two dots
_DASHES = ((0, (10, 2)), (0, (10, 2, 3, 2)), (0, (3.5, 1.5)), (0, (3, 5)), (0, (6, 2, 1.2, 2)),
           (0, (6, 2, 1.2, 2, 1.2, 2)))
#: the names of rule sections 4 and 7 for the legend of Fig. 2
_SCREEN_WORDS: Mapping[str, str] = {
    "SEA": "S-SEA", "SEA_O": "S-SEA-O", "CLS800": "S-CLS 800 px", "CLS400": "S-CLS 400 px", "DET2": "S-DET at 1/2",
    "DET4": "S-DET at 1/4", "CFAR": "S-CFAR", "ORACLE": "S-ORACLE"}
_ROW_8_FACE = "0.7"  # marginal CRC; row 9, group-wise CRC, has the same screen, design and shapes


def _smr_axis(ax, which: str) -> None:
    getattr(ax, f"set_{which}scale")("symlog", linthresh=_LINEAR_TO)
    getattr(ax, f"set_{which}lim")(_SMR_LIMITS)
    getattr(ax, f"set_{which}ticks")(_SMR_TICKS, [f"{t:g}" for t in _SMR_TICKS])


def _drawn(x: Sequence, y: Sequence) -> Tuple[list, list]:
    """The points that are defined (None: no ship-bearing unit, or nothing at that threshold)."""
    kept = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    return [a for a, _ in kept], [b for _, b in kept]


def _draw_fig1(doc: Mapping, axes: Sequence) -> None:
    """DEC35 item 1: one column per run of FIG1_RUNS in three blocks, one dot per location, set off across the column by
    its place; a short line at alpha over each CRC column."""
    words = ["1e-4", "1e-6\nnominal Pfa", "1e-8", "0.02", "0.05\nmarginal, alpha", "0.10", "0.02",
             "0.05\ngroup-wise, alpha", "0.10"]
    for ax, panel in zip(axes, xp2report.PANELS):
        runs = [s for s in doc["series"] if s["panel"] == panel]
        for i, (run, (row, value)) in enumerate(zip(runs, xp2report.FIG1_RUNS)):
            n = len(run["x"])
            x, y = _drawn([i + ((k - 1) / max(n - 1, 1) - 0.5) * 0.6 for k in run["x"]], run["y"])
            ax.plot(x, y, linestyle="none", marker="o", markersize=2.5, markerfacecolor="none", markeredgecolor="0.35",
                    markeredgewidth=0.5, clip_on=False)
            if row != "7":
                ax.hlines(value, i - 0.4, i + 0.4, colors="black", linewidth=1.0)
        for x in (2.5, 5.5):
            ax.axvline(x, color="0.8", linewidth=0.5)
        _smr_axis(ax, "y")
        ax.set_xlim((-0.5, len(words) - 0.5))
        ax.set_xticks(list(range(len(words))), words)
    axes[0].set_ylabel("realised SMR per location")


def _draw_fig2(doc: Mapping, axes: Sequence, line) -> Tuple[list, list]:
    """DEC35 item 2: the curve of every screen, the operating points with a marker per alpha (filled for (b'), open for
    (a), light grey for row 8), row 7 as crosses, dashed verticals at the alphas. Returns the handles and the words of
    the legend."""
    dashes = iter(_DASHES)
    style = {s: ("black", "-") if s == "CFAR" else ("0.45", ":") if s == "ORACLE" else ("0.45", next(dashes))
             for s in xp2report.FRONTIER_SCREENS}
    for ax, panel in zip(axes, xp2report.PANELS):
        for s in (s for s in doc["series"] if s["panel"] == panel):
            color, dash = style[s["screen"]]
            if s["kind"] == "curve":
                ax.plot(*_drawn(s["x"], s["y"]), color=color, linestyle=dash, linewidth=0.8, clip_on=False)
            elif s["kind"] == "nominal":
                ax.plot(*_drawn(s["x"], s["y"]), linestyle="none", color="black", marker="x", markersize=4,
                        markerfacecolor="black", clip_on=False)
            else:
                face = "white" if s["design"] == "a" else _ROW_8_FACE if s["row"] == "8" else color
                for alpha, x, y in zip(s["at"], s["x"], s["y"]):
                    if x is not None and y is not None:
                        ax.plot([x], [y], linestyle="none", marker=_MARKERS[alpha], markersize=4, clip_on=False,
                                markeredgecolor=color, markerfacecolor=face)
        for alpha in rule_v3.ALPHAS:
            ax.axvline(alpha, color="0.8", linestyle="--", linewidth=0.5, zorder=0)
        _smr_axis(ax, "x")
        ax.set_ylim((-0.02, 1.02))
        ax.set_xlabel("realised SMR")
    axes[0].set_ylabel("kept fraction")
    point = {"linestyle": "none", "markersize": 4, "color": "black"}
    return ([line([], [], color=c, linestyle=d, linewidth=0.8) for c, d in style.values()]
            + [line([], [], marker=m, **point) for m in _MARKERS.values()]
            + [line([], [], marker="o", markerfacecolor=_ROW_8_FACE, **point),
               line([], [], marker="o", markerfacecolor="white", **point), line([], [], marker="x", **point)],
            [*(_SCREEN_WORDS[s] for s in style), *(f"alpha {a:.2f}" for a in rule_v3.ALPHAS), "row 8, marginal CRC",
             "design (a)", "row 7, nominal Pfa"])


def _matplotlib_pdf(doc: Mapping, figure: str) -> bytes:
    """The PDF of fig1.json ("fig1") or fig2_left.json ("fig2_left") in the layout of DEC35 items 1 and 2, drawn from
    the checked document alone: equal documents give equal bytes (no date, no random number, matplotlib's own defaults
    whatever a settings file says). The font cache stands in the config folder of xnet.offline_env, which is set before
    the first import; the fonts are embedded as TrueType."""
    os.environ["MPLCONFIGDIR"] = str(xnet.config_root() / xnet.MPL_SUBDIR)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
                                "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = Figure(figsize=(7.16, 2.6 if figure == "fig1" else 2.8), layout="constrained")
    axes = list(fig.subplots(1, 2, sharey=True))
    if figure == "fig1":
        _draw_fig1(doc, axes)
    else:
        handles, words = _draw_fig2(doc, axes, Line2D)
        fig.legend(handles, words, loc="outside lower center", ncols=5, fontsize=7, frameon=False,
                   handlelength=4)
    for ax, panel in zip(axes, xp2report.PANELS):
        ax.set_title(xp2report.GROUP_WORDS[panel])
    out = io.BytesIO()
    fig.savefig(out, format="pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    return out.getvalue()


#: the plotting hook of ``figures``; None without matplotlib (QE2 (b): the data files only) and in every test
#: (tests/conftest.py), where a test that needs a plot sets its own stand-in
PLOTTER: Optional[Callable[[Mapping, str], bytes]] = (
    _matplotlib_pdf if importlib.util.find_spec("matplotlib") else None)


def run_figures(ctx, token, go: Optional[str]) -> str:
    """P2-37, QE1 and QE2: the data of Fig. 1 and of Fig. 2 (left) from the compared result files, the C8 check on what
    the data files will hold, then the PDFs of PLOTTER, or the data files only without one; the record last."""
    read, section = x_outcome.results(ctx, token, xp2report.READ_FIGURES), ctx.log.read()
    sources = xp2report.file_sources({k: section[k][token.gate_report_sha256] for k in xp2report.READ_FIGURES},
                                     x_cachelist.record_sha256)
    data = {name: _json_bytes(name, doc) for name, doc in (
        (xp2report.FIG1, xp2report.fig1(read["secondary_locations.json"], read["designs.json"],
                                        read["table1_rows.json"], sources)),
        (xp2report.FIG2, xp2report.fig2(read["secondary_frontier.json"], sources)))}
    docs = {Path(name).stem: json.loads(raw) for name, raw in data.items()}
    for figure, doc in docs.items():
        xp2report.c8_check(doc, figure)
    plotter, said = None, "matplotlib is not installed: the data files only (QE2 (b))"
    if PLOTTER is not None:
        data.update({xp2report.PLOTS[f"{figure}.json"]: PLOTTER(doc, figure) for figure, doc in docs.items()})
        plotter = {"library": "matplotlib", "version": importlib.metadata.version("matplotlib"), "backend": "pdf"}
        said = f"plotted with matplotlib {plotter['version']}"
    files = _write_files(token, data)
    x_calib._record(ctx, token, FIGURES, files=files, inputs=_inputs(section, token, (*xp2report.READ_FIGURES,), read),
                    c8=list(docs), layouts=dict(LAYOUTS), plotter=plotter, **_went_ahead(go))
    return _summary(ctx, "figures", [*_file_lines(files), f"C8 check passed for {', '.join(docs)}; {said}",
                                     *_go_line(go)])


# ------------------------------------------------------------------ seal-results


def _foreign_name(name: str, t_ids: Sequence[str]) -> str:
    try:
        xp2report.no_t_id(name, t_ids)
    except ValueError:
        return "a name holding a T scene ID"
    return name


def run_seal_results(ctx, token, go: Optional[str]) -> str:
    """P2-12 "seal-results verifies and seals results/xview3/ read-only after P2-37", for the folder of this opening
    (DEC35 item 12): every record of the results and of the report stands; every file that one of them names (the void
    session files of the timing too) equals its record, else the stop result_file_changed; a name in the folder that no
    record names is a refusal (.DS_Store stays as it is); then the files and the folder lose their write bits, a
    failure being the stop read_only_failed with nothing restored; the record last."""
    section = _need(ctx, token, (*xp2report.RESULT_KINDS, *xp2report.REPORT_KINDS))
    listed = xp2report.listed_result_files(section, token.gate_report_sha256)
    _compare(ctx, listed)
    project = xp2run.cache_project()
    folders, tolerated, other = x_phase2._seal_folders(project, {"files": sorted(listed), "folders": []})
    if other:
        t_ids = _t_ids(ctx)
        names = [_foreign_name(n.rpartition("/")[2], t_ids) for n in other]
        raise xrun.RunRefused(f"{len(other)} name(s) in the results folder of this opening that no record names "
                              f"({x_phase2._some(names)}): nothing is sealed")
    order, modes, already = [*sorted(listed), *folders], {}, 0
    for n, rel in enumerate(order):
        try:
            done = xrun.make_read_only(project.joinpath(*rel.split("/")), what="result file")
        except (OSError, ValueError) as e:
            x_phase2._stop(f"{rel} could not be made read-only ({type(e).__name__}); {n} done, {len(order) - n} left, "
                           f"nothing is restored", "read_only_failed", name=rel, n_done=n, n_left=len(order) - n)
        modes[rel] = {m: done[m] for m in ("mode_before", "mode_after")}
        already += not done["changed"]
    x_calib._record(ctx, token, READ_ONLY, files={k: {"sha256": sha, **modes[k]} for k, sha in listed.items()},
                    folders={f: modes[f] for f in folders}, tolerated=tolerated, already_read_only=already,
                    n_files=len(listed), **_went_ahead(go))
    return _summary(ctx, "seal-results", [f"{len(listed)} files and {len(folders)} folder are read-only ({already} "
                                          f"were already)", *_go_line(go)])


# ------------------------------------------------------------------ check-text


def _outside_text(file: str, project: Path) -> str:
    """The text of a file that does not lie in the project folder, by its real path."""
    path = xrun.guard_path(file, "text file")
    if any(p.exists() and p.samefile(project) for p in Path(os.path.realpath(path)).parents):
        raise xrun.RunRefused("the text file lies in the project folder: check-text reads a draft outside of it")
    return path.read_bytes().decode("utf-8")


def _listed_lines(text: str, deviations: str) -> Tuple[int, List[str]]:
    """The line check with every flag false, so every claim sentence and every word of the closed list is listed (DEC35
    item 7). The titles of the DEVIATIONS entries are taken out of a line first. Line numbers and keys only."""
    titles = sorted({e["title"] for e in xexit.deviations_entries(deviations).values()} - {""}, key=len, reverse=True)
    out = []
    for n, line in enumerate(text.splitlines(), start=1):
        for title in titles:
            line = line.replace(title, " ")
        keys = xp2report.line_faults(xp2report.Line("secondary", "-", line), xp2report.NO_FLAGS, {})
        low = line.lower()
        if ("95% ci" in low or "confidence interval" in low) and "design (c)" in low:
            keys = [*keys, "interval of design (c)"]
        if keys:
            out.append(f"line {n}: {'; '.join(dict.fromkeys(keys))}")
    if not out:
        return x_phase2.EXIT_OK, ["no line is listed"]
    return x_phase2.EXIT_REFUSED, [*out, f"{len(out)} line(s) to judge by hand"]


def _between_markers(text: str) -> str:
    """The raw text between the two marker lines of a piece that is in form, "" without markers."""
    lines = text.splitlines(keepends=True)
    at = [i for i, x in enumerate(lines) if x.rstrip() in (xp2report.QC12_BEGIN, xp2report.QC12_END)]
    return "".join(lines[at[0] + 1:at[1]]) if at else ""


def _qc12_draft(draft: str, deviations: str) -> Tuple[int, List[str]]:
    """check-text --file DRAFT --qc12 (DEC35 item 8): what would make an entry draft spoil the published values of QC12
    once it is appended. One entry per draft; rule, heading and State lines above its entry line are allowed."""
    pieces = [(n, t, xp2report.qc12_lines(t)) for n, t in xp2report.deviation_entry_texts(draft)]
    n_draft = sum(q["n_markers"] for _, _, q in pieces)
    n_project = xp2report.qc12_lines(deviations)["n_markers"]
    n_lines = len(x_tcachelist.deviation_entry_numbers(draft))
    inside = "".join(_between_markers(t) for _, t, q in pieces if q["in_form"])
    faults = [text for text, bad in (
        (f"the draft holds {n_lines} entry lines, not one", n_lines != 1),
        ("a marker line stands above the entry line", any(n is None and q["n_markers"] for n, _, q in pieces)),
        ("the marker lines are out of form: the first, then the values, then the second, each marker once", not all(
            q["in_form"] for _, _, q in pieces)),
        ("a character that is not ASCII stands between the marker lines", not inside.isascii()),
        ("a backslash stands between the marker lines", "\\" in inside),
        ("DEVIATIONS.md already holds a marker line", n_draft > 0 and n_project > 0)) if bad]
    return x_phase2.EXIT_REFUSED if faults else x_phase2.EXIT_OK, [
        f"marker lines: {n_draft} in the draft, {n_project} in DEVIATIONS.md", QC12_JUDGED, *faults]


def _qc12_project(deviations: str) -> Tuple[int, List[str]]:
    """check-text --qc12 (right before the approval of the first opening; DEC35 item 8): exactly one entry of the whole
    DEVIATIONS.md holds marker lines, and they are one pair in form."""
    held = [(n, q) for n, q in ((n, xp2report.qc12_lines(t)) for n, t in xp2report.deviation_entry_texts(deviations))
            if q["n_markers"]]
    good = len(held) == 1 and held[0][1]["in_form"] and held[0][0] is not None
    return x_phase2.EXIT_OK if good else x_phase2.EXIT_REFUSED, [
        f"marker lines: {sum(q['n_markers'] for _, q in held)} in {len(held)} entries of DEVIATIONS.md", QC12_JUDGED,
        f"the pair stands in entry {held[0][0]}" if good else "not exactly one pair in form"]


def check_text(args, project: Path) -> int:
    """check-text from end to end, its exit code returned: never under xp2run.guarded_main, since it writes no record
    and no file, and a stop or an internal error of it must hold nothing."""
    try:
        xroot.verify_freeze(project)
        draft = None if args.file is None else _outside_text(args.file, project)
        deviations = (project / "DEVIATIONS.md").read_bytes().decode("utf-8")
        if not args.qc12:
            code, lines = _listed_lines(draft, deviations)
        else:
            code, lines = _qc12_project(deviations) if draft is None else _qc12_draft(draft, deviations)
        print("\n".join(lines))
        return code
    except _REFUSALS as e:
        print(f"x_report: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001  (the message may repeat a line of the text)
        print(f"x_report: {type(e).__name__} at {' > '.join(xrun._where(e))}", file=sys.stderr)
        return xrun.EXIT_INTERNAL


# ------------------------------------------------------------------ verify-all and exit-report

#: the records of the opening that verify-all asks for, whatever was killed; those of xp2report.HELD_BY_KILL may be
#: absent after a kill that holds them
VERIFY_REQUIRED = ("t_item15", "gate_v", "e1", "designs", "table1_rows", "table1_match", "table1_f1", "family",
                   "decisions")
EXIT_REPORT_PREFIX = "x_phase2_exit_report_"


def run_verify_all(ctx, token, args) -> Tuple[int, str]:
    """P2-38, the final verification (sheet section 5.5). x_outcome.start has checked the freeze, the gate report, the
    code of the opening, the seal of the T caches and of the D fine-cell caches, the labels record and every hold. Here:
    the records of this opening (after a K2 or K1 kill of any opening those that it holds may be absent; no go-ahead is
    asked for, DEC33 item 11), every result file that they name (the stop result_file_changed), the seal of the results
    folder unless it is held (a write bit or a name that no record holds is a refusal, DEC35 item 12), the T label store
    with its seal. Then the event t_final_verification, which may be written again."""
    gate, project = token.gate_report_sha256, xp2run.cache_project()
    section = _need(ctx, token, VERIFY_REQUIRED)
    by = xp2report.held_by(section)
    held = [k for k in xp2report.HELD_BY_KILL["k2"] if k in by and gate not in (section.get(k) or {})]
    accepted = () if section["gate_v"][gate]["passed"] is True else ("gate_v_accepted",)
    _need(ctx, token, (*accepted, *(k for k in xp2report.HELD_BY_KILL["k2"] if k not in held)))
    listed = xp2report.listed_result_files(section, gate)
    _compare(ctx, listed)
    if "results_read_only" not in held:
        folders, _, other = x_phase2._seal_folders(project, {"files": listed, "folders": []})
        writable = [n for n in (*listed, *folders) if not xrun.is_read_only(project / n)]
        if writable or other:
            raise xrun.RunRefused(f"{len(writable)} name(s) of the sealed results folder of this opening are writable, "
                                  f"{len(other)} stand in no record (folder open_{gate[:12]}): README step 27")
    with x_outcome.no_label_text():
        store = xp2labels.load_t_labels(token, section)
    seal = section[xp2labels.SEAL][store.opening]
    writable = [n for n in (*seal["files"], *seal["folders"]) if not xrun.is_read_only(project / n)]
    if writable:
        raise xrun.RunRefused(f"{len(writable)} name(s) of the T label store are writable (folder "
                              f"open_{store.opening[:12]}): README step 27")
    kinds = [k for k in xp2report.OUTCOME_KINDS if gate in (section.get(k) or {})]
    ctx.log.append_event(xrun.make_record(
        "t_final_verification", gate_report_sha256=gate, t_read_only_index=token.t_read_only_index,
        generation=token.generation, labels_opening=store.opening[:12], n_label_files=len(store.files), kinds=kinds,
        held=[{"kind": k, "kill_kind": by[k]["kind"], "kill_utc": by[k]["utc"], "kill_opening": by[k]["opening"]}
              for k in held], n_result_files=len(listed), environment=ctx.env))
    lines = [f"opening {gate[:12]}: {len(kinds)} records, {len(listed)} result files and {len(store.files)} T label "
             f"files stand as recorded; the T caches and the label store are sealed",
             "the results folder is " + ("not sealed (held)" if "results_read_only" in held else "sealed")]
    lines += [f"{k}: absent, held by {by[k]['field'][:2].upper()} of the opening {by[k]['opening']} ({by[k]['utc']})"
              for k in held]
    return x_phase2.EXIT_OK, _summary(ctx, "verify-all", lines)


def _exit_state(ctx) -> dict:
    """What the exit report needs beside the phase2 section: the manifest, the draw, the downloader states and the two
    G0-X logs as x_phase2._logs_state reads them (a refusal there stays one), then every hold of phase 2 without
    raising, as places and counts, never the text of a refusal (those name scenes). A hold state that cannot be read is
    said ("unreadable"), never taken for no hold (sheet section 5.6)."""
    manifest, ctx.manifest_sha256, _ = x_draw.read_frozen_manifest(ctx.project, ctx.rule_check)
    draw, ctx.draw_sha256 = x_phase2._read_draw(ctx.project)
    ctx.expected = x_download.checked_draw(manifest, ctx.manifest_sha256, draw, ctx.rule_check, ctx.draw_sha256)
    ctx.v_order, ctx.p_order = (list(ctx.expected["splits"][s]["order"]) for s in (x_phase2.D_SPLIT, x_phase2.T_SPLIT))
    ctx.states = x_g0x.scene_states(ctx.gate.root, manifest, gate=ctx.gate)
    t_path = x_holds.default_log(x_holds.PUBLIC)
    ctx.v_log, ctx.t_log = x_g0x.read_log(x_holds.default_log(x_holds.VALIDATION)), x_g0x.read_log(t_path)

    section = ctx.log.read()
    sets = section.get("t_sets") or {}
    t = list(sets.get("T_order") or [])
    orders = (t, ctx.p_order, list((ctx.phase1.get("d_sets") or {}).get("D") or []), ctx.v_order)

    def places(scenes) -> List[str]:
        return [xp2report.t_places(s, *orders) for s in scenes]
    holds, unreadable = [], False
    try:
        holds += [f"G0-X stop at {p}" for p in places(x_holds.validation_held(ctx.states, ctx.v_order))]
        holds += [f"validation labels record: item {r['item']}" for r in x_holds.validation_labels_stops()]
    except (x_holds.HoldLogError, x_holds.RealLogRefused):
        unreadable = True
    received = x_g0x.received_in_order(ctx.states, ctx.p_order)
    holds += [f"G0-X stop at {p}" for p in places(
        x_g0x.held_in_order(ctx.states, received, t_path, x_phase2.T_SPLIT))]
    holds += [f"phase2 event {h['index']}: {h['reason']}" + "".join(
        f" at {p}" for p in places([h["scene"]] if h["scene"] else [])) for h in ctx.log.open_holds()]

    results = xphase2.results_of(ctx.states, ctx.p_order)
    last = max((i for i, s in enumerate(ctx.p_order) if s in t), default=0)
    cut = None
    if sets.get("T_end") == "cut under contingent C-X2":
        i = x_g0x.cx2_cut_index(ctx.p_order, ctx.gate.root, gate=ctx.gate)
        if i is not None:
            rec = next(r for r in x_g0x.cx2_cut_records(ctx.gate.root, gate=ctx.gate) if r["scene"] == ctx.p_order[i])
            cut = {"place": f"public place {i + 1}", "utc": rec.get("utc"), "free_gib": rec.get("free_gib")}
    undecided = {s for s, _ in xguard.t_item_problems(t, public_g0x=ctx.g0x_t, outcomes={
        s: ctx.states[s].outcome() for s in t if s in ctx.states})}
    return {"orders": orders, "holds": holds, "unreadable": unreadable,
            "pending": places(x_download.pending_t_restreams(ctx.states, received, section)),
            "restreams": [{"place": p, **{k: ctx.states[s].accepted.get(k) for k in ("approved_utc", "accepted_utc")},
                           "reason": ctx.states[s].accepted.get("restream_reason")}
                          for s, _ in x_download.restreamed_t_scenes(ctx.states, t) for p in places([s])],
            "undecided": places([s for s in t if s in undecided]),
            "replaced": [{"place": f"public place {i + 1}", "result": results.get(s, "not resolved")}
                         for i, s in enumerate(ctx.p_order[:last]) if s not in t], "cut": cut}


def run_exit_report(ctx, args) -> Tuple[int, str]:
    """P2-38, the exit report (sheet section 5.6): the 22 items of plan section 7 from the records alone, for the
    opening of the current gate report, one file logs/x_phase2_exit_report_<UTC>.md and one p2_exit_report event. No
    token: it runs under a hold, after a kill and with gate V failed, and may run again. A --confirmed of this command
    that came before what it confirms is refused, nothing written (xp2report.refuse_early). Exit 0 whenever the report
    is written, whatever it says."""
    section, now = ctx.log.read(), xguard.utc_now()
    events = section.get("events") or []
    confirmations = xp2report.bind_confirmations(args.confirmed, events, ctx.gate_sha, ctx.gate_utc, now)
    state = _exit_state(ctx)
    deviations = xrun.guard_path(ctx.project / x_g0x.DEVIATIONS_NAME, x_g0x.DEVIATIONS_NAME).read_text(encoding="utf-8")
    item9 = x_g0x.latest_item9(ctx.g0x_t, "label", "public") or {}
    facts = xp2report.ExitFacts(
        section=section, g0x=ctx.g0x_t, gate_sha256=ctx.gate_sha, entries=xexit.deviations_entries(deviations),
        numbers=x_tcachelist.deviation_entry_numbers(deviations), orders=state["orders"], state=state,
        item9_sha256=(item9.get("details") or {}).get("sha256") if item9.get("passed") is True else None,
        confirmations=confirmations)
    xp2report.refuse_early(xp2report.bind_confirmations(args.confirmed, (), ctx.gate_sha, ctx.gate_utc, now), facts)
    items = xp2report.exit_items(facts)
    counts, answers = xp2report.exit_counts(items), {str(n): utc for n, utc in sorted(confirmations.items())}
    text = xp2report.render_exit(items, {
        "written (UTC)": now, "gate report SHA-256": ctx.gate_sha, "gate report (UTC)": ctx.gate_utc,
        "confirmations": ", ".join(f"{n}={utc}" for n, utc in answers.items()) or "none"},
        xp2report.kills_and_stops(section, ctx.gate_sha, state["orders"]))
    folder = x_holds.guard_log(xrun.guard_path(x_holds.default_log(x_holds.PUBLIC).parent, "exit report folder"),
                               "exit report folder")
    stem = f"{EXIT_REPORT_PREFIX}{now.replace('-', '').replace(':', '')}"
    name = next(n for n in (f"{stem}{f'_{i}' if i else ''}.md" for i in range(100)) if not os.path.lexists(folder / n))
    data = text.encode("ascii")
    record = xrun.make_record(
        "p2_exit_report", report_file=name, report_sha256=xrun.sha256_bytes(data), items=items, counts=counts,
        confirmations=answers, kills=xp2report.kills(section), gate_report_sha256=ctx.gate_sha, environment=ctx.env)
    for said in (text, json.dumps(record)):
        xp2report.no_t_id(said, _t_ids(ctx))
    xrun.pre_write_check(folder, len(data), step="exit report")
    xrun.atomic_write_bytes(folder / name, data, what="exit report")
    ctx.log.append_event(record)
    return x_phase2.EXIT_OK, _summary(ctx, "exit-report", [
        f"exit report {name}: met {counts['met']}, not met {counts['not_met']}, needs confirmation "
        f"{counts['needs_confirmation']}, pending {counts['pending']}",
        *(f"  item {x['item']}: {x['status']}" for x in items if x["status"] != "met")])


# ------------------------------------------------------------------ the command line


RUNNERS: Mapping[str, Callable] = {"results": run_results, "figures": run_figures, "seal-results": run_seal_results}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="x_report.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in (*RECORDS, "verify-all", "exit-report"):
        p = sub.add_parser(cmd)
        p.add_argument("--root", default=None, help="data root (default: xroot.data_root(None))")
        if cmd in RECORDS:
            p.add_argument("--go-ahead-after-kill", default=None, metavar="UTC",
                           help="the time of the author's go-ahead after a K2 or K1 kill, YYYY-MM-DDTHH:MM:SSZ")
        if cmd == "exit-report":
            p.add_argument("--confirmed", action="append", default=[], metavar="N=UTC",
                           help="the author confirmed exit item N at this time, N=YYYY-MM-DDTHH:MM:SSZ; repeatable")
    p = sub.add_parser("check-text")
    p.add_argument("--file", default=None, help="the text to check, outside the project")
    p.add_argument("--qc12", action="store_true", help="check the marker lines of the QC12 values instead")
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    xroot.verify_freeze(project)
    if args.cmd == "exit-report":
        return run_exit_report(x_phase2._preflight(args, project, log, env), args)
    ctx, token = x_outcome.start(args, project, log, env)
    if args.cmd == "verify-all":
        return run_verify_all(ctx, token, args)
    xrun.start_guard(xp2run.results_root(), PLANNED_BYTES, step=args.cmd)
    go = x_secondary._go_ahead(ctx, what="each of the x_report.py commands results, figures and seal-results")
    xp2calib.require_gate_v(token, ctx.log.read())
    x_calib._refuse_second(ctx, token, RECORDS[args.cmd])
    return x_phase2.EXIT_OK, RUNNERS[args.cmd](ctx, token, go)


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files, DEVIATIONS.md and logs/x_draw.json) is injectable for
    tests only; the command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        ap = _parser()
        args = ap.parse_args(argv)
        if args.cmd == "check-text" and args.file is None and not args.qc12:
            ap.error("check-text needs --file, --qc12 or both")
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else x_phase2.EXIT_REFUSED
    if args.cmd == "check-text":
        return check_text(args, proj)
    try:
        log = xp2run.Phase2Log()
    except _REFUSALS as e:
        print(f"x_report: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
