"""Table I, the family of hypotheses and the decisions behind the outcome guard (code round R6b of
xview3_dev/PHASE2_PLAN.md, P2-09a; DEC29; rule version 4.0 sections 0.3, 7 to 10, 12 and 14; contract: INTERFACES.md
section 20.31).

Subcommands, in the order of plan P2-31. Each starts with the freeze and x_outcome.start: the checks of x_phase2.py and
the token of the opening that cites the current gate report. Each needs gate V of this opening, passed or accepted, and
the records of the files that it reads; every file is compared with its record before a label is read. One result file
per command lies beside those of x_calib.py, its record under (kind, SHA-256 of that gate report) in the phase2 section.
The file is written first and the record last, each once: an interrupted run is given again and accepts its file with
the same bytes alone. The records hold totals alone and name no T scene.

  rows    the 34 runs of the 14 rows: kept units, SMR, the secondary losses, the nominal runs
          (reads thresholds.json; writes table1_rows.json)
  match   the detections of every run against the label rows: r* (C4), false positives, AP_pt
          (reads thresholds.json; writes table1_match.json)
  f1      the official F1 of the rows 2, 3 and 9 at c_F1; the shoreline from the sealed official.npz, not the archive
          (reads thresholds.json; writes official_f1.json)
  family  H2 to H5 with recalibration in every replicate, Holm over H1 to H5
          (reads h1.json, table1_rows.json, table1_match.json; writes family.json)
  decide  G3, K2, K3 and the conditions of the headline; reads no label and no cache
          (reads e1.json, designs.json, family.json; writes decisions.json)

How a run ends (exit codes as x_phase2.py):

  0  done; also a K2 kill, a K3 pivot, r* below 0.70 or none, a hypothesis that is not rejected. After a kill or a pivot
     the last line asks for the author; nothing is locked.
  2  refused: freeze, pins, guard or hold; a linked folder on the way to the results or the label store
     (x_outcome.start); gate V neither passed nor accepted; a record that the command needs is missing; its own record
     stands; a leftover file with other bytes; an unknown option.
  3  disk pause, Ctrl-C or internal error, no hold: the same command again, except after the guard of
     xp2table._need_as_the_rule (ask the author, DEC30 item 1). While labels are in memory, an error that is no named
     stop, refusal or pause is recorded by its class and place alone.
  4  stop, a hold until x_phase2.py release: those of x_outcome.start and of x_calib.joined, and result_file_changed
     (DEC29 item 4): result files of this opening are missing or differ from their record.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_calib  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_tlabels  # noqa: E402
from sarscreen import rule_v3, xgates, xp2calib, xp2run, xp2table, xroot, xrun  # noqa: E402

ROWS, MATCH, F1, FAMILY, DECISIONS = "table1_rows", "table1_match", "table1_f1", "family", "decisions"  # record kinds
FILES = {ROWS: "table1_rows.json", MATCH: "table1_match.json", F1: "official_f1.json", FAMILY: "family.json",
         DECISIONS: "decisions.json"}
_THRESHOLDS = {x_calib.DESIGNS: ("thresholds.json",)}
#: {record kind of a command: {record kind that it needs: the result files that it reads}}
READS: Mapping[str, Mapping[str, Sequence[str]]] = {
    ROWS: _THRESHOLDS, MATCH: _THRESHOLDS, F1: _THRESHOLDS,
    FAMILY: {x_calib.E1: ("h1.json",), ROWS: (FILES[ROWS],), MATCH: (FILES[MATCH],)},
    DECISIONS: {x_calib.E1: ("e1.json",), x_calib.DESIGNS: ("designs.json",), FAMILY: (FILES[FAMILY],)}}
ASK = "ask the author before any timing"


# ------------------------------------------------------------------ the two ends of every command


def _begin(ctx, token, kind: str) -> Tuple[str, Dict[str, object]]:
    """("passed" or "accepted", {file name: content}) after the refusals, before a label is read."""
    gate = xp2calib.require_gate_v(token, ctx.log.read())
    x_calib._refuse_second(ctx, token, kind)
    return gate, x_outcome.results(ctx, token, READS[kind])


def _end(ctx, token, kind: str, content: Mapping[str, object], lines: List[str], **fields) -> Tuple[int, str]:
    """The result file, then the record, then the summary."""
    files = x_calib._write(token, {FILES[kind]: content})
    x_calib._record(ctx, token, kind, files=files, **fields)
    return x_phase2.EXIT_OK, ctx.log.write_summary(f"x_table1 {ctx.args.cmd}", lines)


def _scenes(ctx, token, j, store) -> Dict[str, xp2table.TScene]:
    """{T scene: both detector passes with the label rows}, the sealed caches of one scene in memory at a time."""
    reader, out = x_tlabels._reader(token), {}
    for sid in ctx.t:
        caches = {kind: x_tlabels._sealed(reader, sid, kind) for kind in xp2table.TABLE_KINDS}
        out[sid] = xp2table.table_scene(token, j, sid, {**caches, "labels": store.caches[sid]})
    return out


def _n(x: Optional[float]) -> str:
    return "undefined" if x is None else f"{x:.4g}"


def _run(r: Mapping[str, object]) -> str:
    return f"row {r['row']}" + ("" if r["alpha"] is None else f" at {r['alpha']}")


# ------------------------------------------------------------------ the subcommands


def run_rows(ctx, token) -> Tuple[int, str]:
    gate, read = _begin(ctx, token, ROWS)
    with x_outcome.no_label_text():
        j, store = x_calib.joined(ctx, token)
        content = xp2table.row_metrics(token, j, read["thresholds.json"])
    lines = []
    for r in content["rows"]:
        p = r["pooled"]
        lines.append(f"{_run(r)}: kept {_n(p['kept_fraction'])} (open sea {_n(p['kept_fraction_open_sea'])}, coastal "
                     f"{_n(p['kept_fraction_coastal'])}), SMR open sea {_n(p['smr_open_sea'])}, coastal "
                     f"{_n(p['smr_coastal'])}, {_n(r['windows_per_scene'])} windows per scene")
    return _end(ctx, token, ROWS, content, lines, n_runs=len(content["rows"]), gate=gate,
                inputs=x_calib._inputs(ctx, token, store))


def run_match(ctx, token) -> Tuple[int, str]:
    gate, read = _begin(ctx, token, MATCH)
    with x_outcome.no_label_text():
        j, store = x_calib.joined(ctx, token)
        content = xp2table.row_matching(token, j, read["thresholds.json"], _scenes(ctx, token, j, store))
    more = content["r_primary_exploratory"]  # r* below 0.70: the numbers at 0.70 too, exploratory (DEC29 item 5)
    lines = [f"r* = {_n(content['r_star'])}, set by row(s) {', '.join(content['r_star_set_by']) or 'none'}; not "
             f"reached: {', '.join(content['not_reached']) or 'none'}",
             *[f"{_run(r)}: {_n(r['at_r_star']['fp_per_scene'])} false positives per scene at r*"
               + (f", {_n(r['at_r_primary']['fp_per_scene'])} at {rule_v3.R_STAR:.2f} (exploratory)" if more else "")
               + f", AP_pt {_n(r['ap_pt'])}" for r in content["rows"]]]
    return _end(ctx, token, MATCH, content, lines, r_star=content["r_star"], r_star_set_by=content["r_star_set_by"],
                not_reached=content["not_reached"], gate=gate, inputs=x_calib._inputs(ctx, token, store))


def run_f1(ctx, token) -> Tuple[int, str]:
    gate, read = _begin(ctx, token, F1)
    c_f1 = ctx.phase1["c_f1"]["c_f1"]
    with x_outcome.no_label_text():
        j, store = x_calib.joined(ctx, token)
        scenes, reader = _scenes(ctx, token, j, store), x_tlabels._reader(token)
        contours = {sid: x_tlabels._sealed(reader, sid, "official")[0]["contour_rc"] for sid in ctx.t}
        content = xp2table.official_rows(token, j, read["thresholds.json"], scenes, contours, c_f1)
    lines = [f"row {r['row']}: F1_D {_n(r['f1_d']['f1'])}, F1_S {_n(r['f1_s']['f1'])}, vessel recall "
             f"{_n(r['vessel_recall'])}; scenes not scored: {len(r['f1_d']['unscored']['no_prediction'])} without a "
             f"prediction, {len(r['f1_d']['unscored']['no_ground_truth'])} without an object" for r in content["rows"]]
    return _end(ctx, token, F1, content, lines, c_f1=c_f1, gate=gate, inputs=x_calib._inputs(ctx, token, store))


def run_family(ctx, token) -> Tuple[int, str]:
    gate, read = _begin(ctx, token, FAMILY)
    with x_outcome.no_label_text():
        j, store = x_calib.joined(ctx, token)
        content = xp2table.run_family(token, j, _scenes(ctx, token, j, store), read["table1_rows.json"],
                                      read["table1_match.json"], read["h1.json"])
    lines = []
    for name, h in content["hypotheses"].items():
        interval = "undefined" if h["ci"] is None else " to ".join(_n(x) for x in h["ci"])
        blocks = f", in the blocks {_n(h['delta_blocks'])}" if "delta_blocks" in h else ""
        lines.append(f"{name}: delta {_n(h['delta'])}{blocks}, interval {interval}, p {_n(h['p'])}, adjusted p "
                     f"{_n(h['p_holm'])}, {'' if h['reject'] else 'not '}rejected")
    verdicts = {n: {k: h[k] for k in ("delta", "p", "p_holm", "reject")} for n, h in content["hypotheses"].items()}
    return _end(ctx, token, FAMILY, content, lines, hypotheses=verdicts, gate=gate,
                inputs=x_calib._inputs(ctx, token, store))


def run_decide(ctx, token) -> Tuple[int, str]:
    gate, read = _begin(ctx, token, DECISIONS)
    e1, h = read["e1.json"]["category"], read["family.json"]["hypotheses"]
    kept = {g: tuple(h[x][k] for k in ("kept_a", "kept_b", "n_units")) for g, x in (("open_sea", "H2"),
                                                                                    ("coastal", "H3"))}
    k2 = xgates.k2(e1, read["designs.json"]["e1_rule_descriptive"]["category"])
    k3 = xgates.k3(h["H2"]["reject"], h["H3"]["reject"], kept)
    head = xgates.headline(e1, h["H1"]["reject"])
    content = {"gate_v": gate, "e1": e1, "g3": xgates.g3(e1), "k2": k2, "k3": k3, "headline": head}
    lines = [f"gate V {gate}; E1: {e1}", f"K2: {'kill' if k2 else 'no kill'}; K3: {'pivot' if k3 else 'no pivot'}",
             f"headline: miss control {'yes' if head['miss_control'] else 'no'}, coastal part "
             f"{'yes' if head['coastal'] else 'no'}", *([ASK] if k2 or k3 else [])]
    return _end(ctx, token, DECISIONS, content, lines, k2=k2, k3=k3, headline=head, gate=gate,
                inputs={"token": token.as_dict()})


# ------------------------------------------------------------------ command line


RUNNERS: Dict[str, Callable[..., Tuple[int, str]]] = {
    "rows": run_rows, "match": run_match, "f1": run_f1, "family": run_family, "decide": run_decide}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Table I, H2 to H5 and the decisions behind the outcome guard (code "
                                             "round R6b).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase2._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    for cmd, text in (("rows", "kept units and miss rates of every row"), ("match", "r*, false positives and AP_pt"),
                      ("f1", "the official F1 of the rows 2, 3 and 9"), ("family", "H2 to H5 and Holm over H1 to H5"),
                      ("decide", "K2, K3 and the conditions of the headline")):
        sub.add_parser(cmd, parents=[common], help=text)
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    xroot.verify_freeze(project)
    ctx, token = x_outcome.start(args, project, log, env)
    xrun.start_guard(xp2run.results_root(), x_calib.PLANNED_BYTES, step=args.cmd)
    return RUNNERS[args.cmd](ctx, token)


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests only; the
    command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else x_phase2.EXIT_REFUSED
    try:
        log = xp2run.Phase2Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_table1: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
