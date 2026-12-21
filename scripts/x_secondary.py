"""The secondary and exploratory analyses behind the outcome guard (code round R8a of xview3_dev/PHASE2_PLAN.md, P2-12,
run at P2-36; DEC33; rule version 4.0 sections 0.3, 10, 11 and 13; contract: R8A_SHEET.md sections 6 and 9).

Subcommands, one per record kind of sarscreen.xp2secondary.KINDS and in that order. Each starts with the freeze,
x_outcome.start (the checks of x_phase2.py and the token of the opening that cites the current gate report) and the disk
check of the start, then the kill check below. Each needs gate V of this opening, passed or accepted, the decisions
record of x_table1.py decide (P2-31 comes first) and the records of the files that it reads; every file is compared with
its record before a label is read. One result file per command, <record kind>.json, lies beside those of x_calib.py and
x_table1.py, its record under (kind, SHA-256 of that gate report) in the phase2 section; the file is written first and
the record last, each once. A record holds the files with their SHA-256, the inputs with the SHA-256 of every result
file and record read, the detection B and the go-ahead after a kill; no record, printed line or error text of this
script names a T scene (a result file may key numbers by T scene ID, as official_f1.json does; DEC30 item 5).

  designs    items 1 and 3, exploratory 1 (reads thresholds.json, designs.json, gate_v.json, table1_rows.json)
  locations  item 2, per held-out location and T scene (reads thresholds.json, designs.json, table1_rows.json)
  detection  item 4 and the detection intervals (reads thresholds.json, table1_match.json; --b)
  rule-a     item 5 (reads thresholds.json; the groups caches of the C-X3 scenes)
  ak         item 8 (reads table1_rows.json, e1.json; the pass_b, t_item8_completion and item 15 records)
  losses     item 9 (reads thresholds.json, table1_rows.json, e1.json)
  g1         item 10: the phase-1 G1 record with its SHA-256 of the phase-1 verification
  f1         item 11 (reads thresholds.json, official_f1.json; the sealed contours, G0-X item 11 of T)
  regions    item 12 (reads thresholds.json, designs.json, table1_rows.json; the locations record)
  far        item 13 (reads e1.json, table1_rows.json; the t_item15 record of this opening)
  cells      exploratory 2 (the 400 and 160 px cell caches, geometry and validity of D and T, the ship positions)
  frontier   the data of Fig. 2 (reads table1_rows.json)
  all        every one of them in this order; a kind whose record of this opening stands is skipped ("stands
             already"), so the same command goes on after an interruption; the records that the kinds still to run
             need are looked for before the first file is written

B (DEC33 item 7): every interval of the calibration, the official F1, the kappas and exploratory 2 at B 10,000
(rule_v3.BOOTSTRAP_B), no argument. --b {10000,2000}, required on detection and all and only there, is the B of the
detection intervals that the author approves at P2-15: the first secondary_detection record fixes it, and another B is
refused in this and in every later opening, naming the B in force and its record.

After a kill (decision 20; DEC33 item 11): while a decisions record with K2 or a timing_decisions record with K1 stands,
of any opening, every command is refused unless --go-ahead-after-kill gives the UTC time of the author's go-ahead,
later than the latest of those records and not in the future; the time goes into the record and the summary. The check
comes right after the start, before a result file is read or written.

How a run ends (exit codes as x_phase2.py; DEC28 item 1):

  0  done; all: every kind written or standing.
  2  refused, nothing written: freeze, pins, guard or hold (x_outcome.start); a kill without a valid go-ahead; another
     detection B; gate V neither passed nor accepted; a record that the command needs is missing (named with the
     command that makes it); its own record stands; a leftover file with other bytes; an unknown option. A sealed
     cache of T or D that differs from the T seal (the cell caches too) is refused by the start (s0.3 guard).
  3  disk pause, Ctrl-C or internal error, no hold: the same command again, except after an identity check of
     sarscreen.xp2secondary that fails (IdentityMismatch, recorded as LabelsError; nothing written): ask the author
     (README step 25). While labels are in memory, an error that is no named stop, refusal or pause is recorded by its
     class and place alone.
  4  stop, a hold until x_phase2.py release: those of x_outcome.start and of x_calib.joined, and result_file_changed
     (DEC29 item 4): a result file of this opening is missing or differs from its record. The way on is a deviation:
     ask the author, the entry, the file put back from the copy, the release with that entry, the same command.

Under all, a leftover file with other bytes (2), a pause or an error (3) or a stop (4) part way leaves the kinds before
it written and recorded (their lines are in the summary file, not printed); the next all skips them.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_cachelist  # noqa: E402
import x_calib  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_table1  # noqa: E402
import x_tcachelist  # noqa: E402
import x_tlabels  # noqa: E402
from sarscreen import (rule_v3, xcalibrate, xguard, xlabels, xp1cache, xp2cache, xp2calib, xp2run,  # noqa: E402
                       xp2secondary, xphase1, xroot, xrun)

KINDS = xp2secondary.KINDS
DESIGNS, LOCATIONS, DETECTION, RULE_A, AK, LOSSES, G1, F1, REGIONS, FAR, CELLS, FRONTIER = KINDS
#: {subcommand: record kind} in the order of KINDS; scripts/x_outcome.py COMMANDS names the command of every kind
SUBCOMMANDS: Mapping[str, str] = {x_outcome.COMMANDS[k].split(" ", 1)[1]: k for k in KINDS}
#: the records of a kill (decision 20; DEC33 item 11): {record kind: its field that is true after the kill}
KILLS = {x_table1.DECISIONS: "k2", "timing_decisions": "k1_kill"}
_TH, _ROWS = ("thresholds.json",), {x_table1.ROWS: (x_table1.FILES[x_table1.ROWS],)}
_DESIGNS = {x_calib.DESIGNS: ("thresholds.json", "designs.json")}
_E1 = {x_calib.E1: ("e1.json",)}
#: {record kind of a command: {record kind that it needs: the result files that it reads}}; the decisions record first
READS: Mapping[str, Mapping[str, Sequence[str]]] = {kind: {x_table1.DECISIONS: (), **reads} for kind, reads in {
    DESIGNS: {**_DESIGNS, x_calib.GATE_V: ("gate_v.json",), **_ROWS}, LOCATIONS: {**_DESIGNS, **_ROWS},
    DETECTION: {x_calib.DESIGNS: _TH, x_table1.MATCH: (x_table1.FILES[x_table1.MATCH],)},
    RULE_A: {x_calib.DESIGNS: _TH}, AK: {**_ROWS, **_E1}, LOSSES: {x_calib.DESIGNS: _TH, **_ROWS, **_E1}, G1: {},
    F1: {x_calib.DESIGNS: _TH, x_table1.F1: (x_table1.FILES[x_table1.F1],)}, REGIONS: {**_DESIGNS, **_ROWS},
    FAR: {**_E1, **_ROWS}, CELLS: {}, FRONTIER: _ROWS}.items()}
#: the records that a command reads beside those of READS: their SHA-256 go into its record (X01 of design note 4)
MORE = {AK: (x_tlabels.ITEM15, "t_item8_completion", "phase1.pass_b", "phase1.item15"), G1: ("phase1.g1",),
        REGIONS: ("locations",), FAR: (x_tlabels.ITEM15,)}
CELL_PX = (400, 160)  # rule section 11, exploratory 2: the cell sizes, in the order of the caches cfar_cells_<px>
SCORE = "CFAR"  # the cell score of exploratory 2: as in S-CFAR over the cell
#: the pooled and per-group SMR that item 13 copies beside its numbers (note 2 section 6.11)
SMR_FIELDS = ("smr", *(f"smr_{n}" for n in xcalibrate.GROUP_NAMES.values()))


# ------------------------------------------------------------------ the start of every command


def _go_ahead(ctx, *, what: str = "every x_secondary.py command") -> Optional[str]:
    """None while no kill is recorded; after one (a decisions record with K2 or a timing_decisions record with K1, of
    any opening) the author's go-ahead of --go-ahead-after-kill, later than the latest of those records and not in the
    future, else a refusal (decision 20; DEC33 item 11). The times are compared as texts of whole seconds, so a
    go-ahead in the second of the kill is not later than it. A go-ahead without a kill is refused too: nothing would
    stand behind it in the record. ``what`` names the commands in the refusal text only (scripts/x_report.py gives
    its own; code round R8b)."""
    section, given = ctx.log.read(), ctx.args.go_ahead_after_kill
    kills = sorted((r["utc"], kind, gate) for kind, field in KILLS.items()
                   for gate, r in (section.get(kind) or {}).items() if r.get(field) is True)
    if not kills:
        if given is not None:
            raise xrun.RunRefused("--go-ahead-after-kill: no kill is recorded (no decisions record with K2, no "
                                  "timing_decisions record with K1)")
        return None
    utc, kind, gate = kills[-1]
    kill = f"the {kind} record of the opening {gate[:12]} holds a kill ({KILLS[kind]}, {utc})"
    if given is None:
        raise xrun.RunRefused(f"{kill}: after a kill {what} needs the author's go-ahead, "
                              f"--go-ahead-after-kill YYYY-MM-DDTHH:MM:SSZ later than it (decision 20)")
    try:
        xguard.parse_utc(given)
    except ValueError as e:
        raise xrun.RunRefused(f"--go-ahead-after-kill: {e}") from None
    if given <= utc:
        raise xrun.RunRefused(f"--go-ahead-after-kill {given} is not later than the latest kill: {kill}")
    if given > xguard.utc_now():
        raise xrun.RunRefused(f"--go-ahead-after-kill {given} lies in the future")
    return given


def _detection_b(ctx, b: int) -> None:
    """The detection B of the first secondary_detection record stays in force in every opening (DEC33 item 7): another
    one is refused, naming it and its record."""
    other = sorted((r["utc"], gate, r["B"]) for gate, r in (ctx.log.read().get(DETECTION) or {}).items() if r["B"] != b)
    if other:
        utc, gate, force = other[0]
        raise xrun.RunRefused(f"--b {b}: the detection B in force is {force}, of the {DETECTION} record of the opening "
                              f"{gate[:12]} ({utc}); it is never changed (DEC33 item 7)")


# ------------------------------------------------------------------ what each command reads


def _content(ctx, token, kind: str, read: Mapping[str, object], pre: Optional[Mapping]) -> Tuple[dict, object]:
    """(content, label store or None) of one kind while labels are in memory; ``pre`` the t_item15 record of this
    opening for ak and far, read before the labels."""
    if kind == G1:
        sha = x_cachelist.latest_verification(ctx.phase1)[1]["cache_hashes"]["records"]["phase1.g1"]
        return xp2secondary.run_g1(token, ctx.phase1["g1"], sha), None
    j, store = x_calib.joined(ctx, token)
    th, rows = read.get("thresholds.json"), read.get(x_table1.FILES[x_table1.ROWS])
    if kind == DESIGNS:
        return xp2secondary.run_designs(token, j, th, read["designs.json"], read["gate_v.json"], rows), store
    if kind == LOCATIONS:
        return xp2secondary.run_locations(token, j, th, read["designs.json"], rows), store
    if kind == DETECTION:
        return xp2secondary.run_detection(token, j, th, x_table1._scenes(ctx, token, j, store),
                                          read[x_table1.FILES[x_table1.MATCH]], ctx.args.b), store
    if kind == RULE_A:
        return xp2secondary.run_rule_a(token, j, th, _groups_b(ctx, token, j)), store
    if kind == AK:
        return xp2secondary.run_ak(token, j, rows, read["e1.json"], *_counts(ctx, token), pre["item15"]), store
    if kind == LOSSES:
        return xp2secondary.run_losses(token, j, th, rows, read["e1.json"]), store
    if kind == F1:
        reader = x_tlabels._reader(token)
        contours = {sid: x_tlabels._sealed(reader, sid, "official")[0]["contour_rc"] for sid in ctx.t}
        n = xphase1.g0x_item(ctx.g0x_t["labels"][rule_v3.T_SPLIT], 11)["details"]["n_distance_placeholder"]
        return xp2secondary.run_f1(token, j, th, x_table1._scenes(ctx, token, j, store), contours,
                                   read[x_table1.FILES[x_table1.F1]], n), store
    if kind == REGIONS:
        return xp2secondary.run_regions(token, j, th, read["designs.json"], rows, ctx.log.read()["locations"]), store
    if kind == FAR:
        smr = {"e1": read["e1.json"]["pooled"], "row_9_b_prime": next(
            r["pooled"] for r in rows["rows"] if (r["row"], r["alpha"]) == ("9", rule_v3.PRIMARY_ALPHA))}
        return xp2secondary.run_far(token, j, pre["secondary13"],
                                    {n: {k: p[k] for k in SMR_FIELDS} for n, p in smr.items()}), store
    if kind == CELLS:
        return xp2secondary.run_cells(token, j, *_cell_inputs(ctx, token, store)), store
    return xp2secondary.run_frontier(token, j, rows), store


def _item15_t(ctx, token) -> Mapping[str, object]:
    """The t_item15 record of this opening (x_tlabels.py item15-t), or a refusal."""
    rec = (ctx.log.read().get(x_tlabels.ITEM15) or {}).get(token.gate_report_sha256)
    if rec is None:
        raise xrun.RunRefused(f"no {x_tlabels.ITEM15} record of this opening of the guard: run x_tlabels.py item15-t "
                              f"first")
    return rec


def _groups_b(ctx, token, j) -> Dict[int, tuple]:
    """{scene index of a C-X3 scene of D or T: (its rule-B group grid, None where it has none, and group_b_status)}
    from the sealed groups caches (item 5, QC9 (a))."""
    reader, out = x_tlabels._reader(token), {}
    for k in np.flatnonzero(j.table.cx3_of_scene):
        sid = j.table.scenes[k]
        arrays, meta = (x_phase2._sealed_caches(ctx, sid, ("groups",))["groups"][:2] if sid in ctx.d else
                        x_tlabels._sealed(reader, sid, "groups"))
        out[int(k)] = (arrays.get("group_b"), meta["group_b_status"])
    return out


def _counts(ctx, token) -> tuple:
    """(D counts per scene of the phase-1 pass_b records, T counts per scene of the t_item8_completion records of the
    token's generation, the phase-1 item 15 record) (item 8; note 2 section 6.6)."""
    section, fields = ctx.log.read(), ("n_units", "n_ak_units", "n_no_sea_units")
    t = section[x_tcachelist.gen_key("t_item8_completion", token.generation)]
    return ({sid: {f: ctx.phase1["pass_b"][sid][f] for f in fields} for sid in ctx.d},
            {sid: t[sid]["counts"] for sid in ctx.t}, ctx.phase1["item15"])


def _entering(validity, geom, cell: int) -> np.ndarray:
    """The cells of ``cell`` px that enter exploratory 2 on the grid (Hp / cell, Wp / cell): inside a unit, and with at
    least one block not in N (rule section 11, exploratory 2, the unit rule of section 1)."""
    f, per = cell // geom.block, geom.unit // cell
    seen = ~validity.N.reshape(geom.Hp // cell, f, geom.Wp // cell, f).all(axis=(1, 3))
    return np.kron(validity.unit_mask, np.ones((per, per), bool)).astype(bool) & seen


def _cell_inputs(ctx, token, store) -> tuple:
    """(cells, entering, ships, geoms) of exploratory 2, each {scene ID: ...} over D then T: the CFAR score grid of the
    400 and 160 px cells ({px: grid}), their entry masks, the ship positions (rows, cols) of the sealed D label caches
    and of the T label store, the geometry. The cell caches of D and T are read through the reader of the token's
    generation; the s0.3 guard of x_outcome.start has compared every sealed one with the T seal (X07 of design note
    4)."""
    reader, k = x_tlabels._reader(token), token.generation
    cells, entering, ships, geoms = {}, {}, {}, {}
    for sid in [*ctx.d, *ctx.t]:
        if sid in ctx.d:
            c = x_phase2._sealed_caches(ctx, sid, ("geometry", "validity", "labels"))
            g, v, labels = c["geometry"][:2], c["validity"][:2], c["labels"][:2]
        else:
            g, v, labels = x_tlabels._sealed(reader, sid, "geometry"), x_tlabels._sealed(reader, sid, "validity"), \
                store.caches[sid]
        geom, validity = xp1cache.geometry_from_cache(*g), xp1cache.validity_from_cache(v[0])
        name = x_tcachelist.d_cells_path if sid in ctx.d else x_tcachelist.t_cache_path
        fine = {px: xp2cache.fine_cells_from_cache(*reader.load_npz(name(sid, f"cfar_cells_{px}", k)), geom)
                for px in CELL_PX}
        cells[sid] = {px: fine[px].scores[SCORE] for px in CELL_PX}
        entering[sid] = {px: _entering(validity, geom, px) for px in CELL_PX}
        ships[sid] = xlabels.ship_positions(xp1cache.labels_from_cache(*labels), "ship")
        geoms[sid] = geom
    return cells, entering, ships, geoms


def _read(ctx, token, kind: str) -> dict:
    """{"files_read": {result file: SHA-256}, "records_read": {record: SHA-256}} of what a command reads (X01 of design
    note 4): the files as their records hold them (x_outcome.results compared them), the records of this opening that
    READS names, then those of MORE (phase 1, the locations, the t_item8_completion records of the token's
    generation)."""
    section, gate = ctx.log.read(), token.gate_report_sha256

    def record(name: str):
        if name.startswith("phase1."):
            return ctx.phase1[name.split(".", 1)[1]]
        if name in ("locations", "t_item8_completion"):
            return section[name if name == "locations" else x_tcachelist.gen_key(name, token.generation)]
        return section[name][gate]
    return {"files_read": {n: f["sha256"] for k, names in READS[kind].items()
                           for n, f in section[k][gate]["files"].items() if Path(n).name in names},
            "records_read": {n: x_cachelist.record_sha256(record(n)) for n in (*READS[kind], *MORE.get(kind, ()))}}


# ------------------------------------------------------------------ one command


def _one(ctx, token, kind: str, go: Optional[str]) -> str:
    """One kind: the refusals, the files that it reads, its content, the file, the record and the summary."""
    xp2calib.require_gate_v(token, ctx.log.read())
    x_calib._refuse_second(ctx, token, kind)
    read = x_outcome.results(ctx, token, READS[kind])
    pre = _item15_t(ctx, token) if kind in (AK, FAR) else None
    seen = _read(ctx, token, kind)
    with x_outcome.no_label_text():
        content, store = _content(ctx, token, kind, read, pre)
    files = x_calib._write(token, {xp2secondary.FILES[kind]: content})
    extra = {**({"B": ctx.args.b} if kind == DETECTION else {}), **({"go_ahead_after_kill": go} if go else {})}
    inputs = x_calib._inputs(ctx, token, store) if store is not None else {
        "token": token.as_dict(), "phase1_verification_index": x_cachelist.latest_verification(ctx.phase1)[0]}
    x_calib._record(ctx, token, kind, files=files, inputs={**inputs, **seen}, **extra)
    ((name, f),) = files.items()
    lines = [f"{Path(name).name}: {f['bytes']} bytes, SHA-256 {f['sha256']}",
             *([f"detection intervals at B {ctx.args.b}"] if kind == DETECTION else []),
             *([f"after the recorded kill, with the author's go-ahead of {go}"] if go else [])]
    cmd = next(c for c, k in SUBCOMMANDS.items() if k == kind)
    return ctx.log.write_summary(f"x_secondary {cmd}", lines)


def _needs(ctx, token, kind: str) -> None:
    """The records that ``kind`` needs, looked for as its own command does before it reads a file: gate V first (as in
    ``_one``; check finding CF2-1), then those of READS (x_outcome.results with no file to read) and, for ak and far,
    the t_item15 record of this opening. A missing one is refused and named with the command that makes it. The other
    records of MORE (phase 1, locations, the t_item8_completion records) are written before the T caches are sealed."""
    xp2calib.require_gate_v(token, ctx.log.read())
    x_outcome.results(ctx, token, {k: () for k in READS[kind]})
    if kind in (AK, FAR):
        _item15_t(ctx, token)


def run_all(ctx, token, go: Optional[str]) -> str:
    """Every kind in the order of KINDS; one whose record of this opening stands is skipped. Before the first file the
    records of every kind still to run are looked for (``_needs``), so a missing one is refused with nothing written."""
    todo = [kind for kind in KINDS if token.gate_report_sha256 not in (ctx.log.read().get(kind) or {})]
    for kind in todo:
        _needs(ctx, token, kind)
    texts = [_one(ctx, token, kind, go) for kind in todo]
    lines = [f"{kind}: {'written' if kind in todo else 'stands already'}" for kind in KINDS]
    return "\n".join([*texts, ctx.log.write_summary("x_secondary all", lines)])


# ------------------------------------------------------------------ command line


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The secondary and exploratory analyses behind the outcome guard (code "
                                             "round R8a).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase2._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    common.add_argument("--go-ahead-after-kill", default=None,
                        help="after a recorded kill: UTC time of the author's go-ahead, YYYY-MM-DDTHH:MM:SSZ")
    for cmd in [*SUBCOMMANDS, "all"]:
        p = sub.add_parser(cmd, parents=[common], help=x_outcome.COMMANDS.get(SUBCOMMANDS.get(cmd, ""), "every kind"))
        if cmd in ("detection", "all"):
            p.add_argument("--b", type=int, required=True, choices=xp2secondary.DETECTION_B,
                           help="the B of the detection intervals, approved at P2-15")
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    xroot.verify_freeze(project)
    ctx, token = x_outcome.start(args, project, log, env)
    xrun.start_guard(xp2run.results_root(), x_calib.PLANNED_BYTES, step=args.cmd)
    go = _go_ahead(ctx)
    if args.cmd in ("detection", "all"):
        _detection_b(ctx, args.b)
    if args.cmd == "all":
        return x_phase2.EXIT_OK, run_all(ctx, token, go)
    return x_phase2.EXIT_OK, _one(ctx, token, SUBCOMMANDS[args.cmd], go)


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
        print(f"x_secondary: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
