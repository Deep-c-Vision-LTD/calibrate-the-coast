"""The T labels behind the outcome guard (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; DEC27; rule version 4.0
sections 0.3, 2.1 to 2.3 and 2.7; contract: INTERFACES.md section 20.29).

Subcommands, in the order of plan P2-27 and P2-28. Each starts with the freeze and x_outcome.start: the checks of
x_phase2.py and the token of the opening that cites the current gate report. Every record lies under (kind, SHA-256 of
that gate report) in the phase2 section, is written once and holds totals only.

  labels-t --labels FILE  the T label store of this opening (sarscreen.xp2labels), T in public order. Refused, with the
                          label file unopened: a file of another name (before any file call); a store of this opening; a
                          sealed store of an earlier opening that load_t_labels accepts; a name in the folder of this
                          opening that is no label file; a label file that is not the one of G0-X item 9. Then the file
                          is parsed once, and per scene the rasters are decoded again (label error 3 needs the pixel):
                          item 8 numbers that differ are the stop raster_counts, a unit mask other than the sealed one
                          the stop unit_mask. The totals of all scenes must be those of G0-X items 12 and 14 (stop
                          label_totals). No file exists before all of this has passed; the record t_labels is the last
                          write. An interrupted run is given again: its files are accepted with the same bytes alone.
  seal-labels             the files, the scene folders and the folder of this opening made read-only, and the record
                          t_labels_read_only. Only a sealed store is read by later steps. In a later opening that uses
                          the sealed store of an earlier one it is refused and names item15-t; where that store cannot
                          be used, the refusal says why and names labels-t.
  item15-t                G0-X item 15 on T (ship-bearing no-sea units) and secondary analysis 13 per scene, from the
                          store and the sealed caches; the record t_item15. Descriptive: no decision reads it.

Exit codes as x_phase2.py: 0 done, 2 refused, 3 disk pause, interruption or internal error (no hold: the same command
again), 4 stop (a hold until x_phase2.py release). Once labels are in memory, an error that is no named stop, refusal or
pause is recorded by its class and place in the code alone: its message may repeat a label value.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_tcachelist  # noqa: E402
from sarscreen import (rule_v3, xg0x, xlabels, xmask, xp1cache, xp2labels, xp2run, xphase2, xroot,  # noqa: E402
                       xrun)

LABEL_FILE = rule_v3.LABEL_FILES[rule_v3.T_SPLIT]
ITEM15 = "t_item15"
PLANNED_BYTES = 1 << 20  # per scene, for the disk checks: a label cache is some kB
CACHE_FIELDS = ("n_rows", "n_errors", "n_units", "error_counts", "set_totals")  # of the metadata of a label cache
ITEM13_FIELDS = ("n_ships", "n_far", "n_unavailable", "units_far", "units_unavailable", "groups", "cx3")
#: the refusal of a second run of a command, by its record kind
SECOND = {xp2labels.STORE: "this opening has its T label store: run x_tlabels.py seal-labels if it has no seal",
          xp2labels.SEAL: "the T label store of this opening is sealed already",
          ITEM15: "this opening has its item 15 record"}


def _reader(token) -> xphase2.TFolderReader:
    k = token.generation
    return xphase2.TFolderReader(xp2run.t_cache_root(None, generation=k), xp2run.d_cells_root(None, generation=k),
                                 generation=k)


def _sealed(reader: xphase2.TFolderReader, sid: str, kind: str) -> tuple:
    return reader.load_npz(x_tcachelist.t_cache_path(sid, kind, reader.generation))


def _record(ctx, token, kind: str, opening: str, **fields) -> None:
    """The record of a command; the record of another copy of it that came first is the refusal of a second run
    (INTERFACES.md section 20.29)."""
    gate = token.gate_report_sha256
    try:
        ctx.log.write_once((kind, gate), xrun.make_record(kind, gate_report_sha256=gate, **xp2labels.binding(token),
                                                          opening=opening, environment=ctx.env, **fields))
    except xrun.WriteOnceRefused:
        if gate in (ctx.log.read().get(kind) or {}):
            raise xrun.RunRefused(SECOND[kind])
        raise


def _unlisted(token, scenes: List[str]) -> Tuple[List[str], List[dict], List[str]]:
    """x_phase2._seal_folders for the folder of this opening with the label files of ``scenes``."""
    rel = f"{xrun.TLABEL_ROOT_REL}/{xp2labels.store_root(token).name}"
    return x_phase2._seal_folders(xp2run.cache_project(), {"files": [f"{rel}/{s}/labels.npz" for s in scenes],
                                                           "folders": [rel]})


# ------------------------------------------------------------------ labels-t


def _earlier_store(ctx, token) -> Optional[str]:
    """Why no earlier store is used (None: there is none). The store of this opening, or an earlier one that can be
    used, is a refusal."""
    section = ctx.log.read()
    stores = section.get(xp2labels.STORE) or {}
    if token.gate_report_sha256 in stores:
        raise xrun.RunRefused(SECOND[xp2labels.STORE])
    if not stores:
        return None
    try:
        found = xp2labels.load_t_labels(token, section)
    except (xrun.RunRefused, xrun.RunStop) as e:
        return xrun.scrub_text(str(e).rpartition(": ")[0] or str(e))  # without the command that follows the reason
    raise xrun.RunRefused(f"this opening accepts the T label store of the opening {found.opening[:12]}: nothing is to "
                          f"be made")


def _label_file_problem(ctx, path: Path) -> None:
    problem = x_g0x.item9_bound_problem(ctx.t_log, "label", rule_v3.T_SPLIT, path)
    if problem:
        raise xrun.RunRefused(problem)


def _scene_labels(ctx, token, reader: xphase2.TFolderReader, df, sid: str) -> tuple:
    """(geometry, (labels, arrays, meta)) of one scene: one decode of both bands, let go at the end."""
    dec, _, seen, found, _ = x_phase2._decode_checked(ctx, sid)
    if found:
        x_phase2._stop(f"the rasters of T scene {sid} do not give their G0-X item 8 counts ({x_phase2._some(found)})",
                       "raster_counts", sid, differences=found)
    geom = xp1cache.geometry_from_cache(*_sealed(reader, sid, "geometry"))
    validity = xp1cache.validity_from_cache(_sealed(reader, sid, "validity")[0])
    if not np.array_equal(seen.unit_mask, validity.unit_mask):
        x_phase2._stop(f"the units of T scene {sid} are not those of its sealed validity cache, although its item 8 "
                       f"counts are", "unit_mask", sid,
                       n_units={"sealed": int(validity.unit_mask.sum()), "now": int(seen.unit_mask.sum())})
    return geom, xp2labels.t_label_cache(token, df, sid, geom, dec, validity)


def run_labels_t(ctx, token, made_by: Dict[str, str]) -> Tuple[int, str]:
    t0, path = time.perf_counter(), ctx.args.labels
    not_used = _earlier_store(ctx, token)
    top = xp2labels.store_root(token)
    if os.path.lexists(top):  # an ended run left it
        other = _unlisted(token, [s for s in ctx.t if (top / s).is_dir()])[2]
        if other:
            raise xrun.RunRefused(f"{len(other)} name(s) in the folder of this opening are no label files of T "
                                  f"({x_phase2._some(other)}): nothing is read")
    path = ctx.gate.check(path)
    _label_file_problem(ctx, path)
    disk = xrun.start_guard(top.parent, PLANNED_BYTES * len(ctx.t), step=ctx.args.cmd)
    with x_outcome.no_label_text():
        df = xlabels.read_label_file(path, gate=ctx.gate)
        try:
            _label_file_problem(ctx, path)
        except xrun.RunRefused as e:
            raise xrun.RunRefused(f"the label file changed while it was read ({e}): nothing is written") from None
        reader = _reader(token)
        scenes = {sid: _scene_labels(ctx, token, reader, df, sid) for sid in ctx.t}
        found = xp2labels.check_against_g0x(token, [c[0] for _, c in scenes.values()], [g for g, _ in scenes.values()],
                                            ctx.t_log["g0x"]["labels"][rule_v3.T_SPLIT])
        if found:
            x_phase2._stop(f"{len(found)} total(s) of the T labels differ from the public labels record of G0-X "
                           f"({x_phase2._some(found)}); nothing is written", "label_totals",
                           n_differences=len(found), differences=found[:x_phase2.MAX_PROBLEMS])
        changed = xrun.stale_modules(made_by)
        if changed:
            raise xrun.RunRefused(f"{', '.join(changed)} changed while the labels were made: nothing is written")
        xrun.pre_write_check(top.parent, PLANNED_BYTES * len(ctx.t), step=ctx.args.cmd)
        files = xp2labels.write_t_labels(token, {s: c[1:] for s, (_, c) in scenes.items()})
        _record(ctx, token, xp2labels.STORE, token.gate_report_sha256, label_file=path.name,
                label_file_sha256=x_g0x.latest_item9(ctx.t_log, "label", rule_v3.T_SPLIT)["details"]["sha256"],
                t_order=ctx.t, per_scene={s: {f: c[2][f] for f in CACHE_FIELDS} for s, (_, c) in scenes.items()},
                caches=files, disk=x_phase2._guard_numbers(disk), seconds=round(time.perf_counter() - t0, 3),
                producer_hashes=made_by, earlier_store_not_used=not_used)
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_tlabels labels-t", [
        f"{len(files)} label caches written; every total is that of G0-X items 12 and 14",
        *([f"an earlier store was not used: {not_used}"] if not_used else []), "run x_tlabels.py seal-labels next"])


# ------------------------------------------------------------------ seal-labels


def run_seal_labels(ctx, token, made_by: Dict[str, str]) -> Tuple[int, str]:
    """A later opening that took the sealed store of an earlier one has nothing to seal; one that cannot take it is told
    why, as labels-t records it (INTERFACES.md section 20.29)."""
    section = ctx.log.read()
    if token.gate_report_sha256 in (section.get(xp2labels.SEAL) or {}):
        raise xrun.RunRefused(SECOND[xp2labels.SEAL])
    stores = section.get(xp2labels.STORE) or {}
    if stores and token.gate_report_sha256 not in stores:
        try:
            earlier = xp2labels.load_t_labels(token, section).opening
        except (xrun.RunRefused, xrun.RunStop) as e:  # the reason as labels-t records it, without its command
            raise xrun.RunRefused(f"this opening has made no T label store and cannot use that of an earlier one "
                                  f"({xrun.scrub_text(str(e).rpartition(': ')[0] or str(e))}): run x_tlabels.py "
                                  f"labels-t") from None
        raise xrun.RunRefused(f"this opening uses the sealed T label store of the opening {earlier[:12]}: nothing "
                              f"is to be sealed; run x_tlabels.py item15-t next")
    store = xp2labels.load_t_labels(token, section, sealed=False)
    folders, tolerated, other = _unlisted(token, list(store.caches))
    if other:
        raise xrun.RunRefused(f"{len(other)} name(s) in the folder of this opening are no label files of T "
                              f"({x_phase2._some(other)}): nothing is sealed")
    project, order, modes, already = xp2run.cache_project(), [*store.files, *folders], {}, 0
    for n, rel in enumerate(order):
        try:
            done = xrun.make_read_only(project.joinpath(*rel.split("/")))
        except (OSError, ValueError) as e:
            x_phase2._stop(f"{rel} could not be made read-only ({type(e).__name__}); {n} done, {len(order) - n} left, "
                           f"nothing is restored", "read_only_failed", name=rel, n_done=n, n_left=len(order) - n)
        modes[rel] = {m: done[m] for m in ("mode_before", "mode_after")}
        already += not done["changed"]
    _record(ctx, token, xp2labels.SEAL, store.opening,
            files={n: {"sha256": sha, **modes[n]} for n, sha in store.files.items()},
            folders={n: modes[n] for n in folders}, tolerated=tolerated, already_read_only=already)
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_tlabels seal-labels", [
        f"{len(store.files)} files and {len(folders)} folders are read-only ({already} were already)"])


# ------------------------------------------------------------------ item15-t


def run_item15_t(ctx, token, made_by: Dict[str, str]) -> Tuple[int, str]:
    section = ctx.log.read()
    if token.gate_report_sha256 in (section.get(ITEM15) or {}):
        raise xrun.RunRefused(SECOND[ITEM15])
    store = xp2labels.load_t_labels(token, section)
    reader, units, secondary = _reader(token), [], {}
    with x_outcome.no_label_text():
        for sid, cache in store.caches.items():
            labels = xp1cache.labels_from_cache(*cache)
            (ga, gm), (groups, groups_meta) = _sealed(reader, sid, "geometry"), _sealed(reader, sid, "groups")
            u = xp1cache.validity_from_cache(_sealed(reader, sid, "validity")[0]).unit_mask
            no_sea, cx3 = _sealed(reader, sid, "cfar_cells")[0]["no_sea"], groups_meta["cx3"]
            rows, cols = xlabels.ship_positions(labels, "ship")
            s13 = xmask.item13_scene(xp1cache.geometry_from_cache(ga, gm), rows, cols, no_sea, groups["group"], u,
                                     None if cx3 else xp1cache.official_from_cache(_sealed(reader, sid, "official")[0]),
                                     cx3=cx3)
            secondary[sid] = {f: s13[f] for f in ITEM13_FIELDS}
            units.append((no_sea[u], labels.counts["ship"][u], groups["group"][u],
                          np.full(int(u.sum()), gm["region"], dtype=object)))
        item = xg0x.item15_no_sea_ships(*(np.concatenate(x) for x in zip(*units))).to_dict()["details"]
        _record(ctx, token, ITEM15, store.opening, item15=item, ship_set="ship", grouping="primary",
                t_label_seal_sha256=store.seal_sha256, secondary13=secondary)
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_tlabels item15-t", [
        f"{item['total']['units']} ship-bearing no-sea unit(s) with {item['total']['ships']} ship(s) in "
        f"{item['n_units']} units of T"])


# ------------------------------------------------------------------ command line


#: each takes (ctx, token, the hashes of P2_LABEL_PRODUCERS before every check), the last one for labels-t alone
RUNNERS: Dict[str, Callable[..., Tuple[int, str]]] = {
    "labels-t": run_labels_t, "seal-labels": run_seal_labels, "item15-t": run_item15_t}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The T labels behind the outcome guard (code round R6a).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase2._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    pl = sub.add_parser("labels-t", parents=[common], help="the label cache of every T scene")
    pl.add_argument("--labels", type=x_phase2._path, required=True, help="the public label file of G0-X item 9")
    sub.add_parser("seal-labels", parents=[common], help="the label store of this opening made read-only")
    sub.add_parser("item15-t", parents=[common], help="G0-X item 15 and secondary analysis 13 on T")
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    xroot.verify_freeze(project)
    made_by = xrun.module_hashes(xp2labels.P2_LABEL_PRODUCERS)
    ctx, token = x_outcome.start(args, project, log, env)
    return RUNNERS[args.cmd](ctx, token, made_by)


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests only; the
    command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else x_phase2.EXIT_REFUSED
    try:
        if args.cmd == "labels-t" and args.labels.name != LABEL_FILE:
            raise xrun.RunRefused(f"--labels {args.labels.name} is not {LABEL_FILE}: the T labels come from the public "
                                  f"label file alone")
        log = xp2run.Phase2Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_tlabels: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
