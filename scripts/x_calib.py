"""The calibration results behind the outcome guard (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; DEC27; rule
version 4.0 sections 0.3, 4 to 6, 9, 10 and 12; contract: INTERFACES.md section 20.30).

Subcommands, in the order of plan P2-29 and P2-30. Each starts with the freeze and x_outcome.start: the checks of
x_phase2.py and the token of the opening that cites the current gate report. The result files lie in
results/xview3/open_<first 12 hex digits of that gate report>/ and the records under (kind, its SHA-256) in the phase2
section. Files first, the record last, each once: an interrupted run is given again and accepts its files with the same
bytes alone.

  gate-v                          gate V (rule section 12): gate_v.json and the record gate_v. Not passed: the file and
                                  the record, then the stop gate_v_failed.
  accept-v --entry N --approved UTC
                                  the author's approval to go on after a gate V that failed by chance: the recheck in
                                  its record is clean (nothing differs in the second computation, the new seeds pass).
                                  In this order: the entry N in DEVIATIONS.md (later than gate V, the last one), the
                                  approval, this command. Record gate_v_accepted. A later opening fails V in the same
                                  way and needs a new entry and a new approval.
  e1                              E1 and H1 (rule sections 9 and 10): e1.json, h1.json, the record e1 with G3
  designs                         the 246 runs of designs (a), (b), (b') and (d): thresholds.json, designs.json, the
                                  record designs
e1 and designs need gate V of this opening, passed or accepted.

Exit codes as x_phase2.py: 0 done, 2 refused, 3 disk pause, interruption or internal error (no hold: the same command
again), 4 stop (a hold until x_phase2.py release). While labels are in memory, an error that is no named stop, refusal
or pause is recorded as in x_tlabels.py, by its class and place alone. Where a fault that gate V finds is corrected, and
which fix is a deviation: sarscreen.xp2calib.

--root defaults to xroot.data_root(None).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_cachelist  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_outcome  # noqa: E402
import x_phase2  # noqa: E402
import x_tcachelist  # noqa: E402
from sarscreen import (rule_v3, xgates, xguard, xp1cache, xp2calib, xp2labels, xp2run, xphase1, xphase2,  # noqa: E402
                       xroot, xrun)

GATE_V, ACCEPTED, E1, DESIGNS = "gate_v", "gate_v_accepted", "e1", "designs"  # the record kinds
#: the start guard of x_calib.py and x_table1.py: the ten result files of an opening hold a few MiB
PLANNED_BYTES = 16 * 1024 ** 2
D_KINDS = xp1cache.PASS_A_KINDS + xp1cache.PASS_B_KINDS
T_KINDS = ("geometry", "validity", "landmask", "official", "bmax", "groups", "cfar_cells", "scls", "sdet")


# ------------------------------------------------------------------ reading


def joined(ctx, token) -> Tuple[xp2calib.Joined, xp2labels.TLabels]:
    """(unit table of D and T with its scene sets, the label store of T). D from the sealed phase-1 caches, each against
    its record and its verification; the half-split S-CLS of D2 from scls_half.npz (hashed by x_outcome.start); T from
    the caches of the token's generation and the label store. One scene of block arrays is in memory at a time."""
    section = ctx.log.read()
    store = xp2labels.load_t_labels(token, section)
    d2 = ctx.phase1["d_sets"]["D2"]
    k, inputs = token.generation, {}
    for sid in ctx.d:
        half = None
        if sid in d2:
            half = xrun.read_cache_npz(xrun.cache_root(None) / sid / "scls_half.npz")[0][xphase1.SCLS_SCORES_ARRAY]
        caches = {kind: c[:2] for kind, c in x_phase2._sealed_caches(ctx, sid, D_KINDS).items()}
        inputs[sid] = xp2calib.scene_inputs(token, sid, caches, half=half)
    reader = xphase2.TFolderReader(xp2run.t_cache_root(None, generation=k), xp2run.d_cells_root(None, generation=k),
                                   generation=k)
    for sid in ctx.t:
        caches = {kind: reader.load_npz(x_tcachelist.t_cache_path(sid, kind, k)) for kind in T_KINDS}
        inputs[sid] = xp2calib.scene_inputs(token, sid, {**caches, "labels": store.caches[sid]})
    labels = (ctx.v_log["g0x"]["labels"][rule_v3.D_SPLIT], ctx.g0x_t["labels"][rule_v3.T_SPLIT])
    manual = any(xphase1.g0x_item(r, 10)["details"]["manual_available"] for r in labels)
    return xp2calib.join(token, ctx.d, d2, ctx.t, inputs, section["locations"], manual_available=manual), store


def _refuse_second(ctx, token, kind: str) -> None:
    record = (ctx.log.read().get(kind) or {}).get(token.gate_report_sha256)
    if record is not None:
        verdict = ""
        if record.get("passed") is False:  # gate V: a run that was killed before its stop did not say so
            verdict = f" (not passed, the recheck is {'clean' if record['recheck_clean'] else 'not clean'})"
        files = f" ({', '.join(sorted(record['files']))})" if "files" in record else ""  # none in gate_v_accepted
        raise xrun.RunRefused(f"the {kind} record of this opening stands already{verdict}: the results of an opening "
                              f"are never overwritten{files}")


# ------------------------------------------------------------------ writing


def _write(token, contents: Mapping[str, object]) -> Dict[str, dict]:
    """Write the result files of one command and return {name: {"sha256", "bytes"}}: equal numbers give equal bytes. An
    undefined number is null already in ``contents`` (a NaN is an error, before the first file); xrun.jsonable writes an
    infinite one as "inf" or "-inf". One disk check for all files of the command (QA16)."""
    folder, out, data = xp2calib.results_dir(token), {}, {}
    for name, content in contents.items():
        text = json.dumps(xrun.jsonable(content), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        if '"nan"' in text:
            raise ValueError(f"{name}: an undefined number is not null; nothing is written")
        data[name] = text.encode("utf-8")
    xrun.pre_write_check(folder, sum(map(len, data.values())), step="result files")
    for name, raw in data.items():
        done = xrun.atomic_write_bytes(folder / name, raw, what="result file", identical_ok=True)
        out[f"{xrun.RESULTS_ROOT_REL}/{folder.name}/{name}"] = {"sha256": done["sha256"], "bytes": done["bytes"]}
    return out


def _record(ctx, token, kind: str, **fields) -> None:
    """The record of a command; the record of another copy of it that came first is the refusal of a second run
    (INTERFACES.md section 20.30)."""
    gate = token.gate_report_sha256
    try:
        ctx.log.write_once((kind, gate), xrun.make_record(kind, gate_report_sha256=gate, environment=ctx.env, **fields))
    except xrun.WriteOnceRefused:
        _refuse_second(ctx, token, kind)
        raise


def _inputs(ctx, token, store: xp2labels.TLabels) -> dict:
    """What a result was computed from, for its record."""
    return {"token": token.as_dict(), "phase1_verification_index": x_cachelist.latest_verification(ctx.phase1)[0],
            "t_label_seal_sha256": store.seal_sha256, "t_label_opening": store.opening}


# ------------------------------------------------------------------ the subcommands


def run_gate_v(ctx, token) -> Tuple[int, str]:
    started = ctx.end["started_utc"] = xguard.utc_now()  # also in the end record of a run that does not finish
    _refuse_second(ctx, token, GATE_V)
    with x_outcome.no_label_text():
        j, store = joined(ctx, token)
        content, decision = xp2calib.run_gate_v(token, j)
    files = _write(token, {"gate_v.json": content})
    clean = content["recheck"]["clean"] if "recheck" in content else None
    _record(ctx, token, GATE_V, passed=decision["passed"], failed=decision["failed"], recheck_clean=clean,
            started_utc=started, deviations_last_entry=max(x_g0x._deviation_numbers(ctx.project)), files=files,
            inputs=_inputs(ctx, token, store))
    if not decision["passed"]:
        x_phase2._stop(f"gate V of this opening did not pass ({len(decision['failed'])} of {decision['n_gated']} "
                       f"checks; the recheck is {'clean' if clean else 'not clean'}); E1 and the designs stay closed "
                       f"(rule section 12)", "gate_v_failed", failed=decision["failed"], recheck_clean=clean)
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_calib gate-v", [
        f"gate V passed: {decision['n_gated']} checks over {content['n_splits']} splits"])


def run_accept_v(ctx, token) -> Tuple[int, str]:
    """Every condition of DEC27 item 1; an open hold was a refusal of the token already. The times are compared as
    texts of whole seconds, so an approval in the second of an event is not later than it."""
    entry, approved = ctx.args.entry, ctx.args.approved
    record = (ctx.log.read().get(GATE_V) or {}).get(token.gate_report_sha256)
    if record is None:
        raise xrun.RunRefused("no gate_v record of this opening: there is nothing to accept")
    if record["passed"] is True:
        raise xrun.RunRefused("gate V of this opening passed: there is nothing to accept")
    if record["recheck_clean"] is not True:
        raise xrun.RunRefused("the recheck of gate V is not clean: the code is corrected first, no approval replaces "
                              "that")
    _refuse_second(ctx, token, ACCEPTED)
    last = max(x_g0x._deviation_numbers(ctx.project))
    if entry != last:
        raise xrun.RunRefused(f"--entry {entry} is not the last entry of {x_g0x.DEVIATIONS_NAME} ({last})")
    if entry <= record["deviations_last_entry"]:
        raise xrun.RunRefused(f"entry {entry} stood when gate V ended: the entry on the failure is later than gate V")
    try:
        xguard.parse_utc(approved)
    except ValueError as e:
        raise xrun.RunRefused(f"--approved: {e}") from None
    if approved > xguard.utc_now():
        raise xrun.RunRefused(f"--approved {approved} lies in the future")
    changed = xguard._floor_utc(os.stat(ctx.project / x_g0x.DEVIATIONS_NAME).st_mtime)
    for what, utc in (("the gate_v record", record["utc"]), (f"the last change of {x_g0x.DEVIATIONS_NAME}", changed)):
        if approved <= utc:
            raise xrun.RunRefused(f"--approved {approved} is not later than {what} ({utc})")
    _record(ctx, token, ACCEPTED, entry=entry, approved=approved, gate_v_utc=record["utc"])
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_calib accept-v", [
        f"gate V of this opening is accepted under entry {entry}; its verdict stays \"not passed\""])


def run_e1(ctx, token) -> Tuple[int, str]:
    gate = xp2calib.require_gate_v(token, ctx.log.read())
    _refuse_second(ctx, token, E1)
    with x_outcome.no_label_text():
        j, store = joined(ctx, token)
        e, h = xp2calib.run_e1(token, j), xp2calib.run_h1(token, j)
    files = _write(token, {"e1.json": e, "h1.json": h})
    _record(ctx, token, E1, category=e["category"], g3=xgates.g3(e["category"]), undefined_groups=e["undefined_groups"],
            groups={n: {k: g[k] for k in ("smr", "p95")} for n, g in e["groups"].items()},
            h1={"smr": h["smr_coastal"], "delta": h["delta"], "p": h["p"]}, gate=gate, files=files,
            inputs=_inputs(ctx, token, store))
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_calib e1", [
        f"E1: {e['category']}" + (f" (undefined: {', '.join(e['undefined_groups'])})" if e["undefined_groups"] else ""),
        *[f"{n}: SMR {g['smr']}, p95 {g['p95']}, {g['folds_kept_whole']} fold(s) kept whole"
          for n, g in e["groups"].items()]])


def run_designs(ctx, token) -> Tuple[int, str]:
    gate = xp2calib.require_gate_v(token, ctx.log.read())
    _refuse_second(ctx, token, DESIGNS)
    with x_outcome.no_label_text():
        j, store = joined(ctx, token)
        thresholds, designs = xp2calib.run_designs(token, j)
    files = _write(token, {"thresholds.json": thresholds, "designs.json": designs})
    n = len(designs["entries"])
    _record(ctx, token, DESIGNS, n_entries=n, gate=gate, files=files, inputs=_inputs(ctx, token, store))
    return x_phase2.EXIT_OK, ctx.log.write_summary("x_calib designs", [f"{n} runs of the designs written"])


# ------------------------------------------------------------------ command line


RUNNERS: Dict[str, Callable[..., Tuple[int, str]]] = {
    "gate-v": run_gate_v, "accept-v": run_accept_v, "e1": run_e1, "designs": run_designs}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The calibration results behind the outcome guard (code round R6a).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase2._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    sub.add_parser("gate-v", parents=[common], help="gate V of this opening")
    pa = sub.add_parser("accept-v", parents=[common], help="the author's approval after a gate V that failed by chance")
    pa.add_argument("--entry", type=int, required=True, help="the number of the last entry of DEVIATIONS.md")
    pa.add_argument("--approved", required=True, help="UTC time of the approval, YYYY-MM-DDTHH:MM:SSZ")
    sub.add_parser("e1", parents=[common], help="E1 and H1")
    sub.add_parser("designs", parents=[common], help="the designs (a), (b), (b') and (d)")
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    xroot.verify_freeze(project)
    ctx, token = x_outcome.start(args, project, log, env)
    xrun.start_guard(xp2run.results_root(), PLANNED_BYTES, step=args.cmd)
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
        print(f"x_calib: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
