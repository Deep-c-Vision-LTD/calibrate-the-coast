"""Label-free checks of the T caches (code round R8b of xview3_dev/PHASE2_PLAN.md; rule version 4.0; contract:
INTERFACES.md section 20.35; author decisions DEC26 items 1 and 2, DEC33 item 2, DEC35 item 19).

Subcommands:

  summary      after seal-t (P2-24): per T place (its 1-based place in the T order of the t_sets record) the cells and
               units, AK and no-sea units, the V1 land blocks (an empty mask is named), C-X3, the units per group, the
               score ranges of the S-CFAR scores and of S-SEA over the units, the ranges of the learned grids and the
               detector counts as their records hold them, seconds and peak memory; the rank correlations of CLS800 with
               CLS400, CLS800_HALF and DET2 over the units, and beside the last one the share of units where DET2 is
               not the value of no detection. Per D place the same of the fine cells, over all of them. Refused unless
               the T seal holds (x_tcachelist.t_seal_problems, every file hashed again).
  rerun-diff   after rerun and before verify and seal-t of the new generation: the latest t_rerun event, its generation
               against the one before. Per cache kind and array the largest absolute difference over the values that
               are finite in both, the count of cells where one of the two is not finite and the places with another
               shape; per detection list the total before and now and the number of places with another count. The
               numbers belong into the second entry of the re-run (DEC26 item 1). Refused unless the records, the event
               and the files agree in every SHA-256 of both generations.

The rank correlation is Spearman's with average ranks; "null" with fewer than two units or a constant score. No number
here has a limit and none is a stop (DEC26 item 2).

Every subcommand, in this order: the freeze, the environment and the read gate of x_phase2.py; the refusals; the work.
Nothing is written: no record, no summary, no file. The script names no module that reads or holds a label, it is no
outcome script (no token) and no producing module, so a fix of it makes no cache stale. A scene is named by its place
alone; before anything is printed the text is searched for the ID of a T scene (the t_sets record, every scene of the
public G0-X log), and one that is found is an error.

Exit codes: 0 done; 2 refusal; 3 any other error or Ctrl-C, named by its class and its place in the code alone, since
its text may hold a path. No end leaves a record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import x_holds  # noqa: E402
import x_phase2  # noqa: E402
import x_tcachelist  # noqa: E402
from sarscreen import xcalibrate, xp1cache, xp2infer, xp2run, xphase2, xroot, xrun  # noqa: E402

REFUSALS = (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused)
NO_DETECTION = float(xp2infer._logit(np.zeros(1))[0])  # the DET2 score of a unit without a detection, logit(1e-6)
SCORES = tuple(f"score_{k}" for k in xp1cache.SCORE_KEYS)  # the S-CFAR scores of a cells cache
T_GROUPS = tuple(g for g in x_phase2.GROUPS if g != "d_cells")  # the record groups of the T caches, as rerun lists them


# ------------------------------------------------------------------ numbers and texts


def _spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Spearman's rank correlation with average ranks (DEC35 item 19); None for fewer than two values or a constant
    vector, for which it is not defined (asked before the call: SciPy would warn and return nan)."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(stats.spearmanr(a, b).statistic)


def _num(x: Optional[float]) -> str:
    return "null" if x is None else f"{x:.6g}"


def _range(values: np.ndarray) -> str:
    """The range of the finite values and the number of the others."""
    ok = values[np.isfinite(values)]
    return (f"[{_num(ok.min())}, {_num(ok.max())}]" if len(ok) else "null") + f", {values.size - len(ok)} not finite"


def _logged(fields: Mapping[str, object]) -> str:
    """Fields of a record as the log holds them."""
    return ", ".join(f"{k} {json.dumps(v)}" for k, v in fields.items())


def _cost(record: Mapping[str, object]) -> str:
    return _logged({k: record[k] for k in ("seconds", "peak_rss_bytes", "mps") if k in record})


# ------------------------------------------------------------------ what both commands read


def _orders(ctx: "x_phase2.Ctx") -> Tuple[dict, List[str], List[str]]:
    """The phase2 section and the T and D orders of its t_sets record."""
    section = ctx.log.read()
    if "t_sets" not in section:
        raise xrun.RunRefused("the phase2 section has no t_sets record: run x_phase2.py sets")
    return section, section["t_sets"]["T_order"], section["t_sets"]["D"]


def _reader(generation: int) -> xphase2.TFolderReader:
    return xphase2.TFolderReader(xp2run.t_cache_root(None, generation=generation),
                                 xp2run.d_cells_root(None, generation=generation), generation=generation)


def _t_ids(log: xp2run.Phase2Log) -> Set[str]:
    """The T order of the t_sets record and every scene of the public G0-X log, one that was replaced too."""
    sets = log.read().get("t_sets") or {}
    return {*sets.get("T_order", ()), *(x_holds.read_g0x_log(log.path).get("g0x") or {}).get("scenes", ())}


# ------------------------------------------------------------------ summary (DEC26 item 2)


def _t_place(reader: xphase2.TFolderReader, section: Mapping, sid: str, place: int) -> List[str]:
    """The lines of one T scene. Its units are the cells with a finite CLS800 score: the verification behind the seal
    found the learned grids finite exactly at the units."""
    k = reader.generation
    pass_t, done, *learned = (section[x_tcachelist.gen_key(g, k)][sid] for g in (
        "pass_t", "t_item8_completion", "scls_t", "det_t", "sdet_t"))
    scls, sdet, cells, sea, groups = (reader.load_npz(x_tcachelist.t_cache_path(sid, kind, k))[0] for kind in (
        "scls", "sdet", "cfar_cells", "sea", "groups"))
    units, n = np.isfinite(scls["CLS800"]), done["counts"]
    cls800, det2, group = scls["CLS800"][units], sdet["DET2"][units], groups["group"][units]
    land = f"{pass_t['land_blocks_V1']}{'' if pass_t['land_blocks_V1'] else ' (empty mask)'}"
    cx3 = f"yes ({pass_t['cx3_reason']})" if pass_t["cx3"] else "no"
    rho = {"CLS400": scls["CLS400"][units], "CLS800_HALF": scls["CLS800_HALF"][units], "DET2": det2}
    return [
        f"T place {place}: units {pass_t['n_units']}, cells {pass_t['n_cells']}, AK units {n['n_ak_units']}, no-sea "
        f"units {n['n_no_sea_units']}, V1 land blocks {land}, C-X3 {cx3}",
        "  units per group: " + ", ".join(f"{name} {np.count_nonzero(group == code)}"
                                           for code, name in xcalibrate.GROUP_NAMES.items()),
        *(f"  {name} {_range(cells[name][units])}" for name in SCORES),
        *(f"  {name} {_range(sea[name][units])}" for name in (("s_sea",) if pass_t["cx3"] else ("s_sea", "s_sea_o"))),
        *(f"  {g} as logged: {_logged({**r['grids'], **r['passes']})}" for g, r in zip(T_GROUPS[1:], learned)),
        "  rank correlations: " + ", ".join(f"rho(CLS800, {g}) {_num(_spearman(cls800, x))}" for g, x in rho.items()),
        f"  DET2 differs from the value of no detection at "
        f"{_num(float(np.mean(det2 != NO_DETECTION)) if len(det2) else None)} of the units",
        *(f"  {g}: {_cost(r)}" for g, r in zip(T_GROUPS, (pass_t, *learned)))]


def _d_place(reader: xphase2.TFolderReader, section: Mapping, sid: str, place: int) -> List[str]:
    """The lines of the fine cells of one D scene, over all its cells."""
    k = reader.generation
    lines = [f"D place {place}: d_cells: {_cost(section[x_tcachelist.gen_key('d_cells', k)][sid])}"]
    for kind in x_tcachelist.D_CELL_KINDS:
        a = reader.load_npz(x_tcachelist.d_cells_path(sid, kind, k))[0]
        lines += [f"  {kind}: cells {a['ak'].size}, AK cells {np.count_nonzero(a['ak'])}, no-sea cells "
                  f"{np.count_nonzero(a['no_sea'])}", *(f"  {kind} {name} {_range(a[name])}" for name in SCORES)]
    return lines


def run_summary(ctx: "x_phase2.Ctx") -> List[str]:
    section, t, d = _orders(ctx)
    problems = x_tcachelist.t_seal_problems(xp2run.cache_project(), section, t_order=t, d_order=d)
    if problems:
        raise xrun.RunRefused(f"the T seal has {len(problems)} problem(s); run x_phase2.py verify --stage t-scores and "
                              f"seal-t (README step 17)")
    reader = _reader(x_tcachelist.latest_t_read_only(section)[1]["generation"])
    lines = [f"x_tcheck summary: generation {reader.generation}, {len(t)} T places, {len(d)} D places"]
    for lines_of, order in ((_t_place, t), (_d_place, d)):
        for place, sid in enumerate(order, 1):
            lines += lines_of(reader, section, sid, place)
    return lines


# ------------------------------------------------------------------ rerun-diff (DEC26 item 1)


def _compare(found: dict, old: Optional[np.ndarray], new: Optional[np.ndarray], place: int) -> None:
    """One array of one place added to ``found``; an array that only one generation holds has another shape."""
    if old is None or new is None or old.shape != new.shape:
        found["shape"].append(place)
        return
    a, b = np.asarray(old, np.float64), np.asarray(new, np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    found["not_both"] += int(np.count_nonzero(np.isfinite(a) != np.isfinite(b)))
    if both.any():
        found["largest"] = max(found["largest"] or 0.0, float(np.abs(a[both] - b[both]).max()))


def run_rerun_diff(ctx: "x_phase2.Ctx") -> List[str]:
    section, t, d = _orders(ctx)
    latest = x_tcachelist._latest(section, x_tcachelist.RERUN_KIND)
    if latest is None:
        raise xrun.RunRefused("the phase2 section has no t_rerun event: there is no re-run to compare")
    index, event = latest
    readers = [_reader(event[g]) for g in ("previous", "generation")]
    pairs = []  # (T or D, place, cache kind, the old and the new cache as the scene records name them)
    for what, order, groups in (("T", t, T_GROUPS), ("D", d, ("d_cells",))):
        for place, sid in enumerate(order, 1):
            for g in groups:
                old, new = (section[x_tcachelist.gen_key(g, r.generation)][sid]["caches"] for r in readers)
                pairs += [(what, place, kind, (old[kind], new[kind])) for kind in x_phase2.GROUPS[g][0]]
    if [f["name"] for f in event["files"]] != [files[1]["path"] for *_, files in pairs]:
        raise xrun.RunRefused("the t_rerun event does not list the caches that the records of its generation name; ask "
                              "the author")
    differ = [f"{which} {kind} of {what} place {place}" for (what, place, kind, files), f in zip(pairs, event["files"])
              for which, reader, c, sha in zip(("the old", "the new"), readers, files,
                                               (f["old_sha256"], f["new_sha256"]))
              if c["sha256"] != sha or not reader.exists(c["path"]) or reader.sha256(c["path"]) != sha]
    if differ:
        raise xrun.RunRefused(f"{len(differ)} cache file(s) differ from the t_rerun event (first: {differ[0]}); ask "
                              f"the author")
    arrays: Dict[Tuple[str, str, str], dict] = {}
    counts: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
    for what, place, kind, files in pairs:
        old, new = (reader.load_npz(c["path"])[0] for reader, c in zip(readers, files))
        for name in dict.fromkeys([*old, *new]):
            _compare(arrays.setdefault((what, kind, name), {"largest": None, "not_both": 0, "shape": []}),
                     old.get(name), new.get(name), place)
        for name in (n for n in xp2infer.LISTS.get(kind, ()) if n.startswith("conf")):
            counts.setdefault((kind, name), []).append((len(old[name]), len(new[name])))
    return [
        f"x_tcheck rerun-diff: generation {event['generation']} against generation {event['previous']} (t_rerun at "
        f"phase2 event {index})",
        *(f"{what} {kind} {name}: largest difference {_num(f['largest'])}, finiteness differs at {f['not_both']} cells"
          + (f", another shape at {what} place(s) {f['shape']}" if f["shape"] else "")
          for (what, kind, name), f in arrays.items()),
        *(f"detections {kind} {name}: {sum(a for a, _ in n)} before, {sum(b for _, b in n)} now, another count at "
          f"{sum(a != b for a, b in n)} T place(s)" for (kind, name), n in counts.items())]


# ------------------------------------------------------------------ the command line


RUNNERS: Dict[str, Callable[["x_phase2.Ctx"], List[str]]] = {"summary": run_summary, "rerun-diff": run_rerun_diff}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Label-free checks of the T caches; nothing is written (code round R8b).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in (("summary", "the numbers and rank correlations of the sealed caches, per place"),
                      ("rerun-diff", "the differences of the latest re-run from the generation before")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("--root", type=x_phase2._path, default=None,
                       help="data root (the downloader's --dest); default xroot.data_root(None)")
    return ap


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests only; the
    command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else x_phase2.EXIT_REFUSED
    ids: Set[str] = set()
    try:
        xroot.verify_freeze(proj)
        ctx = x_phase2._preflight(args, proj, xp2run.Phase2Log(), {})
        ids |= _t_ids(ctx.log)
        text = "\n".join(RUNNERS[args.cmd](ctx))
        if any(i in text for i in ids):
            raise RuntimeError("a line names a T scene")
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001  (a read-only command: no end leaves a record)
        known = isinstance(e, REFUSALS)
        text = xrun.scrub_text(str(e))
        if not known or any(i in text for i in ids):
            text = f"{type(e).__name__} at {' > '.join(xrun._where(e))}"
        print(f"x_tcheck: {'refused: ' if known else ''}{text}", file=sys.stderr)
        return x_phase2.EXIT_REFUSED if known else xrun.EXIT_INTERNAL
    print(text)
    return x_phase2.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
