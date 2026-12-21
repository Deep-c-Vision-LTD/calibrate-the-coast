"""The rows of Table I, r*, the official F1 and the family H2 to H5 (code round R6b of xview3_dev/PHASE2_PLAN.md,
P2-09a; DEC29; rule version 4.0 sections 7.5, 7.8, 8 and 10 and contingent C4; contract: INTERFACES.md section 20.31).

Nothing is calibrated here for the rows: the thresholds come from thresholds.json of ``xp2calib.run_designs``. H2 to H5
calibrate again in every replicate, as the rule asks, and their points on the original data must equal the rows
(``_same_points``). The numbers come from ``evaluate``, ``xcalibrate``, ``xdetect`` and ``xstats``; this module holds
the run table, the detections of a row and the content of the result files. ``scripts/x_table1.py`` reads and writes.
Every public function starts with xguard.require_token.

Positions: a "unit of T" is a position in the units of scene_sets["T"], in table order. Detections keep the list order
and the float32 confidence of the cache: the order decides ties (rule 8.3), and c_F1 is compared in float32 (entry 20).
Undefined is None, never 0 and never NaN; f1 alone stays 0.0 without a scored scene, as metric.py has it (rule 8.12).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import calibrate, evaluate, rule_v3, stats, xcalibrate, xdetect, xguard, xp1cache, xp2cache, xp2infer, xstats
from .xp2calib import Joined, _grid, _number, _units
from .xtypes import SceneLabels

# ------------------------------------------------------------------ the run table (rule section 7.8)

#: the calibrated rows: (design, screen, form) of their entries in thresholds.json, method "crc"
ROW_ENTRY: Mapping[str, Tuple[str, str, str]] = {
    "4": ("b_prime", "SEA", "groupwise"), "4o": ("b_prime", "SEA_O", "groupwise"),
    "5": ("b_prime", "CLS800", "groupwise"), "5b": ("b_prime", "CLS400", "groupwise"),
    "6": ("b_prime", "DET2", "groupwise"), "6b": ("b_prime", "DET4", "groupwise"),
    "8": ("b_prime", "CFAR", "marginal"), "9": ("b_prime", "CFAR", "groupwise"),
    "9b": ("a", "CFAR", "groupwise"), "10": ("b_prime", "ORACLE", "groupwise")}
#: the 34 runs (row, alpha); rows 1 to 3 keep every unit and row 7 has a nominal threshold: alpha None
RUNS: Tuple[Tuple[str, Optional[float]], ...] = tuple(
    (r, a) for r in rule_v3.TABLE_ROWS for a in (rule_v3.ALPHAS if r in ROW_ENTRY else (None,)))
TABLE_KINDS = ("geometry", "landmask", "det800", "det896")  # the T caches that ``table_scene`` reads
_A = rule_v3.PRIMARY_ALPHA
_LOSS_SETS = rule_v3.SHIP_SETS[1:]  # losses (i) to (iii) of rule section 2.7
#: H2 to H4 (rule section 10): (the other screen, its run, column of xstats.location_kept_bootstrap)
_KEPT_TESTS = {"H2": ("CLS800", 0), "H3": ("CLS800", 1), "H4": ("DET2", 2)}
_FAMILY_RUNS = {"CFAR": ("9", _A), "CLS800": ("5", _A), "DET2": ("6", _A)}


class Boxes(NamedTuple):
    """One detector pass of one T scene, in the list order of the cache."""

    unit: np.ndarray  # int64 (N,): the unit of T that holds the box centre
    xy: np.ndarray  # float64 (N, 2): box centres in scene pixels
    conf: np.ndarray  # float32 (N,), as cached
    land: np.ndarray  # bool (N,): the centre lies in a land block of V1


class TScene(NamedTuple):
    """One T scene: both passes, the label rows, the unit of T of every row of xdetect.label_points (its order)."""

    boxes: Mapping[str, Boxes]  # "det800" and "det896"
    labels: SceneLabels
    label_unit: np.ndarray


# ------------------------------------------------------------------ the folds of a row


def _scenes(j: Joined, row: str) -> Tuple[int, ...]:
    """The evaluation scenes of a row: T, for row 4o without the C-X3 scenes (rule section 4, S-SEA-O)."""
    return j.scene_sets["T_4o" if row == "4o" else "T"]


def _fold(units: calibrate.Units, name: str, scenes: Sequence[int],
          pair: Sequence[calibrate.Threshold]) -> calibrate.Fold:
    """The fold of given thresholds (open sea, coastal); no calibration scene."""
    by_group = dict(zip((calibrate.OPEN, calibrate.COASTAL), pair, strict=True))
    return xcalibrate._fold_from_thresholds(units, name, (), tuple(scenes), by_group)


def _threshold(t, n: int = 0, alpha: Optional[float] = None, method: str = "given",
               feasible: bool = True) -> calibrate.Threshold:
    """A threshold as read ("-inf" is a float); the fields that the files do not hold are NaN and never written."""
    return calibrate.Threshold(float(t), n, alpha, method, feasible, math.nan, math.nan, math.nan)


def _location_fold(units: calibrate.Units, f: Mapping, scenes: Sequence[int], alpha: float, method: str,
                   groupwise: bool) -> xcalibrate.LocationFold:
    """A fold of design (d) as read: n and feasible per form key from thresholds.json; an infeasible group (t null,
    xp2calib.py:352) has no threshold and no evaluation unit, so it is never evaluated (s5.5), and evaluating the fold
    again (calibrate.keep_units, calibrate.ship_missed) raises KeyError."""
    keys = (calibrate.OPEN, calibrate.COASTAL) if groupwise else (None,)
    names = {k: xcalibrate.GROUP_NAMES[calibrate.OPEN if k is None else k] for k in keys}
    n, feasible = {k: int(f[names[k]]["n"]) for k in keys}, {k: bool(f[names[k]]["feasible"]) for k in keys}
    ok = [g for g in (calibrate.OPEN, calibrate.COASTAL) if feasible[g if groupwise else None]]
    pair = {g: _threshold(f[xcalibrate.GROUP_NAMES[g]]["t"] if g in ok else math.nan, f[xcalibrate.GROUP_NAMES[g]]["n"],
                          alpha, method, g in ok) for g in (calibrate.OPEN, calibrate.COASTAL)}
    of = np.isin(units.scene, scenes) & np.isin(units.group, ok)
    eval_idx = np.nonzero(of)[0]
    sidx, missed = calibrate.ship_missed(units, eval_idx, pair)
    fold = calibrate.Fold(f["name"], (), tuple(scenes), {g: pair[g] for g in ok}, eval_idx,
                          calibrate.keep_units(units, eval_idx, pair), sidx, missed)
    return xcalibrate.LocationFold(fold, n, feasible)


def entry_folds(token, j: Joined, key: Sequence, thresholds: Mapping) -> Tuple[calibrate.Units, list]:
    """(units, folds) of the entry ``key`` = (design, screen, form, alpha, method) of thresholds.json (its parsed
    content), on the units of the union of its folds' evaluation scenes; nothing is calibrated. Folds of design d_a and
    d_b are xcalibrate.LocationFold objects with n and feasible as read and no threshold for an infeasible group
    (``_location_fold``). Code round R8a (sheet section 4; DEC33 item 6): the body of _entry_folds, keyed by the
    entry."""
    xguard.require_token(token, "the folds of an entry of thresholds.json")
    key = tuple(key)
    (entry,) = [e for e in thresholds["entries"]
                if (e["design"], e["screen"], e["form"], e["alpha"], e["method"]) == key]
    index = {s: k for k, s in enumerate(j.table.scenes)}
    evals = [[index[s] for s in f["eval"]] for f in entry["folds"]]
    units, alpha, method = _units(j, entry["screen"], sorted({k for ev in evals for k in ev})), key[3], key[4]
    if entry["design"] in ("d_a", "d_b"):
        return units, [_location_fold(units, f, ev, alpha, method, entry["form"] == "groupwise")
                       for f, ev in zip(entry["folds"], evals)]
    return units, [_fold(units, f["name"], ev, [_threshold(f[g]["t"], f[g]["n"], alpha, method, f[g]["feasible"])
                                                for g in xcalibrate.GROUP_NAMES.values()])
                   for f, ev in zip(entry["folds"], evals)]


def _entry_folds(token, j: Joined, row: str, alpha: float,
                 thresholds: Mapping) -> Tuple[calibrate.Units, List[calibrate.Fold]]:
    """The folds of the entry (method "crc") of a calibrated row, on the units of its evaluation scenes."""
    return entry_folds(token, j, (*ROW_ENTRY[row], alpha, "crc"), thresholds)


def row_folds(token, j: Joined, row: str, alpha: Optional[float],
              thresholds: Mapping) -> Tuple[calibrate.Units, List[calibrate.Fold]]:
    """The units and folds of a run of RUNS with given thresholds (``thresholds``: the content of thresholds.json).
    Nothing is calibrated. Rows 1 to 3 keep every unit of T; row 7 is S-CFAR at Pfa 1e-6; the others take the
    thresholds of their entry behind ROW_ENTRY."""
    xguard.require_token(token, "the folds of a table row")
    if row in ROW_ENTRY:
        return _entry_folds(token, j, row, alpha, thresholds)
    if row == "7":
        return nominal_folds(token, j, "b_prime", rule_v3.NOMINAL_PFA_TABLE)
    units = _units(j, "ORACLE", _scenes(j, row))
    return units, [_fold(units, "all", _scenes(j, row), [_threshold(-math.inf)] * 2)]


def nominal_folds(token, j: Joined, design: str, pfa: float) -> Tuple[calibrate.Units, List[calibrate.Fold]]:
    """S-CFAR at the nominal threshold of ``pfa`` (rule section 4, unrounded): one fold per location of D and T (design
    "b") or of T ("b_prime")."""
    xguard.require_token(token, "the folds of a nominal threshold")
    scenes = j.scene_sets[{"b": "D_T", "b_prime": "T"}[design]]
    units, t = _units(j, "CFAR", scenes), _threshold(rule_v3.nominal_threshold(pfa))
    return units, [_fold(units, f"location_{loc:02d}", [k for k in scenes if j.location[k] == loc], [t, t])
                   for loc in sorted({j.location[k] for k in scenes})]


# ------------------------------------------------------------------ table1_rows.json


def _pooled(units: calibrate.Units, folds: Sequence[calibrate.Fold], n_scenes: int) -> dict:
    """The numbers of one run. The windows per scene divide by every evaluation scene (rule 8.2); evaluate leaves out
    the scenes without a unit, so its two fields do not go into the file."""
    pooled = evaluate.summarise_folds(units, folds)["pooled"]
    kept = np.concatenate([units.group[f.eval_idx][f.keep] for f in folds])
    return {"n_eval_scenes": n_scenes, "windows_per_scene": pooled["kept"] / n_scenes,
            "kept_open_sea": int(np.count_nonzero(kept == calibrate.OPEN)),
            "kept_coastal": int(np.count_nonzero(kept == calibrate.COASTAL)),
            "pooled": {k: v for k, v in pooled.items() if k not in ("windows_per_scene", "n_scenes")}}


def _losses(j: Joined, row: str, folds: Sequence[calibrate.Fold]) -> Dict[str, Optional[dict]]:
    """Losses (i) to (iii) of rule section 2.7 at the keep set of the run; "manual" is None without a manual source."""
    screen, out = ROW_ENTRY[row][1] if row in ROW_ENTRY else "CFAR" if row == "7" else "ORACLE", {}
    for ship_set in _LOSS_SETS:
        if ship_set == "manual" and not j.manual_available:
            out[ship_set] = None
            continue
        units = _units(j, screen, _scenes(j, row), ship_set=ship_set)
        pooled = evaluate.summarise_folds(units, xcalibrate.reevaluate_folds(units, folds))["pooled"]
        out[ship_set] = {k: v for k, v in pooled.items() if k.startswith(("smr", "n_ship", "ship_weighted_miss"))}
    return out


def row_metrics(token, j: Joined, thresholds: Mapping) -> dict:
    """table1_rows.json: the kept units, the SMR and the secondary losses of the 34 runs, and S-CFAR at the three
    nominal Pfa values under designs (b) and (b')."""
    xguard.require_token(token, "the rows of Table I")
    rows, nominal = [], []
    for row, alpha in RUNS:
        units, folds = row_folds(token, j, row, alpha, thresholds)
        rows.append({"row": row, "alpha": alpha, **_pooled(units, folds, len(_scenes(j, row))),
                     "losses": _losses(j, row, folds)})
    for design in ("b", "b_prime"):
        for pfa in rule_v3.NOMINAL_PFAS:
            units, folds = nominal_folds(token, j, design, pfa)
            n = sum(len(f.eval_scenes) for f in folds)
            nominal.append({"design": design, "pfa": pfa, **_pooled(units, folds, n)})
    return {"manual_available": j.manual_available, "rows": rows, "nominal": nominal}


# ------------------------------------------------------------------ the detections of a row (rule section 7.5)


def table_scene(token, j: Joined, sid: str, caches: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping]]) -> TScene:
    """One T scene from {kind: (arrays, meta)} of TABLE_KINDS and "labels" (the label store). A detection whose cell is
    no unit of the scene is a ValueError."""
    xguard.require_token(token, "the detections and labels of a T scene")
    geom = xp1cache.geometry_from_cache(*caches["geometry"])
    land = xp2cache.landmask_t_from_cache(*caches["landmask"], geom)
    of_t = np.isin(j.table.scene, j.scene_sets["T"])
    mine = j.table.scene[of_t] == j.table.scenes.index(sid)
    units = np.flatnonzero(mine)
    grid = np.full(geom.R * geom.C, -1, np.int64)
    grid[(j.table.r[of_t][mine] - 1) * geom.C + j.table.c[of_t][mine] - 1] = units
    boxes = {}
    for kind in ("det800", "det896"):
        d = xp2infer.dets_of(kind, caches[kind][0], geom)
        if (grid[d.cell] < 0).any():
            raise ValueError(f"{kind}: a detection lies in a cell that is no unit of its scene")
        b = xp2infer.scene_boxes(d)
        boxes[kind] = Boxes(grid[d.cell], xdetect.box_centres(b), d.conf, evaluate.on_land(b, land, rule_v3.BLOCK_PX))
    arrays, meta = caches["labels"]
    labels = xp1cache.labels_from_cache(arrays, meta)
    return TScene(boxes, labels, units[np.asarray(arrays["unit_index"])[labels.error == 0]])


def row_detections_t(token, scene: TScene, row: str, kept: np.ndarray) -> Boxes:
    """The detections of a row: the 896 px pass (row 1: the 800 px pass), the boxes of the kept units (``kept``: bool
    over the units of T), for rule_v3.POST_FILTER_ROWS without those on land. Order and dtypes as cached."""
    xguard.require_token(token, "the detections of a table row")
    b = scene.boxes["det800" if row == "1" else "det896"]
    m = kept[b.unit]
    if row in rule_v3.POST_FILTER_ROWS:
        m = m & ~b.land
    return Boxes(*(x[m] for x in b))


def kept_t(token, j: Joined, row: str, alpha: Optional[float], thresholds: Mapping) -> np.ndarray:
    """bool over the units of T: the keep set of a run, False on the C-X3 scenes for row 4o."""
    xguard.require_token(token, "the keep set of a table row")
    _, folds = row_folds(token, j, row, alpha, thresholds)
    scene = j.table.scene[np.isin(j.table.scene, j.scene_sets["T"])]
    kept, of_row = np.zeros(scene.size, bool), np.flatnonzero(np.isin(scene, _scenes(j, row)))
    for f in folds:
        kept[of_row[f.eval_idx]] = f.keep
    return kept


# ------------------------------------------------------------------ table1_match.json (rule sections 8.3 to 8.7)


def _need_as_the_rule(r: float, n_objects: int) -> None:
    """A ValueError where evaluate.fp_at_recall (true positives >= r n - 1e-12, in floats) asks for another number of
    true positives than the rule (recall >= r, r as written): for the levels of the rule from 40,980 objects at 0.55 on
    (DEC30)."""
    if math.ceil(r * n_objects - 1e-12) != math.ceil(Fraction(str(r)) * n_objects):
        raise ValueError(f"recall {r} with {n_objects} objects: evaluate.fp_at_recall and the rule (recall >= r) ask "
                         "for another number of true positives; ask the author")


def _at_recall(conf: np.ndarray, tp: np.ndarray, n_objects: int, n_scenes: int, r: Optional[float]) -> dict:
    """False positives per scene at recall ``r`` (rule 8.5); a row that misses r, or no r, has null for every number."""
    if r is not None:
        _need_as_the_rule(r, n_objects)
    got = {"reached": False} if r is None else evaluate.fp_at_recall(conf, tp, n_objects, n_scenes, r)
    return {"reached": got["reached"],
            **{k: got[k] if got["reached"] else None for k in ("tau", "fp", "fp_per_scene", "recall")}}


def run_matches(token, j: Joined, thresholds: Mapping, scenes: Mapping[str, TScene], row: str,
                alpha: Optional[float]) -> Dict[int, Tuple[np.ndarray, np.ndarray, int]]:
    """{T scene position: xdetect.scene_match} of a run over its evaluation scenes in T order: all label rows of the
    scene (rule 8.3; the objects of skipped units stay in the ground truth). R8 pools subsets of these."""
    xguard.require_token(token, "the matches of a table row")
    kept, found = kept_t(token, j, row, alpha, thresholds), {}
    for k in _scenes(j, row):
        scene = scenes[j.table.scenes[k]]
        d = row_detections_t(token, scene, row, kept)
        found[k] = xdetect.scene_match(d.xy, d.conf, *xdetect.label_points(scene.labels))
    return found


def _set_by(r_star: Optional[float], reached: Mapping[str, float]) -> List[str]:
    """The reached setter rows that hold r* down, in the order of the rule: below 0.70, those whose largest recall does
    not reach the next value above r* in C4 (with the tolerance of evaluate.choose_r_star), so each of them alone keeps
    r* where it is. None at r* 0.70 or null, and none when r* is 0.65 only because a setter reaches none of the values,
    which not_reached names (DEC30 item 3)."""
    tol = 1e-12
    if r_star is None or r_star >= rule_v3.R_STAR - tol:
        return []
    up = min(v for v in (rule_v3.R_STAR, *rule_v3.R_STAR_FALLBACKS) if v > r_star + tol)
    return [r for r, v in reached.items() if v < up - tol]


def row_matching(token, j: Joined, thresholds: Mapping, scenes: Mapping[str, TScene]) -> dict:
    """table1_match.json; ``scenes``: {T scene: TScene} over all of T.

    Every run is matched per scene (``run_matches``) and pooled in T order. r* comes once, from the ten setter rows at
    alpha 0.05 (C4 with entry 19), and serves every alpha; recall 0.60 (rule 8.6) and 0.70, whatever r* is, stand beside
    it. "r_star_set_by": the reached setters that hold r* down (``_set_by``, DEC30 item 3); below 0.70 the numbers at
    0.70 are exploratory (DEC29 item 5); "row_4o_scenes_left_out": the C-X3 scenes, in T order (DEC29 item 2).
    "ap_pt_kept" is AP_pt divided by that of row 2 over the same evaluation scenes (DEC29 item 2). Without an object in
    T r* is null and no setter reaches it. A level where evaluate and the rule ask for another number of true
    positives is a ValueError (DEC30)."""
    xguard.require_token(token, "the matching of the table rows")
    found = {run: run_matches(token, j, thresholds, scenes, *run) for run in RUNS}
    pooled = {run: evaluate.pool_matches(list(m.values())) for run, m in found.items()}
    most = {run: evaluate.max_recall(tp, n) for run, (_, tp, n) in pooled.items()}
    setters = {r: most[r, _A if r in ROW_ENTRY else None] for r in xdetect.R_STAR_SETTER_ROWS}
    c4 = ({"r_star": None, "not_reached": list(setters)} if any(math.isnan(v) for v in setters.values())
          else xdetect.choose_r_star_v3(setters))
    low = {r: v for r, v in setters.items() if r not in c4["not_reached"]}  # empty when r* is null
    rows = []
    for (row, alpha), (conf, tp, n) in pooled.items():
        at = _scenes(j, row)
        ap, ref = (_number(xdetect.ap_pt([found[run][k] for k in at])) for run in ((row, alpha), ("2", None)))
        rows.append({"row": row, "alpha": alpha, "n_eval_scenes": len(at), "n_objects": n,
                     "max_recall": _number(most[row, alpha]),
                     "at_r_star": _at_recall(conf, tp, n, len(at), c4["r_star"]),
                     "at_r_secondary": _at_recall(conf, tp, n, len(at), rule_v3.R_SECONDARY),
                     "at_r_primary": _at_recall(conf, tp, n, len(at), rule_v3.R_STAR),
                     "ap_pt": ap, "ap_pt_kept": ap / ref if ref else None})
    return {"r_star": c4["r_star"], "not_reached": c4["not_reached"],
            "r_star_set_by": _set_by(c4["r_star"], low),
            "r_primary_exploratory": c4["r_star"] is None or c4["r_star"] < rule_v3.R_STAR,
            "row_4o_scenes_left_out": [j.table.scenes[k] for k in j.scene_sets["T"] if k not in _scenes(j, "4o")],
            "rows": rows}


# ------------------------------------------------------------------ official_f1.json (rule section 8.12)


def official_rows(token, j: Joined, thresholds: Mapping, scenes: Mapping[str, TScene],
                  contours: Mapping[str, np.ndarray], c_f1: float) -> dict:
    """official_f1.json: F1_D, F1_S and the vessel recall of rows 2, 3 and 9 (alpha 0.05) at confidence ``c_f1`` by the
    metric.py convention; ``contours``: {T scene: (n, 2) vertices (row, column)}. The scenes that are not scored are
    named per reason (entry 18)."""
    xguard.require_token(token, "the official F1")
    order = [j.table.scenes[k] for k in j.scene_sets["T"]]
    labels = [xdetect.official_label_arrays(scenes[s].labels) for s in order]
    gt, low, km, vessel, gt_rows, low_rows = ([x[k] for x in labels] for k in (
        "gt_rc", "low_rc", "gt_distance_km", "gt_is_vessel", "gt_file_row", "low_file_row"))
    files = {"gt_file_row": gt_rows, "low_file_row": low_rows}
    rows = []
    for row in rule_v3.F1_ROWS:
        kept, sent = kept_t(token, j, row, _A if row in ROW_ENTRY else None, thresholds), []
        for s in order:
            d = row_detections_t(token, scenes[s], row, kept)
            sent.append(xdetect.submit_rc(d.xy[xdetect.conf_at_least(d.conf, c_f1)]))
        f1_d = xdetect.official_f1(sent, gt, low, **files)
        f1_s = xdetect.official_f1_shore(sent, gt, low, km, [contours[s] for s in order], **files)
        rows.append({"row": row,
                     "f1_d": {**{k: f1_d[k] for k in ("tp", "fp", "fn", "f1")},
                              "unscored": {why: [order[i] for i in at] for why, at in f1_d["unscored"].items()},
                              "all_dropped": [order[i] for i in f1_d["all_dropped"]]},
                     "f1_s": {k: f1_s[k] for k in ("tp", "fp", "fn", "f1", "n_counted")},
                     "vessel_recall": _number(xdetect.vessel_recall(sent, gt, vessel, low, **files))})
    return {"c_f1": c_f1, "n_placeholder_gt": f1_s["n_placeholder"], "rows": rows}


# ------------------------------------------------------------------ family.json (rule section 10)


def _same_points(point: Mapping[str, np.ndarray], counts: Mapping[str, Sequence[Tuple[int, int]]]) -> None:
    """The kept fractions of the bootstrap on the original data must be those of the rows 9, 5 and 6 (two separate
    calibrations), or ValueError. Both are quotients of the same integers; without a unit both are undefined."""
    for screen, columns in counts.items():
        for (kept, n), got in zip(columns, point[screen], strict=True):
            if not (np.isnan(got) if n == 0 else got == kept / n):
                raise ValueError(f"{screen}: the kept units of the bootstrap and of table1_rows.json differ")


def _block_matchers(token, scenes: Sequence[TScene], units: calibrate.Units, t: Sequence[int],
                    row: str = "3") -> List[List[xstats.PointBlockMatcher]]:
    """Per T scene one matcher per resampling block: the detections of ``row`` (row_detections_t; row 3 for H5) and
    the label rows of its units. Code round R8a (sheet section 4): ``row`` for the detection intervals of rows 1 and
    2, which have their own detections."""
    everything, out = np.ones(units.n, bool), []
    for scene, blocks in zip(scenes, xstats.scene_blocks(units, t), strict=True):
        d, rows = row_detections_t(token, scene, row, everything), xdetect.label_points(scene.labels)
        out.append([])
        for ids in blocks:
            m, of = np.isin(d.unit, ids), np.isin(scene.label_unit, ids)
            out[-1].append(xstats.PointBlockMatcher(ids, d.xy[m], d.conf[m], d.unit[m], *(x[of] for x in rows),
                                                    xdetect.scene_match))
    return out


def _objects(matchers: Sequence[Sequence[xstats.PointBlockMatcher]], draws: np.ndarray,
             offsets: np.ndarray) -> np.ndarray:
    """int64 (B,): the objects of every replicate (a row of ``draws``) as xstats.fp_delta_bootstrap_ragged pools them
    for evaluate.fp_at_recall, the sum of n_gt over the drawn block instances; keep does not change n_gt."""
    n = [np.array([m.match(np.zeros(m.unit_ids.size, bool))[2] for m in ms], np.int64) for ms in matchers]
    return sum((n[s][draws[:, offsets[s]:offsets[s + 1]]].sum(axis=1) for s in range(len(n))),
               np.zeros(len(draws), np.int64))


def _two_sided(deltas: np.ndarray) -> dict:
    """{"ci", "p", "n_undefined"} of xstats.delta_test, two-sided; ci is None without a defined replicate."""
    t = xstats.delta_test(deltas)
    return {"ci": [float(x) for x in t["ci"]] if t["B_defined"] else None, "p": t["p"], "n_undefined": t["n_undefined"]}


def run_family(token, j: Joined, scenes: Mapping[str, TScene], rows: Mapping, match: Mapping, h1: Mapping) -> dict:
    """family.json: H2 to H5 with the stratified block bootstrap that calibrates again in every replicate, H1 from its
    file, Holm over the five. ``rows``, ``match``, ``h1``: the parsed table1_rows.json, table1_match.json and h1.json.

    H2 to H4 take the kept units from the rows. The point of H5 is row 9 minus row 3 at r* with full-scene matching;
    "delta_blocks" is the same on the original blocks with the matching of the replicates (rule section 10). An arm that
    misses r* gives +inf (row 9) or -inf (row 3). When both miss it on the original data, or r* is null, the points and
    the interval are null, 0 and [0, 0] would read as equality, and p is 1 in Holm (DEC30). Before the bootstrap every
    replicate is checked as the rows are: a number of objects where evaluate and the rule ask for another number of
    true positives at r* is a ValueError (DEC30)."""
    xguard.require_token(token, "H2 to H5")
    t = j.scene_sets["T"]
    units, grids = {s: _units(j, s, t) for s in _FAMILY_RUNS}, {s: _grid(s) for s in _FAMILY_RUNS}
    k = xstats.location_kept_bootstrap(units, j.location, t, _A, grids)
    of_run = {(x["row"], x["alpha"]): x for x in rows["rows"]}
    counts = {}
    for s, run in _FAMILY_RUNS.items():
        x, p = of_run[run], of_run[run]["pooled"]
        counts[s] = [(x["kept_open_sea"], p["n_units_open_sea"]), (x["kept_coastal"], p["n_units_coastal"]),
                     (x["kept_open_sea"] + x["kept_coastal"], p["n_units"])]
    _same_points(k["point"], counts)
    out = {"H1": {key: h1[key] for key in ("delta", "ci", "p", "n_undefined")}}
    for h, (other, column) in _KEPT_TESTS.items():
        (a, n), (b, _) = counts["CFAR"][column], counts[other][column]
        out[h] = {"kept_a": a, "kept_b": b, "n_units": n, "delta": a / n - b / n if n else None,
                  **_two_sided(k["replicates"]["CFAR"][:, column] - k["replicates"][other][:, column])}
    out["H5"] = _h5(token, j, scenes, match, units["CFAR"], k)
    for h, v in stats.holm({h: x["p"] for h, x in out.items()}, rule_v3.FAMILY_ALPHA).items():
        out[h].update(p_holm=v["p_holm"], reject=v["reject"])
    return {"r_star": match["r_star"], "B": int(k["draws"].shape[0]), "seed": rule_v3.BOOTSTRAP_SEED, "hypotheses": out}


def _h5(token, j: Joined, scenes: Mapping[str, TScene], match: Mapping, units: calibrate.Units, k: Mapping) -> dict:
    """H5 on the draws of H2 to H4 (``k``), without Holm."""
    t, r = j.scene_sets["T"], math.inf if match["r_star"] is None else match["r_star"]
    matchers = _block_matchers(token, [scenes[j.table.scenes[i]] for i in t], units, t)
    blocks = xstats.scene_blocks(units, t)

    def deltas(draws, offsets) -> dict:
        nine = xstats.LocationKeepFn(units, j.location, t, _A, _grid("CFAR"), draws, offsets)
        three = xstats.keep_all_fn(blocks, draws, offsets)
        return xstats.fp_delta_bootstrap_ragged(matchers, nine, three, draws, offsets, r, len(t))

    at = {(x["row"], x["alpha"]): x["at_r_star"]["fp_per_scene"] for x in match["rows"]}
    a, b = at["9", _A], at["3", None]
    drawn = ((k["draws"], k["offsets"]), xstats.identity_draws(k["n_blocks"]))
    if match["r_star"] is not None:
        for n in np.unique(np.concatenate([_objects(matchers, *d) for d in drawn])):
            _need_as_the_rule(r, int(n))
    boot, one = (deltas(*d) for d in drawn)
    out = {"fp_a": a, "fp_b": b, "delta": None, "delta_blocks": None, "difference": None,
           **_two_sided(boot["replicates"]), "n_plus_inf": int(np.isposinf(boot["replicates"]).sum()),
           "both_unreached": boot["both_unreached"]}
    if a is None and b is None:
        out.update(ci=None, p=1.0)
        return out
    out["delta"] = math.inf if a is None else -math.inf if b is None else a - b
    if not one["both_unreached"]:
        out["delta_blocks"] = float(one["replicates"][0])
        if math.isfinite(out["delta"]) and math.isfinite(out["delta_blocks"]):
            out["difference"] = out["delta"] - out["delta_blocks"]
    return out
