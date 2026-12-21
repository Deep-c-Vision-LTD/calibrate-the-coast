"""Evaluation metrics (ANALYSIS_RULE_v2.md section 8) and endpoint rules (section 9).

* Kept fraction kappa = |K| / evaluation units (empty units included), per group;
  always-kept (AK) units count as kept and are counted per group [A1].
* SMR (the guaranteed quantity, realised) over the scorable ship-bearing units
  (primary [A1]), the SMR over all ship-bearing units with AK ships counted as
  not missed (secondary), and the ship-weighted miss rate (AK ships not missed).
* VOC matching: descending confidence (stable order for ties), each detection
  is compared with the ground-truth box of maximum IoU; it is a true positive
  if that IoU >= 0.5 and the box is not yet matched, otherwise a false
  positive. All ground-truth boxes count (no "difficult" ignore). Ships in
  skipped units stay in the ground truth. IoU uses continuous coordinates
  (no +1), the same convention used to build the detector labels.
* FP per scene at matched recall r*, recall at tau, VOC all-point AP50.
* E1 category, the two E2 levels [A1], K1 (row 9v excluded [A1]) and the C4 choice of r*.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from . import rule
from .calibrate import COASTAL, GROUP_NAMES, OPEN, Units

# ------------------------------------------------------------------ screen metrics


def unit_losses(units: Units, ship_idx: np.ndarray, missed: np.ndarray,
                include_ak: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(unit index, L_u) for the ship-bearing units that have ships among ship_idx.

    Primary (include_ak=False, section 2.5 [A1]): scorable ship-bearing units only, with
    L_u = missed non-AK ships / n'_u. include_ak=True: every ship-bearing unit, L_u = missed
    ships / n_u (ships in AK cells are never missed), the secondary SMR of section 2.7."""
    ship_idx = np.asarray(ship_idx, dtype=np.int64)
    missed = np.asarray(missed, dtype=bool)
    if include_ak:
        denom = units.n_ships
    else:
        m = ~np.isposinf(units.ship_score[ship_idx])
        ship_idx, missed = ship_idx[m], missed[m]
        denom = units.n_scorable
    su = units.ship_unit[ship_idx]
    uniq, inv = np.unique(su, return_inverse=True)
    lost = np.bincount(inv, weights=missed.astype(np.float64), minlength=uniq.size)
    return uniq, lost / denom[uniq]


def summarise(units: Units, eval_idx: np.ndarray, keep: np.ndarray, ship_idx: np.ndarray, missed: np.ndarray) -> dict:
    """Screen metrics over one evaluation set (pooled over its scenes)."""
    eval_idx = np.asarray(eval_idx)
    keep = np.asarray(keep, dtype=bool)
    g = units.group[eval_idx]
    out = {
        "n_units": int(eval_idx.size),
        "kept": int(keep.sum()),
        "kept_fraction": float(keep.mean()) if keep.size else None,
        "n_scenes": int(np.unique(units.scene[eval_idx]).size),
    }
    ak = units.ak[eval_idx]
    minus_inf = np.isneginf(units.score[eval_idx])
    out["n_ak"] = int(ak.sum())
    out["n_minus_inf"] = int(minus_inf.sum())
    for gid, name in GROUP_NAMES.items():
        m = g == gid
        out[f"n_units_{name}"] = int(m.sum())
        out[f"kept_fraction_{name}"] = float(keep[m].mean()) if m.any() else None
        out[f"n_ak_{name}"] = int(ak[m].sum())  # AK units: kept, processed by the detector [A1]
        out[f"n_minus_inf_{name}"] = int(minus_inf[m].sum())  # no-sea units under the AK rule
    # primary: scorable ship-bearing units [A1]
    uids, L = unit_losses(units, ship_idx, missed)
    gu = units.group[uids]
    out["n_ship_bearing"] = int(uids.size)
    out["smr"] = float(L.mean()) if L.size else None
    for gid, name in GROUP_NAMES.items():
        m = gu == gid
        out[f"n_ship_bearing_{name}"] = int(m.sum())
        out[f"smr_{name}"] = float(L[m].mean()) if m.any() else None
        out[f"smr_num_{name}"] = float(L[m].sum())
    # secondary: all ship-bearing units, AK ships counted as not missed [A1]
    uids_a, L_a = unit_losses(units, ship_idx, missed, include_ak=True)
    gu_a = units.group[uids_a]
    out["n_ship_bearing_all"] = int(uids_a.size)
    out["smr_all"] = float(L_a.mean()) if L_a.size else None
    out["n_ship_bearing_minus_inf"] = int(np.isneginf(units.score[uids_a]).sum())
    for gid, name in GROUP_NAMES.items():
        m = gu_a == gid
        out[f"n_ship_bearing_all_{name}"] = int(m.sum())
        out[f"smr_all_{name}"] = float(L_a[m].mean()) if m.any() else None
    out["n_ships"] = int(np.asarray(missed).size)
    out["ship_weighted_miss"] = float(np.mean(missed)) if np.asarray(missed).size else None
    out["windows_per_scene"] = out["kept"] / out["n_scenes"] if out["n_scenes"] else None
    return out


def summarise_folds(units: Units, folds: Sequence) -> dict:
    """Pooled summary over the evaluation units of all folds, plus one row per fold."""
    eval_idx = np.concatenate([f.eval_idx for f in folds])
    keep = np.concatenate([f.keep for f in folds])
    sidx = np.concatenate([f.ship_idx for f in folds])
    missed = np.concatenate([f.missed for f in folds])
    pooled = summarise(units, eval_idx, keep, sidx, missed)
    rows = []
    for f in folds:
        r = summarise(units, f.eval_idx, f.keep, f.ship_idx, f.missed)
        r["fold"] = f.name
        r["eval_scenes"] = list(f.eval_scenes)
        r["thresholds"] = {GROUP_NAMES[g]: f.thresholds[g].t for g in (OPEN, COASTAL)}
        r["n_cal"] = {GROUP_NAMES[g]: f.thresholds[g].n for g in (OPEN, COASTAL)}
        r["feasible"] = {GROUP_NAMES[g]: f.thresholds[g].feasible for g in (OPEN, COASTAL)}
        rows.append(r)
    return {"pooled": pooled, "folds": rows}


def per_scene_ratio_parts(units: Units, folds: Sequence, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(scenes, sum of L_u, count of ship-bearing units) per evaluation scene for one group."""
    scenes, num, den = [], [], []
    for f in folds:
        uids, L = unit_losses(units, f.ship_idx, f.missed)
        for k in f.eval_scenes:
            m = (units.scene[uids] == k) & (units.group[uids] == group)
            scenes.append(k)
            num.append(float(L[m].sum()))
            den.append(int(m.sum()))
    return np.array(scenes), np.array(num), np.array(den)


# ------------------------------------------------------------------ detection metrics


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = aa[:, None] + ab[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def voc_match(det_boxes: np.ndarray, det_conf: np.ndarray, gt_boxes: np.ndarray, iou_thr: float = rule.MATCH_IOU):
    """VOC matching within one image or scene.

    Returns (conf sorted descending, tp flags in that order, order indices)."""
    conf = np.asarray(det_conf, dtype=np.float64).ravel()
    order = np.argsort(-conf, kind="mergesort")
    tp = np.zeros(conf.size, dtype=bool)
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if conf.size == 0 or gt.shape[0] == 0:
        return conf[order], tp, order
    db = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)[order]
    used = np.zeros(gt.shape[0], dtype=bool)
    # chunk the IoU matrix to bound memory
    for c0 in range(0, db.shape[0], 4096):
        ious = iou_matrix(db[c0 : c0 + 4096], gt)
        best = ious.argmax(axis=1)
        bestv = ious[np.arange(best.size), best]
        for t in range(best.size):
            if bestv[t] >= iou_thr and not used[best[t]]:
                used[best[t]] = True
                tp[c0 + t] = True
    return conf[order], tp, order


def pool_matches(per_scene: Sequence[tuple[np.ndarray, np.ndarray, int]]):
    """Pool (conf, tp, n_gt) of several scenes into one sorted list."""
    conf = np.concatenate([p[0] for p in per_scene]) if per_scene else np.empty(0)
    tp = np.concatenate([p[1] for p in per_scene]) if per_scene else np.empty(0, bool)
    n_gt = int(sum(p[2] for p in per_scene))
    order = np.argsort(-conf, kind="mergesort")
    return conf[order], tp[order], n_gt


def recall_at(conf: np.ndarray, tp: np.ndarray, n_gt: int, tau: float) -> float:
    return float(np.sum(tp[conf >= tau]) / n_gt) if n_gt else float("nan")


def max_recall(tp: np.ndarray, n_gt: int) -> float:
    return float(np.sum(tp) / n_gt) if n_gt else float("nan")


def fp_at_recall(conf: np.ndarray, tp: np.ndarray, n_gt: int, n_scenes: int, r_star: float = rule.R_STAR) -> dict:
    """tau* = largest tau with pooled recall >= r*; FP per scene = FP with conf >= tau* / n_scenes.

    conf, tp: pooled detections sorted by descending conf (``pool_matches``)."""
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.asarray(tp, dtype=bool)
    if n_gt == 0 or conf.size == 0:
        return {"reached": False, "tau": None, "fp_per_scene": None, "recall": 0.0, "r_star": r_star}
    ctp = np.cumsum(tp)
    hit = np.nonzero(ctp >= r_star * n_gt - 1e-12)[0]
    if hit.size == 0:
        return {"reached": False, "tau": None, "fp_per_scene": None, "recall": float(ctp[-1] / n_gt), "r_star": r_star}
    tau = conf[hit[0]]
    sel = conf >= tau
    fp = int(np.sum(sel & ~tp))
    return {"reached": True, "tau": float(tau), "fp_per_scene": fp / n_scenes, "fp": fp,
            "recall": float(np.sum(tp[sel]) / n_gt), "r_star": r_star}


def ap_voc(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """VOC all-point interpolated AP from pooled, descending-sorted detections."""
    if n_gt == 0:
        return float("nan")
    tp = np.asarray(tp, dtype=np.float64)
    if tp.size == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, np.finfo(float).eps)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def choose_r_star(max_recall_by_row: dict, setter_rows: Optional[Sequence] = None) -> dict:
    """Contingent C4. Rows 2-6 and 8-10 (5b, 6b included) set r*; row 7 never does, and neither
    does row 9v (ANALYSIS_RULE_v2.md section 14, C4 [A1]), even if passed in ``setter_rows``.

    max_recall_by_row: {row: max pooled recall over scenes 11-15}.
    Returns {"r_star": value or None, "not_reached": [rows]}."""
    rows = list(max_recall_by_row) if setter_rows is None else list(setter_rows)
    never = {str(r) for r in rule.R_STAR_NEVER_SETS} | {f"row{r}" for r in rule.R_STAR_NEVER_SETS}
    rows = [r for r in rows if str(r).lower() not in never]
    rec = {r: max_recall_by_row[r] for r in rows}
    tol = 1e-12
    if all(v >= rule.R_STAR - tol for v in rec.values()):
        return {"r_star": rule.R_STAR, "not_reached": []}
    floor = rule.R_STAR_FALLBACKS[-1]
    excluded = [r for r in rows if rec[r] < floor - tol]
    remaining = [r for r in rows if r not in excluded]
    if not remaining:
        return {"r_star": None, "not_reached": rows}
    lo = min(rec[r] for r in remaining)
    r_star = max(c for c in rule.R_STAR_FALLBACKS if c <= lo + tol)
    return {"r_star": r_star, "not_reached": excluded}


# ------------------------------------------------------------------ detections of a row


def detection_units(boxes: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> np.ndarray:
    """Flat unit index (within the scene) of each detection centre."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cx, cy = 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])
    i = np.clip(np.floor(cy / geom.unit).astype(int), 0, geom.n_rows - 1)
    j = np.clip(np.floor(cx / geom.unit).astype(int), 0, geom.n_cols - 1)
    return i * geom.n_cols + j


def on_land(boxes: np.ndarray, land_blocks: np.ndarray, block: int = rule.BLOCK_PX) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cx, cy = 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])
    bi = np.clip(np.floor(cy / block).astype(int), 0, land_blocks.shape[0] - 1)
    bj = np.clip(np.floor(cx / block).astype(int), 0, land_blocks.shape[1] - 1)
    return land_blocks[bi, bj]


def row_detections(boxes, conf, keep_units_flat: Optional[np.ndarray], land_blocks: Optional[np.ndarray],
                   geom: rule.Geometry = rule.DEFAULT_GEOMETRY):
    """Detections of a screened row = exhaustive-window detections whose centre unit is kept,
    minus those on land when the post-filter applies (rows 3-10)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    conf = np.asarray(conf, dtype=np.float64).ravel()
    m = np.ones(conf.size, dtype=bool)
    if keep_units_flat is not None:
        m &= np.asarray(keep_units_flat, dtype=bool)[detection_units(boxes, geom)]
    if land_blocks is not None:
        m &= ~on_land(boxes, land_blocks, geom.block)
    return boxes[m], conf[m]


# ------------------------------------------------------------------ endpoints and timing


def e1_category(smr_pooled: dict, smr_p95: dict) -> str:
    """E1 (section 9): 'holds', 'fails' or 'approximately holds'.
    smr_pooled, smr_p95: {group name: value} for open_sea and coastal."""
    groups = ("open_sea", "coastal")
    if any(smr_pooled[g] is not None and smr_pooled[g] > rule.E1_P95_MAX for g in groups):
        return "fails"
    if all(smr_pooled[g] is not None and smr_pooled[g] <= rule.E1_POOLED_MAX and smr_p95[g] is not None
           and smr_p95[g] <= rule.E1_P95_MAX for g in groups):
        return "holds"
    return "approximately holds"


def speedup(t_ref_by_scene: dict, t_row_by_scene: dict) -> dict:
    """S = sum T_ref / sum T_row; per-scene speedups (section 8.10)."""
    ks = sorted(t_ref_by_scene)
    s_sum = sum(t_ref_by_scene[k] for k in ks) / sum(t_row_by_scene[k] for k in ks)
    per = {k: t_ref_by_scene[k] / t_row_by_scene[k] for k in ks}
    return {"S": s_sum, "per_scene": per, "min_per_scene": min(per.values())}


def e2_success(sp: dict) -> bool:
    """E2 primary level (unchanged from version 1.0): S >= 2.0 and every per-scene speedup >= 1.5."""
    return sp["S"] >= rule.E2_SPEEDUP_SUM and sp["min_per_scene"] >= rule.E2_SPEEDUP_SCENE


def e2_level(sp: dict) -> str:
    """E2 level reached (section 9 [A1]): "primary" (S >= 2.0, every scene >= 1.5), "secondary"
    (S >= 1.5, every scene >= 1.0; always labelled secondary) or "not met"."""
    if e2_success(sp):
        return "primary"
    if sp["S"] >= rule.E2_SECONDARY_SUM and sp["min_per_scene"] >= rule.E2_SECONDARY_SCENE:
        return "secondary"
    return "not met"


def k1_kill(t_ref_by_scene: dict, t_rows: dict) -> dict:
    """K1: kill unless some calibrated screen (rows 4, 5, 5b, 6, 6b, 8, 9, 9b) has a smaller
    summed time than row 2 and is faster on >= 4 of the 5 test scenes. Row 9v and any other
    row outside the list are refused (adding a row would weaken the kill criterion [A1])."""
    bad = [r for r in t_rows if str(r) not in rule.K1_ROWS]
    if bad:
        raise ValueError(f"rows {bad} are not K1 rows {rule.K1_ROWS}")
    ks = sorted(t_ref_by_scene)
    ref = sum(t_ref_by_scene[k] for k in ks)
    ok = {}
    for row, t in t_rows.items():
        faster = sum(t[k] < t_ref_by_scene[k] for k in ks)
        ok[row] = bool(sum(t[k] for k in ks) < ref and faster >= 4)
    return {"survivors": [r for r, v in ok.items() if v], "kill": not any(ok.values()), "detail": ok}


def median_iqr(x: Sequence[float]) -> dict:
    a = np.asarray(x, dtype=np.float64)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1), "n": int(a.size)}
