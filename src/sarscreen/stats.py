"""Resampling, p-values and Holm (ANALYSIS_RULE_v2.md sections 9 and 10).

* Scene-cluster bootstrap (E1 and H1): thresholds fixed at their LOSO values,
  the 15 scenes resampled with replacement, the pooled ratio recomputed.
  Scenes without ship-bearing units of the group add zero to both sums; a
  replicate whose denominator is zero is undefined and is excluded (counted).
* Stratified resampling-block bootstrap with recalibration (H2-H5): in each
  replicate each test scene's 24 blocks of 5 x 5 units are drawn with
  replacement; for each held-out scene the LOTSO thresholds are recomputed
  from the ship-bearing units in the resampled blocks of the other test scenes
  (repeats count as separate units) and applied to the resampled blocks of the
  held-out scene. Draws are shared by every screen and arm of a replicate.
  For S-CFAR the recalibration uses the scorable ship-bearing units only
  (always-kept units, score +inf, are kept and count in kappa) [A1].
* p-values: two-sided p = min(1, 2 min(1 + #{D <= 0}, 1 + #{D >= 0}) / (B + 1));
  one-sided (H1) p = (1 + #{D <= 0}) / (B + 1). Percentile CIs.
* Holm step-down over the family at FWER 0.05.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from . import rule
from .calibrate import COASTAL, OPEN, Units, crc_binary_fast

# ------------------------------------------------------------------ p-values, CIs, Holm


def p_two_sided(deltas: np.ndarray) -> float:
    d = np.asarray(deltas, dtype=np.float64)
    B = d.size
    return float(min(1.0, 2.0 * min(1 + np.sum(d <= 0), 1 + np.sum(d >= 0)) / (B + 1)))


def p_one_sided_greater(deltas: np.ndarray) -> float:
    """H0: Delta <= 0 against Delta > 0."""
    d = np.asarray(deltas, dtype=np.float64)
    return float((1 + np.sum(d <= 0)) / (d.size + 1))


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    s = np.asarray(samples, dtype=np.float64)
    s = s[~np.isnan(s)]
    lo, hi = np.percentile(s, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)


def holm(pvalues: dict, fwer: float = rule.FAMILY_ALPHA) -> dict:
    """Holm step-down. Returns {id: {"p", "p_holm", "reject"}}.

    Reject H_(i) if p_(i) <= fwer / (m - i + 1) and every earlier one was
    rejected. Adjusted p-values: running max of (m - i + 1) p_(i), capped at 1."""
    ids = sorted(pvalues, key=lambda h: (pvalues[h], str(h)))
    m = len(ids)
    out, running, still = {}, 0.0, True
    for i, h in enumerate(ids, start=1):
        p = float(pvalues[h])
        running = max(running, min(1.0, (m - i + 1) * p))
        rej = still and p <= fwer / (m - i + 1)
        still = rej
        out[h] = {"p": p, "p_holm": running, "reject": bool(rej)}
    return out


# ------------------------------------------------------------------ scene-cluster bootstrap


def scene_cluster_bootstrap(num: np.ndarray, den: np.ndarray, B: int = rule.BOOTSTRAP_B,
                            seed: int = rule.BOOTSTRAP_SEED) -> dict:
    """Pooled ratio sum(num) / sum(den) over scenes resampled with replacement."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, num.size, size=(B, num.size))
    sn, sd = num[draws].sum(axis=1), den[draws].sum(axis=1)
    ok = sd > 0
    ratio = np.full(B, np.nan)
    ratio[ok] = sn[ok] / sd[ok]
    point = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    r = ratio[ok]
    return {"point": point, "replicates": ratio, "n_undefined": int((~ok).sum()),
            "p95": float(np.percentile(r, 95)) if r.size else float("nan"),
            "ci95": percentile_ci(r) if r.size else (float("nan"), float("nan"))}


# ------------------------------------------------------------------ block bootstrap (LOTSO)


def block_draws(n_scenes: int, n_blocks: int, B: int = rule.BOOTSTRAP_B, seed: int = rule.BOOTSTRAP_SEED) -> np.ndarray:
    """(B, n_scenes, n_blocks) block indices drawn with replacement, shared by all hypotheses."""
    return np.random.default_rng(seed).integers(0, n_blocks, size=(B, n_scenes, n_blocks))


def _block_units(units: Units, scenes: Sequence[int]) -> list[list[np.ndarray]]:
    if units.block is None:
        raise ValueError("units.block is required for the block bootstrap")
    out = []
    for k in scenes:
        idx = np.nonzero(units.scene == k)[0]
        nb = int(units.block[idx].max()) + 1
        out.append([idx[units.block[idx] == b] for b in range(nb)])
    return out


def lotso_kept_bootstrap(units_by_screen: dict, alpha: float, grids: dict, scenes: Sequence[int] = rule.TEST_SCENES,
                         B: int = rule.BOOTSTRAP_B, seed: int = rule.BOOTSTRAP_SEED, groupwise: bool = True,
                         draws: Optional[np.ndarray] = None) -> dict:
    """Kept fractions (open sea, coastal, all) per screen in every replicate.

    units_by_screen: {screen: Units}; all share unit order, scenes, groups and
    blocks (only the score differs). Binary losses (primary configuration).
    Returns {screen: array (B, 3)} and the point estimates."""
    names = list(units_by_screen)
    base = units_by_screen[names[0]]
    blocks = _block_units(base, scenes)
    nb = len(blocks[0])
    if draws is None:
        draws = block_draws(len(scenes), nb, B, seed)
    B = draws.shape[0]
    out = {n: np.empty((B, 3)) for n in names}
    for b in range(B):
        idx_by_scene = [np.concatenate([blocks[s][d] for d in draws[b, s]]) for s in range(len(scenes))]
        for n in names:
            out[n][b] = _lotso_kept(units_by_screen[n], idx_by_scene, alpha, grids[n], groupwise)
    point = {}
    for n in names:
        idx_by_scene = [np.concatenate(blocks[s]) for s in range(len(scenes))]
        point[n] = _lotso_kept(units_by_screen[n], idx_by_scene, alpha, grids[n], groupwise)
    return {"replicates": out, "point": point, "draws": draws}


def _lotso_thresholds(u: Units, idx_by_scene: list, k: int, alpha: float, grid: np.ndarray, groupwise: bool):
    cal = np.concatenate([idx_by_scene[s] for s in range(len(idx_by_scene)) if s != k])
    cal = cal[u.n_scorable[cal] > 0]  # scorable ship-bearing units (AK units never calibrate) [A1]
    if groupwise:
        return np.array([crc_binary_fast(u.score[cal[u.group[cal] == g]], alpha, grid) for g in (OPEN, COASTAL)])
    t = crc_binary_fast(u.score[cal], alpha, grid)
    return np.array([t, t])


def _lotso_kept(u: Units, idx_by_scene: list, alpha: float, grid: np.ndarray, groupwise: bool) -> np.ndarray:
    kept = np.zeros(2)
    tot = np.zeros(2)
    for k, ev in enumerate(idx_by_scene):
        t = _lotso_thresholds(u, idx_by_scene, k, alpha, grid, groupwise)
        g = u.group[ev]
        keep = u.score[ev] >= t[g]
        kept += np.bincount(g, weights=keep, minlength=2)
        tot += np.bincount(g, minlength=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([kept[0] / tot[0], kept[1] / tot[1], kept.sum() / tot.sum()])


def lotso_keep_masks(u: Units, idx_by_scene: list, alpha: float, grid: np.ndarray, groupwise: bool = True):
    """Keep decisions per held-out scene (aligned with idx_by_scene)."""
    out = []
    for k, ev in enumerate(idx_by_scene):
        t = _lotso_thresholds(u, idx_by_scene, k, alpha, grid, groupwise)
        out.append(u.score[ev] >= t[u.group[ev]])
    return out


# ------------------------------------------------------------------ block bootstrap for FP at matched recall (H5)


class BlockMatcher:
    """VOC matching inside one resampling block, cached by the block's keep mask.

    dets: (boxes, conf, unit) of the row's candidate detections whose centre
    lies in the block (unit = global unit index); gts: boxes whose centre lies
    in the block. Land post-filtering must already be applied to dets."""

    def __init__(self, unit_ids: np.ndarray, det_boxes, det_conf, det_unit, gt_boxes):
        from . import evaluate

        self._ev = evaluate
        self.unit_ids = np.asarray(unit_ids)
        self.det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
        self.det_conf = np.asarray(det_conf, dtype=np.float64).ravel()
        pos = {int(u): i for i, u in enumerate(self.unit_ids)}
        self.det_slot = np.array([pos[int(u)] for u in np.asarray(det_unit).ravel()], dtype=np.int64)
        self.gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
        self.cache: dict = {}

    def match(self, keep_slots: np.ndarray):
        key = np.asarray(keep_slots, dtype=bool).tobytes()
        if key not in self.cache:
            m = np.asarray(keep_slots, dtype=bool)[self.det_slot] if self.det_slot.size else np.zeros(0, bool)
            conf, tp, _ = self._ev.voc_match(self.det_boxes[m], self.det_conf[m], self.gt)
            self.cache[key] = (conf, tp, self.gt.shape[0])
        return self.cache[key]


def fp_delta_bootstrap(matchers_by_scene: list, keep_fn_a: Callable, keep_fn_b: Callable, draws: np.ndarray,
                       r_star: float, n_scenes: int) -> dict:
    """Delta = FP(arm a) - FP(arm b) at r* per replicate (H5: a = row 9, b = row 3).

    matchers_by_scene[s][blk]: BlockMatcher per test scene and block.
    keep_fn_x(b, s, blk_instance_idx) -> keep mask over the 25 unit slots of that block instance
    in replicate b (arm b of H5 keeps every unit). Not-reached arms give +/- inf."""
    from . import evaluate

    B = draws.shape[0]
    deltas = np.empty(B)
    both_unreached = 0
    for b in range(B):
        fps = []
        for keep_fn in (keep_fn_a, keep_fn_b):
            parts = []
            for s in range(draws.shape[1]):
                for pos, blk in enumerate(draws[b, s]):
                    parts.append(matchers_by_scene[s][blk].match(keep_fn(b, s, pos)))
            conf, tp, n_gt = evaluate.pool_matches(parts)
            fps.append(evaluate.fp_at_recall(conf, tp, n_gt, n_scenes, r_star))
        ra, rb = fps[0]["reached"], fps[1]["reached"]
        if ra and rb:
            deltas[b] = fps[0]["fp_per_scene"] - fps[1]["fp_per_scene"]
        elif rb:
            deltas[b] = np.inf
        elif ra:
            deltas[b] = -np.inf
        else:
            deltas[b] = 0.0
            both_unreached += 1
    return {"replicates": deltas, "both_unreached": both_unreached}
