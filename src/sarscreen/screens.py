"""Per-unit keep scores for every screen row (ANALYSIS_RULE_v2.md section 4).

Every function returns one score per 800 x 800 unit, as a float64 array of
shape (n_rows, n_cols) in grid order (row band i, column band j). A unit is
kept at threshold t iff its score >= t.

| Row | Screen | Function |
|---|---|---|
| 4 | S-SEA (sea fraction) | ``sea_scores`` |
| 5, 5b | S-CLS presence classifier, 800 / 400 px | ``classifier_scores`` (model is a callable) |
| 6, 6b | S-DET detector pass at 1/2, 1/4 scale | ``detector_pass_scores`` (detector is a callable) |
| 7, 8, 9, 9b | S-CFAR-P2 (dual-pol, land excluded, AK and no-sea rules) | ``cfar_scores``, ``cfar_and_mask`` |
| 9v | S-CFAR-P2 on VV with its own VV-only mask (secondary, [A1]) | ``cfar_and_mask(..., vv_only=True)`` |
| 10 | S-ORACLE | ``oracle_scores`` |

S-CFAR cell scores [A1]: +inf for always-kept cells (n_sea > 0 and n_vis < n_sea / 2),
-inf for no-sea cells (n_sea = 0), otherwise the maximum of z over the cell's blocks
outside E. A +inf score is the AK flag everywhere downstream (calibration excludes
those units, every threshold keeps them).

The classifier and detector enter through small callables so that the screen
logic (inputs, tiling, merge, score definition) is fixed and testable before
any network exists:

* ``predict_logits(batch)``: float32 array (B, 3, S, S), ImageNet-normalised
  channels (VV, VH, (VV + VH) / 2) -> (B,) logits.
* ``detect(windows)``: list of uint8 grey windows (S, S) -> list of
  (boxes (N, 4) xyxy in window pixels, conf (N,)).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from . import cfar, rule
from .lsssdd import crop_padded, grid_offset
from .seamask import LandMask, cell_classes, land_fraction, land_mask_from_planes
from .windows import Window, crop, ownership_merge

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PredictLogits = Callable[[np.ndarray], np.ndarray]
Detect = Callable[[Sequence[np.ndarray]], Sequence[tuple[np.ndarray, np.ndarray]]]


# ------------------------------------------------------------------ S-CFAR


CFAR_WORKERS = rule.CFAR_WORKERS  # [A1] 10 strip threads (section 8.9)


def cfar_scores(vv: Optional[np.ndarray], vh: Optional[np.ndarray], mask: LandMask,
                geom: rule.Geometry = rule.DEFAULT_GEOMETRY, pol: str = "max", cell: Optional[int] = None,
                strip_rows: int = rule.CFAR_STRIP_ROWS, halo: int = rule.CFAR_HALO, workers: int = 1,
                statistic: str = "p2", ak_rule: bool = True) -> np.ndarray:
    """S-CFAR cell scores (section 4 [A1]): z = max(z_VV, z_VH) (pol="max"), or z_VV / z_VH
    alone (ablations, same mask and AK flags); +inf for AK cells, -inf for no-sea cells.
    statistic="v1", ak_rule=False reproduces the version 1.0 score (descriptive G1 form)."""
    cls = cell_classes(mask.L, mask.N, geom, cell)
    return cfar.unit_max_scores(vv, vh, cls["E"], geom, pol, strip_rows, halo, cell, workers, statistic,
                                cls["ak"] if ak_rule else None)


def cfar_and_mask(vv: np.ndarray, vh: Optional[np.ndarray], variant: str = "V1",
                  geom: rule.Geometry = rule.DEFAULT_GEOMETRY, vv_only: bool = False, pols: Optional[tuple] = None,
                  workers: int = CFAR_WORKERS, strip_rows: int = rule.CFAR_STRIP_ROWS,
                  halo: int = rule.CFAR_HALO, statistic: str = "p2", ak_rule: bool = True,
                  mask_workers: int = rule.LANDMASK_MEDIAN_WORKERS,
                  bm_workers: int = rule.LANDMASK_BLOCK_MEAN_WORKERS, return_block_max: bool = False):
    """Land mask and S-CFAR together, as the timed pipelines run them (sections 4 and 8.9 [A1]).

    The land mask (banded block means and banded 7 x 7 median, ``mask_workers`` threads) runs in
    its own thread while the CFAR strips run in ``workers`` threads; E, the AK and no-sea flags
    and the cell scores are applied afterwards on the block grid. Identical to computing the mask
    first and then ``cfar_scores`` (any worker counts, any strip height that is a multiple of 16).
    vv_only=True: VV-only mask and z_VV (contingent C1, or row 9v with ``row9v_variant``).
    Returns ({pol: unit scores}, LandMask) and, if return_block_max, the block maxima too."""
    from concurrent.futures import ThreadPoolExecutor

    use_vh = None if vv_only else vh

    def mask() -> LandMask:
        return land_mask_from_planes(vv, use_vh, variant, vv_only=use_vh is None, block=geom.block,
                                     bm_workers=bm_workers, median_workers=mask_workers)

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(mask)
        bm = cfar.block_max_z(vv, use_vh, geom, strip_rows, halo, pols, workers, statistic)
        lm = fut.result()
    cls = cell_classes(lm.L, lm.N, geom)
    ak = cls["ak"] if ak_rule else None
    scores = {k: cfar.cell_scores(v, cls["E"], geom, None, ak) for k, v in bm.items()}
    if return_block_max:
        return scores, lm, bm
    return scores, lm


def nominal_threshold(pfa: float = rule.NOMINAL_PFA_TABLE) -> float:
    """Row 7 threshold t_nom = Phi^{-1}(1 - Pfa) (Gaussian clutter model, no calibration)."""
    return cfar.gaussian_threshold(pfa)


# ------------------------------------------------------------------ S-SEA and S-ORACLE


def sea_scores(L: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> np.ndarray:
    """S-SEA: s_u = 1 - f_land,u."""
    return 1.0 - land_fraction(L, geom)


def oracle_scores(n_ships: np.ndarray) -> np.ndarray:
    """S-ORACLE: s_u = n_u (kept at t = 0.5 iff ship-bearing)."""
    return np.asarray(n_ships, dtype=np.float64)


# ------------------------------------------------------------------ S-CLS


def classifier_input(vv: np.ndarray, vh: np.ndarray, i: int, j: int, geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                     size: int = 800) -> np.ndarray:
    """(3, size, size) float32: core of unit (i, j), channels (VV, VH, (VV + VH) / 2) in [0, 1],
    area-resized to ``size`` if needed, then ImageNet mean / std normalised."""
    y0, x0 = grid_offset(i, j, geom)
    a = crop_padded(vv, y0, x0, geom.unit, geom.unit).astype(np.float32) / 255.0
    b = crop_padded(vh, y0, x0, geom.unit, geom.unit).astype(np.float32) / 255.0
    x = np.stack([a, b, 0.5 * (a + b)], axis=-1)
    if size != geom.unit:
        x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def classifier_scores(vv: np.ndarray, vh: np.ndarray, predict_logits: PredictLogits,
                      geom: rule.Geometry = rule.DEFAULT_GEOMETRY, size: int = 800, batch: int = 16,
                      units: Optional[Sequence[tuple[int, int]]] = None) -> np.ndarray:
    """S-CLS: s_u = classifier logit for every unit (or the listed units; others -inf)."""
    scores = np.full((geom.n_rows, geom.n_cols), -np.inf)
    todo = list(units) if units is not None else [(i, j) for i in range(geom.n_rows) for j in range(geom.n_cols)]
    for b0 in range(0, len(todo), batch):
        part = todo[b0 : b0 + batch]
        x = np.stack([classifier_input(vv, vh, i, j, geom, size) for i, j in part])
        logits = np.asarray(predict_logits(x), dtype=np.float64).reshape(-1)
        for (i, j), v in zip(part, logits):
            scores[i, j] = v
    return scores


# ------------------------------------------------------------------ S-DET


def logit(p: np.ndarray, eps: float = rule.DET_SCORE_EPS) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def downsampled_windows(vv: np.ndarray, factor: int, core: int = rule.UNIT_PX, margin: int = rule.WINDOW_MARGIN):
    """Downsample by ``factor`` (INTER_AREA) and tile into cores with a margin (zero padding)."""
    H, W = vv.shape
    if H % factor or W % factor:
        raise ValueError("scene size must be divisible by the factor")
    small = cv2.resize(vv, (W // factor, H // factor), interpolation=cv2.INTER_AREA) if factor > 1 else vv
    h, w = small.shape
    wins = [Window(y, x, core, margin) for y in range(0, h, core) for x in range(0, w, core)]
    return small, wins


def detector_pass_scores(vv: np.ndarray, detect: Detect, geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                         factor: int = 2, margin: int = rule.WINDOW_MARGIN, batch: int = rule.DET_BATCH,
                         core: int = rule.UNIT_PX) -> np.ndarray:
    """S-DET: s_u = logit(clip(max confidence of downsampled-pass detections whose centre,
    mapped back by the factor, lies in the core of u)); logit(1e-6) if none."""
    small, wins = downsampled_windows(vv, factor, core, margin)
    per_window = []
    for b0 in range(0, len(wins), batch):
        crops = [crop(small, w) for w in wins[b0 : b0 + batch]]
        per_window.extend(detect(crops))
    boxes, conf, _ = ownership_merge(wins, per_window)
    best = np.zeros((geom.n_rows, geom.n_cols))
    if conf.size:
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) * factor
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3]) * factor
        inside = (cx >= 0) & (cx < geom.W) & (cy >= 0) & (cy < geom.H)
        i = np.floor(cy[inside] / geom.unit).astype(int)
        j = np.floor(cx[inside] / geom.unit).astype(int)
        np.maximum.at(best, (i, j), conf[inside])
    return logit(best)


# ------------------------------------------------------------------ registry

SCREEN_GRIDS = {
    "CFAR": "CFAR",
    "CFAR_VV": "CFAR",
    "CFAR_VH": "CFAR",
    "CFAR_9V": "CFAR",  # [A1] row 9v (secondary)
    "SEA": "SEA",
    "CLS800": "CLS",
    "CLS800_HALF": "CLS",
    "CLS400": "CLS",
    "DET2": "DET",
    "DET4": "DET",
    "ORACLE": "ORACLE",
}


def grid_for(screen: str) -> np.ndarray:
    return rule.threshold_grid(SCREEN_GRIDS[screen])
