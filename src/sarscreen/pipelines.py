"""Timed end-to-end pipelines for the rows of Table I (PLAN.md section 3.2).

Each pipeline is a callable ``run(scene) -> ((boxes, conf, keep), stage_times)``;
``scene`` is a ``SceneJob`` with the JPEG paths and the scene's calibrated
thresholds. Stages: decode (cv2 JPEG decode of every polarisation used),
screen (land mask, scores, threshold comparison), detector (window crops and
detector passes), merge (ownership merge and land post-filter).

Exact implementation measures of ANALYSIS_RULE_v2.md sections 8.8-8.9 [A1],
applied to every row that uses the step (identical outputs): VV and VH are
decoded in two concurrent threads; the land mask uses banded block means and
the banded 7 x 7 median (4 threads); with S-CFAR the mask runs in its own
thread next to 10 CFAR strip threads on 1,600-row strips. Always-kept units
(S-CFAR score +inf) pass every threshold, so their windows are cropped and
run through the detector and their cost is part of the timed detector stage.

Rows:
  official     row 1: 800 px cores, no margin, no screen, no post-filter
  exhaustive   row 2: all units, 896 px windows, ownership merge
  exhaustive_pf row 3: row 2 + land post-filter (land mask counted as screen)
  sea          row 4: S-SEA, group-wise thresholds
  cls          rows 5, 5b: S-CLS, group-wise thresholds
  det          rows 6, 6b: S-DET, group-wise thresholds
  cfar_nominal row 7: S-CFAR >= Phi^{-1}(1 - Pfa), no calibration
  cfar         rows 8, 9, 9b: S-CFAR-P2, thresholds per group (equal for marginal)
  cfar_9v      row 9v [A1]: S-CFAR-P2 on VV with its own VV-only mask (variant from
               ``seamask.row9v_variant``), groups and AK flags; decodes VV only (secondary row)
  oracle       row 10: keeps the ship-bearing units (needs labels; timing only)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import rule, screens
from .lsssdd import load_planes
from .seamask import coastal, land_fraction, land_mask_from_planes, row9v_variant
from .timing import Stopwatch
from .windows import crop, land_post_filter, ownership_merge, unit_windows


@dataclass
class SceneJob:
    scene: int
    vv_path: Path
    vh_path: Optional[Path] = None
    t_open: float = -np.inf  # calibrated threshold, open sea
    t_coastal: float = -np.inf  # calibrated threshold, coastal
    oracle_keep: Optional[np.ndarray] = None  # (n_rows, n_cols) bool, row 10 only
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:  # used as the scene key in timing summaries
        return f"{self.scene:02d}"

    __hash__ = object.__hash__


def make_pipeline(kind: str, detect: Callable, geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                  margin: int = rule.WINDOW_MARGIN, variant: str = "V1", vv_only: bool = False,
                  pol: str = "max", pfa: float = rule.NOMINAL_PFA_TABLE, predict_logits: Optional[Callable] = None,
                  cls_size: int = 800, det_factor: int = 2, sync: Optional[Callable] = None,
                  cfar_workers: int = rule.CFAR_WORKERS, strip_rows: int = rule.CFAR_STRIP_ROWS,
                  concurrent_decode: bool = True, mask_workers: int = rule.LANDMASK_MEDIAN_WORKERS,
                  bm_workers: int = rule.LANDMASK_BLOCK_MEAN_WORKERS) -> Callable:
    """Build a timed pipeline for one Table I row (see module docstring).

    vv_only: contingent C1 (every mask and CFAR step uses VV). The worker, strip and decode
    arguments exist for the identity tests and the benchmark; the timed session uses the
    defaults (section 8.9 [A1])."""
    kinds = {"official", "exhaustive", "exhaustive_pf", "sea", "cls", "det", "cfar_nominal", "cfar", "cfar_9v", "oracle"}
    if kind not in kinds:
        raise ValueError(kind)
    needs_vh = (kind == "cls") or (not vv_only and kind not in ("official", "exhaustive", "cfar_9v"))
    post_filter = kind not in ("official", "exhaustive")
    win_margin = 0 if kind == "official" else margin
    cfar_variant = row9v_variant(variant) if kind == "cfar_9v" else variant

    def run(job: SceneJob):
        sw = Stopwatch(sync)
        with sw.stage("decode"):
            vv, vh = load_planes(job.vv_path, job.vh_path if needs_vh else None, geom, concurrent=concurrent_decode)
        L = None
        with sw.stage("screen"):
            if kind in ("cfar", "cfar_nominal", "cfar_9v"):
                vv_mode = vv_only or vh is None or kind == "cfar_9v"
                sc, lm = screens.cfar_and_mask(vv, vh, cfar_variant, geom, vv_mode, ("vv",) if vv_mode else (pol,),
                                               cfar_workers, strip_rows, mask_workers=mask_workers,
                                               bm_workers=bm_workers)
                s = next(iter(sc.values()))
            elif post_filter:
                lm = land_mask_from_planes(vv, None if vv_only else vh, variant, vv_only=vv_only or vh is None,
                                           block=geom.block, bm_workers=bm_workers, median_workers=mask_workers)
            if post_filter:
                L = lm.L
                t_by_group = np.array([job.t_open, job.t_coastal])[coastal(land_fraction(L, geom))]
            if kind in ("cfar", "cfar_9v"):
                keep = s >= t_by_group  # AK units (+inf) are kept at every threshold
            elif kind == "cfar_nominal":
                keep = s >= screens.nominal_threshold(pfa)
            elif kind in ("official", "exhaustive", "exhaustive_pf"):
                keep = np.ones((geom.n_rows, geom.n_cols), dtype=bool)
            elif kind == "oracle":
                keep = np.asarray(job.oracle_keep, dtype=bool)
            elif kind == "sea":
                keep = screens.sea_scores(L, geom) >= t_by_group
            elif kind == "cls":
                keep = screens.classifier_scores(vv, vh, predict_logits, geom, cls_size) >= t_by_group
            else:  # det
                keep = screens.detector_pass_scores(vv, detect, geom, det_factor, margin) >= t_by_group
        with sw.stage("detector"):
            wins = unit_windows(keep, geom, win_margin)
            crops = [crop(vv, w) for w in wins]
            per_window = list(detect(crops)) if crops else []
        with sw.stage("merge"):
            boxes, conf, _ = ownership_merge(wins, per_window)
            if post_filter:
                boxes, conf = land_post_filter(boxes, conf, L, geom.block)
        return (boxes, conf, keep), sw.result()

    run.kind = kind  # type: ignore[attr-defined]
    return run
