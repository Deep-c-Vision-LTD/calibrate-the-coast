"""Detector windows, ownership merge, land post-filter and the packing ablation.

ANALYSIS_RULE.md section 7: each kept unit gives one window, its 800 px core
plus a margin m (48 px, or 96 px under contingent C3) on every side, cut from
the decoded VV scene with zero padding outside the scene. A detection is kept
only by the window whose core contains its box centre (half-open intervals,
so every point of the scene belongs to exactly one core and the merge cannot
produce duplicates). No cross-window NMS.

Section 11 (exploratory): greedy cover of kept cells by 800 px cores on a
200 px lattice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from . import rule
from .lsssdd import crop_padded


@dataclass(frozen=True)
class Window:
    """A detector window: core [cy0, cy0 + core) x [cx0, cx0 + core), margin m."""

    cy0: int
    cx0: int
    core: int
    margin: int

    @property
    def y0(self) -> int:
        return self.cy0 - self.margin

    @property
    def x0(self) -> int:
        return self.cx0 - self.margin

    @property
    def size(self) -> int:
        return self.core + 2 * self.margin


def unit_windows(keep: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY, margin: int = rule.WINDOW_MARGIN) -> list[Window]:
    """One window per kept unit; keep is the (n_rows, n_cols) boolean grid. Row-major order."""
    keep = np.asarray(keep, dtype=bool).reshape(geom.n_rows, geom.n_cols)
    return [Window(i * geom.unit, j * geom.unit, geom.unit, margin) for i, j in zip(*np.nonzero(keep))]


def crop(plane: np.ndarray, w: Window) -> np.ndarray:
    return crop_padded(plane, w.y0, w.x0, w.size, w.size)


def to_scene(boxes_win: np.ndarray, w: Window) -> np.ndarray:
    b = np.asarray(boxes_win, dtype=np.float64).reshape(-1, 4)
    return b + np.array([w.x0, w.y0, w.x0, w.y0], dtype=np.float64)


def in_core(boxes_scene: np.ndarray, w: Window) -> np.ndarray:
    b = np.asarray(boxes_scene, dtype=np.float64).reshape(-1, 4)
    cx, cy = 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])
    return (cx >= w.cx0) & (cx < w.cx0 + w.core) & (cy >= w.cy0) & (cy < w.cy0 + w.core)


def ownership_merge(windows: Sequence[Window], per_window: Sequence[tuple[np.ndarray, np.ndarray]]):
    """Merge per-window detections (boxes in window pixels, conf) into scene coordinates.

    Returns (boxes (N, 4), conf (N,), window index (N,))."""
    bs, cs, ws = [], [], []
    for wi, (w, (boxes, conf)) in enumerate(zip(windows, per_window)):
        sb = to_scene(boxes, w)
        m = in_core(sb, w)
        bs.append(sb[m])
        cs.append(np.asarray(conf, dtype=np.float64).ravel()[m])
        ws.append(np.full(int(m.sum()), wi))
    if not bs:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    return np.concatenate(bs), np.concatenate(cs), np.concatenate(ws)


def land_post_filter(boxes: np.ndarray, conf: np.ndarray, land_blocks: np.ndarray, block: int = rule.BLOCK_PX):
    """Remove detections whose centre lies in a land block of L (rows 3-10)."""
    from .evaluate import on_land

    m = ~on_land(boxes, land_blocks, block)
    return np.asarray(boxes)[m], np.asarray(conf)[m]


def margin_for(ship_boxes_train: np.ndarray) -> int:
    """Contingent C3: m = 96 if more than 1% of the ships of scenes 1-10 have max(w, h) / 2 > 48 px."""
    b = np.asarray(ship_boxes_train, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return rule.WINDOW_MARGIN
    half = 0.5 * np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    return rule.WINDOW_MARGIN_WIDE if np.mean(half > rule.WINDOW_MARGIN) > rule.C3_SHIP_SHARE else rule.WINDOW_MARGIN


# ------------------------------------------------------------------ packing ablation (exploratory)


def official_windows_for_cells(kept_cells: np.ndarray, cell: int, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> int:
    """(i) number of official-grid windows containing any kept cell."""
    k = np.asarray(kept_cells, dtype=bool)
    f = geom.unit // cell
    return int(k.reshape(geom.n_rows, f, geom.n_cols, f).any(axis=(1, 3)).sum())


def greedy_cover(kept_cells: np.ndarray, cell: int, geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                 lattice: int = 200, core: Optional[int] = None) -> list[tuple[int, int]]:
    """(ii) greedy cover by core x core windows with top-left corners on a lattice.

    A window covers the kept cells lying fully inside its core. Each step picks
    the window covering the most uncovered kept cells, ties by lowest index
    (row-major over lattice positions). Returns the list of (y0, x0) corners.
    Kept cells that no window can cover (impossible when core is a multiple of
    the cell size and of the lattice step) raise an error."""
    core = geom.unit if core is None else core
    K = np.asarray(kept_cells, dtype=bool).copy()
    nr, nc = K.shape
    ys = np.arange(0, geom.H - core + 1, lattice)
    xs = np.arange(0, geom.W - core + 1, lattice)
    # cell index ranges fully inside each window
    r_lo = -(-ys // cell)
    r_hi = (ys + core) // cell  # exclusive
    c_lo = -(-xs // cell)
    c_hi = (xs + core) // cell
    chosen = []
    while K.any():
        P = np.zeros((nr + 1, nc + 1), dtype=np.int64)
        P[1:, 1:] = K.cumsum(0).cumsum(1)
        cnt = (P[r_hi][:, c_hi] - P[r_lo][:, c_hi] - P[r_hi][:, c_lo] + P[r_lo][:, c_lo])
        best = int(np.argmax(cnt))
        a, b = divmod(best, xs.size)
        if cnt[a, b] == 0:
            raise ValueError("kept cells that no window can cover")
        chosen.append((int(ys[a]), int(xs[b])))
        K[r_lo[a] : r_hi[a], c_lo[b] : c_hi[b]] = False
    return chosen
