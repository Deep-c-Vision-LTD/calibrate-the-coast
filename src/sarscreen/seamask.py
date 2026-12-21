"""Image-derived land / sea mask, no-data mask, exclusion mask, groups and
always-kept (AK) cells.

Implements ANALYSIS_RULE_v2.md section 3 exactly; parameters come from
``sarscreen.rule``. No external data (the LS-SSDD JPEGs carry no
georeferencing, so no coastline database can be used).

Amendment 1 [A1]:
* Sea and visible blocks of a cell: n_sea = blocks not in L union N,
  n_vis = blocks not in E. A cell is always kept (AK) if n_sea > 0 and
  n_vis < n_sea / 2; a no-sea cell has n_sea = 0; every other cell is
  scorable (``sea_visible_counts``, ``always_keep``, ``cell_classes``).
* Exact faster implementation: block means in row bands and the 7 x 7
  median in row bands with a 3-row halo, in threads (``workers`` > 1).
  ``scipy.ndimage.median_filter`` with mode ``nearest`` then acts only at
  the true scene borders, so the output equals the single call
  (tests/test_seamask.py checks it).

Implementation notes (choices the rule leaves to the library it names,
``scipy.ndimage``; none of them changes a frozen number):
* Morphology uses scipy.ndimage defaults (border_value = 0) for the 3 x 3
  opening, the 3 x 3 dilation of the exclusion mask and the 5 x 5 erosion of
  the ship-on-land check.
* Otsu: a 256-bin histogram on [0, 255] (bin i = [e_i, e_{i+1}), last bin
  closed), class statistics from bin centres. T is the upper edge of the last
  bin of the lower class; a block is in C when its bin index is above that
  bin (identical to A_m > T except for values exactly on an edge).
* Cohen's kappa is NaN when expected agreement is 1 (one constant label);
  variant selection treats NaN as the worst kappa.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage

from . import rule

# ------------------------------------------------------------------ block means


def block_means(plane: np.ndarray, block: int = rule.BLOCK_PX, strip_rows: int = 2000, workers: int = 1) -> np.ndarray:
    """Exact block x block means of a uint8 (or float) plane, as float64.

    Row strips are independent (each block lies in one strip), so workers > 1 processes the
    strips in a thread pool with identical output [A1]; with workers > 1 the strips are 800 rows."""
    H, W = plane.shape
    if H % block or W % block:
        raise ValueError("plane size must be a multiple of the block size")
    if workers > 1:
        strip_rows = min(strip_rows, 800)
    strip_rows = max(block, strip_rows - strip_rows % block)
    out = np.empty((H // block, W // block), dtype=np.float64)

    def job(r0: int) -> None:
        r1 = min(H, r0 + strip_rows)
        sub = plane[r0:r1]
        acc = np.uint32 if sub.dtype == np.uint8 else np.float64
        s = sub.reshape((r1 - r0) // block, block, W // block, block).sum(axis=(1, 3), dtype=acc)
        out[r0 // block : r1 // block] = s / float(block * block)

    starts = range(0, H, strip_rows)
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(job, starts))
    else:
        for r0 in starts:
            job(r0)
    return out


def median_filter_banded(A: np.ndarray, size: int = rule.LANDMASK_MEDIAN_SIZE,
                         workers: int = rule.LANDMASK_MEDIAN_WORKERS) -> np.ndarray:
    """``scipy.ndimage.median_filter(A, size, mode="nearest")`` computed in row bands [A1].

    Each band carries a halo of size // 2 rows (3 for the frozen 7 x 7 median) from its
    neighbours, so mode "nearest" acts only at the true top and bottom borders and the result
    equals the single call exactly. workers <= 1 is the single call."""
    A = np.asarray(A)
    if workers <= 1 or A.shape[0] < 2:
        return ndimage.median_filter(A, size=size, mode="nearest")
    h = size // 2
    H = A.shape[0]
    step = max(1, -(-H // workers))
    out = np.empty_like(A)

    def band(r0: int) -> None:
        r1 = min(H, r0 + step)
        a0, a1 = max(0, r0 - h), min(H, r1 + h)
        m = ndimage.median_filter(A[a0:a1], size=size, mode="nearest")
        out[r0:r1] = m[r0 - a0 : r1 - a0]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(band, range(0, H, step)))
    return out


def nodata_blocks(vv_bm: np.ndarray, vh_bm: Optional[np.ndarray]) -> np.ndarray:
    """N: block mean < 1.0 in VV and in VH (VV only under contingent C1)."""
    n = vv_bm < rule.NODATA_MEAN_MAX
    if vh_bm is not None:
        n &= vh_bm < rule.NODATA_MEAN_MAX
    return n


# ------------------------------------------------------------------ Otsu


@dataclass
class OtsuResult:
    threshold: float  # T (upper edge of the last lower-class bin)
    eta: float  # between-class variance at T / total variance
    k: int  # last bin index of the lower class (-1 if undefined)
    edges: np.ndarray = field(repr=False)


def otsu_edges(bins: int = rule.LANDMASK_OTSU_BINS) -> np.ndarray:
    return np.linspace(0.0, 255.0, bins + 1)


def bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def otsu(values: np.ndarray, bins: int = rule.LANDMASK_OTSU_BINS) -> OtsuResult:
    edges = otsu_edges(bins)
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return OtsuResult(np.inf, 0.0, -1, edges)
    h = np.bincount(bin_index(v, edges), minlength=bins).astype(np.float64)
    p = h / h.sum()
    c = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * c)
    mu_t = mu[-1]
    var_t = float(np.sum(p * (c - mu_t) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega))
    valid = (omega > 0) & (omega < 1)
    if not valid.any() or var_t <= 0:
        return OtsuResult(np.inf, 0.0, -1, edges)
    sb = np.where(valid, sb, -np.inf)
    k = int(np.argmax(sb))
    return OtsuResult(float(edges[k + 1]), float(sb[k] / var_t), k, edges)


# ------------------------------------------------------------------ land mask


@dataclass
class LandMask:
    variant: str
    L: np.ndarray  # land blocks (bool, block grid)
    N: np.ndarray  # no-data blocks
    threshold: float
    eta: float
    guard_passed: bool
    A_m: np.ndarray = field(repr=False)

    @property
    def has_land(self) -> bool:
        return bool(self.L.any())


def land_mask(
    vv_bm: np.ndarray,
    vh_bm: Optional[np.ndarray],
    variant: str = "V1",
    vv_only: bool = False,
    workers: int = 1,
) -> LandMask:
    """Land mask L on the block grid for one variant of section 3.

    vv_bm, vh_bm: 16 x 16 block means of the VV and VH planes.
    vv_only: contingent C1 (VV/VH misaligned), and the mask of row 9v [A1]: A uses VV
    only, N uses VV only, and V2 is unavailable.
    workers: threads of the banded median (identical output) [A1].
    """
    source, eta_guard, min_size = rule.LANDMASK_VARIANTS[variant]
    if vv_only:
        if source == "vh":
            raise ValueError("variant V2 is unavailable under contingent C1 (VV only)")
        vh_bm = None
    if source == "vh":
        if vh_bm is None:
            raise ValueError("variant V2 needs the VH plane")
        A = vh_bm.astype(np.float64)
    elif vh_bm is None:
        A = vv_bm.astype(np.float64)
    else:
        A = 0.5 * (vv_bm + vh_bm)
    N = nodata_blocks(vv_bm, vh_bm)
    A_m = median_filter_banded(A, rule.LANDMASK_MEDIAN_SIZE, workers)
    ot = otsu(A_m[~N])
    guard_passed = ot.k >= 0 and (eta_guard is None or ot.eta >= eta_guard)
    if not guard_passed:
        L = np.zeros_like(N)
    else:
        C = (bin_index(A_m, ot.edges) > ot.k) & ~N
        C = ndimage.binary_opening(C, structure=np.ones((rule.LANDMASK_OPEN_SIZE,) * 2, dtype=bool))
        L = remove_small_components(C, min_size)
    return LandMask(variant, L, N, ot.threshold, ot.eta, bool(guard_passed), A_m)


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop 8-connected components with fewer than min_size pixels. No hole filling."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def land_mask_from_planes(vv: np.ndarray, vh: Optional[np.ndarray], variant: str = "V1", vv_only: bool = False,
                          block: int = rule.BLOCK_PX, bm_workers: int = 1, median_workers: int = 1) -> LandMask:
    """Block means and land mask from the decoded planes. With bm_workers > 1 and median_workers > 1
    this is the banded, threaded implementation of section 3 [A1]; the output does not depend on them."""
    use_vh = None if vv_only else vh
    vv_bm = block_means(vv, block, workers=bm_workers)
    vh_bm = block_means(use_vh, block, workers=bm_workers) if use_vh is not None else None
    return land_mask(vv_bm, vh_bm, variant, vv_only=use_vh is None, workers=median_workers)


def row9v_variant(variant: str) -> str:
    """Land-mask variant of row 9v [A1]: the day-1 variant if it is V1 or V3, otherwise V1."""
    return variant if variant in ("V1", "V3") else "V1"


def exclusion_blocks(L: np.ndarray, N: np.ndarray) -> np.ndarray:
    """E = (L union N) dilated by a 3 x 3 square, on the block grid (unchanged by Amendment 1)."""
    return ndimage.binary_dilation(L | N, structure=np.ones((rule.EXCLUSION_DILATE_SIZE,) * 2, dtype=bool))


# ------------------------------------------------------------------ always-kept cells [A1]


def _cell_sums(mask_blocks: np.ndarray, geom: rule.Geometry, cell: Optional[int]) -> np.ndarray:
    cell = geom.unit if cell is None else cell
    if geom.H % cell or geom.W % cell or cell % geom.block:
        raise ValueError("cell size must divide the scene and be a multiple of the block size")
    f = cell // geom.block
    return mask_blocks.reshape(geom.H // cell, f, geom.W // cell, f).sum(axis=(1, 3))


def sea_visible_counts(L: np.ndarray, N: np.ndarray, E: Optional[np.ndarray] = None,
                       geom: rule.Geometry = rule.DEFAULT_GEOMETRY, cell: Optional[int] = None):
    """(n_sea, n_vis) per cell: blocks not in L union N, and blocks not in E (section 3 [A1])."""
    if E is None:
        E = exclusion_blocks(L, N)
    return _cell_sums(~(L | N), geom, cell), _cell_sums(~E, geom, cell)


def always_keep(n_sea: np.ndarray, n_vis: np.ndarray) -> np.ndarray:
    """AK iff n_sea > 0 and n_vis < n_sea / 2 (the screen sees less than half of the cell's sea)."""
    n_sea = np.asarray(n_sea)
    return (n_sea > 0) & (np.asarray(n_vis) < rule.AK_VISIBLE_FRACTION * n_sea)


def cell_classes(L: np.ndarray, N: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                 cell: Optional[int] = None) -> dict:
    """Per-cell AK and no-sea flags and the counts behind them (section 3 [A1])."""
    E = exclusion_blocks(L, N)
    n_sea, n_vis = sea_visible_counts(L, N, E, geom, cell)
    ak = always_keep(n_sea, n_vis)
    return {"ak": ak, "no_sea": n_sea == 0, "n_sea": n_sea, "n_vis": n_vis, "E": E}


def expand_blocks(mask_blocks: np.ndarray, block: int = rule.BLOCK_PX) -> np.ndarray:
    """Block-grid mask to pixels (only for small scenes and tests)."""
    return np.repeat(np.repeat(mask_blocks, block, axis=0), block, axis=1)


def land_fraction(L: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY, cell: Optional[int] = None) -> np.ndarray:
    """f_land per cell = land blocks in the cell / blocks per cell (unit by default)."""
    cell = geom.unit if cell is None else cell
    bpc = cell // geom.block
    br, bc = L.shape
    s = L.reshape(br // bpc, bpc, bc // bpc, bpc).sum(axis=(1, 3))
    return s / float(bpc * bpc)


def coastal(f_land: np.ndarray) -> np.ndarray:
    """Primary group rule: coastal iff f_land >= 0.01 (1 = coastal, 0 = open sea)."""
    return (np.asarray(f_land) >= rule.COASTAL_LAND_FRACTION).astype(np.int8)


# ------------------------------------------------------------------ variant selection (C2)


def ship_on_land_share(L: np.ndarray, cx: np.ndarray, cy: np.ndarray, block: int = rule.BLOCK_PX) -> float:
    """Share of ship centres in L eroded by a 5 x 5 square (criterion (i))."""
    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    if cx.size == 0:
        return 0.0
    Le = ndimage.binary_erosion(L, structure=np.ones((rule.SHIP_ON_LAND_ERODE_SIZE,) * 2, dtype=bool))
    bi = np.clip(np.floor(cy / block).astype(int), 0, L.shape[0] - 1)
    bj = np.clip(np.floor(cx / block).astype(int), 0, L.shape[1] - 1)
    return float(np.mean(Le[bi, bj]))


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).astype(bool).ravel()
    b = np.asarray(b).astype(bool).ravel()
    if a.size == 0:
        return float("nan")
    po = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return float("nan")
    return float((po - pe) / (1 - pe))


def lists_usable(inshore: set, offshore: set) -> bool:
    """G0 item 8: the official lists are usable iff disjoint and >= 100 sub-images in total."""
    return not (inshore & offshore) and len(inshore | offshore) >= rule.LISTS_MIN_SIZE


def select_variant(stats_by_variant: dict, usable_lists: bool) -> tuple[str, str]:
    """Mechanical variant choice of section 3 (contingent C2).

    stats_by_variant: {"V1": {"available": bool, "ship_on_land": float,
    "kappa": float or None}, ...}. Returns (variant, reason).
    """
    order = ["V1", "V2", "V3"]
    avail = [v for v in order if stats_by_variant.get(v, {}).get("available", False)]
    if not avail:
        raise ValueError("no land-mask variant available")
    sol = {v: float(stats_by_variant[v]["ship_on_land"]) for v in avail}
    admissible = [v for v in avail if sol[v] <= rule.SHIP_ON_LAND_MAX_SHARE]

    def smallest_sol() -> str:
        m = min(sol.values())
        return [v for v in avail if sol[v] == m][0]

    if not usable_lists:
        if "V1" in admissible:
            return "V1", "lists unusable; V1 admissible"
        return smallest_sol(), "lists unusable; V1 not admissible; smallest ship-on-land share"
    if not admissible:
        return smallest_sol(), "no admissible variant; smallest ship-on-land share"

    def kap(v: str) -> float:
        k = stats_by_variant[v].get("kappa")
        return -np.inf if k is None or not np.isfinite(k) else float(k)

    kmax = max(kap(v) for v in admissible)
    cands = [v for v in admissible if kap(v) >= kmax - rule.KAPPA_TIE]
    return cands[0], f"admissible {admissible}; largest kappa (ties within {rule.KAPPA_TIE} to lower number)"
