"""Land masks, official land, groups and the C-X3 contingent of the xView3 analysis (rule version 4.0).

Implements ANALYSIS_RULE_v4.md section 3 (grey values, land-mask variants V1 to V3 with the no-data
blocks N, land fraction, official land indicator, groups by rule B and rule A, contingent C2-X),
section 11 secondary analysis 13 (ships of T far from official land) and section 14, contingent C-X3
(trigger, alignment test, contour fallback), with the gap choices of AMENDMENT_2.md section 6 (G3
grey mapping, G4 undefined kappa, G5 official land, G6 C-X3, G29 raster-type convention, G30 rule B
edge cases, G31 C2-X with C-X3 scenes, G38 contour grouping) and the changes of Amendment 3 (marked
[A3] in the rule). Constants come from ``rule_v3`` (numbers unchanged since version 3.0) and
``rule_v4`` (numbers added by version 4.0). A bathymetry or VV raster for which the reader gives no
EPSG code is not "a CRS other than the VV raster's": ``bathy_status`` stops with ``CrsUndecided``
instead of sending the scene to C-X3 for reason "crs".

Pure functions on arrays and the data classes of ``xtypes``: no file access. The planes are read
and reduced to block sums and validity counts by ``xview3`` (G-A); this module starts from those
block arrays, so the padded grid of section 1 is explicit here: every block array has the shape
(H' / 16, W' / 16) of the padded scene and padding blocks hold no valid pixel (they are in N and
get the grey value 0). Cell arrays have the shape (R, C) = (H' / unit, W' / unit) and index
[r - 1, c - 1]; group codes are ``rule_v3.GROUP_OPEN`` (0) and ``rule_v3.GROUP_COASTAL`` (1) as int8.

Validity (section 3, [A3]) comes from ``xview3.make_valid``: a pixel whose stored VV and VH values are
both at or below -49.9 dB is invalid (VV alone under contingent C1), so the block counts, N and the
grey values that reach this module already follow the floor rule.

Land mask of version 4.0 (``land_mask_v4``, section 3 steps 2 to 6): every block of N takes the grey
value of its nearest block not in N (``nearest_valid_index``: one Euclidean distance transform on the
full padded block grid, computed once per scene and shared by the variants, ties as the installed
scipy returns them), then the 7 x 7 median of the filled grid (``seamask.median_filter_banded``, row
bands with a 3-row halo, identical to the single call), then Otsu on A_m over the blocks not in N
(``otsu_exact``: bin i = [255 i / 256, 255 (i + 1) / 256), the between-class variance of the bin
centres compared exactly in integers, split k with ties to the lowest k, T = 255 (k + 1) / 256,
undefined with fewer than two occupied bins; the version 2.0 ``seamask.otsu`` takes the argmax of a
floating-point variance, which can break an exact tie away from the lowest k). The two classes, the contrast
and C use the strict comparison on the float A_m: upper class A_m > T, lower class A_m <= T (a value
exactly on T counts in the upper class for Otsu's split and eta and in the lower class here; the
version 2.0 bin comparison is no longer used). The scene has land only if Otsu is defined, both
classes are non-empty, the eta guard passes (V1 0.80, V2 0.70, V3 none), the contrast
c = (mu_hi - mu_lo) x 60 / 255 dB is at least Delta = 8.0 dB and the upper-class share cap passes
(100 n_hi <= 85 n_val, integers). Then C = {A_m > T} minus N, 3 x 3 opening, 8-connected components
below the variant's minimum size removed, no hole filling. Under contingent C1 L is empty for every
variant and no fill, median or Otsu is computed. ``LandMaskV4`` records every quantity that G0-X item
8 logs, with the reasons when L is empty.

C2-X (``c2x_select``): the admissibility condition of V2 (``vh_clip0_share``: s_VH = n_45 / n_valid
pooled over the accepted D scenes, V2 inadmissible iff 20 n_45 > n_valid), the choice of V1 under
C1, the fallback over every available variant (ties to the lower variant number) and the kappa tie
band read as within 0.01 of the largest kappa among the admissible variants.

Version 2.0 functions are reused unchanged where they take explicit inputs: the banded median, the
bin edges and bin index of Otsu and the component filter of ``seamask``, ``seamask.land_fraction``, ``seamask.coastal``,
``seamask.ship_on_land_share``, ``seamask.cohen_kappa`` and ``seamask.select_variant``.

Distances: rule B and secondary analysis 13 measure between block centres in block units times
160 m (Euclidean distance transform on the padded block grid); the C-X3 alignment test and the
contour fallback measure in VV pixels times 10 m (the nominal pixel size of section 1, checked to 1%
by G0-X item 5). Contour vertices are (row, col) in scene pixel index space, the order of the
official metric code (the same index space as the label positions, section 2.1); a vertex (row, col)
sits at the continuous position (x, y) = (col + 0.5, row + 0.5) of section 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import geotiff, rule_v3, rule_v4, seamask
from .xtypes import AlignmentResult, BathyRaster, GroupResult, SceneGeometry

__all__ = [
    "variant_source", "grey_values", "nearest_valid_index", "otsu_exact", "OtsuExact", "land_mask_v4", "LandMaskV4",
    "EMPTY_REASONS",
    "land_fraction", "groups_rule_a", "bathy_status",
    "CrsUndecided", "PACKAGE_READER",
    "official_land_blocks", "official_land_fraction", "groups_rule_b", "boundary_blocks",
    "contour_vertices_xy", "contour_alignment", "cx3_status", "groups_contour", "scene_groups",
    "sea_scores", "ship_on_land", "c2x_kappa", "c2x_select", "vh_clip0_share",
    "far_from_official_land", "item13_scene", "item13_report",
]

# rows of block centres processed at once in official_land_blocks (bounded memory on full scenes)
_BAND_BLOCK_ROWS = 512

# the reader whose EPSG mapping a CrsUndecided stop asks to check (``TiffInfo.epsg`` and
# ``TiffInfo.epsg_source`` come from ``geotiff._epsg_from_keys``); a reader approved under C-X1 is
# named by the caller through the ``reader`` argument of ``bathy_status``
PACKAGE_READER = "sarscreen.geotiff.parse_tiff (the package reader)"


class CrsUndecided(ValueError):
    """Stop (G0-X item 7, contingent C-X3; an implementation check in the sense of AMENDMENT_2.md G28):
    the reader gave no EPSG code for the bathymetry raster or for the VV raster, so whether
    ``bathymetry.tif`` "has a CRS other than the VV raster's" cannot be decided. An unknown code is not
    a different CRS: sending the scene to C-X3 for reason "crs" would silently replace rule B by the
    contour grouping and drop f_off and row 4o for it. The message names the reader, the EPSG code and
    ``epsg_source`` of both rasters and the GeoKeys that were seen."""


# ------------------------------------------------------------------ shape checks


def _check_geometry(geom: SceneGeometry) -> None:
    """Section 1: the block is 16 px in every analysis (N uses 128 of 256 pixels)."""
    if geom.block != rule_v3.BLOCK_PX:
        raise ValueError(f"block size {geom.block} px; rule section 1 fixes {rule_v3.BLOCK_PX} px")
    if geom.unit % geom.block:
        raise ValueError("cell size must be a multiple of the block size")


def _blocks(name: str, arr, geom: SceneGeometry, dtype=None) -> np.ndarray:
    a = np.asarray(arr) if dtype is None else np.asarray(arr, dtype=dtype)
    want = (geom.block_rows, geom.block_cols)
    if a.shape != want:
        raise ValueError(f"{name} has shape {a.shape}; the padded block grid of the scene is {want}")
    return a


def _cells(name: str, arr, geom: SceneGeometry, dtype=None) -> np.ndarray:
    a = np.asarray(arr) if dtype is None else np.asarray(arr, dtype=dtype)
    want = (geom.R, geom.C)
    if a.shape != want:
        raise ValueError(f"{name} has shape {a.shape}; the cell grid of the scene is {want}")
    return a


def _check_finite_gt(gt, name: str) -> None:
    if len(gt) != 6 or not all(math.isfinite(float(v)) for v in gt):
        raise ValueError(f"the {name} geotransform must hold six finite values; got {gt!r}")


def _north_up(gt) -> bool:
    """No rotation or shear terms: map x depends on the column only, map y on the row only."""
    return float(gt[2]) == 0.0 and float(gt[4]) == 0.0


def _exact_axis(o_v: float, s_v: float, o_b: float, s_b: float, positions: Sequence[int]) -> List[Fraction]:
    """Exact bathymetry pixel-corner coordinate along one axis of north-up rasters: for VV positions p,
    (o_v + p s_v - o_b) / s_b with the float geotransform values taken exactly (rational arithmetic).
    Floating point can land a hair below an integer when a block centre lies exactly on a bathymetry
    pixel border (with 500 m pixels and origins an even number of VV pixels apart, 1 block column in
    25 does), and floor() would then pick the wrong pixel; the rule defines the containing pixel
    exactly (AMD2 G5)."""
    ov, sv, ob, sb = (Fraction(float(v)) for v in (o_v, s_v, o_b, s_b))
    if sb == 0:
        raise ValueError("singular bathymetry geotransform")
    a, b = (ov - ob) / sb, sv / sb
    return [a + int(p) * b for p in positions]


def _vertices(vertices_xy) -> np.ndarray:
    v = np.asarray(vertices_xy, dtype=np.float64)
    if v.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"vertices must be an (n, 2) array of (x, y); got shape {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError("non-finite contour vertex")
    return v


# ------------------------------------------------------------------ grey values and land masks (s3 V1 to V3)


def variant_source(variant: str, vv_only: bool = False) -> Tuple[Tuple[str, ...], Tuple[float, ...]]:
    """Planes and weights of the grey source a of a land-mask variant (section 3, contingent C1).

    V1 and V3: a = mean over the block's valid pixels of (VV + VH) / 2, so (("vv", "vh"), (0.5, 0.5));
    V2: VH only, (("vh",), (1.0,)). Under C1 (vv_only) every mask uses VV only, (("vv",), (1.0,)),
    and V2 is unavailable (ValueError). The weights feed ``xview3.block_sums``; 0.5 VV + 0.5 VH equals
    (VV + VH) / 2 exactly in floating point."""
    if variant not in rule_v3.LANDMASK_VARIANTS:
        raise ValueError(f"unknown land-mask variant {variant!r}; rule section 3 has {rule_v3.VARIANT_ORDER}")
    source = rule_v3.LANDMASK_VARIANTS[variant][0]
    if vv_only:
        if source == "vh":
            raise ValueError("variant V2 is unavailable under contingent C1 (VV only)")
        return ("vv",), (1.0,)
    if source == "vh":
        return ("vh",), (1.0,)
    return ("vv", "vh"), (0.5, 0.5)


def grey_values(sum_a: np.ndarray, valid_count: np.ndarray) -> np.ndarray:
    """Section 3 V1 step 1 (AMD2 G3): grey value A of every block of the padded grid, float64.

    a = sum_a / valid_count is the mean of the source over the block's valid pixels (clipped dB
    values); A = 255 (a + 50) / 60 clipped to [0, 255] and kept as a float (not rounded); A = 0 for a
    block without a valid pixel (padding blocks included). sum_a is
    ``xview3.block_sums(planes, weights, geom)`` with the planes and weights of ``variant_source``;
    valid_count is the per-block count of valid pixels (``ValidityGrid.valid_count``)."""
    s = np.asarray(sum_a, dtype=np.float64)
    n = np.asarray(valid_count)
    if s.shape != n.shape or s.ndim != 2:
        raise ValueError(f"sum_a {s.shape} and valid_count {n.shape} must be equal 2-D block arrays")
    if np.any(n < 0):
        raise ValueError("negative valid-pixel count")
    has = n > 0
    if not np.isfinite(s[has]).all():
        raise ValueError("non-finite block sum: invalid pixels must not enter the grey value (section 3)")
    a = np.zeros(s.shape, dtype=np.float64)
    np.divide(s, n, out=a, where=has)
    A = rule_v3.GREY_MAX * (a - rule_v3.GREY_DB_FLOOR) / rule_v3.GREY_DB_SPAN
    np.clip(A, 0.0, rule_v3.GREY_MAX, out=A)
    A[~has] = rule_v3.GREY_EMPTY_BLOCK
    return A


# Reasons for an empty L (G0-X item 8), in this order; LandMaskV4.empty_reasons holds every one that applies.
EMPTY_REASONS = ("no block outside N", "Otsu undefined", "empty class", "eta guard", "contrast", "cap", "C1",
                 "no component after step 5")


@dataclass
class LandMaskV4:
    """Land mask of one variant and one scene under rule version 4.0 (section 3, steps 2 to 6), with the
    quantities G0-X item 8 logs. Floats are NaN where the step that defines them was not reached."""

    variant: str
    L: np.ndarray  # bool (BR, BC): land blocks
    N: np.ndarray  # bool (BR, BC): no-data blocks (fewer than 128 valid pixels)
    threshold: float  # Otsu T = 255 (k + 1) / 256; inf when Otsu is undefined; NaN when not computed
    otsu_k: int  # Otsu split k (last bin of the lower class); -1 when undefined or not computed
    eta: float  # eta as recorded: 0 when Otsu is undefined or not computed, or when a class is empty
    eta_otsu: float  # between-class / total variance of Otsu's split (0 when undefined or not computed)
    guard_passed: bool  # the variant's eta guard on eta_otsu (V3 has none); False when Otsu is undefined
    mu_lo: float  # mean of A_m over blocks not in N with A_m <= T
    mu_hi: float  # mean of A_m over blocks not in N with A_m > T
    contrast_db: float  # c = (mu_hi - mu_lo) x 60 / 255 dB; NaN unless both classes are non-empty
    contrast_passed: bool  # c >= Delta (rule_v4.LANDMASK_MIN_CONTRAST_DB[variant])
    upper_share: float  # w_hi = n_hi / n_val
    cap_passed: bool  # 100 n_hi <= 85 n_val
    n_hi: int  # blocks not in N with A_m > T (0 when Otsu is not reached)
    n_val: int  # blocks not in N
    filled: int  # blocks of N whose A was filled in step 2 (0 when the fill did not run)
    n_partial: Optional[int]  # blocks of N with 1 to 127 valid pixels (None without valid_count)
    n_land: int  # land blocks of L
    empty_reasons: Tuple[str, ...]  # every reason of EMPTY_REASONS that applies; () when L has land
    c1: bool  # computed under contingent C1
    A_m: Optional[np.ndarray] = field(default=None, repr=False)  # median of the filled grid; None if not computed

    @property
    def has_land(self) -> bool:
        return bool(self.L.any())

    def log_record(self) -> Dict[str, object]:
        """The G0-X item 8 quantities as plain JSON values (non-finite floats as None)."""

        def num(x: float) -> Optional[float]:
            return float(x) if x is not None and math.isfinite(float(x)) else None

        return {"variant": self.variant, "c1": bool(self.c1), "eta": num(self.eta), "eta_otsu": num(self.eta_otsu),
                "otsu_k": int(self.otsu_k), "T": num(self.threshold), "mu_lo": num(self.mu_lo),
                "mu_hi": num(self.mu_hi), "c_db": num(self.contrast_db), "w_hi": num(self.upper_share),
                "n_hi": int(self.n_hi), "n_val": int(self.n_val), "guard_passed": bool(self.guard_passed),
                "contrast_passed": bool(self.contrast_passed), "cap_passed": bool(self.cap_passed),
                "empty_reasons": list(self.empty_reasons), "n_filled": int(self.filled),
                "n_partial": None if self.n_partial is None else int(self.n_partial),
                "n_land": int(self.n_land)}


def nearest_valid_index(N: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Section 3 step 2 [A3]: for every block of the padded grid, the (row, column) of its nearest block
    not in N, by ``scipy.ndimage.distance_transform_edt(N, return_indices=True)`` on the full block grid
    (Euclidean distance between block positions, ties as scipy returns them). A block not in N maps to
    itself. None when N has no block (the fill is the identity). It depends on N only: compute it once
    per scene and pass it to every variant (``land_mask_v4(..., fill_index=...)``); never per row band.
    Every block in N: ValueError (no block to fill from; ``land_mask_v4`` returns L empty before this)."""
    N = np.asarray(N, dtype=bool)
    if N.ndim != 2:
        raise ValueError(f"N must be a 2-D block array; got shape {N.shape}")
    if not N.any():
        return None
    if N.all():
        raise ValueError("every block is in N: no block outside N to fill from (section 3 step 2)")
    _dist, idx = ndimage.distance_transform_edt(N, return_indices=True)
    return idx[0], idx[1]


def _check_fill_index(fill_index, N: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A supplied fill index must be a nearest-valid index of this N: two integer arrays of N's shape that
    map every block to a block not in N and every block not in N to itself."""
    if not isinstance(fill_index, (tuple, list)) or len(fill_index) != 2:
        raise ValueError("fill_index must be the (rows, cols) pair of nearest_valid_index(N)")
    rows, cols = (np.asarray(a) for a in fill_index)
    if rows.shape != N.shape or cols.shape != N.shape or not (np.issubdtype(rows.dtype, np.integer)
                                                             and np.issubdtype(cols.dtype, np.integer)):
        raise ValueError("fill_index must hold two integer arrays of the shape of N")
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= N.shape[0] or cols.max() >= N.shape[1]:
        raise ValueError("fill_index points outside the block grid")
    if N[rows, cols].any():
        raise ValueError("fill_index maps a block to a block of N: it is not nearest_valid_index(N) of this N")
    ii, jj = np.nonzero(~N)
    if not (np.array_equal(rows[ii, jj], ii) and np.array_equal(cols[ii, jj], jj)):
        raise ValueError("fill_index moves a block not in N: it is not nearest_valid_index(N) of this N")
    return rows, cols


@dataclass(frozen=True)
class OtsuExact:
    """Result of ``otsu_exact``: k = -1 when Otsu is undefined (then threshold = inf and eta = 0)."""

    k: int  # split after bin k (lower class: bins 0 to k)
    threshold: float  # T = 255 (k + 1) / 256 (exact in float64)
    eta: float  # eta_exact rounded to the nearest float
    eta_exact: Fraction  # between-class variance at k / total variance of the bin centres, exact


def otsu_exact(values: np.ndarray, bins: int = rule_v3.OTSU_BINS) -> OtsuExact:
    """Section 3 step 3 [A3]: Otsu's split on the float values given (A_m over the blocks not in N).

    Bin i (i = 0, ..., bins - 1) is [255 i / bins, 255 (i + 1) / bins), the last bin closed
    (``seamask.bin_index`` on ``seamask.otsu_edges``). With the integer bin counts h_i, n = sum h_i,
    S = sum i h_i and Q = sum i^2 h_i, and for the split after bin k n_0 = sum_{i <= k} h_i, n_1 = n - n_0
    and S_0 = sum_{i <= k} i h_i, the between-class variance w_0 w_1 (m_1 - m_0)^2 of the bin centres
    255 (i + 1/2) / bins equals (255 / bins)^2 (n_0 S - n S_0)^2 / (n^2 n_0 n_1) and the total variance
    of the bin centres equals (255 / bins)^2 (n Q - S^2) / n^2. The splits are compared exactly as the
    integer fractions (n_0 S - n S_0)^2 / (n_0 n_1) over the k with n_0 > 0 and n_1 > 0, and k is the
    lowest k with the largest value (the rule's tie rule, which a floating-point argmax does not
    guarantee). eta = (n_0 S - n S_0)^2 / (n_0 n_1 (n Q - S^2)) at that k, kept as an exact Fraction.
    Fewer than two occupied bins (n Q - S^2 = 0): undefined (k = -1, threshold inf, eta 0)."""
    edges = seamask.otsu_edges(bins)
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError("Otsu needs at least one finite value")
    h = [int(x) for x in np.bincount(seamask.bin_index(v, edges), minlength=bins)]
    n = sum(h)
    S = sum(i * x for i, x in enumerate(h))
    Q = sum(i * i * x for i, x in enumerate(h))
    var_num = n * Q - S * S
    if sum(1 for x in h if x) < 2 or var_num <= 0:
        return OtsuExact(-1, math.inf, 0.0, Fraction(0))
    best_k, best_num, best_den = -1, -1, 1
    n0 = S0 = 0
    for k in range(bins - 1):
        n0 += h[k]
        S0 += k * h[k]
        n1 = n - n0
        if n0 == 0 or n1 == 0:
            continue
        num = (n0 * S - n * S0) ** 2
        den = n0 * n1
        if best_k < 0 or num * best_den > best_num * den:  # strictly larger: a tie keeps the lower k
            best_k, best_num, best_den = k, num, den
    eta = Fraction(best_num, best_den * var_num)
    return OtsuExact(best_k, 255.0 * (best_k + 1) / bins, float(eta), eta)


def land_mask_v4(A: np.ndarray, N: np.ndarray, variant: str, workers: int = 1,
                 fill_index: Optional[Tuple[np.ndarray, np.ndarray]] = None, *, c1: bool = False,
                 valid_count: Optional[np.ndarray] = None) -> LandMaskV4:
    """Land mask L of one variant on the padded block grid (ANALYSIS_RULE_v4.md section 3, steps 2 to 6).

    A: float grey values of ``grey_values`` for the variant's source ((VV + VH) / 2 for V1 and V3, VH for
    V2; A = 0 for a block without a valid pixel); N: bool no-data blocks (``ValidityGrid.N``).
    workers: threads of the banded median (identical output for every value). fill_index: the result of
    ``nearest_valid_index(N)`` for this N, computed once per scene and shared by the variants (computed
    here when None and N has a block); a pair that is not a nearest-valid index of this N raises
    ValueError. c1: contingent C1 (L empty for every variant, no fill, median or Otsu; V2 is unavailable
    and raises ValueError). valid_count: optional int (BR, BC) valid pixels per block (``ValidityGrid.
    valid_count``), only for the logged number of blocks of N with 1 to 127 valid pixels; it must give
    this N (fewer than 128 valid pixels).

    Steps: no block outside N: L empty (no fill, no Otsu). Fill: A_f = A at the nearest block not in N
    (blocks not in N unchanged). A_m = 7 x 7 median of A_f (mode nearest). Otsu on A_m over the blocks
    not in N; undefined (fewer than two occupied bins): L empty. Classes on the float values: hi =
    (A_m > T) minus N, lo = (A_m <= T) minus N. Land only if both classes are non-empty, the eta guard
    passes on Otsu's eta (V1 0.80, V2 0.70, V3 none), c = (mu_hi - mu_lo) x 60 / 255 >= 8.0 dB and
    100 n_hi <= 85 n_val; then C = hi, 3 x 3 opening, components below 64 (V1, V2) or 256 (V3) blocks
    removed. c and w_hi are computed whenever their classes exist, also when another condition fails
    (logged). eta is recorded as 0 when a class is empty."""
    if variant not in rule_v3.LANDMASK_VARIANTS:
        raise ValueError(f"unknown land-mask variant {variant!r}; rule section 3 has {rule_v3.VARIANT_ORDER}")
    if type(c1) is not bool:
        raise TypeError("c1 must be a bool")
    _source, eta_guard, min_size = rule_v3.LANDMASK_VARIANTS[variant]
    if c1 and _source == "vh":
        raise ValueError("variant V2 is unavailable under contingent C1 (VV only)")
    A = np.asarray(A, dtype=np.float64)
    N = np.array(N, dtype=bool)
    if A.ndim != 2 or A.shape != N.shape:
        raise ValueError(f"A {A.shape} and N {N.shape} must be equal 2-D block arrays")
    if not np.isfinite(A).all():
        raise ValueError("grey values must be finite (A = 0 for blocks without a valid pixel)")
    n_partial = None
    if valid_count is not None:
        vc = np.asarray(valid_count)
        if vc.shape != N.shape:
            raise ValueError(f"valid_count {vc.shape} and N {N.shape} must be equal block arrays")
        if not np.array_equal(vc < rule_v3.NODATA_BLOCK_MIN_VALID, N):
            raise ValueError("valid_count does not give this N (fewer than 128 valid pixels)")
        n_partial = int(np.count_nonzero(N & (vc >= 1)))
    n_val = int(np.count_nonzero(~N))
    nan = float("nan")

    def result(reasons, **kw) -> LandMaskV4:
        base = dict(variant=variant, L=np.zeros(N.shape, dtype=bool), N=N, threshold=nan, otsu_k=-1, eta=0.0, eta_otsu=0.0,
                    guard_passed=False, mu_lo=nan, mu_hi=nan, contrast_db=nan, contrast_passed=False,
                    upper_share=nan, cap_passed=False, n_hi=0, n_val=n_val, filled=0, n_partial=n_partial,
                    n_land=0, empty_reasons=tuple(r for r in EMPTY_REASONS if r in reasons), c1=c1, A_m=None)
        base.update(kw)
        return LandMaskV4(**base)

    if c1:  # contingent C1 [A3]: L empty for every variant; no fill, median or Otsu
        return result({"C1"} | ({"no block outside N"} if n_val == 0 else set()))
    if n_val == 0:  # step 2: a scene with no block outside N has L empty (no fill and no Otsu)
        return result({"no block outside N"})
    if fill_index is None:
        idx = nearest_valid_index(N)
    else:
        idx = _check_fill_index(fill_index, N)
    A_f = A if idx is None else A[idx[0], idx[1]]
    filled = int(np.count_nonzero(N)) if idx is not None else 0
    A_m = seamask.median_filter_banded(A_f, rule_v3.LANDMASK_MEDIAN_SIZE, workers)
    ot = otsu_exact(A_m[~N], rule_v3.OTSU_BINS)
    if ot.k < 0:  # step 3: fewer than two occupied bins, Otsu undefined: eta 0, L empty
        return result({"Otsu undefined"}, filled=filled, A_m=A_m, threshold=float(ot.threshold))
    T = float(ot.threshold)
    hi = (A_m > T) & ~N
    lo = (A_m <= T) & ~N
    n_hi, n_lo = int(np.count_nonzero(hi)), int(np.count_nonzero(lo))
    # the guard compares the exact eta with the decimal guard of the rule (0.80, 0.70)
    guard_passed = eta_guard is None or ot.eta_exact >= Fraction(repr(eta_guard))
    classes = n_hi > 0 and n_lo > 0
    mu_lo = float(np.mean(A_m[lo])) if n_lo else nan
    mu_hi = float(np.mean(A_m[hi])) if n_hi else nan
    if classes:
        c = (mu_hi - mu_lo) * rule_v3.GREY_DB_SPAN / rule_v3.GREY_MAX
        contrast_passed = bool(c >= rule_v4.LANDMASK_MIN_CONTRAST_DB[variant])
    else:
        c, contrast_passed = nan, False
    num, den = rule_v4.LANDMASK_UPPER_SHARE_CAP
    cap_passed = den * n_hi <= num * n_val
    reasons = set()
    if not classes:
        reasons.add("empty class")
    if not guard_passed:
        reasons.add("eta guard")
    if classes and not contrast_passed:
        reasons.add("contrast")
    if not cap_passed:
        reasons.add("cap")
    L = np.zeros(N.shape, dtype=bool)
    if not reasons:
        C = ndimage.binary_opening(hi, structure=np.ones((rule_v3.LANDMASK_OPEN_SIZE,) * 2, dtype=bool))
        L = seamask.remove_small_components(C, min_size)
        if not L.any():
            reasons.add("no component after step 5")
    return result(reasons, L=L, threshold=T, otsu_k=int(ot.k), eta=float(ot.eta) if classes else 0.0,
                  eta_otsu=float(ot.eta), guard_passed=bool(guard_passed), mu_lo=mu_lo, mu_hi=mu_hi,
                  contrast_db=float(c), contrast_passed=contrast_passed, upper_share=n_hi / n_val,
                  cap_passed=bool(cap_passed), n_hi=n_hi, filled=filled, n_land=int(np.count_nonzero(L)),
                  A_m=A_m)


def land_fraction(L: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """Section 3 land fraction: f_land,u = (L blocks in the core of u) / 2,500, float64 (R, C)."""
    _check_geometry(geom)
    L = _blocks("L", L, geom, dtype=bool)
    return seamask.land_fraction(L, geom.grid())


def groups_rule_a(f_land: np.ndarray) -> np.ndarray:
    """Section 3 secondary rule A: coastal (1) iff f_land >= 0.01, else open sea (0); int8."""
    return seamask.coastal(np.asarray(f_land, dtype=np.float64)).astype(np.int8)


def sea_scores(f: np.ndarray) -> np.ndarray:
    """Section 4 S-SEA (s_u = 1 - f_land,u) and S-SEA-O (s_u = 1 - f_off,u), float64."""
    return 1.0 - np.asarray(f, dtype=np.float64)


# ------------------------------------------------------------------ official land indicator and rule B (s3)


def _crs_text(label: str, epsg: Optional[int], info: object) -> str:
    """One raster's CRS evidence for a CrsUndecided message: EPSG code, epsg_source and GeoKeys."""
    if info is None:
        return f"{label}: EPSG {epsg}, epsg_source unknown (reader header not supplied)"
    keys = getattr(info, "geokeys", None)
    shown = "none" if not keys else repr(dict(sorted(keys.items())))
    return f"{label}: EPSG {epsg}, epsg_source {getattr(info, 'epsg_source', None)!r}, GeoKeys {shown}"


def _check_info(label: str, epsg: Optional[int], info: object) -> None:
    """A supplied reader header must be the header of the raster it is passed with."""
    if info is None:
        return
    got = getattr(info, "epsg", None)
    if (got is None) != (epsg is None) or (got is not None and int(got) != int(epsg)):
        raise ValueError(f"the {label} header gives EPSG {got}, but the {label} raster carries EPSG {epsg}")


def _same_crs(bathy: BathyRaster, geom: SceneGeometry, bathy_info: object, vv_info: object,
              reader: str) -> bool:
    """G0-X item 7 / C-X3 "has the VV raster's CRS": True or False, or CrsUndecided (a stop).

    Both EPSG codes known: equal codes. Either code unknown: CrsUndecided, except that when neither
    raster has a code and both reader headers are supplied with non-empty GeoKey directories, the
    full directories (every key and value, GTRasterTypeGeoKey included) are compared and identical
    directories count as the same CRS; any other case cannot be decided without a CRS library, which
    the rule does not install (section 15)."""
    b_epsg = None if bathy.epsg is None else int(bathy.epsg)
    v_epsg = None if geom.epsg is None else int(geom.epsg)
    _check_info("bathymetry", b_epsg, bathy_info)
    _check_info("VV", v_epsg, vv_info)
    if b_epsg is not None and v_epsg is not None:
        return b_epsg == v_epsg
    if b_epsg is None and v_epsg is None:
        b_keys = None if bathy_info is None else getattr(bathy_info, "geokeys", None)
        v_keys = None if vv_info is None else getattr(vv_info, "geokeys", None)
        if b_keys and v_keys and dict(b_keys) == dict(v_keys):
            return True
        if bathy_info is None or vv_info is None:
            why = "neither raster has an EPSG code and the reader headers needed to compare their GeoKeys were not supplied"
        elif not b_keys or not v_keys:
            why = "neither raster has an EPSG code and at least one has no GeoKey directory"
        else:
            why = "neither raster has an EPSG code and their GeoKey directories differ"
    elif b_epsg is None:
        why = "the bathymetry raster has no EPSG code"
    else:
        why = "the VV raster has no EPSG code (G0-X item 5 replaces such a scene before item 7)"
    raise CrsUndecided(
        f"G0-X item 7 / C-X3: cannot decide whether bathymetry.tif has the VV raster's CRS: {why}. "
        f"{_crs_text('bathymetry.tif', b_epsg, bathy_info)}; {_crs_text('VV', v_epsg, vv_info)}; reader {reader}. "
        "An unknown EPSG code is not a different CRS, so the scene is not sent to C-X3 for reason 'crs'. "
        "Stop: check the reader's EPSG mapping against these GeoKeys (implementation check, AMENDMENT_2.md G28).")


def bathy_status(bathy: Optional[BathyRaster], geom: SceneGeometry, *, bathy_info: object = None,
                 vv_info: object = None, reader: str = PACKAGE_READER) -> Dict[str, Optional[bool]]:
    """G0-X item 7 and C-X3 triggers for the bathymetry raster: {"present", "same_crs", "covers"}.

    present: the raster exists. same_crs: its EPSG code equals the VV raster's; None when absent. A
    raster without an EPSG code (on either side) raises ``CrsUndecided`` (a stop naming ``reader``
    and the ``epsg_source`` of both headers), because an unknown code is not a different CRS; when
    neither raster has a code, identical full GeoKey directories of the two headers count as the same
    CRS (``_same_crs``). bathy_info, vv_info: the reader headers of the two rasters
    (``geotiff.TiffInfo``, or any object with ``epsg``, ``epsg_source`` and ``geokeys``), used only for
    that message and that comparison; a header whose EPSG code differs from its raster's raises
    ValueError. covers: its extent covers the VV raster's (unpadded) extent to
    within one bathymetry pixel on every side, that is the four VV extent corners (0, 0), (W, 0),
    (0, H), (W, H), mapped through the VV geotransform and the inverse bathymetry geotransform, lie in
    [-1, Wb + 1] x [-1, Hb + 1] of bathymetry pixel-corner coordinates (an affine image of the extent
    lies in that rectangle iff its corners do; exact rational arithmetic for north-up rasters, as in
    ``official_land_blocks``); False without a geotransform or with a singular one; None when absent
    or in another CRS (not evaluable)."""
    if bathy is None:
        return {"present": False, "same_crs": None, "covers": None}
    if not _same_crs(bathy, geom, bathy_info, vv_info, reader):
        return {"present": True, "same_crs": False, "covers": None}
    vals = np.asarray(bathy.values)
    if vals.ndim != 2:
        raise ValueError(f"bathymetry values must be 2-D; got shape {vals.shape}")
    gv, gb = geom.geotransform, bathy.geotransform
    if gb is None:
        return {"present": True, "same_crs": True, "covers": False}
    _check_finite_gt(gv, "VV")
    _check_finite_gt(gb, "bathymetry")
    Hb, Wb = vals.shape
    tol = rule_v3.BATHY_EXTENT_TOLERANCE_PX
    try:
        if _north_up(gv) and _north_up(gb):
            cb = _exact_axis(gv[0], gv[1], gb[0], gb[1], (0, geom.W))
            rb = _exact_axis(gv[3], gv[5], gb[3], gb[5], (0, geom.H))
            lo, tw, th = Fraction(-tol), Fraction(Wb + tol), Fraction(Hb + tol)
            covers = all(lo <= c <= tw for c in cb) and all(lo <= r <= th for r in rb)
        else:
            X, Y = geotiff.pixel_to_map(gv, np.array([0.0, geom.W, 0.0, geom.W]),
                                        np.array([0.0, 0.0, geom.H, geom.H]))
            c, r = geotiff.map_to_pixel(gb, X, Y)
            covers = bool(np.all((c >= -tol) & (c <= Wb + tol) & (r >= -tol) & (r <= Hb + tol)))
    except ValueError:  # singular bathymetry geotransform: no extent can be established
        covers = False
    return {"present": True, "same_crs": True, "covers": bool(covers)}


def official_land_blocks(bathy: BathyRaster, geom: SceneGeometry) -> np.ndarray:
    """Section 3 official land indicator on the padded block grid, bool (BR, BC) (AMD2 G5, G29, G30).

    A bathymetry pixel is land iff its value is finite, differs from -32768 and is >= 0 m. Block
    (i, j) takes the value of the bathymetry pixel that contains its centre, the continuous VV
    position (x, y) = (16j + 8, 16i + 8), mapped through the VV geotransform to map coordinates and
    through the inverse bathymetry geotransform to pixel-corner coordinates (col, row); the pixel is
    (floor(row), floor(col)). A centre outside the bathymetry raster is not land. Padding blocks are
    part of the grid and are evaluated like any other block. PixelIsPoint rasters are handled by
    ``geotiff.TiffInfo.geotransform`` (half-pixel shift, as GDAL does).

    North-up rasters (no rotation terms in either geotransform, the xView3 case) are mapped per axis
    in exact rational arithmetic on the float geotransform values, so a centre that lies exactly on a
    bathymetry pixel border goes to the pixel the pixel-corner convention gives it (the one to the
    right or below); ``floor(geotiff.map_to_pixel(...))`` can return the pixel before it there (for
    example 14.99999999999994 for 15 with millimetre UTM origins). Rotated or sheared geotransforms
    use the float path."""
    _check_geometry(geom)
    if bathy.geotransform is None:
        raise ValueError("the bathymetry raster has no geotransform")
    gv, gb = geom.geotransform, bathy.geotransform
    _check_finite_gt(gv, "VV")
    _check_finite_gt(gb, "bathymetry")
    vals = np.asarray(bathy.values)
    if vals.ndim != 2:
        raise ValueError(f"bathymetry values must be 2-D; got shape {vals.shape}")
    Hb, Wb = vals.shape
    with np.errstate(invalid="ignore"):
        land_px = np.isfinite(vals) & (vals != rule_v3.NODATA_VALUE) & (vals >= rule_v3.OFFICIAL_LAND_MIN_ELEVATION_M)
    BR, BC = geom.block_rows, geom.block_cols
    out = np.zeros((BR, BC), dtype=bool)
    if not land_px.any():
        return out
    if _north_up(gv) and _north_up(gb):
        xs = [rule_v3.BLOCK_PX * j + rule_v3.BLOCK_CENTRE_PX for j in range(BC)]
        ys = [rule_v3.BLOCK_PX * i + rule_v3.BLOCK_CENTRE_PX for i in range(BR)]
        pc = np.array([math.floor(v) for v in _exact_axis(gv[0], gv[1], gb[0], gb[1], xs)], dtype=np.int64)
        pr = np.array([math.floor(v) for v in _exact_axis(gv[3], gv[5], gb[3], gb[5], ys)], dtype=np.int64)
        okc = (pc >= 0) & (pc < Wb)
        okr = (pr >= 0) & (pr < Hb)
        if okc.any() and okr.any():
            out[np.ix_(okr, okc)] = land_px[np.ix_(pr[okr], pc[okc])]
        return out
    xc = (np.arange(BC, dtype=np.float64) * rule_v3.BLOCK_PX + rule_v3.BLOCK_CENTRE_PX)[None, :]
    for i0 in range(0, BR, _BAND_BLOCK_ROWS):
        i1 = min(BR, i0 + _BAND_BLOCK_ROWS)
        yc = (np.arange(i0, i1, dtype=np.float64) * rule_v3.BLOCK_PX + rule_v3.BLOCK_CENTRE_PX)[:, None]
        X, Y = geotiff.pixel_to_map(gv, xc, yc)
        cb, rb = geotiff.map_to_pixel(gb, X, Y)
        pc, pr = np.floor(cb), np.floor(rb)
        inside = (pc >= 0) & (pc < Wb) & (pr >= 0) & (pr < Hb)
        band = out[i0:i1]
        band[inside] = land_px[pr[inside].astype(np.intp), pc[inside].astype(np.intp)]
    return out


def official_land_fraction(official: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """Section 3: f_off,u = (official land blocks in the core of u) / 2,500, float64 (R, C)."""
    _check_geometry(geom)
    off = _blocks("official", official, geom, dtype=bool)
    return seamask.land_fraction(off, geom.grid())


def groups_rule_b(official: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """Section 3 primary rule B, int8 (R, C) (AMD2 G5, G30).

    Distance of a block = Euclidean distance between its centre and the centre of the nearest
    official land block, in block units times 160 m (``scipy.ndimage.distance_transform_edt`` on the
    padded block grid; land blocks have distance 0; land outside the grid is not seen). A unit is
    coastal iff the minimum distance over the blocks of its core is <= 2,000 m (12.5 blocks; squared
    block distances are integers, so no distance lies on the boundary). A scene without any official
    land block is open sea throughout and no distance transform is computed."""
    _check_geometry(geom)
    off = _blocks("official", official, geom, dtype=bool)
    if not off.any():
        return np.full((geom.R, geom.C), rule_v3.GROUP_OPEN, dtype=np.int8)
    f = geom.unit // geom.block
    d = ndimage.distance_transform_edt(~off)
    dmin = d.reshape(geom.R, f, geom.C, f).min(axis=(1, 3))
    coastal = dmin * rule_v3.BLOCK_M <= rule_v3.COASTAL_BAND_M
    return np.where(coastal, rule_v3.GROUP_COASTAL, rule_v3.GROUP_OPEN).astype(np.int8)


# ------------------------------------------------------------------ contingent C-X3 (s14)


def boundary_blocks(official: np.ndarray) -> np.ndarray:
    """C-X3 boundary blocks of the official land indicator, bool (BR, BC): blocks whose 3 x 3 block
    neighbourhood (the block itself included, truncated at the edge of the padded grid) holds both
    land and non-land blocks."""
    off = np.asarray(official, dtype=bool)
    if off.ndim != 2:
        raise ValueError("the official land indicator must be a 2-D block array")
    s = np.ones((3, 3), dtype=bool)
    has_land = ndimage.binary_dilation(off, structure=s, border_value=0)
    has_water = ndimage.binary_dilation(~off, structure=s, border_value=0)
    return has_land & has_water


def contour_vertices_xy(contours: Sequence[np.ndarray]) -> np.ndarray:
    """Every vertex of a scene's shoreline contours as continuous (x, y), float64 (n, 2), file order.

    Each contour is an (n_i, 2) array of (row, col) in scene pixel index space (the official metric
    code's order, as ``xview3.parse_contours`` returns them); the vertex (row, col) sits at
    (x, y) = (col + 0.5, row + 0.5). Empty contours contribute nothing; an empty list gives (0, 2).
    A numeric (n, 2) array is read as one contour. Any other form or a non-finite vertex raises
    ValueError (a contour file in an unexpected form stops the analysis)."""
    if isinstance(contours, np.ndarray) and contours.dtype != object and contours.ndim == 2:
        contours = [contours]
    parts = []
    for k, c in enumerate(contours):
        a = np.asarray(c, dtype=np.float64)
        if a.size == 0:
            continue
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError(f"contour {k} has shape {a.shape}; expected (n, 2) of (row, col)")
        parts.append(a)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    v = np.concatenate(parts, axis=0)
    if not np.isfinite(v).all():
        raise ValueError("non-finite contour vertex")
    return np.column_stack((v[:, 1] + rule_v3.PIXEL_CENTRE_OFFSET, v[:, 0] + rule_v3.PIXEL_CENTRE_OFFSET))


def contour_alignment(vertices_xy: np.ndarray, official: np.ndarray, geom: SceneGeometry) -> AlignmentResult:
    """C-X3 misalignment test of a scene's contour file against its official land indicator.

    Vertices count when they lie inside the unpadded VV extent, 0 <= x < W and 0 <= y < H. Distance
    of such a vertex = distance (VV pixels times 10 m) to the nearest centre (16j + 8, 16i + 8) of a
    boundary block (``boundary_blocks``, over the padded grid). Misaligned iff the median distance
    exceeds 1,000 m. Fixed outcomes (AMD2 G6): vertices inside but no boundary block, misaligned
    ("no_boundary_block"); no vertex inside, aligned without a boundary block ("no_vertex_no_boundary")
    and misaligned with one ("no_vertex_with_boundary")."""
    _check_geometry(geom)
    v = _vertices(vertices_xy)
    off = _blocks("official", official, geom, dtype=bool)
    inside = (v[:, 0] >= 0) & (v[:, 0] < geom.W) & (v[:, 1] >= 0) & (v[:, 1] < geom.H)
    vin = v[inside]
    bnd = boundary_blocks(off)
    n_in, n_b = int(vin.shape[0]), int(np.count_nonzero(bnd))
    if n_in == 0:
        if n_b == 0:
            return AlignmentResult(0, 0, None, False, "no_vertex_no_boundary")
        return AlignmentResult(0, n_b, None, True, "no_vertex_with_boundary")
    if n_b == 0:
        return AlignmentResult(n_in, 0, None, True, "no_boundary_block")
    bi, bj = np.nonzero(bnd)
    centres = np.column_stack((bj * rule_v3.BLOCK_PX + rule_v3.BLOCK_CENTRE_PX,
                               bi * rule_v3.BLOCK_PX + rule_v3.BLOCK_CENTRE_PX)).astype(np.float64)
    d_px, _ = cKDTree(centres).query(vin, k=1)
    median_m = float(np.median(np.asarray(d_px, dtype=np.float64) * rule_v3.PIXEL_SIZE_M))
    return AlignmentResult(n_in, n_b, median_m, median_m > rule_v3.CX3_MISALIGNED_MEDIAN_M, "median")


def cx3_status(status: Mapping[str, Optional[bool]],
               alignment: Optional[AlignmentResult]) -> Tuple[bool, Optional[str]]:
    """C-X3 trigger: (cx3, reason) with the first reason that applies, in the order of the rule:
    "missing" (no bathymetry raster), "crs" (another CRS), "extent" (does not cover the VV extent to
    within one bathymetry pixel), "misaligned" (alignment test); (False, None) otherwise.

    status is ``bathy_status``; alignment is ``contour_alignment`` and is required whenever the
    raster is present, in the VV CRS and covering (ValueError if it is None then). "crs" needs
    same_crs False: an undecided CRS (None for a present raster, which ``bathy_status`` never returns
    because it raises CrsUndecided) raises CrsUndecided here too rather than counting as another CRS."""
    if not status.get("present"):
        return True, "missing"
    if status.get("same_crs") is None:
        raise CrsUndecided("G0-X item 7 / C-X3: the status of a present bathymetry raster has no CRS decision "
                           "(same_crs None); an unknown CRS is not a different CRS. Stop: check the caller "
                           "(xmask.bathy_status raises CrsUndecided with the reader and epsg_source).")
    if not status["same_crs"]:
        return True, "crs"
    if not status.get("covers"):
        return True, "extent"
    if alignment is None:
        raise ValueError("the C-X3 alignment test is required when the bathymetry raster is usable")
    if alignment.misaligned:
        return True, "misaligned"
    return False, None


def groups_contour(vertices_xy: np.ndarray, f_land: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """C-X3 contour grouping, int8 (R, C) (AMD2 G6, G38).

    A unit is coastal iff some contour vertex lies within 2,000 m (200 VV pixels) of its core
    rectangle [unit (c - 1), unit c] x [unit (r - 1), unit r] in continuous coordinates (distance 0
    inside it), or it is coastal under rule A (f_land >= 0.01); otherwise open sea. Every vertex of
    the contour file counts, including vertices outside the raster and the padded grid. Exact
    rectangle distances (squared, compared with 200^2), tested for the cells within
    m = floor(200 / unit) + 1 cells of each vertex's cell: a cell m + 1 or more cells away is more
    than m * unit > 200 px from the vertex."""
    _check_geometry(geom)
    f = _cells("f_land", f_land, geom, dtype=np.float64)
    v = _vertices(vertices_xy)
    R, C, u = geom.R, geom.C, geom.unit
    near = np.zeros((R, C), dtype=bool)
    if v.shape[0]:
        band = rule_v3.CX3_CONTOUR_BAND_M / rule_v3.PIXEL_SIZE_M
        band2 = band * band
        m = int(band // u) + 1
        x, y = v[:, 0], v[:, 1]
        kc = np.floor(x / u).astype(np.int64)
        kr = np.floor(y / u).astype(np.int64)
        for dr in range(-m, m + 1):
            r = kr + dr
            ok_r = (r >= 0) & (r < R)
            if not ok_r.any():
                continue
            for dc in range(-m, m + 1):
                c = kc + dc
                ok = ok_r & (c >= 0) & (c < C)
                if not ok.any():
                    continue
                xo, yo, ro, co = x[ok], y[ok], r[ok], c[ok]
                x0, y0 = (co * u).astype(np.float64), (ro * u).astype(np.float64)
                dx = np.maximum(np.maximum(x0 - xo, 0.0), xo - (x0 + u))
                dy = np.maximum(np.maximum(y0 - yo, 0.0), yo - (y0 + u))
                hit = dx * dx + dy * dy <= band2
                near[ro[hit], co[hit]] = True
    coastal = near | (groups_rule_a(f) == rule_v3.GROUP_COASTAL)
    return np.where(coastal, rule_v3.GROUP_COASTAL, rule_v3.GROUP_OPEN).astype(np.int8)


def scene_groups(geom: SceneGeometry, L: np.ndarray, bathy: Optional[BathyRaster],
                 contours: Optional[Sequence[np.ndarray]], *, bathy_info: object = None,
                 vv_info: object = None, reader: str = PACKAGE_READER) -> GroupResult:
    """Groups of one scene (section 3 rules A and B, section 14 C-X3).

    L: the land mask of the chosen variant (rule A and the C-X3 fallback use it). bathy: the
    bathymetry raster or None when absent. contours: the scene's shoreline contours as read
    (``xview3.read_contour_file``; a missing file is an empty list), or None when no contour list is
    available, which the alignment test and the fallback treat like an empty file. bathy_info,
    vv_info, reader: passed to ``bathy_status`` (a raster without an EPSG code raises
    ``CrsUndecided`` there instead of becoming C-X3 "crs").

    Steps: f_land and rule A always. ``bathy_status``; when the raster is present, in the VV CRS and
    covering, the official land indicator and the alignment test against the contour vertices.
    ``cx3_status`` decides: rule B (group = group_b, f_off computed, source "rule_b") or the C-X3
    fallback (group = contour grouping, group_b and f_off None, source "cx3_contour"). The contour
    grouping is also returned for every scene that has a contour list (secondary 5, AMD2 G38).
    official_land is kept whenever it was computed (also for a misaligned scene), None otherwise.

    This is the phase-level computation (G0-X item 7 decides C-X3 with it). A timed pipeline (section
    8.8) needs only the groups of a scene whose C-X3 status is already known: ``groups_rule_b`` of
    ``official_land_blocks``, or ``groups_contour`` for a C-X3 scene; the alignment test is not part
    of the screen."""
    _check_geometry(geom)
    L = _blocks("L", L, geom, dtype=bool)
    f_land = land_fraction(L, geom)
    group_a = groups_rule_a(f_land)
    vertices = contour_vertices_xy(contours) if contours is not None else np.zeros((0, 2), dtype=np.float64)
    status = bathy_status(bathy, geom, bathy_info=bathy_info, vv_info=vv_info, reader=reader)
    official = None
    alignment = None
    if status["present"] and status["same_crs"] and status["covers"]:
        official = official_land_blocks(bathy, geom)
        alignment = contour_alignment(vertices, official, geom)
    cx3, reason = cx3_status(status, alignment)
    group_contour = groups_contour(vertices, f_land, geom) if contours is not None else None
    if cx3:
        group_b = None
        f_off = None
        group = group_contour.copy() if group_contour is not None else groups_contour(vertices, f_land, geom)
        source = "cx3_contour"
    else:
        group_b = groups_rule_b(official, geom)
        f_off = official_land_fraction(official, geom)
        group = group_b.copy()  # own array: group and group_b never alias
        source = "rule_b"
    return GroupResult(group=group, group_a=group_a, group_b=group_b, group_contour=group_contour,
                       f_land=f_land, f_off=f_off, official_land=official, source=source, cx3=bool(cx3),
                       cx3_reason=reason, alignment=alignment)


# ------------------------------------------------------------------ contingent C2-X (s3 variant selection)


def ship_on_land(L_by_scene: Sequence[np.ndarray],
                 ships_by_scene: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    """C2-X criterion (i): share of the ships of D whose centre falls in L eroded by a 5 x 5 square.

    One L (padded block grid) and one (rows, cols) pair of ship positions (section 2.1, label errors
    excluded) per scene. The centre of a ship is (x, y) = (col + 0.5, row + 0.5) (section 2.2), so
    its block is (row // 16, col // 16). Per scene ``seamask.ship_on_land_share`` (erosion with the
    scipy.ndimage default border); the share is pooled over every ship of D (count-weighted), 0.0
    when D has no ship. A position outside the block grid raises ValueError."""
    if len(L_by_scene) != len(ships_by_scene):
        raise ValueError("one land mask and one ship list per scene")
    hits = 0
    total = 0
    for k, (L, ships) in enumerate(zip(L_by_scene, ships_by_scene)):
        L = np.asarray(L, dtype=bool)
        rows, cols = (np.asarray(a) for a in ships)
        if L.ndim != 2 or rows.ndim != 1 or rows.shape != cols.shape:
            raise ValueError(f"scene {k}: L must be 2-D and rows, cols equal 1-D arrays")
        n = int(rows.size)
        if n == 0:
            continue
        H_px, W_px = L.shape[0] * rule_v3.BLOCK_PX, L.shape[1] * rule_v3.BLOCK_PX
        if np.any(rows < 0) or np.any(rows >= H_px) or np.any(cols < 0) or np.any(cols >= W_px):
            raise ValueError(f"scene {k}: a ship position lies outside the padded scene")
        cx = cols.astype(np.float64) + rule_v3.PIXEL_CENTRE_OFFSET
        cy = rows.astype(np.float64) + rule_v3.PIXEL_CENTRE_OFFSET
        share = seamask.ship_on_land_share(L, cx, cy, rule_v3.BLOCK_PX)
        hits += int(round(share * n))
        total += n
    return hits / total if total else 0.0


def c2x_kappa(f_land_units: np.ndarray, f_off_units: np.ndarray) -> float:
    """C2-X criterion (ii): Cohen's kappa between "f_land,u >= 0.01" (the variant's mask) and "the
    core holds at least one official land block" (f_off,u > 0) over D's units; the caller passes the
    units outside C-X3 scenes only (a NaN f_off raises ValueError). An undefined kappa (one indicator
    constant, or no unit) counts as 0 (AMD2 G4)."""
    a = np.asarray(f_land_units, dtype=np.float64).ravel()
    b = np.asarray(f_off_units, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("f_land and f_off must hold the same units")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite land fraction: units of C-X3 scenes are excluded from C2-X (ii)")
    k = seamask.cohen_kappa(a >= rule_v3.C2X_LAND_INDICATOR_FRACTION, b > 0.0)
    return float(k) if np.isfinite(k) else rule_v3.KAPPA_UNDEFINED


def c2x_select(stats: Mapping[str, Mapping[str, object]], *, c1: bool = False,
               v2_admissible: Optional[bool] = None) -> Tuple[str, str]:
    """C2-X choice (ANALYSIS_RULE_v4.md section 3). Returns (variant, reason).

    stats: {"V1": {"available": bool, "ship_on_land": float, "kappa": float or None}, ...}. An undefined
    kappa (None or NaN) of an available variant counts as 0 (AMD2 G4), whereas the version 2.0 function
    would rank it below every number; it is replaced before ranking.

    - c1=True (contingent C1): ("V1", "contingent C1") whatever the stats; criteria (i) and (ii) of V1
      and V3 are computed and logged by the caller.
    - Otherwise a variant is admissible if it is available and its ship-on-land share (i) is at most 1%,
      and V2 is also inadmissible when ``v2_admissible`` is False (s_VH > 0.05, ``vh_clip0_share``).
      v2_admissible has no usable default (it fails closed): when c1 is False and V2 is available it
      must be the bool "v2_admissible" of the s_VH record logged in phase 1, and None raises
      ValueError; it is ignored under C1 and when V2 is unavailable.
      With an admissible variant: the largest kappa among the admissible variants, kappas within 0.01
      of that largest kappa tied and broken by the lower variant number (``seamask.select_variant`` on
      the admissible variants only, so the band is read from the largest admissible kappa, after an
      inadmissible V2 is removed). With no admissible variant: the smallest (i) over every available
      variant, V2 included even when the V2 condition fails, ties to the lower variant number."""
    if type(c1) is not bool or (v2_admissible is not None and type(v2_admissible) is not bool):
        raise TypeError("c1 must be a bool and v2_admissible a bool or None")
    if c1:
        return rule_v4.C1_C2X_CHOICE, "contingent C1"
    order = rule_v3.VARIANT_ORDER
    clean: Dict[str, Dict[str, object]] = {}
    for v, st in stats.items():
        d = dict(st)
        if d.get("available", False):
            k = d.get("kappa")
            if k is None or not np.isfinite(float(k)):
                d["kappa"] = rule_v3.KAPPA_UNDEFINED
        clean[v] = d
    avail = [v for v in order if clean.get(v, {}).get("available", False)]
    if not avail:
        raise ValueError("no land-mask variant available")
    if "V2" in avail and v2_admissible is None:
        raise ValueError("V2 is available: pass v2_admissible from the s_VH record of C2-X logged in phase 1 "
                         "(rule section 3 [A3]); there is no default")
    sol = {v: float(clean[v]["ship_on_land"]) for v in avail}
    v2_out = "V2" in avail and not v2_admissible
    note = "; V2 inadmissible by the clip0 condition (20 n_45 > n_valid)" if v2_out else ""
    admissible = [v for v in avail if sol[v] <= rule_v3.SHIP_ON_LAND_MAX_SHARE and not (v == "V2" and v2_out)]
    if admissible:
        only = {v: dict(clean[v], available=(v in admissible)) for v in order if v in clean}
        variant, reason = seamask.select_variant(only, usable_lists=True)
        return variant, reason + note
    m = min(sol.values())
    variant = [v for v in avail if sol[v] == m][0]
    return variant, (f"no admissible variant; smallest ship-on-land share (i) over the available variants "
                     f"{avail} (ties to the lower variant number)" + note)


def _count(x, what: str) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral):
        raise ValueError(f"{what} must be an integer count; got {x!r}")
    if int(x) < 0:
        raise ValueError(f"{what} must be >= 0; got {x!r}")
    return int(x)


def vh_clip0_share(counts: Union[Mapping[str, Mapping[str, object]], Sequence[Mapping[str, object]]]) -> dict:
    """C2-X admissibility of V2 (ANALYSIS_RULE_v4.md section 3, [A3]; label-free, phase 1, before the label
    file of the validation split is parsed).

    counts: per accepted D scene, the integer counts of ``xview3.decode_scene(count_values=True)``
    (``value_counts``; or the item-8 record holding them): "n_vh_le_45" (valid pixels whose stored VH
    value is at or below -45 dB) and "n_valid" (valid pixels, floor rule included), as a mapping
    scene ID -> counts or a sequence of counts. s_VH = n_45 / n_valid with both summed over the scenes
    (one pooled ratio, not a mean of per-scene shares); V2 is inadmissible iff 20 n_45 > n_valid
    (integers, ``rule_v4.C2X_VH_CLIP0``). Returns {"n_45", "n_valid", "s_VH", "v2_admissible",
    "per_scene": [{"scene", "n_45", "n_valid", "share"}, ...] in input order, "level_db"}. No scene,
    a missing or non-integer count, n_45 > n_valid or no valid pixel at all raise ValueError. Not
    computed under contingent C1 (no VH counts)."""
    if isinstance(counts, Mapping):
        items = [(str(k), v) for k, v in counts.items()]
    else:
        items = [(i, v) for i, v in enumerate(counts)]
    if not items:
        raise ValueError("s_VH needs the counts of every accepted D scene; none given")
    per = []
    n45_tot = nval_tot = 0
    for key, c in items:
        if not isinstance(c, Mapping) or "n_vh_le_45" not in c or "n_valid" not in c:
            raise ValueError(f"scene {key!r}: the counts n_vh_le_45 and n_valid of G0-X item 8 are missing "
                             "(decode with count_values=True; not available under contingent C1)")
        n45 = _count(c["n_vh_le_45"], f"scene {key!r} n_vh_le_45")
        nv = _count(c["n_valid"], f"scene {key!r} n_valid")
        if n45 > nv:
            raise ValueError(f"scene {key!r}: n_vh_le_45 {n45} exceeds n_valid {nv}")
        per.append({"scene": key, "n_45": n45, "n_valid": nv, "share": (n45 / nv) if nv else None})
        n45_tot += n45
        nval_tot += nv
    if nval_tot == 0:
        raise ValueError("no valid pixel in the D scenes: s_VH is undefined")
    num, den = rule_v4.C2X_VH_CLIP0
    inadmissible = den * n45_tot > num * nval_tot
    return {"n_45": n45_tot, "n_valid": nval_tot, "s_VH": n45_tot / nval_tot, "v2_admissible": not inadmissible,
            "per_scene": per, "level_db": rule_v4.C2X_VH_CLIP0_DB}


# ------------------------------------------------------------------ secondary analysis 13 (s11.13, descriptive)


def _ship_positions(geom: SceneGeometry, rows, cols) -> Tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rows)
    c = np.asarray(cols)
    if r.ndim != 1 or r.shape != c.shape:
        raise ValueError("rows and cols must be equal 1-D arrays")
    if r.size and not (np.issubdtype(r.dtype, np.integer) and np.issubdtype(c.dtype, np.integer)):
        raise ValueError("ship positions are integer pixel indices (section 2.1)")
    r, c = r.astype(np.int64), c.astype(np.int64)
    if r.size and (r.min() < 0 or c.min() < 0 or r.max() >= geom.H or c.max() >= geom.W):
        raise ValueError("a ship position lies outside the raster: label errors must be excluded first")
    return r, c


def far_from_official_land(official: np.ndarray, geom: SceneGeometry, rows, cols) -> np.ndarray:
    """Secondary analysis 13 (ANALYSIS_RULE_v4.md section 11, item 13): bool per ship, True iff the 16 px
    block that contains its centre (block row floor(row / 16), block column floor(column / 16)) lies more
    than 5,000 m from official land by the block distance of rule B (Euclidean distance between block
    centres on the padded block grid, ``scipy.ndimage.distance_transform_edt`` of the non-land blocks,
    in block units times 160 m; land blocks have distance 0). Squared block distances are integers and
    31.25^2 is not, so no distance lies on the boundary. A scene without any official land block: every
    ship is far (no transform is computed). rows, cols: 0-based integer label positions inside the raster
    (label errors excluded; a position outside the raster raises ValueError)."""
    _check_geometry(geom)
    off = _blocks("official", official, geom, dtype=bool)
    r, c = _ship_positions(geom, rows, cols)
    if not off.any():
        return np.ones(r.shape, dtype=bool)
    d = ndimage.distance_transform_edt(~off)
    b = rule_v3.BLOCK_PX
    return d[r // b, c // b] * rule_v3.BLOCK_M > rule_v4.FAR_FROM_LAND_M


_GROUP_NAMES = ((rule_v3.GROUP_OPEN, "open"), (rule_v3.GROUP_COASTAL, "coastal"))


def item13_scene(geom: SceneGeometry, rows, cols, no_sea: np.ndarray, group: np.ndarray, unit_mask: np.ndarray,
                 official: Optional[np.ndarray], *, cx3: bool) -> dict:
    """Secondary analysis 13 for one T scene (descriptive; computed only after the data-access guard of
    section 0.3 opens, as G0-X item 15; the driver refuses before that).

    rows, cols: the ships of the scene (section 2.1, label errors excluded; every ship lies in a unit).
    no_sea: bool (R, C) no-sea flags of the chosen variant (n_sea = 0, section 3). group: int8 (R, C)
    primary groups (rule B, or the C-X3 contour fallback). unit_mask: bool (R, C) units. official: bool
    block-grid official land indicator, None for a C-X3 scene (cx3=True), required otherwise.

    A ship is "far" if its centre lies in a no-sea unit and ``far_from_official_land`` holds for it; in
    a C-X3 scene a ship in a no-sea unit is "unavailable" (distance unavailable) instead. Returns
    {"n_ships", "n_far", "n_unavailable", "units_far", "units_unavailable", "groups": {"open": {...},
    "coastal": {...}}, "far": bool per ship, "unavailable": bool per ship, "cx3"}, where "units_*" count
    the ship-bearing units that hold the counted ships."""
    _check_geometry(geom)
    if type(cx3) is not bool:
        raise TypeError("cx3 must be a bool")
    ns = _cells("no_sea", no_sea, geom, dtype=bool)
    grp = _cells("group", group, geom)
    um = _cells("unit_mask", unit_mask, geom, dtype=bool)
    r, c = _ship_positions(geom, rows, cols)
    ur, uc = r // geom.unit, c // geom.unit
    if r.size and not um[ur, uc].all():
        raise ValueError("a ship lies in a cell that is not a unit: label errors must be excluded first")
    in_no_sea = ns[ur, uc] if r.size else np.zeros(0, dtype=bool)
    if cx3:
        if official is not None:
            raise ValueError("a C-X3 scene has no usable official land indicator (pass official=None)")
        far = np.zeros(r.shape, dtype=bool)
        unavailable = in_no_sea.copy()
    else:
        if official is None:
            raise ValueError("the official land indicator is required for a scene outside C-X3")
        far = in_no_sea & far_from_official_land(official, geom, r, c)
        unavailable = np.zeros(r.shape, dtype=bool)
    g_ship = grp[ur, uc] if r.size else np.zeros(0, dtype=grp.dtype)

    def tally(sel: np.ndarray) -> dict:
        def units(mask: np.ndarray) -> int:
            m = sel & mask
            return int(len(set(zip(ur[m].tolist(), uc[m].tolist()))))

        return {"n_ships": int(np.count_nonzero(sel)), "n_far": int(np.count_nonzero(sel & far)),
                "n_unavailable": int(np.count_nonzero(sel & unavailable)), "units_far": units(far),
                "units_unavailable": units(unavailable)}

    out = tally(np.ones(r.shape, dtype=bool))
    out["groups"] = {name: tally(g_ship == code) for code, name in _GROUP_NAMES}
    out.update(far=far, unavailable=unavailable, cx3=cx3)
    return out


def item13_report(scenes: Mapping[str, Mapping[str, object]], *, smr: Optional[Mapping[str, object]] = None) -> dict:
    """Secondary analysis 13 report over T (descriptive only: no decision, gate or threshold reads it).

    scenes: T scene ID -> ``item13_scene`` result. Per scene, per group (the primary groups) and pooled:
    the numbers n_far and n_unavailable, their shares of the ships of T (denominator: every ship of T),
    and the numbers of ship-bearing units that hold them. smr: the primary SMR of E1 and of row 9 (design
    b'), copied into the report unchanged so that the numbers stand next to it (None if not given)."""
    if not scenes:
        raise ValueError("no T scene")
    keys = ("n_ships", "n_far", "n_unavailable", "units_far", "units_unavailable")
    total_ships = sum(int(sc["n_ships"]) for sc in scenes.values())

    def shares(d: Mapping[str, int]) -> dict:
        out = {k: int(d[k]) for k in keys}
        out["share_far_of_T"] = (d["n_far"] / total_ships) if total_ships else None
        out["share_unavailable_of_T"] = (d["n_unavailable"] / total_ships) if total_ships else None
        return out

    per_scene = {}
    pooled = {k: 0 for k in keys}
    pooled_g = {name: {k: 0 for k in keys} for _code, name in _GROUP_NAMES}
    for sid, sc in scenes.items():
        per_scene[str(sid)] = dict(shares(sc), cx3=bool(sc["cx3"]),
                                   groups={g: shares(sc["groups"][g]) for _c, g in _GROUP_NAMES})
        for k in keys:
            pooled[k] += int(sc[k])
            for _c, g in _GROUP_NAMES:
                pooled_g[g][k] += int(sc["groups"][g][k])
    return {"n_ships_T": total_ships, "far_m": rule_v4.FAR_FROM_LAND_M, "per_scene": per_scene,
            "groups": {g: shares(pooled_g[g]) for _c, g in _GROUP_NAMES}, "pooled": shares(pooled),
            "smr": None if smr is None else dict(smr), "descriptive_only": True}
