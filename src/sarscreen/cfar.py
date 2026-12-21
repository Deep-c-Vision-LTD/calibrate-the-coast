"""CFAR detectors: the frozen S-CFAR-P2 screen, the version 1.0 statistic, CA-CFAR and OS-CFAR.

Clutter models and what the nominal false-alarm rate means
-----------------------------------------------------------
* S-CFAR-P2 (the frozen S-CFAR score, ANALYSIS_RULE_v2.md section 4 [A1]).
  J = 3 x 3 box mean of the uint8 plane, computed exactly as the integer
  3 x 3 box sum divided by 9; P = 2 x 2 block maximum of J (pooled pixel
  (i, j) covers rows 2i, 2i + 1 and columns 2j, 2j + 1, so every local
  maximum of J, and hence a point target's peak, survives unchanged);
  z = (P - mu) / max(sigma, 1) with mu and sigma the mean and standard
  deviation of P over a 31 x 31 ring with a 17 x 17 guard in pooled pixels
  (62 and 34 px; 672 ring cells). Gaussian clutter model: a pooled pixel
  exceeds at Pfa when z >= Phi^{-1}(1 - Pfa) = ``gaussian_threshold(Pfa)``.
  The maximum of P over a 16 px block (8 x 8 pooled pixels) equals the
  maximum of J over the block; only the ring statistics are computed on the
  coarser grid. ``pooled_z``.
* Version 1.0 statistic (kept only for the descriptive version 1.0 form of
  gate G1, section 12): z = (J - mu) / max(sigma, 1) on J at full resolution
  with a 61 x 61 ring and a 31 x 31 guard (2,760 ring pixels). ``two_param_z``.
* CA-CFAR (exploratory, not in the frozen rule). Background power = mean of
  the N ring cells of the linear intensity. For N i.i.d. gamma reference cells
  with L looks (L = 1 is the exponential, single-look case) and a test cell
  from the same law, X / mean_ref ~ F(2L, 2NL) exactly, so the threshold
  factor for a given Pfa is ``scipy.stats.f.isf(Pfa, 2L, 2NL)``; for L = 1
  this is the textbook N (Pfa^{-1/N} - 1).
* OS-CFAR (exploratory). Background = k-th smallest of the N ring cells.
  Exponential clutter: Pfa = prod_{i=0}^{k-1} (N - i) / (N - i + T)
  (Rohling 1983). Gamma clutter with L looks: Pfa = E[ P(X > T Z_(k)) ],
  computed by quadrature over the Beta(k, N - k + 1) law of F(Z_(k)).

Why the nominal Pfa does not hold on LS-SSDD
---------------------------------------------
All three models assume linear (or Gaussian) intensity with i.i.d. reference
cells. LS-SSDD-v1.0 ships 8-bit JPEGs: the SAR intensity has been passed
through an unknown monotone stretch, clipped to [0, 255], quantised and
JPEG-compressed. A monotone stretch preserves the ranking of pixels but not
the ratio X / mean_ref or the z-score, so the realised false-alarm rate of
any of these detectors on the JPEG values differs from the nominal Pfa, by
orders of magnitude in the tails (``tests/test_cfar.py`` shows it on a
synthetic log stretch). Sea clutter is also not i.i.d. (texture, K-type
tails, sub-swath seams, ships in the ring). This is the reason the study sets
the screen threshold by calibration on the miss rate, and why row 7
(nominal Pfa) is reported as "nominal" only.

Strip processing
----------------
Every filter here has a finite radius. S-CFAR-P2: an output row depends on
input rows up to 32 rows away (15 pooled ring rows = 30 px, the 2 x 2 pooling
and the 3 x 3 pre-average), so strips whose height is a multiple of 16 rows
with a 32-row halo give exactly the whole-image result (the halo is even, so
the pooling grid of a strip coincides with that of the scene). Version 1.0
statistic: radius 31 px. ``tests/test_cfar.py`` checks both on a 4,000 x
4,000 crop for several strip heights (tolerance 1e-4; in practice the
difference is exactly zero). The ring border rule is BORDER_REFLECT_101, the
rule stated for the 3 x 3 mean (S-CFAR-P2 applies it on the pooled grid).

Nothing in this module touches the GPU: CFAR runs on the CPU in strips
(ANALYSIS_RULE_v2.md section 4; the MPS backend once hung on 4K frames).
"""

from __future__ import annotations

from typing import Callable, Iterator, Optional

import cv2
import numpy as np
from scipy import integrate, optimize, special, stats

from . import rule

BORDER = cv2.BORDER_REFLECT_101

# ------------------------------------------------------------------ strips


def iter_strips(n_rows: int, strip_rows: int, halo: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield (r0, r1, a0, a1): output rows [r0, r1), input rows [a0, a1)."""
    if strip_rows <= 0 or halo < 0:
        raise ValueError("strip_rows must be > 0 and halo >= 0")
    for r0 in range(0, n_rows, strip_rows):
        r1 = min(n_rows, r0 + strip_rows)
        yield r0, r1, max(0, r0 - halo), min(n_rows, r1 + halo)


def apply_in_strips(
    fn: Callable[[np.ndarray], np.ndarray],
    plane: np.ndarray,
    strip_rows: int = rule.CFAR_STRIP_ROWS,
    halo: int = rule.CFAR_HALO,
    radius: Optional[int] = None,
    out_dtype=np.float32,
) -> np.ndarray:
    """Apply a same-shape filter ``fn`` to ``plane`` strip by strip.

    ``radius`` is the filter's support radius in rows; it must not exceed the
    halo, otherwise strip results would differ from a whole-image result.
    """
    if radius is not None and radius > halo:
        raise ValueError(f"halo {halo} smaller than filter radius {radius}")
    out = np.empty(plane.shape, dtype=out_dtype)
    for r0, r1, a0, a1 in iter_strips(plane.shape[0], strip_rows, halo):
        res = fn(plane[a0:a1])
        out[r0:r1] = res[r0 - a0 : r1 - a0]
    return out


# ------------------------------------------------------------------ box sums


def box_sum(x: np.ndarray, k: int) -> np.ndarray:
    """Unnormalised k x k box sum (float64), centred, BORDER_REFLECT_101."""
    if k % 2 != 1:
        raise ValueError("box size must be odd")
    return cv2.boxFilter(
        np.ascontiguousarray(x, dtype=np.float64), cv2.CV_64F, (k, k), normalize=False, borderType=BORDER
    )


def ring_mean(x: np.ndarray, outer: int, guard: int) -> np.ndarray:
    """Mean over the square ring outer x outer minus guard x guard (float64)."""
    n = outer * outer - guard * guard
    s = box_sum(x, outer)
    s -= box_sum(x, guard)
    s /= n
    return s


# ------------------------------------------------------------------ two-parameter ring statistic


def _ring_z(J: np.ndarray, outer: int, guard: int, sigma_floor: float) -> np.ndarray:
    """z = (J - mu) / max(sigma, floor) over the square ring outer x outer minus guard x guard.
    J must be a float64 array the function may overwrite. Returns float32."""
    n_ring = outer * outer - guard * guard
    mu = box_sum(J, outer)
    mu -= box_sum(J, guard)
    mu /= n_ring
    J2 = J * J
    var = box_sum(J2, outer)
    var -= box_sum(J2, guard)
    del J2
    var /= n_ring
    var -= mu * mu
    np.maximum(var, 0.0, out=var)
    np.sqrt(var, out=var)
    np.maximum(var, sigma_floor, out=var)
    J -= mu
    J /= var
    return J.astype(np.float32)


# ------------------------------------------------------------------ frozen S-CFAR-P2 [A1]


def box3_sum(plane: np.ndarray) -> np.ndarray:
    """Unnormalised 3 x 3 box sum (BORDER_REFLECT_101). uint8 input: exact integer sum (uint16)."""
    if plane.dtype == np.uint8:
        return cv2.boxFilter(np.ascontiguousarray(plane), cv2.CV_16U, (3, 3), normalize=False, borderType=BORDER)
    return box_sum(plane, 3)


def block_max(x: np.ndarray, k: int) -> np.ndarray:
    """k x k block maximum (pooled pixel (i, j) covers rows ki..ki+k-1, columns kj..kj+k-1)."""
    h, w = x.shape
    if h % k or w % k:
        raise ValueError("array size must be a multiple of the pooling factor")
    if k == 1:
        return x
    if k == 2:
        return np.maximum(np.maximum(x[0::2, 0::2], x[0::2, 1::2]), np.maximum(x[1::2, 0::2], x[1::2, 1::2]))
    return x.reshape(h // k, k, w // k, k).max(axis=(1, 3))


def pooled_z(
    plane: np.ndarray,
    pool: int = rule.CFAR_POOL,
    outer: int = rule.CFAR_P2_OUTER,
    guard: int = rule.CFAR_P2_GUARD,
    sigma_floor: float = rule.CFAR_SIGMA_FLOOR,
) -> np.ndarray:
    """Frozen S-CFAR-P2 statistic for one polarisation (section 4 [A1]), on the pooled grid.

    J = (integer 3 x 3 box sum) / 9; P = pool x pool block maximum of J; mu, var from float64
    ring sums of P and P^2 over the outer x outer ring with a guard x guard guard (pooled
    pixels, BORDER_REFLECT_101 on the pooled grid); z = (P - mu) / max(sigma, 1).
    Returns float32 of shape (H / pool, W / pool).

    Arithmetic: the ring sums are taken over X = 9 P, which is integer valued for uint8 input,
    so every box sum of X and X^2 is an exact integer in float64 (at most 961 * 2295^2, far
    below 2^53) whatever the summation order; then mu = (S_31(X) - S_17(X)) / (9 * 672) and
    E[P^2] = (S_31(X^2) - S_17(X^2)) / (81 * 672). This is the formula of the rule, evaluated
    without order-dependent rounding, so strips of any height give bit-identical results."""
    X = block_max(box3_sum(plane), pool).astype(np.float64)  # 9 P
    n_ring = outer * outer - guard * guard
    mu = box_sum(X, outer)
    mu -= box_sum(X, guard)
    mu /= 9.0 * n_ring
    X2 = X * X
    var = box_sum(X2, outer)
    var -= box_sum(X2, guard)
    del X2
    var /= 81.0 * n_ring
    var -= mu * mu
    np.maximum(var, 0.0, out=var)
    np.sqrt(var, out=var)
    np.maximum(var, sigma_floor, out=var)
    X /= 9.0  # P
    X -= mu
    X /= var
    return X.astype(np.float32)


def pooled_halo(pool: int = rule.CFAR_POOL, outer: int = rule.CFAR_P2_OUTER) -> int:
    """Rows of halo that make S-CFAR-P2 strips exact: pool * (outer // 2 + 1) = 32."""
    return pool * (outer // 2 + 1)


def pooled_z_strips(plane: np.ndarray, strip_rows: int = rule.CFAR_STRIP_ROWS, halo: int = rule.CFAR_HALO,
                    pool: int = rule.CFAR_POOL) -> np.ndarray:
    """S-CFAR-P2 z of a whole plane on the pooled grid, computed in row strips (equals ``pooled_z``)."""
    _check_pooled_strips(strip_rows, halo, pool)
    H, W = plane.shape
    out = np.empty((H // pool, W // pool), dtype=np.float32)
    for r0, r1, a0, a1 in iter_strips(H, strip_rows, halo):
        z = pooled_z(plane[a0:a1], pool)
        out[r0 // pool : r1 // pool] = z[(r0 - a0) // pool : (r1 - a0) // pool]
    return out


def _check_pooled_strips(strip_rows: int, halo: int, pool: int = rule.CFAR_POOL) -> None:
    if strip_rows % rule.CFAR_STRIP_MULTIPLE:
        raise ValueError(f"strip height must be a multiple of {rule.CFAR_STRIP_MULTIPLE} rows")
    if halo < pooled_halo(pool) or halo % pool:
        raise ValueError(f"halo must be a multiple of {pool} and >= {pooled_halo(pool)} rows")


# ------------------------------------------------------------------ version 1.0 statistic (descriptive G1 form)


def two_param_radius(outer: int = rule.CFAR_V1_OUTER, pre: int = rule.CFAR_PRE_BOX) -> int:
    return outer // 2 + pre // 2


def two_param_z(
    plane: np.ndarray,
    outer: int = rule.CFAR_V1_OUTER,
    guard: int = rule.CFAR_V1_GUARD,
    pre: int = rule.CFAR_PRE_BOX,
    sigma_floor: float = rule.CFAR_SIGMA_FLOOR,
) -> np.ndarray:
    """Version 1.0 two-parameter CFAR statistic z for one polarisation, at full resolution.

    I = plane as float32; J = 3 x 3 box mean (BORDER_REFLECT_101);
    mu, var from float64 ring sums of J and J^2 over the 61 x 61 ring with a
    31 x 31 guard; z = (J - mu) / max(sigma, 1). Returns float32. Since rule
    version 2.0 this is used only for the descriptive version 1.0 form of G1."""
    I = np.ascontiguousarray(plane, dtype=np.float32)
    J = cv2.blur(I, (pre, pre), borderType=BORDER).astype(np.float64)
    return _ring_z(J, outer, guard, sigma_floor)


def two_param_z_strips(
    plane: np.ndarray, strip_rows: int = rule.CFAR_V1_STRIP_ROWS, halo: int = rule.CFAR_HALO
) -> np.ndarray:
    """Version 1.0 z of a whole plane, computed in strips (equals ``two_param_z``)."""
    return apply_in_strips(two_param_z, plane, strip_rows, halo, radius=two_param_radius())


def gaussian_threshold(pfa: float) -> float:
    """Nominal-Pfa threshold of the two-parameter CFAR under a Gaussian model."""
    return float(stats.norm.isf(pfa))


# ------------------------------------------------------------------ block maxima and cell scores

STATISTICS = ("p2", "v1")  # "p2": frozen S-CFAR-P2 [A1]; "v1": version 1.0 statistic (descriptive G1 form)


def _strip_block_max(planes: dict, keys: tuple, block: int, statistic: str, r0: int, r1: int, a0: int, a1: int):
    """Per-block (block x block px) maxima of z over one strip, for every key ("max", "vv", "vh")."""
    if statistic == "p2":
        f = rule.CFAR_POOL
        fn = pooled_z
    else:
        f = 1
        fn = two_param_z
    bp = block // f  # z pixels per block side
    zs = {}
    for p in ("vv", "vh"):
        if p in planes and (p in keys or "max" in keys):
            zs[p] = fn(planes[p][a0:a1])[(r0 - a0) // f : (r1 - a0) // f]
    if "max" in keys:
        zs["max"] = np.maximum(zs["vv"], zs["vh"])
    nb_r, nb_c = (r1 - r0) // block, zs[keys[0]].shape[1] // bp
    return r0 // block, {k: zs[k].reshape(nb_r, bp, nb_c, bp).max(axis=(1, 3)) for k in keys}


def block_max_z(
    vv: Optional[np.ndarray],
    vh: Optional[np.ndarray],
    geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
    strip_rows: int = rule.CFAR_STRIP_ROWS,
    halo: int = rule.CFAR_HALO,
    pols: Optional[tuple] = None,
    workers: int = 1,
    statistic: str = "p2",
) -> dict:
    """Maximum of z over every 16 x 16 block, for pol in ("max", "vv", "vh").

    statistic "p2" (default): the frozen S-CFAR-P2 z (a 16 px block is 8 x 8 pooled pixels);
    "v1": the version 1.0 z (descriptive G1 form only). The exclusion mask E of section 3 is
    defined on the same block grid, so the S-CFAR score of any cell (a union of blocks) follows
    from these block maxima (``cell_scores``). This separates the CFAR pass from the land mask,
    so both can run at the same time. workers > 1 processes strips in a thread pool (numpy and
    OpenCV release the GIL); results do not depend on the order or on the strip height."""
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}")
    planes = {k: v for k, v in (("vv", vv), ("vh", vh)) if v is not None}
    if not planes:
        raise ValueError("no plane given")
    if pols is None:
        pols = ("max", "vv", "vh") if len(planes) == 2 else tuple(planes)
    pols = tuple(p.lower() for p in pols)
    for p in pols:
        need = ("vv", "vh") if p == "max" else (p,)
        if any(n not in planes for n in need):
            raise ValueError(f"pol={p!r} needs planes that were not given")
    H, W = next(iter(planes.values())).shape
    if (H, W) != (geom.H, geom.W):
        raise ValueError(f"plane shape {(H, W)} does not match geometry {(geom.H, geom.W)}")
    if strip_rows % geom.block:
        raise ValueError("strip_rows must be a multiple of the block size")
    if statistic == "p2":
        _check_pooled_strips(strip_rows, halo)
        if geom.block % rule.CFAR_POOL:
            raise ValueError("block size must be a multiple of the pooling factor")
    elif two_param_radius() > halo:
        raise ValueError("halo smaller than the CFAR radius")
    out = {k: np.empty((geom.block_rows, geom.block_cols), dtype=np.float32) for k in pols}
    jobs = list(iter_strips(H, strip_rows, halo))
    run = lambda j: _strip_block_max(planes, pols, geom.block, statistic, *j)  # noqa: E731
    if workers <= 1:
        results = list(map(run, jobs))
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(run, jobs))
    for b0, part in results:
        for k in pols:
            out[k][b0 : b0 + part[k].shape[0]] = part[k]
    return out


def cell_scores(bmax: np.ndarray, excl_blocks: Optional[np.ndarray], geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
                cell: Optional[int] = None, ak: Optional[np.ndarray] = None) -> np.ndarray:
    """S-CFAR cell scores from block maxima (section 4 [A1]): +inf for always-kept cells (``ak``),
    otherwise the maximum over the cell's blocks outside E (-inf if none: a no-sea cell, or any
    fully excluded cell when no AK flags are given, as in version 1.0)."""
    cell = geom.unit if cell is None else cell
    if geom.H % cell or geom.W % cell or cell % geom.block:
        raise ValueError("cell size must divide the scene and be a multiple of the block size")
    b = np.asarray(bmax, dtype=np.float64).copy()
    if excl_blocks is not None:
        b[excl_blocks] = -np.inf
    f = cell // geom.block
    s = b.reshape(geom.H // cell, f, geom.W // cell, f).max(axis=(1, 3))
    if ak is not None:
        ak = np.asarray(ak, dtype=bool)
        if ak.shape != s.shape:
            raise ValueError("AK flags must have one entry per cell")
        s[ak] = np.inf
    return s


def unit_max_scores_multi(
    vv: np.ndarray,
    vh: Optional[np.ndarray],
    excl_blocks: Optional[np.ndarray],
    geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
    strip_rows: int = rule.CFAR_STRIP_ROWS,
    halo: int = rule.CFAR_HALO,
    cell: Optional[int] = None,
    pols: Optional[tuple] = None,
    workers: int = 1,
    statistic: str = "p2",
    ak: Optional[np.ndarray] = None,
) -> dict:
    """S-CFAR cell scores (section 4): max of z over the cell's blocks outside E, +inf for AK cells.

    pols: any of "max" (z = max(z_VV, z_VH), primary), "vv", "vh" (ablations); default all
    three ("vv" only when vh is None, contingent C1). Returns {pol: float64 (H / cell, W / cell)}."""
    bm = block_max_z(vv, vh, geom, strip_rows, halo, pols, workers, statistic)
    return {k: cell_scores(v, excl_blocks, geom, cell, ak) for k, v in bm.items()}


def unit_max_scores(
    vv: Optional[np.ndarray],
    vh: Optional[np.ndarray],
    excl_blocks: Optional[np.ndarray],
    geom: rule.Geometry = rule.DEFAULT_GEOMETRY,
    pol: str = "max",
    strip_rows: int = rule.CFAR_STRIP_ROWS,
    halo: int = rule.CFAR_HALO,
    cell: Optional[int] = None,
    workers: int = 1,
    statistic: str = "p2",
    ak: Optional[np.ndarray] = None,
) -> np.ndarray:
    """S-CFAR scores for one pol ("max" primary, "vv" / "vh" ablations); see unit_max_scores_multi."""
    return unit_max_scores_multi(vv, vh, excl_blocks, geom, strip_rows, halo, cell, (pol.lower(),), workers,
                                 statistic, ak)[pol.lower()]


# ------------------------------------------------------------------ CA-CFAR


def ca_threshold_factor(pfa: float, n_ref: int, looks: float = 1.0) -> float:
    """Exact CA-CFAR factor T: P(X > T * mean_ref) = pfa for i.i.d. gamma(L) cells."""
    return float(stats.f.isf(pfa, 2.0 * looks, 2.0 * n_ref * looks))


def ca_threshold_factor_known_mean(pfa: float, looks: float = 1.0) -> float:
    """Asymptotic factor (mean known exactly): P(X > T * mu) = pfa, X ~ gamma(L, mu/L)."""
    return float(stats.gamma.isf(pfa, looks, scale=1.0 / looks))


def ca_cfar_ratio(intensity: np.ndarray, outer: int, guard: int) -> np.ndarray:
    """X / mean of the ring cells (linear intensity). Exceedance: ratio > T."""
    x = np.asarray(intensity, dtype=np.float64)
    mu = ring_mean(x, outer, guard)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x / mu).astype(np.float32)


# ------------------------------------------------------------------ OS-CFAR


def os_log_pfa(T: float, n_ref: int, k: int, looks: float = 1.0) -> float:
    """log Pfa of OS-CFAR (k-th order statistic of n_ref cells, factor T)."""
    if not 1 <= k <= n_ref:
        raise ValueError("need 1 <= k <= n_ref")
    if looks == 1.0:
        i = np.arange(k, dtype=np.float64)
        return float(np.sum(np.log(n_ref - i) - np.log(n_ref - i + T)))
    dist = stats.gamma(looks, scale=1.0 / looks)
    log_c = special.gammaln(n_ref + 1) - special.gammaln(k) - special.gammaln(n_ref - k + 1)
    u_lo, u_mid, u_hi = stats.beta.ppf([1e-15, 0.5, 1 - 1e-15], k, n_ref - k + 1)
    z_lo, z_mid, z_hi = dist.ppf([u_lo, u_mid, u_hi])
    # density of Z_(k) times P(X > T z), with a scale factor to keep quad in range
    def log_dens(z):
        return log_c + (k - 1) * dist.logcdf(z) + (n_ref - k) * dist.logsf(z) + dist.logpdf(z)

    shift = float(log_dens(z_mid) + dist.logsf(T * z_mid))
    if not np.isfinite(shift):
        return -np.inf
    val, _ = integrate.quad(lambda z: np.exp(log_dens(z) + dist.logsf(T * z) - shift), z_lo, z_hi,
                            points=[z_mid], epsabs=0.0, epsrel=1e-11, limit=400)
    return float(np.log(val) + shift) if val > 0 else -np.inf


def os_pfa(T: float, n_ref: int, k: int, looks: float = 1.0) -> float:
    """Pfa of OS-CFAR. Exponential clutter: closed form (Rohling 1983); gamma
    clutter with L looks: quadrature over the density of the k-th order statistic."""
    return float(np.exp(os_log_pfa(T, n_ref, k, looks)))


def os_threshold_factor(pfa: float, n_ref: int, k: int, looks: float = 1.0) -> float:
    """Solve os_pfa(T) = pfa for T."""
    target = np.log(pfa)
    f = lambda t: os_log_pfa(t, n_ref, k, looks) - target
    hi = 1.0
    while f(hi) > 0:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError("no OS-CFAR factor found")
    return float(optimize.brentq(f, 0.0 if looks == 1.0 else 1e-12, hi, xtol=1e-12, rtol=1e-12, maxiter=500))


def ring_mask(outer: int, guard: int) -> np.ndarray:
    m = np.ones((outer, outer), dtype=bool)
    g0 = (outer - guard) // 2
    m[g0 : g0 + guard, g0 : g0 + guard] = False
    return m


def os_background(
    intensity: np.ndarray, outer: int, guard: int, k: int, chunk_rows: int = 64
) -> np.ndarray:
    """k-th smallest value (1-based) of the ring cells around every pixel.

    uint8 input: exact histogram method (one box count per grey level, early
    exit), suitable for scene strips. Float input: exact partition over a
    sliding-window view, chunked by rows; meant for small images and tests.
    Border: BORDER_REFLECT_101 for both methods.
    """
    n_ref = outer * outer - guard * guard
    if not 1 <= k <= n_ref:
        raise ValueError("need 1 <= k <= n_ref")
    x = np.asarray(intensity)
    if x.dtype == np.uint8:
        out = np.full(x.shape, 255, dtype=np.uint8)
        found = np.zeros(x.shape, dtype=bool)
        cnt = np.zeros(x.shape, dtype=np.float64)
        for v in range(256):
            ind = (x == v).astype(np.float32)
            if not ind.any():
                continue
            cnt += box_sum(ind, outer) - box_sum(ind, guard)
            newly = (~found) & (cnt >= k - 0.5)
            out[newly] = v
            found |= newly
            if found.all():
                break
        return out
    r = outer // 2
    xf = np.asarray(x, dtype=np.float64)
    pad = np.pad(xf, r, mode="reflect")
    mask = ring_mask(outer, guard)
    out = np.empty(xf.shape, dtype=np.float64)
    view = np.lib.stride_tricks.sliding_window_view(pad, (outer, outer))
    for y0 in range(0, xf.shape[0], chunk_rows):
        y1 = min(xf.shape[0], y0 + chunk_rows)
        vals = view[y0:y1][:, :, mask]  # (rows, W, n_ref)
        out[y0:y1] = np.partition(vals, k - 1, axis=-1)[..., k - 1]
    return out


def os_cfar_ratio(intensity: np.ndarray, outer: int, guard: int, k: int) -> np.ndarray:
    """X / (k-th order statistic of the ring). Exceedance: ratio > T."""
    bg = os_background(intensity, outer, guard, k).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.asarray(intensity, dtype=np.float64) / bg).astype(np.float32)


def default_os_rank(n_ref: int) -> int:
    """Conventional OS-CFAR rank k = round(0.75 N)."""
    return int(round(0.75 * n_ref))


# ------------------------------------------------------------------ dual polarisation


def dual_pol(stat_fn: Callable[[np.ndarray], np.ndarray], vv: np.ndarray, vh: Optional[np.ndarray],
             strip_rows: int = rule.CFAR_STRIP_ROWS, radius: Optional[int] = None) -> dict:
    """Apply a per-plane CFAR statistic to VV, VH and their pixel-wise maximum, in strips.

    stat_fn must be normalised per polarisation (z-score or X / background), so that the
    maximum of the two is meaningful. radius: the statistic's support radius; the halo is
    set to it, so strips equal a whole-image computation."""
    halo = rule.CFAR_HALO if radius is None else radius
    out = {"vv": apply_in_strips(stat_fn, vv, strip_rows, halo, radius=radius)}
    if vh is not None:
        out["vh"] = apply_in_strips(stat_fn, vh, strip_rows, halo, radius=radius)
        out["max"] = np.maximum(out["vv"], out["vh"])
    return out


# ------------------------------------------------------------------ helpers


def exceedance_rate(stat: np.ndarray, threshold: float, valid: Optional[np.ndarray] = None) -> float:
    s = stat if valid is None else stat[valid]
    return float(np.mean(s > threshold))


def log_pfa_ratio(realised: float, nominal: float) -> float:
    """log10(realised / nominal); -inf when no exceedance was observed."""
    if realised <= 0:
        return -np.inf
    return float(np.log10(realised / nominal))


__all__ = [
    "iter_strips",
    "apply_in_strips",
    "box_sum",
    "ring_mean",
    "box3_sum",
    "block_max",
    "pooled_z",
    "pooled_z_strips",
    "pooled_halo",
    "two_param_z",
    "two_param_z_strips",
    "two_param_radius",
    "gaussian_threshold",
    "unit_max_scores",
    "unit_max_scores_multi",
    "block_max_z",
    "cell_scores",
    "ca_threshold_factor",
    "ca_threshold_factor_known_mean",
    "ca_cfar_ratio",
    "os_pfa",
    "os_log_pfa",
    "os_threshold_factor",
    "os_background",
    "os_cfar_ratio",
    "default_os_rank",
    "ring_mask",
    "exceedance_rate",
    "dual_pol",
    "log_pfa_ratio",
]
