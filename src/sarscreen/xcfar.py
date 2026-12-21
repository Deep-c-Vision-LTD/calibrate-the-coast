"""xView3 form of S-CFAR (ANALYSIS_RULE_v4.md sections 3 and 4; Amendment 2, validity as amended by
Amendment 3).

Statistic (section 4, steps 1 to 4), for p in {VV, VH}, on the padded scene (section 1):

1. d_p = clipped dB plane, v = validity (both bands finite and not -32768 and not both at or below
   -49.9 dB, the floor rule of section 3 in rule version 4.0; VV alone under contingent C1). w_p = 10^(d_p / 10) on valid pixels and 0 elsewhere; S3w_p and S3v are 3 x 3 box
   sums (BORDER_REFLECT_101); J_p = S3w_p / S3v in linear power where S3v >= 1, undefined where
   S3v = 0. J is therefore defined at an invalid pixel that has a valid neighbour (AMENDMENT_2.md G2).
2. Pooled grid (H' / 2) x (W' / 2): pooled pixel (i, j) covers rows 2i, 2i + 1 and columns 2j, 2j + 1;
   it is valid iff J_p is defined at one of its four pixels; P_p = 10 log10 of the maximum of J_p over
   its pixels where J_p is defined (the 2 x 2 maximum in power, then one logarithm).
3. Masked ring on the pooled grid: q = pooled validity, outer square 31, guard square 17 (672 cells),
   float64 box sums with BORDER_REFLECT_101: n_q = S31(q) - S17(q), mu = (S31(qP) - S17(qP)) / n_q,
   var = (S31(qP^2) - S17(qP^2)) / n_q - mu^2, sigma = sqrt(max(var, 0)).
4. z_p = (P_p - mu_p) / max(sigma_p, 0.1) at valid pooled pixels with n_q >= 336, -inf elsewhere.

Validity is joint, so q and n_q are shared by VV and VH. z = max(z_VV, z_VH); b(beta) = maximum of z
over the 8 x 8 pooled pixels of 16 px block beta. Ablations (section 4): z_VV only, z_VH only, and
the dB-domain J (step 1 with J = box(v d) / S3v in dB, step 2 with the 2 x 2 maximum in dB; steps 3
and 4 unchanged), taken as the dual-pol maximum like the primary statistic. Keys of the block-maxima
dictionaries are ``rule_v3.CFAR_STATISTICS`` ("max", "vv", "vh", "db"); screen keys follow
``rule_v3.CFAR_SCREEN_OF_STATISTIC``.

Section 3 (visible blocks, AK, no-sea; AMENDMENT_2.md G1): E = (L union N) dilated by 3 x 3; a block
is visible iff it is not in E and its block maximum is finite; n_sea = blocks not in L union N,
n_vis = visible blocks; a cell is AK iff n_sea > 0 and n_vis < n_sea / 2, no-sea iff n_sea = 0; cell
score +inf (AK), -inf (no-sea), otherwise the maximum over its visible blocks (finite).

Strips (section 4): row strips of the padded scene whose height is a multiple of 16 rows (the last
strip may be shorter), a 32-row halo above and below, 10 threads. The halo covers the support of the
statistic (31 rows on each side of the strip's output rows: the ring radius of 15 pooled pixels is
30 px, plus 1 px of the 3 x 3 box, on the 2 x 2 pooled grid), and it is even, so the pooling grid of
a strip coincides with that of the scene. Planes stay unpadded in memory
(NaN at invalid pixels, xview3_dev/INTERFACES.md section 2); each strip is padded virtually to W'
columns (and to H' rows at the bottom), so the result equals the computation on the explicitly
padded (H', W') arrays. Inside a strip the full-resolution stage runs in row chunks with a 1-row halo
(memory only; the pooled values are those of the whole strip). Box sums of the ring use float64 as the
rule states. Strip results equal the full computation to within the rule's 1e-4 (``tests/test_xcfar.py``);
bit-identity is not claimed (section 4: the version 2.0 uint8 path's bit-identity does not carry over
to float input). z is float32, whose spacing is 2^-13 = 1.2e-4 from |z| = 1,024 on, so the absolute
1e-4 is a meaningful check only below that: the strip test asserts that its crop stays below it, and
comparisons at larger |z| (bright pixels on a floored sigma) are relative (1e-6 |z|).

Large values (valid values have no upper clip in section 3). The 3 x 3 sums of step 1 are summed
directly from their nine terms in float64 (``_box3``, cv2.sepFilter2D); cv2.boxFilter keeps a running
column sum, in which a very bright pixel leaves a rounding residue in the sums of every later row (a
1e30 power value beside 1e-5 values loses two thirds of later sums). A chunk whose valid values are
all at most ``_DIRECT_POWER_MAX_DB`` (60 dB) forms w = 10^(d / 10) in float32: the float32
rounding of d ln(10) / 10 keeps P within 2.4e-6 dB of the exact value up to 60 dB (checked over
[-50, 60] dB in steps of 1 / 4,096 dB), so z is within about 5e-5 of it at the sigma floor. A chunk
with a larger valid value uses the exact log-domain form in float64 (``_log_mean_db``: local maximum
m, 10 log10 J = m + 10 log10(sum of 10^((d - m) / 10) / S3v)), in which no power is formed, so
nothing overflows; the two forms agree to within that 5e-5 where a strip and the full computation
take different forms for the same pixel. Valid values up to ``MAX_VALID_DB`` = 65,504 dB, the largest finite
float16 value (the xView3 rasters are float16, AMENDMENT_2.md), are therefore computed as the rule
defines them; a valid value above it (possible only in float32 planes) or a non-finite value at a pixel
marked valid raises ValueError naming the value and the bound, because the float64 ring sums of
P^2 are verified only up to that bound.

Everything here is a pure array function: no file access, no global state, threads only through the
explicit ``workers`` argument (which never changes a result).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import calibrate, cfar, rule_v3, rule_v4, seamask
from .xtypes import CfarResult, SceneGeometry

_BORDER = getattr(cv2, rule_v3.CFAR_BORDER)  # s4.1, s4.3: BORDER_REFLECT_101 (the same value as cfar.BORDER)
_LN10_OVER_10_F64 = float(np.log(10.0) / 10.0)
_LN10_OVER_10 = np.float32(_LN10_OVER_10_F64)  # w = 10^(d / 10) = exp(d ln(10) / 10)
_CLIP = np.float32(rule_v3.DB_CLIP_FLOOR)  # s3: valid values below -50 dB are set to -50 dB
_NODATA = np.float32(rule_v3.NODATA_VALUE)  # s3: -32768 is invalid
# s3 floor rule (ANALYSIS_RULE_v4.md, [A3]): VV and VH both at or below -49.9 dB is invalid (VV alone under C1).
# A Python float: NumPy compares a float32 plane with it in float32, a float64 plane exactly (same validity).
_VALIDITY_FLOOR = rule_v4.VALIDITY_FLOOR_DB
DOMAINS = ("linear", "db")  # s4 step 1: the primary linear-power J and the dB-domain ablation
_CHUNK_PX_ROWS = 128  # implementation only: rows of the full-resolution stage per chunk (even; memory bound)
# Largest valid clipped dB value accepted: the largest finite float16 value (65,504 dB). Every value of a
# float16 raster is accepted; above it (float32 planes only) ValueError (module docstring, "Large values").
MAX_VALID_DB = float(np.finfo(np.float16).max)
# Implementation only: chunks whose valid values are all <= this form w in float32 (P within 2.4e-6 dB
# of the exact value); a chunk with a larger valid value takes the exact log-domain path (float64).
_DIRECT_POWER_MAX_DB = 60.0
_ONES3 = np.ones(rule_v3.CFAR_PRE_BOX, dtype=np.float64)  # separable 3 x 3 box kernel


# ------------------------------------------------------------------ small helpers


def _box(x: np.ndarray, k: int, dst: Optional[np.ndarray] = None) -> np.ndarray:
    """Unnormalised k x k box sum in float64, centred, BORDER_REFLECT_101 (as cfar.box_sum).

    float32, float64 and uint8 inputs are summed in a float64 or exact integer accumulator by OpenCV."""
    if k % 2 != 1:
        raise ValueError("box size must be odd")
    return cv2.boxFilter(np.ascontiguousarray(x), cv2.CV_64F, (k, k), dst=dst, normalize=False, borderType=_BORDER)


def _box3(x: np.ndarray) -> np.ndarray:
    """Step 1 3 x 3 box sum in float64, centred, BORDER_REFLECT_101, every output summed directly from
    its nine terms (cv2.sepFilter2D with unit kernels: three-term row sums in float64, then three-term
    column sums). No output depends on a value outside its window, unlike the running column sum of
    cv2.boxFilter, so a very bright pixel cannot leave a rounding residue in the sums of later rows."""
    return cv2.sepFilter2D(np.ascontiguousarray(x), cv2.CV_64F, _ONES3, _ONES3, borderType=_BORDER)


def _count3(valid: np.ndarray) -> np.ndarray:
    """S3v: 3 x 3 box count of valid pixels (exact integers 0..9, float32)."""
    v8 = np.ascontiguousarray(valid, dtype=bool).view(np.uint8)
    return cv2.boxFilter(v8, cv2.CV_32F, (3, 3), normalize=False, borderType=_BORDER)


def _ring_count(q: np.ndarray, outer: int, guard: int) -> np.ndarray:
    """n_q = S_outer(q) - S_guard(q): float64 box sums of the 0/1 indicator (an integer accumulator, so
    every count is exact)."""
    q8 = np.ascontiguousarray(q, dtype=bool).view(np.uint8)
    n = _box(q8, outer)
    n -= _box(q8, guard)
    return n


def _validity(vv: np.ndarray, vh: Optional[np.ndarray]) -> np.ndarray:
    """s3 joint validity (rule version 4.0): finite and not -32768 in VV and VH, and not both at or below
    -49.9 dB (the floor rule; VV alone when vh is None, contingent C1: finite, not -32768 and above
    -49.9 dB).

    Planes prepared by the decode stage carry NaN at every invalid pixel, so this is isfinite(vv) there.
    On raw planes the floor test gives the same validity: a clipped value is at or below -49.9 dB iff
    its raw value was, so the test is idempotent under the clip."""
    v = np.isfinite(vv)
    v &= vv != _NODATA
    if vh is not None:
        v &= np.isfinite(vh)
        v &= vh != _NODATA
        v &= ~((vv <= _VALIDITY_FLOOR) & (vh <= _VALIDITY_FLOOR))
    else:
        v &= ~(vv <= _VALIDITY_FLOOR)
    return v


def _padded_rows(plane: np.ndarray, y0: int, y1: int, Wp: int) -> np.ndarray:
    """Rows [y0, y1) of the virtually padded plane as float32 (y1 - y0, Wp); NaN outside the raster."""
    H, W = plane.shape
    out = np.empty((y1 - y0, Wp), dtype=np.float32)
    n = max(0, min(y1, H) - y0)
    if n:
        out[:n, :W] = plane[y0 : y0 + n]
        out[:n, W:] = np.nan
    out[n:] = np.nan
    return out


def _check_ring(outer: int, guard: int, min_valid: int, sigma_floor: float) -> None:
    if outer % 2 != 1 or guard % 2 != 1 or not 0 < guard < outer:
        raise ValueError("outer and guard must be odd with 0 < guard < outer")
    if not 0 < min_valid <= outer * outer - guard * guard:
        raise ValueError("min_valid must lie in 1..number of ring cells")
    if not sigma_floor > 0:
        raise ValueError("sigma_floor must be > 0")


def _check_even(shape: Tuple[int, ...]) -> None:
    if len(shape) != 2 or shape[0] % rule_v3.CFAR_POOL or shape[1] % rule_v3.CFAR_POOL or 0 in shape:
        raise ValueError(f"plane shape {shape} must be 2-D with even, positive sides (2 x 2 pooling)")


def _check_statistics(statistics: Sequence[str], vv_only: bool) -> Tuple[str, ...]:
    """Validate a statistics selection: a non-empty subset of rule_v3.CFAR_STATISTICS, no repeats."""
    if isinstance(statistics, str):
        statistics = (statistics,)
    stats = tuple(statistics)
    if not stats:
        raise ValueError("no statistic requested")
    unknown = [s for s in stats if s not in rule_v3.CFAR_STATISTICS]
    if unknown:
        raise ValueError(f"unknown statistics {unknown}; allowed {rule_v3.CFAR_STATISTICS}")
    if len(set(stats)) != len(stats):
        raise ValueError("repeated statistic")
    if vv_only and "vh" in stats:
        raise ValueError('statistic "vh" needs the VH plane (not available under contingent C1)')
    return stats


def _parts_needed(stats: Tuple[str, ...], vv_only: bool) -> Tuple[Tuple[str, str], ...]:
    """(band, domain) z planes needed for the requested statistics, in a fixed order."""
    need = []
    if "max" in stats or "vv" in stats:
        need.append(("vv", "linear"))
    if ("max" in stats and not vv_only) or "vh" in stats:
        need.append(("vh", "linear"))
    if "db" in stats:
        need.append(("vv", "db"))
        if not vv_only:
            need.append(("vh", "db"))
    return tuple(need)


def _combine(parts: Mapping[Tuple[str, str], np.ndarray], stats: Tuple[str, ...], vv_only: bool
             ) -> Dict[str, np.ndarray]:
    """Statistics from per-band z planes or block maxima: "max" = max(VV, VH) of the linear z
    ("vv" under C1), "vv", "vh" = single bands, "db" = max(VV, VH) of the dB-domain z (VV under C1).
    The maximum commutes with block maxima, so the same combination serves both levels."""
    out: Dict[str, np.ndarray] = {}
    for s in stats:
        if s == "max":
            out[s] = parts[("vv", "linear")].copy() if vv_only else np.maximum(parts[("vv", "linear")],
                                                                              parts[("vh", "linear")])
        elif s == "vv":
            out[s] = parts[("vv", "linear")].copy()
        elif s == "vh":
            out[s] = parts[("vh", "linear")].copy()
        else:  # "db"
            out[s] = parts[("vv", "db")].copy() if vv_only else np.maximum(parts[("vv", "db")], parts[("vh", "db")])
    return out


# ------------------------------------------------------------------ steps 1 and 2: pooled plane


def _log_mean_db(x: np.ndarray, den: np.ndarray, undefined: np.ndarray, i0: int, i1: int) -> np.ndarray:
    """10 log10 J of step 1 (float64, dB) on rows [i0, i1) of a chunk, in exact log-domain form; -inf
    where J is undefined.

    x: clipped dB values with -inf at invalid pixels (the chunk with its halo rows); den = max(S3v, 1)
    and undefined = (S3v == 0) on rows [i0, i1). With m the largest valid value of the pixel's 3 x 3
    window (BORDER_REFLECT_101, as every box sum here: numpy "reflect" padding), J = 10^(m / 10) s / S3v
    with s = sum over the window's valid pixels of 10^((d - m) / 10), 1 <= s <= 9, so
    10 log10 J = m + 10 log10(s / S3v). No power is formed, so no valid value overflows (or makes the
    other terms underflow to a wrong zero); it equals the direct form to float64 rounding."""
    w = x.shape[1]
    xp = np.pad(np.asarray(x, dtype=np.float64), 1, mode="reflect")
    win = [xp[i0 + dy : i1 + dy, dx : dx + w] for dy in range(3) for dx in range(3)]  # views
    m = win[0].copy()
    for t in win[1:]:
        np.maximum(m, t, out=m)  # -inf where the window holds no valid pixel (J undefined)
    s = np.zeros_like(m)
    tmp = np.empty_like(m)
    with np.errstate(invalid="ignore"):  # -inf - (-inf) only where J is undefined; set to -inf below
        for t in win:
            np.subtract(t, m, out=tmp)  # <= 0; -inf at invalid pixels, whose term exp(-inf) is 0
            tmp *= _LN10_OVER_10_F64
            np.exp(tmp, out=tmp)
            s += tmp
        s /= den
        LJ = np.log10(s, out=s)
    LJ *= 10.0
    LJ += m
    np.copyto(LJ, -np.inf, where=undefined)
    return LJ


def _pooled_rows(d: np.ndarray, valid: np.ndarray, den: np.ndarray, undefined: np.ndarray, q: np.ndarray,
                 i0: int, i1: int, domain: str, name: str = "d") -> np.ndarray:
    """P (float64, NaN where q is False) for the pooled rows of input rows [i0, i1) of a chunk.

    d, valid: the chunk with its halo rows (the 3 x 3 box sums see them); den = max(S3v, 1),
    undefined = (S3v == 0) and q: already restricted to rows [i0, i1). name: the band, for messages.
    Valid values must be finite and at most MAX_VALID_DB (ValueError otherwise); the linear domain
    takes the float32 power path when every valid value of the chunk is at most _DIRECT_POWER_MAX_DB and
    the exact log-domain path otherwise (module docstring, "Large values")."""
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    x = np.maximum(d, _CLIP)  # float32 copy; NaN (invalid) stays NaN
    np.copyto(x, np.float32(-np.inf), where=~valid)  # invalid pixels: -inf, so w = exp(-inf) = 0
    top = float(x.max()) if x.size else -np.inf  # largest valid value (-inf without one); NaN if a valid pixel is NaN
    if not top <= MAX_VALID_DB:
        what = "a non-finite value" if not np.isfinite(top) else f"{top:.7g} dB"
        raise ValueError(f"S-CFAR: a valid pixel of {name} holds {what}; valid values must be finite and at most "
                         f"{MAX_VALID_DB:g} dB (the largest finite float16 value, the largest value the statistic "
                         "is verified for). Stop: check the decode and the G0-X item 8 value counts.")
    if domain == "linear" and top > _DIRECT_POWER_MAX_DB:
        P = np.ascontiguousarray(cfar.block_max(_log_mean_db(x, den, undefined, i0, i1), rule_v3.CFAR_POOL))
    elif domain == "linear":
        x *= _LN10_OVER_10
        np.exp(x, out=x)  # w = 10^(d / 10): 0 at invalid pixels, at most 1e6 at valid ones
        J = _box3(x)[i0:i1]
        del x
        J /= den
        np.copyto(J, 0.0, where=undefined)  # defined J is > 0 (w >= 10^-5), so 0 marks "undefined"
        Jm = cfar.block_max(J, rule_v3.CFAR_POOL)
        with np.errstate(divide="ignore"):
            P = np.log10(Jm)
        P *= 10.0
    else:
        np.copyto(x, np.float32(0.0), where=~valid)  # v d = 0 on invalid pixels
        J = _box3(x)[i0:i1]
        del x
        J /= den
        np.copyto(J, -np.inf, where=undefined)
        P = np.ascontiguousarray(cfar.block_max(J, rule_v3.CFAR_POOL))
    np.copyto(P, np.nan, where=~q)
    return P


def pooled_plane(d: np.ndarray, valid: np.ndarray, domain: str = "linear") -> Tuple[np.ndarray, np.ndarray]:
    """Section 4 steps 1 and 2 on one padded strip or plane (h, w even).

    d: clipped dB values (float32; values at invalid pixels are ignored, values below -50 dB are
    clipped again, which leaves prepared planes unchanged); valid: bool, the pixel validity of
    section 3. "linear" (primary): J = S3w / S3v with w = 10^(d / 10) on valid pixels and 0 elsewhere,
    P = 10 log10 of the 2 x 2 maximum of J where defined. "db" (ablation): J = box(v d) / S3v in dB,
    P = the 2 x 2 maximum of J where defined. Box sums: 3 x 3, BORDER_REFLECT_101 at the array edges.

    Returns (P, q): P float64 (h / 2, w / 2), NaN where the pooled pixel is not valid; q bool, pooled
    validity (J defined at one of the four pixels, AMENDMENT_2.md G2)."""
    d = np.asarray(d, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if d.shape != valid.shape:
        raise ValueError("d and valid must have the same shape")
    _check_even(d.shape)
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    s3v = _count3(valid)
    q = cfar.block_max(s3v > 0, rule_v3.CFAR_POOL)
    P = _pooled_rows(d, valid, np.maximum(s3v, np.float32(1.0)), s3v == 0, q, 0, d.shape[0], domain)
    return P, np.ascontiguousarray(q)


# ------------------------------------------------------------------ steps 3 and 4: masked ring


def _ring_z(P: np.ndarray, q: np.ndarray, n_q: np.ndarray, outer: int, guard: int, min_valid: int,
            sigma_floor: float, rows: slice = slice(None)) -> np.ndarray:
    """z (float32) on ``rows`` of the pooled grid; -inf where q is False or n_q < min_valid.

    The box sums run over the whole array (the ring needs the halo rows); only the final arithmetic is
    restricted to ``rows``. P is used only through qP (P = qP wherever z is finite), so the caller's P
    can be released early; buffers are reused to bound memory on full-size strips."""
    A = np.where(q, P, 0.0)  # qP, 0 where q = 0
    del P
    mu = _box(A, outer)
    tmp = _box(A, guard)
    mu -= tmp
    with np.errstate(divide="ignore", invalid="ignore"):  # n_q = 0 only where z ends as -inf
        mu /= n_q
        B = np.multiply(A, A, out=tmp)  # qP^2
        var = _box(B, outer)
        var -= _box(B, guard)
        del B, tmp
        var /= n_q
        var = var[rows]
        m = mu[rows]
        var -= m * m  # E[P^2] - mu^2
        np.maximum(var, 0.0, out=var)
        np.sqrt(var, out=var)
        np.maximum(var, sigma_floor, out=var)
        zz = np.subtract(A[rows], m, out=A[rows])  # P - mu where q is True
        zz /= var
    z = zz.astype(np.float32)
    ok = q[rows] & (n_q[rows] >= min_valid)
    np.copyto(z, np.float32(-np.inf), where=~ok)
    return z


def masked_ring_z(P: np.ndarray, q: np.ndarray, outer: int = rule_v3.CFAR_OUTER,
                  guard: int = rule_v3.CFAR_GUARD, min_valid: int = rule_v3.CFAR_MIN_VALID_RING,
                  sigma_floor: float = rule_v3.CFAR_SIGMA_FLOOR_DB) -> np.ndarray:
    """Section 4 steps 3 and 4 on a pooled array: float64 box sums of q, qP and qP^2 (qP = 0 where q is
    False; n_q exact), BORDER_REFLECT_101 at the array edges; z = (P - mu) / max(sigma, 0.1) where q
    and n_q >= 336, -inf elsewhere. Returns float32 of P's shape.

    Where n_q = 672 this is the version 2.0 ring formula (``cfar.ring_mean`` of P and of P^2). P must be
    finite with |P| <= MAX_VALID_DB wherever q is True (ValueError otherwise; pooled values of
    ``pooled_plane`` always are)."""
    P = np.asarray(P, dtype=np.float64)
    q = np.asarray(q, dtype=bool)
    if P.shape != q.shape or P.ndim != 2:
        raise ValueError("P and q must be 2-D arrays of the same shape")
    _check_ring(outer, guard, min_valid, sigma_floor)
    if not np.isfinite(P[q]).all():
        raise ValueError("P must be finite wherever q is True")
    if q.any() and np.abs(P[q]).max() > MAX_VALID_DB:
        raise ValueError(f"|P| must be at most {MAX_VALID_DB:g} dB wherever q is True (the ring sums of P^2 are "
                         "verified up to that bound)")
    return _ring_z(P, q, _ring_count(q, outer, guard), outer, guard, min_valid, sigma_floor)


# ------------------------------------------------------------------ whole-array statistics


def z_planes(vv: np.ndarray, vh: Optional[np.ndarray], valid: np.ndarray,
             statistics: Sequence[str] = rule_v3.CFAR_STATISTICS) -> Dict[str, np.ndarray]:
    """z on the pooled grid, float32 (h / 2, w / 2), for each requested statistic, computed on the
    whole given arrays (h, w even; padded already, values at invalid pixels ignored).

    "max" = max(z_VV, z_VH) (primary), "vv", "vh" (ablations), "db" = max of the dB-domain z of both
    bands (ablation). vh None (contingent C1): "max" = "vv", "db" uses VV only, "vh" is refused.
    q and n_q are computed once and shared (validity is joint)."""
    vv_only = vh is None
    stats = _check_statistics(statistics, vv_only)
    vv = np.asarray(vv, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if vv.shape != valid.shape or (not vv_only and np.shape(vh) != vv.shape):
        raise ValueError("vv, vh and valid must have the same shape")
    _check_even(vv.shape)
    planes = {"vv": vv, "vh": None if vv_only else np.asarray(vh, dtype=np.float32)}
    s3v = _count3(valid)
    q = np.ascontiguousarray(cfar.block_max(s3v > 0, rule_v3.CFAR_POOL))
    den = np.maximum(s3v, np.float32(1.0))
    undefined = s3v == 0
    n_q = _ring_count(q, rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD)
    parts = {}
    for band, domain in _parts_needed(stats, vv_only):
        P = _pooled_rows(planes[band], valid, den, undefined, q, 0, vv.shape[0], domain, band.upper())
        parts[(band, domain)] = _ring_z(P, q, n_q, rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD,
                                        rule_v3.CFAR_MIN_VALID_RING, rule_v3.CFAR_SIGMA_FLOOR_DB)
    return _combine(parts, stats, vv_only)


# ------------------------------------------------------------------ strips and block maxima


def _check_planes(vv: np.ndarray, vh: Optional[np.ndarray], geom: SceneGeometry) -> None:
    if np.ndim(vv) != 2 or tuple(np.shape(vv)) != (geom.H, geom.W):
        raise ValueError(f"vv shape {np.shape(vv)} does not match the geometry {(geom.H, geom.W)}")
    if vh is not None and tuple(np.shape(vh)) != (geom.H, geom.W):
        raise ValueError(f"vh shape {np.shape(vh)} does not match the geometry {(geom.H, geom.W)}")
    if geom.block % rule_v3.CFAR_POOL:
        raise ValueError("block size must be a multiple of the pooling factor")


def _strip_job(vv: np.ndarray, vh: Optional[np.ndarray], geom: SceneGeometry,
               needs: Tuple[Tuple[str, str], ...], r0: int, r1: int, a0: int, a1: int,
               chunk_rows: int = _CHUNK_PX_ROWS) -> Tuple[int, Dict[Tuple[str, str], np.ndarray]]:
    """Block maxima of the needed z planes for output rows [r0, r1) of the padded scene, from input
    rows [a0, a1) (the strip with its halo). Returns (first block row, {part: float32 block maxima})."""
    Wp = geom.Wp
    pool = rule_v3.CFAR_POOL
    hp, wp = (a1 - a0) // pool, Wp // pool
    q = np.empty((hp, wp), dtype=bool)
    P = {k: np.empty((hp, wp), dtype=np.float64) for k in needs}
    for c0 in range(a0, a1, chunk_rows):  # output pixel rows [c0, c1) of the full-resolution stage
        c1 = min(a1, c0 + chunk_rows)
        y0, y1 = max(a0, c0 - 1), min(a1, c1 + 1)  # 1-row halo inside the strip (3 x 3 box)
        bands = {"vv": _padded_rows(vv, y0, y1, Wp)}
        if vh is not None:
            bands["vh"] = _padded_rows(vh, y0, y1, Wp)
        valid = _validity(bands["vv"], bands.get("vh"))
        s3v = _count3(valid)
        i0, i1 = c0 - y0, c1 - y0
        s3v_rows = s3v[i0:i1]
        qc = cfar.block_max(s3v_rows > 0, pool)
        p0, p1 = (c0 - a0) // pool, (c1 - a0) // pool
        q[p0:p1] = qc
        den = np.maximum(s3v_rows, np.float32(1.0))
        undefined = s3v_rows == 0
        for band, domain in needs:
            P[(band, domain)][p0:p1] = _pooled_rows(bands[band], valid, den, undefined, qc, i0, i1, domain,
                                                    band.upper())
        del bands, valid, s3v
    n_q = _ring_count(q, rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD)
    rows = slice((r0 - a0) // pool, (r1 - a0) // pool)
    bp = geom.block // pool  # pooled pixels per block side (8)
    out = {}
    for k in needs:
        z = _ring_z(P.pop(k), q, n_q, rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD, rule_v3.CFAR_MIN_VALID_RING,
                    rule_v3.CFAR_SIGMA_FLOOR_DB, rows)
        out[k] = cfar.block_max(z, bp)
    return r0 // geom.block, out


def _check_strips(strip_rows: int, halo: int, workers: int, geom: SceneGeometry) -> None:
    if strip_rows <= 0 or strip_rows % rule_v3.CFAR_STRIP_MULTIPLE or strip_rows % geom.block:
        raise ValueError(f"strip_rows must be a positive multiple of {rule_v3.CFAR_STRIP_MULTIPLE} rows")
    if halo < rule_v3.CFAR_HALO or halo % rule_v3.CFAR_POOL:
        raise ValueError(f"halo must be a multiple of {rule_v3.CFAR_POOL} and >= {rule_v3.CFAR_HALO} rows")
    if int(workers) < 1:
        raise ValueError("workers must be >= 1")


def block_max_x3(vv: np.ndarray, vh: Optional[np.ndarray], geom: SceneGeometry,
                 statistics: Sequence[str] = rule_v3.CFAR_STATISTICS,
                 strip_rows: int = rule_v3.CFAR_STRIP_ROWS, halo: int = rule_v3.CFAR_HALO,
                 workers: int = rule_v3.CFAR_WORKERS) -> Dict[str, np.ndarray]:
    """b(beta) per statistic: float32 (BR, BC) on the padded block grid, -inf where no pooled pixel of
    the block is valid with at least 336 valid ring cells (section 4).

    vv, vh: unpadded (H, W) planes in clipped dB with NaN at invalid pixels (``xview3.make_valid``);
    validity is recomputed as finite and not -32768 in both bands, so it equals ``isfinite(vv)`` for
    prepared planes. vh None is contingent C1. Strips: ``cfar.iter_strips`` over the H' rows of the
    padded scene (height a multiple of 16, the last strip may be shorter, ``halo`` rows above and
    below), each strip padded virtually to W' columns and to H' rows; ``workers`` threads. Results do
    not depend on ``workers`` and equal ``block_max_x3_full`` to within 1e-4 for every strip height
    (section 15 test (12))."""
    vv_only = vh is None
    stats = _check_statistics(statistics, vv_only)
    _check_planes(vv, vh, geom)
    _check_strips(strip_rows, halo, workers, geom)
    needs = _parts_needed(stats, vv_only)
    jobs = list(cfar.iter_strips(geom.Hp, strip_rows, halo))

    def run(job):
        return _strip_job(vv, vh, geom, needs, *job)

    if int(workers) <= 1 or len(jobs) == 1:
        results = list(map(run, jobs))
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(run, jobs))
    parts = {k: np.empty((geom.block_rows, geom.block_cols), dtype=np.float32) for k in needs}
    for b0, part in results:
        for k, v in part.items():
            parts[k][b0 : b0 + v.shape[0]] = v
    return _combine(parts, stats, vv_only)


def block_max_x3_full(vv: np.ndarray, vh: Optional[np.ndarray], geom: SceneGeometry,
                      statistics: Sequence[str] = rule_v3.CFAR_STATISTICS) -> Dict[str, np.ndarray]:
    """Reference for tests: ``z_planes`` on the explicitly padded (H', W') arrays in one call, then the
    8 x 8 pooled block maxima. Same output as ``block_max_x3``."""
    vv_only = vh is None
    stats = _check_statistics(statistics, vv_only)
    _check_planes(vv, vh, geom)
    vvp = _padded_rows(np.asarray(vv), 0, geom.Hp, geom.Wp)
    vhp = None if vv_only else _padded_rows(np.asarray(vh), 0, geom.Hp, geom.Wp)
    z = z_planes(vvp, vhp, _validity(vvp, vhp), stats)
    bp = geom.block // rule_v3.CFAR_POOL
    return {k: np.ascontiguousarray(cfar.block_max(v, bp), dtype=np.float32) for k, v in z.items()}


# ------------------------------------------------------------------ section 3: E, visible blocks, AK, cell scores


def cfar_cells(bmax: Mapping[str, np.ndarray], L: np.ndarray, N: np.ndarray, geom: SceneGeometry,
               cell: Optional[int] = None) -> CfarResult:
    """Sections 3 and 4: exclusion mask, visible blocks, AK and no-sea flags and cell scores.

    E = seamask.exclusion_blocks(L, N) ((L union N) dilated by 3 x 3); visible = not in E and
    bmax["max"] finite (AMENDMENT_2.md G1); (n_sea, n_vis) = seamask.sea_visible_counts(L, N, ~visible);
    ak = seamask.always_keep(n_sea, n_vis); no_sea = n_sea == 0; for every statistic of ``bmax`` the
    screen score (key rule_v3.CFAR_SCREEN_OF_STATISTIC) = cfar.cell_scores over the visible blocks with
    the AK flags: +inf for AK cells, -inf for no-sea cells, otherwise the maximum over the visible
    blocks, which is finite because such a cell has n_vis >= n_sea / 2 > 0.

    Finiteness of a block maximum depends on validity alone (section 3), so every statistic must
    share the finite pattern of bmax["max"]; a mismatch, NaN or +inf raises ValueError. ``cell`` = None
    scores the 800 px units; 400 or 160 px cells serve the cell-size ablation (section 11), with the AK
    and no-sea rules applied per cell."""
    if "max" not in bmax:
        raise ValueError('bmax must hold the primary statistic "max" (visible blocks, section 3)')
    shape = (geom.block_rows, geom.block_cols)
    L = np.asarray(L, dtype=bool)
    N = np.asarray(N, dtype=bool)
    if L.shape != shape or N.shape != shape:
        raise ValueError(f"L and N must have the block-grid shape {shape}")
    bm: Dict[str, np.ndarray] = {}
    for k, b in bmax.items():
        if k not in rule_v3.CFAR_STATISTICS:
            raise ValueError(f"unknown statistic {k!r}")
        b = np.asarray(b, dtype=np.float32)
        if b.shape != shape:
            raise ValueError(f"bmax[{k!r}] has shape {b.shape}, expected {shape}")
        if np.isnan(b).any() or np.isposinf(b).any():
            raise ValueError(f"bmax[{k!r}] holds NaN or +inf (block maxima are finite or -inf)")
        bm[k] = b
    finite = np.isfinite(bm["max"])
    for k, b in bm.items():
        if not np.array_equal(np.isfinite(b), finite):
            raise ValueError(f"bmax[{k!r}] and bmax['max'] disagree on finite blocks (validity is shared)")
    grid = geom.grid()
    E = seamask.exclusion_blocks(L, N)
    visible = ~E & finite
    n_sea, n_vis = seamask.sea_visible_counts(L, N, ~visible, grid, cell)
    n_sea = np.asarray(n_sea, dtype=np.int64)
    n_vis = np.asarray(n_vis, dtype=np.int64)
    ak = seamask.always_keep(n_sea, n_vis)
    no_sea = n_sea == 0
    scores = {}
    for k, b in bm.items():
        s = cfar.cell_scores(np.where(visible, b, -np.inf), E, grid, cell, ak)
        if not np.isfinite(s[~ak & ~no_sea]).all():  # section 4: a scorable cell's score is finite
            raise RuntimeError("a scorable cell has no visible block")
        scores[rule_v3.CFAR_SCREEN_OF_STATISTIC[k]] = s
    return CfarResult(bmax=bm, E=E, visible=visible, n_sea=n_sea, n_vis=n_vis, ak=ak, no_sea=no_sea,
                      scores=scores)


# ------------------------------------------------------------------ row 7


def nominal_keep(scores: np.ndarray, pfa: float = rule_v3.NOMINAL_PFA_TABLE) -> np.ndarray:
    """Row 7 (section 4, nominal-Pfa variant): keep iff s_u >= Phi^{-1}(1 - Pfa) (calibrate.nominal_keep;
    no calibration). AK units (+inf) are kept, no-sea units (-inf) are not. Pfa must be one of
    rule_v3.NOMINAL_PFAS; NaN scores are refused (they would be skipped silently)."""
    if pfa not in rule_v3.NOMINAL_PFAS:
        raise ValueError(f"Pfa must be one of {rule_v3.NOMINAL_PFAS}")
    s = np.asarray(scores, dtype=np.float64)
    if np.isnan(s).any():
        raise ValueError("NaN scores")
    return calibrate.nominal_keep(s, pfa)


__all__ = [
    "DOMAINS",
    "MAX_VALID_DB",
    "pooled_plane",
    "masked_ring_z",
    "z_planes",
    "block_max_x3",
    "block_max_x3_full",
    "cfar_cells",
    "nominal_keep",
]
