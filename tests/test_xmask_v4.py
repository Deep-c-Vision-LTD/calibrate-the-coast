"""Rule section 15 test (21) (ANALYSIS_RULE_v4.md, the [A3] sentence of the calibration-library test list),
cases (a) to (j), one or more test functions per letter named test_s15_21_<letter>_..., each marked s15(21).

The tests are written from the frozen rule text (section 3 as amended by Amendment 3, and the test (21)
sentence of section 15), not from the implementation: the constants of the rule (Delta = 8.0 dB, the cap
85%, the floor -49.9 dB, the clip0 level -45 dB and the ratio 1/20, the eta guards, the minimum component
sizes) are written here as numbers, and an independent reference of section 3 steps 2 to 6 is written
below from the rule text. Only the public API of sarscreen.xmask and sarscreen.xview3 is called.

Synthetic data only: block grids built here, and pixel planes for cases (g) and (j) (float32 in memory, and
float16 GeoTIFFs written with tests/_tiffwrite.py under tmp_path and read back with the package reader).
Nothing is read from the project's data folder, the author's list folder or amendment_work.

Each test quotes the clause of the rule it implements in a comment above it.
"""

from __future__ import annotations

import functools
import math
import shutil
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy import ndimage

from sarscreen import seamask, xmask, xroot, xtypes, xview3

import _xsynth as xs

SceneGeometry = xtypes.SceneGeometry

# ------------------------------------------------------------------ rule constants (ANALYSIS_RULE_v4.md section 3)

VARIANTS = ("V1", "V2", "V3")
DELTA_DB = 8.0  # Delta_mean (V1, V3) = Delta_VH (V2) = 8.0 dB
GUARD = {"V1": 0.80, "V2": 0.70, "V3": None}  # eta guards; V3 has none
MIN_SIZE = {"V1": 64, "V2": 64, "V3": 256}  # 8-connected components smaller than this are removed
CAP_NUM, CAP_DEN = 85, 100  # cap passes iff 100 n_hi <= 85 n_val
FLOOR_DB = -49.9  # floor rule: both stored values at or below -49.9 dB = invalid
CLIP_DB = -50.0
CLIP0_DB = -45.0  # C2-X: n_45 counts valid pixels whose stored VH value is at or below -45 dB
NODATA = -32768.0
GREY_PER_DB = 255.0 / 60.0
BIN = 255.0 / 256.0  # width of an Otsu bin on [0, 255]

SEA_MEAN_DB = -24.0  # sea level of the mean channel (VV + VH) / 2 in the block-grid scenes
SEA_VH_DB = -30.0  # sea level of VH in the block-grid scenes


def _plane_of(variant: str) -> str:
    """Grey plane of a variant: (VV + VH) / 2 ("mean") for V1 and V3, VH for V2 (section 3)."""
    return "vh" if variant == "V2" else "mean"


def _grey(a_db: np.ndarray) -> np.ndarray:
    """Section 3 V1 step 1: A = 255 (a + 50) / 60 clipped to [0, 255], float."""
    return np.clip(GREY_PER_DB * (np.asarray(a_db, dtype=np.float64) + 50.0), 0.0, 255.0)


def _db_at_bin(i: int, frac: float) -> float:
    """dB value whose grey value lies at the fraction frac of Otsu bin i (bin i = [255 i / 256, 255 (i + 1) / 256))."""
    return (BIN * (i + frac)) / GREY_PER_DB - 50.0


def _bins(values: np.ndarray) -> np.ndarray:
    """Bin index of section 3 step 3: bin i = [255 i / 256, 255 (i + 1) / 256), the last bin closed."""
    return np.minimum(np.floor(np.asarray(values, dtype=np.float64) * 256.0 / 255.0).astype(np.int64), 255)


# ------------------------------------------------------------------ independent reference of section 3 steps 2 to 6

EIGHT = np.ones((3, 3), dtype=bool)


def _ref_fill(A: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Step 2: every block in N takes the A of its nearest block not in N (scipy EDT with return_indices on
    the full grid, ties as scipy returns them); a grid without a block in N is unchanged."""
    if not N.any():
        return A.copy()
    idx = ndimage.distance_transform_edt(N, return_indices=True)[1]
    return A[idx[0], idx[1]]


def _ref_median(A_f: np.ndarray) -> np.ndarray:
    return ndimage.median_filter(A_f, size=7, mode="nearest")


@dataclass
class RefMask:
    L: np.ndarray
    A_m: Optional[np.ndarray]
    k: int
    T: float
    eta: float
    c: float
    w_hi: float
    eta_otsu: float = 0.0  # eta of Otsu's split, also when a class of step 4 is empty


def _ref_otsu(vals: np.ndarray) -> Tuple[int, Fraction]:
    """Step 3 as worded, in exact rational arithmetic: between-class variance w_0 w_1 (m_1 - m_0)^2 of the bin
    centres 255 (i + 1/2) / 256 for the split after bin k, k maximising it among the splits that leave both
    classes non-empty (ties: the lowest k, decided exactly); eta = that variance / total variance of the bin
    centres, as a Fraction. (-1, 0) if fewer than two bins are occupied."""
    h = [int(x) for x in np.bincount(_bins(vals), minlength=256)]
    if sum(1 for x in h if x) < 2:
        return -1, Fraction(0)
    centres = [Fraction(255 * (2 * i + 1), 512) for i in range(256)]
    n = sum(h)
    tot = sum(c * x for c, x in zip(centres, h) if x)
    best, k_best = None, -1
    n0, s0 = 0, Fraction(0)
    for k in range(255):
        n0 += h[k]
        s0 += centres[k] * h[k]
        n1 = n - n0
        if n0 == 0 or n1 == 0:
            continue
        sb = Fraction(n0, n) * Fraction(n1, n) * ((tot - s0) / n1 - s0 / n0) ** 2
        if best is None or sb > best:  # strictly larger: a tie keeps the lowest k
            best, k_best = sb, k
    mean = tot / n
    var = sum(x * (c - mean) ** 2 for c, x in zip(centres, h) if x) / n
    return k_best, best / var


def ref_land_mask(A: np.ndarray, N: np.ndarray, variant: str) -> RefMask:
    """Section 3 steps 2 to 6 of ANALYSIS_RULE_v4.md, written from the rule text."""
    N = np.asarray(N, dtype=bool)
    A = np.asarray(A, dtype=np.float64)
    nan = float("nan")
    empty = np.zeros(N.shape, dtype=bool)
    if N.all():
        return RefMask(empty, None, -1, nan, 0.0, nan, nan)
    A_m = _ref_median(_ref_fill(A, N))
    vals = A_m[~N]
    k, eta_exact = _ref_otsu(vals)
    eta = float(eta_exact)
    if k < 0:
        return RefMask(empty, A_m, -1, nan, 0.0, nan, nan)
    T = 255.0 * (k + 1) / 256.0
    hi = (A_m > T) & ~N
    lo = (A_m <= T) & ~N
    n_hi, n_val = int(hi.sum()), int((~N).sum())
    w_hi = n_hi / n_val
    if not hi.any() or not lo.any():
        return RefMask(empty, A_m, k, T, 0.0, nan, w_hi, eta)
    c = (float(A_m[hi].mean()) - float(A_m[lo].mean())) * 60.0 / 255.0
    guard = GUARD[variant]
    ok = (guard is None or eta_exact >= Fraction(str(guard))) and c >= DELTA_DB and CAP_DEN * n_hi <= CAP_NUM * n_val
    if not ok:
        return RefMask(empty, A_m, k, T, eta, c, w_hi, eta)
    C = ndimage.binary_opening(hi, structure=EIGHT)
    lab, n = ndimage.label(C, structure=EIGHT)
    size = np.bincount(lab.ravel())
    keep = size >= MIN_SIZE[variant]
    keep[0] = False
    return RefMask(keep[lab], A_m, k, T, eta, c, w_hi, eta)


# ------------------------------------------------------------------ synthetic block-grid scenes


def _alpha(R: int, C: int, deg: float, scale: float) -> Tuple[float, float]:
    """Half sizes (across, along) of a rectangle rotated by deg that fits inside an R x C grid with margin."""
    t = math.radians(abs(deg))
    ct, st = math.cos(t), math.sin(t)
    f = max((C * ct + R * st) / C, (C * st + R * ct) / R)
    a = scale / f
    return a * C / 2.0, a * R / 2.0


def footprint(R: int, C: int, deg: float, *, scale: float = 0.92, ragged: bool = False, strips: bool = False,
              seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N (bool) of a rectangular valid footprint rotated by deg (inset from the grid border, so that N
    surrounds it; convex corners give no-data wedges), with optional ragged range edges (0 to 3 blocks
    removed per along-track position on each range edge) and interior no-data strips 1, 2, 3 and 4 blocks
    wide parallel to the range edges. Returns (N, s, u): s in [0, 1] the across-swath position, u the
    across-swath coordinate in blocks."""
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float64)
    yy += 0.5
    xx += 0.5
    t = math.radians(deg)
    u = (xx - C / 2.0) * math.cos(t) + (yy - R / 2.0) * math.sin(t)
    v = -(xx - C / 2.0) * math.sin(t) + (yy - R / 2.0) * math.cos(t)
    hu, hv = _alpha(R, C, deg, scale)
    inside = (np.abs(u) < hu) & (np.abs(v) < hv)
    if ragged:
        rng = np.random.default_rng(seed)
        nb = int(2 * hv) + 3
        vb = np.clip(np.floor(v + hv).astype(np.int64), 0, nb - 1)
        left = rng.integers(0, 4, nb)[vb]
        right = rng.integers(0, 4, nb)[vb]
        inside &= (u >= -hu + left) & (u <= hu - right)
    if strips:
        for pos, w in ((-0.6, 1), (-0.2, 2), (0.2, 3), (0.6, 4)):
            inside &= ~(np.abs(u - pos * hu) < w / 2.0)
    s = np.clip((u + hu) / (2.0 * hu), 0.0, 1.0)
    return ~inside, s, u


@dataclass
class Scene:
    name: str
    N: np.ndarray
    A: Dict[str, np.ndarray]  # "mean" and "vh" grey planes (float64, N blocks set as described)
    valid_count: np.ndarray
    land: Optional[np.ndarray] = None  # true land blocks (case (c), (d))

    def grey(self, variant: str) -> np.ndarray:
        return self.A[_plane_of(variant)]


def _make_scene(name: str, N: np.ndarray, a_mean: np.ndarray, a_vh: np.ndarray, rng, *,
                land: Optional[np.ndarray] = None, partial: bool = True) -> Scene:
    """Grey planes from dB planes. Blocks of N without a valid pixel get A = 0 (section 3 step 1); the blocks
    of N next to the footprint (8-neighbours of a block not in N) are given 1 to 127 valid pixels and an
    arbitrary grey value in [0, 255] (their mean over few pixels): step 2 fills them like any block of N."""
    A = {"mean": _grey(a_mean), "vh": _grey(a_vh)}
    vc = np.where(N, 0, 256).astype(np.int32)
    for k in A:
        A[k][N] = 0.0
    if partial and N.any() and (~N).any():
        rim = N & ndimage.binary_dilation(~N, structure=EIGHT)
        n_rim = int(rim.sum())
        vc[rim] = rng.integers(1, 128, n_rim)
        for k in A:
            A[k][rim] = rng.uniform(0.0, 255.0, n_rim)
    return Scene(name, N, A, vc, land)


def _run(scene: Scene, variants=VARIANTS, **kw) -> Dict[str, xmask.LandMaskV4]:
    return {v: xmask.land_mask_v4(scene.grey(v), scene.N, v, valid_count=scene.valid_count, **kw) for v in variants}


GRID = (256, 288)  # rows, columns of the block-grid scenes of cases (a), (c) and (h) unless stated

SHAPES = {
    "linear": lambda s: s,
    "exp_k1": lambda s: (1.0 - np.exp(-1.0 * s)) / (1.0 - math.exp(-1.0)),
    "exp_k2": lambda s: (1.0 - np.exp(-2.0 * s)) / (1.0 - math.exp(-2.0)),
    "exp_k4": lambda s: (1.0 - np.exp(-4.0 * s)) / (1.0 - math.exp(-4.0)),
    "s^2": lambda s: s ** 2,
    "s^3": lambda s: s ** 3,
    "1-cos": lambda s: 1.0 - np.cos(np.pi * s / 2.0),
}
# sub-swath boundaries: 1/3 and 2/3 of the across-swath extent, and the positions of the incidence angles 36.5
# and 41.8 degrees on a swath from 29.1 to 46.0 degrees taken linear in across-swath position
BOUNDARIES = {"thirds": (1.0 / 3.0, 2.0 / 3.0),
              "incidence": ((36.5 - 29.1) / (46.0 - 29.1), (41.8 - 29.1) / (46.0 - 29.1))}
# signs of the VH step at the first and second boundary
PATTERNS = {"middle_up": (1, -1), "middle_down": (-1, 1), "stairs_up": (1, 1), "stairs_down": (-1, -1)}
STEP_VH_DB = 3.8
TREND_DB = {"mean": 8.0, "vh": 6.0}


@functools.lru_cache(maxsize=None)
def scenes_a() -> Tuple[Scene, ...]:
    """Every flat-sea scene of case (a) (see the clause quoted above test_s15_21_a_flat_sea_has_no_land)."""
    rng = np.random.default_rng(2112081)
    R, C = GRID
    out: List[Scene] = []
    # flat sea: block noise 0.02 to 0.5 dB (mean channel) and up to 1.25 dB (VH), sea levels at several offsets
    # within a bin (mean channel near -24 dB = bin 110, VH near -30 dB = bin 85)
    noises = ((0.02, 0.02), (0.1, 0.25), (0.25, 0.5), (0.5, 1.25))
    offsets = (0.02, 0.25, 0.5, 0.75, 0.98)
    i = 0
    for nm, nv in noises:
        for f in offsets:
            deg = 0 if i % 2 == 0 else (12 if i % 4 == 1 else -17)
            N, _s, _u = footprint(R, C, deg)
            am = _db_at_bin(110, f) + nm * rng.standard_normal((R, C))
            av = _db_at_bin(85, f) + nv * rng.standard_normal((R, C))
            out.append(_make_scene(f"flat noise {nm}/{nv} dB offset {f} rot {deg}", N, am, av, rng))
            i += 1
    # a sea whose A_m occupies two adjacent bins (grey values just below and just above the edge of bins 109/110)
    for deg in (0, 12):
        N, _s, _u = footprint(R, C, deg)
        e = 255.0 * 110 / 256.0
        two = np.where(rng.random((R, C)) < 0.5, e - 0.01, e + 0.01)
        sc = _make_scene(f"two adjacent bins rot {deg}", N, np.zeros((R, C)), np.zeros((R, C)), rng)
        for k in sc.A:
            sc.A[k][~N] = two[~N]
        out.append(sc)
    # the 900 x 750-block scene whose valid footprint is rotated by 12 degrees
    N9, _s, _u = footprint(900, 750, 12)
    out.append(_make_scene("900 x 750 rot 12 flat", N9, SEA_MEAN_DB + 0.1 * rng.standard_normal((900, 750)),
                           SEA_VH_DB + 0.25 * rng.standard_normal((900, 750)), rng))
    # footprints rotated by 0 to 22 degrees in both directions, ragged range edges, interior strips 1 to 4 blocks
    for j, deg in enumerate((0, 5, -5, 10, -10, 15, -15, 22, -22)):
        N, _s, _u = footprint(R, C, deg, ragged=True, strips=True, seed=100 + j)
        nm, nv = noises[j % len(noises)]
        out.append(_make_scene(f"footprint rot {deg} ragged strips noise {nm}/{nv}", N,
                               SEA_MEAN_DB + nm * rng.standard_normal((R, C)),
                               SEA_VH_DB + nv * rng.standard_normal((R, C)), rng))
    # monotone across-swath trends: 8 dB in the mean channel, 6 dB in VH, linear and curved, both directions,
    # both channels (a VH trend carries half of its range into the mean channel, VV flat), unrotated and rotated
    for deg in (0, 12):
        N, s, _u = footprint(R, C, deg)
        for shape, fn in SHAPES.items():
            for direction in (1, -1):
                prof = fn(s if direction == 1 else 1.0 - s)
                for channel in ("mean", "vh"):
                    if channel == "mean":
                        add_m, add_v = TREND_DB["mean"] * prof, 0.0
                    else:
                        add_m, add_v = 0.5 * TREND_DB["vh"] * prof, TREND_DB["vh"] * prof
                    am = SEA_MEAN_DB + add_m + 0.1 * rng.standard_normal((R, C))
                    av = SEA_VH_DB + add_v + 0.1 * rng.standard_normal((R, C))
                    out.append(_make_scene(f"trend {channel} {shape} dir {direction} rot {deg}", N, am, av, rng))
    # VH sub-swath steps of 3.8 dB at each of the two boundaries, the mean channel carrying half of each step
    for deg in (0, 12, -20):
        N, s, _u = footprint(R, C, deg)
        for bname, (b1, b2) in BOUNDARIES.items():
            for pname, (g1, g2) in PATTERNS.items():
                step = STEP_VH_DB * (g1 * (s >= b1) + g2 * (s >= b2))
                am = SEA_MEAN_DB + 0.5 * step + 0.1 * rng.standard_normal((R, C))
                av = SEA_VH_DB + step + 0.1 * rng.standard_normal((R, C))
                out.append(_make_scene(f"steps {pname} at {bname} rot {deg}", N, am, av, rng))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def results_a() -> Tuple[Tuple[Scene, Dict[str, xmask.LandMaskV4]], ...]:
    return tuple((sc, _run(sc)) for sc in scenes_a())


def _disc_land(R: int, C: int, N: np.ndarray, centre: Tuple[float, float], need: int) -> np.ndarray:
    """Disc of blocks not in N around centre, grown in steps of 0.01 block until it holds >= need blocks."""
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float64)
    d2 = (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2
    r = math.sqrt(need / math.pi)
    land = (d2 <= r * r) & ~N
    while land.sum() < need:
        r += 0.01
        land = (d2 <= r * r) & ~N
    return land


@functools.lru_cache(maxsize=None)
def scenes_c() -> Tuple[Scene, ...]:
    """Case (c): flat sea with block noise 0.1 dB; mainland coasts on 15%, 30% and 60% of the blocks not in N at
    10 dB; a disc-shaped island of >= 1,000 blocks covering >= 1% of the blocks not in N at 12 dB; each on an
    unrotated and on a rotated footprint. Contrast in each variant's grey plane (mean channel and VH)."""
    rng = np.random.default_rng(2112083)
    R, C = GRID
    out: List[Scene] = []
    for deg in (0, -20):
        N, s, _u = footprint(R, C, deg)
        for frac in (0.15, 0.30, 0.60):
            q = np.quantile(s[~N], frac)
            land = (s < q) & ~N
            am = SEA_MEAN_DB + 10.0 * land + 0.1 * rng.standard_normal((R, C))
            av = SEA_VH_DB + 10.0 * land + 0.1 * rng.standard_normal((R, C))
            out.append(_make_scene(f"mainland {frac} rot {deg}", N, am, av, rng, land=land))
    # island, unrotated footprint on the standard grid
    N, _s, _u = footprint(R, C, 0)
    need = max(1000, int(math.ceil(0.01 * (~N).sum())))
    land = _disc_land(R, C, N, (R * 0.45, C * 0.55), need)
    out.append(_make_scene("island unrotated", N, SEA_MEAN_DB + 12.0 * land + 0.1 * rng.standard_normal((R, C)),
                           SEA_VH_DB + 12.0 * land + 0.1 * rng.standard_normal((R, C)), rng, land=land))
    # island on the 900 x 750 grid rotated by 12 degrees (the share must reach 1% of the blocks not in N)
    N9, _s, _u = footprint(900, 750, 12)
    need = max(1000, int(math.ceil(0.01 * (~N9).sum())))
    land = _disc_land(900, 750, N9, (420.0, 360.0), need)
    out.append(_make_scene("island 900 x 750 rot 12", N9,
                           SEA_MEAN_DB + 12.0 * land + 0.1 * rng.standard_normal((900, 750)),
                           SEA_VH_DB + 12.0 * land + 0.1 * rng.standard_normal((900, 750)), rng, land=land))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def results_c() -> Tuple[Tuple[Scene, Dict[str, xmask.LandMaskV4]], ...]:
    return tuple((sc, _run(sc)) for sc in scenes_c())


# ------------------------------------------------------------------ (a)

# Rule, test (21)(a): "L is empty on flat sea (block noise from 0.02 to 0.5 dB in the mean channel and up to
# 1.25 dB in VH, sea levels at several offsets within a bin), including a sea whose A_m occupies two adjacent
# bins and a 900 x 750-block scene whose valid footprint is rotated by 12 degrees; on footprints rotated by 0 to
# 22 degrees in both directions, with convex corners, ragged range edges and interior no-data strips 1 to 4
# blocks wide; on monotone across-swath trends of up to 8 dB in the mean channel and 6 dB in VH, the largest
# trends of the pre-declared stress set (`AMENDMENT_3.md` section 6.1), linear and curved (over the
# across-swath position s in [0, 1]: (1 - exp(-k s)) / (1 - exp(-k)) for k = 1, 2 and 4, s^2, s^3 and
# 1 - cos(pi s / 2)), in both directions and in both channels; and on VH sub-swath steps of up to 3.8 dB at
# each of the two sub-swath boundaries (the mean channel carrying half of each step), in the patterns middle
# sub-swath up, middle sub-swath down and stairs in both directions, with the two boundaries placed both at
# 1/3 and 2/3 of the across-swath extent and at the positions of the incidence angles 36.5 and 41.8 degrees on
# a swath from 29.1 to 46.0 degrees taken linear in across-swath position; each trend and each step pattern is
# applied to an otherwise flat sea (trends and steps are not combined with each other), on an unrotated and on
# a rotated footprint"
# (CODE_CHANGES_v4.md 7.1 (a): "Expected: L empty, and c below 8.0 dB is asserted alongside.")


@pytest.mark.s15(21)
def test_s15_21_a_flat_sea_has_no_land():
    res = results_a()
    names = [sc.name for sc, _ in res]
    # the scene set covers every configuration the clause names
    assert sum(n.startswith("trend ") for n in names) == 2 * len(SHAPES) * 2 * 2
    assert sum(n.startswith("steps ") for n in names) == 3 * len(BOUNDARIES) * len(PATTERNS)
    assert sum(n.startswith("footprint rot ") for n in names) == 9
    bad = []
    for sc, r in res:
        for v in VARIANTS:
            m = r[v]
            if m.L.any() or m.n_land != 0 or m.has_land:
                bad.append((sc.name, v, "land", int(m.L.sum())))
            if not (np.isnan(m.contrast_db) or m.contrast_db < DELTA_DB):
                bad.append((sc.name, v, "c", m.contrast_db))
            # section 3 step 4: "V3: no guard" (wherever Otsu is defined, V3's guard passes)
            if v == "V3" and m.otsu_k >= 0 and (not m.guard_passed or "eta guard" in m.empty_reasons):
                bad.append((sc.name, v, "V3 has an eta guard", m.eta_otsu))
    assert not bad, bad[:20]
    # the flat-sea set holds Otsu-defined scenes whose eta lies below every guard, so the V3 check bites
    assert any(r["V3"].otsu_k >= 0 and r["V3"].eta_otsu < 0.70 for _sc, r in res)


@pytest.mark.s15(21)
def test_s15_21_a_two_adjacent_bins_and_rotated_900x750():
    """The two named sub-cases of (a), with their preconditions checked on the returned A_m."""
    by_name = {sc.name: (sc, r) for sc, r in results_a()}
    for deg in (0, 12):
        sc, r = by_name[f"two adjacent bins rot {deg}"]
        for v in VARIANTS:
            m = r[v]
            occ = np.unique(_bins(m.A_m[~sc.N]))
            assert occ.size == 2 and occ[1] - occ[0] == 1, (deg, v, occ)  # A_m occupies two adjacent bins
            assert m.otsu_k == 109 and m.threshold == 255.0 * 110 / 256.0  # Otsu is defined
            assert not m.L.any()
            assert m.contrast_db < DELTA_DB
    sc, r = by_name["900 x 750 rot 12 flat"]
    assert sc.N.shape == (900, 750) and sc.N.any() and (~sc.N).any()
    for v in VARIANTS:
        assert not r[v].L.any(), v
        assert np.isnan(r[v].contrast_db) or r[v].contrast_db < DELTA_DB


@pytest.mark.s15(21)
def test_s15_21_a_largest_trend_and_step_contrasts_stay_below_delta():
    """Every trend and step scene is flat sea plus one configuration; c stays below Delta in every variant
    (sanity: the trends do move the grey values by their full range across the swath)."""
    for sc, r in results_a():
        if sc.name.startswith("trend mean"):
            a = sc.A["mean"][~sc.N]
            assert np.ptp(a) >= 0.9 * TREND_DB["mean"] * GREY_PER_DB
        if sc.name.startswith(("trend ", "steps ")):
            for v in VARIANTS:
                assert not r[v].L.any() and not (r[v].contrast_db >= DELTA_DB), (sc.name, v, r[v].contrast_db)


# ------------------------------------------------------------------ (b)

# Rule, test (21)(b): "after the fill, every A_m of a block not in N lies within the range of A over the
# blocks not in N, and no block of N is in C or L"
# (CODE_CHANGES_v4.md 7.1 (b): "On every scene of (a) and (c) ... the fill leaves non-N blocks unchanged.")


def _check_b(sc: Scene, r: Dict[str, xmask.LandMaskV4]) -> List[tuple]:
    bad = []
    for v in VARIANTS:
        A = sc.grey(v)
        m = r[v]
        if m.A_m is None:
            bad.append((sc.name, v, "A_m not computed"))
            continue
        # A_m is the 7 x 7 median (mode nearest) of the grid filled from the nearest block not in N
        if not np.array_equal(m.A_m, _ref_median(_ref_fill(A, sc.N))):
            bad.append((sc.name, v, "A_m differs from the median of the nearest-valid fill"))
        vals = m.A_m[~sc.N]
        lo, hi = A[~sc.N].min(), A[~sc.N].max()
        if vals.min() < lo or vals.max() > hi:
            bad.append((sc.name, v, "range", float(vals.min()), float(vals.max()), float(lo), float(hi)))
        if (m.L & sc.N).any():
            bad.append((sc.name, v, "L meets N"))
        if np.isfinite(m.threshold):
            C = (m.A_m > m.threshold) & ~sc.N
            if (m.L & ~C).any():
                bad.append((sc.name, v, "L outside C = {A_m > T} minus N"))
    return bad


@pytest.mark.s15(21)
def test_s15_21_b_fill_range_on_every_scene_of_a():
    bad = []
    for sc, r in results_a():
        bad += _check_b(sc, r)
    assert not bad, bad[:20]


@pytest.mark.s15(21)
def test_s15_21_b_fill_range_on_every_scene_of_c():
    bad = []
    for sc, r in results_c():
        bad += _check_b(sc, r)
        for v in VARIANTS:
            assert r[v].L.any(), (sc.name, v)  # (b) is not vacuous here: L is non-empty
    assert not bad, bad[:20]


@pytest.mark.s15(21)
def test_s15_21_b_otsu_and_eta_on_the_blocks_not_in_N_only():
    """Section 3 step 2: "Blocks in N stay in N: they never enter Otsu"; step 3: "Otsu threshold T on A_m over
    blocks not in N". The split k, T and eta of every scene with blocks of N in case (c) and in the trend
    scenes of case (a) equal the reference computed on A_m over the blocks not in N (review: test strength
    F1; Otsu over every block, the filled N blocks included, changes eta on these scenes)."""
    checked = 0
    trends = tuple(x for x in results_a() if x[0].name.startswith("trend "))
    for sc, r in results_c() + trends:
        if not sc.N.any():
            continue
        for v in VARIANTS:
            ref = ref_land_mask(sc.grey(v), sc.N, v)
            m = r[v]
            assert m.otsu_k == ref.k, (sc.name, v)
            assert m.otsu_k < 0 or m.threshold == ref.T, (sc.name, v)
            assert m.eta_otsu == pytest.approx(ref.eta_otsu, rel=1e-12, abs=1e-15), (sc.name, v)
            checked += m.otsu_k >= 0
    assert checked >= 3 * (len(results_c()) + 1)


@pytest.mark.s15(21)
def test_s15_21_b_the_fill_matters_and_partial_blocks_are_filled():
    """Controls that make (b) discriminating: on the 900 x 750 scene the median of the unfilled grid (A = 0 or
    the partial-block values in N) differs from A_m and leaves the range of A; and blocks of N with 1 to 127
    valid pixels are filled like the others (a dark or bright partial block never reaches A_m)."""
    sc, r = next((s, x) for s, x in results_a() if s.name == "900 x 750 rot 12 flat")
    A = sc.grey("V1")
    unfilled = _ref_median(A)
    assert not np.array_equal(unfilled, r["V1"].A_m)
    assert unfilled[~sc.N].min() < A[~sc.N].min()
    assert int(((sc.valid_count >= 1) & sc.N).sum()) > 0
    assert r["V1"].n_partial == int(((sc.valid_count >= 1) & (sc.valid_count <= 127)).sum())
    # a scene whose partial blocks are all at 255 (bright) and whose other N blocks are 0: same A_m as the
    # scene with the partial blocks at 0, because step 2 replaces every block of N
    rng = np.random.default_rng(5)
    N, _s, _u = footprint(200, 220, 10)
    a = SEA_MEAN_DB + 0.1 * rng.standard_normal(N.shape)
    s1 = _make_scene("partial", N, a, a, rng)
    A1 = s1.A["mean"].copy()
    A2 = A1.copy()
    rim = N & (s1.valid_count >= 1)
    A1[rim] = 255.0
    A2[rim] = 0.0
    for v in VARIANTS:
        m1 = xmask.land_mask_v4(A1, N, v, valid_count=s1.valid_count)
        m2 = xmask.land_mask_v4(A2, N, v, valid_count=s1.valid_count)
        assert np.array_equal(m1.A_m, m2.A_m) and not m1.L.any() and not m2.L.any()


# ------------------------------------------------------------------ (c)

# Rule, test (21)(c): "L holds at least 95% of the true land blocks not in N and at most 1% of the sea blocks
# not in N, on flat sea with block noise of 0.1 dB, for a mainland coast covering 15% to 60% of the blocks not
# in N at a true land-sea contrast of at least 10 dB and for a single disc-shaped island of at least 1,000
# blocks that covers at least 1% of the blocks not in N at a true contrast of at least 12 dB, each on an
# unrotated and on a rotated footprint (true land-sea contrast: the land level minus the sea level of the
# variant's grey plane, (VV + VH)/2 for V1 and V3 and VH for V2)"


@pytest.mark.s15(21)
def test_s15_21_c_land_found_mainland_and_island():
    res = results_c()
    kinds = {"mainland": 0, "island": 0}
    for sc, r in res:
        nonN = ~sc.N
        land = sc.land & nonN
        sea = ~sc.land & nonN
        share = land.sum() / nonN.sum()
        if sc.name.startswith("mainland"):
            kinds["mainland"] += 1
            assert 0.15 - 0.005 <= share <= 0.60 + 0.005, (sc.name, share)
        else:
            kinds["island"] += 1
            assert land.sum() >= 1000 and share >= 0.01, (sc.name, int(land.sum()), share)
            lab, n = ndimage.label(land, structure=EIGHT)
            assert n == 1  # a single island
        for v in VARIANTS:
            L = r[v].L
            recall = (L & land).sum() / land.sum()
            false_land = (L & sea).sum() / sea.sum()
            assert recall >= 0.95, (sc.name, v, recall)
            assert false_land <= 0.01, (sc.name, v, false_land)
    assert kinds == {"mainland": 6, "island": 2}
    rotated = {sc.name for sc, _ in res if "rot -20" in sc.name or "rot 12" in sc.name}
    assert len(rotated) == 4  # three mainland shares and one island on a rotated footprint


@pytest.mark.s15(21)
def test_s15_21_c_land_equals_the_rule_reference():
    """The masks of case (c) equal the independent reference of section 3 written from the rule text."""
    for sc, r in results_c():
        for v in VARIANTS:
            ref = ref_land_mask(sc.grey(v), sc.N, v)
            m = r[v]
            assert m.otsu_k == ref.k and m.threshold == ref.T, (sc.name, v)
            assert m.eta_otsu == pytest.approx(ref.eta_otsu, rel=1e-12, abs=1e-15), (sc.name, v)
            assert m.contrast_db == pytest.approx(ref.c, abs=1e-9)
            assert m.upper_share == pytest.approx(ref.w_hi, abs=0.0)
            assert np.array_equal(m.L, ref.L), (sc.name, v)


# ------------------------------------------------------------------ (d)

# Rule, test (21)(d): "a two-level coast scene whose c lies 0.1 dB below Delta has no land, and the same scene
# with c 0.1 dB above Delta keeps its land"


def _two_level(R: int, C: int, inset: int, land_cols: int, step_db: float, *, base_mean=SEA_MEAN_DB,
               base_vh=SEA_VH_DB) -> Scene:
    """Noise-free two-level coast: the first land_cols columns of the footprint are step_db brighter than the
    sea in both grey planes. inset > 0: an unrotated footprint inset from the grid border (N around it)."""
    N = np.zeros((R, C), dtype=bool)
    if inset:
        N[:] = True
        N[inset:R - inset, inset:C - inset] = False
    land = np.zeros((R, C), dtype=bool)
    land[inset:R - inset, inset:inset + land_cols] = True
    am = np.full((R, C), base_mean) + step_db * land
    av = np.full((R, C), base_vh) + step_db * land
    rng = np.random.default_rng(0)
    return _make_scene(f"two-level {step_db}", N, am, av, rng, land=land, partial=False)


@pytest.mark.s15(21)
def test_s15_21_d_contrast_boundary():
    for inset in (0, 15):
        width = 200 - 2 * inset
        cols = int(round(0.4 * width))  # land on 40% of the blocks not in N
        for d, expect_land in ((-0.1, False), (0.1, True)):
            sc = _two_level(200, 200, inset, cols, DELTA_DB + d)
            r = _run(sc)
            for v in VARIANTS:
                m = r[v]
                assert m.contrast_db == pytest.approx(DELTA_DB + d, abs=1e-9), (inset, d, v, m.contrast_db)
                assert m.contrast_passed is expect_land
                if expect_land:
                    # the land is kept, all of it (straight coast: the median and the opening keep it)
                    assert np.array_equal(m.L, sc.land & ~sc.N), (inset, d, v)
                else:
                    assert not m.L.any() and "contrast" in m.empty_reasons, (inset, d, v)
                ref = ref_land_mask(sc.grey(v), sc.N, v)
                assert np.array_equal(m.L, ref.L)


@pytest.mark.s15(21)
def test_s15_21_d_contrast_exactly_delta_keeps_land():
    """Section 3 step 4: land only if "c >= Delta": c exactly equal to Delta keeps the land (34 grey units x
    60 / 255 = 8.0 dB exactly in float64; review: test strength F2)."""
    assert 34.0 * 60.0 / 255.0 == DELTA_DB
    for inset in (0, 10):
        R = C = 200 + 2 * inset
        N = np.zeros((R, C), dtype=bool)
        if inset:
            N[:] = True
            N[inset:R - inset, inset:C - inset] = False
        land = np.zeros((R, C), dtype=bool)
        land[inset:R - inset, inset:inset + 80] = True
        A = np.where(land, 134.0, 100.0)
        A[N] = 0.0
        for v in VARIANTS:
            m = xmask.land_mask_v4(A, N, v)
            assert m.contrast_db == DELTA_DB, (inset, v, m.contrast_db)
            assert m.contrast_passed is True and np.array_equal(m.L, land), (inset, v)


# ------------------------------------------------------------------ (e)

# Rule, test (21)(e): "a scene with one occupied bin, a scene whose upper-class values lie exactly on T (so that
# the class A_m > T is empty), a scene with every block in N and a scene with no block in N (the fill is then
# the identity) give the outcomes of section 3"
# Section 3 step 3: "If fewer than two bins are occupied (the total variance is then zero), Otsu is undefined:
# eta = 0 and L is empty. A value of A_m exactly equal to T lies in bin k + 1: it counts in the upper class for
# the split and for eta, and in the lower class (A_m <= T) for the classes of step 4 and for C." Step 4:
# "Otherwise L is empty, and eta is recorded as 0 if a class is empty." Step 2: "A scene with no block outside
# N has L empty (no fill and no Otsu are computed)."


@pytest.mark.s15(21)
def test_s15_21_e_one_occupied_bin():
    rng = np.random.default_rng(11)
    R, C = 120, 140
    N, _s, _u = footprint(R, C, 12)
    # constant A over the blocks not in N, and values spread inside a single bin; the blocks of N hold A = 0
    # and arbitrary partial-block values (two bins would appear if they entered the median unfilled)
    lo_edge = BIN * 100
    for name, vals in (("constant", np.full((R, C), lo_edge + 0.5 * BIN)),
                       ("inside one bin", lo_edge + BIN * rng.uniform(0.05, 0.95, (R, C)))):
        sc = _make_scene(name, N, np.zeros((R, C)), np.zeros((R, C)), rng)
        for k in sc.A:
            sc.A[k][~N] = vals[~N]
        for v in VARIANTS:
            m = xmask.land_mask_v4(sc.grey(v), N, v, valid_count=sc.valid_count)
            assert np.unique(_bins(m.A_m[~N])).size == 1, (name, v)
            assert m.eta == 0.0 and not m.L.any() and m.otsu_k == -1, (name, v)


@pytest.mark.s15(21)
def test_s15_21_e_upper_class_exactly_on_T():
    j = 100
    lower = 255.0 * (j + 0.5) / 256.0  # centre of bin j
    upper = 255.0 * (j + 1) / 256.0  # the upper edge of bin j = the lower edge of bin j + 1 = T
    for inset in (0, 10):
        R, C = 120, 150
        N = np.zeros((R, C), dtype=bool)
        if inset:
            N[:] = True
            N[inset:R - inset, inset:C - inset] = False
        A = np.full((R, C), lower)
        A[:, 60:] = upper
        A[N] = 0.0
        ref_k, _ = _ref_otsu(_ref_median(_ref_fill(A, N))[~N])
        assert ref_k == j  # precondition: bins j and j + 1 occupied, the split after bin j
        for v in VARIANTS:
            m = xmask.land_mask_v4(A, N, v)
            assert m.otsu_k == j and m.threshold == upper, (inset, v, m.otsu_k, m.threshold)
            assert np.array_equal(np.unique(m.A_m[~N]), np.array([lower, upper]))
            assert m.n_hi == 0  # the class A_m > T is empty: the values on T are in the lower class
            assert not m.L.any() and m.eta == 0.0, (inset, v, m.eta)


@pytest.mark.s15(21)
def test_s15_21_e_filled_N_blocks_do_not_move_the_otsu_split():
    """Section 3 step 2: the blocks of N, filled with the A of their nearest block not in N, "never enter
    Otsu". Three levels over the blocks not in N (60 on 20 columns, 110 on 70, 200 on 10) with N on the 40
    columns next to the darkest level: Otsu over the blocks not in N splits between 110 and 200; with the
    filled N blocks (40 more columns at 60) the split would move to between 60 and 110 and V3, which has no
    eta guard and a cap at 85%, would mark the 110 sea as land (review: test strength F1)."""
    R = 100
    N = np.zeros((R, 140), dtype=bool)
    N[:, :40] = True
    A = np.zeros((R, 140))
    A[:, 40:60] = 60.0
    A[:, 60:130] = 110.0
    A[:, 130:] = 200.0
    k110 = int(np.floor(110.0 * 256 / 255))  # the bin of 110: the split after it
    ref_k, _ = _ref_otsu(_ref_median(_ref_fill(A, N))[~N])
    wrong_k, _ = _ref_otsu(_ref_median(_ref_fill(A, N)).ravel())
    assert ref_k == k110 and wrong_k == int(np.floor(60.0 * 256 / 255))  # precondition: N would move k
    for v in VARIANTS:
        m = xmask.land_mask_v4(A, N, v)
        assert m.otsu_k == k110 and m.n_hi == 10 * R and m.n_val == 100 * R, (v, m.otsu_k, m.n_hi)
        if v == "V3":  # no eta guard: land = the 200 level only
            assert m.L[:, 130:].all() and not m.L[:, :130].any()


@pytest.mark.s15(21)
def test_s15_21_e_exact_tie_of_the_between_class_variance_takes_the_lowest_k():
    """Section 3 step 3: "k is the split with the largest between-class variance among those that leave both
    classes non-empty (ties: the lowest k)". Noise-free column bands at the centres of bins 72, 100 and 128
    with widths 30, 10 and 30 (70 x 70 blocks, no N): the splits after bin 72 and after bin 100 have exactly
    equal between-class variance (the scene is symmetric about bin 100), so k = 72, T = 255 x 73 / 256 and
    the upper class holds 40 of the 70 columns. A floating-point argmax may return k = 100 (review F3)."""
    R = C = 70
    centre = lambda b: 255.0 * (b + 0.5) / 256.0  # noqa: E731
    A = np.empty((R, C))
    A[:, :30], A[:, 30:40], A[:, 40:] = centre(72), centre(100), centre(128)
    N = np.zeros((R, C), dtype=bool)
    h = {72: 30 * R, 100: 10 * R, 128: 30 * R}
    n, S = sum(h.values()), sum(i * x for i, x in h.items())

    def between(k):  # n^2 n_0 n_1 / (255/256)^2 times the between-class variance, exact integers
        n0 = sum(x for i, x in h.items() if i <= k)
        s0 = sum(i * x for i, x in h.items() if i <= k)
        return Fraction((n0 * S - n * s0) ** 2, n0 * (n - n0))

    assert between(72) == between(100)  # an exact tie
    assert _ref_otsu(A.ravel())[0] == 72
    for v in VARIANTS:
        m = xmask.land_mask_v4(A, N, v)
        assert m.otsu_k == 72 and m.threshold == 255.0 * 73 / 256, (v, m.otsu_k)
        assert m.n_hi == 40 * R and m.upper_share == 40 / 70
        assert np.array_equal(m.L, np.repeat((np.arange(C) >= 30)[None, :], R, axis=0)), v
        assert m.eta_otsu == pytest.approx(0.875, rel=1e-15)  # (70 x 840)^2 / (30 x 40 x 70 x 47040) per row


@pytest.mark.s15(21)
def test_s15_21_e_every_block_in_N():
    N = np.ones((64, 80), dtype=bool)
    rng = np.random.default_rng(3)
    A = rng.uniform(0.0, 255.0, N.shape)
    vc = rng.integers(0, 128, N.shape).astype(np.int32)
    for v in VARIANTS:
        m = xmask.land_mask_v4(A, N, v)
        assert not m.L.any() and m.L.shape == N.shape and m.eta == 0.0
        m2 = xmask.land_mask_v4(A, N, v, valid_count=vc, workers=3)
        assert not m2.L.any()


@pytest.mark.s15(21)
def test_s15_21_e_no_block_in_N_fill_is_identity():
    rng = np.random.default_rng(4)
    R, C = 160, 180
    N = np.zeros((R, C), dtype=bool)
    land = np.zeros((R, C), dtype=bool)
    land[:, :70] = True
    for name, am, av in (("flat", SEA_MEAN_DB + 0.3 * rng.standard_normal((R, C)),
                          SEA_VH_DB + 0.6 * rng.standard_normal((R, C))),
                         ("coast", SEA_MEAN_DB + 11.0 * land + 0.1 * rng.standard_normal((R, C)),
                          SEA_VH_DB + 11.0 * land + 0.1 * rng.standard_normal((R, C)))):
        sc = _make_scene(name, N, am, av, rng, land=land, partial=False)
        for v in VARIANTS:
            m = xmask.land_mask_v4(sc.grey(v), N, v)
            assert m.filled == 0
            assert np.array_equal(m.A_m, ndimage.median_filter(sc.grey(v), size=7, mode="nearest"))
            ref = ref_land_mask(sc.grey(v), N, v)
            assert np.array_equal(m.L, ref.L) and m.otsu_k == ref.k, (name, v)
            assert m.eta == pytest.approx(ref.eta, rel=1e-12, abs=1e-15)
            if name == "coast":
                assert m.L.any()
            else:
                assert not m.L.any()


# ------------------------------------------------------------------ (f)

# Rule, test (21)(f): "on a full-size block grid with no-data wedges and blocks of 1 to 127 valid pixels, the
# fill computed once on the full grid followed by the median in row bands of at least three different heights,
# one of them not dividing the grid height, with a 3-row halo, each compared with the single call, gives A_m and
# L identical to the single call for every variant (for a banded median whose band height is set by the number
# of worker threads, 2, 3 and 4 threads give such heights on a grid of 1,550 rows)"
# Section 3 Implementation: "The fill of step 2 is computed once on the full block grid of the padded scene,
# never per band (a fill computed per band differs near the band edges); the banded median then runs on the
# filled grid."

F_ROWS, F_COLS = 1550, 1850


@functools.lru_cache(maxsize=None)
def scene_f() -> Scene:
    rng = np.random.default_rng(2112086)
    N, _s, _u = footprint(F_ROWS, F_COLS, 18)
    yy, xx = np.mgrid[0:F_ROWS, 0:F_COLS]
    land = ((yy - 700) ** 2 + (xx - 900) ** 2 <= 140 ** 2) & ~N
    am = SEA_MEAN_DB + 12.0 * land + 0.1 * rng.standard_normal((F_ROWS, F_COLS))
    av = SEA_VH_DB + 12.0 * land + 0.1 * rng.standard_normal((F_ROWS, F_COLS))
    return _make_scene("full-size 1550 x 1850 rot 18", N, am, av, rng, land=land)


def _fill_per_band(A: np.ndarray, N: np.ndarray, band: int) -> np.ndarray:
    out = A.copy()
    for r0 in range(0, A.shape[0], band):
        r1 = min(A.shape[0], r0 + band)
        out[r0:r1] = _ref_fill(A[r0:r1], N[r0:r1])
    return out


@pytest.mark.s15(21)
def test_s15_21_f_banded_median_after_full_grid_fill(monkeypatch):
    sc = scene_f()
    N = sc.N
    assert N.shape == (F_ROWS, F_COLS)
    vc = sc.valid_count
    assert ((vc >= 1) & (vc <= 127)).any() and (vc == 0).any()  # partial blocks and empty wedge blocks
    heights = {w: -(-F_ROWS // w) for w in (2, 3, 4)}
    assert heights == {2: 775, 3: 517, 4: 388} and len(set(heights.values())) == 3
    assert any(F_ROWS % h for h in heights.values())  # 517 and 388 do not divide 1,550
    fill_index = xmask.nearest_valid_index(N)  # once on the full grid, shared by every variant and band height
    orig = ndimage.median_filter
    calls: List[int] = []

    def spy(a, *args, **kw):
        calls.append(int(np.shape(a)[0]))
        return orig(a, *args, **kw)

    monkeypatch.setattr(seamask.ndimage, "median_filter", spy)
    for v in VARIANTS:
        calls.clear()
        single = xmask.land_mask_v4(sc.grey(v), N, v, workers=1, fill_index=fill_index, valid_count=vc)
        assert calls == [F_ROWS]  # the single call
        assert single.L.any(), v  # the comparison of L is not vacuous
        assert np.array_equal(single.A_m, orig(_ref_fill(sc.grey(v), N), size=7, mode="nearest"))
        for w, h in heights.items():
            calls.clear()
            banded = xmask.land_mask_v4(sc.grey(v), N, v, workers=w, fill_index=fill_index, valid_count=vc)
            # the median really ran in w row bands of height h plus a halo of at most 3 rows on each side
            assert len(calls) == w and max(calls) <= h + 6 and min(calls) < F_ROWS, (v, w, calls)
            assert np.array_equal(banded.A_m, single.A_m), (v, w)
            assert np.array_equal(banded.L, single.L), (v, w)
    # without a supplied fill index (computed inside, still on the full grid): the same result
    calls.clear()
    m = xmask.land_mask_v4(sc.grey("V2"), N, "V2", workers=3)
    assert np.array_equal(m.L, xmask.land_mask_v4(sc.grey("V2"), N, "V2", workers=1, fill_index=fill_index).L)


@pytest.mark.s15(21)
def test_s15_21_f_negative_control_fill_per_band_differs():
    """A fill computed per band (band height 517) differs from the fill on the full grid near the band edges,
    so the scene of (f) can tell the two apart."""
    sc = scene_f()
    A = sc.grey("V1")
    full = _ref_median(_ref_fill(A, sc.N))
    per_band = _ref_median(_fill_per_band(A, sc.N, 517))
    assert not np.array_equal(per_band, full)


# ------------------------------------------------------------------ (g)

# Rule, test (21)(g): "on synthetic VV and VH pixel planes (float32, dB) of at least 1,600 x 1,600 pixels, with
# sea at -18 dB (VV) and -25 dB (VH), speckle and a mainland coast 12 dB brighter than the sea in both channels
# covering about 30% of the valid area: no-data wedges at the convex corners of a rotated footprint and bands
# 24, 48 and 160 px wide inside both range edges, stored as -50 dB in both channels, and the same wedges and
# bands stored as -49.98 dB in both channels, give the same validity, N, valid-unit mask, A, A_m and L, for
# every variant, as the same wedges and bands stored as -32768, and so do the same planes stored in float16 with
# the wedges and bands at the float16 values -49.96875, -49.9375 and -49.90625 in both channels; a pixel with
# only its VV, or only its VH, at -50 dB or at -62.5 dB stays valid and is clipped to -50 dB where it lies below
# -50 dB, and a pixel with both channels at -49.85 dB, or at the float16 value -49.875, stays valid; under
# contingent C1 a pixel whose VV is at or below -49.9 dB is invalid whatever its VH"

G_H, G_W = 1700, 1650  # >= 1,600 x 1,600 px; padded to 2400 x 2400 (3 x 3 cells of 800 px)
G_GT = (xs.X0, xs.PIX_M, 0.0, xs.Y0, 0.0, -xs.PIX_M)
G_BANDS = (24, 48, 160)


@functools.lru_cache(maxsize=None)
def planes_g() -> dict:
    rng = np.random.default_rng(2112087)
    yy, xx = np.mgrid[0:G_H, 0:G_W].astype(np.float64)
    yy += 0.5
    xx += 0.5
    deg = 12.0
    t = math.radians(deg)
    u = (xx - G_W / 2) * math.cos(t) + (yy - G_H / 2) * math.sin(t)  # across-swath (range)
    v = -(xx - G_W / 2) * math.sin(t) + (yy - G_H / 2) * math.cos(t)  # along-track
    hu, hv = _alpha(G_H, G_W, deg, 0.97)
    inside = (np.abs(u) < hu) & (np.abs(v) < hv)
    land = inside & (v < -hv + 0.30 * 2 * hv)  # mainland across the swath at one end, ~30% of the footprint

    def speck(level):
        return (level + 10.0 * np.log10(rng.gamma(4.4, 1.0 / 4.4, (G_H, G_W)))).astype(np.float32)

    vv0 = speck(-18.0)
    vh0 = speck(-25.0)
    vv0[land] += np.float32(12.0)
    vh0[land] += np.float32(12.0)
    bands = {bw: inside & ((u < -hu + bw) | (u > hu - bw)) for bw in G_BANDS}
    return {"vv": vv0, "vh": vh0, "inside": inside, "land": land, "bands": bands}


def _pipeline(vv: np.ndarray, vh: np.ndarray, geom: SceneGeometry) -> dict:
    """Prepared planes -> validity, N, valid-unit mask, A, A_m and L of every variant (package API)."""
    vg = xview3.validity_grid(vv, geom, vh=vh)
    out = {"valid_vv": np.isfinite(vv), "valid_vh": np.isfinite(vh), "N": vg.N, "units": vg.unit_mask,
           "vc": vg.valid_count}
    fill_index = xmask.nearest_valid_index(vg.N)
    for v in VARIANTS:
        names, weights = xmask.variant_source(v)
        planes = [vv if n == "vv" else vh for n in names]
        A = xmask.grey_values(xview3.block_sums(planes, weights, geom), vg.valid_count)
        out[v] = (A, xmask.land_mask_v4(A, vg.N, v, fill_index=fill_index, valid_count=vg.valid_count))
    return out


def _same(ref: dict, got: dict, tag: str) -> None:
    assert np.array_equal(got["valid_vv"], ref["valid_vv"]) and np.array_equal(got["valid_vh"], ref["valid_vh"]), tag
    assert np.array_equal(got["N"], ref["N"]), tag
    assert np.array_equal(got["units"], ref["units"]), tag
    for v in VARIANTS:
        (A0, m0), (A1, m1) = ref[v], got[v]
        assert np.array_equal(A1, A0), (tag, v, "A")
        assert np.array_equal(m1.A_m, m0.A_m), (tag, v, "A_m")
        assert np.array_equal(m1.L, m0.L), (tag, v, "L")


@pytest.mark.s15(21)
def test_s15_21_g_floor_storage_float32_planes():
    p = planes_g()
    geom = SceneGeometry("g32", "validation", G_H, G_W, G_GT, xs.EPSG)
    assert (geom.R, geom.C) == (3, 3)
    share = p["land"].sum() / p["inside"].sum()
    assert 0.27 <= share <= 0.33  # about 30% of the valid area
    for bw in G_BANDS:
        bad = ~p["inside"] | p["bands"][bw]
        runs = {}
        for name, val in (("-32768", NODATA), ("-50", -50.0), ("-49.98", -49.98)):
            vv, vh = p["vv"].copy(), p["vh"].copy()
            vv[bad] = np.float32(val)
            vh[bad] = np.float32(val)
            xview3.make_valid(vv, vh)
            runs[name] = _pipeline(vv, vh, geom)
        ref = runs["-32768"]
        # the reference itself: valid exactly outside the wedges and bands; the coast is found by every variant
        assert np.array_equal(ref["valid_vv"], ~bad)
        assert not ref["units"].all() and ref["units"].any()  # the valid-unit mask is not trivial
        for v in VARIANTS:
            assert ref[v][1].L.any(), (bw, v)
        for name in ("-50", "-49.98"):
            _same(ref, runs[name], f"band {bw} px stored as {name} dB")
        # control: without the floor rule (validity of version 3.0) the -50 dB storage would change N
        vv3 = p["vv"].copy()
        vv3[bad] = np.float32(-50.0)
        valid3 = np.isfinite(vv3) & (vv3 != NODATA)
        vc3 = np.zeros((geom.block_rows, geom.block_cols), np.int64)
        pad = np.zeros((geom.Hp, geom.Wp), bool)
        pad[:G_H, :G_W] = valid3
        vc3[:] = pad.reshape(geom.block_rows, 16, geom.block_cols, 16).sum(axis=(1, 3))
        assert not np.array_equal(vc3 < 128, ref["N"])


def _write_decode(tmp_path, sid: str, vv16: np.ndarray, vh16: np.ndarray, *, vv_only: bool = False,
                  count_values: bool = False):
    xs.write_scene(tmp_path, "validation", sid, planes={"vv": vv16, "vh": vh16, "targets": []},
                   with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    geom = xview3.scene_geometry(infos["vv"], sid, "validation")
    dec = xview3.decode_scene(files, infos, gate=gate, vv_only=vv_only, count_values=count_values)
    return dec, geom, files.folder


@pytest.mark.s15(21)
def test_s15_21_g_floor_storage_float16_geotiff(tmp_path):
    """The same planes stored as float16 GeoTIFFs and read with the package reader (xview3.decode_scene)."""
    for x in (-49.96875, -49.9375, -49.90625, -49.875):
        assert float(np.float16(x)) == x  # exact float16 values
    p = planes_g()
    vv16_0 = p["vv"].astype(np.float16)
    vh16_0 = p["vh"].astype(np.float16)
    for bw in G_BANDS:
        bad = ~p["inside"] | p["bands"][bw]
        runs = {}
        for name, val in (("-32768", NODATA), ("-49.96875", -49.96875), ("-49.9375", -49.9375),
                          ("-49.90625", -49.90625)):
            vv16, vh16 = vv16_0.copy(), vh16_0.copy()
            vv16[bad] = np.float16(val)
            vh16[bad] = np.float16(val)
            sid = f"g16b{bw}v{len(runs)}"
            dec, geom, folder = _write_decode(tmp_path, sid, vv16, vh16)
            assert dec.vv.dtype == np.float32
            runs[name] = _pipeline(dec.vv, dec.vh, geom)
            shutil.rmtree(folder)
        ref = runs["-32768"]
        assert np.array_equal(ref["valid_vv"], ~bad)
        for v in VARIANTS:
            assert ref[v][1].L.any(), (bw, v)
        for name in ("-49.96875", "-49.9375", "-49.90625"):
            _same(ref, runs[name], f"float16 band {bw} px stored as {name} dB")


# hand cases: (VV, VH) as stored, expected validity under the joint rule, and under contingent C1 (VV alone)
HAND_F32 = [
    ((-50.0, -25.0), True, False),
    ((-62.5, -25.0), True, False),
    ((-18.0, -50.0), True, True),
    ((-18.0, -62.5), True, True),
    ((-49.85, -49.85), True, True),
    ((-49.9, -49.9), False, False),
    ((-49.98, -49.98), False, False),
    ((-50.0, -50.0), False, False),
    ((-62.5, -62.5), False, False),
    ((-50.0, -49.85), True, False),
    ((-49.85, -62.5), True, True),
    ((-49.95, -18.0), True, False),
    ((-18.0, -25.0), True, True),
]
HAND_F16 = [
    ((-49.90625, -49.90625), False, False),
    ((-49.875, -49.875), True, True),
    ((-49.96875, -49.96875), False, False),
    ((-49.9375, -49.9375), False, False),
    ((-50.0, -25.0), True, False),
    ((-62.5, -25.0), True, False),
    ((-18.0, -50.0), True, True),
    ((-18.0, -62.5), True, True),
    ((-49.90625, -25.0), True, False),
    ((-18.0, -25.0), True, True),
]


def _check_hand(cases, vv, vh, vv_c1):
    for i, ((a, b), ok, ok_c1) in enumerate(cases):
        assert bool(np.isfinite(vv[i])) is ok and bool(np.isfinite(vh[i])) is ok, (a, b)
        if ok:  # clipped to -50 dB where it lies below -50 dB, unchanged otherwise
            assert float(vv[i]) == max(float(np.float32(a)), CLIP_DB), (a, b)
            assert float(vh[i]) == max(float(np.float32(b)), CLIP_DB), (a, b)
        assert bool(np.isfinite(vv_c1[i])) is ok_c1, ("C1", a, b)
        if ok_c1:
            assert float(vv_c1[i]) == max(float(np.float32(a)), CLIP_DB)


@pytest.mark.s15(21)
def test_s15_21_g_hand_cases_float32_and_c1():
    vv = np.array([[c[0][0] for c in HAND_F32]], dtype=np.float32)
    vh = np.array([[c[0][1] for c in HAND_F32]], dtype=np.float32)
    vv1 = vv.copy()
    xview3.make_valid(vv, vh)
    xview3.make_valid(vv1, None)  # contingent C1: VV alone
    _check_hand(HAND_F32, vv[0], vh[0], vv1[0])


@pytest.mark.s15(21)
def test_s15_21_g_hand_cases_float16_decoded(tmp_path):
    n = len(HAND_F16)
    vv16 = np.full((4, n), -18.0, dtype=np.float16)
    vh16 = np.full((4, n), -25.0, dtype=np.float16)
    vv16[1] = [c[0][0] for c in HAND_F16]
    vh16[1] = [c[0][1] for c in HAND_F16]
    dec, _g, _f = _write_decode(tmp_path, "hand16", vv16, vh16)
    dec1, _g1, _f1 = _write_decode(tmp_path, "hand16c1", vv16, vh16, vv_only=True)
    assert dec1.vh is None
    _check_hand(HAND_F16, dec.vv[1], dec.vh[1], dec1.vv[1])


# ------------------------------------------------------------------ (h)

# Rule, test (21)(h): "the upper-class share cap, on flat sea with block noise of 0.1 dB, each case on an
# unrotated footprint inset from the grid border (so that N surrounds it) and on a rotated footprint: L is empty
# for every variant on a sea whose valid edge blocks (the blocks not in N with a block of N among their 8
# neighbours) are 10 dB darker than the sea, on a sea with calm lagoons 10 dB darker than the sea covering 5%
# and 10% of the blocks not in N, and on a sea with a valid dark band 1 to 3 blocks wide at -48 dB in both
# channels inside both range edges, and in each of these scenes at least one variant has c >= Delta and
# w_hi > 0.85, so that the cap is what empties L; on a noise-free two-level scene with a true contrast of 12 dB
# whose upper class holds 86% of the blocks not in N, L is empty, and with 84%, and with exactly 85%
# (100 n_hi = 85 n_val), its land is kept; and every scene of case (c) keeps its land as stated there"


def _lagoons(N: np.ndarray, share: float) -> np.ndarray:
    """Discs (calm lagoons) inside the footprint, away from its edges, covering >= share of the blocks not in N
    and less than share + 0.3%."""
    R, C = N.shape
    nonN = ~N
    need = int(math.ceil(share * nonN.sum()))
    centres = [(R * fy, C * fx) for fy in (0.32, 0.68) for fx in (0.3, 0.5, 0.7)]
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float64)
    r = 4.0
    while True:
        lag = np.zeros((R, C), bool)
        for cy, cx in centres:
            lag |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        lag &= nonN
        if lag.sum() >= need:
            break
        r += 0.05
    return lag


@functools.lru_cache(maxsize=None)
def scenes_h() -> Tuple[Scene, ...]:
    rng = np.random.default_rng(2112088)
    R, C = GRID
    out: List[Scene] = []
    for deg in (0, 12):
        N, _s, u = footprint(R, C, deg, scale=0.75 if deg == 0 else 0.92)
        nonN = ~N
        umin, umax = u[nonN].min(), u[nonN].max()
        feats = {"edge blocks -10 dB": (nonN & ndimage.binary_dilation(N, structure=EIGHT), "minus10")}
        for share in (0.05, 0.10):
            feats[f"lagoons {share} -10 dB"] = (_lagoons(N, share), "minus10")
        for wb in (1, 2, 3):
            feats[f"dark band {wb} blocks -48 dB"] = (nonN & ((u < umin + wb) | (u > umax - wb)), "m48")
        for name, (msk, kind) in feats.items():
            am = SEA_MEAN_DB + 0.1 * rng.standard_normal((R, C))
            av = SEA_VH_DB + 0.1 * rng.standard_normal((R, C))
            if kind == "minus10":
                am[msk] -= 10.0
                av[msk] -= 10.0
            else:
                am[msk] = -48.0 + 0.1 * rng.standard_normal(int(msk.sum()))
                av[msk] = -48.0 + 0.1 * rng.standard_normal(int(msk.sum()))
            sc = _make_scene(f"{name} rot {deg}", N, am, av, rng, land=msk)
            out.append(sc)
    return tuple(out)


@pytest.mark.s15(21)
def test_s15_21_h_cap_empties_dark_edge_lagoon_and_band_scenes():
    scs = scenes_h()
    assert len(scs) == 2 * 6
    for sc in scs:
        if sc.name.startswith("edge blocks") and "rot 0" in sc.name:
            # unrotated footprint inset from the grid border: N surrounds it
            nonN = np.argwhere(~sc.N)
            assert nonN[:, 0].min() > 0 and nonN[:, 1].min() > 0
            assert nonN[:, 0].max() < sc.N.shape[0] - 1 and nonN[:, 1].max() < sc.N.shape[1] - 1
        if sc.name.startswith("lagoons"):
            share = float(sc.name.split()[1])
            got = sc.land.sum() / (~sc.N).sum()
            assert share <= got < share + 0.003, (sc.name, got)
        r = _run(sc)
        operative = []
        for v in VARIANTS:
            m = r[v]
            assert not m.L.any(), (sc.name, v)
            if np.isfinite(m.threshold):
                n_hi = int(((m.A_m > m.threshold) & ~sc.N).sum())
                assert m.upper_share == n_hi / int((~sc.N).sum())  # w_hi = n_hi / n_val on A_m > T
            guard_ok = GUARD[v] is None or m.eta_otsu >= GUARD[v]
            if v == "V3" and m.otsu_k >= 0:
                assert m.guard_passed is True, (sc.name, "V3 has no eta guard")
            if m.contrast_db >= DELTA_DB and m.upper_share > 0.85 and guard_ok:
                operative.append(v)
                assert m.cap_passed is False and "cap" in m.empty_reasons
        assert operative, (sc.name, {v: (r[v].contrast_db, r[v].upper_share, r[v].eta_otsu) for v in VARIANTS})


@pytest.mark.s15(21)
def test_s15_21_h_cap_boundary_two_level():
    n_cols = 200  # 200 x 200 blocks, no block in N: n_val = 40,000
    for upper_cols, keep in ((172, False), (168, True), (170, True)):
        sc = _two_level(200, n_cols, 0, upper_cols, 12.0)
        r = _run(sc)
        for v in VARIANTS:
            m = r[v]
            assert m.contrast_db == pytest.approx(12.0, abs=1e-9)
            assert m.n_val == 40000 and m.n_hi == 200 * upper_cols
            if upper_cols == 170:
                assert CAP_DEN * m.n_hi == CAP_NUM * m.n_val  # exactly 85%
            if keep:
                assert m.cap_passed is True and np.array_equal(m.L, sc.land), (upper_cols, v)
            else:
                assert m.cap_passed is False and not m.L.any(), (upper_cols, v)


def _rotated_boundary_scene(pct: int, deg: float = 12.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A noise-free two-level scene (12 dB in both grey planes) on a footprint rotated by deg whose upper class
    holds exactly pct% of the blocks not in N: blocks of the far sea corner are moved into N until n_val is a
    multiple of 100, then the land (the blocks not in N from a column-major position on) is moved one block
    at a time until 100 n_hi = pct n_val, with n_hi counted on A_m by the code under test. Returns (N, A_mean,
    A_vh)."""
    R = C = 160
    N, _s, _u = footprint(R, C, deg)
    valid = np.flatnonzero((~N).T.ravel())  # column-major positions of the blocks not in N
    extra = valid.size % 100
    Nt = N.T.copy()
    Nt.ravel()[valid[:extra]] = True  # the first blocks of the leftmost columns: far from the land
    N = Nt.T.copy()
    n_val = int((~N).sum())
    assert n_val % 100 == 0
    target = pct * n_val // 100
    pos = np.flatnonzero((~N).T.ravel())

    def scene(j):
        land_t = np.zeros(R * C, dtype=bool)
        land_t[pos[j:]] = True
        land = land_t.reshape(C, R).T & ~N
        am = np.where(land, SEA_MEAN_DB + 12.0, SEA_MEAN_DB)
        av = np.where(land, SEA_VH_DB + 12.0, SEA_VH_DB)
        return _make_scene(f"rotated cap {pct}%", N, am, av, np.random.default_rng(0), land=land, partial=False)

    lo, hi = 0, pos.size  # n_hi decreases (weakly) as the land start j moves on: bisection, then a local scan
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xmask.land_mask_v4(scene(mid).grey("V3"), N, "V3").n_hi >= target:
            lo = mid
        else:
            hi = mid
    for j in range(max(0, lo - 40), min(pos.size, lo + 40)):
        sc = scene(j)
        if xmask.land_mask_v4(sc.grey("V3"), N, "V3").n_hi == target:
            return sc
    raise AssertionError(f"no land start gives exactly {pct}%")


@pytest.mark.s15(21)
def test_s15_21_h_cap_boundary_inset_and_rotated_footprints():
    """Test (21)(h), "each case on an unrotated footprint inset from the grid border (so that N surrounds it)
    and on a rotated footprint": the 86%, 84% and exactly 85% two-level scenes again with N present, where
    n_val counts the blocks not in N only (review: test strength F5)."""
    for upper_cols, keep in ((172, False), (168, True), (170, True)):
        sc = _two_level(220, 220, 10, upper_cols, 12.0)
        r = _run(sc)
        for v in VARIANTS:
            m = r[v]
            assert m.n_val == 200 * 200 and m.n_hi == 200 * upper_cols, (upper_cols, v)
            assert m.contrast_db == pytest.approx(12.0, abs=1e-9)
            if upper_cols == 170:
                assert CAP_DEN * m.n_hi == CAP_NUM * m.n_val
            if keep:
                assert m.cap_passed is True and np.array_equal(m.L, sc.land & ~sc.N), (upper_cols, v)
            else:
                assert m.cap_passed is False and not m.L.any() and "cap" in m.empty_reasons, (upper_cols, v)
    for pct, keep in ((86, False), (84, True), (85, True)):
        sc = _rotated_boundary_scene(pct)
        assert sc.N.any() and sc.N[0, 0] and sc.N[-1, -1]  # convex corners: no-data wedges around the footprint
        r = _run(sc)
        for v in VARIANTS:
            m = r[v]
            assert m.n_val == int((~sc.N).sum()) and CAP_DEN * m.n_hi == pct * m.n_val, (pct, v)
            assert m.contrast_db == pytest.approx(12.0, abs=1e-9)
            ref = ref_land_mask(sc.grey(v), sc.N, v)
            assert np.array_equal(m.L, ref.L), (pct, v)
            if keep:
                assert m.cap_passed is True and m.L.any(), (pct, v)
                assert (m.L & sc.land).sum() >= 0.95 * sc.land.sum(), (pct, v)
            else:
                assert m.cap_passed is False and not m.L.any() and "cap" in m.empty_reasons, (pct, v)


@pytest.mark.s15(21)
def test_s15_21_h_case_c_keeps_its_land_with_the_cap():
    for sc, r in results_c():
        for v in VARIANTS:
            m = r[v]
            assert m.cap_passed is True and m.upper_share <= 0.85, (sc.name, v)
            land = sc.land & ~sc.N
            assert (m.L & land).sum() / land.sum() >= 0.95, (sc.name, v)


# ------------------------------------------------------------------ (i)

# Rule, test (21)(i): "under contingent C1, L is empty for V1 and V3 (V2 is unavailable) on the scenes of case
# (c), no fill, median or Otsu is computed, and C2-X chooses V1"
# Section 3, Variant selection: "Under contingent C1, V2 is unavailable and s_VH is not computed."


@pytest.mark.s15(21)
def test_s15_21_i_contingent_c1_empty_mask_without_fill_median_or_otsu(monkeypatch):
    scs = scenes_c()  # built before the monkeypatches

    def boom(*a, **k):
        raise AssertionError("a fill, median or Otsu was computed under contingent C1")

    monkeypatch.setattr(seamask, "otsu", boom)
    monkeypatch.setattr(xmask, "otsu_exact", boom)  # the Otsu of version 4.0 (exact ties)
    monkeypatch.setattr(seamask, "bin_index", boom)
    monkeypatch.setattr(seamask, "median_filter_banded", boom)
    monkeypatch.setattr(xmask, "nearest_valid_index", boom)
    monkeypatch.setattr(ndimage, "distance_transform_edt", boom)
    monkeypatch.setattr(ndimage, "median_filter", boom)
    for sc in scs:
        for v in ("V1", "V3"):
            m = xmask.land_mask_v4(sc.grey(v), sc.N, v, c1=True, valid_count=sc.valid_count)
            assert not m.L.any() and m.n_land == 0 and m.A_m is None and m.c1 is True, (sc.name, v)
            assert "C1" in m.empty_reasons
            m3 = xmask.land_mask_v4(sc.grey(v), sc.N, v, workers=3, c1=True)
            assert not m3.L.any()
        with pytest.raises(ValueError):
            xmask.land_mask_v4(sc.grey("V2"), sc.N, "V2", c1=True)
    with pytest.raises(ValueError):
        xmask.variant_source("V2", vv_only=True)


@pytest.mark.s15(21)
def test_s15_21_i_c2x_chooses_v1_under_c1():
    unavailable = {"available": False, "ship_on_land": 0.0, "kappa": None}
    for s1, k1, s3, k3 in ((0.0, 0.2, 0.0, 0.9), (0.5, 0.9, 0.0, 0.1), (0.02, 0.0, 0.03, 0.0), (0.0, None, 0.0, 0.8)):
        stats = {"V1": {"available": True, "ship_on_land": s1, "kappa": k1}, "V2": dict(unavailable),
                 "V3": {"available": True, "ship_on_land": s3, "kappa": k3}}
        for v2_adm in (True, False):
            assert xmask.c2x_select(stats, c1=True, v2_admissible=v2_adm)[0] == "V1"
    # s_VH is not computed under C1: the decode counts of C1 have no VH count
    with pytest.raises(ValueError):
        xmask.vh_clip0_share([{"n_pixels": 10, "n_valid": 10, "n_floor": 0}])


# ------------------------------------------------------------------ (j)

# Rule, test (21)(j): "the admissibility of V2 in C2-X, on synthetic D sets of pixel planes: with pooled shares
# s_VH of 0.049 and 0.051 (n_45 and n_valid counted as in section 3, so that a pixel with VH at -50 dB and a
# valid VV counts in both, and a pixel at or below -49.9 dB in both channels counts in neither; a valid pixel
# whose stored VH value is -45 dB or -47 dB counts in n_45, and one at the float16 value -44.96875 dB or at
# -42 dB does not), V2 is admissible and inadmissible respectively; when V2 is inadmissible, it is not chosen
# when its kappa is the largest and V1 or V3 is admissible, and when no variant is admissible the smallest (i)
# is taken over V1, V2 and V3, so that V2 is chosen when its (i) is the smallest (also when its (i) is at most 1%
# and V1 and V3 have (i) above 1%) and V1 or V3 when its (i) is the smallest; with 20 n_45 = n_valid exactly, V2
# is admissible; on a D set whose scenes differ in n_valid, chosen so that the mean of the per-scene shares and
# s_VH lie on opposite sides of 0.05, the decision follows s_VH; and when V2 is inadmissible and no variant is
# admissible, equal smallest (i) of V1 and V3 gives V1, of V2 and V3 gives V2, and of V1 and V2 gives V1."
# Section 3, C2-X: "Choose the admissible variant with the largest kappa; kappas within 0.01 of each other count
# as ties, broken by the lower variant number. ... [A3] (Ties in (i) are broken by the lower variant number; the
# tie band of the kappa criterion is read as within 0.01 of the largest kappa.)"

COUNTED_VH = (-50.0, -47.0, -45.0)  # valid VV: counted in n_45 (and in n_valid)
DECOY_VH = (-44.96875, -42.0, -40.0)  # valid, not counted in n_45
FLOOR_BOTH = (-50.0, -49.9375, -62.5)  # both channels: invalid, counted in neither


def _clip0_planes(shape: Tuple[int, int], n_counted: int, *, n_nodata: int, n_floor: int, n_decoy: int,
                  seed: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """float16 VV and VH planes: sea VV near -18 dB and VH near -25 dB (all valid, VH far above -45 dB),
    n_nodata pixels at -32768 in both channels, n_floor pixels at or below -49.9 dB in both channels, n_counted
    valid pixels with VH at -50, -47 or -45 dB (VV valid) and n_decoy valid pixels with VH at -44.96875, -42 or
    -40 dB. Returns (vv16, vh16, expected n_45, expected n_valid)."""
    rng = np.random.default_rng(seed)
    n = shape[0] * shape[1]
    vv = (-18.0 + rng.uniform(-1.0, 1.0, n)).astype(np.float16)
    vh = (-25.0 + rng.uniform(-1.0, 1.0, n)).astype(np.float16)
    pos = rng.permutation(n)
    i = 0
    take = lambda k: pos[i:i + k]  # noqa: E731
    sel = take(n_nodata)
    vv[sel], vh[sel] = NODATA, NODATA
    i += n_nodata
    sel = take(n_floor)
    vals = np.resize(np.array(FLOOR_BOTH, np.float16), n_floor)
    vv[sel], vh[sel] = vals, vals
    i += n_floor
    sel = take(n_counted)
    vh[sel] = np.resize(np.array(COUNTED_VH, np.float16), n_counted)
    i += n_counted
    sel = take(n_decoy)
    vh[sel] = np.resize(np.array(DECOY_VH, np.float16), n_decoy)
    i += n_decoy
    return vv.reshape(shape), vh.reshape(shape), n_counted, n - n_nodata - n_floor


def _counts(vv16: np.ndarray, vh16: np.ndarray) -> dict:
    """Decode counts of section 3 on the stored values (float16 read as float32, as the package reader does)."""
    return xview3.value_counts_v4(vv16.astype(np.float32), vh16.astype(np.float32))


def _stats(i: Tuple[float, float, float], k: Tuple[float, float, float] = (0.5, 0.5, 0.5)) -> dict:
    return {v: {"available": True, "ship_on_land": i[n], "kappa": k[n]} for n, v in enumerate(VARIANTS)}


@pytest.mark.s15(21)
def test_s15_21_j_v2_admissibility_at_0049_and_0051_from_decoded_planes(tmp_path):
    for x in COUNTED_VH + DECOY_VH:
        assert float(np.float16(x)) == x
    assert float(np.nextafter(np.float16(-45.0), np.float16(0.0))) == -44.96875  # the next float16 above -45 dB
    decisions = {}
    for target, per_scene in ((0.049, (1431, 1431, 1431)), (0.051, (1489, 1489, 1489))):
        counts = {}
        exp45 = expval = 0
        for k, n45 in enumerate(per_scene):
            vv16, vh16, e45, ev = _clip0_planes((150, 200), n45, n_nodata=400, n_floor=400, n_decoy=600,
                                                seed=int(target * 1000) * 10 + k)
            sid = f"d{int(target * 1000)}s{k}"
            dec, _g, folder = _write_decode(tmp_path, sid, vv16, vh16, count_values=True)
            vc = dec.value_counts
            assert vc["n_vh_le_45"] == e45 and vc["n_valid"] == ev == int(np.isfinite(dec.vv).sum()), sid
            counts[sid] = vc
            exp45 += e45
            expval += ev
            shutil.rmtree(folder)
        assert expval == 87600 and exp45 == {0.049: 4293, 0.051: 4467}[target]
        share = xmask.vh_clip0_share(counts)
        assert share["n_45"] == exp45 and share["n_valid"] == expval
        assert share["s_VH"] == pytest.approx(target, abs=0.0005)
        decisions[target] = share["v2_admissible"]
        # V2 holding the largest kappa, every variant with (i) <= 1%
        choice_kappa = xmask.c2x_select(_stats((0.005, 0.004, 0.008), (0.50, 0.70, 0.55)),
                                        v2_admissible=share["v2_admissible"])[0]
        # no variant admissible, V2 with the smallest (i): the fallback runs over V1, V2 and V3
        choice_fallback = xmask.c2x_select(_stats((0.030, 0.020, 0.025)), v2_admissible=share["v2_admissible"])[0]
        assert choice_kappa == {0.049: "V2", 0.051: "V3"}[target], target
        assert choice_fallback == "V2", target
    assert decisions == {0.049: True, 0.051: False}


@pytest.mark.s15(21)
def test_s15_21_j_level_hand_cases_float16(tmp_path):
    """VH at -45, -47, -50 and -62.5 dB with VV -18 dB counted; at -44.96875, -42 and -40 dB not counted; a pixel
    at -50 dB in both channels and a -32768 pixel counted in neither n_45 nor n_valid (n_45 = 4, n_valid = 7)."""
    vv16 = np.array([[-18, -18, -18, -18, -18, -18, -18, -50, NODATA]], dtype=np.float16)
    vh16 = np.array([[-45, -47, -50, -62.5, -44.96875, -42, -40, -50, NODATA]], dtype=np.float16)
    dec, _g, _f = _write_decode(tmp_path, "lvl16", vv16, vh16, count_values=True)
    vc = dec.value_counts
    assert vc["n_vh_le_45"] == 4 and vc["n_valid"] == 7
    share = xmask.vh_clip0_share([vc])
    assert share["n_45"] == 4 and share["n_valid"] == 7 and share["v2_admissible"] is False


@pytest.mark.s15(21)
def test_s15_21_j_exact_boundary_20_n45_equals_n_valid():
    for n45s, admissible in (((1460, 1460, 1460), True), ((1460, 1460, 1461), False)):
        counts = []
        for k, n45 in enumerate(n45s):
            vv16, vh16, e45, ev = _clip0_planes((150, 200), n45, n_nodata=400, n_floor=400, n_decoy=300, seed=70 + k)
            c = _counts(vv16, vh16)
            assert c["n_vh_le_45"] == e45 and c["n_valid"] == ev
            counts.append(c)
        share = xmask.vh_clip0_share(counts)
        assert share["n_valid"] == 87600
        if admissible:
            assert 20 * share["n_45"] == share["n_valid"]
        else:
            assert 20 * share["n_45"] == share["n_valid"] + 20
        assert share["v2_admissible"] is admissible


@pytest.mark.s15(21)
def test_s15_21_j_decision_follows_pooled_s_vh_not_mean_of_shares():
    # scene A: 1,000 valid pixels; scene B: 20,000 valid pixels (21,000 pixels with 1,000 invalid)
    cases = (((200, 400), True),  # shares 0.20 and 0.02: mean 0.11 > 0.05, pooled 600 / 21,000 < 0.05
             ((0, 1200), False))  # shares 0.00 and 0.06: mean 0.03 < 0.05, pooled 1,200 / 21,000 > 0.05
    for (na, nb), admissible in cases:
        va, ha, ea, eva = _clip0_planes((40, 25), na, n_nodata=0, n_floor=0, n_decoy=50, seed=81)
        vb, hb, eb, evb = _clip0_planes((150, 140), nb, n_nodata=500, n_floor=500, n_decoy=200, seed=82)
        assert (eva, evb) == (1000, 20000)
        share = xmask.vh_clip0_share({"A": _counts(va, ha), "B": _counts(vb, hb)})
        mean_share = 0.5 * (ea / eva + eb / evb)
        pooled = (ea + eb) / (eva + evb)
        assert (mean_share > 0.05) != (pooled > 0.05)  # opposite sides of 0.05
        assert share["s_VH"] == pytest.approx(pooled, abs=1e-15)
        assert share["v2_admissible"] is admissible is (pooled <= 0.05)


@pytest.mark.s15(21)
def test_s15_21_j_v2_inadmissible_choices_and_ties():
    sel = lambda i, k=(0.5, 0.5, 0.5), adm=False: xmask.c2x_select(_stats(i, k), v2_admissible=adm)[0]  # noqa: E731
    # V2 inadmissible with the largest kappa, V1 or V3 admissible: V2 is not chosen
    assert sel((0.0, 0.0, 0.0), (0.60, 0.90, 0.70)) == "V3"
    assert sel((0.0, 0.0, 0.02), (0.60, 0.90, 0.70)) == "V1"
    assert sel((0.0, 0.0, 0.0), (0.60, 0.90, 0.70), True) == "V2"
    # the kappa band is read from the largest kappa among the admissible variants (after V2 is removed)
    assert sel((0.0, 0.0, 0.0), (0.688, 0.700, 0.695)) == "V1"
    assert sel((0.0, 0.0, 0.0), (0.684, 0.692, 0.700), True) == "V2"  # within 0.01 of the largest, not chained
    # no variant admissible: the smallest (i) over V1, V2 and V3
    assert sel((0.020, 0.010, 0.020)) == "V2"  # V2 fails only the V2 condition
    assert sel((0.030, 0.005, 0.020)) == "V2"  # V2's (i) at most 1%, V1 and V3 above 1%
    assert sel((0.030, 0.025, 0.015)) == "V3"
    assert sel((0.015, 0.025, 0.030)) == "V1"
    # ties in (i) go to the lower variant number
    assert sel((0.020, 0.030, 0.020)) == "V1"  # V1 and V3
    assert sel((0.030, 0.020, 0.020)) == "V2"  # V2 and V3
    assert sel((0.020, 0.020, 0.030)) == "V1"  # V1 and V2
