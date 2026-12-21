"""xView3 land masks, official land, groups, C2-X and C-X3 (sarscreen.xmask; ANALYSIS_RULE_v4.md section 3,
section 11 item 13 and section 14), section 15 test (14) and the xView3 form of test (7), under rule
version 4.0 (the land mask with the fill, the contrast condition and the cap; C2-X with the V2 condition
and C1). Test (21) itself lives in tests/test_xmask_v4.py.

Synthetic data only: dB planes built here with NaN no-data wedges and sizes that are not multiples of
the cell, bathymetry arrays of known geometry, and GeoTIFF bathymetry files written with
``tests/_tiffwrite.py`` in ``tmp_path`` (area and PixelIsPoint raster types) and read back through
``sarscreen.geotiff``. Block sums and validity counts, which ``xview3`` (group G-A) computes in the
pipeline, are computed here on explicitly padded planes by a small local reference.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

from sarscreen import geotiff, rule_v3, rule_v4, seamask, synthetic, xmask, xtypes, xview3

import _tiffwrite as tw

SceneGeometry, BathyRaster = xtypes.SceneGeometry, xtypes.BathyRaster

OPEN, COASTAL = rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL
EPSG = 32633
GT_VV = (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)  # 10 m pixels, north up
H0, W0 = 1000, 1300  # not multiples of 160 or 800: padded to 1120 x 1440 at unit 160


def _geom(H=H0, W=W0, unit=160, gt=GT_VV, epsg=EPSG):
    return SceneGeometry("S1", "validation", H, W, gt, epsg, unit)


def _bathy(values, origin=(499500.0, 7000500.0), px=500.0, epsg=EPSG, raster_type="area"):
    """Axis-aligned 500 m bathymetry raster; with the default origin, VV pixel-corner (x, y) maps to
    bathymetry pixel-corner (1 + x / 50, 1 + y / 50)."""
    gt = (origin[0], px, 0.0, origin[1], 0.0, -px)
    return BathyRaster(np.asarray(values, dtype=np.float32), gt, epsg, raster_type)


def _land_columns(n_cols_land, shape=(24, 32)):
    v = np.full(shape, -100.0, dtype=np.float32)
    v[:, :n_cols_land] = 5.0
    return v


def _block_arrays(planes, weights, geom):
    """Local reference for xview3.block_sums and block_valid_counts: explicit padding of the unpadded
    NaN-invalid planes to (H', W') with invalid pixels, then exact per-block sums in float64."""
    b = geom.block
    padded = [np.pad(np.asarray(p, dtype=np.float64), ((0, geom.Hp - geom.H), (0, geom.Wp - geom.W)),
                     constant_values=np.nan) for p in planes]
    valid = np.isfinite(padded[0])
    s = np.zeros(valid.shape)
    for p, w in zip(padded, weights):
        s += w * np.where(valid, p, 0.0)
    shape4 = (geom.Hp // b, b, geom.Wp // b, b)
    return s.reshape(shape4).sum(axis=(1, 3)), valid.reshape(shape4).sum(axis=(1, 3)).astype(np.int32)


def _db_scene(H=H0, W=W0, seed=0, land_x=400, wedge=True):
    """Dual-pol dB planes (float32, NaN at invalid pixels, valid values clipped at -50 dB): speckled sea
    near -20 dB (VV) / -27 dB (VH), brighter land left of a wavy coast near column land_x, and a
    no-data wedge in the lower-right corner. Returns (vv, vh, true land pixels)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    coast = land_x + 30.0 * np.sin(yy / 90.0) if land_x else np.full((H, W), -1.0)
    land = xx < coast
    vv = 10.0 * np.log10(rng.gamma(4.0, 0.25, (H, W)) * np.where(land, 10 ** -0.5, 10 ** -2.0))
    vh = 10.0 * np.log10(rng.gamma(4.0, 0.25, (H, W)) * np.where(land, 10 ** -1.2, 10 ** -2.7))
    if wedge:
        nodata = xx + 2 * yy > W + 2 * H - 500
        vv[nodata] = np.nan
        vh[nodata] = np.nan
    vv = np.maximum(vv, rule_v3.DB_CLIP_FLOOR)
    vh = np.maximum(vh, rule_v3.DB_CLIP_FLOOR)
    return vv.astype(np.float32), vh.astype(np.float32), land


def _grey(vv, vh, geom, variant):
    names, weights = xmask.variant_source(variant)
    planes = [{"vv": vv, "vh": vh}[n] for n in names]
    sum_a, count = _block_arrays(planes, weights, geom)
    return xmask.grey_values(sum_a, count), count < rule_v3.NODATA_BLOCK_MIN_VALID, count


def _contour_at(xs, ys):
    """One contour whose vertices sit at the continuous positions (x, y): stored as (row, col)."""
    return np.column_stack((np.asarray(ys, float) - 0.5, np.asarray(xs, float) - 0.5))


# ------------------------------------------------------------------ grey values and land masks


def test_variant_source_planes_and_weights():
    assert xmask.variant_source("V1") == (("vv", "vh"), (0.5, 0.5))
    assert xmask.variant_source("V3") == (("vv", "vh"), (0.5, 0.5))
    assert xmask.variant_source("V2") == (("vh",), (1.0,))
    for v in ("V1", "V3"):
        assert xmask.variant_source(v, vv_only=True) == (("vv",), (1.0,))
    with pytest.raises(ValueError, match="C1"):
        xmask.variant_source("V2", vv_only=True)
    with pytest.raises(ValueError):
        xmask.variant_source("V4")


def test_grey_values_hand_cases():
    """A = 255 (a + 50) / 60 on the valid-pixel mean, clipped to [0, 255], not rounded; 0 without a valid pixel."""
    count = np.array([[256, 2, 1, 0], [128, 4, 3, 7]], dtype=np.int32)
    a = np.array([[-50.0, -20.0, 10.0, 99.0], [20.0, -49.9, -35.0, 0.0]])
    A = xmask.grey_values(a * count, count)
    assert A.dtype == np.float64
    assert A[0, 0] == 0.0 and A[0, 1] == 127.5 and A[0, 2] == 255.0  # floor, middle, +10 dB ceiling
    assert A[0, 3] == 0.0  # no valid pixel: A = 0 whatever the sum
    assert A[1, 0] == 255.0  # +20 dB clipped to 255
    assert A[1, 1] == pytest.approx(255 * 0.1 / 60, abs=1e-12)  # 0.425: kept as a float
    assert A[1, 2] == pytest.approx(63.75, abs=1e-12) and A[1, 3] == pytest.approx(212.5, abs=1e-12)
    with pytest.raises(ValueError):
        xmask.grey_values(np.zeros((2, 3)), np.zeros((2, 2), np.int32))
    with pytest.raises(ValueError):
        xmask.grey_values(np.zeros((1, 2)), np.array([[1, -1]]))
    with pytest.raises(ValueError):  # an invalid pixel leaked into a counted block
        xmask.grey_values(np.array([[np.nan, 0.0]]), np.array([[3, 0]]))
    # a NaN sum is harmless where the block has no valid pixel
    assert xmask.grey_values(np.array([[np.nan]]), np.array([[0]]))[0, 0] == 0.0


def test_grey_values_on_padded_planes_with_wedge():
    """Sizes not multiples of the cell: padding blocks hold no valid pixel (A = 0, in N); a block with exactly
    128 valid pixels is not in N; values match the direct per-block mean of (VV + VH) / 2."""
    geom = _geom()
    vv, vh, _ = _db_scene(seed=1)
    A, N, count = _grey(vv, vh, geom, "V1")
    assert A.shape == N.shape == (geom.block_rows, geom.block_cols) == (70, 90)
    # rows 1000..1119 and columns 1300..1439 are padding: block rows >= 63, block columns >= 82
    assert (count[63:, :] == 0).all() and (count[:, 82:] == 0).all()
    assert (A[63:, :] == 0).all() and (A[:, 82:] == 0).all() and N[63:, :].all() and N[:, 82:].all()
    # block row 62 holds rows 992..1007, of which 8 are in the raster: 128 valid pixels, not no-data
    assert count[62, 10] == 128 and not N[62, 10]
    # block column 81 holds columns 1296..1311, of which 4 are in the raster: 64 valid pixels, no-data
    assert count[10, 81] == 64 and N[10, 81]
    # the wedge: a block inside it has no valid pixel
    assert count[60, 80] == 0 and N[60, 80] and A[60, 80] == 0.0
    for i, j in ((0, 0), (5, 40), (30, 70), (62, 10)):
        sub_vv = vv[16 * i:16 * i + 16, 16 * j:16 * j + 16].astype(np.float64)
        sub_vh = vh[16 * i:16 * i + 16, 16 * j:16 * j + 16].astype(np.float64)
        mean = np.nanmean((sub_vv + sub_vh) / 2.0)
        assert A[i, j] == pytest.approx(255.0 * (mean + 50.0) / 60.0, rel=1e-12)
    # V2: VH only
    A2, N2, _ = _grey(vv, vh, geom, "V2")
    sub = vh[16 * 5:16 * 6, 16 * 40:16 * 41].astype(np.float64)
    assert A2[5, 40] == pytest.approx(255.0 * (sub.mean() + 50.0) / 60.0, rel=1e-12)
    assert np.array_equal(N2, N)


def test_land_mask_v4_with_N_empty_keeps_the_v2_steps_and_adds_the_contrast_condition():
    """With N empty and A the version 2.0 grey plane 0.5 (vv_bm + vh_bm) (VH alone for V2), the fill is the
    identity, so A_m and T equal the version 2.0 values and Otsu's eta equals them to rounding (computed
    exactly in version 4.0). L equals seamask.land_mask when
    c >= 8.0 dB, the cap passes and no value of A_m lies exactly on T (the strict comparison of version 4.0
    differs from the version 2.0 bin comparison only there); L is empty when c < 8.0 dB."""
    G = synthetic.TEST_GEOMETRY
    kept = emptied = 0
    for seed, kw in ((11, {}), (12, {"coast": False, "range_gradient_db": 6.0}), (14, {"coast": False})):
        sc = synthetic.make_scene(G, seed=seed, **kw)
        vvb, vhb = seamask.block_means(sc.vv), seamask.block_means(sc.vh)
        assert not seamask.nodata_blocks(vvb, vhb).any()
        N = np.zeros(vvb.shape, dtype=bool)
        assert xmask.nearest_valid_index(N) is None
        for v in rule_v3.VARIANT_ORDER:
            A = vhb if v == "V2" else 0.5 * (vvb + vhb)
            ref = seamask.land_mask(vvb, vhb, v)
            got = xmask.land_mask_v4(A, N, v)
            assert got.variant == v and np.array_equal(got.A_m, ref.A_m) and got.filled == 0
            # eta: version 4.0 computes it exactly (xmask.otsu_exact, review F3), version 2.0 in floating point
            assert got.threshold == ref.threshold and np.array_equal(got.N, N)
            assert got.eta_otsu == pytest.approx(ref.eta, rel=1e-12, abs=1e-15)
            on_T = bool((got.A_m == got.threshold).any())
            if got.contrast_db >= rule_v4.LANDMASK_MIN_CONTRAST_DB[v] and got.cap_passed and not on_T:
                assert np.array_equal(got.L, ref.L) and got.has_land == ref.has_land
                kept += got.has_land
            if got.contrast_db < 8.0:
                assert not got.has_land and "contrast" in got.empty_reasons and not got.contrast_passed
                emptied += ref.has_land  # land under version 2.0, none under version 4.0
    assert kept >= 3 and emptied >= 2


@pytest.mark.s15(7, 14)
def test_s15_14_banded_land_mask_identical_for_every_worker_count():
    """Section 15 test (7), xView3 form under rule version 4.0: on a float dB scene with a no-data wedge,
    padding and blocks of 1 to 127 valid pixels (N non-empty), the fill computed once on the full block
    grid followed by the banded 7 x 7 median (3-row halo, mode nearest at the true borders) in any number
    of threads gives the same A_m, Otsu threshold, eta and L as one scipy.ndimage.median_filter call on
    the filled grid, for every variant."""
    geom = _geom()
    vv, vh, _ = _db_scene(seed=2)
    for v in rule_v3.VARIANT_ORDER:
        A, N, count = _grey(vv, vh, geom, v)
        idx = xmask.nearest_valid_index(N)
        assert idx is not None and (N & (count >= 1)).any()  # partial blocks of N are filled too
        ref = xmask.land_mask_v4(A, N, v, workers=1, fill_index=idx, valid_count=count)
        filled = A[idx[0], idx[1]]
        assert np.array_equal(filled[~N], A[~N])
        assert np.array_equal(ref.A_m, ndimage.median_filter(filled, size=7, mode="nearest"))
        assert ref.guard_passed and ref.contrast_passed and ref.cap_passed and ref.has_land
        assert ref.filled == int(N.sum()) and ref.n_partial == int((N & (count >= 1)).sum()) > 0
        for w in (2, 3, 4, 8, 64):
            got = xmask.land_mask_v4(A, N, v, workers=w, fill_index=idx)
            assert np.array_equal(got.A_m, ref.A_m) and np.array_equal(got.L, ref.L), (v, w)
            assert got.threshold == ref.threshold and got.eta == ref.eta and got.guard_passed == ref.guard_passed
            assert got.contrast_db == ref.contrast_db and got.upper_share == ref.upper_share
        assert np.array_equal(xmask.land_mask_v4(A, N, v, workers=3).L, ref.L)  # fill computed inside


def test_land_mask_v4_recovers_land_and_never_marks_no_data():
    geom = _geom()
    vv, vh, land = _db_scene(seed=3)
    pad = np.zeros((geom.Hp, geom.Wp), bool)
    pad[:geom.H, :geom.W] = land
    truth = pad.reshape(geom.block_rows, 16, geom.block_cols, 16).mean(axis=(1, 3)) > 0.5
    for v in rule_v3.VARIANT_ORDER:
        A, N, _ = _grey(vv, vh, geom, v)
        lm = xmask.land_mask_v4(A, N, v)
        assert lm.guard_passed and lm.eta >= 0.80
        assert lm.contrast_db >= 8.0 and lm.upper_share <= 0.85 and lm.empty_reasons == ()
        assert not (lm.L & N).any()  # C = {A_m > T} minus N
        assert np.mean(lm.L[~N] == truth[~N]) > 0.97, v
        assert lm.n_land == int(lm.L.sum()) and lm.n_val == int((~N).sum())


def test_land_mask_v4_eta_guards_and_scenes_without_valid_blocks():
    """A grey ramp across the columns is a uniform histogram (Otsu effectiveness near 0.75): below the V1 guard
    (0.80, no land), above the V2 guard (0.70) and unguarded for V3, which take the bright side as land (the
    contrast of the two halves of a 50 to 144 grey ramp is about 11 dB). N blocks are filled with their
    nearest block outside N, excluded from Otsu and from L."""
    A = np.tile(np.linspace(50.0, 150.0, 90), (70, 1))
    N = np.zeros((70, 90), bool)
    N[:, 85:] = True
    masks = {v: xmask.land_mask_v4(A, N, v) for v in rule_v3.VARIANT_ORDER}
    eta = masks["V1"].eta
    assert 0.70 <= eta < 0.80 and all(m.eta == eta for m in masks.values())
    assert not masks["V1"].guard_passed and not masks["V1"].has_land and masks["V1"].L.dtype == bool
    assert masks["V1"].empty_reasons == ("eta guard",) and masks["V1"].contrast_passed  # c logged anyway
    k = masks["V2"].threshold
    for v in ("V2", "V3"):
        m = masks[v]
        assert m.guard_passed and m.contrast_db >= 8.0 and m.upper_share <= 0.85
        assert np.array_equal(m.A_m[~N], A[~N])  # the median of a column ramp is the ramp (fill: column 84)
        cols = np.nonzero(m.L.any(axis=0))[0]
        assert m.L[:, cols].all() and not (m.L & N).any()  # whole columns, never in N
        assert A[0, cols].min() > k >= A[0, cols[0] - 1] and cols.max() == 84  # strict A_m > T
    # a scene made only of no-data blocks: no fill, no Otsu, no land for every variant (V3 has no guard)
    for v in rule_v3.VARIANT_ORDER:
        lm = xmask.land_mask_v4(np.zeros((10, 12)), np.ones((10, 12), bool), v)
        assert not lm.has_land and not lm.guard_passed and lm.A_m is None
        assert lm.empty_reasons == ("no block outside N",) and lm.filled == 0 and lm.eta == 0.0
    with pytest.raises(ValueError):
        xmask.land_mask_v4(np.zeros((4, 4)), np.zeros((4, 5), bool), "V1")
    with pytest.raises(ValueError):
        xmask.land_mask_v4(np.full((4, 4), np.nan), np.zeros((4, 4), bool), "V1")
    with pytest.raises(ValueError):
        xmask.land_mask_v4(np.zeros((4, 4)), np.zeros((4, 4), bool), "V9")
    assert not hasattr(xmask, "land_mask_v3")  # every caller uses the version 4.0 mask


def test_flat_open_sea_next_to_empty_blocks_has_no_land_under_v4():
    """The version 3.0 defect (empty blocks with A = 0 entering the 7 x 7 median made a perfectly flat open
    sea 'land' next to the no-data region: every sea block but 2 was L) is gone: the fill gives every N
    block the value of its nearest sea block, so no A_m of a block outside N leaves the range of A over the
    blocks outside N, and the flat sea has c far below 8.0 dB, so L is empty and no ship falls on land.
    A sea with a 6 dB range trend also stays without land."""
    geom = _geom()
    vv, vh, _ = _db_scene(seed=0, land_x=0, wedge=False)
    ships = (np.array([100, 500, 900]), np.array([300, 700, 1100]))
    for v in rule_v3.VARIANT_ORDER:
        A, N, _ = _grey(vv, vh, geom, v)
        lm = xmask.land_mask_v4(A, N, v)
        assert A[~N].min() <= lm.A_m[~N].min() and lm.A_m[~N].max() <= A[~N].max()
        assert not lm.has_land and lm.contrast_db < 8.0 and "contrast" in lm.empty_reasons
        assert xmask.ship_on_land([lm.L], [ships]) == 0.0
    trend = np.linspace(0.0, -6.0, geom.W, dtype=np.float32)[None, :]
    for v in rule_v3.VARIANT_ORDER:
        A2, N2, _ = _grey(vv + trend, vh + trend, geom, v)
        lm2 = xmask.land_mask_v4(A2, N2, v)
        assert not lm2.has_land and lm2.contrast_db < 8.0


def test_nearest_valid_index_and_fill_index_checks():
    N = np.zeros((5, 6), bool)
    assert xmask.nearest_valid_index(N) is None  # nothing to fill: the identity
    N[1:4, 2:5] = True
    N[0, 0] = True
    rows, cols = xmask.nearest_valid_index(N)
    assert rows.shape == cols.shape == N.shape
    assert not N[rows, cols].any()  # every block maps to a block outside N
    ii, jj = np.nonzero(~N)
    assert np.array_equal(rows[ii, jj], ii) and np.array_equal(cols[ii, jj], jj)
    assert (rows[2, 3], cols[2, 3]) in ((2, 1), (2, 5), (0, 3), (4, 3))  # distance 2: ties as scipy returns them
    _d, ref = ndimage.distance_transform_edt(N, return_indices=True)
    assert np.array_equal(rows, ref[0]) and np.array_equal(cols, ref[1])
    with pytest.raises(ValueError):
        xmask.nearest_valid_index(np.ones((3, 3), bool))
    with pytest.raises(ValueError):
        xmask.nearest_valid_index(np.zeros(4, bool))
    A = np.arange(30, dtype=np.float64).reshape(5, 6)
    lm = xmask.land_mask_v4(A, N, "V3", fill_index=(rows, cols))
    assert lm.filled == int(N.sum()) == 10
    other = np.zeros_like(N)
    other[0, 1] = True
    with pytest.raises(ValueError, match="nearest_valid_index"):  # a fill index of another N
        xmask.land_mask_v4(A, N, "V1", fill_index=xmask.nearest_valid_index(other))
    with pytest.raises(ValueError, match="nearest_valid_index"):
        xmask.land_mask_v4(A, N, "V1", fill_index=(np.zeros_like(rows), np.zeros_like(cols)))
    with pytest.raises(ValueError):
        xmask.land_mask_v4(A, N, "V1", fill_index=(rows,))
    with pytest.raises(ValueError, match="valid_count"):
        xmask.land_mask_v4(A, N, "V1", valid_count=np.full(N.shape, 256))


def _two_level(shape, frac, delta_db, base=100.0, N=None):
    """Noise-free two-level grid: the first round(frac * n) blocks outside N (row-major) at base + delta, the
    rest at base; N blocks hold 0. Returns (A, N)."""
    N = np.zeros(shape, bool) if N is None else N
    A = np.full(shape, base)
    idx = np.flatnonzero(~N.ravel())
    k = int(round(frac * idx.size))
    A.ravel()[idx[:k]] = base + delta_db * 255.0 / 60.0
    A[N] = 0.0
    return A, N


def test_land_mask_v4_reasons_contrast_cap_and_empty_class():
    shape = (60, 80)
    # contrast condition: c = 9 dB keeps the land, c = 7 dB empties L (reason "contrast"), for every variant
    for v in rule_v3.VARIANT_ORDER:
        A, N = _two_level(shape, 0.4, 9.0)
        lm = xmask.land_mask_v4(A, N, v)
        assert lm.has_land and lm.contrast_db == pytest.approx(9.0, abs=1e-9) and lm.empty_reasons == ()
        assert lm.upper_share == pytest.approx(0.4) and lm.cap_passed and lm.n_hi == 1920
        A, N = _two_level(shape, 0.4, 7.0)
        lm = xmask.land_mask_v4(A, N, v)
        assert not lm.has_land and lm.contrast_db == pytest.approx(7.0, abs=1e-9)
        assert lm.empty_reasons == ("contrast",) and lm.guard_passed and lm.cap_passed
    # cap: an upper class of 90% of the blocks not in N empties L (reason "cap"); 85% exactly passes
    cap_shape = (100, 80)  # whole rows per share, so the median keeps the two-level boundary
    n = cap_shape[0] * cap_shape[1]
    for frac, ok in ((0.90, False), (0.85, True), (0.84, True), (0.86, False)):
        A, N = _two_level(cap_shape, frac, 12.0)
        lm = xmask.land_mask_v4(A, N, "V3")
        assert lm.n_hi == round(frac * n) and lm.cap_passed is ok and lm.has_land is ok, frac
        assert (lm.empty_reasons == ()) if ok else (lm.empty_reasons == ("cap",))
    # empty class: the upper level exactly on T (upper edge of the lower level's bin): A_m > T is empty
    edges = seamask.otsu_edges()
    j = 100
    A = np.full(shape, 0.5 * (edges[j] + edges[j + 1]))
    A[:, :30] = edges[j + 1]
    N = np.zeros(shape, bool)
    lm = xmask.land_mask_v4(A, N, "V1")
    assert lm.threshold == edges[j + 1] and lm.n_hi == 0 and not lm.has_land
    assert lm.eta == 0.0 and lm.eta_otsu > 0.99 and "empty class" in lm.empty_reasons
    assert math.isnan(lm.contrast_db) and lm.upper_share == 0.0
    # Otsu undefined: one occupied bin
    lm = xmask.land_mask_v4(np.full(shape, 80.0), N, "V3")
    assert lm.empty_reasons == ("Otsu undefined",) and lm.otsu_k == -1 and lm.eta == 0.0 and not lm.has_land
    # every condition passes but the opening and the component filter leave nothing
    A = np.full(shape, 100.0)
    A[10:22, 10:22] = 160.0  # 144 blocks (fewer after the median rounds the corners): V1 keeps, V3 drops
    lm1, lm3 = xmask.land_mask_v4(A, N, "V1"), xmask.land_mask_v4(A, N, "V3")
    assert lm1.has_land and 64 <= lm1.n_land <= 144 and lm1.empty_reasons == ()
    assert not lm3.has_land and lm3.empty_reasons == ("no component after step 5",)
    rec = lm3.log_record()
    assert rec["empty_reasons"] == ["no component after step 5"] and rec["n_land"] == 0 and rec["otsu_k"] >= 0
    assert set(rec) >= {"eta", "otsu_k", "T", "mu_lo", "mu_hi", "c_db", "w_hi", "guard_passed",
                        "contrast_passed", "cap_passed", "empty_reasons", "n_filled", "n_partial", "n_land"}


def test_land_mask_v4_under_contingent_c1(monkeypatch):
    geom = _geom()
    vv, vh, _ = _db_scene(seed=3)
    A, N, count = _grey(vv, vh, geom, "V1")

    def boom(*a, **k):
        raise AssertionError("no fill, median or Otsu under C1")

    monkeypatch.setattr(seamask, "otsu", boom)
    monkeypatch.setattr(xmask, "otsu_exact", boom)  # the Otsu of version 4.0 (exact ties)
    monkeypatch.setattr(seamask, "bin_index", boom)
    monkeypatch.setattr(seamask, "median_filter_banded", boom)
    monkeypatch.setattr(xmask, "nearest_valid_index", boom)
    for v in ("V1", "V3"):
        lm = xmask.land_mask_v4(A, N, v, c1=True, valid_count=count)
        assert not lm.has_land and lm.empty_reasons == ("C1",) and lm.c1 and lm.A_m is None and lm.filled == 0
    with pytest.raises(ValueError, match="C1"):
        xmask.land_mask_v4(A, N, "V2", c1=True)
    with pytest.raises(TypeError):
        xmask.land_mask_v4(A, N, "V1", c1=1)


def test_land_fraction_rule_a_and_sea_scores_hand_case():
    geom = _geom()  # 7 x 9 cells of 10 x 10 blocks (unit 160)
    L = np.zeros((70, 90), bool)
    L[0, 0] = True  # 1 of 100 blocks of cell (1, 1): f = 0.01, coastal (>=)
    L[10:15, 10:20] = True  # 50 blocks of cell (2, 2)
    L[69, 89] = True  # a padding block of cell (7, 9) counts on the padded grid
    f = xmask.land_fraction(L, geom)
    assert f.shape == (7, 9) and f.dtype == np.float64
    assert f[0, 0] == 0.01 and f[1, 1] == 0.5 and f[6, 8] == 0.01 and f.sum() == pytest.approx(0.52)
    g = xmask.groups_rule_a(f)
    assert g.dtype == np.int8 and g[0, 0] == COASTAL and g[1, 1] == COASTAL and g.sum() == 3
    assert xmask.groups_rule_a(np.array([0.0099, 0.01, 0.0])).tolist() == [OPEN, COASTAL, OPEN]
    assert np.array_equal(xmask.sea_scores(f), 1.0 - f) and xmask.sea_scores(f).dtype == np.float64
    assert np.array_equal(xmask.official_land_fraction(L, geom), f)
    # at the real cell size the denominator is 2,500 blocks
    g800 = _geom(unit=800)
    L8 = np.zeros((g800.block_rows, g800.block_cols), bool)
    L8[:5, :5] = True
    assert xmask.land_fraction(L8, g800)[0, 0] == 25 / 2500
    with pytest.raises(ValueError):
        xmask.land_fraction(np.zeros((70, 89), bool), geom)


# ------------------------------------------------------------------ bathymetry status and official land


def test_bathy_status_presence_crs_and_one_pixel_extent_tolerance():
    geom = _geom()  # VV extent: x in [500000, 513000], y in [6990000, 7000000]
    assert xmask.bathy_status(None, geom) == {"present": False, "same_crs": None, "covers": None}
    assert xmask.bathy_status(_bathy(np.zeros((30, 30)), epsg=32634), geom) == {
        "present": True, "same_crs": False, "covers": None}
    with pytest.raises(xmask.CrsUndecided):  # an unknown code is not another CRS (test_s15_14_bathy_crs_...)
        xmask.bathy_status(_bathy(np.zeros((30, 30)), epsg=None), geom)
    # origin one bathymetry pixel inside the VV corner: the VV corners map to (-1, -1) and (25, 19)
    inner = (500500.0, 6999500.0)
    assert xmask.bathy_status(_bathy(np.zeros((18, 24)), origin=inner), geom)["covers"] is True
    assert xmask.bathy_status(_bathy(np.zeros((18, 23)), origin=inner), geom)["covers"] is False  # right
    assert xmask.bathy_status(_bathy(np.zeros((17, 24)), origin=inner), geom)["covers"] is False  # bottom
    assert xmask.bathy_status(_bathy(np.zeros((30, 30)), origin=(500510.0, 6999500.0)), geom)["covers"] is False
    assert xmask.bathy_status(_bathy(np.zeros((30, 30)), origin=(500500.0, 6999490.0)), geom)["covers"] is False
    assert xmask.bathy_status(_bathy(np.zeros((24, 32))), geom) == {"present": True, "same_crs": True, "covers": True}
    no_gt = BathyRaster(np.zeros((24, 32), np.float32), None, EPSG, None)
    assert xmask.bathy_status(no_gt, geom)["covers"] is False
    singular = BathyRaster(np.zeros((24, 32), np.float32), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), EPSG, "area")
    assert xmask.bathy_status(singular, geom)["covers"] is False


def _load_bathy(path):
    """bathymetry.tif as xview3.load_bathymetry builds it, plus the reader header (TiffInfo)."""
    info = geotiff.parse_tiff(path)
    gt = None if info.geotransform is None else tuple(float(v) for v in info.geotransform)
    return BathyRaster(geotiff.read_geotiff(path, out_dtype=np.float32), gt, info.epsg, info.raster_type), info


@pytest.mark.s15(14)
def test_s15_14_bathy_crs_without_epsg_code_stops_instead_of_cx3(tmp_path):
    """G0-X item 7 / C-X3 "has a CRS other than the VV raster's": an unknown EPSG code is not a different CRS.
    A bathymetry or VV raster for which the reader gives no EPSG code raises CrsUndecided (a stop whose
    message names the reader and the epsg_source of both rasters), never C-X3 "crs"; with no code on either
    side, identical full GeoKey directories count as the same CRS and different ones stop. Files are
    synthetic GeoTIFFs read through the package reader: a user-defined projected CS (32767) whose
    ProjectionGeoKey is UTM 33N but whose geographic CS is ETRS89 (4258), so the reader does not map it."""
    geom = _geom()
    vals = _land_columns(2)
    ties = dict(model_type=1, raster_type=1, pixel_scale=(500.0, 500.0, 0.0), tiepoint=(0, 0, 0, 499500.0, 7000500.0, 0))
    odd = dict(ties, epsg=32767, geographic=4258, short_keys={3074: 16033}, citation="UTM 33N on ETRS89")
    bathy, b_info = _load_bathy(tw.write_tiff(tmp_path / "bathy_odd.tif", vals, nodata=-32768.0, geo=odd))
    _, v_info = _load_bathy(tw.write_tiff(tmp_path / "vv.tif", np.zeros((4, 4), np.float32), geo=dict(ties, epsg=EPSG)))
    assert bathy.epsg is None and b_info.epsg_source is None and b_info.geokeys[3074] == 16033
    assert v_info.epsg == EPSG and v_info.epsg_source == "ProjectedCSTypeGeoKey"
    # bathymetry without a code, VV with one: a stop naming the reader and epsg_source, with or without headers
    with pytest.raises(xmask.CrsUndecided) as e:
        xmask.bathy_status(bathy, geom, bathy_info=b_info, vv_info=v_info)
    msg = str(e.value)
    assert "the bathymetry raster has no EPSG code" in msg and "sarscreen.geotiff" in msg
    assert "epsg_source None" in msg and "epsg_source 'ProjectedCSTypeGeoKey'" in msg and "3074: 16033" in msg
    with pytest.raises(xmask.CrsUndecided, match="epsg_source unknown"):
        xmask.bathy_status(bathy, geom)
    with pytest.raises(xmask.CrsUndecided, match="tifffile"):  # a reader approved under C-X1 is named instead
        xmask.bathy_status(bathy, geom, reader="tifffile 2026.1")
    # scene_groups stops too: it never returns C-X3 "crs" (or rule B) for such a scene
    L = np.zeros((70, 90), bool)
    with pytest.raises(xmask.CrsUndecided):
        xmask.scene_groups(geom, L, bathy, [], bathy_info=b_info, vv_info=v_info)
    # the VV raster without a code and the bathymetry raster with one: the same stop
    with pytest.raises(xmask.CrsUndecided, match="the VV raster has no EPSG code"):
        xmask.bathy_status(_bathy(vals), _geom(epsg=None))
    # neither raster has a code: identical full GeoKey directories are the same CRS (then the extent decides) ...
    vv_odd, vv_odd_info = _load_bathy(tw.write_tiff(tmp_path / "vv_odd.tif", np.zeros((4, 4), np.float32), geo=odd))
    assert vv_odd_info.epsg is None and vv_odd_info.geokeys == b_info.geokeys
    g_odd = _geom(epsg=None)
    assert xmask.bathy_status(bathy, g_odd, bathy_info=b_info, vv_info=vv_odd_info) == {
        "present": True, "same_crs": True, "covers": True}
    res = xmask.scene_groups(g_odd, L, bathy, [_contour_at(np.full(20, 50.0), 25.0 + 50.0 * np.arange(20))],
                             bathy_info=b_info, vv_info=vv_odd_info)
    assert not res.cx3 and res.source == "rule_b" and res.f_off is not None
    # ... a directory that differs in any key or value is undecided (a stop), and so are missing headers
    other = dict(odd, citation="UTM 33N on ETRS89 (other writer)")
    _, other_info = _load_bathy(tw.write_tiff(tmp_path / "vv_other.tif", np.zeros((4, 4), np.float32), geo=other))
    point = dict(odd, raster_type=2)
    _, point_info = _load_bathy(tw.write_tiff(tmp_path / "vv_point.tif", np.zeros((4, 4), np.float32), geo=point))
    for vv_hdr in (other_info, point_info):
        assert vv_hdr.epsg is None
        with pytest.raises(xmask.CrsUndecided, match="GeoKey directories differ"):
            xmask.bathy_status(bathy, g_odd, bathy_info=b_info, vv_info=vv_hdr)
    with pytest.raises(xmask.CrsUndecided, match="were not supplied"):
        xmask.bathy_status(bathy, g_odd, bathy_info=b_info)
    _, plain_info = _load_bathy(tw.write_tiff(tmp_path / "plain.tif", np.zeros((4, 4), np.float32)))
    assert plain_info.geokeys == {}
    with pytest.raises(xmask.CrsUndecided, match="no GeoKey directory"):
        xmask.bathy_status(bathy, g_odd, bathy_info=b_info, vv_info=plain_info)
    # a header that is not the raster's own (EPSG codes disagree) is refused as a usage error, not a stop
    with pytest.raises(ValueError) as e:
        xmask.bathy_status(bathy, geom, bathy_info=v_info, vv_info=v_info)
    assert not isinstance(e.value, xmask.CrsUndecided)
    # two known codes keep their meaning: equal is the same CRS, different is C-X3 "crs"
    assert xmask.bathy_status(_bathy(vals), geom, bathy_info=v_info, vv_info=v_info)["same_crs"] is True
    assert xmask.scene_groups(geom, L, _bathy(vals, epsg=32634), []).cx3_reason == "crs"
    # cx3_status never reads an undecided CRS as another CRS
    with pytest.raises(xmask.CrsUndecided):
        xmask.cx3_status({"present": True, "same_crs": None, "covers": None}, None)


def test_official_land_blocks_known_geometry_values_and_padding():
    """Block (i, j) takes the bathymetry pixel holding (16j + 8, 16i + 8): with the default raster, bathymetry
    column floor(1 + (16j + 8) / 50). Land = finite, != -32768 and >= 0 m; centres outside the raster are not
    land; padding blocks are evaluated like the others."""
    geom = _geom()
    vals = _land_columns(2)  # bathymetry columns 0, 1 land: VV x < 50 px
    off = xmask.official_land_blocks(_bathy(vals), geom)
    assert off.shape == (70, 90) and off.dtype == bool
    assert off[:, :3].all() and not off[:, 3:].any()  # centres 8, 24, 40 < 50 <= 56
    j = np.arange(90)
    expected_col = np.floor(1 + (16 * j + 8) / 50).astype(int)
    assert np.array_equal(off[0], expected_col <= 1)
    # special values along bathymetry column 1 (VV block columns 0 to 2) in bathymetry rows 1 .. 6
    vals2 = np.full((24, 32), -100.0, np.float32)
    special = {1: -32768.0, 2: np.nan, 3: np.inf, 4: 0.0, 5: -0.0, 6: -0.5, 7: 1e-3}
    for rb, value in special.items():
        vals2[rb, 1] = value
    off2 = xmask.official_land_blocks(_bathy(vals2), geom)
    i = np.arange(70)
    brow = np.floor(1 + (16 * i + 8) / 50).astype(int)
    for rb, value in special.items():
        rows = brow == rb
        assert rows.any()
        want = bool(np.isfinite(value) and value != -32768.0 and value >= 0.0)
        assert (off2[rows, :3] == want).all(), (rb, value)
        assert not off2[rows, 3:].any()
    # land in bathymetry columns >= 29 lies in the padded margin (VV x >= 1400 > W = 1300): blocks 87 .. 89
    vals3 = np.full((24, 32), -5.0, np.float32)
    vals3[:, 29:] = 3.0
    off3 = xmask.official_land_blocks(_bathy(vals3), geom)
    assert off3[:, 87:].all() and not off3[:, :87].any()
    assert xmask.official_land_fraction(off3, geom)[0, 8] == pytest.approx(0.3)
    # a narrower all-land raster (28 columns): centres with bathymetry column >= 28, that is 16j + 8 >= 1350
    # (j >= 84), fall outside it and are not land, although land surrounds them
    off4 = xmask.official_land_blocks(_bathy(np.full((24, 28), 3.0)), geom)
    assert off4[:, :84].all() and not off4[:, 84:].any()
    # likewise below a raster of 20 rows: bathymetry row floor(1 + (16i + 8) / 50) >= 20 for i >= 59
    off5 = xmask.official_land_blocks(_bathy(np.full((20, 32), 3.0)), geom)
    assert off5[:59].all() and not off5[59:].any()
    assert (brow < 24).all()  # every block row lies inside the 24-row default raster
    with pytest.raises(ValueError):
        xmask.official_land_blocks(BathyRaster(vals, None, EPSG, None), geom)


def test_official_land_blocks_exact_on_bathymetry_pixel_borders():
    """Co-registered north-up grids put block centres exactly on bathymetry pixel borders. With a millimetre UTM
    origin the float composition lands a hair below the integer (floor 14 for 15); the rule's containing pixel
    is the exact one (pixel-corner convention: a border belongs to the pixel to its right)."""
    x0v, x0b = 256244.465, 255384.465  # bathymetry origin 860 m (86 VV px) to the west; both floats exact here
    geom = _geom(gt=(x0v, 10.0, 0.0, 7000000.0, 0.0, -10.0))
    vals = np.full((24, 32), -100.0, np.float32)
    vals[:, 15] = 2.0  # land in bathymetry column 15 only
    bathy = BathyRaster(vals, (x0b, 500.0, 0.0, 7000500.0, 0.0, -500.0), EPSG, "area")
    # block 41: centre x = 664 px, exact bathymetry column (860 + 6640) / 500 = 15; the float path gives less
    X, _ = geotiff.pixel_to_map(geom.geotransform, 664.0, 0.0)
    cb, _ = geotiff.map_to_pixel(bathy.geotransform, X, 7000000.0)
    assert math.floor(cb) == 14
    off = xmask.official_land_blocks(bathy, geom)
    # exact columns (940 + 160 j) / 500 in [15, 16): j = 41 .. 44
    assert off[:, 41:45].all() and not off[:, :41].any() and not off[:, 45:].any()
    # the same composition with a rotation term of 0 written as -0.0 stays on the exact path
    bathy2 = BathyRaster(vals, (x0b, 500.0, -0.0, 7000500.0, 0.0, -500.0), EPSG, "area")
    assert np.array_equal(xmask.official_land_blocks(bathy2, geom), off)


def test_official_land_blocks_general_affine_against_direct_inverse():
    """Rotated and sheared geotransforms on both rasters: every block equals the pixel found by solving the
    2 x 2 system of each geotransform directly."""
    gt_vv = (430000.0, 9.8, 1.3, 6100000.0, 0.9, -10.1)
    gt_b = (429700.0, 480.0, 60.0, 6100400.0, 45.0, -510.0)
    geom = _geom(H=700, W=900, unit=160, gt=gt_vv)
    rng = np.random.default_rng(5)
    vals = rng.normal(0.0, 10.0, (22, 30)).astype(np.float32)
    vals[rng.random(vals.shape) < 0.1] = -32768.0
    off = xmask.official_land_blocks(BathyRaster(vals, gt_b, EPSG, "area"), geom)
    land_px = np.isfinite(vals) & (vals != -32768.0) & (vals >= 0)
    Mv = np.array([[gt_vv[1], gt_vv[2]], [gt_vv[4], gt_vv[5]]])
    Mb = np.array([[gt_b[1], gt_b[2]], [gt_b[4], gt_b[5]]])
    ref = np.zeros_like(off)
    for i in range(geom.block_rows):
        for j in range(geom.block_cols):
            X = np.array([gt_vv[0], gt_vv[3]]) + Mv @ np.array([16.0 * j + 8.0, 16.0 * i + 8.0])
            c, r = np.linalg.solve(Mb, X - np.array([gt_b[0], gt_b[3]]))
            ci, ri = math.floor(c), math.floor(r)
            if 0 <= ci < vals.shape[1] and 0 <= ri < vals.shape[0]:
                ref[i, j] = land_px[ri, ci]
    assert np.array_equal(off, ref)
    assert 0 < off.sum() < off.size


@pytest.mark.s15(14)
def test_s15_14_pixel_is_point_bathymetry_read_through_geotiff(tmp_path):
    """A PixelIsPoint raster (tiepoint at the centre of pixel (0, 0)) read through the package reader gives the
    same official land as the equivalent PixelIsArea raster; reading the same tiepoint numbers as a corner
    would move the land by half a bathymetry pixel (250 m = 25 VV px), which the test detects."""
    geom = _geom()
    vals = _land_columns(2)
    base = dict(epsg=EPSG, model_type=1, pixel_scale=(500.0, 500.0, 0.0))
    p_area = tw.write_tiff(tmp_path / "area.tif", vals, nodata=-32768.0,
                           geo=dict(base, raster_type=1, tiepoint=(0, 0, 0, 499500.0, 7000500.0, 0)))
    p_point = tw.write_tiff(tmp_path / "point.tif", vals, nodata=-32768.0,
                            geo=dict(base, raster_type=2, tiepoint=(0, 0, 0, 499750.0, 7000250.0, 0)))
    p_naive = tw.write_tiff(tmp_path / "naive.tif", vals, nodata=-32768.0,
                            geo=dict(base, raster_type=2, tiepoint=(0, 0, 0, 499500.0, 7000500.0, 0)))

    def load(path):
        info = geotiff.parse_tiff(path)
        return BathyRaster(geotiff.read_geotiff(path, out_dtype=np.float32), info.geotransform, info.epsg,
                           info.raster_type)

    area, point, naive = load(p_area), load(p_point), load(p_naive)
    assert area.raster_type == "area" and point.raster_type == "point" and point.epsg == EPSG
    assert point.geotransform == area.geotransform == (499500.0, 500.0, 0.0, 7000500.0, 0.0, -500.0)
    off_area = xmask.official_land_blocks(area, geom)
    assert np.array_equal(xmask.official_land_blocks(point, geom), off_area)
    assert off_area[:, :3].all() and not off_area[:, 3:].any()
    # the naive file's corner is half a pixel up-left: bathymetry column floor(1.5 + x / 50), land for x < 25
    off_naive = xmask.official_land_blocks(naive, geom)
    assert off_naive[:, :2].all() and not off_naive[:, 2:].any()
    g_point = xmask.groups_rule_b(xmask.official_land_blocks(point, geom), geom)
    assert np.array_equal(g_point, xmask.groups_rule_b(off_area, geom))
    # f_off sees the half-pixel error directly: 3 of 10 block columns of land per cell against 2
    assert (xmask.official_land_fraction(off_area, geom)[:, 0] == 0.3).all()
    assert (xmask.official_land_fraction(off_naive, geom)[:, 0] == 0.2).all()
    assert xmask.bathy_status(point, geom) == {"present": True, "same_crs": True, "covers": True}


# ------------------------------------------------------------------ rule B


def _rule_b_reference(off, geom):
    """Brute force: per cell, minimum over its core blocks of the distance to the nearest land block centre."""
    li, lj = np.nonzero(off)
    f = geom.unit // 16
    out = np.zeros((geom.R, geom.C), np.int8)
    if li.size == 0:
        return out
    for r in range(geom.R):
        for c in range(geom.C):
            bi, bj = np.mgrid[r * f:(r + 1) * f, c * f:(c + 1) * f]
            d2 = (bi.ravel()[:, None] - li[None, :]) ** 2 + (bj.ravel()[:, None] - lj[None, :]) ** 2
            out[r, c] = COASTAL if math.sqrt(d2.min()) * 160.0 <= 2000.0 else OPEN
    return out


@pytest.mark.s15(14)
def test_s15_14_rule_b_on_bathymetry_of_known_geometry():
    """Official land = block columns 0 to 2 (bathymetry land for VV x < 50 px). Cells of 10 blocks: column 1
    holds land, column 2 starts 8 blocks away (1,280 m, coastal), column 3 starts 18 blocks away (2,880 m)."""
    geom = _geom()
    off = xmask.official_land_blocks(_bathy(_land_columns(2)), geom)
    g = xmask.groups_rule_b(off, geom)
    assert g.dtype == np.int8 and g.shape == (7, 9)
    assert (g[:, :2] == COASTAL).all() and (g[:, 2:] == OPEN).all()
    assert np.array_equal(g, _rule_b_reference(off, geom))
    f_off = xmask.official_land_fraction(off, geom)
    assert (f_off[:, 0] == 0.3).all() and (f_off[:, 1:] == 0).all()


@pytest.mark.s15(14)
def test_s15_14_rule_b_two_km_boundary_and_brute_force():
    """2,000 m = 12.5 blocks: a core block 12 blocks from land is coastal, 13 blocks open; diagonal offsets
    (8, 9) (12.04 blocks) coastal and (9, 9) (12.73 blocks) open; random land against the brute force."""
    geom = _geom()
    cases = [((35, 48), True), ((35, 47), False), ((22, 51), True), ((21, 51), False)]
    for (i, j), coastal in cases:
        off = np.zeros((70, 90), bool)
        off[i, j] = True
        g = xmask.groups_rule_b(off, geom)
        assert (g[3, 6] == COASTAL) == coastal, (i, j)  # cell (4, 7): core blocks rows 30..39, columns 60..69
        assert np.array_equal(g, _rule_b_reference(off, geom))
    rng = np.random.default_rng(6)
    off = rng.random((70, 90)) < 0.003
    assert off.any()
    assert np.array_equal(xmask.groups_rule_b(off, geom), _rule_b_reference(off, geom))
    assert (xmask.groups_rule_b(np.ones((70, 90), bool), geom) == COASTAL).all()  # inland cells are coastal


@pytest.mark.s15(14)
def test_s15_14_rule_b_scene_without_official_land_is_open_sea(monkeypatch):
    """No official land block: every unit open sea and no distance transform computed (AMD2 G30); bathymetry
    made only of sea, -32768 or NaN gives no land."""
    geom = _geom()

    def refuse(*a, **k):
        raise AssertionError("no distance transform for a scene without official land")

    monkeypatch.setattr(xmask.ndimage, "distance_transform_edt", refuse)
    for v in (-100.0, -32768.0, np.nan, -0.01):
        off = xmask.official_land_blocks(_bathy(np.full((24, 32), v)), geom)
        assert not off.any()
        g = xmask.groups_rule_b(off, geom)
        assert g.dtype == np.int8 and (g == OPEN).all()
        assert (xmask.official_land_fraction(off, geom) == 0).all()


# ------------------------------------------------------------------ C-X3


def test_boundary_blocks_hand_case():
    off = np.zeros((8, 10), bool)
    off[2:5, 3:6] = True  # a 3 x 3 land square
    b = xmask.boundary_blocks(off)
    expected = np.zeros_like(off)
    expected[1:6, 2:7] = True  # the square and the ring around it ...
    expected[3, 4] = False  # ... except the centre, whose neighbourhood is all land
    assert np.array_equal(b, expected)
    edge = np.zeros((6, 6), bool)
    edge[:, :2] = True  # land along the grid edge: the truncated neighbourhood of column 0 is all land
    assert np.array_equal(xmask.boundary_blocks(edge)[0], [False, True, True, False, False, False])
    assert not xmask.boundary_blocks(np.ones((5, 5), bool)).any()
    assert not xmask.boundary_blocks(np.zeros((5, 5), bool)).any()


def test_contour_vertices_xy_offset_order_and_format():
    c1 = np.array([[10.0, 20.0], [11.0, 21.5]])  # (row, col)
    c2 = np.array([[-3.0, 1300.0]])
    v = xmask.contour_vertices_xy([c1, np.zeros((0, 2)), c2])
    assert v.dtype == np.float64
    assert v.tolist() == [[20.5, 10.5], [22.0, 11.5], [1300.5, -2.5]]
    assert xmask.contour_vertices_xy([]).shape == (0, 2)
    assert xmask.contour_vertices_xy(c1).tolist() == [[20.5, 10.5], [22.0, 11.5]]  # one numeric array
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = c1, c2
    assert xmask.contour_vertices_xy(obj).shape == (3, 2)
    with pytest.raises(ValueError):
        xmask.contour_vertices_xy([np.zeros((3, 3))])
    with pytest.raises(ValueError):
        xmask.contour_vertices_xy([np.array([[1.0, np.nan]])])


def _coast_official(geom):
    off = np.zeros((geom.block_rows, geom.block_cols), bool)
    off[:, :3] = True  # boundary blocks: columns 2 and 3, centres x = 40 and 56
    return off


@pytest.mark.s15(14)
def test_s15_14_cx3_alignment_median_distance():
    """Distances to the nearest boundary-block centre (x = 56, y = 16 i + 8) of vertices placed d px to its
    right: median of {0, 500, 1200} m is 500 m (aligned); {900, 1010, 1200} m gives 1010 m (misaligned);
    exactly 1,000 m is not above the limit. Vertices outside the unpadded extent do not count."""
    geom = _geom()
    off = _coast_official(geom)
    ys = 8.0 + 16.0 * np.array([3, 10, 20])

    def run(ds, extra=()):
        xs = 56.0 + np.asarray(ds, float)
        cont = [_contour_at(xs, ys)] + [np.asarray(e, float) for e in extra]
        return xmask.contour_alignment(xmask.contour_vertices_xy(cont), off, geom)

    res = run([0, 50, 120])
    assert res.n_vertices_inside == 3 and res.n_boundary_blocks == 2 * 70
    assert res.median_distance_m == pytest.approx(500.0) and not res.misaligned and res.reason == "median"
    res = run([90, 101, 120])
    assert res.median_distance_m == pytest.approx(1010.0) and res.misaligned
    res = run([100, 100, 100])
    assert res.median_distance_m == 1000.0 and not res.misaligned
    # far vertices outside [0, W) x [0, H) (padded margin, negative, below) leave the result unchanged;
    # (row, col) = (500, 1299.5) sits at x = 1300 = W (outside), (-0.5, 600) at y = 0 (inside, on the edge)
    outside = [[[500.0, 1299.5], [500.0, 1400.0], [-5.0, 600.0], [1000.0, 600.0], [1050.0, 30.0]]]
    res2 = run([0, 50, 120], extra=outside)
    assert res2.n_vertices_inside == 3 and res2.median_distance_m == pytest.approx(500.0)
    res3 = run([0, 50, 120], extra=[[[-0.5, 600.0]]])
    assert res3.n_vertices_inside == 4  # the edge vertex counts: about 5,440 m away, so the median grows
    assert res3.median_distance_m == pytest.approx(0.5 * (500.0 + 1200.0))


@pytest.mark.s15(14)
def test_s15_14_cx3_fixed_zero_cases():
    geom = _geom()
    inside = xmask.contour_vertices_xy([_contour_at([100.0, 500.0], [50.0, 600.0])])
    far = xmask.contour_vertices_xy([_contour_at([-500.0, 3000.0], [50.0, 600.0])])
    empty = np.zeros((0, 2))
    no_land = np.zeros((70, 90), bool)
    all_land = np.ones((70, 90), bool)
    coast = _coast_official(geom)
    # vertices inside, no boundary block (no official land, or land everywhere): misaligned
    for off in (no_land, all_land):
        r = xmask.contour_alignment(inside, off, geom)
        assert r.misaligned and r.reason == "no_boundary_block" and r.median_distance_m is None
        assert r.n_vertices_inside == 2 and r.n_boundary_blocks == 0
    # no vertex inside: aligned without a boundary block, misaligned with one
    for v in (far, empty):
        r = xmask.contour_alignment(v, no_land, geom)
        assert not r.misaligned and r.reason == "no_vertex_no_boundary" and r.median_distance_m is None
        r = xmask.contour_alignment(v, coast, geom)
        assert r.misaligned and r.reason == "no_vertex_with_boundary" and r.n_boundary_blocks == 140


@pytest.mark.s15(14)
def test_s15_14_cx3_trigger_order_and_status():
    ok = {"present": True, "same_crs": True, "covers": True}
    aligned = xtypes.AlignmentResult(3, 10, 120.0, False, "median")
    misaligned = xtypes.AlignmentResult(3, 10, 1500.0, True, "median")
    assert xmask.cx3_status({"present": False, "same_crs": None, "covers": None}, None) == (True, "missing")
    assert xmask.cx3_status({"present": True, "same_crs": False, "covers": None}, None) == (True, "crs")
    assert xmask.cx3_status({"present": True, "same_crs": False, "covers": False}, misaligned) == (True, "crs")
    assert xmask.cx3_status({"present": True, "same_crs": True, "covers": False}, misaligned) == (True, "extent")
    assert xmask.cx3_status(ok, misaligned) == (True, "misaligned")
    assert xmask.cx3_status(ok, aligned) == (False, None)
    with pytest.raises(ValueError):
        xmask.cx3_status(ok, None)


def _contour_reference(v, f_land, geom):
    out = (np.asarray(f_land) >= 0.01).copy()
    u = geom.unit
    for r in range(geom.R):
        for c in range(geom.C):
            for x, y in v:
                dx = max(c * u - x, 0.0, x - (c + 1) * u)
                dy = max(r * u - y, 0.0, y - (r + 1) * u)
                if dx * dx + dy * dy <= 200.0 ** 2:
                    out[r, c] = True
    return out.astype(np.int8)


def test_groups_contour_distance_to_the_core_rectangle():
    """Coastal iff a vertex lies within 200 px (2,000 m) of the core rectangle (0 inside) or rule A."""
    geom = _geom()  # cells of 160 px
    f0 = np.zeros((7, 9))

    def coastal_cells(xs, ys, f=f0):
        g = xmask.groups_contour(xmask.contour_vertices_xy([_contour_at(xs, ys)]), f, geom)
        return {(int(r) + 1, int(c) + 1) for r, c in zip(*np.nonzero(g == COASTAL))}

    # cell (r, c) has the core rectangle [160 (c - 1), 160 c] x [160 (r - 1), 160 r]
    assert {(2, 2), (1, 1)} <= coastal_cells([240.0], [240.0])  # inside (2, 2); 113 px from (1, 1)
    assert (5, 5) not in coastal_cells([440.0], [440.0])  # (5, 5) starts at (640, 640): offsets (200, 200)
    assert (3, 5) in coastal_cells([440.0], [400.0])  # (3, 5): x from 640, y inside: exactly 200 px
    assert (3, 5) not in coastal_cells([439.5], [400.0])  # 200.5 px
    assert (5, 3) in coastal_cells([200.0], [480.0])  # (5, 3) starts at (320, 640): offsets (120, 160), 200 px
    assert (5, 3) not in coastal_cells([170.0], [490.0])  # offsets (150, 150): 212 px
    # vertices outside the padded grid count: x = -190 is 190 px from column 1, and y = 560 lies 80 px from
    # rows 3 and 5 (sqrt(190^2 + 80^2) > 200); x = -250 is too far from every core
    assert coastal_cells([-190.0], [560.0]) == {(4, 1)}
    assert coastal_cells([-250.0], [560.0]) == set()
    # rule A adds coastal cells far from every vertex
    f = f0.copy()
    f[6, 8] = 0.02
    assert coastal_cells([-250.0], [560.0], f) == {(7, 9)}
    # no vertex: the grouping is rule A
    assert np.array_equal(xmask.groups_contour(np.zeros((0, 2)), f, geom), xmask.groups_rule_a(f))
    # random vertices against the brute force at cells of 160 and 64 px (the band is wider than a 64 px cell)
    rng = np.random.default_rng(7)
    for unit in (160, 64, 800):
        g = _geom(unit=unit)
        v = np.column_stack((rng.uniform(-400, g.Wp + 400, 60), rng.uniform(-400, g.Hp + 400, 60)))
        fl = np.where(rng.random((g.R, g.C)) < 0.05, 0.5, 0.0)
        got = xmask.groups_contour(v, fl, g)
        assert got.dtype == np.int8 and np.array_equal(got, _contour_reference(v, fl, g)), unit


@pytest.mark.s15(14)
def test_s15_14_scene_groups_rule_b_path():
    """Usable bathymetry and a contour along its coast: rule B (group = group_b), f_off computed, contour
    grouping returned as well, no C-X3."""
    geom = _geom()
    L = np.zeros((70, 90), bool)
    contour = _contour_at(np.full(20, 50.0), 25.0 + 50.0 * np.arange(20))  # the 0 m line at VV x = 50
    res = xmask.scene_groups(geom, L, _bathy(_land_columns(2)), [contour])
    assert not res.cx3 and res.cx3_reason is None and res.source == "rule_b"
    assert res.alignment.reason == "median" and res.alignment.median_distance_m < 1000.0
    assert np.array_equal(res.group, res.group_b) and not np.shares_memory(res.group, res.group_b)
    assert (res.group[:, :2] == COASTAL).all() and (res.group[:, 2:] == OPEN).all()
    assert (res.f_off[:, 0] == 0.3).all() and res.official_land[:, :3].all()
    assert (res.group_a == OPEN).all() and (res.f_land == 0).all()
    # contour grouping: cells within 200 px of x = 50 are columns 1 and 2 (column 3 starts 270 px away)
    assert np.array_equal(res.group_contour, res.group_b)
    for arr in (res.group, res.group_a, res.group_b, res.group_contour):
        assert arr.dtype == np.int8 and arr.shape == (7, 9)


@pytest.mark.s15(14)
def test_s15_14_scene_groups_cx3_triggers_and_fallback():
    """Every trigger leads to the contour fallback: coastal within 2 km of a vertex or under rule A (so an inland
    cell far from the contour stays coastal); group_b and f_off are unavailable; the reason is logged."""
    geom = _geom()
    L = np.zeros((70, 90), bool)
    L[60:62, 80:82] = True  # 4 land blocks in cell (7, 9): f_land = 0.04, rule A coastal
    near_x50 = _contour_at(np.full(20, 50.0), 25.0 + 50.0 * np.arange(20))
    expected = np.zeros((7, 9), np.int8)
    expected[:, :2] = COASTAL
    expected[6, 8] = COASTAL
    usable = _bathy(_land_columns(2))
    cases = {
        "missing": None,
        "crs": _bathy(_land_columns(2), epsg=32634),
        "extent": _bathy(_land_columns(2, shape=(24, 10))),
    }
    for reason, bathy in cases.items():
        res = xmask.scene_groups(geom, L, bathy, [near_x50])
        assert res.cx3 and res.cx3_reason == reason and res.source == "cx3_contour", reason
        assert res.group_b is None and res.f_off is None and res.official_land is None and res.alignment is None
        assert np.array_equal(res.group, expected) and np.array_equal(res.group_contour, expected)
        assert np.array_equal(res.group_a, xmask.groups_rule_a(res.f_land))
    # misaligned: the contour runs at x = 1010, far from the official coast at x = 50
    far = _contour_at(np.full(20, 1010.0), 25.0 + 50.0 * np.arange(20))
    res = xmask.scene_groups(geom, L, usable, [far])
    assert res.cx3 and res.cx3_reason == "misaligned" and res.alignment.misaligned
    assert res.alignment.median_distance_m > 9000.0
    assert res.group_b is None and res.f_off is None and res.official_land is not None
    exp = np.zeros((7, 9), np.int8)
    exp[:, 5:8] = COASTAL  # x = 1010: inside column 7 (960..1120), 50 px from 6, 110 px from 8, 210 px from 5
    exp[6, 8] = COASTAL
    assert np.array_equal(res.group, exp)
    # an empty contour list on a scene with official land: no vertex inside but boundary blocks, misaligned,
    # and the fallback is rule A alone; with no contour list at all the same, without a contour grouping
    for contours in ([], None):
        res = xmask.scene_groups(geom, L, usable, contours)
        assert res.cx3 and res.cx3_reason == "misaligned" and res.alignment.reason == "no_vertex_with_boundary"
        assert np.array_equal(res.group, res.group_a)
        assert (res.group_contour is None) == (contours is None)
    # an open-sea scene on both layers with no contour vertex is aligned and keeps rule B (all open sea)
    res = xmask.scene_groups(geom, np.zeros((70, 90), bool), _bathy(np.full((24, 32), -50.0)), [])
    assert not res.cx3 and res.alignment.reason == "no_vertex_no_boundary" and (res.group == OPEN).all()
    with pytest.raises(ValueError):
        xmask.scene_groups(geom, np.zeros((70, 89), bool), usable, [])


# ------------------------------------------------------------------ C2-X


@pytest.mark.s15(14)
def test_s15_14_c2x_ship_on_land_pooled_over_ships():
    """Criterion (i): ship centre (col + 0.5, row + 0.5) in L eroded by 5 x 5, pooled over every ship of D."""
    L1 = np.zeros((20, 20), bool)
    L1[:, :10] = True  # eroded land: block rows 2 .. 17, columns 2 .. 7 (the scipy default border erodes the edges)
    assert np.array_equal(ndimage.binary_erosion(L1, np.ones((5, 5), bool)).nonzero()[1].max(), 7)
    rows1 = np.array([10 * 16 + 3])
    cols1 = np.array([5 * 16 + 15])  # block (10, 5): deep inland
    L2 = np.zeros((20, 20), bool)
    rows2 = np.array([16 * 4, 16 * 8 + 15, 16 * 15])
    cols2 = np.array([16 * 2, 16 * 9, 16 * 19])
    share = xmask.ship_on_land([L1, L2], [(rows1, cols1), (rows2, cols2)])
    assert share == 0.25  # 1 of 4 ships (the per-scene mean would be 0.5)
    # the coastal block column 9 is removed by the erosion; a centre at column 159 (block 9) is not on land
    assert xmask.ship_on_land([L1], [(np.array([160]), np.array([159]))]) == 0.0
    assert xmask.ship_on_land([L1], [(np.array([160]), np.array([16 * 7 + 15]))]) == 1.0  # block 7: eroded land
    assert xmask.ship_on_land([L1, L2], [(np.array([], int), np.array([], int))] * 2) == 0.0
    assert xmask.ship_on_land([], []) == 0.0
    with pytest.raises(ValueError):
        xmask.ship_on_land([L1], [(np.array([320]), np.array([0]))])  # row beyond the padded scene
    with pytest.raises(ValueError):
        xmask.ship_on_land([L1], [])


@pytest.mark.s15(14)
def test_s15_14_c2x_kappa_and_undefined_kappa():
    f_land = np.array([0.0, 0.01, 0.2, 0.0, 0.0099, 0.5])
    f_off = np.array([0.0, 0.3, 0.0, 0.0, 0.0, 1e-9])
    # indicators: a = [0, 1, 1, 0, 0, 1], b = [0, 1, 0, 0, 0, 1]: po = 5/6, pe = 1/2 * 1/3 + 1/2 * 2/3 = 1/2
    assert xmask.c2x_kappa(f_land, f_off) == pytest.approx((5 / 6 - 0.5) / 0.5)
    assert xmask.c2x_kappa(np.zeros(5), np.zeros(5)) == 0.0  # both constant: undefined -> 0
    assert xmask.c2x_kappa(np.array([0.5, 0.5]), np.array([0.0, 1.0])) == 0.0
    assert xmask.c2x_kappa(np.array([]), np.array([])) == 0.0  # no unit: undefined -> 0
    with pytest.raises(ValueError):
        xmask.c2x_kappa(np.array([0.0, 0.1]), np.array([np.nan, 0.0]))  # C-X3 units must be excluded
    with pytest.raises(ValueError):
        xmask.c2x_kappa(np.zeros(3), np.zeros(4))


@pytest.mark.s15(14)
def test_s15_14_c2x_variant_selection():
    def st(s1, k1, s2, k2, s3, k3, a2=True):
        return {"V1": {"available": True, "ship_on_land": s1, "kappa": k1},
                "V2": {"available": a2, "ship_on_land": s2, "kappa": k2},
                "V3": {"available": True, "ship_on_land": s3, "kappa": k3}}

    assert xmask.c2x_select(st(0.0, 0.70, 0.0, 0.705, 0.0, 0.60), v2_admissible=True)[0] == "V1"  # within 0.01: lower number
    assert xmask.c2x_select(st(0.0, 0.70, 0.0, 0.72, 0.0, 0.60), v2_admissible=True)[0] == "V2"
    assert xmask.c2x_select(st(0.02, 0.9, 0.0, 0.5, 0.0, 0.6), v2_admissible=True)[0] == "V3"  # V1 inadmissible (> 1%)
    assert xmask.c2x_select(st(0.01, 0.9, 0.0, 0.5, 0.0, 0.6), v2_admissible=True)[0] == "V1"  # exactly 1% is admissible
    v, reason = xmask.c2x_select(st(0.03, 0.9, 0.02, 0.5, 0.05, 0.6), v2_admissible=True)
    assert v == "V2" and "no admissible" in reason  # smallest ship-on-land share
    assert xmask.c2x_select(st(0.03, 0.9, 0.03, 0.5, 0.05, 0.6), v2_admissible=True)[0] == "V1"  # equal smallest shares: lower number
    assert xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6, a2=False))[0] == "V3"  # C1: V2 unavailable
    # an undefined kappa counts as 0 (AMD2 G4): V1 (NaN -> 0) ties V2 (0.005) and wins by number;
    # the version 2.0 function alone would rank NaN below every number and pick V2
    stats = st(0.0, float("nan"), 0.0, 0.005, 0.0, -0.2)
    assert seamask.select_variant(stats, usable_lists=True)[0] == "V2"
    assert xmask.c2x_select(stats, v2_admissible=True)[0] == "V1"
    assert xmask.c2x_select(st(0.0, None, 0.0, -0.05, 0.0, -0.3), v2_admissible=True)[0] == "V1"
    assert xmask.c2x_select(st(0.0, None, 0.0, 0.02, 0.0, -0.3), v2_admissible=True)[0] == "V2"  # 0.02 beats 0 by more than 0.01
    # contingent C1 [A3]: V1 whatever the stats (V2 unavailable; (i) and (ii) logged by the caller)
    assert xmask.c2x_select(st(0.03, 0.1, 0.0, 0.9, 0.0, 0.9, a2=False), c1=True) == ("V1", "contingent C1")
    assert xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), c1=True, v2_admissible=False)[0] == "V1"
    # v2_admissible has no default (review F4): with V2 available and not under C1 it must be given
    with pytest.raises(ValueError, match="pass v2_admissible"):
        xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6))
    with pytest.raises(TypeError):
        xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), v2_admissible=1)
    assert xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6, a2=False))[0] == "V3"  # V2 unavailable: not needed
    assert xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), c1=True)[0] == "V1"  # C1: not needed
    # V2 inadmissible by the clip0 condition [A3]: not chosen by the largest kappa when V1 or V3 is admissible
    assert xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), v2_admissible=True)[0] == "V2"
    v, reason = xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), v2_admissible=False)
    assert v == "V3" and "clip0" in reason and "largest kappa" in reason
    # the band is read from the largest kappa among the admissible variants, after V2 is removed:
    # 0.688 (V1), 0.700 (V2), 0.695 (V3), all (i) 0 -> V1 (taking kmax = 0.700 before removing V2 gives V3)
    assert xmask.c2x_select(st(0.0, 0.688, 0.0, 0.700, 0.0, 0.695), v2_admissible=False)[0] == "V1"
    # within 0.01 of the largest kappa (not chained): 0.684, 0.692, 0.700 -> V2
    assert xmask.c2x_select(st(0.0, 0.684, 0.0, 0.692, 0.0, 0.700), v2_admissible=True)[0] == "V2"
    # no admissible variant: the smallest (i) over V1, V2 and V3, V2 included even when inadmissible
    v, reason = xmask.c2x_select(st(0.020, 0.9, 0.010, 0.5, 0.020, 0.6), v2_admissible=False)
    assert v == "V2" and "no admissible" in reason  # V2 fails only the V2 condition
    assert xmask.c2x_select(st(0.03, 0.9, 0.02, 0.5, 0.015, 0.6), v2_admissible=False)[0] == "V3"
    assert xmask.c2x_select(st(0.02, 0.9, 0.03, 0.5, 0.02, 0.6), v2_admissible=False)[0] == "V1"  # V1 = V3
    assert xmask.c2x_select(st(0.03, 0.9, 0.02, 0.5, 0.02, 0.6), v2_admissible=False)[0] == "V2"  # V2 = V3
    assert xmask.c2x_select(st(0.02, 0.9, 0.02, 0.5, 0.03, 0.6), v2_admissible=False)[0] == "V1"  # V1 = V2
    with pytest.raises(TypeError):
        xmask.c2x_select(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6), v2_admissible={"v2_admissible": False})


def test_vh_clip0_share_pools_counts_and_decides_in_integers():
    sc = {"a": {"n_vh_le_45": 1, "n_valid": 20}, "b": {"n_vh_le_45": 4, "n_valid": 80}}
    r = xmask.vh_clip0_share(sc)
    assert (r["n_45"], r["n_valid"], r["v2_admissible"]) == (5, 100, True)  # 20 n_45 = n_valid: admissible
    assert r["s_VH"] == 0.05 and [d["share"] for d in r["per_scene"]] == [0.05, 0.05]
    assert [d["scene"] for d in r["per_scene"]] == ["a", "b"] and r["level_db"] == -45.0
    sc["b"]["n_vh_le_45"] = 5
    assert xmask.vh_clip0_share(sc)["v2_admissible"] is False  # one more: inadmissible
    # the pooled ratio decides, not the mean of the per-scene shares
    seq = [{"n_vh_le_45": 9, "n_valid": 100}, {"n_vh_le_45": 40, "n_valid": 1000}]  # mean 0.065, pooled 0.0445
    r = xmask.vh_clip0_share(seq)
    assert r["v2_admissible"] and np.mean([d["share"] for d in r["per_scene"]]) > 0.05 > r["s_VH"]
    seq = [{"n_vh_le_45": 1, "n_valid": 100}, {"n_vh_le_45": 70, "n_valid": 1000}]  # mean 0.04, pooled 0.0645
    r = xmask.vh_clip0_share(seq)
    assert not r["v2_admissible"] and np.mean([d["share"] for d in r["per_scene"]]) < 0.05 < r["s_VH"]
    for bad in ([], [{"n_valid": 3}], [{"n_vh_le_45": 1.0, "n_valid": 3}], [{"n_vh_le_45": 4, "n_valid": 3}],
                [{"n_vh_le_45": True, "n_valid": 3}], [{"n_vh_le_45": 0, "n_valid": 0}], [{"n_vh_le_45": -1, "n_valid": 3}]):
        with pytest.raises(ValueError):
            xmask.vh_clip0_share(bad)
    assert xmask.vh_clip0_share([{"n_vh_le_45": np.int64(1), "n_valid": np.int64(30)}])["n_45"] == 1


def test_vh_clip0_share_from_decode_counts_of_pixel_planes():
    """n_45 and n_valid counted as in section 3 on the planes as read: VH at -45, -47, -50 and -62.5 dB with a
    valid VV counts in both; VH at the float16 value -44.96875 dB, at -42 and at -40 dB counts in n_valid
    only; a pixel at -50 dB in both channels (floor rule) and a -32768 pixel count in neither."""
    vh16 = np.array([[-45, -47, -50, -62.5, -44.96875, -42, -40, -50, -32768]], np.float16)
    vv16 = np.array([[-18, -18, -18, -18, -18, -18, -18, -50, -18]], np.float16)
    vv, vh = vv16.astype(np.float32), vh16.astype(np.float32)
    c = xview3.value_counts_v4(vv, vh)
    assert (c["n_vh_le_45"], c["n_valid"], c["n_floor"]) == (4, 7, 1)
    r = xmask.vh_clip0_share({"s": c})
    assert (r["n_45"], r["n_valid"], r["v2_admissible"]) == (4, 7, False)


@pytest.mark.s15(14)
def test_s15_14_c2x_end_to_end_on_synthetic_scenes():
    """Phase-1 order on two synthetic D scenes (rule version 4.0): s_VH from the value counts of the planes
    alone (before any label is used), masks of the three variants with the fill computed once per scene and
    shared, kappa against the official land of a matching bathymetry raster, the ship-on-land share of ships
    at sea and against the coast, the choice."""
    geom = _geom()
    stats = {}
    scenes = [_db_scene(seed=s) for s in (8, 9)]
    clip0 = xmask.vh_clip0_share({f"s{k}": xview3.value_counts_v4(vv, vh) for k, (vv, vh, _) in enumerate(scenes)})
    assert clip0["v2_admissible"] and clip0["s_VH"] < 0.05
    fill = {}
    for k, (vv, vh, _) in enumerate(scenes):
        _A, N, _ = _grey(vv, vh, geom, "V1")
        fill[k] = (N, xmask.nearest_valid_index(N))
    # bathymetry land for VV x < 400 px: bathymetry columns floor(1 + x / 50) <= 8
    off = xmask.official_land_blocks(_bathy(_land_columns(9)), geom)
    f_off = xmask.official_land_fraction(off, geom)
    ships = (np.array([100, 300, 500, 700, 420]), np.array([900, 700, 1100, 600, 430]))  # (rows, cols)
    for v in rule_v3.VARIANT_ORDER:
        Ls, fl, fo = [], [], []
        for k, (vv, vh, _) in enumerate(scenes):
            A, N, _ = _grey(vv, vh, geom, v)
            assert np.array_equal(N, fill[k][0])  # N does not depend on the variant: one fill per scene
            lm = xmask.land_mask_v4(A, N, v, workers=2, fill_index=fill[k][1])
            assert lm.contrast_db >= 8.0 and lm.upper_share <= 0.85 and lm.has_land
            Ls.append(lm.L)
            fl.append(xmask.land_fraction(lm.L, geom).ravel())
            fo.append(f_off.ravel())
        stats[v] = {"available": True, "ship_on_land": xmask.ship_on_land(Ls, [ships, ships]),
                    "kappa": xmask.c2x_kappa(np.concatenate(fl), np.concatenate(fo))}
    for v in rule_v3.VARIANT_ORDER:
        assert stats[v]["ship_on_land"] == 0.0 and stats[v]["kappa"] > 0.8, (v, stats[v])
    variant, reason = xmask.c2x_select(stats, v2_admissible=clip0["v2_admissible"])
    assert variant == "V1" and "largest kappa" in reason


# ------------------------------------------------------------------ secondary analysis 13 (s11 item 13)


def test_far_from_official_land_block_distance_hand_cases(monkeypatch):
    """Block of a ship = (row // 16, col // 16); far iff the rule B block distance times 160 m exceeds
    5,000 m (strict). 32 blocks = 5,120 m is far, 31 blocks = 4,960 m is not; diagonals use the
    Euclidean block distance (sqrt(986) blocks = 5,024 m far, sqrt(949) blocks = 4,929 m not)."""
    geom = _geom()  # 70 x 90 blocks
    off = np.zeros((geom.block_rows, geom.block_cols), bool)
    off[0, 0] = True
    rows = np.array([8, 8, 16 * 25 + 5, 16 * 25 + 15, 0])
    cols = np.array([16 * 32 + 3, 16 * 31 + 15, 16 * 19, 16 * 18 + 7, 0])
    assert xmask.far_from_official_land(off, geom, rows, cols).tolist() == [True, False, True, False, False]
    assert xmask.far_from_official_land(off, geom, np.array([], int), np.array([], int)).shape == (0,)
    # a scene without any official land block: every ship is far and no distance transform is computed

    def boom(*a, **k):
        raise AssertionError("no distance transform without official land")

    monkeypatch.setattr(ndimage, "distance_transform_edt", boom)
    assert xmask.far_from_official_land(np.zeros_like(off), geom, rows, cols).all()
    monkeypatch.undo()
    with pytest.raises(ValueError):  # a label error (outside the raster) must be excluded first
        xmask.far_from_official_land(off, geom, np.array([geom.H]), np.array([0]))
    with pytest.raises(ValueError):
        xmask.far_from_official_land(off, geom, np.array([1.5]), np.array([0.0]))
    with pytest.raises(ValueError):
        xmask.far_from_official_land(off[:, :-1], geom, rows, cols)


def test_item13_scene_and_report_hand_case():
    geom = _geom()  # 7 x 9 cells of 160 px (10 x 10 blocks)
    off = np.zeros((geom.block_rows, geom.block_cols), bool)
    off[:, 0] = True  # official land in block column 0
    no_sea = np.zeros((geom.R, geom.C), bool)
    no_sea[0, 4] = True  # block columns 40..49: far (>= 40 blocks from column 0)
    no_sea[1, 1] = True  # block columns 10..19: near
    group = np.zeros((geom.R, geom.C), np.int8)
    group[:, :2] = COASTAL
    um = np.ones((geom.R, geom.C), bool)
    rows = np.array([5, 6, 165, 400, 7])
    cols = np.array([16 * 41, 16 * 45, 16 * 12, 16 * 60, 16 * 49])  # far, far (same unit), near, sea, far
    sc = xmask.item13_scene(geom, rows, cols, no_sea, group, um, off, cx3=False)
    assert sc["far"].tolist() == [True, True, False, False, True] and not sc["unavailable"].any()
    assert (sc["n_ships"], sc["n_far"], sc["n_unavailable"], sc["units_far"]) == (5, 3, 0, 1)
    assert sc["groups"]["open"]["n_far"] == 3 and sc["groups"]["coastal"]["n_ships"] == 1
    cx = xmask.item13_scene(geom, rows, cols, no_sea, group, um, None, cx3=True)
    assert cx["n_far"] == 0 and cx["n_unavailable"] == 4 and cx["units_unavailable"] == 2
    assert cx["groups"]["coastal"]["n_unavailable"] == 1
    rep = xmask.item13_report({"t1": sc, "t2": cx}, smr={"E1": 0.04})
    assert rep["n_ships_T"] == 10 and rep["pooled"]["n_far"] == 3 and rep["pooled"]["n_unavailable"] == 4
    assert rep["pooled"]["share_far_of_T"] == 0.3 and rep["per_scene"]["t1"]["share_far_of_T"] == 0.3
    assert rep["groups"]["open"]["n_far"] == 3 and rep["smr"] == {"E1": 0.04} and rep["far_m"] == 5000.0
    with pytest.raises(ValueError):
        xmask.item13_scene(geom, rows, cols, no_sea, group, um, None, cx3=False)
    with pytest.raises(ValueError):
        xmask.item13_scene(geom, rows, cols, no_sea, group, um, off, cx3=True)
    um2 = um.copy()
    um2[0, 4] = False
    with pytest.raises(ValueError, match="not a unit"):
        xmask.item13_scene(geom, rows, cols, no_sea, group, um2, off, cx3=False)
    with pytest.raises(ValueError):
        xmask.item13_report({})
