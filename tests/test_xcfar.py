"""xView3 S-CFAR (src/sarscreen/xcfar.py): rule section 15 test (12) and the version 3.0 analogs of
tests (5) and (6), on synthetic float scenes only.

Covered: hand-computed pooled values (linear and dB domain, invalid pixels, pooled validity), the
masked ring (n_q exactly 336 and 335, half-plane and corner counts, sigma floor), a plain numpy
reference of the whole statistic, equality with the version 2.0 ring formula where the ring is
fully valid, strip-vs-full equality on a 4,000 x 4,000 crop with no-data wedges for two strip
heights, virtual padding on sizes that are not multiples of 800, the -50 dB clip and the -32768
no-data value, contingent C1, large valid values (a bright pixel at 250 dB, 400 dB and the float16
maximum of 65,504 dB, the exact log-domain path, the direct 3 x 3 sums, refusal above 65,504 dB),
visible blocks, AK and no-sea cells (hand grid, the AMENDMENT_2.md G1
case built from validity alone, tie at n_vis = n_sea / 2), AK handling through calibration, the
cell-size ablation, degenerate scenes and row 7. No xView3 file is read.

Tolerances: strip against full computation, 1e-4 absolute where |z| < 1,024 (the float32 limit of an
absolute 1e-4, see Z_ABS_LIMIT) and 1e-6 relative above; float64 references, 1e-5 + 1e-6 |z|.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sarscreen import calibrate as cal
from sarscreen import cfar, evaluate, rule, rule_v3, seamask, synthetic, xcfar
from sarscreen.xtypes import CfarResult, SceneGeometry

TOL = rule_v3.CFAR_STRIP_TEST_TOL  # 1e-4 (section 4)
# z is float32: its spacing is 2^-13 = 1.22e-4 from |z| = 1,024 on, more than TOL, so a one-ulp difference
# between two summation orders would break the absolute 1e-4 there. The absolute tolerance is applied where
# |z| < Z_ABS_LIMIT (the test (12) crop asserts that every finite z lies there); larger |z| (bright pixels on
# a floored sigma) are compared relatively, |difference| <= REL64 |z|.
Z_ABS_LIMIT = 1024.0
assert np.spacing(np.float32(Z_ABS_LIMIT)) > TOL > np.spacing(np.nextafter(np.float32(Z_ABS_LIMIT), np.float32(0.0)))
# Comparisons with float64 references (hand values, plain numpy, version 2.0 float64 code):
# |z - ref| <= ABS64 + REL64 |ref|. The relative part covers the float32 rounding of z (2^-24 |z|, above
# ABS64 once |z| > 168); the absolute part covers float32 power values near z = 0.
REL64, ABS64 = 1e-6, 1e-5
GT = (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)  # a north-up 10 m UTM geotransform (unused by xcfar)
GRID = rule_v3.threshold_grid("CFAR")


def _close64(z, ref, atol: float = ABS64):
    """z (float32 from xcfar) against a float64 reference, relative plus absolute tolerance."""
    np.testing.assert_allclose(z, ref, rtol=REL64, atol=atol)


def _assert_strip_equals_full(st: np.ndarray, full: np.ndarray, all_below_limit: bool = True) -> float:
    """Strip result against the full computation (both float32 block maxima or z): the same -inf entries,
    |difference| <= 1e-4 where |z| < 1,024 and <= 1e-6 |z| above. all_below_limit: also assert that no
    finite value reaches 1,024 (the absolute 1e-4 then covers everything). Returns max |z| over finite z."""
    fin = np.isfinite(full)
    assert np.array_equal(np.isfinite(st), fin) and np.array_equal(st[~fin], full[~fin])
    zmax = float(np.max(np.abs(full[fin]), initial=0.0))
    small = fin & (np.abs(full) < Z_ABS_LIMIT)
    if all_below_limit:
        assert zmax < Z_ABS_LIMIT, f"max |z| = {zmax} reaches the float32 limit of the absolute 1e-4"
    assert np.max(np.abs(st[small] - full[small]), initial=0.0) <= TOL
    big = fin & ~small
    assert (np.abs(st[big].astype(np.float64) - full[big]) <= REL64 * np.abs(full[big])).all()
    return zmax


def _geom(H: int, W: int, unit: int = rule_v3.CELL_PX) -> SceneGeometry:
    return SceneGeometry("synthetic", "validation", H, W, GT, 32633, unit)


def _scene(H: int, W: int, seed: int, wedge: bool = True, hole: bool = True, speckles: int = 40):
    """Synthetic xView3-like dB planes: K clutter (ENL 4.4) at -20 dB (VV) and -28 dB (VH), bright
    targets, a triangular no-data wedge at the left swath edge, a rectangular no-data hole and isolated
    invalid pixels (NaN in both bands, joint validity), clipped at -50 dB like the decode stage."""
    rng = np.random.default_rng(seed)
    vv = 10.0 * np.log10(synthetic.k_intensity((H, W), 4.4, 6.0, 1.0, rng)) - 20.0
    vh = 10.0 * np.log10(synthetic.k_intensity((H, W), 4.4, 6.0, 1.0, rng)) - 28.0
    for _ in range(max(1, H * W // 40000)):
        y, x = int(rng.integers(0, H - 3)), int(rng.integers(0, W - 3))
        vv[y : y + 2, x : x + 2] += 15.0
        vh[y : y + 2, x : x + 2] += 12.0
    bad = np.zeros((H, W), dtype=bool)
    if wedge:
        yy, xx = np.mgrid[0:H, 0:W]
        bad |= xx < (0.18 * W) * (1.0 - yy / (1.5 * H))
    if hole:
        bad[H // 2 : H // 2 + max(4, H // 20), W // 3 : W // 3 + W // 4] = True
    ys, xs = rng.integers(0, H, speckles), rng.integers(0, W, speckles)
    bad[ys, xs] = True
    vv = np.maximum(vv, -50.0).astype(np.float32)
    vh = np.maximum(vh, -50.0).astype(np.float32)
    vv[bad] = np.nan
    vh[bad] = np.nan
    return vv, vh


def _nodata_blocks(vv: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """N: blocks of the padded grid with fewer than 128 valid pixels (padding is invalid)."""
    v = np.zeros((geom.Hp, geom.Wp), dtype=bool)
    v[: geom.H, : geom.W] = np.isfinite(vv)
    b = geom.block
    counts = v.reshape(geom.block_rows, b, geom.block_cols, b).sum(axis=(1, 3))
    return counts < rule_v3.NODATA_BLOCK_MIN_VALID


# ------------------------------------------------------------------ plain numpy reference of section 4


def _ref_pooled(d: np.ndarray, valid: np.ndarray, domain: str):
    """Steps 1 and 2 by the definition: explicit 3 x 3 sums with numpy 'reflect' (= BORDER_REFLECT_101)."""
    h, w = d.shape
    x = np.where(valid, np.maximum(d.astype(np.float64), -50.0), 0.0)
    if domain == "linear":
        x = np.where(valid, 10.0 ** (x / 10.0), 0.0)
    xp = np.pad(x, 1, mode="reflect")
    vp = np.pad(valid.astype(np.float64), 1, mode="reflect")
    s3 = sum(xp[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3))
    s3v = sum(vp[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3))
    defined = s3v >= 1
    J = np.where(defined, s3 / np.where(defined, s3v, 1.0), -np.inf)
    Jm = J.reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))
    q = defined.reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
    with np.errstate(divide="ignore"):
        P = 10.0 * np.log10(np.where(q, Jm, 1.0)) if domain == "linear" else Jm
    return np.where(q, P, np.nan), q


def _ref_ring(P: np.ndarray, q: np.ndarray):
    """Steps 3 and 4 by the definition: explicit sums over the 672 ring cells of every pooled pixel."""
    o, g = rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD
    ring = cfar.ring_mask(o, g)
    Pp = np.pad(np.where(q, P, 0.0), o // 2, mode="reflect")
    qp = np.pad(q.astype(np.float64), o // 2, mode="reflect")
    wP = np.lib.stride_tricks.sliding_window_view(Pp, (o, o))[:, :, ring]
    wq = np.lib.stride_tricks.sliding_window_view(qp, (o, o))[:, :, ring]
    n = wq.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = wP.sum(axis=-1) / n
        var = (wP**2).sum(axis=-1) / n - mu**2
        z = (P - mu) / np.maximum(np.sqrt(np.maximum(var, 0.0)), rule_v3.CFAR_SIGMA_FLOOR_DB)
    return np.where(q & (n >= rule_v3.CFAR_MIN_VALID_RING), z, -np.inf), n


def _ref_z(vv, vh, valid, domain):
    zs = []
    for d in (vv, vh):
        P, q = _ref_pooled(d, valid, domain)
        zs.append(_ref_ring(P, q)[0])
    return zs


# ------------------------------------------------------------------ steps 1 and 2: hand values


def test_pooled_plane_hand_values():
    """2 x 2 plane, BORDER_REFLECT_101 (index -1 -> 1, 2 -> 0): the 3 x 3 sums weigh the four pixels
    1, 2, 2, 4 times. d = [[0, -10], [-10, -10]] dB, so w = [[1, 0.1], [0.1, 0.1]]."""
    d = np.array([[0.0, -10.0], [-10.0, -10.0]], dtype=np.float32)
    v = np.ones((2, 2), dtype=bool)
    # J = [[1.8, 2.7], [2.7, 4.5]] / 9 = [[0.2, 0.3], [0.3, 0.5]]; P = 10 log10(0.5)
    P, q = xcfar.pooled_plane(d, v, "linear")
    assert q.tolist() == [[True]] and P.dtype == np.float64
    assert P[0, 0] == pytest.approx(10.0 * np.log10(0.5), abs=1e-6)  # -3.0103 dB (w is float32)
    # dB domain: J = [[-80, -70], [-70, -50]] / 9; P = -50 / 9
    P, _ = xcfar.pooled_plane(d, v, "db")
    assert P[0, 0] == pytest.approx(-50.0 / 9.0, abs=1e-9)
    # pixel (1, 1) invalid: S3v = [[5, 7], [7, 8]], S3w = [[1.4, 2.5], [2.5, 4.4]]; J is defined at the
    # invalid pixel itself (it has valid neighbours) and is the maximum: 4.4 / 8 = 0.55
    d2 = d.copy()
    d2[1, 1] = np.nan
    P, q = xcfar.pooled_plane(d2, np.isfinite(d2), "linear")
    assert q[0, 0] and P[0, 0] == pytest.approx(10.0 * np.log10(0.55), abs=1e-6)
    P, _ = xcfar.pooled_plane(d2, np.isfinite(d2), "db")  # J = [[-40/5, -50/7], [-50/7, -40/8]]
    assert P[0, 0] == pytest.approx(-40.0 / 8.0, abs=1e-9)
    # values below -50 dB are clipped; values at invalid pixels are ignored whatever they are
    d3 = np.array([[-80.0, -50.0], [-50.0, 1e6]], dtype=np.float32)
    P, _ = xcfar.pooled_plane(d3, np.array([[True, True], [True, False]]), "linear")
    assert P[0, 0] == pytest.approx(-50.0, abs=1e-5)  # float32 power: 10^-5 to about 3e-7 relative


def test_pooled_validity_needs_one_defined_pixel():
    """A pooled pixel is valid iff J is defined at one of its four pixels: on a 6 x 6 plane with
    rows 1..4 and columns 1..4 invalid, only pooled pixel (1, 1) (pixels 2..3 x 2..3, whose 3 x 3
    neighbourhoods hold no valid pixel) is invalid; P is NaN there."""
    d = np.full((6, 6), -20.0, dtype=np.float32)
    v = np.ones((6, 6), dtype=bool)
    v[1:5, 1:5] = False
    P, q = xcfar.pooled_plane(d, v)
    expect = np.ones((3, 3), dtype=bool)
    expect[1, 1] = False
    assert np.array_equal(q, expect)
    assert np.isnan(P[1, 1]) and np.allclose(P[q], -20.0, atol=1e-6)
    # no valid pixel at all: every pooled pixel invalid
    P, q = xcfar.pooled_plane(d, np.zeros((6, 6), dtype=bool), "db")
    assert not q.any() and np.isnan(P).all()


def test_point_target_peak_and_sigma_floor_hand_value():
    """Constant -20 dB sea with one +20 dB pixel: the 3 x 3 mean of power around it is
    (100 + 8 * 0.01) / 9 at the target and its neighbours, so P = 10 log10(11.12) dB; every ring cell
    of that pooled pixel is -20 dB (sigma 0, floored at 0.1 dB), so z = (10.4610 + 20) / 0.1 = 304.61.
    dB domain: J = (20 - 160) / 9, z = (-140 / 9 + 20) / 0.1 = 44.44. The peak survives the pooling."""
    H, W = 192, 160
    vv = np.full((H, W), -20.0, dtype=np.float32)
    y, x = 101, 77
    vv[y, x] = 20.0
    vh = vv.copy()
    g = _geom(H, W, unit=32)
    P, q = xcfar.pooled_plane(vv, np.ones((H, W), dtype=bool))
    assert P[y // 2, x // 2] == pytest.approx(10.0 * np.log10(100.08 / 9.0), abs=1e-6)
    z = xcfar.z_planes(vv, vh, np.ones((H, W), dtype=bool))
    z_lin = (10.0 * np.log10(100.08 / 9.0) + 20.0) / 0.1
    z_db = (-140.0 / 9.0 + 20.0) / 0.1
    assert z["max"][y // 2, x // 2] == pytest.approx(z_lin, rel=REL64, abs=ABS64)
    assert z["db"][y // 2, x // 2] == pytest.approx(z_db, rel=REL64, abs=ABS64)
    for strip_rows in (16, 96):
        b = xcfar.block_max_x3(vv, vh, g, strip_rows=strip_rows, workers=2)
        assert np.unravel_index(np.argmax(b["max"]), b["max"].shape) == (y // 16, x // 16)
        assert b["max"][y // 16, x // 16] == pytest.approx(z_lin, rel=REL64, abs=ABS64)
        assert b["db"][y // 16, x // 16] == pytest.approx(z_db, rel=REL64, abs=ABS64)


# ------------------------------------------------------------------ steps 3 and 4: the masked ring


@pytest.mark.s15(12)
def test_s15_12_minus_inf_where_fewer_than_336_ring_cells():
    """z = -inf where fewer than 336 ring cells are valid. Centre pooled pixel of a 61 x 61 grid (its
    ring lies inside the grid): with 336 ring cells invalid n_q = 336 and z is the hand formula over the
    valid ring cells; with 337 invalid n_q = 335 and z = -inf."""
    o, g = rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD
    rng = np.random.default_rng(5)
    P = rng.normal(-20.0, 1.5, (61, 61))
    c = 30
    ring = cfar.ring_mask(o, g)
    ry, rx = np.nonzero(ring)
    ry, rx = ry + c - o // 2, rx + c - o // 2
    assert ry.size == rule_v3.CFAR_N_RING == 672
    for n_invalid, finite in ((rule_v3.CFAR_N_RING - 336, True), (rule_v3.CFAR_N_RING - 335, False)):
        q = np.ones((61, 61), dtype=bool)
        q[ry[:n_invalid], rx[:n_invalid]] = False
        z = xcfar.masked_ring_z(P, q)
        assert z.dtype == np.float32
        if finite:
            vals = P[ry[n_invalid:], rx[n_invalid:]]
            assert vals.size == 336
            expect = (P[c, c] - vals.mean()) / max(vals.std(), 0.1)
            assert z[c, c] == pytest.approx(expect, rel=REL64, abs=ABS64)
        else:
            assert z[c, c] == -np.inf
    # an invalid pooled pixel is -inf whatever its ring holds
    q = np.ones((61, 61), dtype=bool)
    q[c, c] = False
    assert xcfar.masked_ring_z(np.where(q, P, np.nan), q)[c, c] == -np.inf


@pytest.mark.s15(12)
def test_s15_12_masked_ring_counts_half_plane_and_corner():
    """Hand counts: on a valid half-plane (pooled columns >= c0) a pixel on the boundary column sees
    9 columns of 14 ring cells and 7 columns of 31: n_q = 126 + 217 = 343 >= 336 (finite); at the
    corner of a valid quadrant n_q = 16 * 16 - 9 * 9 = 175 < 336 (-inf). Brute-force counts agree."""
    rng = np.random.default_rng(6)
    P = rng.normal(-20.0, 1.0, (70, 90))
    c0, r0 = 40, 30
    q = np.zeros((70, 90), dtype=bool)
    q[:, c0:] = True
    z = xcfar.masked_ring_z(np.where(q, P, np.nan), q)
    _, n_ref = _ref_ring(P, q)
    assert n_ref[35, c0] == 9 * 14 + 7 * 31 == 343 and np.isfinite(z[35, c0])
    assert z[35, c0 - 1] == -np.inf  # invalid pixel
    assert np.array_equal(np.isfinite(z), q & (n_ref >= 336))
    q2 = np.zeros((70, 90), dtype=bool)
    q2[r0:, c0:] = True
    z2 = xcfar.masked_ring_z(np.where(q2, P, np.nan), q2)
    _, n2 = _ref_ring(P, q2)
    assert n2[r0, c0] == 16 * 16 - 9 * 9 == 175 and z2[r0, c0] == -np.inf
    assert np.array_equal(np.isfinite(z2), q2 & (n2 >= 336))


def test_sigma_floor_is_0_1_db():
    """A flat ring (sigma 0) is floored at 0.1 dB: z = (5.3 - 5.0) / 0.1 = 3.0."""
    P = np.full((61, 61), 5.0)
    P[30, 30] = 5.3
    z = xcfar.masked_ring_z(P, np.ones_like(P, dtype=bool))
    assert z[30, 30] == pytest.approx(3.0, rel=REL64, abs=ABS64)
    assert rule_v3.CFAR_SIGMA_FLOOR_DB == 0.1


def test_z_planes_match_plain_numpy_reference():
    """Every statistic equals an independent implementation of steps 1 to 4 (explicit 3 x 3 and ring
    sums, no OpenCV) on a small scene with a no-data wedge, a hole and isolated invalid pixels."""
    vv, vh = _scene(128, 192, seed=11)
    valid = np.isfinite(vv)
    z = xcfar.z_planes(vv, vh, valid)
    lin = _ref_z(vv, vh, valid, "linear")
    db = _ref_z(vv, vh, valid, "db")
    expect = {"max": np.maximum(*lin), "vv": lin[0], "vh": lin[1], "db": np.maximum(*db)}
    for k in rule_v3.CFAR_STATISTICS:
        assert z[k].dtype == np.float32 and z[k].shape == (64, 96)
        fin = np.isfinite(expect[k])
        assert np.array_equal(np.isfinite(z[k]), fin)
        assert 0.3 < fin.mean() < 1.0  # the masked ring removed part of the scene, not all of it
        _close64(z[k][fin], expect[k][fin])
        assert (z[k][~fin] == -np.inf).all()


@pytest.mark.s15(12)
def test_s15_12_masked_ring_equals_v2_formula_where_fully_valid():
    """Where n_q = 672 the masked ring is the version 2.0 formula (cfar.ring_mean of P and P^2), whatever
    the values at invalid pooled pixels; on a fully valid scene the dB-domain statistic is
    cfar.pooled_z(d, sigma_floor=0.1) and the linear statistic is the version 2.0 ring on the
    power-domain P."""
    o, g = rule_v3.CFAR_OUTER, rule_v3.CFAR_GUARD
    vv, _ = _scene(256, 320, seed=12)
    valid = np.isfinite(vv)
    for domain in xcfar.DOMAINS:
        P, q = xcfar.pooled_plane(vv, valid, domain)
        z = xcfar.masked_ring_z(P, q)
        n_q = cfar.box_sum(q.astype(np.float64), o) - cfar.box_sum(q.astype(np.float64), g)
        full = q & (n_q == rule_v3.CFAR_N_RING)
        assert full.mean() > 0.5 and (~full & q).any()
        for fill in (7.5, -400.0):  # values at invalid cells never enter a fully valid ring
            Pf = np.where(q, P, fill)
            mu = cfar.ring_mean(Pf, o, g)
            var = cfar.ring_mean(Pf * Pf, o, g) - mu * mu
            z2 = (Pf - mu) / np.maximum(np.sqrt(np.maximum(var, 0.0)), 0.1)
            _close64(z[full], z2[full])
    # fully valid scene, VV and VH alike
    rng = np.random.default_rng(13)
    d = np.maximum(10.0 * np.log10(synthetic.k_intensity((160, 224), 4.4, 6.0, 1.0, rng)) - 20.0, -50.0)
    d = d.astype(np.float32)
    ones = np.ones(d.shape, dtype=bool)
    z_db = xcfar.masked_ring_z(*xcfar.pooled_plane(d, ones, "db"))
    _close64(z_db, cfar.pooled_z(d.astype(np.float64), sigma_floor=0.1))
    P_lin = 10.0 * np.log10(cfar.block_max(cfar.box_sum(10.0 ** (d.astype(np.float64) / 10.0), 3) / 9.0, 2))
    mu = cfar.ring_mean(P_lin, o, g)
    sd = np.sqrt(np.maximum(cfar.ring_mean(P_lin**2, o, g) - mu**2, 0.0))
    z_lin = xcfar.masked_ring_z(*xcfar.pooled_plane(d, ones, "linear"))
    _close64(z_lin, (P_lin - mu) / np.maximum(sd, 0.1))
    zz = xcfar.z_planes(d, d, ones, ("vv", "db"))
    np.testing.assert_allclose(zz["db"], z_db, rtol=0, atol=0)
    np.testing.assert_allclose(zz["vv"], z_lin, rtol=0, atol=0)


# ------------------------------------------------------------------ strips (section 4; tests (5) and (12))


@pytest.mark.s15(5, 12)
def test_s15_12_strip_vs_full_4000_crop_with_nodata_wedges():
    """Section 4 / test (12): on a 4,000 x 4,000 float crop with no-data regions, strips of 1,600 and
    432 rows (the last strip shorter) with the 32-row halo equal the full-image computation to within
    1e-4 for every statistic, with the same -inf blocks, the same cell scores to within 1e-4 and the
    same AK flags; the thread count changes nothing.

    Limit of the absolute 1e-4: z is float32, whose spacing is 1.22e-4 from |z| = 1,024 on, so a one-ulp
    difference between the two summation orders would exceed 1e-4 there. Every finite z of this crop lies
    below 1,024 (asserted), so the absolute tolerance holds for all of them; larger z are compared
    relatively in test_s15_12_valid_bright_pixels_up_to_the_float16_maximum."""
    n = rule_v3.CFAR_STRIP_TEST_CROP
    vv, vh = _scene(n, n, seed=21, speckles=400)
    vv[2400:2432, :] = np.nan  # a no-data band across the crop
    vh[2400:2432, :] = np.nan
    vv[3200:4000, 3300:3332] = np.nan  # a narrow valid gap between two no-data regions
    vh[3200:4000, 3300:3332] = np.nan
    vv[3200:4000, 3364:3400] = np.nan
    vh[3200:4000, 3364:3400] = np.nan
    sparse = np.zeros((n // 16, n // 16), dtype=bool)  # cell (2, 5): a no-data block every 3 blocks,
    sparse[50:100:3, 200:250:3] = True  # so that E covers all its sea (an AK cell)
    for p in (vv, vh):
        p[np.repeat(np.repeat(sparse, 16, 0), 16, 1)] = np.nan
    g = _geom(n, n)
    assert (g.Hp, g.Wp) == (n, n)
    full = xcfar.block_max_x3_full(vv, vh, g)
    N = _nodata_blocks(vv, g)
    L = np.zeros_like(N)
    L[:50, 200:] = True  # land: cell (1, 5) is a no-sea cell
    L[200:230, 100:130] = True
    ref = xcfar.cfar_cells(full, L, N, g)
    assert ref.no_sea[0, 4] and ref.ak[1, 4] and (~ref.ak & ~ref.no_sea).sum() >= 15
    for k in rule_v3.CFAR_STATISTICS:  # the documented limit of the absolute 1e-4 (float32 z)
        fin = np.isfinite(full[k])
        assert fin.mean() > 0.5 and np.max(np.abs(full[k][fin])) < Z_ABS_LIMIT
    runs = {}
    for strip_rows in (rule_v3.CFAR_STRIP_ROWS, 432):
        st = xcfar.block_max_x3(vv, vh, g, strip_rows=strip_rows, workers=4)
        runs[strip_rows] = st
        for k in rule_v3.CFAR_STATISTICS:
            fin = np.isfinite(full[k])
            assert st[k].dtype == np.float32 and st[k].shape == (n // 16, n // 16)
            assert np.array_equal(np.isfinite(st[k]), fin)
            assert np.max(np.abs(st[k][fin] - full[k][fin])) <= TOL
            _assert_strip_equals_full(st[k], full[k])
        res = xcfar.cfar_cells(st, L, N, g)
        assert np.array_equal(res.ak, ref.ak) and np.array_equal(res.visible, ref.visible)
        for key, s in ref.scores.items():
            fin = np.isfinite(s)
            assert np.array_equal(np.isfinite(res.scores[key]), fin) and np.array_equal(res.scores[key][~fin], s[~fin])
            assert np.max(np.abs(res.scores[key][fin] - s[fin])) <= TOL and np.max(np.abs(s[fin])) < Z_ABS_LIMIT
    one = xcfar.block_max_x3(vv, vh, g, strip_rows=432, workers=1)
    assert all(np.array_equal(one[k], runs[432][k]) for k in rule_v3.CFAR_STATISTICS)


def test_strips_and_virtual_padding_on_sizes_not_multiple_of_800():
    """H = 1,000 and W = 900 pad to 1,600 x 1,600 (section 1). Strips of 16, 160 and 1,600 rows over the
    padded rows equal the explicitly padded full computation; blocks whose pixels and neighbours are all
    padding are -inf; the result matches the plain numpy reference on the explicitly padded scene."""
    H, W = 1000, 900
    vv, vh = _scene(H, W, seed=31, speckles=100)
    g = _geom(H, W)
    assert (g.Hp, g.Wp, g.R, g.C) == (1600, 1600, 2, 2)
    full = xcfar.block_max_x3_full(vv, vh, g)
    for strip_rows in (16, 160, 1600):
        st = xcfar.block_max_x3(vv, vh, g, strip_rows=strip_rows, workers=3)
        for k in rule_v3.CFAR_STATISTICS:
            _assert_strip_equals_full(st[k], full[k])
    # padding: block rows from 1008 // 16 = 63 and columns from 912 // 16 = 57 hold no pooled pixel
    # with a defined J (J reaches one pixel into the padding), so they are -inf
    for k in rule_v3.CFAR_STATISTICS:
        assert (full[k][63:, :] == -np.inf).all() and (full[k][:, 57:] == -np.inf).all()
    # a padded crop against the plain numpy reference (bottom-right corner of the scene)
    sub_v = np.full((256, 256), np.nan, dtype=np.float32)
    sub_h = sub_v.copy()
    sub_v[:H - 840, :W - 740] = vv[840:, 740:]
    sub_h[:H - 840, :W - 740] = vh[840:, 740:]
    z = xcfar.z_planes(sub_v, sub_h, np.isfinite(sub_v), ("max",))["max"]
    ref = np.maximum(*_ref_z(sub_v, sub_h, np.isfinite(sub_v), "linear"))
    fin = np.isfinite(ref)
    assert np.array_equal(np.isfinite(z), fin) and fin.any() and not fin.all()
    _close64(z[fin], ref[fin])


def test_clip_nodata_value_and_joint_validity():
    """Section 3: values below -50 dB act as -50 dB; -32768 is invalid like NaN; a pixel invalid in VH
    only is invalid in both bands (joint validity); under contingent C1 only VV decides."""
    H, W = 192, 160
    vv, vh = _scene(H, W, seed=41)
    g = _geom(H, W, unit=32)
    base = xcfar.block_max_x3(vv, vh, g, strip_rows=64, workers=1)
    dim = vv < -25.0
    assert dim.sum() > 500
    low, ref = vv.copy(), vv.copy()
    low[dim] = -75.0  # values below the floor ...
    ref[dim] = -50.0  # ... act as the floor
    a = xcfar.block_max_x3(low, vh, g, strip_rows=64, workers=1)
    b = xcfar.block_max_x3(ref, vh, g, strip_rows=64, workers=1)
    assert all(np.array_equal(a[k], b[k]) for k in a) and not np.array_equal(a["vv"], base["vv"])
    raw_v, raw_h = vv.copy(), vh.copy()
    raw_v[np.isnan(vv)] = rule_v3.NODATA_VALUE
    raw_h[np.isnan(vh)] = rule_v3.NODATA_VALUE
    c = xcfar.block_max_x3(raw_v, raw_h, g, strip_rows=64, workers=1)
    assert all(np.array_equal(c[k], base[k]) for k in base)
    # a 64 x 64 px no-data square in VH only (block rows 6..9, columns 4..7): its inner blocks have no
    # valid pooled pixel (J reaches one pixel into the square), in every statistic, VV ablation included
    vh2 = vh.copy()
    vh2[96:160, 64:128] = np.nan
    vv2 = vv.copy()
    vv2[96:160, 64:128] = np.nan
    d1 = xcfar.block_max_x3(vv, vh2, g, strip_rows=64, workers=1)
    d2 = xcfar.block_max_x3(vv2, vh2, g, strip_rows=64, workers=1)
    assert all(np.array_equal(d1[k], d2[k]) for k in d1)
    for k in d1:
        assert (d1[k][7:9, 5:7] == -np.inf).all() and np.isfinite(base[k][7:9, 5:7]).all()


def test_floor_rule_validity_in_every_statistic():
    """Rule version 4.0, section 3 floor rule: a pixel with VV and VH both at or below -49.9 dB is invalid in
    every S-CFAR statistic (w_p, S3v, J_p, q, n_q, z, b(beta)), on raw planes as on prepared planes (NaN);
    a pixel with one channel at -50 dB stays valid. Under contingent C1, VV at or below -49.9 dB alone is
    invalid."""
    H, W = 192, 160
    vv, vh = _scene(H, W, seed=43)
    g = _geom(H, W, unit=32)
    base = xcfar.block_max_x3(vv, vh, g, strip_rows=64, workers=1)
    sq = (slice(96, 160), slice(64, 128))  # a 64 x 64 px square (block rows 6..9, columns 4..7)
    for fv, fh in ((-50.0, -50.0), (-49.9, -49.98), (-62.5, -49.9)):
        rv, rh = vv.copy(), vh.copy()
        rv[sq] = fv
        rh[sq] = fh
        nv, nh = vv.copy(), vh.copy()
        nv[sq] = np.nan
        nh[sq] = np.nan
        a = xcfar.block_max_x3(rv, rh, g, strip_rows=64, workers=1)
        b = xcfar.block_max_x3(nv, nh, g, strip_rows=64, workers=1)
        assert all(np.array_equal(a[k], b[k]) for k in a), (fv, fh)
        for k in a:
            assert (a[k][7:9, 5:7] == -np.inf).all() and np.isfinite(base[k][7:9, 5:7]).all()
    valid = xcfar._validity(np.array([-50.0, -50.0, -18.0, -49.85, -49.9], np.float32),
                            np.array([-50.0, -25.0, -50.0, -49.85, -49.9], np.float32))
    assert valid.tolist() == [False, True, True, True, False]
    # one channel at the floor: valid, the VV ablation sees the clipped -50 dB value, so it differs from NaN
    rv = vv.copy()
    rv[sq] = -50.0
    one = xcfar.block_max_x3(rv, vh, g, strip_rows=64, workers=1)
    assert np.isfinite(one["vh"][7:9, 5:7]).all()
    # contingent C1: VV at or below -49.9 dB is invalid whatever VH
    c1 = xcfar.block_max_x3(rv, None, g, ("max", "vv"), strip_rows=64, workers=1)
    nv = vv.copy()
    nv[sq] = np.nan
    c1n = xcfar.block_max_x3(nv, None, g, ("max", "vv"), strip_rows=64, workers=1)
    assert all(np.array_equal(c1[k], c1n[k]) for k in c1) and (c1["vv"][7:9, 5:7] == -np.inf).all()
    assert xcfar._validity(np.array([-49.9, -49.85], np.float32), None).tolist() == [False, True]


def test_c1_vv_only_and_statistic_combination():
    """z = max(z_VV, z_VH) and the block maximum commutes with it; "vv" and "vh" are single bands;
    under contingent C1 (vh None) "max" = "vv", "db" uses VV only and "vh" is refused."""
    H, W = 128, 192
    vv, vh = _scene(H, W, seed=51)
    g = _geom(H, W, unit=64)
    b = xcfar.block_max_x3(vv, vh, g, strip_rows=48, workers=2)
    assert list(b) == list(rule_v3.CFAR_STATISTICS)
    assert np.array_equal(b["max"], np.maximum(b["vv"], b["vh"]))
    z = xcfar.z_planes(*[np.pad(p, ((0, g.Hp - H), (0, g.Wp - W)), constant_values=np.nan) for p in (vv, vh)],
                       np.pad(np.isfinite(vv), ((0, g.Hp - H), (0, g.Wp - W))), ("vv", "vh"))
    _assert_strip_equals_full(b["vv"], cfar.block_max(z["vv"], 8))
    _assert_strip_equals_full(b["vh"], cfar.block_max(z["vh"], 8))
    c1 = xcfar.block_max_x3(vv, None, g, ("max", "vv", "db"), strip_rows=48, workers=2)
    assert np.array_equal(c1["max"], c1["vv"])
    assert np.array_equal(c1["vv"], b["vv"])  # validity is joint here (same NaN pattern), so VV is unchanged
    only_vv_db = xcfar.block_max_x3_full(vv, None, g, ("db",))["db"]
    _assert_strip_equals_full(c1["db"], only_vv_db)
    with pytest.raises(ValueError):
        xcfar.block_max_x3(vv, None, g, ("vh",))
    with pytest.raises(ValueError):
        xcfar.z_planes(vv, None, np.isfinite(vv), ("max", "vh"))
    # extra no-data in VH only: with both bands it removes pixels from every statistic (joint validity,
    # blocks rows 1..2 x columns 7..8 lose every pooled pixel), under C1 VV alone decides
    vh_holes = vh.copy()
    vh_holes[10:60, 100:150] = np.nan
    with_vh = xcfar.block_max_x3(vv, vh_holes, g, ("vv",), 48, workers=1)["vv"]
    assert (with_vh[1:3, 7:9] == -np.inf).all() and np.isfinite(c1["vv"][1:3, 7:9]).all()


def test_argument_checks():
    H, W = 64, 96
    vv, vh = _scene(H, W, seed=61, wedge=False, hole=False, speckles=0)
    g = _geom(H, W, unit=32)
    for bad in ({"strip_rows": 24}, {"strip_rows": 0}, {"halo": 30}, {"halo": 33}, {"workers": 0}):
        with pytest.raises(ValueError):
            xcfar.block_max_x3(vv, vh, g, **bad)
    for stats in ((), ("max", "max"), ("p2",), ("max", "VV")):
        with pytest.raises(ValueError):
            xcfar.block_max_x3(vv, vh, g, stats)
    with pytest.raises(ValueError):
        xcfar.block_max_x3(vv[:-1], vh, g)
    with pytest.raises(ValueError):
        xcfar.block_max_x3(vv, vh[:, :-2], g)
    with pytest.raises(ValueError):
        xcfar.pooled_plane(vv[:-1], np.isfinite(vv[:-1]))
    with pytest.raises(ValueError):
        xcfar.pooled_plane(vv, np.isfinite(vv), "log")
    with pytest.raises(ValueError):
        xcfar.pooled_plane(vv, np.isfinite(vv[:, :-2]))
    P, q = xcfar.pooled_plane(vv, np.isfinite(vv))
    with pytest.raises(ValueError):
        xcfar.masked_ring_z(np.where(q, np.nan, P), np.ones_like(q))  # P must be finite where q
    with pytest.raises(ValueError):
        xcfar.masked_ring_z(P, q, outer=16)
    with pytest.raises(ValueError):
        xcfar.masked_ring_z(P, q, min_valid=0)
    assert xcfar.block_max_x3(vv, vh, g, "max", workers=1).keys() == {"max"}  # a single name is accepted


# ------------------------------------------------------------------ large valid values (section 3 has no upper clip)


def _db_of_power_mean(values_db) -> float:
    """10 log10 of the mean of 10^(v / 10), exactly for any finite values (largest value factored out)."""
    v = np.asarray(values_db, dtype=np.float64)
    m = v.max()
    return float(m + 10.0 * np.log10(np.mean(10.0 ** ((v - m) / 10.0))))


def test_box3_sums_every_output_directly():
    """The step 1 box sum has no running sum: with a 1e30 power value among 1e-5 values every output equals
    its explicit nine-term sum to float64 rounding. cv2.boxFilter (OpenCV 4.13, section 15) keeps a running
    column sum and loses up to two thirds of the later sums in the same columns, which this check detects."""
    x = np.full((12, 10), 1e-5, dtype=np.float32)
    x[3, 4] = 1e30
    xp = np.pad(x.astype(np.float64), 1, mode="reflect")  # numpy "reflect" = BORDER_REFLECT_101
    ref = sum(xp[dy : dy + 12, dx : dx + 10] for dy in range(3) for dx in range(3))
    got = xcfar._box3(x)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, ref, rtol=1e-15, atol=0)
    running = cv2.boxFilter(x, cv2.CV_64F, (3, 3), normalize=False, borderType=cv2.BORDER_REFLECT_101)
    assert np.max(np.abs(running - ref) / ref) > 0.5  # the residue the direct sums avoid
    y = np.zeros((4, 6), dtype=np.float32)  # the row sums are float64: 1e8 + 1 + 1 is not rounded to 1e8
    y[:, 0], y[:, 1:3] = 1e8, 1.0
    assert xcfar._box3(y)[1, 1] == 3.0 * (1e8 + 2.0)


@pytest.mark.s15(12)
@pytest.mark.parametrize("bright_db, sea_vv", [(60.0, -45.0), (400.0, -20.0), (xcfar.MAX_VALID_DB, -20.0)])
def test_s15_12_valid_bright_pixels_up_to_the_float16_maximum(bright_db, sea_vv, monkeypatch):
    """A valid pixel may hold any value up to the largest float16 value (65,504 dB): section 3 clips only below
    -50 dB. One bright pixel D in a flat valid sea S (VH: D - 5 in max(S - 5, -50)): its four pooled pixels hold
    P = 10 log10((10^(D / 10) + 8 * 10^(S / 10)) / 9) (hand value, exact for any D), every other pooled pixel
    keeps the sea value (no rounding residue of the bright value reaches it), z at the bright pixel is
    (P - S) / 0.1 (flat ring, sigma floor) and the dB-domain z is ((D + 8 S) / 9 - S) / 0.1. 60 dB (w = 1e6,
    the largest value of the float32 power path) takes that path; 400 dB (w = 1e40, beyond float32) and
    65,504 dB (beyond float64) take the exact log-domain path (counted). The whole z plane equals the plain
    numpy float64 reference where that reference is finite (D <= 400); strips of 16 and 96 rows equal the full
    computation (1e-4 where |z| < 1,024; the bright block of the log-domain cases lies above 1,024 and is
    compared relatively, 1e-6 |z|); the cell scores are finite. An invalid pixel holding 1e30 dB is ignored."""
    calls = []
    log_mean = xcfar._log_mean_db
    monkeypatch.setattr(xcfar, "_log_mean_db", lambda *a: calls.append(1) or log_mean(*a))
    exact_path = bright_db > xcfar._DIRECT_POWER_MAX_DB
    H, W = 192, 160
    S_vv, S_vh = sea_vv, max(sea_vv - 5.0, rule_v3.DB_CLIP_FLOOR)
    vv = np.full((H, W), S_vv, dtype=np.float32)
    vh = np.full((H, W), S_vh, dtype=np.float32)
    y, x = 21, 77
    vv[y, x], vh[y, x] = bright_db, bright_db - 5.0
    vv[150, 20] = vh[150, 20] = np.nan  # one invalid pixel ...
    valid = np.isfinite(vv)
    vv_junk = vv.copy()
    vv_junk[150, 20] = 1e30  # ... whose value is ignored whatever it is
    g = _geom(H, W, unit=32)
    reach = np.zeros((H // 2, W // 2), dtype=bool)
    reach[10:12, 38:40] = True  # pooled pixels with a pixel whose 3 x 3 window holds the bright pixel
    for d, S in ((vv, S_vv), (vh, S_vh)):
        P, q = xcfar.pooled_plane(d, valid, "linear")
        D = float(d[y, x])
        assert q.all() and np.isfinite(P).all()
        # float32 power path: P within 2.4e-6 dB of the exact value (xcfar module docstring); log-domain exact
        p_tol = 1e-9 if exact_path else 5e-6
        assert np.max(np.abs(P[reach] - _db_of_power_mean([D] + [S] * 8))) <= p_tol
        far = ~reach
        far[75, 10] = False  # the pooled pixel of the invalid pixel: J is the mean of its 8 valid neighbours (S)
        assert np.max(np.abs(P[far] - S)) <= 5e-6
        Pdb, _ = xcfar.pooled_plane(d, valid, "db")
        assert Pdb[10, 38] == pytest.approx((D + 8.0 * S) / 9.0, rel=1e-12)
    assert bool(calls) == exact_path
    z = xcfar.z_planes(vv, vh, valid)
    zj = xcfar.z_planes(vv_junk, vh, valid)
    assert all(np.array_equal(z[k], zj[k]) for k in z)
    z_t = (_db_of_power_mean([bright_db] + [S_vv] * 8) - S_vv) / 0.1
    assert z["vv"][10, 38] == pytest.approx(z_t, rel=REL64, abs=ABS64)
    assert z["max"][10, 38] == pytest.approx(z_t, rel=REL64, abs=ABS64)
    assert z["db"][10, 38] == pytest.approx(((bright_db + 8.0 * S_vv) / 9.0 - S_vv) / 0.1, rel=REL64)
    assert (z_t > Z_ABS_LIMIT) == exact_path
    assert all(np.isfinite(v).all() for v in z.values())  # every pooled pixel valid with a full ring
    if bright_db <= 400.0:  # the float64 reference forms 10^(D / 10) directly (overflows near 3,083 dB)
        lin = _ref_z(vv, vh, valid, "linear")
        db = _ref_z(vv, vh, valid, "db")
        _close64(z["vv"], lin[0])
        _close64(z["vh"], lin[1])
        _close64(z["max"], np.maximum(*lin))
        _close64(z["db"], np.maximum(*db))
    full = xcfar.block_max_x3_full(vv, vh, g)
    assert full["max"][y // 16, x // 16] == pytest.approx(z_t, rel=REL64, abs=ABS64)
    for strip_rows in (16, 96):
        st = xcfar.block_max_x3(vv, vh, g, strip_rows=strip_rows, workers=2)
        for k in rule_v3.CFAR_STATISTICS:
            zmax = _assert_strip_equals_full(st[k], full[k], all_below_limit=False)
            if exact_path and k != "db":  # dB-domain z of the bright pixel: 467 at 400 dB
                assert zmax > Z_ABS_LIMIT
    N = _nodata_blocks(vv, g)
    res = xcfar.cfar_cells(full, np.zeros_like(N), N, g)
    assert res.scores["CFAR"][y // 32, x // 32] == full["max"][y // 16, x // 16]
    assert all(np.isfinite(s).all() for s in res.scores.values())


def test_log_domain_path_equals_the_float32_power_path(monkeypatch):
    """The exact log-domain form of step 1 and the float32 power form agree on an ordinary scene with no-data
    wedges (forced through the log-domain path by lowering the switch value), and the log-domain form equals
    the plain numpy float64 reference more closely still; strips equal the full computation on that path."""
    vv, vh = _scene(128, 192, seed=17)
    valid = np.isfinite(vv)
    z_fast = xcfar.z_planes(vv, vh, valid)
    g = _geom(128, 192, unit=64)
    full_fast = xcfar.block_max_x3_full(vv, vh, g)
    monkeypatch.setattr(xcfar, "_DIRECT_POWER_MAX_DB", -np.inf)
    z_log = xcfar.z_planes(vv, vh, valid)
    lin = _ref_z(vv, vh, valid, "linear")
    for k in ("max", "vv", "vh"):
        fin = np.isfinite(z_fast[k])
        assert np.array_equal(np.isfinite(z_log[k]), fin) and 0.3 < fin.mean() < 1.0
        _close64(z_log[k][fin], z_fast[k][fin])
    _close64(z_log["vv"][np.isfinite(lin[0])], lin[0][np.isfinite(lin[0])], atol=1e-6)
    _close64(z_log["vh"][np.isfinite(lin[1])], lin[1][np.isfinite(lin[1])], atol=1e-6)
    assert np.array_equal(z_log["db"], z_fast["db"])  # the dB domain has a single path
    full = xcfar.block_max_x3_full(vv, vh, g)
    for k in rule_v3.CFAR_STATISTICS:
        _assert_strip_equals_full(full[k], full_fast[k])
        _assert_strip_equals_full(xcfar.block_max_x3(vv, vh, g, strip_rows=48, workers=2)[k], full[k])


def test_values_above_the_float16_maximum_and_non_finite_valid_values_are_refused():
    """A valid value above 65,504 dB (possible only in float32 planes) or a non-finite value at a pixel marked
    valid raises ValueError naming the cause and the bound, in every statistic and on every path (strips,
    whole arrays, pooled plane); values at invalid pixels never do. masked_ring_z refuses |P| above the bound."""
    assert xcfar.MAX_VALID_DB == 65504.0 == float(np.finfo(np.float16).max)
    H, W = 64, 96
    vv, vh = _scene(H, W, seed=63, wedge=False, hole=False, speckles=0)
    g = _geom(H, W, unit=32)
    big = vv.copy()
    big[20, 30] = np.float32(1e5)
    for stats in ("max", "vv", "db"):
        with pytest.raises(ValueError, match=r"VV holds 100000 dB.*65504"):
            xcfar.block_max_x3(big, vh, g, stats, workers=1)
        with pytest.raises(ValueError, match="65504"):
            xcfar.block_max_x3_full(big, vh, g, stats)
    with pytest.raises(ValueError, match=r"VH holds 100000 dB"):
        xcfar.z_planes(vv, big, np.isfinite(vv), ("vh",))
    edge = vv.copy()
    edge[20, 30] = np.float32(xcfar.MAX_VALID_DB)  # the bound itself is accepted
    assert np.isfinite(xcfar.block_max_x3(edge, vh, g, workers=1)["max"]).any()
    for domain in xcfar.DOMAINS:
        with pytest.raises(ValueError, match="65504"):
            xcfar.pooled_plane(big, np.isfinite(big), domain)
        bad = vv.copy()
        bad[5, 5] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            xcfar.pooled_plane(bad, np.ones_like(bad, dtype=bool), domain)
        bad[5, 5] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            xcfar.pooled_plane(bad, np.ones_like(bad, dtype=bool), domain)
    junk = vv.copy()  # invalid pixels: any value is ignored
    valid = np.ones((H, W), dtype=bool)
    valid[10:14, 10:14] = False
    junk[10:12, 10:14], junk[12:14, 10:14] = np.inf, np.float32(3e38)
    clean = np.where(valid, vv, np.nan).astype(np.float32)
    for domain in xcfar.DOMAINS:
        P1, q1 = xcfar.pooled_plane(junk, valid, domain)
        P2, q2 = xcfar.pooled_plane(clean, valid, domain)
        assert np.array_equal(q1, q2) and np.array_equal(P1, P2, equal_nan=True)
    P, q = xcfar.pooled_plane(vv, np.isfinite(vv))
    P[3, 3] = 7e4
    with pytest.raises(ValueError, match="65504"):
        xcfar.masked_ring_z(P, q)


# ------------------------------------------------------------------ section 3: visible blocks, AK, no-sea


_HAND_MAP = (  # 8 x 12 blocks = 2 x 3 cells of 4 x 4 blocks (unit 64 px)
    "LLLL....b..N",
    "LLLL....b..N",
    "LLLL....b..N",
    "LLLL....b..N",
    "............",
    "bbbbbbbb....",
    "....bbbb....",
    "............",
)


def _hand_grid():
    L = np.array([[ch == "L" for ch in row] for row in _HAND_MAP])
    N = np.array([[ch == "N" for ch in row] for row in _HAND_MAP])
    blind = np.array([[ch == "b" for ch in row] for row in _HAND_MAP])
    b = np.ones(L.shape, dtype=np.float32)
    b[L] = 20.0  # land has valid pixels, so a finite block maximum; it is in E
    b[N | blind] = -np.inf
    b[0, 4] = 99.0  # in E (next to land): ignored
    b[2, 6] = 7.25  # the maximum of the visible blocks of cell (1, 2)
    b[2, 10] = 30.0  # in E (next to no-data)
    b[4, 0] = 40.0  # in E
    b[7, 1] = 3.5  # the maximum of the visible blocks of cell (2, 1)
    b[4, 11] = 50.0  # in E
    b[7, 8] = 2.0  # the maximum of the visible blocks of cell (2, 3)
    b[5, 9] = 1.5
    return L, N, b


@pytest.mark.s15(12)
def test_s15_12_visible_blocks_and_ak_flags_hand_grid():
    """Section 3 on a hand grid. E = land rows 0..4 x columns 0..4 plus no-data rows 0..4 x columns
    10..11 (3 x 3 dilation). Cells: (1, 1) land, no-sea, -inf; (1, 2) n_sea 16, n_vis 12, score 7.25
    (the 99 in E is ignored); (1, 3) n_sea 12, four blind blocks outside E leave n_vis 4 < 6: AK (+inf;
    without the finite-maximum condition of AMENDMENT_2.md G1 it would see 8 >= 6 blocks); (2, 1)
    n_sea 16, n_vis 8 = n_sea / 2: not AK (strict rule), score 3.5; (2, 2) n_vis 7 < 8: AK; (2, 3)
    n_vis 14, score 2.0."""
    L, N, b = _hand_grid()
    g = _geom(128, 192, unit=64)
    res = xcfar.cfar_cells({"max": b, "db": b - 0.5}, L, N, g)
    assert isinstance(res, CfarResult)
    E = np.zeros_like(L)
    E[0:5, 0:5] = True
    E[0:5, 10:12] = True
    assert np.array_equal(res.E, E)
    assert np.array_equal(res.visible, ~E & np.isfinite(b))
    assert res.n_sea.tolist() == [[0, 16, 12], [16, 16, 16]]
    assert res.n_vis.tolist() == [[0, 12, 4], [8, 7, 14]]
    assert res.ak.tolist() == [[False, False, True], [False, True, False]]
    assert res.no_sea.tolist() == [[True, False, False], [False, False, False]]
    inf = np.inf
    assert res.scores["CFAR"].tolist() == [[-inf, 7.25, inf], [3.5, inf, 2.0]]
    assert res.scores["CFAR_DB"].tolist() == [[-inf, 6.75, inf], [3.0, inf, 1.5]]
    assert set(res.scores) == {"CFAR", "CFAR_DB"} and set(res.bmax) == {"max", "db"}
    # the version 2.0 visibility (blocks not in E) would make cell (1, 3) scorable
    v2 = seamask.cell_classes(L, N, g.grid())
    assert v2["n_vis"][0, 2] == 8 and not v2["ak"][0, 2]


@pytest.mark.s15(12)
def test_s15_12_blind_block_outside_e_from_validity_alone():
    """AMENDMENT_2.md G1 built from validity: valid pixel columns 56..87 only (no-data on both sides).
    Block columns 3 and 5 hold 8 valid columns each (128 valid pixels: not N) and column 4 is fully
    valid, so only column 4 is outside E. Its pooled pixels (columns 32..39) see between 17 x 14 + 31 =
    269 and 14 x 14 + 4 x 31 = 320 < 336 valid ring cells (18 valid pooled columns 27..44), so its block
    maxima are -inf: not visible. Cells of
    block columns 4..7 have n_sea 8 and n_vis 0: AK. With the version 2.0 visibility they would see
    4 = n_sea / 2 blocks, stay scorable and score -inf (skipped at every finite threshold)."""
    H, W = 128, 192
    vv = np.full((H, W), np.nan, dtype=np.float32)
    rng = np.random.default_rng(71)
    vv[:, 56:88] = (-20.0 + rng.normal(0.0, 1.0, (H, 32))).astype(np.float32)
    vh = vv - 8.0
    g = _geom(H, W, unit=64)
    b = xcfar.block_max_x3(vv, vh, g, strip_rows=32, workers=2)
    N = _nodata_blocks(vv, g)
    assert N[:, [0, 1, 2, 6, 7, 8, 9, 10, 11]].all() and not N[:, 3:6].any()
    for k in rule_v3.CFAR_STATISTICS:
        assert (b[k][:, 4] == -np.inf).all() and np.isfinite(b[k][:, [3, 5]]).all()
    P, q = xcfar.pooled_plane(vv, np.isfinite(vv))
    _, n_q = _ref_ring(P, q)
    assert q[:, 27:45].all() and not q[:, :27].any() and not q[:, 45:].any()
    assert n_q[:, 32:40].min() == 17 * 14 + 31 == 269 and n_q[:, 32:40].max() == 14 * 14 + 4 * 31 == 320
    res = xcfar.cfar_cells(b, np.zeros_like(N), N, g)
    assert res.n_sea.tolist() == [[4, 8, 0], [4, 8, 0]] and (res.n_vis == 0).all()
    assert res.ak.tolist() == [[True, True, False]] * 2
    assert res.no_sea.tolist() == [[False, False, True]] * 2
    for s in res.scores.values():
        assert s.tolist() == [[np.inf, np.inf, -np.inf]] * 2
    v2 = seamask.cell_classes(np.zeros_like(N), N, g.grid())
    assert v2["n_vis"][0, 1] == 4 and not v2["ak"][0, 1]
    assert cfar.cell_scores(b["max"], v2["E"], g.grid(), None, v2["ak"])[0, 1] == -np.inf


def test_ak_and_scores_by_brute_force_and_cell_size_ablation():
    """Visible blocks, n_sea, n_vis, AK, no-sea and scores against a direct loop over cells, for the
    unit cell and for smaller cells (section 11 cell-size ablation; AK rules per cell)."""
    H, W = 320, 320
    vv, vh = _scene(H, W, seed=81, speckles=200)
    vv[:, 150:182] = np.nan  # a narrow no-data stripe
    vh[:, 150:182] = np.nan
    g = _geom(H, W, unit=160)
    b = xcfar.block_max_x3(vv, vh, g, strip_rows=64, workers=2)
    N = _nodata_blocks(vv, g)
    L = np.zeros_like(N)
    L[12:20, 0:6] = True
    E = np.zeros_like(N)
    for i, j in zip(*np.nonzero(L | N)):  # 3 x 3 dilation by hand
        E[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2] = True
    for cell in (None, 80, 32, 16):
        res = xcfar.cfar_cells(b, L, N, g, cell)
        assert np.array_equal(res.E, E)
        f = (cell or g.unit) // g.block
        nr, nc = g.block_rows // f, g.block_cols // f
        assert res.ak.shape == (nr, nc)
        for r in range(nr):
            for c in range(nc):
                sl = (slice(r * f, (r + 1) * f), slice(c * f, (c + 1) * f))
                sea = ~(L | N)[sl]
                vis = sea & ~E[sl] & np.isfinite(b["max"][sl])
                n_sea, n_vis = int(sea.sum()), int(vis.sum())
                ak = n_sea > 0 and n_vis < n_sea / 2
                assert (res.n_sea[r, c], res.n_vis[r, c], res.ak[r, c], res.no_sea[r, c]) == (n_sea, n_vis, ak, n_sea == 0)
                for k, key in rule_v3.CFAR_SCREEN_OF_STATISTIC.items():
                    expect = np.inf if ak else (b[k][sl][vis].max() if n_vis else -np.inf)
                    assert res.scores[key][r, c] == np.float64(expect)
        assert res.ak.any() and (~res.ak & ~res.no_sea).any()
        for key in res.scores:  # the AK cells are the same for row 9 and every ablation
            assert np.array_equal(np.isposinf(res.scores[key]), res.ak)
            assert np.array_equal(np.isneginf(res.scores[key]), res.no_sea)


def test_degenerate_scenes():
    """All pixels invalid: every block maximum -inf, every cell no-sea, no AK. All land: no-sea cells.
    No land and no no-data: E empty, every finite block visible, cell score = maximum block maximum.
    A single valid 2 x 2 pixel group: z = -inf everywhere (n_q far below 336)."""
    H, W = 128, 128
    g = _geom(H, W, unit=64)
    nan = np.full((H, W), np.nan, dtype=np.float32)
    b = xcfar.block_max_x3(nan, nan, g, strip_rows=32, workers=1)
    assert all((v == -np.inf).all() for v in b.values())
    N = _nodata_blocks(nan, g)
    res = xcfar.cfar_cells(b, np.zeros_like(N), N, g)
    assert N.all() and res.no_sea.all() and not res.ak.any() and res.E.all() and not res.visible.any()
    assert all((s == -np.inf).all() for s in res.scores.values())
    vv, vh = _scene(H, W, seed=91, wedge=False, hole=False, speckles=0)
    b = xcfar.block_max_x3(vv, vh, g, strip_rows=32, workers=1)
    N = _nodata_blocks(vv, g)
    assert not N.any() and all(np.isfinite(v).all() for v in b.values())
    land = xcfar.cfar_cells(b, np.ones_like(N), N, g)
    assert land.no_sea.all() and (land.scores["CFAR"] == -np.inf).all()
    sea = xcfar.cfar_cells(b, np.zeros_like(N), N, g)
    assert not sea.E.any() and sea.visible.all() and (sea.n_vis == sea.n_sea).all() and (sea.n_sea == 16).all()
    np.testing.assert_array_equal(sea.scores["CFAR"], b["max"].reshape(2, 4, 2, 4).max(axis=(1, 3)))
    one = nan.copy()
    one[60:62, 60:62] = -20.0
    b1 = xcfar.block_max_x3(one, one.copy(), g, strip_rows=32, workers=1)
    assert all((v == -np.inf).all() for v in b1.values())


def test_cfar_cells_refuses_inconsistent_inputs():
    L, N, b = _hand_grid()
    g = _geom(128, 192, unit=64)
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"vv": b}, L, N, g)  # no primary statistic
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"max": b, "p2": b}, L, N, g)
    other = b.copy()
    other[7, 7] = -np.inf  # finite in "max", -inf in "vv"
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"max": b, "vv": other}, L, N, g)
    for bad_value in (np.nan, np.inf):
        bad = b.copy()
        bad[6, 9] = bad_value
        with pytest.raises(ValueError):
            xcfar.cfar_cells({"max": bad}, L, N, g)
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"max": b[:, :-1]}, L, N, g)
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"max": b}, L[:-1], N, g)
    with pytest.raises(ValueError):
        xcfar.cfar_cells({"max": b}, L, N, g, cell=40)  # not a multiple of the 16 px block


def test_cfar_result_types():
    """dtypes and shapes of xview3_dev/INTERFACES.md section 3 (CfarResult)."""
    H, W = 192, 256
    vv, vh = _scene(H, W, seed=101)
    g = _geom(H, W, unit=64)
    b = xcfar.block_max_x3(vv, vh, g, strip_rows=64, workers=2)
    N = _nodata_blocks(vv, g)
    res = xcfar.cfar_cells(b, np.zeros_like(N), N, g)
    shape_b, shape_c = (g.block_rows, g.block_cols), (g.R, g.C)
    assert all(v.dtype == np.float32 and v.shape == shape_b for v in res.bmax.values())
    assert res.E.dtype == bool and res.visible.dtype == bool and res.E.shape == res.visible.shape == shape_b
    assert res.n_sea.dtype == np.int64 and res.n_vis.dtype == np.int64 and res.n_sea.shape == shape_c
    assert res.ak.dtype == bool and res.no_sea.dtype == bool and res.ak.shape == shape_c
    assert set(res.scores) == {"CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB"}
    assert all(s.dtype == np.float64 and s.shape == shape_c for s in res.scores.values())


# ------------------------------------------------------------------ AK handling through calibration (test (6) analog)


def _synthetic_units(n_scenes: int = 12, seed: int = 111):
    """Units of small synthetic scenes scored by the xView3 S-CFAR: 5 x 5 cells of 64 px, a no-data
    wedge and a narrow valid stripe between no-data regions (blind blocks), land blocks, rule A groups,
    ships planted as bright 2 x 2 targets (n_u from the planted positions, AK and no-sea cells included)."""
    rng = np.random.default_rng(seed)
    H = W = 320
    g = _geom(H, W, unit=64)
    rows = {"scene": [], "score": [], "group": [], "n": [], "ak": [], "no_sea": []}
    ablation_ak = []
    for k in range(n_scenes):
        vv, vh = _scene(H, W, seed=seed + k, speckles=50)
        c0 = int(rng.integers(150, 230))
        for p in (vv, vh):
            p[:, c0 - 40 : c0 - 8] = np.nan  # no-data, a 32 px valid stripe, no-data
            p[:, c0 + 24 : c0 + 64] = np.nan
        n_ships = np.zeros((g.R, g.C), dtype=np.int64)
        for _ in range(int(rng.integers(6, 14))):
            y, x = int(rng.integers(2, H - 4)), int(rng.integers(2, W - 4))
            if np.isfinite(vv[y, x]):
                vv[y : y + 2, x : x + 2] = vv[y : y + 2, x : x + 2] + rng.uniform(4.0, 20.0)
                vh[y : y + 2, x : x + 2] = vh[y : y + 2, x : x + 2] + rng.uniform(2.0, 16.0)
            n_ships[y // 64, x // 64] += 1
        N = _nodata_blocks(vv, g)
        L = np.zeros_like(N)
        if k % 3 == 0:
            L[:, :4] = True  # a full column of land cells (no-sea)
        elif k % 3 == 1:
            L[14:, 10:16] = True
        res = xcfar.cfar_cells(xcfar.block_max_x3(vv, vh, g, strip_rows=96, workers=2), L, N, g)
        unit = (~N).reshape(g.R, 4, g.C, 4).any(axis=(1, 3))
        group = seamask.coastal(seamask.land_fraction(L, g.grid()))
        rows["scene"].append(np.full(unit.sum(), k + 1))
        rows["score"].append(res.scores["CFAR"][unit])
        rows["group"].append(group[unit])
        rows["n"].append(n_ships[unit])
        rows["ak"].append(res.ak[unit])
        rows["no_sea"].append(res.no_sea[unit])
        ablation_ak.append(all(np.array_equal(np.isposinf(s), res.ak) for s in res.scores.values()))
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    return cal.Units(cat["scene"], cat["score"], cat["group"], cat["n"]), cat, all(ablation_ak)


@pytest.mark.s15(6, 12)
def test_s15_12_ak_and_no_sea_handling_through_calibration():
    """Version 3.0 analog of test (6) on xView3 S-CFAR output: AK units (+inf) are kept at every
    threshold and never enter calibration (thresholds equal those of the scorable units alone, CRC and
    LTT, marginal and group-wise, every alpha); no-sea units score -inf and are skipped at every finite
    threshold; the SMR with AK units included is <= the SMR over scorable units; AK flags are the same
    for every S-CFAR statistic."""
    u, cat, same_ak = _synthetic_units()
    assert same_ak
    ak = u.ak
    assert np.array_equal(ak, cat["ak"]) and np.array_equal(np.isneginf(u.score), cat["no_sea"])
    assert ak.sum() >= 10 and cat["no_sea"].sum() >= 10 and (u.n_ships[ak] > 0).any()
    assert (u.n_ships[~ak & ~cat["no_sea"]] > 0).sum() >= 40
    assert np.array_equal(u.n_scorable, np.where(ak, 0, u.n_ships))
    sub = np.nonzero(~ak)[0]
    u_sub = cal.Units(u.scene[sub], u.score[sub], u.group[sub], u.n_ships[sub])
    idx = np.arange(u.n)
    for gw in (False, True):
        for a in rule_v3.ALPHAS:
            for method in ("crc", "ltt"):
                thr = cal.calibrate(u, idx, a, GRID, gw, method)
                ref = cal.calibrate(u_sub, np.arange(u_sub.n), a, GRID, gw, method)
                for grp in (cal.OPEN, cal.COASTAL):
                    assert thr[grp].t == ref[grp].t and thr[grp].n == ref[grp].n
            sidx, missed = cal.ship_missed(u, idx, thr)
            s = evaluate.summarise(u, idx, cal.keep_units(u, idx, thr), sidx, missed)
            assert s["smr_all"] <= s["smr"] + 1e-12 and s["n_ak"] == int(ak.sum())
            assert not missed[ak[u.ship_unit[sidx]]].any()
    for t in (float(GRID[1]), 0.0, float(GRID[-1])):  # the lowest finite, a middle and the top grid value
        thr = {grp: cal.Threshold(t, 0, 0.05, "crc", True, 0, 0, 0) for grp in (cal.OPEN, cal.COASTAL)}
        keep = cal.keep_units(u, idx, thr)
        assert keep[ak].all() and not keep[cat["no_sea"]].any()
    top = {grp: cal.Threshold(float(GRID[-1]), 0, 0.05, "crc", True, 0, 0, 0) for grp in (cal.OPEN, cal.COASTAL)}
    assert np.array_equal(cal.keep_units(u, idx, top), ak)


# ------------------------------------------------------------------ row 7


def test_nominal_keep_row7():
    """t_nom = Phi^{-1}(1 - Pfa) = 3.719, 4.753, 5.612 (rule text, 3 decimals); AK kept, no-sea skipped."""
    s = np.array([-np.inf, 3.7, 3.72, 4.75, 4.76, 5.6, 5.62, np.inf])
    assert xcfar.nominal_keep(s).tolist() == [False, False, False, False, True, True, True, True]  # Pfa 1e-6
    assert xcfar.nominal_keep(s, 1e-4).tolist() == [False, False, True, True, True, True, True, True]
    assert xcfar.nominal_keep(s, 1e-8).tolist() == [False] * 6 + [True, True]
    assert rule_v3.nominal_threshold(1e-6) == pytest.approx(4.753, abs=5e-4)
    with pytest.raises(ValueError):
        xcfar.nominal_keep(s, 1e-5)
    with pytest.raises(ValueError):
        xcfar.nominal_keep(np.array([1.0, np.nan]))
