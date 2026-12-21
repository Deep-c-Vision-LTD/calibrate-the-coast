"""CFAR: the frozen S-CFAR-P2 statistic (strip equality, brute-force reference, peak preservation,
documented approximation of the version 1.0 statistic), the version 1.0 statistic, threshold
formulas and false-alarm rates on synthetic clutter."""

import numpy as np
import pytest
from scipy import stats

from sarscreen import cfar, rule, seamask, synthetic


def _scene_u8(shape, seed):
    rng = np.random.default_rng(seed)
    I = synthetic.k_intensity(shape, 4.0, 5.0, 1.0, rng)
    I[100:110, 200:230] += 60.0  # an extended target
    I[3000:3004, 3000:3004] += 200.0  # a point target
    return synthetic.to_uint8(I, -12.0, 22.0)


def test_frozen_constants():
    # S-CFAR-P2 [A1]: ring 31 / 17 pooled px = the smallest odd sizes not below 61 / 2 and 31 / 2
    odd_ceil = lambda v: int(np.ceil(v)) + (1 - int(np.ceil(v)) % 2)
    assert (rule.CFAR_POOL, rule.CFAR_P2_OUTER, rule.CFAR_P2_GUARD) == (2, 31, 17)
    assert (rule.CFAR_P2_OUTER, rule.CFAR_P2_GUARD) == (odd_ceil(rule.CFAR_V1_OUTER / 2), odd_ceil(rule.CFAR_V1_GUARD / 2))
    assert rule.CFAR_P2_N_RING == 672 and cfar.pooled_halo() == rule.CFAR_HALO == 32
    assert rule.CFAR_STRIP_ROWS == 1600 and rule.CFAR_WORKERS == 10 and rule.CFAR_STRIP_ROWS % 16 == 0
    # version 1.0 statistic, kept for the descriptive G1 form
    assert rule.CFAR_V1_N_RING == 2760 and rule.CFAR_N_RING == 2760  # version 1.0 alias
    assert cfar.two_param_radius() == 31 <= rule.CFAR_HALO
    assert [round(cfar.gaussian_threshold(p), 3) for p in rule.NOMINAL_PFAS] == [3.719, 4.753, 5.612]


@pytest.mark.s15(3)
def test_strip_processing_equals_whole_image_4000():
    """Version 1.0 statistic: strips with a 32-row halo equal the full computation (tol 1e-4)."""
    img = _scene_u8((rule.CFAR_STRIP_TEST_CROP, rule.CFAR_STRIP_TEST_CROP), 0)
    full = cfar.two_param_z(img)
    for strip_rows in (rule.CFAR_V1_STRIP_ROWS, 1000, 777):
        strips = cfar.two_param_z_strips(img, strip_rows=strip_rows, halo=rule.CFAR_HALO)
        assert np.max(np.abs(strips - full)) <= rule.CFAR_STRIP_TEST_TOL


@pytest.mark.s15(5)
def test_p2_strips_equal_whole_image_4000():
    """Rule v2.0 section 15 (5): S-CFAR-P2 strips of any multiple of 16 rows with a 32-row halo equal
    the full computation on a 4,000 x 4,000 crop (tolerance 1e-4; the integer ring sums make it exact)."""
    img = _scene_u8((rule.CFAR_STRIP_TEST_CROP, rule.CFAR_STRIP_TEST_CROP), 0)
    full = cfar.pooled_z(img)
    assert full.shape == (2000, 2000)
    for strip_rows in (rule.CFAR_STRIP_ROWS, 2000, 400, 16):
        strips = cfar.pooled_z_strips(img, strip_rows=strip_rows, halo=rule.CFAR_HALO)
        assert np.max(np.abs(strips - full)) <= rule.CFAR_STRIP_TEST_TOL
        assert np.array_equal(strips, full)


def _p2_reference(img: np.ndarray) -> np.ndarray:
    """Plain numpy S-CFAR-P2 (section 4 [A1]): numpy 'reflect' padding is BORDER_REFLECT_101."""
    x = np.pad(img.astype(np.int64), 1, mode="reflect")
    H, W = img.shape
    s3 = sum(x[dy : dy + H, dx : dx + W] for dy in range(3) for dx in range(3))
    J = s3 / 9.0
    P = J.reshape(H // 2, 2, W // 2, 2).max(axis=(1, 3))
    o, g = rule.CFAR_P2_OUTER, rule.CFAR_P2_GUARD
    pad = np.pad(P, o // 2, mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(pad, (o, o))
    ring = cfar.ring_mask(o, g)
    vals = win[:, :, ring]  # (H/2, W/2, 672)
    assert vals.shape[-1] == rule.CFAR_P2_N_RING
    mu = vals.mean(axis=-1)
    var = (vals**2).mean(axis=-1) - mu**2
    return (P - mu) / np.maximum(np.sqrt(np.maximum(var, 0.0)), rule.CFAR_SIGMA_FLOOR)


def test_p2_matches_plain_numpy_reference():
    img = _scene_u8((96, 160), 3)
    img[40:43, 60:63] = 255  # a bright point target
    np.testing.assert_allclose(cfar.pooled_z(img), _p2_reference(img), rtol=0, atol=1e-5)
    # the integer 3 x 3 box sum is exact
    assert np.array_equal(cfar.box3_sum(img).astype(np.int64),
                          sum(np.pad(img.astype(np.int64), 1, mode="reflect")[dy : dy + 96, dx : dx + 160]
                              for dy in range(3) for dx in range(3)))


def test_p2_pooling_preserves_every_peak():
    """Every local maximum of J survives the 2 x 2 block maximum: the maximum of P over a 16 px block
    (8 x 8 pooled px) equals the maximum of J over the block, so a point target's peak is unchanged."""
    img = _scene_u8((512, 768), 4)
    for (y, x) in ((101, 203), (300, 301), (2, 5), (510, 766)):  # odd and even positions, borders
        img[y, x] = 255
    J = cfar.box3_sum(img).astype(np.float64) / 9.0
    P = cfar.block_max(cfar.box3_sum(img), 2).astype(np.float64) / 9.0
    bJ = J.reshape(32, 16, 48, 16).max(axis=(1, 3))
    bP = P.reshape(32, 8, 48, 8).max(axis=(1, 3))
    assert np.array_equal(bJ, bP)
    assert P.max() == J.max()


def test_p2_approximates_v1_statistic_on_synthetic_scene():
    """Documented approximation: P2 changes only the ring statistics (computed on the pooled grid).
    On a synthetic scene its block maxima rank like the version 1.0 ones and separate ship-bearing
    from empty open-sea units as well (AMENDMENT_1.md section 6.3: open-sea AUC 0.9896 vs 0.9895)."""
    from scipy import stats as sst

    g = synthetic.TEST_GEOMETRY
    aucs = {"p2": [], "v1": []}
    rho = []
    for seed in (5, 6, 7):
        sc = synthetic.make_scene(g, seed=seed, coast=False, n_point=60, n_extended=12, range_gradient_db=4.0)
        n = synthetic_units_ships(sc, g)
        for stat in ("p2", "v1"):
            s = cfar.unit_max_scores(sc.vv, sc.vh, None, g, "max", strip_rows=400, statistic=stat)
            pos, neg = s[n > 0], s[n == 0]
            aucs[stat].append(np.mean(pos[:, None] > neg[None, :]))
        b2 = cfar.block_max_z(sc.vv, sc.vh, g, 400, pols=("max",))["max"]
        b1 = cfar.block_max_z(sc.vv, sc.vh, g, 400, pols=("max",), statistic="v1")["max"]
        rho.append(sst.spearmanr(b2.ravel(), b1.ravel())[0])
    assert min(rho) > 0.95
    assert np.mean(aucs["p2"]) > 0.95 and abs(np.mean(aucs["p2"]) - np.mean(aucs["v1"])) < 0.01


def synthetic_units_ships(sc, g):
    from sarscreen import lsssdd

    return lsssdd.ships_per_unit(sc.boxes, g)


def test_halo_smaller_than_radius_is_refused():
    img = _scene_u8((300, 300), 1)
    with pytest.raises(ValueError):
        cfar.apply_in_strips(cfar.two_param_z, img, 100, 20, radius=cfar.two_param_radius())
    for strip_rows, halo in ((160, 30), (160, 33), (100, 32)):  # halo too small, odd halo, strip not a multiple of 16
        with pytest.raises(ValueError):
            cfar.pooled_z_strips(_scene_u8((320, 320), 2), strip_rows, halo)


def test_unit_scores_match_brute_force_and_strip_size():
    g = synthetic.TEST_GEOMETRY
    sc = synthetic.make_scene(g, seed=3)
    lm = seamask.land_mask(seamask.block_means(sc.vv), seamask.block_means(sc.vh), "V1")
    E = seamask.exclusion_blocks(lm.L, lm.N)
    s1 = cfar.unit_max_scores(sc.vv, sc.vh, E, g, "max", strip_rows=400)
    s2 = cfar.unit_max_scores(sc.vv, sc.vh, E, g, "max", strip_rows=1600)
    z = np.maximum(cfar.pooled_z(sc.vv), cfar.pooled_z(sc.vh))  # S-CFAR-P2 on the pooled grid
    z = np.repeat(np.repeat(z, 2, axis=0), 2, axis=1)  # back to pixels (each pooled px covers 2 x 2 px)
    z[seamask.expand_blocks(E)] = -np.inf
    brute = z.reshape(g.n_rows, g.unit, g.n_cols, g.unit).max(axis=(1, 3))
    assert np.array_equal(s1, s2)
    np.testing.assert_allclose(s1, brute, rtol=0, atol=1e-5)
    assert np.isneginf(s1).sum() == np.all(seamask.expand_blocks(E).reshape(g.n_rows, g.unit, g.n_cols, g.unit), axis=(1, 3)).sum()
    # AK flags: +inf exactly on the flagged cells, everything else unchanged
    cls = seamask.cell_classes(lm.L, lm.N, g)
    s_ak = cfar.unit_max_scores(sc.vv, sc.vh, E, g, "max", strip_rows=400, ak=cls["ak"])
    assert np.array_equal(np.isposinf(s_ak), cls["ak"]) and np.array_equal(s_ak[~cls["ak"]], s1[~cls["ak"]])
    assert np.array_equal(np.isneginf(s_ak), cls["no_sea"])  # under the AK rule -inf means no sea
    # ablations and cell-size option
    sv = cfar.unit_max_scores(sc.vv, sc.vh, E, g, "vv", strip_rows=400)
    assert np.all(sv <= s1 + 1e-6)
    multi = cfar.unit_max_scores_multi(sc.vv, sc.vh, E, g, strip_rows=800, workers=3)
    assert np.array_equal(multi["max"], s1) and np.array_equal(multi["vv"], sv)
    assert np.array_equal(multi["vh"], cfar.unit_max_scores(sc.vv, sc.vh, E, g, "vh", strip_rows=400))
    f = g.unit // g.block
    cells = cfar.unit_max_scores(sc.vv, sc.vh, E, g, "max", strip_rows=400, cell=g.block)
    np.testing.assert_allclose(cells.reshape(g.n_rows, f, g.n_cols, f).max(axis=(1, 3)), s1)


def test_ca_factor_formulas():
    for n in (16, 100, 2760):
        for pfa in (1e-3, 1e-6):
            closed = n * (pfa ** (-1.0 / n) - 1.0)
            assert cfar.ca_threshold_factor(pfa, n, 1.0) == pytest.approx(closed, rel=1e-9)
    # known-mean limit
    assert cfar.ca_threshold_factor(1e-4, 10**7, 1.0) == pytest.approx(cfar.ca_threshold_factor_known_mean(1e-4), rel=1e-4)


@pytest.mark.parametrize("looks", [1.0, 4.0])
def test_ca_cfar_false_alarm_rate_matches_nominal(looks):
    rng = np.random.default_rng(10 + int(looks))
    outer, guard, pfa = 21, 7, 1e-3
    n_ref = outer**2 - guard**2
    T = cfar.ca_threshold_factor(pfa, n_ref, looks)
    rates = []
    for _ in range(3):
        I = synthetic.gamma_intensity((800, 800), looks, 1.0, rng)
        r = cfar.ca_cfar_ratio(I, outer, guard)
        rates.append(np.mean(r[outer:-outer, outer:-outer] > T))
    assert 0.8 <= np.mean(rates) / pfa <= 1.25


def test_os_pfa_formula_against_monte_carlo():
    rng = np.random.default_rng(5)
    n_ref, k, trials = 40, 30, 400_000
    for looks in (1.0, 3.0):
        T = cfar.os_threshold_factor(1e-2, n_ref, k, looks)
        assert cfar.os_pfa(T, n_ref, k, looks) == pytest.approx(1e-2, rel=1e-6)
        ref = rng.gamma(looks, 1.0 / looks, size=(trials, n_ref))
        zk = np.partition(ref, k - 1, axis=1)[:, k - 1]
        x = rng.gamma(looks, 1.0 / looks, size=trials)
        assert np.mean(x > T * zk) == pytest.approx(1e-2, rel=0.08)
    # exponential closed form and the quadrature agree
    T = 7.3
    assert cfar.os_pfa(T, n_ref, k, 1.0) == pytest.approx(cfar.os_pfa(T, n_ref, k, 1.0 + 1e-9), rel=1e-6)


def test_os_cfar_false_alarm_rate_matches_nominal():
    rng = np.random.default_rng(21)
    outer, guard, pfa = 15, 5, 1e-3
    n_ref = outer**2 - guard**2
    k = cfar.default_os_rank(n_ref)
    T = cfar.os_threshold_factor(pfa, n_ref, k, 1.0)
    rates = []
    for _ in range(2):
        I = synthetic.gamma_intensity((700, 700), 1.0, 1.0, rng)
        r = cfar.os_cfar_ratio(I, outer, guard, k)
        rates.append(np.mean(r[outer:-outer, outer:-outer] > T))
    assert 0.75 <= np.mean(rates) / pfa <= 1.3


def test_os_histogram_method_equals_partition_method():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(90, 120)).astype(np.uint8)
    img[30:40, 50:70] = 255
    for outer, guard, k in ((11, 3, 50), (9, 5, 56), (7, 1, 1)):
        a = cfar.os_background(img, outer, guard, k)
        b = cfar.os_background(img.astype(np.float64), outer, guard, k)
        assert np.array_equal(a.astype(np.float64), b)


def test_two_parameter_gaussian_pfa_on_gaussian_clutter():
    """The frozen statistic follows its nominal Gaussian Pfa when the clutter is Gaussian."""
    rng = np.random.default_rng(31)
    pfa = 1e-3
    t = cfar.gaussian_threshold(pfa)
    rates = []
    for _ in range(2):
        I = rng.normal(100.0, 10.0, size=(1500, 1500))
        z = cfar.two_param_z(I)
        rates.append(np.mean(z[40:-40, 40:-40] >= t))
    assert 0.7 <= np.mean(rates) / pfa <= 1.5


def test_nominal_pfa_breaks_on_stretched_8bit_and_heavy_tails():
    """Documented limitation: the nominal Pfa is not the realised rate on LS-SSDD-like data."""
    rng = np.random.default_rng(41)
    outer, guard, pfa = 21, 7, 1e-3
    n_ref = outer**2 - guard**2
    T = cfar.ca_threshold_factor(pfa, n_ref, 1.0)
    I = synthetic.gamma_intensity((800, 800), 1.0, 1.0, rng)
    lin = np.mean(cfar.ca_cfar_ratio(I, outer, guard)[outer:-outer, outer:-outer] > T)
    u8 = synthetic.to_uint8(I, -25.0, 15.0)  # dB stretch, clipped and quantised
    st = np.mean(cfar.ca_cfar_ratio(u8.astype(np.float64), outer, guard)[outer:-outer, outer:-outer] > T)
    assert 0.8 <= lin / pfa <= 1.25
    assert not (0.2 <= st / pfa <= 5.0)
    # Gaussian two-parameter threshold on K-distributed clutter: far more exceedances than nominal
    K = synthetic.k_intensity((1200, 1200), 1.0, 2.0, 1.0, rng)
    z = cfar.two_param_z(K * 50.0)
    t = cfar.gaussian_threshold(1e-4)
    assert np.mean(z[40:-40, 40:-40] >= t) > 5 * 1e-4


@pytest.mark.s15(3)
def test_threaded_strips_and_block_maxima_are_exact():
    g = synthetic.TEST_GEOMETRY
    sc = synthetic.make_scene(g, seed=4)
    for stat, f, zfun in (("p2", 2, cfar.pooled_z), ("v1", 1, cfar.two_param_z)):
        serial = cfar.block_max_z(sc.vv, sc.vh, g, strip_rows=160, workers=1, statistic=stat)
        threaded = cfar.block_max_z(sc.vv, sc.vh, g, strip_rows=160, workers=4, statistic=stat)
        tall = cfar.block_max_z(sc.vv, sc.vh, g, strip_rows=1600, workers=10, statistic=stat)
        for k in ("max", "vv", "vh"):
            assert np.array_equal(serial[k], threaded[k]) and np.array_equal(serial[k], tall[k])
        z = zfun(sc.vv)
        bp = g.block // f
        np.testing.assert_array_equal(serial["vv"], z.reshape(g.block_rows, bp, g.block_cols, bp).max(axis=(1, 3)))
        only_vh = cfar.unit_max_scores(None, sc.vh, None, g, "vh", strip_rows=400, statistic=stat)
        np.testing.assert_array_equal(only_vh, cfar.cell_scores(serial["vh"], None, g))


@pytest.mark.s15(3)
def test_ca_and_os_strips_equal_whole_image_and_dual_pol():
    rng = np.random.default_rng(51)
    vv = synthetic.gamma_intensity((300, 260), 1.0, 1.0, rng)
    vh = synthetic.gamma_intensity((300, 260), 1.0, 0.3, rng)
    ca = lambda x: cfar.ca_cfar_ratio(x, 21, 7)
    full = ca(vv)
    np.testing.assert_array_equal(cfar.apply_in_strips(ca, vv, 64, 10, radius=10), full)
    d = cfar.dual_pol(ca, vv, vh, strip_rows=64, radius=10)
    np.testing.assert_array_equal(d["vv"], full)
    np.testing.assert_array_equal(d["max"], np.maximum(full, ca(vh)))
    u8 = synthetic.to_uint8(vv, -20, 10)
    os_fn = lambda x: cfar.os_cfar_ratio(x, 11, 3, 84)
    np.testing.assert_array_equal(cfar.apply_in_strips(os_fn, u8, 50, 5, radius=5), os_fn(u8))
