"""Land / sea mask, groups, always-kept cells, the banded mask and the mechanical variant selection (section 3)."""

import numpy as np
import pytest

from sarscreen import rule, seamask, synthetic

G = synthetic.TEST_GEOMETRY


def _true_land_blocks(sc):
    return sc.land_px.reshape(G.block_rows, G.block, G.block_cols, G.block).mean(axis=(1, 3)) > 0.5


def test_block_means_exact():
    rng = np.random.default_rng(0)
    p = rng.integers(0, 256, size=(64, 96)).astype(np.uint8)
    bm = seamask.block_means(p, 16, strip_rows=32)
    ref = p.astype(np.float64).reshape(4, 16, 6, 16).mean(axis=(1, 3))
    assert np.array_equal(bm, ref)


def test_otsu_bimodal_and_unimodal():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.normal(40, 5, 5000), rng.normal(150, 10, 2000)])
    r = seamask.otsu(v)
    assert 50 < r.threshold < 130 and r.eta > 0.85
    u = seamask.otsu(rng.normal(80, 10, 7000))
    assert u.eta < 0.80  # a unimodal Gaussian has effectiveness near 2 / pi
    assert seamask.otsu(np.full(100, 7.0)).k == -1


def test_land_mask_recovers_synthetic_coastline():
    sc = synthetic.make_scene(G, seed=11, nodata_cols=40)
    vvb, vhb = seamask.block_means(sc.vv), seamask.block_means(sc.vh)
    truth = _true_land_blocks(sc)
    for v in ("V1", "V2", "V3"):
        lm = seamask.land_mask(vvb, vhb, v)
        assert lm.guard_passed
        assert np.mean(lm.L == truth) > 0.95, v
        assert not (lm.L & lm.N).any()  # no-data is never land
    # no-data border: two full block columns of zeros
    assert lm.N[:, :2].all() and not lm.N[:, 3:].any()


def test_open_sea_with_range_trend_v1_no_land_v2_caught_by_c2():
    """Open sea with a range trend: A_m is broad and close to uniform (Otsu effectiveness
    about 0.75). V1 (guard 0.80) finds no land. V2 (guard 0.70) splits the bright near-range
    half off as land: a documented weakness of the frozen V2, which the C2 ship-on-land
    admissibility check rejects mechanically."""
    sc = synthetic.make_scene(G, seed=12, coast=False, range_gradient_db=6.0, n_point=120)
    vvb, vhb = seamask.block_means(sc.vv), seamask.block_means(sc.vh)
    lm1 = seamask.land_mask(vvb, vhb, "V1")
    assert not lm1.guard_passed and not lm1.has_land, lm1.eta
    lm2 = seamask.land_mask(vvb, vhb, "V2")
    assert 0.70 <= lm2.eta < 0.80 and lm2.L.mean() > 0.3
    cx, cy = 0.5 * (sc.boxes[:, 0] + sc.boxes[:, 2]), 0.5 * (sc.boxes[:, 1] + sc.boxes[:, 3])
    stats = {}
    for v, lm in (("V1", lm1), ("V2", lm2), ("V3", seamask.land_mask(vvb, vhb, "V3"))):
        stats[v] = {"available": True, "ship_on_land": seamask.ship_on_land_share(lm.L, cx, cy), "kappa": None}
    assert stats["V1"]["ship_on_land"] == 0.0 and stats["V2"]["ship_on_land"] > rule.SHIP_ON_LAND_MAX_SHARE
    assert seamask.select_variant(stats, usable_lists=False)[0] == "V1"


def test_eta_guard_is_defeated_by_bin_quantisation_on_flat_sea():
    """Documented limitation of the frozen rule: when A_m spans only a few 256-bin
    histogram bins (perfectly flat sea), Otsu effectiveness is inflated above the
    guard. Here the opening and the 64-block minimum still leave no land."""
    sc = synthetic.make_scene(G, seed=12, coast=False)
    lm = seamask.land_mask(seamask.block_means(sc.vv), seamask.block_means(sc.vh), "V1")
    assert np.ptp(lm.A_m) < 3.0 and lm.eta > rule.LANDMASK_VARIANTS["V1"][1]
    assert not lm.has_land


def test_vv_only_contingency():
    sc = synthetic.make_scene(G, seed=13)
    vvb, vhb = seamask.block_means(sc.vv), seamask.block_means(sc.vh)
    with pytest.raises(ValueError):
        seamask.land_mask(vvb, vhb, "V2", vv_only=True)
    lm = seamask.land_mask(vvb, vhb, "V1", vv_only=True)
    assert np.mean(lm.L == _true_land_blocks(sc)) > 0.9


def test_remove_small_components_is_8_connected():
    m = np.zeros((20, 20), bool)
    m[1, 1] = m[2, 2] = m[3, 3] = True  # one diagonal component of 3
    m[10:14, 10:14] = True  # 16
    out = seamask.remove_small_components(m, 4)
    assert not out[:5, :5].any() and out[10:14, 10:14].all()
    assert seamask.remove_small_components(m, 3)[:5, :5].sum() == 3


def test_exclusion_and_land_fraction_and_groups():
    g = rule.Geometry(H=160, W=160, unit=80, block=16)  # 2 x 2 units of 5 x 5 blocks
    L = np.zeros((10, 10), bool)
    N = np.zeros((10, 10), bool)
    L[0, 0] = True  # 1 of 25 blocks of unit (0, 0): f = 0.04, coastal
    N[9, 9] = True
    E = seamask.exclusion_blocks(L, N)
    assert E[:2, :2].all() and E[8:, 8:].all() and E.sum() == 8
    f = seamask.land_fraction(L, g)
    assert f[0, 0] == pytest.approx(0.04) and f.sum() == pytest.approx(0.04)
    assert seamask.coastal(f).tolist() == [[1, 0], [0, 0]]
    assert seamask.coastal(np.array([0.0099, 0.01])).tolist() == [0, 1]


def test_ship_on_land_share_uses_eroded_land():
    L = np.zeros((20, 20), bool)
    L[:, :10] = True
    # centres: deep inland (block col 2), at the coast (block col 9, removed by 5 x 5 erosion), at sea
    cx = np.array([2 * 16 + 8, 9 * 16 + 8, 15 * 16 + 8], float)
    cy = np.array([10 * 16 + 8] * 3, float)
    assert seamask.ship_on_land_share(L, cx, cy) == pytest.approx(1 / 3)


def test_cohen_kappa_hand_values():
    assert seamask.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert seamask.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert np.isnan(seamask.cohen_kappa([1, 1], [1, 1]))


def test_lists_usable():
    a = {f"11_1_{i}" for i in range(1, 80)}
    b = {f"12_1_{i}" for i in range(1, 30)}
    assert seamask.lists_usable(a, b)
    assert not seamask.lists_usable(a, a)  # overlapping
    assert not seamask.lists_usable({"11_1_1"}, {"11_1_2"})  # fewer than 100


def test_select_variant_rules():
    st = lambda s1, k1, s2, k2, s3, k3, a2=True: {
        "V1": {"available": True, "ship_on_land": s1, "kappa": k1},
        "V2": {"available": a2, "ship_on_land": s2, "kappa": k2},
        "V3": {"available": True, "ship_on_land": s3, "kappa": k3},
    }
    assert seamask.select_variant(st(0.0, 0.70, 0.0, 0.705, 0.0, 0.60), True)[0] == "V1"  # tie within 0.01
    assert seamask.select_variant(st(0.0, 0.70, 0.0, 0.72, 0.0, 0.60), True)[0] == "V2"
    assert seamask.select_variant(st(0.02, 0.9, 0.0, 0.5, 0.0, 0.6), True)[0] == "V3"
    assert seamask.select_variant(st(0.03, 0.9, 0.02, 0.5, 0.05, 0.6), True)[0] == "V2"  # none admissible
    assert seamask.select_variant(st(0.0, 0.1, 0.0, 0.9, 0.0, 0.9), False)[0] == "V1"  # lists unusable
    assert seamask.select_variant(st(0.02, 0.1, 0.0, 0.9, 0.005, 0.9), False)[0] == "V2"
    assert seamask.select_variant(st(0.0, 0.5, 0.0, 0.9, 0.0, 0.6, a2=False), True)[0] == "V3"  # C1: no V2
    assert seamask.select_variant(st(0.0, float("nan"), 0.0, 0.2, 0.0, None), True)[0] == "V2"


# ------------------------------------------------------------------ rule v2.0 [A1]


@pytest.mark.s15(7)
def test_banded_median_equals_single_call():
    """Section 15 (7): the banded 7 x 7 median (3-row halo, mode nearest at the true borders) equals
    one median_filter call, for any band count, including bands shorter than the halo."""
    from scipy import ndimage

    rng = np.random.default_rng(3)
    for H, W in ((1, 5), (2, 9), (7, 7), (10, 13), (37, 50), (1000 // 16, 1500 // 16), (200, 31)):
        A = rng.normal(100, 30, size=(H, W))
        A[rng.random((H, W)) < 0.1] = 0.0  # ties and flat patches
        ref = ndimage.median_filter(A, size=rule.LANDMASK_MEDIAN_SIZE, mode="nearest")
        for w in (1, 2, 3, 4, 8, 64):
            assert np.array_equal(seamask.median_filter_banded(A, rule.LANDMASK_MEDIAN_SIZE, w), ref), (H, W, w)


@pytest.mark.s15(7)
def test_banded_block_means_and_land_mask_equal_single_call():
    """Section 15 (7): threaded block means and the banded land mask are identical to version 1.0's
    single-threaded computation, for every variant, with a no-data border and under VV only."""
    for seed, kw in ((11, {"nodata_cols": 40}), (12, {"coast": False, "range_gradient_db": 6.0}), (13, {})):
        sc = synthetic.make_scene(G, seed=seed, **kw)
        vvb, vhb = seamask.block_means(sc.vv), seamask.block_means(sc.vh)
        assert np.array_equal(seamask.block_means(sc.vv, workers=2), vvb)
        assert np.array_equal(seamask.block_means(sc.vh, workers=7), vhb)
        for v, vo in (("V1", False), ("V2", False), ("V3", False), ("V1", True), ("V3", True)):
            a = seamask.land_mask(vvb, vhb, v, vv_only=vo)
            b = seamask.land_mask(vvb, vhb, v, vv_only=vo, workers=4)
            c = seamask.land_mask_from_planes(sc.vv, sc.vh, v, vv_only=vo, bm_workers=2, median_workers=4)
            for m in (b, c):
                assert np.array_equal(a.L, m.L) and np.array_equal(a.N, m.N) and np.array_equal(a.A_m, m.A_m)
                assert a.eta == m.eta and a.threshold == m.threshold


def test_always_keep_rule_hand_case():
    """n_sea = blocks not in L or N, n_vis = blocks not in E; AK iff n_sea > 0 and n_vis < n_sea / 2
    (strict); no-sea iff n_sea = 0; the exclusion band itself is unchanged."""
    g = rule.Geometry(H=480, W=400, unit=80, block=16)  # 6 x 5 units of 5 x 5 blocks
    L = np.zeros((30, 25), bool)
    N = np.zeros((30, 25), bool)
    L[0:5, 0:5] = True  # unit (0, 0): all land -> no sea
    L[10:15, 0:3] = True  # unit (2, 0): 10 sea blocks; E adds column 3 -> 5 visible: 5 < 5 is False
    L[20:25, 0:4] = True  # unit (4, 0): 5 sea blocks (column 4), all in E -> n_vis 0 < 2.5 -> AK
    N[25:30, 24] = True  # unit (5, 4): no-data column 24; E adds column 23 -> 20 sea, 15 visible
    cls = seamask.cell_classes(L, N, g)
    assert np.array_equal(cls["E"], seamask.exclusion_blocks(L, N))
    assert cls["n_sea"][0, 0] == 0 and cls["no_sea"][0, 0] and not cls["ak"][0, 0]
    assert cls["n_sea"][2, 0] == 10 and cls["n_vis"][2, 0] == 5 and not cls["ak"][2, 0]  # exactly half: scorable
    assert cls["n_sea"][4, 0] == 5 and cls["n_vis"][4, 0] == 0 and cls["ak"][4, 0]
    assert cls["n_sea"][5, 4] == 20 and cls["n_vis"][5, 4] == 15 and not cls["ak"][5, 4]
    # the dilation also reaches into neighbouring units: unit (0, 1) loses a column, unit (1, 0) two partial rows
    assert cls["n_sea"][0, 1] == 25 and cls["n_vis"][0, 1] == 20 and not cls["ak"][0, 1]
    assert cls["n_sea"][1, 0] == 25 and cls["n_vis"][1, 0] == 16 and not cls["ak"][1, 0]
    assert cls["ak"].sum() == 1 and cls["no_sea"].sum() == 1
    assert seamask.always_keep(np.array([0, 1, 2, 3, 10]), np.array([0, 0, 0, 1, 4])).tolist() == [False, True, True, True, True]
    assert seamask.always_keep(np.array([2, 4, 10]), np.array([1, 2, 5])).tolist() == [False, False, False]
    assert [seamask.row9v_variant(v) for v in ("V1", "V2", "V3")] == ["V1", "V1", "V3"]
