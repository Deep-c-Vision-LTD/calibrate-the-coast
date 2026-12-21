"""xView3 resampling (ANALYSIS_RULE_v3.md sections 9 and 10) on synthetic data only.

Section 15 test (20), bootstrap part: with every location one scene and equal resampling-block counts,
the ragged draws, the location-level H2 to H4 bootstrap, the keep masks of H5 arm a, the H5 Delta
bootstrap and the E1 / H1 location-cluster bootstrap reproduce the version 2.0 ``stats`` results.
Ragged blocks, multi-scene locations, partial blocks, empty scenes and NaN replicates are checked
against brute-force recomputations.
"""


import numpy as np
import pytest

from sarscreen import calibrate as cal
from sarscreen import evaluate as ev
from sarscreen import rule, rule_v3, stats
from sarscreen import xcalibrate as xc
from sarscreen import xstats as xs

GRID = rule_v3.threshold_grid("CFAR")
B_TEST = 200  # reduced B for speed (the rule's B = 10,000 is a default parameter)


# ------------------------------------------------------------------ helpers


def _v2_test_units(seed=0, ak_share=0.0):
    """The version 2.0 synthetic test scenes of tests/test_evaluate.py (_test_scene_units): scenes 11-15,
    20 x 30 units, 24 resampling blocks of 25 units each; optionally some AK units (+inf)."""
    rng = np.random.default_rng(seed)
    per = {}
    for k in rule.TEST_SCENES:
        n = np.where(rng.random((20, 30)) < 0.25, 1, 0)
        g = (rng.random((20, 30)) < 0.3).astype(int)
        per[k] = {"score": rng.normal(2.0 - g, 1.0) + 2.5 * n, "group": g, "n_ships": n}
    u = cal.build_units(per)
    if ak_share:
        score = u.score.copy()
        score[rng.random(u.n) < ak_share] = np.inf
        u = u.with_score(score)
    return u


def _v2_units(seed=7):
    rng = np.random.default_rng(seed)
    per = {}
    for k in rule.SCENES:
        n = np.where(rng.random((20, 30)) < 0.2, rng.integers(1, 3, (20, 30)), 0)
        g = (rng.random((20, 30)) < 0.25).astype(int)
        s = rng.normal(3.0 - 1.0 * g, 1.0) + 2.0 * (n > 0) + rng.normal(0, 0.3)
        per[k] = {"score": s, "group": g, "n_ships": n}
    return cal.build_units(per)


def _ragged_units(seed=1):
    """Six scenes of different grid sizes (partial 5 x 5 resampling blocks), some cells not units (a
    no-data wedge), in four locations (1: scenes 0 and 3; 2: scene 1; 3: scenes 2 and 5; 4: scene 4).
    Blocks are compacted per scene as the unit table does."""
    rng = np.random.default_rng(seed)
    shapes = [(7, 8), (5, 5), (11, 6), (3, 9), (6, 12), (8, 7)]
    sc, s, g, n, b = [], [], [], [], []
    for k, (R, C) in enumerate(shapes):
        um = np.ones((R, C), bool)
        if k == 4:
            um[:, 10:] = False  # removes raw block 2 entirely
        um[0, 0] = k % 2 == 0
        rr, cc = np.nonzero(um)
        raw = (rr // 5) * (-(-C // 5)) + cc // 5
        _, comp = np.unique(raw, return_inverse=True)
        nu = rr.size
        ships = np.where(rng.random(nu) < 0.35, rng.integers(1, 3, nu), 0)
        grp = (rng.random(nu) < 0.35).astype(int)
        score = rng.normal(2.0 - grp, 1.0) + 2.0 * (ships > 0)
        score[rng.random(nu) < 0.05] = np.inf  # AK units
        sc.append(np.full(nu, k))
        s.append(score)
        g.append(grp)
        n.append(ships)
        b.append(comp)
    u = cal.Units(np.concatenate(sc), np.concatenate(s), np.concatenate(g), np.concatenate(n), np.concatenate(b))
    return u, {0: 1, 3: 1, 1: 2, 2: 3, 5: 3, 4: 4}


def _brute_kept(u, idx_by_scene, location, scenes, alpha, grid, groupwise=True):
    """Direct recomputation of one replicate: per held-out location, binary CRC on the scorable
    ship-bearing units of the other locations' scene lists; kept fractions over all evaluation units."""
    kept, tot = np.zeros(2), np.zeros(2)
    masks = [None] * len(scenes)
    for lid in sorted(set(location[k] for k in scenes)):
        cal_idx = np.concatenate([idx_by_scene[i] for i, k in enumerate(scenes) if location[k] != lid])
        cal_idx = cal_idx[(u.n_ships[cal_idx] > 0) & ~np.isposinf(u.score[cal_idx])]
        if groupwise:
            t = [cal.crc(u.score[cal_idx[u.group[cal_idx] == gg]], np.ones(int((u.group[cal_idx] == gg).sum())),
                         int((u.group[cal_idx] == gg).sum()), alpha, grid).t for gg in (0, 1)]
        else:
            t = [cal.crc(u.score[cal_idx], np.ones(cal_idx.size), cal_idx.size, alpha, grid).t] * 2
        for i, k in enumerate(scenes):
            if location[k] == lid:
                e = idx_by_scene[i]
                keep = u.score[e] >= np.array(t)[u.group[e]]
                masks[i] = keep
                for gg in (0, 1):
                    kept[gg] += keep[u.group[e] == gg].sum()
                    tot[gg] += (u.group[e] == gg).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([kept[0] / tot[0], kept[1] / tot[1], kept.sum() / tot.sum()]), masks


def _stub_match(det_xy, det_conf, label_xy, label_conf, label_file_row, radius=20.0):
    """Stand-in for the s8.3 matcher (tests only): stable descending confidence; each detection takes the
    nearest unassigned label row within 20 px (distance ties to the lower file row); a detection that
    takes a LOW row (code 2) is removed. Returns (conf desc, tp, n_gt = HIGH/MEDIUM rows)."""
    det_xy = np.asarray(det_xy, float).reshape(-1, 2)
    label_xy = np.asarray(label_xy, float).reshape(-1, 2)
    order = np.argsort(-np.asarray(det_conf, float), kind="stable")
    used = np.zeros(label_xy.shape[0], bool)
    conf, tp = [], []
    for i in order:
        d = np.hypot(label_xy[:, 0] - det_xy[i, 0], label_xy[:, 1] - det_xy[i, 1])
        cand = np.nonzero(~used & (d <= radius))[0]
        if cand.size == 0:
            conf.append(det_conf[i])
            tp.append(False)
            continue
        best = cand[np.lexsort((label_file_row[cand], d[cand]))[0]]
        used[best] = True
        if label_conf[best] == 2:
            continue
        conf.append(det_conf[i])
        tp.append(True)
    return np.array(conf, float), np.array(tp, bool), int(np.sum(np.asarray(label_conf) != 2))


# ------------------------------------------------------------------ ragged draws and blocks


@pytest.mark.s15(20)
@pytest.mark.parametrize("S, m, B", [(5, 24, B_TEST), (30, 7, 40), (3, 1, 10)])
def test_s15_20_block_draws_ragged_equal_counts_match_v2(S, m, B):
    draws, offsets = xs.block_draws_ragged([m] * S, B)
    assert draws.dtype == np.int64 and draws.shape == (B, S * m)
    np.testing.assert_array_equal(offsets, np.arange(S + 1) * m)
    np.testing.assert_array_equal(draws.reshape(B, S, m), stats.block_draws(S, m, B))


def test_block_draws_ragged_layout():
    nb = [3, 0, 2, 5]
    d, off = xs.block_draws_ragged(nb, B=500, seed=11)
    np.testing.assert_array_equal(off, [0, 3, 3, 5, 10])
    for s, m in enumerate(nb):
        part = d[:, off[s]:off[s + 1]]
        assert part.shape == (500, m)
        if m:
            assert part.min() == 0 and part.max() == m - 1  # every block can be drawn, nothing outside
    np.testing.assert_array_equal(d, xs.block_draws_ragged(nb, B=500, seed=11)[0])
    assert not np.array_equal(d, xs.block_draws_ragged(nb, B=500, seed=12)[0])
    e, eo = xs.block_draws_ragged([0, 0], B=4)
    assert e.shape == (4, 0) and eo.tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        xs.block_draws_ragged([2, -1])
    with pytest.raises(ValueError):
        xs.block_draws_ragged([2], B=0)
    i, io = xs.identity_draws([3, 0, 2])
    assert i.tolist() == [[0, 1, 2, 0, 1]] and io.tolist() == [0, 3, 3, 5]


def test_scene_blocks_partial_and_compaction():
    u = cal.Units(np.array([4, 4, 4, 4, 4, 7, 9, 9]), np.zeros(8), np.zeros(8, int), np.zeros(8, int),
                  block=np.array([1, 0, 2, 0, 2, 0, 0, 1]))
    blocks = xs.scene_blocks(u, (4, 7, 8, 9))
    assert [[b.tolist() for b in bl] for bl in blocks] == [[[1, 3], [0], [2, 4]], [[5]], [], [[6], [7]]]
    bad = cal.Units(np.array([1, 1]), np.zeros(2), np.zeros(2, int), np.zeros(2, int), block=np.array([0, 2]))
    with pytest.raises(ValueError):
        xs.scene_blocks(bad, (1,))
    with pytest.raises(ValueError):
        xs.scene_blocks(cal.Units(np.array([1]), np.zeros(1), np.zeros(1, int), np.zeros(1, int)), (1,))


# ------------------------------------------------------------------ H2 to H4


@pytest.mark.s15(20)
@pytest.mark.parametrize("ak_share", [0.0, 0.06])
def test_s15_20_location_kept_bootstrap_reproduces_v2(ak_share):
    u = _v2_test_units(ak_share=ak_share)
    other = u.with_score(np.where(np.isposinf(u.score), np.inf, u.score + 0.3))
    ubs = {"CFAR": u, "OTHER": other}
    grids = {"CFAR": GRID, "OTHER": GRID}
    ident = {k: k for k in rule.TEST_SCENES}
    for gw in (True, False):
        ours = xs.location_kept_bootstrap(ubs, ident, rule.TEST_SCENES, 0.05, grids, B=B_TEST, groupwise=gw)
        v2 = stats.lotso_kept_bootstrap(ubs, 0.05, grids, B=B_TEST, groupwise=gw)
        np.testing.assert_array_equal(ours["draws"].reshape(B_TEST, 5, 24), v2["draws"])
        assert ours["n_blocks"] == [24] * 5 and ours["locations"] == list(rule.TEST_SCENES)
        for nm in ubs:
            np.testing.assert_array_equal(ours["replicates"][nm], v2["replicates"][nm])
            np.testing.assert_array_equal(ours["point"][nm], v2["point"][nm])


def test_location_kept_bootstrap_multi_scene_locations_brute_force():
    u, location = _ragged_units()
    scenes = (0, 1, 2, 3, 4, 5)
    other = u.with_score(np.where(np.isposinf(u.score), np.inf, u.score - 0.4))
    res = xs.location_kept_bootstrap({"A": u, "B": other}, location, scenes, 0.10, {"A": GRID, "B": GRID},
                                     B=15, seed=3)
    assert res["locations"] == [1, 2, 3, 4]
    blocks = xs.scene_blocks(u, scenes)
    assert res["n_blocks"] == [len(b) for b in blocks] == [4, 1, 6, 2, 4, 4]  # scene 4 loses raw block 2
    for b in (0, 7, 14):
        row = res["draws"][b]
        idx = [np.concatenate([blocks[s][j] for j in row[res["offsets"][s]:res["offsets"][s + 1]]])
               for s in range(len(scenes))]
        for nm, uu in (("A", u), ("B", other)):
            want, _ = _brute_kept(uu, idx, location, scenes, 0.10, GRID)
            np.testing.assert_allclose(res["replicates"][nm][b], want, rtol=0, atol=0)
    # point estimate = the design (b') kept fractions on the original data
    folds = xc.design_location_out(u, location, scenes, 0.10, GRID, True)
    s = ev.summarise_folds(u, folds)["pooled"]
    assert res["point"]["A"].tolist() == pytest.approx(
        [s["kept_fraction_open_sea"], s["kept_fraction_coastal"], s["kept_fraction"]])
    # shared draws are reused as given; inconsistent draws are refused
    again = xs.location_kept_bootstrap({"A": u}, location, scenes, 0.10, {"A": GRID},
                                       draws=(res["draws"][:5], res["offsets"]))
    np.testing.assert_array_equal(again["replicates"]["A"], res["replicates"]["A"][:5])
    with pytest.raises(ValueError):
        xs.location_kept_bootstrap({"A": u}, location, scenes, 0.10, {"A": GRID},
                                   draws=(res["draws"][:, :-1], res["offsets"]))
    bad = res["draws"][:2].copy()
    bad[0, 4] = 1  # scene 1 has a single block
    with pytest.raises(ValueError):
        xs.location_kept_bootstrap({"A": u}, location, scenes, 0.10, {"A": GRID}, draws=(bad, res["offsets"]))


def test_location_kept_bootstrap_refusals():
    u, location = _ragged_units()
    mism = cal.Units(u.scene, u.score, 1 - u.group, u.n_ships, u.block)
    with pytest.raises(ValueError):
        xs.location_kept_bootstrap({"A": u, "B": mism}, location, (0, 1), 0.1, {"A": GRID, "B": GRID}, B=2)
    with pytest.raises(KeyError):
        xs.location_kept_bootstrap({"A": u}, location, (0, 1), 0.1, {}, B=2)
    with pytest.raises(KeyError):
        xs.location_kept_bootstrap({"A": u}, {0: 1}, (0, 1), 0.1, {"A": GRID}, B=2)
    frac = cal.Units(np.array([0, 0]), np.array([1.0, 2.0]), np.zeros(2, int), np.array([2, 0]), np.zeros(2, int),
                     ship_unit=np.array([0, 0]), ship_score=np.array([1.0, 3.0]))
    with pytest.raises(ValueError):  # the bootstrap is defined for the binary primary loss
        xs.location_kept_bootstrap({"A": frac}, {0: 1}, (0,), 0.1, {"A": GRID}, B=2)


def test_location_keep_masks_v2_and_shared_location():
    u = _v2_test_units(2, ak_share=0.05)
    blocks = stats._block_units(u, rule.TEST_SCENES)
    idx = [np.concatenate(b) for b in blocks]
    ident = {k: k for k in rule.TEST_SCENES}
    for gw in (True, False):
        ours = xs.location_keep_masks(u, idx, ident, rule.TEST_SCENES, 0.05, GRID, gw)
        theirs = stats.lotso_keep_masks(u, idx, 0.05, GRID, gw)
        for a, b in zip(ours, theirs):
            np.testing.assert_array_equal(a, b)
    ur, location = _ragged_units(4)
    scenes = (0, 1, 2, 3, 4, 5)
    rng = np.random.default_rng(9)
    idx = [rng.choice(np.nonzero(ur.scene == k)[0], size=int((ur.scene == k).sum()) + 3) for k in scenes]
    ours = xs.location_keep_masks(ur, idx, location, scenes, 0.05, GRID)
    _, want = _brute_kept(ur, idx, location, scenes, 0.05, GRID)
    for a, b in zip(ours, want):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        xs.location_keep_masks(ur, idx[:-1], location, scenes, 0.05, GRID)


def test_location_keep_fn_identity_draws_equal_design_bprime():
    u, location = _ragged_units(5)
    scenes = (0, 1, 2, 3, 4, 5)
    blocks = xs.scene_blocks(u, scenes)
    draws, offsets = xs.identity_draws([len(b) for b in blocks])
    fn = xs.LocationKeepFn(u, location, scenes, 0.05, GRID, draws, offsets)
    folds = xc.design_location_out(u, location, scenes, 0.05, GRID, True)
    keep = np.zeros(u.n, bool)
    for f in folds:
        keep[f.eval_idx] = f.keep
    for s, blk in enumerate(blocks):
        for pos, ids in enumerate(blk):
            np.testing.assert_array_equal(fn(0, s, pos), keep[ids])
    rd, ro = xs.block_draws_ragged([len(b) for b in blocks], B=3, seed=2)
    fn2 = xs.LocationKeepFn(u, location, scenes, 0.05, GRID, rd, ro)
    ka = xs.keep_all_fn(blocks, rd, ro)
    for b in range(3):
        idx = [np.concatenate([blocks[s][j] for j in rd[b, ro[s]:ro[s + 1]]]) for s in range(6)]
        _, want = _brute_kept(u, idx, location, scenes, 0.05, GRID)
        got = [np.concatenate([fn2(b, s, p) for p in range(ro[s + 1] - ro[s])]) for s in range(6)]
        for a, w in zip(got, want):
            np.testing.assert_array_equal(a, w)
        assert ka(b, 2, 1).tolist() == [True] * blocks[2][rd[b, ro[2] + 1]].size


# ------------------------------------------------------------------ E1 and H1


@pytest.mark.s15(20)
def test_s15_20_e1_h1_location_cluster_bootstrap_reproduces_v2():
    u = _v2_units(13)
    ident = {k: k for k in rule.SCENES}
    folds_gw = xc.design_location_out(u, ident, rule.SCENES, 0.05, GRID, True)
    folds_m = xc.design_location_out(u, ident, rule.SCENES, 0.05, GRID, False)
    v2_gw = cal.design_leave_one_out(u, rule.SCENES, 0.05, GRID, True)
    v2_m = cal.design_leave_one_out(u, rule.SCENES, 0.05, GRID, False)
    for ours_f, v2_f, g in ((folds_gw, v2_gw, cal.OPEN), (folds_gw, v2_gw, cal.COASTAL), (folds_m, v2_m, cal.COASTAL)):
        locs, num, den = xs.per_location_ratio_parts(u, ours_f, g, ident, rule.SCENES)
        sc, n2, d2 = ev.per_scene_ratio_parts(u, v2_f, g)
        np.testing.assert_array_equal(locs, sc)
        np.testing.assert_array_equal(num, n2)
        np.testing.assert_array_equal(den, d2)
        ours = xs.location_cluster_bootstrap(num, den, B=500)
        theirs = stats.scene_cluster_bootstrap(n2, d2, B=500)
        np.testing.assert_array_equal(ours["replicates"], theirs["replicates"])
        assert ours["point"] == theirs["point"] and ours["p95"] == theirs["p95"]
        assert ours["n_locations"] == 15 and ours["n_undefined"] == theirs["n_undefined"]
    # H1 Delta and one-sided p-value: the v2 computation when no replicate is undefined
    d = ours["replicates"] - rule_v3.H1_NULL_SMR
    t = xs.delta_test(d, sided="greater")
    assert t["p"] == stats.p_one_sided_greater(d) and t["n_undefined"] == 0 and t["B_defined"] == 500


@pytest.mark.s15(20)
def test_s15_20_e1_p95_without_undefined_replicates_is_the_v2_p95():
    """E1 design (b), group-wise CRC at alpha 0.05, every location one scene, the rule's B = 10,000: no
    replicate is undefined, and the conservative E1 p95 reproduces the version 2.0 p95 exactly."""
    u = _v2_units(17)
    ident = {k: k for k in rule.SCENES}
    folds = xc.design_location_out(u, ident, rule.SCENES, 0.05, GRID, True)
    v2_folds = cal.design_leave_one_out(u, rule.SCENES, 0.05, GRID, True)
    for g in (cal.OPEN, cal.COASTAL):
        _, num, den = xs.per_location_ratio_parts(u, folds, g, ident, rule.SCENES)
        _, n2, d2 = ev.per_scene_ratio_parts(u, v2_folds, g)
        ours = xs.location_cluster_bootstrap(num, den)
        theirs = stats.scene_cluster_bootstrap(n2, d2)
        assert ours["B"] == rule_v3.BOOTSTRAP_B == 10_000 and ours["n_undefined"] == theirs["n_undefined"] == 0
        np.testing.assert_array_equal(ours["replicates"], theirs["replicates"])
        assert ours["p95"] == theirs["p95"] == ours["p95_defined"] and ours["point"] == theirs["point"]
        e = xs.e1_smr_p95(theirs["replicates"])
        assert e == {"p95": theirs["p95"], "n_undefined": 0, "B": 10_000}


def test_e1_smr_p95_counts_undefined_replicates_as_inf():
    """An undefined SMR_g replicate (no scorable ship-bearing unit of the group among the drawn locations)
    counts as +inf: k undefined of B give the 95th percentile of the extended set (extended-real
    convention), all undefined give +inf; B and the point estimate are unchanged."""
    # hand cases: B = 4 with one undefined replicate, the 95% position 2.85 lies between 0.03 and +inf
    r = np.array([0.01, 0.02, 0.03, np.nan])
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.percentile(np.r_[r[:3], np.inf], 95))  # plain numpy: NaN
    assert xs.e1_smr_p95(r) == {"p95": np.inf, "n_undefined": 1, "B": 4}
    assert np.percentile(r[:3], 95) < 0.03  # version 2.0: the defined replicates only
    # B = 21, one undefined: position 20 x 0.95 = 19 exactly, weight 0 on +inf -> the largest finite value
    fin = np.linspace(0.0, 0.019, 20)
    assert xs.e1_smr_p95(np.r_[fin, np.nan])["p95"] == fin[-1]
    assert xs.e1_smr_p95(np.r_[fin, np.nan])["p95"] > np.percentile(fin, 95)
    # the rule's B: k undefined -> the p95 of the extended set; +inf from k = 500 (h = 9,499.05) on
    rng = np.random.default_rng(5)
    base = rng.uniform(0.0, 0.1, 10_000)
    for k in (0, 1, 37, 499, 500, 501, 9_999, 10_000):
        x = base.copy()
        x[rng.choice(10_000, size=k, replace=False)] = np.nan
        e = xs.e1_smr_p95(x)
        assert e["n_undefined"] == k and e["B"] == 10_000
        ext = np.sort(np.where(np.isnan(x), np.inf, x))
        if k < 500:
            assert e["p95"] == np.percentile(ext, 95) and np.isfinite(e["p95"])
            assert e["p95"] >= np.percentile(x[~np.isnan(x)], 95)  # never below the version 2.0 value
        else:
            assert e["p95"] == np.inf
        if k == 0:
            assert e["p95"] == np.percentile(base, 95)
    assert xs.e1_smr_p95(np.full(7, np.nan)) == {"p95": np.inf, "n_undefined": 7, "B": 7}
    with pytest.raises(ValueError):
        xs.e1_smr_p95(np.array([]))
    # through the E1 entry point: version 2.0 would say "holds" on the defined replicates only
    num = np.array([0.0, 0.1, 0.0, 0.0])
    den = np.array([0, 4, 0, 0])  # one location holds units of the group: (3/4)^4 of the draws undefined
    res = xs.location_cluster_bootstrap(num, den, B=2_000, seed=3)
    v2 = stats.scene_cluster_bootstrap(num, den, 2_000, 3)
    np.testing.assert_array_equal(res["replicates"], v2["replicates"])
    assert res["point"] == v2["point"] == 0.025 and res["B"] == 2_000  # point estimate and B unchanged
    assert res["n_undefined"] == v2["n_undefined"] > 100
    assert res["p95_defined"] == v2["p95"] == pytest.approx(0.025)  # every defined replicate is 0.1 / 4
    assert res["p95"] == np.inf == xs.e1_smr_p95(v2["replicates"])["p95"]
    groups = ("open_sea", "coastal")
    assert ev.e1_category(dict.fromkeys(groups, v2["point"]), dict.fromkeys(groups, v2["p95"])) == "holds"
    assert ev.e1_category(dict.fromkeys(groups, res["point"]), dict.fromkeys(groups, res["p95"])) == \
        "approximately holds"
    # percentile_inf: numpy's value when it is not NaN, the extended-real value otherwise
    y = rng.normal(size=101)
    assert xs.percentile_inf(y, 95) == np.percentile(y, 95) and xs.percentile_inf(y, 2.5) == np.percentile(y, 2.5)
    assert xs.percentile_inf(np.array([-np.inf, np.inf]), 50, side="lower") == -np.inf
    assert xs.percentile_inf(np.array([-np.inf, np.inf]), 50, side="upper") == np.inf
    assert np.isnan(xs.percentile_inf(np.array([np.nan]), 95))
    with pytest.raises(ValueError):
        xs.percentile_inf(y, 95, side="middle")


def test_per_location_ratio_parts_sums_scenes_of_a_location():
    u, location = _ragged_units(6)
    scenes = (0, 1, 2, 3, 4, 5)
    folds = xc.design_location_out(u, location, scenes, 0.10, GRID, True)
    locs_listed = [1, 2, 3, 4, 7]  # location 7 has no scene: zeros
    parts = {}
    for g in (cal.OPEN, cal.COASTAL, None):
        locs, num, den = xs.per_location_ratio_parts(u, folds, g, location, locs_listed)
        assert locs.tolist() == locs_listed and num[-1] == 0 and den[-1] == 0
        parts[g] = (num, den)
        for i, lid in enumerate(locs_listed[:-1]):
            want_n, want_d = 0.0, 0
            for f in folds:
                uids, L = ev.unit_losses(u, f.ship_idx, f.missed)
                m = np.array([location[int(k)] == lid for k in u.scene[uids]], bool)
                if g is not None:
                    m &= u.group[uids] == g
                want_n += L[m].sum()
                want_d += int(m.sum())
            assert num[i] == pytest.approx(want_n) and den[i] == want_d
    np.testing.assert_allclose(parts[None][0], parts[0][0] + parts[1][0])
    np.testing.assert_array_equal(parts[None][1], parts[0][1] + parts[1][1])
    lf = xc.design_d_b(u, location, scenes, 0.10, GRID, True)
    assert xs.per_location_ratio_parts(u, lf, 0, location, locs_listed)[2].sum() > 0  # LocationFold accepted
    with pytest.raises(ValueError):
        xs.per_location_ratio_parts(u, folds + folds[:1], 0, location, locs_listed)  # a scene twice
    with pytest.raises(ValueError):
        xs.per_location_ratio_parts(u, folds, 0, location, [1, 2, 3])  # location 4 not listed
    with pytest.raises(ValueError):
        xs.per_location_ratio_parts(u, folds, 0, location, [1, 1, 2, 3, 4])


def test_location_cluster_bootstrap_undefined_replicates_and_delta_test():
    num = np.array([0.0, 1.0, 0.0])
    den = np.array([0, 4, 0])  # only one location holds units of the group
    res = xs.location_cluster_bootstrap(num, den, B=400, seed=1)
    assert res["point"] == 0.25 and res["n_undefined"] > 0
    rep = res["replicates"]
    assert np.isnan(rep).sum() == res["n_undefined"] and np.all(rep[~np.isnan(rep)] == 0.25)
    t = xs.delta_test(rep - 0.05, sided="greater")
    n_u = res["n_undefined"]
    assert t["n_undefined"] == n_u and t["B_defined"] == 400 - n_u and t["B"] == 400
    # every defined Delta is > 0; each undefined replicate counts against the claim, denominator B + 1
    assert t["p"] == (1 + n_u) / (400 + 1)
    assert t["ci"] == pytest.approx((0.2, 0.2))
    d = np.array([-1.0, 0.0, 2.0, np.inf, -np.inf, 3.0])  # +/-inf: H5 arms that do not reach r*
    two = xs.delta_test(d)
    assert two["p"] == stats.p_two_sided(d) and two["n_undefined"] == 0 and two["B_defined"] == 6
    # sorted -inf, -1, 0, 2, 3, inf: the 97.5% position lies between 3 and +inf (numpy: nan) -> +inf
    assert two["ci"] == (-np.inf, np.inf)
    fin = np.array([-1.0, 0.0, 2.0, 3.0, np.nan])
    assert xs.delta_test(fin)["ci"] == stats.percentile_ci(fin[:4])
    allnan = xs.delta_test(np.full(3, np.nan))
    assert allnan["B_defined"] == 0 and allnan["p"] == 1.0 and np.isnan(allnan["ci"]).all()
    with pytest.raises(ValueError):
        xs.delta_test(d, sided="less")


def test_delta_test_undefined_replicates_count_against_the_claim():
    d = np.array([np.nan, np.nan, 1.0, 2.0, 3.0])
    g = xs.delta_test(d, sided="greater")
    assert g["p"] == (1 + 0 + 2) / (5 + 1) and (g["B"], g["B_defined"], g["n_undefined"]) == (5, 3, 2)
    assert g["ci"] == stats.percentile_ci(d[2:])
    t = xs.delta_test(d)
    assert t["p"] == min(1.0, 2 * min(1 + 0 + 2, 1 + 3 + 2) / 6) == 1.0
    neg = xs.delta_test(-d)  # the claim in the other direction is penalised the same way
    assert neg["p"] == t["p"] and xs.delta_test(-d, sided="greater")["p"] == (1 + 3 + 2) / 6
    rng = np.random.default_rng(3)
    x = rng.normal(0.4, 1.0, 1000)
    x[rng.random(1000) < 0.05] = np.nan
    n_u = int(np.isnan(x).sum())
    dd = x[~np.isnan(x)]
    assert xs.delta_test(x, sided="greater")["p"] == (1 + int((dd <= 0).sum()) + n_u) / 1001
    assert xs.delta_test(x)["p"] == min(1.0, 2 * min(1 + int((dd <= 0).sum()) + n_u,
                                                     1 + int((dd >= 0).sum()) + n_u) / 1001)
    # dropping the NaN (the earlier behaviour) would give a smaller, anti-conservative p-value
    assert xs.delta_test(x, sided="greater")["p"] > stats.p_one_sided_greater(dd)


def test_percentile_ci_inf_never_nan_with_infinite_replicates():
    zeros, rng = np.zeros(200), np.random.default_rng(4)
    with np.errstate(invalid="ignore"):  # the version 2.0 CI gives NaN in these cases
        assert np.isnan(stats.percentile_ci(np.r_[np.full(9800, np.inf), zeros])).all()
        assert np.isnan(stats.percentile_ci(np.r_[np.full(300, np.inf), rng.normal(size=9700)])[1])
    # the probes of the review: both neighbours the same infinity -> that infinity
    assert xs.percentile_ci_inf(np.r_[np.full(9800, np.inf), zeros]) == (np.inf, np.inf)
    assert xs.percentile_ci_inf(np.r_[np.full(9800, -np.inf), zeros]) == (-np.inf, -np.inf)
    normal = rng.normal(size=9700)
    lo, hi = xs.percentile_ci_inf(np.r_[np.full(300, np.inf), normal])
    with np.errstate(invalid="ignore"):
        assert hi == np.inf and lo == stats.percentile_ci(np.r_[np.full(300, np.inf), normal])[0]
    lo, hi = xs.percentile_ci_inf(np.r_[np.full(300, -np.inf), normal, np.full(300, np.inf)])
    assert (lo, hi) == (-np.inf, np.inf)
    # one infinite neighbour: the infinite one (numpy: nan for weights >= 0.5 on +inf or < 0.5 on -inf)
    lo, hi = xs.percentile_ci_inf(np.array([0.0, 1.0, 2.0, np.inf]))  # h = 0.075 and 2.925
    assert lo == pytest.approx(0.075, abs=1e-12) and hi == np.inf
    lo, hi = xs.percentile_ci_inf(np.array([-np.inf, 0.0, 1.0, 2.0]))
    assert lo == -np.inf and hi == pytest.approx(1.925, abs=1e-12)
    # weight 0 on the infinite neighbour: the finite one (numpy computes inf * 0 = nan)
    assert xs.percentile_ci_inf(np.array([0.0, 1.0, np.inf, np.inf, np.inf]), level=0.5) == (1.0, np.inf)
    # a -inf / +inf pair: no limit, the outer neighbour of each end (the widest interval)
    assert xs.percentile_ci_inf(np.array([-np.inf, np.inf])) == (-np.inf, np.inf)
    assert xs.percentile_ci_inf(np.array([np.inf])) == (np.inf, np.inf)
    assert np.isnan(xs.percentile_ci_inf(np.array([np.nan]))).all()
    for _ in range(200):  # never NaN on mixtures of finite and infinite replicates
        n = int(rng.integers(1, 40))
        s = rng.choice([-np.inf, np.inf, 0.0, 1.0, -2.0, 3.5], size=n)
        level = float(rng.choice([0.95, 0.9, 0.5]))
        lo, hi = xs.percentile_ci_inf(s, level)
        assert not np.isnan(lo) and not np.isnan(hi) and lo <= hi
        assert np.sort(s)[0] <= lo and hi <= np.sort(s)[-1]


@pytest.mark.s15(20)
def test_s15_20_percentile_ci_inf_equals_v2_without_infinite_replicates():
    rng = np.random.default_rng(11)
    for n in (1, 2, 3, 7, 40, 401, 10_000):
        for level in (0.95, 0.9, 0.5):
            s = rng.normal(size=n)
            s[rng.random(n) < 0.1] = np.nan
            if np.isnan(s).all():
                continue
            assert xs.percentile_ci_inf(s, level) == stats.percentile_ci(s, level)


# ------------------------------------------------------------------ H5


def test_point_block_matcher_slots_and_cache():
    calls = []

    def matcher(*a):
        calls.append(a[0].shape[0])
        return _stub_match(*a)

    m = xs.PointBlockMatcher(np.array([40, 41, 42]), [[5.0, 5.0], [100.0, 100.0], [300.0, 10.0]], [0.9, 0.5, 0.7],
                             [41, 40, 42], [[6.0, 5.0], [300.0, 15.0]], np.array([0, 2]), np.array([10, 11]), matcher)
    conf, tp, n_gt = m.match(np.array([True, True, True]))
    # det 0 (unit 41) matches the HIGH row; det 2 matches the LOW row and is removed; det 1 is a FP
    assert conf.tolist() == [0.9, 0.5] and tp.tolist() == [True, False] and n_gt == 1
    conf, tp, n_gt = m.match(np.array([True, False, True]))  # unit 41 skipped: its detection goes
    assert conf.tolist() == [0.5] and tp.tolist() == [False] and n_gt == 1  # the ship stays in the ground truth
    m.match(np.array([True, True, True]))
    assert calls == [3, 2]  # cached by the keep mask
    with pytest.raises(ValueError):
        m.match(np.array([True, True]))
    with pytest.raises(ValueError):
        xs.PointBlockMatcher(np.array([1, 2]), [[0.0, 0.0]], [0.5], [3], np.empty((0, 2)), [], [], _stub_match)
    with pytest.raises(ValueError):
        xs.PointBlockMatcher(np.array([1, 1]), np.empty((0, 2)), [], [], np.empty((0, 2)), [], [], _stub_match)
    empty = xs.PointBlockMatcher(np.array([7]), np.empty((0, 2)), [], [], [[1.0, 1.0]], [1], [0], _stub_match)
    c, t, n = empty.match(np.array([False]))
    assert c.size == 0 and n == 1


@pytest.mark.s15(20)
def test_s15_20_fp_delta_bootstrap_reproduces_v2():
    """Equal block counts, a VOC matcher on 10 px boxes around the points: the ragged H5 bootstrap with
    PointBlockMatchers equals stats.fp_delta_bootstrap with v2 BlockMatchers on the same draws."""
    rng = np.random.default_rng(17)
    S, nb, per_block = 3, 4, 25

    def boxes(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.c_[xy - 5.0, xy + 5.0]

    def voc_points(det_xy, det_conf, label_xy, label_conf, label_file_row):
        conf, tp, _ = ev.voc_match(boxes(det_xy), det_conf, boxes(label_xy))
        return conf, tp, int(np.asarray(label_xy).reshape(-1, 2).shape[0])

    v2m, ours = [], []
    for s in range(S):
        rv, ro = [], []
        for j in range(nb):
            units = np.arange(per_block) + (s * nb + j) * per_block
            nd, ng = int(rng.integers(0, 8)), int(rng.integers(0, 4))
            gxy = rng.uniform(0, 400, (ng, 2))
            dxy = np.r_[gxy[: ng // 2 + 1] + rng.normal(0, 1, (min(ng, ng // 2 + 1), 2)), rng.uniform(0, 400, (nd, 2))]
            dconf = rng.random(dxy.shape[0])
            dunit = rng.choice(units, dxy.shape[0])
            rv.append(stats.BlockMatcher(units, boxes(dxy), dconf, dunit, boxes(gxy)))
            ro.append(xs.PointBlockMatcher(units, dxy, dconf, dunit, gxy, np.zeros(ng, int), np.arange(ng), voc_points))
        v2m.append(rv)
        ours.append(ro)
    B = 60
    draws3 = stats.block_draws(S, nb, B, seed=5)
    draws, offsets = xs.block_draws_ragged([nb] * S, B, seed=5)
    np.testing.assert_array_equal(draws.reshape(B, S, nb), draws3)
    masks = rng.random((B, S, nb, per_block)) < 0.7
    fa = lambda b, s, pos: masks[b, s, pos]  # noqa: E731
    fb = lambda b, s, pos: np.ones(per_block, bool)  # noqa: E731
    for r_star in (0.3, 0.7):
        mine = xs.fp_delta_bootstrap_ragged(ours, fa, fb, draws, offsets, r_star, S)
        theirs = stats.fp_delta_bootstrap(v2m, fa, fb, draws3, r_star, S)
        np.testing.assert_array_equal(mine["replicates"], theirs["replicates"])
        assert mine["both_unreached"] == theirs["both_unreached"]


def test_fp_delta_bootstrap_ragged_hand_case():
    """Scene 0 has two blocks, scene 1 one block. Block (0, 0): ship at (10, 10) with a TP detection 0.9
    in unit 0 and a FP 0.8 in unit 1; block (0, 1): a FP 0.7 in unit 2; block (1, 0): ship at (500, 500)
    with a TP 0.6 in unit 3. Arm a skips unit 1 (row 9), arm b keeps all (row 3)."""
    m00 = xs.PointBlockMatcher(np.array([0, 1]), [[10.0, 10.0], [200.0, 10.0]], [0.9, 0.8], [0, 1],
                               [[10.5, 10.5]], [0], [0], _stub_match)
    m01 = xs.PointBlockMatcher(np.array([2]), [[300.0, 300.0]], [0.7], [2], np.empty((0, 2)), [], [], _stub_match)
    m10 = xs.PointBlockMatcher(np.array([3]), [[500.0, 501.0]], [0.6], [3], [[500.0, 500.0]], [1], [5], _stub_match)
    matchers = [[m00, m01], [m10]]
    offsets = np.array([0, 2, 3])
    draws = np.array([[0, 1, 0],   # original data
                      [1, 1, 0],   # scene 0 draws its FP-only block twice
                      [0, 0, 0]])  # block (0, 0) twice
    keep_b = lambda b, s, pos: np.ones(matchers[s][draws[b, offsets[s] + pos]].unit_ids.size, bool)  # noqa: E731

    def keep_a(b, s, pos):
        ids = matchers[s][draws[b, offsets[s] + pos]].unit_ids
        return ids != 1

    res = xs.fp_delta_bootstrap_ragged(matchers, keep_a, keep_b, draws, offsets, r_star=1.0, n_scenes=2)
    d = res["replicates"]
    # b = 0: recall 1 needs both TPs (tau* = 0.6); arm a FP {0.7} = 1, arm b FP {0.8, 0.7} = 2; per scene /2
    assert d[0] == pytest.approx((1 - 2) / 2)
    # b = 1: arm a FPs 0.7 twice, arm b likewise; Delta 0
    assert d[1] == 0.0
    # b = 2: block (0, 0) twice: arm a FP 0, arm b FPs 0.8 twice
    assert d[2] == pytest.approx((0 - 2) / 2)
    res2 = xs.fp_delta_bootstrap_ragged(matchers, keep_a, keep_b, draws[:1], offsets, r_star=1.0, n_scenes=2)
    assert res2["replicates"][0] == d[0]
    # an arm that misses a ship cannot reach r* = 1: +inf when only arm a fails, 0 when both fail
    drop_ship = lambda b, s, pos: matchers[s][draws[b, offsets[s] + pos]].unit_ids != 3  # noqa: E731
    r3 = xs.fp_delta_bootstrap_ragged(matchers, drop_ship, keep_b, draws[:1], offsets, 1.0, 2)
    assert r3["replicates"][0] == np.inf
    r4 = xs.fp_delta_bootstrap_ragged(matchers, keep_b, drop_ship, draws[:1], offsets, 1.0, 2)
    assert r4["replicates"][0] == -np.inf
    r5 = xs.fp_delta_bootstrap_ragged(matchers, drop_ship, drop_ship, draws[:1], offsets, 1.0, 2)
    assert r5["replicates"][0] == 0.0 and r5["both_unreached"] == 1
    with pytest.raises(ValueError):
        xs.fp_delta_bootstrap_ragged(matchers, keep_a, keep_b, draws, np.array([0, 3]), 1.0, 2)


def test_h5_block_partitioned_point_estimate_with_location_keep_fn():
    """H5 plumbing end to end on ragged blocks: identity draws give the block-partitioned point
    estimate with the design (b') keep decisions; resampled draws run through LocationKeepFn."""
    u, location = _ragged_units(8)
    scenes = (0, 1, 2, 3, 4, 5)
    blocks = xs.scene_blocks(u, scenes)
    rng = np.random.default_rng(8)
    matchers = []
    for blk in blocks:
        row = []
        for ids in blk:
            n_ship = int(u.n_ships[ids].sum())
            gxy = rng.uniform(0, 1000, (n_ship, 2))
            gunit = np.repeat(ids, u.n_ships[ids])
            dxy = np.r_[gxy + 1.0, rng.uniform(0, 1000, (3, 2))]
            dunit = np.r_[gunit, rng.choice(ids, 3)]
            dconf = rng.random(dxy.shape[0])
            row.append(xs.PointBlockMatcher(ids, dxy, dconf, dunit, gxy, np.zeros(n_ship, int), np.arange(n_ship),
                                            _stub_match))
        matchers.append(row)
    nb = [len(b) for b in blocks]
    idd, ido = xs.identity_draws(nb)
    fa = xs.LocationKeepFn(u, location, scenes, 0.10, GRID, idd, ido)
    point = xs.fp_delta_bootstrap_ragged(matchers, fa, xs.keep_all_fn(blocks, idd, ido), idd, ido, 0.5, len(scenes))
    folds = xc.design_location_out(u, location, scenes, 0.10, GRID, True)
    keep = np.zeros(u.n, bool)
    for f in folds:
        keep[f.eval_idx] = f.keep
    parts_a = [m.match(keep[m.unit_ids]) for row in matchers for m in row]
    parts_b = [m.match(np.ones(m.unit_ids.size, bool)) for row in matchers for m in row]
    fps = [ev.fp_at_recall(*ev.pool_matches(p), len(scenes), 0.5) for p in (parts_a, parts_b)]
    assert fps[0]["reached"] and fps[1]["reached"]
    assert point["replicates"][0] == pytest.approx(fps[0]["fp_per_scene"] - fps[1]["fp_per_scene"])
    rd, ro = xs.block_draws_ragged(nb, B=8, seed=4)
    res = xs.fp_delta_bootstrap_ragged(matchers, xs.LocationKeepFn(u, location, scenes, 0.10, GRID, rd, ro),
                                       xs.keep_all_fn(blocks, rd, ro), rd, ro, 0.5, len(scenes))
    assert res["replicates"].shape == (8,) and not np.isnan(res["replicates"]).any()
