"""CRC and LTT on synthetic data: validity under exchangeability, the binary-loss
check of section 5.2, Mondrian calibration, designs and infeasibility rules."""

import numpy as np
import pytest
from scipy import stats

from sarscreen import calibrate as cal
from sarscreen import evaluate, rule

GRID = rule.threshold_grid("CFAR")


def test_grids_are_frozen():
    assert GRID.size == 26_002 and np.isneginf(GRID[0]) and GRID[1] == -10.0 and GRID[-1] == 250.0
    assert 4.75 in GRID and 0.0 in GRID and np.all(np.diff(GRID[1:]) > 0)
    sea = rule.threshold_grid("SEA")
    assert sea.size == 1002 and sea[1] == 0.0 and sea[-1] == 1.0 and 0.999 in sea
    cls = rule.threshold_grid("CLS")
    assert cls.size == 2802 and cls[1] == -14.0 and cls[-1] == 14.0
    assert rule.threshold_grid("ORACLE").tolist() == [-np.inf, 0.5]


@pytest.mark.s15(2)
@pytest.mark.parametrize("alpha", rule.ALPHAS)
def test_binary_loss_check(alpha):
    """t_hat = largest grid value <= s_(k+1), k = floor(alpha (n + 1) - 1); at most k skipped."""
    rng = np.random.default_rng(0)
    for n in (5, 19, 49, 50, 99, 100, 333, 1000):
        s = np.round(rng.normal(3, 2, n), 3)
        th = cal.crc(s, np.ones(n), n, alpha, GRID)
        k = int(np.floor(alpha * (n + 1) - 1 + 1e-9))
        if k < 0:
            assert np.isneginf(th.t) and not th.feasible
            continue
        expect = GRID[np.searchsorted(GRID, np.sort(s)[k], side="right") - 1]
        assert th.t == expect
        assert np.sum(s < th.t) <= k
        assert th.bound <= alpha + 1e-12
        assert cal.crc_binary_fast(s, alpha, GRID) == th.t


def test_infeasible_calibration_keeps_everything():
    s = np.arange(10, dtype=float)
    assert np.isneginf(cal.crc(s, np.ones(10), 10, 0.05, GRID).t)  # (n + 1) alpha = 0.55 < 1
    th = cal.crc(np.arange(19, dtype=float), np.ones(19), 19, 0.05, GRID)  # k = 0
    assert th.feasible and th.t == 0.0  # largest grid value <= min score
    assert np.isneginf(cal.crc(np.empty(0), np.empty(0), 0, 0.10, GRID).t)


def _population(rng, N=3000, p_ship=0.2):
    n_ships = np.where(rng.random(N) < p_ship, rng.integers(1, 4, N), 0)
    score = rng.normal(0.0, 1.0, N) + 2.5 * (n_ships > 0)
    return n_ships, score


@pytest.mark.s15(1)
@pytest.mark.parametrize("alpha", rule.ALPHAS)
def test_crc_validity_on_exchangeable_splits(alpha):
    """10,000 random splits: mean realised SMR <= alpha + 2 Monte Carlo SE (section 15)."""
    rng = np.random.default_rng(1)
    n_ships, score = _population(rng)
    sb = n_ships > 0
    N = score.size
    smr = np.empty(10_000)
    for r in range(smr.size):
        perm = rng.permutation(N)
        c, e = perm[: N // 2], perm[N // 2 :]
        t = cal.crc_binary_fast(score[c][sb[c]], alpha, GRID)
        smr[r] = np.mean(score[e][sb[e]] < t)
    se = smr.std(ddof=1) / np.sqrt(smr.size)
    assert smr.mean() <= alpha + 2 * se
    assert smr.mean() >= alpha - 0.02  # and not trivially conservative


@pytest.mark.s15(1)
def test_crc_validity_with_heavy_ties_and_general_path():
    rng = np.random.default_rng(2)
    n_ships, score = _population(rng, N=2000)
    score = np.round(score)  # heavy ties
    u = cal.Units(np.ones(score.size, int), score, np.zeros(score.size, int), n_ships)
    alpha = 0.05
    smr = []
    for r in range(2000):
        perm = rng.permutation(u.n)
        c, e = perm[: u.n // 2], perm[u.n // 2 :]
        thr = cal.calibrate(u, c, alpha, GRID, groupwise=False)
        if r < 200:
            assert thr[0].t == cal.crc_binary_fast(score[c][n_ships[c] > 0], alpha, GRID)
        sidx, missed = cal.ship_missed(u, e, thr)
        smr.append(evaluate.summarise(u, e, cal.keep_units(u, e, thr), sidx, missed)["smr"])
    smr = np.asarray(smr)
    assert smr.mean() <= alpha + 2 * smr.std(ddof=1) / np.sqrt(smr.size)


def _fractional_units(rng, N=2000, p_ship=0.3):
    n_ships = np.where(rng.random(N) < p_ship, rng.integers(1, 4, N), 0)
    unit_score = rng.normal(2.0, 1.0, N)
    ship_unit = np.repeat(np.arange(N), n_ships)
    ship_score = unit_score[ship_unit] + rng.normal(0.0, 1.0, ship_unit.size)  # cells differ within a unit
    return cal.Units(np.ones(N, int), unit_score, np.zeros(N, int), n_ships, None, ship_unit, ship_score)


@pytest.mark.s15(1)
def test_crc_validity_fractional_losses():
    rng = np.random.default_rng(3)
    u = _fractional_units(rng)
    assert not u.binary
    grid = np.concatenate([[-np.inf], np.round(np.linspace(-5, 8, 1301), 2)])
    for alpha in (0.05, 0.10):
        smr = []
        for _ in range(1500):
            perm = rng.permutation(u.n)
            c, e = perm[: u.n // 2], perm[u.n // 2 :]
            thr = cal.calibrate(u, c, alpha, grid, groupwise=False)
            sidx, missed = cal.ship_missed(u, e, thr)
            smr.append(evaluate.summarise(u, e, cal.keep_units(u, e, thr), sidx, missed)["smr"])
        smr = np.asarray(smr)
        assert smr.mean() <= alpha + 2 * smr.std(ddof=1) / np.sqrt(smr.size)


@pytest.mark.s15(1)
@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_ltt_violation_frequency_binary(alpha):
    """i.i.d. ship-bearing scores N(0, 1): true risk R(t) = Phi(t); P(R(t_hat) > alpha) <= delta + 2 SE."""
    rng = np.random.default_rng(4)
    n, reps, delta = 200, 10_000, rule.LTT_DELTA
    viol = np.empty(reps, bool)
    for r in range(reps):
        s = rng.normal(0, 1, n)
        t = cal.ltt_binary_fast(s, alpha, GRID, delta)
        if r < 100:
            assert t == cal.ltt(s, np.ones(n), n, alpha, GRID, delta, binary=True).t
        viol[r] = stats.norm.cdf(t) > alpha
    se = np.sqrt(delta * (1 - delta) / reps)
    assert viol.mean() <= delta + 2 * se


@pytest.mark.s15(1)
def test_ltt_violation_frequency_fractional_hb():
    rng = np.random.default_rng(5)
    alpha, delta, reps, n = 0.10, rule.LTT_DELTA, 2000, 150
    grid = np.concatenate([[-np.inf], np.round(np.linspace(-5, 5, 1001), 2)])
    viol = np.empty(reps, bool)
    for r in range(reps):
        k = rng.integers(1, 4, n)
        su = np.repeat(np.arange(n), k)
        u = cal.Units(np.ones(n, int), np.zeros(n), np.zeros(n, int), k, None, su, rng.normal(0, 1, su.size))
        sc, w, nn = cal.atoms(u, np.arange(n))
        th = cal.ltt(sc, w, nn, alpha, grid, delta, binary=False)
        viol[r] = stats.norm.cdf(th.t) > alpha  # each ship's cell score is N(0, 1): R(t) = Phi(t)
    assert viol.mean() <= delta + 2 * np.sqrt(delta * (1 - delta) / reps)


def test_hb_pvalue_properties():
    p = cal.hb_pvalue(np.array([0.0, 0.02, 0.05, 0.2]), 100, 0.1)
    assert np.all(np.diff(p) >= 0) and p[0] == pytest.approx(0.9**100) and p[-1] <= 1.0 + 1e-12


def test_groupwise_calibration_fixes_planted_coastal_shift():
    """Exchangeable pooled splits; coastal ships score lower. Marginal CRC under-covers
    coastal units; Mondrian CRC holds alpha in both groups."""
    rng = np.random.default_rng(6)
    N, alpha = 4000, 0.05
    group = (rng.random(N) < 0.3).astype(int)
    n_ships = np.where(rng.random(N) < 0.25, 1, 0)
    score = np.where(group == 1, rng.normal(1.5, 1.5, N), rng.normal(4.0, 1.0, N))
    score = np.where(n_ships > 0, score, rng.normal(0.0, 1.0, N))
    u = cal.Units(np.ones(N, int), score, group, n_ships)
    res = {True: [], False: []}
    for r in range(1500):
        perm = rng.permutation(N)
        c, e = perm[: N // 2], perm[N // 2 :]
        for gw in (True, False):
            thr = cal.calibrate(u, c, alpha, GRID, groupwise=gw)
            sidx, missed = cal.ship_missed(u, e, thr)
            res[gw].append(evaluate.summarise(u, e, cal.keep_units(u, e, thr), sidx, missed))
    for gw in (True, False):
        for key in ("smr_open_sea", "smr_coastal"):
            v = np.array([s[key] for s in res[gw]])
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(v.size)
            if gw:
                assert m <= alpha + 2 * se, (key, m)
            elif key == "smr_coastal":
                assert m > 2 * alpha, m  # marginal under-covers coastal units
            else:
                assert m < alpha / 2, m
    vc = cal.validity_check(res[True], alpha, groupwise=True)
    assert vc["smr_open_sea"]["pass"] and vc["smr_coastal"]["pass"] and vc["gate_pass"]
    # gate V is decided on what each calibration guarantees: marginal CRC bounds the overall SMR
    # only, so its coastal under-coverage (hypothesis H1) must not be read as an implementation error
    vm = cal.validity_check(res[False], alpha, groupwise=False)
    assert not vm["smr_coastal"]["pass"] and not vm["smr_coastal"]["guaranteed"]
    assert vm["smr"]["pass"] and vm["gate_pass"]
    assert not cal.validity_check(res[False], alpha)["gate_pass"]  # legacy: gates every key


def test_scene_level_crc_validity_with_exchangeable_scenes():
    """Design (d): scenes as units. With 15 exchangeable scenes (strong scene effects, unequal
    numbers of ship-bearing units), the held-out scene's SMR is <= alpha in expectation at the
    only feasible alpha (0.10 with n = 14), while unit-level LOSO thresholds carry no such bound."""
    rng = np.random.default_rng(12)
    alpha, reps = 0.10, 1500
    held = np.empty(reps)
    unit_level = np.empty(reps)
    for r in range(reps):
        per = {}
        for k in rule.SCENES:
            p_ship = rng.uniform(0.05, 0.4)
            n = np.where(rng.random((20, 30)) < p_ship, 1, 0)
            s = rng.normal(rng.normal(0.0, 1.0), 1.0, (20, 30)) + 2.0 * n  # scene offset ~ N(0, 1)
            per[k] = {"score": s, "group": np.zeros((20, 30), int), "n_ships": n}
        u = cal.build_units(per)
        f = cal._fold(u, "holdout_15", rule.SCENES[:-1], (15,), alpha, GRID, False, "crc", rule.LTT_DELTA,
                      scene_level=True)
        assert f.thresholds[0].feasible and f.thresholds[0].n == 14
        held[r] = evaluate.summarise(u, f.eval_idx, f.keep, f.ship_idx, f.missed)["smr"]
        g = cal._fold(u, "holdout_15", rule.SCENES[:-1], (15,), 0.05, GRID, False, "crc", rule.LTT_DELTA)
        unit_level[r] = evaluate.summarise(u, g.eval_idx, g.keep, g.ship_idx, g.missed)["smr"]
    se = held.std(ddof=1) / np.sqrt(reps)
    assert held.mean() <= alpha + 2 * se
    # unit-level CRC calibrated on 14 other scenes is not a guarantee for a new scene: with
    # scene offsets of 1 clutter SD its held-out SMR exceeds alpha = 0.05 on average and is
    # widely spread (designs a, b, b' report realised rates; ANALYSIS_RULE.md section 2.9)
    use = unit_level.std(ddof=1) / np.sqrt(reps)
    assert unit_level.mean() > 0.05 + 2 * use and np.percentile(unit_level, 95) > 0.2


def test_units_subset_keeps_ship_mapping():
    u = _synthetic_units(9)
    t = u.subset(rule.TEST_SCENES)
    assert t.n == 3000 and set(np.unique(t.scene)) == set(rule.TEST_SCENES)
    m = np.isin(u.scene, rule.TEST_SCENES)
    assert np.array_equal(t.n_ships, u.n_ships[m]) and np.array_equal(t.block, u.block[m])
    assert np.array_equal(np.bincount(t.ship_unit, minlength=t.n), t.n_ships)
    assert np.array_equal(t.ship_score, t.score[t.ship_unit])


def test_mondrian_group_too_small_is_kept_whole():
    score = np.r_[np.linspace(1, 5, 100), np.linspace(1, 5, 5)]
    group = np.r_[np.zeros(100, int), np.ones(5, int)]
    u = cal.Units(np.ones(105, int), score, group, np.ones(105, int))
    thr = cal.calibrate(u, np.arange(105), 0.05, GRID, groupwise=True)
    assert thr[cal.OPEN].feasible and not thr[cal.COASTAL].feasible and np.isneginf(thr[cal.COASTAL].t)
    assert cal.keep_units(u, np.arange(100, 105), thr).all()


def test_atoms_count_bootstrap_repeats_and_scene_weights():
    u = cal.Units(np.array([1, 1, 2, 2]), np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4, int), np.array([1, 2, 0, 1]))
    sc, w, n = cal.atoms(u, np.array([0, 0, 1, 2]))
    assert n == 3 and sorted(sc.tolist()) == [1.0, 1.0, 2.0, 2.0] and w.sum() == pytest.approx(3.0)
    sc, w, n = cal.atoms(u, np.arange(4), scene_weights=True)
    assert n == 2 and w.sum() == pytest.approx(2.0)  # each scene contributes its SMR


def _synthetic_units(seed=7):
    rng = np.random.default_rng(seed)
    per = {}
    for k in rule.SCENES:
        n = np.where(rng.random((20, 30)) < 0.2, rng.integers(1, 3, (20, 30)), 0)
        g = (rng.random((20, 30)) < 0.25).astype(int)
        s = rng.normal(3.0 - 1.0 * g, 1.0) + 2.0 * (n > 0) + rng.normal(0, 0.3)  # scene offset
        per[k] = {"score": s, "group": g, "n_ships": n}
    return cal.build_units(per)


def test_designs_structure_and_scene_level_feasibility():
    u = _synthetic_units()
    assert u.n == 9000 and u.block.max() == 23
    off = cal.design_official(u, 0.05, GRID, True)
    assert len(off) == 1 and set(u.scene[off[0].eval_idx]) == set(rule.TEST_SCENES)
    loso = cal.design_leave_one_out(u, rule.SCENES, 0.05, GRID, True)
    assert len(loso) == 15 and all(f.eval_scenes[0] not in f.cal_scenes for f in loso)
    assert np.array_equal(np.sort(np.concatenate([f.eval_idx for f in loso])), np.arange(9000))
    lotso = cal.design_leave_one_out(u, rule.TEST_SCENES, 0.05, GRID, True)
    assert len(lotso) == 5 and all(len(f.cal_scenes) == 4 for f in lotso)
    summ = evaluate.summarise_folds(u, loso)
    assert summ["pooled"]["n_units"] == 9000 and len(summ["folds"]) == 15
    pooled = cal.design_pooled(u, 0.05, GRID, True, n_splits=200)
    assert len(pooled) == 200 and cal.validity_check(pooled, 0.05)["smr"]["pass"]
    # scene-level CRC: n = 10 -> alpha >= 1/11; n = 14 -> alpha >= 1/15
    d10 = cal.design_scene_level(u, 0.05, GRID, False, "official")[0]
    assert not d10.thresholds[0].feasible and np.isneginf(d10.thresholds[0].t)
    assert cal.design_scene_level(u, 0.10, GRID, False, "official")[0].thresholds[0].feasible
    d14 = cal.design_scene_level(u, 0.05, GRID, False, "loso")
    assert all(not f.thresholds[0].feasible for f in d14)
    assert all(f.thresholds[0].feasible for f in cal.design_scene_level(u, 0.10, GRID, False, "loso"))


def test_ltt_is_never_less_conservative_than_crc_here():
    u = _synthetic_units(8)
    for alpha in rule.ALPHAS:
        c = cal.design_leave_one_out(u, rule.SCENES, alpha, GRID, True, "crc")
        l = cal.design_leave_one_out(u, rule.SCENES, alpha, GRID, True, "ltt")
        for fc, fl in zip(c, l):
            for g in (0, 1):
                assert fl.thresholds[g].t <= fc.thresholds[g].t


def test_nominal_keep():
    s = np.array([3.0, 4.75, 4.76, -np.inf])
    assert cal.nominal_keep(s, 1e-6).tolist() == [False, False, True, False]


def test_nan_scores_are_refused():
    with pytest.raises(ValueError):
        cal.Units(np.ones(3, int), np.array([1.0, np.nan, 2.0]), np.zeros(3, int), np.array([1, 1, 0]))


# ------------------------------------------------------------------ rule v2.0: always-kept units and gate G1 [A1]


def _ak_units(seed=13, N=4000, p_ak=0.08):
    """Exchangeable units with planted AK units (+inf), no-sea units (-inf) and two groups."""
    rng = np.random.default_rng(seed)
    group = (rng.random(N) < 0.3).astype(int)
    n_ships = np.where(rng.random(N) < 0.25, rng.integers(1, 3, N), 0)
    score = np.where(group == 1, rng.normal(1.5, 1.5, N), rng.normal(4.0, 1.0, N))
    score = np.where(n_ships > 0, score, rng.normal(0.0, 1.0, N))
    score[rng.random(N) < 0.02] = -np.inf  # no-sea units
    score[rng.random(N) < p_ak] = np.inf  # always kept
    return cal.Units(np.ones(N, int), score, group, n_ships)


@pytest.mark.s15(6)
def test_ak_units_never_calibrate_and_are_always_kept():
    """Section 15 (6): AK units are kept at every threshold and never enter calibration; the
    calibration equals that on the scorable units alone; no-sea units score -inf and stay in it."""
    u = _ak_units()
    ak = u.ak
    assert ak.sum() > 100 and np.array_equal(u.n_scorable, np.where(ak, 0, u.n_ships))
    sub = np.nonzero(~ak)[0]
    u_sub = cal.Units(u.scene[sub], u.score[sub], u.group[sub], u.n_ships[sub])
    for gw in (False, True):
        for a in rule.ALPHAS:
            thr = cal.calibrate(u, np.arange(u.n), a, GRID, gw)
            ref = cal.calibrate(u_sub, np.arange(u_sub.n), a, GRID, gw)
            for g in (cal.OPEN, cal.COASTAL):
                assert thr[g].t == ref[g].t and thr[g].n == ref[g].n
    # kept at the largest grid threshold, never skipped
    top = {g: cal.Threshold(float(GRID[-1]), 0, 0.05, "crc", True, 0, 0, 0) for g in (cal.OPEN, cal.COASTAL)}
    keep = cal.keep_units(u, np.arange(u.n), top)
    assert np.array_equal(keep, ak)
    sidx, missed = cal.ship_missed(u, np.arange(u.n), top)
    assert not missed[ak[u.ship_unit[sidx]]].any()
    s = evaluate.summarise(u, np.arange(u.n), keep, sidx, missed)
    assert s["smr"] == 1.0 and s["n_ship_bearing"] == int((u.n_ships[~ak] > 0).sum())
    assert s["kept"] == int(ak.sum()) and s["n_ak"] == int(ak.sum())
    assert s["n_ak_open_sea"] + s["n_ak_coastal"] == s["n_ak"]
    assert s["smr_all"] == pytest.approx(1 - (u.n_ships[ak] > 0).sum() / (u.n_ships > 0).sum())
    assert s["ship_weighted_miss"] == pytest.approx(1 - u.n_ships[ak].sum() / u.n_ships.sum())
    # LTT and scene-level weights use the same calibration units
    l1 = cal.calibrate(u, np.arange(u.n), 0.05, GRID, True, "ltt")
    l2 = cal.calibrate(u_sub, np.arange(u_sub.n), 0.05, GRID, True, "ltt")
    assert all(l1[g].t == l2[g].t for g in (cal.OPEN, cal.COASTAL))


@pytest.mark.s15(6)
def test_crc_validity_with_ak_units_and_smr_all_bound():
    """Design (c) with AK units: the mean SMR over scorable ship-bearing units stays <= alpha + 2 SE in
    both groups (group-wise CRC), and the SMR with AK units included never exceeds it."""
    u = _ak_units(14)
    alpha = 0.05
    rng = np.random.default_rng(15)
    res = []
    for _ in range(1500):
        perm = rng.permutation(u.n)
        c, e = perm[: u.n // 2], perm[u.n // 2 :]
        thr = cal.calibrate(u, c, alpha, GRID, groupwise=True)
        sidx, missed = cal.ship_missed(u, e, thr)
        s = evaluate.summarise(u, e, cal.keep_units(u, e, thr), sidx, missed)
        assert s["smr_all"] <= s["smr"] + 1e-12
        assert s["smr_all_open_sea"] <= s["smr_open_sea"] + 1e-12 and s["smr_all_coastal"] <= s["smr_coastal"] + 1e-12
        res.append(s)
    vc = cal.validity_check(res, alpha, groupwise=True)
    assert vc["gate_pass"] and vc["smr_coastal"]["pass"] and vc["smr_open_sea"]["pass"]
    assert vc["smr_coastal"]["mean"] > alpha - 0.02  # calibrated, not trivially conservative


@pytest.mark.s15(6)
def test_ak_cells_in_the_fractional_configuration():
    """Cells smaller than units: ships in AK cells leave the loss, L_u = misses among the other ships / n'_u;
    a unit whose ships all sit in AK cells is not a calibration unit."""
    #            unit 0: 3 ships, one in an AK cell; unit 1: 2 ships, both in AK cells; unit 2: 1 ship
    score = np.array([5.0, 5.0, 0.5])
    n = np.array([3, 2, 1])
    ship_unit = np.array([0, 0, 0, 1, 1, 2])
    ship_score = np.array([np.inf, 1.0, 3.0, np.inf, np.inf, 0.5])
    u = cal.Units(np.ones(3, int), score, np.zeros(3, int), n, None, ship_unit, ship_score)
    assert u.n_scorable.tolist() == [2, 0, 1] and not u.binary
    sc, w, nn = cal.atoms(u, np.arange(3))
    assert nn == 2 and sorted(sc.tolist()) == [0.5, 1.0, 3.0] and w.sum() == pytest.approx(2.0)
    thr = {g: cal.Threshold(2.0, 0, 0.05, "crc", True, 0, 0, 0) for g in (cal.OPEN, cal.COASTAL)}
    sidx, missed = cal.ship_missed(u, np.arange(3), thr)
    assert missed.tolist() == [False, True, False, False, False, True]
    s = evaluate.summarise(u, np.arange(3), cal.keep_units(u, np.arange(3), thr), sidx, missed)
    assert s["smr"] == pytest.approx((0.5 + 1.0) / 2) and s["n_ship_bearing"] == 2
    assert s["smr_all"] == pytest.approx((1 / 3 + 0 + 1) / 3) and s["n_ship_bearing_all"] == 3
    assert s["ship_weighted_miss"] == pytest.approx(2 / 6)


def test_g1_v2_insample_policy_hand_case():
    """G1 (v2): AK units kept; per group the largest grid t with in-sample SMR <= 0.02 over the scorable
    ship-bearing units; a group without such units is kept whole; no-sea units skipped unless t = -inf;
    kept fraction over all units."""
    # open sea: 100 scorable ship-bearing units with scores 1..100, 100 empty units at 0.5, 2 AK units,
    # 3 empty no-sea units. Coastal: only AK and empty units (no scorable ship-bearing unit).
    s_open = np.r_[np.arange(1.0, 101.0), np.full(100, 0.5), [np.inf, np.inf], [-np.inf] * 3]
    n_open = np.r_[np.ones(100, int), np.zeros(100, int), [1, 0], [0, 0, 0]]
    s_coast = np.r_[[np.inf, 7.0, -np.inf, 2.0]]
    n_coast = np.r_[[2, 0, 0, 0]]
    score = np.r_[s_open, s_coast]
    n = np.r_[n_open, n_coast]
    group = np.r_[np.zeros(s_open.size, int), np.ones(s_coast.size, int)]
    u = cal.Units(np.ones(score.size, int), score, group, n)
    pol = cal.insample_policy(u, np.arange(u.n), rule.G1_SMR, GRID, groupwise=True)
    # SMR <= 0.02 over 100 units allows 2 skipped: t = largest grid value <= 3.0 -> 3.0
    assert pol["open_sea"]["threshold"] == 3.0 and pol["open_sea"]["smr"] == pytest.approx(0.02)
    assert pol["open_sea"]["n_scorable_ship_bearing"] == 100
    assert np.isneginf(pol["coastal"]["threshold"]) and pol["coastal"]["n_scorable_ship_bearing"] == 0
    keep = pol["keep"]
    assert keep[: s_open.size].sum() == 98 + 2  # units 3..100 plus the 2 AK units; no-sea skipped
    assert keep[s_open.size :].all()  # coastal kept whole, the no-sea unit included
    assert pol["kept"] == 104 and pol["kept_fraction"] == pytest.approx(104 / u.n) and pol["n_ak"] == 3
    assert pol["open_sea"]["n_minus_inf"] == 3 and pol["coastal"]["n_minus_inf"] == 1
    # marginal (row-8 form): one threshold over all scorable ship-bearing units (here the same 100)
    m = cal.insample_policy(u, np.arange(u.n), rule.G1_SMR, GRID, groupwise=False)
    assert m["open_sea"]["threshold"] == m["coastal"]["threshold"] == 3.0
    assert m["keep"][s_open.size :].tolist() == [True, True, False, False]
    # a ship-bearing no-sea unit stays in calibration and counts as a miss
    u2 = cal.Units(np.ones(51, int), np.r_[np.arange(1.0, 51.0), -np.inf], np.zeros(51, int), np.ones(51, int))
    p2 = cal.insample_policy(u2, np.arange(51), 0.02, GRID, groupwise=True)
    assert p2["open_sea"]["threshold"] == 1.0  # 1 of 51 skipped (SMR 0.0196); a second miss would exceed 0.02


def test_lotso_bootstrap_recalibrates_on_scorable_units():
    from sarscreen import stats as st

    u0 = _synthetic_units(21)
    score = u0.score.copy()
    rng = np.random.default_rng(22)
    score[rng.random(u0.n) < 0.05] = np.inf
    u = u0.with_score(score)
    blocks = st._block_units(u, rule.TEST_SCENES)
    idx_by_scene = [np.concatenate(b) for b in blocks]
    for k in range(5):
        t = st._lotso_thresholds(u, idx_by_scene, k, 0.05, GRID, True)
        cal_idx = np.concatenate([idx_by_scene[s] for s in range(5) if s != k])
        for g in (cal.OPEN, cal.COASTAL):
            m = cal_idx[(u.n_ships[cal_idx] > 0) & ~u.ak[cal_idx] & (u.group[cal_idx] == g)]
            assert t[g] == cal.crc_binary_fast(u.score[m], 0.05, GRID)
    kept = st._lotso_kept(u, idx_by_scene, 0.05, GRID, True)
    masks = st.lotso_keep_masks(u, idx_by_scene, 0.05, GRID, True)
    assert all(m[u.ak[ev]].all() for m, ev in zip(masks, idx_by_scene))  # AK units count as kept
    assert kept[2] == pytest.approx(np.concatenate(masks).mean())
