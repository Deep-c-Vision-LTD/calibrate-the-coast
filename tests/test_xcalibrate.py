"""xView3 unit table, calibration designs and location-level CRC on synthetic data only
(ANALYSIS_RULE_v3.md sections 1, 2, 5, 6, 12 G1; section 15 tests (18) and (20)).

Test (18): the location-level CRC feasibility rule (n >= ceil(1/alpha) - 1, that is 49, 19 and 9, in
exact arithmetic, per alpha, form, fold and group; infeasible cases reported as such, with no
substitute threshold and no keep-all numbers). Test (20): designs (a), (b), (b'), (c), (d-b) and (d-a)
with explicit scene and location lists reproduce the version 2.0 synthetic results when every
location is one scene, also through the unit table.
"""

import dataclasses
from fractions import Fraction

import numpy as np
import pytest

from sarscreen import calibrate as cal
from sarscreen import evaluate as ev
from sarscreen import rule, rule_v3, xtypes
from sarscreen import xcalibrate as xc

CfarResult, GroupResult, SceneGeometry = xtypes.CfarResult, xtypes.GroupResult, xtypes.SceneGeometry
SceneLabels, SceneRecord, ValidityGrid = xtypes.SceneLabels, xtypes.SceneRecord, xtypes.ValidityGrid

GRID = rule_v3.threshold_grid("CFAR")
SEA_GRID = rule_v3.threshold_grid("SEA")


# ------------------------------------------------------------------ helpers


def _v2_grids(seed=7):
    """The version 2.0 synthetic scenes of tests/test_calibrate.py (_synthetic_units), as grids."""
    rng = np.random.default_rng(seed)
    per = {}
    for k in rule.SCENES:
        n = np.where(rng.random((20, 30)) < 0.2, rng.integers(1, 3, (20, 30)), 0)
        g = (rng.random((20, 30)) < 0.25).astype(int)
        s = rng.normal(3.0 - 1.0 * g, 1.0) + 2.0 * (n > 0) + rng.normal(0, 0.3)
        per[k] = {"score": s, "group": g, "n_ships": n}
    return per


def _v2_units(seed=7):
    return cal.build_units(_v2_grids(seed))


def _same_threshold(a, b):
    da, db = a.as_dict(), b.as_dict()
    assert da == db, (da, db)


def _same_folds(a, b, names=True, shift=0):
    """Equal folds; ``shift`` is added to a's scene keys (table index = v2 scene - 1)."""
    assert len(a) == len(b)
    for fa, fb in zip(a, b):
        if names:
            assert fa.name == fb.name
        assert tuple(k + shift for k in fa.cal_scenes) == tuple(fb.cal_scenes)
        assert tuple(k + shift for k in fa.eval_scenes) == tuple(fb.eval_scenes)
        for g in (cal.OPEN, cal.COASTAL):
            _same_threshold(fa.thresholds[g], fb.thresholds[g])
        for attr in ("eval_idx", "keep", "ship_idx", "missed"):
            np.testing.assert_array_equal(getattr(fa, attr), getattr(fb, attr))


def _per_scene_from_grid(score, group, n_ships, *, cfar=True, unit_mask=None, cx3=False):
    """A per_scene dict of build_unit_table from grids (no AK, no no-sea, f_land = f_off = 0)."""
    R, C = np.asarray(score).shape
    n = np.asarray(n_ships, dtype=np.int64)
    grp = np.asarray(group).astype(np.int8)
    return {
        "unit_mask": np.ones((R, C), bool) if unit_mask is None else unit_mask,
        "rblock_raw": xc._resampling_blocks_raw(R, C).astype(np.int32),
        "group": grp, "group_a": grp.copy(), "group_contour": None,
        "ak": np.zeros((R, C), bool), "no_sea": np.zeros((R, C), bool),
        "f_land": np.zeros((R, C)), "f_off": None if cx3 else np.zeros((R, C)),
        "n_ships": {"ship": n, "object": n + 1, "ship_low": n, "manual": np.zeros_like(n)},
        "scores": {("CFAR" if cfar else "CLS800"): np.asarray(score, dtype=np.float64)},
    }


def _v2_table(seed=7):
    """Unit table holding the version 2.0 synthetic scenes: 10 D scenes (v2 scenes 1-10), then 5 T
    scenes (v2 scenes 11-15), every cell a unit; table scene index = v2 scene - 1."""
    grids = _v2_grids(seed)
    ids = [f"s{k:02d}" for k in rule.SCENES]
    per = {f"s{k:02d}": _per_scene_from_grid(d["score"], d["group"], d["n_ships"]) for k, d in grids.items()}
    split = ["validation"] * 10 + ["public"] * 5
    sset = ["D"] * 10 + ["T"] * 5
    return xc.build_unit_table(ids, split, sset, per, {s: i + 1 for i, s in enumerate(ids)},
                               {s: "Adriatic" for s in ids}, {s: False for s in ids})


def _units(rows, block=None):
    """calibrate.Units from rows (scene, score, group, n_ships)."""
    a = np.array(rows, dtype=np.float64).reshape(-1, 4)
    return cal.Units(a[:, 0].astype(int), a[:, 1], a[:, 2].astype(int), a[:, 3].astype(int), block)


def _ref_location_crc(loc_scores, alpha, grid):
    """Independent location-level CRC (s5.5): loss of a location = mean of 1{s_u < t} over its scorable
    ship-bearing units (one ship each); t_hat = max{t : (sum_l L_l(t) + 1) / (n + 1) <= alpha}."""
    locs = [np.asarray(s, dtype=float) for s in loc_scores if len(s)]
    n = len(locs)
    if n == 0 or (n + 1) * Fraction(str(alpha)) < 1:
        return -np.inf
    L = np.array([(s[None, :] < grid[:, None]).mean(axis=1) for s in locs])
    ok = (L.sum(axis=0) + 1) / (n + 1) <= alpha + 1e-12
    return float(grid[ok].max())


# ------------------------------------------------------------------ s15 test (18): feasibility rule


@pytest.mark.s15(18)
@pytest.mark.parametrize("alpha, n_min", [(0.02, 49), (0.05, 19), (0.10, 9)])
def test_s15_18_feasibility_boundaries(alpha, n_min):
    assert rule_v3.LOCATION_CRC_MIN_N[alpha] == n_min
    assert not xc.location_crc_feasible(n_min - 1, alpha)
    assert xc.location_crc_feasible(n_min, alpha)
    assert xc.location_crc_feasible(n_min + 30, alpha)
    assert not xc.location_crc_feasible(0, alpha)
    assert xc.location_crc_feasible(np.int64(n_min), np.float64(alpha))  # numpy scalars read as written


@pytest.mark.s15(18)
def test_s15_18_feasibility_exact_arithmetic():
    """n >= ceil(1/alpha) - 1 equals (n + 1) alpha >= 1 in exact arithmetic for every n, and agrees with
    the feasibility calibrate.crc reports for n calibration atoms."""
    for alpha in rule_v3.ALPHAS + (0.07, 0.3, 1 / 3):
        a = Fraction(str(alpha))
        for n in range(0, 120):
            want = (n + 1) * a >= 1
            assert xc.location_crc_feasible(n, alpha) == want
            if alpha in rule_v3.ALPHAS:
                th = cal.crc(np.arange(n, dtype=float), np.ones(n), n, alpha, GRID)
                assert th.feasible == want
    with pytest.raises(ValueError):
        xc.location_crc_feasible(-1, 0.05)
    with pytest.raises(ValueError):
        xc.location_crc_feasible(19.5, 0.05)
    with pytest.raises(ValueError):
        xc.location_crc_feasible(True, 0.05)
    with pytest.raises(ValueError):
        xc.location_crc_feasible(5, 1.0)


def _feasibility_scenario():
    """25 locations; locations 1 and 2 hold two scenes each. Every location has open-sea scorable
    ship-bearing units and one empty coastal unit; coastal scorable ship-bearing units only in locations
    1 to 19; location 25's only coastal ship-bearing unit is AK (+inf), so it is not a calibration
    location of the coastal group. Scenes keyed 0..26."""
    rng = np.random.default_rng(31)
    location, rows, k = {}, [], 0
    for lid in range(1, 26):
        for _ in range(2 if lid in (1, 2) else 1):
            location[k] = lid
            for _ in range(4):
                rows.append((k, rng.normal(4.0, 1.0), cal.OPEN, int(rng.integers(1, 3))))
            rows.append((k, rng.normal(1.0, 1.0), cal.OPEN, 0))
            rows.append((k, rng.normal(2.0, 1.0), cal.COASTAL, 0))
            if lid <= 19:
                for _ in range(2):
                    rows.append((k, rng.normal(3.0, 1.0), cal.COASTAL, 1))
            if lid == 25:
                rows.append((k, np.inf, cal.COASTAL, 2))
            k += 1
    return _units(rows), location, tuple(range(k))


@pytest.mark.s15(18)
def test_s15_18_feasibility_per_fold_and_group_d_b():
    u, location, scenes = _feasibility_scenario()
    folds = xc.design_d_b(u, location, scenes, 0.05, GRID, groupwise=True)
    assert [f.fold.name for f in folds] == [f"holdout_{l:02d}" for l in range(1, 26)]
    for lf in folds:
        lid = int(lf.fold.name[-2:])
        assert lf.n[cal.OPEN] == 24 and lf.feasible[cal.OPEN]
        expect_c = 18 if lid <= 19 else 19
        assert lf.n[cal.COASTAL] == expect_c and lf.feasible[cal.COASTAL] == (expect_c >= 19)
        assert lf.status(cal.COASTAL) == ("feasible" if expect_c >= 19 else "infeasible with 18 locations")
        # the thresholds stay as calibrate.crc gives them (no substitute is invented here)
        assert lf.fold.thresholds[cal.COASTAL].feasible == lf.feasible[cal.COASTAL]
        if not lf.feasible[cal.COASTAL]:
            assert np.isneginf(lf.fold.thresholds[cal.COASTAL].t)
    # marginal form: n counts every other location with a scorable ship-bearing unit (24)
    marg = xc.design_d_b(u, location, scenes, 0.05, GRID, groupwise=False)
    assert all(lf.n == {None: 24} and lf.feasible == {None: True} for lf in marg)
    # per alpha: 0.02 needs 49 (none feasible); 0.10 needs 9 (all feasible)
    assert not any(any(lf.feasible.values()) for lf in xc.design_d_b(u, location, scenes, 0.02, GRID, True))
    assert all(all(lf.feasible.values()) for lf in xc.design_d_b(u, location, scenes, 0.10, GRID, True))


@pytest.mark.s15(18)
def test_s15_18_location_thresholds_match_independent_reference():
    u, location, scenes = _feasibility_scenario()
    folds = xc.design_d_b(u, location, scenes, 0.10, GRID, groupwise=True)
    loc_of_unit = np.array([location[int(k)] for k in u.scene])
    for lf in folds[:4] + folds[-3:]:
        lid = int(lf.fold.name[-2:])
        for g in (cal.OPEN, cal.COASTAL):
            per_loc = []
            for other in range(1, 26):
                if other == lid:
                    continue
                m = (loc_of_unit == other) & (u.group == g) & (u.n_ships > 0) & ~np.isposinf(u.score)
                per_loc.append(u.score[m])
            assert lf.fold.thresholds[g].t == _ref_location_crc(per_loc, 0.10, GRID)


@pytest.mark.s15(18)
def test_s15_18_summary_reports_no_keep_all_numbers():
    u, location, scenes = _feasibility_scenario()
    folds = xc.design_d_b(u, location, scenes, 0.05, GRID, groupwise=True)
    s = xc.summarise_location_folds(u, folds, groupwise=True)
    co = s["groups"]["coastal"]
    assert co["n_feasible"] == 6 and co["feasible_text"] == "6 of 25 folds feasible"
    assert co["feasible_folds"] == [f"holdout_{l:02d}" for l in range(20, 26)]
    # the feasible coastal folds hold out locations without scorable coastal ship-bearing units
    assert co["smr"] is None and co["n_scorable_ship_bearing"] == 0
    feasible_folds = [lf.fold for lf in folds if lf.feasible[cal.COASTAL]]
    gmask = [u.group[f.eval_idx] == cal.COASTAL for f in feasible_folds]
    kept = sum(int(f.keep[m].sum()) for f, m in zip(feasible_folds, gmask))
    tot = sum(int(m.sum()) for m in gmask)
    assert co["n_units"] == tot == 6 + 1 and co["kept_fraction"] == pytest.approx(kept / tot)  # 25 has an AK unit
    op = s["groups"]["open_sea"]
    assert op["n_feasible"] == 25 and op["feasible_text"] == "25 of 25 folds feasible"
    pooled = ev.summarise_folds(u, [lf.fold for lf in folds])["pooled"]  # every open-sea fold is feasible
    assert op["smr"] == pytest.approx(pooled["smr_open_sea"]) and op["n_scorable_ship_bearing"] == pooled[
        "n_ship_bearing_open_sea"]
    assert op["kept_fraction"] == pytest.approx(pooled["kept_fraction_open_sea"])
    assert s["all"]["n_feasible"] == 6
    for row in s["folds"]:
        lid = int(row["fold"][-2:])
        assert set(row["open_sea"]) >= {"threshold", "smr", "kept_fraction"}
        if lid <= 19:
            assert row["coastal"] == {"status": "infeasible with 18 locations"}
            assert set(row["all"]) == {"status"} and "infeasible with 18 locations" in row["all"]["status"]
            assert row["status"] == {"open_sea": "feasible", "coastal": "infeasible with 18 locations"}
        else:
            assert np.isfinite(row["coastal"]["threshold"]) and "kept_fraction" in row["all"]
    # marginal form summary: one status per fold, the same for both groups
    sm = xc.summarise_location_folds(u, xc.design_d_b(u, location, scenes, 0.02, GRID, False), groupwise=False)
    assert sm["groups"]["open_sea"]["n_feasible"] == sm["groups"]["coastal"]["n_feasible"] == 0
    assert sm["groups"]["open_sea"]["smr"] is None and sm["all"]["kept_fraction"] is None
    assert sm["folds"][0]["open_sea"] == {"status": "infeasible with 24 locations"}
    with pytest.raises(ValueError):  # form mismatch
        xc.summarise_location_folds(u, folds, groupwise=False)


@pytest.mark.s15(18)
def test_s15_18_d_a_hand_case_location_loss_weights():
    """D: 19 locations. Location 1: units 1.0 and 200 (one scene); location 2: units 2.0 and 2.5 in
    two scenes; locations 3..19: one unit each at 10..26. alpha = 0.10, n = 19: sum of location losses
    <= 1 holds up to t = 2.5 (L_1 = 0.5, L_2 = 0.5), so t_hat = 2.5; unit-level CRC on the 21 units
    (k = floor(0.1 * 22 - 1) = 1) gives the second smallest score, 2.0. alpha = 0.05: t_hat = 1.0
    (no loss allowed); alpha = 0.02: n = 19 < 49, infeasible."""
    rows = [(0, 1.0, 0, 1), (0, 200.0, 0, 1), (1, 2.0, 0, 1), (2, 2.5, 0, 1)]
    location = {0: 1, 1: 2, 2: 2}
    for j in range(17):
        rows.append((3 + j, 10.0 + j, 0, 1))
        location[3 + j] = 3 + j
    t_scores = [0.5, 1.5, 2.4, 2.6, 3.0]
    rows += [(20, s, 0, 1) for s in t_scores]
    location[20] = 2  # a T scene at a revisited location
    u = _units(rows)
    D, T = tuple(range(20)), (20,)
    lf = xc.design_d_a(u, location, D, T, 0.10, GRID, groupwise=False)[0]
    assert lf.n == {None: 19} and lf.feasible == {None: True}
    assert lf.fold.thresholds[cal.OPEN].t == 2.5 and lf.fold.name == "d_to_t"
    assert lf.fold.keep.tolist() == [False, False, False, True, True]
    assert lf.fold.missed.tolist() == [True, True, True, False, False]
    assert xc.design_a(u, 0.10, GRID, False, D, T)[0].thresholds[cal.OPEN].t == 2.0
    assert xc.design_d_a(u, location, D, T, 0.05, GRID, False)[0].fold.thresholds[cal.OPEN].t == 1.0
    lf02 = xc.design_d_a(u, location, D, T, 0.02, GRID, False)[0]
    assert lf02.feasible == {None: False} and lf02.status(None) == "infeasible with 19 locations"
    s = xc.summarise_location_folds(u, [lf02], groupwise=False)
    assert s["folds"][0]["open_sea"] == {"status": "infeasible with 19 locations"}
    assert s["all"]["kept_fraction"] is None and s["groups"]["open_sea"]["smr"] is None
    with pytest.raises(ValueError):
        xc.design_d_a(u, location, D, (0,), 0.10, GRID, False)  # overlapping lists


def test_location_units_copy():
    u = _units([(3, 1.0, 0, 1), (3, np.inf, 1, 2), (5, 2.0, 1, 0), (7, -np.inf, 0, 1)], block=np.array([0, 0, 1, 0]))
    lu = xc.location_units(u, {3: 2, 5: 2, 7: 1})
    assert lu.scene.tolist() == [2, 2, 2, 1]
    for attr in ("score", "group", "n_ships", "block", "ship_unit", "ship_score", "n_scorable"):
        np.testing.assert_array_equal(getattr(lu, attr), getattr(u, attr))
    with pytest.raises(KeyError):
        xc.location_units(u, {3: 1, 5: 1})
    with pytest.raises(ValueError):
        xc.location_units(u, {3: 0, 5: 1, 7: 1})  # IDs start at 1


# ------------------------------------------------------------------ s15 test (20): v2 reproduction


@pytest.mark.s15(20)
@pytest.mark.parametrize("method", ["crc", "ltt"])
def test_s15_20_design_a_reproduces_v2(method):
    u = _v2_units()
    for alpha in rule_v3.ALPHAS:
        for gw in (False, True):
            ours = xc.design_a(u, alpha, GRID, gw, rule.TRAIN_SCENES, rule.TEST_SCENES, method)
            _same_folds(ours, cal.design_official(u, alpha, GRID, gw, method))
    with pytest.raises(ValueError):
        xc.design_a(u, 0.05, GRID, True, (1, 2, 11), rule.TEST_SCENES)


@pytest.mark.s15(20)
@pytest.mark.parametrize("method", ["crc", "ltt"])
def test_s15_20_designs_b_and_bprime_reproduce_v2(method):
    u = _v2_units(8)
    ident = {k: k for k in rule.SCENES}
    for alpha in rule_v3.ALPHAS:
        for gw in (False, True):
            _same_folds(xc.design_location_out(u, ident, rule.SCENES, alpha, GRID, gw, method),
                        cal.design_leave_one_out(u, rule.SCENES, alpha, GRID, gw, method))
            _same_folds(xc.design_location_out(u, ident, rule.TEST_SCENES, alpha, GRID, gw, method),
                        cal.design_leave_one_out(u, rule.TEST_SCENES, alpha, GRID, gw, method))


@pytest.mark.s15(20)
def test_s15_20_design_c_reproduces_v2():
    u = _v2_units(9)
    for gw in (False, True):
        ours = xc.design_c(u, 0.05, GRID, gw, seeds=range(25))
        theirs = cal.design_pooled(u, 0.05, GRID, gw, n_splits=25)
        assert ours == theirs
        assert xc.gate_v(ours, 0.05, gw) == cal.validity_check(theirs, 0.05, groupwise=gw)
    shuffled = cal.Units(u.scene[::-1], u.score[::-1], u.group[::-1], u.n_ships[::-1])
    with pytest.raises(ValueError):
        xc.design_c(shuffled, 0.05, GRID, True, seeds=range(2))


@pytest.mark.s15(20)
def test_s15_20_design_d_reproduces_v2_scene_level():
    u = _v2_units(10)
    ident = {k: k for k in rule.SCENES}
    for alpha in rule_v3.ALPHAS:
        for gw in (False, True):
            ours = xc.design_d_b(u, ident, rule.SCENES, alpha, GRID, gw)
            _same_folds([lf.fold for lf in ours], cal.design_scene_level(u, alpha, GRID, gw, "loso"))
            off = xc.design_d_a(u, ident, rule.TRAIN_SCENES, rule.TEST_SCENES, alpha, GRID, gw)
            _same_folds([lf.fold for lf in off], cal.design_scene_level(u, alpha, GRID, gw, "official"), names=False)
            # n = 14 (LOSO) and n = 10 (official): feasible only at alpha = 0.10 (n >= 9)
            assert all(set(lf.feasible.values()) == {alpha == 0.10} for lf in ours + off)
            assert all(set(lf.n.values()) == {14} for lf in ours) and set(off[0].n.values()) == {10}
    # the v2 scene-level LOSO folds also come out of design_location_out(scene_level=True)
    _same_folds(xc.design_location_out(u, ident, rule.SCENES, 0.10, GRID, True, scene_level=True),
                cal.design_scene_level(u, 0.10, GRID, True, "loso"))


@pytest.mark.s15(20)
def test_s15_20_unit_table_round_trip_and_designs():
    """The v2 synthetic scenes through build_unit_table and units_for give the v2 Units (scene index
    = v2 scene - 1), and the designs with explicit lists give the v2 folds on them."""
    table = _v2_table()
    u2 = _v2_units()
    u, rows = xc.units_for(table, "CFAR")
    np.testing.assert_array_equal(rows, np.arange(9000))
    np.testing.assert_array_equal(u.scene, u2.scene - 1)
    for attr in ("score", "group", "n_ships", "block"):
        np.testing.assert_array_equal(getattr(u, attr), getattr(u2, attr))
    D, T = table.scene_indices("D"), table.scene_indices("T")
    assert D == tuple(range(10)) and T == tuple(range(10, 15))
    loc = table.location_map()
    for gw in (False, True):
        a = xc.design_a(u, 0.05, GRID, gw, D, T)
        _same_folds(a, cal.design_official(u2, 0.05, GRID, gw), shift=1)
        b = xc.design_location_out(u, loc, D + T, 0.05, GRID, gw)
        _same_folds(b, cal.design_leave_one_out(u2, rule.SCENES, 0.05, GRID, gw), names=False, shift=1)
        bp = xc.design_location_out(u, loc, T, 0.05, GRID, gw, method="ltt")
        _same_folds(bp, cal.design_leave_one_out(u2, rule.TEST_SCENES, 0.05, GRID, gw, "ltt"), names=False, shift=1)
        db = xc.design_d_b(u, loc, D + T, 0.10, GRID, gw)
        _same_folds([lf.fold for lf in db], cal.design_scene_level(u2, 0.10, GRID, gw, "loso"), names=False, shift=1)
        assert xc.design_c(u, 0.05, GRID, gw, seeds=range(5)) == [
            {**s, "seed": s["seed"]} for s in cal.design_pooled(u2, 0.05, GRID, gw, n_splits=5)]
    assert table.n_blocks_of_scene().tolist() == [24] * 15


# ------------------------------------------------------------------ designs with multi-scene locations


def test_design_location_out_groups_scenes_of_a_location():
    rng = np.random.default_rng(5)
    per = {}
    location = {0: 2, 1: 1, 2: 2, 3: 3, 4: 1, 5: 4}
    rows = []
    for k in location:
        for _ in range(60):
            n = int(rng.random() < 0.3)
            g = int(rng.random() < 0.3)
            rows.append((k, rng.normal(2.0 - g, 1.0) + 2 * n, g, n))
    u = _units(rows)
    folds = xc.design_location_out(u, location, range(6), 0.10, GRID, True)
    assert [f.name for f in folds] == ["holdout_01", "holdout_02", "holdout_03", "holdout_04"]
    assert [f.eval_scenes for f in folds] == [(1, 4), (0, 2), (3,), (5,)]
    assert folds[0].cal_scenes == (0, 2, 3, 5)
    for f in folds:
        cal_idx = np.nonzero(np.isin(u.scene, f.cal_scenes))[0]
        thr = cal.calibrate(u, cal_idx, 0.10, GRID, True)
        assert all(f.thresholds[g].t == thr[g].t for g in (0, 1))
        np.testing.assert_array_equal(f.eval_idx, np.nonzero(np.isin(u.scene, f.eval_scenes))[0])
    assert np.array_equal(np.sort(np.concatenate([f.eval_idx for f in folds])), np.arange(u.n))
    # (b'): only the listed scenes calibrate and evaluate; one location -> nothing to calibrate on
    bp = xc.design_location_out(u, location, (0, 2, 3), 0.10, GRID, True)
    assert [f.name for f in bp] == ["holdout_02", "holdout_03"] and bp[0].cal_scenes == (3,)
    one = xc.design_location_out(u, location, (0, 2), 0.10, GRID, True)
    assert len(one) == 1 and not one[0].thresholds[0].feasible and one[0].keep.all()
    with pytest.raises(KeyError):
        xc.design_location_out(u, {0: 1}, (0, 1), 0.10, GRID, True)
    with pytest.raises(ValueError):
        xc.design_location_out(u, location, (0, 0, 1), 0.10, GRID, True)


# ------------------------------------------------------------------ unit table


def test_build_unit_table_partial_resampling_blocks_and_compaction():
    """R = 7, C = 8 cells: raw resampling blocks ((r-1)//5) * 2 + (c-1)//5 in {0, 1, 2, 3}, partial at the
    bottom and right (s1). A no-data wedge removes every unit of raw block 1 (rows 1-5, columns 6-8) and
    part of raw block 2; compaction maps the raw IDs {0, 2, 3} that hold units to 0, 1, 2."""
    R, C = 7, 8
    um = np.ones((R, C), bool)
    um[0:5, 5:8] = False
    um[5:7, 0:2] = False
    rng = np.random.default_rng(0)
    d = _per_scene_from_grid(rng.normal(size=(R, C)), np.zeros((R, C), int), np.ones((R, C), int), unit_mask=um)
    t = xc.build_unit_table(["a"], ["validation"], ["D"], {"a": d}, {"a": 1}, {"a": "Norway"}, {"a": False})
    rr, cc = np.nonzero(um)
    np.testing.assert_array_equal(t.r, rr + 1)
    np.testing.assert_array_equal(t.c, cc + 1)
    raw = (rr // 5) * 2 + cc // 5
    np.testing.assert_array_equal(t.rblock_raw, raw)
    assert set(raw.tolist()) == {0, 2, 3}
    np.testing.assert_array_equal(t.rblock, np.searchsorted([0, 2, 3], raw))
    assert t.n_units == um.sum() == 56 - 15 - 4 and t.n_blocks_of_scene().tolist() == [3]
    assert t.r.dtype == np.int32 and t.rblock.dtype == np.int64 and t.n_ships["ship"].dtype == np.int64
    assert t.scores["CFAR"].dtype == np.float64 and t.group.dtype == np.int8


def _validity_from_plane(vv, geom):
    """Local reference (tests only): block valid counts on the padded grid, N, unit mask (s1, s3)."""
    pad = np.full((geom.Hp, geom.Wp), np.nan, np.float32)
    pad[: geom.H, : geom.W] = vv
    b = geom.block
    cnt = np.isfinite(pad).reshape(geom.block_rows, b, geom.block_cols, b).sum(axis=(1, 3)).astype(np.int32)
    N = cnt < rule_v3.NODATA_BLOCK_MIN_VALID
    q = geom.unit // b
    unit_mask = (~N).reshape(geom.R, q, geom.C, q).any(axis=(1, 3))
    return ValidityGrid(cnt, N, unit_mask, xc._resampling_blocks_raw(geom.R, geom.C).astype(np.int32))


def test_build_unit_table_from_scene_with_no_data_wedge_and_odd_size():
    """H = 150, W = 200 (not multiples of the 32 px synthetic cell): padded to 160 x 224, R = 5, C = 7;
    a no-data wedge on the right removes the whole raw resampling block 1 (columns 6-7)."""
    geom = SceneGeometry("syn", "public", 150, 200, (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0), 32633, unit=32)
    assert (geom.Hp, geom.Wp, geom.R, geom.C) == (160, 224, 5, 7)
    yy, xx = np.mgrid[0:150, 0:200]
    vv = np.where(xx > 150 - 0.4 * yy, np.nan, -20.0).astype(np.float32)
    vv[xx >= 160] = np.nan
    v = _validity_from_plane(vv, geom)
    assert not v.unit_mask[:, 5:].any() and v.unit_mask[4, 0]  # bottom row survives the 10 padded rows
    R, C = geom.R, geom.C
    d = _per_scene_from_grid(np.zeros((R, C)), np.zeros((R, C), int), np.zeros((R, C), int),
                             unit_mask=v.unit_mask)
    d["rblock_raw"] = v.rblock_raw
    t = xc.build_unit_table(["syn"], ["public"], ["T"], {"syn": d}, {"syn": 3}, {"syn": "Iceland"}, {"syn": False})
    assert t.n_units == int(v.unit_mask.sum()) and set(t.rblock_raw.tolist()) == {0}
    assert t.rblock.tolist() == [0] * t.n_units and t.location_map() == {0: 3}


def _two_scene_table(cx3_second=True, contour_first=True):
    rng = np.random.default_rng(3)
    d1 = _per_scene_from_grid(rng.normal(size=(3, 4)), (rng.random((3, 4)) < 0.5).astype(int),
                              rng.integers(0, 2, (3, 4)))
    d1["scores"]["SEA"] = 1.0 - d1["f_land"]
    d1["scores"]["SEA_O"] = 1.0 - d1["f_off"]
    if contour_first:
        d1["group_contour"] = np.ones((3, 4), np.int8)
    d2 = _per_scene_from_grid(rng.normal(size=(2, 2)), np.ones((2, 2), int), np.ones((2, 2), int), cx3=cx3_second)
    d2["scores"]["SEA"] = 1.0 - d2["f_land"]
    um = np.zeros((2, 2), bool)
    d3 = _per_scene_from_grid(np.zeros((2, 2)), np.zeros((2, 2), int), np.zeros((2, 2), int), unit_mask=um)
    return xc.build_unit_table(["v1", "p1", "p2"], ["validation", "public", "public"], ["D", "T", "T"],
                               {"v1": d1, "p1": d2, "p2": d3}, {"v1": 1, "p1": 1, "p2": 2},
                               {"v1": "Adriatic", "p1": "Adriatic", "p2": "Norway"},
                               {"v1": False, "p1": cx3_second, "p2": False})


def test_units_for_sea_o_and_c_x3_scenes():
    t = _two_scene_table()
    assert t.n_units == 12 + 4 and t.n_blocks_of_scene().tolist() == [1, 1, 0]
    assert np.isnan(t.f_off[12:]).all() and np.isnan(t.scores["SEA_O"][12:]).all()
    assert t.group_contour[:12].tolist() == [1] * 12 and t.group_contour[12:].tolist() == [-1] * 4
    u, rows = xc.units_for(t, "SEA_O")  # undefined on the C-X3 scene: dropped
    np.testing.assert_array_equal(rows, np.arange(12))
    with pytest.raises(ValueError):
        xc.units_for(t, "SEA_O", scenes=(0, 1))  # an explicit list never drops a scene silently
    u, rows = xc.units_for(t, "SEA_O", scenes=(0, 1), exclude_cx3=True)  # row 4o
    np.testing.assert_array_equal(rows, np.arange(12))
    u, rows = xc.units_for(t, "SEA", scenes=(1,))
    np.testing.assert_array_equal(rows, np.arange(12, 16))
    np.testing.assert_array_equal(u.scene, [1] * 4)
    np.testing.assert_array_equal(u.block, [0] * 4)
    with pytest.raises(ValueError):
        xc.units_for(t, "SEA", grouping="contour")  # p1 has no contour file
    uc, _ = xc.units_for(t, "SEA", grouping="contour", scenes=(0,))
    assert uc.group.tolist() == [1] * 12
    ua, _ = xc.units_for(t, "SEA", grouping="rule_a", ship_set="object")
    np.testing.assert_array_equal(ua.n_ships, t.n_ships["object"])
    with pytest.raises(KeyError):
        xc.units_for(t, "CLS800")
    with pytest.raises(KeyError):
        xc.units_for(t, "SEA", ship_set="low")
    with pytest.raises(ValueError):
        xc.units_for(t, "SEA", scenes=(3,))
    with pytest.raises(ValueError):
        xc.units_for(t, "SEA", grouping="rule_b")
    # a score defined on part of a scene (only possible by editing a table) is refused
    bad = dict(t.scores)
    bad["SEA"] = t.scores["SEA"].copy()
    bad["SEA"][0] = np.nan
    with pytest.raises(ValueError):
        xc.units_for(dataclasses.replace(t, scores=bad), "SEA")


def test_units_for_learned_screen_outside_its_scenes():
    rng = np.random.default_rng(4)
    dd = _per_scene_from_grid(rng.normal(size=(2, 3)), np.zeros((2, 3), int), np.ones((2, 3), int))
    dt = _per_scene_from_grid(rng.normal(size=(2, 3)), np.zeros((2, 3), int), np.ones((2, 3), int))
    dt["scores"]["CLS800"] = rng.normal(size=(2, 3))
    t = xc.build_unit_table(["d", "t"], ["validation", "public"], ["D", "T"], {"d": dd, "t": dt},
                            {"d": 1, "t": 2}, {"d": "Norway", "t": "Norway"}, {"d": False, "t": False})
    u, rows = xc.units_for(t, "CLS800")
    np.testing.assert_array_equal(rows, np.arange(6, 12))
    with pytest.raises(ValueError):
        xc.units_for(t, "CLS800", scenes=(0, 1))


def _ok_scene(R=2, C=3):
    d = _per_scene_from_grid(np.arange(R * C, dtype=float).reshape(R, C), np.zeros((R, C), int),
                             np.ones((R, C), int))
    return d


def _build(d, sset="D", split="validation", cx3=False):
    return xc.build_unit_table(["x"], [split], [sset], {"x": d}, {"x": 1}, {"x": "Norway"}, {"x": cx3})


@pytest.mark.parametrize("mutate, kwargs", [
    (lambda d: d["rblock_raw"].__setitem__((0, 0), 5), {}),
    (lambda d: d.__setitem__("group", np.full((2, 3), 2, np.int8)), {}),
    (lambda d: d.__setitem__("group_contour", np.full((2, 3), -1, np.int8)), {}),
    (lambda d: d.__setitem__("f_land", np.full((2, 3), 1.5)), {}),
    (lambda d: d.__setitem__("f_off", None), {}),  # f_off missing on a non-C-X3 scene
    (lambda d: None, {"cx3": True}),  # f_off present on a C-X3 scene
    (lambda d: d["ak"].__setitem__((0, 0), True), {}),  # AK unit whose S-CFAR score is finite
    (lambda d: (d["ak"].__setitem__((0, 0), True), d["no_sea"].__setitem__((0, 0), True)), {}),
    (lambda d: d["scores"].__setitem__("CLS800", np.full((2, 3), np.inf)), {}),  # +inf outside S-CFAR
    (lambda d: d["scores"].__setitem__("CFAR", np.where(np.eye(2, 3, dtype=bool), np.nan, 1.0)), {}),
    (lambda d: d["scores"].__setitem__("ORACLE", np.zeros((2, 3))), {}),  # S-ORACLE must be n_u
    (lambda d: d["scores"].__setitem__("NOPE", np.zeros((2, 3))), {}),
    (lambda d: d["n_ships"].__setitem__("manual", np.full((2, 3), 2)), {}),  # manual > ship
    (lambda d: d["n_ships"].pop("manual"), {}),
    (lambda d: d["n_ships"].__setitem__("any", np.ones((2, 3), int)), {}),
    (lambda d: d["n_ships"].__setitem__("ship", np.full((2, 3), -1)), {}),
    (lambda d: d.__setitem__("f_land", np.zeros((3, 3))), {}),  # wrong shape
    (lambda d: d.__setitem__("unit_mask", np.ones((2, 3), np.int8)), {}),
    (lambda d: d.__setitem__("extra", 1), {}),
    (lambda d: None, {"split": "public"}),  # a D scene from the public split
])
def test_build_unit_table_refusals(mutate, kwargs):
    d = _ok_scene()
    mutate(d)
    with pytest.raises(ValueError):
        _build(d, **kwargs)


def test_build_unit_table_consistent_cfar_flags_and_order_rules():
    d = _ok_scene()
    d["ak"][0, 1] = True
    d["no_sea"][1, 2] = True
    s = d["scores"]["CFAR"]
    s[0, 1], s[1, 2] = np.inf, -np.inf
    t = _build(d)
    assert t.ak.tolist() == [False, True, False, False, False, False]
    assert t.no_sea.tolist() == [False, False, False, False, False, True]
    u, _ = xc.units_for(t, "CFAR")
    assert u.ak.tolist() == t.ak.tolist()
    ok = _ok_scene()
    with pytest.raises(ValueError):  # T before D
        xc.build_unit_table(["t", "d"], ["public", "validation"], ["T", "D"], {"t": ok, "d": _ok_scene()},
                            {"t": 1, "d": 1}, {"t": "", "d": ""}, {"t": False, "d": False})
    with pytest.raises(ValueError):  # missing location
        xc.build_unit_table(["d"], ["validation"], ["D"], {"d": ok}, {}, {"d": ""}, {"d": False})
    with pytest.raises(ValueError):  # location ID 0
        xc.build_unit_table(["d"], ["validation"], ["D"], {"d": ok}, {"d": 0}, {"d": ""}, {"d": False})
    with pytest.raises(ValueError):  # per_scene for an unlisted scene
        xc.build_unit_table(["d"], ["validation"], ["D"], {"d": ok, "e": ok}, {"d": 1}, {"d": ""}, {"d": False})
    with pytest.raises(ValueError):
        xc.build_unit_table(["d", "d"], ["validation"] * 2, ["D"] * 2, {"d": ok}, {"d": 1}, {"d": ""}, {"d": False})


def _scene_record(cx3=False, contour=True):
    geom = SceneGeometry("S1", "validation", 100, 130, (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0), 32633,
                         unit=32)
    R, C = geom.R, geom.C  # 4, 5
    vg = ValidityGrid(np.full((geom.block_rows, geom.block_cols), 256, np.int32),
                      np.zeros((geom.block_rows, geom.block_cols), bool), np.ones((R, C), bool),
                      xc._resampling_blocks_raw(R, C).astype(np.int32))
    vg.unit_mask[0, 0] = False
    f_land = np.zeros((R, C))
    f_land[0, :] = 0.5
    f_off = None if cx3 else np.where(f_land > 0, 0.25, 0.0)
    grp = (f_land > 0).astype(np.int8)
    gr = GroupResult(grp, grp.copy(), None if cx3 else grp.copy(), grp.copy() if contour else None, f_land, f_off,
                     None, "cx3_contour" if cx3 else "rule_b", cx3, "missing" if cx3 else None)
    ak = np.zeros((R, C), bool)
    ak[1, 1] = True
    no_sea = np.zeros((R, C), bool)
    no_sea[0, 1] = True
    base = np.arange(R * C, dtype=float).reshape(R, C)
    sc = np.where(ak, np.inf, np.where(no_sea, -np.inf, base))
    cf = CfarResult({}, np.zeros_like(vg.N), np.ones_like(vg.N), np.ones((R, C), np.int64), np.ones((R, C), np.int64),
                    ak, no_sea, {"CFAR": sc, "CFAR_VV": sc - 1, "CFAR_VH": sc + 1, "CFAR_DB": sc * 2})
    ship = np.zeros((R, C), np.int32)
    ship[2, 3] = 2
    ship[1, 1] = 1
    counts = {"ship": ship, "object": ship + 1, "ship_low": ship, "manual": (ship > 1).astype(np.int32),
              "any": ship + 1}
    lab = SceneLabels("S1", *[np.zeros(0)] * 10, sets={}, counts=counts)
    return SceneRecord(geom, (0.0, 0.0, 1.0, 1.0), "Norway", vg, True, True, True, groups=gr, cfar=cf, labels=lab)


def _sea_record(land, off):
    """The scene of _scene_record with these counts of land blocks of 2,500 (f_land, f_off) in its first units."""
    rec = _scene_record()
    f_land, f_off = np.zeros(20), np.zeros(20)
    f_land[:len(land)], f_off[:len(off)] = np.asarray(land) / 2500.0, np.asarray(off) / 2500.0
    return dataclasses.replace(rec, groups=dataclasses.replace(rec.groups, f_land=f_land.reshape(4, 5),
                                                               f_off=f_off.reshape(4, 5)))


def test_the_sea_scores_compare_with_the_grid_as_the_exact_numbers_do():
    """s4 and s5.1 (DEC27 item 4): s_u = 1 - f_land,u is (2,500 - land blocks) / 2,500 and the grid is j / 1,000. For
    every one of the 2,501 possible scores and every grid value the comparison of the stored floats is that of the
    integers 2 (2,500 - k) >= 5 j; 1.0 - f_land without the rounding is wrong for some of them."""
    grid = SEA_GRID[1:]
    assert grid.size == 1001 and np.isneginf(SEA_GRID[0])
    n_wrong = 0
    for first in range(0, 2501, 20):
        k = np.arange(first, min(first + 20, 2501))
        scores = xc.scene_unit_arrays(_sea_record(k, k), {})["scores"]
        exact = 2 * (2500 - k)[:, None] >= 5 * np.arange(1001)[None, :]
        for name in ("SEA", "SEA_O"):
            got = scores[name].reshape(-1)[:k.size]
            np.testing.assert_array_equal(got[:, None] >= grid[None, :], exact, err_msg=f"{name} {first}")
        n_wrong += int((((1.0 - k / 2500.0)[:, None] >= grid[None, :]) != exact).sum())
    assert n_wrong == 101


def test_a_sea_threshold_at_a_grid_value_is_the_threshold_of_the_rule():
    """19 calibration units, alpha 0.05, so no miss is allowed: the threshold is the largest grid value not above the
    smallest score. 160 land blocks give 0.936 itself (unrounded: 0.935), 159 give 0.9364 and so 0.936; of two units
    with 160 and 161 land blocks (0.936 and 0.9356) the first is kept and the second skipped."""
    for lowest in (160, 159):
        land = np.array([lowest] + [0] * 18)
        cal_s = xc.scene_unit_arrays(_sea_record(land, land), {})["scores"]["SEA"].reshape(-1)[:19]
        ev_s = xc.scene_unit_arrays(_sea_record([160, 161], [0]), {})["scores"]["SEA"].reshape(-1)[:2]
        u = cal.Units([0] * 19 + [1] * 2, np.concatenate([cal_s, ev_s]), [0] * 21, [1] * 21)
        fold, = xc.design_a(u, 0.05, SEA_GRID, False, [0], [1])
        assert fold.thresholds[0].t == 0.936 and fold.keep.tolist() == [True, False], lowest


def test_scene_unit_arrays_adapter():
    rec = _scene_record()
    cls = np.full((4, 5), 0.3)
    d = xc.scene_unit_arrays(rec, {"CLS800": cls, "SEA": np.round(1.0 - rec.groups.f_land, 4)})
    assert set(d["scores"]) == {"CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB", "SEA", "SEA_O", "ORACLE", "CLS800"}
    np.testing.assert_array_equal(d["scores"]["SEA_O"], np.round(1.0 - rec.groups.f_off, 4))
    np.testing.assert_array_equal(d["scores"]["ORACLE"], rec.labels.counts["ship"])
    assert set(d["n_ships"]) == set(rule_v3.SHIP_SETS)  # "any" is not a ship set of s2.7
    t = xc.build_unit_table(["S1"], ["validation"], ["D"], {"S1": d}, {"S1": 1}, {"S1": "Norway"}, {"S1": False})
    assert t.n_units == 19 and t.r[0] == 1 and t.c[0] == 2
    u, _ = xc.units_for(t, "CFAR")
    assert u.ak.sum() == 1 and np.isneginf(u.score).sum() == 1 and u.n_scorable.sum() == 2  # the AK ship drops
    with pytest.raises(ValueError):
        xc.scene_unit_arrays(rec, {"SEA": np.zeros((4, 5))})  # differs from 1 - f_land
    rc = _scene_record(cx3=True, contour=False)
    dc = xc.scene_unit_arrays(rc, {})
    assert "SEA_O" not in dc["scores"] and dc["f_off"] is None and dc["group_contour"] is None
    tc = xc.build_unit_table(["S1"], ["validation"], ["D"], {"S1": dc}, {"S1": 1}, {"S1": "Norway"}, {"S1": True})
    assert np.isnan(tc.f_off).all() and (tc.group_contour == -1).all() and tc.cx3_of_scene.tolist() == [True]
    with pytest.raises(ValueError):
        xc.scene_unit_arrays(dataclasses.replace(rec, labels=None), {})


# ------------------------------------------------------------------ secondary losses, G1


def test_reevaluate_folds_uses_primary_thresholds():
    t = _v2_table(11)
    u, _ = xc.units_for(t, "CFAR")
    uo, _ = xc.units_for(t, "CFAR", ship_set="object")
    loc = t.location_map()
    folds = xc.design_location_out(u, loc, t.scene_indices("T"), 0.05, GRID, True)
    sec = xc.reevaluate_folds(uo, folds)
    for f, s in zip(folds, sec):
        assert s.thresholds is f.thresholds
        np.testing.assert_array_equal(s.keep, f.keep)
        assert s.ship_idx.size == int(uo.n_ships[f.eval_idx].sum()) > f.ship_idx.size
        np.testing.assert_array_equal(s.missed, uo.ship_score[s.ship_idx] < np.array(
            [f.thresholds[0].t, f.thresholds[1].t])[uo.group[uo.ship_unit[s.ship_idx]]])
    lf = xc.design_d_b(u, loc, t.scene_indices("T") + t.scene_indices("D"), 0.10, GRID, True)
    assert len(xc.reevaluate_folds(uo, [x.fold for x in lf])) == len(lf)
    us, _ = xc.units_for(t, "CFAR", scenes=t.scene_indices("T"))
    with pytest.raises(ValueError):
        xc.reevaluate_folds(us, folds)  # other rows


def test_g1_policy_exact_limit():
    """Open sea: 100 scorable ship-bearing units at 1..100 (t = 3.0 keeps 98), one AK unit and x empty
    units at 0.5. x = 64: kept 99 of 165 = 0.60 exactly, passes; x = 63: 99 of 164 > 0.60, fails."""
    def units(x):
        score = np.r_[np.arange(1.0, 101.0), [np.inf], np.full(x, 0.5)]
        n = np.r_[np.ones(100, int), [0], np.zeros(x, int)]
        return cal.Units(np.zeros(score.size, int), score, np.zeros(score.size, int), n)

    p = xc.g1_policy(units(64), np.arange(165))
    assert p["open_sea"]["threshold"] == 3.0 and p["kept"] == 99 and p["n_units"] == 165
    assert p["pass"] and p["max_kept"] == 0.60 and np.isneginf(p["coastal"]["threshold"])
    q = xc.g1_policy(units(63), np.arange(164))
    assert q["kept"] == 99 and not q["pass"]
    m = xc.g1_policy(units(64), np.arange(165), groupwise=False)
    assert m["groupwise"] is False and m["open_sea"]["threshold"] == 3.0
    with pytest.raises(ValueError):
        xc.g1_policy(units(1), np.arange(0))


# ------------------------------------------------------------------ D-only unit table (phase 1, INTERFACES 13 item 15)


def _d_only_inputs():
    """Three D scenes (the last one C-X3), with S-CFAR and S-SEA scores, no location IDs."""
    rng = np.random.default_rng(21)
    scenes = ["dA", "dB", "dC"]
    per = {}
    for i, s in enumerate(scenes):
        d = _per_scene_from_grid(rng.normal(size=(3, 4)) + 2.0, (rng.random((3, 4)) < 0.4).astype(int),
                                 rng.integers(0, 3, (3, 4)), cx3=(i == 2))
        d["scores"]["SEA"] = 1.0 - d["f_land"]
        d["scores"]["ORACLE"] = d["n_ships"]["ship"].astype(np.float64)
        per[s] = d
    regions = {"dA": "Adriatic", "dB": "Norway", "dC": "Norway"}
    cx3 = {"dA": False, "dB": False, "dC": True}
    return scenes, per, regions, cx3


def _same_nested(a, b):
    """Equal nested results (mappings, sequences, arrays, threshold objects compared by their dict form)."""
    if hasattr(a, "as_dict"):
        a, b = a.as_dict(), b.as_dict()
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b)
        for k in a:
            _same_nested(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same_nested(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b or (a != a and b != b), (a, b)


def test_d_only_unit_table_equals_build_unit_table_with_dummy_locations():
    """Phase 1 cannot have location IDs (they need the final D and T lists, INTERFACES section 13 item 15).
    The D-only table needs none: every field equals build_unit_table on the same D scenes with any
    location IDs, except location_of_scene, which holds 0 (no location) for every scene."""
    scenes, per, regions, cx3 = _d_only_inputs()
    t = xc.build_d_unit_table(scenes, per, regions, cx3)
    assert isinstance(t, xtypes.DOnlyUnitTable) and isinstance(t, xtypes.UnitTable)
    for dummy in ({s: 1 for s in scenes}, {s: i + 1 for i, s in enumerate(scenes)}):
        ref = xc.build_unit_table(scenes, ["validation"] * 3, ["D"] * 3, per, dummy, regions, cx3)
        for f in dataclasses.fields(xtypes.UnitTable):
            a, b = getattr(t, f.name), getattr(ref, f.name)
            if f.name == "location_of_scene":
                assert a.dtype == b.dtype == np.int64 and a.tolist() == [0, 0, 0]
            elif isinstance(b, dict):
                assert set(a) == set(b), f.name
                for k in b:
                    np.testing.assert_array_equal(a[k], b[k])
                    assert a[k].dtype == b[k].dtype, (f.name, k)
            elif isinstance(b, np.ndarray):
                np.testing.assert_array_equal(a, b)
                assert a.dtype == b.dtype, f.name
            else:
                assert a == b, f.name
    assert t.scene_set == ("D",) * 3 and t.scene_split == ("validation",) * 3 and t.scene_indices("T") == ()
    assert t.n_blocks_of_scene().tolist() == ref.n_blocks_of_scene().tolist()
    with pytest.raises(ValueError, match="item 15"):
        t.location_map()
    # units_for works (G1, C2-X, crops, S-CLS) and marks the Units as D-only; arrays equal the reference
    for screen in ("CFAR", "SEA", "ORACLE"):
        u, rows = xc.units_for(t, screen)
        ur, rr = xc.units_for(ref, screen)
        assert isinstance(u, xc.DOnlyUnits) and isinstance(u, cal.Units) and not isinstance(ur, xc.DOnlyUnits)
        np.testing.assert_array_equal(rows, rr)
        for attr in ("scene", "score", "group", "n_ships", "block", "ship_unit", "ship_score", "n_scorable"):
            np.testing.assert_array_equal(getattr(u, attr), getattr(ur, attr))
    u, _ = xc.units_for(t, "CFAR", scenes=(0, 1), ship_set="object", grouping="rule_a", exclude_cx3=True)
    assert isinstance(u, xc.DOnlyUnits) and set(u.scene.tolist()) == {0, 1}
    # G1 runs on D-only units and gives the reference result
    u, rows = xc.units_for(t, "CFAR")
    ur, _ = xc.units_for(ref, "CFAR")
    _same_nested(xc.g1_policy(u, np.arange(u.n)), xc.g1_policy(ur, np.arange(ur.n)))
    # the D-only table refuses public or T scenes and location IDs other than 0
    with pytest.raises(ValueError):
        dataclasses.replace(t, scene_set=("D", "D", "T"))
    with pytest.raises(ValueError):
        dataclasses.replace(t, scene_split=("validation", "public", "validation"))
    with pytest.raises(ValueError):
        dataclasses.replace(t, location_of_scene=np.array([0, 1, 0], np.int64))
    with pytest.raises(ValueError):
        xc.build_d_unit_table(scenes, per, {"dA": "Adriatic"}, cx3)
    with pytest.raises(ValueError):
        xc.build_d_unit_table(scenes, {**per, "zz": per["dA"]}, regions, cx3)


def test_every_design_function_refuses_d_only_units():
    """INTERFACES section 13 item 15: no design, location map or fold re-evaluation runs on D-only units."""
    scenes, per, regions, cx3 = _d_only_inputs()
    t = xc.build_d_unit_table(scenes, per, regions, cx3)
    u, _ = xc.units_for(t, "CFAR")
    loc = {0: 1, 1: 2, 2: 3}
    calls = {
        "design_a": lambda: xc.design_a(u, 0.10, GRID, True, (0,), (1, 2)),
        "design_location_out": lambda: xc.design_location_out(u, loc, (0, 1, 2), 0.10, GRID, True),
        "design_c": lambda: xc.design_c(u, 0.10, GRID, True, seeds=range(2)),
        "design_d_b": lambda: xc.design_d_b(u, loc, (0, 1, 2), 0.10, GRID, True),
        "design_d_a": lambda: xc.design_d_a(u, loc, (0,), (1, 2), 0.10, GRID, True),
        "location_units": lambda: xc.location_units(u, loc),
        "reevaluate_folds": lambda: xc.reevaluate_folds(u, []),
        "summarise_location_folds": lambda: xc.summarise_location_folds(u, [], True),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match="D-only"):
            call()
    # the same Units as plain calibrate.Units run (the refusal is the D-only mark, nothing else)
    plain = cal.Units(u.scene, u.score, u.group, u.n_ships, block=u.block)
    assert len(xc.design_location_out(plain, loc, (0, 1, 2), 0.10, GRID, True)) == 3


def test_scene_record_masks_hold_rule_v4_land_masks():
    import typing

    from sarscreen import xmask
    hints = typing.get_type_hints(xtypes.SceneRecord, localns={"LandMaskV4": xmask.LandMaskV4})
    assert hints["masks"] == typing.Dict[str, xmask.LandMaskV4]


def test_sea_score_is_the_old_expression():
    """Code round R7 (DEC27 item 4): the S-SEA rounding moved into xcalibrate.sea_score, bit for bit."""
    f = np.linspace(0.0, 1.0, 2501)
    got = xc.sea_score(f)
    assert got.dtype == np.float64
    assert np.array_equal(got, np.round(1.0 - f.astype(np.float64), 4))
    assert xc.sea_score([0.0, 0.93596, 1.0]).tolist() == [1.0, 0.064, 0.0]
