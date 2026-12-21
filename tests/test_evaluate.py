"""Evaluation metrics, statistics and windows against hand-computed toy cases."""

import numpy as np
import pytest

from sarscreen import calibrate as cal
from sarscreen import evaluate as ev
from sarscreen import rule, stats, windows
from sarscreen.synthetic import TEST_GEOMETRY as G

GT = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [0, 20, 10, 30], [100, 100, 110, 110]], float)
DETS = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [50, 50, 60, 60], [0, 22, 10, 32], [0, 25, 10, 35]], float)
CONF = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def test_voc_matching_hand_case():
    conf, tp, order = ev.voc_match(DETS, CONF, GT)
    # d1 overlaps g0 (IoU 0.818) but g0 is taken by d0: false positive under the VOC rule
    assert tp.tolist() == [True, False, True, False, True, False]
    assert ev.iou_matrix(DETS[4:5], GT[2:3])[0, 0] == pytest.approx(80 / 120)
    # shuffled input order gives the same result
    p = np.array([3, 0, 5, 1, 4, 2])
    conf2, tp2, _ = ev.voc_match(DETS[p], CONF[p], GT)
    assert tp2.tolist() == tp.tolist() and np.array_equal(conf2, conf)


def test_fp_at_matched_recall_and_ap_hand_case():
    conf, tp, _ = ev.voc_match(DETS, CONF, GT)
    r = ev.fp_at_recall(conf, tp, 4, 1, 0.70)  # needs 2.8 -> 3 TPs, reached at conf 0.5
    assert r["reached"] and r["tau"] == 0.5 and r["fp"] == 2 and r["recall"] == 0.75
    r = ev.fp_at_recall(conf, tp, 4, 2, 0.50)  # 2 TPs at conf 0.7; FP = 1 over 2 scenes
    assert r["tau"] == 0.7 and r["fp_per_scene"] == 0.5
    assert not ev.fp_at_recall(conf, tp, 4, 1, 0.80)["reached"]
    assert ev.ap_voc(conf, tp, 4) == pytest.approx(0.25 * (1 + 2 / 3 + 0.6 + 0))
    assert ev.recall_at(conf, tp, 4, 0.65) == 0.5 and ev.max_recall(tp, 4) == 0.75


def test_fp_at_recall_counts_ties_at_tau():
    conf = np.array([0.9, 0.5, 0.5, 0.5])
    tp = np.array([True, False, True, False])
    r = ev.fp_at_recall(conf, tp, 2, 1, 1.0)
    assert r["tau"] == 0.5 and r["fp"] == 2


def test_pool_matches_over_scenes():
    a = ev.voc_match(DETS[:3], CONF[:3], GT[:2])
    b = ev.voc_match(DETS[3:], CONF[3:], GT[2:])
    conf, tp, n_gt = ev.pool_matches([(a[0], a[1], 2), (b[0], b[1], 2)])
    assert n_gt == 4 and np.all(np.diff(conf) <= 0) and tp.sum() == 3


def test_summarise_binary_and_fractional_hand_case():
    score = np.array([5, 1, 0, 5, 0, 1], float)
    group = np.array([0, 0, 0, 1, 1, 1])
    n = np.array([1, 2, 0, 1, 0, 3])
    u = cal.Units(np.ones(6, int), score, group, n)
    thr = {0: cal.Threshold(2.0, 0, 0.05, "crc", True, 0, 0, 0), 1: cal.Threshold(0.5, 0, 0.05, "crc", True, 0, 0, 0)}
    idx = np.arange(6)
    keep = cal.keep_units(u, idx, thr)
    sidx, missed = cal.ship_missed(u, idx, thr)
    s = ev.summarise(u, idx, keep, sidx, missed)
    assert keep.tolist() == [True, False, False, True, False, True]
    assert s["kept_fraction"] == 0.5 and s["kept_fraction_open_sea"] == pytest.approx(1 / 3)
    assert s["kept_fraction_coastal"] == pytest.approx(2 / 3)
    assert s["smr"] == 0.25 and s["smr_open_sea"] == 0.5 and s["smr_coastal"] == 0.0
    assert s["ship_weighted_miss"] == pytest.approx(2 / 7)
    # fractional: the three ships of unit 5 sit in cells scored 1.0, 0.2, 0.4 (coastal t = 0.5)
    su = np.repeat(idx, n)
    ss = score[su].copy()
    ss[-3:] = [1.0, 0.2, 0.4]
    uf = cal.Units(np.ones(6, int), score, group, n, None, su, ss)
    sidx, missed = cal.ship_missed(uf, idx, thr)
    s = ev.summarise(uf, idx, cal.keep_units(uf, idx, thr), sidx, missed)
    assert s["smr"] == pytest.approx((1 + 2 / 3) / 4) and s["smr_coastal"] == pytest.approx(1 / 3)
    assert s["ship_weighted_miss"] == pytest.approx(4 / 7)


def test_choose_r_star_c4():
    assert ev.choose_r_star({"2": 0.8, "3": 0.75, "5": 0.72})["r_star"] == 0.70
    r = ev.choose_r_star({"2": 0.8, "5": 0.62, "6": 0.3})
    assert r["r_star"] == 0.60 and r["not_reached"] == ["6"]
    assert ev.choose_r_star({"2": 0.8, "7": 0.1})["r_star"] == 0.70  # row 7 never sets r*
    assert ev.choose_r_star({"2": 0.69, "3": 0.9})["r_star"] == 0.65
    # [A1] row 9v never sets r*, also when listed explicitly as a setter
    assert ev.choose_r_star({"2": 0.8, "9v": 0.3})["r_star"] == 0.70
    assert ev.choose_r_star({"2": 0.8, "9": 0.75, "9v": 0.3}, setter_rows=["2", "9", "9v"]) == {"r_star": 0.70,
                                                                                                 "not_reached": []}
    assert ev.choose_r_star({"2": 0.8, "row9v": 0.1, "9V": 0.1})["r_star"] == 0.70


def test_e2_levels_and_k1_refuses_row_9v():
    """[A1] E2 levels: primary S >= 2.0 with every scene >= 1.5; secondary S >= 1.5 with every scene >= 1.0;
    otherwise "not met". K1 refuses row 9v (and any row outside its frozen list)."""
    ref = {11: 10.0, 12: 10.0, 13: 10.0, 14: 10.0, 15: 10.0}

    def level(row):
        return ev.e2_level(ev.speedup(ref, row))

    assert level({11: 4.0, 12: 6.0, 13: 5.0, 14: 5.0, 15: 5.0}) == "primary"  # S = 2.0, min 1.67
    assert level({11: 4.0, 12: 4.0, 13: 4.0, 14: 4.0, 15: 7.0}) == "secondary"  # S = 2.17 but one scene 1.43
    assert level({11: 6.0, 12: 6.0, 13: 6.0, 14: 6.0, 15: 9.0}) == "secondary"  # S = 1.52, min 1.11
    assert level({11: 5.0, 12: 5.0, 13: 5.0, 14: 5.0, 15: 10.0}) == "secondary"  # S = 1.67, min exactly 1.0
    assert level({11: 5.0, 12: 5.0, 13: 5.0, 14: 5.0, 15: 11.0}) == "not met"  # one scene slower than row 2
    assert level({11: 7.0, 12: 7.0, 13: 7.0, 14: 7.0, 15: 7.0}) == "not met"  # S = 1.43
    with pytest.raises(ValueError, match="9v"):
        ev.k1_kill(ref, {"9": {k: 4.0 for k in ref}, "9v": {k: 3.0 for k in ref}})
    assert set(rule.K1_ROWS) == {"4", "5", "5b", "6", "6b", "8", "9", "9b"} and "9v" in rule.R_STAR_NEVER_SETS


def test_endpoint_rules():
    assert ev.e1_category({"open_sea": 0.05, "coastal": 0.04}, {"open_sea": 0.07, "coastal": 0.075}) == "holds"
    assert ev.e1_category({"open_sea": 0.05, "coastal": 0.09}, {"open_sea": 0.07, "coastal": 0.12}) == "fails"
    assert ev.e1_category({"open_sea": 0.05, "coastal": 0.065}, {"open_sea": 0.07, "coastal": 0.079}) == "approximately holds"
    ref = {11: 10.0, 12: 10.0, 13: 10.0, 14: 10.0, 15: 10.0}
    row = {11: 4.0, 12: 6.0, 13: 5.0, 14: 5.0, 15: 5.0}
    sp = ev.speedup(ref, row)
    assert sp["S"] == 2.0 and sp["min_per_scene"] == pytest.approx(10 / 6) and ev.e2_success(sp)
    assert not ev.e2_success(ev.speedup(ref, {**row, 15: 7.0}))
    k1 = ev.k1_kill(ref, {"9": row, "4": {11: 11.0, 12: 9.0, 13: 9.0, 14: 9.0, 15: 11.0}})
    assert k1["survivors"] == ["9"] and not k1["kill"]
    assert ev.k1_kill(ref, {"4": {11: 11.0, 12: 9.0, 13: 9.0, 14: 9.0, 15: 11.0}})["kill"]
    m = ev.median_iqr([1, 2, 3, 4, 100])
    assert m["median"] == 3 and m["iqr"] == 2


def test_holm_and_pvalues():
    h = stats.holm({"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.005, "H5": 0.2})
    assert [h[k]["reject"] for k in ("H1", "H2", "H3", "H4", "H5")] == [True, False, False, True, False]
    assert h["H4"]["p_holm"] == pytest.approx(0.025) and h["H1"]["p_holm"] == pytest.approx(0.04)
    assert h["H3"]["p_holm"] == pytest.approx(0.09) and h["H2"]["p_holm"] == pytest.approx(0.09)
    assert h["H5"]["p_holm"] == pytest.approx(0.2)
    assert stats.p_two_sided(np.array([1, 2, 3, -1, 0])) == 1.0
    d = np.arange(1, 100, dtype=float)
    assert stats.p_two_sided(d) == pytest.approx(0.02) and stats.p_one_sided_greater(d) == pytest.approx(0.01)
    assert stats.p_one_sided_greater(-d) == pytest.approx(1.0)


def test_scene_cluster_bootstrap_is_seeded_and_pooled():
    a = stats.scene_cluster_bootstrap(np.array([1.0, 0.0, 2.0]), np.array([10, 0, 10]), B=2000)
    b = stats.scene_cluster_bootstrap(np.array([1.0, 0.0, 2.0]), np.array([10, 0, 10]), B=2000)
    assert a["point"] == pytest.approx(0.15) and np.array_equal(a["replicates"], b["replicates"], equal_nan=True)
    assert a["n_undefined"] > 0 and 0.1 <= a["p95"] <= 0.2


@pytest.mark.s15(4)
def test_ownership_merge_has_no_duplicates():
    keep = np.ones((G.n_rows, G.n_cols), bool)
    wins = windows.unit_windows(keep, G, margin=16)
    objects = np.array([[75, 30, 85, 40], [10, 10, 20, 20], [158, 158, 164, 164]], float)  # first centre on a core edge
    per_window = []
    for w in wins:
        b = objects - np.array([w.x0, w.y0, w.x0, w.y0])
        vis = (b[:, 2] > 0) & (b[:, 0] < w.size) & (b[:, 3] > 0) & (b[:, 1] < w.size)
        boxes = b[vis]
        conf = np.full(int(vis.sum()), 0.9)
        if w.cx0 == 0 and w.cy0 == 0:  # a spurious detection in the zero-padded margin
            boxes = np.vstack([boxes, [2, 2, 8, 8]])
            conf = np.r_[conf, 0.5]
        per_window.append((boxes, conf))
    boxes, conf, wi = windows.ownership_merge(wins, per_window)
    assert boxes.shape[0] == 3
    assert sorted(map(tuple, boxes.tolist())) == sorted(map(tuple, objects.tolist()))
    owner = {tuple(b): wins[i] for b, i in zip(boxes.tolist(), wi)}
    assert owner[(75.0, 30.0, 85.0, 40.0)].cx0 == 80  # half-open cores: centre x = 80 belongs to column 1


def test_row_detections_and_land_filter():
    boxes = np.array([[10, 10, 20, 20], [90, 10, 100, 20], [10, 90, 20, 100]], float)
    conf = np.array([0.9, 0.8, 0.7])
    keep = np.ones(G.n_units, bool)
    keep[1] = False  # unit (0, 1)
    land = np.zeros((G.block_rows, G.block_cols), bool)
    land[0, 0] = True
    b, c = ev.row_detections(boxes, conf, keep, land, G)
    assert c.tolist() == [0.7]
    b, c = windows.land_post_filter(boxes, conf, land)
    assert c.tolist() == [0.8, 0.7]


def test_margin_rule_c3():
    small = np.tile([[0, 0, 20, 20]], (99, 1)).astype(float)
    assert windows.margin_for(small) == 48
    assert windows.margin_for(np.vstack([small, [[0, 0, 120, 10], [0, 0, 10, 98]]])) == 96  # 2% > 1%
    assert windows.margin_for(np.vstack([small, [[0, 0, 120, 10]]])) == 48  # exactly 1%


def test_greedy_cover_beats_official_grid_on_offset_cluster():
    kept = np.zeros((G.H // 20, G.W // 20), bool)
    kept[1:5, 1:5] = True  # a 4 x 4 cluster of 20 px cells starting at (20, 20)
    assert windows.official_windows_for_cells(kept, 20, G) == 4
    cover = windows.greedy_cover(kept, 20, G, lattice=20)
    assert cover == [(20, 20)]
    kept[30, 60] = True
    assert len(windows.greedy_cover(kept, 20, G, lattice=20)) == 2


def _test_scene_units(seed=0):
    rng = np.random.default_rng(seed)
    per = {}
    for k in rule.TEST_SCENES:
        n = np.where(rng.random((20, 30)) < 0.25, 1, 0)
        g = (rng.random((20, 30)) < 0.3).astype(int)
        per[k] = {"score": rng.normal(2.0 - g, 1.0) + 2.5 * n, "group": g, "n_ships": n}
    return cal.build_units(per)


def test_lotso_block_bootstrap_point_matches_design():
    u = _test_scene_units()
    grid = rule.threshold_grid("CFAR")
    res = stats.lotso_kept_bootstrap({"CFAR": u, "OTHER": u.with_score(u.score + 0.3)}, 0.05,
                                     {"CFAR": grid, "OTHER": grid}, B=30)
    folds = cal.design_leave_one_out(u, rule.TEST_SCENES, 0.05, grid, True)
    s = ev.summarise_folds(u, folds)["pooled"]
    assert res["point"]["CFAR"] == pytest.approx([s["kept_fraction_open_sea"], s["kept_fraction_coastal"], s["kept_fraction"]])
    rep = res["replicates"]["CFAR"]
    assert rep.shape == (30, 3) and np.all((rep >= 0) & (rep <= 1))
    assert res["draws"].shape == (30, 5, 24)


def test_block_matcher_and_fp_delta_bootstrap():
    # one scene, two blocks of 25 units; block 0 holds a TP and an FP, block 1 an FP only
    m0 = stats.BlockMatcher(np.arange(25), [[0, 0, 10, 10], [50, 50, 60, 60]], [0.5, 0.8], [0, 3], [[0, 0, 10, 10]])
    m1 = stats.BlockMatcher(np.arange(25, 50), [[200, 200, 210, 210]], [0.7], [30], np.empty((0, 4)))
    draws = np.array([[[0, 1]], [[1, 1]], [[0, 0]]])
    keep_all = lambda b, s, pos: np.ones(25, bool)
    drop_fp = lambda b, s, pos: np.arange(25) != (3 if draws[b, s, pos] == 0 else 5)
    res = stats.fp_delta_bootstrap([[m0, m1]], drop_fp, keep_all, draws, r_star=0.5, n_scenes=1)
    d = res["replicates"]
    assert d[0] == pytest.approx(-2.0)  # dropping the FP units removes both FPs above tau*
    assert d[1] == 0.0 and res["both_unreached"] == 1  # no ground truth: neither arm reaches r*
    assert d[2] == pytest.approx(-2.0)
