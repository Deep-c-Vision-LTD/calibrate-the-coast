"""Amendment 1 harbour rule on a synthetic coast with moored ships (scaled test geometry).

Moored ships sit 1-12 px from land, inside the exclusion band E. Under the version 1.0 convention a
cell whose every block is in E scores -inf; once such ship-bearing cells exceed the miss budget of the
coastal group, its threshold falls to -inf and the whole group is kept. Under the always-keep (AK) rule
(rule v2.0, section 3 [A1]) cells whose visible sea is less than half of their sea are kept and leave the
calibration, so the coastal group keeps a calibrated threshold. The tests also check that misses are
counted correctly (scorable units, AK ships never missed) and that AK cells are processed by the
detector in the timed pipeline (their cost is counted).
"""

import cv2
import numpy as np
import pytest

from sarscreen import calibrate as cal
from sarscreen import cfar, evaluate, lsssdd, pipelines, rule, screens, seamask, synthetic

G = synthetic.TEST_GEOMETRY
GRID = rule.threshold_grid("CFAR")


def _scene(k):
    return synthetic.make_scene(G, seed=101 * k, coast=(k % 4 != 0), n_point=30, n_extended=6,
                                nodata_cols=32 if k == 5 else 0, range_gradient_db=4.0, n_harbour=12,
                                harbour_dist=(1, 12))


@pytest.fixture(scope="module")
def harbour():
    per_ak, per_v1conv, boxes, cls_by_scene = {}, {}, {}, {}
    for k in rule.SCENES:
        sc = _scene(k)
        s, lm, bm = screens.cfar_and_mask(sc.vv, sc.vh, "V1", G, pols=("max",), strip_rows=400,
                                          return_block_max=True)
        cls = seamask.cell_classes(lm.L, lm.N, G)
        n = lsssdd.ships_per_unit(sc.boxes, G)
        grp = seamask.coastal(seamask.land_fraction(lm.L, G))
        per_ak[k] = {"score": s["max"], "group": grp, "n_ships": n}
        # same statistic, version 1.0 convention: no AK rule, fully excluded cells score -inf
        per_v1conv[k] = {"score": cfar.cell_scores(bm["max"], cls["E"], G), "group": grp, "n_ships": n}
        boxes[k] = sc.boxes
        cls_by_scene[k] = cls
    return cal.build_units(per_ak, G), cal.build_units(per_v1conv, G), boxes, cls_by_scene


def test_minus_inf_cells_no_longer_force_keep_all(harbour):
    u_ak, u_v1, _, cls = harbour
    idx = np.arange(u_ak.n)
    sb_coast = (u_ak.group == cal.COASTAL) & (u_ak.n_ships > 0)
    # version 1.0 convention: many coastal ship-bearing cells are fully masked (-inf) ...
    share_v1 = np.isneginf(u_v1.score[sb_coast]).mean()
    assert share_v1 > 2 * rule.G1_SMR
    gw_v1 = cal.insample_policy(u_v1, idx, rule.G1_SMR, GRID, groupwise=True)
    # ... so the coastal threshold collapses to -inf and the whole coastal group is kept
    assert np.isneginf(gw_v1["coastal"]["threshold"]) and gw_v1["coastal"]["kept_fraction"] == 1.0
    # AK rule: no scorable ship-bearing cell is fully masked, the coastal threshold is calibrated
    assert not np.isneginf(u_ak.score[sb_coast & ~u_ak.ak]).any()
    assert u_ak.ak[sb_coast].mean() > 0.3  # the blind harbour cells are always kept instead
    gw = cal.insample_policy(u_ak, idx, rule.G1_SMR, GRID, groupwise=True)
    assert np.isfinite(gw["coastal"]["threshold"]) and gw["coastal"]["kept_fraction"] < 0.5
    assert gw["kept_fraction"] < gw_v1["kept_fraction"] and gw["kept_fraction"] <= rule.G1_MAX_KEPT
    # AK flags are exactly the cells with n_sea > 0 and n_vis < n_sea / 2 (and +inf scores)
    flags = np.concatenate([cls[k]["ak"].ravel() for k in rule.SCENES])
    assert np.array_equal(flags, u_ak.ak)
    no_sea = np.concatenate([cls[k]["no_sea"].ravel() for k in rule.SCENES])
    assert np.array_equal(no_sea, np.isneginf(u_ak.score))
    # the marginal row-8 form keeps more than the group-wise row-9 policy (H1 mechanism)
    assert cal.insample_policy(u_ak, idx, rule.G1_SMR, GRID, groupwise=False)["kept_fraction"] > gw["kept_fraction"]


def test_misses_are_counted_correctly(harbour):
    """SMR over scorable ship-bearing units, SMR with AK units included, ship-weighted miss: brute force
    from the ship boxes, for the LOSO group-wise thresholds at alpha = 0.05."""
    u, _, boxes, _ = harbour
    folds = cal.design_leave_one_out(u, rule.SCENES, 0.05, GRID, groupwise=True)
    summ = evaluate.summarise_folds(u, folds)["pooled"]
    t_unit = np.empty(u.n)
    for f in folds:
        t_unit[f.eval_idx] = np.array([f.thresholds[0].t, f.thresholds[1].t])[u.group[f.eval_idx]]
    L_scorable, L_all, missed_ships, n_ships = {0: [], 1: []}, {0: [], 1: []}, 0, 0
    for k in rule.SCENES:
        i, j = lsssdd.ship_units(boxes[k], G)
        flat = (k - 1) * G.n_units + i * G.n_cols + j
        for uid in np.unique(flat):
            ships_here = int((flat == uid).sum())
            ak = np.isposinf(u.score[uid])
            missed = 0 if ak else ships_here * int(u.score[uid] < t_unit[uid])
            g = int(u.group[uid])
            L_all[g].append(missed / ships_here)
            if not ak:
                L_scorable[g].append(missed / ships_here)
            missed_ships += missed
            n_ships += ships_here
    for g, name in ((0, "open_sea"), (1, "coastal")):
        assert summ[f"smr_{name}"] == pytest.approx(np.mean(L_scorable[g]))
        assert summ[f"n_ship_bearing_{name}"] == len(L_scorable[g])
        assert summ[f"smr_all_{name}"] == pytest.approx(np.mean(L_all[g]))
        assert summ[f"smr_all_{name}"] <= summ[f"smr_{name}"] + 1e-12
    assert summ["ship_weighted_miss"] == pytest.approx(missed_ships / n_ships)
    assert summ["n_ak"] == int(u.ak.sum()) and summ["kept"] >= summ["n_ak"]
    assert summ["kept_fraction"] == pytest.approx(np.mean(u.score >= t_unit))


def test_always_kept_cells_are_processed_and_costed(tmp_path):
    """In the timed row-9 pipeline AK units pass any threshold: with thresholds above every finite score
    exactly the AK units are kept, each gets one detector window, and the kept fraction counts them."""
    sc = _scene(2)
    vv_p, vh_p = tmp_path / "02_vv.jpg", tmp_path / "02_vh.jpg"
    cv2.imwrite(str(vv_p), sc.vv, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(vh_p), sc.vh, [cv2.IMWRITE_JPEG_QUALITY, 95])
    vv, vh = lsssdd.load_planes(vv_p, vh_p, G)
    lm = seamask.land_mask_from_planes(vv, vh, "V1")
    ak = seamask.cell_classes(lm.L, lm.N, G)["ak"]
    assert ak.sum() >= 3
    calls = []

    def counting_detector(windows):
        calls.append(len(windows))
        return [(np.zeros((0, 4)), np.zeros(0)) for _ in windows]

    top = float(GRID[-1])
    job = pipelines.SceneJob(2, vv_p, vh_p, t_open=top, t_coastal=top)
    run = pipelines.make_pipeline("cfar", counting_detector, G, margin=16, strip_rows=400)
    (boxes, conf, keep), times = run(job)
    assert np.array_equal(keep, ak) and sum(calls) == int(ak.sum())
    assert times["detector"] > 0.0
    # row 7 (nominal Pfa) keeps the AK units as well
    (_, _, keep7), _ = pipelines.make_pipeline("cfar_nominal", counting_detector, G, margin=16, strip_rows=400)(job)
    assert keep7[ak].all()
    # the kept fraction of the evaluation counts AK units as kept
    s = screens.cfar_scores(vv, vh, lm, G, strip_rows=400)
    u = cal.Units(np.ones(G.n_units, int), s.ravel(), seamask.coastal(seamask.land_fraction(lm.L, G)).ravel(),
                  lsssdd.ships_per_unit(sc.boxes, G).ravel())
    thr = {g: cal.Threshold(top, 0, 0.05, "crc", True, 0, 0, 0) for g in (cal.OPEN, cal.COASTAL)}
    idx = np.arange(u.n)
    sidx, missed = cal.ship_missed(u, idx, thr)
    summ = evaluate.summarise(u, idx, cal.keep_units(u, idx, thr), sidx, missed)
    assert summ["kept"] == summ["n_ak"] == int(ak.sum())
