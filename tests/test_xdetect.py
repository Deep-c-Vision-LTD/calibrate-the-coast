"""xView3 detector data and detection metrics (sarscreen.xdetect): rule section 15 test (16) and the
rest of ANALYSIS_RULE_v3.md sections 7.1, 8.3 to 8.7 and 8.12. Synthetic data only; expected values are
hand-computed where possible, otherwise taken from a direct implementation written here."""

import itertools
import math
from fractions import Fraction

import cv2
import numpy as np
import pytest

from sarscreen import evaluate as ev
from sarscreen import rule_v3
from sarscreen import xdetect as xd
from sarscreen.xtypes import SceneLabels


def make_labels(row, col, conf, is_vessel=None, error=None, distance_km=None, file_row=None):
    row, col = np.asarray(row, np.int64), np.asarray(col, np.int64)
    n = row.size
    conf = np.asarray(conf, np.int8)
    is_vessel = np.ones(n, np.int8) if is_vessel is None else np.asarray(is_vessel, np.int8)
    error = np.zeros(n, np.int8) if error is None else np.asarray(error, np.int8)
    ok = error == 0
    obj = ok & (conf <= 1)
    ship = obj & (is_vessel != 0)
    low = ok & (conf == 2)
    sets = {"ship": ship, "object": obj, "ship_low": ship | (low & (is_vessel != 0)), "manual": np.zeros(n, bool),
            "low": low}
    return SceneLabels(scene_id="S", file_row=np.arange(n, dtype=np.int64) if file_row is None else np.asarray(file_row),
                       row=row, col=col, confidence=conf, is_vessel=is_vessel, manual=np.zeros(n, bool),
                       distance_km=np.full(n, np.nan) if distance_km is None else np.asarray(distance_km, float),
                       lat=np.full(n, np.nan), lon=np.full(n, np.nan), error=error, sets=sets, counts={})


# ================================================================== s7.1 network input mapping


def _g_exact(x) -> int:
    """Direct implementation of s7.1 g(x) in exact rational arithmetic (round half to even, as numpy.rint)."""
    v = (Fraction(float(x)) + 50) * 255 / 60
    return int(min(255, max(0, round(v))))


def test_grey_u8_hand_values_and_invalid():
    x = np.array([-60, -50, -48, -44, -40, 0, 10, 20, np.nan, np.inf, -np.inf], np.float32)
    # -48: 2 * 4.25 = 8.5 -> 8 (half to even); -44: 25.5 -> 26; -40: 42.5 -> 42; 0: 212.5 -> 212
    assert xd.grey_u8(x).tolist() == [0, 0, 8, 26, 42, 212, 255, 255, 0, 0, 0]
    assert xd.grey_u8(x).dtype == np.uint8 and xd.grey_u8(np.float32(-44)) == 26
    assert xd.grey_u8(x.reshape(1, 11, 1)).shape == (1, 11, 1)


def test_grey_u8_matches_exact_rounding(monkeypatch):
    # every finite float16 value in [-60, 20] (the rasters are half precision, A_facts section 3.3): exhaustive
    neg = np.arange(int(np.float16(-0.0).view(np.uint16)), int(np.float16(-60).view(np.uint16)) + 1)
    pos = np.arange(0, int(np.float16(20).view(np.uint16)) + 1)
    h = np.concatenate([neg, pos]).astype(np.uint16).view(np.float16)
    assert h.min() == -60 and h.max() == 20
    x16 = h[np.isfinite(h)].astype(np.float32)
    assert x16.size > 25000
    assert xd.grey_u8(x16).tolist() == [_g_exact(v) for v in x16]
    # float32 values, including the neighbours of every real tie 255 (x + 50) / 60 = k + 0.5; values with
    # 0 < |x| < 1e-6 are left out (there float64 may round the 212.5 tie of 0 dB, see grey_u8)
    rng = np.random.default_rng(3)
    ties = np.array([-50 + (2 * k + 1) / 8.5 for k in range(255)])
    t32 = ties.astype(np.float32)
    x = np.concatenate([rng.uniform(-55, 15, 3000).astype(np.float32), t32, np.nextafter(t32, np.float32(-np.inf)),
                        np.nextafter(t32, np.float32(np.inf)), np.arange(-50, 11, 2, dtype=np.float32)])
    x = x[(x == 0) | (np.abs(x) >= 1e-6)]
    got = xd.grey_u8(x)
    assert got.tolist() == [_g_exact(v) for v in x]
    monkeypatch.setattr(xd, "_GREY_CHUNK", 7)  # chunked evaluation gives the same result
    n = x.size // 4 * 4
    assert np.array_equal(xd.grey_u8(x[:n].reshape(-1, 4)), got[:n].reshape(-1, 4))


def _scene(H, W, seed, wedge=True):
    rng = np.random.default_rng(seed)
    vv = rng.uniform(-50, 15, (H, W)).astype(np.float32)
    vh = rng.uniform(-50, 5, (H, W)).astype(np.float32)
    if wedge:  # a no-data wedge (joint validity, NaN in both planes)
        yy, xx = np.mgrid[:H, :W]
        bad = xx > yy + W // 2
        vv[bad] = np.nan
        vh[bad] = np.nan
    return vv, vh


def _window_reference(vv, vh, y0, x0, size):
    """Explicitly padded reference: NaN canvas around the scene, then g per channel."""
    H, W = vv.shape
    pad = size + abs(y0) + abs(x0) + 1
    big = np.full((2, H + 2 * pad, W + 2 * pad), np.nan)
    big[0, pad : pad + H, pad : pad + W] = vv
    big[1, pad : pad + H, pad : pad + W] = vv if vh is None else vh
    a = big[0, pad + y0 : pad + y0 + size, pad + x0 : pad + x0 + size]
    b = big[1, pad + y0 : pad + y0 + size, pad + x0 : pad + x0 + size]
    g = np.vectorize(lambda v: 0 if not np.isfinite(v) else _g_exact(v), otypes=[np.uint8])
    return np.stack([g(a), g(b), g((a + b) / 2)], axis=2)


def test_network_window_channels_outside_and_invalid():
    vv, vh = _scene(37, 53, seed=1)
    for y0, x0, size in ((-5, 40, 24), (10, 10, 16), (30, -7, 12), (-3, -3, 60)):
        w = xd.network_window(vv, vh, y0, x0, size)
        assert w.dtype == np.uint8 and w.shape == (size, size, 3)
        assert np.array_equal(w, _window_reference(vv, vh, y0, x0, size))
    w = xd.network_window(vv, vh, -5, 40, 24)
    assert not w[:5].any() and not w[:, 13:].any()  # above row 0 and right of column W - 1
    assert not xd.network_window(vv, vh, 100, 100, 8).any()  # entirely outside


def test_network_window_c1_uses_vv_three_times():
    vv, _ = _scene(20, 30, seed=2)
    w = xd.network_window(vv, None, -2, 3, 16)
    assert np.array_equal(w[..., 0], w[..., 1]) and np.array_equal(w[..., 0], w[..., 2])
    assert np.array_equal(w[..., 0], _window_reference(vv, None, -2, 3, 16)[..., 0])
    with pytest.raises(ValueError):
        xd.network_window(vv, np.zeros((3, 3), np.float32), 0, 0, 4)
    with pytest.raises(ValueError):
        xd.network_window(vv, None, 0, 0, 0)


def test_window_origin_rows_and_cores():
    assert xd.window_origin(1, 1) == (-48, -48)  # 896 px window of rows 2 to 10
    assert xd.window_origin(2, 3) == (752, 1552)
    assert xd.window_origin(2, 3, margin=0) == (800, 1600)  # row 1, S-CLS and training cores
    assert xd.window_origin(1, 2, margin=0, unit=160) == (0, 160)
    with pytest.raises(ValueError):
        xd.window_origin(0, 1)


def test_write_png_round_trip_and_refusals(tmp_path):
    img = np.random.default_rng(4).integers(0, 256, (17, 23, 3), dtype=np.uint8)
    p = tmp_path / "c.png"
    xd.write_png(p, img)
    assert np.array_equal(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), img)  # lossless, channel order kept
    with pytest.raises(ValueError):
        xd.write_png(tmp_path / "c.jpg", img)
    with pytest.raises(ValueError):
        xd.write_png(tmp_path / "d.png", img.astype(np.float32))
    with pytest.raises(OSError):
        xd.write_png(tmp_path / "missing_folder" / "e.png", img)


# ================================================================== s7.1 boxes, crop labels, crop plan


def test_object_boxes_hand_case():
    lab = make_labels(row=[10, 20, 30, 40, 50], col=[795, 809, 5, 6, 7], conf=[0, 1, 2, 0, 1],
                      is_vessel=[1, 0, 1, -1, 1], error=[0, 0, 0, 0, 3])
    b = xd.object_boxes(lab)
    # objects: HIGH and MEDIUM, vessels and non-vessels; LOW (row 2) and the label error (row 4) are not boxed
    np.testing.assert_array_equal(b, [[785.5, 0.5, 805.5, 20.5], [799.5, 10.5, 819.5, 30.5], [-3.5, 30.5, 16.5, 50.5]])
    lab_c = xd.crop_labels(b, 0, 0, 800)
    # box 0: 14.5 of 20 px inside (72.5%) kept, clipped to x 785.5..800; box 1: 0.5 px inside, dropped;
    # box 2: 16.5 of 20 px inside, kept, clipped to x 0..16.5
    np.testing.assert_allclose(lab_c, [[0, 792.75 / 800, 10.5 / 800, 14.5 / 800, 20 / 800],
                                       [0, 8.25 / 800, 40.5 / 800, 16.5 / 800, 20 / 800]])
    assert xd.object_boxes(make_labels([], [], [])).shape == (0, 4)


def test_plan_crops_cap_low_only_and_draw_order():
    # scene 0: 4 object cores, 1 LOW-only core, 3 empty; scene 1: 3 object cores, 4 empty
    cores = [(0, 1, 1, 1, 1), (0, 1, 2, 0, 0), (0, 1, 3, 2, 3), (0, 2, 1, 0, 2), (0, 2, 2, 0, 0),
             (0, 2, 3, 1, 1), (0, 3, 1, 0, 0), (0, 3, 2, 1, 2),
             (1, 1, 1, 0, 0), (1, 1, 2, 3, 3), (1, 1, 3, 0, 0), (1, 2, 1, 1, 1), (1, 2, 2, 0, 0),
             (1, 2, 3, 0, 0), (1, 3, 1, 2, 2)]
    obj = [i for i, t in enumerate(cores) if t[3] >= 1]
    empty = [i for i, t in enumerate(cores) if t[4] == 0]
    assert 3 not in obj + empty  # the LOW-only core is neither object-bearing nor empty (AMD2 G11)
    plan = xd.plan_crops(cores, cap=5, val_share=0.25)
    rng = np.random.default_rng(0)  # the documented draw sequence on one generator
    sel = [obj[t] for t in sorted(rng.choice(len(obj), size=5, replace=False))]
    take = sorted(rng.choice(len(empty), size=5, replace=False))
    crops = sel + [empty[t] for t in take]
    val = set()
    for k in (0, 1):
        idx = list(rng.permutation([m for m, i in enumerate(crops) if cores[i][0] == k]))
        val |= {crops[m] for m in idx[: math.floor(Fraction(1, 4) * len(idx) + Fraction(1, 2))]}  # B1: half-up
    assert plan.capped and plan.n_object_cores == 7
    assert sorted(plan.val) == sorted(cores[i][:3] for i in val)
    assert sorted(plan.train + plan.val) == sorted(cores[i][:3] for i in crops)
    assert (0, 2, 1) not in plan.train + plan.val
    # without a cap: every object core, an equal number of empties (all 7 empties here, as 7 = 7)
    full = xd.plan_crops(cores)
    assert not full.capped and len(full.train + full.val) == 14
    # fewer empties than object cores: all empties are used
    few = xd.plan_crops([(0, 1, c, 1, 1) for c in range(1, 6)] + [(0, 2, 1, 0, 0)])
    assert len(few.train + few.val) == 6 and (0, 2, 1) in few.train + few.val


def test_plan_crops_validation_counts_and_refusals():
    cores = [(k, r, c, int((r + c + k) % 3 == 0), int((r + c + k) % 3 == 0)) for k in range(3)
             for r in range(1, 6) for c in range(1, 7)]
    plan = xd.plan_crops(cores)
    for k in range(3):
        n = sum(1 for t in plan.train + plan.val if t[0] == k)
        assert sum(1 for t in plan.val if t[0] == k) == (n + 5) // 10  # 10% stratified by scene, half-up (B1)
    assert xd.plan_crops([]).train == [] and xd.plan_crops([(0, 1, 1, 0, 1)]).train == []
    with pytest.raises(ValueError):
        xd.plan_crops([(0, 1, 1, 1, 1), (1, 1, 1, 0, 0), (0, 1, 2, 0, 0)])  # scene 0 not contiguous
    with pytest.raises(ValueError):
        xd.plan_crops([(0, 1, 2, 1, 1), (0, 1, 1, 0, 0)])  # not row-major
    with pytest.raises(ValueError):
        xd.plan_crops([(0, 1, 1, 2, 1)])  # objects are rows of any confidence too
    with pytest.raises(ValueError):
        xd.plan_crops([(0, 0, 1, 0, 0)])  # cells are 1-based


# ================================================================== s8.3 point matching


def _match(det_xy, conf, lab_xy, lab_conf, frow=None):
    frow = np.arange(len(lab_conf)) if frow is None else frow
    return xd.match_points(np.array(det_xy, float), np.array(conf, float), np.array(lab_xy, float),
                           np.array(lab_conf), np.array(frow))


@pytest.mark.s15(16)
def test_s15_16_matching_order_and_radius():
    labs = [(100.5, 100.5), (130.5, 100.5)]  # HIGH (file row 0), MEDIUM (file row 1)
    dets = [(115.5, 100.5), (101.5, 100.5), (150.5, 100.5)]
    pm = _match(dets, [0.9, 0.8, 0.7], labs, [0, 1])
    # d0: both rows at 15 px, distance tie -> lower file row 0; d1: row 0 used, row 1 at 29 px -> FP;
    # d2: row 1 at exactly 20 px -> TP (the radius is inclusive)
    assert pm.order.tolist() == [0, 1, 2]
    assert pm.status.tolist() == [1, 0, 1] and pm.label_index.tolist() == [0, -1, 1]
    # 20 px from a free row is a match, 20.000001 px is not
    assert _match([(100.5, 120.5)], [0.5], labs[:1], [0]).status.tolist() == [1]
    assert _match([(100.5, 120.5 + 1e-6)], [0.5], labs[:1], [0]).status.tolist() == [0]
    assert _match([(112.5, 116.5)], [0.5], labs[:1], [0]).status.tolist() == [1]  # (12, 16): 20 px
    # order: d1 first takes row 0 (1 px); d0 then takes row 1 (15 px); d2 finds nothing
    pm = _match(dets[:3], [0.8, 0.9, 0.7], labs, [0, 1])
    assert pm.order.tolist() == [1, 0, 2] and pm.status.tolist() == [1, 1, 0] and pm.label_index.tolist() == [1, 0, -1]
    # distance tie by file row, not by input position
    pm = _match(dets[:1], [0.9], labs, [0, 1], frow=[7, 3])
    assert pm.label_index.tolist() == [1]
    # confidence ties keep list order (stable), whichever is listed first wins the single row
    a = _match([(100.5, 100.5), (101.5, 100.5)], [0.5, 0.5], labs[:1], [0])
    b = _match([(101.5, 100.5), (100.5, 100.5)], [0.5, 0.5], labs[:1], [0])
    assert a.status.tolist() == [1, 0] and b.status.tolist() == [1, 0]


@pytest.mark.s15(16)
def test_s15_16_low_matched_detections_removed():
    labs = [(300.5, 300.5), (310.5, 300.5)]  # LOW (file row 0), HIGH (file row 1)
    dets = [(302.5, 300.5), (301.5, 300.5), (299.5, 300.5), (290.5, 300.5)]
    pm = _match(dets, [0.9, 0.8, 0.7, 0.6], labs, [2, 0])
    # d0 -> LOW row (2 px, nearer than the HIGH row at 8 px): removed, LOW row used up;
    # d1 -> HIGH row (9 px): TP; d2: both rows used -> FP; d3: LOW row used, HIGH at 20 px used -> FP
    assert pm.status.tolist() == [-1, 1, 0, 0] and pm.label_index.tolist() == [0, 1, -1, -1]
    conf, tp, n_gt = xd.scene_match(np.array(dets, float), [0.9, 0.8, 0.7, 0.6], np.array(labs), [2, 0], [0, 1])
    assert conf.tolist() == [0.8, 0.7, 0.6] and tp.tolist() == [True, False, False] and n_gt == 1
    # string confidences are accepted and mean the same
    conf2, tp2, n2 = xd.scene_match(np.array(dets, float), [0.9, 0.8, 0.7, 0.6], np.array(labs),
                                    np.array(["LOW", "HIGH"]), [0, 1])
    assert np.array_equal(conf2, conf) and np.array_equal(tp2, tp) and n2 == n_gt


def _random_scene(rng, n_lab=40, n_det=300, size=400.0):
    lab_rc = rng.integers(0, int(size), (n_lab, 2))
    lab_xy = lab_rc[:, ::-1] + 0.5
    lab_conf = rng.choice([0, 1, 2], n_lab, p=[0.4, 0.4, 0.2])
    frow = rng.permutation(1000)[:n_lab]
    near = lab_xy[rng.integers(0, n_lab, n_det // 2)] + rng.normal(0, 8, (n_det // 2, 2))
    far = rng.uniform(0, size, (n_det - n_det // 2, 2))
    det_xy = np.concatenate([near, far])
    det_conf = np.round(rng.random(n_det), 2)  # many confidence ties
    return det_xy, det_conf, lab_xy, lab_conf, frow


@pytest.mark.s15(16)
def test_s15_16_recall_monotone_and_prefix_property():
    rng = np.random.default_rng(6)
    det_xy, det_conf, lab_xy, lab_conf, frow = _random_scene(rng)
    conf, tp, n_gt = xd.scene_match(det_xy, det_conf, lab_xy, lab_conf, frow)
    assert n_gt == int((lab_conf != 2).sum()) and np.all(np.diff(conf) <= 0)
    taus = np.linspace(0, 1, 41)
    rec = [ev.recall_at(conf, tp, n_gt, t) for t in taus]
    assert all(a >= b for a, b in zip(rec, rec[1:]))  # recall monotone in the threshold
    for t in taus:  # matching only the detections with conf >= t is the prefix of the full matching
        m = det_conf >= t
        c2, tp2, _ = xd.scene_match(det_xy[m], det_conf[m], lab_xy, lab_conf, frow)
        assert int(tp2.sum()) == int(tp[conf >= t].sum()) and c2.size == int((conf >= t).sum())


def test_candidate_pairs_dense_equals_tree(monkeypatch):
    rng = np.random.default_rng(7)
    det_xy, det_conf, lab_xy, lab_conf, frow = _random_scene(rng, n_lab=60, n_det=500)
    det_xy[:5] = lab_xy[:5] + np.array([[20, 0], [0, -20], [12, 16], [-16, 12], [20 + 1e-6, 0]])  # on the radius
    a = xd._candidate_pairs(det_xy, lab_xy, 20.0, "dense")
    b = xd._candidate_pairs(det_xy, lab_xy, 20.0, "tree")
    ka, kb = np.lexsort((a[1], a[0])), np.lexsort((b[1], b[0]))
    for u, v in zip(a, b):
        assert np.array_equal(u[ka], v[kb])
    assert {(0, 0), (1, 1), (2, 2), (3, 3)} <= set(zip(a[0].tolist(), a[1].tolist()))
    assert (4, 4) not in set(zip(a[0].tolist(), a[1].tolist()))
    dense = xd.match_points(det_xy, det_conf, lab_xy, lab_conf, frow)
    monkeypatch.setattr(xd, "_DENSE_MAX_PAIRS", 0)
    tree = xd.match_points(det_xy, det_conf, lab_xy, lab_conf, frow)
    assert np.array_equal(dense.status, tree.status) and np.array_equal(dense.label_index, tree.label_index)


def test_match_points_empty_inputs_and_refusals():
    pm = xd.match_points(np.zeros((0, 2)), [], np.array([[1.5, 1.5]]), [0], [0])
    assert pm.order.size == pm.status.size == 0
    pm = xd.match_points(np.array([[1.0, 1.0], [5.0, 5.0]]), [0.2, 0.9], np.zeros((0, 2)), [], [])
    assert pm.status.tolist() == [0, 0] and pm.order.tolist() == [1, 0]
    assert xd.scene_match(np.zeros((0, 2)), [], np.zeros((0, 2)), [], [])[2] == 0
    with pytest.raises(ValueError):
        xd.match_points(np.array([[1.0, 1.0]]), [np.nan], np.zeros((0, 2)), [], [])
    with pytest.raises(ValueError):
        xd.match_points(np.array([[1.0, 1.0]]), [0.5, 0.4], np.zeros((0, 2)), [], [])
    with pytest.raises(ValueError):
        xd.match_points(np.array([[1.0, 1.0]]), [0.5], np.array([[1.5, 1.5]]), np.array(["VERY HIGH"]), [0])
    with pytest.raises(ValueError):
        xd.match_points(np.array([[1.0, 1.0]]), [0.5], np.array([[1.5, 1.5]]), [3], [0])


def test_label_points_box_centres_and_submission():
    lab = make_labels(row=[4, 7, 9], col=[2, 3, 5], conf=[0, 2, 1], error=[0, 0, 2], file_row=[11, 12, 13])
    xy, codes, frow = xd.label_points(lab)
    assert xy.tolist() == [[2.5, 4.5], [3.5, 7.5]] and codes.tolist() == [0, 2] and frow.tolist() == [11, 12]
    c = xd.box_centres(np.array([[10, 20, 30, 40], [0, 0, 1, 3]], float))
    assert c.tolist() == [[20, 30], [0.5, 1.5]]
    assert xd.submit_rc(c).tolist() == [[29.5, 19.5], [1.0, 0.0]]  # (y - 0.5, x - 0.5)
    arr = xd.official_label_arrays(make_labels(row=[4, 7, 9, 1], col=[2, 3, 5, 1], conf=[0, 2, 1, 1],
                                               is_vessel=[1, 1, -1, 0], error=[0, 0, 0, 4],
                                               distance_km=[0.1, 1.0, 9999.99, 3.0]))
    assert arr["gt_rc"].tolist() == [[4, 2], [9, 5]] and arr["low_rc"].tolist() == [[7, 3]]
    assert arr["gt_is_vessel"].tolist() == [1, -1] and arr["gt_distance_km"].tolist() == [0.1, 9999.99]
    assert arr["gt_file_row"].tolist() == [0, 2] and arr["low_file_row"].tolist() == [1]


# ================================================================== s8.4 to s8.7 AP_pt, FP at r*


def _line_scene(tp_pattern, n_gt, low_first=False):
    """Detections on a line, descending confidence: True -> on its own HIGH row, False -> far from every row."""
    lab_xy = [(1000.5 + 100 * i, 50.5) for i in range(n_gt)]
    det_xy, conf, j = [], [], 0
    for k, hit in enumerate(tp_pattern):
        conf.append(0.9 - 0.1 * k)
        if hit:
            det_xy.append((lab_xy[j][0] + 1, 50.5))
            j += 1
        else:
            det_xy.append((10.0 + 50 * k, 500.0))
    lab_conf = [0] * n_gt
    if low_first:  # a top-confidence detection on a LOW row: removed, so AP_pt does not change
        det_xy.insert(0, (5000.5, 50.5))
        conf.insert(0, 0.99)
        lab_xy.append((5000.5, 50.5))
        lab_conf.append(2)
    return xd.scene_match(np.array(det_xy), np.array(conf), np.array(lab_xy), np.array(lab_conf),
                          np.arange(len(lab_conf)))


@pytest.mark.s15(16)
def test_s15_16_ap_pt_hand_cases():
    a = _line_scene([True, False, True], 2)
    assert xd.ap_pt([a]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    b = _line_scene([False, True, True, False, True], 4)
    # precision 1/2, 2/3, 3/5 at recall 1/4, 2/4, 3/4; interpolated 2/3, 2/3, 3/5; the fourth object is never found
    assert xd.ap_pt([b]) == pytest.approx(0.25 * (2 / 3) + 0.25 * (2 / 3) + 0.25 * (3 / 5))
    assert xd.ap_pt([_line_scene([False, True, True, False, True], 4, low_first=True)]) == xd.ap_pt([b])
    assert xd.ap_pt([a]) == ev.ap_voc(*ev.pool_matches([a]))
    # pooling: AP over two scenes is the AP of the merged confidence ranking
    s1 = (np.array([0.9, 0.5]), np.array([True, False]), 2)
    s2 = (np.array([0.7, 0.3]), np.array([True, True]), 2)
    assert xd.ap_pt([s1, s2]) == pytest.approx(0.25 * 1 + 0.25 * 1 + 0.25 * 0.75)  # 0.9 T, 0.7 T, 0.5 F, 0.3 T
    assert math.isnan(xd.ap_pt([(np.zeros(0), np.zeros(0, bool), 0)]))


@pytest.mark.s15(16)
def test_s15_16_fp_at_r_star():
    s1 = (np.array([0.9, 0.8, 0.6, 0.2]), np.array([True, False, True, False]), 3)
    s2 = (np.array([0.7, 0.5, 0.4]), np.array([False, True, False]), 2)
    # pooled: 0.9 T, 0.8 F, 0.7 F, 0.6 T, 0.5 T, 0.4 F, 0.2 F; 5 objects; r* = 0.6 needs 3 TP -> tau* = 0.5
    r = xd.fp_at_r_star([s1, s2], n_scenes=2, r_star=0.6)
    assert r["reached"] and r["tau"] == 0.5 and r["fp"] == 2 and r["fp_per_scene"] == 1.0
    assert not xd.fp_at_r_star([s1, s2], n_scenes=2)["reached"]  # 0.70 needs 3.5 -> 4 TP: never


# ================================================================== s8.12 official metrics


@pytest.mark.s15(16)
def test_s15_16_official_f1_hand_cases():
    # drop_low_detect: A is 50 m from the HIGH row h and 30 m from the LOW row l; B is 150 m from l and
    # 230 m from h. Hungarian on all rows: A-h (50) + B-l (150) beats A-l (30) + B-h (prohibitive), so B
    # is dropped and A is a TP. (The greedy s8.3 matching would remove A and count B as an FP.)
    gt, low = np.array([[100, 100]]), np.array([[100, 108]])
    pred = np.array([[100, 105], [100, 123]], float)
    fr = {"gt_file_row": [np.array([0])], "low_file_row": [np.array([1])]}
    r = xd.official_f1([pred], [gt], [low], **fr)
    assert (r["tp"], r["fp"], r["fn"], r["dropped_low"]) == (1, 0, 0, 1) and r["f1"] == 1.0
    assert xd.drop_low_matched(pred, gt, low).tolist() == [True, False]
    # Hungarian maximises matches: P1 is nearer g1 but takes g2 so that P2 can take g1
    gt2 = np.array([[0, 0], [0, 30]])
    r = xd.official_f1([np.array([[0, 14], [0, -10]], float)], [gt2], [np.zeros((0, 2))])
    assert (r["tp"], r["fp"], r["fn"]) == (2, 0, 0)
    # TP needs a distance strictly below 200 m: exactly 20 px is an FP and an FN
    r = xd.official_f1([np.array([[50, 70]], float), np.array([[50, 69.9]])], [np.array([[50, 50]])] * 2,
                       [np.zeros((0, 2))] * 2)
    assert r["per_scene"][0] == {"tp": 0, "fp": 1, "fn": 1, "dropped_low": 0, "scored": True, "reason": None}
    assert r["per_scene"][1]["tp"] == 1 and (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    # pooled from the summed counts, not averaged per scene
    r = xd.official_f1([np.array([[1, 2]], float), np.array([[5, 5], [300, 300], [600, 600]], float)],
                       [np.array([[1, 1], [9, 9]]), np.array([[5, 6]])], [np.zeros((0, 2))] * 2)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 1)
    assert r["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert xd.official_f1([], [], [])["f1"] == 0.0
    with pytest.raises(ValueError):
        xd.official_f1([pred], [gt, gt], [low])
    # the costly value of metric.py L84 and L172: 9999999 * PIX_TO_M, not 9999999 * tolerance
    assert xd._COSTLY_DIST == 99_999_990 and rule_v3.METRIC_PIX_TO_M == 10.0


@pytest.mark.s15(16)
def test_s15_16_official_f1_scenes_scored_as_metric_py():
    no_pred = np.zeros((0, 2))
    gt_a, low_none = np.array([[10, 10], [40, 40]]), np.zeros((0, 2))
    # scene 0: no prediction -> not scored (main L550-553 restricts the ground truth to predicted scenes),
    # so its two rows are no FN; scene 1: predictions but only a LOW row -> not scored (L418 loops over the
    # HIGH/MEDIUM scenes), its far prediction is no FP and the near one is still dropped; scene 2: no label
    # row at all -> not scored; scene 3: a HIGH row whose only prediction is LOW-dropped (metric.py raises
    # there) -> scored with TP 0, FP 0, FN 1 and flagged; scene 4: ordinary.
    preds = [no_pred, np.array([[100, 101], [900, 900]], float), np.array([[3, 3]], float),
             np.array([[200, 201]], float), np.array([[10, 11], [70, 70]], float)]
    gts = [gt_a, np.zeros((0, 2)), np.zeros((0, 2)), np.array([[200, 207]]), np.array([[10, 10]])]
    lows = [low_none, np.array([[100, 100]]), low_none, np.array([[200, 200]]), low_none]
    gfr = [np.array([0, 1]), np.zeros(0, int), np.zeros(0, int), np.array([5]), np.array([7])]
    lfr = [np.zeros(0, int), np.array([2]), np.zeros(0, int), np.array([6]), np.zeros(0, int)]
    r = xd.official_f1(preds, gts, lows, gt_file_row=gfr, low_file_row=lfr)
    assert [p["scored"] for p in r["per_scene"]] == [False, False, False, True, True]
    assert r["unscored"] == {"no_prediction": [0], "no_ground_truth": [1, 2]} and r["n_scored"] == 2
    assert r["per_scene"][1] == {"tp": 0, "fp": 0, "fn": 0, "dropped_low": 1, "scored": False,
                                 "reason": "no_ground_truth"}
    assert r["per_scene"][3] == {"tp": 0, "fp": 0, "fn": 1, "dropped_low": 1, "scored": True, "reason": None}
    assert r["all_dropped"] == [3]
    assert (r["tp"], r["fp"], r["fn"], r["dropped_low"]) == (1, 1, 1, 2)
    # file rows are required where the order of HIGH/MEDIUM and LOW rows can matter (L72-87)
    with pytest.raises(ValueError):
        xd.official_f1(preds, gts, lows)
    # ... but not for scenes without LOW rows or without predictions
    assert xd.official_f1([preds[4], no_pred], [gts[4], gt_a], [low_none, np.array([[1, 1]])])["tp"] == 1


def _brute_assignment(cost):
    """Minimum-cost assignment of min(n, m) pairs by enumeration (direct implementation)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    best, best_pairs = None, None
    if n <= m:
        candidates = ([(i, p[i]) for i in range(n)] for p in itertools.permutations(range(m), n))
    else:
        candidates = ([(p[j], j) for j in range(m)] for p in itertools.permutations(range(n), m))
    for pairs in candidates:
        total = sum(cost[i, j] for i, j in pairs)
        if best is None or total < best:
            best, best_pairs = total, pairs
    return best_pairs


def _brute_dist(a, b):
    return np.array([[math.hypot(*(p - q)) * 10.0 for q in b] for p in a]).reshape(len(a), len(b))


def _brute_tp_pairs(a, b):
    """metric.py's assignment written out directly: metres, > 200 m prohibitive, TP iff < 200 m."""
    d = _brute_dist(a, b)
    cost = np.where(d > 200.0, 1e12, d)
    return [(i, j) for i, j in _brute_assignment(cost) if d[i, j] < 200.0]


def _brute_official_scene(pred, gt, low):
    """The scene steps of metric.py written out directly: skip a scene without predictions, drop the
    predictions assigned to LOW rows on all rows, skip a scene without HIGH/MEDIUM rows, then score."""
    if len(pred) == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "dropped_low": 0, "scored": False, "reason": "no_prediction"}, pred
    allrows = np.concatenate([gt, low]).reshape(-1, 2)
    dropped = {i for i, j in _brute_tp_pairs(pred, allrows) if j >= len(gt)}
    kept = np.array([p for i, p in enumerate(pred) if i not in dropped]).reshape(-1, 2)
    if len(gt) == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "dropped_low": len(dropped), "scored": False,
                "reason": "no_ground_truth"}, kept
    t = len(_brute_tp_pairs(kept, gt))
    return {"tp": t, "fp": len(kept) - t, "fn": len(gt) - t, "dropped_low": len(dropped), "scored": True,
            "reason": None}, kept


def _random_official_scenes(rng, n_scenes=40):
    preds, gts, lows = [], [], []
    for _ in range(n_scenes):
        pred = rng.uniform(0, 50, (int(rng.integers(0, 6)), 2))
        gt = rng.uniform(0, 50, (int(rng.integers(0, 5)), 2))
        low = rng.uniform(0, 50, (int(rng.integers(0, 3)), 2))
        if len(gt) + len(low) > 6:
            low = low[:1]
        preds.append(pred)
        gts.append(gt)
        lows.append(low)
    perms = [rng.permutation(len(g) + len(lo)) for g, lo in zip(gts, lows)]  # file rows interleaved
    gfr = [pm[:len(g)] for pm, g in zip(perms, gts)]
    lfr = [pm[len(g):] for pm, g in zip(perms, gts)]
    return preds, gts, lows, gfr, lfr


@pytest.mark.s15(16)
def test_s15_16_official_f1_vs_direct_implementation():
    preds, gts, lows, gfr, lfr = _random_official_scenes(np.random.default_rng(8))
    expect = [_brute_official_scene(p, g, lo)[0] for p, g, lo in zip(preds, gts, lows)]
    r = xd.official_f1(preds, gts, lows, gt_file_row=gfr, low_file_row=lfr)
    assert r["per_scene"] == expect
    t = {k: sum(e[k] for e in expect) for k in ("tp", "fp", "fn", "dropped_low")}
    assert (r["tp"], r["fp"], r["fn"], r["dropped_low"]) == (t["tp"], t["fp"], t["fn"], t["dropped_low"])
    p, q = t["tp"] / (t["tp"] + t["fp"]), t["tp"] / (t["tp"] + t["fn"])
    assert r["f1"] == pytest.approx(2 * p * q / (p + q))
    assert sum(e["dropped_low"] for e in expect) > 0 and t["tp"] > 0  # the cases exercise both steps
    assert {e["reason"] for e in expect} == {None, "no_prediction", "no_ground_truth"}


def test_drop_low_file_order_option():
    # one prediction equidistant from a HIGH and a LOW row at the same position: a tied optimum, settled by
    # the row order; with file rows the LOW row (file row 3) comes before the HIGH row (file row 8)
    pred, gt, low = np.array([[10.0, 10.0]]), np.array([[10, 12]]), np.array([[10, 12]])
    default = xd.drop_low_matched(pred, gt, low)
    by_file = xd.drop_low_matched(pred, gt, low, gt_file_row=np.array([8]), low_file_row=np.array([3]))
    assert default.tolist() == [True] and by_file.tolist() == [False]
    r = xd.official_f1([pred], [gt], [low], gt_file_row=[np.array([8])], low_file_row=[np.array([3])])
    assert r["per_scene"][0]["dropped_low"] == 1 and r["all_dropped"] == [0]
    with pytest.raises(ValueError):
        xd.drop_low_matched(pred, gt, low, gt_file_row=np.array([8, 9]), low_file_row=np.array([3]))


@pytest.mark.s15(16)
def test_s15_16_shore_subsets_metric_py_radius_and_zero_distance():
    # metric.py L449 passes shore_tolerance + distance_tolerance / 1000 = 2.2 km; L126 divides by PIX_TO_M
    shore_km, tol_m = rule_v3.METRIC_SHORE_TOLERANCE_KM, rule_v3.METRIC_DISTANCE_TOLERANCE_M
    assert rule_v3.METRIC_PRED_SHORE_KM == shore_km + tol_m / 1000
    assert rule_v3.METRIC_PRED_SHORE_KM * 1000 / rule_v3.METRIC_PIX_TO_M == 220.0
    contours = np.concatenate([np.array([[0.0, 0.0], [0.0, 10.0]]), np.array([[500.0, 500.0]])])
    pred = np.array([[0.0, 230.0], [0.0, 230.000001], [300.0, 500.0], [500.0, 500.0], [0.0, 0.0]])
    pm, gm = xd.shore_subsets(pred, np.array([0.5, 2.0, 2.0001, 9999.99, np.nan]), contours)
    # 220 px from the vertex (0, 10) is inside (<= radius), a hair more is not; 200 px from (500, 500) is
    # inside; (500, 500) lies on a vertex and no other vertex is within 220 px: its only distance is 0,
    # which L130 discards, so it is NOT near the shore; (0, 0) lies on a vertex but (0, 10) is 10 px away
    assert pm.tolist() == [True, False, True, False, True]
    assert gm.tolist() == [True, True, False, False, False]
    pm2, _ = xd.shore_subsets(pred, np.zeros(0), contours, pred_max_km=2.0)
    assert pm2.tolist() == [False, False, True, False, True]
    pm3, _ = xd.shore_subsets(pred, np.zeros(0), np.zeros((0, 2)))  # no contour (L116-117)
    assert not pm3.any()
    assert xd.shore_subsets(np.zeros((0, 2)), np.zeros(0), contours)[0].size == 0
    with pytest.raises(ValueError):
        xd.shore_subsets(pred, np.zeros(0), np.array([[np.nan, 0.0]]))
    # against a direct implementation: near iff some vertex lies at a distance d with 0 < d <= 220 px
    rng = np.random.default_rng(5)
    cont = rng.uniform(0, 2000, (300, 2))
    pr = np.concatenate([rng.uniform(0, 2000, (400, 2)), cont[:20]])  # 20 predictions exactly on vertices
    want = [any(0 < math.hypot(*(p - v)) <= 220.0 for v in cont) for p in pr]
    assert xd.shore_subsets(pr, np.zeros(0), cont)[0].tolist() == want
    assert 0 < sum(want) < len(want)


@pytest.mark.s15(16)
def test_s15_16_official_f1_shore_rules_of_metric_py():
    contours = np.c_[np.zeros(101), np.arange(0.0, 1001.0, 10.0)]  # a contour along row 0
    gt = np.array([[50, 100], [50, 400], [900, 900], [60, 700]])
    dist = np.array([0.5, 1.0, 5.0, 9999.99])  # rows 0 and 1 are near shore by distance_from_shore_km
    low = np.array([[52, 400]])
    fr = {"gt_file_row": [np.array([0, 1, 3, 4])], "low_file_row": [np.array([2])]}
    pred = np.array([[51, 100], [53, 400], [900, 901], [20, 600]], float)
    r = xd.official_f1_shore([pred], [gt], [low], [dist], [contours], **fr)
    # pred 1 is dropped on the full scene (assigned to the LOW row 1 px away, the HIGH row is 3 px away)
    # before the shore filter; pred 2 is far from the contour (900 px); shore subset: preds {0, 3},
    # gt {0, 1} -> TP 1, FP 1, FN 1
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1) and r["n_placeholder"] == 1 and r["n_counted"] == 1
    # L456: a scene counts only if both subsets are non-empty. Shore rows without shore predictions are no
    # FN, and shore predictions without shore rows are no FP.
    far = [np.array([[900.0, 900.0]])]
    rb = xd.official_f1_shore(far, [gt], [low], [dist], [contours], **fr)
    assert (rb["tp"], rb["fp"], rb["fn"]) == (0, 0, 0) and rb["per_scene"][0]["counted"] is False
    assert rb["per_scene"][0]["n_gt"] == 2 and rb["per_scene"][0]["n_pred"] == 0
    rc = xd.official_f1_shore([np.array([[30.0, 200.0]])], [gt[2:]], [np.zeros((0, 2))], [dist[2:]], [contours])
    assert (rc["tp"], rc["fp"], rc["fn"]) == (0, 0, 0) and rc["per_scene"][0]["n_pred"] == 1
    # a scene without predictions is not scored at all; pooled over scenes
    two = xd.official_f1_shore([pred, np.zeros((0, 2))], [gt, gt], [low, low], [dist, dist], [contours] * 2,
                               gt_file_row=fr["gt_file_row"] * 2, low_file_row=fr["low_file_row"] * 2)
    assert (two["tp"], two["fp"], two["fn"]) == (1, 1, 1) and two["per_scene"][1]["reason"] == "no_prediction"
    with pytest.raises(ValueError):
        xd.official_f1_shore([pred], [gt], [low], [dist[:2]], [contours], **fr)
    with pytest.raises(ValueError):  # file rows needed: predictions, HIGH/MEDIUM and LOW rows
        xd.official_f1_shore([pred], [gt], [low], [dist], [contours])


@pytest.mark.s15(16)
def test_s15_16_official_f1_shore_vs_direct_implementation():
    rng = np.random.default_rng(12)
    preds, gts, lows, gfr, lfr = _random_official_scenes(rng, 60)
    dists = [np.where(rng.random(len(g)) < 0.15, 9999.99, rng.uniform(0, 4, len(g))) for g in gts]
    conts = [rng.uniform(-5, 55, (int(rng.integers(0, 4)), 2)) for _ in gts]
    for k in range(0, 60, 7):  # some predictions exactly on a contour vertex (the zero-distance rule)
        if len(preds[k]) and len(conts[k]):
            preds[k][0] = conts[k][0]
    r = xd.official_f1_shore(preds, gts, lows, dists, conts, pix_m=10.0, pred_max_km=0.25,
                             gt_file_row=gfr, low_file_row=lfr)
    tp = fp = fn = 0
    counted = []
    for pred, gt, low, dist, cont in zip(preds, gts, lows, dists, conts):
        res, kept = _brute_official_scene(pred, gt, low)
        if not res["scored"]:
            counted.append(False)
            continue
        ps = np.array([p for p in kept if any(0 < math.hypot(*(p - v)) <= 25.0 for v in cont)]).reshape(-1, 2)
        gs = gt[dist <= 2.0]
        if len(ps) == 0 or len(gs) == 0:
            counted.append(False)
            continue
        t = len(_brute_tp_pairs(ps, gs))
        tp, fp, fn = tp + t, fp + len(ps) - t, fn + len(gs) - t
        counted.append(True)
    assert (r["tp"], r["fp"], r["fn"]) == (tp, fp, fn) and [p["counted"] for p in r["per_scene"]] == counted
    assert tp > 0 and fp > 0 and fn > 0 and 0 < sum(counted) < len(counted)


def test_vessel_recall_missing_counts_as_vessel():
    gt = [np.array([[10, 10], [10, 100], [10, 200]]), np.array([[500, 500]])]
    ves = [np.array([1, 0, -1]), np.array([1])]
    pred = [np.array([[10, 11], [10, 101]], float), np.zeros((0, 2))]
    low = [np.zeros((0, 2))] * 2
    # vessel rows (True or missing, s2.1) of the scenes F1_D scores (scene 1 has no prediction, so it is not
    # scored): (0, 0), (0, 2); matched: (0, 0) -> 1 of 2
    assert xd.vessel_recall(pred, gt, ves, low) == pytest.approx(1 / 2)
    assert xd.vessel_recall(pred, gt, ves, low, missing_is_vessel=False) == 1.0
    pred2 = [pred[0], np.array([[900.0, 900.0]])]  # scene 1 now scored: its vessel row is missed
    assert xd.vessel_recall(pred2, gt, ves, low) == pytest.approx(1 / 3)
    assert xd.vessel_recall(pred, gt, [np.array([True, False, False]), np.array([False])], low) == 1.0
    assert math.isnan(xd.vessel_recall(pred, gt, [np.array([0, 0, 0]), np.array([0])], low))
    with pytest.raises(ValueError):
        xd.vessel_recall(pred, gt, [np.array([1, 0, 2]), np.array([1])], low)


def test_choose_c_f1_ties_to_the_smallest():
    conf = np.array([0.8, 0.7, 0.55, 0.3, 0.3, 0.25, 0.15, 0.15, 0.05, 0.05])
    tp = np.array([True, True, False, False, False, False, True, True, False, False])
    crops = [(conf[:5], tp[:5], 2), (conf[5:], tp[5:], 2)]
    cur = xd.f1_curve(crops)
    f1 = dict(zip(np.round(cur["grid"], 2).tolist(), cur["f1"].tolist()))
    # c in (0.55, 0.7]: TP 2, FP 0, FN 2 -> 2/3; c in (0.05, 0.15]: TP 4, FP 4, FN 0 -> 2/3 (tie);
    # c <= 0.05: TP 4, FP 6 -> 0.571; c in (0.3, 0.55]: TP 2, FP 1, FN 2 -> 4/7
    assert f1[0.6] == f1[0.1] == 2 / 3 and f1[0.05] == pytest.approx(8 / 14) and f1[0.5] == pytest.approx(4 / 7)
    assert xd.choose_c_f1(crops) == 0.06
    assert xd.choose_c_f1(crops, grid=(0.6, 0.1, 0.2)) == 0.1
    with pytest.raises(ValueError):
        xd.choose_c_f1([(np.array([0.5]), np.array([False]), 0)])


@pytest.mark.s15(16)
def test_s15_16_crop_level_c_f1_uses_the_greedy_matching():
    rng = np.random.default_rng(9)
    crops = [xd.scene_match(*_random_scene(rng, n_lab=15, n_det=60, size=200.0)) for _ in range(4)]
    cur = xd.f1_curve(crops)
    for c, f in zip(cur["grid"][::10], cur["f1"][::10]):  # direct count at each threshold
        tp = sum(int(t[1][t[0] >= c].sum()) for t in crops)
        fp = sum(int((~t[1][t[0] >= c]).sum()) for t in crops)
        fn = sum(t[2] for t in crops) - tp
        assert f == pytest.approx(2 * tp / (2 * tp + fp + fn))
    assert rule_v3.F1_CONF_GRID[0] <= xd.choose_c_f1(crops) <= rule_v3.F1_CONF_GRID[-1]


def test_c_f1_compares_float32_confidences_in_float32():
    c32 = np.float32(0.01)
    assert float(c32) < 0.01  # 0.0099999998: below the float64 grid value
    # a float32 confidence equal to float32(0.01) is kept at c = 0.01 (grid cast to float32)
    crops = [(np.array([c32, np.float32(0.5)]), np.array([True, False]), 1)]
    cur = xd.f1_curve(crops)
    assert cur["tp"][0] == 1 and cur["fp"][0] == 1 and cur["f1"][0] == pytest.approx(2 / 3)
    assert cur["tp"][1] == 0 and cur["grid"][0] == 0.01
    assert xd.choose_c_f1(crops) == 0.01
    # one float32 ulp below float32(0.01) is not kept; float64 confidences compare in float64
    below = np.nextafter(c32, np.float32(0))
    assert xd.f1_curve([(np.array([below]), np.array([True]), 1)])["tp"][0] == 0
    assert xd.f1_curve([(np.array([0.0099999999]), np.array([True]), 1)])["tp"][0] == 0
    assert xd.f1_curve([(np.array([0.01]), np.array([True]), 1)])["tp"][0] == 1
    # conf_at_least: the selection of the submission at c_F1, same comparison
    assert xd.conf_at_least(np.array([c32, below, np.float32(0.02)]), 0.01).tolist() == [True, False, True]
    assert xd.conf_at_least(np.array([0.0099999999, 0.01]), 0.01).tolist() == [False, True]
    assert xd.conf_at_least(np.array([0, 1]), 0.5).tolist() == [False, True]
    # scene_match keeps the float32 dtype, so the comparison survives the s8.3 matching
    sm = xd.scene_match(np.array([[10.5, 10.5], [80.0, 80.0]]), np.array([c32, np.float32(0.3)]),
                        np.array([[10.5, 10.5]]), np.array([0]), np.array([0]))
    assert sm[0].dtype == np.float32 and sm[0].tolist() == [np.float32(0.3), c32] and sm[1].tolist() == [False, True]
    assert xd.f1_curve([sm])["tp"][0] == 1
    assert xd.scene_match(np.array([[1.0, 1.0]]), [0.5], np.zeros((0, 2)), [], [])[0].dtype == np.float64
    # an empty crop of another dtype does not matter; mixed non-empty dtypes are refused
    assert xd.f1_curve([sm, (np.zeros(0), np.zeros(0, bool), 1)])["tp"][0] == 1
    with pytest.raises(ValueError):
        xd.f1_curve([sm, (np.array([0.2]), np.array([True]), 1)])


def test_choose_r_star_v3_rows_4o_7_9v_never_set_r_star():
    # the reviewer's case: version 2.0 lets row 4o set r* (0.50); C4 of version 3.0 does not (0.70)
    assert ev.choose_r_star({"2": 0.8, "4o": 0.5, "9": 0.8})["r_star"] == 0.5
    r = xd.choose_r_star_v3({"2": 0.8, "4o": 0.5, "9": 0.8})
    assert r["r_star"] == 0.70 and r["not_reached"] == [] and r["setter_rows"] == ["2", "9"]
    assert r["ignored_rows"] == ["4o"]
    r = xd.choose_r_star_v3({"2": 0.8, "7": 0.1, "9v": 0.2, "4o": 0.1, "9": 0.66, "5b": 0.9})
    assert r["r_star"] == 0.65 and r["setter_rows"] == ["2", "5b", "9"]
    assert xd.choose_r_star_v3({"2": 0.8, "3": 0.3}) == {"r_star": 0.65, "not_reached": ["3"],
                                                         "setter_rows": ["2", "3"], "ignored_rows": []}
    assert xd.choose_r_star_v3({2: 0.69, "6b": 0.9})["r_star"] == 0.65  # integer row keys are accepted
    assert xd.choose_r_star_v3({"2": 0.8, "9b": 0.3})["ignored_rows"] == ["9b"]  # 9b is not named in C4
    assert set(xd.R_STAR_SETTER_ROWS).isdisjoint(rule_v3.R_STAR_NEVER_SETS)
    assert set(xd.R_STAR_SETTER_ROWS) <= set(rule_v3.TABLE_ROWS)
    with pytest.raises(ValueError):
        xd.choose_r_star_v3({"2": 0.8, "row4o": 0.1})  # unknown row name
    with pytest.raises(ValueError):
        xd.choose_r_star_v3({"4o": 0.8, "7": 0.9})  # no setter row
    with pytest.raises(ValueError):
        xd.choose_r_star_v3({2: 0.8, "2": 0.7})
