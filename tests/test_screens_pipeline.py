"""Screens, timed pipelines, timing harness and the MPS lock on synthetic SAR-like scenes."""

import os
import threading

import cv2
import numpy as np
import pytest
from scipy import ndimage

from sarscreen import calibrate as cal
from sarscreen import evaluate as ev
from sarscreen import lsssdd, mpslock, pipelines, rule, screens, seamask, synthetic, timing

G = synthetic.TEST_GEOMETRY


def _auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def bright_spot_detector(windows):
    """Dummy detector: connected bright regions (> 200) become boxes with confidence 0.9."""
    out = []
    for w in windows:
        lab, n = ndimage.label(w > 200)
        boxes = []
        for sl in ndimage.find_objects(lab):
            boxes.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
        b = np.asarray(boxes, float).reshape(-1, 4)
        out.append((b, np.full(b.shape[0], 0.9)))
    return out


@pytest.fixture(scope="module")
def scene():
    return synthetic.make_scene(G, seed=21, n_point=60, n_extended=12, range_gradient_db=4.0)


def test_screen_scores_on_synthetic_scene(scene):
    lm = seamask.land_mask(seamask.block_means(scene.vv), seamask.block_means(scene.vh), "V1")
    n = lsssdd.ships_per_unit(scene.boxes, G)
    s = screens.cfar_scores(scene.vv, scene.vh, lm, G, strip_rows=400)
    assert s.shape == (G.n_rows, G.n_cols)
    group = seamask.coastal(seamask.land_fraction(lm.L, G))
    assert 0 < group.sum() < group.size
    sea = (group == 0) & np.isfinite(s)
    assert _auc(s[sea & (n > 0)], s[sea & (n == 0)]) > 0.9  # open sea: ships stand out
    sea_s = screens.sea_scores(lm.L, G)
    assert sea_s.min() >= 0 and sea_s.max() == 1.0
    assert np.array_equal(screens.oracle_scores(n) >= 0.5, n > 0)
    for pol in ("vv", "vh"):
        sp = screens.cfar_scores(scene.vv, scene.vh, lm, G, pol=pol, strip_rows=400)
        assert np.all(sp <= s + 1e-6)
    assert screens.nominal_threshold(1e-6) == pytest.approx(4.753, abs=1e-3)
    assert screens.grid_for("DET2")[1] == -14.0


def test_classifier_input_and_scores(scene):
    x = screens.classifier_input(scene.vv, scene.vh, 3, 4, G, size=G.unit)
    assert x.shape == (3, G.unit, G.unit) and x.dtype == np.float32
    raw = x.transpose(1, 2, 0) * screens.IMAGENET_STD + screens.IMAGENET_MEAN
    np.testing.assert_allclose(raw[..., 2], 0.5 * (raw[..., 0] + raw[..., 1]), atol=1e-5)
    np.testing.assert_allclose(raw[..., 0], lsssdd.crop_unit(scene.vv, 3, 4, G) / 255.0, atol=1e-5)
    assert screens.classifier_input(scene.vv, scene.vh, 0, 0, G, size=G.unit // 2).shape == (3, 40, 40)
    calls = []

    def predict(batch):
        calls.append(batch.shape[0])
        return batch[:, 0].mean(axis=(1, 2))

    s = screens.classifier_scores(scene.vv, scene.vh, predict, G, size=G.unit, batch=64)
    assert s.shape == (G.n_rows, G.n_cols) and np.isfinite(s).all() and max(calls) == 64


def test_detector_pass_scores_map_back_by_factor():
    vv = np.full((G.H, G.W), 40, np.uint8)
    vv[805:815, 1205:1215] = 255  # one bright target in unit (10, 15)
    for f in (2, 4):
        s = screens.detector_pass_scores(vv, bright_spot_detector, G, factor=f, margin=8, core=G.unit)
        assert s[10, 15] == pytest.approx(screens.logit(0.9))
        others = np.delete(s.ravel(), 10 * G.n_cols + 15)
        assert np.all(others == pytest.approx(screens.logit(1e-6)))


def _write_scene(tmp_path, sc, k):
    vv_p, vh_p = tmp_path / f"{k:02d}_vv.jpg", tmp_path / f"{k:02d}_vh.jpg"
    cv2.imwrite(str(vv_p), sc.vv, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(vh_p), sc.vh, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return vv_p, vh_p


def test_pipelines_end_to_end(tmp_path, scene):
    vv_p, vh_p = _write_scene(tmp_path, scene, 11)
    n = lsssdd.ships_per_unit(scene.boxes, G)
    job = pipelines.SceneJob(11, vv_p, vh_p, t_open=6.0, t_coastal=4.0, oracle_keep=n > 0)
    outs = {}
    for kind in ("official", "exhaustive", "exhaustive_pf", "sea", "cfar_nominal", "cfar", "cfar_9v", "oracle", "det"):
        run = pipelines.make_pipeline(kind, bright_spot_detector, G, margin=16, det_factor=2)
        (boxes, conf, keep), times = run(job)
        outs[kind] = (boxes, conf, keep)
        assert set(timing.STAGES) <= set(times) and times["total"] >= max(times[s] for s in timing.STAGES)
        assert times["total"] == pytest.approx(sum(times[s] for s in timing.STAGES), rel=0.05, abs=1e-3)
    assert outs["exhaustive"][2].all() and outs["exhaustive_pf"][2].all()
    assert outs["cfar"][2].sum() < outs["exhaustive"][2].sum()
    assert np.array_equal(outs["oracle"][2], n > 0)
    # land post-filter only removes detections; screened rows are subsets of row 3 (same windows)
    assert outs["exhaustive_pf"][0].shape[0] <= outs["exhaustive"][0].shape[0]
    full = {tuple(b) for b in outs["exhaustive_pf"][0].tolist()}
    assert {tuple(b) for b in outs["cfar"][0].tolist()} <= full
    # the cfar row equals row 3 filtered by its kept units (section 7: per-window independence)
    b, c = ev.row_detections(outs["exhaustive_pf"][0], outs["exhaustive_pf"][1], outs["cfar"][2].ravel(), None, G)
    assert {tuple(x) for x in b.tolist()} == {tuple(x) for x in outs["cfar"][0].tolist()}
    # row 9v: VV-only mask, groups and AK flags; keeps at most what its own scores allow
    assert outs["cfar_9v"][2].sum() < outs["exhaustive"][2].sum()


@pytest.mark.s15(8)
def test_concurrent_decode_equals_sequential(tmp_path, scene):
    """Section 15 (8): VV and VH decoded in two threads are identical to sequential decoding."""
    vv_p, vh_p = _write_scene(tmp_path, scene, 12)
    a = lsssdd.load_planes(vv_p, vh_p, G, concurrent=False)
    b = lsssdd.load_planes(vv_p, vh_p, G, concurrent=True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(a[0], lsssdd.load_plane(vv_p, G))
    vv_only = lsssdd.load_planes(vv_p, None, G)
    assert vv_only[1] is None and np.array_equal(vv_only[0], a[0])


def test_timed_cfar_implementation_measures_are_exact(tmp_path, scene):
    """Section 8.9 [A1]: thread counts, strip heights, the banded mask and concurrent decoding change
    no output of the S-CFAR pipelines (rows 9 and 9v)."""
    s_ref, lm_ref = screens.cfar_and_mask(scene.vv, scene.vh, "V1", G, workers=1, strip_rows=1600, mask_workers=1,
                                          bm_workers=1)
    for w, sr in ((10, 160), (3, 400), (10, rule.CFAR_STRIP_ROWS)):
        s, lm = screens.cfar_and_mask(scene.vv, scene.vh, "V1", G, workers=w, strip_rows=sr)
        assert all(np.array_equal(s[k], s_ref[k]) for k in ("max", "vv", "vh"))
        assert np.array_equal(lm.L, lm_ref.L) and np.array_equal(lm.N, lm_ref.N)
    # same as the mask-first route of screens.cfar_scores
    lm1 = seamask.land_mask(seamask.block_means(scene.vv), seamask.block_means(scene.vh), "V1")
    assert np.array_equal(screens.cfar_scores(scene.vv, scene.vh, lm1, G, strip_rows=400), s_ref["max"])
    vv_p, vh_p = _write_scene(tmp_path, scene, 13)
    job = pipelines.SceneJob(13, vv_p, vh_p, t_open=6.0, t_coastal=4.0)
    for kind in ("cfar", "cfar_9v"):
        outs = []
        for conc, w, sr in ((False, 1, 1600), (True, 10, 400)):
            run = pipelines.make_pipeline(kind, bright_spot_detector, G, margin=16, concurrent_decode=conc,
                                          cfar_workers=w, strip_rows=sr, mask_workers=1 if not conc else 4,
                                          bm_workers=1 if not conc else 2)
            outs.append(run(job)[0])
        assert all(np.array_equal(x, y) for x, y in zip(outs[0], outs[1]))


def test_timing_session_structure_and_seeded_order():
    order = []

    def make(name, delay):
        def run(scene):
            sw = timing.Stopwatch()
            with sw.stage("decode"):
                order.append((name, scene))
            with sw.stage("detector"):
                np.linalg.svd(np.ones((delay, delay)))
            return None, sw.result()
        return run

    pipes = {"a": make("a", 30), "b": make("b", 60)}
    res = timing.run_session(pipes, [11, 12], repeats=3, warmup=1, seed=7, max_load=None, log=lambda m: None)
    first = list(order)
    order.clear()
    timing.run_session(pipes, [11, 12], repeats=3, warmup=1, seed=7, max_load=None, log=lambda m: None)
    assert order == first and first[:2] == [("a", 11), ("b", 11)]  # warm-up runs first, then shuffled rounds
    assert set(res["summary"]) == {"a", "b"} and set(res["summary"]["a"]) == {"11", "12"}
    assert res["summary"]["a"]["11"]["total"]["n"] == 3
    assert len(res["runs"]) == 4 and "environment" in res
    assert set(timing.medians(res["summary"], "b")) == {"11", "12"}


def test_mps_lock(tmp_path):
    lock = tmp_path / ".mps_lock"
    with mpslock.mps_lock(lock, log=lambda m: None):
        assert lock.is_dir()
        with pytest.raises(mpslock.LockBusy):
            with mpslock.mps_lock(lock, wait=False):
                pass
        with pytest.raises(TimeoutError):
            with mpslock.mps_lock(lock, wait=True, poll_s=0.01, timeout_s=0.05, log=lambda m: None):
                pass
        assert lock.is_dir()  # a failed attempt never removes another holder's lock
    assert not lock.exists()
    with pytest.raises(FileNotFoundError):
        with mpslock.mps_lock(tmp_path / "missing" / ".mps_lock"):
            pass
    # waiting acquisition succeeds once the holder releases
    os.mkdir(lock)
    t = threading.Timer(0.1, lambda: os.rmdir(lock))
    t.start()
    with mpslock.mps_lock(lock, poll_s=0.02, timeout_s=5, log=lambda m: None):
        assert lock.is_dir()
    t.join()
    assert not lock.exists()


def test_unit_table_from_scene_feeds_calibration(scene):
    lm = seamask.land_mask(seamask.block_means(scene.vv), seamask.block_means(scene.vh), "V1")
    s = screens.cfar_scores(scene.vv, scene.vh, lm, G, strip_rows=400)
    group = seamask.coastal(seamask.land_fraction(lm.L, G))
    n = lsssdd.ships_per_unit(scene.boxes, G)
    per = {k: {"score": s, "group": group, "n_ships": n} for k in rule.SCENES}
    u = cal.build_units(per, G)
    folds = cal.design_leave_one_out(u, rule.SCENES, 0.10, rule.threshold_grid("CFAR"), True)
    summ = ev.summarise_folds(u, folds)["pooled"]
    assert summ["n_units"] == 15 * G.n_units and summ["kept_fraction"] < 1.0
