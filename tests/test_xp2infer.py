"""The learned screens and the detector passes of one T scene (sarscreen.xp2infer; code round R5 of
xview3_dev/PHASE2_PLAN.md, P2-06).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 4 S-CLS and S-DET, 7.1 to 7.4, 7.6, 7.7 and 8.3), DEVIATIONS.md entries
4, 6 and 20 and the author decisions DEC21 item 1, DEC22 item 15 (a) and DEC25 items 2 and 3.

One synthetic array scene of 2,300 x 4,700 px (3 x 6 cells, 17 units, neither square nor a multiple of 800 px), stand-in
detectors with the input check of xnet.XDetector and a numpy stand-in for xnet.scls_logits; expected values are written
by hand or come from direct calls of the frozen functions. No test here imports torch or Ultralytics (the source text of
the installed library is read, not imported); tests/test_xnet_scls.py compares xnet.scls_logits with a model.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
import logging
import zlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import x_cachelist as cl
import x_tcachelist as tcl
from sarscreen import rule_v3, screens, windows, xdetect, xnet, xp2infer, xp2run, xroot, xrun
from sarscreen.xtypes import SceneGeometry

H, W, R, C = 2300, 4700, 3, 6
GEOM = SceneGeometry("t_1", rule_v3.T_SPLIT, H, W, (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32631)
UM = np.ones((R, C), bool)
UM[1, 3] = False
UNITS = np.flatnonzero(UM)  # 17: one batch of 16 and one of 1
NONE, ONE = -13.815509557963773, 13.815509557935018  # logit(1e-6) and logit(1 - 1e-6) of rule section 4
NET = {"reason": "network_output"}
FILES = sorted({name for names in xp2infer.WEIGHTS.values() for name in names})
SHAS = {name: format(i, "x") * 64 for i, name in enumerate(FILES, 1)}
#: bright patches of 16 x 16 px (row, column, VH in dB), on multiples of 4 so that a resize keeps them exact; the second
#: has its centre on the core edge y = 800, the third lies in the cell that is no unit, the fourth ends at row H - 4
PATCHES = ((100, 100, -10.0), (792, 1200, -30.0), (1000, 2600, -2.0), (2280, 4000, -6.0), (200, 3300, -20.0),
           (600, 3900, -2.0), (1700, 1604, -14.0))


@pytest.fixture(scope="module")
def planes():
    """Noisy sea with an invalid corner and the patches: VV at +10 dB (grey 255), the confidence coded in VH."""
    rng = np.random.default_rng(5)
    vv, vh = (rng.normal(m, 1.5, (H, W)).astype(np.float32) for m in (-20.0, -27.0))
    vv[:40, :60] = vh[:40, :60] = np.nan
    for r, c, db in PATCHES:
        vv[r:r + 16, c:c + 16], vh[r:r + 16, c:c + 16] = 10.0, db
    return vv, vh


class Stub(xnet.XDetector):
    """A detector without a model: the input check of xnet.XDetector.predict, at most one batch of 16 a call, and
    ``rule(image, k)`` -> (boxes, confidences) of the k-th window."""

    def __init__(self, size, rule):
        self.input_size, self.rule, self.batches, self.seen = size, rule, [], []

    def predict(self, images):
        images = [self._check(a) for a in images]
        assert 0 < len(images) <= 16
        self.batches.append(len(images))
        out = []
        for a in images:
            self.seen.append(a.copy())
            box, conf = self.rule(a, len(self.seen) - 1)
            out.append(xnet.Detections(boxes=np.array(box, np.float32).reshape(-1, 4), conf=np.array(conf, np.float32)))
        return out


def nothing(image, k):
    return (), ()


def never(*args, **kwargs):
    raise AssertionError("a network ran")


def bright(image, k):
    """The box of every patch of grey 255 in the first channel; its confidence is the grey value of the second."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((image[..., 0] == 255).astype(np.uint8))
    found = [(x, y, w, h) for x, y, w, h, _ in stats[1:]]
    conf = [image[y + h // 2, x + w // 2, 1] / 255 for x, y, w, h in found]
    return [(x, y, x + w, y + h) for x, y, w, h in found], conf


def weights(tag, model=None):
    size = 400 if tag == "400" else 800
    return xnet.SclsWeights(model=model, arch="stub", tag=tag, size=size, meta={}, sha256="0" * 64)


def dets(rows, cols, margin=48):
    """Dets from (window, centre x, centre y, confidence) in window pixels; every box is 20 x 12 px."""
    cell, x, y, conf = (np.array(v, np.float64) for v in zip(*rows))
    return xp2infer.Dets(cell.astype(np.int64), np.stack([x - 10, y - 6, x + 10, y + 6], 1).astype(np.float32),
                         conf.astype(np.float32), cols, margin)


def same(a, b) -> bool:
    return a.dtype == b.dtype and np.array_equal(a, b)


def grid_of(values, um=UM):
    """The (R, C) grid of {(row, column): score}: logit(1e-6) at the other units, -inf elsewhere."""
    g = np.where(um, NONE, -np.inf)
    for u, v in values.items():
        g[u] = v
    return g


# ------------------------------------------------------------------ constants


def test_kinds_weights_and_constants_equal_the_frozen_lists():
    assert xp2infer.INFER_KINDS == tcl.T_INFER_KINDS == tuple(xp2infer.GRIDS) == tuple(xp2infer.LISTS)
    assert xp2infer.INFER_KINDS == tuple(xp2infer.WEIGHTS) and xp2infer.LAYOUT_I == "xphase2 R5 layout 1"
    files = cl.required_files(["d_1", "d_2"], ["d_2"])
    assert {f"weights/{n}" for n in FILES} <= set(files) and len(FILES) == 4
    assert tuple(xp2infer.CLS_SCREEN) == xnet.SCLS_TAGS
    assert tuple(xp2infer.CLS_SCREEN.values()) == xp2infer.GRIDS["scls"]
    assert xp2infer.WEIGHTS["scls"] == tuple(f"x_scls_{tag}.pt" for tag in xp2infer.CLS_SCREEN)
    assert xp2infer.GRIDS["sdet"] == tuple(f"DET{f}" for f in rule_v3.DET_FACTORS)
    learned = {k for k, v in rule_v3.SCREEN_GRID.items() if v in ("CLS", "DET")}
    assert {g for v in xp2infer.GRIDS.values() for g in v} == learned


# ------------------------------------------------------------------ S-CLS


def test_cores_equal_network_window_in_unit_order_and_a_core_that_reads_back_different_is_an_error(planes, monkeypatch):
    """Rule section 4: the 800 x 800 core of every unit, rows below H and columns right of W 0."""
    store = xp2infer.scene_cores(*planes, GEOM, UM)
    assert type(store) is xnet.MemoryCoreStore and store.n == 17 and store.facts()["n"] == 17
    for i, u in enumerate(UNITS.tolist()):
        core = xdetect.network_window(*planes, 800 * (u // 6), 800 * (u % 6), 800)
        assert same(store.get(i), core), u
    assert store.get(16)[:700, :700].any() and not store.get(16)[700:].any() and not store.get(16)[:, 700:].any()
    broken = SimpleNamespace(compress=zlib.compress, decompress=lambda blob: bytes(800 * 800 * 3))
    monkeypatch.setattr(xp2infer, "zlib", broken)
    with pytest.raises(RuntimeError, match="compress"):
        xp2infer.scene_cores(*planes, GEOM, UM)


PASSES = {"scene_cores": lambda p, g, um: xp2infer.scene_cores(*p, g, um),
          "scls_grid": lambda p, g, um: xp2infer.scls_grid(weights("800"), None, g, um, device="cpu"),
          "detect_scene": lambda p, g, um: xp2infer.detect_scene(*p, g, um, Stub(896, never), margin=48),
          "sdet_scene": lambda p, g, um: xp2infer.sdet_scene(*p, g, um, Stub(896, never), 2)}
REFUSED = {"a D scene": ({"split": rule_v3.D_SPLIT}, UM, "T scenes"),
           "cells of 400 px": ({"unit": 400}, UM, "T scenes"),
           "a mask of integers": ({}, UM.astype(np.uint8), "unit_mask"),
           "a mask of another grid": ({}, UM.T, "unit_mask")}


@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("name", PASSES)
def test_every_pass_refuses_a_d_scene_another_cell_size_and_a_wrong_mask(planes, monkeypatch, name, case):
    """DEVIATIONS.md entry 4: the learned screens are scored on T only."""
    monkeypatch.setattr(xnet, "scls_logits", never)
    change, um, text = REFUSED[case]
    with pytest.raises(ValueError, match=text):
        PASSES[name](planes, dataclasses.replace(GEOM, **change), um)


@pytest.fixture(scope="module")
def store(planes):
    return xp2infer.scene_cores(*planes, GEOM, UM)


@pytest.mark.parametrize("tag, size, batch", [("800", 800, 16), ("400", 400, 32), ("half", 800, 16)])
def test_every_model_scores_the_units_with_its_own_size_and_batch(planes, store, monkeypatch, tag, size, batch):
    """Rule section 4 and DEC21 item 1: 800 px in batches of 16, 400 px in batches of 32; -inf off the units."""
    signature, calls = inspect.signature(xnet.scls_logits), []

    def logits(*args, **kwargs):
        a = signature.bind(*args, **kwargs).arguments
        calls.append((a["size"], a["batch"], a["device"]))
        return a["model"] + a["store"].batch(a["positions"]).mean(axis=(1, 2, 3))

    monkeypatch.setattr(xnet, "scls_logits", logits)
    got = xp2infer.scls_grid(weights(tag, model=7.0), store, GEOM, UM, device="some device")
    want = np.full((R, C), -np.inf)
    for r, c in zip(*np.nonzero(UM)):
        want[r, c] = 7.0 + xdetect.network_window(*planes, 800 * r, 800 * c, 800).mean()
    assert same(got, want) and calls == [(size, batch, "some device")] and len(set(want[UM])) == 17


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_logit_that_is_not_finite_is_a_stop(store, monkeypatch, bad):
    """DEC21 item 1: never a score at a unit; -inf would look like a legal one."""
    monkeypatch.setattr(xnet, "scls_logits", lambda m, s, pos, **kw: np.where(np.asarray(pos) == 16, bad, 0.5))
    with pytest.raises(xrun.RunStop, match="logit") as e:
        xp2infer.scls_grid(weights("half"), store, GEOM, UM, device="cpu")
    assert e.value.record_fields == NET


# ------------------------------------------------------------------ the detector passes


CONFS = ((), (0.31, 0.31, 0.0011), (0.9,))  # by window number: empty, a tie and one far below c_F1, one


def scripted(image, k):
    conf = CONFS[k % 3]
    return [(k, j, k + 10.5, j + 20) for j in range(len(conf))], conf


@pytest.mark.parametrize("margin, size", [(48, 896), (0, 800)])
def test_a_pass_runs_the_windows_of_all_units_in_row_major_order_in_batches_of_16(planes, monkeypatch, margin, size):
    """Rules 7.2, 7.3, 7.6 and 8.3: every window is network_window at the core origin less the margin, made for its
    batch and not before; all detections are kept in the order of the detector, as float32 (entry 20)."""
    real, made, at_call = xdetect.network_window, [], {}
    monkeypatch.setattr(xdetect, "network_window", lambda *a: made.append(1) or real(*a))

    def rule(image, k):
        at_call[k] = len(made)
        return scripted(image, k)

    det = Stub(size, rule)
    d = xp2infer.detect_scene(*planes, GEOM, UM, det, margin=margin)
    assert det.batches == [16, 1] and (at_call[0], at_call[16]) == (16, 17)
    for u, image in zip(UNITS.tolist(), det.seen, strict=True):
        assert same(image, xdetect.network_window(*planes, 800 * (u // 6) - margin, 800 * (u % 6) - margin, size)), u
    out = [scripted(None, k) for k in range(17)]
    assert same(d.cell, np.repeat(UNITS, [len(conf) for _, conf in out]).astype(np.int64))
    assert same(d.box, np.array([b for box, _ in out for b in box], np.float32))
    assert same(d.conf, np.array([c for _, conf in out for c in conf], np.float32))
    assert (d.cols, d.margin) == (6, margin) and len(d.conf) == 6 * 3 + 5


def test_a_detector_of_another_window_size_is_refused(planes):
    """Row 1 is never run by the 896 px detector, S-DET and rows 2 to 10 never by the 800 px one."""
    for size, run in ((896, lambda d: xp2infer.detect_scene(*planes, GEOM, UM, d, margin=0)),
                      (800, lambda d: xp2infer.detect_scene(*planes, GEOM, UM, d, margin=48)),
                      (800, lambda d: xp2infer.sdet_scene(*planes, GEOM, UM, d, 2))):
        det = Stub(size, nothing)
        with pytest.raises(ValueError, match="network input"):
            run(det)
        assert det.seen == []


def test_scene_boxes_and_merge_by_hand():
    """Rule 7.4: a detection belongs to the window whose half-open core holds its centre. Each row: window on the grid
    of 6 columns, centre (x, y) in pixels of the 896 px window, kept or not."""
    rows = [(0, 48.0, 48.0, True), (0, 47.75, 400.0, False), (0, 847.75, 400.0, True),
            (0, 848.0, 400.0, False), (1, 48.0, 400.0, True),  # scene x = 800: the second cell
            (0, 400.0, 848.0, False), (6, 400.0, 48.0, True),  # scene y = 800: the second row
            (12, 400.0, 47.75, False), (12, 400.0, 840.0, True),  # y = 2,392, below row H: a core like any other
            (17, 847.75, 847.75, True), (17, 848.0, 100.0, False)]
    raw = dets([(u, x, y, 0.2 + 0.1 * (i % 3)) for i, (u, x, y, _) in enumerate(rows)], 6)
    keep = np.array([k for *_, k in rows])
    d = xp2infer.merge(raw)
    assert same(d.cell, raw.cell[keep]) and same(d.box, raw.box[keep]) and same(d.conf, raw.conf[keep])
    assert (d.cols, d.margin) == (6, 48) and d.box.dtype == d.conf.dtype == np.float32
    row1 = dets([(8, 0.0, 0.0, 0.5), (8, 799.75, 5.0, 0.5), (8, 800.0, 5.0, 0.5), (8, 5.0, 800.0, 0.5)], 6, margin=0)
    assert same(xp2infer.merge(row1).box, row1.box[:2])
    box = np.array([[1.5, 2.5, 3.5, 4.75]] * 2, np.float32)
    d = xp2infer.Dets(np.array([8, 17]), box, np.ones(2, np.float32), 6, 48)
    want = [[1553.5, 754.5, 1555.5, 756.75], [3953.5, 1554.5, 3955.5, 1556.75]]  # origins (1552, 752) and (3952, 1552)
    assert same(xp2infer.scene_boxes(d), np.array(want))
    assert same(xp2infer.scene_boxes(d._replace(margin=0)), np.array(want) + 48)


@pytest.mark.s15(4)
@pytest.mark.parametrize("margin", [48, 0])
def test_the_merge_equals_the_ownership_merge_of_the_windows_module(margin):
    """Rule 7.4 on a grid of real size (37 x 31 cells), 30 detections a window with most centres within 0.002 px of an
    edge of its core, where float32 scene coordinates would change the owner."""
    rng, cols, cells = np.random.default_rng(4), 31, np.arange(0, 37 * 31, 3)
    near = rng.choice([margin, margin + 800], (len(cells), 30, 2)) + rng.uniform(-0.002, 0.002, (len(cells), 30, 2))
    centre = np.where(rng.random(near.shape) < 0.5, near, rng.uniform(0, 800 + 2 * margin, near.shape))
    half = rng.uniform(1, 30, near.shape)
    box = np.concatenate([centre - half, centre + half], axis=2).astype(np.float32)
    conf = rng.random(box.shape[:2]).astype(np.float32)
    raw = xp2infer.Dets(np.repeat(cells, 30), box.reshape(-1, 4), conf.reshape(-1), cols, margin)
    d = xp2infer.merge(raw)
    of = [windows.Window(800 * (c // cols), 800 * (c % cols), 800, margin) for c in cells.tolist()]
    want_box, want_conf, k = windows.ownership_merge(of, list(zip(box, conf)))
    assert same(xp2infer.scene_boxes(d), want_box) and same(d.cell, cells[k]) and same(d.conf.astype(float), want_conf)
    assert 2000 < len(d.conf) < len(raw.conf) - 2000


def test_a_scene_without_a_unit_runs_no_network_and_a_unit_without_a_detection_scores_logit_1e6(planes, monkeypatch):
    monkeypatch.setattr(xnet, "scls_logits", never)
    none, off = np.zeros((R, C), bool), np.full((R, C), -np.inf)
    assert xp2infer.scene_cores(*planes, GEOM, none).n == 0
    grids = {g: xp2infer.scls_grid(weights(t), None, GEOM, none, device="cpu") for t, g in xp2infer.CLS_SCREEN.items()}
    assert all(same(g, off) for g in grids.values())
    for um, want, det in ((none, off, lambda s: Stub(s, never)), (UM, grid_of({}), lambda s: Stub(s, nothing))):
        for margin in (0, 48):
            d = xp2infer.merge(xp2infer.detect_scene(*planes, GEOM, um, det(800 + 2 * margin), margin=margin))
            assert same(d.cell, np.zeros(0, np.int64)) and same(d.box, np.zeros((0, 4), np.float32))
            assert same(d.conf, np.zeros(0, np.float32)) and (d.cols, d.margin) == (6, margin)
            xp2infer.infer_cache("det896" if margin else "det800", GEOM, um, dict(zip(("unit", "box", "conf"), d)),
                                 {"x_yolo11s_best.pt": "a" * 64})
        arrays = {}
        for f in (2, 4):
            raw = xp2infer.sdet_scene(*planes, GEOM, um, det(896), f)
            arrays[f"DET{f}"] = xp2infer.sdet_grid(raw, um, f)
            arrays |= dict(zip((f"tile_{f}", f"box_{f}", f"conf_{f}"), raw))
            assert same(arrays[f"DET{f}"], want)
        xp2infer.infer_cache("sdet", GEOM, um, arrays, {"x_yolo11s_best.pt": "a" * 64})
    xp2infer.infer_cache("scls", GEOM, none, grids, {n: SHAS[n] for n in xp2infer.WEIGHTS["scls"]})


# ------------------------------------------------------------------ S-DET


def test_only_tiles_that_hold_a_unit_run(planes):
    """Rule section 4: tiles from the grid origin over f x f cells, cut at the grid; hand examples of 3 x 6 and 37 x
    31 cells."""
    def mask(shape, *cells):
        um = np.zeros(shape, bool)
        um[tuple(np.array(cells).T)] = True
        return um
    for um, f, tiles, cols in ((UM, 2, [0, 1, 2, 3, 4, 5], 3), (UM, 4, [0, 1], 2), (mask((3, 6), (2, 5)), 2, [5], 3),
                               (mask((3, 6), (2, 5)), 4, [1], 2),
                               (mask((3, 6), (1, 1), (0, 2), (2, 0)), 2, [0, 1, 3], 3),
                               (mask((3, 6), (2, 3)), 4, [0], 2), (mask((37, 31), (36, 28)), 4, [79], 8),
                               (mask((37, 31), (36, 30), (36, 0)), 2, [288, 303], 16)):
        got, n = xp2infer.tiles_of(um, f)
        assert same(got, np.array(tiles, np.int64)) and n == cols
    for f, tile in ((2, 5), (4, 1)):
        det = Stub(896, lambda image, k: ([(400, 400, 420, 420)], [0.5]))
        d = xp2infer.sdet_scene(*planes, GEOM, mask((3, 6), (2, 5)), det, f)
        assert len(det.seen) == 1 and d.cell.tolist() == [tile] and (d.cols, d.margin) == ([3, 2][f == 4], 48)


def _grey(x):
    """g of rule 7.1 written out: rint(255 (x + 50) / 60) in [0, 255], 0 at an invalid pixel."""
    v = np.clip(np.rint((np.where(np.isfinite(x), x, -50.0) + 50.0) * 4.25), 0, 255)
    return v.astype(np.uint8)


@pytest.mark.parametrize("f", [2, 4])
def test_every_tile_equals_the_block_mean_of_the_mapped_padded_scene(planes, f):
    """Rule section 4: the uint8 scene is downsampled with INTER_AREA, not the dB planes, then cut into tiles with a
    48 px margin and zero padding. INTER_AREA on uint8 is the block mean, rounded half up at f = 2 and half to even at
    f = 4 (measured for the pinned cv2)."""
    vv, vh = (p.astype(np.float64) for p in planes)
    rows, cols, pad = -(-R // f), -(-C // f), 48 * f
    big = np.zeros((rows * 800 * f + 2 * pad, cols * 800 * f + 2 * pad, 3), np.uint8)
    for ch, x in enumerate((vv, vh, (vv + vh) / 2)):
        big[pad:pad + H, pad:pad + W, ch] = _grey(x)
    h, w = big.shape[0] // f, big.shape[1] // f
    total = big.reshape(h, f, w, f, 3).sum(axis=(1, 3), dtype=np.uint32)
    small = ((total + 2) // 4 if f == 2 else np.rint(total / 16)).astype(np.uint8)
    det = Stub(896, nothing)
    xp2infer.sdet_scene(*planes, GEOM, UM, det, f)
    assert len(det.seen) == rows * cols
    for k, tile in enumerate(det.seen):
        i, j = 800 * (k // cols), 800 * (k % cols)
        assert same(tile, small[i:i + 896, j:j + 896]), k


def test_planted_patches_land_in_their_cells(planes):
    """Rule section 4: a centre is mapped back by f; rule 7.4: the 896 px pass keeps each patch once, in its cell."""
    confs = [np.float32(np.rint((db + 50) * 4.25) / 255) for *_, db in PATCHES]
    where = [((r + 8) // 800, (c + 8) // 800) for r, c, _ in PATCHES]
    best = {}
    for u, p in zip(where, confs):
        if UM[u]:
            best[u] = max(best.get(u, 0.0), float(p))
    assert len(best) == 5 and where[1] == (1, 1) and where[2] == (1, 3)
    want = grid_of({u: float(screens.logit(p)) for u, p in best.items()})
    for f in (2, 4):
        raw = xp2infer.sdet_scene(*planes, GEOM, UM, Stub(896, bright), f)
        assert same(xp2infer.sdet_grid(raw, UM, f), want), f
    d = xp2infer.merge(xp2infer.detect_scene(*planes, GEOM, UM, Stub(896, bright), margin=48))
    got = sorted(zip(d.cell.tolist(), map(tuple, xp2infer.scene_boxes(d).tolist()), d.conf.tolist()))
    assert got == sorted((u[0] * 6 + u[1], (c, r, c + 16, r + 16), float(p))
                         for u, (r, c, _), p in zip(where, PATCHES, confs) if UM[u])


def test_the_s_det_score_by_hand():
    """Rule section 4: the largest confidence of the owned detections whose centre, times f, lies in the core of the
    unit, clipped to [1e-6, 1 - 1e-6], as a logit in float64. 3 x 3 cells, f = 2: 2 x 2 tiles, window pixel 48 = tile
    pixel 0, 400 px a cell."""
    um = np.ones((3, 3), bool)
    um[1, 1] = False
    raw = dets([(0, 148, 148, 0.30), (0, 148, 160, 0.55), (0, 248, 148, 0.20),  # (0, 0): the largest of three
                (0, 448, 100, 0.10), (1, 20, 100, 0.80),  # (0, 1): the neighbour tile sees it in its margin
                (0, 100, 448, 0.25), (0, 100, 447.75, 0.40),  # centre on y = 800: (1, 0); just above: (0, 0)
                (0, 600, 600, 0.90),  # (1, 1), no unit
                (1, 600, 100, 0.95), (2, 100, 600, 0.95), (3, 600, 100, 0.95),  # column 4 and row 4: not on the grid
                (3, 100, 100, 1.0)], 2)  # (2, 2)
    want = grid_of({(0, 0): float(screens.logit(np.float32(0.55))), (0, 1): float(screens.logit(np.float32(0.10))),
                    (1, 0): float(screens.logit(np.float32(0.25))), (2, 2): ONE}, um)
    got = xp2infer.sdet_grid(raw, um, 2)
    assert same(got, want) and got[2, 0] == NONE and got[1, 1] == -np.inf
    um = np.ones((3, 6), bool)  # f = 4: 1 x 2 tiles, 200 px a cell
    raw = dets([(0, 248, 100, 0.5), (0, 848, 100, 0.7), (0, 148, 348, 0.0011), (1, 48, 100, 0.6),
                (1, 448, 648, 0.9)], 2)
    want = grid_of({(0, 1): 0.0, (1, 0): float(screens.logit(np.float32(0.0011))),  # no other lower limit than 0.001
                    (0, 4): float(screens.logit(np.float32(0.6)))}, um)
    assert same(xp2infer.sdet_grid(raw, um, 4), want)


def test_the_logit_equals_the_version_2_function_bit_for_bit():
    """screens.logit is the published form; xp2infer holds the same two lines so that screens is no producer."""
    p = np.concatenate([np.random.default_rng(0).random(200_000), [0.0, 1.0, 1e-6, 1 - 1e-6, 1e-7, np.float32(0.001)]])
    assert same(xp2infer._logit(p), screens.logit(p)) and rule_v3.DET_SCORE_EPS == 1e-6
    assert xp2infer._logit(np.array([0.0, 1.0])).tolist() == [NONE, ONE]


# ------------------------------------------------------------------ what the library does in silence


@pytest.fixture
def library_log():
    """The logger of the library in the state that it gives itself at import (level INFO), put back afterwards."""
    log = logging.getLogger(xp2infer.ULTRALYTICS_LOGGER)
    level, disabled = log.level, log.disabled
    log.setLevel(logging.INFO)
    log.disabled = False
    yield log
    log.setLevel(level)
    log.disabled = disabled


RUNS = {"detect_scene": lambda p, det: xp2infer.detect_scene(*p, GEOM, UM, det, margin=48),
        "sdet_scene": lambda p, det: xp2infer.sdet_scene(*p, GEOM, UM, det, 2)}


@pytest.mark.parametrize("name, at", [("detect_scene", 0), ("detect_scene", 16), ("sdet_scene", 5)])
def test_an_nms_cut_is_an_error_and_another_warning_is_not(planes, library_log, name, at):
    """DEC25 item 2: after its time limit the library returns the rest of the batch empty and only logs a warning."""
    def warns(text):
        def rule(image, k):
            if k == at:
                library_log.warning(text)
            return nothing(image, k)
        return rule
    handlers = list(library_log.handlers)
    with pytest.raises(RuntimeError, match="time limit"):
        RUNS[name](planes, Stub(896, warns("WARNING NMS time limit 2.800s exceeded")))
    assert RUNS[name](planes, Stub(896, warns("WARNING imgsz must be a multiple of 32"))).conf.size == 0
    assert library_log.handlers == handlers


def test_a_logger_that_hands_on_no_warning_is_an_error_before_the_detector_runs(planes, library_log):
    """YOLO_VERBOSE other than true sets the library's logger to ERROR: the watch would be blind."""
    for level, disabled in ((logging.ERROR, False), (logging.INFO, True)):
        library_log.setLevel(level)
        library_log.disabled = disabled
        for run in RUNS.values():
            det = Stub(896, nothing)
            with pytest.raises(RuntimeError, match="logger"):
                run(planes, det)
            assert det.seen == []


def test_the_installed_library_logs_the_cut_with_the_text_and_the_logger_that_are_watched():
    """Read from the source text of the installed Ultralytics, which is not imported."""
    folder = Path(importlib.util.find_spec("ultralytics").submodule_search_locations[0])
    nms, utils = (ast.parse((folder / "utils" / f).read_text(encoding="utf-8")) for f in ("nms.py", "__init__.py"))
    warnings = [ast.unparse(n) for n in ast.walk(nms) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == "LOGGER.warning"]
    assert len(warnings) == 1 and xp2infer.NMS_CUT in warnings[0]
    names = {t.id: ast.unparse(n.value) for n in utils.body if isinstance(n, ast.Assign) for t in n.targets
             if isinstance(t, ast.Name)}
    assert ast.literal_eval(names["LOGGING_NAME"]) == xp2infer.ULTRALYTICS_LOGGER
    assert names["LOGGER"].startswith("set_logging(LOGGING_NAME")


@pytest.mark.parametrize("field, bad", [("box", np.nan), ("box", np.inf), ("conf", np.nan), ("conf", np.inf)])
@pytest.mark.parametrize("name", RUNS)
def test_a_box_or_confidence_that_is_not_finite_is_a_stop(planes, name, field, bad):
    """DEC25 item 3 (h), in any window of a batch; without it the merge drops a NaN box without a word."""
    def rule(image, k):
        box, conf = [10.0, 10.0, 30.0, 30.0], 0.5
        if k != 5:
            return [box], [conf]
        return ([[bad] + box[1:]], [conf]) if field == "box" else ([box], [bad])
    with pytest.raises(xrun.RunStop, match="box or a confidence") as e:
        RUNS[name](planes, Stub(896, rule))
    assert e.value.record_fields == NET


# ------------------------------------------------------------------ the caches


def _lists(cols):
    """A raw list with a tie, an empty window and a confidence below c_F1."""
    return dets([(0, 100, 100, 0.31), (0, 300, 100, 0.31), (2, 100, 200, 0.0011), (2, 100, 300, 0.9)], cols)


def arrays_of(kind):
    if kind == "scls":
        return {g: np.where(UM, 0.25 + i, -np.inf) for i, g in enumerate(("CLS800", "CLS400", "CLS800_HALF"))}
    if kind != "sdet":
        return dict(zip(("unit", "box", "conf"), _lists(6)))
    out = {}
    for f in (2, 4):
        raw = dets([(0, 100, 100, 0.31), (1, 300, 100, 0.2 * f)], -(-6 // f))
        out |= {f"DET{f}": xp2infer.sdet_grid(raw, UM, f), **dict(zip((f"tile_{f}", f"box_{f}", f"conf_{f}"), raw))}
    return out


def cache_of(kind, um=UM):
    return xp2infer.infer_cache(kind, GEOM, um, arrays_of(kind), {n: SHAS[n] for n in xp2infer.WEIGHTS[kind]})


@pytest.mark.parametrize("kind", xp2infer.INFER_KINDS)
def test_a_cache_comes_back_as_it_was_with_its_weights_and_its_units(tmp_path, kind):
    arrays, meta = cache_of(kind)
    assert meta == {"cache_kind": kind, "layout": xp2infer.LAYOUT_I, "scene_id": "t_1", "rule_version": "4.0",
                    "weights": {n: SHAS[n] for n in xp2infer.WEIGHTS[kind]},
                    "units_sha256": xp2infer.units_sha256("t_1", UM)}
    assert set(arrays) == set(xp2infer.GRIDS[kind]) | set(xp2infer.LISTS[kind])
    prov = xp2run.p2_provenance(kind, gate_report_sha256="d" * 64)
    xrun.write_cache_npz(tmp_path / f"{kind}.npz", arrays, meta, provenance=prov, record_name=f"{kind}.npz")
    back, m = xrun.read_cache_npz(tmp_path / f"{kind}.npz")
    got = xp2infer.infer_from_cache(kind, back, m, GEOM)  # with the provenance among the metadata
    assert set(got) == set(arrays) and all(same(got[k], a) for k, a in arrays_of(kind).items())
    if kind == "sdet":
        for f, cols in ((2, 3), (4, 2)):
            d = xp2infer.dets_of(kind, got, GEOM, f)
            assert all(a is got[f"{n}_{f}"] for n, a in zip(("tile", "box", "conf"), d))
            assert (d.cols, d.margin) == (cols, 48)
            assert same(xp2infer.sdet_grid(d, UM, f), got[f"DET{f}"])
    elif kind != "scls":
        d = xp2infer.dets_of(kind, got, GEOM)
        assert all(a is got[n] for n, a in zip(("unit", "box", "conf"), d))
        assert (d.cols, d.margin) == (6, {"det800": 0, "det896": 48}[kind])


def test_units_sha256_names_the_scene_the_grid_and_the_units():
    """A window that was never run looks like one without a detection: a gained, a lost and a moved unit all show."""
    masks = [UM.copy() for _ in range(4)]
    masks[1][1, 3] = True  # gained
    masks[2][0, 0] = False  # lost
    masks[3][1, 3], masks[3][0, 0] = True, False  # the same number of units
    hashes = [xp2infer.units_sha256("t_1", m) for m in masks]
    hashes += [xp2infer.units_sha256("t_2", UM), xp2infer.units_sha256("t_1", UM.reshape(6, 3)),
               xp2infer.units_sha256("t_1", UM.reshape(2, 9)), xp2infer.units_sha256("t_1", np.ones((1, 1), bool))]
    assert len(set(hashes)) == 8 and all(len(h) == 64 for h in hashes) and masks[3].sum() == UM.sum()
    assert xp2infer.units_sha256("t_1", UM.copy()) == hashes[0] == cache_of("det800")[1]["units_sha256"]


def _set(name, value):
    return lambda arrays, meta: arrays.update({name: value(arrays[name])})


def _meta(**kw):
    return lambda arrays, meta: meta.update(kw)


def _nan(a):
    a = a.copy()
    a.flat[0] = np.nan
    return a


DAMAGES = {
    "float64 confidences": ("det896", _set("conf", lambda a: a.astype(np.float64))),
    "float64 boxes": ("det800", _set("box", lambda a: a.astype(np.float64))),
    "int32 units": ("det896", _set("unit", lambda a: a.astype(np.int32))),
    "float32 grid": ("scls", _set("CLS400", lambda a: a.astype(np.float32))),
    "a grid of another scene size": ("sdet", _set("DET2", lambda a: a[:2])),
    "a box too few": ("sdet", _set("box_4", lambda a: a[1:])),
    "a unit too few": ("det800", _set("unit", lambda a: a[1:])),
    "boxes as one row": ("det896", _set("box", lambda a: a.reshape(-1))),
    "a missing array": ("scls", lambda arrays, meta: arrays.pop("CLS800_HALF")),
    "no confidences": ("det896", lambda arrays, meta: arrays.pop("conf")),
    "an array too many": ("det896", lambda arrays, meta: arrays.update(origin=np.zeros((4, 2)))),
    "NaN in a grid": ("scls", _set("CLS800", _nan)),
    "NaN in a box": ("det800", _set("box", _nan)),
    "NaN confidence": ("sdet", _set("conf_2", _nan)),
    "another kind": ("det800", _meta(cache_kind="det896")),
    "another layout": ("sdet", _meta(layout="xphase2 R4 layout 1")),
    "another scene": ("scls", _meta(scene_id="t_2")),
    "another rule version": ("det896", _meta(rule_version="3.0")),
    "weights of another network": ("scls", _meta(weights={"x_yolo11s_best.pt": "a" * 64})),
    "a weight file too few": ("scls", _meta(weights={"x_scls_800.pt": "a" * 64, "x_scls_400.pt": "a" * 64})),
    "no weights": ("det800", lambda arrays, meta: meta.pop("weights")),
    "no units hash": ("sdet", lambda arrays, meta: meta.pop("units_sha256"))}


@pytest.mark.parametrize("case", DAMAGES)
def test_the_reader_refuses_another_layout(case):
    kind, damage = DAMAGES[case]
    arrays, meta = cache_of(kind)
    damage(arrays, meta)
    with pytest.raises(ValueError, match=f"^t_1 {kind}: "):
        xp2infer.infer_from_cache(kind, arrays, meta, GEOM)


def test_the_builder_refuses_what_the_reader_refuses():
    with pytest.raises(ValueError, match="^t_1 det896: "):
        xp2infer.infer_cache("det896", GEOM, UM, arrays_of("det896"), {"another.pt": "a" * 64})
    with pytest.raises(ValueError, match="^t_1 det896: "):
        xp2infer.infer_cache("det896", GEOM, UM, arrays_of("scls"), {n: SHAS[n] for n in xp2infer.WEIGHTS["det896"]})


# ------------------------------------------------------------------ what the module may import and name


SOURCE = Path(xp2infer.__file__)


def _imports(path: Path):
    """(package modules, other top-level modules) that a file of src/sarscreen imports, anywhere in it."""
    inside, outside = set(), set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.level == 1:
            inside.update([n.module.split(".")[0]] if n.module else [a.name for a in n.names])
        elif isinstance(n, ast.ImportFrom):
            outside.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            outside.update(a.name.split(".")[0] for a in n.names)
    return inside, outside


def test_every_imported_file_is_a_producer_of_the_learned_caches():
    """DEC25 item 3 (k): 21 files make a learned cache stale; xrun, xroot and mpslock (they write, gate and lock) are
    left out, as in phase 1."""
    direct, outside = _imports(SOURCE)
    assert direct == {"rule_v3", "rule_v4", "xdetect", "xnet", "xrun", "xtypes"}
    assert outside == {"__future__", "cv2", "logging", "numpy", "typing", "zlib"}
    src, seen, todo = xroot.PROJECT / "src" / "sarscreen", {"xp2infer"}, set(direct)
    while todo:
        m = todo.pop()
        if m not in seen and (src / f"{m}.py").is_file():
            seen.add(m)
            todo |= _imports(src / f"{m}.py")[0]
    assert {"xrun", "xroot", "mpslock"} <= seen
    assert {f"src/sarscreen/{m}.py" for m in seen - {"xrun", "xroot", "mpslock"}} <= set(xp2run.INFER_PRODUCERS)
    new = {f"src/sarscreen/{m}.py" for m in ("xdetect", "xnet", "xp2infer")}
    assert set(xp2run.INFER_PRODUCERS) - set(xp2run.P2_PRODUCERS) == new and len(xp2run.INFER_PRODUCERS) == 21
    assert set(xp2run.P2_PRODUCERS) < set(xp2run.INFER_PRODUCERS)


def test_the_source_resizes_with_inter_area_names_no_label_and_opens_no_file():
    """INTER_LINEAR gives the same bytes at f = 2, so only the text can show it there; the S-CLS resize to 400 px is the
    one of xnet.scls_input."""
    text = SOURCE.read_text(encoding="utf-8")
    assert text.count("interpolation=cv2.INTER_AREA") == 1 == text.count("cv2.resize(") and text.isascii()
    for word in ("INTER_LINEAR", "INTER_NEAREST", "label", "n_ship", "public.csv", "open(", "Path(", "t_order"):
        assert word not in text, word
    scls = inspect.getsource(xnet.scls_input)
    assert "interpolation=cv2.INTER_AREA" in scls and "INTER_LINEAR" not in scls
