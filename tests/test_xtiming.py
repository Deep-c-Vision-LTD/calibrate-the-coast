"""The 13 timed pipelines of the speed test and their GFLOPs parts (sarscreen.xtiming; code round R7 of
xview3_dev/PHASE2_PLAN.md, P2-10; R7_SHEET.md sections 3 and 8.1).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 8.8 to 8.11) and the author decisions DEC20 (QD2 to QD6, QD8), DEC21
items 1 and 4 and DEC31 items 1, 2 and 6.

Synthetic T scene folders (tests/_xsynth.write_scene: 2 x 3 cells of 800 px, 5 units, land columns, ships, bathymetry),
their sealed values from one xp2cache.pass_t_compute each, the Stub detector of tests/test_xp2infer.py and a numpy
stand-in for xnet.scls_logits. Fake clocks (timing.time replaced), recording syncs; no test imports torch, sleeps or
reads the machine's load. Known answers are literal numbers or plain loops written here.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, NamedTuple

import numpy as np
import pytest

import _xsynth as xs
from sarscreen import (calibrate, evaluate, rule_v3, timing, xcalibrate, xcfar, xdetect, xguard, xmask, xnet,
                       xp1cache, xp2cache, xp2infer, xp2table, xroot, xtiming, xview3)
from sarscreen.xtypes import SceneGeometry
from test_xp2infer import Stub, bright

# ------------------------------------------------------------------ the world (used by tests/test_x_timing_script.py)

H, W, LAND = 1000, 2100, 304  # padded to 1600 x 2400: 2 x 3 cells; cell (2, 3) holds no valid pixel (no unit)
#: ships of 16 x 16 px (row, column, VH in dB): VV +10 dB (grey 255); the Stub's confidence is the VH grey value. The
#: second has its centre on the core edge y = 800, the third lies on land
PATCHES = ((200, 1000, -10.0), (792, 1200, -20.0), (300, 1900, -6.0), (900, 400, -2.0))
#: kind -> (write_scene options, contour column or None for an empty member): rule B, C-X3 misaligned, C-X3 empty member
KINDS = {"b": ({}, W - LAND), "far": ({}, 300), "empty": ({}, None)}


def planes(seed: int = 3) -> dict:
    """Sea, land in the last 304 columns, an island of 12 x 12 blocks, a no-data wedge, no valid pixel in cell (2, 3),
    four point targets of make_planes and the PATCHES."""
    p = xs.make_planes(H, W, seed=seed, land_cols=LAND, wedge_cols=60)
    rng = np.random.default_rng(seed)
    p["vv"][320:512, 320:512] = 5.0 + rng.normal(0.0, 1.0, (192, 192))
    p["vh"][320:512, 320:512] = -2.0 + rng.normal(0.0, 1.0, (192, 192))
    p["vv"][800:, 1600:] = p["vh"][800:, 1600:] = xs.NODATA
    for r, c, db in PATCHES:
        p["vv"][r:r + 16, c:c + 16], p["vh"][r:r + 16, c:c + 16] = 10.0, db
    return p


class World(NamedTuple):
    """One synthetic T scene: its folder behind a synthetic gate and its sealed values (pass-t, in memory)."""

    files: object  # xview3.SceneFiles
    geom: object  # SceneGeometry
    gate: object
    contours: list  # the shoreline member as read (pass-t's input)
    tc: object  # xp2cache.TCompute
    caches: dict  # {kind: (arrays, meta)} of xp2cache.pass_t_caches, as the T caches would hold them
    cx3: bool  # the C-X3 flag of the sealed official meta


def t_scene(root, sid: str, kind: str = "b") -> World:
    """Write the T scene ``sid`` under root/public and compute its sealed values with one xp2cache.pass_t_compute.
    kind "b": rule B (contour on the land edge); "far": C-X3 misaligned (contour at column 300); "empty": C-X3 with an
    empty shoreline member."""
    options, col = KINDS[kind]
    xs.write_scene(root, "public", sid, H=H, W=W, land_cols=LAND, planes=planes(), **options)
    gate = xroot.synthetic_gate(root)
    files = xview3.locate_scene(root, "public", sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    rows = np.arange(0, H, 25, dtype=np.float64)
    contours = [] if col is None else [np.column_stack([rows, np.full(rows.shape, float(col))])]
    geom = xview3.scene_geometry(infos["vv"], sid, "public")
    tc = xp2cache.pass_t_compute(files, infos, geom, contours, gate=gate)
    caches = xp2cache.pass_t_caches(tc)
    return World(files, geom, gate, contours, tc, caches, bool(caches["official"][1]["cx3"]))


@pytest.fixture(scope="module")
def worlds(tmp_path_factory) -> Dict[str, World]:
    root = tmp_path_factory.mktemp("xtiming_data")
    return {kind: t_scene(root, f"t_{kind}", kind) for kind in KINDS}


def test_the_world_has_land_both_groups_a_scene_without_a_unit_and_both_c_x3_forms(worlds):
    b, far, empty = (worlds[k] for k in KINDS)
    assert [w.cx3 for w in (b, far, empty)] == [False, True, True]
    assert b.tc.validity.unit_mask.tolist() == [[True, True, True], [True, True, False]]
    assert int(b.tc.mask.L.sum()) > 0 and b.tc.groups.group.tolist() == [[0, 0, 1], [0, 0, 1]]
    assert far.tc.groups.group.tolist() == [[1, 0, 1], [1, 0, 0]] and empty.tc.groups.group.tolist() == [[1, 0, 1],
                                                                                                        [0, 0, 0]]


# ------------------------------------------------------------------ stand-ins, hand folds and the expected values

T_NOM = 4.753424308822899  # Phi^-1(1 - 1e-6), rule section 4 row 7
SHIP_ON_LAND = (1908.0, 308.0)  # the centre of the third patch, a land block of L
#: hand thresholds (open sea, coastal) of the exactly checked rows on the S-CFAR scores 39.196, 48.241, 4.790 (row 1)
#: and 46.487, 46.375 (row 2) and the S-SEA scores 0.95, 1.0, 0.62 / 1.0, 1.0 of the world; 9b differs from 9 on two
#: units of t_b
PAIRS = {"4": (0.99, 0.5), "7": (T_NOM, T_NOM), "8": (40.0, 40.0), "9": (46.4, 4.0), "9b": (46.0, 5.0),
         "10": (1.0, 1.0)}
ORACLE = np.array([[2.0, 0.0, 1.0], [1.0, 0.0, -np.inf]])  # S-ORACLE n_u at the units, -inf at the cell (2, 3)
LEARNED_GRID = {"5": "CLS800", "5b": "CLS400", "6": "DET2", "6b": "DET4"}


@pytest.fixture(autouse=True)
def _fake_perf_counter(monkeypatch):
    """timing.Stopwatch reads timing.time.perf_counter: a clock that stands still unless a test moves it."""
    monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter=lambda: 0.0))


class Model:
    """A numpy S-CLS model: the logit of a batch is the mean of its network input; records its calls."""

    def __init__(self, log=None):
        self.log = [] if log is None else log

    def eval(self):
        return self

    def __call__(self, x):
        self.log.append("forward")
        return np.asarray(x, np.float64).mean(axis=(1, 2, 3))


def scls_logits(model, store, positions, *, size, batch, device):
    """xnet.scls_logits without torch: eval, then the batches of ``batch`` positions through xnet.scls_input."""
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    out = np.empty(pos.size, dtype=np.float64)
    model.eval()
    for b0 in range(0, pos.size, int(batch)):
        out[b0:b0 + batch] = model(xnet.scls_input(store.batch(pos[b0:b0 + int(batch)]), size))
    return out


def weights(tag, model):
    return xnet.SclsWeights(model=model, arch="stub", tag=tag, size=400 if tag == "400" else 800, meta={},
                            sha256="0" * 64)


def nets(log=None):
    return xtiming.Nets(Stub(800, bright), Stub(896, bright), weights("800", Model(log)), weights("400", Model(log)),
                        "cpu")


def thr(t_open, t_coastal):
    return {calibrate.OPEN: calibrate.Threshold(float(t_open), 0, None, "given", True, math.nan, math.nan, math.nan),
            calibrate.COASTAL: calibrate.Threshold(float(t_coastal), 0, None, "given", True, math.nan, math.nan,
                                                   math.nan)}


def keep_by_hand(score, group, um, pair):
    """The comparison of rule section 5 by a plain loop: a unit is kept iff its score >= the threshold of its group."""
    keep = np.zeros(um.shape, bool)
    for r, c in zip(*np.nonzero(um)):
        keep[r, c] = score[r, c] >= pair[int(group[r, c])]
    return keep


def contour_file(path: Path, w: World) -> Path:
    """The contour file of R7_SHEET.md section 3.4: the cached vertices in file order as one float64 (n, 2) array."""
    parts = xp1cache.contours_from_cache(w.caches["official"][0])
    np.save(path, np.concatenate(parts) if parts else np.zeros((0, 2)), allow_pickle=False)
    return path


def decoded(w: World):
    dec = xview3.decode_scene(w.files, {}, gate=w.gate, **xp2cache.T_DECODE_KWARGS)
    return dec.vv, dec.vh


def sealed_scene(w: World, contour, pairs=PAIRS, place=1) -> xtiming.TimedScene:
    """A TimedScene with the sealed values of the world: L, groups and score_CFAR of the pass-t caches, learned grids
    and the det800 and det896 passes of the Stub over every unit, hand folds, the keep sets by plain loops and the
    detections of every row by xp2table.row_detections_t on the cached passes."""
    geom, um = w.geom, w.tc.validity.unit_mask
    vv, vh = decoded(w)
    L = xp2cache.landmask_t_from_cache(*w.caches["landmask"], geom)
    group = w.caches["groups"][0]["group"]
    score_cfar = w.caches["cfar_cells"][0]["score_CFAR"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xnet, "scls_logits", scls_logits)
        grids = {f"CLS{t}": xp2infer.scls_grid(weights(t, Model()), xp2infer.scene_cores(vv, vh, geom, um), geom, um,
                                               device="cpu") for t in ("800", "400")}
    grids |= {f"DET{f}": xp2infer.sdet_grid(xp2infer.sdet_scene(vv, vh, geom, um, Stub(896, bright), f), um, f)
              for f in (2, 4)}
    scores = {"4": np.round(1.0 - w.caches["groups"][0]["f_land"], 4), "10": ORACLE,
              **{r: score_cfar for r in xtiming.CFAR_ROWS}, **{r: grids[g] for r, g in LEARNED_GRID.items()}}
    pairs = {**pairs, **{r: (np.sort(grids[g][um])[2],) * 2 for r, g in LEARNED_GRID.items()}}
    keep = {r: um.copy() for r in ("1", "2", "3")}
    for r, s in scores.items():
        keep[r] = keep_by_hand(s, np.zeros_like(group) if r in ("7", "8") else group, um, pairs[r])
    unit_of = np.full(geom.R * geom.C, -1, np.int64)
    unit_of[np.flatnonzero(um)] = np.arange(int(um.sum()))
    boxes = {}
    for kind, size, m in (("det800", 800, 0), ("det896", 896, 48)):
        d = xp2infer.merge(xp2infer.detect_scene(vv, vh, geom, um, Stub(size, bright), margin=m))
        b = xp2infer.scene_boxes(d)
        boxes[kind] = xp2table.Boxes(unit_of[d.cell], xdetect.box_centres(b), d.conf, evaluate.on_land(b, L, 16))
    scene = xp2table.TScene(boxes, None, None)
    token = xguard.synthetic_token()
    dets = {r: xp2table.row_detections_t(token, scene, r, keep[r][um]) for r in xtiming.TIMED_ROWS}
    expected = xtiming.Expected(L, group, score_cfar, keep, grids, dets)
    return xtiming.TimedScene(place, w.files, geom, w.cx3, contour if w.cx3 else None,
                              {r: thr(*p) for r, p in pairs.items()}, group, ORACLE, expected)


@pytest.fixture(scope="module")
def scenes(worlds, tmp_path_factory) -> Dict[str, xtiming.TimedScene]:
    folder = tmp_path_factory.mktemp("xtiming_results")
    return {k: sealed_scene(w, contour_file(folder / f"timing_contour_{i + 1}.npy", w))
            for i, (k, w) in enumerate(worlds.items())}


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr(xnet, "scls_logits", scls_logits)


def run(w: World, scene, row, net=None, sync=lambda: None):
    return xtiming.make_pipelines(net or nets(), gate=w.gate, sync=sync)[row](scene)


def same(a, b) -> bool:
    return isinstance(a, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


# ------------------------------------------------------------------ constants and refusals


def test_the_timed_rows_and_row_sets_are_those_of_the_sheet():
    assert xtiming.TIMED_ROWS == ("1", "2", "3", "4", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")
    assert xtiming.MASK_ROWS == ("3", "4", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")
    assert xtiming.MASK_THREAD_ROWS == xtiming.CFAR_ROWS == ("7", "8", "9", "9b")
    assert xtiming.GROUP_THREAD_ROWS == ("4", "5", "5b", "6", "6b", "9", "9b")
    assert xtiming.SINGLE_T_ROWS == ("7", "8") and xtiming.LEARNED_ROWS == ("5", "5b", "6", "6b")
    assert xtiming.TIMING_ALPHA == 0.05
    assert dict(xtiming.DECODE_KWARGS) == {"vv_only": False, "threads_per_band": 1, "count_values": False,
                                           "concurrent": True}


@pytest.mark.parametrize("row", ["4o", "11", 9])
def test_make_pipelines_refuses_a_row_that_is_not_timed(worlds, row):
    """Rule 8.9: row 4o is not timed; every other row of Table I has a pipeline."""
    pipes = xtiming.make_pipelines(nets(), gate=worlds["b"].gate, sync=lambda: None)
    assert tuple(pipes) == xtiming.TIMED_ROWS
    with pytest.raises(ValueError, match="not timed"):
        pipes[row]


def test_paths_name_the_files_each_row_reads(scenes):
    """QD1: the page cache is warmed with VV and VH; the bathymetry in the group rows, the contour file on C-X3."""
    b, far = scenes["b"], scenes["far"]
    for row in xtiming.TIMED_ROWS:
        group = row in xtiming.GROUP_THREAD_ROWS
        assert b.paths(row) == (b.files.vv, b.files.vh) + ((b.files.bathymetry,) if group else ()), row
        assert far.paths(row) == (far.files.vv, far.files.vh) + ((far.contour,) if group else ()), row
    assert far.contour.name == "timing_contour_2.npy" and b.contour is None


# ------------------------------------------------------------------ L, groups and score_CFAR bit for bit (QD5 (a))


@pytest.mark.s15(7)
@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("kind", list(KINDS))
def test_timed_l_groups_and_score_cfar_equal_pass_t_bit_for_bit(worlds, scenes, stand_in, monkeypatch, kind, workers):
    """IF s14 (the timed-L test) and rule 8.9 (results identical to the single-threaded computation): every row that
    makes L, the groups or the S-CFAR grid gives the arrays of pass-t, with 1 and 4 median workers."""
    monkeypatch.setattr(xp1cache, "LANDMASK_WORKERS", workers)
    w, scene = worlds[kind], scenes[kind]
    for row in xtiming.TIMED_ROWS:
        out, _ = run(w, scene, row)
        assert out.row == row
        if row in xtiming.MASK_ROWS:
            assert same(out.L, w.tc.mask.L), row
        else:
            assert out.L is None and same(out.keep, w.tc.validity.unit_mask), row
        if row in xtiming.GROUP_THREAD_ROWS:
            assert same(out.group, w.tc.groups.group), row
        elif row == "10":
            assert out.group is scene.group
        else:
            assert out.group is None, row
        if row in xtiming.CFAR_ROWS:
            assert same(out.score, w.tc.cells[800].scores["CFAR"]), row
        assert set(xtiming.check_outputs(row, out, scene.expected)["exact"].values()) <= {True}, row


def test_the_world_c_x3_contour_files_hold_the_cached_vertices(worlds, scenes):
    """R7_SHEET.md 3.4: the vertices of the file equal those of the cached list; an empty member is a (0, 2) array."""
    for kind in ("far", "empty"):
        v = np.load(scenes[kind].contour, allow_pickle=False)
        assert v.dtype == np.float64 and v.ndim == 2 and v.shape[1] == 2
        assert same(xmask.contour_vertices_xy(v), xmask.contour_vertices_xy(worlds[kind].contours))
    assert np.load(scenes["empty"].contour).shape == (0, 2) and len(np.load(scenes["far"].contour)) == 40


@pytest.mark.parametrize("row", ["4", "9"])
@pytest.mark.parametrize("kind", ["far", "empty"])
def test_a_c_x3_group_thread_reads_the_contour_file_then_waits_for_the_timed_l(worlds, scenes, monkeypatch, kind, row):
    """Rule 8.8 and QD4: on a C-X3 scene the group thread reads the contour file while L is not known yet, then takes
    f_land of the timed L; never the bathymetry, the alignment test or scene_groups."""
    main, log, loaded, lock = threading.get_ident(), [], threading.Event(), threading.Lock()

    def note(name):
        with lock:
            log.append((name, threading.get_ident()))

    real_load, real_mask, real_contour = np.load, xp2cache._land_mask, xmask.groups_contour

    def load(*a, **k):
        note("load")
        out = real_load(*a, **k)
        loaded.set()
        return out

    def mask(*a, **k):
        assert loaded.wait(60), "the group thread did not read the contour file before L was known"
        out = real_mask(*a, **k)
        note("L")
        return out

    def contour(vertices, f_land, geom):
        note("groups_contour")
        assert same(f_land, xmask.land_fraction(worlds[kind].tc.mask.L, geom))
        return real_contour(vertices, f_land, geom)

    monkeypatch.setattr(np, "load", load)
    monkeypatch.setattr(xp2cache, "_land_mask", mask)
    monkeypatch.setattr(xmask, "groups_contour", contour)
    for name in ("load_bathymetry", "official_land_blocks", "groups_rule_b"):
        monkeypatch.setattr(xview3 if name == "load_bathymetry" else xmask, name, never)
    for name in ("scene_groups", "contour_alignment"):
        monkeypatch.setattr(xmask, name, never)
    out, _ = run(worlds[kind], scenes[kind], row)
    assert same(out.group, worlds[kind].tc.groups.group)
    names = [n for n, _ in log]
    assert names == ["load", "L", "groups_contour"]
    side = {t for n, t in log if n != "L"}
    assert len(side) == 1 and main not in side


@pytest.mark.parametrize("row", ["4", "9"])
def test_a_land_mask_that_raises_ends_the_run_and_the_waiting_group_thread(worlds, scenes, monkeypatch, row):
    """A C-X3 group thread waits for L: when the mask raises (on the main thread in row 4, on its own thread in row 9)
    the error reaches the caller and no thread is left waiting."""
    def boom(*a, **k):
        raise RuntimeError("mask failed")

    monkeypatch.setattr(xp2cache, "_land_mask", boom)
    got = []

    def call():
        try:
            run(worlds["far"], scenes["far"], row)
        except Exception as e:
            got.append(e)

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive() and len(got) == 1 and isinstance(got[0], RuntimeError) and str(got[0]) == "mask failed"


def never(*a, **k):
    raise AssertionError("called")


# ------------------------------------------------------------------ keep sets (QD2, QD3, DEC27 item 4)


def test_the_keep_sets_of_the_exact_rows_equal_keep_units_and_the_hand_values(worlds, scenes):
    """Rows 3, 4, 7, 8, 9, 9b and 10: calibrate.keep_units with the scene's folds and the Table I keep sets (here the
    plain loop on the sealed scores), and by hand on t_b."""
    w, scene = worlds["b"], scenes["b"]
    um = w.tc.validity.unit_mask
    hand = {"3": [[1, 1, 1], [1, 1, 0]], "4": [[0, 1, 1], [1, 1, 0]], "7": [[1, 1, 1], [1, 1, 0]],
            "8": [[0, 1, 0], [1, 1, 0]], "9": [[0, 1, 1], [1, 0, 0]], "9b": [[0, 1, 0], [1, 1, 0]],
            "10": [[1, 0, 1], [1, 0, 0]]}
    for row, want in hand.items():
        out, _ = run(w, scene, row)
        assert out.keep.astype(int).tolist() == want, row
        assert same(out.keep, scene.expected.keep[row]), row
        if row != "3":
            g = np.zeros(um.shape, np.int8) if out.group is None else out.group
            units = calibrate.Units(scene=np.zeros(5), score=out.score[um], group=g[um], n_ships=np.zeros(5))
            assert out.keep[um].tolist() == calibrate.keep_units(units, np.arange(5), scene.folds[row]).tolist()
    assert hand["9"] != hand["9b"]


def test_row_9b_takes_its_own_fold_and_row_10_the_sealed_group_grid(worlds, scenes):
    """QD2: 9b the design (a) fold, never the (b') fold of row 9; QD3: row 10 compares with the sealed groups."""
    w, scene = worlds["far"], scenes["far"]
    folds = dict(scene.folds)
    folds["9b"] = folds["9"]
    out_9b, _ = run(w, scene._replace(folds=folds), "9b")
    out_9, _ = run(w, scene, "9")
    assert same(out_9b.keep, out_9.keep) and not same(out_9b.keep, scene.expected.keep["9b"])
    folds = {**scene.folds, "10": thr(1.5, 0.5)}  # n_u 2, 0, 1 / 1, 0 with the groups 1, 0, 1 / 1, 0 of t_far
    out_10, _ = run(w, scene._replace(folds=folds), "10")
    assert out_10.keep.astype(int).tolist() == [[1, 0, 1], [1, 0, 0]]
    other = np.where(scene.group == 1, 0, 1).astype(np.int8)
    out_10, _ = run(w, scene._replace(folds=folds, group=other), "10")
    assert out_10.keep.astype(int).tolist() == [[1, 0, 0], [0, 0, 0]] and out_10.group is other


def test_a_minus_inf_threshold_keeps_every_unit_and_no_other_cell(worlds, scenes):
    w, scene = worlds["b"], scenes["b"]
    for row in ("4", "7", "9", "10"):
        out, _ = run(w, scene._replace(folds={**scene.folds, row: thr(-np.inf, -np.inf)}), row)
        assert same(out.keep, w.tc.validity.unit_mask), row


def test_row_4_rounds_s_sea_to_4_decimals(worlds, scenes, monkeypatch):
    """DEC27 item 4: 2,340 land blocks in a core give 1 - 0.936 = 0.06399999999999995 unrounded and 0.064 rounded;
    the unit is kept at t = 0.064 (the unrounded mutant drops it)."""
    L = np.zeros((100, 150), bool)
    L[0:46, 50:100] = True
    L[46, 50:90] = True
    assert int(L[:50, 50:100].sum()) == 2340 and 1.0 - 2340 / 2500 < 0.064
    monkeypatch.setattr(xp2cache, "_land_mask", lambda *a, **k: SimpleNamespace(L=L))
    scene = scenes["b"]
    out, _ = run(worlds["b"], scene._replace(folds={**scene.folds, "4": thr(0.064, 2.0)}), "4")
    assert out.score[0, 1] == 0.064 and out.keep.astype(int).tolist() == [[1, 1, 0], [1, 1, 0]]


@pytest.mark.parametrize("kind", ["b", "far"])
def test_the_learned_rows_score_their_own_sealed_grid(worlds, scenes, stand_in, kind):
    """Rows 5, 5b, 6 and 6b: S-CLS 800, S-CLS 400 (the 400 px resize inside xnet.scls_input), S-DET f = 2 and 4; with
    the stand-ins every grid equals the sealed one; the two S-CLS grids differ (the Stub's S-DET grids of f = 2 and 4
    are equal: the tile counts of the detection test tell them apart)."""
    w, scene = worlds[kind], scenes[kind]
    grids = scene.expected.grids
    assert not same(grids["CLS800"], grids["CLS400"])
    for row, name in LEARNED_GRID.items():
        out, _ = run(w, scene, row)
        assert same(out.score, grids[name]), row
        logged = xtiming.check_outputs(row, out, scene.expected)["logged"]
        assert logged["keep_differ"] == 0 and logged["score_max_abs"] == 0.0 and logged["dets_equal"] is True, row


# ------------------------------------------------------------------ detections (rule sections 7.4, 7.5 and 8.3)


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_detections_of_every_row_equal_the_cached_pass_filtered_as_table_i(worlds, scenes, stand_in, kind):
    """PLAN 916: with the Stub every row gives xp2table.row_detections_t of the cached pass, in order; the windows
    that ran are the kept units; rows 1 and 2 keep the ship on land, rows 3 to 10 drop it."""
    w, scene = worlds[kind], scenes[kind]
    for row in xtiming.TIMED_ROWS:
        net = nets()
        out, _ = run(w, scene, row, net)
        want = scene.expected.dets[row]
        assert same(xdetect.box_centres(out.boxes), want.xy) and same(out.conf, want.conf), row
        assert out.boxes.dtype == np.float64 and out.cell.dtype == np.int64 and len(out.cell) == len(out.conf)
        det = net.det800 if row == "1" else net.det896
        windows = len(det.seen) - (len(xp2infer.tiles_of(w.tc.validity.unit_mask, {"6": 2, "6b": 4}[row])[0])
                                   if row in ("6", "6b") else 0)
        assert windows == int(out.keep.sum()), row
        on_land = SHIP_ON_LAND in [tuple(p) for p in xdetect.box_centres(out.boxes).tolist()]
        assert on_land == (row in ("1", "2")), row
        check = xtiming.check_outputs(row, out, scene.expected)
        assert check["logged"]["dets_equal"] is True and check["logged"]["dets_timed"] == len(want.conf), row
    assert len(scene.expected.dets["2"].conf) == 9 and len(scene.expected.dets["3"].conf) == 7


# ------------------------------------------------------------------ the stage ledger (rule 8.8, QD6, DEC31 item 1)

#: callee -> the power of two by which it moves the fake clock
POWERS = {"decode_scene": 0, "scene_validity": 1, "_land_mask": 2, "load_bathymetry": 3, "official_land_blocks": 4,
          "groups_rule_b": 5, "groups_contour": 6, "land_fraction": 7, "sea_score": 8, "scls_grid": 9, "sdet_scene": 10,
          "sdet_grid": 11, "block_max_x3": 12, "anchor_800": 13, "keep_units": 14, "detect_scene": 15, "merge": 16,
          "scene_boxes": 17, "on_land": 18, "predict": 19}
OWNERS = {"decode_scene": xview3, "load_bathymetry": xview3, "scene_validity": xp1cache, "_land_mask": xp2cache,
          "anchor_800": xp2cache, "official_land_blocks": xmask, "groups_rule_b": xmask, "groups_contour": xmask,
          "land_fraction": xmask, "sea_score": xcalibrate, "scls_grid": xp2infer, "sdet_scene": xp2infer,
          "sdet_grid": xp2infer, "detect_scene": xp2infer, "merge": xp2infer, "scene_boxes": xp2infer,
          "block_max_x3": xcfar, "keep_units": calibrate, "on_land": evaluate}
GROUP_CALLS = {"load_bathymetry", "official_land_blocks", "groups_rule_b", "groups_contour"}


class Ledger:
    """A fake clock moved only by the callees, a recording sync, and every call with its thread and sync count."""

    def __init__(self, monkeypatch):
        self.now, self.syncs, self.calls, self.lock = 0.0, 0, [], threading.Lock()
        monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter=lambda: self.now))
        for name, owner in OWNERS.items():
            monkeypatch.setattr(owner, name, self.wrap(name, getattr(owner, name)))

    def note(self, name):
        with self.lock:
            self.calls.append((name, threading.get_ident(), self.syncs))
            self.now += 2.0 ** POWERS[name]

    def wrap(self, name, real):
        def wrapped(*a, **k):
            out = real(*a, **k)
            self.note(name)
            return out
        return wrapped

    def sync(self):
        with self.lock:
            self.syncs += 1


class LedgerStub(Stub):
    def __init__(self, size, ledger):
        super().__init__(size, bright)
        self.ledger = ledger

    def predict(self, images):
        out = super().predict(images)
        self.ledger.note("predict")
        return out


@pytest.mark.parametrize("row", xtiming.TIMED_ROWS)
@pytest.mark.parametrize("kind", ["b", "far"])
def test_the_stage_ledger_places_every_call_in_its_stage_and_thread(worlds, scenes, stand_in, monkeypatch, kind, row):
    """Rule 8.8: the mask inside the screen stage of rows 3 to 10, in its own thread only next to the CFAR strips
    (DEC31 item 1); the groups in their own thread in the group-wise rows and nowhere else (QD3); predict only in the
    detector stage but for the S-DET tiles; on_land never in rows 1 and 2; a sync at every stage boundary; the stage
    times sum to the total."""
    led = Ledger(monkeypatch)
    main, mask_row = threading.get_ident(), row in xtiming.MASK_ROWS
    net = xtiming.Nets(LedgerStub(800, led), LedgerStub(896, led), weights("800", Model()), weights("400", Model()),
                       "cpu")
    out, times = xtiming.make_pipelines(net, gate=worlds[kind].gate, sync=led.sync)[row](scenes[kind])
    assert led.syncs == (8 if mask_row else 6)
    stage_at = dict(zip((1, 3, 5, 7), timing.STAGES if mask_row else ("decode", "detector", "merge")))
    stages = {}
    for name, tid, n in led.calls:
        assert n in stage_at, (name, n)  # every call inside a stage
        stages.setdefault(name, set()).add((stage_at[n], tid == main))
    assert stages["decode_scene"] == stages["scene_validity"] == {("decode", True)}
    assert stages.get("_land_mask") == ({("screen", row not in xtiming.CFAR_ROWS)} if mask_row else None)
    groups = {(s, m) for name in GROUP_CALLS & set(stages) for s, m in stages[name]}
    assert groups == ({("screen", False)} if row in xtiming.GROUP_THREAD_ROWS else set())
    want = {"6": {("screen", True), ("detector", True)}, "6b": {("screen", True), ("detector", True)}}
    assert stages["predict"] == want.get(row, {("detector", True)})
    assert stages["detect_scene"] == {("detector", True)}
    assert stages.get("on_land") == ({("merge", True)} if mask_row else None)
    assert ("merge", True) in stages["merge"] and ("merge", True) in stages["scene_boxes"]
    assert stages.get("block_max_x3") == ({("screen", True)} if row in xtiming.CFAR_ROWS else None)
    spent = {s: 0.0 for s in timing.STAGES}
    for name, _, n in led.calls:
        spent[stage_at[n]] += 2.0 ** POWERS[name]
    assert {s: times[s] for s in timing.STAGES} == spent and set(times) == {*timing.STAGES, "total"}
    assert times["total"] == sum(times[s] for s in timing.STAGES) == led.now and (times["screen"] > 0) == mask_row


def handshake(monkeypatch, a, b):
    """Two callees (owner, name) patched so that each sets its own Event, then asserts that the other's Event is set
    within 20 s, then runs the real function; returns the two Events. Work that runs at the same time passes at once;
    work done one after the other fails after 20 s."""
    on = {a: threading.Event(), b: threading.Event()}

    def patch(me, other):
        owner, name = me
        real = getattr(owner, name)

        def wrapped(*x, **k):
            on[me].set()
            assert on[other].wait(20), f"{other[1]} did not run while {name} ran"
            return real(*x, **k)
        monkeypatch.setattr(owner, name, wrapped)

    patch(a, b)
    patch(b, a)
    return on[a], on[b]


@pytest.mark.parametrize("row", ["7", "8", "9", "9b"])
def test_the_mask_thread_runs_next_to_the_cfar_strips(worlds, scenes, monkeypatch, row):
    """Rule 8.8 and DEC31 item 1: in the CFAR rows the land mask runs in its own thread while the main thread computes
    the block maxima (kills "mask.result() before block_max_x3")."""
    on = handshake(monkeypatch, (xp2cache, "_land_mask"), (xcfar, "block_max_x3"))
    run(worlds["b"], scenes["b"], row)
    assert all(e.is_set() for e in on)


@pytest.mark.parametrize("row", ["4", "5", "5b", "6", "6b", "9", "9b"])
def test_the_rule_b_group_thread_runs_next_to_the_mask(worlds, scenes, stand_in, monkeypatch, row):
    """Rule 8.8: on a rule-B scene the group thread (bathymetry, official land blocks, rule B) is under way while the
    land mask runs, on the main thread in rows 4 to 6b and on its own thread in rows 9 and 9b (kills "group.result()
    right after the submit" in rows 4 to 6b)."""
    on = handshake(monkeypatch, (xp2cache, "_land_mask"), (xmask, "groups_rule_b"))
    run(worlds["b"], scenes["b"], row)
    assert all(e.is_set() for e in on)


@pytest.mark.parametrize("row", ["9", "9b"])
def test_the_rule_b_group_thread_runs_next_to_the_cfar_strips(worlds, scenes, stand_in, monkeypatch, row):
    """Rule 8.8 in rows 9 and 9b: the group thread is under way while the CFAR strips run (kills "group.result()
    right after the submit" there, which the handshake with the mask thread cannot see)."""
    on = handshake(monkeypatch, (xmask, "groups_rule_b"), (xcfar, "block_max_x3"))
    run(worlds["b"], scenes["b"], row)
    assert all(e.is_set() for e in on)


# ------------------------------------------------------------------ the S-CLS store (DEC31 item 2) and argument pins

GEOM = SceneGeometry("t_1", rule_v3.T_SPLIT, 2300, 4700, (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32631)
UM = np.ones((3, 6), bool)
UM[1, 3] = False  # 17 units: one batch of 16 and one of 1 at 800 px, one of 17 at 400 px


@pytest.mark.parametrize("tag, batches", [("800", [16, 1]), ("400", [17])])
def test_lazy_cores_give_the_logits_of_scene_cores_with_the_same_batches(monkeypatch, tag, batches):
    """DEC31 item 2: every core is cut from the decoded planes when its batch needs it, without compression; the
    network sees the bytes of xp2infer.scene_cores in the same batches (DEC21 item 1: 16 at 800 px, 32 at 400 px)."""
    rng = np.random.default_rng(5)
    vv, vh = (rng.normal(m, 1.5, (2300, 4700)).astype(np.float32) for m in (-20.0, -27.0))
    vv[:40, :60] = vh[:40, :60] = np.nan
    seen = {}

    def logits(model, store, positions, **kw):
        log = seen.setdefault(type(store).__name__, [])

        class Spy:
            def batch(self, idx):
                log.append(np.asarray(idx).tolist())
                return store.batch(idx)

        return scls_logits(model, Spy(), positions, **kw)

    monkeypatch.setattr(xnet, "scls_logits", logits)
    lazy = xtiming.LazyCores(vv, vh, GEOM, UM)
    store = xp2infer.scene_cores(vv, vh, GEOM, UM)
    assert lazy.n == store.n == 17 and lazy.facts() == {} and isinstance(lazy, xnet._CoreStore)
    for i in range(17):
        assert same(lazy.get(i), store.get(i)), i
    got = [xp2infer.scls_grid(weights(tag, Model()), s, GEOM, UM, device="cpu") for s in (lazy, store)]
    assert same(got[0], got[1]) and np.isfinite(got[0][UM]).all()
    assert seen["LazyCores"] == seen["MemoryCoreStore"] and [len(b) for b in seen["LazyCores"]] == batches


@pytest.mark.parametrize("row", ["5", "5b"])
def test_the_timed_s_cls_rows_cut_lazy_cores_on_the_device_of_the_nets(worlds, scenes, stand_in, monkeypatch, row):
    """DEC31 item 2 and R7_SHEET.md section 3: rows 5 and 5b hand xp2infer.scls_grid a LazyCores, never the compressed
    store of xp2infer.scene_cores (kills "scene_cores in the timed stage"), and the device of Nets, cpu here and not
    xnet's default mps (kills "device=xnet.DEFAULT_DEVICE")."""
    seen, real = [], xp2infer.scls_grid

    def spy(w, store, *a, **k):
        seen.append((type(store), k.get("device")))
        return real(w, store, *a, **k)

    monkeypatch.setattr(xp2infer, "scene_cores", never)
    monkeypatch.setattr(xp2infer, "scls_grid", spy)
    net = nets()
    assert net.device == "cpu" != xnet.DEFAULT_DEVICE
    run(worlds["b"], scenes["b"], row, net)
    assert seen == [(xtiming.LazyCores, "cpu")]


def test_the_timed_calls_take_the_arguments_of_rule_8_9(worlds, scenes, stand_in, monkeypatch):
    """Rule 8.8 and 8.9: decode in two concurrent threads, one thread per band, both bands, no G0-X item 8 counts;
    block maxima of the primary statistic in 1,600-row strips with a 32-row halo on 10 threads; 4 median workers."""
    calls = {}

    def spy(owner, name):
        real = getattr(owner, name)

        def wrapped(*a, **k):
            calls.setdefault(name, []).append((a, k))
            return real(*a, **k)
        monkeypatch.setattr(owner, name, wrapped)

    for owner, name in ((xview3, "decode_scene"), (xcfar, "block_max_x3"), (xmask, "land_mask_v4")):
        spy(owner, name)
    run(worlds["b"], scenes["b"], "9")
    (a, k), = calls["decode_scene"]
    assert a == (worlds["b"].files, {}) and k == {"gate": worlds["b"].gate, "vv_only": False, "threads_per_band": 1,
                                                   "count_values": False, "concurrent": True}
    (a, k), = calls["block_max_x3"]
    assert k == {"statistics": ("max",), "strip_rows": 1600, "halo": 32, "workers": 10}
    (a, k), = calls["land_mask_v4"]
    assert k["workers"] == 4 and a[2] == "V1"


# ------------------------------------------------------------------ check_outputs (QD5 (a)) and Nets.checked (DEC21 4)


@pytest.mark.parametrize("row, names", [("9", ("L", "group", "score_cfar", "keep")), ("7", ("L", "score_cfar", "keep")),
                                        ("10", ("L", "keep")), ("4", ("L", "group", "keep")), ("5", ("L", "group")),
                                        ("3", ("L", "keep")), ("2", ())])
def test_check_outputs_is_false_for_each_exact_name_on_one_altered_cell(worlds, scenes, stand_in, row, names):
    scene = scenes["b"]
    out, _ = run(worlds["b"], scene, row)
    check = xtiming.check_outputs(row, out, scene.expected)
    assert check["exact"] == {n: True for n in names} and set(check) == {"exact", "logged"}
    field = {"L": "L", "group": "group", "score_cfar": "score", "keep": "keep"}
    for name in names:
        a = getattr(out, field[name]).copy()
        a[0, 1] = not a[0, 1] if a.dtype == bool else (a[0, 1] + 1 if a.dtype.kind == "f" else 1 - a[0, 1])
        changed = xtiming.check_outputs(row, out._replace(**{field[name]: a}), scene.expected)["exact"]
        assert changed == {n: n != name for n in names}, name
    if names:  # array_equal on the same dtype only
        assert xtiming.check_outputs(row, out._replace(L=out.L.astype(np.uint8)), scene.expected)["exact"]["L"] is False


def test_check_outputs_logs_detections_of_every_row_and_learned_differences(worlds, scenes, stand_in):
    scene = scenes["b"]
    out, _ = run(worlds["b"], scene, "10")
    got = xtiming.check_outputs("10", out, scene.expected)["logged"]
    assert got == {"dets_timed": 3, "dets_expected": 3, "dets_equal": True}  # 2 in (1, 1), 1 in (2, 1), none on land
    fewer = out._replace(boxes=out.boxes[1:], conf=out.conf[1:], cell=out.cell[1:])
    assert xtiming.check_outputs("10", fewer, scene.expected)["logged"] == {"dets_timed": 2, "dets_expected": 3,
                                                                              "dets_equal": False}
    other = out._replace(conf=out.conf + np.float32(0.125))
    assert xtiming.check_outputs("10", other, scene.expected)["logged"]["dets_equal"] is False
    out, _ = run(worlds["b"], scene, "6")
    logged = xtiming.check_outputs("6", out, scene.expected)["logged"]
    assert logged["keep_differ"] == 0 and logged["score_max_abs"] == 0.0 and logged["dets_equal"] is True
    score, keep = out.score.copy(), out.keep.copy()
    score[1, 0] += 0.25
    keep[0, 0], keep[1, 1] = not keep[0, 0], not keep[1, 1]
    logged = xtiming.check_outputs("6", out._replace(score=score, keep=keep), scene.expected)["logged"]
    assert logged["keep_differ"] == 2 and logged["score_max_abs"] == 0.25 and set(logged) == {
        "keep_differ", "score_max_abs", "dets_timed", "dets_expected", "dets_equal"}


@pytest.mark.parametrize("row", ["2", "5", "5b", "6", "1"])
def test_checked_networks_call_the_check_before_and_after_every_forward(worlds, scenes, stand_in, row):
    """DEC21 item 4: NNPACK is asserted off around every CPU forward; the outputs do not change."""
    log = []

    class Logged(Stub):
        def predict(self, images):
            log.append("predict")
            return super().predict(images)

    net = xtiming.Nets(Logged(800, bright), Logged(896, bright), weights("800", Model(log)), weights("400", Model(log)),
                       "cpu")
    checked = net.checked(lambda: log.append("check"))
    assert checked.device == "cpu" and type(checked) is xtiming.Nets
    out, _ = run(worlds["b"], scenes["b"], row, checked)
    plain, _ = run(worlds["b"], scenes["b"], row)
    assert same(out.boxes, plain.boxes) and same(out.keep, plain.keep)
    assert log and len(log) % 3 == 0
    for i in range(0, len(log), 3):
        assert log[i] == log[i + 2] == "check" and log[i + 1] in ("predict", "forward"), log[i:i + 3]
    assert ("forward" in log) == (row in ("5", "5b"))


# ------------------------------------------------------------------ GFLOPs (rule 8.11, QD8, DEC31 item 6)

#: H 1000 x W 2100: H' 1600, W' 2400, 2 x 3 cells, 100 x 150 blocks
SMALL = SceneGeometry("t_1", rule_v3.T_SPLIT, 1000, 2100, (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32631)
UM_S = np.array([[1, 1, 1], [1, 1, 0]], bool)
KEEP_S = np.array([[0, 1, 1], [1, 0, 0]], bool)
#: in-raster pixels of the 896 px windows at (800 r - 48, 800 c - 48): rows 848 (r 0), 248 (r 1); columns 848, 896, 548
W896 = {(r, c): (848, 248)[r] * (848, 896, 548)[c] for r in range(2) for c in range(3)}
#: and of the 800 px cores: rows 800, 200; columns 800, 800, 500
C800 = {(r, c): (800, 200)[r] * (800, 800, 500)[c] for r in range(2) for c in range(3)}


@pytest.mark.parametrize("row", xtiming.TIMED_ROWS)
def test_pass_counts_by_hand_on_a_small_geometry(row):
    keep = UM_S if row in ("1", "2", "3") else KEEP_S
    got = xtiming.pass_counts(row, keep, UM_S, SMALL)
    units = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    if row == "1":
        windows, mapped = 5, sum(C800[u] for u in units)
        assert mapped == 2000000
    else:
        ran = [u for u in units if keep[u]]
        windows, mapped = len(ran), sum(W896[u] for u in ran)
    assert row != "9" or mapped == 848 * 896 + 848 * 548 + 248 * 848 == 1434816
    tiles = {"6": 2, "6b": 1}.get(row, 0)  # f = 2: tiles 0 and 1 of a 1 x 2 tile grid; f = 4: tile 0
    # f = 2: source windows of 1,792 px at (-96, -96) and (-96, 1504): 1000 x 1696 + 1000 x 596; f = 4: the whole raster
    mapped_tiles = {"6": 1000 * 1696 + 1000 * 596, "6b": 1000 * 2100}.get(row, 0)
    assert got == {"windows": windows, "scls": 5 if row in ("5", "5b") else 0, "tiles": tiles,
                   "mapped_windows": mapped, "mapped_cores": 2000000 if row in ("5", "5b") else 0,
                   "mapped_tiles": mapped_tiles}


def cfar_by_hand(geom, strip_rows, halo, chunk=128):
    """S-CFAR by plain loops over the strips and chunks of xcfar.block_max_x3 (per element: validity 6, S3v 4, per band
    clip 1, maximum 1, scale 1, exp 1, 3 x 3 sums 4 on the chunk with its halo row; S3v > 0, den and undefined 1 each,
    the 2 x 2 pooling 3 per pooled pixel, per band J / den 1 and 2 x 2 maxima 3, log10 1 and x 10 1 per pooled pixel;
    per strip n_q 9 and per band 21 per pooled pixel with the halo, 8 + 1 per pooled output pixel; per block 13 and 4
    per cell)."""
    total, Wp, wp = 0, geom.Wp, geom.Wp // 2
    r0 = 0
    while r0 < geom.Hp:
        r1 = min(geom.Hp, r0 + strip_rows)
        a0, a1 = max(0, r0 - halo), min(geom.Hp, r1 + halo)
        c0 = a0
        while c0 < a1:
            c1 = min(a1, c0 + chunk)
            e = min(a1, c1 + 1) - max(a0, c0 - 1)
            m = c1 - c0
            pooled = (m // 2) * wp
            total += 6 * e * Wp + 4 * e * Wp + 3 * m * Wp + 3 * pooled
            total += 2 * ((1 + 1 + 1 + 1 + 4) * e * Wp + m * Wp + 3 * pooled + 2 * pooled)
            c0 = c1
        total += 9 * ((a1 - a0) // 2) * wp + 2 * (21 * ((a1 - a0) // 2) * wp + 9 * ((r1 - r0) // 2) * wp)
        r0 = r1
    return total + 13 * (geom.Hp // 16) * (geom.Wp // 16) + 4 * geom.R * geom.C


def test_the_s_cfar_count_equals_the_hand_count_and_reads_the_strip_constants(monkeypatch):
    # one strip of 1,600 rows: chunk rows 13 (12 of 128, one of 64), rows with halo 129 + 11 x 130 + 65 = 1,624:
    # 26 x 1,624 x 2,400 + 5 x 1,600 x 2,400 + 13 x 800 x 1,200 + 51 x 800 x 1,200 + 18 x 800 x 1,200 + 13 x 15,000
    # + 4 x 6
    assert cfar_by_hand(SMALL, 1600, 32) == 101337600 + 19200000 + 12480000 + 48960000 + 17280000 + 195000 + 24
    got = xtiming.ANALYTIC["S-CFAR"]("9", {}, SMALL)
    assert got == {"total": 199452624, "per_pixel": 199452624 / 2100000}
    monkeypatch.setattr(xp1cache, "CFAR_STRIP_ROWS", 800)
    monkeypatch.setattr(xp1cache, "CFAR_HALO", 48)
    assert xtiming.ANALYTIC["S-CFAR"]("7", {}, SMALL)["total"] == cfar_by_hand(SMALL, 800, 48) != 199452624
    monkeypatch.setattr(xcfar, "_CHUNK_PX_ROWS", 64)
    assert xtiming.ANALYTIC["S-CFAR"]("7", {}, SMALL)["total"] == cfar_by_hand(SMALL, 800, 48, 64)


@pytest.mark.parametrize("workers, rows", [(4, 28 + 31 + 31 + 28), (1, 100)])
def test_the_land_mask_count_equals_the_hand_count(monkeypatch, workers, rows):
    """V1: block sums 7 per raster pixel and 16 x 63 x 2,400 summed; 62 per block (grey 7, fill 10, counts 4, Otsu 13,
    classes 5, opening 16, components 7: labelling 5 with the size test, sizes 1, count 1); the 7 x 7 median 49 per
    element of its bands with 3 halo rows (4 workers: bands of 25 block rows, 28 + 31 + 31 + 28 rows); Otsu 8 per bin
    and 15 per split."""
    monkeypatch.setattr(xp1cache, "LANDMASK_WORKERS", workers)
    total = 7 * 1000 * 2100 + 16 * 63 * 2400 + 62 * 15000 + 49 * rows * 150 + 8 * 256 + 15 * 255
    assert total == {4: 18922373, 1: 18790073}[workers]
    assert xtiming.ANALYTIC["land mask"]("3", {}, SMALL) == {"total": total, "per_pixel": total / 2100000}


def test_the_input_mapping_resize_and_downsampling_counts():
    """20 per in-raster pixel (the band mean 2; per channel finite test, subtract, multiply, rint, clip 2); a resize 1
    per source pixel and channel and 1 per output pixel and channel."""
    counts = {"windows": 3, "scls": 5, "tiles": 2, "mapped_windows": 7, "mapped_cores": 11, "mapped_tiles": 13}
    assert xtiming.ANALYTIC["input mapping"]("6", counts, SMALL) == {"total": 20 * (7 + 11 + 13)}
    assert xtiming.ANALYTIC["400 px resize"]("5b", counts, SMALL) == {"total": 5 * 3 * (800 * 800 + 400 * 400)}
    assert xtiming.ANALYTIC["S-DET downsampling"]("6", counts, SMALL) == {"total": 2 * 3 * (1792 ** 2 + 896 ** 2)}
    assert xtiming.ANALYTIC["S-DET downsampling"]("6b", counts, SMALL) == {"total": 2 * 3 * (3584 ** 2 + 896 ** 2)}
    assert 5 * 3 * (800 * 800 + 400 * 400) == 12000000 and 2 * 3 * (1792 ** 2 + 896 ** 2) == 24084480


FLOPS = {"det896": 2 ** 30, "det800": 2 ** 32, "cls800": 2 ** 34, "cls400": 2 ** 36}


@pytest.mark.parametrize("row", xtiming.TIMED_ROWS)
def test_scene_gflops_labels_and_the_network_passes(row):
    keep = UM_S if row in ("1", "2", "3") else KEEP_S
    counts = xtiming.pass_counts(row, keep, UM_S, SMALL)
    got = xtiming.scene_gflops(row, counts, FLOPS, SMALL)
    assert set(got) == {"networks", "analytic, s8.11", "beyond s8.11", "total"}
    passes = {"1": {"windows": ("det800", 5)}, "2": {"windows": ("det896", 5)}, "3": {"windows": ("det896", 5)},
              "5": {"windows": ("det896", 3), "S-CLS": ("cls800", 5)},
              "5b": {"windows": ("det896", 3), "S-CLS": ("cls400", 5)},
              "6": {"windows": ("det896", 3), "S-DET tiles": ("det896", 2)},
              "6b": {"windows": ("det896", 3), "S-DET tiles": ("det896", 1)}}.get(row, {"windows": ("det896", 3)})
    assert {k: (v["network"], v["passes"]) for k, v in got["networks"].items()} == passes
    ops = sum(FLOPS[n] * p for n, p in passes.values())
    want = {"1": 5 * 2 ** 32, "2": 5 * 2 ** 30, "3": 5 * 2 ** 30, "5": 3 * 2 ** 30 + 5 * 2 ** 34,
            "5b": 3 * 2 ** 30 + 5 * 2 ** 36, "6": 5 * 2 ** 30, "6b": 4 * 2 ** 30}.get(row, 3 * 2 ** 30)
    assert ops == want
    for v in got["networks"].values():
        flops = FLOPS[v["network"]]
        assert v["gflops_per_pass"] == flops / 1e9 and v["gflops"] == flops * v["passes"] / 1e9
    analytic = {"input mapping"} | ({"land mask"} if row not in ("1", "2") else set()) | (
        {"S-CFAR"} if row in ("7", "8", "9", "9b") else set())
    beyond = {"5b": {"400 px resize"}, "6": {"S-DET downsampling"}, "6b": {"S-DET downsampling"}}.get(row, set())
    assert set(got["analytic, s8.11"]) == analytic and set(got["beyond s8.11"]) == beyond
    for part in ("analytic, s8.11", "beyond s8.11"):
        for name, v in got[part].items():
            step = xtiming.ANALYTIC[name](row, counts, SMALL)
            assert v == {"gflops": step["total"] / 1e9, **({"per_pixel": step["per_pixel"]} if "per_pixel" in step
                                                            else {})}, name
    parts = [v["gflops"] for v in got["networks"].values()] + [v["gflops"] for p in ("analytic, s8.11", "beyond s8.11")
                                                               for v in got[p].values()]
    assert got["total"] == sum(parts)
