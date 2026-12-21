"""The 13 timed pipelines of the speed test and their GFLOPs parts (code round R7 of xview3_dev/PHASE2_PLAN.md, P2-10;
R7_SHEET.md section 3; INTERFACES.md section 20.32).

Rule version 4.0: sections 7.2 to 7.5 (windows, merge, post-filter), 8.8 (the timed region and its stages), 8.9
(threads, strips, median workers), 8.11 (GFLOPs); the author decisions DEC20 (QD2 thresholds, QD3 row 10, QD4 the C-X3
contour file, QD5 (a) the exact checks, QD6 the mask in the screen stage, QD8 the GFLOPs), DEC21 items 1 and 4 and DEC31
items 1 (the mask in its own thread only next to the CFAR strips), 2 (the S-CLS cores cut when their batch needs them)
and 6 (the analytic count convention).

* ``make_pipelines``: {row: fn} for the 13 timed rows; ``fn(scene) -> (TimedOutput, stage_times)`` runs the stages
  decode, screen (rows 3 to 10), detector and merge under one timing.Stopwatch. Every stage calls the functions that
  made the sealed T caches and the Table I keep sets it is compared with (xp2cache._land_mask, xcfar.block_max_x3 and
  xp2cache.anchor_800, xmask.groups_rule_b or groups_contour, xp2infer.scls_grid, sdet_scene and sdet_grid,
  calibrate.keep_units, xp2infer.detect_scene and merge, evaluate.on_land), never a second implementation; the one
  exception is the S-CLS core store ``LazyCores`` (DEC31 item 2), whose cores are the bytes of xp2infer.scene_cores.
* ``check_outputs``: the round-0 checks of QD5 (a): L, the groups, score_CFAR and the exact keep sets; the network rows
  and the detections are logged only.
* The GFLOPs parts of rule 8.11 (QD8, DEC31 item 6): ``network_flops``, ``pass_counts``, ``ANALYTIC`` and
  ``scene_gflops``; the counting convention is written above ``MAP_OPS_PER_PIXEL`` and each formula in its docstring.

Not a producer: no cache content depends on this file. It holds no token and reads no label; row 10's S-ORACLE grid
comes in the TimedScene (QD3). Importing it loads neither torch nor Ultralytics: the networks come in ``Nets`` (loaded
by scripts/x_timing.py), ``network_flops`` imports torch when it is called. ``make_pipelines`` is the only function
with a parameter named gate (tests/test_xroot.py scans every def); the row functions and the side threads use its gate.
"""

from __future__ import annotations

import dataclasses
import functools
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from . import (calibrate, cfar, evaluate, rule_v3, timing, xcalibrate, xcfar, xdetect, xmask, xnet, xp1cache, xp2cache,
               xp2infer, xview3)
from .xtypes import SceneGeometry

TIMED_ROWS: Tuple[str, ...] = tuple(r for r in rule_v3.TABLE_ROWS if r not in rule_v3.UNTIMED_ROWS)  # s8.9: 13 rows
TIMING_ALPHA = rule_v3.PRIMARY_ALPHA  # s9 E2, s12 K1: the keep sets of alpha 0.05
MASK_ROWS: Tuple[str, ...] = tuple(r for r in TIMED_ROWS if r in rule_v3.POST_FILTER_ROWS)  # rows 3 to 10 (s7.5, QD6)
MASK_THREAD_ROWS: Tuple[str, ...] = ("7", "8", "9", "9b")  # s8.8: the mask in its own thread next to the CFAR strips
GROUP_THREAD_ROWS: Tuple[str, ...] = rule_v3.GROUPWISE_ROWS  # s8.8: the groups in their own thread
SINGLE_T_ROWS: Tuple[str, ...] = ("7", "8")  # one threshold for both groups: no group grid is read or made
CFAR_ROWS: Tuple[str, ...] = ("7", "8", "9", "9b")
LEARNED_ROWS: Tuple[str, ...] = ("5", "5b", "6", "6b")
#: the pass-t reader (both bands in two concurrent threads, one thread per band) without the G0-X item 8 counts
DECODE_KWARGS: Mapping[str, object] = MappingProxyType({**xp2cache.T_DECODE_KWARGS, "count_values": False})

_U = rule_v3.CELL_PX  # 800
_CLS = {"5": "cls800", "5b": "cls400"}  # row -> the S-CLS model of Nets
_SDET_F = dict(zip(("6", "6b"), rule_v3.DET_FACTORS))  # row -> the S-DET factor f
_GRID = {"5": "CLS800", "5b": "CLS400", "6": "DET2", "6b": "DET4"}  # row -> its sealed grid (xp2infer.GRIDS)
_EXACT_KEEP = tuple(r for r in MASK_ROWS if r not in LEARNED_ROWS)  # QD5 (a): rows 3, 4, 7, 8, 9, 9b and 10


class Expected(NamedTuple):
    """What one timing scene's round-0 runs are compared with (QD5 (a)); arrays in memory only."""

    L: np.ndarray  # bool (BR, BC): L of V1 (xp2cache.landmask_t_from_cache)
    group: np.ndarray  # int8 (R, C): "group" of the sealed groups.npz
    score_cfar: np.ndarray  # float64 (R, C): "score_CFAR" of the sealed cfar_cells.npz
    keep: Dict[str, np.ndarray]  # row -> bool (R, C): the Table I keep set at TIMING_ALPHA
    grids: Dict[str, np.ndarray]  # "CLS800", "CLS400", "DET2", "DET4" -> float64 (R, C), sealed
    dets: Dict[str, NamedTuple]  # row -> xp2table.Boxes: xp2table.row_detections_t with the Table I keep set


class TimedScene(NamedTuple):
    """One timing scene with what may be precomputed: paths, geometry, thresholds (QD2), the C-X3 status and contour
    file (QD4), row 10's S-ORACLE and group grids (QD3) and the expected values. The scene ID is no field: the script
    keeps the map from the place k to the ID."""

    place: int  # 1 to 10
    files: "xview3.SceneFiles"
    geom: SceneGeometry  # from the sealed geometry cache
    cx3: bool  # the C-X3 flag of the sealed official meta
    contour: Optional[Path]  # the contour file of R7_SHEET.md section 3.4 (C-X3 only), else None
    folds: Dict[str, dict]  # row -> {OPEN: Threshold, COASTAL: Threshold} of rows 4 to 10 (calibrate.keep_units)
    group: np.ndarray  # int8 (R, C): the sealed group grid, input of row 10 only
    oracle: np.ndarray  # float64 (R, C): S-ORACLE n_u at the units, -inf elsewhere; row 10 only
    expected: Expected

    def paths(self, row: str) -> Tuple[Path, ...]:
        """The files the pipeline of ``row`` reads (timing.warm_page_cache before each run, QD1): VV and VH; in the
        group-wise rows bathymetry.tif, or the contour file on a C-X3 scene."""
        extra = ((self.contour,) if self.cx3 else (self.files.bathymetry,)) if row in GROUP_THREAD_ROWS else ()
        return (self.files.vv, self.files.vh) + extra


class _Checked:
    """A network with ``check()`` before and after every forward: ``predict`` of a detector, the call of an S-CLS model
    (xnet.scls_logits calls only its eval() and the model)."""

    def __init__(self, net, check: Callable[[], None]) -> None:
        self.net, self.check = net, check

    def predict(self, images):
        self.check()
        out = self.net.predict(images)
        self.check()
        return out

    def eval(self):
        return self.net.eval()

    def __call__(self, x):
        self.check()
        y = self.net(x)
        self.check()
        return y


class Nets(NamedTuple):
    """The networks of one session, loaded outside every timed region (s8.8: model loading excluded)."""

    det800: object  # xnet.XDetector of 800 px: the windows of row 1
    det896: object  # 896 px: the windows of rows 2 to 10 and the S-DET tiles of rows 6 and 6b
    cls800: "xnet.SclsWeights"  # S-CLS 800 (row 5)
    cls400: "xnet.SclsWeights"  # S-CLS 400 (row 5b)
    device: str

    def checked(self, check: Callable[[], None]) -> "Nets":
        """The same networks with ``check()`` before and after every predict and every S-CLS forward (DEC21 item 4:
        NNPACK off around every CPU forward)."""
        return Nets(_Checked(self.det800, check), _Checked(self.det896, check),
                    dataclasses.replace(self.cls800, model=_Checked(self.cls800.model, check)),
                    dataclasses.replace(self.cls400, model=_Checked(self.cls400.model, check)), self.device)


class TimedOutput(NamedTuple):
    """The end of a run (s8.8): the merged, post-filtered detections in scene coordinates, and what QD5 compares."""

    row: str
    cell: np.ndarray  # int64 (n,): the unit whose window owns each detection
    boxes: np.ndarray  # float64 (n, 4): (x0, y0, x1, y1) in scene pixels (xp2infer.scene_boxes)
    conf: np.ndarray  # float32 (n,)
    keep: np.ndarray  # bool (R, C): the units whose windows ran
    L: Optional[np.ndarray]  # rows 3 to 10
    group: Optional[np.ndarray]  # GROUP_THREAD_ROWS (made); row 10 (the input)
    score: Optional[np.ndarray]  # float64 (R, C): the screen's grid (rows 4 to 10)


class LazyCores(xnet._CoreStore):
    """The S-CLS store of the timed rows 5 and 5b (DEC31 item 2): the i-th core, in row-major unit order, is
    xdetect.network_window of the decoded planes at the unit's core, cut when its batch needs it, without compression;
    the bytes of xp2infer.scene_cores. ``batch`` is the base class's (xnet.scls_logits calls it)."""

    def __init__(self, vv: np.ndarray, vh: np.ndarray, geom: SceneGeometry, unit_mask: np.ndarray) -> None:
        self._units = np.flatnonzero(unit_mask)
        super().__init__(self._units.size, {})
        self._vv, self._vh, self._cols = vv, vh, geom.C

    def get(self, i) -> np.ndarray:
        u = int(self._units[self._index(i)])
        return xdetect.network_window(self._vv, self._vh, _U * (u // self._cols), _U * (u % self._cols), _U)


class _Pipelines(dict):
    """{row: fn} of the timed rows; another row is a ValueError (rule 8.9: row 4o is not timed)."""

    def __missing__(self, row):
        raise ValueError(f"row {row!r} is not timed: the timed rows are {TIMED_ROWS} (rule section 8.9)")


def _resolve(future: Future, fn: Callable, *args, **kwargs) -> None:
    """Run ``fn`` on this thread into ``future``, so that a side thread waiting for it ends also when it raises."""
    try:
        future.set_result(fn(*args, **kwargs))
    except BaseException as e:
        future.set_exception(e)
        raise


def _keep(um: np.ndarray, score: np.ndarray, group: Optional[np.ndarray], folds: dict) -> np.ndarray:
    """bool (R, C): calibrate.keep_units on the units (score >= the threshold of the unit's group), placed back on the
    grid. ``group`` None: rows 7 and 8, whose two thresholds are equal. n_ships = 0 is no label."""
    n = int(np.count_nonzero(um))
    zeros = np.zeros(n, np.int64)
    units = calibrate.Units(scene=zeros, score=score[um], group=zeros if group is None else group[um], n_ships=zeros)
    keep = np.zeros(um.shape, bool)
    keep[um] = calibrate.keep_units(units, np.arange(n), folds)
    return keep


def make_pipelines(nets: Nets, *, gate, sync) -> Dict[str, Callable]:
    """{row: fn} for TIMED_ROWS; fn(scene) -> (TimedOutput, timing.Stopwatch(sync=sync).result()): the four stage times
    and "total" (s8.8). ``gate`` admits the scene's rasters (xview3.decode_scene, load_bathymetry); ``sync`` runs at
    every stage boundary (timing.mps_sync in the session). A row outside TIMED_ROWS is a ValueError.

    Stages (R7_SHEET.md section 3): decode (both bands in two threads, headers parsed inside, validity, N and the unit
    mask; the sealed geometry); screen (rows 3 to 10: the land mask in its own thread next to the CFAR strips in
    MASK_THREAD_ROWS and first on the main thread otherwise (DEC31 item 1); the groups in their own thread in
    GROUP_THREAD_ROWS, rule B from bathymetry.tif or, on a C-X3 scene, the contour file then the timed L (QD4); the
    scoring; calibrate.keep_units with the scene's fold, the group grid of the thread, row 10's sealed grid (QD3) or
    none (rows 7 and 8); every side thread joined inside the stage); detector (the windows of the kept units, 800 px
    for row 1, 896 px otherwise); merge (ownership merge, scene coordinates and for rows 3 to 10 the land post-filter).
    Rows 1 and 2 have no screen stage and keep every unit."""

    def groups(scene: TimedScene, mask: Future) -> np.ndarray:
        geom = scene.geom
        if not scene.cx3:
            bathy = xview3.load_bathymetry(scene.files, {}, gate=gate)
            return xmask.groups_rule_b(xmask.official_land_blocks(bathy, geom), geom)
        v = np.load(scene.contour, allow_pickle=False)
        L = mask.result().L
        return xmask.groups_contour(xmask.contour_vertices_xy(v), xmask.land_fraction(L, geom), geom)

    def screen(row: str, scene: TimedScene, dec, val):
        geom, um = scene.geom, val.unit_mask
        with ThreadPoolExecutor(max_workers=2) as side:
            if row in MASK_THREAD_ROWS:
                mask = side.submit(xp2cache._land_mask, dec, val, geom, vv_only=False)
            else:
                mask = Future()
            group = side.submit(groups, scene, mask) if row in GROUP_THREAD_ROWS else None
            if row not in MASK_THREAD_ROWS:
                _resolve(mask, xp2cache._land_mask, dec, val, geom, vv_only=False)
            if row == "4":
                score = xcalibrate.sea_score(xmask.land_fraction(mask.result().L, geom))
            elif row in _CLS:
                store = LazyCores(dec.vv, dec.vh, geom, um)
                score = xp2infer.scls_grid(getattr(nets, _CLS[row]), store, geom, um, device=nets.device)
            elif row in _SDET_F:
                f = _SDET_F[row]
                score = xp2infer.sdet_grid(xp2infer.sdet_scene(dec.vv, dec.vh, geom, um, nets.det896, f), um, f)
            elif row in CFAR_ROWS:
                bmax = xcfar.block_max_x3(dec.vv, dec.vh, geom, statistics=("max",),
                                          strip_rows=xp1cache.CFAR_STRIP_ROWS, halo=xp1cache.CFAR_HALO,
                                          workers=xp1cache.CFAR_WORKERS)
                score = xp2cache.anchor_800(geom, bmax, mask.result().L, val.N).scores["CFAR"]
            else:
                score = scene.oracle if row == "10" else None
            L = mask.result().L
            g = group.result() if group is not None else scene.group if row == "10" else None
            keep = um if score is None else _keep(um, score, g, scene.folds[row])
        return keep, L, g, score

    def timed(row: str, scene: TimedScene):
        sw, geom = timing.Stopwatch(sync=sync), scene.geom
        with sw.stage("decode"):
            dec = xview3.decode_scene(scene.files, {}, gate=gate, **DECODE_KWARGS)
            val = xp1cache.scene_validity(dec, geom)
        keep, L, group, score = val.unit_mask, None, None, None
        if row in MASK_ROWS:
            with sw.stage("screen"):
                keep, L, group, score = screen(row, scene, dec, val)
        det, margin = (nets.det800, rule_v3.ROW1_MARGIN) if row == "1" else (nets.det896, rule_v3.WINDOW_MARGIN)
        with sw.stage("detector"):
            raw = xp2infer.detect_scene(dec.vv, dec.vh, geom, keep, det, margin=margin)
        with sw.stage("merge"):
            d = xp2infer.merge(raw)
            cell, boxes, conf = d.cell, xp2infer.scene_boxes(d), d.conf
            if row in MASK_ROWS:
                sea = ~evaluate.on_land(boxes, L, rule_v3.BLOCK_PX)
                cell, boxes, conf = cell[sea], boxes[sea], conf[sea]
        return TimedOutput(row, cell, boxes, conf, keep, L, group, score), sw.result()

    return _Pipelines({row: functools.partial(timed, row) for row in TIMED_ROWS})


def check_outputs(row: str, out: TimedOutput, expected: Expected) -> dict:
    """The round-0 checks of one run (QD5 (a)): {"exact": {name: bool}, "logged": {name: number or bool}}.

    Exact (array_equal on the same dtype and shape): "L" in rows 3 to 10, "group" in GROUP_THREAD_ROWS, "score_cfar" in
    CFAR_ROWS (the score grid against score_CFAR at every cell), "keep" in rows 3, 4, 7, 8, 9, 9b and 10 (the Table I
    keep set). Logged: in rows 5, 5b, 6 and 6b "keep_differ" (units) and "score_max_abs" (over the units of the sealed
    grid); in every row "dets_timed", "dets_expected" (counts) and "dets_equal" (the same box centres and confidences in
    the same order as expected.dets[row])."""

    def eq(a: np.ndarray, b: np.ndarray) -> bool:
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))

    exact = {}
    if row in MASK_ROWS:
        exact["L"] = eq(out.L, expected.L)
    if row in GROUP_THREAD_ROWS:
        exact["group"] = eq(out.group, expected.group)
    if row in CFAR_ROWS:
        exact["score_cfar"] = eq(out.score, expected.score_cfar)
    if row in _EXACT_KEEP:
        exact["keep"] = eq(out.keep, expected.keep[row])
    logged = {}
    if row in LEARNED_ROWS:
        grid = expected.grids[_GRID[row]]
        units = np.isfinite(grid)
        logged["keep_differ"] = int(np.count_nonzero(out.keep != expected.keep[row]))
        logged["score_max_abs"] = float(np.max(np.abs(out.score[units] - grid[units]), initial=0.0))
    want = expected.dets[row]
    logged.update(dets_timed=int(out.conf.size), dets_expected=int(want.conf.size),
                  dets_equal=eq(xdetect.box_centres(out.boxes), want.xy) and eq(out.conf, want.conf))
    return {"exact": exact, "logged": logged}


# ------------------------------------------------------------------ GFLOPs (rule 8.11, QD8, DEC31 item 6)
#
# Convention [DEC31 item 6] of every analytic count: every add, subtract, multiply, divide, comparison, maximum or
# minimum, every exp, log, sqrt or power, and every isfinite test and rounding counts 1, on the elements the code
# computes, with the rows of strips, chunks and median bands and their halos included. A sum, count or maximum over n
# elements counts n. Casts, gathers, fills, copies and the logical operations (and, or, not) count 0; scalar operations
# (one value per chunk, band or scene) are not counted but for the Otsu bins. Library steps: cv2.boxFilter 2 add or
# subtract per axis per output element; cv2.sepFilter2D with unit 3-tap kernels (xcfar._box3) 2 adds per axis per
# output element; a median of k values k comparisons (a lower bound); the Euclidean distance transform with indices 10
# per block; a 3 x 3 binary dilation or erosion 8 per block (opening 16, the exclusion blocks of cfar_cells 8);
# component labelling 5 per block; a resize 1 add per source pixel and channel plus 1 multiply per output pixel and
# channel. Not counted: argument checks (the tests that raise), groups, f_land and S-SEA, the threshold comparison,
# the decode's scene_validity, merge and post-filter, xnet.scls_input normalisation, Ultralytics pre- and
# post-processing and NMS.

MAP_OPS_PER_PIXEL = 20  # xdetect.network_window per in-raster pixel: (VV + VH) / 2 2; per channel 6 (isfinite,
#                         subtract, multiply, rint, clip 2), 3 channels
GFLOP = 1e9
_BEYOND = ("400 px resize", "S-DET downsampling")  # QD8: additions beyond s8.11, labelled as such


def network_flops(model, size: int) -> int:
    """FLOPs of one pass of batch 1 at ``size`` (rule 8.11): torch.utils.flop_counter.FlopCounterMode (2 per
    multiply-add of the matrix and convolution steps) around one forward of a (1, 3, size, size) float32 zero input
    on the CPU. ``model``: an xnet.XDetector (its Ultralytics module, in eval mode and fused as the predictor fuses
    it), an xnet.SclsWeights (its model in eval mode, as xnet.scls_logits runs it) or a torch module. torch is
    imported here only."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    net = model.model.model if isinstance(model, xnet.XDetector) else (
        model.model if isinstance(model, xnet.SclsWeights) else model)
    net.eval()
    if hasattr(net, "fuse"):  # Ultralytics fuses Conv and BatchNorm before its first prediction
        net = net.fuse(verbose=False)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        net(torch.zeros((1, 3, int(size), int(size)), dtype=torch.float32))
    return int(counter.get_total_flops())


def _in_raster(geom: SceneGeometry, y0: int, x0: int, size: int) -> int:
    """Pixels of the window [y0, y0 + size) x [x0, x0 + size) inside H x W: those xdetect.network_window maps."""
    return max(0, min(geom.H, y0 + size) - max(0, y0)) * max(0, min(geom.W, x0 + size) - max(0, x0))


def pass_counts(row: str, keep: np.ndarray, um: np.ndarray, geom: SceneGeometry) -> dict:
    """The passes of one (row, T scene) (rule 8.11, QD8): "windows" = |keep| detector windows (row 1: all units, at
    800 px; else at 896 px), "scls" = U S-CLS passes (rows 5 and 5b), "tiles" = len(xp2infer.tiles_of(um, f)[0])
    S-DET tiles (rows 6 and 6b, at 896 px), and the in-raster pixels mapped by xdetect.network_window: "mapped_windows"
    (the windows that ran, at most |K_r| x 896^2; row 1 U x 800^2), "mapped_cores" (the S-CLS cores, at most U x 800^2)
    and "mapped_tiles" (the source windows of f x 896 px of the tiles that ran; entry 31 (h))."""
    um = np.asarray(um, dtype=bool)
    ran = um if row == "1" else np.asarray(keep, dtype=bool)
    margin = rule_v3.ROW1_MARGIN if row == "1" else rule_v3.WINDOW_MARGIN
    windows = sum(_in_raster(geom, _U * r - margin, _U * c - margin, _U + 2 * margin) for r, c in zip(*np.nonzero(ran)))
    cores = sum(_in_raster(geom, _U * r, _U * c, _U) for r, c in zip(*np.nonzero(um))) if row in _CLS else 0
    tiles, cols = xp2infer.tiles_of(um, _SDET_F[row]) if row in _SDET_F else (np.zeros(0, np.int64), 1)
    f, m = _SDET_F.get(row, 1), rule_v3.WINDOW_MARGIN
    mapped = sum(_in_raster(geom, f * (_U * (t // cols) - m), f * (_U * (t % cols) - m), f * rule_v3.WINDOW_PX)
                 for t in tiles.tolist())
    return {"windows": int(np.count_nonzero(ran)), "scls": int(np.count_nonzero(um)) if row in _CLS else 0,
            "tiles": len(tiles), "mapped_windows": int(windows), "mapped_cores": int(cores),
            "mapped_tiles": int(mapped)}


def _per_pixel(total: int, geom: SceneGeometry) -> dict:
    return {"total": int(total), "per_pixel": total / (geom.H * geom.W)}


def _cfar_ops(row: str, counts: Mapping[str, int], geom: SceneGeometry) -> dict:
    """S-CFAR (s8.11): xcfar.block_max_x3 with the primary statistic (both bands) and xcfar.cfar_cells through
    xp2cache.anchor_800. Strips of cfar.iter_strips(H', CFAR_STRIP_ROWS, CFAR_HALO); in each strip chunks of
    _CHUNK_PX_ROWS rows, m output rows and e = m plus its halo rows inside the strip; W' columns, p = m W' / 4 pooled
    pixels. Per chunk: validity 6 e W' (two finite tests, two -32768 tests, two floor tests), S3v 4 e W', S3v > 0,
    den and undefined 3 m W', the 2 x 2 pooling of q 3 p; per band 8 e W' (clip, maximum over the chunk, scale, exp,
    3 x 3 sums 4) and m W' + 5 p (J / den, 2 x 2 maxima 3, log10, x 10): 26 e W' + 5 m W' + 13 p. Per strip, hp
    pooled rows with the halo and o output pooled rows, W' / 2 columns: n_q 9 per pooled pixel; per band the ring
    sums and divisions 21 per pooled pixel, 8 per output pooled pixel (mu^2 2, two maxima, sqrt, subtract, divide,
    the n_q test) and 1 for its 8 x 8 block maxima: 51 hp W' / 2 + 18 o W' / 2. Per block 13 (the band maximum 1,
    finite test 1, exclusion dilation 8, the two cell sums 2, the cell maxima 1) and 4 per cell (AK 3, no-sea 1).
    Per pixel: the total over H W."""
    Wp, wp, chunk = geom.Wp, geom.Wp // 2, xcfar._CHUNK_PX_ROWS
    total = 0
    for r0, r1, a0, a1 in cfar.iter_strips(geom.Hp, xp1cache.CFAR_STRIP_ROWS, xp1cache.CFAR_HALO):
        for c0 in range(a0, a1, chunk):
            c1 = min(a1, c0 + chunk)
            e, m = min(a1, c1 + 1) - max(a0, c0 - 1), c1 - c0
            total += 26 * e * Wp + 5 * m * Wp + 13 * (m // 2) * wp
        total += 51 * ((a1 - a0) // 2) * wp + 18 * ((r1 - r0) // 2) * wp
    return _per_pixel(total + 13 * geom.block_rows * geom.block_cols + 4 * geom.R * geom.C, geom)


def _mask_ops(row: str, counts: Mapping[str, int], geom: SceneGeometry) -> dict:
    """The V1 land mask (s8.11) of xp2cache._land_mask, a formula in the geometry only: every step counted as run
    and the Otsu values and class members counted as every block (an upper bound where N has blocks or the mask ends
    early). Block sums: 7 per raster pixel (two finite tests, two -32768 tests, 0.5 VV, 0.5 VH and their sum) and 1
    per element of the 16-row padded bands (16 ceil(H / 16) W'). Per block of the padded grid 62: grey values 7, the
    nearest-valid fill 10, the counts of land_mask_v4 4, Otsu 13 (bin index 9 + 1 + 2, bincount 1), classes 5 (two
    comparisons, two counts, the class sums), opening 16, components 7 (labelling 5 with the size test, as sheet
    section 3.2 counts it, sizes 1, count 1).
    The 7 x 7 median: 49 per element of its row bands with 3 halo rows (LANDMASK_WORKERS bands as
    seamask.median_filter_banded cuts them). Otsu per bin: 8 (three sums 6, the occupied test and count 2) and 15 per
    candidate split (bins - 1). Per pixel: the total over H W."""
    BR, BC, bins = geom.block_rows, geom.block_cols, rule_v3.OTSU_BINS
    workers = xp1cache.LANDMASK_WORKERS
    if workers <= 1 or BR < 2:
        rows = BR
    else:
        h, step = rule_v3.LANDMASK_MEDIAN_SIZE // 2, max(1, -(-BR // workers))
        rows = sum(min(BR, min(BR, r0 + step) + h) - max(0, r0 - h) for r0 in range(0, BR, step))
    total = 7 * geom.H * geom.W + geom.block * -(-geom.H // geom.block) * geom.Wp + 62 * BR * BC
    total += rule_v3.LANDMASK_MEDIAN_SIZE ** 2 * rows * BC + 8 * bins + 15 * (bins - 1)
    return _per_pixel(total, geom)


def _mapping(row: str, counts: Mapping[str, int], geom: SceneGeometry) -> dict:
    """The input mapping (s8.11): MAP_OPS_PER_PIXEL per in-raster pixel mapped, 3 channels, of pass_counts."""
    return {"total": MAP_OPS_PER_PIXEL * (counts["mapped_windows"] + counts["mapped_cores"] + counts["mapped_tiles"])}


def _resize_400(row: str, counts: Mapping[str, int], geom: SceneGeometry) -> dict:
    """Beyond s8.11 (QD8): the 400 px resize of xnet.scls_input in row 5b, per core 3 (800^2 + 400^2)."""
    return {"total": counts["scls"] * 3 * (_U ** 2 + rule_v3.CLS_SIZES[1] ** 2)}


def _downsampling(row: str, counts: Mapping[str, int], geom: SceneGeometry) -> dict:
    """Beyond s8.11 (QD8): the INTER_AREA downsampling of xp2infer.sdet_tile, per tile that ran
    3 ((f x 896)^2 + 896^2)."""
    px = rule_v3.WINDOW_PX
    return {"total": counts["tiles"] * 3 * ((_SDET_F[row] * px) ** 2 + px ** 2)}


#: step -> fn(row, counts, geom) -> {"total": operations, and "per_pixel" for S-CFAR and the land mask}
ANALYTIC: Mapping[str, Callable[[str, Mapping[str, int], SceneGeometry], dict]] = MappingProxyType({
    "S-CFAR": _cfar_ops, "land mask": _mask_ops, "input mapping": _mapping, "400 px resize": _resize_400,
    "S-DET downsampling": _downsampling})
_STEP_ROWS = {"S-CFAR": CFAR_ROWS, "land mask": MASK_ROWS, "input mapping": TIMED_ROWS, "400 px resize": ("5b",),
              "S-DET downsampling": tuple(_SDET_F)}


def scene_gflops(row: str, counts: Mapping[str, object], flops: Mapping[str, int], geom: SceneGeometry) -> dict:
    """GFLOPs of one (row, T scene) (rule 8.11, QD8): "networks" {role: network, passes, GFLOPs per pass, GFLOPs}
    (windows: det800 x U for row 1, det896 x |K_r| otherwise; S-CLS: cls800 or cls400 x U in rows 5 and 5b; S-DET
    tiles: det896 x T_f in rows 6 and 6b); "analytic, s8.11" and "beyond s8.11" {step: GFLOPs, and per pixel for
    S-CFAR and the land mask}; "total" GFLOPs. ``flops``: network_flops by name (det896, det800, cls800, cls400)."""
    roles = {"windows": ("det800" if row == "1" else "det896", counts["windows"])}
    if row in _CLS:
        roles["S-CLS"] = (_CLS[row], counts["scls"])
    if row in _SDET_F:
        roles["S-DET tiles"] = ("det896", counts["tiles"])
    out = {"networks": {k: {"network": n, "passes": p, "gflops_per_pass": flops[n] / GFLOP,
                            "gflops": flops[n] * p / GFLOP} for k, (n, p) in roles.items()},
           "analytic, s8.11": {}, "beyond s8.11": {}}
    for name, fn in ANALYTIC.items():
        if row in _STEP_ROWS[name]:
            step = fn(row, counts, geom)
            out["beyond s8.11" if name in _BEYOND else "analytic, s8.11"][name] = {
                "gflops": step["total"] / GFLOP, **({"per_pixel": step["per_pixel"]} if "per_pixel" in step else {})}
    parts = [v["gflops"] for v in out["networks"].values()] + [
        v["gflops"] for k in ("analytic, s8.11", "beyond s8.11") for v in out[k].values()]
    out["total"] = sum(parts)
    return out
