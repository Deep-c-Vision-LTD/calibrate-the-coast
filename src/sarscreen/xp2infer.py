"""The scores of the learned screens and the detector passes of one T scene, and the layout of their caches (code round
R5 of xview3_dev/PHASE2_PLAN.md, P2-06).

Rule version 4.0: section 4 (S-CLS at 800 and 400 px and the half-split model; S-DET at 1/2 and 1/4), 7.1 to 7.4, 7.6
and 7.7 (input mapping, windows, inference, ownership merge, row 1, S-DET detections are scores only) and 8.3 (the order
of a list); DEVIATIONS.md entries 4 (T only), 6 (a score at every unit) and 20 (float32 confidences); the author
decisions DEC21 item 1 (batch sizes; a logit that is not finite is a stop), DEC22 item 15 (a) (-inf off the units, no
NaN in a cache) and DEC25 items 2 and 3.

* S-CLS: ``scene_cores`` holds the 800 px cores of the units, compressed; ``scls_grid`` gives the logits of one model.
* The detector: ``detect_scene`` runs the windows of all units (margin 48 for rows 2 to 10, 0 for row 1), ``sdet_scene``
  the tiles of the downsampled scene that hold a unit. Both return the raw list; ``merge`` is the ownership merge, and
  ``sdet_grid`` the S-DET score of a raw list.
* The four caches: ``infer_cache`` and ``infer_from_cache`` (names, dtypes, shapes, metadata, no NaN), ``dets_of`` and
  ``units_sha256``. The value checks are in sarscreen.xphase2, which is no producer.

Every window, core and tile is made by xdetect.network_window, so a pixel has one grey value in all networks. A score,
box or confidence that is not finite is the stop "network_output". Nothing here opens a file or knows another scene:
the driver scripts/x_phase2.py decodes, loads the networks, holds the MPS session, counts, writes and logs.

Producer (xp2run.INFER_PRODUCERS, A7): after the learned caches exist any edit of this file makes them stale, not the
caches of pass-t. Importing it loads neither torch nor Ultralytics (xnet imports them when a network is loaded or run).
"""

from __future__ import annotations

import logging
import zlib
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import rule_v3, rule_v4, xdetect, xnet, xrun
from .xtypes import SceneGeometry

LAYOUT_I = "xphase2 R5 layout 1"  # metadata "layout" of the four caches
INFER_KINDS: Tuple[str, ...] = ("scls", "det800", "det896", "sdet")
#: kind -> its score grids, float64 (R, C): finite at the units, -inf at every other cell
GRIDS: Mapping[str, Tuple[str, ...]] = {"scls": ("CLS800", "CLS400", "CLS800_HALF"), "det800": (), "det896": (),
                                        "sdet": ("DET2", "DET4")}
#: kind -> the fields cell, box and conf of its lists (Dets); det800 and det896 after the merge, sdet before it
LISTS: Mapping[str, Tuple[str, ...]] = {"scls": (), "det800": ("unit", "box", "conf"),
                                        "det896": ("unit", "box", "conf"),
                                        "sdet": ("tile_2", "box_2", "conf_2", "tile_4", "box_4", "conf_4")}
#: kind -> the weight files behind it (metadata "weights")
WEIGHTS: Mapping[str, Tuple[str, ...]] = {"scls": ("x_scls_800.pt", "x_scls_400.pt", "x_scls_half.pt"),
                                          "det800": ("x_yolo11s_best.pt",), "det896": ("x_yolo11s_best.pt",),
                                          "sdet": ("x_yolo11s_best.pt",)}
CLS_SCREEN: Mapping[str, str] = {"800": "CLS800", "400": "CLS400", "half": "CLS800_HALF"}  # xnet.SCLS_TAGS -> grid
ULTRALYTICS_LOGGER = "ultralytics"  # the library's LOGGING_NAME
NMS_CUT = "NMS time limit"  # in the only sign that the library gives when it returns the rest of a batch empty

_U = rule_v3.CELL_PX  # 800: the core of a unit, of a window and of a tile
_MARGIN = {"det800": rule_v3.ROW1_MARGIN, "det896": rule_v3.WINDOW_MARGIN}


# ------------------------------------------------------------------ the units


def units_sha256(scene_id: str, unit_mask: np.ndarray) -> str:
    """The units behind a cache: SHA-256 of the scene ID, R, C and the packed unit mask. A window that was never run
    looks like one without a detection, so verify compares this field with the mask of the validity cache."""
    rows, cols = unit_mask.shape
    return xrun.sha256_bytes(f"{scene_id} {rows} {cols} ".encode() + np.packbits(unit_mask).tobytes())


def _units(geom: SceneGeometry, unit_mask: np.ndarray) -> np.ndarray:
    """int64 flat cells (r - 1) C + (c - 1) of the units, row-major. ValueError for a scene of D (entry 4), a cell size
    other than 800 px and a mask that is not bool (R, C)."""
    if geom.split != rule_v3.T_SPLIT or geom.unit != _U:
        raise ValueError(f"{geom.scene_id}: the learned screens and the detector run on T scenes with cells of {_U} px")
    if unit_mask.dtype != np.bool_ or unit_mask.shape != (geom.R, geom.C):
        raise ValueError(f"{geom.scene_id}: unit_mask must be bool ({geom.R}, {geom.C}), got {unit_mask.dtype} "
                         f"{unit_mask.shape}")
    return np.flatnonzero(unit_mask).astype(np.int64)


# ------------------------------------------------------------------ detections


class Dets(NamedTuple):
    """The detections of one pass, window after window in row-major order, inside a window in the order of the detector.
    This position is the tie order of rule 8.3: nothing sorts or groups it."""

    cell: np.ndarray  # int64 (N,): flat index of the window's 800 px core on the grid of the pass: the unit's cell, or
    #                   for S-DET the tile on the grid of ceil(R / f) x ceil(C / f) tiles
    box: np.ndarray  # float32 (N, 4): (x0, y0, x1, y1) in window pixels
    conf: np.ndarray  # float32 (N,)
    cols: int  # columns of that grid
    margin: int  # 48, or 0 for row 1


def scene_boxes(d: Dets) -> np.ndarray:
    """float64 (N, 4) boxes in the pixels of the pass (the scene; for S-DET the downsampled scene): the window origin
    is 800 times the cell less the margin. Exact: a float32 plus an integer."""
    y0, x0 = _U * (d.cell // d.cols) - d.margin, _U * (d.cell % d.cols) - d.margin
    return d.box.astype(np.float64) + np.stack([x0, y0, x0, y0], axis=1)


def merge(d: Dets) -> Dets:
    """Rule 7.4: the detections whose box centre lies in the half-open core of their own window, order and dtypes kept;
    no NMS between windows. A core that reaches below row H or right of column W is a core like any other."""
    x, y = xdetect.box_centres(scene_boxes(d)).T
    own = (np.floor(y / _U) == d.cell // d.cols) & (np.floor(x / _U) == d.cell % d.cols)
    return d._replace(cell=d.cell[own], box=d.box[own], conf=d.conf[own])


# ------------------------------------------------------------------ S-CLS (rule section 4)


def scene_cores(vv: np.ndarray, vh: np.ndarray, geom: SceneGeometry,
                unit_mask: np.ndarray) -> xnet.MemoryCoreStore:
    """The uint8 (800, 800, 3) cores of the units in unit order, for xnet.scls_logits: zlib level 1 in memory (QB3),
    each read back and compared (RuntimeError). The planes are not referenced afterwards."""
    blobs: List[bytes] = []
    for u in _units(geom, unit_mask).tolist():
        raw = xdetect.network_window(vv, vh, _U * (u // geom.C), _U * (u % geom.C), _U).tobytes()
        blob = zlib.compress(raw, xnet.CORE_ZLIB_LEVEL)
        if zlib.decompress(blob) != raw:
            raise RuntimeError(f"{geom.scene_id}: a compressed core does not read back bit-exact")
        blobs.append(blob)
    return xnet.MemoryCoreStore(blobs, {"n": len(blobs), "compressed_bytes": sum(map(len, blobs))})


def scls_grid(weights: xnet.SclsWeights, store, geom: SceneGeometry, unit_mask: np.ndarray, *,
              device: str) -> np.ndarray:
    """float64 (R, C): s_u = the logit of one loaded model at every unit, -inf at every other cell. The input size and
    the batch are those of the model's tag (xnet.scls_spec: 800 px and 16, 400 px and 32). ``store``: the cores of
    ``scene_cores`` for the same mask. A logit that is not finite is the stop network_output (DEC21 item 1)."""
    unit, spec = _units(geom, unit_mask), xnet.scls_spec(weights.tag)
    grid = np.full(unit_mask.shape, -np.inf)
    if unit.size:
        s = xnet.scls_logits(weights.model, store, np.arange(unit.size), size=spec.size, batch=spec.batch,
                             device=device)
        if not np.isfinite(s).all():
            raise xrun.RunStop(f"{geom.scene_id}: a logit of the S-CLS model {weights.tag} is not finite",
                               record_fields={"reason": "network_output"})
        grid.flat[unit] = s
    return grid


# ------------------------------------------------------------------ the detector (rule sections 4, 7.2, 7.3 and 7.6)


class _NmsWatch(logging.Handler):
    """Notes a message of the library that holds NMS_CUT."""

    cut = False

    def emit(self, record: logging.LogRecord) -> None:
        self.cut = self.cut or NMS_CUT in record.getMessage()


def _predict(detector, images: Sequence[np.ndarray]) -> List[xnet.Detections]:
    """detector.predict(images), with what the library does in silence made loud. An NMS that it cut at its time limit
    is a RuntimeError (DEC25 item 2), and so is a logger that would not hand on the warning. A box or confidence that
    is not finite is the stop network_output: the merge would drop it without a word."""
    log, watch = logging.getLogger(ULTRALYTICS_LOGGER), _NmsWatch()
    if not log.isEnabledFor(logging.WARNING):
        raise RuntimeError(f"the logger {ULTRALYTICS_LOGGER} hands on no warning: a cut NMS would not be seen")
    log.addHandler(watch)
    try:
        out = detector.predict(images)
    finally:
        log.removeHandler(watch)
    if watch.cut:
        raise RuntimeError("Ultralytics cut the NMS of a batch at its time limit: detections are missing")
    if not all(np.isfinite(d.boxes).all() and np.isfinite(d.conf).all() for d in out):
        raise xrun.RunStop("the detector gave a box or a confidence that is not finite",
                           record_fields={"reason": "network_output"})
    return out


def _run(cells: np.ndarray, cols: int, margin: int, image_of: Callable[[int, int], np.ndarray], detector) -> Dets:
    """The raw detections of the windows of ``cells``; image_of(y0, x0) makes the input of the window at that origin.
    The images of one batch of 16 exist at a time. Without a cell nothing runs and the arrays have length 0."""
    cell, box, conf = [np.zeros(0, np.int64)], [np.zeros((0, 4), np.float32)], [np.zeros(0, np.float32)]
    for b0 in range(0, len(cells), xnet.PREDICT_BATCH):
        part = cells[b0:b0 + xnet.PREDICT_BATCH].tolist()
        images = [image_of(_U * (c // cols) - margin, _U * (c % cols) - margin) for c in part]
        for c, d in zip(part, _predict(detector, images), strict=True):
            cell.append(np.full(len(d.conf), c, np.int64))
            box.append(d.boxes)
            conf.append(d.conf)
    return Dets(np.concatenate(cell), np.concatenate(box), np.concatenate(conf), cols, margin)


def detect_scene(vv: np.ndarray, vh: np.ndarray, geom: SceneGeometry, unit_mask: np.ndarray, detector, *,
                 margin: int) -> Dets:
    """The raw detections of the windows of all units: margin 48 (896 px) for rows 2 to 10, margin 0 (800 px) for row 1.
    ``detector``: an xnet.XDetector of that input size; it refuses a window of another size (ValueError)."""
    return _run(_units(geom, unit_mask), geom.C, margin,
                lambda y0, x0: xdetect.network_window(vv, vh, y0, x0, _U + 2 * margin), detector)


# ------------------------------------------------------------------ S-DET (rule section 4)


def tiles_of(unit_mask: np.ndarray, f: int) -> Tuple[np.ndarray, int]:
    """(int64 flat indices, row-major, of the tiles that run; columns ceil(C / f) of the tile grid). A tile covers f x f
    cells from the grid origin, cut at R and C, and runs only if one of them is a unit."""
    r, c = np.nonzero(unit_mask)
    cols = -(-unit_mask.shape[1] // f)
    return np.unique(r // f * cols + c // f).astype(np.int64), cols


def sdet_tile(vv: np.ndarray, vh: np.ndarray, y0: int, x0: int, size: int, f: int) -> np.ndarray:
    """uint8 (size, size, 3): the window at (y0, x0) of the mapped scene, zero-padded and downsampled by f with
    cv2.INTER_AREA. The bytes of a resize of the whole scene, because the origin is taken times f and INTER_AREA at a
    whole factor reads the f x f block of each pixel only (DEC25 item 3 (d))."""
    return cv2.resize(xdetect.network_window(vv, vh, f * y0, f * x0, f * size), (size, size),
                      interpolation=cv2.INTER_AREA)


def sdet_scene(vv: np.ndarray, vh: np.ndarray, geom: SceneGeometry, unit_mask: np.ndarray, detector, f: int) -> Dets:
    """The raw detections of the tiles of ``tiles_of(unit_mask, f)``, 896 px with a margin of 48 px, f = 2 or 4."""
    _units(geom, unit_mask)
    return _run(*tiles_of(unit_mask, f), rule_v3.WINDOW_MARGIN,
                lambda y0, x0: sdet_tile(vv, vh, y0, x0, rule_v3.WINDOW_PX, f), detector)


def _logit(p: np.ndarray) -> np.ndarray:
    """logit(clip(p, 1e-6, 1 - 1e-6)) in float64, bit for bit that of the version 2.0 screens module."""
    p = np.clip(p, rule_v3.DET_SCORE_EPS, 1 - rule_v3.DET_SCORE_EPS)
    return np.log(p) - np.log1p(-p)


def sdet_grid(raw: Dets, unit_mask: np.ndarray, f: int) -> np.ndarray:
    """float64 (R, C): s_u of S-DET at the units, -inf at every other cell. After the merge the centres are mapped back
    by f; the largest confidence in the core of a unit counts, and logit(1e-6) stands for none. A centre outside the
    grid or in a cell that is no unit counts for no unit. These detections are scores only: no land filter (rule
    7.7)."""
    d = merge(raw)
    x, y = f * xdetect.box_centres(scene_boxes(d)).T
    r, c = np.floor(y / _U).astype(np.int64), np.floor(x / _U).astype(np.int64)
    ok = (r < unit_mask.shape[0]) & (c < unit_mask.shape[1])  # never negative: the centre lies in the core of its tile
    best = np.zeros(unit_mask.shape)
    np.maximum.at(best, (r[ok], c[ok]), d.conf[ok])
    return np.where(unit_mask, _logit(best), -np.inf)


# ------------------------------------------------------------------ the caches


def infer_cache(kind: str, geom: SceneGeometry, unit_mask: np.ndarray, arrays: Mapping[str, np.ndarray],
                weights: Mapping[str, str]) -> Tuple[Dict[str, np.ndarray], dict]:
    """(arrays, metadata) of one learned cache. ``arrays``: GRIDS[kind] and LISTS[kind]; ``weights``: {file name:
    SHA-256} of WEIGHTS[kind]. ValueError where ``infer_from_cache`` would refuse them."""
    meta = {"cache_kind": kind, "layout": LAYOUT_I, "scene_id": geom.scene_id, "rule_version": rule_v4.RULE_VERSION,
            "weights": dict(weights), "units_sha256": units_sha256(geom.scene_id, unit_mask)}
    return infer_from_cache(kind, arrays, meta, geom), meta


def infer_from_cache(kind: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                     geom: SceneGeometry) -> Dict[str, np.ndarray]:
    """The arrays of a learned cache, or ValueError: the metadata names this kind, layout, scene and rule version, its
    weight files and its units; exactly the arrays of the kind with their dtype and shape; no NaN (DEC22 item 15 (a)).
    Further metadata (the provenance) is allowed."""
    want = {"cache_kind": kind, "layout": LAYOUT_I, "scene_id": geom.scene_id, "rule_version": rule_v4.RULE_VERSION}
    wrong = [k for k, v in want.items() if meta.get(k) != v]
    if set(meta.get("weights") or ()) != set(WEIGHTS[kind]):
        wrong.append("weights")
    if "units_sha256" not in meta:
        wrong.append("units_sha256")
    if wrong:
        raise ValueError(f"{geom.scene_id} {kind}: the metadata {wrong} are not those of this cache")
    spec = {k: (np.dtype(np.float64), (geom.R, geom.C)) for k in GRIDS[kind]}
    for i in range(0, len(LISTS[kind]), 3):
        cell, box, conf = LISTS[kind][i:i + 3]
        n = np.size(arrays.get(conf))
        spec |= {cell: (np.dtype(np.int64), (n,)), box: (np.dtype(np.float32), (n, 4)),
                 conf: (np.dtype(np.float32), (n,))}
    got = {k: (a.dtype, a.shape) for k, a in arrays.items()}
    if got != spec:
        raise ValueError(f"{geom.scene_id} {kind}: the arrays are {got}, expected {spec}")
    if any(np.isnan(a).any() for a in arrays.values()):
        raise ValueError(f"{geom.scene_id} {kind}: an array holds NaN")
    return dict(arrays)


def dets_of(kind: str, arrays: Mapping[str, np.ndarray], geom: SceneGeometry, f: Optional[int] = None) -> Dets:
    """The list of a det800 or det896 cache, or the raw list of an sdet cache at f = 2 or 4."""
    if kind == "sdet":
        return Dets(arrays[f"tile_{f}"], arrays[f"box_{f}"], arrays[f"conf_{f}"], -(-geom.C // f),
                    rule_v3.WINDOW_MARGIN)
    return Dets(arrays["unit"], arrays["box"], arrays["conf"], geom.C, _MARGIN[kind])
