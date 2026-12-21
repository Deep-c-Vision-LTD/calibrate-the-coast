"""Detector data preparation and detection metrics for xView3-SAR (ANALYSIS_RULE_v3.md sections 7 and 8).

Pure functions on arrays (no data-root access; the only file writer is ``write_png`` for the crop
store, whose folder the caller passes explicitly):

* s7.1 network input mapping g(x) = rint(255 (x + 50) / 60) clipped to [0, 255], uint8, with 0 at
  invalid pixels and outside the raster; channels (g_VV, g_VH, g_mean), under C1 three times g_VV
  (``grey_u8``, ``network_window``). The arithmetic is float64, so the rounding is that of the
  real-valued formula (ties to even, as ``numpy.rint``) for every value of a half-precision raster.
* s7.1 training data: 20 x 20 px boxes centred on the pixel centre (x + 0.5, y + 0.5) of every object,
  clipped to the crop with the 50% and 2 px rules (``object_boxes``, ``crop_labels``, identical to the
  version 2.0 ``scripts/build_detector_crops.crop_labels``); the crop set (object-bearing cores capped
  at 1,500, an equal number of empty cores, validation 10% stratified by scene, seed 0) drawn with one
  generator in the order of the version 2.0 script (``plan_crops``).
* s8.3 greedy point matching against HIGH, MEDIUM and LOW rows within 20 px, LOW-matched detections
  removed (``match_points``, ``scene_match``); its output feeds ``evaluate.pool_matches``,
  ``evaluate.ap_voc`` (AP_pt, s8.7) and ``evaluate.fp_at_recall`` (FP per scene at r*, s8.5).
* s8.12 official metrics by the convention of the official ``metric.py``, checked line by line against
  its text (see "metric.py source" below): Hungarian assignment on pixel distance times 10 m,
  distances above 200 m prohibitive, TP iff distance < 200 m, predictions matched to LOW rows dropped
  first, scenes scored as the reference script scores them (``official_f1``, ``official_f1_shore``,
  ``shore_subsets``, ``vessel_recall``), in index space with detections submitted at (y - 0.5, x - 0.5)
  (``submit_rc``); c_F1 on the greedy matching of s8.3 (``choose_c_f1``), with confidences compared
  with the grid in the detector's own floating dtype (``conf_at_least``).
* C4 (s14): r* from the maximum pooled recall of the rows that set it (``choose_r_star_v3``).

metric.py source: ``reference/metric.py`` of the public xView3 reference repository
(github.com/DIUx-xView/xview3-reference), last commit to the file 7aa5537 (11 Nov 2021, "Remove
whitespace"), 619 lines, SHA-256 of the text 31d550da7b6ee542333e12c6c584850fce4a92dfbcf8cd65c5cbfc2e4546e92f;
read on 7 Dec 2026, not copied into this project. ``reference/constants.py`` line 16 sets
PIX_TO_M = 10. "L<n>" below cites a line of metric.py.

Coordinates (s1): x = column, y = row, pixel (y, x) covers [x, x + 1) x [y, y + 1); a detection is its
box centre (x, y) in scene pixels; a label row is its pixel centre (col + 0.5, row + 0.5) for s8.3 and
its index (row, col) for s8.12. Label confidence codes follow ``xtypes.SceneLabels``: 0 HIGH,
1 MEDIUM, 2 LOW (strings of ``rule_v3.CONFIDENCES`` are accepted too).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree, cKDTree, distance_matrix

from . import evaluate, rule_v3

if TYPE_CHECKING:  # data classes of the shared module (G-A); only their documented fields are used
    from .xtypes import SceneLabels

__all__ = [
    "grey_u8", "network_window", "window_origin", "write_png", "object_boxes", "crop_labels",
    "yolo_label_text", "CropPlan", "plan_crops", "box_centres", "label_points", "PointMatch",
    "match_points", "scene_match", "ap_pt", "fp_at_r_star", "submit_rc", "official_label_arrays",
    "drop_low_matched", "official_f1", "shore_subsets", "official_f1_shore", "vessel_recall",
    "conf_at_least", "f1_curve", "choose_c_f1", "R_STAR_SETTER_ROWS", "choose_r_star_v3",
]

HIGH, MEDIUM, LOW = 0, 1, 2  # confidence codes of xtypes.SceneLabels (order of rule_v3.CONFIDENCES)
_CONF_CODE = {name: code for code, name in enumerate(rule_v3.CONFIDENCES)}
_GREY_SCALE = rule_v3.NET_MAX / rule_v3.NET_DB_SPAN  # 255 / 60 = 4.25, exact in binary floating point
_GREY_CHUNK = 1 << 22  # elements per float64 chunk in grey_u8 (bounds memory on whole planes)
_DENSE_MAX_PAIRS = 1 << 20  # detection-label pairs up to which s8.3 candidates use a dense distance array
# metric.py "costly distance" (s8.12): L84 and L172 "dist_mat[dist_mat > distance_tolerance] = 9999999 *
# PIX_TO_M", the same value in the LOW-drop and the scoring assignment (PIX_TO_M = 10, not the tolerance)
_COSTLY_DIST = 9_999_999 * rule_v3.METRIC_PIX_TO_M
# C4 (s14): "if any of rows 2-6, 8-10 (5b and 6b included) cannot reach recall 0.70 ..."; row 9b is not
# named there, and rows 7, 4o and 9v never set r* (rule_v3.R_STAR_NEVER_SETS)
R_STAR_SETTER_ROWS = ("2", "3", "4", "5", "5b", "6", "6b", "8", "9", "10")


# ================================================================== s7.1 network input mapping


def _grey64_inplace(v: np.ndarray) -> np.ndarray:
    """g of s7.1 on a float64 array, in place, returned as uint8 (non-finite -> 0)."""
    bad = ~np.isfinite(v)
    v -= rule_v3.NET_DB_FLOOR
    v *= _GREY_SCALE
    np.rint(v, out=v)
    np.clip(v, 0.0, float(rule_v3.NET_MAX), out=v)
    v[bad] = float(rule_v3.NET_INVALID)
    return v.astype(np.uint8)


def grey_u8(x: np.ndarray) -> np.ndarray:
    """s7.1 network input mapping: g(x) = rint(255 (x + 50) / 60) clipped to [0, 255], as uint8.

    x: clipped dB values (any shape; float32 planes of ``xview3.decode_scene``). Invalid pixels (NaN,
    or any other non-finite value) map to 0 (AMD2 G3). Computed in float64 in row chunks as
    rint((x + 50) * 4.25) (255 / 60 = 4.25 exactly): for every value of a float16 raster (the xView3
    bands) each step is exact, so ``numpy.rint`` rounds the real value of 255 (x + 50) / 60, ties to
    even. For general float32 input the only possible difference from the real-valued rounding is at the
    212.5 tie of 0 dB, for nonzero x below about 3e-15 dB in magnitude."""
    a = np.asarray(x)
    if a.ndim == 0:
        return _grey64_inplace(np.array(a, dtype=np.float64, ndmin=1))[0]
    out = np.empty(a.shape, dtype=np.uint8)
    per_row = max(1, int(np.prod(a.shape[1:], dtype=np.int64)))
    step = max(1, _GREY_CHUNK // per_row)
    for i in range(0, a.shape[0], step):
        out[i : i + step] = _grey64_inplace(a[i : i + step].astype(np.float64))
    return out


def network_window(vv: np.ndarray, vh: Optional[np.ndarray], y0: int, x0: int, size: int) -> np.ndarray:
    """s7.1, s7.2: the uint8 network input of the window [y0, y0 + size) x [x0, x0 + size).

    Returns (size, size, 3) with channels (g_VV, g_VH, g_mean), g_mean = g((VV + VH) / 2); under
    contingent C1 (vh None) all three channels are g_VV. Pixels outside the raster (negative offsets,
    the padded margin below row H and right of column W) and invalid pixels (NaN) are 0. Rows 2 to 10
    use size 896 at ``window_origin(r, c)`` = (800 (r - 1) - 48, 800 (c - 1) - 48); row 1, S-CLS and the
    training cores use size 800 at the core corner (margin 0)."""
    vv = np.asarray(vv)
    if vv.ndim != 2:
        raise ValueError("vv must be a 2-D plane")
    if vh is not None:
        vh = np.asarray(vh)
        if vh.shape != vv.shape:
            raise ValueError(f"VH shape {vh.shape} differs from VV shape {vv.shape}")
    size, y0, x0 = int(size), int(y0), int(x0)
    if size <= 0:
        raise ValueError("window size must be positive")
    out = np.zeros((size, size, len(rule_v3.NET_CHANNELS)), dtype=np.uint8)
    H, W = vv.shape
    ya, yb = max(0, y0), min(H, y0 + size)
    xa, xb = max(0, x0), min(W, x0 + size)
    if ya >= yb or xa >= xb:
        return out
    dst = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    a = vv[ya:yb, xa:xb].astype(np.float64)
    if vh is None:  # C1: g_VV three times
        g = _grey64_inplace(a)
        for ch in range(out.shape[2]):
            out[dst + (ch,)] = g
        return out
    b = vh[ya:yb, xa:xb].astype(np.float64)
    m = a + b
    m *= 0.5  # (VV + VH) / 2, exact in float64; NaN where either band is invalid
    out[dst + (0,)] = _grey64_inplace(a)
    out[dst + (1,)] = _grey64_inplace(b)
    out[dst + (2,)] = _grey64_inplace(m)
    return out


def window_origin(r: int, c: int, margin: int = rule_v3.WINDOW_MARGIN, unit: int = rule_v3.CELL_PX) -> Tuple[int, int]:
    """(y0, x0) of the window of the 1-based cell (r, c) (s1 Cell, s7.2): (unit (r - 1) - m, unit (c - 1) - m).
    margin 48 for rows 2 to 10 (896 px windows), 0 for row 1 and the training cores (800 px)."""
    if int(r) < 1 or int(c) < 1:
        raise ValueError("cells are 1-based")
    return unit * (int(r) - 1) - int(margin), unit * (int(c) - 1) - int(margin)


def write_png(path: Path, img: np.ndarray) -> None:
    """Write a uint8 (h, w, 3) network input losslessly (s7.1 "stored as lossless PNG").

    ``cv2.imwrite`` with no colour conversion: the array keeps (g_VV, g_VH, g_mean) in its last axis,
    ``cv2.imread`` returns the same array, and inference passes arrays in the same order, so any BGR
    handling inside Ultralytics applies to training and inference alike. The folder must exist (the
    caller passes the crop store explicitly); a failed write raises OSError."""
    img = np.asarray(img)
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != len(rule_v3.NET_CHANNELS):
        raise ValueError(f"expected a uint8 (h, w, 3) array, got {img.dtype} {img.shape}")
    p = Path(path)
    if p.suffix.lower() != ".png":
        raise ValueError(f"crops are stored as lossless PNG; refusing suffix {p.suffix!r}")
    if not cv2.imwrite(str(p), np.ascontiguousarray(img)):
        raise OSError(f"cv2.imwrite failed for {p}")


# ================================================================== s7.1 boxes and crop labels


def object_boxes(labels: "SceneLabels") -> np.ndarray:
    """float64 (n, 4) boxes (x0, y0, x1, y1) of the objects of a scene, file order (s7.1).

    Objects = HIGH or MEDIUM rows, vessels and non-vessels, label errors excluded
    (``labels.sets["object"]``); each box is the 20 x 20 px square centred on the pixel centre
    (col + 0.5, row + 0.5). LOW rows are not boxed (AMD2 G11)."""
    obj = np.asarray(labels.sets["object"], dtype=bool)
    row = np.asarray(labels.row, dtype=np.float64)[obj]
    col = np.asarray(labels.col, dtype=np.float64)[obj]
    half = rule_v3.BOX_PX / 2.0
    cx, cy = col + rule_v3.PIXEL_CENTRE_OFFSET, row + rule_v3.PIXEL_CENTRE_OFFSET
    return np.stack([cx - half, cy - half, cx + half, cy + half], axis=1).reshape(-1, 4)


def crop_labels(boxes: np.ndarray, y0: int, x0: int, size: int) -> np.ndarray:
    """YOLO rows (cls, cx, cy, w, h normalised) of the boxes clipped to the crop (s7.1).

    A box is kept if at least 50% of its area lies inside the crop and both clipped sides are >= 2 px;
    one class (0). Identical arithmetic to ``scripts/build_detector_crops.crop_labels`` (version 2.0)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    c = b - np.array([x0, y0, x0, y0], dtype=np.float64)
    c = np.clip(c, 0, size)
    w, h = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    keep = ((area > 0) & (w * h >= rule_v3.BOX_MIN_INSIDE_SHARE * area) & (w >= rule_v3.BOX_MIN_SIDE_PX)
            & (h >= rule_v3.BOX_MIN_SIDE_PX))
    c, w, h = c[keep], w[keep], h[keep]
    return np.c_[np.zeros(len(c)), (c[:, 0] + w / 2) / size, (c[:, 1] + h / 2) / size, w / size, h / size]


def yolo_label_text(rows: np.ndarray) -> str:
    """The YOLO label file text of ``crop_labels`` rows, formatted as the version 2.0 crop script writes it."""
    r = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    return "".join(f"0 {a:.6f} {b:.6f} {w:.6f} {h:.6f}\n" for _, a, b, w, h in r)


# ================================================================== s7.1 crop set


def _half_up_count(share: float, n: int) -> int:
    """floor(share * n + 1/2) in exact arithmetic on the decimal value of ``share`` (B1: (n + 5) // 10 at 0.10)."""
    return math.floor(Fraction(repr(float(share))) * int(n) + Fraction(1, 2))


@dataclass
class CropPlan:
    """s7.1 detector crop set: (scene index, r, c) with 1-based cells, each list in canonical unit order."""

    train: List[Tuple[int, int, int]]
    val: List[Tuple[int, int, int]]
    n_object_cores: int  # object-bearing cores of D before the cap
    capped: bool  # True if n_object_cores > cap (then exactly `cap` object cores are in the set)


def plan_crops(cores: Sequence[Tuple[int, int, int, int, int]], seed: int = rule_v3.CROP_SEED,
               cap: int = rule_v3.CROP_CAP, val_share: float = rule_v3.CROP_VAL_SHARE) -> CropPlan:
    """s7.1 training set of the detector, drawn with one ``default_rng(seed)`` used in sequence.

    cores: (scene index, r, c, n_objects, n_any) for every unit of D in canonical order (scenes in D
    order, each scene's units contiguous and row-major; n_objects = HIGH/MEDIUM rows, n_any = non-error
    rows of any confidence in the core). Object-bearing: n_objects >= 1. Empty: n_any == 0 (a core with
    LOW rows only is neither, AMD2 G11). Steps, in this order on the one generator:

    1. cap: only if there are more than ``cap`` object-bearing cores, ``choice(n_obj, size=cap,
       replace=False)``, sorted (uniform sampling without replacement);
    2. empties: ``choice(n_empty, size=min(n_pos, n_empty), replace=False)``, sorted, n_pos = object
       cores in the set ("an equal number of empty cores ... or all empty cores if there are fewer");
    3. validation: crop list = selected object cores then selected empty cores (canonical order each);
       per scene in D order, a ``permutation`` of the scene's crop positions, of which the first
       floor(val_share * n + 1/2) go to validation (10% stratified by scene). The count is integer half-up
       rounding on the decimal value of ``val_share`` (author answer B1 of 8 Dec 2026), (n + 5) // 10 at the
       rule's 0.10, since Python's ``round`` gives 0 for n = 5 and 2 for n = 25.

    Without a cap this is call for call the draw sequence of the version 2.0 crop script
    (``scripts/build_detector_crops.py``, which uses ``round``), so both give the same split on the same
    cores whenever no scene has a crop count at which the two roundings differ (the one-generator reading is
    answer B15)."""
    rows = [tuple(int(v) for v in core) for core in cores]
    if any(len(t) != 5 for t in rows):
        raise ValueError("cores must be (scene index, r, c, n_objects, n_any) tuples")
    scene_order: List[int] = []
    last: Dict[int, Tuple[int, int]] = {}
    for k, r, c, n_obj, n_any in rows:
        if r < 1 or c < 1:
            raise ValueError("cells are 1-based")
        if n_obj < 0 or n_any < n_obj:
            raise ValueError(f"inconsistent counts at {(k, r, c)}: n_objects {n_obj}, n_any {n_any}")
        if k not in last:
            scene_order.append(k)
        elif scene_order[-1] != k:
            raise ValueError(f"the units of scene {k} are not contiguous (canonical order required)")
        elif (r, c) <= last[k]:
            raise ValueError(f"scene {k}: cells not in row-major order at {(r, c)}")
        last[k] = (r, c)
    if cap < 0:
        raise ValueError("cap must be non-negative")
    rng = np.random.default_rng(seed)
    obj = [i for i, t in enumerate(rows) if t[3] >= 1]
    empty = [i for i, t in enumerate(rows) if t[4] == 0]
    capped = len(obj) > cap
    if capped:
        obj = [obj[t] for t in sorted(rng.choice(len(obj), size=cap, replace=False))]
    take = rng.choice(len(empty), size=min(len(obj), len(empty)), replace=False)
    crops = obj + [empty[t] for t in sorted(take)]  # positions into `rows`, as the v2 script's crop list
    is_val = np.zeros(len(crops), dtype=bool)
    crop_scene = [rows[i][0] for i in crops]
    for k in scene_order:
        idx = [m for m, s in enumerate(crop_scene) if s == k]
        idx = list(rng.permutation(idx))
        n_val = _half_up_count(val_share, len(idx))
        is_val[idx[:n_val]] = True
    chosen = sorted(zip(crops, is_val.tolist()))  # canonical unit order
    train = [rows[i][:3] for i, v in chosen if not v]
    val = [rows[i][:3] for i, v in chosen if v]
    return CropPlan(train=train, val=val, n_object_cores=sum(1 for t in rows if t[3] >= 1), capped=capped)


# ================================================================== s8.3 point matching


def box_centres(boxes: np.ndarray) -> np.ndarray:
    """float64 (n, 2) detection positions (x, y) = box centres of (x0, y0, x1, y1) boxes in scene pixels (s8.3)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])], axis=1).reshape(-1, 2)


def _codes(label_conf) -> np.ndarray:
    """int8 confidence codes (0 HIGH, 1 MEDIUM, 2 LOW) from codes or from the strings of rule_v3.CONFIDENCES."""
    a = np.asarray(label_conf)
    if a.size == 0:
        return np.zeros(0, dtype=np.int8)
    if a.dtype.kind in "iu":
        if not np.isin(a, (HIGH, MEDIUM, LOW)).all():
            raise ValueError("confidence codes must be 0 (HIGH), 1 (MEDIUM) or 2 (LOW)")
        return a.astype(np.int8).ravel()
    if a.dtype.kind in "USO":
        try:
            return np.array([_CONF_CODE[str(v)] for v in a.ravel()], dtype=np.int8)
        except KeyError as e:
            raise ValueError(f"unknown confidence value {e.args[0]!r}") from None
    raise ValueError(f"confidence values of dtype {a.dtype} are not supported")


def _points(xy, name: str) -> np.ndarray:
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(p).all():
        raise ValueError(f"{name} holds non-finite coordinates")
    return p


def label_points(labels: "SceneLabels") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label_xy, label_conf, label_file_row) of the s8.3 matching for one scene: the non-error rows of
    any confidence (s2.1 label errors excluded), file order, positions (col + 0.5, row + 0.5)."""
    ok = np.asarray(labels.error) == 0
    row = np.asarray(labels.row, dtype=np.float64)[ok]
    col = np.asarray(labels.col, dtype=np.float64)[ok]
    xy = np.stack([col + rule_v3.PIXEL_CENTRE_OFFSET, row + rule_v3.PIXEL_CENTRE_OFFSET], axis=1).reshape(-1, 2)
    return xy, _codes(np.asarray(labels.confidence)[ok]), np.asarray(labels.file_row, dtype=np.int64)[ok]


def _candidate_pairs(det: np.ndarray, lab: np.ndarray, radius: float, method: str = "auto"
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(detection index, label index, squared distance) of every pair with dx^2 + dy^2 <= radius^2.

    "dense" evaluates all pairs; "tree" prefilters with a cKDTree ball query of a slightly larger radius
    and applies the same exact test, so both return the same pairs (the squared distances are the same
    floating-point expression)."""
    n, m = det.shape[0], lab.shape[0]
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64))
    if n == 0 or m == 0:
        return empty
    r2 = float(radius) * float(radius)
    if method == "auto":
        method = "dense" if n * m <= _DENSE_MAX_PAIRS else "tree"
    if method == "dense":
        ii_l, jj_l, dd_l = [], [], []
        step = max(1, _DENSE_MAX_PAIRS // m)
        for a in range(0, n, step):
            dx = det[a : a + step, 0:1] - lab[None, :, 0]
            dy = det[a : a + step, 1:2] - lab[None, :, 1]
            d2 = dx * dx + dy * dy
            i, j = np.nonzero(d2 <= r2)
            ii_l.append(i + a)
            jj_l.append(j)
            dd_l.append(d2[i, j])
        return (np.concatenate(ii_l).astype(np.int64), np.concatenate(jj_l).astype(np.int64),
                np.concatenate(dd_l))
    if method != "tree":
        raise ValueError(f"unknown method {method!r}")
    tree = cKDTree(lab)
    lists = tree.query_ball_point(det, r=float(radius) * (1.0 + 1e-9) + 1e-9)
    counts = np.fromiter((len(v) for v in lists), dtype=np.int64, count=n)
    if counts.sum() == 0:
        return empty
    ii = np.repeat(np.arange(n, dtype=np.int64), counts)
    jj = np.fromiter((j for v in lists for j in v), dtype=np.int64, count=int(counts.sum()))
    dx = det[ii, 0] - lab[jj, 0]
    dy = det[ii, 1] - lab[jj, 1]
    d2 = dx * dx + dy * dy
    ok = d2 <= r2
    return ii[ok], jj[ok], d2[ok]


@dataclass
class PointMatch:
    """Result of the s8.3 matching of one scene."""

    order: np.ndarray  # int64 (n,): detections in matching order (stable descending confidence)
    status: np.ndarray  # int8 (n,), input order: 1 TP, 0 FP, -1 removed (assigned to a LOW row)
    label_index: np.ndarray  # int64 (n,), input order: index of the assigned label row in the inputs, -1 if none


def match_points(det_xy: np.ndarray, det_conf: np.ndarray, label_xy: np.ndarray, label_conf: np.ndarray,
                 label_file_row: np.ndarray, radius: float = rule_v3.MATCH_RADIUS_PX) -> PointMatch:
    """s8.3 greedy matching of one scene.

    det_xy: (n, 2) box centres (x, y) in scene pixels, in list order (windows in row-major unit order,
    then the detector's output order); det_conf: (n,). label_xy: (m, 2) pixel centres (col + 0.5,
    row + 0.5) of the scene's non-error label rows of any confidence (``label_points``); label_conf:
    codes 0 HIGH, 1 MEDIUM, 2 LOW; label_file_row: row index in the split's label file.

    Detections are taken in descending confidence (stable, so ties keep list order); each is assigned
    to the nearest not-yet-assigned row with Euclidean distance <= radius (20 px = 200 m), distance ties
    to the lower file row (then the lower input index). Assigned to HIGH or MEDIUM: true positive;
    assigned to LOW: removed, neither true nor false positive, and the LOW row is used up; none within
    the radius: false positive. Distances are compared as dx^2 + dy^2 in float64."""
    det = _points(det_xy, "det_xy")
    conf = np.asarray(det_conf, dtype=np.float64).ravel()
    if conf.size != det.shape[0]:
        raise ValueError("det_xy and det_conf differ in length")
    if not np.isfinite(conf).all():
        raise ValueError("det_conf holds non-finite values")
    lab = _points(label_xy, "label_xy")
    codes = _codes(label_conf)
    frow = np.asarray(label_file_row, dtype=np.int64).ravel()
    if codes.size != lab.shape[0] or frow.size != lab.shape[0]:
        raise ValueError("label_xy, label_conf and label_file_row differ in length")
    if not radius >= 0:
        raise ValueError("radius must be non-negative")
    n = conf.size
    order = np.argsort(-conf, kind="stable").astype(np.int64)
    status = np.zeros(n, dtype=np.int8)
    label_index = np.full(n, -1, dtype=np.int64)
    ii, jj, d2 = _candidate_pairs(det, lab, radius)
    if ii.size:
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)
        s = np.lexsort((jj, frow[jj], d2, rank[ii]))  # by matching order, then distance, file row, index
        done, used = bytearray(n), bytearray(lab.shape[0])
        for a, b in zip(ii[s].tolist(), jj[s].tolist()):
            if done[a] or used[b]:
                continue
            done[a] = used[b] = 1
            label_index[a] = b
        hit = label_index >= 0
        status[hit] = np.where(codes[label_index[hit]] == LOW, -1, 1).astype(np.int8)
    return PointMatch(order=order, status=status, label_index=label_index)


def scene_match(det_xy: np.ndarray, det_conf: np.ndarray, label_xy: np.ndarray, label_conf: np.ndarray,
                label_file_row: np.ndarray, radius: float = rule_v3.MATCH_RADIUS_PX
                ) -> Tuple[np.ndarray, np.ndarray, int]:
    """(conf descending, tp bool, n_gt) of one scene under the s8.3 matching.

    Removed (LOW-assigned) detections are excluded, so precision runs over true and false positives
    only (s8.7); n_gt = the HIGH and MEDIUM rows among the labels (the objects of s8.3; objects in
    skipped units stay in it). The triple is the per-scene input of ``evaluate.pool_matches``,
    ``evaluate.ap_voc`` (AP_pt), ``evaluate.fp_at_recall`` (s8.5) and ``evaluate.recall_at`` (s8.4).
    conf keeps the floating dtype of det_conf (float32 detector output stays float32, so ``f1_curve``
    can compare it with the c_F1 grid in that dtype); non-floating input becomes float64. The matching
    order is the same either way (float32 to float64 is exact and monotone)."""
    pm = match_points(det_xy, det_conf, label_xy, label_conf, label_file_row, radius)
    o = pm.order[pm.status[pm.order] != -1]
    c_in = np.asarray(det_conf)
    conf = c_in.astype(c_in.dtype if c_in.dtype.kind == "f" else np.float64, copy=False).ravel()[o]
    n_gt = int(np.count_nonzero(_codes(label_conf) != LOW))
    return conf, pm.status[o] == 1, n_gt


def ap_pt(per_scene: Sequence[Tuple[np.ndarray, np.ndarray, int]]) -> float:
    """s8.7 AP_pt: VOC all-point interpolated AP of the ``scene_match`` triples pooled over the scenes."""
    return evaluate.ap_voc(*evaluate.pool_matches(per_scene))


def fp_at_r_star(per_scene: Sequence[Tuple[np.ndarray, np.ndarray, int]], n_scenes: int,
                 r_star: float = rule_v3.R_STAR) -> dict:
    """s8.5: tau* = the largest tau with pooled recall >= r*; FP per scene = false positives with
    conf >= tau* / n_scenes (``evaluate.fp_at_recall`` on the pooled ``scene_match`` triples)."""
    conf, tp, n_gt = evaluate.pool_matches(per_scene)
    return evaluate.fp_at_recall(conf, tp, n_gt, n_scenes, r_star)


# ================================================================== s8.12 official metrics (metric.py convention)


def submit_rc(det_xy: np.ndarray) -> np.ndarray:
    """s8.12: a detection with box centre (x, y) is submitted as (row, column) = (y - 0.5, x - 0.5)."""
    p = np.asarray(det_xy, dtype=np.float64).reshape(-1, 2)
    return np.stack([p[:, 1] - rule_v3.SUBMIT_OFFSET_PX, p[:, 0] - rule_v3.SUBMIT_OFFSET_PX], axis=1).reshape(-1, 2)


def official_label_arrays(labels: "SceneLabels") -> Dict[str, np.ndarray]:
    """Per-scene inputs of the s8.12 functions from the parsed labels (non-error rows only, file order):
    "gt_rc" (HIGH and MEDIUM rows, (row, col) as labelled), "gt_file_row", "gt_distance_km",
    "gt_is_vessel" (1 True, 0 False, -1 missing), "low_rc", "low_file_row"."""
    ok = np.asarray(labels.error) == 0
    codes = np.zeros(ok.size, dtype=np.int8)
    codes[ok] = _codes(np.asarray(labels.confidence)[ok])
    gt, low = ok & (codes != LOW), ok & (codes == LOW)
    rc = np.stack([np.asarray(labels.row, dtype=np.float64), np.asarray(labels.col, dtype=np.float64)],
                  axis=1).reshape(-1, 2)
    frow = np.asarray(labels.file_row, dtype=np.int64)
    return {"gt_rc": rc[gt], "gt_file_row": frow[gt],
            "gt_distance_km": np.asarray(labels.distance_km, dtype=np.float64)[gt],
            "gt_is_vessel": np.asarray(labels.is_vessel, dtype=np.int8)[gt],
            "low_rc": rc[low], "low_file_row": frow[low]}


def _rc(a, name: str) -> np.ndarray:
    return _points(a, name)


def _hungarian_tp(pred: np.ndarray, gt: np.ndarray, pix_m: float, tol_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """metric.py localisation core for one scene: (prediction index, ground-truth index) of the TP pairs.

    compute_loc_performance (L162-182; match_low_confidence_preds L71-93 is the same core on all rows):
    L170 "dist_mat = distance_matrix(pred_array, gt_array, p=2) * PIX_TO_M", the Euclidean pixel
    distance of ``scipy.spatial.distance_matrix`` times pix_m (10 m), in metres; L171-172 entries above
    tol_m become 9999999 * PIX_TO_M; L175 "rows, cols = linear_sum_assignment(dist_mat)" with the
    predictions as rows and the label rows as columns, each in the order given; L181 an assigned pair is
    a TP iff its distance is "< distance_tolerance" (strict: a pair at exactly 200 m is no TP)."""
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    d = distance_matrix(pred, gt, p=2) * pix_m
    d[d > tol_m] = _COSTLY_DIST
    rows, cols = linear_sum_assignment(d)
    ok = d[rows, cols] < tol_m
    return rows[ok].astype(np.int64), cols[ok].astype(np.int64)


def drop_low_matched(pred_rc: np.ndarray, gt_rc: np.ndarray, low_rc: np.ndarray,
                     pix_m: float = rule_v3.METRIC_PIX_TO_M, tol_m: float = rule_v3.METRIC_DISTANCE_TOLERANCE_M,
                     *, gt_file_row: Optional[np.ndarray] = None, low_file_row: Optional[np.ndarray] = None
                     ) -> np.ndarray:
    """bool (n_pred,): predictions kept by metric.py's drop_low_confidence_preds in one scene (s8.12).

    match_low_confidence_preds (L71-93): the scene's predictions are assigned (``_hungarian_tp``) to all
    its label rows, HIGH, MEDIUM and LOW together (L72-75, L82-87); a prediction whose assigned row is
    LOW at a distance < tol_m is dropped (L89-93, removed from the predictions at L48), neither TP nor
    FP. metric.py takes the rows in label-file order: rows are put in file order when both file-row
    arrays are given, otherwise HIGH/MEDIUM then LOW (only tied optima depend on the order; the
    ``official_*`` functions require the file rows when it can matter)."""
    pred, gt, low = _rc(pred_rc, "pred_rc"), _rc(gt_rc, "gt_rc"), _rc(low_rc, "low_rc")
    keep = np.ones(pred.shape[0], dtype=bool)
    if low.shape[0] == 0 or pred.shape[0] == 0:
        return keep
    rows_all = np.concatenate([gt, low])
    is_low = np.r_[np.zeros(gt.shape[0], bool), np.ones(low.shape[0], bool)]
    if gt_file_row is not None and low_file_row is not None:
        fr = np.concatenate([np.asarray(gt_file_row, np.int64).ravel(), np.asarray(low_file_row, np.int64).ravel()])
        if fr.size != rows_all.shape[0]:
            raise ValueError("file-row arrays differ in length from the label arrays")
        o = np.argsort(fr, kind="stable")
        rows_all, is_low = rows_all[o], is_low[o]
    p, g = _hungarian_tp(pred, rows_all, pix_m, tol_m)
    keep[p[is_low[g]]] = False
    return keep


def _scene_official(pred: np.ndarray, gt: np.ndarray, low: np.ndarray, pix_m: float, tol_m: float,
                    gt_file_row, low_file_row) -> dict:
    """metric.py's treatment of one scene of a submission (main L539-570, score L414-427).

    1. L550-553: the ground truth is restricted to the scenes that hold at least one prediction
       ("ground_truth["scene_id"].isin(inference["scene_id"].unique())"), so a scene without any
       submitted prediction is not scored at all (its rows are no FN). Reason "no_prediction".
    2. L557-558: drop_low_confidence_preds on all label rows of the scene (``drop_low_matched``).
    3. L559-561: the ground truth becomes the HIGH and MEDIUM rows, and L418 loops over the scenes of
       that ground truth only, so a scene without HIGH or MEDIUM rows is not scored (its predictions are
       no FP). Reason "no_ground_truth".
    4. L421-427: compute_loc_performance on the kept predictions (submission order) and the HIGH and
       MEDIUM rows in label-file order (sorted by gt_file_row when given).
    A scored scene whose predictions were all dropped in step 2 makes metric.py raise (L163-170 build
    an empty array and distance_matrix refuses it); here it scores TP 0, FP 0, FN = its rows and is
    flagged "all_dropped".

    Returns {"scored", "reason", "keep" (bool over pred), "tp_pred" (indices into pred), "tp_gt"
    (indices into gt as passed), "all_dropped"}."""
    out = {"scored": False, "reason": None, "keep": np.ones(pred.shape[0], dtype=bool),
           "tp_pred": np.zeros(0, np.int64), "tp_gt": np.zeros(0, np.int64), "all_dropped": False}
    if pred.shape[0] == 0:
        out["reason"] = "no_prediction"
        return out
    if gt.shape[0] and low.shape[0] and (gt_file_row is None or low_file_row is None):
        raise ValueError("gt_file_row and low_file_row are required for a scene with predictions, HIGH/MEDIUM "
                         "and LOW rows: metric.py assigns the rows in label-file order (L72-87)")
    keep = drop_low_matched(pred, gt, low, pix_m, tol_m, gt_file_row=gt_file_row, low_file_row=low_file_row)
    out["keep"] = keep
    if gt.shape[0] == 0:
        out["reason"] = "no_ground_truth"
        return out
    out["scored"] = True
    order = np.arange(gt.shape[0])
    if gt_file_row is not None:
        gfr = np.asarray(gt_file_row, np.int64).ravel()
        if gfr.size != gt.shape[0]:
            raise ValueError("gt_file_row and gt_rc differ in length")
        order = np.argsort(gfr, kind="stable")
    kept_idx = np.nonzero(keep)[0]
    if kept_idx.size == 0:
        out["all_dropped"] = True
        return out
    p, g = _hungarian_tp(pred[kept_idx], gt[order], pix_m, tol_m)
    out["tp_pred"], out["tp_gt"] = kept_idx[p], order[g]
    return out


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """calculate_p_r_f (L348-359): precision, recall, F1 with 0 for an empty denominator (its NaN test at
    L361 never fires, so no undefined value is reported)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _per_scene(seq, n: Optional[int], name: str) -> list:
    out = list(seq) if seq is not None else [None] * int(n)
    if n is not None and len(out) != n:
        raise ValueError(f"{name}: {len(out)} scenes, expected {n}")
    return out


def _unscored(rows: list) -> Dict[str, List[int]]:
    return {why: [s for s, r in enumerate(rows) if r["reason"] == why] for why in ("no_prediction", "no_ground_truth")}


def official_f1(pred_rc: Sequence[np.ndarray], gt_rc: Sequence[np.ndarray], low_rc: Sequence[np.ndarray],
                pix_m: float = rule_v3.METRIC_PIX_TO_M,
                tol_m: float = rule_v3.METRIC_DISTANCE_TOLERANCE_M, *,
                gt_file_row: Optional[Sequence[np.ndarray]] = None,
                low_file_row: Optional[Sequence[np.ndarray]] = None) -> dict:
    """s8.12 F1_D by the metric.py convention, pooled over the scenes of the submission.

    Per scene (lists aligned by scene): pred_rc (n, 2) the submitted predictions (row, col) in index
    space, in submission order (``submit_rc`` of the box centres selected by ``conf_at_least(conf,
    c_F1)``, in the s8.3 list order); gt_rc (m, 2) the HIGH and MEDIUM rows (row, col) as labelled;
    low_rc (l, 2) the LOW rows; gt_file_row, low_file_row their rows in the split's label file
    (``official_label_arrays``), required for a scene with predictions, HIGH/MEDIUM rows and LOW rows.
    Every scene goes through ``_scene_official`` (scenes without predictions or without HIGH/MEDIUM
    rows are not scored, as in metric.py); tp, fp and fn are summed over the scored scenes (L425-427)
    and precision, recall and F1 come from the sums (``_prf``, L348-359).

    Returns {"tp", "fp", "fn", "dropped_low", "precision", "recall", "f1", "per_scene" (per scene
    {"tp", "fp", "fn", "dropped_low", "scored", "reason"}), "n_scored", "unscored" ({"no_prediction":
    [scene positions], "no_ground_truth": [...]}), "all_dropped" (positions where metric.py would
    raise)}."""
    n = len(pred_rc)
    gts, lows = _per_scene(gt_rc, n, "gt_rc"), _per_scene(low_rc, n, "low_rc")
    gfr, lfr = _per_scene(gt_file_row, n, "gt_file_row"), _per_scene(low_file_row, n, "low_file_row")
    tp = fp = fn = dropped = 0
    rows, all_dropped = [], []
    for s in range(n):
        pred, gt, low = _rc(pred_rc[s], "pred_rc"), _rc(gts[s], "gt_rc"), _rc(lows[s], "low_rc")
        sc = _scene_official(pred, gt, low, pix_m, tol_m, gfr[s], lfr[s])
        r = {"tp": 0, "fp": 0, "fn": 0, "dropped_low": int((~sc["keep"]).sum()), "scored": sc["scored"],
             "reason": sc["reason"]}
        if sc["scored"]:
            t = int(sc["tp_pred"].size)
            r.update(tp=t, fp=int(sc["keep"].sum()) - t, fn=int(gt.shape[0]) - t)
            tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
        if sc["all_dropped"]:
            all_dropped.append(s)
        dropped += r["dropped_low"]
        rows.append(r)
    precision, recall, f1 = _prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "dropped_low": dropped, "precision": precision, "recall": recall,
            "f1": f1, "per_scene": rows, "n_scored": sum(r["scored"] for r in rows), "unscored": _unscored(rows),
            "all_dropped": all_dropped}


def shore_subsets(pred_rc: np.ndarray, gt_distance_km: np.ndarray, contours_rc: np.ndarray,
                  gt_max_km: float = rule_v3.F1S_GT_MAX_SHORE_KM,
                  pred_max_km: float = rule_v3.METRIC_PRED_SHORE_KM, *,
                  pix_m: float = rule_v3.METRIC_PIX_TO_M) -> Tuple[np.ndarray, np.ndarray]:
    """(prediction mask, ground-truth mask) of the F1_S subsets of one scene (s8.12).

    Ground truth (L441-444): ``distance_from_shore_km <= gt_max_km`` (2 km) as given; the placeholder
    9999.99 and missing (NaN) values fall outside, and no distance is recomputed (AMD2 5.7).

    Predictions (get_shore_preds, L97-134), on (row, col) in index space: the radius in pixels is
    pred_max_km * 1000 / pix_m (L126). metric.py passes shore_tolerance + distance_tolerance / 1000
    (L449), 2 + 200 / 1000 = 2.2 km, so the radius is 220.0 px; pred_max_km defaults to
    ``rule_v3.METRIC_PRED_SHORE_KM`` (2.2, the same double). contours_rc (k, 2): the vertices of all
    contours of the scene's shoreline file stacked as stored (L119 np.vstack), in the (row, col) order of
    the predictions' tree (L122-125). ``KDTree(vertices).sparse_distance_matrix(KDTree(predictions),
    radius, p=2)`` (L126) keeps the pairs at distance <= radius, and L130 "dists[dists == 0] = 9999999"
    then discards every zero entry, also a real zero distance: a prediction is near the shore iff some
    vertex lies at a distance d with 0 < d <= radius, so one lying exactly on a vertex with no other
    vertex in range is not near (L131-133). The same scipy calls are made here, with COO output instead
    of the dense array (the same entries). No vertex: no prediction is near (L116-117). Non-finite
    vertices raise (scipy's KDTree refuses them, so metric.py would stop as well)."""
    pred = _rc(pred_rc, "pred_rc")
    gt_mask = np.asarray(gt_distance_km, dtype=np.float64).ravel() <= gt_max_km  # NaN -> False
    contours = np.asarray(contours_rc, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(contours).all():
        raise ValueError("contour vertices must be finite (metric.py's KDTree refuses other values)")
    pred_mask = np.zeros(pred.shape[0], dtype=bool)
    if pred.shape[0] and contours.shape[0]:
        radius_px = pred_max_km * 1000 / pix_m
        sdm = KDTree(contours).sparse_distance_matrix(KDTree(pred), radius_px, p=2, output_type="coo_matrix")
        pred_mask[np.asarray(sdm.col)[np.asarray(sdm.data) != 0]] = True
    return pred_mask, gt_mask


def official_f1_shore(pred_rc: Sequence[np.ndarray], gt_rc: Sequence[np.ndarray], low_rc: Sequence[np.ndarray],
                      gt_distance_km: Sequence[np.ndarray], contours_rc: Sequence[np.ndarray],
                      pix_m: float = rule_v3.METRIC_PIX_TO_M,
                      tol_m: float = rule_v3.METRIC_DISTANCE_TOLERANCE_M,
                      gt_max_km: float = rule_v3.F1S_GT_MAX_SHORE_KM,
                      pred_max_km: float = rule_v3.METRIC_PRED_SHORE_KM, *,
                      gt_file_row: Optional[Sequence[np.ndarray]] = None,
                      low_file_row: Optional[Sequence[np.ndarray]] = None) -> dict:
    """s8.12 F1_S by the metric.py convention, pooled over the scenes.

    Inputs as ``official_f1``, plus per scene gt_distance_km (m,) of the HIGH and MEDIUM rows and
    contours_rc (k, 2), the stacked contour vertices (``shore_subsets``). Per scene: steps 1 to 3 of
    ``_scene_official`` (the LOW drop runs on the full scene before any shore filter, L557-561 before
    L439-450); then the shore subsets (``shore_subsets`` on the kept predictions, submission order kept,
    and on the HIGH and MEDIUM rows, file order); the scene counts only when both subsets are non-empty
    (L456 "if (len(gt_sc_shore) > 0) and (len(pred_sc_shore) > 0):", so shore rows of a scene without
    shore predictions are no FN and shore predictions of a scene without shore rows are no FP), and
    then compute_loc_performance on the two subsets (L457-466). Precision, recall and F1 come from the
    pooled counts (L478-480); the guard at L468-482 (0 when no shore row lies in a predicted scene)
    gives the same value, because a scene can only count when it holds shore rows and predictions.

    Returns {"tp", "fp", "fn", "precision", "recall", "f1", "per_scene" ({"tp", "fp", "fn", "n_pred",
    "n_gt", "counted", "reason"}), "n_counted", "n_placeholder" (HIGH and MEDIUM rows carrying 9999.99,
    reported next to F1_S, G0-X 11), "all_dropped"}."""
    n = len(pred_rc)
    gts, lows = _per_scene(gt_rc, n, "gt_rc"), _per_scene(low_rc, n, "low_rc")
    dists, conts = _per_scene(gt_distance_km, n, "gt_distance_km"), _per_scene(contours_rc, n, "contours_rc")
    gfr, lfr = _per_scene(gt_file_row, n, "gt_file_row"), _per_scene(low_file_row, n, "low_file_row")
    tp = fp = fn = n_placeholder = 0
    rows, all_dropped = [], []
    for s in range(n):
        pred, gt, low = _rc(pred_rc[s], "pred_rc"), _rc(gts[s], "gt_rc"), _rc(lows[s], "low_rc")
        dist = np.asarray(dists[s], dtype=np.float64).ravel()
        if dist.size != gt.shape[0]:
            raise ValueError("gt_distance_km and gt_rc differ in length")
        n_placeholder += int(np.count_nonzero(dist == rule_v3.DISTANCE_PLACEHOLDER_KM))
        sc = _scene_official(pred, gt, low, pix_m, tol_m, gfr[s], lfr[s])
        if sc["all_dropped"]:
            all_dropped.append(s)
        r = {"tp": 0, "fp": 0, "fn": 0, "n_pred": 0, "n_gt": 0, "counted": False, "reason": sc["reason"]}
        if not sc["scored"]:
            rows.append(r)
            continue
        order = np.arange(gt.shape[0])
        if gfr[s] is not None:
            order = np.argsort(np.asarray(gfr[s], np.int64).ravel(), kind="stable")
        gt_o, dist_o = gt[order], dist[order]
        p_kept = pred[sc["keep"]]
        pm, gm = shore_subsets(p_kept, dist_o, conts[s], gt_max_km, pred_max_km, pix_m=pix_m)
        ps, gs = p_kept[pm], gt_o[gm]
        r.update(n_pred=int(ps.shape[0]), n_gt=int(gs.shape[0]))
        if ps.shape[0] == 0 or gs.shape[0] == 0:
            rows.append(r)
            continue
        t = int(_hungarian_tp(ps, gs, pix_m, tol_m)[0].size)
        r.update(tp=t, fp=int(ps.shape[0]) - t, fn=int(gs.shape[0]) - t, counted=True)
        rows.append(r)
        tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
    precision, recall, f1 = _prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "per_scene": rows, "n_counted": sum(r["counted"] for r in rows), "n_placeholder": n_placeholder,
            "all_dropped": all_dropped}


def _vessel_flags(v, missing_is_vessel: bool) -> np.ndarray:
    """(is vessel, is known) from bool, or codes 1 True / 0 False / -1 or NaN missing."""
    a = np.asarray(v)
    if a.dtype == bool:
        return a.ravel()
    f = a.astype(np.float64).ravel()
    missing = ~np.isfinite(f) | (f == -1)
    if not np.isin(f[~missing], (0.0, 1.0)).all():
        raise ValueError("is_vessel codes must be 1 (True), 0 (False) or -1 / NaN (missing)")
    return (f == 1.0) | (missing & missing_is_vessel)


def vessel_recall(pred_rc: Sequence[np.ndarray], gt_rc: Sequence[np.ndarray], gt_is_vessel: Sequence[np.ndarray],
                  low_rc: Sequence[np.ndarray], pix_m: float = rule_v3.METRIC_PIX_TO_M,
                  tol_m: float = rule_v3.METRIC_DISTANCE_TOLERANCE_M, *, missing_is_vessel: bool = True,
                  gt_file_row: Optional[Sequence[np.ndarray]] = None,
                  low_file_row: Optional[Sequence[np.ndarray]] = None) -> float:
    """s8.12 vessel-only recall at c_F1 under the ``official_f1`` (F1_D) assignment, pooled over the
    scenes F1_D scores (``_scene_official``; not a metric.py quantity, so it follows F1_D's scenes).

    Numerator: HIGH and MEDIUM vessel rows assigned as TP; denominator: all HIGH and MEDIUM vessel rows
    of the scored scenes. A vessel is a row with is_vessel True or missing (s2.1: "missing counts as a
    vessel"); with ``missing_is_vessel=False`` only is_vessel True counts. NaN if there is no vessel row."""
    n = len(pred_rc)
    gts, lows = _per_scene(gt_rc, n, "gt_rc"), _per_scene(low_rc, n, "low_rc")
    ves = _per_scene(gt_is_vessel, n, "gt_is_vessel")
    gfr, lfr = _per_scene(gt_file_row, n, "gt_file_row"), _per_scene(low_file_row, n, "low_file_row")
    hit = total = 0
    for s in range(n):
        pred, gt, low = _rc(pred_rc[s], "pred_rc"), _rc(gts[s], "gt_rc"), _rc(lows[s], "low_rc")
        flags = _vessel_flags(ves[s], missing_is_vessel)
        if flags.size != gt.shape[0]:
            raise ValueError("gt_is_vessel and gt_rc differ in length")
        sc = _scene_official(pred, gt, low, pix_m, tol_m, gfr[s], lfr[s])
        if not sc["scored"]:
            continue
        hit += int(flags[sc["tp_gt"]].sum())
        total += int(flags.sum())
    return hit / total if total else float("nan")


# ================================================================== s8.12 c_F1


def conf_at_least(conf: np.ndarray, c: float) -> np.ndarray:
    """bool mask conf >= c, compared in the floating dtype of conf (s8.12 "at confidence c_F1").

    The detector's confidences are float32; the grid value c is cast to that dtype first, so a
    confidence equal to float32(c) (for example float32(0.01) = 0.0099999998) counts as conf >= c,
    and float64 confidences are compared with the float64 c. Non-floating conf is compared in float64."""
    a = np.asarray(conf)
    dt = a.dtype if a.dtype.kind == "f" else np.dtype(np.float64)
    return a.astype(dt, copy=False) >= dt.type(c)


def _pooled_conf_dtype(per_crop: Sequence[Tuple[np.ndarray, np.ndarray, int]]) -> np.dtype:
    dts = {np.asarray(t[0]).dtype for t in per_crop if np.asarray(t[0]).size}
    dts = {d if d.kind == "f" else np.dtype(np.float64) for d in dts}
    if len(dts) > 1:
        raise ValueError("confidences of different dtypes cannot share one threshold comparison: "
                         f"{sorted(map(str, dts))}")
    return dts.pop() if dts else np.dtype(np.float64)


def f1_curve(per_crop: Sequence[Tuple[np.ndarray, np.ndarray, int]],
             grid: Sequence[float] = rule_v3.F1_CONF_GRID) -> Dict[str, np.ndarray]:
    """F1 at every confidence of ``grid`` under the s8.3 matching, pooled over the crops.

    per_crop: ``scene_match`` triples of D's held-out validation crops. The greedy matching handles
    detections in descending confidence, so the matching of the detections with conf >= c is the prefix
    of one matching: TP(c), FP(c) count those detections, FN(c) = n_gt - TP(c),
    F1 = 2 TP / (2 TP + FP + FN). conf >= c is compared in the confidences' floating dtype (the grid is
    cast to it, as ``conf_at_least``); crops with confidences of different floating dtypes are refused.
    "grid" returns the nominal float64 grid values."""
    dt = _pooled_conf_dtype(per_crop)
    conf, tp, n_gt = evaluate.pool_matches(list(per_crop))
    conf = conf.astype(dt)  # exact: every non-empty part already has dtype dt
    g = np.asarray(grid, dtype=np.float64).ravel()
    if n_gt <= 0:
        raise ValueError("c_F1 needs held-out crops with at least one object")
    ctp = np.r_[0, np.cumsum(tp.astype(np.int64))]
    k = np.searchsorted(-conf, -g.astype(dt), side="right")  # detections with conf >= c (conf descending)
    TP = ctp[k]
    FP = k - TP
    FN = n_gt - TP
    return {"grid": g, "tp": TP, "fp": FP, "fn": FN, "f1": 2.0 * TP / (2 * TP + FP + FN)}


def choose_c_f1(per_crop: Sequence[Tuple[np.ndarray, np.ndarray, int]],
                grid: Sequence[float] = rule_v3.F1_CONF_GRID) -> float:
    """s8.12 c_F1: the value of the grid {0.01, ..., 0.99} that maximises F1 under the matching of s8.3
    on D's held-out validation crops; ties go to the smallest value (F1 values are ratios of integers,
    so equal F1 values are equal floats)."""
    cur = f1_curve(per_crop, grid)
    best = cur["f1"].max()
    return float(cur["grid"][cur["f1"] == best].min())


# ================================================================== s14 C4


def choose_r_star_v3(max_recall_by_row: Mapping[str, float]) -> dict:
    """Contingent C4 (s14) for xView3: r* from {row: maximum pooled recall over the T scenes}.

    Only rows of ``R_STAR_SETTER_ROWS`` (2-6, 8-10, 5b, 6b) that are present set r*; rows 7, 4o and 9v
    (``rule_v3.R_STAR_NEVER_SETS``) never do, which the version 2.0 ``evaluate.choose_r_star`` alone
    does not ensure for 4o (its own list is ("7", "9v")), so they are removed here and the setter rows
    are passed to it explicitly. Keys must be rows of ``rule_v3.TABLE_ROWS`` (or "9v"); any other key
    raises, so a misspelt setter cannot drop out silently. Returns ``evaluate.choose_r_star``'s
    {"r_star", "not_reached"} plus "setter_rows" (used, in this order) and "ignored_rows" (present,
    not setting r*)."""
    known = set(rule_v3.TABLE_ROWS) | {"9v"}
    by_row = {str(k): v for k, v in max_recall_by_row.items()}
    if len(by_row) != len(max_recall_by_row):
        raise ValueError("a row is given twice (for example 2 and '2')")
    keys = list(by_row)
    bad = sorted(k for k in keys if k not in known)
    if bad:
        raise ValueError(f"unknown table rows {bad}; expected rows of rule_v3.TABLE_ROWS")
    never = {str(r) for r in rule_v3.R_STAR_NEVER_SETS}
    setters = [r for r in R_STAR_SETTER_ROWS if r in by_row and r not in never]
    if not setters:
        raise ValueError("no row that sets r* (rows 2-6, 8-10, 5b, 6b) was given")
    rec = {r: float(by_row[r]) for r in setters}
    out = dict(evaluate.choose_r_star(rec, setter_rows=setters))
    out["setter_rows"] = setters
    out["ignored_rows"] = [k for k in keys if k not in setters]
    return out
