"""Phase-1 quantities from the R1 caches (code round R1 of xview3_dev/PHASE1_PLAN.md, P1-03; rule version 4.0).

scripts/x_phase1.py (pass A, c2x, pass B, g1, verify --stage p1) reads the D rasters, the bathymetry, the
shoreline archive, the label file and the logs, writes the caches and the phase-1 records, and calls these
functions on what it has read. The code that decides the content of a cache (the computations of pass A
and pass B, the builders, the readers and the byte format) is sarscreen.xp1cache, the producing module of
every R1 cache (A7); its public names are re-exported here unchanged. This module only reads caches: a
change here (for example the verifier of a later round) does not make a cache stale.

This module opens no file of its own: the only file access is the read-only FolderReader that the
verifier receives as an explicit argument (explicit roots, no default, every path through
xrun.guard_path). There is no data-root default anywhere in this module.

Contents (P1-03 and the author answers A1, A2, A5, A6, A8, A9, A10, A14, A15 and A16 of 8 Dec 2026):

1. Cache names of the eight R1 scene caches (scripts/x_cachelist.SCENE_KINDS), expected_shapes and
   check_cache (dtype, shape, NaN and value constraints per kind); builders and readers: xp1cache.
2. C2-X statistics from cached arrays (ANALYSIS_RULE_v4.md section 3): criterion (i) pooled over every ship
   of D (C-X3 scenes included) as integer hits and total; criterion (ii) Cohen's kappa over the units of the
   scenes outside C-X3 with its 2 x 2 counts; the choice through xmask.c2x_select with the logged
   v2_admissible passed explicitly.
3. G0-X item 7 (A1, A5): recompute-and-compare for a decided scene, the label-free completion of a
   scene whose item 7 is pending; the item 8, item 9, label-total and official-land comparisons of pass A
   and pass B, and the log-only strip check (A13).
4. Item 8 completion (A10): the records of V1, V2 and V3 and the AK and no-sea unit counts of the chosen
   variant, over units only.
5. The D-only unit table from the caches and item 15 over all units of D with the primary groups (A15).
6. The G1 record (rule section 12): the row-9 form gates; forms (i) marginal and (ii) CFAR_DB are
   descriptive only.
7. The verification core of verify --stage p1 and its assembly check (critique m14), the inputs check
   of the derived records and the stale-reason chain of A7; the verification core of verify --stage
   learning (answer C1): the crop store and detector caches of round R2a (verify_learning) and the S-CLS
   caches of round R2b (verify_scls).

Every comparison that decides a stop compares floats exactly. The recomputation runs the same code on the
same inputs (the rasters, the headers and the label file, whose SHA-256 values are re-checked), so equal
inputs give bit-identical floats, and a float that went through the JSON logs comes back unchanged (Python
writes the shortest representation that round-trips). A tolerance would hide exactly the implementation
errors the stops of A5 exist to catch.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage

from . import rule_v3, rule_v4, seamask, xcalibrate, xcfar, xg0x, xlabels, xmask, xrun, xview3
from .xp1cache import (  # noqa: F401  (re-exported: the builders, readers and constants of the R1 caches)
    F_OFF_STATUSES, GROUP_B_STATUSES, LAYOUT, OFFICIAL_STATUSES, RULE_VERSION, SCORE_KEYS, STATISTICS, VARIANTS,
    Item7Recompute, _alignment_dict, _available, _blk, _cell, _cell_sum, _check_bmax, _check_bool, _check_id,
    _plain, bmax_cache, bmax_from_cache, cfar_cells_cache, cfar_result_from_cache, contours_from_cache,
    geometry_cache, geometry_from_cache, group_result_from_cache, groups_cache, item7_recompute, label_unit_index,
    labels_cache, labels_from_cache, landmask_cache, landmasks_from_cache, member_entry, official_cache,
    official_from_cache, validity_cache, validity_from_cache)
from .xtypes import DOnlyUnitTable, SceneGeometry, SceneLabels, SceneRecord, ValidityGrid


#: the R1 scene caches and quicklook layers (equal to scripts/x_cachelist.py; a test checks it)
SCENE_KINDS: Tuple[str, ...] = ("geometry", "validity", "landmask", "official", "groups", "cfar_cells", "bmax",
                                "labels")
QUICKLOOK_LAYERS: Tuple[str, ...] = ("L_V1", "L_V2", "L_V3", "N", "official")
#: screens and groupings of the assembly check (P1-03 verify --stage p1)
ASSEMBLY_SCREENS: Tuple[str, ...] = ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB", "SEA", "ORACLE")
ASSEMBLY_GROUPINGS: Tuple[str, ...] = ("primary", "rule_a", "contour")
ABLATION_CELLS: Tuple[int, ...] = (400, 160)  # rule section 11: the cell-size ablation inputs
STRIP_CHECK_MAX_DIFF = 1e-4  # A13: a larger difference is reported as a possible implementation error


_MISSING = object()


class Disagreement(ValueError):
    """A recomputed quantity differs from its record: an integrity stop of A5 (exit 4, held for the author).
    ``differences`` lists {"category", "field", "logged", "now"}."""

    def __init__(self, message: str, differences: Sequence[Mapping[str, object]]):
        super().__init__(message)
        self.differences = [dict(d) for d in differences]


def _diff(category: str, field: str, logged, now) -> dict:
    return {"category": category, "field": field, "logged": logged, "now": now}


# ------------------------------------------------------------------ 1. cache names


def scene_cache_name(scene_id: str, kind: str) -> str:
    """Project-relative name of a scene cache: cache/xview3/<scene_id>/<kind>.npz."""
    if kind not in SCENE_KINDS:
        raise ValueError(f"unknown scene cache kind {kind!r}; R1 has {SCENE_KINDS}")
    return f"{xrun.CACHE_ROOT_REL}/{_check_id(scene_id)}/{kind}.npz"


def quicklook_name(scene_id: str, layer: str) -> str:
    """Project-relative name of a quicklook: cache/xview3_quicklooks/<scene_id>_<layer>.png (A8)."""
    if layer not in QUICKLOOK_LAYERS:
        raise ValueError(f"unknown quicklook layer {layer!r}; A8 has {QUICKLOOK_LAYERS}")
    return f"{xrun.QUICKLOOK_ROOT_REL}/{_check_id(scene_id)}_{layer}.png"


def d_sets(d_order: Sequence[str]) -> Dict[str, List[str]]:
    """{"D", "D1", "D2"} of rule section 1 from the D order alone: D1 = the first 10 scenes, D2 = the rest
    (equal to the D part of x_draw.final_sets)."""
    d = [_check_id(s) for s in d_order]
    if len(d) != rule_v3.D_SIZE or len(set(d)) != len(d):
        raise ValueError(f"D must list {rule_v3.D_SIZE} distinct scenes in D order")
    return {"D": d, "D1": d[:rule_v3.D1_SIZE], "D2": d[rule_v3.D1_SIZE:]}


# ------------------------------------------------------------------ 1. cache layouts


def _spec(kind: str, geom: SceneGeometry, meta: Mapping[str, object]) -> Dict[str, Tuple[str, Tuple[int, ...], bool]]:
    """{array name: (dtype, shape, NaN allowed)} of a cache of ``kind`` (some names follow its metadata)."""
    blk, cell = _blk(geom), _cell(geom)
    if kind == "geometry":
        return {"size": ("int64", (2,), False), "grid": ("int64", (6,), False), "cell_block": ("int64", (2,), False),
                "geotransform": ("float64", (6,), False), "epsg": ("int64", (1,), False),
                "footprint": ("float64", (4,), False)}
    if kind == "validity":
        return {"valid_count": ("int32", blk, False), "N": ("bool", blk, False), "unit_mask": ("bool", cell, False),
                "rblock_raw": ("int32", cell, False)}
    if kind == "landmask":
        variants = list(meta["variants"])
        if not variants or any(v not in VARIANTS for v in variants):
            raise ValueError(f"landmask variants {variants} are not a subset of {VARIANTS}")
        return {f"L_{v}": ("bool", blk, False) for v in variants}
    if kind == "official":
        status = meta["status"]
        if status not in OFFICIAL_STATUSES:
            raise ValueError(f"official status {status!r} is not one of {OFFICIAL_STATUSES}")
        member = meta["member"]
        out = {"contour_rc": ("float64", (int(member["n_vertices"]), 2), False),
               "contour_lengths": ("int64", (int(member["n_contours"]),), False)}
        if status != "unavailable":
            out["official"] = ("bool", blk, False)
        return out
    if kind == "groups":
        gb, fo = meta["group_b_status"], meta["f_off_status"]
        if gb not in GROUP_B_STATUSES or fo not in F_OFF_STATUSES:
            raise ValueError(f"group_b_status {gb!r} or f_off_status {fo!r} unknown")
        out = {"group": ("int8", cell, False), "group_a": ("int8", cell, False),
               "group_contour": ("int8", cell, False), "f_land": ("float64", cell, False)}
        if gb != "unavailable":
            out["group_b"] = ("int8", cell, False)
        if fo == "computed":
            out["f_off"] = ("float64", cell, False)
        return out
    if kind == "cfar_cells":
        out = {"n_sea": ("int64", cell, False), "n_vis": ("int64", cell, False), "ak": ("bool", cell, False),
               "no_sea": ("bool", cell, False), "visible": ("bool", blk, False)}
        out.update({f"score_{k}": ("float64", cell, False) for k in SCORE_KEYS})
        return out
    if kind == "bmax":
        return {f"bmax_{k}": ("float32", blk, False) for k in STATISTICS}
    if kind == "labels":
        n = int(meta["n_rows"])
        out = {"scene_id": ("str", (1,), False), "file_row": ("int64", (n,), False), "row": ("int64", (n,), False),
               "col": ("int64", (n,), False), "confidence": ("int8", (n,), False), "is_vessel": ("int8", (n,), False),
               "manual": ("bool", (n,), False), "distance_km": ("float64", (n,), True), "lat": ("float64", (n,), True),
               "lon": ("float64", (n,), True), "error": ("int8", (n,), False), "unit_index": ("int64", (n,), False),
               "cell_rc": ("int64", (n, 2), False)}
        out.update({f"set_{k}": ("bool", (n,), False) for k in xlabels.SET_KEYS})
        out.update({f"count_{k}": ("int32", cell, False) for k in xlabels.COUNT_KEYS})
        return out
    raise ValueError(f"unknown scene cache kind {kind!r}")


def expected_shapes(kind: str, geom: SceneGeometry, meta: Mapping[str, object]) -> Dict[str, Tuple[int, ...]]:
    """{array name: shape} of a cache of ``kind`` (the ``expect_shapes`` of xrun.read_cache_npz). Block arrays
    are (Hp/16, Wp/16), cell arrays (R, C); the landmask variants, the official marker, the group_b and f_off
    markers and the number of label rows and contour vertices come from the metadata."""
    return {k: v[1] for k, v in _spec(kind, geom, meta).items()}


def _array_problems(arrays: Mapping[str, np.ndarray], spec) -> List[str]:
    out = []
    names, want = set(arrays), set(spec)
    out += [f"array {k!r} missing" for k in sorted(want - names)]
    out += [f"unexpected array {k!r}" for k in sorted(names - want)]
    for k in sorted(want & names):
        a = np.asarray(arrays[k])
        dt, shape, nan_ok = spec[k]
        if dt == "str":
            if a.dtype.kind != "U":
                out.append(f"array {k!r} has dtype {a.dtype}, expected a string array")
        elif a.dtype != np.dtype(dt):
            out.append(f"array {k!r} has dtype {a.dtype}, expected {dt}")
        if tuple(a.shape) != tuple(shape):
            out.append(f"array {k!r} has shape {tuple(a.shape)}, expected {tuple(shape)}")
        if a.dtype.kind == "f" and not nan_ok and np.isnan(a).any():
            out.append(f"array {k!r} holds NaN")
    return out


def check_cache(kind: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                geom: SceneGeometry) -> List[str]:
    """Problems of one cache (empty list = consistent): the metadata names this kind, this scene, this layout
    and rule version 4.0; exactly the arrays of the layout with their dtype and shape, no NaN where none is
    allowed; then the value constraints of the kind (for example N = valid_count < 128, n_vis <= n_sea, the
    S-CFAR scores +inf exactly at AK cells and -inf exactly at no-sea cells, group codes 0 or 1, f_land in
    [0, 1], label unit indices inside the units of the scene, per-set counts equal to the rows). A "provenance"
    key in the metadata (added by xrun.write_cache_npz) is ignored here; the verifier compares it."""
    if kind not in SCENE_KINDS:
        raise ValueError(f"unknown scene cache kind {kind!r}")
    if not isinstance(meta, Mapping):
        return ["metadata is not a mapping"]
    problems = []
    for key, want in (("cache_kind", kind), ("layout", LAYOUT), ("scene_id", geom.scene_id),
                      ("rule_version", RULE_VERSION)):
        if meta.get(key) != want:
            problems.append(f"metadata {key} is {meta.get(key)!r}, expected {want!r}")
    try:
        spec = _spec(kind, geom, meta)
    except (KeyError, TypeError, ValueError) as e:
        return problems + [f"metadata incomplete for the layout: {type(e).__name__}: {e}"]
    problems += _array_problems(arrays, spec)
    if problems:
        return problems
    a = {k: np.asarray(v) for k, v in arrays.items()}
    try:
        problems += _VALUE_CHECKS[kind](a, meta, geom)
    except Exception as e:  # a value check that cannot run is a problem of the cache, never a pass
        problems.append(f"value check failed: {type(e).__name__}: {e}")
    return problems


def _eq(name: str, got: np.ndarray, want: np.ndarray) -> List[str]:
    return [] if np.array_equal(got, want) else [f"array {name!r} differs from its recomputation"]


# ---- geometry


def _check_geometry(a, meta, geom) -> List[str]:
    out = []
    g2 = geometry_from_cache(a, meta)
    if g2 != geom:
        out.append("the cached geometry differs from the scene geometry")
    ref, ref_meta = geometry_cache(geom)
    for k in ref:
        out += _eq(k, a[k], ref[k])
    for k in ("split", "region", "n_cells"):
        if meta.get(k) != ref_meta[k]:
            out.append(f"metadata {k} is {meta.get(k)!r}, expected {ref_meta[k]!r}")
    return out


# ---- validity


def _check_validity(a, meta, geom) -> List[str]:
    out = []
    vc = a["valid_count"]
    if vc.min() < 0 or vc.max() > 256:
        out.append("valid_count outside 0..256")
    out += _eq("N", a["N"], xview3.nodata_blocks(vc))
    out += _eq("unit_mask", a["unit_mask"], xview3.unit_mask(a["N"], geom))
    out += _eq("rblock_raw", a["rblock_raw"], xview3.resampling_blocks(geom).astype(np.int32))
    if meta.get("n_units") != int(a["unit_mask"].sum()):
        out.append("metadata n_units differs from the unit mask")
    return out


# ---- landmask


def _check_landmask(a, meta, geom) -> List[str]:
    out = []
    c1 = meta.get("c1")
    if type(c1) is not bool:
        return ["metadata c1 is not a bool"]
    if list(meta["variants"]) != list(_available(c1)):
        out.append(f"variants {meta['variants']} are not the available variants {list(_available(c1))}")
    recs = meta.get("item8_masks")
    if not isinstance(recs, Mapping) or set(recs) != set(meta["variants"]):
        return out + ["metadata item8_masks does not hold one record per variant"]
    for v in meta["variants"]:
        r = recs[v]
        if r.get("variant") != v or r.get("c1") is not c1:
            out.append(f"the item 8 record of {v} names another variant or C1 state")
        if r.get("n_land") != int(a[f"L_{v}"].sum()):
            out.append(f"L_{v} holds {int(a[f'L_{v}'].sum())} land blocks; its item 8 record says {r.get('n_land')}")
        if r.get("n_partial") is None:
            out.append(f"the item 8 record of {v} lacks n_partial")
    return out


# ---- official land, contours and item 7


def official_unavailable_of(official_metas: Mapping[str, Mapping[str, object]],
                            d_order: Sequence[str]) -> Tuple[str, ...]:
    """Scenes of D (D order) whose official.npz carries the "unavailable" marker (no official quicklook
    layer; x_cachelist.required_caches(official_unavailable=...))."""
    out = []
    for s in d_order:
        if s not in official_metas:
            raise ValueError(f"no official cache metadata for scene {s}")
        if official_metas[s].get("status") == "unavailable":
            out.append(s)
    return tuple(out)


def _check_official(a, meta, geom) -> List[str]:
    out = []
    status, cx3, reason = meta.get("status"), meta.get("cx3"), meta.get("cx3_reason")
    if type(cx3) is not bool:
        return ["metadata cx3 is not a bool"]
    if status == "used" and (cx3 or reason is not None):
        out.append("official land marked used on a C-X3 scene")
    if status == "not_used_cx3" and not (cx3 and reason in ("misaligned", "extent")):
        out.append("official land marked not used (C-X3) without the reason misaligned or extent")
    if status == "unavailable" and not (cx3 and reason in ("missing", "crs", "extent")):
        out.append("official land marked unavailable without the C-X3 reason missing, crs or extent")
    m = meta.get("member") or {}
    if m.get("present") is not True or m.get("scene") != geom.scene_id:
        out.append("the member record is not a present member of this scene")
    try:
        parts = contours_from_cache(a)
        if member_entry(geom.scene_id, True, parts, geom) != m:
            out.append("the member record differs from the cached vertices")
    except ValueError as e:
        out.append(str(e))
    al = meta.get("alignment")
    if al is not None:
        if reason == "misaligned" and al.get("misaligned") is not True:
            out.append("C-X3 misaligned but the alignment record is aligned")
        if not cx3 and al.get("misaligned") is not False:
            out.append("rule B scene whose alignment record is misaligned")
    elif not cx3 or reason == "misaligned":
        out.append("the alignment record is missing")
    return out


# ---- groups


def _codes_ok(x: np.ndarray) -> bool:
    return bool(np.isin(x, (rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL)).all())


def _check_groups(a, meta, geom) -> List[str]:
    out = []
    cx3 = meta.get("cx3")
    if type(cx3) is not bool or meta.get("variant") not in VARIANTS:
        return ["metadata cx3 or variant is invalid"]
    for k in ("group", "group_a", "group_contour", "group_b"):
        if k in a and not _codes_ok(a[k]):
            out.append(f"{k} holds codes other than open sea (0) and coastal (1)")
    for k in ("f_land", "f_off"):
        if k in a and (not np.isfinite(a[k]).all() or a[k].min() < 0.0 or a[k].max() > 1.0):
            out.append(f"{k} outside [0, 1]")
    if out:
        return out
    out += _eq("group_a", a["group_a"], xmask.groups_rule_a(a["f_land"]))
    want = ("rule_b", "primary", "computed") if not cx3 else ("cx3_contour", None, "unavailable_cx3")
    if meta.get("source") != want[0] or meta.get("f_off_status") != want[2]:
        out.append("source or f_off marker does not follow the C-X3 flag")
    if not cx3:
        if meta.get("group_b_status") != "primary":
            out.append("a scene outside C-X3 must have primary rule-B groups")
        out += _eq("group", a["group"], a["group_b"])
    else:
        if meta.get("group_b_status") == "primary":
            out.append("a C-X3 scene has no primary rule-B groups")
        out += _eq("group", a["group"], a["group_contour"])
    return out


# ---- cfar_cells and bmax


def _check_cfar_cells(a, meta, geom) -> List[str]:
    out = []
    if meta.get("variant") not in VARIANTS or meta.get("cell_px") != geom.unit:
        out.append("metadata variant or cell_px is invalid")
    n_sea, n_vis = a["n_sea"], a["n_vis"]
    if n_sea.min() < 0 or n_vis.min() < 0 or (n_vis > n_sea).any():
        out.append("counts must satisfy 0 <= n_vis <= n_sea")
    if n_sea.max() > (geom.unit // geom.block) ** 2:
        out.append("n_sea exceeds the blocks of a core")
    out += _eq("n_vis", n_vis, _cell_sum(a["visible"], geom))
    out += _eq("no_sea", a["no_sea"], n_sea == 0)
    out += _eq("ak", a["ak"], seamask.always_keep(n_sea, n_vis))
    if (a["ak"] & a["no_sea"]).any():
        out.append("a cell is both AK and no-sea")
    for k in SCORE_KEYS:
        s = a[f"score_{k}"]
        if not np.array_equal(np.isposinf(s), a["ak"]):
            out.append(f"score_{k} is not +inf exactly at the AK cells")
        if not np.array_equal(np.isneginf(s), a["no_sea"]):
            out.append(f"score_{k} is not -inf exactly at the no-sea cells")
    return out


# ---- labels


def _check_labels(a, meta, geom) -> List[str]:
    out = []
    n = int(meta["n_rows"])
    if str(a["scene_id"][0]) != geom.scene_id:
        out.append("the label rows belong to another scene")
    err, r, c, ui, rc = a["error"], a["row"], a["col"], a["unit_index"], a["cell_rc"]
    if not np.isin(err, (0, 1, 2, 3, 4)).all():
        return out + ["label error codes outside 0..4"]
    if meta.get("n_errors") != int(np.count_nonzero(err)):
        out.append("metadata n_errors differs from the rows")
    n_units = meta.get("n_units")
    if not isinstance(n_units, int) or n_units < 0:
        return out + ["metadata n_units is not a count"]
    inside = np.isin(err, (0, 3, 4))
    want_rc = np.where(inside[:, None], np.column_stack((r // geom.unit, c // geom.unit)), -1)
    if not np.array_equal(rc, want_rc):
        out.append("cell_rc is not (row // 800, col // 800) for the positioned rows and -1 otherwise")
    if inside.any() and (r[inside].min() < 0 or c[inside].min() < 0 or r[inside].max() >= geom.H
                         or c[inside].max() >= geom.W):
        out.append("a positioned label row lies outside the raster")
    ok = err == 0
    if not np.array_equal(ui >= 0, ok):
        out.append("unit_index must be set exactly for the rows without label error")
    if (ui >= n_units).any():
        out.append("unit_index outside the units of the scene")
    if ok.any():
        lin = rc[ok, 0] * geom.C + rc[ok, 1]
        pairs = np.unique(np.column_stack((lin, ui[ok])), axis=0)
        if np.unique(pairs[:, 0]).size != pairs.shape[0] or np.unique(pairs[:, 1]).size != pairs.shape[0] \
                or not np.all(np.diff(pairs[:, 1]) > 0):
            out.append("unit_index does not follow the row-major order of the cells")
    for k in xlabels.SET_KEYS:
        if (a[f"set_{k}"] & ~ok).any():
            out.append(f"a label-error row is in set {k}")
    ship = a["set_ship"]
    if (ship & ~a["set_object"]).any() or (ship & ~a["set_ship_low"]).any() or (a["set_manual"] & ~ship).any():
        out.append("the sets do not nest (ship within object and ship_low, manual within ship)")
    lin_all = np.where(inside, rc[:, 0] * geom.C + rc[:, 1], 0)
    members = {k: a[f"set_{k}"] for k in rule_v3.SHIP_SETS}
    members["any"] = ok
    for k, m in members.items():
        cnt = np.bincount(lin_all[m], minlength=geom.R * geom.C).reshape(geom.R, geom.C)
        if not np.array_equal(cnt, a[f"count_{k}"]):
            out.append(f"count_{k} differs from the rows of the set")
    tot = meta.get("set_totals") or {}
    if any(tot.get(k) != int(a[f"set_{k}"].sum()) for k in xlabels.SET_KEYS):
        out.append("metadata set_totals differ from the rows")
    if n != err.size:
        out.append("metadata n_rows differs from the rows")
    return out


_VALUE_CHECKS = {"geometry": _check_geometry, "validity": _check_validity, "landmask": _check_landmask,
                 "official": _check_official, "groups": _check_groups, "cfar_cells": _check_cfar_cells,
                 "bmax": _check_bmax, "labels": _check_labels}


# ------------------------------------------------------------------ 2. C2-X from cached arrays


class C2XScene(NamedTuple):
    """One D scene as C2-X needs it: L of every available variant, the unit mask, the official land blocks
    (None under the "unavailable" marker), the C-X3 flag of item 7 and the positions of the primary ships."""

    scene_id: str
    geom: SceneGeometry
    masks: Dict[str, np.ndarray]
    unit_mask: np.ndarray
    official: Optional[np.ndarray]
    cx3: bool
    ship_rows: np.ndarray
    ship_cols: np.ndarray


def c2x_scene_from_caches(caches: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]], *,
                          item7_cx3: Optional[Tuple[bool, Optional[str]]] = None) -> C2XScene:
    """C2XScene from the pass-A caches (geometry, validity, landmask, official, labels; set "ship", label
    errors excluded). item7_cx3: (cx3, reason) of item 7 (``cx3_of``); when given it must equal the official
    cache's, else Disagreement."""
    geom = geometry_from_cache(*caches["geometry"])
    va, _vm = caches["validity"]
    oa, om = caches["official"]
    if item7_cx3 is not None and (bool(item7_cx3[0]), item7_cx3[1]) != (bool(om["cx3"]), om["cx3_reason"]):
        raise Disagreement(f"scene {geom.scene_id}: C-X3 of item 7 differs from the official cache",
                           [_diff("item7", "cx3", list(item7_cx3), [om["cx3"], om["cx3_reason"]])])
    lab = labels_from_cache(*caches["labels"])
    rows, cols = xlabels.ship_positions(lab, "ship")
    return C2XScene(geom.scene_id, geom, landmasks_from_cache(*caches["landmask"]),
                    np.asarray(va["unit_mask"], dtype=bool), official_from_cache(oa), bool(om["cx3"]), rows, cols)


def ship_on_land_counts(L: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> Tuple[int, int]:
    """(hits, ships) of C2-X criterion (i) in one scene: ships whose centre (col + 0.5, row + 0.5) falls in a
    block of L eroded by a 5 x 5 square (scipy.ndimage default border, as seamask.ship_on_land_share). A
    position outside the padded scene raises ValueError."""
    L = np.asarray(L, dtype=bool)
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    if L.ndim != 2 or rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError("L must be 2-D and rows, cols equal 1-D arrays")
    if rows.size == 0:
        return 0, 0
    H, W = L.shape[0] * rule_v3.BLOCK_PX, L.shape[1] * rule_v3.BLOCK_PX
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= H or cols.max() >= W:
        raise ValueError("a ship position lies outside the padded scene")
    size = rule_v3.SHIP_ON_LAND_ERODE_SIZE
    Le = ndimage.binary_erosion(L, structure=np.ones((size, size), dtype=bool))
    return int(Le[rows // rule_v3.BLOCK_PX, cols // rule_v3.BLOCK_PX].sum()), int(rows.size)


def c2x_criterion_i(scenes: Sequence[C2XScene], variant: str) -> dict:
    """Criterion (i): ships of D in L eroded 5 x 5, pooled over every ship of every scene, C-X3 scenes
    included: {"hits", "total", "share" (0.0 without ships), "per_scene" {id: [hits, ships]}}."""
    hits = total = 0
    per = {}
    for s in scenes:
        h, n = ship_on_land_counts(s.masks[variant], s.ship_rows, s.ship_cols)
        per[s.scene_id] = [h, n]
        hits += h
        total += n
    return {"hits": hits, "total": total, "share": hits / total if total else 0.0, "per_scene": per}


def c2x_criterion_ii(scenes: Sequence[C2XScene], variant: str) -> dict:
    """Criterion (ii): Cohen's kappa between "f_land,u >= 0.01" (L of the variant) and "the core holds an
    official land block" over the units of the scenes outside C-X3: {"kappa" (0.0 when undefined, AMD2 G4),
    "kappa_raw" (None when undefined), "undefined", "counts" {"n11" both, "n10" land mask only, "n01" official
    only, "n00" neither}, "n_units", "scenes", "excluded_cx3"}."""
    fl, fo, used, skipped = [], [], [], []
    for s in scenes:
        if s.cx3:
            skipped.append(s.scene_id)
            continue
        if s.official is None:
            raise ValueError(f"scene {s.scene_id} is outside C-X3 but has no official land blocks")
        um = np.asarray(s.unit_mask, dtype=bool)
        fl.append(xmask.land_fraction(s.masks[variant], s.geom)[um])
        fo.append(xmask.official_land_fraction(s.official, s.geom)[um])
        used.append(s.scene_id)
    f_land = np.concatenate(fl) if fl else np.zeros(0)
    f_off = np.concatenate(fo) if fo else np.zeros(0)
    a = f_land >= rule_v3.C2X_LAND_INDICATOR_FRACTION
    b = f_off > 0.0
    raw = seamask.cohen_kappa(a, b)
    undefined = not math.isfinite(raw)
    return {"kappa": xmask.c2x_kappa(f_land, f_off), "kappa_raw": None if undefined else float(raw),
            "undefined": undefined,
            "counts": {"n11": int((a & b).sum()), "n10": int((a & ~b).sum()), "n01": int((~a & b).sum()),
                       "n00": int((~a & ~b).sum())},
            "n_units": int(a.size), "scenes": used, "excluded_cx3": skipped}


def c2x_statistics(scenes: Sequence[C2XScene], *, c1: bool) -> Dict[str, dict]:
    """Criteria (i) and (ii) for every available variant (V1, V2, V3; V1 and V3 under C1): {variant:
    {"available": True, "ship_on_land", "kappa", "kappa_raw", "undefined", "hits", "total", "per_scene",
    "counts", "n_units", "scenes", "excluded_cx3"}}. Every scene must hold a mask of exactly the available
    variants."""
    _check_bool(c1, "c1")
    want = _available(c1)
    ids = [s.scene_id for s in scenes]
    if len(set(ids)) != len(ids):
        raise ValueError("a scene appears twice")
    for s in scenes:
        if set(s.masks) != set(want):
            raise ValueError(f"scene {s.scene_id}: masks {sorted(s.masks)}, C2-X needs exactly {list(want)}")
    out = {}
    for v in want:
        i, ii = c2x_criterion_i(scenes, v), c2x_criterion_ii(scenes, v)
        out[v] = {"available": True, "ship_on_land": i["share"], "kappa": ii["kappa"], "kappa_raw": ii["kappa_raw"],
                  "undefined": ii["undefined"], "hits": i["hits"], "total": i["total"], "per_scene": i["per_scene"],
                  "counts": ii["counts"], "n_units": ii["n_units"], "scenes": ii["scenes"],
                  "excluded_cx3": ii["excluded_cx3"]}
    return out


def v2_admissible_of(s_vh_record: Mapping[str, object]) -> bool:
    """The logged bool "v2_admissible" of the s_VH record of C2-X (x_g0x S_VH_KEY; rule section 3 [A3]),
    read, not recomputed. The record must be complete and self-consistent (integer n_45 <= n_valid, n_valid
    > 0, s_VH = n_45 / n_valid, v2_admissible = not 20 n_45 > n_valid), else ValueError (a stop)."""
    if not isinstance(s_vh_record, Mapping):
        raise ValueError("the s_VH record is missing")
    for k in ("n_45", "n_valid", "s_VH", "v2_admissible"):
        if k not in s_vh_record:
            raise ValueError(f"the s_VH record lacks {k}")
    n45, nv, s, adm = (s_vh_record[k] for k in ("n_45", "n_valid", "s_VH", "v2_admissible"))
    for name, x in (("n_45", n45), ("n_valid", nv)):
        if type(x) is not int or x < 0:
            raise ValueError(f"the s_VH record's {name} is not a count")
    if nv == 0 or n45 > nv:
        raise ValueError("the s_VH record needs 0 <= n_45 <= n_valid and n_valid > 0")
    if type(adm) is not bool:
        raise ValueError("the s_VH record's v2_admissible is not a bool")
    num, den = rule_v4.C2X_VH_CLIP0
    if adm != (not den * n45 > num * nv):
        raise ValueError("the s_VH record's v2_admissible contradicts its n_45 and n_valid")
    if isinstance(s, bool) or not isinstance(s, (int, float)) or float(s) != n45 / nv:
        raise ValueError("the s_VH record's s_VH is not n_45 / n_valid")
    return adm


def c2x_decide(stats: Mapping[str, Mapping[str, object]], *, v2_admissible: Optional[bool], c1: bool) -> dict:
    """The C2-X choice through xmask.c2x_select with v2_admissible passed explicitly (no default): the logged
    bool of the s_VH record when c1 is False (anything but a bool raises), None under C1 (s_VH is not
    computed). Returns the record body {"variant", "reason", "c1", "v2_admissible", "admissible", "criteria",
    "max_ship_on_land", "kappa_tie", "rule_version"}."""
    _check_bool(c1, "c1")
    if c1:
        if v2_admissible is not None:
            raise ValueError("under contingent C1 s_VH is not computed: v2_admissible must be None")
        if stats.get("V2", {}).get("available"):
            raise ValueError("V2 is unavailable under contingent C1")
    elif type(v2_admissible) is not bool:
        raise TypeError("v2_admissible must be the bool of the logged s_VH record")
    variant, reason = xmask.c2x_select(stats, c1=c1, v2_admissible=v2_admissible)
    avail = [v for v in VARIANTS if stats.get(v, {}).get("available")]
    admissible = [v for v in avail if float(stats[v]["ship_on_land"]) <= rule_v3.SHIP_ON_LAND_MAX_SHARE
                  and not (v == "V2" and v2_admissible is False)]
    return {"variant": variant, "reason": reason, "c1": c1, "v2_admissible": v2_admissible,
            "admissible": admissible, "criteria": _plain({v: stats[v] for v in avail}),
            "max_ship_on_land": rule_v3.SHIP_ON_LAND_MAX_SHARE, "kappa_tie": rule_v3.KAPPA_TIE,
            "rule_version": RULE_VERSION}


# ------------------------------------------------------------------ 3. item 7, comparisons of pass A and pass B


def g0x_item(scene_record: Optional[Mapping[str, object]], item: int, check: str = "") -> Optional[dict]:
    """The result dict of one G0-X item in a scene record of the g0x log section ("results"), or None."""
    if scene_record is None:
        return None
    res = [r for r in scene_record.get("results", []) if r.get("item") == item and r.get("check", "") == check]
    if len(res) > 1:
        raise ValueError(f"the scene record holds item {item} more than once")
    return dict(res[0]) if res else None


def item7_state(logged: Optional[Mapping[str, object]]) -> str:
    """"missing" (no item 7), "stop", "pending" (usable raster, alignment not yet tested: the A1 kind),
    "pending_other" (another pending, for example an unreadable raster) or "decided"."""
    if logged is None:
        return "missing"
    if not isinstance(logged, Mapping) or logged.get("item") != 7:
        raise ValueError("not a G0-X item 7 record")
    cons, d = logged.get("consequence"), logged.get("details") or {}
    if cons in xg0x.STOP_CONSEQUENCES:
        return "stop"
    if cons == "pending":
        st = d.get("status")
        usable = isinstance(st, Mapping) and st.get("present") and st.get("same_crs") and st.get("covers")
        return "pending" if usable and "alignment" not in d else "pending_other"
    if (cons, logged.get("passed")) in (("none", True), ("C-X3", False)):
        return "decided"
    raise ValueError(f"unexpected item 7 record (passed {logged.get('passed')!r}, consequence {cons!r})")


_ITEM7_FIELDS = ("status", "bathy_epsg", "bathy_epsg_source", "cx3", "cx3_reason", "alignment")


def item7_compare(logged: Mapping[str, object], recomputed) -> List[dict]:
    """Differences between a decided item 7 of the g0x log and its recomputation (an Item7Recompute or a
    G0XResult): passed, consequence, the bathymetry status, EPSG code and source, the C-X3 flag and reason and
    every alignment number, compared exactly. The owi value counts are logged only (no rule depends on them)
    and are not compared. A record that is not decided raises ValueError."""
    if item7_state(logged) != "decided":
        raise ValueError("only a decided item 7 is recomputed and compared (a pending one is completed)")
    res = recomputed.result if isinstance(recomputed, Item7Recompute) else recomputed
    a, b = _plain(logged), _plain(res.to_dict())
    out = [_diff("item7", k, a.get(k), b.get(k)) for k in ("passed", "consequence") if a.get(k) != b.get(k)]
    da, db = a.get("details") or {}, b.get("details") or {}
    for k in _ITEM7_FIELDS:
        va, vb = da.get(k, _MISSING), db.get(k, _MISSING)
        if va != vb:
            out.append(_diff("item7", k, None if va is _MISSING else va, None if vb is _MISSING else vb))
    return out


def item7_completion(scene_id: str, logged: Mapping[str, object], rec7: Item7Recompute,
                     member: Mapping[str, object]) -> dict:
    """The A1 completion record of a scene whose item 7 is pending (usable raster, no contour list at G0-X
    time): the recomputed item 7 with the contours of the member, the C-X3 flag and reason, the alignment
    numbers and the member record. The g0x records stay untouched. The logged status, EPSG code and source
    must equal the recomputation, else Disagreement."""
    if item7_state(logged) != "pending":
        raise ValueError("only an item 7 pending for the contour alignment is completed (A1)")
    if not isinstance(member, Mapping) or member.get("present") is not True or member.get("scene") != scene_id:
        raise ValueError("the completion needs the present member record of this scene (A2)")
    res = _plain(rec7.result.to_dict())
    if item7_state(res) != "decided":
        raise ValueError("the recomputed item 7 is not decided")
    a, b = _plain(logged).get("details") or {}, res.get("details") or {}
    diffs = [_diff("item7", k, a.get(k), b.get(k)) for k in ("status", "bathy_epsg", "bathy_epsg_source")
             if a.get(k) != b.get(k)]
    if diffs:
        raise Disagreement(f"scene {scene_id}: the pending item 7 disagrees with its recomputation", diffs)
    return {"kind": "item7_completion", "scene": scene_id, "logged_consequence": "pending", "result": res,
            "cx3": bool(rec7.cx3), "cx3_reason": rec7.cx3_reason, "alignment": _alignment_dict(rec7.alignment),
            "status": _plain(rec7.status), "official_status": rec7.official_status, "member": dict(member),
            "rule_version": RULE_VERSION}


def cx3_of(logged: Optional[Mapping[str, object]], completion: Optional[Mapping[str, object]] = None
           ) -> Tuple[bool, Optional[str]]:
    """(cx3, reason) of a D scene: from a decided item 7, or from the A1 completion of a pending one."""
    state = item7_state(logged)
    if state == "decided":
        d = logged["details"]
        return bool(d["cx3"]), d.get("cx3_reason")
    if state == "pending" and completion is not None:
        return bool(completion["cx3"]), completion["cx3_reason"]
    raise ValueError(f"item 7 is {state}: the C-X3 status is not decided")


def item7_pending(logged_by_scene: Mapping[str, Optional[Mapping[str, object]]],
                  completions: Mapping[str, Mapping[str, object]]) -> List[str]:
    """Scenes (in the order given) whose item 7 is neither decided nor completed: c2x refuses while any is."""
    out = []
    for sid, rec in logged_by_scene.items():
        st = item7_state(rec)
        if not (st == "decided" or (st == "pending" and sid in completions)):
            out.append(sid)
    return out


_ITEM8_CATEGORY = {"bands": "value_counts", "n_valid": "value_counts", "counts": "value_counts",
                   "shares": "value_counts", "c1": "value_counts", "n_units": "validity", "n_cells": "grid",
                   "region": "region", "footprint": "footprint"}


def item8_recompute(value_counts: Mapping[str, object], geom: SceneGeometry, validity: ValidityGrid) -> dict:
    """The item 8 details as G0-X computed them (xg0x.item8_logged without masks, AK or no-sea), with the
    footprint and region of the geometry, as plain JSON values."""
    fp = xview3.scene_footprint(geom)
    return _plain(xg0x.item8_logged(value_counts, geom, validity, None, None, xview3.scene_region(fp), fp).details)


def item8_compare(logged: Mapping[str, object], now: Mapping[str, object]) -> List[dict]:
    """Differences between the logged item 8 details and ``item8_recompute``, each with its A5 category:
    "value_counts" (bands, counts, shares, n_valid, c1), "validity" (n_units), "grid" (n_cells = R x C),
    "region", "footprint", or "item8" for any other field."""
    if not isinstance(logged, Mapping):
        raise ValueError("no logged item 8 details")
    a, b = _plain(logged), _plain(now)
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, _MISSING), b.get(k, _MISSING)
        if va != vb:
            out.append(_diff(_ITEM8_CATEGORY.get(k, "item8"), k, None if va is _MISSING else va,
                             None if vb is _MISSING else vb))
    return out


def item9_compare(files_section: Optional[Mapping[str, object]], key: str, sha256_now: str) -> List[dict]:
    """Difference between the SHA-256 of a label file or shoreline archive and its latest item 9 record (g0x
    "files" / ``key``, for example "label/validation"): none when the latest record passed with that SHA-256."""
    recs = [r for r in ((files_section or {}).get(key) or []) if isinstance(r, Mapping) and r.get("item") == 9]
    if not recs:
        return [_diff("item9", key, None, sha256_now)]
    last = recs[-1]
    logged = (last.get("details") or {}).get("sha256")
    if last.get("passed") is not True:
        return [_diff("item9", f"{key} (the latest item 9 record did not pass)", logged, sha256_now)]
    return [] if logged == sha256_now else [_diff("item9", key, logged, sha256_now)]


def label_totals_of(labels_record: Mapping[str, object]) -> dict:
    """D label totals of the g0x labels record of the validation split: {"n_rows", "n_errors" (item 12),
    "n_ships" (item 14, set "ship"), "per_scene" {id: {"n_rows", "n_errors", "n_ships"}}}. A record that
    stops, or lacks item 12 or item 14, raises ValueError."""
    results = list((labels_record or {}).get("results") or [])
    if any(r.get("consequence") in xg0x.STOP_CONSEQUENCES for r in results):
        raise ValueError("the labels record stops")
    e12 = [r for r in results if r.get("item") == 12 and r.get("check", "") == ""]
    i14 = [r for r in results if r.get("item") == 14]
    if len(e12) != 1 or len(i14) != 1:
        raise ValueError("the labels record needs exactly one item 12 error count and one item 14")
    d12, d14 = e12[0]["details"], i14[0]["details"]
    per12, per14 = d12["per_scene"], d14["per_scene"]
    if set(per12) != set(per14):
        raise ValueError("items 12 and 14 cover different scenes")
    return {"n_rows": int(d12["total"]["n_rows"]), "n_errors": int(d12["total"]["n_errors"]),
            "n_ships": int(d14["n_ships"]),
            "per_scene": {s: {"n_rows": int(per12[s]["n_rows"]), "n_errors": int(per12[s]["n_errors"]),
                              "n_ships": int(per14[s]["n_ships"])} for s in sorted(per12)}}


def label_totals_compare(totals: Mapping[str, object], labels_by_scene: Mapping[str, SceneLabels]) -> List[dict]:
    """Differences between the labels record's totals (``label_totals_of``) and the label rows of pass A:
    "label_totals" for rows, errors or ships (in total and, when given, per scene), "label_errors" for every
    scene with a label error (P1-03 pass A step 10 and A5: D has none)."""
    now = {s: {"n_rows": int(lab.n), "n_errors": int(np.count_nonzero(lab.error)),
               "n_ships": int(np.asarray(lab.sets["ship"]).sum())} for s, lab in labels_by_scene.items()}
    out = []
    for k in ("n_rows", "n_errors", "n_ships"):
        tot = sum(v[k] for v in now.values())
        if totals.get(k) != tot:
            out.append(_diff("label_totals", k, totals.get(k), tot))
    per = totals.get("per_scene")
    if per is not None:
        for s in sorted(set(per) | set(now)):
            if per.get(s) != now.get(s):
                out.append(_diff("label_totals", f"per_scene/{s}", per.get(s), now.get(s)))
    for s in sorted(now):
        if now[s]["n_errors"]:
            out.append(_diff("label_errors", s, 0, now[s]["n_errors"]))
    return out


def official_compare(pass_a: Optional[np.ndarray], pass_b: Optional[np.ndarray]) -> List[dict]:
    """Difference between the official land of pass A (the cache) and of pass B (re-read): none when both are
    unavailable or both equal arrays (A5)."""
    if pass_a is None and pass_b is None:
        return []
    if pass_a is None or pass_b is None:
        return [_diff("official", "available", pass_a is not None, pass_b is not None)]
    a, b = np.asarray(pass_a, dtype=bool), np.asarray(pass_b, dtype=bool)
    if a.shape != b.shape:
        return [_diff("official", "shape", list(a.shape), list(b.shape))]
    n = int(np.count_nonzero(a != b))
    return [] if n == 0 else [_diff("official", "blocks", int(a.sum()), int(b.sum()))]


def strip_check(bmax_a: Mapping[str, np.ndarray], bmax_b: Mapping[str, np.ndarray], *,
                strip_rows: Tuple[int, int]) -> dict:
    """A13 (first D scene, log only): block maxima of two strip heights compared per statistic. Largest
    absolute difference over blocks finite in both, and blocks whose finite pattern or non-finite value
    differs. "possible_implementation_error" when the difference exceeds 1e-4 or a pattern differs."""
    if set(bmax_a) != set(bmax_b):
        raise ValueError("both strip runs need the same statistics")
    per, worst, bad = {}, 0.0, False
    for k in sorted(bmax_a):
        x = np.asarray(bmax_a[k], dtype=np.float64)
        y = np.asarray(bmax_b[k], dtype=np.float64)
        if x.shape != y.shape:
            raise ValueError(f"statistic {k}: shapes {x.shape} and {y.shape} differ")
        fx, fy = np.isfinite(x), np.isfinite(y)
        both = fx & fy
        same_nonfinite = (x == y) | (np.isnan(x) & np.isnan(y))
        mismatch = int(np.count_nonzero((fx != fy) | (~fx & ~fy & ~same_nonfinite)))
        mad = float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0
        per[k] = {"max_abs_diff": mad, "finite_mismatch": mismatch, "n_compared": int(both.sum())}
        worst = max(worst, mad)
        bad = bad or mismatch > 0
    return {"strip_rows": [int(s) for s in strip_rows], "statistics": per, "max_abs_diff": worst,
            "threshold": STRIP_CHECK_MAX_DIFF,
            "possible_implementation_error": bool(bad or worst > STRIP_CHECK_MAX_DIFF),
            "log_only": True}


# ------------------------------------------------------------------ quicklooks (A8)


def quicklook_planes(landmask: Tuple[Mapping[str, np.ndarray], Mapping[str, object]],
                     validity: Tuple[Mapping[str, np.ndarray], Mapping[str, object]],
                     official: Tuple[Mapping[str, np.ndarray], Mapping[str, object]]) -> Dict[str, np.ndarray]:
    """The masks-only quicklooks of one scene at block resolution, uint8 0 / 255: L of each cached variant, N
    and the official land (absent under the "unavailable" marker). No backscatter plane, no label (A8)."""
    la, lm = landmask
    planes = {f"L_{v}": la[f"L_{v}"] for v in lm["variants"]}
    planes["N"] = validity[0]["N"]
    if "official" in official[0]:
        planes["official"] = official[0]["official"]
    return {k: np.where(np.asarray(planes[k], dtype=bool), 255, 0).astype(np.uint8)
            for k in QUICKLOOK_LAYERS if k in planes}


def png_bytes(plane: np.ndarray) -> bytes:
    """PNG bytes of a 0 / 255 uint8 plane (cv2.imencode; equal planes give equal bytes)."""
    p = np.asarray(plane)
    if p.dtype != np.uint8 or p.ndim != 2 or not np.isin(p, (0, 255)).all():
        raise ValueError("a quicklook plane is a 2-D uint8 array of 0 and 255")
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(p))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def png_plane(data: bytes) -> np.ndarray:
    """The uint8 plane of quicklook PNG bytes (cv2.imdecode, unchanged)."""
    arr = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("not a single-channel 8-bit PNG")
    return arr


# ------------------------------------------------------------------ 4. item 8 completion (A10)


class _CachedMask:
    """A cached L with its logged item 8 record, in the shape xg0x.item8_masks reads."""

    def __init__(self, variant: str, c1: bool, record: Mapping[str, object], L: np.ndarray):
        self.variant, self.c1, self._record, self.L = variant, c1, dict(record), L

    def log_record(self) -> dict:
        return dict(self._record)


def item8_completion(scene_id: str, landmask: Tuple[Mapping[str, np.ndarray], Mapping[str, object]], chosen: str,
                     unit_mask: np.ndarray, ak: np.ndarray, no_sea: np.ndarray) -> dict:
    """The A10 completion of G0-X item 8 for one D scene, a separate key per scene in the phase1 section: the
    mask records of V1, V2 and V3 (xg0x.item8_masks over the cached masks, whose land-block counts must equal
    the cached L) and the AK and no-sea unit counts of the chosen variant, counted over units only."""
    arrays, meta = landmask
    c1 = meta["c1"]
    if chosen not in meta["variants"]:
        raise ValueError(f"the chosen variant {chosen!r} is not among the cached variants {meta['variants']}")
    masks = {}
    for v in meta["variants"]:
        if f"L_{v}" not in arrays:
            raise ValueError(f"the landmask cache lacks L_{v}")
        rec = meta["item8_masks"][v]
        L = np.asarray(arrays[f"L_{v}"], dtype=bool)
        if rec.get("n_land") != int(L.sum()):
            raise ValueError(f"L_{v} holds {int(L.sum())} land blocks; its item 8 record says {rec.get('n_land')}")
        masks[v] = _CachedMask(v, c1, rec, L)
    records = xg0x.item8_masks(masks, c1, split=rule_v3.D_SPLIT)
    um = np.asarray(unit_mask, dtype=bool)
    ak, no_sea = np.asarray(ak, dtype=bool), np.asarray(no_sea, dtype=bool)
    if ak.shape != um.shape or no_sea.shape != um.shape:
        raise ValueError("AK and no-sea flags must have the shape of the unit mask")
    return {"scene": scene_id, "variant": chosen, "counted_over": "units", "land_mask": _plain(records),
            "n_cells": int(um.size), "n_units": int(um.sum()), "n_ak_units": int((ak & um).sum()),
            "n_no_sea_units": int((no_sea & um).sum()), "rule_version": RULE_VERSION}


# ------------------------------------------------------------------ 5. the D-only unit table and item 15


def scene_record(caches: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]],
                 chosen: str) -> SceneRecord:
    """The SceneRecord of one D scene rebuilt from its eight caches with L of the chosen variant (masks stays
    empty: the unit table needs groups, CFAR flags and labels). The groups and cfar_cells caches must have been
    made with the chosen variant."""
    if chosen not in VARIANTS:
        raise ValueError(f"unknown variant {chosen!r}")
    for kind in ("groups", "cfar_cells"):
        if caches[kind][1].get("variant") != chosen:
            raise ValueError(f"{kind}.npz was made with {caches[kind][1].get('variant')!r}, not {chosen}")
    geom = geometry_from_cache(*caches["geometry"])
    val = validity_from_cache(caches["validity"][0])
    Ls = landmasks_from_cache(*caches["landmask"])
    if chosen not in Ls:
        raise ValueError(f"the landmask cache holds no {chosen}")
    st = caches["official"][1]["bathy_status"]
    ga, gm = caches["geometry"]
    return SceneRecord(geometry=geom, footprint=tuple(float(x) for x in ga["footprint"]), region=str(gm["region"]),
                       validity=val, bathy_present=st["present"], bathy_same_crs=st["same_crs"],
                       bathy_covers=st["covers"], masks={}, variant=chosen,
                       groups=group_result_from_cache(caches["groups"], caches["official"]),
                       cfar=cfar_result_from_cache(caches["cfar_cells"], caches["bmax"], Ls[chosen], val.N),
                       labels=labels_from_cache(*caches["labels"]))


def d_unit_table(caches_by_scene: Mapping[str, Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]]],
                 d_order: Sequence[str], chosen: str) -> DOnlyUnitTable:
    """xcalibrate.build_d_unit_table over the D scenes in D order, from their caches (regions from the
    geometry caches, C-X3 from the groups and official caches, which must agree)."""
    d = [_check_id(s) for s in d_order]
    if len(set(d)) != len(d):
        raise ValueError("D lists a scene more than once")
    per, regions, cx3 = {}, {}, {}
    for s in d:
        c = caches_by_scene[s]
        per[s] = xcalibrate.scene_unit_arrays(scene_record(c, chosen), {})
        regions[s] = str(c["geometry"][1]["region"])
        if c["groups"][1]["cx3"] != c["official"][1]["cx3"]:
            raise ValueError(f"scene {s}: groups.npz and official.npz disagree on C-X3")
        cx3[s] = bool(c["groups"][1]["cx3"])
    return xcalibrate.build_d_unit_table(d, per, regions, cx3)


def _flag_counts(mask: np.ndarray, t: DOnlyUnitTable) -> dict:
    return {"n_units": int(mask.sum()), "n_ak": int((t.ak & mask).sum()), "n_no_sea": int((t.no_sea & mask).sum())}


def item15_record(table: DOnlyUnitTable) -> dict:
    """G0-X item 15 over all units of D (xg0x.item15_no_sea_ships with n_u of the primary ship set, the no-sea
    flags, the primary groups, A15, and the region of each unit), the C-X3 list and count, and the AK and
    no-sea unit counts per primary group, scene and region (the D part of secondary 8)."""
    if not isinstance(table, DOnlyUnitTable):
        raise ValueError("item 15 of phase 1 runs on the D-only unit table")
    reg = np.asarray(table.region_of_scene, dtype=object)[table.scene].astype(str)
    r15 = xg0x.item15_no_sea_ships(table.no_sea, table.n_ships["ship"], table.group, reg)
    cx3 = [s for s, c in zip(table.scenes, np.asarray(table.cx3_of_scene, bool)) if c]
    counts = {"total": _flag_counts(np.ones(table.n_units, bool), table),
              "per_group": {name: _flag_counts(table.group == gid, table)
                            for gid, name in xcalibrate.GROUP_NAMES.items()},
              "per_scene": {s: _flag_counts(table.scene == k, table) for k, s in enumerate(table.scenes)},
              "per_region": {r: _flag_counts(reg == r, table) for r in sorted(set(reg.tolist()))}}
    return {"item15": _plain(r15.to_dict()), "grouping": "primary", "ship_set": "ship", "n_units": table.n_units,
            "cx3_scenes": cx3, "n_cx3": len(cx3), "ak_no_sea": counts, "rule_version": RULE_VERSION}


# ------------------------------------------------------------------ 6. gate G1


def _g1_form(units, pol: Mapping[str, object], screen: str) -> dict:
    ship = units.n_ships >= 1
    nosea = np.isneginf(units.score)
    groups = {}
    for _gid, name in xcalibrate.GROUP_NAMES.items():
        g = pol[name]
        smr = g["smr"]
        groups[name] = {"threshold": float(g["threshold"]), "smr": float(smr) if math.isfinite(smr) else None,
                        "n_scorable_ship_bearing": int(g["n_scorable_ship_bearing"]), "n_units": int(g["n_units"]),
                        "kept_fraction": g["kept_fraction"], "n_ak": int(g["n_ak"]),
                        "n_minus_inf": int(g["n_minus_inf"])}
    return {"screen": screen, "groupwise": bool(pol["groupwise"]), "kept": int(pol["kept"]),
            "n_units": int(pol["n_units"]), "kept_fraction": pol["kept_fraction"],
            "kept_fraction_exact": f"{int(pol['kept'])}/{int(pol['n_units'])}", "pass": bool(pol["pass"]),
            "n_ak": int(pol["n_ak"]), "n_ak_ship_bearing": int((units.ak & ship).sum()),
            "n_no_sea_ship_bearing": int((nosea & ship).sum()), "groups": groups}


def g1_record(table: DOnlyUnitTable) -> dict:
    """The G1 record (rule section 12) on all units of D: the row-9 form (CFAR, groupwise over the primary
    groups, A15) gates, kept <= 60% of all units of D in exact arithmetic; forms (i) marginal and (ii) CFAR_DB
    (groupwise) are descriptive and never change the verdict. Primary ship set, label errors excluded (they
    are in no set). Per form: t_g, SMR and scorable ship-bearing units per group, kept units and fraction,
    AK units, and the AK and no-sea ship-bearing units."""
    if not isinstance(table, DOnlyUnitTable):
        raise ValueError("G1 runs on the D-only unit table")
    forms = {}
    for name, screen, groupwise in (("gate", "CFAR", True), ("i_marginal", "CFAR", False), ("ii_db", "CFAR_DB", True)):
        u, rows = xcalibrate.units_for(table, screen)
        if u.n_ships.size != table.n_units:
            raise ValueError(f"G1 needs every unit of D; {screen} is defined on {u.n_ships.size} of {table.n_units}")
        pol = xcalibrate.g1_policy(u, np.arange(u.n_ships.size), groupwise)
        forms[name] = _g1_form(u, pol, screen)
    return {"verdict": "pass" if forms["gate"]["pass"] else "fail", "gate": forms["gate"],
            "descriptive": {"i_marginal": forms["i_marginal"], "ii_db": forms["ii_db"]},
            "descriptive_never_gates": True, "max_kept": rule_v3.G1_MAX_KEPT, "target_smr": rule_v3.G1_SMR,
            "grouping": "primary", "ship_set": "ship", "label_errors_excluded": True, "n_units": table.n_units,
            "rule_version": RULE_VERSION}


# ------------------------------------------------------------------ 7. verification core


class FolderReader:
    """Read-only access to the R1 cache files under explicit roots (no default): the explicit loader argument
    of ``verify_p1``. Names are the project-relative names of scripts/x_cachelist.py; every path goes through
    xrun.guard_path (the data roots always, the project folder while a test runs)."""

    def __init__(self, *, cache_root, quicklook_root):
        self.cache_root = Path(os.fspath(cache_root))
        self.quicklook_root = Path(os.fspath(quicklook_root))

    def path(self, name: str) -> Path:
        if not isinstance(name, str) or not name.isascii() or name.startswith("/") or "\\" in name:
            raise ValueError(f"{name!r} is not a project-relative cache name")
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"{name!r} is not a project-relative cache name")
        croot, qroot = xrun.CACHE_ROOT_REL.split("/"), xrun.QUICKLOOK_ROOT_REL.split("/")
        if parts[:len(croot)] == croot and len(parts) == len(croot) + 2:
            return self.cache_root / parts[-2] / parts[-1]
        if parts[:len(qroot)] == qroot and len(parts) == len(qroot) + 1:
            return self.quicklook_root / parts[-1]
        raise ValueError(f"{name!r} is not an R1 cache or quicklook name")

    def exists(self, name: str) -> bool:
        return xrun.guard_path(self.path(name), "cache file").is_file()

    def sha256(self, name: str) -> str:
        return xrun.sha256_file(self.path(name))

    def load_npz(self, name: str, expect_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None):
        return xrun.read_cache_npz(self.path(name), expect_shapes)

    def read_bytes(self, name: str) -> bytes:
        return xrun.guard_path(self.path(name), "quicklook").read_bytes()


def _check_reasons(reasons: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    for m, chain in reasons.items():
        for e in chain:
            if not isinstance(e, Mapping) or not all(isinstance(e.get(k), str) and e.get(k) for k in
                                                     ("old_sha256", "new_sha256", "reason")) or not e["reason"].strip():
                raise ValueError(f"a stale-module reason for {m} needs old_sha256, new_sha256 and a reason in words")
            kinds = e.get("kinds")
            if kinds is not None and (not isinstance(kinds, (list, tuple))
                                      or not set(kinds) <= set(SCENE_KINDS) | set(xrun.LEARNING_KINDS)):
                raise ValueError(f"a stale-module reason for {m} names unknown cache kinds {kinds!r}")


def stale_links(chain: Sequence[Mapping[str, object]], kind: Optional[str] = None) -> List[Tuple[str, str]]:
    """(old, new) SHA-256 of the logged reasons of one module that cover cache ``kind``, in the order of the log (an
    entry without "kinds" covers every kind)."""
    return [(str(e["old_sha256"]), str(e["new_sha256"])) for e in chain
            if kind is None or e.get("kinds") is None or kind in e["kinds"]]


def _walk(links: Sequence[Tuple[str, str]], start: str) -> str:
    """The hash that the reasons lead to from ``start``, followed in the order of the log: a module may go back to an
    earlier state, and to a later one again."""
    for old, new in links:
        start = new if old == start else start
    return start


def stale_check(recorded: Mapping[str, str], current: Mapping[str, Optional[str]],
                reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
                kind: Optional[str] = None) -> dict:
    """A7: producing modules whose current SHA-256 differs from the recorded one ("stale"), split into those
    with a logged reason chain from the recorded to the current hash that covers cache ``kind`` ("accepted")
    and the others ("refused"; a deleted module, None, or a hash not supplied is always refused). reasons:
    {module: [{"old_sha256", "new_sha256", "reason", optional "kinds"}]} (xrun.stale_reasons_of); an entry
    without a reason in words or with an unknown kind raises ValueError."""
    reasons = reasons or {}
    _check_reasons(reasons)
    stale, accepted, refused = [], [], []
    for m in sorted(recorded):
        old, now = recorded[m], current.get(m, _MISSING)
        if now == old:
            continue
        stale.append(m)
        if now is _MISSING or now is None:
            refused.append(m)
            continue
        (accepted if _walk(stale_links(reasons.get(m, []), kind), old) == now else refused).append(m)
    return {"stale": stale, "accepted": accepted, "refused": refused}


def stale_reason_olds(record_hashes: Sequence[Tuple[str, str]], now: str, chain: Sequence[Mapping[str, object]],
                      kinds: Sequence[str]) -> List[str]:
    """The hashes a new stale reason of one module must start from: for each (cache kind, recorded hash of the
    module) of the R1 cache records with a kind in ``kinds``, the end of its logged chain for that kind when the
    end is not the current hash ``now`` (sorted, distinct; empty when nothing is stale)."""
    _check_reasons({"module": chain})
    ends = set()
    for kind, h in record_hashes:
        if kind in kinds:
            end = _walk(stale_links(chain, kind), h)
            if end != now:
                ends.add(end)
    return sorted(ends)


def inputs_fingerprint(cache_records: Mapping[str, Mapping[str, object]], names: Sequence[str]) -> Dict[str, str]:
    """{name: SHA-256} of the cache records a derived record (c2x, pass B, item 15, g1) is computed from."""
    out = {}
    for n in names:
        rec = cache_records.get(n)
        if not isinstance(rec, Mapping) or not isinstance(rec.get("sha256"), str):
            raise ValueError(f"{n}: no cache record to take the input SHA-256 from")
        out[n] = rec["sha256"]
    return out


def stale_inputs(inputs: Optional[Mapping[str, str]], cache_records: Mapping[str, Mapping[str, object]]) -> List[str]:
    """The inputs of a derived record whose cache record now holds another SHA-256 or none (sorted); a record
    without inputs gives ["<no inputs recorded>"]."""
    if not isinstance(inputs, Mapping) or not inputs:
        return ["<no inputs recorded>"]
    return sorted(n for n, sha in inputs.items() if (cache_records.get(n) or {}).get("sha256") != sha)


def _verify_scene_file(e, reader, geom, rec, current_modules, stale_reasons, gate_sha) -> Tuple[dict, Optional[tuple]]:
    st = {"kind": e.kind, "scene": e.scene, "exists": False, "sha256_ok": False, "loads": False,
          "provenance_ok": False, "shape_ok": False, "stale": [], "stale_accepted": [], "problems": [], "ok": False}
    p = st["problems"]
    if rec is None:
        p.append("no cache record")
    if not reader.exists(e.path):
        p.append("missing")
        return st, None
    st["exists"] = True
    sha = reader.sha256(e.path)
    st["sha256_ok"] = rec is not None and rec.get("sha256") == sha
    if rec is not None and not st["sha256_ok"]:
        p.append("SHA-256 differs from the record")
    try:
        arrays, meta = reader.load_npz(e.path)
    except Exception as ex:  # a truncated or foreign file is a finding, not a crash of the verifier
        p.append(f"does not load ({type(ex).__name__})")
        return st, None
    st["loads"] = True
    prov = meta.pop("provenance", None)
    if not isinstance(prov, Mapping) or not isinstance(prov.get("modules"), Mapping):
        p.append("no provenance")
    else:
        same = rec is not None and _plain(prov) == _plain(rec.get("provenance"))
        fields = prov.get("kind") == e.kind and prov.get("rule_version") == RULE_VERSION and (
            gate_sha is None or prov.get("gate_report_sha256") == gate_sha)
        st["provenance_ok"] = bool(same and fields)
        if not st["provenance_ok"]:
            p.append("provenance differs from the record or names another kind, rule version or gate report")
        sc = stale_check(prov["modules"], current_modules, stale_reasons, kind=e.kind)
        st["stale"], st["stale_accepted"] = sc["stale"], sc["accepted"]
        if sc["refused"]:
            p.append(f"producing modules changed without a logged reason: {sc['refused']}")
    if e.kind == "geometry":
        try:
            geom = geometry_from_cache(arrays, meta)
        except Exception as ex:
            p.append(f"geometry unreadable ({type(ex).__name__})")
            return st, None
    if geom is None:
        p.append("the scene's geometry cache is unusable, so the shapes cannot be checked")
        return st, None
    probs = check_cache(e.kind, arrays, meta, geom)
    st["shape_ok"] = not probs
    p.extend(probs)
    st["ok"] = not p
    return st, ((arrays, meta) if st["ok"] else None)


def verify_p1(entries: Sequence[object], reader: FolderReader, *, d_order: Sequence[str], chosen: str,
              cache_records: Mapping[str, Mapping[str, object]], quicklook_records: Mapping[str, str],
              log_records: Mapping[str, Optional[Mapping[str, object]]],
              item8: Mapping[str, Mapping[str, object]], label_totals: Mapping[str, object],
              current_modules: Mapping[str, Optional[str]],
              stale_reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
              gate_report_sha256: Optional[str] = None,
              record_inputs: Optional[Mapping[str, Optional[Mapping[str, str]]]] = None) -> dict:
    """verify --stage p1 on the entries of x_cachelist.required_caches(..., stage="p1") (an entry of a later
    round raises ValueError: the learning caches of rounds R2a and R2b go to ``verify_learning``). Every
    scene cache exists, loads, has the SHA-256
    and provenance of its record (cache_records: name -> the dict of xrun.write_cache_npz), producing-module
    hashes equal current_modules or are accepted by stale_reasons for its kind, the layout of its kind
    (``check_cache``); every quicklook has the SHA-256 the c2x record gives it (quicklook_records: name ->
    SHA-256, A8) and equals the planes of the caches; the phase1 records c2x and g1 exist (log_records: name ->
    record) and c2x names ``chosen``; the derived records were computed from the caches as they are now
    (record_inputs: record name -> its "inputs", {cache name: SHA-256}; ``stale_inputs``). Cross checks: R x C, units, region and footprint equal item 8 (item8: scene -> logged item 8
    details); L avoids N and its n_val counts the blocks outside N; groups and cells were made with ``chosen``;
    label unit indices follow the unit mask; label totals equal the labels record (label_totals:
    ``label_totals_of``), without label error. Then the assembly check. Returns {"ok", "problems", "files",
    "records", "inputs", "cross", "assembly"}; reading goes through ``reader`` only."""
    entries = tuple(entries)
    for e in entries:
        if getattr(e, "stage", None) != "p1" or getattr(e, "round", None) != "R1":
            raise ValueError(f"entry {getattr(e, 'path', e)!r} is not an R1 cache: the learning caches go to "
                             f"verify_learning")
    d = [_check_id(s) for s in d_order]
    if len(set(d)) != len(d):
        raise ValueError("D lists a scene more than once")
    if chosen not in VARIANTS:
        raise ValueError(f"unknown variant {chosen!r}")
    scene_e = [e for e in entries if e.form == "file" and e.kind in SCENE_KINDS]
    ql_e = [e for e in entries if e.form == "file" and e.kind == "quicklook"]
    log_e = [e for e in entries if e.form == "log_key"]
    if len(scene_e) + len(ql_e) + len(log_e) != len(entries):
        raise ValueError("an entry is neither an R1 scene cache, a quicklook nor a phase1 record")
    if {e.scene for e in scene_e} != set(d) or any(e.scene not in d for e in ql_e):
        raise ValueError("the entries and the D order name different scenes")
    problems: List[str] = []
    files: Dict[str, dict] = {}
    loaded: Dict[str, Dict[str, tuple]] = {s: {} for s in d}
    geoms: Dict[str, SceneGeometry] = {}
    order = sorted(scene_e, key=lambda e: (d.index(e.scene), e.kind != "geometry", SCENE_KINDS.index(e.kind)))
    for e in order:
        st, got = _verify_scene_file(e, reader, geoms.get(e.scene), cache_records.get(e.path), current_modules,
                                     stale_reasons, gate_report_sha256)
        files[e.path] = st
        problems += [f"{e.path}: {x}" for x in st["problems"]]
        if got is not None:
            loaded[e.scene][e.kind] = got
            if e.kind == "geometry":
                geoms[e.scene] = geometry_from_cache(*got)
    for e in ql_e:
        st = {"kind": "quicklook", "scene": e.scene, "exists": False, "sha256_ok": False, "problems": [], "ok": False}
        p = st["problems"]
        want = quicklook_records.get(e.path)
        if want is None:
            p.append("no quicklook record")
        if not reader.exists(e.path):
            p.append("missing")
        else:
            st["exists"] = True
            st["sha256_ok"] = want is not None and reader.sha256(e.path) == want
            if want is not None and not st["sha256_ok"]:
                p.append("SHA-256 differs from the record")
            c = loaded[e.scene]
            layer = e.path.rsplit("/", 1)[-1][len(e.scene) + 1:-len(".png")]
            if all(k in c for k in ("landmask", "validity", "official")):
                planes = quicklook_planes(c["landmask"], c["validity"], c["official"])
                try:
                    got = png_plane(reader.read_bytes(e.path))
                    if layer not in planes or not np.array_equal(got, planes[layer]):
                        p.append("the quicklook differs from the masks of the caches")
                except ValueError as ex:
                    p.append(f"unreadable quicklook ({ex})")
            else:
                p.append("the caches behind the quicklook are unusable")
        st["ok"] = not p
        files[e.path] = st
        problems += [f"{e.path}: {x}" for x in p]
    extra = sorted(set(quicklook_records) - {e.path for e in ql_e})
    problems += [f"{x}: a quicklook record without a required quicklook" for x in extra]
    records = {}
    for e in log_e:
        name = e.key.split(".", 1)[1]
        rec = log_records.get(name)
        p = [] if isinstance(rec, Mapping) and rec else ["record missing"]
        if name == "c2x" and not p and rec.get("variant") != chosen:
            p.append(f"the c2x record chose {rec.get('variant')!r}, the verification uses {chosen}")
        records[name] = {"ok": not p, "problems": p}
        problems += [f"phase1.{name}: {x}" for x in p]
    inputs: Dict[str, object] = {"ok": True, "stale": {}}
    for name, inp in sorted((record_inputs or {}).items()):
        st = stale_inputs(inp, cache_records)
        if st:
            inputs["ok"] = False
            inputs["stale"][name] = st
            more = f" and {len(st) - 4} more" if len(st) > 4 else ""
            problems.append(f"phase1.{name}: computed from caches that changed since ({', '.join(st[:4])}{more})")
    cross = _cross_checks(d, loaded, chosen, item8, label_totals)
    problems += cross["problems"]
    complete = all(set(loaded[s]) == set(SCENE_KINDS) for s in d)
    if complete:
        assembly = assembly_check(loaded, d, chosen)
        problems += [f"assembly: {x}" for x in assembly["problems"]]
    else:
        assembly = {"ok": False, "skipped": "a scene cache failed its checks", "problems": []}
        problems.append("assembly: skipped (a scene cache failed its checks)")
    return {"ok": not problems, "problems": problems, "files": files, "records": records, "inputs": inputs,
            "cross": cross, "assembly": assembly, "n_scenes": len(d), "chosen": chosen}


def _cross_checks(d, loaded, chosen, item8, label_totals) -> dict:
    out: List[str] = []
    labels = {}
    for s in d:
        c = loaded[s]
        logged = item8.get(s)
        if logged is None:
            out.append(f"{s}: no item 8 details")
        if "geometry" in c and logged is not None:
            ga, gm = c["geometry"]
            g = geometry_from_cache(ga, gm)
            if logged.get("n_cells") != g.R * g.C:
                out.append(f"{s}: R x C differs from item 8 n_cells")
            if logged.get("region") != gm["region"] or logged.get("footprint") != [float(x) for x in ga["footprint"]]:
                out.append(f"{s}: region or footprint differs from item 8")
        if "validity" in c:
            va, _ = c["validity"]
            if logged is not None and logged.get("n_units") != int(va["unit_mask"].sum()):
                out.append(f"{s}: the unit count differs from item 8")
            if "landmask" in c:
                la, lm = c["landmask"]
                for v in lm["variants"]:
                    if (la[f"L_{v}"] & va["N"]).any():
                        out.append(f"{s}: L_{v} holds blocks of N")
                    if lm["item8_masks"][v].get("n_val") != int((~va["N"]).sum()):
                        out.append(f"{s}: the n_val of {v} differs from the blocks outside N")
            if "labels" in c and "geometry" in c:
                lab = labels_from_cache(*c["labels"])
                ui, rc = label_unit_index(lab, va["unit_mask"], geometry_from_cache(*c["geometry"]))
                la = c["labels"][0]
                if not (np.array_equal(ui, la["unit_index"]) and np.array_equal(rc, la["cell_rc"])):
                    out.append(f"{s}: label unit indices do not follow the unit mask")
        for kind in ("groups", "cfar_cells"):
            if kind in c and c[kind][1].get("variant") != chosen:
                out.append(f"{s}: {kind}.npz was made with {c[kind][1].get('variant')!r}, not {chosen}")
        if "groups" in c and "official" in c and (c["groups"][1]["cx3"], c["groups"][1]["cx3_reason"]) != (
                c["official"][1]["cx3"], c["official"][1]["cx3_reason"]):
            out.append(f"{s}: groups.npz and official.npz disagree on C-X3")
        if "labels" in c:
            labels[s] = labels_from_cache(*c["labels"])
    if len(labels) == len(d):
        out += [f"labels: {x['category']} {x['field']}: record {x['logged']!r}, caches {x['now']!r}"
                for x in label_totals_compare(label_totals, labels)]
    else:
        out.append("labels: the label totals cannot be compared (a labels cache is unusable)")
    return {"ok": not out, "problems": out}


def _scene_recompute(sid: str, c, chosen: str) -> Tuple[List[str], dict]:
    out: List[str] = []
    geom = geometry_from_cache(*c["geometry"])
    val = validity_from_cache(c["validity"][0])
    L = landmasks_from_cache(*c["landmask"])[chosen]
    ga, gm = c["groups"]
    oa, om = c["official"]
    official = official_from_cache(oa)
    f_land = xmask.land_fraction(L, geom)
    out += _eq("f_land", ga["f_land"], f_land)
    out += _eq("group_a", ga["group_a"], xmask.groups_rule_a(f_land))
    verts = xmask.contour_vertices_xy(contours_from_cache(oa))
    out += _eq("group_contour", ga["group_contour"], xmask.groups_contour(verts, f_land, geom))
    if "group_b" in ga:
        out += _eq("group_b", ga["group_b"], xmask.groups_rule_b(official, geom))
    out += _eq("group", ga["group"], ga["group_contour"] if gm["cx3"] else ga["group_b"])
    if "f_off" in ga:
        out += _eq("f_off", ga["f_off"], xmask.official_land_fraction(official, geom))
    fp = xview3.scene_footprint(geom)
    if [float(x) for x in c["geometry"][0]["footprint"]] != [float(x) for x in fp] or \
            c["geometry"][1]["region"] != xview3.scene_region(fp):
        out.append("footprint or region differs from its recomputation")
    bmax = bmax_from_cache(c["bmax"][0])
    cf = xcfar.cfar_cells(bmax, L, val.N, geom)
    ca = c["cfar_cells"][0]
    ref = {"n_sea": cf.n_sea, "n_vis": cf.n_vis, "ak": cf.ak, "no_sea": cf.no_sea, "visible": cf.visible}
    ref.update({f"score_{k}": cf.scores[k] for k in SCORE_KEYS})
    eq800 = all(np.array_equal(np.asarray(ca[k]), np.asarray(v)) for k, v in ref.items())
    if not eq800:
        out.append("cfar_cells at 800 px differs from the cache")
    cells = {"800": {"shape": [geom.R, geom.C], "equal_to_cache": eq800}}
    for cell in ABLATION_CELLS:
        cc = xcfar.cfar_cells(bmax, L, val.N, geom, cell=cell)
        shape = [geom.Hp // cell, geom.Wp // cell]
        ok = all(tuple(np.asarray(x).shape) == tuple(shape) for x in (cc.n_sea, cc.n_vis, cc.ak, cc.no_sea))
        for k in SCORE_KEYS:
            s = cc.scores[k]
            ok = ok and s.shape == tuple(shape) and not np.isnan(s).any() \
                and np.array_equal(np.isposinf(s), cc.ak) and np.array_equal(np.isneginf(s), cc.no_sea)
        if not ok:
            out.append(f"cfar_cells at {cell} px is inconsistent")
        cells[str(cell)] = {"shape": shape, "finite_scorable": bool(ok), "n_ak": int(cc.ak.sum()),
                            "n_no_sea": int(cc.no_sea.sum())}
    return out, {"cells": cells, "region": c["geometry"][1]["region"], "footprint": [float(x) for x in fp],
                 "group_b_status": gm["group_b_status"]}


def assembly_check(caches_by_scene, d_order: Sequence[str], chosen: str) -> dict:
    """The assembly check of verify --stage p1 (critique m14): the D unit table rebuilt from the caches;
    units_for every screen of ASSEMBLY_SCREENS (and SEA_O without the C-X3 scenes) over every unit; every ship
    set per unit equal to its label rows; the primary, rule-A and contour groupings; per scene f_land, rule A,
    the contour groups, rule B and f_off recomputed from the cached masks, official blocks and contours, the
    primary groups equal to rule B (outside C-X3) or the contour groups (C-X3), footprints and regions
    recomputed; cfar_cells at 800 px equal to the cache and at 400 and 160 px (the cell-size ablation inputs)
    with consistent AK, no-sea and finite scores. Returns {"ok", "problems", ...}."""
    out = {"ok": False, "problems": [], "n_units": None, "screens": {}, "screens_extra": {}, "ship_sets": {},
           "groupings": {}, "rule_b": {}, "regions": {}, "footprints": {}, "cells": {}}
    p = out["problems"]
    d = list(d_order)
    try:
        t = d_unit_table(caches_by_scene, d, chosen)
    except (KeyError, ValueError) as e:
        p.append(f"the D unit table cannot be built: {type(e).__name__}: {e}")
        return out
    out["n_units"] = t.n_units
    for screen in ASSEMBLY_SCREENS:
        try:
            u, _rows = xcalibrate.units_for(t, screen)
        except (KeyError, ValueError) as e:
            p.append(f"units_for {screen}: {e}")
            continue
        n = int(u.n_ships.size)
        if n != t.n_units:
            p.append(f"units_for {screen} gives {n} of {t.n_units} units")
        out["screens"][screen] = {"n_units": n, "n_ak": int(u.ak.sum()), "n_no_sea": int(np.isneginf(u.score).sum())}
    try:
        u, _rows = xcalibrate.units_for(t, "SEA_O", exclude_cx3=True)
        out["screens_extra"]["SEA_O"] = {"n_units": int(u.n_ships.size), "exclude_cx3": True}
    except KeyError:
        out["screens_extra"]["SEA_O"] = {"n_units": 0, "exclude_cx3": True}
    for s in rule_v3.SHIP_SETS:
        u, _rows = xcalibrate.units_for(t, "CFAR", ship_set=s)
        rows = sum(int(np.asarray(caches_by_scene[k]["labels"][0][f"set_{s}"]).sum()) for k in d)
        out["ship_sets"][s] = {"n_in_units": int(u.n_ships.sum()), "n_label_rows": rows}
        if int(u.n_ships.sum()) != rows:
            p.append(f"ship set {s}: {int(u.n_ships.sum())} ships in units, {rows} label rows")
    for g in ASSEMBLY_GROUPINGS:
        try:
            u, _rows = xcalibrate.units_for(t, "CFAR", grouping=g)
        except ValueError as e:
            p.append(f"grouping {g}: {e}")
            continue
        out["groupings"][g] = {name: int((u.group == gid).sum()) for gid, name in xcalibrate.GROUP_NAMES.items()}
    status = {}
    for s in d:
        try:
            probs, info = _scene_recompute(s, caches_by_scene[s], chosen)
        except Exception as e:  # a recomputation that cannot run is a finding of the verifier
            p.append(f"{s}: recomputation failed: {type(e).__name__}: {e}")
            continue
        p += [f"{s}: {x}" for x in probs]
        out["regions"][s], out["footprints"][s] = info["region"], info["footprint"]
        status[s] = info["group_b_status"]
        for cell, v in info["cells"].items():
            agg = out["cells"].setdefault(cell, {"per_scene": {}})
            agg["per_scene"][s] = v
    for cell, agg in out["cells"].items():
        vals = list(agg["per_scene"].values())
        if cell == "800":
            agg["equal_to_cache"] = all(v["equal_to_cache"] for v in vals)
        else:
            agg["finite_scorable"] = all(v["finite_scorable"] for v in vals)
    out["rule_b"] = {"scenes_primary": [s for s in d if status.get(s) == "primary"],
                     "scenes_not_primary": [s for s in d if status.get(s) == "not_primary"],
                     "scenes_unavailable": [s for s in d if status.get(s) == "unavailable"]}
    out["ok"] = not p
    return out



# ------------------------------------------------------------------ learning caches of code round R2a (answer C1)

#: rounds of learning caches the verifier knows: R2a (crops and detector) and R2b (S-CLS, ``verify_scls``)
LEARNING_ROUNDS: Tuple[str, ...] = ("R2a", "R2b")
#: s7.1 (rule_v3.DETECTOR_ARCH "YOLO11s") as Ultralytics names the configuration of a model in model.yaml
YOLO11S_ARCHITECTURE: Mapping[str, str] = MappingProxyType(
    {"yaml_file": rule_v3.DETECTOR_ARCH.lower() + ".yaml", "scale": rule_v3.DETECTOR_ARCH[-1].lower()})
#: the learning records whose A7 provenance names producing modules: (record key, path to the provenance, kind);
#: round R2b adds the three S-CLS model records (kind scls_weights) and the D2 score record (kind scls_half), and
#: the store record of a temporary core file still in place (``core_file_event``, kind scls_core_store) is read
#: from the events
LEARNING_PROVENANCE: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("crops", ("provenance",), "crop_store"), ("detector_training", ("provenance",), "detector_weights"),
    ("g2", ("cache", "provenance"), "g2_detections"), ("scls_800", ("provenance",), "scls_weights"),
    ("scls_400", ("provenance",), "scls_weights"), ("scls_half", ("provenance",), "scls_weights"),
    ("scls_d2_scores", ("provenance",), "scls_half"))
LEARNING_STORE_REL = xrun.CROP_ROOT_REL  # cache/xview3_crops
_YOLO_LINE_RE = re.compile(r"^0 (\d\.\d{6}) (\d\.\d{6}) (\d\.\d{6}) (\d\.\d{6})$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
R2A_KINDS: Tuple[str, ...] = (
    "crop_store", "crop_manifest", "crop_data_yaml", "crop_val_list", "coco_checkpoint", "coco_checkpoint_sha256",
    "detector_dry_run_record", "detector_training_record", "detector_weights", "detector_weights_sha256",
    "g2_detections", "g2_record", "c_f1_record", "c10_record", "g2_failed_record")
#: code round R2c (F1, B12 and B16): the record of a failed G2 (x_detector.py report-g2-failed) and its reasons
G2_FAILED_KEY = "g2_failed"
G2_FAILED_REASONS: Tuple[str, ...] = ("no_fix_found", "failed_after_c10")
#: the S-CLS records that B16 keeps behind a passing G2 or a valid g2_failed record
B16_SCLS_KEYS: Tuple[str, ...] = ("scls_800", "scls_400", "scls_half", "scls_d2_scores")


def g2_failing(g2: Optional[Mapping[str, object]]) -> bool:
    """B16: the g2 record exists and its own pass field (AP_pt >= 0.60, set by x_detector.py g2) is not True."""
    return isinstance(g2, Mapping) and g2.get("passed") is not True


def g2_identity(g2: Optional[Mapping[str, object]]) -> dict:
    """The identity of a g2 record that a g2_failed record refers to (A6: a re-run G2 has another identity)."""
    g2 = g2 if isinstance(g2, Mapping) else {}
    return {"utc": g2.get("utc"), "gate_report_sha256": g2.get("gate_report_sha256"),
            "weights_sha256": g2.get("weights_sha256"), "cache_sha256": (g2.get("cache") or {}).get("sha256"),
            "retrain": bool(g2.get("retrain"))}


def c10_chain_complete(c10: Optional[Mapping[str, object]], training: Optional[Mapping[str, object]],
                       g2: Optional[Mapping[str, object]], cf1: Optional[Mapping[str, object]]) -> bool:
    """P1-19c: the c10 record, the retrain, G2 on the retrained detector newer than the c10 record (and under
    another gate report than the first G2, as x_detector's retrain checks), and c_F1 on the same (final)
    detector."""
    if not all(isinstance(r, Mapping) for r in (c10, training, g2, cf1)):
        return False
    wsha = (training.get("frozen") or {}).get("sha256")
    return (training.get("phase") == "retrain" and bool(g2.get("retrain")) and bool(wsha)
            and str(g2.get("utc") or "") >= str(c10.get("utc") or "~")
            and g2.get("gate_report_sha256") not in (None, c10.get("g2_gate_report_sha256"))
            and g2.get("weights_sha256") == wsha and bool(cf1.get("retrain")) and cf1.get("weights_sha256") == wsha)


def g2_failed_problems(rec: Optional[Mapping[str, object]], g2: Optional[Mapping[str, object]], *,
                       c10: Optional[Mapping[str, object]], training: Optional[Mapping[str, object]],
                       cf1: Optional[Mapping[str, object]]) -> List[str]:
    """The checks of a g2_failed record (R2c, F1) against the latest g2 record and the C10 records: it refers to
    that g2 record (else stale, A6), the latest G2 fails, its AP_pt is the G2 record's, and its reason follows
    the C10 records (no_fix_found: no c10 record and no retrain; failed_after_c10: the complete C10 chain of
    ``c10_chain_complete``). Returns the problems ([] when valid)."""
    rec = rec if isinstance(rec, Mapping) else {}
    g2 = g2 if isinstance(g2, Mapping) else {}
    training = training if isinstance(training, Mapping) else {}
    out: List[str] = []
    if rec.get("g2") != g2_identity(g2):
        out.append("refers to another G2 record than the latest (stale, A6)")
    if not g2_failing(g2):
        out.append("the latest G2 passes: there is no G2 failure to report (B16)")
    if rec.get("g2_ap_pt") != g2.get("ap_pt"):
        out.append("its AP_pt differs from the G2 record")
    has_c10 = isinstance(c10, Mapping)
    reason = rec.get("reason")
    if reason not in G2_FAILED_REASONS:
        out.append(f"unknown reason {reason!r} (not one of {list(G2_FAILED_REASONS)})")
    elif reason == "no_fix_found" and (has_c10 or training.get("phase") == "retrain" or g2.get("retrain")):
        out.append("reason no_fix_found but a C10 record or a retrain exists")
    elif reason == "failed_after_c10" and not c10_chain_complete(c10, training, g2, cf1):
        out.append("reason failed_after_c10 without the complete C10 chain (c10, retrain, G2 newer than the c10 "
                   "record and c_F1 on the final detector)")
    if rec.get("c10_attempted") is not has_c10:
        out.append("c10_attempted does not follow the C10 record")
    want_c10 = {"utc": c10.get("utc"), "gate_report_sha256": c10.get("gate_report_sha256")} if has_c10 else None
    if rec.get("c10") != want_c10:
        out.append("names another C10 record than the log's")
    if reason == "failed_after_c10" and isinstance(cf1, Mapping) and rec.get("c_f1") != {
            "utc": cf1.get("utc"), "weights_sha256": cf1.get("weights_sha256")}:
        out.append("names another c_F1 record than the log's")
    return out


class LearningReader:
    """Read-only access to the learning caches under explicit roots (no default): the crop store
    (cache/xview3_crops/...), weights/<name> and cache/xview3_detector/<name> (round R2a); for round R2b also the
    D2 score caches cache/xview3/<scene>/scls_half.npz (``cache_root``) and the temporary S-CLS folder
    cache/xview3_scls_tmp (``scls_tmp_root``), only checked to be empty. Every path goes through
    xrun.guard_path."""

    def __init__(self, *, crop_root, weights_root, detector_root, cache_root=None, scls_tmp_root=None):
        self.crop_root = Path(os.fspath(crop_root))
        self.weights_root = Path(os.fspath(weights_root))
        self.detector_root = Path(os.fspath(detector_root))
        self.cache_root = None if cache_root is None else Path(os.fspath(cache_root))
        self.scls_tmp_root = None if scls_tmp_root is None else Path(os.fspath(scls_tmp_root))

    def path(self, name: str) -> Path:
        if not isinstance(name, str) or not name.isascii() or name.startswith("/") or "\\" in name:
            raise ValueError(f"{name!r} is not a project-relative name")
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"{name!r} is not a project-relative name")
        for rel, root in ((xrun.CROP_ROOT_REL, self.crop_root), (xrun.WEIGHTS_ROOT_REL, self.weights_root),
                          (xrun.DETECTOR_CACHE_ROOT_REL, self.detector_root), (xrun.CACHE_ROOT_REL, self.cache_root),
                          (xrun.SCLS_TMP_ROOT_REL, self.scls_tmp_root)):
            head = rel.split("/")
            if root is not None and parts[:len(head)] == head:
                return xrun.guard_path(root.joinpath(*parts[len(head):]), "learning cache")
        raise ValueError(f"{name!r} is not a learning cache name of rounds R2a and R2b (or its root is not given)")

    def exists(self, name: str) -> bool:
        return self.path(name).is_file()

    def is_dir(self, name: str) -> bool:
        return self.path(name).is_dir()

    def sha256(self, name: str) -> str:
        return xrun.sha256_file(self.path(name))

    def read_bytes(self, name: str) -> bytes:
        return self.path(name).read_bytes()

    def load_npz(self, name: str):
        return xrun.read_cache_npz(self.path(name))

    def present(self, name: str) -> bool:
        """Whether anything (a file, a folder or a link) sits at the name."""
        return os.path.lexists(self.path(name))

    def scenes_with(self, filename: str) -> List[str]:
        """The scene folders of the cache root that hold ``filename`` (sorted; none without the cache root)."""
        if self.cache_root is None:
            return []
        root = xrun.guard_path(self.cache_root, "cache root")
        if not root.is_dir():
            return []
        return sorted(p.name for p in root.iterdir() if p.is_dir() and os.path.lexists(p / filename))


def yolo_label_problems(text: str, n_boxes: int) -> List[str]:
    """Problems of a crop label file: one "0 cx cy w h" line per box (six decimals, values in [0, 1], positive
    sides), as many lines as the manifest's n_boxes."""
    lines = text.splitlines()
    out = []
    for i, ln in enumerate(lines):
        m = _YOLO_LINE_RE.match(ln)
        if not m:
            out.append(f"line {i + 1} is not a one-class YOLO box")
            continue
        cx, cy, w, h = (float(v) for v in m.groups())
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            out.append(f"line {i + 1} lies outside the crop")
    if len(lines) != int(n_boxes):
        out.append(f"{len(lines)} boxes, the manifest says {n_boxes}")
    return out


def _sidecar(reader: LearningReader, name: str) -> Optional[str]:
    if not reader.exists(name):
        return None
    parts = reader.read_bytes(name).decode("ascii", errors="replace").split()
    return parts[0] if parts and _HEX64_RE.match(parts[0]) else None


def learning_a7_refused(prov: object, kind: str, current_modules: Mapping[str, Optional[str]],
                        reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None) -> List[str]:
    """A7 for a learning cache (xrun.LEARNING_PRODUCERS): the producing modules of ``prov`` that changed since
    without a logged reason chain covering ``kind`` (sorted), or ["<no A7 provenance>"] if ``prov`` does not hold
    exactly the producing modules of the kind."""
    files = xrun.LEARNING_PRODUCERS[kind]
    mods = prov.get("modules") if isinstance(prov, Mapping) else None
    if not isinstance(mods, Mapping) or prov.get("kind") != kind or sorted(mods) != sorted(files):
        return ["<no A7 provenance>"]
    return list(stale_check(mods, current_modules, reasons, kind=kind)["refused"])


def learning_a7_accepted(records: Mapping[str, Optional[Mapping[str, object]]],
                         current_modules: Mapping[str, Optional[str]],
                         reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None
                         ) -> Dict[str, List[str]]:
    """Exit item 13 (DEC11 decision 6: caches accepted as stale count as met and are listed): for each record of
    LEARNING_PROVENANCE in ``records`` whose A7 provenance holds exactly the producing modules of its kind, the
    modules that changed since with a logged reason chain covering the kind (stale_check "accepted"), as
    {"phase1.<record key>": [module, ...]}; a record with none, or without such a provenance, is left out (the
    modules changed without a covering reason are what learning_a7_refused reports)."""
    out: Dict[str, List[str]] = {}
    for key, path, kind in LEARNING_PROVENANCE:
        cur = records.get(key)
        for k in path:
            cur = cur.get(k) if isinstance(cur, Mapping) else None
        mods = cur.get("modules") if isinstance(cur, Mapping) else None
        if not isinstance(mods, Mapping) or cur.get("kind") != kind \
                or sorted(mods) != sorted(xrun.LEARNING_PRODUCERS[kind]):
            continue
        accepted = stale_check(mods, current_modules, reasons, kind=kind)["accepted"]
        if accepted:
            out[f"phase1.{key}"] = list(accepted)
    return out


def verify_learning(entries: Sequence[object], reader: LearningReader, *, d_order: Sequence[str],
                    records: Mapping[str, Optional[Mapping[str, object]]],
                    load_model: "Callable[[Path, str], Mapping[str, object]]", n_classes: int,
                    crop_px: int, current_modules: Mapping[str, Optional[str]],
                    reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
                    cache_records: Optional[Mapping[str, Mapping[str, object]]] = None,
                    architecture: Optional[Mapping[str, object]] = None,
                    scls: Optional[Mapping[str, object]] = None) -> dict:
    """verify --stage learning on the learning entries of x_cachelist.required_caches (answer C1): those of round
    R2a here, those of round R2b through ``verify_scls`` with ``scls`` = {"events", "load_scls", "r1_reader"} (R2b
    entries without ``scls`` raise ValueError, as does an entry of another round or kind). The results of both
    are merged; with R2b entries the result also holds "scls" (the listed S-CLS facts).

    records: phase1 records by key ("crops", "detector_prepare", "detector_dry_run", "detector_training", "g2",
    "c_f1", "c10"). Crops through the manifest (its SHA-256 from the crops record; an entry for every scene of
    D; per crop the image exists, has its SHA-256 and decodes to crop_px x crop_px x 3 uint8, the label file
    exists, has its SHA-256 and parses), data.yaml and val.txt (SHA-256 of the crops record; val.txt lists
    exactly the validation crops); the COCO copy and the detector weights (SHA-256 of their records, the
    .sha256 files, and ``load_model(path, sha256)`` builds the architecture; the detector has ``n_classes``);
    the dry-run, training, G2, c_F1 (and C10) records with their cross references; the cached detections (the
    SHA-256 and provenance of the g2 record, the weights and the validation crops in val.txt order, producing
    modules equal ``current_modules``). Returns {"ok", "problems", "files", "records", "validation_crops",
    "stale"}; "stale" is learning_a7_accepted of the records of the rounds given (exit item 13).

    A7 for the learning caches (fixer round 1): the A7 provenance of the crops record (kind crop_store), the
    training record (detector_weights) and the cached detections (g2_detections) holds the producing modules of
    xrun.LEARNING_PRODUCERS, and a module whose ``current_modules`` hash differs needs a logged reason chain in
    ``reasons`` (xrun.stale_reasons_of) that covers the kind. With ``cache_records`` (the R1 cache records by
    name) the inputs of the crops, g2 and c_f1 records must still name the current R1 caches. With
    ``architecture`` (for example {"yaml_file": "yolo11s.yaml", "scale": "s"}) both checkpoints must load into
    that configuration (the "architecture" of ``load_model``'s facts)."""
    entries = tuple(entries)
    for e in entries:
        if getattr(e, "stage", None) != "learning" or getattr(e, "round", None) not in LEARNING_ROUNDS:
            raise ValueError(f"entry {getattr(e, 'path', e)!r} is not a learning cache of rounds {LEARNING_ROUNDS}")
        if getattr(e, "kind", None) not in (R2A_KINDS if e.round == "R2a" else R2B_KINDS):
            raise ValueError(f"unknown learning cache kind {getattr(e, 'kind', None)!r} of round {e.round}")
    r2b = tuple(e for e in entries if e.round == "R2b")
    if r2b and scls is None:
        raise ValueError("the R2b entries need the S-CLS inputs (scls = {events, load_scls, r1_reader})")
    entries = tuple(e for e in entries if e.round == "R2a")
    by_kind = {e.kind: e for e in entries}
    d = [_check_id(s) for s in d_order]
    problems: List[str] = []
    files: Dict[str, dict] = {}

    def note(name: str, probs: List[str], **extra) -> None:
        files[name] = {"ok": not probs, "problems": list(probs), **extra}
        problems.extend(f"{name}: {x}" for x in probs)

    crops_rec = records.get("crops") or {}
    rec_names = {"detector_dry_run_record": "detector_dry_run", "detector_training_record": "detector_training",
                 "g2_record": "g2", "c_f1_record": "c_f1", "c10_record": "c10", "g2_failed_record": G2_FAILED_KEY}
    rec_state = {}
    for kind, key in rec_names.items():
        if kind in by_kind:
            ok = isinstance(records.get(key), Mapping)
            rec_state[key] = ok
            if not ok:
                problems.append(f"phase1.{key}: missing")
    # the crop store through its manifest
    store = by_kind.get("crop_store")
    val_names: List[str] = []
    if store is not None and not reader.is_dir(store.path):
        note(store.path, ["the crop store is missing"])
    man_e = by_kind.get("crop_manifest")
    manifest: dict = {}
    if man_e is not None:
        pr: List[str] = []
        if not reader.exists(man_e.path):
            pr.append("missing")
        else:
            raw = reader.read_bytes(man_e.path)
            if xrun.sha256_bytes(raw) != crops_rec.get("manifest_sha256"):
                pr.append("SHA-256 differs from the crops record")
            try:
                manifest = json.loads(raw.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                pr.append("not JSON")
                manifest = {}
        if manifest:
            if list(manifest.get("d_order") or []) != d:
                pr.append("names another D")
            have = [x.get("scene") for x in manifest.get("scenes") or []]
            if sorted(have) != sorted(d) or len(set(have)) != len(have):
                pr.append("does not hold exactly one entry for every scene of D")
        note(man_e.path, pr)
        n_bad = 0
        for c in manifest.get("crops") or []:
            cp: List[str] = []
            img, lab = f"{LEARNING_STORE_REL}/{c['image']}", f"{LEARNING_STORE_REL}/{c['label']}"
            if not reader.exists(img):
                cp.append("image missing")
            else:
                data = reader.read_bytes(img)
                if xrun.sha256_bytes(data) != c.get("image_sha256"):
                    cp.append("image SHA-256 differs from the manifest")
                a = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if a is None or a.dtype != np.uint8 or a.shape != (crop_px, crop_px, 3):
                    cp.append(f"image does not decode to a uint8 {crop_px} x {crop_px} x 3 array")
            if not reader.exists(lab):
                cp.append("label file missing")
            else:
                data = reader.read_bytes(lab)
                if xrun.sha256_bytes(data) != c.get("label_sha256"):
                    cp.append("label SHA-256 differs from the manifest")
                try:
                    cp += yolo_label_problems(data.decode("ascii"), int(c.get("n_boxes", -1)))
                except UnicodeDecodeError:
                    cp.append("label file is not ASCII")
            if cp:
                n_bad += 1
                problems.extend(f"crop {c.get('name')}: {x}" for x in cp)
        val_names = [c["name"] for c in manifest.get("crops") or [] if c.get("split") == "val"]
        files[f"{LEARNING_STORE_REL}/<crops>"] = {"ok": n_bad == 0, "n_crops": len(manifest.get("crops") or []),
                                                  "n_bad": n_bad}
    for kind, field_name in (("crop_data_yaml", "data_yaml_sha256"), ("crop_val_list", "val_list_sha256")):
        e = by_kind.get(kind)
        if e is None:
            continue
        pr = []
        if not reader.exists(e.path):
            pr.append("missing")
        else:
            raw = reader.read_bytes(e.path)
            if xrun.sha256_bytes(raw) != crops_rec.get(field_name):
                pr.append("SHA-256 differs from the crops record")
            if kind == "crop_val_list" and manifest and \
                    raw.decode("ascii", errors="replace") != "".join(f"./images/val/{n}.png\n" for n in val_names):
                pr.append("does not list exactly the validation crops of the manifest")
        note(e.path, pr)
    # the checkpoints
    prep = records.get("detector_prepare") or {}
    training = records.get("detector_training") or {}
    weights_sha = None
    for kind, want, what in (("coco_checkpoint", prep.get("sha256"), "the detector_prepare record"),
                             ("detector_weights", (training.get("frozen") or {}).get("sha256"),
                              "the detector_training record")):
        e = by_kind.get(kind)
        if e is None:
            continue
        pr = []
        info: Mapping[str, object] = {}
        if not isinstance(want, str) or not _HEX64_RE.match(want):
            pr.append(f"no SHA-256 in {what}")
        elif not reader.exists(e.path):
            pr.append("missing")
        else:
            got = reader.sha256(e.path)
            if got != want:
                pr.append(f"SHA-256 differs from {what}")
            elif _sidecar(reader, e.path + ".sha256") != want:
                pr.append("its .sha256 file does not hold the recorded SHA-256")
            else:
                try:
                    info = dict(load_model(reader.path(e.path), want))
                except Exception as ex:  # noqa: BLE001  (a model that does not load is a problem, not a crash)
                    pr.append(f"does not load into its architecture ({type(ex).__name__})")
                if kind == "detector_weights" and info and info.get("n_classes") != n_classes:
                    pr.append(f"has {info.get('n_classes')} classes, not {n_classes}")
            if kind == "detector_weights":
                weights_sha = want
        if architecture is not None and info and info.get("architecture") != dict(architecture):
            pr.append(f"does not load into the {dict(architecture)} configuration (got {info.get('architecture')})")
        note(e.path, pr, model={k: info.get(k) for k in ("n_classes", "stride", "architecture")} if info else None)
        side = by_kind.get(f"{kind}_sha256")
        if side is not None:
            note(side.path, [] if _sidecar(reader, side.path) == want else ["missing or another SHA-256"])
    # records and cross references
    dry, g2, cf1 = records.get("detector_dry_run") or {}, records.get("g2") or {}, records.get("c_f1") or {}
    cross: List[str] = []
    if dry and training:
        if (dry.get("epochs"), dry.get("patience")) != (training.get("epochs"), training.get("patience")):
            cross.append("the training record's E and patience differ from the dry run's")
    if training and prep and training.get("coco_sha256") != prep.get("sha256"):
        cross.append("the training record names another COCO checkpoint")
    if g2 and weights_sha and g2.get("weights_sha256") != weights_sha:
        cross.append("the g2 record belongs to other weights")
    if cf1 and weights_sha and cf1.get("weights_sha256") != weights_sha:
        cross.append("the c_f1 record belongs to other weights")
    if cf1 and g2 and (cf1.get("g2") or {}).get("cache_sha256") != (g2.get("cache") or {}).get("sha256"):
        cross.append("the c_f1 record was computed from other cached detections")
    if g2 and crops_rec and (g2.get("val_list_sha256"), g2.get("manifest_sha256")) != (
            crops_rec.get("val_list_sha256"), crops_rec.get("manifest_sha256")):
        cross.append("the g2 record names another crop store")
    if "c10" in rec_state and records.get("c10") and training and training.get("phase") != "retrain":
        cross.append("the C10 record is in force but the detector was not retrained")
    if training and crops_rec and (training.get("crops") or {}).get("manifest_sha256") != \
            crops_rec.get("manifest_sha256"):
        cross.append("the training record names another crop store")
    if cf1 and crops_rec and (cf1.get("manifest_sha256"), cf1.get("val_list_sha256")) != (
            crops_rec.get("manifest_sha256"), crops_rec.get("val_list_sha256")):
        cross.append("the c_f1 record names another crop store")
    # B12 and B16 (code round R2c, F1): a failed G2 is accepted only with a valid g2_failed record
    g2f = records.get(G2_FAILED_KEY)
    g2f_probs: List[str] = []
    if isinstance(g2f, Mapping):
        g2f_probs = g2_failed_problems(g2f, g2, c10=records.get("c10"), training=training, cf1=cf1)
        problems.extend(f"phase1.{G2_FAILED_KEY}: {x}" for x in g2f_probs)
    if g2 and g2_failing(g2) and (g2f_probs or not isinstance(g2f, Mapping)):
        if "g2_failed_record" not in by_kind and not isinstance(g2f, Mapping):
            problems.append(f"phase1.{G2_FAILED_KEY}: missing (G2 failed: report it with x_detector.py "
                            f"report-g2-failed, B12)")
        if any(isinstance(records.get(k), Mapping) for k in B16_SCLS_KEYS):
            cross.append("S-CLS records exist while G2 fails without a valid g2_failed record (B16)")
    problems.extend(f"cross: {x}" for x in cross)
    # A7 provenance of the crop store and the weights, and the R1 inputs of the crops, g2 and c_f1 records
    for key, rec, kind in (("crops", crops_rec, "crop_store"), ("detector_training", training, "detector_weights")):
        if rec:
            bad = learning_a7_refused(rec.get("provenance"), kind, current_modules, reasons)
            if bad:
                problems.append(f"phase1.{key}: producing modules changed since without a logged reason (A7): {bad}")
    if cache_records is not None:
        for key, rec in (("crops", crops_rec), ("g2", g2), ("c_f1", cf1)):
            if rec:
                st = stale_inputs(rec.get("inputs"), cache_records)
                if st:
                    problems.append(f"phase1.{key}: computed from R1 caches that changed since: {st}")
    # the cached detections
    e = by_kind.get("g2_detections")
    if e is not None:
        pr = []
        want = (g2.get("cache") or {}).get("sha256")
        if not reader.exists(e.path):
            pr.append("missing")
        elif reader.sha256(e.path) != want:
            pr.append("SHA-256 differs from the g2 record")
        else:
            arrays, meta = reader.load_npz(e.path)
            prov = meta.get("provenance") or {}
            if prov != (g2.get("cache") or {}).get("provenance"):
                pr.append("provenance differs from the g2 record")
            stale = learning_a7_refused(prov, "g2_detections", current_modules, reasons)
            if stale:
                pr.append(f"producing modules changed since: {stale}")
            if weights_sha and meta.get("weights_sha256") != weights_sha:
                pr.append("names other weights")
            if manifest and meta.get("crops") != val_names:
                pr.append("does not hold the validation crops in val.txt order")
            b, c, o = arrays.get("boxes"), arrays.get("conf"), arrays.get("offsets")
            if b is None or c is None or o is None or b.dtype != np.float32 or c.dtype != np.float32 \
                    or b.ndim != 2 or b.shape[1:] != (4,) or c.shape != (len(b),) or o.ndim != 1 \
                    or len(o) != len(meta.get("crops") or []) + 1 or o[0] != 0 or o[-1] != len(c) \
                    or bool(np.any(np.diff(o) < 0)):
                pr.append("arrays are not float32 boxes and confidences with crop offsets")
        note(e.path, pr)
    out = {"ok": not problems, "problems": problems, "files": files, "records": rec_state,
           "validation_crops": {"n": len(val_names), "val_list_sha256": crops_rec.get("val_list_sha256")}}
    if r2b:
        s = verify_scls(r2b, reader, d_order=d, records=records, current_modules=current_modules, reasons=reasons,
                        cache_records=cache_records, **dict(scls))
        out.update(ok=out["ok"] and s["ok"], problems=problems + s["problems"], files={**files, **s["files"]},
                   records={**rec_state, **s["records"]}, scls=s["scls"])
    # exit item 13: the learning records accepted as stale (the S-CLS records only with the R2b entries)
    keys = [key for key, _path, kind in LEARNING_PROVENANCE if kind in R2A_KINDS or r2b]
    out["stale"] = learning_a7_accepted({k: records.get(k) for k in keys}, current_modules, reasons)
    return out


# ------------------------------------------------------------------ S-CLS caches of code round R2b (answer C1)

#: s4: the three S-CLS models (tag -> input size; the half-split model reads the primary 800 px)
SCLS_TAG_SIZES: Mapping[str, int] = MappingProxyType({"800": 800, "400": 400, "half": 800})
#: the kinds and names scripts/x_scls.py and sarscreen.xnet write (tests/test_x_scls_verify.py checks them)
SCLS_STORE_KIND, SCLS_CLEANUP_KIND = "scls_core_store", "scls_cleanup"
SCLS_WEIGHTS_KIND, SCLS_SCORES_KIND = "scls_weights", "scls_half"
SCLS_AUC_FORMAT = "x_scls auc log 1"
SCLS_SCORES_ARRAY = "scores"
SCLS_CORE_FILE = "x_scls_cores.u8"
SCLS_C11_REASON = "googlenet_absent"  # code round R2c, F2: C11 is in force only when the GoogLeNet file is absent
SCLS_CHECKPOINTS: Tuple[str, ...] = tuple(f"x_scls_{t}_last.pt" for t in SCLS_TAG_SIZES)
R2B_KINDS: Tuple[str, ...] = (
    ("scls_backbone",) + tuple(f"scls_{w}_{t}" for t in SCLS_TAG_SIZES for w in ("weights", "auc", "record"))
    + ("c11_record", "scls_d2_scores_record", SCLS_SCORES_KIND))
_PTH_PREFIX_RE = re.compile(r"-([0-9a-f]{8})\.pth$")


def core_file_event(events: Optional[Sequence[object]]) -> Optional[dict]:
    """B6: the scls_core_store record of the temporary core file still in place: the last record that built a
    file store, unless an scls_cleanup record moved a core file to the Trash after it (None then, or without
    one)."""
    out = None
    for e in events or []:
        if not isinstance(e, Mapping):
            continue
        if e.get("kind") == SCLS_STORE_KIND and e.get("choice") == "file" and not e.get("reopened"):
            out = e
        elif e.get("kind") == SCLS_CLEANUP_KIND and e.get("what") in ("core_file", "partial_core_file"):
            out = None
    return dict(out) if out is not None else None


def _hex64(v) -> bool:
    return isinstance(v, str) and bool(_HEX64_RE.match(v))


def _auc_log_problems(raw: bytes, rec: Mapping[str, object], tag: str, c11: Mapping[str, object]) -> List[str]:
    """The per-epoch AUC log of one model against its record: one AUC per epoch, the chosen epoch the earliest
    maximum (B4) and equal to the record's, and the same tag, size, architecture, backbone, split and weights."""
    try:
        log = json.loads(raw.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        return ["not ASCII JSON"]
    if not isinstance(log, Mapping) or log.get("format") != SCLS_AUC_FORMAT:
        return [f"not an AUC log of format {SCLS_AUC_FORMAT!r}"]
    aucs = log.get("aucs")
    if not isinstance(aucs, list) or not aucs or not all(
            isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) for a in aucs):
        return ["holds no finite per-epoch AUC"]
    out = []
    n = rec.get("epochs_completed")
    if not (len(aucs) == log.get("epochs") == n == rec.get("epochs")):
        out.append("does not hold one AUC for every epoch of the record")
    best = aucs.index(max(aucs)) + 1  # B4: the maximum validation AUC, ties to the earliest epoch
    if log.get("best_epoch") != best or rec.get("best_epoch") != best:
        out.append(f"the chosen epoch is not the earliest maximum AUC (epoch {best}) or differs from the record")
    if log.get("best_auc") != aucs[best - 1] or rec.get("best_auc") != aucs[best - 1]:
        out.append("the chosen AUC differs from the AUC of the chosen epoch or from the record")
    if aucs != rec.get("aucs"):
        out.append("its AUCs differ from the record's")
    if (log.get("tag"), log.get("size"), log.get("arch")) != (tag, rec.get("size"), c11.get("arch")):
        out.append("names another tag, size or architecture")
    if log.get("weights_sha256") != (rec.get("weights") or {}).get("sha256"):
        out.append("names other weights")
    if (log.get("split") or {}).get("sha256") != (rec.get("split") or {}).get("sha256"):
        out.append("names another split")
    if (log.get("backbone") or {}).get("sha256") != (c11.get("chosen") or {}).get("sha256"):
        out.append("names another backbone")
    return out


def _r1_cells(r1_reader: Optional[FolderReader], cache_records: Optional[Mapping[str, Mapping[str, object]]],
              sid: str) -> Tuple[Optional[np.ndarray], List[str]]:
    """The unit mask of a scene from its validity cache, with the grid (R, C) of its geometry cache, both with
    the SHA-256 of their records (None and a problem otherwise)."""
    if r1_reader is None or cache_records is None:
        return None, ["no R1 cache reader: the cell grid cannot be checked"]
    loaded = {}
    for kind in ("geometry", "validity"):
        name = scene_cache_name(sid, kind)
        rec = cache_records.get(name)
        if not isinstance(rec, Mapping) or not r1_reader.exists(name) or r1_reader.sha256(name) != rec.get("sha256"):
            return None, [f"{name} is missing or differs from its record: the cell grid cannot be checked"]
        loaded[kind] = r1_reader.load_npz(name)[0]
    grid = np.asarray(loaded["geometry"]["grid"]).reshape(-1)
    mask = np.asarray(loaded["validity"]["unit_mask"], dtype=bool)
    if grid.size != 6 or mask.shape != (int(grid[4]), int(grid[5])):
        return None, [f"the validity cache of {sid} does not have the cell grid of its geometry cache"]
    return mask, []


def _c11_scope_ok(c11: Mapping[str, object]) -> bool:
    """C11 scope (code round R2c, F2): in force exactly when the GoogLeNet file was absent from the source folder
    (googlenet_failure {"reason": "googlenet_absent"} and the GoogLeNet file facts "present" False); not in force
    means the GoogLeNet file was present and prefix-matching, with no failure."""
    files = c11.get("files") if isinstance(c11.get("files"), Mapping) else {}
    g = [v for k, v in files.items() if str(k).startswith("googlenet-")]
    if len(g) != 1 or not isinstance(g[0], Mapping):
        return False
    if c11.get("in_force") is True:
        return c11.get("googlenet_failure") == {"reason": SCLS_C11_REASON} and g[0].get("present") is False
    return (c11.get("in_force") is False and c11.get("googlenet_failure") is None and g[0].get("present") is True
            and g[0].get("prefix_ok") is True)


def verify_scls(entries: Sequence[object], reader: "LearningReader", *, d_order: Sequence[str],
                records: Mapping[str, Optional[Mapping[str, object]]], events: Sequence[object],
                load_scls: "Callable[[Path, str, str, str], Mapping[str, object]]",
                r1_reader: Optional[FolderReader], current_modules: Mapping[str, Optional[str]],
                reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
                cache_records: Optional[Mapping[str, Mapping[str, object]]] = None) -> dict:
    """verify --stage learning, round R2b (answer C1, plan section 7 and exit checklist item 12) on the R2b
    entries of x_cachelist.required_caches.

    records: phase1 records by key (c11, scls_800, scls_400, scls_half, scls_d2_scores, detector_training);
    events: the phase1 events (the B6 store and cleanup records). Checks the c11 record (C11 in force iff the
    architecture is ResNet-50, the chosen file is the frozen name with its B17 prefix, and the C11 scope of code
    round R2c: in force exactly when the GoogLeNet file was absent, ``_c11_scope_ok``) and the backbone copy
    (SHA-256, loads strictly: ``load_scls(path, sha256, "backbone", arch)``); per model the weights (SHA-256 of
    the record, ``load_scls(path, sha256, "weights", arch)`` loads them strictly into the architecture of the c11
    record, with the tag, size and meta of the record), the per-epoch AUC log (SHA-256, one AUC per epoch, the
    chosen epoch), the record's split (one full split for 800 and 400 px, the half split on D1), units, backbone,
    detector chain, A7 provenance (kind scls_weights) and A6 inputs; the D2 score record (half weights, exactly
    the D2 scenes, A7 kind scls_half, A6) and per D2 scene scls_half.npz (SHA-256 and provenance of the record,
    float64 (R, C) of the scene's cell grid, finite exactly at the units and NaN elsewhere, meta); no scene outside
    D2 holds scls_half.npz; the B6 store choice logged and a temporary core file, if used, moved to the Trash with
    its record, with no core file or resume checkpoint left; every S-CLS record and store record names one
    cores SHA-256 (B6, B14). Returns {"ok", "problems", "files", "records", "scls"}."""
    entries = tuple(entries)
    for e in entries:
        if getattr(e, "stage", None) != "learning" or getattr(e, "round", None) != "R2b" \
                or getattr(e, "kind", None) not in R2B_KINDS:
            raise ValueError(f"entry {getattr(e, 'path', e)!r} is not an S-CLS cache of round R2b")
    by_kind = {e.kind: e for e in entries if e.kind != SCLS_SCORES_KIND}
    d = [_check_id(s) for s in d_order]
    sets = d_sets(d)
    d1, d2 = sets["D1"], sets["D2"]
    problems: List[str] = []
    files: Dict[str, dict] = {}

    def note(name: str, probs: List[str], **extra) -> None:
        files[name] = {"ok": not probs, "problems": list(probs), **extra}
        problems.extend(f"{name}: {x}" for x in probs)

    keys = ("c11",) + tuple(f"scls_{t}" for t in SCLS_TAG_SIZES) + ("scls_d2_scores",)
    rec_state = {k: isinstance(records.get(k), Mapping) for k in keys}
    problems.extend(f"phase1.{k}: missing" for k, ok in rec_state.items() if not ok)
    c11 = dict(records.get("c11") or {})
    arch = c11.get("arch")
    chosen = c11.get("chosen") if isinstance(c11.get("chosen"), Mapping) else {}
    bsha = chosen.get("sha256")
    cross: List[str] = []
    # the c11 record and the backbone copy (s4, C11, B17)
    e = by_kind.get("scls_backbone")
    if e is not None:
        pr: List[str] = []
        name = e.path.rsplit("/", 1)[-1]
        info: Mapping[str, object] = {}
        if c11:
            if not isinstance(c11.get("in_force"), bool) or arch != ("resnet50" if c11["in_force"] else "googlenet"):
                pr.append("the c11 record's architecture does not follow C11 (ResNet-50 exactly when in force)")
            m = _PTH_PREFIX_RE.search(name)
            if chosen.get("name") != name or chosen.get("file") != e.path:
                pr.append("the c11 record names another backbone file than the frozen list")
            if not _hex64(bsha) or m is None or bsha[:8] != m.group(1):
                pr.append("the c11 record's SHA-256 does not start with the prefix of the file name (B17)")
            elif (c11.get("files") or {}).get(name, {}).get("sha256") != bsha:
                pr.append("the c11 record's file facts name another SHA-256")
            if not _c11_scope_ok(c11):
                pr.append("the c11 record does not follow the C11 scope (in force exactly when the GoogLeNet file "
                          "was absent from the source folder, reason googlenet_absent; R2c F2)")
        if not _hex64(bsha):
            pr.append("no SHA-256 in the c11 record")
        elif not reader.exists(e.path):
            pr.append("missing")
        elif reader.sha256(e.path) != bsha:
            pr.append("SHA-256 differs from the c11 record")
        else:
            try:
                info = dict(load_scls(reader.path(e.path), bsha, "backbone", str(arch)))
            except Exception as ex:  # noqa: BLE001  (a backbone that does not load is a problem, not a crash)
                pr.append(f"does not load strictly into its architecture ({type(ex).__name__})")
            if info and (info.get("arch") != arch or info.get("n_outputs") != 1):
                pr.append(f"loads as {info.get('arch')} with {info.get('n_outputs')} outputs, not {arch} with one")
        note(e.path, pr, model={k: info.get(k) for k in ("arch", "n_outputs")} if info else None)
    # the three models: weights, AUC logs and records
    wsha_det = ((records.get("detector_training") or {}).get("frozen") or {}).get("sha256")
    models = {}
    cores_shas: List[object] = []  # B6, B14: one set of cores serves the three models and the D2 scores
    for tag, size in SCLS_TAG_SIZES.items():
        rec = dict(records.get(f"scls_{tag}") or {})
        wsha = (rec.get("weights") or {}).get("sha256")
        split = rec.get("split") if isinstance(rec.get("split"), Mapping) else {}
        units = (rec.get("units") or {}).get("sha256")
        scenes = d1 if tag == "half" else d
        we = by_kind.get(f"scls_weights_{tag}")
        if we is not None:
            pr, info = [], {}
            if not _hex64(wsha):
                pr.append(f"no SHA-256 in phase1.scls_{tag}")
            elif not reader.exists(we.path):
                pr.append("missing")
            elif reader.sha256(we.path) != wsha:
                pr.append(f"SHA-256 differs from phase1.scls_{tag}")
            else:
                try:
                    info = dict(load_scls(reader.path(we.path), wsha, "weights", str(arch)))
                except Exception as ex:  # noqa: BLE001
                    pr.append(f"does not load strictly into its architecture ({type(ex).__name__})")
            if info:
                meta = info.get("meta") if isinstance(info.get("meta"), Mapping) else {}
                if (info.get("arch"), info.get("tag"), info.get("size"), info.get("n_outputs")) != (arch, tag, size, 1):
                    pr.append(f"loads as {info.get('arch')} {info.get('tag')} at {info.get('size')} px with "
                              f"{info.get('n_outputs')} outputs, not {arch} {tag} at {size} px with one (c11 record)")
                if (meta.get("best_epoch"), meta.get("split_sha256"), meta.get("units_sha256"),
                        (meta.get("backbone") or {}).get("sha256")) != (rec.get("best_epoch"), split.get("sha256"),
                                                                        units, bsha):
                    pr.append("its meta names another epoch, split, units or backbone than the records")
                role = "half" if tag == "half" else "full"
                if meta.get("split_role") != role or meta.get("split_scenes") != scenes:
                    pr.append("its meta names another split role or other split scenes")
            note(we.path, pr, model={k: info.get(k) for k in ("arch", "tag", "size", "n_outputs")} if info else None)
        ae = by_kind.get(f"scls_auc_{tag}")
        if ae is not None:
            pr = []
            if not reader.exists(ae.path):
                pr.append("missing")
            else:
                raw = reader.read_bytes(ae.path)
                if xrun.sha256_bytes(raw) != (rec.get("auc_log") or {}).get("sha256"):
                    pr.append(f"SHA-256 differs from phase1.scls_{tag}")
                pr += _auc_log_problems(raw, rec, tag, c11)
            note(ae.path, pr)
        if rec:
            k = f"phase1.scls_{tag}"
            if (rec.get("arch"), rec.get("c11"), rec.get("size")) != (arch, c11.get("in_force"), size):
                cross.append(f"{k} names another architecture, C11 state or size than the c11 record and s4")
            if rec.get("backbone") != {"file": chosen.get("file"), "sha256": bsha}:
                cross.append(f"{k} names another backbone than the c11 record")
            if split.get("role") != ("half" if tag == "half" else "full") or split.get("scenes") != scenes \
                    or split.get("units_sha256") != units:
                cross.append(f"{k}: the split is not the {'D1-only half' if tag == 'half' else 'full'} split of its "
                             f"units (B1, critique R5)")
            if (rec.get("core_store") or {}).get("choice") not in ("memory", "file"):
                cross.append(f"{k} does not log the B6 store choice")
            cores_shas.append((rec.get("core_store") or {}).get("cores_sha256"))
            if wsha_det and (rec.get("chain") or {}).get("detector_weights_sha256") != wsha_det:
                cross.append(f"{k} names other detector weights than the training record (B16)")
            bad = learning_a7_refused(rec.get("provenance"), SCLS_WEIGHTS_KIND, current_modules, reasons)
            if bad:
                problems.append(f"{k}: producing modules changed since without a logged reason (A7): {bad}")
            if cache_records is not None:
                st = stale_inputs(rec.get("inputs"), cache_records)
                if st:
                    problems.append(f"{k}: computed from R1 caches that changed since: {st}")
        models[tag] = {"weights_sha256": wsha, "size": rec.get("size"), "best_epoch": rec.get("best_epoch"),
                       "best_auc": rec.get("best_auc"), "units_sha256": units, "split_sha256": split.get("sha256")}
    if models["800"]["split_sha256"] != models["400"]["split_sha256"]:
        cross.append("the 800 and 400 px models were trained on different splits (one split serves both, B1)")
    # the D2 scores (s4: the half-split model only, on the D2 units)
    scores = dict(records.get("scls_d2_scores") or {})
    half_sha = models["half"]["weights_sha256"]
    usha = {m["units_sha256"] for m in models.values()} | ({scores.get("units_sha256")} if scores else set())
    if len(usha) != 1:
        cross.append("the S-CLS records name different units")
    if scores:
        if (scores.get("weights") or {}).get("sha256") != half_sha or scores.get("tag") != "half":
            cross.append("phase1.scls_d2_scores belongs to other weights than the half-split model")
        if list(scores.get("d2") or []) != d2 or sorted(scores.get("scenes") or {}) != sorted(d2):
            cross.append("phase1.scls_d2_scores does not hold exactly the D2 scenes")
        if (scores.get("core_store") or {}).get("choice") not in ("memory", "file"):
            cross.append("phase1.scls_d2_scores does not log the B6 store choice")
        cores_shas.append((scores.get("core_store") or {}).get("cores_sha256"))
        bad = learning_a7_refused(scores.get("provenance"), SCLS_SCORES_KIND, current_modules, reasons)
        if bad:
            problems.append(f"phase1.scls_d2_scores: producing modules changed since without a logged reason (A7): "
                            f"{bad}")
        if cache_records is not None:
            st = stale_inputs(scores.get("inputs"), cache_records)
            if st:
                problems.append(f"phase1.scls_d2_scores: computed from R1 caches that changed since: {st}")
    n_scored = 0
    for e in entries:
        if e.kind != SCLS_SCORES_KIND:
            continue
        sid, pr = e.scene, []
        want = (scores.get("scenes") or {}).get(sid) or {}
        if not reader.exists(e.path):
            pr.append("missing")
        else:
            if reader.sha256(e.path) != want.get("sha256"):
                pr.append("SHA-256 differs from phase1.scls_d2_scores")
            try:
                arrays, meta = reader.load_npz(e.path)
            except Exception as ex:  # noqa: BLE001
                arrays, meta = None, {}
                pr.append(f"does not load ({type(ex).__name__})")
            if arrays is not None:
                meta = dict(meta)
                prov = meta.pop("provenance", None)
                if prov != scores.get("provenance"):
                    pr.append("provenance differs from phase1.scls_d2_scores")
                bad = learning_a7_refused(prov, SCLS_SCORES_KIND, current_modules, reasons)
                if bad:
                    pr.append(f"producing modules changed since without a logged reason (A7): {bad}")
                if (meta.get("scene"), meta.get("kind"), meta.get("tag"), meta.get("size"), meta.get("weights_sha256"),
                        meta.get("units_sha256")) != (sid, SCLS_SCORES_KIND, "half", 800, half_sha,
                                                      models["half"]["units_sha256"]):
                    pr.append("its meta names another scene, kind, model, size, weights or units")
                s = arrays.get(SCLS_SCORES_ARRAY)
                mask, mp = _r1_cells(r1_reader, cache_records, sid)
                pr += mp
                if set(arrays) != {SCLS_SCORES_ARRAY} or s is None or s.dtype != np.float64 or s.ndim != 2:
                    pr.append("does not hold one float64 (R, C) score grid")
                elif mask is not None:
                    if s.shape != mask.shape:
                        pr.append(f"has shape {s.shape}, not the cell grid {mask.shape} of the scene")
                    else:
                        if not np.isfinite(s[mask]).all():
                            pr.append("a unit has no finite score")
                        if not np.isnan(s[~mask]).all():
                            pr.append("a cell that is not a unit has a value other than NaN")
                        if (want.get("shape"), want.get("n_units"), want.get("n_finite")) != (
                                list(mask.shape), int(mask.sum()), int(mask.sum())):
                            pr.append("phase1.scls_d2_scores names another shape or unit count")
                        n_scored += int(mask.sum())
        note(e.path, pr)
    for sid in reader.scenes_with(f"{SCLS_SCORES_KIND}.npz"):
        if sid not in d2:
            problems.append(f"{xrun.CACHE_ROOT_REL}/{sid}/{SCLS_SCORES_KIND}.npz: a scene outside D2 holds S-CLS "
                            f"scores ({'D1' if sid in d1 else 'not in D'}; only D2 is scored, s4)")
    # B6: the store choice logged and a temporary core file, if used, moved to the Trash with its record
    stores = [x for x in events or [] if isinstance(x, Mapping) and x.get("kind") == SCLS_STORE_KIND]
    moved = [x for x in events or [] if isinstance(x, Mapping) and x.get("kind") == SCLS_CLEANUP_KIND
             and x.get("what") == "core_file" and str(x.get("moved_to") or "").startswith("Trash/")]
    if not stores:
        problems.append("no scls_core_store record: the B6 store choice is not logged")
    if len(set(cores_shas) | {x.get("cores_sha256") for x in stores}) > 1:
        cross.append("the S-CLS records and store records name different cores (one set of cores serves the three "
                     "models and the D2 scores, B6 and B14)")
    if core_file_event(events) is not None or (any(x.get("choice") == "file" for x in stores) and not moved):
        problems.append("the temporary core file was not moved to the Trash with an scls_cleanup record (B6)")
    for name in (SCLS_CORE_FILE,) + SCLS_CHECKPOINTS:
        if reader.present(f"{xrun.SCLS_TMP_ROOT_REL}/{name}"):
            problems.append(f"{xrun.SCLS_TMP_ROOT_REL}/{name} is still in cache/ (B6 and B14 move it to the Trash)")
    problems.extend(f"cross: {x}" for x in cross)
    listed = {"c11": {"in_force": c11.get("in_force"), "arch": arch, "backbone_sha256": bsha},
              "models": models, "d2_scores": {"scenes": sorted(scores.get("scenes") or {}), "n_units": n_scored},
              "core_store": {"choices": sorted({str(x.get("choice")) for x in stores}),
                             "core_file_moved": bool(moved)}}
    return {"ok": not problems, "problems": problems, "files": files, "records": rec_state, "scls": listed}


__all__ = [
    "ABLATION_CELLS", "ASSEMBLY_GROUPINGS", "ASSEMBLY_SCREENS", "C2XScene", "Disagreement", "F_OFF_STATUSES",
    "FolderReader", "GROUP_B_STATUSES", "Item7Recompute", "LAYOUT", "LEARNING_ROUNDS", "LearningReader",
    "R2A_KINDS", "R2B_KINDS", "OFFICIAL_STATUSES", "QUICKLOOK_LAYERS", "SCLS_AUC_FORMAT", "SCLS_CHECKPOINTS",
    "SCLS_C11_REASON", "SCLS_CLEANUP_KIND", "SCLS_CORE_FILE", "SCLS_SCORES_ARRAY", "SCLS_SCORES_KIND",
    "SCLS_STORE_KIND", "SCLS_TAG_SIZES", "SCLS_WEIGHTS_KIND", "core_file_event", "verify_scls",
    "B16_SCLS_KEYS", "G2_FAILED_KEY", "G2_FAILED_REASONS", "c10_chain_complete", "g2_failed_problems", "g2_failing",
    "g2_identity",
    "SCENE_KINDS", "SCORE_KEYS", "STATISTICS", "STRIP_CHECK_MAX_DIFF", "VARIANTS", "YOLO11S_ARCHITECTURE",
    "LEARNING_PROVENANCE",
    "assembly_check", "bmax_cache", "bmax_from_cache", "c2x_criterion_i", "c2x_criterion_ii", "c2x_decide",
    "c2x_scene_from_caches", "c2x_statistics", "cfar_cells_cache", "cfar_result_from_cache", "check_cache",
    "contours_from_cache", "cx3_of", "d_sets", "d_unit_table", "expected_shapes", "g0x_item", "g1_record",
    "geometry_cache", "geometry_from_cache", "group_result_from_cache", "groups_cache", "item15_record",
    "item7_compare", "item7_completion", "item7_pending", "item7_recompute", "item7_state", "item8_compare",
    "item8_completion", "item8_recompute", "item9_compare", "label_totals_compare", "label_totals_of",
    "label_unit_index", "labels_cache", "labels_from_cache", "landmask_cache", "landmasks_from_cache",
    "learning_a7_accepted", "learning_a7_refused",
    "member_entry", "official_cache", "official_compare", "official_from_cache", "official_unavailable_of",
    "png_bytes", "png_plane", "quicklook_name", "quicklook_planes", "scene_cache_name", "scene_record",
    "ship_on_land_counts", "stale_check", "strip_check", "v2_admissible_of", "validity_cache",
    "validity_from_cache", "verify_learning", "verify_p1", "yolo_label_problems",
]
