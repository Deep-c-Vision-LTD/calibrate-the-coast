"""The producing code of the R1 scene caches (code round R1 of xview3_dev/PHASE1_PLAN.md, P1-03; A7).

Everything that decides the content of an R1 scene cache lives here: the computations of pass A and pass B
on what the driver has read (the decode arguments, validity, the three land masks with one fill index, item
7 and the official land blocks, the block maxima, the label rows, the groups and the cell scores of the
chosen variant), the cache builders ``<kind>_cache`` -> (arrays, meta), the readers that turn a cache back
into the xtypes objects (pass B reads the pass-A caches through them), and the byte format of the .npz
files (``npz_bytes``).

xrun.CACHE_PRODUCERS (the producing modules recorded in every cache's provenance, A7) is this module, its
package imports (transitively) and the decode chain of xview3. The driver scripts/x_phase1.py only
locates, reads (through the gated loaders), compares, writes and logs; sarscreen.xphase1 (C2-X, item 8
completion, item 15, G1, the quicklooks and the verifier) and sarscreen.xrun (records, disk guard, atomic
writes, provenance) only read the caches. So a later round may change the driver, the verifier or the run
helpers without making a cache stale; a change here, or in a module this one imports, makes every R1 cache
stale until it is recomputed while D is on disk or a logged reason covers it (x_phase1.py stale-reason).

This module opens no file, imports no script and none of sarscreen.xrun, sarscreen.xphase1 or
sarscreen.xcalibrate (tests/test_xrun.py checks it). Rule version 4.0.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from types import MappingProxyType
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import rule_v3, rule_v4, seamask, xcfar, xg0x, xlabels, xmask, xview3
from .xtypes import (AlignmentResult, BathyRaster, CfarResult, GroupResult, SceneGeometry, SceneLabels,
                     ValidityGrid)


# ------------------------------------------------------------------ constants of the R1 scene caches

RULE_VERSION = rule_v4.RULE_VERSION


LAYOUT = "xphase1 R1 layout 1"  # metadata "layout" of every R1 scene cache written with these builders


VARIANTS: Tuple[str, ...] = rule_v3.VARIANT_ORDER


STATISTICS: Tuple[str, ...] = rule_v3.CFAR_STATISTICS


SCORE_KEYS: Tuple[str, ...] = tuple(rule_v3.CFAR_SCREEN_OF_STATISTIC[k] for k in STATISTICS)


#: official.npz "status": "used" (rule B primary), "not_used_cx3" (C-X3 "misaligned" or "extent", blocks kept,
#: A14), "unavailable" (C-X3 "missing" or "crs", or "extent" without a usable geotransform)
OFFICIAL_STATUSES = ("used", "not_used_cx3", "unavailable")


#: groups.npz "group_b_status": "primary" (not C-X3), "not_primary" (C-X3 with official blocks, A14 and A15),
#: "unavailable" (no official blocks)
GROUP_B_STATUSES = ("primary", "not_primary", "unavailable")


F_OFF_STATUSES = ("computed", "unavailable_cx3")


_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


# ------------------------------------------------------------------ small helpers


def _plain(x):
    """Plain JSON values exactly as a log holds them (xg0x.jsonable, then a JSON round trip)."""
    return json.loads(json.dumps(xg0x.jsonable(x), sort_keys=True, allow_nan=False))


def _check_id(value, what: str = "scene ID") -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"{what} {value!r} is not a plain name")
    return value


def _check_bool(value, what: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{what} must be True or False")
    return value


def _meta(kind: str, geom: SceneGeometry, **extra) -> dict:
    out = {"cache_kind": kind, "layout": LAYOUT, "scene_id": geom.scene_id, "rule_version": RULE_VERSION}
    out.update(extra)
    return out


def _blk(geom: SceneGeometry) -> Tuple[int, int]:
    return (geom.block_rows, geom.block_cols)


def _cell(geom: SceneGeometry) -> Tuple[int, int]:
    return (geom.R, geom.C)


# ------------------------------------------------------------------ geometry


def geometry_cache(geom: SceneGeometry) -> Tuple[Dict[str, np.ndarray], dict]:
    """geometry.npz: size (H, W), grid (Hp, Wp, Hp/16, Wp/16, R, C), cell_block (800, 16), the VV
    geotransform, the EPSG code and the footprint; metadata split and region (A14)."""
    if geom.geotransform is None or geom.epsg is None:
        raise ValueError("a D scene has a geotransform and an EPSG code (G0-X item 5)")
    fp = xview3.scene_footprint(geom)
    arrays = {"size": np.array([geom.H, geom.W], np.int64),
              "grid": np.array([geom.Hp, geom.Wp, geom.block_rows, geom.block_cols, geom.R, geom.C], np.int64),
              "cell_block": np.array([geom.unit, geom.block], np.int64),
              "geotransform": np.array([float(x) for x in geom.geotransform], np.float64),
              "epsg": np.array([int(geom.epsg)], np.int64),
              "footprint": np.array([float(x) for x in fp], np.float64)}
    return arrays, _meta("geometry", geom, split=geom.split, region=xview3.scene_region(fp),
                         n_cells=int(geom.R * geom.C))


def geometry_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> SceneGeometry:
    size = np.asarray(arrays["size"])
    cb = np.asarray(arrays["cell_block"])
    return SceneGeometry(scene_id=str(meta["scene_id"]), split=str(meta["split"]), H=int(size[0]), W=int(size[1]),
                         geotransform=tuple(float(x) for x in np.asarray(arrays["geotransform"])),
                         epsg=int(np.asarray(arrays["epsg"])[0]), unit=int(cb[0]), block=int(cb[1]))


# ------------------------------------------------------------------ validity


def validity_cache(geom: SceneGeometry, validity: ValidityGrid,
                   value_counts: Optional[Mapping[str, object]] = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """validity.npz: valid pixels per block, N, the unit mask and the raw resampling blocks; metadata the unit
    count and the decode value counts (compared with item 8 in pass A)."""
    vc = np.asarray(validity.valid_count)
    if vc.shape != _blk(geom) or not np.issubdtype(vc.dtype, np.integer) or vc.min() < 0 or vc.max() > 256:
        raise ValueError("valid_count must be integer counts 0..256 on the block grid")
    N = np.asarray(validity.N, dtype=bool)
    um = np.asarray(validity.unit_mask, dtype=bool)
    rb = np.asarray(validity.rblock_raw)
    if not np.array_equal(N, xview3.nodata_blocks(vc)):
        raise ValueError("N is not valid_count < 128")
    if not np.array_equal(um, xview3.unit_mask(N, geom)):
        raise ValueError("unit_mask is not the unit mask of N")
    if not np.array_equal(rb, xview3.resampling_blocks(geom)):
        raise ValueError("rblock_raw is not the section 1 resampling-block formula")
    arrays = {"valid_count": vc.astype(np.int32), "N": N, "unit_mask": um, "rblock_raw": rb.astype(np.int32)}
    return arrays, _meta("validity", geom, n_units=int(um.sum()),
                         value_counts=None if value_counts is None else _plain(value_counts))


def validity_from_cache(arrays: Mapping[str, np.ndarray]) -> ValidityGrid:
    return ValidityGrid(valid_count=np.asarray(arrays["valid_count"]), N=np.asarray(arrays["N"], dtype=bool),
                        unit_mask=np.asarray(arrays["unit_mask"], dtype=bool),
                        rblock_raw=np.asarray(arrays["rblock_raw"]))


# ------------------------------------------------------------------ landmask


def _available(c1: bool) -> Tuple[str, ...]:
    return tuple(v for v in VARIANTS if not (c1 and v == "V2"))


def landmask_cache(geom: SceneGeometry, masks: Mapping[str, "xmask.LandMaskV4"], *, c1: bool
                   ) -> Tuple[Dict[str, np.ndarray], dict]:
    """landmask.npz: L of every available variant (V1, V2 and V3; V1 and V3 under C1), kept after C2-X (A9),
    with the item 8 mask records (xg0x.item8_masks; every record holds the N blocks with 1 to 127 valid
    pixels). The masks of one scene share N."""
    _check_bool(c1, "c1")
    want = _available(c1)
    if set(masks) != set(want):
        raise ValueError(f"the D masks must be exactly {list(want)}; got {sorted(masks)}")
    records = xg0x.item8_masks(masks, c1, split=geom.split)
    N0 = np.asarray(masks[want[0]].N, dtype=bool)
    arrays = {}
    for v in want:
        m = masks[v]
        if not np.array_equal(np.asarray(m.N, dtype=bool), N0):
            raise ValueError("the masks of one scene must share N")
        L = np.asarray(m.L, dtype=bool)
        if L.shape != _blk(geom):
            raise ValueError(f"L of {v} has shape {L.shape}, expected the block grid {_blk(geom)}")
        arrays[f"L_{v}"] = L
    return arrays, _meta("landmask", geom, variants=list(want), c1=c1, item8_masks=_plain(records))


def landmasks_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> Dict[str, np.ndarray]:
    return {v: np.asarray(arrays[f"L_{v}"], dtype=bool) for v in meta["variants"]}


# ------------------------------------------------------------------ official land, contours and item 7


class Item7Recompute(NamedTuple):
    """G0-X item 7 recomputed in pass A (A1, A5) with the official land blocks of the scene."""

    result: "xg0x.G0XResult"
    status: Dict[str, Optional[bool]]
    official: Optional[np.ndarray]  # bool (BR, BC) where the blocks can be computed, else None
    official_status: str  # OFFICIAL_STATUSES
    official_note: Optional[str]
    alignment: Optional[AlignmentResult]
    cx3: bool
    cx3_reason: Optional[str]
    bathy_epsg: Optional[int]
    bathy_epsg_source: Optional[str]


def _gt_usable(gt) -> bool:
    if gt is None or len(gt) != 6:
        return False
    g = [float(x) for x in gt]
    return all(math.isfinite(x) for x in g) and g[1] * g[5] - g[2] * g[4] != 0.0


def item7_recompute(geom: SceneGeometry, bathy: Optional[BathyRaster], contours: Sequence[np.ndarray], *,
                    bathy_info: object = None, vv_info: object = None, owi: Optional[Mapping[str, object]] = None,
                    reader: str = xmask.PACKAGE_READER) -> Item7Recompute:
    """G0-X item 7 of one D scene, computed as x_g0x.check_scene does (xmask.bathy_status, the official land
    blocks and the contour alignment when the raster is usable, xg0x.item7_ancillary), with the contours of
    the scene's member of the validation shoreline archive. ``contours`` None raises ValueError: under A2 the
    member is read for every D scene and a missing member is a stop before this call. bathy_info, vv_info:
    the reader headers (EPSG code and epsg_source as G0-X logs them; without them, as in synthetic tests, the
    raster's EPSG code and no source). An undecidable CRS raises xmask.CrsUndecided (DEVIATIONS entry 21: a
    stop, never C-X3 "crs").

    The official land blocks are also computed for the C-X3 reason "extent" when the bathymetry geotransform
    is usable (P1-03 pass A step 12; A14: kept as "not used: C-X3"); "missing", "crs" and an "extent" raster
    without a usable geotransform give the "unavailable" marker (see the open question on the last case)."""
    if contours is None:
        raise ValueError("item 7 needs the contours of the scene's shoreline member (A2: a missing member stops "
                         "before item 7 is recomputed)")
    status = xmask.bathy_status(bathy, geom, bathy_info=bathy_info, vv_info=vv_info, reader=reader)
    if bathy_info is not None:
        b_epsg, b_src = getattr(bathy_info, "epsg", None), getattr(bathy_info, "epsg_source", None)
    else:
        b_epsg, b_src = (None if bathy is None or bathy.epsg is None else int(bathy.epsg)), None
    official = alignment = None
    if status["present"] and status["same_crs"] and status["covers"]:
        official = xmask.official_land_blocks(bathy, geom)
        alignment = xmask.contour_alignment(xmask.contour_vertices_xy(contours), official, geom)
    result = xg0x.item7_ancillary(status, alignment, owi, b_epsg, bathy_epsg_source=b_src, contours_available=True)
    if result.stops:
        raise ValueError(f"G0-X item 7 stops on recomputation: {result.details.get('reason')}")
    cx3, reason = xmask.cx3_status(status, alignment)
    note = None
    if cx3 and reason == "extent":
        if _gt_usable(bathy.geotransform):
            official = xmask.official_land_blocks(bathy, geom)
        else:
            note = "C-X3 extent: the bathymetry raster has no usable geotransform, so no official land block"
    elif cx3 and reason in ("missing", "crs"):
        note = f"C-X3 {reason}: no official land block"
    off_status = "unavailable" if official is None else ("not_used_cx3" if cx3 else "used")
    return Item7Recompute(result, dict(status), official, off_status, note, alignment, bool(cx3), reason,
                          b_epsg, b_src)


def _alignment_dict(al: Optional[AlignmentResult]) -> Optional[dict]:
    if al is None:
        return None
    return {"n_vertices_inside": int(al.n_vertices_inside), "n_boundary_blocks": int(al.n_boundary_blocks),
            "median_distance_m": None if al.median_distance_m is None else float(al.median_distance_m),
            "misaligned": bool(al.misaligned), "reason": al.reason}


def _contour_parts(contours: Sequence[np.ndarray]) -> List[np.ndarray]:
    if isinstance(contours, np.ndarray) or not isinstance(contours, (list, tuple)):
        raise ValueError("contours must be the list of (n, 2) arrays of the member as read")
    parts = []
    for k, c in enumerate(contours):
        a = np.asarray(c, dtype=np.float64)
        if a.size == 0:
            a = a.reshape(0, 2)
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError(f"contour {k} has shape {a.shape}; expected (n, 2) of (row, col)")
        if not np.isfinite(a).all():
            raise ValueError(f"contour {k} holds a non-finite vertex")
        parts.append(a)
    return parts


def member_entry(scene_id: str, present: bool, contours: Optional[Sequence[np.ndarray]],
                 geom: SceneGeometry) -> dict:
    """The per-scene shoreline member record of pass A (A2): presence, number of contours and vertices, and
    vertices inside the unpadded VV extent (0 <= col + 0.5 < W, 0 <= row + 0.5 < H, the alignment test's)."""
    _check_bool(present, "present")
    if not present:
        if contours is not None:
            raise ValueError("a missing member has no contours")
        return {"scene": scene_id, "present": False, "n_contours": None, "n_vertices": None, "n_inside": None}
    if contours is None:
        raise ValueError("a present member needs its contours (an empty list for an empty member)")
    parts = _contour_parts(contours)
    v = xmask.contour_vertices_xy(parts)
    inside = (v[:, 0] >= 0) & (v[:, 0] < geom.W) & (v[:, 1] >= 0) & (v[:, 1] < geom.H)
    return {"scene": scene_id, "present": True, "n_contours": len(parts), "n_vertices": int(v.shape[0]),
            "n_inside": int(inside.sum())}


def official_cache(geom: SceneGeometry, rec7: Item7Recompute, contours: Sequence[np.ndarray], *,
                   member_present: bool) -> Tuple[Dict[str, np.ndarray], dict]:
    """official.npz: the official land blocks (absent under the "unavailable" marker), the contour vertices
    as read ((row, col) in file order, one row per vertex) with the vertex count of each contour (A14), and
    the item 7 status, alignment, C-X3 flag and reason and the member record. A missing member raises
    ValueError (A2: a stop; no cache is written)."""
    _check_bool(member_present, "member_present")
    if not member_present:
        raise ValueError("A2: the scene has no member in the validation shoreline archive (a stop)")
    parts = _contour_parts(contours)
    rc = np.concatenate(parts, axis=0) if parts else np.zeros((0, 2), np.float64)
    arrays = {"contour_rc": rc.astype(np.float64),
              "contour_lengths": np.array([p.shape[0] for p in parts], dtype=np.int64)}
    if rec7.official is not None:
        off = np.asarray(rec7.official, dtype=bool)
        if off.shape != _blk(geom):
            raise ValueError(f"official land has shape {off.shape}, expected the block grid {_blk(geom)}")
        arrays["official"] = off
    unavailable = rec7.official_status == "unavailable"
    if rec7.official_status not in OFFICIAL_STATUSES or (rec7.official is None) != unavailable:
        raise ValueError("official status and blocks disagree")
    meta = _meta("official", geom, status=rec7.official_status, note=rec7.official_note, cx3=bool(rec7.cx3),
                 cx3_reason=rec7.cx3_reason, bathy_status=_plain(rec7.status), bathy_epsg=rec7.bathy_epsg,
                 alignment=_alignment_dict(rec7.alignment), member=member_entry(geom.scene_id, True, parts, geom))
    return arrays, meta


def contours_from_cache(arrays: Mapping[str, np.ndarray]) -> List[np.ndarray]:
    """The contours of official.npz as read: a list of float64 (n_i, 2) arrays of (row, col), file order."""
    rc = np.asarray(arrays["contour_rc"], dtype=np.float64)
    lengths = np.asarray(arrays["contour_lengths"], dtype=np.int64)
    if (lengths < 0).any() or int(lengths.sum()) != rc.shape[0]:
        raise ValueError("contour lengths do not add up to the cached vertices")
    out, start = [], 0
    for n in lengths.tolist():
        out.append(rc[start:start + n].copy())
        start += n
    return out


def official_from_cache(arrays: Mapping[str, np.ndarray]) -> Optional[np.ndarray]:
    return None if "official" not in arrays else np.asarray(arrays["official"], dtype=bool)


# ------------------------------------------------------------------ groups


def groups_cache(geom: SceneGeometry, gr: GroupResult, *, variant: str, official: Optional[np.ndarray]
                 ) -> Tuple[Dict[str, np.ndarray], dict]:
    """groups.npz of pass B (xmask.scene_groups with L of the chosen variant): the primary groups, rule A, the
    contour groups and f_land always; for a scene outside C-X3 the rule-B groups (primary) and f_off; for a
    C-X3 scene with official blocks (the pass-A cache, ``official``) the rule-B groups marked "not primary",
    which G1, C2-X, item 15 and every calibrated quantity never use (A14, A15), and no f_off (rule section 14).
    ``official`` must be the pass-A official land (or None under the "unavailable" marker)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if gr.group_contour is None:
        raise ValueError("every D scene has its contour list (A2), so the contour groups exist")
    if official is not None and gr.official_land is not None and not np.array_equal(gr.official_land, official):
        raise ValueError("the official land of scene_groups differs from the pass-A cache (an A5 stop)")
    arrays = {"group": np.asarray(gr.group, dtype=np.int8), "group_a": np.asarray(gr.group_a, dtype=np.int8),
              "group_contour": np.asarray(gr.group_contour, dtype=np.int8),
              "f_land": np.asarray(gr.f_land, dtype=np.float64)}
    if not gr.cx3:
        if gr.group_b is None or gr.f_off is None or official is None:
            raise ValueError("a scene outside C-X3 has rule-B groups, f_off and official land")
        arrays["group_b"] = np.asarray(gr.group_b, dtype=np.int8)
        arrays["f_off"] = np.asarray(gr.f_off, dtype=np.float64)
        gb, fo = "primary", "computed"
    else:
        if gr.group_b is not None or gr.f_off is not None:
            raise ValueError("a C-X3 GroupResult has no rule-B groups and no f_off")
        if official is not None:
            arrays["group_b"] = xmask.groups_rule_b(official, geom)
            gb = "not_primary"
        else:
            gb = "unavailable"
        fo = "unavailable_cx3"
    for k, v in arrays.items():
        if v.shape != _cell(geom):
            raise ValueError(f"{k} has shape {v.shape}, expected the cell grid {_cell(geom)}")
    return arrays, _meta("groups", geom, variant=variant, cx3=bool(gr.cx3), cx3_reason=gr.cx3_reason,
                         source=gr.source, group_b_status=gb, f_off_status=fo)


def group_result_from_cache(groups: Tuple[Mapping[str, np.ndarray], Mapping[str, object]],
                            official: Tuple[Mapping[str, np.ndarray], Mapping[str, object]]) -> GroupResult:
    """The GroupResult of xmask.scene_groups rebuilt from groups.npz and official.npz: group_b and f_off only
    for a scene outside C-X3 (the non-primary rule-B groups of a C-X3 scene stay in the cache), official_land
    where scene_groups computes it (the raster usable: outside C-X3 or C-X3 "misaligned")."""
    a, m = groups
    oa, om = official
    if m["cx3"] != om["cx3"] or m["cx3_reason"] != om["cx3_reason"]:
        raise ValueError("groups.npz and official.npz disagree on C-X3")
    cx3 = bool(m["cx3"])
    usable = (not cx3) or m["cx3_reason"] == "misaligned"
    al = om.get("alignment")
    return GroupResult(group=np.asarray(a["group"], dtype=np.int8), group_a=np.asarray(a["group_a"], dtype=np.int8),
                       group_b=np.asarray(a["group_b"], dtype=np.int8) if m["group_b_status"] == "primary" else None,
                       group_contour=np.asarray(a["group_contour"], dtype=np.int8),
                       f_land=np.asarray(a["f_land"], dtype=np.float64),
                       f_off=np.asarray(a["f_off"], dtype=np.float64) if m["f_off_status"] == "computed" else None,
                       official_land=official_from_cache(oa) if usable else None, source=str(m["source"]),
                       cx3=cx3, cx3_reason=m["cx3_reason"],
                       alignment=None if al is None else AlignmentResult(**al))


# ------------------------------------------------------------------ cfar_cells and bmax


def cfar_cells_cache(geom: SceneGeometry, cf: CfarResult, *, variant: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """cfar_cells.npz (xcfar.cfar_cells with L of the chosen variant, 800 px units): n_sea, n_vis, AK, no-sea,
    the visible blocks and the four S-CFAR score grids (A14)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    missing = [k for k in SCORE_KEYS if k not in cf.scores]
    if missing:
        raise ValueError(f"cfar_cells needs every S-CFAR score grid; missing {missing}")
    arrays = {"n_sea": np.asarray(cf.n_sea, dtype=np.int64), "n_vis": np.asarray(cf.n_vis, dtype=np.int64),
              "ak": np.asarray(cf.ak, dtype=bool), "no_sea": np.asarray(cf.no_sea, dtype=bool),
              "visible": np.asarray(cf.visible, dtype=bool)}
    arrays.update({f"score_{k}": np.asarray(cf.scores[k], dtype=np.float64) for k in SCORE_KEYS})
    for k, v in arrays.items():
        want = _blk(geom) if k == "visible" else _cell(geom)
        if v.shape != want:
            raise ValueError(f"{k} has shape {v.shape}, expected {want}")
    return arrays, _meta("cfar_cells", geom, variant=variant, cell_px=int(geom.unit), statistics=list(STATISTICS))


def bmax_cache(geom: SceneGeometry, bmax: Mapping[str, np.ndarray], *, strip_rows: int, halo: int, workers: int
               ) -> Tuple[Dict[str, np.ndarray], dict]:
    """bmax.npz: the block maxima of the four statistics (xcfar.block_max_x3), float32 (BR, BC), finite or
    -inf, every statistic with the finite pattern of "max"."""
    arrays = {}
    for k in STATISTICS:
        if k not in bmax:
            raise ValueError(f"bmax needs the statistic {k!r}")
        b = np.asarray(bmax[k])
        if b.dtype != np.float32 or b.shape != _blk(geom):
            raise ValueError(f"bmax[{k!r}] must be float32 on the block grid")
        arrays[f"bmax_{k}"] = b
    probs = _check_bmax(arrays, {}, geom)
    if probs:
        raise ValueError("; ".join(probs))
    return arrays, _meta("bmax", geom, statistics=list(STATISTICS), strip_rows=int(strip_rows), halo=int(halo),
                         workers=int(workers))


def bmax_from_cache(arrays: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(arrays[f"bmax_{k}"]) for k in STATISTICS}


def cfar_result_from_cache(cfar: Tuple[Mapping[str, np.ndarray], Mapping[str, object]],
                           bmax: Tuple[Mapping[str, np.ndarray], Mapping[str, object]],
                           L: np.ndarray, N: np.ndarray) -> CfarResult:
    """The CfarResult of xcfar.cfar_cells rebuilt from cfar_cells.npz and bmax.npz (E recomputed from L, N)."""
    a, _m = cfar
    E = seamask.exclusion_blocks(np.asarray(L, bool), np.asarray(N, bool))
    return CfarResult(bmax=bmax_from_cache(bmax[0]), E=E,
                      visible=np.asarray(a["visible"], dtype=bool), n_sea=np.asarray(a["n_sea"], dtype=np.int64),
                      n_vis=np.asarray(a["n_vis"], dtype=np.int64), ak=np.asarray(a["ak"], dtype=bool),
                      no_sea=np.asarray(a["no_sea"], dtype=bool),
                      scores={k: np.asarray(a[f"score_{k}"], dtype=np.float64) for k in SCORE_KEYS})


def _cell_sum(mask_blocks: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    f = geom.unit // geom.block
    return mask_blocks.reshape(geom.R, f, geom.C, f).sum(axis=(1, 3))


def _check_bmax(a, meta, geom) -> List[str]:
    out = []
    fin = np.isfinite(a["bmax_max"])
    for k in STATISTICS:
        b = a[f"bmax_{k}"]
        if np.isnan(b).any() or np.isposinf(b).any():
            out.append(f"bmax_{k} holds NaN or +inf")
        if not np.array_equal(np.isfinite(b), fin):
            out.append(f"bmax_{k} and bmax_max disagree on finite blocks")
    return out


# ------------------------------------------------------------------ labels


def label_unit_index(labels: SceneLabels, unit_mask: np.ndarray, geom: SceneGeometry) -> Tuple[np.ndarray, np.ndarray]:
    """(unit_index int64 (n,), cell_rc int64 (n, 2)) of the label rows: cell_rc = (row // 800, col // 800) for a
    position inside the raster (label errors 0, 3 and 4), -1 otherwise (errors 1 and 2); unit_index = the
    row-major index of the row's unit among the units of the scene for a row without label error, -1 for a
    label-error row."""
    um = np.asarray(unit_mask, dtype=bool)
    if um.shape != _cell(geom):
        raise ValueError(f"unit mask {um.shape} differs from the cell grid {_cell(geom)}")
    err = np.asarray(labels.error)
    inside = np.isin(err, (0, 3, 4))
    r, c = np.asarray(labels.row, np.int64), np.asarray(labels.col, np.int64)
    if inside.any() and (r[inside].min() < 0 or c[inside].min() < 0 or r[inside].max() >= geom.H
                         or c[inside].max() >= geom.W):
        raise ValueError("a label row without error 1 or 2 lies outside the raster")
    cr = np.where(inside, r // geom.unit, -1)
    cc = np.where(inside, c // geom.unit, -1)
    grid = np.full(um.shape, -1, dtype=np.int64)
    grid[um] = np.arange(int(um.sum()), dtype=np.int64)
    ok = err == 0
    ui = np.full(err.shape, -1, dtype=np.int64)
    ui[ok] = grid[cr[ok], cc[ok]]
    if (ui[ok] < 0).any():
        raise ValueError("a label row without error lies in a cell that is not a unit")
    return ui, np.column_stack((cr, cc)).astype(np.int64)


_LABEL_DTYPES = {"file_row": np.int64, "row": np.int64, "col": np.int64, "confidence": np.int8, "is_vessel": np.int8,
                 "manual": bool, "distance_km": np.float64, "lat": np.float64, "lon": np.float64, "error": np.int8}


def labels_cache(geom: SceneGeometry, labels: SceneLabels, unit_mask: np.ndarray) -> Tuple[Dict[str, np.ndarray], dict]:
    """labels.npz: every label row of the scene (all sets, LOW included; A14) as xlabels.label_arrays, with
    the unit index and the cell of each row (``label_unit_index``) and the per-set counts (R, C)."""
    if labels.scene_id != geom.scene_id:
        raise ValueError(f"labels of {labels.scene_id} passed for {geom.scene_id}")
    arrays = {}
    for k, v in xlabels.label_arrays(labels).items():
        if k in _LABEL_DTYPES:
            a = np.asarray(v)
            b = a.astype(_LABEL_DTYPES[k])
            if not np.array_equal(b, a, equal_nan=a.dtype.kind == "f"):
                raise ValueError(f"label array {k} does not fit {np.dtype(_LABEL_DTYPES[k])}")
            arrays[k] = b
        elif k.startswith("set_"):
            arrays[k] = np.asarray(v, dtype=bool)
        elif k.startswith("count_"):
            arrays[k] = np.asarray(v, dtype=np.int32)
        else:
            arrays[k] = np.asarray(v)
    ui, rc = label_unit_index(labels, unit_mask, geom)
    arrays["unit_index"], arrays["cell_rc"] = ui, rc
    err = np.asarray(labels.error)
    meta = _meta("labels", geom, n_rows=int(err.size), n_errors=int(np.count_nonzero(err)),
                 n_units=int(np.asarray(unit_mask, bool).sum()),
                 set_totals={k: int(np.asarray(labels.sets[k]).sum()) for k in xlabels.SET_KEYS},
                 error_counts={name: int(np.count_nonzero(err == code)) for code, name in xlabels.ERROR_NAMES.items()})
    return arrays, meta


def labels_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> SceneLabels:
    return xlabels.labels_from_arrays(str(meta["scene_id"]), arrays)


# ------------------------------------------------------------------ the computations of pass A and pass B

#: decode_scene arguments of pass A: both bands, one thread per band and the value counts of item 8, as the
#: G0-X checks decoded (the planes and counts do not depend on the thread count)
DECODE_KWARGS: Mapping[str, object] = MappingProxyType({"vv_only": False, "threads_per_band": 1,
                                                         "count_values": True})
LANDMASK_WORKERS = rule_v3.LANDMASK_MEDIAN_WORKERS  # 4 (rule section 8.9)
CFAR_STRIP_ROWS = rule_v3.CFAR_STRIP_ROWS  # 1,600 rows (rule section 4)
CFAR_HALO = rule_v3.CFAR_HALO  # 32 rows
CFAR_WORKERS = rule_v3.CFAR_WORKERS  # 10 threads
PASS_A_KINDS: Tuple[str, ...] = ("geometry", "validity", "landmask", "official", "bmax", "labels")
PASS_B_KINDS: Tuple[str, ...] = ("groups", "cfar_cells")


def scene_validity(dec: "xview3.DecodedScene", geom: SceneGeometry) -> ValidityGrid:
    """Pass A step 4: valid pixels per block, N and the unit mask of the prepared VV plane
    (xview3.validity_grid, exactly as the G0-X checks computed item 8)."""
    return xview3.validity_grid(dec.vv, geom)


def _grey(dec: "xview3.DecodedScene", validity: ValidityGrid, geom: SceneGeometry, variant: str) -> np.ndarray:
    planes = {"vv": dec.vv, "vh": dec.vh}
    names, weights = xmask.variant_source(variant, vv_only=False)
    return xmask.grey_values(xview3.block_sums([planes[n] for n in names], weights, geom), validity.valid_count)


def scene_masks(dec: "xview3.DecodedScene", validity: ValidityGrid, geom: SceneGeometry, *,
                workers: int = LANDMASK_WORKERS) -> Dict[str, "xmask.LandMaskV4"]:
    """Pass A steps 5 and 6: the grey values of the mean source (shared by V1 and V3) and of the VH source,
    the nearest-valid fill index computed once from N, then land_mask_v4 for V1, V2 and V3 with that index
    (D is outside contingent C1)."""
    a_mean = _grey(dec, validity, geom, "V1")
    a_vh = _grey(dec, validity, geom, "V2")
    grey = {"V1": a_mean, "V2": a_vh, "V3": a_mean}
    N = np.asarray(validity.N, dtype=bool)
    fill = None if N.all() else xmask.nearest_valid_index(N)
    return {v: xmask.land_mask_v4(grey[v], N, v, workers=workers, fill_index=fill, c1=False,
                                  valid_count=validity.valid_count) for v in VARIANTS}


def item7_of_scene(geom: SceneGeometry, bathy: Optional[BathyRaster], contours: Sequence[np.ndarray],
                   infos: Mapping[str, object], owi: Optional[Mapping[str, object]]) -> Item7Recompute:
    """Pass A step 7 and 8 (and pass B step 1): item 7 with the official land blocks, from the bathymetry,
    the scene's contours and the reader headers of bathymetry.tif and VV_dB.tif (``item7_recompute``)."""
    return item7_recompute(geom, bathy, contours, bathy_info=infos.get("bathymetry"), vv_info=infos.get("vv"),
                           owi=owi)


def scene_bmax(dec: "xview3.DecodedScene", geom: SceneGeometry, *, strip_rows: int = CFAR_STRIP_ROWS
               ) -> Dict[str, np.ndarray]:
    """Pass A step 9: the block maxima of the primary statistic, VV only, VH only and the dB-domain J
    (xcfar.block_max_x3; 1,600-row strips, 32-row halo, 10 threads). ``strip_rows`` = 800 is the log-only
    strip check of A13, never a cache."""
    return xcfar.block_max_x3(dec.vv, dec.vh, geom, strip_rows=strip_rows, halo=CFAR_HALO, workers=CFAR_WORKERS)


def scene_label_rows(df, scene_id: str, geom: SceneGeometry, dec: "xview3.DecodedScene",
                     validity: ValidityGrid) -> SceneLabels:
    """Pass A step 10: the label rows of the scene (all sets, LOW included) with the VV plane and the unit
    mask (xlabels.scene_labels)."""
    return xlabels.scene_labels(xlabels.rows_of_scene(df, scene_id), geom, dec.vv, validity.unit_mask)


def pass_a_caches(geom: SceneGeometry, validity: ValidityGrid, value_counts: Optional[Mapping[str, object]],
                  masks: Mapping[str, "xmask.LandMaskV4"], rec7: Item7Recompute, contours: Sequence[np.ndarray],
                  bmax: Mapping[str, np.ndarray], labels: SceneLabels) -> Dict[str, Tuple[Dict[str, np.ndarray], dict]]:
    """Pass A step 12: the six pass-A caches of one scene, {kind: (arrays, meta)} in PASS_A_KINDS order
    (built before anything is written, so a scene that cannot be cached writes nothing)."""
    return {"geometry": geometry_cache(geom),
            "validity": validity_cache(geom, validity, value_counts),
            "landmask": landmask_cache(geom, masks, c1=False),
            "official": official_cache(geom, rec7, contours, member_present=True),
            "bmax": bmax_cache(geom, bmax, strip_rows=CFAR_STRIP_ROWS, halo=CFAR_HALO, workers=CFAR_WORKERS),
            "labels": labels_cache(geom, labels, validity.unit_mask)}


class PassB(NamedTuple):
    """Pass B of one scene: L of the chosen variant, the groups, the validity read back and the cell scores."""

    L: np.ndarray
    groups: GroupResult
    validity: ValidityGrid
    cfar: CfarResult


def pass_b_compute(geom: SceneGeometry, caches: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]],
                   chosen: str, bathy: Optional[BathyRaster], contours: Sequence[np.ndarray],
                   infos: Mapping[str, object]) -> PassB:
    """Pass B steps 2 and 4: xmask.scene_groups with L of the chosen variant (read from the landmask cache),
    the bathymetry and contours read again and the reader headers; xcfar.cfar_cells with the cached block
    maxima, that L and the cached N."""
    if chosen not in VARIANTS:
        raise ValueError(f"unknown variant {chosen!r}")
    L = landmasks_from_cache(*caches["landmask"])[chosen]
    gr = xmask.scene_groups(geom, L, bathy, contours, bathy_info=infos.get("bathymetry"), vv_info=infos.get("vv"))
    val = validity_from_cache(caches["validity"][0])
    cf = xcfar.cfar_cells(bmax_from_cache(caches["bmax"][0]), L, val.N, geom)
    return PassB(L, gr, val, cf)


def pass_b_caches(geom: SceneGeometry, pb: PassB, chosen: str, official: Optional[np.ndarray]
                  ) -> Dict[str, Tuple[Dict[str, np.ndarray], dict]]:
    """Pass B steps 3 and 4: the groups and cell-score caches of one scene (official: the pass-A blocks)."""
    return {"groups": groups_cache(geom, pb.groups, variant=chosen, official=official),
            "cfar_cells": cfar_cells_cache(geom, pb.cfar, variant=chosen)}


# ------------------------------------------------------------------ the byte format of a cache file

_ARRAY_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RESERVED_ARRAYS: Tuple[str, ...] = (xview3.META_KEY, "allow_pickle", "file")


def npz_bytes(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> bytes:
    """The bytes of an .npz in the format of xview3.save_cache (arrays plus the JSON metadata string under
    xview3.META_KEY, no pickle), deterministic: arrays in name order, metadata last, fixed zip timestamps,
    stored entries. Equal content gives equal bytes (the identical-content resume of a write-once cache)."""
    if not isinstance(meta, Mapping):
        raise TypeError("meta must be a mapping")
    clean = {}
    for k, v in arrays.items():
        if not isinstance(k, str) or not _ARRAY_NAME_RE.match(k) or k in RESERVED_ARRAYS:
            raise ValueError(f"array name {k!r} is not allowed (reserved: {RESERVED_ARRAYS})")
        a = np.asarray(v)
        if a.dtype.hasobject:
            raise TypeError(f"cache array {k!r} has dtype object (pickle is never used)")
        clean[k] = a
    text = json.dumps(xg0x.jsonable(meta), sort_keys=True, allow_nan=False)
    entries = [(k, clean[k]) for k in sorted(clean)] + [(xview3.META_KEY, np.array([text]))]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, a in entries:
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o644 << 16
            member = io.BytesIO()
            np.lib.format.write_array(member, a, allow_pickle=False)
            zf.writestr(zi, member.getvalue())
    return buf.getvalue()
