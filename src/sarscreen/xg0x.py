"""G0-X items 1 to 15 of rule version 4.0 as pure functions with their pre-declared consequences.

ANALYSIS_RULE_v4.md section 12 (G0-X items), section 1 (pass = items 2 to 5; acquisition, received,
accepted, replacement), section 14 (contingents C1, C5, C-X1, C-X3) and AMENDMENT_2.md gap choices G8
(consequences), G9 (manual source), G19 (T-label checks), G28 (stops) and G33 (shoreline archives).
Version 4.0 (Amendment 3) changes only item 8: it also logs the floor share, the -45 dB VH share with
the integer counts of C2-X, the near-floor and single-channel floor shares, and the land-mask
quantities per scene and variant (``item8_logged``); the pooled D value s_VH is computed from those
counts by ``xmask.vh_clip0_share`` and logged once for D by scripts/x_g0x.py.

Every function returns a ``G0XResult`` whose ``consequence`` is the one the rule assigns:

======== ============================================================== ==========================
Item     Check                                                          Consequence on failure
======== ============================================================== ==========================
1        list counts 50 and 150, unique IDs, no ID in both lists        "stop" (before the draw)
2        SHA-1 of the streamed tarball equals the manifest value        "restream", then "replace"
3        VV_dB.tif and VH_dB.tif present (VV only under C1)             "replace"
4        VV and VH: equal shape, geotransform and CRS (not under C1)    "replace" (C1: ``c1_status``)
5        pixel size within 1% of 10 m, WGS 84 / UTM EPSG               "replace"
6        package reader scope and decode                                "C-X1" (stop, author)
7        bathymetry present, same CRS, covers, aligned with contours    "C-X3" (scene stays)
8        data type, no-data, value shares, cells, units, AK, region     "log"
9        SHA-1 of label files and shoreline archives                    "redownload", then "stop"
10       confidence and is_vessel values; source values logged          "stop"
11       box share, 9999.99 placeholder count                           "log"
12       label errors per split (log); completeness of the scene join   "log"; join: "stop"
13       coordinate check, larger convention share >= 95%               "stop" (implementation check)
14       share of ships within 5 px of a cell border                    "log"
15       ship-bearing no-sea units per region and group                 "log"
======== ============================================================== ==========================

Consequences: "none" (passed), "log" (log only), "pending" (cannot be decided from the inputs given;
run again with them), "restream", "redownload", "replace" (the scene is replaced by the next position
of its split order, section 1), "C1", "C-X1" (stop: the author decides about tifffile and
imagecodecs), "C-X3" (the scene stays; its groups come from its contour file), "stop" (stop and ask the
author; G0-X item 13 allows the pre-declared implementation check, section 0.2).

Two checks go beyond the literal item text, both as stops (review of 7 Dec 2026): G0-X item 7 stops
when the bathymetry raster has no EPSG code that the package reader can map (an unknown code is not
evidence of another CRS, so C-X3 "crs" would be a guess; review MAJOR 5), and the join of label rows
to scenes (s2.1, exact ``scene_id``) stops when a label scene ID equals a manifest ID only after strip
and lower-casing or when an accepted scene has no label row (review MAJOR 6; reported under item 12).

Only ``item9_file_hash`` (reads bytes; a hash gate suffices) and ``append_scene_result`` (appends one
line to the results file the downloader reads) touch files; both take a keyword-only ``gate``
(``xroot.LOADERS``, test 19). Everything else is pure.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import geotiff, rule_v3, rule_v4, xlabels, xmask
from .xroot import Gate
from .xtypes import AlignmentResult, SceneGeometry, SceneLabels, ValidityGrid
from .xview3 import POWER_OVERFLOW_DB, SceneFiles

G0X_LOG_NAME = "g0x_scene_results.jsonl"  # <dest>/g0x_scene_results.jsonl (scripts/x_download.G0X_LOG_NAME)
ITEMS = tuple(range(1, 16))
PASS_ITEMS = (3, 4, 5)  # s1: a scene passes G0-X if it passes items 2 to 5; item 2 is decided by the downloader
CONSEQUENCES = ("none", "log", "pending", "restream", "redownload", "replace", "C1", "C-X1", "C-X3", "stop")
STOP_CONSEQUENCES = ("stop", "C-X1")  # the analysis halts (s0.2); C-X1 waits for the author's decision
SAMPLE_FORMAT_IEEE = 3  # TIFF SampleFormat 3 = IEEE floating point (G0-X 6 "IEEE float samples")
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
C1_POSITIONS = rule_v3.D_SIZE  # C1: "none of the first 20 IDs of the validation order passes both items"
KIND_SHA1 = MappingProxyType({"label": rule_v3.LABEL_FILE_SHA1, "shoreline": rule_v3.SHORELINE_ARCHIVE_SHA1})


@dataclass(frozen=True)
class G0XResult:
    """One G0-X check. passed: True, False, or None for a log-only or undecided check. check names a
    sub-check of an item ("" for the item itself; "label_join" and "c1" otherwise)."""

    item: int
    passed: Optional[bool]
    consequence: str
    details: Mapping[str, object] = field(default_factory=dict)
    check: str = ""

    def __post_init__(self) -> None:
        if self.item not in ITEMS:
            raise ValueError(f"G0-X item {self.item!r} is not one of 1 to 15")
        if self.consequence not in CONSEQUENCES:
            raise ValueError(f"unknown consequence {self.consequence!r}")
        if self.passed is True and self.consequence not in ("none", "log"):
            raise ValueError("a passed check has consequence none or log")
        if self.passed is None and self.consequence not in ("log", "pending"):
            raise ValueError("an undecided check has consequence log or pending")
        if self.passed is False and self.consequence in ("none", "log", "pending"):
            raise ValueError("a failed check needs a consequence")

    @property
    def stops(self) -> bool:
        return self.consequence in STOP_CONSEQUENCES

    def to_dict(self) -> dict:
        return {"item": self.item, "check": self.check, "passed": self.passed, "consequence": self.consequence,
                "details": jsonable(self.details)}


def jsonable(x):
    """Plain JSON types: numpy scalars and arrays, tuples, Paths (name only) and mappings converted;
    non-finite floats as the strings "inf", "-inf" and "nan" (json allow_nan=False safe)."""
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        seq = sorted(x) if isinstance(x, (set, frozenset)) else x
        return [jsonable(v) for v in seq]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else ("nan" if v != v else ("inf" if v > 0 else "-inf"))
    if isinstance(x, Path):
        return x.name
    if x is None or isinstance(x, str):
        return x
    return str(x)


def _r(item: int, passed: Optional[bool], fail: str, details: Mapping[str, object], check: str = "",
       ok: str = "none") -> G0XResult:
    return G0XResult(item=item, passed=passed, consequence=ok if passed else fail, details=details, check=check)


# ------------------------------------------------------------------ item 1 (download lists, before the draw)


def item1_lists(validation_ids: Sequence[str], public_ids: Sequence[str]) -> G0XResult:
    """G0-X 1: the validation list holds 50 entries and the public list 150, with unique IDs and no ID
    in both lists; otherwise stop and ask the author before the draw (AMD2 G8)."""
    v, p = [str(s) for s in validation_ids], [str(s) for s in public_ids]
    dup = {"validation": sorted({s for s in v if v.count(s) > 1}), "public": sorted({s for s in p if p.count(s) > 1})}
    both = sorted(set(v) & set(p))
    counts = {"validation": len(v), "public": len(p)}
    expected = dict(rule_v3.LIST_COUNTS)
    ok = counts == expected and not dup["validation"] and not dup["public"] and not both
    return _r(1, ok, "stop", {"counts": counts, "expected": expected, "duplicates": dup, "in_both": both})


# ------------------------------------------------------------------ items 2 to 5 (per scene, integrity)


def item2_stream_sha1(stream_sha1s: Sequence[str], expected_sha1: str) -> G0XResult:
    """G0-X 2 (decided in scripts/x_download.py; this is its rule as a function): the SHA-1 values of
    the completed streams of a scene, in order. The latest equal to the manifest value: passed. One
    mismatch and no further stream: "restream" (one re-stream allowed, s1). Two mismatches: the scene
    is not received and is replaced."""
    exp = str(expected_sha1).lower()
    seen = [str(s).lower() for s in stream_sha1s]
    if not seen:
        raise ValueError("no completed stream")
    if len(seen) > rule_v3.SHA1_STREAMS_MAX:
        raise ValueError(f"at most {rule_v3.SHA1_STREAMS_MAX} completed streams per scene (one re-stream)")
    mism = sum(1 for s in seen if s != exp)
    d = {"streams": len(seen), "mismatches": mism}
    if seen[-1] == exp:
        return G0XResult(2, True, "none", d)  # received (a first mismatch may precede it)
    return G0XResult(2, False, "restream" if mism < rule_v3.SHA1_STREAMS_MAX else "replace", d)


def item3_files(files: SceneFiles, vv_only: bool = False) -> G0XResult:
    """G0-X 3: VV_dB.tif and VH_dB.tif are present (``xview3.SceneFiles``; VV only under contingent
    C1). Failure: the scene is replaced (s1, contingent C1 for the systematic case)."""
    need = ("vv",) if vv_only else ("vv", "vh")
    missing = [rule_v3.SCENE_FILES[k] for k in need if getattr(files, k) is None]
    return _r(3, not missing, "replace", {"missing": missing, "vv_only": bool(vv_only)})


def item4_alignment(vv: Optional[geotiff.TiffInfo], vh: Optional[geotiff.TiffInfo],
                    vv_only: bool = False) -> G0XResult:
    """G0-X 4: VV and VH have equal shape, equal geotransform (the six values, exactly) and equal CRS
    (EPSG code; the reader exposes the CRS as EPSG only, INTERFACES open point 8). Not applied under
    contingent C1. Failure: the scene is replaced (``c1_status`` decides the systematic case)."""
    if vv_only:
        return _r(4, True, "replace", {"applied": False, "reason": "contingent C1 (VV only)"})
    if vv is None or vh is None:
        raise ValueError("item 4 needs both headers (item 3 decides a missing raster)")
    shape = (vv.height, vv.width) == (vh.height, vh.width)
    gt = vv.geotransform is not None and vh.geotransform is not None and tuple(vv.geotransform) == tuple(vh.geotransform)
    crs = vv.epsg is not None and vh.epsg is not None and int(vv.epsg) == int(vh.epsg)
    d = {"applied": True, "equal_shape": shape, "equal_geotransform": gt, "equal_crs": crs,
         "shape_vv": (vv.height, vv.width), "shape_vh": (vh.height, vh.width), "epsg_vv": vv.epsg, "epsg_vh": vh.epsg}
    return _r(4, shape and gt and crs, "replace", d)


def _utm(epsg: Optional[int]) -> bool:
    return epsg is not None and any(lo <= int(epsg) <= hi for lo, hi in rule_v3.UTM_EPSG_RANGES)


def item5_pixel_crs(vv: geotiff.TiffInfo) -> G0XResult:
    """G0-X 5: the pixel size is within 1% of 10 m in both axes (pixel sizes = column norms of the
    geotransform matrix, hypot(gt[1], gt[4]) and hypot(gt[2], gt[5]), INTERFACES open point 9) and the
    CRS is a WGS 84 / UTM zone (EPSG 32601 to 32660 or 32701 to 32760). Failure, including a raster
    without a geotransform or an EPSG code: the scene is replaced (AMD2 G8, G28)."""
    gt = vv.geotransform
    tol = rule_v3.G0X_PIXEL_SIZE_REL_TOL * rule_v3.PIXEL_SIZE_M
    if gt is None:
        sizes, size_ok = None, False
    else:
        sizes = (math.hypot(gt[1], gt[4]), math.hypot(gt[2], gt[5]))
        size_ok = all(math.isfinite(s) and abs(s - rule_v3.PIXEL_SIZE_M) <= tol for s in sizes)
    crs_ok = _utm(vv.epsg)
    return _r(5, size_ok and crs_ok, "replace", {"pixel_size_m": sizes, "size_ok": size_ok, "epsg": vv.epsg,
                                                 "epsg_source": vv.epsg_source, "utm": crs_ok})


# ------------------------------------------------------------------ item 6 (reader scope, contingent C-X1)


def scope_problems(info: geotiff.TiffInfo) -> List[str]:
    """Reasons why a raster lies outside the literal G0-X 6 scope (empty list: inside): compression
    none or deflate (1, 8, 32946), predictor 1, 2 or 3, IEEE float samples of 16 or 32 bits, and a
    variant the package reader decodes (``geotiff.unsupported_reason``). TIFF or BigTIFF and strips or
    tiles are what the header parser accepts. PackBits (32773), which the reader can decode, lies
    outside the literal scope (INTERFACES open point 7)."""
    out = []
    if info.compression not in rule_v3.READER_SCOPE_COMPRESSIONS:
        out.append(f"compression {info.compression}")
    if info.predictor not in rule_v3.READER_SCOPE_PREDICTORS:
        out.append(f"predictor {info.predictor}")
    if info.sample_format != SAMPLE_FORMAT_IEEE or info.bits_per_sample not in rule_v3.READER_SCOPE_FLOAT_BITS:
        out.append(f"samples: format {info.sample_format}, {info.bits_per_sample} bits (IEEE float 16 or 32 needed)")
    reason = geotiff.unsupported_reason(info)
    if reason is not None:
        out.append(f"package reader: {reason}")
    return out


def _header_record(info: geotiff.TiffInfo) -> dict:
    return {"bigtiff": info.bigtiff, "layout": info.layout, "compression": info.compression,
            "predictor": info.predictor, "sample_format": info.sample_format, "bits": info.bits_per_sample,
            "nodata": info.nodata}


def item6_reader(infos: Mapping[str, geotiff.TiffInfo], decode_errors: Optional[Mapping[str, str]] = None,
                 header_errors: Optional[Mapping[str, str]] = None, vv_only: bool = False) -> G0XResult:
    """G0-X 6: the package reader decodes both planes (literal scope of ``scope_problems``, a header
    that parses, and no decode error). The bathymetry raster, which the analysis decodes too, is held
    to the same scope (C-X1: "If the package reader cannot decode a raster within the scope of G0-X item
    6 ... stop"). Failure: contingent C-X1 (stop; the author decides whether to approve tifffile and
    imagecodecs). The scene is not replaced (s1: item 6 leads to C-X1)."""
    keys = ["vv"] if vv_only else ["vv", "vh"]
    if "bathymetry" in infos or "bathymetry" in (header_errors or {}) or "bathymetry" in (decode_errors or {}):
        keys.append("bathymetry")
    rasters: Dict[str, dict] = {}
    ok = True
    for k in keys:
        rec: Dict[str, object] = {}
        problems: List[str] = []
        herr = (header_errors or {}).get(k)
        if herr is not None:
            problems.append(f"header: {herr}")
        elif k in infos:
            rec.update(_header_record(infos[k]))
            problems += scope_problems(infos[k])
        else:
            problems.append("no header (raster absent)")
        derr = (decode_errors or {}).get(k)
        if derr is not None:
            problems.append(f"decode: {derr}")
        rec["problems"] = problems
        rasters[k] = rec
        ok = ok and not problems
    return _r(6, ok, "C-X1", {"rasters": rasters, "vv_only": bool(vv_only)})


# ------------------------------------------------------------------ item 7 (ancillary rasters, contingent C-X3)


def item7_ancillary(status: Mapping[str, Optional[bool]], alignment: Optional[AlignmentResult],
                    owi: Optional[Mapping[str, object]], bathy_epsg: Optional[int] = None, *,
                    bathy_epsg_source: Optional[str] = None, contours_available: bool = True,
                    crs_undecided: Optional[str] = None) -> G0XResult:
    """G0-X 7: ``bathymetry.tif`` is present, has the VV raster's CRS, covers the VV extent to within
    one bathymetry pixel and is aligned with the shoreline contour file (status from
    ``xmask.bathy_status``, alignment from ``xmask.contour_alignment``); otherwise contingent C-X3 for
    the scene (the scene stays; reason from ``xmask.cx3_status``). The presence and value counts of
    ``owiMask.tif`` are logged (no rule depends on them).

    A present raster whose EPSG code the reader cannot map (``bathy_epsg`` None) stops: an unknown code
    is not evidence of another CRS (review MAJOR 5). crs_undecided: the message of the
    ``xmask.CrsUndecided`` that ``xmask.bathy_status`` raised for this scene (it names the reader and
    the EPSG code, ``epsg_source`` and GeoKeys of both rasters); the item then stops with that message
    as its reason, and status holds the presence only ({"present": True, "same_crs": None, "covers":
    None}; a raster that is absent cannot be undecided, ValueError). With a usable raster but no
    contour list given (``contours_available`` False) the alignment part is "pending"."""
    present = bool(status.get("present"))
    d: Dict[str, object] = {"status": dict(status), "bathy_epsg": bathy_epsg, "bathy_epsg_source": bathy_epsg_source,
                            "owi": owi if owi is not None else {"present": False}}
    if alignment is not None:
        d["alignment"] = {"n_vertices_inside": alignment.n_vertices_inside,
                          "n_boundary_blocks": alignment.n_boundary_blocks,
                          "median_distance_m": alignment.median_distance_m, "misaligned": alignment.misaligned,
                          "reason": alignment.reason}
    if crs_undecided is not None:
        if not present:
            raise ValueError("item 7: an undecided CRS needs a present bathymetry raster")
        d["reason"] = str(crs_undecided)
        return G0XResult(7, False, "stop", d)
    if present and bathy_epsg is None:
        d["reason"] = ("bathymetry.tif has no EPSG code the package reader can map: not evidence of another CRS; "
                       "check the reader and ask the author")
        return G0XResult(7, False, "stop", d)
    usable = present and bool(status.get("same_crs")) and bool(status.get("covers"))
    if usable and alignment is None:
        if contours_available:
            raise ValueError("item 7 needs the C-X3 alignment test when the bathymetry raster is usable")
        d["reason"] = "alignment with the shoreline contour file not yet tested (no contour list given)"
        return G0XResult(7, None, "pending", d)
    cx3, reason = xmask.cx3_status(status, alignment)
    d["cx3"], d["cx3_reason"] = bool(cx3), reason
    return _r(7, not cx3, "C-X3", d)


# ------------------------------------------------------------------ item 8 (logged only)


def _share(n, total) -> Optional[float]:
    return float(n) / float(total) if total else None


# G0-X 8 [A3]: integer counts of xview3.decode_scene(count_values=True) logged with their shares, so that
# s_VH of C2-X can be recomputed exactly after the D rasters are removed. The VH counts are absent under C1.
ITEM8_COUNTS = ("n_pixels", "n_valid", "n_floor")
ITEM8_VH_COUNTS = ("n_vh_le_45", "n_near_floor", "n_vv_only_floor", "n_vh_only_floor")
# share name -> (numerator count, denominator count); the denominators follow the rule text of item 8
ITEM8_SHARES = MappingProxyType({"floor": ("n_floor", "n_pixels"), "vh_le_45": ("n_vh_le_45", "n_valid"),
                                 "near_floor": ("n_near_floor", "n_pixels"),
                                 "vv_only_floor": ("n_vv_only_floor", "n_valid"),
                                 "vh_only_floor": ("n_vh_only_floor", "n_valid")})
LANDMASK_VARIANTS = ("V1", "V2", "V3")


def _int_count(v, name: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"G0-X item 8: {name} must be an integer count, got {type(v).__name__}")
    if int(v) < 0:
        raise ValueError(f"G0-X item 8: {name} is negative")
    return int(v)


def item8_counts(value_counts: Optional[Mapping[str, object]]) -> Tuple[Optional[dict], Optional[dict]]:
    """(counts, shares) of G0-X item 8 [A3] from the top-level integer counts of ``value_counts``
    (``xview3.decode_scene(count_values=True)``). counts holds n_pixels, n_valid and n_floor and, when VH
    was read (a "vh" band record is present; not under contingent C1), n_vh_le_45, n_near_floor,
    n_vv_only_floor and n_vh_only_floor. shares (``ITEM8_SHARES``): floor = n_floor / n_pixels; with VH,
    vh_le_45 = n_vh_le_45 / n_valid, near_floor = n_near_floor / n_pixels, vv_only_floor =
    n_vv_only_floor / n_valid and vh_only_floor = n_vh_only_floor / n_valid (None when the denominator is
    0). (None, None) without value counts (the decode failed). A VH band without its counts, a count
    that is not an integer, or VH counts without a VH band raise ValueError."""
    if value_counts is None:
        return None, None
    vh = isinstance(value_counts.get("vh"), Mapping)
    names = ITEM8_COUNTS + (ITEM8_VH_COUNTS if vh else ())
    missing = [n for n in names if n not in value_counts]
    if missing:
        raise ValueError(f"G0-X item 8: the value counts lack {', '.join(missing)} (decode with count_values=True "
                         f"under rule version 4.0)")
    if not vh and any(n in value_counts for n in ITEM8_VH_COUNTS):
        raise ValueError("G0-X item 8: VH counts without a VH band record")
    counts = {n: _int_count(value_counts[n], n) for n in names}
    if counts["n_valid"] > counts["n_pixels"] or counts["n_floor"] > counts["n_pixels"]:
        raise ValueError("G0-X item 8: a count exceeds n_pixels")
    shares = {k: _share(counts[a], counts[b]) for k, (a, b) in ITEM8_SHARES.items() if a in counts}
    return counts, shares


def item8_masks(masks: Optional[Mapping[str, object]], c1: bool, *, split: str,
                chosen: Optional[str] = None) -> Optional[Dict[str, dict]]:
    """The per-variant land-mask records of G0-X item 8 [A3] (``xmask.LandMaskV4.log_record``), or None
    while the masks do not exist yet. Under contingent C1 V2 is unavailable (ValueError if given) and
    every record must carry c1.

    The set of variants follows rule section 12 item 8 ("every available variant on D, the chosen
    variant on T") and section 3 C2-X ("the variant chosen on D, which is the only variant computed for
    T"): for the validation split (D) the masks must be exactly the available variants (V1, V2 and V3;
    V1 and V3 under C1) and chosen must be None; for the public split (T) chosen (the variant C2-X chose
    on D) is required and the masks must be exactly {chosen}. Every record must hold the number of
    blocks of N with 1 to 127 valid pixels (``land_mask_v4(..., valid_count=...)``): a mask made without
    valid_count (n_partial None) raises ValueError."""
    if masks is None:
        return None
    if split not in rule_v3.SPLITS:
        raise ValueError(f"G0-X item 8: split {split!r} is not one of {rule_v3.SPLITS}")
    available = tuple(v for v in LANDMASK_VARIANTS if not (c1 and v == "V2"))
    if split == rule_v3.D_SPLIT:
        if chosen is not None:
            raise ValueError("G0-X item 8: chosen is for T scenes only (on D every available variant is logged)")
        want = set(available)
    else:
        if chosen not in available:
            raise ValueError(f"G0-X item 8: a T scene needs the variant chosen on D (one of {available}), got "
                             f"{chosen!r}")
        want = {chosen}
    out: Dict[str, dict] = {}
    for v, m in masks.items():
        if v not in LANDMASK_VARIANTS:
            raise ValueError(f"G0-X item 8: unknown land-mask variant {v!r}")
        if getattr(m, "variant", None) != v or not callable(getattr(m, "log_record", None)):
            raise ValueError(f"G0-X item 8: the mask given for {v} is not a LandMaskV4 of that variant")
        if c1 and v == "V2":
            raise ValueError("G0-X item 8: V2 is unavailable under contingent C1")
        if bool(getattr(m, "c1", False)) != bool(c1):
            raise ValueError(f"G0-X item 8: the {v} mask was made {'without' if c1 else 'under'} contingent C1, "
                             f"unlike the value counts")
        rec = m.log_record()
        if rec.get("n_partial") is None:
            raise ValueError(f"G0-X item 8: the {v} mask lacks the number of blocks of N with 1 to 127 valid "
                             f"pixels (make it with land_mask_v4(..., valid_count=...))")
        out[v] = rec
    if set(out) != want:
        raise ValueError(f"G0-X item 8: the {split} masks must be exactly {sorted(want)} (rule sections 3 and 12: "
                         f"every available variant on D, the chosen variant only on T); got {sorted(out)}")
    return out


def item8_logged(value_counts: Optional[Mapping[str, object]], geom: SceneGeometry, validity: Optional[ValidityGrid],
                 ak: Optional[np.ndarray], no_sea: Optional[np.ndarray], region: Optional[str],
                 footprint: Optional[Sequence[float]] = None, *,
                 masks: Optional[Mapping[str, object]] = None, chosen: Optional[str] = None) -> G0XResult:
    """G0-X 8 (logged only): data type and no-data value of each band; shares of pixels equal to
    -32768, non-finite, and valid but below -50 dB; the largest and smallest valid value per band, and
    whether the largest exceeds the float32 power range (``xview3.POWER_OVERFLOW_DB``, about 385 dB;
    S-CFAR scores such a value through its exact log-domain path and refuses only valid values above
    ``xcfar.MAX_VALID_DB`` = 65,504 dB);
    numbers of cells, units, AK units and no-sea units (None until the chosen land mask and S-CFAR
    exist, phase 1 after C2-X); the region (location IDs are logged once D and T are complete).

    [A3] Also, per scene (one value each, ``item8_counts``): "counts" (the integer counts n_pixels,
    n_valid, n_floor and, when VH is read, n_vh_le_45 = n_45 of C2-X, n_near_floor, n_vv_only_floor and
    n_vh_only_floor) and "shares" (floor share; with VH, the -45 dB VH share, the near-floor share and
    the two single-channel floor shares); "c1" is True when no VH band was read. Per scene and variant
    (masks: variant -> ``xmask.LandMaskV4``; every available variant on D, the chosen variant on T,
    whose name is passed as chosen; the split is geom.split; checked by ``item8_masks``):
    "land_mask", the records of ``item8_masks`` (eta, Otsu split k, T, mu_lo, mu_hi, c, w_hi, the three
    conditions, the empty reasons, the filled N blocks, the N blocks with 1 to 127 valid pixels and the
    land blocks); None and listed under "pending" until the masks exist. These quantities are logged
    only; apart from s_VH (computed from the counts of every accepted D scene, ``xmask.vh_clip0_share``),
    no code path may branch on them."""
    bands: Dict[str, dict] = {}
    for k, v in (value_counts or {}).items():
        if not isinstance(v, Mapping):
            continue
        n = v.get("n_pixels") or 0
        vmax = v.get("max_valid")
        bands[k] = {"dtype": v.get("dtype"), "nodata_tag": v.get("nodata_tag"), "n_pixels": n,
                    "share_nodata": _share(v.get("n_nodata", 0), n), "share_nonfinite": _share(v.get("n_nonfinite", 0), n),
                    "share_below_clip": _share(v.get("n_below_clip", 0), n), "max_valid": vmax,
                    "min_valid": v.get("min_valid"),
                    "max_valid_overflows_power": None if vmax is None else bool(vmax > POWER_OVERFLOW_DB)}
    d: Dict[str, object] = {"bands": bands, "n_valid": (value_counts or {}).get("n_valid"),
                            "n_cells": int(geom.R * geom.C), "region": region,
                            "footprint": None if footprint is None else [float(x) for x in footprint]}
    um = None if validity is None else np.asarray(validity.unit_mask, dtype=bool)
    d["n_units"] = None if um is None else int(um.sum())
    for name, arr in (("n_ak_units", ak), ("n_no_sea_units", no_sea)):
        if arr is None or um is None:
            d[name] = None
        else:
            a = np.asarray(arr, dtype=bool)
            if a.shape != um.shape:
                raise ValueError(f"{name}: shape {a.shape} differs from the cell grid {um.shape}")
            d[name] = int(np.count_nonzero(a & um))
    counts, shares = item8_counts(value_counts)
    c1 = None if value_counts is None else not isinstance(value_counts.get("vh"), Mapping)
    d["counts"], d["shares"], d["c1"] = counts, shares, c1
    if masks is not None and c1 is None:
        raise ValueError("G0-X item 8: land-mask records need the value counts of the scene")
    d["land_mask"] = item8_masks(masks, bool(c1), split=geom.split, chosen=chosen)
    d["rule_version"] = rule_v4.RULE_VERSION
    d["pending"] = [k for k in ("n_ak_units", "n_no_sea_units", "n_units", "land_mask") if d[k] is None]
    return G0XResult(8, None, "log", d)


# ------------------------------------------------------------------ item 9 (label files and shoreline archives)


def expected_sha1(kind: str, split: str) -> str:
    """The frozen G0-X 9 reference value: kind "label" (validation.csv, public.csv) or "shoreline"."""
    if kind not in KIND_SHA1:
        raise ValueError(f"kind {kind!r} is not one of {tuple(KIND_SHA1)}")
    if split not in rule_v3.SPLITS:
        raise ValueError(f"split {split!r} is not one of {rule_v3.SPLITS}")
    return KIND_SHA1[kind][split]


def item9_file_hash(path, expected_sha1: str, *, gate: Gate, attempt: int = 1) -> G0XResult:
    """G0-X 9: SHA-1 and SHA-256 of the bytes of a label file or shoreline archive (a "hash" gate
    suffices: allowed before the synthetic tests open the rail, DEVIATIONS.md entry 11). The SHA-1 must
    equal the frozen reference value; the SHA-256 is logged. ``attempt`` counts the downloads of this
    file (1 or 2): a mismatch at the first download is downloaded once more ("redownload"); a second
    mismatch: stop and ask the author (AMD2 G8, G28, G33)."""
    exp = str(expected_sha1).lower()
    if not SHA1_RE.match(exp):
        raise ValueError("expected SHA-1 must be 40 lower-case hex digits")
    if int(attempt) < 1:
        raise ValueError("attempt counts from 1")
    p = gate.check(path, purpose="hash")
    h1, h256 = hashlib.sha1(), hashlib.sha256()
    size = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h1.update(chunk)
            h256.update(chunk)
            size += len(chunk)
    got = h1.hexdigest()
    d = {"file": Path(os.fspath(p)).name, "bytes": size, "sha1": got, "sha256": h256.hexdigest(), "expected_sha1": exp,
         "attempt": int(attempt), "downloads_max": rule_v3.FILE_SHA1_DOWNLOADS_MAX}
    if got == exp:
        return G0XResult(9, True, "none", d)
    return G0XResult(9, False, "redownload" if int(attempt) < rule_v3.FILE_SHA1_DOWNLOADS_MAX else "stop", d)


# ------------------------------------------------------------------ items 10 to 14 (labels)


def item10_label_values(df: pd.DataFrame) -> G0XResult:
    """G0-X 10: ``confidence`` exactly in {HIGH, MEDIUM, LOW} and ``is_vessel`` in {True, False,
    missing} (``xlabels.label_value_report``); otherwise stop and ask the author. The values of
    ``source`` are logged with their counts; "manual_available" says whether the manual-only category
    (s2.7 (iii), G9) occurs in this file (loss (iii) is unavailable only if neither file has it)."""
    try:
        rep = xlabels.label_value_report(df)
    except xlabels.LabelValueError as e:
        return G0XResult(10, False, "stop", {"error": str(e)})
    return G0XResult(10, True, "none", rep)


def loss_iii_available(item10_results: Sequence[G0XResult]) -> bool:
    """s2.7 (iii), G0-X 10: available iff a row of either label file has the source "manual"."""
    return any(bool(r.details.get("manual_available")) for r in item10_results if r.item == 10 and r.passed)


def item11_label_summary(df: pd.DataFrame) -> G0XResult:
    """G0-X 11 (logged only): box share (box columns optional) and the 9999.99 placeholder count."""
    return G0XResult(11, None, "log", xlabels.label_file_summary(df))


def item12_label_join(df: pd.DataFrame, manifest_ids: Sequence[str], accepted_ids: Sequence[str]) -> G0XResult:
    """Completeness of the s2.1 join (exact scene_id) for one split, reported under G0-X 12: label rows
    per accepted scene are logged; a label scene ID that equals a manifest ID only after strip and
    lower-casing, or an accepted scene without a label row, stops (``xlabels.label_join_report``)."""
    rep = xlabels.label_join_report(df, manifest_ids, accepted_ids)
    return _r(12, bool(rep["ok"]), "stop", rep, check="label_join")


def item12_label_errors(labels: Sequence[SceneLabels], splits: Optional[Sequence[str]] = None) -> G0XResult:
    """G0-X 12 (logged): label errors of s2.1 per code, per scene and per split (excluded everywhere by
    ``xlabels.scene_labels``)."""
    return G0XResult(12, None, "log", xlabels.label_error_counts(labels, splits))


def item13_coordinates(residuals: Sequence[Mapping[str, np.ndarray]]) -> G0XResult:
    """G0-X 13 for one split (``xlabels.coordinate_residuals`` of its accepted scenes): the shares of
    rows with residual <= 3 px under the pixel-centre and the upper-left-corner conventions are logged;
    if the larger is below 95% (or no row can be checked), stop: check the reader, the geotransform
    handling and the projection code against their synthetic tests (an error found is fixed and the
    check re-run, s0.2; if none is found the analysis stays stopped)."""
    chk = xlabels.coordinate_check(residuals)
    return _r(13, bool(chk["ok"]), "stop", chk)


def item14_cell_border(labels: Sequence[SceneLabels], geoms: Sequence[SceneGeometry]) -> G0XResult:
    """G0-X 14 (logged): the share of ships within 5 px of a cell border, measured from the integer
    label position (``xlabels.near_cell_border``), per split (the scenes given) and per scene."""
    if len(labels) != len(geoms):
        raise ValueError("one geometry per scene")
    per: Dict[str, dict] = {}
    n_s = n_near = 0
    for lab, g in zip(labels, geoms):
        if lab.scene_id != g.scene_id:
            raise ValueError(f"labels of {lab.scene_id} paired with the geometry of {g.scene_id}")
        near = xlabels.near_cell_border(lab, g)
        per[lab.scene_id] = {"n_ships": int(near.size), "n_near": int(near.sum())}
        n_s += int(near.size)
        n_near += int(near.sum())
    return G0XResult(14, None, "log", {"n_ships": n_s, "n_near": n_near, "share": _share(n_near, n_s),
                                       "px": rule_v3.G0X_CELL_BORDER_PX, "per_scene": per})


# ------------------------------------------------------------------ item 15 (labels with masks or groups)


def item15_no_sea_ships(no_sea: np.ndarray, n_ships: np.ndarray, group: np.ndarray,
                        region_of_unit: np.ndarray) -> G0XResult:
    """G0-X 15 (logged): ship-bearing no-sea units (n_u >= 1 and no sea block, s3) and their ships,
    per region and per group (rule_v3.GROUP_OPEN, GROUP_COASTAL), from flat per-unit arrays of the
    scenes given (D in phase 1; T only after the data-access guard of s0.3 opens, G19)."""
    ns = np.asarray(no_sea, dtype=bool).ravel()
    n = np.asarray(n_ships).ravel()
    g = np.asarray(group).ravel()
    reg = np.asarray(region_of_unit).ravel()
    if not (ns.size == n.size == g.size == reg.size):
        raise ValueError("one value per unit in every array")
    if np.any(n < 0):
        raise ValueError("negative ship count")
    names = {rule_v3.GROUP_OPEN: "open_sea", rule_v3.GROUP_COASTAL: "coastal"}
    if not set(np.unique(g).tolist()) <= set(names):
        raise ValueError("group codes must be GROUP_OPEN or GROUP_COASTAL")
    sel = ns & (n >= 1)

    def tally(mask: np.ndarray) -> dict:
        m = sel & mask
        return {"units": int(m.sum()), "ships": int(n[m].sum())}

    per_group = {names[c]: tally(g == c) for c in sorted(names)}
    per_region = {str(r): tally(reg == r) for r in sorted(set(reg.tolist()))}
    cross = {str(r): {names[c]: tally((reg == r) & (g == c)) for c in sorted(names)} for r in sorted(set(reg.tolist()))}
    return G0XResult(15, None, "log", {"total": tally(np.ones_like(sel)), "per_group": per_group,
                                       "per_region": per_region, "per_region_group": cross,
                                       "n_units": int(ns.size)})


# ------------------------------------------------------------------ contingent C1 (systematic VH fault)


def c1_status(first_positions: Sequence[Optional[bool]]) -> G0XResult:
    """Contingent C1: whether each of the first 20 IDs of the validation order passed both items 3 and 4
    (True, False, or None while unknown: received without a result yet, or not yet received and not
    given up; a position that failed G0-X item 2 or was given up after transfer failures is False,
    ``c1_evidence``). Triggered ("C1") iff all 20 are known and none passed both; not triggered as
    soon as one passed; "pending" otherwise. Reported under item 4 (check "c1")."""
    vals = list(first_positions)[:C1_POSITIONS]
    d = {"n_known": sum(v is not None for v in vals), "n_passed": sum(v is True for v in vals), "n": len(vals)}
    if any(v is True for v in vals):
        return G0XResult(4, True, "none", d, check="c1")
    if len(vals) == C1_POSITIONS and all(v is False for v in vals):
        return G0XResult(4, False, "C1", d, check="c1")
    return G0XResult(4, None, "pending", d, check="c1")


# ------------------------------------------------------------------ scene result lines (read by x_download)


def scene_decided(results: Sequence[G0XResult]) -> bool:
    """Items 3 to 5 decide acceptance: decided iff one of them failed or all three passed."""
    by = {r.item: r for r in results if r.check == "" and r.item in PASS_ITEMS}
    if any(r.passed is False for r in by.values()):
        return True
    return all(i in by and by[i].passed is True for i in PASS_ITEMS)


def scene_result_line(scene_id: str, split: str, results: Sequence[G0XResult],
                      checked_utc: Optional[str] = None) -> dict:
    """One line of <dest>/g0x_scene_results.jsonl, the format scripts/x_download.py reads (the latest
    line of a scene counts; items 3, 4 and 5 decide replacement there): {"scene", "split", "passed",
    "failed_items"} plus "consequences" (item -> consequence of every per-scene check given), "stop"
    (a check of the scene stops the analysis), "vv_only" (the scene was checked under contingent C1,
    from the details of item 3; None when item 3 does not say), "rule_version" and "checked_utc". The
    lines are never rewritten, so the lines with vv_only not True keep the evidence of the VH check
    that contingent C1 is decided on (``c1_evidence``). passed = no failure
    among items 3 to 5; failed_items = every item given whose check failed (items 6 and 7 do not
    replace a scene). ValueError unless items 3 to 5 decide the scene."""
    if split not in rule_v3.SPLITS:
        raise ValueError(f"split {split!r} is not one of {rule_v3.SPLITS}")
    scene = [r for r in results if r.check == ""]
    items = [r.item for r in scene]
    if len(set(items)) != len(items):
        raise ValueError("an item appears twice")
    if not set(items) <= set(range(2, 9)):
        raise ValueError("a scene line holds the per-scene items 2 to 8 only")
    if not scene_decided(scene):
        raise ValueError(f"{scene_id}: items 3 to 5 do not decide the scene yet")
    by = {r.item: r for r in scene}
    passed = all(by[i].passed is True for i in PASS_ITEMS if i in by) and all(i in by for i in PASS_ITEMS)
    failed = sorted(r.item for r in scene if r.passed is False)
    return {"scene": str(scene_id), "split": split, "passed": bool(passed), "failed_items": failed,
            "consequences": {str(r.item): r.consequence for r in sorted(scene, key=lambda r: r.item)},
            "stop": any(r.stops for r in scene), "vv_only": _vv_only_of(by.get(3)), "rule_version": rule_v4.RULE_VERSION,
            "checked_utc": checked_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _vv_only_of(r3: Optional[G0XResult]) -> Optional[bool]:
    v = None if r3 is None or not isinstance(r3.details, Mapping) else r3.details.get("vv_only")
    return v if isinstance(v, bool) else None


def passed_items_3_and_4(line: Mapping[str, object]) -> Optional[bool]:
    """Whether a result line shows that its scene passed both items 3 and 4 with the VH check (the test of
    contingent C1): True if items 3 and 4 were checked and neither failed, False if item 3 or 4 failed,
    None otherwise (for example a line of a check under C1, where item 4 is not applied)."""
    if line.get("vv_only") is True:
        return None
    failed = line.get("failed_items") or []
    if 3 in failed or 4 in failed:
        return False
    cons = line.get("consequences") or {}
    return True if ("3" in cons and "4" in cons) else None


def c1_evidence(lines: Sequence[Mapping[str, object]], validation_order: Sequence[str],
                not_received: Collection[str] = ()) -> G0XResult:
    """Contingent C1 (``c1_status``) from every G0-X result line written so far (the whole file, not only
    the latest line of a scene) and the positions that were never received: for each of the first 20
    IDs of the validation order, True if one of its validation lines checked with VH passed both items
    3 and 4, else False if one failed item 3 or 4, else False if the ID is in not_received, else None.
    A line of a check under C1 (vv_only True) is no evidence either way.

    not_received: the validation scenes resolved without being received (scripts/x_download.py
    SceneState.not_received(): G0-X item 2 failed after a second SHA-1 mismatch, or given up after at
    least three transfer failures over 24 hours). Author decision Q3 of 8 Dec 2026 on rule section 14
    C1 ("If none of the first 20 IDs of the validation order passes both items"): such a position did
    not pass items 3 and 4, so C1 can always be decided once the first 20 positions are resolved; a
    position not yet received and not given up stays None (pending)."""
    gone = set(not_received)
    vals: List[Optional[bool]] = []
    for sid in list(validation_order)[:C1_POSITIONS]:
        got = [passed_items_3_and_4(x) for x in lines if x.get("scene") == sid and x.get("split") == rule_v3.D_SPLIT]
        vals.append(True if True in got else (False if (False in got or sid in gone) else None))
    return c1_status(vals)


def _check_line(line: Mapping[str, object]) -> None:
    sid = line.get("scene")
    if not isinstance(sid, str) or not sid or "/" in sid or "\\" in sid or sid in (".", ".."):
        raise ValueError("scene result line without a plain scene ID")
    if line.get("split") not in rule_v3.SPLITS:
        raise ValueError("scene result line with an unknown split")
    if not isinstance(line.get("passed"), bool):
        raise ValueError("scene result line: passed must be a bool")
    items = line.get("failed_items")
    if not isinstance(items, list) or not all(type(i) is int and i in ITEMS for i in items):
        raise ValueError("scene result line: failed_items must be a list of item numbers")
    if line["passed"] == any(i in PASS_ITEMS for i in items):
        raise ValueError("scene result line: passed must be True exactly when no item 3 to 5 failed")


def append_scene_result(dest, line: Mapping[str, object], *, gate: Gate) -> Path:
    """Append one JSON line to <dest>/g0x_scene_results.jsonl (gate-checked before any file-system call;
    a "read" gate, real runs only). dest must exist (it is the downloader's destination folder)."""
    p = gate.check(Path(os.fspath(dest)) / G0X_LOG_NAME)
    _check_line(line)
    text = json.dumps(jsonable(dict(line)), sort_keys=True, allow_nan=False)
    if "\n" in text:
        raise ValueError("a result line must be one line")
    with open(p, "a", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


# ------------------------------------------------------------------ summaries


def stops(results: Sequence[G0XResult]) -> List[G0XResult]:
    """The results that halt the analysis (consequence "stop" or "C-X1")."""
    return [r for r in results if r.stops]


def describe(r: G0XResult) -> str:
    """One human-readable line for a result."""
    name = f"item {r.item}" + (f" ({r.check})" if r.check else "")
    state = {True: "passed", False: "FAILED", None: "logged" if r.consequence == "log" else "PENDING"}[r.passed]
    tail = "" if r.consequence in ("none", "log") else f" -> {r.consequence}"
    reason = r.details.get("reason") if isinstance(r.details, Mapping) else None
    return f"{name}: {state}{tail}" + (f" ({reason})" if reason else "")


def summary_counts(lines: Sequence[Mapping[str, object]]) -> Dict[str, int]:
    """Counts of scene lines: accepted (items 3 to 5 passed), replaced, stopping."""
    return {"scenes": len(lines), "accepted": sum(bool(x.get("passed")) for x in lines),
            "replaced": sum(not x.get("passed") for x in lines), "stopping": sum(bool(x.get("stop")) for x in lines)}


def scene_ids_of_lines(lines: Sequence[Mapping[str, object]]) -> Tuple[str, ...]:
    return tuple(str(x["scene"]) for x in lines)
