"""xView3 scenes: folders, headers, decode, validity, units, ancillary rasters, contours, caches.

Rule version 4.0 (ANALYSIS_RULE_v4.md), sections 1 (padding, cells, units, resampling blocks), 3
(validity with the floor rule of Amendment 3, the -50 dB clip, no-data blocks N), 8.8 (decode stage: VV and VH in two concurrent
threads, validity flags, N and the valid-unit mask), 14 C-X3 (shoreline contour files) and 15
(Phase-1 caches). The decode-stage functions are pure array functions; every function that opens a
file under a data root takes a keyword-only ``gate`` (``xroot.Gate``) and calls ``gate.check`` on
each path before any file-system call (test 19).

Conventions (xview3_dev/INTERFACES.md section 2): planes stay unpadded (H, W) float32 with NaN at
invalid pixels and valid values clipped at -50 dB, so ``valid == np.isfinite(vv)``; padding to
H' = 800 ceil(H / 800) and W' = 800 ceil(W / 800) (bottom and right, invalid) is virtual, and every
padded-grid result equals the computation on the explicitly padded array. Block arrays are
(BR, BC) = (H' / 16, W' / 16); cell arrays (R, C) = (H' / 800, W' / 800), indexed [r - 1, c - 1].

File layout (A_facts_licence.md sections 3.3 and 3.4; scripts/x_download.py): a scene folder is
``<root>/<split>/<scene_id>/`` or, when the archive held a top folder, ``<root>/<split>/<scene_id>/<scene_id>/``;
its rasters are named by ``rule_v3.SCENE_FILES``; shoreline contours are ``<scene_id>_shoreline.npy``
(``rule_v3.SHORELINE_FILE_PATTERN``), in an extracted folder or inside a shoreline .tar.gz.

Floor rule (ANALYSIS_RULE_v4.md section 3, [A3]): a pixel whose stored VV and VH values are both at or
below -49.9 dB (``rule_v4.VALIDITY_FLOOR_DB``) is invalid (VV alone under contingent C1), compared on
the values as read, before the clip. ``make_valid`` applies it, so the prepared planes carry NaN at
every invalid pixel, the floor rule included, and every consumer of the prepared planes or of the
validity grid inherits it. The comparison is made on the float32 planes against the Python float
-49.9 (NumPy compares in float32; a float32 value is at or below float32(-49.9) iff it is at or below
the float64 -49.9, so both spellings give the same validity). ``decode_scene(count_values=True)``
adds the integer counts of G0-X item 8 and of C2-X (``n_floor``, ``n_vh_le_45`` and the others).

Review decisions of 7 Dec 2026 (test adequacy review, LOW 5 and 6): the block functions use the
validity predicate of section 3 themselves (finite and not -32768, as ``xcfar`` does), so a plane
that skipped ``make_valid`` cannot count -32768 pixels as valid, and ``block_sums`` refuses a plane
whose valid values were not clipped at -50 dB (it needs the prepared planes); the G0-X item 8 counts
include the largest and smallest valid value per band, so a valid value beyond the float32 power
range (10^(d / 10) beyond float32, d > ``POWER_OVERFLOW_DB``, about 385 dB) is visible in the log.
S-CFAR scores such values through its exact log-domain path (``xcfar``, any chunk with a valid value
above 60 dB) and refuses only valid values above ``xcfar.MAX_VALID_DB`` = 65,504 dB.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import posixpath
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import geo, geotiff, rule_v3, rule_v4
from .xroot import Gate, refuse_real
from .xtypes import BathyRaster, SceneGeometry, ValidityGrid

BAND_ROWS = 800  # rows per band of the banded block counts and sums (a multiple of the 16 px block)
META_KEY = "__meta__"  # name of the JSON metadata array inside a cache file
# Largest dB value whose linear power 10^(d / 10) is finite in float32 (about 385.3 dB); logged by G0-X
# item 8 (informative only). S-CFAR step 1 (section 4) scores larger valid values through its exact
# log-domain path and refuses only valid values above xcfar.MAX_VALID_DB (65,504 dB, the float16 maximum).
POWER_OVERFLOW_DB = float(10.0 * np.log10(np.finfo(np.float32).max))


# ------------------------------------------------------------------ data classes


@dataclass(frozen=True)
class SceneFiles:
    """The rasters of one scene folder (section 1, G0-X items 3 and 7); None marks an absent file."""

    scene_id: str
    split: str
    folder: Path  # the folder that holds VV_dB.tif (or the folder found when it is absent)
    vv: Optional[Path]
    vh: Optional[Path]
    bathymetry: Optional[Path]
    owi_mask: Optional[Path]


@dataclass
class DecodedScene:
    """Decode-stage planes (sections 3 and 8.8)."""

    vv: np.ndarray  # float32 (H, W): valid values clipped at -50 dB, NaN at invalid pixels
    vh: Optional[np.ndarray]  # float32 (H, W), same NaN pattern; None under contingent C1
    value_counts: Optional[dict]  # G0-X item 8 per band; None unless requested


class ContourFormatError(ValueError):
    """A shoreline contour file in an unexpected form: stop and ask the author (never guessed)."""


# ------------------------------------------------------------------ scene folders and headers


def _check_name(value: str, what: str) -> str:
    if (not isinstance(value, str) or not value or value in (".", "..") or "/" in value or "\\" in value
            or "\0" in value):
        raise ValueError(f"unsafe {what} {value!r}")
    return value


def _check_split(split: str) -> str:
    if split not in rule_v3.SPLITS:
        raise ValueError(f"split {split!r} is not one of {rule_v3.SPLITS}")
    return split


def scene_dir_candidates(root, split: str, scene_id: str) -> Tuple[Path, Path]:
    """Pure path arithmetic: (<root>/<split>/<id>, <root>/<split>/<id>/<id>), the two extraction
    layouts of scripts/x_download.py (archive without and with a top folder)."""
    _check_split(split)
    _check_name(scene_id, "scene ID")
    a = Path(os.fspath(root)) / split / scene_id
    return a, a / scene_id


def locate_scene(root, split: str, scene_id: str, *, gate: Gate) -> SceneFiles:
    """The candidate folder holding VV_dB.tif, with the scene's files (rule_v3.SCENE_FILES).

    Refuses (ValueError) if both candidates hold VV_dB.tif. If neither does (G0-X item 3), the
    nested folder is used when it exists, else the outer one; a missing scene folder raises
    FileNotFoundError. Every path is gate-checked before it is stat'ed."""
    a, b = scene_dir_candidates(root, split, scene_id)
    vv_name = rule_v3.SCENE_FILES["vv"]
    for p in (a, b, a / vv_name, b / vv_name):
        gate.check(p)
    in_a, in_b = (a / vv_name).is_file(), (b / vv_name).is_file()
    if in_a and in_b:
        raise ValueError(f"{scene_id}: both extraction layouts hold {vv_name}; refusing to choose")
    if in_a:
        folder = a
    elif in_b:
        folder = b
    elif b.is_dir():
        folder = b
    elif a.is_dir():
        folder = a
    else:
        raise FileNotFoundError(f"scene folder of {scene_id} not found under split {split}")
    found: Dict[str, Optional[Path]] = {}
    for key, name in rule_v3.SCENE_FILES.items():
        p = gate.check(folder / name)
        found[key] = p if p.is_file() else None
    return SceneFiles(scene_id=scene_id, split=split, folder=folder, vv=found["vv"], vh=found["vh"],
                      bathymetry=found["bathymetry"], owi_mask=found["owi_mask"])


def read_headers(files: SceneFiles, *, gate: Gate) -> Dict[str, geotiff.TiffInfo]:
    """geotiff.parse_tiff of every present raster, keyed by rule_v3.SCENE_FILES keys ("vv", "vh", ...)."""
    paths = {k: getattr(files, k) for k in rule_v3.SCENE_FILES}
    for p in paths.values():
        if p is not None:
            gate.check(p)
    return {k: geotiff.parse_tiff(p) for k, p in paths.items() if p is not None}


def scene_geometry(vv_info: geotiff.TiffInfo, scene_id: str, split: str,
                   unit: int = rule_v3.CELL_PX) -> SceneGeometry:
    """Pure (section 1): VV raster size, geotransform (pixel corners, PixelIsPoint shifted) and EPSG.
    Requires both georeferencing fields (G0-X item 5 is checked separately)."""
    if vv_info.geotransform is None:
        raise ValueError(f"{scene_id}: VV raster without affine georeferencing")
    if vv_info.epsg is None:
        raise ValueError(f"{scene_id}: VV raster without an EPSG code")
    return SceneGeometry(scene_id=scene_id, split=_check_split(split), H=int(vv_info.height),
                         W=int(vv_info.width), geotransform=tuple(float(v) for v in vv_info.geotransform),
                         epsg=int(vv_info.epsg), unit=int(unit))


# ------------------------------------------------------------------ decode and validity (s3, s8.8)


def _bands(n_rows: int, band_rows: int) -> List[Tuple[int, int]]:
    return [(r0, min(n_rows, r0 + band_rows)) for r0 in range(0, n_rows, band_rows)]


def _run(fn, items, workers: int) -> list:
    if workers <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        return list(ex.map(fn, items))


def make_valid(vv: np.ndarray, vh: Optional[np.ndarray], nodata: float = rule_v3.NODATA_VALUE,
               workers: int = 1) -> None:
    """In place (section 3 Inputs): a pixel is valid iff VV and VH are both finite, differ from the
    no-data value -32768 and are not both at or below -49.9 dB (the floor rule; VV alone if vh is None,
    contingent C1: finite, not -32768 and above -49.9 dB); invalid pixels become NaN in both planes;
    valid values below -50 dB become -50 dB. The floor comparisons use the values as read, before the
    clip; a pixel with only one channel at or below -49.9 dB stays valid and that channel is clipped.
    Row bands; identical for every ``workers``."""
    if not np.issubdtype(vv.dtype, np.floating) or (vh is not None and not np.issubdtype(vh.dtype, np.floating)):
        raise TypeError("planes must be floating point")
    if vv.ndim != 2 or (vh is not None and vh.shape != vv.shape):
        raise ValueError("VV and VH must be 2-D planes of equal shape")
    floor = rule_v3.DB_CLIP_FLOOR
    vfloor = rule_v4.VALIDITY_FLOOR_DB

    def band(rr: Tuple[int, int]) -> None:
        a = vv[rr[0]:rr[1]]
        inv = ~np.isfinite(a)
        inv |= a == nodata
        if vh is not None:
            b = vh[rr[0]:rr[1]]
            inv |= ~np.isfinite(b)
            inv |= b == nodata
            inv |= (a <= vfloor) & (b <= vfloor)  # floor rule on the raw values, before the clip
            b[inv] = np.nan
            np.maximum(b, floor, out=b)  # NaN propagates through np.maximum
        else:
            inv |= a <= vfloor  # floor rule under contingent C1: VV alone
        a[inv] = np.nan
        np.maximum(a, floor, out=a)

    _run(band, _bands(vv.shape[0], BAND_ROWS), workers)


def _valid(x: np.ndarray, nodata: float = rule_v3.NODATA_VALUE) -> np.ndarray:
    """Validity of one prepared plane: finite and different from the no-data value -32768.

    Section 3 validity needs both planes (the floor rule is joint), so this predicate is the section 3
    validity only on the planes prepared by ``make_valid``, which carry NaN at every invalid pixel, the
    floor rule included. On a raw plane it misses the pixels made invalid by the floor rule alone."""
    v = np.isfinite(x)
    v &= x != nodata
    return v


def _value_counts(raw: np.ndarray, valid: np.ndarray, info: Optional[geotiff.TiffInfo],
                  nodata: float) -> dict:
    """G0-X item 8 for one band, on the decoded values before make_valid: dtype, no-data tag, counts
    of -32768, non-finite and valid-but-below -50 dB pixels, and the largest and smallest value over
    the valid pixels of section 3 (joint, floor rule included) before the clip (None without a valid pixel)."""
    dtype = None
    if info is not None:
        try:
            dtype = str(info.dtype.newbyteorder("="))
        except geotiff.UnsupportedTiffError:
            dtype = None
    any_valid = bool(valid.any())
    vmax = float(np.max(raw, where=valid, initial=-np.inf)) if any_valid else None
    vmin = float(np.min(raw, where=valid, initial=np.inf)) if any_valid else None
    return {"dtype": dtype, "nodata_tag": None if info is None else info.nodata,
            "n_pixels": int(raw.size), "n_nodata": int(np.count_nonzero(raw == nodata)),
            "n_nonfinite": int(raw.size - np.count_nonzero(np.isfinite(raw))),
            "n_below_clip": int(np.count_nonzero(valid & (raw < rule_v3.DB_CLIP_FLOOR))),
            "max_valid": vmax, "min_valid": vmin}


def value_counts_v4(vv: np.ndarray, vh: Optional[np.ndarray],
                    infos: Optional[Mapping[str, geotiff.TiffInfo]] = None) -> dict:
    """G0-X item 8 and C2-X counts of one scene on the planes as read (before ``make_valid``): the per-band
    records of ``_value_counts`` under "vv" (and "vh") and the integer counts listed in ``decode_scene``.
    vh None is contingent C1 (VV alone; the VH counts are omitted). The planes are not modified; the
    counts are accumulated over row bands of BAND_ROWS rows (bounded memory, exact integer sums)."""
    nod = rule_v3.NODATA_VALUE
    fl = rule_v4.VALIDITY_FLOOR_DB
    lo, hi = rule_v4.NEAR_FLOOR_DB
    infos = infos or {}
    if vv.ndim != 2 or (vh is not None and vh.shape != vv.shape):
        raise ValueError("VV and VH must be 2-D planes of equal shape")
    planes = {"vv": vv} if vh is None else {"vv": vv, "vh": vh}
    tot = {k: 0 for k in ("n_valid", "n_floor", "n_vh_le_45", "n_near_floor", "n_vv_only_floor", "n_vh_only_floor")}
    per = {k: {"n_nodata": 0, "n_nonfinite": 0, "n_below_clip": 0, "max_valid": None, "min_valid": None}
           for k in planes}
    for r0, r1 in _bands(vv.shape[0], BAND_ROWS):
        a = vv[r0:r1]
        ok_a = _valid(a, nod)  # finite and not -32768
        a_floor = a <= fl
        if vh is None:
            tot["n_floor"] += int(np.count_nonzero(ok_a & a_floor))
            valid = ok_a & ~a_floor
        else:
            b = vh[r0:r1]
            both_ok = ok_a & _valid(b, nod)
            b_floor = b <= fl
            both_floor = a_floor & b_floor
            tot["n_floor"] += int(np.count_nonzero(both_ok & both_floor))
            valid = both_ok & ~both_floor
            tot["n_vh_le_45"] += int(np.count_nonzero(valid & (b <= rule_v4.C2X_VH_CLIP0_DB)))
            tot["n_near_floor"] += int(np.count_nonzero((a > lo) & (a <= hi) & (b > lo) & (b <= hi)))
            tot["n_vv_only_floor"] += int(np.count_nonzero(valid & a_floor))
            tot["n_vh_only_floor"] += int(np.count_nonzero(valid & b_floor))
        tot["n_valid"] += int(np.count_nonzero(valid))
        for k, x in planes.items():
            c = _value_counts(x[r0:r1], valid, None, nod)
            d = per[k]
            for n in ("n_nodata", "n_nonfinite", "n_below_clip"):
                d[n] += c[n]
            if c["max_valid"] is not None:
                d["max_valid"] = c["max_valid"] if d["max_valid"] is None else max(d["max_valid"], c["max_valid"])
                d["min_valid"] = c["min_valid"] if d["min_valid"] is None else min(d["min_valid"], c["min_valid"])
    counts: Dict[str, object] = {}
    for k, x in planes.items():
        head = _value_counts(x[:0], np.zeros((0, x.shape[1]), dtype=bool), infos.get(k), nod)
        head.update(per[k])
        head["n_pixels"] = int(x.size)
        counts[k] = head
    counts["n_pixels"] = int(vv.size)
    counts["n_valid"] = tot["n_valid"]
    counts["n_floor"] = tot["n_floor"]
    if vh is not None:
        for n in ("n_vh_le_45", "n_near_floor", "n_vv_only_floor", "n_vh_only_floor"):
            counts[n] = tot[n]
    return counts


def decode_scene(files: SceneFiles, infos: Mapping[str, geotiff.TiffInfo], *, gate: Gate,
                 vv_only: bool = False, threads_per_band: int = 1, count_values: bool = False,
                 concurrent: bool = True) -> DecodedScene:
    """Sections 3 and 8.8: VV and VH read with geotiff.read_geotiff(out_dtype=float32), in
    rule_v3.DECODE_THREADS (2) concurrent threads unless ``concurrent`` is False, then make_valid.
    ``vv_only`` is contingent C1 (VH neither read nor used). ``count_values`` adds the G0-X item 8
    counts per band (computed before the clip; "valid" there is the validity of section 3, joint and
    with the floor rule; VV alone with the floor rule under C1) and these integer counts at the top
    level of ``value_counts`` (G0-X item 8 and C2-X; every comparison on the raw values as read):

    - ``n_pixels``: pixels of the unpadded raster;
    - ``n_valid``: valid pixels;
    - ``n_floor``: pixels finite and not -32768 in both bands whose VV and VH values are both at or
      below -49.9 dB (under C1: VV finite, not -32768 and at or below -49.9 dB);

    and, only when VH is read (not under C1):

    - ``n_vh_le_45``: valid pixels whose VH value is at or below -45 dB (n_45 of C2-X);
    - ``n_near_floor``: pixels whose VV and VH values both lie in (-49.9, -49.0] dB;
    - ``n_vv_only_floor``, ``n_vh_only_floor``: valid pixels whose VV value only, or VH value only, is
      at or below -49.9 dB.

    Sequential and concurrent decoding return identical planes (test 13, the v3 analog of test 8)."""
    keys = ("vv",) if vv_only else ("vv", "vh")
    paths = {}
    for k in keys:
        p = getattr(files, k)
        if p is None:
            raise FileNotFoundError(f"{files.scene_id}: {rule_v3.SCENE_FILES[k]} is absent (G0-X item 3)")
        paths[k] = gate.check(p)

    def read(k: str) -> np.ndarray:
        return geotiff.read_geotiff(paths[k], out_dtype=np.float32, threads=int(threads_per_band),
                                    info=infos.get(k))

    if concurrent and len(keys) > 1:
        with ThreadPoolExecutor(max_workers=rule_v3.DECODE_THREADS) as ex:
            planes = dict(zip(keys, ex.map(read, keys)))
    else:
        planes = {k: read(k) for k in keys}
    vv, vh = planes["vv"], planes.get("vh")
    if vh is not None and vh.shape != vv.shape:
        raise ValueError(f"{files.scene_id}: VV {vv.shape} and VH {vh.shape} differ in shape (G0-X item 4)")
    counts = None
    if count_values:
        counts = value_counts_v4(vv, vh, infos)
    make_valid(vv, vh, workers=max(1, int(threads_per_band)))
    return DecodedScene(vv=vv, vh=vh, value_counts=counts)


def _padded_band(x: np.ndarray, rr: Tuple[int, int], geom: SceneGeometry, fill) -> np.ndarray:
    """Rows rr of x placed in a (rows rounded up to 16, W') array filled with ``fill`` (one band only)."""
    b = geom.block
    h = rr[1] - rr[0]
    out = np.full((-(-h // b) * b, geom.Wp), fill, dtype=x.dtype)
    out[:h, :geom.W] = x[rr[0]:rr[1]]
    return out


def _check_plane(x: np.ndarray, geom: SceneGeometry) -> None:
    if x.shape != (geom.H, geom.W):
        raise ValueError(f"plane shape {x.shape} differs from the scene geometry {(geom.H, geom.W)}")


def block_valid_counts(vv: np.ndarray, geom: SceneGeometry, workers: int = 1) -> np.ndarray:
    """int32 (BR, BC): valid pixels per 16 px block of the padded grid (padding pixels, rows >= H and
    columns >= W, are invalid). The section 3 validity is joint and includes the floor rule, so this
    needs the plane prepared by make_valid (NaN at every invalid pixel); a pixel counts where it is
    finite and not -32768. A raw plane gives the same counts only where no pixel is invalid through the
    other band or through the floor rule alone. Row bands of BAND_ROWS rows; no padded scene copy."""
    _check_plane(vv, geom)
    b = geom.block
    out = np.zeros((geom.block_rows, geom.block_cols), dtype=np.int32)

    def band(rr: Tuple[int, int]) -> None:
        fin = _padded_band(_valid(vv[rr[0]:rr[1]]), (0, rr[1] - rr[0]), geom, False)
        nb = fin.shape[0] // b
        out[rr[0] // b: rr[0] // b + nb] = fin.reshape(nb, b, geom.block_cols, b).sum(axis=(1, 3), dtype=np.int32)

    _run(band, _bands(geom.H, BAND_ROWS), workers)
    return out


def block_sums(planes: Sequence[np.ndarray], weights: Sequence[float], geom: SceneGeometry,
               workers: int = 1) -> np.ndarray:
    """float64 (BR, BC): per block of the padded grid, the sum over valid pixels of
    sum_i weights[i] * planes[i] (0 where the block has no valid pixel). A pixel counts where every
    plane is valid by section 3 (finite and not -32768; after make_valid every plane is NaN exactly
    at invalid pixels). The planes must be the prepared planes of make_valid: a valid value below
    -50 dB (not clipped) raises ValueError. Row bands of BAND_ROWS rows (each block lies in one band),
    no padded scene copy; identical for every ``workers``. Input of the grey values A of section 3
    (xmask)."""
    if len(planes) != len(weights) or not planes:
        raise ValueError("one weight per plane, at least one plane")
    for p in planes:
        _check_plane(p, geom)
    b = geom.block
    floor = rule_v3.DB_CLIP_FLOOR
    out = np.zeros((geom.block_rows, geom.block_cols), dtype=np.float64)

    def band(rr: Tuple[int, int]) -> None:
        ok = None
        for p in planes:
            x = p[rr[0]:rr[1]]
            v = _valid(x)
            if np.any(v & (x < floor)):
                raise ValueError("block_sums needs the planes prepared by make_valid: a valid value lies "
                                 "below the -50 dB clip floor")
            ok = v if ok is None else (ok & v)
        acc = float(weights[0]) * planes[0][rr[0]:rr[1]].astype(np.float64)
        for w, p in zip(weights[1:], planes[1:]):
            acc += float(w) * p[rr[0]:rr[1]].astype(np.float64)
        acc[~ok] = 0.0
        pad = _padded_band(acc, (0, rr[1] - rr[0]), geom, 0.0)
        nb = pad.shape[0] // b
        out[rr[0] // b: rr[0] // b + nb] = pad.reshape(nb, b, geom.block_cols, b).sum(axis=(1, 3))

    _run(band, _bands(geom.H, BAND_ROWS), workers)
    return out


def nodata_blocks(valid_count: np.ndarray) -> np.ndarray:
    """bool (BR, BC), section 3 N: blocks with fewer than 128 valid pixels (50% of 256)."""
    return np.asarray(valid_count) < rule_v3.NODATA_BLOCK_MIN_VALID


def unit_mask(N: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    """bool (R, C), section 1 Unit: the cell's core holds at least one block not in N."""
    N = np.asarray(N, dtype=bool)
    if N.shape != (geom.block_rows, geom.block_cols):
        raise ValueError(f"N shape {N.shape} differs from the block grid {(geom.block_rows, geom.block_cols)}")
    f = geom.unit // geom.block
    return (~N).reshape(geom.R, f, geom.C, f).any(axis=(1, 3))


def resampling_blocks(geom: SceneGeometry) -> np.ndarray:
    """int32 (R, C), section 1 Resampling block: raw ID ((r - 1) // 5) * ceil(C / 5) + (c - 1) // 5
    for the 1-based cell (r, c) (5 x 5 cells from the grid origin, partial at the bottom and right;
    the formula of calibrate.build_units)."""
    m = rule_v3.RESAMPLING_BLOCK_CELLS
    ii, jj = np.meshgrid(np.arange(geom.R), np.arange(geom.C), indexing="ij")
    return ((ii // m) * (-(-geom.C // m)) + (jj // m)).astype(np.int32)


def compact_blocks(rblock_raw: np.ndarray, unit_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """(int64 (R, C), nb): resampling-block index 0..nb - 1 in raw-ID order over the blocks that hold
    at least one unit (section 1: "the resampling blocks of a scene are those that hold at least one
    unit"), -1 at non-units. Equals rblock_raw when every cell is a unit."""
    rblock_raw = np.asarray(rblock_raw)
    unit_mask = np.asarray(unit_mask, dtype=bool)
    if rblock_raw.shape != unit_mask.shape:
        raise ValueError("rblock_raw and unit_mask differ in shape")
    ids = np.unique(rblock_raw[unit_mask])
    out = np.full(rblock_raw.shape, -1, dtype=np.int64)
    out[unit_mask] = np.searchsorted(ids, rblock_raw[unit_mask])
    return out, int(ids.size)


def validity_grid(vv: np.ndarray, geom: SceneGeometry, workers: int = 1,
                  vh: Optional[np.ndarray] = None) -> ValidityGrid:
    """Decode-stage outputs of section 8.8: block valid counts, N, the valid-unit mask and the raw
    resampling blocks, from the VV plane prepared by make_valid (NaN at every invalid pixel of section
    3, the floor rule included). A plane that holds a valid value below -50 dB was not clipped, so it
    is not a prepared plane: ValueError. With ``vh`` (the prepared VH plane) also refused: a pixel valid
    in both planes with both values at or below -49.9 dB (make_valid would have made it invalid)."""
    _check_plane(vv, geom)
    fl = rule_v4.VALIDITY_FLOOR_DB
    if vh is not None:
        _check_plane(vh, geom)
    for r0, r1 in _bands(geom.H, BAND_ROWS):
        a = vv[r0:r1]
        va = _valid(a)
        if np.any(va & (a < rule_v3.DB_CLIP_FLOOR)):
            raise ValueError("validity_grid needs the VV plane prepared by make_valid: a valid value lies below "
                             "the -50 dB clip floor")
        if vh is not None:
            b = vh[r0:r1]
            if np.any(va & _valid(b) & (a <= fl) & (b <= fl)):
                raise ValueError("validity_grid needs the planes prepared by make_valid: a pixel has both values "
                                 "at or below -49.9 dB (invalid by the floor rule of section 3)")
    vc = block_valid_counts(vv, geom, workers)
    N = nodata_blocks(vc)
    return ValidityGrid(valid_count=vc, N=N, unit_mask=unit_mask(N, geom), rblock_raw=resampling_blocks(geom))


# ------------------------------------------------------------------ ancillary rasters (s3, G0-X 7)


def _info(files_path: Path, infos: Mapping[str, geotiff.TiffInfo], key: str) -> geotiff.TiffInfo:
    info = infos.get(key)
    return geotiff.parse_tiff(files_path) if info is None else info


def load_bathymetry(files: SceneFiles, infos: Mapping[str, geotiff.TiffInfo], *,
                    gate: Gate) -> Optional[BathyRaster]:
    """``bathymetry.tif`` as float32 with its geotransform, EPSG and raster type, as read (no clip,
    no masking; -32768 and non-finite values kept); None if absent (C-X3 "missing")."""
    if files.bathymetry is None:
        return None
    p = gate.check(files.bathymetry)
    info = _info(p, infos, "bathymetry")
    values = geotiff.read_geotiff(p, out_dtype=np.float32, threads=1, info=info)
    gt = None if info.geotransform is None else tuple(float(v) for v in info.geotransform)
    return BathyRaster(values=values, geotransform=gt, epsg=info.epsg, raster_type=info.raster_type)


def owi_value_counts(files: SceneFiles, infos: Mapping[str, geotiff.TiffInfo], *,
                     gate: Gate) -> Optional[dict]:
    """G0-X item 7, log only: {"present", "dtype", "values": {value: count}, "error"}; None if absent.
    Values keep the sample dtype (Python int or float keys; NaN as the key "nan"). A raster the reader
    cannot decode is reported with its error, since no rule depends on it."""
    if files.owi_mask is None:
        return None
    p = gate.check(files.owi_mask)
    try:
        info = _info(p, infos, "owi_mask")
        arr = geotiff.read_geotiff(p, out_dtype=None, threads=1, info=info)
    except (geotiff.UnsupportedTiffError, geotiff.TiffFormatError) as e:
        return {"present": True, "dtype": None, "values": None, "error": str(e)}
    vals, counts = np.unique(arr, return_counts=True)
    out: Dict[object, int] = {}
    for v, n in zip(vals.tolist(), counts.tolist()):
        key = "nan" if isinstance(v, float) and v != v else v
        out[key] = out.get(key, 0) + int(n)
    return {"present": True, "dtype": str(arr.dtype), "values": out, "error": None}


# ------------------------------------------------------------------ shoreline contours (s14 C-X3)


def _as_contour(x, i: int) -> np.ndarray:
    try:
        a = np.asarray(x)
    except Exception as e:  # noqa: BLE001 (any conversion failure is a format error)
        raise ContourFormatError(f"contour {i}: not an array ({type(x).__name__})") from e
    if a.dtype.kind not in "iuf":
        raise ContourFormatError(f"contour {i}: dtype {a.dtype} is not numeric")
    if a.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ContourFormatError(f"contour {i}: shape {a.shape} is not (n, 2)")
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ContourFormatError(f"contour {i}: non-finite vertex coordinates")
    return a


def parse_contours(obj) -> List[np.ndarray]:
    """Pure: list of float64 (n_i, 2) arrays in the file's order, columns (row, col) in scene pixel
    index space (the order of metric.py, s14 C-X3). Accepted forms: a numeric (n, 2) array (one
    contour); a numeric (k, n, 2) array (k contours; metric.py stacks them with np.vstack, so the
    vertices are the same); a 1-D object array, list or tuple of (n_i, 2) arrays. An empty file
    (size 0) is the empty list. Anything else, and non-finite coordinates, raise ContourFormatError."""
    if isinstance(obj, (list, tuple)):
        return [_as_contour(x, i) for i, x in enumerate(obj)]
    if not isinstance(obj, np.ndarray):
        raise ContourFormatError(f"unexpected contour object {type(obj).__name__}")
    if obj.dtype == object:
        if obj.ndim != 1:
            raise ContourFormatError(f"object array of shape {obj.shape} (expected 1-D)")
        return [_as_contour(x, i) for i, x in enumerate(obj)]
    if obj.dtype.kind not in "iuf":
        raise ContourFormatError(f"contour array dtype {obj.dtype} is not numeric")
    if obj.size == 0:
        return []
    if obj.ndim == 2:
        return [_as_contour(obj, 0)]
    if obj.ndim == 3 and obj.shape[2] == 2:
        return [_as_contour(obj[i], i) for i in range(obj.shape[0])]
    raise ContourFormatError(f"contour array of shape {obj.shape} (expected (n, 2) or (k, n, 2))")


def _numpy_reconstruct():
    core = getattr(np, "_core", None)
    if core is not None:
        return core.multiarray._reconstruct
    return np.core.multiarray._reconstruct  # pragma: no cover (numpy < 2)


class _ArrayUnpickler(pickle.Unpickler):
    """Admits only the globals numpy needs to rebuild arrays (np.save of an object array pickles
    the array): ndarray, dtype and multiarray._reconstruct under the numpy 1.x and 2.x module names.
    Anything else (a function, a class, os.system) raises ContourFormatError before it is called."""

    _ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"),
                ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise ContourFormatError(f"contour file refers to {module}.{name}, which is not admitted")
        if name == "ndarray":
            return np.ndarray
        if name == "dtype":
            return np.dtype
        return _numpy_reconstruct()

    def persistent_load(self, pid):
        raise ContourFormatError("contour file uses persistent references")


def _read_npy(f) -> List[np.ndarray]:
    """One .npy stream: numeric arrays with np.load(allow_pickle=False); object arrays with the
    restricted unpickler (only arrays can be rebuilt)."""
    try:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version in ((2, 0), (3, 0)):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ContourFormatError(f"unsupported .npy format version {version}")
    except ValueError as e:
        if isinstance(e, ContourFormatError):
            raise
        raise ContourFormatError(f"not a .npy file ({e})") from e
    if dtype.hasobject:
        if dtype != np.dtype(object):
            raise ContourFormatError(f"structured dtype with objects ({dtype})")
        try:
            obj = _ArrayUnpickler(f).load()
        except ContourFormatError:
            raise
        except Exception as e:  # noqa: BLE001 (any unpickling failure is a format error)
            raise ContourFormatError(f"object array could not be rebuilt ({type(e).__name__}: {e})") from e
        if not isinstance(obj, np.ndarray) or obj.dtype != object or obj.shape != tuple(shape):
            raise ContourFormatError("object array payload does not match its header")
        return parse_contours(obj)
    f.seek(0)
    try:
        arr = np.load(f, allow_pickle=False)
    except ValueError as e:
        raise ContourFormatError(f"numeric contour array could not be read ({e})") from e
    return parse_contours(arr)


def contour_file_name(scene_id: str) -> str:
    """``<scene_id>_shoreline.npy`` (rule_v3.SHORELINE_FILE_PATTERN)."""
    return rule_v3.SHORELINE_FILE_PATTERN.format(scene_id=_check_name(scene_id, "scene ID"))


def read_contour_file(path, *, gate: Gate) -> List[np.ndarray]:
    """``<scene_id>_shoreline.npy`` from an extracted folder (the caller passes the exact path; no
    search). A missing file returns [] (no contour; the caller logs it, INTERFACES open point 11)."""
    p = gate.check(path)
    if not p.is_file():
        return []
    with open(p, "rb") as f:
        return _read_npy(f)


def _unsafe_member(name: str) -> bool:
    pp = PurePosixPath(name)
    return pp.is_absolute() or ".." in pp.parts or name.startswith("\\") or (len(name) > 1 and name[1] == ":")


def read_contour_members(archive, scene_ids: Sequence[str], *, gate: Gate) -> Dict[str, Optional[List[np.ndarray]]]:
    """Contours of several scenes streamed in one pass from a shoreline .tar.gz, without extraction, with
    the presence of each member (code round R1, author answer A2 of 8 Dec 2026: a D scene without a member
    is a stop, so a missing member must not look like an empty one).

    For each scene the single member whose basename is <id>_shoreline.npy is read: its contours (an empty
    list for a member that holds no vertex), or None when the archive has no such member; two or more ->
    ContourFormatError. Any member name that is absolute or holds '..' is refused (the archive is then not
    in the expected form); a matching member that is not a regular file is refused. A missing archive
    raises FileNotFoundError."""
    p = gate.check(archive)
    wanted = {contour_file_name(s): s for s in scene_ids}
    data: Dict[str, bytes] = {}
    with tarfile.open(p, mode="r|gz") as tf:
        for m in tf:
            if _unsafe_member(m.name):
                raise ContourFormatError(f"unsafe member name {m.name!r} in the shoreline archive")
            sid = wanted.get(posixpath.basename(m.name.rstrip("/")))
            if sid is None:
                continue
            if not m.isfile():
                raise ContourFormatError(f"{m.name}: not a regular file")
            if sid in data:
                raise ContourFormatError(f"two members named {contour_file_name(sid)} in the shoreline archive")
            fh = tf.extractfile(m)
            data[sid] = fh.read() if fh is not None else b""
    return {s: (_read_npy(io.BytesIO(data[s])) if s in data else None) for s in scene_ids}


def read_contours_from_archive(archive, scene_ids: Sequence[str], *, gate: Gate) -> Dict[str, List[np.ndarray]]:
    """Contours of several scenes streamed in one pass from a shoreline .tar.gz, without extraction
    (``read_contour_members`` with a missing member read as [], the G0-X reading; the phase-1 driver uses
    ``read_contour_members``, where a missing member is a stop).

    For each scene the single member whose basename is <id>_shoreline.npy is read (zero members ->
    []; two or more -> ContourFormatError). Any member name that is absolute or holds '..' is refused
    (the archive is then not in the expected form); a matching member that is not a regular file is
    refused. A missing archive raises FileNotFoundError."""
    got = read_contour_members(archive, scene_ids, gate=gate)
    return {s: ([] if got[s] is None else got[s]) for s in scene_ids}


def read_contour_from_archive(archive, scene_id: str, *, gate: Gate) -> List[np.ndarray]:
    """Same as read_contour_file, streamed from a shoreline .tar.gz without extraction: the single
    member whose basename is <id>_shoreline.npy (absolute or '..' member names refused; zero members
    -> []; two or more -> ContourFormatError)."""
    return read_contours_from_archive(archive, (scene_id,), gate=gate)[scene_id]


# ------------------------------------------------------------------ footprints and regions (s1)


def scene_footprint(geom: SceneGeometry) -> Tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max) of the four VV extent corners (geo.footprint_lonlat)."""
    return geo.footprint_lonlat(geom)


def scene_region(footprint: Sequence[float]) -> str:
    """Nearest region centre of the footprint box centre (descriptive, section 1 Regions)."""
    return str(geo.nearest_region(*geo.footprint_centre(tuple(footprint))))


# ------------------------------------------------------------------ caches (s15 Phase-1 caches)


def cache_path(cache_root, scene_id: str, name: str) -> Path:
    """<cache_root>/<scene_id>/<name>.npz (caches live outside the data root; explicit cache_root)."""
    return Path(os.fspath(cache_root)) / _check_name(scene_id, "scene ID") / f"{_check_name(name, 'cache name')}.npz"


def sha256_file(path) -> str:
    """SHA-256 hex digest of a cache file (refuses paths under the real data root or list folder)."""
    p = refuse_real(path, "cache path")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_cache(path, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> str:
    """Write arrays and JSON metadata with np.savez (no pickle: object arrays are refused; meta is a
    JSON string array under META_KEY), via a temporary file and os.replace. Returns the SHA-256 hex
    digest of the file (logged, s15 Phase-1 caches). Refuses paths under the real data root."""
    p = refuse_real(path, "cache path")
    if META_KEY in arrays or "allow_pickle" in arrays:
        raise ValueError(f"array names {META_KEY!r} and 'allow_pickle' are reserved")
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.hasobject:
            raise TypeError(f"cache array {k!r} has dtype object (pickle is never used)")
        clean[str(k)] = a
    clean[META_KEY] = np.array([json.dumps(dict(meta), sort_keys=True, allow_nan=False)])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    with open(tmp, "wb") as f:
        np.savez(f, allow_pickle=False, **clean)
    os.replace(tmp, p)
    return sha256_file(p)


def load_cache(path, expect_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None
               ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """(arrays, meta) from save_cache's format with np.load(allow_pickle=False); raises KeyError if
    the metadata or a named array is missing and ValueError if a named array has another shape."""
    p = refuse_real(path, "cache path")
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if META_KEY not in arrays:
        raise KeyError(f"{p.name}: no {META_KEY} entry")
    meta = json.loads(str(arrays.pop(META_KEY)[0]))
    for k, shape in (expect_shapes or {}).items():
        if k not in arrays:
            raise KeyError(f"{p.name}: array {k!r} missing")
        if tuple(arrays[k].shape) != tuple(shape):
            raise ValueError(f"{p.name}: array {k!r} has shape {arrays[k].shape}, expected {tuple(shape)}")
    return arrays, meta
