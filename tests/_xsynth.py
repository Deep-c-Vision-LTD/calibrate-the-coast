"""Synthetic xView3-like scene folders, label files and shoreline contours (tests only).

Never imported by the package; never reads anything outside the folder it is given. Facts about the
real layout come from xview3_groundwork/A_facts_licence.md (sections 3.3 to 3.5, 4.1) and the rule:
VV and VH backscatter in dB as float16 GeoTIFFs on a 10 m UTM grid with no-data -32768,
``bathymetry.tif`` and ``owiMask.tif`` at 500 m, label CSVs with the columns of section 4.1,
per-scene ``<scene_id>_shoreline.npy`` contour files ((row, col) vertices) in .tar.gz archives.

Public API (other groups import these; keep the signatures stable):

    EPSG, X0, Y0, PIX_M, BATHY_M, NODATA        default georeferencing (UTM 33N, Adriatic) and constants
    utm_geo(x0, y0, res, epsg=EPSG, raster_type=1) -> dict     GeoKeys for _tiffwrite.write_tiff(geo=...)
    SynthScene                                   what write_scene wrote (paths, arrays, expected planes)
    make_planes(H, W, *, seed=0, wedge_cols=None, land_cols=0, ..., floor_px=0) -> dict
        float16 VV / VH with a -32768 swath-edge wedge (both bands), a VH-only -32768 pixel, a VV-only
        NaN, values below -50 dB, optional bright land at the right edge and bright point targets, and
        optionally ``floor_px`` pixels stored at -50 dB in both bands (invalid by the floor rule)
    expected_planes(vv16, vh16) -> (vv, vh)     float32 planes after the rule's validity (rule version 4.0,
        floor rule included) and clip (s3)
    write_scene(root, split, scene_id, H=1000, W=1300, *, nested=False, seed=0, ...) -> SynthScene
        <root>/<split>/<id>/ (or <id>/<id>/ when nested) with VV_dB.tif, VH_dB.tif, bathymetry.tif
        (500 m, land >= 0 m east of the land boundary, -32768 in one corner pixel) and owiMask.tif;
        any of them can be left out; ``tiff_kw`` is passed to the writer (tiles, deflate, predictor)
    pixel_lonlat(scene, rows, cols, offset=0.5) -> (lon, lat)  WGS 84 of pixel positions (G0-X 13 tests)
    LABEL_COLUMNS_ALL                            every column of a real label file (A_facts 4.1)
    label_frame(records) -> DataFrame           records (dicts) -> all columns as strings; None, "" = NaN
    label_rows(scene, rows, cols, *, confidence="HIGH", is_vessel="True", source="manual",
               distance_km="1.5", latlon=True, box=True) -> DataFrame
    write_label_csv(path, *frames) -> Path      concatenation in the given order, no index column
    write_contour_npy(path, contours, form="object") -> Path      forms "object", "numeric", "stacked"
    contour_npy_bytes(contours, form="object") -> bytes
    write_shoreline_archive(path, contours_by_scene, *, prefix="", extra_members=()) -> Path
    names_real_folder(path) -> bool              string-only: path is or lies under a real xView3 folder
    real_folder_spy(monkeypatch) -> list         wraps open, os.stat, pathlib, tarfile.open, np.load,
        pd.read_csv, ... so that any call naming a real folder is recorded and refused (RealFolderTouched)
        without being delegated; assert the returned list is empty at the end of a test (test 19)
    ensure_xtypes() -> module                    sarscreen.xtypes, which must be src/sarscreen/xtypes.py;
        anything else under that name (a test stand-in) raises ImportError; called on import
"""

from __future__ import annotations

import builtins
import importlib
import io
import os
import pathlib
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import _tiffwrite as tw
from sarscreen import geo, rule_v3, xroot


def ensure_xtypes():
    """``sarscreen.xtypes`` (INTERFACES section 3): the project module src/sarscreen/xtypes.py. There is no
    stand-in any more; a module of that name from anywhere else raises ImportError."""
    mod = importlib.import_module("sarscreen.xtypes")
    expected = (Path(__file__).resolve().parents[1] / "src" / "sarscreen" / "xtypes.py").resolve()
    if Path(getattr(mod, "__file__", "") or "").resolve() != expected:
        raise ImportError("sarscreen.xtypes is not src/sarscreen/xtypes.py: test stand-ins are not allowed")
    return mod


ensure_xtypes()

EPSG = 32633  # WGS 84 / UTM zone 33N (Adriatic)
X0 = 455000.0  # easting of the upper-left raster corner (m)
Y0 = 4810000.0  # northing of the upper-left raster corner (m)
PIX_M = 10.0  # VV / VH pixel size (s1)
BATHY_M = 500.0  # ancillary raster pixel size (A_facts 3.3)
NODATA = -32768.0
LABEL_COLUMNS_ALL = ("detect_lat", "detect_lon", "detect_scene_row", "detect_scene_column", "top", "left", "bottom",
                     "right", "vessel_length_m", "source", "is_vessel", "is_fishing", "distance_from_shore_km",
                     "scene_id", "confidence", "detect_id")
assert set(rule_v3.LABEL_COLUMNS) <= set(LABEL_COLUMNS_ALL)


def utm_geo(x0: float, y0: float, res: float, epsg: int = EPSG, raster_type: int = 1) -> dict:
    """GeoKeys of a north-up UTM raster with its upper-left tie point at (x0, y0) (raster_type 1 =
    PixelIsArea; 2 = PixelIsPoint, then (x0, y0) is the centre of pixel (0, 0))."""
    return dict(epsg=epsg, model_type=1, raster_type=raster_type, pixel_scale=(res, res, 0.0),
                tiepoint=(0, 0, 0, float(x0), float(y0), 0), citation=f"WGS 84 / UTM zone {epsg % 100}")


@dataclass
class SynthScene:
    scene_id: str
    split: str
    folder: Path  # the folder holding the rasters
    H: int
    W: int
    epsg: int
    geotransform: Tuple[float, float, float, float, float, float]
    vv16: Optional[np.ndarray]  # float16 as written (None if not written)
    vh16: Optional[np.ndarray]
    invalid: np.ndarray  # bool (H, W): pixels invalid under the joint rule of section 3 (floor rule included)
    targets: List[Tuple[int, int]]  # (row, col) of the bright point targets
    land_cols: int  # bright land columns at the right edge of the raster
    bathy: Optional[np.ndarray]  # float32 (Hb, Wb) as written
    bathy_geotransform: Optional[Tuple[float, ...]]
    owi: Optional[np.ndarray]
    paths: Dict[str, Optional[Path]] = field(default_factory=dict)  # rule_v3.SCENE_FILES keys

    def expected(self) -> Tuple[np.ndarray, np.ndarray]:
        """Planes after the validity rule and the -50 dB clip of section 3 (float32, NaN invalid)."""
        return expected_planes(self.vv16, self.vh16)


def make_planes(H: int, W: int, *, seed: int = 0, wedge_cols: Optional[int] = None, land_cols: int = 0,
                n_targets: int = 4, below_clip: int = 5, floor_px: int = 0) -> dict:
    """float16 dB planes (A_facts 3.3) with: a -32768 triangle at the left swath edge in both bands
    (``wedge_cols`` wide at row 0, 0 wide at the last row; default W // 4), one pixel that is -32768 in
    VH only, one NaN in VV only, ``below_clip`` valid pixels at -62.5 dB in VV, ``land_cols`` bright
    land columns (+5 dB) at the right edge, ``n_targets`` bright point targets (+15 dB) in the sea and
    ``floor_px`` pixels at -50 dB in both bands (invalid by the floor rule of rule version 4.0; their
    flat indices are returned under "floor_px"). With floor_px = 0 the planes are those of earlier
    versions of this helper (same random stream)."""
    rng = np.random.default_rng(seed)
    vv = rng.normal(-18.0, 2.0, (H, W)).astype(np.float32)
    vh = (vv - 7.0 + rng.normal(0.0, 1.0, (H, W))).astype(np.float32)
    if land_cols:
        vv[:, W - land_cols:] = 5.0 + rng.normal(0.0, 1.0, (H, land_cols))
        vh[:, W - land_cols:] = -2.0 + rng.normal(0.0, 1.0, (H, land_cols))
    wc = W // 4 if wedge_cols is None else int(wedge_cols)
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    wedge = cols < (wc * (1.0 - rows / max(H, 1)))
    targets: List[Tuple[int, int]] = []
    lo = min(W - 1, wc + 8)
    hi = max(lo + 1, W - land_cols - 8)
    for _ in range(n_targets):
        r, c = int(rng.integers(8, max(9, H - 8))), int(rng.integers(lo, hi))
        vv[r, c] = 15.0
        vh[r, c] = 8.0
        targets.append((r, c))
    vv[wedge] = NODATA
    vh[wedge] = NODATA
    free = np.flatnonzero(~wedge.ravel())
    pick = rng.choice(free, size=min(free.size, 2 + below_clip + floor_px), replace=False)
    vh.ravel()[pick[0]] = NODATA  # VH-only no-data: invalid in both planes after the joint rule
    vv.ravel()[pick[1]] = np.nan  # VV-only non-finite
    clip_px = pick[2:2 + below_clip]
    floor_idx = pick[2 + below_clip:]
    vv.ravel()[clip_px] = -62.5  # valid but below the -50 dB clip floor
    vv.ravel()[floor_idx] = -50.0  # both bands at the log floor: invalid by the floor rule
    vh.ravel()[floor_idx] = -50.0
    return {"vv": vv.astype(np.float16), "vh": vh.astype(np.float16), "wedge": wedge, "targets": targets,
            "vh_nodata_px": int(pick[0]), "vv_nan_px": int(pick[1]), "below_clip_px": clip_px.tolist(),
            "floor_px": floor_idx.tolist()}


def expected_planes(vv16: np.ndarray, vh16: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Section 3 (rule version 4.0) applied directly: valid iff finite and != -32768 in both bands and not
    both at or below -49.9 dB (the floor rule; VV alone when vh16 is None, contingent C1); NaN elsewhere;
    clip at -50 dB."""
    vv = vv16.astype(np.float32)
    inv = ~np.isfinite(vv) | (vv == NODATA)
    vh = None
    if vh16 is not None:
        vh = vh16.astype(np.float32)
        inv |= ~np.isfinite(vh) | (vh == NODATA)
        inv |= (vv <= -49.9) & (vh <= -49.9)
        vh = np.where(inv, np.nan, np.maximum(vh, -50.0)).astype(np.float32)
    else:
        inv |= vv <= -49.9
    vv = np.where(inv, np.nan, np.maximum(vv, -50.0)).astype(np.float32)
    return vv, vh


def write_scene(root, split: str, scene_id: str, H: int = 1000, W: int = 1300, *, nested: bool = False,
                seed: int = 0, epsg: int = EPSG, x0: float = X0, y0: float = Y0, raster_type: int = 1,
                wedge_cols: Optional[int] = None, land_cols: int = 0, n_targets: int = 4,
                with_vv: bool = True, with_vh: bool = True, with_bathy: bool = True, with_owi: bool = True,
                bathy_epsg: Optional[int] = None, bathy_margin: int = 1, bathy_raster_type: int = 1,
                land_boundary_x: Optional[float] = None, tiff_kw: Optional[Mapping[str, object]] = None,
                planes: Optional[dict] = None) -> SynthScene:
    """Write one synthetic scene folder and return what was written.

    The bathymetry grid starts ``bathy_margin`` 500 m pixels west and north of the VV corner and
    covers the VV extent plus the margin on every side; it is land (+10 m) east of the easting
    ``land_boundary_x`` (default: the land columns of the planes, or no land if land_cols is 0) and
    sea (-40 m) elsewhere, with -32768 in its last pixel. owiMask.tif (float16 on the same grid) is
    1 on land and 0 at sea. ``planes`` (the dict of make_planes) replaces the generated planes."""
    folder = Path(root) / split / scene_id
    if nested:
        folder = folder / scene_id
    folder.mkdir(parents=True, exist_ok=True)
    kw = dict(rows_per_strip=64, nodata=NODATA)
    kw.update(tiff_kw or {})
    p = planes if planes is not None else make_planes(H, W, seed=seed, wedge_cols=wedge_cols, land_cols=land_cols,
                                                      n_targets=n_targets)
    H, W = p["vv"].shape
    geo_vv = utm_geo(x0, y0, PIX_M, epsg, raster_type)
    paths: Dict[str, Optional[Path]] = {k: None for k in rule_v3.SCENE_FILES}
    if with_vv:
        paths["vv"] = tw.write_tiff(folder / rule_v3.SCENE_FILES["vv"], p["vv"], geo=geo_vv, **kw)
    if with_vh:
        paths["vh"] = tw.write_tiff(folder / rule_v3.SCENE_FILES["vh"], p["vh"], geo=geo_vv, **kw)
    gt = (x0, PIX_M, 0.0, y0, 0.0, -PIX_M)
    if raster_type == 2:  # tie point at the centre of pixel (0, 0): corners shift by half a pixel
        gt = (x0 - PIX_M / 2, PIX_M, 0.0, y0 + PIX_M / 2, 0.0, -PIX_M)
    bathy = owi = bgt = None
    if with_bathy or with_owi:
        bx0, by0 = gt[0] - bathy_margin * BATHY_M, gt[3] + bathy_margin * BATHY_M
        Wb = int(np.ceil(W * PIX_M / BATHY_M)) + 2 * bathy_margin
        Hb = int(np.ceil(H * PIX_M / BATHY_M)) + 2 * bathy_margin
        if land_boundary_x is None:
            land_boundary_x = gt[0] + (W - land_cols) * PIX_M if land_cols else np.inf
        xc = bx0 + (np.arange(Wb) + 0.5) * BATHY_M
        bathy = np.where(xc[None, :] >= land_boundary_x, 10.0, -40.0) * np.ones((Hb, 1))
        bathy = bathy.astype(np.float32)
        bathy[-1, -1] = NODATA
        owi = (bathy >= 0).astype(np.float16)
        bgt = (bx0, BATHY_M, 0.0, by0, 0.0, -BATHY_M)
        tie_x, tie_y = (bx0, by0) if bathy_raster_type == 1 else (bx0 + BATHY_M / 2, by0 - BATHY_M / 2)
        geo_b = utm_geo(tie_x, tie_y, BATHY_M, bathy_epsg or epsg, bathy_raster_type)
        if with_bathy:
            paths["bathymetry"] = tw.write_tiff(folder / rule_v3.SCENE_FILES["bathymetry"], bathy, geo=geo_b,
                                                nodata=NODATA)
        if with_owi:
            paths["owi_mask"] = tw.write_tiff(folder / rule_v3.SCENE_FILES["owi_mask"], owi, geo=geo_b)
    return SynthScene(scene_id=scene_id, split=split, folder=folder, H=H, W=W, epsg=epsg,
                      geotransform=tuple(float(v) for v in gt),
                      vv16=p["vv"] if with_vv else None, vh16=p["vh"] if with_vh else None,
                      invalid=~np.isfinite(expected_planes(p["vv"], p["vh"])[0]), targets=list(p["targets"]),
                      land_cols=land_cols, bathy=bathy if with_bathy else None,
                      bathy_geotransform=bgt if with_bathy else None, owi=owi if with_owi else None, paths=paths)


class _Geo:
    def __init__(self, gt, epsg):
        self.geotransform, self.epsg = gt, epsg


def pixel_lonlat(scene: SynthScene, rows, cols, offset: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """WGS 84 (lon, lat) of the continuous position (col + offset, row + offset) on the VV raster."""
    r = np.asarray(rows, dtype=np.float64) + offset
    c = np.asarray(cols, dtype=np.float64) + offset
    return geo.pixel_to_lonlat(_Geo(scene.geotransform, scene.epsg), c, r)


# ------------------------------------------------------------------ label files


def _cell(v):
    if v is None or (isinstance(v, str) and v == ""):
        return np.nan
    if isinstance(v, (float, np.floating)):
        return np.nan if v != v else repr(float(v))
    return str(v)


def label_frame(records: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """DataFrame with every column of LABEL_COLUMNS_ALL as pd.read_csv(dtype=str) would return it:
    strings, with None, NaN, "" and absent keys as NaN (an empty CSV field)."""
    rows = [{c: _cell(r.get(c)) for c in LABEL_COLUMNS_ALL} for r in records]
    return pd.DataFrame(rows, columns=list(LABEL_COLUMNS_ALL))


def _broadcast(v, n: int) -> list:
    if isinstance(v, (list, tuple, np.ndarray)):
        if len(v) != n:
            raise ValueError("per-row values need one entry per row")
        return list(v)
    return [v] * n


def label_rows(scene, rows, cols, *, confidence="HIGH", is_vessel="True", source="manual", distance_km="1.5",
               latlon: bool = True, box: bool = True, scene_id: Optional[str] = None) -> pd.DataFrame:
    """Label rows at (rows, cols) for ``scene`` (a SynthScene, or a scene ID string with latlon=False).
    Scalars apply to every row, sequences per row. lat/lon are the WGS 84 position of the pixel centre
    (residual 0 under the centre convention of G0-X 13); boxes are 8 x 6 px around the position."""
    rows = list(np.asarray(rows).tolist()) if not isinstance(rows, list) else rows
    cols = list(np.asarray(cols).tolist()) if not isinstance(cols, list) else cols
    n = len(rows)
    sid = scene_id if scene_id is not None else (scene if isinstance(scene, str) else scene.scene_id)
    lon = lat = [None] * n
    if latlon and n:
        lo, la = pixel_lonlat(scene, np.asarray(rows, dtype=float), np.asarray(cols, dtype=float))
        lon, lat = lo.tolist(), la.tolist()
    conf, vessel, src, dist = (_broadcast(confidence, n), _broadcast(is_vessel, n), _broadcast(source, n),
                               _broadcast(distance_km, n))
    recs = []
    for i in range(n):
        r, c = rows[i], cols[i]
        rec = {"scene_id": sid, "detect_scene_row": r, "detect_scene_column": c, "detect_lat": lat[i],
               "detect_lon": lon[i], "confidence": conf[i], "is_vessel": vessel[i], "source": src[i],
               "distance_from_shore_km": dist[i], "is_fishing": "", "vessel_length_m": "",
               "detect_id": f"{sid}_{i}"}
        if box and isinstance(r, (int, np.integer)) and isinstance(c, (int, np.integer)):
            rec.update({"top": r - 3, "left": c - 4, "bottom": r + 3, "right": c + 4})
        recs.append(rec)
    return label_frame(recs)


def write_label_csv(path, *frames: pd.DataFrame) -> Path:
    """validation.csv / public.csv: the frames concatenated in order, written without an index column."""
    path = Path(path)
    df = pd.concat(frames, ignore_index=True) if frames else label_frame([])
    df.to_csv(path, index=False)
    return path


# ------------------------------------------------------------------ shoreline contours


def contour_npy_bytes(contours: Sequence[np.ndarray], form: str = "object") -> bytes:
    """Bytes of np.save for a contour list: "object" (1-D object array of (n_i, 2) arrays, the ragged
    case), "numeric" (one (n, 2) array; exactly one contour) or "stacked" ((k, n, 2), equal lengths)."""
    if form == "object":
        arr = np.empty(len(contours), dtype=object)
        for i, c in enumerate(contours):
            arr[i] = np.asarray(c, dtype=np.float64)
    elif form == "numeric":
        if len(contours) != 1:
            raise ValueError("form 'numeric' holds exactly one contour")
        arr = np.asarray(contours[0], dtype=np.float64)
    elif form == "stacked":
        arr = np.stack([np.asarray(c, dtype=np.float64) for c in contours])
    else:
        raise ValueError(form)
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=(form == "object"))
    return buf.getvalue()


def write_contour_npy(path, contours: Sequence[np.ndarray], form: str = "object") -> Path:
    path = Path(path)
    path.write_bytes(contour_npy_bytes(contours, form))
    return path


def write_shoreline_archive(path, contours_by_scene: Mapping[str, Sequence[np.ndarray]], *, prefix: str = "",
                            form: str = "object", extra_members: Sequence[Tuple[str, bytes]] = ()) -> Path:
    """A shoreline .tar.gz with members <prefix><id>_shoreline.npy, then ``extra_members`` (name, bytes)."""
    path = Path(path)
    with tarfile.open(path, "w:gz") as tf:
        items = [(f"{prefix}{rule_v3.SHORELINE_FILE_PATTERN.format(scene_id=s)}", contour_npy_bytes(c, form))
                 for s, c in contours_by_scene.items()]
        for name, data in list(items) + list(extra_members):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


# ------------------------------------------------------------------ data-blindness spy (test 19)


def names_real_folder(path) -> bool:
    """String-only (no file-system call): ``path`` (as given or with '~' expanded) equals or lies under
    xroot.REAL_DATA_ROOT or xroot.REAL_LISTS_DIR, compared case-insensitively. Independent of xroot's
    own comparison, so the spy checks the rail rather than repeating it."""
    s = os.fsdecode(os.fspath(path))
    for f in {s, os.path.expanduser(s)}:
        a = os.path.normpath(os.path.abspath(f)).casefold()
        for r in (xroot.REAL_DATA_ROOT, xroot.REAL_LISTS_DIR):
            rr = os.path.normpath(os.path.abspath(os.fspath(r))).casefold()
            if a == rr or a.startswith(rr + os.sep):
                return True
    return False


class RealFolderTouched(AssertionError):
    """A spied file-system call named a real xView3 folder (it was refused, not executed)."""


SPIED_CALLS = ((builtins, "open"), (io, "open"), (os, "stat"), (os, "lstat"), (os, "listdir"), (os, "scandir"),
               (os.path, "exists"), (os.path, "isfile"), (os.path, "isdir"), (pathlib.Path, "stat"),
               (pathlib.Path, "exists"), (pathlib.Path, "is_file"), (pathlib.Path, "is_dir"),
               (pathlib.Path, "open"), (pathlib.Path, "iterdir"), (tarfile, "open"), (np, "load"), (pd, "read_csv"))
_PATH_KEYWORDS = ("file", "path", "name", "filepath_or_buffer", "fname")


def real_folder_spy(monkeypatch) -> list:
    """Install the spy for the rest of the test (monkeypatch undoes it) and return its hit list."""
    hits: list = []

    def wrap(owner, attr):
        orig = getattr(owner, attr)

        def guarded(*a, **k):
            for v in list(a[:1]) + [k.get(x) for x in _PATH_KEYWORDS]:
                if isinstance(v, (str, bytes, os.PathLike)) and names_real_folder(v):
                    hits.append((attr, os.fsdecode(os.fspath(v))))
                    raise RealFolderTouched(f"{attr} called on a real xView3 folder")
            return orig(*a, **k)

        monkeypatch.setattr(owner, attr, guarded)

    for owner, attr in SPIED_CALLS:
        wrap(owner, attr)
    return hits
