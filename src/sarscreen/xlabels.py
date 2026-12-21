"""xView3 label files: parsing, ship sets, label errors, per-cell counts and G0-X items 10 to 14.

Rule version 3.0 (ANALYSIS_RULE_v3.md): section 2.1 (ground truth: ships are HIGH or MEDIUM rows
with ``is_vessel`` True or missing; objects are HIGH or MEDIUM rows; LOW rows enter only the
matching of s8.3 and secondary loss (ii); positions are 0-based (``detect_scene_row``,
``detect_scene_column``) indices on the VV raster; label errors are rows outside the raster, on an
invalid pixel or in a non-unit cell), 2.2 and 2.3 (unit of a ship: r = floor(row / 800) + 1,
c = floor(column / 800) + 1; n_u), 2.7 (secondary ship sets (i) objects, (ii) ships plus LOW rows
with ``is_vessel`` True or missing, (iii) ships whose ``source`` is manual), and section 12, G0-X
items 10 (value check, stop on an unexpected value), 11 (box share, 9999.99 count), 12 (label
error counts, and the completeness of the join of label rows to scenes), 13 (coordinate check) and
14 (ships near a cell border).

Review decisions of 7 Dec 2026 (rule conformance review, MAJOR 6 and 7, MINOR 10 and 11):
``confidence`` is compared exactly (G0-X item 10 grants stripping and lower-casing to ``source``
only, and G9 forbids mapping values after seeing them), so " HIGH" stops; label rows are joined to a
scene by the exact ``scene_id`` (s2.1), and ``label_join_report`` makes the join checkable (rows per
accepted scene, IDs that differ from a manifest ID only after strip and lower-casing, accepted
scenes without a row); G0-X item 14 measures from the integer label position (s2.2: "centre" means
the label position); the box columns are optional (they feed only the G0-X item 11 log, where a
file without them has a box share of 0).

Only ``read_label_file`` touches a file (gate-checked, test 19); everything else is pure.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import geo, rule_v3
from .xroot import Gate
from .xtypes import SceneGeometry, SceneLabels

# pandas' default boolean spellings (pandas._libs.parsers true/false values); G0-X item 10 admits
# exactly these and the pandas default missing-value tokens for is_vessel.
TRUE_TOKENS = ("True", "TRUE", "true")
FALSE_TOKENS = ("False", "FALSE", "false")
CONF_CODE = {c: i for i, c in enumerate(rule_v3.CONFIDENCES)}  # HIGH 0, MEDIUM 1, LOW 2
ERROR_NAMES = {1: "unparseable_position", 2: "outside_raster", 3: "invalid_pixel", 4: "non_unit_cell"}
SET_KEYS = rule_v3.SHIP_SETS + ("low",)  # SceneLabels.sets
COUNT_KEYS = rule_v3.SHIP_SETS + ("any",)  # SceneLabels.counts
NA_KEY = "<NA>"  # key of missing values in logged value counts
# Columns a label file must hold (rule_v3.LABEL_COLUMNS without the box columns, which only feed the
# G0-X item 11 log; a file without them logs a box share of 0).
REQUIRED_LABEL_COLUMNS = tuple(c for c in rule_v3.LABEL_COLUMNS if c not in rule_v3.BOX_COLUMNS)


class LabelValueError(ValueError):
    """G0-X item 10 failure (or a label file without a needed column): stop and ask the author."""


# ------------------------------------------------------------------ reading


def read_label_file(path, *, gate: Gate) -> pd.DataFrame:
    """pd.read_csv(dtype=str, keep_default_na=True) of validation.csv or public.csv (rule_v3.LABEL_FILES),
    plus the column "file_row" = 0-based data-row index (the label-file row order of s8.3 ties).
    Raises LabelValueError if a column of REQUIRED_LABEL_COLUMNS is missing (the box columns of
    rule_v3.BOX_COLUMNS are optional) or "file_row" exists."""
    p = gate.check(path)
    df = pd.read_csv(p, dtype=str, keep_default_na=True)
    missing = [c for c in REQUIRED_LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise LabelValueError(f"label file lacks the columns {missing}")
    if "file_row" in df.columns:
        raise LabelValueError("label file already has a column named file_row")
    df["file_row"] = np.arange(len(df), dtype=np.int64)
    return df


def _counts(values: pd.Series) -> Dict[str, int]:
    vc = values.value_counts(dropna=False)
    out: Dict[str, int] = {}
    for k, n in vc.items():
        key = NA_KEY if (k is None or (isinstance(k, float) and k != k)) else str(k)
        out[key] = out.get(key, 0) + int(n)
    return dict(sorted(out.items()))


def _confidence_codes(conf: pd.Series) -> np.ndarray:
    """int8 codes of the values compared exactly (no strip, case-sensitive: G0-X item 10 says the
    values "lie in {HIGH, MEDIUM, LOW}"; "otherwise stop"); LabelValueError for a missing value or any
    other string, " HIGH" and "high" included."""
    if conf.isna().any():
        raise LabelValueError(f"confidence missing in {int(conf.isna().sum())} rows (G0-X item 10: stop)")
    s = conf.astype(str)
    bad = ~s.isin(rule_v3.CONFIDENCES)
    if bad.any():
        vals = sorted(set(s[bad]))[:10]
        raise LabelValueError(f"confidence values outside {rule_v3.CONFIDENCES} (compared exactly): "
                              f"{[repr(v) for v in vals]} in {int(bad.sum())} rows (G0-X item 10: stop)")
    return s.map(CONF_CODE).to_numpy(dtype=np.int8)


def _vessel_codes(iv: pd.Series) -> np.ndarray:
    """int8: 1 True, 0 False, -1 missing (pandas NA); LabelValueError for any other token."""
    na = iv.isna().to_numpy()
    s = iv.where(~iv.isna(), "")
    t = s.isin(TRUE_TOKENS).to_numpy()
    f = s.isin(FALSE_TOKENS).to_numpy()
    bad = ~(na | t | f)
    if bad.any():
        vals = sorted(set(iv[bad].astype(str)))[:10]
        raise LabelValueError(f"is_vessel values outside True / False / missing: {vals} (G0-X item 10: stop)")
    out = np.full(len(iv), -1, dtype=np.int8)
    out[t] = 1
    out[f] = 0
    return out


def _normalised_source(source: pd.Series) -> pd.Series:
    """source.strip().lower() (G0-X item 10, s2.7 (iii)); missing stays missing."""
    return source.where(source.isna(), source.astype(str).str.strip().str.lower())


def label_value_report(df: pd.DataFrame) -> dict:
    """G0-X item 10. confidence must be exactly one of rule_v3.CONFIDENCES (no strip, case-sensitive);
    is_vessel must be a pandas default true token, false token or missing; otherwise LabelValueError
    (stop and ask the author). Returns the counts of confidence values, of raw is_vessel tokens, of
    source values raw and normalised (strip, lower), and whether rule_v3.MANUAL_SOURCE occurs (loss
    (iii) available; no other value is mapped)."""
    codes = _confidence_codes(df["confidence"])
    vessel = _vessel_codes(df["is_vessel"])
    norm = _normalised_source(df["source"])
    manual = bool((norm == rule_v3.MANUAL_SOURCE).any())
    return {
        "n_rows": int(len(df)),
        "confidence_counts": {c: int(np.count_nonzero(codes == i)) for c, i in CONF_CODE.items()},
        "is_vessel_tokens": _counts(df["is_vessel"]),
        "is_vessel_counts": {"True": int(np.count_nonzero(vessel == 1)), "False": int(np.count_nonzero(vessel == 0)),
                             "missing": int(np.count_nonzero(vessel == -1))},
        "source_raw": _counts(df["source"]),
        "source_normalised": _counts(norm),
        "manual_available": manual,
    }


def label_file_summary(df: pd.DataFrame) -> dict:
    """G0-X item 11: share of rows with all four rule_v3.BOX_COLUMNS present (boxes are not used; a
    file without some box column has no row with a box, so its share is 0, and the missing columns
    are listed) and the number of rows whose distance_from_shore_km parses to exactly 9999.99 (the
    placeholder)."""
    n = int(len(df))
    missing = [c for c in rule_v3.BOX_COLUMNS if c not in df.columns]
    if missing:
        n_box = 0
    else:
        n_box = int(df[list(rule_v3.BOX_COLUMNS)].notna().all(axis=1).sum())
    dist = pd.to_numeric(df["distance_from_shore_km"], errors="coerce")
    return {"n_rows": n, "n_with_box": n_box, "box_share": (float(n_box) / n) if n else None,
            "box_columns_missing": missing,
            "n_distance_placeholder": int((dist == rule_v3.DISTANCE_PLACEHOLDER_KM).sum()),
            "n_distance_missing": int(dist.isna().sum())}


def rows_of_scene(df: pd.DataFrame, scene_id: str) -> pd.DataFrame:
    """Rows whose scene_id equals ``scene_id`` (exact string comparison, s2.1), file order kept.
    ``label_join_report`` checks that this join is complete before the rows are used."""
    return df[(df["scene_id"] == scene_id).to_numpy()]


def _norm_id(s: str) -> str:
    return s.strip().lower()


def label_join_report(df: pd.DataFrame, manifest_ids: Sequence[str], accepted_ids: Sequence[str]) -> dict:
    """Completeness of the exact scene_id join of s2.1 for one split's label file (review MAJOR 6).

    manifest_ids: the scene IDs of the split in the frozen scene manifest; accepted_ids: the accepted
    scenes of the split (each must be a manifest ID). Returns the label rows per accepted scene
    (exact match), the label scene IDs that equal a manifest ID only after strip and lower-casing
    ("near_misses": label ID -> manifest IDs), the accepted scenes without a label row, the label
    scene IDs that match no manifest ID even then ("unmatched", with their row counts) and the number
    of rows without a scene_id. ok iff there is no near miss and every accepted scene has at least one
    row (validation and public scenes are fully labelled, so a scene without a row signals a join
    error: stop and ask the author). Unmatched IDs and rows without an ID are logged only."""
    manifest = [str(m) for m in manifest_ids]
    accepted = [str(a) for a in accepted_ids]
    if len(set(accepted)) != len(accepted):
        raise ValueError("an accepted scene is listed twice")
    outside = sorted(set(accepted) - set(manifest))
    if outside:
        raise ValueError(f"accepted scenes not in the manifest: {outside}")
    ids = df["scene_id"]
    n_missing = int(ids.isna().sum())
    counts = ids.dropna().astype(str).value_counts()
    exact = set(manifest)
    by_norm: Dict[str, List[str]] = {}
    for m in manifest:
        by_norm.setdefault(_norm_id(m), []).append(m)
    near: Dict[str, List[str]] = {}
    unmatched: Dict[str, int] = {}
    for sid, n in sorted(counts.items()):
        if sid in exact:
            continue
        hit = by_norm.get(_norm_id(sid))
        if hit:
            near[sid] = sorted(hit)
        else:
            unmatched[sid] = int(n)
    rows = {a: int(counts.get(a, 0)) for a in accepted}
    zero = [a for a in accepted if rows[a] == 0]
    return {"n_rows": int(len(df)), "n_rows_without_scene_id": n_missing, "n_label_scene_ids": int(counts.size),
            "rows_per_accepted_scene": rows, "accepted_without_rows": zero, "near_misses": near,
            "unmatched": unmatched, "ok": not near and not zero}


# ------------------------------------------------------------------ one scene (s2.1 to s2.3, s2.7)


def _index(values: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """(int64 indices, -1 where unparseable; bool parseable): finite integral numbers only."""
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(x) & (x == np.floor(x)) & (np.abs(x) < 2.0 ** 53)
    return np.where(ok, x, -1.0).astype(np.int64), ok


def _float(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _cell_counts(r: np.ndarray, c: np.ndarray, mask: np.ndarray, geom: SceneGeometry) -> np.ndarray:
    idx = (r[mask] // geom.unit) * geom.C + (c[mask] // geom.unit)
    return np.bincount(idx, minlength=geom.R * geom.C).reshape(geom.R, geom.C).astype(np.int32)


def scene_labels(rows: pd.DataFrame, geom: SceneGeometry, vv: np.ndarray, unit_mask: np.ndarray) -> SceneLabels:
    """Pure. Section 2.1 label errors, in this order of precedence: 1 the position does not parse as
    finite integral numbers; 2 outside [0, H) x [0, W) (the padded margin is outside the raster);
    3 ``vv[row, col]`` not finite (an invalid pixel); 4 the cell (row // 800, col // 800) is not a
    unit. Sets (label-error rows are in none): ship = HIGH or MEDIUM and is_vessel True or missing;
    object = HIGH or MEDIUM; ship_low = ship or (LOW and is_vessel True or missing); manual = ship and
    source.strip().lower() == "manual"; low = LOW. counts[set] = int32 (R, C) ships per cell; counts["any"]
    counts the non-error rows of any confidence (the empty-core test of s7.1)."""
    if vv.shape != (geom.H, geom.W):
        raise ValueError(f"VV plane {vv.shape} differs from the scene geometry {(geom.H, geom.W)}")
    unit_mask = np.asarray(unit_mask, dtype=bool)
    if unit_mask.shape != (geom.R, geom.C):
        raise ValueError(f"unit mask {unit_mask.shape} differs from the cell grid {(geom.R, geom.C)}")
    n = int(len(rows))
    if n and not (rows["scene_id"] == geom.scene_id).all():
        raise ValueError(f"rows of another scene passed for {geom.scene_id}")
    file_row = rows["file_row"].to_numpy(dtype=np.int64)
    r, rok = _index(rows["detect_scene_row"])
    c, cok = _index(rows["detect_scene_column"])
    err = np.zeros(n, dtype=np.int8)
    pos = rok & cok
    err[~pos] = 1
    inside = pos & (r >= 0) & (r < geom.H) & (c >= 0) & (c < geom.W)
    err[pos & ~inside] = 2
    ii = np.flatnonzero(inside)
    fin = np.isfinite(vv[r[ii], c[ii]])
    err[ii[~fin]] = 3
    jj = ii[fin]
    is_unit = unit_mask[r[jj] // geom.unit, c[jj] // geom.unit]
    err[jj[~is_unit]] = 4
    r = np.where(pos, r, -1)
    c = np.where(pos, c, -1)

    conf = _confidence_codes(rows["confidence"])
    vessel = _vessel_codes(rows["is_vessel"])
    manual = (_normalised_source(rows["source"]) == rule_v3.MANUAL_SOURCE).to_numpy(dtype=bool)
    ok = err == 0
    hm = conf <= CONF_CODE["MEDIUM"]
    low = conf == CONF_CODE["LOW"]
    vessel_or_missing = vessel != 0
    ship = ok & hm & vessel_or_missing
    sets = {"ship": ship, "object": ok & hm, "ship_low": ship | (ok & low & vessel_or_missing),
            "manual": ship & manual, "low": ok & low}
    counts = {k: _cell_counts(r, c, sets[k], geom) for k in rule_v3.SHIP_SETS}
    counts["any"] = _cell_counts(r, c, ok, geom)
    return SceneLabels(scene_id=geom.scene_id, file_row=file_row, row=r, col=c, confidence=conf,
                       is_vessel=vessel, manual=manual, distance_km=_float(rows["distance_from_shore_km"]),
                       lat=_float(rows["detect_lat"]), lon=_float(rows["detect_lon"]), error=err,
                       sets={k: sets[k] for k in SET_KEYS}, counts={k: counts[k] for k in COUNT_KEYS})


def ship_positions(labels: SceneLabels, ship_set: str = "ship") -> Tuple[np.ndarray, np.ndarray]:
    """(rows int64, cols int64) of the members of a set, file order."""
    m = labels.sets[ship_set]
    return labels.row[m].astype(np.int64), labels.col[m].astype(np.int64)


# ------------------------------------------------------------------ G0-X items 12 to 14


def _tally(labels: Sequence[SceneLabels]) -> dict:
    err = np.concatenate([lab.error for lab in labels]) if labels else np.zeros(0, np.int8)
    out = {"n_rows": int(err.size), "n_errors": int(np.count_nonzero(err))}
    out.update({name: int(np.count_nonzero(err == code)) for code, name in ERROR_NAMES.items()})
    return out


def label_error_counts(labels: Sequence[SceneLabels], splits: Optional[Sequence[str]] = None) -> dict:
    """G0-X item 12: label errors per code ("total", "per_scene" and, with ``splits`` given in the
    order of ``labels``, "per_split"). Error 1 (unparseable position) is counted with the three
    errors of section 2.1 and excluded in the same way."""
    ids = [lab.scene_id for lab in labels]
    if len(set(ids)) != len(ids):
        raise ValueError("a scene appears twice")
    out = {"total": _tally(labels), "per_scene": {lab.scene_id: _tally([lab]) for lab in labels}}
    if splits is not None:
        if len(splits) != len(labels):
            raise ValueError("one split per scene")
        out["per_split"] = {s: _tally([lab for lab, t in zip(labels, splits) if t == s])
                            for s in sorted(set(splits))}
    return out


def coordinate_residuals(labels: SceneLabels, geom: SceneGeometry) -> Dict[str, np.ndarray]:
    """G0-X item 13 for the HIGH and MEDIUM rows that are not label errors: (col_f, row_f) =
    geo.lonlat_to_pixel(geom, lon, lat) (UTM forward, inverse geotransform; continuous pixel-corner
    coordinates); "centre" = hypot(col_f - (col + 0.5), row_f - (row + 0.5)), "corner" =
    hypot(col_f - col, row_f - row) (float64; NaN where lat or lon is missing); "file_row" of each."""
    m = (labels.error == 0) & (labels.confidence <= CONF_CODE["MEDIUM"])
    lon, lat = labels.lon[m], labels.lat[m]
    r, c = labels.row[m].astype(np.float64), labels.col[m].astype(np.float64)
    with np.errstate(invalid="ignore"):
        col_f, row_f = geo.lonlat_to_pixel(geom, lon, lat)
    col_f, row_f = np.asarray(col_f, dtype=np.float64), np.asarray(row_f, dtype=np.float64)
    return {"centre": np.hypot(col_f - (c + rule_v3.PIXEL_CENTRE_OFFSET), row_f - (r + rule_v3.PIXEL_CENTRE_OFFSET)),
            "corner": np.hypot(col_f - c, row_f - r), "file_row": labels.file_row[m]}


def coordinate_check(residuals: Sequence[Mapping[str, np.ndarray]]) -> dict:
    """G0-X item 13 for one split (the residuals of its scenes): share of residuals <= 3 px under each
    convention (a missing residual counts as above 3 px); ok iff the larger share is >= 0.95. A split
    without any HIGH or MEDIUM row is not ok (nothing verifies the coordinates: stop and ask)."""
    cen = np.concatenate([np.asarray(x["centre"], dtype=np.float64) for x in residuals]) if residuals else np.zeros(0)
    cor = np.concatenate([np.asarray(x["corner"], dtype=np.float64) for x in residuals]) if residuals else np.zeros(0)
    n = int(cen.size)
    if n == 0:
        return {"n": 0, "share_centre": None, "share_corner": None, "larger": None, "convention": None,
                "ok": False, "reason": "no HIGH or MEDIUM row without a label error"}
    lim = rule_v3.G0X_COORD_RESIDUAL_PX
    with np.errstate(invalid="ignore"):
        s_cen = float(np.count_nonzero(cen <= lim)) / n
        s_cor = float(np.count_nonzero(cor <= lim)) / n
    larger = max(s_cen, s_cor)
    return {"n": n, "share_centre": s_cen, "share_corner": s_cor, "larger": larger,
            "convention": "centre" if s_cen >= s_cor else "corner",
            "ok": bool(larger >= rule_v3.G0X_COORD_MIN_SHARE), "reason": None}


def _border_distance(v: np.ndarray, n_cells: int, unit: int) -> np.ndarray:
    if n_cells <= 1:
        return np.full(v.shape, np.inf)
    k = np.clip(np.rint(v / unit), 1, n_cells - 1)
    return np.abs(v - k * unit)


def near_cell_border(labels: SceneLabels, geom: SceneGeometry, px: float = rule_v3.G0X_CELL_BORDER_PX) -> np.ndarray:
    """G0-X item 14, bool over the ships (set "ship", file order): the distance from the ship centre,
    which s2.2 defines as the integer label position (x = col, y = row), to the nearest internal cell
    border (x = 800 k for k = 1..C - 1, or y = 800 k for k = 1..R - 1; raster and padding edges are not
    cell borders) is <= px. With px = 5 the columns 795 to 805 are near the border x = 800."""
    r, c = ship_positions(labels, "ship")
    x = c.astype(np.float64)
    y = r.astype(np.float64)
    d = np.minimum(_border_distance(x, geom.C, geom.unit), _border_distance(y, geom.R, geom.unit))
    return d <= px


# ------------------------------------------------------------------ cache round trip


_FIELDS = ("file_row", "row", "col", "confidence", "is_vessel", "manual", "distance_km", "lat", "lon", "error")


def label_arrays(labels: SceneLabels) -> Dict[str, np.ndarray]:
    """Flat arrays for xview3.save_cache ("label rows per unit", s15 Phase-1 caches)."""
    out = {"scene_id": np.array([labels.scene_id])}
    out.update({k: np.asarray(getattr(labels, k)) for k in _FIELDS})
    out.update({f"set_{k}": np.asarray(v) for k, v in labels.sets.items()})
    out.update({f"count_{k}": np.asarray(v) for k, v in labels.counts.items()})
    return out


def labels_from_arrays(scene_id: str, arrays: Mapping[str, np.ndarray]) -> SceneLabels:
    """Inverse of label_arrays; raises KeyError for a missing array and ValueError for another scene."""
    if "scene_id" in arrays and str(np.asarray(arrays["scene_id"]).reshape(-1)[0]) != scene_id:
        raise ValueError(f"cached labels belong to another scene than {scene_id}")
    missing: List[str] = [k for k in _FIELDS if k not in arrays]
    missing += [f"set_{k}" for k in SET_KEYS if f"set_{k}" not in arrays]
    missing += [f"count_{k}" for k in COUNT_KEYS if f"count_{k}" not in arrays]
    if missing:
        raise KeyError(f"cached labels lack {missing}")
    a = {k: np.asarray(arrays[k]) for k in _FIELDS}
    return SceneLabels(scene_id=scene_id, file_row=a["file_row"].astype(np.int64), row=a["row"].astype(np.int64),
                       col=a["col"].astype(np.int64), confidence=a["confidence"].astype(np.int8),
                       is_vessel=a["is_vessel"].astype(np.int8), manual=a["manual"].astype(bool),
                       distance_km=a["distance_km"].astype(np.float64), lat=a["lat"].astype(np.float64),
                       lon=a["lon"].astype(np.float64), error=a["error"].astype(np.int8),
                       sets={k: np.asarray(arrays[f"set_{k}"]).astype(bool) for k in SET_KEYS},
                       counts={k: np.asarray(arrays[f"count_{k}"]).astype(np.int32) for k in COUNT_KEYS})
