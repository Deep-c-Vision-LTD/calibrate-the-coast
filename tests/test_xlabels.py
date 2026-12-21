"""Tests of sarscreen.xlabels (rule version 3.0, section 15 test (17), G0-X items 10 to 14).

Synthetic label files only (tests/_xsynth.py) under tmp_path; expected sets, counts and errors are
written out by hand from the rule text (sections 2.1 to 2.3, 2.7 and 12).
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

import _xsynth as xs
from sarscreen import rule_v3, xlabels, xroot, xview3
from sarscreen.xtypes import SceneGeometry

GT = (xs.X0, 10.0, 0.0, xs.Y0, 0.0, -10.0)


def _scene(H=1000, W=1300, sid="s1", unit=800):
    """SceneGeometry, a VV plane with an invalid 100 x 100 corner, and a unit mask where cell (2, 2) is
    not a unit."""
    g = SceneGeometry(scene_id=sid, split="validation", H=H, W=W, geotransform=GT, epsg=xs.EPSG, unit=unit)
    vv = np.full((H, W), -20.0, np.float32)
    vv[:100, :100] = np.nan
    um = np.ones((g.R, g.C), bool)
    if g.R > 1 and g.C > 1:
        um[1, 1] = False
    return g, vv, um


def _with_file_row(df):
    df = df.copy()
    df["file_row"] = np.arange(len(df), dtype=np.int64)
    return df


def _labels(g, vv, um, rows, cols, **kw):
    df = _with_file_row(xs.label_rows(g, rows, cols, **kw))
    return xlabels.scene_labels(df, g, vv, um)


# ------------------------------------------------------------------ s15 (17): sets


@pytest.mark.s15(17)
def test_s15_17_ship_object_low_sets_all_combinations():
    """s2.1, s2.7: every confidence x is_vessel combination at valid positions."""
    g, vv, um = _scene()
    conf = ["HIGH", "HIGH", "HIGH", "MEDIUM", "MEDIUM", "MEDIUM", "LOW", "LOW", "LOW"]
    vessel = ["True", "False", "", "True", "False", "", "True", "False", ""]
    source = ["manual", "manual", "AIS", "AIS/Manual", "manual", " Manual ", "manual", "manual", "manual"]
    lab = _labels(g, vv, um, [200 + 10 * i for i in range(9)], [300] * 9, confidence=conf, is_vessel=vessel,
                  source=source)
    T, F = True, False
    assert lab.sets["ship"].tolist() == [T, F, T, T, F, T, F, F, F]
    assert lab.sets["object"].tolist() == [T, T, T, T, T, T, F, F, F]
    assert lab.sets["ship_low"].tolist() == [T, F, T, T, F, T, T, F, T]
    assert lab.sets["low"].tolist() == [F, F, F, F, F, F, T, T, T]
    assert lab.sets["manual"].tolist() == [T, F, F, F, F, T, F, F, F]  # ships with source "manual" only
    assert lab.confidence.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2] and lab.confidence.dtype == np.int8
    assert lab.is_vessel.tolist() == [1, 0, -1, 1, 0, -1, 1, 0, -1] and lab.is_vessel.dtype == np.int8
    assert (lab.error == 0).all() and lab.n == 9
    assert set(lab.sets) == set(rule_v3.SHIP_SETS) | {"low"}
    assert set(lab.counts) == set(rule_v3.SHIP_SETS) | {"any"}
    assert lab.counts["ship"].sum() == 4 and lab.counts["object"].sum() == 6
    assert lab.counts["ship_low"].sum() == 6 and lab.counts["manual"].sum() == 2 and lab.counts["any"].sum() == 9
    r, c = xlabels.ship_positions(lab)
    assert r.tolist() == [200, 220, 230, 250] and c.tolist() == [300] * 4 and r.dtype == np.int64
    assert xlabels.ship_positions(lab, "low")[0].tolist() == [260, 270, 280]


@pytest.mark.s15(17)
def test_s15_17_missing_is_vessel_counts_as_vessel(tmp_path):
    """Through the CSV reader: the pandas default NA tokens are missing, and missing counts as a vessel."""
    g, vv, um = _scene()
    tokens = ["", "NA", "nan", "None", "NULL", "N/A", "True", "TRUE", "true", "False", "FALSE", "false"]
    df = xs.label_rows(g, [200 + i for i in range(12)], [400] * 12, is_vessel=tokens, confidence="MEDIUM")
    p = xs.write_label_csv(tmp_path / "validation.csv", df)
    got = xlabels.read_label_file(p, gate=xroot.synthetic_gate(tmp_path))
    lab = xlabels.scene_labels(xlabels.rows_of_scene(got, "s1"), g, vv, um)
    assert lab.is_vessel.tolist() == [-1] * 6 + [1] * 3 + [0] * 3
    assert lab.sets["ship"].tolist() == [True] * 9 + [False] * 3
    assert lab.sets["object"].all()
    rep = xlabels.label_value_report(got)
    assert rep["is_vessel_counts"] == {"True": 3, "False": 3, "missing": 6}
    assert rep["is_vessel_tokens"] == {"<NA>": 6, "FALSE": 1, "False": 1, "TRUE": 1, "True": 1, "false": 1, "true": 1}


@pytest.mark.s15(17)
def test_s15_17_manual_only_mapping():
    """G0-X 10, s2.7 (iii): "manual" after lower-casing and stripping spaces; nothing else maps to it."""
    srcs = [" Manual ", "MANUAL", "manual", "AIS/Manual", "ais", "", "manual\t", "manually", "auto manual"]
    g, vv, um = _scene()
    df = xs.label_rows(g, [200 + i for i in range(len(srcs))], [500] * len(srcs), source=srcs)
    lab = xlabels.scene_labels(_with_file_row(df), g, vv, um)
    assert lab.manual.tolist() == [True, True, True, False, False, False, True, False, False]
    assert lab.sets["manual"].tolist() == lab.manual.tolist()  # all rows are HIGH vessels here
    rep = xlabels.label_value_report(df)
    assert rep["manual_available"] is True
    assert rep["source_normalised"]["manual"] == 4 and rep["source_normalised"]["<NA>"] == 1
    assert rep["source_raw"][" Manual "] == 1 and rep["source_raw"]["MANUAL"] == 1
    none = xs.label_rows(g, [200, 201], [500, 500], source=["AIS", "AIS/Manual"])
    rep2 = xlabels.label_value_report(none)
    assert rep2["manual_available"] is False and rep2["source_raw"] == {"AIS": 1, "AIS/Manual": 1}


# ------------------------------------------------------------------ s15 (17): label errors


@pytest.mark.s15(17)
def test_s15_17_label_errors_precedence_and_exclusion():
    """s2.1: 1 unparseable, 2 outside [0, H) x [0, W) (padding included), 3 invalid pixel, 4 non-unit
    cell; error rows are in no set and no count."""
    g, vv, um = _scene()
    rows = ["abc", "1.5", "", "inf", "-1", "1000", "5", "1500", "50", "900", "12", "12.0", "1e2"]
    cols = ["5", "5", "5", "5", "5", "5", "1300", "5", "50", "900", "1200", "1200", "7"]
    expect = [1, 1, 1, 1, 2, 2, 2, 2, 3, 4, 0, 0, 0]
    lab = _labels(g, vv, um, rows, cols, latlon=False)
    assert lab.error.tolist() == expect and lab.error.dtype == np.int8
    assert lab.row.tolist()[:4] == [-1] * 4 and lab.col.tolist()[:4] == [-1] * 4
    assert lab.row.tolist()[4:] == [-1, 1000, 5, 1500, 50, 900, 12, 12, 100]
    assert lab.col.tolist()[10:] == [1200, 1200, 7]
    ok = np.array(expect) == 0
    for k in xlabels.SET_KEYS:
        assert not lab.sets[k][~ok].any()
    assert lab.sets["ship"].tolist() == ok.tolist()
    assert lab.counts["any"].tolist() == [[1, 2], [0, 0]] and lab.counts["ship"].tolist() == [[1, 2], [0, 0]]
    other_g, other_vv, other_um = _scene(sid="s2")
    other = _labels(other_g, other_vv, other_um, [10], [10], latlon=False)  # invalid pixel
    counts = xlabels.label_error_counts([lab, other], splits=["validation", "validation"])
    assert counts["total"] == {"n_rows": 14, "n_errors": 11, "unparseable_position": 4, "outside_raster": 4,
                               "invalid_pixel": 2, "non_unit_cell": 1}
    assert counts["per_scene"]["s2"]["invalid_pixel"] == 1
    assert counts["per_split"]["validation"] == counts["total"]
    assert set(xlabels.label_error_counts([lab])) == {"total", "per_scene"}
    with pytest.raises(ValueError):
        xlabels.label_error_counts([lab, lab])
    with pytest.raises(ValueError):
        xlabels.label_error_counts([lab], splits=["validation", "public"])


@pytest.mark.s15(17)
def test_s15_17_per_cell_counts_hand_computed():
    g, vv, um = _scene()
    rows = [100, 799, 10, 10, 850, 850, 300]
    cols = [100, 799, 800, 1299, 10, 10, 300]
    conf = ["HIGH", "MEDIUM", "HIGH", "LOW", "HIGH", "MEDIUM", "LOW"]
    vessel = ["True", "", "False", "True", "True", "False", "False"]
    lab = _labels(g, vv, um, rows, cols, confidence=conf, is_vessel=vessel, latlon=False)
    assert lab.counts["ship"].tolist() == [[2, 0], [1, 0]]
    assert lab.counts["object"].tolist() == [[2, 1], [2, 0]]
    assert lab.counts["ship_low"].tolist() == [[2, 1], [1, 0]]
    assert lab.counts["any"].tolist() == [[3, 2], [2, 0]]
    assert all(v.dtype == np.int32 and v.shape == (2, 2) for v in lab.counts.values())


def test_scene_labels_empty_and_wrong_scene():
    g, vv, um = _scene()
    empty = xlabels.rows_of_scene(_with_file_row(xs.label_rows(g, [10], [10], scene_id="other", latlon=False)), "s1")
    lab = xlabels.scene_labels(empty, g, vv, um)
    assert lab.n == 0 and all(v.size == 0 for v in lab.sets.values())
    assert all(v.shape == (2, 2) and v.sum() == 0 for v in lab.counts.values())
    with pytest.raises(ValueError):
        xlabels.scene_labels(_with_file_row(xs.label_rows("s2", [10], [10], latlon=False)), g, vv, um)
    with pytest.raises(ValueError):
        xlabels.scene_labels(empty, g, vv[:-1], um)
    with pytest.raises(ValueError):
        xlabels.scene_labels(empty, g, vv, um[:1])


# ------------------------------------------------------------------ s15 (17): G0-X items 10 and 11


@pytest.mark.s15(17)
def test_s15_17_value_report_stops_on_unexpected_values():
    """G0-X 10: confidence compared exactly (no strip, case-sensitive); anything else stops."""
    g, _, _ = _scene()
    base = dict(latlon=False)
    ok = xs.label_rows(g, [1, 2, 3], [1, 2, 3], confidence=["HIGH", "MEDIUM", "LOW"], **base)
    rep = xlabels.label_value_report(ok)
    assert rep["confidence_counts"] == {"HIGH": 1, "MEDIUM": 1, "LOW": 1} and "confidence_stripped_rows" not in rep
    for bad in (["high"], ["VERY"], [""], ["Low"], [" MEDIUM "], ["HIGH "], [" HIGH"], ["LOW\t"]):
        with pytest.raises(xlabels.LabelValueError):
            xlabels.label_value_report(xs.label_rows(g, [1], [1], confidence=bad, **base))
    with pytest.raises(xlabels.LabelValueError, match="' HIGH'"):
        xlabels.scene_labels(_with_file_row(xs.label_rows(g, [1], [1], confidence=[" HIGH"], **base)), *_scene())
    for bad in (["yes"], ["1"], [" True"], ["T"], ["0"]):
        with pytest.raises(xlabels.LabelValueError):
            xlabels.label_value_report(xs.label_rows(g, [1], [1], is_vessel=bad, **base))
    with pytest.raises(xlabels.LabelValueError):  # scene_labels refuses the same values
        xlabels.scene_labels(_with_file_row(xs.label_rows(g, [1], [1], is_vessel=["yes"], **base)), *_scene())


@pytest.mark.s15(17)
def test_s15_17_placeholder_count_and_box_share():
    """G0-X 11: 9999.99 counted by its float value; box share = rows with all four box columns."""
    g, _, _ = _scene()
    df = xs.label_rows(g, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], distance_km=["9999.99", "9999.990", "9999.98", "", "1.2"],
                       latlon=False)
    df.loc[4, "left"] = ""
    df.loc[3, "top"] = ""
    s = xlabels.label_file_summary(pd.read_csv(io.StringIO(df.to_csv(index=False)), dtype=str))
    assert s == {"n_rows": 5, "n_with_box": 3, "box_share": 0.6, "box_columns_missing": [],
                 "n_distance_placeholder": 2, "n_distance_missing": 1}
    assert xlabels.label_file_summary(df.iloc[:0])["box_share"] is None
    # box columns are optional: a file without (some of) them logs a box share of 0 (review MINOR 11)
    nobox = xlabels.label_file_summary(df.drop(columns=list(rule_v3.BOX_COLUMNS)))
    assert nobox["n_with_box"] == 0 and nobox["box_share"] == 0.0 and nobox["box_columns_missing"] == list(rule_v3.BOX_COLUMNS)
    assert xlabels.label_file_summary(df.drop(columns=["left"]))["box_columns_missing"] == ["left"]


def test_read_label_file_and_rows_of_scene(tmp_path):
    g, _, _ = _scene()
    a = xs.label_rows(g, [1, 2], [1, 2], latlon=False)
    b = xs.label_rows("abc ", [3], [3], latlon=False)
    c = xs.label_rows("ABC", [4], [4], latlon=False)
    d = xs.label_rows(g, [5], [5], latlon=False)
    p = xs.write_label_csv(tmp_path / "public.csv", a, b, c, d)
    gate = xroot.synthetic_gate(tmp_path)
    df = xlabels.read_label_file(p, gate=gate)
    assert df["file_row"].tolist() == [0, 1, 2, 3, 4] and df["file_row"].dtype == np.int64
    assert df["detect_scene_row"].tolist() == ["1", "2", "3", "4", "5"]  # strings (dtype=str)
    s1 = xlabels.rows_of_scene(df, "s1")
    assert s1["file_row"].tolist() == [0, 1, 4]
    assert xlabels.rows_of_scene(df, "abc").empty and len(xlabels.rows_of_scene(df, "abc ")) == 1
    assert xlabels.rows_of_scene(df, "abc")["file_row"].size == 0
    df.drop(columns=["confidence", "file_row"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(xlabels.LabelValueError, match="confidence"):
        xlabels.read_label_file(tmp_path / "bad.csv", gate=gate)
    df.to_csv(tmp_path / "dup.csv", index=False)  # already has file_row
    with pytest.raises(xlabels.LabelValueError, match="file_row"):
        xlabels.read_label_file(tmp_path / "dup.csv", gate=gate)
    with pytest.raises(xroot.DataAccessRefused):
        xlabels.read_label_file(p, gate=xroot.synthetic_gate(tmp_path / "elsewhere"))
    with pytest.raises(xroot.DataAccessRefused):
        xlabels.read_label_file(p, gate=xroot.synthetic_gate(tmp_path, purpose="hash"))
    # the box columns are optional (they feed only the G0-X item 11 log)
    df.drop(columns=["file_row", "top", "left", "bottom", "right"]).to_csv(tmp_path / "nobox.csv", index=False)
    nb = xlabels.read_label_file(tmp_path / "nobox.csv", gate=gate)
    assert nb["file_row"].tolist() == [0, 1, 2, 3, 4] and "top" not in nb.columns
    assert set(xlabels.REQUIRED_LABEL_COLUMNS) == set(rule_v3.LABEL_COLUMNS) - set(rule_v3.BOX_COLUMNS)


@pytest.mark.s15(17)
def test_s15_17_label_join_report_exact_ids_and_completeness():
    """s2.1 join by the exact scene_id (review MAJOR 6): near misses and accepted scenes without rows stop."""
    frames = [xs.label_rows(s, [1], [1], latlon=False) for s in ("S1", "S1 ", "s2", "S3", "other")]
    df = pd.concat(frames, ignore_index=True)
    rep = xlabels.label_join_report(df, ["S1", "S2", "S3"], ["S1", "S2"])
    assert rep["rows_per_accepted_scene"] == {"S1": 1, "S2": 0} and rep["accepted_without_rows"] == ["S2"]
    assert rep["near_misses"] == {"S1 ": ["S1"], "s2": ["S2"]} and rep["unmatched"] == {"other": 1}
    assert rep["ok"] is False and rep["n_label_scene_ids"] == 5 and rep["n_rows"] == 5
    good = xlabels.label_join_report(df.iloc[[0, 3, 4]], ["S1", "S2", "S3"], ["S1", "S3"])
    assert good["ok"] and good["near_misses"] == {} and good["rows_per_accepted_scene"] == {"S1": 1, "S3": 1}
    for bad_accepted in (["S1", "S1"], ["S9"]):
        with pytest.raises(ValueError):
            xlabels.label_join_report(df, ["S1", "S2", "S3"], bad_accepted)


# ------------------------------------------------------------------ s15 (17): G0-X items 13 and 14


@pytest.mark.s15(17)
def test_s15_17_coordinate_residuals_and_check():
    """G0-X 13: lat/lon written at the pixel centre give residual 0 (centre) and sqrt(0.5) (corner)."""
    g, vv, um = _scene()
    rows = list(range(200, 220))
    cols = list(range(300, 320))
    lab = _labels(g, vv, um, rows, cols)
    res = xlabels.coordinate_residuals(lab, g)
    assert res["centre"].shape == (20,) and np.abs(res["centre"]).max() < 1e-6
    assert np.allclose(res["corner"], np.sqrt(0.5), atol=1e-6)
    assert res["file_row"].tolist() == list(range(20))
    chk = xlabels.coordinate_check([res])
    assert chk["ok"] and chk["convention"] == "centre" and chk["share_centre"] == 1.0 and chk["share_corner"] == 1.0
    # upper-left-corner convention: positions written at (x, y)
    df = _with_file_row(xs.label_rows(g, rows, cols))
    lon, lat = xs.pixel_lonlat(g, rows, cols, offset=0.0)
    df["detect_lon"], df["detect_lat"] = [repr(float(v)) for v in lon], [repr(float(v)) for v in lat]
    res_c = xlabels.coordinate_residuals(xlabels.scene_labels(df, g, vv, um), g)
    assert np.abs(res_c["corner"]).max() < 1e-6
    # two of 20 rows shifted by 5 px and one without lat/lon: 17 / 20 = 0.85 < 0.95 -> stop
    lon5, lat5 = xs.pixel_lonlat(g, [rows[0] + 5, rows[1]], [cols[0], cols[1] + 5])
    df = _with_file_row(xs.label_rows(g, rows, cols))
    df.loc[0, "detect_lon"], df.loc[0, "detect_lat"] = repr(float(lon5[0])), repr(float(lat5[0]))
    df.loc[1, "detect_lon"], df.loc[1, "detect_lat"] = repr(float(lon5[1])), repr(float(lat5[1]))
    df.loc[2, "detect_lat"] = ""
    res_bad = xlabels.coordinate_residuals(xlabels.scene_labels(df, g, vv, um), g)
    assert np.isnan(res_bad["centre"][2]) and abs(res_bad["centre"][0] - 5.0) < 1e-6
    chk = xlabels.coordinate_check([res_bad])
    assert chk["share_centre"] == 0.85 and not chk["ok"]
    assert xlabels.coordinate_check([res_bad, res, res])["ok"]  # 57 / 60 = 0.95: at the limit, ok
    # LOW rows and label errors are not checked
    lab2 = _labels(g, vv, um, [10, 300, 400], [10, 300, 400], confidence=["HIGH", "LOW", "MEDIUM"])
    assert xlabels.coordinate_residuals(lab2, g)["centre"].size == 1
    empty = xlabels.coordinate_check([])
    assert empty["n"] == 0 and empty["ok"] is False


@pytest.mark.s15(17)
def test_s15_17_near_cell_border_hand_cases():
    """G0-X 14: internal borders at x = 800 and y = 800 for H = 1000, W = 1300; measured from the integer
    label position (s2.2: "centre" means the label position), columns 795 to 805 lie within 5 px;
    raster and padding edges are not cell borders."""
    g, vv, um = _scene()
    cols = list(range(793, 807)) + [0, 1299, 400]
    rows = [400] * 14 + [400, 400, 799]
    lab = _labels(g, vv, um, rows, cols, latlon=False)
    got = xlabels.near_cell_border(lab, g)
    expect = [False, False] + [True] * 11 + [False] + [False, False, True]
    assert got.tolist() == expect
    assert xlabels.near_cell_border(lab, g, px=0.5).sum() == 1  # only column 800 (the row 799 ship is 1 px away)
    assert xlabels.near_cell_border(lab, g, px=1).sum() == 4  # columns 799, 800, 801 and the row 799 ship
    g1, vv1, um1 = _scene(H=500, W=500)  # one cell: no internal border
    lab1 = _labels(g1, vv1, um1, [250, 499], [499, 250], latlon=False)
    assert not xlabels.near_cell_border(lab1, g1).any()
    # only ships count (LOW rows and non-vessels are not in the result)
    lab3 = _labels(g, vv, um, [400, 400], [800, 800], confidence=["LOW", "HIGH"], is_vessel=["True", "False"],
                   latlon=False)
    assert xlabels.near_cell_border(lab3, g).size == 0


# ------------------------------------------------------------------ cache round trip


def test_label_arrays_round_trip_through_the_cache(tmp_path):
    g, vv, um = _scene()
    lab = _labels(g, vv, um, [200, 300, 5, 900], [300, 400, 5, 900],
                  confidence=["HIGH", "LOW", "MEDIUM", "HIGH"], is_vessel=["", "True", "False", "True"])
    p = xview3.cache_path(tmp_path, "s1", "labels")
    xview3.save_cache(p, xlabels.label_arrays(lab), {"scene_id": "s1"})
    arrays, meta = xview3.load_cache(p)
    back = xlabels.labels_from_arrays("s1", arrays)
    for k in ("file_row", "row", "col", "confidence", "is_vessel", "manual", "error"):
        assert np.array_equal(getattr(back, k), getattr(lab, k)) and getattr(back, k).dtype == getattr(lab, k).dtype
    for k in ("distance_km", "lat", "lon"):
        assert np.array_equal(getattr(back, k), getattr(lab, k), equal_nan=True)
    assert all(np.array_equal(back.sets[k], lab.sets[k]) for k in lab.sets)
    assert all(np.array_equal(back.counts[k], lab.counts[k]) for k in lab.counts)
    with pytest.raises(ValueError):
        xlabels.labels_from_arrays("s2", arrays)
    del arrays["count_any"]
    with pytest.raises(KeyError):
        xlabels.labels_from_arrays("s1", arrays)
