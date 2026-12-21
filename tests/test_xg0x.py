"""Tests of sarscreen.xg0x (G0-X items 1 to 15, rule version 3.0 section 12) and scripts/x_g0x.py.

Synthetic data only: scenes, label files and shoreline archives written under tmp_path with
tests/_xsynth.py and tests/_tiffwrite.py, read through xroot.synthetic_gate(tmp_path). Every
consequence is checked against the rule text (section 12 items, section 1 replacement, section 14
contingents) and AMENDMENT_2.md G8. The script's command line is only checked for its refusals: it
opens the real gate (xroot.open_gate), which refuses during the test run.

Code round R4a (INTERFACES.md sections 20.8 to 20.10): a labels run through main() is bound to the passing item 9
record of its label file and, for the public split, to the phase-1 D order and the complete T seal of a project P;
the tests here that reach the parse bind their synthetic label file and seal their synthetic T (helpers of
tests/test_x_g0x_binding.py, where the binding itself is tested), and the public shoreline archive is bound to its
item 9 record.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _tiffwrite as tw
import _xsynth as xs
import test_x_g0x_binding as gb
import x_download
import x_g0x
import x_holds
from sarscreen import geotiff, rule_v3, xg0x, xlabels, xmask, xroot, xview3
from sarscreen.xtypes import AlignmentResult, SceneGeometry, ValidityGrid

GT = (xs.X0, 10.0, 0.0, xs.Y0, 0.0, -10.0)
H, W = 300, 420  # one 800 px cell; land at the right edge in the scenes with land


@pytest.fixture(autouse=True)
def _g0x_project(tmp_path_factory, monkeypatch):
    """R4a (INTERFACES.md section 20.8): a labels run without an injected project takes P from x_g0x._cache_project
    (the code's call of xp2run.cache_project); here a temporary project with a synthetic gate report. Sealed T
    caches get their write bits back afterwards."""
    proj = gb.make_project(tmp_path_factory.mktemp("g0x_project"))
    monkeypatch.setattr(x_g0x, "_cache_project", lambda: proj, raising=False)
    yield proj
    gb.restore_sealed()


def _bind_labels(csv, split):
    """R4a B2: the label file bound to a passing item 9 record of its bytes (INTERFACES.md section 20.8)."""
    gb.put_item9(split, "label", csv)


def _bind_public(tmp_path, monkeypatch, root, t_order, name):
    """R4a B2 and B4: public.csv bound to its item 9 record, the phase-1 D order logged and the complete T seal of
    ``t_order`` under a fresh project P (sealed caches are read-only, so each T gets its own P)."""
    _bind_labels(root / "public.csv", "public")
    proj = gb.make_project(tmp_path / f"proj_{name}")
    monkeypatch.setattr(x_g0x, "_cache_project", lambda: proj, raising=False)
    gb.put_d_sets()
    gb.seal(proj, list(t_order))


def _info(tmp_path, name="a.tif", shape=(32, 48), **kw):
    p = tw.write_tiff(tmp_path / name, np.zeros(shape, np.float16), geo=xs.utm_geo(xs.X0, xs.Y0, 10.0), **kw)
    return geotiff.parse_tiff(p)


def _geom(sid="s1", h=H, w=W):
    return SceneGeometry(scene_id=sid, split="validation", H=h, W=w, geotransform=GT, epsg=xs.EPSG)


# ------------------------------------------------------------------ result class


def test_result_class_rejects_inconsistent_consequences():
    assert xg0x.G0XResult(3, True, "none", {}).stops is False
    assert xg0x.G0XResult(6, False, "C-X1", {}).stops and xg0x.G0XResult(13, False, "stop", {}).stops
    for bad in (dict(item=0, passed=True, consequence="none"), dict(item=16, passed=True, consequence="none"),
                dict(item=3, passed=True, consequence="replace"), dict(item=3, passed=False, consequence="none"),
                dict(item=8, passed=None, consequence="stop"), dict(item=3, passed=False, consequence="maybe")):
        with pytest.raises(ValueError):
            xg0x.G0XResult(details={}, **bad)
    d = xg0x.G0XResult(8, None, "log", {"x": np.float32(1.5), "y": np.inf, "z": np.array([1, 2]), "p": Path("/a/b.csv"),
                                        "k": {1: np.bool_(True)}}).to_dict()
    assert d["details"] == {"x": 1.5, "y": "inf", "z": [1, 2], "p": "b.csv", "k": {"1": True}}
    json.dumps(d, allow_nan=False)


# ------------------------------------------------------------------ item 1 (lists)


def test_item1_lists_counts_duplicates_overlap():
    v = [f"v{i:02d}" for i in range(50)]
    p = [f"p{i:03d}" for i in range(150)]
    assert xg0x.item1_lists(v, p).passed and xg0x.item1_lists(v, p).consequence == "none"
    for vv, pp in ((v[:49], p), (v, p + ["p999"]), (v[:49] + [v[0]], p), (v, p[:149] + [v[3]])):
        r = xg0x.item1_lists(vv, pp)
        assert r.passed is False and r.consequence == "stop"
    r = xg0x.item1_lists(v[:49] + [v[0]], p[:149] + [v[3]])
    assert r.details["duplicates"]["validation"] == ["v00"] and r.details["in_both"] == ["v03"]


# ------------------------------------------------------------------ items 2 to 5


def test_item2_stream_sha1_restream_then_replace():
    good, bad = "a" * 40, "b" * 40
    assert xg0x.item2_stream_sha1([good], good).passed
    assert xg0x.item2_stream_sha1([bad, good], good).passed  # one re-stream allowed
    r = xg0x.item2_stream_sha1([bad], good)
    assert r.passed is False and r.consequence == "restream"
    r = xg0x.item2_stream_sha1([bad, bad], good)
    assert r.passed is False and r.consequence == "replace"
    for seq in ([], [bad, bad, good]):
        with pytest.raises(ValueError):
            xg0x.item2_stream_sha1(seq, good)


def test_item3_files_and_c1(tmp_path):
    p = tmp_path / "x"
    full = xview3.SceneFiles("s", "validation", tmp_path, p, p, None, None)
    novh = xview3.SceneFiles("s", "validation", tmp_path, p, None, p, p)
    novv = xview3.SceneFiles("s", "validation", tmp_path, None, p, p, p)
    assert xg0x.item3_files(full).passed
    r = xg0x.item3_files(novh)
    assert r.passed is False and r.consequence == "replace" and r.details["missing"] == ["VH_dB.tif"]
    assert xg0x.item3_files(novh, vv_only=True).passed  # contingent C1: VV only
    assert xg0x.item3_files(novv, vv_only=True).consequence == "replace"


def test_item4_alignment_exact_equality(tmp_path):
    vv = _info(tmp_path)
    assert xg0x.item4_alignment(vv, dataclasses.replace(vv)).passed
    for change in (dict(width=49), dict(height=31), dict(epsg=32634),
                   dict(geotransform=(xs.X0 + 1e-9, 10.0, 0.0, xs.Y0, 0.0, -10.0)), dict(geotransform=None),
                   dict(epsg=None)):
        r = xg0x.item4_alignment(vv, dataclasses.replace(vv, **change))
        assert r.passed is False and r.consequence == "replace", change
    r = xg0x.item4_alignment(vv, None, vv_only=True)
    assert r.passed and r.details["applied"] is False
    with pytest.raises(ValueError):
        xg0x.item4_alignment(vv, None)


def test_item5_pixel_size_and_utm_crs(tmp_path):
    vv = _info(tmp_path)
    assert xg0x.item5_pixel_crs(vv).passed and xg0x.item5_pixel_crs(vv).details["pixel_size_m"] == (10.0, 10.0)
    c, s = np.cos(0.3), np.sin(0.3)
    cases = {  # geotransform or EPSG -> passes
        (xs.X0, 10.09, 0.0, xs.Y0, 0.0, -9.91): True,  # within 1% in both axes
        (xs.X0, 10.11, 0.0, xs.Y0, 0.0, -10.0): False,
        (xs.X0, 10.0, 0.0, xs.Y0, 0.0, -9.85): False,
        (xs.X0, 10 * c, 10 * s, xs.Y0, 10 * s, -10 * c): True,  # rotated, column norms 10 m
    }
    for gt, ok in cases.items():
        assert xg0x.item5_pixel_crs(dataclasses.replace(vv, geotransform=gt)).passed is ok, gt
    for epsg, ok in ((32601, True), (32660, True), (32701, True), (32760, True), (32661, False), (32700, False),
                     (4326, False), (None, False)):
        r = xg0x.item5_pixel_crs(dataclasses.replace(vv, epsg=epsg))
        assert r.passed is ok and (ok or r.consequence == "replace"), epsg
    assert xg0x.item5_pixel_crs(dataclasses.replace(vv, geotransform=None)).consequence == "replace"


def test_c1_status_first_twenty_validation_positions():
    assert xg0x.c1_status([False] * 20).consequence == "C1"
    assert xg0x.c1_status([False] * 19 + [True]).consequence == "none"
    assert xg0x.c1_status([False] * 19).consequence == "pending"
    assert xg0x.c1_status([False] * 19 + [None]).consequence == "pending"
    assert xg0x.c1_status([True] + [None] * 19).passed is True
    assert xg0x.c1_status([False] * 20 + [True]).consequence == "C1"  # only the first 20 positions count


# ------------------------------------------------------------------ item 6 (reader scope, C-X1)


def test_item6_reader_literal_scope(tmp_path):
    ok16 = _info(tmp_path, "a.tif", compression=8, predictor=3)
    ok32 = geotiff.parse_tiff(tw.write_tiff(tmp_path / "b.tif", np.zeros((8, 8), np.float32), tile=(16, 16),
                                            compression=32946, predictor=2, bigtiff=True))
    assert xg0x.item6_reader({"vv": ok16, "vh": ok32}).passed
    packbits = _info(tmp_path, "c.tif", compression=32773)  # the reader decodes it, but outside the literal scope
    lzw = dataclasses.replace(ok16, compression=5)
    uint = geotiff.parse_tiff(tw.write_tiff(tmp_path / "d.tif", np.zeros((8, 8), np.uint16)))
    f64 = geotiff.parse_tiff(tw.write_tiff(tmp_path / "e.tif", np.zeros((8, 8), np.float64)))
    for bad in (packbits, lzw, uint, f64, dataclasses.replace(ok16, predictor=4)):
        r = xg0x.item6_reader({"vv": ok16, "vh": bad})
        assert r.passed is False and r.consequence == "C-X1" and r.stops
        assert r.details["rasters"]["vh"]["problems"] and not r.details["rasters"]["vv"]["problems"]
    assert xg0x.item6_reader({"vv": ok16, "vh": ok16}, decode_errors={"vh": "zlib error"}).consequence == "C-X1"
    assert xg0x.item6_reader({"vv": ok16}, header_errors={"vh": "not a TIFF"}).consequence == "C-X1"
    assert xg0x.item6_reader({"vv": ok16}).consequence == "C-X1"  # VH header absent
    assert xg0x.item6_reader({"vv": ok16}, vv_only=True).passed  # contingent C1
    # the bathymetry raster, which the analysis decodes, is held to the same scope
    assert xg0x.item6_reader({"vv": ok16, "vh": ok16, "bathymetry": packbits}).consequence == "C-X1"
    assert xg0x.item6_reader({"vv": ok16, "vh": ok16, "bathymetry": ok16}).passed


# ------------------------------------------------------------------ item 7 (ancillary, C-X3)


def test_item7_consequences_and_unknown_crs():
    usable = {"present": True, "same_crs": True, "covers": True}
    aligned = AlignmentResult(10, 5, 120.0, False, "median")
    mis = AlignmentResult(10, 5, 1500.0, True, "median")
    owi = {"present": True, "dtype": "float16", "values": {0.0: 10}, "error": None}
    r = xg0x.item7_ancillary(usable, aligned, owi, xs.EPSG)
    assert r.passed and r.consequence == "none" and r.details["owi"] == owi
    cases = [({"present": False, "same_crs": None, "covers": None}, None, "missing"),
             ({"present": True, "same_crs": False, "covers": None}, None, "crs"),
             ({"present": True, "same_crs": True, "covers": False}, None, "extent"),
             (usable, mis, "misaligned")]
    for status, al, reason in cases:
        r = xg0x.item7_ancillary(status, al, None, xs.EPSG)
        assert r.passed is False and r.consequence == "C-X3" and r.details["cx3_reason"] == reason
        assert not r.stops  # the scene stays (section 1)
    assert xg0x.item7_ancillary(cases[0][0], None, None, None).consequence == "C-X3"  # absent: no CRS to check
    r = xg0x.item7_ancillary({"present": True, "same_crs": False, "covers": None}, None, None, None)
    assert r.consequence == "stop" and r.passed is False  # an unknown code is not another CRS (review MAJOR 5)
    undecided = {"present": True, "same_crs": None, "covers": None}
    r = xg0x.item7_ancillary(undecided, None, owi, None, bathy_epsg_source=None, crs_undecided="CrsUndecided text")
    assert (r.passed, r.consequence, r.details["reason"]) == (False, "stop", "CrsUndecided text") and r.stops
    assert "cx3_reason" not in r.details and r.details["owi"] == owi
    with pytest.raises(ValueError):  # an absent raster cannot be undecided
        xg0x.item7_ancillary(cases[0][0], None, None, None, crs_undecided="x")
    r = xg0x.item7_ancillary(usable, None, None, xs.EPSG, contours_available=False)
    assert r.passed is None and r.consequence == "pending"
    with pytest.raises(ValueError):
        xg0x.item7_ancillary(usable, None, None, xs.EPSG)


# ------------------------------------------------------------------ item 8 (logged)


def test_item8_logged_counts_shares_and_power_overflow(tmp_path):
    p = xs.make_planes(96, 128, seed=3, wedge_cols=40, n_targets=2, below_clip=4)
    p["vv"][50, 100] = np.float16(400.0)  # a valid 400 dB pixel: beyond the float32 power range of S-CFAR
    xs.write_scene(tmp_path, "validation", "ov1", planes=p, with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "ov1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    dec = xview3.decode_scene(files, infos, gate=gate, count_values=True)
    g = xview3.scene_geometry(infos["vv"], "ov1", "validation", unit=64)
    vg = xview3.validity_grid(dec.vv, g)
    ak = np.zeros((g.R, g.C), bool)
    ak[0, 0] = True
    r = xg0x.item8_logged(dec.value_counts, g, vg, ak, ~vg.unit_mask, "Adriatic", (1.0, 2.0, 3.0, 4.0))
    assert r.passed is None and r.consequence == "log" and not r.stops
    d = r.details
    n_wedge = int(p["wedge"].sum())
    assert d["bands"]["vv"]["share_nodata"] == n_wedge / (96 * 128)
    assert d["bands"]["vh"]["share_nodata"] == (n_wedge + 1) / (96 * 128)
    assert d["bands"]["vv"]["share_nonfinite"] == 1 / (96 * 128) and d["bands"]["vv"]["share_below_clip"] == 4 / (96 * 128)
    assert d["bands"]["vv"]["max_valid"] == 400.0 and d["bands"]["vv"]["max_valid_overflows_power"] is True
    assert d["bands"]["vv"]["min_valid"] == -62.5
    assert d["bands"]["vh"]["max_valid_overflows_power"] is False and d["bands"]["vv"]["dtype"] == "float16"
    assert d["n_cells"] == g.R * g.C == 4 and d["n_units"] == int(vg.unit_mask.sum())
    assert d["n_ak_units"] == int((ak & vg.unit_mask).sum()) and d["n_no_sea_units"] == 0
    assert d["region"] == "Adriatic" and d["pending"] == ["land_mask"]  # the masks follow after C2-X
    # [A3] the integer counts and shares: no pixel at the floor in both bands; the four -62.5 dB VV pixels
    # (VH near -25 dB) are valid with VV only at or below -49.9 dB
    assert d["c1"] is False and d["counts"]["n_floor"] == 0 and d["counts"]["n_vv_only_floor"] == 4
    assert d["counts"]["n_pixels"] == 96 * 128 and d["counts"]["n_valid"] == d["n_valid"]
    assert d["shares"]["floor"] == 0.0 and d["shares"]["vv_only_floor"] == 4 / d["counts"]["n_valid"]
    pend = xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic").details
    assert pend["n_ak_units"] is None and pend["pending"] == ["n_ak_units", "n_no_sea_units", "land_mask"]
    assert 385.0 < xview3.POWER_OVERFLOW_DB < 386.0
    with pytest.raises(ValueError):
        xg0x.item8_logged(dec.value_counts, g, vg, np.zeros((1, 1), bool), None, "Adriatic")


def _floor_planes(H8=96, W8=128):
    """Hand-made float16 planes for the G0-X item 8 counts of rule version 4.0 (every value exact in
    float16): sea VV -18 dB and VH -25 dB, a 10 x 10 -32768 corner, and on row 50 the pixels listed in
    FLOOR_CASES (column: (VV, VH)). Expected counts in FLOOR_EXPECTED (joint) and FLOOR_EXPECTED_C1."""
    vv = np.full((H8, W8), -18.0, np.float16)
    vh = np.full((H8, W8), -25.0, np.float16)
    vv[:10, :10] = vh[:10, :10] = xs.NODATA
    for c, (a, b) in FLOOR_CASES.items():
        vv[50, c], vh[50, c] = a, b
    return {"vv": vv, "vh": vh, "wedge": np.zeros((H8, W8), bool), "targets": []}


FLOOR_CASES = {20: (-18.0, -47.0),          # valid, counted in n_45
               21: (-18.0, -45.0),          # valid, counted in n_45 (at the level)
               22: (-18.0, -44.96875),      # valid, the next float16 value above -45 dB: not counted
               23: (-18.0, -42.0),          # valid, not counted
               24: (-50.0, -50.0),          # floor rule: invalid, in neither n_45 nor n_valid
               25: (-49.96875, -49.96875),  # floor rule (float16 storage of -49.98 dB): invalid
               26: (-18.0, -50.0),          # valid (VH only at the floor): n_45 and VH-only floor
               27: (-62.5, -25.0),          # valid (VV only below the floor): VV-only floor, clipped
               28: (-49.5, -49.5),          # valid, near the floor in both bands, n_45
               29: (-49.875, -49.875),      # valid (float16 -49.875 > -49.9), near the floor, n_45
               30: (xs.NODATA, -50.0),      # no-data: not a floor pixel
               31: (np.nan, -50.0)}         # non-finite: not a floor pixel
FLOOR_EXPECTED = {"n_pixels": 96 * 128, "n_valid": 96 * 128 - 100 - 4, "n_floor": 2, "n_vh_le_45": 5,
                  "n_near_floor": 2, "n_vv_only_floor": 1, "n_vh_only_floor": 1}
# contingent C1 (VV alone): -50, -49.96875 and -62.5 dB in VV are floor pixels; no VH count
FLOOR_EXPECTED_C1 = {"n_pixels": 96 * 128, "n_valid": 96 * 128 - 100 - 5, "n_floor": 3}


def test_item8_near_floor_interval_ends_float32():
    """G0-X item 8 [A3]: "the share of the pixels of the unpadded raster whose stored VV and VH values both lie
    in (-49.9, -49.0] dB". Both ends, float32 storage: (-49.9, -49.9) is a floor pixel and not near (open
    lower end); (-49.0, -49.0) is near (closed upper end); one channel at -48.99 is not near."""
    vv = np.array([[-49.9, -49.0, -49.0, -48.99, -49.5, -18.0, -49.9]], dtype=np.float32)
    vh = np.array([[-49.9, -49.0, -48.99, -49.0, -49.5, -25.0, -49.0]], dtype=np.float32)
    c = xview3.value_counts_v4(vv, vh)
    assert c["n_near_floor"] == 2  # (-49.0, -49.0) and (-49.5, -49.5)
    assert c["n_floor"] == 1 and c["n_valid"] == 6  # only (-49.9, -49.9) is a floor pixel
    assert c["n_vv_only_floor"] == 1 and c["n_vh_only_floor"] == 0  # (-49.9, -49.0): VV alone at the floor


def test_c1_evidence_from_every_result_line():
    """Contingent C1 from the G0-X result lines (rule section 14: "If none of the first 20 IDs of the
    validation order passes both items"): the lines of the VH check decide, a line written under C1
    (vv_only true) is no evidence either way, and a later VV-only pass does not undo C1."""
    order = [f"v{i:02d}" for i in range(25)]
    novh = [xg0x.G0XResult(3, False, "replace", {"missing": ["VH_dB.tif"], "vv_only": False})]
    c1_ok = [xg0x.G0XResult(3, True, "none", {"missing": [], "vv_only": True}),
             xg0x.G0XResult(4, True, "none", {"applied": False}), xg0x.G0XResult(5, True, "none", {})]
    vh_ok = [xg0x.G0XResult(3, True, "none", {"missing": [], "vv_only": False}),
             xg0x.G0XResult(4, True, "none", {"applied": True}), xg0x.G0XResult(5, True, "none", {})]
    lines = [xg0x.scene_result_line(s, "validation", novh) for s in order[:20]]
    assert all(x["vv_only"] is False for x in lines)
    assert xg0x.c1_evidence(lines[:19], order).consequence == "pending"
    assert xg0x.c1_evidence(lines, order).consequence == "C1"
    again = [xg0x.scene_result_line(s, "validation", c1_ok) for s in order[:20]]
    assert all(x["vv_only"] is True and x["passed"] for x in again)
    assert xg0x.c1_evidence(lines + again, order).consequence == "C1"  # the VV-only passes are no evidence
    assert xg0x.c1_evidence(again, order).consequence == "pending"
    one = lines + [xg0x.scene_result_line(order[7], "validation", vh_ok)]
    assert xg0x.c1_evidence(one, order).consequence == "none"  # one passed both with VH: no C1
    late = lines + [xg0x.scene_result_line(order[22], "validation", vh_ok)]
    assert xg0x.c1_evidence(late, order).consequence == "C1"  # only the first 20 positions count
    pub = [dict(x, split="public") for x in lines]
    assert xg0x.c1_evidence(pub, order).consequence == "pending"  # public lines are not validation evidence


def test_q3_c1_counts_item2_failures_and_give_ups_as_not_passing():
    """Author decision Q3 of 8 Dec 2026 (rule section 14 C1: "If none of the first 20 IDs of the validation
    order passes both items"): a first-20 position that failed G0-X item 2 or was given up after transfer
    failures (not received, x_download.SceneState.not_received) counts as not passing items 3 and 4, so C1
    can always be decided; a position not yet received and not given up stays pending."""
    order = [f"v{i:02d}" for i in range(25)]
    novh = [xg0x.G0XResult(3, False, "replace", {"missing": ["VH_dB.tif"], "vv_only": False})]
    vh_ok = [xg0x.G0XResult(3, True, "none", {"missing": [], "vv_only": False}),
             xg0x.G0XResult(4, True, "none", {"applied": True}), xg0x.G0XResult(5, True, "none", {})]
    lines = [xg0x.scene_result_line(s, "validation", novh) for s in order[2:20]]
    item2, gave_up = order[0], order[1]
    r = xg0x.c1_evidence(lines, order)
    assert r.consequence == "pending" and r.details["n_known"] == 18  # without the download states
    r = xg0x.c1_evidence(lines, order, not_received=[item2])
    assert r.consequence == "pending" and r.details["n_known"] == 19  # one position not yet received
    r = xg0x.c1_evidence(lines, order, not_received=[item2, gave_up])
    assert r.consequence == "C1" and r.passed is False and r.details == {"n_known": 20, "n_passed": 0, "n": 20}
    assert xg0x.c1_evidence([], order, not_received=order[:20]).consequence == "C1"  # none received at all
    assert xg0x.c1_evidence(lines, order, not_received=[item2, order[22]]).consequence == "pending"  # first 20 only
    one = lines + [xg0x.scene_result_line(order[9], "validation", vh_ok)]
    assert xg0x.c1_evidence(one, order, not_received=[item2, gave_up]).consequence == "none"
    assert xg0x.c1_evidence(one, order).consequence == "none"  # one passed both with VH: no C1 either way


def _block_masks(c1=False):
    """LandMaskV4 records of a synthetic block grid: sea at grey 80 with a little noise, land at grey 200
    on the right 40% of the columns, a no-data strip of N blocks on the left."""
    rng = np.random.default_rng(4)
    A = 80.0 + rng.normal(0.0, 0.5, (60, 80))
    A[:, 48:] = 200.0
    N = np.zeros_like(A, dtype=bool)
    N[:, :6] = True
    A[N] = 0.0
    vc = np.where(N, 0, 256).astype(np.int32)
    vc[:, 3:6] = 100  # 60 x 3 blocks of N with 1 to 127 valid pixels
    fill = xmask.nearest_valid_index(N)
    variants = ("V1", "V3") if c1 else ("V1", "V2", "V3")
    return {v: xmask.land_mask_v4(A, N, v, fill_index=fill, c1=c1, valid_count=vc) for v in variants}


def test_item8_logs_floor_counts_shares_and_land_mask_records(tmp_path):
    """G0-X item 8 [A3]: the integer counts of the decode (floor, -45 dB VH, near floor, single-channel
    floor) with their shares, decoded from GeoTIFFs by the package reader; the per-variant land-mask
    records; "pending" until the masks exist; contingent C1 (VV counts only, V2 unavailable)."""
    p = _floor_planes()
    xs.write_scene(tmp_path, "validation", "fl1", planes=p, with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "fl1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    g = xview3.scene_geometry(infos["vv"], "fl1", "validation", unit=64)
    dec = xview3.decode_scene(files, infos, gate=gate, count_values=True)
    vg = xview3.validity_grid(dec.vv, g)
    d = xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic").details
    assert d["counts"] == FLOOR_EXPECTED and all(type(v) is int for v in d["counts"].values())
    e = FLOOR_EXPECTED
    assert d["shares"] == {"floor": e["n_floor"] / e["n_pixels"], "vh_le_45": e["n_vh_le_45"] / e["n_valid"],
                           "near_floor": e["n_near_floor"] / e["n_pixels"],
                           "vv_only_floor": e["n_vv_only_floor"] / e["n_valid"],
                           "vh_only_floor": e["n_vh_only_floor"] / e["n_valid"]}
    assert d["c1"] is False and d["land_mask"] is None and "land_mask" in d["pending"]
    assert d["n_valid"] == e["n_valid"] and d["rule_version"] == "4.0"
    # the counts give s_VH exactly (C2-X; pooled over the D scenes by xmask.vh_clip0_share)
    sv = xmask.vh_clip0_share({"fl1": d["counts"]})
    assert (sv["n_45"], sv["n_valid"]) == (5, e["n_valid"]) and sv["v2_admissible"]
    # the logged record survives the JSON round trip of the log with integer counts
    back = json.loads(json.dumps(xg0x.G0XResult(8, None, "log", d).to_dict()))["details"]
    assert back["counts"] == FLOOR_EXPECTED
    # per scene and variant: the LandMaskV4 records (every available variant on D)
    masks = _block_masks()
    dm = xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks=masks).details
    assert set(dm["land_mask"]) == {"V1", "V2", "V3"} and "land_mask" not in dm["pending"]
    for v, m in masks.items():
        rec = dm["land_mask"][v]
        assert rec == m.log_record()
        for k in ("eta", "otsu_k", "T", "mu_lo", "mu_hi", "c_db", "w_hi", "guard_passed", "contrast_passed",
                  "cap_passed", "empty_reasons", "n_filled", "n_partial", "n_land"):
            assert k in rec
        assert rec["n_filled"] == 60 * 6 and rec["n_land"] > 0 and rec["empty_reasons"] == []
        assert rec["n_partial"] == 60 * 3
    with pytest.raises(ValueError, match="unknown land-mask variant"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks={"V4": masks["V1"]})
    with pytest.raises(ValueError, match="not a LandMaskV4 of that variant"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks={"V3": masks["V1"]})
    with pytest.raises(ValueError, match="under contingent C1"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks={"V1": _block_masks(c1=True)["V1"]})
    with pytest.raises(ValueError, match="need the value counts"):
        xg0x.item8_logged(None, g, None, None, None, "Adriatic", masks=masks)
    # review F5: the set of variants follows the split (rule section 12 item 8: "every available variant on
    # D, the chosen variant on T"; section 3: the chosen variant "is the only variant computed for T")
    with pytest.raises(ValueError, match=r"must be exactly \['V1', 'V2', 'V3'\]"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks={"V1": masks["V1"]})
    with pytest.raises(ValueError, match="chosen is for T scenes only"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks=masks, chosen="V1")
    gt_ = dataclasses.replace(g, split="public")
    dt = xg0x.item8_logged(dec.value_counts, gt_, vg, None, None, "Adriatic", masks={"V3": masks["V3"]},
                           chosen="V3").details
    assert set(dt["land_mask"]) == {"V3"} and dt["land_mask"]["V3"] == masks["V3"].log_record()
    with pytest.raises(ValueError, match="needs the variant chosen on D"):
        xg0x.item8_logged(dec.value_counts, gt_, vg, None, None, "Adriatic", masks={"V3": masks["V3"]})
    with pytest.raises(ValueError, match=r"must be exactly \['V3'\]"):
        xg0x.item8_logged(dec.value_counts, gt_, vg, None, None, "Adriatic", masks=masks, chosen="V3")
    with pytest.raises(ValueError, match=r"must be exactly \['V3'\]"):
        xg0x.item8_logged(dec.value_counts, gt_, vg, None, None, "Adriatic", masks={"V1": masks["V1"]}, chosen="V3")
    # review F6: a mask without the number of partial N blocks (made without valid_count) is refused
    no_vc = {v: dataclasses.replace(m, n_partial=None) for v, m in masks.items()}
    with pytest.raises(ValueError, match="1 to 127 valid pixels"):
        xg0x.item8_logged(dec.value_counts, g, vg, None, None, "Adriatic", masks=no_vc)
    # counts that are missing (a version 3.0 style decode) or not integers are refused
    old = {k: v for k, v in dec.value_counts.items() if k != "n_floor"}
    with pytest.raises(ValueError, match="lack n_floor"):
        xg0x.item8_logged(old, g, vg, None, None, "Adriatic")
    with pytest.raises(ValueError, match="integer count"):
        xg0x.item8_logged(dict(dec.value_counts, n_vh_le_45=5.0), g, vg, None, None, "Adriatic")
    with pytest.raises(ValueError, match="integer count"):
        xg0x.item8_logged(dict(dec.value_counts, n_floor=True), g, vg, None, None, "Adriatic")
    # no decode (item 6 failed): no counts, nothing computed
    none = xg0x.item8_logged(None, g, None, None, None, "Adriatic").details
    assert none["counts"] is None and none["shares"] is None and none["c1"] is None
    # contingent C1: VV counts only, the floor share alone; V2 unavailable
    d1 = xview3.decode_scene(files, infos, gate=gate, vv_only=True, count_values=True)
    vg1 = xview3.validity_grid(d1.vv, g)
    m1 = _block_masks(c1=True)
    r1 = xg0x.item8_logged(d1.value_counts, g, vg1, None, None, "Adriatic", masks=m1).details
    assert r1["counts"] == FLOOR_EXPECTED_C1 and r1["shares"] == {"floor": 3 / (96 * 128)} and r1["c1"] is True
    assert set(r1["land_mask"]) == {"V1", "V3"}
    assert all(r1["land_mask"][v]["empty_reasons"] == ["C1"] and r1["land_mask"][v]["n_land"] == 0 for v in m1)
    with pytest.raises(ValueError, match="V2 is unavailable"):
        xg0x.item8_logged(d1.value_counts, g, vg1, None, None, "Adriatic", masks={"V2": masks["V2"]})
    with pytest.raises(ValueError, match=r"must be exactly \['V1', 'V3'\]"):
        xg0x.item8_logged(d1.value_counts, g, vg1, None, None, "Adriatic", masks={"V1": m1["V1"]})
    with pytest.raises(ValueError, match="without contingent C1"):
        xg0x.item8_logged(d1.value_counts, g, vg1, None, None, "Adriatic", masks={"V1": masks["V1"], "V3": m1["V3"]})
    with pytest.raises(ValueError, match="VH counts without a VH band"):
        xg0x.item8_logged(dict(d1.value_counts, n_vh_le_45=0), g, vg1, None, None, "Adriatic")
    with pytest.raises(ValueError, match="lack n_vh_le_45"):
        xg0x.item8_logged({k: v for k, v in dec.value_counts.items() if k != "n_vh_le_45"}, g, vg, None, None, "A")


# ------------------------------------------------------------------ item 9 (hashes)


@pytest.mark.s15(19)
def test_s15_19_item9_file_hash_redownload_then_stop(tmp_path, spy):
    f = tmp_path / "validation.csv"
    f.write_bytes(b"scene_id,confidence\nS1,HIGH\n")
    sha1 = hashlib.sha1(f.read_bytes()).hexdigest()
    hgate = xroot.synthetic_gate(tmp_path, purpose="hash")
    r = xg0x.item9_file_hash(f, sha1, gate=hgate)
    assert r.passed and r.details["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert r.details["file"] == "validation.csv" and r.details["bytes"] == f.stat().st_size
    r1 = xg0x.item9_file_hash(f, rule_v3.LABEL_FILE_SHA1["validation"], gate=hgate)
    assert r1.passed is False and r1.consequence == "redownload" and not r1.stops
    r2 = xg0x.item9_file_hash(f, rule_v3.LABEL_FILE_SHA1["validation"], gate=hgate, attempt=2)
    assert r2.consequence == "stop" and r2.stops
    assert xg0x.item9_file_hash(f, sha1, gate=xroot.synthetic_gate(tmp_path)).passed  # a read gate may hash too
    with pytest.raises(ValueError):
        xg0x.item9_file_hash(f, "XYZ", gate=hgate)
    with pytest.raises(xroot.DataAccessRefused):
        xg0x.item9_file_hash(f, sha1, gate=xroot.synthetic_gate(tmp_path / "other", purpose="hash"))
    for real in (xroot.REAL_DATA_ROOT / "validation.csv", xroot.REAL_LISTS_DIR / "public.txt"):
        with pytest.raises(xroot.DataAccessRefused):
            xg0x.item9_file_hash(real, sha1, gate=hgate)
    assert xg0x.expected_sha1("shoreline", "public") == rule_v3.SHORELINE_ARCHIVE_SHA1["public"]
    with pytest.raises(ValueError):
        xg0x.expected_sha1("label", "train")
    assert spy == []


@pytest.fixture
def spy(monkeypatch):
    return xs.real_folder_spy(monkeypatch)


# ------------------------------------------------------------------ items 10 to 14 (labels)


@pytest.mark.s15(17)
def test_s15_17_item10_exact_confidence_and_manual_source():
    g = _geom()
    ok = xs.label_rows(g, [1, 2, 3], [1, 2, 3], confidence=["HIGH", "MEDIUM", "LOW"], source=["AIS", "manual", ""],
                       latlon=False)
    r = xg0x.item10_label_values(ok)
    assert r.passed and r.consequence == "none" and r.details["manual_available"] is True
    assert r.details["confidence_counts"] == {"HIGH": 1, "MEDIUM": 1, "LOW": 1}
    for bad in (" HIGH", "HIGH ", "high", "Medium"):
        r = xg0x.item10_label_values(xs.label_rows(g, [1], [1], confidence=[bad], latlon=False))
        assert r.passed is False and r.consequence == "stop" and repr(bad) in r.details["error"]
    assert xg0x.item10_label_values(xs.label_rows(g, [1], [1], is_vessel=["yes"], latlon=False)).consequence == "stop"
    none = xg0x.item10_label_values(xs.label_rows(g, [1], [1], source=["AIS"], latlon=False))
    assert none.details["manual_available"] is False
    assert xg0x.loss_iii_available([none, r]) is False and xg0x.loss_iii_available([none, xg0x.item10_label_values(ok)])


@pytest.mark.s15(17)
def test_s15_17_item11_box_columns_optional():
    g = _geom()
    df = xs.label_rows(g, [1, 2], [1, 2], distance_km=["9999.99", "1.0"], latlon=False)
    r = xg0x.item11_label_summary(df)
    assert r.consequence == "log" and r.details["box_share"] == 1.0 and r.details["n_distance_placeholder"] == 1
    r = xg0x.item11_label_summary(df.drop(columns=["top", "right"]))
    assert r.details["box_share"] == 0.0 and r.details["box_columns_missing"] == ["top", "right"]


@pytest.mark.s15(17)
def test_s15_17_item12_label_join_stops_on_near_misses_and_empty_scenes():
    manifest = ["S1", "S2", "S3", "abc"]
    frames = [xs.label_rows(s, [1], [1], latlon=False) for s in ("S1", "S1", "S2", "S3", "zzz", "ABC ")]
    df = pd.concat(frames, ignore_index=True)
    df.loc[5, "scene_id"] = "ABC "  # equals "abc" only after strip and lower-casing
    r = xg0x.item12_label_join(df, manifest, ["S1", "S2"])
    assert r.check == "label_join" and r.consequence == "stop" and r.details["near_misses"] == {"ABC ": ["abc"]}
    assert r.details["rows_per_accepted_scene"] == {"S1": 2, "S2": 1} and r.details["unmatched"] == {"zzz": 1}
    clean = df.iloc[:5]
    r = xg0x.item12_label_join(clean, manifest, ["S1", "S2", "S3"])
    assert r.passed and r.consequence == "none"
    r = xg0x.item12_label_join(clean, manifest, ["S1", "abc"])  # accepted scene without a row
    assert r.consequence == "stop" and r.details["accepted_without_rows"] == ["abc"]
    trailing = clean.copy()
    trailing.loc[2, "scene_id"] = "S2 "  # the only row of S2 carries a space: S2 would silently get no ship
    r = xg0x.item12_label_join(trailing, manifest, ["S1", "S2"])
    assert r.consequence == "stop" and r.details["near_misses"] == {"S2 ": ["S2"]}
    assert r.details["accepted_without_rows"] == ["S2"]
    missing_id = clean.copy()
    missing_id.loc[4, "scene_id"] = np.nan
    assert xg0x.item12_label_join(missing_id, manifest, ["S1"]).details["n_rows_without_scene_id"] == 1
    with pytest.raises(ValueError):
        xg0x.item12_label_join(clean, manifest, ["S9"])


@pytest.mark.s15(17)
def test_s15_17_items12_to_14_on_parsed_scenes():
    g = _geom()
    vv = np.full((H, W), -20.0, np.float32)
    vv[:20, :20] = np.nan
    um = np.ones((1, 1), bool)
    rows = [100, 5, 200, 150]
    cols = [100, 5, 300, 400]
    df = xs.label_rows(g, rows, cols, confidence=["HIGH", "HIGH", "MEDIUM", "LOW"])
    df["file_row"] = np.arange(len(df))
    lab = xlabels.scene_labels(df, g, vv, um)
    r12 = xg0x.item12_label_errors([lab], ["validation"])
    assert r12.consequence == "log" and r12.details["per_split"]["validation"]["invalid_pixel"] == 1
    r13 = xg0x.item13_coordinates([xlabels.coordinate_residuals(lab, g)])
    assert r13.passed and r13.details["n"] == 2 and r13.details["share_centre"] == 1.0
    assert xg0x.item13_coordinates([]).consequence == "stop"  # nothing verifies the coordinates
    bad = df.copy()
    bad["detect_lat"] = bad["detect_lat"].astype(float).add(0.01).map(repr)  # about 1.1 km north
    r13b = xg0x.item13_coordinates([xlabels.coordinate_residuals(xlabels.scene_labels(bad, g, vv, um), g)])
    assert r13b.passed is False and r13b.consequence == "stop"
    g2 = _geom("s2", 1000, 1300)
    vv2 = np.full((1000, 1300), -20.0, np.float32)
    lab2 = xlabels.scene_labels(_rows("s2", [400, 400, 100], [795, 806, 100]), g2, vv2, np.ones((2, 2), bool))
    r14 = xg0x.item14_cell_border([lab, lab2], [g, g2])
    assert r14.consequence == "log" and r14.details["n_ships"] == 2 + 3 and r14.details["n_near"] == 1
    assert r14.details["per_scene"]["s2"] == {"n_ships": 3, "n_near": 1}
    with pytest.raises(ValueError):
        xg0x.item14_cell_border([lab], [g2])


def _rows(sid, rows, cols):
    df = xs.label_rows(sid, rows, cols, latlon=False)
    df["file_row"] = np.arange(len(df))
    return df


# ------------------------------------------------------------------ item 15


def test_item15_no_sea_ships_per_region_and_group():
    no_sea = np.array([1, 1, 0, 1, 1, 0], bool)
    n = np.array([2, 0, 3, 1, 4, 0])
    group = np.array([1, 1, 0, 0, 1, 1], np.int8)
    region = np.array(["Norway", "Norway", "Norway", "Iceland", "Iceland", "Iceland"])
    r = xg0x.item15_no_sea_ships(no_sea, n, group, region)
    assert r.consequence == "log"
    assert r.details["total"] == {"units": 3, "ships": 7}
    assert r.details["per_group"] == {"open_sea": {"units": 1, "ships": 1}, "coastal": {"units": 2, "ships": 6}}
    assert r.details["per_region"] == {"Iceland": {"units": 2, "ships": 5}, "Norway": {"units": 1, "ships": 2}}
    assert r.details["per_region_group"]["Iceland"]["coastal"] == {"units": 1, "ships": 4}
    with pytest.raises(ValueError):
        xg0x.item15_no_sea_ships(no_sea[:5], n, group, region)
    with pytest.raises(ValueError):
        xg0x.item15_no_sea_ships(no_sea, n, np.full(6, 2), region)


# ------------------------------------------------------------------ scene result lines (x_download format)


def test_scene_result_line_decisions():
    p = [xg0x.G0XResult(i, True, "none", {}) for i in (3, 4, 5)]
    line = xg0x.scene_result_line("s1", "validation", p + [xg0x.G0XResult(6, False, "C-X1", {}),
                                                           xg0x.G0XResult(7, False, "C-X3", {}),
                                                           xg0x.G0XResult(8, None, "log", {})])
    assert line["passed"] is True and line["failed_items"] == [6, 7] and line["stop"] is True
    assert line["consequences"] == {"3": "none", "4": "none", "5": "none", "6": "C-X1", "7": "C-X3", "8": "log"}
    f3 = xg0x.scene_result_line("s2", "public", [xg0x.G0XResult(3, False, "replace", {})])
    assert f3["passed"] is False and f3["failed_items"] == [3] and f3["stop"] is False
    for bad in ([p[0], p[1]], [p[0], p[1], xg0x.G0XResult(5, True, "none", {}), p[2]],
                p + [xg0x.G0XResult(10, True, "none", {})]):
        with pytest.raises(ValueError):
            xg0x.scene_result_line("s3", "validation", bad)
    with pytest.raises(ValueError):
        xg0x.scene_result_line("s3", "train", p)


@pytest.mark.s15(19)
def test_s15_19_append_scene_result_is_read_by_x_download(tmp_path, spy):
    """The lines are the format x_download.read_states reads: items 3 to 5 decide replacement."""
    root = tmp_path / "dest"
    root.mkdir()
    sha = {s: hashlib.sha1(s.encode()).hexdigest() for s in ("s1", "s2", "s3")}
    manifest = {"scenes": [{"scene_id": s, "split": "validation", "sha1": sha[s]} for s in sha]}
    with open(root / x_download.LOG_NAME, "w", encoding="utf-8") as f:
        for s in sha:
            f.write(json.dumps({"status": "accepted", "scene": s, "split": "validation", "sha1": sha[s],
                                "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    gate = xroot.synthetic_gate(root)
    ok = xg0x.scene_result_line("s1", "validation", [xg0x.G0XResult(i, True, "none", {}) for i in (3, 4, 5)]
                                + [xg0x.G0XResult(6, False, "C-X1", {})])
    bad = xg0x.scene_result_line("s2", "validation", [xg0x.G0XResult(3, True, "none", {}),
                                                      xg0x.G0XResult(4, False, "replace", {}),
                                                      xg0x.G0XResult(5, True, "none", {})])
    for line in (ok, bad):
        assert xg0x.append_scene_result(root, line, gate=gate) == root / xg0x.G0X_LOG_NAME
    assert xg0x.G0X_LOG_NAME == x_download.G0X_LOG_NAME
    states = x_g0x.scene_states(root, manifest, gate=gate)
    assert states["s1"].outcome() == "passed"  # item 6 (C-X1) does not replace the scene
    assert states["s2"].outcome() == "failed_g0x" and states["s3"].outcome() == "received"
    assert x_g0x.accepted_in_order(states, ["s3", "s2", "s1"]) == ["s1"]
    assert x_g0x.received_in_order(states, ["s3", "s2", "s1"]) == ["s3", "s2", "s1"]
    for broken in (dict(ok, passed="yes"), dict(ok, failed_items=[3]), dict(ok, scene="../x"), dict(ok, split="x"),
                   dict(bad, passed=True), dict(ok, failed_items=["6"])):
        with pytest.raises(ValueError):
            xg0x.append_scene_result(root, broken, gate=gate)
    with pytest.raises(xroot.DataAccessRefused):
        xg0x.append_scene_result(root, ok, gate=xroot.synthetic_gate(root, purpose="hash"))
    with pytest.raises(xroot.DataAccessRefused):
        xg0x.append_scene_result(xroot.REAL_DATA_ROOT, ok, gate=gate)
    assert len((root / xg0x.G0X_LOG_NAME).read_text().splitlines()) == 2
    assert spy == []


# ------------------------------------------------------------------ scripts/x_g0x.py on synthetic scenes


def _contour(col):
    return [np.array([[r, col] for r in range(0, H, 10)], dtype=np.float64)]


def _write_scenes(root):
    xs.write_scene(root, "validation", "good", H=H, W=W, land_cols=60, seed=1)
    xs.write_scene(root, "validation", "novh", H=H, W=W, land_cols=60, seed=2, with_vh=False)
    xs.write_scene(root, "validation", "ups", H=H, W=W, land_cols=60, seed=3, epsg=32661)  # not a UTM zone
    xs.write_scene(root, "validation", "packb", H=H, W=W, land_cols=60, seed=4, tiff_kw={"compression": 32773})
    xs.write_scene(root, "validation", "nobat", H=H, W=W, land_cols=60, seed=5, with_bathy=False, nested=True)
    xs.write_scene(root, "validation", "shape", H=H, W=W, land_cols=60, seed=6)
    folder = root / "validation" / "shape"
    tw.write_tiff(folder / "VH_dB.tif", np.zeros((H, W + 1), np.float16), geo=xs.utm_geo(xs.X0, xs.Y0, 10.0))
    xs.write_scene(root, "validation", "misal", H=H, W=W, land_cols=60, seed=7)
    archive = xs.write_shoreline_archive(root / "shoreline_validation.tar.gz",
                                         {"good": _contour(355), "packb": _contour(355), "misal": _contour(20),
                                          "shape": _contour(355)})
    return archive


def test_run_scenes_items_3_to_8_lines_trash_and_logs(tmp_path):
    root = tmp_path / "root"
    archive = _write_scenes(root)
    trash, log = tmp_path / "trash", tmp_path / "logs" / "x_day1_checks.json"
    log.parent.mkdir()
    log.write_text(json.dumps({"c2x": {"kept": True}}))  # other keys of the rule's log are kept
    gate = xroot.synthetic_gate(root)
    # the stopping scene (packb) comes last: a stop ends the run (author decision Q1, test_q1_* below)
    ids = ["good", "novh", "ups", "nobat", "shape", "misal", "packb"]
    code, text = x_g0x.run_scenes(root, "validation", ids, gate=gate, log_path=log, trash_dir=trash, shoreline=archive)
    assert code == x_g0x.EXIT_STOP  # PackBits: contingent C-X1 stops for the author
    assert "not checked because of the stop" not in text
    lines = {r["scene"]: r for r in map(json.loads, (root / xg0x.G0X_LOG_NAME).read_text().splitlines())}
    assert list(lines) == ids
    assert lines["good"]["passed"] and lines["good"]["failed_items"] == [] and not lines["good"]["stop"]
    assert lines["novh"]["failed_items"] == [3] and not lines["novh"]["passed"]
    assert lines["ups"]["failed_items"] == [5] and lines["shape"]["failed_items"] == [4]
    assert lines["packb"]["passed"] and lines["packb"]["failed_items"] == [6] and lines["packb"]["stop"]
    assert lines["nobat"]["passed"] and lines["nobat"]["failed_items"] == [7]
    assert lines["nobat"]["consequences"]["7"] == "C-X3" and not lines["nobat"]["stop"]
    assert lines["misal"]["failed_items"] == [7] and lines["misal"]["consequences"]["7"] == "C-X3"
    # failed scenes moved to the Trash (whole scene folder), accepted ones stay
    moved = sorted(p.name.split("_")[2] for p in trash.iterdir())
    assert moved == ["novh", "shape", "ups"]
    assert not (root / "validation" / "novh").exists() and (root / "validation" / "good" / "VV_dB.tif").is_file()
    data = json.loads(log.read_text())
    assert data["c2x"] == {"kept": True}
    sc = data["g0x"]["scenes"]
    assert set(sc) == set(ids)
    items = {r["item"]: r for r in sc["good"]["results"]}
    assert set(items) == {3, 4, 5, 6, 7, 8} and items[7]["details"]["alignment"]["misaligned"] is False
    assert items[8]["details"]["region"] == "Adriatic" and items[8]["details"]["bands"]["vv"]["max_valid"] == 15.0
    # [A3] (CODE_CHANGES 6.3 (a)): the item-8 record holds the integer counts of the decode with their shares
    c8 = items[8]["details"]["counts"]
    assert set(c8) == set(xg0x.ITEM8_COUNTS + xg0x.ITEM8_VH_COUNTS) and all(type(v) is int for v in c8.values())
    assert c8["n_pixels"] == H * W and c8["n_valid"] == items[8]["details"]["n_valid"] and c8["n_floor"] == 0
    assert set(items[8]["details"]["shares"]) == set(xg0x.ITEM8_SHARES) and "item 8 shares" in summary_text(log)
    assert {r["item"] for r in sc["novh"]["results"]} == {3, 5}  # items 6 to 8 only for a passing scene
    assert {r["item"]: r["consequence"] for r in sc["misal"]["results"]}[7] == "C-X3"
    summary = x_g0x.summary_path(log).read_text()
    assert "7 scene line(s) written: 4 accepted, 3 replaced, 1 with a stopping check" in summary
    assert "STOP" in summary and "packb" in summary and text in summary


def summary_text(log):
    return x_g0x.summary_path(log).read_text()


def test_run_scenes_without_shoreline_leaves_alignment_pending(tmp_path):
    root = tmp_path / "root"
    xs.write_scene(root, "validation", "good", H=H, W=W, land_cols=60, seed=1)
    log = tmp_path / "x.json"
    code, text = x_g0x.run_scenes(root, "validation", ["good"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_OK and "pending" in text
    r7 = {r["item"]: r for r in json.loads(log.read_text())["g0x"]["scenes"]["good"]["results"]}[7]
    assert r7["consequence"] == "pending" and r7["passed"] is None
    line = json.loads((root / xg0x.G0X_LOG_NAME).read_text())
    assert line["passed"] and line["failed_items"] == []


def test_run_scenes_stops_on_a_missing_or_ambiguous_scene_folder(tmp_path):
    """A received scene without a folder, or with VV_dB.tif in both extraction layouts, is not checked:
    no line is written (x_download keeps it as received) and the run exits with a stop. The stop ends the
    run (author decision Q1), so the ambiguous scene after the missing one is checked in a second run."""
    root = tmp_path / "root"
    xs.write_scene(root, "validation", "ambig", H=H, W=W, land_cols=60, seed=8, nested=True)
    shutil.copyfile(root / "validation" / "ambig" / "ambig" / "VV_dB.tif", root / "validation" / "ambig" / "VV_dB.tif")
    log = tmp_path / "x.json"
    code, text = x_g0x.run_scenes(root, "validation", ["absent", "ambig"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_STOP
    assert "STOP absent: no scene folder" in text and "STOP ambig:" not in text
    assert "not checked because of the stop at absent (rule section 0.2): ambig" in text
    code, text = x_g0x.run_scenes(root, "validation", ["ambig"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_STOP and "STOP ambig:" in text and "both extraction layouts" in text
    assert not (root / xg0x.G0X_LOG_NAME).exists() and not (tmp_path / "trash").exists()
    assert "0 scene line(s) written" in text


def _lines_and_records(root, log):
    """(jsonl lines by scene in file order, detailed log records by scene) after a scenes run."""
    p = root / xg0x.G0X_LOG_NAME
    lines = {r["scene"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}
    records = json.loads(log.read_text())["g0x"].get("scenes", {}) if log.exists() else {}
    return lines, records


def _main_setup(root, ids, monkeypatch, split="validation"):
    """Downloader state (accepted lines matching a synthetic manifest) and the two monkeypatches that let
    x_g0x.main run the scenes subcommand on synthetic scenes: a synthetic gate instead of the real one
    (which refuses during the test run) and the synthetic manifest instead of the frozen one."""
    sha = {s: hashlib.sha1(s.encode()).hexdigest() for s in ids}
    manifest = {"scenes": [{"scene_id": s, "split": split, "sha1": sha[s]} for s in ids]}
    Path(root).mkdir(parents=True, exist_ok=True)
    with open(root / x_download.LOG_NAME, "w", encoding="utf-8") as f:
        for s in ids:
            f.write(json.dumps({"status": "accepted", "scene": s, "split": split, "sha1": sha[s],
                                "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    purposes = []

    def fake_open_gate(r=None, *, purpose="read", report=None):
        purposes.append(purpose)
        return xroot.synthetic_gate(r)

    monkeypatch.setattr(xroot, "open_gate", fake_open_gate)
    monkeypatch.setattr(x_g0x, "_manifest", lambda: manifest)
    return x_g0x.split_order(manifest, split), purposes


def _keep_received(root, keep):
    """Rewrite the downloader's log so that only the scenes in keep have their accepted line (the others are
    not received yet); returns the removed lines by scene, to append later."""
    p = root / x_download.LOG_NAME
    lines = p.read_text().splitlines()
    removed = {json.loads(ln)["scene"]: ln for ln in lines if json.loads(ln)["scene"] not in keep}
    p.write_text("".join(ln + "\n" for ln in lines if json.loads(ln)["scene"] in keep))
    return removed


def _append_lines(path, *texts):
    with open(path, "a", encoding="utf-8") as f:
        for t in texts:
            f.write((t if isinstance(t, str) else json.dumps(t)) + "\n")


def _check_spy(monkeypatch):
    """Record the scene IDs that x_g0x.check_scene is called for (the real check still runs)."""
    real = x_g0x.check_scene
    seen = []

    def spy_check(root_, split, scene_id, **kw):
        seen.append(scene_id)
        return real(root_, split, scene_id, **kw)

    monkeypatch.setattr(x_g0x, "check_scene", spy_check)
    return seen


def test_run_scenes_unknown_bathymetry_epsg_stops_item7_and_logs_every_scene(tmp_path, monkeypatch, capsys):
    """Review F1: bathymetry.tif with EPSG 32767 (user-defined, no code the reader can map) after a good
    scene. xmask.bathy_status gets both reader headers and raises CrsUndecided; check_scene records it
    as G0-X item 7 "stop" with the exception message as the reason (never C-X3 "crs"). The good scene's
    line and its detailed record exist, the undecided scene's too, and main() exits 4 with the log
    written; a rerun finds no scene left to check."""
    root = tmp_path / "root"
    xs.write_scene(root, "validation", "good", H=H, W=W, land_cols=60, seed=1)
    xs.write_scene(root, "validation", "noepsg", H=H, W=W, land_cols=60, seed=2, bathy_epsg=32767)
    gate = xroot.synthetic_gate(root)
    files = xview3.locate_scene(root, "validation", "noepsg", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    assert infos["bathymetry"].epsg is None and infos["vv"].epsg == xs.EPSG
    with pytest.raises(xmask.CrsUndecided) as exc:
        xmask.bathy_status(xview3.load_bathymetry(files, infos, gate=gate),
                           xview3.scene_geometry(infos["vv"], "noepsg", "validation"),
                           bathy_info=infos["bathymetry"], vv_info=infos["vv"])
    want_reason = str(exc.value)
    assert "epsg_source" in want_reason and "3072: 32767" in want_reason  # the headers reached the message
    log, trash = tmp_path / "logs" / "x_day1_checks.json", tmp_path / "trash"
    code, text = x_g0x.run_scenes(root, "validation", ["good", "noepsg"], gate=gate, log_path=log, trash_dir=trash)
    assert code == x_g0x.EXIT_STOP
    lines, records = _lines_and_records(root, log)
    assert list(lines) == ["good", "noepsg"] and set(records) == {"good", "noepsg"}
    for sid in lines:
        assert records[sid]["line"] == lines[sid]  # every result line has its detailed record
    assert lines["good"]["passed"] and not lines["good"]["stop"] and lines["good"]["failed_items"] == []
    assert lines["noepsg"]["passed"] and lines["noepsg"]["stop"] and lines["noepsg"]["failed_items"] == [7]
    assert lines["noepsg"]["consequences"]["7"] == "stop"
    r7 = {r["item"]: r for r in records["noepsg"]["results"]}[7]
    assert r7["passed"] is False and r7["consequence"] == "stop" and r7["details"]["reason"] == want_reason
    assert r7["details"]["status"] == {"present": True, "same_crs": None, "covers": None}
    assert r7["details"]["bathy_epsg"] is None and "cx3_reason" not in r7["details"]
    assert {r["item"] for r in records["noepsg"]["results"]} == {3, 4, 5, 6, 7, 8}  # item 8 still logged
    assert "item 7: FAILED -> stop" in text and "STOP: item 7" in text and not trash.exists()
    assert text in x_g0x.summary_path(log).read_text()
    # the same through the command line: exit code 4 (stop), log and summary written
    root2 = tmp_path / "root2"
    xs.write_scene(root2, "validation", "good", H=H, W=W, land_cols=60, seed=1)
    xs.write_scene(root2, "validation", "noepsg", H=H, W=W, land_cols=60, seed=2, bathy_epsg=32767)
    order, purposes = _main_setup(root2, ["good", "noepsg"], monkeypatch)
    log2 = tmp_path / "logs2" / "x_day1_checks.json"
    argv = ["scenes", "--split", "validation", "--root", str(root2), "--log", str(log2), "--trash-dir", str(trash)]
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP and purposes == ["read"]
    out = capsys.readouterr().out
    assert "noepsg: accepted" in out and "item 7: FAILED -> stop (G0-X item 7 / C-X3: cannot decide" in out
    lines2, records2 = _lines_and_records(root2, log2)
    assert list(lines2) == order and set(records2) == set(order)
    assert all(records2[s]["line"] == lines2[s] for s in order)
    r7 = {r["item"]: r for r in records2["noepsg"]["results"]}[7]
    assert r7["consequence"] == "stop" and "the bathymetry raster has no EPSG code" in r7["details"]["reason"]
    assert "1 with a stopping check" in x_g0x.summary_path(log2).read_text()
    # both scenes have a line now, but the stop outlives the rerun (rule section 0.2, the analysis halts at a
    # stop): exit 4 again, naming the stopped scene, and nothing is checked or written
    n_lines = len((root2 / xg0x.G0X_LOG_NAME).read_text().splitlines())
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and "noepsg" in out and "good" not in out.split("hold the run")[1]
    assert "no received validation scene without a G0-X result" not in out
    assert len((root2 / xg0x.G0X_LOG_NAME).read_text().splitlines()) == n_lines


def test_run_scenes_crash_midway_leaves_lines_and_records_consistent(tmp_path, monkeypatch, capsys):
    """An exception in the middle of a scenes run (here: check_scene raising on one scene) leaves every
    scene before it with both its result line and its detailed log record, and nothing for the scene
    that raised or any later one; main() reports an internal error (exit 3)."""
    root = tmp_path / "root"
    ids = ["good", "novh", "boom", "later"]
    for i, s in enumerate(ids):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=10 + i, with_vh=s != "novh")
    real_check = x_g0x.check_scene

    def crashing_check(root_, split, scene_id, **kw):
        if scene_id == "boom":
            raise RuntimeError("synthetic crash in the middle of the run")
        return real_check(root_, split, scene_id, **kw)

    monkeypatch.setattr(x_g0x, "check_scene", crashing_check)
    log, trash = tmp_path / "x.json", tmp_path / "trash"
    with pytest.raises(RuntimeError, match="synthetic crash"):
        x_g0x.run_scenes(root, "validation", ids, gate=xroot.synthetic_gate(root), log_path=log, trash_dir=trash)
    lines, records = _lines_and_records(root, log)
    assert list(lines) == ["good", "novh"] and set(records) == {"good", "novh"}
    assert all(records[s]["line"] == lines[s] for s in lines)
    assert records["novh"]["note"].startswith("moved to Trash/") and not lines["novh"]["passed"]
    summary = x_g0x.summary_path(log).read_text()
    assert "G0-X scenes validation: good" in summary and "G0-X scenes validation: novh" in summary
    assert "boom" not in summary and "end of run" not in summary
    # through main(): exit 3; the scenes before the crash (in split order) are complete, none after it
    root2 = tmp_path / "root2"
    for i, s in enumerate(ids):
        xs.write_scene(root2, "validation", s, H=H, W=W, land_cols=60, seed=10 + i, with_vh=s != "novh")
    order, _ = _main_setup(root2, ids, monkeypatch)
    log2 = tmp_path / "x2.json"
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root2), "--log", str(log2),
                       "--trash-dir", str(trash)]) == x_g0x.EXIT_INTERNAL
    assert "internal error (RuntimeError: synthetic crash" in capsys.readouterr().err
    before = order[:order.index("boom")]
    lines2, records2 = _lines_and_records(root2, log2)
    assert list(lines2) == before and set(records2) == set(before)
    assert all(records2[s]["line"] == lines2[s] for s in before)


def test_run_scenes_writes_the_record_before_the_line(tmp_path, monkeypatch):
    """The detailed record is written before the result line: if the log write fails, the scene gets no
    line (a rerun checks it again); if the Trash move of a failed scene fails, line and record both exist
    and the record says the folder was still to be moved."""
    root = tmp_path / "root"
    for i, s in enumerate(("good", "nolog", "novh")):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=20 + i, with_vh=s != "novh")
    gate = xroot.synthetic_gate(root)
    real_record = x_g0x.record_scene

    def failing_record(log_path, scene_id, record):
        if scene_id == "nolog":
            raise OSError("synthetic: the log cannot be written")
        return real_record(log_path, scene_id, record)

    monkeypatch.setattr(x_g0x, "record_scene", failing_record)
    log = tmp_path / "x.json"
    with pytest.raises(OSError, match="synthetic"):
        x_g0x.run_scenes(root, "validation", ["good", "nolog", "novh"], gate=gate, log_path=log,
                         trash_dir=tmp_path / "trash")
    lines, records = _lines_and_records(root, log)
    assert list(lines) == ["good"] and set(records) == {"good"}  # no line without its record
    monkeypatch.setattr(x_g0x, "record_scene", real_record)

    def failing_move(*a, **kw):
        raise RuntimeError("synthetic: the Trash move crashed")

    monkeypatch.setattr(x_g0x, "move_scene_to_trash", failing_move)
    with pytest.raises(RuntimeError, match="Trash move"):
        x_g0x.run_scenes(root, "validation", ["novh"], gate=gate, log_path=log, trash_dir=tmp_path / "trash")
    lines, records = _lines_and_records(root, log)
    assert list(lines) == ["good", "novh"] and set(records) == {"good", "novh"}
    assert records["novh"]["line"] == lines["novh"] and not lines["novh"]["passed"]
    assert records["novh"]["note"].startswith("items 3 to 5 failed: the scene folder is moved to the Trash")
    assert (root / "validation" / "novh" / "VV_dB.tif").is_file()  # the folder was not moved


@pytest.mark.s15(19)
def test_s15_19_run_functions_refuse_real_roots_before_touching_them(tmp_path, spy):
    gate = xroot.synthetic_gate(tmp_path)
    log = tmp_path / "x.json"
    with pytest.raises(xroot.DataAccessRefused):
        x_g0x.run_scenes(xroot.REAL_DATA_ROOT, "validation", ["s1"], gate=gate, log_path=log, trash_dir=tmp_path)
    with pytest.raises(xroot.DataAccessRefused):
        x_g0x.run_labels(xroot.REAL_DATA_ROOT, "validation", xroot.REAL_DATA_ROOT / "validation.csv", ["s1"], ["s1"],
                         gate=gate, log_path=log)
    with pytest.raises(xroot.DataAccessRefused):
        x_g0x.run_hash(xroot.REAL_DATA_ROOT / "validation.csv", "label", "validation", gate=gate, log_path=log)
    with pytest.raises(xroot.DataAccessRefused):  # D3: the list folder only through the string-only check
        xroot.refuse_real(xroot.REAL_LISTS_DIR / "validation.txt")
    with pytest.raises(xroot.DataAccessRefused):
        x_g0x.scene_states(xroot.REAL_DATA_ROOT, {"scenes": []}, gate=gate)
    with pytest.raises(xroot.DataAccessRefused):
        x_g0x.update_log(xroot.REAL_DATA_ROOT / "log.json", lambda sec: None)
    assert spy == [] and not log.exists()


def test_run_labels_items_10_to_14_and_join_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(x_g0x, "D_SIZE", 2)  # a complete synthetic D of 2 scenes (rule: 20)
    root = tmp_path / "root"
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=i, wedge_cols=60)
              for i, s in enumerate(("a1", "a2"))}
    frames = [xs.label_rows(scenes["a1"], [100, 120, 5], [200, 210, 5], confidence=["HIGH", "LOW", "MEDIUM"]),
              xs.label_rows(scenes["a2"], [150], [250], confidence=["MEDIUM"])]
    csv = xs.write_label_csv(root / "validation.csv", *frames)
    gate = xroot.synthetic_gate(root)
    log = tmp_path / "logs" / "x_day1_checks.json"
    # [A3] the validation labels need the item-8 counts of every accepted D scene first (s_VH of C2-X)
    assert x_g0x.run_scenes(root, "validation", ["a1", "a2"], gate=gate, log_path=log,
                            trash_dir=tmp_path / "trash")[0] == x_g0x.EXIT_OK
    code, text = x_g0x.run_labels(root, "validation", csv, ["a1", "a2"], ["a1", "a2", "a3"], gate=gate, log_path=log)
    assert code == x_g0x.EXIT_OK, text
    assert "s_VH of C2-X (logged)" in text
    res = {(r["item"], r["check"]): r for r in json.loads(log.read_text())["g0x"]["labels"]["validation"]["results"]}
    assert res[(10, "")]["passed"] and res[(11, "")]["consequence"] == "log"
    assert res[(12, "label_join")]["details"]["rows_per_accepted_scene"] == {"a1": 3, "a2": 1}
    assert res[(12, "")]["details"]["total"]["invalid_pixel"] == 1  # (5, 5) lies in the no-data wedge
    assert res[(13, "")]["passed"] and res[(13, "")]["details"]["n"] == 2
    assert res[(14, "")]["details"]["n_ships"] == 2
    # a scene whose rows carry a trailing space in scene_id: stop before anything is decoded
    frames[1].loc[0, "scene_id"] = "a2 "
    csv2 = xs.write_label_csv(root / "validation2.csv", *frames)
    code, text = x_g0x.run_labels(root, "validation", csv2, ["a1", "a2"], ["a1", "a2"], gate=gate, log_path=log)
    assert code == x_g0x.EXIT_STOP and "label_join" in text and "not computed" in text
    assert "unchanged from the record logged before" in text
    with pytest.raises(x_g0x.Refused):
        x_g0x.run_labels(root, "validation", csv, [], ["a1"], gate=gate, log_path=log)


def _label_spy(monkeypatch, log):
    """Replace xlabels.read_label_file (called by x_g0x.run_labels) by a wrapper that records each call
    and whether the s_VH record of C2-X existed in the log at that moment."""
    real = xlabels.read_label_file
    calls = []

    def spy_read(path, *, gate):
        data = json.loads(Path(log).read_text()) if Path(log).exists() else {}
        calls.append(data.get("g0x", {}).get(x_g0x.S_VH_KEY))
        return real(path, gate=gate)

    monkeypatch.setattr(xlabels, "read_label_file", spy_read)
    return calls


@pytest.mark.s15(17)
def test_s_vh_is_computed_and_logged_before_the_validation_label_file_is_parsed(tmp_path, monkeypatch):
    """CODE_CHANGES_v4 6.3 (b), (c) and rule section 3 C2-X [A3]: s_VH is computed from the item-8 counts of
    every accepted D scene and logged under one key before xlabels.read_label_file is called for the
    validation split; refused (nothing parsed) when an accepted scene lacks its counts; a later record must
    equal the first; skipped under contingent C1; not computed for the public split."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)  # a complete synthetic D of 3 scenes (rule: 20)
    root = tmp_path / "root"
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=30 + i, wedge_cols=60)
              for i, s in enumerate(("d1", "d2", "d3"))}
    frames = [xs.label_rows(scenes[s], [150], [250], confidence=["HIGH"]) for s in ("d1", "d2", "d3")]
    csv = xs.write_label_csv(root / "validation.csv", *frames)
    gate = xroot.synthetic_gate(root)
    log = tmp_path / "logs" / "x_day1_checks.json"
    calls = _label_spy(monkeypatch, log)
    assert x_g0x.run_scenes(root, "validation", ["d1", "d2"], gate=gate, log_path=log,
                            trash_dir=tmp_path / "trash")[0] == x_g0x.EXIT_OK
    # an accepted scene without its item-8 counts (d3 was never checked): refused before the label file
    with pytest.raises(x_g0x.Refused, match=r"item 8 counts missing .*d3"):
        x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate, log_path=log)
    assert calls == [] and x_g0x.S_VH_KEY not in json.loads(log.read_text())["g0x"]
    assert x_g0x.run_scenes(root, "validation", ["d3"], gate=gate, log_path=log,
                            trash_dir=tmp_path / "trash")[0] == x_g0x.EXIT_OK
    code, text = x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate,
                                  log_path=log)
    assert code == x_g0x.EXIT_OK, text
    assert len(calls) == 1 and calls[0] is not None  # the record existed when the label file was first parsed
    rec = json.loads(log.read_text())["g0x"][x_g0x.S_VH_KEY]
    assert calls[0] == rec and rec["scenes"] == ["d1", "d2", "d3"]
    # the record equals an independent pooling of the decode counts (one ratio over the scenes)
    n45 = nval = 0
    for sid in ("d1", "d2", "d3"):
        files = xview3.locate_scene(root, "validation", sid, gate=gate)
        vc = xview3.decode_scene(files, xview3.read_headers(files, gate=gate), gate=gate, count_values=True).value_counts
        n45, nval = n45 + vc["n_vh_le_45"], nval + vc["n_valid"]
    assert (rec["n_45"], rec["n_valid"]) == (n45, nval) and rec["s_VH"] == n45 / nval
    assert rec["v2_admissible"] is (not 20 * n45 > nval) and rec["level_db"] == -45.0
    assert [r["scene"] for r in rec["per_scene"]] == ["d1", "d2", "d3"]
    # a rerun recomputes the same record and keeps it; a record that differs stops before the label file
    code, text = x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate,
                                  log_path=log)
    assert code == x_g0x.EXIT_OK and len(calls) == 2 and "unchanged" in text
    assert json.loads(log.read_text())["g0x"][x_g0x.S_VH_KEY] == rec
    x_g0x.update_log(log, lambda sec: sec[x_g0x.S_VH_KEY].__setitem__("n_45", rec["n_45"] + 1))
    code, text = x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate,
                                  log_path=log)
    assert code == x_g0x.EXIT_STOP and "differs from the record logged before" in text and len(calls) == 2
    # contingent C1: scenes checked VV only have no VH counts; s_VH is skipped (V2 unavailable, C2-X takes V1)
    log1 = tmp_path / "logs" / "c1.json"
    calls1 = _label_spy(monkeypatch, log1)
    assert x_g0x.run_scenes(root, "validation", ["d1", "d2", "d3"], gate=gate, log_path=log1,
                            trash_dir=tmp_path / "trash", vv_only=True)[0] == x_g0x.EXIT_OK
    with pytest.raises(x_g0x.Refused, match="without --vv-only on scene.* checked VV only"):
        x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate, log_path=log1)
    assert calls1 == []
    # reviews F2/G2: --vv-only on scenes checked with VH (item-8 records with VH counts) is refused before the
    # label file is parsed, so s_VH cannot be skipped by a wrong flag
    with pytest.raises(x_g0x.Refused, match="--vv-only on scene.* checked with VH"):
        x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate, log_path=log,
                         vv_only=True)
    assert len(calls) == 2
    code, text = x_g0x.run_labels(root, "validation", csv, ["d1", "d2", "d3"], ["d1", "d2", "d3"], gate=gate,
                                  log_path=log1, vv_only=True)
    assert code == x_g0x.EXIT_OK and "contingent C1" in text and len(calls1) == 1 and calls1[0] is None
    assert x_g0x.S_VH_KEY not in json.loads(log1.read_text())["g0x"]
    # the public split (T): no s_VH and no D-size condition; the item-8 records must exist and match the flag
    # (a complete synthetic T of 1 scene: author decision Q2 refuses a T outside T_MIN..T_SIZE, rule 20..30)
    monkeypatch.setattr(x_g0x, "T_SIZE", 1)
    monkeypatch.setattr(x_g0x, "T_MIN", 1)
    pub = xs.write_scene(root, "public", "p1", H=H, W=W, land_cols=60, seed=40, wedge_cols=60)
    csvp = xs.write_label_csv(root / "public.csv", xs.label_rows(pub, [150], [250]))
    logp = tmp_path / "logs" / "x_phase2_checks.json"
    callsp = _label_spy(monkeypatch, logp)
    with pytest.raises(x_g0x.Refused, match="item 8 counts missing"):
        x_g0x.run_labels(root, "public", csvp, ["p1"], ["p1"], gate=gate, log_path=logp)
    assert callsp == []
    assert x_g0x.run_scenes(root, "public", ["p1"], gate=gate, log_path=logp,
                            trash_dir=tmp_path / "trash")[0] == x_g0x.EXIT_OK
    with pytest.raises(x_g0x.Refused, match="checked with VH"):
        x_g0x.run_labels(root, "public", csvp, ["p1"], ["p1"], gate=gate, log_path=logp, vv_only=True)
    assert callsp == []
    code, text = x_g0x.run_labels(root, "public", csvp, ["p1"], ["p1"], gate=gate, log_path=logp)
    assert code == x_g0x.EXIT_OK and len(callsp) == 1 and "s_VH" not in text
    assert x_g0x.S_VH_KEY not in json.loads(logp.read_text())["g0x"]


@pytest.mark.s15(17)
def test_validation_labels_are_refused_until_d_is_complete(tmp_path, monkeypatch, capsys):
    """Reviews F1/F4/G1 (rule section 3 C2-X [A3]: s_VH over "all accepted D scenes together", computed "from
    the value counts of every accepted D scene (G0-X item 8), before the label file of the validation split
    is parsed"; section 0.3: phase 1 is for the 20 D scenes). With fewer than D_SIZE accepted scenes the
    validation labels step is refused before anything is read: no read_label_file call and no s_VH
    record. Through main(), D must be complete in the validation order (x_download.plan_split) and every
    D scene must have a G0-X result; the public split has no such condition. (Author decision R2 (2): the
    command line writes the s_VH record to the default G0-X log, --log gets a copy at the end of the run, so
    the spy reads the default log.)"""
    log = tmp_path / "logs" / "x_day1_checks.json"
    calls = _label_spy(monkeypatch, x_g0x.default_log("validation"))
    gate = xroot.synthetic_gate(tmp_path)
    nineteen = [f"d{i:02d}" for i in range(19)]
    assert x_g0x.D_SIZE == rule_v3.D_SIZE == 20
    with pytest.raises(x_g0x.Refused, match=r"complete D \(20 accepted scenes; 19 given\)"):
        x_g0x.run_labels(tmp_path, "validation", tmp_path / "validation.csv", nineteen, nineteen, gate=gate,
                         log_path=log)
    with pytest.raises(x_g0x.Refused, match="complete D"):  # a repeated ID is not a complete D either
        x_g0x.run_labels(tmp_path, "validation", tmp_path / "validation.csv", nineteen + [nineteen[0]],
                         nineteen, gate=gate, log_path=log)
    assert calls == [] and not log.exists()
    # through main() with a synthetic D of 3: two received scenes are not a complete D
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)
    root = tmp_path / "root"
    ids = ("e1", "e2", "e3")
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=60 + i, wedge_cols=60)
              for i, s in enumerate(ids)}
    order, _ = _main_setup(root, list(ids), monkeypatch)
    dl_log = root / x_download.LOG_NAME
    all_lines = dl_log.read_text().splitlines()
    last = order[-1]
    dl_log.write_text("\n".join(ln for ln in all_lines if f'"{last}"' not in ln) + "\n")
    csv = xs.write_label_csv(root / "validation.csv", *[xs.label_rows(scenes[s], [150], [250]) for s in order])
    scenes_argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log),
                   "--trash-dir", str(tmp_path / "trash")]
    labels_argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(csv), "--log", str(log)]
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "D is not complete (2 of 3" in err and "nothing is read" in err
    assert calls == [] and x_g0x.S_VH_KEY not in json.loads(log.read_text())["g0x"]
    # the third scene is received but not yet checked: still refused (no G0-X result)
    with open(dl_log, "a", encoding="utf-8") as f:
        f.write([ln for ln in all_lines if f'"{last}"' in ln][0] + "\n")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED
    assert f"without a G0-X result: ['{last}']" in capsys.readouterr().err and calls == []
    # once D is complete, s_VH is logged over the 3 scenes in D order before the single parse
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    _bind_labels(csv, "validation")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK
    assert len(calls) == 1 and calls[0]["scenes"] == order


def _public_setup(tmp_path, monkeypatch, name, ids, *, no_vh=(), seed=200):
    """A public root with the scenes written in split order; returns (root, order, log, argv of scenes and
    labels, label-file spy)."""
    root = tmp_path / name
    order, _ = _main_setup(root, list(ids), monkeypatch, split="public")
    sc = {s: xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=seed + i, wedge_cols=60,
                            with_vh=s not in no_vh) for i, s in enumerate(order)}
    csv = xs.write_label_csv(root / "public.csv", *[xs.label_rows(sc[s], [150], [250]) for s in order])
    log = tmp_path / "logs" / f"{name}_phase2.json"
    scenes_argv = ["scenes", "--split", "public", "--root", str(root), "--log", str(log),
                   "--trash-dir", str(tmp_path / "trash")]
    labels_argv = ["labels", "--split", "public", "--root", str(root), "--labels", str(csv), "--log", str(log)]
    return root, order, log, scenes_argv, labels_argv, _label_spy(monkeypatch, log)


@pytest.mark.s15(17)
def test_q2_public_labels_are_refused_until_t_is_complete(tmp_path, monkeypatch, capsys):
    """Author decision Q2 of 8 Dec 2026 (rule section 1: T = the first 30 IDs of the public order that pass
    G0-X, cut only under contingent C-X2 and never below 20; an order exhausted with 20 to 29 accepted
    scenes gives T = those scenes; section 14 C-X2: a cut keeps the T scenes accepted so far, provided
    there are at least 20). labels --split public is refused before anything is read (no read_label_file
    call) until T is complete (x_download.plan_split "complete", a logged C-X2 cut or an exhausted order
    with at least T_MIN accepted scenes) and every T scene has a G0-X result; a held stop is reported first
    (exit 4). Here T_SIZE = 3 and T_MIN = 2 stand for 30 and 20."""
    assert (x_g0x.T_SIZE, x_g0x.T_MIN) == (rule_v3.T_SIZE, 20) == (30, 20)
    monkeypatch.setattr(x_g0x, "T_SIZE", 3)
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    # a partial T: 2 of 3 received and checked, the next position not received yet
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "partial",
                                                                      ["t1", "t2", "t3", "t4"])
    later = _keep_received(root, order[:2])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "T is not complete (2 of 3" in err and "nothing is read" in err and calls == []
    assert "labels" not in json.loads(log.read_text())["g0x"]
    # the third position received but without a G0-X result: still refused
    _append_lines(root / x_download.LOG_NAME, later[order[2]])
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED
    assert f"without a G0-X result: ['{order[2]}']" in capsys.readouterr().err and calls == []
    # T complete (3 accepted in public order, each with a result): the label file is read once, over T
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    _bind_public(tmp_path, monkeypatch, root, order[:3], "partial")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK
    rec = json.loads(log.read_text())["g0x"]["labels"]["public"]
    assert len(calls) == 1 and rec["accepted"] == order[:3] and rec["t_end"] == "complete"  # how T ended is logged
    # run_labels itself refuses a T outside T_MIN..T_SIZE (or with a repeated ID) before anything is read
    gate = xroot.synthetic_gate(root)
    for bad in (order[:1], order[:4], [order[0], order[0]]):
        with pytest.raises(x_g0x.Refused, match="complete T"):
            x_g0x.run_labels(root, "public", root / "public.csv", bad, order, gate=gate, log_path=log)
    assert len(calls) == 1


@pytest.mark.s15(17)
def test_q2_public_labels_after_an_exhausted_order_or_a_logged_cx2_cut(tmp_path, monkeypatch, capsys):
    """Q2, the two ways T ends below T_SIZE: the public order exhausted with at least T_MIN accepted scenes
    (T = those scenes), and a logged C-X2 cut (a disk-guard record of the downloader, kind "disk", at the
    first unresolved public position, with at least T_MIN accepted scenes before it; T = the scenes
    accepted so far). Fewer than T_MIN, a missing cut record or a held stop: nothing is read."""
    monkeypatch.setattr(x_g0x, "T_SIZE", 3)
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    # exhausted: the order holds 3 positions, one fails item 3 (replaced), so 2 are accepted
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "exhausted",
                                                                      ["x1", "x2", "x3"], no_vh=("x2",))
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    monkeypatch.setattr(x_g0x, "T_MIN", 3)
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP  # a rule stop exits 4 (author decision R1 (c))
    err = capsys.readouterr().err
    assert "STOP" in err and "exhausted" in err and "stop and ask the author" in err and calls == []
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    _bind_public(tmp_path, monkeypatch, root, [s for s in order if s != "x2"], "exhausted")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert len(calls) == 1
    rec = json.loads(log.read_text())["g0x"]["labels"]["public"]
    assert rec["accepted"] == [s for s in order if s != "x2"] and rec["t_end"] == "public order exhausted"
    # a C-X2 cut: 2 accepted, the third position stopped by the disk guard (a failed check before it); a fresh
    # default log root, since the public labels record of the exhausted T is write-once (R4a B5)
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", tmp_path / "cut_logs")
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "cut",
                                                                      ["c1", "c2", "c3", "c4"])
    later = _keep_received(root, order[:2])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    rec = {"status": "failed", "scene": order[2], "split": "public", "position": 3, "kind": "transfer",
           "rule_attempt": True, "transfer_failure": True, "started_utc": "2026-12-09T10:00:00Z"}
    _append_lines(root / x_download.FAIL_LOG_NAME, rec)  # a transfer failure is no cut
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED
    assert "T is not complete (2 of 3" in capsys.readouterr().err and calls == []
    _append_lines(root / x_download.FAIL_LOG_NAME, dict(rec, scene=order[3], position=4, kind="disk",
                                                        rule_attempt=False, transfer_failure=False))
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_REFUSED  # a disk record at a later position is no cut of T here
    capsys.readouterr()
    assert calls == []
    _append_lines(root / x_download.FAIL_LOG_NAME, dict(rec, kind="disk", rule_attempt=False, transfer_failure=False))
    monkeypatch.setattr(x_g0x, "T_MIN", 3)
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP  # a cut never leaves T below T_MIN: a rule stop (R1 (c))
    err = capsys.readouterr().err
    assert "T is not complete (2 of 3" in err and calls == []  # refused by complete_t itself
    assert f"C-X2 cut is logged at public position 3 ({order[2]}) with fewer than 3 accepted" in err
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    _bind_public(tmp_path, monkeypatch, root, order[:2], "cut")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK
    assert "C-X2" in capsys.readouterr().out and len(calls) == 1
    rec = json.loads(log.read_text())["g0x"]["labels"]["public"]
    assert rec["accepted"] == order[:2] and rec["t_end"] == "cut under contingent C-X2"
    assert later  # the cut scenes were never received
    # a held stop is reported first (exit 4), also while T is not complete
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "held",
                                                                      ["h1", "h2", "h3"])
    _keep_received(root, order[:1])
    xs.write_scene(root, "public", order[0], H=H, W=W, land_cols=60, seed=250, bathy_epsg=32767)
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and "the label file is not read" in out and calls == []


def _disk_record(scene, position, **kw):
    """A downloader record of a public stream stopped by the disk guard (C-X2, kind "disk")."""
    return dict({"status": "failed", "scene": scene, "split": "public", "position": position, "kind": "disk",
                 "rule_attempt": False, "transfer_failure": False, "started_utc": "2026-12-20T10:00:00Z"}, **kw)


@pytest.mark.s15(17)
def test_q2_a_logged_cx2_cut_fixes_t_even_if_streaming_went_on(tmp_path, monkeypatch, capsys):
    """Review F2 of the Q2 round (rule section 14 C-X2: "In phase 2, if the condition fails, no further T scene
    is streamed and T = the T scenes accepted so far, provided there are at least 20 ... with fewer than 20,
    stop and ask the author"; section 1: the cut removes the last positions of T). The earliest logged cut
    inside the walk fixes T. If the cut scene, or any later one, is streamed and resolved anyway, the walk
    no longer matches the cut: complete_t refuses (stop and ask the author) instead of returning a complete
    T, whether the walk then reaches T_SIZE or stays open; a cut with fewer than T_MIN accepted scenes before
    it refuses even if streaming went on. A disk record of a re-stream is no cut. Nothing is read."""
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    for t_size, name in ((3, "full"), (4, "open")):
        monkeypatch.setattr(x_g0x, "T_SIZE", t_size)
        root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, f"late_{name}",
                                                                          ["c1", "c2", "c3", "c4", "c5"])
        later = _keep_received(root, order[:2])
        assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
        capsys.readouterr()
        gate = xroot.synthetic_gate(root)
        _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[2], 3, restream=True))
        st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
        with pytest.raises(x_g0x.Refused, match="no C-X2 cut is logged"):  # a re-stream record is no cut
            x_g0x.complete_t(order, st, root, gate=gate)
        _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[2], 3))
        assert x_g0x.cx2_cut_index(order, root, gate=gate) == 2
        assert x_g0x.complete_t(order, st, root, gate=gate) == (order[:2], "cut under contingent C-X2")
        # the cut scene is streamed anyway and checked: T is no longer what the cut fixed
        _append_lines(root / x_download.LOG_NAME, later[order[2]])
        assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
        capsys.readouterr()
        st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
        assert x_download.plan_split(order, st, t_size).state == ("complete" if t_size == 3 else "open")
        with pytest.raises(x_g0x.RuleStop, match=rf"cut is logged at public position 3 \({order[2]}\), but position\(s\) "
                                                 rf"at or after it were resolved later \({order[2]}\)"):
            x_g0x.complete_t(order, st, root, gate=gate)
        assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP  # a rule stop exits 4 (author decision R1 (c))
        err = capsys.readouterr().err
        assert "stop and ask the author" in err and "nothing is read" in err and calls == []
        assert "labels" not in json.loads(log.read_text())["g0x"]
    # a cut with one accepted scene before it (T_MIN 2), and streaming went on: refused for the cut, not complete
    monkeypatch.setattr(x_g0x, "T_SIZE", 3)
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "low",
                                                                      ["e1", "e2", "e3", "e4"])
    later = _keep_received(root, order[:1])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[1], 2))
    gate = xroot.synthetic_gate(root)
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    with pytest.raises(x_g0x.RuleStop, match=r"public position 2 .* with fewer than 2 accepted scenes before it"):
        x_g0x.complete_t(order, st, root, gate=gate)
    _append_lines(root / x_download.LOG_NAME, later[order[1]], later[order[2]])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    assert x_download.plan_split(order, st, 3).state == "complete"
    with pytest.raises(x_g0x.RuleStop, match="resolved later"):
        x_g0x.complete_t(order, st, root, gate=gate)
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP and calls == []  # R1 (c): exit 4
    capsys.readouterr()
    # a second record at a later position (4) does not move the cut: the earliest record (position 2) governs
    _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[3], 4))
    assert x_g0x.cx2_cut_index(order, root, gate=gate) == 1


@pytest.mark.s15(17)
def test_q2_a_cut_beyond_a_complete_walk_removes_nothing(tmp_path, monkeypatch, capsys):
    """Q2: a C-X2 record at a position after the first T_SIZE accepted scenes lies beyond the walk, so T is
    complete with T_SIZE scenes and the public labels run reads the label file once."""
    monkeypatch.setattr(x_g0x, "T_SIZE", 2)
    monkeypatch.setattr(x_g0x, "T_MIN", 1)
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "beyond",
                                                                      ["b1", "b2", "b3"])
    _keep_received(root, order[:2])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[2], 3))
    gate = xroot.synthetic_gate(root)
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    assert x_g0x.complete_t(order, st, root, gate=gate) == (order[:2], "complete")
    capsys.readouterr()
    _bind_public(tmp_path, monkeypatch, root, order[:2], "beyond")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK and len(calls) == 1


@pytest.mark.s15(17)
def test_q2_a_systematic_walk_never_ends_t(tmp_path, monkeypatch, capsys):
    """Q2 / rule section 1 (mutation S3): three consecutive public positions not received is a systematic
    failure (stop and ask the author), never a complete T, even with at least T_MIN accepted scenes before
    it; the labels run is refused and the label file is not read."""
    monkeypatch.setattr(x_g0x, "T_SIZE", 4)
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    root, order, log, scenes_argv, labels_argv, calls = _public_setup(tmp_path, monkeypatch, "sys",
                                                                      ["s1", "s2", "s3", "s4", "s5", "s6"])
    _keep_received(root, order[:2])
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    recs = [{"status": "failed", "scene": s, "split": "public", "kind": "sha1_mismatch", "started_utc": t,
             "rule_attempt": True, "transfer_failure": False}
            for s in order[2:5] for t in ("2026-12-09T10:00:00Z", "2026-12-09T11:00:00Z")]
    _append_lines(root / x_download.FAIL_LOG_NAME, *recs)
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_download.plan_split(order, st, 4).state == "systematic"
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP  # a rule stop exits 4 (author decision R1 (c))
    err = capsys.readouterr().err
    assert "three consecutive" in err and "STOP" in err and calls == []


def test_vv_only_needs_contingent_c1_in_force(tmp_path, monkeypatch, capsys):
    """Reviews F2/G2 (rule section 3 [A3]: "Under contingent C1, V2 is unavailable and s_VH is not
    computed"; section 14 C1: "If none of the first 20 IDs of the validation order passes both items").
    --vv-only is refused, for scenes and for labels, unless the G0-X result lines show C1 in force; under
    C1 (here with the first 3 positions standing for the first 20) the scenes are checked again VV only and
    the validation labels run without s_VH, with the VH-check evidence kept in the lines."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)
    monkeypatch.setattr(xg0x, "C1_POSITIONS", 3)
    root = tmp_path / "root"
    # a normal D: --vv-only is refused (one position passed items 3 and 4 with VH), nothing is checked
    ok_ids = ("g1", "g2", "g3")
    for i, s in enumerate(ok_ids):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=70 + i, wedge_cols=60)
    order, _ = _main_setup(root, list(ok_ids), monkeypatch)
    log = tmp_path / "logs" / "x_day1_checks.json"
    base = ["--split", "validation", "--root", str(root), "--log", str(log)]
    trash = ["--trash-dir", str(tmp_path / "trash")]
    assert x_g0x.main(["scenes", "--vv-only", *base, *trash]) == x_g0x.EXIT_REFUSED
    assert "--vv-only is for contingent C1 only" in capsys.readouterr().err
    assert not (root / xg0x.G0X_LOG_NAME).exists()
    assert x_g0x.main(["scenes", *base, *trash]) == x_g0x.EXIT_OK
    capsys.readouterr()
    csv = xs.write_label_csv(root / "validation.csv",
                             *[xs.label_rows(xs.write_scene(tmp_path / "x", "validation", s, H=H, W=W, seed=1), [150],
                                             [250]) for s in order])
    calls = _label_spy(monkeypatch, log)
    assert x_g0x.main(["labels", "--vv-only", *base, "--labels", str(csv)]) == x_g0x.EXIT_REFUSED
    assert "contingent C1 only" in capsys.readouterr().err and calls == []
    # a systematic VH fault: no VH raster in the first positions, so contingent C1 is in force
    root2 = tmp_path / "root2"
    c1_ids = ("n1", "n2", "n3")
    sc = {s: xs.write_scene(root2, "validation", s, H=H, W=W, land_cols=60, seed=80 + i, wedge_cols=60, with_vh=False)
          for i, s in enumerate(c1_ids)}
    order2, _ = _main_setup(root2, list(c1_ids), monkeypatch)
    log2 = tmp_path / "logs" / "c1.json"
    base2 = ["--split", "validation", "--root", str(root2), "--log", str(log2)]
    assert x_g0x.main(["scenes", *base2, *trash]) == x_g0x.EXIT_OK  # every scene fails item 3 (replaced)
    capsys.readouterr()
    assert all(not ln["passed"] and ln["vv_only"] is False for ln in x_g0x.result_lines(root2, gate=xroot.synthetic_gate(root2)))
    for i, s in enumerate(c1_ids):  # streamed again under C1 (x_download --restream ID --restream-reason C1)
        xs.write_scene(root2, "validation", s, H=H, W=W, land_cols=60, seed=80 + i, wedge_cols=60, with_vh=False)
    assert x_g0x.main(["scenes", "--vv-only", *base2, *trash, "--scenes", *c1_ids]) == x_g0x.EXIT_OK
    capsys.readouterr()
    lines2 = x_g0x.result_lines(root2, gate=xroot.synthetic_gate(root2))
    assert [ln["vv_only"] for ln in lines2] == [False] * 3 + [True] * 3 and all(ln["passed"] for ln in lines2[3:])
    csv2 = xs.write_label_csv(root2 / "validation.csv", *[xs.label_rows(sc[s], [150], [250]) for s in order2])
    calls2 = _label_spy(monkeypatch, log2)
    # R4a: the binding refusals (INTERFACES.md section 20.8) come before the item-8 record check
    _bind_labels(csv2, "validation")
    assert x_g0x.main(["labels", *base2, "--labels", str(csv2)]) == x_g0x.EXIT_REFUSED  # flag missing
    assert "checked VV only" in capsys.readouterr().err and calls2 == []
    assert x_g0x.main(["labels", "--vv-only", *base2, "--labels", str(csv2)]) == x_g0x.EXIT_OK
    assert "contingent C1" in capsys.readouterr().out and len(calls2) == 1 and calls2[0] is None
    assert x_g0x.S_VH_KEY not in json.loads(log2.read_text())["g0x"]


def test_q3_vv_only_counts_item2_failures_and_give_ups_from_the_download_logs(tmp_path, monkeypatch, capsys):
    """Q3 through the command line: the first positions of the validation order (3 standing for 20) are a
    G0-X item 2 failure (two SHA-1 mismatches), a give-up after transfer failures (three, the latest 24 h
    or more after the first attempt) and a received scene without VH (fails item 3). C1 is then in force,
    so --vv-only is accepted (xg0x.c1_evidence with the not-received positions of the downloader's logs).
    With only two transfer failures the second position is still open and C1 stays pending (refused)."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)
    monkeypatch.setattr(xg0x, "C1_POSITIONS", 3)

    def fail(sid, kind, utc):
        return {"status": "failed", "scene": sid, "split": "validation", "kind": kind, "started_utc": utc,
                "rule_attempt": True, "transfer_failure": kind == "transfer"}

    for name, n_transfer in (("pending", 2), ("decided", 3)):
        root = tmp_path / name
        order, _ = _main_setup(root, ["w1", "w2", "w3", "w4"], monkeypatch)
        item2, gave_up, novh = order[:3]
        _keep_received(root, [novh])
        xs.write_scene(root, "validation", novh, H=H, W=W, land_cols=60, seed=300, with_vh=False)
        times = ["2026-12-08T10:00:00Z", "2026-12-08T11:00:00Z", "2026-12-09T11:00:00Z"]
        _append_lines(root / x_download.FAIL_LOG_NAME, fail(item2, "sha1_mismatch", times[0]),
                      fail(item2, "sha1_mismatch", times[1]),
                      *[fail(gave_up, "transfer", t) for t in times[:n_transfer]])
        manifest = x_g0x._manifest()
        gate = xroot.synthetic_gate(root)
        states = x_g0x.scene_states(root, manifest, gate=gate)
        assert states[item2].outcome() == "failed_item2" and states[item2].not_received()
        assert states[gave_up].outcome() == ("not_received" if n_transfer == 3 else "open")
        log = tmp_path / "logs" / f"{name}.json"
        base = ["--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(tmp_path / "t")]
        assert x_g0x.main(["scenes", *base]) == x_g0x.EXIT_OK  # the received scene fails item 3 (VH missing)
        capsys.readouterr()
        states = x_g0x.scene_states(root, manifest, gate=gate)
        if n_transfer == 3:
            r = x_g0x.require_c1(root, manifest, states, gate=gate)
            assert r.consequence == "C1" and r.details["n_known"] == 3
            assert x_g0x.main(["scenes", "--vv-only", *base]) == x_g0x.EXIT_OK
            assert "contingent C1 only" not in capsys.readouterr().err
        else:
            with pytest.raises(x_g0x.Refused, match="2 known"):
                x_g0x.require_c1(root, manifest, states, gate=gate)
            assert x_g0x.main(["scenes", "--vv-only", *base]) == x_g0x.EXIT_REFUSED
            assert "contingent C1 only" in capsys.readouterr().err


def test_q3_an_unattempted_first20_position_stays_pending(tmp_path, monkeypatch, capsys):
    """Q3 (mutation S2): a first-20 validation position with no downloader record at all (not yet streamed)
    stays pending in require_c1, so --vv-only stays refused; only item-2 failures and give-ups count as not
    passing (here the first 3 positions stand for the first 20)."""
    monkeypatch.setattr(xg0x, "C1_POSITIONS", 3)
    root = tmp_path / "r"
    order, _ = _main_setup(root, ["w1", "w2", "w3", "w4"], monkeypatch)
    item2, untouched, novh = order[:3]
    _keep_received(root, [novh])
    xs.write_scene(root, "validation", novh, H=H, W=W, land_cols=60, seed=300, with_vh=False)
    _append_lines(root / x_download.FAIL_LOG_NAME,
                  *[{"status": "failed", "scene": item2, "split": "validation", "kind": "sha1_mismatch",
                     "started_utc": t, "rule_attempt": True, "transfer_failure": False}
                    for t in ("2026-12-08T10:00:00Z", "2026-12-08T11:00:00Z")])
    log = tmp_path / "logs" / "u.json"
    base = ["--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(tmp_path / "t")]
    assert x_g0x.main(["scenes", *base]) == x_g0x.EXIT_OK  # the received scene fails item 3 (no VH)
    capsys.readouterr()
    gate = xroot.synthetic_gate(root)
    states = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    assert untouched not in states and states[item2].outcome() == "failed_item2"
    assert x_g0x.not_received_in_order(states, order) == [item2]
    with pytest.raises(x_g0x.Refused, match="2 known"):
        x_g0x.require_c1(root, x_g0x._manifest(), states, gate=gate)
    assert x_g0x.main(["scenes", "--vv-only", *base]) == x_g0x.EXIT_REFUSED
    assert "contingent C1 only" in capsys.readouterr().err


def test_a_stopped_scene_holds_scenes_and_labels_until_it_is_checked_again(tmp_path, monkeypatch, capsys):
    """Rule section 0.2 (the analysis halts where the rule says stop) for G0-X: a scene whose latest line
    has stop = true (here the item 7 stop of an undecided bathymetry CRS) passes items 3 to 5, so the
    downloader reads it as passed, but every later scenes run without --scenes for it, and every labels
    run of the split, exits 4 and names it; the label file is not read. A newly received scene is not
    checked while the stop is held (author decision Q1 of 8 Dec 2026; the downloads go on). Once the
    author has resolved the stop, a check with --scenes writes a new line that replaces the old one, and
    the run goes on: a plain rerun checks the new scene."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)  # a complete synthetic D of 3 scenes (rule: 20)
    root = tmp_path / "root"
    ids = ("good", "noepsg", "later")
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=50 + i, wedge_cols=60,
                                bathy_epsg=32767 if s == "noepsg" else None) for i, s in enumerate(ids)}
    order, purposes = _main_setup(root, list(ids), monkeypatch)
    dl_log = root / x_download.LOG_NAME
    all_lines = dl_log.read_text().splitlines()
    dl_log.write_text("\n".join(ln for ln in all_lines if '"later"' not in ln) + "\n")  # later: not received yet
    csv = xs.write_label_csv(root / "validation.csv",
                             *[xs.label_rows(scenes[s], [150], [250]) for s in order])
    log = tmp_path / "logs" / "x_day1_checks.json"
    calls = _label_spy(monkeypatch, x_g0x.default_log("validation"))  # R2 (2): records go to the default log
    scenes_argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log),
                   "--trash-dir", str(tmp_path / "trash")]
    labels_argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(csv), "--log", str(log)]
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    lines = {r["scene"]: r for r in map(json.loads, (root / xg0x.G0X_LOG_NAME).read_text().splitlines())}
    assert lines["noepsg"]["passed"] and lines["noepsg"]["stop"]
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert st["noepsg"].outcome() == "passed"  # items 3 to 5 passed: accepted, and still the stop holds
    # labels: held, nothing read, no labels record and no s_VH record
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and "noepsg" in out and "the label file is not read" in out and calls == []
    g = json.loads(log.read_text())["g0x"]
    assert "labels" not in g and x_g0x.S_VH_KEY not in g
    assert x_g0x.stopped_in_order(st, order) == ["noepsg"]
    # a newly received scene is not checked while the stop is held (Q1): exit 4 naming the held scene
    with open(dl_log, "a", encoding="utf-8") as f:
        f.write([ln for ln in all_lines if '"later"' in ln][0] + "\n")
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "later: accepted" not in out and "hold the run" in out and "noepsg" in out.split("hold the run")[1]
    lines = {r["scene"]: r for r in map(json.loads, (root / xg0x.G0X_LOG_NAME).read_text().splitlines())}
    received = [s for s in order if s != "later"]
    assert set(lines) == set(received[:received.index("noepsg") + 1])  # the first run ended at the stop
    # checking the stopped scene again while the cause persists: it stops again
    assert x_g0x.main(scenes_argv + ["--scenes", "noepsg"]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    # the author resolves the stop (here: a bathymetry raster whose CRS the reader can decide); the check
    # with --scenes writes a new line without a stop, and nothing holds the run any more
    xs.write_scene(root, "validation", "noepsg", H=H, W=W, land_cols=60, seed=51, wedge_cols=60)
    assert x_g0x.main(scenes_argv + ["--scenes", "noepsg"]) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK  # the new scene is checked now
    assert "later: accepted" in capsys.readouterr().out
    lines = {r["scene"]: r for r in map(json.loads, (root / xg0x.G0X_LOG_NAME).read_text().splitlines())}
    assert set(lines) == set(ids) and not lines["later"]["stop"] and not lines["noepsg"]["stop"]
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    assert "no received validation scene without a G0-X result" in capsys.readouterr().out
    _bind_labels(csv, "validation")
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_OK
    assert len(calls) == 1 and calls[0] is not None and calls[0]["scenes"] == order  # s_VH before the parse
    assert set(purposes) == {"read"}


def test_q1_a_stop_halts_the_scene_checks(tmp_path, monkeypatch, capsys):
    """Author decision Q1 of 8 Dec 2026 (rule section 0.2: "Where this rule says "stop" or "stop and ask the
    author", the analysis halts at that point"). Three received scenes, the second of which stops (the
    item 7 stop of an undecided bathymetry CRS): the run ends there, the third scene is not checked (no
    result line, no record, no summary block) and the end-of-run summary names it as not checked because
    of the stop; exit 4. While the stop is held, a plain rerun exits 4 and checks nothing, --scenes with a
    scene that is not held is refused (exit 4) without checking, and --scenes with only the held scene is
    accepted. Once the held scene is checked again and passes, a plain rerun checks the rest."""
    root = tmp_path / "root"
    order, purposes = _main_setup(root, ["k1", "k2", "k3"], monkeypatch)
    first, stopper, third = order
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=90 + i,
                       bathy_epsg=32767 if s == stopper else None)
    log, trash = tmp_path / "logs" / "x_day1_checks.json", tmp_path / "trash"
    argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(trash)]
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert checked == [first, stopper]
    lines, records = _lines_and_records(root, log)
    assert list(lines) == [first, stopper] and set(records) == {first, stopper}  # nothing for the third scene
    assert lines[stopper]["stop"] and lines[stopper]["passed"] and not lines[first]["stop"]
    summary = x_g0x.summary_path(log).read_text()
    assert f"G0-X scenes validation: {third}" not in summary and f"{third}: accepted" not in out
    want = f"not checked because of the stop at {stopper} (rule section 0.2): {third}"
    assert want in out and want in summary
    assert f"2 scene line(s) written: 2 accepted, 0 replaced, 1 with a stopping check (3 scene(s) given, 1 not " \
           f"checked)" in summary
    n_lines = len((root / xg0x.G0X_LOG_NAME).read_text().splitlines())
    # a plain rerun while the stop is held: exit 4, nothing checked or written
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and stopper in out and "no scene is checked" in out and checked == [first, stopper]
    assert len((root / xg0x.G0X_LOG_NAME).read_text().splitlines()) == n_lines
    # --scenes with a scene that is not held (unchecked or already checked), alone or with the held one: refused
    for given in ([third], [first], [stopper, third]):
        assert x_g0x.main(argv + ["--scenes", *given]) == x_g0x.EXIT_STOP, given
        out = capsys.readouterr().out
        assert "hold the run" in out and "refused" in out and checked == [first, stopper], given
        assert len((root / xg0x.G0X_LOG_NAME).read_text().splitlines()) == n_lines
    assert not _lines_and_records(root, log)[0].get(third)
    # --scenes with only the held scene is accepted: it is checked again (the cause persists: it stops again)
    assert x_g0x.main(argv + ["--scenes", stopper]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    assert checked == [first, stopper, stopper]
    assert len((root / xg0x.G0X_LOG_NAME).read_text().splitlines()) == n_lines + 1
    # the author resolves the stop; the held scene passes, then a plain rerun checks the rest
    xs.write_scene(root, "validation", stopper, H=H, W=W, land_cols=60, seed=91)
    assert x_g0x.main(argv + ["--scenes", stopper]) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert checked == [first, stopper, stopper, stopper]
    assert x_g0x.main(argv) == x_g0x.EXIT_OK
    assert f"{third}: accepted" in capsys.readouterr().out and checked[-1] == third
    lines, records = _lines_and_records(root, log)
    assert set(lines) == set(order) and not lines[stopper]["stop"] and records[third]["line"] == lines[third]
    assert set(purposes) == {"read"}


def test_q1_two_held_scenes_each_hold_the_run_until_checked_again(tmp_path, monkeypatch, capsys):
    """Q1 with two held scenes (lines with stop = true for both, as an earlier run could leave them): --scenes
    with one of them checks only that one, and the other still holds the run (exit 4, a "held" block in
    the summary); once both pass again nothing holds the run."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["j1", "j2"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=97 + i, bathy_epsg=32767)
    log, trash = tmp_path / "logs" / "x_day1_checks.json", tmp_path / "trash"
    gate = xroot.synthetic_gate(root)
    for s in order:  # one run per scene, each ending at its stop
        assert x_g0x.run_scenes(root, "validation", [s], gate=gate, log_path=log, trash_dir=trash)[0] == x_g0x.EXIT_STOP
    argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(trash)]
    checked = _check_spy(monkeypatch)
    xs.write_scene(root, "validation", order[0], H=H, W=W, land_cols=60, seed=97)  # the author resolves one stop
    assert x_g0x.main(argv + ["--scenes", order[0]]) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert checked == [order[0]] and "hold the run" in out and order[1] in out.split("hold the run")[1]
    assert "G0-X scenes validation: held" in x_g0x.summary_path(log).read_text()
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP and checked == [order[0]]
    capsys.readouterr()
    xs.write_scene(root, "validation", order[1], H=H, W=W, land_cols=60, seed=98)
    assert x_g0x.main(argv + ["--scenes", order[1]]) == x_g0x.EXIT_OK and checked == order
    capsys.readouterr()
    assert x_g0x.main(argv) == x_g0x.EXIT_OK
    assert "no received validation scene without a G0-X result" in capsys.readouterr().out


def test_q1_run_scenes_ends_at_a_scene_without_a_folder_or_not_decided(tmp_path, monkeypatch):
    """Q1: the other STOP outcomes of the loop end the run in the same way (a received scene without a folder,
    and a scene whose items 3 to 5 cannot be decided); later scenes are not checked and are named."""
    root = tmp_path / "root"
    xs.write_scene(root, "validation", "after", H=H, W=W, land_cols=60, seed=95)
    log = tmp_path / "x.json"
    checked = _check_spy(monkeypatch)
    code, text = x_g0x.run_scenes(root, "validation", ["absent", "after"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_STOP and checked == ["absent"]
    assert "not checked because of the stop at absent (rule section 0.2): after" in text
    assert not (root / xg0x.G0X_LOG_NAME).exists() and "after" not in json.loads(log.read_text())["g0x"]["scenes"]
    real = x_g0x.check_scene

    def undecided(root_, split, scene_id, **kw):
        chk = real(root_, split, scene_id, **kw)
        if scene_id == "undecided":  # item 5 left undecided (no result for it)
            chk.results[:] = [r for r in chk.results if r.item != 5]
            chk.note = "items 3 to 5 cannot be decided"
        return chk

    monkeypatch.setattr(x_g0x, "check_scene", undecided)
    xs.write_scene(root, "validation", "undecided", H=H, W=W, land_cols=60, seed=96)
    code, text = x_g0x.run_scenes(root, "validation", ["undecided", "after"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_STOP and "NOT DECIDED" in text
    assert "not checked because of the stop at undecided (rule section 0.2): after" in text
    scenes = json.loads(log.read_text())["g0x"]["scenes"]
    assert scenes["undecided"]["line"] is None and "after" not in scenes
    assert not (root / xg0x.G0X_LOG_NAME).exists()
    # the record without a line holds the scene (review F1 of the Q1 round): held_in_order names it
    st = {s: x_download.SceneState(s, accepted={"status": "accepted"}) for s in ("undecided", "after")}
    assert x_g0x.unlined_in_order(log, "validation", ["undecided", "after"]) == ["undecided"]
    assert x_g0x.unlined_in_order(log, "public", ["undecided", "after"]) == []  # the record of another split
    assert x_g0x.held_in_order(st, ["after", "undecided"], log, "validation") == ["undecided"]


def test_q1_run_scenes_ends_at_an_ambiguous_scene(tmp_path, monkeypatch):
    """Q1 (review F5 / mutation S1): a scene with VV_dB.tif in both extraction layouts (AmbiguousLayout) ends
    the run like the other STOP outcomes; the scene after it is not checked (no record, no line) and is
    named as not checked because of the stop. Author decision R2 (1): the ambiguous scene gets a record
    without a result line (and no results), so it holds later runs."""
    root = tmp_path / "root"
    xs.write_scene(root, "validation", "ambig", H=H, W=W, land_cols=60, seed=8, nested=True)
    shutil.copyfile(root / "validation" / "ambig" / "ambig" / "VV_dB.tif", root / "validation" / "ambig" / "VV_dB.tif")
    xs.write_scene(root, "validation", "after", H=H, W=W, land_cols=60, seed=95)
    checked = _check_spy(monkeypatch)
    log = tmp_path / "x.json"
    code, text = x_g0x.run_scenes(root, "validation", ["ambig", "after"], gate=xroot.synthetic_gate(root),
                                  log_path=log, trash_dir=tmp_path / "trash")
    assert code == x_g0x.EXIT_STOP and checked == ["ambig"]
    assert "STOP ambig:" in text and "both extraction layouts" in text
    assert "not checked because of the stop at ambig (rule section 0.2): after" in text
    recs = json.loads(log.read_text())["g0x"]["scenes"]
    assert not (root / xg0x.G0X_LOG_NAME).exists() and list(recs) == ["ambig"]
    assert recs["ambig"]["line"] is None and recs["ambig"]["results"] == []
    assert recs["ambig"]["hold"] == "both extraction layouts"


def test_q1_a_cx1_header_stop_without_a_line_holds_the_run(tmp_path, monkeypatch, capsys):
    """Review F1 of the Q1 round: a VV header that cannot be parsed is the contingent C-X1 stop of item 6;
    check_scene returns before items 4 and 5, so no result line is written (the downloader keeps the
    scene as received) and only the detailed record (line None) shows the stop. That record holds the run
    like a line with stop = true: the run ends there, a plain rerun and --scenes with another scene exit 4
    without checking anything, a labels run exits 4 without reading the label file, and --scenes with the
    held scene checks it again; once its header parses, its line is written and the run goes on."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["a1", "a2", "a3"], monkeypatch)
    first, broken, third = order
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=10 + i, wedge_cols=60)
    (root / "validation" / broken / "VV_dB.tif").write_bytes(b"this is not a tiff header" * 4)
    log, trash = tmp_path / "logs" / "x_day1_checks.json", tmp_path / "trash"
    argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(trash)]
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, log)
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert checked == [first, broken] and f"not checked because of the stop at {broken}" in out
    lines, records = _lines_and_records(root, log)
    assert list(lines) == [first] and records[broken]["line"] is None and third not in records
    assert [(r["item"], r["consequence"]) for r in records[broken]["results"]] == [(3, "none"), (6, "C-X1")]
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert st[broken].outcome() == "received" and x_g0x.stopped_in_order(st, order) == []  # no line to say stop
    assert x_g0x.held_in_order(st, order, log, "validation") == [broken]
    n_summary = len(x_g0x.summary_path(log).read_text())
    for extra in ([], ["--scenes", third], ["--scenes", broken, third]):  # held: nothing is checked
        assert x_g0x.main(argv + extra) == x_g0x.EXIT_STOP, extra
        out = capsys.readouterr().out
        assert "hold the run" in out and broken in out.split("hold the run")[1] and checked == [first, broken], extra
        assert third not in _lines_and_records(root, log)[0]
    assert len(x_g0x.summary_path(log).read_text()) == n_summary  # refused runs write no summary block
    labels_argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"),
                   "--log", str(log)]
    assert x_g0x.main(labels_argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and broken in out and "the label file is not read" in out and calls == []
    # the cause persists: checked again with --scenes, it stops again (still no line)
    assert x_g0x.main(argv + ["--scenes", broken]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    assert checked == [first, broken, broken] and _lines_and_records(root, log)[1][broken]["line"] is None
    # the author resolves the stop (a readable VV raster): the held scene gets its line, then the rest is checked
    xs.write_scene(root, "validation", broken, H=H, W=W, land_cols=60, seed=11, wedge_cols=60)
    assert x_g0x.main(argv + ["--scenes", broken]) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert x_g0x.main(argv) == x_g0x.EXIT_OK
    assert f"{third}: accepted" in capsys.readouterr().out and checked == [first, broken, broken, broken, third]
    lines, records = _lines_and_records(root, log)
    assert set(lines) == set(order) and all(records[s]["line"] == lines[s] for s in order)


def test_run_hash_counts_downloads_from_the_log(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    f = root / "public.csv"
    f.write_bytes(b"x,y\n1,2\n")
    gate = xroot.synthetic_gate(root, purpose="hash")
    log = tmp_path / "x_phase2_checks.json"
    code, text = x_g0x.run_hash(f, "label", "public", gate=gate, log_path=log)
    assert code == x_g0x.EXIT_REDOWNLOAD and "download the file once more" in text  # author decision S1 (9)
    code, text = x_g0x.run_hash(f, "label", "public", gate=gate, log_path=log)
    assert code == x_g0x.EXIT_STOP and "STOP" in text
    recs = json.loads(log.read_text())["g0x"]["files"]["label/public"]
    assert [r["consequence"] for r in recs] == ["redownload", "stop"] and [r["details"]["attempt"] for r in recs] == [1, 2]
    monkeypatch.setattr(xg0x, "expected_sha1", lambda kind, split: hashlib.sha1(f.read_bytes()).hexdigest())
    code, text = x_g0x.run_hash(f, "shoreline", "public", gate=gate, log_path=log)
    assert code == x_g0x.EXIT_OK and "matches" in text


def test_run_lists_and_extractor_refusal(tmp_path):
    def manifest(nv, npub):
        return {"scenes": [{"scene_id": f"v{i}", "split": "validation"} for i in range(nv)]
                + [{"scene_id": f"p{i}", "split": "public"} for i in range(npub)]}

    log = tmp_path / "x.json"
    assert x_g0x.run_lists(manifest(50, 150), log_path=log)[0] == x_g0x.EXIT_OK
    assert x_g0x.run_lists(manifest(49, 150), log_path=log)[0] == x_g0x.EXIT_STOP
    assert json.loads(log.read_text())["g0x"]["lists"]["consequence"] == "stop"
    # a scene whose matching archive the extractor refused: item 3 failed, read back as a replacement
    root = tmp_path / "dest"
    root.mkdir()
    (root / x_download.FAIL_LOG_NAME).write_text(json.dumps(
        {"status": "failed", "scene": "v7", "split": "validation", "kind": "archive_refused",
         "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    gate = xroot.synthetic_gate(root)
    mani = {"scenes": [{"scene_id": "v7", "split": "validation", "sha1": "0" * 40}]}
    states = x_g0x.scene_states(root, mani, gate=gate)
    assert states["v7"].received() and states["v7"].outcome() == "open"
    code, _ = x_g0x.run_extractor_refused(root, "validation", "v7", states, gate=gate, log_path=log)
    assert code == x_g0x.EXIT_OK
    assert x_g0x.scene_states(root, mani, gate=gate)["v7"].outcome() == "failed_g0x"
    with pytest.raises(x_g0x.Refused):
        x_g0x.run_extractor_refused(root, "validation", "v8", states, gate=gate, log_path=log)


# ------------------------------------------------------------------ the command line refuses without the real gate


@pytest.mark.s15(19)
@pytest.mark.parametrize("argv", [["scenes", "--split", "validation"], ["labels", "--split", "public", "--labels", "x.csv"],
                                  ["hash", "--split", "validation", "--kind", "label", "--file", "v.csv"],
                                  ["extractor-refused", "--split", "validation", "--scene", "v1", "--extractor-checked"]])
def test_s15_19_cli_refuses_during_the_test_run(tmp_path, argv, capsys, spy):
    log = tmp_path / "x.json"
    assert x_g0x.main(argv + ["--log", str(log)]) == x_g0x.EXIT_REFUSED
    assert "refused" in capsys.readouterr().err
    assert not log.exists() and not x_g0x.summary_path(log).exists() and spy == []


@pytest.mark.s15(19)
def test_s15_19_cli_uses_open_gate_with_the_right_purpose(tmp_path, monkeypatch):
    calls = []

    def fake_open_gate(root=None, *, purpose="read", report=xroot.JUNIT_REPORT):
        calls.append((Path(root), purpose))
        raise xroot.DataAccessRefused("refused by the test")

    monkeypatch.setattr(xroot, "open_gate", fake_open_gate)
    log = str(tmp_path / "x.json")
    for argv, purpose in ((["scenes", "--split", "validation"], "read"), (["labels", "--split", "validation",
                                                                            "--labels", "v.csv"], "read"),
                          (["hash", "--split", "public", "--kind", "shoreline", "--file", "p.tar.gz"], "hash"),
                          (["extractor-refused", "--split", "public", "--scene", "p", "--extractor-checked"], "read")):
        assert x_g0x.main(argv + ["--log", log]) == x_g0x.EXIT_REFUSED
        assert calls[-1] == (xroot.data_root(None), purpose)  # the default root is read at call time
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(tmp_path / "r"), "--log", log]) == 2
    assert calls[-1] == (tmp_path / "r", "read")
    assert not xroot.data_root(None).exists()


@pytest.mark.s15(19)
def test_s15_19_open_gate_refuses_missing_or_stale_report(tmp_path, monkeypatch):
    """The read gate needs a complete JUnit report newer than every source file, at the standard path
    <project>/logs/x_synthetic_tests.xml (author decision Q4 of 8 Dec 2026: any other path is refused
    before it is read). Checked with the pytest guard switched off for these calls, on a scratch project
    that stands in for the real one through xroot.PROJECT (its freeze check stubbed here; tests/test_xroot.py
    runs the real one on a synthetic frozen project); the gate root is a temporary folder."""
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "logs").mkdir()
    (proj / "tests" / "test_x.py").write_text("def test_x():\n    pass\n")  # a source newer than the stale report
    monkeypatch.setattr(xroot, "PROJECT", proj)
    monkeypatch.setattr(xroot, "PYTEST_ENV", "X_G0X_TEST_NO_SUCH_VARIABLE")
    monkeypatch.setattr(xroot, "verify_freeze", lambda project: {
        "hash_file": "h", "hash_file_sha256": "0" * 64, "frozen_at_utc": None, "checked_at_utc": "t",
        "v3_record": {"hash_file_sha256": "0" * 64}})
    stale_text = ("<testsuites><testsuite tests='1'><testcase classname='tests.test_xg0x' name='t'/></testsuite>"
                  "</testsuites>")
    stale = tmp_path / "stale.xml"
    stale.write_text(stale_text)
    os.utime(stale, (1_000_000_000, 1_000_000_000))
    for p in (tmp_path / "missing.xml", stale):  # not the standard path: refused, missing or not
        with pytest.raises(xroot.DataAccessRefused, match="only the standard gate report"):
            xroot.open_gate(tmp_path, purpose="read", report=p)
    std = proj / "logs" / "x_synthetic_tests.xml"
    with pytest.raises(xroot.DataAccessRefused, match="JUnit report missing"):
        xroot.open_gate(tmp_path, purpose="read")
    std.write_text(stale_text)
    os.utime(std, (1_000_000_000, 1_000_000_000))
    with pytest.raises(xroot.DataAccessRefused, match="not newer"):
        xroot.open_gate(tmp_path, purpose="read", report=std)


# ------------------------------------------------------------------ author decisions R1 to R3 of 8 Dec 2026


def _broken_header(root, split, sid):
    """Make the VV raster of a written scene unparseable: the contingent C-X1 stop of item 6, recorded in the
    G0-X log without a result line (check_scene returns before items 4 and 5)."""
    (root / split / sid / "VV_dB.tif").write_bytes(b"this is not a tiff header" * 4)


def _two_split_setup(root, vids, pids, monkeypatch):
    """_main_setup for a root that holds received scenes of both splits (one synthetic manifest with both)."""
    sha = {s: hashlib.sha1(s.encode()).hexdigest() for s in (*vids, *pids)}
    manifest = {"scenes": [{"scene_id": s, "split": "validation", "sha1": sha[s]} for s in vids]
                + [{"scene_id": s, "split": "public", "sha1": sha[s]} for s in pids]}
    Path(root).mkdir(parents=True, exist_ok=True)
    with open(root / x_download.LOG_NAME, "w", encoding="utf-8") as f:
        for split, ids in (("validation", vids), ("public", pids)):
            for s in ids:
                f.write(json.dumps({"status": "accepted", "scene": s, "split": split, "sha1": sha[s],
                                    "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    monkeypatch.setattr(xroot, "open_gate", lambda r=None, *, purpose="read", report=None: xroot.synthetic_gate(r))
    monkeypatch.setattr(x_g0x, "_manifest", lambda: manifest)
    return x_g0x.split_order(manifest, "validation"), x_g0x.split_order(manifest, "public")


@pytest.mark.parametrize("split", ["validation", "public"])
def test_r1_a_a_held_stop_is_reported_before_the_no_accepted_scene_refusal(tmp_path, monkeypatch, capsys, split):
    """Author decision R1 (a) (rule section 0.2: the analysis halts at a stop): run_labels reports a held stop
    first, before it refuses for want of an accepted scene. The only received scene of the split has a C-X1
    header stop (a record without a line), so no scene is accepted: the labels run exits 4 naming it (it
    exited 2 with "no accepted scene" before) and the label file is not read."""
    gate = xroot.synthetic_gate(tmp_path)
    log = tmp_path / "direct.json"
    calls = _label_spy(monkeypatch, log)
    code, text = x_g0x.run_labels(tmp_path, split, tmp_path / f"{split}.csv", [], ["z1"], gate=gate, log_path=log,
                                  stopped=["z1"])
    assert code == x_g0x.EXIT_STOP and "hold the run" in text and "z1" in text and "the label file is not read" in text
    assert calls == []
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["r1"], monkeypatch, split=split)
    xs.write_scene(root, split, "r1", H=H, W=W, land_cols=60, seed=300, wedge_cols=60)
    _broken_header(root, split, "r1")
    log = tmp_path / "logs" / "r1a.json"
    assert x_g0x.main(["scenes", "--split", split, "--root", str(root), "--log", str(log),
                       "--trash-dir", str(tmp_path / "trash")]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_g0x.accepted_in_order(st, order) == [] and x_g0x.held_in_order(st, order, x_g0x.default_log(split),
                                                                            split) == ["r1"]
    assert x_g0x.main(["labels", "--split", split, "--root", str(root), "--labels", str(root / f"{split}.csv"),
                       "--log", str(log)]) == x_g0x.EXIT_STOP
    out, err = capsys.readouterr()
    assert "hold the run" in out and "r1" in out and "the label file is not read" in out
    assert "no accepted" not in err and calls == []


@pytest.mark.parametrize("cmd", ["scenes", "labels"])
def test_r1_b_a_held_stop_is_reported_before_the_vv_only_refusal(tmp_path, monkeypatch, capsys, cmd):
    """Author decision R1 (b): a held stop is reported before --vv-only is refused for want of contingent C1.
    The first received scene stops (the item 7 stop of an undecided bathymetry CRS) and C1 is not in force:
    scenes --vv-only and labels --vv-only exit 4 naming the held scene (they exited 2 before), nothing is
    checked and the label file is not read. Once only the held scene is given with --scenes the hold no
    longer refuses, and --vv-only is refused as before (exit 2)."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["b1", "b2"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=310 + i, wedge_cols=60,
                       bathy_epsg=32767 if s == order[0] else None)
    log = tmp_path / "logs" / "r1b.json"
    scenes_argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log),
                   "--trash-dir", str(tmp_path / "trash")]
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, log)
    argv = (scenes_argv if cmd == "scenes" else
            ["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"), "--log", str(log)])
    assert x_g0x.main(argv + ["--vv-only"]) == x_g0x.EXIT_STOP
    out, err = capsys.readouterr()
    assert "hold the run" in out and order[0] in out and "contingent C1 only" not in err
    assert checked == [] and calls == []
    if cmd == "scenes":
        assert x_g0x.main(scenes_argv + ["--vv-only", "--scenes", order[0]]) == x_g0x.EXIT_REFUSED
        assert "contingent C1 only" in capsys.readouterr().err and checked == []


@pytest.mark.parametrize("case", ["d_exhausted", "d_systematic", "d_open", "t_exhausted", "t_systematic",
                                  "cut_below_min", "after_cut", "t_open"])
def test_r1_c_g0x_rule_stops_exit_4(tmp_path, monkeypatch, capsys, case):
    """Author decision R1 (c) (rule section 0.2): where rule sections 1 and 14 say "stop and ask the author", the
    labels run exits 4 (RuleStop), not 2: the validation order exhausted before D_SIZE scenes pass, three
    consecutive positions not received (either split), fewer than T_MIN T scenes after the public order is
    exhausted, a C-X2 cut with fewer than T_MIN accepted scenes before it, and a position resolved after a
    cut. A walk still in progress ("open") is refused as before (exit 2, Refused, not a RuleStop). The label
    file is never read. (The fresh-list cases are the downloader's, tests/test_x_tooling.py.)"""
    sha = "2026-12-09T10:00:00Z"
    if case.startswith("d_"):
        monkeypatch.setattr(x_g0x, "D_SIZE", 3)
        root = tmp_path / "root"
        ids = ["q1", "q2", "q3", "q4", "q5"] if case == "d_systematic" else ["q1", "q2", "q3"]
        order, _ = _main_setup(root, ids, monkeypatch)
        for i, s in enumerate(order):
            xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=320 + i, wedge_cols=60,
                           with_vh=not (case == "d_exhausted" and s == order[1]))
        log = tmp_path / "logs" / "r1c.json"
        scenes_argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log),
                       "--trash-dir", str(tmp_path / "trash")]
        labels_argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"),
                       "--log", str(log)]
        if case == "d_systematic":
            _keep_received(root, order[3:])
            _append_lines(root / x_download.FAIL_LOG_NAME, *[
                {"status": "failed", "scene": s, "split": "validation", "kind": "sha1_mismatch", "started_utc": t,
                 "rule_attempt": True, "transfer_failure": False}
                for s in order[:3] for t in (sha, "2026-12-09T11:00:00Z")])
        elif case == "d_open":
            _keep_received(root, order[:2])
        if case != "d_systematic":
            assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
        complete = lambda st: x_g0x.complete_d(order, st)  # noqa: E731
        want = {"d_exhausted": "the validation order is exhausted", "d_systematic": "three consecutive",
                "d_open": "D is not complete"}[case]
    else:
        monkeypatch.setattr(x_g0x, "T_SIZE", 4 if case in ("t_systematic", "after_cut") else 3)
        monkeypatch.setattr(x_g0x, "T_MIN", 3 if case in ("t_exhausted", "cut_below_min") else 2)
        ids = {"t_exhausted": ["x1", "x2", "x3"], "t_systematic": ["s1", "s2", "s3", "s4", "s5", "s6"],
               "cut_below_min": ["c1", "c2", "c3", "c4"], "after_cut": ["c1", "c2", "c3", "c4", "c5"],
               "t_open": ["o1", "o2", "o3", "o4"]}[case]
        root, order, log, scenes_argv, labels_argv, _ = _public_setup(
            tmp_path, monkeypatch, case, ids, no_vh=("x2",) if case == "t_exhausted" else ())
        later = _keep_received(root, order) if case == "t_exhausted" else _keep_received(root, order[:2])
        assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
        if case == "t_systematic":
            _append_lines(root / x_download.FAIL_LOG_NAME, *[
                {"status": "failed", "scene": s, "split": "public", "kind": "sha1_mismatch", "started_utc": t,
                 "rule_attempt": True, "transfer_failure": False}
                for s in order[2:5] for t in (sha, "2026-12-09T11:00:00Z")])
        elif case in ("cut_below_min", "after_cut"):
            _append_lines(root / x_download.FAIL_LOG_NAME, _disk_record(order[2], 3))
        if case == "after_cut":  # the cut scene is streamed and checked anyway
            _append_lines(root / x_download.LOG_NAME, later[order[2]])
            assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
        complete = lambda st: x_g0x.complete_t(order, st, root, gate=xroot.synthetic_gate(root))  # noqa: E731
        want = {"t_exhausted": "exhausted", "t_systematic": "three consecutive", "cut_below_min": "fewer than 3",
                "after_cut": "resolved later", "t_open": "T is not complete"}[case]
    capsys.readouterr()
    calls = _label_spy(monkeypatch, log)
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    with pytest.raises(x_g0x.Refused, match=want) as e:
        complete(st)
    is_open = case.endswith("_open")
    assert isinstance(e.value, x_g0x.RuleStop) is not is_open
    rc = x_g0x.main(labels_argv)
    err = capsys.readouterr().err
    assert want in err and "nothing is read" in err and calls == [], (case, err)
    if is_open:
        assert rc == x_g0x.EXIT_REFUSED and "refused" in err and "stop and ask the author" not in err
    else:
        assert rc == x_g0x.EXIT_STOP == 4 and "x_g0x: STOP:" in err and "stop and ask the author" in err


@pytest.mark.parametrize("bad", ["absent", "ambig"])
def test_r2_1_a_scene_without_a_folder_or_in_both_layouts_holds_the_run(tmp_path, monkeypatch, capsys, bad):
    """Author decision R2 (1): a received scene without a scene folder, or with its rasters in both extraction
    layouts (AmbiguousLayout), gets a G0-X record without a result line (line None, no results, the reason
    under "hold"), written to the default G0-X log; it then holds the run like any other stop: a plain rerun
    and --scenes with another scene exit 4 and check nothing (before, the plain rerun checked the scene
    again and --scenes with another scene checked that one), and a labels run exits 4 without reading the
    label file. A passing re-check with --scenes releases the hold, and the rest is checked."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["w1", bad, "w3"], monkeypatch)
    for i, s in enumerate(order):
        if s == bad:
            if bad == "ambig":
                xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=330 + i, wedge_cols=60, nested=True)
                shutil.copyfile(root / "validation" / s / s / "VV_dB.tif", root / "validation" / s / "VV_dB.tif")
        else:
            xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=330 + i, wedge_cols=60)
    first, third = [s for s in order if s != bad][0], [s for s in order if s != bad][-1]
    log, trash = tmp_path / "logs" / "r21.json", tmp_path / "trash"
    argv = ["scenes", "--split", "validation", "--root", str(root), "--log", str(log), "--trash-dir", str(trash)]
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, log)
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    pos = order.index(bad)
    assert checked == order[:pos + 1]
    reason = "no scene folder" if bad == "absent" else "both extraction layouts"
    for p in (x_g0x.default_log("validation"), log):  # the default log holds it; --log is a copy of it
        rec = json.loads(p.read_text())["g0x"]["scenes"][bad]
        assert rec["line"] is None and rec["results"] == [] and rec["hold"] == reason and rec["split"] == "validation"
    lines = _lines_and_records(root, log)[0]
    assert bad not in lines
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert st[bad].outcome() == "received"  # the downloader keeps it as received: no line
    assert x_g0x.held_in_order(st, order, x_g0x.default_log("validation"), "validation") == [bad]
    n_checked = len(checked)
    others = [s for s in order if s != bad]
    for extra in ([], ["--scenes", others[-1]], ["--scenes", bad, others[-1]]):
        assert x_g0x.main(argv + extra) == x_g0x.EXIT_STOP, extra
        out = capsys.readouterr().out
        assert "hold the run" in out and bad in out.split("hold the run")[1] and len(checked) == n_checked, extra
    assert x_g0x.main(["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"),
                       "--log", str(log)]) == x_g0x.EXIT_STOP
    assert "the label file is not read" in capsys.readouterr().out and calls == []
    # the cause persists: --scenes with the held scene checks it again, and it stops again
    assert x_g0x.main(argv + ["--scenes", bad]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    assert checked[-1] == bad and json.loads(x_g0x.default_log("validation").read_text())["g0x"]["scenes"][bad][
        "line"] is None
    # the author resolves it (the scene folder written, or the duplicate layout removed): the re-check passes
    if bad == "absent":
        xs.write_scene(root, "validation", bad, H=H, W=W, land_cols=60, seed=330 + pos, wedge_cols=60)
    else:
        (root / "validation" / bad / "VV_dB.tif").unlink()
    assert x_g0x.main(argv + ["--scenes", bad]) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert x_g0x.main(argv) in (x_g0x.EXIT_OK,)
    capsys.readouterr()
    lines, _ = _lines_and_records(root, log)
    assert set(lines) == set(order) and lines[bad]["passed"] and first in lines and third in lines
    assert x_g0x.held_in_order(x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root)),
                               order, x_g0x.default_log("validation"), "validation") == []


def test_r2_2_a_hold_written_under_one_log_holds_a_run_with_another(tmp_path, monkeypatch, capsys):
    """Author decision R2 (2): the hold is read from the default G0-X log of the split whatever --log says, and
    every record that can hold the run reaches the default log. A run with --log L1 records a C-X1 header stop
    without a line; runs with --log L2, with no --log, and a labels run with --log L3 all see the hold (exit
    4, nothing checked, the label file not read); before, a run with another --log did not see it and
    checked the scene again or checked another one. L1 is a whole-file copy of the default log and its
    summary, written at the end of the run, also after a stop."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["g1", "g2", "g3"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=340 + i, wedge_cols=60)
    broken, third = order[1], order[2]
    _broken_header(root, "validation", broken)
    trash = tmp_path / "trash"
    base = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]
    l1, l2, l3 = (tmp_path / "elsewhere" / f"L{i}.json" for i in (1, 2, 3))
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, l3)
    assert x_g0x.main(base + ["--log", str(l1)]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    assert checked == order[:2]
    default = x_g0x.default_log("validation")
    assert json.loads(default.read_text())["g0x"]["scenes"][broken]["line"] is None
    assert l1.read_bytes() == default.read_bytes()
    assert x_g0x.summary_path(l1).read_bytes() == x_g0x.summary_path(default).read_bytes()
    for extra in (["--log", str(l2)], [], ["--log", str(l2), "--scenes", third]):
        assert x_g0x.main(base + extra) == x_g0x.EXIT_STOP, extra
        out = capsys.readouterr().out
        assert "hold the run" in out and broken in out.split("hold the run")[1] and checked == order[:2], extra
    assert x_g0x.main(["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"),
                       "--log", str(l3)]) == x_g0x.EXIT_STOP
    assert "the label file is not read" in capsys.readouterr().out and calls == []
    assert third not in _lines_and_records(root, default)[1]
    # the default log named as --log is the same file: no copy (and nothing else is written)
    assert x_g0x._copy_target(default, default) is None and x_g0x._copy_target(None, default) is None
    assert x_g0x._copy_target(l2, default) == l2


def test_r2_2_the_default_g0x_log_is_temporary_while_tests_run(tmp_path_factory, monkeypatch, capsys):
    """Author decision R2 (2) and the test rail: tests/conftest.py points the default G0-X logs (where the holds
    are read from) to a fresh temporary folder for every test, so the suite never reads or writes the
    project's logs folder. This test fails if that redirection is lost: with the default root put back on
    the project, every G0-X log access is refused before any file-system call (x_holds.guard_log), and the
    command line exits 2. The log names are those of rule section 12."""
    base = os.path.realpath(tmp_path_factory.getbasetemp())
    for split in rule_v3.SPLITS:
        p = x_g0x.default_log(split)
        assert os.path.realpath(p).startswith(base + os.sep) and p == x_holds.default_log(split)
        assert not os.path.normpath(os.path.abspath(p)).casefold().startswith(
            os.path.normpath(str(x_holds.REAL_LOG_DIR)).casefold())
    assert dict(x_holds.G0X_LOG_REL) == {rule_v3.D_SPLIT: rule_v3.G0X_LOG["D"], rule_v3.T_SPLIT: rule_v3.G0X_LOG["T"]}
    assert x_holds.REAL_LOG_DIR == x_holds.PROJECT / "logs" and x_holds.TEST_ENV in os.environ
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", x_holds.PROJECT)  # what would happen without the fixture
    real = x_g0x.default_log("validation")
    assert real == x_holds.PROJECT / rule_v3.G0X_LOG["D"]
    for call in (lambda: x_g0x.read_log(real), lambda: x_g0x.update_log(real, lambda sec: None),
                 lambda: x_g0x.write_summary(real, "t", []), lambda: x_holds.read_g0x_log(real),
                 lambda: x_holds.guard_log(str(real).upper()), lambda: x_holds.guard_log(x_holds.REAL_LOG_DIR),
                 lambda: x_holds.guard_log(x_holds.REAL_LOG_DIR / "sub" / ".." / "x.json"),
                 lambda: x_holds.validation_held({}, ["v1"]),
                 lambda: x_g0x.copy_log(tmp_path_factory.mktemp("src") / "a.json", real)):
        with pytest.raises(x_holds.RealLogRefused):
            call()
    for argv in (["lists"], ["scenes", "--split", "public", "--root", str(tmp_path_factory.mktemp("r"))]):
        assert x_g0x.main(argv) == x_g0x.EXIT_REFUSED
        assert "logs folder" in capsys.readouterr().err


@pytest.mark.parametrize("split", ["validation", "public"])
def test_r2_3_extractor_refused_works_while_another_scene_holds_a_stop(tmp_path, monkeypatch, capsys, split):
    """Author decision R2 (3): the extractor-refused record (item 3 failed, the next position replaces the
    scene) is not held: it is written while another scene of the split holds a stop (and, for the public
    split, while a validation scene holds one too), and the holds stay in force."""
    root = tmp_path / "root"
    vorder, porder = _two_split_setup(root, ["vh", "vx"], ["ph", "px"], monkeypatch)
    gate = xroot.synthetic_gate(root)
    for split_, sid, seed in (("validation", "vh", 350), ("public", "ph", 351)):
        xs.write_scene(root, split_, sid, H=H, W=W, land_cols=60, seed=seed, wedge_cols=60, bathy_epsg=32767)
        code, _ = x_g0x.run_scenes(root, split_, [sid], gate=gate, log_path=x_g0x.default_log(split_),
                                   trash_dir=tmp_path / "trash")
        assert code == x_g0x.EXIT_STOP  # the item 7 stop: a line with stop = true
    # the other scene of each split: its archive was refused by the extractor (not received)
    lines = (root / x_download.LOG_NAME).read_text().splitlines()
    (root / x_download.LOG_NAME).write_text("".join(ln + "\n" for ln in lines if '"vx"' not in ln and '"px"' not in ln))
    _append_lines(root / x_download.FAIL_LOG_NAME, *[
        {"status": "failed", "scene": s, "split": sp, "kind": "archive_refused", "started_utc": "2026-12-08T10:00:00Z"}
        for s, sp in (("vx", "validation"), ("px", "public"))])
    sid = "vx" if split == "validation" else "px"
    held = "vh" if split == "validation" else "ph"
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    order = vorder if split == "validation" else porder
    assert x_g0x.held_in_order(st, x_g0x.received_in_order(st, order), x_g0x.default_log(split), split) == [held]
    assert x_holds.validation_held(st, vorder, read=x_g0x.read_log) == ["vh"]
    log = tmp_path / "logs" / "r23.json"
    assert x_g0x.main(["extractor-refused", "--split", split, "--scene", sid, "--extractor-checked", "--root", str(root),
                       "--log", str(log)]) == x_g0x.EXIT_OK
    assert "item 3 failed (extractor refusal)" in capsys.readouterr().out
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=gate)
    assert st[sid].outcome() == "failed_g0x"
    assert json.loads(x_g0x.default_log(split).read_text())["g0x"]["scenes"][sid]["line"]["failed_items"] == [3]
    # the holds stay: a scenes run of the split exits 4 and checks nothing
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(["scenes", "--split", split, "--root", str(root), "--log", str(log), "--trash-dir",
                       str(tmp_path / "trash")]) == x_g0x.EXIT_STOP
    assert "vh" in capsys.readouterr().out and checked == []


@pytest.mark.parametrize("how", ["stop_line", "unlined_record"])
def test_r3_v_a_held_validation_stop_blocks_the_public_g0x_steps(tmp_path, monkeypatch, capsys, how):
    """Author decision R3 (v) (rule section 1: "phase 2 (T) starts only after that"): while a received validation
    scene holds a G0-X stop (a line with stop = true, or a record without a line in the default validation
    log), scenes --split public (with or without --scenes) and labels --split public exit 4 and name the held
    validation scene: no public scene is checked and the public label file is not read (before, both ran).
    Once the validation scene is checked again and passes, the public scenes are checked."""
    root = tmp_path / "root"
    vorder, porder = _two_split_setup(root, ["v1"], ["p1", "p2"], monkeypatch)
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=360, wedge_cols=60,
                   bathy_epsg=32767 if how == "stop_line" else None)
    if how == "unlined_record":
        _broken_header(root, "validation", "v1")
    for i, s in enumerate(porder):
        xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=361 + i, wedge_cols=60)
    trash = tmp_path / "trash"
    vargv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]
    assert x_g0x.main(vargv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    log = tmp_path / "logs" / "r3v.json"
    pargv = ["scenes", "--split", "public", "--root", str(root), "--log", str(log), "--trash-dir", str(trash)]
    largv = ["labels", "--split", "public", "--root", str(root), "--labels", str(root / "public.csv"), "--log", str(log)]
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, log)
    for argv, what in ((pargv, "every public G0-X scene check"), (pargv + ["--scenes", porder[0]],
                                                                  "every public G0-X scene check"),
                       (largv, "the public label file")):
        assert x_g0x.main(argv) == x_g0x.EXIT_STOP, argv
        out = capsys.readouterr().out
        assert "hold a G0-X stop" in out and "v1" in out and what in out and "phase 2 starts only after phase 1" in out
        assert "nothing is checked or read" in out and "x_g0x.py scenes --split validation --scenes" in out
    assert checked == [] and calls == []
    assert not x_g0x.default_log("public").exists() and not log.exists()
    assert all(ln["split"] == "validation" for ln in x_g0x.result_lines(root, gate=xroot.synthetic_gate(root)))
    # the author resolves the stop; the validation scene is checked again and passes: phase 2 goes on
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=360, wedge_cols=60)
    assert x_g0x.main(vargv + ["--scenes", "v1"]) == x_g0x.EXIT_OK
    assert x_g0x.main(pargv) == x_g0x.EXIT_OK
    assert checked == ["v1", *porder]


# ------------------------------------------------------------------ fixes of the round-3 reviews (8 Dec 2026)


def _default_log_bytes():
    """The bytes of every default G0-X log and summary that exists (the files a --log copy must never replace)."""
    out = {}
    for split in rule_v3.SPLITS:
        for p in (x_g0x.default_log(split), x_g0x.summary_path(x_g0x.default_log(split))):
            if p.exists():
                out[p] = p.read_bytes()
    return out


@pytest.mark.parametrize("case", ["other_split_log", "other_split_log_case", "lists_public_log", "hash_other_log",
                                  "own_summary", "other_summary", "summary_collides"])
def test_r2_2_a_log_naming_a_default_log_or_summary_is_refused_and_left_unchanged(tmp_path, monkeypatch, capsys,
                                                                                    case):
    """Review F1 of round 3 (author decision R2 (2)): the --log copy replaces its target whole, so a --log that
    names the G0-X log or summary of either split (or whose summary file would be one) is refused with exit 2
    before anything is read or written, and every default log and summary stays byte-identical. Before the fix,
    --log naming the validation log in a public run replaced it with the public log: the validation hold was
    erased and the next public scenes run checked a new scene."""
    root = tmp_path / "root"
    vorder, porder = _two_split_setup(root, ["v1"], ["p1", "p2"], monkeypatch)
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=380, wedge_cols=60)
    for i, s in enumerate(porder):
        xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=381 + i, wedge_cols=60)
    trash = tmp_path / "trash"
    vargv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]
    pargv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(trash)]
    assert x_g0x.main(vargv) == x_g0x.EXIT_OK
    assert x_g0x.main(pargv + ["--scenes", porder[0]]) == x_g0x.EXIT_OK
    _broken_header(root, "validation", "v1")  # the validation scene is checked again: a hold without a line
    assert x_g0x.main(vargv + ["--scenes", "v1"]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    vlog, plog = x_g0x.default_log("validation"), x_g0x.default_log("public")
    argv, target = {
        "other_split_log": (pargv, vlog),
        "other_split_log_case": (pargv, vlog.with_name(vlog.name.upper())),  # the same file on a case-insensitive volume
        "lists_public_log": (["lists"], plog),
        "hash_other_log": (["hash", "--split", "validation", "--kind", "label", "--root", str(root), "--file",
                            str(root / "validation.csv")], plog),
        "own_summary": (vargv, x_g0x.summary_path(vlog)),
        "other_summary": (vargv, x_g0x.summary_path(plog)),
        "summary_collides": (vargv, plog.with_suffix("")),  # its summary file is the public default summary
    }[case]
    before = _default_log_bytes()
    assert len(before) == 4
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv + ["--log", str(target)]) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "the copy would replace it whole" in err and "nothing is read or written" in err, err
    assert str(tmp_path) not in err  # file names only, no paths
    assert _default_log_bytes() == before and checked == []
    if case == "summary_collides":
        assert not target.exists()
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_holds.validation_held(st, vorder, read=x_g0x.read_log) == ["v1"]
    assert x_g0x.main(pargv) == x_g0x.EXIT_STOP and checked == []  # the hold still blocks phase 2
    assert "hold a G0-X stop" in capsys.readouterr().out
    # the run's own default log named as --log is no copy target: the run goes on as without --log
    assert x_g0x.main(vargv + ["--log", str(vlog)]) == x_g0x.EXIT_STOP
    assert "hold the run" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["read_only_text", "json_without_g0x", "folder", "foreign_summary"])
def test_r2_2_a_log_naming_another_file_is_refused_unless_an_earlier_copy_wrote_it(tmp_path, monkeypatch, capsys,
                                                                                    kind):
    """Review F1 of round 3: a --log (or its summary file) that exists but was not written by an earlier copy is
    refused (exit 2) and left as it was: a read-only file (a frozen file of the project, say), a JSON file
    without a "g0x" section, a folder, a summary file that is not a G0-X summary. Before the fix the copy replaced
    such a file whole (a read-only file became a writable JSON log). An earlier copy is accepted and replaced."""
    root = tmp_path / "root"
    _main_setup(root, ["k1"], monkeypatch)
    xs.write_scene(root, "validation", "k1", H=H, W=W, land_cols=60, seed=390, wedge_cols=60)
    argv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(tmp_path / "trash")]
    target = tmp_path / "elsewhere" / "copy.json"
    target.parent.mkdir()
    watched = target
    if kind == "read_only_text":
        target = tmp_path / "elsewhere" / "FROZEN.md"
        target.write_text("# a frozen text\n")
        os.chmod(target, 0o444)
        watched = target
    elif kind == "json_without_g0x":
        target.write_text(json.dumps({"draw": [1, 2, 3]}))
    elif kind == "folder":
        target.mkdir()
    else:
        watched = x_g0x.summary_path(target)
        watched.write_text("notes of the author\n")
    snap = None if kind == "folder" else (watched.read_bytes(), os.stat(watched).st_mode)
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv + ["--log", str(target)]) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "nothing is read or written" in err and checked == [] and not x_g0x.default_log("validation").exists()
    if kind == "folder":
        assert target.is_dir() and list(target.iterdir()) == []
    else:
        assert (watched.read_bytes(), os.stat(watched).st_mode) == snap
    # an earlier copy is accepted and replaced whole
    fresh = tmp_path / "elsewhere" / "fresh.json"
    assert x_g0x.main(argv + ["--log", str(fresh)]) == x_g0x.EXIT_OK
    assert x_g0x.main(argv + ["--log", str(fresh), "--scenes", "k1"]) == x_g0x.EXIT_OK
    capsys.readouterr()
    assert fresh.read_bytes() == x_g0x.default_log("validation").read_bytes()
    assert x_g0x.summary_path(fresh).read_bytes() == x_g0x.summary_path(x_g0x.default_log("validation")).read_bytes()


def test_r2_2_the_log_copy_is_written_after_a_rule_stop(tmp_path, monkeypatch, capsys):
    """Author decision R2 (2) (round-3 mutation review): a --log naming another file receives the copy of the
    default log at the end of the run also after a rule stop (here the labels run raises RuleStop: the validation
    order is exhausted before D_SIZE scenes pass)."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["q1", "q2", "q3"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=320 + i, wedge_cols=60,
                       with_vh=s != order[1])
    trash = tmp_path / "trash"
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]) == x_g0x.EXIT_OK
    capsys.readouterr()
    fresh = tmp_path / "elsewhere" / "after_stop.json"
    rc = x_g0x.main(["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv"),
                     "--log", str(fresh)])
    assert rc == x_g0x.EXIT_STOP and "x_g0x: STOP:" in capsys.readouterr().err
    assert fresh.read_bytes() == x_g0x.default_log("validation").read_bytes()


@pytest.mark.parametrize("text", ["{not json", "[]"])
def test_r2_2_a_default_log_that_cannot_be_read_is_refused(tmp_path, monkeypatch, capsys, text):
    """Review M3 of round 3: the holds are read from the default G0-X log, so a default log that is not valid
    JSON (it was an internal error, exit 3) or not a JSON object is refused (exit 2), never read as "no hold";
    nothing is checked and the file is left as it was."""
    root = tmp_path / "root"
    _main_setup(root, ["j1"], monkeypatch)
    xs.write_scene(root, "validation", "j1", H=H, W=W, land_cols=60, seed=395, wedge_cols=60)
    vlog = x_holds.guard_log(x_g0x.default_log("validation"))
    vlog.parent.mkdir(parents=True, exist_ok=True)
    vlog.write_text(text)
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir",
                       str(tmp_path / "trash")]) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "x_g0x: refused:" in err and ("not valid JSON" in err or "not a JSON object" in err), err
    assert checked == [] and vlog.read_text() == text


@pytest.mark.parametrize("split", ["validation", "public"])
def test_r1_a_walk_the_rule_stops_is_reported_before_the_vv_only_refusal(tmp_path, monkeypatch, capsys, split):
    """Review F3 of round 3 (author decision R1: every stop is reported first): a labels --vv-only run, without
    contingent C1 in force, whose D or T walk is one the rule stops (the order exhausted below its size, below
    T_MIN for T) exits 4 with the stop, not 2 for want of C1 (as the same run without --vv-only does)."""
    if split == "validation":
        monkeypatch.setattr(x_g0x, "D_SIZE", 3)
        root = tmp_path / "root"
        order, _ = _main_setup(root, ["q1", "q2", "q3"], monkeypatch)
        for i, s in enumerate(order):
            xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=320 + i, wedge_cols=60,
                           with_vh=s != order[1])
        scenes_argv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(tmp_path / "t")]
        labels_argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(root / "v.csv")]
        want = "the validation order is exhausted"
    else:
        monkeypatch.setattr(x_g0x, "T_SIZE", 3)
        monkeypatch.setattr(x_g0x, "T_MIN", 3)
        root, order, _log, scenes_argv, labels_argv, _ = _public_setup(tmp_path, monkeypatch, "vvx",
                                                                       ["x1", "x2", "x3"], no_vh=("x2",))
        want = "the public order is exhausted"
    assert x_g0x.main(scenes_argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    calls = _label_spy(monkeypatch, x_g0x.default_log(split))
    for extra in ([], ["--vv-only"]):
        assert x_g0x.main(labels_argv + extra) == x_g0x.EXIT_STOP, extra
        err = capsys.readouterr().err
        assert want in err and "stop and ask the author" in err and "contingent C1 only" not in err, (extra, err)
    assert calls == []


@pytest.mark.parametrize("cmd", ["scenes", "labels"])
def test_r1_b_a_held_validation_stop_is_reported_before_the_vv_only_refusal_on_public(tmp_path, monkeypatch, capsys,
                                                                                       cmd):
    """Author decisions R1 (b) and R3 (v) (round-3 mutation review): a held validation stop is a stop, so a public
    scenes or labels run with --vv-only (C1 not in force) exits 4 naming it, not 2 for want of C1."""
    root = tmp_path / "root"
    _two_split_setup(root, ["v1"], ["p1"], monkeypatch)
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=360, wedge_cols=60, bathy_epsg=32767)
    xs.write_scene(root, "public", "p1", H=H, W=W, land_cols=60, seed=361, wedge_cols=60)
    trash = tmp_path / "trash"
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]) == x_g0x.EXIT_STOP
    capsys.readouterr()
    argv = (["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(trash)] if cmd == "scenes" else
            ["labels", "--split", "public", "--root", str(root), "--labels", str(root / "public.csv")])
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv + ["--vv-only"]) == x_g0x.EXIT_STOP
    out, err = capsys.readouterr()
    assert "hold a G0-X stop" in out and "v1" in out and "contingent C1 only" not in err and checked == []


def test_r2_1_a_public_scene_without_a_folder_holds_the_public_run(tmp_path, monkeypatch, capsys):
    """Author decision R2 (1) on the public split (round-3 mutation review): a received public scene without a
    folder gets a record without a line in the default public log, and holds the public run."""
    root = tmp_path / "root"
    _vorder, porder = _two_split_setup(root, ["v1"], ["p1", "p2"], monkeypatch)
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=370, wedge_cols=60)
    trash = tmp_path / "trash"
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]) == x_g0x.EXIT_OK
    first, second = porder
    xs.write_scene(root, "public", second, H=H, W=W, land_cols=60, seed=371, wedge_cols=60)  # first: no folder
    pargv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(trash)]
    assert x_g0x.main(pargv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    rec = json.loads(x_g0x.default_log("public").read_text())["g0x"]["scenes"][first]
    assert rec["line"] is None and rec["hold"] == "no scene folder" and rec["split"] == "public"
    assert "--restream" in rec["note"] and "Trash" in rec["note"]
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(pargv + ["--scenes", second]) == x_g0x.EXIT_STOP
    assert "hold the run" in capsys.readouterr().out and checked == []


def test_s1_2_recheck_of_a_decided_scene_whose_folder_is_gone_is_refused(tmp_path, monkeypatch, capsys):
    """Author decision S1 (2) of 8 Dec 2026 (review F2 of round 3, resolved): a --scenes re-check of a decided scene
    (a G0-X result line exists) whose scene folder is gone (D's rasters removed after phase 1, or a scene in the
    Trash) is refused (exit 2) before anything is checked or written: no record without a line, no summary block,
    no result line, so neither the split nor phase 2 is held (before, the re-check wrote a "no scene folder" hold).
    The refusal names the remedy; --scenes naming one such scene among others is refused as a whole; with the
    folder back, the re-check runs."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["a1", "a2"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=10 + i, wedge_cols=60)
    argv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(tmp_path / "trash")]
    assert x_g0x.main(argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    vlog = x_g0x.default_log("validation")
    watched = (vlog, x_g0x.summary_path(vlog), root / xg0x.G0X_LOG_NAME)
    snap = [q.read_bytes() for q in watched]
    checked = _check_spy(monkeypatch)
    (root / "validation" / order[0]).rename(tmp_path / "moved_first")  # one decided scene's folder is gone
    for extra in (["--scenes", order[0]], ["--scenes", *order]):
        assert x_g0x.main(argv + extra) == x_g0x.EXIT_REFUSED, extra
        err = capsys.readouterr().err
        assert "refused" in err and "S1 (2)" in err and order[0] in err and "folder" in err, err
        assert "--restream" in err and "Trash" in err and "nothing is checked or written" in err
        assert str(tmp_path) not in err
    (root / "validation").rename(tmp_path / "moved_D")  # D's rasters removed after phase 1
    assert x_g0x.main(argv + ["--scenes", order[1]]) == x_g0x.EXIT_REFUSED
    capsys.readouterr()
    assert [q.read_bytes() for q in watched] == snap and checked == []
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_holds.validation_held(st, order, read=x_g0x.read_log) == []
    (tmp_path / "moved_D").rename(root / "validation")  # the folders are back: the re-check runs and passes
    (tmp_path / "moved_first").rename(root / "validation" / order[0])
    assert x_g0x.main(argv + ["--scenes", order[0]]) == x_g0x.EXIT_OK
    assert checked == [order[0]]


def test_s1_2_a_held_decided_scene_whose_folder_is_gone_is_not_rewritten(tmp_path, monkeypatch, capsys):
    """DEC11 decision 8 (S1 (2), a held scene): a scene held by a decided stop line (here the item 7 stop of an
    undecided bathymetry CRS) whose folder is gone, re-checked with --scenes, is refused without writing: exit 4,
    the held stop reported first (R1), naming the hold and the remedy; its detailed record is not replaced by an
    empty "no scene folder" record and nothing is checked. With the folder back, it is checked again."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["h1", "h2"], monkeypatch)
    for i, s in enumerate(order):
        xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=20 + i, wedge_cols=60,
                       bathy_epsg=32767 if s == order[0] else None)
    argv = ["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(tmp_path / "trash")]
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    capsys.readouterr()
    vlog = x_g0x.default_log("validation")
    before = json.loads(vlog.read_text())["g0x"]["scenes"][order[0]]
    assert before["line"]["stop"] is True and any(r["item"] == 7 for r in before["results"])
    watched = (vlog, x_g0x.summary_path(vlog), root / xg0x.G0X_LOG_NAME)
    snap = [q.read_bytes() for q in watched]
    (root / "validation" / order[0]).rename(tmp_path / "moved_held")
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv + ["--scenes", order[0]]) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "hold the run" in out and order[0] in out and "S1 (2)" in out and "--restream" in out and "Trash" in out
    assert "nothing is checked or written" in out
    assert checked == [] and [q.read_bytes() for q in watched] == snap
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_g0x.held_in_order(st, order, vlog, "validation") == [order[0]]
    (tmp_path / "moved_held").rename(root / "validation" / order[0])
    assert x_g0x.main(argv + ["--scenes", order[0]]) == x_g0x.EXIT_STOP  # checked again: the CRS still stops
    assert checked == [order[0]]


def test_r2_1_a_file_that_vanishes_during_the_check_is_no_missing_folder(tmp_path, monkeypatch, capsys):
    """Review F4 of round 3: only xview3.locate_scene's "scene folder not found" is the R2 (1) hold. A file that
    vanishes later during the check (here owiMask.tif) is an internal error (exit 3): no record called "no scene
    folder" and no absolute path in the G0-X log; the scene keeps no line, so a later run checks it again."""
    root = tmp_path / "root"
    _main_setup(root, ["f1"], monkeypatch)
    xs.write_scene(root, "validation", "f1", H=H, W=W, land_cols=60, seed=1, wedge_cols=60)

    def vanished(*a, **k):
        raise FileNotFoundError(2, "No such file or directory", str(root / "validation" / "f1" / "owiMask.tif"))

    monkeypatch.setattr(xview3, "owi_value_counts", vanished)
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir",
                       str(tmp_path / "trash")]) == x_g0x.EXIT_INTERNAL
    assert "internal error (FileNotFoundError" in capsys.readouterr().err
    vlog = x_g0x.default_log("validation")
    recs = json.loads(vlog.read_text())["g0x"].get("scenes", {}) if vlog.exists() else {}
    assert "f1" not in recs and not (root / xg0x.G0X_LOG_NAME).exists()
    assert str(root) not in (vlog.read_text() if vlog.exists() else "")


# ------------------------------------------------------------------ code round R3 (author decisions S1 and D1, DEC11)


def test_s1_9_item9_first_mismatch_exits_1_second_exits_4(tmp_path, monkeypatch, capsys):
    """Author decision S1 (9): G0-X item 9 (rule section 12: a SHA-1 mismatch means download the file once more; a
    second mismatch stops) exits 1 (EXIT_REDOWNLOAD) for a first mismatch, 4 for a second, 0 for a match, both
    through run_hash and the command line."""
    assert x_g0x.EXIT_REDOWNLOAD == 1 and x_g0x.EXIT_STOP == 4
    root = tmp_path / "root"
    root.mkdir()
    f = root / "public.csv"
    f.write_bytes(b"x,y\n1,2\n")
    gate = xroot.synthetic_gate(root, purpose="hash")
    log = tmp_path / "x_phase2_checks.json"
    code, text = x_g0x.run_hash(f, "label", "public", gate=gate, log_path=log)
    assert code == x_g0x.EXIT_REDOWNLOAD and "download the file once more" in text
    code, text = x_g0x.run_hash(f, "label", "public", gate=gate, log_path=log)
    assert code == x_g0x.EXIT_STOP and "STOP" in text
    assert [r["consequence"] for r in json.loads(log.read_text())["g0x"]["files"]["label/public"]] == ["redownload",
                                                                                                         "stop"]
    monkeypatch.setattr(xroot, "open_gate", lambda r=None, *, purpose="read", report=None:
                        xroot.synthetic_gate(r, purpose=purpose))
    r2 = tmp_path / "r2"
    r2.mkdir()
    f2 = r2 / "validation.csv"
    f2.write_bytes(b"a,b\n3,4\n")
    argv = ["hash", "--split", "validation", "--kind", "label", "--root", str(r2), "--file", str(f2)]
    assert x_g0x.main(argv) == 1
    assert "download the file once more" in capsys.readouterr().out
    assert x_g0x.main(argv) == 4
    monkeypatch.setattr(xg0x, "expected_sha1", lambda kind, split: hashlib.sha1(f2.read_bytes()).hexdigest())
    assert x_g0x.main(argv) == 0


def _labels_world(tmp_path, monkeypatch):
    """A root with a passing validation scene (checked) and two public scenes (not checked)."""
    root = tmp_path / "root"
    vorder, porder = _two_split_setup(root, ["v1"], ["p1", "p2"], monkeypatch)
    xs.write_scene(root, "validation", "v1", H=H, W=W, land_cols=60, seed=360, wedge_cols=60)
    for i, s in enumerate(porder):
        xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=361 + i, wedge_cols=60)
    trash = tmp_path / "trash"
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(trash)]) == x_g0x.EXIT_OK
    pargv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(trash)]
    largv = ["labels", "--split", "public", "--root", str(root), "--labels", str(root / "public.csv")]
    return root, porder, pargv, largv


_PASSING_LABEL_RESULTS = (xg0x.G0XResult(10, True, "none", {}), xg0x.G0XResult(11, None, "log", {}),
                          xg0x.G0XResult(12, True, "none", {"ok": True}, check="label_join"),
                          xg0x.G0XResult(12, None, "log", {}), xg0x.G0XResult(13, True, "none", {"ok": True}),
                          xg0x.G0XResult(14, None, "log", {}))
_STOPPING_LABEL_RESULTS = {
    "item10": (xg0x.G0XResult(10, False, "stop", {"error": "a value outside its range"}), "item 10"),
    "label_join": (xg0x.G0XResult(12, False, "stop", {"ok": False}, check="label_join"), "item 12 (label_join)"),
    "item13": (xg0x.G0XResult(13, False, "stop", {"ok": False}), "item 13"),
    "s_vh_mismatch": (xg0x.G0XResult(8, False, "stop", {"reason": "s_VH recomputed from the item-8 counts differs "
                                                                  "from the record logged before"},
                                     check=x_g0x.S_VH_KEY), "item 8 (c2x_s_vh)")}


def _put_validation_labels(value) -> None:
    x_g0x.update_log(x_g0x.default_log("validation"),
                     lambda sec: sec.setdefault("labels", {}).__setitem__("validation", value))


def _labels_rec(results) -> dict:
    return {"checked_utc": "2026-12-10T12:00:00Z", "accepted": ["v1"], "label_file": "validation.csv",
            "results": [r.to_dict() for r in results]}


@pytest.mark.parametrize("case", list(_STOPPING_LABEL_RESULTS))
def test_s1_5_a_stopping_validation_labels_record_holds_the_public_g0x_steps(tmp_path, monkeypatch, capsys, case):
    """Author decision S1 (5) (rule section 0.2; section 1: phase 2 starts only after phase 1): a validation labels
    record with a stopping result (item 10, the item-12 join, item 13, the s_VH mismatch of item 8) holds the
    public G0-X steps like a held validation scene: scenes --split public (with or without --scenes) and labels
    --split public exit 4 naming the record and the item; no public scene is checked, the public label file is
    not read and no public log is written. Once the labels record passes, the public scenes are checked."""
    root, porder, pargv, largv = _labels_world(tmp_path, monkeypatch)
    capsys.readouterr()
    stop, item = _STOPPING_LABEL_RESULTS[case]
    _put_validation_labels(_labels_rec([r for r in _PASSING_LABEL_RESULTS if (r.item, r.check) != (stop.item, stop.check)]
                                       + [stop]))
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, x_g0x.default_log("public"))
    for argv, what in ((pargv, "every public G0-X scene check"), (pargv + ["--scenes", porder[0]],
                                                                  "every public G0-X scene check"),
                       (largv, "the public label file")):
        assert x_g0x.main(argv) == x_g0x.EXIT_STOP, argv
        out = capsys.readouterr().out
        assert "labels record of the validation split" in out and item in out and what in out, out
        assert "phase 2 starts only after phase 1" in out and "nothing is checked or read" in out and "S1 (5)" in out
    assert checked == [] and calls == [] and not x_g0x.default_log("public").exists()
    _put_validation_labels(_labels_rec(_PASSING_LABEL_RESULTS))
    assert x_g0x.main(pargv) == x_g0x.EXIT_OK
    assert checked == porder


@pytest.mark.parametrize("bad", ["not_object", "results_not_list", "entry_not_object"])
def test_s1_5_an_unreadable_validation_labels_record_refuses_the_public_g0x_steps(tmp_path, monkeypatch, capsys,
                                                                                  bad):
    """S1 (5) with S1 (6): a validation labels record not in the expected form is never read as "no stop": the
    public scenes and labels runs are refused (exit 2) and nothing is checked or read."""
    root, porder, pargv, largv = _labels_world(tmp_path, monkeypatch)
    capsys.readouterr()
    _put_validation_labels({"not_object": [], "results_not_list": {"results": {}},
                            "entry_not_object": {"results": ["x"]}}[bad])
    checked = _check_spy(monkeypatch)
    calls = _label_spy(monkeypatch, x_g0x.default_log("public"))
    for argv in (pargv, largv):
        assert x_g0x.main(argv) == x_g0x.EXIT_REFUSED, argv
        err = capsys.readouterr().err
        assert "refused" in err and "labels record" in err, err
    assert checked == [] and calls == []


def test_s1_5_an_s_vh_mismatch_writes_a_stopping_validation_labels_record(tmp_path, monkeypatch):
    """DEC11 decision 7 (S1 (5)): when s_VH recomputed from the item-8 counts differs from the record logged
    before, run_labels writes the validation labels record with one stopping result (item 8, check c2x_s_vh,
    the recomputed against the logged values) and keeps the replaced record under "previous"; the label file
    is not read and the s_VH record is left as it was. x_holds then reads the stop (phase 2 is held)."""
    monkeypatch.setattr(x_g0x, "D_SIZE", 3)
    ids = ["d1", "d2", "d3"]
    root = tmp_path / "root"
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=30 + i, wedge_cols=60)
              for i, s in enumerate(ids)}
    csv = xs.write_label_csv(root / "validation.csv", *[xs.label_rows(scenes[s], [150], [250], confidence=["HIGH"])
                                                         for s in ids])
    gate = xroot.synthetic_gate(root)
    log = x_g0x.default_log("validation")
    calls = _label_spy(monkeypatch, log)
    assert x_g0x.run_scenes(root, "validation", ids, gate=gate, log_path=log, trash_dir=tmp_path / "trash")[0] == 0
    code, text = x_g0x.run_labels(root, "validation", csv, ids, ids, gate=gate, log_path=log)
    assert code == x_g0x.EXIT_OK and len(calls) == 1, text
    passing = json.loads(log.read_text())["g0x"]["labels"]["validation"]
    assert x_holds.validation_labels_stops(read=x_g0x.read_log) == []
    x_g0x.update_log(log, lambda sec: sec[x_g0x.S_VH_KEY].__setitem__("n_45", sec[x_g0x.S_VH_KEY]["n_45"] + 1))
    logged = json.loads(log.read_text())["g0x"][x_g0x.S_VH_KEY]
    code, text = x_g0x.run_labels(root, "validation", csv, ids, ids, gate=gate, log_path=log)
    assert code == x_g0x.EXIT_STOP and "differs from the record logged before" in text and len(calls) == 1
    data = json.loads(log.read_text())["g0x"]
    rec = data["labels"]["validation"]
    assert data[x_g0x.S_VH_KEY] == logged and rec["accepted"] == ids and rec["label_file"] == "validation.csv"
    assert len(rec["results"]) == 1
    r = rec["results"][0]
    assert (r["item"], r["check"], r["passed"], r["consequence"]) == (8, x_g0x.S_VH_KEY, False, "stop")
    got, was = r["details"]["recomputed"], r["details"]["logged"]
    assert set(got) == set(was) == {"n_45", "n_valid", "s_VH", "scenes"} and got["scenes"] == was["scenes"] == ids
    assert was["n_45"] == logged["n_45"] and got["n_45"] == logged["n_45"] - 1 and got["n_valid"] == was["n_valid"]
    assert rec["previous"] == passing
    stops = x_holds.validation_labels_stops(read=x_g0x.read_log)
    assert [(s["item"], s["check"]) for s in stops] == [(8, x_g0x.S_VH_KEY)] and "differs" in stops[0]["reason"]
    code, _ = x_g0x.run_labels(root, "validation", csv, ids, ids, gate=gate, log_path=log)
    rec2 = json.loads(log.read_text())["g0x"]["labels"]["validation"]
    assert code == x_g0x.EXIT_STOP and len(calls) == 1
    assert rec2["previous"] == {k: v for k, v in rec.items() if k != "previous"}  # one level, no chain


def test_s1_5_labels_stop_reader_units_and_stop_consequences(tmp_path):
    """S1 (5): x_holds reads the stopping results of the validation labels record ("g0x" / "labels" /
    "validation" of the default validation G0-X log): consequences stop and C-X1 (x_holds.STOP_CONSEQUENCES,
    equal to xg0x.STOP_CONSEQUENCES), never the log-only results (items 11, 12 label errors, 14) or a passing
    check, never the public record; a record not in the expected form is a HoldLogError (a refusal);
    phase_two_hold reports a held validation scene first, then the labels stop."""
    from types import SimpleNamespace
    assert x_holds.STOP_CONSEQUENCES == xg0x.STOP_CONSEQUENCES
    assert x_holds.validation_labels_stops() == []  # no log
    log = x_holds.default_log("validation")
    log.parent.mkdir(parents=True, exist_ok=True)

    def put(g0x_section):
        log.write_text(json.dumps({"g0x": g0x_section}))

    put({"scenes": {}})
    assert x_holds.validation_labels_stops() == []  # no labels record
    put({"labels": {"validation": _labels_rec(_PASSING_LABEL_RESULTS)}})
    assert x_holds.validation_labels_stops() == []
    put({"labels": {"public": _labels_rec([_STOPPING_LABEL_RESULTS["item13"][0]])}})
    assert x_holds.validation_labels_stops() == []
    for case, (stop, item) in _STOPPING_LABEL_RESULTS.items():
        put({"labels": {"validation": _labels_rec(list(_PASSING_LABEL_RESULTS[:2]) + [stop])}})
        got = x_holds.validation_labels_stops()
        assert [(g["item"], g["check"]) for g in got] == [(stop.item, stop.check)], case
        assert isinstance(got[0]["reason"], str)
        text = x_holds.validation_labels_stop_text(got, "phase-2 streaming (--set T)")
        assert item in text and "S1 (5)" in text and "stop and ask the author" in text and text.isascii()
        assert "phase-2 streaming (--set T) waits" in text and "until the author has resolved the stop" in text
        # a labels run of this split exits 4 as long as the record stops (INTERFACES.md section 20.8, A3), so the
        # text sends nobody there
        assert "checked again" not in text and "x_g0x.py labels" not in text
    cx1 = xg0x.G0XResult(10, False, "C-X1", {"error": "reader"})
    put({"labels": {"validation": _labels_rec([cx1])}})
    assert [g["item"] for g in x_holds.validation_labels_stops()] == [10]
    for bad in ([], {"results": {}}, {"results": ["x"]}, {"results": [["item", 10]]}):
        put({"labels": {"validation": bad}})
        with pytest.raises(x_holds.HoldLogError):
            x_holds.validation_labels_stops()
    for bad_section in ([], {"labels": []}):
        put(bad_section)
        with pytest.raises(x_holds.HoldLogError):
            x_holds.validation_labels_stops()
    # phase_two_hold: the scene hold first, then the labels stop, else None
    put({"labels": {"validation": _labels_rec([_STOPPING_LABEL_RESULTS["item10"][0]])}})
    held = {"v1": SimpleNamespace(accepted={"scene": "v1"}, g0x={"scene": "v1", "stop": True})}
    free = {"v1": SimpleNamespace(accepted={"scene": "v1"}, g0x={"scene": "v1", "stop": False})}
    assert "hold a G0-X stop" in x_holds.phase_two_hold(held, ["v1"], "w")
    assert "labels record of the validation split" in x_holds.phase_two_hold(free, ["v1"], "w")
    put({"labels": {"validation": _labels_rec(_PASSING_LABEL_RESULTS)}})
    assert x_holds.phase_two_hold(free, ["v1"], "w") is None


@pytest.mark.parametrize("form", ["archive", "folder"])
def test_d1_a_public_scene_without_its_shoreline_member_stops(tmp_path, monkeypatch, capsys, form):
    """Point D1 of author decisions R1 (9 Dec 2026): a T scene whose <id>_shoreline.npy is missing from the public
    shoreline archive is a stop: item 7 stops (one result), the line has stop = true, the run halts there (exit 4)
    and the scene holds later runs. It was read as an empty contour list. R4a (INTERFACES.md section 20.10, B1 minor
    (iv), DEC22 item 13): the archive is bound to its item 9 record, and the extracted folder form is refused for
    the public split (exit 2, nothing checked or written); it was read like the archive before."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["s1", "s2"], monkeypatch, split="public")
    for i, s in enumerate(order):
        xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=40 + i, wedge_cols=60)
    first = order[0]
    if form == "archive":
        shore = xs.write_shoreline_archive(root / "shoreline_public.tar.gz", {order[1]: _contour(355)})
        gb.put_item9("public", "shoreline", shore)  # R4a: bound to its item 9 record
    else:
        shore = root / "shoreline_public"
        shore.mkdir()
        (shore / xview3.contour_file_name(order[1])).write_bytes(xs.contour_npy_bytes(_contour(355)))
    argv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(tmp_path / "trash"),
            "--shoreline", str(shore)]
    if form == "folder":  # R4a: the folder form is refused for the public split, before any scene is checked
        seen = _check_spy(monkeypatch)
        assert x_g0x.main(argv) == x_g0x.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "is a folder (refused for public)" in err and "DEC22 item 13" in err and seen == [], err
        assert not (root / xg0x.G0X_LOG_NAME).exists() and not x_g0x.default_log("public").exists()
        return
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert xview3.contour_file_name(first) in out and "D1" in out, out
    plog = x_g0x.default_log("public")
    lines, records = _lines_and_records(root, plog)
    assert list(lines) == [first]  # the run halts at the stop (author decision Q1)
    line = lines[first]
    assert line["stop"] is True and line["consequences"]["7"] == "stop" and line["failed_items"] == [7]
    r7 = [r for r in records[first]["results"] if r["item"] == 7]
    assert len(r7) == 1 and r7[0]["passed"] is False and r7[0]["consequence"] == "stop"
    assert xview3.contour_file_name(first) in r7[0]["details"]["reason"]
    st = x_g0x.scene_states(root, x_g0x._manifest(), gate=xroot.synthetic_gate(root))
    assert x_g0x.held_in_order(st, order, plog, "public") == [first]
    checked = _check_spy(monkeypatch)
    assert x_g0x.main(argv) == x_g0x.EXIT_STOP and "hold the run" in capsys.readouterr().out and checked == []


def test_d1_a_member_without_contours_and_failing_scenes_are_unaffected(tmp_path, monkeypatch, capsys):
    """Point D1, the controls: a T scene whose member is present with zero contours is checked as before (no D1
    stop); a T scene that fails item 3 has no item 7 result whatever its member (replaced, no stop); a
    validation scene without a member keeps the G0-X reading of an empty list (D1 is about T)."""
    root = tmp_path / "root"
    order, _ = _main_setup(root, ["e1", "e2"], monkeypatch, split="public")
    xs.write_scene(root, "public", order[0], H=H, W=W, land_cols=60, seed=50, wedge_cols=60)
    xs.write_scene(root, "public", order[1], H=H, W=W, land_cols=60, seed=51, wedge_cols=60, with_vh=False)
    shore = xs.write_shoreline_archive(root / "shore_public.tar.gz", {order[0]: []})
    gb.put_item9("public", "shoreline", shore)  # R4a: bound to its item 9 record
    argv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(tmp_path / "trash"),
            "--shoreline", str(shore)]
    assert x_g0x.main(argv) == x_g0x.EXIT_OK
    capsys.readouterr()
    lines, records = _lines_and_records(root, x_g0x.default_log("public"))
    r7 = [r for r in records[order[0]]["results"] if r["item"] == 7]
    assert len(r7) == 1 and r7[0]["consequence"] != "stop" and not lines[order[0]]["stop"]
    assert lines[order[1]]["failed_items"] == [3] and not lines[order[1]]["stop"]
    assert [r["item"] for r in records[order[1]]["results"] if r["item"] == 7] == []
    vroot = tmp_path / "vroot"
    vorder, _ = _main_setup(vroot, ["w1"], monkeypatch)
    xs.write_scene(vroot, "validation", vorder[0], H=H, W=W, land_cols=60, seed=50, wedge_cols=60)
    vshore = xs.write_shoreline_archive(vroot / "shore_validation.tar.gz", {"other": _contour(355)})
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(vroot), "--trash-dir", str(tmp_path / "t2"),
                       "--shoreline", str(vshore)]) == x_g0x.EXIT_OK
    vr7 = [r for r in _lines_and_records(vroot, x_g0x.default_log("validation"))[1][vorder[0]]["results"]
           if r["item"] == 7]
    assert vr7[0]["consequence"] == r7[0]["consequence"]  # the same reading as a member without contours
