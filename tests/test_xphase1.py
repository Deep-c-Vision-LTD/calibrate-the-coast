"""Pure helpers of the phase-1 driver (sarscreen.xphase1; code round R1 of xview3_dev/PHASE1_PLAN.md, P1-03).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 1 to 4, 12 G0-X items 7, 8 and 15 and G1, 14 C1, C-X3 and
15 caches) and the author answers A1, A2, A5, A6, A9, A10, A14, A15 and A16 of 8 Dec 2026.

Synthetic data only, built here at block resolution (16 px blocks of an 800 px cell grid) plus one small VV
plane for the label rows; caches are written with sarscreen.xrun into the temporary roots of tests/conftest.py.
No data root, no log under logs/, no cache under the project: every path is a pytest temporary folder.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

import _xsynth as xs
import x_cachelist as cl
from sarscreen import (calibrate, rule_v3, seamask, xcalibrate, xcfar, xg0x, xlabels, xmask, xphase1, xroot,
                       xrun, xview3)
from sarscreen.xtypes import BathyRaster, DOnlyUnitTable, SceneGeometry, ValidityGrid

GT = (455000.0, 10.0, 0.0, 4810000.0, 0.0, -10.0)
EPSG = 32633
GATE = "c" * 64
VARIANTS = ("V1", "V2", "V3")
OPEN, COASTAL = rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL


# ------------------------------------------------------------------ synthetic scenes (block resolution)


def _geom(sid="s1", H=1500, W=2300):
    """Unit 800: padded to 1600 x 2400, R = 2, C = 3, 100 x 150 blocks."""
    return SceneGeometry(sid, "validation", H, W, GT, EPSG)


def _valid_count(geom):
    rows = np.clip(geom.H - 16 * np.arange(geom.block_rows), 0, 16)
    cols = np.clip(geom.W - 16 * np.arange(geom.block_cols), 0, 16)
    vc = (rows[:, None] * cols[None, :]).astype(np.int32)
    vc[50:, 100:] = 0  # cell (2, 3) holds no block outside N: not a unit
    vc[:6, 140:144] = 100  # blocks of N with 1 to 127 valid pixels
    return vc


def _validity(geom):
    vc = _valid_count(geom)
    N = xview3.nodata_blocks(vc)
    return ValidityGrid(vc, N, xview3.unit_mask(N, geom), xview3.resampling_blocks(geom))


def _grey(geom, N, land_cols, seed, right=False):
    """Grey values with bright land in the first (or, with right, the last) land_cols block columns."""
    rng = np.random.default_rng(seed)
    A = 40.0 + rng.uniform(0.0, 2.0, (geom.block_rows, geom.block_cols))
    cols = slice(geom.block_cols - land_cols, None) if right else slice(0, land_cols)
    A[:, cols] = 200.0 + rng.uniform(0.0, 2.0, (geom.block_rows, land_cols))
    A[N] = 0.0
    return A


def _masks(geom, val, land=(30, 34, 30), right=False):
    idx = xmask.nearest_valid_index(val.N)
    return {v: xmask.land_mask_v4(_grey(geom, val.N, lc, seed, right), val.N, v, fill_index=idx,
                                  valid_count=val.valid_count)
            for v, lc, seed in zip(VARIANTS, land, (1, 2, 3))}


def _bmax(geom, N, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k in rule_v3.CFAR_STATISTICS:
        b = rng.normal(2.0, 1.5, (geom.block_rows, geom.block_cols)).astype(np.float32)
        b[N] = -np.inf
        out[k] = b
    return out


def _bathy(geom, *, land_px=500, epsg=EPSG, gt=True, small=False, sea_only=False):
    """500 m raster whose pixel-corner position is (1 + x / 50, 1 + y / 50) for VV position (x, y); land
    (5 m) west of VV x = land_px."""
    hb, wb = (geom.Hp // 50 + 3, geom.Wp // 50 + 3) if not small else (10, 10)
    vals = np.full((hb, wb), -40.0, np.float32)
    if not sea_only:
        vals[:, : 1 + land_px // 50] = 5.0
    g = (GT[0] - 500.0, 500.0, 0.0, GT[3] + 500.0, 0.0, -500.0) if gt else None
    return BathyRaster(vals, g, epsg, "area")


def _contours(col, H=1500):
    rows = np.arange(0, H, 25, dtype=np.float64)
    return [np.column_stack((rows, np.full(rows.shape, float(col))))]


def _value_counts(geom, val):
    band = {"dtype": "float16", "nodata_tag": -32768.0, "n_pixels": geom.H * geom.W, "n_nodata": 5,
            "n_nonfinite": 0, "n_below_clip": 3, "max_valid": 10.0, "min_valid": -60.0}
    n_valid = int(val.valid_count.sum())
    return {"vv": dict(band), "vh": dict(band), "n_pixels": geom.H * geom.W, "n_valid": n_valid, "n_floor": 0,
            "n_vh_le_45": 100, "n_near_floor": 0, "n_vv_only_floor": 0, "n_vh_only_floor": 0}


def _labels(geom, rows, cols, **kw):
    vv = np.zeros((geom.H, geom.W), np.float32)
    vv[800:, 1600:1700] = np.nan
    val = _validity(geom)
    df = xs.label_rows(geom, rows, cols, **kw)
    df["file_row"] = np.arange(len(df), dtype=np.int64)
    return xlabels.scene_labels(df, geom, vv, val.unit_mask)


SHIPS = ([100, 300, 900, 1200, 400, 500], [100, 1000, 1200, 300, 1100, 1150])
KINDS = {"aligned": dict(), "misaligned": dict(contour_col=1600), "missing": dict(bathy=None),
         "crs": dict(epsg=32634), "extent": dict(small=True), "extent_nogt": dict(gt=False),
         "misaligned_sea": dict(contour_col=1600, sea_only=True)}


def _scene(sid="s1", kind="aligned", *, chosen="V1", land=(30, 34, 30), ships=SHIPS, conf=None, vessel=None,
           right=False):
    """Every R1 cache of one synthetic D scene (built with the xphase1 builders) and the objects behind it."""
    opt = KINDS[kind]
    geom = _geom(sid)
    val = _validity(geom)
    masks = _masks(geom, val, land, right)
    bathy = None if "bathy" in opt else _bathy(geom, epsg=opt.get("epsg", EPSG), gt=opt.get("gt", True),
                                                small=opt.get("small", False), sea_only=opt.get("sea_only", False))
    contours = _contours(opt.get("contour_col", 499))
    rec7 = xphase1.item7_recompute(geom, bathy, contours)
    bmax = _bmax(geom, val.N, seed=len(sid))
    L = masks[chosen].L
    gr = xmask.scene_groups(geom, L, bathy, contours)
    cf = xcfar.cfar_cells(bmax, L, val.N, geom)
    n = len(ships[0])
    lab = _labels(geom, ships[0], ships[1], confidence=conf or ["HIGH"] * n, is_vessel=vessel or ["True"] * n)
    caches = {
        "geometry": xphase1.geometry_cache(geom),
        "validity": xphase1.validity_cache(geom, val, _value_counts(geom, val)),
        "landmask": xphase1.landmask_cache(geom, masks, c1=False),
        "official": xphase1.official_cache(geom, rec7, contours, member_present=True),
        "groups": xphase1.groups_cache(geom, gr, variant=chosen, official=rec7.official),
        "cfar_cells": xphase1.cfar_cells_cache(geom, cf, variant=chosen),
        "bmax": xphase1.bmax_cache(geom, bmax, strip_rows=1600, halo=32, workers=10),
        "labels": xphase1.labels_cache(geom, lab, val.unit_mask),
    }
    return dict(geom=geom, val=val, masks=masks, bathy=bathy, contours=contours, rec7=rec7, bmax=bmax, groups=gr,
                cfar=cf, labels=lab, caches=caches, chosen=chosen)


def _json(x):
    return json.loads(json.dumps(xrun.jsonable(x), sort_keys=True, allow_nan=False))


# ------------------------------------------------------------------ 1. cache names and layouts


def test_scene_kinds_layers_and_names_equal_the_frozen_cache_list():
    assert xphase1.SCENE_KINDS == cl.SCENE_KINDS
    assert xphase1.QUICKLOOK_LAYERS == cl.QUICKLOOK_LAYERS
    for k in cl.SCENE_KINDS:
        assert xphase1.scene_cache_name("S_1", k) == cl.scene_cache_path("S_1", k)
    for layer in cl.QUICKLOOK_LAYERS:
        assert xphase1.quicklook_name("S_1", layer) == cl.quicklook_path("S_1", layer)
    assert cl.CACHE_ROOT == xrun.CACHE_ROOT_REL and cl.QUICKLOOK_ROOT == xrun.QUICKLOOK_ROOT_REL
    for bad in ("../x", "a/b", ""):
        with pytest.raises(ValueError):
            xphase1.scene_cache_name(bad, "geometry")
    with pytest.raises(ValueError):
        xphase1.scene_cache_name("s1", "crops")


def test_builders_round_trip_through_the_write_once_cache_writer():
    sc = _scene("s1", "misaligned")
    geom, val = sc["geom"], sc["val"]
    root = xrun.cache_root()
    for kind, (arrays, meta) in sc["caches"].items():
        name = xphase1.scene_cache_name("s1", kind)
        prov = xrun.provenance(kind, gate_report_sha256=GATE, files=("src/sarscreen/xmask.py",))
        out = xrun.write_cache_npz(root / "s1" / f"{kind}.npz", arrays, meta, provenance=prov, record_name=name)
        a2, m2 = xrun.read_cache_npz(root / "s1" / f"{kind}.npz",
                                     expect_shapes=xphase1.expected_shapes(kind, geom, m2_meta(meta)))
        assert out["sha256"] == xrun.sha256_file(root / "s1" / f"{kind}.npz")
        assert set(a2) == set(arrays)
        for k in arrays:
            assert a2[k].dtype == np.asarray(arrays[k]).dtype, k
            assert np.array_equal(a2[k], arrays[k], equal_nan=a2[k].dtype.kind == "f"), k
        assert xphase1.check_cache(kind, a2, m2, geom) == [], kind
        sc["caches"][kind] = (a2, m2)
    c = sc["caches"]
    assert xphase1.geometry_from_cache(*c["geometry"]) == geom
    v2 = xphase1.validity_from_cache(c["validity"][0])
    for f in ("valid_count", "N", "unit_mask", "rblock_raw"):
        assert np.array_equal(getattr(v2, f), getattr(val, f))
    Ls = xphase1.landmasks_from_cache(*c["landmask"])
    assert set(Ls) == set(VARIANTS) and all(np.array_equal(Ls[v], sc["masks"][v].L) for v in VARIANTS)
    lab = xphase1.labels_from_cache(*c["labels"])
    for f in ("file_row", "row", "col", "confidence", "is_vessel", "error"):
        assert np.array_equal(getattr(lab, f), getattr(sc["labels"], f))
    assert all(np.array_equal(lab.counts[k], sc["labels"].counts[k]) for k in sc["labels"].counts)
    gr = xphase1.group_result_from_cache(c["groups"], c["official"])
    ref = sc["groups"]
    assert gr.cx3 is True and gr.cx3_reason == "misaligned" and gr.source == "cx3_contour"
    assert gr.group_b is None and gr.f_off is None  # rule section 14 C-X3: no rule-B grouping, f_off unavailable
    for f in ("group", "group_a", "group_contour", "f_land", "official_land"):
        assert np.array_equal(getattr(gr, f), getattr(ref, f)), f
    assert gr.alignment == ref.alignment
    cf = xphase1.cfar_result_from_cache(c["cfar_cells"], c["bmax"], Ls["V1"], val.N)
    for f in ("E", "visible", "n_sea", "n_vis", "ak", "no_sea"):
        assert np.array_equal(getattr(cf, f), getattr(sc["cfar"], f)), f
    assert all(np.array_equal(cf.scores[k], sc["cfar"].scores[k]) for k in sc["cfar"].scores)
    contours = xphase1.contours_from_cache(c["official"][0])
    assert len(contours) == 1 and np.array_equal(contours[0], sc["contours"][0])


def m2_meta(meta):
    """The metadata as it comes back from a cache file (JSON)."""
    return _json(meta)


def test_expected_shapes_per_kind_and_markers():
    sc = _scene("s1", "misaligned")
    geom = sc["geom"]
    blk, cell = (geom.block_rows, geom.block_cols), (geom.R, geom.C)
    assert blk == (100, 150) and cell == (2, 3)
    shapes = {k: xphase1.expected_shapes(k, geom, _json(m)) for k, (a, m) in sc["caches"].items()}
    assert shapes["geometry"] == {"size": (2,), "grid": (6,), "cell_block": (2,), "geotransform": (6,), "epsg": (1,),
                                  "footprint": (4,)}
    assert shapes["validity"] == {"valid_count": blk, "N": blk, "unit_mask": cell, "rblock_raw": cell}
    assert shapes["landmask"] == {"L_V1": blk, "L_V2": blk, "L_V3": blk}
    assert shapes["bmax"] == {f"bmax_{k}": blk for k in rule_v3.CFAR_STATISTICS}
    assert shapes["cfar_cells"] == {**{k: cell for k in ("n_sea", "n_vis", "ak", "no_sea")}, "visible": blk,
                                    **{f"score_{k}": cell for k in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")}}
    n_rows = sc["labels"].n
    lab = shapes["labels"]
    assert lab["unit_index"] == (n_rows,) and lab["cell_rc"] == (n_rows, 2) and lab["count_ship"] == cell
    assert lab["scene_id"] == (1,)
    off = shapes["official"]
    assert off == {"official": blk, "contour_rc": (60, 2), "contour_lengths": (1,)}
    # a misaligned C-X3 scene: rule-B groups cached as not primary, no f_off (rule section 14, A14, A15)
    assert shapes["groups"] == {"group": cell, "group_a": cell, "group_b": cell, "group_contour": cell, "f_land": cell}
    assert sc["caches"]["groups"][1]["group_b_status"] == "not_primary"
    al = _scene("s2", "aligned")
    assert set(xphase1.expected_shapes("groups", al["geom"], _json(al["caches"]["groups"][1]))) == {
        "group", "group_a", "group_b", "group_contour", "f_land", "f_off"}
    assert al["caches"]["groups"][1]["group_b_status"] == "primary"
    ms = _scene("s3", "missing")
    assert "official" not in xphase1.expected_shapes("official", ms["geom"], _json(ms["caches"]["official"][1]))
    assert ms["caches"]["groups"][1]["group_b_status"] == "unavailable"
    assert "group_b" not in xphase1.expected_shapes("groups", ms["geom"], _json(ms["caches"]["groups"][1]))


def _mutate(kind, name, fn):
    return kind, name, fn


MUTATIONS = [
    ("validity", "N", lambda a, g: a.__setitem__("N", a["N"][:-1])),
    ("validity", "N", lambda a, g: a.__setitem__("N", a["N"].astype(np.uint8))),
    ("validity", "N", lambda a, g: a.__setitem__("N", ~a["N"])),
    ("validity", "unit_mask", lambda a, g: a.pop("unit_mask")),
    ("validity", "extra", lambda a, g: a.__setitem__("extra", np.zeros(3))),
    ("geometry", "grid", lambda a, g: a.__setitem__("grid", a["grid"] + 1)),
    ("geometry", "footprint", lambda a, g: a.__setitem__("footprint", a["footprint"] + 1e-9)),
    ("landmask", "L_V2", lambda a, g: a.__setitem__("L_V2", np.ones_like(a["L_V2"]))),
    ("landmask", "L_V1", lambda a, g: a.__setitem__("L_V1", ~a["L_V1"])),
    ("groups", "f_land", lambda a, g: a["f_land"].__setitem__((0, 0), np.nan)),
    ("groups", "group", lambda a, g: a["group"].__setitem__((0, 0), 3)),
    ("groups", "f_land", lambda a, g: a["f_land"].__setitem__((0, 1), 1.5)),
    ("cfar_cells", "n_vis", lambda a, g: a["n_vis"].__setitem__((0, 0), a["n_sea"][0, 0] + 1)),
    ("cfar_cells", "ak", lambda a, g: a["ak"].__setitem__((0, 1), ~a["ak"][0, 1])),
    ("cfar_cells", "score_CFAR", lambda a, g: a["score_CFAR"].__setitem__((0, 1), np.nan)),
    ("cfar_cells", "score_CFAR_DB", lambda a, g: a["score_CFAR_DB"].__setitem__((0, 1), np.inf)),
    ("bmax", "bmax_vh", lambda a, g: a["bmax_vh"].__setitem__((5, 5), np.nan)),
    ("bmax", "bmax_db", lambda a, g: a["bmax_db"].__setitem__((5, 5), -np.inf)),
    ("labels", "unit_index", lambda a, g: a["unit_index"].__setitem__(0, 99)),
    ("labels", "cell_rc", lambda a, g: a["cell_rc"].__setitem__((0, 0), 7)),
    ("labels", "count_ship", lambda a, g: a["count_ship"].__setitem__((0, 0), a["count_ship"][0, 0] + 1)),
    ("labels", "set_ship", lambda a, g: a["set_ship"].__setitem__(slice(None), False)),
    ("labels", "error", lambda a, g: a["error"].__setitem__(0, 2)),
    ("official", "contour_lengths", lambda a, g: a.__setitem__("contour_lengths", a["contour_lengths"] + 1)),
    ("validity", "N", lambda a, g: a["N"].__setitem__((10, 10), True)),  # the unit mask is unchanged
    ("labels", "unit_index", lambda a, g: a["unit_index"].__setitem__(a["unit_index"] >= 0,
                                                                       a["unit_index"][a["unit_index"] >= 0] + 10)),
    ("cfar_cells", "ak", lambda a, g: [a["ak"].__setitem__((0, 1), True)]
     + [a[f"score_{k}"].__setitem__((0, 1), np.inf) for k in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")]),
]


@pytest.mark.parametrize("kind,name,fn", MUTATIONS, ids=[f"{k}-{n}-{i}" for i, (k, n, _f) in enumerate(MUTATIONS)])
def test_check_cache_catches_wrong_shape_dtype_nan_and_values(kind, name, fn):
    sc = _scene("s1", "aligned")
    arrays, meta = sc["caches"][kind]
    assert xphase1.check_cache(kind, arrays, _json(meta), sc["geom"]) == []
    bad = {k: np.array(v, copy=True) for k, v in arrays.items()}
    fn(bad, sc["geom"])
    assert xphase1.check_cache(kind, bad, _json(meta), sc["geom"]) != []


def test_check_cache_refuses_metadata_of_another_scene_or_kind():
    sc = _scene("s1", "aligned")
    arrays, meta = sc["caches"]["bmax"]
    for change in ({"scene_id": "s9"}, {"cache_kind": "labels"}, {"layout": "old"}):
        assert xphase1.check_cache("bmax", arrays, {**_json(meta), **change}, sc["geom"]) != []


# ------------------------------------------------------------------ 2. C2-X statistics


def _c2x_scene(sid, masks, ships, *, cx3=False, official=None, unit_mask=None, geom=None):
    geom = geom or _geom(sid)
    um = np.ones((geom.R, geom.C), bool) if unit_mask is None else unit_mask
    if official is None and not cx3:
        official = np.zeros((geom.block_rows, geom.block_cols), bool)
    return xphase1.C2XScene(sid, geom, masks, um, official, cx3, np.asarray(ships[0], np.int64),
                            np.asarray(ships[1], np.int64))


def _hand_hits(L, rows, cols):
    Le = ndimage.binary_erosion(L, structure=np.ones((5, 5), bool))
    return int(sum(Le[r // 16, c // 16] for r, c in zip(rows, cols)))


def test_criterion_i_is_pooled_integer_hits_equal_to_ship_on_land_and_includes_cx3_ships():
    g = _geom("a")
    L = np.zeros((g.block_rows, g.block_cols), bool)
    L[:, :40] = True
    scenes = [
        _c2x_scene("a", {"V1": L}, ([100, 200], [100, 1500])),  # 1 of 2 on eroded land
        _c2x_scene("b", {"V1": L}, ([100] * 8, [1500] * 8)),  # 0 of 8
        _c2x_scene("c", {"V1": L}, ([300, 320], [200, 210]), cx3=True),  # a C-X3 scene: 2 of 2, still counted
    ]
    r = xphase1.c2x_criterion_i(scenes, "V1")
    assert (r["hits"], r["total"]) == (3, 12)
    assert r["share"] == 3 / 12 == xmask.ship_on_land([s.masks["V1"] for s in scenes],
                                                     [(s.ship_rows, s.ship_cols) for s in scenes])
    assert r["per_scene"] == {"a": [1, 2], "b": [0, 8], "c": [2, 2]}
    mean_of_shares = np.mean([0.5, 0.0, 1.0])
    assert r["share"] != mean_of_shares  # pooled over ships, not averaged over scenes
    for s in scenes:
        assert xphase1.ship_on_land_counts(s.masks["V1"], s.ship_rows, s.ship_cols) == (
            _hand_hits(s.masks["V1"], s.ship_rows, s.ship_cols), s.ship_rows.size)
    # the default border of the erosion: land blocks in the first two block rows are off eroded land
    edge = (np.array([5, 40]), np.array([100, 100]))
    assert xphase1.ship_on_land_counts(L, *edge) == (1, 2)
    assert xmask.ship_on_land([L], [edge]) == 0.5
    # the 5 x 5 erosion of land blocks 0 to 39: block 37 is on eroded land, block 38 is not
    assert xphase1.ship_on_land_counts(L, np.array([500, 500]), np.array([16 * 37 + 3, 16 * 38 + 3])) == (1, 2)
    assert xphase1.c2x_criterion_i([_c2x_scene("e", {"V1": L}, ([], []))], "V1") == {
        "hits": 0, "total": 0, "share": 0.0, "per_scene": {"e": [0, 0]}}
    with pytest.raises(ValueError):
        xphase1.ship_on_land_counts(L, np.array([1600]), np.array([0]))  # outside the padded scene


def test_criterion_ii_kappa_over_units_of_non_cx3_scenes_with_its_counts():
    g = _geom("a")
    BR, BC = g.block_rows, g.block_cols
    L = np.zeros((BR, BC), bool)
    off = np.zeros((BR, BC), bool)
    L[0:5, 0:5] = True  # cell (1,1): f_land 25 / 2500 = 0.01 exactly, on the >= boundary of the rule
    off[60, 60] = True  # cell (2,2) holds an official land block
    off[0, 0] = True  # cell (1,1) too
    L[60:62, 110:125] = True  # cell (2,3): f_land 30 / 2500 but cell (2,3) is not a unit
    off[60, 110] = True
    um = np.ones((2, 3), bool)
    um[1, 2] = False
    a = _c2x_scene("a", {"V1": L}, ([], []), official=off, unit_mask=um)
    # a C-X3 scene whose units would change every count: excluded from (ii)
    cx = _c2x_scene("x", {"V1": np.ones((BR, BC), bool)}, ([], []), cx3=True,
                    official=np.zeros((BR, BC), bool))
    r = xphase1.c2x_criterion_ii([a, cx], "V1")
    # units of a: (1,1) mask 1 official 1; (1,2) 0 0; (1,3) 0 0; (2,1) 0 0; (2,2) 0 1
    assert r["counts"] == {"n11": 1, "n10": 0, "n01": 1, "n00": 3} and r["n_units"] == 5
    po, pa, pb = 4 / 5, 1 / 5, 2 / 5
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert r["kappa"] == pytest.approx((po - pe) / (1 - pe), abs=1e-15)
    fl = xmask.land_fraction(L, g)[um]
    fo = xmask.official_land_fraction(off, g)[um]
    assert r["kappa"] == xmask.c2x_kappa(fl, fo) and r["undefined"] is False
    assert r["scenes"] == ["a"] and r["excluded_cx3"] == ["x"]
    # undefined kappa (both indicators constant and equal) counts as 0, flagged
    z = _c2x_scene("z", {"V1": np.zeros((BR, BC), bool)}, ([], []))
    u = xphase1.c2x_criterion_ii([z], "V1")
    assert u["kappa"] == 0.0 and u["undefined"] is True and u["kappa_raw"] is None
    e = xphase1.c2x_criterion_ii([cx], "V1")  # no unit outside C-X3 scenes
    assert e["n_units"] == 0 and e["kappa"] == 0.0 and e["undefined"] is True
    with pytest.raises(ValueError):  # a scene outside C-X3 needs its official land indicator
        xphase1.c2x_criterion_ii([a._replace(official=None)], "V1")


def _stats(sol, kap):
    return {v: {"available": True, "ship_on_land": s, "kappa": k} for v, s, k in zip(VARIANTS, sol, kap)}


@pytest.mark.parametrize("sol,kap,v2,want", [
    ((0.0, 0.0, 0.0), (0.80, 0.81, 0.805), True, "V1"),  # 0.80 within 0.01 of the largest 0.81: lower number
    ((0.0, 0.0, 0.0), (0.79, 0.81, 0.805), True, "V2"),  # 0.79 outside the band; V2 lower than V3
    ((0.0, 0.0, 0.0), (0.79, 0.95, 0.805), False, "V3"),  # V2 inadmissible (s_VH): largest admissible kappa
    ((0.02, 0.0, 0.02), (0.9, 0.1, 0.9), False, "V2"),  # V2 inadmissible, no admissible variant: smallest (i)
    ((0.03, 0.02, 0.02), (0.9, 0.1, 0.9), True, "V2"),  # no admissible variant: smallest (i), ties lower number
    ((0.02, 0.03, 0.02), (0.9, 0.9, 0.1), False, "V1"),  # ties in (i) between V1 and V3: V1
    ((0.0, 0.0, 0.02), (None, 0.0, 0.5), True, "V1"),  # undefined kappa counts as 0, tie with 0.0: lower number
])
def test_c2x_decide_hand_cases(sol, kap, v2, want):
    rec = xphase1.c2x_decide(_stats(sol, kap), v2_admissible=v2, c1=False)
    assert rec["variant"] == want
    assert rec["v2_admissible"] is v2 and rec["c1"] is False
    assert rec["variant"] == xmask.c2x_select(_stats(sol, kap), c1=False, v2_admissible=v2)[0]
    assert set(rec["admissible"]) == {v for v, s in zip(VARIANTS, sol) if s <= 0.01 and (v != "V2" or v2)}


def test_c2x_decide_needs_an_explicit_v2_admissible_and_follows_c1():
    st = _stats((0.0, 0.0, 0.0), (0.1, 0.9, 0.1))
    with pytest.raises(TypeError):
        xphase1.c2x_decide(st, c1=False)  # keyword-only, no default
    for bad in (None, 1, "yes", np.bool_(True)):
        with pytest.raises((TypeError, ValueError)):
            xphase1.c2x_decide(st, v2_admissible=bad, c1=False)
    rec = xphase1.c2x_decide({"V1": st["V1"], "V3": st["V3"]}, v2_admissible=None, c1=True)
    assert rec["variant"] == "V1" and rec["reason"] == "contingent C1"
    with pytest.raises(ValueError):
        xphase1.c2x_decide(st, v2_admissible=True, c1=True)  # s_VH is not computed under C1


def test_v2_admissible_is_read_from_the_logged_s_vh_record():
    rec = {"n_45": 1, "n_valid": 100, "s_VH": 0.01, "v2_admissible": True}
    assert xphase1.v2_admissible_of(rec) is True
    assert xphase1.v2_admissible_of({**rec, "n_45": 6, "s_VH": 0.06, "v2_admissible": False}) is False
    assert xphase1.v2_admissible_of({**rec, "n_45": 5, "s_VH": 0.05}) is True  # 20 n_45 = n_valid is admissible
    for bad in ({}, {**rec, "v2_admissible": 1}, {**rec, "v2_admissible": None}, {**rec, "n_valid": 0},
                {**rec, "n_45": True}, {**rec, "v2_admissible": False}, {**rec, "n_45": 6, "v2_admissible": True}):
        with pytest.raises(ValueError):
            xphase1.v2_admissible_of(bad)
    # the logged bool decides: V2 has the largest kappa but the record makes it inadmissible
    st = _stats((0.0, 0.0, 0.0), (0.1, 0.9, 0.2))
    logged = {"n_45": 60, "n_valid": 1000, "s_VH": 0.06, "v2_admissible": False}
    assert xphase1.c2x_decide(st, v2_admissible=xphase1.v2_admissible_of(logged), c1=False)["variant"] == "V3"


def test_c2x_statistics_from_caches_equal_a_direct_computation():
    scs = [_scene("s1", "aligned"), _scene("s2", "misaligned", land=(31, 36, 29)), _scene("s3", "missing")]
    c2 = [xphase1.c2x_scene_from_caches(s["caches"]) for s in scs]
    assert [s.cx3 for s in c2] == [False, True, True]
    stats = xphase1.c2x_statistics(c2, c1=False)
    assert tuple(stats) == VARIANTS
    for v in VARIANTS:
        Ls = [s["masks"][v].L for s in scs]
        ships = [xlabels.ship_positions(s["labels"], "ship") for s in scs]
        assert stats[v]["ship_on_land"] == xmask.ship_on_land(Ls, ships)
        assert stats[v]["total"] == sum(r.size for r, _c in ships)
        sc = scs[0]  # the only scene outside C-X3
        um = sc["val"].unit_mask
        fl = xmask.land_fraction(sc["masks"][v].L, sc["geom"])[um]
        fo = xmask.official_land_fraction(sc["rec7"].official, sc["geom"])[um]
        assert stats[v]["kappa"] == xmask.c2x_kappa(fl, fo)
        assert stats[v]["n_units"] == int(um.sum()) and stats[v]["available"] is True
    rec = xphase1.c2x_decide(stats, v2_admissible=True, c1=False)
    assert rec["variant"] == xmask.c2x_select(stats, c1=False, v2_admissible=True)[0]
    assert set(rec["criteria"]) == set(VARIANTS)
    with pytest.raises(ValueError):  # every scene needs a mask of every available variant
        xphase1.c2x_statistics([c2[0]._replace(masks={"V1": c2[0].masks["V1"]})], c1=False)
    under_c1 = xphase1.c2x_statistics([c2[0]._replace(masks={k: c2[0].masks[k] for k in ("V1", "V3")})], c1=True)
    assert tuple(under_c1) == ("V1", "V3")


# ------------------------------------------------------------------ 3. item 7: recompute and compare, completion


def test_item7_recompute_and_compare_for_a_decided_scene():
    for kind, cx3, reason, status in [("aligned", False, None, "used"),
                                      ("misaligned", True, "misaligned", "not_used_cx3"),
                                      ("missing", True, "missing", "unavailable"), ("crs", True, "crs", "unavailable"),
                                      ("extent", True, "extent", "not_used_cx3"),
                                      ("extent_nogt", True, "extent", "unavailable")]:
        sc = _scene("s1", kind)
        r = sc["rec7"]
        assert (r.cx3, r.cx3_reason, r.official_status) == (cx3, reason, status), kind
        assert (r.official is None) == (status == "unavailable"), kind
        logged = _json(r.result.to_dict())  # as the G0-X log holds it (JSON)
        assert xphase1.item7_state(logged) == "decided"
        assert xphase1.item7_compare(logged, r.result) == [], kind
        assert xphase1.cx3_of(logged) == (cx3, reason)
    sc = _scene("s1", "aligned")
    logged = _json(sc["rec7"].result.to_dict())
    for path, value in [(("details", "cx3"), True), (("details", "cx3_reason"), "misaligned"),
                        (("details", "alignment", "median_distance_m"), 1.0e-9),
                        (("details", "alignment", "n_vertices_inside"), 59), (("details", "status", "covers"), False),
                        (("details", "bathy_epsg"), 32634)]:
        bad = _json(logged)
        d = bad
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = value if path[-1] != "median_distance_m" else d[path[-1]] + value
        diffs = xphase1.item7_compare(bad, sc["rec7"].result)
        assert diffs and all(x["category"] == "item7" for x in diffs), path
    flipped = {**logged, "passed": False, "consequence": "C-X3"}
    assert {d["field"] for d in xphase1.item7_compare(flipped, sc["rec7"].result)} == {"passed", "consequence"}
    # the owi value counts are logged only (no rule depends on them) and are not compared
    assert xphase1.item7_compare({**logged, "details": {**logged["details"], "owi": {"present": True}}},
                                 sc["rec7"].result) == []
    held = {**logged, "passed": False, "consequence": "stop"}
    assert xphase1.item7_state(held) == "stop" and xphase1.item7_state(None) == "missing"
    with pytest.raises(ValueError):
        xphase1.item7_compare(held, sc["rec7"].result)


def test_item7_completion_assembles_a_pending_scene_label_free():
    sc = _scene("s1", "misaligned")
    st = xmask.bathy_status(sc["bathy"], sc["geom"])
    pending = _json(xg0x.item7_ancillary(st, None, None, EPSG, contours_available=False).to_dict())
    assert xphase1.item7_state(pending) == "pending"
    member = xphase1.member_entry("s1", True, sc["contours"], sc["geom"])
    rec = xphase1.item7_completion("s1", pending, sc["rec7"], member)
    assert rec["scene"] == "s1" and rec["cx3"] is True and rec["cx3_reason"] == "misaligned"
    assert rec["alignment"]["misaligned"] is True and rec["alignment"]["n_vertices_inside"] == 60
    assert rec["member"] == member and rec["logged_consequence"] == "pending"
    assert rec["result"]["consequence"] == "C-X3"
    assert xphase1.cx3_of(pending, rec) == (True, "misaligned")
    assert xphase1.item7_pending({"s1": pending, "s2": _json(sc["rec7"].result.to_dict())}, {}) == ["s1"]
    assert xphase1.item7_pending({"s1": pending}, {"s1": rec}) == []
    assert xphase1.item7_pending({"s3": None}, {}) == ["s3"]
    with pytest.raises(ValueError):  # a pending scene has no decided C-X3 status yet
        xphase1.cx3_of(pending)
    with pytest.raises(ValueError):  # only a pending scene is completed
        xphase1.item7_completion("s1", _json(sc["rec7"].result.to_dict()), sc["rec7"], member)
    other = _json(pending)
    other["details"]["bathy_epsg"] = 32634
    with pytest.raises(xphase1.Disagreement) as e:
        xphase1.item7_completion("s1", other, sc["rec7"], member)
    assert e.value.differences and e.value.differences[0]["category"] == "item7"
    unreadable = _json(xg0x.G0XResult(7, None, "pending", {"reason": "bathymetry.tif could not be read (item 6)"})
                       .to_dict())
    with pytest.raises(ValueError):  # a pending item 7 for another reason (C-X1) is not completed here
        xphase1.item7_compare(unreadable, sc["rec7"].result)


def test_item7_recompute_needs_the_member_and_stops_on_an_undecidable_crs():
    g = _geom("s1")
    with pytest.raises(ValueError):
        xphase1.item7_recompute(g, _bathy(g), None)  # A2: the member is read for every D scene
    b = _bathy(g)
    nocode = BathyRaster(b.values, b.geotransform, None, "area")
    with pytest.raises(xmask.CrsUndecided):  # DEVIATIONS entry 21: the stop, never C-X3 "crs"
        xphase1.item7_recompute(g, nocode, _contours(499))


def test_member_entry_counts_vertices_and_vertices_inside_the_unpadded_extent():
    g = _geom("s1")
    cont = [np.array([[0.0, 0.0], [1499.0, 2299.0], [1500.0, 10.0], [10.0, 2300.0]]), np.zeros((0, 2))]
    m = xphase1.member_entry("s1", True, cont, g)
    assert m == {"scene": "s1", "present": True, "n_contours": 2, "n_vertices": 4, "n_inside": 2}
    gone = xphase1.member_entry("s1", False, None, g)
    assert gone == {"scene": "s1", "present": False, "n_contours": None, "n_vertices": None, "n_inside": None}
    with pytest.raises(ValueError):
        xphase1.member_entry("s1", False, cont, g)


def test_official_cache_refuses_a_missing_member_and_keeps_the_vertex_order():
    sc = _scene("s1", "aligned")
    with pytest.raises(ValueError):  # A2: a missing member is a stop, no cache is written
        xphase1.official_cache(sc["geom"], sc["rec7"], sc["contours"], member_present=False)
    cont = [np.array([[3.0, 7.0], [5.0, 11.0]]), np.array([[13.0, 17.0]])]
    arrays, meta = xphase1.official_cache(sc["geom"], sc["rec7"], cont, member_present=True)
    assert arrays["contour_rc"].tolist() == [[3.0, 7.0], [5.0, 11.0], [13.0, 17.0]]  # (row, col) as read
    assert arrays["contour_lengths"].tolist() == [2, 1]
    back = xphase1.contours_from_cache(arrays)
    assert [c.tolist() for c in back] == [c.tolist() for c in cont]
    assert np.array_equal(xmask.contour_vertices_xy(back), xmask.contour_vertices_xy(cont))
    assert meta["member"]["n_vertices"] == 3 and meta["status"] == "used"


# ------------------------------------------------------------------ pass-A comparisons (stops A5)


def test_item8_compare_names_the_category_of_each_difference():
    sc = _scene("s1", "aligned")
    g, val = sc["geom"], sc["val"]
    fp = xview3.scene_footprint(g)
    reg = xview3.scene_region(fp)
    vc = _value_counts(g, val)
    logged = _json(xg0x.item8_logged(vc, g, val, None, None, reg, fp).details)
    now = xphase1.item8_recompute(vc, g, val)
    assert xphase1.item8_compare(logged, now) == []
    cases = [({"counts": {**logged["counts"], "n_vh_le_45": 101}}, "value_counts"), ({"n_cells": 7}, "grid"),
             ({"region": "Iceland"}, "region"), ({"footprint": [x + 1e-9 for x in logged["footprint"]]}, "footprint"),
             ({"n_units": 4}, "validity")]
    for change, cat in cases:
        diffs = xphase1.item8_compare({**logged, **change}, now)
        assert [d["category"] for d in diffs] == [cat], change


def test_item9_label_totals_and_official_comparisons():
    rec_ok = {"item": 9, "passed": True, "details": {"sha256": "a" * 64}}
    files = {"label/validation": [{"item": 9, "passed": False, "details": {"sha256": "b" * 64}}, rec_ok]}
    assert xphase1.item9_compare(files, "label/validation", "a" * 64) == []
    d = xphase1.item9_compare(files, "label/validation", "d" * 64)
    assert d[0]["category"] == "item9" and d[0]["logged"] == "a" * 64
    assert xphase1.item9_compare({}, "shoreline/validation", "a" * 64)[0]["logged"] is None
    later_fail = {"label/validation": [rec_ok, {"item": 9, "passed": False, "details": {"sha256": "a" * 64}}]}
    assert xphase1.item9_compare(later_fail, "label/validation", "a" * 64) != []  # the latest record decides
    scs = [_scene("s1", "aligned"), _scene("s2", "aligned", conf=["HIGH", "LOW", "MEDIUM", "HIGH", "HIGH", "HIGH"])]
    labs = {s["geom"].scene_id: s["labels"] for s in scs}
    geoms = [s["geom"] for s in scs]
    record = {"results": [xg0x.item12_label_errors(list(labs.values()), ["validation"] * 2).to_dict(),
                          xg0x.item13_coordinates([xlabels.coordinate_residuals(lab, g)
                                                   for lab, g in zip(labs.values(), geoms)]).to_dict(),
                          xg0x.item14_cell_border(list(labs.values()), geoms).to_dict()]}
    tot = xphase1.label_totals_of(_json(record))
    assert tot["n_rows"] == 12 and tot["n_ships"] == 11 and tot["n_errors"] == 0
    assert tot["per_scene"]["s2"] == {"n_rows": 6, "n_errors": 0, "n_ships": 5}
    assert xphase1.label_totals_compare(tot, labs) == []
    diffs = xphase1.label_totals_compare({**tot, "n_ships": 3617}, labs)
    assert [d["category"] for d in diffs] == ["label_totals"]
    bad = _labels(_geom("s1"), [100, 1000], [100, 1650])  # (1000, 1650) is an invalid pixel: label error 3
    assert bad.error.tolist() == [0, 3]
    cats = {d["category"] for d in xphase1.label_totals_compare(tot, {"s1": bad, "s2": labs["s2"]})}
    assert "label_errors" in cats
    with pytest.raises(ValueError):  # a stopping labels record is refused
        xphase1.label_totals_of({"results": record["results"] + [{"item": 12, "check": "label_join",
                                                                  "consequence": "stop", "details": {}}]})
    off = scs[0]["rec7"].official
    assert xphase1.official_compare(off, off.copy()) == [] and xphase1.official_compare(None, None) == []
    flip = off.copy()
    flip[3, 3] = ~flip[3, 3]
    assert xphase1.official_compare(off, flip)[0]["category"] == "official"
    assert xphase1.official_compare(off, None)[0]["category"] == "official"


def test_strip_check_is_log_only_and_flags_differences_above_1e4():
    g = _geom("s1")
    b = _bmax(g, _validity(g).N)
    same = xphase1.strip_check(b, {k: v.copy() for k, v in b.items()}, strip_rows=(1600, 800))
    assert same["max_abs_diff"] == 0.0 and same["possible_implementation_error"] is False and same["log_only"]
    near = {k: v.copy() for k, v in b.items()}
    near["vv"][10, 10] += np.float32(5e-5)
    assert xphase1.strip_check(b, near, strip_rows=(1600, 800))["possible_implementation_error"] is False
    far = {k: v.copy() for k, v in b.items()}
    far["db"][10, 10] += np.float32(1e-3)
    r = xphase1.strip_check(b, far, strip_rows=(1600, 800))
    assert r["possible_implementation_error"] is True and r["max_abs_diff"] > 1e-4
    blind = {k: v.copy() for k, v in b.items()}
    blind["max"][10, 10] = -np.inf
    r = xphase1.strip_check(b, blind, strip_rows=(1600, 800))
    assert r["statistics"]["max"]["finite_mismatch"] == 1 and r["possible_implementation_error"] is True


def test_d_sets_follow_the_d_order():
    d = [f"v{i:02d}" for i in range(20)]
    s = xphase1.d_sets(d)
    assert s == {"D": d, "D1": d[:10], "D2": d[10:]}
    assert s["D2"] == cl.default_d2(d)
    for bad in (d[:19], d[:19] + [d[0]]):
        with pytest.raises(ValueError):
            xphase1.d_sets(bad)


# ------------------------------------------------------------------ quicklooks (A8)


def test_quicklook_planes_are_masks_only_at_block_resolution_and_round_trip_as_png():
    sc = _scene("s1", "aligned")
    c = sc["caches"]
    planes = xphase1.quicklook_planes(c["landmask"], c["validity"], c["official"])
    assert tuple(planes) == cl.QUICKLOOK_LAYERS
    for layer, p in planes.items():
        assert p.dtype == np.uint8 and p.shape == (100, 150) and set(np.unique(p)) <= {0, 255}
        data = xphase1.png_bytes(p)
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and xphase1.png_bytes(p) == data
        assert np.array_equal(xphase1.png_plane(data), p)
    assert np.array_equal(planes["L_V2"] == 255, sc["masks"]["V2"].L)
    assert np.array_equal(planes["N"] == 255, sc["val"].N)
    assert np.array_equal(planes["official"] == 255, sc["rec7"].official)
    ms = _scene("s2", "missing")
    assert "official" not in xphase1.quicklook_planes(ms["caches"]["landmask"], ms["caches"]["validity"],
                                                      ms["caches"]["official"])
    assert xphase1.official_unavailable_of({"s1": c["official"][1], "s2": ms["caches"]["official"][1]},
                                           ["s1", "s2"]) == ("s2",)


# ------------------------------------------------------------------ 4. item 8 completion (A10)


def test_item8_completion_holds_v1_to_v3_and_counts_ak_and_no_sea_over_units_only():
    sc = _scene("s1", "aligned", land=(55, 55, 55))
    um = sc["val"].unit_mask
    ak = sc["cfar"].ak.copy()
    no_sea = sc["cfar"].no_sea.copy()
    assert not um[1, 2] and no_sea[1, 2]  # the non-unit cell has no sea
    ak[1, 2] = True  # an AK flag outside the units must not count either
    rec = xphase1.item8_completion("s1", sc["caches"]["landmask"], "V2", um, ak, no_sea)
    assert rec["variant"] == "V2" and rec["counted_over"] == "units"
    assert set(rec["land_mask"]) == set(VARIANTS)
    direct = xg0x.item8_masks(sc["masks"], False, split="validation")
    assert _json(rec["land_mask"]) == _json(direct)
    assert rec["n_units"] == int(um.sum()) == 5 and rec["n_cells"] == 6
    assert rec["n_ak_units"] == int((ak & um).sum()) and rec["n_no_sea_units"] == int((no_sea & um).sum())
    assert rec["n_no_sea_units"] < int(no_sea.sum())
    with pytest.raises(ValueError):
        xphase1.item8_completion("s1", sc["caches"]["landmask"], "V4", um, ak, no_sea)
    arrays, meta = sc["caches"]["landmask"]
    with pytest.raises(ValueError):  # V1 to V3 are all required on D
        xphase1.item8_completion("s1", ({k: v for k, v in arrays.items() if k != "L_V3"},
                                        {**meta, "variants": ["V1", "V2"]}), "V1", um, ak, no_sea)
    tampered = dict(arrays, L_V1=np.zeros_like(arrays["L_V1"]))
    with pytest.raises(ValueError):  # the logged n_land must match the cached L
        xphase1.item8_completion("s1", (tampered, meta), "V1", um, ak, no_sea)


# ------------------------------------------------------------------ 5. unit table and item 15 (A15)


def test_d_unit_table_from_caches_equals_build_unit_table_with_locations():
    scs = [_scene("s1", "aligned"), _scene("s2", "misaligned"), _scene("s3", "missing")]
    by = {s["geom"].scene_id: s["caches"] for s in scs}
    t = xphase1.d_unit_table(by, ["s1", "s2", "s3"], "V1")
    assert isinstance(t, DOnlyUnitTable) and t.scenes == ("s1", "s2", "s3")
    per = {}
    for s in scs:
        g = s["geom"]
        fp = xview3.scene_footprint(g)
        rec = xphase1.scene_record(s["caches"], "V1")
        assert rec.region == xview3.scene_region(fp) and rec.variant == "V1"
        per[g.scene_id] = xcalibrate.scene_unit_arrays(rec, {})
    full = xcalibrate.build_unit_table(["s1", "s2", "s3"], ["validation"] * 3, ["D"] * 3, per,
                                       {"s1": 1, "s2": 1, "s3": 2}, {k: by[k]["geometry"][1]["region"] for k in by},
                                       {"s1": False, "s2": True, "s3": True})
    for f in ("scene", "r", "c", "group", "group_a", "group_contour", "ak", "no_sea", "rblock"):
        assert np.array_equal(getattr(t, f), getattr(full, f)), f
    assert np.array_equal(t.f_off, full.f_off, equal_nan=True)
    assert all(np.array_equal(t.n_ships[k], full.n_ships[k]) for k in rule_v3.SHIP_SETS)
    assert set(t.scores) == set(full.scores) >= {"CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB", "SEA", "SEA_O", "ORACLE"}
    # A15: the primary grouping of a C-X3 scene is the contour fallback, never the cached rule-B groups
    gs = scs[1]["caches"]["groups"][0]
    m = t.scene == 1
    um = scs[1]["val"].unit_mask
    assert np.array_equal(t.group[m], gs["group_contour"][um])
    with pytest.raises(ValueError):
        xphase1.d_unit_table(by, ["s1", "s2", "s3"], "V4")


def test_item15_uses_units_and_primary_groups_with_counts_per_group_scene_and_region():
    # a misaligned C-X3 scene with no official land: its non-primary rule-B groups are all open sea, while
    # the primary contour fallback makes the land-covered (no-sea) units coastal
    a = _scene("s1", "aligned", land=(55, 55, 55))
    x = _scene("s2", "misaligned_sea", land=(55, 55, 55))
    assert x["caches"]["groups"][1]["group_b_status"] == "not_primary"
    assert (x["caches"]["groups"][0]["group_b"] == OPEN).all()
    # land far east of the official land (west of x = 500): the no-sea cell (1, 3) is open sea under rule B,
    # the primary rule, but coastal under rule A
    e = _scene("s3", "aligned", land=(52, 52, 52), right=True, ships=([300], [2000]))
    ge = e["caches"]["groups"][0]
    assert e["cfar"].no_sea[0, 2] and ge["group"][0, 2] == OPEN and ge["group_a"][0, 2] == COASTAL
    t = xphase1.d_unit_table({"s1": a["caches"], "s2": x["caches"]}, ["s1", "s2"], "V1")
    t3 = xphase1.d_unit_table({"s1": a["caches"], "s2": x["caches"], "s3": e["caches"]}, ["s1", "s2", "s3"], "V1")
    pg = xphase1.item15_record(t3)["item15"]["details"]["per_group"]
    assert pg["open_sea"] == {"units": 1, "ships": 1}
    assert pg["coastal"]["ships"] == int(t.n_ships["ship"][t.no_sea].sum())
    rec = xphase1.item15_record(t)
    reg = np.asarray(t.region_of_scene)[t.scene]
    direct = xg0x.item15_no_sea_ships(t.no_sea, t.n_ships["ship"], t.group, reg)
    assert rec["item15"] == _json(direct.to_dict())
    no_sea_ships = int(t.n_ships["ship"][t.no_sea].sum())
    assert no_sea_ships > 0
    assert rec["item15"]["details"]["per_group"]["coastal"]["ships"] == no_sea_ships
    assert rec["item15"]["details"]["per_group"]["open_sea"]["ships"] == 0
    assert rec["item15"]["details"]["n_units"] == t.n_units == 10  # units only: the non-unit cells are left out
    assert rec["cx3_scenes"] == ["s2"] and rec["n_cx3"] == 1
    cnt = rec["ak_no_sea"]
    assert cnt["total"] == {"n_units": 10, "n_ak": int(t.ak.sum()), "n_no_sea": int(t.no_sea.sum())}
    assert cnt["per_scene"]["s1"]["n_units"] == 5
    assert sum(v["n_no_sea"] for v in cnt["per_group"].values()) == int(t.no_sea.sum())
    assert sum(v["n_units"] for v in cnt["per_region"].values()) == 10
    with pytest.raises(ValueError):
        xphase1.item15_record(_full_table(t))


def _full_table(t):
    """The same units as a UnitTable with locations (not D-only)."""
    import dataclasses
    from sarscreen.xtypes import UnitTable
    f = {k: getattr(t, k) for k in (fl.name for fl in dataclasses.fields(UnitTable))}
    f["location_of_scene"] = np.ones(t.n_scenes, dtype=np.int64)
    return UnitTable(**f)


# ------------------------------------------------------------------ 6. gate G1 and its descriptive forms


def _g1_table(cfar, ships, *, group=None, group_a=None, db=None, n_scenes=1):
    """A D-only table of one scene with one row of cells (every cell a unit)."""
    s = np.asarray(cfar, dtype=np.float64).reshape(1, -1)
    n = s.shape[1]
    sh = np.asarray(ships, dtype=np.int64).reshape(1, n)
    grp = np.zeros((1, n), np.int8) if group is None else np.asarray(group, np.int8).reshape(1, n)
    ga = grp.copy() if group_a is None else np.asarray(group_a, np.int8).reshape(1, n)
    dbs = s.copy() if db is None else np.asarray(db, dtype=np.float64).reshape(1, n)
    jj = np.arange(n).reshape(1, n)
    per = {"unit_mask": np.ones((1, n), bool), "rblock_raw": jj // 5, "group": grp, "group_a": ga,
           "group_contour": None, "ak": np.isposinf(s), "no_sea": np.isneginf(s), "f_land": np.zeros((1, n)),
           "f_off": np.zeros((1, n)), "n_ships": {"ship": sh, "object": sh, "ship_low": sh, "manual": 0 * sh},
           "scores": {"CFAR": s, "CFAR_DB": dbs}}
    return xcalibrate.build_d_unit_table(["s1"], {"s1": per}, {"s1": "Adriatic"}, {"s1": False})


def test_g1_hand_case_at_the_060_boundary():
    ships = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    t = _g1_table([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 2.0, 3.0, 4.0], ships)
    r = xphase1.g1_record(t)
    gate = r["gate"]
    assert gate["groups"]["open_sea"]["threshold"] == pytest.approx(5.0)
    assert (gate["kept"], gate["n_units"], gate["kept_fraction_exact"]) == (6, 10, "6/10")
    assert r["verdict"] == "pass" and gate["pass"] is True  # 60% exactly: keeps <= 60% of all units of D
    t2 = _g1_table([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 2.0, 3.0, 5.5], ships)
    assert xphase1.g1_record(t2)["verdict"] == "fail"  # 7 of 10
    assert r["max_kept"] == 0.60 and r["target_smr"] == 0.02 and r["grouping"] == "primary"
    assert r["ship_set"] == "ship" and r["descriptive_never_gates"] is True
    # equal to xcalibrate.g1_policy on the same units
    u, _rows = xcalibrate.units_for(t, "CFAR")
    pol = xcalibrate.g1_policy(u, np.arange(u.n), True)
    assert gate["kept"] == pol["kept"] and gate["groups"]["open_sea"]["smr"] == pol["open_sea"]["smr"]
    assert gate["groups"]["coastal"]["threshold"] == -np.inf  # a group without scorable ship-bearing units


def test_g1_descriptive_forms_never_change_the_verdict():
    ships = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    cf = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 2.0, 3.0, 4.0]
    db_fail = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 5.1, 5.2, 5.3, 5.4]
    r = xphase1.g1_record(_g1_table(cf, ships, db=db_fail))
    assert r["verdict"] == "pass" and r["descriptive"]["ii_db"]["pass"] is False
    cf_fail = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 5.1, 5.2, 5.3, 5.4]
    r2 = xphase1.g1_record(_g1_table(cf_fail, ships, db=cf))
    assert r2["verdict"] == "fail" and r2["descriptive"]["ii_db"]["pass"] is True
    assert r2["descriptive"]["i_marginal"]["groupwise"] is False and r2["gate"]["groupwise"] is True
    assert r2["descriptive"]["ii_db"]["screen"] == "CFAR_DB" and r2["gate"]["screen"] == "CFAR"


def test_g1_uses_the_primary_groups_and_counts_ak_and_no_sea_ship_bearing_units():
    ships = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    cf = [9.0, 2.0, 3.0, 4.0, 10.0, 1.0, 6.0, 7.0, 8.0, 0.5]
    grp = [OPEN] * 5 + [COASTAL] * 5
    r = xphase1.g1_record(_g1_table(cf, ships, group=grp, group_a=[OPEN] * 10))
    assert r["gate"]["kept"] == 6 and r["verdict"] == "pass"  # rule A (one group) would keep 9 of 10
    assert r["gate"]["groups"]["open_sea"]["threshold"] == pytest.approx(9.0)
    assert r["gate"]["groups"]["coastal"]["threshold"] == pytest.approx(1.0)
    assert r["descriptive"]["i_marginal"]["kept"] == 9
    inf = float("inf")
    t = _g1_table([inf, -inf, inf, 5.0, 6.0, 7.0], [2, 1, 0, 1, 1, 0])
    r = xphase1.g1_record(t)
    g = r["gate"]
    assert g["n_ak"] == 2 and g["n_ak_ship_bearing"] == 1 and g["n_no_sea_ship_bearing"] == 1
    assert g["groups"]["open_sea"]["n_scorable_ship_bearing"] == 3  # the no-sea unit counts as a miss (s3)
    assert g["groups"]["open_sea"]["threshold"] == -np.inf  # one miss of three: no finite threshold reaches 0.02


def test_g1_refuses_a_table_that_is_not_d_only():
    t = _g1_table([5.0, 6.0], [1, 0])
    with pytest.raises(ValueError):
        xphase1.g1_record(_full_table(t))


# ------------------------------------------------------------------ 7. verification core


def _write_all(scs, *, chosen="V1"):
    """Write every R1 cache and quicklook of the scenes; return the verification inputs."""
    root, qroot = xrun.cache_root(), xrun.quicklook_root()
    records, qrec, item8, metas = {}, {}, {}, {}
    files = ("src/sarscreen/xphase1.py", "src/sarscreen/xmask.py")
    for s in scs:
        sid, g, val = s["geom"].scene_id, s["geom"], s["val"]
        for kind, (arrays, meta) in s["caches"].items():
            name = xphase1.scene_cache_name(sid, kind)
            prov = xrun.provenance(kind, gate_report_sha256=GATE, files=files)
            records[name] = xrun.write_cache_npz(root / sid / f"{kind}.npz", arrays, meta, provenance=prov,
                                                 record_name=name)
        c = s["caches"]
        for layer, plane in xphase1.quicklook_planes(c["landmask"], c["validity"], c["official"]).items():
            name = xphase1.quicklook_name(sid, layer)
            qrec[name] = xrun.atomic_write_bytes(qroot / f"{sid}_{layer}.png", xphase1.png_bytes(plane))["sha256"]
        fp = xview3.scene_footprint(g)
        item8[sid] = _json(xg0x.item8_logged(_value_counts(g, val), g, val, None, None, xview3.scene_region(fp),
                                             fp).details)
        metas[sid] = c["official"][1]
    d = [s["geom"].scene_id for s in scs]
    labs = {s["geom"].scene_id: s["labels"] for s in scs}
    totals = {"n_rows": sum(x.n for x in labs.values()), "n_errors": 0,
              "n_ships": int(sum(x.sets["ship"].sum() for x in labs.values()))}
    entries = cl.required_caches(d, [], stage="p1", official_unavailable=xphase1.official_unavailable_of(metas, d))
    mods = xrun.module_hashes(files)
    return dict(entries=entries, reader=xphase1.FolderReader(cache_root=root, quicklook_root=qroot), d_order=d,
                chosen=chosen, cache_records=records, quicklook_records=qrec,
                log_records={"c2x": {"kind": "c2x", "variant": chosen, "quicklooks": {"files": dict(qrec)}},
                             "g1": {"kind": "g1"}},
                item8=item8, label_totals=totals, current_modules=mods)


def _verify(inp, **over):
    kw = dict(inp)
    kw.update(over)
    entries, reader = kw.pop("entries"), kw.pop("reader")
    return xphase1.verify_p1(entries, reader, **kw)


@pytest.fixture
def written():
    scs = [_scene("s1", "aligned"), _scene("s2", "misaligned"), _scene("s3", "missing")]
    return scs, _write_all(scs)


def test_verify_p1_passes_on_complete_caches_and_runs_the_assembly_check(written):
    _scs, inp = written
    r = _verify(inp)
    assert r["ok"] is True, r["problems"]
    assert r["problems"] == []
    names = [e.path for e in inp["entries"] if e.form == "file"]
    assert sorted(r["files"]) == sorted(names)
    assert all(st["ok"] for st in r["files"].values())
    asm = r["assembly"]
    assert asm["ok"] is True
    assert tuple(asm["screens"]) == xphase1.ASSEMBLY_SCREENS
    assert tuple(asm["ship_sets"]) == rule_v3.SHIP_SETS
    assert tuple(asm["groupings"]) == xphase1.ASSEMBLY_GROUPINGS
    assert asm["cells"]["800"]["equal_to_cache"] is True
    for cell in (400, 160):
        for sid in inp["d_order"]:
            assert asm["cells"][str(cell)]["per_scene"][sid]["shape"] == [1600 // cell, 2400 // cell]
    assert asm["n_units"] == 15
    assert set(r["records"]) == {"c2x", "g1"} and r["inputs"] == {"ok": True, "stale": {}}


def _break_missing(inp, root):
    (root / "s2" / "groups.npz").unlink()


def _break_truncated(inp, root):
    p = root / "s1" / "labels.npz"
    p.write_bytes(p.read_bytes()[:200])


def _break_hash(inp, root):
    name = xphase1.scene_cache_name("s3", "bmax")
    inp["cache_records"][name] = dict(inp["cache_records"][name], sha256="0" * 64)


def _break_stale(inp, root):
    inp["current_modules"] = dict(inp["current_modules"], **{"src/sarscreen/xmask.py": "1" * 64})


def _break_shape(inp, root):
    sid, kind = "s1", "validity"
    arrays, meta = xrun.read_cache_npz(root / sid / f"{kind}.npz")
    meta.pop("provenance")
    arrays["N"] = arrays["N"][:, :-1]
    (root / sid / f"{kind}.npz").unlink()
    name = xphase1.scene_cache_name(sid, kind)
    inp["cache_records"][name] = xrun.write_cache_npz(root / sid / f"{kind}.npz", arrays, meta,
                                                      provenance=inp["cache_records"][name]["provenance"],
                                                      record_name=name)


def _break_provenance(inp, root):
    name = xphase1.scene_cache_name("s2", "official")
    rec = inp["cache_records"][name]
    inp["cache_records"][name] = dict(rec, provenance=dict(rec["provenance"], gate_report_sha256="d" * 64))


def _break_no_record(inp, root):
    inp["cache_records"].pop(xphase1.scene_cache_name("s1", "cfar_cells"))


def _break_quicklook(inp, root):
    p = xrun.quicklook_root() / "s2_L_V2.png"
    p.write_bytes(p.read_bytes() + b"x")


def _break_score(inp, root):
    sid, kind = "s1", "cfar_cells"
    arrays, meta = xrun.read_cache_npz(root / sid / f"{kind}.npz")
    meta.pop("provenance")
    finite = np.isfinite(arrays["score_CFAR"])
    arrays["score_CFAR"][finite] += 0.5  # internally consistent, but not the recomputation from bmax and L
    (root / sid / f"{kind}.npz").unlink()
    name = xphase1.scene_cache_name(sid, kind)
    inp["cache_records"][name] = xrun.write_cache_npz(root / sid / f"{kind}.npz", arrays, meta,
                                                      provenance=inp["cache_records"][name]["provenance"],
                                                      record_name=name)


def _break_label_totals(inp, root):
    inp["label_totals"] = dict(inp["label_totals"], n_ships=3617)


def _break_item8(inp, root):
    inp["item8"]["s2"] = dict(inp["item8"]["s2"], n_cells=99)


def _break_choice(inp, root):
    inp["chosen"] = "V2"  # the record says V1, the groups and cells were made with V1


def _break_quicklook_plane(inp, root):
    """A valid PNG of another layer, recorded with its own SHA-256: only the plane comparison sees it."""
    qroot = xrun.quicklook_root()
    p = qroot / "s2_L_V2.png"
    data = (qroot / "s2_L_V1.png").read_bytes()
    assert data != p.read_bytes()
    p.unlink()
    name = xphase1.quicklook_name("s2", "L_V2")
    inp["quicklook_records"][name] = xrun.atomic_write_bytes(p, data)["sha256"]


def _break_c2x_record(inp, root):
    inp["log_records"] = dict(inp["log_records"], c2x={"kind": "c2x", "variant": "V3"})


def _break_log_record(inp, root):
    inp["log_records"] = {k: v for k, v in inp["log_records"].items() if k != "g1"}


BREAKS = {"missing": _break_missing, "truncated": _break_truncated, "wrong_hash": _break_hash,
          "stale_provenance": _break_stale, "wrong_shape": _break_shape, "provenance": _break_provenance,
          "no_record": _break_no_record, "quicklook": _break_quicklook, "assembly": _break_score,
          "label_totals": _break_label_totals, "item8": _break_item8, "choice": _break_choice,
          "log_record": _break_log_record, "quicklook_plane": _break_quicklook_plane,
          "c2x_record": _break_c2x_record}


@pytest.mark.parametrize("what", sorted(BREAKS))
def test_verify_p1_catches_each_defect(written, what):
    _scs, inp = written
    BREAKS[what](inp, xrun.cache_root())
    r = _verify(inp)
    assert r["ok"] is False and r["problems"], what


def test_stale_reasons_cover_only_their_kinds_and_new_entries_start_at_the_chain_end(written):
    _scs, inp = written
    m = "src/sarscreen/xmask.py"
    old, new = inp["current_modules"][m], "4" * 64
    inp["current_modules"] = dict(inp["current_modules"], **{m: new})
    labels_only = {m: [{"old_sha256": old, "new_sha256": new, "reason": "label code only", "kinds": ["labels"]}]}
    r = _verify(inp, stale_reasons=labels_only)
    assert r["ok"] is False
    assert r["files"][xphase1.scene_cache_name("s1", "labels")]["stale_accepted"] == [m]
    assert r["files"][xphase1.scene_cache_name("s1", "bmax")]["stale_accepted"] == []
    every = {m: [dict(labels_only[m][0], kinds=list(cl.SCENE_KINDS))]}
    assert _verify(inp, stale_reasons=every)["ok"] is True
    with pytest.raises(ValueError):
        xphase1.stale_check({m: old}, {m: new}, {m: [dict(labels_only[m][0], kinds=["nope"])]}, kind="labels")
    hashes = [("labels", old), ("bmax", old), ("bmax", "5" * 64)]
    assert xphase1.stale_reason_olds(hashes, new, [], ["labels"]) == [old]
    assert xphase1.stale_reason_olds(hashes, new, [], ["bmax"]) == sorted([old, "5" * 64])
    assert xphase1.stale_reason_olds(hashes, new, labels_only[m], ["labels"]) == []
    mid = "6" * 64
    chain = [{"old_sha256": old, "new_sha256": mid, "reason": "first", "kinds": ["bmax"]}]
    assert xphase1.stale_reason_olds(hashes, new, chain, ["bmax"]) == sorted([mid, "5" * 64])


@pytest.mark.parametrize("states", ["AB", "ABC", "ABCB", "ABCBC", "ABCBCB", "ABCBCA", "ABCBCD", "ABAB", "ABABA",
                                    "ABCAC", "ABCDBD", "ABCDBC"])
def test_a_module_may_go_back_and_forth_when_every_change_has_its_reason(states):
    """x_phase1.py stale-reason logs what stale_reason_olds gives; after each change the caches made by any earlier
    state are accepted, and without the last reason the first one is refused"""
    m, kind, chain, made = "src/sarscreen/xcfar.py", "bmax", [], []
    for before, now in zip(states, states[1:]):
        made.append((kind, before))
        olds = xphase1.stale_reason_olds(made, now, chain, [kind])
        missing = xphase1.stale_check({m: states[0]}, {m: now}, {m: list(chain)}, kind)["refused"]
        chain += [{"old_sha256": o, "new_sha256": now, "reason": "no value changed", "kinds": [kind]} for o in olds]
        assert olds == [before] and missing == ([] if now == states[0] else [m])
        for _, h in made:
            assert xphase1.stale_check({m: h}, {m: now}, {m: chain}, kind)["refused"] == [], (h, now)
            assert xphase1.stale_check({m: h}, {m: "Z"}, {m: chain}, kind)["refused"] == [m]


def test_a_reason_counts_only_for_the_changes_after_it():
    """a reason logged before the module reached its old hash explains nothing that came later"""
    m, chain = "a.py", [{"old_sha256": "A", "new_sha256": "B", "reason": "r"},
                        {"old_sha256": "C", "new_sha256": "A", "reason": "r"}]
    assert xphase1.stale_check({m: "C"}, {m: "A"}, {m: chain})["accepted"] == [m]
    assert xphase1.stale_check({m: "C"}, {m: "B"}, {m: chain})["refused"] == [m]


def test_verify_p1_refuses_derived_records_computed_from_other_caches(written):
    _scs, inp = written
    name = xphase1.scene_cache_name("s2", "landmask")
    names = [xphase1.scene_cache_name(s, k) for s in inp["d_order"] for k in ("landmask", "labels")]
    fp = xphase1.inputs_fingerprint(inp["cache_records"], names)
    assert fp[name] == inp["cache_records"][name]["sha256"]
    assert _verify(inp, record_inputs={"c2x": fp})["ok"] is True
    r = _verify(inp, record_inputs={"c2x": dict(fp, **{name: "7" * 64}), "g1": None})
    assert r["ok"] is False and r["inputs"]["stale"] == {"c2x": [name], "g1": ["<no inputs recorded>"]}
    assert any(p.startswith("phase1.c2x: computed from caches that changed since") for p in r["problems"])
    with pytest.raises(ValueError):
        xphase1.inputs_fingerprint(inp["cache_records"], ["cache/xview3/zz/bmax.npz"])


def test_verify_p1_accepts_stale_provenance_only_with_a_logged_reason_chain(written):
    _scs, inp = written
    old = inp["current_modules"]["src/sarscreen/xmask.py"]
    mid, new = "2" * 64, "3" * 64
    inp["current_modules"] = dict(inp["current_modules"], **{"src/sarscreen/xmask.py": new})
    assert _verify(inp)["ok"] is False
    chain = {"src/sarscreen/xmask.py": [{"old_sha256": old, "new_sha256": mid, "reason": "docstring only"},
                                        {"old_sha256": mid, "new_sha256": new, "reason": "comment only"}]}
    r = _verify(inp, stale_reasons=chain)
    assert r["ok"] is True, r["problems"]
    st = r["files"][xphase1.scene_cache_name("s1", "bmax")]
    assert st["stale"] == ["src/sarscreen/xmask.py"] and st["stale_accepted"] == ["src/sarscreen/xmask.py"]
    broken = {"src/sarscreen/xmask.py": chain["src/sarscreen/xmask.py"][:1]}
    assert _verify(inp, stale_reasons=broken)["ok"] is False
    assert xphase1.stale_check({"a.py": "1" * 64}, {"a.py": None}, {}) == {
        "stale": ["a.py"], "accepted": [], "refused": ["a.py"]}
    with pytest.raises(ValueError):  # a reason must be given in words
        xphase1.stale_check({"a.py": "1" * 64}, {"a.py": "2" * 64},
                            {"a.py": [{"old_sha256": "1" * 64, "new_sha256": "2" * 64, "reason": ""}]})


def test_verify_p1_refuses_entries_outside_round_r1(written):
    _scs, inp = written
    d = inp["d_order"]
    with pytest.raises(ValueError):
        _verify(inp, entries=cl.required_caches(d, d[1:], stage="all"))


def test_assembly_check_rebuilds_the_unit_table_and_every_unit_set():
    scs = [_scene("s1", "aligned"), _scene("s2", "misaligned"),
           _scene("s3", "aligned", conf=["HIGH", "LOW", "MEDIUM", "HIGH", "HIGH", "HIGH"],
                  vessel=["True", "True", "False", "", "True", "True"])]
    by = {s["geom"].scene_id: s["caches"] for s in scs}
    r = xphase1.assembly_check(by, ["s1", "s2", "s3"], "V1")
    assert r["ok"] is True, r["problems"]
    t = xphase1.d_unit_table(by, ["s1", "s2", "s3"], "V1")
    for screen in xphase1.ASSEMBLY_SCREENS:
        u, rows = xcalibrate.units_for(t, screen)
        assert r["screens"][screen]["n_units"] == u.n == t.n_units
        assert r["screens"][screen]["n_ak"] == int(u.ak.sum())
    for s in rule_v3.SHIP_SETS:
        total = sum(int(x["labels"].sets[s].sum()) for x in scs)
        assert r["ship_sets"][s]["n_in_units"] == total == r["ship_sets"][s]["n_label_rows"]
    assert r["ship_sets"]["ship_low"]["n_in_units"] > r["ship_sets"]["ship"]["n_in_units"] - 1
    for g in xphase1.ASSEMBLY_GROUPINGS:
        assert sum(r["groupings"][g].values()) == t.n_units
    assert r["rule_b"]["scenes_primary"] == ["s1", "s3"] and r["rule_b"]["scenes_not_primary"] == ["s2"]
    for cell in (400, 160):
        c = r["cells"][str(cell)]
        assert c["finite_scorable"] is True
        assert all(v["shape"] == [1600 // cell, 2400 // cell] for v in c["per_scene"].values())
    # a groups cache whose f_land does not follow the chosen mask fails the assembly check
    a, m = by["s1"]["groups"]
    bad = dict(by)
    bad["s1"] = dict(by["s1"], groups=(dict(a, f_land=xmask.land_fraction(scs[0]["masks"]["V2"].L, scs[0]["geom"])), m))
    assert xphase1.assembly_check(bad, ["s1", "s2", "s3"], "V1")["ok"] is False


@pytest.mark.parametrize("chosen", VARIANTS)
def test_pass_b_compute_takes_the_land_mask_of_the_chosen_variant(chosen):
    """Pass B steps 2 and 4 (review completeness F5, mutation D13): xp1cache.pass_b_compute reads L of the chosen
    variant from the landmask cache; its groups and cell scores equal a direct computation with that L, and the
    three variants differ in this scene."""
    from sarscreen import xp1cache
    sc = _scene(land=(28, 34, 40))
    geom, masks = sc["geom"], sc["masks"]
    pb = xp1cache.pass_b_compute(geom, sc["caches"], chosen, sc["bathy"], sc["contours"], {})
    assert np.array_equal(pb.L, masks[chosen].L)
    built = xp1cache.pass_b_caches(geom, pb, chosen, sc["rec7"].official)
    direct = {}
    for v in VARIANTS:
        cf = xcfar.cfar_cells(sc["bmax"], masks[v].L, sc["val"].N, geom)
        direct[v] = xphase1.cfar_cells_cache(geom, cf, variant=chosen)[0]
    for name, arr in built["cfar_cells"][0].items():
        assert np.array_equal(arr, direct[chosen][name]), name
    for v in VARIANTS:
        if v != chosen:
            assert not np.array_equal(direct[v]["n_sea"], direct[chosen]["n_sea"])
    gr = xmask.scene_groups(geom, masks[chosen].L, sc["bathy"], sc["contours"])
    for name, arr in xphase1.groups_cache(geom, gr, variant=chosen, official=sc["rec7"].official)[0].items():
        assert np.array_equal(arr, built["groups"][0][name]), name
    with pytest.raises(ValueError):
        xp1cache.pass_b_compute(geom, sc["caches"], "V4", sc["bathy"], sc["contours"], {})


def _tiny_table(cfar, ships, *, group, low=None):
    """A one-scene D-only unit table of one row of units (CFAR scores, primary ships, LOW-inclusive ships)."""
    sc = np.asarray(cfar, dtype=np.float64).reshape(1, -1)
    n = sc.shape[1]
    sh = np.asarray(ships, dtype=np.int64).reshape(1, n)
    lo = sh if low is None else np.asarray(low, dtype=np.int64).reshape(1, n)
    grp = np.asarray(group, np.int8).reshape(1, n)
    per = {"unit_mask": np.ones((1, n), bool), "rblock_raw": np.arange(n).reshape(1, n) // 5, "group": grp,
           "group_a": grp.copy(), "group_contour": None, "ak": np.isposinf(sc), "no_sea": np.isneginf(sc),
           "f_land": np.zeros((1, n)), "f_off": np.zeros((1, n)),
           "n_ships": {"ship": sh, "object": lo, "ship_low": lo, "manual": 0 * sh},
           "scores": {"CFAR": sc, "CFAR_DB": sc.copy()}}
    return xcalibrate.build_d_unit_table(["s1"], {"s1": per}, {"s1": "Adriatic"}, {"s1": False})


def test_the_g1_verdict_is_the_gate_even_when_form_i_passes():
    """Rule section 12 (mutation M15b): forms (i) and (ii) are descriptive and never gate. Open sea: ships at 9
    and 10 (t = 9 keeps 2 of its 4 units); coastal: no ship-bearing unit, kept whole (6). The gate keeps 8 of
    10 (fail); form (i), one pooled group, t = 9 keeps 2 of 10 (pass)."""
    open_sea, coastal = rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL
    r = xphase1.g1_record(_tiny_table([9.0, 10.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 1] + [0] * 8,
                                      group=[open_sea] * 4 + [coastal] * 6))
    assert r["gate"]["pass"] is False and r["descriptive"]["i_marginal"]["pass"] is True
    assert r["verdict"] == "fail"


def test_item15_counts_the_primary_ship_set():
    """Rule section 12 item 15 (mutation E15): n_u is the primary set "ship"; a LOW vessel is not counted."""
    t = _tiny_table([5.0, -np.inf, -np.inf, 2.0], [1, 1, 0, 0], group=[rule_v3.GROUP_OPEN] * 4, low=[1, 2, 1, 0])
    rec = xphase1.item15_record(t)
    assert rec["item15"]["details"]["per_group"]["open_sea"]["ships"] == 1


# ------------------------------------------------------------------ module rails


@pytest.mark.parametrize("module", ["xphase1", "xp1cache"])
def test_xphase1_is_pure_and_imports_no_script_or_learning_package(module):
    src = (Path(xphase1.__file__).parent / f"{module}.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            imported.add((n.module or "").split(".")[0])
    assert not imported & {"torch", "torchvision", "ultralytics", "x_g0x", "x_holds", "x_download", "x_cachelist",
                           "x_draw", "x_lists", "subprocess", "shutil", "tarfile"}
    calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
             for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not calls & {"open", "locate_scene", "read_headers", "decode_scene", "load_bathymetry", "open_gate",
                        "read_label_file", "read_contours_from_archive", "read_contour_file", "write_cache_npz",
                        "atomic_write_bytes", "save_cache", "unlink", "rename", "replace", "mkdir", "write_bytes",
                        "write_text"}
    assert src.isascii() and "\u2014" not in src and "\u2013" not in src and "http" not in src
    for fn in xroot.LOADERS:
        assert not fn.startswith(f"sarscreen.{module}")


def test_folder_reader_maps_the_cache_list_names_and_keeps_the_test_rail(tmp_path):
    r = xphase1.FolderReader(cache_root=tmp_path / "c", quicklook_root=tmp_path / "q")
    assert r.path("cache/xview3/s1/bmax.npz") == tmp_path / "c" / "s1" / "bmax.npz"
    assert r.path("cache/xview3_quicklooks/s1_N.png") == tmp_path / "q" / "s1_N.png"
    for bad in ("logs/x.json", "cache/xview3/../x.npz", "/abs/cache/xview3/a.npz", "cache/xview3"):
        with pytest.raises(ValueError):
            r.path(bad)
    assert r.exists("cache/xview3/s1/bmax.npz") is False
    real = xphase1.FolderReader(cache_root=xrun.REAL_PROJECT / "cache" / "xview3",
                                quicklook_root=xrun.REAL_PROJECT / "cache" / "xview3_quicklooks")
    with pytest.raises(xrun.ProjectPathRefused):  # the test rail: no project path while a test runs
        real.exists("cache/xview3/s1/bmax.npz")
    with pytest.raises(TypeError):
        xphase1.FolderReader(tmp_path, tmp_path)  # explicit keyword roots, no default


def test_required_test_files_include_this_file():
    assert "tests/test_xphase1.py" in xroot.PHASE1_TEST_FILES
    assert "tests/test_xphase1.py" in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))
