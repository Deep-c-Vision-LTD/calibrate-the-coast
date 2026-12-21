"""The producer of the T scene caches and the D fine-cell caches (sarscreen.xp2cache; code round R4b of
xview3_dev/PHASE2_PLAN.md, P2-04; INTERFACES.md section 20.4).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 3, 4, 11 exploratory 2, 12 G0-X items 7 and 8, and 14 C-X3) and the
author decisions DEC9 (variant V1) and DEC22 items 1, 14 and 15 (a) and (b).

Synthetic scenes only (tests/_xsynth.py), written under a temporary data root and read behind a synthetic gate; every
expected value comes from the synthetic planes and direct calls of the library functions, not from the module under
test. Caches go to the temporary roots of tests/conftest.py. No log, no label file, no real path.
"""

from __future__ import annotations

import ast
import dataclasses
import gc
import os
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import _xsynth as xs
import x_cachelist as cl
import x_tcachelist as tcl
from _xstandin import run_child
from sarscreen import (rule_v3, rule_v4, seamask, xcfar, xg0x, xmask, xp1cache, xp2cache, xp2run, xphase1, xroot,
                       xrun, xview3)

GATE = "d" * 64
SHAS = {k: format(i, "x") * 64 for i, k in enumerate(("geometry", "validity", "landmask", "bmax"), start=1)}
H, W, LAND = 1000, 2100, 304  # padded to 1600 x 2400: 2 x 3 units, 100 x 150 blocks (never a square grid)
NEW_KINDS = ("landmask", "cfar_cells_400", "cfar_cells_160", "sea")
#: scene -> (write_scene options, contour column, the C-X3 reason it gives); t_open: no land in the bathymetry and a
#: shoreline member without a contour (column None), which is a valid member and no C-X3 scene (rule section 14)
SCENES = {"t_b": ({}, W - LAND, None), "t_missing": ({"with_bathy": False}, W - LAND, "missing"),
          "t_far": ({}, 300, "misaligned"), "t_extent": ({"bathy_margin": -3}, W - LAND, "extent"),
          "t_open": ({"land_boundary_x": np.inf}, None, None)}


# ------------------------------------------------------------------ synthetic scenes


def _planes(seed=3):
    """Land in the last 304 columns, an island of 12 x 12 blocks (V1 keeps it, the 256-block minimum of V3 does not),
    an island bright in VV only (land in V1, not in V2), a no-data wedge and a unit (2, 3) without a valid pixel."""
    p = xs.make_planes(H, W, seed=seed, land_cols=LAND, wedge_cols=60)
    rng = np.random.default_rng(seed)
    p["vv"][320:512, 320:512] = 5.0 + rng.normal(0.0, 1.0, (192, 192))
    p["vh"][320:512, 320:512] = -2.0 + rng.normal(0.0, 1.0, (192, 192))
    p["vv"][640:896, 200:456] = 15.0
    p["vv"][800:, 1600:] = p["vh"][800:, 1600:] = xs.NODATA
    return p


class Scene(NamedTuple):
    synth: object
    files: object
    infos: dict
    geom: object
    contours: list
    gate: object

    def run(self, **kw):
        return xp2cache.pass_t_compute(self.files, self.infos, self.geom, self.contours, gate=self.gate, **kw)


def _scene(root, split, sid, contour_col, **kw):
    synth = xs.write_scene(root, split, sid, H=H, W=W, land_cols=LAND, **kw)
    gate = xroot.synthetic_gate(root)
    files = xview3.locate_scene(root, split, sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    rows = np.arange(0, H, 25, dtype=np.float64)
    contours = [] if contour_col is None else [np.column_stack([rows, np.full(rows.shape, float(contour_col))])]
    return Scene(synth, files, infos, xview3.scene_geometry(infos["vv"], sid, split), contours, gate)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The five T scenes, one D scene with the planes of t_b, and what pass_t_compute gives for each T scene."""
    root = tmp_path_factory.mktemp("xp2cache_data")
    scenes = {sid: _scene(root, "public", sid, col, planes=_planes(), **kw) for sid, (kw, col, _) in SCENES.items()}
    scenes["d_1"] = _scene(root, "validation", "d_1", W - LAND, planes=_planes())
    return scenes, {sid: scenes[sid].run() for sid in SCENES}


def _direct(sc: Scene):
    """(validity, V1 mask, bmax, groups, cells) from the synthetic planes with direct calls (no decode, no xp2cache)."""
    vv, vh = sc.synth.expected()
    val = xview3.validity_grid(vv, sc.geom)
    A = xmask.grey_values(xview3.block_sums([vv, vh], (0.5, 0.5), sc.geom), val.valid_count)
    masks = [xmask.land_mask_v4(A, val.N, "V1", workers=w, fill_index=xmask.nearest_valid_index(val.N),
                                valid_count=val.valid_count) for w in (1, 4)]
    bmax = xcfar.block_max_x3(vv, vh, sc.geom)
    bathy = xview3.load_bathymetry(sc.files, sc.infos, gate=sc.gate)
    gr = xmask.scene_groups(sc.geom, masks[0].L, bathy, sc.contours, bathy_info=sc.infos.get("bathymetry"),
                            vv_info=sc.infos["vv"])
    cells = {c: xcfar.cfar_cells(bmax, masks[0].L, val.N, sc.geom, cell=None if c == 800 else c)
             for c in (800, 400, 160)}
    return val, masks, bmax, gr, cells


def _same(a, b) -> bool:
    """Exact equality of arrays (dtype included), dataclasses, mappings and sequences; NaN equals NaN."""
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if dataclasses.is_dataclass(a):
        return type(a) is type(b) and all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, Mapping):
        return isinstance(b, Mapping) and set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b or (a != a and b != b))


def _spy(monkeypatch, owner, name) -> list:
    """Every call of owner.name from now on, as (args, kwargs, result)."""
    real, calls = getattr(owner, name), []

    def wrapped(*a, **k):
        out = real(*a, **k)
        calls.append((a, k, out))
        return out

    monkeypatch.setattr(owner, name, wrapped)
    return calls


def _project(tmp_path) -> Path:
    """A copy of the 18 producers (a stand-in for a driver that does not exist yet) for xp2run.p2_provenance."""
    proj = tmp_path / "proj"
    for f in xp2run.P2_PRODUCERS:
        src, dst = xroot.PROJECT.joinpath(*f.split("/")), proj.joinpath(*f.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes() if src.is_file() else f.encode())
    return proj


# ------------------------------------------------------------------ constants


def test_kinds_cells_and_names_equal_the_frozen_lists():
    """INTERFACES.md section 20.4 and sheet S2: the kinds of x_tcachelist, the four D inputs of DEC22 item 15 (b), the
    cells of rule section 11 exploratory 2, the variant of DEC9 and the decode arguments of pass A."""
    assert xp2cache.T_SCENE_KINDS == tcl.T_SCENE_KINDS and xp2cache.D_CELL_KINDS == tcl.D_CELL_KINDS
    assert xp2cache.D_CELL_INPUT_KINDS == ("geometry", "validity", "landmask", "bmax")
    assert set(xp2cache.D_CELL_INPUT_KINDS) <= set(cl.SCENE_KINDS)
    assert xp2cache.R1_LAYOUT_KINDS == ("geometry", "validity", "official", "groups", "bmax", "cfar_cells")
    assert set(xp2cache.R1_LAYOUT_KINDS) | set(NEW_KINDS) == set(xp2cache.T_SCENE_KINDS)
    assert xp2cache.FINE_CELLS == (400, 160) == rule_v3.CELL_SIZE_ABLATION_PX == xphase1.ABLATION_CELLS
    assert xp2cache.D_CELL_KINDS == tuple(f"cfar_cells_{c}" for c in xp2cache.FINE_CELLS)
    assert xp2cache.LAYOUT_T == "xphase2 R4 layout 1" != xp1cache.LAYOUT and xp2cache.CHOSEN == "V1"
    assert dict(xp2cache.T_DECODE_KWARGS) == {"vv_only": False, "threads_per_band": 1, "count_values": True,
                                              "concurrent": True}
    assert xp2cache.STRIP_CHECK_ROWS == (1600, 800)


# ------------------------------------------------------------------ pass_t_compute: equalities


def test_v1_mask_equals_direct_calls_for_workers_1_and_4_and_the_d_route(world):
    """The plan's first equality: the V1 mask (L, N, A_m and the item 8 record) equals land_mask_v4 called directly
    with the shared fill index for 1 and 4 workers, and the V1 mask that pass A computed for D on the same planes. The
    scene has power: V2 and V3 give other masks."""
    scenes, tcs = world
    for sid in SCENES:
        val, masks, _, _, _ = _direct(scenes[sid])
        tc = tcs[sid]
        assert _same(tc.validity, val) and _same(tc.mask, masks[0]) and _same(tc.mask, masks[1]), sid
        assert tc.item8_records == {"V1": masks[0].log_record()}
    dec = xview3.decode_scene(scenes["d_1"].files, scenes["d_1"].infos, gate=scenes["d_1"].gate,
                              **xp1cache.DECODE_KWARGS)
    d = xp1cache.scene_masks(dec, xp1cache.scene_validity(dec, scenes["d_1"].geom), scenes["d_1"].geom)
    assert _same(tcs["t_b"].mask, d["V1"]) and _same(tcs["t_b"].value_counts, dec.value_counts)
    assert len({d[v].L.tobytes() for v in ("V1", "V2", "V3")}) == 3 and min(d[v].n_land for v in d) > 0
    rec = tcs["t_b"].item8_records["V1"]
    assert rec["n_filled"] > 0 and rec["n_partial"] > 0 and rec["c1"] is False


@pytest.mark.parametrize("sid", SCENES)
def test_groups_bmax_cells_and_item7_equal_direct_calls(world, sid):
    """The plan's equalities on rule-B scenes (one with an empty shoreline member) and on C-X3 scenes ("missing",
    "misaligned", "extent"): block maxima, groups and the cell grids at 800, 400 and 160 px from the synthetic planes;
    item 7 as pass A recomputes it."""
    sc, tc = world[0][sid], world[1][sid]
    val, masks, bmax, gr, cells = _direct(sc)
    assert _same(tc.bmax, bmax) and _same(tc.groups, gr)
    assert list(tc.cells) == [800, 400, 160] and _same(tc.cells, cells)
    bathy = xview3.load_bathymetry(sc.files, sc.infos, gate=sc.gate)
    rec7 = xp1cache.item7_of_scene(sc.geom, bathy, sc.contours, sc.infos,
                                   xview3.owi_value_counts(sc.files, sc.infos, gate=sc.gate))
    assert _same(tc.rec7, rec7)
    reason = SCENES[sid][2]
    assert (tc.rec7.cx3, tc.rec7.cx3_reason) == (tc.groups.cx3, tc.groups.cx3_reason) == (reason is not None, reason)
    assert tc.geom == sc.geom and tc.contours is sc.contours


def test_one_v1_call_per_scene_with_one_fill_index(world, monkeypatch):
    """The plan's spy: exactly one land_mask_v4 call per T scene, variant "V1", c1 False, 4 workers (rule section 8.9)
    and the fill index computed once from N."""
    sc = world[0]["t_b"]
    calls = _spy(monkeypatch, xmask, "land_mask_v4")
    fills = _spy(monkeypatch, xmask, "nearest_valid_index")
    sources = _spy(monkeypatch, xmask, "variant_source")
    groups = _spy(monkeypatch, xmask, "scene_groups")
    tc = sc.run()
    (args, kw, out), = calls
    assert args[2] == "V1" and kw["c1"] is False and kw["workers"] == 4 == rule_v3.LANDMASK_MEDIAN_WORKERS
    assert len(fills) == 1 and np.array_equal(fills[0][0][0], tc.validity.N) and kw["fill_index"] is fills[0][2]
    assert tc.mask is out and [(a, k) for a, k, _ in sources] == [(("V1",), {"vv_only": False})]
    (args, kw, out), = groups  # the groups of that mask, with both reader headers (the entry 21 stop names them)
    assert args[1] is tc.mask.L and tc.groups is out
    assert kw == {"bathy_info": sc.infos["bathymetry"], "vv_info": sc.infos["vv"]}


def test_vv_only_comes_from_the_caller_and_never_gives_a_result(world, monkeypatch):
    """DEC22 item 14: vv_only is the C1 record's, passed on to the decode and to variant_source, not hard-coded. True
    (C1 in force, which the driver stops on before) ends in a ValueError, and a value that is no bool is refused
    before anything is decoded."""
    sc = world[0]["t_b"]
    sources = _spy(monkeypatch, xmask, "variant_source")
    decodes = _spy(monkeypatch, xview3, "decode_scene")
    with pytest.raises(ValueError, match="contingent C1"):
        sc.run(vv_only=True)
    assert [k["vv_only"] for _, k, _ in decodes] == [True] and [k["vv_only"] for _, k, _ in sources] == [True]
    for bad in (None, 0, "no"):
        with pytest.raises(TypeError):
            sc.run(vv_only=bad)
    assert len(decodes) == 1


def test_decode_is_that_of_pass_a_in_concurrent_threads(world, monkeypatch):
    decodes = _spy(monkeypatch, xview3, "decode_scene")
    world[0]["t_b"].run()
    (_, kw, _), = decodes
    assert kw.pop("gate") is world[0]["t_b"].gate and kw == {**xp1cache.DECODE_KWARGS, "concurrent": True}


def test_planes_are_released_before_the_bathymetry_is_read(world, monkeypatch):
    """R16 of the R4b sheet: both decoded planes are dead when steps 6 to 10 start; the strip maxima come first."""
    sc, refs, seen = world[0]["t_b"], [], []
    real_decode, real_bathy = xview3.decode_scene, xview3.load_bathymetry

    def decode(*a, **k):
        dec = real_decode(*a, **k)
        refs.extend((weakref.ref(dec.vv), weakref.ref(dec.vh)))
        return dec

    def bathymetry(*a, **k):
        seen.append([r() is None for r in refs])
        return real_bathy(*a, **k)

    monkeypatch.setattr(xview3, "decode_scene", decode)
    monkeypatch.setattr(xview3, "load_bathymetry", bathymetry)
    gc.disable()  # released by the code, not by a collection that happens to run
    try:
        sc.run(strip=True)
    finally:
        gc.enable()
    assert seen == [[True, True]]


def test_strip_maxima_only_when_asked_and_never_cached(world, monkeypatch):
    """Plan step 14 (A13): the 800-row strip maxima are computed for the strip check only; the cached ones come from
    1,600-row strips with the halo and the threads that their metadata name, and the caches of a scene are
    byte-identical with and without the check."""
    sc, plain = world[0]["t_b"], world[1]["t_b"]
    runs = _spy(monkeypatch, xcfar, "block_max_x3")
    tc = sc.run(strip=True)
    assert [k["strip_rows"] for _, k, _ in runs] == [1600, 800]
    assert all(k["halo"] == 32 and k["workers"] == 10 for _, k, _ in runs)
    assert tc.bmax is runs[0][2] and tc.strip_bmax is runs[1][2] and plain.strip_bmax is None
    chk = xphase1.strip_check(tc.bmax, tc.strip_bmax, strip_rows=xp2cache.STRIP_CHECK_ROWS)
    assert chk["strip_rows"] == [1600, 800] and chk["possible_implementation_error"] is False
    a, b = xp2cache.pass_t_caches(tc), xp2cache.pass_t_caches(plain)
    assert [a["bmax"][1][k] for k in ("strip_rows", "halo", "workers")] == [1600, 32, 10]
    for kind in a:
        assert xp1cache.npz_bytes(*a[kind]) == xp1cache.npz_bytes(*b[kind]), kind
    stages = ["decode", "validity", "landmask", "bmax", "item7", "groups", "cells"]
    assert list(plain.seconds) == stages and list(tc.seconds) == stages[:4] + ["strip"] + stages[4:]
    assert all(type(v) is float and v >= 0 for v in tc.seconds.values())


def test_refusals_and_stops_of_the_compute_reach_the_caller(world, monkeypatch):
    """A D scene is refused (item 8 logs every variant there); an undecidable bathymetry CRS stays the entry 21 stop
    (xmask.CrsUndecided) and an item 7 stop its ValueError, for the driver to record; no contour list is refused."""
    scenes = world[0]
    with pytest.raises(ValueError, match="T scenes only"):
        scenes["d_1"].run()
    sc = scenes["t_b"]
    infos = dict(sc.infos, bathymetry=dataclasses.replace(sc.infos["bathymetry"], epsg=None))
    with pytest.raises(xmask.CrsUndecided):
        sc._replace(infos=infos).run()
    with pytest.raises(ValueError, match="A2"):
        sc._replace(contours=None).run()
    stop = xg0x.G0XResult(7, False, "stop", {"reason": "synthetic"})
    monkeypatch.setattr(xg0x, "item7_ancillary", lambda *a, **k: stop)
    with pytest.raises(ValueError, match="^G0-X item 7 stops"):
        sc.run()


def test_scene_without_a_valid_pixel(tmp_path):
    """Every block in N: no fill index (nearest_valid_index would raise), L empty for the reason of rule section 3, no
    unit, every cell of every size no-sea with score -inf, and all ten caches build without NaN."""
    p = xs.make_planes(H, W, seed=0)
    p["vv"][:] = p["vh"][:] = xs.NODATA
    tc = _scene(tmp_path, "public", "t_void", 10, planes=p).run()
    assert tc.validity.N.all() and tc.mask.empty_reasons == ("no block outside N",) and not tc.validity.unit_mask.any()
    for cf in tc.cells.values():
        assert cf.no_sea.all() and all(np.isneginf(s).all() for s in cf.scores.values())
    for kind, (arrays, _) in xp2cache.pass_t_caches(tc).items():
        assert not any(np.isnan(a).any() for a in arrays.values() if a.dtype.kind == "f"), kind


# ------------------------------------------------------------------ the caches


def test_fine_grids_have_their_own_shape_and_no_nan(world):
    """Cells of 400 and 160 px on the padded grid (1600 x 2400: 4 x 6 and 10 x 15), the visible blocks on the block
    grid; the verify rule of DEC22 item 15 (a): +inf exactly at AK cells, -inf exactly at no-sea cells (the 800 px unit
    without a valid pixel included, at every size), finite elsewhere, no NaN."""
    caches = xp2cache.pass_t_caches(world[1]["t_b"])
    n_ak = 0
    for kind, px, (r, c) in (("cfar_cells", 800, (2, 3)), ("cfar_cells_400", 400, (4, 6)),
                             ("cfar_cells_160", 160, (10, 15))):
        a, m = caches[kind]
        assert m["cell_px"] == px and m["variant"] == "V1" and m["statistics"] == ["max", "vv", "vh", "db"]
        assert a["visible"].shape == (100, 150)
        for k in ("n_sea", "n_vis", "ak", "no_sea", *(f"score_{s}" for s in xp1cache.SCORE_KEYS)):
            assert a[k].shape == (r, c), (kind, k)
        assert np.array_equal(a["ak"], seamask.always_keep(a["n_sea"], a["n_vis"]))
        assert np.array_equal(a["no_sea"], a["n_sea"] == 0) and a["no_sea"][r // 2:, 2 * c // 3:].all()
        n_ak += int(a["ak"].sum())
        for s in xp1cache.SCORE_KEYS:
            x = a[f"score_{s}"]
            assert np.array_equal(np.isposinf(x), a["ak"]) and np.array_equal(np.isneginf(x), a["no_sea"])
            assert np.isfinite(x[~a["ak"] & ~a["no_sea"]]).all()
    assert n_ak > 0
    assert caches["cfar_cells_400"][1]["inputs"] is None and caches["cfar_cells_160"][1]["inputs"] is None


@pytest.mark.parametrize("sid", SCENES)
def test_caches_in_order_with_their_layouts_round_trip(world, sid, tmp_path):
    """pass_t_caches: the ten kinds in T_SCENE_KINDS order, no label cache; the six R1 kinds pass the phase-1 check
    unchanged; each is written by xrun.write_cache_npz with xp2run.p2_provenance (18 producers) and read back equal,
    and the readers return what was computed. S-SEA is 1 - f_land; S-SEA-O is 1 - f_off, or absent with the marker for
    a C-X3 scene (rule sections 4 and 14)."""
    geom, tc = world[0][sid].geom, world[1][sid]
    built = xp2cache.pass_t_caches(tc)
    assert tuple(built) == tcl.T_SCENE_KINDS and "labels" not in built
    proj, back = _project(tmp_path), {}
    for kind, (arrays, meta) in built.items():
        want = xp1cache.LAYOUT if kind in xp2cache.R1_LAYOUT_KINDS else xp2cache.LAYOUT_T
        assert (meta["cache_kind"], meta["layout"], meta["scene_id"], meta["rule_version"]) == (
            kind, want, sid, rule_v4.RULE_VERSION)
        path = xp2run.t_cache_root() / sid / f"{kind}.npz"
        prov = xp2run.p2_provenance(kind, gate_report_sha256=GATE, project=proj)
        out = xrun.write_cache_npz(path, arrays, meta, provenance=prov, record_name=tcl.t_cache_path(sid, kind))
        assert set(out["provenance"]["modules"]) == set(xp2run.P2_PRODUCERS)
        a, m = back[kind] = xrun.read_cache_npz(path)
        assert _same(a, arrays) and m.pop("provenance") == prov and m == xrun.jsonable(meta)
        assert not any(np.isnan(x).any() for x in a.values() if x.dtype.kind == "f"), kind
        if kind in xp2cache.R1_LAYOUT_KINDS:
            assert xphase1.check_cache(kind, a, m, geom) == [], kind
    assert xp1cache.geometry_from_cache(*back["geometry"]) == geom and geom.split == "public"
    assert back["geometry"][1]["split"] == "public"
    assert back["validity"][1]["value_counts"] == xp1cache._plain(tc.value_counts)
    val, bmax = xp1cache.validity_from_cache(back["validity"][0]), xp1cache.bmax_from_cache(back["bmax"][0])
    assert _same(val, tc.validity) and _same(bmax, tc.bmax)
    assert _same(xp1cache.contours_from_cache(back["official"][0]), world[0][sid].contours)
    assert _same(xp1cache.official_from_cache(back["official"][0]), tc.rec7.official)
    assert _same(xp1cache.group_result_from_cache(back["groups"], back["official"]), tc.groups)
    assert _same(xp1cache.cfar_result_from_cache(back["cfar_cells"], back["bmax"], tc.mask.L, val.N), tc.cells[800])
    a, m = back["landmask"]
    assert list(a) == ["L_V1"] and (m["variants"], m["chosen"], m["c1"]) == (["V1"], "V1", False)
    assert m["item8_masks"] == xp1cache._plain({"V1": tc.mask.log_record()})
    assert m["item8_masks"]["V1"]["n_land"] == int(a["L_V1"].sum()) > 0
    assert _same(xp2cache.landmask_t_from_cache(a, m, geom), tc.mask.L)
    for c in (400, 160):
        fc = xp2cache.fine_cells_from_cache(*back[f"cfar_cells_{c}"], geom)
        assert fc.cell == c and set(fc.scores) == set(xp1cache.SCORE_KEYS)
        assert all(_same(getattr(fc, f), getattr(tc.cells[c], f)) for f in fc._fields if f != "cell")
    sea, sea_o = xp2cache.sea_from_cache(*back["sea"], geom)
    assert _same(sea, 1.0 - tc.groups.f_land) and sea.min() < 1.0
    reason, m = SCENES[sid][2], back["sea"][1]
    if reason is None:
        assert _same(sea_o, 1.0 - tc.groups.f_off) and not _same(sea_o, sea)
        assert (m["cx3"], m["f_off_status"]) == (False, "computed")
        if sid == "t_open":
            assert tc.contours == [] and tc.groups.alignment.reason == "no_vertex_no_boundary"
            assert (sea_o == 1.0).all()
    else:
        assert sea_o is None and list(back["sea"][0]) == ["s_sea"]
        assert (m["cx3"], m["f_off_status"]) == (True, "unavailable_cx3")
    gm = back["groups"][1]
    assert gm["variant"] == "V1" and gm["cx3_reason"] == reason and gm["f_off_status"] == m["f_off_status"]
    assert gm["group_b_status"] == {None: "primary", "missing": "unavailable"}.get(reason, "not_primary")


def test_a_scene_that_cannot_be_cached_gives_no_cache(world):
    """Everything is built before anything is written: one quantity out of form and pass_t_caches raises."""
    tc = world[1]["t_b"]
    with pytest.raises(ValueError, match="official land"):
        xp2cache.pass_t_caches(tc._replace(rec7=world[1]["t_missing"].rec7))
    with pytest.raises(ValueError, match="cfar_cells_160"):
        xp2cache.pass_t_caches(tc._replace(cells={**tc.cells, 160: tc.cells[400]}))


def _edited(cache, *, arrays=None, meta=None, drop=()):
    a, m = cache
    return {k: v for k, v in {**a, **(arrays or {})}.items() if k not in drop}, {**m, **(meta or {})}


def test_landmask_t_cache_and_its_reader_refuse_other_masks(world):
    """The only variant on T is V1 (rule section 3, C2-X; section 12 item 8): another variant, a D scene, a C1 mask or
    a mask without n_partial is refused by the builder; a D cache (three variants, phase-1 layout) by the reader."""
    sc, tc, d = world[0]["t_b"], world[1]["t_b"], world[0]["d_1"]
    val = tc.validity
    A = np.where(tc.mask.L, 200.0, 40.0)
    masks = {v: xmask.land_mask_v4(A, val.N, v, valid_count=val.valid_count) for v in ("V1", "V2", "V3")}
    assert xp2cache.landmask_t_cache(sc.geom, masks["V1"])[0].keys() == {"L_V1"}
    for bad in (masks["V2"], masks["V3"], masks, xmask.land_mask_v4(A, val.N, "V1"),
                xmask.land_mask_v4(A, val.N, "V1", c1=True, valid_count=val.valid_count)):
        with pytest.raises(ValueError):
            xp2cache.landmask_t_cache(sc.geom, bad)
    with pytest.raises(ValueError):
        xp2cache.landmask_t_cache(d.geom, masks["V1"])
    with pytest.raises(ValueError, match="L_V1"):
        xp2cache.landmask_t_cache(sc.geom, dataclasses.replace(masks["V1"], L=masks["V1"].L[:50]))
    with pytest.raises(ValueError, match="metadata"):
        xp2cache.landmask_t_from_cache(*xp1cache.landmask_cache(d.geom, masks, c1=False), d.geom)
    good = xp2cache.landmask_t_cache(sc.geom, tc.mask)
    L = good[0]["L_V1"]
    for edit in (dict(meta={"variants": ["V1", "V3"]}), dict(meta={"chosen": "V3"}), dict(meta={"c1": True}),
                 dict(meta={"scene_id": "t_x"}), dict(meta={"layout": xp1cache.LAYOUT}),
                 dict(meta={"cache_kind": "sea"}), dict(meta={"rule_version": "3.0"}), dict(arrays={"L_V3": L}),
                 dict(drop=("L_V1",)), dict(arrays={"L_V1": L.astype(np.int8)}), dict(arrays={"L_V1": L[:50]})):
        with pytest.raises(ValueError):
            xp2cache.landmask_t_from_cache(*_edited(good, **edit), sc.geom)


def test_fine_cells_cache_and_its_reader_refuse_wrong_grids_and_inputs(world):
    """The fine arrays have the shape of their cell size, hold every score grid and no NaN; the inputs are exactly the
    four SHA-256 values for a D scene and absent for a T scene (DEC22 item 15 (b))."""
    sc, tc, d = world[0]["t_b"], world[1]["t_b"], world[0]["d_1"]
    cf = tc.cells[400]
    nan = {**cf.scores, "CFAR_VH": np.where(cf.ak, cf.scores["CFAR_VH"], np.nan)}
    less = {k: v for k, v in cf.scores.items() if k != "CFAR_DB"}
    for cell, bad in ((200, cf), (None, cf), (400.0, cf), (400, tc.cells[800]), (400, tc.cells[160]),
                      (160, cf), (400, dataclasses.replace(cf, scores=nan)),
                      (400, dataclasses.replace(cf, scores=less)),
                      (400, dataclasses.replace(cf, visible=cf.n_sea > 0))):
        with pytest.raises(ValueError):
            xp2cache.fine_cells_cache(sc.geom, bad, cell=cell)
    with pytest.raises(ValueError, match="only the fine cells of a D scene"):
        xp2cache.fine_cells_cache(sc.geom, cf, cell=400, inputs=SHAS)
    for bad in (None, {}, {k: v for k, v in SHAS.items() if k != "geometry"}, {**SHAS, "cfar_cells": "a" * 64},
                {**SHAS, "bmax": "A" * 64}, {**SHAS, "bmax": "a" * 63}, {**SHAS, "bmax": "a" * 64 + "\n"},
                {**SHAS, "bmax": 1}):
        with pytest.raises(ValueError, match="inputs must map"):
            xp2cache.fine_cells_cache(d.geom, cf, cell=400, inputs=bad)
    with pytest.raises(ValueError, match="no cache kind 'cfar_cells_800'"):
        xp2cache.fine_cells_cache(sc.geom, tc.cells[800], cell=800)
    good = xp2cache.fine_cells_cache(d.geom, cf, cell=400, inputs=SHAS)
    assert good[1]["inputs"] == SHAS and xp2cache.fine_cells_from_cache(*good, d.geom).cell == 400
    s = good[0]["score_CFAR"]
    with pytest.raises(ValueError, match="not a fine-cell cache"):
        xp2cache.fine_cells_from_cache(*xp2cache.landmask_t_cache(sc.geom, tc.mask), sc.geom)
    for edit in (dict(meta={"inputs": None}), dict(meta={"cell_px": 160}), dict(meta={"variant": "V3"}),
                 dict(meta={"cache_kind": "cfar_cells_160"}), dict(meta={"cache_kind": "cfar_cells"}),
                 dict(meta={"statistics": ["max"]}), dict(meta={"layout": xp1cache.LAYOUT}),
                 dict(arrays={"score_CFAR": np.full_like(s, np.nan)}), dict(drop=("score_CFAR_DB",)),
                 dict(arrays={"score_CFAR": s.astype(np.float32)}), dict(arrays={"n_sea": good[0]["n_sea"][:2]})):
        with pytest.raises(ValueError):
            xp2cache.fine_cells_from_cache(*_edited(good, **edit), d.geom)


def test_sea_cache_and_its_reader_refuse_a_wrong_marker(world):
    """S-SEA-O exists exactly outside C-X3 (rule section 14), and neither grid holds NaN."""
    sc, gr, gx = world[0]["t_b"], world[1]["t_b"].groups, world[1]["t_far"].groups
    for bad in (dataclasses.replace(gx, f_off=gr.f_off), dataclasses.replace(gr, f_off=None),
                dataclasses.replace(gr, f_land=np.full_like(gr.f_land, np.nan)),
                dataclasses.replace(gr, f_off=np.full_like(gr.f_off, np.nan)),
                dataclasses.replace(gr, f_land=gr.f_land[:1])):
        with pytest.raises(ValueError):
            xp2cache.sea_cache(sc.geom, bad)
    good, cx3 = xp2cache.sea_cache(sc.geom, gr), xp2cache.sea_cache(sc.geom, gx)
    for cache, edit in ((good, dict(drop=("s_sea_o",))), (good, dict(meta={"cx3": True})),
                        (good, dict(meta={"cx3": None})), (good, dict(meta={"f_off_status": "unavailable_cx3"})),
                        (good, dict(meta={"variant": "V2"})),
                        (cx3, dict(arrays={"s_sea_o": good[0]["s_sea_o"]})), (cx3, dict(meta={"cx3": False})),
                        (cx3, dict(meta={"f_off_status": "computed"}))):
        with pytest.raises(ValueError):
            xp2cache.sea_from_cache(*_edited(cache, **edit), sc.geom)


def test_readers_refuse_a_cache_without_one_of_its_metadata_keys(world):
    """Each key that a reader checks must be there: a cache that does not say its kind, layout, scene, rule version,
    variant or the facts of its kind (the inputs of a D scene included) is never read."""
    sc, tc, d = world[0]["t_b"], world[1]["t_b"], world[0]["d_1"]
    built = xp2cache.pass_t_caches(tc)
    fine = ("variant", "cell_px", "statistics")
    for read, (arrays, meta), geom, keys in (
            (xp2cache.landmask_t_from_cache, built["landmask"], sc.geom, ("variants", "chosen", "c1")),
            (xp2cache.fine_cells_from_cache, built["cfar_cells_400"], sc.geom, fine),
            (xp2cache.fine_cells_from_cache, built["cfar_cells_160"], sc.geom, fine),
            (xp2cache.fine_cells_from_cache, xp2cache.fine_cells_cache(d.geom, tc.cells[400], cell=400, inputs=SHAS),
             d.geom, (*fine, "inputs")),
            (xp2cache.sea_from_cache, built["sea"], sc.geom, ("variant", "cx3", "f_off_status"))):
        read(arrays, meta, geom)
        for key in ("cache_kind", "layout", "scene_id", "rule_version", *keys):
            assert key in meta
            with pytest.raises(ValueError):
                read(arrays, {k: v for k, v in meta.items() if k != key}, geom)


# ------------------------------------------------------------------ the D fine cells


def test_d_cells_from_the_sealed_caches_equal_the_raster_route(world, tmp_path):
    """The plan's d-cells equality: geometry, validity, landmask and bmax written by the phase-1 builders and read back
    give the 400 and 160 px grids of xcfar.cfar_cells on the synthetic rasters, and the 800 px anchor equals the
    pass-B cfar_cells cache. Another variant's L gives other grids, so the equality has power. The input hashes go
    into the metadata, and the provenance stays xp2run.p2_provenance (an extra key is refused)."""
    sc = world[0]["d_1"]
    geom = sc.geom
    dec = xview3.decode_scene(sc.files, sc.infos, gate=sc.gate, **xp1cache.DECODE_KWARGS)
    val = xp1cache.scene_validity(dec, geom)
    built = {"geometry": xp1cache.geometry_cache(geom),
             "validity": xp1cache.validity_cache(geom, val, dec.value_counts),
             "landmask": xp1cache.landmask_cache(geom, xp1cache.scene_masks(dec, val, geom), c1=False),
             "bmax": xp1cache.bmax_cache(geom, xp1cache.scene_bmax(dec, geom), strip_rows=1600, halo=32, workers=10)}
    caches, shas = {}, {}
    for kind in xp2cache.D_CELL_INPUT_KINDS:
        path = xrun.cache_root() / "d_1" / f"{kind}.npz"
        shas[kind] = xrun.write_cache_npz(path, *built[kind], provenance=xrun.provenance(kind, gate_report_sha256=GATE),
                                          record_name=xphase1.scene_cache_name("d_1", kind))["sha256"]
        caches[kind] = xrun.read_cache_npz(path)
    g = xp1cache.geometry_from_cache(*caches["geometry"])
    bmax = xp1cache.bmax_from_cache(caches["bmax"][0])
    Ls, N = xp1cache.landmasks_from_cache(*caches["landmask"]), xp1cache.validity_from_cache(caches["validity"][0]).N
    got = xp2cache.d_cells_compute(g, bmax, Ls["V1"], N)
    cells = _direct(sc)[4]
    assert g == geom and list(got) == [400, 160] and all(_same(got[c], cells[c]) for c in got)
    anchor = xp2cache.anchor_800(g, bmax, Ls["V1"], N)
    assert _same(anchor, cells[800])
    bathy = xview3.load_bathymetry(sc.files, sc.infos, gate=sc.gate)
    pb = xp1cache.pass_b_compute(g, caches, "V1", bathy, sc.contours, sc.infos)
    sealed = xp1cache.pass_b_caches(g, pb, "V1", pb.groups.official_land)["cfar_cells"]
    assert _same(xp1cache.cfar_cells_cache(g, anchor, variant="V1"), sealed)
    for v in ("V2", "V3"):
        other = xp2cache.d_cells_compute(g, bmax, Ls[v], N)
        assert not any(_same(other[c].n_sea, got[c].n_sea) for c in got), v
        assert not _same(xp2cache.anchor_800(g, bmax, Ls[v], N).n_sea, anchor.n_sea)
    proj = _project(tmp_path)
    for c in xp2cache.FINE_CELLS:
        kind = f"cfar_cells_{c}"
        arrays, meta = xp2cache.fine_cells_cache(g, got[c], cell=c, inputs=shas)
        path, rel = xp2run.d_cells_root() / "d_1" / f"{kind}.npz", tcl.d_cells_path("d_1", kind)
        prov = xp2run.p2_provenance(kind, gate_report_sha256=GATE, project=proj)
        with pytest.raises(ValueError, match="provenance"):
            xrun.write_cache_npz(path, arrays, meta, provenance={**prov, "inputs": shas}, record_name=rel)
        xrun.write_cache_npz(path, arrays, meta, provenance=prov, record_name=rel)
        a, m = xrun.read_cache_npz(path)
        assert m["inputs"] == shas and set(m["inputs"]) == set(xp2cache.D_CELL_INPUT_KINDS)
        fc = xp2cache.fine_cells_from_cache(a, m, g)
        assert all(_same(getattr(fc, f), getattr(cells[c], f)) for f in fc._fields if f != "cell")


# ------------------------------------------------------------------ what the module may import and name


SOURCE = Path(xp2cache.__file__)
NOT_HERE = {"xrun", "xp2run", "xguard", "xphase2", "xphase1", "xcalibrate", "xnet", "xdetect", "mpslock"}


def _imports(path: Path):
    """(package modules, other top-level modules) that a file of src/sarscreen imports, anywhere in it."""
    inside, outside = set(), set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.level == 1:
            inside.update([n.module.split(".")[0]] if n.module else [a.name for a in n.names])
        elif isinstance(n, ast.ImportFrom):
            outside.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            outside.update(a.name.split(".")[0] for a in n.names)
    return inside, outside


def test_imports_stay_inside_the_phase1_producers(tmp_path):
    """INTERFACES.md section 20.4: the closure of the package imports is xrun.PRODUCERS (xroot, the gate, is left out
    as in phase 1) plus this module, so P2_PRODUCERS names every file that decides a T cache; none of the run,
    verification and guard modules is loaded, also in an isolated interpreter."""
    direct, outside = _imports(SOURCE)
    assert direct == {"rule_v3", "rule_v4", "xcfar", "xg0x", "xmask", "xp1cache", "xtypes", "xview3"}
    assert "numpy" in outside and outside - {"numpy"} <= set(sys.stdlib_module_names)
    src, seen, todo = xroot.PROJECT / "src" / "sarscreen", set(), set(direct)
    while todo:
        m = todo.pop()
        if m not in seen and (src / f"{m}.py").is_file():
            seen.add(m)
            todo |= _imports(src / f"{m}.py")[0]
    assert {f"src/sarscreen/{m}.py" for m in seen - {"xroot"}} == set(xrun.PRODUCERS) and not seen & NOT_HERE
    assert set(xp2run.P2_PRODUCERS) == set(xrun.PRODUCERS) | {"src/sarscreen/xp2cache.py", "scripts/x_phase2.py"}
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sarscreen.xp2cache; print(sorted(m for m in "
            "sys.modules if m.startswith('x_') or m.split('.')[-1] in sys.argv[2:]))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(xroot.PROJECT / "src"), *sorted(NOT_HERE), "torch"], cwd=tmp_path, env=env,
                  capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


def test_source_names_no_other_variant_no_label_module_and_opens_no_file():
    """The plan's source scan: never V2 or V3, never the three-variant function of pass A, never a label module, and
    no file call (the gated loaders of xview3 read the rasters, the driver writes)."""
    text = SOURCE.read_text(encoding="utf-8")
    for word in ("V2", "V3", "scene_masks", "xlabels", "xp2labels", "scene_label_rows", "public.csv", "open(", "Path("):
        assert word not in text, word
    assert text.isascii()
