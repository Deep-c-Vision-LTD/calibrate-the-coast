"""The pure phase-2 logic (sarscreen.xphase2; code rounds R4b and R5 of xview3_dev/PHASE2_PLAN.md, P2-04 and P2-06;
INTERFACES.md sections 20.4 to 20.7).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 1, 3, 4, 7.3, 7.4, 12 G0-X item 8, 14 C-X3 and 15) and the author
decisions DEC22 items 1, 4 and 15, DEC23 item 10 and DEC25 items 2 and 3.

Synthetic scenes only (tests/_xsynth.py): two T scenes, one at the place of a D scene and one of C-X3, and two D
scenes with sealed phase-1 caches. The learned caches of the T scenes hold score grids and detections written by hand;
no network runs. Each test gets its own copy of the caches and of the phase2 section under its temporary folder. No
label file, no real path, no log file.
"""

from __future__ import annotations

import ast
import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

import _xsynth as xs
import x_cachelist as cl
import x_download
import x_draw
import x_g0x
import x_tcachelist as tcl
from sarscreen import (geo, rule_v3, xg0x, xp1cache, xp2cache, xp2infer, xp2run, xphase1, xphase2, xroot, xrun,
                       xview3)
from sarscreen.xtypes import SceneGeometry

GATE, OTHER = "d" * 64, "e" * 64
T_ORDER, D_ORDER = ["t_b", "t_missing"], ["d_1", "d_2"]
FINE = ("cfar_cells_400", "cfar_cells_160")
#: the groups of the learned caches, each made under its own gate report; the group whose record names a kind of T
LEARNED = {"scls_t": "a" * 64, "det_t": "b" * 64, "sdet_t": "c" * 64}
GROUP_OF = {kind: g for g in ("pass_t", *LEARNED) for kind in tcl.GROUP_KINDS[g]}
#: the weight files that the record of each learned group names
WEIGHTS_OF = {g: dict.fromkeys(xp2infer.WEIGHTS[tcl.GROUP_KINDS[g][0]], OTHER) for g in LEARNED}
N_D = len(D_ORDER) * len(tcl.D_CELL_KINDS)
N_PASS, N_FILES = (len(T_ORDER) * len(tcl.STAGE_KINDS[stage]) + N_D for stage in ("t-pass", "t-scores"))
H, W, LAND = 1000, 2100, 484  # padded to 1600 x 2400: 2 x 3 units
X0 = 455000.0
#: scene -> (split, corner easting, write_scene options): t_b lies on d_1 (1 km apart), the others 200 km away
PLACES = {"t_b": ("public", X0 + 1000.0, {}), "t_missing": ("public", X0 + 200000.0, {"with_bathy": False}),
          "d_1": ("validation", X0, {}), "d_2": ("validation", X0 - 200000.0, {})}


def _json(x):
    return json.loads(json.dumps(xrun.jsonable(x)))


# ------------------------------------------------------------------ the synthetic T


def _scene(root, sid):
    """(files, infos, geometry, contours, gate) of a written scene: land from column 1616, so that the cells at
    column 1600 hold one column of sea beside the land (AK at every cell size), and a unit without a valid pixel."""
    split, x0, kw = PLACES[sid]
    planes = xs.make_planes(H, W, seed=3, land_cols=LAND, wedge_cols=60)
    planes["vv"][800:, 1600:] = planes["vh"][800:, 1600:] = xs.NODATA
    xs.write_scene(root, split, sid, planes=planes, land_cols=LAND, x0=x0, **kw)
    gate = xroot.synthetic_gate(root)
    files = xview3.locate_scene(root, split, sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    rows = np.arange(0, H, 25, dtype=np.float64)
    contours = [np.column_stack([rows, np.full(rows.shape, float(W - LAND))])]
    return files, infos, xview3.scene_geometry(infos["vv"], sid, split), contours, gate


def _project(top) -> Path:
    """A copy of the 21 producers for xp2run.p2_provenance."""
    proj = top / "proj"
    for f in xp2run.INFER_PRODUCERS:
        src, dst = xroot.PROJECT.joinpath(*f.split("/")), proj.joinpath(*f.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    return proj


#: the detections of t_b, (window or tile, centre x, centre y, confidence) in window pixels, every box 20 x 12 px. Its
#: units are the cells 0 to 4 of 2 x 3. In the lists: two detections of one window, equal confidences, the ends of
#: [0.001, 1], a centre on the edge of its core, and for S-DET (before the merge) one in the margin, one in the cell
#: that is no unit and one of confidence 0.5, whose logit is 0. t_missing has no detection.
LISTS_T_B = {"det800": [(0, 100, 100, 0.5), (0, 700, 20, 0.5), (3, 0, 0, 0.001), (4, 799, 400, 1.0)],
             "det896": [(0, 48, 48, 0.3), (2, 448, 448, 0.32), (2, 500, 500, 0.32), (4, 847, 847, 1.0)],
             "sdet2": [(0, 148, 148, 0.5), (0, 198, 198, 0.2), (0, 20, 300, 0.9), (1, 148, 148, 1.0),
                       (1, 148, 548, 0.7)],
             "sdet4": [(0, 98, 98, 0.6), (0, 298, 298, 0.001), (0, 448, 880, 0.95)]}


def _list(rows):
    """(cell, box, conf) as the passes give them."""
    cell, x, y, conf = np.array(rows, np.float64).reshape(-1, 4).T
    return (cell.astype(np.int64), np.stack([x - 10, y - 6, x + 10, y + 6], 1).astype(np.float32),
            conf.astype(np.float32))


def _learned(geom, um, lists):
    """{kind: (arrays, metadata)} of the four learned caches of a scene with the units ``um``, by the builder of the
    passes (sarscreen.xp2infer)."""
    arrays = {"scls": {g: np.where(um, i + 0.25, -np.inf) for i, g in enumerate(xp2infer.GRIDS["scls"])}}
    for kind in ("det800", "det896"):
        arrays[kind] = dict(zip(xp2infer.LISTS[kind], _list(lists.get(kind, []))))
    sdet = {n: a for f, n3 in ((2, xp2infer.LISTS["sdet"][:3]), (4, xp2infer.LISTS["sdet"][3:]))
            for n, a in zip(n3, _list(lists.get(f"sdet{f}", [])))}
    arrays["sdet"] = sdet | {f"DET{f}": xp2infer.sdet_grid(xp2infer.dets_of("sdet", sdet, geom, f), um, f)
                             for f in (2, 4)}
    return {kind: xp2infer.infer_cache(kind, geom, um, a, dict.fromkeys(xp2infer.WEIGHTS[kind], OTHER))
            for kind, a in arrays.items()}


class World(NamedTuple):
    top: Path           # holds cache/xview3, cache/xview3_t and cache/xview3_dcells
    section: dict       # the phase2 section as the log holds it
    item8: dict         # {T scene: G0-X item 8 details}
    modules: dict       # the current SHA-256 of INFER_PRODUCERS
    built: dict         # {T scene: the caches of pass-t and the learned ones}

    def reader(self, generation=0):
        return xphase2.TFolderReader(self.top / tcl.t_root_rel(generation), self.top / tcl.dcells_root_rel(generation),
                                     generation=generation)

    def verify(self, **over):
        kw = {"stage": "t-scores", "t_order": T_ORDER, "d_order": D_ORDER, "generation": 0, "item8_t": self.item8,
              "current_modules": self.modules, **over}
        d_reader = xphase1.FolderReader(cache_root=self.top / "cache" / "xview3", quicklook_root=self.top / "ql")
        return xphase2.verify_t(self.reader(kw["generation"]), d_reader, self.section, **kw)

    def edit(self, sid, kind, fn, *, record=True):
        """One cache changed by fn(arrays, meta) and written again; the record follows unless ``record`` is False."""
        name = (tcl.t_cache_path if sid in T_ORDER else tcl.d_cells_path)(sid, kind)
        arrays, meta = xrun.read_cache_npz(self.top / name)
        fn(arrays, meta)
        data = xp1cache.npz_bytes(arrays, meta)
        (self.top / name).write_bytes(data)
        if record:
            self.record(sid, kind)["caches"][kind]["sha256"] = xrun.sha256_bytes(data)

    def record(self, sid, kind="geometry"):
        """The scene record that names the cache ``kind``."""
        return self.section[GROUP_OF[kind] if sid in T_ORDER else "d_cells"][sid]


def _write(top, name, cache, prov):
    out = xrun.write_cache_npz(top / name, *cache, provenance=prov, record_name=name)
    return {"path": name, "sha256": out["sha256"]}


def _sealed(files, infos, geom, _contours, gate):
    """The four phase-1 caches of a D scene behind its fine cells, by the phase-1 builders from the rasters."""
    dec = xview3.decode_scene(files, infos, gate=gate, **xp1cache.DECODE_KWARGS)
    val = xp1cache.scene_validity(dec, geom)
    return {"geometry": xp1cache.geometry_cache(geom),
            "validity": xp1cache.validity_cache(geom, val, dec.value_counts),
            "landmask": xp1cache.landmask_cache(geom, xp1cache.scene_masks(dec, val, geom), c1=False),
            "bmax": xp1cache.bmax_cache(geom, xp1cache.scene_bmax(dec, geom), strip_rows=1600, halo=32, workers=10)}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Every cache and record of a complete generation 0, as pass-t, d-cells and sets write them, and the geometry
    of each scene."""
    top = tmp_path_factory.mktemp("xphase2")
    proj = _project(top)
    scenes = {sid: _scene(top / "data", sid) for sid in PLACES}
    geoms = {sid: sc[2] for sid, sc in scenes.items()}
    sec = {**{g: {} for g in tcl.RECORD_GROUPS}, "events": []}
    item8, built = {}, {}
    for sid in T_ORDER:
        *sc, gate = scenes[sid]
        tc = xp2cache.pass_t_compute(*sc, gate=gate)
        built[sid] = xp2cache.pass_t_caches(tc)
        caches = {k: _write(top, tcl.t_cache_path(sid, k), c,
                            xp2run.p2_provenance(k, gate_report_sha256=GATE, project=proj))
                  for k, c in built[sid].items()}
        fp = xview3.scene_footprint(tc.geom)
        sec["pass_t"][sid] = {
            "scene": sid, "generation": 0, "gate_report_sha256": GATE, "caches": caches, "cx3": tc.rec7.cx3,
            "cx3_reason": tc.rec7.cx3_reason, "official_status": tc.rec7.official_status,
            "n_cells": tc.geom.R * tc.geom.C, "n_units": int(tc.validity.unit_mask.sum()),
            "region": xview3.scene_region(fp), "footprint": fp, "land_blocks_V1": int(tc.mask.n_land),
            "item8_masks": built[sid]["landmask"][1]["item8_masks"]}
        item8[sid] = _json(xg0x.item8_logged(tc.value_counts, tc.geom, tc.validity, None, None,
                                             xview3.scene_region(xview3.scene_footprint(tc.geom)),
                                             xview3.scene_footprint(tc.geom)).details)
        cells = tc.cells[800]
        sec["t_item8_completion"][sid] = xphase2.t_item8_completion(
            sid, built[sid]["landmask"], tc.validity.unit_mask, cells.ak, cells.no_sea, generation=0)
        learned = _learned(tc.geom, tc.validity.unit_mask, LISTS_T_B if sid == "t_b" else {})
        for g, gate_sha in LEARNED.items():
            sec[g][sid] = {"scene": sid, "generation": 0, "gate_report_sha256": gate_sha,
                           "units": int(tc.validity.unit_mask.sum()), "weights": WEIGHTS_OF[g],
                           "caches": {k: _write(top, tcl.t_cache_path(sid, k), learned[k],
                                                xp2run.p2_provenance(k, gate_report_sha256=gate_sha, project=proj))
                                      for k in tcl.GROUP_KINDS[g]}}
        built[sid] = {**built[sid], **learned}
    for sid in D_ORDER:
        shas = {k: _write(top, xphase1.scene_cache_name(sid, k), c,
                          xrun.provenance(k, gate_report_sha256=GATE))["sha256"]
                for k, c in _sealed(*scenes[sid]).items()}
        a = {k: xrun.read_cache_npz(top / xphase1.scene_cache_name(sid, k)) for k in shas}
        cells = xp2cache.d_cells_compute(geoms[sid], xp1cache.bmax_from_cache(a["bmax"][0]),
                                         a["landmask"][0]["L_V1"], a["validity"][0]["N"])
        caches = {k: _write(top, tcl.d_cells_path(sid, k),
                            xp2cache.fine_cells_cache(geoms[sid], cf, cell=c, inputs=shas),
                            xp2run.p2_provenance(k, gate_report_sha256=GATE, project=proj))
                  for k, (c, cf) in zip(FINE, cells.items())}
        sec["d_cells"][sid] = {"scene": sid, "generation": 0, "gate_report_sha256": GATE, "inputs": shas,
                               "caches": caches}
    sec["t_sets"] = {"T_order": T_ORDER, "D": D_ORDER}
    fp = {s: xview3.scene_footprint(g) for s, g in geoms.items()}
    sec["locations"] = xphase2.locations({s: fp[s] for s in D_ORDER}, {s: fp[s] for s in T_ORDER})
    return World(top, _json(sec), item8, xrun.module_hashes(xp2run.INFER_PRODUCERS, project=proj), built), geoms


@pytest.fixture
def w(made, tmp_path):
    """A copy of the generation that a test may change."""
    shutil.copytree(made[0].top / "cache", tmp_path / "cache")
    m = made[0]
    return m._replace(top=tmp_path, section=copy.deepcopy(m.section), item8=copy.deepcopy(m.item8),
                      modules=dict(m.modules))


def _cache(made, kind, sid="t_b"):
    """(arrays, metadata, geometry) of a T cache as a reader would give them, free to change."""
    a, m = made[0].built[sid][kind]
    return {k: np.array(v) for k, v in a.items()}, _json(m), made[1][sid]


# ------------------------------------------------------------------ constants


def test_kinds_and_label_tool_files():
    """DEC23 item 10: exactly the two label-tool files, both producers of phase 2; the kinds are those of the list."""
    assert xphase2.LABEL_TOOL_FILES == ("src/sarscreen/xg0x.py", "src/sarscreen/xlabels.py")
    assert set(xphase2.LABEL_TOOL_FILES) <= set(xp2run.P2_PRODUCERS)
    assert xphase2._KINDS == set(tcl.T_SCENE_KINDS) | set(tcl.D_CELL_KINDS) | set(tcl.T_INFER_KINDS)
    assert "src/sarscreen/xphase2.py" not in xp2run.INFER_PRODUCERS
    assert set(xphase2._RESULT_OF.values()) - {None} == set(x_draw.RESULTS)
    assert (rule_v3.LOCATION_IOU, rule_v3.MAX_LOCATIONS, rule_v3.TIMING_SIZE) == (0.5, 50, 10)


# ------------------------------------------------------------------ the reader


def test_reader_maps_the_listed_names_of_its_generation_only(w):
    """The names of x_tcachelist, never the sealed D root, another generation, another kind or a path out of form."""
    r = w.reader()
    name, dname = tcl.t_cache_path("t_b", "sea"), tcl.d_cells_path("d_1", "cfar_cells_400")
    assert name == "cache/xview3_t/t_b/sea.npz" and dname == "cache/xview3_dcells/d_1/cfar_cells_400.npz"
    assert r.path(name) == w.top / name and r.path(dname) == w.top / dname
    assert r.exists(name) and not r.exists(tcl.t_cache_path("t_none", "sea"))
    assert r.sha256(name) == w.record("t_b")["caches"]["sea"]["sha256"]
    assert set(r.load_npz(name)[0]) == {"s_sea", "s_sea_o"}
    for bad in ("cache/xview3/d_1/bmax.npz", "cache/xview3/t_b/sea.npz", "cache/xview3_dcells/d_1/sea.npz",
                "cache/xview3_t/t_b/labels.npz", "cache/xview3_t/t_b/sea", "cache/xview3_t/../sea.npz",
                "cache/xview3_t/t_b/../t_b/sea.npz", "/cache/xview3_t/t_b/sea.npz", "t_b/sea.npz", "sea.npz", "",
                str(w.top / name), tcl.t_cache_path("t_b", "sea", 1), tcl.d_cells_path("d_1", "cfar_cells_400", 2),
                "cache/xview3_tlabels/t_b/sea.npz"):
        for call in (r.path, r.exists, r.sha256, r.load_npz):
            with pytest.raises(ValueError, match="is no T cache"):
                call(bad)


def test_reader_refuses_roots_of_another_generation_and_keeps_the_test_rail(w):
    """A root whose folders are not those of the name is refused, so generation 1 is never read from the sealed
    generation 0; a root in the project or in the real data root is refused by xrun.guard_path."""
    name0, name1 = tcl.t_cache_path("t_b", "sea"), tcl.t_cache_path("t_b", "sea", 1)
    dname1 = tcl.d_cells_path("d_1", "cfar_cells_400", 1)
    assert name1 == "cache/xview3_t_gen1/t_b/sea.npz"
    top = w.top / "cache"
    mixed = xphase2.TFolderReader(top / "xview3_t", top / "xview3_dcells", generation=1)
    swapped = xphase2.TFolderReader(top / "xview3", top / "xview3")
    for r, name in ((mixed, name1), (mixed, dname1), (mixed, name0), (swapped, name0)):
        with pytest.raises(ValueError):
            r.path(name)
    assert w.reader(1).path(name1) == w.top / name1 and w.reader(1).path(dname1) == w.top / dname1
    real = xphase2.TFolderReader(xrun.REAL_PROJECT / tcl.t_root_rel(), xrun.REAL_PROJECT / tcl.dcells_root_rel())
    with pytest.raises(xrun.ProjectPathRefused):
        real.path(name0)
    data = xphase2.TFolderReader(xroot.REAL_DATA_ROOT / tcl.t_root_rel(), w.top)
    with pytest.raises(xroot.DataAccessRefused):
        data.exists(name0)


# ------------------------------------------------------------------ one cache


@pytest.mark.parametrize("sid", T_ORDER)
def test_every_built_t_cache_passes_and_the_r1_kinds_as_in_phase_1(made, sid):
    """All fourteen kinds, on a rule-B scene and a C-X3 scene, with and without the provenance in the metadata. The
    scene has power: AK cells, no-sea cells and no-sea cells outside the units."""
    for kind in tcl.STAGE_KINDS["t-scores"]:
        a, m, geom = _cache(made, kind, sid)
        assert xphase2.check_t_cache(kind, a, m, geom) == [], kind
        assert xphase2.check_t_cache(kind, a, {**m, "provenance": {}}, geom) == [], kind
        if kind in xp2cache.R1_LAYOUT_KINDS:
            assert xphase1.check_cache(kind, a, m, geom) == []
    um = made[0].built[sid]["validity"][0]["unit_mask"]
    a = made[0].built[sid]["cfar_cells"][0]
    assert not um.all() and a["no_sea"][~um].all()
    a, _, geom = _cache(made, "cfar_cells_160", sid)
    assert a["ak"].any() and a["no_sea"].any() and np.isfinite(a["score_CFAR"]).any()
    assert geom.split == "public"


def test_check_t_cache_refuses_kinds_outside_phase_2(made):
    a, m, geom = _cache(made, "sea")
    for bad in ("labels", "cfar_cells_200", "raster_stats", "det", "scls_t", None):
        with pytest.raises(ValueError, match="unknown phase-2 cache kind"):
            xphase2.check_t_cache(bad, a, m, geom)


def _at(key, mask, value):
    """arrays[key] set to value at the first cell where mask(arrays) holds."""
    def fn(a, m):
        a[key][tuple(np.argwhere(mask(a))[0])] = value
    return fn


def _cell(key, at, value):
    """arrays[key][at] set to value."""
    def fn(a, m):
        a[key][at] = value
    return fn


OUT = (1, 2)  # the one cell of the T scenes that is no unit


def _scorable(a):
    return ~a["ak"] & ~a["no_sea"]


def _put(**kw):
    return lambda a, m: a.update({k: (v(a) if callable(v) else v) for k, v in kw.items()})


def _meta(**kw):
    return lambda a, m: m.update(kw)


def _rec(**kw):
    return lambda a, m: m["item8_masks"]["V1"].update(kw)


def _ak_moved(a, m):
    """One scorable cell marked AK with its scores: consistent in itself, not the always-keep rule."""
    i = tuple(np.argwhere(_scorable(a))[0])
    a["ak"][i] = True
    for k in xp1cache.SCORE_KEYS:
        a[f"score_{k}"][i] = np.inf


def _no_sea_moved(a, m):
    i = tuple(np.argwhere(_scorable(a))[0])
    a["no_sea"][i] = True
    for k in xp1cache.SCORE_KEYS:
        a[f"score_{k}"][i] = -np.inf


def _too_many(n):
    """n_sea one above the blocks of a cell, with the flags still right."""
    def fn(a, m):
        a["n_sea"][tuple(np.argwhere(a["n_vis"] == a["n_vis"].max())[0])] = n + 1
    return fn


def _visible_moved(a, m):
    i = tuple(np.argwhere(a["visible"])[0])
    a["visible"][i] = False


CORRUPT = [
    ("cfar_cells_400", "shape", _put(n_sea=lambda a: a["n_sea"][:-1]), "n_sea"),
    ("cfar_cells_400", "dtype", _put(score_CFAR=lambda a: a["score_CFAR"].astype(np.float16)), "score_CFAR"),
    ("cfar_cells_400", "missing array", lambda a, m: a.pop("score_CFAR_DB"), "score_CFAR_DB"),
    ("cfar_cells_400", "extra array", _put(extra=np.zeros(2)), "extra"),
    ("cfar_cells_400", "NaN at a scorable cell", _at("score_CFAR", _scorable, np.nan), "NaN"),
    ("cfar_cells_400", "NaN at a no-sea cell", _at("score_CFAR_VH", lambda a: a["no_sea"], np.nan), "NaN"),
    ("cfar_cells_400", "+inf outside AK", _at("score_CFAR", _scorable, np.inf), "AK cells"),
    ("cfar_cells_400", "finite at AK", _at("score_CFAR_VV", lambda a: a["ak"], 3.0), "AK cells"),
    ("cfar_cells_400", "-inf outside no-sea", _at("score_CFAR_DB", _scorable, -np.inf), "no-sea cells"),
    ("cfar_cells_400", "finite at no-sea", _at("score_CFAR", lambda a: a["no_sea"], 0.0), "no-sea cells"),
    ("cfar_cells_400", "ak not the rule", _ak_moved, "always-keep rule"),
    ("cfar_cells_400", "no_sea not n_sea == 0", _no_sea_moved, "n_sea == 0"),
    ("cfar_cells_400", "n_vis above n_sea", _at("n_vis", lambda a: a["no_sea"], 1), "0 <= n_vis"),
    ("cfar_cells_400", "n_vis negative", _at("n_vis", lambda a: a["no_sea"], -1), "0 <= n_vis"),
    ("cfar_cells_400", "n_sea above the cell", _too_many(625), "n_sea <= 625"),
    ("cfar_cells_400", "visible not n_vis", _visible_moved, "visible blocks of each cell"),
    ("cfar_cells_400", "variant", _meta(variant="V3"), "variant"),
    ("cfar_cells_400", "inputs on T", _meta(inputs={k: GATE for k in xp2cache.D_CELL_INPUT_KINDS}), "input caches"),
    ("cfar_cells_400", "scene", _meta(scene_id="t_x"), "scene"),
    ("cfar_cells_160", "n_sea above the cell", _too_many(100), "n_sea <= 100"),
    ("cfar_cells_160", "kind of the other cell", _meta(cache_kind="cfar_cells_400"), "cache_kind"),
    ("cfar_cells_160", "finite at AK", _at("score_CFAR", lambda a: a["ak"], 3.0), "AK cells"),
    ("cfar_cells_160", "ak not the rule", _ak_moved, "always-keep rule"),
    ("sea", "NaN", _at("s_sea", lambda a: a["s_sea"] < 1, np.nan), "NaN"),
    ("sea", "+inf", _at("s_sea", lambda a: a["s_sea"] < 1, np.inf), "s_sea is not finite"),
    ("sea", "-inf", _at("s_sea_o", lambda a: a["s_sea_o"] < 2, -np.inf), "s_sea_o is not finite"),
    ("sea", "shape", _put(s_sea=lambda a: a["s_sea"][:1]), "s_sea"),
    ("sea", "S-SEA-O with the C-X3 marker", _meta(cx3=True, f_off_status="unavailable_cx3"), "s_sea_o"),
    ("sea", "no S-SEA-O, no marker", lambda a, m: a.pop("s_sea_o"), "s_sea_o"),
    ("sea", "rule version", _meta(rule_version="3.0"), "rule"),
    ("sea", "layout", _meta(layout=xp1cache.LAYOUT), "layout"),
    ("landmask", "another variant added", lambda a, m: (a.update(L_V3=a["L_V1"]), m.update(variants=["V1", "V3"])),
     "variants"),
    ("landmask", "another variant chosen", _meta(chosen="V3"), "chosen"),
    ("landmask", "record of two variants",
     lambda a, m: m["item8_masks"].update(V3=m["item8_masks"]["V1"]), "item 8 records"),
    ("landmask", "record of another variant", _rec(variant="V3"), "V1"),
    ("landmask", "record under C1", _rec(c1=True), "contingent C1"),
    ("landmask", "record without c1", lambda a, m: m["item8_masks"]["V1"].pop("c1"), "contingent C1"),
    ("landmask", "no n_partial", _rec(n_partial=None), "1 to 127 valid pixels"),
    ("landmask", "n_land", _rec(n_land=7), "land blocks"),
    ("landmask", "another mask", _put(L_V1=lambda a: ~a["L_V1"]), "land blocks"),
    ("landmask", "no records", lambda a, m: m.pop("item8_masks"), "item 8 records"),
    ("landmask", "records out of form", _meta(item8_masks=["V1"]), "item 8 records"),
    ("landmask", "record out of form", _meta(item8_masks={"V1": None}), "item 8 records"),
    ("landmask", "shape", _put(L_V1=lambda a: a["L_V1"][:, 1:]), "L_V1"),
    ("geometry", "another grid", _put(grid=lambda a: a["grid"] + 1), "grid"),
    ("geometry", "split", _meta(split="validation"), "split"),
    ("validity", "NaN is no count", _put(valid_count=lambda a: a["valid_count"].astype(np.float64)), "valid_count"),
    ("validity", "N", _put(N=lambda a: ~a["N"]), "N"),
    ("bmax", "NaN", _at("bmax_vh", lambda a: np.isfinite(a["bmax_vh"]), np.nan), "bmax_vh"),
    ("official", "status", _meta(status="unavailable"), "official"),
    ("groups", "variant", _meta(variant="V3"), "made with 'V3', not V1"),
    ("groups", "NaN", _at("f_land", lambda a: a["f_land"] >= 0, np.nan), "f_land"),
    ("cfar_cells", "variant", _meta(variant="V3"), "made with 'V3', not V1"),
    ("cfar_cells", "finite at AK", _at("score_CFAR", lambda a: a["no_sea"], 0.0), "score_CFAR"),
    ("scls", "NaN at a unit", _cell("CLS800", (0, 0), np.nan), "holds NaN"),
    ("scls", "NaN at a cell that is no unit", _cell("CLS800_HALF", OUT, np.nan), "holds NaN"),
    ("scls", "shape", _put(CLS400=lambda a: a["CLS400"][:, 1:]), "CLS400"),
    ("scls", "missing array", lambda a, m: a.pop("CLS800_HALF"), "CLS800_HALF"),
    ("scls", "another weight file", lambda a, m: m["weights"].update(x_yolo=OTHER), "weights"),
    ("scls", "weights out of form", _meta(weights=3), "TypeError"),
    ("scls", "no units_sha256", lambda a, m: m.pop("units_sha256"), "units_sha256"),
    ("det800", "kind of the other pass", _meta(cache_kind="det896"), "cache_kind"),
    ("det800", "rule version", _meta(rule_version="3.0"), "rule_version"),
    ("det800", "float64 boxes", _put(box=lambda a: a["box"].astype(np.float64)), "box"),
    ("det896", "float64 confidences", _put(conf=lambda a: a["conf"].astype(np.float64)), "conf"),
    ("det896", "a box less", _put(box=lambda a: a["box"][1:]), "box"),
    ("det896", "scene", _meta(scene_id="t_x"), "scene_id"),
    ("sdet", "extra array", _put(unit=np.zeros(2, np.int64)), "unit"),
    ("sdet", "int32 tiles", _put(tile_4=lambda a: a["tile_4"].astype(np.int32)), "tile_4"),
    ("sdet", "layout of pass-t", _meta(layout=xp2cache.LAYOUT_T), "layout"),
]


@pytest.mark.parametrize("kind,what,fn,says", CORRUPT, ids=[f"{k}-{n}".replace(" ", "_") for k, n, _f, _s in CORRUPT])
def test_check_t_cache_finds_each_corruption(made, kind, what, fn, says):
    """Wrong shape, dtype, NaN, +inf outside AK, -inf outside no-sea, a finite score at either, the wrong variant, the
    wrong metadata: each gives a problem that names it, and nothing raises."""
    a, m, geom = _cache(made, kind)
    fn(a, m)
    problems = xphase2.check_t_cache(kind, a, m, geom)
    assert problems and any(says in p for p in problems), problems


def test_check_t_cache_refuses_a_cx3_scene_with_official_scores_and_odd_metadata(made):
    a, m, geom = _cache(made, "sea", "t_missing")
    assert m["cx3"] is True and set(a) == {"s_sea"}
    assert xphase2.check_t_cache("sea", {**a, "s_sea_o": a["s_sea"]}, m, geom) != []
    assert xphase2.check_t_cache("sea", {**a, "s_sea_o": a["s_sea"]}, {**m, "cx3": False}, geom) != []
    for odd in (None, [], {}, "sea"):
        assert xphase2.check_t_cache("sea", a, odd, geom) and xphase2.check_t_cache("bmax", a, odd, geom)


# ------------------------------------------------------------------ stale producers

A, B, C, E = ("1" * 64, "2" * 64, "3" * 64, "4" * 64)


def _why(old, new, kinds=None, reason="comment only"):
    return {"old_sha256": old, "new_sha256": new, "reason": reason, **({} if kinds is None else {"kinds": kinds})}


def test_stale_check_t_accepts_the_phase_2_kinds():
    """The phase-1 check refuses these kinds; here a chain of logged reasons covers exactly the kinds it names."""
    rec, now = {"m.py": A, "n.py": B}, {"m.py": C, "n.py": B}
    chain = {"m.py": [_why(A, B, ["sea", "cfar_cells_400"]), _why(B, C)]}
    with pytest.raises(ValueError, match="unknown cache kinds"):
        xphase1.stale_check(rec, now, chain, "sea")
    ok = {"stale": ["m.py"], "accepted": ["m.py"], "refused": []}
    no = {"stale": ["m.py"], "accepted": [], "refused": ["m.py"]}
    for kind in ("sea", "cfar_cells_400"):
        assert xphase2.stale_check_t(rec, now, chain, kind) == ok
    assert xphase2.stale_check_t(rec, now, chain, "landmask") == no
    assert xphase2.stale_check_t(rec, now, chain) == ok  # no kind: every reason counts, as in phase 1
    assert xphase2.stale_check_t(rec, now, {"m.py": chain["m.py"][:1]}, "sea") == no
    assert xphase2.stale_check_t(rec, now) == no == xphase2.stale_check_t(rec, now, {"n.py": chain["m.py"]}, "sea")
    assert xphase2.stale_check_t(rec, rec, None, "sea") == {"stale": [], "accepted": [], "refused": []}
    for gone in ({"n.py": B}, {"m.py": None, "n.py": B}):
        assert xphase2.stale_check_t(rec, gone, chain, "sea") == no
    for bad in (_why(A, C, ["labels"]), _why(A, C, ["nope"]), _why(A, C, "sea"), _why(A, C, reason=" "), "words",
                {"old_sha256": A, "new_sha256": C}):
        with pytest.raises(ValueError):
            xphase2.stale_check_t(rec, now, {"m.py": [bad]}, "sea")
        with pytest.raises(ValueError):
            xphase2.stale_reason_olds_t([("sea", A)], C, [bad], ["sea"])


def test_stale_rules_equal_phase_1_on_the_kinds_both_know():
    rec, now = {"m.py": A}, {"m.py": C}
    chain = [_why(A, B, ["bmax"]), _why(B, C, ["bmax", "groups"]), _why(E, C)]
    hashes = [("bmax", A), ("bmax", B), ("groups", A), ("groups", E), ("cfar_cells", C), ("official", E)]
    for kind in (None, *xp2cache.R1_LAYOUT_KINDS):
        for r in (None, {}, {"m.py": chain[:1]}, {"m.py": chain}):
            assert xphase2.stale_check_t(rec, now, r, kind) == xphase1.stale_check(rec, now, r, kind)
    for kinds in (["bmax"], ["groups"], ["bmax", "groups"], ["cfar_cells"], list(xp2cache.R1_LAYOUT_KINDS)):
        for n in range(4):
            assert xphase2.stale_reason_olds_t(hashes, C, chain[:n], kinds) == xphase1.stale_reason_olds(
                hashes, C, chain[:n], kinds)
    assert xphase2.stale_reason_olds_t([("sea", A), ("landmask", B)], C, [_why(A, E, ["sea"])], ["sea"]) == [E]
    assert xphase2.stale_reason_olds_t([("sea", A), ("sea", B)], C, [], ["sea", "landmask"]) == [A, B]


def test_a_change_taken_back_follows_the_order_of_the_log():
    """A -> B -> A -> B, each step with its reason: a cache of either code ends at the code of the last reason, and one
    new reason at most is missing after each step. Phase 1 keeps one link per hash and walks in a circle here."""
    chain = []
    for old, now in ((A, B), (B, A), (A, B), (B, A)):
        for made_by in (A, B):
            assert xphase2.stale_check_t({"m.py": made_by}, {"m.py": old}, {"m.py": chain}, "sea")["refused"] == (
                [] if chain or made_by == old else ["m.py"])
        assert xphase2.stale_reason_olds_t([("sea", A), ("sea", B)], now, chain, ["sea"]) == [old]
        chain.append(_why(old, now))
        assert xphase2.stale_reason_olds_t([("sea", A), ("sea", B)], now, chain, ["sea"]) == []
    assert xphase2.stale_reason_olds_t([("sea", A)], B, [_why(A, B, ["sea"]), _why(B, A, ["bmax"])], ["sea"]) == []
    assert xphase2.stale_reason_olds_t([("sea", A)], C, [_why(B, C), _why(A, B)], ["sea"]) == [B]  # the order counts


def test_covered_in_phase1_needs_a_chain_for_every_kind_that_the_module_makes():
    """Sheet S6 R2': from the hash of the phase-1 seal to the current one, over as many entries as it takes."""
    weights = ["detector_weights", "g2_detections"]
    scls = ["scls_weights", "scls_half"]
    for module, kinds in (("scripts/x_detector.py", weights), ("src/sarscreen/xnet.py", weights + scls),
                          ("scripts/x_crops.py", ["crop_store", *scls]),
                          ("src/sarscreen/xcfar.py", [*xphase1.SCENE_KINDS, "crop_store", *scls])):
        chain = [_why(A, B, kinds[1:]), _why(A, B, kinds[:1]), _why(B, C)]
        assert xphase2.covered_in_phase1(module, A, C, {module: chain})
        assert not xphase2.covered_in_phase1(module, A, B, {module: chain})  # the code changed back since
        assert not xphase2.covered_in_phase1(module, E, C, {module: chain})
        for k in kinds:
            assert not xphase2.covered_in_phase1(module, A, C, {module: [_why(A, C, [x for x in kinds if x != k])]})
        assert not xphase2.covered_in_phase1(module, A, C, {"src/sarscreen/xtypes.py": chain})
        assert not xphase2.covered_in_phase1(module, A, C, {})
    assert not xphase2.covered_in_phase1("scripts/x_phase2.py", A, C, {"scripts/x_phase2.py": [_why(A, C)]})


# ------------------------------------------------------------------ results and sets


def _state(sid, c):
    """The downloader state of a scene: p passed, g failed G0-X, n not received, 2 failed item 2, r received, o open."""
    S = x_download.SceneState
    if c in "pgr":
        line = None if c == "r" else {"scene": sid, "passed": c == "p", "failed_items": [] if c == "p" else [3]}
        return S(sid, accepted={"status": "accepted", "scene": sid}, n_accepted=1, g0x=line)
    if c == "2":
        return S(sid, mismatches=2)
    return SimpleNamespace(outcome=lambda: "not_received") if c == "n" else S(sid)


def _sid(i, letter="p"):
    return f"{i:016x}{letter}"


def _states(order, spec):
    return {s: _state(s, c) for s, c in zip(order, spec)}


def test_results_of_maps_every_outcome_and_leaves_open_scenes_out():
    """x_draw.final_sets takes pass, fail and not_received; a failed item 2 is a failed check, not a transfer give-up;
    a scene without a result has no entry."""
    order = [_sid(i) for i in range(8)]
    states = {**_states(order, "pg2nro"), _sid(99): _state(_sid(99), "p")}
    assert [states[s].outcome() for s in order[:6]] == ["passed", "failed_g0x", "failed_item2", "not_received",
                                                        "received", "open"]
    got = xphase2.results_of(states, order)
    assert got == {order[0]: "pass", order[1]: "fail", order[2]: "fail", order[3]: "not_received"}
    assert set(got.values()) == set(x_draw.RESULTS)
    with pytest.raises(KeyError):
        xphase2.results_of({order[0]: SimpleNamespace(outcome=lambda: "lost")}, order)


@pytest.mark.s15(11)
@pytest.mark.parametrize("case", ["replacement", "exhausted", "cut"])
def test_t_sets_equal_final_sets_and_complete_t(tmp_path, monkeypatch, case):
    """Rule section 1 on a synthetic complete D and T: a G0-X failure and a scene not received are replaced, the public
    order is exhausted with 22 scenes, and a C-X2 cut after 22 accepted scenes. The record equals x_draw.final_sets and
    agrees with x_g0x.complete_t and the phase-1 d_sets record."""
    scenes = [{"split": s, "scene_id": _sid(i, s[0]), "sha1": f"{i:040x}"}
              for s, n in (("validation", 25), ("public", 40)) for i in range(n)]
    draw = x_draw.draw({"scenes": scenes, "name_from_url": False}, expected_counts=None)
    v, p = (draw["splits"][s]["order"] for s in ("validation", "public"))
    spec = "pg2" + "p" * 21 + ("g" * 16 if case == "exhausted" else "p" * 16)  # 22 of the first 24 pass
    states = {**_states(v, "pgp" + "p" * 18 + "2"), **_states(p, spec)}
    cut = None
    if case == "cut":
        cut = 24
        states = {s: st for s, st in states.items() if s in v or p.index(s) < cut}
    recs = [] if cut is None else [{"status": "failed", "scene": p[cut], "split": "public", "kind": "disk"}]
    (tmp_path / x_download.FAIL_LOG_NAME).write_text("".join(json.dumps(r) + "\n" for r in recs))
    t_order, t_end = x_g0x.complete_t(p, states, tmp_path, gate=xroot.synthetic_gate(tmp_path))
    results = {**xphase2.results_of(states, v), **xphase2.results_of(states, p)}
    fs = x_draw.final_sets(draw, results, t_cut=cut is not None)
    d_order = [s for s in v if results.get(s) == "pass"][:20]
    d_sets = {"D": d_order, "D1": d_order[:10], "D2": d_order[10:], "kind": "d_sets"}
    got = xphase2.t_sets(fs, t_order, t_end, d_sets)
    end, size = {"replacement": ("complete", 30), "exhausted": ("public order exhausted", 22),
                 "cut": ("cut under contingent C-X2", 22)}[case]
    assert got == {"T_order": fs["T_order"], "T_size": size, "T_end": end, "timing": fs["timing"], "D": fs["D_order"],
                   "D1": fs["D1"], "D2": fs["D2"]}
    assert t_order == [s for s in p if results.get(s) == "pass"][:30] and len(t_order) == size and t_end == end
    assert got["timing"] == t_order[:10] and p[1] not in got["T_order"] and v[1] not in got["D"]
    assert _json(got) == got


def test_t_sets_stops_on_every_difference():
    """Each difference is a Disagreement whose category is the stop reason; D is named first."""
    fs = {"D_order": ["a", "b", "c"], "D1": ["a", "b"], "D2": ["c"], "T_order": [f"t{i}" for i in range(12)],
          "T_size": 12, "T_end": None, "timing": [f"t{i}" for i in range(10)]}
    d_sets = {"D": ["a", "b", "c"], "D1": ["a", "b"], "D2": ["c"]}
    good = (fs, fs["T_order"], "complete", d_sets)
    assert xphase2.t_sets(*good)["T_end"] == "complete"

    def diffs(i, value):
        with pytest.raises(xphase1.Disagreement) as e:
            xphase2.t_sets(*(value if j == i else x for j, x in enumerate(good)))
        return [(d["category"], d["field"]) for d in e.value.differences]

    for k, other in (("D", ["b", "a", "c"]), ("D1", ["a"]), ("D2", [])):
        assert diffs(3, {**d_sets, k: other}) == [("d_sets_changed", k)]
        assert diffs(3, {x: y for x, y in d_sets.items() if x != k}) == [("d_sets_changed", k)]
    assert diffs(0, {**fs, "D_order": ["a", "b"]}) == [("d_sets_changed", "D")]
    assert diffs(1, fs["T_order"][::-1]) == [("t_sets_disagree", "T_order"), ("t_sets_disagree", "timing")]
    assert diffs(1, fs["T_order"][:11]) == [("t_sets_disagree", "T_order")]
    assert diffs(2, "public order exhausted") == [("t_sets_disagree", "T_end")]
    assert diffs(0, {**fs, "T_end": "cut under contingent C-X2"}) == [("t_sets_disagree", "T_end")]
    assert diffs(0, {**fs, "timing": fs["T_order"][1:11]}) == [("t_sets_disagree", "timing")]
    assert diffs(0, {**fs, "D2": ["x"], "T_order": []})[0] == ("d_sets_changed", "D2")


# ------------------------------------------------------------------ locations


def _fp(lon, lat, size=1.0):
    return (lon, lat, lon + size, lat + size)


FP_D = {"d1": _fp(10, 60), "d9": _fp(14, 44)}
FP_T = {"a1": _fp(3, 3), "t5": _fp(10.2, 60), "t7": _fp(14, 44.6)}  # t5 on d1 (IoU 2/3), t7 beside d9 (IoU 1/4)


@pytest.mark.s15(11)
def test_locations_over_d_and_t_share_ids_and_differ_from_t_alone():
    """Rule section 1: IDs over the scenes of D and T together, by smallest scene ID; one location holds a scene of
    each split. T alone gives other IDs, so the record cannot come from T alone."""
    got = xphase2.locations(FP_D, FP_T)
    assert got["location_of"] == geo.locations_from_footprints({**FP_D, **FP_T}, 0.5) == {
        "a1": 1, "d1": 2, "t5": 2, "d9": 3, "t7": 4}
    assert got["shared"] == [2] and got["n_locations"] == 4 and (got["iou"], got["max"]) == (0.5, 50)
    alone = geo.locations_from_footprints(FP_T, 0.5)
    assert {s: got["location_of"][s] for s in FP_T} != alone == {"a1": 1, "t5": 2, "t7": 3}
    assert got["split_of"] == {"a1": "public", "d1": "validation", "d9": "validation", "t5": "public", "t7": "public"}
    assert got["scenes_per_location"] == {"1": 1, "2": 2, "3": 1, "4": 1}
    assert got["footprint_of"] == {s: list(map(float, f)) for s, f in {**FP_D, **FP_T}.items()}
    assert set(got) == {"iou", "max", "n_locations", "location_of", "region_of", "footprint_of", "split_of", "shared",
                        "scenes_per_location", "scenes_per_region"}
    assert _json(got) == got
    wide = xphase2.locations(FP_D, FP_T, iou=0.2, max_locations=3)
    assert wide["shared"] == [2, 3] and (wide["iou"], wide["max"], wide["n_locations"]) == (0.2, 3, 3)


def test_region_of_each_scene_comes_from_its_own_footprint():
    """Rule section 1: the nearest of the four region centres to the centre of the scene's own footprint."""
    got = xphase2.locations(FP_D, FP_T)
    assert got["region_of"] == {"a1": "Gulf of Guinea", "d1": "Norway", "d9": "Adriatic", "t5": "Norway",
                                "t7": "Adriatic"}
    assert got["region_of"] == {s: xview3.scene_region(f) for s, f in {**FP_D, **FP_T}.items()}
    assert got["scenes_per_region"] == {"Adriatic": 2, "Gulf of Guinea": 1, "Norway": 2}


def test_more_than_50_locations_are_counted_for_the_stop_of_the_driver():
    """The record holds the number and the limit; above it the driver stops before the record is written."""
    many = {f"t{i:02d}": _fp(-60 + 2 * i, 10) for i in range(50)}
    got = xphase2.locations({"d1": _fp(-70, 10)}, many)
    assert got["n_locations"] == 51 > got["max"] == 50
    many.pop("t49")
    assert xphase2.locations({"d1": _fp(-70, 10)}, many)["n_locations"] == 50


def test_locations_refuse_odd_footprints():
    for d, t in (({}, FP_T), (FP_D, {}), (FP_D, {**FP_T, "d1": _fp(10, 60)}), (FP_D, {"t": (1.0, 2.0, 3.0)}),
                 (FP_D, {"t": (1.0, 2.0, float("nan"), 3.0)}), ({"d": (0.0, 0.0, float("inf"), 1.0)}, FP_T),
                 (FP_D, {"t": (2.0, 0.0, 1.0, 1.0)})):
        with pytest.raises(ValueError):
            xphase2.locations(d, t)


# ------------------------------------------------------------------ item 8 completion


def test_t_item8_completion_counts_over_units_and_takes_v1_only(made, monkeypatch):
    """Rule section 12 item 8 on T: the chosen variant alone, through xg0x.item8_masks with chosen V1; the counts
    equal a direct count over units (the cell without a valid pixel is no-sea, but no unit)."""
    (a, m, geom), (cells, _, _), (val, _, _) = (_cache(made, k) for k in ("landmask", "cfar_cells", "validity"))
    um, ak, no_sea = val["unit_mask"], cells["ak"].copy(), cells["no_sea"]
    (out,), units = map(tuple, np.argwhere(~um)), list(map(tuple, np.argwhere(um)))
    assert len(units) == 5 and no_sea[out] and not ak[out]
    ak[out] = True  # an AK flag outside the units does not count either
    no_sea[0, 0] = True
    calls = []
    real = xg0x.item8_masks
    monkeypatch.setattr(xg0x, "item8_masks", lambda *x, **k: calls.append((x[1], k)) or real(*x, **k))
    rec = xphase2.t_item8_completion("t_b", (a, m), um, ak, no_sea, generation=2)
    assert rec == {"scene": "t_b", "generation": 2, "passed": True,
                   "counts": {"n_cells": 6, "n_units": 5, "n_ak_units": sum(bool(ak[i]) for i in units),
                              "n_no_sea_units": 1, "n_land": int(a["L_V1"].sum())}}
    assert rec["counts"]["n_ak_units"] >= 1 and rec["counts"]["n_land"] > 0 and _json(rec) == rec
    assert calls == [(False, {"split": "public", "chosen": "V1"})]
    L = a["L_V1"]
    v3 = {"variant": "V3"}
    recs = m["item8_masks"]
    for arrays, meta in ((dict(a, L_V3=L), m), (a, {**m, "variants": ["V1", "V3"]}), (a, {**m, "chosen": "V3"}),
                         (a, {**m, "chosen": None}), ({"L_V3": L}, {**m, "variants": ["V3"], "chosen": "V3"}),
                         (a, {**m, "item8_masks": {"V1": recs["V1"], "V3": recs["V1"]}}),
                         (a, {**m, "item8_masks": {"V1": {**recs["V1"], **v3}}}),
                         (a, {**m, "item8_masks": {"V1": {**recs["V1"], "c1": True}}}),
                         (a, {**m, "item8_masks": {"V1": {k: x for k, x in recs["V1"].items() if k != "c1"}}}),
                         (a, {k: x for k, x in m.items() if k != "item8_masks"}), (a, {**m, "item8_masks": ["V1"]}),
                         (a, {**m, "item8_masks": {"V1": None}}),
                         (a, {**m, "item8_masks": {"V1": {**recs["V1"], "n_partial": None}}}),
                         (dict(a, L_V1=np.zeros_like(L)), m), (a, {**m, "scene_id": "t_x"})):
        with pytest.raises(ValueError):
            xphase2.t_item8_completion("t_b", (arrays, meta), um, ak, no_sea, generation=0)
    for flags in ((um, ak[:1], no_sea), (um, ak, no_sea[:, :1]), (um[0], ak, no_sea)):
        with pytest.raises(ValueError, match="shape of the unit mask"):
            xphase2.t_item8_completion("t_b", (a, m), *flags, generation=0)


# ------------------------------------------------------------------ verify_t


def test_verify_t_passes_on_a_complete_generation(w):
    """The clean case: 2 x 14 T caches and 2 x 2 fine-cell caches, every record, one shared location; the section is
    not changed. The learned caches of t_missing hold no detection; each group has its own gate report."""
    before = copy.deepcopy(w.section)
    r = w.verify()
    assert w.section == before
    assert r["problems"] == [] and r["ok"] is True and r["stale"] == [] and r["cross"] == {"ok": True, "problems": []}
    assert (r["n_files"], r["n_files_ok"], r["n_problems"]) == (N_FILES, N_FILES, 0) and N_FILES == 32
    args = {"t_order": T_ORDER, "d_order": D_ORDER, "generation": 0}
    entries = tcl.t_entries(args, stage="t-scores")
    assert list(r["files"]) == [e.path for e in entries if e.form == "file"]
    for name, st in r["files"].items():
        assert st == {"kind": name.split("/")[-1][:-4], "scene": name.split("/")[-2], "ok": True, "problems": [],
                      "stale": [], "stale_accepted": []}
    assert _json(r) == r
    loc = w.section["locations"]
    assert loc["shared"] == [1] and loc["location_of"] == {"d_1": 1, "d_2": 2, "t_b": 1, "t_missing": 3}


class _Memory:
    """A reader over the files of two roots read before; it records the names asked for."""

    def __init__(self, reader, names):
        self.files, self.asked = {n: (reader.sha256(n), reader.load_npz(n)) for n in names}, set()

    def exists(self, name):
        self.asked.add(name)
        return name in self.files

    def sha256(self, name):
        return self.files[name][0]

    def load_npz(self, name):
        self.asked.add(name)
        return copy.deepcopy(self.files[name][1])


def test_verify_t_reads_through_its_readers_only(w):
    """With every file gone and the two readers in memory the result is the same: the module opens no file itself. The
    names asked for are the listed files and the four sealed inputs of each D scene."""
    want = w.verify()
    d_names = [xphase1.scene_cache_name(s, k) for s in D_ORDER for k in xp2cache.D_CELL_INPUT_KINDS]
    d_reader = _Memory(xphase1.FolderReader(cache_root=w.top / "cache" / "xview3", quicklook_root=w.top), d_names)
    reader = _Memory(w.reader(), want["files"])
    shutil.rmtree(w.top / "cache")
    got = xphase2.verify_t(reader, d_reader, w.section, stage="t-scores", t_order=T_ORDER, d_order=D_ORDER,
                           generation=0, item8_t=w.item8, current_modules=w.modules)
    assert got == want and got["ok"] is True
    assert reader.asked == set(want["files"]) and d_reader.asked == set(d_names)


def test_verify_t_reads_one_generation_under_its_own_names(w):
    """Generation 1: its own roots and record groups; the records of generation 0 do not count for it."""
    for base in ("cache/xview3_t", "cache/xview3_dcells"):
        shutil.copytree(w.top / base, w.top / f"{base}_gen1")
    r = w.verify(generation=1)
    assert r["ok"] is False and "phase2.pass_t_gen1.t_b: record missing" in r["problems"]
    for g in tcl.RECORD_GROUPS:
        w.section[f"{g}_gen1"] = json.loads(json.dumps(w.section[g]).replace("xview3_t/", "xview3_t_gen1/").replace(
            "xview3_dcells/", "xview3_dcells_gen1/").replace('"generation": 0', '"generation": 1'))
    shutil.rmtree(w.top / "cache" / "xview3_t")
    shutil.rmtree(w.top / "cache" / "xview3_dcells")
    for g in tcl.RECORD_GROUPS:
        w.section.pop(g)
    r = w.verify(generation=1)
    assert r["ok"] is True, r["problems"]
    assert all("_gen1/" in n for n in r["files"])


def test_verify_t_refuses_arguments_out_of_form(w):
    for over in ({"stage": "t-infer"}, {"t_order": []}, {"d_order": ["d_1", "t_b"]}, {"generation": -1}):
        with pytest.raises(ValueError):
            w.verify(**over)
    w.section["events"] = [{"kind": "stale_reason", "module": "m.py", "entries": [_why(A, B, ["labels"])]}]
    with pytest.raises(ValueError, match="unknown cache kinds"):
        w.verify()


def _prov(**kw):
    return lambda a, m: m["provenance"].update(kw)


def _old_producers(a, m):
    """A provenance of the 16 phase-1 producers only: a change of xp2cache.py would not be seen."""
    m["provenance"]["modules"] = {k: v for k, v in m["provenance"]["modules"].items() if k in xrun.PRODUCERS}


def _unlink(w):
    (w.top / tcl.t_cache_path("t_b", "groups")).unlink()


def _unlink_d(w):
    (w.top / tcl.d_cells_path("d_2", "cfar_cells_160")).unlink()


def _truncate(w):
    p = w.top / tcl.t_cache_path("t_missing", "bmax")
    data = p.read_bytes()[:300]
    p.write_bytes(data)
    w.record("t_missing")["caches"]["bmax"]["sha256"] = xrun.sha256_bytes(data)


def _other_scene(w):
    for kind in tcl.T_SCENE_KINDS:
        data = (w.top / tcl.t_cache_path("t_missing", kind)).read_bytes()
        (w.top / tcl.t_cache_path("t_b", kind)).write_bytes(data)
        w.record("t_b")["caches"][kind]["sha256"] = xrun.sha256_bytes(data)


def _as_validation(w):
    """The geometry of the right scene under the wrong split, consistent in itself."""
    def fn(a, m):
        m["split"] = "validation"
    w.edit("t_b", "geometry", fn)


def _record_path(w):
    w.record("t_b")["caches"]["sea"]["path"] = tcl.t_cache_path("t_missing", "sea")


def _no_gate(w):
    """No gate report, neither in the record of t_b nor in the provenance of its caches: the two agree."""
    w.record("t_b").pop("gate_report_sha256")
    for kind in tcl.T_SCENE_KINDS:
        w.edit("t_b", kind, lambda a, m: m["provenance"].pop("gate_report_sha256"))


FILE_BREAKS = {
    "missing file": (_unlink, "t_b/groups.npz: missing"),
    "missing D file": (_unlink_d, "d_2/cfar_cells_160.npz: missing"),
    "does not load": (_truncate, "t_missing/bmax.npz: does not load"),
    "SHA-256": (lambda w: w.record("d_1")["caches"]["cfar_cells_400"].update(sha256=OTHER),
                "d_1/cfar_cells_400.npz: SHA-256 differs"),
    "file changed": (lambda w: w.edit("t_b", "sea", lambda a, m: m.update(note="x"), record=False),
                     "t_b/sea.npz: SHA-256 differs"),
    "no SHA-256": (lambda w: w.record("t_b")["caches"]["sea"].pop("sha256"), "t_b/sea.npz: SHA-256 differs"),
    "no cache record": (lambda w: w.record("t_b")["caches"].pop("validity"), "t_b/validity.npz: no cache record"),
    "record of another file": (_record_path, "t_b/sea.npz: no cache record"),
    "provenance kind": (lambda w: w.edit("t_b", "sea", _prov(kind="landmask")),
                        "t_b/sea.npz: the provenance names another"),
    "provenance rule": (lambda w: w.edit("t_b", "sea", _prov(rule_version="3.0")), "the provenance names another"),
    "provenance gate": (lambda w: w.edit("d_1", "cfar_cells_160", _prov(gate_report_sha256=OTHER)),
                        "d_1/cfar_cells_160.npz: the provenance names another"),
    "record gate": (lambda w: w.record("t_b").update(gate_report_sha256=OTHER), "the provenance names another"),
    "no gate": (_no_gate, "t_b/sea.npz: the provenance names another"),
    "no provenance": (lambda w: w.edit("t_b", "bmax", lambda a, m: m.pop("provenance")), "bmax.npz: no provenance"),
    "provenance without modules": (lambda w: w.edit("t_b", "bmax", _prov(modules=None)), "bmax.npz: no provenance"),
    "phase-1 producers": (lambda w: w.edit("t_b", "bmax", _old_producers),
                          "t_b/bmax.npz: the provenance does not name exactly the producing modules"),
    "geometry unreadable": (lambda w: w.edit("t_b", "geometry", lambda a, m: a.pop("size")),
                            "geometry.npz: geometry unreadable"),
    "caches of another scene": (_other_scene, "t_b/geometry.npz: the geometry is that of t_missing (public)"),
    "another split": (_as_validation, "t_b/geometry.npz: the geometry is that of t_b (validation)"),
    "NaN": (lambda w: w.edit("t_b", "cfar_cells_400", _at("score_CFAR", _scorable, np.nan)), "cfar_cells_400.npz: "),
    "corrupt D cells": (lambda w: w.edit("d_2", "cfar_cells_160", _at("score_CFAR", _scorable, np.inf)),
                        "d_2/cfar_cells_160.npz: score_CFAR is not +inf exactly"),
}


@pytest.mark.parametrize("what", FILE_BREAKS)
def test_verify_t_finds_each_defect_of_a_file(w, what):
    """One broken file: the problem names it, the file is not ok, its scene is not cross-checked (a problem too), and
    nothing is reported as stale."""
    brk, says = FILE_BREAKS[what]
    brk(w)
    r = w.verify()
    assert r["ok"] is False and any(says in p for p in r["problems"]), r["problems"]
    assert 0 < r["n_files_ok"] < r["n_files"] == N_FILES and r["n_problems"] == len(r["problems"])
    assert r["stale"] == []
    assert any("not cross-checked" in p for p in r["cross"]["problems"]) and set(r["cross"]["problems"]) <= set(
        r["problems"])
    bad = {n for n, st in r["files"].items() if not st["ok"]}
    assert bad == {n for n, st in r["files"].items() if st["problems"]} and r["n_files_ok"] == N_FILES - len(bad)
    assert len({r["files"][n]["scene"] for n in bad}) == 1  # the other scenes are still verified


def _finite_shift(key):
    """Scores moved where they are finite: consistent in itself, not the recomputation."""
    def fn(a, m):
        a[key][np.isfinite(a[key])] += 0.5
    return fn


def _sealed_edit(w, kind, fn):
    """A sealed phase-1 cache of d_1 changed on disk."""
    p = w.top / xphase1.scene_cache_name("d_1", kind)
    arrays, meta = xrun.read_cache_npz(p)
    fn(arrays, meta)
    p.write_bytes(xp1cache.npz_bytes(arrays, meta))
    return xrun.sha256_file(p)


def _sealed_followed(w, kind, fn):
    """A sealed cache of d_1 changed, with the new SHA-256 in the record and in both fine-cell caches: only the
    recomputation sees it."""
    sha = _sealed_edit(w, kind, fn)
    w.record("d_1")["inputs"][kind] = sha
    for k in FINE:
        w.edit("d_1", k, lambda a, m: m["inputs"].update({kind: sha}))


def _land_on_nodata(w):
    """One block of N marked land, with its item 8 record and completion record: inside E either way, so every
    other recomputation but f_land is unchanged."""
    N = xrun.read_cache_npz(w.top / tcl.t_cache_path("t_b", "validity"))[0]["N"]

    def fn(a, m):
        a["L_V1"][tuple(np.argwhere(N & ~a["L_V1"])[0])] = True
        m["item8_masks"]["V1"]["n_land"] += 1
    w.edit("t_b", "landmask", fn)
    w.section["t_item8_completion"]["t_b"]["counts"]["n_land"] += 1


def _flip(*keys):
    """One cell of the group grids changed to the other code, the same cell in each."""
    def fn(a, m):
        for k in keys:
            a[k][0, 0] = 1 - a[k][0, 0]
    return fn


CROSS_BREAKS = {
    "item 8 footprint": (lambda w: w.item8["t_b"].update(footprint=[0.0, 0.0, 1.0, 1.0]),
                         "t_b: footprint differs from G0-X item 8"),
    "item 8 region": (lambda w: w.item8["t_b"].update(region="Iceland"), "t_b: region differs from G0-X item 8"),
    "item 8 grid": (lambda w: w.item8["t_b"].update(n_cells=7), "t_b: n_cells differs from G0-X item 8"),
    "item 8 value counts": (lambda w: w.item8["t_b"]["counts"].update(n_floor=-1),
                            "t_b: counts differs from G0-X item 8"),
    "item 8 units": (lambda w: w.item8["t_missing"].update(n_units=1), "t_missing: n_units differs from G0-X item 8"),
    "no item 8": (lambda w: w.item8.pop("t_b"), "t_b: recomputation failed: ValueError: no logged item 8 details"),
    "land on no-data": (_land_on_nodata, "t_b: L holds blocks of N"),
    "n_val": (lambda w: w.edit("t_b", "landmask", lambda a, m: m["item8_masks"]["V1"].update(n_val=5)),
              "t_b: the n_val of the mask record"),
    "cfar_cells": (lambda w: w.edit("t_b", "cfar_cells", _finite_shift("score_CFAR")),
                   "t_b: cfar_cells at 800 px differs from the cache"),
    "cfar_cells_400": (lambda w: w.edit("t_missing", "cfar_cells_400", _finite_shift("score_CFAR_VH")),
                       "t_missing: cfar_cells_400: score_CFAR_VH differs from its recomputation"),
    "cfar_cells_160": (lambda w: w.edit("t_b", "cfar_cells_160", _finite_shift("score_CFAR")),
                       "t_b: cfar_cells_160: score_CFAR differs from its recomputation"),
    "land share": (lambda w: w.edit("t_b", "groups", _put(f_land=lambda a: a["f_land"] * 0.5)),
                   "t_b: array 'f_land' differs"),
    "official land share": (lambda w: w.edit("t_b", "groups", _put(f_off=lambda a: 1.0 - a["f_off"])),
                            "t_b: array 'f_off' differs"),
    "contour groups": (lambda w: w.edit("t_b", "groups", _flip("group_contour")),
                       "t_b: array 'group_contour' differs"),
    "primary groups": (lambda w: w.edit("t_b", "groups", _flip("group", "group_b")), "t_b: array 'group_b' differs"),
    "primary groups of C-X3": (lambda w: w.edit("t_missing", "groups", _flip("group", "group_contour")),
                               "t_missing: array 'group_contour' differs"),
    "C-X3 reason": (lambda w: w.edit("t_missing", "groups", _meta(cx3_reason="crs")),
                    "t_missing: recomputation failed: ValueError: groups.npz and official.npz disagree on C-X3"),
    "sea": (lambda w: w.edit("t_b", "sea", _put(s_sea=lambda a: a["s_sea"] * 0.5)), "t_b: sea: s_sea differs"),
    "sea_o": (lambda w: w.edit("t_b", "sea", _put(s_sea_o=lambda a: a["s_sea"])), "t_b: sea: s_sea_o differs"),
    "sea of C-X3": (lambda w: w.edit("t_b", "sea", lambda a, m: (a.pop("s_sea_o"), m.update(
        cx3=True, f_off_status="unavailable_cx3"))), "t_b: recomputation failed: KeyError"),
    "completion counts": (lambda w: w.section["t_item8_completion"]["t_b"]["counts"].update(n_ak_units=3),
                          "t_b: the t_item8_completion record differs"),
    "completion verdict": (lambda w: w.section["t_item8_completion"]["t_missing"].update(passed=False),
                           "t_missing: the t_item8_completion record differs"),
    "D cells": (lambda w: w.edit("d_2", "cfar_cells_160", _finite_shift("score_CFAR")),
                "d_2: cfar_cells_160: score_CFAR differs from its recomputation"),
    "D inputs of the record": (lambda w: w.record("d_1")["inputs"].update(landmask=OTHER),
                               "d_1: the inputs of the d_cells record are not the sealed caches"),
    "D inputs of the cache": (lambda w: w.edit("d_1", "cfar_cells_400", lambda a, m: m["inputs"].update(bmax=OTHER)),
                              "d_1: cfar_cells_400: metadata inputs differs from its recomputation"),
    "sealed cache changed": (lambda w: _sealed_edit(w, "bmax", lambda a, m: m.update(note="x")),
                             "d_1: the inputs of the d_cells record are not the sealed caches"),
    "sealed cache changed and followed": (lambda w: _sealed_followed(w, "bmax", _finite_shift("bmax_max")),
                                          "d_1: cfar_cells_400: score_CFAR differs"),
    "sealed footprint": (lambda w: _sealed_followed(w, "geometry", lambda a, m: a["footprint"].fill(np.nan)),
                         "phase2.locations: recomputation failed: ValueError: a footprint is four finite numbers"),
    "location": (lambda w: w.section["locations"]["location_of"].update(t_b=2),
                 "phase2.locations: ['location_of'] differ from the geometry caches"),
    "region": (lambda w: w.section["locations"]["region_of"].update(d_2="Iceland"), "phase2.locations: ['region_of']"),
    "shared": (lambda w: w.section["locations"].update(shared=[]), "phase2.locations: ['shared']"),
    "footprint": (lambda w: w.section["locations"]["footprint_of"].update(t_b=[0.0, 0.0, 1.0, 1.0]),
                  "phase2.locations: ['footprint_of']"),
    "number of locations": (lambda w: w.section["locations"].update(n_locations=2),
                            "phase2.locations: ['n_locations']"),
}


@pytest.mark.parametrize("what", CROSS_BREAKS)
def test_verify_t_finds_each_disagreement_between_caches_and_records(w, what):
    """Every file consistent in itself, with the SHA-256 of its record: the recomputation or the record names it."""
    brk, says = CROSS_BREAKS[what]
    brk(w)
    r = w.verify()
    assert r["ok"] is False and r["n_files_ok"] == N_FILES and r["cross"]["ok"] is False and r["stale"] == []
    assert any(says in p for p in r["cross"]["problems"]) and r["problems"] == r["cross"]["problems"], r["problems"]


@pytest.mark.parametrize("field, value", [
    ("cx3", True), ("cx3_reason", "crs"), ("official_status", "unavailable"), ("n_cells", 7), ("n_units", 1),
    ("region", "Iceland"), ("footprint", [0.0, 0.0, 1.0, 1.0]), ("land_blocks_V1", -1), ("item8_masks", {})])
def test_verify_t_compares_the_scene_record_with_the_caches(w, field, value):
    """What pass-t wrote about a T scene is what its caches hold; the C-X3 state of the record is the one that seal-t
    and the outcome guard compare with G0-X item 7."""
    assert w.record("t_b")[field] != value
    w.record("t_b")[field] = value
    r = w.verify()
    assert r["problems"] == [f"t_b: {field} of the pass_t_scene record differs from the caches"]


def test_verify_t_recomputes_the_d_fine_cells_from_v1(w, made):
    """Rule section 3 C2-X and DEC22 item 15 (b): the sealed landmask of a D scene holds three variants. With V2 and V3
    unlike V1 the fine cells of V1 pass, and the fine cells of another variant are refused at both cell sizes although
    the cache, its metadata and the record agree."""
    def no_land(a, m):
        for v in ("V2", "V3"):
            a[f"L_{v}"][:] = False
            m["item8_masks"][v]["n_land"] = 0
    _sealed_followed(w, "landmask", no_land)
    r = w.verify()
    assert r["ok"] is True and r["problems"] == []
    (la, lm), (va, _), (ba, _) = (xrun.read_cache_npz(w.top / xphase1.scene_cache_name("d_1", k))
                                  for k in ("landmask", "validity", "bmax"))
    geom = made[1]["d_1"]
    assert xphase1.check_cache("landmask", la, {k: x for k, x in lm.items() if k != "provenance"}, geom) == []
    assert la["L_V1"].any() and not la["L_V2"].any() and not la["L_V3"].any()
    for cell, cf in xp2cache.d_cells_compute(geom, xp1cache.bmax_from_cache(ba), la["L_V3"], va["N"]).items():
        arrays = xp2cache.fine_cells_cache(geom, cf, cell=cell, inputs=w.record("d_1")["inputs"])[0]
        w.edit("d_1", f"cfar_cells_{cell}", lambda a, m: a.update(arrays))
    r = w.verify()
    assert r["ok"] is False and r["n_files_ok"] == N_FILES
    for cell in (400, 160):
        assert f"d_1: cfar_cells_{cell}: n_sea differs from its recomputation" in r["problems"]


@pytest.mark.parametrize("group, sid", [("pass_t", "t_b"), ("d_cells", "d_1"), *((g, "t_b") for g in LEARNED)])
@pytest.mark.parametrize("wrong", [{"scene": "zzz"}, {"generation": 7}, {"scene": None}])
def test_verify_t_compares_the_scene_and_the_generation_of_each_record(w, group, sid, wrong):
    """A scene record that names another scene or generation in its own fields is a problem that names its group."""
    w.section[group][sid].update(wrong)
    r = w.verify()
    assert r["ok"] is False and r["n_files_ok"] == N_FILES and len(r["problems"]) == r["n_problems"] == 1
    assert r["problems"][0].startswith(f"{sid}: the {group} record is that of scene ")


def test_verify_t_refuses_a_provenance_with_another_producer(w):
    """Exactly the producers of the kind: a module more is a problem too, and it has no current SHA-256 (stale)."""
    more = "src/sarscreen/xphase2.py"
    w.edit("t_b", "bmax", lambda a, m: m["provenance"]["modules"].update({more: A}))
    r = w.verify()
    assert any("t_b/bmax.npz: the provenance does not name exactly the producing modules" in p for p in r["problems"])
    assert r["ok"] is False and r["n_files_ok"] == N_FILES - 1 and r["stale"] == [more]


def test_verify_t_counts_a_recomputation_that_cannot_run(w, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("synthetic")
    monkeypatch.setattr(xp2cache, "d_cells_compute", broken)
    r = w.verify()
    assert [p for p in r["problems"] if "recomputation failed: RuntimeError: synthetic" in p] == r["problems"]
    assert len(r["problems"]) == 4 and r["ok"] is False


def test_verify_t_needs_the_sealed_phase_1_inputs(w):
    """A sealed cache of d_1 that is gone: no geometry for its fine cells, no cross check and no location check."""
    (w.top / xphase1.scene_cache_name("d_1", "validity")).unlink()
    r = w.verify()
    assert r["ok"] is False and r["n_files_ok"] == N_FILES - 2
    assert "d_1: the sealed phase-1 inputs cannot be read (FileNotFoundError)" in r["cross"]["problems"]
    assert "d_1: not cross-checked (a cache of the scene failed its checks)" in r["cross"]["problems"]
    assert "phase2.locations: not compared (a scene failed its checks)" in r["cross"]["problems"]
    assert any("d_1/cfar_cells_400.npz: the geometry of the scene is unusable" in p for p in r["problems"])


def test_verify_t_d_footprints_come_from_the_sealed_caches(w, monkeypatch):
    """The locations are compared with the footprints that the sealed D geometry caches hold."""
    seen = []
    real = xphase2.locations
    monkeypatch.setattr(xphase2, "locations", lambda d, t, **k: seen.append((d, t)) or real(d, t, **k))
    assert w.verify()["ok"] is True
    want = [{s: xrun.read_cache_npz(w.top / name(s, "geometry"))[0]["footprint"].tolist() for s in order}
            for name, order in ((xphase1.scene_cache_name, D_ORDER), (tcl.t_cache_path, T_ORDER))]
    assert seen == [tuple(want)]


@pytest.mark.parametrize("key,drop", [
    ("phase2.t_sets", lambda s: s.pop("t_sets")), ("phase2.locations", lambda s: s.pop("locations")),
    ("phase2.pass_t.t_b", lambda s: s["pass_t"].pop("t_b")), ("phase2.d_cells.d_2", lambda s: s.pop("d_cells")),
    ("phase2.t_item8_completion.t_missing", lambda s: s["t_item8_completion"].pop("t_missing")),
    ("phase2.scls_t.t_missing", lambda s: s["scls_t"].pop("t_missing")),
    ("phase2.det_t.t_b", lambda s: s["det_t"].pop("t_b")), ("phase2.sdet_t.t_b", lambda s: s.pop("sdet_t")),
    ("phase2.t_sets", lambda s: s.update(t_sets={}))])
def test_verify_t_needs_every_listed_record(w, key, drop):
    drop(w.section)
    r = w.verify()
    assert r["ok"] is False and f"{key}: record missing" in r["problems"]


def test_verify_t_compares_the_orders_with_the_sets_record(w):
    w.section["t_sets"]["T_order"] = T_ORDER[::-1]
    assert w.verify()["problems"] == ["phase2.t_sets: T_order differs from the order verified"]
    w.section["t_sets"].update(T_order=T_ORDER, D=D_ORDER + ["d_3"])
    assert w.verify()["problems"] == ["phase2.t_sets: D differs from the order verified"]


def test_verify_t_keeps_stale_producers_apart(w):
    """A changed producer without a logged reason: ok is False, the module is in "stale", but no problem and no file
    count names it, so the driver can print it after the seal (DEC23 item 10). A logged chain covers exactly the kinds
    it names."""
    m = "src/sarscreen/xg0x.py"
    old = w.modules[m]
    w.modules[m] = C
    r = w.verify()
    assert r["ok"] is False and r["stale"] == [m] and r["problems"] == [] and r["n_problems"] == 0
    assert r["cross"]["ok"] is True and r["n_files_ok"] == N_FILES
    assert all(st["ok"] and st["stale"] == [m] and st["stale_accepted"] == [] for st in r["files"].values())
    assert set(r["stale"]) <= set(xphase2.LABEL_TOOL_FILES)
    w.section["events"] = [{"kind": "stale_reason", "module": m, "entries": [_why(old, B), _why(B, C, ["sea"])]}]
    r = w.verify()
    assert r["stale"] == [m] and r["ok"] is False
    assert {st["kind"] for st in r["files"].values() if not st["stale"]} == {"sea"}
    assert {st["kind"] for st in r["files"].values() if st["stale_accepted"] == [m]} == {"sea"}
    w.section["events"].append({"kind": "stale_reason", "module": m, "entries": [_why(B, C)]})
    r = w.verify()
    assert r["ok"] is True and r["stale"] == [] and all(st["stale_accepted"] == [m] for st in r["files"].values())
    w.modules["src/sarscreen/xlabels.py"] = None  # a deleted producer has no reason
    w.modules["src/sarscreen/xmask.py"] = E
    assert w.verify()["stale"] == ["src/sarscreen/xlabels.py", "src/sarscreen/xmask.py"]


# ------------------------------------------------------------------ the learned caches (R5)


def test_verify_t_judges_each_file_by_the_record_of_its_group(w):
    """The caches of a T scene come from four records (x_tcachelist.GROUP_KINDS). An entry under another group, two
    swapped records, the path of the other pass and the gate report of another step are found; a missing record leaves
    its own files without one, and the files of the other groups stay good."""
    good = copy.deepcopy(w.section)

    def bad_files(brk):
        w.section.clear()
        w.section.update(copy.deepcopy(good))
        brk(w.section)
        r = w.verify()
        assert r["ok"] is False and "t_b: not cross-checked (a cache of the scene failed its checks)" in r["problems"]
        return {st["kind"]: st["problems"] for st in r["files"].values() if st["problems"]}, r["problems"]

    none, gate = "no cache record of this file", "the provenance names another kind, rule version or gate report than"
    got, _ = bad_files(lambda s: s["pass_t"]["t_b"]["caches"].update(s["scls_t"]["t_b"].pop("caches")))
    assert got == {"scls": [none]}

    def swap(s):
        s["scls_t"]["t_b"], s["sdet_t"]["t_b"] = s["sdet_t"]["t_b"], s["scls_t"]["t_b"]
    got, _ = bad_files(swap)
    assert set(got) == {"scls", "sdet"} and all(p[0] == none and p[1].startswith(gate) for p in got.values())
    got, _ = bad_files(lambda s: s["det_t"]["t_b"]["caches"].update(det800=s["det_t"]["t_b"]["caches"]["det896"]))
    assert got == {"det800": [none, "SHA-256 differs from the record"]}
    got, _ = bad_files(lambda s: s["det_t"]["t_b"].update(gate_report_sha256=GATE))
    assert set(got) == {"det800", "det896"} and all(len(p) == 1 and p[0].startswith(gate) for p in got.values())
    for group, kinds in (("scls_t", {"scls"}), ("det_t", {"det800", "det896"}), ("sdet_t", {"sdet"})):
        got, problems = bad_files(lambda s: s[group].pop("t_b"))
        assert set(got) == kinds and all(p[0] == none for p in got.values())
        assert problems[0] == f"phase2.{group}.t_b: record missing"


def test_verify_t_wants_exactly_the_producers_of_each_kind(w):
    """DEC25 item 3 (k): 21 producers for a learned cache, 18 for every other one (and for the D fine cells). The
    list of the other kind is refused in both directions, although every hash in it is the current one."""
    mods = w.modules
    assert len(mods) == 21
    n18, n21 = ({m: mods[m] for m in names} for names in (xp2run.P2_PRODUCERS, xp2run.INFER_PRODUCERS))
    says = "the provenance does not name exactly the producing modules"
    want = []
    for sid, kind, modules in (("t_b", "scls", n18), ("t_b", "det896", n18), ("t_missing", "sdet", n18),
                               ("t_b", "sea", n21), ("d_1", "cfar_cells_400", n21)):
        w.edit(sid, kind, _prov(modules=modules))
        want.append((sid, kind))
        r = w.verify()
        assert {(st["scene"], st["kind"]): st["problems"] for st in r["files"].values() if st["problems"]} == {
            x: [says] for x in want}
        assert r["stale"] == [] and r["n_files_ok"] == N_FILES - len(want)


def test_stage_t_pass_ignores_the_learned_caches(w):
    """The first stage asks for the ten kinds of pass-t and the fine cells only: the same result with the learned
    caches and records sound, damaged and gone, while t-scores finds each state."""
    want = w.verify(stage="t-pass")
    assert want["ok"] is True and want["n_files"] == want["n_files_ok"] == N_PASS == 24
    assert {st["kind"] for st in want["files"].values()} == set(tcl.T_SCENE_KINDS)
    w.edit("t_b", "scls", _cell("CLS800", (0, 0), -np.inf))
    w.section["sdet_t"]["t_b"]["units"] = 99
    assert w.verify(stage="t-pass") == want and w.verify()["ok"] is False
    for sid in T_ORDER:
        for kind in tcl.T_INFER_KINDS:
            (w.top / tcl.t_cache_path(sid, kind)).unlink()
    for g in LEARNED:
        w.section.pop(g)
    assert w.verify(stage="t-pass") == want
    r = w.verify()
    assert r["n_files"] - r["n_files_ok"] == N_FILES - N_PASS and {
        st["kind"] for st in r["files"].values() if "missing" in st["problems"]} == set(tcl.T_INFER_KINDS)


def test_a_changed_xp2infer_makes_the_learned_caches_stale_only(w):
    """An edit of xp2infer.py, xnet.py or xdetect.py touches the four learned kinds; a logged reason takes their names
    and covers the kinds it names."""
    for m in ("src/sarscreen/xp2infer.py", "src/sarscreen/xnet.py", "src/sarscreen/xdetect.py"):
        old, w.modules[m] = w.modules[m], B
        r = w.verify()
        assert r["ok"] is False and r["stale"] == [m] and r["problems"] == []
        assert {st["kind"] for st in r["files"].values() if st["stale"]} == set(tcl.T_INFER_KINDS)
        w.section["events"] = [{"kind": "stale_reason", "module": m, "entries": [_why(old, B, ["scls", "det800"])]}]
        r = w.verify()
        assert {st["kind"] for st in r["files"].values() if st["stale"]} == {"det896", "sdet"}
        assert xphase2.stale_reason_olds_t([(k, old) for k in tcl.T_INFER_KINDS], B, [_why(old, B, ["scls"])],
                                           ["sdet"]) == [old]
        w.section["events"][0]["entries"].append(_why(old, B, ["det896", "sdet"]))
        assert w.verify()["ok"] is True
        w.modules[m] = old


def _with(**edits):
    """One element of each named array changed: name=(index, value)."""
    def fn(a, m):
        for k, (i, v) in edits.items():
            a[k][i] = v
    return fn


def _turned(*names):
    """The named arrays turned round."""
    return lambda a, m: a.update({k: a[k][::-1].copy() for k in names})


def _nudged(key):
    """The score of the first unit changed in its last bit."""
    def fn(a, m):
        a[key][0, 0] = np.nextafter(a[key][0, 0], 9.0)
    return fn


def _box(x, y):
    return np.array([x - 10, y - 6, x + 10, y + 6], np.float32)


NOT_AT_UNITS = "is not finite at the units and -inf at every other cell"
NOT_RUN, NOT_IN_ORDER = "a window that does not run", "the windows are not in row-major order"
NOT_A_CONF, NOT_IN_CORE = "a confidence outside [0.001, 1]", "a box centre outside the core of its window"
#: damage -> (kind, change, every problem that verify gives for it, after "t_b: <kind>.npz")
LEARNED_BREAKS = {
    "units of another mask": ("scls", _meta(units_sha256=OTHER), [": units_sha256 is not that of the validity cache"]),
    "units of another mask, det800": ("det800", _meta(units_sha256=OTHER),
                                      [": units_sha256 is not that of the validity cache"]),
    "units of another mask, det896": ("det896", _meta(units_sha256=OTHER),
                                      [": units_sha256 is not that of the validity cache"]),
    "units of another mask, sdet": ("sdet", _meta(units_sha256=OTHER),
                                    [": units_sha256 is not that of the validity cache"]),
    "weights of another SHA-256, scls": ("scls", lambda a, m: m["weights"].update({"x_scls_half.pt": GATE}),
                                         [": the weight files are not those of the scls_t record"]),
    "weights of another SHA-256, det800": ("det800", _meta(weights={"x_yolo11s_best.pt": GATE}),
                                           [": the weight files are not those of the det_t record"]),
    "weights of another SHA-256, det896": ("det896", _meta(weights={"x_yolo11s_best.pt": GATE}),
                                           [": the weight files are not those of the det_t record"]),
    "weights without a SHA-256, sdet": ("sdet", _meta(weights=["x_yolo11s_best.pt"]),
                                        [": the weight files are not those of the sdet_t record"]),
    "-inf at a unit": ("scls", _cell("CLS400", (1, 1), -np.inf), [f": CLS400 {NOT_AT_UNITS}"]),
    "+inf at a unit": ("scls", _cell("CLS800_HALF", (0, 2), np.inf), [f": CLS800_HALF {NOT_AT_UNITS}"]),
    "finite off the units": ("scls", _cell("CLS800", OUT, 0.0), [f": CLS800 {NOT_AT_UNITS}"]),
    "+inf off the units": ("scls", _cell("CLS800", OUT, np.inf), [f": CLS800 {NOT_AT_UNITS}"]),
    "DET2 -inf at a unit": ("sdet", _cell("DET2", (0, 0), -np.inf),
                            [f": DET2 {NOT_AT_UNITS}", ", f = 2: DET2 differs from its recomputation"]),
    "DET4 finite off the units": ("sdet", _cell("DET4", OUT, 0.0),
                                  [f": DET4 {NOT_AT_UNITS}", ", f = 4: DET4 differs from its recomputation"]),
    "DET2 changed at a unit": ("sdet", _cell("DET2", (0, 2), 5.0), [", f = 2: DET2 differs from its recomputation"]),
    "DET4 changed in the last bit": ("sdet", _nudged("DET4"), [", f = 4: DET4 differs from its recomputation"]),
    "DET2 of 0 with a minus sign": ("sdet", _cell("DET2", (0, 0), -0.0),
                                    [", f = 2: DET2 differs from its recomputation"]),
    "DET2 and DET4 swapped": ("sdet", lambda a, m: a.update(DET2=a["DET4"], DET4=a["DET2"]),
                              [", f = 2: DET2 differs from its recomputation",
                               ", f = 4: DET4 differs from its recomputation"]),
    "unit not in the mask, det800": ("det800", _with(unit=(-1, 5)), [f": {NOT_RUN}"]),
    "unit not in the mask, det896": ("det896", _with(unit=(-1, 5)), [f": {NOT_RUN}"]),
    "unit outside the grid": ("det896", _with(unit=(0, -1)), [f": {NOT_RUN}"]),
    "units falling, det800": ("det800", _turned("unit"), [f": {NOT_IN_ORDER}"]),
    "units falling, det896": ("det896", _turned("unit"), [f": {NOT_IN_ORDER}"]),
    "tile that does not run, f = 2": ("sdet", _with(tile_2=(-1, 99)), [f", f = 2: {NOT_RUN}"]),
    "tile that does not run, f = 4": ("sdet", _with(tile_4=(0, -1)), [f", f = 4: {NOT_RUN}"]),
    "tiles falling": ("sdet", _turned("tile_2", "box_2", "conf_2"), [f", f = 2: {NOT_IN_ORDER}"]),
    "confidence 0.0005": ("det896", _with(conf=(0, 0.0005)), [f": {NOT_A_CONF}"]),
    "confidence 1.5": ("det800", _with(conf=(1, 1.5)), [f": {NOT_A_CONF}"]),
    "confidence +inf": ("det800", _with(conf=(0, np.inf)), [f": {NOT_A_CONF}"]),
    "tile confidence 0.0005": ("sdet", _with(conf_2=(1, 0.0005)), [f", f = 2: {NOT_A_CONF}"]),
    "tile confidence 1.5": ("sdet", _with(conf_4=(2, 1.5)), [f", f = 4: {NOT_A_CONF}"]),
    "centre in the margin": ("det896", _with(box=(1, _box(47, 448))), [f": {NOT_IN_CORE}"]),
    "centre on the upper edge of the core": ("det800", _with(box=(1, _box(400, 800))), [f": {NOT_IN_CORE}"]),
    "box without an end": ("det896", _with(box=(0, np.inf)), [f": {NOT_IN_CORE}"]),
    "tile boxes moved by 300 px": ("sdet", lambda a, m: a.update(box_4=a["box_4"] + np.float32(300)),
                                   [", f = 4: DET4 differs from its recomputation"]),
    "a tile detection lost": ("sdet", lambda a, m: a.update({k: a[k][:3] for k in ("tile_2", "box_2", "conf_2")}),
                              [", f = 2: DET2 differs from its recomputation"]),
}


@pytest.mark.parametrize("what", LEARNED_BREAKS)
def test_verify_t_finds_each_damage_of_a_learned_cache(w, what):
    """Rule sections 4, 7.3 and 7.4, DEC22 item 15 (a) and DEC25 item 3: one value of one learned cache changed, with
    the SHA-256 in its record and the layout intact. Verify names the file and the failing check, and nothing else."""
    kind, fn, says = LEARNED_BREAKS[what]
    w.edit("t_b", kind, fn)
    r = w.verify()
    assert r["problems"] == r["cross"]["problems"] == [f"t_b: {kind}.npz{x}" for x in says]
    assert r["ok"] is False and r["n_files_ok"] == N_FILES and r["stale"] == []


@pytest.mark.parametrize("group", LEARNED)
@pytest.mark.parametrize("units", [4, None])
def test_verify_t_compares_the_units_of_each_learned_record(w, group, units):
    assert w.section[group]["t_b"]["units"] == 5
    w.section[group]["t_b"]["units"] = units
    assert w.verify()["problems"] == [f"t_b: the {group} record names {units!r} units, the validity cache holds 5"]


@pytest.mark.parametrize("group", LEARNED)
def test_verify_t_compares_the_weights_of_each_learned_record(w, group):
    """DEC25 item 3 (f): the SHA-256 values stand in the metadata and the record, and the two agree."""
    for weights in ({**WEIGHTS_OF[group], "x_yolo11s_best.pt" if group != "scls_t" else "x_scls_400.pt": GATE}, None):
        w.section[group]["t_b"]["weights"] = weights
        assert w.verify()["problems"] == [f"t_b: {kind}.npz: the weight files are not those of the {group} record"
                                          for kind in tcl.GROUP_KINDS[group]]


def test_a_gained_and_a_lost_unit_are_found_where_the_lists_show_nothing(w, made):
    """A window that never ran looks like one without a detection: the units of t_b changed since detect-t, by one
    unit more, and by one more and one less (no detection lies in either). Every value check and, in the second case,
    the number of units agree; only units_sha256 tells."""
    um = made[0].built["t_b"]["validity"][0]["unit_mask"]
    assert um.sum() == 5 and not um[OUT]
    sha = [f"t_b: {kind}.npz: units_sha256 is not that of the validity cache" for kind in ("det800", "det896")]
    for lost, gained, n in (((0, 1), None, 4), ((0, 1), OUT, 5)):  # cell (0, 1) is a unit now and was none then
        then = um.copy()
        then[lost] = False
        if gained:
            then[gained] = True
        old = _learned(made[1]["t_b"], then, LISTS_T_B)
        for kind in ("det800", "det896"):
            assert not set(old[kind][0]["unit"].tolist()) & {1, 5}
            w.edit("t_b", kind, lambda a, m: (a.update(old[kind][0]), m.update(old[kind][1])))
        w.section["det_t"]["t_b"]["units"] = int(then.sum())  # as detect-t wrote it then
        count = [] if n == 5 else ["t_b: the det_t record names 4 units, the validity cache holds 5"]
        assert then.sum() == n and w.verify()["problems"] == count + sha


def test_a_learned_cache_that_fails_its_reader_is_a_problem_and_no_crash(w):
    """Float64 confidences, and a file that is no cache at all: a problem of the file, and the scene is not
    cross-checked. A recomputation that raises is a problem too."""
    w.edit("t_b", "det896", lambda a, m: a.update(conf=a["conf"].astype(np.float64)))
    p = w.top / tcl.t_cache_path("t_missing", "sdet")
    p.write_bytes(b"no archive")
    w.section["sdet_t"]["t_missing"]["caches"]["sdet"]["sha256"] = xrun.sha256_file(p)
    r = w.verify()
    assert r["n_files_ok"] == N_FILES - 2 and [x.split(" ")[0] for x in r["problems"][:2]] == [
        tcl.t_cache_path("t_b", "det896") + ":", tcl.t_cache_path("t_missing", "sdet") + ":"]
    assert "ValueError" in r["problems"][0] and "does not load" in r["problems"][1]
    assert r["problems"][2:4] == [f"{sid}: not cross-checked (a cache of the scene failed its checks)"
                                  for sid in T_ORDER]


def test_verify_t_counts_a_learned_recomputation_that_cannot_run(w, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("synthetic")
    monkeypatch.setattr(xp2infer, "sdet_grid", broken)
    r = w.verify()
    assert r["ok"] is False and r["problems"] == [f"{s}: recomputation failed: RuntimeError: synthetic"
                                                  for s in T_ORDER]


def test_the_learned_cross_checks_on_a_wide_scene_and_on_one_without_a_unit():
    """3 x 6 cells, units in the first two columns and at (2, 5): at f = 2 the tiles 0, 3 and 5 of 2 x 3 run. A tile of
    the grid that holds no unit is refused, and so is the window of such a cell. A scene without a unit has empty lists
    and -inf everywhere."""
    geom = SceneGeometry("t_w", rule_v3.T_SPLIT, 2300, 4700, (0.0, 10.0, 0.0, 0.0, 0.0, -10.0), 32631)
    um = np.zeros((3, 6), bool)
    um[:, :2] = um[2, 5] = True
    assert xp2infer.tiles_of(um, 2)[0].tolist() == [0, 3, 5] and xp2infer.tiles_of(um, 4)[0].tolist() == [0, 1]

    def found(mask, lists, units):
        out = []
        c = {"validity": ({"unit_mask": mask}, {}), **_learned(geom, mask, lists)}
        xphase2._infer_cross(out, c, geom, {g: {"units": units, "weights": WEIGHTS_OF[g]} for g in LEARNED})
        return out

    rows = [(0, 148, 148, 0.5), (3, 148, 148, 0.4), (5, 448, 148, 0.3)]
    det = {k: [(0, 448, 448, 0.5), (7, 448, 448, 0.4), (17, 448, 448, 0.3)] for k in ("det800", "det896")}
    assert found(um, {**det, "sdet2": rows, "sdet4": [(0, 98, 98, 0.5), (1, 298, 498, 0.4)]}, 7) == []
    for tile in (1, 2, 4):
        bad = sorted([*rows, (tile, 148, 148, 0.6)])
        assert found(um, {**det, "sdet2": bad}, 7) == [f"sdet.npz, f = 2: {NOT_RUN}"]
    assert found(um, {"det896": [(2, 448, 448, 0.5)]}, 7) == [f"det896.npz: {NOT_RUN}"]
    assert found(np.zeros((3, 6), bool), {}, 0) == []


# ------------------------------------------------------------------ the checklist


def test_checklist_skeleton_has_the_22_items_unshared():
    a, b = xphase2.checklist_skeleton(), xphase2.checklist_skeleton()
    assert [x["item"] for x in a] == list(range(1, 23)) and len(xphase2.CHECKLIST) == 22 and a == b
    assert all(x["status"] == "not_evaluated" and set(x) == {"item", "text", "records", "status"} for x in a)
    assert len({x["text"] for x in a}) == 22 and all(x["text"].endswith(".") for x in a) and _json(a) == a
    a[0]["status"] = "met"
    a[0]["records"].append("x")
    assert b[0] == {"item": 1, "text": a[0]["text"], "records": ["guard_open"], "status": "not_evaluated"}
    assert b == xphase2.checklist_skeleton()
    assert "V1 only" in a[3]["text"] and a[3]["records"] == ["g0x.scenes", "t_item8_completion"]


# ------------------------------------------------------------------ what the module may import and name

SOURCE = Path(xphase2.__file__)


def test_source_names_no_label_module_no_other_variant_and_opens_no_file():
    """The plan's source scan. The label store and the label reader are named by no import and no call; the file name of
    the label tool stands only in LABEL_TOOL_FILES."""
    text = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(text)
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names.update(x for a in n.names for x in a.name.split("."))
            names.update((getattr(n, "module", None) or "").split("."))
    assert not names & {"xlabels", "xp2labels", "scene_masks", "torch", "ultralytics"}
    for word in ("V2", "V3", "scene_masks", "xp2labels", "scene_label_rows", "public.csv", "open(", "write_", "unlink",
                 "importlib", "__import__"):
        assert word not in text, word
    assert text.count("xlabels") == text.count('"src/sarscreen/xlabels.py"') == 1
    assert text.isascii() and max(map(len, text.splitlines())) <= 120


def test_module_level_imports_no_script():
    """The scripts are imported at call time (x_tcachelist), so the module loads from src alone."""
    top = {a.name for n in ast.parse(SOURCE.read_text(encoding="utf-8")).body if isinstance(n, ast.Import)
           for a in n.names}
    assert top == {"math", "numpy"}
    assert xphase2._tcachelist() is tcl and cl.CacheEntry is type(tcl.t_entries(
        {"t_order": ["t"], "d_order": ["d"], "generation": 0})[0])
