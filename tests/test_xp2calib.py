"""Tests of sarscreen.xp2calib (code round R6a, P2-08): the join, the 246 designs, gate V with its recheck, E1 and H1.

Every expected number is a literal that was counted outside the project code (the round's design notes and an own count
in integers); no world computes its expected value with the library. The worlds:

W20       22 scenes of 2 x 6 cells (264 units): D scenes d0 to d7 at the locations 1 to 8 (D1 = d0 to d2), T scenes
          t00 to t13 at the locations 7 to 20. Row 0 is open sea, row 1 coastal. The columns 0 to 2 hold the ships j =
          0, 1, 2 with the score location + 20 j (+ 100 in open sea); at the shared locations 7 and 8 the D scene has
          j = 0 and the T scene j = 1 and 2, and a place without a ship is an empty unit of score -5. The columns 3 to
          5 are empty units of score 240, -5 and 240, the last one AK in row 1. t05 (location 12) is the C-X3 scene,
          and its AK cell holds a ship. Every -5 unit of column 4 holds one LOW row and one object that is no ship, so
          another ship set gives other numbers; rule A calls every cell coastal, so another grouping does too.
W20u      W20 without the ships j = 2 at odd locations and without coastal ships at location 20
edge      W20 with coastal ships at the locations 1 and 2 only
none      W20 without a coastal ship (but the one in the AK cell of t05)
world C   22 scenes of 3 x 3 cells, every unit with a ship, column 0 coastal, the scores a permutation of 0 to 197
"""

import ast
import copy
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarscreen import (calibrate, rule_v3, xcalibrate, xguard, xlabels, xmask, xp1cache, xp2cache, xp2calib, xp2infer,
                       xp2run, xrun)
from sarscreen.xtypes import CfarResult, GroupResult, SceneGeometry, ValidityGrid

PROJECT = Path(__file__).resolve().parents[1]
D = tuple(f"d{k}" for k in range(8))
T = tuple(f"t{k:02d}" for k in range(14))
D2 = D[3:]
LOCATION = {**{s: k + 1 for k, s in enumerate(D)}, **{s: k + 7 for k, s in enumerate(T)}}
CX3 = "t05"
GROUPS = ("open_sea", "coastal")
G = "0123456789ab" + "c" * 52  # the gate report SHA-256 of the synthetic opening
INF = math.inf


def token(**fields):
    return xguard.synthetic_token(**{"gate_report_sha256": G, "generation": 1, **fields})


# ------------------------------------------------------------------ the worlds as numbers


def cells(kind, sid):
    """(v, ship, manual, ak) of one scene of 2 x 6 cells: the S-CFAR score without AK, ship counts, AK flags."""
    loc = LOCATION[sid]
    js = (0, 1, 2) if loc not in (7, 8) else (0,) if sid in D else (1, 2)
    v, ship, manual = np.full((2, 6), -5.0), np.zeros((2, 6), np.int32), np.zeros((2, 6), np.int32)
    for g in (0, 1):
        for j in js:
            gone = (kind == "W20u" and ((j == 2 and loc % 2 == 1) or (g == 1 and loc == 20))) or \
                (kind == "edge" and g == 1 and loc > 2) or (kind == "none" and g == 1)
            if not gone:
                v[g, j], ship[g, j], manual[g, j] = loc + 20 * j + (100 if g == 0 else 0), 1, j == 0
        v[g, 3] = v[g, 5] = 240.0
    ak = np.zeros((2, 6), bool)
    ak[1, 5] = True
    ship[1, 5] = sid == CX3
    return v, ship, manual, ak


def scene_numbers(kind, sid):
    """What scene_inputs gives for one scene of the 2 x 6 worlds, written out by hand."""
    v, ship, manual, ak = cells(kind, sid)
    group = np.array([[0] * 6, [1] * 6], np.int8)
    more = ship.copy()
    more[:, 4] += 1
    sea = np.where(ak, 0, np.clip(v, 0, 250)) * 10  # sea blocks of 2,500: score / 250 exactly
    f_land = (2500 - sea) / 2500
    scores = {k: np.where(ak, INF, v + i) for i, k in enumerate(("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB"))}
    scores.update(SEA=sea / 2500, ORACLE=ship.astype(float))
    if sid != CX3:
        scores["SEA_O"] = sea / 2500
    if sid in T:
        scores.update({k: (v + i) / 20 for i, k in enumerate(("CLS800", "CLS400", "DET2", "DET4"))})
    if sid in T or sid in D2:
        scores["CLS800_HALF"] = v / 20
    return {"arrays": {"unit_mask": np.ones((2, 6), bool), "rblock_raw": np.array([[0] * 5 + [1]] * 2, np.int32),
                       "group": group, "group_a": np.ones((2, 6), np.int8), "group_contour": group, "ak": ak,
                       "no_sea": np.zeros((2, 6), bool), "f_land": f_land, "f_off": None if sid == CX3 else f_land,
                       "n_ships": {"ship": ship, "object": more, "ship_low": more, "manual": manual},
                       "scores": scores},
            "region": "Adriatic", "cx3": sid == CX3}


def world_c(r):
    """World C: one location per scene; S-CFAR = the permuted number, S-SEA = the number / 250."""
    v = np.random.default_rng(r).permutation(198).astype(float).reshape(22, 3, 3)
    group = np.array([[1, 0, 0]] * 3, np.int8)
    one, no = np.ones((3, 3), np.int32), np.zeros((3, 3), bool)
    return {sid: {"arrays": {"unit_mask": ~no, "rblock_raw": np.zeros((3, 3), np.int32), "group": group,
                             "group_a": group, "group_contour": group, "ak": no, "no_sea": no, "f_land": 1 - v[k] / 250,
                             "f_off": 1 - v[k] / 250, "n_ships": {s: one for s in rule_v3.SHIP_SETS},
                             "scores": {"CFAR": v[k], "SEA": v[k] * 4 / 1000}},
                  "region": "Adriatic", "cx3": False} for k, sid in enumerate(D + T)}


def joined(inputs, *, location=LOCATION, manual=True):
    return xp2calib.join(token(), D, D2, T, inputs, {"location_of": dict(location)}, manual_available=manual)


@lru_cache(maxsize=None)
def world(kind):
    if isinstance(kind, int):
        return joined(world_c(kind), location={s: k + 1 for k, s in enumerate(D + T)})
    return joined({s: scene_numbers(kind, s) for s in D + T})


@lru_cache(maxsize=None)
def designs(kind="W20"):
    return xp2calib.run_designs(token(), world(kind))


@lru_cache(maxsize=None)
def gate(kind="W20"):
    return xp2calib.run_gate_v(token(), world(kind))


def entry(content, design, screen, form, alpha, method="crc"):
    key = {"design": design, "screen": screen, "form": form, "alpha": alpha, "method": method}
    got = [e for e in content["entries"] if all(e[k] == v for k, v in key.items())]
    assert len(got) == 1, key
    return got[0]


def counts(e):
    """(misses open sea, coastal, kept open sea, coastal) of an entry of designs.json."""
    p = e["pooled"]
    return tuple(p[f"smr_num_{g}"] for g in GROUPS) + tuple(
        round(p[f"kept_fraction_{g}"] * p[f"n_units_{g}"], 9) for g in GROUPS)


def strict(content):
    """The content as it comes back from its JSON file; a NaN or an infinite float is an error."""
    return json.loads(json.dumps(xrun.jsonable(content), sort_keys=True, allow_nan=False))


# ------------------------------------------------------------------ the same scenes as caches


def scene_caches(kind, sid):
    """{cache kind: (arrays, meta)} of one scene of a 2 x 6 world by the cache builders of both phases, and the score
    grid of the half-split S-CLS (None on D1). The rasters hold nothing: the numbers of ``cells`` are put in."""
    v, ship, manual, ak = cells(kind, sid)
    want = scene_numbers(kind, sid)["arrays"]
    on_t, cx3 = sid in T, sid == CX3
    geom = SceneGeometry(sid, "public" if on_t else "validation", 1600, 4800,
                         (450000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32633)
    blocks, yes = np.zeros((100, 300), bool), np.ones((2, 6), bool)
    val = ValidityGrid(np.full((100, 300), 256, np.int32), blocks, yes, want["rblock_raw"])
    off = blocks.copy()
    grp = GroupResult(want["group"], want["group_a"], None if cx3 else want["group"], want["group_contour"],
                      want["f_land"], want["f_off"], None if cx3 else off, "cx3_contour" if cx3 else "rule_b", cx3,
                      "extent" if cx3 else None)
    grids = {k: want["scores"][k] for k in xp2calib.CFAR_FAMILY}
    n_sea = np.full((2, 6), 2500)
    cf = CfarResult({}, blocks, ~blocks, n_sea, np.where(ak, 0, n_sea), ak, ~yes, grids)
    rows = [(r, c, "HIGH", "True", "manual" if manual[r, c] else "AIS") for r, c in np.argwhere(ship)]
    rows += [(r, 4, conf, vessel, "AIS") for r in (0, 1) for conf, vessel in (("LOW", "True"), ("HIGH", "False"))]
    df = pd.DataFrame([{"scene_id": sid, "file_row": i, "detect_scene_row": str(800 * r + 400),
                        "detect_scene_column": str(800 * c + 400), "confidence": conf, "is_vessel": vessel,
                        "source": source, "distance_from_shore_km": "1.0", "detect_lat": "43.0", "detect_lon": "14.0"}
                       for i, (r, c, conf, vessel, source) in enumerate(rows)])
    labels = xlabels.scene_labels(df, geom, np.broadcast_to(np.float32(1), (1600, 4800)), yes)
    item7 = xp1cache.Item7Recompute(None, {"present": True, "same_crs": True, "covers": not cx3}, off,
                                    "not_used_cx3" if cx3 else "used", None, None, cx3, "extent" if cx3 else None,
                                    32633, "synthetic")
    caches = {
        "geometry": xp1cache.geometry_cache(geom), "validity": xp1cache.validity_cache(geom, val),
        "official": xp1cache.official_cache(geom, item7, [np.array([[0.0, 0.0], [0.0, 9.0]])], member_present=True),
        "bmax": xp1cache.bmax_cache(geom, {k: blocks.astype(np.float32) for k in rule_v3.CFAR_STATISTICS},
                                    strip_rows=1600, halo=32, workers=10),
        "labels": xp1cache.labels_cache(geom, labels, yes),
        "groups": xp1cache.groups_cache(geom, grp, variant="V1", official=off),
        "cfar_cells": xp1cache.cfar_cells_cache(geom, cf, variant="V1")}
    half = want["scores"].get("CLS800_HALF")
    mask = {m: xmask.LandMaskV4(m, blocks, blocks, 0.0, 0, 0.0, 0.0, False, 0.0, 0.0, 0.0, False, 0.0, True, 0, 30000,
                                0, 0, 0, (), False) for m in xp1cache.VARIANTS}
    if not on_t:
        return {**caches, "landmask": xp1cache.landmask_cache(geom, mask, c1=False)}, half
    none = (np.zeros(0, np.int64), np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    arrays = {"scls": {k: want["scores"][k] for k in xp2infer.GRIDS["scls"]},
              "sdet": {**{k: want["scores"][k] for k in xp2infer.GRIDS["sdet"]},
                       **dict(zip(xp2infer.LISTS["sdet"], none * 2))}}
    return {**caches, "landmask": xp2cache.landmask_t_cache(geom, mask["V1"]),
            **{k: xp2infer.infer_cache(k, geom, yes, a, dict.fromkeys(xp2infer.WEIGHTS[k], "0" * 64))
               for k, a in arrays.items()}}, None


def inputs_of(kind, sid, **kw):
    caches, half = scene_caches(kind, sid)
    return xp2calib.scene_inputs(token(), sid, caches, **{"half": half, **kw})


def same_tree(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            same_tree(a[k], b[k])
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a is b or a == b


@pytest.mark.parametrize("sid", ["d0", "d3", "t00", "t01", "t05"])
def test_scene_inputs_against_the_numbers_written_out_by_hand(sid):
    """D1 without a half-split grid, D2 with one, T with the five learned grids, the C-X3 scene without S-SEA-O. S-SEA
    is rounded: 1 - (1 - x) of the land blocks is not x in floats."""
    got, want = inputs_of("W20", sid), scene_numbers("W20", sid)
    assert got["region"] == want["region"] and got["cx3"] is want["cx3"]
    same_tree(want["arrays"], got["arrays"])
    sea = got["arrays"]["scores"]["SEA"]
    assert sid != "t00" or (1.0 - got["arrays"]["f_land"] != sea).any()


def test_the_join_of_the_caches_gives_the_known_answers():
    j = joined({s: inputs_of("W20", s) for s in D + T})
    assert xp2calib.run_e1(token(), j) == xp2calib.run_e1(token(), world("W20"))
    for name, a in world("W20").table.scores.items():
        np.testing.assert_array_equal(a, j.table.scores[name], err_msg=name)


LEARNED = [("t00", "scls", "CLS800"), ("t00", "scls", "CLS400"), ("t00", "scls", "CLS800_HALF"),
           ("t00", "sdet", "DET2"), ("t00", "sdet", "DET4"), ("d3", "scls_half", "CLS800_HALF")]


def with_value(sid, kind, name, value, valid=256):
    """scene_inputs of a scene with ``value`` at one cell, and ``valid`` pixels in each of its blocks."""
    caches, half = scene_caches("W20", sid)
    arrays, meta = caches["validity"]
    count = arrays["valid_count"].copy()
    count[50:, 200:250] = valid
    caches["validity"] = ({**arrays, "valid_count": count, "N": count < 128,
                           "unit_mask": np.array([[True] * 6, [True] * 4 + [valid >= 128, True]])}, meta)
    grid = (half if kind == "scls_half" else caches[kind][0][name]).copy()
    grid[1, 4] = value
    if kind == "scls_half":
        half = grid
    else:
        caches[kind] = ({**caches[kind][0], name: grid}, caches[kind][1])
    return xp2calib.scene_inputs(token(), sid, caches, half=half)


@pytest.mark.parametrize("value", [-INF, INF, math.nan])
@pytest.mark.parametrize("sid, kind, name", LEARNED)
def test_a_learned_score_that_is_not_finite_stops(sid, kind, name, value):
    """Also NaN, which the reader of the cache would turn into an internal error. No value in the text or the record."""
    with pytest.raises(xrun.RunStop) as e:
        with_value(sid, kind, name, value)
    assert e.value.record_fields == {"reason": "learned_score_not_finite", "cache_kind": kind, "scene": sid, "count": 1}
    assert "nan" not in str(e.value).lower() and "inf" not in str(e.value).lower()


def test_every_learned_score_that_is_not_finite_is_counted():
    """Two in one grid and one in another of the same cache."""
    caches, _ = scene_caches("W20", "t00")
    arrays = {k: a.copy() for k, a in caches["scls"][0].items()}
    arrays["CLS800"][0, :2], arrays["CLS400"][1, 3] = math.nan, INF
    with pytest.raises(xrun.RunStop) as e:
        xp2calib.scene_inputs(token(), "t00", {**caches, "scls": (arrays, caches["scls"][1])})
    assert (e.value.record_fields["cache_kind"], e.value.record_fields["count"]) == ("scls", 3)


@pytest.mark.parametrize("sid, kind, name", LEARNED)
def test_what_lies_outside_the_units_is_the_layout_of_the_grids(sid, kind, name):
    """-inf in the T caches, NaN in scls_half.npz."""
    value = math.nan if kind == "scls_half" else -INF
    got = with_value(sid, kind, name, value, valid=0)["arrays"]
    np.testing.assert_array_equal(got["scores"][name][1, 4], value)
    assert not got["unit_mask"][1, 4]


def test_a_learned_cache_is_read_by_its_reader():
    caches, _ = scene_caches("W20", "t00")
    caches["scls"] = ({**caches["scls"][0]}, {**caches["scls"][1], "scene_id": "t01"})
    with pytest.raises(ValueError, match="scene_id"):
        xp2calib.scene_inputs(token(), "t00", caches)


def test_a_t_scene_without_its_learned_caches_is_an_error():
    caches, _ = scene_caches("W20", "t00")
    del caches["sdet"]
    with pytest.raises(KeyError, match="sdet"):
        xp2calib.scene_inputs(token(), "t00", caches)


# ------------------------------------------------------------------ the tables of designs


def test_the_246_entries():
    e = xp2calib.ENTRIES
    count = {}
    for x in e:
        key = (x["design"], x["method"], x["cal_pool"])
        count[key] = count.get(key, 0) + 1
        assert set(x) == {"design", "screen", "form", "alpha", "method", "cal_pool"}
    assert count == {("a", "crc", "D"): 18, ("a", "ltt", "D"): 18, ("a", "crc", "D2"): 6, ("a", "ltt", "D2"): 6,
                     ("b", "crc", "D_T"): 30, ("b", "ltt", "D_T"): 30, ("b_prime", "crc", "T"): 60,
                     ("b_prime", "ltt", "T"): 60, ("b_prime", "crc", "T_4o"): 6, ("d_a", "crc", "D"): 6,
                     ("d_b", "crc", "D_T"): 6}
    assert len({tuple(x.values()) for x in e}) == len(e) == 246
    screens = {d: {x["screen"] for x in e if x["design"] == d} for d in ("a", "b", "b_prime", "d_a", "d_b")}
    family = {"CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB"}
    assert screens == {"a": {"CFAR", "SEA", "ORACLE", "CLS800_HALF"}, "b": family | {"SEA"}, "d_a": {"CFAR"},
                       "b_prime": family | {"SEA", "CLS800", "CLS400", "DET2", "DET4", "ORACLE", "SEA_O"},
                       "d_b": {"CFAR"}}
    assert {x["cal_pool"] for x in e if x["screen"] == "CLS800_HALF"} == {"D2"}
    assert {(x["cal_pool"], x["method"]) for x in e if x["screen"] == "SEA_O"} == {("T_4o", "crc")}


_A = {"marginal": ((0, 0, 84, 84), (0, 0, 68, 68), (0, 0, 68, 68)),
      "groupwise": ((0, 0, 84, 84), (0, 0, 68, 68), (0, 0, 68, 68))}
_BP = {"marginal": ((0, 1, 68, 67), (0, 3, 68, 65), (0, 7, 68, 61)),
       "groupwise": ((0, 0, 84, 84), (1, 1, 67, 67), (3, 3, 65, 65))}
_B = {"marginal": ((0, 2, 104, 102), (0, 5, 104, 99), (0, 11, 104, 93)),
      "groupwise": ((1, 1, 103, 103), (2, 2, 102, 102), (5, 5, 99, 99))}
_OR = ((0, 0, 40, 41), (0, 0, 40, 41))
#: (design, screen): (scorable ship-bearing units per group, {form: counts at 0.02, 0.05 and 0.10}). The AK cell of t05
#: has a ship: it counts for every screen but the S-CFAR family.
W20_CRC = {
    **{("a", s): ((40, 40), _A) for s in ("CFAR",)},
    ("a", "SEA"): ((40, 41), {"marginal": ((0, 0, 84, 84), (0, 1, 68, 54), (0, 1, 68, 54)),
                              "groupwise": ((0, 0, 84, 84), (0, 1, 68, 54), (0, 1, 68, 54))}),
    ("a", "ORACLE"): ((40, 41), {f: ((0, 0, 84, 84), *_OR) for f in ("marginal", "groupwise")}),
    ("a", "CLS800_HALF"): ((40, 41), {"marginal": _A["marginal"],
                                      "groupwise": ((0, 0, 84, 84), (0, 0, 84, 84), (0, 0, 68, 68))}),
    **{("b", s): ((60, 60), _B) for s in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")},
    ("b", "SEA"): ((60, 61), {"marginal": ((0, 2, 104, 81), (0, 5, 104, 78), (0, 11, 104, 72)),
                              "groupwise": ((1, 1, 103, 130), (2, 2, 102, 81), (5, 5, 99, 78))}),
    **{("b_prime", s): ((40, 40), _BP) for s in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")},
    ("b_prime", "SEA"): ((40, 41), {"marginal": ((0, 1, 83, 82), (0, 3, 68, 52), (0, 7, 68, 48)),
                                    "groupwise": ((0, 0, 84, 84), (1, 1, 67, 76), (3, 3, 65, 52))}),
    **{("b_prime", s): ((40, 41), _BP) for s in ("CLS800", "CLS400", "DET2", "DET4")},
    ("b_prime", "ORACLE"): ((40, 41), {"marginal": ((0, 0, 40, 41), *_OR), "groupwise": ((0, 0, 84, 84), *_OR)}),
    ("b_prime", "SEA_O"): ((37, 37), {"marginal": ((0, 1, 63, 49), (0, 3, 63, 47), (0, 6, 63, 44)),
                                      "groupwise": ((0, 0, 78, 78), (1, 1, 62, 49), (3, 3, 60, 47))}),
}


def test_every_crc_entry_of_designs_a_b_and_b_prime_on_w20():
    content = designs()[1]
    seen = 0
    for (design, screen), (ships, by_form) in W20_CRC.items():
        for form, rows in by_form.items():
            for alpha, want in zip(rule_v3.ALPHAS, rows):
                e = entry(content, design, screen, form, alpha)
                assert counts(e) == want, (design, screen, form, alpha)
                assert tuple(e["pooled"][f"n_ship_bearing_{g}"] for g in GROUPS) == ships
                seen += 1
    assert seen == sum(x["method"] == "crc" and x["design"] in ("a", "b", "b_prime") for x in xp2calib.ENTRIES)


@pytest.mark.parametrize("design, screen, form, alpha, t_open, t_coastal", [
    ("a", "CFAR", "groupwise", 0.05, {101}, {1}), ("a", "CFAR", "marginal", 0.10, {4}, {4}),
    ("a", "CLS800_HALF", "groupwise", 0.10, {5.20}, {0.20}),
    ("b", "CFAR", "groupwise", 0.05, {102, 103}, {2, 3}), ("b", "CFAR", "marginal", 0.05, {5, 6}, {5, 6}),
    ("b", "CFAR_VV", "groupwise", 0.05, {103, 104}, {3, 4}), ("b", "CFAR_VH", "groupwise", 0.05, {104, 105}, {4, 5}),
    ("b", "CFAR_DB", "groupwise", 0.05, {105, 106}, {5, 6}), ("b", "SEA", "groupwise", 0.05, {0.408, 0.412},
                                                             {0.004, 0.008}),
    ("b_prime", "CFAR", "groupwise", 0.02, {"-inf"}, {"-inf"}), ("b_prime", "CFAR", "groupwise", 0.05, {109, 110},
                                                                 {9, 10}),
    ("b_prime", "CLS800", "groupwise", 0.05, {5.45, 5.50}, {0.45, 0.50}),
    ("b_prime", "CLS400", "groupwise", 0.05, {5.50, 5.55}, {0.50, 0.55}),
    ("b_prime", "DET2", "groupwise", 0.05, {5.55, 5.60}, {0.55, 0.60}),
    ("b_prime", "DET4", "groupwise", 0.05, {5.60, 5.65}, {0.60, 0.65}),
    ("b_prime", "ORACLE", "groupwise", 0.05, {0.5}, {0.5}),
    ("b_prime", "SEA_O", "groupwise", 0.05, {0.436, 0.440}, {0.036, 0.040}),
    ("b_prime", "SEA_O", "groupwise", 0.02, {"-inf"}, {"-inf"})])
def test_the_thresholds_of_each_screen(design, screen, form, alpha, t_open, t_coastal):
    """Also the S-SEA scores on the grid (DEC27 item 4): unrounded, row 4o would give 0.435 and 0.439."""
    folds = entry(strict(designs()[0]), design, screen, form, alpha)["folds"]
    assert ({f["open_sea"]["t"] for f in folds}, {f["coastal"]["t"] for f in folds}) == (t_open, t_coastal)


@pytest.mark.parametrize("screen, low, high, size", [
    *[(s, -14, 14, 2802) for s in ("CLS800", "CLS400", "CLS800_HALF", "DET2", "DET4")], ("SEA", 0, 1, 1002),
    ("SEA_O", 0, 1, 1002), *[(s, -10, 250, 26002) for s in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")]])
def test_the_threshold_grid_of_each_screen(screen, low, high, size):
    """Rule section 5.1; the world has no learned score below -0.25, where the grid of S-CFAR would give -inf."""
    grid = xp2calib._grid(screen)
    assert (grid[0], grid[1], grid[-1], grid.size) == (-INF, low, high, size)


def test_the_folds_of_each_design():
    """Scenes held out, numbers of calibration units and feasibility; design (a) D2, row 4o without the C-X3 scene."""
    th = strict(designs()[0])
    assert th["scenes"] == [*D, *T]
    assert th["scene_sets"] == {"D": [*D], "D2": [*D2], "T": [*T], "D_T": [*D, *T],
                                "T_4o": [s for s in T if s != CX3]}
    assert set(th) == {"scenes", "scene_sets", "entries"}
    (a,) = entry(th, "a", "CFAR", "marginal", 0.02)["folds"]
    assert a["eval"] == [*T]
    assert a["open_sea"] == a["coastal"] == {"t": "-inf", "n": 40, "feasible": False}
    (half,) = entry(th, "a", "CLS800_HALF", "groupwise", 0.05)["folds"]
    assert half["eval"] == [*T] and half["open_sea"] == half["coastal"] == {"t": "-inf", "n": 11, "feasible": False}
    b = entry(th, "b", "CFAR", "groupwise", 0.05)["folds"]
    assert [f["name"] for f in b] == [f"holdout_{k:02d}" for k in range(1, 21)]
    assert b[6]["eval"] == ["d6", "t00"] and b[7]["eval"] == ["d7", "t01"] and b[19]["eval"] == ["t13"]
    assert {(f[g]["n"], f[g]["feasible"]) for f in b for g in GROUPS} == {(57, True)}
    bp = entry(th, "b_prime", "CFAR", "groupwise", 0.05)["folds"]
    assert [f["eval"] for f in bp] == [[s] for s in T]
    assert [f["coastal"]["n"] for f in bp] == [38, 38] + [37] * 12
    o = entry(th, "b_prime", "SEA_O", "groupwise", 0.05)["folds"]
    assert len(o) == 13 and [CX3] not in [f["eval"] for f in o]
    for e in th["entries"]:
        for f in e["folds"]:
            assert set(f) == {"name", "eval", *GROUPS}
            assert all(set(f[g]) == {"t", "n", "feasible"} for g in GROUPS)
            assert e["form"] == "groupwise" or f["open_sea"] == f["coastal"]


def test_ltt_runs_beside_crc():
    """Binary losses have the exact binomial p-value (rule section 5.4), delta = 0.10. n = 57 per group: 0.98 ** 57 =
    0.316 (keep all); 0.95 ** 57 = 0.054, one miss 0.215; at 0.10 two misses have 0.067 and three 0.166. Design
    (a), n = 20: 0.95 ** 20 = 0.36 and 0.90 ** 20 = 0.12 lie above delta."""
    content = designs()[1]
    got = [counts(entry(content, "b", "CFAR", "groupwise", a, "ltt")) for a in rule_v3.ALPHAS]
    assert got == [(0, 0, 132, 132), (1, 1, 103, 103), (3, 3, 101, 101)]
    assert [counts(entry(content, "a", "CFAR", "groupwise", a, "ltt")) for a in rule_v3.ALPHAS] == [(0, 0, 84, 84)] * 3


def test_ltt_of_design_b_prime():
    """n = 37 or 38 per group, 74 or 76 for both. Group-wise: 0.95 ** 38 = 0.142 (keep all); at 0.10 no miss for n = 37
    (one has 0.104) and one for n = 38 (0.095), the folds of the shared locations, which miss nothing. Marginal: at 0.05
    no miss (one has 0.110 and 0.101); at 0.10 three (0.054), not four (0.126), of the coastal scores 9, 10, ..., so the
    ships at the locations 9 to 12 are missed."""
    content = designs()[1]
    for form, want in (("groupwise", [(0, 0, 84, 84), (0, 0, 84, 84), (1, 1, 67, 67)]),
                       ("marginal", [(0, 0, 84, 84), (0, 1, 68, 67), (0, 4, 68, 64)])):
        assert [counts(entry(content, "b_prime", "CFAR", form, a, "ltt")) for a in rule_v3.ALPHAS] == want


def test_design_d_stores_null_for_an_infeasible_fold():
    """Location-level CRC needs 49, 19 and 9 calibration locations (rule section 5.5): (d-b) has 19, (d-a) 8."""
    th, de = (strict(x) for x in designs())
    assert {"pooled" in e for e in de["entries"] if e["design"] in ("d_a", "d_b")} == {False}
    for form in ("marginal", "groupwise"):
        for alpha in rule_v3.ALPHAS:
            (f,) = entry(th, "d_a", "CFAR", form, alpha)["folds"]
            assert f["eval"] == [*T] and f["open_sea"] == f["coastal"] == {"t": None, "n": 8, "feasible": False}
            s = entry(de, "d_a", "CFAR", form, alpha)["summary"]
            assert s["groups"]["coastal"]["n_feasible"] == 0 and s["groups"]["coastal"]["smr"] is None
        folds = entry(th, "d_b", "CFAR", form, 0.02)["folds"]
        assert len(folds) == 20 and all(f[g] == {"t": None, "n": 19, "feasible": False} for f in folds for g in GROUPS)

    def got(form, alpha):
        s = entry(de, "d_b", "CFAR", form, alpha)["summary"]["groups"]
        return tuple(s[g][k] for k in ("n_feasible", "smr_num", "kept") for g in GROUPS)

    assert got("groupwise", 0.05) == (20, 20, 1, 1, 103, 103)
    assert got("marginal", 0.05) == (20, 20, 0, 1, 104, 103)
    assert got("groupwise", 0.10) == (20, 20, 4, 4, 100, 100)
    t = {f["coastal"]["t"] for f in entry(th, "d_b", "CFAR", "groupwise", 0.05)["folds"]}
    assert t == {1, 2}


def test_design_d_with_a_location_without_coastal_ships():
    """W20u has no coastal ship at location 20: only the fold of location 20 keeps 19 coastal calibration locations."""
    th, de = (strict(x) for x in designs("W20u"))
    folds = entry(th, "d_b", "CFAR", "groupwise", 0.05)["folds"]
    assert [f["coastal"]["feasible"] for f in folds] == [False] * 19 + [True]
    assert [f["coastal"]["n"] for f in folds] == [18] * 19 + [19]
    assert all(f["coastal"]["t"] is None for f in folds[:19]) and all(f["open_sea"]["feasible"] for f in folds)
    s = entry(de, "d_b", "CFAR", "groupwise", 0.05)["summary"]["groups"]["coastal"]
    assert s["n_feasible"] == 1 and s["feasible_text"] == "1 of 20 folds feasible"


def test_the_e1_rule_on_the_b_prime_folds():
    """Missed: the ship at location 9 of each group; the draws go over the 14 locations of T."""
    got = designs()[1]["e1_rule_descriptive"]
    assert got["category"] == "holds" and set(got["groups"]) == set(GROUPS)
    for g in GROUPS:
        assert (got["groups"][g]["smr"], got["groups"][g]["n_undefined"]) == (1 / 40, 0)
        assert got["groups"][g]["p95"] == got["groups"][g]["p95_defined"] == pytest.approx(3 / 41, abs=1e-12)
    edge = designs("edge")[1]["e1_rule_descriptive"]["groups"]["coastal"]
    assert edge == {"smr": None, "p95": None, "p95_defined": None, "n_undefined": 10000}


def test_another_screen_of_a_table_without_its_scores_is_an_error():
    """units_for gets the scenes of every design, so a scene without a score raises instead of dropping out."""
    inputs = {s: scene_numbers("W20", s) for s in D + T}
    del inputs["t03"]["arrays"]["scores"]["DET2"]
    with pytest.raises(ValueError, match="DET2"):
        xp2calib.run_designs(token(), joined(inputs))
    inputs = {s: scene_numbers("W20", s) for s in D + T}
    del inputs["d5"]["arrays"]["scores"]["CLS800_HALF"]
    with pytest.raises(ValueError, match="CLS800_HALF"):
        xp2calib.run_designs(token(), joined(inputs))


# ------------------------------------------------------------------ the join


def test_join_gives_each_scene_its_own_region():
    inputs = {s: {**scene_numbers("W20", s), "region": f"region of {s}"} for s in D + T}
    assert joined(inputs).table.region_of_scene == tuple(f"region of {s}" for s in D + T)


def test_join_keeps_d_before_t_and_takes_the_locations_of_the_record():
    j = world("W20")
    assert j.table.scenes == D + T and j.table.n_units == 264 and j.manual_available is True
    assert j.scene_sets == {"D": tuple(range(8)), "D2": (3, 4, 5, 6, 7), "T": tuple(range(8, 22)),
                            "D_T": tuple(range(22)), "T_4o": (8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21)}
    assert j.location == {k: LOCATION[s] for k, s in enumerate(D + T)}
    assert j.table.cx3_of_scene.tolist() == [s == CX3 for s in D + T]
    assert joined({s: scene_numbers("W20", s) for s in D + T}, manual=False).manual_available is False
    with pytest.raises(ValueError, match="location"):
        joined({s: scene_numbers("W20", s) for s in D + T}, location={s: 1 for s in D})


# ------------------------------------------------------------------ E1 and H1

#: {world: per group (missed, ships, p95), category, folds kept whole, kept (b) group-wise 0.05 as fraction of 132}
E1 = {"W20": (((2, 60, 4 / 60), (2, 60, 4 / 60)), "holds", (0, 0), (102, 102)),
      "W20u": (((2, 50, 1 / 12), (2, 47, 1 / 11)), "approximately holds", (0, 0), (92, 89)),
      "edge": (((2, 60, 4 / 60), (0, 6, INF)), "approximately holds", (0, 20), (102, 132))}


@pytest.mark.parametrize("kind", E1)
def test_e1(kind):
    groups, category, whole, kept = E1[kind]
    e = xp2calib.run_e1(token(), world(kind))
    assert {k: e[k] for k in ("screen", "form", "alpha", "design", "category", "undefined_groups", "B", "seed",
                              "n_locations")} == {
        "screen": "CFAR", "form": "groupwise", "alpha": 0.05, "design": "b", "category": category,
        "undefined_groups": [], "B": 10000, "seed": 20261129, "n_locations": 20}
    for name, (num, den, p95), w, k in zip(GROUPS, groups, whole, kept):
        g = e["groups"][name]
        assert (g["smr"], g["num"], g["den"]) == (num / den, num, den)
        assert g["p95"] == pytest.approx(p95, abs=1e-12) and g["folds_kept_whole"] == w
        assert g["n_undefined"] == (1296 if p95 == INF else 0) and g["n_ship_bearing_minus_inf"] == 0
        assert g["p95_defined"] <= p95 and g["ci95"][0] <= num / den <= g["ci95"][1]
        assert e["pooled"][f"kept_fraction_{name}"] == k / 132


def test_the_secondary_numbers_of_e1_see_the_ship_in_the_ak_cell():
    p = xp2calib.run_e1(token(), world("W20"))["pooled"]
    assert (p["smr_coastal"], p["smr_all_coastal"], p["ship_weighted_miss"]) == (2 / 60, 2 / 61, 4 / 121)
    assert (p["n_ak"], p["n_ship_bearing"], p["n_ship_bearing_all"]) == (22, 120, 121)


def test_ships_in_no_sea_units_are_counted():
    """Two coastal ships of d4 (location 5) in no-sea units: score -inf, so missed and named in e1.json; a third no-sea
    unit holds no ship."""
    inputs = {s: scene_numbers("W20", s) for s in D + T}
    a = inputs["d4"]["arrays"]
    a["no_sea"] = np.zeros((2, 6), bool)
    a["no_sea"][1, [0, 1, 4]] = True
    for k in ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB"):
        a["scores"][k][1, [0, 1, 4]] = -INF
    e = xp2calib.run_e1(token(), joined(inputs))
    assert [e["groups"][g]["n_ship_bearing_minus_inf"] for g in GROUPS] == [0, 2]
    assert e["groups"]["coastal"]["den"] == 60 and e["pooled"]["n_ship_bearing_minus_inf"] == 2


def test_the_manual_only_smr_keeps_the_thresholds():
    """"manual" stands on the ships j = 0 alone, so the two missed ones stay missed among 20 per group."""
    e = xp2calib.run_e1(token(), world("W20"))
    want = {"smr": 2 / 20, "num": 2, "den": 20}
    assert e["manual"] == {"available": True, "groups": {"open_sea": want, "coastal": want}}
    j = joined({s: scene_numbers("W20", s) for s in D + T}, manual=False)
    assert xp2calib.run_e1(token(), j)["manual"] == {"available": False}
    edge = xp2calib.run_e1(token(), world("none"))["manual"]["groups"]["coastal"]
    assert edge == {"smr": None, "num": 0, "den": 0}


H1 = {"W20": (5, 60, 2242, 0), "W20u": (4, 47, 2066, 0), "edge": (5, 6, 1297, 1296)}


@pytest.mark.parametrize("kind", H1)
def test_h1(kind):
    """p = (1 + replicates with Delta <= 0, undefined ones included) / 10,001."""
    num, den, p, undefined = H1[kind]
    h = xp2calib.run_h1(token(), world(kind))
    assert set(h) == {"screen", "form", "alpha", "design", "smr_coastal", "num", "den", "delta", "p", "ci", "level",
                      "B", "B_defined", "n_undefined", "seed", "sided"}
    assert (h["screen"], h["form"], h["alpha"], h["design"], h["sided"]) == ("CFAR", "marginal", 0.05, "b", "greater")
    assert (h["smr_coastal"], h["num"], h["den"]) == (num / den, num, den)
    assert h["delta"] == pytest.approx(num / den - 0.05, abs=1e-15) and h["p"] == pytest.approx(p / 10001, abs=1e-12)
    assert (h["B"], h["n_undefined"], h["B_defined"], h["seed"]) == (10000, undefined, 10000 - undefined, 20261129)
    assert h["level"] == 0.95 and h["ci"][0] <= h["delta"] <= h["ci"][1]


def test_h1_recounted_from_the_draws():
    """The location draws of rule section 10: coastal misses 1 each at the locations 1 to 5, 3 ships at every one."""
    draws = np.random.default_rng(20261129).integers(0, 20, (10000, 20))
    assert 1 + int(((draws < 5).sum(1) <= 3).sum()) == 2242


def test_a_table_without_coastal_ships():
    """The group is undefined: null with its flag; H1 has no Delta and the p-value 1."""
    e, h = xp2calib.run_e1(token(), world("none")), xp2calib.run_h1(token(), world("none"))
    assert e["category"] == "approximately holds" and e["undefined_groups"] == ["coastal"]
    c = e["groups"]["coastal"]
    assert (c["smr"], c["p95"], c["p95_defined"], c["ci95"], c["den"], c["n_undefined"]) == (None,) * 4 + (0, 10000)
    assert c["folds_kept_whole"] == 20 and e["pooled"]["smr_coastal"] is None
    assert (e["groups"]["open_sea"]["num"], e["groups"]["open_sea"]["den"]) == (2, 60)
    assert (h["smr_coastal"], h["delta"], h["ci"]) == (None, None, None)
    assert (h["den"], h["n_undefined"], h["p"]) == (0, 10000, 1)
    strict(e), strict(h)


# ------------------------------------------------------------------ gate V


def combination(content, screen, form, alpha, method="crc"):
    (c,) = [c for c in content["combinations"]
            if (c["screen"], c["form"], c["alpha"], c["method"]) == (screen, form, alpha, method)]
    return c


#: own count: (mean, limit) of the pooled SMR, open sea and coastal
V_W20 = {("CFAR", "groupwise", 0.05): ((0.032556, 0.054487), (0.034411, 0.056476), (0.030173, 0.056100)),
         ("CFAR", "groupwise", 0.10): ((0.085386, 0.107181), (0.084929, 0.110186), (0.086643, 0.110271)),
         ("CFAR", "marginal", 0.05): ((0.041767, 0.055109), (0.0, 0.05), (0.083400, 0.060230)),
         ("SEA", "groupwise", 0.05): ((0.032774, 0.054366), (0.034411, 0.056476), (0.031076, 0.055927)),
         ("SEA", "marginal", 0.10): ((0.088572, 0.106628), (0.0, 0.1), (0.175867, 0.113073))}


def test_gate_v_passes_on_w20():
    content, decision = gate()
    assert decision == {"passed": True, "n_gated": 24, "failed": []}
    assert set(content) == {"passed", "failed", "n_splits", "combinations"}
    assert (content["passed"], content["failed"], content["n_splits"]) == (True, [], 200)
    assert [(c["screen"], c["form"], c["alpha"], c["method"]) for c in content["combinations"]] == [
        (s, f, a, m) for s in ("CFAR", "SEA") for f in ("marginal", "groupwise") for a in (0.02, 0.05, 0.10)
        for m in ("crc", "ltt")]
    for key, rows in V_W20.items():
        check = combination(content, *key)["check"]
        for name, (mean, limit) in zip(("smr", "smr_open_sea", "smr_coastal"), rows):
            assert (round(check[name]["mean"], 6), round(check[name]["limit"], 6)) == (mean, limit), (key, name)
            assert check[name]["n_splits"] == 200 and check[name]["pass"] is (mean <= limit)
            assert check[name]["guaranteed"] is (key[1] == "groupwise" or name == "smr")


def test_the_marginal_coastal_mean_is_above_its_limit_and_not_gated():
    check = combination(gate()[0], "CFAR", "marginal", 0.05)["check"]["smr_coastal"]
    assert check["pass"] is False and check["guaranteed"] is False and gate()[1]["passed"] is True


def test_ltt_is_reported_without_a_verdict():
    """Entry 1: the CRC checks gate. LTT has mean, standard error and number of splits; no limit, pass or guarantee."""
    content = gate()[0]
    for c in content["combinations"]:
        fields = {"mean", "se", "n_splits"} if c["method"] == "ltt" else \
            {"mean", "se", "n_splits", "limit", "pass", "guaranteed"}
        assert all(set(c["check"][k]) == fields for k in ("smr", "smr_open_sea", "smr_coastal"))
    assert "gate_pass" not in combination(content, "CFAR", "marginal", 0.05, "ltt")["check"]
    crc, ltt = (combination(content, "CFAR", "groupwise", 0.10, m)["check"]["smr"]["mean"] for m in ("crc", "ltt"))
    assert ltt < crc


def test_the_split_columns_hold_every_split_in_seed_order():
    c = combination(gate()[0], "CFAR", "groupwise", 0.05)
    assert set(c["splits"]) == {"smr", "smr_open_sea", "smr_coastal", "smr_all", "smr_all_open_sea", "smr_all_coastal",
                                "ship_weighted_miss", "kept_fraction", "kept_fraction_open_sea",
                                "kept_fraction_coastal"}
    assert all(len(v) == 200 for v in c["splits"].values())
    assert np.mean(c["splits"]["smr"]) == pytest.approx(0.032556, abs=1e-6)
    # split of seed 0 by hand: the evaluated half holds the units 132 to 263 of the permutation
    units = [(g, j, cells("W20", s)) for s in D + T for g in (0, 1) for j in range(6)]
    ev = np.random.default_rng(0).permutation(264)[132:]
    n_ships = sum(int(units[i][2][1][units[i][0], units[i][1]]) for i in ev)
    assert c["splits"]["ship_weighted_miss"][0] * n_ships == pytest.approx(round(c["splits"]["smr_all"][0] * n_ships))
    edge = combination(gate("edge")[0], "CFAR", "groupwise", 0.05)
    assert edge["splits"]["smr_coastal"].count(None) == 5 and edge["check"]["smr_coastal"]["n_splits"] == 195
    assert gate("edge")[1]["passed"] is True


def larger_alpha(monkeypatch):
    """The thresholds of the next larger budget, compared with the smaller one."""
    real = xcalibrate.design_c
    monkeypatch.setattr(xcalibrate, "design_c", lambda u, a, *x, **kw: real(u, 2 * a, *x, **kw))


def test_gate_v_fails_on_a_large_bias_in_both_forms(monkeypatch):
    larger_alpha(monkeypatch)
    content, decision = xp2calib.run_gate_v(token(), world("W20"))
    assert decision["passed"] is content["passed"] is False
    failed = {(f["screen"], f["form"], f["alpha"], f["key"]) for f in content["failed"]}
    assert {(s, "marginal", 0.05, "smr") for s in ("CFAR", "SEA")} <= failed
    keys = ("smr", "smr_open_sea", "smr_coastal")
    assert {(s, "groupwise", 0.05, k) for s in ("CFAR", "SEA") for k in keys} <= failed
    r = content["recheck"]
    assert r["second_computation"]["n_different"] > 2000 and r["clean"] is False


def test_an_undefined_gated_mean_is_not_a_pass():
    """No coastal ship that S-CFAR can score: no split defines the coastal mean, and validity_check would pass."""
    content, decision = gate("none")
    assert decision["passed"] is False
    assert content["failed"] == [{"screen": "CFAR", "form": "groupwise", "alpha": a, "key": "smr_coastal"}
                                 for a in rule_v3.ALPHAS]
    check = combination(content, "CFAR", "groupwise", 0.05)["check"]["smr_coastal"]
    assert check == {"mean": None, "se": None, "limit": None, "pass": None, "n_splits": 0, "guaranteed": True}
    ltt = combination(content, "CFAR", "groupwise", 0.05, "ltt")["check"]["smr_coastal"]
    assert ltt == {"mean": None, "se": None, "n_splits": 0}
    r = content["recheck"]
    assert r["second_computation"] == {"n_compared": 2424, "n_different": 0, "first_difference": None}
    assert r["new_seeds"]["passed"] is False and r["clean"] is False


# ------------------------------------------------------------------ the recheck


@pytest.mark.parametrize("kind", ["W20", "edge", 32])
def test_the_second_computation_equals_the_library(kind):
    """All 12 CRC combinations: threshold, ships and misses per group of every split, the 24 means and limits."""
    j = world(kind)
    content, _ = gate(kind)
    for screen in ("CFAR", "SEA"):
        units = xcalibrate.units_for(j.table, screen, scenes=j.scene_sets["D_T"])[0]
        for form in ("marginal", "groupwise"):
            for alpha in rule_v3.ALPHAS:
                hand = xp2calib._gate_by_hand(j.table, j.scene_sets, screen, form, alpha)
                splits = xcalibrate.design_c(units, alpha, rule_v3.threshold_grid(screen), form == "groupwise")
                assert [tuple(s) for s in hand["splits"]] == [
                    (s["t"]["open_sea"], s["n_ship_bearing_open_sea"], s["smr_num_open_sea"],
                     s["t"]["coastal"], s["n_ship_bearing_coastal"], s["smr_num_coastal"]) for s in splits]
                check = combination(content, screen, form, alpha)["check"]
                assert list(hand["checks"]) == ["smr", "smr_open_sea", "smr_coastal"][:3 if form == "groupwise" else 1]
                for key, c in hand["checks"].items():
                    assert [c["mean"], c["se"], c["limit"]] == pytest.approx(
                        [check[key]["mean"], check[key]["se"], check[key]["limit"]], abs=1e-12)
                    assert c["pass"] is check[key]["pass"]


def test_the_second_computation_uses_numpy_alone():
    """None of calibrate, xcalibrate, evaluate, stats or the rule modules is named in _gate_by_hand."""
    tree = ast.parse((PROJECT / "src/sarscreen/xp2calib.py").read_text(encoding="utf-8"))
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_gate_by_hand"]
    module = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {
        t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
        for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)} | {
        a.asname or a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    body = {n.id for s in fn.body for n in ast.walk(s) if isinstance(n, ast.Name)}
    assert body & module == {"np"}


def test_a_chance_failure_is_clean():
    """World C, r = 32: the right code fails V in marginal 0.10 on both screens; the 1,000 seeds that follow pass."""
    content, decision = gate(32)
    assert decision["passed"] is content["passed"] is False
    assert content["failed"] == [{"screen": s, "form": "marginal", "alpha": 0.10, "key": "smr"}
                                 for s in ("CFAR", "SEA")]
    check = combination(content, "CFAR", "marginal", 0.10)["check"]["smr"]
    assert (round(check["mean"], 5), round(check["limit"], 5)) == (0.10768, 0.10634)
    assert content["recheck"] == {
        "second_computation": {"n_compared": 2424, "n_different": 0, "first_difference": None},
        "new_seeds": {"first_seed": 200, "n_splits": 1000, "passed": True, "failed": []}, "clean": True}


def test_a_failure_on_the_new_seeds_is_not_clean():
    """World C, r = 525: marginal 0.02 fails again over the new seeds (mean 0.02145, limit 0.02127)."""
    r = gate(525)[0]["recheck"]
    assert r["second_computation"]["n_different"] == 0 and r["clean"] is False
    assert r["new_seeds"]["passed"] is False
    assert r["new_seeds"]["failed"] == [{"screen": s, "form": "marginal", "alpha": 0.02, "key": "smr"}
                                        for s in ("CFAR", "SEA")]


def test_a_wrong_standard_error_is_found_by_the_limits(monkeypatch):
    """World C, r = 32, with SE = sd / n in the library: 6 of 24 checks fail, the new seeds pass, the splits are right,
    and only the compared limits show the fault: 22 of 24, because the group-wise coastal 0.02 (33 of 49 units) has no
    spread on either screen."""
    real = xcalibrate.gate_v

    def wrong(splits, alpha, groupwise):
        q = real(splits, alpha, groupwise)
        for k in ("smr", "smr_open_sea", "smr_coastal"):
            q[k]["limit"] = alpha + 2 * q[k]["se"] / math.sqrt(q[k]["n_splits"])
            q[k]["pass"] = q[k]["mean"] <= q[k]["limit"]
        return q

    monkeypatch.setattr(xcalibrate, "gate_v", wrong)
    content, _ = xp2calib.run_gate_v(token(), world(32))
    r = content["recheck"]
    assert len(content["failed"]) == 6 and r["new_seeds"]["passed"] is True and r["clean"] is False
    assert r["second_computation"]["n_different"] == 22
    assert r["second_computation"]["first_difference"] == {"screen": "CFAR", "form": "marginal", "alpha": 0.02,
                                                           "key": "smr"}


@lru_cache(maxsize=None)
def one_combination():
    """(splits, checks) of the library for one combination of the world "edge"."""
    units = xcalibrate.units_for(world("edge").table, "SEA", scenes=world("edge").scene_sets["D_T"])[0]
    splits = xcalibrate.design_c(units, 0.05, rule_v3.threshold_grid("SEA"), True)
    return splits, xcalibrate.gate_v(splits, 0.05, True)


COMPARED = {
    "t_open": (("t", "open_sea"), lambda x: x + 0.001, 1), "t_coastal": (("t", "coastal"), lambda x: INF, 1),
    "ships_open": (("n_ship_bearing_open_sea",), lambda x: x + 1, 1),
    "ships_coastal": (("n_ship_bearing_coastal",), lambda x: x + 1, 1),
    "misses_open": (("smr_num_open_sea",), lambda x: x + 1, 1),
    "misses_coastal": (("smr_num_coastal",), lambda x: x + 1, 1),
    "mean": (("smr_coastal", "mean"), lambda x: x + 1e-9, 1),
    "limit": (("smr_coastal", "limit"), lambda x: x - 1e-9, 1),
    "mean_undefined": (("smr_coastal", "mean"), lambda x: None, 1),
    "limit_undefined": (("smr_coastal", "limit"), lambda x: None, 1),
    "verdict": (("smr_coastal", "pass"), lambda x: not x, 1),
    "last_digit_of_a_mean": (("smr_coastal", "mean"), lambda x: x + 1e-14, 0)}


@pytest.mark.parametrize("name", COMPARED)
def test_the_second_computation_compares_every_number(name):
    """One number of the library changed at a time: a threshold, a count or a verdict at all, a mean or a limit by more
    than 1e-12. "clean" opens the way on after a failed gate V, so each of them has to count."""
    (*path, last), change, n = COMPARED[name]
    splits, checks = copy.deepcopy(one_combination())
    of_split = "smr_coastal" not in path
    node = splits[7] if of_split else checks
    for k in path:
        node = node[k]
    old, node[last] = node[last], change(node[last])
    assert node[last] != old
    where = {"screen": "SEA", "form": "groupwise", "alpha": 0.05}
    got = xp2calib._second_computation(world("edge"), {("SEA", "groupwise", 0.05): splits},
                                       {("SEA", "groupwise", 0.05): checks})
    first = {**where, **({"seed": 7} if of_split else {"key": "smr_coastal"})}
    assert got == {"n_compared": 203, "n_different": n, "first_difference": first if n else None}


def test_one_failed_check_is_enough_for_the_recheck(monkeypatch):
    """A verdict alone is wrong: group-wise coastal 0.02 of S-CFAR, over the 200 seeds only."""
    real, calls = xcalibrate.gate_v, []

    def wrong(splits, alpha, groupwise):
        q = real(splits, alpha, groupwise)
        if groupwise and alpha == 0.02 and not calls:
            calls.append(1)
            q["smr_coastal"]["pass"] = False
        return q
    monkeypatch.setattr(xcalibrate, "gate_v", wrong)
    content, _ = xp2calib.run_gate_v(token(), world("W20"))
    one = {"screen": "CFAR", "form": "groupwise", "alpha": 0.02, "key": "smr_coastal"}
    assert content["failed"] == [one]
    assert content["recheck"] == {
        "second_computation": {"n_compared": 2424, "n_different": 1, "first_difference": one},
        "new_seeds": {"first_seed": 200, "n_splits": 1000, "passed": True, "failed": []}, "clean": False}


@pytest.mark.parametrize("fault", ["one_miss_more", "one_grid_step", "evaluated_half", "ship_set", "ak_out"])
def test_the_second_computation_finds_a_planted_fault(monkeypatch, fault):
    """On tables where V fails with the fault (world C, r = 32; the world without a coastal ship), so that the recheck
    runs."""
    real_crc, real_units, real_missed = calibrate.crc, xcalibrate.units_for, calibrate.ship_missed
    j = world(32)
    if fault == "one_miss_more":
        monkeypatch.setattr(calibrate, "crc", lambda s, w, n, a, grid, *x: real_crc(s, w, n, a + 1 / (n + 1), grid, *x))
    elif fault == "one_grid_step":
        def step(s, w, n, a, grid, *x):
            t = real_crc(s, w, n, a, grid, *x)
            t.t = grid[min(np.searchsorted(grid, t.t) + 1, grid.size - 1)]
            return t
        monkeypatch.setattr(calibrate, "crc", step)
    elif fault == "evaluated_half":  # right thresholds, but a ship up to one score above its threshold is a miss
        def missed(units, idx, thr):
            ships = real_missed(units, idx, thr)[0]
            t = np.array([thr[g].t for g in units.group[units.ship_unit[ships]]])
            return ships, units.ship_score[ships] <= t + (1 if units.score.max() > 1 else 1 / 250)
        monkeypatch.setattr(calibrate, "ship_missed", missed)
    elif fault == "ship_set":
        j = world("none")
        monkeypatch.setattr(xcalibrate, "units_for",
                            lambda t, s, **kw: real_units(t, s, **{**kw, "ship_set": "manual"}))
    else:
        j = world("none")  # S-SEA must count the ship in the AK cell of t05

        def without_ak(t, s, **kw):
            u, rows = real_units(t, s, **kw)
            return calibrate.Units(u.scene, u.score, u.group, np.where(t.ak[rows], 0, u.n_ships), u.block), rows
        monkeypatch.setattr(xcalibrate, "units_for", without_ak)
    content, decision = xp2calib.run_gate_v(token(), j)
    assert decision["passed"] is False
    r = content["recheck"]
    assert r["second_computation"]["n_different"] > 0 and r["clean"] is False
    first = r["second_computation"]["first_difference"]
    assert set(first) == {"screen", "form", "alpha", "seed"}
    assert first["screen"] == ("SEA" if fault == "ak_out" else "CFAR")


# ------------------------------------------------------------------ result content


def test_results_survive_json_and_carry_no_other_guarantee():
    """"guaranteed" stands in the CRC part of gate_v.json alone, "bound" nowhere (rule section 13)."""
    th, de = designs()
    e, h = xp2calib.run_e1(token(), world("edge")), xp2calib.run_h1(token(), world("edge"))
    v = strict(gate()[0])
    v["combinations"] = [c for c in v["combinations"] if c["method"] == "ltt"]
    for name, content in (("thresholds", th), ("designs", de), ("e1", e), ("h1", h), ("ltt", v)):
        text = json.dumps(strict(content))
        assert "guarantee" not in text and "bound" not in text and '"nan"' not in text, name
    assert strict(e)["groups"]["coastal"]["p95"] == "inf"
    seen = set()
    for a, b in zip(th["entries"], strict(th)["entries"], strict=True):  # every threshold is the same number again
        for f, back in zip(a["folds"], b["folds"], strict=True):
            for g in GROUPS:
                t = back[g]["t"]
                assert t is f[g]["t"] is None or float(t) == f[g]["t"]
                seen.add(t if isinstance(t, str) else type(t))
    assert seen == {"-inf", float, type(None)}


def test_two_computations_give_equal_content():
    a, b = (xp2calib.run_designs(token(gate_report_sha256=g * 64), world("W20")) for g in "ab")
    assert json.dumps(strict(a), sort_keys=True) == json.dumps(strict(b), sort_keys=True) == \
        json.dumps(strict(designs()), sort_keys=True)


# ------------------------------------------------------------------ folder, gate and token


def test_the_results_folder_of_an_opening():
    assert xp2calib.results_dir(token()) == xp2run.results_root() / "open_0123456789ab"
    assert xp2calib.results_dir(token(gate_report_sha256="f" * 64)).name == "open_ffffffffffff"


def test_require_gate_v_reads_the_records_of_this_opening():
    def asks(section):
        return xp2calib.require_gate_v(token(), section)

    assert asks({"gate_v": {G: {"passed": True}}}) == "passed"
    assert asks({"gate_v": {G: {"passed": False}}, "gate_v_accepted": {G: {"entry": 40}}}) == "accepted"
    other = "e" * 64
    for section, text in (({}, "gate-v"), ({"gate_v": {other: {"passed": True}}}, "gate-v"),
                          ({"gate_v": {G: {"passed": False}}}, "did not pass"),
                          ({"gate_v": {G: {"passed": False}}, "gate_v_accepted": {other: {}}}, "did not pass"),
                          ({"gate_v": {G: {"passed": None}}}, "did not pass"),
                          ({"gate_v_accepted": {G: {"entry": 40}}}, "gate-v")):
        with pytest.raises(xrun.RunRefused, match=text):
            asks(section)


def test_every_public_function_refuses_without_a_token():
    j = world("W20")
    calls = {"scene_inputs": ("d0", {}), "join": ((), (), (), {}, {}), "run_gate_v": (j,), "run_e1": (j,),
             "run_h1": (j,), "run_designs": (j,), "results_dir": (), "require_gate_v": ({},)}
    public = {n for n, f in vars(xp2calib).items() if callable(f) and not n.startswith("_") and not isinstance(f, type)
              and getattr(f, "__module__", None) == "sarscreen.xp2calib"}
    assert set(calls) == public
    for name, args in calls.items():
        kw = {"manual_available": True} if name == "join" else {}
        for bad in (None, object(), {"gate_report_sha256": G}):
            with pytest.raises(xguard.GuardRefused):
                getattr(xp2calib, name)(bad, *args, **kw)


# ------------------------------------------------------------------ scans of the source


def functions(rel):
    return [n for n in ast.parse((PROJECT / rel).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)]


@pytest.mark.parametrize("rel", ["src/sarscreen/xp2labels.py", "src/sarscreen/xp2calib.py",
                                 "src/sarscreen/xp2table.py"])
def test_the_first_statement_of_every_public_function_asks_for_the_token(rel):
    seen = 0
    for fn in functions(rel):
        if fn.name.startswith("_"):
            continue
        first = fn.body[1] if ast.get_docstring(fn) else fn.body[0]
        call = first.value if isinstance(first, (ast.Expr, ast.Assign)) else None
        assert fn.args.args[0].arg == "token", fn.name
        assert isinstance(call, ast.Call) and ast.unparse(call.func) == "xguard.require_token", fn.name
        assert ast.unparse(call.args[0]) == "token", fn.name
        seen += 1
    assert seen >= 4


#: the functions of xp2table that the timing script names too (code round R7: the folds, keep sets and detections
#: that its timed runs are compared with)
TIMING_NAMES = ("row_folds", "nominal_folds", "kept_t", "table_scene", "row_detections_t")
#: the module of the secondary items (code round R8a, sheet section 3) and the functions behind the guard that it names:
#: of xcalibrate ("design_c" only as a field of secondary_designs.json), of xdetect and of xp2table
SECONDARY = "src/sarscreen/xp2secondary.py"
SECONDARY_NAMES = ("design_location_out", "design_c", "reevaluate_folds", "official_f1", "official_f1_shore",
                   "row_folds", "nominal_folds", "row_detections_t", "kept_t", "run_matches", "entry_folds")
#: who may name the functions that read T labels or make a T outcome (QA2): {module: {function: files}}, the module
#: itself left out
CALLERS = {
    "xlabels": {"read_label_file": {"scripts/x_g0x.py", "scripts/x_phase1.py", "scripts/x_tlabels.py"}},
    "xp2run": {"t_label_root": {"src/sarscreen/xp2labels.py", "scripts/x_tlabels.py"}},
    "xcalibrate": {**{n: {"src/sarscreen/xp2calib.py"} | ({SECONDARY} if n in SECONDARY_NAMES else set()) for n in (
        "build_unit_table", "design_a", "design_location_out", "design_d_a", "design_d_b", "summarise_location_folds")},
        # xp2report: the tag and flag key "design_c" of the line check alone; tests/test_xp2report.py forbids the call
        "design_c": {"src/sarscreen/xp2calib.py", SECONDARY, "src/sarscreen/xp2report.py"},
        "reevaluate_folds": {"src/sarscreen/xp2calib.py", "src/sarscreen/xp2table.py", SECONDARY}},
    "xstats": {n: {"src/sarscreen/xp2table.py"} for n in ("location_kept_bootstrap", "fp_delta_bootstrap_ragged")},
    "xdetect": {n: {"src/sarscreen/xp2table.py"} | ({SECONDARY} if n in SECONDARY_NAMES else set()) for n in (
        "choose_r_star_v3", "official_f1", "official_f1_shore")},
    "xp2table": {n: {"scripts/x_table1.py"} | ({"scripts/x_timing.py"} if n in TIMING_NAMES else set())
                 | ({SECONDARY} if n in SECONDARY_NAMES else set()) for n in (
        "row_folds", "nominal_folds", "row_metrics", "table_scene", "row_detections_t", "kept_t", "run_matches",
        "row_matching", "official_rows", "run_family", "entry_folds")},
    "xg0x": {"item15_no_sea_ships": {"src/sarscreen/xphase1.py", "scripts/x_tlabels.py"}},
    "xmask": {"item13_scene": {"scripts/x_tlabels.py"}, "item13_report": {SECONDARY}},
}


def named_in(tree):
    """Every name that a source can call a function by: attribute, plain name, import and text (getattr)."""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.ImportFrom):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
            out.add(n.value)
    return out


def test_only_the_listed_files_name_the_functions_behind_the_guard():
    files = sorted([*(PROJECT / "src/sarscreen").glob("*.py"), *(PROJECT / "scripts").glob("*.py")])
    names = {p.relative_to(PROJECT).as_posix(): named_in(ast.parse(p.read_text(encoding="utf-8"))) for p in files}
    for module, table in CALLERS.items():
        for function, allowed in table.items():
            users = {f for f, n in names.items() if function in n and f != f"src/sarscreen/{module}.py"}
            assert users <= allowed, (module, function, users - allowed)
    assert "build_unit_table" in names["src/sarscreen/xp2calib.py"]
    assert set(CALLERS["xp2table"]) == {
        f.name for f in functions("src/sarscreen/xp2table.py") if not f.name.startswith("_")}
    assert named_in(ast.parse("from a import f\nx.g(1)\nh()\ngetattr(m, 'k')")) >= {"f", "g", "h", "k"}


def test_no_producer_of_a_t_cache_names_a_module_of_this_round():
    """A fix of the calibration code leaves the sealed caches valid (rule section 0.3; sheet section 8)."""
    ours = {"xp2calib", "xgates", "xp2labels", "xp2table", "x_calib", "x_table1", "x_tlabels", "x_outcome",
            "xtiming", "xsession", "x_timing"}  # R7
    for rel in xp2run.INFER_PRODUCERS:
        assert not ours & named_in(ast.parse((PROJECT / rel).read_text(encoding="utf-8"))), rel
    assert "src/sarscreen/xcalibrate.py" not in xp2run.INFER_PRODUCERS
    assert "src/sarscreen/xstats.py" not in xp2run.INFER_PRODUCERS
