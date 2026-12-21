"""sarscreen.xp2table (code round R6b, P2-09a): the rows of Table I, r*, the official F1 and H2 to H5.

Every expected number is a literal that was counted by hand or by the plain loops of this file, never with the module.
The worlds:

H   one T scene of 2 x 2 cells with an AK cell and a second one without a unit: keep sets of given thresholds, metrics,
    the losses (i) to (iii)
P   two T scenes, A of 2 x 3 and B of 2 x 2 units, an object at the centre of every unit and one LOW row: matching, r*,
    AP_pt and the official F1 with given thresholds
R   W20 of tests/test_xp2calib.py (22 scenes of 2 x 6 cells, T = t00 to t13) with changed scores of T, detection lists
    and one land block: everything that calibrates. ``caches_r`` holds its scenes as caches
"""

import ast
import copy
import inspect
import json
import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

import test_xp2calib as base
import test_xp2infer
from sarscreen import (calibrate, evaluate, rule, rule_v3, xdetect, xguard, xlabels, xmask, xp1cache, xp2cache,
                       xp2calib, xp2infer, xp2table, xrun, xstats)
from sarscreen.xtypes import SceneGeometry
from test_xp2calib import D, INF, T, token

SCENE_CACHES = base.scene_caches  # taken at import: tests/test_x_table1_script.py puts caches_r in its place
KEPT_BOOTSTRAP, DELTA_TEST = xstats.location_kept_bootstrap, xstats.delta_test
#: the design, the screen and the form of every calibrated row (rule section 7.8; QC16 for row 4o)
ENTRY = {"4": ("b_prime", "SEA", "groupwise"), "4o": ("b_prime", "SEA_O", "groupwise"),
         "5": ("b_prime", "CLS800", "groupwise"), "5b": ("b_prime", "CLS400", "groupwise"),
         "6": ("b_prime", "DET2", "groupwise"), "6b": ("b_prime", "DET4", "groupwise"),
         "8": ("b_prime", "CFAR", "marginal"), "9": ("b_prime", "CFAR", "groupwise"),
         "9b": ("a", "CFAR", "groupwise"), "10": ("b_prime", "ORACLE", "groupwise")}
SETTERS = ["2", "3", "4", "5", "5b", "6", "6b", "8", "9", "10"]  # C4 with entry 19
RUNS = [("1", None), ("2", None), ("3", None),
        *[(r, a) for r in ("4", "4o", "5", "5b", "6", "6b") for a in (.02, .05, .1)], ("7", None),
        *[(r, a) for r in ("8", "9", "9b", "10") for a in (.02, .05, .1)]]
NOT_REACHED = {"reached": False, "tau": None, "fp": None, "fp_per_scene": None, "recall": None}


def as_file(content):
    """The content as it comes back from its JSON file; a NaN anywhere is an error (the contract says null)."""
    text = json.dumps(xrun.jsonable(content), sort_keys=True, allow_nan=False)
    assert '"nan"' not in text
    return json.loads(text)


def runs_of(content):
    """{(row, alpha): run} of table1_rows.json or table1_match.json."""
    assert [(x["row"], x["alpha"]) for x in content["rows"]] == RUNS
    return {(x["row"], x["alpha"]): x for x in content["rows"]}


# ------------------------------------------------------------------ scenes as caches


def geometry(sid, rows, cols, split="public"):
    return SceneGeometry(sid, split, 800 * rows, 800 * cols, (450000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0), 32633)


def label_cache(geom, rows, first=0, units=True, errors=0):
    """labels.npz of [(row, col, confidence, is_vessel, source, km)], file rows from ``first``."""
    names = ("detect_scene_row", "detect_scene_column", "confidence", "is_vessel", "source", "distance_from_shore_km",
             "detect_lat", "detect_lon")
    df = pd.DataFrame([{"scene_id": geom.scene_id, "file_row": first + i,
                        **{k: v if v is None else str(v) for k, v in zip(names, (*r, 43.0, 14.0))}}
                       for i, r in enumerate(rows)], columns=["scene_id", "file_row", *names])
    units = np.full((geom.R, geom.C), units)
    labels = xlabels.scene_labels(df, geom, np.broadcast_to(np.float32(1), (geom.H, geom.W)), units)
    assert np.count_nonzero(labels.error) == errors
    return xp1cache.labels_cache(geom, labels, units)


def det_cache(kind, geom, dets):
    """det800.npz or det896.npz of [(x, y, confidence)]: box centres in scene pixels, boxes of 20 x 20 px, the windows
    in row-major order and the order given inside a window."""
    dets = sorted(dets, key=lambda d: d[1] // 800 * geom.C + d[0] // 800)  # stable
    x, y, conf = np.array(dets, np.float64).reshape(-1, 3).T
    r, c, margin = y // 800, x // 800, {"det800": 0, "det896": 48}[kind]
    wx, wy = x - 800 * c + margin, y - 800 * r + margin
    arrays = {"unit": (r * geom.C + c).astype(np.int64), "conf": conf.astype(np.float32),
              "box": np.stack([wx - 10, wy - 10, wx + 10, wy + 10], axis=1).astype(np.float32)}
    return xp2infer.infer_cache(kind, geom, np.ones((geom.R, geom.C), bool), arrays, {"x_yolo11s_best.pt": "0" * 64})


def caches_of(geom, dets, labels, land=()):
    """The caches that ``table_scene`` reads; both passes hold ``dets``; ``land``: the land blocks (16 px)."""
    L = np.zeros((geom.R * 50, geom.C * 50), bool)
    for block in land:
        L[block] = True
    mask = xmask.LandMaskV4("V1", L, L, 0.0, 0, 0.0, 0.0, False, 0.0, 0.0, 0.0, False, 0.0, True, 0, L.size, 0, 0, 0,
                            (), False)
    return {"geometry": xp1cache.geometry_cache(geom), "landmask": xp2cache.landmask_t_cache(geom, mask),
            "det800": det_cache("det800", geom, dets), "det896": det_cache("det896", geom, dets), "labels": labels}


def scene_in(cfar, group, units=True, cx3=False, ships=None, **scores):
    """One scene as xp2calib.scene_inputs gives it; where not given, a score is 1 and every unit has a ship."""
    cfar = np.array(cfar, np.float64)
    ones = np.ones(cfar.shape)
    n = {k: np.array(v, np.int64) for k, v in {**dict.fromkeys(rule_v3.SHIP_SETS, ones), **(ships or {})}.items()}
    scores = {**dict.fromkeys(("SEA", "SEA_O", "CLS800", "CLS400", "DET2", "DET4"), ones),
              **dict.fromkeys(xp2calib.CFAR_FAMILY, cfar), "ORACLE": n["ship"].astype(float), **scores}
    if cx3:
        del scores["SEA_O"]
    group = np.array(group, np.int8)
    blocks = np.broadcast_to(np.arange(cfar.shape[1], dtype=np.int32) // 5, cfar.shape)
    return {"arrays": {"unit_mask": np.full(cfar.shape, units), "rblock_raw": blocks, "group": group,
                       "group_a": group, "group_contour": None, "ak": np.isposinf(cfar),
                       "no_sea": np.zeros(cfar.shape, bool), "f_land": 0 * ones, "f_off": None if cx3 else 0 * ones,
                       "n_ships": n, "scores": {k: np.array(v, np.float64) for k, v in scores.items()}},
            "region": "Adriatic", "cx3": cx3}


def given(pairs, folds=(("t1", "t0"),), without=()):
    """The content of thresholds.json with given numbers, back from its file. ``pairs``: {row or (row, alpha): (open
    sea, coastal)}, "-inf" for the others. The folds are not in T order; row 4o leaves out the scenes ``without``."""
    def fold(row, alpha, scenes):
        a, b = pairs.get((row, alpha), pairs.get(row, (-INF, -INF)))
        return {"name": "holdout", "eval": [s for s in scenes if row != "4o" or s not in without],
                "open_sea": {"t": a, "n": 60, "feasible": True}, "coastal": {"t": b, "n": 40, "feasible": b > 0}}
    return as_file({"entries": [
        {"design": d, "screen": s, "form": f, "alpha": a, "method": "crc", "cal_pool": "T",
         "folds": [fold(row, a, scenes) for scenes in folds]}
        for row, (d, s, f) in ENTRY.items() for a in (.02, .05, .1)]})


# ------------------------------------------------------------------ world R

#: the scores of world R at T, {cache kind: {array: {(row, column): score}}}; everything else is W20. S-CFAR of the
#: empty column 4 lies between the nominal thresholds 3.719, 4.753 and 5.612
SCORES_R = {"cfar_cells": {"score_CFAR": {(0, 4): 5.2, (1, 4): 4.0}},
            "scls": {"CLS800": {(0, 3): -5.0, (0, 5): -5.0, (1, 4): 12.0}, "CLS400": {(1, 3): -5.0}},
            "sdet": {"DET2": {(0, 4): 12.0, (1, 4): 12.0}, "DET4": {(0, 4): 12.0}}}
LAND_R = ("t00", 25, 181)  # the land block (16 px) under the false positive of column 3, open sea
BORDER = "t01"  # an object that is no ship in column 5 and a detection of .99 on it, 10 px away, in column 4


def lists_r(sid):
    """{kind: [(x, y, confidence)]} of a T scene. A detection on every ship: .9 in open sea, .6 at the coast, .5 in
    column 2 there. False positives 100 px right of the centre: .8 in column 3, .55 in column 4, both groups; the 800 px
    pass lacks those of column 4."""
    ship = base.cells("W20", sid)[1]
    dets = [(800 * c + 400.5, 800 * r + 400.5, .9 if r == 0 else .5 if c == 2 else .6) for r, c in np.argwhere(ship)]
    dets += [(2900.5, 800 * r + 400.5, .8) for r in (0, 1)]
    border = [(3995.0, 600.0, .99)] if sid == BORDER else []
    return {"det800": dets + border, "det896": dets + [(3700.5, 800 * r + 400.5, .55) for r in (0, 1)] + border}


def caches_r(sid):
    """(caches, half) of one scene of world R in the form of test_xp2calib.scene_caches, a new dict at every call. D
    scenes are those of W20; a T scene also has its real det800 and det896."""
    caches, half = SCENE_CACHES("W20", sid)
    if sid in D:
        return caches, half
    geom = xp1cache.geometry_from_cache(*caches["geometry"])
    for kind, grids in SCORES_R.items():
        arrays = {k: a.copy() for k, a in caches[kind][0].items()}
        for name, cells in grids.items():
            for at, score in cells.items():
                arrays[name][at] = score
        caches[kind] = arrays, caches[kind][1]
    if sid == LAND_R[0]:
        land = caches["landmask"][0]["L_V1"].copy()
        land[LAND_R[1:]] = True
        caches["landmask"] = {"L_V1": land}, caches["landmask"][1]
    if sid == BORDER:
        _, ship, manual, _ = base.cells("W20", sid)
        rows = [(800 * r + 400, 800 * c + 400, "HIGH", "True", "manual" if manual[r, c] else "AIS", 1.0)
                for r, c in np.argwhere(ship)]
        rows += [(800 * r + 400, 3600, conf, vessel, "AIS", 1.0) for r in (0, 1)
                 for conf, vessel in (("LOW", "True"), ("HIGH", "False"))]
        caches["labels"] = label_cache(geom, rows + [(600, 4005, "HIGH", "False", "AIS", 1.0)])
    return {**caches, **{k: det_cache(k, geom, d) for k, d in lists_r(sid).items()}}, half


def test_world_r_as_caches():
    """What its readers give: 110 objects, the changed scores, the lists before and after a land block."""
    objects = 0
    for sid in D + T:
        caches, half = caches_r(sid)
        again, _ = caches_r(sid)
        assert caches is not again and (half is None) == (sid in T or sid in D[:3])
        got = base.xp2calib.scene_inputs(base.token(), sid, caches, half=half)["arrays"]
        want = base.scene_numbers("W20", sid)["arrays"]
        if sid in D:
            base.same_tree(want, got)
            continue
        objects += int(got["n_ships"]["object"].sum())
        changed = {k: {tuple(map(int, at)): float(got["scores"][k][tuple(at)]) for at in
                       np.argwhere(got["scores"][k] != want["scores"][k])} for k in want["scores"]}
        assert {k: v for k, v in changed.items() if v} == {
            "CFAR": {(0, 4): 5.2, (1, 4): 4.0}, "CLS800": {(0, 3): -5.0, (0, 5): -5.0, (1, 4): 12.0},
            "CLS400": {(1, 3): -5.0}, "DET2": {(0, 4): 12.0, (1, 4): 12.0}, "DET4": {(0, 4): 12.0}}
        geom = xp1cache.geometry_from_cache(*caches["geometry"])
        assert int(xp2cache.landmask_t_from_cache(*caches["landmask"], geom).sum()) == (sid == "t00")
        for kind, lost in (("det800", 2), ("det896", 0)):
            d = xp2infer.dets_of(kind, xp2infer.infer_from_cache(kind, *caches[kind], geom), geom)
            assert xp2infer.merge(d).conf.size == d.conf.size == int(want["n_ships"]["ship"].sum()) + 4 - lost + (
                sid == "t01")
    assert objects == 110


# ------------------------------------------------------------------ the rule in plain loops


def plain_match(dets, labels):
    """Rule 8.3: [(confidence, hit)] of the detections [(x, y, confidence)] in list order against [(x, y, is LOW)] in
    file order. The largest confidence first; each takes the nearest free row within 20 px; a LOW row removes it."""
    free, out = list(labels), []
    for x, y, conf in sorted(dets, key=lambda d: -d[2]):
        near = [q for q in free if (q[0] - x) ** 2 + (q[1] - y) ** 2 <= 400]
        if not near:
            out.append((conf, False))
            continue
        best = min(near, key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2)
        free.remove(best)
        if not best[2]:
            out.append((conf, True))
    return out


def plain_fp(pool, n, r, scenes):
    """Rule 8.5: the false positives per scene at the largest confidence where the recall of n objects is r; None if
    it is never reached."""
    hits = sorted((c for c, hit in pool if hit), reverse=True)
    need = math.ceil(Fraction(str(r)) * n)
    return sum(not hit and c >= hits[need - 1] for c, hit in pool) / scenes if 0 < need <= len(hits) else None


def plain_ap(pool, n):
    """Rule 8.7: the area under the interpolated precision."""
    precision, hits = [], 0
    for i, (_, hit) in enumerate(sorted(pool, key=lambda p: -p[0]), 1):
        hits += hit
        if hit:
            precision.append(Fraction(hits, i))
    return sum((max(precision[i:]) for i in range(len(precision))), Fraction(0)) / n


def cell_of(x, y):
    return int(y // 800), int(x // 800)


def labels_r(sid):
    """[(x, y, is LOW)] of a T scene of world R in file order."""
    rows = [(800 * c + 400.5, 800 * r + 400.5, False) for r, c in np.argwhere(base.cells("W20", sid)[1])]
    rows += [(3600.5, 800 * r + 400.5, low) for r in (0, 1) for low in (True, False)]
    return rows + ([(4005.5, 600.5, False)] if sid == BORDER else [])


def numbers_r(sid):
    """(score grids, ship counts) of a T scene of world R, written out by hand."""
    a = base.scene_numbers("W20", sid)["arrays"]
    scores = {k: g.copy() for k, g in a["scores"].items()}
    for grids in SCORES_R.values():
        for name, cells in grids.items():
            for at, score in cells.items():
                scores[name.replace("score_", "")][at] = score
    return scores, a["n_ships"]["ship"]


def slow_deltas(drawn, r, numbers, location=base.LOCATION, group_of=int, land=(("t00", 2900.5, 400.5),), extra=None):
    """[Delta of H2, H3, H4 and H5] of one replicate (rule section 10). ``drawn``: {T scene: [drawn block, ...]}; block
    0 holds the columns 0 to 4, block 1 the column 5. The thresholds of a location come from the ship-bearing units of
    the drawn blocks of the other locations; matching stays inside a block instance. ``group_of``: row -> group;
    ``land``: the detections that the post-filter removes; ``extra``: {T scene: label rows after those of labels_r}."""
    copies = [(s, i, b, row, col) for s, blocks in drawn.items() for i, b in enumerate(blocks) for row in (0, 1)
              for col in (range(5) if b == 0 else (5,))]
    grids = {"CFAR": np.r_[-INF, np.arange(-1000, 25001) / 100], "CLS800": np.r_[-INF, np.arange(-1400, 1401) / 100]}
    grids["DET2"] = grids["CLS800"]
    kept = {}
    for screen, grid in grids.items():
        for group in (0, 1):
            for loc in sorted({location[s] for s in T}):
                cal = [numbers[s][0][screen][row, col] for s, _, _, row, col in copies if location[s] != loc
                       and numbers[s][1][row, col] and group_of(row) == group]
                cal = np.sort([c for c in cal if c != INF])
                t = calibrate.crc(cal, np.ones(cal.size), cal.size, 0.05, grid).t
                kept.update({(screen, *u): numbers[u[0]][0][screen][u[3:]] >= t for u in copies
                             if location[u[0]] == loc and group_of(u[3]) == group})

    def share(screen, groups):
        units = [kept[screen, *u] for u in copies if group_of(u[3]) in groups]
        return sum(units) / len(units) if units else math.nan

    def false_positives(keep):
        pool, n = [], 0
        for s, blocks in drawn.items():
            for i, b in enumerate(blocks):
                mine = [(s, i, b, *cell_of(x, y)) for x, y, _ in lists_r(s)["det896"]]
                dets = [d for d, u in zip(lists_r(s)["det896"], mine) if (u[4] == 5) == (b == 1) and keep(u)
                        and (s, *d[:2]) not in land]
                labels = [q for q in labels_r(s) + (extra or {}).get(s, []) if (cell_of(*q[:2])[1] == 5) == (b == 1)]
                pool += plain_match(dets, labels)
                n += sum(not q[2] for q in labels)
        return plain_fp(pool, n, r, len(T))

    a, b = false_positives(lambda u: kept["CFAR", *u]), false_positives(lambda u: True)
    h5 = 0.0 if a is None and b is None else INF if a is None else -INF if b is None else a - b
    return [share("CFAR", (0,)) - share("CLS800", (0,)), share("CFAR", (1,)) - share("CLS800", (1,)),
            share("CFAR", (0, 1)) - share("DET2", (0, 1)), h5]


def slow_replicates(r, **kw):
    """The four columns of 200 replicates over the draws of the library (seed of the rule)."""
    draws, _ = xstats.block_draws_ragged([2] * 14, 200, 20261129)
    numbers = {s: numbers_r(s) for s in T}
    return np.array([slow_deltas({s: row[2 * k:2 * k + 2].tolist() for k, s in enumerate(T)}, r, numbers, **kw)
                     for row in draws]).T


def plain_p(d):
    d = np.where(np.isnan(d), 0, d)
    return min(1, 2 * min(1 + (d <= 0).sum(), 1 + (d >= 0).sum()) / (d.size + 1))


def plain_ci(d):
    """The percentiles 2.5 and 97.5 with linear interpolation, or None without a defined replicate."""
    s, out = sorted(d[~np.isnan(d)].tolist()), []
    for q in (.025, .975) if s else ():
        h = (len(s) - 1) * q
        a, b = s[int(h)], s[min(int(h) + 1, len(s) - 1)]
        out.append(a if a == b else a + (b - a) * (h - int(h)))
    return out or None


# ------------------------------------------------------------------ world H: one scene by hand

#: label rows of t0: the cells hold 10 (HIGH) and 11 (LOW); 12 (MEDIUM); 13, no ship; 14, vessel unknown, no distance
LABELS_H = [(100, 200, "HIGH", "True", "manual", 1.0), (100, 230, "LOW", "True", "AIS", 1.0),
            (300, 1000, "MEDIUM", "True", "AIS", 1.5), (1000, 300, "HIGH", "False", "AIS", 3.0),
            (1200, 1300, "HIGH", None, "manual", 9999.99)]
#: 5 px from 10; 15 px from 11; nothing; 18 px from 12; nothing, on land; 21 px from 13; on 14
DETS_H = [(205.5, 100.5, .90), (215.5, 100.5, .60), (500.0, 500.0, .30), (1000.5, 318.5, .80), (1500.0, 40.0, .32),
          (300.5, 1021.5, .70), (1300.5, 1200.5, .32)]
GIVEN_H = {"9": (4.0, 9.0), "8": (7.0, 7.0), "9b": (3.0, 8.0), "10": (1.0, 1.0)}
SHIPS_H = {"ship": [[1, 1], [0, 1]], "object": [[1, 1], [1, 1]], "ship_low": [[2, 1], [0, 1]],
           "manual": [[1, 0], [0, 1]]}


def world_h(cfar=((6.20, 8.50), (3.10, INF)), manual=True):
    """t0 of 2 x 2 cells, the columns open sea and coastal, the last cell AK; t1, a C-X3 scene without a unit; the D
    scene d0 of one cell with the score 5."""
    inputs = {"t0": scene_in(cfar, [[0, 1], [0, 1]], ships=SHIPS_H),
              "t1": scene_in([[5.0]], [[0]], units=False, cx3=True), "d0": scene_in([[5.0]], [[0]])}
    return xp2calib.join(token(), ("d0",), (), ("t0", "t1"), inputs, {"location_of": {"d0": 1, "t0": 2, "t1": 3}},
                         manual_available=manual)


def kept_cells(j, units, folds):
    """The keep flags of every unit, from the folds."""
    kept = np.full(units.n, -1)
    for f in folds:
        kept[f.eval_idx] = f.keep
    return kept.tolist()


def test_the_runs_and_their_entries():
    assert dict(xp2table.ROW_ENTRY) == ENTRY and list(xp2table.RUNS) == RUNS and len(RUNS) == 34
    assert xp2table.TABLE_KINDS == ("geometry", "landmask", "det800", "det896")


def test_the_keep_sets_of_the_given_thresholds():
    """Open sea and coastal have their own threshold, a fold names its scenes, "-inf" keeps all, +inf (AK) is kept."""
    j, thresholds = world_h(), given(GIVEN_H, without=("t1",))
    want = {"7": [1, 1, 0, 1], "8": [0, 1, 0, 1], "9": [1, 0, 0, 1], "9b": [1, 1, 1, 1], "10": [1, 1, 0, 1]}
    for row, alpha in RUNS:
        units, folds = xp2table.row_folds(token(), j, row, alpha, thresholds)
        assert kept_cells(j, units, folds) == want.get(row, [1, 1, 1, 1]), row
        assert sorted(j.table.scenes[k] for f in folds for k in f.eval_scenes) == (
            ["t0"] if row == "4o" else ["t0", "t1"]), row
    units, (fold,) = xp2table.row_folds(token(), j, "9", 0.05, thresholds)
    assert fold.cal_scenes == () and [(t.t, t.n, t.alpha, t.method, t.feasible) for t in fold.thresholds.values()] == [
        (4.0, 60, 0.05, "crc", True), (9.0, 40, 0.05, "crc", True)]


def test_a_threshold_belongs_to_the_scenes_of_its_fold():
    j, thresholds = world_p()[0], given({"9": (1.5, 1.5)}, folds=(("B",), ("A",)))
    for e in thresholds["entries"]:
        e["folds"][1]["open_sea"]["t"] = 3.5  # A keeps A0 to A2 alone
    units, folds = xp2table.row_folds(token(), j, "9", 0.05, thresholds)
    assert [j.table.scenes[f.eval_scenes[0]] for f in folds] == ["B", "A"]
    assert kept_cells(j, units, folds) == [1, 1, 1, 0, 0, 0, 1, 1, 0, 1]


def test_a_unit_exactly_at_the_nominal_threshold_is_kept():
    """Rule section 4: the threshold is not rounded, 4.753 of the text lies below it; one fold per location."""
    j = world_h(((4.753424308822899, 4.753), (4.7535, INF)))
    units, folds = xp2table.row_folds(token(), j, "7", None, {})
    assert kept_cells(j, units, folds) == [1, 0, 1, 1]
    for design, scenes in (("b", [(0,), (1,), (2,)]), ("b_prime", [(1,), (2,)])):
        _, folds = xp2table.nominal_folds(token(), j, design, 1e-4)
        assert [f.eval_scenes for f in folds] == scenes
        assert {round(t.t, 6) for f in folds for t in f.thresholds.values()} == {3.719016}


def test_the_metrics_of_the_one_scene():
    """Row 9 keeps the cells 0 and 3: the ship of cell 1 is missed, the one in the AK cell does not count in the SMR but
    in the secondary one. The scene without a unit counts in the windows per scene. At 0.10 row 9 has thresholds of its
    own and keeps the cells 1 and 3; row 2 keeps all four, the AK cell is a unit like the others for S-ORACLE."""
    got = as_file(xp2table.row_metrics(token(), world_h(), given({**GIVEN_H, ("9", .1): (7.0, 8.0)}, without=("t1",))))
    runs = runs_of(got)
    assert got["manual_available"] is True and set(runs["9", .05]) == {
        "row", "alpha", "n_eval_scenes", "windows_per_scene", "kept_open_sea", "kept_coastal", "pooled", "losses"}
    want = {"1": (4, 2, 2), "4o": (4, 2, 2), "7": (3, 1, 2), "8": (2, 0, 2), "9": (2, 1, 1), "9b": (4, 2, 2)}
    for row, (kept, a, b) in want.items():
        x = runs[row, None if row in "17" else .05]
        n = 1 if row == "4o" else 2
        assert (x["n_eval_scenes"], x["windows_per_scene"]) == (n, kept / n), row
        assert (x["kept_open_sea"], x["kept_coastal"]) == (a, b), row
        assert (x["pooled"]["kept"], x["pooled"]["n_units"], x["pooled"]["kept_fraction_open_sea"]) == (kept, 4, a / 2)
        assert not {"windows_per_scene", "n_scenes"} & set(x["pooled"])
        assert x["pooled"]["n_ak"] == (0 if row in ("1", "4o") else 1)
    p, losses = runs["9", .05]["pooled"], runs["9", .05]["losses"]
    assert (p["smr"], p["smr_open_sea"], p["smr_coastal"], p["n_ship_bearing"]) == (1 / 2, 0, 1, 2)
    assert (p["smr_all"], p["n_ship_bearing_all"], p["ship_weighted_miss"], p["n_ships"]) == (1 / 3, 3, 1 / 3, 3)
    assert {k: (v["smr"], v["n_ship_bearing"], v["smr_num_coastal"]) for k, v in losses.items()} == {
        "object": (2 / 3, 3, 1), "ship_low": (1 / 2, 2, 1), "manual": (0, 1, 0)}
    assert set(losses["object"]) == {k for k in p if k.startswith(("smr", "n_ship", "ship_weighted"))}
    for run, want in ((("9", .1), {"object": (2 / 3, 3, 0), "ship_low": (1 / 2, 2, 0), "manual": (1, 1, 0)}),
                      (("9", .02), {"object": (2 / 3, 3, 1), "ship_low": (1 / 2, 2, 1), "manual": (0, 1, 0)}),
                      (("2", None), {"object": (0, 4, 0), "ship_low": (0, 3, 0), "manual": (0, 2, 0)})):
        assert {k: (v["smr"], v["n_ship_bearing"], v["smr_num_coastal"]) for k, v in runs[run]["losses"].items()} == (
            want), run
    assert losses["manual"]["smr_coastal"] is None and losses["manual"]["smr_all"] == 0
    assert runs["8", .05]["pooled"]["smr"] == 1 / 2 == runs["8", .05]["losses"]["ship_low"]["smr"]
    assert runs["8", .05]["losses"]["object"]["smr_open_sea"] == 1
    assert [(x["design"], x["pfa"], x["n_eval_scenes"], x["windows_per_scene"], x["kept_open_sea"], x["kept_coastal"])
            for x in got["nominal"]] == [
        ("b", 1e-4, 3, 4 / 3, 2, 2), ("b", 1e-6, 3, 4 / 3, 2, 2), ("b", 1e-8, 3, 1, 1, 2),
        *[("b_prime", pfa, 2, 3 / 2, 1, 2) for pfa in (1e-4, 1e-6, 1e-8)]]
    assert not {"windows_per_scene", "n_scenes"} & set(got["nominal"][0]["pooled"])


def test_the_manual_loss_without_a_manual_source_is_null():
    got = as_file(xp2table.row_metrics(token(), world_h(manual=False), given(GIVEN_H, without=("t1",))))
    assert got["manual_available"] is False
    assert all(x["losses"]["manual"] is None and x["losses"]["object"] for x in got["rows"])


def scenes_h(j, dets=DETS_H):
    geom = geometry("t0", 2, 2)
    caches = {"t0": caches_of(geom, dets, label_cache(geom, LABELS_H, first=10), land=[(2, 93)]),
              "t1": caches_of(geometry("t1", 1, 1), [], label_cache(geometry("t1", 1, 1), [], units=False))}
    return {s: xp2table.table_scene(token(), j, s, c) for s, c in caches.items()}


def test_matching_and_official_f1_of_the_one_scene():
    """Row 2: .90 T, .80 T, .70 F, .32 F (on land), .32 T, .30 F; the .60 goes to the LOW row. The scene without a unit
    has neither a prediction nor a label and divides the false positives."""
    j, thresholds = world_h(), given(GIVEN_H, without=("t1",))
    scenes = scenes_h(j)
    got = as_file(xp2table.row_matching(token(), j, thresholds, scenes))
    runs = runs_of(got)
    assert (got["r_star"], got["not_reached"]) == (0.5, [])  # rows 8 and 9 find two of the four objects
    want = {("2", None): (3 / 4, 0, 1, .65), ("3", None): (3 / 4, 0, 1 / 2, .6875), ("7", None): (3 / 4, 0, 0, .75),
            ("8", .05): (1 / 2, 0, None, .5), ("9", .05): (1 / 2, 0, None, .5)}
    for run, (recall, fp, fp60, ap) in want.items():
        x = runs[run]
        assert (x["n_objects"], x["n_eval_scenes"], x["max_recall"]) == (4, 2, recall), run
        assert (x["at_r_star"]["fp_per_scene"], x["at_r_secondary"]["fp_per_scene"]) == (fp, fp60), run
        assert x["ap_pt"] == pytest.approx(ap) and x["ap_pt_kept"] == pytest.approx(ap / .65), run
    f1 = as_file(xp2table.official_rows(token(), j, thresholds, scenes, {
        "t0": np.array([[100.0, 100.0], [300.0, 900.0]]), "t1": np.zeros((0, 2))}, 0.32))
    assert (f1["c_f1"], f1["n_placeholder_gt"], [x["row"] for x in f1["rows"]]) == (0.32, 1, ["2", "3", "9"])
    want = [(3, 2, 1, 2 / 3, (2, 0, 0, 1), 1), (3, 1, 1, 3 / 4, (2, 0, 0, 1), 1),
            (2, 0, 2, 2 / 3, (1, 0, 1, 2 / 3), 2 / 3)]
    for x, (tp, fp, fn, f, shore, vessel) in zip(f1["rows"], want):
        d = x["f1_d"]
        assert (d["tp"], d["fp"], d["fn"], d["f1"]) == (tp, fp, fn, pytest.approx(f)), x["row"]
        assert d["unscored"] == {"no_prediction": ["t1"], "no_ground_truth": []} and d["all_dropped"] == []
        assert tuple(x["f1_s"][k] for k in ("tp", "fp", "fn", "f1")) == (*shore[:3], pytest.approx(shore[3]))
        assert x["f1_s"]["n_counted"] == 1 and x["vessel_recall"] == pytest.approx(vessel)


def test_the_detections_of_a_row_keep_order_and_dtypes():
    j = world_h()
    scene = scenes_h(j)["t0"]
    assert [scene.boxes[k].land.tolist() for k in ("det800", "det896")] == [[False] * 4 + [True] + [False] * 2] * 2
    assert scene.label_unit.tolist() == [0, 0, 1, 2, 3] and scenes_h(j)["t1"].label_unit.size == 0
    for row, kept, want in (("1", [0, 1, 1, 1], [3, 4, 5, 6]), ("2", [1, 1, 0, 1], [0, 1, 2, 3, 4, 6]),
                            ("3", [1, 1, 0, 1], [0, 1, 2, 3, 6]), ("9b", [1] * 4, [0, 1, 2, 3, 5, 6])):
        got = xp2table.row_detections_t(token(), scene, row, np.array(kept, bool))
        assert got.xy.tolist() == [list(DETS_H[i][:2]) for i in want], row
        assert got.conf.tolist() == [float(np.float32(DETS_H[i][2])) for i in want]
        assert [x.dtype for x in got] == [np.int64, np.float64, np.float32, bool]


def test_a_detection_outside_the_units_is_an_error():
    """The text names neither the scene nor a position. A label row outside the units is a label error and no label
    point."""
    inputs = {s: scene_in([[5.0, 5.0]], [[0, 0]]) for s in ("d0", "t0")}
    inputs["t0"]["arrays"]["unit_mask"] = np.array([[True, False]])
    j = xp2calib.join(token(), ("d0",), (), ("t0",), inputs, {"location_of": {"d0": 1, "t0": 2}}, manual_available=True)
    geom = geometry("t0", 1, 2)
    labels = label_cache(geom, [(400, x, "HIGH", "True", "AIS", 1.0) for x in (1200, 400)],
                         units=np.array([[True, False]]), errors=1)
    ok = xp2table.table_scene(token(), j, "t0", caches_of(geom, [(700.0, 9.0, .5)], labels))
    assert ok.boxes["det896"].unit.tolist() == [0] == ok.label_unit.tolist()
    for kind in ("det800", "det896"):
        caches = {**caches_of(geom, [], labels), kind: det_cache(kind, geom, [(900.0, 9.0, .5)])}
        with pytest.raises(ValueError, match="no unit") as e:
            xp2table.table_scene(token(), j, "t0", caches)
        assert "t0" not in str(e.value) and "9" not in str(e.value).replace("896", "")


# ------------------------------------------------------------------ world P: two scenes of different width

COLS_P = {"A": 3, "B": 2}
NOTHING = (INF, INF)
#: (unit, px right of the centre, confidence): 5 px lies on the object, 100 px on nothing, 203 px on the LOW row of A4
DETS_P = {"A": [(0, 5, .95), (1, 5, .90), (2, 5, .80), (3, 5, .65), (4, 203, .70), (5, 5, .32), (5, 100, .45)],
          "B": [(0, 5, .60), (0, 100, .85), (1, 5, .75), (2, 5, .50), (2, 100, .58), (2, -100, .55), (3, 5, .40),
                (3, 100, .50)]}
#: S-CFAR: row 9 at 1.5 skips B2, row 8 at 2.5 skips A5, B2 and B3, at 3.5 only A0 to A2 stay. S-DET: A0 to A2
CFAR_P = {"A": [[4, 4, 4], [3, 3, 2]], "B": [[3, 3], [1, 2]]}
DET2_P = {"A": [[1, 1, 1], [0, 0, 0]], "B": [[0, 0], [0, 0]]}
KM_P = {"A": (9999.99, 5, 1.95, 5, None, 5), "B": (5, 5, 1.0, 2.01)}
#: rows 7 (4.753), 4o and 9b keep nothing: they never set r*
GIVEN_P = {"9": (1.5, 1.5), "4o": NOTHING, "9b": NOTHING}


def xy_p(sid, unit, dx=0):
    r, c = divmod(unit, COLS_P[sid])
    return 800 * c + 400.5 + dx, 800 * r + 400.5


def world_p(dets=DETS_P, objects=True, low_km=1.0):
    """(Joined, {scene: TScene}); ``low_km``: the distance to shore of the LOW row."""
    inputs = {s: scene_in(CFAR_P[s], np.zeros((2, COLS_P[s])), DET2=DET2_P[s]) for s in "AB"}
    inputs["d0"] = scene_in([[5.0]], [[0]])
    j = xp2calib.join(token(), ("d0",), (), ("A", "B"), inputs, {"location_of": {"d0": 1, "A": 2, "B": 3}},
                      manual_available=True)
    scenes = {}
    for s, first in (("A", 0), ("B", 7)):
        rows = [(int(xy_p(s, u)[1]), int(xy_p(s, u)[0]), "HIGH" if s == "B" or u % 2 else "MEDIUM",
                 str((s, u) not in (("A", 1), ("B", 3))), "AIS", KM_P[s][u]) for u in range(2 * COLS_P[s])]
        rows += [(1200, 1400, "LOW", "True", "AIS", low_km)] if s == "A" else []
        found = [(*xy_p(s, u, dx), conf) for u, dx, conf in dets.get(s, ())]
        geom = geometry(s, 2, COLS_P[s])
        caches = caches_of(geom, found, label_cache(geom, rows if objects else [], first=first))
        scenes[s] = xp2table.table_scene(token(), j, s, caches)
    return j, scenes


def match_p(pairs, **kw):
    """(content, runs) of table1_match.json on P with given thresholds."""
    j, scenes = world_p(**kw)
    got = as_file(xp2table.row_matching(token(), j, given({**GIVEN_P, **pairs}, folds=(("B",), ("A",))), scenes))
    return got, runs_of(got)


def at(reached_tau, fp, recall, n=2):
    return {"reached": True, "tau": float(np.float32(reached_tau)), "fp": fp, "fp_per_scene": fp / n, "recall": recall}


def test_matching_of_the_two_scenes():
    """Ten objects. Row 2 finds the seventh at .50, where a false positive has the same confidence: it counts. Row 9
    finds it at .40. The detection on the LOW row counts nowhere; the objects of skipped units stay in the count."""
    got, runs = match_p({})
    assert (got["r_star"], got["not_reached"]) == (0.7, [])
    assert set(got) == {"r_star", "not_reached", "r_star_set_by", "r_primary_exploratory", "row_4o_scenes_left_out",
                        "rows"}
    assert (got["r_star_set_by"], got["r_primary_exploratory"], got["row_4o_scenes_left_out"]) == ([], False, [])
    two, nine = runs["2", None], runs["9", .05]
    assert two == {"row": "2", "alpha": None, "n_eval_scenes": 2, "n_objects": 10, "max_recall": .9,
                   "at_r_star": at(.5, 4, .7), "at_r_secondary": at(.6, 1, .6), "at_r_primary": at(.5, 4, .7),
                   "ap_pt": pytest.approx(519 / 700), "ap_pt_kept": 1}
    assert nine == {"row": "9", "alpha": .05, "n_eval_scenes": 2, "n_objects": 10, "max_recall": .8,
                    "at_r_star": at(.4, 3, .7), "at_r_secondary": at(.6, 1, .6), "at_r_primary": at(.4, 3, .7),
                    "ap_pt": pytest.approx(53 / 77), "ap_pt_kept": pytest.approx(53 / 77 * 700 / 519)}
    for row in ("7", "4o", "9b"):  # a row without a detection
        x = runs[row, None if row == "7" else .05]
        assert (x["n_objects"], x["max_recall"], x["ap_pt"], x["ap_pt_kept"]) == (10, 0, 0, 0)
        assert x["at_r_star"] == x["at_r_secondary"] == x["at_r_primary"] == NOT_REACHED


def test_r_star_from_the_ten_setters():
    """C4: the largest level that every setter reaches; a setter below 0.40 is "not reached" and leaves the choice. The
    rows 7, 4o and 9b reach nothing here and change nothing. r* is held down by the reached setters that do not reach
    the next value above it, in the order of the rule (DEC30 item 3); below 0.70 the numbers at 0.70 are exploratory
    (DEC29 item 5). No row is named when r* is 0.65 only because a setter reaches none of the values (not_reached), or
    when the smallest largest recall is exactly 0.70."""
    got, runs = match_p({"8": (2.5, 2.5)})  # recall 0.6
    assert (got["r_star"], got["not_reached"]) == (0.6, [])
    assert (got["r_star_set_by"], got["r_primary_exploratory"]) == (["8"], True)
    assert runs["8", .05]["at_r_star"] == at(.6, 1, .6) and runs["8", .05]["at_r_primary"] == NOT_REACHED
    assert runs["8", .05]["ap_pt"] == pytest.approx(19 / 35)
    assert runs["2", None]["at_r_star"] == at(.6, 1, .6) and runs["2", None]["at_r_primary"] == at(.5, 4, .7)
    got, runs = match_p({"6": (.5, .5)})  # recall 0.3
    assert (got["r_star"], got["not_reached"]) == (0.65, ["6"])
    assert (got["r_star_set_by"], got["r_primary_exploratory"]) == ([], True)  # row 6 left out, the others 0.8 or more
    assert runs["6", .05]["at_r_star"] == runs["6", .05]["at_r_secondary"] == NOT_REACHED
    assert runs["6", .05]["max_recall"] == .3 and runs["6", .05]["ap_pt"] == pytest.approx(.3)
    assert runs["9", .05]["at_r_star"] == at(.4, 3, .7)
    got = match_p({"9": (2.5, 2.5), "8": (2.5, 2.5)})[0]  # both 0.6
    assert (got["r_star"], got["r_star_set_by"]) == (0.6, ["8", "9"])
    got, runs = match_p({}, dets={**DETS_P, "A": DETS_P["A"][:5] + DETS_P["A"][6:]})  # no hit in A5: row 9 7 of 10
    assert (got["r_star"], runs["9", .05]["max_recall"], got["r_star_set_by"]) == (0.7, 0.7, [])


def test_every_setter_that_does_not_reach_the_next_value_holds_r_star_down():
    """DEC30 item 3: every reached setter below the next value above r* is named, not only the lowest (rows 6 and 10
    at 0.68 and 0.67 each keep r* at 0.65); a setter at that value, or within the tolerance of C4 below it, is not."""
    low = {"2": .9, "3": .95, "6": .68, "8": .72, "10": .67}
    assert xp2table._set_by(.65, low) == ["6", "10"]
    assert xp2table._set_by(.65, {**low, "6": .7, "10": .7 - 1e-13}) == []  # r* 0.65 from the cap (not_reached)
    assert xp2table._set_by(.6, {"8": .6, "9": .65 - 1e-9, "10": .65}) == ["8", "9"]
    assert xp2table._set_by(.4, {"2": .44, "3": .45}) == ["2"]
    assert xp2table._set_by(.7, low) == xp2table._set_by(None, {}) == []
    c4 = xdetect.choose_r_star_v3({**{r: .9 for r in xdetect.R_STAR_SETTER_ROWS}, "6": .68, "10": .67})
    assert (c4["r_star"], xp2table._set_by(c4["r_star"], low)) == (.65, ["6", "10"])


def test_r_star_is_that_of_alpha_0_05_for_every_alpha():
    got, runs = match_p({("8", .02): (2.5, 2.5), ("8", .1): (3.5, 3.5)})
    assert (got["r_star"], got["not_reached"]) == (0.7, [])
    assert runs["8", .02]["at_r_star"] == runs["8", .1]["at_r_star"] == NOT_REACHED
    assert runs["8", .02]["max_recall"] == .6 and runs["8", .1]["max_recall"] == .3


def test_no_level_that_a_setter_reaches():
    """Only the detections of A0 to A2 (recall 0.3 in every row): r* is null and all ten setters are named."""
    got, runs = match_p({}, dets={"A": DETS_P["A"][:3]})
    assert (got["r_star"], got["not_reached"]) == (None, SETTERS)
    assert (got["r_star_set_by"], got["r_primary_exploratory"]) == ([], True)
    assert all(x["at_r_star"] == x["at_r_secondary"] == x["at_r_primary"] == NOT_REACHED for x in runs.values())
    assert runs["2", None]["max_recall"] == .3 and runs["2", None]["ap_pt"] == pytest.approx(.3)


def test_equal_confidences_go_in_t_order():
    """A hit in A and a false positive in B, both at .50: precision 1 at the hit; the other way round 1/2."""
    hit, false = [(0, 5, .5)], [(0, 100, .5)]
    assert match_p({}, dets={"A": hit, "B": false})[1]["2", None]["ap_pt"] == pytest.approx(1 / 10)
    assert match_p({}, dets={"A": false, "B": hit})[1]["2", None]["ap_pt"] == pytest.approx(1 / 20)


def test_no_object_and_no_detection():
    """Undefined is null, never 0: the recall and AP_pt without an object, the ratio when AP_pt of row 2 is 0."""
    got, runs = match_p({}, objects=False)
    assert (got["r_star"], got["not_reached"], got["r_star_set_by"], got["r_primary_exploratory"]) == (
        None, SETTERS, [], True)
    for x in runs.values():
        assert (x["n_objects"], x["max_recall"], x["ap_pt"], x["ap_pt_kept"]) == (0, None, None, None)
        assert x["at_r_star"] == x["at_r_primary"] == NOT_REACHED
    got, runs = match_p({}, dets={"B": [(0, 100, .85)]})
    assert (got["r_star"], got["not_reached"]) == (None, SETTERS)
    for x in runs.values():
        assert (x["n_objects"], x["max_recall"], x["ap_pt"], x["ap_pt_kept"]) == (10, 0, 0, None)


def test_the_need_of_evaluate_and_of_the_rule():
    """evaluate.fp_at_recall asks for ceil(r n - 1e-12) true positives, the rule (recall >= r, r as written) for
    ceil(r n). For 0.55 they differ from 40,980 objects on: 0.55 of them is 22,539 exactly, in floats a bit more."""
    assert (0.55 * 40980 - 1e-12, Fraction("0.55") * 40980) == (22539.000000000004, 22539)
    assert (math.ceil(0.55 * 40979 - 1e-12), math.ceil(Fraction("0.55") * 40979)) == (22539, 22539)  # 22538.45
    xp2table._need_as_the_rule(0.55, 40979)
    with pytest.raises(ValueError, match="recall 0.55 with 40980 objects"):
        xp2table._need_as_the_rule(0.55, 40980)
    # a run without a hit: evaluate and the rule both say "not reached", and the count is checked all the same
    assert xp2table._at_recall(np.array([.9]), np.array([False]), 40979, 1, .55) == NOT_REACHED
    with pytest.raises(ValueError, match="recall 0.55 with 40980 objects"):
        xp2table._at_recall(np.array([.9]), np.array([False]), 40980, 1, .55)


@pytest.mark.parametrize("module, name, level", [(rule, "R_STAR", 0.7000000000000001),
                                                 (rule_v3, "R_SECONDARY", 0.6000000000000001),
                                                 (rule_v3, "R_STAR", 0.7000000000000001)])
def test_a_level_where_evaluate_and_the_rule_differ_ends_the_matching(monkeypatch, module, name, level):
    """r* (C4 takes the first one), 0.60 and 0.70 of every run: 7.000000000000001 of the 10 objects asks the rule for
    8 true positives and evaluate for 7."""
    monkeypatch.setattr(module, name, level)
    with pytest.raises(ValueError, match=f"recall {level} with 10 objects"):
        match_p({})


def official_p(nine=(1.5, 1.5), **kw):
    """official_f1.json on P; the contours come back from official.npz, (row, column)."""
    j, scenes = world_p(**kw)
    item7 = xp1cache.Item7Recompute(None, {"present": True}, None, "unavailable", None, None, False, None, 32633,
                                    "synthetic")
    contours = {}
    for s, vertex in (("A", (400.0, 2200.0)), ("B", (1200.0, 300.0))):
        arrays, _ = xp1cache.official_cache(geometry(s, 2, COLS_P[s]), item7, [np.array([vertex])], member_present=True)
        contours[s] = arrays["contour_rc"]
    thresholds = given({("9", .05): nine}, folds=(("B",), ("A",)))
    return as_file(xp2table.official_rows(token(), j, thresholds, scenes, contours, 0.32))


def test_the_official_f1_of_the_two_scenes():
    """The detection at exactly float32(0.32) is submitted. F1_S: the detection of B2 100 px left is submitted at
    exactly (1200, 300), the vertex, and metric.py drops a zero distance; A0 has the placeholder, A4 no distance."""
    got = official_p()
    assert (got["c_f1"], got["n_placeholder_gt"]) == (0.32, 1)
    none = {"unscored": {"no_prediction": [], "no_ground_truth": []}, "all_dropped": []}
    keys = ("tp", "fp", "fn", "f1")
    for x, d, s, vessel in zip(got["rows"], ((9, 5, 1, 3 / 4), (9, 5, 1, 3 / 4), (8, 3, 2, 16 / 21)),
                               ((2, 1, 0, 4 / 5, 2), (2, 1, 0, 4 / 5, 2), (1, 0, 0, 1, 1)), (7 / 8, 7 / 8, 6 / 8)):
        assert x == {"row": x["row"], "vessel_recall": pytest.approx(vessel),
                     "f1_d": {**dict(zip(keys, (*d[:3], pytest.approx(d[3])))), **none},
                     "f1_s": {**dict(zip(keys, (*s[:3], pytest.approx(s[3])))), "n_counted": s[4]}}
    assert [x["row"] for x in got["rows"]] == ["2", "3", "9"]


def test_a_scene_without_a_submission_is_not_scored():
    """Entry 18: row 9 keeps A0 to A2 alone; the objects of B are no misses. Without objects nothing is scored: f1 stays
    0.0 as metric.py has it, the vessel recall is null."""
    nine = official_p((3.5, 3.5))["rows"][2]
    assert tuple(nine["f1_d"][k] for k in ("tp", "fp", "fn", "f1")) == (3, 0, 3, pytest.approx(2 / 3))
    assert nine["f1_d"]["unscored"] == {"no_prediction": ["B"], "no_ground_truth": []}
    assert [nine["f1_s"][k] for k in ("tp", "f1", "n_counted")] == [1, 1, 1] and nine["vessel_recall"] == 2 / 5
    two = official_p(objects=False)["rows"][0]
    assert two["f1_d"]["unscored"] == {"no_prediction": [], "no_ground_truth": ["A", "B"]}
    assert (two["f1_d"]["f1"], two["f1_s"]["f1"], two["f1_s"]["n_counted"], two["vessel_recall"]) == (0, 0, 0, None)
    low = official_p(dets={"A": [(4, 203, .70)]})["rows"][0]["f1_d"]  # the only submission goes to the LOW row
    assert (low["all_dropped"], low["fn"], low["unscored"]["no_prediction"]) == (["A"], 6, ["B"])


def test_a_low_row_at_the_placeholder_distance_is_no_placeholder_object():
    """n_placeholder_gt counts the HIGH and MEDIUM rows of T (sheet section 10): A0 alone, also with the LOW row of A at
    9999.99 km."""
    assert official_p(low_km=9999.99)["n_placeholder_gt"] == 1


def test_the_cached_pass_equals_the_detector_on_the_kept_windows():
    """Rule 7.4: the list of a row is the one that the detector gives on its windows alone, after the merge; then a
    plain matching loop. Patches on a lattice of 170 px, some across window borders, in scenes of 3 and 2 columns."""
    j, thresholds = world_p()[0], given({**GIVEN_P, "8": (2.5, 2.5)}, folds=(("B",), ("A",)))
    kept = {"1": [1] * 10, "2": [1] * 10, "9": [1] * 8 + [0, 1], "8": [1] * 5 + [0, 1, 1, 0, 0]}
    scenes, pools, n, rng = {}, {row: [] for row in kept}, 0, np.random.default_rng(3)
    for s, first in (("A", 0), ("B", 6)):
        geom = geometry(s, 2, COLS_P[s])
        planes = [np.full((geom.H, geom.W), db, np.float32) for db in (-20.0, -27.0)]
        spots = [(r, c) for r in range(100, geom.H - 20, 170) for c in range(108, geom.W - 20, 170)]
        for r, c in spots:
            planes[0][r:r + 16, c:c + 16], planes[1][r:r + 16, c:c + 16] = 10.0, rng.uniform(-40, 0)

        def found(units, margin=48, size=896):
            mask, stub = np.reshape(units, (geom.R, geom.C)) > 0, test_xp2infer.Stub(size, test_xp2infer.bright)
            return xp2infer.merge(xp2infer.detect_scene(*planes, geom, mask, stub, margin=margin))

        everywhere = np.ones(geom.R * geom.C)
        rows = [(r + 8, c + 8 + 12 * (i % 3), "LOW" if i % 4 == 1 else "HIGH", "True", "AIS", 1.0)
                for i, (r, c) in enumerate(spots) if i % 2]
        caches = caches_of(geom, [], label_cache(geom, rows))
        for kind, d in (("det896", found(everywhere)), ("det800", found(everywhere, 0, 800))):
            caches[kind] = {"unit": d.cell, "box": d.box, "conf": d.conf}, {}
        scenes[s] = xp2table.table_scene(token(), j, s, caches)
        labels = [(c + .5, r + .5, conf == "LOW") for r, c, conf, *_ in rows]
        n += sum(not q[2] for q in labels)
        for row, keep in kept.items():
            keep = np.array(keep)
            got = xp2table.row_detections_t(token(), scenes[s], row, keep > 0)
            d = found(keep[first:first + everywhere.size], *((0, 800) if row == "1" else ()))
            boxes = xp2infer.scene_boxes(d)
            xy = (boxes[:, :2] + boxes[:, 2:]) / 2
            assert got.xy.tolist() == xy.tolist() and got.conf.tolist() == d.conf.tolist(), (s, row)
            assert got.unit.tolist() == (d.cell + first).tolist() and d.conf.size > 20
            pools[row] += plain_match([(*p, c) for p, c in zip(xy.tolist(), d.conf.tolist())], labels)
    runs = runs_of(as_file(xp2table.row_matching(token(), j, thresholds, scenes)))
    for row, pool in pools.items():
        x = runs[row, None if row in "12" else .05]
        assert x["n_objects"] == n and x["max_recall"] == sum(hit for _, hit in pool) / n > .2
        assert x["ap_pt"] == pytest.approx(float(plain_ap(pool, n)))


# ------------------------------------------------------------------ world R: rows and matching

#: row: (kept in open sea, at the coast, false positives at recall 0.70, at 0.60, AP_pt) at alpha 0.05, 14 scenes of 12
#: units, 110 objects; row 4o: 13 scenes, 101 objects. Counted twice with plain loops
ROWS_R = {"1": (84, 84, 28, 28, .650579), "2": (84, 84, 56, 28, .622217), "3": (84, 84, 55, 27, .624599),
          "4": (67, 76, 38, 38, .607478), "4o": (62, 49, 25, 25, .621006), "5": (39, 81, 28, 28, .642990),
          "5b": (67, 53, 13, 13, .666798), "6": (81, 81, 55, 27, .606799), "6b": (81, 67, 41, 27, .615526),
          "7": (82, 68, 41, 27, .633270), "8": (68, 65, 27, 27, .620260), "9": (67, 67, 27, 27, .625557),
          "9b": (68, 82, 41, 27, .623089), "10": (40, 41, 0, 0, .736364)}


@lru_cache(maxsize=None)
def world_r():
    """(Joined, {T scene: TScene}, thresholds.json, designs.json) of world R, through caches and files."""
    caches = {s: caches_r(s) for s in D + T}
    j = base.joined({s: xp2calib.scene_inputs(token(), s, c, half=half) for s, (c, half) in caches.items()})
    scenes = {s: xp2table.table_scene(token(), j, s, caches[s][0]) for s in T}
    return j, scenes, *map(as_file, xp2calib.run_designs(token(), j))


@lru_cache(maxsize=None)
def rows_r():
    j, _, thresholds, _ = world_r()
    return as_file(xp2table.row_metrics(token(), j, thresholds))


@lru_cache(maxsize=None)
def match_r():
    j, scenes, thresholds, _ = world_r()
    return as_file(xp2table.row_matching(token(), j, thresholds, scenes))


def test_the_rows_of_world_r():
    """Every calibrated row with its own design, screen and form; row 4o over the 13 scenes with S-SEA-O."""
    runs = runs_of(rows_r())
    for row, (a, b, *_) in ROWS_R.items():
        x = runs[row, None if row in "1237" else .05]
        n = 13 if row == "4o" else 14
        assert (x["kept_open_sea"], x["kept_coastal"], x["n_eval_scenes"]) == (a, b, n), row
        assert (x["pooled"]["kept"], x["pooled"]["n_units"]) == (a + b, 12 * n), row
        assert x["windows_per_scene"] == (a + b) / n, row
        assert x["pooled"]["n_ak"] == (14 if row in ("7", "8", "9", "9b") else 0), row
    other = {"8": ((68, 67), (68, 61)), "9": ((84, 84), (65, 65)), "9b": ((84, 84), (68, 82)),
             "4": ((84, 84), (65, 52)), "5": ((84, 84), (37, 79))}
    for row, want in other.items():  # at 0.02 no threshold of a group is feasible: "-inf" keeps every unit
        assert tuple((runs[row, a]["kept_open_sea"], runs[row, a]["kept_coastal"]) for a in (.02, .1)) == want, row
    assert [(x["design"], x["pfa"], x["kept_open_sea"], x["kept_coastal"], x["n_eval_scenes"])
            for x in rows_r()["nominal"]] == [
        ("b", 1e-4, 118, 115, 22), ("b", 1e-6, 118, 100, 22), ("b", 1e-8, 104, 99, 22),
        ("b_prime", 1e-4, 82, 82, 14), ("b_prime", 1e-6, 82, 68, 14), ("b_prime", 1e-8, 68, 68, 14)]
    assert rows_r()["nominal"][4]["pooled"] == runs["7", None]["pooled"]
    j, _, thresholds, _ = world_r()
    kept = xp2table.kept_t(token(), j, "4o", 0.05, thresholds)
    assert (kept.size, kept.sum(), kept[60:72].any()) == (168, 111, False)  # t05 is the sixth scene


def test_the_calibrated_rows_equal_designs_json():
    """Nothing is calibrated again: the thresholds of the file, with "-inf", give the numbers of the calibration."""
    _, _, thresholds, designs = world_r()
    feasible = 0
    for (row, alpha), x in runs_of(rows_r()).items():
        if row not in ENTRY:
            continue
        want = base.entry(designs, *ENTRY[row], alpha)["pooled"]
        want = {k: v for k, v in want.items() if k not in ("windows_per_scene", "n_scenes")}
        assert x["pooled"] == want, (row, alpha)
        feasible += all(f["coastal"]["feasible"] for f in base.entry(thresholds, *ENTRY[row], alpha)["folds"])
    assert 0 < feasible < 30


def test_the_matching_of_world_r():
    """r*, false positives, AP_pt. The land block takes one false positive from every row but 1 and 2; row 1 has the 800
    px pass, without those of column 4; row 4o divides by its 13 scenes and by row 2 over the same scenes."""
    got = match_r()
    runs = runs_of(got)
    assert (got["r_star"], got["not_reached"]) == (0.7, [])
    for row, (_, _, fp, fp60, ap) in ROWS_R.items():
        x, n = runs[row, None if row in "1237" else .05], 13 if row == "4o" else 14
        assert (x["n_eval_scenes"], x["n_objects"]) == ((13, 101) if row == "4o" else (14, 110)), row
        assert (x["at_r_star"]["fp"], x["at_r_secondary"]["fp"]) == (fp, fp60), row
        assert x["at_r_star"] == x["at_r_primary"], row
        assert (x["at_r_star"]["fp_per_scene"], x["at_r_secondary"]["fp_per_scene"]) == (fp / n, fp60 / n), row
        assert x["ap_pt"] == pytest.approx(ap, abs=5e-7), row
        assert x["ap_pt_kept"] == pytest.approx(1.002163 if row == "4o" else ap / .622217, abs=2e-6), row
    assert runs["9", .05]["max_recall"] == 79 / 110 and runs["3", None]["max_recall"] == 82 / 110
    # the smallest largest recall of the ten setters: row 8, 78 of 110 (the plain-loop recount of the joiner), above
    # 0.70, so no row has set r*
    assert runs["8", .05]["max_recall"] == 78 / 110
    assert (got["r_star_set_by"], got["r_primary_exploratory"], got["row_4o_scenes_left_out"]) == ([], False, ["t05"])


def test_the_matches_of_a_run_pooled_over_its_scenes_give_its_row_of_table1_match():
    """R8 pools subsets of run_matches; over all evaluation scenes the plain loops of this file give the numbers of the
    file."""
    j, scenes, thresholds, _ = world_r()
    runs = runs_of(match_r())
    for row, alpha in RUNS:
        found = xp2table.run_matches(token(), j, thresholds, scenes, row, alpha)
        assert list(found) == list(j.scene_sets["T_4o" if row == "4o" else "T"]), row
        pool = [(float(c), bool(hit)) for conf, tp, _ in found.values() for c, hit in zip(conf, tp)]
        n, x = sum(m[2] for m in found.values()), runs[row, alpha]
        assert (x["n_objects"], x["max_recall"]) == (n, sum(hit for _, hit in pool) / n), row
        for key, r in (("at_r_star", .7), ("at_r_secondary", .6), ("at_r_primary", .7)):
            assert x[key]["fp_per_scene"] == plain_fp(pool, n, r, len(found)), (row, key)
        assert x["ap_pt"] == pytest.approx(float(plain_ap(pool, n))), row


# ------------------------------------------------------------------ world R: the family

H1 = {"delta": 1 / 30, "p": 0.001, "ci": [-0.01, 0.2], "n_undefined": 7, "B": 10000, "num": 5}
#: false positives per scene of the rows 9 and 3 at a recall; None: not reached
FP_R = {.6: (27 / 14, 27 / 14), .65: (27 / 14, 55 / 14), .7: (27 / 14, 55 / 14), .72: (None, 55 / 14),
        .746: (None, None), None: (None, None)}


def match_at(match, r, fps):
    """table1_match.json with another r* and the false positives per scene of the rows 9 and 3 there."""
    match = copy.deepcopy(match)
    match["r_star"] = r
    for x in match["rows"]:
        fp = dict(zip((("9", .05), ("3", None)), fps)).get((x["row"], x["alpha"]))
        x["at_r_star"] = NOT_REACHED if fp is None else {**NOT_REACHED, "reached": True, "fp_per_scene": fp}
    return match


def family(j, scenes, rows, match, B=200, ps=(), h1=H1):
    """(family.json, the replicates of H2 to H5) with B draws in place of 10,000; the defaults are asked for. ``ps``:
    the p values of H2 to H5 in place of those of the replicates."""
    seen, ps = [], list(ps)

    def kept(*args, **kw):
        assert len(args) == 5 and kw == {}
        return KEPT_BOOTSTRAP(*args, B=B)

    def test(deltas, *args, **kw):
        seen.append(np.array(deltas))
        out = DELTA_TEST(deltas, *args, **kw)
        return {**out, "p": ps.pop(0)} if ps else out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xstats, "location_kept_bootstrap", kept)
        mp.setattr(xstats, "delta_test", test)
        got = as_file(xp2table.run_family(token(), j, scenes, rows, match, h1))
    assert (got["r_star"], got["B"], got["seed"]) == (match["r_star"], B, 20261129)
    return got["hypotheses"], seen


@lru_cache(maxsize=None)
def family_r(r, fps=None):
    j, scenes, *_ = world_r()
    return family(j, scenes, rows_r(), match_at(match_r(), r, fps or FP_R[r]))


def same_as_slow(got, replicates, slow):
    """p, interval and the counts of H2 to H5, and every single replicate, against the slow second version."""
    for h, mine, want in zip(("H2", "H3", "H4", "H5"), replicates, slow, strict=True):
        np.testing.assert_allclose(mine, want, atol=1e-12, err_msg=h)
        assert got[h]["p"] == pytest.approx(plain_p(want)) and got[h]["n_undefined"] == np.isnan(want).sum(), h
        ci = plain_ci(want)
        ci = ci and [xrun.jsonable(c) if abs(c) == INF else pytest.approx(c, abs=1e-12) for c in ci]
        assert got[h]["ci"] == ci, h
    assert got["H5"]["n_plus_inf"] == np.isposinf(slow[3]).sum()


@pytest.mark.parametrize("r, p5, infinite", [(.65, 6, 0), (.7, 96, 45)])
def test_the_family_against_a_slow_second_version(r, p5, infinite):
    """Rule section 10: thresholds calibrated again in every replicate, matching inside the drawn blocks."""
    got, replicates = family_r(r)
    slow = slow_replicates(r)
    same_as_slow(got, replicates, slow)
    assert [round(got[h]["p"] * 201, 6) for h in ("H2", "H3", "H4", "H5")] == [4, 8, 8, p5]
    assert (got["H5"]["n_plus_inf"], int(np.isneginf(slow[3]).sum()), got["H5"]["both_unreached"]) == (infinite, 0, 0)
    assert got["H5"]["ci"][1] == ("inf" if infinite else pytest.approx(-9 / 7))


def test_the_points_of_the_family():
    """H2 and H3 against S-CLS at 800 px, H4 against S-DET at 1/2 scale; H5 = row 9 minus row 3, full-scene. The pair
    across the block border is a false positive and a miss in the block-partitioned form."""
    got, _ = family_r(.7)
    for h, a, b, n in (("H2", 67, 39, 84), ("H3", 67, 81, 84), ("H4", 134, 162, 168)):
        assert (got[h]["kept_a"], got[h]["kept_b"], got[h]["n_units"]) == (a, b, n), h
        assert got[h]["delta"] == pytest.approx((a - b) / n), h
        assert set(got[h]) == {"kept_a", "kept_b", "n_units", "delta", "ci", "p", "n_undefined", "p_holm", "reject"}
    five = got["H5"]
    assert set(five) == {"fp_a", "fp_b", "delta", "delta_blocks", "difference", "ci", "p", "n_undefined", "n_plus_inf",
                         "both_unreached", "p_holm", "reject"}
    assert [five[k] for k in ("fp_a", "fp_b", "delta", "delta_blocks", "difference")] == pytest.approx(
        [27 / 14, 55 / 14, -2, -29 / 14, 1 / 14])
    low = family_r(.6)[0]["H5"]
    assert [low[k] for k in ("delta", "delta_blocks", "difference")] == pytest.approx([0, -1 / 14, 1 / 14])


def test_holm_over_the_five_with_h1_of_its_file():
    """p of H1 to H5: .001, 4/201, 8/201, 8/201, 6/201. H1 is below .05 / 5; 4/201 is above .05 / 4, and all after it
    stand, whatever their own limit is."""
    got, _ = family_r(.65)
    assert got["H1"] == {"delta": 1 / 30, "ci": [-0.01, 0.2], "p": 0.001, "n_undefined": 7,
                         "p_holm": pytest.approx(.005), "reject": True}
    assert set(got) == {"H1", "H2", "H3", "H4", "H5"}
    assert [got[h]["p_holm"] for h in sorted(got)] == pytest.approx([.005, 16 / 201, 18 / 201, 18 / 201, 18 / 201])
    assert [got[h]["reject"] for h in sorted(got)] == [True, False, False, False, False]


@pytest.mark.parametrize("p, p_holm, reject", [
    ((.004, .001, .005, .002, .003), (.009, .005, .009, .008, .009), True),  # .001 * 5, .002 * 4, .003 * 3, ...
    ((.03, .011, .05, .02, .04), (.09, .055, .09, .08, .09), False)])  # .011 > .05 / 5: none
def test_holm_through_the_family_all_rejected_or_none(p, p_holm, reject):
    """P2-09a: Holm by hand over H1 to H5, with p of H1 from its file and those of H2 to H5 put in its place."""
    j, scenes, *_ = world_r()
    got = family(j, scenes, rows_r(), match_r(), B=20, ps=p[1:], h1={**H1, "p": p[0]})[0]
    assert [got[h]["p"] for h in sorted(got)] == list(p)
    assert [got[h]["p_holm"] for h in sorted(got)] == pytest.approx(p_holm)
    assert [got[h]["reject"] for h in sorted(got)] == [reject] * 5


def test_one_arm_that_misses_r_star():
    """Row 9 needs 80 of 110 objects at 0.72 and has 79: Delta is +inf; row 3 unreached: -inf."""
    got, _ = family_r(.72)
    five = got["H5"]
    keys = ("fp_a", "fp_b", "delta", "delta_blocks", "difference")
    assert [five[k] for k in keys] == [None, 55 / 14, "inf", "inf", None]
    assert (five["n_plus_inf"], five["ci"][1], five["both_unreached"], round(five["p"] * 201, 6)) == (186, "inf", 1, 30)
    five = family_r(.7, (27 / 14, None))[0]["H5"]
    assert (five["delta"], five["delta_blocks"], five["difference"]) == ("-inf", pytest.approx(-29 / 14), None)
    assert (five["fp_a"], five["fp_b"]) == (pytest.approx(27 / 14), None)


def test_a_finite_point_with_an_infinite_block_point_and_a_negative_difference():
    """At 0.72 row 3 reaches r* in the blocks and row 9 does not (+inf in the slow version too). With full-scene
    points of a file made by hand, 27/14 and 55/14, Delta is finite and no difference is formed. With 27/14 and 57/14
    at 0.70 the full-scene Delta lies below the block-partitioned one."""
    identity = slow_deltas({s: [0, 1] for s in T}, .72, {s: numbers_r(s) for s in T})[3]
    five = family_r(.72, (27 / 14, 55 / 14))[0]["H5"]
    assert (identity, five["delta"], five["delta_blocks"], five["difference"]) == (INF, pytest.approx(-2), "inf", None)
    five = family_r(.7, (27 / 14, 57 / 14))[0]["H5"]
    assert [five[k] for k in ("delta", "delta_blocks", "difference")] == pytest.approx([-30 / 14, -29 / 14, -1 / 14])


@pytest.mark.parametrize("r", [.746, None])
def test_both_arms_miss_r_star(r):
    """An interval [0, 0] would read as equality: null, also where r* itself is null. p stays in the family."""
    five = family_r(r)[0]["H5"]
    assert all(five[k] is None for k in ("fp_a", "fp_b", "delta", "delta_blocks", "difference", "ci"))
    assert (five["p"], five["p_holm"], five["reject"], five["both_unreached"]) == (1, 1, False, 200)
    assert five["n_undefined"] == 0  # a replicate where both arms miss r* is 0 in xstats, never undefined
    assert family_r(r)[0]["H2"]["delta"] == pytest.approx(1 / 3)


def test_both_arms_that_miss_r_star_on_the_original_data_give_p_1():
    """As for r* null (DEC30): no point, no interval and p = 1 in Holm, while the replicates stay as drawn (45 of 200
    with row 3 alone at 0.70, none with neither)."""
    five = family_r(.7, (None, None))[0]["H5"]
    assert all(five[k] is None for k in ("fp_a", "fp_b", "delta", "delta_blocks", "difference", "ci"))
    assert (five["p"], five["p_holm"], five["reject"]) == (1, 1, False)
    assert (five["n_plus_inf"], five["both_unreached"], five["n_undefined"]) == (45, 0, 0)


def test_both_arms_miss_r_star_in_the_blocks_alone():
    """One scene of 1 x 6 cells, every unit kept: the fifth object lies 5 px right of the block edge x = 4000 and its
    detection 5 px left of it. 5 of 5 objects in the full scene, 4 in the blocks; there the function gives 0.0, which is
    no number."""
    inputs = {s: scene_in([[5.0] * 6], [[0] * 6]) for s in ("d0", "A")}
    j = xp2calib.join(token(), ("d0",), (), ("A",), inputs, {"location_of": {"d0": 1, "A": 2}}, manual_available=True)
    geom, at_x = geometry("A", 1, 6), (400, 1200, 2000, 2800, 4005)
    labels = label_cache(geom, [(400, x, "HIGH", "True", "AIS", 1.0) for x in at_x])
    dets = [(x + .5 - 10 * (x == 4005), 400.5, .9) for x in at_x]
    scenes = {"A": xp2table.table_scene(token(), j, "A", caches_of(geom, dets, labels))}
    thresholds = given({}, folds=(("A",),))
    rows = as_file(xp2table.row_metrics(token(), j, thresholds))
    match = as_file(xp2table.row_matching(token(), j, thresholds, scenes))
    assert match["r_star"] == .7 and runs_of(match)["9", .05]["max_recall"] == 1
    five = family(j, scenes, rows, match_at(match, .9, (0, 0)), B=20)[0]["H5"]
    assert (five["delta"], five["delta_blocks"], five["difference"]) == (0, None, None) and five["ci"] is not None


def test_a_group_of_t_without_units():
    """Every T unit in open sea: H3 has no unit and no number, and its undefined replicates count against it. t00 to t04
    share a location here: their thresholds come from the other scenes. One false positive more lies on land, in a unit
    that row 9 skips: it leaves row 3 alone."""
    location, land = {**base.LOCATION, **dict.fromkeys(T[:5], 7)}, (("t00", 2900.5, 400.5), ("t02", 3700.5, 400.5))
    scenes = dict(world_r()[1])
    boxes = scenes["t02"].boxes["det896"]
    on_land = boxes.land | (boxes.xy == land[1][1:]).all(axis=1)
    assert (boxes.land.sum(), on_land.sum()) == (0, 1)
    scenes["t02"] = scenes["t02"]._replace(boxes={"det896": boxes._replace(land=on_land)})
    inputs = {}
    for s in D + T:
        caches, half = caches_r(s)
        inputs[s] = xp2calib.scene_inputs(token(), s, caches, half=half)
        if s in T:
            inputs[s]["arrays"]["group"] = np.zeros((2, 6), np.int8)
    j = base.joined(inputs, location=location)
    thresholds = as_file(xp2calib.run_designs(token(), j)[0])
    rows = as_file(xp2table.row_metrics(token(), j, thresholds))
    x = runs_of(rows)["9", .05]
    assert (x["kept_coastal"], x["pooled"]["kept_fraction_coastal"], x["pooled"]["smr_coastal"]) == (0, None, None)
    got, replicates = family(j, scenes, rows, match_at(match_r(), .7, FP_R[.7]))
    same_as_slow(got, replicates, slow_replicates(.7, location=location, group_of=lambda row: 0, land=land))
    assert got["H3"] == {"kept_a": 0, "kept_b": 0, "n_units": 0, "delta": None, "ci": None, "p": 1, "n_undefined": 200,
                         "p_holm": 1, "reject": False}


@pytest.mark.parametrize("row", ["9", "5", "6"])
@pytest.mark.parametrize("key", ["kept_open_sea", "kept_coastal"])
def test_one_unit_that_differs_from_the_rows_is_an_error(row, key):
    """The two calibrations of the same run must agree in every column."""
    j, scenes, *_ = world_r()
    rows = copy.deepcopy(rows_r())
    runs_of(rows)[row, .05][key] -= 1
    with pytest.raises(ValueError, match="differ"):
        family(j, scenes, rows, match_r(), B=1)


def test_the_objects_of_every_replicate_are_those_that_evaluate_counts(monkeypatch):
    """The guard of H5 counts the objects of the drawn blocks before the bootstrap (DEC30): the number that
    evaluate.fp_at_recall receives for both arms of every replicate and of the block-partitioned point."""
    (j, scenes, *_), rows, match = world_r(), rows_r(), match_r()  # before the counts: the matching calls evaluate
    counted, seen, count, fp = [], [], xp2table._objects, evaluate.fp_at_recall
    monkeypatch.setattr(xp2table, "_objects", lambda *a: counted.append(count(*a)) or counted[-1])
    monkeypatch.setattr(evaluate, "fp_at_recall", lambda conf, tp, n, *a: seen.append((len(counted), n)) or fp(
        conf, tp, n, *a))
    family(j, scenes, rows, match, B=20)
    assert [len(c) for c in counted] == [20, 1] and {c for c, _ in seen} == {2}
    assert [n for _, n in seen] == np.repeat(np.concatenate(counted), 2).tolist()
    assert len({n for _, n in seen}) > 3  # the blocks hold 4 or 7 objects


@pytest.mark.parametrize("fps", [(27 / 14, 55 / 14), (None, 55 / 14), (None, None)])
def test_a_replicate_where_evaluate_and_the_rule_differ_ends_the_family_before_the_bootstrap(monkeypatch, fps):
    """Also when row 9, or both arms, miss r* on the original data."""
    j, scenes, *_ = world_r()
    monkeypatch.setattr(xp2table, "_objects", lambda matchers, draws, offsets: np.r_[np.full(len(draws) - 1, 110),
                                                                                     40980])
    monkeypatch.setattr(xstats, "fp_delta_bootstrap_ragged", lambda *a: pytest.fail("the bootstrap ran"))
    with pytest.raises(ValueError, match="recall 0.55 with 40980 objects"):
        family(j, scenes, rows_r(), match_at(match_r(), .55, fps), B=20)


def test_the_label_rows_go_to_the_blocks_of_their_units():
    """Label rows in file order at x 2000 (no unit: a label error), 1200 and 400 over the units [[True, True, False]]:
    label_unit [1, 0]. Those units share one resampling block (5 x 5 cells), so a third unit in column 5 gives the
    scene a second block: a row given to it leaves a detection without its object and the object without a
    detection, both arms miss r* in the blocks and delta_blocks is null; in the right blocks it is 0."""
    for units in ([[True, True, False]], [[True, True, False, False, False, True]]):
        inputs = {s: scene_in([[5.0] * len(units[0])], [[0] * len(units[0])]) for s in ("d0", "A")}
        inputs["A"]["arrays"]["unit_mask"] = np.array(units)
        j = xp2calib.join(token(), ("d0",), (), ("A",), inputs, {"location_of": {"d0": 1, "A": 2}},
                          manual_available=True)
        geom = geometry("A", 1, len(units[0]))
        labels = label_cache(geom, [(400, x, "HIGH", "True", "AIS", 1.0) for x in (2000, 1200, 400)],
                             units=np.array(units), errors=1)
        scenes = {"A": xp2table.table_scene(token(), j, "A", caches_of(geom, [(405.5, 400.5, .9), (1205.5, 400.5, .8)],
                                                                        labels))}
        assert scenes["A"].label_unit.tolist() == [1, 0]
    thresholds = given({}, folds=(("A",),))
    rows = as_file(xp2table.row_metrics(token(), j, thresholds))
    match = as_file(xp2table.row_matching(token(), j, thresholds, scenes))
    five = family(j, scenes, rows, match, B=20)[0]["H5"]
    assert (five["delta"], five["delta_blocks"], five["difference"]) == (0, 0, 0)


def test_a_low_row_near_a_detection_takes_it_away_in_the_blocks_too():
    """Rule 8.3 inside the blocks: a LOW row 10 px from the false positive of .55 in column 4 of t03, which row 3 has,
    removes it in the slow version and in the module."""
    j, scenes, *_ = world_r()
    caches, _ = caches_r("t03")
    geom = xp1cache.geometry_from_cache(*caches["geometry"])
    _, ship, manual, _ = base.cells("W20", "t03")
    rows = [(800 * r + 400, 800 * c + 400, "HIGH", "True", "manual" if manual[r, c] else "AIS", 1.0)
            for r, c in np.argwhere(ship)]
    rows += [(800 * r + 400, 3600, conf, vessel, "AIS", 1.0) for r in (0, 1)
             for conf, vessel in (("LOW", "True"), ("HIGH", "False"))]
    (got, meta), (want, meta_r) = label_cache(geom, rows), caches["labels"]  # the rows of world R
    assert meta == meta_r and set(got) == set(want) and all(np.array_equal(got[k], want[k]) for k in want)
    caches["labels"] = label_cache(geom, rows + [(400, 3710, "LOW", "True", "AIS", 1.0)])
    low = xp2table.table_scene(token(), j, "t03", caches)
    assert [(c + .5, r + .5) for r, c in zip(low.labels.row, low.labels.col)] == [
        q[:2] for q in labels_r("t03")] + [(3710.5, 400.5)]
    got, replicates = family(j, {**scenes, "t03": low}, rows_r(), match_at(match_r(), .7, FP_R[.7]))
    same_as_slow(got, replicates, slow_replicates(.7, extra={"t03": [(3710.5, 400.5, True)]}))
    assert (replicates[3] != family_r(.7)[1][3]).any()


# ------------------------------------------------------------------ the module


def test_every_public_function_asks_for_the_token():
    """With its own words, so before it calls another one."""
    words = {"row_folds": "the folds of a table row", "nominal_folds": "the folds of a nominal threshold",
             "row_metrics": "the rows of Table I", "table_scene": "the detections and labels of a T scene",
             "row_detections_t": "the detections of a table row", "row_matching": "the matching of the table rows",
             "official_rows": "the official F1", "run_family": "H2 to H5", "kept_t": "the keep set of a table row",
             "run_matches": "the matches of a table row", "entry_folds": "the folds of an entry of thresholds.json"}
    public = {n: f for n, f in vars(xp2table).items() if inspect.isfunction(f) and not n.startswith("_")
              and f.__module__ == xp2table.__name__}
    assert set(public) == set(words)
    for name, f in public.items():
        with pytest.raises(xguard.GuardRefused, match=words[name]):
            f(*[None] * len(inspect.signature(f).parameters))


def test_the_module_names_no_function_of_the_version_2_geometry():
    """evaluate.row_detections makes the confidence float64 and knows one scene size."""
    names = base.named_in(ast.parse(inspect.getsource(xp2table)))
    assert not names & {"row_detections", "detection_units", "DEFAULT_GEOMETRY"}
