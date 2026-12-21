"""sarscreen.xp2secondary (code round R8a, P2-12; DEC33; R8A_SHEET.md sections 4, 5 and 8): the interval engines, the
five generalisations of xstats, xp2table and xp2calib, and the secondary items.

Every expected number is a literal counted by hand (or taken from the hand probes of design note 2 section 10) or the
result of a plain loop in this file, never of the module under test. The worlds:

W20, W20u, edge, none, C   tests/test_xp2calib.py: 22 scenes (D d0 to d7, T t00 to t13) of 2 x 6 cells with two
                           resampling blocks per scene (W20 and its variants) or 3 x 3 cells with one block (C)
H, P, R                    tests/test_xp2table.py: Table I inputs (one T scene; two T scenes; W20 as caches with
                           detection lists)
HAND                       note 2 section 10 item 2: 8 units in 3 scenes and 2 locations, two given folds
"""

import ast
import copy
import functools
import hashlib
import inspect
import json
import math
import re
import types
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

import test_xp2calib as base
import test_xp2table as table
from sarscreen import (calibrate, evaluate, rule_v3, seamask, windows, xcalibrate, xdetect, xguard, xmask, xp2calib,
                       xp2report, xp2secondary, xp2table, xrun, xstats)
from sarscreen.xtypes import SceneGeometry
from test_xp2calib import CX3, D, INF, LOCATION, T, token

sec = xp2secondary

# ------------------------------------------------------------------ worlds

# world(kind) -> Joined; designs(kind) -> (thresholds, designs)
world, designs, gate = base.world, base.designs, base.gate
# R: (j, scenes, thresholds, designs), rows, match
world_r, rows_r, match_r = table.world_r, table.rows_r, table.match_r
world_h, world_p, as_file = table.world_h, table.world_p, table.as_file


def scene_index(j, sid):
    """The scene index of a scene ID in the unit table of ``j``."""
    return list(j.table.scenes).index(sid)


def given(t):
    """Both groups at the threshold ``t`` (a given threshold, as the hand probe of note 2 section 10)."""
    th = calibrate.Threshold(t, 0, 0.05, "given", True, 0, 0, 0)
    return {calibrate.OPEN: th, calibrate.COASTAL: th}


def hand_units(block=(0,) * 8):
    """Note 2 section 10 item 2 (design/probes/designer2_items_2_4_5.py): 8 units in scenes 0, 0, 0, 1, 1, 2, 2, 2,
    locations {0: 1, 1: 1, 2: 2}; fold holdout_01 (scenes 0, 1) at 0.4, holdout_02 (scene 2) at 0.25. Pooled SMR .5,
    open 1/3, coastal 2/3, kept 5/8, ship-weighted 4/8; per location num [2, 1], den [4, 2]."""
    u = calibrate.Units(scene=[0, 0, 0, 1, 1, 2, 2, 2], score=[.9, .2, .5, .1, .8, .3, INF, .05],
                        group=[0, 1, 0, 0, 1, 0, 1, 1], n_ships=[1, 2, 0, 1, 1, 1, 1, 1], block=list(block))
    folds = [xcalibrate._fold_from_thresholds(u, "holdout_01", (), (0, 1), given(.4)),
             xcalibrate._fold_from_thresholds(u, "holdout_02", (), (2,), given(.25))]
    return u, folds, {0: 1, 1: 1, 2: 2}


LAB_XY = np.array([[100, 100], [300, 100], [500, 100], [700, 100]], float)
DETS4 = {"d1": ((101, 100), .9), "d2": ((900, 900), .8), "d3": ((301, 100), .7), "d4": ((1200, 1200), .6),
         "d5": ((501, 100), .5), "d6": ((705, 100), .3)}


def hand_triple(names):
    """Note 2 section 10 item 4: the scene_match triple of the named detections on the four labels."""
    xy = np.array([DETS4[n][0] for n in names], float).reshape(-1, 2)
    conf = np.array([DETS4[n][1] for n in names], np.float32)
    return xdetect.scene_match(xy, conf, LAB_XY, np.zeros(4, np.int8), np.arange(4))


def test_the_worlds():
    """The worlds this file uses are the ones of their own files (known answers from there)."""
    u, folds, location = hand_units()
    p = evaluate.summarise_folds(u, folds)["pooled"]
    assert (p["smr"], p["kept_fraction"], p["ship_weighted_miss"]) == (.5, .625, .5)
    j = world("W20")
    assert [j.table.scenes[k] for k in j.scene_sets["T"]] == list(T)
    blocks = xstats.scene_blocks(xp2calib._units(j, "CFAR", j.scene_sets["T"]), j.scene_sets["T"])
    assert len(blocks) == 14 and {len(b) for b in blocks} == {2}
    jr, scenes, thresholds, _ = world_r()
    assert sorted(scenes) == sorted(T) and len(thresholds["entries"]) == 246
    assert hand_triple(["d1", "d3"])[2] == 4


# ------------------------------------------------------------------ the five generalisations (sheet section 4)

#: SHA-256 of the canonical form of outputs of the base code (project after R7), computed in a copy of the base tree:
#: family.json (H2 to H5 with the replicates of every hypothesis, world R at every r* of FP_R), table1_rows.json and
#: table1_match.json (R, H, P), official_f1.json (P), e1.json and h1.json (W20, W20u, edge, none, C 3).
BASE_PINS = {
    "family_r_0.6": "5f8225a6f078840f8b2ef8889399353297bb554971a653985f2916d3bddecf71",
    "family_r_0.65": "3cb9e4deedf4c6208e16898da7bf82ce85ecb8af820c799decd61440ef5ca454",
    "family_r_0.7": "aad277dd96cecfb0ca030483e041fb293ae2e087df3d9e07fc509ad0f947b683",
    "family_r_0.72": "9b5120b1a7080e824b73b1fa320c1aea259292b785f5d23ae9a3c01f5d19e340",
    "family_r_0.746": "a05f52cb09e0ea9457eb66887cffdbec56b18e3b568d5202913a8934307c055a",
    "family_r_None": "a05f52cb09e0ea9457eb66887cffdbec56b18e3b568d5202913a8934307c055a",
    "rows_r": "3bb911003aa5f8eb789cdbd5baba933358d3ebb4c92a6d5a569d2f3799386bfb",
    "match_r": "2ca0d09114f9a566c204ac8e4c562b25d9a4c1940dce972e24cddb74ae693c31",
    "rows_h": "7835296b61b3a0995fde0ab28274737862c817599876466acddc4301731b0bbf",
    "match_h": "e7fc0dde185c7c1e4e0620297d966c0ecb18d6e54cc935ecc0e3a980bf331952",
    "match_p": "88971af646569d0669e2ffcb3bf1dc8a980c8fe1ce6191e0be4783325a8d97f4",
    "official_p": "719e77795501e344230adda3d729f1d611840265c84c2d5f48232c47377d323f",
    "official_p_inf": "9fdddd9242d5132fa42fccbf24e20a2e22fa9dd4e5c02b03a45c86eb4eccd2f7",
    "e1_W20": "3e2e9d9f44bde9823c55c6f2bb3c6a461e345c8f2c052dec706ac6714bae04eb",
    "h1_W20": "6676b5ddf677478c1734f927c1cbe522f543a695346077ce3252174ecfe847c4",
    "e1_W20u": "9437e70baee9124c12c2b1dad3c688a72fcde0249662260dc42fff85aa3de84d",
    "h1_W20u": "1c6f4f9b8c9c8f87587597a8aed60895ce8cd7f3936317c9fbbc67bf9a3f179a",
    "e1_edge": "c407f5e8b68967344ae9c1a7712008c2498c39f317ba5927d57de20247d6bbd6",
    "h1_edge": "6d4a84aeb235e370e29121a42fb78c2cf609b9a32f6ad08361a2b0fcc2b28d34",
    "e1_none": "c3c60e8e4da139a5fc3b0cee9b65bcb2789993ddbcf73edd1f3ceee402de293c",
    "h1_none": "39d548f553fa187f1e6a0594789c9cea497669ad19b0a7737f792bb9ceb061f8",
    "e1_3": "40942ba7c6236c3bf2091174457773fc518366699bc1f2010386ba0b6f48a3bd",
    "h1_3": "f4a4d0eb3d33eaae95635dbe039c66004f995257319695eea5ae90577e847b15",
}


def canon(x):
    """A canonical form: arrays by dtype, shape and the SHA-256 of their bytes, floats by their hex form."""
    if isinstance(x, np.ndarray):
        return ["nd", str(x.dtype), list(x.shape), hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()]
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x).hex()
    return x if x is None or isinstance(x, str) else repr(x)


def digest(x):
    return hashlib.sha256(json.dumps(canon(x), sort_keys=True).encode()).hexdigest()


def pinned_output(name):
    """The output behind a name of BASE_PINS, made as in the copy of the base tree."""
    kind, _, arg = name.rpartition("_")
    if name.startswith("family_r_"):
        return table.family_r(None if arg == "None" else float(arg))
    if name in ("rows_r", "match_r"):
        return {"rows_r": rows_r, "match_r": match_r}[name]()
    if name in ("rows_h", "match_h"):
        jh, th = world_h(), table.given(table.GIVEN_H, without=("t1",))
        if name == "rows_h":
            return as_file(xp2table.row_metrics(token(), jh, th))
        return as_file(xp2table.row_matching(token(), jh, th, table.scenes_h(jh)))
    if name == "match_p":
        return table.match_p({})[0]
    if name.startswith("official_p"):
        return table.official_p() if name == "official_p" else table.official_p(nine=(INF, INF))
    fn = {"e1": xp2calib.run_e1, "h1": xp2calib.run_h1}[kind]
    try:
        return as_file(fn(token(), world(int(arg) if arg.isdigit() else arg)))
    except Exception as e:  # noqa: BLE001 (as in the copy: a refusal is pinned by its type)
        return "raised " + type(e).__name__


@pytest.mark.parametrize("name", BASE_PINS)
def test_the_outputs_of_the_base_code_stay_byte_equal(name):
    """Sheet section 4: family.json (replicates by their bytes, delta, delta_blocks, p), table1_rows.json,
    table1_match.json, official_f1.json, e1.json and the H1 content are those of the base code."""
    assert digest(pinned_output(name)) == BASE_PINS[name]


class _Matcher:
    """A matcher that names itself: match(keep) gives (name, keep sum, 0)."""

    def __init__(self, name):
        self.name = name

    def match(self, keep):
        return self.name, int(np.sum(keep)), 0


def test_arm_matches_lists_the_drawn_block_instances_in_draw_order():
    """xstats._arm_matches(matchers, keep_fn, b, row, offsets): the matches of every drawn block instance, scene by
    scene, keep_fn called with (b, s, pos)."""
    matchers = [[_Matcher("s0b0"), _Matcher("s0b1")], [_Matcher("s1b0")], [], [_Matcher("s3b0"), _Matcher("s3b1")]]
    calls = []

    def keep_fn(b, s, pos):
        calls.append((b, s, pos))
        return np.ones(s + pos + 1, bool)

    got = xstats._arm_matches(matchers, keep_fn, 7, np.array([1, 1, 0, 1, 0]), np.array([0, 2, 3, 3, 5]))
    assert got == [("s0b1", 1, 0), ("s0b1", 2, 0), ("s1b0", 2, 0), ("s3b1", 4, 0), ("s3b0", 5, 0)]
    assert calls == [(7, 0, 0), (7, 0, 1), (7, 1, 0), (7, 3, 0), (7, 3, 1)]


def plain_ltt(scores, alpha, grid):
    """Binary LTT with the exact binomial p-value, fixed-sequence over the ascending grid, by a plain loop: the largest
    grid value t such that every grid value up to t has P(Bin(n, alpha) <= misses(t)) <= delta; -inf if none."""
    from scipy import stats as sps
    n, best = len(scores), -math.inf
    for t in grid:
        if sps.binom.cdf(sum(s < t for s in scores), n, alpha) > rule_v3.LTT_DELTA:
            break
        best = t
    return best


def holdout_world():
    """Binary units of 6 scenes at 3 locations (positions 0, 0, 1, 1, 2, 2), two groups, one AK unit."""
    rng = np.random.default_rng(3)
    scene = np.repeat(np.arange(6), 12)
    score = np.round(rng.normal(0, 1, scene.size), 2)
    score[5] = INF
    u = calibrate.Units(scene=scene, score=score, group=np.tile([0, 1], 36), n_ships=rng.integers(0, 3, scene.size),
                        block=np.zeros(scene.size, int))
    idx = [np.flatnonzero(scene == k) for k in range(6)]
    return u, idx, np.array([0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("alpha", [.05, .1, .3])
def test_the_ltt_branch_of_the_holdout_thresholds_is_calibrate_ltt_on_binary_units(alpha):
    """Sheet section 4: method "ltt" gives calibrate.ltt(..., binary=True) (tests/test_calibrate.py:133) on the
    scorable ship-bearing units of the other locations, per group; the default stays CRC."""
    u, idx, loc = holdout_world()
    grid = np.concatenate([[-INF], np.round(np.arange(-3, 3.001, .01), 2)])
    got = xstats._holdout_thresholds(u, idx, loc, 3, alpha, grid, True, method="ltt")
    crc = xstats._holdout_thresholds(u, idx, loc, 3, alpha, grid, True)
    for j in range(3):
        for g in (0, 1):
            s = [u.score[i] for k in range(6) if loc[k] != j for i in idx[k]
                 if u.group[i] == g and u.n_ships[i] > 0 and u.score[i] != INF]
            assert got[j, g] == calibrate.ltt(np.array(s), np.ones(len(s)), len(s), alpha, grid, rule_v3.LTT_DELTA,
                                              binary=True).t == plain_ltt(s, alpha, grid)
            assert crc[j, g] == calibrate.crc_binary_fast(np.array(s), alpha, grid)
    marginal = xstats._holdout_thresholds(u, idx, loc, 3, alpha, grid, False, method="ltt")
    s = [u.score[i] for k in range(6) if loc[k] != 0 for i in idx[k] if u.n_ships[i] > 0 and u.score[i] != INF]
    assert list(marginal[0]) == [plain_ltt(s, alpha, grid)] * 2
    with pytest.raises(ValueError, match="method"):
        xstats._holdout_thresholds(u, idx, loc, 3, alpha, grid, True, method="hb")


def test_entry_folds_asks_for_the_token_and_rebuilds_the_folds_of_every_design():
    """Sheet section 4: xp2table.entry_folds(token, j, key, thresholds) gives the folds of an entry of thresholds.json;
    on them evaluate.summarise_folds (xcalibrate.summarise_location_folds for (d)) gives designs.json."""
    j = world("W20")
    th, de = (as_file(x) for x in designs("W20"))
    with pytest.raises(xguard.GuardRefused):
        xp2table.entry_folds(None, j, ("b", "CFAR", "groupwise", .05, "crc"), th)
    for e in de["entries"]:
        if e["screen"] not in ("CFAR", "SEA") or e["alpha"] != .05:
            continue
        key = (e["design"], e["screen"], e["form"], e["alpha"], e["method"])
        units, folds = xp2table.entry_folds(token(), j, key, th)
        if e["design"] in ("d_a", "d_b"):
            assert all(isinstance(f, xcalibrate.LocationFold) for f in folds)
            assert as_file(xcalibrate.summarise_location_folds(units, folds, e["form"] == "groupwise")) == e["summary"]
        else:
            assert as_file(evaluate.summarise_folds(units, folds)["pooled"]) == e["pooled"], key


def test_entry_folds_of_design_d_hold_no_threshold_of_an_infeasible_group():
    """W20u (d-b), group-wise, 0.05: coastal is infeasible in 19 of 20 folds (tests/test_xp2calib.py:466). Those folds
    hold no coastal threshold and no coastal unit; evaluating them again raises."""
    j = world("W20u")
    th = as_file(designs("W20u")[0])
    units, folds = xp2table.entry_folds(token(), j, ("d_b", "CFAR", "groupwise", .05, "crc"), th)
    assert [f.feasible[calibrate.COASTAL] for f in folds] == [False] * 19 + [True]
    assert [f.n[calibrate.COASTAL] for f in folds] == [18] * 19 + [19]
    for f in folds[:19]:
        assert set(f.fold.thresholds) == {calibrate.OPEN}
        assert not (units.group[f.fold.eval_idx] == calibrate.COASTAL).any()
        assert (units.group[f.fold.eval_idx] == calibrate.OPEN).sum() == 6 * len(f.fold.eval_scenes)  # 6 per scene
        with pytest.raises(KeyError):
            xcalibrate.reevaluate_folds(units, [f.fold])
    assert set(folds[19].fold.thresholds) == {calibrate.OPEN, calibrate.COASTAL}


def test_the_block_matchers_of_a_row():
    """Sheet section 4: _block_matchers(token, scenes, units, t, row): row 1 matches the 800 px pass, row 2 the 896 px
    pass with the boxes on land, row 3 (the default) without them (world R: one false positive of t00 on land)."""
    j, scenes, _, _ = world_r()
    t = j.scene_sets["T"]
    units = xp2calib._units(j, "CFAR", t)
    ordered = [scenes[j.table.scenes[i]] for i in t]

    def n_dets(row=None):
        m = xp2table._block_matchers(token(), ordered, units, t) if row is None else \
            xp2table._block_matchers(token(), ordered, units, t, row=row)
        return [sum(b.det_conf.size for b in ms) for ms in m]

    n800 = [s.boxes["det800"].conf.size for s in ordered]
    n896 = [s.boxes["det896"].conf.size for s in ordered]
    land = [int(s.boxes["det896"].land.sum()) for s in ordered]
    assert sum(land) == 1
    assert n_dets("1") == n800 and n_dets("2") == n896
    assert n_dets("3") == n_dets() == [a - b for a, b in zip(n896, land)]


def test_the_primary_folds_take_a_grouping():
    """Sheet section 4: _primary_folds(j, run, grouping) calibrates design (b) on the units of that grouping (W20:
    rule A puts every unit in the coastal group); the default is the primary grouping."""
    j = world("W20")
    units, folds = xp2calib._primary_folds(j, xp2calib.E1_RUN, grouping="rule_a")
    assert (units.group == calibrate.COASTAL).all() and len(folds) == 20
    primary, _ = xp2calib._primary_folds(j, xp2calib.E1_RUN)
    assert sorted(np.unique(primary.group)) == [0, 1]
    want = xcalibrate.design_location_out(units, j.location, j.scene_sets["D_T"], .05, xp2calib._grid("CFAR"), True)
    assert [f.thresholds[calibrate.COASTAL].t for f in folds] == [f.thresholds[calibrate.COASTAL].t for f in want]


# ------------------------------------------------------------------ engines (E)

RATIOS = ("smr", "smr_open_sea", "smr_coastal", "smr_all", "smr_all_open_sea", "smr_all_coastal", "kept_fraction",
          "kept_fraction_open_sea", "kept_fraction_coastal", "ship_weighted_miss", "windows_per_scene")
GRID = np.concatenate([[-INF], np.round(np.arange(-3, 3.001, .01), 2)])
Q = [50 * (1 - .95), 100 - 50 * (1 - .95)]  # the percentiles of the interval, as the rule's code writes them


def plain_draws(nb, B, seed=20261129):
    """The draws of rule section 10 written out: one call integers(0, nb of the column's scene) per replicate row."""
    nb = np.asarray(nb, int)
    offsets = np.concatenate([[0], np.cumsum(nb)])
    if offsets[-1] == 0:
        return np.empty((B, 0), int), offsets
    return np.random.default_rng(seed).integers(0, np.repeat(nb, nb)[None, :], size=(B, int(offsets[-1]))), offsets


def plain_kappa(a, b):
    n = len(a)
    if n == 0:
        return math.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return math.nan if pe >= 1 else (po - pe) / (1 - pe)


def same(got, want):
    """Equal arrays with NaN in the same places and the rest within 1e-12."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape and (np.isnan(got) == np.isnan(want)).all()
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=1e-15)


def test_the_constants():
    assert sec.DETECTION_B == (10_000, 2_000) and sec.EXPLORATORY_1 == ("CFAR_VV", "CFAR_VH", "CFAR_DB")
    assert sec.CELL_LATTICE == 160 and sec.KINDS == xrun.R8A_RECORD_KINDS and len(sec.KINDS) == 12
    assert sec.FILES == {k: k + ".json" for k in sec.KINDS} and sec.RATIOS == RATIOS
    assert issubclass(sec.IdentityMismatch, Exception)


def test_identity_compares_within_the_tolerance():
    sec._identity("a ratio", .1 + .2, .3)
    sec._identity("a ratio", None, None)
    sec._identity("a ratio", math.nan, None)
    sec._identity("a ratio", INF, INF)
    sec._identity("a count", 3, 3, exact=True)
    for got, want, exact in ((1.0, 1.0 + 1e-9, False), (None, .5, False), (.5, None, False), (3, 3.0000001, True),
                             (INF, 1e300, False)):
        with pytest.raises(sec.IdentityMismatch, match="a number"):
            sec._identity("a number", got, want, exact)


def test_revisited_and_new_t_scenes():
    """W20: the D locations are 1 to 8, T has 7 to 20, so t00 (7) and t01 (8) are revisited."""
    j = world("W20")
    revisited, new = sec._revisited(j)
    assert revisited == (scene_index(j, "t00"), scene_index(j, "t01"))
    assert new == tuple(scene_index(j, s) for s in T[2:])


def test_subset_folds_cut_every_array_together():
    """Scenes 1 and 2 of the hand case: kept .1 F, .8 T (at .4), .3 T, inf T, .05 F (at .25); misses: units 3 and 7;
    the scorable ship-bearing units 3, 4, 5, 7."""
    u, folds, _ = hand_units()
    cut = sec._subset_folds(u, folds, (1, 2))
    assert [f.eval_scenes for f in cut] == [(1,), (2,)] and [f.name for f in cut] == ["holdout_01", "holdout_02"]
    p = evaluate.summarise_folds(u, cut)["pooled"]
    assert (p["kept"], p["n_units"], p["smr"], p["ship_weighted_miss"], p["n_ships"]) == (3, 5, .5, .4, 5)
    assert [f.eval_scenes for f in sec._subset_folds(u, folds, (0,))] == [(0,)]
    assert cut[0].thresholds is folds[0].thresholds
    j = world("W20u")
    th = as_file(designs("W20u")[0])
    units, dfolds = xp2table.entry_folds(token(), j, ("d_b", "CFAR", "groupwise", .05, "crc"), th)
    one = sec._subset_folds(units, dfolds, dfolds[19].fold.eval_scenes)
    assert len(one) == 1 and isinstance(one[0], xcalibrate.LocationFold) and one[0].feasible == dfolds[19].feasible


def hand_parts(**kw):
    u, folds, location = hand_units()
    return sec.cluster_parts(token(), u, folds, [location[k] for k in u.scene], location, [1, 2], **kw)


def test_cluster_parts_of_the_hand_case():
    """Note 2 section 10 item 2 by location (1: scenes 0 and 1, 2: scene 2), counted by hand."""
    got = hand_parts()
    assert got["clusters"] == [1, 2] and set(got["parts"]) == set(RATIOS)
    want = {"smr": ([2, 1], [4, 2]), "smr_open_sea": ([1, 0], [2, 1]), "smr_coastal": ([1, 1], [2, 1]),
            "smr_all": ([2, 1], [4, 3]), "smr_all_open_sea": ([1, 0], [2, 1]), "smr_all_coastal": ([1, 1], [2, 2]),
            "kept_fraction": ([3, 2], [5, 3]), "kept_fraction_open_sea": ([2, 1], [3, 1]),
            "kept_fraction_coastal": ([1, 1], [2, 2]), "ship_weighted_miss": ([3, 1], [5, 3]),
            "windows_per_scene": ([3, 2], [2, 1])}
    for name, (num, den) in want.items():
        assert list(got["parts"][name][0]) == num and list(got["parts"][name][1]) == den, name


def test_cluster_parts_count_an_evaluation_scene_without_units():
    """Windows per scene: scene 3 has no unit but is an evaluation scene of location 2 (entry 33 (e))."""
    u, folds, location = hand_units()
    f = folds[1]
    folds[1] = calibrate.Fold(f.name, f.cal_scenes, (2, 3), f.thresholds, f.eval_idx, f.keep, f.ship_idx, f.missed)
    got = sec.cluster_parts(token(), u, folds, [location[k] for k in u.scene], {**location, 3: 2}, [1, 2])
    assert [list(x) for x in got["parts"]["windows_per_scene"]] == [[3, 2], [2, 2]]
    with pytest.raises(ValueError, match="cluster"):
        sec.cluster_parts(token(), u, folds, [location[k] for k in u.scene], location, [1, 2])


def test_cluster_parts_of_resampling_blocks():
    """Blocks (scene, block): scene 0 [0, 1] [2], scene 1 [3] [4], scene 2 [5, 6] [7]; the windows denominator is the
    constant 3 (the evaluation scenes)."""
    u, folds, _ = hand_units(block=(0, 0, 1, 0, 1, 0, 0, 1))
    of_unit, clusters, nb = sec._block_clusters(u, (0, 1, 2))
    assert clusters == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)] and nb == [2, 2, 2]
    assert of_unit == [(0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 0), (2, 1)]
    got = sec.cluster_parts(token(), u, folds, of_unit, None, clusters)["parts"]
    assert list(got["kept_fraction"][0]) == [1, 1, 0, 1, 2, 0] and list(got["kept_fraction"][1]) == [2, 1, 1, 1, 2, 1]
    assert list(got["windows_per_scene"][0]) == [1, 1, 0, 1, 2, 0] and got["windows_per_scene"][1] == 3
    assert list(got["smr"][0]) == [1, 0, 1, 0, 0, 1] and list(got["smr"][1]) == [2, 0, 1, 1, 1, 1]
    assert sec._block_clusters(u, (2, 0))[1] == [(2, 0), (2, 1), (0, 0), (0, 1)]


def test_cluster_parts_refuse_a_unit_without_cluster_and_ask_for_the_token():
    u, folds, location = hand_units()
    with pytest.raises(ValueError, match="cluster"):
        sec.cluster_parts(token(), u, folds, [location[k] for k in u.scene], location, [1])
    ub, fb, _ = hand_units(block=(0, 0, 1, 0, 1, 0, 0, 1))
    of_unit, clusters, _ = sec._block_clusters(ub, (0, 1, 2))
    with pytest.raises(ValueError, match="cluster"):
        sec.cluster_parts(token(), ub, fb, of_unit, None, clusters[:-1])
    with pytest.raises(xguard.GuardRefused):
        sec.cluster_parts(None, u, folds, [location[k] for k in u.scene], location, [1, 2])


@pytest.mark.parametrize("name", ["smr", "kept", "n_scenes"])
def test_cluster_parts_that_miss_the_pooled_numbers_raise(monkeypatch, name):
    """Identity mutant: a reference (evaluate.summarise of the folds) that differs from the sums of the parts."""
    real = evaluate.summarise

    def shifted(*args, **kw):
        out = real(*args, **kw)
        return {**out, "smr": out["smr"] + 1e-9} if name == "smr" else {**out, "kept": out["kept"] + 1} \
            if name == "kept" else out

    monkeypatch.setattr(evaluate, "summarise", shifted)
    u, folds, location = hand_units()
    if name == "n_scenes":
        f = folds[1]
        folds[1] = calibrate.Fold(f.name, f.cal_scenes, (2, 2), f.thresholds, f.eval_idx, f.keep, f.ship_idx, f.missed)
    with pytest.raises((sec.IdentityMismatch, ValueError)):
        sec.cluster_parts(token(), u, folds, [location[k] for k in u.scene], location, [1, 2])


def test_the_d_b_parts_by_location_over_the_feasible_folds():
    """S30 [D33 8]: the (d-b) parts of W20u (group-wise, 0.05; coastal infeasible in 19 of 20 folds) by location: a
    coastal unit is counted only in the scenes of the feasible fold, every evaluation scene in the windows; the pooled
    ratios are evaluate.summarise of the evaluated units (the identity inside cluster_parts)."""
    j = world("W20u")
    th = as_file(designs("W20u")[0])
    units, folds = xp2table.entry_folds(token(), j, ("d_b", "CFAR", "groupwise", .05, "crc"), th)
    scenes = [k for f in folds for k in f.fold.eval_scenes]
    locs = sorted({j.location[k] for k in scenes})
    got = sec.cluster_parts(token(), units, folds, [j.location[int(k)] for k in units.scene],
                            {k: j.location[k] for k in scenes}, locs)["parts"]
    coastal = {j.location[k] for k in folds[19].fold.eval_scenes}
    den = got["kept_fraction_coastal"][1]
    assert all((den[i] > 0) == (loc in coastal) for i, loc in enumerate(locs)) and den.sum() > 0
    assert got["kept_fraction_open_sea"][1].sum() == 6 * len(scenes)
    assert got["windows_per_scene"][1].tolist() == [sum(j.location[k] == loc for k in scenes) for loc in locs]
    ci = sec.location_cluster(token(), got, B=50)
    assert ci["kept_fraction"]["n_locations"] == len(locs) > 1 and ci["kept_fraction"]["no_interval"] is None


def test_location_cluster_of_the_hand_case():
    """Every ratio on the same location draws (seed 20261129): plain sums over the drawn locations."""
    parts = hand_parts()["parts"]
    got = sec.location_cluster(token(), parts, B=500)
    draws = np.random.default_rng(20261129).integers(0, 2, size=(500, 2))
    for name, (num, den) in parts.items():
        num, den = np.asarray(num, float), np.asarray(den, float)
        sd = den[draws].sum(1)
        want = np.where(sd > 0, num[draws].sum(1) / np.where(sd > 0, sd, 1), np.nan)
        same(got[name]["replicates"], want)
        assert got[name]["point"] == pytest.approx(num.sum() / den.sum(), abs=1e-15)
        assert (got[name]["n_locations"], got[name]["B"], got[name]["no_interval"]) == (2, 500, None)
        ok = want[~np.isnan(want)]
        assert got[name]["ci"] == pytest.approx(list(np.percentile(ok, Q)), abs=1e-15)
        assert got[name]["n_undefined"] == int(np.isnan(want).sum())
    assert got["smr"]["ci"] == [.5, .5]  # both locations have the SMR 0.5 (note 2 section 10)


def test_location_cluster_windows_of_zero_width_and_one_location():
    """kept 2 of 2 scenes and 1 of 1: every replicate is 1, a defined interval of width 0; one location: no interval;
    a block-cluster windows denominator (an int) is refused."""
    got = sec.location_cluster(token(), {"windows_per_scene": (np.array([2., 1.]), np.array([2, 1]))}, B=50)
    assert got["windows_per_scene"]["ci"] == [1.0, 1.0] and got["windows_per_scene"]["no_interval"] is None
    one = sec.location_cluster(token(), {"smr": (np.array([1.]), np.array([4]))}, B=50)["smr"]
    assert (one["point"], one["ci"], one["no_interval"], one["n_locations"], one["replicates"]) == (
        .25, None, "one location", 1, None)
    with pytest.raises(ValueError, match="denominator"):
        sec.location_cluster(token(), {"windows_per_scene": (np.array([2., 1.]), 3)}, B=50)


def block_parts(nb=(2, 2, 2)):
    """Parts of 6 blocks (or fewer): num 1..6, den 2..7, windows num 0..5 over the constant 3."""
    n = sum(nb)
    return {"smr": (np.arange(1., n + 1), np.arange(2, n + 2)), "windows_per_scene": (np.arange(float(n)), 3)}


def test_fixed_block_bootstrap_sums_the_drawn_blocks():
    nb = [2, 3, 1]
    draws, offsets = plain_draws(nb, 300)
    parts = block_parts(nb)
    got = sec.fixed_block_bootstrap(token(), parts, draws, offsets)
    g = draws + np.repeat(offsets[:-1], nb)[None, :]
    num, den = parts["smr"]
    same(got["smr"]["replicates"], num[g].sum(1) / den[g].sum(1))
    same(got["windows_per_scene"]["replicates"], parts["windows_per_scene"][0][g].sum(1) / 3)
    assert got["smr"]["point"] == pytest.approx(21 / 27, abs=1e-15) and got["windows_per_scene"]["point"] == 5.0
    assert (got["smr"]["n_blocks"], got["smr"]["max_scene_blocks"], got["smr"]["no_interval"]) == (6, 3, None)
    rep = got["smr"]["replicates"]
    assert got["smr"]["ci"] == pytest.approx(list(np.percentile(rep, Q)), abs=1e-15)


def test_fixed_block_bootstrap_with_one_block_per_scene_has_no_interval():
    """Two scenes of one block each: every replicate is the point (blocks are drawn within scenes)."""
    draws, offsets = plain_draws([1, 1], 40)
    got = sec.fixed_block_bootstrap(token(), block_parts([1, 1]), draws, offsets)["smr"]
    assert (got["point"], got["ci"], got["no_interval"], got["max_scene_blocks"], got["n_blocks"]) == (
        3 / 5, None, "one block", 1, 2)


def test_fixed_block_bootstrap_refuses_draws_of_other_scenes(monkeypatch):
    draws, offsets = plain_draws([2, 2, 2], 10)
    with pytest.raises(ValueError):
        sec.fixed_block_bootstrap(token(), block_parts([2, 2, 2]), draws[:, :5], offsets)
    with pytest.raises(ValueError):
        sec.fixed_block_bootstrap(token(), block_parts([2, 2]), draws, offsets)
    monkeypatch.setattr(xstats, "identity_draws", lambda nb: (np.zeros((1, sum(nb)), int),
                                                              np.concatenate([[0], np.cumsum(nb)])))
    with pytest.raises(sec.IdentityMismatch):
        sec.fixed_block_bootstrap(token(), block_parts([2, 2, 2]), draws, offsets)


def test_draw_columns_take_the_blocks_of_the_listed_scenes():
    draws, offsets = plain_draws([2, 3, 1], 4)
    sub, off = sec._draw_columns(draws, offsets, [2, 0])
    assert off.tolist() == [0, 1, 3] and (sub == np.concatenate([draws[:, 5:6], draws[:, 0:2]], axis=1)).all()


def test_keep_fixed_fn_reads_the_drawn_block():
    blocks = [[np.array([0, 1]), np.array([2])], [np.array([3]), np.array([4, 5])]]
    keep = np.array([True, False, True, False, True, True])
    fn = sec._keep_fixed_fn(blocks, keep, np.array([[1, 0, 0, 1], [0, 0, 1, 0]]), np.array([0, 2, 4]))
    assert fn(0, 0, 0).tolist() == [True] and fn(0, 0, 1).tolist() == [True, False]
    assert fn(0, 1, 1).tolist() == [True, True] and fn(1, 1, 0).tolist() == [True, True]
    assert fn(1, 1, 1).tolist() == [False]


LOC_R = {0: 1, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}
BLOCKS_R = [[0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 1], [0, 0, 0, 1, 1, 1], [0, 1, 0, 1]]


def recal_units(fractional=False, seed=11, ships=None):
    """6 scenes at 4 locations (scenes 0 and 1, location 1, have one block each), two groups, an AK unit (9, scene 2)
    and a unit of score -inf (14, scene 3). fractional: each ship has its own cell score, up to 0.5 below its unit's.
    ``ships``: other ship counts on the same units (another ship set)."""
    rng = np.random.default_rng(seed)
    scene = np.concatenate([[k] * len(b) for k, b in enumerate(BLOCKS_R)])
    n = scene.size
    score = np.round(rng.normal(0, 1, n), 2)
    score[9], score[14] = INF, -INF
    group, n_ships = rng.integers(0, 2, n), rng.integers(0, 3, n) if ships is None else ships
    if not fractional:
        return calibrate.Units(scene=scene, score=score, group=group, n_ships=n_ships, block=np.concatenate(BLOCKS_R))
    ship_unit = np.repeat(np.arange(n), n_ships)
    ship_score = score[ship_unit] - np.round(rng.uniform(0, .5, ship_unit.size), 2)
    return calibrate.Units(scene, score, group, n_ships, np.concatenate(BLOCKS_R), ship_unit, ship_score)


def slow_recal(u, ev, alpha, method, B=None, hb=False, groupwise=True, draws=None, location=LOC_R, groups=None):
    """Design (b') with recalibration written out: per replicate the drawn blocks; per held-out location
    calibrate.calibrate on the drawn units of the other locations (hb: atoms and ltt(binary=False) per group); every
    drawn unit of its scenes evaluated on its own with the ships of ``ev``; every scene of ``location`` counts 1 in the
    windows denominator, with or without units (a scene without units has no block). Returns ratios (B, K), (B, L, K),
    (B, S, K) and the thresholds (B, L, 2) and feasible flags (B, L, 2); with ``groups`` (lists of scenes) also the
    ratios (B, G, K) of each group's scene parts summed."""
    scenes = sorted(location)
    blocks = []
    for k in scenes:
        idx = [i for i in range(u.n) if u.scene[i] == k]
        blocks.append([[i for i in idx if u.block[i] == b] for b in sorted({int(u.block[i]) for i in idx})])
    nb = [len(b) for b in blocks]
    if draws is None:
        draws, offsets = plain_draws(nb, B)
    else:
        offsets = np.concatenate([[0], np.cumsum(nb)])
    locs = sorted(set(location.values()))
    pooled, per_loc, per_scene, ts, fs, per_group = [], [], [], [], [], []
    for row in draws:
        occ = [[i for d in row[offsets[s]:offsets[s + 1]] for i in blocks[s][d]] for s in range(len(scenes))]
        thr = {}
        for L in locs:
            cal = np.array([i for s, k in enumerate(scenes) if location[k] != L for i in occ[s]], int)
            if hb and method == "ltt":
                one = {g: calibrate.ltt(*calibrate.atoms(u, cal, g if groupwise else None), alpha, GRID,
                                        rule_v3.LTT_DELTA, binary=False) for g in (0, 1)}
                thr[L] = one if groupwise else {0: one[0], 1: one[0]}
            else:
                thr[L] = calibrate.calibrate(u, cal, alpha, GRID, groupwise, method)
        ts.append([[thr[L][g].t for g in (0, 1)] for L in locs])
        fs.append([[thr[L][g].feasible for g in (0, 1)] for L in locs])
        num, den = np.zeros((len(scenes), 11)), np.zeros((len(scenes), 11))
        for s, k in enumerate(scenes):
            den[s, 10] = 1
            for i in occ[s]:
                g, t = int(u.group[i]), thr[location[k]][int(u.group[i])].t
                keep = u.score[i] >= t
                ships = [q for q in range(ev.ship_unit.size) if ev.ship_unit[q] == i]
                m = sum(ev.ship_score[q] < t for q in ships)
                nsc = sum(ev.ship_score[q] != INF for q in ships)
                for col, on in ((0, True), (1 + g, True)):
                    if nsc:
                        num[s, col] += m / nsc
                        den[s, col] += 1
                for col in (3, 4 + g):
                    if ships:
                        num[s, col] += m / len(ships)
                        den[s, col] += 1
                for col in (6, 7 + g):
                    num[s, col] += keep
                    den[s, col] += 1
                num[s, 9] += m
                den[s, 9] += len(ships)
                num[s, 10] += keep
        lpos = [locs.index(location[k]) for k in scenes]
        ln, ld = np.zeros((len(locs), 11)), np.zeros((len(locs), 11))
        for s in range(len(scenes)):
            ln[lpos[s]] += num[s]
            ld[lpos[s]] += den[s]
        with np.errstate(invalid="ignore", divide="ignore"):
            pooled.append(np.where(den.sum(0) > 0, num.sum(0) / den.sum(0), np.nan))
            per_loc.append(np.where(ld > 0, ln / ld, np.nan))
            per_scene.append(np.where(den > 0, num / den, np.nan))
            gn = [sum(num[scenes.index(k)] for k in g) for g in groups or ()]
            gd = [sum(den[scenes.index(k)] for k in g) for g in groups or ()]
            per_group.append([np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan) for n, d in zip(gn, gd)])
    out = np.array(pooled), np.array(per_loc), np.array(per_scene), np.array(ts), np.array(fs)
    return out if groups is None else (*out, np.array(per_group))


def recal(u, alpha, method, B, ev=None, **kw):
    return sec.location_recalibrated_bootstrap(token(), u, u if ev is None else ev, LOC_R, sorted(LOC_R), alpha, GRID,
                                               kw.pop("groupwise", True), method, B, **kw)


@pytest.mark.parametrize("fractional, method, groupwise", [
    (False, "crc", True), (False, "ltt", True), (False, "crc", False), (True, "crc", True), (True, "ltt", True)])
def test_location_recalibrated_bootstrap_against_a_slow_second_version(fractional, method, groupwise):
    u = recal_units(fractional)
    assert u.binary is not fractional
    got = recal(u, .3, method, 60, groupwise=groupwise)
    pooled, per_loc, per_scene, ts, fs = slow_recal(u, u, .3, method, B=60, groupwise=groupwise)
    same(got["replicates"]["pooled"], pooled)
    same(got["replicates"]["per_location"], per_loc)
    same(got["replicates"]["per_scene"], per_scene)
    assert (got["feasible"]["open_sea"] == fs[:, :, 0]).all() and (got["feasible"]["coastal"] == fs[:, :, 1]).all()
    assert got["locations"] == [1, 2, 3, 4] and got["scenes"] == [0, 1, 2, 3, 4, 5]
    assert got["n_blocks"] == [1, 1, 3, 2, 2, 2] and (got["B"], got["seed"]) == (60, 20261129)
    for k, name in enumerate(RATIOS):
        iv = got["intervals"]["pooled"][name]
        ok = pooled[:, k][~np.isnan(pooled[:, k])]
        assert iv["n_undefined"] == 60 - ok.size and (iv["n_blocks"], iv["max_scene_blocks"]) == (11, 3)
        assert iv["ci"] == pytest.approx(list(np.percentile(ok, Q)), abs=1e-12) and iv["no_interval"] is None
    assert got["ltt_p_value"] == {"crc": None, "ltt": "hoeffding_bentkus" if fractional else "binomial"}[method]


@pytest.mark.parametrize("fractional, method", [(False, "crc"), (True, "ltt"), (False, "ltt")])
def test_location_recalibrated_bootstrap_groups_pool_their_scenes(fractional, method):
    """Item 8 per region under (b') (DEC34): ``groups`` adds, in the same replicates, the ratios pooled over each
    group's scenes, against the slow second version (its per-scene parts summed over the group); a group of every
    scene gives the pooled replicates and a group of one location's scenes that location's; the intervals and the
    identity values follow; without groups the result is key for key as before."""
    u = recal_units(fractional)
    groups = {"east": [5, 2], "west": [0, 1, 3], "all": list(range(6)), "three": [3, 4]}
    got = recal(u, .3, method, 60, groups=groups)
    *_, per_group = slow_recal(u, u, .3, method, B=60, groups=list(groups.values()))
    assert got["groups"] == list(groups) and got["replicates"]["per_group"].shape == (60, 4, len(RATIOS))
    same(got["replicates"]["per_group"], per_group)
    same(got["replicates"]["per_group"][:, 2], got["replicates"]["pooled"])
    same(got["replicates"]["per_group"][:, 3], got["replicates"]["per_location"][:, 2])  # location 3: scenes 3, 4
    plain = recal(u, .3, method, 60)
    assert set(plain) == set(got) - {"groups"}
    for part in ("replicates", "intervals", "identity"):
        assert set(plain[part]) == set(got[part]) - {"per_group"}, part
    same(plain["replicates"]["pooled"], got["replicates"]["pooled"])
    assert {k: v for k, v in got["intervals"].items() if k != "per_group"} == plain["intervals"]
    assert {k: v for k, v in got["identity"].items() if k != "per_group"} == plain["identity"]
    for k, name in enumerate(RATIOS):
        iv = got["intervals"]["per_group"]["east"][name]
        ok = per_group[:, 0, k][~np.isnan(per_group[:, 0, k])]
        assert iv["n_undefined"] == 60 - ok.size and (iv["n_blocks"], iv["max_scene_blocks"]) == (5, 3), name
        assert iv["ci"] == (pytest.approx(list(np.percentile(ok, Q)), abs=1e-12) if ok.size else None), name
        assert iv["no_interval"] is None, name
        assert got["identity"]["per_group"]["three"][name] == got["identity"]["per_location"][3][name], name
        assert got["identity"]["per_group"]["all"][name] == got["identity"]["pooled"][name], name
    assert [(got["intervals"]["per_group"][g]["smr"]["n_blocks"],  # check pa-2: the group's own largest scene
             got["intervals"]["per_group"][g]["smr"]["max_scene_blocks"]) for g in ("west", "three", "all")] == [
        (4, 2), (4, 2), (11, 3)]


def test_location_recalibrated_bootstrap_refuses_a_group_it_cannot_pool():
    """A group that is empty, holds a scene outside ``scenes`` or shares its name with another is refused."""
    u = recal_units()
    for groups in ({"x": []}, {"x": [0, 9]}, {1: [0], "1": [1]}):
        with pytest.raises(ValueError, match="non-empty subset"):
            recal(u, .3, "crc", 5, groups=groups)


def test_location_recalibrated_bootstrap_identity_is_design_b_prime():
    """The identity draws give the thresholds of xcalibrate.design_location_out on the same scenes and its pooled and
    per-fold numbers (evaluate.summarise_folds)."""
    for fractional in (False, True):
        u = recal_units(fractional)
        got = recal(u, .3, "crc", 5)["identity"]
        folds = xcalibrate.design_location_out(u, LOC_R, sorted(LOC_R), .3, GRID, True, "crc")
        s = evaluate.summarise_folds(u, folds)
        for f, L, row in zip(folds, [1, 2, 3, 4], s["folds"]):
            assert got["thresholds"][L] == [f.thresholds[0].t, f.thresholds[1].t]
            assert got["feasible"][L] == {"open_sea": f.thresholds[0].feasible, "coastal": f.thresholds[1].feasible}
            for name in RATIOS[:-1]:
                sec._identity(name, got["per_location"][L][name], row[name])
        for name in RATIOS[:-1]:
            sec._identity(name, got["pooled"][name], s["pooled"][name])
        assert got["pooled"]["windows_per_scene"] == s["pooled"]["kept"] / 6


@pytest.mark.parametrize("method", ["crc", "ltt"])
def test_b_prime_windows_count_an_evaluation_scene_without_units(method):
    """Entry 33 (e), sheet 5.1 and 8 (review RA-2): scene 6 at location 4 has no unit, so it adds no block and no
    calibration unit, but it is an evaluation scene: the windows per scene of the identity and of every replicate
    divide by 7 scenes (the slow loop extended to scene 6), not by the 6 scenes with drawn units (mutant); scene 6
    itself has windows 0 with the interval [0, 0]. Kept units at alpha 0.3: 21 (CRC) and 25 (LTT)."""
    u, loc7 = recal_units(), {**LOC_R, 6: 4}
    got = sec.location_recalibrated_bootstrap(token(), u, u, loc7, list(range(7)), .3, GRID, True, method, 60)
    pooled, per_loc, per_scene, _, _ = slow_recal(u, u, .3, method, B=60, location=loc7)
    w = RATIOS.index("windows_per_scene")
    same(got["replicates"]["pooled"][:, w], pooled[:, w])
    same(got["replicates"]["per_location"], per_loc)
    same(got["replicates"]["per_scene"], per_scene)
    assert got["n_blocks"] == [1, 1, 3, 2, 2, 2, 0] and got["scenes"] == list(range(7))
    kept = evaluate.summarise_folds(u, xcalibrate.design_location_out(u, loc7, list(range(7)), .3, GRID, True,
                                                                         method))["pooled"]["kept"]
    assert kept == {"crc": 21, "ltt": 25}[method]
    assert got["identity"]["pooled"]["windows_per_scene"] == pytest.approx(kept / 7, rel=1e-12)
    assert got["identity"]["per_scene"][6]["windows_per_scene"] == 0.0
    assert got["intervals"]["per_scene"][6]["windows_per_scene"]["ci"] == [0.0, 0.0]


def test_location_recalibrated_bootstrap_evaluates_another_ship_set():
    """Item 9: thresholds from cal_units, numbers from the ships of eval_units (same units, other ship counts)."""
    u = recal_units()
    ev = recal_units(ships=np.random.default_rng(5).integers(0, 4, u.n))
    got = recal(u, .3, "crc", 40, ev=ev)
    pooled, per_loc, per_scene, _, _ = slow_recal(u, ev, .3, "crc", B=40)
    same(got["replicates"]["pooled"], pooled)
    same(got["replicates"]["per_scene"], per_scene)
    assert got["identity"]["thresholds"] == recal(u, .3, "crc", 5)["identity"]["thresholds"]
    with pytest.raises(ValueError, match="same units"):
        recal(u, .3, "crc", 5, ev=recal_units(seed=12))
    with pytest.raises(ValueError, match="method"):
        recal(recal_units(True), .3, "hb", 5)
    with pytest.raises(ValueError, match="grid"):
        sec.location_recalibrated_bootstrap(token(), u, u, LOC_R, sorted(LOC_R), .3, GRID[1:], True, "ltt", B=5)
    with pytest.raises(xguard.GuardRefused):
        sec.location_recalibrated_bootstrap(None, u, u, LOC_R, sorted(LOC_R), .3, GRID, True, "crc", B=5)


def test_a_scene_of_one_block_keeps_its_recalibrated_interval():
    """Scenes 0 and 1 (location 1) have one block each: their thresholds come from the drawn blocks of the other
    locations, so under (b') their interval is not null and has width (sheet section 5.1)."""
    got = recal(recal_units(), .3, "crc", 200)["intervals"]
    for iv in (got["per_scene"][0]["kept_fraction"], got["per_location"][1]["kept_fraction"]):
        assert iv["no_interval"] is None and iv["ci"][0] < iv["ci"][1] and iv["max_scene_blocks"] == 1
    assert (got["per_location"][1]["kept_fraction"]["n_blocks"], got["per_scene"][2]["smr"]["n_blocks"]) == (2, 3)


@pytest.mark.parametrize("groupwise", [True, False])
def test_ltt_hb_uses_hoeffding_bentkus_in_the_point_and_every_replicate(groupwise):
    """Exploratory 2 (DEC33 item 12; sheet S21): ltt_hb=True takes calibrate.atoms + calibrate.ltt(binary=False) for
    every LTT threshold, also when every ship lies in its unit's top cell (binary units: the closed form would take the
    exact binomial p-value)."""
    u = recal_units()
    assert u.binary
    got = recal(u, .3, "ltt", 40, ltt_hb=True, groupwise=groupwise)
    pooled, _, _, ts, fs = slow_recal(u, u, .3, "ltt", B=40, hb=True, groupwise=groupwise)
    same(got["replicates"]["pooled"], pooled)
    assert (got["feasible"]["coastal"] == fs[:, :, 1]).all()
    ident = slow_recal(u, u, .3, "ltt", hb=True, groupwise=groupwise,
                       draws=xstats.identity_draws([1, 1, 3, 2, 2, 2])[0])[3][0]
    assert [got["identity"]["thresholds"][L] for L in (1, 2, 3, 4)] == ident.tolist()
    binom = slow_recal(u, u, .3, "ltt", B=40, groupwise=groupwise)[3]
    assert (binom != ts).any()  # the hand world tells the two p-values apart
    assert got["ltt_p_value"] == "hoeffding_bentkus"
    crc = recal(u, .3, "crc", 10, ltt_hb=True)
    assert crc["ltt_p_value"] is None and crc["identity"] == recal(u, .3, "crc", 10)["identity"]


def test_the_top_cell_hand_case_of_ltt_hb():
    """Location 2 calibrates on the 30 units of scene 0 (one group, one ship each in the unit's top cell, so the units
    are binary): misses at t = 0.6 are 5 (0.1 to 0.5) and at 0.5 four. Binomial p: P(Bin(30, 0.3) <= 5) = 0.0766 and
    <= 6: 0.1595, so the exact form stops after 0.6; Hoeffding-Bentkus at 5: min(Hoeffding, e x 0.0766 = 0.2082) > 0.1,
    at 4: e x P(Bin(30, 0.3) <= 4) = e x 0.0302 = 0.0820, so it stops after 0.5."""
    from scipy import stats as sps
    assert sps.binom.cdf(5, 30, .3) == pytest.approx(.07659, abs=1e-5) and sps.binom.cdf(6, 30, .3) > .1
    assert math.e * sps.binom.cdf(4, 30, .3) == pytest.approx(.08197, abs=1e-5)
    assert math.e * sps.binom.cdf(5, 30, .3) == pytest.approx(.20821, abs=1e-5)
    score = np.array([.1, .2, .3, .4, .5, .6, *np.round(np.linspace(.8, 2.5, 24), 2), *[.05] * 4])
    scene = np.array([0] * 30 + [1] * 4)
    u = calibrate.Units(scene=scene, score=score, group=np.zeros(34, int), n_ships=np.ones(34, int),
                        block=np.zeros(34, int))
    assert u.binary

    def t_of(hb):
        return sec.location_recalibrated_bootstrap(token(), u, u, {0: 1, 1: 2}, [0, 1], .3, GRID, True, "ltt", 3,
                                                   ltt_hb=hb)["identity"]["thresholds"][2][0]

    assert t_of(True) == .5 and t_of(False) == .6


def hand_matcher(names, ids, labels, rows):
    """A PointBlockMatcher of the named detections of note 2 section 10 item 4 (in the first units of ``ids``, one
    each) and label rows."""
    xy = np.array([DETS4[n][0] for n in names], float).reshape(-1, 2)
    conf = np.array([DETS4[n][1] for n in names], np.float32)
    return xstats.PointBlockMatcher(np.asarray(ids), xy, conf, np.asarray(ids)[:len(names)],
                                    np.asarray(labels, float).reshape(-1, 2), np.zeros(len(rows), np.int8),
                                    np.asarray(rows), xdetect.scene_match)


def fixed(blocks, keep):
    return lambda d, o: sec._keep_fixed_fn(blocks, np.asarray(keep, bool), d, o)


KEEP9 = [True, False, True, True, True, False]  # row 9 of the hand case: d1, d3, d4, d5


def test_detection_bootstrap_of_the_hand_case():
    """Note 2 section 10 item 4 on one block: row 2 FP per scene 2.0 at 0.70 and 0.60, AP 0.75; row 9 1.0, AP 0.6875,
    AP kept 11 / 12. At 0.80 row 2 needs its 4th true positive (d6, two false positives above it) and row 9 never
    reaches it (+inf); a level None (r* null) has NaN and no count."""
    m = hand_matcher(list(DETS4), range(6), LAB_XY, range(4))
    blocks = [[np.arange(6)]]
    got = sec.detection_bootstrap(token(), {"2": [[m]], "9": [[m]]},
                                  {("2", None): fixed(blocks, [True] * 6), ("9", .05): fixed(blocks, KEEP9)},
                                  np.zeros((1, 1), int), np.array([0, 1]), (.7, .6, .8, None), 1)
    two, nine = got["runs"]["2", None], got["runs"]["9", .05]
    same(two["fp"], [[2.0, 2.0, 2.0, math.nan]])
    same(nine["fp"], [[1.0, 1.0, INF, math.nan]])
    assert two["ap"][0] == pytest.approx(.75, abs=1e-12) and nine["ap"][0] == pytest.approx(.6875, abs=1e-12)
    assert nine["ap_kept"][0] == pytest.approx(11 / 12, abs=1e-12) and two["ap_kept"][0] == 1.0
    assert nine["n_unreached"] == [0, 0, 1, None] and two["n_unreached"] == [0, 0, 0, None]
    assert nine["point_blocks"]["fp"] == [1.0, 1.0, INF, None] and nine["point_blocks"]["ap"] == pytest.approx(.6875)
    assert got["objects"].tolist() == [4] and got["levels"] == [.7, .6, .8, None] and got["B"] == 1


def three_blocks():
    """Scene 0: block A (d1 on the label at (100, 100), d2 false), block B (d3 on (300, 100), d4 false, the label at
    (500, 100) missed); scene 1: one block C (d5, d6 on its two labels). Units 0 to 5 in that order."""
    a = hand_matcher(["d1", "d2"], [0, 1], [[100, 100]], [0])
    b = hand_matcher(["d3", "d4"], [2, 3], [[300, 100], [500, 100]], [1, 2])
    c = hand_matcher(["d5", "d6"], [4, 5], [[500, 100], [700, 100]], [0, 1])
    return [[a, b], [c]], [[np.array([0, 1]), np.array([2, 3])], [np.array([4, 5])]]


def plain_detection(matchers, blocks, keep, draws, offsets, levels, n_scenes):
    fp, ap, objects = [], [], []
    for row in draws:
        parts = [matchers[s][d].match(np.asarray(keep)[blocks[s][d]]) for s in range(len(matchers))
                 for d in row[offsets[s]:offsets[s + 1]]]
        conf, tp, n = evaluate.pool_matches(parts)
        objects.append(n)
        at = [evaluate.fp_at_recall(conf, tp, n, n_scenes, r) if r is not None else None for r in levels]
        fp.append([math.nan if a is None else a["fp_per_scene"] if a["reached"] else INF for a in at])
        ap.append(evaluate.ap_voc(conf, tp, n))
    return np.array(fp), np.array(ap), objects


def test_detection_bootstrap_against_plain_loops():
    matchers, blocks = three_blocks()
    draws, offsets = plain_draws([2, 1], 200)
    runs = {("2", None): fixed(blocks, [True] * 6), ("9", .05): fixed(blocks, KEEP9)}
    got = sec.detection_bootstrap(token(), {"2": matchers, "9": matchers}, runs, draws, offsets, (.6, .7, None), 2)
    for run, keep in ((("2", None), [True] * 6), (("9", .05), KEEP9)):
        fp, ap, objects = plain_detection(matchers, blocks, keep, draws, offsets, (.6, .7, None), 2)
        same(got["runs"][run]["fp"], fp)
        same(got["runs"][run]["ap"], ap)
        assert got["runs"][run]["n_unreached"] == [int(np.isposinf(fp[:, 0]).sum()), int(np.isposinf(fp[:, 1]).sum()),
                                                  None]
        assert got["objects"].tolist() == objects
        one = plain_detection(matchers, blocks, keep, np.array([[0, 1, 0]]), offsets, (.6, .7), 2)
        assert got["runs"][run]["point_blocks"]["fp"] == [*[None if math.isnan(x) else x for x in one[0][0]], None]
    assert np.isposinf(got["runs"]["9", .05]["fp"]).any()  # some replicates do not reach a level: +inf, kept
    apart = sec.detection_bootstrap(token(), {"2": matchers, "9": matchers}, runs, np.array([[0, 0, 0], [1, 1, 0]]),
                                    offsets, (.6, .7), 2)  # no replicate is the identity draw (blocks 0, 1, 0)
    for run, keep in ((("2", None), [True] * 6), (("9", .05), KEEP9)):
        fp, ap, _ = plain_detection(matchers, blocks, keep, np.array([[0, 1, 0]]), offsets, (.6, .7), 2)
        assert apart["runs"][run]["point_blocks"]["fp"] == fp[0].tolist() and apart["objects_identity"] == 5
        assert apart["runs"][run]["point_blocks"]["ap"] == pytest.approx(ap[0], abs=1e-15)


def test_the_rule_is_asked_for_every_number_of_objects_of_a_replicate(monkeypatch):
    """DEC30 item 1: xp2table._need_as_the_rule(r, n) for every defined level and every number of objects of the
    replicates and of the identity draws (5 objects), before any replicate; one that refuses ends the bootstrap."""
    matchers, blocks = three_blocks()
    draws, offsets = plain_draws([2, 1], 200)
    runs = {("2", None): fixed(blocks, [True] * 6)}
    seen = []
    monkeypatch.setattr(xp2table, "_need_as_the_rule", lambda r, n: seen.append((r, n)))
    got = sec.detection_bootstrap(token(), {"2": matchers}, runs, draws, offsets, (.6, None, .7), 2)
    objects = set(got["objects"].tolist())
    assert {4, 6} <= objects and set(seen) == {(r, n) for r in (.6, .7) for n in objects | {5}}
    seen.clear()
    got = sec.detection_bootstrap(token(), {"2": matchers}, runs, np.array([[0, 0, 0], [1, 1, 0]]), offsets, (.6,), 2)
    assert set(got["objects"].tolist()) == {4, 6} and set(seen) == {(.6, 4), (.6, 5), (.6, 6)}

    def refuse(r, n):
        if n == 6:
            raise ValueError("another number of true positives")

    monkeypatch.setattr(xp2table, "_need_as_the_rule", refuse)
    with pytest.raises(ValueError, match="true positives"):
        sec.detection_bootstrap(token(), {"2": matchers}, runs, draws, offsets, (.6, .7), 2)


def test_detection_bootstrap_refuses_rows_with_other_objects():
    matchers, blocks = three_blocks()
    other = [[matchers[0][0], matchers[0][1]], [hand_matcher(["d5"], [4, 5], [[500, 100]], [0])]]
    draws, offsets = plain_draws([2, 1], 5)
    with pytest.raises(ValueError, match="objects"):
        sec.detection_bootstrap(token(), {"2": matchers, "1": other},
                                {("2", None): fixed(blocks, [True] * 6), ("1", None): fixed(blocks, [True] * 6)},
                                draws, offsets, (.6,), 2)


def test_the_paired_difference_of_row_9_and_row_2():
    """DEC33 item 10 (QC11): +inf where row 9 misses and row 2 reaches, -inf the other way, 0 where both miss (counted),
    NaN undefined; the point +inf / -inf / null as H5 (xp2table.py:418-422)."""
    got = sec._paired_difference(1.0, 2.0, np.array([1, INF, 2, INF, math.nan, 3]), np.array([.5, 1, INF, INF, 1, 1]))
    assert (got["delta"], got["n_plus_inf"], got["n_minus_inf"], got["both_unreached"], got["n_undefined"]) == (
        -1.0, 1, 1, 1, 1)
    assert got["ci"] == [-INF, INF]
    got = sec._paired_difference(2.5, 0.0, np.array([1., 2, 3, 4]), np.zeros(4))
    assert got["delta"] == 2.5 and got["ci"] == pytest.approx(list(np.percentile([1, 2, 3, 4], Q)), abs=1e-15)
    assert sec._paired_difference(None, 1.0, np.ones(3), np.ones(3))["delta"] == INF
    assert sec._paired_difference(1.0, None, np.ones(3), np.ones(3))["delta"] == -INF
    one_way = sec._paired_difference(3.0, 1.0, np.array([INF, INF, 1., 2.]), np.array([1., 2., 1., 1.]))
    assert (one_way["n_plus_inf"], one_way["n_minus_inf"], one_way["both_unreached"]) == (2, 0, 0)
    assert one_way["ci"][1] == INF and 0 <= one_way["ci"][0] < 1
    both = sec._paired_difference(None, None, np.array([INF, 1.]), np.array([INF, 2.]))
    assert (both["delta"], both["ci"], both["both_unreached"]) == (None, None, 1)


KAPPA_A, KAPPA_B = np.array([1, 1, 0, 0, 0, 1], bool), np.array([1, 0, 0, 0, 1, 1], bool)
KAPPA_BLOCKS = [[np.array([0, 1]), np.array([2])], [np.array([3]), np.array([4, 5])]]


def test_kappa_bootstrap_resamples_blocks_within_scenes():
    """Note 2 section 10 item 5: kappa A vs B = 1/3. Every replicate is the kappa of the drawn blocks of each scene."""
    draws, offsets = plain_draws([2, 2], 300)
    got = sec.kappa_bootstrap(token(), KAPPA_A, KAPPA_B, KAPPA_BLOCKS, draws, offsets)
    want = []
    for row in draws:
        idx = [i for s in range(2) for d in row[offsets[s]:offsets[s + 1]] for i in KAPPA_BLOCKS[s][d]]
        want.append(plain_kappa(KAPPA_A[idx].tolist(), KAPPA_B[idx].tolist()))
    same(got["replicates"], want)
    assert got["kappa"] == pytest.approx(1 / 3, abs=1e-15) and got["n_undefined"] == int(np.isnan(want).sum())
    assert (got["B"], got["n_blocks"], got["max_scene_blocks"], got["no_interval"]) == (300, 4, 2, None)
    ok = np.array(want)[~np.isnan(want)]
    assert got["ci"] == pytest.approx(list(np.percentile(ok, Q)), abs=1e-15)


def test_kappa_bootstrap_with_given_draws():
    """Draws [1, 1 | 0, 0]: units 2, 2, 3, 3, all 0 in both: no kappa (NaN, counted); draws [0, 1 | 1, 0]: every unit
    once, the kappa itself."""
    got = sec.kappa_bootstrap(token(), KAPPA_A, KAPPA_B, KAPPA_BLOCKS, np.array([[1, 1, 0, 0], [0, 1, 1, 0]]),
                              np.array([0, 2, 4]))
    assert np.isnan(got["replicates"][0]) and got["replicates"][1] == got["kappa"] and got["n_undefined"] == 1


def test_kappa_bootstrap_identity_and_one_block():
    """Blocks that leave out unit 5 miss the kappa (identity mutant); one block per scene gives no interval."""
    draws, offsets = plain_draws([2, 2], 10)
    with pytest.raises(sec.IdentityMismatch):
        sec.kappa_bootstrap(token(), KAPPA_A, KAPPA_B, [KAPPA_BLOCKS[0], [np.array([3]), np.array([4])]], draws,
                            offsets)
    one = [[np.array([0, 1, 2])], [np.array([3, 4, 5])]]
    draws, offsets = plain_draws([1, 1], 10)
    got = sec.kappa_bootstrap(token(), KAPPA_A, KAPPA_B, one, draws, offsets)
    assert (got["ci"], got["no_interval"], got["max_scene_blocks"]) == (None, "one block", 1)
    assert got["kappa"] == pytest.approx(1 / 3, abs=1e-15)
    with pytest.raises(xguard.GuardRefused):
        sec.kappa_bootstrap(None, KAPPA_A, KAPPA_B, one, draws, offsets)


def f1_inputs():
    """Scene A: rows (100, 100) vessel and (300, 100) vessel missing, the prediction (100, 101); a contour vertex 50 px
    from it. Scene B: row (500, 500) no vessel, predictions (500, 500) and (900, 900); no contour. Distances 1 km."""
    rc = lambda *p: np.array(p, float).reshape(-1, 2)  # noqa: E731
    return dict(pred_rc=[rc((100, 101)), rc((500, 500), (900, 900))],
                gt_rc=[rc((100, 100), (300, 100)), rc((500, 500))],
                low_rc=[rc(), rc()], gt_distance_km=[np.array([1., 1.]), np.array([1.])],
                contours_rc=[rc((100, 151)), rc()], gt_is_vessel=[np.array([1, -1]), np.array([0])],
                gt_file_row=[np.array([0, 1]), np.array([2])], low_file_row=[np.array([], int), np.array([], int)])


F1_SCENES = [{"f1_d": [1, 0, 1], "f1_s": [1, 0, 1], "vessel": [1, 2]}, {"f1_d": [1, 1, 0], "f1_s": [0, 0, 0],
                                                                         "vessel": [0, 0]}]


def test_the_official_counts_per_scene():
    """F1_D: A tp 1, fn 1; B tp 1, fp 1. F1_S: A counts (the prediction is 50 px from a vertex, both rows within 2 km),
    B has no shore prediction. Vessel rows: A 2 (one missing counts), one hit; B none."""
    got = sec._f1_scene_counts(**f1_inputs())
    assert [{k: list(v) for k, v in x.items()} for x in got] == F1_SCENES


def test_the_official_counts_per_scene_must_give_the_pooled_vessel_recall(monkeypatch):
    """Identity mutant: a per-scene vessel recall (one scene) that is off makes the sum miss the pooled one."""
    real = xdetect.vessel_recall
    monkeypatch.setattr(xdetect, "vessel_recall",
                        lambda pred, *a, **kw: real(pred, *a, **kw) + (.25 if len(pred) == 1 else 0))
    with pytest.raises(sec.IdentityMismatch):
        sec._f1_scene_counts(**f1_inputs())


@pytest.mark.parametrize("fn, count", [("official_f1", "tp"), ("official_f1", "fn"), ("official_f1_shore", "fp")])
def test_the_official_counts_per_scene_must_give_the_pooled_counts(monkeypatch, fn, count):
    """Identity mutant: a pooled count one off of the sum of the per-scene counts raises."""
    real = getattr(xdetect, fn)

    def off(*a, **kw):
        out = dict(real(*a, **kw))
        out[count] += 1
        return out

    monkeypatch.setattr(xdetect, fn, off)
    with pytest.raises(sec.IdentityMismatch, match=count):
        sec._f1_scene_counts(**f1_inputs())


def plain_prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def test_f1_bootstrap_draws_locations():
    per_scene = {3: F1_SCENES[0], 8: F1_SCENES[1]}
    got = sec.f1_bootstrap(token(), per_scene, {3: 7, 8: 9}, B=300)
    assert got["identity"] == {"f1_d": {"tp": 2, "fp": 1, "fn": 1}, "f1_s": {"tp": 1, "fp": 0, "fn": 1},
                               "vessel": {"hits": 1, "rows": 2}}
    assert got["f1_d"]["point"] == pytest.approx(2 / 3) and got["f1_s"]["point"] == pytest.approx(2 / 3)
    assert got["vessel_recall"]["point"] == .5 and (got["n_locations"], got["B"]) == (2, 300)
    draws = np.random.default_rng(20261129).integers(0, 2, size=(300, 2))
    counts = [F1_SCENES[0], F1_SCENES[1]]
    for name in ("f1_d", "f1_s"):
        want = [plain_prf(*[sum(counts[d][name][k] for d in row) for k in range(3)]) for row in draws]
        same(got[name]["replicates"], want)
    hits = [sum(counts[d]["vessel"][0] for d in row) for row in draws]
    rows = [sum(counts[d]["vessel"][1] for d in row) for row in draws]
    same(got["vessel_recall"]["replicates"], [h / r if r else math.nan for h, r in zip(hits, rows)])
    assert got["vessel_recall"]["n_undefined"] == rows.count(0) > 0
    one = sec.f1_bootstrap(token(), per_scene, {3: 7, 8: 7}, B=300)
    assert (one["f1_d"]["ci"], one["f1_d"]["no_interval"], one["n_locations"]) == (None, "one location", 1)


def test_the_frontier_of_the_hand_case():
    """Scores .9 .2 .5 .1 .8 .3 inf .05; the scorable ship-bearing units 0, 1, 3, 4, 5, 7 (unit 2 has no ship, 6 is
    AK and always kept): the kept fraction and the SMR change at -inf, .1, .2, .25, .4, .6, 1.0 of the grid."""
    u, _, _ = hand_units()
    grid = np.array([-INF, 0, .1, .2, .25, .3, .4, .5, .6, 1.0])
    got = sec.frontier(token(), u, grid, None)
    assert got["threshold"].tolist() == [-INF, .1, .2, .25, .4, .6, 1.0]
    assert got["kept_fraction"].tolist() == [1, 7 / 8, 6 / 8, 5 / 8, 4 / 8, 3 / 8, 1 / 8]
    same(got["smr"], [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 4 / 6, 1])
    assert not got["extra"].any() and (got["n_units"], got["n_scorable_ship_bearing"]) == (8, 6)
    extra = sec.frontier(token(), u, grid, None, extra_thresholds=(.3,))
    assert extra["threshold"].tolist() == [-INF, .1, .2, .25, .3, .4, .6, 1.0]
    assert extra["extra"].tolist() == [False] * 4 + [True] + [False] * 3 and extra["kept_fraction"][4] == 5 / 8
    open_sea = sec.frontier(token(), u, grid, calibrate.OPEN)
    assert open_sea["threshold"].tolist() == [-INF, .2, .4, .6, 1.0]
    assert open_sea["kept_fraction"].tolist() == [1, .75, .5, .25, 0]
    same(open_sea["smr"], [0, 1 / 3, 2 / 3, 2 / 3, 1])


def frontier_at(fr, t):
    """The frontier's value at a threshold: the last change point at or below t."""
    i = max(k for k, x in enumerate(fr["threshold"]) if x <= t and not fr["extra"][k])
    return fr["kept_fraction"][i], fr["smr"][i]


def test_the_frontier_is_evaluate_summarise_at_single_thresholds():
    """Sheet section 5.2 (critic S, check ks-16): on the T units of W20, the S-CFAR curve at the three nominal
    thresholds (row 7 is the one of 1e-6) and the curve of each group at the threshold of row 9b (design (a)) are the
    numbers of evaluate.summarise at that threshold."""
    j = world("W20")
    t = j.scene_sets["T"]
    units = xp2calib._units(j, "CFAR", t)
    idx = np.flatnonzero(np.isin(units.scene, t))
    nominal = [rule_v3.nominal_threshold(p) for p in rule_v3.NOMINAL_PFAS]
    fr = sec.frontier(token(), units, xp2calib._grid("CFAR"), None, extra_thresholds=nominal)
    for x in nominal:
        k = fr["threshold"].tolist().index(x)
        assert fr["extra"][k]
        s = evaluate.summarise(units, idx, calibrate.keep_units(units, idx, given(x)),
                               *calibrate.ship_missed(units, idx, given(x)))
        assert fr["kept_fraction"][k] == pytest.approx(s["kept_fraction"], abs=1e-15)
        assert fr["smr"][k] == pytest.approx(s["smr"], abs=1e-15)
    th = as_file(designs("W20")[0])
    nine_b_units, (fold,) = xp2table.entry_folds(token(), j, ("a", "CFAR", "groupwise", .05, "crc"), th)
    p = evaluate.summarise_folds(nine_b_units, [fold])["pooled"]
    for g, name in ((calibrate.OPEN, "open_sea"), (calibrate.COASTAL, "coastal")):
        kept, smr = frontier_at(sec.frontier(token(), units, xp2calib._grid("CFAR"), g), fold.thresholds[g].t)
        assert kept == pytest.approx(p[f"kept_fraction_{name}"], abs=1e-15)
        assert smr == pytest.approx(p[f"smr_{name}"], abs=1e-15)


def test_the_engines_name_no_test_decision_and_take_the_token_first():
    """Rule section 11 (critic S): no field or string of the engines is named reject, rejected or significant; every
    public function asks for the token in its first statement (sheet section 5)."""
    source = inspect.getsource(sec)
    engines = source[source.index("engines (Builder E; sheet section 5.1)"):source.index("# ----- items of builder S1")]
    for word in ("reject", "significant"):
        assert word not in engines.lower()
    assert all(ord(c) < 128 for c in source)
    tree = ast.parse(source)
    public = [f for f in tree.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")]
    assert len(public) == 20
    for f in public:
        doc = isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant)
        first = f.body[1] if doc else f.body[0]
        assert f.args.args[0].arg == "token" and "require_token" in ast.unparse(first), f.name


def test_the_module_opens_no_file_and_names_no_label_file_path_or_t_scene():
    """S32 of design note 4 (sheet section 8; added at the join): the module opens, writes, moves and deletes nothing,
    starts no program, reads no clock and names no label file, path or scene ID; below its docstring no text says
    reject or significant (rule section 11; critic S)."""
    source = inspect.getsource(sec)
    tree = ast.parse(source)
    banned = {"open", "read_text", "read_bytes", "write_text", "write_bytes", "load_npz", "load", "save", "unlink",
              "rmtree", "remove", "rename", "replace", "subprocess", "system", "Popen", "utc_now", "perf_counter",
              "time", "monotonic", "sleep", "datetime", "Path", "os", "environ", "getloadavg", "write_once",
              "append_event", "print"}
    assert not banned & base.named_in(tree)
    for text in ("/Users/", "://", *rule_v3.LABEL_FILES.values()):
        assert text not in source, text
    assert not re.search(r"\b[0-9a-f]{16}[a-z]\b", source)  # the form of an xView3 scene ID (scripts/x_lists.py)
    doc = '"""' + ast.get_docstring(tree, clean=False) + '"""'
    assert source.startswith(doc)
    body = source[len(doc):].lower()
    assert "reject" not in body and "significant" not in body


# ----- tests of builder S1

# ------------------------------------------------------------------ builder S1: items 1, 2, 3, 8 to 13, exploratory 1
# Hand numbers of W20 (tests/test_xp2calib.py header): every T scene is its own location (7 to 20), every scene holds
# 2 x 6 units in two resampling blocks. S-CFAR group-wise CRC at 0.05: design (b) keeps every ship of T and misses the
# ships of the locations 1 and 2 in both groups (thresholds 102/103 and 2/3; 4 of 120 ship-bearing units); (b') misses
# the two ships of location 9 (t02; thresholds 109/110 and 9/10), 2 of the 80 ship-bearing units of T; the AK cell of
# t05 holds a ship (81 with it). Kept units of T: t00 and t01 8 each, t02 8 under (b') and 10 under (a) and (b), the
# others 10; D under (b): d0, d1 8, d2 to d5 10, d6, d7 6 (204 of D and T).

S1_B = 200  # the engines' B in these tests; the items never pass B, so the files carry rule_v3.BOOTSTRAP_B
B05, L05 = ("b", "CFAR", "groupwise", .05, "crc"), ("b", "CFAR", "groupwise", .05, "ltt")
P02, P05 = ("b_prime", "CFAR", "groupwise", .02, "crc"), ("b_prime", "CFAR", "groupwise", .05, "crc")
A05, VV05 = ("a", "CFAR", "groupwise", .05, "crc"), ("b", "CFAR_VV", "groupwise", .05, "crc")
O05 = ("b_prime", "SEA_O", "groupwise", .05, "crc")
DA05, DB05 = ("d_a", "CFAR", "groupwise", .05, "crc"), ("d_b", "CFAR", "groupwise", .05, "crc")
S1_GATE = {"combinations": [{"screen": "CFAR", "form": "groupwise", "alpha": .05, "method": "crc", "check": {},
                             "splits": {"smr": [.1, None, .2, .3, .4], "kept_fraction": [.5, .5],
                                        "smr_coastal": [None]}}]}
S1_HAND = types.SimpleNamespace(location={0: 1, 1: 1, 2: 2, 3: 2}, scene_sets={"T": (0, 1, 2)},
                                table=types.SimpleNamespace(scenes=("s0", "s1", "s2")))
S1_WORDS = re.compile(r"reject|significant")


@pytest.fixture
def s1_fast(monkeypatch):
    """Every engine that an item calls at B 200 (the items take the default B of the engines)."""
    for name in ("location_cluster", "location_recalibrated_bootstrap", "f1_bootstrap"):
        monkeypatch.setattr(sec, name, functools.partial(getattr(sec, name), B=S1_B))
    draws = xstats.block_draws_ragged
    monkeypatch.setattr(xstats, "block_draws_ragged", lambda n, B=S1_B, seed=rule_v3.BOOTSTRAP_SEED: draws(n, B, seed))


def s1_spy(monkeypatch, *names):
    """[(engine name, positional arguments)] of every call of the named engines."""
    calls = []
    for name in names:
        def spy(*a, _real=getattr(sec, name), _name=name, **k):
            calls.append((_name, a))
            return _real(*a, **k)
        monkeypatch.setattr(sec, name, spy)
    return calls


@lru_cache(maxsize=None)
def s1_files(kind="W20"):
    """(Joined, thresholds.json, designs.json, table1_rows.json) of a 2 x 6 world, the files as read back."""
    j = world(kind)
    th, de = (as_file(x) for x in designs(kind))
    return j, th, de, as_file(xp2table.row_metrics(token(), j, th))


def s1_key(e):
    return tuple(e[k] for k in ("design", "screen", "form", "alpha", "method"))


def s1_pick(content, *keys):
    """thresholds.json or designs.json with the entries of ``keys`` alone."""
    return {**content, "entries": [e for e in content["entries"] if s1_key(e) in keys]}


def s1_ci(x):
    """(point, interval or None, why none) of an interval as written."""
    return x["point"], x["ci"], x["no_interval"]


def test_s1_every_item_asks_for_the_token():
    for name in ("run_designs", "run_locations", "run_ak", "run_losses", "run_g1", "run_f1", "run_regions", "run_far"):
        n = len(inspect.signature(getattr(sec, name)).parameters) - 1
        with pytest.raises(xguard.GuardRefused):
            getattr(sec, name)(None, *[None] * n)


def test_s1_designs_reads_every_point_and_takes_the_engine_of_its_design(s1_fast, monkeypatch):
    """S01, S02, S05, S20, S25, S27, S28, S31: the point of every entry read from designs.json, its interval by its
    design (QC5): (b) location-cluster over the 20 locations, (a) fixed block over the 28 blocks of T and over the
    revisited (t00, t01) and new T scenes, (b') recalibrated over T (row 4o over T without the C-X3 scene)."""
    j, th, de, rows = s1_files()
    keys = (B05, L05, P02, P05, A05, VV05, O05)
    calls = s1_spy(monkeypatch, "cluster_parts", "location_recalibrated_bootstrap")
    got = as_file(sec.run_designs(token(), j, s1_pick(th, *keys), s1_pick(de, *keys), S1_GATE, rows))
    assert not S1_WORDS.search(json.dumps(got))
    assert (got["B"], got["seed"], got["row_4o_ltt"]) == (10_000, 20261129, "not computed (s4)")
    assert got["rows"] == {"4": ["b_prime", "SEA", "groupwise"], "4o": ["b_prime", "SEA_O", "groupwise"],
                           "5": ["b_prime", "CLS800", "groupwise"], "5b": ["b_prime", "CLS400", "groupwise"],
                           "6": ["b_prime", "DET2", "groupwise"], "6b": ["b_prime", "DET4", "groupwise"],
                           "8": ["b_prime", "CFAR", "marginal"], "9": ["b_prime", "CFAR", "groupwise"],
                           "9b": ["a", "CFAR", "groupwise"], "10": ["b_prime", "ORACLE", "groupwise"]}
    by = {s1_key(e): e for e in got["entries"]}
    assert list(by) == [s1_key(e) for e in th["entries"] if s1_key(e) in keys]
    for k, e in by.items():
        assert e["point"] == [x for x in de["entries"] if s1_key(x) == k][0]["pooled"], k
        assert set(e["ci"]) == set(sec.RATIOS)
        assert e["cal_pool"] == ("T_4o" if k == O05 else {"a": "D", "b": "D_T", "b_prime": "T"}[k[0]])

        assert e["label"] == ("exploratory 1" if k == VV05 else "secondary")
    assert {k: tuple(by[k]["folds_infeasible"].values()) for k in (B05, P02, P05, A05)} == {
        B05: (0, 0), P02: (14, 14), P05: (0, 0), A05: (0, 0)}
    w = {k: by[k]["ci"]["windows_per_scene"]["point"] for k in (B05, L05, P02, P05, A05)}
    assert w == {B05: pytest.approx(204 / 22), L05: pytest.approx(206 / 22), P02: 12, P05: pytest.approx(134 / 14),
                 A05: pytest.approx(136 / 14)}
    assert by[B05]["ci"]["smr_open_sea"]["point"] == pytest.approx(2 / 60)
    assert by[B05]["ci"]["smr_open_sea"]["n_locations"] == 20 and by[B05]["ci"]["smr_open_sea"]["ci"] is not None
    assert by[P05]["ci"]["smr"]["point"] == pytest.approx(2 / 80) and by[P05]["ci"]["smr"]["n_blocks"] == 28
    a = by[A05]
    assert [(a[x]["n_scenes"], a[x]["point"]["windows_per_scene"], a[x]["point"]["smr"])
            for x in ("revisited", "new")] == [(2, 8, 0), (12, 10, 0)]
    assert "revisited" not in by[B05] and "revisited" not in by[P05]
    parts = [(c[4] is None, list(c[5])) for n, c in calls if n == "cluster_parts"]  # (blocks, clusters)
    assert [x for blocks, x in parts if not blocks] == [list(range(1, 21))] * 6
    assert [len(x) for blocks, x in parts if blocks] == [28, 4, 24, 28, 28, 28]
    t, t4o = list(j.scene_sets["T"]), list(j.scene_sets["T_4o"])
    assert [(list(c[4]), c[5], c[7], c[8]) for n, c in calls if n == "location_recalibrated_bootstrap"] == [
        (t, .02, True, "crc"), (t, .05, True, "crc"), (t4o, .05, True, "crc")]
    nominal = {(x["design"], x["pfa"]): x for x in got["nominal"]}
    assert list(nominal) == [(d, p) for d in ("b", "b_prime") for p in rule_v3.NOMINAL_PFAS]
    for x in rows["nominal"]:
        assert nominal[x["design"], x["pfa"]]["point"] == x["pooled"]
        assert nominal[x["design"], x["pfa"]]["ci"]["windows_per_scene"]["point"] == pytest.approx(
            x["windows_per_scene"])
    (c,) = got["design_c"]
    assert (c["screen"], c["form"], c["alpha"], c["method"]) == ("CFAR", "groupwise", .05, "crc")


def test_s1_designs_takes_every_entry_of_w20(monkeypatch):
    """S02: all 246 entries (every design of rule s6 for every screen it lists, design (d) CRC only) go through with
    their own engine (B 20 here); 72 carry "exploratory 1" (3 screens, (b) and (b'), CRC and LTT, 2 forms, 3 alphas)."""
    for name in ("location_cluster", "location_recalibrated_bootstrap"):
        monkeypatch.setattr(sec, name, functools.partial(getattr(sec, name), B=20))
    draws = xstats.block_draws_ragged
    monkeypatch.setattr(xstats, "block_draws_ragged", lambda n, B=20, seed=rule_v3.BOOTSTRAP_SEED: draws(n, B, seed))
    j, th, de, rows = s1_files()
    got = sec.run_designs(token(), j, th, de, S1_GATE, rows)
    assert len(got["entries"]) == 246 and [s1_key(e) for e in got["entries"]] == [s1_key(e) for e in th["entries"]]
    assert sum(e["label"] == "exploratory 1" for e in got["entries"]) == 72
    assert {e["design"] for e in got["entries"] if "folds_feasible" in e} == {"d_a", "d_b"}
    assert all(set(e["ci"]) == set(sec.RATIOS) for e in got["entries"])
    assert sum("revisited" in e for e in got["entries"]) == 48 + 6  # (a): 4 screens x 2 methods x 2 forms x 3; (d-a): 6


def test_s1_design_c_is_the_spread_of_the_defined_split_values():
    """QC5: the 2.5th and 97.5th percentiles of the defined values (numpy's linear rule, by hand: .1 + .075 x .1 and
    .3 + .925 x .1), never called a confidence interval."""
    (c,) = sec._designs_c(S1_GATE)
    assert c["columns"]["smr"]["spread_2p5_97p5"] == [pytest.approx(.1075), pytest.approx(.3925)]
    assert c["columns"]["smr"]["n_defined"] == 4
    assert c["columns"]["kept_fraction"] == {"spread_2p5_97p5": [.5, .5], "n_defined": 2}
    assert c["columns"]["smr_coastal"] == {"spread_2p5_97p5": None, "n_defined": 0}
    assert "ci" not in json.dumps(c)


def test_s1_design_d_reads_the_feasible_folds_alone(s1_fast):
    """S30, critic R: W20u (d-b) group-wise 0.05 has its coastal threshold in the fold of location 20 alone, so every
    coastal and every all-unit number comes from that fold: one location, no interval; open sea from 20 locations.
    (d-a) has no feasible fold: every number null, never a keep-all number."""
    j, th, de, rows = s1_files("W20u")
    got = sec.run_designs(token(), j, s1_pick(th, DA05, DB05), s1_pick(de, DA05, DB05), S1_GATE, rows)
    da, db = got["entries"]
    s = [x for x in de["entries"] if s1_key(x) == DB05][0]["summary"]
    assert db["point"] == s and db["folds_infeasible"] == {"open_sea": 0, "coastal": 19}
    assert db["folds_feasible"] == {"open_sea": "20 of 20", "coastal": "1 of 20", "all": "1 of 20"}
    for name in ("smr_coastal", "kept_fraction_coastal", "smr", "kept_fraction", "windows_per_scene"):
        assert (db["ci"][name]["ci"], db["ci"][name]["no_interval"], db["ci"][name]["n_locations"]) == \
            (None, "one location", 1), name
    assert db["ci"]["smr_coastal"]["point"] == s["groups"]["coastal"]["smr"]
    assert db["ci"]["kept_fraction"]["point"] == s["all"]["kept_fraction"]
    assert db["ci"]["smr_open_sea"]["n_locations"] == 20 and db["ci"]["smr_open_sea"]["ci"] is not None
    assert da["folds_feasible"] == {"open_sea": "0 of 1", "coastal": "0 of 1", "all": "0 of 1"}
    assert set(da["ci"]) == set(sec.RATIOS) and set(da["ci"].values()) == {None}
    assert [(da[x]["n_scenes"], set(da[x]["point"].values())) for x in ("revisited", "new")] == [
        (2, {None}), (12, {None})]
    assert da["revisited"]["folds_feasible"] == da["folds_feasible"]


def s1_plain_block_smr(u, scenes, t, group=None):
    """The SMR (over ``group``, None: both groups) at the fixed thresholds ``t`` {group: t} by a plain loop: row 0 with
    every resampling block of ``scenes`` once, then one row per replicate of plain_draws (B S1_B, blocks drawn within
    each scene); a unit counts if it holds a ship of finite score, its loss is its ships of score < t over those
    ships; NaN without such a unit."""
    blocks = []
    for k in scenes:
        idx = [i for i in range(u.n) if u.scene[i] == k]
        blocks.append([[i for i in idx if u.block[i] == b] for b in sorted({int(u.block[i]) for i in idx})])
    nb = [len(b) for b in blocks]
    draws, offsets = plain_draws(nb, S1_B)
    loss = {}
    for i in range(u.n):
        ships = [q for q in range(u.ship_unit.size) if u.ship_unit[q] == i and u.ship_score[q] != INF]
        if ships and (group is None or u.group[i] == group):
            loss[i] = sum(u.ship_score[q] < t[int(u.group[i])] for q in ships) / len(ships)
    out = []
    for row in [np.concatenate([np.arange(n) for n in nb]), *draws]:
        x = [loss[i] for s in range(len(scenes)) for d in row[offsets[s]:offsets[s + 1]] for i in blocks[s][d]
             if i in loss]
        out.append(sum(x) / len(x) if x else math.nan)
    return np.array(out), nb


@pytest.mark.parametrize("coastal_feasible", [True, False])
def test_s1_a_feasible_design_d_a_fold_is_fixed_block_over_t(s1_fast, coastal_feasible):
    """DEC33 item 8, sheet 5.1, note 4 S25 and S27 (review RB-2): the one (d-a) fold of W20 (group-wise, 0.10) made
    feasible by hand, open sea at 110 and coastal at 12 (or coastal infeasible). By hand over T: open sea misses j = 0
    of t02 (109) of 40 ship-bearing units, coastal j = 0 of t02 to t04 (9 to 11) of 40; kept 67 + 65 of 168. The
    intervals are fixed block over the 28 blocks of T (a plain loop here), not location-cluster (mutant); the revisited
    scenes (t00, t01: 16 of 24 kept, no miss) and the new ones (116 of 144 kept, 4 of 72 missed) are filled. With the
    coastal group infeasible the open-sea numbers stay and every number of all units or of the coastal group is null."""
    da10 = ("d_a", "CFAR", "groupwise", .1, "crc")
    j, th, de, rows = s1_files()
    th, de = (copy.deepcopy(s1_pick(x, da10)) for x in (th, de))
    f = th["entries"][0]["folds"][0]
    f["open_sea"] = {**f["open_sea"], "t": 110.0, "feasible": True}
    if coastal_feasible:
        f["coastal"] = {**f["coastal"], "t": 12.0, "feasible": True}
    units, folds = xp2table.entry_folds(token(), j, da10, th)
    de["entries"][0]["summary"] = as_file(xcalibrate.summarise_location_folds(units, folds, True))
    (got,) = as_file(sec.run_designs(token(), j, th, de, S1_GATE, rows))["entries"]
    t = list(j.scene_sets["T"])
    every = "1 of 1" if coastal_feasible else "0 of 1"
    assert got["folds_feasible"] == {"open_sea": "1 of 1", "coastal": every, "all": every}
    checks = [("smr_open_sea", 0, 1 / 40)] + ([("smr", None, 4 / 80)] if coastal_feasible else [])
    for name, group, point in checks:
        rep, nb = s1_plain_block_smr(units, t, {0: 110.0, 1: 12.0}, group)
        ok = rep[1:][~np.isnan(rep[1:])]
        c = got["ci"][name]
        assert rep[0] == point and c["point"] == pytest.approx(point, abs=1e-15) and nb == [2] * 14
        assert (c["n_blocks"], c["max_scene_blocks"], c["no_interval"], c["n_undefined"]) == (28, 2, None,
                                                                                              S1_B - ok.size)
        assert "n_locations" not in c and c["ci"] == pytest.approx(list(np.percentile(ok, Q)), abs=1e-12)
    rev, new = got["revisited"], got["new"]
    assert (rev["n_scenes"], new["n_scenes"]) == (2, 12)
    assert (rev["point"]["smr_open_sea"], rev["point"]["kept_fraction_open_sea"]) == (0, pytest.approx(8 / 12))
    assert (new["point"]["smr_open_sea"], new["point"]["kept_fraction_open_sea"]) == (pytest.approx(1 / 36),
                                                                                      pytest.approx(59 / 72))
    assert (rev["ci"]["smr_open_sea"]["n_blocks"], new["ci"]["smr_open_sea"]["n_blocks"]) == (4, 24)
    if coastal_feasible:
        assert (got["ci"]["smr_coastal"]["point"], got["ci"]["kept_fraction"]["point"]) == (
            pytest.approx(3 / 40), pytest.approx(132 / 168))
        assert (rev["point"]["smr"], rev["point"]["kept_fraction"], rev["point"]["windows_per_scene"]) == (
            0, pytest.approx(16 / 24), 8)
        assert (new["point"]["smr"], new["point"]["kept_fraction"], new["point"]["windows_per_scene"]) == (
            pytest.approx(4 / 72), pytest.approx(116 / 144), pytest.approx(116 / 12))
    else:
        for name in ("smr", "smr_coastal", "kept_fraction", "windows_per_scene"):
            assert got["ci"][name] is None and rev["point"][name] is None and new["point"][name] is None, name


def test_s1_windows_per_scene_count_every_evaluation_scene():
    """Entry 33 (e): kept units over every evaluation scene (4 here, one of them without a unit), not over the scenes
    with units (evaluate.summarise: 5 / 3); no scene: null."""
    pooled = {**dict.fromkeys(sec.RATIOS, .1), "kept": 5, "windows_per_scene": 5 / 3}
    assert sec._designs_points(pooled, 4)["windows_per_scene"] == 1.25
    assert sec._designs_points(pooled, 0)["windows_per_scene"] is None


@pytest.mark.parametrize("what", ["designs", "rows", "feasible", "threshold", "summary", "entries"])
def test_s1_designs_refuses_a_point_it_does_not_reproduce(s1_fast, what):
    """Identity (sheet 5.1): a point of designs.json or of table1_rows.json that the folds of thresholds.json do not
    give, or a (b') fold whose feasibility the recalibration does not give, stops the item; nothing names a scene."""
    j, th, de, rows = (copy.deepcopy(x) for x in s1_files())
    th, de = s1_pick(th, P05), s1_pick(de, P05)
    if what == "designs":
        de["entries"][0]["pooled"]["smr_coastal"] += 1e-9
    elif what == "rows":
        [x for x in rows["rows"] if (x["row"], x["alpha"]) == ("9", .05)][0]["windows_per_scene"] += 1e-9
    elif what == "feasible":
        th["entries"][0]["folds"][3]["coastal"]["feasible"] = False
    elif what == "threshold":  # location 9: 110 -> 110.001 keeps the same units
        th["entries"][0]["folds"][2]["open_sea"]["t"] += .001
    elif what == "summary":
        th, de = (s1_pick(x, DB05) for x in s1_files()[1:3])
        de = copy.deepcopy(de)
        de["entries"][0]["summary"]["groups"]["coastal"]["smr"] += 1e-9
    else:
        de = s1_pick(de, P02)
    with pytest.raises(ValueError if what == "entries" else sec.IdentityMismatch) as err:
        sec.run_designs(token(), j, th, de, S1_GATE, rows)
    assert not re.search(r"\b[dt]\d+\b", str(err.value))


def test_s1_locations_per_held_out_location_and_t_scene(s1_fast):
    """S03, QC6 (a): per held-out location and per T scene, (b) with fixed-block intervals within the location's or the
    scene's own blocks, (b') from the recalibrated replicates; the nominal runs per location."""
    j, th, de, rows = s1_files()
    got = as_file(sec.run_locations(token(), j, s1_pick(th, B05, P05), de, rows))
    assert not S1_WORDS.search(json.dumps(got))
    b, p = got["runs"]
    assert (s1_key(b), s1_key(p)) == (B05, P05)
    assert [x["location"] for x in b["per_location"]] == list(range(1, 21))
    assert [x["location"] for x in p["per_location"]] == list(range(7, 21))
    assert sorted(b["per_t_scene"]) == sorted(p["per_t_scene"]) == sorted(T)
    one, seven = b["per_location"][0], b["per_location"][6]
    assert (one["n_scenes"], one["kept"], one["windows_per_scene"], one["smr"], one["ship_weighted_miss"]) == \
        (1, 8, 8, pytest.approx(1 / 3), pytest.approx(1 / 3))
    assert (seven["n_scenes"], seven["kept"], seven["windows_per_scene"], seven["smr"]) == (2, 14, 7, 0)
    assert (seven["ci"]["smr"]["n_blocks"], seven["ci"]["smr"]["max_scene_blocks"]) == (4, 2)
    nine_b, nine_p = b["per_t_scene"]["t02"], p["per_t_scene"]["t02"]
    assert (nine_b["windows_per_scene"], nine_b["smr"]) == (10, 0)
    assert (b["per_t_scene"]["t00"]["windows_per_scene"], b["per_t_scene"]["t00"]["n_scenes"]) == (8, 1)
    # t00 shares location 7 with d6 (4 blocks): its own interval is drawn within its own 2 blocks (review RB-1)
    t00 = b["per_t_scene"]["t00"]["ci"]["smr"]
    assert (t00["n_blocks"], t00["max_scene_blocks"]) == (2, 2)
    assert (nine_p["windows_per_scene"], nine_p["kept_fraction"], nine_p["smr_open_sea"], nine_p["smr_coastal"]) == \
        (8, pytest.approx(8 / 12), pytest.approx(1 / 3), pytest.approx(1 / 3))
    assert nine_p["ci"]["smr"]["point"] == pytest.approx(1 / 3) and nine_p["ci"]["smr"]["n_blocks"] == 2
    assert p["per_location"][2]["ci"]["smr"]["point"] == pytest.approx(1 / 3)
    assert [(x["design"], x["pfa"], len(x["per_location"]), len(x["per_t_scene"])) for x in got["nominal"]] == [
        (d, f, n, 14) for d, n in (("b", 20), ("b_prime", 14)) for f in rule_v3.NOMINAL_PFAS]


def test_s1_locations_take_every_entry_of_b_and_b_prime(s1_fast):
    """DEC33 item 9, sheet 5.2 (review RB-3): every entry of designs (b) and (b'), CRC and LTT, exploratory 1 too, is
    a run of secondary_locations.json, in the order of thresholds.json; designs (a) and (d) are not."""
    j, th, de, rows = s1_files()
    pl05, pv05 = ("b_prime", "CFAR", "groupwise", .05, "ltt"), ("b_prime", "CFAR_VH", "marginal", .02, "crc")
    picked = s1_pick(th, B05, L05, VV05, P05, pl05, pv05, A05, DB05)
    got = sec.run_locations(token(), j, picked, de, rows)
    assert len(picked["entries"]) == 8
    assert [s1_key(r) for r in got["runs"]] == [s1_key(e) for e in picked["entries"] if e["design"] in ("b", "b_prime")]
    assert {s1_key(r) for r in got["runs"]} == {B05, L05, VV05, P05, pl05, pv05}


def test_s1_a_location_without_a_ship_bearing_unit_is_undefined(s1_fast):
    """S04: W20u has no coastal ship at location 20 (t13): its coastal SMR is null, never 0."""
    j, th, de, rows = s1_files("W20u")
    got = as_file(sec.run_locations(token(), j, s1_pick(th, B05), de, rows))
    twenty = got["runs"][0]["per_location"][19]
    assert twenty["location"] == 20 and twenty["smr_coastal"] is None
    assert (twenty["ci"]["smr_coastal"]["point"], twenty["ci"]["smr_coastal"]["ci"]) == (None, None)
    assert twenty["smr_open_sea"] == 0


def test_s1_the_hand_case_of_note_2_section_10(s1_fast):
    """Item 2 hand case (design/probes): per location SMR .5 and .5, open .5 and 0, coastal .5 and 1, kept .6 and 2/3,
    ship-weighted .6 and 1/3; per scene open 0, 1, 0 and coastal 1, 0, 1; location bootstrap of the SMR [.5, .5]. Every
    scene has one block: a fixed-threshold interval of a location of two scenes is "one block" (max 1 per scene)."""
    u, folds, _ = hand_units()
    got = sec._locations_tables(token(), S1_HAND, u, folds, None)
    assert [(x["location"], x["smr"], x["smr_open_sea"], x["smr_coastal"], x["kept_fraction"], x["ship_weighted_miss"])
            for x in got["per_location"]] == [(1, .5, .5, .5, .6, .6), (2, .5, 0, 1, pytest.approx(2 / 3),
                                                                        pytest.approx(1 / 3))]
    assert [got["per_t_scene"][s]["smr_open_sea"] for s in ("s0", "s1", "s2")] == [0, 1, 0]
    assert [got["per_t_scene"][s]["smr_coastal"] for s in ("s0", "s1", "s2")] == [1, 0, 1]
    ci = got["per_location"][0]["ci"]["smr"]
    assert (ci["ci"], ci["no_interval"], ci["n_blocks"], ci["max_scene_blocks"]) == (None, "one block", 2, 1)
    whole = sec._designs_by_location(token(), S1_HAND, u, folds)["smr"]
    assert (whole["point"], whole["ci"], whole["n_locations"]) == (.5, [.5, .5], 2)


def s1_pair(t_open, t_coastal):
    """Given thresholds of the two groups (as ``given``)."""
    return {calibrate.OPEN: given(t_open)[calibrate.OPEN], calibrate.COASTAL: given(t_coastal)[calibrate.COASTAL]}


def test_s1_a_t_scene_takes_its_own_recalibrated_interval(s1_fast):
    """Sheet 5.2, DEC33 item 9 (review RB-1): under (b') a T scene's interval comes from its own replicates, not from
    its location's. Hand case, every unit its own block (scene 0: 3 blocks, scene 1: 2, scene 2: 3), CRC at 0.5 on
    the SEA grid: location 1 (scenes 0 and 1) is calibrated on scene 2, open sea on copies of unit 5 (.3), coastal on
    copies of unit 7 (.05) (unit 6 is AK), so its thresholds stay at most .3 and .05 (no miss allowed among n >= 1
    copies; no copy: -inf). Units 0 (.9, open) and 1 (.2, coastal) never miss: scene 0 has the interval [0, 0] over
    its 3 blocks; unit 3 of scene 1 (.1, open) misses whenever unit 5 is drawn, so location 1 (5 blocks) has a wider
    interval."""
    u, _, location = hand_units(block=(0, 1, 2, 0, 1, 0, 1, 2))
    boot = sec.location_recalibrated_bootstrap(token(), u, u, location, [0, 1, 2], .5, xp2calib._grid("SEA"), True,
                                               "crc")
    th = boot["identity"]["thresholds"]
    folds = [xcalibrate._fold_from_thresholds(u, "holdout_01", (2,), (0, 1), s1_pair(*th[1])),
             xcalibrate._fold_from_thresholds(u, "holdout_02", (0, 1), (2,), s1_pair(*th[2]))]
    got = as_file(sec._locations_tables(token(), S1_HAND, u, folds, boot))
    s0, one = got["per_t_scene"]["s0"]["ci"]["smr"], got["per_location"][0]["ci"]["smr"]
    assert (s0["point"], s0["ci"], s0["no_interval"], s0["n_blocks"], s0["max_scene_blocks"]) == (0, [0, 0], None, 3, 3)
    assert got["per_location"][0]["location"] == 1 and (one["n_blocks"], one["max_scene_blocks"]) == (5, 3)
    assert one["ci"][1] > 0


def test_s1_a_one_block_t_scene_beside_a_two_block_scene_has_no_interval(s1_fast):
    """Sheet 5.1 and 5.2 (review RB-1): under (b) a T scene's fixed-threshold interval is drawn within its own blocks
    only, so scene 0 (one block) is null with "one block" although its location holds scene 1 with two blocks (units
    3 and 4); the location (3 blocks, at most 2 per scene) has an interval."""
    u, folds, _ = hand_units(block=(0, 0, 0, 0, 1, 0, 0, 0))
    got = as_file(sec._locations_tables(token(), S1_HAND, u, folds, None))
    s0, s1 = (got["per_t_scene"][s]["ci"]["smr"] for s in ("s0", "s1"))
    assert (s0["ci"], s0["no_interval"], s0["n_blocks"], s0["max_scene_blocks"]) == (None, "one block", 1, 1)
    assert (s1["no_interval"], s1["n_blocks"], s1["max_scene_blocks"]) == (None, 2, 2)
    one = got["per_location"][0]["ci"]["smr"]
    assert (one["no_interval"], one["n_blocks"], one["max_scene_blocks"]) == (None, 3, 2)


def test_s1_location_cluster_windows_divide_by_the_scenes_of_a_location(s1_fast):
    """Windows per scene (entry 33 (e)): kept units over every evaluation scene, a scene without a unit counted (scene 3
    of location 2 here: 5 kept over 4 scenes); equal windows in every scene of locations of unequal size give a
    zero-width interval (1 per scene in scenes 0, 1 and 2)."""
    u, _, _ = hand_units()
    folds = [xcalibrate._fold_from_thresholds(u, "holdout_01", (), (0, 1), given(.4)),
             xcalibrate._fold_from_thresholds(u, "holdout_02", (), (2, 3), given(.25))]
    assert sec._designs_by_location(token(), S1_HAND, u, folds)["windows_per_scene"]["point"] == 1.25
    folds = [xcalibrate._fold_from_thresholds(u, "holdout_01", (), (0, 1), given(.75)),
             xcalibrate._fold_from_thresholds(u, "holdout_02", (), (2,), given(.5))]
    w = sec._designs_by_location(token(), S1_HAND, u, folds)["windows_per_scene"]
    assert (w["point"], w["ci"], w["n_locations"]) == (1, [1, 1], 2)


def test_s1_a_one_block_location_keeps_its_recalibrated_interval(s1_fast):
    """DEC33 item 8: under (b') location 1 (two scenes of one block) is calibrated on the two blocks of scene 2, whose
    drawn copies of .3 (open sea) give the threshold .3 or none (-inf), so its open-sea SMR is 0 or .5."""
    u, _, location = hand_units(block=(0, 0, 0, 0, 0, 0, 1, 1))
    boot = sec.location_recalibrated_bootstrap(token(), u, u, location, [0, 1, 2], .5, xp2calib._grid("SEA"), True,
                                               "crc")
    ci = sec._designs_ci(boot["intervals"]["per_location"][1], points=boot["identity"]["per_location"][1])
    assert ci["smr_open_sea"]["ci"] == [0, .5] and ci["smr_open_sea"]["no_interval"] is None
    assert ci["smr_open_sea"]["max_scene_blocks"] == 1


def s1_counts(j):
    """The pass_b and t_item8_completion counts of W20 per scene: 12 units, the AK cell, no no-sea unit."""
    one = {"n_units": 12, "n_ak_units": 1, "n_no_sea_units": 0}
    return {s: dict(one) for s in D}, {s: dict(one) for s in T}


@lru_cache(maxsize=None)
def s1_e1(kind="W20"):
    return as_file(xp2calib.run_e1(token(), world(kind)))


def test_s1_ak_counts_and_the_smr_with_ak_units(monkeypatch, s1_fast):
    """S14, critic R: counts per group, scene, set and region (no interval); the SMR with AK units at loss 0 beside the
    primary SMR of every S-CFAR run, also per region (one region: the pooled numbers, with the intervals of
    test_s1_ak_per_region_intervals beside them); the counts read must be the unit table's."""
    j, th, de, rows = s1_files()
    item15_d, item15_t = {"item15": {"details": {"total": 0, "n_units": 96}}}, {"total": 0, "n_units": 168}
    got = as_file(sec.run_ak(token(), j, rows, s1_e1(), *s1_counts(j), item15_d, item15_t))
    assert not S1_WORDS.search(json.dumps(got))
    zero = {"n_no_sea": 0}
    assert got["counts"]["T"] == {"open_sea": {"n_units": 84, "n_ak": 0, **zero},
                                  "coastal": {"n_units": 84, "n_ak": 14, **zero}}
    assert got["counts"]["D"]["coastal"] == {"n_units": 48, "n_ak": 8, **zero}
    assert got["counts"]["per_region"] == {"Adriatic": {"open_sea": {"n_units": 132, "n_ak": 0, **zero},
                                                        "coastal": {"n_units": 132, "n_ak": 22, **zero}}}
    # over D and T together (note 2 section 6.6; review RB-4): 22 scenes, 6 units per group, the AK cell coastal
    assert got["counts"]["D_T"] == {"open_sea": {"n_units": 132, "n_ak": 0, **zero},
                                    "coastal": {"n_units": 132, "n_ak": 22, **zero}}
    assert got["counts"]["per_scene"]["t05"] == {"n_units": 12, "n_ak_units": 1, "n_no_sea_units": 0, "groups": {
        "open_sea": {"n_units": 6, "n_ak": 0, **zero}, "coastal": {"n_units": 6, "n_ak": 1, **zero}}}
    assert got["ship_bearing_no_sea"] == {"D": {"total": 0, "n_units": 96}, "T": item15_t}
    assert [(x["row"], x["alpha"]) for x in got["runs"]] == [("7", None)] + [
        (r, a) for r in ("8", "9", "9b") for a in rule_v3.ALPHAS]
    nine = [x for x in got["runs"] if (x["row"], x["alpha"]) == ("9", .05)][0]
    assert (nine["point"]["smr"], nine["point"]["smr_all"]) == (pytest.approx(2 / 80), pytest.approx(2 / 81))
    assert (nine["point"]["n_ship_bearing_all"], nine["point"]["n_ak_coastal"]) == (81, 14)
    assert list(nine["per_region"]) == ["Adriatic"]
    assert {k: v for k, v in nine["per_region"]["Adriatic"].items() if k != "ci"} == nine["point"]
    assert (got["e1"]["point"]["smr"], got["e1"]["point"]["smr_all"]) == (pytest.approx(4 / 120),
                                                                          pytest.approx(4 / 121))
    assert [(x["design"], x["pfa"]) for x in got["nominal"]] == [
        (d, p) for d in ("b", "b_prime") for p in rule_v3.NOMINAL_PFAS]
    for x in got["runs"] + got["nominal"] + [got["e1"]]:
        assert "ci" not in x
    d, t = s1_counts(j)
    d["d3"]["n_ak_units"] = 0
    with pytest.raises(sec.IdentityMismatch):
        sec.run_ak(token(), j, rows, s1_e1(), d, t, item15_d, item15_t)
    del t["t04"]
    with pytest.raises(ValueError, match="other scenes"):
        sec.run_ak(token(), j, rows, s1_e1(), *s1_counts(j)[:1], t, item15_d, item15_t)
    bad = copy.deepcopy(rows)
    [x for x in bad["rows"] if (x["row"], x["alpha"]) == ("8", .10)][0]["pooled"]["smr_all"] += 1e-9
    with pytest.raises(sec.IdentityMismatch):
        sec.run_ak(token(), j, bad, s1_e1(), *s1_counts(j), item15_d, item15_t)
    two = as_file(sec.run_ak(token(), s1_two_regions(), rows, s1_e1(), *s1_counts(j), item15_d, item15_t))
    assert two["counts"]["per_region"]["Ionian"]["coastal"] == {"n_units": 6, "n_ak": 1, **zero}
    for c in (got["counts"], two["counts"]):
        for g in ("open_sea", "coastal"):
            for f in ("n_units", "n_ak", "n_no_sea"):
                assert c["D_T"][g][f] == c["D"][g][f] + c["T"][g][f] == sum(r[g][f] for r in c["per_region"].values())
    assert [x["per_region"]["Ionian"]["n_ship_bearing"] for x in two["nominal"][:3]] == [2, 2, 2]  # d6: j = 0
    assert "Ionian" not in two["runs"][0]["per_region"]  # row 7 evaluates T alone


def test_s1_ak_per_region_intervals(s1_fast):
    """Recheck la-1 and DEC34 (DEC33 item 8, "one region"; s11.8 [A2] per region): per region, the six SMR ratios of
    item 8 carry intervals for every run, each point the region's number, with B and the region's locations; counts
    carry none. Rows 8 and 9 (design (b')): the replicates that calibrate again (QC5), known answers: in the
    one-region world the region's intervals are the pooled intervals of the same entry in secondary_designs.json, and
    a region of one T scene has that scene's interval in secondary_locations.json (both other routes to the same
    engine), and a region of 13 of the 14 T scenes does not get the pooled SMR interval (rows 8 and 9 at 0.05);
    n_locations counts locations, not scenes (a world where two T scenes share a location). Every other run:
    location-cluster over the
    region's locations, thresholds fixed; known answers: all six ratios of every such run (rows 7 and 9b, the nominal
    runs, E1) by a plain loop over the locations (evaluate.summarise_folds per location, s1_plain_cluster), E1 as the
    design (b) region numbers of item 12 (another route, xp2table.entry_folds); a region of one location: "one
    location"; the region of many locations keeps its intervals when it sorts after it."""
    j, th, de, rows = s1_files()
    item15_d, item15_t = {"item15": {"details": {"total": 0, "n_units": 96}}}, {"total": 0, "n_units": 168}

    def ak(world):
        return as_file(sec.run_ak(token(), world, rows, s1_e1(), *s1_counts(j), item15_d, item15_t))

    got = ak(j)
    ratios = tuple(f"{k}{g}" for k in ("smr", "smr_all") for g in ("", "_open_sea", "_coastal"))
    sizes = {f"{k}{g}": f"{n}{g}" for g in ("", "_open_sea", "_coastal")
             for k, n in (("smr", "n_ship_bearing"), ("smr_all", "n_ship_bearing_all"))}
    recal = {("8", a) for a in rule_v3.ALPHAS} | {("9", a) for a in rule_v3.ALPHAS}
    for x in got["runs"] + got["nominal"] + [got["e1"]]:
        b_prime = (x.get("row"), x.get("alpha")) in recal
        n_loc = 20 if x is got["e1"] or x.get("design") == "b" else 14  # design (b) over D and T, the rest over T
        assert x["per_region_method"] == sec._AK_REGION_METHODS[b_prime] and "ci" not in x
        for r, v in x["per_region"].items():
            assert sorted(v["ci"]) == sorted(ratios), (x.get("row"), r)
            for n in ratios:
                assert v["ci"][n]["point"] == pytest.approx(v[n], abs=1e-12) and v["ci"][n]["B"] == S1_B, n
                assert (v["ci"][n]["n_locations"], "n_blocks" in v["ci"][n]) == (n_loc, b_prime), (x.get("row"), n)
    # rows 8 and 9: one region = every T scene, so its intervals are the pooled ones of the entry (run_designs)
    keys = [("b_prime", "CFAR", form, a, "crc") for form in ("marginal", "groupwise") for a in rule_v3.ALPHAS]
    designs = as_file(sec.run_designs(token(), j, s1_pick(th, *keys), s1_pick(de, *keys), S1_GATE, rows))
    by = {s1_key(e): e for e in designs["entries"]}
    for x in (x for x in got["runs"] if (x["row"], x["alpha"]) in recal):
        form = "marginal" if x["row"] == "8" else "groupwise"
        pooled = by["b_prime", "CFAR", form, x["alpha"], "crc"]["ci"]
        for n in ratios:
            mine = {k: v for k, v in x["per_region"]["Adriatic"]["ci"][n].items() if k not in ("B", "n_locations")}
            assert mine == pooled[n], (x["row"], x["alpha"], n)
    # n_locations counts locations, not scenes: t00 and t01 at one location, so 14 T scenes at 13 (check na-4)
    shared = base.joined({s: base.scene_numbers("W20", s) for s in D + T},
                         location={**LOCATION, "t01": LOCATION["t00"]})
    for row in ("8", "9"):
        units, folds, entry = sec._ak_folds(token(), shared, row, .05)
        got8 = sec._ak_region_numbers(token(), shared, units, folds, entry)
        assert {x["n_locations"] for x in got8["Adriatic"]["ci"].values()} == {13}, row
    # every other run (rows 7 and 9b, the nominal runs, E1): all six ratios by a plain loop over the locations
    plain = [(x, sec._ak_folds(token(), j, x["row"], x["alpha"])) for x in got["runs"] if (x["row"], x["alpha"])
             not in recal] + [(x, (*xp2table.nominal_folds(token(), j, x["design"], x["pfa"]), None))
                              for x in got["nominal"]] + [(got["e1"], (*xp2calib._primary_folds(j, xp2calib.E1_RUN),
                                                                       None))]
    assert len(plain) == 11
    moved = set()
    for x, (units, folds, entry) in plain:
        assert entry is None
        scenes = [k for f in folds for k in f.eval_scenes]
        locations = sorted({j.location[k] for k in scenes})
        for n in ratios:
            num, den = [], []
            for loc in locations:
                p = evaluate.summarise_folds(units, sec._subset_folds(units, folds, [k for k in scenes
                                                                                  if j.location[k] == loc]))["pooled"]
                den.append(p[sizes[n]])
                num.append(p[n] * p[sizes[n]] if p[sizes[n]] else 0.0)
            ci = x["per_region"]["Adriatic"]["ci"][n]
            assert min(den) > 0 and ci["no_interval"] is None, n
            assert ci["ci"] == pytest.approx(s1_plain_cluster(num, den), abs=1e-12), (x.get("row"), x.get("pfa"), n)
            moved |= {n} if len(set(num)) > 1 and len(set(den)) > 1 else set()
    # parts whose numerators and denominators both differ over the locations: only the SMR over all ship-bearing
    # units, all and coastal. In W20 every SMR of rows 7 and 9b and of the (b') nominal runs is 0 at every location,
    # and in E1 and the (b) nominal runs the other four ratios have the same denominator at every location, so a
    # wrong pairing of their parts is not seen here (checks na-2, nb-3)
    assert moved == {"smr_all", "smr_all_coastal"}
    regions = as_file(sec.run_regions(token(), j, s1_pick(th, B05), de, rows, s1_record(j)))
    e1 = got["e1"]["per_region"]["Adriatic"]["ci"]
    for n in ratios:
        assert s1_ci(e1[n]) == s1_ci(regions["runs"][0]["per_region"]["Adriatic"]["ci"][n]), n
    # a region of one location (d6, D): "one location" under location-cluster
    two = ak(s1_two_regions())
    for n in ratios:
        assert s1_ci(two["nominal"][0]["per_region"]["Ionian"]["ci"][n])[1:] == (None, "one location"), n
    assert two["nominal"][0]["per_region"]["Adriatic"]["ci"]["smr"]["n_locations"] == 20
    # a region of one T scene (t00, location 7): under (b') its interval is the scene's (run_locations), not null
    t00 = ak(s1_two_regions("t00"))
    places = as_file(sec.run_locations(token(), s1_two_regions("t00"), s1_pick(th, P05), de, rows))
    nine = [x for x in t00["runs"] if (x["row"], x["alpha"]) == ("9", .05)][0]["per_region"]
    assert sorted(nine) == ["Adriatic", "Ionian"]
    for x in (x for x in t00["runs"] if (x["row"], x["alpha"]) in (("8", .05), ("9", .05))):  # check na-5
        form = "marginal" if x["row"] == "8" else "groupwise"
        assert (x["per_region"]["Adriatic"]["ci"]["smr"]["ci"] !=
                by["b_prime", "CFAR", form, .05, "crc"]["ci"]["smr"]["ci"]), x["row"]  # 13 of the 14 T scenes
    scene = places["runs"][0]["per_t_scene"]["t00"]["ci"]
    for n in ratios:
        mine = {k: v for k, v in nine["Ionian"]["ci"][n].items() if k not in ("B", "n_locations")}
        assert mine == scene[n] and mine["ci"] is not None and mine["no_interval"] is None, n
        assert nine["Ionian"]["ci"][n]["n_locations"] == 1 and nine["Adriatic"]["ci"][n]["n_locations"] == 13, n
    # the region of many locations keeps its intervals when it sorts after the region of one location (check mb-8)
    for scene_id, early in (("d6", "Achaean"), ("t00", "Achaean")):
        late, ref = ak(s1_two_regions(scene_id, early)), ak(s1_two_regions(scene_id))
        assert list(late["e1"]["per_region"])[0] == early
        for x, y in zip(late["runs"] + late["nominal"] + [late["e1"]], ref["runs"] + ref["nominal"] + [ref["e1"]]):
            assert x["per_region"]["Adriatic"] == y["per_region"]["Adriatic"], (x.get("row"), x.get("pfa"))
            assert all(x["per_region"]["Adriatic"]["ci"][n]["no_interval"] is None for n in ratios)



def test_s1_losses_of_every_run_and_of_e1(s1_fast, monkeypatch):
    """S15, critic R: losses (i) to (iii) of all 34 runs read, with intervals by design, and of E1 on its folds rebuilt
    from thresholds.json. Row 9 at 0.05: the objects add the 28 units of column 4 (score -5), all missed: 30 of 108;
    manual (ships j = 0, at the locations 9 to 20): 2 of 24. E1 manual: 4 of 40 (2 of 20 per group)."""
    monkeypatch.setattr(sec, "location_recalibrated_bootstrap",
                        functools.partial(sec.location_recalibrated_bootstrap.func, B=20))
    calls = s1_spy(monkeypatch, "location_recalibrated_bootstrap")
    j, th, de, rows = s1_files()
    got = as_file(sec.run_losses(token(), j, th, rows, s1_e1()))
    assert len(calls) == 27 * 3  # rows 4, 4o, 5, 5b, 6, 6b, 8, 9 and 10 at three alphas, three ship sets
    assert not S1_WORDS.search(json.dumps(got))
    assert [(x["row"], x["alpha"]) for x in got["runs"]] == list(xp2table.RUNS)
    nine = [x for x in got["runs"] if (x["row"], x["alpha"]) == ("9", .05)][0]
    assert nine["design"] == "b_prime" and nine["primary"]["smr"] == pytest.approx(2 / 80)
    assert nine["losses"]["object"]["smr"] == pytest.approx(30 / 108)
    assert nine["ci"]["object"]["smr"]["point"] == pytest.approx(30 / 108) and "n_blocks" in nine["ci"]["object"]["smr"]
    assert nine["ci"]["manual"]["smr"]["point"] == pytest.approx(2 / 24)
    assert [x["design"] for x in got["runs"] if x["alpha"] in (None, .05)] == [
        "all kept"] * 3 + ["b_prime"] * 6 + ["nominal", "b_prime", "b_prime", "a", "b_prime"]
    e1 = got["e1"]
    assert e1["losses"]["manual"]["smr"] == pytest.approx(4 / 40)
    assert e1["losses"]["object"]["smr"] == pytest.approx(48 / 164)
    assert e1["ci"]["manual"]["smr_open_sea"]["n_locations"] == 20
    bad = copy.deepcopy(s1_e1())
    bad["manual"]["groups"]["coastal"]["smr"] += 1e-9
    with pytest.raises(sec.IdentityMismatch):
        sec.run_losses(token(), j, th, rows, bad)
    bad = copy.deepcopy(rows)
    bad["rows"][0]["losses"]["object"]["smr"] += 1e-9
    with pytest.raises(sec.IdentityMismatch):
        sec.run_losses(token(), j, th, bad, s1_e1())


@pytest.mark.parametrize("item", ["locations", "regions", "losses", "ak"])
def test_s1_a_stored_run_that_its_folds_do_not_give_stops_the_item(s1_fast, item):
    """The folds rebuilt from thresholds.json must give the pooled numbers of designs.json (locations, regions) or of
    e1.json (losses, ak), else IdentityMismatch."""
    j, th, de, rows = (copy.deepcopy(x) for x in s1_files())
    [x for x in de["entries"] if s1_key(x) == B05][0]["pooled"]["smr_open_sea"] += 1e-9
    e1 = copy.deepcopy(s1_e1())
    e1["pooled"]["smr_coastal"] += 1e-9
    call = {"locations": lambda: sec.run_locations(token(), j, s1_pick(th, B05), de, rows),
            "regions": lambda: sec.run_regions(token(), j, s1_pick(th, B05), de, rows, s1_record(j)),
            "losses": lambda: sec.run_losses(token(), j, th, {**rows, "rows": []}, e1),
            "ak": lambda: sec.run_ak(token(), j, rows, e1, *s1_counts(j), {"item15": {"details": {}}}, {})}
    with pytest.raises(sec.IdentityMismatch):
        call[item]()


def s1_shifted(real, more_than=0):
    """An engine whose points lie 1e-9 above its own where it gets more than ``more_than`` clusters."""
    def shifted(*a, **k):
        out = real(*a, **k)
        if len(next(iter(a[1].values()))[0]) <= more_than:
            return out
        return {n: {**x, "point": None if x["point"] is None else x["point"] + 1e-9} for n, x in out.items()}
    return shifted


@pytest.mark.parametrize("item", ["regions", "locations", "locations_scene", "far", "far_report", "ak", "ak_recal",
                                  "ak_recal_threshold", "ak_recal_coastal", "ak_recal_feasible",
                                  "ak_recal_coastal_9", "ak_recal_feasible_9", "ak_recal_9", "ak_recal_threshold_9",
                                  "ak_recal_feasible_open", "ak_recal_feasible_open_9"])
def test_s1_an_engine_point_that_is_not_the_items_point_stops_the_item(s1_fast, monkeypatch, item):
    """Sheet 5.1: each item compares the point of its engine with its own reference (summarise on the same folds, the
    report's shares exactly) and raises IdentityMismatch before anything is written; item 8 per region (checks ma-3,
    DEC34) under location-cluster and, for rows 8 and 9, under the recalibrated groups: each check alone (checks qa-1,
    qa-2, qb-1: one ratio at a time in the last of two regions; a threshold or feasibility at the first or the last
    location, in one run only)."""
    item, row9 = item.removesuffix("_9"), item.endswith("_9")  # check oa-1: row 9 at 0.02, every fold at -inf
    j, th, de, rows = s1_files()
    ak = functools.partial(sec.run_ak, token(), j, rows, s1_e1(), *s1_counts(j),
                           {"item15": {"details": {"total": 0, "n_units": 96}}}, {"total": 0, "n_units": 168})
    match = {"ak": "item 8 per region", "ak_recal": "item 8 per region", "ak_recal_threshold": "item 8 threshold",
             "ak_recal_coastal": "item 8 threshold, coastal", "ak_recal_feasible": "item 8 feasible, coastal",
             "ak_recal_feasible_open": "item 8 feasible, open_sea"}.get(item)
    if item == "locations":
        monkeypatch.setattr(sec, "fixed_block_bootstrap", s1_shifted(sec.fixed_block_bootstrap, 2))  # locations 7, 8
        call = functools.partial(sec.run_locations, token(), j, s1_pick(th, B05), de, rows)
    elif item in ("locations_scene", "ak_recal", "ak_recal_threshold", "ak_recal_coastal", "ak_recal_feasible",
                  "ak_recal_feasible_open"):
        ratio = ["smr_all"]  # qa: the one ratio put wrong, in the last region only
        real_boot = sec.location_recalibrated_bootstrap  # (b'): the values of the identity draws

        def boot(*a, **k):
            out = real_boot(*a, **k)
            if item != "locations_scene" and (bool(a[7]), a[5]) != (row9, .02):  # row 8 or row 9 at 0.02 only
                return out
            if item in ("ak_recal_coastal", "ak_recal_feasible"):  # the coastal group of the last location (check na-3)
                last = list(out["identity"]["thresholds"])[-1]
                if item == "ak_recal_coastal":
                    t = out["identity"]["thresholds"][last]
                    t[1] = t[1] + 1e-9 if np.isfinite(t[1]) else 0.0
                else:
                    out["identity"]["feasible"][last]["coastal"] = not out["identity"]["feasible"][last]["coastal"]
                return out
            if item == "ak_recal_feasible_open":  # qa: the open-sea group of the first location
                first = list(out["identity"]["feasible"])[0]
                out["identity"]["feasible"][first]["open_sea"] = not out["identity"]["feasible"][first]["open_sea"]
                return out
            if item == "ak_recal_threshold":  # qa: the open-sea threshold of the first location only
                t = out["identity"]["thresholds"][list(out["identity"]["thresholds"])[0]]
                t[0] = t[0] + 1e-9 if np.isfinite(t[0]) else 0.0
                return out
            if item == "locations_scene":
                for v in out["identity"]["per_scene"].values():
                    v["smr_all"] += 1e-9
                return out
            v = out["identity"]["per_group"][list(out["identity"]["per_group"])[-1]]
            v[ratio[0]] = v[ratio[0]] + 1e-9 if v[ratio[0]] is not None else 0.0
            return out
        monkeypatch.setattr(sec, "location_recalibrated_bootstrap", boot)
        call = (functools.partial(sec.run_locations, token(), j, s1_pick(th, P05), de, rows) if
                item == "locations_scene" else ak)
        if item == "ak_recal":  # qa: a world of two regions (t00 alone in Ionian, which sorts last)
            two = s1_two_regions("t00")
            call = functools.partial(sec.run_ak, token(), two, rows, s1_e1(), *s1_counts(j),
                                     {"item15": {"details": {"total": 0, "n_units": 96}}},
                                     {"total": 0, "n_units": 168})
            for n in sec._AK_RATIOS:  # qa: one ratio at a time
                ratio[0] = n
                with pytest.raises(sec.IdentityMismatch, match=f"item 8 per region, {n}: "):
                    call()
            return
    elif item == "far_report":
        real = xmask.item13_report

        def report(*a, **k):
            out = real(*a, **k)
            out["groups"]["coastal"]["share_unavailable_of_T"] = 2 / 70
            return out
        monkeypatch.setattr(xmask, "item13_report", report)
        call = functools.partial(sec.run_far, token(), j, s1_item13(), {"e1": {}, "row_9_b_prime": {}})
    else:
        real_lc = sec.location_cluster
        monkeypatch.setattr(sec, "location_cluster", s1_shifted(real_lc))
        call = (functools.partial(sec.run_regions, token(), j, s1_pick(th, B05), de, rows, s1_record(j)) if
                item == "regions" else ak if item == "ak" else
                functools.partial(sec.run_far, token(), j, s1_item13(), {"e1": {}, "row_9_b_prime": {}}))
    with pytest.raises(sec.IdentityMismatch, match=match):
        call()
    if item == "ak":  # each ratio alone, in the last of two regions (t00 alone in Ionian: one location)
        for n in sec._AK_RATIOS:
            def one(*a, n=n, **k):
                out = real_lc(*a, **k)
                if len(next(iter(a[1].values()))[0]) == 1:
                    out[n] = {**out[n], "point": 0.0 if out[n]["point"] is None else out[n]["point"] + 1e-9}
                return out
            monkeypatch.setattr(sec, "location_cluster", one)
            with pytest.raises(sec.IdentityMismatch, match=f"item 8 per region, {n}: "):
                sec.run_ak(token(), s1_two_regions("t00"), rows, s1_e1(), *s1_counts(j),
                           {"item15": {"details": {"total": 0, "n_units": 96}}}, {"total": 0, "n_units": 168})


def test_s1_g1_is_copied_with_its_record_hash(monkeypatch):
    """S16: the content of the G1 record unchanged, its time, inputs and machine fields left out; a refusing stand-in
    for every D reader shows that nothing is computed again on D."""
    def refuse(*a, **k):
        raise AssertionError("D read again")
    for module, name in ((xp2calib, "_units"), (xcalibrate, "g1_policy"), (xcalibrate, "units_for")):
        monkeypatch.setattr(module, name, refuse)
    body = {"verdict": "pass", "gate": {"kept_fraction": .4}, "descriptive": {"i_marginal": {}, "ii_db": {}},
            "descriptive_never_gates": True, "max_kept": .7, "target_smr": .05, "grouping": "primary",
            "ship_set": "ship", "label_errors_excluded": True, "n_units": 240, "rule_version": "v4.0"}
    rec = {**body, "kind": "g1", "utc": "2026-12-11T00:00:00Z", "environment": {"python": "3.12"}, "inputs": {},
           "gate_report_sha256": "c" * 64, "variant": "V1", "d_order": list(D)}
    assert sec.run_g1(token(), rec, "ab" * 32) == {"record_sha256": "ab" * 32, **body}


def s1_official(**kw):
    """(Joined, scenes, thresholds, contours, official_f1.json) of world P (tests/test_xp2table.py official_p)."""
    j, scenes = world_p(**kw)
    item7 = table.xp1cache.Item7Recompute(None, {"present": True}, None, "unavailable", None, None, False, None, 32633,
                                          "synthetic")
    contours = {}
    for s, vertex in (("A", (400.0, 2200.0)), ("B", (1200.0, 300.0))):
        arrays, _ = table.xp1cache.official_cache(table.geometry(s, 2, table.COLS_P[s]), item7, [np.array([vertex])],
                                                  member_present=True)
        contours[s] = arrays["contour_rc"]
    th = table.given({("9", .05): (1.5, 1.5)}, folds=(("B",), ("A",)))
    return j, scenes, th, contours, as_file(xp2table.official_rows(token(), j, th, scenes, contours, 0.32))


def test_s1_official_f1_read_with_location_intervals(s1_fast):
    """S17: F1_D, F1_S and the vessel recall of rows 2, 3 and 9 read from official_f1.json; their intervals from the
    per-scene counts over the 2 locations of T; the count of the public file beside n_placeholder_gt; a count or a
    vessel recall that the submissions do not give stops the item."""
    j, scenes, th, contours, official = s1_official()
    got = as_file(sec.run_f1(token(), j, th, scenes, contours, official, 7))
    assert not S1_WORDS.search(json.dumps(got))
    assert (got["c_f1"], got["n_placeholder_gt"], got["n_distance_placeholder_public_file"], got["n_t_scenes"]) == (
        .32, official["n_placeholder_gt"], 7, 2)
    for mine, theirs in zip(got["rows"], official["rows"], strict=True):
        assert {k: mine[k] for k in ("row", "f1_d", "f1_s", "vessel_recall")} == theirs
        assert mine["n_locations"] == 2 and set(mine["ci"]) == {"f1_d", "f1_s", "vessel_recall"}
        assert "replicates" not in mine["ci"]["f1_d"]
    for path in (("f1_d", "tp"), ("f1_s", "fn"), ("vessel_recall",)):
        bad = copy.deepcopy(official)
        x = bad["rows"][2]
        if len(path) == 2:
            x[path[0]][path[1]] += 1
        else:
            x["vessel_recall"] = .5 if x["vessel_recall"] != .5 else .25
        with pytest.raises(sec.IdentityMismatch):
            sec.run_f1(token(), j, th, scenes, contours, bad, 7)
    with pytest.raises(ValueError, match="lack a T scene"):
        sec.run_f1(token(), j, th, scenes, {"A": contours["A"]}, official, 7)


def s1_record(j):
    """The phase-2 locations record of a 2 x 6 world, by hand from its scenes."""
    ids = list(j.table.scenes)
    loc = {s: LOCATION[s] for s in ids}
    reg = dict(zip(ids, j.table.region_of_scene))
    return {"n_locations": 20, "location_of": loc, "region_of": reg, "shared": [7, 8],
            "split_of": {s: rule_v3.D_SPLIT if s in D else rule_v3.T_SPLIT for s in ids},
            "scenes_per_location": {str(k): 1 + (k in (7, 8)) for k in range(1, 21)},
            "scenes_per_region": {r: list(reg.values()).count(r) for r in sorted(set(reg.values()))}}


@lru_cache(maxsize=None)
def s1_fewer_ships():
    """W20 without the ships of the two high-score units of d0 (location 1, one per group): location 1 then has 4
    scorable ship-bearing units, 2 per group, where every other location has 6, so the parts of every SMR of item 8
    differ over the locations in numerator and denominator together in design (b) (check ob-2)."""
    inputs = {s: base.scene_numbers("W20", s) for s in D + T}
    a = inputs["d0"]["arrays"]
    ships = {k: v.copy() for k, v in a["n_ships"].items()}
    for v in ships.values():
        v[:, 2] = 0
    inputs["d0"] = {**inputs["d0"], "arrays": {**a, "n_ships": ships,
                                               "scores": {**a["scores"], "ORACLE": ships["ship"].astype(float)}}}
    return base.joined(inputs)


def test_s1_ak_location_cluster_pairs_each_locations_parts(s1_fast):
    """Check ob-2: in s1_fewer_ships, the location-cluster intervals of item 8 per region of the design (b) runs (E1
    and the nominal runs of (b)) equal a plain loop over the locations for all six ratios, and every ratio's parts
    differ over the locations in numerator and denominator together, so giving one location's parts to another shows
    (the W20 runs leave this unseen for four of the six ratios)."""
    j = s1_fewer_ships()
    sizes = {f"{k}{g}": f"{n}{g}" for g in ("", "_open_sea", "_coastal")
             for k, n in (("smr", "n_ship_bearing"), ("smr_all", "n_ship_bearing_all"))}
    runs = [xp2table.nominal_folds(token(), j, "b", p) for p in rule_v3.NOMINAL_PFAS]
    runs.append(xp2calib._primary_folds(j, xp2calib.E1_RUN))
    moved = set()
    for units, folds in runs:
        got = sec._ak_region_numbers(token(), j, units, folds)
        assert list(got) == ["Adriatic"]
        scenes = [k for f in folds for k in f.eval_scenes]
        for n in sec._AK_RATIOS:
            num, den = [], []
            for loc in sorted({j.location[k] for k in scenes}):
                p = evaluate.summarise_folds(units, sec._subset_folds(units, folds, [k for k in scenes
                                                                                  if j.location[k] == loc]))["pooled"]
                den.append(p[sizes[n]])
                num.append(p[n] * p[sizes[n]] if p[sizes[n]] else 0.0)
            ci = got["Adriatic"]["ci"][n]
            assert ci["n_locations"] == 20 and ci["ci"] == pytest.approx(s1_plain_cluster(num, den), abs=1e-12), n
            moved |= {n} if len(set(num)) > 1 and len(set(den)) > 1 else set()
    assert moved == set(sec._AK_RATIOS)


@lru_cache(maxsize=None)
def s1_two_regions(scene="d6", name="Ionian"):
    """W20 with ``scene`` in another region ``name`` (d6 and t00 share location 7; "Achaean" sorts before
    "Adriatic")."""
    inputs = {s: base.scene_numbers("W20", s) for s in D + T}
    inputs[scene] = {**inputs[scene], "region": name}
    return base.joined(inputs)


def test_s1_regions_under_design_b(s1_fast):
    """S18: per region (one region: the pooled numbers of the entry, 20 locations) and the counts of the record; a
    region of one location has no interval; a location with scenes in two regions is counted; the regions of the
    record must be those of the unit table."""
    j, th, de, rows = s1_files()
    got = as_file(sec.run_regions(token(), j, s1_pick(th, B05, P05, L05), de, rows, s1_record(j)))
    assert not S1_WORDS.search(json.dumps(got))
    assert [s1_key(x) for x in got["runs"]] == [B05, L05]
    adriatic = got["runs"][0]["per_region"]["Adriatic"]
    assert (adriatic["n_scenes"], adriatic["n_locations"], adriatic["kept"]) == (22, 20, 204)
    assert adriatic["windows_per_scene"] == pytest.approx(204 / 22) and adriatic["ci"]["smr"]["n_locations"] == 20
    assert [(x["pfa"], list(x["per_region"])) for x in got["nominal"]] == [(p, ["Adriatic"]) for p in
                                                                           rule_v3.NOMINAL_PFAS]
    assert got["counts"]["n_locations_in_two_regions"] == 0 and got["counts"]["n_shared"] == 2
    assert got["counts"]["per_region"] == {"Adriatic": {"n_locations": 20, "n_d_only": 6, "n_t_only": 12,
                                                        "n_shared": 2}}
    two = s1_two_regions()
    got = as_file(sec.run_regions(token(), two, s1_pick(th, B05), de, rows, s1_record(two)))
    ionian = got["runs"][0]["per_region"]["Ionian"]
    assert (ionian["n_scenes"], ionian["n_locations"], ionian["kept"], ionian["windows_per_scene"]) == (1, 1, 6, 6)
    assert s1_ci(ionian["ci"]["windows_per_scene"]) == (6, None, "one location")
    assert got["counts"]["n_locations_in_two_regions"] == 1
    assert got["counts"]["per_region"]["Ionian"] == {"n_locations": 1, "n_d_only": 0, "n_t_only": 0, "n_shared": 1}
    with pytest.raises(ValueError, match="another region"):
        sec.run_regions(token(), j, s1_pick(th, B05), de, rows, s1_record(two))


def s1_item13(far=(1, 1, 1, 1) + (0,) * 10):
    """secondary13 of the t_item15 record over the 14 T scenes of W20: 5 ships each (3 open sea, 2 coastal), the far
    ones in open sea, one coastal ship without a distance in t13."""
    out = {}
    for k, s in enumerate(T):
        n_un = int(k == 13)
        out[s] = {"n_ships": 5, "n_far": far[k], "n_unavailable": n_un, "units_far": far[k], "units_unavailable": n_un,
                  "cx3": s == CX3, "groups": {
                      "open": {"n_ships": 3, "n_far": far[k], "n_unavailable": 0, "units_far": far[k],
                               "units_unavailable": 0},
                      "coastal": {"n_ships": 2, "n_far": 0, "n_unavailable": n_un, "units_far": 0,
                                  "units_unavailable": n_un}}}
    return out


def s1_plain_cluster(num, den):
    """The location-cluster interval by a plain loop: the draws of stats.scene_cluster_bootstrap, the pooled ratio of
    every replicate, numpy's percentiles."""
    draws = np.random.default_rng(rule_v3.BOOTSTRAP_SEED).integers(0, len(num), size=(S1_B, len(num)))
    r = [sum(num[i] for i in row) / sum(den[i] for i in row) for row in draws]
    return [float(x) for x in np.percentile(r, [2.5, 97.5])]


def test_s1_far_ships_with_the_smrs_and_location_intervals(s1_fast):
    """S19, DEC33 item 8: xmask.item13_report with both SMRs beside it (plan mutant: reported without them); the shares
    of every ship of T pooled and per group with location-cluster intervals over the 14 locations of T (num: the far
    ships of a location, den: all its ships); per T scene the point alone."""
    j = world("W20")
    smr = {"e1": {"smr": .03, "smr_open_sea": .02, "smr_coastal": .04},
           "row_9_b_prime": {"smr": .025, "smr_open_sea": .025, "smr_coastal": .025}}
    got = as_file(sec.run_far(token(), j, s1_item13(), smr))
    assert not S1_WORDS.search(json.dumps(got))
    assert got["report"]["smr"] == smr and got["report"]["descriptive_only"] is True
    assert got["report"]["pooled"]["share_far_of_T"] == pytest.approx(4 / 70) and got["n_locations"] == 14
    pooled = got["intervals"]["pooled"]
    assert pooled["share_far_of_T"]["point"] == pytest.approx(4 / 70)
    assert pooled["share_far_of_T"]["ci"] == pytest.approx(s1_plain_cluster([1] * 4 + [0] * 10, [5] * 14), abs=1e-12)
    assert pooled["share_unavailable_of_T"]["ci"] == pytest.approx(s1_plain_cluster([0] * 13 + [1], [5] * 14),
                                                                   abs=1e-12)
    coastal = got["intervals"]["groups"]["coastal"]
    assert coastal["share_far_of_T"]["ci"] == [0, 0] and coastal["share_far_of_T"]["n_locations"] == 14
    assert coastal["share_unavailable_of_T"]["point"] == pytest.approx(1 / 70)
    assert got["intervals"]["per_scene"]["t00"]["share_far_of_T"] == {"point": pytest.approx(1 / 70), "ci": None,
                                                                    "no_interval": "one location"}
    assert sorted(got["intervals"]["per_scene"]) == sorted(T)
    with pytest.raises(ValueError, match="other T scenes"):
        sec.run_far(token(), j, {s: v for s, v in s1_item13().items() if s != "t07"}, smr)


# ----- tests of builder S2

# Builder S2 (R8A_SHEET.md sections 5.2 and 8): run_detection (item 4), run_rule_a (item 5), run_cells (exploratory 2)
# and run_frontier (Fig. 2). Known answers are literals (the hand probes of note 2 section 10, the counts of
# tests/test_xp2calib.py and tests/test_xp2table.py) or plain loops of this file.

S2_KEYS = ("fp_at_r_star", "fp_at_0_60", "fp_at_0_70", "ap_pt", "ap_pt_kept")
S2_SCREENS = ["SEA", "SEA_O", "CLS800", "CLS400", "DET2", "DET4", "CFAR", "ORACLE"]
S2_GEO = (450000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0)


def _s2_words(x):
    """Every key and every string of a content, recursively."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _s2_words(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _s2_words(v)
    elif isinstance(x, str):
        yield x


def _s2_file(content):
    """The content as its JSON file holds it (as_file: no NaN anywhere); no key or string names reject, rejected or
    significant (rule section 11; critic S)."""
    out = as_file(content)
    assert not [w for w in _s2_words(out) if "reject" in w.lower() or "significant" in w.lower()]
    return out


@pytest.fixture
def s2_small_b(monkeypatch):
    """xstats.block_draws_ragged draws 40 replicates whatever B is asked; the asked (B, seed) are recorded."""
    real, asked = xstats.block_draws_ragged, []

    def draws(n_blocks, B=rule_v3.BOOTSTRAP_B, seed=rule_v3.BOOTSTRAP_SEED):
        asked.append((int(B), int(seed)))
        return real(n_blocks, 40, seed)

    monkeypatch.setattr(xstats, "block_draws_ragged", draws)
    return asked


def _s2_calls(monkeypatch, name, B=30):
    """Wrap the engine ``name`` of xp2secondary: record its keyword arguments, run it at ``B`` replicates."""
    real, seen = getattr(sec, name), []

    def engine(*args, **kw):
        seen.append(dict(kw))
        return real(*args, **{**kw, "B": B})

    monkeypatch.setattr(sec, name, engine)
    return seen


# ------------------------------------------------------------------ run_detection (item 4; note 2 section 6.3)


def _s2_runs(content):
    return {(x["row"], x["alpha"]): x for x in content["runs"]}


def _s2_match(change):
    """A copy of table1_match.json of world R with {(row, alpha): {level key: fp per scene}} put in."""
    m = copy.deepcopy(match_r())
    for x in m["rows"]:
        for key, v in change.get((x["row"], x["alpha"]), {}).items():
            if key in ("ap_pt", "ap_pt_kept"):
                x[key] = v
            else:
                x[key]["fp_per_scene"] = v
                x[key]["reached"] = v is not None
    return m


def _s2_fake_detection(fp, ap):
    """A detection_bootstrap that returns the given replicates: fp {run or "default": rows of 3 levels}, ap {(run,
    number of scenes), run or "default": values}; the calls are recorded."""
    calls = []

    def fake(token, matchers_by_row, keep_fns, draws, offsets, levels, n_scenes):
        calls.append({"runs": sorted(keep_fns, key=str), "levels": list(levels), "n_scenes": n_scenes,
                      "columns": draws.shape[1], "rows": sorted(matchers_by_row), "draws": np.array(draws),
                      "offsets": np.array(offsets)})
        runs = {}
        for run in keep_fns:
            f = np.array(fp.get(run, fp["default"]), float)
            a = np.array(ap.get((run, n_scenes), ap.get(run, ap["default"])), float)
            runs[run] = {"fp": f, "ap": a, "n_unreached": [int(np.isposinf(f[:, i]).sum()) for i in range(3)],
                         "point_blocks": {"fp": list(f[0]), "ap": float(a[0])}}
        return {"levels": list(levels), "B": len(a), "objects": np.full(len(a), 110), "runs": runs}

    return fake, calls


def test_detection_b_is_one_of_the_run_book_values(s2_small_b):
    """S26 (DEC33 item 7): the detection B is 10,000 or 2,000; 5,000 or any other value is a ValueError before a draw;
    the token is asked for first."""
    j, scenes, thresholds, _ = world_r()
    for b in (5_000, 1, 10_001, 20_000):
        with pytest.raises(ValueError, match="detection B"):
            sec.run_detection(token(), j, thresholds, scenes, match_r(), b)
    assert s2_small_b == []
    short = {**match_r(), "rows": [x for x in match_r()["rows"] if (x["row"], x["alpha"]) != ("9b", .1)]}
    with pytest.raises(ValueError, match="34 runs"):
        sec.run_detection(token(), j, thresholds, scenes, short, 2_000)
    assert s2_small_b == []
    # the item asks for the token itself, not only its engines (its own name in the refusal)
    with pytest.raises(xguard.GuardRefused, match="the secondary detection numbers"):
        sec.run_detection(None, j, thresholds, scenes, match_r(), 2_000)


def test_detection_reads_its_points_and_draws_once_over_t(s2_small_b):
    """S06, S29 (sheet 5.2; QC1): the 34 runs in Table I order with the points of table1_match.json as read (a changed
    file gives the changed number: nothing is recomputed), point_blocks, an interval for each of the five numbers and
    the unreached counts; one draw set over T at the detection B; row 9 against row 2 per alpha with the read points.
    World R at r* 0.70 (ROWS_R of tests/test_xp2table.py: row 9 at 0.05 has 27 false positives, row 2 56, 14 scenes)."""
    j, scenes, thresholds, _ = world_r()
    match = _s2_match({("9", .05): {"at_r_star": .123, "ap_pt_kept": .5}})
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match, 2_000))
    assert s2_small_b == [(2_000, 20261129)]
    assert got["r_star"] == .7 and got["B"] == 2_000 and got["seed"] == 20261129
    runs = _s2_runs(got)
    assert list(runs) == list(xp2table.RUNS)
    for (row, alpha), x in runs.items():
        m = [y for y in match["rows"] if (y["row"], y["alpha"]) == (row, alpha)][0]
        assert x["point"] == {"fp_at_r_star": m["at_r_star"]["fp_per_scene"],
                              "fp_at_0_60": m["at_r_secondary"]["fp_per_scene"],
                              "fp_at_0_70": m["at_r_primary"]["fp_per_scene"], "ap_pt": m["ap_pt"],
                              "ap_pt_kept": m["ap_pt_kept"]}, (row, alpha)
        assert x["n_eval_scenes"] == (13 if row == "4o" else 14)
        assert set(x["ci"]) == set(x["point_blocks"]) == set(S2_KEYS)
        for key in S2_KEYS:
            lo, hi = (float(v) for v in x["ci"][key])
            assert lo <= hi, (row, alpha, key)
        assert set(x["n_unreached"]) == set(S2_KEYS[:3]) and all(0 <= v <= 40 for v in x["n_unreached"].values())
    assert runs["9", .05]["point"]["fp_at_r_star"] == .123 and runs["9", .05]["point"]["ap_pt_kept"] == .5
    assert runs["8", .05]["point"]["fp_at_r_star"] == 27 / 14
    fp9 = {a: [y for y in match["rows"] if (y["row"], y["alpha"]) == ("9", a)][0]["at_r_star"]["fp_per_scene"]
           for a in (.02, .1)}
    assert fp9 == {.02: 55 / 14, .1: None}  # at 0.02 row 9 keeps every unit (row 3); at 0.10 it misses r*
    assert runs["2", None]["point_blocks"]["ap_pt_kept"] == 1.0
    three = runs["3", None]["point_blocks"]["fp_at_r_star"]  # 55 / 14 in full scenes: rows 1, 7, 9 and 9b keep less
    assert all(runs[run]["point_blocks"]["fp_at_r_star"] != three for run in (("1", None), ("7", None), ("9", .05),
                                                                              ("9b", .05)))
    assert runs["10", .05]["point_blocks"]["fp_at_r_star"] == runs["10", .05]["point"]["fp_at_r_star"] == 0.0
    pair = {x["alpha"]: x for x in got["row9_vs_row2"]}
    assert sorted(pair) == [.02, .05, .1]
    assert (pair[.05]["fp_row9"], pair[.05]["fp_row2"], pair[.05]["delta"]) == (.123, 56 / 14, .123 - 56 / 14)
    assert pair[.02]["delta"] == 55 / 14 - 56 / 14 and pair[.1]["delta"] == "inf"
    assert pair[.05]["ci_row9"] == runs["9", .05]["ci"]["fp_at_r_star"]
    assert pair[.05]["ci_row2"] == runs["2", None]["ci"]["fp_at_r_star"]
    assert pair[.05]["ci"] is not None and pair[.05]["label"] == "descriptive, outside Holm"


def test_detection_ap_kept_is_a_ratio_and_an_unreached_replicate_stays(monkeypatch, s2_small_b):
    """S07 (QC7: AP_pt kept is a ratio; mutant: the difference) and the +inf convention (s8.5, QC11; DEC33 item 10):
    three of ten replicates of row 9 miss r*, so the interval is [1.0, inf]; dropping them would give the tight [1.0,
    1.0]. AP 0.6875 against row 2's 0.75 on the same replicates (note 2 section 10 item 4) gives 0.6875 / 0.75. Row 4o
    divides by row 2 of its own call (13 scenes, DEC29 item 2): .375 / .625, not .375 / .75."""
    j, scenes, thresholds, _ = world_r()
    inf = math.inf
    fp9 = [[1.0, .5, .5]] * 7 + [[inf, .5, .5]] * 3
    fake, calls = _s2_fake_detection({"default": [[2.0, 1.0, 1.0]] * 10, ("9", .05): fp9},
                                     {"default": [.75] * 10, ("9", .05): [.6875] * 10, ("4o", .05): [.375] * 10,
                                      (("2", None), 13): [.625] * 10})
    monkeypatch.setattr(sec, "detection_bootstrap", fake)
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match_r(), 10_000))
    runs = _s2_runs(got)
    nine = runs["9", .05]
    assert nine["ci"]["fp_at_r_star"] == [1.0, "inf"]
    assert nine["ci"]["ap_pt_kept"] == [0.6875 / 0.75] * 2 == [0.9166666666666666] * 2
    assert nine["ci"]["ap_pt"] == [0.6875, 0.6875]
    assert nine["n_unreached"] == {"fp_at_r_star": 3, "fp_at_0_60": 0, "fp_at_0_70": 0}
    assert nine["point_blocks"]["ap_pt_kept"] == 0.6875 / 0.75
    assert runs["4o", .05]["ci"]["ap_pt_kept"] == [.6, .6]  # .375 / .625: row 2 over the 13 scenes of T_4o
    assert runs["2", None]["ci"]["ap_pt_kept"] == [1.0, 1.0]
    four = [c for c in calls if c["n_scenes"] == 13]
    assert len(four) == 1 and four[0]["runs"] == sorted([("4o", a) for a in rule_v3.ALPHAS] + [("2", None)], key=str)
    full = [c for c in calls if c["n_scenes"] == 14]
    assert len(full) == 1 and len(full[0]["runs"]) == 31 and full[0]["levels"] == [.7, .6, .7]
    assert full[0]["columns"] == 28 and four[0]["columns"] == 26  # T_4o: the T draws without the columns of t05
    assert set(full[0]["rows"]) >= {"1", "2", "3"}


def test_detection_row_9_minus_row_2_conventions(monkeypatch, s2_small_b):
    """DEC33 item 10 (H5's conventions): per replicate +inf when row 9 misses r* and row 2 reaches it, -inf the other
    way, 0 when both miss; the point +inf (row 9 misses), -inf (row 2 misses), null with a null interval when both miss
    (or r* is null)."""
    j, scenes, thresholds, _ = world_r()
    inf = math.inf
    fp9 = [[1.0, 1, 1], [inf, 1, 1], [2.0, 1, 1], [inf, 1, 1]]
    fp2 = [[2.0, 1, 1], [1.0, 1, 1], [inf, 1, 1], [inf, 1, 1]]
    fake, _ = _s2_fake_detection({"default": [[1.0, 1, 1]] * 4, **{("9", a): fp9 for a in rule_v3.ALPHAS},
                                  ("2", None): fp2}, {"default": [.5] * 4})
    monkeypatch.setattr(sec, "detection_bootstrap", fake)

    def pairs(match):
        got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match, 2_000))
        return {x["alpha"]: x for x in got["row9_vs_row2"]}

    p = pairs(match_r())[.05]
    assert (p["delta"], p["n_plus_inf"], p["n_minus_inf"], p["both_unreached"]) == (27 / 14 - 56 / 14, 1, 1, 1)
    assert p["ci"] == ["-inf", "inf"]  # the replicates -1, +inf, -inf and 0
    p = pairs(_s2_match({("9", .05): {"at_r_star": None}, ("9", .02): {"at_r_star": None}}))
    assert p[.05]["delta"] == p[.02]["delta"] == p[.1]["delta"] == "inf" and p[.05]["ci"] == ["-inf", "inf"]
    p = pairs(_s2_match({("2", None): {"at_r_star": None}, ("9", .05): {"at_r_star": None}}))
    assert (p[.05]["delta"], p[.05]["ci"]) == (None, None)
    assert p[.02]["delta"] == "-inf" and p[.02]["ci"] == ["-inf", "inf"]
    assert (p[.1]["delta"], p[.1]["ci"]) == (None, None)  # row 9 misses r* at 0.10 in world R as well
    null = _s2_match({run: {"at_r_star": None} for run in xp2table.RUNS})
    null["r_star"] = None
    nan = [[math.nan, 1, 1]] * 4
    fake, calls = _s2_fake_detection({"default": nan}, {"default": [.5] * 4})
    monkeypatch.setattr(sec, "detection_bootstrap", fake)
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, null, 2_000))
    assert all((x["delta"], x["ci"], x["ci_row9"], x["ci_row2"]) == (None,) * 4 for x in got["row9_vs_row2"])
    assert all(x["ci"]["fp_at_r_star"] is None and x["point"]["fp_at_r_star"] is None for x in got["runs"])
    assert got["r_star"] is None and calls[0]["levels"] == [None, .6, .7]


def test_detection_checks_the_need_of_the_rule_in_the_replicates(monkeypatch, s2_small_b):
    """Sheet 5.1 and 8 (DEC30 item 1): _need_as_the_rule runs on the objects of the replicates (other numbers than
    the 110 objects of T and the 101 of T_4o), and its ValueError ends the item."""
    j, scenes, thresholds, _ = world_r()
    real, seen = xp2table._need_as_the_rule, []

    def need(r, n):
        seen.append(int(n))
        return real(r, n)

    monkeypatch.setattr(xp2table, "_need_as_the_rule", need)
    got = sec.run_detection(token(), j, thresholds, scenes, match_r(), 2_000)
    points = {110, 101} | {x["n_objects"] for part in got["row_9b"].values() for x in part}
    assert set(seen) - points

    def refuse(r, n):
        if n not in points:
            raise ValueError("ask the author")
        return real(r, n)

    monkeypatch.setattr(xp2table, "_need_as_the_rule", refuse)
    with pytest.raises(ValueError, match="ask the author"):
        sec.run_detection(token(), j, thresholds, scenes, match_r(), 2_000)


@pytest.mark.parametrize("r_star", [.7, .65, None])
def test_detection_row_9b_split_into_revisited_and_new_scenes(s2_small_b, r_star):
    """S27 (QC8 (a); entry 33 (j); note 2 section 6.3): row 9b over the revisited T scenes (t00 and t01: locations 7
    and 8 hold d6 and d7) and the new ones, pooled from the matches of x_table1 (plain loops of tests/test_xp2table.py
    on them), at the r* of C4 for both (0.70, or 0.65 where C4 lowers it, or none: null; review S2-RC-1), the levels
    0.60 and 0.70 as they are, AP kept against row 2 over the same scenes, with intervals."""
    j, scenes, thresholds, _ = world_r()
    match = copy.deepcopy(match_r())
    match["r_star"] = r_star
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match, 2_000))
    two = xp2table.run_matches(token(), j, thresholds, scenes, "2", None)
    for alpha in rule_v3.ALPHAS:
        nine = xp2table.run_matches(token(), j, thresholds, scenes, "9b", alpha)
        for name, sids in (("revisited", T[:2]), ("new", T[2:])):
            (x,) = [y for y in got["row_9b"][name] if y["alpha"] == alpha]
            ks = [scene_index(j, s) for s in sids]

            def pool(found):
                return [(float(c), bool(h)) for k in ks for c, h in zip(found[k][0], found[k][1])]

            n = sum(nine[k][2] for k in ks)
            assert (x["n_scenes"], x["n_objects"]) == (len(sids), n)
            if r_star is None:
                assert (x["at_r_star"]["fp_per_scene"], x["at_r_star"]["reached"]) == (None, False)
            else:
                assert x["at_r_star"]["fp_per_scene"] == table.plain_fp(pool(nine), n, r_star, len(sids))
            assert x["at_r_primary"]["fp_per_scene"] == table.plain_fp(pool(nine), n, .7, len(sids))
            if r_star == .7:  # the whole entry (reached, tau, fp, recall), as before S2-RC-1; check finding CF1-1
                assert x["at_r_primary"] == x["at_r_star"]
            assert x["at_r_secondary"]["fp_per_scene"] == table.plain_fp(pool(nine), n, .6, len(sids))
            assert x["ap_pt"] == pytest.approx(float(table.plain_ap(pool(nine), n)), abs=1e-12)
            assert x["ap_pt_kept"] == pytest.approx(float(table.plain_ap(pool(nine), n) / table.plain_ap(pool(two), n)),
                                                    abs=1e-12)
            assert set(x["ci"]) == set(S2_KEYS)
    assert sum(x["n_objects"] for x in got["row_9b"]["revisited"][:1] + got["row_9b"]["new"][:1]) == 110


def test_detection_row_9b_split_intervals_come_from_the_split_scenes(monkeypatch, s2_small_b):
    """QC8 (a), QC1, DEC29 item 2 (review S2-RC-1): the revisited and the new scenes of row 9b each have a call of
    their own (2 and 12 scenes, after T and T_4o) on their columns of the one draw set over T (two blocks per scene:
    t00 and t01 the columns 0 to 3, t02 to t13 the columns 4 to 27), and the AP kept of a split divides by row 2 of
    that call: .5 / .8 over the revisited scenes and .3 / .6 over the new ones, never by row 2 over T (.75)."""
    j, scenes, thresholds, _ = world_r()
    ap = {"default": [.75] * 10, (("2", None), 2): [.8] * 10, (("2", None), 12): [.6] * 10,
          **{(("9b", a), 2): [.5] * 10 for a in rule_v3.ALPHAS}, **{(("9b", a), 12): [.3] * 10 for a in rule_v3.ALPHAS}}
    fake, calls = _s2_fake_detection({"default": [[2.0, 1.0, 1.0]] * 10}, ap)
    monkeypatch.setattr(sec, "detection_bootstrap", fake)
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match_r(), 2_000))
    assert [c["n_scenes"] for c in calls] == [14, 13, 2, 12]
    full = calls[0]["draws"]
    assert full.shape == (40, 28) and calls[0]["offsets"].tolist() == list(range(0, 29, 2))
    assert np.array_equal(calls[2]["draws"], full[:, :4]) and calls[2]["offsets"].tolist() == [0, 2, 4]
    assert np.array_equal(calls[3]["draws"], full[:, 4:]) and calls[3]["offsets"].tolist() == list(range(0, 25, 2))
    split_runs = sorted([("9b", a) for a in rule_v3.ALPHAS] + [("2", None)], key=str)
    assert calls[2]["runs"] == calls[3]["runs"] == split_runs
    for name, a9, a2 in (("revisited", .5, .8), ("new", .3, .6)):
        for x in got["row_9b"][name]:
            assert (x["ci"]["ap_pt"], x["ci"]["ap_pt_kept"]) == ([a9, a9], [a9 / a2, a9 / a2]), (name, x["alpha"])
            assert x["ci"]["fp_at_r_star"] == [2.0, 2.0]


def test_detection_intervals_carry_their_unreached_and_block_counts(monkeypatch, s2_small_b):
    """DEC33 item 10 and sheet 5.1 (recheck KC-1, KC-2; check KF-1): every detection interval carries its count of
    replicates that miss a level, the split of row 9b too, and the number of resampling blocks with the largest
    per-scene count of its own draw set. World R has two blocks per scene; the T scene that T_4o leaves out (a new
    scene) is given a third here (check LC-1): T 29 blocks, T_4o 26, the revisited 4, the new 25; the largest per-scene
    count 3 for T and the new, 2 for T_4o and the revisited. The fake runs of row 9b miss r* and 0.70 in 3 of 10
    replicates."""
    j, scenes, thresholds, _ = world_r()
    t = tuple(j.scene_sets["T"])
    revisited, new = sec._revisited(j)
    (only,) = sorted(set(t) - set(j.scene_sets["T_4o"]))
    assert only in new
    real, at = xstats.scene_blocks, t.index(only)

    def three_blocks(units, ids):  # the first block of that scene split in two
        out = list(real(units, ids))
        if tuple(ids) == t:
            first = np.asarray(out[at][0])
            assert len(out[at]) == 2 and len(first) >= 2
            out[at] = [first[: len(first) // 2], first[len(first) // 2:], out[at][1]]
        return out

    monkeypatch.setattr(xstats, "scene_blocks", three_blocks)
    inf = float("inf")
    fp = {"default": [[2.0, 1.0, 1.0]] * 10,
          **{("9b", a): [[inf, 1.0, inf]] * 3 + [[2.0, 1.0, 1.0]] * 7 for a in rule_v3.ALPHAS}}
    fake, calls = _s2_fake_detection(fp, {"default": [.75] * 10})
    monkeypatch.setattr(sec, "detection_bootstrap", fake)
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match_r(), 2_000))
    assert [c["n_scenes"] for c in calls] == [14, 13, 2, 12] and calls[0]["columns"] == 29
    for name, counts in (("revisited", (4, 2)), ("new", (25, 3))):
        for x in got["row_9b"][name]:
            assert x["n_unreached"] == {"fp_at_r_star": 3, "fp_at_0_60": 0, "fp_at_0_70": 3}, (name, x["alpha"])
            assert (x["n_blocks"], x["max_scene_blocks"]) == counts, (name, x["alpha"])
    for x in got["runs"]:
        assert (x["n_blocks"], x["max_scene_blocks"]) == ((26, 2) if x["row"] == "4o" else (29, 3)), x["row"]
        assert x["n_unreached"] == ({"fp_at_r_star": 3, "fp_at_0_60": 0, "fp_at_0_70": 3} if x["row"] == "9b"
                                    else {"fp_at_r_star": 0, "fp_at_0_60": 0, "fp_at_0_70": 0}), x["row"]
    assert [(x["n_blocks"], x["max_scene_blocks"]) for x in got["row9_vs_row2"]] == [(29, 3)] * len(rule_v3.ALPHAS)


def test_detection_row_9b_split_without_revisited_scenes_is_null(monkeypatch, s2_small_b):
    """Check KF-2: a subset of row 9b without scenes has no draw set; its entries are null (n_scenes 0, every interval,
    unreached count and block count None) and nothing fails; the other subset keeps its own numbers."""
    j, scenes, thresholds, _ = world_r()
    revisited, new = sec._revisited(j)
    monkeypatch.setattr(sec, "_revisited", lambda jj: ((), tuple(revisited) + tuple(new)))
    fake, calls = _s2_fake_detection({"default": [[2.0, 1.0, 1.0]] * 10}, {"default": [.75] * 10})
    monkeypatch.setattr(sec, "detection_bootstrap", fake)
    got = _s2_file(sec.run_detection(token(), j, thresholds, scenes, match_r(), 2_000))
    assert [c["n_scenes"] for c in calls] == [14, 13, 14]
    assert [x["alpha"] for x in got["row_9b"]["revisited"]] == list(rule_v3.ALPHAS)
    for x in got["row_9b"]["revisited"]:
        assert x["n_scenes"] == 0 and x["ci"] == dict.fromkeys(S2_KEYS), x["alpha"]
        assert x["n_unreached"] == dict.fromkeys(S2_KEYS[:3]), x["alpha"]
        assert (x["n_blocks"], x["max_scene_blocks"]) == (None, None), x["alpha"]
    for x in got["row_9b"]["new"]:
        assert (x["n_scenes"], x["n_blocks"], x["max_scene_blocks"]) == (14, 28, 2), x["alpha"]
        assert x["n_unreached"] == {"fp_at_r_star": 0, "fp_at_0_60": 0, "fp_at_0_70": 0}, x["alpha"]


# ------------------------------------------------------------------ run_rule_a (item 5; note 2 section 6.4)


def _s2_groups_b(j, status="not_primary", flip=()):
    """{C-X3 scene index: (group_b, status)} of W20: rule B of t05 is its cell rows (row 0 open, row 1 coastal) with
    the cells of ``flip`` swapped."""
    gb = np.array([[0] * 6, [1] * 6], np.int8)
    for at in flip:
        gb[at] = 1 - gb[at]
    return {scene_index(j, CX3): (None if status == "unavailable" else gb, status)}


S2_FLIP = ((0, 1), (1, 2), (0, 4))  # the rule-B cells of t05 that differ from its fallback groups


@lru_cache(maxsize=None)
def _s2_world_k():
    """W20 with other rule-A and contour groups (QC9; S09 to S11): rule A calls cell (0, 0) of every scene coastal and
    cell (1, 3) of t07 to t13 open; the contour groups of t03 differ from rule B in five cells; d2 has no contour file
    (its 12 units are -1, counted); t05 (C-X3) has other contour groups, never counted."""
    inputs = {s: base.scene_numbers("W20", s) for s in D + T}
    for s in D + T:
        a = inputs[s]["arrays"]
        a["group_a"] = a["group"].copy()
        a["group_a"][0, 0] = 1
        if s >= "t07" and s in T:
            a["group_a"][1, 3] = 0
        a["group_contour"] = a["group"].copy()
    inputs["t03"]["arrays"]["group_contour"] = np.array([[0, 0, 0, 1, 1, 0], [1, 1, 0, 0, 1, 0]], np.int8)
    inputs["d2"]["arrays"]["group_contour"] = None
    inputs[CX3]["arrays"]["group_contour"] = 1 - inputs[CX3]["arrays"]["group"]
    return base.joined(inputs), inputs


def _s2_kappa(pairs):
    """Cohen's kappa of [(a, b)] by hand: (p_o - p_e) / (1 - p_e); None where p_e is 1."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _s2_pairs(inputs, sids, b_of, a_key="group_a"):
    """[(A coastal, B coastal)] over the cells of the scenes ``sids``: B from b_of(scene) (a 2 x 6 group grid)."""
    out = []
    for s in sids:
        a, b = inputs[s]["arrays"][a_key], b_of(s)
        if b is not None:  # a scene without contour file
            out += [(bool(a[r, c] == 1), bool(b[r, c] == 1)) for r in range(2) for c in range(6)]
    return out


def test_rule_a_e1_and_h1_under_b_and_b_prime(s2_small_b):
    """S08 (sheet 5.2): W20, where rule A calls every cell coastal. The marginal folds of thresholds.json (b, b') at
    0.05 miss 5 and 3 ships (tests/test_xp2calib.py _B, _BP); all 120 (80) scorable ship-bearing units are coastal
    under rule A, so H1 is 5/120 (3/80). E1 calibrates group-wise on the rule-A groups: the coastal group holds every
    unit, so its threshold is the marginal one (5/120, 3/80) and the open-sea group is undefined. Kappa A against B
    with the constant rule-A indicator: p_o = p_e (the coastal share of rule B), so 0."""
    j = world("W20")
    th = as_file(designs("W20")[0])
    got = _s2_file(sec.run_rule_a(token(), j, th, _s2_groups_b(j)))
    for design, (num, den) in (("b", (5, 120)), ("b_prime", (3, 80))):
        h1 = got[design]["h1"]
        assert (h1["num"], h1["den"], h1["smr_coastal"], h1["delta"]) == (num, den, num / den, num / den - .05)
        assert (h1["sided"], h1["B"], h1["seed"], h1["form"], h1["alpha"]) == ("greater", 10_000, 20261129,
                                                                               "marginal", .05)
        assert 0 < h1["p"] <= 1 and h1["label"] == "descriptive, outside Holm"
        e1 = got[design]["e1"]
        assert (e1["form"], e1["alpha"], e1["B"], e1["design"]) == ("groupwise", .05, 10_000, design)
        assert e1["undefined_groups"] == ["open_sea"] and e1["groups"]["open_sea"]["smr"] is None
        c = e1["groups"]["coastal"]
        assert (c["num"], c["den"], c["smr"]) == (num, den, num / den)
    assert got["kappa_a_b"]["kappa"] == 0.0 and got["kappa_a_b"]["n_units"] == 264
    assert got["kappa_b_contour"]["kappa"] == 1.0 and got["kappa_b_contour"]["n_units"] == 252
    assert got["label"] == "descriptive, outside Holm"
    with pytest.raises(xguard.GuardRefused, match="the rule-A numbers"):  # the item asks, not only its engines
        sec.run_rule_a(None, j, th, _s2_groups_b(j))


def test_rule_a_marginal_folds_are_read_not_calibrated_again(s2_small_b):
    """Sheet 5.2 (critics R, S): H1 under (b) and (b') takes the thresholds of thresholds.json; put at -inf there,
    every unit is kept and nothing is missed. E1 calibrates on the rule-A groups and keeps 5/120 and 3/80."""
    j = world("W20")
    th = copy.deepcopy(as_file(designs("W20")[0]))
    keys = (("b", "CFAR", "marginal", .05, "crc"), ("b_prime", "CFAR", "marginal", .05, "crc"))
    for e in th["entries"]:
        if (e["design"], e["screen"], e["form"], e["alpha"], e["method"]) in keys:
            for f in e["folds"]:
                for g in ("open_sea", "coastal"):
                    f[g]["t"] = "-inf"
    got = _s2_file(sec.run_rule_a(token(), j, th, _s2_groups_b(j)))
    assert [(got[d]["h1"]["num"], got[d]["h1"]["den"]) for d in ("b", "b_prime")] == [(0, 120), (0, 80)]
    assert [got[d]["e1"]["groups"]["coastal"]["num"] for d in ("b", "b_prime")] == [5, 3]


def test_rule_a_kappa_a_against_b_counts_every_unit_of_d_and_t(monkeypatch, s2_small_b):
    """S09, S10 (QC9 (a)): kappa A against B over all 264 units of D and T, rule B of the C-X3 scene t05 from its
    groups cache ("not_primary"), so leaving t05 out (mutant S10) or taking its fallback groups gives another number;
    a C-X3 scene without rule B ("unavailable") is counted and named. Per scene beside the pooled kappa; the interval
    from kappa_bootstrap on the blocks of every D and T scene, drawn within the scene, B 10,000."""
    j, inputs = _s2_world_k()
    th = as_file(designs("W20")[0])
    seen = []
    real = sec.kappa_bootstrap

    def boot(token_, a, b, blocks, draws, offsets):
        seen.append((a, b, blocks, draws, offsets))
        return real(token_, a, b, blocks, draws, offsets)

    monkeypatch.setattr(sec, "kappa_bootstrap", boot)
    gb = _s2_groups_b(j, flip=S2_FLIP)[scene_index(j, CX3)][0]
    got = _s2_file(sec.run_rule_a(token(), j, th, _s2_groups_b(j, flip=S2_FLIP)))
    k = got["kappa_a_b"]

    def rule_b(s):
        return gb if s == CX3 else inputs[s]["arrays"]["group"]

    want = _s2_kappa(_s2_pairs(inputs, D + T, rule_b))
    assert k["kappa"] == pytest.approx(want, rel=1e-12, abs=1e-15)
    assert (k["n_units"], k["n_units_unavailable"], k["scenes_unavailable"]) == (264, 0, {})
    assert want != pytest.approx(_s2_kappa(_s2_pairs(inputs, [s for s in D + T if s != CX3], rule_b)), rel=1e-6)
    assert want != pytest.approx(_s2_kappa(_s2_pairs(inputs, D + T, lambda s: inputs[s]["arrays"]["group"])), rel=1e-6)
    assert k["per_scene"][CX3] == pytest.approx(_s2_kappa(_s2_pairs(inputs, [CX3], rule_b)), rel=1e-12)
    assert k["per_scene"]["d0"] == pytest.approx(_s2_kappa(_s2_pairs(inputs, ["d0"], rule_b)), rel=1e-12)
    assert sorted(k["per_scene"]) == sorted(D + T)
    assert (k["B"], k["label"]) == (40, "descriptive, outside Holm") and k["ci"] is not None
    a, b, blocks, draws, offsets = seen[0]
    assert a.size == b.size == 264 and len(blocks) == 22
    assert [sorted(x.size for x in bl) for bl in blocks] == [[2, 10]] * 22
    assert np.array_equal(np.sort(np.concatenate([x for bl in blocks for x in bl])), np.arange(264))
    nb = [len(bl) for bl in blocks]
    assert draws.shape == (40, 44) and all((draws[:, offsets[s]:offsets[s + 1]] < nb[s]).all() for s in range(22))
    assert s2_small_b[0] == (10_000, 20261129)
    seen.clear()
    got = _s2_file(sec.run_rule_a(token(), j, th, _s2_groups_b(j, "unavailable")))
    k = got["kappa_a_b"]
    # the unavailable scenes are keys (a result file may key by T scene ID), each with its units
    assert (k["n_units"], k["n_units_unavailable"], k["scenes_unavailable"]) == (252, 12, {CX3: 12})
    assert k["kappa"] == pytest.approx(_s2_kappa(_s2_pairs(inputs, [s for s in D + T if s != CX3], rule_b)),
                                       rel=1e-12)
    assert CX3 not in k["per_scene"] and seen[0][0].size == 252
    assert [len(bl) for bl in seen[0][2]] == [0 if s == CX3 else 2 for s in D + T]
    for bad in ({}, {scene_index(j, CX3): (gb, "primary")}, {**_s2_groups_b(j), scene_index(j, "t04"): (gb, "x")}):
        with pytest.raises(ValueError, match="C-X3"):
            sec.run_rule_a(token(), j, th, bad)


def test_rule_a_kappa_b_against_the_contour_grouping(s2_small_b):
    """S11 (sheet 5.2): over the units of every non-C-X3 scene with group_contour >= 0; the 12 units of d2 (no contour
    file, -1) are counted; t03 differs in five cells (per scene by a plain loop); t05 never counts."""
    j, inputs = _s2_world_k()
    got = _s2_file(sec.run_rule_a(token(), j, as_file(designs("W20")[0]), _s2_groups_b(j, flip=S2_FLIP)))
    k = got["kappa_b_contour"]
    rest = [s for s in D + T if s != CX3]
    pairs = _s2_pairs(inputs, rest, lambda s: inputs[s]["arrays"]["group_contour"], a_key="group")
    assert (k["n_units"], k["n_units_contour_unavailable"]) == (len(pairs), 12) == (240, 12)
    assert k["kappa"] == pytest.approx(_s2_kappa(pairs), rel=1e-12)
    t03 = _s2_pairs(inputs, ["t03"], lambda s: inputs[s]["arrays"]["group_contour"], a_key="group")
    assert k["per_scene"]["t03"] == pytest.approx(_s2_kappa(t03), rel=1e-12) and _s2_kappa(t03) < 1
    assert k["per_scene"]["d0"] == 1.0 and CX3 not in k["per_scene"] and "d2" not in k["per_scene"]
    assert len(k["per_scene"]) == 20 and k["B"] == 40 and k["label"] == "descriptive, outside Holm"
    assert s2_small_b == [(10_000, 20261129)] * 2  # both kappas ask for B 10,000 (the fixture draws 40)


# ------------------------------------------------------------------ run_cells (exploratory 2; note 2 section 6.12)


S2_HAND_S = np.array([[1.0, 5.0, 2.0, .5], [.2, 3.0, INF, .1], [-INF, 4.0, .3, .4], [.6, .7, 2.5, -INF]])
S2_HAND_SHIPS = ((100, 500), (500, 100), (500, 900), (700, 1300), (900, 100), (1500, 1500), (1000, 1000))


def _s2_hand_table(n_ships=(2, 2, 1, 2), group=(0, 0, 0, 0)):
    """The unit table of the hand scene "h" of note 2 section 10 (2 x 2 units, row-major)."""
    return SimpleNamespace(scenes=("h",), scene=np.zeros(4, np.int64), r=np.array([1, 1, 2, 2]),
                           c=np.array([1, 2, 1, 2]), group=np.array(group), rblock=np.zeros(4, np.int64),
                           n_ships={"ship": np.array(n_ships)})


def _s2_hand_geom():
    """1000 x 1300 pixels, padded to 1600 x 1600 (2 x 2 units): not the default geometry (S24)."""
    return SceneGeometry("h", "public", 1000, 1300, S2_GEO, 32633)


def test_cells_hand_case_of_400_px_cells():
    """S22, S24 (note 2 section 10, design/probes/designer2_exp2_hand.py): cell (3, 3) does not enter, so its ship is
    dropped (1 dropped; n_scorable [2, 1, 1, 1], 5 in all: the plan mutant "cells whose blocks are all in N enter"
    gives 0 and 6); unit scores [5, inf, 4, 2.5]; at t = 1 the SMR is 3.5 / 4, every unit is kept (windows (i) 4),
    and the greedy cover on the 160 px lattice of the padded 1600 x 1600 grid takes 4 windows at (0, 0), (0, 480),
    (480, 0) and (800, 480) (the default geometry raises)."""
    entering = np.ones((4, 4), bool)
    entering[3, 3] = False
    rows, cols = (np.array(x) for x in zip(*S2_HAND_SHIPS))
    args = ({"h": {400: S2_HAND_S}}, {"h": {400: entering}}, {"h": (rows, cols)}, {"h": _s2_hand_geom()})
    units, at, dropped = sec._cells_units(_s2_hand_table(), (0,), 400, *args)
    assert list(at) == [0, 1, 2, 3] and dropped == {0: 1}
    assert list(units.score) == [5.0, INF, 4.0, 2.5] and list(units.n_ships) == [2, 2, 1, 1]
    assert list(units.n_scorable) == [2, 1, 1, 1] and not units.binary
    fold = xcalibrate._fold_from_thresholds(units, "h", (), (0,), given(1.0))
    p = evaluate.summarise_folds(units, [fold])["pooled"]
    assert (p["smr"], p["kept"], p["n_ship_bearing"]) == (0.875, 4, 4)
    kept = entering & (S2_HAND_S >= 1.0)
    assert int(kept.sum()) == 7
    assert sec._cells_cover(kept, 400, _s2_hand_geom()) == [(0, 0), (0, 480), (480, 0), (800, 480)]
    assert sec._cells_windows(_s2_hand_table(), at, units, [fold], 400, *args[:2], args[3]) == 4
    with pytest.raises(IndexError):
        windows.greedy_cover(kept, 400, lattice=160)  # what the default geometry would do
    # group-wise: units 2 and 3 coastal at t = 3 keep cells (0, 0), (0, 1), (1, 1), (0, 2), (1, 2) and (2, 1); by hand
    # the cover takes (0, 0) (3 cells), (0, 480) (2) and (480, 0) (1); one threshold for both groups would add (3, 2)
    table2 = _s2_hand_table(group=(0, 0, 1, 1))
    units2, at2, _ = sec._cells_units(table2, (0,), 400, *args)
    pair = {calibrate.OPEN: given(1.0)[calibrate.OPEN], calibrate.COASTAL: given(3.0)[calibrate.COASTAL]}
    fold2 = xcalibrate._fold_from_thresholds(units2, "h", (), (0,), pair)
    assert sec._cells_windows(table2, at2, units2, [fold2], 400, *args[:2], args[3]) == 3


def test_cells_hand_case_of_160_px_cells():
    """S24 (critic L, M2): four kept 160 px cells around the unit corner: windows (i) 4, windows (ii) 1 at (160, 160);
    an 800 px lattice would take 4."""
    S = np.zeros((10, 10))
    S[4:6, 4:6] = 2.0
    args = ({"h": {160: S}}, {"h": {160: np.ones((10, 10), bool)}}, {"h": (np.zeros(0, int), np.zeros(0, int))},
            {"h": _s2_hand_geom()})
    units, at, dropped = sec._cells_units(_s2_hand_table((0, 0, 0, 0)), (0,), 160, *args)
    assert list(units.score) == [2.0] * 4 and dropped == {0: 0}
    fold = xcalibrate._fold_from_thresholds(units, "h", (), (0,), given(1.0))
    assert evaluate.summarise_folds(units, [fold])["pooled"]["kept"] == 4
    assert sec._cells_cover(S >= 1.0, 160, _s2_hand_geom()) == [(160, 160)]
    assert sec._cells_windows(_s2_hand_table((0, 0, 0, 0)), at, units, [fold], 160, *args[:2], args[3]) == 1
    assert len(windows.greedy_cover(S >= 1.0, 160, _s2_hand_geom().grid(), lattice=800)) == 4


def test_cells_ship_positions_must_give_the_ship_counts_of_the_unit_table():
    """Note 2 section 6.12 check: a ship put into another unit stops the item (IdentityMismatch, exit 3)."""
    rows, cols = (np.array(x) for x in zip(*S2_HAND_SHIPS))
    rows[6], cols[6] = 100, 100  # the ship of unit 3 put into unit 0
    with pytest.raises(sec.IdentityMismatch, match="ship"):
        sec._cells_units(_s2_hand_table(), (0,), 400, {"h": {400: S2_HAND_S}}, {"h": {400: np.ones((4, 4), bool)}},
                         {"h": (rows, cols)}, {"h": _s2_hand_geom()})
    with pytest.raises(ValueError, match="padded"):
        sec._cells_units(_s2_hand_table(), (0,), 400, {"h": {400: S2_HAND_S[:3]}}, {"h": {400: np.ones((3, 4), bool)}},
                         {"h": (rows, cols)}, {"h": _s2_hand_geom()})
    rows, cols = (np.array(x) for x in zip(*S2_HAND_SHIPS))
    for r, c in ((1600, 10), (10, 1600), (-1, 10)):  # outside the padded 1600 x 1600 grid
        rows[6], cols[6] = r, c
        with pytest.raises(ValueError, match="outside the padded grid"):
            sec._cells_units(_s2_hand_table(), (0,), 400, {"h": {400: S2_HAND_S}}, {"h": {400: np.ones((4, 4), bool)}},
                             {"h": (rows, cols)}, {"h": _s2_hand_geom()})
    ships = {"h": tuple(np.array(x) for x in zip(*S2_HAND_SHIPS))}
    units, _, _ = sec._cells_units(_s2_hand_table(), (0,), 400, {"h": {400: S2_HAND_S}},
                                   {"h": {400: np.ones((4, 4), bool)}}, ships, {"h": _s2_hand_geom()})
    with pytest.raises(ValueError, match="method"):
        sec._cells_thresholds(units, np.arange(4), .05, np.array([-np.inf, 1.0]), True, "binomial")


def test_cells_ltt_thresholds_take_the_delta_of_the_rule():
    """DEC33 item 12, rule s5.4 (delta 0.10; review S2-RC-5): 49 open-sea units of one ship each, scores N(3, 2) of
    seed 3, alpha 0.05 on the S-CFAR grid: Hoeffding-Bentkus gives -2.66 at delta 0.10 and -inf at delta 0.05, so a
    wrong delta changes the threshold (in W20 both deltas give the same thresholds)."""
    rng = np.random.default_rng(3)
    n = int(rng.integers(5, 60))
    sc = np.sort(rng.normal(3, 2, n))
    z = np.zeros(n, np.int64)
    units = calibrate.Units(z, sc, z, np.ones(n, np.int64), z, np.arange(n), sc)
    grid, idx = xp2calib._grid("CFAR"), np.arange(n)
    want, other = (calibrate.ltt(*calibrate.atoms(units, idx, calibrate.OPEN), .05, grid, d, binary=False).t
                   for d in (.1, .05))
    assert (n, want, other) == (49, pytest.approx(-2.66, abs=1e-12), -INF)
    assert sec._cells_thresholds(units, idx, .05, grid, True, "ltt")[calibrate.OPEN].t == want
    marginal = sec._cells_thresholds(units, idx, .05, grid, False, "ltt")
    assert marginal[calibrate.OPEN].t == marginal[calibrate.COASTAL].t == want


def _s2_cells_world(cut=None):
    """run_cells inputs of W20 for 400 and 160 px cells: every cell holds the S-CFAR score of its unit (+inf in the
    AK cell), every cell enters, each ship 100 px below and right of its unit's corner; t13 is 1000 x 4800 pixels
    (padded 1600 x 4800). ``cut``: (scene, cell px, (row, col)) of a cell that does not enter."""
    cells, entering, ships, geoms = {}, {}, {}, {}
    for s in D + T:
        v, ship, _, ak = base.cells("W20", s)
        unit = np.where(ak, INF, v)
        geoms[s] = SceneGeometry(s, "public" if s in T else "validation", 1000 if s == "t13" else 1600, 4800, S2_GEO,
                                 32633)
        cells[s] = {c: np.kron(unit, np.ones((800 // c, 800 // c))) for c in (400, 160)}
        entering[s] = {c: np.ones(cells[s][c].shape, bool) for c in (400, 160)}
        r, c = np.nonzero(ship)
        ships[s] = (np.repeat(800 * r + 100, ship[r, c]), np.repeat(800 * c + 100, ship[r, c]))
    if cut:
        entering[cut[0]][cut[1]][cut[2]] = False
    return cells, entering, ships, geoms


#: (design, form, alpha): (misses open sea, coastal, kept open sea, coastal, ship-bearing per group, scenes) of S-CFAR
#: in W20 (tests/test_xp2calib.py W20_CRC: _B and _BP)
S2_CRC = {("b", "groupwise", .05): (2, 2, 102, 102, 60, 22), ("b", "marginal", .05): (0, 5, 104, 99, 60, 22),
          ("b_prime", "groupwise", .05): (1, 1, 67, 67, 40, 14), ("b_prime", "marginal", .05): (0, 3, 68, 65, 40, 14),
          ("b_prime", "groupwise", .02): (0, 0, 84, 84, 40, 14)}


def test_cells_with_the_unit_score_in_every_cell_give_the_primary_numbers(monkeypatch, s2_small_b):
    """S21, S23, S25 (sheet 5.2; DEC33 items 8 and 12): with the unit score in every cell the units are those of S-CFAR,
    so CRC gives the W20 counts of the primary designs, (b) over the 22 scenes of D and T (mutant S23: T only) and (b')
    over T; nothing dropped, n_scorable 120 (80). LTT is Hoeffding-Bentkus in every fold although every ship lies in
    its unit's top cell (the binomial threshold differs in some fold), with "ltt_p_value" and ltt_hb=True. Intervals:
    (b) location_cluster, (b') location_recalibrated_bootstrap, at B 10,000 (no B argument). Windows (ii): with
    every unit kept ((b') group-wise at 0.02) the cover tiles each 2 x 6 scene with 12 windows; in every run the cells
    of a unit are kept together and only with it, so the cover takes one window per kept unit, aligned with it, and
    windows (ii) are windows (i), also where the folds' thresholds differ (review S2-RC-2; mutant: the thresholds of
    the first fold in every scene)."""
    j = world("W20")
    lc, lrb = _s2_calls(monkeypatch, "location_cluster"), _s2_calls(monkeypatch, "location_recalibrated_bootstrap")
    got = _s2_file(sec.run_cells(token(), j, *_s2_cells_world()))
    assert (got["label"], got["cell_lattice"], got["B"]) == ("exploratory 2", 160, 10_000)
    runs = {(x["cell"], x["design"], x["form"], x["method"], x["alpha"]): x for x in got["runs"]}
    assert len(runs) == len(got["runs"]) == 48
    for x in got["runs"]:
        assert (x["windows_ii"], x["windows_ii_per_scene"]) == (x["windows_i"], x["windows_i_per_scene"])
    assert any(len({(f["open_sea"]["t"], f["coastal"]["t"]) for f in x["folds"]}) > 1 for x in got["runs"])
    for cell in (400, 160):
        for (design, form, alpha), (mo, mc, ko, kc, n, scenes) in S2_CRC.items():
            x = runs[cell, design, form, "crc", alpha]
            assert (x["smr_open_sea"], x["smr_coastal"], x["smr"]) == (mo / n, mc / n, (mo + mc) / (2 * n))
            assert (x["windows_i"], x["windows_i_per_scene"]) == (ko + kc, (ko + kc) / scenes)
            assert x["n_eval_scenes"] == scenes
            assert (x["n_ships_dropped"], x["n_scorable"], x["ltt_p_value"]) == (0, 2 * n, None)
            assert set(x["ci"]) == {"smr", "smr_open_sea", "smr_coastal", "windows_per_scene"}
        x = runs[cell, "b_prime", "groupwise", "crc", .02]
        assert (x["windows_ii"], x["windows_ii_per_scene"]) == (168, 12.0)
        assert all(runs[cell, d, f, "ltt", a]["ltt_p_value"] == "hoeffding_bentkus"
                   for d in ("b", "b_prime") for f in ("marginal", "groupwise") for a in rule_v3.ALPHAS)
    assert len(lc) == len(lrb) == 24 and all("B" not in kw for kw in lc + lrb)
    assert sorted(kw["ltt_hb"] for kw in lrb) == [False] * 12 + [True] * 12
    units = xp2calib._units(j, "CFAR", j.scene_sets["T"])
    grid, differs = xp2calib._grid("CFAR"), 0
    for x in (runs[400, "b_prime", "groupwise", "ltt", a] for a in rule_v3.ALPHAS):
        for f, (lid, cal, _) in zip(x["folds"], xcalibrate._holdout_plan(j.location, j.scene_sets["T"])):
            assert f["name"] == f"holdout_{lid:02d}"
            idx = np.flatnonzero(np.isin(units.scene, cal))
            for g, name in xcalibrate.GROUP_NAMES.items():
                atoms = calibrate.atoms(units, idx, g)
                hb = calibrate.ltt(*atoms, x["alpha"], grid, .1, binary=False)
                assert float(f[name]["t"]) == hb.t and f[name]["feasible"] == hb.feasible
                differs += hb.t != calibrate.ltt(*atoms, x["alpha"], grid, .1, binary=True).t
    assert differs > 0
    with pytest.raises(xguard.GuardRefused, match="the cell-size ablation"):  # the item asks, not only its engines
        sec.run_cells(None, j, *_s2_cells_world())


def test_cells_drop_the_ships_of_cells_that_do_not_enter(monkeypatch, s2_small_b):
    """S22 at the item: the ship of d1 cell (0, 0) (unit (0, 0)) sits in a 400 px cell that does not enter: one ship
    dropped from the 400 px runs of design (b) (D and T), none from (b') (T only) and from the 160 px runs; n_scorable
    one less where it is dropped."""
    _s2_calls(monkeypatch, "location_cluster")
    _s2_calls(monkeypatch, "location_recalibrated_bootstrap")
    got = _s2_file(sec.run_cells(token(), world("W20"), *_s2_cells_world(("d1", 400, (0, 0)))))
    for x in got["runs"]:
        n = 120 if x["design"] == "b" else 80
        assert (x["n_ships_dropped"], x["n_scorable"]) == ((1, n - 1) if (x["cell"], x["design"]) == (400, "b")
                                                           else (0, n))
    assert got["n_ships_dropped"] == {"400": {"D_T": 1, "T": 0}, "160": {"D_T": 0, "T": 0}}


def test_s2_identity_checks_stop_the_items(monkeypatch, s2_small_b):
    """Sheet 5.1 (check ks-7): an engine whose point is not the item's own raises IdentityMismatch (exit 3) before
    anything is written: the kappa of kappa_bootstrap, the points of location_cluster (design (b)) and the identity
    thresholds, pooled numbers and p-value name of location_recalibrated_bootstrap (design (b')). Both interval engines
    run at the fixture's B 40; only the named one is changed."""
    j = world("W20")
    th = as_file(designs("W20")[0])
    engines = ("location_cluster", "location_recalibrated_bootstrap")
    for name, what, change in (
            ("kappa_bootstrap", "kappa", lambda r: {**r, "kappa": .5}),
            ("location_cluster", "smr", lambda r: {**r, "smr": {**r["smr"], "point": .5}}),
            ("location_recalibrated_bootstrap", "threshold", lambda r: {**r, "identity": {
                **r["identity"], "thresholds": {k: [v[0] + 1, v[1]] for k, v in r["identity"]["thresholds"].items()}}}),
            ("location_recalibrated_bootstrap", "windows_per_scene", lambda r: {**r, "identity": {
                **r["identity"], "pooled": {**r["identity"]["pooled"], "windows_per_scene": 99.0}}}),
            ("location_recalibrated_bootstrap", "ltt_p_value", lambda r: {**r, "ltt_p_value": (
                "binomial" if r["ltt_p_value"] else None)})):
        with monkeypatch.context() as m:
            for eng in (engines if name in engines else (name,)):
                real = getattr(sec, eng)

                def engine(*a, real=real, eng=eng, change=change, name=name, **kw):
                    res = real(*a, **({**kw, "B": 40} if eng in engines else kw))
                    return change(res) if eng == name else res

                m.setattr(sec, eng, engine)
            with pytest.raises(sec.IdentityMismatch, match=what):
                if name == "kappa_bootstrap":
                    sec.run_rule_a(token(), j, th, _s2_groups_b(j))
                else:
                    sec.run_cells(token(), j, *_s2_cells_world())


# ------------------------------------------------------------------ run_frontier (Fig. 2; critic L)


def _s2_single(t, g, screen="CFAR", sids=T):
    """(kept fraction, SMR or None without a ship-bearing unit) of ``screen`` of world R at one threshold over the
    units of group g of the scenes ``sids``, by a plain loop."""
    kept = n = missed = ship_bearing = 0
    for s in sids:
        scores, ships = table.numbers_r(s)
        for c in range(6):
            v = scores[screen][g, c]
            n += 1
            kept += v >= t
            if ships[g, c] and v != INF:
                ship_bearing += 1
                missed += v < t
    return kept / n, missed / ship_bearing if ship_bearing else None


def test_frontier_is_summarise_at_row_7_the_nominal_thresholds_and_row_9b():
    """Sheet 5.2 (critic S, check ks-16): the S-CFAR curve of each group at the three nominal thresholds (marked
    extra) is the single-threshold kept fraction and SMR over the T units (plain loop); at Pfa 1e-6 it is row 7 of
    table1_rows.json (world R: 82 and 68 of 84 kept); at the threshold of row 9b (design (a), 0.05) it is row 9b (68
    and 82 of 84). No (b') point is tested against the curve."""
    j, _, thresholds, _ = world_r()
    rows = rows_r()
    got = _s2_file(sec.run_frontier(token(), j, rows))
    assert got["name"] == "in-sample single-threshold curve on the T units"
    assert sorted(got["screens"]) == sorted(S2_SCREENS)  # the file sorts its keys
    assert got["screens"]["SEA_O"]["n_eval_scenes"] == 13 and got["screens"]["SEA"]["n_eval_scenes"] == 14
    of_row = {(x["row"], x["alpha"]): x["pooled"] for x in rows["rows"]}
    for g, name in xcalibrate.GROUP_NAMES.items():
        curve = got["screens"]["CFAR"]["groups"][name]
        thr = [float(t) for t in curve["threshold"]]
        assert thr == sorted(thr) and curve["n_units"] == 84
        for pfa in rule_v3.NOMINAL_PFAS:
            i = thr.index(rule_v3.nominal_threshold(pfa))
            assert curve["extra"][i] is True
            assert (curve["kept_fraction"][i], curve["smr"][i]) == _s2_single(rule_v3.nominal_threshold(pfa), g)
        i = thr.index(rule_v3.nominal_threshold(1e-6))
        assert curve["kept_fraction"][i] == (82, 68)[g] / 84 == of_row["7", None][f"kept_fraction_{name}"]
        assert curve["smr"][i] == of_row["7", None][f"smr_{name}"]
        t9b = float(base.entry(thresholds, "a", "CFAR", "groupwise", .05)["folds"][0][name]["t"])
        i = max(k for k, x in enumerate(thr) if x <= t9b)
        assert curve["kept_fraction"][i] == (68, 82)[g] / 84 == of_row["9b", .05][f"kept_fraction_{name}"]
        assert curve["smr"][i] == of_row["9b", .05][f"smr_{name}"] == _s2_single(t9b, g)[1]
    assert not any(any(c["groups"][n]["extra"]) for s, c in got["screens"].items() if s != "CFAR"
                   for n in ("open_sea", "coastal"))
    with pytest.raises(xguard.GuardRefused, match="the frontier file of Fig. 2"):  # the item asks, not only its engines
        sec.run_frontier(None, j, rows)


def test_frontier_of_every_screen_is_a_plain_loop_over_its_t_scenes():
    """Sheet 5.2, critic L (review S2-RC-3): every point of the curve of every screen of a calibrated row and of each
    group is the kept fraction and the SMR at its threshold over the units of that screen on T (on T without the C-X3
    scene t05 for S-SEA-O), by a plain loop (mutant: every curve from the S-CFAR units on the screen's grid)."""
    j, _, _, _ = world_r()
    got = _s2_file(sec.run_frontier(token(), j, rows_r()))
    points = 0
    for screen in S2_SCREENS:
        sids = tuple(s for s in T if s != CX3) if screen == "SEA_O" else T
        for g, name in xcalibrate.GROUP_NAMES.items():
            curve = got["screens"][screen]["groups"][name]
            assert curve["n_units"] == 6 * len(sids) and len(curve["threshold"]) > 1
            for t, kept, smr in zip(curve["threshold"], curve["kept_fraction"], curve["smr"]):
                want_kept, want_smr = _s2_single(float(t), g, screen, sids)
                assert kept == want_kept, (screen, name, t)
                assert smr == (None if want_smr is None else pytest.approx(want_smr, abs=1e-12)), (screen, name, t)
                points += 1
    assert points > 16 * 2


def test_frontier_reads_the_operating_points_of_table1_rows():
    """Sheet 5.2: the calibrated runs at 0.02, 0.05 and 0.10 as table1_rows.json holds them (a changed file gives the
    changed number), each with its design, screen and form."""
    j, _, _, _ = world_r()
    rows = copy.deepcopy(rows_r())
    for x in rows["rows"]:
        if (x["row"], x["alpha"]) == ("9", .05):
            x["pooled"]["kept_fraction_open_sea"] = .123
    got = _s2_file(sec.run_frontier(token(), j, rows))
    points = {(x["row"], x["alpha"]): x for x in got["operating_points"]}
    assert len(points) == 30 and all(a in rule_v3.ALPHAS for _, a in points)
    assert points["9", .05]["kept_fraction_open_sea"] == .123
    assert (points["9b", .1]["design"], points["9b", .1]["screen"], points["8", .02]["form"]) == ("a", "CFAR",
                                                                                                  "marginal")
    want = [y for y in rows["rows"] if (y["row"], y["alpha"]) == ("5", .1)][0]["pooled"]
    assert {k: points["5", .1][k] for k in ("smr_open_sea", "smr_coastal", "kept_fraction_coastal")} == {
        k: want[k] for k in ("smr_open_sea", "smr_coastal", "kept_fraction_coastal")}


@pytest.mark.parametrize("g", [0, 1])
def test_a_group_without_a_unit_is_null_in_the_frontier_and_fig_2_takes_it(g):
    """Every T scene but t00 is C-X3 and every unit of t00 is of group g: S-SEA-O has no unit of the other group. Its
    kept fraction and SMR are null in the file, as in row 4o of table1_rows.json, and fig2 and C8 take the file."""
    inputs = {}
    for s in D + T:
        x = base.scene_numbers("W20", s)
        a = x["arrays"]
        a["f_off"], a["scores"]["SEA_O"], x["cx3"] = a["f_land"], a["scores"]["SEA"], False
        if s in T[1:]:
            a["f_off"], x["cx3"] = None, True
            del a["scores"]["SEA_O"]
        inputs[s] = x
    inputs["t00"]["arrays"]["group"] = np.full((2, 6), g, np.int8)
    j = base.joined(inputs)
    full, empty = (xcalibrate.GROUP_NAMES[k] for k in (g, 1 - g))
    rows = as_file(xp2table.row_metrics(token(), j, as_file(xp2calib.run_designs(token(), j)[0])))
    row_4o = next(x["pooled"] for x in rows["rows"] if (x["row"], x["alpha"]) == ("4o", .05))
    assert row_4o[f"kept_fraction_{empty}"] is None and row_4o[f"smr_{empty}"] is None
    got = _s2_file(sec.run_frontier(token(), j, rows))
    curves = got["screens"]["SEA_O"]["groups"]
    assert got["screens"]["SEA_O"]["n_eval_scenes"] == 1
    assert curves[empty]["n_units"] == 0 and {*curves[empty]["kept_fraction"], *curves[empty]["smr"]} == {None}
    assert curves[full]["n_units"] == 12 and None not in curves[full]["kept_fraction"]
    assert None not in got["screens"]["SEA"]["groups"][empty]["kept_fraction"]
    content = as_file(xp2report.fig2(got, {"secondary_frontier.json": SimpleNamespace(sha256="0" * 64)}))
    xp2report.c8_check(content, "fig2_left")
    assert [s for s in content["series"] if s["kind"] == "curve" and s["y"] and {*s["y"]} == {None}]


def test_the_smr_of_the_frontier_never_passes_1():
    """Three units of five ships: 15 weights of 1/5 add up to more than 3 in floats, and C8 refuses an SMR above 1."""
    u = calibrate.Units(scene=[0, 0, 0], score=[.1, .2, .3], group=[0, 0, 0], n_ships=[5, 5, 5])
    got = sec.frontier(token(), u, np.array([-INF, .15, 1.0]), None)["smr"].tolist()
    assert got == [0, pytest.approx(1 / 3), 1.0] and got[2] <= 1
