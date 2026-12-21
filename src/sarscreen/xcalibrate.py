"""xView3 unit table and calibration designs (ANALYSIS_RULE_v3.md sections 1, 2, 5, 6 and 12 G1).

The version 2.0 calibration library (``sarscreen.calibrate``) is reused unchanged: CRC, Mondrian CRC
and LTT (s5.2 to s5.4), the Units container with its always-kept (AK) handling (s2.5 [A1]), the fold
and keep logic, the pooled design (c) and gate V. This module adds what rule version 3.0 changes:

* the unit table (s1 Unit, Resampling block; s2.3, s2.7; s3; s4): every unit of D and T in canonical
  order (scenes in D order then T order, cells row-major), with its groups (rule B primary, rule A,
  contour grouping), AK and no-sea flags, land fractions, compacted resampling blocks, per-set ship
  counts n_u and the scores of every screen (NaN where a screen is not defined for a scene);
* calibrate.Units for one screen, ship set and grouping (``units_for``);
* designs with explicit scene and location lists (s6): (a) D to T, (b) leave one location out over D
  and T, (b') leave one location out within T, (c) the pooled random split, (d-b) and (d-a)
  location-level CRC (s5.5, AMD2 G16 and G32);
* the location-level CRC feasibility rule (s5.5): n >= ceil(1/alpha) - 1 calibration locations, exact
  arithmetic, checked per alpha, form, fold and group, with no substitute threshold and no keep-all
  numbers where it fails;
* gate G1 in its in-sample form (s12);
* the D-only unit table of phase 1 (``build_d_unit_table``, xview3_dev/INTERFACES.md section 13 item 15): the
  units of D without location IDs, for the quantities that never use locations (C2-X, G1, crops, S-CLS). Its
  Units are ``DOnlyUnits``, which every design function refuses (designs need the final D and T lists).

Scene identity: the ``scene`` field of every Units built here is the UnitTable scene index (0-based
position in D order then T order); version 2.0 synthetic Units use 1..15, and every function takes
explicit scene lists, so both work unchanged. Location maps are ``Mapping[int, int]`` from scene key to
location ID (s1 Locations; ``UnitTable.location_map()``). With every location one scene
(``location = {k: k}``) each design and bootstrap reproduces its version 2.0 counterpart exactly
(s15 test (20); ``tests/test_xcalibrate.py``, ``tests/test_xstats.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import calibrate, evaluate, rule_v3
from .xtypes import DOnlyUnitTable, SceneRecord, UnitTable

OPEN, COASTAL = rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL
GROUP_NAMES = {OPEN: "open_sea", COASTAL: "coastal"}
LOCATION_DUMMY = rule_v3.LOCATION_ID_START  # build_d_unit_table: the stand-in location, replaced by 0 afterwards
if (OPEN, COASTAL) != (calibrate.OPEN, calibrate.COASTAL):  # the v2 group codes are the v3 codes (s3)
    raise RuntimeError("rule_v3 group codes differ from calibrate.OPEN and calibrate.COASTAL")

#: S-CFAR family screen keys (s4: rows 7, 8, 9, 9b and the ablations); only they carry AK (+inf) scores
CFAR_SCREENS = frozenset(rule_v3.CFAR_SCREEN_OF_STATISTIC.values())
#: grouping name -> UnitTable column (s3 rule B primary, s3 rule A secondary, s14 C-X3 contour grouping)
GROUPINGS = {"primary": "group", "rule_a": "group_a", "contour": "group_contour"}
_PER_SCENE_KEYS = frozenset({"unit_mask", "rblock_raw", "group", "group_a", "group_contour", "ak", "no_sea",
                             "f_land", "f_off", "n_ships", "scores"})




@dataclass
class DOnlyUnits(calibrate.Units):
    """calibrate.Units built from a DOnlyUnitTable (``units_for``): identical arrays, marked D-only so that every
    design function refuses them (INTERFACES section 13 item 15). g1_policy accepts them (G1 is D-only, s12)."""


def _refuse_d_only(units, what: str) -> None:
    if isinstance(units, DOnlyUnits):
        raise ValueError(f"{what} refuses D-only units: designs need location IDs and the final D and T lists "
                         "(INTERFACES section 13 item 15)")


# ------------------------------------------------------------------ small checks


def _scene_list(scenes: Sequence[int], what: str = "scenes") -> Tuple[int, ...]:
    """Explicit scene keys as a tuple of Python ints, order kept; duplicates refused."""
    out = tuple(int(k) for k in scenes)
    if len(set(out)) != len(out):
        raise ValueError(f"{what} lists a scene more than once: {out}")
    return out


def _location_of(location: Mapping[int, int], k: int) -> int:
    try:
        lid = location[k]
    except KeyError:
        raise KeyError(f"scene {k} has no location in the location map") from None
    lid = int(lid)
    if lid < rule_v3.LOCATION_ID_START:
        raise ValueError(f"location IDs start at {rule_v3.LOCATION_ID_START} (s1 Locations); scene {k} has {lid}")
    return lid


def _location_array(scene: np.ndarray, location: Mapping[int, int]) -> np.ndarray:
    """Location ID of every entry of a scene-key array (vectorised map)."""
    scene = np.asarray(scene, dtype=np.int64)
    if scene.size == 0:
        return np.empty(0, dtype=np.int64)
    uniq, inv = np.unique(scene, return_inverse=True)
    ids = np.array([_location_of(location, int(k)) for k in uniq], dtype=np.int64)
    return ids[inv]


def _holdout_plan(location: Mapping[int, int], scenes: Sequence[int]) -> List[Tuple[int, tuple, tuple]]:
    """Leave-one-location-out folds over ``scenes`` (s6 b, b', d-b): one fold per location among them,
    ascending ID; (location, calibration scenes, evaluation scenes), scene order of ``scenes`` kept."""
    scenes = _scene_list(scenes)
    loc = [_location_of(location, k) for k in scenes]
    plan = []
    for lid in sorted(set(loc)):
        cal = tuple(k for k, lk in zip(scenes, loc) if lk != lid)
        ev = tuple(k for k, lk in zip(scenes, loc) if lk == lid)
        plan.append((lid, cal, ev))
    return plan


def _fold_from_thresholds(units: calibrate.Units, name: str, cal_scenes: tuple, eval_scenes: tuple,
                          thr: dict) -> calibrate.Fold:
    """calibrate.Fold for given thresholds: keep and miss decisions on all units of the evaluation
    scenes (the body of the version 2.0 fold builder, with the thresholds passed in)."""
    eval_idx = np.nonzero(np.isin(units.scene, eval_scenes))[0]
    sidx, missed = calibrate.ship_missed(units, eval_idx, thr)
    return calibrate.Fold(name, tuple(cal_scenes), tuple(eval_scenes), thr, eval_idx,
                          calibrate.keep_units(units, eval_idx, thr), sidx, missed)


# ------------------------------------------------------------------ unit table (s1, s2, s3, s4)


def sea_score(f_land) -> np.ndarray:
    """S-SEA = 1 - f_land (S-SEA-O = 1 - f_off) rounded to 4 decimals (s4), float64; the one expression of the
    unit-table scores (scene_unit_arrays, from groups.npz) and of the timed row 4 (code round R7; DEC27 item 4)."""
    return np.round(1.0 - np.asarray(f_land, dtype=np.float64), 4)


def scene_unit_arrays(record: SceneRecord, scores: Mapping[str, np.ndarray]) -> Dict[str, object]:
    """Adapter from a finished SceneRecord to the per_scene dict of ``build_unit_table``.

    Groups, AK and no-sea flags, land fractions and ship counts come from the record (s3, s2.3 and
    s2.7 for every ship set of ``rule_v3.SHIP_SETS``). Scores derived here: the S-CFAR family from
    ``record.cfar.scores`` (s4), S-SEA = 1 - f_land, S-SEA-O = 1 - f_off unless the scene is C-X3
    (f_off None; s4 S-SEA-O, s14 C-X3), S-ORACLE = n_u of the primary ship set (s4). Both land fractions are
    counts of 2,500 blocks, so the two sea scores are multiples of 0.0004: rounded to 4 decimals, each is the float
    nearest to its exact value, and its comparison with the grid of 0.001 (s5.1) is exact (DEC27 item 4; the cache
    sea.npz keeps the unrounded value and no calibration reads it). ``scores`` adds
    the screens computed elsewhere (S-CLS, S-DET); a key that is also derived must carry the same
    values (NaN equal to NaN), so nothing is overridden silently."""
    for name in ("groups", "cfar", "labels"):
        if getattr(record, name) is None:
            raise ValueError(f"scene {record.geometry.scene_id}: record.{name} is missing; the unit table "
                             "needs groups, CFAR flags and labels")
    v, g, cf, lab = record.validity, record.groups, record.cfar, record.labels
    missing = [s for s in rule_v3.SHIP_SETS if s not in lab.counts]
    if missing:
        raise ValueError(f"scene {record.geometry.scene_id}: labels lack the ship sets {missing}")
    n_ships = {s: np.asarray(lab.counts[s]) for s in rule_v3.SHIP_SETS}
    derived: Dict[str, np.ndarray] = {k: np.asarray(a, dtype=np.float64) for k, a in cf.scores.items()}
    derived["SEA"] = sea_score(g.f_land)
    if g.f_off is not None:
        derived["SEA_O"] = sea_score(g.f_off)
    derived["ORACLE"] = n_ships["ship"].astype(np.float64)
    for key, arr in scores.items():
        a = np.asarray(arr, dtype=np.float64)
        if key in derived and not np.array_equal(a, derived[key], equal_nan=True):
            raise ValueError(f"scene {record.geometry.scene_id}: score {key!r} given and derived with different values")
        derived[key] = a
    return {
        "unit_mask": v.unit_mask, "rblock_raw": v.rblock_raw,
        "group": g.group, "group_a": g.group_a, "group_contour": g.group_contour,
        "ak": cf.ak, "no_sea": cf.no_sea, "f_land": g.f_land, "f_off": g.f_off,
        "n_ships": n_ships, "scores": derived,
    }


def _resampling_blocks_raw(R: int, C: int) -> np.ndarray:
    """s1 Resampling block: raw ID ((r - 1) // 5) * ceil(C / 5) + (c - 1) // 5 of every cell (R, C)."""
    w = rule_v3.RESAMPLING_BLOCK_CELLS
    ii, jj = np.meshgrid(np.arange(R), np.arange(C), indexing="ij")
    return (ii // w) * (-(-C // w)) + jj // w


def _codes(a: np.ndarray, what: str, sid: str, allow_missing: bool = False) -> np.ndarray:
    a = np.asarray(a)
    ok = (OPEN, COASTAL, -1) if allow_missing else (OPEN, COASTAL)
    if not np.isin(a, ok).all():
        raise ValueError(f"scene {sid}: {what} holds codes outside {ok}")
    return a.astype(np.int8)


def build_unit_table(scenes: Sequence[str], scene_split: Sequence[str], scene_set: Sequence[str],
                     per_scene: Mapping[str, Mapping[str, object]], locations: Mapping[str, int],
                     regions: Mapping[str, str], cx3: Mapping[str, bool]) -> UnitTable:
    """Pure. All units of D and T in canonical order (s1): scenes as listed (D in D order, then T in T
    order), units = the cells of ``unit_mask`` (s1 Unit), row-major within a scene.

    per_scene[id] keys: "unit_mask" bool (R, C), "rblock_raw" int (R, C), "group", "group_a" int8 (R, C),
    "group_contour" int8 (R, C) or None, "ak", "no_sea" bool (R, C), "f_land" float64 (R, C), "f_off"
    float64 (R, C) or None, "n_ships" {set: (R, C)} for exactly the sets of ``rule_v3.SHIP_SETS``, and
    "scores" {screen: float64 (R, C)} with keys of ``rule_v3.SCREEN_GRID``.

    Checks (each a ValueError): D scenes are validation scenes and T scenes public ones, every D before
    every T (s1); every array has the scene's (R, C); "rblock_raw" equals the s1 formula; group codes are
    0 (open sea) or 1 (coastal), -1 only in "group_contour" where unavailable (None); f_off is None
    exactly for C-X3 scenes (s14 C-X3: f_off is unavailable); ship counts are non-negative with the s2.7
    nesting ship <= object, ship <= ship_low, manual <= ship; no unit is both AK and no-sea (s3);
    S-CFAR family scores are +inf exactly at AK units and -inf exactly at no-sea units (s4 cell score),
    other screens never +inf (calibrate.Units reads +inf as AK); S-ORACLE equals n_u; a score is defined
    (not NaN) at every unit of a scene or at none.

    Resampling blocks are compacted per scene: the raw IDs that hold a unit, ascending, become
    0..nb_k - 1 (s1: "the resampling blocks of a scene are those that hold at least one unit")."""
    scenes = tuple(str(s) for s in scenes)
    scene_split = tuple(str(s) for s in scene_split)
    scene_set = tuple(str(s) for s in scene_set)
    n = len(scenes)
    if len(scene_split) != n or len(scene_set) != n:
        raise ValueError("scenes, scene_split and scene_set must have equal length")
    if len(set(scenes)) != n:
        raise ValueError("scene IDs must be unique")
    for sid, sp, st in zip(scenes, scene_split, scene_set):
        if st not in ("D", "T"):
            raise ValueError(f"scene {sid}: set {st!r} is not 'D' or 'T'")
        if sp != (rule_v3.D_SPLIT if st == "D" else rule_v3.T_SPLIT):
            raise ValueError(f"scene {sid}: a {st} scene must come from the "
                             f"{rule_v3.D_SPLIT if st == 'D' else rule_v3.T_SPLIT} split, not {sp!r} (s1)")
    if "D" in scene_set and "T" in scene_set and max(i for i, s in enumerate(scene_set) if s == "D") > \
            min(i for i, s in enumerate(scene_set) if s == "T"):
        raise ValueError("canonical order is D in D order, then T in T order (s1)")
    extra = set(per_scene) - set(scenes)
    if extra:
        raise ValueError(f"per_scene holds scenes not in the list: {sorted(extra)}")

    loc_ids = np.empty(n, dtype=np.int64)
    cx3_arr = np.zeros(n, dtype=bool)
    region_t = []
    for k, sid in enumerate(scenes):
        if sid not in locations or sid not in regions or sid not in cx3:
            raise ValueError(f"scene {sid}: location, region and C-X3 status are required")
        loc_ids[k] = int(locations[sid])
        if loc_ids[k] < rule_v3.LOCATION_ID_START:
            raise ValueError(f"scene {sid}: location IDs start at {rule_v3.LOCATION_ID_START} (s1 Locations)")
        region_t.append(str(regions[sid]))
        cx3_arr[k] = bool(cx3[sid])

    cols: Dict[str, list] = {c: [] for c in ("scene", "r", "c", "group", "group_a", "group_contour", "ak",
                                             "no_sea", "f_land", "f_off", "rblock_raw", "rblock")}
    ships: Dict[str, list] = {s: [] for s in rule_v3.SHIP_SETS}
    score_keys = sorted({key for sid in scenes for key in per_scene[sid]["scores"]})
    for key in score_keys:
        if key not in rule_v3.SCREEN_GRID:
            raise ValueError(f"unknown screen key {key!r}; keys are those of rule_v3.SCREEN_GRID")
    score_cols: Dict[str, list] = {key: [] for key in score_keys}

    for k, sid in enumerate(scenes):
        if sid not in per_scene:
            raise ValueError(f"scene {sid}: no per_scene arrays")
        d = per_scene[sid]
        unknown = set(d) - _PER_SCENE_KEYS
        if unknown:
            raise ValueError(f"scene {sid}: unknown per_scene keys {sorted(unknown)}")
        um = np.asarray(d["unit_mask"])
        if um.ndim != 2 or um.dtype != bool:
            raise ValueError(f"scene {sid}: unit_mask must be a 2-D bool array")
        R, C = um.shape
        rr, cc = np.nonzero(um)  # row-major (C order)

        def cell(name, arr=None):
            a = np.asarray(d[name] if arr is None else arr)
            if a.shape != (R, C):
                raise ValueError(f"scene {sid}: {name} has shape {a.shape}, expected {(R, C)}")
            return a[rr, cc]

        raw = np.asarray(d["rblock_raw"])
        if raw.shape != (R, C) or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"scene {sid}: rblock_raw must be an integer (R, C) array")
        if not np.array_equal(raw, _resampling_blocks_raw(R, C)):
            raise ValueError(f"scene {sid}: rblock_raw differs from the s1 resampling-block formula")
        raw_u = raw[rr, cc].astype(np.int32)
        _, compact = np.unique(raw_u, return_inverse=True)

        grp = _codes(cell("group"), "group", sid)
        grp_a = _codes(cell("group_a"), "group_a", sid)
        if d["group_contour"] is None:
            grp_c = np.full(rr.size, -1, dtype=np.int8)
        else:
            grp_c = _codes(cell("group_contour"), "group_contour", sid)
        ak = cell("ak")
        no_sea = cell("no_sea")
        if ak.dtype != bool or no_sea.dtype != bool:
            raise ValueError(f"scene {sid}: ak and no_sea must be bool")
        if (ak & no_sea).any():
            raise ValueError(f"scene {sid}: a unit cannot be AK and no-sea (s3: AK needs n_sea > 0)")
        f_land = cell("f_land").astype(np.float64)
        if not np.all((f_land >= 0) & (f_land <= 1)):
            raise ValueError(f"scene {sid}: f_land outside [0, 1]")
        if d["f_off"] is None:
            if not cx3_arr[k]:
                raise ValueError(f"scene {sid}: f_off is missing but the scene is not a C-X3 scene")
            f_off = np.full(rr.size, np.nan)
        else:
            if cx3_arr[k]:
                raise ValueError(f"scene {sid}: a C-X3 scene has no f_off (s14 C-X3)")
            f_off = cell("f_off").astype(np.float64)
            if not np.all((f_off >= 0) & (f_off <= 1)):
                raise ValueError(f"scene {sid}: f_off outside [0, 1]")

        ns = d["n_ships"]
        if set(ns) != set(rule_v3.SHIP_SETS):
            raise ValueError(f"scene {sid}: n_ships keys {sorted(ns)} differ from {rule_v3.SHIP_SETS}")
        counts = {}
        for s in rule_v3.SHIP_SETS:
            a = np.asarray(ns[s])
            if not np.issubdtype(a.dtype, np.integer):
                raise ValueError(f"scene {sid}: n_ships[{s!r}] must be integer counts")
            a = cell(f"n_ships[{s}]", a).astype(np.int64)
            if (a < 0).any():
                raise ValueError(f"scene {sid}: negative ship counts in {s!r}")
            counts[s] = a
        if (counts["ship"] > counts["object"]).any() or (counts["ship"] > counts["ship_low"]).any() \
                or (counts["manual"] > counts["ship"]).any():
            raise ValueError(f"scene {sid}: ship-set counts break the s2.7 nesting "
                             "(ship <= object, ship <= ship_low, manual <= ship)")

        for key in score_keys:
            if key in d["scores"]:
                s_u = cell(f"scores[{key}]", d["scores"][key]).astype(np.float64)
            else:
                s_u = np.full(rr.size, np.nan)
            nan = np.isnan(s_u)
            if nan.any() and not nan.all():
                raise ValueError(f"scene {sid}: score {key!r} is defined at some units and not at others")
            if not nan.any():
                if key in CFAR_SCREENS:
                    if not np.array_equal(np.isposinf(s_u), ak) or not np.array_equal(np.isneginf(s_u), no_sea):
                        raise ValueError(f"scene {sid}: S-CFAR score {key!r} is not +inf exactly at AK units "
                                         "and -inf exactly at no-sea units (s4)")
                elif np.isposinf(s_u).any():
                    raise ValueError(f"scene {sid}: +inf marks AK units, which only the S-CFAR family has (s3); "
                                     f"score {key!r} has +inf")
                if key == "ORACLE" and not np.array_equal(s_u, counts["ship"].astype(np.float64)):
                    raise ValueError(f"scene {sid}: S-ORACLE must equal n_u (s4)")
            score_cols[key].append(s_u)

        cols["scene"].append(np.full(rr.size, k, dtype=np.int64))
        cols["r"].append((rr + 1).astype(np.int32))
        cols["c"].append((cc + 1).astype(np.int32))
        cols["group"].append(grp)
        cols["group_a"].append(grp_a)
        cols["group_contour"].append(grp_c)
        cols["ak"].append(ak)
        cols["no_sea"].append(no_sea)
        cols["f_land"].append(f_land)
        cols["f_off"].append(f_off)
        cols["rblock_raw"].append(raw_u)
        cols["rblock"].append(compact.astype(np.int64))
        for s in rule_v3.SHIP_SETS:
            ships[s].append(counts[s])

    dtypes = {"scene": np.int64, "r": np.int32, "c": np.int32, "group": np.int8, "group_a": np.int8,
              "group_contour": np.int8, "ak": bool, "no_sea": bool, "f_land": np.float64, "f_off": np.float64,
              "rblock_raw": np.int32, "rblock": np.int64}

    def cat(parts, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.empty(0, dtype=dtype)

    return UnitTable(
        scenes=scenes, scene_split=scene_split, scene_set=scene_set, location_of_scene=loc_ids,
        region_of_scene=tuple(region_t), cx3_of_scene=cx3_arr,
        **{c: cat(cols[c], dtypes[c]) for c in dtypes},
        n_ships={s: cat(ships[s], np.int64) for s in rule_v3.SHIP_SETS},
        scores={key: cat(score_cols[key], np.float64) for key in score_keys},
    )


def build_d_unit_table(scenes: Sequence[str], per_scene: Mapping[str, Mapping[str, object]],
                       regions: Mapping[str, str], cx3: Mapping[str, bool]) -> DOnlyUnitTable:
    """Pure. The units of D alone, without location IDs (phase 1; INTERFACES section 13 item 15): every field
    equals ``build_unit_table(scenes, ["validation"] * n, ["D"] * n, per_scene, locations, regions, cx3)``
    for any valid locations, with all its checks, except ``location_of_scene``, which is 0 for every scene.
    ``units_for`` gives DOnlyUnits on it, which every design function refuses; g1_policy accepts them."""
    scenes = tuple(str(s) for s in scenes)
    t = build_unit_table(scenes, [rule_v3.D_SPLIT] * len(scenes), ["D"] * len(scenes), per_scene,
                         {s: LOCATION_DUMMY for s in scenes}, regions, cx3)
    fields = {f: getattr(t, f) for f in t.__dataclass_fields__}
    fields["location_of_scene"] = np.zeros(len(scenes), dtype=np.int64)
    return DOnlyUnitTable(**fields)


def units_for(table: UnitTable, screen: str, *, ship_set: str = "ship", grouping: str = "primary",
              scenes: Optional[Sequence[int]] = None, exclude_cx3: bool = False
              ) -> Tuple[calibrate.Units, np.ndarray]:
    """(calibrate.Units(scene=table.scene, score, group, n_ships[ship_set], block=table.rblock), rows).

    rows = int64 table indices kept, in table (canonical) order: the units of ``scenes`` (all scenes if
    None), minus C-X3 scenes if ``exclude_cx3`` (row 4o, s4 S-SEA-O), minus, when ``scenes`` is None,
    the scenes where the screen is not defined (whole-scene NaN, for example a learned screen outside
    its scenes). With an explicit ``scenes`` list a NaN score on a selected unit raises, so a requested
    scene can never drop out silently; a score defined on part of a scene always raises.

    grouping "primary" (rule B, or the C-X3 fallback), "rule_a" (s3 secondary rule A) or "contour"
    (s14 C-X3 contour grouping; units without a contour file, -1, are refused). ship_set selects n_u
    (s2.7: "ship" primary; "object", "ship_low", "manual" for the secondary losses, which evaluate the
    primary thresholds; see ``reevaluate_folds``)."""
    if screen not in table.scores:
        raise KeyError(f"screen {screen!r} is not in the unit table")
    if ship_set not in table.n_ships:
        raise KeyError(f"ship set {ship_set!r} is not in the unit table")
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {tuple(GROUPINGS)}")
    score = np.asarray(table.scores[screen], dtype=np.float64)
    sel = np.ones(table.n_units, dtype=bool)
    if scenes is not None:
        scenes = _scene_list(scenes)
        bad = [k for k in scenes if not 0 <= k < table.n_scenes]
        if bad:
            raise ValueError(f"scene indices {bad} are outside the table (0..{table.n_scenes - 1})")
        sel &= np.isin(table.scene, scenes)
    if exclude_cx3:
        sel &= ~np.asarray(table.cx3_of_scene, dtype=bool)[table.scene]
    nan = np.isnan(score)
    n_nan = np.bincount(table.scene[sel & nan], minlength=table.n_scenes)
    n_sel = np.bincount(table.scene[sel], minlength=table.n_scenes)
    partial = np.nonzero((n_nan > 0) & (n_nan < n_sel))[0]
    if partial.size:
        raise ValueError(f"score {screen!r} is defined on part of scenes {partial.tolist()}")
    if scenes is not None:
        if (sel & nan).any():
            raise ValueError(f"score {screen!r} is not defined on requested scenes "
                             f"{np.unique(table.scene[sel & nan]).tolist()}")
    else:
        sel &= ~nan
    rows = np.nonzero(sel)[0].astype(np.int64)
    grp = np.asarray(getattr(table, GROUPINGS[grouping]))[rows]
    if (grp < 0).any():
        raise ValueError(f"grouping {grouping!r} is unavailable (-1) for scenes "
                         f"{np.unique(table.scene[rows][grp < 0]).tolist()}")
    cls = DOnlyUnits if isinstance(table, DOnlyUnitTable) else calibrate.Units
    units = cls(table.scene[rows], score[rows], grp.astype(np.int64),
                np.asarray(table.n_ships[ship_set])[rows], block=np.asarray(table.rblock)[rows])
    return units, rows


def reevaluate_folds(units: calibrate.Units, folds: Sequence[calibrate.Fold]) -> List[calibrate.Fold]:
    """The folds' thresholds evaluated with another ship set (s2.7 secondary losses, AMD2 G10: they
    evaluate the thresholds calibrated with the primary loss; nothing is recalibrated). ``units`` must
    be the Units of the same screen, grouping and rows as the folds' (``units_for`` with another
    ``ship_set``); a different keep decision on any evaluation unit means the rows differ and raises."""
    _refuse_d_only(units, "reevaluate_folds")
    out = []
    for f in folds:
        eval_idx = np.asarray(f.eval_idx)
        if eval_idx.size and (eval_idx.max() >= units.n or not np.isin(units.scene[eval_idx], f.eval_scenes).all()):
            raise ValueError(f"fold {f.name}: units do not align with the fold's evaluation units")
        keep = calibrate.keep_units(units, eval_idx, f.thresholds)
        if not np.array_equal(keep, f.keep):
            raise ValueError(f"fold {f.name}: keep decisions differ; units are not the fold's rows")
        sidx, missed = calibrate.ship_missed(units, eval_idx, f.thresholds)
        out.append(calibrate.Fold(f.name, f.cal_scenes, f.eval_scenes, f.thresholds, eval_idx, keep, sidx, missed))
    return out


# ------------------------------------------------------------------ designs (s6)


def design_a(units: calibrate.Units, alpha: float, grid: np.ndarray, groupwise: bool,
             cal_scenes: Sequence[int], eval_scenes: Sequence[int], method: str = "crc",
             delta: float = rule_v3.LTT_DELTA) -> List[calibrate.Fold]:
    """(a) D to T (rows 9b; the half-split S-CLS with cal_scenes = D2): calibrate on the (scorable)
    ship-bearing units of ``cal_scenes``, evaluate all units of ``eval_scenes`` (s6).
    calibrate.design_official with explicit, disjoint lists."""
    _refuse_d_only(units, "design (a)")
    cal = _scene_list(cal_scenes, "cal_scenes")
    ev = _scene_list(eval_scenes, "eval_scenes")
    if not cal or not ev:
        raise ValueError("design (a) needs calibration and evaluation scenes")
    if set(cal) & set(ev):
        raise ValueError("calibration and evaluation scenes overlap")
    return calibrate.design_official(units, alpha, grid, groupwise, method, delta, cal_scenes=cal, eval_scenes=ev)


def design_location_out(units: calibrate.Units, location: Mapping[int, int], scenes: Sequence[int],
                        alpha: float, grid: np.ndarray, groupwise: bool, method: str = "crc",
                        delta: float = rule_v3.LTT_DELTA, scene_level: bool = False
                        ) -> List[calibrate.Fold]:
    """(b) scenes = D and T (LOLO); (b') scenes = T (LOTSO by location) (s6, s10 [A2]).

    One fold per location among ``scenes``, ascending ID, named f"holdout_{l:02d}": thresholds from
    calibrate.calibrate on the units of the other locations' scenes in ``scenes`` (their scorable
    ship-bearing units, s5.2 [A1]), applied to all units of l's scenes (calibrate.keep_units,
    calibrate.ship_missed). A location with no calibration units elsewhere gets t = -inf (keep all,
    reported infeasible, s5.3). scene_level=True is the version 2.0 scene-level CRC (kept for the
    test (20) equality; location-level CRC is ``design_d_b``). With location = {k: k} this equals
    calibrate.design_leave_one_out(units, scenes, ...) (test (20))."""
    _refuse_d_only(units, "design (b)")
    folds = []
    for lid, cal, ev in _holdout_plan(location, scenes):
        cal_idx = np.nonzero(np.isin(units.scene, cal))[0]
        thr = calibrate.calibrate(units, cal_idx, alpha, grid, groupwise, method, delta, scene_level)
        folds.append(_fold_from_thresholds(units, f"holdout_{lid:02d}", cal, ev, thr))
    return folds


def design_c(units: calibrate.Units, alpha: float, grid: np.ndarray, groupwise: bool,
             seeds: Sequence[int] = rule_v3.POOLED_SEEDS, method: str = "crc",
             delta: float = rule_v3.LTT_DELTA) -> List[dict]:
    """(c) pooled random split (s6): for each seed, a simple random half of all units of D and T
    calibrates (its scorable ship-bearing units) and the other half is evaluated
    (calibrate.design_pooled, seeds 0..199 by default). ``units`` must hold the units of D and T in
    canonical order (scene key non-decreasing), because the split permutes unit positions. Gate V:
    ``gate_v`` on the returned summaries."""
    _refuse_d_only(units, "design (c)")
    if units.n and np.any(np.diff(units.scene) < 0):
        raise ValueError("design (c) needs the units in canonical order (scene-major, as units_for gives them)")
    seeds = tuple(int(s) for s in seeds)
    return calibrate.design_pooled(units, alpha, grid, groupwise, n_splits=len(seeds), method=method,
                                   delta=delta, seeds=seeds)


def gate_v(split_summaries: List[dict], alpha: float, groupwise: bool) -> dict:
    """Gate V (s12): mean SMR over the design (c) splits <= alpha + 2 MC SE, gated on the quantities
    the calibration guarantees (calibrate.validity_check with an explicit ``groupwise``)."""
    return calibrate.validity_check(split_summaries, alpha, groupwise=bool(groupwise))


# ------------------------------------------------------------------ location-level CRC (s5.5, design d)


def location_units(units: calibrate.Units, location: Mapping[int, int]) -> calibrate.Units:
    """Copy whose scene field holds location IDs (scores, groups, ships, blocks unchanged), for
    calibrate.calibrate(..., scene_level=True) = location-level CRC of s5.5: each calibration
    location's loss is the mean of L_u over its scorable ship-bearing units (of group g for the
    group-wise form), and n counts the locations that hold such a unit."""
    _refuse_d_only(units, "location_units")
    return calibrate.Units(_location_array(units.scene, location), units.score, units.group, units.n_ships,
                           units.block, units.ship_unit, units.ship_score)


def location_crc_feasible(n: int, alpha: float) -> bool:
    """s5.5: CRC at level alpha needs n >= ceil(1/alpha) - 1 calibration locations (49, 19 and 9 at
    alpha = 0.02, 0.05 and 0.10), exact arithmetic on alpha as written (rule_v3.location_crc_min_n).
    Equivalent to the CRC condition (n + 1) alpha >= 1 of s5.2 in exact arithmetic (n integer)."""
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    n = int(n)
    ok = n >= rule_v3.location_crc_min_n(alpha)
    if ok != ((n + 1) * Fraction(str(alpha)) >= 1):  # the two forms of s5.5 and s5.2 cannot disagree
        raise RuntimeError(f"feasibility forms disagree at n={n}, alpha={alpha}")
    return bool(ok)


@dataclass
class LocationFold:
    """One fold of design (d) (s5.5). ``fold`` holds the thresholds as calibrate.crc gives them (t = -inf
    where infeasible); ``n`` the calibration locations per form and group (key None for the marginal
    form, the group code for the group-wise form); ``feasible`` the s5.5 rule per key. An infeasible
    case is reported as "infeasible with n locations" and never with keep-all numbers
    (``summarise_location_folds``)."""

    fold: calibrate.Fold
    n: Dict[Optional[int], int]
    feasible: Dict[Optional[int], bool]

    def status(self, key: Optional[int]) -> str:
        """"feasible" or "infeasible with n locations" for a form key (None or a group code)."""
        return "feasible" if self.feasible[key] else f"infeasible with {self.n[key]} locations"


def _location_fold(units: calibrate.Units, lu: calibrate.Units, name: str, cal: tuple, ev: tuple,
                   alpha: float, grid: np.ndarray, groupwise: bool) -> LocationFold:
    cal_idx = np.nonzero(np.isin(units.scene, cal))[0]
    thr = calibrate.calibrate(lu, cal_idx, alpha, grid, groupwise, "crc", scene_level=True)
    keys = (OPEN, COASTAL) if groupwise else (None,)
    n = {g: int(thr[OPEN if g is None else g].n) for g in keys}  # = calibrate.atoms(lu, cal_idx, g, True)[2]
    feasible = {g: location_crc_feasible(n[g], alpha) for g in keys}
    for g in keys:
        if feasible[g] != bool(thr[OPEN if g is None else g].feasible):
            raise RuntimeError(f"{name}: calibrate.crc feasibility disagrees with the s5.5 rule (n={n[g]})")
    return LocationFold(_fold_from_thresholds(units, name, cal, ev, thr), n, feasible)


def design_d_b(units: calibrate.Units, location: Mapping[int, int], scenes: Sequence[int],
               alpha: float, grid: np.ndarray, groupwise: bool) -> List[LocationFold]:
    """(d-b) location-level CRC, leave one location out over D and T (s5.5, s6; CRC only, AMD2 G32).
    One fold per location among ``scenes``, ascending ID, named f"holdout_{l:02d}"; n = the other
    locations with a scorable ship-bearing unit (of the group). Feasibility per fold and group. With
    location = {k: k} the folds equal calibrate.design_leave_one_out(units, scenes, alpha, grid,
    groupwise, "crc", scene_level=True) (test (20))."""
    _refuse_d_only(units, "design (d-b)")
    lu = location_units(units, location)
    return [_location_fold(units, lu, f"holdout_{lid:02d}", cal, ev, alpha, grid, groupwise)
            for lid, cal, ev in _holdout_plan(location, scenes)]


def design_d_a(units: calibrate.Units, location: Mapping[int, int], cal_scenes: Sequence[int],
               eval_scenes: Sequence[int], alpha: float, grid: np.ndarray,
               groupwise: bool) -> List[LocationFold]:
    """(d-a) location-level CRC, D to T (s5.5, s6): n = locations with a scorable ship-bearing unit in
    ``cal_scenes`` (a location's loss uses only its calibration scenes); all units of ``eval_scenes``
    are evaluated. One fold named "d_to_t"."""
    _refuse_d_only(units, "design (d-a)")
    cal = _scene_list(cal_scenes, "cal_scenes")
    ev = _scene_list(eval_scenes, "eval_scenes")
    if not cal or not ev:
        raise ValueError("design (d-a) needs calibration and evaluation scenes")
    if set(cal) & set(ev):
        raise ValueError("calibration and evaluation scenes overlap")
    for k in cal + ev:
        _location_of(location, k)
    return [_location_fold(units, location_units(units, location), "d_to_t", cal, ev, alpha, grid, groupwise)]


def _pool(units: calibrate.Units, folds: Sequence[calibrate.Fold], group: Optional[int]) -> dict:
    """Pooled ratio SMR (sum of L_u / number of scorable ship-bearing units, as in E1) and kept fraction
    over the evaluation units of ``folds`` (of ``group``; None = all units)."""
    num, den, kept, n_units, n_ak = 0.0, 0, 0, 0, 0
    for f in folds:
        uids, L = evaluate.unit_losses(units, f.ship_idx, f.missed)
        m = np.ones(uids.size, bool) if group is None else units.group[uids] == group
        num += float(L[m].sum())
        den += int(m.sum())
        ge = np.ones(f.eval_idx.size, bool) if group is None else units.group[f.eval_idx] == group
        kept += int(np.asarray(f.keep)[ge].sum())
        n_units += int(ge.sum())
        n_ak += int(units.ak[f.eval_idx][ge].sum())
    return {"smr": num / den if den else None, "smr_num": num, "n_scorable_ship_bearing": den,
            "kept_fraction": kept / n_units if n_units else None, "kept": kept, "n_units": n_units, "n_ak": n_ak}


def summarise_location_folds(units: calibrate.Units, folds: Sequence[LocationFold],
                             groupwise: bool) -> dict:
    """s5.5 design (d) summary at one alpha.

    Per group (open sea, coastal): the pooled ratio SMR and kept fraction over the folds where the
    group is feasible (the fold for the marginal form, the group in that fold for the group-wise
    form), with "k of m folds feasible". "all": the same over all units, pooled over the folds where
    every needed threshold is feasible (s5.5: "quantities that need an infeasible group (such as the
    kept fraction over all units) are not reported for that fold"). Per fold: thresholds and numbers
    only where feasible, otherwise only the status "infeasible with n locations" (no substitute
    threshold, no keep-all numbers)."""
    _refuse_d_only(units, "summarise_location_folds")
    keys = (OPEN, COASTAL) if groupwise else (None,)
    for lf in folds:
        if tuple(lf.n) != keys or tuple(lf.feasible) != keys:
            raise ValueError(f"fold {lf.fold.name} is not of the {'group-wise' if groupwise else 'marginal'} form")

    def key_of(g):
        return g if groupwise else None

    m = len(folds)
    out: dict = {"groupwise": bool(groupwise), "n_folds": m, "groups": {}, "folds": []}
    for g, name in GROUP_NAMES.items():
        ok = [lf for lf in folds if lf.feasible[key_of(g)]]
        entry = {"n_feasible": len(ok), "n_folds": m, "feasible_text": f"{len(ok)} of {m} folds feasible",
                 "feasible_folds": [lf.fold.name for lf in ok]}
        entry.update(_pool(units, [lf.fold for lf in ok], g))
        out["groups"][name] = entry
    ok_all = [lf for lf in folds if all(lf.feasible.values())]
    out["all"] = {"n_feasible": len(ok_all), "n_folds": m, "feasible_text": f"{len(ok_all)} of {m} folds feasible",
                  "feasible_folds": [lf.fold.name for lf in ok_all]}
    out["all"].update(_pool(units, [lf.fold for lf in ok_all], None))
    for lf in folds:
        f = lf.fold
        row: dict = {"fold": f.name, "eval_scenes": list(f.eval_scenes),
                     "n_locations": {("marginal" if k is None else GROUP_NAMES[k]): v for k, v in lf.n.items()},
                     "status": {("marginal" if k is None else GROUP_NAMES[k]): lf.status(k) for k in keys}}
        for g, name in GROUP_NAMES.items():
            k = key_of(g)
            if lf.feasible[k]:
                row[name] = {"threshold": f.thresholds[g].t, **_pool(units, [f], g)}
            else:
                row[name] = {"status": lf.status(k)}
        if all(lf.feasible.values()):
            row["all"] = _pool(units, [f], None)
        else:
            bad = [k for k in keys if not lf.feasible[k]]
            row["all"] = {"status": "not reported: needs " + ", ".join(
                ("the marginal threshold" if k is None else f"the {GROUP_NAMES[k]} threshold") + f" ({lf.status(k)})"
                for k in bad)}
        out["folds"].append(row)
    return out


# ------------------------------------------------------------------ gate G1 (s12)


def g1_policy(units: calibrate.Units, idx: np.ndarray, groupwise: bool = True) -> dict:
    """Gate G1 (s12) and its descriptive forms: calibrate.insample_policy(units, idx, rule_v3.G1_SMR,
    the S-CFAR grid, groupwise). Row-9 form (groupwise, primary statistic, rule B groups, all units
    of D): AK units kept; per group the largest grid threshold whose in-sample SMR over the scorable
    ship-bearing units of the group is <= 0.02 (a group without them kept whole). "pass" iff the kept
    fraction of all units in idx is <= 0.60, in exact arithmetic. The descriptive forms (i) marginal
    (groupwise=False) and (ii) the dB-domain statistic never gate; their "pass" is informative only."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("gate G1 needs at least one unit")
    pol = calibrate.insample_policy(units, idx, rule_v3.G1_SMR,
                                    rule_v3.threshold_grid(rule_v3.SCREEN_GRID["CFAR"]), groupwise)
    pol["max_kept"] = rule_v3.G1_MAX_KEPT
    pol["pass"] = bool(Fraction(pol["kept"], pol["n_units"]) <= Fraction(str(rule_v3.G1_MAX_KEPT)))
    return pol
