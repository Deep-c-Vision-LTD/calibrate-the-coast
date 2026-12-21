"""The calibration results of phase 2: the unit table of D and T, every design, gate V, E1 and H1 (code round R6a of
xview3_dev/PHASE2_PLAN.md, P2-08; DEC27; rule version 4.0 sections 4 to 6, 9, 10 and 12; contract: INTERFACES.md section
20.30).

The numbers come from ``xcalibrate`` (designs, gate V), ``evaluate`` (pooled loss, E1 category) and ``xstats``
(location bootstrap, p-value); this module holds the run table (``ENTRIES``), the join of the caches and the content
of the result files. ``scripts/x_calib.py`` reads and writes. Every public function starts with xguard.require_token:
nothing here runs before the outcome guard is open (rule section 0.3).

Rules that the result content keeps: a group without a scorable ship-bearing unit is undefined (its denominator is 0),
written as null and named under "undefined_groups" (QC15); an undefined bootstrap replicate stays among the 10,000 and
counts against the claim (DEVIATIONS.md entries 15 and 17); every location of the scenes is drawn, also one without
such a unit (rule section 10); "guaranteed" stands in the CRC part of gate V alone (rule section 13); no content holds
a time, a gate report or machine data, so equal numbers give equal bytes in two openings.

After a stop (for the README; DEC27, the approved decision 19 and risk 4 of the plan):
* A fault found by gate V is corrected in xcalibrate.py or xstats.py whenever it can be corrected there: neither is a
  producer of the sealed caches (xrun.PRODUCERS), calibrate.py and evaluate.py are. A CRC fault needs both files,
  because xstats.py imports calibrate.crc_binary_fast itself for the bootstraps that calibrate again. After a CRC fix
  ``crc`` and ``crc_binary_fast`` are tested equal. The way on: entry in DEVIATIONS.md, fix, new gate run, new
  opening, gate-v.
* A fix after the seal of the T caches is a deviation unless gate V, G0-X item 13, the extractor check or a stop of
  entry 21 found the fault. To go on after a learned score that is not finite is a deviation (entry 31).
* Gate V failed although the recheck is clean: entry in DEVIATIONS.md, the author's approval, then x_calib.py
  accept-v, in this order. A later opening fails V in the same way and needs a new entry and a new approval.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import (calibrate, evaluate, rule_v3, xcalibrate, xgates, xguard, xp2cache, xp2infer, xp2run, xphase1, xrun,
               xstats)
from .xtypes import UnitTable

# ------------------------------------------------------------------ the run table (rule sections 4 and 6)

GATE_SCREENS = xgates.GATE_SCREENS  # S-CFAR and S-SEA
CFAR_FAMILY = ("CFAR", "CFAR_VV", "CFAR_VH", "CFAR_DB")
#: design (a): screen -> its calibration pool; the half-split S-CLS was trained on D1, so it calibrates on D2
SCREENS_A: Mapping[str, str] = {"CFAR": "D", "SEA": "D", "ORACLE": "D", "CLS800_HALF": "D2"}
SCREENS_B = CFAR_FAMILY + ("SEA",)  # design (b): the screens with scores on D and T
SCREENS_B_PRIME = SCREENS_B + ("CLS800", "CLS400", "DET2", "DET4", "ORACLE", "SEA_O")  # design (b'): within T


def _entries() -> Tuple[dict, ...]:
    def rows(design: str, pools: Mapping[str, str], methods: Sequence[str] = ("crc", "ltt")) -> List[dict]:
        return [{"design": design, "screen": s, "form": f, "alpha": a, "method": m, "cal_pool": pool}
                for s, pool in pools.items() for m in methods for f in xgates.FORMS for a in rule_v3.ALPHAS]

    b_prime = dict.fromkeys(SCREENS_B_PRIME, "T")
    del b_prime["SEA_O"]
    return (*rows("a", SCREENS_A), *rows("b", dict.fromkeys(SCREENS_B, "D_T")), *rows("b_prime", b_prime),
            *rows("b_prime", {"SEA_O": "T_4o"}, ("crc",)),  # row 4o: without the C-X3 scenes, CRC only (QC16)
            *rows("d_a", {"CFAR": "D"}, ("crc",)), *rows("d_b", {"CFAR": "D_T"}, ("crc",)))


#: the 246 runs of ``run_designs``; "cal_pool" names the scene set whose scenes calibrate ((b), (b') and (d-b): those
#: of the other locations)
ENTRIES: Tuple[Mapping[str, object], ...] = _entries()
E1_RUN = {"screen": "CFAR", "form": "groupwise", "alpha": rule_v3.PRIMARY_ALPHA}
H1_RUN = {"screen": "CFAR", "form": "marginal", "alpha": rule_v3.PRIMARY_ALPHA}
#: the columns of gate_v.json, one value per split
SPLIT_COLUMNS = ("smr", "smr_open_sea", "smr_coastal", "smr_all", "smr_all_open_sea", "smr_all_coastal",
                 "ship_weighted_miss", "kept_fraction", "kept_fraction_open_sea", "kept_fraction_coastal")
NEW_SEEDS = tuple(range(len(rule_v3.POOLED_SEEDS), len(rule_v3.POOLED_SEEDS) + 1000))  # recheck: 200 to 1,199 (DEC27)


class Joined(NamedTuple):
    """The unit table of D and T with its scene sets."""

    table: UnitTable
    scene_sets: Mapping[str, Tuple[int, ...]]  # "D", "D2", "T", "D_T", "T_4o" (T without C-X3): scene indices
    location: Mapping[int, int]  # scene index -> location ID
    manual_available: bool  # rule section 2.7: a row of either label file has the source "manual"


# ------------------------------------------------------------------ the join


def scene_inputs(token, sid: str, caches: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]], *,
                 half: Optional[np.ndarray] = None) -> dict:
    """One scene for ``join``: {"arrays": the per_scene dict of xcalibrate.build_unit_table, "region", "cx3"}.

    ``caches``: {kind: (arrays, meta)} of the eight kinds of xphase1.scene_record, for a T scene also "scls" and
    "sdet"; ``half``: the score grid (R, C) of the half-split S-CLS of a D2 scene. A learned score that is not
    finite at a unit is a stop, looked for before anything else reads the grids: the unit table would take -inf as
    a score, and xp2infer.infer_from_cache raises on NaN. S-SEA and S-SEA-O come from the land fractions (DEC27
    item 4), not from sea.npz."""
    xguard.require_token(token, "the calibration inputs of a scene")
    rec = xphase1.scene_record(caches, xp2cache.CHOSEN)
    units = rec.validity.unit_mask
    on_t = rec.geometry.split == rule_v3.T_SPLIT
    kinds = [k for k, grids in xp2infer.GRIDS.items() if grids and on_t]
    learned = {k: {g: caches[k][0][g] for g in xp2infer.GRIDS[k]} for k in kinds}
    if half is not None:
        learned["scls_half"] = {"CLS800_HALF": half}
    for kind, grids in learned.items():
        count = sum(int(np.count_nonzero(~np.isfinite(g[units]))) for g in grids.values())
        if count:
            raise xrun.RunStop(f"{sid}: {count} learned score(s) of {kind} at units are not finite: stop and ask the "
                               f"author", record_fields={"reason": "learned_score_not_finite", "cache_kind": kind,
                                                         "scene": sid, "count": count})
    for kind in kinds:
        xp2infer.infer_from_cache(kind, *caches[kind], rec.geometry)
    scores = {name: g for grids in learned.values() for name, g in grids.items()}
    return {"arrays": xcalibrate.scene_unit_arrays(rec, scores), "region": rec.region, "cx3": rec.groups.cx3}


def join(token, d_order: Sequence[str], d2: Sequence[str], t_order: Sequence[str], inputs: Mapping[str, dict],
         locations: Mapping[str, object], *, manual_available: bool) -> Joined:
    """The unit table over D in D order, then T in T order (rule section 1). ``inputs``: {scene: scene_inputs(...)};
    ``locations``: the phase-2 record "locations"."""
    xguard.require_token(token, "the unit table of D and T")
    order = [*d_order, *t_order]
    table = xcalibrate.build_unit_table(
        order, [rule_v3.D_SPLIT] * len(d_order) + [rule_v3.T_SPLIT] * len(t_order),
        ["D"] * len(d_order) + ["T"] * len(t_order), {s: inputs[s]["arrays"] for s in order}, locations["location_of"],
        {s: inputs[s]["region"] for s in order}, {s: inputs[s]["cx3"] for s in order})
    d, t = table.scene_indices("D"), table.scene_indices("T")
    sets = {"D": d, "D2": tuple(order.index(s) for s in d2), "T": t, "D_T": d + t,
            "T_4o": tuple(k for k in t if not table.cx3_of_scene[k])}
    return Joined(table, sets, table.location_map(), manual_available)


def _units(j: Joined, screen: str, scenes: Sequence[int], **kw) -> calibrate.Units:
    """Always with explicit scenes, so a scene without the score raises instead of dropping out."""
    return xcalibrate.units_for(j.table, screen, scenes=scenes, **kw)[0]


def _grid(screen: str) -> np.ndarray:
    return rule_v3.threshold_grid(rule_v3.SCREEN_GRID[screen])


def _number(x) -> Optional[float]:
    """None for an undefined value (NaN)."""
    return None if np.isnan(x) else float(x)


# ------------------------------------------------------------------ gate V (rule section 12, design (c))


def _gate_checks(units: Mapping[str, calibrate.Units], method: str, seeds: Sequence[int]) -> Tuple[dict, dict]:
    """({(screen, form, alpha): split summaries}, {...: check of xcalibrate.gate_v}) of the 12 combinations. For an
    undefined mean the library leaves out the limit and the number of splits: they are None and 0 here."""
    splits, checks = {}, {}
    for s in GATE_SCREENS:
        for f in xgates.FORMS:
            for a in rule_v3.ALPHAS:
                own = f == "groupwise"
                splits[s, f, a] = xcalibrate.design_c(units[s], a, _grid(s), own, seeds=seeds, method=method)
                checks[s, f, a] = {k: c if k == "gate_pass" else {"limit": None, "n_splits": 0, **c}
                                   for k, c in xcalibrate.gate_v(splits[s, f, a], a, own).items()}
    return splits, checks


def run_gate_v(token, j: Joined) -> Tuple[dict, dict]:
    """(content of gate_v.json, xgates.gate_v_decision): S-CFAR and S-SEA, both forms, the three alphas, CRC and LTT
    over the 200 splits of design (c). The CRC checks gate (DEVIATIONS.md entry 1); LTT has its mean, its
    standard error and the number of defined splits, and no verdict.

    When V does not pass, the content also holds the recheck of DEC27 item 1, which tells a chance failure from a fault:
    the second computation (``_gate_by_hand``) of every split and every gated check, and the gated checks over 1,000 new
    seeds. "clean": nothing differs and the new seeds pass. The verdict stays "not passed" whatever the recheck says."""
    xguard.require_token(token, "gate V")
    units = {s: _units(j, s, j.scene_sets["D_T"]) for s in GATE_SCREENS}
    splits, checks = _gate_checks(units, "crc", rule_v3.POOLED_SEEDS)
    ltt, ltt_checks = _gate_checks(units, "ltt", rule_v3.POOLED_SEEDS)
    decision = xgates.gate_v_decision(checks)
    combinations = []
    for (s, f, a), check in checks.items():
        report = {key: {k: c[k] for k in ("mean", "se", "n_splits")}
                  for key, c in ltt_checks[s, f, a].items() if key != "gate_pass"}
        for method, what, rows in (("crc", check, splits[s, f, a]), ("ltt", report, ltt[s, f, a])):
            combinations.append({"screen": s, "form": f, "alpha": a, "method": method, "check": what,
                                 "splits": {c: [row[c] for row in rows] for c in SPLIT_COLUMNS}})
    content = {"passed": decision["passed"], "failed": decision["failed"], "n_splits": len(rule_v3.POOLED_SEEDS),
               "combinations": combinations}
    if not decision["passed"]:
        second = _second_computation(j, splits, checks)
        new = xgates.gate_v_decision(_gate_checks(units, "crc", NEW_SEEDS)[1])
        content["recheck"] = {
            "second_computation": second,
            "new_seeds": {"first_seed": NEW_SEEDS[0], "n_splits": len(NEW_SEEDS), "passed": new["passed"],
                          "failed": new["failed"]},
            "clean": second["n_different"] == 0 and new["passed"]}
    return content, decision


def _gate_by_hand(table, scene_sets, screen, form, alpha) -> dict:
    """One CRC combination of gate V computed a second way: from the columns of the unit table with numpy alone, with
    its own permutations, threshold grid, count of allowed misses (in integers) and limits. A ship-bearing unit
    counts when its stored score is not +inf: AK units fall out for S-CFAR only, for S-SEA they count (rule
    section 6).

    {"splits": [(threshold, ship-bearing units, misses) of open sea, then of coastal, per seed], "checks": {gated
    quantity: {"mean", "se", "limit", "pass"}}}; a split without a counted unit is left out of a mean."""
    rows = np.isin(table.scene, scene_sets["D_T"])
    score, group = table.scores[screen][rows], table.group[rows]
    counted = (table.n_ships["ship"][rows] > 0) & (score != np.inf)
    percent = {0.02: 2, 0.05: 5, 0.10: 10}[alpha]
    steps = {"CFAR": np.arange(-1000, 25001) / 100, "SEA": np.arange(0, 1001) / 1000}[screen]
    grid = np.concatenate([[-np.inf], steps])
    splits = []
    for seed in range(200):
        order = np.random.default_rng(seed).permutation(score.size)
        half = np.zeros(score.size, dtype=bool)
        half[order[:score.size // 2]] = True
        split = []
        for g in (0, 1):
            s = np.sort(score[half & counted & ((group == g) | (form == "marginal"))])
            allowed = percent * (s.size + 1) // 100 - 1
            t = -np.inf if allowed < 0 else grid[np.searchsorted(grid, s[allowed], side="right") - 1]
            rest = ~half & counted & (group == g)
            split += [float(t), int(rest.sum()), int((score[rest] < t).sum())]
        splits.append(tuple(split))
    ships, missed = (np.array([[x[i], x[i + 3]] for x in splits]) for i in (1, 2))
    checks = {}
    for key, g in (("smr", [0, 1]), ("smr_open_sea", [0]), ("smr_coastal", [1]))[:3 if form == "groupwise" else 1]:
        n, m = ships[:, g].sum(axis=1), missed[:, g].sum(axis=1)
        r = m[n > 0] / n[n > 0]
        if not r.size:
            checks[key] = {"mean": None, "se": None, "limit": None, "pass": None}
            continue
        mean = float(r.sum() / r.size)
        se = float(np.sqrt(((r - mean) ** 2).sum() / (r.size - 1) / r.size)) if r.size > 1 else 0.0
        checks[key] = {"mean": mean, "se": se, "limit": alpha + 2 * se, "pass": mean <= alpha + 2 * se}
    return {"splits": splits, "checks": checks}


def _second_computation(j: Joined, splits: Mapping[tuple, List[dict]], checks: Mapping[tuple, dict]) -> dict:
    """{"n_compared", "n_different", "first_difference"} of the 2,400 splits and the 24 gated checks of the library
    against ``_gate_by_hand``; means and limits may differ by 1e-12, everything else not at all."""
    compared, different = 0, []

    def far(a, b) -> bool:
        return a is not b and (a is None or b is None or not abs(a - b) <= 1e-12)

    for (s, f, a), rows in splits.items():
        where, hand = {"screen": s, "form": f, "alpha": a}, _gate_by_hand(j.table, j.scene_sets, s, f, a)
        for mine, row in zip(hand["splits"], rows, strict=True):
            theirs = [x for g in ("open_sea", "coastal")
                      for x in (row["t"][g], row[f"n_ship_bearing_{g}"], row[f"smr_num_{g}"])]
            compared += 1
            if list(mine) != theirs:
                different.append({**where, "seed": row["seed"]})
        for key, mine in hand["checks"].items():
            lib = checks[s, f, a][key]
            compared += 1
            if far(mine["mean"], lib["mean"]) or far(mine["limit"], lib["limit"]) or mine["pass"] != lib["pass"]:
                different.append({**where, "key": key})
    return {"n_compared": compared, "n_different": len(different),
            "first_difference": different[0] if different else None}


# ------------------------------------------------------------------ E1 and H1 (rule sections 9 and 10)


def _location_bootstrap(j: Joined, units: calibrate.Units, folds: Sequence[calibrate.Fold], group: int,
                        scenes: Sequence[int]) -> Tuple[float, int, dict]:
    """(misses, scorable ship-bearing units, xstats.location_cluster_bootstrap) of one group over every location of
    ``scenes``, those without such a unit included, with the thresholds fixed."""
    locations = sorted({j.location[k] for k in scenes})
    _, num, den = xstats.per_location_ratio_parts(units, folds, group, j.location, locations)
    return float(num.sum()), int(den.sum()), xstats.location_cluster_bootstrap(num, den)


def _e1_rule(j: Joined, units: calibrate.Units, folds: Sequence[calibrate.Fold], scenes: Sequence[int]) -> dict:
    """{"category", "undefined_groups", "groups"}: the rule of section 9 on given folds; the p95 is the conservative one
    of entry 17. A group whose denominator is 0 is undefined and has null for every number."""
    groups = {}
    for g, name in xcalibrate.GROUP_NAMES.items():
        num, den, b = _location_bootstrap(j, units, folds, g, scenes)
        groups[name] = {"smr": num / den if den else None, "num": num, "den": den, "p95": b["p95"] if den else None,
                        "p95_defined": _number(b["p95_defined"]), "n_undefined": b["n_undefined"],
                        "ci95": [float(x) for x in b["ci95"]] if den else None}
    category = evaluate.e1_category({n: v["smr"] for n, v in groups.items()}, {n: v["p95"] for n, v in groups.items()})
    return {"category": category, "undefined_groups": [n for n, v in groups.items() if not v["den"]], "groups": groups}


def _primary_folds(j: Joined, run: Mapping[str, object],
                   grouping: str = "primary") -> Tuple[calibrate.Units, List[calibrate.Fold]]:
    """Design (b) of E1_RUN or H1_RUN (CRC). Code round R8a (sheet section 4; s11 item 5): ``grouping`` (a grouping of
    xcalibrate.units_for, "rule_a" for the secondary rule-A groups) calibrates the same design on those groups."""
    scenes = j.scene_sets["D_T"]
    units = _units(j, run["screen"], scenes, grouping=grouping)
    return units, xcalibrate.design_location_out(units, j.location, scenes, run["alpha"], _grid(run["screen"]),
                                                 run["form"] == "groupwise")


def run_e1(token, j: Joined) -> dict:
    """e1.json: S-CFAR, group-wise CRC at 0.05 under design (b). Per group the SMR with its location bootstrap, the
    folds whose threshold is -inf (kept whole) and the ship-bearing units of score -inf; the pooled block of
    evaluate.summarise_folds; the manual-only SMR at the same thresholds (rule section 2.7, loss (iii))."""
    xguard.require_token(token, "E1")
    units, folds = _primary_folds(j, E1_RUN)
    out = {**E1_RUN, "design": "b", "B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED,
           "n_locations": len(set(j.location.values())), **_e1_rule(j, units, folds, j.scene_sets["D_T"]),
           "pooled": evaluate.summarise_folds(units, folds)["pooled"], "manual": {"available": j.manual_available}}
    no_score = np.isneginf(units.score) & (units.n_ships > 0)
    for g, name in xcalibrate.GROUP_NAMES.items():
        out["groups"][name]["folds_kept_whole"] = sum(bool(np.isneginf(f.thresholds[g].t)) for f in folds)
        out["groups"][name]["n_ship_bearing_minus_inf"] = int(np.count_nonzero(no_score & (units.group == g)))
    if j.manual_available:
        manual = _units(j, E1_RUN["screen"], j.scene_sets["D_T"], ship_set="manual")
        p = evaluate.summarise_folds(manual, xcalibrate.reevaluate_folds(manual, folds))["pooled"]
        out["manual"]["groups"] = {n: {"smr": p[f"smr_{n}"], "num": p[f"smr_num_{n}"], "den": p[f"n_ship_bearing_{n}"]}
                                   for n in xcalibrate.GROUP_NAMES.values()}
    return out


def run_h1(token, j: Joined) -> dict:
    """h1.json: the coastal SMR of the marginal CRC at 0.05 under design (b) against 0.05, one-sided, with the draws of
    E1. Undefined replicates stay NaN and count against the claim (entry 15). The p-value is unadjusted; Holm and the
    rejection come with the other hypotheses (R6b)."""
    xguard.require_token(token, "H1")
    units, folds = _primary_folds(j, H1_RUN)
    num, den, b = _location_bootstrap(j, units, folds, xcalibrate.COASTAL, j.scene_sets["D_T"])
    test = xstats.delta_test(b["replicates"] - rule_v3.H1_NULL_SMR, sided="greater")
    smr = num / den if den else None
    return {**H1_RUN, "design": "b", "smr_coastal": smr, "num": num, "den": den,
            "delta": smr - rule_v3.H1_NULL_SMR if den else None, "p": test["p"],
            "ci": [float(x) for x in test["ci"]] if den else None, "level": test["level"], "B": test["B"],
            "B_defined": test["B_defined"], "n_undefined": test["n_undefined"], "seed": rule_v3.BOOTSTRAP_SEED,
            "sided": "greater"}


# ------------------------------------------------------------------ the designs (rule section 6)


def _design_folds(j: Joined, e: Mapping[str, object], units: calibrate.Units) -> list:
    """The folds of one entry of ENTRIES."""
    pool, t, loc = j.scene_sets[e["cal_pool"]], j.scene_sets["T"], j.location
    run = (e["alpha"], _grid(e["screen"]), e["form"] == "groupwise")
    if e["design"] == "a":
        return xcalibrate.design_a(units, *run, pool, t, e["method"])
    if e["design"] == "d_a":
        return xcalibrate.design_d_a(units, loc, pool, t, *run)
    if e["design"] == "d_b":
        return xcalibrate.design_d_b(units, loc, pool, *run)
    return xcalibrate.design_location_out(units, loc, pool, *run, e["method"])  # (b) and (b')


def _threshold(fold, group: int) -> dict:
    """{"t", "n", "feasible"} of one group. An infeasible threshold is -inf (keep all, rule section 5.3), but null in
    design (d), which never reports keep-all numbers for it (section 5.5)."""
    if not isinstance(fold, xcalibrate.LocationFold):
        t = fold.thresholds[group]
        return {"t": t.t, "n": t.n, "feasible": t.feasible}
    key = group if group in fold.n else None  # the marginal form has the one key None
    return {"t": fold.fold.thresholds[group].t if fold.feasible[key] else None, "n": fold.n[key],
            "feasible": fold.feasible[key]}


def run_designs(token, j: Joined) -> Tuple[dict, dict]:
    """(content of thresholds.json, content of designs.json) for the 246 ENTRIES. thresholds.json has per fold the
    scenes evaluated and (t, n, feasible) per group; designs.json the pooled numbers of
    evaluate.summarise_folds, for design (d) those of xcalibrate.summarise_location_folds.
    "e1_rule_descriptive": the E1 rule on the folds of (b') of the E1 run, over the locations of T with the
    thresholds fixed (QC3 (a)); K2 reads its point estimates alone."""
    xguard.require_token(token, "the calibration designs")
    ids = j.table.scenes
    thresholds, results = [], []
    e1_rule = None
    for e in ENTRIES:
        pool = j.scene_sets[e["cal_pool"]]
        units = _units(j, e["screen"], sorted({*pool, *j.scene_sets["T"]}) if e["design"] in ("a", "d_a") else pool)
        folds = _design_folds(j, e, units)
        of_location = e["design"] in ("d_a", "d_b")
        thresholds.append({**e, "folds": [
            {"name": f.name, "eval": [ids[k] for k in f.eval_scenes],
             **{name: _threshold(x, g) for g, name in xcalibrate.GROUP_NAMES.items()}}
            for x, f in ((x, x.fold if of_location else x) for x in folds)]})
        if of_location:
            s = xcalibrate.summarise_location_folds(units, folds, e["form"] == "groupwise")
            results.append({**e, "summary": s})
        else:
            results.append({**e, "pooled": evaluate.summarise_folds(units, folds)["pooled"]})
        if e["design"] == "b_prime" and e["method"] == "crc" and all(e[k] == v for k, v in E1_RUN.items()):
            rule = _e1_rule(j, units, folds, pool)
            e1_rule = {"category": rule["category"], "groups": {
                n: {k: v[k] for k in ("smr", "p95", "p95_defined", "n_undefined")} for n, v in rule["groups"].items()}}
    sets = {name: [ids[k] for k in scenes] for name, scenes in j.scene_sets.items()}
    return ({"scenes": list(ids), "scene_sets": sets, "entries": thresholds},
            {"entries": results, "e1_rule_descriptive": e1_rule})


# ------------------------------------------------------------------ the results of an opening


def results_dir(token) -> Path:
    """results/xview3/open_<first 12 hex digits of the gate report of the opening> (DEC27 item 2)."""
    xguard.require_token(token, "the results folder")
    return xp2run.results_root() / f"open_{token.gate_report_sha256[:12]}"


def require_gate_v(token, section: Mapping[str, object]) -> str:
    """"passed" or "accepted" (x_calib.py accept-v), from the records of this opening in the phase2 section; both open
    E1 and the designs, and K2 and the exit report read both as "V passes" (DEC27 item 1). Otherwise RunRefused."""
    xguard.require_token(token, "the record of gate V")
    key = token.gate_report_sha256
    record = (section.get("gate_v") or {}).get(key)
    if record is None:
        raise xrun.RunRefused("no gate_v record of this opening of the guard: run x_calib.py gate-v first")
    if record["passed"] is True:
        return "passed"
    if key in (section.get("gate_v_accepted") or {}):
        return "accepted"
    raise xrun.RunRefused("gate V of this opening did not pass and no gate_v_accepted record stands: the analysis "
                          "waits for the author (rule section 12)")
