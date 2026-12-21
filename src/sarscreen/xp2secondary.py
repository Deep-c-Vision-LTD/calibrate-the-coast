"""Secondary analyses 1 to 13 (item 7 left to the report) and exploratory 1 and 2 of rule section 11 (code round R8a,
plan P2-12; DEC33; sheet R8A_SHEET.md section 5; design note xp2secondary.md section 4 as the sheet changes it).

Every public function takes the outcome token first and calls xguard.require_token; helpers without a token are private
(leading underscore). A point number that a result file of R6a, R6b or R7 holds is read from that file (its parsed
content is passed in, never a path); a new number is computed with the functions behind the primary number it stands
next to. Nothing here opens a file, starts a program or reads a clock, and scripts/x_timing.py cannot reach this module
(DEC33 item 6), so a fix here never forbids the timing carry.

Intervals (question QC5 of DEC20; DEC33 items 7, 8 and 10): the calibration intervals, the official F1, the kappas and
exploratory 2 take B = rule_v3.BOOTSTRAP_B (10,000) always, the detection intervals the detection B of the run book (one
of DETECTION_B, fixed by the first record that holds it, DEC33 item 7); the seed is rule_v3.BOOTSTRAP_SEED; intervals
are percentile intervals at rule_v3.CI_LEVEL by xstats.percentile_ci_inf over the defined replicates (an undefined
replicate is NaN and is left out). The intervals of the cluster, block, recalibrated, kappa and F1 engines and of the
row 9 minus row 2 difference carry the number of undefined replicates beside them ("n_undefined"). The detection
intervals of the 34 runs and of the split of row 9b carry "n_unreached" per level instead (DEC33 item 10): a detection
level that a replicate misses, also a replicate without an object, is +inf and is never dropped (s8.5 and s10), and a
replicate without a defined AP_pt or AP_pt kept (no object, or AP 0 in row 2) is left out of those two intervals
without a count. The engines (sheet section 5.1):

* ``cluster_parts``: additive (num, den) of every ratio of evaluate.summarise per cluster (a location, a region or a
  resampling block); ``location_cluster`` (design (b), (d-b), regions; thresholds fixed) and ``fixed_block_bootstrap``
  ((a), (d-a), nominal runs, and per location or T scene under (b) and for nominal runs) resample them.
* ``location_recalibrated_bootstrap``: design (b') with recalibration in every replicate (rule section 10), pooled, per
  held-out location and per T scene from the same replicates (DEC33 items 8 and 9).
* ``detection_bootstrap``: FP per scene at the recall levels and AP_pt of the detection runs on one draw set over T
  (QC1), with the paired difference of row 9 and row 2 (``_paired_difference``, DEC33 item 10).
* ``kappa_bootstrap`` (the two kappas of s11.5), ``f1_bootstrap`` (official F1_D, F1_S and the vessel recall, from the
  per-scene counts of ``_f1_scene_counts``), ``frontier`` (the in-sample single-threshold curve of Fig. 2).

Windows per scene (entry 33 (e), xp2table.py:122-129): kept units divided by the evaluation scenes, every one counted
with or without units. Block engines keep the scenes fixed, so the denominator is that constant; the location-cluster
engines carry per cluster den_l = its evaluation scenes, resampled with the cluster (pooled ratio, s10).

One cluster (sheet section 5.1): a location-cluster interval over one location and a fixed-threshold block interval
whose scenes have one block each would repeat the point in every replicate: such an interval is null with
"no_interval": "one location" or "one block". Under (b') a location or scene with one block keeps its recalibrated
interval. Every interval carries its n_locations, or its n_blocks and the largest per-scene block count (the detection
intervals those of their draw set: T, T_4o or a subset of row 9b).

Identity checks (sheet section 5.1, check ks-7): an engine checks what it computes itself (cluster_parts against
evaluate.summarise_folds, the identity draws of fixed_block_bootstrap against the sums of the parts, the identity
replicate of kappa_bootstrap against the kappa, the per-scene official counts against the pooled ones) and raises
IdentityMismatch; each engine also returns its "identity" value, which the item function compares with the point that
a result file holds through ``_identity`` (math.isclose, rel_tol 1e-12, abs_tol 1e-15; exact for counts). An
IdentityMismatch is raised before anything is written; scripts/x_secondary.py computes every item inside
x_outcome.no_label_text, so it reaches xp2run.guarded_main as LabelsError "IdentityMismatch at <place>": the record
internal_error, exit 3.

Item functions (sheet section 5.2; S1: designs, locations, ak, losses, g1, f1, regions, far; S2: detection, rule_a,
cells, frontier) return the JSON content of FILES[kind]. Undefined numbers are None. The returned content may key
numbers by T scene ID, and run_f1 copies the rows of official_f1.json as read, whose "unscored" and "all_dropped"
lists name T scenes (sheet section 6, R6b precedent: row_4o_scenes_left_out and those lists, xp2table.py:324,
352-353); a record, a printed line or an error text never names a T scene. No field or string is named reject,
rejected or significant: the secondary p-values are "descriptive, outside Holm" (rule section 11; critic S).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import (calibrate, evaluate, rule_v3, seamask, windows, xcalibrate, xdetect, xguard, xmask, xp2calib, xp2table,
               xrun, xstats)
from .calibrate import COASTAL, OPEN

# ------------------------------------------------------------------ constants (sheet section 5)

#: the allowed detection B of the run book (DEC33 item 7; QC5, entry 32): calibration intervals use rule_v3.BOOTSTRAP_B
DETECTION_B: Tuple[int, ...] = (10_000, 2_000)
#: exploratory 1: S-CFAR on VV alone, on VH alone and in the dB domain (rule section 11; xp2calib.CFAR_FAMILY)
EXPLORATORY_1: Tuple[str, ...] = ("CFAR_VV", "CFAR_VH", "CFAR_DB")
#: exploratory 2 (ii): the lattice of the greedy window cover, in pixels (rule section 11)
CELL_LATTICE = 160
#: the record kinds of x_secondary.py, in the order of ``all``
KINDS: Tuple[str, ...] = xrun.R8A_RECORD_KINDS
FILES: Mapping[str, str] = {kind: kind + ".json" for kind in KINDS}
#: the ratios of evaluate.summarise that the cluster engines carry, in this order
RATIOS: Tuple[str, ...] = ("smr", "smr_open_sea", "smr_coastal", "smr_all", "smr_all_open_sea", "smr_all_coastal",
                           "kept_fraction", "kept_fraction_open_sea", "kept_fraction_coastal", "ship_weighted_miss",
                           "windows_per_scene")
ONE_LOCATION, ONE_BLOCK = "one location", "one block"  # sheet section 5.1: why an interval is null
_REL, _ABS = 1e-12, 1e-15  # the identity comparison (two summation orders)


class IdentityMismatch(Exception):
    """An interval engine does not reproduce the point it belongs to (sheet section 5.1). Raised before anything is
    written; inside x_outcome.no_label_text it becomes LabelsError "IdentityMismatch at <place>" (internal_error,
    exit 3)."""


# ------------------------------------------------------------------ engines (Builder E; sheet section 5.1)

_MINUS_INF = np.array([-np.inf])  # a one-value grid: calibrate's own feasibility rule for a count n


def _identity(what: str, got, want, exact: bool = False) -> None:
    """IdentityMismatch unless ``got`` reproduces the reference ``want``: both None (or NaN), or equal (``exact``) or
    math.isclose(rel_tol=1e-12, abs_tol=1e-15) (sheet section 5.1, check ks-7). ``what`` names the quantity, never a T
    scene."""
    def undefined(x) -> bool:
        return x is None or (isinstance(x, (float, np.floating)) and math.isnan(x))

    if undefined(got) or undefined(want):
        if undefined(got) and undefined(want):
            return
    elif exact and got == want:
        return
    elif not exact and math.isclose(float(got), float(want), rel_tol=_REL, abs_tol=_ABS):
        return
    raise IdentityMismatch(f"{what}: {got!r} does not reproduce {want!r}")


def _num(x) -> Optional[float]:
    """None for an undefined value (NaN), else a float (+-inf kept)."""
    return None if x is None or np.isnan(x) else float(x)


def _interval(replicates: np.ndarray, **extra) -> dict:
    """{"ci", "n_undefined", **extra}: the percentile interval of the defined replicates (xstats.percentile_ci_inf at
    rule_v3.CI_LEVEL; +-inf kept), null without a defined replicate (s10)."""
    r = np.asarray(replicates, dtype=np.float64).ravel()
    ok = r[~np.isnan(r)]
    return {"ci": [float(x) for x in xstats.percentile_ci_inf(ok)] if ok.size else None,
            "n_undefined": int(r.size - ok.size), **extra}


def _revisited(j: xp2calib.Joined) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """(revisited, new) T scene indices of rule s2.9 (note 2 section 4): a T scene is revisited if its location
    (j.location) holds a D scene. Used for (a), (d-a) and row 9b only (QC8)."""
    held = {j.location[k] for k in j.scene_sets["D"]}
    t = j.scene_sets["T"]
    return tuple(k for k in t if j.location[k] in held), tuple(k for k in t if j.location[k] not in held)


def _subset_folds(units: calibrate.Units, folds: Sequence, scenes: Sequence[int]) -> list:
    """Each fold cut to the listed evaluation scenes (note 2 section 4): eval_idx, keep, ship_idx and missed sliced
    together, thresholds unchanged, eval_scenes cut; a fold left without an evaluation scene is dropped; a LocationFold
    stays one (n and feasible unchanged). evaluate.summarise_folds of the result is the pooled number over those
    scenes."""
    wanted, out = {int(k) for k in scenes}, []
    for x in folds:
        f = getattr(x, "fold", x)
        ev = tuple(k for k in f.eval_scenes if int(k) in wanted)
        if not ev:
            continue
        m = np.isin(units.scene[f.eval_idx], ev)
        sm = np.isin(units.scene[units.ship_unit[f.ship_idx]], ev)
        cut = calibrate.Fold(f.name, f.cal_scenes, ev, f.thresholds, np.asarray(f.eval_idx)[m], np.asarray(f.keep)[m],
                             np.asarray(f.ship_idx)[sm], np.asarray(f.missed)[sm])
        out.append(xcalibrate.LocationFold(cut, x.n, x.feasible) if isinstance(x, xcalibrate.LocationFold) else cut)
    return out


def cluster_parts(token, units: calibrate.Units, folds: Sequence, cluster_of_unit: Sequence,
                  cluster_of_scene: Optional[Mapping[int, object]], clusters: Sequence) -> dict:
    """Additive parts per cluster of the evaluation units of ``folds`` (calibrate.Fold, or LocationFold, whose fold is
    taken; every evaluation scene in one fold only, else ValueError).

    cluster_of_unit: one cluster key per unit of ``units`` (a location ID, a region, or the (scene, block) key of
    ``_block_clusters``); cluster_of_scene: {evaluation scene: cluster key} (the location of a scene via j.location, or
    its region), or None for block clusters; clusters: the keys in output order, every key of an evaluation unit or
    scene among them (else ValueError; a cluster without units is kept with zero parts).

    Returns {"clusters": list, "parts": {name: (num float64 (n,), den (n,))}} for every name of RATIOS, from
    evaluate.unit_losses and the fold arrays as evaluate.summarise builds them: smr and smr_<g> (sum of L_u, scorable
    ship-bearing units), smr_all and smr_all_<g> (include_ak), kept_fraction(_<g>) (kept, units), ship_weighted_miss
    (missed ships, ships) and windows_per_scene (kept, den_l = the evaluation scenes of the cluster, every one counted
    with or without units). For block clusters (cluster_of_scene None) the windows denominator is the int number of
    evaluation scenes of the folds, a constant that no replicate resamples.

    Identity: the sums over all clusters reproduce evaluate.summarise on the pooled fold arrays (= evaluate.summarise_
    folds(units, folds)["pooled"], which design (d) folds without a threshold cannot call) for every ratio (None where
    its denominator is 0), sum(kept) its "kept" exactly and sum(den_l) the number of evaluation scenes; otherwise
    IdentityMismatch."""
    xguard.require_token(token, "the parts of the secondary intervals")
    folds = [getattr(f, "fold", f) for f in folds]
    if not folds:
        raise ValueError("cluster_parts needs at least one fold")
    clusters = list(clusters)
    pos = {c: i for i, c in enumerate(clusters)}
    if len(pos) != len(clusters):
        raise ValueError("a cluster is listed twice")
    scenes = [int(k) for f in folds for k in f.eval_scenes]
    if len(set(scenes)) != len(scenes):
        raise ValueError("an evaluation scene lies in more than one fold")
    n = len(clusters)

    def where(units_idx) -> np.ndarray:
        try:
            return np.array([pos[cluster_of_unit[int(i)]] for i in units_idx], dtype=np.int64)
        except KeyError:
            raise ValueError("a unit of an evaluation scene has no cluster among the clusters") from None

    eval_idx = np.concatenate([np.asarray(f.eval_idx, dtype=np.int64) for f in folds])
    keep = np.concatenate([np.asarray(f.keep, dtype=bool) for f in folds])
    sidx = np.concatenate([np.asarray(f.ship_idx, dtype=np.int64) for f in folds])
    missed = np.concatenate([np.asarray(f.missed, dtype=bool) for f in folds])
    uids, loss = evaluate.unit_losses(units, sidx, missed)
    uids_a, loss_a = evaluate.unit_losses(units, sidx, missed, include_ak=True)

    def pair(at, weight, mask) -> Tuple[np.ndarray, np.ndarray]:
        return (np.bincount(at[mask], weights=np.asarray(weight, dtype=np.float64)[mask], minlength=n),
                np.bincount(at[mask], minlength=n).astype(np.int64))

    parts = {}
    for name, at, groups, weight in (("smr", where(uids), units.group[uids], loss),
                                     ("smr_all", where(uids_a), units.group[uids_a], loss_a),
                                     ("kept_fraction", where(eval_idx), units.group[eval_idx], keep)):
        parts[name] = pair(at, weight, np.ones(at.size, bool))
        for g, gname in calibrate.GROUP_NAMES.items():
            parts[f"{name}_{gname}"] = pair(at, weight, groups == g)
    at = where(units.ship_unit[sidx])
    parts["ship_weighted_miss"] = (np.bincount(at, weights=missed.astype(np.float64), minlength=n),
                                   np.bincount(at, minlength=n).astype(np.int64))
    if cluster_of_scene is None:
        den_l = len(scenes)
    else:
        try:
            den_l = np.bincount([pos[cluster_of_scene[k]] for k in scenes], minlength=n).astype(np.int64)
        except KeyError:
            raise ValueError("an evaluation scene has no cluster among the clusters") from None
    parts["windows_per_scene"] = (parts["kept_fraction"][0].copy(), den_l)
    parts = {name: parts[name] for name in RATIOS}
    ref = evaluate.summarise(units, eval_idx, keep, sidx, missed)
    for name in RATIOS[:-1]:
        num, den = parts[name]
        _identity(name, num.sum() / den.sum() if den.sum() else None, ref[name])
    _identity("kept units", float(parts["windows_per_scene"][0].sum()), ref["kept"], exact=True)
    _identity("evaluation scenes", int(np.sum(den_l)), len(scenes), exact=True)
    return {"clusters": clusters, "parts": parts}


def _block_clusters(units: calibrate.Units, scenes: Sequence[int]) -> Tuple[list, list, List[int]]:
    """(cluster_of_unit, clusters, n_blocks) of the resampling blocks of ``scenes`` (xstats.scene_blocks, so the
    compacted blocks of the unit table, units.block = j.table.rblock): the key of a unit is (scene, block); clusters
    are listed scene by scene in the order of ``scenes`` and block by block, which is the order of the draws of
    xstats.block_draws_ragged(n_blocks); a unit outside ``scenes`` has the key None."""
    blocks = xstats.scene_blocks(units, scenes)
    of_unit, clusters = [None] * units.n, []
    for k, of_scene in zip(scenes, blocks):
        for b, ids in enumerate(of_scene):
            clusters.append((int(k), b))
            for i in ids:
                of_unit[int(i)] = (int(k), b)
    return of_unit, clusters, [len(b) for b in blocks]


def _draw_columns(draws: np.ndarray, offsets: np.ndarray, positions: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(draws, offsets) of the listed scene positions of one draw set, in that order: the intervals within a location's
    or a scene's own blocks take their columns of the draws over all scenes (one draw set, QC1)."""
    offsets = np.asarray(offsets, dtype=np.int64)
    cols = [np.arange(offsets[s], offsets[s + 1]) for s in positions]
    idx = np.concatenate(cols) if cols else np.empty(0, np.int64)
    return np.asarray(draws)[:, idx], np.concatenate([[0], np.cumsum([c.size for c in cols])]).astype(np.int64)


def location_cluster(token, parts: Mapping, B: int = rule_v3.BOOTSTRAP_B,
                     seed: int = rule_v3.BOOTSTRAP_SEED) -> Dict[str, dict]:
    """Location-cluster intervals (design (b), (d-b), regions; s10 [A2], thresholds fixed): for every ratio of
    ``parts`` (``cluster_parts`` with location or region clusters, each cluster one location) xstats.
    location_cluster_bootstrap(num, den, B, seed), the SAME seed for every ratio, so the ratios share their draws (as
    E1 and H1). A block-cluster windows denominator (an int) is refused (ValueError).

    Returns {name: {"point": sum(num) / sum(den) or None, "ci": [lo, hi] or None, "n_undefined", "B", "n_locations",
    "no_interval", "replicates" (B,) or None}}; with one cluster no replicate is drawn and the interval is null with
    "no_interval": "one location"."""
    xguard.require_token(token, "the location-cluster intervals")
    out = {}
    for name, (num, den) in parts.items():
        if np.ndim(den) == 0:
            raise ValueError(f"{name}: a constant denominator (resampling blocks) has no location-cluster interval")
        num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
        if num.size == 0 or num.size != den.size:
            raise ValueError(f"{name}: one part per location is needed")
        point = float(num.sum() / den.sum()) if den.sum() > 0 else None
        if num.size == 1:
            out[name] = {"point": point, "ci": None, "n_undefined": 0, "B": int(B), "n_locations": 1,
                         "no_interval": ONE_LOCATION, "replicates": None}
            continue
        b = xstats.location_cluster_bootstrap(num, den, B, seed)
        out[name] = {"point": point, **_interval(b["replicates"]), "B": b["B"], "n_locations": b["n_locations"],
                     "no_interval": None, "replicates": b["replicates"]}
    return out


def fixed_block_bootstrap(token, parts_by_block: Mapping, draws: np.ndarray, offsets: np.ndarray) -> Dict[str, dict]:
    """Resampling-block intervals with the thresholds fixed (design (a), (d-a), the nominal runs, and per location or
    per T scene under (b) and for the nominal runs; s10, QC5): ``parts_by_block`` from ``cluster_parts`` with the
    clusters of ``_block_clusters`` over the scenes of the draws (block j of scene position s is cluster offsets[s] +
    j); draws, offsets from xstats.block_draws_ragged(n_blocks, B, seed) (blocks drawn within each scene; columns of a
    subset by ``_draw_columns``). Every replicate sums the parts of its drawn block instances; the windows denominator
    stays the constant of the parts.

    Identity: the same sums on xstats.identity_draws(n_blocks) reproduce the sums over all blocks, or IdentityMismatch;
    that value is "point". When no scene has more than one block every replicate equals the point: the interval is null
    with "no_interval": "one block".

    Returns {name: {"point", "ci", "n_undefined", "B", "n_blocks", "max_scene_blocks", "no_interval", "replicates"}}."""
    xguard.require_token(token, "the resampling-block intervals with fixed thresholds")
    offsets = np.asarray(offsets, dtype=np.int64)
    nb = np.diff(offsets)
    draws, offsets = xstats._check_draws(draws, offsets, nb)
    base = np.repeat(offsets[:-1], nb)[None, :]
    drawn, ident = draws + base, xstats.identity_draws(nb)[0] + base
    extra = {"B": int(draws.shape[0]), "n_blocks": int(offsets[-1]), "max_scene_blocks": int(nb.max(initial=0))}
    out = {}
    for name, (num, den) in parts_by_block.items():
        num = np.asarray(num, dtype=np.float64)
        const = np.ndim(den) == 0
        den = float(den) if const else np.asarray(den, dtype=np.float64)
        if num.size != offsets[-1] or (not const and den.size != num.size):
            raise ValueError(f"{name}: the parts are not one per block of the draws")

        def ratio(g: np.ndarray) -> np.ndarray:
            sn = num[g].sum(axis=1)
            sd = np.full(sn.shape, den) if const else den[g].sum(axis=1)
            return np.where(sd > 0, sn / np.where(sd > 0, sd, 1.0), np.nan)

        point, d = ratio(ident)[0], (den if const else den.sum())
        _identity(name, _num(point), _num(num.sum() / d) if d > 0 else None)
        if extra["max_scene_blocks"] <= 1:
            out[name] = {"point": _num(point), "ci": None, "n_undefined": 0, **extra, "no_interval": ONE_BLOCK,
                         "replicates": None}
        else:
            rep = ratio(drawn)
            out[name] = {"point": _num(point), **_interval(rep), **extra, "no_interval": None, "replicates": rep}
    return out


def _ship_order(u: calibrate.Units) -> Tuple[np.ndarray, np.ndarray]:
    """(order, starts): the ships sorted by unit as calibrate.atoms sorts them, and the first slot of every unit."""
    order = np.argsort(u.ship_unit, kind="mergesort")
    return order, np.searchsorted(u.ship_unit[order], np.arange(u.n), side="left")


def _ships_of(u: calibrate.Units, pre: Tuple[np.ndarray, np.ndarray], occ: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(occurrence of each ship, ship index) of the unit occurrences ``occ`` (repeats count), in calibrate.atoms'
    order."""
    order, starts = pre
    counts = u.n_ships[occ]
    rep = np.repeat(np.arange(occ.size), counts)
    offs = np.arange(rep.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return rep, order[np.repeat(starts[occ], counts) + offs]


def _atoms(u: calibrate.Units, pre, cal_idx: np.ndarray, group: Optional[int]):
    """calibrate.atoms(u, cal_idx, group) (scene_weights False) with the ship order computed once: the same arrays in
    the same order, so calibrate.crc and calibrate.ltt give the same thresholds."""
    sel = cal_idx[u.n_scorable[cal_idx] > 0]
    if group is not None:
        sel = sel[u.group[sel] == group]
    n = int(sel.size)
    if n == 0:
        return np.empty(0), np.empty(0), 0
    rep, ship_idx = _ships_of(u, pre, sel)
    w = 1.0 / u.n_scorable[sel][rep]
    sc = u.ship_score[ship_idx]
    keep = ~np.isposinf(sc)
    return sc[keep], w[keep], n


def _calibrate(u: calibrate.Units, pre, cal_idx: np.ndarray, alpha: float, grid: np.ndarray, groupwise: bool,
               method: str, binomial: bool) -> dict:
    """calibrate.calibrate(u, cal_idx, alpha, grid, groupwise, method) on ``_atoms``; LTT takes the exact binomial
    p-value only if ``binomial`` (binary units without ltt_hb), Hoeffding-Bentkus otherwise (DEC33 item 12)."""
    out = {}
    for g in (OPEN, COASTAL) if groupwise else (None,):
        sc, w, n = _atoms(u, pre, cal_idx, g)
        out[g] = calibrate.crc(sc, w, n, alpha, grid) if method == "crc" else \
            calibrate.ltt(sc, w, n, alpha, grid, rule_v3.LTT_DELTA, binary=binomial)
    return out if groupwise else {OPEN: out[None], COASTAL: out[None]}


def _scene_parts(u: calibrate.Units, pre, idx_by_scene: Sequence[np.ndarray], loc_pos: np.ndarray,
                 t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(num, den) (S, len(RATIOS)) per scene of the drawn unit occurrences (repeats count) at the thresholds ``t`` (L,
    2) of their held-out location, as evaluate.summarise counts a unit: L_u = missed scorable ships / n'_u, the
    include_ak loss missed ships / n_u (AK-cell ships are never missed), kept iff score >= t; windows: kept over 1 per
    scene (every scene counted, with or without units)."""
    S = len(idx_by_scene)
    occ = np.concatenate(idx_by_scene) if S else np.empty(0, np.int64)
    sp = np.repeat(np.arange(S), [x.size for x in idx_by_scene])
    g = u.group[occ]
    t_occ = t[loc_pos[sp], g]
    keep = (u.score[occ] >= t_occ).astype(np.float64)
    rep, ship_idx = _ships_of(u, pre, occ)
    m = np.bincount(rep, weights=(u.ship_score[ship_idx] < t_occ[rep]).astype(np.float64), minlength=occ.size)
    ns, nsc = u.n_ships[occ], u.n_scorable[occ]
    loss, loss_a = m / np.maximum(nsc, 1), m / np.maximum(ns, 1)
    num, den = np.zeros((S, len(RATIOS))), np.zeros((S, len(RATIOS)))
    every = np.ones(occ.size, bool)
    for k, (weight, mask) in enumerate(((loss, nsc > 0), (loss_a, ns > 0), (keep, every))):
        for c, gm in enumerate((every, g == OPEN, g == COASTAL)):
            num[:, 3 * k + c] = np.bincount(sp[mask & gm], weights=weight[mask & gm], minlength=S)
            den[:, 3 * k + c] = np.bincount(sp[mask & gm], minlength=S)
    num[:, 9], den[:, 9] = np.bincount(sp, weights=m, minlength=S), np.bincount(sp, weights=ns, minlength=S)
    num[:, 10], den[:, 10] = num[:, 6], 1.0
    return num, den


def _ratios(num: np.ndarray, den: np.ndarray, loc_pos: np.ndarray, L: int):
    """(pooled (K,), per location (L, K), per scene (S, K)) ratios of scene parts; NaN where the denominator is 0."""
    ln, ld = np.zeros((L, num.shape[1])), np.zeros((L, num.shape[1]))
    np.add.at(ln, loc_pos, num)
    np.add.at(ld, loc_pos, den)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tuple(np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)
                     for n, d in ((num.sum(0), den.sum(0)), (ln, ld), (num, den)))


def _group_ratios(num: np.ndarray, den: np.ndarray, positions: Sequence[np.ndarray]) -> np.ndarray:
    """(G, K) pooled ratios of the scene parts of each group of scene positions; NaN where the denominator is 0."""
    n = np.array([num[p].sum(0) for p in positions]).reshape(len(positions), num.shape[1])
    d = np.array([den[p].sum(0) for p in positions]).reshape(len(positions), den.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)


def location_recalibrated_bootstrap(token, cal_units: calibrate.Units, eval_units: calibrate.Units,
                                    location: Mapping[int, int], scenes: Sequence[int], alpha: float,
                                    grid: np.ndarray, groupwise: bool, method: str, B: int = rule_v3.BOOTSTRAP_B,
                                    seed: int = rule_v3.BOOTSTRAP_SEED, ltt_hb: bool = False,
                                    groups: Optional[Mapping[str, Sequence[int]]] = None) -> dict:
    """Design (b') with recalibration in every replicate (s10 [A2], QC5; note 2 section 5): the resampling blocks of
    ``scenes`` (xstats.scene_blocks) drawn within each scene by xstats.block_draws_ragged(n_blocks, B, seed); for each
    held-out location the thresholds from the scorable ship-bearing units in the drawn blocks of the other locations'
    scenes (repeats count; AK units never calibrate), applied to the drawn units of the location's scenes.

    cal_units and eval_units: the same units (scene, score, group, block equal, else ValueError); ``grid`` starts at
    -inf (else ValueError; the feasibility of a count is calibrate's at that value); thresholds come from
    the losses of cal_units, the numbers from the ships of eval_units (item 9: another ship set). Thresholds: binary
    units xstats._holdout_thresholds (closed forms of CRC and LTT, delta rule_v3.LTT_DELTA; feasibility by calibrate's
    own rule for the count); fractional units calibrate.crc / calibrate.ltt on the atoms of the drawn indices (as
    calibrate.calibrate); with ``ltt_hb`` (exploratory 2 alone, DEC33 item 12) every LTT threshold of the point and the
    replicates is atoms + calibrate.ltt(..., binary=False) per group (Hoeffding-Bentkus), never the closed form.

    Returns {"locations", "scenes", "n_blocks", "B", "seed", "ltt_p_value" (None for CRC, "binomial" or
    "hoeffding_bentkus"), "replicates": {"pooled" (B, K), "per_location" (B, L, K), "per_scene" (B, S, K)} (K = RATIOS,
    NaN where undefined), "intervals": {"pooled": {name: interval}, "per_location": {location: {name: interval}},
    "per_scene": {scene: {name: interval}}} (interval: {"ci", "n_undefined", "n_blocks", "max_scene_blocks",
    "no_interval": None}: a location or scene with one block keeps its interval), "feasible": {group name: bool (B,
    L)}, "identity": the same computation on xstats.identity_draws: {"thresholds": {location: [open sea, coastal]},
    "feasible": {location: {group name: bool}}, "pooled": {name: value}, "per_location": {location: {name: value}},
    "per_scene": {scene: {name: value}}}}. The item compares "identity" with thresholds.json and designs.json
    (``_identity``).

    ``groups`` (item 8 per region under (b'), DEC34): {name: scenes, a non-empty subset of ``scenes``}; the result then
    also holds "groups" (the names in order) and "per_group" in "replicates" ((B, G, K)), "intervals" ({name: {ratio:
    interval}}, n_blocks over the group's scenes) and "identity" ({name: {ratio: value}}): the ratio pooled over the
    group's scenes in the same replicates, each scene at the thresholds of its held-out location. Without ``groups``
    the result is as above, key for key."""
    xguard.require_token(token, "the recalibrated intervals of design (b')")
    u, ev = cal_units, eval_units
    if u.n != ev.n or not all(np.array_equal(getattr(u, a), getattr(ev, a)) for a in ("scene", "score", "group")) \
            or not np.array_equal(np.asarray(u.block), np.asarray(ev.block)):
        raise ValueError("cal_units and eval_units must be the same units (scene, score, group and block)")
    if method not in ("crc", "ltt"):
        raise ValueError(f"method must be 'crc' or 'ltt', not {method!r}")
    scenes, grid = [int(k) for k in scenes], np.asarray(grid, dtype=np.float64)
    if grid.size == 0 or grid[0] != -np.inf:
        raise ValueError("the grid must start at -inf (as xp2calib's; the closed forms and the feasibility need it)")
    loc_pos, locs = xstats._location_positions(location, scenes)
    L, S = int(locs.size), len(scenes)
    at = {k: s for s, k in enumerate(scenes)}
    gnames = [str(x) for x in (groups or {})]
    if any(not list(groups[g]) or not set(int(k) for k in groups[g]) <= set(at) for g in (groups or {})) \
            or len(set(gnames)) != len(gnames):
        raise ValueError("every group must be a non-empty subset of the scenes, under a name of its own")
    gpos = [np.array(sorted({at[int(k)] for k in groups[g]}), dtype=np.int64) for g in (groups or {})]
    blocks = xstats.scene_blocks(u, scenes)
    nb = [len(b) for b in blocks]
    draws, offsets = xstats.block_draws_ragged(nb, B, seed)
    hb = bool(ltt_hb) and method == "ltt"
    binomial = u.binary and not hb
    pre_cal, pre_ev, feasible_n = _ship_order(u), _ship_order(ev), {}

    def feasible(n: int) -> bool:
        if n not in feasible_n:
            e = np.empty(0)
            feasible_n[n] = (calibrate.crc(e, e, n, alpha, _MINUS_INF) if method == "crc" else
                             calibrate.ltt(e, e, n, alpha, _MINUS_INF, rule_v3.LTT_DELTA, binary=True)).feasible
        return feasible_n[n]

    def one(row: np.ndarray):
        idx = xstats._replicate_indices(blocks, row, offsets)
        if binomial:
            t = xstats._holdout_thresholds(u, idx, loc_pos, L, alpha, grid, groupwise, method)
            allx = np.concatenate(idx) if S else np.empty(0, np.int64)
            li = np.repeat(loc_pos, [x.size for x in idx])
            sb = u.n_scorable[allx] > 0
            cnt = np.bincount(li[sb] * 2 + u.group[allx[sb]], minlength=2 * L).reshape(L, 2)
            n_other = cnt.sum(0)[None, :] - cnt if groupwise else np.repeat(cnt.sum() - cnt.sum(1), 2).reshape(L, 2)
            feas = np.vectorize(feasible, otypes=[bool])(n_other) if L else np.zeros((0, 2), bool)
        else:
            t, feas = np.empty((L, 2)), np.empty((L, 2), bool)
            for jl in range(L):
                cal = [idx[s] for s in range(S) if loc_pos[s] != jl]
                thr = _calibrate(u, pre_cal, np.concatenate(cal) if cal else np.empty(0, np.int64), alpha, grid,
                                 groupwise, method, binomial)
                t[jl] = [thr[OPEN].t, thr[COASTAL].t]
                feas[jl] = [thr[OPEN].feasible, thr[COASTAL].feasible]
        num, den = _scene_parts(ev, pre_ev, idx, loc_pos, t)
        return (t, feas, *_ratios(num, den, loc_pos, L), _group_ratios(num, den, gpos))

    K, G = len(RATIOS), len(gpos)
    rep_p, rep_l, rep_s = np.empty((B, K)), np.empty((B, L, K)), np.empty((B, S, K))
    rep_g, feas_b = np.empty((B, G, K)), np.empty((B, L, 2), bool)
    for b in range(B):
        _, feas_b[b], rep_p[b], rep_l[b], rep_s[b], rep_g[b] = one(draws[b])
    t1, f1, p1, l1, s1, g1 = one(xstats.identity_draws(nb)[0][0])
    names = calibrate.GROUP_NAMES

    def ivs(rep: np.ndarray, of: Sequence[int]) -> dict:
        n_of = [nb[s] for s in of]
        return {name: _interval(rep[:, k], n_blocks=int(sum(n_of)), max_scene_blocks=int(max(n_of, default=0)),
                                no_interval=None) for k, name in enumerate(RATIOS)}

    def values(row: np.ndarray) -> dict:
        return {name: _num(row[k]) for k, name in enumerate(RATIOS)}

    lids = [int(x) for x in locs]
    of_loc = [[s for s in range(S) if loc_pos[s] == jl] for jl in range(L)]
    out = {"locations": lids, "scenes": scenes, "n_blocks": nb, "B": int(B), "seed": int(seed),
            "ltt_p_value": None if method == "crc" else "binomial" if binomial else "hoeffding_bentkus",
            "replicates": {"pooled": rep_p, "per_location": rep_l, "per_scene": rep_s},
            "intervals": {"pooled": ivs(rep_p, range(S)),
                          "per_location": {lids[jl]: ivs(rep_l[:, jl], of_loc[jl]) for jl in range(L)},
                          "per_scene": {scenes[s]: ivs(rep_s[:, s], [s]) for s in range(S)}},
            "feasible": {names[g]: feas_b[:, :, g] for g in (OPEN, COASTAL)},
            "identity": {"thresholds": {lids[jl]: [float(t1[jl, 0]), float(t1[jl, 1])] for jl in range(L)},
                         "feasible": {lids[jl]: {names[g]: bool(f1[jl, g]) for g in (OPEN, COASTAL)}
                                      for jl in range(L)},
                         "pooled": values(p1), "per_location": {lids[jl]: values(l1[jl]) for jl in range(L)},
                         "per_scene": {scenes[s]: values(s1[s]) for s in range(S)}}}
    if groups is not None:
        out["groups"] = gnames
        out["replicates"]["per_group"] = rep_g
        out["intervals"]["per_group"] = {g: ivs(rep_g[:, i], [int(x) for x in gpos[i]]) for i, g in enumerate(gnames)}
        out["identity"]["per_group"] = {g: values(g1[i]) for i, g in enumerate(gnames)}
    return out


def _keep_fixed_fn(blocks: List[List[np.ndarray]], keep: np.ndarray, draws: np.ndarray,
                   offsets: np.ndarray) -> Callable:
    """keep_fn(b, s, pos) of a fixed keep set (rows 7 and 9b in the detection bootstrap): ``keep`` bool over the units
    that ``blocks`` (xstats.scene_blocks) index, read at the unit slots of the drawn block instance; as
    xstats.keep_all_fn with a fixed set."""
    keep = np.asarray(keep, dtype=bool)

    def fn(b: int, s: int, pos: int) -> np.ndarray:
        return keep[blocks[s][int(draws[b, offsets[s] + pos])]]

    return fn


def detection_bootstrap(token, matchers_by_row: Mapping[str, Sequence[Sequence[xstats.PointBlockMatcher]]],
                        keep_fns: Mapping[Tuple[str, Optional[float]], Callable], draws: np.ndarray,
                        offsets: np.ndarray, levels: Sequence[Optional[float]], n_scenes: int) -> dict:
    """The detection intervals (s11.4, QC5; DEC33 item 10) on one draw set (QC1): for every run (row, alpha) of
    ``keep_fns`` and every replicate, the matches of its drawn block instances (xstats._arm_matches with the matchers
    of its row, ``matchers_by_row[row]``: rows 1 and 2 have their own sets, xp2table._block_matchers(..., row)) pooled
    (evaluate.pool_matches); FP per scene (``n_scenes``) at every level by evaluate.fp_at_recall, +inf where the
    replicate does not reach it (none dropped; "n_unreached" counted); AP by evaluate.ap_voc, "ap_kept" = AP over that
    of row 2 (when ("2", None) is a run). ``keep_fns``: {run: factory(draws, offsets) -> keep_fn(b, s, pos)} (as
    xstats.LocationKeepFn, xstats.keep_all_fn or ``_keep_fixed_fn`` take them), so the engine builds the keep sets of
    the draws and of xstats.identity_draws itself. Before the replicates, xp2table._need_as_the_rule(r, n) runs for
    every defined level and every number of objects of a replicate and of the identity draws (xp2table._objects; DEC30
    item 1); a level None (r* null) is skipped there and has NaN replicates. Every row must have the same objects (the
    label rows of the blocks), else ValueError. A run over a subset of scenes (row 4o) is a call of its own on the
    columns of those scenes (``_draw_columns``), with row 2 on the same subset.

    Returns {"levels", "B", "n_scenes", "objects" (B,), "objects_identity", "runs": {run: {"fp" (B, n_levels), "ap"
    (B,), "ap_kept" (B,), "n_unreached" [per level, None for a level None], "point_blocks": {"fp": [per level: float,
    +inf unreached, None for a level None], "ap", "ap_kept"}}}}; "point_blocks" is the same on xstats.identity_draws
    (reported beside the read point, as H5's delta_blocks; DEC30 item 4)."""
    xguard.require_token(token, "the detection intervals")
    levels = [None if r is None else float(r) for r in levels]
    draws, offsets = np.asarray(draws, dtype=np.int64), np.asarray(offsets, dtype=np.int64)
    nb = np.diff(offsets)
    one = xstats.identity_draws(nb)
    objects = {}
    for row, ms in matchers_by_row.items():
        if [len(m) for m in ms] != nb.tolist():
            raise ValueError(f"row {row}: the matchers are not one per resampling block of the draws")
        objects[row] = (xp2table._objects(ms, draws, offsets), xp2table._objects(ms, *one))
    first = next(iter(objects.values()))
    for row, (o, i) in objects.items():
        if not (np.array_equal(o, first[0]) and np.array_equal(i, first[1])):
            raise ValueError(f"row {row}: other objects than the other rows")
    for r in levels:
        if r is not None:
            for n in np.unique(np.concatenate([first[0], first[1]])):
                xp2table._need_as_the_rule(r, int(n))

    def arm(row: str, factory: Callable, d: np.ndarray, o: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        keep_fn, fp, ap = factory(d, o), np.empty((d.shape[0], len(levels))), np.empty(d.shape[0])
        for b in range(d.shape[0]):
            conf, tp, n = evaluate.pool_matches(xstats._arm_matches(matchers_by_row[row], keep_fn, b, d[b], o))
            for k, r in enumerate(levels):
                at = None if r is None else evaluate.fp_at_recall(conf, tp, n, n_scenes, r)
                fp[b, k] = np.nan if at is None else at["fp_per_scene"] if at["reached"] else np.inf
            ap[b] = evaluate.ap_voc(conf, tp, n)
        return fp, ap

    runs = {}
    for run, factory in keep_fns.items():
        (fp, ap), (fp1, ap1) = arm(run[0], factory, draws, offsets), arm(run[0], factory, *one)
        runs[run] = {"fp": fp, "ap": ap,
                     "n_unreached": [None if r is None else int(np.isposinf(fp[:, k]).sum())
                                     for k, r in enumerate(levels)],
                     "point_blocks": {"fp": [None if r is None else float(fp1[0, k]) for k, r in enumerate(levels)],
                                      "ap": _num(ap1[0]), "ap1": ap1}}
    ref = runs.get(("2", None))
    for x in runs.values():
        ap1 = x["point_blocks"].pop("ap1")
        if ref is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                x["ap_kept"] = np.where(ref["ap"] > 0, x["ap"] / np.where(ref["ap"] > 0, ref["ap"], 1.0), np.nan)
                r1 = ref["point_blocks"]["ap"]
                x["point_blocks"]["ap_kept"] = _num(ap1[0] / r1) if r1 else None
    return {"levels": levels, "B": int(draws.shape[0]), "n_scenes": int(n_scenes), "objects": first[0],
            "objects_identity": int(first[1][0]), "runs": runs}


def _paired_difference(point_a: Optional[float], point_b: Optional[float], rep_a: np.ndarray,
                       rep_b: np.ndarray) -> dict:
    """Row 9 minus row 2 at r* (s11.4; DEC33 item 10; H5's conventions, xp2table.py:370-373, 418-422): per replicate
    the difference of the FP per scene, +inf when a is unreached (+inf) and b reached, -inf the other way, 0 when both
    are unreached (QC11), NaN where either is undefined; ``rep_a``, ``rep_b`` as ``detection_bootstrap`` gives them.
    The point: +inf if a misses (None), -inf if b misses, the difference otherwise; when both miss on the data (or r* is
    null) the point and the interval are null (printed "not defined"). Returns {"delta", "ci", "n_undefined",
    "n_plus_inf", "n_minus_inf", "both_unreached"}."""
    a, b = np.asarray(rep_a, dtype=np.float64), np.asarray(rep_b, dtype=np.float64)
    ua, ub = np.isposinf(a), np.isposinf(b)
    with np.errstate(invalid="ignore"):
        d = np.where(ua | ub, np.nan, a - b)
    defined = ~np.isnan(a) & ~np.isnan(b)
    d[defined & ua & ~ub], d[defined & ub & ~ua], d[defined & ua & ub] = np.inf, -np.inf, 0.0
    delta = None if point_a is None and point_b is None else math.inf if point_a is None else \
        -math.inf if point_b is None else float(point_a) - float(point_b)
    iv = _interval(d)
    return {"delta": delta, "ci": iv["ci"] if delta is not None else None, "n_undefined": iv["n_undefined"],
            "n_plus_inf": int(np.isposinf(d).sum()), "n_minus_inf": int(np.isneginf(d).sum()),
            "both_unreached": int((defined & ua & ub).sum())}


def kappa_bootstrap(token, a: np.ndarray, b: np.ndarray, blocks: List[List[np.ndarray]], draws: np.ndarray,
                    offsets: np.ndarray) -> dict:
    """The stratified resampling-block interval of a kappa (s11.5, s10; DEC33 item 8): ``a``, ``b`` the two bool
    indicators over the units in scope, ``blocks`` the resampling blocks of every D and T scene as indices into them
    (xstats.scene_blocks or the same blocks with units out of scope left out), draws within each scene (B 10,000);
    seamask.cohen_kappa of every replicate, NaN replicates counted as "n_undefined". With one block in every scene the
    interval is null, "one block" (every replicate would be the kappa).

    Identity: the replicate of xstats.identity_draws equals seamask.cohen_kappa(a, b) exactly (so the blocks cover
    every unit once), or IdentityMismatch. Returns {"kappa" (None if undefined), "ci", "n_undefined", "B", "n_blocks",
    "max_scene_blocks", "no_interval", "replicates"}."""
    xguard.require_token(token, "the kappa intervals")
    a, b = np.asarray(a, dtype=bool).ravel(), np.asarray(b, dtype=bool).ravel()
    nb = [len(x) for x in blocks]
    draws, offsets = xstats._check_draws(draws, offsets, nb)

    def kappa(row: np.ndarray) -> float:
        parts = xstats._replicate_indices(blocks, row, offsets)
        idx = np.concatenate(parts) if parts else np.empty(0, np.int64)
        return seamask.cohen_kappa(a[idx], b[idx])

    point = seamask.cohen_kappa(a, b)
    _identity("kappa", kappa(xstats.identity_draws(nb)[0][0]), point, exact=True)
    extra = {"B": int(draws.shape[0]), "n_blocks": int(sum(nb)), "max_scene_blocks": int(max(nb, default=0))}
    if extra["max_scene_blocks"] <= 1:
        return {"kappa": _num(point), "ci": None, "n_undefined": 0, **extra, "no_interval": ONE_BLOCK,
                "replicates": None}
    rep = np.array([kappa(row) for row in draws])
    return {"kappa": _num(point), **_interval(rep), **extra, "no_interval": None, "replicates": rep}


_COUNTS = ("tp", "fp", "fn")


def _f1_scene_counts(pred_rc: Sequence[np.ndarray], gt_rc: Sequence[np.ndarray], low_rc: Sequence[np.ndarray],
                     gt_distance_km: Sequence[np.ndarray], contours_rc: Sequence[np.ndarray],
                     gt_is_vessel: Sequence[np.ndarray], gt_file_row: Optional[Sequence[np.ndarray]],
                     low_file_row: Optional[Sequence[np.ndarray]]) -> List[dict]:
    """Per scene (the order of the lists, as xp2table.official_rows passes them) the official counts of one run:
    {"f1_d": [tp, fp, fn]} from xdetect.official_f1 and {"f1_s": [tp, fp, fn]} from xdetect.official_f1_shore (their
    "per_scene"; an unscored scene has zeros), and {"vessel": [hits, rows]}: rows = the vessel rows of a scene that
    F1_D scores, counted with xdetect.vessel_recall's own rule (missing_is_vessel=True), hits = round(recall x rows)
    of xdetect.vessel_recall called on that scene alone (0 without rows). Identity: the sums equal the pooled counts
    exactly and hits / rows the vessel recall over all scenes (isclose), or IdentityMismatch."""
    files = {"gt_file_row": gt_file_row, "low_file_row": low_file_row}
    d = xdetect.official_f1(pred_rc, gt_rc, low_rc, **files)
    s = xdetect.official_f1_shore(pred_rc, gt_rc, low_rc, gt_distance_km, contours_rc, **files)
    v = xdetect.vessel_recall(pred_rc, gt_rc, gt_is_vessel, low_rc, missing_is_vessel=True, **files)
    out = []
    for k in range(len(pred_rc)):
        rows = int(xdetect._vessel_flags(gt_is_vessel[k], True).sum()) if d["per_scene"][k]["scored"] else 0
        hits = 0
        if rows:
            one = {key: None if x is None else [x[k]] for key, x in files.items()}
            hits = int(round(xdetect.vessel_recall([pred_rc[k]], [gt_rc[k]], [gt_is_vessel[k]], [low_rc[k]],
                                                   missing_is_vessel=True, **one) * rows))
        out.append({"f1_d": [int(d["per_scene"][k][c]) for c in _COUNTS],
                    "f1_s": [int(s["per_scene"][k][c]) for c in _COUNTS], "vessel": [hits, rows]})
    for name, pooled in (("f1_d", d), ("f1_s", s)):
        for i, c in enumerate(_COUNTS):
            _identity(f"{name} {c}", sum(x[name][i] for x in out), pooled[c], exact=True)
    hits, rows = (sum(x["vessel"][i] for x in out) for i in (0, 1))
    _identity("vessel recall", hits / rows if rows else None, v)
    return out


def f1_bootstrap(token, per_scene: Mapping[int, Mapping[str, Sequence[int]]], location: Mapping[int, int],
                 B: int = rule_v3.BOOTSTRAP_B, seed: int = rule_v3.BOOTSTRAP_SEED) -> dict:
    """Official F1_D, F1_S and vessel recall (s8.12, s11.11; DEC33 item 8, looser than QC5): a location-cluster
    bootstrap of the per-scene counts (``_f1_scene_counts``, keyed by T scene index), c_F1 and the thresholds fixed;
    the locations of the scenes drawn with replacement (the draws of stats.scene_cluster_bootstrap for that number of
    locations and ``seed``); F1 (xdetect._prf) and recall from the pooled sums of every replicate; an unscored scene
    stays unscored (zeros); a replicate without a vessel row has an undefined recall. One location: no interval.

    Returns {"n_locations", "B", "seed", "identity": {"f1_d": {"tp", "fp", "fn"}, "f1_s": {...}, "vessel": {"hits",
    "rows"}}, "f1_d", "f1_s", "vessel_recall": {"point", "ci", "n_undefined", "n_locations", "no_interval",
    "replicates"}}; the item compares "identity" with official_f1.json exactly (vessel recall isclose)."""
    xguard.require_token(token, "the official F1 intervals")
    locs = sorted({int(location[k]) for k in per_scene})
    pos, L = {x: i for i, x in enumerate(locs)}, len(locs)
    c = np.zeros((L, 8), np.int64)
    for k, x in per_scene.items():
        c[pos[int(location[k])]] += [*x["f1_d"], *x["f1_s"], *x["vessel"]]
    tot = c.sum(axis=0)

    def f1(t: np.ndarray) -> float:
        return xdetect._prf(int(t[0]), int(t[1]), int(t[2]))[2]

    points = {"f1_d": f1(tot[0:3]), "f1_s": f1(tot[3:6]), "vessel_recall": tot[6] / tot[7] if tot[7] else None}
    out = {"n_locations": L, "B": int(B), "seed": int(seed),
           "identity": {"f1_d": dict(zip(_COUNTS, map(int, tot[0:3]))), "f1_s": dict(zip(_COUNTS, map(int, tot[3:6]))),
                        "vessel": {"hits": int(tot[6]), "rows": int(tot[7])}}}
    if L <= 1:
        for name, p in points.items():
            out[name] = {"point": _num(p), "ci": None, "n_undefined": 0, "n_locations": L,
                         "no_interval": ONE_LOCATION, "replicates": None}
        return out
    sums = c[np.random.default_rng(seed).integers(0, L, size=(int(B), L))].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = {"f1_d": np.array([f1(r[0:3]) for r in sums]), "f1_s": np.array([f1(r[3:6]) for r in sums]),
                "vessel_recall": np.where(sums[:, 7] > 0, sums[:, 6] / np.maximum(sums[:, 7], 1), np.nan)}
    for name, p in points.items():
        out[name] = {"point": _num(p), **_interval(reps[name]), "n_locations": L, "no_interval": None,
                     "replicates": reps[name]}
    return out


def frontier(token, units: calibrate.Units, grid: np.ndarray, group: Optional[int],
             extra_thresholds: Sequence[float] = ()) -> dict:
    """Fig. 2 data (note 3 section 1.4 under the token; critic L): the in-sample single-threshold curve of one screen
    on ``units`` (the T units) for ``group`` (OPEN, COASTAL; None: all units): at every threshold t of ``grid`` the
    kept fraction (a unit is kept iff its score >= t, so AK units always) and the SMR S(t) / n by calibrate.atoms and
    calibrate.loss_sums over its scorable ship-bearing units, never above 1 (the float sum of the weights 1 / n' can
    pass n in the last digit, and C8 refuses that); only the grid values where (kept, smr) changes are kept (the first
    value of every run), plus ``extra_thresholds`` (S-CFAR's three nominal thresholds), marked "extra".

    Returns {"threshold", "kept_fraction", "smr" (NaN where undefined), "extra" (bool)}, numpy arrays in threshold
    order (a grid value before an equal extra one), and "n_units", "n_scorable_ship_bearing"."""
    xguard.require_token(token, "the frontier of Fig. 2")
    grid, extra = np.asarray(grid, dtype=np.float64), np.asarray(extra_thresholds, dtype=np.float64).ravel()
    sel = np.arange(units.n) if group is None else np.flatnonzero(units.group == group)
    scores = np.sort(units.score[sel])
    sc, w, n = calibrate.atoms(units, sel)

    def at(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        kept = (scores.size - np.searchsorted(scores, t, side="left")) / scores.size if scores.size else \
            np.full(t.shape, np.nan)
        return kept, np.minimum(calibrate.loss_sums(sc, w, t) / n, 1.0) if n else np.full(t.shape, np.nan)

    kg, sg = at(grid)
    change = np.ones(grid.size, bool)
    change[1:] = ~((kg[1:] == kg[:-1]) | (np.isnan(kg[1:]) & np.isnan(kg[:-1]))) | \
        ~((sg[1:] == sg[:-1]) | (np.isnan(sg[1:]) & np.isnan(sg[:-1])))
    ke, se = at(extra)
    thr = np.concatenate([grid[change], extra])
    order = np.argsort(thr, kind="stable")
    return {"threshold": thr[order], "kept_fraction": np.concatenate([kg[change], ke])[order],
            "smr": np.concatenate([sg[change], se])[order],
            "extra": np.concatenate([np.zeros(int(change.sum()), bool), np.ones(extra.size, bool)])[order],
            "n_units": int(sel.size), "n_scorable_ship_bearing": int(n)}


# ----- items of builder S1 (joined)

#: the fields of an entry of ENTRIES that name a run in the secondary files
_DESIGNS_KEY_FIELDS = ("design", "screen", "form", "alpha", "method", "cal_pool")
#: design (d) (s5.5; critic R): the ratios that need the threshold of one group, and those of all units, which need
#: every threshold of the fold
_DESIGNS_D_SCOPES: Mapping[str, Tuple[str, ...]] = {
    **{g: tuple(n for n in RATIOS if n.endswith("_" + g)) for g in xcalibrate.GROUP_NAMES.values()},
    "all": tuple(n for n in RATIOS if not n.endswith(tuple("_" + g for g in xcalibrate.GROUP_NAMES.values())))}
_DESIGNS_GROUP_CODE = {name: g for g, name in xcalibrate.GROUP_NAMES.items()}
#: the ratios of the secondary losses (i) to (iii) (rule section 2.7): their keep set is the primary one
_LOSSES_RATIOS = tuple(n for n in RATIOS if n.startswith(("smr", "ship_weighted")))
#: item 8 (s11.8): the S-CFAR runs of Table I and the fields of evaluate.summarise that the item reports
_AK_ROWS = ("7", "8", "9", "9b")
_AK_FIELDS = tuple(f"{k}{g}" for k in ("smr", "smr_all", "n_ship_bearing", "n_ship_bearing_all", "n_ak", "n_minus_inf")
                   for g in ("", "_open_sea", "_coastal")) + ("n_ship_bearing_minus_inf",)
#: item 8 per region: the ratios of _AK_FIELDS, which get an interval (DEC33 item 8, "one region"; DEC34 for (b'))
_AK_RATIOS = tuple(f"{k}{g}" for k in ("smr", "smr_all") for g in ("", "_open_sea", "_coastal"))
#: item 10: the content of the phase-1 G1 record (xphase1.g1_record), without its time, inputs and machine fields
_G1_FIELDS = ("verdict", "gate", "descriptive", "descriptive_never_gates", "max_kept", "target_smr", "grouping",
              "ship_set", "label_errors_excluded", "n_units", "rule_version")
#: item 13: the shares of xmask.item13_report and the counts behind them (denominator: every ship of T)
_FAR_SHARES = {"share_far_of_T": "n_far", "share_unavailable_of_T": "n_unavailable"}


def _designs_key(e: Mapping) -> tuple:
    """(design, screen, form, alpha, method) of an entry of thresholds.json or designs.json."""
    return tuple(e[k] for k in ("design", "screen", "form", "alpha", "method"))


def _designs_points(pooled: Mapping, n_eval: int) -> dict:
    """The RATIOS of an evaluate.summarise result; the windows per scene over every evaluation scene, those without a
    unit counted (entry 33 (e), xp2table.py:124-129)."""
    out = {n: pooled[n] for n in RATIOS if n != "windows_per_scene"}
    out["windows_per_scene"] = pooled["kept"] / n_eval if n_eval else None
    return out


def _designs_table_points(x: Mapping) -> dict:
    """The RATIOS of a run of table1_rows.json (rows or nominal), the windows per scene as Table I has them."""
    return {**{n: x["pooled"][n] for n in RATIOS if n != "windows_per_scene"},
            "windows_per_scene": x["windows_per_scene"]}


def _designs_ci(intervals: Mapping, names: Sequence[str] = RATIOS, points: Optional[Mapping] = None) -> dict:
    """{name: an engine's interval as written}: without its replicates, with the identity values ``points`` of
    location_recalibrated_bootstrap as "point" where given."""
    out = {}
    for n in names:
        out[n] = {k: v for k, v in intervals[n].items() if k != "replicates"}
        if points is not None:
            out[n]["point"] = points[n]
    return out


def _designs_same(what: str, ci: Mapping, want: Mapping, names: Sequence[str] = RATIOS) -> None:
    """IdentityMismatch unless the points of the intervals reproduce the numbers ``want`` (sheet section 5.1)."""
    for n in names:
        _identity(f"{what}, {n}", ci[n]["point"], want[n])


def _designs_by_location(token, j: xp2calib.Joined, units: calibrate.Units, folds: Sequence) -> dict:
    """Design (b), (d-b) and the regions: location_cluster over the locations of the folds' evaluation scenes, the
    thresholds fixed (s10, QC5; DEC33 item 8), as written."""
    of_scene = {int(k): j.location[int(k)] for f in folds for k in getattr(f, "fold", f).eval_scenes}
    parts = cluster_parts(token, units, folds, [of_scene.get(int(k)) for k in units.scene], of_scene,
                          sorted(set(of_scene.values())))
    return _designs_ci(location_cluster(token, parts["parts"]))


def _designs_by_block(token, units: calibrate.Units, folds: Sequence, scenes: Sequence[int]) -> dict:
    """Design (a), (d-a), the nominal runs of (b') and one location or T scene under (b): fixed_block_bootstrap over
    the resampling blocks of ``scenes``, drawn within each scene, the thresholds fixed (QC5; DEC33 item 8), as
    written."""
    of_unit, clusters, n_blocks = _block_clusters(units, scenes)
    parts = cluster_parts(token, units, folds, of_unit, None, clusters)
    return _designs_ci(fixed_block_bootstrap(token, parts["parts"], *xstats.block_draws_ragged(n_blocks)))


def _designs_recalibrated(token, j: xp2calib.Joined, e: Mapping, units: calibrate.Units,
                          ship_units: Optional[calibrate.Units] = None) -> dict:
    """Design (b'): location_recalibrated_bootstrap of the entry ``e`` of thresholds.json, the thresholds from the
    primary losses of ``units``, the numbers from ``ship_units`` (another ship set, item 9) or ``units``. Its identity
    draws must give the thresholds and the feasibility of every fold of the entry, or IdentityMismatch."""
    boot = location_recalibrated_bootstrap(token, units, units if ship_units is None else ship_units, j.location,
                                           j.scene_sets[e["cal_pool"]], e["alpha"], xp2calib._grid(e["screen"]),
                                           e["form"] == "groupwise", e["method"])
    index = {s: k for k, s in enumerate(j.table.scenes)}
    for f in e["folds"]:
        loc = j.location[index[f["eval"][0]]]
        for g, name in xcalibrate.GROUP_NAMES.items():
            _identity(f"threshold, {name}", boot["identity"]["thresholds"][loc][g], float(f[name]["t"]), exact=True)
            _identity(f"feasible, {name}", boot["identity"]["feasible"][loc][name], f[name]["feasible"], exact=True)
    return boot


def _designs_subsets(token, j: xp2calib.Joined, units: calibrate.Units,
                     scopes: Sequence[Tuple[Sequence[str], Sequence]]) -> dict:
    """QC8 (a), s2.9: the revisited and the new T scenes of design (a) or (d-a), each with its points and intervals
    (fixed block over its scenes). ``scopes``: [(names, the folds they come from)]; no fold (design (d-a), the group
    infeasible) gives null."""
    out = {}
    for which, scenes in zip(("revisited", "new"), _revisited(j)):
        ci = {}
        for names, folds in scopes:
            sub = _subset_folds(units, folds, scenes) if folds and scenes else []
            got = _designs_by_block(token, units, sub, scenes) if sub else dict.fromkeys(names)
            ci.update({n: got[n] for n in names})
        out[which] = {"n_scenes": len(scenes), "point": {n: None if v is None else v["point"] for n, v in ci.items()},
                      "ci": ci}
    return out


def _designs_d(token, j: xp2calib.Joined, e: Mapping, units: calibrate.Units, folds: Sequence) -> dict:
    """Design (d) (s5.5; critic R; DEC33 item 8): every number of a group from the folds where that group is feasible,
    every number of all units from the folds where every threshold is feasible ("k of m"); no feasible fold gives
    null, never a keep-all number. (d-a): fixed block over T; (d-b): location-cluster over the locations of those
    folds. The points must be those of xcalibrate.summarise_location_folds of designs.json (``e["summary"]``)."""
    groupwise, m, scopes = e["form"] == "groupwise", len(folds), []
    ci, feasible = {}, {}
    for scope, names in _DESIGNS_D_SCOPES.items():
        ok = [lf.fold for lf in folds if (all(lf.feasible.values()) if scope == "all" else
                                          lf.feasible[_DESIGNS_GROUP_CODE[scope] if groupwise else None])]
        feasible[scope] = f"{len(ok)} of {m}"
        scopes.append((names, ok))
        if not ok:
            ci.update(dict.fromkeys(names))
            continue
        scenes = [k for f in ok for k in f.eval_scenes]
        got = (_designs_by_block(token, units, ok, scenes) if e["design"] == "d_a" else
               _designs_by_location(token, j, units, ok))
        ci.update({n: got[n] for n in names})
        ref, tail = (e["summary"]["all"], "") if scope == "all" else (e["summary"]["groups"][scope], "_" + scope)
        _identity(f"design (d), smr{tail}", got["smr" + tail]["point"], ref["smr"])
        _identity(f"design (d), kept_fraction{tail}", got["kept_fraction" + tail]["point"], ref["kept_fraction"])
    out = {"ci": ci, "folds_feasible": feasible}
    if e["design"] == "d_a":
        out.update({k: {**v, "folds_feasible": feasible} for k, v in _designs_subsets(token, j, units, scopes).items()})
    return out


def _designs_entry(token, j: xp2calib.Joined, thresholds: Mapping, e: Mapping, stored: Mapping,
                   row: Optional[Mapping]) -> dict:
    """The intervals of one entry ``e`` of thresholds.json by the method of its design (QC5; DEC33 item 8), their
    points against ``stored`` (its entry of designs.json) and, for a run of Table I, against ``row`` (table1_rows.json);
    designs (a) and (d-a) also with their revisited and new T scenes (QC8)."""
    units, folds = xp2table.entry_folds(token, j, _designs_key(e), thresholds)
    if e["design"] in ("d_a", "d_b"):
        return _designs_d(token, j, {**e, "summary": stored["summary"]}, units, folds)
    if e["design"] == "b_prime":
        boot = _designs_recalibrated(token, j, e, units)
        ci = _designs_ci(boot["intervals"]["pooled"], points=boot["identity"]["pooled"])
    elif e["design"] == "b":
        ci = _designs_by_location(token, j, units, folds)
    else:
        ci = _designs_by_block(token, units, folds, j.scene_sets["T"])
    _designs_same("design entry", ci, _designs_points(stored["pooled"], sum(len(f["eval"]) for f in e["folds"])))
    if row is not None:
        _designs_same("Table I run", ci, _designs_table_points(row))
    out = {"ci": ci}
    if e["design"] == "a":
        out.update(_designs_subsets(token, j, units, [(RATIOS, folds)]))
    return out


def _designs_c(gate_v: Mapping) -> List[dict]:
    """Design (c) (QC5; DEC33 item 8): per combination of gate_v.json and column the 2.5th and 97.5th percentiles of
    the defined split values (xstats.percentile_ci_inf), "spread over the splits", never a confidence interval."""
    out = []
    for c in gate_v["combinations"]:
        columns = {}
        for col, values in c["splits"].items():
            v = np.array([float(x) for x in values if x is not None], dtype=np.float64)
            v = v[~np.isnan(v)]
            columns[col] = {"spread_2p5_97p5": [float(x) for x in xstats.percentile_ci_inf(v)] if v.size else None,
                            "n_defined": int(v.size)}
        out.append({**{k: c[k] for k in ("screen", "form", "alpha", "method")}, "columns": columns})
    return out


def run_designs(token, j: xp2calib.Joined, thresholds: Mapping, designs: Mapping, gate_v: Mapping,
                rows: Mapping) -> dict:
    """secondary_designs.json: items 1 and 3 and exploratory 1 (note 2 section 6.1; sheet 5.2). ``thresholds``,
    ``designs``, ``gate_v``, ``rows``: the parsed thresholds.json, designs.json, gate_v.json and table1_rows.json.

    Per entry of thresholds.json (CRC and LTT; the LTT entries are item 3): its point read from designs.json, its
    interval by its design (B 10,000, QC5; DEC33 items 7, 8): (a) and (d-a) fixed block over T, (b) and (d-b)
    location-cluster, (b') recalibrated in every replicate; designs (a) and (d-a) also over the revisited and the new
    T scenes (QC8); design (d) on the feasible folds alone, "folds_feasible" as "k of m" (critic R); the folds whose
    threshold of a group is infeasible ("folds_infeasible"); "exploratory 1" on CFAR_VV, CFAR_VH and CFAR_DB. The
    nominal runs of (b) and (b') with their intervals; design (c) as the spread of gate_v.json. "rows": the entry of
    every calibrated Table I row (xp2table.ROW_ENTRY), so the infeasible folds read per row, alpha and group. Row 4o
    has no LTT entry: "not computed (s4)" (QC16 (a)). Every point is identity-checked (sheet section 5.1)."""
    xguard.require_token(token, "the secondary designs")
    if [_designs_key(e) for e in thresholds["entries"]] != [_designs_key(e) for e in designs["entries"]]:
        raise ValueError("thresholds.json and designs.json hold other entries")
    table = {(x["row"], x["alpha"]): x for x in rows["rows"]}
    of_row = {(*xp2table.ROW_ENTRY[r], a, "crc"): table[r, a] for r, a in xp2table.RUNS if r in xp2table.ROW_ENTRY}
    entries = []
    for e, stored in zip(thresholds["entries"], designs["entries"]):
        groups = xcalibrate.GROUP_NAMES.values()
        entries.append({
            **{k: e[k] for k in _DESIGNS_KEY_FIELDS},
            "label": "exploratory 1" if e["screen"] in EXPLORATORY_1 else "secondary",
            "point": stored["summary" if e["design"] in ("d_a", "d_b") else "pooled"], "n_folds": len(e["folds"]),
            "folds_infeasible": {g: sum(not f[g]["feasible"] for f in e["folds"]) for g in groups},
            **_designs_entry(token, j, thresholds, e, stored, of_row.get(_designs_key(e)))})
    nominal, stored_nominal = [], {(x["design"], x["pfa"]): x for x in rows["nominal"]}
    for design in ("b", "b_prime"):
        for pfa in rule_v3.NOMINAL_PFAS:
            units, folds = xp2table.nominal_folds(token, j, design, pfa)
            ci = (_designs_by_location(token, j, units, folds) if design == "b" else
                  _designs_by_block(token, units, folds, j.scene_sets["T"]))
            x = stored_nominal[design, pfa]
            _designs_same("nominal run", ci, _designs_table_points(x))
            nominal.append({"design": design, "pfa": pfa, "point": x["pooled"],
                            "windows_per_scene": x["windows_per_scene"], "ci": ci})
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "entries": entries, "nominal": nominal,
            "design_c": _designs_c(gate_v), "rows": {r: list(v) for r, v in xp2table.ROW_ENTRY.items()},
            "row_4o_ltt": "not computed (s4)"}


def _locations_tables(token, j: xp2calib.Joined, units: calibrate.Units, folds: Sequence,
                      boot: Optional[Mapping]) -> dict:
    """Item 2 (s11.2; QC6 (a)): per held-out location (one fold each in (b), (b') and the nominal runs) and per T scene
    of the folds, the points of evaluate.summarise with their intervals: from ``boot`` (design (b'), the same
    replicates) or, thresholds fixed, from fixed_block_bootstrap within the location's or the scene's own blocks
    (DEC33 items 8, 9). Each point is identity-checked against evaluate.summarise_folds on the same folds."""
    t, per_location, per_scene = set(j.scene_sets["T"]), [], {}

    def numbers(p: Mapping, n_scenes: int) -> dict:
        return {"n_scenes": n_scenes, **{k: p[k] for k in ("n_units", "kept", "n_ship_bearing", "n_ships")},
                **_designs_points(p, n_scenes)}

    for f, row in zip(folds, evaluate.summarise_folds(units, folds)["folds"]):
        loc = j.location[f.eval_scenes[0]]
        point = {"location": loc, **numbers(row, len(f.eval_scenes))}
        ci = (_designs_by_block(token, units, [f], f.eval_scenes) if boot is None else
              _designs_ci(boot["intervals"]["per_location"][loc], points=boot["identity"]["per_location"][loc]))
        _designs_same("per location", ci, point)
        per_location.append({**point, "ci": ci})
        for k in (k for k in f.eval_scenes if k in t):
            sub = _subset_folds(units, [f], [k])
            point = numbers(evaluate.summarise_folds(units, sub)["pooled"], 1)
            ci = (_designs_by_block(token, units, sub, [k]) if boot is None else
                  _designs_ci(boot["intervals"]["per_scene"][k], points=boot["identity"]["per_scene"][k]))
            _designs_same("per T scene", ci, point)
            per_scene[j.table.scenes[k]] = {**point, "ci": ci}
    return {"per_location": per_location, "per_t_scene": per_scene}


def _locations_same_run(what: str, units: calibrate.Units, folds: Sequence, want: Mapping) -> None:
    """IdentityMismatch unless the folds rebuilt from thresholds.json give the pooled numbers of their result file."""
    got = _designs_points(evaluate.summarise_folds(units, folds)["pooled"], 1)
    for n in RATIOS:
        if n != "windows_per_scene":
            _identity(f"{what}, {n}", got[n], want[n])


def run_locations(token, j: xp2calib.Joined, thresholds: Mapping, designs: Mapping, rows: Mapping) -> dict:
    """secondary_locations.json: item 2 and the nominal runs per location (note 2 section 6.2; sheet 5.2; DEC33 items
    8, 9): per run of (b) and (b') (every entry, CRC and LTT, and the nominal runs at the three Pfa) "per_location" and
    "per_t_scene" (QC6 (a)), points and intervals ((b'): location_recalibrated_bootstrap; (b) and the nominal runs:
    fixed_block_bootstrap within the location's or the scene's own blocks; B 10,000). The folds of a run must give its
    pooled numbers of designs.json or table1_rows.json. The Fig. 1 rows of R8b are among these runs."""
    xguard.require_token(token, "the secondary numbers per location")
    stored = {_designs_key(e): e for e in designs["entries"]}
    runs = []
    for e in thresholds["entries"]:
        if e["design"] not in ("b", "b_prime"):
            continue
        units, folds = xp2table.entry_folds(token, j, _designs_key(e), thresholds)
        _locations_same_run("design entry", units, folds, stored[_designs_key(e)]["pooled"])
        boot = _designs_recalibrated(token, j, e, units) if e["design"] == "b_prime" else None
        runs.append({**{k: e[k] for k in _DESIGNS_KEY_FIELDS}, **_locations_tables(token, j, units, folds, boot)})
    nominal, stored_nominal = [], {(x["design"], x["pfa"]): x for x in rows["nominal"]}
    for design in ("b", "b_prime"):
        for pfa in rule_v3.NOMINAL_PFAS:
            units, folds = xp2table.nominal_folds(token, j, design, pfa)
            _locations_same_run("nominal run", units, folds, stored_nominal[design, pfa]["pooled"])
            nominal.append({"design": design, "pfa": pfa, **_locations_tables(token, j, units, folds, None)})
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "runs": runs, "nominal": nominal}


#: item 8 per region: how the intervals of a run are made (DEC33 item 8; DEC34: recalibrated under (b'))
_AK_REGION_METHODS = {False: "location-cluster over the region's locations, thresholds fixed",
                      True: "stratified resampling-block with recalibration, the region's scenes pooled"}


def _ak_recalibrated(token, j: xp2calib.Joined, e: Mapping, units: calibrate.Units, folds: Sequence,
                     regions: Mapping[str, Sequence[int]]) -> dict:
    """Rows 8 and 9 (design (b')) per region (DEC34; QC5 (b'), as DEC33 item 8 per location): the replicates of
    location_recalibrated_bootstrap of the entry ``e`` with the regions as groups, thresholds calibrated again in
    every replicate from the drawn blocks of the other locations. Its identity draws must give the thresholds and the
    feasibility of every fold, or IdentityMismatch."""
    boot = location_recalibrated_bootstrap(token, units, units, j.location, j.scene_sets[e["cal_pool"]], e["alpha"],
                                           xp2calib._grid(e["screen"]), e["form"] == "groupwise", e["method"],
                                           groups=regions)
    for f in folds:
        loc = j.location[f.eval_scenes[0]]
        for g, name in xcalibrate.GROUP_NAMES.items():
            want = xp2calib._threshold(f, g)
            _identity(f"item 8 threshold, {name}", boot["identity"]["thresholds"][loc][g], float(want["t"]),
                      exact=True)
            _identity(f"item 8 feasible, {name}", boot["identity"]["feasible"][loc][name], want["feasible"],
                      exact=True)
    return boot


def _ak_region_numbers(token, j: xp2calib.Joined, units: calibrate.Units, folds: Sequence,
                       entry: Optional[Mapping] = None) -> dict:
    """{region: the _AK_FIELDS of evaluate.summarise over the region's evaluation scenes and "ci": intervals of the
    _AK_RATIOS} (s11.8 [A2]; critic R; DEC33 item 8, "one region"; recheck la-1): with ``entry`` (rows 8 and 9,
    design (b'); DEC34) from the recalibrated replicates of ``_ak_recalibrated``, else location-cluster over the
    region's locations, the thresholds fixed (a region of one location: "one location"); each point identity-checked
    against the region's number."""
    scenes = [k for f in folds for k in f.eval_scenes]
    regions = {r: [k for k in scenes if j.table.region_of_scene[k] == r]
               for r in sorted({j.table.region_of_scene[k] for k in scenes})}
    boot = None if entry is None else _ak_recalibrated(token, j, entry, units, folds, regions)
    out = {}
    for r, mine in regions.items():
        sub = _subset_folds(units, folds, mine)
        p = evaluate.summarise_folds(units, sub)["pooled"]
        if boot is None:
            ci = {n: x for n, x in _designs_by_location(token, j, units, sub).items() if n in _AK_RATIOS}
        else:
            ci = {n: {**x, "B": boot["B"], "n_locations": len({j.location[k] for k in mine})} for n, x in
                  _designs_ci(boot["intervals"]["per_group"][r], _AK_RATIOS, boot["identity"]["per_group"][r]).items()}
        _designs_same("item 8 per region", ci, p, _AK_RATIOS)
        out[r] = {**{f: p[f] for f in _AK_FIELDS}, "ci": ci}
    return out


def _ak_folds(token, j: xp2calib.Joined, row: str,
              alpha: Optional[float]) -> Tuple[calibrate.Units, list, Optional[Mapping]]:
    """(units, folds, the entry of a (b') row or None) of an S-CFAR run of Table I without thresholds.json, which
    run_ak does not read: row 7 the nominal folds of (b') (xp2table.row_folds), rows 8, 9 and 9b their entry of
    xp2calib.ENTRIES calibrated again by xp2calib._design_folds on the units of xp2calib.run_designs (the code behind
    thresholds.json, deterministic); the caller checks them against table1_rows.json. The entry is given for rows 8
    and 9 (design (b')), whose region intervals calibrate again (DEC34)."""
    if row == "7":
        return (*xp2table.nominal_folds(token, j, "b_prime", rule_v3.NOMINAL_PFA_TABLE), None)
    (e,) = [x for x in xp2calib.ENTRIES if _designs_key(x) == (*xp2table.ROW_ENTRY[row], alpha, "crc")]
    pool = j.scene_sets[e["cal_pool"]]
    units = xp2calib._units(j, e["screen"], sorted({*pool, *j.scene_sets["T"]}) if e["design"] == "a" else pool)
    return units, xp2calib._design_folds(j, e, units), e if e["design"] == "b_prime" else None


def _ak_run(token, j: xp2calib.Joined, units: calibrate.Units, folds: Sequence, point: Mapping,
            entry: Optional[Mapping] = None) -> dict:
    """One S-CFAR run of item 8: its fields read from the result file (``point``) and per region with intervals (with
    ``entry``, a (b') row: recalibrated; "per_region_method" says which); the folds must give the numbers read, or
    IdentityMismatch."""
    got = evaluate.summarise_folds(units, folds)["pooled"]
    for f in _AK_FIELDS:
        _identity(f"item 8, {f}", got[f], point[f], exact=f.startswith("n_"))
    return {"point": {f: point[f] for f in _AK_FIELDS},
            "per_region": _ak_region_numbers(token, j, units, folds, entry),
            "per_region_method": _AK_REGION_METHODS[entry is not None]}


def run_ak(token, j: xp2calib.Joined, rows: Mapping, e1: Mapping, d_counts: Mapping, t_counts: Mapping,
           item15_d: Mapping, item15_t: Mapping) -> dict:
    """secondary_ak.json: item 8 (note 2 section 6.6; sheet 5.2): the AK and no-sea units per group and scene (the
    totals per scene read from ``d_counts`` and ``t_counts``, the phase-1 pass_b and the t_item8_completion counts,
    and checked against the unit table), over D, T, both and per region; for the S-CFAR runs (rows 7, 8, 9 and 9b at
    every alpha, the nominal runs, E1) the SMR over all ship-bearing units (AK at loss 0) beside the primary SMR, read,
    and per region (critic R) from their folds (``_ak_folds``; E1: xp2calib._primary_folds, note 2 section 6.7),
    which must give the numbers read; the ship-bearing no-sea units of D and T, read from
    ``item15_d`` (the phase-1 item15 record) and ``item15_t`` (the item 15 of the t_item15 record). Counts and the
    pooled numbers have no interval here (DEC33 item 8: counts none; the pooled intervals of smr and smr_all are those
    of secondary_designs.json); per region the six SMR ratios get intervals for every run (recheck la-1): rows 8 and
    9 (design (b')) from the replicates that calibrate again, as their pooled and per-location intervals (QC5;
    DEC34), every other run location-cluster over the region's locations, the thresholds fixed (DEC33 item 8, "one
    region")."""
    xguard.require_token(token, "the always-kept and no-sea numbers")
    t, read = j.table, {**d_counts, **t_counts}
    if sorted(read) != sorted(t.scenes) or len(read) != len(d_counts) + len(t_counts):
        raise ValueError("the counts per scene and the unit table hold other scenes")

    def counts(mask: np.ndarray) -> dict:
        return {"n_units": int(mask.sum()), "n_ak": int((t.ak & mask).sum()), "n_no_sea": int((t.no_sea & mask).sum())}

    def by_group(mask: np.ndarray) -> dict:
        return {name: counts(mask & (t.group == g)) for g, name in xcalibrate.GROUP_NAMES.items()}

    per_scene = {}
    for k, sid in enumerate(t.scenes):
        mask, r = t.scene == k, read[sid]
        got = counts(mask)
        for mine, theirs in (("n_units", "n_units"), ("n_ak", "n_ak_units"), ("n_no_sea", "n_no_sea_units")):
            _identity(f"item 8, {theirs} of a scene", got[mine], r[theirs], exact=True)
        per_scene[sid] = {**{f: r[f] for f in ("n_units", "n_ak_units", "n_no_sea_units")}, "groups": by_group(mask)}
    region = np.asarray(t.region_of_scene, dtype=object)[t.scene]
    sets = {name: by_group(np.isin(t.scene, j.scene_sets[name])) for name in ("D", "T", "D_T")}
    table = {(x["row"], x["alpha"]): x for x in rows["rows"]}
    runs = []
    for row, alpha in xp2table.RUNS:
        if row in _AK_ROWS:
            units, folds, entry = _ak_folds(token, j, row, alpha)
            runs.append({"row": row, "alpha": alpha, **_ak_run(token, j, units, folds, table[row, alpha]["pooled"],
                                                               entry)})
    stored_nominal = {(x["design"], x["pfa"]): x for x in rows["nominal"]}
    nominal = [{"design": d, "pfa": pfa, **_ak_run(token, j, *xp2table.nominal_folds(token, j, d, pfa),
                                                    stored_nominal[d, pfa]["pooled"])}
               for d in ("b", "b_prime") for pfa in rule_v3.NOMINAL_PFAS]
    return {"counts": {"per_scene": per_scene, **sets,
                       "per_region": {r: by_group(region == r) for r in sorted(set(t.region_of_scene))}},
            "ship_bearing_no_sea": {"D": item15_d["item15"]["details"], "T": item15_t},
            "runs": runs, "nominal": nominal,
            "e1": _ak_run(token, j, *xp2calib._primary_folds(j, xp2calib.E1_RUN), e1["pooled"])}


def run_losses(token, j: xp2calib.Joined, thresholds: Mapping, rows: Mapping, e1: Mapping) -> dict:
    """secondary_losses.json: item 9 (note 2 section 6.7; sheet 5.2; critic R): losses (i) to (iii) of rule section 2.7
    for all 34 runs of table1_rows.json, read, beside the primary SMR, and for E1, computed on the folds rebuilt from
    the thresholds.json entry (b, CFAR, groupwise, 0.05, crc), which must give e1.json (loss (iii) checked against
    e1.json "manual"). Intervals by design (B 10,000): (b') rows recalibrated on the primary losses in every replicate
    and evaluated on the ship set; rows 1 to 3, 7 and 9b fixed block over T; E1 location-cluster. A loss without a
    manual source is null."""
    xguard.require_token(token, "the secondary losses")
    sets = [s for s in rule_v3.SHIP_SETS[1:] if s != "manual" or j.manual_available]
    entries = {_designs_key(e): e for e in thresholds["entries"]}
    runs = []
    for x in rows["rows"]:
        row, alpha = x["row"], x["alpha"]
        units, folds = xp2table.row_folds(token, j, row, alpha, thresholds)
        scenes = j.scene_sets["T_4o" if row == "4o" else "T"]
        screen = xp2table.ROW_ENTRY[row][1] if row in xp2table.ROW_ENTRY else "CFAR" if row == "7" else "ORACLE"
        design = xp2table.ROW_ENTRY[row][0] if row in xp2table.ROW_ENTRY else "nominal" if row == "7" else "all kept"
        ci = dict.fromkeys(rule_v3.SHIP_SETS[1:])
        for s in sets:
            ship_units = xp2calib._units(j, screen, scenes, ship_set=s)
            if design == "b_prime":
                boot = _designs_recalibrated(token, j, entries[(*xp2table.ROW_ENTRY[row], alpha, "crc")], units,
                                             ship_units)
                ci[s] = _designs_ci(boot["intervals"]["pooled"], _LOSSES_RATIOS, boot["identity"]["pooled"])
            else:
                got = _designs_by_block(token, ship_units, xcalibrate.reevaluate_folds(ship_units, folds), scenes)
                ci[s] = {n: got[n] for n in _LOSSES_RATIOS}
            _designs_same(f"loss {s}", ci[s], x["losses"][s], _LOSSES_RATIOS)
        runs.append({"row": row, "alpha": alpha, "design": design,
                     "primary": {n: x["pooled"][n] for n in _LOSSES_RATIOS}, "losses": x["losses"], "ci": ci})
    key = ("b", xp2calib.E1_RUN["screen"], xp2calib.E1_RUN["form"], xp2calib.E1_RUN["alpha"], "crc")
    units, folds = xp2table.entry_folds(token, j, key, thresholds)
    _locations_same_run("E1", units, folds, e1["pooled"])
    out = {"primary": {n: e1["pooled"][n] for n in _LOSSES_RATIOS}, "losses": dict.fromkeys(rule_v3.SHIP_SETS[1:]),
           "ci": dict.fromkeys(rule_v3.SHIP_SETS[1:])}
    for s in sets:
        ship_units = xp2calib._units(j, key[1], j.scene_sets["D_T"], ship_set=s)
        again = xcalibrate.reevaluate_folds(ship_units, folds)
        p = evaluate.summarise_folds(ship_units, again)["pooled"]
        out["losses"][s] = {k: v for k, v in p.items() if k.startswith(("smr", "n_ship", "ship_weighted_miss"))}
        got = _designs_by_location(token, j, ship_units, again)
        out["ci"][s] = {n: got[n] for n in _LOSSES_RATIOS}
    if j.manual_available:
        for g in xcalibrate.GROUP_NAMES.values():
            _identity(f"E1 manual, {g}", out["losses"]["manual"][f"smr_{g}"], e1["manual"]["groups"][g]["smr"])
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "manual_available": j.manual_available,
            "runs": runs, "e1": out}


def run_g1(token, g1_record: Mapping, g1_sha256: str) -> dict:
    """secondary_g1.json: item 10 (note 2 section 6.8): the phase-1 G1 record's content (xphase1.g1_record: the gate
    form and the descriptive forms (i) marginal and (ii) dB domain, which never gate) copied unchanged with the
    SHA-256 of the record (phase1.g1 of the phase-1 verification); its time, inputs and machine fields are left out,
    and nothing is computed again on D (P2-12)."""
    xguard.require_token(token, "the G1 forms")
    return {"record_sha256": g1_sha256, **{k: g1_record[k] for k in _G1_FIELDS}}


def run_f1(token, j: xp2calib.Joined, thresholds: Mapping, scenes: Mapping[str, xp2table.TScene],
           contours: Mapping[str, np.ndarray], official: Mapping, n_distance_placeholder: int) -> dict:
    """secondary_f1.json: item 11 (note 2 section 6.9; sheet 5.2; DEC33 item 8): official F1_D, F1_S and the vessel
    recall of rows 2, 3 and 9 (alpha 0.05) read from official_f1.json (``official``), each with the interval of
    f1_bootstrap (location-cluster of the per-scene official counts, c_F1 and the thresholds fixed; looser than QC5;
    B 10,000). The per-scene counts come from the submissions as xp2table.official_rows makes them (``scenes``: {T
    scene: xp2table.TScene}; ``contours``: {T scene: contour vertices}) and must sum to the counts of the file, the
    vessel hits over the vessel rows to its vessel recall (IdentityMismatch). Beside n_placeholder_gt (the HIGH and
    MEDIUM rows of T) the G0-X item 11 count of the whole public label file, and the number of T scenes for the note
    of s8.12. The published values of QC12 are not here (R8b)."""
    xguard.require_token(token, "the secondary official F1")
    t = j.scene_sets["T"]
    order = [j.table.scenes[k] for k in t]
    if not set(order) <= set(scenes) or not set(order) <= set(contours):
        raise ValueError("the detections or the contours lack a T scene")
    labels = [xdetect.official_label_arrays(scenes[s].labels) for s in order]
    gt, low, km, vessel, gt_rows, low_rows = ([x[k] for x in labels] for k in (
        "gt_rc", "low_rc", "gt_distance_km", "gt_is_vessel", "gt_file_row", "low_file_row"))
    stored, out = {x["row"]: x for x in official["rows"]}, []
    for row in rule_v3.F1_ROWS:
        kept = xp2table.kept_t(token, j, row, rule_v3.PRIMARY_ALPHA if row in xp2table.ROW_ENTRY else None, thresholds)
        sent = []
        for s in order:
            d = xp2table.row_detections_t(token, scenes[s], row, kept)
            sent.append(xdetect.submit_rc(d.xy[xdetect.conf_at_least(d.conf, official["c_f1"])]))
        per_scene = _f1_scene_counts(sent, gt, low, km, [contours[s] for s in order], vessel, gt_rows, low_rows)
        boot, x = f1_bootstrap(token, dict(zip(t, per_scene)), j.location), stored[row]
        for what in ("f1_d", "f1_s"):
            for k in ("tp", "fp", "fn"):
                _identity(f"row {row}, {what} {k}", boot["identity"][what][k], x[what][k], exact=True)
        hits, n = boot["identity"]["vessel"]["hits"], boot["identity"]["vessel"]["rows"]
        _identity(f"row {row}, vessel recall", hits / n if n else None, x["vessel_recall"])
        out.append({"row": row, **{k: x[k] for k in ("f1_d", "f1_s", "vessel_recall")},
                    "n_locations": boot["n_locations"],
                    "ci": {k: {f: v for f, v in boot[k].items() if f != "replicates"}
                           for k in ("f1_d", "f1_s", "vessel_recall")}})
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "c_f1": official["c_f1"], "rows": out,
            "n_placeholder_gt": official["n_placeholder_gt"],
            "n_distance_placeholder_public_file": int(n_distance_placeholder), "n_t_scenes": len(t)}


def _regions_rows(token, j: xp2calib.Joined, units: calibrate.Units, folds: Sequence) -> dict:
    """{region: points and location-cluster intervals over the region's locations} of one design (b) run (s11.12;
    DEC33 item 8; a region of one location: "one location"), each point identity-checked against
    evaluate.summarise_folds over the region's scenes."""
    scenes, out = [k for f in folds for k in f.eval_scenes], {}
    for r in sorted({j.table.region_of_scene[k] for k in scenes}):
        mine = [k for k in scenes if j.table.region_of_scene[k] == r]
        sub = _subset_folds(units, folds, mine)
        p = evaluate.summarise_folds(units, sub)["pooled"]
        point = {"n_scenes": len(mine), "n_locations": len({j.location[k] for k in mine}),
                 **{k: p[k] for k in ("n_units", "kept", "n_ship_bearing", "n_ships")}, **_designs_points(p, len(mine))}
        ci = _designs_by_location(token, j, units, sub)
        _designs_same("per region", ci, point)
        out[r] = {**point, "ci": ci}
    return out


def _regions_counts(record: Mapping) -> dict:
    """s11.12: the counts of the locations record: locations, scenes per location and per region, the locations of D
    and T (shared), per region the locations of D alone, of T alone and of both, and the locations whose scenes lie
    in two regions (expected none)."""
    loc, reg, split = record["location_of"], record["region_of"], record["split_of"]
    two = [x for x in sorted(set(loc.values())) if len({reg[s] for s in loc if loc[s] == x}) > 1]
    per_region = {}
    for r in sorted(set(reg.values())):
        sets = [{split[s] for s in loc if loc[s] == x} for x in sorted({loc[s] for s in loc if reg[s] == r})]
        per_region[r] = {"n_locations": len(sets), "n_d_only": sets.count({rule_v3.D_SPLIT}),
                         "n_t_only": sets.count({rule_v3.T_SPLIT}), "n_shared": sets.count({rule_v3.D_SPLIT,
                                                                                           rule_v3.T_SPLIT})}
    return {"n_locations": record["n_locations"], "scenes_per_location": record["scenes_per_location"],
            "scenes_per_region": record["scenes_per_region"], "shared": record["shared"],
            "n_shared": len(record["shared"]), "n_locations_in_two_regions": len(two), "per_region": per_region}


def run_regions(token, j: xp2calib.Joined, thresholds: Mapping, designs: Mapping, rows: Mapping,
                locations_record: Mapping) -> dict:
    """secondary_regions.json: item 12 (note 2 section 6.10; sheet 5.2): design (b) only, every entry (CRC and LTT)
    and the nominal runs at the three Pfa, per region the kept fractions, the SMR and the other ratios with
    location-cluster intervals over the region's locations (B 10,000; one location: no interval); the counts of
    ``locations_record`` (the phase-2 record "locations"), whose regions must be those of the unit table. The folds of
    a run must give its pooled numbers of designs.json or table1_rows.json."""
    xguard.require_token(token, "the secondary numbers per region")
    if any(locations_record["region_of"].get(s) != r for s, r in zip(j.table.scenes, j.table.region_of_scene)):
        raise ValueError("the locations record gives a scene another region than the unit table")
    stored = {_designs_key(e): e for e in designs["entries"]}
    runs = []
    for e in thresholds["entries"]:
        if e["design"] == "b":
            units, folds = xp2table.entry_folds(token, j, _designs_key(e), thresholds)
            _locations_same_run("design entry", units, folds, stored[_designs_key(e)]["pooled"])
            runs.append({**{k: e[k] for k in _DESIGNS_KEY_FIELDS}, "per_region": _regions_rows(token, j, units, folds)})
    nominal, stored_nominal = [], {(x["design"], x["pfa"]): x for x in rows["nominal"]}
    for pfa in rule_v3.NOMINAL_PFAS:
        units, folds = xp2table.nominal_folds(token, j, "b", pfa)
        _locations_same_run("nominal run", units, folds, stored_nominal["b", pfa]["pooled"])
        nominal.append({"design": "b", "pfa": pfa, "per_region": _regions_rows(token, j, units, folds)})
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "runs": runs, "nominal": nominal,
            "counts": _regions_counts(locations_record)}


def run_far(token, j: xp2calib.Joined, secondary13: Mapping, smr: Mapping) -> dict:
    """secondary_far.json: item 13 (note 2 section 6.11; sheet 5.2; DEC33 item 8): xmask.item13_report of
    ``secondary13`` (the t_item15 record, one entry per T scene) with ``smr`` = {"e1": the pooled and per-group SMR of
    e1.json, "row_9_b_prime": those of row 9 at alpha 0.05 of table1_rows.json} beside it. The shares of the far and
    the distance-unavailable ships of T, pooled and per group, get location_cluster intervals over the T locations
    (num_l: the ships of location l's scenes counted, den_l: all ships of those scenes, the report's denominator; B
    10,000), whose sums must reproduce the report's shares exactly; per T scene the point alone, "one location". The
    unit counts stay counts without interval."""
    xguard.require_token(token, "the far ships of T")
    t = j.scene_sets["T"]
    ids = [j.table.scenes[k] for k in t]
    if sorted(secondary13) != sorted(ids):
        raise ValueError("the item 13 counts and the unit table hold other T scenes")
    report = xmask.item13_report(secondary13, smr=smr)
    locations = sorted({j.location[k] for k in t})
    at = {s: locations.index(j.location[k]) for k, s in zip(t, ids)}

    def shares(pick: Callable[[Mapping], Mapping], want: Mapping) -> dict:
        parts = {}
        for name, count in _FAR_SHARES.items():
            num, den = np.zeros(len(locations)), np.zeros(len(locations), np.int64)
            for s in ids:
                num[at[s]] += int(pick(secondary13[s])[count])
                den[at[s]] += int(secondary13[s]["n_ships"])
            parts[name] = (num, den)
        got = _designs_ci(location_cluster(token, parts), tuple(_FAR_SHARES))
        for name in _FAR_SHARES:
            _identity(f"item 13, {name}", got[name]["point"], want[name], exact=True)
        return got

    one = {"point": None, "ci": None, "no_interval": ONE_LOCATION}
    return {"B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED, "n_locations": len(locations), "report": report,
            "intervals": {"pooled": shares(lambda sc: sc, report["pooled"]),
                          "groups": {g: shares(lambda sc, g=g: sc["groups"][g], report["groups"][g])
                                     for g in report["groups"]},
                          "per_scene": {s: {n: {**one, "point": report["per_scene"][s][n]} for n in _FAR_SHARES}
                                        for s in ids}}}


# ----- items of builder S2 (joined)

# ------------------------------------------------------------------ Builder S2: run_detection (item 4; note 2 s6.3)

#: the numbers of a detection run, in the order of its levels (r* of C4, then rule 8.6: 0.60 and 0.70) and AP_pt
_DETECTION_KEYS: Tuple[str, ...] = ("fp_at_r_star", "fp_at_0_60", "fp_at_0_70", "ap_pt", "ap_pt_kept")
#: the read points of table1_match.json behind the three levels (xp2table.row_matching)
_DETECTION_READ: Tuple[str, ...] = ("at_r_star", "at_r_secondary", "at_r_primary")
_DETECTION_LABEL = "descriptive, outside Holm"  # rule section 11 (critic S): the secondary items are not in Holm


def _detection_value(x) -> Optional[float]:
    """None for an undefined number (None or NaN); +inf stays (a level that a replicate misses, s8.5)."""
    return None if x is None or math.isnan(x) else float(x)


def _detection_float(x) -> float:
    """NaN for None (a level None in point_blocks), the float otherwise."""
    return math.nan if x is None else float(x)


def _detection_ci(replicates: np.ndarray) -> Optional[List[float]]:
    """xstats.percentile_ci_inf over the defined replicates, +inf (unreached) counted and never dropped (s8.5, s10,
    QC11; DEC33 item 10); None without a defined replicate (r* null, or no object in any replicate)."""
    rep = np.asarray(replicates, dtype=np.float64)
    if np.isnan(rep).all():
        return None
    return [float(x) for x in xstats.percentile_ci_inf(rep)]


def _detection_ratio(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """AP_pt kept per replicate (QC7 (a); DEC29 item 2): AP of the run divided by AP of row 2 on the same draws and
    scenes; NaN where row 2 has AP 0 or none (xp2table.row_matching: "ap / ref if ref else None")."""
    a, ref = np.asarray(a, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    ok = ~np.isnan(ref) & (ref != 0)
    return np.divide(a, ref, out=np.full(a.shape, np.nan), where=ok)


def _detection_numbers(run: Mapping, ref: Mapping) -> Tuple[dict, dict]:
    """(point_blocks, ci) of one run of ``detection_bootstrap`` (``ref``: row 2 of the same call) by _DETECTION_KEYS."""
    pb, fp = run["point_blocks"], np.asarray(run["fp"], dtype=np.float64)
    ap, ref_ap = _detection_float(pb["ap"]), _detection_float(ref["point_blocks"]["ap"])
    blocks = [*pb["fp"], ap, _detection_ratio(np.array([ap]), np.array([ref_ap]))[0]]
    reps = [fp[:, 0], fp[:, 1], fp[:, 2], run["ap"], _detection_ratio(run["ap"], ref["ap"])]
    return ({k: _detection_value(v) for k, v in zip(_DETECTION_KEYS, blocks)},
            {k: _detection_ci(v) for k, v in zip(_DETECTION_KEYS, reps)})


def _detection_keep(token, j: xp2calib.Joined, thresholds: Mapping, run: Tuple[str, Optional[float]],
                    scenes: Sequence[int], blocks: List[List[np.ndarray]]) -> Callable:
    """The keep_fn maker (draws, offsets) -> keep_fn of a run on the scenes ``scenes`` (note 2 section 6.3), which
    ``detection_bootstrap`` binds to its draws and to the identity draws: rows 1 to 3 keep all, rows 7 and 9b their
    fixed keep set (xp2table.kept_t over the units of T, which ``blocks`` index), the (b') rows recalibrate per held-out
    location in every replicate (xstats.LocationKeepFn with the run's screen, alpha and form; row 4o on T_4o)."""
    row, alpha = run
    if row in ("1", "2", "3"):
        return lambda d, o: xstats.keep_all_fn(blocks, d, o)
    if row in ("7", "9b"):
        kept = xp2table.kept_t(token, j, row, alpha, thresholds)
        return lambda d, o: _keep_fixed_fn(blocks, kept, d, o)
    design, screen, form = xp2table.ROW_ENTRY[row]
    if design != "b_prime":
        raise ValueError(f"row {row}: no keep function for design {design!r}")
    units, grid = xp2calib._units(j, screen, scenes), xp2calib._grid(screen)
    return lambda d, o: xstats.LocationKeepFn(units, j.location, scenes, alpha, grid, d, o,
                                              groupwise=form == "groupwise")


def run_detection(token, j: xp2calib.Joined, thresholds: Mapping, scenes: Mapping[str, xp2table.TScene],
                  match: Mapping, B: int) -> dict:
    """secondary_detection.json: item 4 and the detection intervals of the 34 runs (note 2 section 6.3; sheet 5.2;
    DEC33 items 7 and 10). ``thresholds``, ``match``: the parsed thresholds.json and table1_match.json; ``scenes``:
    {T scene: xp2table.TScene}; ``B``: the detection B, one of DETECTION_B (another is a ValueError before any draw).

    One draw set over T (QC1): xstats.block_draws_ragged over the resampling blocks of T at ``B`` and the seed of s10;
    row 4o (13 scenes of T_4o) and the 9b subsets use the columns of their scenes. Every run has "point" (the five
    numbers of table1_match.json as read, never recomputed), "point_blocks" and "ci" (``detection_bootstrap``; a
    replicate that misses a level is +inf, none dropped), "n_unreached" per level and "n_blocks" and
    "max_scene_blocks" of its draw set (sheet 5.1); AP_pt kept per replicate divides
    by row 2 on the same draws and scenes (QC7 (a); DEC29 item 2). "row9_vs_row2" per alpha: the read points of rows 9
    and 2 at r* with their intervals and the paired difference (``_paired_difference``: +inf, -inf, null when both
    miss or r* is null). "row_9b": the revisited and new T scenes (``_revisited``, QC8 (a)) pooled from
    xp2table.run_matches with r* of C4, AP kept against row 2 over the same scenes, intervals on their draws."""
    xguard.require_token(token, "the secondary detection numbers")
    if B not in DETECTION_B:
        raise ValueError(f"the detection B must be one of {DETECTION_B} (DEC33 item 7), not {B!r}")
    read = {(x["row"], x["alpha"]): x for x in match["rows"]}
    if sorted(read, key=str) != sorted(xp2table.RUNS, key=str):
        raise ValueError("table1_match.json does not hold the 34 runs of Table I")
    t, r_star = tuple(j.scene_sets["T"]), match["r_star"]
    units = xp2calib._units(j, "CFAR", t)
    blocks = xstats.scene_blocks(units, t)
    ordered = [scenes[j.table.scenes[k]] for k in t]
    own = {row: xp2table._block_matchers(token, ordered, units, t, row=row) for row in ("1", "2", "3")}
    draws, offsets = xstats.block_draws_ragged([len(b) for b in blocks], B, rule_v3.BOOTSTRAP_SEED)
    levels = [r_star, rule_v3.R_SECONDARY, rule_v3.R_STAR]

    def boot(subset: Sequence[int], runs: Sequence[Tuple[str, Optional[float]]]) -> dict:
        pos = [t.index(k) for k in subset]
        d, o = _draw_columns(draws, offsets, pos)  # the columns of the one draw set over T (QC1)
        b = [blocks[p] for p in pos]
        matchers = {row: [own[row if row in own else "3"][p] for p in pos] for row in {r for r, _ in runs} | {"3"}}
        keep = {run: _detection_keep(token, j, thresholds, run, subset, b) for run in runs}
        return {**detection_bootstrap(token, matchers, keep, d, o, levels, len(subset)),  # sheet 5.1: block counts
                "n_blocks": int(sum(len(x) for x in b)), "max_scene_blocks": int(max((len(x) for x in b), default=0))}

    def unreached(res: dict, run: Tuple[str, Optional[float]]) -> dict:
        return dict(zip(_DETECTION_KEYS, (None if n is None else int(n) for n in res["runs"][run]["n_unreached"])))

    full = boot(t, [run for run in xp2table.RUNS if run[0] != "4o"])
    four = boot(j.scene_sets["T_4o"], [run for run in xp2table.RUNS if run[0] == "4o"] + [("2", None)])
    runs = []
    for run in xp2table.RUNS:
        res = four if run[0] == "4o" else full
        x = read[run]
        point_blocks, ci = _detection_numbers(res["runs"][run], res["runs"]["2", None])
        runs.append({"row": run[0], "alpha": run[1], "n_eval_scenes": len(xp2table._scenes(j, run[0])),
                     "point": {**{k: x[r]["fp_per_scene"] for k, r in zip(_DETECTION_KEYS, _DETECTION_READ)},
                               "ap_pt": x["ap_pt"], "ap_pt_kept": x["ap_pt_kept"]},
                     "point_blocks": point_blocks, "ci": ci, "n_unreached": unreached(res, run),
                     "n_blocks": res["n_blocks"], "max_scene_blocks": res["max_scene_blocks"]})
    of_run = {(x["row"], x["alpha"]): x for x in runs}
    pairs = []
    for alpha in rule_v3.ALPHAS:
        a, b = (read[run]["at_r_star"]["fp_per_scene"] for run in (("9", alpha), ("2", None)))
        diff = _paired_difference(a, b, full["runs"]["9", alpha]["fp"][:, 0], full["runs"]["2", None]["fp"][:, 0])
        pairs.append({"alpha": alpha, "fp_row9": a, "fp_row2": b, "ci_row9": of_run["9", alpha]["ci"]["fp_at_r_star"],
                      "ci_row2": of_run["2", None]["ci"]["fp_at_r_star"], **diff, "label": _DETECTION_LABEL,
                      "n_blocks": full["n_blocks"], "max_scene_blocks": full["max_scene_blocks"]})
    found = {run: xp2table.run_matches(token, j, thresholds, scenes, *run)
             for run in [("9b", a) for a in rule_v3.ALPHAS] + [("2", None)]}
    split = {}
    for name, subset in zip(("revisited", "new"), _revisited(j)):
        res = boot(subset, [("9b", a) for a in rule_v3.ALPHAS] + [("2", None)]) if subset else None
        split[name] = []
        for alpha in rule_v3.ALPHAS:
            per, ref = ([found[run][k] for k in subset] for run in (("9b", alpha), ("2", None)))
            conf, tp, n = evaluate.pool_matches(per)
            ap, ap2 = (xp2calib._number(xdetect.ap_pt(p)) for p in (per, ref))
            split[name].append({
                "alpha": alpha, "n_scenes": len(subset), "n_objects": n,
                **{key: xp2table._at_recall(conf, tp, n, len(subset), r) for key, r in zip(_DETECTION_READ, levels)},
                "ap_pt": ap, "ap_pt_kept": ap / ap2 if ap is not None and ap2 else None,
                "ci": _detection_numbers(res["runs"]["9b", alpha], res["runs"]["2", None])[1] if res
                else dict.fromkeys(_DETECTION_KEYS),
                "n_unreached": unreached(res, ("9b", alpha)) if res else dict.fromkeys(_DETECTION_KEYS[:3]),
                "n_blocks": res["n_blocks"] if res else None,
                "max_scene_blocks": res["max_scene_blocks"] if res else None})
    return {"r_star": r_star, "B": B, "seed": rule_v3.BOOTSTRAP_SEED, "levels": levels, "runs": runs,
            "row9_vs_row2": pairs, "row_9b": split}


# ------------------------------------------------------------------ Builder S2: run_rule_a (item 5; note 2 s6.4)

_RULE_A_LABEL = "descriptive, outside Holm"  # rule section 11 (critic S)


def _rule_a_h1(j: xp2calib.Joined, units: calibrate.Units, folds: Sequence[calibrate.Fold], design: str,
               scenes: Sequence[int]) -> dict:
    """H1 with given folds and the units of another grouping: xp2calib.run_h1's own sequence (_location_bootstrap of
    the coastal group, thresholds fixed, location clusters, B 10,000; delta_test one-sided against 0.05)."""
    num, den, b = xp2calib._location_bootstrap(j, units, folds, COASTAL, scenes)
    test = xstats.delta_test(b["replicates"] - rule_v3.H1_NULL_SMR, sided="greater")
    smr = num / den if den else None
    return {**xp2calib.H1_RUN, "design": design, "smr_coastal": smr, "num": num, "den": den,
            "delta": smr - rule_v3.H1_NULL_SMR if den else None, "p": test["p"],
            "ci": [float(x) for x in test["ci"]] if den else None, "level": test["level"], "B": test["B"],
            "B_defined": test["B_defined"], "n_undefined": test["n_undefined"], "seed": rule_v3.BOOTSTRAP_SEED,
            "sided": "greater", "label": _RULE_A_LABEL}


def _rule_a_kappa(token, j: xp2calib.Joined, scope: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """A kappa over the table units in ``scope`` (bool over j.table) of the D and T scenes (s11.5; DEC33 item 8):
    pooled seamask.cohen_kappa, per scene beside it, and ``kappa_bootstrap`` on the resampling blocks of every D and T
    scene (xstats.scene_blocks; units out of scope left out, an emptied block dropped) drawn within each scene at B
    10,000. An undefined kappa (NaN) is None."""
    scenes, tab = j.scene_sets["D_T"], j.table
    rows = np.flatnonzero(np.isin(tab.scene, scenes))
    sel = np.flatnonzero(scope)
    pos = np.full(tab.scene.size, -1, dtype=np.int64)
    pos[sel] = np.arange(sel.size)
    blocks = []
    for per_scene in xstats.scene_blocks(xp2calib._units(j, "CFAR", scenes), scenes):
        kept = [pos[rows[ids]] for ids in per_scene]
        blocks.append([ids[ids >= 0] for ids in kept if (ids >= 0).any()])
    draws, offsets = xstats.block_draws_ragged([len(x) for x in blocks], rule_v3.BOOTSTRAP_B, rule_v3.BOOTSTRAP_SEED)
    res = kappa_bootstrap(token, a[sel], b[sel], blocks, draws, offsets)
    kappa = xp2calib._number(seamask.cohen_kappa(a[sel], b[sel]))
    _identity("kappa", res["kappa"], kappa)
    per_scene = {}
    for k in scenes:
        of = scope & (tab.scene == k)
        if of.any():
            per_scene[tab.scenes[k]] = xp2calib._number(seamask.cohen_kappa(a[of], b[of]))
    return {"kappa": kappa, "ci": res["ci"], "n_undefined": res["n_undefined"], "B": res["B"],
            "n_blocks": res["n_blocks"], "max_scene_blocks": res["max_scene_blocks"], "no_interval": res["no_interval"],
            "n_units": int(sel.size), "per_scene": per_scene, "label": _RULE_A_LABEL}


def run_rule_a(token, j: xp2calib.Joined, thresholds: Mapping,
               groups_b: Mapping[int, Tuple[np.ndarray, np.ndarray]]) -> dict:
    """secondary_rule_a.json: item 5 (note 2 section 6.4; sheet 5.2; rule s3 rule A, s11.5). ``thresholds``: the parsed
    thresholds.json; ``groups_b``: {C-X3 scene index of D and T: (group_b (R, C) or None, group_b_status)} from the
    groups caches (xp1cache.GROUP_B_STATUSES), one entry for every C-X3 scene, else a ValueError.

    E1 (group-wise CRC at 0.05) is E1's own code with the rule-A grouping: design (b) by xp2calib._primary_folds(...,
    grouping="rule_a"), design (b') by xcalibrate.design_location_out over T; then xp2calib._e1_rule. H1 (marginal CRC
    at 0.05) takes the marginal folds of thresholds.json (xp2table.entry_folds, designs b and b_prime), re-evaluated on
    the rule-A coastal set (xcalibrate.reevaluate_folds; never calibrated again: the marginal threshold ignores the
    groups), with run_h1's sequence. No other interval (check kr-19).

    Kappa A against B (QC9 (a)) over every unit of D and T: rule B is j.table.group outside C-X3 and the cached group_b
    of a C-X3 scene with status "not_primary"; the units of a C-X3 scene with status "unavailable" are counted, keyed by
    the scene ID ("scenes_unavailable"). Kappa B against the contour grouping over the units of every non-C-X3 scene
    of D and T with group_contour >= 0, those at -1 counted. Each pooled, per scene and with ``kappa_bootstrap``."""
    xguard.require_token(token, "the rule-A numbers")
    tab, d_t = j.table, j.scene_sets["D_T"]
    cx3 = [k for k in d_t if tab.cx3_of_scene[k]]
    if sorted(groups_b) != sorted(cx3):
        raise ValueError("groups_b must hold the rule-B groups of every C-X3 scene of D and T, and no other scene")
    out: Dict[str, object] = {"label": _RULE_A_LABEL}
    for design, scenes in (("b", d_t), ("b_prime", j.scene_sets["T"])):
        if design == "b":
            units, folds = xp2calib._primary_folds(j, xp2calib.E1_RUN, grouping="rule_a")
        else:
            units = xp2calib._units(j, xp2calib.E1_RUN["screen"], scenes, grouping="rule_a")
            folds = xcalibrate.design_location_out(units, j.location, scenes, xp2calib.E1_RUN["alpha"],
                                                   xp2calib._grid(xp2calib.E1_RUN["screen"]), True)
        e1 = {**xp2calib.E1_RUN, "design": design, "B": rule_v3.BOOTSTRAP_B, "seed": rule_v3.BOOTSTRAP_SEED,
              **xp2calib._e1_rule(j, units, folds, scenes), "label": _RULE_A_LABEL}
        key = (design, xp2calib.H1_RUN["screen"], xp2calib.H1_RUN["form"], xp2calib.H1_RUN["alpha"], "crc")
        _, marginal = xp2table.entry_folds(token, j, key, thresholds)
        units = xp2calib._units(j, xp2calib.H1_RUN["screen"], scenes, grouping="rule_a")
        out[design] = {"e1": e1, "h1": _rule_a_h1(j, units, xcalibrate.reevaluate_folds(units, marginal), design,
                                                  scenes)}
    in_dt = np.isin(tab.scene, d_t)
    rule_b, scope, unavailable = np.asarray(tab.group, dtype=np.int64).copy(), in_dt.copy(), {}
    for k in cx3:
        group_b, status = groups_b[k]
        of = np.flatnonzero(tab.scene == k)
        if status == "not_primary":
            rule_b[of] = np.asarray(group_b)[np.asarray(tab.r)[of] - 1, np.asarray(tab.c)[of] - 1]
        elif status == "unavailable":
            scope[of] = False
            unavailable[tab.scenes[k]] = int(of.size)  # keyed by scene ID, units counted
        else:
            raise ValueError(f"a C-X3 scene has the rule-B status {status!r}; expected not_primary or unavailable")
    coastal_a = np.asarray(tab.group_a) == COASTAL
    out["kappa_a_b"] = {**_rule_a_kappa(token, j, scope, coastal_a, rule_b == COASTAL),
                        "n_units_unavailable": int(np.count_nonzero(in_dt & ~scope)),
                        "scenes_unavailable": unavailable}
    contour = np.asarray(tab.group_contour)
    rest = in_dt & ~np.asarray(tab.cx3_of_scene, dtype=bool)[tab.scene]
    out["kappa_b_contour"] = {**_rule_a_kappa(token, j, rest & (contour >= 0), rule_b == COASTAL, contour == COASTAL),
                              "n_units_contour_unavailable": int(np.count_nonzero(rest & (contour < 0)))}
    return out


# ------------------------------------------------------------------ Builder S2: run_cells (exploratory 2; note 2 s6.12)

_CELLS_SIZES: Tuple[int, ...] = (400, 160)  # rule s11 exploratory 2: S-CFAR on 400 px and 160 px cells
_CELLS_RATIOS: Tuple[str, ...] = ("smr", "smr_open_sea", "smr_coastal", "windows_per_scene")  # with an interval
_CELLS_LABEL = "exploratory 2"
_CELLS_HB = "hoeffding_bentkus"  # DEC33 item 12: the LTT p-value of exploratory 2, always


def _cells_units(table, scenes: Sequence[int], cell: int, cells: Mapping, entering: Mapping, ships: Mapping,
                 geoms: Mapping) -> Tuple[calibrate.Units, np.ndarray, Dict[int, int]]:
    """(units, rows, dropped) of the ``cell`` px cells of ``scenes`` (note 2 section 6.12): one unit per row of the unit
    table ``table`` in ``scenes`` (``rows``, table order) with the group and resampling block of the table; its score is
    the largest score of its entering cells (-inf with none); a ship (its position in pixels, ``ships``) belongs to the
    unit of its 800 px core and has the score of its cell (fractional loss, s2); a ship whose cell does not enter is
    counted by no denominator (rule s11, ANALYSIS_RULE_v4.md:36) and counted in ``dropped`` {scene index: ships}.
    IdentityMismatch (exit 3) where the ships inside a unit differ from table.n_ships["ship"]; ValueError where a grid
    does not fit the padded grid of its scene."""
    rows = np.flatnonzero(np.isin(table.scene, scenes))
    score = np.full(rows.size, -np.inf)
    ship_unit, ship_score, dropped = [], [], {}
    for k in scenes:
        sid, at = table.scenes[k], np.flatnonzero(np.asarray(table.scene)[rows] == k)
        geom, S, E = geoms[sid], np.asarray(cells[sid][cell], np.float64), np.asarray(entering[sid][cell], bool)
        if geom.unit % cell or S.shape != (geom.Hp // cell, geom.Wp // cell) or E.shape != S.shape:
            raise ValueError(f"the {cell} px cells of a scene do not fit its padded grid")
        m, ur, uc = geom.unit // cell, np.asarray(table.r)[rows[at]] - 1, np.asarray(table.c)[rows[at]] - 1
        grid = np.full((geom.R, geom.C), -1, dtype=np.int64)
        grid[ur, uc] = at
        for p, r0, c0 in zip(at, ur * m, uc * m):
            e = E[r0:r0 + m, c0:c0 + m]
            if e.any():
                score[p] = S[r0:r0 + m, c0:c0 + m][e].max()
        pr, pc = (np.asarray(x, dtype=np.int64) for x in ships[sid])
        if pr.size and (pr.min() < 0 or pc.min() < 0 or pr.max() >= geom.Hp or pc.max() >= geom.Wp):
            raise ValueError("a ship position lies outside the padded grid of its scene")
        unit = grid[pr // geom.unit, pc // geom.unit]
        inside = unit >= 0
        if not np.array_equal(np.bincount(unit[inside], minlength=rows.size)[at],
                              np.asarray(table.n_ships["ship"])[rows[at]]):
            raise IdentityMismatch("the ship positions inside the units differ from the ship counts of the unit table")
        cr, cc = pr[inside] // cell, pc[inside] // cell
        enters = E[cr, cc]
        dropped[k] = int(np.count_nonzero(~enters))
        ship_unit.append(unit[inside][enters])
        ship_score.append(S[cr, cc][enters])
    su = np.concatenate(ship_unit) if ship_unit else np.empty(0, np.int64)
    ss = np.concatenate(ship_score) if ship_score else np.empty(0)
    order = np.argsort(su, kind="stable")
    units = calibrate.Units(np.asarray(table.scene)[rows], score, np.asarray(table.group)[rows],
                            np.bincount(su, minlength=rows.size), np.asarray(table.rblock)[rows], su[order], ss[order])
    return units, rows, dropped


def _cells_thresholds(units: calibrate.Units, cal_idx: np.ndarray, alpha: float, grid: np.ndarray, groupwise: bool,
                      method: str) -> Dict[int, calibrate.Threshold]:
    """{group: Threshold}: CRC by calibrate.calibrate; LTT always by calibrate.atoms + calibrate.ltt(...,
    binary=False), the Hoeffding-Bentkus p-value (DEC33 item 12), even where every ship lies in its unit's top cell
    and calibrate.calibrate would take the binomial one; delta rule_v3.LTT_DELTA."""
    if method == "crc":
        return calibrate.calibrate(units, cal_idx, alpha, grid, groupwise, "crc")
    if method != "ltt":
        raise ValueError(f"method must be 'crc' or 'ltt', not {method!r}")
    out = {g: calibrate.ltt(*calibrate.atoms(units, cal_idx, g), alpha, grid, rule_v3.LTT_DELTA, binary=False)
           for g in ((OPEN, COASTAL) if groupwise else (None,))}
    return out if groupwise else {OPEN: out[None], COASTAL: out[None]}


def _cells_folds(units: calibrate.Units, location: Mapping[int, int], scenes: Sequence[int], alpha: float,
                 groupwise: bool, method: str) -> Tuple[List[int], List[calibrate.Fold]]:
    """(locations, folds) of design (b) (scenes D and T) or (b') (scenes T): one fold per location, the thresholds of
    the other locations' units (xcalibrate._holdout_plan, as xcalibrate.design_location_out) by ``_cells_thresholds``
    on the S-CFAR grid."""
    lids, folds, grid = [], [], xp2calib._grid("CFAR")
    for lid, cal, ev in xcalibrate._holdout_plan(location, scenes):
        thr = _cells_thresholds(units, np.flatnonzero(np.isin(units.scene, cal)), alpha, grid, groupwise, method)
        lids.append(lid)
        folds.append(xcalibrate._fold_from_thresholds(units, f"holdout_{lid:02d}", cal, ev, thr))
    return lids, folds


def _cells_cover(kept_cells: np.ndarray, cell: int, geom) -> List[Tuple[int, int]]:
    """Windows (ii) of one scene: windows.greedy_cover of its kept cells by 800 px cores on the CELL_LATTICE (160 px)
    lattice of its padded grid (SceneGeometry.grid; never the default geometry)."""
    return windows.greedy_cover(kept_cells, cell, geom.grid(), lattice=CELL_LATTICE)


def _cells_windows(table, rows: np.ndarray, units: calibrate.Units, folds: Sequence[calibrate.Fold], cell: int,
                   cells: Mapping, entering: Mapping, geoms: Mapping) -> int:
    """Windows (ii) of a run, summed over its evaluation scenes: the kept cells of a scene are its entering cells with
    score >= the threshold of their unit's group in the fold (``_cells_cover``)."""
    total = 0
    for f in folds:
        t = {g: f.thresholds[g].t for g in (OPEN, COASTAL)}
        for k in f.eval_scenes:
            sid = table.scenes[k]
            geom, S, E = geoms[sid], np.asarray(cells[sid][cell], np.float64), np.asarray(entering[sid][cell], bool)
            m, group = geom.unit // cell, np.full(S.shape, -1, dtype=np.int64)
            for p in np.flatnonzero(units.scene == k):
                r0, c0 = (int(np.asarray(table.r)[rows[p]]) - 1) * m, (int(np.asarray(table.c)[rows[p]]) - 1) * m
                group[r0:r0 + m, c0:c0 + m] = units.group[p]
            with np.errstate(invalid="ignore"):
                kept = E & (group >= 0) & (S >= np.where(group == OPEN, t[OPEN], t[COASTAL]))
            total += len(_cells_cover(kept, cell, geom))
    return total


def run_cells(token, j: xp2calib.Joined, cells: Mapping, entering: Mapping, ships: Mapping, geoms: Mapping) -> dict:
    """exploratory_cells.json: exploratory 2 (rule s11; note 2 section 6.12; sheet 5.2; DEC33 items 8 and 12). Every
    mapping is keyed by scene ID over the scenes of D and T: ``cells`` {scene: {cell px: S-CFAR score grid of the padded
    grid}}, ``entering`` {scene: {cell px: bool grid}} (the entry mask: inside a unit and not every block in N),
    ``ships`` {scene: (rows, cols) of its ship positions in pixels}, ``geoms`` {scene: SceneGeometry}.

    For 400 and 160 px cells (``_cells_units``), designs (b) (D and T) and (b') (T), both forms, CRC and LTT (always
    Hoeffding-Bentkus, "ltt_p_value"), every alpha: the pooled numbers of the run (xp2table._pooled), n_ships_dropped
    and n_scorable (the scorable ships of the evaluation units) beside the SMRs, windows (i) = the kept units (a unit is
    kept iff one of its entering cells is), windows (ii) (``_cells_windows``, point only), the folds' thresholds and
    the infeasible folds per group. Intervals of the SMRs and windows (i) at B 10,000: (b) location_cluster over the
    locations, (b') location_recalibrated_bootstrap with recalibration (ltt_hb for LTT); each engine's point must be
    the run's (``_identity``). Positions stay in memory: only counts leave."""
    xguard.require_token(token, "the cell-size ablation")
    d_t, t = j.scene_sets["D_T"], j.scene_sets["T"]
    out_runs, dropped_out = [], {}
    for cell in _CELLS_SIZES:
        units_all, rows_all, dropped = _cells_units(j.table, d_t, cell, cells, entering, ships, geoms)
        dropped_out[str(cell)] = {"D_T": sum(dropped.values()), "T": sum(dropped[k] for k in t)}
        on_t = np.isin(units_all.scene, t)
        for design, scenes, units, rows in (("b", d_t, units_all, rows_all),
                                            ("b_prime", t, units_all.subset(t), rows_all[on_t])):
            locations = sorted({j.location[k] for k in scenes})
            for form in ("marginal", "groupwise"):
                for method in ("crc", "ltt"):
                    for alpha in rule_v3.ALPHAS:
                        lids, folds = _cells_folds(units, j.location, scenes, alpha, form == "groupwise", method)
                        point = xp2table._pooled(units, folds, len(scenes))
                        values = {**{k: point["pooled"][k] for k in _CELLS_RATIOS[:3]},
                                  "windows_per_scene": point["windows_per_scene"]}
                        if design == "b":
                            parts = cluster_parts(token, units, folds, [j.location[k] for k in units.scene],
                                                  {k: j.location[k] for k in scenes}, locations)
                            res = location_cluster(token, parts["parts"])
                            for name in _CELLS_RATIOS:
                                _identity(name, res[name]["point"], values[name])
                            ci = {name: {k: v for k, v in res[name].items() if k != "replicates"}
                                  for name in _CELLS_RATIOS}
                        else:
                            res = location_recalibrated_bootstrap(
                                token, units, units, j.location, scenes, alpha, xp2calib._grid("CFAR"),
                                form == "groupwise", method, ltt_hb=method == "ltt")
                            _identity("ltt_p_value", res["ltt_p_value"], _CELLS_HB if method == "ltt" else None, True)
                            for lid, f in zip(lids, folds):
                                for got, g in zip(res["identity"]["thresholds"][lid], (OPEN, COASTAL)):
                                    _identity("threshold", got, f.thresholds[g].t)
                            for name in _CELLS_RATIOS:
                                _identity(name, res["identity"]["pooled"][name], values[name])
                            ci = {name: res["intervals"]["pooled"][name] for name in _CELLS_RATIOS}
                        w = _cells_windows(j.table, rows, units, folds, cell, cells, entering, geoms)
                        out_runs.append({
                            "cell": cell, "design": design, "form": form, "method": method, "alpha": alpha,
                            "ltt_p_value": _CELLS_HB if method == "ltt" else None, "label": _CELLS_LABEL,
                            "n_eval_scenes": len(scenes), **{k: values[k] for k in _CELLS_RATIOS[:3]},
                            "n_ships_dropped": sum(dropped[k] for k in scenes),
                            "n_scorable": int(sum(units.n_scorable[f.eval_idx].sum() for f in folds)),
                            "windows_i": point["pooled"]["kept"], "windows_i_per_scene": point["windows_per_scene"],
                            "windows_ii": w, "windows_ii_per_scene": w / len(scenes),
                            "folds_infeasible": {name: sum(not f.thresholds[g].feasible for f in folds)
                                                 for g, name in xcalibrate.GROUP_NAMES.items()},
                            "folds": [{"name": f.name, **{name: {"t": f.thresholds[g].t, "n": f.thresholds[g].n,
                                                                 "feasible": f.thresholds[g].feasible}
                                                          for g, name in xcalibrate.GROUP_NAMES.items()}}
                                      for f in folds],
                            "pooled": point["pooled"], "ci": ci})
    return {"label": _CELLS_LABEL, "ltt_p_value": _CELLS_HB, "cell_lattice": CELL_LATTICE, "B": rule_v3.BOOTSTRAP_B,
            "seed": rule_v3.BOOTSTRAP_SEED, "n_ships_dropped": dropped_out, "runs": out_runs}


# ------------------------------------------------------------------ Builder S2: run_frontier (Fig. 2; critic L)

_FRONTIER_NAME = "in-sample single-threshold curve on the T units"  # critic L: no claim that a (b') point lies on it


def _frontier_lists(curve: Mapping) -> dict:
    """The curve of ``frontier`` as lists, an undefined kept fraction or SMR (NaN) as None."""
    return {"threshold": [float(x) for x in curve["threshold"]],
            "kept_fraction": [xp2calib._number(x) for x in curve["kept_fraction"]],
            "smr": [xp2calib._number(x) for x in curve["smr"]], "extra": [bool(x) for x in curve["extra"]],
            "n_units": int(curve["n_units"]), "n_scorable_ship_bearing": int(curve["n_scorable_ship_bearing"])}


def run_frontier(token, j: xp2calib.Joined, rows: Mapping) -> dict:
    """secondary_frontier.json (sheet 5.2; critic L): per screen of a calibrated Table I row (xp2table.ROW_ENTRY: SEA,
    SEA_O, CLS800, CLS400, DET2, DET4, CFAR, ORACLE) and per group the ``frontier`` on the units of the row's evaluation
    scenes of T (T_4o for S-SEA-O), "in-sample single-threshold curve on the T units"; S-CFAR also at its three nominal
    thresholds (rule s4; row 7 is Pfa 1e-6). The operating points of the calibrated runs at 0.02, 0.05 and 0.10 are
    read from ``rows`` (the parsed table1_rows.json), each with its design, screen and form."""
    xguard.require_token(token, "the frontier file of Fig. 2")
    nominal = [rule_v3.nominal_threshold(p) for p in rule_v3.NOMINAL_PFAS]
    screens: Dict[str, dict] = {}
    for row, (_, screen, _) in xp2table.ROW_ENTRY.items():
        if screen in screens:
            continue
        scenes = xp2table._scenes(j, row)
        units, grid = xp2calib._units(j, screen, scenes), xp2calib._grid(screen)
        screens[screen] = {"n_eval_scenes": len(scenes), "groups": {
            name: _frontier_lists(frontier(token, units, grid, g, nominal if screen == "CFAR" else ()))
            for g, name in xcalibrate.GROUP_NAMES.items()}}
    points = []
    for x in rows["rows"]:
        if x["row"] in xp2table.ROW_ENTRY:
            design, screen, form = xp2table.ROW_ENTRY[x["row"]]
            points.append({"row": x["row"], "alpha": x["alpha"], "design": design, "screen": screen, "form": form,
                           **{f"{k}_{g}": x["pooled"][f"{k}_{g}"] for k in ("kept_fraction", "smr")
                              for g in xcalibrate.GROUP_NAMES.values()}})
    return {"name": _FRONTIER_NAME, "nominal_thresholds": dict(zip((str(p) for p in rule_v3.NOMINAL_PFAS), nominal)),
            "screens": screens, "operating_points": points}
