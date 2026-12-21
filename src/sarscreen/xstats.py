"""xView3 resampling for the endpoints and the confirmatory family (ANALYSIS_RULE_v3.md sections 9, 10).

* Stratified resampling-block bootstrap with recalibration (H2 to H5, s10 [A2]): B = 10,000, seed
  20261129. In each replicate, for each T scene, its resampling blocks (those that hold at least one
  unit; s1) are drawn with replacement, as many as it has. Block counts differ between scenes, so
  the draws are ragged: one generator call ``default_rng(seed).integers(0, high, size=(B, sum nb))``
  with ``high`` repeating each scene's block count once per drawn position. With equal block counts
  this is exactly ``stats.block_draws`` of version 2.0 (same stream, reshaped).
  For each held-out location l of design (b'), the LOTSO thresholds are recomputed from the scorable
  ship-bearing units in the resampled blocks of the T scenes of the other locations (repeats count as
  separate units; AK units never calibrate, s10 [A1]) with ``calibrate.crc_binary_fast`` and applied
  to the units in the resampled blocks of l's T scenes.
* H5 matching inside each resampled block instance (detections by box centre and label rows by
  position assigned to units), cached by the keep mask of the block's unit slots; the point matcher is
  passed in (the s8.3 matcher of the detection module at integration), so this module does not depend
  on it. A replicate in which one arm does not reach r* gets Delta = +inf or -inf; both unreached: 0
  (version 2.0 convention).
* Location-cluster bootstrap (E1 and H1, s10 [A2]): thresholds fixed at their LOLO values, the
  locations of D and T resampled with replacement, the pooled ratio recomputed (locations without
  scorable ship-bearing units of the group add zero to both sums): ``stats.scene_cluster_bootstrap``
  on per-location sums. The E1 95th percentile (``e1_smr_p95``, returned as "p95" by
  ``location_cluster_bootstrap``) keeps all B replicates and counts a replicate whose SMR_g is
  undefined (no scorable ship-bearing unit of the group among the drawn locations) as +inf, so it
  counts against "holds"; with no undefined replicate it is the version 2.0 p95 exactly.
* p-values, percentile CIs and Holm (``delta_test``): ``stats.p_two_sided``,
  ``stats.p_one_sided_greater`` and ``stats.holm`` unchanged, on all B replicates; an undefined (NaN)
  replicate counts against the directional claim (it is scored as Delta = 0, so p keeps B + 1 in its
  denominator). The percentile CI (``percentile_ci_inf``) runs over the defined replicates and is
  ``stats.percentile_ci`` except where numpy's linear interpolation meets an infinite replicate and
  returns NaN; there it returns the extended-real value (+inf when both neighbours are +inf). With no
  NaN and no infinite replicate, ``delta_test`` is the version 2.0 computation exactly.

With every location one scene (``location = {k: k}``) and equal block counts, every function here
reproduces its version 2.0 counterpart in ``sarscreen.stats`` exactly (s15 test (20)).
"""

from __future__ import annotations

from typing import Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import calibrate, evaluate, rule_v3, stats
from .calibrate import COASTAL, OPEN, crc_binary_fast

# ------------------------------------------------------------------ resampling blocks and ragged draws


def scene_blocks(units: calibrate.Units, scenes: Sequence[int]) -> List[List[np.ndarray]]:
    """Per scene of ``scenes`` (in that order) the unit indices of each of its resampling blocks
    0..nb - 1 (``units.block``, compacted per scene by the unit table), units in table order. A scene
    without units has no block. Refuses non-compacted blocks (a block index without a unit), because
    s1 counts only the blocks that hold at least one unit."""
    if units.block is None:
        raise ValueError("units.block is required for the resampling-block bootstrap")
    block = np.asarray(units.block, dtype=np.int64)
    out = []
    for k in scenes:
        idx = np.nonzero(units.scene == int(k))[0]
        if idx.size == 0:
            out.append([])
            continue
        b = block[idx]
        if b.min() < 0:
            raise ValueError(f"scene {k}: negative resampling-block index")
        counts = np.bincount(b)
        if (counts == 0).any():
            raise ValueError(f"scene {k}: resampling blocks are not compacted (index without a unit)")
        order = np.argsort(b, kind="stable")
        out.append(np.split(idx[order], np.cumsum(counts)[:-1]))
    return out


def block_draws_ragged(n_blocks: Sequence[int], B: int = rule_v3.BOOTSTRAP_B,
                       seed: int = rule_v3.BOOTSTRAP_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """(draws int64 (B, sum nb), offsets int64 (S + 1,)) for scenes with nb_s resampling blocks (s10):
    draws[:, offsets[s]:offsets[s + 1]] are the block indices of scene s, in [0, nb_s), drawn with
    replacement, as many as it has. One call default_rng(seed).integers(0, np.repeat(nb, nb)[None, :],
    size=(B, sum nb)); with every nb = m the reshape (B, S, m) equals stats.block_draws(S, m, B, seed)."""
    nb = np.asarray(n_blocks, dtype=np.int64).ravel()
    if (nb < 0).any():
        raise ValueError("block counts must be non-negative")
    if int(B) < 1:
        raise ValueError("B must be positive")
    offsets = np.concatenate([[0], np.cumsum(nb)]).astype(np.int64)
    total = int(offsets[-1])
    rng = np.random.default_rng(seed)
    if total == 0:
        return np.empty((int(B), 0), dtype=np.int64), offsets
    draws = rng.integers(0, np.repeat(nb, nb)[None, :], size=(int(B), total))
    return draws.astype(np.int64, copy=False), offsets


def identity_draws(n_blocks: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(draws (1, sum nb), offsets): every block of every scene once, in block order. Used for the
    block-partitioned point estimate of H5 (s10: "the difference between full-scene and
    block-partitioned point estimates is reported")."""
    nb = np.asarray(n_blocks, dtype=np.int64).ravel()
    if (nb < 0).any():
        raise ValueError("block counts must be non-negative")
    offsets = np.concatenate([[0], np.cumsum(nb)]).astype(np.int64)
    row = np.concatenate([np.arange(m, dtype=np.int64) for m in nb]) if nb.size else np.empty(0, np.int64)
    return row[None, :], offsets


def _check_draws(draws: np.ndarray, offsets: np.ndarray, nb: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    draws = np.asarray(draws, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    expect = np.concatenate([[0], np.cumsum(np.asarray(nb, dtype=np.int64))])
    if not np.array_equal(offsets, expect):
        raise ValueError("offsets do not match the scenes' resampling-block counts")
    if draws.ndim != 2 or draws.shape[1] != int(expect[-1]):
        raise ValueError("draws must be (B, sum of block counts)")
    if draws.size:
        high = np.repeat(np.asarray(nb, dtype=np.int64), np.asarray(nb, dtype=np.int64))
        if (draws < 0).any() or (draws >= high[None, :]).any():
            raise ValueError("a drawn block index is outside its scene's blocks")
    return draws, offsets


def _replicate_indices(blocks: List[List[np.ndarray]], row: np.ndarray, offsets: np.ndarray) -> List[np.ndarray]:
    """Unit indices of every scene in one replicate: its drawn block instances in draw order."""
    out = []
    for s, blk in enumerate(blocks):
        d = row[offsets[s]:offsets[s + 1]]
        out.append(np.concatenate([blk[j] for j in d]) if d.size else np.empty(0, dtype=np.int64))
    return out


def _scene_list(scenes: Sequence[int]) -> Tuple[int, ...]:
    out = tuple(int(k) for k in scenes)
    if len(set(out)) != len(out):
        raise ValueError(f"scenes lists a scene more than once: {out}")
    return out


def _location_of(location: Mapping[int, int], k: int) -> int:
    try:
        lid = int(location[k])
    except KeyError:
        raise KeyError(f"scene {k} has no location in the location map") from None
    if lid < rule_v3.LOCATION_ID_START:
        raise ValueError(f"location IDs start at {rule_v3.LOCATION_ID_START} (s1 Locations); scene {k} has {lid}")
    return lid


def _location_positions(location: Mapping[int, int], scenes: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(position -> index into the sorted location IDs, sorted location IDs) for the scenes listed."""
    scenes = _scene_list(scenes)
    lid = np.array([_location_of(location, k) for k in scenes], dtype=np.int64)
    locs = np.unique(lid)
    return np.searchsorted(locs, lid), locs


def _holdout_thresholds(u: calibrate.Units, idx_by_scene: Sequence[np.ndarray], loc_pos: np.ndarray,
                        n_locs: int, alpha: float, grid: np.ndarray, groupwise: bool,
                        method: str = "crc") -> np.ndarray:
    """(n_locs, 2) thresholds [open, coastal]: for each held-out location, binary CRC on the scorable
    ship-bearing units of the other locations' scenes in ``idx_by_scene`` (repeats count, s10). Code round
    R8a (sheet section 4; DEC33 item 6): method "ltt" gives binary LTT by its closed form
    (calibrate.ltt_binary_fast, delta rule_v3.LTT_DELTA), equal to calibrate.ltt(..., binary=True)."""
    if method == "crc":
        def fit(sc):
            return crc_binary_fast(sc, alpha, grid)
    elif method == "ltt":
        def fit(sc):
            return calibrate.ltt_binary_fast(sc, alpha, grid, rule_v3.LTT_DELTA)
    else:
        raise ValueError(f"method must be 'crc' or 'ltt', not {method!r}")
    parts = [np.asarray(ix, dtype=np.int64) for ix in idx_by_scene]
    allx = np.concatenate(parts) if parts else np.empty(0, np.int64)
    li = np.repeat(np.asarray(loc_pos, dtype=np.int64), [p.size for p in parts])
    sb = u.n_scorable[allx] > 0  # AK units never calibrate [A1]
    sc, gr, li = u.score[allx[sb]], u.group[allx[sb]], li[sb]
    out = np.empty((n_locs, 2))
    for j in range(n_locs):
        other = li != j
        if groupwise:
            out[j] = [fit(sc[other & (gr == g)]) for g in (OPEN, COASTAL)]
        else:
            out[j] = fit(sc[other])
    return out


def _keep_lists(u: calibrate.Units, idx_by_scene: Sequence[np.ndarray], loc_pos: np.ndarray, n_locs: int,
                alpha: float, grid: np.ndarray, groupwise: bool) -> List[np.ndarray]:
    t = _holdout_thresholds(u, idx_by_scene, loc_pos, n_locs, alpha, grid, groupwise)
    return [u.score[ev] >= t[loc_pos[s]][u.group[ev]] for s, ev in enumerate(idx_by_scene)]


def _kept_fractions(u: calibrate.Units, idx_by_scene: Sequence[np.ndarray], loc_pos: np.ndarray, n_locs: int,
                    alpha: float, grid: np.ndarray, groupwise: bool) -> np.ndarray:
    keeps = _keep_lists(u, idx_by_scene, loc_pos, n_locs, alpha, grid, groupwise)
    kept, tot = np.zeros(2), np.zeros(2)
    for ev, keep in zip(idx_by_scene, keeps):
        g = u.group[ev]
        kept += np.bincount(g, weights=keep, minlength=2)
        tot += np.bincount(g, minlength=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([kept[0] / tot[0], kept[1] / tot[1], kept.sum() / tot.sum()])


def _check_binary(u: calibrate.Units, name: str) -> None:
    if not u.binary:
        raise ValueError(f"{name}: the resampling-block bootstrap is defined for the binary primary loss (cell = unit)")


# ------------------------------------------------------------------ H2 to H4: kept fractions


def location_kept_bootstrap(units_by_screen: Mapping[str, calibrate.Units], location: Mapping[int, int],
                            scenes: Sequence[int], alpha: float, grids: Mapping[str, np.ndarray],
                            B: int = rule_v3.BOOTSTRAP_B, seed: int = rule_v3.BOOTSTRAP_SEED,
                            groupwise: bool = True, draws: Optional[Tuple[np.ndarray, np.ndarray]] = None
                            ) -> dict:
    """H2 to H4 (s10): kept fractions (open sea, coastal, all units) per screen per replicate under
    design (b') with recalibration in every replicate (see the module docstring).

    units_by_screen: {screen: Units} over the same units (scene, group, block and ship counts equal;
    only the score differs), for example ``xcalibrate.units_for(table, s, scenes=T)``. scenes: the T
    scenes (draw order). draws: shared (draws, offsets) from ``block_draws_ragged``; drawn here when
    None. Returns {"replicates": {screen: (B, 3)}, "point": {screen: (3,)} on the original data (the
    design (b') kept fractions), "draws", "offsets", "locations", "n_blocks"}. A group without units
    in a replicate gives NaN for that entry (version 2.0 convention). With location = {k: k} and
    equal block counts this equals stats.lotso_kept_bootstrap (test (20))."""
    names = list(units_by_screen)
    if not names:
        raise ValueError("no screen given")
    base = units_by_screen[names[0]]
    for nm in names:
        u = units_by_screen[nm]
        _check_binary(u, nm)
        for attr in ("scene", "group", "block", "n_ships"):
            if not np.array_equal(getattr(u, attr), getattr(base, attr)):
                raise ValueError(f"screen {nm}: units differ from {names[0]} in {attr}")
        if nm not in grids:
            raise KeyError(f"no threshold grid for screen {nm}")
    loc_pos, locs = _location_positions(location, scenes)
    blocks = scene_blocks(base, scenes)
    nb = [len(b) for b in blocks]
    if draws is None:
        draws_a, offsets = block_draws_ragged(nb, B, seed)
    else:
        draws_a, offsets = _check_draws(draws[0], draws[1], nb)
    Bn = draws_a.shape[0]
    out = {nm: np.empty((Bn, 3)) for nm in names}
    for b in range(Bn):
        idx_by_scene = _replicate_indices(blocks, draws_a[b], offsets)
        for nm in names:
            out[nm][b] = _kept_fractions(units_by_screen[nm], idx_by_scene, loc_pos, locs.size, alpha,
                                         grids[nm], groupwise)
    full = [np.concatenate(blk) if blk else np.empty(0, np.int64) for blk in blocks]
    point = {nm: _kept_fractions(units_by_screen[nm], full, loc_pos, locs.size, alpha, grids[nm], groupwise)
             for nm in names}
    return {"replicates": out, "point": point, "draws": draws_a, "offsets": offsets,
            "locations": [int(x) for x in locs], "n_blocks": nb}


def location_keep_masks(u: calibrate.Units, idx_by_scene: Sequence[np.ndarray], location: Mapping[int, int],
                        scenes: Sequence[int], alpha: float, grid: np.ndarray,
                        groupwise: bool = True) -> List[np.ndarray]:
    """Keep decisions per scene of ``scenes`` (aligned with idx_by_scene, which lists the unit indices
    of each scene, possibly resampled) under location hold-out (design (b'), H5 arm a): the scenes of
    one location share the thresholds calibrated on the other locations' units in idx_by_scene. With
    location = {k: k} this equals stats.lotso_keep_masks."""
    _check_binary(u, "location_keep_masks")
    if len(idx_by_scene) != len(tuple(scenes)):
        raise ValueError("idx_by_scene must have one entry per scene")
    loc_pos, locs = _location_positions(location, scenes)
    return _keep_lists(u, idx_by_scene, loc_pos, locs.size, alpha, grid, groupwise)


class LocationKeepFn:
    """keep_fn(b, s, pos) for ``fp_delta_bootstrap_ragged`` (H5 arm a, row 9 under design (b')): the
    keep mask over the unit slots of block instance ``pos`` of scene position ``s`` in replicate ``b``,
    with thresholds recomputed per held-out location from the replicate's resampled blocks
    (``location_keep_masks``). The masks of the current replicate are cached (calls come in replicate
    order). Slot order = the order of ``scene_blocks`` (table order within a block), which is the
    ``unit_ids`` order the matchers must use."""

    def __init__(self, u: calibrate.Units, location: Mapping[int, int], scenes: Sequence[int], alpha: float,
                 grid: np.ndarray, draws: np.ndarray, offsets: np.ndarray, groupwise: bool = True) -> None:
        _check_binary(u, "LocationKeepFn")
        self.u, self.alpha, self.grid, self.groupwise = u, alpha, np.asarray(grid, dtype=np.float64), groupwise
        self.blocks = scene_blocks(u, scenes)
        self.draws, self.offsets = _check_draws(draws, offsets, [len(b) for b in self.blocks])
        self.loc_pos, self.locs = _location_positions(location, scenes)
        self._b: Optional[int] = None
        self._masks: List[np.ndarray] = []
        self._starts: List[np.ndarray] = []

    def _load(self, b: int) -> None:
        idx = _replicate_indices(self.blocks, self.draws[b], self.offsets)
        self._masks = _keep_lists(self.u, idx, self.loc_pos, self.locs.size, self.alpha, self.grid, self.groupwise)
        self._starts = []
        for s, blk in enumerate(self.blocks):
            sizes = [blk[j].size for j in self.draws[b, self.offsets[s]:self.offsets[s + 1]]]
            self._starts.append(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
        self._b = b

    def __call__(self, b: int, s: int, pos: int) -> np.ndarray:
        if self._b != b:
            self._load(b)
        st = self._starts[s]
        return self._masks[s][st[pos]:st[pos + 1]]


def keep_all_fn(blocks: List[List[np.ndarray]], draws: np.ndarray, offsets: np.ndarray) -> Callable:
    """keep_fn(b, s, pos) that keeps every unit slot of the drawn block (H5 arm b, row 3: exhaustive
    windows plus the land post-filter, applied to the detections beforehand)."""

    def fn(b: int, s: int, pos: int) -> np.ndarray:
        return np.ones(blocks[s][int(draws[b, offsets[s] + pos])].size, dtype=bool)

    return fn


# ------------------------------------------------------------------ E1 and H1: location-cluster bootstrap


def per_location_ratio_parts(units: calibrate.Units, folds: Sequence[calibrate.Fold], group: Optional[int],
                             location: Mapping[int, int], locations: Sequence[int]
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(locations, num, den) over all listed locations, in the order listed: num = sum of L_u and
    den = number of scorable ship-bearing units of the group (s9 E1, s10 H1) over the evaluation units
    of the folds, summed per location of their scenes (evaluate.per_scene_ratio_parts summed per
    location); zeros for locations without such units. group None = both groups. Every evaluation
    scene must appear in one fold only, and its location must be listed."""
    locs = np.asarray([int(x) for x in locations], dtype=np.int64)
    if np.unique(locs).size != locs.size:
        raise ValueError("locations are listed more than once")
    pos = {int(x): i for i, x in enumerate(locs)}
    folds = [getattr(f, "fold", f) for f in folds]
    seen: set = set()
    for f in folds:
        for k in f.eval_scenes:
            if int(k) in seen:
                raise ValueError(f"scene {k} is evaluated in more than one fold")
            seen.add(int(k))
    num = np.zeros(locs.size, dtype=np.float64)
    den = np.zeros(locs.size, dtype=np.int64)
    for g in ((OPEN, COASTAL) if group is None else (group,)):
        sc, nm, dn = evaluate.per_scene_ratio_parts(units, folds, g)
        for k, a, d in zip(sc, nm, dn):
            lid = _location_of(location, int(k))
            if lid not in pos:
                raise ValueError(f"scene {k}: location {lid} is not listed")
            num[pos[lid]] += a
            den[pos[lid]] += int(d)
    return locs, num, den


def location_cluster_bootstrap(num: np.ndarray, den: np.ndarray, B: int = rule_v3.BOOTSTRAP_B,
                               seed: int = rule_v3.BOOTSTRAP_SEED) -> dict:
    """E1 and H1 (s10): stats.scene_cluster_bootstrap on per-location arrays (thresholds fixed at their
    LOLO values; locations resampled with replacement; pooled ratio). Replicates whose denominator is
    zero are undefined (NaN) and counted in "n_undefined"; all B replicates are kept.

    This is the E1 entry point: "p95" is the conservative ``e1_smr_p95`` of the B replicates (an
    undefined replicate counts as +inf, against E1 "holds"), the value to compare with
    rule_v3.E1_P95_MAX (0.08) for each group, for example through ``evaluate.e1_category``. "point"
    (the pooled SMR_g on the real data), "replicates", "n_undefined" and "ci95" (descriptive, over the
    defined replicates) are version 2.0's; "p95_defined" is the version 2.0 p95 over the defined
    replicates only (NaN if none), reported beside it. With no undefined replicate "p95" equals
    "p95_defined" exactly (s15 test (20)). H1 uses "replicates" through ``delta_test``. Also returns
    "B" and "n_locations"."""
    res = stats.scene_cluster_bootstrap(num, den, B, seed)
    res["p95_defined"] = res["p95"]
    res["p95"] = e1_smr_p95(res["replicates"])["p95"]
    res["B"] = int(np.asarray(res["replicates"]).size)
    res["n_locations"] = int(np.asarray(num).size)
    return res


def e1_smr_p95(replicates: np.ndarray) -> dict:
    """E1 (s9 "Holds"): the 95th percentile of the location-cluster bootstrap SMR_g, conservative for
    undefined replicates.

    replicates: the B bootstrap values of SMR_g of one group (``location_cluster_bootstrap``
    "replicates"; B = rule_v3.BOOTSTRAP_B = 10,000 in the analysis, never reduced). A replicate is
    undefined (NaN) when none of its drawn locations holds a scorable ship-bearing unit of the group
    (zero denominator). Version 2.0 (``stats.scene_cluster_bootstrap``) takes the 95th percentile over
    the defined replicates only, which can pass "holds" on fewer than B replicates. Here every
    undefined replicate is set to +inf, so it counts against "holds" (SMR_g p95 <= 0.08), the same
    direction as ``delta_test``'s treatment of undefined replicates, and the 95th percentile of all B
    values is taken with the extended-real convention of ``percentile_ci_inf`` (``percentile_inf``):
    numpy's linear interpolation, and where a neighbour is +inf the infinite neighbour (the finite one
    when its weight is 1). So: no undefined replicate gives exactly ``np.percentile(replicates, 95)``,
    the version 2.0 p95; k undefined of B give the p95 of the extended set (finite values sorted
    below the k values +inf); all B undefined give +inf. At B = 10,000 the position is
    h = 9,999 x 0.95 = 9,499.05, so the p95 is +inf exactly when k >= 500 (5% or more undefined) and
    otherwise the finite 95th percentile of the extended set, which is never below the version 2.0
    value. +inf values that are already in the input stay +inf.
    (Clarification of the rule text, to be recorded in DEVIATIONS.md.)

    Returns {"p95", "n_undefined", "B"}; ValueError for an empty input (B >= 1)."""
    r = np.asarray(replicates, dtype=np.float64).ravel()
    if r.size == 0:
        raise ValueError("E1 p95 needs at least one bootstrap replicate")
    undef = np.isnan(r)
    ext = np.where(undef, np.inf, r)
    return {"p95": percentile_inf(ext, 95, side="upper"), "n_undefined": int(undef.sum()), "B": int(r.size)}


def _lerp_extended(a: float, b: float, t: float, side: str) -> float:
    """a + (b - a) t for sorted neighbours a <= b (at least one infinite) in the extended reals.

    Equal neighbours (the same infinity): that value. t == 0: a. One infinite neighbour: that
    neighbour (-inf + finite stays -inf for t < 1; finite + inf is +inf for t > 0). -inf and +inf with
    0 < t < 1 have no limit: the outer neighbour of the interval end (-inf for the lower bound, +inf
    for the upper bound), which can only widen the interval."""
    if a == b or t == 0:
        return float(a)
    if np.isinf(a) and np.isinf(b):
        return float(a) if side == "lower" else float(b)
    return float(a) if np.isinf(a) else float(b)


def percentile_ci_inf(samples: np.ndarray, level: float = rule_v3.CI_LEVEL) -> Tuple[float, float]:
    """Percentile CI of the defined (non-NaN) replicates that is never NaN because of infinite ones.

    The bounds are ``np.percentile(s, [50 (1 - level), 100 - 50 (1 - level)])`` with numpy's default
    linear interpolation, the call of ``stats.percentile_ci`` (version 2.0), whenever that value is not
    NaN; so with no infinite replicate the result equals ``stats.percentile_ci`` exactly. numpy returns
    NaN when an interpolation neighbour is infinite (inf - inf, or inf * 0, inside its lerp): for
    example 9,800 replicates +inf and 200 replicates 0 give (nan, nan). There the bound is the
    extended-real interpolation of the two neighbours (``_lerp_extended``): +inf (or -inf) when both
    neighbours are that infinity, the infinite neighbour when one is finite (the finite one when its
    weight is 1), and for a -inf / +inf pair -inf as the lower and +inf as the upper bound. The
    neighbours and weight are numpy's 'linear' ones: h = (n - 1) q / 100, a = s_(floor h),
    b = s_(min(floor h + 1, n - 1)), t = h - floor h on the sorted replicates. (nan, nan) if no
    replicate is defined."""
    s = np.asarray(samples, dtype=np.float64).ravel()
    s = s[~np.isnan(s)]
    if s.size == 0:
        return float("nan"), float("nan")
    qs = [50 * (1 - level), 100 - 50 * (1 - level)]  # the expressions of stats.percentile_ci
    with np.errstate(invalid="ignore"):
        base = np.percentile(s, qs)
    if not np.isnan(base).any():
        return float(base[0]), float(base[1])
    srt = np.sort(s)
    n = srt.size
    out = []
    for q, v, side in zip(qs, base, ("lower", "upper")):
        if not np.isnan(v):
            out.append(float(v))
            continue
        h = (n - 1) * np.true_divide(q, 100)
        i = int(np.floor(h))
        j = min(i + 1, n - 1)
        out.append(_lerp_extended(srt[i], srt[j], float(h - i), side))
    return out[0], out[1]


def percentile_inf(samples: np.ndarray, q: float, side: str = "upper") -> float:
    """The q-th percentile (0 <= q <= 100) of the defined (non-NaN) replicates under the extended-real
    convention of ``percentile_ci_inf``: ``np.percentile(s, q)`` with numpy's linear interpolation
    whenever that is not NaN (so the plain numpy value whenever no infinite neighbour makes it NaN),
    otherwise ``_lerp_extended`` of numpy's two neighbours h = (n - 1) q / 100, a = s_(floor h),
    b = s_(min(floor h + 1, n - 1)), t = h - floor h on the sorted replicates; side ("lower" or
    "upper") decides a -inf / +inf pair. NaN if no replicate is defined."""
    if side not in ("lower", "upper"):
        raise ValueError("side must be 'lower' or 'upper'")
    s = np.asarray(samples, dtype=np.float64).ravel()
    s = s[~np.isnan(s)]
    if s.size == 0:
        return float("nan")
    with np.errstate(invalid="ignore"):
        v = float(np.percentile(s, q))
    if not np.isnan(v):
        return v
    srt = np.sort(s)
    h = (srt.size - 1) * np.true_divide(q, 100)
    i = int(np.floor(h))
    j = min(i + 1, srt.size - 1)
    return _lerp_extended(srt[i], srt[j], float(h - i), side)


def delta_test(deltas: np.ndarray, sided: str = "two", level: float = rule_v3.CI_LEVEL) -> dict:
    """p-value and percentile CI of B bootstrap Deltas (s10); sided "two" (H2 to H5) or "greater" (H1,
    H0: Delta <= 0).

    Undefined replicates (NaN: a ratio with a zero denominator, for example a group without units in a
    resample) stay among the B draws (B = 10,000 is never reduced). For the p-value each counts AGAINST
    the directional claim: it is scored as Delta = 0, which falls in #{Delta <= 0} and in
    #{Delta >= 0}, so two-sided p = min(1, 2 min(1 + #{D <= 0} + n_u, 1 + #{D >= 0} + n_u) / (B + 1))
    and one-sided p = (1 + #{D <= 0} + n_u) / (B + 1) (``stats.p_two_sided`` and
    ``stats.p_one_sided_greater`` on the replicates with NaN set to 0; the rule's B + 1 denominator,
    conservative in either direction). The CI is ``percentile_ci_inf`` over the defined replicates;
    "n_undefined" is reported. +/-inf replicates (H5 arms that do not reach r*) count as they are, as
    in version 2.0. With no NaN replicate p is the version 2.0 p exactly, and the CI equals version
    2.0's whenever that one is not NaN (always, with no infinite replicate). (Clarification of
    INTERFACES open point 14, to be recorded in DEVIATIONS.md.)

    Returns {"p", "ci", "level", "B" (all replicates), "B_defined", "n_undefined"}."""
    d = np.asarray(deltas, dtype=np.float64).ravel()
    undef = np.isnan(d)
    if sided == "two":
        p_fn = stats.p_two_sided
    elif sided == "greater":
        p_fn = stats.p_one_sided_greater
    else:
        raise ValueError("sided must be 'two' or 'greater'")
    p = p_fn(np.where(undef, 0.0, d))
    dd = d[~undef]
    return {"p": p, "ci": percentile_ci_inf(dd, level), "level": level, "B": int(d.size),
            "B_defined": int(dd.size), "n_undefined": int(undef.sum())}


# ------------------------------------------------------------------ H5: point matching in block instances


class PointBlockMatcher:
    """H5 (s10): matching inside one resampled block instance, cached by the keep mask of its unit slots.

    unit_ids: the block's units (slot order = ``scene_blocks`` order). det_xy (n, 2) box centres in
    scene pixels, det_conf (n,), det_unit (n,) the unit of each detection centre (post-filtered
    candidates of the row whose centre lies in the block, in the s8.3 list order). label_xy (m, 2),
    label_conf (m,), label_file_row (m,): the non-error label rows of any confidence whose position
    lies in the block (ground truth stays whatever is kept: ships in skipped units count as misses).
    matcher: callable(det_xy, det_conf, label_xy, label_conf, label_file_row) -> (conf descending,
    tp, n_gt), the s8.3 matcher (removed LOW-matched detections excluded); a stub in tests."""

    def __init__(self, unit_ids: np.ndarray, det_xy: np.ndarray, det_conf: np.ndarray,
                 det_unit: np.ndarray, label_xy: np.ndarray, label_conf: np.ndarray,
                 label_file_row: np.ndarray, matcher: Callable) -> None:
        self.unit_ids = np.asarray(unit_ids, dtype=np.int64).ravel()
        if np.unique(self.unit_ids).size != self.unit_ids.size:
            raise ValueError("unit_ids must be unique")
        self.det_xy = np.asarray(det_xy, dtype=np.float64).reshape(-1, 2)
        self.det_conf = np.asarray(det_conf, dtype=np.float64).ravel()
        det_unit = np.asarray(det_unit, dtype=np.int64).ravel()
        if not (self.det_xy.shape[0] == self.det_conf.size == det_unit.size):
            raise ValueError("det_xy, det_conf and det_unit must have one entry per detection")
        if det_unit.size:
            sorter = np.argsort(self.unit_ids, kind="stable")
            i = np.searchsorted(self.unit_ids[sorter], det_unit)
            i = np.minimum(i, max(self.unit_ids.size - 1, 0))
            if self.unit_ids.size == 0 or not np.array_equal(self.unit_ids[sorter][i], det_unit):
                raise ValueError("a detection's unit is not a unit of this block")
            self.det_slot = sorter[i]
        else:
            self.det_slot = np.empty(0, dtype=np.int64)
        self.label_xy = np.asarray(label_xy, dtype=np.float64).reshape(-1, 2)
        self.label_conf = np.asarray(label_conf).ravel()
        self.label_file_row = np.asarray(label_file_row, dtype=np.int64).ravel()
        if not (self.label_xy.shape[0] == self.label_conf.size == self.label_file_row.size):
            raise ValueError("label_xy, label_conf and label_file_row must have one entry per label row")
        self.matcher = matcher
        self.cache: dict = {}

    def match(self, keep_slots: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        k = np.asarray(keep_slots, dtype=bool).ravel()
        if k.size != self.unit_ids.size:
            raise ValueError("keep_slots must have one entry per unit slot of the block")
        key = k.tobytes()
        if key not in self.cache:
            m = k[self.det_slot] if self.det_slot.size else np.zeros(0, dtype=bool)
            conf, tp, n_gt = self.matcher(self.det_xy[m], self.det_conf[m], self.label_xy, self.label_conf,
                                          self.label_file_row)
            self.cache[key] = (np.asarray(conf, dtype=np.float64), np.asarray(tp, dtype=bool), int(n_gt))
        return self.cache[key]


def _arm_matches(matchers: Sequence[Sequence[object]], keep_fn: Callable, b: int, row: np.ndarray,
                 offsets: np.ndarray) -> list:
    """The matches of one arm in replicate b: for every scene position s and drawn block instance pos (``row`` = the
    draws of the replicate) matchers[s][block].match(keep_fn(b, s, pos)), scene by scene in draw order. Factored out
    of fp_delta_bootstrap_ragged in code round R8a (sheet section 4; DEC33 item 6) for the detection intervals."""
    parts = []
    for s in range(len(matchers)):
        for pos, blk in enumerate(row[offsets[s]:offsets[s + 1]]):
            parts.append(matchers[s][int(blk)].match(keep_fn(b, s, pos)))
    return parts


def fp_delta_bootstrap_ragged(matchers_by_scene: Sequence[Sequence[object]], keep_fn_a: Callable,
                              keep_fn_b: Callable, draws: np.ndarray, offsets: np.ndarray,
                              r_star: float, n_scenes: int) -> dict:
    """H5 (s10): Delta = FP per scene at r* of arm a (row 9) minus arm b (row 3) per replicate.

    matchers_by_scene[s][j]: the matcher (``PointBlockMatcher`` or a version 2.0 ``stats.BlockMatcher``)
    of block j of scene position s. keep_fn(b, s, pos) -> bool mask over the unit slots of block
    instance pos of scene s in replicate b. Per arm the matches of every block instance are pooled
    (evaluate.pool_matches) and evaluate.fp_at_recall gives FP per scene (divided by ``n_scenes``).
    One arm unreached: Delta = +inf (a unreached) or -inf (b unreached); both unreached: 0, counted
    in "both_unreached". With equal block counts this equals stats.fp_delta_bootstrap on the
    reshaped draws (test (20))."""
    draws = np.asarray(draws, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    S = len(matchers_by_scene)
    if offsets.size != S + 1 or draws.ndim != 2 or draws.shape[1] != int(offsets[-1]):
        raise ValueError("draws and offsets do not match the scenes of matchers_by_scene")
    B = draws.shape[0]
    deltas = np.empty(B)
    both_unreached = 0
    for b in range(B):
        fps = []
        for keep_fn in (keep_fn_a, keep_fn_b):
            conf, tp, n_gt = evaluate.pool_matches(_arm_matches(matchers_by_scene, keep_fn, b, draws[b], offsets))
            fps.append(evaluate.fp_at_recall(conf, tp, n_gt, n_scenes, r_star))
        ra, rb = fps[0]["reached"], fps[1]["reached"]
        if ra and rb:
            deltas[b] = fps[0]["fp_per_scene"] - fps[1]["fp_per_scene"]
        elif rb:
            deltas[b] = np.inf
        elif ra:
            deltas[b] = -np.inf
        else:
            deltas[b] = 0.0
            both_unreached += 1
    return {"replicates": deltas, "both_unreached": both_unreached}
