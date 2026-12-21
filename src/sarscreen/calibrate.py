"""Conformal risk control (CRC) and Learn-then-Test (LTT) for the screen threshold.

Guaranteed quantity (ANALYSIS_RULE_v2.md section 2): for a ship-bearing unit u
and threshold t,

    L_u(t) = (1 / n_u) * sum over ships j in u of 1{ cell holding the centre of j is skipped at t },

with a cell skipped when its score is below t. In the primary configuration
the cell is the unit, so L_u(t) = 1{s_u < t}. L_u is in [0, 1] (B = 1), is
non-decreasing in t and never uses the detector.

Losses are represented as "atoms": one (score, weight) pair per ship, weight
1 / n_u, so that sum_u L_u(t) = sum_atoms weight * 1{score < t}. This covers
the binary primary case (all ships of a unit share the unit score) and the
fractional cell-size ablation with the same code.

CRC (section 5.2):  t_hat = max{ t in T : (sum_i L_i(t) + B) / (n + 1) <= alpha },
t_hat = -inf (keep all) if no t qualifies. Group-wise (Mondrian, section 5.3):
the same formula within each group. LTT (section 5.4): fixed-sequence testing
over T in increasing order with exact binomial p-values (binary losses) or
Hoeffding-Bentkus p-values (fractional losses), delta = 0.10.

Exchangeability: the CRC bound E[L(t_hat)] <= alpha holds when calibration
and evaluation units are exchangeable. That is true by construction only in
the pooled random split (design c). In designs a, b, b' and d the realised
miss rate is an empirical test of robustness to scene shift.

Always-kept cells (Amendment 1, sections 2.5-2.8 and 5 [A1]): an S-CFAR cell
with score +inf is always kept (AK). A ship whose cell is AK is never skipped,
so it is not part of any loss: n'_u = ships of u whose cell is not AK, and
L_u(t) = (1 / n'_u) * sum over those ships of 1{ cell skipped at t }. u is a
scorable ship-bearing unit if n'_u >= 1; only scorable ship-bearing units are
calibration units and enter the primary SMR (in the primary configuration an
AK unit is simply not a calibration unit). The SMR over all ship-bearing
units, with AK ships counted as not missed, is reported as a secondary
quantity; it is never larger than the primary SMR. Scores of the other
screens are finite or -inf, so nothing changes for them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import special, stats

from . import rule

EPS = 1e-9
OPEN, COASTAL = 0, 1
GROUP_NAMES = {OPEN: "open_sea", COASTAL: "coastal"}

# ------------------------------------------------------------------ data


@dataclass
class Units:
    """All evaluation-relevant information about a set of units (any number of scenes).

    scene, score, group, n_ships: one entry per unit. block: resampling block id
    within its scene (section 1), optional. ship_unit, ship_score: one entry per
    ship (index of its unit, score of the cell holding its centre); if omitted,
    the primary binary configuration is assumed (ship_score = unit score).
    A score of +inf marks an always-kept (AK) cell [A1]; ``n_scorable`` counts the
    ships of each unit whose cell is not AK (n'_u of section 2.5).
    """

    scene: np.ndarray
    score: np.ndarray
    group: np.ndarray
    n_ships: np.ndarray
    block: Optional[np.ndarray] = None
    ship_unit: Optional[np.ndarray] = None
    ship_score: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.scene = np.asarray(self.scene, dtype=np.int64)
        self.score = np.asarray(self.score, dtype=np.float64)
        self.group = np.asarray(self.group, dtype=np.int64)
        self.n_ships = np.asarray(self.n_ships, dtype=np.int64)
        n = self.scene.size
        for a in (self.score, self.group, self.n_ships):
            if a.size != n:
                raise ValueError("unit arrays must have equal length")
        if self.ship_unit is None:
            self.ship_unit = np.repeat(np.arange(n), self.n_ships)
            self.ship_score = self.score[self.ship_unit]
        else:
            self.ship_unit = np.asarray(self.ship_unit, dtype=np.int64)
            self.ship_score = np.asarray(self.ship_score, dtype=np.float64)
            counts = np.bincount(self.ship_unit, minlength=n)
            if not np.array_equal(counts, self.n_ships):
                raise ValueError("ship_unit counts disagree with n_ships")
        # a NaN score would count as "not skipped" in the calibration sums (NaN < t is False) but as
        # skipped at test time (NaN >= t is False): silent under-coverage, so refuse it
        if np.isnan(self.score).any() or np.isnan(self.ship_score).any():
            raise ValueError("NaN screen scores: every unit needs a real score, -inf or +inf (AK)")
        scorable_ship = ~np.isposinf(self.ship_score)
        self.n_scorable = np.bincount(self.ship_unit[scorable_ship], minlength=n).astype(np.int64)

    @property
    def ak(self) -> np.ndarray:
        """Always-kept units (score +inf) [A1]."""
        return np.isposinf(self.score)

    @property
    def scorable_ship_bearing(self) -> np.ndarray:
        """Units with n'_u >= 1: calibration and primary-SMR units [A1]."""
        return self.n_scorable > 0

    @property
    def n(self) -> int:
        return int(self.scene.size)

    @property
    def binary(self) -> bool:
        return bool(np.array_equal(self.ship_score, self.score[self.ship_unit]))

    def with_score(self, score: np.ndarray, ship_score: Optional[np.ndarray] = None) -> "Units":
        return Units(self.scene, score, self.group, self.n_ships, self.block,
                     self.ship_unit if ship_score is not None else None, ship_score)

    def subset(self, scenes: Sequence[int]) -> "Units":
        """The units of the given scenes (order kept), e.g. CFAR units on scenes 11-15 so that
        they align with learned-screen units for the H2-H4 bootstrap."""
        keep = np.isin(self.scene, list(scenes))
        new_index = np.cumsum(keep) - 1
        ship_keep = keep[self.ship_unit]
        block = None if self.block is None else self.block[keep]
        return Units(self.scene[keep], self.score[keep], self.group[keep], self.n_ships[keep], block,
                     new_index[self.ship_unit[ship_keep]], self.ship_score[ship_keep])


@dataclass
class Threshold:
    t: float
    n: int
    alpha: float
    method: str
    feasible: bool
    bound: float  # CRC: (S(t_hat) + B) / (n + 1); LTT: p-value at t_hat
    min_alpha: float  # 1 / (n + 1), the smallest attainable CRC alpha
    emp_risk: float  # R_hat_n(t_hat)
    delta: Optional[float] = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# ------------------------------------------------------------------ core formulas


def loss_sums(atom_scores: np.ndarray, atom_weights: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """S(t) = sum_atoms w * 1{score < t} for every t in the grid."""
    s = np.asarray(atom_scores, dtype=np.float64)
    w = np.asarray(atom_weights, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    cw = np.concatenate([[0.0], np.cumsum(w[order])])
    return cw[np.searchsorted(s[order], grid, side="left")]


def _last_of_prefix(ok: np.ndarray) -> int:
    """Index of the last True of the initial run of True values (-1 if ok[0] is False)."""
    if ok.all():
        return ok.size - 1
    return int(np.argmax(~ok)) - 1


def crc(atom_scores, atom_weights, n: int, alpha: float, grid: np.ndarray, B: float = rule.LOSS_BOUND) -> Threshold:
    """CRC threshold of section 5.2 on a fixed ascending grid starting at -inf."""
    grid = np.asarray(grid, dtype=np.float64)
    min_alpha = B / (n + 1)
    if n == 0 or B > alpha * (n + 1) + EPS:
        return Threshold(-np.inf, n, alpha, "crc", False, min_alpha, min_alpha, 0.0)
    S = loss_sums(atom_scores, atom_weights, grid)
    ok = (S + B) <= alpha * (n + 1) + EPS
    last = _last_of_prefix(ok)
    if last < 0:
        return Threshold(-np.inf, n, alpha, "crc", False, min_alpha, min_alpha, 0.0)
    return Threshold(float(grid[last]), n, alpha, "crc", True, float((S[last] + B) / (n + 1)), min_alpha,
                     float(S[last] / n))


def snap_down(grid: np.ndarray, value: float) -> float:
    """Largest grid value <= value (grid ascending, grid[0] = -inf)."""
    return float(grid[np.searchsorted(grid, value, side="right") - 1])


def crc_binary_fast(cal_scores: np.ndarray, alpha: float, grid: np.ndarray) -> float:
    """Closed form of CRC for binary losses: t_hat = largest grid value <= s_(k+1),
    k = floor(alpha (n + 1) - 1), the (k+1)-th smallest calibration score."""
    s = np.asarray(cal_scores, dtype=np.float64)
    n = s.size
    k = int(np.floor(alpha * (n + 1) - 1 + EPS))
    if n == 0 or k < 0:
        return -np.inf
    if k >= n:
        return float(grid[-1])
    return snap_down(grid, np.partition(s, k)[k])


def hb_pvalue(r_hat: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Hoeffding-Bentkus p-value for H0: R > alpha (Bates et al.; section 5.4)."""
    r = np.asarray(r_hat, dtype=np.float64)
    a = np.minimum(r, alpha)
    h1 = special.xlogy(a, a / alpha) + special.xlogy(1 - a, (1 - a) / (1 - alpha))
    hoeff = np.exp(-n * h1)
    bent = np.e * stats.binom.cdf(np.ceil(n * r - EPS), n, alpha)
    return np.minimum(hoeff, bent)


def ltt(atom_scores, atom_weights, n: int, alpha: float, grid: np.ndarray, delta: float = rule.LTT_DELTA,
        binary: bool = True) -> Threshold:
    """Learn-then-Test with fixed-sequence testing over the ascending grid."""
    grid = np.asarray(grid, dtype=np.float64)
    min_alpha = 1.0 / (n + 1)
    if n == 0:
        return Threshold(-np.inf, 0, alpha, "ltt", False, 1.0, min_alpha, 0.0, delta)
    S = loss_sums(atom_scores, atom_weights, grid)
    if binary:
        p = stats.binom.cdf(np.rint(S), n, alpha)
    else:
        p = hb_pvalue(S / n, n, alpha)
    last = _last_of_prefix(p <= delta)
    if last < 0:
        return Threshold(-np.inf, n, alpha, "ltt", False, float(p[0]), min_alpha, 0.0, delta)
    return Threshold(float(grid[last]), n, alpha, "ltt", True, float(p[last]), min_alpha, float(S[last] / n), delta)


def ltt_binary_fast(cal_scores: np.ndarray, alpha: float, grid: np.ndarray, delta: float = rule.LTT_DELTA) -> float:
    """Closed form of binary LTT: k* = max{k : BinomCDF(k; n, alpha) <= delta}."""
    s = np.asarray(cal_scores, dtype=np.float64)
    n = s.size
    if n == 0:
        return -np.inf
    cdf = stats.binom.cdf(np.arange(n + 1), n, alpha)
    kstar = int(np.sum(cdf <= delta)) - 1
    if kstar < 0:
        return -np.inf
    if kstar >= n:
        return float(grid[-1])
    return snap_down(grid, np.partition(s, kstar)[kstar])


# ------------------------------------------------------------------ atoms from units


def atoms(units: Units, cal_idx: np.ndarray, group: Optional[int] = None, scene_weights: bool = False):
    """(atom_scores, atom_weights, n) for the scorable ship-bearing calibration units in cal_idx.

    cal_idx may contain repeats (bootstrap): every occurrence is a separate unit.
    group: restrict to units of this group. scene_weights: weights for scene-level
    CRC (section 5.5), where each scene's loss is its SMR over scorable units.
    Ships in AK cells (score +inf) are dropped and each remaining ship weighs 1 / n'_u
    [A1]; without AK cells this is the version 1.0 computation.
    """
    cal_idx = np.asarray(cal_idx, dtype=np.int64)
    sel = cal_idx[units.n_scorable[cal_idx] > 0]
    if group is not None:
        sel = sel[units.group[sel] == group]
    n = int(sel.size)
    if n == 0:
        return np.empty(0), np.empty(0), 0
    # map each selected occurrence to its ships
    order = np.argsort(units.ship_unit, kind="mergesort")
    starts = np.searchsorted(units.ship_unit[order], sel, side="left")
    counts = units.n_ships[sel]
    rep = np.repeat(np.arange(n), counts)
    offs = np.arange(rep.size) - np.repeat(np.cumsum(counts) - counts, counts)
    ship_idx = order[np.repeat(starts, counts) + offs]
    w = 1.0 / units.n_scorable[sel][rep]
    if scene_weights:
        scenes = units.scene[sel]
        uniq, inv, per = np.unique(scenes, return_inverse=True, return_counts=True)
        w = w / per[inv][rep]
        n = int(uniq.size)
    sc = units.ship_score[ship_idx]
    keep = ~np.isposinf(sc)
    return sc[keep], w[keep], n


# ------------------------------------------------------------------ calibration and keep decisions


def calibrate(units: Units, cal_idx, alpha: float, grid: np.ndarray, groupwise: bool, method: str = "crc",
              delta: float = rule.LTT_DELTA, scene_level: bool = False) -> dict:
    """Thresholds for one calibration set. Returns {group: Threshold}; the
    marginal version maps every group to the same Threshold."""
    groups = (OPEN, COASTAL) if groupwise else (None,)
    out = {}
    for g in groups:
        sc, w, n = atoms(units, cal_idx, g, scene_weights=scene_level)
        if method == "crc":
            th = crc(sc, w, n, alpha, grid)
        elif method == "ltt":
            if scene_level:
                raise ValueError("LTT is not defined for scene-level units in this study")
            th = ltt(sc, w, n, alpha, grid, delta, binary=units.binary)
        else:
            raise ValueError(method)
        out[g] = th
    if not groupwise:
        out = {OPEN: out[None], COASTAL: out[None]}
    return out


def thresholds_for(units: Units, idx: np.ndarray, thr: dict) -> np.ndarray:
    return np.array([thr[OPEN].t, thr[COASTAL].t])[units.group[idx]]


def keep_units(units: Units, idx: np.ndarray, thr: dict) -> np.ndarray:
    """Keep decision for units idx: s_u >= t_hat of the unit's group."""
    return units.score[idx] >= thresholds_for(units, idx, thr)


def ship_missed(units: Units, idx: np.ndarray, thr: dict) -> tuple[np.ndarray, np.ndarray]:
    """For ships whose unit is in idx: (ship indices, missed flags)."""
    idx = np.asarray(idx)
    mask = np.isin(units.ship_unit, idx)
    sidx = np.nonzero(mask)[0]
    tg = np.array([thr[OPEN].t, thr[COASTAL].t])[units.group[units.ship_unit[sidx]]]
    return sidx, units.ship_score[sidx] < tg


def nominal_keep(scores: np.ndarray, pfa: float) -> np.ndarray:
    """Row 7: keep iff s_u >= Phi^{-1}(1 - Pfa); no calibration (AK units, score +inf, are kept)."""
    return np.asarray(scores) >= float(stats.norm.isf(pfa))


# ------------------------------------------------------------------ in-sample policy (gate G1)


def insample_threshold(units: Units, idx: np.ndarray, target: float, grid: np.ndarray,
                       group: Optional[int] = None) -> tuple[float, int, float]:
    """Largest grid threshold whose in-sample SMR over the scorable ship-bearing units of idx
    (of ``group``) is <= target. (t, n units, SMR at t); t = -inf if there is no such unit."""
    sc, w, n = atoms(units, idx, group)
    if n == 0:
        return -np.inf, 0, float("nan")
    S = loss_sums(sc, w, grid)
    last = _last_of_prefix(S / n <= target + EPS)  # S is non-decreasing in t and S(-inf) = 0
    return float(grid[last]), n, float(S[last] / n)


def insample_policy(units: Units, idx: np.ndarray, target: float, grid: np.ndarray, groupwise: bool) -> dict:
    """In-sample keep policy of gate G1 (section 12 [A1]).

    groupwise=True (the row-9 policy, G1 v2): for each group g, t_g = the largest grid threshold
    whose SMR over the scorable ship-bearing units of g in idx is <= target; a group without
    scorable ship-bearing units is kept whole (t_g = -inf). groupwise=False: one threshold over
    all scorable ship-bearing units (the marginal row-8 form). A unit is kept iff s_u >= t of its
    group, so AK units (+inf) are always kept and no-sea units (-inf) only when t = -inf.
    Kept fraction = kept units / all units of idx."""
    idx = np.asarray(idx, dtype=np.int64)
    if groupwise:
        th = {g: insample_threshold(units, idx, target, grid, g) for g in (OPEN, COASTAL)}
    else:
        one = insample_threshold(units, idx, target, grid, None)
        th = {OPEN: one, COASTAL: one}
    t = np.array([th[OPEN][0], th[COASTAL][0]])[units.group[idx]]
    keep = units.score[idx] >= t
    g = units.group[idx]
    out = {"kept_fraction": float(keep.mean()) if keep.size else None, "n_units": int(idx.size),
           "kept": int(keep.sum()), "n_ak": int(units.ak[idx].sum()),
           "target_smr": target, "groupwise": bool(groupwise)}
    for gid, name in GROUP_NAMES.items():
        m = g == gid
        out[name] = {"threshold": th[gid][0], "n_scorable_ship_bearing": th[gid][1], "smr": th[gid][2],
                     "n_units": int(m.sum()), "kept_fraction": float(keep[m].mean()) if m.any() else None,
                     "n_ak": int(units.ak[idx][m].sum()),
                     "n_minus_inf": int(np.isneginf(units.score[idx][m]).sum())}  # no-sea units under the AK rule
    out["keep"] = keep
    return out


# ------------------------------------------------------------------ designs


@dataclass
class Fold:
    name: str
    cal_scenes: tuple
    eval_scenes: tuple
    thresholds: dict
    eval_idx: np.ndarray = field(repr=False)
    keep: np.ndarray = field(repr=False)
    ship_idx: np.ndarray = field(repr=False)
    missed: np.ndarray = field(repr=False)


def _fold(units: Units, name, cal_scenes, eval_scenes, alpha, grid, groupwise, method, delta, scene_level=False) -> Fold:
    cal_idx = np.nonzero(np.isin(units.scene, cal_scenes))[0]
    eval_idx = np.nonzero(np.isin(units.scene, eval_scenes))[0]
    thr = calibrate(units, cal_idx, alpha, grid, groupwise, method, delta, scene_level)
    sidx, missed = ship_missed(units, eval_idx, thr)
    return Fold(name, tuple(cal_scenes), tuple(eval_scenes), thr, eval_idx, keep_units(units, eval_idx, thr), sidx, missed)


def design_official(units: Units, alpha: float, grid, groupwise: bool, method="crc", delta=rule.LTT_DELTA,
                    cal_scenes: Sequence[int] = rule.TRAIN_SCENES, eval_scenes: Sequence[int] = rule.TEST_SCENES):
    """(a) calibrate on scenes 1-10 (or cal_scenes), evaluate on 11-15."""
    return [_fold(units, "official", tuple(cal_scenes), tuple(eval_scenes), alpha, grid, groupwise, method, delta)]


def design_leave_one_out(units: Units, scenes: Sequence[int], alpha: float, grid, groupwise: bool, method="crc",
                         delta=rule.LTT_DELTA, scene_level: bool = False):
    """(b) LOSO-15 with scenes = 1..15; (b') LOTSO with scenes = 11..15."""
    folds = []
    for k in scenes:
        cal = tuple(s for s in scenes if s != k)
        folds.append(_fold(units, f"holdout_{k:02d}", cal, (k,), alpha, grid, groupwise, method, delta, scene_level))
    return folds


def design_pooled(units: Units, alpha: float, grid, groupwise: bool, n_splits: int = rule.POOLED_SPLITS,
                  method="crc", delta=rule.LTT_DELTA, seeds: Optional[Sequence[int]] = None):
    """(c) pooled random split: a simple random half of all units calibrates
    (its ship-bearing units), the other half evaluates; seeds 0..199.
    Returns per-split summaries (dicts) from ``evaluate.summarise``."""
    from . import evaluate

    seeds = range(n_splits) if seeds is None else seeds
    out = []
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(units.n)
        cal_idx, eval_idx = perm[: units.n // 2], perm[units.n // 2 :]
        thr = calibrate(units, cal_idx, alpha, grid, groupwise, method, delta)
        keep = keep_units(units, eval_idx, thr)
        sidx, missed = ship_missed(units, eval_idx, thr)
        s = evaluate.summarise(units, eval_idx, keep, sidx, missed)
        s["seed"] = int(seed)
        s["t"] = {GROUP_NAMES[g]: thr[g].t for g in (OPEN, COASTAL)}
        out.append(s)
    return out


def guaranteed_keys(groupwise: bool) -> tuple:
    """Quantities that CRC bounds in design (c). Marginal CRC bounds the overall SMR only;
    its per-group SMRs are not guaranteed (coastal under-coverage is hypothesis H1, not a
    bug). Group-wise (Mondrian) CRC bounds each group, and hence the overall SMR."""
    return ("smr", "smr_open_sea", "smr_coastal") if groupwise else ("smr",)


def validity_check(split_summaries: list, alpha: float, groupwise: Optional[bool] = None) -> dict:
    """Gate V (section 12): mean SMR over the splits <= alpha + 2 MC SE.

    Every quantity is reported; ``gate_pass`` is decided only on the quantities the
    calibration actually guarantees (``guaranteed_keys``). groupwise=None (legacy)
    gates on every key."""
    res = {}
    keys = ("smr", "smr_open_sea", "smr_coastal")
    gated = keys if groupwise is None else guaranteed_keys(groupwise)
    for key in keys:
        v = np.array([s[key] for s in split_summaries if s.get(key) is not None and np.isfinite(s[key])])
        if v.size == 0:
            res[key] = {"mean": None, "se": None, "pass": None, "guaranteed": key in gated}
            continue
        se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
        res[key] = {"mean": float(v.mean()), "se": se, "limit": alpha + 2 * se, "pass": bool(v.mean() <= alpha + 2 * se),
                    "n_splits": int(v.size), "guaranteed": key in gated}
    res["gate_pass"] = bool(all(res[k]["pass"] is not False for k in gated))
    return res


def design_scene_level(units: Units, alpha: float, grid, groupwise: bool, mode: str = "loso"):
    """(d) scene-level CRC: units are scenes, scene loss = SMR of the scene.
    mode "loso" (n = 14) or "official" (n = 10). Only alpha >= 1/(n+1) is feasible."""
    if mode == "loso":
        return design_leave_one_out(units, rule.SCENES, alpha, grid, groupwise, "crc", scene_level=True)
    if mode == "official":
        return [_fold(units, "official_scene_level", rule.TRAIN_SCENES, rule.TEST_SCENES, alpha, grid, groupwise,
                      "crc", rule.LTT_DELTA, scene_level=True)]
    raise ValueError(mode)


def build_units(per_scene: dict, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> Units:
    """Assemble Units from per-scene grids: per_scene[k] = dict(score=(R, C), group=(R, C), n_ships=(R, C)).
    Unit order: scene-major, then row-major over the grid. Resampling blocks are 5 x 5 units."""
    sc, s, g, n, b = [], [], [], [], []
    for k in sorted(per_scene):
        d = per_scene[k]
        R, C = np.asarray(d["score"]).shape
        ii, jj = np.meshgrid(np.arange(R), np.arange(C), indexing="ij")
        sc.append(np.full(R * C, k))
        s.append(np.asarray(d["score"], dtype=np.float64).ravel())
        g.append(np.asarray(d["group"]).ravel())
        n.append(np.asarray(d["n_ships"]).ravel())
        bw = rule.RESAMPLING_BLOCK_UNITS
        b.append(((ii // bw) * (-(-C // bw)) + (jj // bw)).ravel())
    return Units(np.concatenate(sc), np.concatenate(s), np.concatenate(g), np.concatenate(n), np.concatenate(b))
