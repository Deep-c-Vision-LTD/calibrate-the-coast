"""Decisions of rule section 12 as pure functions (code rounds R6a and R6b of xview3_dev/PHASE2_PLAN.md, P2-08 and
P2-09; DEC27, DEC29; rule version 4.0). They compute nothing: ``calibrate.validity_check`` (through
``xcalibrate.gate_v``), ``evaluate.e1_category`` and the family of sarscreen.xp2table do. K1 (code round R7, P2-10;
DEC31) takes the per-scene medians of the timing session (sarscreen.xsession.summarise), G5 the E2 level
(evaluate.e2_level).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Mapping, Tuple

from . import calibrate, rule_v3

GATE_SCREENS = ("CFAR", "SEA")  # plan P2-08: gate V runs S-CFAR and S-SEA (entry 1: CRC gates, LTT is reported)
FORMS = ("marginal", "groupwise")  # section 5.2 and 5.3


def gate_v_decision(checks: Mapping[tuple, Mapping[str, object]]) -> dict:
    """Gate V (rule line 345): ``checks`` = {(screen, form, alpha): dict of xcalibrate.gate_v} for exactly the 12 CRC
    combinations of GATE_SCREENS, FORMS and rule_v3.ALPHAS, ValueError otherwise. Passed only if "pass" is True for
    each of the 24 means that CRC guarantees (calibrate.guaranteed_keys: the pooled SMR of the marginal form, the pooled
    one and both groups of the group-wise form). None, an undefined mean, is not a pass; "gate_pass" of
    validity_check is never read, because it is True there."""
    want = [(s, f, a) for s in GATE_SCREENS for f in FORMS for a in rule_v3.ALPHAS]
    if set(checks) != set(want):
        raise ValueError("gate V needs the 12 CRC combinations of S-CFAR and S-SEA, both forms and the three alphas, "
                         "and no other")
    gated = [(c, key) for c in want for key in calibrate.guaranteed_keys(c[1] == "groupwise")]
    failed = [{"screen": s, "form": f, "alpha": a, "key": key} for (s, f, a), key in gated
              if checks[s, f, a][key]["pass"] is not True]
    return {"passed": not failed, "n_gated": len(gated), "failed": failed}


def g3(category: str) -> dict:
    """G3 (rule line 344): what the E1 category (section 9) means for the work that follows."""
    out = {"holds": {"proceed": True, "wording": None},
           "approximately holds": {"proceed": True, "wording": "near alpha"},
           "fails": {"proceed": False, "wording": "see V and K2"}}
    if category not in out:
        raise ValueError(f"{category!r} is no E1 category ({', '.join(out)})")
    return out[category]


def k2(category_b: str, category_b_prime: str) -> bool:
    """K2 (rule line 347): True, a kill, if the group-wise S-CFAR "fails" by the E1 rule under design (b) and also under
    (b'). "fails" is a defined SMR_g above 0.08 in either group, whatever the p95 is (evaluate.e1_category), so the two
    point estimates decide (QC3 (a)). That V passed or was accepted is the condition of every command that gets here
    (xp2calib.require_gate_v, DEC27 item 1). An unknown word is a ValueError."""
    return not any([g3(c)["proceed"] for c in (category_b, category_b_prime)])


def k3(reject_h2: bool, reject_h3: bool, kept: Mapping[str, Tuple[int, int, int]]) -> bool:
    """K3 (rule line 348): True, a pivot, if H2 and H3 are both rejected under Holm and the kept fraction of S-CFAR is
    above that of S-CLS 800 by more than 0.10 in both groups. ``kept``: {"open_sea", "coastal": (units kept by S-CFAR,
    units kept by S-CLS 800, units)}, compared as fractions: floats take 80 and 70 of 100 for more than 0.10. A group
    without units is not above the margin."""
    margin = Fraction(str(rule_v3.K3_KAPPA_MARGIN))
    over = [n > 0 and Fraction(a - b, n) > margin for a, b, n in (kept["open_sea"], kept["coastal"])]
    return bool(reject_h2 and reject_h3 and all(over))


def headline(category: str, reject_h1: bool) -> dict:
    """The conditions of the headline claim (rule section 9): the miss control needs E1 "holds", its coastal part also
    H1 rejected under Holm with the coastal SMR inside the "holds" limits. These lie inside "holds", which asks both
    limits of both groups, so the coastal numbers are not read again. What a K3 pivot means for the headline: ``k3``
    alone says it (DEC29 item 3)."""
    holds = category == "holds"
    return {"miss_control": holds, "coastal": holds and bool(reject_h1)}


def k1_kill_v4(t_ref: Mapping[int, float], t_rows: Mapping[str, Mapping[int, float]]) -> dict:
    """K1 (rule line 346, section 12; DEC31): a kill if no calibrated screen of rule_v3.K1_ROWS has a summed time
    over the 10 timing scenes below that of row 2 and is faster than row 2 on at least K1_MIN_FASTER_SCENES (8) of
    them. ``t_ref`` (row 2) and every ``t_rows[row]`` are {place k: T_{row, k}} (the per-scene medians of the
    session, sarscreen.xsession.summarise), ValueError unless the rows are exactly the K1 rows, the keys exactly the
    places 1 to 10 and every time finite and above 0. Sums are exact Fractions of the floats, so equal sums are no
    smaller sum; a tie is not faster. evaluate.k1_kill (4 faster test scenes of 5) is never called."""
    places = set(range(1, rule_v3.TIMING_SIZE + 1))
    if set(t_rows) != set(rule_v3.K1_ROWS):
        raise ValueError(f"K1 takes the rows {', '.join(rule_v3.K1_ROWS)} (rule line 346), each once and no other")
    for t in (t_ref, *t_rows.values()):
        if set(t) != places or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                                       for v in t.values()):
            raise ValueError("K1 takes a finite time above 0 for each of the places 1 to 10 of the timing subset")
    sum_ref = sum(Fraction(t_ref[k]) for k in sorted(places))
    rows = {}
    for row in rule_v3.K1_ROWS:
        total = sum(Fraction(t_rows[row][k]) for k in sorted(places))
        faster = sum(t_rows[row][k] < t_ref[k] for k in sorted(places))
        rows[row] = {"sum": float(total), "faster": faster,
                     "survives": total < sum_ref and faster >= rule_v3.K1_MIN_FASTER_SCENES}
    survivors = [row for row in rule_v3.K1_ROWS if rows[row]["survives"]]
    return {"kill": not survivors, "survivors": survivors, "sum_ref": float(sum_ref), "rows": rows}


def g5(level: str) -> dict:
    """G5 (rule line 349, section 13 item 5): what the E2 level (evaluate.e2_level) allows the paper to say. Primary:
    "2x" may appear in the title and abstract; secondary: the measured S_9 may be quoted in the abstract, labelled as
    the secondary level, no speed claim in the title; not met: the measured S_9 only, no speed claim in title or
    abstract. Another word is a ValueError."""
    allowed = {"primary": (True, True, True, False), "secondary": (False, False, True, True),
               "not met": (False, False, False, False)}
    if level not in allowed:
        raise ValueError(f"{level!r} is no E2 level ({', '.join(allowed)})")
    return dict(zip(("two_x_title", "two_x_abstract", "s9_abstract", "labelled_secondary"), allowed[level]))
