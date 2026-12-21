"""Tests of sarscreen.xgates (code rounds R6a and R6b, P2-08 and P2-09): the decisions of rule section 12 that these
rounds take, gate V and G3 with the E1 category at the limits of section 9 (R6a), K2, K3 and the conditions of the
headline (R6b; DEC29). No token and no table: pure functions on numbers."""

import math
from fractions import Fraction

import pytest

from sarscreen import evaluate, xgates

ALPHAS = (0.02, 0.05, 0.10)


def check(*, smr=True, open_sea=True, coastal=True, gate_pass=True):
    """What xcalibrate.gate_v returns, with the three "pass" values given."""
    return {**{k: {"mean": 0.01, "se": 0.001, "limit": 0.05, "pass": p, "n_splits": 200, "guaranteed": True}
               for k, p in (("smr", smr), ("smr_open_sea", open_sea), ("smr_coastal", coastal))},
            "gate_pass": gate_pass}


def checks(**changed):
    """The 12 CRC combinations, all passing, with the entries of ``changed`` ("CFAR_groupwise_0.05") replaced."""
    out = {(s, f, a): check() for s in ("CFAR", "SEA") for f in ("marginal", "groupwise") for a in ALPHAS}
    for name, c in changed.items():
        s, f, a = name.split("_")
        out[s, f, float(a)] = c
    return out


# ------------------------------------------------------------------ gate V


def test_gate_v_passes_only_with_24_true_values():
    assert xgates.gate_v_decision(checks()) == {"passed": True, "n_gated": 24, "failed": []}
    got = xgates.gate_v_decision(checks(**{"SEA_groupwise_0.1": check(coastal=False)}))
    assert got == {"passed": False, "n_gated": 24,
                   "failed": [{"screen": "SEA", "form": "groupwise", "alpha": 0.10, "key": "smr_coastal"}]}


def test_every_one_of_the_24_values_is_gated():
    """One failure at a time: marginal gates the pooled SMR, group-wise the pooled one and both groups (rule L345)."""
    n = 0
    for s, f, a in checks():
        for key, arg in (("smr", "smr"), ("smr_open_sea", "open_sea"), ("smr_coastal", "coastal")):
            got = xgates.gate_v_decision({**checks(), (s, f, a): check(**{arg: False})})
            gated = f == "groupwise" or key == "smr"
            assert got["passed"] is (not gated)
            assert got["failed"] == ([{"screen": s, "form": f, "alpha": a, "key": key}] if gated else [])
            n += gated
    assert n == 24


def test_an_undefined_gated_mean_is_not_a_pass_whatever_gate_pass_says():
    """calibrate.validity_check gives "pass" None and gate_pass True when no split has a scorable ship-bearing unit of
    a group (no split at all: the trap of critic T1)."""
    got = xgates.gate_v_decision(checks(**{"CFAR_groupwise_0.02": check(coastal=None, gate_pass=True)}))
    assert got["passed"] is False and [f["key"] for f in got["failed"]] == ["smr_coastal"]
    got = xgates.gate_v_decision(checks(**{"CFAR_groupwise_0.02": check(gate_pass=False)}))
    assert got["passed"] is True
    undefined = {"smr": {"mean": None, "se": None, "pass": None, "guaranteed": True}}
    assert xgates.gate_v_decision(checks(**{"CFAR_marginal_0.05": undefined}))["passed"] is False


def test_another_set_of_combinations_is_an_error():
    missing = checks()
    del missing["SEA", "marginal", 0.05]
    for bad in (missing, {}, {**checks(), ("CFAR_VV", "marginal", 0.05): check()},
                {**missing, ("SEA", "marginal", 0.06): check()}):
        with pytest.raises(ValueError, match="12 CRC combinations"):
            xgates.gate_v_decision(bad)


# ------------------------------------------------------------------ the E1 category and G3


@pytest.mark.parametrize("smr, p95, category", [
    ((6 / 100, 3 / 50), (0.08, 0.08), "holds"),
    ((0.0601, 0.01), (0.07, 0.02), "approximately holds"),
    ((0.06, 0.08), (0.08, 0.2), "approximately holds"),
    ((0.05, 0.05), (math.nextafter(0.08, 1), 0.06), "approximately holds"),
    ((2 / 25, 0.01), (0.09, 0.02), "approximately holds"),
    ((math.nextafter(0.08, 1), 0.01), (0.09, 0.02), "fails"),
    ((0.01, math.nextafter(0.08, 1)), (0.02, 0.09), "fails"),
    ((None, 0.05), (None, 0.06), "approximately holds"),
    ((0.05, 0.05), (0.06, math.inf), "approximately holds"),
    ((None, 0.081), (None, 0.09), "fails")])
def test_the_e1_category_at_the_limits_of_section_9(smr, p95, category):
    assert evaluate.e1_category(dict(zip(("open_sea", "coastal"), smr)), dict(zip(("open_sea", "coastal"), p95))) == \
        category
    assert set(xgates.g3(category)) == {"proceed", "wording"}


def test_g3_holds_the_consequence_of_each_category():
    assert xgates.g3("holds") == {"proceed": True, "wording": None}
    assert xgates.g3("approximately holds") == {"proceed": True, "wording": "near alpha"}
    assert xgates.g3("fails") == {"proceed": False, "wording": "see V and K2"}
    for bad in ("Holds", "", None, "undefined"):
        with pytest.raises(ValueError, match="no E1 category"):
            xgates.g3(bad)


# ------------------------------------------------------------------ K2, K3 and the headline (code round R6b)


def category(open_sea, coastal, p95=0.07):
    """The E1 category of two SMR values, with the same p95 in both groups."""
    groups = ("open_sea", "coastal")
    return evaluate.e1_category(dict(zip(groups, (open_sea, coastal))), dict.fromkeys(groups, p95))


@pytest.mark.parametrize("b, b_prime, kill", [
    ("fails", "fails", True), ("fails", "approximately holds", False), ("fails", "holds", False),
    ("approximately holds", "fails", False), ("holds", "fails", False), ("holds", "holds", False),
    ("approximately holds", "approximately holds", False)])
def test_k2_is_a_failure_under_both_designs(b, b_prime, kill):
    assert xgates.k2(b, b_prime) is kill


@pytest.mark.parametrize("b, b_prime, kill", [
    ((0.081, 0.01), (0.01, 0.081), True),  # each design in another group
    ((0.081, 0.01), (0.08, 0.08), False), ((0.08, 0.08), (0.081, 0.01), False),  # exactly 0.08 is no failure
    ((0.081, 0.01), (None, 0.081), True), ((0.081, 0.01), (None, 0.05), False), ((0.081, None), (0.081, None), True)])
def test_k2_reads_the_point_estimates_alone(b, b_prime, kill):
    """QC3 (a): "fails" is a defined SMR above 0.08 in either group, whatever the p95 is."""
    for p95 in (0.01, 0.3):
        assert xgates.k2(category(*b), category(*b_prime, p95=p95)) is kill


def test_k2_knows_the_three_words_alone():
    for bad in (("fails", "failed"), ("Fails", "fails"), ("holds", None), ("", "holds"), ("holds", "passed")):
        with pytest.raises(ValueError, match="no E1 category"):
            xgates.k2(*bad)


MORE = {"open_sea": (61, 50, 100), "coastal": (40, 29, 100)}  # S-CFAR keeps 0.11 more in both groups


@pytest.mark.parametrize("h2, h3, changed, pivot", [
    (True, True, {}, True), (False, True, {}, False), (True, False, {}, False), (False, False, {}, False),
    (True, True, {"coastal": (39, 29, 100)}, False), (True, True, {"open_sea": (60, 50, 100)}, False),  # one group
    (True, True, {"open_sea": (80, 70, 100)}, False), (True, True, {"coastal": (8050, 6311, 17390)}, False),  # 0.10
    (True, True, {"open_sea": (8051, 6311, 17390)}, True), (True, True, {"coastal": (8050, 6310, 17390)}, True),
    (True, True, {"coastal": (30, 50, 100)}, False), (True, True, {"open_sea": (30, 50, 100)}, False),
    (True, True, {"open_sea": (30, 50, 100), "coastal": (30, 50, 100)}, False),  # fewer by 0.2, rejected as well
    (True, True, {"coastal": (0, 0, 0)}, False), (True, True, {"open_sea": (0, 0, 0)}, False)])
def test_k3_needs_both_rejections_and_more_than_the_margin_in_both_groups(h2, h3, changed, pivot):
    assert xgates.k3(h2, h3, {**MORE, **changed}) is pivot


def test_the_cases_at_the_margin_are_those_that_floats_get_wrong():
    for a, b, n in ((80, 70, 100), (8050, 6311, 17390)):
        assert 10 * (a - b) == n and a / n - b / n > 0.10


@pytest.mark.parametrize("word, h1, miss_control, coastal", [
    ("holds", True, True, True), ("holds", False, True, False), ("approximately holds", True, False, False),
    ("approximately holds", False, False, False), ("fails", True, False, False), ("fails", False, False, False)])
def test_the_headline_conditions(word, h1, miss_control, coastal):
    got = xgates.headline(word, h1)
    assert got == {"miss_control": miss_control, "coastal": coastal} and {type(v) for v in got.values()} == {bool}


def test_the_coastal_limits_of_the_headline_lie_inside_holds():
    """Rule section 9: "holds" asks for SMR at most 0.06 and p95 at most 0.08 in both groups, the coastal one too."""
    assert category(0.01, 0.06, 0.08) == "holds"
    for coastal, p95 in ((0.0601, 0.07), (0.06, 0.0801), (None, 0.07)):
        assert not xgates.headline(category(0.01, coastal, p95), True)["coastal"]


# ------------------------------------------------------------------ K1, G5 and E2 (code round R7, P2-10; DEC31)


K1_ROWS = ("4", "5", "5b", "6", "6b", "8", "9", "9b")  # rule line 346: rows 4o and 9v are not in K1


def times(*parts):
    """{place 1 to 10: seconds} from (value, count) parts in place order."""
    out = [v for v, n in parts for _ in range(n)]
    assert len(out) == 10
    return dict(zip(range(1, 11), out))


REF = times((20.0, 10))  # row 2: 200 s over the 10 timing scenes
SLOW = times((30.0, 10))


def k1(candidate, row="9"):
    """K1 with one candidate row and every other K1 row slower than row 2 on every place."""
    return xgates.k1_kill_v4(REF, {r: (candidate if r == row else SLOW) for r in K1_ROWS})


@pytest.mark.parametrize("candidate, faster, total, survives", [
    (times((10.0, 8), (30.0, 2)), 8, 140.0, True),  # A: 8 of 10 faster, smaller sum
    (times((10.0, 7), (25.0, 3)), 7, 145.0, False),  # B: 7 of 10
    (times((19.0, 8), (20.0, 1), (21.0, 1)), 8, 193.0, True),  # C
    (times((10.0, 7), (20.0, 1), (21.0, 2)), 7, 132.0, False),  # D: a tie is not faster
    (times((20.0, 10)), 0, 200.0, False),  # E: all ties, equal sums
    (times((19.0, 9), (29.0, 1)), 9, 200.0, False),  # F: equal sums are no smaller sum
    (times((1.0, 4), (21.0, 6)), 4, 130.0, False)])  # G: 4 of 10
def test_k1_needs_a_smaller_sum_and_8_faster_places_of_10(candidate, faster, total, survives):
    for row in ("9", "6b"):
        got = k1(candidate, row)
        assert got["rows"][row] == {"sum": total, "faster": faster, "survives": survives}
        assert got["survivors"] == ([row] if survives else []) and got["kill"] is (not survives)
        assert got["sum_ref"] == 200.0 and list(got["rows"]) == list(K1_ROWS)
        assert got["rows"]["4" if row != "4" else "5"] == {"sum": 300.0, "faster": 0, "survives": False}


def test_k1_keeps_every_survivor_in_table_order_and_kills_only_without_one():
    a = times((10.0, 8), (30.0, 2))
    got = xgates.k1_kill_v4(REF, {r: (a if r in ("9b", "5") else SLOW) for r in K1_ROWS})
    assert got["survivors"] == ["5", "9b"] and got["kill"] is False
    assert xgates.k1_kill_v4(REF, dict.fromkeys(K1_ROWS, SLOW))["kill"] is True


def test_the_phase_1_k1_would_let_the_7_of_10_case_survive():
    """evaluate.k1_kill asks for 4 faster scenes of 5 (version 2.0): used here it would keep cases B, D and G."""
    for case in (times((10.0, 7), (25.0, 3)), times((10.0, 7), (20.0, 1), (21.0, 2)), times((1.0, 4), (21.0, 6))):
        assert evaluate.k1_kill(REF, {"9": case})["survivors"] == ["9"]
        assert k1(case)["kill"] is True


def test_k1_sums_exactly():
    """A sum below row 2's by a few units in the last place, which the float sums round to equal values."""
    ref = times((1.0, 10))
    for k, v in enumerate((23.838, 18.454, 13.243, 24.711, 12.58, 16.337, 8.351, 15.078, 10.086, 11.558), start=1):
        ref[k] = v
    row = {k: (ref[k] - 0.1 if k <= 8 else ref[k] + 0.4) for k in ref}
    assert sum(row.values()) == sum(ref.values())  # the float sums
    assert sum(Fraction(v) for v in row.values()) < sum(Fraction(v) for v in ref.values())  # the exact sums
    got = xgates.k1_kill_v4(ref, {r: (row if r == "8" else {k: 2 * v for k, v in ref.items()}) for r in K1_ROWS})
    assert got["survivors"] == ["8"] and got["rows"]["8"]["faster"] == 8


@pytest.mark.parametrize("last, survives", [(20.026499999999984, True), (20.026499999999988, False)])
def test_k1_compares_exact_sums_with_row_2_where_floats_round(last, survives):
    """8 places faster; the last place one unit in the last place apart: an exact sum 3.6e-15 s below row 2's 200 s,
    which the float sum rounds to 200.0, survives; an exact sum of 200 s, which a plain float loop rounds below, does
    not."""
    row = times((19.9947, 8), (20.0159, 1), (last, 1))
    total = 0.0
    for k in range(1, 11):
        total += row[k]
    exact = sum(Fraction(v) for v in row.values())
    assert sum(row.values()) == 200.0 and total < 200.0 and (exact < 200 if survives else exact == 200)
    got = k1(row, "5b")
    assert got["survivors"] == (["5b"] if survives else []) and got["rows"]["5b"]["faster"] == 8


def test_k1_refuses_other_rows_places_or_times():
    good = dict.fromkeys(K1_ROWS, SLOW)
    nine = {k: v for k, v in REF.items() if k != 10}
    bad = [(REF, {r: SLOW for r in K1_ROWS if r != "9b"}), (REF, {**good, "4o": SLOW}), (REF, {**good, "9v": SLOW}),
           (REF, {}), (nine, good), (REF, {**good, "9": nine}), (REF, {**good, "9": {**SLOW, 11: 30.0}}),
           ({**REF, 11: 20.0}, good), ({str(k): v for k, v in REF.items()}, good), ({**REF, 3: 0.0}, good),
           ({**REF, 3: -1.0}, good), ({**REF, 3: math.inf}, good), ({**REF, 3: math.nan}, good),
           (REF, {**good, "5": {**SLOW, 2: math.inf}}), (REF, {**good, "5": {**SLOW, 2: None}})]
    for t_ref, t_rows in bad:
        with pytest.raises(ValueError):
            xgates.k1_kill_v4(t_ref, t_rows)


def test_g5_holds_what_each_e2_level_allows():
    keys = ("two_x_title", "two_x_abstract", "s9_abstract", "labelled_secondary")
    assert xgates.g5("primary") == dict(zip(keys, (True, True, True, False)))
    assert xgates.g5("secondary") == dict(zip(keys, (False, False, True, True)))
    assert xgates.g5("not met") == dict(zip(keys, (False, False, False, False)))
    for bad in ("Primary", "", None, "not_met", "met", "holds"):
        with pytest.raises(ValueError):
            xgates.g5(bad)


@pytest.mark.parametrize("parts, level", [
    (((2.0, 5), (1.0, 5)), "primary"),  # S_9 = 30 / 15 = 2.0, smallest per-scene 3 / 2 = 1.5
    (((2.0, 4), (2.0 + 2.0 ** -10, 1), (1.0, 5)), "secondary"),  # S_9 and the smallest just below the primary
    (((3.0, 1), (1.0, 9)), "secondary"),  # S_9 = 2.5, one scene at 1.0 < 1.5
    (((3.0, 2), (1.5, 4), (2.0, 4)), "secondary"),  # S_9 = 30 / 20 = 1.5, smallest 1.0 (a tie)
    (((3.0 + 2.0 ** -8, 1), (3.0, 1), (1.5, 4), (2.0, 3), (2.0 - 2.0 ** -8, 1)), "not met"),  # S_9 1.5, one slower
    (((3.0, 2), (1.5 + 2.0 ** -8, 1), (1.5, 3), (2.0, 4)), "not met")])  # S_9 just below 1.5, smallest 1.0
def test_the_e2_levels_at_their_limits_on_dyadic_medians(parts, level):
    """E2 (rule lines 275 to 278) through evaluate.speedup and evaluate.e2_level as they are (DEC31 item 9), with times
    whose float sums and quotients are exact; G5 follows the level."""
    t2 = times((3.0, 10))
    sp = evaluate.speedup(t2, times(*parts))
    assert evaluate.e2_level(sp) == level
    assert xgates.g5(level)["two_x_title"] is (level == "primary")
