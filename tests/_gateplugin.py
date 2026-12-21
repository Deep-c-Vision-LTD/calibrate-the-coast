"""pytest hooks that make the xView3 gate report checkable (ANALYSIS_RULE_v4.md section 15; DEVIATIONS.md
entries 11 and 13; ``sarscreen.xroot.junit_status``).

Imported by tests/conftest.py, and copied as is into the synthetic projects of tests/test_xroot.py, so
it needs nothing but pytest. Two records go into the JUnit report:

1. Section 15 markers. ``@pytest.mark.s15(n)`` marks a test that implements section 15 test (n), for an
   integer n in 1..21; a test that implements several numbers lists them all, for example
   ``@pytest.mark.s15(5, 12)`` (the version 3.0 analog of test (5) inside test (12)). Every number
   becomes a testcase property ``<property name="s15" value="n"/>``, so ``junit_status`` can require a
   passing testcase for every number and in every file that ``xroot.S15_TEST_FILES`` names for it. A
   marker without a number, with keyword arguments, or with anything but an int in 1..21 stops the run
   with a usage error before any test runs.
2. Collection record. The testsuite gets the properties ``gate_collected`` (items collected, before any
   deselection) and ``gate_deselected`` (items removed by -k, -m, --deselect, --lf and the like), so
   ``junit_status`` can tell a complete run from a partial one.

The hooks keep, per session, the s15 numbers of every collected node ID (``STATE_KEY``), which
tests/test_xroot.py compares with the source scan of ``xroot.scan_test_functions``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

S15_MARKER = "s15"
S15_NUMBERS = tuple(range(1, 22))  # equals rule_v4.SECTION15_TESTS (checked in tests/test_xroot.py)
S15_PROPERTY = "s15"  # testcase property name (xroot.S15_PROPERTY)
COLLECTED_PROPERTY = "gate_collected"  # testsuite property (xroot.COLLECTED_PROPERTY)
DESELECTED_PROPERTY = "gate_deselected"  # testsuite property (xroot.DESELECTED_PROPERTY)
STATE_KEY = pytest.StashKey[dict]()

__all__ = ["pytest_collection_modifyitems", "pytest_deselected", "gate_collection_record", "s15_numbers",
           "STATE_KEY", "S15_NUMBERS", "S15_PROPERTY", "COLLECTED_PROPERTY", "DESELECTED_PROPERTY"]


def _state(config) -> dict:
    st = config.stash.get(STATE_KEY, None)
    if st is None:
        st = {"collected": None, "deselected": 0, "items": {}}
        config.stash[STATE_KEY] = st
    return st


def s15_numbers(item) -> Tuple[int, ...]:
    """Sorted section 15 numbers of every s15 marker on ``item`` (function, class or module level);
    raises pytest.UsageError on a malformed marker."""
    found: List[int] = []
    for mark in item.iter_markers(name=S15_MARKER):
        if mark.kwargs or not mark.args:
            raise pytest.UsageError(f"{item.nodeid}: write @pytest.mark.s15(n) with one or more integers n "
                                    f"in 1..21 and no keyword arguments")
        for n in mark.args:
            if type(n) is not int or n not in S15_NUMBERS:
                raise pytest.UsageError(f"{item.nodeid}: s15 marker argument {n!r} is not an integer in 1..21")
            if n not in found:
                found.append(n)
    return tuple(sorted(found))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items) -> None:
    """Runs before pytest's own deselection (-k, -m, --deselect), so ``collected`` counts every item."""
    st = _state(config)
    st["collected"] = len(items)
    record: Dict[str, Tuple[int, ...]] = st["items"]
    for item in items:
        numbers = s15_numbers(item)
        record[item.nodeid] = numbers
        for n in numbers:
            item.user_properties.append((S15_PROPERTY, n))


def pytest_deselected(items) -> None:
    if items:
        _state(items[0].config)["deselected"] += len(items)


@pytest.fixture(scope="session", autouse=True)
def gate_collection_record(request, record_testsuite_property):
    """Writes the collection record into the testsuite properties (a no-op without --junitxml)."""
    st = _state(request.config)
    record_testsuite_property(COLLECTED_PROPERTY, -1 if st["collected"] is None else st["collected"])
    record_testsuite_property(DESELECTED_PROPERTY, st["deselected"])
    yield
