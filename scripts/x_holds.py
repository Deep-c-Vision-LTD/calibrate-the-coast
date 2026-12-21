"""Holds of the G0-X checks (rule version 4.0 section 0.2; author decisions Q1, R2, R3 and S1 (5) of 8 Dec 2026),
shared by scripts/x_g0x.py and scripts/x_download.py.

Rule section 0.2 [A2]: "Where this rule says "stop" or "stop and ask the author", the analysis halts at
that point." A received scene holds the G0-X scene checks of its split when

  - its latest line in <root>/g0x_scene_results.jsonl has stop = true (``stopped_in_order``: item 6 /
    contingent C-X1, or the item 7 stop for a bathymetry CRS that cannot be decided), or
  - its latest detailed record in the default G0-X log of its split ("g0x" / "scenes" / ID) has no
    result line (line None; ``unlined_in_order``): the C-X1 stop of a VV or VH header that cannot be
    parsed, items 3 to 5 that cannot be decided, a received scene without a scene folder, or a scene
    whose rasters lie in both extraction layouts (author decision R2 (1)).

``held_in_order`` is their union. The hold is read from the default G0-X log of the split
(``default_log``: logs/x_day1_checks.json for validation, logs/x_phase2_checks.json for public, the
logs of rule section 12), never from another path (author decision R2 (2)); scripts/x_g0x.py writes
every record there. While a received validation scene holds a stop, phase 2 waits (author decision R3
(v), rule section 1: "phase 2 (T) starts only after that"): the downloader streams no public scene and
the G0-X tool checks no public scene and reads no public label file (``validation_held``).

Phase 2 also waits while the validation labels record ("g0x" / "labels" / "validation" of the default
validation G0-X log) holds a stopping result (author decision S1 (5) of 8 Dec 2026): item 10, the item-12
join, item 13 (the coordinate check), or the s_VH mismatch of item 8 that scripts/x_g0x.py run_labels records
(DEC11 decision 7, 10 Dec 2026). ``validation_labels_stops`` reads them (consequences STOP_CONSEQUENCES;
the log-only results of items 11, 12 and 14 never hold), and ``phase_two_hold`` is the one check both
tools make before phase 2: a held validation scene first, then the labels stop. A g0x section, labels
records or a labels record that is not a JSON object, results that are not a list or a result that is not a
JSON object is a HoldLogError, a refusal in both tools, never "no stop"; a record without a results key, or a
result without a stopping consequence, holds no stop.

Standard library only, so the downloader imports it without the sarscreen package and without an
import cycle (scripts/x_g0x.py imports scripts/x_download.py, never the reverse).

Test rail: ``DEFAULT_LOG_ROOT`` is read at call time; tests/conftest.py replaces it with a fresh temporary
folder for every test, and while a test runs (``PYTEST_CURRENT_TEST`` set) ``guard_log`` refuses every
G0-X log path under <project>/logs before any file-system call (string comparison only), so the test
suite never reads or writes the real logs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Callable, List, Mapping, Optional, Sequence

PROJECT = Path(__file__).resolve().parents[1]
REAL_LOG_DIR = PROJECT / "logs"  # never replaced: the folder the test rail protects
DEFAULT_LOG_ROOT: Path = PROJECT  # tests/conftest.py replaces it with a temporary folder for every test
# The G0-X logs of rule section 12 by split (equal to rule_v3.G0X_LOG through D = validation and T = public;
# tests/test_xg0x.py checks the equality, so the downloader needs no scientific package to name them).
G0X_LOG_REL = MappingProxyType({"validation": "logs/x_day1_checks.json", "public": "logs/x_phase2_checks.json"})
VALIDATION, PUBLIC = "validation", "public"
LOG_KEY = "g0x"
TEST_ENV = "PYTEST_CURRENT_TEST"
# The consequences that halt the analysis (rule section 0.2), a copy of sarscreen.xg0x.STOP_CONSEQUENCES
# (tests/test_xg0x.py checks the equality, so the downloader needs no scientific package to read them).
STOP_CONSEQUENCES = ("stop", "C-X1")


class RealLogRefused(PermissionError):
    """A G0-X log under <project>/logs was asked for while a test runs; refused before any file-system call."""


class HoldLogError(ValueError):
    """The G0-X log is not in the expected form (message safe to print)."""


def _norm(path) -> str:
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return os.path.normpath(os.path.abspath(os.path.expanduser(p))).casefold()


def guard_log(path, what: str = "G0-X log") -> Path:
    """Path(path), or RealLogRefused while a test runs and the path lies in <project>/logs (string-only,
    case-insensitive like the default macOS volume; never touches the file system)."""
    if TEST_ENV in os.environ:
        a, r = _norm(path), _norm(REAL_LOG_DIR)
        if a == r or a.startswith(r + os.sep):
            raise RealLogRefused(f"{what} lies in the project's logs folder, which no test may read or write")
    return Path(os.fspath(path))


def default_log(split: str) -> Path:
    """The G0-X log of the split (rule section 12), under DEFAULT_LOG_ROOT read at call time."""
    if split not in G0X_LOG_REL:
        raise HoldLogError(f"unknown split {split!r}")
    return Path(DEFAULT_LOG_ROOT) / G0X_LOG_REL[split]


def read_g0x_log(path) -> dict:
    """The JSON object of a G0-X log ({} if the file does not exist); guard_log first. A file that is not valid
    JSON, or not a JSON object, raises HoldLogError (a refusal in both tools, never "no hold": the holds are read
    from this log; review M3 of round 3)."""
    p = guard_log(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HoldLogError(f"{p.name} is not valid JSON") from None
    if not isinstance(data, dict):
        raise HoldLogError(f"{p.name} is not a JSON object")
    return data


def received_in_order(states: Mapping[str, object], order: Sequence[str]) -> List[str]:
    """Scenes with an accepted (received) downloader log line, in split order."""
    return [s for s in order if s in states and getattr(states[s], "accepted", None) is not None]


def stopped_in_order(states: Mapping[str, object], scenes: Sequence[str]) -> List[str]:
    """The scenes given whose latest G0-X result line has stop = true, in the order given."""
    out = []
    for s in scenes:
        line = getattr(states.get(s), "g0x", None) if s in states else None
        if isinstance(line, Mapping) and line.get("stop") is True:
            out.append(s)
    return out


def unlined_in_order(log_path, split: str, scenes: Sequence[str], *,
                     read: Optional[Callable[[Path], dict]] = None) -> List[str]:
    """The scenes given whose latest detailed record in the G0-X log ("g0x" / "scenes" / ID, same split) has
    no result line (line None), in the order given. read: the log reader (default read_g0x_log)."""
    data = (read or read_g0x_log)(Path(os.fspath(log_path)))
    recs = (data.get(LOG_KEY, {}) or {}).get("scenes", {}) or {}
    return [s for s in scenes if isinstance(recs.get(s), Mapping) and recs[s].get("split") == split
            and recs[s].get("line") is None]


def held_in_order(states: Mapping[str, object], scenes: Sequence[str], log_path, split: str, *,
                  read: Optional[Callable[[Path], dict]] = None) -> List[str]:
    """The scenes given that hold the run (stopped or unlined), in the order given."""
    held = set(stopped_in_order(states, scenes)) | set(unlined_in_order(log_path, split, scenes, read=read))
    return [s for s in scenes if s in held]


def held_text(split: str, held: Sequence[str]) -> str:
    """The message of a held stop (for a scene without a folder, the note of its record names the remedy)."""
    return (f"STOP: {len(held)} received {split} scene(s) whose latest G0-X check stopped or was not decided hold the "
            f"run (rule section 0.2): {', '.join(held)}; ask the author, and once the stop is resolved check each "
            f"again with --scenes")


def validation_held(states: Mapping[str, object], validation_order: Sequence[str], *,
                    read: Optional[Callable[[Path], dict]] = None) -> List[str]:
    """The received validation scenes that hold a G0-X stop, read from the default validation G0-X log
    (author decision R3 (v): while one does, phase 2 waits)."""
    return held_in_order(states, received_in_order(states, validation_order), default_log(VALIDATION), VALIDATION,
                         read=read)


def validation_held_text(held: Sequence[str], what: str) -> str:
    return (f"STOP: {len(held)} received validation scene(s) hold a G0-X stop (rule section 0.2): {', '.join(held)}; "
            f"phase 2 starts only after phase 1 (rule section 1), so {what} waits until the author has resolved the "
            f"stop and each held scene is checked again with x_g0x.py scenes --split validation --scenes ID; stop "
            f"and ask the author (author decision R3, 8 Dec 2026)")


def validation_labels_stops(*, read: Optional[Callable[[Path], dict]] = None) -> List[dict]:
    """The stopping results of the validation labels record ("g0x" / "labels" / "validation" of the default
    validation G0-X log; author decision S1 (5) of 8 Dec 2026), as [{"item", "check", "reason"}] in record order:
    every result whose consequence is in STOP_CONSEQUENCES (item 10, the item-12 join, item 13, the s_VH mismatch
    of item 8). [] when the log, its g0x section or the record does not exist. HoldLogError when the g0x section,
    its labels or the record is not an object, the results are not a list, or a result is not an object (a
    refusal, never "no stop"). read: the log reader (default read_g0x_log)."""
    path = default_log(VALIDATION)
    data = (read or read_g0x_log)(path)
    sec = data.get(LOG_KEY)
    if sec is None:
        return []
    where = f"the G0-X labels record of the validation split in {path.name}"
    if not isinstance(sec, Mapping):
        raise HoldLogError(f"the {LOG_KEY} section of {path.name} is not a JSON object")
    labels = sec.get("labels")
    if labels is None:
        return []
    if not isinstance(labels, Mapping):
        raise HoldLogError(f"the labels records in {path.name} are not a JSON object")
    rec = labels.get(VALIDATION)
    if rec is None:
        return []
    if not isinstance(rec, Mapping):
        raise HoldLogError(f"{where} is not a JSON object")
    results = rec.get("results", [])
    if not isinstance(results, list):
        raise HoldLogError(f"{where} has results that are not a list")
    out = []
    for r in results:
        if not isinstance(r, Mapping):
            raise HoldLogError(f"{where} has a result that is not a JSON object")
        if r.get("consequence") in STOP_CONSEQUENCES:
            details = r.get("details") if isinstance(r.get("details"), Mapping) else {}
            reason = details.get("reason", details.get("error", ""))
            out.append({"item": r.get("item"), "check": r.get("check") or "",
                        "reason": reason if isinstance(reason, str) else ""})
    return out


def validation_labels_stop_text(stops: Sequence[Mapping[str, object]], what: str) -> str:
    """The message of a stopping validation labels record (items named, no value of the label file)."""
    names = "; ".join(f"item {s.get('item')}" + (f" ({s.get('check')})" if s.get("check") else "") for s in stops)
    return (f"STOP: the G0-X labels record of the validation split stops ({names}) (rule section 0.2); phase 2 "
            f"starts only after phase 1 (rule section 1), so {what} waits until the author has resolved the stop "
            f"(while the record stops, a validation labels run exits 4 too: a stopping labels record has no plain "
            f"re-run); stop and ask the author (S1 (5), 8 Dec 2026)")


def phase_two_hold(states: Mapping[str, object], validation_order: Sequence[str], what: str, *,
                   read: Optional[Callable[[Path], dict]] = None) -> Optional[str]:
    """The stop that holds phase 2, or None: received validation scenes that hold a G0-X stop
    (``validation_held``, author decision R3 (v)) are reported first, then a stopping validation labels record
    (``validation_labels_stops``, author decision S1 (5)). Both tools call it before phase 2 (the downloader's
    --set T, the G0-X public scenes and labels runs), so they cannot drift. Raises HoldLogError or
    RealLogRefused when the log cannot be read."""
    held = validation_held(states, validation_order, read=read)
    if held:
        return validation_held_text(held, what)
    stops = validation_labels_stops(read=read)
    if stops:
        return validation_labels_stop_text(stops, what)
    return None
