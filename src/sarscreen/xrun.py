"""Run helpers of the phase-1 driver (code round R1 of xview3_dev/PHASE1_PLAN.md, section 3 P1-03).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 1, 12, 14 and 15) and the author answers of 8 Dec 2026:

* A12, rule section 15 Software: every phase-1 tool refuses to run unless the installed packages equal the
  pins of ``rule_v3.SOFTWARE`` (read with importlib.metadata; for opencv the wheel build number after the
  pinned three components is not part of the pin); the macOS build is logged and compared with the timing
  machine of section 8.9 (a difference is logged, never a refusal in phase 1).
* A11, rule section 1 Acquisition: a step starts only if the free disk minus the bytes it plans to write is
  at least 63 GiB (``start_guard``), and no write may take the free disk below 60 GiB (``pre_write_check``).
  Either failure is a pause (``DiskPause``, exit 3 with a disk_pause record), never a stop.
* A7: every cache is written once (temporary name in the same folder, fsync, os.replace only when the target
  does not exist) and records its provenance (the SHA-256 of the gate report and of each producing module
  file: ``CACHE_PRODUCERS``, sarscreen.xp1cache with its package imports and the decode chain; this module,
  the driver and sarscreen.xphase1 only write or read caches and are not producers). A cache is replaced
  only by the supersede protocol: an explicit supersede flag, the old file moved to the user's Trash under a
  unique name, and a supersede record with the reason and the fix reference.
* A6: the phase-1 records go to the "phase1" section of the validation G0-X log (logs/x_day1_checks.json,
  rule section 12), through ``x_holds.default_log`` and ``x_g0x.update_log``; the "g0x" section is never
  touched. Every record carries a "kind" from ``RECORD_KINDS``. A record key is written once; a re-run
  needs a logged reason and a logged implementation fix (a different gate report), and a changed verdict
  on a re-run is a stop record, never an overwrite. A stop record is an open driver hold (``open_holds``)
  until a later release record names it (P1-03 "no open hold", exit checklist item 4).
* Exit codes are those of scripts/x_g0x.py and scripts/x_download.py: 0 done, 2 refused (no record),
  3 disk pause or internal error (told apart by the record kind), 4 stop for the author.

Rail 8 of the round: no record, message or exception text carries a link or an absolute path
(``check_record``, ``scrub_text``). Test rail (rule section 15 test (19) and critique M2 of the plan): while
``PYTEST_CURRENT_TEST`` is set, every writer and reader here refuses a path in the project folder or in the
user's Trash by string comparison, before any file-system call (``guard_path``); tests/conftest.py points
every default output folder below to a fresh temporary folder for each test. The real data root and the
author's list folder are refused in every case (``xroot.refuse_real``).

This module imports from the package only (the script-side log helpers x_holds and x_g0x are imported when a
phase-1 log is used), so it imports in an isolated interpreter from src alone.

Code round R4a of the phase-2 plan (xview3_dev/PHASE2_PLAN.md P2-04; DEC22 of 15 Dec 2026; INTERFACES.md
sections 20.3, 20.5 and 20.11): the four phase-2 roots join DEFAULT_ROOTS (their accessors are in sarscreen.xp2run), the
phase-2 record kinds are appended to RECORD_KINDS (P2_RECORD_KINDS, at the end of the module), and Phase1Log takes
its section, wording, summary suffix, Trash prefix and stamped fields from class attributes so that
sarscreen.xp2run.Phase2Log writes the "phase2" section of the T log with the same rules; phase 1 is unchanged.
Code round R5 (P2-06) appends the record kinds of the three learned steps (R5_RECORD_KINDS), R6a (P2-08) those of the
label store and of the calibration runner (R6A_RECORD_KINDS), R6b (P2-09) those of Table I (R6B_RECORD_KINDS), R7
(P2-10) those of the timing (R7_RECORD_KINDS), R8a (P2-12) those of the secondary and exploratory analyses
(R8A_RECORD_KINDS) and R8b (P2-12) those of the report and the final checks (R8B_RECORD_KINDS).
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import rule_v3, rule_v4, xroot, xview3

# ------------------------------------------------------------------ constants

REAL_PROJECT: Path = Path(__file__).resolve().parents[2]  # never replaced: the folder the test rail protects
PROJECT: Path = REAL_PROJECT
REAL_TRASH: Path = Path.home() / ".Trash"  # never replaced
TEST_ENV = "PYTEST_CURRENT_TEST"
RULE_VERSION = rule_v4.RULE_VERSION

GiB = 1 << 30
FLOOR_GIB = rule_v3.MIN_FREE_GIB  # s1 Acquisition: at least 60 GiB free at all times
START_GUARD_GIB = 63  # A11: a step starts only with free minus planned of at least 63 GiB
FLOOR_BYTES = FLOOR_GIB * GiB
START_GUARD_BYTES = START_GUARD_GIB * GiB

# Project-relative output folders (the same names as scripts/x_cachelist.py; tests check the equality).
CACHE_ROOT_REL = "cache/xview3"
QUICKLOOK_ROOT_REL = "cache/xview3_quicklooks"
CROP_ROOT_REL = "cache/xview3_crops"
DETECTOR_CACHE_ROOT_REL = "cache/xview3_detector"
WEIGHTS_ROOT_REL = "weights"
ULTRALYTICS_RUNS_REL = "cache/ultralytics_runs"
ULTRALYTICS_CONFIG_REL = "cache/ultralytics_config"
# Code round R2b (answer B6, INTERFACES section 18): the scratch folder of S-CLS, which holds the temporary uint8
# core file of the pre-declared switch and the per-epoch resume checkpoints of B14. Nothing in it is a cache: it
# is never verified or listed in scripts/x_cachelist.py, and its files go to the Trash with a record.
SCLS_TMP_ROOT_REL = "cache/xview3_scls_tmp"
# Code round R4a of the phase-2 plan (P2-04; INTERFACES.md section 20.3): the phase-2 roots, with the same
# names as scripts/x_tcachelist.py, their one owner (tests check the equality). Their accessors, with the generation
# roots of a re-run, are those of sarscreen.xp2run; only the attributes live here, so tests/conftest.py redirects them.
T_CACHE_ROOT_REL = "cache/xview3_t"  # the T label-free caches (generation 0)
DCELLS_ROOT_REL = "cache/xview3_dcells"  # the D fine-cell caches, 400 and 160 px (generation 0)
TLABEL_ROOT_REL = "cache/xview3_tlabels"  # the T label caches (code round R6a, sarscreen.xp2labels)
RESULTS_ROOT_REL = "results/xview3"  # the outcome results (from code round R6a on)

# Defaults read at call time by the accessors below; tests/conftest.py replaces each with a temporary folder.
DEFAULT_CACHE_ROOT: Path = PROJECT.joinpath(*CACHE_ROOT_REL.split("/"))
DEFAULT_QUICKLOOK_ROOT: Path = PROJECT.joinpath(*QUICKLOOK_ROOT_REL.split("/"))
DEFAULT_CROP_ROOT: Path = PROJECT.joinpath(*CROP_ROOT_REL.split("/"))
DEFAULT_DETECTOR_CACHE_ROOT: Path = PROJECT.joinpath(*DETECTOR_CACHE_ROOT_REL.split("/"))
DEFAULT_WEIGHTS_ROOT: Path = PROJECT.joinpath(*WEIGHTS_ROOT_REL.split("/"))
DEFAULT_ULTRALYTICS_RUNS: Path = PROJECT.joinpath(*ULTRALYTICS_RUNS_REL.split("/"))
DEFAULT_ULTRALYTICS_CONFIG: Path = PROJECT.joinpath(*ULTRALYTICS_CONFIG_REL.split("/"))
DEFAULT_SCLS_TMP_ROOT: Path = PROJECT.joinpath(*SCLS_TMP_ROOT_REL.split("/"))
DEFAULT_T_CACHE_ROOT: Path = PROJECT.joinpath(*T_CACHE_ROOT_REL.split("/"))
DEFAULT_DCELLS_ROOT: Path = PROJECT.joinpath(*DCELLS_ROOT_REL.split("/"))
DEFAULT_TLABEL_ROOT: Path = PROJECT.joinpath(*TLABEL_ROOT_REL.split("/"))
DEFAULT_RESULTS_ROOT: Path = PROJECT.joinpath(*RESULTS_ROOT_REL.split("/"))
DEFAULT_TRASH: Path = REAL_TRASH
#: module attribute -> project-relative folder (tests/conftest.py iterates this mapping)
DEFAULT_ROOTS: Mapping[str, str] = MappingProxyType({
    "DEFAULT_CACHE_ROOT": CACHE_ROOT_REL,
    "DEFAULT_QUICKLOOK_ROOT": QUICKLOOK_ROOT_REL,
    "DEFAULT_CROP_ROOT": CROP_ROOT_REL,
    "DEFAULT_DETECTOR_CACHE_ROOT": DETECTOR_CACHE_ROOT_REL,
    "DEFAULT_WEIGHTS_ROOT": WEIGHTS_ROOT_REL,
    "DEFAULT_ULTRALYTICS_RUNS": ULTRALYTICS_RUNS_REL,
    "DEFAULT_ULTRALYTICS_CONFIG": ULTRALYTICS_CONFIG_REL,
    "DEFAULT_SCLS_TMP_ROOT": SCLS_TMP_ROOT_REL,
    "DEFAULT_T_CACHE_ROOT": T_CACHE_ROOT_REL,
    "DEFAULT_DCELLS_ROOT": DCELLS_ROOT_REL,
    "DEFAULT_TLABEL_ROOT": TLABEL_ROOT_REL,
    "DEFAULT_RESULTS_ROOT": RESULTS_ROOT_REL,
})
#: free-disk reader used when none is passed (None: shutil.disk_usage on the nearest existing ancestor)
FREE_DISK_READER: Optional[Callable[[Path], int]] = None

EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP = 0, 2, 3, 4  # scripts/x_g0x.py and scripts/x_download.py
EXIT_INTERNAL = EXIT_PAUSE  # x_g0x.EXIT_INTERNAL: the record kind tells a pause from an internal error
EXIT_DISK = EXIT_PAUSE  # x_download.EXIT_DISK
EXIT_CODES = (EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP)

#: record kinds of the phase-1 section (xview3_dev/PHASE1_PLAN.md section 3 and INTERFACES section 16)
R1_RECORD_KINDS: Tuple[str, ...] = (
    "preconditions", "c1", "d_sets", "pass_a_scene", "item7_completion", "member_log", "strip_check", "c2x",
    "pass_b_scene", "item8_completion", "item15", "g1", "verification", "supersede", "stale_reason", "release",
    "disk_pause", "internal_error", "stop",
)
#: record kinds of code round R2a (INTERFACES section 17): the MPS lock holdings of sarscreen.xnet, and the kinds
#: of the crop and detector steps (the record names of the frozen cache list, the prepare step, one record per
#: training epoch with the free disk and swap, and the infrastructure restart of answer B14)
R2A_RECORD_KINDS: Tuple[str, ...] = (
    "mps_lock", "crops", "detector_prepare", "detector_dry_run", "detector_training", "detector_epoch",
    "infra_restart", "g2", "c_f1", "c10",
)
#: record kinds of code round R2b (INTERFACES section 18): the C11 decision, the three S-CLS model records and the
#: D2 score record (the record names of the frozen cache list), one record per S-CLS epoch with the free disk and
#: swap (A11), the B6 core-store choice, and the move of a temporary S-CLS file (core file, resume checkpoint) to
#: the Trash
R2B_RECORD_KINDS: Tuple[str, ...] = (
    "c11", "scls_800", "scls_400", "scls_half", "scls_d2_scores", "scls_epoch", "scls_core_store", "scls_cleanup",
)
#: record kind of code round R2c (INTERFACES section 18.13): the report of a failed G2 under B12 and B16
#: (phase1.g2_failed, written by x_detector.py report-g2-failed)
R2C_RECORD_KINDS: Tuple[str, ...] = ("g2_failed",)
RECORD_KINDS: Tuple[str, ...] = R1_RECORD_KINDS + R2A_RECORD_KINDS + R2B_RECORD_KINDS + R2C_RECORD_KINDS
_EXIT_OF_KIND = MappingProxyType({"disk_pause": EXIT_PAUSE, "internal_error": EXIT_INTERNAL, "stop": EXIT_STOP})

PHASE1_SECTION = "phase1"  # the section of the validation G0-X log that holds the phase-1 records
#: never a record key of the phase1 section ("g0x" would only confuse a reader: it is the other section)
RESERVED_KEYS = ("rule_version", "updated_utc", "events", "reruns", "g0x", "stale_reasons")
SUMMARY_SUFFIX = "_phase1_summary.txt"
TRASH_PREFIX = "x_phase1_superseded_"  # the name prefix of a file the supersede protocol moves to the Trash
_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")

SW_VERS = "/usr/bin/sw_vers"
OPENCV_DISTRIBUTIONS = ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                        "opencv-contrib-python-headless")
#: pin name of rule_v3.SOFTWARE -> distributions that provide it (exactly one must be installed)
PIN_DISTRIBUTIONS: Mapping[str, Tuple[str, ...]] = MappingProxyType(
    {k: (OPENCV_DISTRIBUTIONS if k == "opencv" else (k,)) for k in rule_v3.SOFTWARE})

_MODULE_RE = re.compile(r"^(?:src/sarscreen|scripts)/[A-Za-z_][A-Za-z0-9_]*\.py$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")

# Producing files of each R1 scene cache (A7): sarscreen.xp1cache (the computations of pass A and pass B, the
# builders, the readers and the .npz byte format) with its package imports, transitively, and the decode
# chain of xview3. The driver scripts/x_phase1.py, sarscreen.xphase1 (C2-X, G1, item 15, quicklooks,
# verifier), this module (records, disk guard, atomic writer, provenance) and sarscreen.xcalibrate are not
# producers: they read, decide, write or log, so a later round may change them without making a cache
# stale. xroot.py is left out: the gate decides access, not content (its report SHA-256 is recorded
# separately). tests/test_xrun.py checks the list against the package imports of xp1cache and xview3.
_BUILD = ("src/sarscreen/xp1cache.py",)
_BUILD_IMPORTS = ("src/sarscreen/calibrate.py", "src/sarscreen/cfar.py", "src/sarscreen/evaluate.py",
                  "src/sarscreen/xcfar.py", "src/sarscreen/xg0x.py", "src/sarscreen/xlabels.py",
                  "src/sarscreen/xmask.py")
_DECODE = ("src/sarscreen/geo.py", "src/sarscreen/geotiff.py", "src/sarscreen/rule.py", "src/sarscreen/rule_v3.py",
           "src/sarscreen/rule_v4.py", "src/sarscreen/seamask.py", "src/sarscreen/xtypes.py",
           "src/sarscreen/xview3.py")
#: the producing files of every R1 scene cache, sorted
PRODUCERS: Tuple[str, ...] = tuple(sorted(set(_BUILD) | set(_BUILD_IMPORTS) | set(_DECODE)))
#: R1 scene cache kind -> sorted project-relative producing files (order = scripts/x_cachelist.SCENE_KINDS);
#: every kind has the same list, because xp1cache builds them all
CACHE_PRODUCERS: Mapping[str, Tuple[str, ...]] = MappingProxyType(
    {k: PRODUCERS for k in ("geometry", "validity", "landmask", "official", "groups", "cfar_cells", "bmax",
                            "labels")})
# A7 extended to the learning caches of round R2a (fixer round 1): the crop store is computed by
# scripts/x_crops.py and sarscreen.xdetect (network windows, crop labels, PNG writer, crop plan; it imports only
# evaluate and rule_v3) from the R1 caches, so the R1 producers are its producers too; the detector weights and
# the cached G2 detections are produced through scripts/x_detector.py and sarscreen.xnet (training engine, guard,
# inference). verify --stage learning and the detector steps refuse a changed producing module without a
# logged reason (x_phase1.py stale-reason with these kinds).
CROP_PRODUCERS: Tuple[str, ...] = tuple(sorted(set(PRODUCERS) | {"scripts/x_crops.py", "src/sarscreen/xdetect.py"}))
WEIGHTS_PRODUCERS: Tuple[str, ...] = ("scripts/x_detector.py", "src/sarscreen/xnet.py")
# A7 for the S-CLS caches of round R2b (the three weight files with their AUC logs, the D2 scores and the B6 store
# records): computed by scripts/x_scls.py and sarscreen.xnet (training, selection, scoring) from cores of
# sarscreen.xdetect.network_window on scenes decoded as in pass A, with units and labels from the R1 caches; so the
# R1 producers are producers too, and so is scripts/x_crops.py, whose _require_r1, _scene_inputs and _decode the
# driver calls for the units and the decoded planes (fixer round 1 of R2b).
SCLS_PRODUCERS: Tuple[str, ...] = tuple(sorted(set(PRODUCERS) | {"scripts/x_crops.py", "scripts/x_scls.py",
                                                                   "src/sarscreen/xdetect.py",
                                                                   "src/sarscreen/xnet.py"}))
#: learning cache kind -> producing files (crop_store: the crops record; detector_weights: the training record;
#: g2_detections: the cached detections of the g2 record; round R2b: scls_core_store: the B6 store record of a
#: temporary core file; scls_weights: the records scls_800, scls_400 and scls_half; scls_half: the D2 score caches
#: and their record)
LEARNING_PRODUCERS: Mapping[str, Tuple[str, ...]] = MappingProxyType(
    {"crop_store": CROP_PRODUCERS, "detector_weights": WEIGHTS_PRODUCERS, "g2_detections": WEIGHTS_PRODUCERS,
     "scls_core_store": SCLS_PRODUCERS, "scls_weights": SCLS_PRODUCERS, "scls_half": SCLS_PRODUCERS})
LEARNING_KINDS: Tuple[str, ...] = tuple(LEARNING_PRODUCERS)


# ------------------------------------------------------------------ exceptions


class ProjectPathRefused(PermissionError):
    """While a test runs, a path in the project folder or the user's Trash; refused before any file-system call."""


class RunRefused(Exception):
    """The run is refused before it does anything (exit 2, no record). The message is safe to print."""


class PinMismatch(RunRefused):
    """An installed package differs from its pin in rule section 15 Software (A12)."""


class WriteOnceRefused(RunRefused):
    """A write-once file or record key exists already (or a re-run lacks its logged reason and fix)."""


class RunStop(Exception):
    """A stop for the author (exit 4). guarded_run appends a stop record unless ``record_written``."""

    def __init__(self, message: str, *, record_fields: Optional[Mapping[str, object]] = None,
                 record_written: bool = False) -> None:
        super().__init__(message)
        self.record_fields = dict(record_fields or {})
        self.record_written = bool(record_written)


class ChangedOnRerun(RunStop):
    """A re-run of a write-once record changed a verdict field; the stop record is already in the log and the
    original record is kept."""

    def __init__(self, message: str, *, fields: Sequence[str]) -> None:
        super().__init__(message, record_written=True)
        self.fields = list(fields)


class DiskPause(Exception):
    """A11: the free disk does not allow the step (exit 3 with a disk_pause record). Never a stop: the run
    resumes once space is freed."""

    def __init__(self, *, guard: str, step: str, free: int, planned: int, required: int) -> None:
        self.guard, self.step = str(guard), str(step)
        self.free, self.planned, self.required = int(free), int(planned), int(required)
        super().__init__(
            f"disk {self.guard} check before step {self.step}: {self.free / GiB:.2f} GiB free, "
            f"{self.planned / GiB:.2f} GiB planned, at least {self.required / GiB:.0f} GiB must stay free "
            f"after the write; pausing (free space, empty the Trash, then resume; not a deviation)")

    def numbers(self) -> dict:
        return disk_numbers(self.free, self.planned, self.required)

    def record(self) -> dict:
        return make_record("disk_pause", guard=self.guard, step=self.step, **self.numbers())


# ------------------------------------------------------------------ JSON form and the rail-8 text checks


def jsonable(x):
    """Plain JSON types, as xg0x.jsonable (numpy scalars and arrays, tuples, Paths as their name only,
    mappings; non-finite floats as "inf", "-inf" and "nan"). Kept here so this module does not import xg0x."""
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        seq = sorted(x) if isinstance(x, (set, frozenset)) else x
        return [jsonable(v) for v in seq]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else ("nan" if v != v else ("inf" if v > 0 else "-inf"))
    if isinstance(x, Path):
        return x.name
    if x is None or isinstance(x, str):
        return x
    return str(x)


_LINK_RE = re.compile(r"(?<![A-Za-z0-9+.\-])[A-Za-z][A-Za-z0-9+.\-]*://\S*|(?<![A-Za-z0-9_.\-])www\.\S+",
                      re.IGNORECASE)
# a host name followed by a path (a link without its scheme, for example host.tld/key) and a query string
# with a value (the signature of a signed link)
_HOSTPATH_RE = re.compile(r"(?<![\w/.\-])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}/\S*")
_QUERY_KEY_RE = re.compile(r"\?[A-Za-z0-9_.\-]+=")
_ABS_START = r"(?:^|(?<=[\s\"'(\[{=,;:<]))(?:~[A-Za-z0-9_.\-]*)?/(?=[A-Za-z0-9._\-~])"
_ABS_RE = re.compile(_ABS_START)
_PART = r"[^\s/\"'()\[\]{},;<>]"
_ABS_SUB_RE = re.compile(_ABS_START + rf"(?:{_PART}+/)*({_PART}*)")
_HOME_ANY_RE = re.compile(rf"~[A-Za-z0-9_.\-]*/(?:{_PART}+/)*({_PART}*)")  # "~/..." glued to other text
_LISTS_NAME = xroot.REAL_LISTS_DIR.name  # the author's list folder (signed links): never named in a record
_LISTS_RE = re.compile(rf"(?:{_PART}+/)*{_PART}*{re.escape(_LISTS_NAME)}{_PART}*(?:/{_PART}+)*")
WITHHELD = "<withheld: the text held a link or a path>"
SCRUB_MAX_CHARS = 20000  # longer messages are cut before scrubbing


def _bad_text(s: str) -> Optional[str]:
    """Why ``s`` may not appear in a record or message (a link or an absolute path), or None."""
    if "://" in s or _LINK_RE.search(s) or _HOSTPATH_RE.search(s) or _QUERY_KEY_RE.search(s):
        return "a link"
    home = str(Path.home())
    if home in s or "~/" in s or _ABS_RE.search(s) or _LISTS_NAME in s:
        return "an absolute path"
    return None


def _token_sub(s: str, bad: Callable[[str], object]) -> str:
    """Each whitespace-free token of ``s`` for which ``bad`` holds replaced by "<link>" (linear time)."""
    return re.sub(r"\S+", lambda m: "<link>" if bad(m.group(0)) else m.group(0), s)


def _lists_component(m: "re.Match") -> str:
    last = m.group(0).rsplit("/", 1)[-1]
    return "<list file>" if (not last or _LISTS_NAME in last) else last


def scrub_text(text: str) -> str:
    """``text`` with links (with or without a scheme, query strings with a value) replaced by "<link>" and
    absolute, home-relative or list-folder paths by their last component (exception messages before they
    enter a record or the console summary). The result always passes the record check: what cannot be
    scrubbed is replaced by WITHHELD as a whole."""
    s = _LINK_RE.sub("<link>", str(text)[:SCRUB_MAX_CHARS])
    if "://" in s:  # "://" after anything (a scheme that starts with a digit, glued text)
        s = _token_sub(s, lambda t: "://" in t)
    s = _HOSTPATH_RE.sub("<link>", s)
    if "?" in s:
        s = _token_sub(s, _QUERY_KEY_RE.search)
    s = s.replace(str(Path.home()), "~")
    s = re.sub(r"/{2,}", "/", s)
    if "~" in s:
        s = _HOME_ANY_RE.sub(lambda m: m.group(1), s)
    s = _ABS_SUB_RE.sub(lambda m: m.group(1), s)
    if _LISTS_NAME in s:
        s = _LISTS_RE.sub(_lists_component, s)
    return WITHHELD if _bad_text(s) else s


def _check_value(v, where: str) -> None:
    if isinstance(v, Mapping):
        for k, x in v.items():
            if not isinstance(k, str):
                raise ValueError(f"record key {k!r} at {where} is not a string")
            why = _bad_text(k)
            if why:
                raise ValueError(f"record key at {where} holds {why}")
            _check_value(x, f"{where}.{k}")
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _check_value(x, f"{where}[{i}]")
    elif isinstance(v, str):
        why = _bad_text(v)
        if why:
            raise ValueError(f"record value at {where} holds {why} (records carry IDs, kinds, status and numbers)")
    elif not (v is None or isinstance(v, (bool, int, float))):
        raise ValueError(f"record value at {where} is not a JSON type ({type(v).__name__})")


def check_record(rec) -> dict:
    """``rec`` if it is a JSON object with a known "kind" and no link or absolute path in any key or string
    (rail 8); otherwise ValueError."""
    if not isinstance(rec, Mapping):
        raise ValueError("a record is a JSON object")
    kind = rec.get("kind")
    if kind not in RECORD_KINDS:
        raise ValueError(f"record kind {kind!r} is missing or unknown (RECORD_KINDS)")
    _check_value(rec, kind)
    return rec if isinstance(rec, dict) else dict(rec)


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_record(kind: str, /, **fields) -> dict:
    """{"kind", "utc", "rule_version", **fields} in JSON form, checked by ``check_record``."""
    if kind not in RECORD_KINDS:
        raise ValueError(f"unknown record kind {kind!r}")
    clash = {"kind", "utc", "rule_version"} & set(fields)
    if clash:
        raise ValueError(f"record fields {sorted(clash)} are set by make_record")
    return check_record(jsonable({"kind": kind, "utc": _utc(), "rule_version": RULE_VERSION, **fields}))


def safe_record(kind: str, /, **fields) -> dict:
    """``make_record``, or, when a field cannot enter a record (rail 8: a link or a path in it, or not a JSON
    type), the record without that field and with the sorted names of the withheld fields under
    "withheld_fields" (the end record of a run is never lost to its own message)."""
    try:
        return make_record(kind, **fields)
    except (ValueError, TypeError):
        pass
    keep: Dict[str, object] = {}
    withheld: List[str] = []
    for k, v in fields.items():
        try:
            make_record(kind, **{k: v})
            keep[k] = v
        except (ValueError, TypeError):
            withheld.append(k if _KEY_RE.match(k) and not _bad_text(k) else "<field>")
    keep["withheld_fields"] = sorted(withheld)
    return make_record(kind, **keep)


def open_holds_of(section: Mapping[str, object]) -> List[dict]:
    """The open driver holds of a phase1 section (P1-03 "no open hold", exit checklist item 4): every stop
    record of "events" that no later release record names by its index in "events", in log order, as
    {"index", "step", "reason", "scene", "utc"}."""
    ev = section.get("events") or [] if isinstance(section, Mapping) else []
    released = set()
    for i, e in enumerate(ev):
        if isinstance(e, Mapping) and e.get("kind") == "release":
            j = e.get("stop_index")
            if isinstance(j, int) and not isinstance(j, bool) and 0 <= j < i:
                released.add(j)
    return [{"index": i, "step": e.get("step"), "reason": e.get("reason"), "scene": e.get("scene"),
             "utc": e.get("utc")}
            for i, e in enumerate(ev) if isinstance(e, Mapping) and e.get("kind") == "stop" and i not in released]


def stale_reasons_of(section: Mapping[str, object]) -> Dict[str, List[dict]]:
    """A7's logged reasons for changed producing modules, {module: [entry, ...]} in log order, from the
    stale_reason records of the phase1 "events" (written by x_phase1.py stale-reason, append-only). Each entry
    holds old_sha256, new_sha256, reason, fix, kinds and gate_report_sha256."""
    out: Dict[str, List[dict]] = {}
    ev = section.get("events") or [] if isinstance(section, Mapping) else []
    for e in ev:
        if isinstance(e, Mapping) and e.get("kind") == "stale_reason" and isinstance(e.get("module"), str):
            out.setdefault(e["module"], []).extend(dict(x) for x in e.get("entries") or [] if isinstance(x, Mapping))
    return out


def exit_code_for(kind: str) -> int:
    """Exit code of a run that ends with a record of ``kind``: disk_pause, internal_error and (code round R4a, DEC22
    item 10) interrupted 3, stop 4; any other kind ends no run (ValueError)."""
    if kind not in _EXIT_OF_KIND:
        raise ValueError(f"record kind {kind!r} does not end a run")
    return _EXIT_OF_KIND[kind]


def _where(exc: BaseException) -> List[str]:
    return [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in traceback.extract_tb(exc.__traceback__)][-8:]


def internal_error_record(step: str, exc: BaseException, **extra) -> dict:
    """internal_error record: the step, the exception type, its scrubbed message and the last frames (file
    names only)."""
    return safe_record("internal_error", step=step, error_type=type(exc).__name__,
                       message=scrub_text(str(exc))[:2000], where=_where(exc), **extra)


def stop_record(step: str, reason: str, **fields) -> dict:
    return safe_record("stop", step=step, reason=reason, **fields)


def disk_pause_record(e: DiskPause) -> dict:
    return e.record()


# ------------------------------------------------------------------ roots and the test rail


def is_testing() -> bool:
    return TEST_ENV in os.environ


def guard_path(path, what: str = "path") -> Path:
    """Path(path). Refuses (string-only, before any file-system call) a path under the real data root or the
    list folder (xroot.DataAccessRefused, always) and, while a test runs, a path in the project folder or the
    user's Trash (ProjectPathRefused)."""
    p = xroot.refuse_real(path, what)
    if is_testing():
        for name, root in (("the project folder", REAL_PROJECT), ("the user's Trash", REAL_TRASH)):
            if xroot._touches(path, root):
                raise ProjectPathRefused(f"{what} lies in {name}, which no test may write or read")
    return p


def _root(arg, default) -> Path:
    return Path(os.fspath(arg)) if arg is not None else Path(default)


def cache_root(arg=None) -> Path:
    return _root(arg, DEFAULT_CACHE_ROOT)


def quicklook_root(arg=None) -> Path:
    return _root(arg, DEFAULT_QUICKLOOK_ROOT)


def crop_root(arg=None) -> Path:
    return _root(arg, DEFAULT_CROP_ROOT)


def detector_cache_root(arg=None) -> Path:
    return _root(arg, DEFAULT_DETECTOR_CACHE_ROOT)


def weights_root(arg=None) -> Path:
    return _root(arg, DEFAULT_WEIGHTS_ROOT)


def ultralytics_runs_root(arg=None) -> Path:
    return _root(arg, DEFAULT_ULTRALYTICS_RUNS)


def ultralytics_config_root(arg=None) -> Path:
    return _root(arg, DEFAULT_ULTRALYTICS_CONFIG)


def scls_tmp_root(arg=None) -> Path:
    """The S-CLS scratch folder (temporary core file, resume checkpoints; code round R2b)."""
    return _root(arg, DEFAULT_SCLS_TMP_ROOT)


def trash_dir(arg=None) -> Path:
    return _root(arg, DEFAULT_TRASH)


# ------------------------------------------------------------------ disk guard (A11)


def _check_bytes(n, what: str) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or int(n) < 0:
        raise ValueError(f"{what} must be a non-negative integer number of bytes, got {n!r}")
    return int(n)


def _disk_free(path: Path) -> int:
    p = Path(path)
    while not os.path.lexists(p) and p.parent != p:
        p = p.parent
    return int(shutil.disk_usage(p).free)


def free_bytes(path, *, reader: Optional[Callable[[Path], int]] = None) -> int:
    """Free bytes of the volume that holds ``path`` (guard_path first). ``reader`` (else FREE_DISK_READER,
    else shutil.disk_usage on the nearest existing ancestor) is called with Path(path)."""
    p = guard_path(path, "disk-check path")
    fn = reader if reader is not None else (FREE_DISK_READER if FREE_DISK_READER is not None else _disk_free)
    return _check_bytes(fn(p), "free disk")


def disk_numbers(free: int, planned: int, required: int) -> dict:
    """The numbers of a disk check (bytes and GiB); never a path."""
    return {"free_bytes": int(free), "planned_bytes": int(planned), "required_free_after_bytes": int(required),
            "free_after_bytes": int(free) - int(planned), "free_gib": round(free / GiB, 3),
            "planned_gib": round(planned / GiB, 3), "required_free_after_gib": round(required / GiB, 3)}


def _guard(kind: str, required: int, path, planned_bytes, step: str, reader) -> dict:
    planned = _check_bytes(planned_bytes, "planned bytes")
    free = free_bytes(path, reader=reader)
    if free - planned < required:
        raise DiskPause(guard=kind, step=step, free=free, planned=planned, required=required)
    return {"guard": kind, "step": str(step), **disk_numbers(free, planned, required)}


def start_guard(path, planned_bytes: int, *, step: str, reader: Optional[Callable[[Path], int]] = None) -> dict:
    """A11 start guard: passes iff free - planned >= 63 GiB; returns the numbers for the log, else DiskPause."""
    return _guard("start", START_GUARD_BYTES, path, planned_bytes, step, reader)


def pre_write_check(path, planned_bytes: int, *, step: str,
                    reader: Optional[Callable[[Path], int]] = None) -> dict:
    """A11 pre-write check: passes iff free - planned >= 60 GiB (s1: never below 60 GiB); else DiskPause."""
    return _guard("pre_write", FLOOR_BYTES, path, planned_bytes, step, reader)


# ------------------------------------------------------------------ pins and the machine (A12)


def installed_versions(*, version_of: Optional[Callable[[str], str]] = None) -> Dict[str, Dict[str, str]]:
    """{pin name: {distribution: installed version}} for every distribution of PIN_DISTRIBUTIONS found."""
    vo = version_of if version_of is not None else importlib.metadata.version
    out: Dict[str, Dict[str, str]] = {}
    for pin, dists in PIN_DISTRIBUTIONS.items():
        found = {}
        for d in dists:
            try:
                found[d] = str(vo(d))
            except importlib.metadata.PackageNotFoundError:
                continue
        out[pin] = found
    return out


def _version_matches(pin: str, wanted: str, got: str) -> bool:
    if pin == "opencv":  # opencv wheels append a build number to the pinned three components (4.13.0.92)
        head, _, tail = got.partition(wanted)
        return head == "" and (tail == "" or (tail[:1] == "." and tail[1:].isdigit()))
    return got == wanted


def check_pins(*, version_of: Optional[Callable[[str], str]] = None) -> dict:
    """{"ok": True, "pins", "installed"} if every pin of rule_v3.SOFTWARE is installed exactly once at its
    version; else PinMismatch (A12: every phase-1 tool refuses)."""
    pins = dict(rule_v3.SOFTWARE)
    inst = installed_versions(version_of=version_of)
    problems = []
    for pin, wanted in pins.items():
        found = inst.get(pin, {})
        if not found:
            problems.append(f"{pin} is not installed (pin {wanted})")
        elif len(found) > 1:
            problems.append(f"{pin} is installed by more than one distribution ({', '.join(sorted(found))})")
        else:
            (dist, got), = found.items()
            if not _version_matches(pin, wanted, got):
                problems.append(f"{dist} {got} differs from the pin {wanted}")
    if problems:
        raise PinMismatch("package versions differ from rule section 15 Software: " + "; ".join(problems))
    return {"ok": True, "pins": pins, "installed": inst}


def macos_build(*, run: Optional[Callable] = None) -> dict:
    """{"product_version", "build", "matches_s8_9", "s8_9", "source"} from sw_vers (fallback platform.mac_ver,
    build None). A build that differs from section 8.9 is logged, not refused, in phase 1."""
    runner = run if run is not None else subprocess.run
    pv = build = None
    source = "sw_vers"
    try:
        r = runner([SW_VERS], capture_output=True, text=True, timeout=10, check=False)
        if getattr(r, "returncode", 1) == 0:
            for line in str(r.stdout).splitlines():
                key, _, val = line.partition(":")
                if key.strip() == "ProductVersion":
                    pv = val.strip() or None
                elif key.strip() == "BuildVersion":
                    build = val.strip() or None
    except (OSError, subprocess.SubprocessError, ValueError):
        pv = build = None
    if pv is None or build is None:
        source, pv, build = "platform", (platform.mac_ver()[0] or None), None
    matches = build is not None and rule_v3.TIMING_OS == f"macOS {pv} (build {build})"
    return {"product_version": pv, "build": build, "matches_s8_9": bool(matches), "s8_9": rule_v3.TIMING_OS,
            "source": source}


def run_environment(*, version_of: Optional[Callable[[str], str]] = None, run: Optional[Callable] = None) -> dict:
    """Pins (PinMismatch on a difference), the macOS build, the Python version and the seeds of rule section 15,
    for the preconditions record."""
    return {"pins": check_pins(version_of=version_of), "macos": macos_build(run=run),
            "python": platform.python_version(),
            "seeds": {"draw": rule_v3.SEED_DRAW, "splits": rule_v3.SEED_SPLITS, "crops": rule_v3.SEED_CROPS,
                      "train": rule_v3.SEED_TRAIN, "timing": rule_v3.SEED_TIMING,
                      "bootstrap": rule_v3.SEED_BOOTSTRAP}}


# ------------------------------------------------------------------ write-once atomic writer and caches (A7)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    p = guard_path(path, "file to hash")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(folder: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write_bytes(path, data: bytes, *, what: str = "file", identical_ok: bool = False) -> dict:
    """Write ``data`` once: guard_path, refuse an existing target (any kind, links included) unless
    ``identical_ok`` and it is a regular file with the same SHA-256 (then nothing is written), temporary name
    in the same folder (O_EXCL), fsync, os.replace only if the target still does not exist, fsync of the
    folder. Returns {"sha256", "bytes", "existed"}. A failure leaves neither target nor temporary file."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"{what}: data must be bytes")
    p = guard_path(path, what)
    data = bytes(data)
    sha = sha256_bytes(data)
    if os.path.lexists(p):
        if identical_ok and not os.path.islink(p) and os.path.isfile(p) and sha256_file(p) == sha:
            return {"sha256": sha, "bytes": len(data), "existed": True}
        raise WriteOnceRefused(f"{what} {p.name} exists and is written once (supersede it with a logged reason)")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.path.lexists(p):
            raise WriteOnceRefused(f"{what} {p.name} appeared during the write; nothing replaced")
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(p.parent)
    return {"sha256": sha, "bytes": len(data), "existed": False}


def replace_bytes(path, data: bytes, *, what: str = "file") -> dict:
    """Replace ``path`` by ``data`` (not write-once: resume checkpoints of code round R2b): guard_path, temporary
    name in the same folder (O_EXCL), fsync, os.replace, fsync of the folder. Returns {"sha256", "bytes"}. A
    failure leaves the old file and no temporary file."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"{what}: data must be bytes")
    p = guard_path(path, what)
    data = bytes(data)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(p.parent)
    return {"sha256": sha256_bytes(data), "bytes": len(data)}


def npz_bytes(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> bytes:
    """The deterministic .npz bytes of a cache (sarscreen.xp1cache.npz_bytes: the byte format belongs to the
    producing module, so a change of this module does not make a cache stale)."""
    from . import xp1cache  # imported here: xrun stays importable without the producing modules
    return xp1cache.npz_bytes(arrays, meta)


def _check_rel_name(name: str, what: str) -> str:
    if (not isinstance(name, str) or not name or not name.isascii() or name.startswith("/") or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"{what} must be a project-relative POSIX name, got {name!r}")
    return name


def _check_provenance(prov) -> dict:
    if not isinstance(prov, Mapping) or set(prov) != {"kind", "gate_report_sha256", "modules", "rule_version"}:
        raise ValueError("provenance must be the mapping provenance() returns")
    if not isinstance(prov["gate_report_sha256"], str) or not _SHA_RE.match(prov["gate_report_sha256"]):
        raise ValueError("provenance gate_report_sha256 is not a SHA-256 hex digest")
    mods = prov["modules"]
    if not isinstance(mods, Mapping) or not all(isinstance(k, str) and _MODULE_RE.match(k) and isinstance(v, str)
                                                and _SHA_RE.match(v) for k, v in mods.items()):
        raise ValueError("provenance modules must map producing files to SHA-256 hex digests")
    return jsonable(prov)


def write_cache_npz(path, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object], *,
                    provenance: Mapping[str, object], record_name: str, identical_ok: bool = False) -> dict:
    """Write a write-once cache (atomic_write_bytes of npz_bytes) whose metadata holds ``meta`` and
    "provenance". ``record_name`` is the file's project-relative name (scripts/x_cachelist.py), which the
    path must end with. Returns {"file": record_name, "sha256", "bytes", "existed", "provenance"}."""
    p = guard_path(path, "cache file")
    _check_rel_name(record_name, "record_name")
    if not (p.as_posix() == record_name or p.as_posix().endswith("/" + record_name)):
        raise ValueError(f"cache path {p.name} does not end with its record name {record_name}")
    if not isinstance(meta, Mapping) or "provenance" in meta:
        raise ValueError("meta must be a mapping without a 'provenance' key (it is added here)")
    prov = _check_provenance(provenance)
    data = npz_bytes(arrays, {**dict(meta), "provenance": prov})
    out = atomic_write_bytes(p, data, what="cache file", identical_ok=identical_ok)
    return {"file": record_name, "sha256": out["sha256"], "bytes": out["bytes"], "existed": out["existed"],
            "provenance": prov}


def read_cache_npz(path, expect_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """(arrays, meta) of a cache (guard_path, then xview3.load_cache)."""
    return xview3.load_cache(guard_path(path, "cache file"), expect_shapes)


# ------------------------------------------------------------------ provenance (A7)


def _project(project) -> Path:
    return Path(os.fspath(project)) if project is not None else REAL_PROJECT


def _check_module_name(name: str) -> str:
    if not isinstance(name, str) or not _MODULE_RE.match(name):
        raise ValueError(f"producing file {name!r} must be src/sarscreen/<name>.py or scripts/<name>.py")
    return name


def module_hashes(files: Sequence[str], *, project=None) -> Dict[str, str]:
    """{file: SHA-256} in name order for project-relative code files (src/sarscreen/*.py or scripts/*.py only,
    so no data, cache or log file can be named). Reading code is allowed while tests run."""
    proj = xroot.refuse_real(_project(project), "project")
    out = {}
    for name in sorted({_check_module_name(f) for f in files}):
        p = xroot.refuse_real(proj.joinpath(*name.split("/")), "producing file")
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def stale_modules(recorded: Mapping[str, str], *, project=None) -> List[str]:
    """Recorded producing files whose current SHA-256 differs from the record or that no longer exist."""
    proj = xroot.refuse_real(_project(project), "project")
    out = []
    for name in sorted(recorded):
        _check_module_name(name)
        p = xroot.refuse_real(proj.joinpath(*name.split("/")), "producing file")
        try:
            now = hashlib.sha256(p.read_bytes()).hexdigest()
        except FileNotFoundError:
            now = None
        if now != recorded[name]:
            out.append(name)
    return out


def gate_report_sha256(gate_record: Optional[Mapping[str, object]] = None, *, report=None) -> str:
    """SHA-256 of the gate report: "junit_sha256" of a real read gate's record (xroot.open_gate), else the hash
    of ``report`` (synthetic runs; guard_path first). RunRefused if neither is available."""
    if isinstance(gate_record, Mapping) and gate_record.get("kind") == "real":
        sha = gate_record.get("junit_sha256")
        if not isinstance(sha, str) or not _SHA_RE.match(sha):
            raise RunRefused("the gate record holds no gate report SHA-256 (a read gate of xroot.open_gate is needed)")
        return sha
    if report is None:
        raise RunRefused("no gate report SHA-256: pass a real gate record or the gate report")
    return sha256_file(report)


def provenance(kind: str, *, gate_report_sha256: str, project=None,
               files: Optional[Sequence[str]] = None) -> dict:
    """{"kind", "gate_report_sha256", "modules": module_hashes(files or CACHE_PRODUCERS[kind]), "rule_version"}."""
    if not isinstance(gate_report_sha256, str) or not _SHA_RE.match(gate_report_sha256):
        raise ValueError("gate_report_sha256 must be a SHA-256 hex digest")
    if not isinstance(kind, str) or not _KEY_RE.match(kind):
        raise ValueError(f"cache kind {kind!r} is not a plain name")
    names = CACHE_PRODUCERS[kind] if files is None else tuple(files)
    return {"kind": kind, "gate_report_sha256": gate_report_sha256, "modules": module_hashes(names, project=project),
            "rule_version": RULE_VERSION}


# ------------------------------------------------------------------ the phase-1 log (A6)


def _scripts():
    """The script-side log helpers (x_holds, x_g0x), imported at call time so this module imports from src alone."""
    scripts = str(REAL_PROJECT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import x_g0x  # noqa: E402
    import x_holds  # noqa: E402
    return x_holds, x_g0x


def _check_text(v, what: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{what} must be a non-empty text")
    why = _bad_text(v)
    if why:
        raise ValueError(f"{what} holds {why}")
    return v.strip()


@dataclass(frozen=True)
class Rerun:
    """A logged re-run of a write-once record: why it runs again and the logged implementation fix it rests on
    (for example a DEVIATIONS.md entry)."""

    reason: str
    fix: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", _check_text(self.reason, "re-run reason"))
        object.__setattr__(self, "fix", _check_text(self.fix, "re-run fix reference"))


KeyLike = Union[str, Tuple[str, ...]]


def _key_parts(key: KeyLike, section: str = PHASE1_SECTION) -> Tuple[str, ...]:
    parts = (key,) if isinstance(key, str) else key
    if not isinstance(parts, tuple) or not parts:
        raise ValueError(f"record key must be a name or a non-empty tuple of names, got {key!r}")
    for p in parts:
        if not isinstance(p, str) or not _KEY_RE.match(p):
            raise ValueError(f"record key part {p!r} is not a plain name")
    if parts[0] in RESERVED_KEYS:
        raise ValueError(f"{parts[0]!r} is reserved in the {section} section")
    return parts


def _summary_path(log_path, suffix: str) -> Path:
    p = Path(os.fspath(log_path))
    return p.with_name(p.stem + suffix)


def phase1_summary_path(log_path) -> Path:
    return _summary_path(log_path, SUMMARY_SUFFIX)


class Phase1Log:
    """The "phase1" section of a validation G0-X log (default: x_holds.default_log("validation"), read at call
    time). Every write goes through x_g0x.update_log(path, fn, section="phase1"); "g0x" is never touched.

    Code round R4a of the phase-2 plan (INTERFACES.md section 20.11): the
    section, the default split, the summary suffix, the wording of the messages ("phase-1 log", "phase1 event N")
    and the Trash name prefix of the supersede protocol are the class attributes below, and ``_stamp_fields``
    returns fields that every record written through this log carries under the caller's own fields (the
    caller's value wins). Phase1Log keeps every value, message and record of phase 1 byte for byte (no stamped
    field); sarscreen.xp2run.Phase2Log sets its own for the "phase2" section of the T log."""

    SECTION = PHASE1_SECTION
    LOG_SPLIT = "validation"  # x_holds.VALIDATION: the default log is x_holds.default_log(LOG_SPLIT)
    SUMMARY_SUFFIX = SUMMARY_SUFFIX
    WHAT = "phase-1 log"
    TRASH_PREFIX = TRASH_PREFIX

    def __init__(self, path=None) -> None:
        x_holds, _ = _scripts()
        p = Path(os.fspath(path)) if path is not None else x_holds.default_log(self.LOG_SPLIT)
        self.path = x_holds.guard_log(guard_path(p, self.WHAT), self.WHAT)

    def _stamp_fields(self) -> dict:
        """Fields stamped into every record this log writes, read once per write call before the log is updated
        (none in phase 1)."""
        return {}

    @staticmethod
    def _stamped(stamp: Mapping[str, object], record):
        """``record`` with the stamped fields under its own; a record that is not a mapping is left to the record
        check, which refuses it as before."""
        if not stamp or not isinstance(record, Mapping):
            return record
        return {**stamp, **record}

    def summary_path(self) -> Path:
        """<log stem><SUMMARY_SUFFIX> beside the log."""
        return _summary_path(self.path, self.SUMMARY_SUFFIX)

    def _summary_what(self) -> str:
        w = self.WHAT
        return (w[:-len(" log")] if w.endswith(" log") else w) + " summary"

    # -- reading
    def read(self) -> dict:
        _, x_g0x = _scripts()
        try:
            data = x_g0x.read_log(self.path)
        except x_g0x.Refused as e:
            raise RunRefused(str(e)) from None
        sec = data.get(self.SECTION, {})
        if not isinstance(sec, dict):
            raise RunRefused(f"{self.path.name}: the {self.SECTION} section is not a JSON object")
        return sec

    def get(self, *keys: str):
        node = self.read()
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return None
            node = node[k]
        return node

    # -- writing
    def _update(self, fn) -> dict:
        _, x_g0x = _scripts()
        try:
            return x_g0x.update_log(self.path, fn, section=self.SECTION)
        except x_g0x.Refused as e:
            raise RunRefused(str(e)) from None

    def append_event(self, record: Mapping[str, object]) -> dict:
        """Append a record (supersede, disk_pause, internal_error, stop, member_log, ...) to "events"."""
        rec = check_record(jsonable(self._stamped(self._stamp_fields(), record)))
        self._update(lambda sec: sec.setdefault("events", []).append(rec))
        return rec

    def write_once(self, key: KeyLike, record: Mapping[str, object], *, rerun: Optional[Rerun] = None,
                   verdict_fields: Sequence[str] = ()) -> dict:
        """Write ``record`` under ``key`` (a name or a tuple of names, for example ("pass_a", scene)) once.

        A second write is refused (WriteOnceRefused, log unchanged) unless ``rerun`` gives the logged reason and
        fix and both records carry a gate_report_sha256 that differ (the logged implementation fix changed the
        code, so the gate report is new). On such a re-run the verdict fields are compared in JSON form: equal,
        the old record moves to "reruns" (with reason, fix and time) and the new one takes its place; changed,
        a stop record (reason "changed_on_rerun", previous and new values, the new record) is appended in the
        same update, the old record is kept, and ChangedOnRerun is raised (exit 4).
        Returns {"key", "record", "rerun", "previous"}."""
        parts = _key_parts(key, self.SECTION)
        if not isinstance(record, Mapping):
            raise ValueError("a record is a JSON object")
        stamp = self._stamp_fields()
        rec = check_record(jsonable(self._stamped(stamp, record)))
        if rerun is not None and not isinstance(rerun, Rerun):
            raise TypeError("rerun must be a Rerun")
        fields = tuple(verdict_fields)
        if not all(isinstance(f, str) and f for f in fields):
            raise ValueError("verdict fields are record field names")
        missing = [f for f in fields if f not in rec]
        if missing:
            raise WriteOnceRefused(f"record {'.'.join(parts)} lacks its verdict fields {missing}")
        state: dict = {"previous": None, "changed": None}

        def fn(sec: dict) -> None:
            node = sec
            for p in parts[:-1]:
                node = node.setdefault(p, {})
                if not isinstance(node, dict) or "kind" in node:
                    raise WriteOnceRefused(f"{'.'.join(parts)}: {p} is a record, not a group of records")
            old = node.get(parts[-1])
            name = ".".join(parts)
            if old is None:
                if rerun is not None:
                    raise WriteOnceRefused(f"{name}: nothing to re-run (no earlier record)")
                node[parts[-1]] = rec
                return
            if rerun is None:
                raise WriteOnceRefused(f"{name} is written once; a re-run needs a logged reason and fix")
            if not isinstance(old, dict) or "kind" not in old:
                raise WriteOnceRefused(f"{name} holds a group of records, not a record")
            g_old, g_new = old.get("gate_report_sha256"), rec.get("gate_report_sha256")
            if not (isinstance(g_old, str) and _SHA_RE.match(g_old) and isinstance(g_new, str)
                    and _SHA_RE.match(g_new)):
                raise WriteOnceRefused(f"{name}: a re-run needs the gate report SHA-256 in both records")
            if g_old == g_new:
                raise WriteOnceRefused(f"{name}: the gate report is unchanged since the record, so no logged "
                                       f"implementation fix has run")
            state["previous"] = old
            changed = [f for f in fields if old.get(f) != rec.get(f)]
            if changed:
                state["changed"] = changed
                sec.setdefault("events", []).append(make_record("stop", **self._stamped(stamp, dict(
                    step="rerun", reason="changed_on_rerun", key=list(parts), fields=changed,
                    previous={f: old.get(f) for f in changed}, new={f: rec.get(f) for f in changed},
                    rerun_reason=rerun.reason, fix=rerun.fix, new_record=rec))))
                return
            sec.setdefault("reruns", []).append({"key": list(parts), "reason": rerun.reason, "fix": rerun.fix,
                                                 "utc": _utc(), "previous": old})
            node[parts[-1]] = rec

        self._update(fn)
        if state["changed"]:
            raise ChangedOnRerun(f"{'.'.join(parts)}: a re-run changed {state['changed']}; stop for the author "
                                 f"(the original record is kept)", fields=state["changed"])
        return {"key": list(parts), "record": rec, "rerun": state["previous"] is not None,
                "previous": state["previous"]}

    def open_holds(self) -> List[dict]:
        """``open_holds_of`` of this log's section (phase1 here)."""
        return open_holds_of(self.read())

    def release(self, index: int, *, reason: str, fix: str, **fields) -> dict:
        """Append a release record for the open stop at ``index`` of "events" (the author's logged decision,
        with its reason and fix reference): RunRefused if that event is not an open stop. Returns the record."""
        try:
            rr = Rerun(reason, fix)
        except ValueError as e:
            raise RunRefused(f"a release needs the author's reason and fix reference ({e})") from None
        if not isinstance(index, int) or isinstance(index, bool):
            raise RunRefused(f"a release names the index of a stop record in the {self.SECTION} events")
        state: dict = {}
        stamp = self._stamp_fields()

        def fn(sec: dict) -> None:
            ev = sec.get("events") or []
            if not 0 <= index < len(ev) or not isinstance(ev[index], dict) or ev[index].get("kind") != "stop":
                raise RunRefused(f"{self.SECTION} event {index} is not a stop record")
            if index not in {h["index"] for h in open_holds_of(sec)}:
                raise RunRefused(f"the stop record at {self.SECTION} event {index} is released already")
            e = ev[index]
            rec = make_record("release", **self._stamped(stamp, dict(
                stop_index=index, stop={k: e.get(k) for k in ("step", "reason", "scene", "utc")},
                reason=rr.reason, fix=rr.fix, **fields)))
            sec.setdefault("events", []).append(rec)
            state["rec"] = rec

        self._update(fn)
        return state["rec"]

    def write_summary(self, title: str, lines: Sequence[str]) -> str:
        """Append a console summary to <log stem><SUMMARY_SUFFIX> (_phase1_summary.txt here; after its record;
        rail 8 checked)."""
        body = [str(x) for x in lines]
        for x in body:
            if _bad_text(x):
                raise ValueError(f"summary line holds {_bad_text(x)}")
        text = "\n".join([f"{_check_text(title, 'summary title')} ({_utc()}, rule version {RULE_VERSION})",
                          *body]) + "\n"
        x_holds, _ = _scripts()
        what = self._summary_what()
        p = x_holds.guard_log(guard_path(self.summary_path(), what), what)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        return text


def default_phase1_log() -> Phase1Log:
    return Phase1Log()


# ------------------------------------------------------------------ supersede protocol (A7)


def _safe_label(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(label)).strip("_")
    return s[:80] or "file"


def move_to_trash(path, *, label: str, trash=None, prefix: str = TRASH_PREFIX) -> str:
    """Move a file into the user's Trash (default trash_dir()) under a unique name; never delete. Returns
    "Trash/<name>" (no path). The name starts with ``prefix`` (a plain name; code round R4a: the phase-2 log
    passes "x_phase2_superseded_" through supersede_file)."""
    if not isinstance(prefix, str) or not _PREFIX_RE.match(prefix):
        raise ValueError(f"the Trash name prefix must be a plain name, got {prefix!r}")
    src = guard_path(path, "superseded file")
    t = guard_path(trash_dir(trash), "Trash")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{prefix}{_safe_label(label)}_{stamp}"
    t.mkdir(parents=True, exist_ok=True)
    for i in range(10_000):
        target = t / (f"{base}{src.suffix}" if i == 0 else f"{base}_{i}{src.suffix}")
        if not os.path.lexists(target):
            break
    else:
        raise RunRefused("no unique name left in the Trash")
    try:
        os.rename(src, target)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.move(os.fspath(src), os.fspath(target))
    return f"Trash/{target.name}"


def supersede_file(path, *, supersede: bool, reason: str, fix: str, record_name: str, log: Phase1Log,
                   scene: Optional[str] = None, trash=None) -> dict:
    """Replace-protocol step 1 for a write-once file: only with ``supersede is True`` and a non-empty reason and
    fix reference, move the old file to the Trash (under the log's TRASH_PREFIX) and append a supersede record
    (file, scene, old SHA-256, Trash name, reason, fix). If the record cannot be written the file is moved back.
    Returns the record."""
    if supersede is not True:
        raise RunRefused("a write-once file is replaced only with the explicit supersede flag")
    reason = _check_text(reason, "supersede reason")
    fix = _check_text(fix, "supersede fix reference")
    p = guard_path(path, "superseded file")
    _check_rel_name(record_name, "record_name")
    if not (p.as_posix() == record_name or p.as_posix().endswith("/" + record_name)):
        raise ValueError(f"file {p.name} does not end with its record name {record_name}")
    if os.path.islink(p) or not os.path.isfile(p):
        raise RunRefused(f"{record_name}: no regular file to supersede")
    old_sha = sha256_file(p)
    label = "_".join(x for x in (scene, Path(record_name).stem) if x)
    moved_to = move_to_trash(p, label=label, trash=trash, prefix=getattr(log, "TRASH_PREFIX", TRASH_PREFIX))
    rec = make_record("supersede", file=record_name, scene=scene, old_sha256=old_sha, moved_to=moved_to,
                      reason=reason, fix=fix)
    try:
        return log.append_event(rec)
    except BaseException:
        back = guard_path(trash_dir(trash), "Trash") / moved_to.split("/", 1)[1]
        if not os.path.lexists(p):
            with contextlib.suppress(OSError):
                os.rename(back, p)
        raise


# ------------------------------------------------------------------ the run wrapper


def _default_emit(text: str, err: bool = False) -> None:
    print(text, file=sys.stderr if err else sys.stdout, flush=True)


def guarded_run(step: str, body: Callable[[], Tuple[int, str]], *, log: Phase1Log,
                emit: Optional[Callable[..., None]] = None,
                extra: Optional[Callable[[], Mapping[str, object]]] = None) -> int:
    """Run ``body`` (which writes its own records and returns (exit code, summary)) and map its end to an exit
    code, always writing the record before the summary is emitted:

    DiskPause -> disk_pause record, 3; RunStop -> stop record (unless already written), 4; RunRefused and
    xroot.DataAccessRefused -> no record, 2; any other exception -> internal_error record, 3. ``extra``
    returns fields added to these end records (for example the run environment, A12). A field that cannot
    enter a record (rail 8) is withheld by name (``safe_record``); the exit code stays."""
    out = emit if emit is not None else _default_emit

    def more() -> dict:
        try:
            return dict(extra()) if extra is not None else {}
        except Exception:  # noqa: BLE001  (the end record is written without the extra fields)
            return {}

    def record(make: Callable[[], dict], code: int, text: str) -> int:
        try:
            rec = make()
            log.append_event(rec)
        except Exception as e2:  # the record could not be written: say so, never hide the original end
            out(f"{text} (the end record could not be written: {type(e2).__name__}: {scrub_text(str(e2))})",
                err=True)
            return EXIT_INTERNAL
        out(text, err=True)
        return code

    try:
        result = body()
    except DiskPause as e:
        return record(lambda: safe_record("disk_pause", guard=e.guard, step=e.step, **e.numbers(), **more()),
                      EXIT_PAUSE, scrub_text(str(e)))
    except RunStop as e:
        text = f"stop for the author at step {step}: {scrub_text(str(e))}"
        if e.record_written:
            out(text, err=True)
            return EXIT_STOP
        fields = {"step": step, "reason": "stop", "message": scrub_text(str(e))[:2000], **e.record_fields}
        return record(lambda: safe_record("stop", **fields, **{k: v for k, v in more().items() if k not in fields}),
                      EXIT_STOP, text)
    except (RunRefused, xroot.DataAccessRefused) as e:
        out(f"refused at step {step}: {scrub_text(str(e))}", err=True)
        return EXIT_REFUSED
    except Exception as e:  # noqa: BLE001  (every other failure is an internal error with its record)
        return record(lambda: internal_error_record(step, e, **more()), EXIT_INTERNAL,
                      f"internal error at step {step}: {type(e).__name__}: {scrub_text(str(e))}")
    code, summary = result
    if code not in EXIT_CODES or isinstance(code, bool):
        raise ValueError(f"step {step} returned exit code {code!r}, not one of {EXIT_CODES}")
    out(summary, err=code != EXIT_OK)
    return int(code)


# ------------------------------------------------------------------ code round R3 (contract)

#: record kinds of code round R3 (xview3_dev/PHASE1_PLAN.md P1-24 to P1-26; author decisions 3 to 6 of 10 Dec
#: 2026): the seal of the phase-1 caches (x_phase1.py read-only), the exit checklist report (exit-report), one record
#: per D folder moved to the Trash and the write-once removal record (remove-d). discard-core (R2c item 12) writes
#: the existing scls_cleanup kind and the s_VH stop of S1 (5) is a G0-X labels result, not a phase1 record, so
#: neither adds a kind. Defined at the end of the module so the earlier tuples keep their place; the R3 driver change
#: appends it to RECORD_KINDS after R2C_RECORD_KINDS (make_record and check_record read RECORD_KINDS at call time).
R3_RECORD_KINDS: Tuple[str, ...] = ("read_only", "exit_report", "remove_d_move", "remove_d")
RECORD_KINDS = RECORD_KINDS + R3_RECORD_KINDS

#: the write bits read_only clears (P1-24, question C2; scripts/x_cachelist.py checks the same bits)
WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def _mode_text(mode: int) -> str:
    return f"{stat.S_IMODE(mode):04o}"


def make_read_only(path, *, what: str = "cache") -> dict:
    """Clear the write bits of one regular file or real folder (code round R3, x_phase1.py read-only; author
    decision 4 of 10 Dec 2026): guard_path first (string-only), then lstat; a link or any other entry is a
    ValueError before any change. The mode changes (chmod, never following a link) only when a write bit is set;
    nothing else changes. Returns {"mode_before", "mode_after", "changed"} with the modes as four octal digits."""
    p = guard_path(path, what)
    st = os.lstat(p)
    if stat.S_ISLNK(st.st_mode) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        raise ValueError(f"{p.name}: the {what} is a link or neither a regular file nor a folder; it is not sealed")
    before = stat.S_IMODE(st.st_mode)
    if not before & WRITE_BITS:
        return {"mode_before": _mode_text(before), "mode_after": _mode_text(before), "changed": False}
    after = before & ~WRITE_BITS
    if os.chmod in os.supports_follow_symlinks:
        os.chmod(p, after, follow_symlinks=False)
    else:
        os.chmod(p, after)
    return {"mode_before": _mode_text(before), "mode_after": _mode_text(after), "changed": True}


def is_read_only(path, *, what: str = "cache") -> bool:
    """True if the entry (not followed if a link) has no write bit; guard_path first."""
    return not os.lstat(guard_path(path, what)).st_mode & WRITE_BITS


# ------------------------------------------------------------------ code round R4a (phase 2, contract)

#: record kinds of phase 2 (xview3_dev/PHASE2_PLAN.md P2-04; INTERFACES.md section 20.5): the records of
#: scripts/x_phase2.py in the "phase2" section of the T log, with p2_env (DEC22 item 9: the environment before a step
#: that writes no phase-2 run record) and interrupted (DEC22 item 10: Ctrl-C, written by xp2run.guarded_main).
#: Phase 2 reuses stop, release, supersede, stale_reason, member_log, strip_check, disk_pause and internal_error.
#: Defined at the end of the module and appended after the R3 kinds (the R3 precedent), so every earlier kind keeps
#: its place; later rounds append theirs after these.
P2_RECORD_KINDS: Tuple[str, ...] = (
    "p2_preconditions", "p2_env", "t_sets", "locations", "pass_t_scene", "d_cells_scene", "t_item8_completion",
    "t_raster_check", "t_verification", "t_read_only", "t_rerun", "guard_open", "interrupted",
)
R4_RECORD_KINDS = P2_RECORD_KINDS  # the same tuple by its code round (the R3_RECORD_KINDS naming)
RECORD_KINDS = RECORD_KINDS + P2_RECORD_KINDS
# an interrupted run ends with exit 3 like a disk pause or an internal error (the record kind tells them apart);
# it is no hold (open_holds_of counts stop records only), so a later run resumes as after a pause
_EXIT_OF_KIND = MappingProxyType({**_EXIT_OF_KIND, "interrupted": EXIT_INTERNAL})

#: record kinds of code round R5 (P2-06; DEC25 item 3 (l)): one per scene and learned step of scripts/x_phase2.py
#: (scls-t, detect-t, sdet-t), appended after the R4 kinds
R5_RECORD_KINDS: Tuple[str, ...] = ("scls_t_scene", "det_t_scene", "sdet_t_scene")
RECORD_KINDS = RECORD_KINDS + R5_RECORD_KINDS
#: record kinds of code round R6a (P2-08; DEC27): one record per opening of the guard, its key is (kind, SHA-256 of the
#: gate report); scripts/x_tlabels.py writes the first three and scripts/x_calib.py the others
R6A_RECORD_KINDS: Tuple[str, ...] = ("t_labels", "t_labels_read_only", "t_item15", "gate_v", "gate_v_accepted", "e1",
                                     "designs")
RECORD_KINDS = RECORD_KINDS + R6A_RECORD_KINDS
#: record kinds of code round R6b (P2-09; DEC29) with the same key; scripts/x_table1.py writes them
R6B_RECORD_KINDS: Tuple[str, ...] = ("table1_rows", "table1_match", "table1_f1", "family", "decisions")
RECORD_KINDS = RECORD_KINDS + R6B_RECORD_KINDS
#: record kinds of code round R7 (P2-10; DEC31) with the same key; scripts/x_timing.py writes them (timing_void is an
#: event)
R7_RECORD_KINDS: Tuple[str, ...] = ("timing_session", "timing_decisions", "timing_cpu", "timing_gflops",
                                    "timing_verify", "timing_void")
RECORD_KINDS = RECORD_KINDS + R7_RECORD_KINDS
#: record kinds of code round R8a (P2-12; DEC33) with the same key; scripts/x_secondary.py writes them
R8A_RECORD_KINDS: Tuple[str, ...] = ("secondary_designs", "secondary_locations", "secondary_detection",
                                     "secondary_rule_a", "secondary_ak", "secondary_losses", "secondary_g1",
                                     "secondary_f1", "secondary_regions", "secondary_far", "exploratory_cells",
                                     "secondary_frontier")
RECORD_KINDS = RECORD_KINDS + R8A_RECORD_KINDS
#: record kinds of code round R8b (P2-12; DEC33 items 2 and 11): scripts/x_report.py writes them
#: (t_final_verification and p2_exit_report are events)
R8B_RECORD_KINDS: Tuple[str, ...] = ("results_report", "results_figures", "results_read_only",
                                     "t_final_verification", "p2_exit_report")
RECORD_KINDS = RECORD_KINDS + R8B_RECORD_KINDS
