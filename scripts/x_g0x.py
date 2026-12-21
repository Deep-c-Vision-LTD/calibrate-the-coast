#!/usr/bin/env python
"""G0-X checks of rule version 4.0 (ANALYSIS_RULE_v4.md section 12) on received xView3 scenes and on
the label files, through the freeze gate of sarscreen.xroot.

Subcommands (one per run; every one refuses unless ANALYSIS_RULE_v4.sha256 verifies, with the
version 3.0 record ANALYSIS_RULE_v3.sha256 still verifying: xroot.verify_freeze):

  lists              G0-X item 1 on the scene IDs of the frozen scene manifest (no data file is read).
  hash               G0-X item 9 for one label file or shoreline archive under the data root:
                     xroot.open_gate(purpose="hash") (allowed before the synthetic tests open the rail,
                     DEVIATIONS.md entry 11). The download count of the file is taken from the earlier
                     item 9 records in the log: a first mismatch asks for one more download (exit 1,
                     author decision S1 (9) of 8 Dec 2026), a second stops for the author (exit 4).
  scenes             G0-X items 3 to 8 for each received scene of a split that has no G0-X result yet
                     (or the scenes named with --scenes): xroot.open_gate(purpose="read"), which refuses
                     during a pytest run and unless a complete, passing JUnit report newer than every
                     source file exists at logs/x_synthetic_tests.xml (section 15 tests (1) to (21); no
                     other report path opens the gate). One line per scene is appended to
                     <root>/g0x_scene_results.jsonl in the format scripts/x_download.py reads ({"scene",
                     "split", "passed", "failed_items", ...}; items 3, 4 and 5 decide replacement), and the
                     folder of a scene that fails items 3 to 5 is moved to the Trash (never deleted; rule
                     section 1). Item 7 needs the split's shoreline contours (--shoreline: the archive or
                     an extracted folder under the data root); without them its alignment part stays
                     pending. A bathymetry raster whose CRS cannot be decided (no EPSG code from the
                     reader: xmask.CrsUndecided) stops item 7 instead of sending the scene to C-X3. For
                     the public split (T), a scene whose <id>_shoreline.npy is missing from the given
                     archive or folder stops item 7 (point D1 of author decisions R1, 9 Dec 2026: a
                     missing member is not an empty one); for the validation split the G0-X reading of a
                     missing member stays an empty contour list. Code round R4a (INTERFACES.md section 20.10,
                     B1 minor (iv), DEC22 item 13): a public --shoreline must be the archive itself, a
                     regular file (no link, no folder: the extracted-folder form is refused for public)
                     named like the latest passing item 9 record of shoreline/public and with its SHA-256
                     (item9_bound_problem); otherwise the run is refused (exit 2) after the held stops and
                     the --scenes refusals, before any scene is checked or anything is written.
                     Items 3 to 5 are checked first; items 6 to 8 only for a scene that passes them.
                     Item 8 [A3] logs the integer counts n_valid, n_floor, n_vh_le_45, n_near_floor,
                     n_vv_only_floor and n_vh_only_floor of the decode (count_values=True; the VH counts
                     not under C1) with their shares, so that s_VH of C2-X can be recomputed exactly.
                     A stop halts the checks (rule section 0.2: "the analysis halts at that point";
                     author decision Q1 of 8 Dec 2026): the run ends at the first scene whose check
                     stops (item 6 / C-X1, or the item 7 stop for an undecided bathymetry CRS), or that
                     has no folder, both extraction layouts or items 3 to 5 that cannot be decided; the
                     scenes after it are not checked, and the summary names them. A received scene
                     holds the run when its latest line has stop = true, or when its latest record in
                     the default G0-X log has no line (the C-X1 stop of a VV or VH header that cannot
                     be parsed, items 3 to 5 not decided, and, author decision R2 (1) of 8 Dec 2026, a
                     scene without a folder or with both extraction layouts, which now gets such a
                     record; held_in_order): while one does, no new scene is checked (a scenes run
                     without --scenes exits 4 and checks nothing; --scenes is accepted only if every
                     scene given is held, to check it again once the author has resolved the stop, and
                     its new line or record replaces the old one; any other scene given is refused with
                     exit 4), and every labels run of the split exits 4 and names it. Code round R4a: a
                     public scene that holds no stop is not checked again with --scenes (exit 2) once T is
                     sealed or the public label file has been read, whether G0-X accepted or replaced it,
                     since its new line could change which scenes are in T (x_phase2.py check --rasters
                     checks the raster of a T scene), also when that happens during the check (asked again
                     under the log lock before the record is written), nor while it is streamed again for
                     reason cache and no passing t_raster_check releases it yet (QA11 (b)). A --scenes
                     re-check of a decided scene (a result line exists) whose scene folder is gone
                     (D's rasters removed after phase 1, or a scene in the Trash) is refused before
                     anything is checked or written (author decision S1 (2) of 8 Dec 2026): exit 2, or
                     exit 4 when the scene holds the run (the held stop reported first; DEC11 decision
                     8 of 10 Dec 2026); the refusal names the remedy (the folder back from the Trash, or
                     x_download.py --restream); a scene without a line keeps the hold of R2 (1). While
                     a received validation scene holds a stop, or the validation labels record holds a
                     stopping result (item 10, the item-12 join, item 13, the s_VH mismatch of item 8;
                     author decision S1 (5)), scenes and labels of the public split exit 4 and name it
                     (phase 2 starts only after phase 1, rule section 1; author decision R3 (v);
                     x_holds.phase_two_hold, the check the downloader makes too). Downloads of phase 1
                     go on (acquisition is not analysis, DEVIATIONS.md entry 11); the downloader refuses
                     phase 2 meanwhile.
                     --vv-only (contingent C1) is refused unless C1 is in force: none of the first 20
                     IDs of the validation order passed both items 3 and 4 when checked with VH
                     (xg0x.c1_evidence over every line written, rule section 14 C1), where a position
                     that failed G0-X item 2 or was given up after transfer failures (the downloader's
                     logs) counts as not passing (author decision Q3 of 8 Dec 2026). A held stop is
                     reported before this refusal (exit 4; author decision R1 (b)).
  labels             G0-X items 10 to 14 for one split. For the validation split it runs only once D is
                     complete (rule_v3.D_SIZE = 20 accepted scenes in the validation order, every one with
                     a G0-X result, x_download.plan_split), since s_VH pools "all accepted D scenes"
                     before the label file is parsed; otherwise it is refused and nothing is read. For
                     the public split it runs only once T is complete (author decision Q2 of 8 Dec 2026:
                     the first rule_v3.T_SIZE = 30 accepted scenes of the public order, or an order
                     exhausted with at least 20, or a logged C-X2 cut: the earliest downloader record
                     of kind "disk" inside the walk fixes T = the scenes accepted before it, with at
                     least 20 and no position resolved at or after it; every T scene with a G0-X
                     result; complete_t); otherwise refused, nothing read (a held stop is reported
                     first, exit 4; a walk that the rule stops, exit 4 too, also before the --vv-only
                     refusal: author decision R1). Every
                     accepted scene must have its item-8 record in the log, checked the way the run is
                     asked for: with --vv-only every record must say C1 (no VH band read) and the result
                     lines must show C1 in force, without it no record may say C1; otherwise refused
                     before the label file is parsed. For the validation split (D) the pooled
                     s_VH of C2-X is computed first from the item-8 counts of every accepted D scene
                     (xmask.vh_clip0_share; label-free) and logged under the key "c2x_s_vh" of the
                     "g0x" section, before the label file is parsed (refused if an accepted D scene
                     lacks its counts; skipped under contingent C1). If a record logged before differs,
                     the run stops (exit 4) without reading the label file and writes the validation
                     labels record with one stopping result (item 8, check "c2x_s_vh", the recomputed
                     and the logged values), the replaced record kept under "previous" (author decision
                     S1 (5), DEC11 decision 7); that record holds phase 2. Then the label file (items 10 and 11), the
                     completeness of the exact scene_id join (rows per accepted scene; a label ID that
                     equals a manifest ID only after strip and lower-casing, or an accepted scene without
                     a row, stops), label errors (12), the coordinate check (13) and ships near a cell
                     border (14), over the accepted scenes of the split (D in phase 1, T in phase 2: T
                     labels with geometry and validity only, rule section 0.3 and AMENDMENT_2.md G19).
                     A label file without a required column (or with a column named file_row) writes the
                     labels record with one stopping result of item 10 (check "columns") and exits 4; items
                     11 to 14 are not computed (INTERFACES.md section 20.9, QA12).
                     Code round R4a, the binding (INTERFACES.md sections 20.8 and 20.16; DEC22 items 5, 8,
                     12, 13): after the held stops, the run stops (exit 4) on an open driver hold of the phase2
                     section (public), on a T scene streamed again for reason cache that no passing
                     t_raster_check releases yet (public; QA11 (b)), and on an existing labels record of
                     the split with a stopping result (an item 10 stop has no re-run path). Then it is
                     refused (exit 2), before anything is parsed or written, unless the label file is named
                     as rule_v3.LABEL_FILES names it and has the SHA-256 of the latest passing item 9
                     record of label/<split>; the validation labels are refused once the phase-1 remove_d
                     record exists; the public labels need the complete T seal over T and the phase-1 D
                     order (x_tcachelist.t_seal_problems under the project P, sealed before the run), made by
                     the present code but for xg0x.py and xlabels.py (DEC23 item 10: the guard would refuse any
                     other caches), are write-once, and are refused while a guard_open record exists, except on
                     the re-run path: --rerun-after-fix REF (stale_reason:<N> or deviations:<M>, postdating the
                     sealed generation) with --trigger item13 | label_join (the matching stop, no later
                     seal) or t_rerun:<N> (the T re-run record, needed after a later seal; later by the
                     order of the phase2 events, not by the clock), under a gate report SHA-256 unlike that
                     of every earlier labels record; the re-run record nests the replaced one whole under
                     "previous". When the replaced record holds an item 13 or label_join stop, the fix is, with
                     every trigger, an entry written after that stop: later than the deviations_last_entry of
                     its record (DEC23 item 2). item13 and label_join take deviations:<M> only: a
                     stale_reason record spoils the seal it postdates (the T caches are stale), so
                     stale_reason:<N> works only with t_rerun:<N> after a new seal. The label file is hashed
                     again after the parse: a file that changed or went away meanwhile is a refusal and no
                     labels record is written. The record carries label_file_sha256,
                     item9_checked_utc and gate_report_sha256, and for the public split t_read_only_index,
                     t_read_only_utc, t_generation, deviations_last_entry, label_read_index,
                     earlier_label_reads, label_tool_hashes (xg0x.py and xlabels.py) and p2_env (the p2_env
                     record written for this run, else null and one printed line). A public run writes a
                     label_read record (g0x section, label_reads) before it parses the label file, and a
                     label_read_ended record when it ends without a labels record, so no end of the run (an
                     error, a Ctrl-C, a kill) hides that the labels were read: such a read may be made again
                     under the same seal, and counts like a labels record once T is sealed again (t_rerun:<N>,
                     a new gate). The label_read record is written under the log lock only while the T log and
                     the downloader logs are still the ones the checks read; otherwise the run is refused and
                     nothing is parsed. P is main(project=...) in tests, else xp2run.cache_project().
  extractor-refused  Records G0-X item 3 as failed for a scene whose complete stream matched the
                     manifest SHA-1 but whose archive the extractor refused, after the extractor check
                     against its synthetic tests found no implementation error (rule section 1);
                     requires --extractor-checked. It reads no scene data and is not held by a stop
                     of another scene of either split (author decision R2 (3) of 8 Dec 2026: it
                     completes a downloader halt of rule section 1).

Item 15 (ship-bearing no-sea units per region and group) needs the chosen land mask and the groups; it
is computed by the phase-1 driver after contingent C2-X with sarscreen.xg0x.item15_no_sea_ships. The
AK and no-sea counts of item 8 are filled in at the same point.

Logs: the detailed results go to logs/x_day1_checks.json (validation, D) or logs/x_phase2_checks.json
(public, T) under the key "g0x" (rule section 12; other keys of the file are kept; every update is a
temporary file moved into place with os.replace), and a human-readable summary to the same name with
the suffix "_g0x_summary.txt". Code round R4a (DEC22 items 2 and 11 of 15 Dec 2026): update_log also writes the
"phase2" section of the T log for sarscreen.xp2run (LOG_SECTIONS), and every update holds an exclusive lock
(fcntl.flock) on the sibling lock file "<log file name>.lock" (created once, kept, never written to) around the
read, the change and the replace, because the g0x and phase2 sections share logs/x_phase2_checks.json. Author
decision R2 (2) of 8 Dec 2026: every subcommand reads and writes
this default log of the split (x_holds.default_log), which is where the holds are read from; --log no
longer moves the log: a --log that names another file receives a whole-file copy of the default log
and of its summary at the end of the run (also after a stop, a refusal or a crash; each copy replaces
the target file whole), so no record that can hold the run can miss the default log, and a run given
any --log sees every hold. Because the copy replaces files, a --log is refused (exit 2, before anything
is read or written; review F1 of round 3) when it or its summary file is the G0-X log or summary of
either split, or exists and is not a regular, writable file written by an earlier copy (a JSON object
with a "g0x" section; a summary that starts with "G0-X "). A default log that is not valid JSON is
refused (exit 2). The scenes
subcommand writes each scene's record and summary block as soon as that scene is checked, the record
before its result line, so a stop or a crash midway never leaves a result line without its record.
Exit codes (author decision R1 of 8 Dec 2026: every stop is reported first, as a stop): 0 done (nothing
stops), 4 a rule stop (stop and ask the author, or contingent C-X1): a check stops, a held stop refuses
the run (also before the --vv-only refusal and before "no accepted scene"), a held validation stop
refuses a public scenes or labels run, or the D or T walk of a labels run is one the rule stops (an
order exhausted below its size, below 20 for T; three consecutive positions not received; a C-X2 cut
with fewer than 20 accepted before it; a position resolved after a cut; reported before the --vv-only
refusal; a stopping validation labels record refuses a public scenes or labels run; a re-check of a held
decided scene whose folder is gone; code round R4a: an open phase-2 hold, a pending T re-stream or a stopping
labels record of the split holds a labels run, and a label file without a required column stops it), 2
refused (gate, hashes, arguments including an unusable --log, a G0-X log or labels record that cannot be read,
a D or T still in progress, a re-check of a decided scene whose folder is gone; code round R4a: a label file or
public shoreline archive not bound to its item 9 record, an incomplete T seal, a second public labels record
off the re-run path, a log written to between the checks and the read of the public label file, a re-check of a
public scene once T is fixed or of one with a pending T re-stream), 3 internal error (also a scene file that
vanishes during its check, and a Ctrl-C after the public label file was read, unless the labels record it left
stops: 4), 1 (hash only)
a first SHA-1 mismatch of G0-X item 9: download the file once more (EXIT_REDOWNLOAD; author decision S1 (9)
of 8 Dec 2026; a second mismatch exits 4).

Data blindness: nothing is read before the gate admits it; the default data root is
xroot.data_root(None) (a non-existent temporary folder during the tests). The tool never runs on its
own; it runs only when the author invokes it.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import stat
import sys
import zlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_cachelist  # noqa: E402
import x_download  # noqa: E402
import x_draw  # noqa: E402
import x_holds  # noqa: E402
import x_tcachelist  # noqa: E402
from sarscreen import (geotiff, rule_v3, rule_v4, xcfar, xg0x, xguard, xlabels, xmask, xroot, xrun,  # noqa: E402
                       xview3)

TOOL = "scripts/x_g0x.py"
LOG_KEY = "g0x"
#: the sections update_log writes: "g0x" (this tool), "phase1" (sarscreen.xrun.Phase1Log, code round R1) and
#: "phase2" (sarscreen.xp2run.Phase2Log, code round R4a, DEC22 item 2)
LOG_SECTIONS = (LOG_KEY, "phase1", "phase2")
LOCK_SUFFIX = ".lock"  # DEC22 item 11: the sibling lock file of a log, "<log file name>.lock"
SUMMARY_SUFFIX = "_g0x_summary.txt"
DEFAULT_TRASH = Path.home() / ".Trash"
EXIT_OK, EXIT_REFUSED, EXIT_INTERNAL, EXIT_STOP = 0, 2, 3, 4
EXIT_REDOWNLOAD = 1  # S1 (9): a first SHA-1 mismatch of G0-X item 9, download the file once more
SET_OF_SPLIT = {rule_v3.D_SPLIT: "D", rule_v3.T_SPLIT: "T"}
DECODE_ERRORS = (ValueError, OSError, EOFError, zlib.error)  # reader failures: item 6, contingent C-X1
S_VH_KEY = "c2x_s_vh"  # g0x section key of the pooled D value s_VH of C2-X (G0-X item 8, logged once for D)
S_VH_FIELDS = ("n_45", "n_valid", "s_VH", "v2_admissible")
D_SIZE = rule_v3.D_SIZE  # D = the first 20 validation scenes that pass G0-X (rule section 1); tests patch this
T_SIZE = rule_v3.T_SIZE  # T = the first 30 public scenes that pass G0-X (rule section 1); tests patch this
T_MIN = x_draw.T_MIN_UNDER_CX2  # T is never cut below 20 (rule section 1, contingent C-X2); tests patch this
CX2_DISK_KIND = x_download.CX2_DISK_KIND  # downloader failure kind of a disk-guard stop (C-X2)
# Code round R4a, the label-tool binding (INTERFACES.md sections 20.8 to 20.10 and 20.16; DEC22 items 5, 8, 12, 13):
RERUN_TRIGGERS = ("item13", "label_join")  # with "t_rerun:<N>" the --trigger values of a public labels re-run
TRIGGER_STOPS = {"item13": (13, ""), "label_join": (12, "label_join")}  # the (item, check) each trigger re-runs
_T_RERUN_TRIGGER_RE = re.compile(r"^t_rerun:([0-9]+)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
GATE_REPORT_REL = "logs/x_synthetic_tests.xml"  # the gate report of a synthetic run, under the project P (x_phase1)
DEVIATIONS_NAME = "DEVIATIONS.md"  # under the project P: the numbered entries a fix reference may cite
ITEM9_WHAT = {"label": "label file", "shoreline": "shoreline archive"}  # the files G0-X item 9 hashes
READS_KEY = "label_reads"  # g0x section key of the append-only lists of label-file reads (public: label_reads.public)
LABEL_READ_KIND = "label_read"  # written before the public label file is parsed (INTERFACES.md section 20.8)
LABEL_READ_END_KIND = "label_read_ended"  # the run of a label_read ended after it without a labels record
NO_P2_ENV_TEXT = "no p2_env record for this labels run: run x_phase2.py env first (DEC22 item 9)"
QA12_TEXT = "items 11 to 14 not computed: the label file lacks a required column"  # INTERFACES.md section 20.9


class Refused(Exception):
    """The run is refused before any check (message safe to print)."""


class RuleStop(Refused):
    """A rule stop found before anything is read: stop and ask the author (rule section 0.2; author decision R1
    of 8 Dec 2026). The command line exits 4 (EXIT_STOP), not 2."""


class AmbiguousLayout(Exception):
    """Both extraction layouts of a scene hold its rasters: nothing is checked (stop, ask the author)."""


class SceneFolderMissing(Exception):
    """The received scene has no scene folder (xview3.locate_scene): nothing is checked (author decision R2 (1)).
    Only this case is a hold; a file that vanishes later during the check is an internal error (review F4 of
    round 3)."""


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_log(split: str) -> Path:
    """The G0-X log of the split (rule section 12; x_holds.default_log, read at call time). Every subcommand
    reads and writes it; a different --log gets a copy (author decision R2 (2) of 8 Dec 2026)."""
    return x_holds.default_log(split)


def _log_file(path, what: str) -> Path:
    """Refuse a log path under the real data root or the list folder, and, while a test runs, under the
    project's logs folder (string-only checks, before any file-system call)."""
    return x_holds.guard_log(xroot.refuse_real(path, what), what)


def summary_path(log_path: Path) -> Path:
    return Path(log_path).with_name(Path(log_path).stem + SUMMARY_SUFFIX)


# ---------------------------------------------------------------- logs (project side, outside the data root)


def read_log(log_path: Path) -> dict:
    p = _log_file(log_path, "G0-X log")
    try:
        return x_holds.read_g0x_log(p)
    except x_holds.HoldLogError as e:
        raise Refused(str(e)) from None


def lock_path(log_path) -> Path:
    """The sibling lock file of a G0-X log: "<log file name>.lock" in the same folder (DEC22 item 11)."""
    p = Path(os.fspath(log_path))
    return p.with_name(p.name + LOCK_SUFFIX)


def _open_lock(p: Path) -> int:
    """A descriptor of the lock file of log ``p`` (created with mode 0644 if missing; a link is refused)."""
    lock = lock_path(p)
    try:
        return os.open(lock, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
    except OSError as e:
        raise Refused(f"{p.name}: the lock file {lock.name} cannot be opened ({e.strerror or type(e).__name__}; "
                      f"a link is never followed)") from None


def update_log(log_path: Path, fn, *, section: str = LOG_KEY) -> dict:
    """Read the log, apply fn to its "g0x" section (or to ``section``, one of LOG_SECTIONS: "phase1" for the
    phase-1 records of sarscreen.xrun, code round R1, "phase2" for the phase-2 records of sarscreen.xp2run, code
    round R4a) and write it back atomically (other keys kept): temporary file, fsync of the file and of its
    folder, then os.replace (author decision D2 of 9 Dec 2026, code round R2a), then a second fsync of the
    folder so the rename itself is durable (author decision E1 of 9 Dec 2026, code round R2b). From code round
    R4a (DEC22 item 11) the read, fn and the replace run under an exclusive fcntl.flock on the sibling lock file
    (``lock_path``), so two writers of one log never lose an update; a second writer waits. The lock is
    released on every path, an exception of fn included."""
    if section not in LOG_SECTIONS:
        raise ValueError(f"unknown G0-X log section {section!r}")
    p = _log_file(log_path, "G0-X log")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = _open_lock(p)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _update_locked(p, fn, section)
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def _update_locked(p: Path, fn, section: str) -> dict:
    data = read_log(p)
    sec = data.setdefault(section, {})
    if not isinstance(sec, dict):
        raise Refused(f"{p.name}: the {section} section is not a JSON object")
    sec.setdefault("rule_version", rule_v4.RULE_VERSION)
    fn(sec)
    sec["updated_utc"] = _utc()
    tmp = p.with_name(p.name + ".partial")
    text = json.dumps(xg0x.jsonable(data), indent=1, sort_keys=True, allow_nan=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(p.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, p)
    fd = os.open(p.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return data


def write_summary(log_path: Path, title: str, lines: Sequence[str]) -> str:
    text = "\n".join([f"{title} ({_utc()}, rule version {rule_v4.RULE_VERSION})", *lines]) + "\n"
    p = _log_file(summary_path(log_path), "G0-X summary")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


def copy_log(src: Path, dst: Path) -> None:
    """Copy the G0-X log src and its summary to dst and its summary (each a whole-file copy, a temporary file
    moved into place). Author decision R2 (2): every record is written to and read from the default log; a
    --log that names another file receives this copy only, so no record that can hold the run ever misses the
    default log, and a run given any --log sees every hold."""
    for a, b in ((src, dst), (summary_path(src), summary_path(dst))):
        a, b = _log_file(a, "G0-X log"), _log_file(b, "--log copy")
        if not a.is_file():
            continue
        b.parent.mkdir(parents=True, exist_ok=True)
        tmp = b.with_name(b.name + ".partial")
        shutil.copyfile(a, tmp)
        os.replace(tmp, b)


def _same_file(a, b) -> bool:
    """Whether two paths name the same file: equal real paths compared case-folded (the default macOS volume is
    case-insensitive), or os.path.samefile when both exist."""
    if os.path.realpath(a).casefold() == os.path.realpath(b).casefold():
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _check_copy_file(p: Path, what: str, *, log: bool) -> None:
    """Refused unless p is absent, or a regular, writable file that an earlier copy wrote: for the log a JSON
    object with a "g0x" section, for the summary a text that starts with "G0-X " (every summary title does)."""
    if not (p.exists() or p.is_symlink()):
        return
    if p.is_symlink() or not p.is_file():
        raise Refused(f"{what} ({p.name}) exists and is not a regular file; nothing is read or written")
    if not os.access(p, os.W_OK):
        raise Refused(f"{what} ({p.name}) is read-only; the copy would replace it whole; nothing is read or written")
    try:
        if log:
            data = json.loads(p.read_text(encoding="utf-8"))
            ok = isinstance(data, dict) and isinstance(data.get(LOG_KEY), dict)
        else:
            with open(p, "rb") as f:
                ok = f.read(5) == b"G0-X "
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        ok = False
    if not ok:
        kind = "G0-X log (a JSON object with a g0x section)" if log else "G0-X summary"
        raise Refused(f"{what} ({p.name}) exists and is not a {kind}: the copy would replace it whole; nothing is read "
                      f"or written")


def _copy_target(arg, default: Path) -> Optional[Path]:
    """The --log path when it names another file than the default log, else None (string checks first).

    The target and its summary receive whole-file copies at the end of the run (copy_log), so the target is
    refused (exit 2, before anything is read or written; review F1 of round 3) when it or its summary is the
    G0-X log or summary of either split (the copy would replace that file and could erase records that hold
    a run; the run's own default log means no copy), and when it or its summary exists but is not a regular,
    writable file that an earlier copy wrote (_check_copy_file)."""
    if arg is None:
        return None
    p = _log_file(Path(arg).expanduser(), "--log")
    if _same_file(p, default):
        return None
    sp = _log_file(summary_path(p), "--log summary")
    protected = [q for s in rule_v3.SPLITS for q in (default_log(s), summary_path(default_log(s)))]
    for cand, what in ((p, "--log"), (sp, "the summary file of --log")):
        hit = next((q for q in protected if _same_file(cand, q)), None)
        if hit is not None:
            raise Refused(f"{what} ({cand.name}) is the G0-X log or summary {hit.name} that the tool writes itself; "
                          f"the copy would replace it whole and could erase records that hold a run; nothing is "
                          f"read or written")
    _check_copy_file(p, "--log", log=True)
    _check_copy_file(sp, "the summary file of --log", log=False)
    return p


# ---------------------------------------------------------------- downloader state (received and accepted scenes)


def scene_states(root: Path, manifest: dict, *, gate: xroot.Gate) -> Dict[str, "x_download.SceneState"]:
    """x_download.read_states on the downloader's logs in <root> (each path gate-checked first)."""
    for name in (x_download.LOG_NAME, x_download.FAIL_LOG_NAME, x_download.G0X_LOG_NAME):
        gate.check(Path(root) / name)
    mrecs = {r["scene_id"]: r for r in manifest.get("scenes", [])}
    return x_download.read_states(Path(root), mrecs) if gate.check(root).is_dir() else {}


def split_order(manifest: dict, split: str) -> List[str]:
    return x_draw.split_order(x_draw.scene_ids_by_split(manifest).get(split, []))


def received_in_order(states: Mapping[str, "x_download.SceneState"], order: Sequence[str]) -> List[str]:
    """Scenes with an accepted (received) log line, in split order (x_holds.received_in_order)."""
    return x_holds.received_in_order(states, order)


def accepted_in_order(states: Mapping[str, "x_download.SceneState"], order: Sequence[str]) -> List[str]:
    """Received scenes whose latest G0-X line passes items 3 to 5 (x_download outcome "passed")."""
    return [s for s in order if s in states and states[s].outcome() == "passed"]


def stopped_in_order(states: Mapping[str, "x_download.SceneState"], scenes: Sequence[str]) -> List[str]:
    """The scenes given whose latest G0-X line has stop = true (a check of the scene stops: item 6 /
    C-X1 or the item 7 stop). Rule section 0.2: where the rule says stop, the analysis halts at that
    point, so such a scene holds the run until the author resolves the stop and the scene is checked
    again (``x_g0x.py scenes --scenes ID``), whose new line then counts (x_holds.stopped_in_order)."""
    return x_holds.stopped_in_order(states, scenes)


def unlined_in_order(log_path: Path, split: str, scenes: Sequence[str]) -> List[str]:
    """The scenes given whose latest detailed record in the G0-X JSON log ("g0x" / "scenes" / ID, written by
    ``run_scenes`` for this split) has no result line (line None): the contingent C-X1 stop of a VV or VH
    header that cannot be parsed (item 6; ``check_scene`` returns before items 4 and 5), items 3 to 5 left
    undecided, a received scene without a scene folder, or one with both extraction layouts (author
    decision R2 (1) of 8 Dec 2026). Such a scene has no line in g0x_scene_results.jsonl that could carry
    stop = true, so its record holds the stop instead. The command line always passes the default G0-X log
    of the split (author decision R2 (2)); x_holds.unlined_in_order."""
    return x_holds.unlined_in_order(log_path, split, scenes, read=read_log)


def held_in_order(states: Mapping[str, "x_download.SceneState"], scenes: Sequence[str], log_path: Path,
                  split: str) -> List[str]:
    """The scenes given that hold the run (rule section 0.2; author decision Q1 of 8 Dec 2026), in the order
    given: a latest result line with stop = true (``stopped_in_order``), or a latest detailed record
    without a result line (``unlined_in_order``: the C-X1 stop of an unparseable header, or items 3 to 5
    not decided, no scene folder, both extraction layouts); x_holds.held_in_order."""
    return x_holds.held_in_order(states, scenes, log_path, split, read=read_log)


def complete_d(order: Sequence[str], states: Mapping[str, "x_download.SceneState"]) -> List[str]:
    """The D scenes in validation order once D is complete (``x_download.plan_split`` with D_SIZE: the first
    D_SIZE positions that pass G0-X items 2 to 5), each with a G0-X result line. Refused otherwise: s_VH of
    C2-X is pooled over "all accepted D scenes together" before the validation label file is parsed
    (rule section 3 [A3]), and phase 1 is for the 20 D scenes (section 0.3), so a partial D would log a
    partial s_VH and read the label file before the full D exists. A walk that cannot complete D (the
    validation order exhausted before D_SIZE scenes pass, or three consecutive positions not received) is a
    rule stop (rule section 1: "stop and ask the author"): RuleStop, exit 4 (author decision R1 of 8 Dec
    2026); a D still in progress is refused (exit 2)."""
    plan = x_download.plan_split(list(order), dict(states), D_SIZE)
    if plan.state != "complete":
        why = {"exhausted": f"; the validation order is exhausted before {D_SIZE} scenes pass: stop and ask the author "
                            f"(rule section 1)",
               "systematic": "; three consecutive validation positions were not received (a systematic failure): stop "
                             "and ask the author (rule section 1)"}.get(plan.state, "")
        cls = RuleStop if why else Refused
        raise cls(f"D is not complete ({plan.n_pass} of {D_SIZE} validation scenes accepted, walk state "
                  f"{plan.state!r}{why}): s_VH of C2-X and G0-X items 10 to 14 for D need every accepted D scene "
                  f"(rule section 3 [A3]); nothing is read")
    d = [sid for _pos, sid, oc in plan.resolved if oc in x_download.COUNTS]
    pending = [sid for _pos, sid, oc in plan.resolved if oc == "received"]
    if pending:
        raise Refused(f"D scene(s) without a G0-X result: {pending}: run the scenes subcommand for them first")
    return d


def complete_t(order: Sequence[str], states: Mapping[str, "x_download.SceneState"], root: Path, *,
               gate: xroot.Gate) -> Tuple[List[str], str]:
    """(T scenes in public order, how T ended) once T is complete (author decision Q2 of 8 Dec 2026, the T
    analog of ``complete_d``), each with a G0-X result line. T is complete when ``x_download.plan_split``
    with T_SIZE (30) is "complete" (the first T_SIZE positions that pass G0-X items 2 to 5), or the public
    order is exhausted with at least T_MIN (20) accepted scenes ("T = those scenes", rule section 1), or a
    C-X2 cut is logged (``cx2_cut_index``) and ends T: "In phase 2, if the condition fails, no further T
    scene is streamed and T = the T scenes accepted so far, provided there are at least 20" (rule section
    14 C-X2; every public stream is phase 2). The earliest logged cut that lies inside the walk (at a
    resolved position or at the first unresolved one) fixes T: T = the scenes accepted before it, if
    there are at least T_MIN and no position at or after the cut was resolved; a position resolved at or
    after the cut (streaming went on after it) or fewer than T_MIN accepted scenes before it is refused
    (stop and ask the author). A cut logged beyond the walk (after T_SIZE accepted scenes) removes nothing.
    How T ended is "complete", "public order exhausted" or "cut under contingent C-X2"; x_draw.final_sets
    uses the last two as its T_end values and None for a complete T. Refused otherwise, and refused if a T
    scene has no G0-X result yet; nothing is read (the public label file waits for the complete T, as the
    validation label file waits for D). The cut decision is ``x_download.cx2_verdict``, the one the
    downloader applies. Where the text says stop and ask the author (a position resolved after a cut,
    fewer than T_MIN before a cut, the public order exhausted below T_MIN, three consecutive positions not
    received) the refusal is a rule stop: RuleStop, exit 4 (author decision R1 of 8 Dec 2026); a T still
    in progress is refused (exit 2)."""
    order = list(order)
    plan = x_download.plan_split(order, dict(states), T_SIZE)
    end = why = None
    stop = False
    cut = cx2_cut_index(order, root, gate=gate)
    verdict, after = x_download.cx2_verdict(plan, cut, T_MIN)
    if verdict is not None:
        where = f"a C-X2 cut is logged at public position {cut + 1} ({order[cut]})"
        if verdict == "after":
            stop, why = True, (f"{where}, but position(s) at or after it were resolved later ({', '.join(after)}), "
                               f"although no further T scene is streamed after a cut: stop and ask the author (rule "
                               f"section 14 C-X2)")
        elif verdict == "below":
            stop, why = True, (f"{where} with fewer than {T_MIN} accepted scenes before it: stop and ask the author "
                               f"(rule section 14 C-X2)")
        else:
            end = "cut under contingent C-X2"
    elif plan.state == "complete":
        end = "complete"
    elif plan.state == "exhausted" and plan.n_pass >= T_MIN:
        end = "public order exhausted"
    if end is None:
        if why is None:
            stop = plan.state in ("exhausted", "systematic")
            why = {"exhausted": f"the public order is exhausted with fewer than {T_MIN} accepted scenes: stop and "
                                f"ask the author (rule section 1)",
                   "systematic": "three consecutive public positions were not received: stop and ask the author "
                                 "(rule section 1)",
                   "open": ("no C-X2 cut is logged at the next unresolved position" if plan.n_pass >= T_MIN else
                            f"fewer than {T_MIN} accepted, so a C-X2 cut would not end T either")}.get(plan.state, "")
        raise (RuleStop if stop else Refused)(
            f"T is not complete ({plan.n_pass} of {T_SIZE} public scenes accepted, walk state {plan.state!r}; {why}): "
            f"the public label file waits for the complete T (author decision Q2, 8 Dec 2026); nothing is read")
    t = [sid for _pos, sid, oc in plan.resolved if oc in x_download.COUNTS]
    pending = [sid for _pos, sid, oc in plan.resolved if oc == "received"]
    if pending:
        raise Refused(f"T scene(s) without a G0-X result: {pending}: run the scenes subcommand for them first")
    return t, end


def _jsonl(root: Path, name: str, *, gate: xroot.Gate) -> List[dict]:
    """Every line of <root>/<name> that parses as a JSON object with a scene ID, in file order (gate-checked
    first; other lines are skipped, as x_download does)."""
    p = gate.check(Path(root) / name)
    out: List[dict] = []
    if p.is_file():
        for text in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and isinstance(r.get("scene"), str):
                out.append(r)
    return out


def cx2_cut_records(root: Path, *, gate: xroot.Gate) -> List[dict]:
    """The C-X2 records of the downloader's failure log <root>/download_failures.jsonl, in file order
    (``x_download.cx2_records``): status "failed", kind "disk" (CX2_DISK_KIND), split "public", other than
    re-streams of a scene already received (``"restream": true``; those are no position of the walk, as in
    x_download.read_states). x_download writes one in phase 2 for a failed disk check before a scene
    ("check": "before the scene", for the scene it would have streamed) and for a stream stopped because the
    free space fell below 60 GiB ("check": "during the stream"; "a failed check before that scene, not a
    transfer failure", rule section 14 C-X2; author decision R3 of 8 Dec 2026). Such a record is the cut: no
    further T scene is streamed."""
    return x_download.cx2_records(_jsonl(root, x_download.FAIL_LOG_NAME, gate=gate))


def cx2_cut_logged(root: Path, scene_id: str, *, gate: xroot.Gate) -> bool:
    """Whether a C-X2 record (``cx2_cut_records``) names this public scene."""
    return any(r.get("scene") == scene_id for r in cx2_cut_records(root, gate=gate))


def cx2_cut_index(order: Sequence[str], root: Path, *, gate: xroot.Gate) -> Optional[int]:
    """The 0-based index in the public order of the earliest position with a C-X2 record
    (``cx2_cut_records``), or None without one; records of scenes outside the order are ignored."""
    return x_download.cx2_cut_index(list(order), cx2_cut_records(root, gate=gate))


def result_lines(root: Path, *, gate: xroot.Gate) -> List[dict]:
    """Every line of <root>/g0x_scene_results.jsonl in file order (gate-checked first; lines that do not
    parse as a JSON object with a scene ID are skipped, as x_download does)."""
    return _jsonl(root, x_download.G0X_LOG_NAME, gate=gate)


def not_received_in_order(states: Mapping[str, "x_download.SceneState"], order: Sequence[str]) -> List[str]:
    """Positions of the order resolved without being received (x_download SceneState.not_received(): G0-X
    item 2 failed after a second SHA-1 mismatch, or given up after transfer failures)."""
    return [s for s in order if s in states and states[s].not_received()]


def require_c1(root: Path, manifest: dict, states: Mapping[str, "x_download.SceneState"], *,
               gate: xroot.Gate) -> xg0x.G0XResult:
    """--vv-only only under contingent C1 (rule section 14): refused unless ``xg0x.c1_evidence`` over every
    result line written so far, with the validation positions that were never received
    (``not_received_in_order``; author decision Q3 of 8 Dec 2026: they count as not passing items 3 and
    4), returns "C1" (none of the first 20 IDs of the validation order passed both items 3 and 4 when
    checked with VH)."""
    order = split_order(manifest, rule_v3.D_SPLIT)
    r = xg0x.c1_evidence(result_lines(root, gate=gate), order, not_received=not_received_in_order(states, order))
    if r.consequence != "C1":
        raise Refused(f"--vv-only is for contingent C1 only, and the G0-X result lines and the download logs do not "
                      f"show it in force (c1 {r.consequence}: {r.details['n_passed']} of the first "
                      f"{xg0x.C1_POSITIONS} validation positions passed items 3 and 4 with VH, {r.details['n_known']} "
                      f"known; a position that failed item 2 or was given up counts as not passing; rule section 14)")
    return r


def _held_text(split: str, held: Sequence[str]) -> str:
    return x_holds.held_text(split, held)


# ---------------------------------------------------------------- one scene (items 3 to 8)


@dataclass
class SceneCheck:
    scene: str
    results: List[xg0x.G0XResult] = field(default_factory=list)
    line: Optional[dict] = None
    note: Optional[str] = None  # why no line was written, or where the folder went


def _headers(files: xview3.SceneFiles, *, gate: xroot.Gate) -> Tuple[Dict[str, geotiff.TiffInfo], Dict[str, str]]:
    infos: Dict[str, geotiff.TiffInfo] = {}
    errors: Dict[str, str] = {}
    for k in rule_v3.SCENE_FILES:
        p = getattr(files, k)
        if p is None:
            continue
        gate.check(p)
        try:
            infos[k] = geotiff.parse_tiff(p)
        except DECODE_ERRORS as e:
            errors[k] = f"{type(e).__name__}: {e}"
    return infos, errors


def check_scene(root: Path, split: str, scene_id: str, *, gate: xroot.Gate, contours: Optional[list],
                vv_only: bool = False, threads: int = 1, shoreline_missing: bool = False) -> SceneCheck:
    """Items 3 to 8 of one received scene (pure checks from sarscreen.xg0x on what the loaders read).

    shoreline_missing: the given shoreline archive or folder has no <id>_shoreline.npy for this T scene (point
    D1 of author decisions R1, 9 Dec 2026): item 7 stops (one result), whatever the bathymetry."""
    out = SceneCheck(scene_id)
    res = out.results
    try:
        files = xview3.locate_scene(root, split, scene_id, gate=gate)
    except ValueError as e:  # locate_scene raises ValueError only for the both-layouts case
        raise AmbiguousLayout(str(e)) from e
    except FileNotFoundError as e:  # no scene folder (its message holds the scene ID and split only)
        raise SceneFolderMissing(str(e)) from e
    r3 = xg0x.item3_files(files, vv_only=vv_only)
    res.append(r3)
    infos, herr = _headers(files, gate=gate)
    planes = ("vv",) if vv_only else ("vv", "vh")
    if r3.passed and any(k in herr for k in planes):
        res.append(xg0x.item6_reader(infos, header_errors=herr, vv_only=vv_only))
        out.note = "a VV or VH header cannot be parsed: items 4 and 5 cannot be decided (contingent C-X1)"
        return out
    if r3.passed:
        res.append(xg0x.item4_alignment(infos.get("vv"), infos.get("vh"), vv_only=vv_only))
    if "vv" in infos:
        res.append(xg0x.item5_pixel_crs(infos["vv"]))
    if not xg0x.scene_decided(res):
        out.note = "items 3 to 5 cannot be decided"
        return out
    if any(r.passed is False for r in res):
        return out  # replaced: items 6 to 8 are not needed
    decode_errors: Dict[str, str] = {}
    dec = None
    try:
        dec = xview3.decode_scene(files, infos, gate=gate, vv_only=vv_only, threads_per_band=threads,
                                  count_values=True)
    except DECODE_ERRORS as e:
        for k in planes:
            decode_errors[k] = f"{type(e).__name__}: {e}"
    bathy = None
    if files.bathymetry is not None and "bathymetry" not in herr:
        try:
            bathy = xview3.load_bathymetry(files, infos, gate=gate)
        except DECODE_ERRORS as e:
            decode_errors["bathymetry"] = f"{type(e).__name__}: {e}"
    res.append(xg0x.item6_reader(infos, decode_errors, herr, vv_only=vv_only))
    geom = xview3.scene_geometry(infos["vv"], scene_id, split)
    validity = xview3.validity_grid(dec.vv, geom) if dec is not None else None
    owi = xview3.owi_value_counts(files, infos, gate=gate)
    if shoreline_missing:
        res.append(xg0x.G0XResult(7, False, "stop", {
            "reason": f"the public shoreline contours have no member {xview3.contour_file_name(scene_id)}: stop and "
                      f"ask the author (point D1 of author decisions R1, 9 Dec 2026)", "owi": owi,
            "contours_available": False}))
    elif files.bathymetry is not None and bathy is None:
        res.append(xg0x.G0XResult(7, None, "pending", {"reason": "bathymetry.tif could not be read (item 6)",
                                                       "owi": owi}))
    else:
        binfo = infos.get("bathymetry")
        b_epsg = None if binfo is None else binfo.epsg
        b_src = None if binfo is None else binfo.epsg_source
        try:  # the reader headers go along, so an undecided CRS names the EPSG source and GeoKeys of both
            status = xmask.bathy_status(bathy, geom, bathy_info=binfo, vv_info=infos["vv"])
        except xmask.CrsUndecided as e:  # an unknown EPSG code is not another CRS: item 7 stops (no C-X3)
            res.append(xg0x.item7_ancillary({"present": True, "same_crs": None, "covers": None}, None, owi, b_epsg,
                                            bathy_epsg_source=b_src, contours_available=contours is not None,
                                            crs_undecided=str(e)))
        else:
            alignment = None
            if status["present"] and status["same_crs"] and status["covers"] and contours is not None:
                official = xmask.official_land_blocks(bathy, geom)
                alignment = xmask.contour_alignment(xmask.contour_vertices_xy(contours), official, geom)
            res.append(xg0x.item7_ancillary(status, alignment, owi, b_epsg, bathy_epsg_source=b_src,
                                            contours_available=contours is not None))
    fp = xview3.scene_footprint(geom)
    res.append(xg0x.item8_logged(None if dec is None else dec.value_counts, geom, validity, None, None,
                                 xview3.scene_region(fp), fp))
    return out


def _unique(folder: Path, base: str) -> Path:
    for i in range(10_000):
        cand = folder / (base if i == 0 else f"{base}_{i}")
        if not cand.exists() and not cand.is_symlink():
            return cand
    raise Refused("no unique name left in the Trash")


def move_scene_to_trash(root: Path, split: str, scene_id: str, trash_dir: Path, *, gate: xroot.Gate) -> str:
    """Move <root>/<split>/<scene_id> (both extraction layouts live under it) into the Trash under a unique
    name with os.rename (never deleted, never copied). Returns a short note."""
    outer = gate.check(xview3.scene_dir_candidates(root, split, scene_id)[0])
    trash_dir = Path(trash_dir)
    trash_dir.mkdir(parents=True, exist_ok=True)
    target = _unique(trash_dir, f"x_g0x_{scene_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    try:
        os.rename(outer, target)
    except OSError as e:
        return f"could not be moved to the Trash ({type(e).__name__}); move the scene folder there by hand"
    return f"moved to Trash/{target.name}"


def load_contours(shoreline: Optional[Path], scene_ids: Sequence[str], *, gate: xroot.Gate,
                  split: Optional[str] = None) -> Optional[Dict[str, Optional[list]]]:
    """Contours per scene from a shoreline archive (.tar.gz, one streamed pass) or an extracted folder
    (<dir>/<id>_shoreline.npy); None without --shoreline. A missing member or file is an empty list, except for
    the public split (T), where it is None (point D1 of author decisions R1, 9 Dec 2026: a T scene without its
    member is a stop, so a missing member must not look like an empty one; xview3.read_contour_members, and a
    gate-checked is_file for the folder form)."""
    if shoreline is None:
        return None
    p = gate.check(shoreline)
    strict = split == rule_v3.T_SPLIT
    if p.name.endswith(".tar.gz"):
        if strict:
            return xview3.read_contour_members(p, list(scene_ids), gate=gate)
        return xview3.read_contours_from_archive(p, list(scene_ids), gate=gate)
    out: Dict[str, Optional[list]] = {}
    for s in scene_ids:
        f = gate.check(p / xview3.contour_file_name(s))
        out[s] = None if strict and not f.is_file() else xview3.read_contour_file(f, gate=gate)
    return out


def record_scene(log_path: Path, scene_id: str, record: Mapping[str, object], *,
                 first: Callable[[str], None] = lambda scene_id: None) -> None:
    """Write one scene's detailed record under "g0x" / "scenes" / scene_id of the rule's JSON log
    (``update_log``: temporary file and os.replace, other keys kept). ``first(scene_id)`` runs under the log lock
    before that; when it raises, nothing is written."""
    rec = dict(record)

    def put(sec):
        first(scene_id)
        sec.setdefault("scenes", {})[scene_id] = rec

    update_log(log_path, put)


def _scene_text(scene_id: str, chk: SceneCheck, stops: Sequence[xg0x.G0XResult]) -> List[str]:
    state = ("NOT DECIDED" if chk.line is None else ("accepted (items 3 to 5 passed)" if chk.line["passed"]
                                                     else f"REPLACED (failed items {chk.line['failed_items']})"))
    text = [f"{scene_id}: {state}" + (f"; {chk.note}" if chk.note else "")]
    text.extend(f"    {xg0x.describe(r)}" for r in chk.results)
    for r in chk.results:
        if r.item != 8:
            continue
        shares = r.details.get("shares") or {}
        if shares:
            text.append("    item 8 shares (logged only): " + ", ".join(
                f"{k} {'n/a' if v is None else format(v, '.6g')}" for k, v in shares.items()))
        for band, b in r.details.get("bands", {}).items():
            if not b.get("max_valid_overflows_power"):
                continue
            if b["max_valid"] > xcfar.MAX_VALID_DB:
                how = (f"S-CFAR refuses valid values above {xcfar.MAX_VALID_DB:g} dB (the float16 maximum), so this "
                       "scene cannot be scored; check the decode and ask the author")
            else:
                how = (f"S-CFAR scores it through its exact log-domain path (valid values up to "
                       f"{xcfar.MAX_VALID_DB:g} dB); check the decode")
            text.append(f"    WARNING: {band} holds a valid value of {b['max_valid']} dB, above the float32 power "
                        f"range ({xview3.POWER_OVERFLOW_DB:.1f} dB): {how}")
    if stops:
        text.append(f"    STOP: {', '.join(xg0x.describe(r) for r in stops)}; ask the author before going on")
    return text


def run_scenes(root: Path, split: str, scene_ids: Sequence[str], *, gate: xroot.Gate, log_path: Path,
               trash_dir: Path, shoreline: Optional[Path] = None, vv_only: bool = False,
               threads: int = 1, first: Optional[Callable[[str], None]] = None) -> Tuple[int, str]:
    """Items 3 to 8 for each scene in order; one result line per decided scene; failed folders to the Trash.

    Each scene is logged as soon as it is checked, in this order: its detailed record goes into the
    "g0x" section of the rule's JSON log (``record_scene``, an atomic rewrite), then its line is
    appended to <root>/g0x_scene_results.jsonl, then a failed scene's folder is moved to the Trash (the
    record is rewritten with the outcome), then its block is appended to the summary file. A stop or a
    crash midway therefore never leaves a scene with a result line but no detailed record (a rerun
    skips every scene that has a line); at worst a scene has a record but no line, and a rerun checks
    it again and replaces the record. A scene whose items 3 to 5 cannot be decided gets a record but no
    line.

    A stop ends the run (author decision Q1 of 8 Dec 2026; rule section 0.2: "Where this rule says "stop"
    or "stop and ask the author", the analysis halts at that point"): the loop ends at the first scene
    whose check stops (``xg0x.stops`` not empty: item 6 / C-X1, the item 7 stop), or that has no scene
    folder, both extraction layouts (AmbiguousLayout) or items 3 to 5 that cannot be decided. A scene
    without a folder or with both layouts gets a record with no result line, no results and a "hold"
    reason (author decision R2 (1)), so it holds later runs (``held_in_order``) until it is checked
    again. The scenes after the stop are not checked (no record, no line, no block), and the end-of-run
    block names them as not checked because of the stop. ``first`` is that of ``record_scene``, for the
    record that comes before the line. Returns (exit code, every summary block of this run in order); the
    last block holds the counts."""
    root = Path(root)
    record_first = record_scene if first is None else partial(record_scene, first=first)
    title = f"G0-X scenes {split}"
    lines: List[dict] = []
    blocks: List[str] = []
    stop_any = False
    stop_at: Optional[str] = None
    try:
        contours = load_contours(shoreline, scene_ids, gate=gate, split=split)
    except xview3.ContourFormatError as e:
        return EXIT_STOP, write_summary(log_path, title, [f"STOP: the shoreline contours are in an unexpected form "
                                                          f"({e}); ask the author"])
    for sid in scene_ids:
        try:
            chk = check_scene(root, split, sid, gate=gate,
                              contours=None if contours is None else (contours.get(sid) or []),
                              vv_only=vv_only, threads=threads,
                              shoreline_missing=contours is not None and sid in contours and contours[sid] is None)
        except (SceneFolderMissing, AmbiguousLayout) as e:
            # author decision R2 (1): a record without a result line, so the scene holds the run (held_in_order)
            # until it is checked again with --scenes; nothing of the scene was read
            stop_any, stop_at = True, sid
            missing = isinstance(e, SceneFolderMissing)
            what = "no scene folder" if missing else "both extraction layouts"
            # review F2 of round 3: the re-check needs the folder back; a decided scene (a result line exists) whose
            # folder is gone is refused before run_scenes (author decision S1 (2), DEC11 decision 8), so only an
            # undecided scene gets here
            remedy = (" (its folder must be back in the data root first: from the Trash, or streamed again with "
                      "x_download.py --restream ID and the reason that applies)") if missing else ""
            record_first(log_path, sid, {"split": split, "checked_utc": _utc(), "results": [], "line": None,
                                         "hold": what, "note": f"{what} ({e}): nothing checked; the scene holds the "
                                                               f"run until it is checked again with --scenes{remedy}"})
            blocks.append(write_summary(log_path, f"{title}: {sid}", [
                f"STOP {sid}: {what} ({e}); nothing checked, no result line written; the record without a line holds "
                f"the run until the scene is checked again with --scenes{remedy}; ask the author"]))
            break
        record = {"split": split, "checked_utc": _utc(), "results": [r.to_dict() for r in chk.results],
                  "line": None, "note": chk.note}
        if xg0x.scene_decided(chk.results):
            line = xg0x.scene_result_line(sid, split, chk.results)
            chk.line = record["line"] = line
            if not line["passed"]:
                record["note"] = "items 3 to 5 failed: the scene folder is moved to the Trash after the line is written"
            record_first(log_path, sid, record)  # the record first: never a result line without a record
            xg0x.append_scene_result(root, line, gate=gate)
            lines.append(line)
            if not line["passed"]:
                chk.note = record["note"] = move_scene_to_trash(root, split, sid, trash_dir, gate=gate)
                record_scene(log_path, sid, record)
        else:
            record_first(log_path, sid, record)
        stops = xg0x.stops(chk.results)
        blocks.append(write_summary(log_path, f"{title}: {sid}", _scene_text(sid, chk, stops)))
        if stops or chk.line is None:  # rule section 0.2: the analysis halts at the stop
            stop_any, stop_at = True, sid
            break
    c = xg0x.summary_counts(lines)
    not_checked = list(scene_ids)[list(scene_ids).index(stop_at) + 1:] if stop_at is not None else []
    text = [f"{c['scenes']} scene line(s) written: {c['accepted']} accepted, {c['replaced']} replaced, "
            f"{c['stopping']} with a stopping check ({len(scene_ids)} scene(s) given"
            + (f", {len(not_checked)} not checked)" if not_checked else ")")]
    if stop_any:
        text.append(f"STOP: scene {stop_at} stops or was not decided (see its block above); ask the author")
    if not_checked:
        text.append(f"not checked because of the stop at {stop_at} (rule section 0.2): {', '.join(not_checked)}")
    if contours is None:
        text.append("note: no --shoreline given, so the alignment part of item 7 is pending for usable bathymetry")
    text.append("note: item 8 AK and no-sea unit counts and item 15 follow after contingent C2-X (phase-1 driver)")
    update_log(log_path, lambda sec: sec.setdefault("scenes", {}))  # the section exists after every run
    blocks.append(write_summary(log_path, f"{title}: end of run", text))
    return (EXIT_STOP if stop_any else EXIT_OK), "\n".join(blocks)


# ---------------------------------------------------------------- labels (items 10 to 14)


def item8_details_of(log_path: Path, scenes: Sequence[str]) -> Dict[str, dict]:
    """The details of the G0-X item 8 record of each scene given that has one with integer counts ("g0x" /
    "scenes" / ID / results, item 8); scenes without such a record are left out."""
    recs = (read_log(log_path).get(LOG_KEY, {}) or {}).get("scenes", {}) or {}
    out: Dict[str, dict] = {}
    for sid in scenes:
        r8 = [r for r in (recs.get(sid) or {}).get("results", []) if isinstance(r, Mapping) and r.get("item") == 8]
        details = (r8[-1].get("details") or {}) if r8 else {}
        if isinstance(details.get("counts"), Mapping):
            out[sid] = dict(details)
    return out


def item8_counts_of(log_path: Path, scenes: Sequence[str]) -> Dict[str, dict]:
    """The integer counts that G0-X item 8 logged for each scene given ("g0x" / "scenes" / ID / results,
    item 8, details "counts"). Refused if a scene has no item-8 record or its record holds no counts."""
    details = item8_details_of(log_path, scenes)
    out = {sid: dict(details[sid]["counts"]) for sid in scenes if sid in details}
    missing = [sid for sid in scenes if sid not in details]
    if missing:
        raise Refused(f"G0-X item 8 counts missing for accepted scene(s) {missing}: run the scenes subcommand "
                      f"(rule version 4.0) for them first")
    return out


def s_vh_record(log_path: Path, accepted: Sequence[str]) -> dict:
    """s_VH of C2-X (ANALYSIS_RULE_v4.md section 3, [A3]) pooled over the accepted D scenes from their
    item-8 counts (``xmask.vh_clip0_share``): {"n_45", "n_valid", "s_VH", "v2_admissible", "per_scene",
    "level_db", "scenes", ...}. Label-free; refused if a scene lacks its counts or n_vh_le_45 (a scene
    checked under contingent C1, where s_VH is not computed)."""
    counts = item8_counts_of(log_path, accepted)
    try:
        r = xmask.vh_clip0_share({sid: counts[sid] for sid in accepted})
    except ValueError as e:
        raise Refused(f"s_VH cannot be computed from the item-8 counts ({e})") from None
    return dict(r, scenes=list(accepted), rule_version=rule_v4.RULE_VERSION,
                note="label-free (G0-X item 8 counts); computed and logged before the validation label file is parsed")


def check_c1_records(log_path: Path, accepted: Sequence[str], vv_only: bool) -> None:
    """Refused unless every accepted scene has an item-8 record (with counts) whose "c1" flag matches the
    run: with vv_only (contingent C1) every record must say c1 True (no VH band read), without it none
    may. A labels run therefore decodes the scenes for items 12 to 14 with the validity they were checked
    with, and s_VH is skipped only when the scenes were checked under C1 (rule section 3 [A3]: "Under
    contingent C1, V2 is unavailable and s_VH is not computed")."""
    details = item8_details_of(log_path, accepted)
    missing = [s for s in accepted if s not in details]
    if missing:
        raise Refused(f"G0-X item 8 counts missing for accepted scene(s) {missing}: run the scenes subcommand "
                      f"(rule version 4.0) for them first")
    wrong = [s for s in accepted if details[s].get("c1") is not bool(vv_only)]
    if wrong:
        how = "with VH (not under contingent C1)" if vv_only else "VV only (under contingent C1)"
        raise Refused(f"{'--vv-only' if vv_only else 'a run without --vv-only'} on scene(s) checked {how}: {wrong}; "
                      f"the label file is not read")


def _same_s_vh(a: Mapping[str, object], b: Mapping[str, object]) -> bool:
    keys = S_VH_FIELDS + ("scenes", "per_scene", "level_db")
    return all(xg0x.jsonable(a.get(k)) == xg0x.jsonable(b.get(k)) for k in keys)


def _record_s_vh_stop(log_path: Path, split: str, accepted: Sequence[str], label_file: Path, rec: Mapping[str, object],
                      old: Mapping[str, object], binding: Optional["LabelsBinding"] = None) -> None:
    """The labels record of an s_VH mismatch (DEC11 decision 7): one stopping result of item 8 (check S_VH_KEY) with
    the recomputed and the logged values, and the replaced labels record (without its own "previous"); the binding
    fields of a command-line run (INTERFACES.md section 20.8) when given."""
    keys = ("n_45", "n_valid", "s_VH", "scenes")
    r = xg0x.G0XResult(8, False, "stop", {
        "reason": "s_VH recomputed from the item-8 counts differs from the record logged before",
        "recomputed": {k: rec.get(k) for k in keys}, "logged": {k: old.get(k) for k in keys}}, check=S_VH_KEY)
    stop = {"checked_utc": _utc(), "accepted": list(accepted), "label_file": Path(label_file).name,
            "results": [r.to_dict()]}
    if binding is not None:
        stop.update(binding.fields)

    def put(sec):
        labels = sec.setdefault("labels", {})
        before = labels.get(split)
        stop["previous"] = ({k: v for k, v in before.items() if k != "previous"} if isinstance(before, Mapping)
                            else before)
        labels[split] = stop

    update_log(log_path, put)


# ---------------------------------------------------------------- the label-tool binding (code round R4a)
# INTERFACES.md sections 20.8, 20.9 and 20.16 (DEC22 items 5, 7, 8, 12 and 13; QA3, QA11 (b), QA12): a labels run
# of the command line is bound to the latest passing item 9 record of its label file and, for the public split, to
# the phase-1 D order and the complete T seal of the project P; the public labels record is write-once, with one
# re-run path after a fix. The stops (A1 to A3, exit 4) are reported before every refusal (B1 to B6, exit 2), and
# nothing is parsed or written to the G0-X log before they pass.


@dataclass(frozen=True)
class LabelsBinding:
    """What a bound labels run adds to its record (``fields``: label_file_sha256, item9_checked_utc,
    gate_report_sha256, and for the public split t_read_only_index, t_read_only_utc, t_generation,
    deviations_last_entry, p2_env, label_tool_hashes (the two files of the label tool, which the s0.3 guard compares),
    and from the read of the label file on label_read_index and earlier_label_reads),
    whether the record is write-once (public) with the record the write expects to find (``expected``, None for the
    first record), the re-run options ({"trigger", "fix"}) of a re-run (None otherwise), ``notes``, the lines to
    print before the run, and for the public split ``unchanged``, which says whether the logs are still those the
    checks read, and ``project``, the folder P whose DEVIATIONS.md is read again when the record is written."""

    fields: Mapping[str, object]
    write_once: bool = False
    expected: Optional[Mapping[str, object]] = None
    rerun: Optional[Mapping[str, str]] = None
    notes: Tuple[str, ...] = ()
    unchanged: Optional[Callable[[], bool]] = None
    project: Optional[Path] = None


def _utc_ok(value) -> bool:
    return isinstance(value, str) and bool(_UTC_RE.match(value))


def _plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cache_project() -> Path:
    """The project P of a labels run (INTERFACES.md section 20.8) when main() is given none: xp2run.cache_project()
    (section 20.3), imported at call time (code round R4a; xp2run imports the script modules at call time too, M17).
    A refusal of it, or no xp2run, is a refusal here."""
    try:
        from sarscreen import xp2run
    except ImportError:
        raise Refused("the project folder of the T caches cannot be named: sarscreen.xp2run (code round R4a) is "
                      "not available; nothing is parsed or written") from None
    try:
        return Path(xp2run.cache_project())
    except (xrun.RunRefused, xrun.ProjectPathRefused, xroot.DataAccessRefused) as e:
        raise Refused(f"the project folder of the T caches: {xrun.scrub_text(str(e))}; nothing is parsed or "
                      f"written") from None


def _gate_report_sha(gate: xroot.Gate, project) -> str:
    """SHA-256 of the gate report (x_phase1._gate_sha): "junit_sha256" of the real read gate; for a synthetic gate
    (tests only) the SHA-256 of <P>/logs/x_synthetic_tests.xml (``project`` a function giving P)."""
    try:
        if gate.real:
            return xrun.gate_report_sha256(dict(gate.record))
        return xrun.gate_report_sha256(None, report=Path(project()) / GATE_REPORT_REL)
    except (xrun.RunRefused, FileNotFoundError, IsADirectoryError) as e:
        raise Refused(f"no gate report SHA-256 for the labels record ({type(e).__name__}); nothing is parsed or "
                      f"written") from None


def _g0x_of(data) -> Mapping:
    sec = data.get(LOG_KEY) if isinstance(data, Mapping) else None
    if sec is None:
        return {}
    if not isinstance(sec, Mapping):
        raise Refused(f"the {LOG_KEY} section of the G0-X log is not a JSON object; nothing is read or written")
    return sec


def _labels_of(data) -> Mapping:
    labels = _g0x_of(data).get("labels")
    if labels is None:
        return {}
    if not isinstance(labels, Mapping):
        raise Refused("the labels section of the G0-X log is not a JSON object; nothing is read or written")
    return labels


def _section_of(data, name: str) -> Mapping:
    sec = data.get(name) if isinstance(data, Mapping) else None
    if sec is None:
        return {}
    if not isinstance(sec, Mapping):
        raise Refused(f"the {name} section of the G0-X log is not a JSON object; nothing is read or written")
    return sec


def _record_stops(rec, split: str) -> List[Mapping]:
    """The stopping results of a labels record; a record not in the expected form is a refusal, never "no stop"."""
    results = rec.get("results") if isinstance(rec, Mapping) else None
    if not (isinstance(results, list) and all(isinstance(r, Mapping) for r in results)):
        raise Refused(f"the {split} labels record of the G0-X log is not in the expected form; nothing is read or "
                      f"written")
    return [r for r in results if r.get("consequence") in xg0x.STOP_CONSEQUENCES]


def public_label_reads(data) -> List[Tuple[int, Mapping]]:
    """(index, record) of every label_read record of "g0x" / READS_KEY / "public" of the T log ``data``, in order:
    the reads of the public label file by bound runs, whether or not a labels record followed. A list that is not in
    the expected form is a refusal, never "no read"."""
    def bad():
        return Refused(f"the {READS_KEY} section of the G0-X log is not in the expected form: ask the author; nothing "
                       f"is read or written")

    reads = _g0x_of(data).get(READS_KEY)
    if reads is None:
        return []
    entries = reads.get(rule_v3.T_SPLIT, []) if isinstance(reads, Mapping) else None
    if not isinstance(entries, list):
        raise bad()
    out = []
    for i, e in enumerate(entries):
        kind = e.get("kind") if isinstance(e, Mapping) else None
        if kind == LABEL_READ_KIND and _utc_ok(e.get("utc")) and _plain_int(e.get("t_read_only_index")) and _utc_ok(
                e.get("t_read_only_utc")) and _SHA256_RE.match(str(e.get("gate_report_sha256"))):
            out.append((i, e))
        elif kind != LABEL_READ_END_KIND:
            raise bad()
    return out


def public_labels_read(data) -> bool:
    """Whether the public label file has been read: the T log ``data`` holds a public labels record or a label_read
    record. A read counts like the record for everything phase 2 refuses once the labels are known (cache writes,
    re-checks of T scenes; INTERFACES.md section 20.8); a section out of form is a refusal."""
    return _labels_of(data).get(rule_v3.T_SPLIT) is not None or bool(public_label_reads(data))


def _result_name(r: Mapping) -> str:
    return f"item {r.get('item')}" + (f" ({r.get('check')})" if r.get("check") else "")


def labels_held(split: str, states, order: Sequence[str], data: Mapping, *, rerun_asked: bool) -> Optional[str]:
    """The stops of INTERFACES.md section 20.8 that hold a labels run (exit 4), in this order, or None: A1 (public)
    an open driver hold of the phase2 section (x_tcachelist.phase2_open_holds); A2 (public) a received T scene
    streamed again for reason cache that no passing t_raster_check entry releases yet
    (x_download.pending_t_restreams, QA11 (b), DEC22 item 8); A3 an existing labels record of the split with a
    stopping result, unless the run asks for the public re-run path (``rerun_asked``: both re-run options given); an
    item 10 stop has no re-run path (DEC22 item 12). ``data`` is the JSON object of the split's G0-X log."""
    if split == rule_v3.T_SPLIT:
        phase2 = _section_of(data, "phase2")
        holds = x_tcachelist.phase2_open_holds(phase2)
        if holds:
            return (f"{len(holds)} open phase-2 hold(s) in the phase2 section of the T log (first: phase2 event "
                    f"{holds[0]}): the public label file waits until the hold is released (x_phase2.py release); "
                    f"nothing is read or written")
        pending = x_download.pending_t_restreams(states, received_in_order(states, order), phase2)
        if pending:
            return (f"{x_download.restream_pending_text(pending, 'the public label file')}; nothing is read or "
                    f"written")
    rec = _labels_of(data).get(split)
    if rec is None:
        return None
    stops = _record_stops(rec, split)
    if not stops:
        return None
    item10 = any(r.get("item") == 10 for r in stops)
    if split == rule_v3.T_SPLIT and rerun_asked and not item10:
        return None  # the re-run path (INTERFACES.md section 20.16): its conditions are refusals (labels_binding)
    if item10:
        tail = "an item 10 stop has no re-run path (DEC22 item 12): ask the author"
    elif split == rule_v3.T_SPLIT:
        tail = ("ask the author; after a fix the public labels run again only with --rerun-after-fix REF and "
                "--trigger item13 | label_join | t_rerun:<N> (INTERFACES.md section 20.16, DEC22 item 12)")
    else:
        tail = "ask the author"
    return (f"the {split} labels record holds a stopping result ({', '.join(_result_name(r) for r in stops)}); "
            f"{tail}; nothing is read or written")


def _deviation_numbers(project: Path) -> List[int]:
    dev = xrun.guard_path(Path(project) / DEVIATIONS_NAME, DEVIATIONS_NAME)
    text = dev.read_text(encoding="utf-8") if dev.is_file() else ""
    return x_tcachelist.deviation_entry_numbers(text)


def _rerun_checks(existing: Optional[Mapping], spent: Sequence[Mapping], phase2: Mapping, project: Path,
                  trigger: str, fix: str, gate_sha: str, r_index: int, ro: Mapping, numbers: Sequence[int]) -> None:
    """The re-run path of INTERFACES.md section 20.16 (refused unless every condition holds) for the public labels
    record that exists (``existing``) and for the reads of the label file made under another T seal than the latest
    one (``spent``: label_read records, which count like a labels record). What the re-run answers is the one of
    them with the latest seal; everything is dated by the order of the phase2 events, not by the clock. The fix
    reference names a stale_reason record or a DEVIATIONS entry that postdates that seal
    (x_tcachelist.fix_ref_problems; a stale_reason reference only ever passes with t_rerun:<N>, since
    t_seal_problems, checked before, refuses a seal with a stale_reason record after it); item13 and label_join need
    the matching stopping result in the existing record and no t_read_only record later than its seal; t_rerun:<N>
    names the t_rerun record N, later than the seal of what the re-run answers, of the generation the latest
    t_read_only seals, with this fix, and is needed whenever a later seal exists. An item 13 or label_join stop of the
    existing record is answered, whatever the trigger and whatever came first, the t_rerun record or the labels
    record, by a DEVIATIONS entry later than the last one at that record (its deviations_last_entry; DEC23 item 2,
    sheet S6 R22). The gate report SHA-256 differs from that of every earlier labels record (the first one and the one
    replaced) and spent read."""
    nothing = "nothing is parsed or written"
    if existing is not None and not (_utc_ok(existing.get("checked_utc"))
                                     and _plain_int(existing.get("t_read_only_index"))
                                     and _utc_ok(existing.get("t_read_only_utc"))):
        raise Refused(f"the existing public labels record holds no seal fields (checked_utc, t_read_only_index, "
                      f"t_read_only_utc), so the re-run cannot be dated: ask the author; {nothing}")
    if existing is None and trigger in TRIGGER_STOPS:
        raise Refused(f"--trigger {trigger} answers a stopping result of the public labels record, and there is none: "
                      f"the label file was read under an earlier T seal without a record, so the re-run needs "
                      f"--trigger t_rerun:<N>; {nothing}")
    base = max(([] if existing is None else [existing]) + list(spent), key=lambda r: r["t_read_only_index"])
    what, b_index = "the existing public labels record", base["t_read_only_index"]
    b_utc = base.get("checked_utc")
    if base is not existing:
        what, b_utc = f"the label read of {base['utc']}", base["utc"]
    ev = phase2.get("events") if isinstance(phase2.get("events"), list) else []
    sealed = ev[b_index] if 0 <= b_index < len(ev) and isinstance(ev[b_index], Mapping) else {}
    floor = sealed.get("deviations_last_entry") if sealed.get("kind") == "t_read_only" else None
    if not (_plain_int(floor) and floor >= 0):
        raise Refused(f"the t_read_only record of {what} (phase2 event {b_index}) holds no deviations_last_entry, so "
                      f"the fix reference cannot be dated (DEC22 item 12); {nothing}")
    problems = x_tcachelist.fix_ref_problems(phase2, fix, sealed_utc=base["t_read_only_utc"], deviations_floor=floor,
                                             deviation_numbers=list(numbers))
    if problems:
        raise Refused(f"--rerun-after-fix {fix}: {'; '.join(problems)} (DEC22 item 12); {nothing}")
    record_stops = [] if existing is None else _record_stops(existing, "public")
    stops = {(r.get("item"), r.get("check") or "") for r in record_stops}
    if trigger in TRIGGER_STOPS:
        item, check = TRIGGER_STOPS[trigger]
        if (item, check) not in stops:
            raise Refused(f"--trigger {trigger} needs the matching stopping result (item {item}"
                          f"{' (' + check + ')' if check else ''}) in the existing public labels record; {nothing}")
        if b_index != r_index:
            raise Refused(f"a t_read_only record (phase2 event {r_index}) is later than the seal of {what}: the "
                          f"re-run needs --trigger t_rerun:<N>, N the t_rerun record of the T re-run (DEC22 item 5); "
                          f"{nothing}")
    else:
        n = int(_T_RERUN_TRIGGER_RE.match(trigger).group(1))
        e = ev[n] if n < len(ev) and isinstance(ev[n], Mapping) else {}
        if e.get("kind") != x_tcachelist.RERUN_KIND:
            raise Refused(f"phase2 event {n} is not a t_rerun record (--trigger t_rerun:<N>); {nothing}")
        if not (_utc_ok(e.get("utc")) and n > b_index and r_index > b_index):
            raise Refused(f"the t_rerun record at phase2 event {n} is not later than {what} ({b_utc}) and its seal "
                          f"(DEC22 item 5); {nothing}")
        if not (_plain_int(e.get("generation")) and e.get("generation") == ro.get("generation")):
            raise Refused(f"the t_rerun record at phase2 event {n} is not of the generation the latest t_read_only "
                          f"record seals (phase2 event {r_index}, generation {ro.get('generation')}); {nothing}")
        if e.get("fix") != fix:
            raise Refused(f"--rerun-after-fix {fix} differs from the fix of the t_rerun record at phase2 event {n} "
                          f"({e.get('fix')}); {nothing}")
    if stops & set(TRIGGER_STOPS.values()):
        last, (form, entry) = existing.get("deviations_last_entry"), x_tcachelist.parse_fix_ref(fix)
        if not (_plain_int(last) and last >= 0):
            raise Refused(f"the existing public labels record holds no deviations_last_entry, so no entry can be said "
                          f"to answer its stop: ask the author; {nothing}")
        if form != "deviations":
            raise Refused(f"--rerun-after-fix {fix}: the fix of a stop of the public labels is a DEVIATIONS entry of "
                          f"its own (DEC23 item 2); {nothing}")
        if entry <= last:
            raise Refused(f"--rerun-after-fix {fix}: DEVIATIONS entry {entry} does not postdate the public labels "
                          f"record it answers (last entry {last}): the fix of a stop has an entry of its own, written "
                          f"after the stop (DEC22 item 12, DEC23 item 2); {nothing}")
    chain, node = list(spent), existing
    while isinstance(node, Mapping):
        chain.append(node)
        node = node.get("previous")
    if gate_sha in [r.get("gate_report_sha256") for r in chain]:
        raise Refused(f"the gate report SHA-256 equals that of an earlier public labels record (the first one or "
                      f"the one replaced) or of an earlier read of the label file under another T seal: a re-run "
                      f"needs a new gate, the fixed code tested again (INTERFACES.md section 20.16); {nothing}")


def _refuse_superseded_caches(phase2: Mapping) -> None:
    """Refuse every form of a public labels run (the first, item13, label_join, t_rerun:<N>) when a producing module
    other than the two files of the label tool changed since the latest T seal (sheet S6 R21; DEC23 item 10): the s0.3
    guard would refuse the sealed caches (t_caches_stale), so the labels would be read for nothing. A T log without a
    seal is refused by the seal check."""
    found = x_tcachelist.latest_t_read_only(phase2)
    if found is None:
        return
    r_index, ro = found
    try:
        made_by = ro.get("producer_hashes")
        changed = xrun.stale_modules(made_by) if isinstance(made_by, Mapping) and made_by else None
    except ValueError:  # a name that is no producing file
        changed = None
    nothing = "nothing is parsed or written"
    if changed is None:
        raise Refused(f"the latest t_read_only record (phase2 event {r_index}) holds no producer_hashes, so nothing "
                      f"says which code made the sealed caches; {nothing}")
    stale = [m for m in changed if m not in xguard.LABEL_TOOL_FILES]
    if stale:
        raise Refused(f"{', '.join(stale)} changed since the T seal (phase2 event {r_index}): the public labels are "
                      f"read over caches of the present code, or after a fix of the label tool alone (DEC23 item 10), "
                      f"and the s0.3 guard would refuse these; x_phase2.py verify names the way out; {nothing}")


def _p2_env_of(phase2: Mapping, r_index: int, since: Sequence[str]) -> Optional[dict]:
    """{"index", "utc"} of the latest p2_env event with before "labels" (DEC22 item 9), or None unless it was written
    for this run: after the latest seal (``r_index``) and later than every time of ``since`` (the replaced labels
    record and the earlier reads of the label file)."""
    ev = phase2.get("events") if isinstance(phase2.get("events"), list) else []
    for i in range(len(ev) - 1, r_index, -1):
        e = ev[i]
        if isinstance(e, Mapping) and e.get("kind") == "p2_env" and e.get("before") == "labels":
            ok = _utc_ok(e.get("utc")) and all(_utc_ok(t) and e["utc"] > t for t in since)
            return {"index": i, "utc": e["utc"]} if ok else None
    return None


def labels_binding(split: str, label_file: Path, accepted: Sequence[str], *, gate: xroot.Gate, data: Mapping,
                   project, unchanged: Callable[[], bool], rerun_after_fix: Optional[str] = None,
                   trigger: Optional[str] = None) -> LabelsBinding:
    """The refusals of INTERFACES.md section 20.8 (exit 2, nothing parsed or written), after the stops of
    ``labels_held``: the re-run options together, for the public split only, the trigger and the fix reference in
    their forms; B1 the label file named as rule_v3.LABEL_FILES names it; (public) the sealed T caches made by the
    present code (``_refuse_superseded_caches``), before the label file is opened; B2 its SHA-256 that of the latest
    passing item 9 record of label/<split> (``item9_bound_problem``); B3 (validation) no phase-1 remove_d record; B4
    (public) the complete T seal over the accepted T and the phase-1 D order (x_tcachelist.t_seal_problems under the
    project P), sealed before this run (DEC22 item 5), and a DEVIATIONS.md with numbered entries under P; B5
    (public) write-once, a second record only on the re-run path of section 20.16, which is needed too once the
    label file was read under an earlier seal (a read under the latest seal that left no record may be made again as
    it was); B6 (public) a guard_open record refuses unless a labels record is run again on that path. ``data`` is
    the JSON object of the split's G0-X log, ``project`` a function giving P (called only when needed) and
    ``unchanged`` one that says whether ``data`` and the downloader states the stops were judged on are still the
    ones on disk (asked by ``_log_label_read``). Returns the binding of the record."""
    nothing = "nothing is parsed or written"
    public = split == rule_v3.T_SPLIT
    if (rerun_after_fix is None) != (trigger is None):
        raise Refused(f"--rerun-after-fix and --trigger go together (one without the other is refused; INTERFACES.md "
                      f"section 20.16); {nothing}")
    rerun = rerun_after_fix is not None
    if rerun and not public:
        raise Refused(f"--rerun-after-fix and --trigger are for the public labels only (DEC22 items 5 and 12); "
                      f"{nothing}")
    if rerun and not (trigger in RERUN_TRIGGERS or _T_RERUN_TRIGGER_RE.match(trigger)):
        raise Refused(f"--trigger is item13, label_join or t_rerun:<N> (N the phase2 event index of a t_rerun "
                      f"record; a fix of the T caches reaches the labels through a T re-run; INTERFACES.md section "
                      f"20.16); {nothing}")
    if rerun:
        try:
            x_tcachelist.parse_fix_ref(rerun_after_fix)
        except ValueError as e:  # its message names the two forms, never the value
            raise Refused(f"--rerun-after-fix: {e} (INTERFACES.md section 20.16); {nothing}") from None
    want = rule_v3.LABEL_FILES[split]
    name = Path(label_file).name
    if name != want:
        raise Refused(f"the {split} label file must be named {want} (rule_v3.LABEL_FILES), not {name}; {nothing}")
    tool = None
    if public:
        _refuse_superseded_caches(_section_of(data, "phase2"))
        tool = xrun.module_hashes(xguard.LABEL_TOOL_FILES)  # before the seal is hashed again, which takes minutes
    problem = item9_bound_problem(data, "label", split, gate.check(label_file))
    if problem:
        raise Refused(f"{problem}; {nothing} (DEC22 item 13)")
    rec9 = latest_item9(data, "label", split)
    if not _utc_ok(rec9.get("checked_utc")):
        raise Refused(f"the latest item 9 record of label/{split} has no time (checked_utc); {nothing}")
    resolved: List[Path] = []

    def proj() -> Path:
        if not resolved:
            resolved.append(Path(project()))
        return resolved[0]

    if not public:
        if _section_of(data, "phase1").get("remove_d") is not None:
            raise Refused(f"the validation labels are refused once the phase-1 remove_d record exists (D is removed "
                          f"after phase 1); {nothing}")
        return LabelsBinding({"label_file_sha256": rec9["details"]["sha256"],
                              "item9_checked_utc": rec9["checked_utc"],
                              "gate_report_sha256": _gate_report_sha(gate, proj)})
    phase1 = _section_of(read_log(default_log(rule_v3.D_SPLIT)), "phase1")
    d_sets = phase1.get("d_sets")
    d_order = d_sets.get("D") if isinstance(d_sets, Mapping) else None
    if not (isinstance(d_order, list) and d_order and all(isinstance(s, str) for s in d_order)):
        raise Refused(f"the phase-1 D order (the d_sets record of the phase1 section of the validation log) is "
                      f"missing or not a list of scene IDs, and the T seal covers it (DEC22 item 7); {nothing}")
    phase2 = _section_of(data, "phase2")
    try:
        problems = x_tcachelist.t_seal_problems(proj(), phase2, t_order=list(accepted), d_order=list(d_order))
    except (x_cachelist.RealProjectRefused, TypeError, ValueError) as e:
        raise Refused(f"the T seal cannot be checked ({xrun.scrub_text(str(e))}); {nothing}") from None
    if problems:
        raise Refused(f"the public labels need the complete T seal (DEC22 items 5 and 7): {'; '.join(problems)}; "
                      f"{nothing}")
    r_index, ro = x_tcachelist.latest_t_read_only(phase2)
    if not (_utc_ok(ro.get("utc")) and ro["utc"] < _utc()):
        raise Refused(f"the latest t_read_only record (phase2 event {r_index}, {ro.get('utc')}) is not earlier than "
                      f"this run: the labels record must be later than the seal (DEC22 item 5); {nothing}")
    gate_sha = _gate_report_sha(gate, proj)
    numbers = _deviation_numbers(proj())
    if not numbers:
        raise Refused(f"{DEVIATIONS_NAME} of the project has no numbered entry, and the labels record keeps the number "
                      f"of the last one (a later fix is dated by it; DEC22 item 12); {nothing}")
    existing = _labels_of(data).get(split)
    reads = [r for _, r in public_label_reads(data)]
    spent = [r for r in reads if r["t_read_only_index"] != r_index]  # under another seal: they count as a record
    if existing is None and not spent and rerun:
        raise Refused(f"--rerun-after-fix and --trigger re-run an existing public labels record, and there is none"
                      f"{' (a run that ended without a record is made again without them)' if reads else ''}; "
                      f"{nothing}")
    if existing is not None and not rerun:
        raise Refused(f"the public labels record is write-once (DEC22 items 5 and 12): a second record only with "
                      f"--rerun-after-fix REF and --trigger item13 | label_join | t_rerun:<N> under a new gate "
                      f"(INTERFACES.md section 20.16); {nothing}")
    if spent and not rerun:
        raise Refused(f"the public label file was read before under another T seal (phase2 event "
                      f"{spent[-1]['t_read_only_index']}, at {spent[-1]['utc']}), without a labels record: after a T "
                      f"re-run it is read again only with --rerun-after-fix REF and --trigger t_rerun:<N> under a new "
                      f"gate (DEC22 item 5, INTERFACES.md section 20.16); {nothing}")
    if existing is not None:
        _record_stops(existing, split)  # the form, before any field is read
    elif phase2.get("guard_open") not in (None, {}):
        raise Refused(f"the guard is open (guard_open in the phase2 section): the public labels are refused unless "
                      f"re-run after a fix (INTERFACES.md section 20.8 B6, section 20.16); {nothing}")
    if rerun:
        _rerun_checks(existing, spent, phase2, proj(), trigger, rerun_after_fix, gate_sha, r_index, ro, numbers)
    p2_env = _p2_env_of(phase2, r_index, ([] if existing is None else [existing["checked_utc"]])
                        + [r["utc"] for r in reads])
    return LabelsBinding(
        {"label_file_sha256": rec9["details"]["sha256"], "item9_checked_utc": rec9["checked_utc"],
         "gate_report_sha256": gate_sha, "t_read_only_index": r_index, "t_read_only_utc": ro["utc"],
         "t_generation": ro.get("generation"), "deviations_last_entry": max(numbers), "p2_env": p2_env,
         "label_tool_hashes": tool},
        write_once=True, expected=None if existing is None else dict(existing),
        rerun=None if not rerun else {"trigger": trigger, "fix": rerun_after_fix},
        notes=() if p2_env else (NO_P2_ENV_TEXT,), unchanged=unchanged, project=proj())


def _refuse_another_record(sec: Mapping, split: str, binding: LabelsBinding) -> None:
    """Under the log lock, before a write-once labels run reads the label file and again before it writes: the labels
    record of the split is the one the binding checked (none, or the record it re-runs); otherwise refused."""
    if json.dumps(_labels_of({LOG_KEY: sec}).get(split), sort_keys=True) != json.dumps(binding.expected,
                                                                                       sort_keys=True):
        raise Refused(f"the {split} labels record is write-once and was written by another run while this one was "
                      f"going on; it is not replaced (nothing is written)")


def _log_label_read(log_path: Path, split: str, label_file: Path, binding: LabelsBinding) -> LabelsBinding:
    """The label_read record of a write-once run, appended under the log lock before the label file is parsed, so no
    way the run can end (an error, a Ctrl-C, a kill) hides that the labels were read. The checks of the run read the
    logs before the sealed T caches were hashed again, which takes minutes: when the G0-X log or the downloader states
    are not the same any more (``binding.unchanged``: another tool logged a stop, a re-stream, a T re-run, a label
    read ...), the run is refused and nothing is parsed. Returns the binding with the index of the record
    (label_read_index) and the earlier reads that no labels record names yet (earlier_label_reads)."""
    read = {k: binding.fields[k] for k in ("label_file_sha256", "gate_report_sha256", "t_read_only_index",
                                           "t_read_only_utc", "t_generation", "deviations_last_entry")}
    read.update(kind=LABEL_READ_KIND, utc=_utc(), label_file=Path(label_file).name,
                rerun=None if binding.rerun is None else dict(binding.rerun))
    out: dict = {}

    def put(sec):
        _refuse_another_record(sec, split, binding)
        if not binding.unchanged():
            raise Refused(f"the {split} G0-X log or the downloader logs changed after the checks of this run (another "
                          f"tool wrote to them): give the same command again, so that its checks see the new records; "
                          f"nothing is parsed or written")
        before = [i for i, _ in public_label_reads({LOG_KEY: sec})]
        named = (binding.expected or {}).get("label_read_index")
        entries = sec.setdefault(READS_KEY, {}).setdefault(split, [])
        out.update(label_read_index=len(entries),
                   earlier_label_reads=[i for i in before if not _plain_int(named) or i > named])
        entries.append(read)

    update_log(log_path, put)
    return replace(binding, fields=dict(binding.fields, **out))


def _log_read_ended(log_path: Path, split: str, binding: LabelsBinding, e: BaseException
                    ) -> Tuple[Optional[bool], List[str]]:
    """A label_read_ended record for a run that ended after its read without a labels record: its reason
    (interrupted, refused or internal_error) and the error class, not the message (it may repeat a label value).
    Returns whether the labels record of the run is in the log (no label_read_ended then), None when the log could
    not be looked at, and the names of the stopping results of that record. A log that cannot be written changes
    nothing: the label_read record stands by itself."""
    reason = ("interrupted" if isinstance(e, KeyboardInterrupt) else
              "refused" if isinstance(e, (Refused, xroot.DataAccessRefused)) else "internal_error")
    index = binding.fields["label_read_index"]
    written: List[bool] = []
    stops: List[str] = []

    def put(sec):
        rec = _labels_of({LOG_KEY: sec}).get(split)
        if isinstance(rec, Mapping) and rec.get("label_read_index") == index:
            stops.extend(_result_name(r) for r in _record_stops(rec, split))
            written.append(True)
            return
        written.append(False)
        sec[READS_KEY][split].append({"kind": LABEL_READ_END_KIND, "utc": _utc(), "read_index": index,
                                      "reason": reason, "error_type": type(e).__name__})

    try:
        update_log(log_path, put)
    except (Exception, KeyboardInterrupt):  # noqa: BLE001  (the end of the run itself is reported by the caller)
        pass
    return (written[0] if written else None), stops


def _after_the_seal(data: Mapping, r_index: int) -> Optional[str]:
    """A note when the phase2 section got a record that ends the seal at ``r_index`` while the labels run went on (the
    labels record stays, bound to its seal), or None."""
    ev = _section_of(data, "phase2").get("events")
    for i, e in enumerate(ev if isinstance(ev, list) else []):
        kind = e.get("kind") if i > r_index and isinstance(e, Mapping) else None
        if kind in x_tcachelist.LATER_KINDS or kind == x_tcachelist.READ_ONLY_KIND:
            return (f"note: phase2 event {i} ({kind}) came after the T seal of this labels record (phase2 event "
                    f"{r_index}): once T is sealed again the public labels are run again with --trigger t_rerun:<N> "
                    f"(DEC22 item 5)")
    return None


def _label_file_unchanged(split: str, label_file: Path, binding: LabelsBinding, *, gate: xroot.Gate) -> None:
    """After the parse of a bound run (an item 10 stop of the parse included): the label file hashed again must still
    have the SHA-256 the binding checked, so the label_file_sha256 of the permanent record is that of the bytes
    parsed. A difference, or a file that is gone or cannot be read, is a refusal and no labels record is written."""
    p = gate.check(label_file)
    want = binding.fields["label_file_sha256"]
    got, problem = _sha256_or_problem(p)
    if got != want:
        what = problem or f"has SHA-256 {got} after the parse, {want} before it"
        raise Refused(f"the {split} label file {p.name} changed while it was read ({what}); no labels record is "
                      f"written")


def _put_labels(log_path: Path, split: str, rec: Mapping[str, object], binding: Optional[LabelsBinding]) -> dict:
    """Write the labels record of the split; returns the log as written. A write-once record (public, bound) is
    written only while the record found under the log lock is the one the binding checked (_refuse_another_record), and
    its deviations_last_entry is read again now, never below that of the checks: an entry written while the run went
    on, before any stop of it was known, is no fix of that stop (INTERFACES.md section 20.16)."""
    def put(sec):
        new = rec
        labels = sec.setdefault("labels", {})
        if not isinstance(labels, dict):
            raise Refused("the labels section of the G0-X log is not a JSON object; nothing is written")
        if binding is not None and binding.write_once:
            _refuse_another_record(sec, split, binding)
            new = dict(rec, deviations_last_entry=max([rec["deviations_last_entry"]]
                                                      + _deviation_numbers(binding.project)))
        labels[split] = new

    return update_log(log_path, put)


def run_labels(root: Path, split: str, label_file: Path, accepted: Sequence[str], manifest_ids: Sequence[str], *,
               gate: xroot.Gate, log_path: Path, vv_only: bool = False, threads: int = 1,
               stopped: Sequence[str] = (), t_end: Optional[str] = None,
               binding: Optional[LabelsBinding] = None) -> Tuple[int, str]:
    """Items 10 and 11 on the label file, the join check and items 12 to 14 over the accepted scenes.

    stopped: received scenes of the split that hold the run (``held_in_order``: a latest G0-X line that
    stops, or a latest record without a line); if any, nothing is read and the run exits 4 (rule section
    0.2: the analysis halts at a stop), before any other refusal (author decision R1 (a), 8 Dec 2026).

    For the validation split, accepted must be the complete D (D_SIZE scenes, ``complete_d``); for the
    public split, a complete T (T_MIN to T_SIZE distinct scenes, ``complete_t``, author decision Q2 of
    8 Dec 2026; t_end, how T ended, goes into the labels record); otherwise the run is refused before
    anything is read. Every accepted scene must have an item-8 record whose c1 flag matches vv_only
    (``check_c1_records``), checked before the label file is parsed.

    For the validation split (D) and not under contingent C1 (vv_only), s_VH of C2-X is computed from
    the item-8 counts of every accepted scene (``s_vh_record``) and logged under "g0x" / S_VH_KEY before
    ``xlabels.read_label_file`` is called (label-free, rule section 3 [A3]); the run is refused if any
    accepted scene lacks its counts. If a record from an earlier run exists, it must be identical
    (same scenes and counts); otherwise the run stops for the author and the label file is not read: the
    validation labels record is written with one stopping result (item 8, check S_VH_KEY, consequence "stop",
    the recomputed against the logged values) and the replaced record under "previous" (author decision S1 (5),
    DEC11 decision 7 of 10 Dec 2026), so the stop holds phase 2 (x_holds.validation_labels_stops); the S_VH_KEY
    record is left as it was.

    A label file without a required column, or with a column named file_row (xlabels.LabelValueError of
    read_label_file, and only that error), writes the labels record with one stopping result of item 10 (check
    "columns", the scrubbed message) and exits 4 (INTERFACES.md section 20.9, QA12): items 11 to 14 are not
    computed.

    binding: the label-tool binding of a command-line run (``labels_binding``, section 20.8), None for a direct call;
    its fields go into the record (also the s_VH and the item 10 stop records), a re-run nests the record it
    replaces whole under "previous" with rerun {trigger, fix, utc}, and a write-once record is written only while
    the record found under the log lock is the one the binding checked. The label file of a bound run is hashed
    again after the parse (``_label_file_unchanged``), before any item is computed and any labels record written.
    The read of a write-once run is in the log before the parse (``_log_label_read``); when the run ends without a
    labels record a label_read_ended record says how, and ``main`` prints the class and the place of an internal error,
    not its message. A Ctrl-C after the read exits 3 with a summary that says whether the labels record had been
    written, or 4 when that record holds a stopping result."""
    gate.check(root)  # both paths gate-checked before anything is read (test 19 rail)
    gate.check(label_file)
    title = f"G0-X labels {split}"
    if stopped:  # author decision R1 (a): a held stop is reported first, before any refusal
        return EXIT_STOP, write_summary(log_path, title, [_held_text(split, stopped) + "; the label file is not read"])
    if not accepted:
        raise Refused(f"no accepted {split} scene: run the scenes subcommand first")
    if split == rule_v3.D_SPLIT and (len(accepted) != D_SIZE or len(set(accepted)) != len(accepted)):
        raise Refused(f"the validation labels need the complete D ({D_SIZE} accepted scenes; {len(accepted)} given): "
                      f"s_VH of C2-X pools all accepted D scenes before the label file is parsed (rule section 3 "
                      f"[A3]); nothing is read")
    if split == rule_v3.T_SPLIT and (not T_MIN <= len(accepted) <= T_SIZE or len(set(accepted)) != len(accepted)):
        raise Refused(f"the public labels need the complete T ({T_MIN} to {T_SIZE} distinct accepted scenes; "
                      f"{len(accepted)} given; author decision Q2, 8 Dec 2026); nothing is read")
    check_c1_records(log_path, accepted, vv_only)
    pre: List[str] = []
    if split == rule_v3.D_SPLIT and vv_only:
        pre.append("s_VH of C2-X not computed: contingent C1 (V2 unavailable; C2-X chooses V1)")
    elif split == rule_v3.D_SPLIT:
        rec = s_vh_record(log_path, accepted)
        old = (read_log(log_path).get(LOG_KEY, {}) or {}).get(S_VH_KEY)
        if old is not None and not _same_s_vh(old, rec):
            _record_s_vh_stop(log_path, split, accepted, label_file, rec, old, binding)
            return EXIT_STOP, write_summary(log_path, title, [
                f"STOP: s_VH recomputed from the item-8 counts (n_45 {rec['n_45']}, n_valid {rec['n_valid']}, "
                f"{len(rec['scenes'])} scene(s)) differs from the record logged before (n_45 {old.get('n_45')}, "
                f"n_valid {old.get('n_valid')}, {len(old.get('scenes') or [])} scene(s)); the label file is not read; "
                f"ask the author"])
        if old is None:
            rec["computed_utc"] = _utc()
            update_log(log_path, lambda sec: sec.__setitem__(S_VH_KEY, rec))
        verdict = "admissible" if rec["v2_admissible"] else "INADMISSIBLE (20 n_45 > n_valid)"
        pre.append(f"s_VH of C2-X ({'logged' if old is None else 'unchanged from the record logged before'}): "
                   f"n_45 {rec['n_45']}, n_valid {rec['n_valid']}, s_VH {rec['s_VH']:.6f}, V2 {verdict}")

    def go(bound: Optional[LabelsBinding]) -> Tuple[int, str]:
        return _read_and_record(root, split, label_file, accepted, manifest_ids, gate=gate, log_path=log_path,
                                vv_only=vv_only, threads=threads, t_end=t_end, binding=bound, pre=pre, title=title)

    if binding is None or not binding.write_once:
        return go(binding)
    binding = _log_label_read(log_path, split, label_file, binding)
    index, earlier = (binding.fields[k] for k in ("label_read_index", "earlier_label_reads"))
    if earlier:
        pre.append(f"{len(earlier)} earlier read(s) of the {split} label file without a labels record (label read "
                   f"{', '.join(str(i) for i in earlier)})")
    try:
        return go(binding)
    except KeyboardInterrupt as e:
        written, stops = _log_read_ended(log_path, split, binding, e)
        done = {True: "the labels record had been written: read it in the G0-X log",
                False: f"no labels record; label read {index} stays in the G0-X log",
                None: f"whether the labels record of label read {index} had been written could not be checked: read "
                      f"the G0-X log"}[written]
        text = [f"interrupted by the operator (KeyboardInterrupt) after the label file was read: {done}"]
        if stops:
            text.append(f"STOP: the labels record holds a stopping result ({', '.join(stops)}); ask the author before "
                        f"going on")
        return (EXIT_STOP if stops else EXIT_INTERNAL), write_summary(log_path, title, text)
    except Exception as e:
        _log_read_ended(log_path, split, binding, e)
        e.after_label_read = " > ".join(xrun._where(e))  # what main says instead of a message with a label value
        raise


def _read_and_record(root: Path, split: str, label_file: Path, accepted: Sequence[str], manifest_ids: Sequence[str],
                     *, gate: xroot.Gate, log_path: Path, vv_only: bool, threads: int, t_end: Optional[str],
                     binding: Optional[LabelsBinding], pre: Sequence[str], title: str) -> Tuple[int, str]:
    """The second half of ``run_labels``, after every check: the parse of the label file, items 10 to 14, the labels
    record and the summary."""
    text: List[str] = []
    try:
        df = xlabels.read_label_file(label_file, gate=gate)
    except xlabels.LabelValueError as e:  # QA12 (INTERFACES.md section 20.9): an item 10 stop, recorded, exit 4
        df = None
        err = xrun.scrub_text(str(e))
        results = [xg0x.G0XResult(10, False, "stop", {"error": err}, check="columns")]
        text.append(QA12_TEXT if err.startswith("label file lacks") else
                    "items 11 to 14 not computed: the label file has a column named file_row")
    if binding is not None:
        _label_file_unchanged(split, label_file, binding, gate=gate)
    if df is not None:
        results = [xg0x.item10_label_values(df), xg0x.item11_label_summary(df),
                   xg0x.item12_label_join(df, manifest_ids, accepted)]
        if not any(r.stops for r in results):
            labels, geoms, residuals = [], [], []
            for sid in accepted:
                files = xview3.locate_scene(root, split, sid, gate=gate)
                infos = xview3.read_headers(files, gate=gate)
                geom = xview3.scene_geometry(infos["vv"], sid, split)
                dec = xview3.decode_scene(files, infos, gate=gate, vv_only=vv_only, threads_per_band=threads)
                vg = xview3.validity_grid(dec.vv, geom)
                lab = xlabels.scene_labels(xlabels.rows_of_scene(df, sid), geom, dec.vv, vg.unit_mask)
                del dec
                residuals.append(xlabels.coordinate_residuals(lab, geom))
                labels.append(lab)
                geoms.append(geom)
            results += [xg0x.item12_label_errors(labels, [split] * len(labels)),
                        xg0x.item13_coordinates(residuals), xg0x.item14_cell_border(labels, geoms)]
        else:
            text.append("items 12 (label errors), 13 and 14 not computed: a label-file check stops first")
    stops = xg0x.stops(results)
    text = [f"{len(accepted)} accepted {split} scene(s); label file {Path(label_file).name}"
            + (f"; T {t_end}" if t_end else "")] + list(pre) + text
    text.extend(f"    {xg0x.describe(r)}" for r in results)
    if stops:
        text.append(f"STOP: {', '.join(xg0x.describe(r) for r in stops)}; ask the author before going on")
    rec = {"checked_utc": _utc(), "accepted": list(accepted), "label_file": Path(label_file).name,
           "results": [r.to_dict() for r in results]}
    if t_end is not None:
        rec["t_end"] = t_end
    if binding is not None:
        rec.update(binding.fields)
        if binding.rerun is not None:
            rec["rerun"] = {"trigger": binding.rerun["trigger"], "fix": binding.rerun["fix"], "utc": rec["checked_utc"]}
            if binding.expected is not None:
                rec["previous"] = binding.expected
    data = _put_labels(log_path, split, rec, binding)
    if binding is not None and binding.write_once:
        note = _after_the_seal(data, binding.fields["t_read_only_index"])
        text += [note] if note else []
    return (EXIT_STOP if stops else EXIT_OK), write_summary(log_path, title, text)


# ---------------------------------------------------------------- item 9, item 1, extractor refusals


def run_hash(path: Path, kind: str, split: str, *, gate: xroot.Gate, log_path: Path) -> Tuple[int, str]:
    """Item 9 for one file; the download count comes from the earlier mismatches logged for it."""
    key = f"{kind}/{split}"
    earlier = (read_log(log_path).get(LOG_KEY, {}) or {}).get("files", {}).get(key, [])
    mismatches = sum(1 for r in earlier if r.get("passed") is False)
    r = xg0x.item9_file_hash(path, xg0x.expected_sha1(kind, split), gate=gate, attempt=mismatches + 1)
    rec = dict(r.to_dict(), checked_utc=_utc())
    update_log(log_path, lambda sec: sec.setdefault("files", {}).setdefault(key, []).append(rec))
    msg = {"none": "SHA-1 matches the frozen value", "redownload": "SHA-1 differs: download the file once more and run "
           "this check again", "stop": "SHA-1 differs a second time: STOP and ask the author"}[r.consequence]
    text = [f"{key}: {r.details['file']} ({r.details['bytes']} bytes), download {r.details['attempt']}: {msg}",
            f"    sha1 {r.details['sha1']} (expected {r.details['expected_sha1']}), sha256 {r.details['sha256']}"]
    code = {"none": EXIT_OK, "redownload": EXIT_REDOWNLOAD, "stop": EXIT_STOP}[r.consequence]  # S1 (9)
    return code, write_summary(log_path, f"G0-X item 9 {key}", text)


def latest_item9(log_data, kind: str, split: str) -> Optional[dict]:
    """The latest item 9 record of <kind>/<split> (the last entry with item 9 under "files"), or None. ``log_data``
    is the JSON object of the split's G0-X log or its "g0x" section."""
    sec = log_data.get(LOG_KEY) if isinstance(log_data, Mapping) and LOG_KEY in log_data else log_data
    files = sec.get("files") if isinstance(sec, Mapping) else None
    recs = files.get(f"{kind}/{split}") if isinstance(files, Mapping) else None
    found = [r for r in recs if isinstance(r, Mapping) and r.get("item") == 9] if isinstance(recs, list) else []
    return dict(found[-1]) if found else None


def _sha256_or_problem(p: Path) -> Tuple[Optional[str], Optional[str]]:
    """(the SHA-256 of the regular file ``p``, None), or (None, what is wrong with it): "is missing" (also a name
    below a regular file), "is not a regular file", or "cannot be read (<error class>)". Never an OSError: a file
    that cannot be hashed is a refusal of the caller, not an internal error."""
    try:
        return x_cachelist.sha256_file(p), None
    except (FileNotFoundError, NotADirectoryError):
        return None, "is missing"
    except ValueError:
        return None, "is not a regular file"
    except OSError as e:
        return None, f"cannot be read ({type(e).__name__})"


def item9_bound_problem(log_data, kind: str, split: str, path) -> Optional[str]:
    """None when ``path`` is bound to G0-X item 9 (INTERFACES.md section 20.8 B2 and section 20.10; DEC22 item 13):
    a regular file (not a link, not a folder; lstat, never followed) named like the latest item 9 record of
    <kind>/<split>, which passed (consequence none), with the SHA-256 that record holds. Otherwise one text "the
    <split> <label file | shoreline archive> <name> ..." naming the problem: is missing (also a name below a regular
    file), cannot be read (any other OSError of the lstat or the hash, by its class), is a folder (refused for
    <split>), is not a regular file, has no item 9 record, has no passing item 9 record, is not the file item 9
    recorded, or has SHA-256 X, item 9 recorded Y. ``log_data`` is the JSON object of the split's G0-X log or its
    "g0x" section; the caller checks ``path`` with its gate first. An unknown kind or split is a ValueError."""
    if kind not in ITEM9_WHAT:
        raise ValueError(f"item 9 hashes a label file or a shoreline archive, not {kind!r}")
    if split not in rule_v3.SPLITS:
        raise ValueError(f"unknown split {split!r}")
    p = Path(os.fspath(path))
    head = f"the {split} {ITEM9_WHAT[kind]} {p.name}"
    try:
        mode = os.lstat(p).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return f"{head} is missing"
    except OSError as e:
        return f"{head} cannot be read ({type(e).__name__})"
    if stat.S_ISDIR(mode):
        return f"{head} is a folder (refused for {split})"
    if not stat.S_ISREG(mode):
        return f"{head} is not a regular file"
    rec = latest_item9(log_data, kind, split)
    if rec is None:
        return f"{head} has no item 9 record (x_g0x.py hash --split {split} --kind {kind})"
    if rec.get("passed") is not True or rec.get("consequence") != "none":
        return f"{head} has no passing item 9 record (the latest item 9 record of {kind}/{split} did not pass)"
    details = rec.get("details") if isinstance(rec.get("details"), Mapping) else {}
    name, want = details.get("file"), details.get("sha256")
    if not (isinstance(name, str) and name and isinstance(want, str) and _SHA256_RE.match(want)):
        return (f"{head} has no item 9 record in the expected form (the latest item 9 record of {kind}/{split} "
                f"names no file and SHA-256)")
    if name != p.name:
        return f"{head} is not the file item 9 recorded ({name})"
    got, problem = _sha256_or_problem(p)
    if problem:
        return f"{head} {problem}"
    return None if got == want else f"{head} has SHA-256 {got}, item 9 recorded {want}"


def run_lists(manifest: dict, *, log_path: Path) -> Tuple[int, str]:
    by = x_draw.scene_ids_by_split(manifest)
    r = xg0x.item1_lists(by.get("validation", []), by.get("public", []))
    update_log(log_path, lambda sec: sec.__setitem__("lists", dict(r.to_dict(), checked_utc=_utc())))
    text = [xg0x.describe(r), f"    counts {r.details['counts']} (expected {r.details['expected']})"]
    return (EXIT_OK if r.passed else EXIT_STOP), write_summary(log_path, "G0-X item 1", text)


def run_extractor_refused(root: Path, split: str, scene_id: str, states, *, gate: xroot.Gate,
                          log_path: Path) -> Tuple[int, str]:
    st = states.get(scene_id)
    if st is None or st.archive_refusals == 0 or st.accepted is not None:
        raise Refused(f"{scene_id}: not a scene whose matching archive the extractor refused")
    r3 = xg0x.G0XResult(3, False, "replace", {"reason": "the extractor refused the archive of a complete stream with "
                                                        "the manifest SHA-1, and the extractor check found no "
                                                        "implementation error (rule section 1)"})
    line = xg0x.scene_result_line(scene_id, split, [r3])
    xg0x.append_scene_result(root, line, gate=gate)
    update_log(log_path, lambda sec: sec.setdefault("scenes", {}).__setitem__(
        scene_id, {"split": split, "checked_utc": _utc(), "results": [r3.to_dict()], "line": line}))
    return EXIT_OK, write_summary(log_path, f"G0-X extractor refusal {split}",
                                  [f"{scene_id}: item 3 failed (extractor refusal); replaced by the next position"])


# ---------------------------------------------------------------- command line


def _path(s: str) -> Path:
    if "://" in s:
        raise argparse.ArgumentTypeError("the value given is a link, not a path (nothing of it is shown)")
    return Path(s).expanduser()


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="G0-X checks of rule version 4.0 (section 12) through the freeze gate.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log", type=_path, default=None,
                        help="also write a whole-file copy of the split's G0-X log and of its summary here at the end "
                             "of the run (records are always read from and written to the rule's G0-X log of the "
                             "split); refused if it names a G0-X log or summary of either split, or an existing "
                             "file that an earlier copy did not write")
    lists = sub.add_parser("lists", parents=[common], help="item 1 on the frozen scene manifest")
    lists.set_defaults(split=rule_v3.D_SPLIT)
    for name, hlp in (("hash", "item 9 for one label file or shoreline archive"),
                      ("scenes", "items 3 to 8 for received scenes"), ("labels", "items 10 to 14 for one split"),
                      ("extractor-refused", "record item 3 for an archive the extractor refused")):
        p = sub.add_parser(name, parents=[common], help=hlp)
        p.add_argument("--split", choices=rule_v3.SPLITS, required=True)
        p.add_argument("--root", type=_path, default=None,
                       help="data root (the downloader's --dest); default xroot.data_root(None)")
        if name == "hash":
            p.add_argument("--kind", choices=tuple(xg0x.KIND_SHA1), required=True)
            p.add_argument("--file", type=_path, required=True, help="the downloaded file, under the data root")
        if name in ("scenes", "labels"):
            p.add_argument("--vv-only", action="store_true", help="contingent C1 (refused unless the G0-X result lines show C1 in force)")
            p.add_argument("--threads", type=int, default=1, help="decode threads per band (results identical)")
        if name == "scenes":
            p.add_argument("--scenes", nargs="+", default=None, metavar="ID",
                           help="received scenes to (re)check; public: refused once T is sealed or the public label "
                                "file was read, and for a scene streamed again for reason cache until x_phase2.py "
                                "check --rasters has passed it, unless the scene holds a stop")
            p.add_argument("--shoreline", type=_path, default=None,
                           help="the split's shoreline archive (or, validation only, an extracted folder); the "
                                "public archive must be the file of its passing item 9 record")
            p.add_argument("--trash-dir", type=_path, default=None, help="Trash folder (default ~/.Trash)")
        if name == "labels":
            p.add_argument("--labels", type=_path, required=True, help="the split's label file, under the data root")
            p.add_argument("--rerun-after-fix", default=None, metavar="REF",
                           help="public only, with --trigger: run the write-once public labels again after a fix; "
                                "REF is deviations:<M> (M a DEVIATIONS entry) or stale_reason:<N> (N a phase2 "
                                "event) postdating the sealed generation (DEC22 item 12); item13 and label_join "
                                "take deviations:<M> only, since a stale_reason record spoils the seal it postdates; "
                                "stale_reason:<N> works only with t_rerun:<N> after a new seal; the fix of an item 13 "
                                "or label_join stop is, with every trigger, an entry M written after the stop")
            p.add_argument("--trigger", default=None, metavar="WHAT",
                           help="public only, with --rerun-after-fix: item13 or label_join (the stopping result the "
                                "fix answers) or t_rerun:<N> (the T re-run record, needed after a later seal)")
        if name == "extractor-refused":
            p.add_argument("--scene", required=True)
            p.add_argument("--extractor-checked", action="store_true",
                           help="confirm that the extractor check found no implementation error")
    return ap


def _manifest() -> dict:
    try:
        check = xroot.verify_freeze(PROJECT)
        manifest, _, _ = x_draw.read_frozen_manifest(PROJECT, check)
    except (xroot.DataAccessRefused, x_draw.DrawRefused) as e:
        raise Refused(str(e)) from None
    return manifest


def _main(argv, project=None) -> int:
    args = _parser().parse_args(argv)
    # Author decision R2 (2): every subcommand reads and writes the default G0-X log of the split, where the holds
    # are read from; a --log that names another file gets a copy of it at the end of the run (copy_log).
    log_path = _log_file(default_log(args.split), "G0-X log")
    copy_to = _copy_target(args.log, log_path)
    try:
        return _dispatch(args, log_path, project)
    finally:
        if copy_to is not None:
            try:
                copy_log(log_path, copy_to)
            except (OSError, xroot.DataAccessRefused, x_holds.RealLogRefused) as e:
                print(f"x_g0x: note: the copy of the G0-X log for --log was not written ({type(e).__name__}); the "
                      f"default log holds every record", file=sys.stderr)


def folder_gone(root: Path, split: str, scene_id: str, *, gate: xroot.Gate) -> bool:
    """True when the scene has no scene folder: the outer layout folder <root>/<split>/<id> is not a folder, which
    is exactly the "not found" case of xview3.locate_scene (a gate check, then one is_dir; nothing is read)."""
    return not gate.check(xview3.scene_dir_candidates(root, split, scene_id)[0]).is_dir()


def _decided_without_folder(gate: xroot.Gate, split: str, scenes: Sequence[str], states) -> List[str]:
    """The scenes given that are decided (a G0-X result line exists) and whose scene folder is gone, in order."""
    return [s for s in scenes if getattr(states.get(s), "g0x", None) is not None
            and folder_gone(gate.root, split, s, gate=gate)]


def _gone_text(gone: Sequence[str]) -> str:
    return (f"{', '.join(gone)}: already decided (a G0-X result line exists) and the scene folder is gone, so a "
            f"re-check cannot change the decided line and would only record a hold; put the folder back in the data "
            f"root first (from the Trash, or streamed again with x_download.py --restream ID and the reason that "
            f"applies), then check it again (author decision S1 (2) of 8 Dec 2026)")


def _refuse_public_recheck(scenes: Sequence[str], states, data: Mapping,
                           nothing: str = "nothing is checked or written") -> None:
    """Refused: the --scenes re-check of public scenes (none holds a stop here) once T is sealed (a t_read_only record)
    or the public label file has been read (``public_labels_read``). Its new G0-X line could take a scene out of T, or
    put one that G0-X had replaced into T and so push another one out, after the caches or the labels of T are known;
    and a new record with an undecided item could not be repaired any more. So it is asked again when the record is
    written: seal-t, the label read or a T re-stream may have come while the scene was decoded (found in the review of
    R4b). Before that: a scene with a pending T re-stream (x_download.pending_t_restreams, DEC22 item 8), whose item 8
    record holds the counts that x_phase2.py check --rasters has to reproduce."""
    phase2 = _section_of(data, "phase2")
    sealed = x_tcachelist.latest_t_read_only(phase2) is not None
    if sealed or public_labels_read(data):
        raise Refused(f"{', '.join(scenes)}: no public scene is checked again with --scenes, since T is fixed ("
                      f"{'sealed' if sealed else 'its label file has been read'}) and a new G0-X line could change "
                      f"which scenes are in T; check the raster of a T scene with x_phase2.py check --rasters; "
                      f"{nothing}")
    pending = x_download.pending_t_restreams(states, scenes, phase2)
    if pending:
        raise Refused(f"{x_download.restream_pending_text(pending, 'a re-check with --scenes')}; {nothing}")


def _dispatch(args, log_path: Path, project=None) -> int:
    if args.cmd == "lists":
        code, text = run_lists(_manifest(), log_path=log_path)
        print(text)
        return code
    root = xroot.data_root(args.root)
    gate = xroot.open_gate(root, purpose="hash" if args.cmd == "hash" else "read")
    if args.cmd == "hash":
        code, text = run_hash(args.file, args.kind, args.split, gate=gate, log_path=log_path)
        print(text)
        return code
    manifest = _manifest()
    order = split_order(manifest, args.split)
    states = scene_states(gate.root, manifest, gate=gate)
    if args.cmd in ("scenes", "labels") and args.split == rule_v3.T_SPLIT:
        # author decisions R3 (v) and S1 (5): while a received validation scene holds a stop, or the validation
        # labels record holds a stopping result, phase 2 waits (rule section 1); the check the downloader makes
        what = "every public G0-X scene check" if args.cmd == "scenes" else "the public label file"
        hold = x_holds.phase_two_hold(states, split_order(manifest, rule_v3.D_SPLIT), what, read=read_log)
        if hold:
            print(f"x_g0x: {hold}; nothing is checked or read")
            return EXIT_STOP
    if args.cmd == "scenes":
        received, first = received_in_order(states, order), None
        held = held_in_order(states, received, log_path, args.split)  # a stop outlives a rerun
        if held:  # author decision Q1: while a stop is held, no new scene is checked (rule section 0.2)
            if not args.scenes:
                print(f"x_g0x: {_held_text(args.split, held)}; no scene is checked")
                return EXIT_STOP
            other = [s for s in dict.fromkeys(args.scenes) if s not in held]
            if other:
                print(f"x_g0x: {_held_text(args.split, held)}; refused, nothing is checked: {', '.join(other)} "
                      f"(while a stop is held only the held scene(s) may be checked again with --scenes)")
                return EXIT_STOP
            todo = [s for s in held if s in set(args.scenes)]
            gone = _decided_without_folder(gate, args.split, todo, states)
            if gone:  # DEC11 decision 8: the held stop first (exit 4), nothing checked or written
                print(f"x_g0x: {_held_text(args.split, held)}; refused, nothing is checked or written: "
                      f"{_gone_text(gone)}")
                return EXIT_STOP
        elif args.scenes:
            bad = [s for s in args.scenes if s not in received]
            if bad:
                raise Refused(f"not received scenes of the {args.split} split: {bad}")
            todo = [s for s in received if s in set(args.scenes)]
            if args.split == rule_v3.T_SPLIT:
                _refuse_public_recheck(todo, states, read_log(log_path))

                def first(sid):  # with the logs as they are now: T may have been fixed, or sid streamed again, since
                    _refuse_public_recheck([sid], scene_states(gate.root, manifest, gate=gate), read_log(log_path),
                                           "this check is not recorded; those of the scenes before it in this run are "
                                           "(summary file)")
            gone = _decided_without_folder(gate, args.split, todo, states)
            if gone:  # author decision S1 (2): a re-check could only record a hold
                raise Refused(f"{_gone_text(gone)}; nothing is checked or written")
        else:
            todo = [s for s in received if states[s].g0x is None]
        if args.vv_only:  # after the hold (author decision R1 (b)): --vv-only only under contingent C1 (s14)
            require_c1(gate.root, manifest, states, gate=gate)
        if args.shoreline is not None and args.split == rule_v3.T_SPLIT:
            # INTERFACES.md section 20.10: before any scene is checked
            problem = item9_bound_problem(read_log(log_path), "shoreline", args.split, gate.check(args.shoreline))
            if problem:
                raise Refused(f"{problem}; nothing is checked or written (B1 minor (iv), DEC22 item 13)")
        if not todo:
            print(f"x_g0x: no received {args.split} scene without a G0-X result")
            return EXIT_OK
        code, text = run_scenes(gate.root, args.split, todo, gate=gate, log_path=log_path,
                                trash_dir=args.trash_dir or DEFAULT_TRASH, shoreline=args.shoreline,
                                vv_only=args.vv_only, threads=args.threads, first=first)
        still = [s for s in held if s not in todo]  # held scenes not given with --scenes still hold the run
        if still:
            text += "\n" + write_summary(log_path, f"G0-X scenes {args.split}: held", [_held_text(args.split, still)])
            code = EXIT_STOP
    elif args.cmd == "labels":
        ids = x_draw.scene_ids_by_split(manifest).get(args.split, [])
        data = read_log(log_path)  # before any stop is judged: the binding compares it with the log at its last step
        stopped = held_in_order(states, received_in_order(states, order), log_path, args.split)
        accepted = accepted_in_order(states, order)
        t_end = None
        binding = None
        if not stopped:  # a held stop is reported first (exit 4; author decisions Q1 and R1 (a), (b))
            held = labels_held(args.split, states, order, data,
                               rerun_asked=args.rerun_after_fix is not None and args.trigger is not None)
            if held:  # INTERFACES.md section 20.8 A1 to A3: stops, before every refusal
                print(f"x_g0x: {held}")
                return EXIT_STOP
            if args.split == rule_v3.D_SPLIT:
                accepted = complete_d(order, states)
            else:  # author decision Q2: the public labels wait for the complete T
                accepted, t_end = complete_t(order, states, gate.root, gate=gate)
            if args.vv_only:  # after the walk: a walk the rule stops is reported first (R1; review F3 of round 3)
                require_c1(gate.root, manifest, states, gate=gate)
            binding = labels_binding(args.split, args.labels, accepted, gate=gate, data=data,
                                     project=lambda: Path(project) if project is not None else _cache_project(),
                                     unchanged=lambda: (read_log(log_path) == data and scene_states(
                                         gate.root, manifest, gate=gate) == states),
                                     rerun_after_fix=args.rerun_after_fix, trigger=args.trigger)
            for note in binding.notes:
                print(f"x_g0x: {note}")
        code, text = run_labels(gate.root, args.split, args.labels, accepted, ids,
                                gate=gate, log_path=log_path, vv_only=args.vv_only, threads=args.threads,
                                stopped=stopped, t_end=t_end, binding=binding)
    else:
        if not args.extractor_checked:
            raise Refused("--extractor-checked is required: run the extractor's synthetic tests first (rule section 1)")
        code, text = run_extractor_refused(gate.root, args.split, args.scene, states, gate=gate, log_path=log_path)
    print(text)
    return code


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder P of the T caches and of DEVIATIONS.md, and of the gate report of a
    synthetic run) is injectable for tests only; None means xp2run.cache_project(), asked only when a labels run
    needs P (INTERFACES.md section 20.8). The command line cannot change it."""
    try:
        return _main(argv, project)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_REFUSED
    except RuleStop as e:  # author decision R1: a rule stop exits 4, not 2
        print(f"x_g0x: STOP: {e}", file=sys.stderr)
        return EXIT_STOP
    except (Refused, xroot.DataAccessRefused, x_holds.RealLogRefused, x_holds.HoldLogError, xrun.RunRefused,
            xrun.ProjectPathRefused, x_cachelist.RealProjectRefused) as e:
        print(f"x_g0x: refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except xlabels.LabelValueError as e:
        print(f"x_g0x: STOP: {e}", file=sys.stderr)
        return EXIT_STOP
    except Exception as e:  # noqa: BLE001
        where = getattr(e, "after_label_read", None)
        print(f"x_g0x: internal error ({type(e).__name__}"
              + (f": {e})" if where is None else f" at {where}; the message may repeat a label value and is left out)"),
              file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
