#!/usr/bin/env python
"""Streaming downloader for xView3 scenes (rule version 4.0, section 1; author decisions 2 and 7).

Each scene is streamed from its signed link (read from a fresh download list) with urllib; the
SHA-1 of the compressed byte stream is computed on the fly while the stream is decompressed
(GunzipReader: every gzip member, as GNU gzip does) and extracted with tarfile in streaming mode
('r|') into <dest>/.partial/<scene>/. No tarball is ever stored. A scene is received only if the
stream ended cleanly (stream drained to its end, byte count equal to Content-Length when the server
sends one), the archive is complete (everything after the last member is NUL padding holding at
least the end-of-archive block, so a second archive or a damaged header after an early end marker
is refused, not silently skipped), every member was safe, and the SHA-1 equals the value of the
frozen scene manifest (xview3_manifest/manifest.json; the fresh list must carry the same SHA-1).
Bytes after the last gzip member that do not start a new member are counted as trailing bytes
(they are part of the SHA-1, they are not extracted) and logged. Then the partial folder is renamed
to <dest>/<split>/<scene>/ and one "accepted" line (the stream is received) is appended to
<dest>/download_log.jsonl (scene, split, position in the split order, initial position or
replacement, bytes, sha1, seconds, attempt, gzip and tar end counts, file list with sizes; no link).
The log line is built and checked before the rename, and the rename is undone if the line cannot
be written, so a scene folder never exists without its log line. The archive layout is kept as it
is (if the tarball holds a top folder <scene>/, the files land in <dest>/<split>/<scene>/<scene>/).

Protocol (rule section 1): the tool refuses to run unless ANALYSIS_RULE_v4.sha256 verifies, the
version 3.0 record ANALYSIS_RULE_v3.sha256 still verifies and the scene manifest has the same line in
both (x_draw.verify_freeze, the freeze; rule section 15, Integrity). It reads only the frozen scene
manifest (the file listed in the hash file, whose bytes must match their line) and a draw recomputed
from it with x_draw.draw (any difference is refused). The draw record was made once under version
3.0, so its rule check must name ANALYSIS_RULE_v3.sha256 with the SHA-256 of that file as it verifies
now, which must also equal the value a comment line of ANALYSIS_RULE_v4.sha256 records for it, and
the bytes of the draw file must have the SHA-256 that a comment line of ANALYSIS_RULE_v4.sha256
records for logs/x_draw.json (checked_draw). One set is
streamed per run (--set D or --set T), strictly in the order of its split: from the first position
that is neither received nor resolved, one scene at a time, until the set holds its size (20 or 30)
in received scenes that have not failed G0-X; no other scene is streamed (Tier B never). A position
is resolved when its stream was received, when it failed G0-X item 2 (a second SHA-1 mismatch; the
scene is then not received), when it was not received (at least three transfer failures, the latest
at least 24 hours after its first attempt), or when the G0-X tooling logged a failure of item 3, 4 or
5 for it. A failed position is replaced by the next position of the same order, which keeps its own
position (there is no replacement option and no operator choice). --scenes, if given, must name the
next positions in order (it cannot skip an unresolved position). T is refused while D is not complete with a passing
G0-X result logged for each of its scenes, while a D scene folder is still in <dest>, or while the phase-1
caches of rule section 15 are not verified and unchanged (author decision S1 (13), below); a D walk that the
rule stops (the validation order exhausted before D is complete, or three consecutive validation positions
not received) makes a --set T run a stop instead (exit 4, before every other check; review F3 of round 3).
If three consecutive positions of a split are not received, or the order runs out before the set is complete
(T: below 20 scenes; with 20 to 29 the run reports T complete as the rule says), the run stops and
the author is asked. Such a stop of the set's own walk is found before every other check of the run (author
decision S1 (15) of 8 Dec 2026): a --scenes that names no position, a broken list and a re-stream (which is
refused too) all exit 4 with it, and nothing is streamed.

Phase 2 waits while a validation stop is held (author decisions R3 (v) and S1 (5) of 8 Dec 2026; rule
section 1: "phase 2 (T) starts only after that"; section 0.2: the analysis halts at a stop): a --set T run
(dry runs and re-streams included) exits 4 before anything is streamed (x_holds.phase_two_hold, the check
scripts/x_g0x.py makes too) while a received validation scene holds a G0-X stop (its latest line in
g0x_scene_results.jsonl has stop = true, or its latest record in the default G0-X log of the validation
split, logs/x_day1_checks.json, has no result line), naming the scenes, or while the validation labels
record of that log holds a stopping result (item 10, the item-12 join, item 13, or the s_VH mismatch of
item 8), naming the items. A log or labels record that cannot be read refuses the run (exit 2). Phase 1 is
never held: acquisition is not analysis (DEVIATIONS.md entry 11).

The phase-1 caches (author decision S1 (13) of 8 Dec 2026, DEC11 decision 11 of 10 Dec 2026): once D is
complete, every --set T run (dry runs and re-streams included) reads the phase1 section of the default
validation G0-X log and needs the latest verification record of stage all (x_phase1.py verify --stage all)
to be complete, with a cache_hashes block for the frozen cache list of D (x_cachelist.list_entries), then
hashes every listed cache file again, digests the crop store and hashes every listed phase1 record
(x_cachelist.verification_problems, standard library only); a missing or incomplete record, or a cache
changed, missing or replaced by a link since the record, refuses the run (exit 2). While a test runs, the
project folder is refused by a string comparison before any file is hashed.

Phase 2 starts only with at least 78 GiB free (author decision S1 (3) of 8 Dec 2026, DEC11 decision 9): a
--set T run whose next unresolved public position is position 1 (dry runs included; not a re-stream) is
refused (exit 2) below PHASE2_START_FREE_BYTES, before anything is streamed or written, so a Trash left full
at the start of phase 2 never becomes a C-X2 cut at position 1; a disk check that fails before position 1
during the run is refused the same way, with no record, and only that refusal is printed (B1 minor (iii) of
DEVIATIONS.md entry 28 (e), plan question QA12, code round R4a: the C-X2 text of the disk guard no longer comes
before it).

G0-X results (items 3 to 5 decide replacement) are read from <dest>/g0x_scene_results.jsonl, written
by the G0-X tooling: one JSON object per line, {"scene": ID, "split": SPLIT, "passed": BOOL,
"failed_items": [ITEM, ...]}, the latest line of a scene counting. A received scene (an accepted log
line, or an extractor refusal of a stream whose SHA-1 matched) whose latest line lists item 3, 4 or 5
is failed; a line for a scene that was never received resolves nothing (items 3 to 5 are checked on
received scenes only); a received scene without a line counts provisionally until its result is
logged. Received scenes whose files fail G0-X are moved to the Trash by that tooling.

Failures and retries (rule section 1): every failed stream is logged in <dest>/download_failures.jsonl
(kind, start and end time in UTC, the tool's attempt number across runs, and whether the record is
an attempt and a transfer failure under the rule: "rule_attempt", "transfer_failure"; never a link)
and the partial folder is moved into the Trash (~/.Trash by default) under a unique name (never
deleted). The tool's attempt number counts every stream it started for the scene; the rule's
attempts are a subset (below).
  * A completed stream with a wrong SHA-1 is streamed once more at once; a second mismatch fails
    G0-X item 2 (logged as a "resolved" line) and the next position follows. Such a scene is not
    received (received = the stream is complete and its SHA-1 equals the manifest value).
  * A transfer failure is one of the kinds rule section 1 lists: an interrupted or short stream, a
    network or server error (a server status other than 200 included, such as 403 for an expired
    link), an expired link. All arrive as kind "transfer", and only these count. It is not a G0-X
    result. It is retried up to TRANSFER_RETRIES_PER_RUN times in a run; then the run stops at that
    position and is run again later, with a fresh list if the links expired. Only once the scene has
    had at least three transfer failures, the latest at least 24 hours after its first attempt, is it
    not received (logged as a "resolved" line) and the next position follows.
  * The 24 h clock starts at the scene's first attempt in the sense of rule section 1: its earliest
    stream that was received, failed in transfer, had a wrong SHA-1, or was refused by the extractor
    (kinds in ATTEMPT_KINDS, plus the accepted record). The rule says "its first attempt", not "its
    first transfer failure", so a SHA-1 mismatch or an extractor refusal before the first transfer
    failure starts the clock. Not attempts, so they neither start the clock nor count towards the
    three: a stream stopped by the operator (rule section 1: not an attempt; nothing is logged), a
    stream stopped by the disk guard (contingent C-X2: "a failed check before that scene, not a
    transfer failure"; kind "disk"), and the halts on this side, which the rule does not list as
    outcomes of an attempt (a refused link or redirect, a local write error, a folder conflict, an
    unexpected error; kinds "refused", "local", "conflict", "error"). These are logged with
    "rule_attempt": false.
  * A refused link or redirect (kind "refused"): a link that is not TLS, or a redirect whose target is
    not an allowed TLS link, is refused by this tool's link rule before any byte of the scene is read.
    Read literally, rule section 1's list of transfer failures does not hold it: it is not an
    interrupted or short stream, not a network or server error (a redirect is a valid answer of the
    server; the refusal is this tool's), and not an expired link (an expired link shows as an error
    status of the server, which is a transfer failure). So it is not a transfer failure: it is not retried,
    never counts towards the three, does not start the clock, and halts streaming at that position
    (exit 1) until the author has looked at the list or the redirect.
  * An archive whose stream is complete and whose SHA-1 matches, but which the extractor refuses
    (unsafe or incomplete members), halts streaming, a stop and ask (exit 4, author decision S1 (7) of
    8 Dec 2026; at every run until the author acts): the extractor is checked against its synthetic
    tests; an implementation error found there is fixed and the scene streamed again; if none is
    found the scene fails G0-X item 3, which the G0-X results file records (rule section 1). Such a
    scene was received (its stream is complete and its SHA-1 matches).
  * A local write error, a folder conflict or an unexpected error halts the run without counting as
    a transfer failure; a stream stopped by the disk guard stops the run (contingent C-X2).
An interrupted run (Ctrl-C) logs nothing and counts as no attempt. Three consecutive positions of a
split that are not received, in any mix of the two ways (at least three transfer failures over 24 h,
or a G0-X item 2 failure after a second SHA-1 mismatch), stop the run for the author; a received
position (accepted, or refused by the extractor, whatever its G0-X result) breaks such a sequence.

Extraction safety: Python 3.12 extraction filter 'data' plus explicit checks that reject absolute
paths, '..' components, backslashes, symbolic and hard links, devices, FIFOs, sparse members,
repeated file members (also when names differ only in case or Unicode normalisation, which the
case-insensitive file system would merge), members under a file member, more than MAX_MEMBERS
members and more than MAX_SCENE_BYTES extracted bytes; only regular files and directories are
written. Note that the Trash is on the same volume: moved folders keep using disk space until the
author empties the Trash.

Disk guard (decision 7, contingent C-X2): before each scene (and before a retry) the free space of
the destination volume (shutil.disk_usage, as df reports it) minus 3 GiB (one extracted scene,
upper value) must be at least 75 GiB (the 60 GiB floor plus a 15 GiB working reserve); before each
file member is written, the free space minus the member size must be at least 60 GiB, and during a
stream at least 60 GiB (checked every DISK_CHECK_EVERY bytes received); otherwise the run stops
cleanly with a message naming C-X2. GiB (2^30 bytes) is used, which is stricter than decimal GB.
  * Phase 1 (--set D): a failure pauses streaming until the author has freed space (rule section 14
    C-X2: "D is never cut ... resuming is not a deviation"): exit 3. The check before a scene is
    printed, not logged; a stream stopped during the transfer is logged with kind "disk" and split
    "validation" (not a transfer failure, no attempt of the rule). No public record is ever written.
  * Phase 2 (--set T; author decision R3 of 8 Dec 2026): "no further T scene is streamed and T = the T
    scenes accepted so far, provided there are at least 20 ...; with fewer than 20, stop and ask the
    author" (rule section 14 C-X2). A failed check before a scene writes one record to
    download_failures.jsonl for the scene it would have streamed ({"status": "failed", "kind": "disk",
    "split": "public", "scene", "position", "check": "before the scene", "stream_started": false,
    "free_bytes", "required_bytes", "free_gib", "required_gib", ...}; no link, no path), and nothing is
    streamed. A stream stopped because the free space fell below 60 GiB writes the same kind of record
    for that scene ("check": "during the stream"; "a failed check before that scene, not a transfer
    failure"), and its extracted files go to the Trash. Such a record is the cut (cx2_records, the form
    scripts/x_g0x.py reads): from then on every normal --set T run (dry runs included) streams nothing
    (cx2_verdict): with at least 20 scenes accepted before the cut it reports T as fixed (exit 0), with
    fewer it is a stop and ask (exit 4), and a position resolved at or after the cut (streaming went on
    after it) is a stop and ask (exit 4). The two stop cases are reported before every other check of
    the run (the phase order, --scenes, --restream and the lists) and refuse a re-stream too. With T
    fixed (at least 20), a re-stream of a received T scene is refused (exit 2, dry runs included; author
    decision S1 (4) of 8 Dec 2026: no further T scene is streamed); a D cache re-stream is not affected. A
    failed check before public position 1 is no cut: phase 2 has not started (S1 (3), above). A re-stream
    ("restream": true) is never a cut; its disk failures exit 3 in both phases, with a note that no cut was
    made.

Received scenes are never streamed again by a normal run (the log is the record, also after D's
rasters are removed); a scene folder present without an accepted log line is reported as a
conflict, never touched, and stops the run.

Re-stream (--restream ID --restream-reason C1|cache). Two rules need a scene that was already
received to be streamed again: contingent C1 (rule section 14: "scenes whose files are no longer on
disk are streamed again") and the phase-1 caches (rule section 15: "a D quantity found missing later
is recomputed only by streaming the scene again"). --restream streams exactly that one scene in the
run and nothing else. It is allowed only for a position of the set's split order that has an
accepted log line and whose folder <dest>/<split>/<ID> is gone; the reason is required, and "cache"
also needs a passing G0-X result for the scene and --set D (for T only the raster-only re-stream below,
once T is complete). Every other guard applies: the freeze,
the frozen manifest and the recomputed draw, the phase order for T, a fresh list that holds the scene
with the manifest SHA-1 (else stop and ask the author), the link rule, the disk guard before each
attempt, the extraction checks and the SHA-1 check. Every attempt is logged with "restream": true and
its reason; a received re-stream appends one more accepted line (same position and selection, with
"restream": true, the reason and the time of the previous receipt). A re-stream never changes the
outcome of a position (the scene stays received): transfer failures stop the run, to be run again
later; a SHA-1 mismatch is streamed once more and a second mismatch since the latest receipt stops
the run for the author (exit 4); an extractor refusal halts it for the extractor check (exit 4, DEC11
decision 10).

T re-streams once T is complete (code round R4a; plan question QA11 (b), DEC22 items 8 and 13). T is complete
without a cut (t_complete_without_cut) when no logged C-X2 cut lies inside the public walk (cx2_verdict gives
None) and the walk is complete, or the public order is exhausted with at least T_MIN scenes received; the
downloader computes it itself with plan_split and cx2_verdict (it never imports x_g0x). From then on a re-stream
that could change T is refused (exit 2, dry runs included, no record): every T re-stream for reason C1. The one
T re-stream left is the raster-only re-stream of an accepted T scene with a passing G0-X result,
--restream ID --restream-reason cache --approved UTC: the same SHA-1 (the manifest value, as for every stream),
no sealed cache touched (the downloader writes only the scene folder and its own two logs), and an approval time
that is not in the future, is later than the scene's latest receipt (its accepted_utc) and is later than the
failing check it answers. That check is the latest t_raster_check entry of the scene (x_phase2.py check
--rasters) in the phase2 section of the default public G0-X log (logs/x_phase2_checks.json); its own utc must be
later than the receipt (as for pending_t_restreams) and it must have failed; the approval must be later than both
that utc and the utc of its event. A log that cannot be read, or a section, an event or an entry of the scene
out of form, refuses the re-stream (fail-closed). Every attempt also records "approved_utc", and once received
the scene waits for x_phase2.py check --rasters --scene ID before any other phase-2 step (pending_t_restreams).
Before T is complete reason cache is refused for T and C1 stays open; under a C-X2 cut the S1 (4) refusal comes
first, also for cache with an approval; --approved with any other set, reason or run is refused (exit 2).

Data blindness: no raster is opened or read; only bytes in transit and file sizes are handled. The phase-1
cache files are hashed only (SHA-256 of their bytes), never parsed.

Secrets: links exist only in memory (x_lists.Secret). No link, host, path or query is printed,
logged or written; urllib errors (which can carry the link in e.url, e.filename or e.reason) are
reduced to a status code or an exception class name, and every printed line is scrubbed of the
known links (full link, host, query and long token-like query values; never split names, scene
IDs, SHA-1 values or timestamps) and passed through x_lists.redact(). A link given where a file
path is expected is refused without echoing it. Links must use TLS; a plain link is accepted only
for this machine (127.0.0.1, ::1, localhost), which the tests use. Redirects follow the same rule.
The tool never runs on its own; it runs only when invoked with the author's permission.

    python -I scripts/x_download.py --list validation=PATH --draw logs/x_draw.json --set D \\
        --dest DIR [--dry-run]
    python -I scripts/x_download.py --list public=PATH --draw logs/x_draw.json --set T \\
        --dest DIR [--scenes NEXT_ID ...] [--dry-run]
    python -I scripts/x_download.py --list validation=PATH --draw logs/x_draw.json --set D \\
        --dest DIR --restream ID --restream-reason cache [--dry-run]
    python -I scripts/x_download.py --list public=PATH --draw logs/x_draw.json --set T \\
        --dest DIR --restream ID --restream-reason cache --approved UTC [--dry-run]

(--manifest defaults to xview3_manifest/manifest.json, the only manifest accepted.)

Exit codes: 0 the set is complete (for T also when a logged C-X2 cut fixes it with at least 20 scenes),
or the scenes named with --scenes are resolved, or the re-streamed scene is received again; 1 the run
stopped at an unresolved position or re-stream (transfer failures to retry later, a refused link or
redirect, a conflict, a local write error); 2 refused before any download (freeze, inputs, lists,
manifest, draw, selection, re-stream conditions, phase order, the phase-1 caches not verified or changed,
less than 78 GiB free before the first T position, a T re-stream once T is fixed, and once T is complete
without a cut any T re-stream but the approved raster-only cache re-stream); 3 the phase-1 pause of
the disk guard (C-X2; also a re-stream stopped by it) or internal error; 4 a rule stop: ask the author
(rule section 0.2; author decision R1 of 8 Dec 2026: an order exhausted before its set is complete, three
consecutive positions not received, a fresh list that lacks the scene or gives it another SHA-1, also met
by a dry run at any listed position (S1 (8)), fewer than 20 T scenes before a C-X2 cut, a position
resolved after a cut, a held validation stop or a stopping validation labels record before phase 2, a D
walk that the rule stops when --set T is asked for, a second SHA-1 mismatch while re-streaming a received
scene, the halt after the extractor refused an archive whose SHA-1 matches (S1 (7)), in a normal run and
in a re-stream); 130 interrupted.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x_cachelist  # noqa: E402
import x_draw  # noqa: E402
import x_holds  # noqa: E402
import x_lists  # noqa: E402
from x_lists import REDACTED, Secret, redact  # noqa: E402

GiB = 1 << 30
MIN_FREE_BYTES = 60 * GiB            # the floor of decision 7 (C-X2)
WORKING_RESERVE_BYTES = 15 * GiB     # crops, caches, weights and logs (C-X2)
SCENE_ALLOWANCE_BYTES = 3 * GiB      # one extracted scene, upper value (C-X2)
START_FREE_BYTES = MIN_FREE_BYTES + WORKING_RESERVE_BYTES + SCENE_ALLOWANCE_BYTES
PHASE2_START_FREE_BYTES = 78 * GiB   # author decision S1 (3): free before the first T position (= START_FREE_BYTES)
CHUNK = 1 << 20
DISK_CHECK_EVERY = 128 << 20
MAX_SCENE_BYTES = 32 * GiB
MAX_MEMBERS = 10_000
TIMEOUT_S = 60.0
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
DEFAULT_TRASH = Path.home() / ".Trash"
LOG_NAME = "download_log.jsonl"
FAIL_LOG_NAME = "download_failures.jsonl"
G0X_LOG_NAME = "g0x_scene_results.jsonl"
PARTIAL_DIR = ".partial"
SETS = ("D", "T")
GZIP_MAGIC = b"\x1f\x8b"
HISTORY_BYTES = 2 * CHUNK + 4 * tarfile.BLOCKSIZE  # decompressed output kept for the archive end check
SECRET_VALUE_MIN = 20                              # query values this long (and token-like) are scrubbed
_TIMESTAMP_VALUE_RE = re.compile(r"^[0-9TZ:.+-]+$")  # digits and date punctuation: a time, not a token
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Rule section 1: re-stream and transfer-failure policy.
MISMATCHES_TO_FAIL = 2                 # a second SHA-1 mismatch fails G0-X item 2
TRANSFER_FAILURES_TO_GIVE_UP = 3       # at least three transfer failures ...
GIVE_UP_AFTER = timedelta(hours=24)    # ... the latest at least 24 h after the first attempt: not received
TRANSFER_RETRIES_PER_RUN = 2           # transfer attempts per scene within one run (the 24 h need later runs)
CONSECUTIVE_NOT_RECEIVED_STOP = 3      # three consecutive positions not received: stop and ask the author
# The transfer failures of rule section 1 (an interrupted or short stream, a network or server error, an expired
# link) all arrive as kind "transfer"; a refused link or redirect ("refused") is not one of them (see the docstring).
TRANSFER_KINDS = frozenset({"transfer"})
# Failed records that are attempts under rule section 1 (with the accepted records): they start the 24 h clock.
# Not attempts: operator stops (not logged), disk-guard stops (C-X2) and the halts on this side.
ATTEMPT_KINDS = frozenset({"transfer", "sha1_mismatch", "archive_refused"})
NOT_RECEIVED_OUTCOMES = frozenset({"failed_item2", "not_received"})  # both are "not received" (rule section 1)
G0X_REPLACING_ITEMS = frozenset({3, 4, 5})  # item 2 is decided here from the SHA-1 records
RESTREAM_REASONS = {
    "C1": "contingent C1 (rule section 14): D and T are accepted again from the first position, and scenes whose "
          "files are no longer on disk are streamed again",
    "cache": "phase-1 caches (rule section 15): a D quantity found missing later is recomputed only by streaming "
             "the scene again",
}
# Reason "cache" for a T scene (code round R4a; plan question QA11 (b), DEC22 items 8 and 13): printed instead of
# RESTREAM_REASONS["cache"] when the re-stream is the raster-only re-stream of an accepted T scene.
RESTREAM_T_CACHE_TEXT = ("the raster-only re-stream of an accepted T scene once T is complete without a cut (QA11 "
                         "(b)): the same SHA-1 as its receipt (the manifest value), no sealed cache changes (only the "
                         "scene folder and the downloader's logs are written), and the scene waits for x_phase2.py "
                         "check --rasters --scene ID before any other phase-2 step (DEC22 item 8)")
T_MIN = x_draw.T_MIN_UNDER_CX2
EXIT_ASK = 4
EXIT_DISK = 3                          # the phase-1 pause of contingent C-X2 (shared with an internal error)
CX2_DISK_KIND = "disk"                 # failure kind of a disk-guard stop (contingent C-X2)
DISK_BEFORE, DISK_DURING = "before the scene", "during the stream"  # the "check" field of a disk record
AUTHENTIC_NOTE = "the full stream matches the manifest SHA-1, so the archive itself is like this"
# Draw sizes used to recompute the draw (the frozen values; tests may substitute smaller ones).
DRAW_PARAMS = {"d_size": x_draw.D_SIZE, "t_size": x_draw.T_SIZE, "timing_size": x_draw.TIMING_SIZE,
               "expected_counts": x_draw.EXPECTED_COUNTS}
DRAW_KEYS = ("seed", "procedure", "splits", "initial_note", "D_initial", "T_initial", "timing_initial",
             "replacement_queue", "rules", "count_check", "other_splits_ignored")


# ---------------------------------------------------------------- errors and output

class SafeError(Exception):
    """Our own errors. `.safe` is built from safe parts only (no link, host, path or query)."""

    kind = "error"

    def __init__(self, safe: str):
        super().__init__(safe)
        self.safe = safe


class Refused(SafeError):
    kind = "refused"


class TransferError(SafeError):
    kind = "transfer"


class UnsafeArchive(SafeError):
    kind = "unsafe"


class DiskGuardStop(SafeError):
    """The disk guard of contingent C-X2 stopped (free and need in bytes when the guard measured them)."""

    kind = CX2_DISK_KIND

    def __init__(self, safe: str, free: int | None = None, need: int | None = None):
        super().__init__(safe)
        self.free, self.need = free, need


class AskAuthor(SafeError):
    """A rule stop found before anything is streamed: stop and ask the author (exit 4)."""

    kind = "ask"


class LocalError(SafeError):
    """A property of this machine or of the archive (for example a write error); never retried."""

    kind = "local"


class Scrubber:
    """Replaces every known link (its host, query and long token-like query values) by '<link redacted>'.

    Short values, split names, timestamps and the scene's own ID and SHA-1 are not treated as secrets:
    they can appear in log lines and console text, and scrubbing them would garble or refuse those."""

    def __init__(self):
        self._secrets: set[str] = set()

    def add(self, secret: Secret, public=()) -> None:
        u = secret.reveal()
        self._secrets.add(u)
        try:
            parts = urllib.parse.urlsplit(u)
        except ValueError:
            return
        if len(parts.netloc) >= 4:
            self._secrets.add(parts.netloc)
        if len(parts.query) >= 8:
            self._secrets.add(parts.query)
        known = {str(p) for p in public} | set(x_lists.SPLITS)
        for _, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
            if len(v) >= SECRET_VALUE_MIN and v not in known and not _TIMESTAMP_VALUE_RE.match(v):
                self._secrets.add(v)

    def __call__(self, text) -> str:
        s = str(text)
        for sec in sorted(self._secrets, key=len, reverse=True):
            if sec in s:
                s = s.replace(sec, REDACTED)
        return redact(s)


SCRUB = Scrubber()  # replaced by a fresh one at every main() call (no state carried between runs)


def say(*parts, err: bool = False) -> None:
    print(SCRUB(" ".join(str(p) for p in parts)), file=sys.stderr if err else sys.stdout, flush=True)


def safe_reason(e: BaseException) -> str:
    """A message for an exception that never includes its text (urllib errors can carry the link)."""
    if isinstance(e, SafeError):
        return e.safe
    if isinstance(e, urllib.error.HTTPError):
        return f"server status {e.code}"
    if isinstance(e, urllib.error.URLError):
        r = e.reason
        if isinstance(r, (socket.timeout, TimeoutError)):
            return "connection timed out"
        return f"connection failed ({type(r).__name__})"
    if isinstance(e, (socket.timeout, TimeoutError)):
        return "connection timed out"
    if isinstance(e, http.client.IncompleteRead):
        return "stream ended early"
    if isinstance(e, http.client.HTTPException):
        return f"protocol error ({type(e).__name__})"
    if isinstance(e, (tarfile.ReadError, tarfile.CompressionError, EOFError, zlib.error)):
        return f"archive stream error ({type(e).__name__})"
    if isinstance(e, tarfile.TarError):
        return f"archive error ({type(e).__name__})"
    if isinstance(e, OSError):
        return f"system error ({type(e).__name__}, errno {e.errno})"
    return f"unexpected error ({type(e).__name__})"


def _now() -> datetime:
    """The current UTC time (one function, so the tests can move the clock)."""
    return datetime.now(timezone.utc)


def _utc(dt: datetime | None = None) -> str:
    return (dt or _now()).strftime(UTC_FORMAT)


def _parse_utc(s) -> datetime | None:
    try:
        return datetime.strptime(str(s), UTC_FORMAT).replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _record_line(rec: dict) -> str:
    """The JSON line of a log record; raises Refused if it fails the link check (nothing is written)."""
    text = json.dumps(rec, sort_keys=False)
    if SCRUB(text) != text:
        raise Refused("log record failed the link check; not written")
    return text


def _write_line(path: Path, text: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def _append_jsonl(path: Path, rec: dict) -> None:
    _write_line(path, _record_line(rec))


# ---------------------------------------------------------------- network

def _link_policy(uri: str) -> tuple[str, str]:
    try:
        parts = urllib.parse.urlsplit(uri)
        host = (parts.hostname or "").lower()
    except ValueError:
        raise Refused("link refused: not a valid link") from None
    scheme = parts.scheme.lower()
    if scheme == "https" and host:
        return scheme, host
    if scheme == "http" and host in LOOPBACK_HOSTS:
        return scheme, host
    raise Refused("link refused: only TLS links are allowed (plain links only to this machine, for tests)")


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to a TLS link (or, from a loopback origin, to a loopback link)."""

    def __init__(self, loopback_origin: bool):
        super().__init__()
        self.loopback_origin = loopback_origin

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok = True
        try:
            scheme, _ = _link_policy(newurl)
            if scheme == "http" and not self.loopback_origin:
                ok = False
        except Refused:
            ok = False
        if not ok:
            raise Refused(f"redirect refused (status {code}): the target is not an allowed TLS link")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(uri: Secret, timeout: float):
    u = uri.reveal()
    _, host = _link_policy(u)
    handlers: list = [_GuardedRedirect(host in LOOPBACK_HOSTS)]
    if host in LOOPBACK_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(u, method="GET", headers={"Accept-Encoding": "identity"})
    return opener.open(req, timeout=timeout)


class HashingReader:
    """File-like wrapper: every byte read from the response updates the SHA-1 and the byte count."""

    def __init__(self, resp, guard=None):
        self._resp = resp
        self._guard = guard
        self.sha1 = hashlib.sha1()
        self.n = 0
        self._next_check = DISK_CHECK_EVERY

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0 or n > 8 * CHUNK:
            n = CHUNK
        try:
            data = self._resp.read(n)
        except (OSError, http.client.HTTPException) as e:  # receiving side: a transfer error, never a local one
            raise TransferError(safe_reason(e)) from None
        if data:
            self.sha1.update(data)
            self.n += len(data)
            if self._guard is not None and self.n >= self._next_check:
                self._next_check = self.n + DISK_CHECK_EVERY
                self._guard()
        return data

    def drain(self) -> None:
        while self.read(CHUNK):
            pass

    def hexdigest(self) -> str:
        return self.sha1.hexdigest()


class GunzipReader:
    """File-like gzip decompressor over a raw byte stream, for every member in turn (as GNU gzip does;
    tarfile's own 'r|gz' stops after the first member and silently ignores the rest).

    NUL padding between or after members is skipped and counted. Bytes after the last member that do
    not start a new member are counted as trailing bytes and not decompressed (the caller still hashes
    them). Output per call is bounded (max_length), so a highly compressible stream cannot fill memory.
    The latest decompressed output (at least HISTORY_BYTES) is kept for check_archive_end()."""

    def __init__(self, raw):
        self._raw = raw
        self._d = None        # decompressor of the current member; None between members
        self._in = b""        # compressed bytes not yet given to a decompressor
        self._eof = False
        self.members = 0
        self.padding_bytes = 0
        self.trailing_bytes = 0
        self.pos = 0          # decompressed bytes returned so far
        self.history: deque = deque()  # (offset, bytes) of the latest returned output
        self._hist_len = 0

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0 or n > 8 * CHUNK:
            n = CHUNK
        out = b""
        while not out and not self._eof:
            out = self._step(n)
        if out:
            self.history.append((self.pos, out))
            self._hist_len += len(out)
            while self._hist_len - len(self.history[0][1]) >= HISTORY_BYTES:
                self._hist_len -= len(self.history.popleft()[1])
            self.pos += len(out)
        return out

    def _step(self, n: int) -> bytes:
        if self._d is None:  # at the start or between members
            if not self._in:
                self._in = self._raw.read(CHUNK)
                if not self._in:
                    if self.members == 0:
                        raise EOFError("empty stream")
                    self._eof = True
                    return b""
            if self.members:
                rest = self._in.lstrip(b"\x00")
                self.padding_bytes += len(self._in) - len(rest)
                self._in = rest
                if not rest:
                    return b""
            if len(self._in) < 2:
                more = self._raw.read(CHUNK)
                if more:
                    self._in += more
                    return b""
            if self._in[:2] != GZIP_MAGIC:
                if self.members == 0:
                    raise tarfile.ReadError("not a gzip stream")
                self.trailing_bytes += len(self._in)  # the caller drains (and hashes) the rest of the stream
                self._in = b""
                self._eof = True
                return b""
            self._d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            self.members += 1
        if not self._in:
            self._in = self._raw.read(CHUNK)
            if not self._in:
                raise EOFError("stream ended inside a gzip member")
        out = self._d.decompress(self._in, n)
        if self._d.eof:  # checked first: at the end of a member the rest is in unused_data
            self._in = self._d.unused_data
            self._d = None
        else:
            self._in = self._d.unconsumed_tail
        return out


TAIL_MSG = ("data after the end-of-archive marker (a second archive or a damaged header); "
            "the extraction would be incomplete")


def check_archive_end(tar: tarfile.TarFile, gz: GunzipReader) -> int:
    """After tarfile's member loop ended: everything from the end of the last member to the end of the
    decompressed stream must be NUL and hold at least one 512-byte block. Returns that NUL byte count.

    tarfile ends its loop silently at a zero block, at an invalid header after the first member and at
    a short header, so the loop ending alone does not show that the archive was read completely."""
    end = tar.offset
    if not gz.history or gz.history[0][0] > end:
        raise UnsafeArchive("the end of the archive could not be checked")
    nul = 0
    for start, chunk in list(gz.history):
        if start + len(chunk) <= end:
            continue
        part = chunk[max(0, end - start):]
        if part.count(0) != len(part):
            raise UnsafeArchive(TAIL_MSG)
        nul += len(part)
    while True:
        chunk = gz.read(CHUNK)
        if not chunk:
            break
        if chunk.count(0) != len(chunk):
            raise UnsafeArchive(TAIL_MSG)
        nul += len(chunk)
    if nul < tarfile.BLOCKSIZE:
        raise UnsafeArchive("the archive has no end-of-archive marker (it may be cut short)")
    return nul


# ---------------------------------------------------------------- extraction

def _shown(name: str) -> str:
    s = "".join(ch if ch.isprintable() else "?" for ch in str(name))[:80]
    return redact(s)


def member_path(m: tarfile.TarInfo) -> str | None:
    """Normalised relative path of a safe member, None for the archive root; raise UnsafeArchive otherwise."""
    name = m.name
    if not name or "\x00" in name or "\\" in name:
        raise UnsafeArchive(f"member name with forbidden characters ({_shown(name)!r})")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise UnsafeArchive(f"absolute member path ({_shown(name)!r})")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise UnsafeArchive(f"member path with '..' ({_shown(name)!r})")
    if m.issym() or m.islnk():
        raise UnsafeArchive(f"link member ({_shown(name)!r})")
    if m.ischr() or m.isblk() or m.isfifo() or m.isdev():
        raise UnsafeArchive(f"device or FIFO member ({_shown(name)!r})")
    if m.issparse():
        raise UnsafeArchive(f"sparse member ({_shown(name)!r})")
    if not (m.isfile() or m.isdir()):
        raise UnsafeArchive(f"member type not allowed ({_shown(name)!r})")
    if not parts:
        if m.isdir():
            return None
        raise UnsafeArchive("file member without a name")
    return "/".join(parts)


def _fold(rel: str) -> str:
    """The name as a case-insensitive, normalisation-insensitive file system sees it."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", rel).casefold())


def extract_stream(reader, partial: Path, dest: Path | None = None) -> tuple[dict[str, int], dict]:
    """Extract a gzip tar stream member by member into `partial`.

    Returns ({relative path: size}, end counts). With `dest`, each file member is written only if the
    destination volume keeps MIN_FREE_BYTES free after it (C-X2)."""
    files: dict[str, int] = {}
    file_keys: set[str] = set()
    dir_keys: set[str] = set()
    total = 0
    n = 0
    gz = GunzipReader(reader)
    tar = tarfile.open(fileobj=gz, mode="r|", bufsize=CHUNK)
    try:
        for m in tar:
            n += 1
            if n > MAX_MEMBERS:
                raise UnsafeArchive(f"more than {MAX_MEMBERS} members")
            rel = member_path(m)
            if rel is None:
                continue
            key = _fold(rel)
            parts = key.split("/")
            ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
            if any(a in file_keys for a in ancestors):
                raise UnsafeArchive(f"member under a file member ({_shown(rel)!r})")
            if m.isfile():
                if key in file_keys or key in dir_keys:
                    raise UnsafeArchive(f"file member repeated, also ignoring case and Unicode normalisation "
                                        f"({_shown(rel)!r})")
                total += m.size
                if total > MAX_SCENE_BYTES:
                    raise UnsafeArchive(f"extracted size above the per-scene cap of {MAX_SCENE_BYTES // GiB} GiB")
                if dest is not None:
                    disk_guard(dest, MIN_FREE_BYTES + m.size)
                files[rel] = m.size
                file_keys.add(key)
            elif key in file_keys:
                raise UnsafeArchive(f"directory member with the name of a file member ({_shown(rel)!r})")
            else:
                dir_keys.add(key)
            dir_keys.update(ancestors)
            try:
                tar.extract(m, path=partial, set_attrs=True, filter="data")
            except OSError as e:  # writing side only: read errors arrive as TransferError (HashingReader)
                if e.errno in (errno.ENOSPC, errno.EDQUOT):
                    raise DiskGuardStop("no space left on the destination volume while writing a member; "
                                        "stopping cleanly; contingent C-X2 applies") from None
                raise LocalError(f"writing a member failed on this machine ({type(e).__name__}, errno {e.errno}); "
                                 f"not a transfer error, not retried") from None
        tail = check_archive_end(tar, gz)
    finally:
        tar.close()
    if not files:
        raise UnsafeArchive("archive holds no regular file")
    return files, {"gzip_members": gz.members, "gzip_padding_bytes": gz.padding_bytes,
                   "tar_end_nul_bytes": tail, "trailing_bytes": gz.trailing_bytes}


def listing(folder: Path) -> dict[str, int]:
    """Relative path -> size of every file under folder (lstat only; no file is opened)."""
    out: dict[str, int] = {}
    for root, dirs, names in os.walk(folder):
        for d in dirs:
            if os.path.islink(os.path.join(root, d)):
                raise UnsafeArchive("a symbolic link appeared in the extracted folder")
        for nm in names:
            p = os.path.join(root, nm)
            st = os.lstat(p)
            if os.path.islink(p) or not os.path.isfile(p):
                raise UnsafeArchive("a non-regular file appeared in the extracted folder")
            out[Path(os.path.relpath(p, folder)).as_posix()] = st.st_size
    return out


# ---------------------------------------------------------------- disk and trash

def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free


def disk_numbers(free: int, need: int) -> dict:
    """The df numbers of a disk record: free space as df reports it and the space the check required (bytes and
    GiB); never a path."""
    return {"free_bytes": int(free), "required_bytes": int(need), "free_gib": round(free / GiB, 3),
            "required_gib": round(need / GiB, 3)}


def _disk_numbers_of(e: DiskGuardStop, dest: Path) -> dict:
    """disk_numbers of a guard stop; for a write that ran out of space (no measurement) the free space now and
    the 60 GiB floor."""
    if e.free is not None and e.need is not None:
        return disk_numbers(e.free, e.need)
    try:
        free = free_bytes(dest)
    except OSError:
        return {}
    return disk_numbers(free, MIN_FREE_BYTES)


def disk_guard(dest: Path, need: int) -> None:
    free = free_bytes(dest)
    if free < need:
        raise DiskGuardStop(
            f"disk guard: {free / GiB:.1f} GiB free on the destination volume, {need / GiB:.1f} GiB required "
            f"(keep at least {MIN_FREE_BYTES // GiB} GiB free; a scene starts only with free space minus "
            f"{SCENE_ALLOWANCE_BYTES // GiB} GiB of at least {(MIN_FREE_BYTES + WORKING_RESERVE_BYTES) // GiB} GiB). "
            f"Stopping cleanly; contingent C-X2 applies (phase 1: streaming pauses until the author frees space and "
            f"empties the Trash, D is never cut, and resuming is not a deviation; phase 2: no further T scene is "
            f"streamed and T = the T scenes accepted so far if there are at least 20, else stop and ask the author). "
            f"Folders moved to the Trash still use space until the Trash is emptied.", free=free, need=need)


def _unique(folder: Path, base: str) -> Path:
    for i in range(10_000):
        cand = folder / (base if i == 0 else f"{base}_{i}")
        if not cand.exists() and not cand.is_symlink():
            return cand
    raise Refused("no unique name left for a moved folder")


def move_to_trash(path: Path, trash_dir: Path, label: str, dest: Path) -> str:
    """Move a folder into the Trash under a unique name (never delete). Returns a short, path-free note."""
    base = f"x_download_{label}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    try:
        trash_dir.mkdir(parents=True, exist_ok=True)
        target = _unique(trash_dir, base)
        os.rename(path, target)
        return f"Trash/{target.name}"
    except OSError:
        fallback = _unique(dest / PARTIAL_DIR, ".failed_" + base)
        os.rename(path, fallback)
        return f"{PARTIAL_DIR}/{fallback.name} (could not be moved to the Trash; move it there by hand)"


# ---------------------------------------------------------------- one scene

@dataclass
class Job:
    scene_id: str
    split: str
    sha1: str
    uri: Secret = field(repr=False)
    position: int = 1                 # 1-based position in the split order
    selected_as: str = "D"            # "D" or "T" for the initial positions, "replacement" after them


@dataclass
class Attempt:
    ok: bool
    kind: str
    reason: str = ""
    bytes: int = 0
    seconds: float = 0.0
    files: dict | None = None
    moved_to: str | None = None
    info: dict | None = None
    started_utc: str = ""
    disk: dict | None = None          # df numbers of a disk-guard stop (kind "disk")


_NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError, ConnectionError)


def fetch_once(job: Job, dest: Path, trash_dir: Path, timeout: float, attempt_no: int,
               extra: dict | None = None) -> Attempt:
    """One stream of one scene. Kinds: accepted (received), transfer (a transfer failure of rule section 1),
    refused (a link or redirect refused by the link rule; not a transfer failure), sha1_mismatch (a completed
    stream with a wrong SHA-1), archive_refused (complete, SHA-1 matches, the extractor refused the archive),
    local, error, conflict, disk. `extra` (re-stream fields) is added to the accepted record."""
    partial = dest / PARTIAL_DIR / job.scene_id
    if partial.exists() or partial.is_symlink():
        move_to_trash(partial, trash_dir, f"{job.scene_id}_leftover", dest)
    partial.mkdir(parents=True)
    started = _utc()
    t0 = time.monotonic()
    kind = reason = None
    resp = reader = None
    files = info = None
    length = None
    interrupted = False
    archive_problem = False
    disk = None
    try:
        resp = _open(job.uri, timeout)
        status = getattr(resp, "status", None)
        if status != 200:
            raise TransferError(f"server status {status}")
        cl = resp.headers.get("Content-Length")
        length = int(cl) if cl and cl.strip().isdigit() else None
        reader = HashingReader(resp, guard=lambda: disk_guard(dest, MIN_FREE_BYTES))
        files, info = extract_stream(reader, partial, dest)
        n_before = reader.n
        reader.drain()  # bytes after the gzip stream (if any) still enter the SHA-1
        info["trailing_bytes"] += reader.n - n_before
        if length is not None and reader.n != length:
            raise TransferError(f"stream ended after {reader.n} of {length} bytes")
    except tarfile.FilterError as e:
        kind, reason, archive_problem = "archive", f"extraction filter refused a member ({type(e).__name__})", True
    except UnsafeArchive as e:
        kind, reason, archive_problem = "archive", e.safe, True
    except (tarfile.ReadError, tarfile.CompressionError, zlib.error) as e:  # damaged archive data
        kind, reason, archive_problem = "archive", safe_reason(e), True
    except EOFError:  # the raw stream ended inside a gzip member: a short stream
        kind, reason = "transfer", "stream ended inside a gzip member (short stream)"
    except SafeError as e:
        kind, reason = e.kind, e.safe
        if isinstance(e, DiskGuardStop):
            disk = _disk_numbers_of(e, dest)
    except KeyboardInterrupt:
        interrupted = True
    except _NETWORK_ERRORS as e:
        kind, reason = "transfer", safe_reason(e)
        if isinstance(e, urllib.error.HTTPError):
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        kind, reason = "error", f"{safe_reason(e)}; not a transfer failure"
    if archive_problem and not interrupted:
        # Hash the rest of the stream (bytes only) to tell a received archive from a damaged transfer.
        try:
            if reader is None:
                raise TransferError("no stream")
            reader.drain()
            if length is not None and reader.n != length:
                kind, reason = "transfer", f"{reason}; stream ended after {reader.n} of {length} bytes"
            elif reader.hexdigest() == job.sha1:
                kind, reason = "archive_refused", f"{reason}; {AUTHENTIC_NOTE}"
            else:
                kind, reason = "sha1_mismatch", (f"SHA-1 of the received stream differs from the manifest "
                                                 f"({reader.n} bytes received; the extractor had stopped: {reason})")
        except KeyboardInterrupt:
            interrupted = True
        except DiskGuardStop as e:  # C-X2: a failed check before the scene, not a transfer failure
            kind, reason, disk = CX2_DISK_KIND, f"{reason}; {e.safe}", _disk_numbers_of(e, dest)
        except SafeError as e:
            kind, reason = "transfer", f"{reason}; {e.safe}"
        except Exception as e:  # noqa: BLE001
            kind, reason = "transfer", f"{reason}; {safe_reason(e)}"
    if resp is not None:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    seconds = time.monotonic() - t0
    nbytes = reader.n if reader is not None else 0
    if interrupted:
        move_to_trash(partial, trash_dir, f"{job.scene_id}_a{attempt_no}_interrupted", dest)
        raise KeyboardInterrupt  # raised outside any handler: no chained exception text

    if kind is None:
        sha = reader.hexdigest()
        if sha != job.sha1:
            kind = "sha1_mismatch"
            reason = f"SHA-1 of the received stream differs from the manifest ({nbytes} bytes received)"
        else:
            try:
                on_disk = listing(partial)
            except SafeError as e:
                on_disk, kind, reason = None, "local", e.safe
            if on_disk is not None and any(on_disk.get(k) != v for k, v in files.items()):
                kind, reason = "local", "extracted file sizes differ from the archive member sizes"
            if kind is None:
                final = dest / job.split / job.scene_id
                if final.exists() or final.is_symlink():
                    kind, reason = "conflict", "the target folder appeared during the download; nothing overwritten"
                else:
                    rec = {"status": "accepted", "scene": job.scene_id, "split": job.split, "position": job.position,
                           "selected_as": job.selected_as, "bytes": nbytes, "sha1": sha, "seconds": round(seconds, 3),
                           "attempt": attempt_no, "started_utc": started, "accepted_utc": _utc(),
                           "n_files": len(on_disk), "extracted_bytes": int(sum(on_disk.values())),
                           **info, **(extra or {}),
                           "files": [{"path": k, "size": v} for k, v in sorted(on_disk.items())],
                           "tool": "scripts/x_download.py"}
                    try:  # built and checked before the rename: no scene folder without its log line
                        line = _record_line(rec)
                    except Refused as e:
                        kind, reason = "local", f"{e.safe}; nothing accepted"
                    else:
                        final.parent.mkdir(parents=True, exist_ok=True)
                        os.rename(partial, final)
                        try:
                            _write_line(dest / LOG_NAME, line)
                        except OSError as e:
                            os.rename(final, partial)  # undo: the folder goes back and then to the Trash
                            kind, reason = "local", (f"the download log could not be written ({type(e).__name__}); "
                                                     f"nothing accepted")
                        else:
                            return Attempt(ok=True, kind="accepted", bytes=nbytes, seconds=seconds, files=on_disk,
                                           info=info, started_utc=started)

    moved = move_to_trash(partial, trash_dir, f"{job.scene_id}_a{attempt_no}", dest)
    return Attempt(ok=False, kind=kind, reason=reason, bytes=nbytes, seconds=seconds, moved_to=moved,
                   started_utc=started, disk=disk if kind == CX2_DISK_KIND else None)


# ---------------------------------------------------------------- the state of each position (from the logs)

def _jsonl(path: Path) -> list[dict]:
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and isinstance(r.get("scene"), str):
                out.append(r)
    return out


@dataclass
class SceneState:
    scene: str
    accepted: dict | None = None      # the latest accepted (received) log record
    n_accepted: int = 0               # accepted records of the scene (more than one after a re-stream)
    g0x: dict | None = None           # the latest G0-X result line
    attempts: int = 0                 # every stream the tool started for the scene (its attempt numbers)
    mismatches: int = 0               # SHA-1 mismatches while the scene was being acquired (re-streams apart)
    transfer_failures: int = 0        # transfer failures of rule section 1 (kind "transfer" only)
    archive_refusals: int = 0         # complete streams with the manifest SHA-1 that the extractor refused
    first_attempt: datetime | None = None   # the first attempt under rule section 1 (start of the 24 h clock)
    last_transfer: datetime | None = None
    restream_mismatches: int = 0      # SHA-1 mismatches of re-streams since the latest receipt

    def received(self) -> bool:
        """Received under rule section 1: a complete stream whose SHA-1 equals the manifest value (an accepted
        record, or a stream whose matching archive the extractor refused)."""
        return self.accepted is not None or self.archive_refusals > 0

    def g0x_failed(self) -> bool:
        if self.g0x is None or not self.received():  # items 3 to 5 are checked on received scenes only
            return False
        items = self.g0x.get("failed_items") or []
        return any(isinstance(i, int) and i in G0X_REPLACING_ITEMS for i in items)

    def outcome(self) -> str:
        """received (G0-X pending), passed, failed_g0x, failed_item2, not_received, or open."""
        if self.g0x_failed():
            return "failed_g0x"
        if self.accepted is not None:
            return "passed" if self.g0x is not None else "received"
        if self.mismatches >= MISMATCHES_TO_FAIL:
            return "failed_item2"
        if (self.transfer_failures >= TRANSFER_FAILURES_TO_GIVE_UP and self.first_attempt is not None
                and self.last_transfer is not None and self.last_transfer - self.first_attempt >= GIVE_UP_AFTER):
            return "not_received"
        return "open"

    def not_received(self) -> bool:
        """Resolved without ever being received (a transfer give-up or a G0-X item 2 failure)."""
        return self.outcome() in NOT_RECEIVED_OUTCOMES and not self.received()


COUNTS = ("received", "passed")
OUTCOME_TEXT = {"received": "received (G0-X result pending)", "passed": "received and passed G0-X",
                "failed_g0x": "failed G0-X (items 3 to 5), replaced",
                "failed_item2": "not received: failed G0-X item 2 (second SHA-1 mismatch), replaced",
                "not_received": "not received (transfer failures), replaced"}


def _earliest(a: datetime | None, b: datetime | None) -> datetime | None:
    return b if a is None or (b is not None and b < a) else a


def read_states(dest: Path, manifest_records: dict[str, dict]) -> dict[str, SceneState]:
    """Per scene: the accepted records (matching the manifest SHA-1 and split), the attempt counts and
    times from the failure log, and the latest G0-X result.

    Only kind "transfer" counts as a transfer failure, and only the rule's attempts (ATTEMPT_KINDS and
    the first accepted record) set the start of the 24 h clock. Re-stream records (a scene already
    received) never enter the acquisition counts; their SHA-1 mismatches since the latest receipt are
    counted apart."""
    states: dict[str, SceneState] = {}

    def st(sid: str) -> SceneState:
        return states.setdefault(sid, SceneState(sid))

    first_accepted: dict[str, datetime | None] = {}
    for r in _jsonl(Path(dest) / LOG_NAME):
        m = manifest_records.get(r["scene"])
        if r.get("status") == "accepted" and m and r.get("sha1") == m.get("sha1") and r.get("split") == m.get("split"):
            s = st(r["scene"])
            s.accepted = r
            s.n_accepted += 1
            if not r.get("restream"):
                first_accepted[s.scene] = _earliest(first_accepted.get(s.scene), _parse_utc(r.get("started_utc")))
    restream_records: list[dict] = []
    for r in _jsonl(Path(dest) / FAIL_LOG_NAME):
        if r.get("status") != "failed":
            continue
        s = st(r["scene"])
        if r.get("stream_started") is not False:  # a disk check before a scene started no stream
            s.attempts += 1
        if r.get("restream"):
            restream_records.append(r)
            continue
        kind = r.get("kind")
        t = _parse_utc(r.get("started_utc")) or _parse_utc(r.get("utc"))
        if kind in ATTEMPT_KINDS:
            s.first_attempt = _earliest(s.first_attempt, t)
        if kind == "sha1_mismatch":
            s.mismatches += 1
        elif kind in TRANSFER_KINDS:
            s.transfer_failures += 1
            if t is not None and (s.last_transfer is None or t > s.last_transfer):
                s.last_transfer = t
        elif kind == "archive_refused":
            s.archive_refusals += 1
    for r in restream_records:
        s = states[r["scene"]]
        if r.get("kind") == "sha1_mismatch" and r.get("receipts_before") == s.n_accepted:
            s.restream_mismatches += 1
    for r in _jsonl(Path(dest) / G0X_LOG_NAME):
        st(r["scene"]).g0x = r
    for s in states.values():  # accepted attempts count in the attempt numbers; the first one is a rule attempt
        s.attempts += s.n_accepted
        s.first_attempt = _earliest(s.first_attempt, first_accepted.get(s.scene))
    return states


# ---------------------------------------------------------------- code round R4a: the re-stream readers
# QA11 (b), DEC22 item 8 and critique M1 (15 Dec 2026): a T scene streamed again for reason "cache" after T is
# complete holds phase 2 until x_phase2.py check --rasters --scene ID has reproduced its item 8 counts. These are
# the one reader of that state (INTERFACES.md section 20.18): pure, standard library, no file call; the states come
# from read_states (x_g0x.scene_states, gate-checked) and the phase2 section is the JSON object of the T log.
# x_g0x imports this module, never the reverse.

RASTER_CHECK_KIND = "t_raster_check"  # the phase2 event of x_phase2.py check --rasters (one schema)


def restreamed_t_scenes(states: dict[str, SceneState], t_scenes) -> list[tuple[str, str | None]]:
    """(scene, accepted_utc) in ``t_scenes`` order for each scene whose latest accepted record is a re-stream for
    reason "cache" (restream true, restream_reason "cache"); accepted_utc is None when the record has no string
    time. C1 re-streams, plain receipts and scenes without a state are never listed. Under QA11 (b) a C1 re-stream
    is refused once T is complete and a T cache re-stream is allowed only then, so the latest accepted record of a
    T scene with a cache re-stream is that re-stream."""
    if isinstance(t_scenes, (str, bytes)):
        raise TypeError("t_scenes is a list of scene IDs")
    out: list[tuple[str, str | None]] = []
    for sid in t_scenes:
        st = states.get(sid)
        rec = st.accepted if st is not None else None
        if isinstance(rec, dict) and rec.get("restream") is True and rec.get("restream_reason") == "cache":
            utc = rec.get("accepted_utc")
            out.append((sid, utc if isinstance(utc, str) else None))
    return out


def _raster_check_passes(phase2_section) -> dict[str, list[datetime]]:
    """Scene -> the times of its passing entries (ok true, a valid UTC) in the t_raster_check events of the
    phase2 section; a section, an event list or an entry out of form gives nothing (fail-closed)."""
    out: dict[str, list[datetime]] = {}
    events = phase2_section.get("events") if isinstance(phase2_section, dict) else None
    if not isinstance(events, list):
        return out
    for e in events:
        if not (isinstance(e, dict) and e.get("kind") == RASTER_CHECK_KIND and isinstance(e.get("scenes"), list)):
            continue
        for x in e["scenes"]:
            if isinstance(x, dict) and isinstance(x.get("scene"), str) and x.get("ok") is True \
                    and isinstance(x.get("utc"), str):
                t = _parse_utc(x["utc"])
                if t is not None:
                    out.setdefault(x["scene"], []).append(t)
    return out


def pending_t_restreams(states: dict[str, SceneState], t_scenes, phase2_section) -> list[str]:
    """The scenes of ``restreamed_t_scenes(states, t_scenes)`` (t_scenes order) that no passing t_raster_check
    entry of ``phase2_section`` releases: an entry {scene, ok: true, utc} whose utc is strictly later than the
    re-stream's accepted_utc. A re-stream time that does not parse keeps the scene pending (fail-closed). The
    consumers refuse (x_phase2, xguard: exit 2) or report the scene as held (x_g0x labels: exit 4)."""
    passes = _raster_check_passes(phase2_section)
    out: list[str] = []
    for sid, utc in restreamed_t_scenes(states, t_scenes):
        t0 = _parse_utc(utc) if utc is not None else None
        if t0 is None or not any(t > t0 for t in passes.get(sid, ())):
            out.append(sid)
    return out


def restream_pending_text(scenes, what: str) -> str:
    """The one text of a pending T re-stream (consumers add their own consequence)."""
    if isinstance(scenes, (str, bytes)):
        raise TypeError("scenes is a list of scene IDs")
    ids = [str(s) for s in scenes]
    if not ids:
        raise ValueError("no pending re-streamed T scene")
    return (f"T scene(s) {', '.join(ids)} were streamed again for reason cache and wait for x_phase2.py check "
            f"--rasters --scene ID (QA11 (b), DEC22 item 8); {what} waits")


@dataclass
class SplitPlan:
    state: str                        # complete, open, exhausted or systematic
    n_pass: int
    next_index: int | None            # 0-based index of the first unresolved position
    resolved: list                    # (position, scene, outcome) in order


def plan_split(order: list[str], states: dict[str, SceneState], size: int) -> SplitPlan:
    """Walk the split order: resolved positions in order up to the first unresolved one.

    Three consecutive positions that are not received (a transfer give-up or a G0-X item 2 failure, in any
    mix) are a systematic failure (rule section 1); a received position breaks the sequence."""
    n_pass = consecutive = 0
    resolved = []
    for i, sid in enumerate(order):
        if n_pass == size:
            return SplitPlan("complete", n_pass, None, resolved)
        state = states.get(sid) or SceneState(sid)
        oc = state.outcome()
        if oc == "open":
            return SplitPlan("open", n_pass, i, resolved)
        resolved.append((i + 1, sid, oc))
        if oc in COUNTS:
            n_pass += 1
            consecutive = 0
        elif state.not_received():
            consecutive += 1
            if consecutive >= CONSECUTIVE_NOT_RECEIVED_STOP:
                return SplitPlan("systematic", n_pass, None, resolved)
        else:
            consecutive = 0
    return SplitPlan("complete" if n_pass == size else "exhausted", n_pass, None, resolved)


# ---------------------------------------------------------------- contingent C-X2 in phase 2 (the cut of T)

def cx2_records(records: list[dict]) -> list[dict]:
    """The C-X2 records among failure-log records, in the order given: status "failed", kind "disk", split
    "public" and not a re-stream (a re-stream is no position of the walk). Each is the record of a phase-2 disk
    check that failed before a scene, or of a phase-2 stream stopped because the free space fell below 60 GiB
    ("a failed check before that scene, not a transfer failure", rule section 14 C-X2). Phase 1 never writes
    one (its disk failures pause streaming; D is never cut)."""
    return [r for r in records if r.get("status") == "failed" and r.get("kind") == CX2_DISK_KIND
            and r.get("split") == x_draw.T_SPLIT and not r.get("restream")]


def cx2_cut_index(order: list[str], records: list[dict]) -> int | None:
    """The 0-based index in the public order of the earliest position named by a C-X2 record (cx2_records), or
    None; records of scenes outside the order are ignored."""
    index = {sid: i for i, sid in enumerate(order)}
    cuts = [index[r["scene"]] for r in cx2_records(records) if r["scene"] in index]
    return min(cuts) if cuts else None


def cx2_verdict(plan: SplitPlan, cut: int | None, t_min: int) -> tuple[str | None, list[str]]:
    """What a logged C-X2 cut means for T (rule section 14 C-X2: "In phase 2, if the condition fails, no further
    T scene is streamed and T = the T scenes accepted so far, provided there are at least 20 ...; with fewer than
    20, stop and ask the author"), shared by this tool and scripts/x_g0x.py (complete_t).

    Returns (verdict, scenes resolved at or after the cut): None when no cut lies inside the walk (the resolved
    positions and the first unresolved one; a cut beyond a complete walk removes nothing); "after" when a
    position at or after the cut was resolved (streaming went on after a cut: stop and ask the author); "below"
    when fewer than t_min scenes were accepted before it (stop and ask the author); "cut" when T = the scenes
    accepted before it."""
    walk = [pos - 1 for pos, _sid, _oc in plan.resolved] + ([plan.next_index] if plan.next_index is not None else [])
    if cut is None or not walk or cut > max(walk):
        return None, []
    after = [sid for pos, sid, _oc in plan.resolved if pos - 1 >= cut]
    if after:
        return "after", after
    if plan.n_pass < t_min:
        return "below", []
    return "cut", []


# ---------------------------------------------------------------- code round R4a: T re-streams once T is complete
# Plan question QA11 (b) with DEC22 items 8 and 13 (15 Dec 2026): once T is complete without a cut, a re-stream that
# could change T is refused, and the only T re-stream left is the raster-only re-stream of an accepted T scene with
# the author's approval time, bounded by the scene's latest receipt and by the failing x_phase2.py check --rasters
# entry it answers. The failing check is read from the phase2 section of the default public G0-X log (the T log,
# x_holds.default_log); the downloader never writes that log.

T_LOG_SECTION = "phase2"  # the section of the T log written by x_phase2.py (x_tcachelist.PHASE2_SECTION; tested equal)


def t_complete_without_cut(plan: SplitPlan, verdict: str | None, t_min: int | None = None) -> bool:
    """T is complete without a cut (QA11 (b)): no logged C-X2 cut lies inside the public walk (``verdict``, the
    first value of cx2_verdict, is None) and the walk is complete (the T size received) or the public order is
    exhausted with at least ``t_min`` (default T_MIN, read at call time) received, "T = those scenes" (rule section
    1). The downloader's own computation from plan_split and cx2_verdict (it never imports x_g0x); it agrees with
    x_g0x.complete_t ending T as "complete" or "public order exhausted" (a test pins it). Received scenes whose
    G0-X result is pending count, as they count towards T: a re-stream refused on this basis could change T."""
    need = T_MIN if t_min is None else t_min
    return verdict is None and (plan.state == "complete" or (plan.state == "exhausted" and plan.n_pass >= need))


def _failing_check_problem(sid: str, approved: datetime, accepted: datetime, phase2_section) -> str | None:
    """DEC22 item 13: the failing check that a raster-only T re-stream answers, or why there is none. None when the
    latest t_raster_check entry of ``sid`` in ``phase2_section`` (the phase2 section of the T log) whose own utc is
    strictly later than the scene's latest receipt (``accepted``) failed (ok false) and ``approved`` is strictly
    later than it. Only the entry's own utc says whether the check read the raster of that receipt, as in
    pending_t_restreams: a check that overlaps a re-stream is no check of the new receipt, however late its event
    was written. The later of the entry's utc and its event's utc orders the entries and bounds the approval (the
    event is written after the check).
    Fail-closed: a section that is not an object, events that are not a list, an event that is not an object, a
    t_raster_check event whose scenes are not a list, an entry that is not an object with a string scene, and an
    entry of ``sid`` without a boolean ok, a valid utc and a valid event utc are refusals, never read past; other
    kinds of events and entries of other scenes are read past. Pure: no file call."""
    first = (f"run x_phase2.py check --rasters --scene {sid} first, so that the re-stream answers a failing check "
             f"(DEC22 item 13)")
    form = "the phase2 section of the T log (logs/x_phase2_checks.json) is not in the expected form"
    if phase2_section is None:
        phase2_section = {}
    if not isinstance(phase2_section, dict):
        return f"{form} (not a JSON object); the failing check cannot be read (DEC22 item 13)"
    events = phase2_section.get("events", [])
    if not isinstance(events, list):
        return f"{form} (its events are not a list); the failing check cannot be read (DEC22 item 13)"
    latest: tuple[datetime, bool] | None = None
    for e in events:
        if not isinstance(e, dict):
            return f"{form} (an event is not a JSON object); the failing check cannot be read (DEC22 item 13)"
        if e.get("kind") != RASTER_CHECK_KIND:
            continue
        entries = e.get("scenes")
        if not isinstance(entries, list):
            return (f"{form} (a t_raster_check event has no list of scenes); the failing check cannot be read "
                    f"(DEC22 item 13)")
        for x in entries:
            if not isinstance(x, dict) or not isinstance(x.get("scene"), str):
                return (f"{form} (a t_raster_check entry is not an object naming its scene); the failing check cannot "
                        f"be read (DEC22 item 13)")
            if x["scene"] != sid:
                continue
            t = _parse_utc(x["utc"]) if isinstance(x.get("utc"), str) else None
            te = _parse_utc(e["utc"]) if isinstance(e.get("utc"), str) else None
            if t is None or te is None or not isinstance(x.get("ok"), bool):
                return (f"a t_raster_check entry of {sid} in the T log is not in the expected form (a boolean ok, a "
                        f"UTC time and its event's UTC time); the failing check cannot be read (DEC22 item 13)")
            if t <= accepted:  # the entry's own utc: no check of the latest receipt
                continue
            t = max(t, te)
            if latest is None or t >= latest[0]:
                latest = (t, x["ok"])
    if latest is None:
        return (f"{sid}: no x_phase2.py check --rasters entry of the scene after its latest receipt ({_utc(accepted)}) "
                f"in the T log; {first}")
    if latest[1]:
        return (f"{sid}: its latest x_phase2.py check --rasters entry ({_utc(latest[0])}) passed, so there is no "
                f"failing check for the re-stream to answer; {first}")
    if approved <= latest[0]:
        return (f"--approved {_utc(approved)} is not later than the failing x_phase2.py check --rasters entry of {sid} "
                f"({_utc(latest[0])}) that the re-stream answers (DEC22 item 13)")
    return None


def _t_cache_approval_problem(sid: str, st: SceneState | None, approved: str | None) -> str | None:
    """The approval of a raster-only T re-stream (QA11 (b), DEC22 item 13), or None: --approved is required (its form
    was checked by prepare_run), not in the future, later than the scene's latest receipt (accepted_utc) and later
    than the failing check it answers (_failing_check_problem), read from the phase2 section of the default public
    G0-X log only when the time bounds hold. A log that cannot be read refuses (fail-closed)."""
    if approved is None:
        return (f"{sid}: a raster-only re-stream of a T scene needs --approved UTC, the time of the author's approval "
                f"(QA11 (b), DEC22 item 13)")
    when, now = _parse_utc(approved), _now()
    if when is None:  # prepare_run refuses a time out of form first
        return "--approved is not a UTC time of the form YYYY-MM-DDTHH:MM:SSZ (DEC22 item 13)"
    if when > now:
        return f"--approved {approved} lies in the future (now {_utc(now)}) (DEC22 item 13)"
    rec = st.accepted if st is not None else None
    utc = rec.get("accepted_utc") if isinstance(rec, dict) else None
    acc = _parse_utc(utc) if isinstance(utc, str) else None
    if acc is None:
        return f"{sid}: its latest receipt has no valid accepted_utc, so the approval cannot be bounded (DEC22 item 13)"
    if when <= acc:
        return (f"--approved {approved} is not later than the scene's latest receipt ({_utc(acc)}); the approval "
                f"answers a failing check of that receipt (DEC22 item 13)")
    try:
        data = x_holds.read_g0x_log(x_holds.default_log(x_holds.PUBLIC))
    except (x_holds.HoldLogError, x_holds.RealLogRefused, OSError):
        return ("the G0-X log of the public split (logs/x_phase2_checks.json), which holds the failing check the "
                "re-stream answers, cannot be read (DEC22 item 13)")
    return _failing_check_problem(sid, when, acc, data.get(T_LOG_SECTION))


# ---------------------------------------------------------------- the run

@dataclass
class RunContext:
    dest: Path
    trash_dir: Path
    timeout: float
    set_name: str
    split: str
    size: int
    initial_size: int
    order: list
    manifest_records: dict
    entries: dict                     # scene -> x_lists scene record of the fresh list (uri, sha1, split)
    scenes: list | None = None        # --scenes: the next positions to stream, in order
    restream: tuple | None = None     # --restream: (scene, reason) of one received scene to stream again
    approved: str | None = None       # --approved: the approval time of a raster-only T re-stream (QA11 (b))


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def _make_job(ctx: RunContext, index: int) -> tuple[Job | None, str]:
    """The job for a position, or (None, reason) for a rule stop (stop and ask the author)."""
    sid = ctx.order[index]
    m = ctx.manifest_records[sid]
    s = ctx.entries.get(sid)
    if s is None or s.split != ctx.split:
        return None, (f"{sid}: the fresh {ctx.split} list does not hold this scene, which is the next to stream: stop "
                      f"and ask the author (rule section 1; the draw is never repeated)")
    if s.sha1 != m.get("sha1"):
        return None, (f"{sid}: the SHA-1 in the fresh list differs from the frozen scene manifest: stop and ask the "
                      f"author (rule section 1; the draw is never repeated)")
    pos = index + 1
    return Job(scene_id=sid, split=ctx.split, sha1=m["sha1"], uri=s.uri, position=pos,
               selected_as=ctx.set_name if pos <= ctx.initial_size else "replacement"), ""


def _summary(ctx: RunContext, plan: SplitPlan) -> str:
    pending = sum(1 for _, _, oc in plan.resolved if oc == "received")
    nxt = (f"; next position {plan.next_index + 1} ({ctx.order[plan.next_index]})"
           if plan.next_index is not None else "")
    return (f"x_download: {ctx.set_name} ({ctx.split}): {plan.n_pass} of {ctx.size} received so far "
            f"({pending} with the G0-X result pending), {len(plan.resolved)} position(s) resolved{nxt}")


def _own_walk_stop(set_name: str, split: str, plan: SplitPlan, size: int, *, before: bool = True) -> str | None:
    """The rule stop of the set's own walk (rule section 1: three consecutive positions not received, a systematic
    failure; or the order exhausted before the set is complete, below T_MIN for T), or None. prepare_run reports
    it before every other check of the run (author decision S1 (15) of 8 Dec 2026; ``before``: nothing is
    streamed), and _end_of_order prints the same text when a run's walk ends there."""
    halt = "nothing is streamed; " if before else ""
    if plan.state == "systematic":
        last = ", ".join(f"position {pos} {OUTCOME_TEXT[oc].split(',')[0]}"
                         for pos, _, oc in plan.resolved[-CONSECUTIVE_NOT_RECEIVED_STOP:])
        return (f"{CONSECUTIVE_NOT_RECEIVED_STOP} consecutive positions of the {split} order were not received "
                f"({last}): a systematic failure; {halt}stop and ask the author (rule section 1)")
    need = T_MIN if set_name == "T" else size
    if plan.state == "exhausted" and plan.n_pass < need:
        return (f"the {split} order is exhausted with {plan.n_pass} scenes received (at least {need} needed): "
                f"{halt}stop and ask the author (rule section 1)")
    return None


def _end_of_order(ctx: RunContext, plan: SplitPlan) -> int:
    if plan.state == "systematic":
        say(f"x_download: {_own_walk_stop(ctx.set_name, ctx.split, plan, ctx.size, before=False)}", err=True)
        return EXIT_ASK
    if plan.state == "complete":
        say(f"x_download: {ctx.set_name} is complete: {plan.n_pass} of {ctx.size} scenes received "
            f"(the final set also needs the G0-X results; rule section 1)")
        return 0
    if ctx.set_name == "T" and plan.n_pass >= T_MIN:
        say(f"x_download: the public order is exhausted with {plan.n_pass} T scenes received: T = these scenes "
            f"(rule section 1; logged like a C-X2 cut)")
        return 0
    say(f"x_download: {_own_walk_stop(ctx.set_name, ctx.split, plan, ctx.size, before=False)}", err=True)
    return EXIT_ASK


def _stop_message(kind: str, st: SceneState) -> str:
    if kind in TRANSFER_KINDS or kind == "sha1_mismatch":
        first = _utc(st.first_attempt) if st.first_attempt else "unknown"
        return (f"not received yet ({st.transfer_failures} transfer failure(s) and {st.mismatches} SHA-1 mismatch(es) "
                f"so far; first attempt {first}). The scene is replaced only after at least "
                f"{TRANSFER_FAILURES_TO_GIVE_UP} transfer failures with the latest at least 24 h after the first "
                f"attempt, or a second SHA-1 mismatch (rule section 1). Streaming stops at this position; run again "
                f"later, with a fresh list if the links expired")
    if kind == "archive_refused":
        return ("the received archive (SHA-1 matches) was refused by the extractor: streaming halts. Check the "
                "extractor against its synthetic tests (rule section 1): an implementation error found there is "
                "fixed and the scene streamed again; if none is found, the scene fails G0-X item 3, recorded in "
                f"{G0X_LOG_NAME}, and the next run goes on with the next position; stop and ask the author "
                "(author decision S1 (7) of 8 Dec 2026)")
    if kind == "conflict":
        return "a folder conflict; nothing overwritten; streaming stops at this position"
    if kind == "refused":
        return ("the link or a redirect was refused by the link rule (TLS only). This is not a transfer failure under "
                "rule section 1 (its list: an interrupted or short stream, a network or server error, an expired "
                "link) and not an attempt: it is not retried, not counted towards the three transfer failures and "
                "does not start the 24 h clock. Streaming stops at this position; look at the list (or the "
                "redirect) before running again")
    return "not a transfer failure and not a G0-X result; fix the cause and run again (streaming stops here)"


def _dry_run(ctx: RunContext, plan: SplitPlan) -> int:
    say(_summary(ctx, plan))
    for pos, sid, oc in plan.resolved:
        say(f"  position {pos} {sid}: {OUTCOME_TEXT[oc]}")
    if plan.next_index is None:
        rc = _end_of_order(ctx, plan)
        say("x_download: dry run, no network access, nothing written")
        return rc
    if ctx.scenes:
        idx = [i for i in range(plan.next_index, len(ctx.order)) if ctx.order[i] in ctx.scenes]
    else:
        idx = list(range(plan.next_index, min(len(ctx.order), plan.next_index + ctx.size - plan.n_pass)))
    n = len(idx)
    say(f"x_download: {n} to download at least (the next positions in order; more only if some fail)")
    ok = stops = 0
    for k, i in enumerate(idx, 1):
        sid = ctx.order[i]
        job, why = _make_job(ctx, i)
        status = "download"
        if job is None:
            stops += 1
            status = "STOP: " + why
        else:
            final = ctx.dest / ctx.split / sid
            if final.exists() or final.is_symlink():
                status = "CONFLICT (folder without an accepted log line)"
            else:
                try:
                    _link_policy(job.uri.reveal())
                    ok += 1
                except Refused:
                    status = "link refused"
        say(f"  [{k}/{n}] position {i + 1} {sid} ({ctx.split}): {status}")
    say(f"  links passing the link rule (TLS; plain links only to this machine): {ok} of {n}")
    free = free_bytes(ctx.dest)
    need = START_FREE_BYTES
    say(f"  free on the destination volume: {free / GiB:.1f} GiB; each scene starts only with at least "
        f"{need / GiB:.0f} GiB free ({'met now' if free >= need else 'NOT met now: contingent C-X2'})")
    say("x_download: dry run, no network access, nothing written")
    if stops:  # author decision S1 (8), DEC11 decision 10: the real run would stop there (R1: a stop comes first)
        say(f"x_download: the fresh {ctx.split} list stops the run at {stops} listed position(s): stop and ask the "
            f"author (rule section 1; author decision S1 (8) of 8 Dec 2026)", err=True)
        return EXIT_ASK
    return 0 if ok == n else 1


def _failure_record(ctx: RunContext, job: Job, att: Attempt, attempt_no: int, extra: dict | None = None) -> dict:
    disk = {"check": DISK_DURING, **(att.disk or {})} if att.kind == CX2_DISK_KIND else {}
    return {"status": "failed", "scene": job.scene_id, "split": ctx.split, "position": job.position,
            "selected_as": job.selected_as, "attempt": attempt_no, "kind": att.kind,
            "rule_attempt": att.kind in ATTEMPT_KINDS, "transfer_failure": att.kind in TRANSFER_KINDS,
            **(extra or {}), **disk, "reason": SCRUB(att.reason), "bytes": att.bytes, "seconds": round(att.seconds, 3),
            "started_utc": att.started_utc, "utc": _utc(), "moved_to": att.moved_to, "tool": "scripts/x_download.py"}


def _disk_record(ctx: RunContext, job: Job, numbers: dict) -> dict:
    """The C-X2 record of a phase-2 disk check that failed before a scene (author decision R3 (i), 8 Dec 2026): the
    form cx2_records reads (status "failed", kind "disk", split "public", the scene that would have been
    streamed), with the df numbers; no stream was started, so it is no attempt of the tool or of the rule."""
    now = _utc()
    return {"status": "failed", "scene": job.scene_id, "split": ctx.split, "position": job.position,
            "selected_as": job.selected_as, "attempt": None, "stream_started": False, "kind": CX2_DISK_KIND,
            "rule_attempt": False, "transfer_failure": False, "check": DISK_BEFORE, **numbers,
            "reason": (f"C-X2: the disk check before the scene failed (free {numbers.get('free_gib')} GiB, required "
                       f"{numbers.get('required_gib')} GiB); no further T scene is streamed (rule section 14)"),
            "bytes": 0, "seconds": 0.0, "started_utc": now, "utc": now, "moved_to": None,
            "tool": "scripts/x_download.py"}


def _cut_status(dest: Path, order: list, plan: SplitPlan) -> tuple[str | None, str]:
    """(cx2_verdict of the C-X2 records in <dest>/download_failures.jsonl for this walk of the public order, the
    message for it; "" when the verdict is None). Shared by _cut_check and prepare_run."""
    records = _jsonl(Path(dest) / FAIL_LOG_NAME) if Path(dest).is_dir() else []
    cut = cx2_cut_index(order, records)
    verdict, after = cx2_verdict(plan, cut, T_MIN)
    if verdict is None:
        return None, ""
    where = f"a C-X2 cut is logged at public position {cut + 1} ({order[cut]})"
    if verdict == "after":
        return verdict, (f"{where}, but position(s) at or after it were resolved later ({', '.join(after)}), although "
                         f"no further T scene is streamed after a cut: nothing is streamed; stop and ask the author "
                         f"(rule section 14 C-X2)")
    if verdict == "below":
        return verdict, (f"{where} with {plan.n_pass} T scene(s) accepted before it, fewer than {T_MIN}: no further T "
                         f"scene is streamed; stop and ask the author (rule section 14 C-X2)")
    pending = sum(1 for _, _, oc in plan.resolved if oc == "received")
    return verdict, (f"T is fixed: {where}, so no further T scene is streamed and T = the {plan.n_pass} scene(s) "
                     f"accepted before it ({pending} with the G0-X result pending; cut under contingent C-X2, rule "
                     f"section 14)")


def _cut_check(ctx: RunContext, plan: SplitPlan) -> int | None:
    """Set T only (author decision R3 (iii), 8 Dec 2026): once a C-X2 record of the public split exists, no further
    public scene is streamed. Returns None when no cut lies inside the walk; else 0 with T fixed at the scenes
    accepted before the cut (at least T_MIN), or EXIT_ASK (stop and ask the author: fewer than T_MIN before the
    cut, or a position resolved at or after it; prepare_run already raises AskAuthor for these before any other
    check of a set T run, review F3 of round 3)."""
    if ctx.set_name != "T":
        return None
    verdict, text = _cut_status(ctx.dest, ctx.order, plan)
    if verdict is None:
        return None
    if verdict != "cut":
        say(f"x_download: {text}", err=True)
        return EXIT_ASK
    say(f"x_download: {text}")
    return 0


def run(ctx: RunContext, *, dry_run: bool = False) -> int:
    if ctx.restream is not None:
        return run_restream(ctx, dry_run=dry_run)
    dest = ctx.dest
    states = read_states(dest, ctx.manifest_records) if dest.is_dir() else {}
    plan = plan_split(ctx.order, states, ctx.size)
    for sid in ctx.scenes or []:
        for pos, rsid, oc in plan.resolved:
            if rsid == sid:
                say(f"{sid} (position {pos}): {'already accepted' if oc in COUNTS else 'already resolved'} "
                    f"({OUTCOME_TEXT[oc]}), skipped")
    rc = _cut_check(ctx, plan)  # phase 2: no further T scene after a logged C-X2 cut (rule section 14)
    if rc is not None:
        if dry_run:
            say("x_download: dry run, no network access, nothing written")
        return rc
    if dry_run:
        return _dry_run(ctx, plan)
    if not hasattr(tarfile, "data_filter"):
        say("x_download: this Python has no tarfile extraction filters (3.12 or later is required)", err=True)
        return 2
    say(_summary(ctx, plan))
    dest.mkdir(parents=True, exist_ok=True)
    transfer_this_run: dict[str, int] = {}
    n_ok = 0
    while True:
        states = read_states(dest, ctx.manifest_records)
        plan = plan_split(ctx.order, states, ctx.size)
        if plan.next_index is None:
            rc = _end_of_order(ctx, plan)
            say(f"x_download: {n_ok} scene(s) received in this run")
            return rc
        i = plan.next_index
        sid = ctx.order[i]
        if ctx.scenes is not None and sid not in ctx.scenes:
            say(f"x_download: the scenes named with --scenes are resolved ({n_ok} received in this run); the next "
                f"position is {i + 1} ({sid})")
            return 0
        job, why = _make_job(ctx, i)
        tag = f"[position {i + 1}] {sid} ({ctx.split})"
        if job is None:
            say(f"{tag}: {why}", err=True)
            return EXIT_ASK
        final = dest / ctx.split / sid
        if final.exists() or final.is_symlink():
            say(f"{tag}: CONFLICT: {ctx.split}/{sid} exists without a matching accepted log line; not touched "
                f"(move it to the Trash to stream the scene again); streaming stops at this position", err=True)
            return 1
        try:
            disk_guard(dest, START_FREE_BYTES)
        except DiskGuardStop as e:
            if ctx.set_name == "T" and i == 0:
                # Author decision S1 (3): before the first T position phase 2 has not started, so this is the S1 (3)
                # refusal (exit 2, no record, no cut), and only it is printed, with the free space the failed check
                # measured (B1 minor (iii) of DEVIATIONS.md entry 28 (e), plan question QA12, code round R4a: the
                # C-X2 text of the guard, "phase 2: no further T scene is streamed ...", no longer comes first).
                free = e.free if e.free is not None else free_bytes(dest)
                say(f"x_download: refused: {_phase_two_start_text(free)}", err=True)
                return 2
            say(f"{tag}: {e.safe}", err=True)
            if ctx.set_name != "T":
                return EXIT_DISK  # phase 1: streaming pauses until the author has freed space (D is never cut)
            try:  # phase 2: the failed check before this scene is the C-X2 cut, logged (author decision R3 (i))
                _append_jsonl(dest / FAIL_LOG_NAME, _disk_record(ctx, job, _disk_numbers_of(e, dest)))
            except (Refused, OSError) as e2:
                say(f"{tag}: the C-X2 record of the failed disk check was not written ({safe_reason(e2)}); nothing is "
                    f"streamed; run again once the failure log can be written", err=True)
                return 1
            rc = _cut_check(ctx, plan)
            return EXIT_DISK if rc is None else rc
        st = states.get(sid) or SceneState(sid)
        attempt_no = st.attempts + 1
        say(f"{tag}: downloading ({job.selected_as}, attempt {attempt_no})")
        try:
            att = fetch_once(job, dest, ctx.trash_dir, ctx.timeout, attempt_no)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            say(f"{tag}: stopping on an unexpected error ({safe_reason(e)})", err=True)
            return 1
        if att.ok:
            n_ok += 1
            rate = att.bytes / att.seconds / 1e6 if att.seconds > 0 else float("nan")
            say(f"{tag}: accepted, {_gb(att.bytes)} streamed, {_gb(sum(att.files.values()))} extracted in "
                f"{len(att.files)} files, {att.seconds:.1f} s ({rate:.1f} MB/s)")
            if att.info and (att.info.get("trailing_bytes") or att.info.get("gzip_members", 1) != 1):
                say(f"{tag}: note: {att.info['gzip_members']} gzip member(s), {att.info['trailing_bytes']} trailing "
                    f"byte(s) after the gzip stream (in the SHA-1, not extracted); logged")
            continue
        try:
            _append_jsonl(dest / FAIL_LOG_NAME, _failure_record(ctx, job, att, attempt_no))
        except (Refused, OSError) as e:
            say(f"{tag}: attempt {attempt_no} failed: {att.reason}; partial folder moved to {att.moved_to}", err=True)
            say(f"{tag}: the failure log line was not written ({safe_reason(e)}); streaming stops, because the "
                f"re-stream and transfer-failure rule reads that log", err=True)
            return 1
        say(f"{tag}: attempt {attempt_no} failed: {att.reason}; partial folder moved to {att.moved_to}", err=True)
        if att.kind == CX2_DISK_KIND:
            if ctx.set_name != "T":
                return EXIT_DISK  # phase 1: a pause (rule section 14 C-X2); the record above is no cut
            # phase 2: the record above (kind "disk", split public) is the C-X2 cut at this scene (R3 (ii))
            rc = _cut_check(ctx, plan_split(ctx.order, read_states(dest, ctx.manifest_records), ctx.size))
            return EXIT_DISK if rc is None else rc
        if att.kind in TRANSFER_KINDS:
            transfer_this_run[sid] = transfer_this_run.get(sid, 0) + 1
        st = read_states(dest, ctx.manifest_records).get(sid) or SceneState(sid)
        oc = st.outcome()
        if oc in NOT_RECEIVED_OUTCOMES:
            text = "fails G0-X item 2 (second SHA-1 mismatch; not received)" if oc == "failed_item2" else (
                f"not received ({st.transfer_failures} transfer failures, the latest at least 24 h after the first "
                f"attempt)")
            try:
                _append_jsonl(dest / FAIL_LOG_NAME, {"status": "resolved", "scene": sid, "split": ctx.split,
                                                     "position": job.position, "outcome": oc, "utc": _utc(),
                                                     "tool": "scripts/x_download.py"})
            except (Refused, OSError) as e:
                say(f"{tag}: the resolution line was not written ({safe_reason(e)}); it follows from the logged "
                    f"attempts", err=True)
            say(f"{tag}: {text}; replaced by the next position of the {ctx.split} order (rule section 1)", err=True)
            continue
        retry = ((att.kind in TRANSFER_KINDS and transfer_this_run[sid] < TRANSFER_RETRIES_PER_RUN)
                 or (att.kind == "sha1_mismatch" and st.mismatches < MISMATCHES_TO_FAIL))
        if retry:
            continue
        say(f"{tag}: {_stop_message(att.kind, st)}", err=True)
        if att.kind in TRANSFER_KINDS and "status 403" in att.reason:
            say("x_download: a status of 403 usually means the links expired: refresh the download page and pass "
                "the fresh list with --list (the manifest stays as it is)", err=True)
        return EXIT_ASK if att.kind == "archive_refused" else 1  # S1 (7): the extractor-refusal halt is a stop


_RESTREAM_DISK_NOTE = ("this is a re-stream of a scene that was already received: it adds no position to D or T, so "
                       "this disk-guard stop is no C-X2 cut in either phase and the position keeps its outcome; free "
                       "space, empty the Trash and run the re-stream again (review of round 3)")


def _restream_stop(kind: str) -> str:
    if kind in TRANSFER_KINDS:
        return ("the re-stream was not completed; the scene stays received and its position keeps its outcome (a "
                "re-stream never replaces a scene). Run again later, with a fresh list if the links expired")
    if kind == "archive_refused":
        return ("the extractor refused an archive whose SHA-1 matches the manifest, as a re-stream of a scene that "
                "was received before: streaming halts. Check the extractor against its synthetic tests (rule section "
                "1); fix the implementation error found there and run the re-stream again; stop and ask the author "
                "(author decisions S1 (7) of 8 Dec 2026 and DEC11 10 of 10 Dec 2026)")
    return _stop_message(kind, SceneState(""))


def _restream_dry_run(ctx: RunContext, job: Job, tag: str) -> int:
    ok = True
    final = ctx.dest / ctx.split / job.scene_id
    if final.exists() or final.is_symlink():
        status, ok = "CONFLICT (the folder is back in the destination)", False
    else:
        try:
            _link_policy(job.uri.reveal())
            status = "download"
        except Refused:
            status, ok = "link refused", False
    say(f"  {tag}: {status}")
    free = free_bytes(ctx.dest)
    say(f"  free on the destination volume: {free / GiB:.1f} GiB; the re-stream starts only with at least "
        f"{START_FREE_BYTES / GiB:.0f} GiB free ({'met now' if free >= START_FREE_BYTES else 'NOT met now: contingent C-X2'})")
    say("x_download: dry run, no network access, nothing written")
    return 0 if ok else 1


def run_restream(ctx: RunContext, *, dry_run: bool = False) -> int:
    """Stream one received scene again (--restream; rule sections 14 C1 and 15), under every other guard.

    The conditions (a position of the split order with an accepted log line, its folder gone, the reason
    and, for "cache", a passing G0-X result and set D, or for set T the raster-only re-stream of a complete T
    with its approval, QA11 (b) and DEC22 item 13) were checked by prepare_run before the lists were read. No
    other scene is streamed, and no outcome of a position changes. Every attempt of a T cache re-stream records
    the approval time ("approved_utc"); once received, the scene waits for x_phase2.py check --rasters."""
    dest = ctx.dest
    sid, reason = ctx.restream
    t_cache = ctx.set_name == "T" and reason == "cache"  # QA11 (b): the raster-only re-stream of a complete T
    i = ctx.order.index(sid)
    tag = f"[position {i + 1}] {sid} ({ctx.split}, re-stream, reason {reason})"
    say(f"x_download: re-stream of one received scene whose folder is gone; reason {reason}: "
        f"{RESTREAM_T_CACHE_TEXT if t_cache else RESTREAM_REASONS[reason]}")
    job, why = _make_job(ctx, i)
    if job is None:
        say(f"{tag}: {why}", err=True)
        return EXIT_ASK
    if dry_run:
        return _restream_dry_run(ctx, job, tag)
    if not hasattr(tarfile, "data_filter"):
        say("x_download: this Python has no tarfile extraction filters (3.12 or later is required)", err=True)
        return 2
    transfer_this_run = 0
    while True:
        final = dest / ctx.split / sid
        if final.exists() or final.is_symlink():
            say(f"{tag}: CONFLICT: {ctx.split}/{sid} is back in the destination; not touched; nothing re-streamed",
                err=True)
            return 1
        try:
            disk_guard(dest, START_FREE_BYTES)
        except DiskGuardStop as e:
            say(f"{tag}: {e.safe}", err=True)
            say(f"{tag}: {_RESTREAM_DISK_NOTE}", err=True)
            return EXIT_DISK
        st = read_states(dest, ctx.manifest_records).get(sid)
        if st is None or st.accepted is None:  # checked by prepare_run; the log changed since then
            say(f"{tag}: the accepted log line of the scene is no longer found; nothing re-streamed", err=True)
            return 2
        attempt_no = st.attempts + 1
        extra = {"restream": True, "restream_reason": reason, "receipts_before": st.n_accepted}
        if ctx.approved is not None:  # DEC22 item 13: the author's approval of a T cache re-stream, in every record
            extra["approved_utc"] = ctx.approved
        say(f"{tag}: downloading again ({job.selected_as}, attempt {attempt_no})")
        try:
            att = fetch_once(job, dest, ctx.trash_dir, ctx.timeout, attempt_no,
                             extra={**extra, "previous_accepted_utc": st.accepted.get("accepted_utc")})
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            say(f"{tag}: stopping on an unexpected error ({safe_reason(e)})", err=True)
            return 1
        if att.ok:
            say(f"{tag}: received again, {_gb(att.bytes)} streamed, {_gb(sum(att.files.values()))} extracted in "
                f"{len(att.files)} files, {att.seconds:.1f} s; logged as a re-stream")
            if t_cache:
                say(f"{tag}: the scene waits for x_phase2.py check --rasters --scene {sid} before any other phase-2 "
                    f"step (QA11 (b), DEC22 item 8)")
            return 0
        try:
            _append_jsonl(dest / FAIL_LOG_NAME, _failure_record(ctx, job, att, attempt_no, extra))
        except (Refused, OSError) as e:
            say(f"{tag}: attempt {attempt_no} failed: {att.reason}; partial folder moved to {att.moved_to}", err=True)
            say(f"{tag}: the failure log line was not written ({safe_reason(e)}); the re-stream stops", err=True)
            return 1
        say(f"{tag}: attempt {attempt_no} failed: {att.reason}; partial folder moved to {att.moved_to}", err=True)
        if att.kind == CX2_DISK_KIND:
            say(f"{tag}: {_RESTREAM_DISK_NOTE}", err=True)
            return EXIT_DISK  # a re-stream record ("restream": true) is no position of the walk and never a cut
        if att.kind in TRANSFER_KINDS:
            transfer_this_run += 1
            if transfer_this_run < TRANSFER_RETRIES_PER_RUN:
                continue
        elif att.kind == "sha1_mismatch":
            st = read_states(dest, ctx.manifest_records)[sid]
            if st.restream_mismatches < MISMATCHES_TO_FAIL:
                continue  # streamed once more (rule section 1)
            say(f"{tag}: a second SHA-1 mismatch since the latest receipt, for a scene that was received with the "
                f"manifest SHA-1: stop and ask the author. The tool does not change the outcome of the position",
                err=True)
            return EXIT_ASK
        say(f"{tag}: {_restream_stop(att.kind)}", err=True)
        if att.kind in TRANSFER_KINDS and "status 403" in att.reason:
            say("x_download: a status of 403 usually means the links expired: refresh the download page and pass "
                "the fresh list with --list (the manifest stays as it is)", err=True)
        return EXIT_ASK if att.kind == "archive_refused" else 1  # S1 (7), DEC11 decision 10: also for a re-stream


# ---------------------------------------------------------------- inputs

def checked_draw(manifest: dict, manifest_sha256: str, draw: dict, rule_check: dict,
                 draw_sha256: str | None = None) -> dict:
    """Recompute the draw from the frozen manifest (x_draw.draw, frozen sizes) and refuse any difference.

    rule_check is the result of x_draw.verify_freeze (the version 4.0 file, with the verifying version 3.0
    record under "v3_record" and the comment-line values under "recorded"). The draw record was made
    once under version 3.0 (rule section 15, Integrity, [A3]): it is accepted only if its rule check
    names ANALYSIS_RULE_v3.sha256 and its hash_file_sha256 equals the SHA-256 of that file as it verifies
    now and as a comment line of ANALYSIS_RULE_v4.sha256 records it, and if draw_sha256 (the SHA-256 of
    the draw file's bytes) equals the value that ANALYSIS_RULE_v4.sha256 records for logs/x_draw.json.
    The manifest line is the same in both hash files (verify_freeze). Any other draw is refused."""
    if draw.get("manifest_sha256") != manifest_sha256:
        raise Refused("the draw was made from a different manifest (manifest_sha256 differs from the frozen one)")
    v3 = rule_check.get("v3_record") if isinstance(rule_check, dict) else None
    recorded = rule_check.get("recorded") if isinstance(rule_check, dict) else None
    if not isinstance(v3, dict) or not isinstance(recorded, dict):
        raise Refused(f"the rule check does not carry the version 3.0 record ({x_draw.V3_HASH_FILE}); "
                      f"use x_draw.verify_freeze")
    rc = draw.get("rule_check")
    if (not isinstance(rc, dict) or rc.get("hash_file") != x_draw.V3_HASH_FILE
            or rc.get("hash_file_sha256") != v3.get("hash_file_sha256")):
        raise Refused(f"the draw was not made under the current freeze record (its rule check does not name the "
                      f"verifying {x_draw.V3_HASH_FILE}, the freeze under which the draw was made once)")
    if recorded.get(x_draw.V3_HASH_FILE) != v3.get("hash_file_sha256"):
        raise Refused(f"{x_draw.HASH_FILE} does not record the SHA-256 of the verifying {x_draw.V3_HASH_FILE} in "
                      f"a comment line")
    cc = draw.get("count_check")
    override = bool(cc.get("override")) if isinstance(cc, dict) else False
    try:
        expected = x_draw.draw(manifest, allow_count_mismatch=override, **DRAW_PARAMS)
    except x_draw.DrawRefused as e:
        raise Refused(f"the draw cannot be recomputed from the manifest ({e})") from None
    differ = [k for k in DRAW_KEYS if draw.get(k) != expected[k]]
    if differ:
        raise Refused(f"the draw file differs from the draw recomputed from the manifest ({', '.join(differ)}); "
                      f"it is not used")
    want = recorded.get(x_draw.DRAW_RECORD_REL)
    if want is None:
        raise Refused(f"{x_draw.HASH_FILE} records no SHA-256 for {x_draw.DRAW_RECORD_REL} in a comment line")
    if draw_sha256 is None or str(draw_sha256).lower() != want:
        raise Refused(f"the draw file is not the draw record {x_draw.DRAW_RECORD_REL} whose SHA-256 "
                      f"{x_draw.HASH_FILE} records")
    return expected


def _phase_one_stop(order: list, states: dict, size: int) -> str | None:
    """The rule stop of a D walk that phase 2 would have to wait for forever (review F3 of round 3; rule section 1:
    "If the validation order is exhausted before 20 scenes pass ... or if three consecutive scenes of a split's
    order are not received (a systematic failure), stop and ask the author"), or None."""
    plan = plan_split(order, states, size)
    if plan.state == "exhausted":
        return (f"phase 2 (T) starts only after D is complete, and the validation order is exhausted with {plan.n_pass} "
                f"of {size} D scenes received: nothing is streamed; stop and ask the author (rule section 1)")
    if plan.state == "systematic":
        return ("phase 2 (T) starts only after D is complete, and three consecutive positions of the validation order "
                "were not received (a systematic failure): nothing is streamed; stop and ask the author (rule section 1)")
    return None


PHASE_TWO_REFUSAL = ("phase 2 (T) starts only after D is complete with a passing G0-X result for each D scene, D's "
                     "rasters are removed and the phase-1 caches of rule section 15 are verified and unchanged (rule "
                     "sections 1 and 15): ")


def _real_project(project) -> bool:
    """While a test runs, True for the project folder or a path in it (string comparison only, case-insensitive
    like the default macOS volume; no file-system call): the S1 (13) cache check never reads it in a test."""
    if x_holds.TEST_ENV not in os.environ:
        return False
    a, r = x_holds._norm(project), x_holds._norm(x_holds.PROJECT)
    return a == r or a.startswith(r + os.sep)


def _phase_two_problems(dest: Path, expected: dict, manifest_records: dict, *, project,
                        backbone_names=(x_cachelist.CLS_CHECKPOINT, x_cachelist.CLS_FALLBACK_CHECKPOINT)
                        ) -> list[str]:
    """T starts only after D is complete (each D scene received with a passing G0-X result), D's rasters are
    removed (no D scene folder left in dest) and, once D is complete, the phase-1 caches of rule section 15 are
    verified and unchanged (author decision S1 (13) of 8 Dec 2026, DEC11 decision 11): the phase1 section of the
    default validation G0-X log holds a complete stage-all verification record for this D, and every listed
    cache under ``project`` hashes as that record says (x_cachelist.verification_problems; the cache files are
    hashed, never parsed). ``backbone_names`` (the GoogLeNet and ResNet-50 file names) are passed to that check
    unchanged: prepare_run keeps the default, the pinned names; x_phase1 passes its SCLS_BACKBONE_NAMES hook, the
    names its writer used. While a test runs, a ``project`` in the project folder is refused (Refused) before
    any file is read."""
    split = expected["D_initial"]["split"]
    order = expected["splits"][split]["order"]
    states = read_states(dest, manifest_records) if Path(dest).is_dir() else {}
    plan = plan_split(order, states, DRAW_PARAMS["d_size"])
    problems = []
    if plan.state != "complete":
        problems.append(f"D is not complete ({plan.n_pass} of {DRAW_PARAMS['d_size']} received)")
    pending = [sid for _, sid, oc in plan.resolved if oc == "received"]
    if pending:
        problems.append(f"{len(pending)} D scene(s) without a passing G0-X result in {G0X_LOG_NAME}")
    left = [sid for sid in order if (Path(dest) / split / sid).exists()]
    if left:
        problems.append(f"{len(left)} scene folder(s) of the {split} split still in the destination (D's rasters are "
                        f"removed before phase 2)")
    if plan.state != "complete":
        return problems
    if _real_project(project):
        raise Refused("the phase-2 cache check names the project folder, which no test may read; nothing is streamed")
    d = [sid for _, sid, oc in plan.resolved if oc in COUNTS]  # the formula of x_g0x.complete_d
    try:
        data = x_holds.read_g0x_log(x_holds.default_log(x_holds.VALIDATION))
        section = data.get(x_cachelist.PHASE1_SECTION)
        if section is not None and not isinstance(section, dict):
            raise x_holds.HoldLogError("the phase1 section is not a JSON object")
    except (x_holds.HoldLogError, OSError):
        return problems + ["the validation G0-X log cannot be read"]
    try:
        return problems + x_cachelist.verification_problems(section or {}, project, d,
                                                            backbone_names=tuple(backbone_names))
    except x_cachelist.RealProjectRefused:
        raise Refused("the phase-2 cache check names the project folder, which no test may read; nothing is "
                      "streamed") from None
    except (TypeError, ValueError) as e:
        return problems + [f"D is not a valid list for the phase-1 cache check ({safe_reason(e)})"]


def _phase_two_start_text(free: int) -> str:
    return (f"phase 2 starts only with at least {PHASE2_START_FREE_BYTES / GiB:.0f} GiB free before the first T "
            f"position: {free / GiB:.1f} GiB free on the destination volume; empty the Trash (moved folders still use "
            f"space) and run again; nothing is streamed or written (author decision S1 (3) of 8 Dec 2026)")


def _phase_two_start_problem(dest: Path, plan: SplitPlan) -> str | None:
    """Author decision S1 (3) (DEC11 decision 9): before the first T position (the next unresolved public position
    is position 1) phase 2 starts only with at least PHASE2_START_FREE_BYTES free; the text of the refusal, or
    None. The free space is measured only then (later T runs keep their disk checks as they are)."""
    if plan.next_index != 0:
        return None
    free = free_bytes(dest)
    return _phase_two_start_text(free) if free < PHASE2_START_FREE_BYTES else None


def _restream_problem(restream, set_name: str, split: str, order: list, dest: Path, mrecs: dict, *,
                      t_complete: bool = False) -> str | None:
    """Why --restream is not allowed for this scene (None if it is): a position of the split order with an
    accepted log line whose folder is gone; reason "cache" also needs a passing G0-X result and set D, or for set
    T ``t_complete`` (T complete without a cut: the raster-only re-stream of QA11 (b), whose approval prepare_run
    checks next)."""
    sid, reason = restream
    if reason not in RESTREAM_REASONS:
        return "unknown re-stream reason"
    if sid not in order:
        return (f"{sid}: not a position of the {split} order of the draw; scenes outside the split orders (Tier B, the "
                f"other split) are never downloaded")
    st = (read_states(dest, mrecs) if Path(dest).is_dir() else {}).get(sid)
    if st is None or st.accepted is None:
        return (f"{sid}: no accepted log line in the destination; --restream only streams again a scene that was "
                f"already received (a scene not yet received follows the split order of a normal run)")
    final = Path(dest) / split / sid
    if final.exists() or final.is_symlink():
        return f"{sid}: its folder {split}/{sid} is still in the destination; only a scene whose files are gone is re-streamed"
    if reason == "cache":
        if set_name != "D" and not t_complete:  # QA11 (b): for T only once T is complete without a cut
            return (f"{sid}: reason cache is the phase-1 cache re-stream of a D scene (rule section 15: use --set D) "
                    f"and, for a T scene, the raster-only re-stream of QA11 (b), allowed only once T is complete "
                    f"without a cut; T is not complete, so a lost T raster is streamed again for reason C1")
        if st.outcome() != "passed":
            return (f"{sid}: reason cache needs a {set_name} scene with a passing G0-X result in {G0X_LOG_NAME} "
                    f"(its position is: {OUTCOME_TEXT.get(st.outcome(), st.outcome())})")
    return None


def prepare_run(list_specs, manifest_arg, draw_path: Path, set_name: str, scenes, *, dest: Path, trash_dir: Path,
                timeout: float, project: Path | None = None, restream: tuple | None = None,
                approved: str | None = None) -> RunContext:
    """Check everything before any network access. Raises Refused (safe text) on any inconsistency, AskAuthor
    for a rule stop.

    Order: the freeze, the shape of the scene arguments and of --approved (only with --set T, --restream and
    reason cache, a canonical UTC time), the frozen manifest, the draw recomputed from it; then every stop
    before every refusal (author decision R1): for set T the phase-2 hold of the validation split
    (x_holds.phase_two_hold), a D walk the rule stops and a C-X2 cut that is a stop; for both sets the stop of
    the set's own walk (S1 (15)); then for set T the re-stream refused once T is fixed (S1 (4)), any re-stream
    but reason cache refused once T is complete without a cut (QA11 (b)), the phase order with the phase-1 cache
    check (S1 (13)) and, before the first T position, the 78 GiB start check (S1 (3)); then the --restream
    conditions (for a T cache re-stream with the approval bounds of DEC22 item 13, which read the T log) or the
    --scenes positions; only then are the lists read."""
    proj = Path(project) if project is not None else x_draw.PROJECT
    try:
        rule_check = x_draw.verify_freeze(proj)
    except x_draw.DrawRefused as e:
        raise Refused(f"{e}; no download before the freeze") from None
    for sid in list(scenes or []) + ([restream[0]] if restream else []):
        if not isinstance(sid, str) or not x_lists.NAME_COMPONENT_RE.match(sid):
            raise Refused("a selected scene ID is not a plain name (not shown)")
    if scenes is not None and len(set(scenes)) != len(scenes):
        raise Refused("--scenes names a scene twice")
    if restream is not None and scenes:
        raise Refused("--restream streams one received scene alone; it cannot be combined with --scenes")
    if approved is not None:  # QA11 (b), DEC22 item 13: the approval of the raster-only T re-stream (its shape)
        if set_name != "T" or restream is None or restream[1] != "cache":
            raise Refused("--approved UTC goes only with --set T --restream ID --restream-reason cache (the "
                          "raster-only re-stream of an accepted T scene once T is complete without a cut, QA11 (b)); "
                          "nothing is streamed")
        when = _parse_utc(approved) if isinstance(approved, str) else None
        if when is None or _utc(when) != approved:
            raise Refused("--restream refused: --approved is not a UTC time of the form YYYY-MM-DDTHH:MM:SSZ (the "
                          "value is not shown); nothing is streamed")
    try:
        manifest, manifest_sha256, _ = x_draw.read_frozen_manifest(proj, rule_check, manifest_arg)
    except x_draw.DrawRefused as e:
        raise Refused(str(e)) from None
    mrecs = {r["scene_id"]: r for r in manifest.get("scenes", [])}
    draw_bytes = Path(draw_path).read_bytes()
    draw = json.loads(draw_bytes.decode("utf-8"))
    if not isinstance(draw, dict):
        raise Refused("the draw JSON is not in the expected form")
    expected = checked_draw(manifest, manifest_sha256, draw, rule_check, hashlib.sha256(draw_bytes).hexdigest())
    key = "D_initial" if set_name == "D" else "T_initial"
    split = expected[key]["split"]
    size = DRAW_PARAMS["d_size"] if set_name == "D" else DRAW_PARAMS["t_size"]
    order = expected["splits"][split]["order"]
    states_now = read_states(dest, mrecs) if Path(dest).is_dir() else {}
    plan_now = plan_split(order, states_now, size)
    verdict, text = None, ""
    if set_name == "T":
        # Author decisions R3 (v) and S1 (5), 8 Dec 2026: while a received validation scene holds a G0-X stop, or
        # the validation labels record holds a stopping result (both read from the default G0-X log of the
        # validation split), phase 2 waits: a stop is reported first (exit 4).
        vorder = expected["splits"][expected["D_initial"]["split"]]["order"]
        try:
            hold = x_holds.phase_two_hold(states_now, vorder, "phase-2 streaming (--set T)")
        except (x_holds.HoldLogError, x_holds.RealLogRefused, json.JSONDecodeError, OSError):
            raise Refused("the G0-X log of the validation split (logs/x_day1_checks.json) cannot be read; nothing "
                          "is streamed") from None
        if hold:
            raise AskAuthor(hold + "; nothing is streamed")
        # Review F3 of round 3 (author decision R1: every stop is reported first): a D walk the rule stops, and a
        # logged C-X2 cut that is a stop (fewer than T_MIN before it, or a position resolved at or after it), exit 4
        # before the phase-order refusal, the --scenes and --restream checks and the list checks; a re-stream of a
        # received T scene is refused in these states too (rule section 0.2: the analysis halts at a stop).
        stop = _phase_one_stop(vorder, states_now, DRAW_PARAMS["d_size"])
        if stop:
            raise AskAuthor(stop)
        verdict, text = _cut_status(dest, order, plan_now)
        if verdict in ("below", "after"):
            raise AskAuthor(text + ("; the re-stream is refused too" if restream is not None else ""))
    # Author decision S1 (15): a stop of the set's own walk (rule section 1) is reported before every other check
    # of the run, for both sets; a re-stream is refused in that state too (rule section 0.2).
    own = _own_walk_stop(set_name, split, plan_now, size)
    if own:
        raise AskAuthor(own + ("; the re-stream is refused too" if restream is not None else ""))
    t_complete = set_name == "T" and t_complete_without_cut(plan_now, verdict)  # QA11 (b), from this walk only
    if set_name == "T":
        if verdict == "cut" and restream is not None:  # author decision S1 (4): T is fixed, no further T scene
            raise Refused(f"--restream refused: {text}; a re-stream would stream a further T scene (rule section 14 "
                          f"C-X2: no further T scene is streamed; author decision S1 (4) of 8 Dec 2026); nothing is "
                          f"streamed")
        if t_complete and restream is not None and restream[1] != "cache":
            # QA11 (b) (code round R4a): S1 (4) extended to a T complete without a cut; refused, dry runs included
            how = ("the public order is exhausted" if plan_now.state == "exhausted"
                   else f"{plan_now.n_pass} of {size} received")
            raise Refused(f"--restream refused: T is complete without a cut ({how}); a re-stream for reason "
                          f"{restream[1]} could change T; once T is complete the only T re-stream is the raster-only "
                          f"re-stream of an accepted T scene, --restream ID --restream-reason cache --approved UTC "
                          f"(QA11 (b), DEC22 item 13); nothing is streamed")
        problems = _phase_two_problems(dest, expected, mrecs, project=proj)
        if problems:
            raise Refused(PHASE_TWO_REFUSAL + "; ".join(problems))
        if restream is None:  # author decision S1 (3): at least 78 GiB free before the first T position
            start = _phase_two_start_problem(dest, plan_now)
            if start:
                raise Refused(start)
    if restream is not None:
        problem = _restream_problem(restream, set_name, split, order, dest, mrecs, t_complete=t_complete)
        if problem:
            raise Refused(f"--restream refused: {problem}")
        if set_name == "T" and restream[1] == "cache":  # QA11 (b), DEC22 item 13: the approval and its bounds
            problem = _t_cache_approval_problem(restream[0], states_now.get(restream[0]), approved)
            if problem:
                raise Refused(f"--restream refused: {problem}; nothing is streamed")
    if scenes:
        pos = {sid: i for i, sid in enumerate(order)}
        for sid in scenes:
            if sid not in pos:
                raise Refused(f"{sid}: not a position of the {split} order of the draw; scenes outside the split "
                              f"orders (Tier B, the other split) are never downloaded")
        idx = [pos[s] for s in scenes]
        if idx != list(range(idx[0], idx[0] + len(idx))):
            raise Refused("--scenes must name consecutive positions of the split order, in order")
        states = read_states(dest, mrecs) if Path(dest).is_dir() else {}
        plan = plan_split(order, states, size)
        if plan.next_index is not None and plan.next_index < idx[0]:
            raise Refused(f"{scenes[0]} would skip the unresolved position {plan.next_index + 1} "
                          f"({order[plan.next_index]}): scenes are streamed strictly in split order")

    name_from_url = bool(manifest.get("name_from_url", False))
    if split not in {s for s, _ in list_specs}:
        raise Refused(f"no {split} list given: pass the fresh {split} list with --list")
    results = x_lists.parse_lists(list_specs, name_from_url=name_from_url)
    for r in results:
        for s in r.scenes:
            SCRUB.add(s.uri, public=(s.scene_id, s.sha1, s.split))
    problems = [p for r in results for p in r.problems]
    if problems:
        lines = "; ".join(p.text() for p in problems[:5])
        raise Refused(f"the download list has {len(problems)} problem(s) ({lines}); run x_lists.py on it for details")
    entries = {s.scene_id: s for r in results for s in r.scenes}
    return RunContext(dest=Path(dest), trash_dir=Path(trash_dir), timeout=timeout, set_name=set_name, split=split,
                      size=size, initial_size=len(expected[key]["scenes"]), order=order, manifest_records=mrecs,
                      entries=entries, scenes=list(scenes) if scenes else None,
                      restream=tuple(restream) if restream else None, approved=approved)


def _main(argv, trash_dir, project) -> int:
    ap = x_lists.SafeArgumentParser(description="Streaming xView3 scene downloader (no tarball stored).")
    ap.add_argument("--list", dest="lists", action="append", type=x_lists._parse_list_arg, required=True,
                    metavar="SPLIT=PATH", help="a fresh download list and its split (repeatable)")
    ap.add_argument("--manifest", type=x_lists.path_arg, default=None,
                    help=f"the frozen scene manifest (default and only accepted file: {x_draw.MANIFEST_REL})")
    ap.add_argument("--draw", type=x_lists.path_arg, required=True, help="draw JSON from scripts/x_draw.py")
    ap.add_argument("--dest", type=x_lists.path_arg, required=True, help="destination folder for the extracted scenes")
    ap.add_argument("--set", dest="set_name", choices=SETS, required=True,
                    help="the set to stream in this run: D (phase 1) or T (phase 2, after D)")
    ap.add_argument("--scenes", nargs="+", default=None, metavar="ID",
                    help="optional: the next positions of the set's split order to stream, in order")
    ap.add_argument("--restream", default=None, metavar="ID",
                    help="optional: stream again one scene that was already received (accepted log line) and whose "
                         "folder is gone; needs --restream-reason; every other guard applies")
    ap.add_argument("--restream-reason", choices=sorted(RESTREAM_REASONS), default=None,
                    help="why the scene is streamed again: C1 (contingent C1, rule section 14) or cache (a D quantity "
                         "found missing later, rule section 15; for T, once T is complete without a cut, the "
                         "raster-only re-stream with --approved, QA11 (b)); recorded with every attempt")
    ap.add_argument("--approved", default=None, metavar="UTC",
                    help="only with --set T --restream ID --restream-reason cache: the time of the author's approval "
                         "(YYYY-MM-DDTHH:MM:SSZ) of the raster-only re-stream of an accepted T scene once T is "
                         "complete (QA11 (b)); not in the future, later than the scene's latest receipt and than the "
                         "failing x_phase2.py check --rasters entry it answers (DEC22 item 13); recorded with every "
                         "attempt")
    ap.add_argument("--dry-run", action="store_true", help="parse and plan only; no network access, nothing written")
    ap.add_argument("--trash-dir", type=x_lists.path_arg, default=None,
                    help="where failed partial folders go (default ~/.Trash)")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="socket timeout in seconds (default 60)")
    args = ap.parse_args(argv)
    if (args.restream is None) != (args.restream_reason is None):
        say("x_download: --restream and --restream-reason go together (the reason is recorded with every attempt)",
            err=True)
        return 2
    restream = (args.restream, args.restream_reason) if args.restream is not None else None
    for split, p in args.lists:
        if not p.is_file():
            say(f"x_download: list file for {split} not found: {p.name}", err=True)
            return 2
    if not Path(args.draw).expanduser().is_file():
        say(f"x_download: draw not found: {Path(args.draw).name}", err=True)
        return 2
    trash = Path(args.trash_dir).expanduser() if args.trash_dir else Path(trash_dir or DEFAULT_TRASH)
    dest = Path(args.dest).expanduser()
    try:
        ctx = prepare_run(args.lists, args.manifest, Path(args.draw).expanduser(), args.set_name, args.scenes,
                          dest=dest, trash_dir=trash, timeout=args.timeout, project=project, restream=restream,
                          approved=args.approved)
    except AskAuthor as e:
        say(f"x_download: {e.safe}", err=True)
        return EXIT_ASK
    except Refused as e:
        say(f"x_download: refused: {e.safe}", err=True)
        return 2
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        say("x_download: refused: the manifest or draw JSON is not in the expected form", err=True)
        return 2
    return run(ctx, dry_run=args.dry_run)


def main(argv=None, trash_dir: Path | None = None, project: Path | None = None) -> int:
    """CLI entry. No exception escapes with its text. `trash_dir` and `project` (the folder holding
    ANALYSIS_RULE_v4.sha256, ANALYSIS_RULE_v3.sha256 and the frozen manifest) are injectable for tests
    only; the command line cannot change `project`."""
    global SCRUB
    SCRUB = Scrubber()  # a fresh scrubber per run: links of an earlier call never affect this one
    try:
        return _main(argv, trash_dir, project)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2
    except KeyboardInterrupt:
        msg = "x_download: interrupted; the partial folder of the current scene was moved to the Trash"
    except Exception as e:  # noqa: BLE001
        msg = f"x_download: internal error ({type(e).__name__}); details withheld because they may hold a link"
    say(msg, err=True)
    return 130 if msg.startswith("x_download: interrupted") else 3


if __name__ == "__main__":
    sys.exit(main())
