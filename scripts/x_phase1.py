"""Phase-1 driver on D (code round R1 of xview3_dev/PHASE1_PLAN.md, section 3 P1-03; rule version 4.0).

Subcommands (D only: the 20 validation scenes of D, sequential in D order, never in parallel):

  check                 the freeze, the gate, the pins and the free disk (logged, planned write 0); refused
                        unless D is complete (20 accepted scenes, x_g0x.complete_d), C1 is decided "not in
                        force" (xg0x.c1_evidence), the s_VH record and the labels record exist; a scene that
                        holds a G0-X stop, a labels record that stops and a D walk the rule stops are stops
                        (exit 4, author decision R1). The draw is read through x_download.checked_draw
                        (manifest and draw hash-checked); D order = complete_d, D1 = D[:10], D2 = D[10:]
                        (x_draw.final_sets is not used: it refuses while T is incomplete). Writes the
                        preconditions record (an event, with the open driver holds), the C1 record with its
                        evidence (once) and the D-sets record (once).
  pass-a --labels F --shoreline A
                        the SHA-256 of validation.csv and of the validation shoreline archive against G0-X item
                        9, the archive read in one streamed pass with a member log, then per scene: the
                        shoreline member (missing: stop, A2), headers and R x C against item 8, the decode
                        (timed) value counts against item 8, then the computations of sarscreen.xp1cache:
                        validity, the masks of V1, V2 and V3 with one fill index, item 7 recomputed and
                        compared (decided) or completed (pending, A1), the block maxima of the four
                        statistics, the label rows (stop on a label error or on totals that differ from the
                        labels record), footprint and region against item 8; then the six pass-A caches with
                        SHA-256 and provenance and the write-once pass-A record (with the disk readings, the
                        decode time and the run environment). The first D scene also gets the log-only strip
                        check of A13 (1,600 against 800-row strips). A stop halts at its scene; the scenes done
                        keep their caches and records.
  pass-a --scene ID --supersede --reason TEXT --fix REF (with --labels and --shoreline)
                        the single-scene recompute mode of pass A, the only way to replace a pass-A cache (A7),
                        also after decision point C2-X (P1-13, B13): the old files go to the Trash with a
                        supersede record each; the records built on the old caches (c2x, the scene's pass-B
                        record, item 15, g1) are then stale and must be re-run (A6).
  c2x [--rerun-reason TEXT --rerun-fix REF]
                        decision point C2-X from the pass-A caches only (criterion (i) pooled over every ship of
                        D, C-X3 scenes included; criterion (ii) over the units of the scenes outside C-X3;
                        v2_admissible read from the logged s_VH record). The masks-only quicklooks (L of V1, V2
                        and V3, N, official land; block resolution PNG) are computed in memory first, so the
                        write-once c2x record holds their names and SHA-256 values (A8); the files are written
                        right after it and checked against it. A run interrupted between the record and the
                        files writes the missing files on the next run.
  pass-b --shoreline A [--rerun-reason TEXT --rerun-fix REF]
                        per scene: the bathymetry and the contours read again (official land and contours must
                        equal pass A), xmask.scene_groups with L of the chosen variant, the groups and cell-score
                        caches, the item 8 completion (A10); after the loop item 15 over all units of D. A
                        re-run of item 15 (stale inputs or a logged fix) needs --rerun-reason and --rerun-fix.
  pass-b --scene ID --supersede --reason TEXT --fix REF (with --shoreline)
                        the single-scene recompute mode of pass B (groups, cfar_cells, item 8 completion and
                        the pass-B record), then item 15 again under the same reason and fix.
  g1 [--rerun-reason TEXT --rerun-fix REF]
                        decision point G1 on the D-only unit table from the caches (the write-once g1 record).
  verify --stage p1     every R1 cache, quicklook and record against its record, provenance and layout, the
                        inputs of the derived records, the cross checks and the assembly check; a verification
                        record (an event).
  verify --stage learning
                        answer C1, round R2a (after the detector chain, P1-19): the crop store through its
                        manifest, the COCO copy and the detector weights (SHA-256, .sha256 file, model load), the
                        dry-run, training, G2, c_F1 and C10 records, the cached detections and the
                        validation-crop list; once the S-CLS chain is complete also round R2b: the C11 record
                        and the backbone copy, the three S-CLS models (SHA-256, strict load into the
                        architecture of the C11 record, per-epoch AUC log with the chosen epoch), the D2 scores
                        (the cell grid of each D2 scene, float64, finite exactly at the units, NaN elsewhere,
                        no other scene scored) and the B6 store choice with the temporary core file moved to
                        the Trash. Refused while S-CLS is under way. A verification record (stage "learning").
  verify --stage all    P1-21: p1 and learning (rounds R2a and R2b) in one verification record (stage "all");
                        refused until the R1, detector and S-CLS chains are complete.
  release --stop-index N [--stop-index M ...] --reason TEXT --fix REF
                        the author's logged decision on open driver holds: one release record per stop record.
  stale-reason --module M --reason TEXT --fix REF [--kinds K ...]
                        A7's logged reason for a changed producing module of the R1 caches or of the learning
                        caches (xrun.LEARNING_KINDS: crop_store, detector_weights, g2_detections of round R2a;
                        scls_core_store, scls_weights, scls_half of round R2b) (an entry from the hash the caches
                        record, or reach through earlier entries, to the current hash), so the verifier and the
                        learning steps accept those caches without a recompute.
  read-only             code round R3, P1-24 (author decision 4 of 10 Dec 2026): after a complete verification
                        record of stage all on the current gate report (S1 (13): the caches hashed again first;
                        a difference is the stop cache_changed_after_verification), the write bits of the listed
                        cache files, of every file and folder of the crop tree, of the 20 scene folders under
                        cache/xview3 and of the quicklook folder are cleared (an unlisted entry in those folders
                        other than .DS_Store is a refusal); cache/xview3 itself, the detector cache, weights/ and
                        the log stay writable. One read_only record; a failed change is the stop
                        read_only_failed. Afterwards every subcommand that writes a cache refuses (P1-24, C2).
  exit-report [--confirmed ITEM=UTC ...]
                        code round R3, P1-22 and P1-26 (author decision 6): the 21 items of the exit checklist of
                        plan section 7 from the logs (sarscreen.xexit), one report file
                        logs/x_phase1_exit_report_<UTC>.md per run and one exit_report record with its SHA-256.
                        --confirmed records the author's confirmation of item 2, 3, 17, 20 or 21 at the time of
                        the author's answer (carried forward to later reports); a confirmation of item 20 before
                        the remove_d record or earlier than its time is a refusal. Runs while a hold is open.
  remove-d --approved UTC
                        code round R3, P1-26 (author decisions 3 and 5): after the read_only record and an exit
                        report with items 1 to 18 met that the author approved at UTC (not before the report; a
                        newer report needs a new approval), the 20 D folders move into the user's own Trash with
                        os.rename (never deleted, copied or chmod-ed), one remove_d_move record each, then the
                        write-once remove_d record. Every folder is checked before the first move; a failed
                        rename is the stop remove_d_move_failed (nothing moved back; after the release a new run
                        moves the folders still in place).
  discard-core --reason TEXT
                        R2c item 12 (author decision 2): the temporary S-CLS core file that score-d2 failed to move
                        goes to the Trash after its size and SHA-256 are checked against its store record (a
                        difference is the stop scls_core_file_changed), with one scls_cleanup record.

Driver holds (P1-03 "no open hold", exit checklist item 4): every stop record of the phase1 section is an
open hold until a release record names it. While a hold is open every subcommand except check (which logs the
open holds), release, stale-reason and exit-report refuses (exit 2, no record).

Every subcommand calls xroot.verify_freeze first and xroot.open_gate() before any read of D files; every
loader gets the gate. The public split, public.csv and the public shoreline archive are refused by name,
lookalike names included, before any file call. --root defaults to xroot.data_root(None) at call time (a
non-existent temporary folder while the tests run). The installed packages must equal the pins of rule
section 15 (A12). A step that writes starts only with free disk minus its planned write of at least 63 GiB
and checks 60 GiB before each file it writes (A11, a pause, never a deviation).

Every record goes to the "phase1" section of the validation G0-X log (x_holds.default_log, written through
x_g0x.update_log); the "g0x" section is read only. Records carry scene IDs, names relative to the project,
counts and numbers only: never a link or an absolute path.

Exit codes: 0 done; 2 refused before anything is done (no record); 3 a disk pause (record kind disk_pause)
or an internal error (record kind internal_error); 4 a stop held for the author (record kind stop). Every
run writes its record before its summary.

This driver only locates, reads, compares, writes and logs: it is not a producing module of the caches
(xrun.CACHE_PRODUCERS), so a later round may extend it without making a cache stale. The tool never runs on
its own; the author runs it on the real D only after the gate report of the synthetic tests is fresh.
tests/test_x_phase1_script.py runs it on synthetic scenes behind a synthetic gate.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import x_cachelist  # noqa: E402
import x_download  # noqa: E402
import x_draw  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
from sarscreen import (rule_v3, rule_v4, xexit, xg0x, xlabels, xmask, xp1cache, xphase1, xroot, xrun,  # noqa: E402
                       xview3)

TOOL = "scripts/x_phase1.py"
D_SPLIT = rule_v3.D_SPLIT
SUBCOMMANDS = ("check", "pass-a", "c2x", "pass-b", "g1", "verify", "release", "stale-reason", "read-only",
               "exit-report", "remove-d", "discard-core")
#: subcommands that run while a driver hold is open (check logs the holds; release and stale-reason are author
#: records; exit-report only reports, item 4 then not met)
HOLD_FREE = ("check", "release", "stale-reason", "exit-report")  # tests/test_x_phase1_script.py checks the others
EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP = xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP
EXIT_INTERNAL = EXIT_DISK = xrun.EXIT_INTERNAL

#: path components refused by name (case-insensitive) in --root, --labels and --shoreline: the public split
#: folder, the public label file and the public shoreline archive (shoreline/public.tar.gz)
PUBLIC_NAMES = (rule_v3.T_SPLIT, rule_v3.LABEL_FILES[rule_v3.T_SPLIT], f"{rule_v3.T_SPLIT}.tar.gz")
#: any component that starts with the public split's name and no further letter (public.tgz, public.tar,
#: public.csv.gz, public_shoreline.tar.gz) is refused as well
_PUBLIC_RE = re.compile(rf"^{re.escape(rule_v3.T_SPLIT.casefold())}(?![a-z])")
LABEL_NAME = rule_v3.LABEL_FILES[D_SPLIT]  # validation.csv
ARCHIVE_SUFFIX = ".tar.gz"
DRAW_RECORD_REL = x_draw.DRAW_RECORD_REL  # logs/x_draw.json of the project
GATE_REPORT_REL = "logs/x_synthetic_tests.xml"  # read only for the SHA-256 of a synthetic run's gate report

STRIP_CHECK_ROWS = (xp1cache.CFAR_STRIP_ROWS, 800)  # A13: 1,600 against 800-row strips, first D scene, log only
PASS_A_KINDS = xp1cache.PASS_A_KINDS
PASS_B_KINDS = xp1cache.PASS_B_KINDS
SCENE_KINDS = xphase1.SCENE_KINDS
C2X_INPUT_KINDS = ("geometry", "validity", "landmask", "official", "labels")  # the pass-A caches c2x reads
PASS_B_INPUT_KINDS = ("geometry", "validity", "landmask", "official", "bmax")  # the pass-A caches pass B reads
MiB = 1 << 20
# A11 planned writes (upper bounds, bytes): the six pass-A caches of an xView3 scene (about 80 MB, stored
# uncompressed, for a 29,400 x 24,400 px scene) and the two pass-B caches of a scene; the quicklooks are
# planned with their exact sizes (computed in memory before the c2x record).
PASS_A_SCENE_PLANNED = 256 * MiB
PASS_B_SCENE_PLANNED = 32 * MiB
PASS_A_VERDICT_FIELDS = ("cx3", "cx3_reason", "official_status")
PASS_B_VERDICT_FIELDS = ("variant", "cx3", "cx3_reason", "group_source")
_RESUME_IGNORED = ("utc", "gate_report_sha256")  # fields a resumed record may differ in
QUICKLOOK_NOTE = "masks only (L of V1, V2 and V3, N, official land), block resolution; no backscatter"


# ------------------------------------------------------------------ small helpers


def _path(s: str) -> Path:
    return Path(os.path.expanduser(s))


def _refuse_public(args, names: Sequence[str] = ("root", "labels", "shoreline")) -> None:
    """Refuse the public split, public.csv and the public shoreline archive by name (and every component that
    starts with the public split's name), before any file call; ``names``: the path arguments to check (the
    phase-1 tools pass every path argument they have)."""
    for name in names:
        v = getattr(args, name, None)
        if v is None:
            continue
        parts = [p.casefold() for p in Path(os.fspath(v)).parts]
        bad = [p for p in parts if p in PUBLIC_NAMES or _PUBLIC_RE.match(p)]
        if bad:
            raise xrun.RunRefused(f"--{name} names {bad[-1]!r}: phase 1 reads D (the validation split) only; the "
                                  f"public split, public.csv and the public shoreline archive are refused")


def _rec(kind: str, body: Mapping[str, object], **extra) -> dict:
    """A phase-1 record from a helper's body (its "kind" and "rule_version" checked and set by make_record)."""
    b = dict(body)
    if "kind" in b and b.pop("kind") != kind:
        raise ValueError(f"record body of another kind than {kind}")
    if "rule_version" in b and b.pop("rule_version") != rule_v4.RULE_VERSION:
        raise ValueError("record body of another rule version")
    b.update(extra)
    return xrun.make_record(kind, **b)


def _stop(message: str, reason: str, scene: Optional[str] = None, **fields) -> None:
    rf: Dict[str, object] = {"reason": reason}
    if scene is not None:
        rf["scene"] = scene
    rf.update(fields)
    raise xrun.RunStop(message, record_fields=rf)


def _planned(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> int:
    return int(sum(np.asarray(a).nbytes for a in arrays.values()) + len(json.dumps(xrun.jsonable(meta))) + 64 * 1024)


def _cache_path(sid: str, kind: str) -> Path:
    return xrun.cache_root(None) / sid / f"{kind}.npz"


def _quicklook_path(sid: str, layer: str) -> Path:
    return xrun.quicklook_root(None) / f"{sid}_{layer}.png"


def _rerun_of(reason, fix, what: str) -> Optional[xrun.Rerun]:
    if reason is None and fix is None:
        return None
    if not reason or not fix:
        raise xrun.RunRefused(f"{what} needs both a reason and a fix reference (A6, A7)")
    try:
        return xrun.Rerun(reason, fix)
    except ValueError as e:
        raise xrun.RunRefused(str(e)) from None


def _rerun(args) -> Optional[xrun.Rerun]:
    return _rerun_of(getattr(args, "rerun_reason", None), getattr(args, "rerun_fix", None),
                     "a re-run (--rerun-reason and --rerun-fix)")


def _differences_text(diffs: Sequence[Mapping[str, object]], limit: int = 6) -> str:
    out = [f"{d.get('category')} {d.get('field')}: logged {d.get('logged')!r}, now {d.get('now')!r}"
           for d in list(diffs)[:limit]]
    more = len(diffs) - limit
    return "; ".join(out) + (f"; and {more} more" if more > 0 else "")


def _guard_numbers(d: Mapping[str, object]) -> dict:
    return {k: v for k, v in d.items() if k not in ("guard", "step")}


def _strip_volatile(rec: Mapping[str, object]) -> dict:
    return {k: v for k, v in rec.items() if k not in _RESUME_IGNORED}


def _write_or_match(log: xrun.Phase1Log, key: Tuple[str, ...], rec: Mapping[str, object], *,
                    rerun: Optional[xrun.Rerun], verdict_fields: Sequence[str] = ()) -> None:
    """write_once, except that a record already written by an interrupted run of the same step (no re-run)
    is kept when it equals the recomputation (time and gate report aside); a difference is a stop."""
    old = log.get(*key)
    if old is not None and rerun is None:
        if _strip_volatile(old) != _strip_volatile(xrun.jsonable(rec)):
            _stop(f"{'.'.join(key)}: the record of an interrupted run differs from the recomputation: stop and ask "
                  f"the author", "resume_mismatch", key[1] if len(key) > 1 else None, key=list(key))
        return
    log.write_once(key, rec, rerun=rerun if old is not None else None, verdict_fields=verdict_fields)


# ------------------------------------------------------------------ the run context


@dataclass
class Ctx:
    """What every subcommand has verified and read before its own step."""

    args: argparse.Namespace
    project: Path
    log: xrun.Phase1Log
    gate: xroot.Gate
    gate_sha: str
    freeze: dict
    rule_check: dict
    pins: dict
    env: dict = field(default_factory=dict)
    manifest_sha256: str = ""
    draw_sha256: str = ""
    order: List[str] = field(default_factory=list)
    d: List[str] = field(default_factory=list)
    c1: Optional[xg0x.G0XResult] = None
    c1_positions: List[dict] = field(default_factory=list)
    g0x: dict = field(default_factory=dict)
    s_vh: dict = field(default_factory=dict)
    v2_admissible: Optional[bool] = None
    labels_record: dict = field(default_factory=dict)
    label_totals: dict = field(default_factory=dict)
    item8: Dict[str, dict] = field(default_factory=dict)

    @property
    def scene_records(self) -> Dict[str, dict]:
        return (self.g0x.get("scenes") or {}) if isinstance(self.g0x, dict) else {}

    def logged7(self, sid: str) -> Optional[dict]:
        return xphase1.g0x_item(self.scene_records.get(sid), 7)


def _gate_sha(gate: xroot.Gate, project: Path) -> str:
    """SHA-256 of the gate report: the read gate's "junit_sha256" (real runs); for a synthetic gate (tests
    only) the SHA-256 of <project>/logs/x_synthetic_tests.xml of the injected project."""
    if gate.real:
        return xrun.gate_report_sha256(dict(gate.record))
    return xrun.gate_report_sha256(None, report=Path(project) / GATE_REPORT_REL)


def _preflight(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> Ctx:
    """The checks every subcommand runs first, in this order: the freeze (xroot.verify_freeze, then the draw
    tool's view of it with the recorded comment lines), the pins (A12) with the run environment (pins, macOS
    build, Python, seeds; logged in the main record of every run and in its end record), the read gate."""
    freeze = xroot.verify_freeze(project)
    rule_check = x_draw.verify_freeze(project)
    env = xrun.run_environment()  # xrun.check_pins first: PinMismatch (exit 2) on any difference
    pins = env["pins"]
    if env_out is not None:
        env_out["environment"] = env
    root = xroot.data_root(args.root)
    gate = xroot.open_gate(root)
    return Ctx(args=args, project=Path(project), log=log, gate=gate, gate_sha=_gate_sha(gate, project),
               freeze=freeze, rule_check=rule_check, pins=pins, env=env)


def _holds_text(holds: Sequence[Mapping[str, object]], limit: int = 6) -> str:
    out = [f"event {h['index']}: {h.get('reason')}" + (f" ({h['scene']})" if h.get("scene") else "")
           for h in list(holds)[:limit]]
    more = len(holds) - limit
    return "; ".join(out) + (f"; and {more} more" if more > 0 else "")


def _require_no_hold(ctx: Ctx) -> None:
    """P1-03 "no open hold": a stop record without a later release record refuses the subcommand."""
    holds = ctx.log.open_holds()
    if holds:
        raise xrun.RunRefused(f"{len(holds)} open driver hold(s) ({_holds_text(holds)}): phase 1 waits for the "
                              f"author's decision, logged with x_phase1.py release --stop-index N --reason TEXT "
                              f"--fix REF")


def _read_draw(project: Path) -> Tuple[dict, str]:
    p = xrun.guard_path(Path(project) / DRAW_RECORD_REL, "draw record")
    data = p.read_bytes()
    try:
        draw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise xrun.RunRefused(f"{DRAW_RECORD_REL} is not valid JSON") from None
    if not isinstance(draw, dict):
        raise xrun.RunRefused(f"{DRAW_RECORD_REL} is not a JSON object")
    return draw, hashlib.sha256(data).hexdigest()


def _c1_positions(lines: Sequence[Mapping[str, object]], order: Sequence[str], gone: Sequence[str]) -> List[dict]:
    """The evidence per first-20 position, as xg0x.c1_evidence reads it (True, False or None)."""
    out = []
    for sid in list(order)[:xg0x.C1_POSITIONS]:
        got = [xg0x.passed_items_3_and_4(x) for x in lines if x.get("scene") == sid and x.get("split") == D_SPLIT]
        val = True if True in got else (False if (False in got or sid in set(gone)) else None)
        out.append({"scene": sid, "passed_items_3_and_4": val, "not_received": sid in set(gone)})
    return out


def _d_state(ctx: Ctx) -> None:
    """D, C1, the s_VH record, the labels record and the item 8 details (check, and again in every later
    subcommand). Stops (exit 4) are reported before refusals (author decision R1)."""
    rule_check = ctx.rule_check
    manifest, manifest_sha, _ = x_draw.read_frozen_manifest(ctx.project, rule_check)
    draw, draw_sha = _read_draw(ctx.project)
    expected = x_download.checked_draw(manifest, manifest_sha, draw, rule_check, draw_sha)
    order = x_g0x.split_order(manifest, D_SPLIT)
    if order != list(expected["splits"][D_SPLIT]["order"]):
        raise xrun.RunRefused("the validation order of the frozen manifest differs from the order of the checked draw")
    gate = ctx.gate
    states = x_g0x.scene_states(gate.root, manifest, gate=gate)
    log_path = x_holds.default_log(x_holds.VALIDATION)
    held = x_g0x.held_in_order(states, x_g0x.received_in_order(states, order), log_path, D_SPLIT)
    if held:
        _stop(x_holds.held_text(D_SPLIT, held) + "; phase 1 does not start", "g0x_hold", held=held)
    d = x_g0x.complete_d(order, states)
    if len(d) != rule_v3.D_SIZE:
        raise xrun.RunRefused(f"D holds {len(d)} scenes; phase 1 needs the {rule_v3.D_SIZE} scenes of D")
    xphase1.d_sets(d)
    g0x = (x_g0x.read_log(log_path).get(x_g0x.LOG_KEY) or {})
    labels_rec = ((g0x.get("labels") or {}).get(D_SPLIT))
    if isinstance(labels_rec, Mapping):
        stops = [r for r in labels_rec.get("results") or [] if r.get("consequence") in xg0x.STOP_CONSEQUENCES]
        if stops:
            _stop("the G0-X labels record of D stops (items 10 to 14): stop and ask the author", "labels_record_stops",
                  items=[r.get("item") for r in stops])
    lines = x_g0x.result_lines(gate.root, gate=gate)
    gone = x_g0x.not_received_in_order(states, order)
    c1 = xg0x.c1_evidence(lines, order, not_received=gone)
    if c1.consequence == "C1":
        raise xrun.RunRefused("contingent C1 is in force (no first-20 validation position passed items 3 and 4 with "
                              "VH): the R1 driver covers D without C1; ask the author")
    if c1.consequence != "none":
        raise xrun.RunRefused(f"contingent C1 is not decided ({c1.consequence}: {c1.details.get('n_known')} of "
                              f"{xg0x.C1_POSITIONS} first positions known); phase 1 waits")
    s_vh = g0x.get(x_g0x.S_VH_KEY)
    if not isinstance(s_vh, Mapping):
        raise xrun.RunRefused("the s_VH record of C2-X (G0-X log, key c2x_s_vh) is missing: run the G0-X labels step "
                              "first")
    try:
        v2 = xphase1.v2_admissible_of(s_vh)
    except ValueError as e:
        _stop(f"the s_VH record is not consistent ({e}): stop and ask the author", "s_vh_record")
    if list(s_vh.get("scenes") or []) != d:
        _stop("the s_VH record pools other scenes than D: stop and ask the author", "s_vh_scenes")
    if not isinstance(labels_rec, Mapping):
        raise xrun.RunRefused("the G0-X labels record of D is missing: run the G0-X labels step first")
    if list(labels_rec.get("accepted") or []) != d:
        _stop("the G0-X labels record covers other scenes than D: stop and ask the author", "labels_scenes")
    try:
        totals = xphase1.label_totals_of(labels_rec)
    except (ValueError, KeyError, TypeError) as e:
        _stop(f"the G0-X labels record cannot give the D label totals ({type(e).__name__}): stop and ask the author",
              "labels_record")
    item8 = x_g0x.item8_details_of(log_path, d)
    missing = [s for s in d if s not in item8]
    if missing:
        raise xrun.RunRefused(f"G0-X item 8 details missing for D scene(s) {missing}")
    ctx.manifest_sha256, ctx.draw_sha256, ctx.order, ctx.d = manifest_sha, draw_sha, list(order), list(d)
    ctx.c1, ctx.c1_positions = c1, _c1_positions(lines, order, gone)
    ctx.g0x, ctx.s_vh, ctx.v2_admissible = g0x, dict(s_vh), v2
    ctx.labels_record, ctx.label_totals, ctx.item8 = dict(labels_rec), totals, item8


def _d_sets_body(ctx: Ctx) -> dict:
    sets = xphase1.d_sets(ctx.d)
    return {"D": sets["D"], "D1": sets["D1"], "D2": sets["D2"], "validation_order": ctx.order,
            "draw_sha256": ctx.draw_sha256, "manifest_sha256": ctx.manifest_sha256, "source": "x_g0x.complete_d"}


def _first_read_only(log) -> Optional[int]:
    """Index of the first read_only record of the phase1 events (None before the seal of P1-24)."""
    ev = (log.read() or {}).get("events")
    for i, e in enumerate(ev if isinstance(ev, list) else []):
        if isinstance(e, Mapping) and e.get("kind") == "read_only":
            return i
    return None


def _require_check(ctx: Ctx, *, sealed_ok: bool = False) -> None:
    """The later subcommands: the D-sets and C1 records of check exist and still hold. Then (code round R3,
    author decision 2 of 10 Dec 2026, A7 through this check): once a read_only record exists every caller that
    writes a cache refuses (P1-24, question C2), the producer drivers x_crops.py, x_detector.py and x_scls.py
    included; check, verify, read-only, exit-report and remove-d pass ``sealed_ok=True``. Last, the R2c item 11
    check of a crop-store supersede, called by its module-level name."""
    rec = ctx.log.get("d_sets")
    if not isinstance(rec, Mapping):
        raise xrun.RunRefused("no D-sets record: run x_phase1.py check first")
    now = _d_sets_body(ctx)
    changed = [k for k in ("D", "D1", "D2", "draw_sha256", "manifest_sha256") if rec.get(k) != now[k]]
    if changed:
        _stop(f"D has changed since the D-sets record ({changed}): stop and ask the author", "d_sets_changed",
              fields=changed)
    c1 = ctx.log.get("c1")
    if not isinstance(c1, Mapping) or c1.get("consequence") != "none":
        raise xrun.RunRefused("no C1 record deciding C1 not in force: run x_phase1.py check first")
    if not sealed_ok:
        sealed = _first_read_only(ctx.log)
        if sealed is not None:
            raise xrun.RunRefused(f"the caches are read-only since phase1 event {sealed} (P1-24, question C2)")
    _require_logged_fix_for_crop_supersede(ctx)


def _require_logged_fix_for_crop_supersede(ctx: Ctx) -> None:
    """R2c item 11 (author decision 2 of 10 Dec 2026; B12, B13): the crop-store supersede of scripts/x_crops.py
    (``ctx.args.supersede`` True and no ``ctx.args.cmd``: its parser has no subcommand) is refused
    (xrun.RunRefused: exit 2, no record) while the g2 record fails (xphase1.g2_failing) and no c10 record exists:
    the supersede would be an unlogged fix. Narrow (decision 12): a g2_failed record does not change it, and the
    supersede modes of pass A and pass B (cmd set) are not affected. x_crops.py itself is not edited (A7)."""
    args = getattr(ctx, "args", None)
    if getattr(args, "supersede", False) is not True or getattr(args, "cmd", None) is not None:
        return
    if xphase1.g2_failing(ctx.log.get("g2")) and ctx.log.get("c10") is None:
        raise xrun.RunRefused("B12, B13: G2 failed and no C10 fix record exists: a crop-store supersede now would be "
                              "an unlogged fix; log the fix first with x_detector.py c10, or report the failure with "
                              "x_detector.py report-g2-failed")


# ------------------------------------------------------------------ check


def run_check(ctx: Ctx) -> Tuple[int, str]:
    # A11 binds writing steps; check writes only records, so its df reading is logged with a planned write of 0
    disk = xrun.start_guard(xrun.cache_root(None), 0, step="check")
    _d_state(ctx)
    log = ctx.log
    holds = log.open_holds()
    gate_info = {"real": bool(ctx.gate.real), "gate_report_sha256": ctx.gate_sha,
                 "tests": ctx.gate.record.get("tests")}
    s = ctx.s_vh
    log.append_event(xrun.make_record(
        "preconditions", tool=TOOL, freeze={"hash_file_sha256": ctx.freeze.get("hash_file_sha256"),
                                             "v3_hash_file_sha256": (ctx.freeze.get("v3_record") or {}).get(
                                                 "hash_file_sha256")},
        gate=gate_info, environment=ctx.env, disk=disk, n_d=len(ctx.d), draw_sha256=ctx.draw_sha256,
        manifest_sha256=ctx.manifest_sha256, holds=holds, c1=ctx.c1.consequence,
        s_vh={k: s.get(k) for k in x_g0x.S_VH_FIELDS},
        label_totals={k: ctx.label_totals[k] for k in ("n_rows", "n_errors", "n_ships")}))
    c1_body = {"consequence": ctx.c1.consequence, "passed": ctx.c1.passed, "details": dict(ctx.c1.details),
               "positions": ctx.c1_positions, "source": "xg0x.c1_evidence over every G0-X result line and the "
                                                        "positions resolved without being received"}
    old = log.get("c1")
    if old is None:
        log.write_once("c1", xrun.make_record("c1", **c1_body))
    elif old.get("consequence") != c1_body["consequence"] or old.get("details") != xrun.jsonable(c1_body["details"]):
        _stop("the C1 evidence differs from the C1 record: stop and ask the author", "c1_changed")
    body = _d_sets_body(ctx)
    old = log.get("d_sets")
    if old is None:
        log.write_once("d_sets", xrun.make_record("d_sets", **body))
    else:
        _require_check(ctx, sealed_ok=True)  # check writes no cache: it runs after the seal too
    lines = [f"freeze verified; gate {'real' if ctx.gate.real else 'synthetic'}; pins match; "
             f"{disk['free_gib']} GiB free",
             f"D complete: {len(ctx.d)} scenes; D1 {len(body['D1'])}, D2 {len(body['D2'])}; draw SHA-256 "
             f"{ctx.draw_sha256}",
             f"C1 not in force ({ctx.c1.details.get('n_passed')} of {xg0x.C1_POSITIONS} first positions passed "
             f"items 3 and 4)",
             f"s_VH {s.get('s_VH')} (V2 {'admissible' if ctx.v2_admissible else 'inadmissible'}); labels "
             f"{ctx.label_totals['n_rows']} rows, {ctx.label_totals['n_ships']} ships, "
             f"{ctx.label_totals['n_errors']} errors",
             (f"{len(holds)} open driver hold(s): {_holds_text(holds)}; every later subcommand refuses until the "
              f"author releases them" if holds else "no open driver hold")]
    return EXIT_OK, log.write_summary("x_phase1 check", lines)


# ------------------------------------------------------------------ the shoreline archive and label file


def _check_inputs(args, *, labels: bool) -> Tuple[Optional[Path], Path]:
    if labels:
        if args.labels is None:
            raise xrun.RunRefused("--labels (the validation label file under the data root) is required")
        if Path(args.labels).name != LABEL_NAME:
            raise xrun.RunRefused(f"--labels must name {LABEL_NAME}")
    if args.shoreline is None:
        raise xrun.RunRefused("--shoreline (the validation shoreline archive under the data root) is required")
    if not Path(args.shoreline).name.casefold().endswith(ARCHIVE_SUFFIX):
        raise xrun.RunRefused("--shoreline must name the validation shoreline archive (.tar.gz), read in one pass")
    return (Path(args.labels) if labels else None), Path(args.shoreline)


def _item9_check(ctx: Ctx, kind: str, path: Path) -> str:
    """SHA-256 of the file (through the gate) against the latest passing G0-X item 9 record: stop on any
    difference (A5)."""
    r = xg0x.item9_file_hash(path, xg0x.expected_sha1(kind, D_SPLIT), gate=ctx.gate)
    sha = r.details["sha256"]
    key = f"{kind}/{D_SPLIT}"
    diffs = xphase1.item9_compare(ctx.g0x.get("files"), key, sha)
    if diffs:
        _stop(f"the SHA-256 of the {kind} file differs from G0-X item 9 ({key}): stop and ask the author (A5)",
              "item9", differences=diffs)
    return sha


def _members(ctx: Ctx, archive: Path, sha: str, step: str) -> Dict[str, Optional[List[np.ndarray]]]:
    members = xview3.read_contour_members(archive, ctx.d, gate=ctx.gate)
    entries = []
    for s in ctx.d:
        c = members[s]
        entries.append({"scene": s, "present": c is not None, "n_contours": None if c is None else len(c),
                        "n_vertices": None if c is None else int(xmask.contour_vertices_xy(c).shape[0])})
    ctx.log.append_event(xrun.make_record("member_log", step=step, archive=archive.name, sha256=sha, scenes=entries,
                                          n_missing=sum(1 for e in entries if not e["present"])))
    return members


# ------------------------------------------------------------------ pass A


def _item7(geom, bathy, contours, infos, owi) -> "xp1cache.Item7Recompute":
    """Item 7 recomputed (xp1cache.item7_of_scene); an undecidable CRS stays the stop of DEVIATIONS entry 21,
    and a recomputation the G0-X rule stops on is a stop."""
    try:
        return xp1cache.item7_of_scene(geom, bathy, contours, infos, owi)
    except xmask.CrsUndecided as e:
        _stop(f"{geom.scene_id}: the CRS of bathymetry.tif cannot be decided ({e}): stop and ask the author "
              f"(DEVIATIONS entry 21)", "item7_crs_undecided", geom.scene_id)
    except ValueError as e:
        if str(e).startswith("G0-X item 7 stops"):
            _stop(f"{geom.scene_id}: {e} (DEVIATIONS entry 21): stop and ask the author", "item7_stops", geom.scene_id)
        raise


def _locate(ctx: Ctx, sid: str):
    try:
        files = xview3.locate_scene(ctx.gate.root, D_SPLIT, sid, gate=ctx.gate)
    except FileNotFoundError:
        _stop(f"{sid}: the scene folder of a D scene is missing: stop and ask the author", "scene_folder_missing", sid)
    except ValueError:  # locate_scene raises ValueError only when both extraction layouts hold VV_dB.tif
        _stop(f"{sid}: both extraction layouts hold VV_dB.tif: stop and ask the author", "ambiguous_layout", sid)
    infos = xview3.read_headers(files, gate=ctx.gate)
    if "vv" not in infos:
        _stop(f"{sid}: VV_dB.tif is missing: stop and ask the author", "vv_missing", sid)
    return files, infos


def _stop_on(diffs: Sequence[Mapping[str, object]], categories: Sequence[str], sid: str, what: str,
             reason: str) -> None:
    hit = [d for d in diffs if d.get("category") in categories]
    if hit:
        _stop(f"{sid}: {what} differ from G0-X item 8 ({_differences_text(hit)}): stop and ask the author (A5)",
              reason, sid, differences=hit)


def _earlier_stops(log: xrun.Phase1Log, sid: str) -> int:
    return sum(1 for e in (log.get("events") or []) if e.get("kind") == "stop" and e.get("scene") == sid)


def _supersede_scene(ctx: Ctx, sid: str, kinds: Sequence[str], rerun: xrun.Rerun) -> None:
    for kind in kinds:
        p = _cache_path(sid, kind)
        if os.path.lexists(xrun.guard_path(p, "cache file")):
            xrun.supersede_file(p, supersede=True, reason=rerun.reason, fix=rerun.fix,
                                record_name=xphase1.scene_cache_name(sid, kind), log=ctx.log, scene=sid)


def _write_caches(ctx: Ctx, sid: str, built: Mapping[str, tuple], kinds: Sequence[str], *, step: str,
                  identical_ok: bool) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """The caches of one scene (A7: SHA-256 and provenance), each after the 60 GiB check of A11; returns the
    cache records and the pre-write disk readings."""
    caches, pre = {}, {}
    for kind in kinds:
        arrays, meta = built[kind]
        pre[kind] = _guard_numbers(xrun.pre_write_check(xrun.cache_root(None), _planned(arrays, meta),
                                                        step=f"{step} {kind}"))
        caches[kind] = xrun.write_cache_npz(_cache_path(sid, kind), arrays, meta,
                                            provenance=xrun.provenance(kind, gate_report_sha256=ctx.gate_sha),
                                            record_name=xphase1.scene_cache_name(sid, kind),
                                            identical_ok=identical_ok)
    return caches, pre


def _pass_a_scene(ctx: Ctx, sid: str, contours: Optional[List[np.ndarray]], df, *, rerun: Optional[xrun.Rerun],
                  first: bool, disk: Mapping[str, object]) -> dict:
    log, gate = ctx.log, ctx.gate
    supersede = rerun is not None
    step = f"pass-a {sid}"
    # 1. shoreline member (A2)
    if contours is None:
        _stop(f"{sid}: the validation shoreline archive has no member {xview3.contour_file_name(sid)}: stop and ask "
              f"the author (A2)", "shoreline_member_missing", sid)
    # 2. headers and R x C against item 8
    files, infos = _locate(ctx, sid)
    geom = xview3.scene_geometry(infos["vv"], sid, D_SPLIT)
    member = xphase1.member_entry(sid, True, contours, geom)
    logged8 = ctx.item8[sid]
    if logged8.get("n_cells") != geom.R * geom.C:
        _stop(f"{sid}: R x C = {geom.R * geom.C} differs from the G0-X item 8 n_cells {logged8.get('n_cells')}: stop "
              f"and ask the author (A5)", "item8_grid", sid,
              differences=[{"category": "grid", "field": "n_cells", "logged": logged8.get("n_cells"),
                            "now": geom.R * geom.C}])
    # 3. decode with the item 8 counts (timed: P1-08)
    t0 = time.perf_counter()
    dec = xview3.decode_scene(files, infos, gate=gate, **xp1cache.DECODE_KWARGS)
    decode_seconds = round(time.perf_counter() - t0, 3)
    # 4. validity, N, units (as the G0-X checks: validity_grid of the prepared VV plane)
    validity = xp1cache.scene_validity(dec, geom)
    diffs8 = xphase1.item8_compare(logged8, xphase1.item8_recompute(dec.value_counts, geom, validity))
    _stop_on(diffs8, ("value_counts", "item8"), sid, "the decode value counts", "item8_value_counts")
    _stop_on(diffs8, ("validity",), sid, "the units", "item8_units")
    _stop_on(diffs8, ("grid",), sid, "the cell grid", "item8_grid")
    # 5 and 6. grey values and the three masks with one fill index
    masks = xp1cache.scene_masks(dec, validity, geom)
    # 7 and 8. bathymetry, official land, contour alignment, item 7
    bathy = xview3.load_bathymetry(files, infos, gate=gate)
    owi = xview3.owi_value_counts(files, infos, gate=gate)
    rec7 = _item7(geom, bathy, contours, infos, owi)
    logged7 = ctx.logged7(sid)
    state = xphase1.item7_state(logged7)
    completion = None
    if state == "decided":
        diffs7 = xphase1.item7_compare(logged7, rec7)
        if diffs7:
            _stop(f"{sid}: item 7 recomputed differs from G0-X ({_differences_text(diffs7)}): stop and ask the author "
                  f"(A5)", "item7", sid, differences=diffs7)
    elif state == "pending":
        completion = xphase1.item7_completion(sid, logged7, rec7, member)
    else:
        _stop(f"{sid}: G0-X item 7 is {state}; pass A completes only an item 7 pending for the contour alignment "
              f"(A1): stop and ask the author", "item7_state", sid, state=state)
    # 9. block maxima of the four statistics
    bmax = xp1cache.scene_bmax(dec, geom)
    strip = None
    if first and not supersede and log.get("strip_check") is None:
        b2 = xp1cache.scene_bmax(dec, geom, strip_rows=STRIP_CHECK_ROWS[1])
        strip = xphase1.strip_check(bmax, b2, strip_rows=STRIP_CHECK_ROWS)
        del b2
    # 10. label rows of the scene
    lab = xp1cache.scene_label_rows(df, sid, geom, dec, validity)
    per = (ctx.label_totals.get("per_scene") or {}).get(sid)
    tot = ({k: per[k] for k in ("n_rows", "n_errors", "n_ships")} if isinstance(per, Mapping) else {})
    diffs_l = xphase1.label_totals_compare(dict(tot, per_scene={sid: per}), {sid: lab})
    if diffs_l:
        _stop(f"{sid}: the label rows differ from the G0-X labels record or hold label errors "
              f"({_differences_text(diffs_l)}): stop and ask the author (A5)", "labels", sid, differences=diffs_l)
    # 11. footprint and region against item 8
    _stop_on(diffs8, ("footprint", "region"), sid, "the footprint or region", "item8_footprint_region")
    # 12. caches (built first, so nothing is written for a scene that cannot be cached)
    built = xp1cache.pass_a_caches(geom, validity, dec.value_counts, masks, rec7, contours, bmax, lab)
    del dec, bmax
    body = {"scene": sid, "d_index": ctx.d.index(sid), "gate_report_sha256": ctx.gate_sha,
            "cx3": bool(rec7.cx3), "cx3_reason": rec7.cx3_reason, "official_status": rec7.official_status,
            "item7": {"state": state, "compared": state == "decided", "completed": completion is not None,
                      "alignment": built["official"][1]["alignment"]},
            "member": member, "n_cells": int(geom.R * geom.C), "n_units": int(np.asarray(validity.unit_mask).sum()),
            "labels": {"n_rows": int(lab.n), "n_errors": int(np.count_nonzero(lab.error)),
                       "n_ships": int(np.asarray(lab.sets["ship"]).sum())},
            "region": built["geometry"][1]["region"],
            "footprint": [float(x) for x in built["geometry"][0]["footprint"]],
            "land_blocks": {v: int(masks[v].n_land) for v in masks}, "earlier_stops": _earlier_stops(log, sid),
            "decode_seconds": decode_seconds, "environment": ctx.env}
    old = log.get("pass_a", sid)
    rr = rerun if (supersede and old is not None) else None
    if supersede:
        if old is not None:
            changed = [f for f in PASS_A_VERDICT_FIELDS if old.get(f) != xrun.jsonable(body[f])]
            if changed:
                _stop(f"{sid}: the recompute changes {changed} of the pass-A record; nothing was replaced: stop and "
                      f"ask the author", "changed_on_rerun", sid, fields=changed,
                      previous={f: old.get(f) for f in changed}, new={f: body[f] for f in changed})
        _supersede_scene(ctx, sid, PASS_A_KINDS, rerun)
    caches, pre = _write_caches(ctx, sid, built, PASS_A_KINDS, step=step, identical_ok=not supersede)
    if completion is not None:
        _write_or_match(log, ("item7_completion", sid), _rec("item7_completion", completion,
                                                             gate_report_sha256=ctx.gate_sha),
                        rerun=rerun if supersede else None, verdict_fields=("cx3", "cx3_reason"))
    if strip is not None:
        log.write_once("strip_check", xrun.make_record("strip_check", scene=sid, gate_report_sha256=ctx.gate_sha,
                                                       **strip))
    rec = xrun.make_record("pass_a_scene", caches=caches, disk={"start": _guard_numbers(disk), "pre_write": pre},
                           **body)
    log.write_once(("pass_a", sid), rec, rerun=rr, verdict_fields=PASS_A_VERDICT_FIELDS)
    return rec


def _label_totals_check(ctx: Ctx) -> dict:
    """The D label totals over the pass-A records of all 20 scenes against the G0-X labels record (P1-03 pass A
    step 10): a difference is a stop (A5). pass-a runs it after its loop and c2x again before it decides."""
    recs = [ctx.log.get("pass_a", s) for s in ctx.d]
    tot = {k: sum(int(r["labels"][k]) for r in recs) for k in ("n_rows", "n_errors", "n_ships")}
    want = {k: ctx.label_totals[k] for k in tot}
    if tot != want:
        _stop(f"the D label totals of pass A {tot} differ from the G0-X labels record {want}: stop and ask the "
              f"author (A5)", "label_totals", totals=tot, record=want)
    return tot


def _scene_mode(ctx: Ctx, group: str) -> Optional[xrun.Rerun]:
    """The single-scene recompute mode of pass A or pass B (--scene ID --supersede --reason TEXT --fix REF):
    the Rerun of the mode, or None in the normal mode. Refused unless the four options come together, the scene
    is in D and, if the scene has a record of ``group``, the gate report changed since it (A6, A7)."""
    args = ctx.args
    if args.scene is None and not args.supersede and args.reason is None and args.fix is None:
        return None
    if args.scene is None or not args.supersede or not args.reason or not args.fix:
        raise xrun.RunRefused("the single-scene recompute mode needs --scene ID --supersede --reason TEXT --fix REF "
                              "together (A7)")
    if args.scene not in ctx.d:
        raise xrun.RunRefused(f"--scene {args.scene} is not a scene of D")
    rerun = _rerun_of(args.reason, args.fix, "the single-scene recompute mode")
    old = ctx.log.get(group, args.scene)
    if old is not None and old.get("gate_report_sha256") == ctx.gate_sha:
        raise xrun.RunRefused(f"{args.scene}: the gate report is unchanged since its {group} record, so no logged "
                              f"implementation fix has run (A6, A7)")
    return rerun


def run_pass_a(ctx: Ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx)
    labels_path, archive = _check_inputs(args, labels=True)
    rerun = _scene_mode(ctx, "pass_a")
    targets = [args.scene] if rerun is not None else [s for s in ctx.d if log.get("pass_a", s) is None]
    lines: List[str] = []
    if targets:
        disk = xrun.start_guard(xrun.cache_root(None), len(targets) * PASS_A_SCENE_PLANNED, step="pass-a")
        lab_sha = _item9_check(ctx, "label", labels_path)
        shore_sha = _item9_check(ctx, "shoreline", archive)
        members = _members(ctx, archive, shore_sha, "pass-a")
        df = xlabels.read_label_file(labels_path, gate=ctx.gate)
        lines.append(f"{len(targets)} scene(s) to do; {disk['free_gib']} GiB free; label file and shoreline archive "
                     f"match G0-X item 9 (SHA-256 {lab_sha[:12]}..., {shore_sha[:12]}...)")
        for sid in targets:
            rec = _pass_a_scene(ctx, sid, members[sid], df, rerun=rerun, first=(sid == ctx.d[0]), disk=disk)
            lines.append(f"  {sid}: C-X3 {rec['cx3_reason'] if rec['cx3'] else 'no'}; official land "
                         f"{rec['official_status']}; {rec['labels']['n_ships']} ships; {rec['n_units']} units; "
                         f"decode {rec['decode_seconds']} s")
    done = [s for s in ctx.d if log.get("pass_a", s) is not None]
    if len(done) == len(ctx.d):
        tot = _label_totals_check(ctx)
        lines.append(f"pass A complete for all {len(ctx.d)} D scenes ({tot['n_rows']} label rows, {tot['n_ships']} "
                     f"ships)")
    else:
        lines.append(f"pass A done for {len(done)} of {len(ctx.d)} D scenes")
    if rerun is not None and log.get("c2x") is not None:
        lines.append("the records built on the replaced caches (c2x, then pass B of the scene, item 15 and g1) are "
                     "stale: re-run them under A6 before they are used")
    return EXIT_OK, log.write_summary("x_phase1 pass-a", lines or ["nothing to do"])


# ------------------------------------------------------------------ cached scenes and the inputs of derived records


def _reader() -> xphase1.FolderReader:
    return xphase1.FolderReader(cache_root=xrun.cache_root(None), quicklook_root=xrun.quicklook_root(None))


def load_scene_caches(ctx: Ctx, sid: str, kinds: Sequence[str], records: Mapping[str, Mapping[str, object]]
                      ) -> Dict[str, tuple]:
    """The caches of one scene, each with the SHA-256 of its record (a missing or changed file is a stop)."""
    reader = _reader()
    out = {}
    for kind in kinds:
        name = xphase1.scene_cache_name(sid, kind)
        rec = records.get(kind)
        if not isinstance(rec, Mapping):
            raise xrun.RunRefused(f"{name}: no cache record")
        if not reader.exists(name):
            _stop(f"{name} is missing: stop and ask the author", "cache_missing", sid, file=name)
        if reader.sha256(name) != rec.get("sha256"):
            _stop(f"{name}: the SHA-256 differs from its record: stop and ask the author", "cache_changed", sid,
                  file=name)
        arrays, meta = reader.load_npz(name)
        meta = dict(meta)
        meta.pop("provenance", None)
        out[kind] = (arrays, meta)
    return out


def _scene_records(ctx: Ctx, sid: str) -> Dict[str, dict]:
    recs = dict((ctx.log.get("pass_a", sid) or {}).get("caches") or {})
    recs.update((ctx.log.get("pass_b", sid) or {}).get("caches") or {})
    return recs


def _all_caches(ctx: Ctx, kinds: Sequence[str] = SCENE_KINDS) -> Dict[str, Dict[str, tuple]]:
    return {s: load_scene_caches(ctx, s, kinds, _scene_records(ctx, s)) for s in ctx.d}


def _cache_records(ctx: Ctx) -> Dict[str, dict]:
    """Every R1 cache record of the log by its project-relative name."""
    out: Dict[str, dict] = {}
    for s in ctx.d:
        for r in _scene_records(ctx, s).values():
            out[r["file"]] = r
    return out


def _inputs(ctx: Ctx, scenes: Sequence[str], kinds: Sequence[str]) -> Dict[str, str]:
    """The SHA-256 of the caches a derived record is computed from (its "inputs")."""
    return xphase1.inputs_fingerprint(_cache_records(ctx),
                                      [xphase1.scene_cache_name(s, k) for s in scenes for k in kinds])


def _stale_inputs(ctx: Ctx, rec: Optional[Mapping[str, object]]) -> List[str]:
    return xphase1.stale_inputs((rec or {}).get("inputs"), _cache_records(ctx))


def _names_text(names: Sequence[str], limit: int = 4) -> str:
    more = len(names) - limit
    return ", ".join(list(names)[:limit]) + (f" and {more} more" if more > 0 else "")


# ------------------------------------------------------------------ c2x


def c2x_from_caches(ctx: Ctx) -> Tuple[dict, List["xphase1.C2XScene"], Dict[str, Dict[str, tuple]]]:
    log = ctx.log
    completions = log.get("item7_completion") or {}
    caches = _all_caches(ctx, C2X_INPUT_KINDS)
    scenes = []
    for s in ctx.d:
        cx3 = xphase1.cx3_of(ctx.logged7(s), completions.get(s))
        rec = log.get("pass_a", s)
        if (bool(rec["cx3"]), rec["cx3_reason"]) != (bool(cx3[0]), cx3[1]):
            _stop(f"{s}: the pass-A record and item 7 disagree on C-X3: stop and ask the author", "cx3_record", s)
        scenes.append(xphase1.c2x_scene_from_caches(caches[s], item7_cx3=cx3))
    stats = xphase1.c2x_statistics(scenes, c1=False)
    for v, st in stats.items():  # criterion (i) as integers equals xmask.ship_on_land (the share of rule section 3)
        share = xmask.ship_on_land([sc.masks[v] for sc in scenes], [(sc.ship_rows, sc.ship_cols) for sc in scenes])
        if share != st["ship_on_land"]:
            raise ValueError(f"criterion (i) of {v}: {st['hits']}/{st['total']} differs from xmask.ship_on_land {share}")
    decision = xphase1.c2x_decide(stats, v2_admissible=ctx.v2_admissible, c1=False)
    return decision, scenes, caches


def _quicklooks(ctx: Ctx, caches: Mapping[str, Mapping[str, tuple]]) -> Tuple[dict, Dict[str, tuple]]:
    """The quicklooks of every D scene in memory (A8): the part of the c2x record ({"files": name -> SHA-256,
    "layers", "official_unavailable", "note"}) and name -> (scene, layer, PNG bytes)."""
    files: Dict[str, str] = {}
    layers: Dict[str, List[str]] = {}
    data: Dict[str, tuple] = {}
    for s in ctx.d:
        planes = xphase1.quicklook_planes(caches[s]["landmask"], caches[s]["validity"], caches[s]["official"])
        layers[s] = list(planes)
        for layer, plane in planes.items():
            b = xphase1.png_bytes(plane)
            name = xphase1.quicklook_name(s, layer)
            files[name] = xrun.sha256_bytes(b)
            data[name] = (s, layer, b)
    unavailable = [s for s in ctx.d if "official" not in layers[s]]
    return {"files": files, "layers": layers, "official_unavailable": unavailable, "note": QUICKLOOK_NOTE}, data


def _quicklooks_pending(rec: Mapping[str, object]) -> List[str]:
    """The quicklooks of a c2x record that are missing or differ from it (empty: nothing to resume)."""
    files = (rec.get("quicklooks") or {}).get("files") if isinstance(rec.get("quicklooks"), Mapping) else None
    if not isinstance(files, Mapping) or not files:
        return ["<no quicklook in the record>"]
    reader = _reader()
    return [n for n, sha in sorted(files.items()) if not reader.exists(n) or reader.sha256(n) != sha]


def run_c2x(ctx: Ctx) -> Tuple[int, str]:
    log = ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx)
    rerun = _rerun(ctx.args)
    old = log.get("c2x")
    if old is None and rerun is not None:
        raise xrun.WriteOnceRefused("phase1.c2x: nothing to re-run (no earlier record)")
    if old is not None and rerun is None and not _quicklooks_pending(old):
        raise xrun.WriteOnceRefused("phase1.c2x is written once; a re-run needs --rerun-reason and --rerun-fix after a "
                                    "logged implementation fix (A6)")
    missing = [s for s in ctx.d if log.get("pass_a", s) is None]
    if missing:
        raise xrun.RunRefused(f"c2x needs the pass-A record of every D scene; missing: {missing}")
    logged = {s: ctx.logged7(s) for s in ctx.d}
    pending = xphase1.item7_pending(logged, log.get("item7_completion") or {})
    if pending:
        raise xrun.RunRefused(f"item 7 is not decided for D scene(s) {pending}: c2x waits (A1)")
    _label_totals_check(ctx)
    decision, scenes, caches = c2x_from_caches(ctx)
    ql, data = _quicklooks(ctx, caches)
    disk = xrun.start_guard(xrun.quicklook_root(None), sum(len(x[2]) for x in data.values()), step="c2x")
    cx3 = [s.scene_id for s in scenes if s.cx3]
    body = dict(decision, gate_report_sha256=ctx.gate_sha, d_order=ctx.d, cx3_scenes=cx3, n_cx3=len(cx3),
                s_vh={k: ctx.s_vh.get(k) for k in x_g0x.S_VH_FIELDS}, v2_admissible_source="logged s_VH record",
                criterion_i="pooled over every ship of D (primary set), C-X3 scenes included",
                criterion_ii="Cohen's kappa over the units of the scenes outside C-X3 against official land",
                inputs=_inputs(ctx, ctx.d, C2X_INPUT_KINDS), quicklooks=ql, environment=ctx.env,
                disk=_guard_numbers(disk))
    rec = _rec("c2x", body)
    if old is None or rerun is not None:
        log.write_once("c2x", rec, rerun=rerun, verdict_fields=("variant",))
        want = ql["files"]
        resumed = False
    else:  # the record was written by an interrupted run; its quicklooks are written now
        if old.get("variant") != rec["variant"]:
            _stop(f"c2x recomputed chooses {rec['variant']}, the record {old.get('variant')}: stop and ask the author",
                  "c2x_changed", previous=old.get("variant"), new=rec["variant"])
        want = dict((old.get("quicklooks") or {}).get("files") or {})
        if want != ql["files"]:
            _stop("the quicklooks recomputed from the caches differ from the c2x record: stop and ask the author",
                  "quicklook_changed", files=sorted(set(want) ^ set(ql["files"]) | {
                      n for n in set(want) & set(ql["files"]) if want[n] != ql["files"][n]}))
        resumed = True
    # masks-only quicklooks, right after the record, checked against it (A8)
    reader = _reader()
    n_written = 0
    for name, (s, layer, b) in data.items():
        p = _quicklook_path(s, layer)
        if reader.exists(name):
            if reader.sha256(name) == want[name]:
                continue
            if rerun is None:
                _stop(f"{name}: the quicklook on disk differs from the c2x record: stop and ask the author",
                      "quicklook_changed", s, files=[name])
            xrun.supersede_file(p, supersede=True, reason=rerun.reason, fix=rerun.fix, record_name=name, log=log,
                                scene=s)
        xrun.pre_write_check(xrun.quicklook_root(None), len(b), step=f"c2x quicklook {s}")
        out = xrun.atomic_write_bytes(p, b, what="quicklook", identical_ok=True)
        if out["sha256"] != want[name]:
            raise ValueError(f"{name}: the written quicklook differs from the c2x record")
        n_written += 1
    st = decision["criteria"]
    lines = [f"C2-X chose {decision['variant']} ({decision['reason']}); V2 "
             f"{'admissible' if ctx.v2_admissible else 'inadmissible'} by the logged s_VH record",
             *[f"  {v}: ship on land {st[v]['hits']}/{st[v]['total']} = {st[v]['ship_on_land']:.6f}; kappa "
               f"{st[v]['kappa']} over {st[v]['n_units']} units" for v in st],
             f"C-X3 scenes: {len(cx3)} {cx3}",
             f"{n_written} of {len(data)} quicklooks written{' (resumed run)' if resumed else ''}; "
             f"{disk['free_gib']} GiB free"]
    return EXIT_OK, log.write_summary("x_phase1 c2x", lines)


# ------------------------------------------------------------------ pass B


def _pass_b_scene(ctx: Ctx, sid: str, contours: Optional[List[np.ndarray]], chosen: str, *,
                  rerun: Optional[xrun.Rerun], disk: Mapping[str, object]) -> dict:
    log, gate = ctx.log, ctx.gate
    step = f"pass-b {sid}"
    if contours is None:
        _stop(f"{sid}: the validation shoreline archive has no member {xview3.contour_file_name(sid)}: stop and ask "
              f"the author (A2)", "shoreline_member_missing", sid)
    rec_a = log.get("pass_a", sid)
    c = load_scene_caches(ctx, sid, PASS_B_INPUT_KINDS, rec_a["caches"])
    geom_a = xphase1.geometry_from_cache(*c["geometry"])
    files, infos = _locate(ctx, sid)
    geom = xview3.scene_geometry(infos["vv"], sid, D_SPLIT)
    if geom != geom_a:
        _stop(f"{sid}: the scene geometry differs from the pass-A cache: stop and ask the author (A5)", "geometry", sid)
    oa, om = c["official"]
    cached_contours = xphase1.contours_from_cache(oa)
    if len(cached_contours) != len(contours) or not all(
            np.array_equal(np.asarray(a, np.float64).reshape(-1, 2), np.asarray(b, np.float64).reshape(-1, 2))
            for a, b in zip(cached_contours, contours)):
        _stop(f"{sid}: the contours read again differ from the pass-A cache: stop and ask the author (A5)", "contours",
              sid)
    bathy = xview3.load_bathymetry(files, infos, gate=gate)
    rec7 = _item7(geom, bathy, contours, infos, None)
    off_a = xphase1.official_from_cache(oa)
    diffs = xphase1.official_compare(off_a, rec7.official)
    if (bool(rec7.cx3), rec7.cx3_reason) != (bool(om["cx3"]), om["cx3_reason"]):
        diffs.append({"category": "official", "field": "cx3", "logged": [om["cx3"], om["cx3_reason"]],
                      "now": [rec7.cx3, rec7.cx3_reason]})
    if diffs:
        _stop(f"{sid}: official land differs between pass A and pass B ({_differences_text(diffs)}): stop and ask the "
              f"author (A5)", "official_pass_b", sid, differences=diffs)
    pb = xp1cache.pass_b_compute(geom, c, chosen, bathy, contours, infos)
    gr, cf, val = pb.groups, pb.cfar, pb.validity
    if gr.official_land is not None and (off_a is None or not np.array_equal(gr.official_land, off_a)):
        _stop(f"{sid}: the official land of scene_groups differs from the pass-A cache: stop and ask the author (A5)",
              "official_pass_b", sid)
    if (bool(gr.cx3), gr.cx3_reason) != (bool(om["cx3"]), om["cx3_reason"]):
        _stop(f"{sid}: scene_groups gives another C-X3 status than pass A: stop and ask the author (A5)",
              "official_pass_b", sid)
    built = xp1cache.pass_b_caches(geom, pb, chosen, off_a)
    comp = xphase1.item8_completion(sid, c["landmask"], chosen, val.unit_mask, cf.ak, cf.no_sea)
    gb = built["groups"][1]
    body = {"scene": sid, "d_index": ctx.d.index(sid), "gate_report_sha256": ctx.gate_sha, "variant": chosen,
            "cx3": bool(gr.cx3), "cx3_reason": gr.cx3_reason, "group_source": gr.source,
            "group_b_status": gb["group_b_status"], "f_off_status": gb["f_off_status"], "n_units": comp["n_units"],
            "n_ak_units": comp["n_ak_units"], "n_no_sea_units": comp["n_no_sea_units"],
            "inputs": _inputs(ctx, [sid], PASS_B_INPUT_KINDS), "environment": ctx.env}
    old = log.get("pass_b", sid)
    if rerun is not None:
        if old is not None:
            changed = [f for f in PASS_B_VERDICT_FIELDS if old.get(f) != xrun.jsonable(body[f])]
            if changed:
                _stop(f"{sid}: the recompute changes {changed} of the pass-B record; nothing was replaced: stop and "
                      f"ask the author", "changed_on_rerun", sid, fields=changed,
                      previous={f: old.get(f) for f in changed}, new={f: body[f] for f in changed})
        _supersede_scene(ctx, sid, PASS_B_KINDS, rerun)
    caches, pre = _write_caches(ctx, sid, built, PASS_B_KINDS, step=step, identical_ok=rerun is None)
    _write_or_match(log, ("item8_completion", sid), _rec("item8_completion", comp, gate_report_sha256=ctx.gate_sha),
                    rerun=rerun, verdict_fields=("variant",))
    rec = xrun.make_record("pass_b_scene", caches=caches, disk={"start": _guard_numbers(disk), "pre_write": pre},
                           **body)
    log.write_once(("pass_b", sid), rec, rerun=rerun if old is not None else None,
                   verdict_fields=PASS_B_VERDICT_FIELDS)
    return rec


def run_pass_b(ctx: Ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx)
    c2x = log.get("c2x")
    if not isinstance(c2x, Mapping):
        raise xrun.RunRefused("pass-b needs the c2x record: run x_phase1.py c2x first")
    if list(c2x.get("d_order") or []) != ctx.d:
        _stop("the c2x record names another D: stop and ask the author", "c2x_d_order")
    stale = _stale_inputs(ctx, c2x)
    if stale:
        raise xrun.RunRefused(f"the c2x record was computed from caches that changed since ({_names_text(stale)}): "
                              f"re-run c2x with --rerun-reason and --rerun-fix first (A6)")
    chosen = c2x["variant"]
    _, archive = _check_inputs(args, labels=False)
    scene_rerun = _scene_mode(ctx, "pass_b")
    item15_rerun = scene_rerun if scene_rerun is not None else _rerun(args)
    if scene_rerun is not None:
        if _rerun(args) is not None:
            raise xrun.RunRefused("the single-scene recompute mode re-runs item 15 under its own --reason and --fix")
        targets = [args.scene]
    else:
        stale_b = [s for s in ctx.d if log.get("pass_b", s) is not None and _stale_inputs(ctx, log.get("pass_b", s))]
        if stale_b:
            raise xrun.RunRefused(f"the pass-B record of {stale_b} was computed from caches that changed since: "
                                  f"recompute with x_phase1.py pass-b --scene ID --supersede --reason TEXT --fix REF")
        targets = [s for s in ctx.d if log.get("pass_b", s) is None]
        item15 = log.get("item15")
        if not targets and item15 is not None and item15_rerun is None and (
                _stale_inputs(ctx, item15) or item15.get("variant") != chosen):
            raise xrun.RunRefused("item 15 was computed from caches that changed since: re-run pass-b with "
                                  "--rerun-reason and --rerun-fix (A6)")
        if item15_rerun is not None and (targets or item15 is None):
            raise xrun.RunRefused("an item 15 re-run needs every pass-B record and an earlier item 15 record")
    lines: List[str] = [f"chosen variant {chosen} (c2x record)"]
    if targets:
        disk = xrun.start_guard(xrun.cache_root(None), len(targets) * PASS_B_SCENE_PLANNED, step="pass-b")
        shore_sha = _item9_check(ctx, "shoreline", archive)
        members = _members(ctx, archive, shore_sha, "pass-b")
        lines.append(f"{len(targets)} scene(s) to do; {disk['free_gib']} GiB free")
        for sid in targets:
            rec = _pass_b_scene(ctx, sid, members[sid], chosen, rerun=scene_rerun, disk=disk)
            lines.append(f"  {sid}: groups {rec['group_source']}; {rec['n_ak_units']} AK and {rec['n_no_sea_units']} "
                         f"no-sea units of {rec['n_units']}")
    done = [s for s in ctx.d if log.get("pass_b", s) is not None]
    if len(done) < len(ctx.d):
        lines.append(f"pass B done for {len(done)} of {len(ctx.d)} D scenes")
        return EXIT_OK, log.write_summary("x_phase1 pass-b", lines)
    old15 = log.get("item15")
    stale_b = [s for s in ctx.d if _stale_inputs(ctx, log.get("pass_b", s))]
    if stale_b:
        lines.append(f"item 15 waits for the single-scene recompute of the stale pass-B record(s) of {stale_b}")
    elif old15 is None or item15_rerun is not None:
        table = xphase1.d_unit_table(_all_caches(ctx), ctx.d, chosen)
        body = xphase1.item15_record(table)
        log.write_once("item15", _rec("item15", body, gate_report_sha256=ctx.gate_sha, variant=chosen,
                                      inputs=_inputs(ctx, ctx.d, SCENE_KINDS), environment=ctx.env),
                       rerun=item15_rerun if old15 is not None else None)
        lines.append(f"item 15 over {body['n_units']} units of D; C-X3 scenes {body['n_cx3']}"
                     f"{' (re-run)' if old15 is not None else ''}")
    else:
        lines.append("pass B complete; item 15 recorded before")
    return EXIT_OK, log.write_summary("x_phase1 pass-b", lines)


# ------------------------------------------------------------------ g1


def run_g1(ctx: Ctx) -> Tuple[int, str]:
    log = ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx)
    rerun = _rerun(ctx.args)
    missing = [s for s in ctx.d if log.get("pass_b", s) is None]
    if missing:
        raise xrun.RunRefused(f"g1 needs the pass-B record of every D scene; missing: {missing}")
    if log.get("g1") is not None and rerun is None:
        raise xrun.WriteOnceRefused("phase1.g1 is written once; a re-run needs --rerun-reason and --rerun-fix after a "
                                    "logged implementation fix (A6)")
    c2x = log.get("c2x")
    chosen = c2x["variant"]
    stale = {name: _stale_inputs(ctx, log.get(*key)) for name, key in
             [("c2x", ("c2x",)), ("item15", ("item15",))] + [(f"pass_b {s}", ("pass_b", s)) for s in ctx.d]}
    stale = {k: v for k, v in stale.items() if v}
    if log.get("item15") is None or stale:
        raise xrun.RunRefused(f"g1 needs current c2x, pass-B and item 15 records; "
                              f"{'item 15 is missing' if log.get('item15') is None else ''}"
                              f"{'; ' if log.get('item15') is None and stale else ''}"
                              f"{'stale: ' + _names_text(sorted(stale)) if stale else ''} (re-run them first, A6)")
    table = xphase1.d_unit_table(_all_caches(ctx), ctx.d, chosen)
    body = xphase1.g1_record(table)
    rec = _rec("g1", body, gate_report_sha256=ctx.gate_sha, variant=chosen, d_order=ctx.d,
               inputs=_inputs(ctx, ctx.d, SCENE_KINDS), environment=ctx.env)
    log.write_once("g1", rec, rerun=rerun, verdict_fields=("verdict",))
    g = body["gate"]
    lines = [f"G1 {body['verdict'].upper()}: kept {g['kept_fraction_exact']} = {g['kept_fraction']} of all units of D "
             f"(at most {body['max_kept']})",
             *[f"  {name}: t_g {v['threshold']}, SMR {v['smr']}, {v['n_scorable_ship_bearing']} scorable ship-bearing "
               f"units" for name, v in g["groups"].items()],
             "forms (i) marginal and (ii) CFAR_DB are descriptive only"]
    return EXIT_OK, log.write_summary("x_phase1 g1", lines)


# ------------------------------------------------------------------ verify


def current_modules() -> Dict[str, Optional[str]]:
    return dict(xrun.module_hashes(xrun.PRODUCERS))


#: stages of verify: "p1" (the R1 caches), "learning" (the learning caches of the rounds in
#: xphase1.LEARNING_ROUNDS: R2a once the detector chain is complete, R2a and R2b once the S-CLS chain is complete
#: too) and "all" (p1 and learning together, rounds R2a and R2b: P1-21)
VERIFY_STAGES: Tuple[str, ...] = ("p1", "learning", "all")
#: the model loader of verify --stage learning (None: ``load_model_info``); tests replace it
LEARNING_MODEL_LOADER: Optional[Callable[[Path, str], Mapping[str, object]]] = None
#: the S-CLS records of P1-20 (round R2b); all four make the S-CLS chain complete (the c11 record of P1-15 comes
#: before the detector chain and is checked as an entry of the list)
SCLS_CHAIN_KEYS: Tuple[str, ...] = ("scls_800", "scls_400", "scls_half", "scls_d2_scores")
#: event kinds that show S-CLS training under way (start and crash events of a model, epochs, B6 store records)
SCLS_EVENT_KINDS: Tuple[str, ...] = ("scls_800", "scls_400", "scls_half", "scls_epoch", xphase1.SCLS_STORE_KIND)
#: the S-CLS model loader of verify (None: ``load_scls_info``); tests replace it
SCLS_LOADER: Optional[Callable[[Path, str, str, str], Mapping[str, object]]] = None
#: the released backbone files of s4 and C11 (scripts/x_cachelist.py, rule_v3); the backbone entry of the list is
#: weights/<first> or, with C11 in force, weights/<second>. Tests replace them by the names of their synthetic
#: state dicts (the 8-hex prefix of a name is its file's own SHA-256 prefix, B17).
SCLS_BACKBONE_NAMES: Tuple[str, str] = (x_cachelist.CLS_CHECKPOINT, x_cachelist.CLS_FALLBACK_CHECKPOINT)


def load_model_info(path: Path, sha256: str) -> dict:
    """Answer C1 "models load into their architecture": the checkpoint loads through xnet.XDetector (SHA-256
    checked before and after loading, offline, on the CPU: nothing is predicted); returns its loggable facts."""
    from sarscreen import xnet  # imported here: the R1 subcommands never load Ultralytics

    xnet.offline_env()
    xnet.check_offline()
    det = xnet.XDetector(path, sha256=sha256, input_size=rule_v3.DET_IMGSZ, device="cpu")
    return det.info()


def load_scls_info(path: Path, sha256: str, what: str, arch: str) -> dict:
    """Answer C1 for S-CLS, on the CPU inside the network guard (nothing is predicted). what "backbone": the copy of
    the released state dict loads strictly into ``arch`` (xnet.load_backbone: SHA-256 first, GoogLeNet with the
    aux keys dropped) with its one-logit head; what "weights": a trained model loads strictly into the
    architecture its file names (xnet.load_scls_weights: SHA-256 first, RuntimeError on any missing or unexpected
    key). Returns the loggable facts: arch, n_outputs and, for weights, tag, size and meta."""
    from sarscreen import xnet  # imported here: only the S-CLS checks load torch

    with xnet.network_guard():
        if what == "backbone":
            m = xnet.load_backbone(path, arch, sha256=sha256)
            return {"arch": arch, "n_outputs": int(m.fc.out_features)}
        if what != "weights":
            raise ValueError(f"unknown S-CLS file kind {what!r}")
        w = xnet.load_scls_weights(path, sha256=sha256, device="cpu")
        return {"arch": w.arch, "tag": w.tag, "size": int(w.size), "n_outputs": int(w.model.fc.out_features),
                "meta": dict(w.meta)}


def _scls_state(log: xrun.Phase1Log) -> str:
    """"complete" (every record of SCLS_CHAIN_KEYS), "none" (none of them and no S-CLS training event) or
    "partial" (S-CLS under way, or a crash waiting for its resume)."""
    have = [k for k in SCLS_CHAIN_KEYS if isinstance(log.get(k), Mapping)]
    if len(have) == len(SCLS_CHAIN_KEYS):
        return "complete"
    ev = log.read().get("events") or []
    started = bool(have) or any(isinstance(e, Mapping) and e.get("kind") in SCLS_EVENT_KINDS for e in ev)
    return "partial" if started else "none"


def _learning_prereq(ctx: Ctx, *, need_scls: bool) -> Tuple[dict, bool, Tuple[str, ...]]:
    """The refusals of verify --stage learning and all (exit 2, no record, no hold), before anything is read:
    (records, c10, rounds). The detector chain is required (verify --stage learning closes P1-19 or P1-19c);
    with a failed G2 and no S-CLS record it waits for the C10 round or the g2_failed record (code round R2c, F1:
    B12 and B16); with the S-CLS chain complete the rounds are R2a and R2b; while S-CLS is under way (P1-20) the
    run is refused, and --stage all needs the whole S-CLS chain."""
    log = ctx.log
    if log.get("crops") is None:
        raise xrun.RunRefused("verify --stage learning needs the crops record: run x_crops.py first")
    c10 = log.get("c10") is not None
    keys = ("crops", "detector_prepare", "detector_dry_run", "detector_training", "g2", "c_f1")
    records = {k: log.get(k) for k in keys + ("c10", xphase1.G2_FAILED_KEY)}
    missing = [k for k in keys if not isinstance(records.get(k), Mapping)]
    if missing:
        raise xrun.RunRefused(f"verify --stage learning runs after the whole R2a chain (prepare, x_crops, dry-run, "
                              f"train, g2, cf1); missing records: {missing}")
    if c10 and ((records["detector_training"] or {}).get("phase") != "retrain"
                or not (records["g2"] or {}).get("retrain") or not (records["c_f1"] or {}).get("retrain")):
        raise xrun.RunRefused("the C10 record is in force: verify --stage learning runs after retrain, g2 and cf1 on "
                              "the retrained detector (P1-19c)")
    state = _scls_state(log)
    if xphase1.g2_failing(records["g2"]) and records[xphase1.G2_FAILED_KEY] is None and state == "none":
        raise xrun.RunRefused("G2 failed: verify --stage learning runs after the C10 round (P1-19c) with a passing "
                              "G2, or after x_detector.py report-g2-failed (B12, B16)")
    if need_scls and state != "complete":
        raise xrun.RunRefused(f"verify --stage all runs after the whole S-CLS chain (P1-20: c11, train --size 800, "
                              f"--size 400 and --half, score-d2); missing records: "
                              f"{[k for k in SCLS_CHAIN_KEYS if log.get(k) is None]}")
    if state == "partial":
        raise xrun.RunRefused("S-CLS is under way (P1-20): verify --stage learning runs after the detector chain "
                              "(round R2a) or after the whole S-CLS chain (rounds R2a and R2b)")
    if state != "complete":
        return records, c10, ("R2a",)
    records.update({k: log.get(k) for k in ("c11",) + SCLS_CHAIN_KEYS})
    return records, c10, tuple(xphase1.LEARNING_ROUNDS)


def _learning_result(ctx: Ctx, records: dict, c10: bool, rounds: Tuple[str, ...]) -> Tuple[dict, dict, str]:
    """verify --stage learning on the entries of ``rounds``: (result, record fields, summary line)."""
    log = ctx.log
    c11 = bool((records.get("c11") or {}).get("in_force"))
    g2_failed = records.get(xphase1.G2_FAILED_KEY) is not None or xphase1.g2_failing(records.get("g2"))
    names = tuple(SCLS_BACKBONE_NAMES)
    entries = []
    for e in x_cachelist.required_caches(ctx.d, xphase1.d_sets(ctx.d)["D2"], stage="all", c10=c10, c11=c11,
                                         g2_failed=g2_failed):
        if e.stage == "learning" and e.round in rounds:
            entries.append(e._replace(path=f"{x_cachelist.WEIGHTS_ROOT}/{names[int(c11)]}")
                           if e.kind == "scls_backbone" else e)
    current: Dict[str, Optional[str]] = {}
    for m in sorted({f for files in xrun.LEARNING_PRODUCERS.values() for f in files}):
        try:
            current.update(xrun.module_hashes([m]))
        except (FileNotFoundError, ValueError):
            current[m] = None
    reader = xphase1.LearningReader(crop_root=xrun.crop_root(None), weights_root=xrun.weights_root(None),
                                    detector_root=xrun.detector_cache_root(None), cache_root=xrun.cache_root(None),
                                    scls_tmp_root=xrun.scls_tmp_root(None))
    loader = LEARNING_MODEL_LOADER if LEARNING_MODEL_LOADER is not None else load_model_info
    section = log.read()
    scls = None
    if "R2b" in rounds:
        scls = {"events": list(section.get("events") or []), "r1_reader": _reader(),
                "load_scls": SCLS_LOADER if SCLS_LOADER is not None else load_scls_info}
    res = xphase1.verify_learning(entries, reader, d_order=ctx.d, records=records, load_model=loader,
                                  n_classes=1, crop_px=rule_v3.CELL_PX, current_modules=current,
                                  reasons=xrun.stale_reasons_of(section) or None, cache_records=_cache_records(ctx),
                                  architecture=xphase1.YOLO11S_ARCHITECTURE, scls=scls)
    problems = [xrun.scrub_text(p) for p in res["problems"]]
    n_files = len(res["files"])
    n_ok = sum(1 for v in res["files"].values() if v.get("ok"))
    listed = {"detector_weights": ((records.get("detector_training") or {}).get("frozen") or {}).get("sha256"),
              "dry_run": records.get("detector_dry_run") is not None,
              "training": records.get("detector_training") is not None, "g2": records.get("g2") is not None,
              "c_f1": records.get("c_f1") is not None, "c10": c10,
              "g2_failed": (records.get(xphase1.G2_FAILED_KEY) or {}).get("reason"),
              "cached_detections": ((records.get("g2") or {}).get("cache") or {}).get("sha256"),
              "validation_crops": res["validation_crops"]}
    if "scls" in res:
        listed["scls"] = res["scls"]
    fields = dict(rounds=list(rounds), ok=bool(res["ok"]), n_entries=len(entries), n_files=n_files, n_files_ok=n_ok,
                  n_problems=len(problems), problems=problems[:500], records=res["records"], listed=listed,
                  files={k: {kk: vv for kk, vv in v.items() if kk != "problems"} for k, v in res["files"].items()},
                  stale=dict(res.get("stale") or {}))
    line = (f"verify --stage learning (rounds {', '.join(rounds)}): {n_ok} of {n_files} files ok, "
            f"{res['validation_crops']['n']} validation crops, records ok{' (C10 included)' if c10 else ''}"
            + (f", G2 reported as failed ({listed['g2_failed']}, B12)" if listed["g2_failed"] else "")
            + (f", S-CLS {res['scls']['c11']['arch']} with D2 scores of {len(res['scls']['d2_scores']['scenes'])} "
               f"scenes" if "scls" in res else ""))
    return res, fields, line


def _p1_prereq(ctx: Ctx) -> dict:
    c2x = ctx.log.get("c2x")
    if not isinstance(c2x, Mapping):
        raise xrun.RunRefused("verify needs the c2x record (the chosen variant): run x_phase1.py c2x first")
    return dict(c2x)


def _p1_result(ctx: Ctx, c2x: Mapping[str, object]) -> Tuple[dict, dict, str]:
    """verify --stage p1 (the R1 caches, the inputs of the derived records, the cross and assembly checks):
    (result, record fields, summary line)."""
    log = ctx.log
    chosen = c2x["variant"]
    official = {s: {"status": (log.get("pass_a", s) or {}).get("official_status")} for s in ctx.d}
    unavailable = xphase1.official_unavailable_of(official, ctx.d)
    entries = x_cachelist.required_caches(ctx.d, xphase1.d_sets(ctx.d)["D2"], stage="p1",
                                          official_unavailable=unavailable)
    inputs = {"c2x": c2x.get("inputs"), "item15": (log.get("item15") or {}).get("inputs"),
              "g1": (log.get("g1") or {}).get("inputs"),
              **{f"pass_b.{s}": (log.get("pass_b", s) or {}).get("inputs") for s in ctx.d}}
    section = log.read()
    res = xphase1.verify_p1(entries, _reader(), d_order=ctx.d, chosen=chosen, cache_records=_cache_records(ctx),
                            quicklook_records=dict(((c2x.get("quicklooks") or {}).get("files")) or {}),
                            log_records={"c2x": c2x, "g1": log.get("g1"), "item15": log.get("item15")},
                            item8=ctx.item8, label_totals=ctx.label_totals, current_modules=current_modules(),
                            stale_reasons=xrun.stale_reasons_of(section) or None, gate_report_sha256=None,
                            record_inputs=inputs)
    problems = [xrun.scrub_text(p) for p in res["problems"]]
    asm = res["assembly"]
    n_files = len(res["files"])
    n_ok = sum(1 for v in res["files"].values() if v.get("ok"))
    fields = dict(ok=bool(res["ok"]), chosen=chosen, n_files=n_files, n_files_ok=n_ok, n_problems=len(problems),
                  problems=problems[:500], records=res["records"], inputs_ok=bool(res["inputs"]["ok"]),
                  cross_ok=bool(res["cross"]["ok"]),
                  stale={k: v["stale"] for k, v in res["files"].items() if v.get("stale")},
                  assembly={k: asm.get(k) for k in ("ok", "n_units", "screens", "screens_extra", "ship_sets",
                                                    "groupings", "rule_b", "regions")})
    line = (f"verify --stage p1: {n_ok} of {n_files} files ok, records ok, inputs ok, cross checks ok, assembly ok "
            f"({asm.get('n_units')} units of D, chosen {chosen})")
    return res, fields, line


# ------------------------------------------------------------------ S1 (13): the cache hashes of verify --stage all

#: the phase-1 roots of sarscreen.xrun and their names in the project (one folder holds all of them)
CACHE_PROJECT_ROOTS: Tuple[Tuple[str, str], ...] = (
    ("cache_root", x_cachelist.CACHE_ROOT), ("quicklook_root", x_cachelist.QUICKLOOK_ROOT),
    ("crop_root", x_cachelist.CROP_ROOT), ("detector_cache_root", x_cachelist.DETECTOR_CACHE_ROOT),
    ("weights_root", x_cachelist.WEIGHTS_ROOT))
CACHE_CHANGED = "a listed cache changed during the verification"


def _cache_project() -> Path:
    """The folder P that holds every phase-1 root as the cache list names it (P/cache/xview3,
    P/cache/xview3_quicklooks, P/cache/xview3_crops, P/cache/xview3_detector, P/weights; xrun's roots read at call
    time, string-only). Roots in different folders are a refusal: the cache_hashes names would not resolve."""
    proj = xrun.cache_root(None).parent.parent
    bad = [rel for fn, rel in CACHE_PROJECT_ROOTS if getattr(xrun, fn)(None) != proj.joinpath(*rel.split("/"))]
    if bad:
        raise xrun.RunRefused(f"the phase-1 roots do not lie in one project folder as the cache list names them "
                              f"({bad}): the S1 (13) cache check cannot resolve its names")
    return proj


def _cache_list_args(ctx: Ctx) -> dict:
    """The list arguments of the cache_hashes block (interface sheet section 4): D, D2, the scenes whose official
    cache is unavailable (as _p1_result reads them, D order), c10 (a c10 record exists), c11 and g2_failed (as
    _learning_result reads them) and the backbone file of c11."""
    log, d = ctx.log, list(ctx.d)
    official = {s: {"status": (log.get("pass_a", s) or {}).get("official_status")} for s in d}
    c11 = bool((log.get("c11") or {}).get("in_force"))
    g2_failed = log.get(xphase1.G2_FAILED_KEY) is not None or xphase1.g2_failing(log.get("g2"))
    return {"d_order": d, "d2": list(xphase1.d_sets(d)["D2"]),
            "official_unavailable": list(xphase1.official_unavailable_of(official, d)),
            "c10": log.get("c10") is not None, "c11": c11, "g2_failed": bool(g2_failed),
            "backbone": tuple(SCLS_BACKBONE_NAMES)[int(c11)]}


def _entry_path(project: Path, rel: str) -> Path:
    return xrun.guard_path(Path(project).joinpath(*rel.split("/")), "listed cache")


def _stat_key(p) -> Tuple[int, int, int]:
    st = os.lstat(p)
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino))


def _tree_stats(top: Path) -> Dict[str, Tuple[int, int, int]]:
    """(size, mtime, inode) of every file under a folder (links not followed; .DS_Store skipped, as the folder
    digest skips it), by relative name."""
    out: Dict[str, Tuple[int, int, int]] = {}
    for dirpath, dirs, files in os.walk(top):
        dirs.sort()
        for n in sorted(files):
            if n not in x_cachelist.SKIPPED_NAMES:
                q = os.path.join(dirpath, n)
                out[os.path.relpath(q, top).replace(os.sep, "/")] = _stat_key(q)
    return out


def _record_hash(section: Mapping[str, object], key: str) -> Optional[str]:
    value = section.get(key.split(".", 1)[1]) if isinstance(section, Mapping) else None
    if value is None:
        return None
    try:
        return x_cachelist.record_sha256(value)
    except (TypeError, ValueError):
        return None


def _snapshot_caches(project: Path, entries, section: Mapping[str, object]) -> dict:
    """S1 (13) writer, before the p1 and learning reads: every listed file (x_cachelist.sha256_file), the crop
    tree (x_cachelist.folder_digest) and every listed record (x_cachelist.record_sha256), each stat-ed before it
    is hashed. Returns {"block": {"files", "folders", "records"}, "stats", "problems"}; an entry that cannot be
    hashed is a problem (no block is written then). A refused path raises."""
    files: Dict[str, str] = {}
    folders: Dict[str, dict] = {}
    records: Dict[str, str] = {}
    stats: Dict[str, object] = {}
    bad: List[str] = []
    for e in entries:
        if e.form == "log_key":
            h = _record_hash(section, e.key)
            if h is None:
                bad.append(e.key)
            else:
                records[e.key] = h
            continue
        p = _entry_path(project, e.path)
        try:
            if e.form == "folder":
                st = _tree_stats(p)
                n, sha = x_cachelist.folder_digest(p)
                folders[e.path] = {"n_files": n, "sha256": sha}
            else:
                st = _stat_key(p)
                files[e.path] = x_cachelist.sha256_file(p)
        except (OSError, ValueError):
            bad.append(e.path)
            continue
        stats[e.path] = st
    problems = [f"{len(bad)} listed cache(s) could not be hashed before the verification (first: {bad[0]})"] \
        if bad else []
    return {"block": {"files": files, "folders": folders, "records": records}, "stats": stats, "problems": problems}


def _cache_changes(project: Path, entries, section: Mapping[str, object], snap: Mapping[str, object]) -> List[str]:
    """S1 (13) writer, after the reads: the files and the crop tree stat-ed again (size, mtime, inode) and the
    records hashed again; any change gives the one problem "a listed cache changed during the verification"."""
    changed: List[str] = []
    stats, records = snap["stats"], snap["block"]["records"]
    for e in entries:
        if e.form == "log_key":
            if e.key in records and _record_hash(section, e.key) != records[e.key]:
                changed.append(e.key)
            continue
        if e.path not in stats:
            continue
        p = _entry_path(project, e.path)
        try:
            now = _tree_stats(p) if e.form == "folder" else _stat_key(p)
        except (OSError, ValueError):
            now = None
        before = stats[e.path]
        if now == before:
            continue
        if e.form == "folder" and isinstance(now, dict):
            diff = sorted(set(now) ^ set(before) | {k for k in set(now) & set(before) if now[k] != before[k]})
            changed.append(f"{e.path}/{diff[0]}")
        else:
            changed.append(e.path)
    if not changed:
        return []
    return [f"{CACHE_CHANGED} ({len(changed)} name(s), first: {changed[0]})"]


#: the links of the final chain (EXIT-0): the verification record of stage all, a read_only record after it and an
#: exit_report record after that
FINAL_CHAIN: Tuple[str, ...] = ("verification", "read_only", "exit_report")
_CHANGED_FRAGMENTS = ("differ from the verification record", "missing or not regular files")
_WRITABLE_FRAGMENT = "still writable although the caches are read-only"
GATE_MISMATCH = ("the verification record names another gate report than this run (a new gate report needs "
                 "x_phase1.py verify --stage all again)")


def _last_index(ev: Sequence[object], kind: str, after: int) -> Optional[int]:
    for i in range(len(ev) - 1, after, -1):
        if isinstance(ev[i], Mapping) and ev[i].get("kind") == kind:
            return i
    return None


def _final_chain(ctx: Ctx, need: Sequence[str] = FINAL_CHAIN) -> dict:
    """The final chain of P1-24 to P1-26 (EXIT-0), built only on x_cachelist.latest_verification and
    x_cachelist.verification_problems (the one S1 (13) cache check, with the folder digest) plus: the verification
    record names this run's gate report; with "read_only" in ``need`` a read_only record after it; with
    "exit_report" a later exit_report record. Links by event index, never by time. Returns {"verification",
    "verification_record", "read_only", "exit_report" (indices or None), "refusals" (the record is not complete,
    another gate report, a missing link), "changed" (a listed cache differs or is missing: a stop for the callers,
    R1), "writable" (a listed file with a write bit after the seal)}."""
    section = ctx.log.read()
    out = {"verification": None, "verification_record": None, "read_only": None, "exit_report": None,
           "refusals": [], "changed": [], "writable": []}
    for x in x_cachelist.verification_problems(section, _cache_project(), ctx.d,
                                               backbone_names=tuple(SCLS_BACKBONE_NAMES)):
        group = ("changed" if any(f in x for f in _CHANGED_FRAGMENTS) else
                 "writable" if _WRITABLE_FRAGMENT in x else "refusals")
        out[group].append(x)
    found = x_cachelist.latest_verification(section)
    if found is None:
        return out
    vi, rec = found
    out["verification"], out["verification_record"] = vi, rec
    if rec.get("gate_report_sha256") != ctx.gate_sha:
        out["refusals"].append(GATE_MISMATCH)
    ev = section.get("events") if isinstance(section.get("events"), list) else []
    ri = _last_index(ev, "read_only", vi)
    ei = _last_index(ev, "exit_report", ri) if ri is not None else None
    out["read_only"], out["exit_report"] = ri, ei
    if "read_only" in need and ri is None:
        out["refusals"].append(f"no read_only record after the verification record of stage all (phase1 event {vi}): "
                               f"run x_phase1.py read-only")
    if "exit_report" in need and ri is not None and ei is None:
        out["refusals"].append(f"no exit_report record after the read_only record (phase1 event {ri}): run "
                               f"x_phase1.py exit-report")
    return out


def run_verify(ctx: Ctx) -> Tuple[int, str]:
    """verify --stage p1, learning or all (P1-13, P1-19, P1-21): every refusal (exit 2, no record, no hold) comes
    before anything is read; then one verification record (an event, stage "all" with the parts "p1" and
    "learning") before the summary; a problem is the stop verification_failed."""
    log, stage = ctx.log, ctx.args.stage
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx, sealed_ok=True)
    c2x = _p1_prereq(ctx) if stage in ("p1", "all") else None
    lrn = _learning_prereq(ctx, need_scls=stage == "all") if stage in ("learning", "all") else None
    snap = None
    if stage == "all":  # S1 (13) writer: the listed caches hashed before the p1 and learning reads
        project = _cache_project()
        list_args = _cache_list_args(ctx)
        entries = x_cachelist.list_entries(list_args, backbone_names=tuple(SCLS_BACKBONE_NAMES))
        snap = _snapshot_caches(project, entries, log.read())
    parts: Dict[str, Tuple[dict, dict, str]] = {}
    if c2x is not None:
        parts["p1"] = _p1_result(ctx, c2x)
    if lrn is not None:
        parts["learning"] = _learning_result(ctx, *lrn)
    if stage == "all":
        extra = list(snap["problems"]) + _cache_changes(project, entries, log.read(), snap)
        problems = extra + [f"{k}: {x}" for k, part in parts.items() for x in part[1]["problems"]]
        fields = dict(ok=all(part[1]["ok"] for part in parts.values()) and not extra,
                      n_files=sum(part[1]["n_files"] for part in parts.values()),
                      n_files_ok=sum(part[1]["n_files_ok"] for part in parts.values()),
                      n_problems=sum(part[1]["n_problems"] for part in parts.values()) + len(extra),
                      problems=problems[:500],
                      parts={k: {kk: vv for kk, vv in part[1].items() if kk != "problems"}
                             for k, part in parts.items()})
        if fields["ok"]:
            fields["cache_hashes"] = {"list_id": x_cachelist.LIST_ID, "args": list_args, **snap["block"]}
    else:
        fields = parts[stage][1]
    log.append_event(xrun.make_record("verification", stage=stage, gate_report_sha256=ctx.gate_sha, **fields,
                                      environment=ctx.env))
    if not fields["ok"]:
        raise xrun.RunStop(f"verify --stage {stage} found {fields['n_problems']} problem(s), first: "
                           f"{fields['problems'][0]}",
                           record_fields={"reason": "verification_failed", "n_problems": fields["n_problems"]})
    return EXIT_OK, log.write_summary("x_phase1 verify", [part[2] for part in parts.values()])


# ------------------------------------------------------------------ the author's records: release and stale-reason


def run_release(ctx: Ctx) -> Tuple[int, str]:
    """One release record per named stop record (the author's logged decision, P1-03 "no open hold")."""
    args, log = ctx.args, ctx.log
    rr = _rerun_of(args.reason, args.fix, "a release")
    idx = list(args.stop_index or [])
    if not idx or len(set(idx)) != len(idx):
        raise xrun.RunRefused("release names each stop record once with --stop-index N (its index in the phase1 "
                              "events)")
    open_idx = {h["index"] for h in log.open_holds()}
    bad = [i for i in idx if i not in open_idx]
    if bad:
        raise xrun.RunRefused(f"phase1 event(s) {bad} are not open driver holds; open: {sorted(open_idx)}")
    lines = []
    for i in idx:
        rec = log.release(i, reason=rr.reason, fix=rr.fix, gate_report_sha256=ctx.gate_sha, environment=ctx.env)
        lines.append(f"released event {i} ({rec['stop'].get('reason')}"
                     f"{', ' + rec['stop']['scene'] if rec['stop'].get('scene') else ''})")
    left = log.open_holds()
    lines.append(f"{len(left)} open driver hold(s) left" + (f": {_holds_text(left)}" if left else ""))
    return EXIT_OK, log.write_summary("x_phase1 release", lines)


def _record_hashes(ctx_records: Mapping[str, Mapping[str, object]], module: str) -> List[Tuple[str, str]]:
    out = []
    for r in ctx_records.values():
        prov = r.get("provenance") if isinstance(r.get("provenance"), Mapping) else {}
        h = (prov.get("modules") or {}).get(module) if isinstance(prov.get("modules"), Mapping) else None
        if isinstance(h, str):
            out.append((str(prov.get("kind")), h))
    return out


def _learning_record_hashes(log, module: str) -> List[Tuple[str, str]]:
    """(kind, recorded hash of ``module``) of the A7 provenance of the learning records (crops, training, g2 and,
    from round R2b, the three S-CLS models and the D2 scores) and of the store record of a temporary core file
    still in place (xphase1.core_file_event)."""
    out = []
    sources = []
    for key, path, kind in xphase1.LEARNING_PROVENANCE:
        cur = log.get(key)
        for k in path:
            cur = cur.get(k) if isinstance(cur, Mapping) else None
        sources.append((cur, kind))
    store = xphase1.core_file_event(log.read().get("events"))
    if store is not None:
        sources.append((store.get("provenance"), xphase1.SCLS_STORE_KIND))
    for cur, kind in sources:
        mods = cur.get("modules") if isinstance(cur, Mapping) else None
        h = mods.get(module) if isinstance(mods, Mapping) else None
        if isinstance(h, str) and cur.get("kind") == kind:
            out.append((kind, h))
    return out


def run_stale_reason(ctx: Ctx) -> Tuple[int, str]:
    """A7's logged reason for a changed producing module: entries from each hash the R1 caches (and the learning
    caches: crop store, detector weights, cached G2 detections of round R2a; the store record of a core file in
    place, the S-CLS models and the D2 scores of round R2b) of the named kinds record (or reach through earlier
    entries) to the module's current hash, written once each (an append-only stale_reason
    event). Refused when no cache of those kinds is stale for the module. Without --kinds: the eight R1 kinds for
    an R1 producer, plus each learning kind the module produces whose record exists."""
    args, log = ctx.args, ctx.log
    rr = _rerun_of(args.reason, args.fix, "a stale reason")
    module = args.module
    learning = [k for k, files in xrun.LEARNING_PRODUCERS.items() if module in files]
    if module not in xrun.PRODUCERS and not learning:
        raise xrun.RunRefused(f"{module!r} is not a producing module of the R1 caches (xrun.PRODUCERS) or of the "
                              f"learning caches (xrun.LEARNING_PRODUCERS)")
    allowed = (list(SCENE_KINDS) if module in xrun.PRODUCERS else []) + learning
    if args.kinds:
        kinds = list(args.kinds)
    else:
        present = {k for k, _h in _learning_record_hashes(log, module)}
        kinds = (list(SCENE_KINDS) if module in xrun.PRODUCERS else []) + [k for k in learning if k in present]
    if not kinds or len(set(kinds)) != len(kinds) or not set(kinds) <= set(allowed):
        raise xrun.RunRefused(f"--kinds must name distinct cache kinds that {module} produces: {allowed}")
    try:
        now = xrun.module_hashes([module])[module]
    except FileNotFoundError:
        raise xrun.RunRefused(f"{module} does not exist: a deleted producing module cannot be accepted") from None
    d = (log.get("d_sets") or {}).get("D") or []
    ctx.d = list(d)
    if not ctx.d:
        raise xrun.RunRefused("no D-sets record: run x_phase1.py check first")
    olds = xphase1.stale_reason_olds(_record_hashes(_cache_records(ctx), module) + _learning_record_hashes(log, module),
                                     now, xrun.stale_reasons_of(log.read()).get(module, []), kinds)
    if not olds:
        raise xrun.RunRefused(f"no cache of the kinds {kinds} is stale for {module}: nothing to log")
    entries = [{"old_sha256": o, "new_sha256": now, "reason": rr.reason, "fix": rr.fix, "kinds": kinds,
                "gate_report_sha256": ctx.gate_sha} for o in olds]
    log.append_event(xrun.make_record("stale_reason", module=module, entries=entries, environment=ctx.env))
    lines = [f"{module}: {len(entries)} stale reason(s) logged for the kinds {kinds}: "
             + ", ".join(f"{o[:12]}... -> {now[:12]}..." for o in olds)]
    return EXIT_OK, log.write_summary("x_phase1 stale-reason", lines)


# ------------------------------------------------------------------ code round R3: the exit tools (P1-22 to P1-26)

#: test hooks of the exit tools (the command line cannot change them): the rename of remove-d, the volume of a
#: path (remove-d moves only within one volume) and the gate facts of exit-report item 2 (None: the read gate)
RENAME: Callable[[Path, Path], None] = os.rename


def _device_of(path) -> int:
    return int(os.lstat(path).st_dev)


DEVICE_OF: Callable[[Path], int] = _device_of
EXIT_GATE_FACTS: Optional[Callable[[Ctx], Mapping[str, object]]] = None
EXIT_REPORT_PREFIX = "x_phase1_exit_report_"
REMOVED_D_PREFIX = "x_phase1_removed_d_"
CORE_FILE_REL = f"{xrun.SCLS_TMP_ROOT_REL}/{xphase1.SCLS_CORE_FILE}"
REMOVE_D_NOTE = ("the folders are in the Trash: their space returns only when the author empties the Trash "
                 "(exit item 20); Finder's Put Back does not know them")


def _stamp() -> Tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.strftime("%Y%m%dT%H%M%SZ")


def _events_of(section: Mapping[str, object]) -> list:
    ev = section.get("events") if isinstance(section, Mapping) else None
    return ev if isinstance(ev, list) else []


def _disk_now() -> dict:
    return {"free_bytes": xrun.free_bytes(xrun.cache_root(None))}


def _sealed_folders(d: Sequence[str]) -> List[str]:
    """The folders that hold only phase-1 caches (author decision 4): the scene folders of D under cache/xview3
    and the quicklook folder (the crop tree is sealed as a whole, folder by folder)."""
    return [f"{x_cachelist.CACHE_ROOT}/{s}" for s in d] + [x_cachelist.QUICKLOOK_ROOT]


def _crop_tree(project: Path) -> Tuple[List[str], List[str], List[str]]:
    """(files, folders, tolerated) of the crop tree by project-relative name: every regular file and folder (the
    top folder included), .DS_Store tolerated apart; a link or another entry is a refusal."""
    top = _entry_path(project, x_cachelist.CROP_ROOT)
    if not stat.S_ISDIR(os.lstat(top).st_mode):
        raise xrun.RunRefused(f"{x_cachelist.CROP_ROOT} is not a real folder (a link or a file): nothing is sealed")
    files, folders, tolerated = [], [x_cachelist.CROP_ROOT], []
    for dirpath, dirs, names in os.walk(top):
        dirs.sort()
        rel_dir = os.path.relpath(dirpath, project).replace(os.sep, "/")
        for n in sorted(dirs + names):
            rel = f"{rel_dir}/{n}"
            mode = os.lstat(os.path.join(dirpath, n)).st_mode
            if stat.S_ISDIR(mode):
                folders.append(rel)
            elif stat.S_ISREG(mode):
                (tolerated if n in x_cachelist.SKIPPED_NAMES else files).append(rel)
            else:
                raise xrun.RunRefused(f"{rel} in the crop tree is a link or another entry: nothing is sealed")
    return files, folders, tolerated


def _seal_plan(project: Path, d: Sequence[str], listed: Sequence[str]) -> dict:
    """What read-only seals, checked before any change: the listed files, the crop tree, the scene and quicklook
    folders (each a real folder whose every entry is a listed file; .DS_Store is tolerated with its mode kept)."""
    listed_set = set(listed)
    problems, tolerated = [], []
    folders = _sealed_folders(d)
    for rel in folders:
        p = _entry_path(project, rel)
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            problems.append(f"{rel} is missing")
            continue
        if not stat.S_ISDIR(st.st_mode):
            problems.append(f"{rel} is not a real folder (a link or a file)")
            continue
        with os.scandir(p) as it:
            for entry in sorted(it, key=lambda x: x.name):
                name = f"{rel}/{entry.name}"
                if name in listed_set:
                    continue
                if entry.name in x_cachelist.SKIPPED_NAMES and entry.is_file(follow_symlinks=False):
                    tolerated.append(name)
                else:
                    problems.append(f"{name} is not a listed cache")
    crop_files, crop_folders, crop_tol = _crop_tree(project)
    if problems:
        raise xrun.RunRefused(f"read-only seals only listed caches; {len(problems)} problem(s): "
                              + "; ".join(problems[:4]) + ": nothing is sealed")
    crop_files = [r for r in crop_files if r not in listed_set]  # the listed crop-store files are sealed as files
    return {"files": list(listed), "crop_files": crop_files, "crop_folders": crop_folders,
            "folders": folders, "tolerated": sorted(tolerated + crop_tol)}


def _all_producers() -> List[str]:
    return sorted(set(xrun.PRODUCERS) | {f for files in xrun.LEARNING_PRODUCERS.values() for f in files})


def run_read_only(ctx: Ctx) -> Tuple[int, str]:
    """P1-24 (author decision 4 of 10 Dec 2026): the seal of the phase-1 caches after a complete verification of
    stage all on this gate report. Stops before refusals (R1): a listed cache that differs from the verification
    record or is missing is the stop cache_changed_after_verification; a failed mode change the stop
    read_only_failed (done and left counted, nothing restored). One read_only record before the summary."""
    log = ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx, sealed_ok=True)
    chain = _final_chain(ctx, need=("verification",))
    if chain["changed"]:
        _stop(f"read-only: {chain['changed'][0]}: stop and ask the author (S1 (13))",
              "cache_changed_after_verification", problems=chain["changed"])
    if chain["refusals"]:
        raise xrun.RunRefused("read-only needs a complete verification record of stage all on this run's gate report "
                              "(x_phase1.py verify --stage all): " + "; ".join(chain["refusals"][:3]))
    vi, rec = chain["verification"], chain["verification_record"]
    project = _cache_project()
    block = rec["cache_hashes"]
    entries = x_cachelist.list_entries(block["args"], backbone_names=tuple(SCLS_BACKBONE_NAMES))
    listed = [e.path for e in entries if e.form == "file"]
    plan = _seal_plan(project, ctx.d, listed)
    folders = sorted(plan["crop_folders"] + plan["folders"], key=lambda r: (-r.count("/"), r))
    order = [(r, "cache") for r in plan["files"]] + [(r, "crop") for r in plan["crop_files"]] + \
        [(r, "folder") for r in folders]
    out: Dict[str, dict] = {}
    already = 0
    for k, (rel, what) in enumerate(order):
        try:
            res = xrun.make_read_only(_entry_path(project, rel), what=what)
        except (OSError, ValueError) as e:
            _stop(f"read-only: {rel} could not be sealed ({type(e).__name__}); {k} done, {len(order) - k} left; "
                  f"nothing is restored: stop and ask the author", "read_only_failed", name=rel, n_done=k,
                  n_left=len(order) - k)
        already += 0 if res["changed"] else 1
        out[rel] = res
    files = {r: {"sha256": block["files"].get(r), "mode_before": out[r]["mode_before"],
                 "mode_after": out[r]["mode_after"]} for r in plan["files"]}
    crop_digest = (block.get("folders") or {}).get(x_cachelist.CROP_ROOT) or {}
    crops = {"folder": x_cachelist.CROP_ROOT, "n_files": len(plan["crop_files"]),
             "n_folders": len(plan["crop_folders"]), "sha256": crop_digest.get("sha256"),
             "n_changed": sum(1 for r in plan["crop_files"] + plan["crop_folders"] if out[r]["changed"])}
    tolerated = [{"name": r, "mode": f"{stat.S_IMODE(os.lstat(_entry_path(project, r)).st_mode):04o}"}
                 for r in plan["tolerated"]]
    log.append_event(xrun.make_record(
        "read_only", tool=TOOL, verification={"index": vi, "utc": rec.get("utc"),
                                              "gate_report_sha256": rec.get("gate_report_sha256")},
        files=files, crops=crops, tolerated=tolerated,
        folders={r: {k: out[r][k] for k in ("mode_before", "mode_after")} for r in plan["folders"]},
        already_read_only=already, producer_hashes=dict(xrun.module_hashes(_all_producers())),
        disk=_disk_now(), environment=ctx.env, gate_report_sha256=ctx.gate_sha))
    lines = [f"read-only after the verification record at phase1 event {vi}: {len(files)} listed files, "
             f"{crops['n_files']} crop files and {len(folders)} folders sealed ({already} already read-only); "
             f"{len(tolerated)} .DS_Store kept",
             "cache/xview3, cache/xview3_detector, weights/ and the log stay writable; every cache writer now refuses"]
    return EXIT_OK, log.write_summary("x_phase1 read-only", lines)


# -- exit-report


def _confirmations(values: Optional[Sequence[str]]) -> Dict[int, str]:
    """--confirmed ITEM=UTC (ITEM one of xexit.CONFIRMABLE, UTC the time of the author's answer, not after now)."""
    out: Dict[int, str] = {}
    now = xexit.utc_now()
    for v in values or []:
        item, sep, utc = str(v).partition("=")
        if not sep or not item.isdigit() or int(item) not in xexit.CONFIRMABLE:
            raise xrun.RunRefused(f"--confirmed takes ITEM=UTC with ITEM one of {list(xexit.CONFIRMABLE)}")
        try:
            xexit.parse_utc(utc)
        except ValueError as e:
            raise xrun.RunRefused(f"--confirmed {item}: {e}") from None
        if utc > now:
            raise xrun.RunRefused(f"--confirmed {item}: {utc} lies in the future")
        if int(item) in out:
            raise xrun.RunRefused(f"--confirmed names item {item} twice")
        out[int(item)] = utc
    return out


def _check_confirmation_20(new: Mapping[int, str], remove_d) -> None:
    """Exit item 20: its confirmation (the Trash emptied, no local snapshot, the T dry run) must not be earlier
    than the remove_d record, so --confirmed 20 is refused (no file, no record) without that record or when it
    is earlier than its utc. xexit keeps the same check for confirmations carried forward."""
    if 20 not in new:
        return
    rd_utc = remove_d.get("utc") if isinstance(remove_d, Mapping) else None
    if not isinstance(rd_utc, str):
        raise xrun.RunRefused("--confirmed 20: item 20 is confirmed after the removal of D (no remove_d record yet: "
                              "run x_phase1.py remove-d first)")
    if new[20] < rd_utc:
        raise xrun.RunRefused(f"--confirmed 20: {new[20]} is earlier than the removal of D ({rd_utc})")


def _frozen_files(ctx: Ctx) -> Dict[str, bool]:
    """Exit item 1: each file listed in ANALYSIS_RULE_v4.sha256 and ANALYSIS_RULE_v3.sha256 (verified in the
    preflight), plus both hash files themselves -> True if it has a write bit. xroot.verify_freeze names each hash
    file under "hash_file", apart from the files it lists under "files"."""
    names = set()
    for rec in (ctx.freeze, (ctx.freeze or {}).get("v3_record") or {}):
        names |= set((rec.get("files") or {}) if isinstance(rec.get("files"), Mapping) else ())
        if isinstance(rec.get("hash_file"), str):
            names.add(rec["hash_file"])
    return {n: bool(os.lstat(xrun.guard_path(ctx.project / n, "frozen file")).st_mode & xrun.WRITE_BITS)
            for n in sorted(names)}


def _testcases(project: Path) -> Tuple[Tuple[str, str, bool], ...]:
    """(file, qualified test name, passed) of every test case of the gate report (exit item 18)."""
    p = xrun.guard_path(project / GATE_REPORT_REL, "gate report")
    if not p.is_file():
        return ()
    known = set(xroot.REQUIRED_TEST_FILES)
    out = []
    for case in ET.parse(p).getroot().iter("testcase"):
        f, name = xroot._testcase_key(case, known)
        out.append((str(f), name, bool(xroot._passed(case))))
    return tuple(out)


def _sealed_writable(project: Path, ro: Mapping[str, object]) -> List[str]:
    """Sealed folders of a read_only record and entries of the crop tree that have a write bit now."""
    names = list((ro.get("folders") or {}) if isinstance(ro.get("folders"), Mapping) else ())
    try:
        files, folders, _tol = _crop_tree(project)
    except (OSError, xrun.RunRefused):
        return [f"{x_cachelist.CROP_ROOT} (not a real folder, or a link or another entry in it)"]
    out = []
    for rel in names + files + folders:
        try:
            if not xrun.is_read_only(_entry_path(project, rel)):
                out.append(rel)
        except OSError:
            out.append(rel)
    return out


def _phase_two(ctx: Ctx) -> Tuple[str, ...]:
    """The downloader's phase-2 start check (exit item 20; code round R3 changes its signature to take the
    project of the cache list, interface sheet section 5), with the backbone names of the writer
    (SCLS_BACKBONE_NAMES), so the reader re-derives the list the writer hashed."""
    manifest, manifest_sha, _ = x_draw.read_frozen_manifest(ctx.project, ctx.rule_check)
    draw, draw_sha = _read_draw(ctx.project)
    expected = x_download.checked_draw(manifest, manifest_sha, draw, ctx.rule_check, draw_sha)
    mrecs = {r["scene_id"]: r for r in manifest.get("scenes", [])}
    return tuple(x_download._phase_two_problems(ctx.gate.root, expected, mrecs, project=_cache_project(),
                                                backbone_names=tuple(SCLS_BACKBONE_NAMES)))


def _exit_inputs(ctx: Ctx, section: Mapping[str, object], chain: Mapping[str, object],
                 conf: Mapping[int, str]) -> xexit.ExitInputs:
    project = _cache_project()
    ev = _events_of(section)
    ri = chain.get("read_only")
    ro = ev[ri] if isinstance(ri, int) else {}
    dev = xrun.guard_path(ctx.project / "DEVIATIONS.md", "DEVIATIONS.md")
    text = dev.read_text(encoding="utf-8") if dev.is_file() else ""
    public = x_holds.read_g0x_log(x_holds.default_log(x_holds.PUBLIC)).get(x_holds.LOG_KEY) or {}
    gate = dict(EXIT_GATE_FACTS(ctx)) if EXIT_GATE_FACTS is not None else {
        "real": bool(ctx.gate.real), "tests": ctx.gate.record.get("tests"),
        "junit_sha256": ctx.gate.record.get("junit_sha256")}
    removed = isinstance(section.get("remove_d"), Mapping)
    present: Tuple[str, ...] = ()
    free = None
    p2 = None
    if removed:
        val = Path(ctx.gate.root) / D_SPLIT
        present = tuple(s for s in ctx.d if os.path.lexists(ctx.gate.check(val / s)))
        free = xrun.free_bytes(xrun.cache_root(None))
        p2 = _phase_two(ctx)
    return xexit.ExitInputs(
        d=tuple(ctx.d), section=section, g0x=ctx.g0x, public_g0x=public if isinstance(public, Mapping) else {},
        freeze_ok=bool(ctx.freeze.get("ok", True)), frozen_files=_frozen_files(ctx), gate=gate,
        deviations=xexit.deviations_entries(text), chain=chain,
        sealed_writable=tuple(_sealed_writable(project, ro)) if ro else (), testcases=_testcases(ctx.project),
        required_files=tuple(xroot.REQUIRED_TEST_FILES), d_folders_present=present, free_bytes=free,
        phase_two_problems=p2, confirmations=dict(conf),
        core_file_in_place=xphase1.core_file_event(ev) is not None,
        open_holds=tuple(xrun.open_holds_of(section)),
        stop_consequences=tuple(xg0x.STOP_CONSEQUENCES), expected_env=ctx.env,
        software=dict(rule_v3.SOFTWARE), version_matches=xrun._version_matches,
        floor_bytes=rule_v3.MIN_FREE_GIB * xrun.GiB, phase_two_free_bytes=_phase_two_free_bytes())


def _phase_two_free_bytes() -> int:
    """The S1 (3) threshold of exit item 20: the downloader's PHASE2_START_FREE_BYTES (S1 (3), code round R3);
    START_FREE_BYTES (the same 78 GiB) only where that name is absent."""
    return int(getattr(x_download, "PHASE2_START_FREE_BYTES", x_download.START_FREE_BYTES))


def _report_folder() -> Path:
    log_path = x_holds.default_log(x_holds.VALIDATION)
    return x_holds.guard_log(xrun.guard_path(log_path.parent, "exit report folder"), "exit report folder")


def run_exit_report(ctx: Ctx) -> Tuple[int, str]:
    """P1-22 and P1-26 (author decision 6): the exit checklist from the logs (sarscreen.xexit), one report file
    written once and one exit_report record with its SHA-256. Hold-free for driver holds (item 4 is then not met,
    from xrun.open_holds_of); a held G0-X scene is the stop of _d_state before any report (so item 4's G0-X part
    holds whenever a report is written). Refusals (no file, no record) for a bad --confirmed value, item 20 before
    the remove_d record or earlier than it included. Exit 0 whenever the report is written. Never changes a mode,
    moves or deletes anything."""
    log = ctx.log
    _d_state(ctx)
    _require_check(ctx, sealed_ok=True)
    new = _confirmations(ctx.args.confirmed)
    section = log.read()
    _check_confirmation_20(new, section.get("remove_d"))
    ev = _events_of(section)
    last = next((e for e in reversed(ev) if isinstance(e, Mapping) and e.get("kind") == "exit_report"), None)
    conf = {int(k): v for k, v in ((last or {}).get("confirmations") or {}).items()}
    conf.update(new)
    chain = _final_chain(ctx, need=("verification",))
    results = xexit.evaluate(_exit_inputs(ctx, section, chain, conf))
    counts = xexit.counts(results)
    utc, stamp = _stamp()
    vi, ri = chain["verification"], chain["read_only"]
    header = {"written (UTC)": utc, "gate report SHA-256": ctx.gate_sha, "D": f"{len(ctx.d)} scenes",
              "verification": "none" if vi is None else f"phase1 event {vi}",
              "read_only": "none" if ri is None else f"phase1 event {ri}",
              "confirmations": ", ".join(f"{k}={v}" for k, v in sorted(conf.items())) or "none"}
    data = xexit.render(results, header).encode("ascii")
    folder = _report_folder()
    name = f"{EXIT_REPORT_PREFIX}{stamp}.md"
    for i in range(1, 100):
        if not os.path.lexists(folder / name):
            break
        name = f"{EXIT_REPORT_PREFIX}{stamp}_{i}.md"
    wrote = xrun.atomic_write_bytes(folder / name, data, what="exit report")
    vrec = chain["verification_record"] or {}
    log.append_event(xrun.make_record(
        "exit_report", tool=TOOL, items=[r.as_record() for r in results], n_met=counts["met"],
        n_not_met=counts["not_met"], n_pending=counts["pending"], n_needs_confirmation=counts["needs_confirmation"],
        confirmations={str(k): v for k, v in sorted(conf.items())}, report_file=name, report_sha256=wrote["sha256"],
        disk=_disk_now(), chain={"verification": None if vi is None else {"index": vi, "utc": vrec.get("utc")},
                                 "read_only": None if ri is None else {"index": ri}},
        gate_report_sha256=ctx.gate_sha, environment=ctx.env))
    lines = [f"exit report {name}: met {counts['met']}, not met {counts['not_met']}, needs confirmation "
             f"{counts['needs_confirmation']}, pending {counts['pending']}"]
    lines += [f"  item {r.item}: {r.status}" for r in results if r.status != "met"]
    return EXIT_OK, log.write_summary("x_phase1 exit-report", lines)


# -- remove-d


def _approved_utc(value) -> str:
    """--approved UTC: the time of the author's approval of the exit report (YYYY-MM-DDTHH:MM:SSZ, not after
    now); missing or malformed is a refusal."""
    if value is None or value == "":
        raise xrun.RunRefused("remove-d needs --approved UTC, the time of the author's approval of the exit report "
                              "(YYYY-MM-DDTHH:MM:SSZ)")
    try:
        xexit.parse_utc(value)
    except ValueError as e:
        raise xrun.RunRefused(f"--approved: {e}") from None
    if value > xexit.utc_now():
        raise xrun.RunRefused(f"--approved {value} lies in the future")
    return value


def _existing(p: Path) -> Path:
    p = Path(p)
    while not os.path.lexists(p) and p.parent != p:
        p = p.parent
    return p


def _remove_d_plan(gate: xroot.Gate, root: Path, order: Sequence[str], d: Sequence[str], trash: Path,
                   moved: Mapping[str, object]) -> List[Tuple[int, str, Path]]:
    """The checks of every D folder before the first move (author decision 5): <root>/validation a real folder
    with write access; each D folder a real folder with write access on the Trash's volume (an absent folder
    counts as moved only when a remove_d_move record names it); no folder of the validation order outside D.
    Returns (D index, scene, path) of the folders to move, in D order; any problem is a refusal (nothing moved)."""
    val = gate.check(Path(root) / D_SPLIT)
    try:
        vst = os.lstat(val)
    except FileNotFoundError:
        vst = None
    if vst is not None and not stat.S_ISDIR(vst.st_mode):
        raise xrun.RunRefused(f"{D_SPLIT}/ under the data root is not a real folder (a link or a file): nothing is "
                              f"moved")
    problems: List[str] = []
    if vst is not None and not os.access(val, os.W_OK):
        problems.append(f"{D_SPLIT}/ has no write access")
    tdev = DEVICE_OF(_existing(trash))
    todo: List[Tuple[int, str, Path]] = []
    for i, s in enumerate(d):
        p = gate.check(val / s)
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            if s not in moved:
                problems.append(f"{s}: absent and no remove_d_move record names it")
            continue
        if not stat.S_ISDIR(st.st_mode):
            problems.append(f"{s}: not a real folder (a link or a file)")
        elif not os.access(p, os.W_OK):
            problems.append(f"{s}: no write access")
        elif DEVICE_OF(p) != tdev:
            problems.append(f"{s}: on another volume than the Trash (a rename cannot move it)")
        else:
            todo.append((i, s, p))
    dset = set(d)
    others = [s for s in order if s not in dset and os.path.lexists(gate.check(val / s))]
    if others:
        problems.append(f"{len(others)} folder(s) of the validation order outside D are present (first: {others[0]})")
    if problems:
        raise xrun.RunRefused(f"remove-d checks every D folder before the first move; {len(problems)} problem(s): "
                              + "; ".join(problems[:4]) + ": nothing is moved")
    return todo


def _remove_d_moves(log, todo: Sequence[Tuple[int, str, Path]], trash: Path, *, gate_sha: str,
                    env: Mapping[str, object]) -> List[dict]:
    """The moves in D order with RENAME (os.rename) into the Trash, each followed by its remove_d_move record. A
    failed rename is the stop remove_d_move_failed (nothing moved back); a record that cannot be written moves its
    folder back and is the stop remove_d_record_failed. Never deletes, copies or changes a mode. ``trash`` goes
    through xrun.guard_path first (string only; while a test runs the user's own Trash is refused before any file
    call, even if a caller passed it)."""
    out: List[dict] = []
    trash = xrun.guard_path(trash, "Trash")
    if not todo:
        return out
    trash.mkdir(parents=True, exist_ok=True)
    _utc, stamp = _stamp()
    for k, (i, s, src) in enumerate(todo):
        base = f"{REMOVED_D_PREFIX}{s}_{stamp}"
        target = trash / base
        j = 0
        while os.path.lexists(target):
            j += 1
            target = trash / f"{base}_{j}"
        try:
            RENAME(src, target)
        except OSError as e:
            name = errno.errorcode.get(e.errno, str(e.errno))
            _stop(f"remove-d: the move of D folder {s} to the Trash failed ({name}); {k} moved by this run, "
                  f"{len(todo) - k} left in place; nothing is moved back: stop and ask the author",
                  "remove_d_move_failed", s, errno=name, n_moved=k, n_left=len(todo) - k)
        rec = xrun.make_record("remove_d_move", scene=s, d_index=i, gate_report_sha256=gate_sha, environment=env,
                               **{"from": f"{D_SPLIT}/{s}", "to": f"Trash/{target.name}"})
        try:
            out.append(log.append_event(rec))
        except Exception as e:  # noqa: BLE001  (any failure of the log write: the folder goes back)
            try:
                RENAME(target, src)
                back = True
            except OSError:
                back = False
            _stop(f"remove-d: the record of the move of {s} could not be written ({type(e).__name__}); the folder "
                  f"{'is back in place' if back else 'could not be moved back'}: stop and ask the author",
                  "remove_d_record_failed", s, moved_back=back, n_moved=k, n_left=len(todo) - k)
    return out


def run_remove_d(ctx: Ctx) -> Tuple[int, str]:
    """P1-26 (author decisions 3 and 5): the removal of D after the seal and the approved exit report. Refusals
    (exit 2, nothing moved) before any move; the S1 (13) re-hash of the final chain first (a difference is the
    stop cache_changed_after_verification, R1); then the moves and the write-once remove_d record."""
    log = ctx.log
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx, sealed_ok=True)
    approved = _approved_utc(getattr(ctx.args, "approved", None))
    if log.get("remove_d") is not None:
        raise xrun.RunRefused("phase1.remove_d is written once: D was removed already")
    chain = _final_chain(ctx)
    if chain["changed"]:
        _stop(f"remove-d: {chain['changed'][0]}: stop and ask the author (S1 (13)); nothing is moved",
              "cache_changed_after_verification", problems=chain["changed"])
    project = _cache_project()
    section = log.read()
    ev = _events_of(section)
    problems = list(chain["refusals"]) + list(chain["writable"])
    ri, ei = chain["read_only"], chain["exit_report"]
    if ri is not None:
        problems += [f"{n} has a write bit" for n in _sealed_writable(project, ev[ri])]
    er = ev[ei] if ei is not None else None
    if er is not None:
        items = {i.get("item"): i.get("status") for i in er.get("items") or [] if isinstance(i, Mapping)}
        not_met = [n for n in xexit.REMOVE_D_ITEMS if items.get(n) != "met"]
        if not_met:
            problems.append(f"exit items {not_met} are not met in the exit report (phase1 event {ei})")
        if not isinstance(er.get("utc"), str) or approved < er["utc"]:
            problems.append(f"the approval ({approved}) is earlier than the exit report ({er.get('utc')}): a newer "
                            f"report needs a new approval")
        rp = _report_folder() / str(er.get("report_file"))
        if not os.path.isfile(rp) or os.path.islink(rp) or xrun.sha256_file(rp) != er.get("report_sha256"):
            problems.append("the report file of the exit report is missing or differs from its SHA-256")
    if problems:
        raise xrun.RunRefused(f"remove-d refused ({len(problems)} problem(s)): " + "; ".join(problems[:4]))
    moved = {e.get("scene"): e for e in ev if isinstance(e, Mapping) and e.get("kind") == "remove_d_move"}
    trash = xrun.guard_path(xrun.trash_dir(None), "Trash")
    todo = _remove_d_plan(ctx.gate, ctx.gate.root, ctx.order, ctx.d, trash, moved)
    before = _disk_now()
    _remove_d_moves(log, todo, trash, gate_sha=ctx.gate_sha, env=ctx.env)
    latest: Dict[str, dict] = {}
    for e in _events_of(log.read()):
        if isinstance(e, Mapping) and e.get("kind") == "remove_d_move":
            latest[e.get("scene")] = {k: e.get(k) for k in ("scene", "d_index", "from", "to", "utc")}
    moves = [latest[s] for s in ctx.d if s in latest]
    vrec = chain["verification_record"]
    log.write_once("remove_d", xrun.make_record(
        "remove_d", tool=TOOL, approved_utc=approved,
        exit_report={"index": ei, "utc": er.get("utc"), "report_sha256": er.get("report_sha256")},
        verification={"index": chain["verification"], "utc": vrec.get("utc"),
                      "gate_report_sha256": vrec.get("gate_report_sha256")},
        read_only={"index": ri}, moves=moves, n_moved=len(moves), n_moved_by_this_run=len(todo),
        disk={"before": before, "after": _disk_now()}, note=REMOVE_D_NOTE, environment=ctx.env,
        gate_report_sha256=ctx.gate_sha))
    lines = [f"remove-d: {len(todo)} D folder(s) moved into the Trash by this run, {len(moves)} of {len(ctx.d)} in "
             f"all (approved {approved}, exit report at phase1 event {ei})", REMOVE_D_NOTE]
    return EXIT_OK, log.write_summary("x_phase1 remove-d", lines)


# -- discard-core (R2c item 12)


def _discard_core(ctx) -> List[str]:
    """R2c item 12 (author decision 2): refusals first (no D2 score record, the S-CLS chain not complete, no core
    file in place by the records, the file absent, a link or not a regular file, no --reason); then its size and
    SHA-256 against the store record (the stop scls_core_file_changed); then xrun.move_to_trash and one
    scls_cleanup record (moved back if the record cannot be written). Returns the summary lines."""
    log = ctx.log
    if not isinstance(log.get("scls_d2_scores"), Mapping):
        raise xrun.RunRefused("discard-core runs after score-d2 (no phase1.scls_d2_scores record)")
    if _scls_state(log) != "complete":
        raise xrun.RunRefused("discard-core runs after the whole S-CLS chain (P1-20)")
    store = xphase1.core_file_event(_events_of(log.read()))
    if store is None:
        raise xrun.RunRefused("no temporary core file is in place by the records (no file-store record without a "
                              "later cleanup record): nothing to discard")
    path = xrun.guard_path(xrun.scls_tmp_root(None) / xphase1.SCLS_CORE_FILE, "S-CLS core file")
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise xrun.RunRefused(f"{CORE_FILE_REL} is absent although its store record has no cleanup record: ask the "
                              f"author") from None
    if not stat.S_ISREG(st.st_mode):
        raise xrun.RunRefused(f"{CORE_FILE_REL} is a link or not a regular file: nothing is moved")
    reason = getattr(ctx.args, "reason", None)
    if not isinstance(reason, str) or not reason.strip():
        raise xrun.RunRefused("discard-core needs --reason TEXT (why the move at the end of score-d2 failed)")
    sha = xrun.sha256_file(path)
    if int(st.st_size) != store.get("file_bytes") or sha != store.get("cores_sha256"):
        _stop(f"{CORE_FILE_REL} differs from its store record: stop and ask the author", "scls_core_file_changed",
              file=CORE_FILE_REL)
    moved = xrun.move_to_trash(path, label="scls_cores")
    rec = xrun.make_record(xphase1.SCLS_CLEANUP_KIND, step="discard-core", what="core_file", tag="half",
                           file=path.name, moved_to=moved, bytes=int(st.st_size), sha256=sha,
                           cause="score_d2_move_failed", reason=reason, gate_report_sha256=ctx.gate_sha,
                           environment=ctx.env)
    try:
        log.append_event(rec)
    except BaseException as e:
        _move_core_back(xrun.guard_path(xrun.trash_dir(None) / moved.split("/", 1)[1], "Trash"), path, moved, e)
        raise
    return [f"{CORE_FILE_REL} ({int(st.st_size)} bytes, SHA-256 {sha[:12]}...) moved to the Trash ({moved})"]


def _move_core_back(back: Path, path: Path, moved: str, error: BaseException) -> None:
    """discard-core after an scls_cleanup record that cannot be written: the core file goes back into place the way
    xrun.move_to_trash moved it (os.rename; shutil.move when the Trash is on another volume, EXDEV), and never over
    an entry that is in its place now. A failed move back is added to ``error`` as a note; the caller raises
    ``error`` again, so the record's error is never hidden behind the error of the move back."""
    if os.path.lexists(path):
        error.add_note(f"the core file stays in the Trash ({moved}): {CORE_FILE_REL} exists again")
        return
    try:
        try:
            os.rename(back, path)
        except OSError as r:
            if r.errno != errno.EXDEV:
                raise
            shutil.move(os.fspath(back), os.fspath(path))
    except OSError as r:
        error.add_note(f"the core file could not be moved back from the Trash ({moved}): "
                       f"{errno.errorcode.get(r.errno, type(r).__name__)}")


def run_discard_core(ctx: Ctx) -> Tuple[int, str]:
    _require_no_hold(ctx)
    _d_state(ctx)
    _require_check(ctx)
    return EXIT_OK, ctx.log.write_summary("x_phase1 discard-core", _discard_core(ctx))


# ------------------------------------------------------------------ command line


RUNNERS: Dict[str, Callable[[Ctx], Tuple[int, str]]] = {
    "check": run_check, "pass-a": run_pass_a, "c2x": run_c2x, "pass-b": run_pass_b, "g1": run_g1,
    "verify": run_verify, "release": run_release, "stale-reason": run_stale_reason, "read-only": run_read_only,
    "exit-report": run_exit_report, "remove-d": run_remove_d, "discard-core": run_discard_core}


def _scene_options(p: argparse.ArgumentParser, what: str) -> None:
    p.add_argument("--scene", default=None, help=f"single-scene recompute mode of {what} (with --supersede)")
    p.add_argument("--supersede", action="store_true", help=f"replace the scene's {what} caches (A7)")
    p.add_argument("--reason", default=None, help="why the scene is recomputed")
    p.add_argument("--fix", default=None, help="the logged implementation fix (for example a DEVIATIONS entry)")


def _rerun_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rerun-reason", default=None, help="re-run of the write-once record: why (A6)")
    p.add_argument("--rerun-fix", default=None, help="re-run of the write-once record: the logged fix (A6)")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase-1 driver of rule version 4.0 on D (code rounds R1 to R3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=_path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    sub.add_parser("check", parents=[common], help="preconditions, the C1 record and the D-sets record")
    pa = sub.add_parser("pass-a", parents=[common], help="pass A on the D scenes (caches and records)")
    pa.add_argument("--labels", type=_path, default=None, help="validation.csv under the data root")
    pa.add_argument("--shoreline", type=_path, default=None, help="the validation shoreline archive (.tar.gz)")
    _scene_options(pa, "pass-A")
    for name, hlp in (("c2x", "decision point C2-X from the caches, then the quicklooks"),
                      ("g1", "decision point G1 from the caches")):
        _rerun_options(sub.add_parser(name, parents=[common], help=hlp))
    pb = sub.add_parser("pass-b", parents=[common], help="groups, cell scores and item 8 completion; item 15")
    pb.add_argument("--shoreline", type=_path, default=None, help="the validation shoreline archive (.tar.gz)")
    _scene_options(pb, "pass-B")
    _rerun_options(pb)
    pv = sub.add_parser("verify", parents=[common], help="verify the caches and records")
    pv.add_argument("--stage", choices=VERIFY_STAGES, required=True)
    pr = sub.add_parser("release", parents=[common], help="the author's release of open driver holds")
    pr.add_argument("--stop-index", type=int, action="append", default=None,
                    help="index of an open stop record in the phase1 events (repeatable)")
    pr.add_argument("--reason", default=None, help="the author's decision in words")
    pr.add_argument("--fix", default=None, help="its reference (for example a DEVIATIONS entry)")
    ps = sub.add_parser("stale-reason", parents=[common], help="log the reason for a changed producing module (A7)")
    ps.add_argument("--module", default=None, help="project-relative name of the producing module")
    ps.add_argument("--kinds", nargs="+", choices=tuple(SCENE_KINDS) + tuple(xrun.LEARNING_KINDS), default=None,
                    help="the cache kinds the reason covers (default: all eight R1 kinds for an R1 producer, plus "
                         "each learning kind the module produces whose record exists)")
    ps.add_argument("--reason", default=None, help="why the change leaves the caches valid")
    ps.add_argument("--fix", default=None, help="the logged implementation fix (for example a DEVIATIONS entry)")
    sub.add_parser("read-only", parents=[common], help="seal the phase-1 caches after the final verification (P1-24)")
    pe = sub.add_parser("exit-report", parents=[common], help="the exit checklist report of plan section 7")
    pe.add_argument("--confirmed", action="append", default=None, metavar="ITEM=UTC",
                    help=f"the author's confirmation of item {', '.join(map(str, xexit.CONFIRMABLE))} at the time of "
                         f"the answer (repeatable; carried forward)")
    prd = sub.add_parser("remove-d", parents=[common], help="move the 20 D folders into the user's own Trash (P1-26)")
    prd.add_argument("--approved", default=None, metavar="UTC",
                     help="the time of the author's approval of the latest exit report (YYYY-MM-DDTHH:MM:SSZ)")
    pdc = sub.add_parser("discard-core", parents=[common],
                         help="move the S-CLS core file that score-d2 failed to move (R2c item 12)")
    pdc.add_argument("--reason", default=None, help="why the move at the end of score-d2 failed")
    return ap


def _body(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> Tuple[int, str]:
    """The run: the freeze first, then the gate, the hold check and the subcommand. Rail refusals (the test rail
    of the S1 (13) cache check, x_cachelist.RealProjectRefused, included) and the G0-X tool's refusals become
    refusals (exit 2, no record); the rule's stops become stops (exit 4)."""
    try:
        ctx = _preflight(args, project, log, env_out)
        return RUNNERS[args.cmd](ctx)
    except (xrun.ProjectPathRefused, x_holds.RealLogRefused, x_holds.HoldLogError,
            x_cachelist.RealProjectRefused) as e:
        raise xrun.RunRefused(str(e)) from None
    except x_g0x.RuleStop as e:
        raise xrun.RunStop(str(e), record_fields={"reason": "d_walk"}) from None
    except (x_g0x.Refused, x_draw.DrawRefused, x_download.Refused) as e:
        raise xrun.RunRefused(str(e)) from None
    except xphase1.Disagreement as e:
        raise xrun.RunStop(f"{e} ({_differences_text(e.differences)}): stop and ask the author (A5)",
                           record_fields={"reason": "disagreement", "differences": e.differences}) from None
    except (xview3.ContourFormatError, xlabels.LabelValueError) as e:
        raise xrun.RunStop(f"{e}: stop and ask the author", record_fields={"reason": type(e).__name__}) from None


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests
    only; the command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_REFUSED
    try:
        _refuse_public(args)
        log = xrun.Phase1Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_phase1: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return EXIT_REFUSED
    env: dict = {}
    return xrun.guarded_run(args.cmd, lambda: _body(args, proj, log, env), log=log, extra=lambda: env)


if __name__ == "__main__":
    sys.exit(main())
