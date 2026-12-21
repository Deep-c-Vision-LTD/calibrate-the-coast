"""Phase-2 driver on T (code rounds R4b and R5 of xview3_dev/PHASE2_PLAN.md, section 3 P2-04 and P2-06; rule version
4.0; contract: INTERFACES.md section 20, above all 20.5, 20.6, 20.23 and 20.27).

Subcommands (T in public order, D in D order, one scene after the other):

  check                 the freeze, the pins, the gate; D, the chosen variant and every sealed phase-1 cache as phase 1
                        left them (S1 (13): hashed again); the G0-X item 1 record (QO7) equal to its recomputation; T
                        complete (x_g0x.complete_t) with items 2 to 8 decided for every scene (QA10). A producing module
                        of the phase-1 caches of D that changed since phase 1 is the stop d_producer_changed, here and
                        in every step that makes caches (DEC22 item 3), unless the change is output-neutral: logged with
                        x_phase1.py stale-reason for every phase-1 cache kind of the module, with x_phase1.py verify
                        --stage all passed after it (QA6, rule section 14 C-X1); it is then named in one line, and so is
                        a changed label tool, which never stops (DEC23 item 10). Writes one p2_preconditions event; the
                        later subcommands need the latest one to describe the D, T, manifest and draw of the moment.
                        Runs with open driver holds, which it names in its summary.
  check --rasters [--scene ID]
                        decodes every T scene (or one) and compares every item 8 number with the G0-X log: one
                        t_raster_check event with an entry per scene, written before the stop raster_counts of a
                        difference, also for a missing or broken folder (section 20.6: the downloader needs the failing
                        entry). Read-only: it runs with open driver holds, for a scene streamed again (the passing entry
                        releases it), after seal-t and after the public labels.
  env --before stream|labels
                        the p2_env event (machine, macOS build, Python, pins, power mode) before a step that writes no
                        phase-2 run record of its own (DEC22 item 9); nothing else.
  sets                  T, its end and its timing subset from x_draw.final_sets, with D, D1 and D2 as in phase 1; the
                        footprints of D from the sealed geometry caches and of T from the headers, each equal to its
                        G0-X item 8 record; the locations over D and T (more than 50: stop before any record).
                        Write-once records t_sets and locations.
  pass-t --shoreline A  per T scene without a record: the shoreline member (the archive bound to G0-X item 9; a missing
                        member is a stop, D1), headers and grid, everything of xp2cache.pass_t_compute with V1 alone,
                        item 8 and item 7 against the G0-X log, footprint and region against item 8 and the locations
                        record, the item 8 completion. Only when every comparison has passed: the ten caches under
                        cache/xview3_t/<scene>/, t_item8_completion and pass_t_scene. The first T scene also gets the
                        log-only strip check (1,600 against 800-row strips). Needs the phase-1 C1 record to say that C1
                        is not in force (DEC22 item 14).
  d-cells               per D scene without a record: the 400 and 160 px cells from the four sealed caches of phase 1
                        (each hashed against its record and the verification before it is read), after the 800 px cells
                        from the same inputs have reproduced the sealed cfar_cells cache; two caches under
                        cache/xview3_dcells/<scene>/ and d_cells_scene. The phase-1 files are only read (QA18).
  scls-t | detect-t | sdet-t
                        the learned scores (P2-06, DEC25), only once every T scene has its pass_t record: the S-CLS
                        logits of the three trained models (scls.npz), the detector windows of row 1 and of rows 2 to 10
                        (det800.npz, det896.npz), the S-DET tiles and scores at 1/2 and 1/4 (sdet.npz). Per T scene
                        without a record: the rasters decoded again and compared with G0-X item 8 (stop raster_counts),
                        every cache of the step computed in memory, then written, then scls_t_scene, det_t_scene or
                        sdet_t_scene with the weights, units, score ranges and counts. The networks are the files that
                        phase 1 verified; they run on MPS alone, under the MPS lock and the network guard, on mains
                        power. A lock that is there is a refusal: the tool neither waits for it nor removes it. An
                        output that is not finite is the stop network_output; a box filter (NMS) that the detector
                        library cut short ends with exit 3, and the same command makes the scene again.
  pass-t | d-cells | scls-t | detect-t | sdet-t --scene ID --supersede --reason TEXT --fix REF
                        the single-scene recompute mode before the seal (A7): needs a gate report made after the scene's
                        record; the old files go to the Trash with a supersede record each; a changed C-X3 state is the
                        stop changed_on_rerun with nothing moved. After pass-t in this mode the learned caches of the
                        scene hold while its units are the same (verify compares them) and no producer of them changed:
                        a fix of xp2cache.py or of this script needs stale-reason for their four kinds, or the three
                        steps in this mode for every T scene.
  verify --stage t-pass|t-scores
                        every listed cache and record of the current generation (xphase2.verify_t over
                        x_tcachelist.t_entries): t-pass what pass-t and d-cells made, t-scores the learned caches too,
                        the stage that can be sealed. One t_verification event, with the cache_hashes block when nothing
                        is wrong, before the stop verification_failed when something is; a changed producing module
                        without a logged reason is a problem; at t-scores a name that the cache list does not hold is
                        only named (seal-t refuses it). While the seal stands
                        (DEC23 item 8) no event: a listed file that changed, is missing or is writable again is the stop
                        cache_changed_after_verification, and a changed producing module is only named.
  seal-t                after a passing verification of the last stage under this gate report: every listed file hashed
                        again, then the files, the scene folders and the two roots of the generation made read-only and
                        one t_read_only event. An unlisted file refuses; a mode that cannot be changed is the stop
                        read_only_failed with nothing restored. No second seal of a generation whose labels were read,
                        and none while G0-X is not decided for a T scene or says another C-X3 state than pass-t found.
  rerun --trigger T --fix REF --reason TEXT --approved UTC --shoreline A
                        the only way to new caches after the seal (DEC22 items 3, 4 and 12, DEC25 item 1): pass-t,
                        d-cells, scls-t, detect-t and sdet-t for every scene again under cache/xview3_t_gen<k>/ and
                        cache/xview3_dcells_gen<k>/, then one t_rerun event; the sealed generation is only read. The
                        power and the MPS lock are asked before the first write too. An interrupted re-run goes on when
                        the same command is given again; another command leaves it and takes the next number. The
                        approval is later than the seal, the gate report of the fixed code and every label read; gate_v
                        needs an opened guard. These refusals, with those about the fix and the labels, are asked again
                        before the t_rerun event: a labels run may have ended meanwhile. verify and seal-t then work on
                        the new generation.
  open-guard --table1-code-complete --approved UTC
                        the outcome guard of rule section 0.3 (xguard.open_outcome_gate): one line per condition that
                        fails.
  release --stop-index N --reason TEXT --fix REF
                        the author's decision on an open stop record.
  stale-reason --kind K --reason TEXT --fix REF
                        why a changed producing module leaves the caches of these kinds valid (A7); the seal has to be
                        made again after it. Refused while the seal stands for the label tool alone (DEC23 item 10), and
                        for every module once the public labels were read and the generation was sealed: no second seal
                        would follow (DEC23 item 8).

Every subcommand, in this order: a path or scene argument that names a label file is refused before any file call; the
freeze (xroot.verify_freeze, then x_draw.verify_freeze), the environment (a pin mismatch refuses), the read gate; the
holds (a held validation or public scene, an open driver hold, a T scene streamed again that waits for its raster
check); the stops; the refusals; the work. P2_HOLD_FREE runs with open driver holds, and only check --rasters, release
and stale-reason run while a T scene waits for its raster check (DEC22 item 8).

pass-t, d-cells, scls-t, detect-t and sdet-t write nothing once the T caches were sealed or the public labels were read:
new caches then come from rerun alone (QA17), which calls ``_pass_t``, ``_d_cells`` and ``_infer`` with its generation
and its record fields. Scenes with a record are skipped, so an interrupted or paused run goes on where it stopped; a
file or record that its unfinished scene left is kept when it equals the recomputation (otherwise resume_mismatch, or a
refusal for a file). Two results of a network need not be equal bit for bit: before the seal the recompute mode then
makes the scene again, in a re-run a new approval the generation.

Exit codes (section 20.19, xp2run.guarded_main): 0 done; 2 refusal, no record (an open hold included); 3 disk pause,
interrupt or internal error, with its record; 4 stop, with a stop record in the phase2 events that holds every later
subcommand until release names it. In a learned step the record of an end inside a scene names that scene under "at".

Hooks read at call time (tests replace them; the command line cannot): DEVICE ("mps"), WEIGHTS_LOADER (default
xnet.load_scls_weights), DETECTOR_FACTORY (default xnet.XDetector) and COND_RUN (the reader of the run conditions).
Importing this script loads neither torch nor Ultralytics: the limits of the MPS memory (xp2run.MPS_LIMITS) and the
offline state of Ultralytics are set before the first network is loaded. The network guard refuses every network call
before it is made; unlike in phase 1 no record counts the refused calls.

No public label is read here: this script imports no label module itself and calls no function that reads a label file.
It is a producing module of the T caches (xp2run.P2_PRODUCERS, DEC22 item 1, and INFER_PRODUCERS for the learned ones):
once they exist, any edit makes them stale, and an edit of any producing module while a step makes caches ends that
step. The author runs it on the real T only after the gate report of the synthetic tests is fresh;
tests/test_x_phase2_script.py and tests/test_x_phase2_infer.py run it on synthetic scenes behind a synthetic gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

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
import x_tcachelist  # noqa: E402
from sarscreen import (geotiff, rule_v3, xg0x, xguard, xmask, xnet, xp1cache, xp2cache, xp2infer,  # noqa: E402
                       xp2run, xphase1, xphase2, xroot, xrun, xview3)

# hooks of the learned steps, read at call time (see the module text)
DEVICE = xnet.DEFAULT_DEVICE
WEIGHTS_LOADER = None
DETECTOR_FACTORY = None
COND_RUN = None

D_SPLIT, T_SPLIT = rule_v3.D_SPLIT, rule_v3.T_SPLIT
#: subcommands that run while a driver hold is open (sheet S4 item 2, DEC22 item 8)
P2_HOLD_FREE = ("check", "release", "stale-reason")
EXIT_OK, EXIT_REFUSED = xrun.EXIT_OK, xrun.EXIT_REFUSED

#: a path component (or scene ID) that names a .csv file, whatever follows the suffix (public.csv, validation.csv.gz)
_LABEL_RE = re.compile(r"\.csv(?![a-z0-9])")
DRAW_RECORD_REL = x_draw.DRAW_RECORD_REL  # logs/x_draw.json of the project
GATE_REPORT_REL = "logs/x_synthetic_tests.xml"  # read only for the SHA-256 of a synthetic run's gate report

MiB = 1 << 20
# planned writes (upper bounds, bytes): the ten caches of a T scene of 29,400 x 24,400 px (about 110 MB, stored
# uncompressed), the two fine-cell caches of a D scene and the caches of one learned step of a T scene (with 300
# detections in every window about 20 MB)
PASS_T_SCENE_PLANNED = 256 * MiB
D_CELLS_SCENE_PLANNED = 8 * MiB
INFER_SCENE_PLANNED = 64 * MiB
PASS_T_VERDICT_FIELDS = ("cx3", "cx3_reason", "official_status")
MAX_PROBLEMS = 500  # at most this many problems enter a record (section 20.6)
#: the producer lists of the phase-1 caches of D (DEC22 item 3), by their names in xrun
D_PRODUCER_LISTS = ("PRODUCERS", "CROP_PRODUCERS", "WEIGHTS_PRODUCERS", "SCLS_PRODUCERS")
#: every text that names the route of DEC23 item 10 (sheet S3 R2, S6 R17'; no code compares the three functions)
LABEL_TOOL_ROUTE = (
    "a fix of the label tool alone leaves the T caches as sealed and takes the route of DEC23 item 10: a DEVIATIONS "
    "entry that says whether the fix changes the phase-1 label results and that the functions of xg0x.py that pass-t "
    "uses (item7_ancillary, item8_masks, jsonable) are unchanged (if one of them changed, the route is not open: they "
    "also made the phase-1 caches of D, so ask the author), a new gate, then the public labels: the plain run while no "
    "labels record exists; after an item 13 or label_join stop x_g0x.py labels --rerun-after-fix deviations:<M> "
    "--trigger item13|label_join; after a label read and then a re-run of T --rerun-after-fix REF --trigger "
    "t_rerun:<N>, REF the fix of that t_rerun event and not the new entry; a labels record of this seal without a stop "
    "is never replaced: ask the author")
#: how a step that makes caches goes on after a change of a producer of D (sheet S6 R2'): a stale_reason record ends the
#: stage-all verification of phase 1 that check reads (S1 (13)), so phase 1 is verified again after it, and that passes
#: only with a reason for every module that changed, the label tool included: it made the phase-1 caches too
D_PRODUCER_ROUTE = (
    "unless the change is output-neutral: then log x_phase1.py stale-reason for every producing module that changed, "
    "xg0x.py and xlabels.py included, each for every phase-1 cache kind it makes, and run x_phase1.py verify --stage "
    "all after the last one (QA6, rule section 14 C-X1). The first such record ends the phase-1 verification that "
    "stands, and the next one passes only with a reason for each of them. A fix of the label tool that changes a "
    "phase-1 label result has no such reason: log none and ask the author")
#: per record group with caches: the cache kinds, the root (by generation) and the cache-list name of a file
GROUPS = {g: (kinds, *((xp2run.d_cells_root, x_tcachelist.d_cells_path) if g == "d_cells" else
                       (xp2run.t_cache_root, x_tcachelist.t_cache_path)))
          for g, kinds in x_tcachelist.GROUP_KINDS.items() if kinds}
T_KINDS = x_tcachelist.STAGE_KINDS[x_tcachelist.SEAL_STAGE]  # every cache kind of a T scene
WRITERS = "pass-t, d-cells, scls-t, detect-t and sdet-t"  # the commands that make caches before the seal


# ------------------------------------------------------------------ small helpers


def _path(s: str) -> Path:
    return Path(os.path.expanduser(s))


def _refuse_labels(args) -> None:
    """Refuse a label file named by --root, --shoreline or --scene, before any file call (P2-04)."""
    for name in ("root", "shoreline", "scene"):
        v = getattr(args, name, None)
        bad = [p for p in Path(os.fspath(v)).parts if _LABEL_RE.search(p.casefold())] if v is not None else []
        if bad:
            raise xrun.RunRefused(f"--{name} names the label file {bad[-1]!r}: x_phase2.py reads no label file")


def _stop(message: str, reason: str, scene: Optional[str] = None, **fields) -> None:
    rf: Dict[str, object] = {"reason": reason}
    if scene is not None:
        rf["scene"] = scene
    rf.update(fields)
    raise xrun.RunStop(f"{message}: stop and ask the author", record_fields=rf)


def _differences(diffs: Sequence[Mapping[str, object]]) -> List[str]:
    return [f"{d.get('category')} {d.get('field')}: logged {d.get('logged')!r}, now {d.get('now')!r}" for d in diffs]


def _some(texts: Sequence[str], limit: int = 6) -> str:
    more = len(texts) - limit
    return "; ".join(list(texts)[:limit]) + (f"; and {more} more" if more > 0 else "")


def _planned(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> int:
    return int(sum(np.asarray(a).nbytes for a in arrays.values()) + len(json.dumps(xrun.jsonable(meta))) + 64 * 1024)


def _events(log: xp2run.Phase2Log, kind: str) -> List[Mapping[str, object]]:
    return [e for e in log.read().get("events") or [] if isinstance(e, Mapping) and e.get("kind") == kind]


def _guard_numbers(d: Mapping[str, object]) -> dict:
    return {k: v for k, v in d.items() if k not in ("guard", "step")}


def _reason_fix(args, what: str) -> xrun.Rerun:
    """--reason and --fix as a logged decision; one that is missing or empty refuses."""
    try:
        return xrun.Rerun(args.reason, args.fix)
    except ValueError as e:
        raise xrun.RunRefused(f"{what} needs --reason TEXT and --fix REF ({e})") from None


# ------------------------------------------------------------------ the run context


@dataclass
class Ctx:
    """What the preflight verified, then what the steps of the T state read (empty until then)."""

    args: argparse.Namespace
    project: Path
    log: xp2run.Phase2Log
    gate: xroot.Gate
    gate_sha: str
    gate_utc: str  # the modification time of the gate report, floored as the guard floors it
    freeze: dict
    rule_check: dict
    env: dict
    modules: Dict[str, str]  # {producing module of the T caches: SHA-256} at the start of the run
    end: dict  # the fields that guarded_main adds to an end record: "environment", and "at" while a learned step runs
    # _logs_state
    manifest_sha256: str = ""
    draw_sha256: str = ""
    expected: dict = field(default_factory=dict)  # the checked draw (x_download.checked_draw)
    v_order: List[str] = field(default_factory=list)  # every validation scene in draw order
    p_order: List[str] = field(default_factory=list)  # every public scene in draw order
    states: dict = field(default_factory=dict)  # x_g0x.scene_states
    v_log: dict = field(default_factory=dict)  # logs/x_day1_checks.json (sections g0x and phase1)
    t_log: dict = field(default_factory=dict)  # logs/x_phase2_checks.json at the start of the run
    # _phase1_state
    d: List[str] = field(default_factory=list)
    # _t_complete
    t: List[str] = field(default_factory=list)
    t_end: str = ""
    item8_t: Dict[str, dict] = field(default_factory=dict)

    @property
    def phase1(self) -> dict:
        return self.v_log.get("phase1") or {}

    @property
    def g0x_t(self) -> dict:
        return self.t_log.get(x_g0x.LOG_KEY) or {}


def _preflight(args, project: Path, log: xp2run.Phase2Log, env_out: dict) -> Ctx:
    """The checks every subcommand runs first, in this order: the freeze (xroot.verify_freeze, then the draw tool's view
    of it), the environment (the pins first: a mismatch refuses), the read gate. The gate SHA-256 and time are those of
    the gate report; for a synthetic gate (tests only) those of <project>/logs/x_synthetic_tests.xml."""
    freeze = xroot.verify_freeze(project)
    rule_check = x_draw.verify_freeze(project)
    env = xp2run.run_environment()
    env_out["environment"] = env
    gate = xroot.open_gate(xroot.data_root(args.root))
    sha = (xrun.gate_report_sha256(dict(gate.record)) if gate.real
           else xrun.gate_report_sha256(None, report=project / GATE_REPORT_REL))
    made = gate.record["junit_mtime"] if gate.real else (project / GATE_REPORT_REL).stat().st_mtime
    return Ctx(args=args, project=project, log=log, gate=gate, gate_sha=sha, gate_utc=xguard._floor_utc(made),
               freeze=freeze, rule_check=rule_check, env=env, modules=xrun.module_hashes(xp2run.INFER_PRODUCERS),
               end=env_out)


# ------------------------------------------------------------------ the T state


def _read_draw(project: Path) -> Tuple[dict, str]:
    data = xrun.guard_path(project / DRAW_RECORD_REL, "draw record").read_bytes()
    try:
        draw = json.loads(data.decode("utf-8"))
    except ValueError:  # UnicodeDecodeError and JSONDecodeError
        raise xrun.RunRefused(f"{DRAW_RECORD_REL} is not valid JSON") from None
    if not isinstance(draw, dict):
        raise xrun.RunRefused(f"{DRAW_RECORD_REL} is not a JSON object")
    return draw, hashlib.sha256(data).hexdigest()


def _logs_state(ctx: Ctx) -> None:
    """The manifest and draw (both hash-checked), the downloader states and the two G0-X logs; then the holds, which
    refuse before anything else is looked at: a G0-X stop of a received validation scene or of the validation labels,
    one of a received public scene, an open driver hold (but for P2_HOLD_FREE), a T scene streamed again that waits for
    its raster check (but for check --rasters; release, stale-reason and open-guard never call this function)."""
    manifest, ctx.manifest_sha256, _ = x_draw.read_frozen_manifest(ctx.project, ctx.rule_check)
    draw, ctx.draw_sha256 = _read_draw(ctx.project)
    ctx.expected = x_download.checked_draw(manifest, ctx.manifest_sha256, draw, ctx.rule_check, ctx.draw_sha256)
    ctx.v_order, ctx.p_order = (list(ctx.expected["splits"][s]["order"]) for s in (D_SPLIT, T_SPLIT))
    ctx.states = x_g0x.scene_states(ctx.gate.root, manifest, gate=ctx.gate)
    t_path = x_holds.default_log(x_holds.PUBLIC)
    ctx.v_log, ctx.t_log = x_g0x.read_log(x_holds.default_log(x_holds.VALIDATION)), x_g0x.read_log(t_path)
    held = x_holds.phase_two_hold(ctx.states, ctx.v_order, "x_phase2.py", read=x_g0x.read_log)
    if held:
        raise xrun.RunRefused(held)
    received = x_g0x.received_in_order(ctx.states, ctx.p_order)
    public = x_g0x.held_in_order(ctx.states, received, t_path, T_SPLIT)
    if public:
        raise xrun.RunRefused(f"{x_holds.held_text(T_SPLIT, public)}; phase 2 waits")
    holds = ctx.log.open_holds()
    if holds and ctx.args.cmd not in P2_HOLD_FREE:
        raise xrun.RunRefused(f"{len(holds)} open driver hold(s) ({_holds_text(holds)}): phase 2 waits for the "
                              f"author's decision, logged with x_phase2.py release --stop-index N --reason TEXT --fix "
                              f"REF")
    pending = x_download.pending_t_restreams(ctx.states, received, ctx.log.read())
    if pending and not getattr(ctx.args, "rasters", False):
        raise xrun.RunRefused(x_download.restream_pending_text(pending, f"x_phase2.py {ctx.args.cmd}"))


def _holds_text(holds: Sequence[Mapping[str, object]]) -> str:
    return _some([f"event {h['index']}: {h.get('reason')}" + (f" ({h['scene']})" if h.get("scene") else "")
                  for h in holds])


def _phase1_state(ctx: Ctx, *, rehash: bool = True) -> None:
    """What phase 2 takes over from phase 1: D (the d_sets record, still the complete D of the logs), the variant that
    C2-X chose (V1, the only one phase 2 computes) and, unless ``rehash`` is false (a step that reads no phase-1 cache),
    every sealed cache hashed again against the verification of stage all (S1 (13)) before any is read."""
    rec = ctx.phase1.get("d_sets")
    if not isinstance(rec, Mapping):
        raise xrun.RunRefused("the validation log holds no phase-1 d_sets record: phase 2 needs a complete phase 1")
    ctx.d = list(rec.get("D") or [])
    now = x_g0x.complete_d(ctx.v_order, ctx.states)
    if now != ctx.d:
        _stop("D of the logs differs from the phase-1 d_sets record", "d_sets_changed", record=ctx.d, now=now)
    variant = (ctx.phase1.get("c2x") or {}).get("variant")
    if variant != xp2cache.CHOSEN:
        _stop(f"decision point C2-X of phase 1 chose {variant!r}, phase 2 computes {xp2cache.CHOSEN} alone",
              "chosen_variant", variant=variant)
    if rehash:
        problems = x_cachelist.verification_problems(ctx.phase1, xp2run.cache_project(), ctx.d)
        if problems:
            _stop(f"the sealed phase-1 caches changed ({_some(problems)})", "phase1_caches_changed",
                  problems=problems[:20])


def _t_complete(ctx: Ctx) -> None:
    """T and how it ended (x_g0x.complete_t: a walk that the rule stops is the stop t_walk, a T in progress a refusal),
    with the item 8 details of every T scene."""
    ctx.t, ctx.t_end = x_g0x.complete_t(ctx.p_order, ctx.states, ctx.gate.root, gate=ctx.gate)
    ctx.item8_t = x_g0x.item8_details_of(x_holds.default_log(x_holds.PUBLIC), ctx.t)
    missing = [s for s in ctx.t if s not in ctx.item8_t]
    if missing:
        raise xrun.RunRefused(f"G0-X item 8 details missing for T scene(s) {missing}: run x_g0x.py scenes first")


def _t_state(ctx: Ctx) -> "xguard.TState":
    """The seal, the generation and the label reads (xguard.t_state); a phase2 section out of form is a refusal."""
    try:
        return xguard.t_state(t_order=ctx.t, t_end=ctx.t_end, d_order=ctx.d, states=ctx.states,
                              phase2_section=ctx.log.read(), public_log=ctx.t_log)
    except (ValueError, TypeError) as e:
        raise xrun.RunRefused(f"the phase2 section is not in the expected form ({e})") from None


def _c1(ctx: Ctx) -> dict:
    """{"in_force", "vv_only"} of the phase-1 C1 record (DEC22 item 14): in force unless the record says that it is not,
    so also without a record."""
    rec = ctx.phase1.get("c1")
    consequence = rec.get("consequence") if isinstance(rec, Mapping) else None
    return {"in_force": consequence != "none", "vv_only": consequence == "C1"}


def _require_check(ctx: Ctx) -> None:
    """The latest p2_preconditions event describes the T, D, manifest and draw of this run."""
    found = _events(ctx.log, "p2_preconditions")
    if not found:
        raise xrun.RunRefused("no p2_preconditions event: run x_phase2.py check first")
    now = {"t_order": ctx.t, "t_end": ctx.t_end, "d_order": ctx.d, "manifest_sha256": ctx.manifest_sha256,
           "draw_sha256": ctx.draw_sha256}
    changed = [k for k, v in now.items() if found[-1].get(k) != v]
    if changed:
        raise xrun.RunRefused(f"{changed} changed since the latest p2_preconditions event: run x_phase2.py check again")


def _require_open(ctx: Ctx) -> None:
    """The commands of WRITERS write generation 0 alone, before the seal and before the public labels are read
    (QA17)."""
    s = _t_state(ctx)
    why = (f"the T caches were sealed (phase2 event {s.seal_index})" if s.seal_index is not None else
           f"generation {s.generation} was opened by a re-run" if s.generation else
           "the public labels were read" if s.labels_read else None)
    if why:
        raise xrun.RunRefused(f"{why}: only x_phase2.py rerun writes new T and D fine-cell caches (QA17)")


def _pass_t_ready(ctx: Ctx) -> Mapping[str, object]:
    """The locations record, after the two stops that come before any T scene is decoded: the phase-1 C1 record (DEC22
    item 14) and a t_sets record of another T."""
    if _c1(ctx)["in_force"]:
        _stop("the phase-1 C1 record does not say that contingent C1 is not in force (DEC22 item 14)", "c1_in_force")
    rec, loc = ctx.log.get("t_sets"), ctx.log.get("locations")
    if not isinstance(rec, Mapping) or not isinstance(loc, Mapping):
        raise xrun.RunRefused("no t_sets or no locations record: run x_phase2.py sets first")
    if [rec.get("T_order"), rec.get("T_end")] != [ctx.t, ctx.t_end]:
        _stop("T has changed since the t_sets record", "t_sets_disagree", record=rec.get("T_order"), now=ctx.t)
    return loc


# ------------------------------------------------------------------ one T scene folder


class RasterProblem(Exception):
    """The folder or a raster of a T scene cannot be located or opened; each step names its own stop."""


def _open_scene(ctx: Ctx, sid: str) -> tuple:
    """(files, headers, geometry) of a T scene, all from the one scene ID."""
    try:
        files = xview3.locate_scene(ctx.gate.root, T_SPLIT, sid, gate=ctx.gate)
    except FileNotFoundError:
        raise RasterProblem("folder missing") from None
    except ValueError as e:  # both extraction layouts hold the VV raster
        raise RasterProblem(str(e)) from None
    try:
        infos = xview3.read_headers(files, gate=ctx.gate)
        if "vv" not in infos:
            raise RasterProblem(f"{rule_v3.SCENE_FILES['vv']} is missing")
        return files, infos, xview3.scene_geometry(infos["vv"], sid, T_SPLIT)
    except (xroot.DataAccessRefused, xrun.ProjectPathRefused):
        raise
    except (ValueError, OSError) as e:  # geotiff.TiffFormatError and UnsupportedTiffError are ValueErrors
        raise RasterProblem(f"{type(e).__name__}: {e}") from None


# ------------------------------------------------------------------ check and env


def run_check(ctx: Ctx) -> Tuple[int, str]:
    if ctx.args.rasters:
        return _check_rasters(ctx)
    if ctx.args.scene is not None:
        raise xrun.RunRefused("--scene belongs to check --rasters")
    _logs_state(ctx)
    _phase1_state(ctx)
    covered = _d_producers_unchanged(ctx)
    lists = (ctx.v_log.get(x_g0x.LOG_KEY) or {}).get("lists")
    now = xg0x.item1_lists(ctx.v_order, ctx.p_order)
    logged = None
    if isinstance(lists, Mapping):
        logged = {"passed": lists.get("passed"), "counts": (lists.get("details") or {}).get("counts")}
        if logged != {"passed": now.passed, "counts": now.details["counts"]}:
            _stop("the G0-X item 1 record differs from the frozen manifest", "lists_record", record=logged,
                  now={"passed": now.passed, "counts": now.details["counts"]})
    _t_complete(ctx)
    if logged is None or logged["passed"] is not True:
        raise xrun.RunRefused("no passing G0-X item 1 record (lists) in the validation log: run x_g0x.py lists first")
    open_items = xguard.t_item_problems(ctx.t, public_g0x=ctx.g0x_t,
                                        outcomes={s: ctx.states[s].outcome() for s in ctx.t})
    if open_items:
        raise xrun.RunRefused(f"G0-X is not decided for every T scene ({_some([f'{s}: {p}' for s, p in open_items])})")
    cx3 = [s for s in ctx.t if xphase1.g0x_item(ctx.g0x_t["scenes"][s], 7)["consequence"] == "C-X3"]
    c1, holds = _c1(ctx), ctx.log.open_holds()
    disk = xrun.start_guard(xp2run.t_cache_root(None), 0, step="check")  # check plans no cache write
    ctx.log.append_event(xrun.make_record(
        "p2_preconditions", t_order=ctx.t, t_end=ctx.t_end, t_size=len(ctx.t), cx3_scenes=cx3, d_order=ctx.d,
        pins=ctx.env["pins"], macos=ctx.env["macos"], machine=ctx.env["machine"], free_bytes=disk["free_bytes"],
        freeze_digest=ctx.freeze["hash_file_sha256"], gate_report_sha256=ctx.gate_sha,
        phase1_cache_check={"ok": True, "verification_index": x_cachelist.latest_verification(ctx.phase1)[0]},
        lists=logged, manifest_sha256=ctx.manifest_sha256, draw_sha256=ctx.draw_sha256, c1=c1, environment=ctx.env))
    lines = [f"freeze verified; gate {'real' if ctx.gate.real else 'synthetic'}; pins match; {disk['free_gib']} GiB "
             f"free",
             f"T: {len(ctx.t)} scenes ({ctx.t_end}), {len(cx3)} under C-X3; D: {len(ctx.d)} scenes, every sealed "
             f"phase-1 cache unchanged",
             f"contingent C1 {'IN FORCE or not recorded: pass-t will stop' if c1['in_force'] else 'not in force'}",
             (f"{len(holds)} open driver hold(s): {_holds_text(holds)}; every other subcommand that is not hold-free "
              f"refuses until the author releases them" if holds else "no open driver hold"), *covered]
    return EXIT_OK, ctx.log.write_summary("x_phase2 check", lines)


def _decode_checked(ctx: Ctx, sid: str) -> tuple:
    """(decode, geometry, validity, differences, seconds of the decode) of a T scene: every item 8 number of a fresh
    decode against the G0-X log. Whatever keeps the rasters from being read is a difference, not an error of the run;
    then the first three are None."""
    try:
        files, infos, geom = _open_scene(ctx, sid)
        t0 = time.perf_counter()
        dec = xview3.decode_scene(files, infos, gate=ctx.gate, **xp2cache.T_DECODE_KWARGS)
        spent = round(time.perf_counter() - t0, 3)
        validity = xp1cache.scene_validity(dec, geom)
        found = _differences(xphase1.item8_compare(ctx.item8_t[sid], xphase1.item8_recompute(dec.value_counts, geom,
                                                                                             validity)))
        return dec, geom, validity, [xrun.scrub_text(x) for x in found], spent
    except (xroot.DataAccessRefused, xrun.ProjectPathRefused, MemoryError):
        raise
    except RasterProblem as e:
        text = str(e)
    except Exception as e:  # noqa: BLE001  (a broken raster: the downloader needs the failing entry)
        text = f"{type(e).__name__}: {e}"
    return None, None, None, [xrun.scrub_text(text)], 0.0


def _raster_entry(ctx: Ctx, sid: str) -> dict:
    """The t_raster_check entry of one scene (``_decode_checked``). Its utc is taken before the folder is located, so a
    check that overlaps a re-stream never passes for a check of the new raster (section 20.6)."""
    utc = xguard.utc_now()
    found, seconds = _decode_checked(ctx, sid)[3:]
    return {"scene": sid, "ok": not found, "utc": utc, "decode_seconds": seconds, "differences": found}


def _check_rasters(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx, rehash=False)
    _t_complete(ctx)
    if ctx.args.scene is not None and ctx.args.scene not in ctx.t:
        raise xrun.RunRefused(f"--scene {ctx.args.scene} is not a scene of T")
    entries = [_raster_entry(ctx, s) for s in ([ctx.args.scene] if ctx.args.scene is not None else ctx.t)]
    bad = [e for e in entries if not e["ok"]]
    ctx.log.append_event(xrun.make_record("t_raster_check", scenes=entries, all_ok=not bad,
                                          gate_report_sha256=ctx.gate_sha, environment=ctx.env))
    if bad:
        _stop(f"the rasters of T scene(s) {[e['scene'] for e in bad]} do not give their G0-X item 8 counts "
              f"({_some(bad[0]['differences'])})", "raster_counts", bad[0]["scene"], scenes=[e["scene"] for e in bad])
    return EXIT_OK, ctx.log.write_summary("x_phase2 check --rasters", [
        f"{len(entries)} T scene(s) decoded; every item 8 number equals the G0-X log"])


def run_env(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    ctx.log.append_event(xrun.make_record("p2_env", before=ctx.args.before, machine=ctx.env["machine"],
                                          macos=ctx.env["macos"], python=ctx.env["python"], environment=ctx.env))
    return EXIT_OK, f"x_phase2 env: the environment before the {ctx.args.before} step is logged (p2_env)"


# ------------------------------------------------------------------ sets


def _write_or_match(ctx: Ctx, key: Tuple[str, ...], rec: Mapping[str, object], *,
                    supersede: Optional[xrun.Rerun] = None) -> None:
    """write_once; a record that an earlier run of the same step wrote is kept when it equals the recomputation
    (xp2run.strip_volatile, and the environment, which stays that of the run that wrote it) and is the stop
    resume_mismatch when not. Only a supersede under a new gate report replaces it (the old one goes to "reruns")."""
    def content(r: Mapping[str, object]) -> dict:
        return {k: v for k, v in xp2run.strip_volatile(r).items() if k != "environment"}

    old = ctx.log.get(*key)
    if old is None or (supersede is not None and old.get("gate_report_sha256") != ctx.gate_sha):
        ctx.log.write_once(key, rec, rerun=supersede if old is not None else None)
    elif content(old) != content(xrun.jsonable(rec)):
        _stop(f"{'.'.join(key)}: the record of an earlier run differs from the recomputation", "resume_mismatch",
              key[1] if len(key) > 1 else None, key=list(key))


def _sealed_caches(ctx: Ctx, sid: str, kinds: Sequence[str]) -> Dict[str, tuple]:
    """{kind: (arrays, meta, sha256)} of sealed phase-1 caches of a D scene. Before a file is read its SHA-256 must be
    that of its pass-A or pass-B record and of the verification of stage all."""
    recs = {k: r for g in ("pass_a", "pass_b")
            for k, r in (((ctx.phase1.get(g) or {}).get(sid) or {}).get("caches") or {}).items()}
    files = x_cachelist.latest_verification(ctx.phase1)[1]["cache_hashes"]["files"]
    reader = xphase1.FolderReader(cache_root=xrun.cache_root(None), quicklook_root=xrun.quicklook_root(None))
    out = {}
    for kind in kinds:
        name = xphase1.scene_cache_name(sid, kind)
        sha = reader.sha256(name) if reader.exists(name) else None
        if sha is None or not sha == (recs.get(kind) or {}).get("sha256") == files.get(name):
            _stop(f"{name}: the SHA-256 differs from its phase-1 record or verification", "phase1_cache_changed", sid,
                  file=name)
        arrays, meta = reader.load_npz(name)
        out[kind] = (arrays, {k: v for k, v in meta.items() if k != "provenance"}, sha)
    return out


def _footprint(sid: str, logged: Optional[Mapping[str, object]], footprint, region: str, reason: str) -> List[float]:
    """The footprint of one scene, equal to its G0-X item 8 record with the region (exactly, as phase 1 compares)."""
    fp, rec = [float(x) for x in footprint], logged or {}
    if [rec.get("footprint"), rec.get("region")] != [fp, region]:
        _stop(f"{sid}: the footprint or region differs from G0-X item 8", reason, sid,
              record=[rec.get("footprint"), rec.get("region")], now=[fp, region])
    return fp


def run_sets(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    results = {s: r for order in (ctx.v_order, ctx.p_order) for s, r in xphase2.results_of(ctx.states, order).items()}
    fs = x_draw.final_sets(ctx.expected, results, d_size=x_g0x.D_SIZE, t_size=x_g0x.T_SIZE,
                           timing_size=rule_v3.TIMING_SIZE, t_min=x_g0x.T_MIN,
                           t_cut=ctx.t_end == "cut under contingent C-X2")
    try:
        sets = xphase2.t_sets(fs, ctx.t, ctx.t_end, ctx.phase1["d_sets"])
    except xphase1.Disagreement as e:
        _stop(f"{e} ({_some(_differences(e.differences))})", e.differences[0]["category"], differences=e.differences)
    _require_check(ctx)
    item8_d = x_g0x.item8_details_of(x_holds.default_log(x_holds.VALIDATION), ctx.d)
    fp_d, fp_t = {}, {}
    for sid in ctx.d:
        arrays, meta, _ = _sealed_caches(ctx, sid, ("geometry",))["geometry"]
        fp_d[sid] = _footprint(sid, item8_d.get(sid), arrays["footprint"], meta["region"], "footprint_d")
    for sid in ctx.t:
        try:
            geom = _open_scene(ctx, sid)[2]
        except RasterProblem as e:
            _stop(f"{sid}: the headers of the T scene cannot be read ({xrun.scrub_text(str(e))}; see x_phase2.py check "
                  f"--rasters)", "footprint_t", sid)
        fp = xview3.scene_footprint(geom)
        fp_t[sid] = _footprint(sid, ctx.item8_t[sid], fp, xview3.scene_region(fp), "footprint_t")
    loc = xphase2.locations(fp_d, fp_t, iou=rule_v3.LOCATION_IOU, max_locations=rule_v3.MAX_LOCATIONS)
    if loc["n_locations"] > loc["max"]:
        _stop(f"D and T cover {loc['n_locations']} locations, more than {loc['max']} (rule section 1)",
              "locations_over_50", n_locations=loc["n_locations"], max=loc["max"])
    _write_or_match(ctx, ("t_sets",), xrun.make_record(
        "t_sets", **sets, results_digest=x_cachelist.record_sha256(results), draw_sha256=ctx.draw_sha256,
        manifest_sha256=ctx.manifest_sha256, source="x_draw.final_sets", gate_report_sha256=ctx.gate_sha,
        environment=ctx.env))
    _write_or_match(ctx, ("locations",), xrun.make_record("locations", **loc, gate_report_sha256=ctx.gate_sha))
    return EXIT_OK, ctx.log.write_summary("x_phase2 sets", [
        f"T: {sets['T_size']} scenes ({sets['T_end']}); timing subset {len(sets['timing'])}; D1 {len(sets['D1'])}, D2 "
        f"{len(sets['D2'])}",
        f"{loc['n_locations']} locations over D and T (at most {loc['max']}), {len(loc['shared'])} shared; scenes per "
        f"region {loc['scenes_per_region']}"])


# ------------------------------------------------------------------ the caches of one scene


def _scene_mode(ctx: Ctx, group: str, order: Sequence[str]) -> Optional[xrun.Rerun]:
    """The single-scene recompute mode (--scene ID --supersede --reason TEXT --fix REF): its Rerun, or None in the
    normal mode. Refused unless the four options come together, the scene is one of ``order`` and, if it has a record
    of ``group``, the gate report changed since (A6, A7)."""
    a = ctx.args
    if a.scene is None and not a.supersede and a.reason is None and a.fix is None:
        return None
    if a.scene is None or not a.supersede or not a.reason or not a.fix:
        raise xrun.RunRefused("the single-scene recompute mode needs --scene ID --supersede --reason TEXT --fix REF "
                              "together (A7)")
    if a.scene not in order:
        raise xrun.RunRefused(f"--scene {a.scene} is not a scene of {a.cmd}")
    rerun = _reason_fix(a, "the single-scene recompute mode")
    old = ctx.log.get(group, a.scene)
    if old is not None and old.get("gate_report_sha256") == ctx.gate_sha:
        raise xrun.RunRefused(f"{a.scene}: the gate report is unchanged since its {group} record, so no logged "
                              f"implementation fix has run (A6, A7); for a cache damaged on disk while no code "
                              f"changed: ask the author, then run the synthetic tests again and give this command "
                              f"again")
    folder = GROUPS[group][1](None, generation=0) / a.scene
    if folder.is_dir() and xrun.is_read_only(folder):
        raise xrun.RunRefused(f"the folder {folder.parent.parent.name}/{folder.parent.name}/{a.scene} is read-only: a "
                              f"seal-t ended before its record. Without a fix run seal-t again; to replace the caches "
                              f"give the folder its write bit back (chmod u+w) and give this command again")
    return rerun


def _writer_checks(ctx: Ctx, group: str, order: Sequence[str]) -> Optional[xrun.Rerun]:
    """The refusals of the commands of WRITERS before their work: no check, sealed or labels read, and the recompute
    mode, whose Rerun is returned."""
    _require_check(ctx)
    _require_open(ctx)
    return _scene_mode(ctx, group, order)


def _targets(ctx: Ctx, group: str, order: Sequence[str], generation: int, supersede: Optional[xrun.Rerun]) -> List[str]:
    """The scene of the recompute mode, or the scenes without a record of the generation (resume)."""
    if supersede is not None:
        return [ctx.args.scene]
    key = x_tcachelist.gen_key(group, generation)
    return [s for s in order if ctx.log.get(key, s) is None]


def _write_caches(ctx: Ctx, group: str, sid: str, built: Mapping[str, tuple], *, generation: int,
                  supersede: Optional[xrun.Rerun], disk: Mapping[str, object]) -> Tuple[Dict[str, dict], dict]:
    """The caches of one scene under the root of its group and generation, with the provenance of their kind, each after
    the 60 GiB check; with ``supersede`` the old files go to the Trash first. A file that an interrupted run wrote
    is kept when it is identical. Refused before all that when the code on disk, which the provenance names, is not the
    one of the start of this run. Returns the record fields caches and disk."""
    kinds, root_of, name_of = GROUPS[group]
    root = root_of(None, generation=generation)
    paths = {k: root / sid / f"{k}.npz" for k in kinds}
    names = {k: name_of(sid, k, generation) for k in kinds}
    made_by = {k: xp2run.p2_provenance(k, gate_report_sha256=ctx.gate_sha) for k in kinds}
    edited = sorted({m for p in made_by.values() for m, sha in p["modules"].items() if sha != ctx.modules[m]})
    if edited:
        raise xrun.RunRefused(f"{', '.join(edited)} changed while this step ran: the caches of {sid} would name code "
                              f"that did not make them; nothing of the scene is written. Run the synthetic tests, then "
                              f"give the command again")
    if supersede is not None:
        for k in kinds:
            if os.path.lexists(xrun.guard_path(paths[k], "cache file")):
                xrun.supersede_file(paths[k], supersede=True, reason=supersede.reason, fix=supersede.fix,
                                    record_name=names[k], log=ctx.log, scene=sid)
    caches, pre = {}, {}
    for k in kinds:
        arrays, meta = built[k]
        pre[k] = _guard_numbers(xrun.pre_write_check(root, _planned(arrays, meta), step=f"{ctx.args.cmd} {sid} {k}"))
        try:
            out = xrun.write_cache_npz(paths[k], arrays, meta, record_name=names[k], identical_ok=supersede is None,
                                       provenance=made_by[k])
        except xrun.RunRefused as e:
            raise type(e)(f"{sid}: {e}") from None
        caches[k] = {"path": out["file"], "sha256": out["sha256"]}
    return caches, {"start": _guard_numbers(disk), "pre_write": pre}


def _write_scene_record(ctx: Ctx, group: str, kind: str, sid: str, *, generation: int, rerun: Optional[Mapping],
                        supersede: Optional[xrun.Rerun], **fields) -> dict:
    """The write-once record that ends a scene; from generation 1 on it holds the rerun field of sheet S3 R4."""
    key = (x_tcachelist.gen_key(group, generation), sid)
    extra = {"rerun": dict(rerun)} if generation else {}
    rec = xrun.make_record(kind, scene=sid, generation=generation, gate_report_sha256=ctx.gate_sha, environment=ctx.env,
                           **fields, **extra)
    ctx.log.write_once(key, rec, rerun=supersede if ctx.log.get(*key) is not None else None)
    return rec


# ------------------------------------------------------------------ pass-t


def _members(ctx: Ctx, archive: Path, targets: Sequence[str]) -> Dict[str, Optional[List[np.ndarray]]]:
    """The shoreline members of the target scenes, read in one pass from the archive that G0-X item 9 recorded: any
    other file is a refusal before it is parsed (DEC22 item 13), a file that changed while it was read, or is gone or
    unreadable afterwards, the stop item9. The gate admits the path, then both checks hash it with
    x_cachelist.sha256_file (xrun.sha256_file refuses every path under the real data root)."""
    ctx.gate.check(archive)
    problem = x_g0x.item9_bound_problem(ctx.t_log, "shoreline", T_SPLIT, archive)
    if problem:
        raise xrun.RunRefused(problem)
    sha = x_g0x.latest_item9(ctx.t_log, "shoreline", T_SPLIT)["details"]["sha256"]
    members = xview3.read_contour_members(archive, targets, gate=ctx.gate)
    problem = x_g0x.item9_bound_problem(ctx.t_log, "shoreline", T_SPLIT, archive)
    if problem:
        _stop(f"the public shoreline archive changed while it was read ({problem})", "item9")
    entries = [{"scene": s, "present": c is not None, "n_contours": None if c is None else len(c),
                "n_vertices": None if c is None else int(xmask.contour_vertices_xy(c).shape[0])}
               for s, c in members.items()]
    ctx.log.append_event(xrun.make_record("member_log", step=ctx.args.cmd, archive=archive.name, sha256=sha,
                                          scenes=entries, n_missing=sum(1 for e in entries if not e["present"])))
    return members


def _compute(ctx: Ctx, sid: str, contours: List[np.ndarray], *, strip: bool) -> "xp2cache.TCompute":
    """Steps 1 to 10 for one scene: headers, the grid of item 8, then xp2cache.pass_t_compute; a raster that cannot be
    read and the two item 7 stops of DEVIATIONS entry 21 become stops."""
    try:
        files, infos, geom = _open_scene(ctx, sid)
        logged = ctx.item8_t[sid].get("n_cells")
        if logged != geom.R * geom.C:
            _stop(f"{sid}: R x C = {geom.R * geom.C} differs from the G0-X item 8 n_cells {logged}", "item8_grid", sid,
                  record=logged, now=geom.R * geom.C)
        return xp2cache.pass_t_compute(files, infos, geom, contours, gate=ctx.gate, vv_only=_c1(ctx)["vv_only"],
                                       strip=strip)
    except xmask.CrsUndecided as e:  # a ValueError: before the item 7 ValueError
        _stop(f"{sid}: the CRS of bathymetry.tif cannot be decided ({e}; DEVIATIONS entry 21)", "item7_crs_undecided",
              sid)
    except (xroot.DataAccessRefused, xrun.ProjectPathRefused):
        raise
    except (RasterProblem, geotiff.TiffFormatError, geotiff.UnsupportedTiffError, OSError) as e:
        _stop(f"{sid}: a raster of the T scene cannot be read ({xrun.scrub_text(f'{type(e).__name__}: {e}')}); run "
              f"x_phase2.py check --rasters --scene {sid} for the record that a re-stream needs (check --rasters "
              f"decodes VV and VH alone: if it passes, another file is broken; move the scene folder away and run it "
              f"then)",
              "raster_counts", sid)
    except ValueError as e:
        if not str(e).startswith("G0-X item 7 stops"):
            raise
        _stop(f"{sid}: {e} (DEVIATIONS entry 21)", "item7_stops", sid)


def _item7_state(ctx: Ctx, sid: str) -> Mapping[str, object]:
    """The decided G0-X item 7 record of a T scene; any other state is a stop (QA10)."""
    logged = xphase1.g0x_item(ctx.g0x_t["scenes"][sid], 7)
    try:
        state = xphase1.item7_state(logged)
    except ValueError as e:
        state = str(e)
    if state != "decided":
        _stop(f"{sid}: G0-X item 7 is not decided ({state})", "item7_state", sid, state=state)
    return logged


def _compare(ctx: Ctx, sid: str, tc: "xp2cache.TCompute", logged7: Mapping[str, object], built: Mapping[str, tuple],
             loc: Mapping[str, object]) -> None:
    """The recomputed scene against G0-X item 8 and item 7 and the locations record: every difference is a stop, before
    anything is written (A5). ``_compute`` has compared the cell grid."""
    diffs8 = xphase1.item8_compare(ctx.item8_t[sid], xphase1.item8_recompute(tc.value_counts, tc.geom, tc.validity))
    units, place8 = ([d for d in diffs8 if d["category"] in c] for c in (("validity",), ("footprint", "region")))
    for reason, what, hit in (("item8_value_counts", "the decode value counts",
                               [d for d in diffs8 if d not in units and d not in place8]),
                              ("item8_units", "the units", units)):
        if hit:
            _stop(f"{sid}: {what} differ from G0-X item 8 ({_some(_differences(hit))})", reason, sid, differences=hit)
    diffs7 = xphase1.item7_compare(logged7, tc.rec7)
    if diffs7:
        _stop(f"{sid}: item 7 recomputed differs from G0-X ({_some(_differences(diffs7))})", "item7", sid,
              differences=diffs7)
    here = [[float(x) for x in built["geometry"][0]["footprint"]], built["geometry"][1]["region"]]
    place = [loc["footprint_of"].get(sid), loc["region_of"].get(sid)]
    if place8 or here != place:
        _stop(f"{sid}: the footprint or region differs from G0-X item 8 or from the locations record",
              "item8_footprint_region", sid, item8=place8, locations=place, now=here)


def _pass_t_scene(ctx: Ctx, sid: str, contours: Optional[List[np.ndarray]], loc: Mapping[str, object], *,
                  disk: Mapping[str, object], generation: int = 0, rerun: Optional[Mapping[str, object]] = None,
                  supersede: Optional[xrun.Rerun] = None) -> dict:
    log, key = ctx.log, (x_tcachelist.gen_key("t_item8_completion", generation), sid)
    if contours is None:
        _stop(f"{sid}: the public shoreline archive has no member {xview3.contour_file_name(sid)} (D1)",
              "shoreline_member_missing", sid)
    logged7 = _item7_state(ctx, sid)
    strip = sid == ctx.t[0] and not _events(log, "strip_check")  # once, whatever run computes the first scene
    tc = _compute(ctx, sid, contours, strip=strip)
    built = xp2cache.pass_t_caches(tc)
    _compare(ctx, sid, tc, logged7, built, loc)
    units = tc.validity.unit_mask
    try:
        completion = xphase2.t_item8_completion(sid, built["landmask"], units, tc.cells[rule_v3.CELL_PX].ak,
                                                tc.cells[rule_v3.CELL_PX].no_sea, generation=generation)
    except ValueError as e:
        _stop(f"{sid}: the item 8 completion does not hold ({e})", "item8_units", sid)
    verdict = {"cx3": bool(tc.rec7.cx3), "cx3_reason": tc.rec7.cx3_reason, "official_status": tc.rec7.official_status}
    old = log.get("pass_t", sid) if supersede is not None else None
    if old is not None:
        changed = [f for f in PASS_T_VERDICT_FIELDS if old.get(f) != verdict[f]]
        if changed:
            _stop(f"{sid}: the recompute changes {changed} of the pass-t record; nothing was replaced",
                  "changed_on_rerun", sid, fields=changed, previous={f: old.get(f) for f in changed},
                  new={f: verdict[f] for f in changed})
    caches, disk_fields = _write_caches(ctx, "pass_t", sid, built, generation=generation, supersede=supersede,
                                        disk=disk)
    _write_or_match(ctx, key, xrun.make_record("t_item8_completion", **completion, gate_report_sha256=ctx.gate_sha),
                    supersede=supersede)
    if strip:
        log.append_event(xrun.make_record(
            "strip_check", scene=sid, gate_report_sha256=ctx.gate_sha,
            **xphase1.strip_check(tc.bmax, tc.strip_bmax, strip_rows=xp2cache.STRIP_CHECK_ROWS)))
    return _write_scene_record(
        ctx, "pass_t", "pass_t_scene", sid, generation=generation, rerun=rerun, supersede=supersede,
        t_index=ctx.t.index(sid), **verdict, item7={"state": "decided", "compared": True},
        member=xp1cache.member_entry(sid, True, contours, tc.geom), n_cells=int(tc.geom.R * tc.geom.C),
        n_units=int(np.count_nonzero(units)), region=built["geometry"][1]["region"],
        footprint=[float(x) for x in built["geometry"][0]["footprint"]], land_blocks_V1=int(tc.mask.n_land),
        item8_masks=built["landmask"][1]["item8_masks"], caches=caches,
        seconds=round(float(sum(tc.seconds.values())), 3), disk=disk_fields)


def _pass_t(ctx: Ctx, archive: Path, *, generation: int = 0, rerun: Optional[Mapping[str, object]] = None,
            supersede: Optional[xrun.Rerun] = None) -> List[str]:
    """Every T scene without a record of the generation, in T order (the one scene of the recompute mode with
    ``supersede``). rerun calls it with its generation k >= 1 and ``rerun`` = {trigger, fix, approved, reason}, the
    field that every record of the generation holds; the T state must have been read and the caller's own refusals made.
    Returns the summary lines."""
    loc = _pass_t_ready(ctx)
    targets = _targets(ctx, "pass_t", ctx.t, generation, supersede)
    lines: List[str] = []
    if targets:
        disk = xrun.start_guard(xp2run.t_cache_root(None, generation=generation), len(targets) * PASS_T_SCENE_PLANNED,
                                step=ctx.args.cmd)
        members = _members(ctx, archive, targets)
        lines.append(f"{len(targets)} T scene(s) to do; {disk['free_gib']} GiB free; the shoreline archive is the one "
                     f"of G0-X item 9")
        for sid in targets:
            rec = _pass_t_scene(ctx, sid, members[sid], loc, disk=disk, generation=generation, rerun=rerun,
                                supersede=supersede)
            lines.append(f"  {sid}: C-X3 {rec['cx3_reason'] if rec['cx3'] else 'no'}; official land "
                         f"{rec['official_status']}; {rec['n_units']} units; {rec['seconds']} s")
    left = _targets(ctx, "pass_t", ctx.t, generation, None)
    lines.append(f"pass-t done for {len(ctx.t) - len(left)} of {len(ctx.t)} T scenes (generation {generation})")
    if any(e.get("possible_implementation_error") for e in _events(ctx.log, "strip_check")):
        lines.append("the strip check of the first T scene differs by more than its threshold (log only: see the "
                     "strip_check event)")
    return lines


def run_pass_t(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    covered = _d_producers_unchanged(ctx)
    _pass_t_ready(ctx)
    supersede = _writer_checks(ctx, "pass_t", ctx.t)
    if ctx.args.shoreline is None:
        raise xrun.RunRefused("--shoreline (the public shoreline archive under the data root) is required")
    return EXIT_OK, ctx.log.write_summary("x_phase2 pass-t", covered + _pass_t(ctx, ctx.args.shoreline,
                                                                               supersede=supersede))


# ------------------------------------------------------------------ d-cells


def _d_cells_scene(ctx: Ctx, sid: str, *, disk: Mapping[str, object], generation: int = 0,
                   rerun: Optional[Mapping[str, object]] = None, supersede: Optional[xrun.Rerun] = None) -> dict:
    t0 = time.perf_counter()
    sealed = _sealed_caches(ctx, sid, (*xp2cache.D_CELL_INPUT_KINDS, "cfar_cells"))
    geom = xp1cache.geometry_from_cache(*sealed["geometry"][:2])
    N = xp1cache.validity_from_cache(sealed["validity"][0]).N
    L = xp1cache.landmasks_from_cache(*sealed["landmask"][:2])[xp2cache.CHOSEN]
    bmax = xp1cache.bmax_from_cache(sealed["bmax"][0])
    anchor = xp1cache.cfar_cells_cache(geom, xp2cache.anchor_800(geom, bmax, L, N), variant=xp2cache.CHOSEN)
    if xp1cache.npz_bytes(*anchor) != xp1cache.npz_bytes(*sealed["cfar_cells"][:2]):
        _stop(f"{sid}: the 800 px cells from the sealed inputs differ from the sealed cfar_cells cache",
              "d_cells_anchor", sid)
    inputs = {k: sealed[k][2] for k in xp2cache.D_CELL_INPUT_KINDS}
    built = {f"cfar_cells_{c}": xp2cache.fine_cells_cache(geom, cf, cell=c, inputs=inputs)
             for c, cf in xp2cache.d_cells_compute(geom, bmax, L, N).items()}
    seconds = round(time.perf_counter() - t0, 3)
    caches, _ = _write_caches(ctx, "d_cells", sid, built, generation=generation, supersede=supersede, disk=disk)
    return _write_scene_record(
        ctx, "d_cells", "d_cells_scene", sid, generation=generation, rerun=rerun, supersede=supersede, inputs=inputs,
        caches=caches, seconds=seconds,
        anchor_check={"ok": True, "verification_index": x_cachelist.latest_verification(ctx.phase1)[0]})


def _d_cells(ctx: Ctx, *, generation: int = 0, rerun: Optional[Mapping[str, object]] = None,
             supersede: Optional[xrun.Rerun] = None) -> List[str]:
    """Every D scene without a record of the generation, in D order; the arguments are those of ``_pass_t``."""
    targets = _targets(ctx, "d_cells", ctx.d, generation, supersede)
    if targets:
        disk = xrun.start_guard(xp2run.d_cells_root(None, generation=generation), len(targets) * D_CELLS_SCENE_PLANNED,
                                step=ctx.args.cmd)
        for sid in targets:
            _d_cells_scene(ctx, sid, disk=disk, generation=generation, rerun=rerun, supersede=supersede)
    left = _targets(ctx, "d_cells", ctx.d, generation, None)
    return [f"{len(targets)} D scene(s) computed from the sealed phase-1 caches",
            f"d-cells done for {len(ctx.d) - len(left)} of {len(ctx.d)} D scenes (generation {generation})"]


def run_d_cells(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    covered = _d_producers_unchanged(ctx)
    supersede = _writer_checks(ctx, "d_cells", ctx.d)
    return EXIT_OK, ctx.log.write_summary("x_phase2 d-cells", covered + _d_cells(ctx, supersede=supersede))


# ------------------------------------------------------------------ scls-t, detect-t and sdet-t (P2-06, DEC25)


@contextmanager
def _mps(step: str, record: Optional[Callable[[dict], object]] = None) -> Iterator[None]:
    """The MPS lock under the run conditions of B9, never waited for: a killed run leaves its lock folder, which looks
    like that of a running job (plan risk 25). Only when the folder is there the refusal says so."""
    try:
        with xnet.mps_session(None, step=step, wait=False, run=COND_RUN, record=record):
            yield
    except xnet.LockUnavailable as e:
        if not os.path.lexists(xnet.mps_lock_path(None)):
            raise
        raise xrun.RunRefused(f"{e}: its folder is there, so another job holds it or a killed run left it; the author "
                              f"decides about the folder") from None


def _pass_facts(raw: "xp2infer.Dets", windows: int) -> dict:
    """What a scene record says about one detector pass, from its raw list; "owned" counts the detections that the
    ownership merge keeps."""
    each = np.unique(raw.cell, return_counts=True)[1]
    return {"windows": windows, "windows_empty": windows - len(each),
            "windows_at_max_det": int((each >= rule_v3.DET_MAX_DET).sum()), "detections": len(raw.conf),
            "owned": len(xp2infer.merge(raw).conf), "max_conf": float(raw.conf.max()) if len(raw.conf) else None}


def _scls(planes: List[np.ndarray], geom, um: np.ndarray, nets: Mapping[str, object]) -> Tuple[dict, dict]:
    """({kind: arrays}, {pass: facts}) of scls-t. The planes are released before the first model runs: it reads the
    compressed cores."""
    store = xp2infer.scene_cores(*planes, geom, um)
    planes.clear()
    return {"scls": {g: xp2infer.scls_grid(net, store, geom, um, device=DEVICE) for g, net in nets.items()}}, {}


def _detect(planes: List[np.ndarray], geom, um: np.ndarray, nets: Mapping[str, object]) -> Tuple[dict, dict]:
    """The same of detect-t: the lists after the ownership merge (rule section 7.4)."""
    arrays, passes = {}, {}
    for kind, margin in DET_MARGINS.items():
        raw = xp2infer.detect_scene(*planes, geom, um, nets[kind], margin=margin)
        own, passes[kind] = xp2infer.merge(raw), _pass_facts(raw, int(np.count_nonzero(um)))
        arrays[kind] = {"unit": own.cell, "box": own.box, "conf": own.conf}
    return arrays, passes


def _sdet(planes: List[np.ndarray], geom, um: np.ndarray, nets: Mapping[str, object]) -> Tuple[dict, dict]:
    """The same of sdet-t: the raw tile lists and the two score grids made from them (rule section 4)."""
    arrays, passes = {}, {}
    for f in rule_v3.DET_FACTORS:
        raw = xp2infer.sdet_scene(*planes, geom, um, nets["sdet"], f)
        arrays |= {f"DET{f}": xp2infer.sdet_grid(raw, um, f), f"tile_{f}": raw.cell, f"box_{f}": raw.box,
                   f"conf_{f}": raw.conf}
        passes[f"tile_{f}"] = _pass_facts(raw, len(xp2infer.tiles_of(um, f)[0]))
    return {"sdet": arrays}, passes


DET_MARGINS = {"det800": rule_v3.ROW1_MARGIN, "det896": rule_v3.WINDOW_MARGIN}  # row 1 (s7.6), rows 2 to 10 (s7.2)
DETECTOR_FILE, = xp2infer.WEIGHTS["sdet"]
#: command -> (record group, record kind, {score grid or cache kind: (weight file of its network, window size of the
#: detector or None for an S-CLS model)}, the passes of one scene)
INFER_STEPS: Dict[str, Tuple[str, str, Dict[str, Tuple[str, Optional[int]]], Callable[..., Tuple[dict, dict]]]] = {
    "scls-t": ("scls_t", "scls_t_scene", {g: (f"x_scls_{tag}.pt", None) for tag, g in xp2infer.CLS_SCREEN.items()},
               _scls),
    "detect-t": ("det_t", "det_t_scene",
                 {k: (DETECTOR_FILE, rule_v3.CELL_PX + 2 * m) for k, m in DET_MARGINS.items()}, _detect),
    "sdet-t": ("sdet_t", "sdet_t_scene", {"sdet": (DETECTOR_FILE, rule_v3.WINDOW_PX)}, _sdet)}


def _networks(ctx: Ctx, wanted: Mapping[str, Tuple[str, Optional[int]]]) -> Tuple[Dict[str, object], Dict[str, str]]:
    """({score grid or cache kind: loaded network}, {weight file: SHA-256}). The SHA-256 is the one that the
    verification of phase 1 recorded; the loader compares the file with it. An S-CLS file must hold the model of its
    name: two files with each other's names would change places without a word."""
    files, nets, shas = x_cachelist.latest_verification(ctx.phase1)[1]["cache_hashes"]["files"], {}, {}
    for name, (file, size) in wanted.items():
        path, shas[file] = xrun.weights_root(None) / file, files[f"weights/{file}"]
        if size is None:
            nets[name] = (WEIGHTS_LOADER or xnet.load_scls_weights)(path, sha256=shas[file], device=DEVICE)
            if xp2infer.CLS_SCREEN.get(nets[name].tag) != name:
                raise RuntimeError(f"{file} holds the model {nets[name].tag!r}, not the one of its name")
        else:
            nets[name] = (DETECTOR_FACTORY or xnet.XDetector)(path, sha256=shas[file], input_size=size, device=DEVICE,
                                                              runs_root=xnet.runs_root())
    return nets, shas


def _pass_t_files(ctx: Ctx, targets: Sequence[str], generation: int) -> None:
    """The geometry and the units of the scenes to do are those that pass-t recorded: otherwise its recompute mode was
    interrupted, or a file is damaged, and the new scores would belong to no recorded scene. In a re-run the recompute
    mode is closed and verify looks at the sealed generation, so only another generation leads on."""
    reader = xphase2.TFolderReader(xp2run.t_cache_root(None, generation=generation),
                                   xp2run.d_cells_root(None, generation=generation), generation=generation)
    for sid in targets:
        caches = ctx.log.get(x_tcachelist.gen_key("pass_t", generation), sid)["caches"]
        for c in (caches["geometry"], caches["validity"]):
            if not reader.exists(c["path"]) or reader.sha256(c["path"]) != c["sha256"]:
                raise xrun.RunRefused(f"{c['path']} is not the file of the pass_t record: " + (
                    "a file of this unfinished re-run is damaged or missing: give rerun again with a new --approved"
                    if generation else f"if pass-t --scene {sid} --supersede was interrupted, give that command again "
                                       f"first; otherwise run x_phase2.py verify"))


def _infer_scene(ctx: Ctx, cmd: str, sid: str, nets: Mapping[str, object], weights: Mapping[str, str], *,
                 disk: Mapping[str, object], generation: int, rerun: Optional[Mapping[str, object]],
                 supersede: Optional[xrun.Rerun]) -> dict:
    """One scene of a learned step: a fresh decode equal to G0-X item 8, every cache of the step in memory, then the
    files, then the record. The units are those of this decode; verify compares them with the validity cache."""
    t0, (group, kind, _, compute) = time.perf_counter(), INFER_STEPS[cmd]
    dec, geom, validity, found, _ = _decode_checked(ctx, sid)
    if found:
        _stop(f"{sid}: the rasters do not give their G0-X item 8 counts ({_some(found)}); run x_phase2.py check "
              f"--rasters --scene {sid} for the record that a re-stream needs", "raster_counts", sid)
    um, planes = validity.unit_mask, [dec.vv, dec.vh]
    del dec
    arrays, passes = compute(planes, geom, um, nets)
    built = {k: xp2infer.infer_cache(k, geom, um, a, weights) for k, a in arrays.items()}
    grids = {g: [float(a[g][um].min()), float(a[g][um].max())] if um.any() else None
             for k, a in arrays.items() for g in xp2infer.GRIDS[k]}
    seconds = round(time.perf_counter() - t0, 3)
    try:
        caches, disk_fields = _write_caches(ctx, group, sid, built, generation=generation, supersede=supersede,
                                            disk=disk)
    except xrun.WriteOnceRefused as e:  # an interrupted run left a file without a record, and this result differs
        raise xrun.RunRefused(f"{e}: " + ("give rerun again with a new --approved" if generation else
                              "give the command again with --scene ID --supersede --reason TEXT --fix REF")) from None
    rec = _write_scene_record(ctx, group, kind, sid, generation=generation, rerun=rerun, supersede=supersede,
                              weights=weights, units=int(np.count_nonzero(um)), grids=grids, passes=passes,
                              caches=caches, seconds=seconds, mps=xp2run.mps_facts(DEVICE), disk=disk_fields)
    xp2run.mps_empty_cache(DEVICE)
    return rec


def _infer(ctx: Ctx, cmd: str, *, generation: int = 0, rerun: Optional[Mapping[str, object]] = None,
           supersede: Optional[xrun.Rerun] = None) -> List[str]:
    """Every T scene without a record of the learned step ``cmd``, in T order; the arguments are those of ``_pass_t``.
    The networks are loaded once, after the MPS limits and the offline state of Ultralytics are set. Under the lock
    the records are read again: an equal command may have ended since the checks, and what it made is not replaced."""
    group, _, wanted, _ = INFER_STEPS[cmd]
    missing = _targets(ctx, "pass_t", ctx.t, generation, None)
    if missing:
        raise xrun.RunRefused(f"{len(missing)} T scene(s) have no pass_t record of generation {generation} "
                              f"({_some(missing)}): run x_phase2.py pass-t to its end first")
    targets, lines = _targets(ctx, group, ctx.t, generation, supersede), []
    if targets:
        _pass_t_files(ctx, targets, generation)
        disk = xrun.start_guard(xp2run.t_cache_root(None, generation=generation), len(targets) * INFER_SCENE_PLANNED,
                                step=ctx.args.cmd)
        os.environ.update(xp2run.MPS_LIMITS)
        if any(size is not None for _, size in wanted.values()):
            xnet.offline_env()
        with _mps(cmd, ctx.log.append_event), xnet.network_guard():
            if supersede is not None:
                _scene_mode(ctx, group, ctx.t)
            elif _targets(ctx, group, ctx.t, generation, None) != targets:
                raise xrun.RunRefused(f"another x_phase2.py command has written {group} records since the checks of "
                                      f"this one: give the command again")
            nets, weights = _networks(ctx, wanted)
            xp2run.mps_ready(DEVICE)
            for sid in targets:
                ctx.end["at"] = {"scene": sid, "step": cmd}
                try:
                    rec = _infer_scene(ctx, cmd, sid, nets, weights, disk=disk, generation=generation, rerun=rerun,
                                       supersede=supersede)
                except xrun.RunStop as e:  # a stop of the library knows no scene
                    e.record_fields.setdefault("scene", sid)
                    raise
                del ctx.end["at"]  # not in a finally block: an end record is written after the exception left here
                lines.append(f"  {sid}: {rec['units']} units; {rec['seconds']} s" + "".join(
                    f"; {n}: {p['detections']} detections, {p['windows_at_max_det']} of {p['windows']} windows at "
                    f"{rule_v3.DET_MAX_DET}" for n, p in rec["passes"].items()))
    left = _targets(ctx, group, ctx.t, generation, None)
    return [*lines, f"{cmd} done for {len(ctx.t) - len(left)} of {len(ctx.t)} T scenes (generation {generation})"]


def run_infer(ctx: Ctx) -> Tuple[int, str]:
    cmd = ctx.args.cmd
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    covered = _d_producers_unchanged(ctx)
    _pass_t_ready(ctx)
    supersede = _writer_checks(ctx, INFER_STEPS[cmd][0], ctx.t)
    return EXIT_OK, ctx.log.write_summary(f"x_phase2 {cmd}", covered + _infer(ctx, cmd, supersede=supersede))


# ------------------------------------------------------------------ verify


def _seal_of(section: Mapping[str, object], generation: int) -> Optional[Tuple[int, dict]]:
    """(event index, record) of the latest t_read_only when it seals this generation, else None."""
    found = x_tcachelist.latest_t_read_only(section)
    return found if found is not None and found[1].get("generation") == generation else None


def _hash_block(ctx: Ctx, generation: int, stage: str) -> Tuple[dict, List[str]]:
    """The cache_hashes block of section 20.7 of the caches and records as they are now, and the listed names that
    cannot be hashed (missing, or no regular file)."""
    args = {"t_order": ctx.t, "d_order": ctx.d, "generation": generation}
    project, section, bad = xp2run.cache_project(), ctx.log.read(), []
    block: dict = {"list_id": x_tcachelist.T_LIST_ID, "args": args, "files": {}, "folders": {}, "records": {}}
    for e in x_tcachelist.t_entries(args, stage=stage):
        path = project.joinpath(*e.path.split("/"))
        try:
            if e.form == "log_key":
                block["records"][e.key] = x_cachelist.record_sha256(x_tcachelist._resolve(section, e.key))
            elif e.form == "folder":
                n, sha = x_cachelist.folder_digest(path)
                block["folders"][e.path] = {"n_files": n, "sha256": sha}
            else:
                block["files"][e.path] = x_cachelist.sha256_file(path)
        except (OSError, ValueError):
            bad.append(e.path)
    return block, bad


def _verify_caches(ctx: Ctx, generation: int, stage: str) -> dict:
    """xphase2.verify_t over the caches of one generation and the sealed phase-1 caches of D."""
    return xphase2.verify_t(
        xphase2.TFolderReader(xp2run.t_cache_root(None, generation=generation),
                              xp2run.d_cells_root(None, generation=generation), generation=generation),
        xphase1.FolderReader(cache_root=xrun.cache_root(None), quicklook_root=xrun.quicklook_root(None)),
        ctx.log.read(), stage=stage, t_order=ctx.t, d_order=ctx.d, generation=generation, item8_t=ctx.item8_t,
        current_modules=xrun.module_hashes(xp2run.INFER_PRODUCERS))


def _verify_sealed(ctx: Ctx, generation: int, stage: str, labels_read: bool) -> List[str]:
    """verify of an intact seal (DEC23 item 8, sheet S3 R5): no t_verification event, which would spoil it. A listed
    file that changed, is missing or is writable again is the stop cache_changed_after_verification, any other problem
    the stop verification_failed; a producing module that changed since is only named."""
    changed = x_tcachelist.t_seal_problems(xp2run.cache_project(), ctx.log.read(), t_order=ctx.t, d_order=ctx.d)
    if changed:
        _stop(f"the sealed T caches of generation {generation} changed ({_some(changed)})",
              "cache_changed_after_verification", problems=changed)
    out = _verify_caches(ctx, generation, stage)
    if out["problems"]:
        _stop(f"verify --stage {stage} of the sealed generation {generation}: {out['n_problems']} problem(s) "
              f"({_some(out['problems'])})", "verification_failed", n_problems=out["n_problems"],
              problems=out["problems"][:MAX_PROBLEMS])
    lines = [f"generation {generation} is as sealed: {out['n_files']} files; no t_verification record is written once "
             f"the seal stands"]
    if out["stale"]:
        lines.append(f"changed since the caches were made: {', '.join(out['stale'])}")
        if set(out["stale"]) <= set(xphase2.LABEL_TOOL_FILES):
            lines.append(LABEL_TOOL_ROUTE)
        else:
            lines.append("the sealed caches are still those of the old code: a fix that changes them needs x_phase2.py "
                         "rerun")
            of_d = [m for m in out["stale"] if m not in xphase2.LABEL_TOOL_FILES
                    and any(m in getattr(xrun, n) for n in D_PRODUCER_LISTS)]
            if of_d:
                lines.append(f"{', '.join(of_d)} made the phase-1 caches of D: rerun is the stop d_producer_changed "
                             f"(DEC22 item 3) {D_PRODUCER_ROUTE}")
            lines.append("a change that leaves them valid " + (
                "is taken back or needs x_phase2.py rerun too: no second seal once the public labels were read (DEC23 "
                "item 8)" if labels_read else
                "needs x_phase2.py stale-reason, then verify and seal-t again (not once the public labels are read)"))
    return lines


def run_verify(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    log, stage, state = ctx.log, ctx.args.stage, _t_state(ctx)
    k, title = state.generation, "x_phase2 verify"
    if state.seal_intact:
        return EXIT_OK, log.write_summary(title, _verify_sealed(ctx, k, stage, state.labels_read))
    _require_check(ctx)
    if state.labels_read and _seal_of(log.read(), k):
        raise xrun.RunRefused(f"the seal of generation {k} no longer holds and the public labels were read: only "
                              f"x_phase2.py rerun helps (DEC23 item 8)")
    missing = [f"{group} {s}" for group in x_tcachelist.STAGE_GROUPS[stage] if group in GROUPS
               for s in _targets(ctx, group, ctx.d if group == "d_cells" else ctx.t, k, None)]
    if missing:
        raise xrun.RunRefused(f"{len(missing)} scene record(s) of generation {k} are missing ({_some(missing)}): run "
                              f"the steps that make them to their end first ({WRITERS})")
    block, bad = _hash_block(ctx, k, stage)
    out = _verify_caches(ctx, k, stage)
    problems = [f"{n}: cannot be hashed" for n in bad] + out["problems"]
    problems += [f"{m}: changed since the caches were made and no logged reason covers it (A7)" for m in out["stale"]]
    if _hash_block(ctx, k, stage) != (block, bad):
        problems.append("a listed cache or record changed during the verification")
    if _t_state(ctx).seal_intact:
        raise xrun.RunRefused(f"generation {k} was sealed while this verification ran: its record would spoil the seal "
                              f"(DEC23 item 8)")
    log.append_event(xrun.make_record(
        "t_verification", stage=stage, ok=not problems, n_files=out["n_files"], n_files_ok=out["n_files_ok"],
        n_problems=len(problems), problems=problems[:MAX_PROBLEMS], generation=k, gate_report_sha256=ctx.gate_sha,
        environment=ctx.env, **({} if problems else {"cache_hashes": block})))
    if problems:
        _stop(f"verify --stage {stage} of generation {k}: {len(problems)} problem(s) ({_some(problems)})",
              "verification_failed", n_problems=len(problems))
    # at t-pass the learned caches are no strays: only the list of the last stage holds them
    other = _seal_folders(xp2run.cache_project(), block)[2] if stage == x_tcachelist.SEAL_STAGE else []
    return EXIT_OK, log.write_summary(title, [
        f"generation {k}, stage {stage}: {out['n_files_ok']} of {out['n_files']} files pass every check; "
        f"{len(block['records'])} records",
        *([f"{_unlisted_text(other)}: seal-t will refuse; move them away and run verify again"] if other else [])])


# ------------------------------------------------------------------ seal-t


def _sealable(ctx: Ctx) -> Tuple[int, dict, int]:
    """(event index, record) of the verification that a seal of the current generation would name, and the number of the
    last DEVIATIONS entry; every refusal of sheet S3 R6. It reads both logs anew, so asking again just before the
    record is written covers what happened while the modes were changed. The verification is judged by the rules of the
    seal check itself (x_tcachelist._seal_reasons), for the t_read_only that would be written now. The seal ends the
    checks of the T scenes, so G0-X must be decided for each, and its item 7 as pass-t found it: after the labels the
    outcome guard asks the same (QA1 (5)), and no scene could be checked again."""
    ctx.t_log = x_g0x.read_log(ctx.log.path)
    section, state = ctx.log.read(), _t_state(ctx)
    k, sealed = state.generation, _seal_of(section, state.generation)
    if state.seal_intact:
        raise xrun.RunRefused(f"generation {k} is sealed already (phase2 event {state.seal_index})")
    if sealed and state.labels_read:
        raise xrun.RunRefused(f"generation {k} was sealed at phase2 event {sealed[0]} and the public labels were read: "
                              f"no second seal of it, only x_phase2.py rerun helps (DEC23 item 8)")
    found = x_tcachelist.latest_t_verification(section)
    if found is None:
        raise xrun.RunRefused(f"no t_verification record: run x_phase2.py verify --stage {x_tcachelist.SEAL_STAGE} "
                              f"first")
    index, v = found
    files = (v.get("cache_hashes") or {}).get("files") or {}
    seal = {"utc": xguard.utc_now(), "generation": k, "files": {n: {"sha256": h} for n, h in files.items()},
            "verification": {"index": index, "utc": v.get("utc"), "gate_report_sha256": v.get("gate_report_sha256")}}
    events = section["events"]
    reasons = x_tcachelist._seal_reasons(section, events, len(events), seal, tuple(ctx.t), tuple(ctx.d))[0]
    if v.get("gate_report_sha256") != ctx.gate_sha:
        reasons.append("it was made under another gate report")
    if reasons:
        raise xrun.RunRefused(f"the latest t_verification record (phase2 event {index}) does not allow a seal of "
                              f"generation {k} ({_some(reasons)}): run x_phase2.py verify --stage "
                              f"{x_tcachelist.SEAL_STAGE} first")
    undecided = [f"{s}: {p}" for s, p in (
        *xguard.t_item_problems(ctx.t, public_g0x=ctx.g0x_t, outcomes={s: ctx.states[s].outcome() for s in ctx.t}),
        *xguard.cx3_problems(ctx.t, public_g0x=ctx.g0x_t, pass_t=section.get(x_tcachelist.gen_key("pass_t", k))))]
    if undecided:
        raise xrun.RunRefused(f"G0-X changed since pass-t ({_some(undecided)}): run x_g0x.py scenes --split public "
                              f"--scenes ID --shoreline ARCHIVE for each named scene; if it stays, ask the author")
    numbers = x_g0x._deviation_numbers(xp2run.cache_project())
    if not numbers:
        raise xrun.RunRefused("DEVIATIONS.md has no numbered entry: the seal keeps the number of the last one, and a "
                              "later fix is dated by it (DEC22 item 12)")
    return index, v, max(numbers)


def _seal_folders(project: Path, block: Mapping[str, Mapping]) -> Tuple[List[str], List[dict], List[str]]:
    """(the scene folders, then the generation roots; the .DS_Store files in them with their mode, which they keep;
    the other names in them that the list does not hold: seal-t refuses with any)."""
    folders = [*sorted({n.rpartition("/")[0] for n in block["files"]}), *block["folders"]]
    listed, tolerated, other = {*block["files"], *folders}, [], []
    for rel in folders:
        with os.scandir(project.joinpath(*rel.split("/"))) as it:
            for e in sorted(it, key=lambda x: x.name):
                name = f"{rel}/{e.name}"
                if e.name in x_cachelist.SKIPPED_NAMES and e.is_file(follow_symlinks=False):
                    mode = stat.S_IMODE(e.stat(follow_symlinks=False).st_mode)
                    tolerated.append({"name": name, "mode": f"{mode:04o}"})
                elif name not in listed:
                    other.append(name)
    return folders, tolerated, other


def _unlisted_text(names: Sequence[str]) -> str:
    return f"{len(names)} name(s) that the cache list does not hold ({_some(names)})"


def run_seal_t(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx, rehash=False)
    _t_complete(ctx)
    _require_check(ctx)
    index, v, _ = _sealable(ctx)
    k, want, project = v["generation"], v["cache_hashes"], xp2run.cache_project()
    now = _hash_block(ctx, k, v["stage"])[0]
    changed = [n for g in ("files", "records") for n, h in want[g].items() if now[g].get(n) != h]
    if changed:
        _stop(f"{len(changed)} listed cache(s) or record(s) changed since the verification ({_some(changed)})",
              "cache_changed_after_verification", problems=changed[:MAX_PROBLEMS])
    folders, tolerated, other = _seal_folders(project, want)
    if other:
        raise xrun.RunRefused(f"{_unlisted_text(other)}: nothing is sealed")
    if now["folders"] != want["folders"]:
        raise xrun.RunRefused("the cache folders do not hold what the verification found in them: run x_phase2.py "
                              "verify again; nothing is sealed")
    order, modes, already = [*want["files"], *folders], {}, 0
    for n, rel in enumerate(order):
        try:
            done = xrun.make_read_only(project.joinpath(*rel.split("/")))
        except (OSError, ValueError) as e:
            _stop(f"{rel} could not be made read-only ({type(e).__name__}); {n} done, {len(order) - n} left, nothing "
                  f"is restored", "read_only_failed", name=rel, n_done=n, n_left=len(order) - n)
        modes[rel] = {m: done[m] for m in ("mode_before", "mode_after")}
        already += not done["changed"]
    index, v, last = _sealable(ctx)
    ctx.log.append_event(xrun.make_record(
        "t_read_only", tool="x_phase2.py seal-t",
        verification={"index": index, "utc": v["utc"], "gate_report_sha256": v["gate_report_sha256"]}, generation=k,
        files={n: {"sha256": h, **modes[n]} for n, h in v["cache_hashes"]["files"].items()},
        folders={n: modes[n] for n in folders}, tolerated=tolerated, already_read_only=already,
        producer_hashes=xrun.module_hashes(xp2run.INFER_PRODUCERS), deviations_last_entry=last,
        disk={"free_bytes": xrun.free_bytes(xp2run.t_cache_root(None))}, environment=ctx.env,
        gate_report_sha256=ctx.gate_sha))
    return EXIT_OK, ctx.log.write_summary("x_phase2 seal-t", [
        f"generation {k} sealed after the verification at phase2 event {index}: {len(want['files'])} files and "
        f"{len(folders)} folders are read-only ({already} were already); the last DEVIATIONS entry is {last}",
        "only x_phase2.py rerun writes new T and D fine-cell caches from now on"])


# ------------------------------------------------------------------ rerun


def _d_producers_unchanged(ctx: Ctx) -> List[str]:
    """The stop d_producer_changed (QA6, DEC22 item 3) of every step that makes caches, and of check: a producing module
    of the phase-1 caches of D differs from the phase-1 seal, and the rasters of D are gone. The two label-tool files
    alone never stop (DEC23 item 10), and no module does whose change the stale_reason records of phase 1 cover (sheet
    S6 R2'): the lines that are returned name both."""
    found = x_tcachelist._latest(ctx.phase1, "read_only")
    recorded = found[1].get("producer_hashes") if found is not None else None
    if not isinstance(recorded, Mapping) or not recorded:
        raise xrun.RunRefused("the phase1 section holds no read_only record with producer_hashes: nothing says which "
                              "code made the sealed caches of D")
    lists = {n: getattr(xrun, n) for n in D_PRODUCER_LISTS}
    changed = xrun.stale_modules({m: recorded.get(m, "") for files in lists.values() for m in files})
    reasons, covered, left = xrun.stale_reasons_of(ctx.phase1), [], []
    for m in changed:
        try:
            ok = xphase2.covered_in_phase1(m, recorded.get(m, ""), xrun.module_hashes([m])[m], reasons)
        except FileNotFoundError:  # a deleted file
            ok = False
        (covered if ok else left).append(m)
    stops = [m for m in left if m not in xphase2.LABEL_TOOL_FILES]
    if stops:
        _stop(f"{', '.join(stops)} changed since the phase-1 caches of D were sealed (no phase-1 reason covers "
              f"{', '.join(left)}): new caches of T alone would mix two versions, and D would have to be streamed and "
              f"computed again (DEC22 item 3), {D_PRODUCER_ROUTE}",
              "d_producer_changed", changed_modules=changed, d_scenes=ctx.d,
              producer_lists={m: [n for n, files in lists.items() if m in files] for m in changed})
    since = "changed since the phase-1 caches of D were sealed:"
    return [*([f"{', '.join(covered)} {since} output-neutral, covered by stale_reason records of phase 1"] if covered
              else []),
            *([f"{', '.join(left)} {since} the DEVIATIONS entry must say whether that fix changes the phase-1 label "
               f"results and that item7_ancillary, item8_masks and jsonable are unchanged (DEC23 item 10)"] if left
              else [])]


def _after_labels(ctx: Ctx, fix: str, trigger: str) -> List[Tuple[str, str]]:
    """(time, gate report) of the latest public labels record and of every label read ([] while the labels are unread),
    after the refusals that they bring: an item 10 stop has no re-run path (DEC22 item 12); item13 and label_join answer
    the matching stop of the record; and the fix of such a stop, whatever the trigger, is a DEVIATIONS entry of its own,
    later than the last entry at the record and at every read (DEC23 item 2)."""
    rec = (ctx.g0x_t.get("labels") or {}).get(T_SPLIT)
    read = ([] if rec is None else [rec]) + [r for _, r in x_g0x.public_label_reads(ctx.t_log)]
    stops = [] if rec is None else [(r.get("item"), r.get("check") or "") for r in x_g0x._record_stops(rec, T_SPLIT)]
    if 10 in [item for item, _ in stops]:
        raise xrun.RunRefused("the public labels record holds an item 10 stop, which no T re-run answers (DEC22 item "
                              "12): ask the author")
    answered = x_g0x.TRIGGER_STOPS.get(trigger)
    if answered is not None and answered not in stops:
        raise xrun.RunRefused(f"--trigger {trigger} needs the matching stop (item {answered[0]}) in the latest public "
                              f"labels record")
    if set(stops) & set(x_g0x.TRIGGER_STOPS.values()):
        floors = [r.get("deviations_last_entry") for r in read]
        if not all(type(n) is int for n in floors):
            raise xrun.RunRefused("a public labels record or label read holds no deviations_last_entry, so no entry "
                                  "can be said to answer its stop: ask the author")
        kind, n = x_tcachelist.parse_fix_ref(fix)
        if kind != "deviations" or n <= max(floors):
            raise xrun.RunRefused(f"--fix {fix}: the fix of a stop of the public labels has a DEVIATIONS entry of its "
                                  f"own (deviations:<M>), written after the labels record and every label read (last "
                                  f"entry then: {max(floors)}; DEC23 item 2)")
    return [(r.get("checked_utc") if r is rec else r["utc"], r.get("gate_report_sha256")) for r in read]


def _approval(value: Optional[str], after: Sequence[str]) -> None:
    """--approved: the form of the decision files, not in the future, later than every time of ``after``."""
    try:
        late = [t for t in after if xguard.parse_utc(t) >= xguard.parse_utc(value)]
    except ValueError as e:
        raise xrun.RunRefused(f"--approved: {e}") from None
    if value > xguard.utc_now():
        raise xrun.RunRefused(f"--approved {value} lies in the future")
    if late:
        raise xrun.RunRefused(f"--approved {value} is not later than the seal, the gate report, the labels record and "
                              f"every label read ({max(late)})")


def _rerun_request(ctx: Ctx) -> Tuple[dict, List[str]]:
    """The seal that the re-run replaces (the latest one) and the producing modules that changed since, after every
    refusal of sheet S3 R2 and R3 and S6 R19 and R20."""
    a, section = ctx.args, ctx.log.read()
    found = x_tcachelist.latest_t_read_only(section)
    if found is None:
        raise xrun.RunRefused(f"no t_read_only record: before the seal {WRITERS} write the caches, and replace them "
                              f"with --supersede (A7)")
    ro = found[1]
    _reason_fix(a, "rerun")
    if a.shoreline is None or a.approved is None:
        raise xrun.RunRefused("rerun needs --shoreline (the public shoreline archive of G0-X item 9) and --approved "
                              "UTC (the time of the author's approval)")
    if a.trigger == "gate_v" and not section.get(xguard.GUARD_KIND):
        raise xrun.RunRefused(f"--trigger gate_v needs a {xguard.GUARD_KIND} record: gate V runs only behind the guard")
    recorded = ro.get("producer_hashes") or {}
    changed = xrun.stale_modules({m: recorded.get(m, "") for m in xp2run.INFER_PRODUCERS})
    if not changed:
        raise xrun.RunRefused("no producing module of the T caches changed since the seal: the fix touches no T or D "
                              "fine-cell cache")
    if set(changed) <= set(xphase2.LABEL_TOOL_FILES):
        raise xrun.RunRefused(f"only {', '.join(changed)} changed since the seal: {LABEL_TOOL_ROUTE}")
    try:
        problems = x_tcachelist.fix_ref_problems(
            section, a.fix, sealed_utc=ro.get("utc"), deviations_floor=ro.get("deviations_last_entry"),
            deviation_numbers=x_g0x._deviation_numbers(xp2run.cache_project()))
    except (TypeError, ValueError) as e:
        raise xrun.RunRefused(f"the t_read_only record cannot date the fix ({e})") from None
    if problems:
        raise xrun.RunRefused(f"--fix: {'; '.join(problems)} (DEC22 item 12)")
    reads = _after_labels(ctx, a.fix, a.trigger)
    _approval(a.approved, [ro["utc"], ctx.gate_utc, *[utc for utc, _ in reads]])
    if ctx.gate_sha == ro.get("gate_report_sha256"):
        raise xrun.RunRefused("the gate report is that of the seal: the synthetic tests have not run on the fixed code "
                              "(A6)")
    if ctx.gate_sha in [sha for _, sha in reads]:
        raise xrun.RunRefused("the gate report is that of the public labels record or of a label read: the synthetic "
                              "tests have not run on the fixed code, and the next labels run would refuse it (DEC23 "
                              "item 3)")
    return ro, changed


def _next_generation(ctx: Ctx, command: Mapping[str, str], sealed: int) -> Tuple[int, List[int]]:
    """(k, the generations between the sealed one and k) for this re-run (sheet S3 R4): the unfinished generation whose
    scene records all hold the same trigger, fix and approval under the same gate report, else the next number of which
    no record group, t_rerun event or root folder exists. Nothing of a generation that is passed over is touched."""
    section, project, k = ctx.log.read(), xp2run.cache_project(), _t_state(ctx).generation + 1

    def same(rec: Mapping[str, object], field: object) -> bool:
        return rec.get("gate_report_sha256") == ctx.gate_sha and isinstance(field, Mapping) and all(
            field.get(n) == command[n] for n in ("trigger", "fix", "approved"))

    done = [e["generation"] for e in _events(ctx.log, x_tcachelist.RERUN_KIND) if same(e, e)]
    if done:
        raise xrun.RunRefused(f"this re-run is done (generation {done[-1]}): run x_phase2.py verify and seal-t")
    while True:
        groups = {g: section.get(x_tcachelist.gen_key(g, k)) for g in x_tcachelist.RECORD_GROUPS}
        scenes = [r for g in GROUPS for r in (groups[g] or {}).values()]
        roots = (x_tcachelist.t_root_rel(k), x_tcachelist.dcells_root_rel(k))
        if scenes and all(same(r, r.get("rerun")) for r in scenes) or not (
                any(g is not None for g in groups.values())
                or any(os.path.lexists(project.joinpath(*r.split("/"))) for r in roots)):
            return k, list(range(sealed + 1, k))
        k += 1


def run_rerun(ctx: Ctx) -> Tuple[int, str]:
    _logs_state(ctx)
    _phase1_state(ctx)
    _t_complete(ctx)
    covered = _d_producers_unchanged(ctx)
    _pass_t_ready(ctx)
    _require_check(ctx)
    a, log = ctx.args, ctx.log
    ro, changed = _rerun_request(ctx)
    command = {"trigger": a.trigger, "fix": a.fix, "approved": a.approved, "reason": a.reason}
    old = ro["generation"]
    k, abandoned = _next_generation(ctx, command, old)
    with _mps("rerun"):  # asked before the first write: the learned steps would refuse only after pass-t and d-cells
        pass
    lines = [*covered, *_pass_t(ctx, a.shoreline, generation=k, rerun=command),
             *_d_cells(ctx, generation=k, rerun=command)]
    for cmd in INFER_STEPS:
        lines += _infer(ctx, cmd, generation=k, rerun=command)
    # the seal stood all the time: what the labels said meanwhile, or a new seal, is judged before the record
    ctx.t_log = x_g0x.read_log(log.path)
    if _rerun_request(ctx) != (ro, changed):
        raise xrun.RunRefused("the T seal or a producing module changed while this re-run ran: no t_rerun record is "
                              f"written and generation {k} stays unfinished; give the command again")
    files, of_t = [], [g for g in GROUPS if g != "d_cells"]
    for group, sid in [*((g, s) for s in ctx.t for g in of_t), *(("d_cells", s) for s in ctx.d)]:  # as t_entries
        before, after = (log.get(x_tcachelist.gen_key(group, g), sid)["caches"] for g in (old, k))
        files += [{"name": after[x]["path"], "old_sha256": before[x]["sha256"], "new_sha256": after[x]["sha256"]}
                  for x in GROUPS[group][0]]
    deviation, note = False, "not a deviation (s0.2)"
    if a.trigger == "other":
        deviation, note = True, "deviation"
    elif a.trigger == "gate_v":
        deviation, note = None, "open: the entry after the new gate V decides (DEC28 item 2)"
    log.append_event(xrun.make_record(
        "t_rerun", **command, generation=k, previous=old, abandoned=abandoned, changed_modules=changed, files=files,
        deviation=deviation, note=note, gate_report_sha256=ctx.gate_sha, environment=ctx.env))
    index = x_tcachelist._latest(log.read(), x_tcachelist.RERUN_KIND)[0]
    if abandoned:
        lines.append(f"generation(s) {abandoned} never sealed: left as they are")
    return EXIT_OK, log.write_summary("x_phase2 rerun", [
        *lines, f"generation {k} replaces generation {old} (t_rerun at phase2 event {index}; changed: "
                f"{', '.join(changed)}); next: verify --stage {x_tcachelist.SEAL_STAGE}, then seal-t"])


# ------------------------------------------------------------------ open-guard, release and stale-reason


def run_open_guard(ctx: Ctx) -> Tuple[int, str]:
    """The outcome guard, which checks every condition itself, the holds and the re-streams included, and refuses with
    one line for each that fails."""
    token = xguard.open_outcome_gate(ctx.project, ctx.log, gate=ctx.gate, approved=ctx.args.approved,
                                     table1_code_complete=ctx.args.table1_code_complete, environment=ctx.env)
    return EXIT_OK, ctx.log.write_summary("x_phase2 open-guard", [
        f"the outcome guard is open for the gate report {token.gate_report_sha256[:12]}... (T caches of generation "
        f"{token.generation}, approved {token.approved})"])


def run_release(ctx: Ctx) -> Tuple[int, str]:
    """One release record per named stop record: the author's logged decision (P1-03)."""
    args, log = ctx.args, ctx.log
    rr, named = _reason_fix(args, "release"), args.stop_index or []
    if not named or len(set(named)) != len(named):
        raise xrun.RunRefused("release names each stop record once with --stop-index N (its index in the phase2 "
                              "events)")
    held = [h["index"] for h in log.open_holds()]
    bad = [i for i in named if i not in held]
    if bad:
        raise xrun.RunRefused(f"phase2 event(s) {bad} are not open driver holds; open: {held}")
    lines = []
    for i in named:
        stop = log.release(i, reason=rr.reason, fix=rr.fix, gate_report_sha256=ctx.gate_sha,
                           environment=ctx.env)["stop"]
        lines.append(f"released event {i}: {stop['reason']}" + (f" ({stop['scene']})" if stop["scene"] else ""))
    left = log.open_holds()
    lines.append(f"{len(left)} open driver hold(s) left" + (f": {_holds_text(left)}" if left else ""))
    return EXIT_OK, log.write_summary("x_phase2 release", lines)


def _recorded_modules(ctx: Ctx, generation: int, kinds: Sequence[str]) -> Dict[str, List[Tuple[str, str]]]:
    """{producing module: [(cache kind, SHA-256 in the provenance), ...]} of the recorded caches of these kinds; a file
    that is not the one of its scene record says nothing about the producers and refuses."""
    reader = xphase2.TFolderReader(xp2run.t_cache_root(None, generation=generation),
                                   xp2run.d_cells_root(None, generation=generation), generation=generation)
    out: Dict[str, List[Tuple[str, str]]] = {}
    for group in GROUPS:
        for rec in (ctx.log.get(x_tcachelist.gen_key(group, generation)) or {}).values():
            for kind in [x for x in kinds if x in rec["caches"]]:
                name, sha = rec["caches"][kind]["path"], rec["caches"][kind]["sha256"]
                if not reader.exists(name) or reader.sha256(name) != sha:
                    raise xrun.RunRefused(f"{name} is not the file of its scene record: run x_phase2.py verify")
                for m, made_by in reader.load_npz(name)[1]["provenance"]["modules"].items():
                    out.setdefault(m, []).append((kind, made_by))
    return out


def run_stale_reason(ctx: Ctx) -> Tuple[int, str]:
    """A7's logged reason why a changed producing module leaves the T and D fine-cell caches of the named kinds valid:
    one stale_reason event for each module that is stale for them, in the form of phase 1 (sheet S6 R7'). It spoils a
    seal (DEC22 item 7), so while one stands a change of the label tool alone, which needs no reason, is refused (DEC23
    item 10); and a generation that was sealed gets no second seal once the public labels were read (DEC23 item 8), so
    then every module is."""
    log, kinds, rr = ctx.log, ctx.args.kind or [], _reason_fix(ctx.args, "stale-reason")
    if not kinds or len(set(kinds)) != len(kinds):
        raise xrun.RunRefused("stale-reason names each cache kind that the reason covers once with --kind K")
    section = log.read()
    events = section.get("events") or []
    opened = [e.get("generation") for e in _events(log, x_tcachelist.RERUN_KIND)]
    if not all(type(g) is int and g >= 1 for g in opened):
        raise xrun.RunRefused("a t_rerun event holds no generation of 1 or more: ask the author (DEC23 item 6)")
    k = max(opened, default=0)
    recorded, chains = _recorded_modules(ctx, k, kinds), xrun.stale_reasons_of(section)
    now = xrun.module_hashes(recorded)
    olds = {m: xphase2.stale_reason_olds_t(recorded[m], now[m], chains.get(m, []), kinds) for m in now}
    stale = [m for m in olds if olds[m]]
    if not stale:
        raise xrun.RunRefused(f"no cache of the kinds {kinds} is stale in generation {k}: nothing to log")
    sealed = _seal_of(section, k)
    stands = sealed is not None and not any(e.get("kind") in x_tcachelist.LATER_KINDS
                                            for e in events[sealed[1]["verification"]["index"] + 1:])
    if stands and set(stale) <= set(xphase2.LABEL_TOOL_FILES):
        raise xrun.RunRefused(f"a stale_reason record would spoil the seal of generation {k} for nothing: "
                              f"{LABEL_TOOL_ROUTE}")
    if sealed and x_g0x.public_labels_read(x_g0x.read_log(log.path)):
        raise xrun.RunRefused(f"generation {k} was sealed and the public labels were read: a stale_reason record "
                              f"could only spoil the seal, no second seal follows (DEC23 item 8); x_phase2.py rerun "
                              f"makes new caches, or take the change back")
    rest = [x for x in T_KINDS if x not in kinds]
    for m in stale:
        log.append_event(xrun.make_record("stale_reason", module=m, environment=ctx.env, entries=[
            {"old_sha256": old, "new_sha256": now[m], "reason": rr.reason, "fix": rr.fix, "kinds": kinds,
             "gate_report_sha256": ctx.gate_sha} for old in olds[m]]))
    return EXIT_OK, log.write_summary("x_phase2 stale-reason", [
        f"logged for the kinds {kinds} of generation {k}: {', '.join(stale)}",
        *([f"no reason for the kinds {rest}: verify still refuses a cache of them that is stale"] if rest else []),
        "run x_phase2.py verify and seal-t (again): a verification or seal made before does not hold any more"])


# ------------------------------------------------------------------ command line


RUNNERS: Dict[str, Callable[[Ctx], Tuple[int, str]]] = {
    "check": run_check, "env": run_env, "sets": run_sets, "pass-t": run_pass_t, "d-cells": run_d_cells,
    **{cmd: run_infer for cmd in INFER_STEPS}, "verify": run_verify, "seal-t": run_seal_t, "rerun": run_rerun,
    "open-guard": run_open_guard, "release": run_release, "stale-reason": run_stale_reason}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase-2 driver of rule version 4.0 on T (code rounds R4b and R5).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=_path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    utc = {"default": None, "metavar": "UTC", "help": "the time of the author's approval (YYYY-MM-DDTHH:MM:SSZ)"}

    def reason_fix(p: argparse.ArgumentParser) -> None:
        p.add_argument("--reason", default=None, help="the reason in words")
        p.add_argument("--fix", default=None, help="the logged fix or decision (for example a DEVIATIONS entry)")

    pc = sub.add_parser("check", parents=[common], help="the preconditions of phase 2; with --rasters the T rasters")
    pc.add_argument("--rasters", action="store_true", help="decode the T scenes and compare every item 8 number")
    pc.add_argument("--scene", default=None, help="with --rasters: this T scene only")
    pe = sub.add_parser("env", parents=[common], help="log the environment before a step without a run record")
    pe.add_argument("--before", choices=("stream", "labels"), required=True)
    sub.add_parser("sets", parents=[common], help="the T sets and the locations")
    pt = sub.add_parser("pass-t", parents=[common], help="the caches of every T scene")
    pt.add_argument("--shoreline", type=_path, default=None, help="the public shoreline archive of G0-X item 9")
    pd = sub.add_parser("d-cells", parents=[common], help="the 400 and 160 px cells of D from the sealed caches")
    learned = [sub.add_parser(cmd, parents=[common], help=text) for cmd, text in (
        ("scls-t", "the S-CLS scores of every T scene (three trained models, on MPS)"),
        ("detect-t", "the detector windows of every T scene, with and without the margin (on MPS)"),
        ("sdet-t", "the S-DET tiles and scores of every T scene at 1/2 and 1/4 (on MPS)"))]
    for p in (pt, pd, *learned):
        p.add_argument("--scene", default=None, help="single-scene recompute mode before the seal (with --supersede)")
        p.add_argument("--supersede", action="store_true", help="replace the caches of the scene (A7)")
        reason_fix(p)
    pv = sub.add_parser("verify", parents=[common], help="verify the T and D fine-cell caches and their records")
    pv.add_argument("--stage", choices=x_tcachelist.T_STAGES, required=True,
                    help="t-pass: the caches of pass-t and d-cells; t-scores: every cache, the stage that is sealed")
    sub.add_parser("seal-t", parents=[common], help="make the verified caches read-only")
    pr = sub.add_parser("rerun", parents=[common], help="a new generation of every cache after the seal")
    pr.add_argument("--trigger", choices=("gate_v", "item13", "extractor", "label_join", "crs", "other"), required=True)
    reason_fix(pr)
    pr.add_argument("--approved", **utc)
    pr.add_argument("--shoreline", type=_path, default=None, help="the public shoreline archive of G0-X item 9")
    pg = sub.add_parser("open-guard", parents=[common], help="open the outcome guard (sarscreen.xguard)")
    pg.add_argument("--table1-code-complete", action="store_true", help="the code of Table 1 is complete")
    pg.add_argument("--approved", **utc)
    pl = sub.add_parser("release", parents=[common], help="the author's release of open driver holds")
    pl.add_argument("--stop-index", type=int, action="append", default=None,
                    help="index of an open stop record in the phase2 events (repeatable)")
    reason_fix(pl)
    ps = sub.add_parser("stale-reason", parents=[common], help="log why a changed producing module leaves caches valid")
    ps.add_argument("--kind", choices=T_KINDS, action="append", default=None,
                    help="a cache kind that the reason covers (repeatable)")
    reason_fix(ps)
    return ap


def _body(args, project: Path, log: xp2run.Phase2Log, env: dict) -> Tuple[int, str]:
    ctx = _preflight(args, project, log, env)
    return RUNNERS[args.cmd](ctx)


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests only; the
    command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_REFUSED
    try:
        _refuse_labels(args)
        log = xp2run.Phase2Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_phase2: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return EXIT_REFUSED
    env: dict = {}
    return xp2run.guarded_main(args.cmd, lambda: _body(args, proj, log, env), log=log, env=env)


if __name__ == "__main__":
    sys.exit(main())
