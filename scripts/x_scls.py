"""S-CLS of phase 1 (code round R2b of xview3_dev/PHASE1_PLAN.md, section 3 P1-05; rule version 4.0).

Rule sections 4 (S-CLS), 7.1 (input mapping), 14 (C11) and 15 (seeds, caches), with the author answers B1 to B6,
B9, B14, B16 and B17 of 8 Dec 2026 (22:15Z), E2 and E4 of 9 Dec 2026 and the frozen names of answer R1-Q11:

  x_scls.py c11 --source FOLDER
  x_scls.py train (--size {800,400} | --half) --train-peak-gib G [--lock-timeout S]
  x_scls.py resume
  x_scls.py score-d2 [--lock-timeout S]

(every subcommand also takes --root DEST, the data root, default xroot.data_root(None)).

Every run starts with the freeze (xroot.verify_freeze, then the draw tool's view of it), the pins with the run
environment (A12) and the read gate, refuses while a driver hold is open and (all but c11) unless D, C1 and the
D-sets record of ``x_phase1.py check`` still hold; it runs inside xnet.network_guard and writes its record
before its summary. The library part is sarscreen.xnet (S-CLS section); this file is the driver.

* c11: both released checkpoints in the folder named on the command line (never a default path) are hashed
  and prefix-checked (B17: a mismatch is a stop, nothing copied); GoogLeNet loaded strictly with the aux keys
  dropped decides. C11 scope (code round R2c, F2): only a GoogLeNet file absent from the folder puts C11 in
  force (reason googlenet_absent), and then ResNet-50 must be present, prefix-matching and loadable (else the
  stop scls_backbones_failed); a present, prefix-matching GoogLeNet file that does not load is the stop
  scls_genuine_backbone_failed, and an entry under the GoogLeNet name that is not a regular file (a folder, or
  a link whose target is missing) the stop scls_googlenet_not_a_file (never C11, nothing copied). The chosen
  file is copied write-once to weights/<its name> (no SHA-256 file: scripts/x_cachelist.py lists the backbone
  file alone). Record phase1.c11 (both hashes, in force, reason, chosen name and SHA-256); a second c11 refuses.
* train: refused until the c11 record exists and the detector chain is complete through G2 and c_F1 (B16; under
  C10 through the retrain, G2 and c_F1 on the retrained detector), with the training, g2 and c_f1 records on
  the crop store of the crops record (fixer round 1 of R2c). B16 with a failed G2 (code round R2c, F1):
  while the latest g2 record fails, train and score-d2 refuse ("B16: G2 failed") unless a g2_failed record of
  x_detector.py report-g2-failed refers to that g2 record (one that refers to an older g2 record is stale, A6).
  The units come from the verified R1 caches (x_crops._require_r1 and _scene_inputs), the split from
  xnet.scls_split: --size 800 and 400 share the split of role "full", --half the D1-only split. B6: the cores
  of every D unit are read (x_crops._decode) into the store of xnet.CoreStoreBuilder with the training peak of
  --train-peak-gib (memory, or the temporary core file under cache/xview3_scls_tmp once compressed cores plus
  peak exceed 28 GiB); each choice is an scls_core_store record with the measured sizes. A core file left by an
  earlier run is reopened after its size and SHA-256 are checked against its store record (A6, A7); a core file
  without one refuses. Under the MPS lock (B9 conditions) xnet.train_scls writes the per-epoch checkpoint and
  one scls_epoch record per epoch. The best-AUC weights go write-once to weights/x_scls_<tag>.pt, the AUC log
  to weights/x_scls_<tag>_auc.json, with SHA-256 and A7 provenance in record phase1.scls_<tag>; the checkpoint
  then goes to the Trash (scls_cleanup).
  The start event is the single-use marker: a second train of a model refuses, as does any train while another
  model's run is interrupted, and any train once the D2 scores exist (P1-20 order: score-d2 runs last).
* resume (B14, E2): one resume of the interrupted model from its last completed epoch checkpoint (from the start
  if no epoch ended), same split, units, settings and training peak. The A11 start guard runs before the lock;
  the lock is never waited for and never broken. Cores whose SHA-256 differs from the start event's are the
  stop scls_cores_changed (fixer round 1). Logged as an infra_restart record (never C10). A second crash (a
  crash in the resumed run, or a resumed run that never ended) is a stop; the checkpoint (the partial weights)
  goes to the Trash.
* score-d2: refused until the three model records exist (P1-20 order: 800, 400 and half, so the temporary core
  file can go to the Trash at the end; fixer round 1), then the half model's weights SHA-256, A6 inputs and A7
  provenance are checked.
  The half-split model alone scores every unit of each D2 scene: float64 (R, C) logits, NaN at non-units, to
  cache/xview3/<scene>/scls_half.npz (xrun.write_cache_npz with provenance). Record phase1.scls_d2_scores; then
  the temporary core file, if one was used, goes to the Trash (scls_cleanup). The 800 and 400 px models are
  never scored and nothing touches T.
* after a stop (code round R2c, F3): on second_crash and on any other stop (exit 4) of train, resume or
  score-d2, the temporary core file cache/xview3_scls_tmp/x_scls_cores.u8, if present, goes to the Trash with
  an scls_cleanup record (what core_file, cause stop, the stop reason), as does the checkpoint where the stop
  discards it (second_crash). The stop record lists the cleanup. A failed move (or a refused path) is logged
  (scls_cleanup, what cleanup_failed) and never masks the stop (still exit 4); the cleanup runs inside
  xnet.network_guard. Exit 3 (a disk pause, or a crash that leaves the resume possible) keeps the core file of
  a store record and the checkpoint; a refusal (exit 2) touches nothing. A partial core file of an interrupted
  build (no store record, never reopened) goes to the Trash on every exit, exit 3 included (scls_cleanup, what
  partial_core_file); a failed move there is logged (what cleanup_failed, target partial_core_file) and never
  masks the stop, pause or crash. The next run rebuilds the core file from the decoded scenes (deterministic:
  the same cores SHA-256).

Exit codes: 0 done; 2 refused (nothing written, no record); 3 a disk pause (disk_pause record) or an internal
error (internal_error record; a first training crash ends this way, with a crash event, and is resumed with
resume); 4 a stop held for the author (stop record). Records carry scene IDs, project-relative names, counts,
times and numbers only (rail 8).

Hooks read at call time (tests replace them; the command line cannot): CHECKPOINT_NAMES (the two released file
names of rule s4 and C11), MODEL_LOADER (default xnet.load_backbone), WEIGHTS_LOADER (default
xnet.load_scls_weights), SPEC (xnet.scls_spec), SCLS_VAL_SHARE (0.10), DEVICE ("mps"), COND_RUN and
COND_LOADAVG (the B9 readers), LOCK_POLL_S, EPOCH_CLOCK.

The tool never runs on its own; the author runs it on the real D only after the gate report of the synthetic
tests is fresh. tests/test_x_scls_script.py runs it on synthetic scenes behind a synthetic gate.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import x_cachelist  # noqa: E402
import x_crops  # noqa: E402
import x_draw  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_phase1  # noqa: E402
from sarscreen import rule_v3, xlabels, xnet, xphase1, xroot, xrun  # noqa: E402

TOOL = "scripts/x_scls.py"
EXIT_OK = xrun.EXIT_OK
PATH_ARGUMENTS: Tuple[str, ...] = ("root", "source")  # every path argument: the public split is refused by name
TAGS: Tuple[str, ...] = xnet.SCLS_TAGS  # "800", "400", "half"
KEY_C11, KEY_SCORES = "c11", "scls_d2_scores"
STORE_KIND, CLEANUP_KIND, EPOCH_KIND = "scls_core_store", "scls_cleanup", "scls_epoch"
WEIGHTS_KIND = "scls_weights"  # A7 kind of the weights provenance (xrun.SCLS_PRODUCERS)
SCORE_KIND = "scls_half"  # the D2 scene cache of scripts/x_cachelist.py
SCORE_ARRAY = "scores"
SCORE_FORMAT = "x_scls d2 scores 1"
CHAIN_KEYS: Tuple[str, ...] = ("crops", "detector_prepare", "detector_dry_run", "detector_training", "g2", "c_f1")
INPUT_KINDS = x_crops.INPUT_KINDS  # geometry, validity, labels: the verified R1 caches the units come from
CORE_FILE_REL = f"{xrun.SCLS_TMP_ROOT_REL}/{xnet.CORE_FILE_NAME}"
STOP_CLEANUP_CMDS: Tuple[str, ...] = ("train", "resume", "score-d2")  # F3 (code round R2c): cleanup after a stop
#: the exceptions that end a run as a stop (exit 4): RunStop and the two that ``_mapped`` turns into one
STOP_EXCEPTIONS: Tuple[type, ...] = (xrun.RunStop, x_g0x.RuleStop, xlabels.LabelValueError)
PEAK_MAX_GIB = 1024.0
TRAIN_PLANNED_BYTES = 2 << 30  # A11: checkpoint (with its replace copy), weights and AUC log of one model
SCORE_PLANNED_PER_SCENE = 1 << 20
STORE_FACTS: Tuple[str, ...] = ("choice", "n_units", "raw_bytes", "compressed_bytes", "zlib_level", "peak_bytes",
                                "limit_bytes", "switched_at_unit", "file", "file_bytes", "cores_sha256",
                                "units_sha256")

# hooks, read at call time (see the module text)
CHECKPOINT_NAMES: Tuple[str, str] = (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT)
MODEL_LOADER = None
WEIGHTS_LOADER = None
SPEC = xnet.scls_spec
SCLS_VAL_SHARE = rule_v3.CLS_VAL_SHARE
DEVICE = xnet.DEFAULT_DEVICE
COND_RUN = None
COND_LOADAVG = None
LOCK_POLL_S = 30.0
EPOCH_CLOCK = time.monotonic


def key_of(tag: str) -> str:
    """The record (and start, crash event) kind of one model: scls_800, scls_400, scls_half."""
    if tag not in TAGS:
        raise ValueError(f"unknown S-CLS tag {tag!r}")
    return f"scls_{tag}"


def weights_rel(tag: str) -> str:
    """weights/x_scls_<tag>.pt (scripts/x_cachelist.py)."""
    return f"{xrun.WEIGHTS_ROOT_REL}/{key_of(tag).replace('scls_', 'x_scls_', 1)}.pt"


def auc_rel(tag: str) -> str:
    """weights/x_scls_<tag>_auc.json (scripts/x_cachelist.py)."""
    return f"{xrun.WEIGHTS_ROOT_REL}/{key_of(tag).replace('scls_', 'x_scls_', 1)}_auc.json"


def _stop(message: str, reason: str, scene: Optional[str] = None, **fields) -> None:
    x_phase1._stop(message, reason, scene, **fields)


def _events(log: xrun.Phase1Log, kind: str, **match) -> List[dict]:
    ev = log.read().get("events") or []
    return [e for e in ev if isinstance(e, Mapping) and e.get("kind") == kind
            and all(e.get(k) == v for k, v in match.items())]


def _common(ctx) -> None:
    """No open hold, then D, C1 and the D-sets record of check (as x_crops and x_detector)."""
    x_phase1._require_no_hold(ctx)
    x_phase1._d_state(ctx)
    x_phase1._require_check(ctx)


def _lock(ctx, step: str, *, wait: bool = True):
    return xnet.mps_session(None, step=step, wait=wait, poll_s=LOCK_POLL_S,
                            timeout_s=getattr(ctx.args, "lock_timeout", None), run=COND_RUN, loadavg=COND_LOADAVG,
                            record=ctx.log.append_event)


def _run_attempts(ctx) -> int:
    g = getattr(ctx, "outer_guard", None)
    return len(g.attempts) if g is not None else 0


def _spec_dict(spec) -> dict:
    return {k: getattr(spec, k) for k in xnet.SclsSpec.__dataclass_fields__}


def _provenance(ctx, kind: str) -> dict:
    return xrun.provenance(kind, gate_report_sha256=ctx.gate_sha, files=xrun.SCLS_PRODUCERS)


def _a7(ctx, prov: object, kind: str, what: str) -> List[str]:
    """A7 for an S-CLS file or record: refused (exit 2) unless ``prov`` holds the producing modules of S-CLS
    (xrun.SCLS_PRODUCERS) and every module changed since has a logged reason covering ``kind``; returns the
    modules accepted through a logged reason."""
    mods = prov.get("modules") if isinstance(prov, Mapping) else None
    if not isinstance(mods, Mapping) or set(mods) != set(xrun.SCLS_PRODUCERS):
        raise xrun.RunRefused(f"{what}: no provenance with the producing modules of S-CLS (A7)")
    now: Dict[str, Optional[str]] = {}
    for f in xrun.SCLS_PRODUCERS:
        try:
            now.update(xrun.module_hashes([f]))
        except FileNotFoundError:
            now[f] = None
    sc = xphase1.stale_check(mods, now, xrun.stale_reasons_of(ctx.log.read()) or None, kind=kind)
    if sc["refused"]:
        raise xrun.RunRefused(f"{what}: producing modules changed since without a logged reason "
                              f"({x_phase1._names_text(sc['refused'])}): log a stale reason or rebuild (A7)")
    return list(sc["accepted"])


def _cache_records(ctx) -> dict:
    """The R1 cache records (x_phase1._cache_records), read once per run: no S-CLS step writes an R1 cache."""
    if getattr(ctx, "scls_cache_records", None) is None:
        ctx.scls_cache_records = x_phase1._cache_records(ctx)
    return ctx.scls_cache_records


def _stale(ctx, rec: Optional[Mapping[str, object]]) -> List[str]:
    """A6: the inputs of ``rec`` whose cache changed since (x_phase1._stale_inputs)."""
    return xphase1.stale_inputs((rec or {}).get("inputs"), _cache_records(ctx))


def _d_inputs(ctx) -> Dict[str, str]:
    """The SHA-256 of the R1 caches of every D scene the units and cores come from (a record's "inputs")."""
    return xphase1.inputs_fingerprint(_cache_records(ctx), [xphase1.scene_cache_name(s, k) for s in ctx.d
                                                            for k in INPUT_KINDS])


def _require_chain(ctx) -> dict:
    """B16: the detector chain through G2 and c_F1 (under C10 through the retrain, G2 and c_F1 on the retrained
    detector), on one set of detector weights and the crop store of the crops record (records only; fixer round
    1 of R2c), with current inputs (A6). Returns the facts for the records."""
    log = ctx.log
    recs = {k: log.get(k) for k in CHAIN_KEYS}
    missing = [k for k, v in recs.items() if not isinstance(v, Mapping)]
    if missing:
        raise xrun.RunRefused(f"B16: S-CLS runs after the detector chain through G2 and c_F1; missing records: "
                              f"{missing}")
    training, g2, cf1 = recs["detector_training"], recs["g2"], recs["c_f1"]
    store = (recs["crops"].get("manifest_sha256"), recs["crops"].get("val_list_sha256"))
    t_crops = training.get("crops") if isinstance(training.get("crops"), Mapping) else {}
    if not store[0] or any(s != store for s in ((t_crops.get("manifest_sha256"), t_crops.get("val_list_sha256")),
                                                 (g2.get("manifest_sha256"), g2.get("val_list_sha256")),
                                                 (cf1.get("manifest_sha256"), cf1.get("val_list_sha256")))):
        raise xrun.RunRefused("the detector training, g2 or c_f1 record names another crop store than the crops "
                              "record: finish the detector chain on the current crop store first (B16)")
    report = _require_g2_or_report(log, training, g2, cf1)
    c10 = log.get("c10") is not None
    if c10 and (training.get("phase") != "retrain" or not g2.get("retrain") or not cf1.get("retrain")):
        raise xrun.RunRefused("the C10 record is in force: S-CLS runs after retrain, g2 and cf1 on the retrained "
                              "detector (P1-19c)")
    wsha = (training.get("frozen") or {}).get("sha256")
    if not wsha or g2.get("weights_sha256") != wsha or cf1.get("weights_sha256") != wsha:
        raise xrun.RunRefused("the g2 and c_f1 records belong to other detector weights than the training record: "
                              "finish the detector chain first (B16)")
    stale = [k for k in ("g2", "c_f1") if _stale(ctx, recs[k])]
    if stale:
        raise xrun.RunRefused(f"the {stale} record(s) were computed from labels caches that changed since: re-run "
                              f"them first (A6)")
    return {"detector_weights_sha256": wsha, "g2_ap_pt": g2.get("ap_pt"), "g2_passed": bool(g2.get("passed")),
            "c_f1": cf1.get("c_f1"), "c10": c10, "g2_failed": report}


def _require_g2_or_report(log: xrun.Phase1Log, training: Mapping[str, object], g2: Mapping[str, object],
                          cf1: Mapping[str, object]) -> Optional[str]:
    """B16 with a failed G2 (code round R2c, F1): while the latest g2 record fails (its own pass field), S-CLS
    refuses unless a g2_failed record refers to that g2 record and follows the C10 records
    (xphase1.g2_failed_problems); a report of an older g2 record is stale (A6). A C10 record alone never lets
    S-CLS through: its retrain must be followed by a passing G2 (then no report is needed). Returns the reason of
    the report (None while G2 passes)."""
    if not xphase1.g2_failing(g2):
        return None
    rep = log.get(xphase1.G2_FAILED_KEY)
    ap = g2.get("ap_pt")
    if not isinstance(rep, Mapping):
        raise xrun.RunRefused(f"B16: G2 failed (AP_pt {ap} below {rule_v3.G2_MIN_AP_PT}) and is not reported as "
                              f"failed: S-CLS runs after a C10 retrain whose G2 passes (P1-19c) or after x_detector.py "
                              f"report-g2-failed (B12)")
    probs = xphase1.g2_failed_problems(rep, g2, c10=log.get("c10"), training=training, cf1=cf1)
    if rep.get("g2") != xphase1.g2_identity(g2):
        raise xrun.RunRefused("B16: G2 failed and phase1.g2_failed refers to an older G2 record than the latest "
                              "(stale, A6): ask the author (B12 allows one report)")
    if probs:
        raise xrun.RunRefused(f"B16: G2 failed and phase1.g2_failed does not follow the records: "
                              f"{'; '.join(probs)}")
    return str(rep.get("reason"))


def _c11(ctx) -> dict:
    rec = ctx.log.get(KEY_C11)
    if not isinstance(rec, Mapping):
        raise xrun.RunRefused("no c11 record: run x_scls.py c11 --source FOLDER first")
    return dict(rec)


def _model(c11: Mapping[str, object]):
    """The backbone of the c11 record from its write-once copy (a missing or changed copy is a stop)."""
    chosen = c11["chosen"]
    path = xrun.weights_root(None) / str(chosen["name"])
    if os.path.islink(path) or not path.is_file() or xrun.sha256_file(path) != chosen["sha256"]:
        _stop(f"{chosen['file']} is missing or differs from the SHA-256 of the c11 record: stop and ask the author",
              "scls_backbone_changed", file=chosen["file"])
    loader = MODEL_LOADER if MODEL_LOADER is not None else xnet.load_backbone
    with xnet.network_guard():
        return loader(path, str(c11["arch"]), sha256=str(chosen["sha256"]))


def _units(ctx) -> Tuple[dict, List[dict], "xnet.SclsUnits"]:
    """(R1 facts, scene inputs, units of D) from the verified R1 caches (refusals of x_crops._require_r1)."""
    r1 = x_crops._require_r1(ctx)
    scenes = x_crops._scene_inputs(ctx)
    units = xnet.scls_units([(s["scene"], s["validity"].unit_mask, s["labels"]) for s in scenes])
    return r1, scenes, units


def _file_store_event(ctx) -> Optional[dict]:
    """The store record of the core file in place: the last scls_core_store record that built a file store,
    unless an scls_cleanup record moved that file to the Trash after it (None then, or without one); the same
    reading as the verifier and x_phase1.py stale-reason (xphase1.core_file_event)."""
    return xphase1.core_file_event(ctx.log.read().get("events"))


def _core_planned(units) -> int:
    """A11 upper bound of the core file still to be written (0 when it exists)."""
    return 0 if os.path.lexists(xnet.core_file_path()) else units.n * xnet.CORE_BYTES


def _check_orphan(ctx) -> None:
    if os.path.lexists(xnet.core_file_path()) and _file_store_event(ctx) is None:
        raise xrun.RunRefused(f"{CORE_FILE_REL} exists without a store record (an interrupted build left it): move "
                              f"it to the Trash first")


def _open_store(ctx, scenes: List[dict], units, peak: int, *, step: str, tag: str):
    """B6: reopen the core file of the last file-store record after its checks, or build the store from the
    decoded scenes; one scls_core_store record either way. Returns (store, facts)."""
    log = ctx.log
    path = xnet.core_file_path()
    t0 = time.perf_counter()
    reopened = os.path.lexists(path)
    if reopened:
        _check_orphan(ctx)
        ev = _file_store_event(ctx) or {}
        if ev.get("units_sha256") != units.sha256 or _stale(ctx, ev):
            raise xrun.RunRefused(f"{CORE_FILE_REL} holds other units or cores of caches that changed since (A6): "
                                  f"move it to the Trash first")
        _a7(ctx, ev.get("provenance"), STORE_KIND, CORE_FILE_REL)
        if os.path.islink(path) or os.path.getsize(path) != units.n * xnet.CORE_BYTES \
                or xrun.sha256_file(path) != ev.get("cores_sha256"):
            _stop(f"{CORE_FILE_REL} differs from its store record: stop and ask the author", "scls_core_file_changed",
                  file=CORE_FILE_REL)
        facts = {k: ev.get(k) for k in STORE_FACTS}
        store = xnet.FileCoreStore(path, units.n, facts)
    else:
        builder = xnet.CoreStoreBuilder(units, peak_bytes=peak, file_path=path,
                                        limit_bytes=xnet.CORE_MEMORY_LIMIT_BYTES, step=step)
        try:
            for s in scenes:
                dec = x_crops._decode(ctx, s)
                builder.add_scene(s["k"], dec.vv, dec.vh)
                del dec
            store = builder.finish()
        except BaseException as exc:
            _abort_build(ctx, builder, step=step, tag=tag, exc=exc)
            raise
        facts = store.facts()
    log.append_event(xrun.make_record(
        STORE_KIND, step=step, tag=tag, reopened=reopened, **facts,
        file_rel=CORE_FILE_REL if facts["choice"] == "file" else None, run_peak_bytes=peak,
        seconds=round(time.perf_counter() - t0, 3), inputs=_d_inputs(ctx),
        provenance=_provenance(ctx, STORE_KIND), gate_report_sha256=ctx.gate_sha))
    return store, facts


def _abort_build(ctx, builder, *, step: str, tag: str, exc: BaseException) -> None:
    """B6 after a failed build (a stop, a disk pause, a crash): CoreStoreBuilder.abort closes and moves a partial
    core file to the Trash (scls_cleanup, what partial_core_file; it has no store record and is never reopened,
    so on exit 3 too). F3 (fixer round 1 of R2c): when ``exc`` is a stop the record carries cause stop and the
    stop reason and the stop record lists it; a failure of the move is logged (scls_cleanup, what
    cleanup_failed, target partial_core_file; cause interrupted_build unless a stop) and neither it nor a failed
    record ever masks ``exc``, which the caller re-raises."""
    try:
        moved = builder.abort()
        fields = None if moved is None else {"what": "partial_core_file", **moved}
    except Exception as e:  # noqa: BLE001
        fields = _failed("partial_core_file", xnet.CORE_FILE_NAME, e)
    if fields is None:
        return
    if isinstance(exc, STOP_EXCEPTIONS):
        _cleanup_event(ctx, step, _stop_reason(exc), fields)
        return
    extra = {"cause": "interrupted_build"} if fields["what"] == "cleanup_failed" else {}
    try:
        ctx.log.append_event(xrun.make_record(CLEANUP_KIND, step=step, tag=tag, **extra, **fields))
    except Exception:  # noqa: BLE001  (never masks the original exception)
        pass


def _close(store) -> None:
    if isinstance(store, xnet.FileCoreStore):
        store.close()


def _open_starts(log: xrun.Phase1Log) -> List[Tuple[str, dict]]:
    """(tag, start event) of the models whose training started and has no record yet."""
    out = []
    for tag in TAGS:
        if log.get(key_of(tag)) is None:
            st = _events(log, key_of(tag), event="start", segment=1)
            if st:
                out.append((tag, st[-1]))
    return out


def _peak(args) -> int:
    g = args.train_peak_gib
    if g is None:
        raise xrun.RunRefused("train needs --train-peak-gib G (B6: the training peak in GiB, counted towards the "
                              "28 GiB switch of the core store)")
    if not (math.isfinite(g) and 0.0 < g <= PEAK_MAX_GIB):
        raise xrun.RunRefused(f"--train-peak-gib must lie in (0, {PEAK_MAX_GIB:g}]")
    return int(round(g * xrun.GiB))


def _segment(ctx, *, tag: str, spec, model, store, units, split, segment: int, resume: bool):
    """One training segment (xnet.train_scls) under the network guard: (result, network attempts). A crash (any
    exception but a refusal or a stop; a disk pause included, E2) is logged as a crash event and re-raised."""
    log, key = ctx.log, key_of(tag)
    with xnet.network_guard() as guard:
        try:
            res = xnet.train_scls(spec, model, store, units, split, checkpoint_path=xnet.scls_checkpoint_path(tag),
                                  emit=lambda r: log.append_event(dict(r, segment=segment)), device=DEVICE,
                                  swap=lambda: xnet.swap_usage(run=COND_RUN), step=key, resume=resume,
                                  clock=EPOCH_CLOCK)
        except (xrun.RunRefused, xrun.RunStop):
            raise
        except Exception as e:
            ends = _events(log, EPOCH_KIND, tag=tag)
            log.append_event(xrun.make_record(
                key, event="crash", tag=tag, segment=segment,
                last_epoch_ended=int(ends[-1]["epoch"]) if ends else None, error=type(e).__name__,
                message=xrun.scrub_text(str(e))[:500], disk_pause=isinstance(e, xrun.DiskPause)))
            raise
    return res, len(guard.attempts)


def _trash_checkpoint(tag: str) -> List[dict]:
    ck = xnet.scls_checkpoint_path(tag)
    return [xnet.discard_checkpoint(ck, tag=tag)] if os.path.lexists(ck) else []


def _cleanup_event(ctx, step: str, reason: object, fields: dict) -> None:
    """One scls_cleanup record of the cleanup after a stop (cause stop), listed for the stop record too
    (ctx.scls_stop_cleanup). A failure to log it is ignored: the cleanup never masks the stop."""
    ctx.scls_stop_cleanup = list(getattr(ctx, "scls_stop_cleanup", None) or []) + [
        {k: fields[k] for k in ("what", "target", "file", "moved_to", "error") if k in fields}]
    try:
        ctx.log.append_event(xrun.make_record(CLEANUP_KIND, step=step, cause="stop", stop_reason=reason,
                                              tag=getattr(ctx, "scls_tag", None), **fields))
    except Exception:  # noqa: BLE001  (F3: a failed cleanup never masks the stop)
        pass


def _failed(target: str, name: str, e: BaseException) -> dict:
    return {"what": "cleanup_failed", "target": target, "file": name,
            "error": xrun.scrub_text(f"{type(e).__name__}: {e}")[:300]}


def _stop_reason(exc: BaseException) -> object:
    """The stop reason of an exception of STOP_EXCEPTIONS, as ``_mapped`` and guarded_run record it."""
    if isinstance(exc, xrun.RunStop):
        return exc.record_fields.get("reason")
    return "d_walk" if isinstance(exc, x_g0x.RuleStop) else type(exc).__name__


def _trash_checkpoint_on_stop(ctx, tag: str, step: str, reason: str) -> List[dict]:
    """B14 second_crash (and F3): the checkpoint (the partial weights) to the Trash with an scls_cleanup record
    (cause stop); a failed move (or a refused path) is logged (what cleanup_failed) and never masks the stop.
    Returns the moved checkpoint facts for the stop record ("moved")."""
    try:
        ck = xnet.scls_checkpoint_path(tag)
        if not os.path.lexists(ck):
            return []
        moved = xnet.discard_checkpoint(ck, tag=tag)
    except Exception as e:  # noqa: BLE001
        _cleanup_event(ctx, step, reason, _failed("checkpoint", xnet.checkpoint_name(tag), e))
        return []
    _cleanup_event(ctx, step, reason, {"what": "checkpoint", **moved})
    return [moved]


def _discard_after_stop(ctx, step: str, reason: object) -> None:
    """F3 (code round R2c): after a stop of train, resume or score-d2 the temporary core file, if present, goes to
    the Trash (scls_cleanup, what core_file, cause stop); any store holding it was closed by the run before the
    stop left it. A failed move (or a refused path) is logged (what cleanup_failed) and the file stays; nothing
    is raised."""
    try:
        path = xnet.core_file_path()
        if not os.path.lexists(path):
            return
        size = int(os.lstat(path).st_size)
        moved = xrun.move_to_trash(path, label="scls_cores")
    except Exception as e:  # noqa: BLE001
        _cleanup_event(ctx, step, reason, _failed("core_file", xnet.CORE_FILE_NAME, e))
        return
    _cleanup_event(ctx, step, reason, {"what": "core_file", "file": path.name, "moved_to": moved, "bytes": size})


def _finish(ctx, *, tag: str, c11: Mapping[str, object], chain: dict, r1: dict, res, split, units,
            store_facts: dict, peak: int, sessions: List[dict], restart: Optional[dict], attempts: int
            ) -> Tuple[int, str]:
    log, key = ctx.log, key_of(tag)
    arch = str(c11["arch"])
    backbone = {"file": c11["chosen"]["file"], "sha256": c11["chosen"]["sha256"]}
    meta = {**xnet.weights_meta(res, split), "backbone": backbone, "units_sha256": units.sha256}
    data = xnet.weights_bytes(res.best_state, arch=arch, tag=tag, size=res.size, meta=meta)
    wsha = xrun.sha256_bytes(data)
    auc = xnet.auc_log_bytes(res, split, arch=arch, backbone=backbone, weights_sha256=wsha)
    root = xrun.weights_root(None)
    xrun.pre_write_check(root, len(data) + len(auc), step=key)
    xrun.atomic_write_bytes(root / Path(weights_rel(tag)).name, data, what="S-CLS weights")
    w2 = xrun.atomic_write_bytes(root / Path(auc_rel(tag)).name, auc, what="S-CLS AUC log")
    if xrun.sha256_file(root / Path(weights_rel(tag)).name) != wsha:
        raise RuntimeError("the S-CLS weights differ from their bytes after the write")
    rec = xrun.make_record(
        key, tool=TOOL, gate_report_sha256=ctx.gate_sha, tag=tag, size=int(res.size), arch=arch,
        c11=bool(c11.get("in_force")), backbone=backbone, spec=_spec_dict(res.spec), epochs=int(res.spec.epochs),
        epochs_completed=res.epochs_completed, best_epoch=res.best_epoch, best_auc=res.best_auc, aucs=list(res.aucs),
        losses=list(res.losses), selection=xnet.SELECTION, resumed=restart is not None,
        infra_restarts=0 if restart is None else 1, resumed_from=res.resumed_from,
        weights={"file": weights_rel(tag), "sha256": wsha, "bytes": len(data)},
        auc_log={"file": auc_rel(tag), "sha256": w2["sha256"], "bytes": len(auc)}, split=split.facts(),
        units=units.facts(), core_store=store_facts, peak_bytes=peak, chain=chain, r1=r1, segments=sessions,
        inputs=_d_inputs(ctx), provenance=_provenance(ctx, WEIGHTS_KIND),
        device=str(DEVICE), network_attempts=attempts, network_attempts_run=_run_attempts(ctx), environment=ctx.env)
    log.write_once(key, rec)
    for moved in _trash_checkpoint(tag):
        log.append_event(xrun.make_record(CLEANUP_KIND, step=key, what="checkpoint", tag=tag, **moved))
    lines = [f"S-CLS model {tag} ({arch}, {res.size} px): {res.epochs_completed} epochs, best epoch {res.best_epoch} "
             f"with validation AUC {res.best_auc:.6f}"
             f"{', resumed once after a crash (infrastructure restart)' if restart is not None else ''}",
             f"weights {weights_rel(tag)} (SHA-256 {wsha}), AUC log {auc_rel(tag)}; core store {store_facts['choice']}"]
    return EXIT_OK, log.write_summary(f"x_scls train {tag}", lines)


# ------------------------------------------------------------------ c11


def run_c11(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    x_phase1._require_no_hold(ctx)
    if args.source is None:
        raise xrun.RunRefused("c11 needs --source FOLDER (the folder that holds the two released checkpoints; there "
                              "is no default)")
    if log.get(KEY_C11) is not None:
        raise xrun.WriteOnceRefused("phase1.c11 is written once (the backbone decision is made)")
    src = xrun.guard_path(args.source, "checkpoint folder")
    root = xrun.weights_root(None)
    if os.path.islink(src) or not src.is_dir():
        raise xrun.RunRefused("--source is not a folder")
    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(root)):
        raise xrun.RunRefused("--source is the weights folder itself")
    with xnet.network_guard():
        built = xnet.build_scls(src, names=tuple(CHECKPOINT_NAMES))
    target = root / built.file
    rel = f"{xrun.WEIGHTS_ROOT_REL}/{built.file}"
    if os.path.lexists(target) and (os.path.islink(target) or xrun.sha256_file(target) != built.sha256):
        raise xrun.RunRefused(f"{rel} exists with other content: refused (never replaced)")
    disk = xrun.start_guard(root, built.bytes, step="c11")
    xrun.pre_write_check(root, built.bytes, step="c11")
    w = xrun.atomic_write_bytes(target, built.data, what="S-CLS backbone copy", identical_ok=True)
    if xrun.sha256_file(target) != built.sha256:
        raise RuntimeError("the backbone copy differs from its source after the write")
    f = built.facts()
    if built.c11:
        reason = (f"C11 in force ({xnet.C11_REASON}: no GoogLeNet file in the source folder); ResNet-50 loads "
                  f"strictly with the same recipe")
    else:
        reason = ("GoogLeNet loads strictly (aux_logits=False, transform_input=False, aux keys dropped): C11 not in "
                  "force")
    rec = xrun.make_record(
        KEY_C11, tool=TOOL, gate_report_sha256=ctx.gate_sha, in_force=bool(built.c11), arch=built.arch, reason=reason,
        chosen={"file": rel, "name": built.file, "sha256": built.sha256, "bytes": built.bytes}, files=f["files"],
        googlenet_failure=f["googlenet_failure"], dropped_aux_keys=f["dropped_aux_keys"],
        copy={"file": rel, "existed": bool(w["existed"]), "sha256_file": None},
        disk={"start": x_phase1._guard_numbers(disk)}, environment=ctx.env)
    log.write_once(KEY_C11, rec)
    lines = [f"S-CLS backbone: {built.arch} ({reason})", f"copied to {rel} (SHA-256 {built.sha256})"]
    return EXIT_OK, log.write_summary("x_scls c11", lines)


# ------------------------------------------------------------------ train and resume


def run_train(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    _common(ctx)
    if log.get(KEY_SCORES) is not None:
        raise xrun.RunRefused("P1-20 order: no S-CLS training after the D2 scores (phase1.scls_d2_scores exists; "
                              "score-d2 runs last and moves the temporary core file to the Trash)")
    tag = "half" if args.half else str(args.size)
    key = key_of(tag)
    ctx.scls_tag = tag
    c11 = _c11(ctx)
    chain = _require_chain(ctx)
    if log.get(key) is not None:
        raise xrun.WriteOnceRefused(f"model {tag} is trained (phase1.{key} exists): a second training is refused")
    interrupted = _open_starts(log)
    if interrupted:
        raise xrun.RunRefused(f"the training of model {interrupted[0][0]} started and did not finish: after a crash "
                              f"use x_scls.py resume")
    peak = _peak(args)
    root = xrun.weights_root(None)
    for rel in (weights_rel(tag), auc_rel(tag)):
        if os.path.lexists(root / Path(rel).name):
            raise xrun.RunRefused(f"{rel} exists without a record: move it away first")
    if os.path.lexists(xnet.scls_checkpoint_path(tag)):
        raise xrun.RunRefused(f"the checkpoint of model {tag} exists without a started run: move it to the Trash first")
    _check_orphan(ctx)
    r1, scenes, units = _units(ctx)
    split = xnet.scls_split(units, half=tag == "half", share=SCLS_VAL_SHARE)
    other = log.get(key_of("400" if tag == "800" else "800")) if tag != "half" else None
    if isinstance(other, Mapping) and (other.get("split") or {}).get("sha256") != split.sha256:
        _stop("the split differs from the one the other full model was trained on (one split serves the 800 and "
              "400 px models): stop and ask the author", "scls_split_changed", tag=tag)
    spec = SPEC(tag)
    disk = xrun.start_guard(xrun.scls_tmp_root(None), TRAIN_PLANNED_BYTES + _core_planned(units), step=key)
    with _lock(ctx, key) as sess:
        model = _model(c11)
        store, store_facts = _open_store(ctx, scenes, units, peak, step=key, tag=tag)
        try:
            log.append_event(xrun.make_record(
                key, event="start", tag=tag, segment=1, size=int(spec.size), spec=_spec_dict(spec), peak_bytes=peak,
                train_peak_gib=float(args.train_peak_gib), split_sha256=split.sha256, units_sha256=units.sha256,
                store={"choice": store_facts["choice"], "cores_sha256": store_facts["cores_sha256"]},
                backbone_sha256=c11["chosen"]["sha256"], arch=c11["arch"], gate_report_sha256=ctx.gate_sha,
                lock=sess.fields(), disk={"start": x_phase1._guard_numbers(disk)}))
            res, attempts = _segment(ctx, tag=tag, spec=spec, model=model, store=store, units=units, split=split,
                                     segment=1, resume=False)
        finally:
            _close(store)
        sessions = [{"segment": 1, **sess.fields()}]
    return _finish(ctx, tag=tag, c11=c11, chain=chain, r1=r1, res=res, split=split, units=units,
                   store_facts=store_facts, peak=peak, sessions=sessions, restart=None, attempts=attempts)


def _checkpoint_facts(tag: str, spec, split, units) -> Optional[dict]:
    """Facts of the resume checkpoint (None if there is none); a checkpoint of another run refuses."""
    ck = xnet.scls_checkpoint_path(tag)
    if not os.path.lexists(ck):
        return None
    c = xnet.read_checkpoint(ck)
    if (c.get("tag"), c.get("spec"), c.get("split_sha256"), c.get("units_sha256")) != \
            (tag, _spec_dict(spec), split.sha256, units.sha256):
        raise xrun.RunRefused(f"{ck.name} belongs to another run (tag, settings, split or units differ)")
    return xnet.checkpoint_facts(ck)


def run_resume(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    interrupted = _open_starts(log)
    if not interrupted:
        raise xrun.RunRefused("no interrupted S-CLS training to resume")
    tag, start = interrupted[-1]
    key = key_of(tag)
    ctx.scls_tag = tag
    c11 = _c11(ctx)
    chain = _require_chain(ctx)
    restarts = _events(log, "infra_restart", step="resume", tag=tag)
    r1, scenes, units = _units(ctx)
    split = xnet.scls_split(units, half=tag == "half", share=SCLS_VAL_SHARE)
    spec = SPEC(tag)
    if (split.sha256, units.sha256, _spec_dict(spec), c11["chosen"]["sha256"]) != \
            (start.get("split_sha256"), start.get("units_sha256"), start.get("spec"), start.get("backbone_sha256")):
        raise xrun.RunRefused("the split, units, settings or backbone differ from the interrupted run's (B14: the "
                              "same configuration)")
    peak = int(start["peak_bytes"])
    ck_facts = _checkpoint_facts(tag, spec, split, units)
    _check_orphan(ctx)
    # E2: the A11 start guard before the lock and before the infra_restart record (a pause here, exit 3, does
    # not use up the one resume of B14)
    disk = xrun.start_guard(xrun.scls_tmp_root(None), TRAIN_PLANNED_BYTES + _core_planned(units), step="resume")
    with _lock(ctx, "resume", wait=False) as sess:
        if restarts:
            moved = _trash_checkpoint_on_stop(ctx, tag, "resume", "second_crash")
            _stop(f"B14: the resumed training of model {tag} crashed too (a second crash): stop and ask the author; "
                  f"the partial weights were moved to the Trash", "second_crash", tag=tag, moved=moved)
        ends = _events(log, EPOCH_KIND, tag=tag)
        if ck_facts is None and ends:
            _stop(f"B14: epochs of model {tag} ended but its checkpoint is gone: stop and ask the author",
                  "scls_no_checkpoint", tag=tag)
        model = _model(c11)
        store, store_facts = _open_store(ctx, scenes, units, peak, step="resume", tag=tag)
        try:
            if store_facts.get("cores_sha256") != (start.get("store") or {}).get("cores_sha256"):
                _stop(f"B14: the cores of model {tag} differ from those of the interrupted run (the same configuration "
                      f"needs the same cores): stop and ask the author", "scls_cores_changed", tag=tag)
            crash = _events(log, key, event="crash", segment=1)
            restart = xrun.make_record(
                "infra_restart", step="resume", tag=tag, segment=2,
                cause="crash event logged" if crash else "the run ended without a record (hard kill or power loss)",
                disk_pause=bool(crash and crash[-1].get("disk_pause")),
                last_epoch_ended=int(ends[-1]["epoch"]) if ends else None, checkpoint=ck_facts, lock=sess.fields(),
                not_c10=True, gate_report_sha256=ctx.gate_sha, disk={"start": x_phase1._guard_numbers(disk)})
            log.append_event(restart)
            try:
                res, attempts = _segment(ctx, tag=tag, spec=spec, model=model, store=store, units=units, split=split,
                                         segment=2, resume=ck_facts is not None)
            except (xrun.DiskPause, xrun.RunRefused, xrun.RunStop):
                raise
            except Exception:
                moved = _trash_checkpoint_on_stop(ctx, tag, "resume", "second_crash")
                _stop(f"B14: the resumed training of model {tag} crashed (a second crash): stop and ask the author; "
                      f"the partial weights were moved to the Trash", "second_crash", tag=tag, moved=moved)
        finally:
            _close(store)
        sessions = [{"segment": 1, "acquired_utc": (start.get("lock") or {}).get("acquired_utc")},
                    {"segment": 2, **sess.fields()}]
    return _finish(ctx, tag=tag, c11=c11, chain=chain, r1=r1, res=res, split=split, units=units,
                   store_facts=store_facts, peak=peak, sessions=sessions, restart=restart, attempts=attempts)


# ------------------------------------------------------------------ score-d2


def run_score(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    if log.get(KEY_SCORES) is not None:
        raise xrun.WriteOnceRefused(f"the D2 scores are written once (phase1.{KEY_SCORES} exists)")
    untrained = [tag for tag in TAGS if not isinstance(log.get(key_of(tag)), Mapping)]
    if untrained:
        raise xrun.RunRefused(f"P1-20 order: score-d2 runs after the three models are trained (800, 400, half); "
                              f"missing: {', '.join(untrained)} (run x_scls.py train for them first)")
    half = log.get(key_of("half"))
    ctx.scls_tag = "half"
    chain = _require_chain(ctx)
    stale = _stale(ctx, half)
    if stale:
        raise xrun.RunRefused(f"the half-split model was trained on caches that changed since "
                              f"({x_phase1._names_text(stale)}): stale (A6)")
    _a7(ctx, half.get("provenance"), WEIGHTS_KIND, "the half-split model")
    wsha = str((half.get("weights") or {}).get("sha256"))
    wpath = xrun.weights_root(None) / Path(weights_rel("half")).name
    if os.path.islink(wpath) or not wpath.is_file() or xrun.sha256_file(wpath) != wsha:
        raise xnet.WeightsMismatch(f"{weights_rel('half')} is missing or differs from the SHA-256 of its record")
    _check_orphan(ctx)
    r1, scenes, units = _units(ctx)
    if units.sha256 != (half.get("units") or {}).get("sha256"):
        raise xrun.RunRefused("the units differ from those the half-split model was trained on (A6)")
    d2 = xphase1.d_sets(ctx.d)["D2"]
    planned = SCORE_PLANNED_PER_SCENE * len(d2) + _core_planned(units)
    disk = xrun.start_guard(xrun.cache_root(None), planned, step="score-d2")
    loader = WEIGHTS_LOADER if WEIGHTS_LOADER is not None else xnet.load_scls_weights
    out: Dict[str, dict] = {}
    with _lock(ctx, "score-d2") as sess, xnet.network_guard() as guard:
        # the guard covers the weights load, the store and the scoring loop (network_attempts of the record)
        weights = loader(wpath, sha256=wsha, device=DEVICE)
        store, store_facts = _open_store(ctx, scenes, units, int(half["peak_bytes"]), step="score-d2", tag="half")
        try:
            prov = _provenance(ctx, SCORE_KIND)
            for s in scenes:
                sid = s["scene"]
                if sid not in d2:
                    continue
                grid = xnet.scls_score_grid(weights, store, units, s["k"], device=DEVICE)
                um = np.asarray(s["validity"].unit_mask, dtype=bool)
                if grid.dtype != np.float64 or grid.shape != um.shape or not np.isfinite(grid[um]).all() \
                        or not np.isnan(grid[~um]).all():
                    _stop(f"{sid}: the D2 scores are not finite exactly at the units: stop and ask the author",
                          "scls_scores_invalid", scene=sid)
                rel = x_cachelist.scene_cache_path(sid, SCORE_KIND)
                path = xrun.cache_root(None) / sid / f"{SCORE_KIND}.npz"
                xrun.pre_write_check(path.parent, grid.nbytes + SCORE_PLANNED_PER_SCENE, step="score-d2")
                meta = {"format": SCORE_FORMAT, "scene": sid, "kind": SCORE_KIND, "tag": "half", "size": 800,
                        "weights_sha256": wsha, "units_sha256": units.sha256, "shape": list(um.shape),
                        "n_units": int(um.sum()), "device": str(DEVICE)}
                wc = xrun.write_cache_npz(path, {SCORE_ARRAY: grid}, meta, provenance=prov, record_name=rel,
                                          identical_ok=True)
                out[sid] = {"file": rel, "sha256": wc["sha256"], "bytes": wc["bytes"], "shape": list(um.shape),
                            "n_units": int(um.sum()), "n_finite": int(np.isfinite(grid).sum())}
        finally:
            _close(store)
        lock = sess.fields()
    rec = xrun.make_record(
        KEY_SCORES, tool=TOOL, gate_report_sha256=ctx.gate_sha, weights={"file": weights_rel("half"), "sha256": wsha},
        tag="half", d2=list(d2), scenes=out, provenance=prov, core_store=store_facts, chain=chain, r1=r1,
        inputs=_d_inputs(ctx), units_sha256=units.sha256, device=str(DEVICE), lock=lock,
        network_attempts=len(guard.attempts), network_attempts_run=_run_attempts(ctx),
        disk={"start": x_phase1._guard_numbers(disk)}, environment=ctx.env)
    log.write_once(KEY_SCORES, rec)
    moved = xnet.discard_core_file(store)
    if moved is not None:
        log.append_event(xrun.make_record(CLEANUP_KIND, step="score-d2", what="core_file", tag="half", **moved))
    lines = [f"D2 scores of the half-split model: {len(out)} scenes, {sum(v['n_units'] for v in out.values())} units "
             f"(float64 logits, NaN off the units) under {xrun.CACHE_ROOT_REL}/<scene>/{SCORE_KIND}.npz",
             "temporary core file moved to the Trash" if moved is not None else "core store in memory (no file)"]
    return EXIT_OK, log.write_summary("x_scls score-d2", lines)


# ------------------------------------------------------------------ entry

RUNNERS = {"c11": run_c11, "train": run_train, "resume": run_resume, "score-d2": run_score}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="S-CLS of phase 1 (rule version 4.0, sections 4, 14 C11; code round "
                                             "R2b).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase1._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    lock = argparse.ArgumentParser(add_help=False)
    lock.add_argument("--lock-timeout", type=float, default=None,
                      help="seconds to wait for the MPS lock (default: wait); the lock is never removed")
    pc = sub.add_parser("c11", parents=[common], help="the backbone decision of s4 and C11 (B17)")
    pc.add_argument("--source", type=x_phase1._path, default=None,
                    help="the folder that holds the two released checkpoints (required; no default)")
    pt = sub.add_parser("train", parents=[common, lock], help="train one S-CLS model (s4, B1 to B6)")
    which = pt.add_mutually_exclusive_group(required=True)
    which.add_argument("--size", type=int, choices=(800, 400), default=None, help="a full model on the full split")
    which.add_argument("--half", action="store_true", help="the half-split model (800 px, trained on D1)")
    pt.add_argument("--train-peak-gib", type=float, default=None,
                    help="B6: the training peak in GiB (required), counted towards the 28 GiB switch")
    sub.add_parser("resume", parents=[common], help="the one resume after a crash (B14; never waits for the lock)")
    sub.add_parser("score-d2", parents=[common, lock], help="the half-split model's logits on D2")
    return ap


def _preflight(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> "x_phase1.Ctx":
    """The freeze, the draw tool's view of it, the pins with the run environment (A12) and the read gate, in
    this order, before anything else (as x_crops and x_detector)."""
    freeze = xroot.verify_freeze(project)
    rule_check = x_draw.verify_freeze(project)
    env = xrun.run_environment()
    if env_out is not None:
        env_out["environment"] = env
    gate = xroot.open_gate(xroot.data_root(args.root))
    return x_phase1.Ctx(args=args, project=Path(project), log=log, gate=gate,
                        gate_sha=x_phase1._gate_sha(gate, project), freeze=freeze, rule_check=rule_check,
                        pins=env["pins"], env=env)


def _body(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> Tuple[int, str]:
    """The subcommand (``_mapped``); then F3 (code round R2c): after a stop of train, resume or score-d2 the
    temporary core file goes to the Trash before guarded_run writes the stop record, which lists the cleanup
    (with the checkpoint of a second_crash). The cleanup runs inside xnet.network_guard and never masks the stop
    (fixer round 1). Exit 2 and exit 3 touch nothing here."""
    holder: dict = {}
    try:
        return _mapped(args, project, log, env_out, holder)
    except xrun.RunStop as e:
        ctx = holder.get("ctx")
        if ctx is None or args.cmd not in STOP_CLEANUP_CMDS:
            raise
        reason = e.record_fields.get("reason")
        try:
            with xnet.network_guard():
                _discard_after_stop(ctx, args.cmd, reason)
        except Exception as ex:  # noqa: BLE001  (F3: a failed cleanup never masks the stop)
            _cleanup_event(ctx, args.cmd, reason, _failed("core_file", xnet.CORE_FILE_NAME, ex))
        done = list(getattr(ctx, "scls_stop_cleanup", None) or [])
        if done and not e.record_written:
            e.record_fields["cleanup"] = done
        raise


def _mapped(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict], holder: dict) -> Tuple[int, str]:
    """The freeze first, then the pins and the gate, then the subcommand, all inside xnet.network_guard;
    refusals and stops mapped as in x_detector. The context goes into ``holder`` once it exists."""
    try:
        with xnet.network_guard() as outer:
            ctx = _preflight(args, project, log, env_out)
            ctx.outer_guard = outer
            holder["ctx"] = ctx
            return RUNNERS[args.cmd](ctx)
    except (xrun.ProjectPathRefused, x_holds.RealLogRefused, x_holds.HoldLogError) as e:
        raise xrun.RunRefused(str(e)) from None
    except x_g0x.RuleStop as e:
        raise xrun.RunStop(str(e), record_fields={"reason": "d_walk"}) from None
    except (x_g0x.Refused, x_draw.DrawRefused, x_phase1.x_download.Refused) as e:
        raise xrun.RunRefused(str(e)) from None
    except xlabels.LabelValueError as e:
        raise xrun.RunStop(f"{e}: stop and ask the author", record_fields={"reason": type(e).__name__}) from None


def main(argv=None, *, project: Optional[Path] = None) -> int:
    """CLI entry. ``project`` (the folder with the frozen files and logs/x_draw.json) is injectable for tests
    only; the command line cannot change it."""
    proj = Path(project) if project is not None else PROJECT
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else xrun.EXIT_REFUSED
    try:
        x_phase1._refuse_public(args, PATH_ARGUMENTS)
        log = xrun.Phase1Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_scls: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return xrun.EXIT_REFUSED
    env: dict = {}
    return xrun.guarded_run(args.cmd, lambda: _body(args, proj, log, env), log=log, extra=lambda: env)


if __name__ == "__main__":
    sys.exit(main())
