"""Detector of phase 1 (code round R2a of xview3_dev/PHASE1_PLAN.md, section 3 P1-04; rule version 4.0).

Rule sections 7.1 (training), 7.3 (inference), 8.3 and 8.7 (matching, AP_pt), 8.12 (c_F1), 12 (G2) and 14
(C10), with the author answers B7 to B14 and B18 of 8 Dec 2026 (22:15Z), the decisions D1 to D3 of 9 Dec 2026
and the frozen names of answer R1-Q11:

  x_detector.py prepare --source FILE --origin TEXT
  x_detector.py dry-run [--lock-timeout S]
  x_detector.py train [--lock-timeout S]
  x_detector.py resume
  x_detector.py g2 [--lock-timeout S]
  x_detector.py cf1
  x_detector.py c10 --kind {labels,coordinates,channels} --case {crop_builder,shared} --reason TEXT --fix REF
  x_detector.py retrain [--lock-timeout S]
  x_detector.py report-g2-failed --reason {no_fix_found,failed_after_c10}

(every subcommand also takes --root DEST, the data root, default xroot.data_root(None)).

Every run starts with the freeze (xroot.verify_freeze, then the draw tool's view of it), the pins with the run
environment (A12) and the read gate, refuses while a driver hold is open and (all but prepare) unless D, C1
and the D-sets record of ``x_phase1.py check`` still hold. Ultralytics runs offline (xnet.offline_env and
check_offline); every subcommand runs inside xnet.network_guard; every run writes its record before its
summary.

* prepare: copies the COCO checkpoint named on the command line (the path is never in code) to
  weights/yolo11s_coco.pt with weights/yolo11s_coco.pt.sha256 (atomic, write once; a different existing file
  refuses). B18 provenance from the zip members and the pickle opcodes of the checkpoint (pickletools, never
  unpickled): the training dataset named by the embedded training arguments, the Ultralytics version, the
  date and the licence name. A checkpoint whose arguments do not name COCO, or whose facts cannot be read, is
  a stop. Record phase1.detector_prepare.
* dry-run: the final configuration (``train_config``) with epochs 2 under the MPS lock (xnet.mps_session, B9
  conditions). t_epoch = end of epoch 2 minus end of epoch 1, both read from EPOCH_CLOCK in the in-loop
  on_fit_epoch_end callback of Ultralytics (after validation and the checkpoint save; the call of the final
  best.pt evaluation is ignored, B7). E = rule_v3.epochs_for(t_epoch), patience = rule_v3.patience_for(E).
  The dry-run weights go to the Trash (logged in the record). The first start event is the single-use marker:
  a second dry run refuses, except under B8 (a crash before epoch 2 ended: one rerun, logged in its start
  event, the crashed run's weights to the Trash; a second such crash or a crash after epoch 2 is a stop).
  Record phase1.detector_dry_run.
* train: the configuration from the rule constants (imgsz 800, batch 16, seed 0, deterministic, plots off,
  hsv_h 0, hsv_s 0, hsv_v 0.2, flipud 0.5, fliplr 0.5, workers and every other argument at its default, B10)
  with E and patience from the dry-run record (refused without it), project = xrun.ultralytics_runs_root().
  The 14 h limit counts in wall time (WALL_CLOCK) from the first acquisition of the MPS lock, across segments;
  the start is persisted in the start event. Deadline checks run at every batch end, validation batch end and
  epoch end (a cooperative TrainingTimeout; the Ultralytics time argument is not used, since it changes the
  epoch count). After each epoch the complete best.pt, if it changed, is copied atomically to the safe copy
  (runs folder, x_detector_safe/<run>_best.pt) and a detector_epoch event logs the free disk (an alarm below
  63 GiB) and the swap. At the end best.pt (stripped by Ultralytics) is frozen to weights/x_yolo11s_best.pt
  with its .sha256; at a timeout the safe copy is frozen instead and the timeout flag is set (s7.1 "the weights
  selected up to the timeout are used"). Record phase1.detector_training.
* resume (B14): at most one resume, from last.pt with the same configuration, within the same 14 h. Logged as
  an infra_restart event, never as C10. The lock is not waited for: a lock folder left by a hard kill refuses
  (exit 2) and is removed only by the author. A second crash (a crash event of segment 2, or a segment 2 that
  never ended) is a stop; the partial weights go to the Trash.
* g2 (B11): inference through xnet.XDetector at imgsz 800 with the s7.3 settings on every validation PNG of
  val.txt (each checked against the SHA-256 of the manifest before decoding, then passed exactly as decoded);
  no land post-filter. Ground truth per crop: the non-error label rows whose (row, col) lies in the crop's core
  (HIGH and MEDIUM count, LOW rows remove; rows outside the core are never candidates); xdetect.scene_match per
  crop, pooled, xdetect.ap_pt. The raw detections go to cache/xview3_detector/g2_detections.npz (float32
  boxes and confidences, crop offsets, provenance). Record phase1.g2 with pass or fail against 0.60.
* cf1: xdetect.f1_curve and choose_c_f1 on the cached detections only (float32 comparison, DEVIATIONS entry
  20), refused unless the cache verifies; the AP_pt of the g2 record must be reproduced exactly (else a stop).
  Record phase1.c_f1.
* c10 (s14 C10): the logged fix record (kind labels, coordinates or channels; case of B13: crop builder only
  or shared code; reason; fix reference) after a failed G2 and a new gate report. Record phase1.c10.
* retrain: one retrain after the c10 record with E and patience of the dry run and the hyperparameters of the
  first training (any difference refuses). Refused until the crop store was rebuilt after the fix, and for a
  shared-code fix until the labels caches (pass A of every D scene), C2-X, item 15 and G1 were re-run after it
  (records newer than the c10 record, under another gate report than the first G2). The new weights supersede
  the first (Trash, supersede records); the training record is re-run (the first moves to "reruns"); g2 and
  cf1 then run again on the retrained detector and keep their first records the same way. Refused once the
  g2_failed record exists (B12: no further retrain), as is c10.
* report-g2-failed (code round R2c, F1; B12 and B16): the formal report that G2 failed, allowed only while the
  latest g2 record fails (its own pass field against 0.60). --reason no_fix_found needs that no c10 record
  exists; --reason failed_after_c10 needs the complete C10 chain (the c10 record, the retrain, a g2 record of the
  retrained detector newer than the c10 record, and c_F1 on that detector) with G2 still failing. The g2 record
  must name the frozen weights, the current crop store (verified as cf1 does; the detector trained on it) and
  current labels caches (A6). Record phase1.g2_failed (write once): the
  reason, the AP_pt of G2 and the identity of the g2 record it refers to (xphase1.g2_identity), whether C10 was
  attempted, the c10 and (failed_after_c10) c_f1 records it follows. S-CLS (scripts/x_scls.py) runs after a
  failed G2 only with this record referring to the latest g2 record.

Exit codes: 0 done; 2 refused (nothing written, no record); 3 a disk pause (disk_pause record) or an internal
error (internal_error record; a first training crash ends this way, with a crash event, and is resumed with
resume); 4 a stop held for the author (stop record). Records carry scene IDs, project-relative names, counts,
times and numbers only (rail 8).

Hooks read at call time (tests replace them; the command line cannot): ENGINE (the trainer, default
``ultralytics_train``), DETECTOR_FACTORY (default xnet.XDetector), EPOCH_CLOCK (time.monotonic), WALL_CLOCK
(time.time), COND_RUN and COND_LOADAVG (the B9 readers of xnet.run_conditions), DEVICE ("mps"), LOCK_POLL_S.

The tool never runs on its own; the author runs it on the real D only after the gate report of the synthetic
tests is fresh. tests/test_x_detector_script.py runs it on synthetic crops behind a synthetic gate.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickletools
import re
import secrets
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import x_crops  # noqa: E402
import x_download  # noqa: E402
import x_draw  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_phase1  # noqa: E402
from sarscreen import rule_v3, xdetect, xlabels, xnet, xphase1, xroot, xrun  # noqa: E402

TOOL = "scripts/x_detector.py"
EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP = xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP
D_SPLIT = rule_v3.D_SPLIT
STORE_REL = xrun.CROP_ROOT_REL  # cache/xview3_crops
CROP_PX = rule_v3.CELL_PX  # 800: the crop is the core of a unit
IMGSZ = rule_v3.DET_IMGSZ  # 800: training and G2 inference (s7.1, s7.3, B11)
COCO_NAME = "yolo11s_coco.pt"
BEST_NAME = "x_yolo11s_best.pt"
SHA_SUFFIX = ".sha256"
COCO_REL = f"{xrun.WEIGHTS_ROOT_REL}/{COCO_NAME}"
BEST_REL = f"{xrun.WEIGHTS_ROOT_REL}/{BEST_NAME}"
G2_CACHE_NAME = "g2_detections.npz"
G2_CACHE_REL = f"{xrun.DETECTOR_CACHE_ROOT_REL}/{G2_CACHE_NAME}"
G2_CACHE_KIND = "g2_detections"
G2_CACHE_FORMAT = "x_detector g2 detections 1"
G2_PRODUCERS: Tuple[str, ...] = xrun.LEARNING_PRODUCERS["g2_detections"]  # inference path of the cache (A7)
WEIGHTS_KIND = "detector_weights"  # A7: the training record holds the SHA-256 of xrun.WEIGHTS_PRODUCERS
PATH_ARGUMENTS: Tuple[str, ...] = ("root", "source")  # every path argument: the public split is refused by name
ORIGIN_MAX = 300  # characters of the B18 origin text
KEY_PREPARE, KEY_DRY, KEY_TRAIN = "detector_prepare", "detector_dry_run", "detector_training"
KEY_G2, KEY_CF1, KEY_C10 = "g2", "c_f1", "c10"
KEY_G2_FAILED = xphase1.G2_FAILED_KEY  # "g2_failed" (code round R2c, F1)
G2_FAILED_REASONS = xphase1.G2_FAILED_REASONS  # ("no_fix_found", "failed_after_c10")
SAFE_FOLDER = "x_detector_safe"  # under the runs folder
RUN_DRY = "dry_run_{}"  # run names under the runs folder
RUN_OF_PHASE = {"train": "train", "retrain": "retrain"}
TIMEOUT_S = rule_v3.DET_TIMEOUT_H * 3600  # s7.1: 14 h
G2_THRESHOLD = rule_v3.G2_MIN_AP_PT  # s12 G2: AP_pt >= 0.60
C10_KINDS = ("labels", "coordinates", "channels")  # s14 C10
C10_CASES = ("crop_builder", "shared")  # B13
NOT_HYPERPARAMETERS = ("project", "name")  # config keys that name the run, not the training
TRAIN_PLANNED_BYTES = 2 << 30  # A11 start guard of a training run (checkpoints, safe copy, label caches)
G2_PLANNED_BYTES = 64 << 20
DISK_ALARM_BYTES = xrun.START_GUARD_BYTES  # P1 section 4: an alarm record below 63 GiB during training

# hooks, read at call time (see the module text)
ENGINE: Optional[Callable[["TrainSpec", "EpochMonitor"], dict]] = None
DETECTOR_FACTORY: Optional[Callable[..., object]] = None
EPOCH_CLOCK: Callable[[], float] = time.monotonic
WALL_CLOCK: Callable[[], float] = time.time
COND_RUN = None
COND_LOADAVG = None
DEVICE = xnet.DEFAULT_DEVICE
LOCK_POLL_S = 30.0
# the training constants of s7.1 (read at call time by train_config)
TRAIN_BATCH = rule_v3.DET_TRAIN_BATCH
TRAIN_SEED = rule_v3.DET_TRAIN_SEED
AUGMENT: Mapping[str, float] = rule_v3.DET_AUGMENT

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class TrainingTimeout(Exception):
    """The 14 h deadline passed during training (raised by an EpochMonitor callback)."""


class ProvenanceError(ValueError):
    """The B18 facts of a checkpoint cannot be read from its zip members and pickle opcodes."""


def _stop(message: str, reason: str, **fields) -> None:
    x_phase1._stop(message, reason, None, **fields)


# ------------------------------------------------------------------ B18: checkpoint facts without unpickling

_STRING_OPS = frozenset({"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING",
                         "STRING"})
_PUT_OPS = frozenset({"PUT", "BINPUT", "LONG_BINPUT"})
_GET_OPS = frozenset({"GET", "BINGET", "LONG_BINGET"})


def pickle_tokens(raw: bytes) -> List[Tuple[str, object]]:
    """The opcode stream of a pickle as tokens ("str", text) or ("op", name), read with pickletools.genops
    (nothing is executed or imported); memo gets are resolved to the token that was put, memo puts are no
    tokens. ProvenanceError if the bytes are not a well-formed pickle."""
    memo: Dict[int, Tuple[str, object]] = {}
    out: List[Tuple[str, object]] = []
    try:
        for op, arg, _pos in pickletools.genops(raw):
            name = op.name
            if name in _STRING_OPS:
                v = arg.decode("latin-1") if isinstance(arg, bytes) else str(arg)
                out.append(("str", v))
            elif name in _PUT_OPS:
                memo[int(arg)] = out[-1] if out else ("op", "?")
            elif name == "MEMOIZE":
                memo[len(memo)] = out[-1] if out else ("op", "?")
            elif name in _GET_OPS:
                out.append(memo.get(int(arg), ("op", "?")))
            else:
                out.append(("op", name))
    except Exception as e:  # noqa: BLE001  (any parse failure is a provenance failure)
        raise ProvenanceError(f"the checkpoint pickle is not well formed ({type(e).__name__})") from None
    return out


def _string_pairs(tokens: Sequence[Tuple[str, object]]) -> List[Tuple[int, str, str]]:
    return [(i, str(tokens[i][1]), str(tokens[i + 1][1])) for i in range(len(tokens) - 1)
            if tokens[i][0] == "str" and tokens[i + 1][0] == "str"]


def _basename(value: str) -> str:
    return PureWindowsPath(PurePosixPath(value).name).name


def _licence_name(text: str) -> str:
    """The licence name of the checkpoint's text without its link (for example "AGPL-3.0 License")."""
    head = re.split(r"\(|[A-Za-z][A-Za-z0-9+.\-]*:/{2}|w{3}\.", text, maxsplit=1)[0].strip(" ,;:")
    return head if head and xrun._bad_text(head) is None else "withheld"


def checkpoint_provenance(data: bytes) -> dict:
    """B18 facts of a torch zip checkpoint, read without unpickling: the members, the training dataset named by
    the embedded training arguments ("data" after "train_args"), the Ultralytics version, the date and the
    licence name (the last top-level "version", "date" and "license" strings). ProvenanceError if the file is
    not a zip checkpoint with one data.pkl or a fact is missing."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            pk = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
            if len(pk) != 1:
                raise ProvenanceError(f"the checkpoint holds {len(pk)} data.pkl members, not one")
            raw = zf.read(pk[0])
    except zipfile.BadZipFile:
        raise ProvenanceError("the checkpoint is not a torch zip checkpoint") from None
    tokens = pickle_tokens(raw)
    pairs = _string_pairs(tokens)
    starts = [i for i, t in enumerate(tokens) if t == ("str", "train_args")]
    data_value = next((v for i, k, v in pairs if k == "data" and starts and i > starts[0]), None)

    def last(key: str) -> Optional[str]:
        got = [v for _, k, v in pairs if k == key]
        return got[-1] if got else None

    version, date, licence = last("version"), last("date"), last("license")
    missing = [n for n, v in (("train_args data", data_value), ("version", version), ("date", date),
                              ("license", licence)) if not v]
    if missing:
        raise ProvenanceError(f"the checkpoint lacks {missing}")
    dataset = _basename(data_value)
    # s7.1 (YOLO11s is the only detector): the model object's configuration (Ultralytics keeps the yaml_file and
    # the scale letter of the model it built in model.yaml) and the "model" of the embedded training arguments
    yaml_files = sorted({_basename(v) for _, k, v in pairs if k == "yaml_file"})
    scales = sorted({v for _, k, v in pairs if k == "scale"})
    model_arg = next((v for i, k, v in pairs if k == "model" and starts and i > starts[0]), None)
    model_arg = _basename(model_arg) if model_arg else None
    arch = {"yaml_file": yaml_files[0] if len(yaml_files) == 1 else yaml_files or None,
            "scale": scales[0] if len(scales) == 1 else scales or None, "train_args_model": model_arg}
    return {"zip_members": len(names), "pickle_bytes": len(raw), "train_data": dataset,
            "train_data_names_coco": dataset.lower() in ("coco.yaml", "coco"),
            "ultralytics_version": version, "date": date, "license": _licence_name(licence),
            "architecture": arch, "architecture_is_yolo11s": architecture_is_yolo11s(arch),
            "read_without_unpickling": True}


# rule_v3.DETECTOR_ARCH ("YOLO11s") as Ultralytics names the configuration of a model: "yolo11s.yaml", scale "s"
ARCH_YAML_FILE = xphase1.YOLO11S_ARCHITECTURE["yaml_file"]
ARCH_SCALE = xphase1.YOLO11S_ARCHITECTURE["scale"]


def _model_stem(name: str) -> str:
    return PurePosixPath(_basename(name).lower()).stem


def architecture_is_yolo11s(arch: Mapping[str, object]) -> bool:
    """True if the configuration of a checkpoint's model names YOLO11s (s7.1): one yaml_file "yolo11s.yaml", one
    scale "s", and an embedded training "model" (if any names a YOLO model) that names yolo11s too."""
    yf, sc, ma = arch.get("yaml_file"), arch.get("scale"), arch.get("train_args_model")
    if not isinstance(yf, str) or yf.lower() != ARCH_YAML_FILE or sc != ARCH_SCALE:
        return False
    return not (isinstance(ma, str) and _model_stem(ma).startswith("yolo") and _model_stem(ma) != "yolo11s")


# ------------------------------------------------------------------ files: hashes, sidecars, copies


def sidecar_text(sha: str, name: str) -> str:
    """The .sha256 file of a frozen file: "<sha256>  <name>" (the line form of scripts/x_draw.py)."""
    return f"{sha}  {name}\n"


def sidecar_sha(path: Path) -> Optional[str]:
    p = xrun.guard_path(path, "SHA-256 file")
    if not p.is_file():
        return None
    parts = p.read_text(encoding="ascii", errors="replace").split()
    return parts[0] if parts and _SHA_RE.match(parts[0]) else None


def _replace_copy(src: Path, dst: Path) -> str:
    """Copy ``src`` over ``dst`` atomically (temporary file in the folder of dst, fsync, os.replace, fsync of
    the folder); returns the SHA-256 of the copy."""
    src = xrun.guard_path(src, "best.pt")
    dst = xrun.guard_path(dst, "safe copy")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    try:
        with open(src, "rb") as fi, open(tmp, "xb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    xrun._fsync_dir(dst.parent)
    return xrun.sha256_file(dst)


def _check_frozen(path: Path, rel: str, recorded: Optional[str], what: str) -> str:
    """A frozen file and its .sha256 file against the recorded SHA-256 (a missing or changed file is a stop)."""
    if not isinstance(recorded, str) or not _SHA_RE.match(recorded):
        raise xrun.RunRefused(f"no recorded SHA-256 of {rel}")
    p = xrun.guard_path(path, what)
    if not p.is_file():
        _stop(f"{rel} is missing: stop and ask the author", "file_missing", file=rel)
    got = xrun.sha256_file(p)
    if got != recorded:
        _stop(f"{rel}: the SHA-256 differs from its record: stop and ask the author", "file_changed", file=rel)
    side = sidecar_sha(p.with_name(p.name + SHA_SUFFIX))
    if side != recorded:
        _stop(f"{rel}{SHA_SUFFIX} does not hold the recorded SHA-256: stop and ask the author", "file_changed",
              file=rel + SHA_SUFFIX)
    return got


def _rel_under_runs(path: Path) -> str:
    rel = Path(path).relative_to(xrun.ultralytics_runs_root(None))
    return f"{xrun.ULTRALYTICS_RUNS_REL}/{rel.as_posix()}"


def _trash_weights(paths: Sequence[Path], label: str) -> List[dict]:
    """Move existing weights files to the Trash; [{"file", "sha256", "moved_to"}] (names under the runs folder)."""
    out = []
    for p in paths:
        p = xrun.guard_path(p, "weights file")
        if os.path.islink(p) or not p.is_file():
            continue
        sha = xrun.sha256_file(p)
        rel = _rel_under_runs(p)
        moved = xrun.move_to_trash(p, label=f"{label}_{p.stem}")
        out.append({"file": rel, "sha256": sha, "moved_to": moved})
    return out


# ------------------------------------------------------------------ configuration (s7.1, B10)


def train_config(*, epochs: int, patience: Optional[int], name: str, device: Optional[str] = None,
                 imgsz: Optional[int] = None) -> dict:
    """The training configuration in its loggable form (project-relative names): the s7.1 constants, E and
    patience (None: not passed, the Ultralytics default; the dry run), workers and every other argument at its
    Ultralytics default (B10). ``call_kwargs`` turns it into the Ultralytics arguments."""
    cfg = {"model": COCO_REL, "data": f"{STORE_REL}/{x_crops.DATA_YAML_NAME}", "epochs": int(epochs),
           "imgsz": int(IMGSZ if imgsz is None else imgsz), "batch": int(TRAIN_BATCH), "seed": int(TRAIN_SEED),
           "deterministic": True, "plots": False, **{k: float(v) for k, v in dict(AUGMENT).items()},
           "device": str(DEVICE if device is None else device), "project": xrun.ULTRALYTICS_RUNS_REL,
           "name": str(name)}
    if patience is not None:
        cfg["patience"] = int(patience)
    return cfg


def hyperparameters(cfg: Mapping[str, object]) -> dict:
    return {k: v for k, v in cfg.items() if k not in NOT_HYPERPARAMETERS}


def config_sha256(cfg: Mapping[str, object]) -> str:
    return xrun.sha256_bytes(json.dumps(xrun.jsonable(cfg), sort_keys=True).encode("ascii"))


def call_kwargs(cfg: Mapping[str, object]) -> dict:
    """The Ultralytics train arguments of a configuration: absolute data and project folders, no model (the
    YOLO object is built from the start checkpoint)."""
    out = {k: v for k, v in cfg.items() if k != "model"}
    out["data"] = str(xrun.crop_root(None) / x_crops.DATA_YAML_NAME)
    out["project"] = str(xnet.runs_root())
    return out


def run_dir_of(name: str) -> Path:
    return xnet.runs_root() / name


def safe_path_of(name: str) -> Path:
    return xnet.runs_root() / SAFE_FOLDER / f"{name}_best.pt"


# ------------------------------------------------------------------ the epoch monitor (B7, 14 h, safe copy)


class EpochMonitor:
    """Ultralytics callbacks of one training segment.

    on_train_epoch_start notes the epoch; the in-loop on_fit_epoch_end (the same epoch) is the epoch end of B7:
    the end time from ``clock``, the safe copy of a changed best.pt, the free disk and the swap in a
    detector_epoch event, then the deadline check. The on_fit_epoch_end call of the final best.pt evaluation
    (trainer.epoch one higher, no epoch start) is ignored. The deadline (wall-clock seconds, None for the dry
    run) is checked at every batch end, validation batch end and epoch end until the last epoch has ended."""

    def __init__(self, *, step: str, phase: str, segment: int, run_name: str, clock: Callable[[], float],
                 wall: Callable[[], float], deadline: Optional[float], safe_path: Optional[Path],
                 emit: Callable[[dict], object], best_sha: Optional[str] = None, best_epoch: Optional[int] = None,
                 attempt: Optional[int] = None, safe_sha: Optional[str] = None) -> None:
        self.step, self.phase, self.segment, self.run_name, self.attempt = step, phase, segment, run_name, attempt
        self.clock, self.wall, self.deadline = clock, wall, deadline
        self.safe_path, self.emit = safe_path, emit
        self.pending: Optional[int] = None
        self.ends: List[Tuple[int, float]] = []
        self.fit_calls = 0
        self.best_sha, self.best_epoch = best_sha, best_epoch
        self.safe_sha: Optional[str] = safe_sha  # the safe copy present now (logged at every epoch end)
        self.final = False
        self.timed_out = False

    def callbacks(self) -> Dict[str, Callable]:
        return {"on_train_epoch_start": self.on_train_epoch_start, "on_train_batch_end": self.on_batch_end,
                "on_val_batch_end": self.on_batch_end, "on_fit_epoch_end": self.on_fit_epoch_end}

    def check_deadline(self) -> None:
        if self.deadline is None or self.final:
            return
        if self.wall() >= self.deadline:
            self.timed_out = True
            raise TrainingTimeout("the 14 h limit of s7.1 passed")

    def on_train_epoch_start(self, trainer) -> None:
        self.pending = int(trainer.epoch)
        self.check_deadline()

    def on_batch_end(self, _owner) -> None:
        self.check_deadline()

    def on_fit_epoch_end(self, trainer) -> None:
        self.fit_calls += 1
        ep = int(trainer.epoch)
        if self.pending is None or ep != self.pending:
            return  # the final best.pt evaluation (or a repeat without an epoch start)
        self.pending = None
        t = float(self.clock())
        n = ep + 1
        self.ends.append((n, t))
        self.final = bool(getattr(trainer, "stop", False)) or n >= int(getattr(trainer, "epochs", n + 1))
        changed = self._safe_copy(trainer, n)
        root = xnet.runs_root()
        free = xrun.free_bytes(root)
        self.emit(xrun.make_record(
            "detector_epoch", step=self.step, phase=self.phase, segment=self.segment, attempt=self.attempt,
            run_name=self.run_name, epoch=n, t_end_s=t, wall_utc=_utc_of(self.wall()), best_epoch=self.best_epoch,
            best_changed=changed, best_sha256=self.best_sha, safe_copy_sha256=self.safe_sha, final=self.final,
            disk={**xrun.disk_numbers(free, 0, DISK_ALARM_BYTES), "alarm": free < DISK_ALARM_BYTES},
            swap=xnet.swap_usage(run=COND_RUN)))
        self.check_deadline()

    def _safe_copy(self, trainer, n: int) -> bool:
        best = Path(os.fspath(getattr(trainer, "best", "") or ""))
        if not str(best) or not best.is_file():
            return False
        sha = xrun.sha256_file(best)
        if sha == self.best_sha:
            return False
        if self.safe_path is not None:
            xrun.pre_write_check(self.safe_path.parent, best.stat().st_size, step=self.step)
            got = _replace_copy(best, self.safe_path)
            if got != sha:
                raise RuntimeError("best.pt changed while it was copied")
            self.safe_sha = got
        self.best_sha, self.best_epoch = sha, n
        return True


def _utc_of(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(t)))


@dataclass
class TrainSpec:
    """One training segment: the start checkpoint (the COCO copy, or last.pt on resume), the Ultralytics train
    arguments (absolute folders, no model) and the run folder."""

    weights: Path
    kwargs: dict
    resume: bool
    run_dir: Path


def ultralytics_train(spec: TrainSpec, monitor: EpochMonitor) -> dict:
    """The real trainer: Ultralytics (checked offline, imported inside the network guard) trains from
    ``spec.weights`` with the monitor's callbacks; a resume passes only the checkpoint and the device, so the
    configuration is the one stored in last.pt."""
    xnet.check_offline()
    xnet.import_ultralytics()
    from ultralytics import YOLO

    model = YOLO(str(spec.weights), task="detect")
    for event, fn in monitor.callbacks().items():
        model.add_callback(event, fn)
    if spec.resume:
        model.train(resume=str(spec.weights), device=spec.kwargs["device"])
    else:
        model.train(**spec.kwargs)
    tr = model.trainer
    return {"save_dir": str(tr.save_dir), "epochs": int(tr.epochs)}


def _engine() -> Callable[[TrainSpec, EpochMonitor], dict]:
    return ENGINE if ENGINE is not None else ultralytics_train


def _go_offline() -> dict:
    facts = dict(xnet.offline_env())
    facts.update(xnet.check_offline())
    return facts


# ------------------------------------------------------------------ log state


def _events(log: xrun.Phase1Log, kind: str, **match) -> List[dict]:
    ev = log.read().get("events") or []
    return [e for e in ev if isinstance(e, Mapping) and e.get("kind") == kind
            and all(e.get(k) == v for k, v in match.items())]


def _epoch_events(log: xrun.Phase1Log, **match) -> List[dict]:
    return _events(log, "detector_epoch", **match)


def _common(ctx) -> None:
    """No open hold, then D, C1 and the D-sets record of check (as x_crops)."""
    x_phase1._require_no_hold(ctx)
    x_phase1._d_state(ctx)
    x_phase1._require_check(ctx)


def _run_attempts(ctx) -> int:
    """Network attempts refused so far in this run (the outer guard of _body records every attempt, those of
    the inner training and inference guards included)."""
    g = getattr(ctx, "outer_guard", None)
    return len(g.attempts) if g is not None else 0


def _lock(ctx, step: str, *, wait: bool = True):
    timeout = getattr(ctx.args, "lock_timeout", None)
    return xnet.mps_session(None, step=step, wait=wait, poll_s=LOCK_POLL_S, timeout_s=timeout, run=COND_RUN,
                            loadavg=COND_LOADAVG, record=ctx.log.append_event)


# ------------------------------------------------------------------ the crop store and the checkpoints


def current_module_hashes(files: Sequence[str]) -> Dict[str, Optional[str]]:
    """{file: SHA-256 now} (None for a file that no longer exists)."""
    out: Dict[str, Optional[str]] = {}
    for f in files:
        try:
            out.update(xrun.module_hashes([f]))
        except FileNotFoundError:
            out[f] = None
    return out


def a7_check(ctx, prov: object, kind: str, what: str) -> List[str]:
    """A7 for a learning cache: refused (exit 2) unless ``prov`` holds the producing modules of ``kind``
    (xrun.LEARNING_PRODUCERS) and every module changed since has a logged reason that covers the kind
    (x_phase1.py stale-reason). Returns the modules accepted through a logged reason."""
    now = current_module_hashes(xrun.LEARNING_PRODUCERS[kind])
    bad = xphase1.learning_a7_refused(prov, kind, now, xrun.stale_reasons_of(ctx.log.read()) or None)
    if bad:
        raise xrun.RunRefused(f"{what}: producing modules changed since without a logged reason "
                              f"({x_phase1._names_text(bad)}): log a stale reason (x_phase1.py stale-reason --kinds "
                              f"{kind}) or rebuild (A7)")
    mods = prov["modules"]
    return sorted(m for m in mods if now.get(m) != mods[m])


def verify_crops(ctx, *, hash_all: bool) -> dict:
    """The crop store against the crops record: manifest, data.yaml and val.txt (SHA-256 and content), D, the
    splits (val.txt lists exactly the validation crops; no crop in both; image and label names follow the
    split); with ``hash_all`` every image and label file against the manifest and the image folders hold
    exactly the crops of their split. A changed or missing file is a stop."""
    rec = ctx.log.get("crops")
    if not isinstance(rec, Mapping):
        raise xrun.RunRefused("no crops record: run x_crops.py first")
    stale_in = x_phase1._stale_inputs(ctx, rec)
    if stale_in:
        raise xrun.RunRefused(f"the crop store was built from R1 caches that changed since "
                              f"({x_phase1._names_text(stale_in)}): rebuild it first (x_crops.py --supersede; A6)")
    accepted = a7_check(ctx, rec.get("provenance"), x_crops.PROVENANCE_KIND, "the crop store")
    store = xrun.crop_root(None)
    names = {x_crops.MANIFEST_NAME: rec.get("manifest_sha256"), x_crops.DATA_YAML_NAME: rec.get("data_yaml_sha256"),
             x_crops.VAL_LIST_NAME: rec.get("val_list_sha256")}
    raw: Dict[str, bytes] = {}
    for n, want in names.items():
        p = xrun.guard_path(store / n, "crop store file")
        if not p.is_file():
            _stop(f"{STORE_REL}/{n} is missing: stop and ask the author", "crop_store_changed", file=f"{STORE_REL}/{n}")
        raw[n] = p.read_bytes()
        if xrun.sha256_bytes(raw[n]) != want:
            _stop(f"{STORE_REL}/{n}: the SHA-256 differs from the crops record: stop and ask the author",
                  "crop_store_changed", file=f"{STORE_REL}/{n}")
    manifest = json.loads(raw[x_crops.MANIFEST_NAME].decode("ascii"))
    if list(manifest.get("d_order") or []) != list(ctx.d):
        _stop("the crop manifest names another D: stop and ask the author", "crop_store_d")
    crops = list(manifest.get("crops") or [])
    seen = [e["name"] for e in crops]
    if len(set(seen)) != len(seen):
        _stop("the crop manifest names a crop twice: stop and ask the author", "crop_split")
    for e in crops:
        if e["split"] not in ("train", "val") or e["image"] != x_crops.image_rel(e["split"], e["name"]) \
                or e["label"] != x_crops.label_rel(e["split"], e["name"]):
            _stop(f"crop {e['name']}: its files do not follow its split: stop and ask the author", "crop_split")
    val = [e for e in crops if e["split"] == "val"]
    train = [e for e in crops if e["split"] == "train"]
    if raw[x_crops.VAL_LIST_NAME].decode("ascii") != x_crops.val_list_text([e["name"] for e in val]):
        _stop("val.txt does not list exactly the validation crops of the manifest: stop and ask the author",
              "crop_split")
    if raw[x_crops.DATA_YAML_NAME].decode("ascii") != x_crops.data_yaml_text():
        _stop("data.yaml differs from the crop builder's: stop and ask the author", "crop_split")
    if hash_all:
        for split, group in (("train", train), ("val", val)):
            folder = xrun.guard_path(store / "images" / split, "crop folder")
            on_disk = sorted(f"images/{split}/{p.name}" for p in folder.iterdir()) if folder.is_dir() else []
            if on_disk != sorted(e["image"] for e in group):
                _stop(f"images/{split} of the crop store does not hold exactly the {split} crops of the manifest: "
                      f"stop and ask the author", "crop_split", split=split)
        for e in crops:
            for k in ("image", "label"):
                p = xrun.guard_path(store / e[k], "crop file")
                if not p.is_file() or xrun.sha256_file(p) != e[f"{k}_sha256"]:
                    _stop(f"{STORE_REL}/{e[k]}: missing or its SHA-256 differs from the manifest: stop and ask the "
                          f"author", "crop_store_changed", file=f"{STORE_REL}/{e[k]}")
    return {"record": dict(rec), "manifest": manifest, "manifest_sha256": rec["manifest_sha256"], "val": val,
            "train": train, "val_list_sha256": rec["val_list_sha256"], "data_yaml_sha256": rec["data_yaml_sha256"],
            "stale_accepted": accepted}


def verify_coco(ctx) -> str:
    rec = ctx.log.get(KEY_PREPARE)
    if not isinstance(rec, Mapping):
        raise xrun.RunRefused("no detector_prepare record: run x_detector.py prepare --source FILE first")
    return _check_frozen(xrun.weights_root(None) / COCO_NAME, COCO_REL, rec.get("sha256"), "COCO checkpoint")


def load_crop_png(store: Path, entry: Mapping[str, object]) -> np.ndarray:
    """A crop PNG as the network input: its bytes against the manifest SHA-256 (a difference is a stop), then
    decoded unchanged (cv2.IMREAD_UNCHANGED: the array as xdetect.write_png stored it, no channel change)."""
    rel = str(entry["image"])
    p = xrun.guard_path(Path(store) / rel, "crop PNG")
    if not p.is_file():
        _stop(f"{STORE_REL}/{rel} is missing: stop and ask the author", "crop_store_changed", file=f"{STORE_REL}/{rel}")
    data = p.read_bytes()
    if xrun.sha256_bytes(data) != entry["image_sha256"]:
        _stop(f"{STORE_REL}/{rel}: the SHA-256 differs from the manifest: stop and ask the author",
              "crop_store_changed", file=f"{STORE_REL}/{rel}")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    n = len(rule_v3.NET_CHANNELS)
    if img is None or img.dtype != np.uint8 or img.shape != (CROP_PX, CROP_PX, n):
        _stop(f"{STORE_REL}/{rel} does not decode to a uint8 {CROP_PX} x {CROP_PX} x {n} array: stop and ask the author",
              "crop_decode", file=f"{STORE_REL}/{rel}")
    return img


# ------------------------------------------------------------------ G2 and c_F1 (B11, s8.3, s8.7, s8.12)


def g2_truth(labels, origin: Sequence[int], size: int = CROP_PX) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label_xy, label_conf, label_file_row) of one crop (B11): the non-error label rows of any confidence
    (xdetect.label_points) whose integer (row, col) lies in [y0, y0 + size) x [x0, x0 + size). HIGH and MEDIUM
    rows are the ground truth, LOW rows remove; no row outside the core is a candidate."""
    xy, conf, frow = xdetect.label_points(labels)
    ok = np.asarray(labels.error) == 0
    r = np.asarray(labels.row, dtype=np.int64)[ok]
    c = np.asarray(labels.col, dtype=np.int64)[ok]
    y0, x0 = int(origin[0]), int(origin[1])
    inside = (r >= y0) & (r < y0 + size) & (c >= x0) & (c < x0 + size)
    return xy[inside], conf[inside], frow[inside]


def crop_triples(boxes: Sequence[np.ndarray], confs: Sequence[np.ndarray], origins: Sequence[Sequence[int]],
                 truths: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> List[tuple]:
    """``xdetect.scene_match`` per crop: every detection (no post-filter) at its box centre in scene pixels
    (crop pixels plus (x0, y0)) against the crop's ``g2_truth``."""
    out = []
    for b, cf, (y0, x0), (lxy, lc, lf) in zip(boxes, confs, origins, truths):
        xy = xdetect.box_centres(b) + np.array([float(x0), float(y0)])
        out.append(xdetect.scene_match(xy, cf, lxy, lc, lf))
    return out


def detections_arrays(boxes: Sequence[np.ndarray], confs: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """The arrays of g2_detections.npz: boxes float32 (N, 4), conf float32 (N,), offsets int64 (n_crops + 1)."""
    counts = [int(np.asarray(c).size) for c in confs]
    return {"boxes": np.concatenate([np.asarray(b, np.float32).reshape(-1, 4) for b in boxes] or
                                    [np.zeros((0, 4), np.float32)]).astype(np.float32),
            "conf": np.concatenate([np.asarray(c, np.float32).reshape(-1) for c in confs] or
                                   [np.zeros(0, np.float32)]).astype(np.float32),
            "offsets": np.r_[0, np.cumsum(counts)].astype(np.int64)}


def split_detections(arrays: Mapping[str, np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    b, c, o = arrays["boxes"], arrays["conf"], arrays["offsets"]
    if b.dtype != np.float32 or c.dtype != np.float32 or b.ndim != 2 or b.shape[1:] != (4,) or c.shape != (len(b),) \
            or o.ndim != 1 or o[0] != 0 or o[-1] != len(c) or np.any(np.diff(o) < 0):
        raise ValueError("g2_detections arrays are not float32 boxes (N, 4), conf (N,) and offsets")
    return [b[o[i]:o[i + 1]] for i in range(len(o) - 1)], [c[o[i]:o[i + 1]] for i in range(len(o) - 1)]


def _val_labels(ctx, val: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    scenes = sorted({str(e["scene"]) for e in val}, key=list(ctx.d).index)
    out = {}
    for sid in scenes:
        caches = x_phase1.load_scene_caches(ctx, sid, ("labels",), x_phase1._scene_records(ctx, sid))
        out[sid] = xphase1.labels_from_cache(*caches["labels"])
    return out


def _detector_factory():
    return DETECTOR_FACTORY if DETECTOR_FACTORY is not None else xnet.XDetector


# ------------------------------------------------------------------ prepare


def run_prepare(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    x_phase1._require_no_hold(ctx)
    if args.source is None:
        raise xrun.RunRefused("prepare needs --source FILE (the local COCO checkpoint)")
    origin = (args.origin or "").strip()
    if not origin:
        raise xrun.RunRefused("prepare needs --origin TEXT (B18: where the checkpoint comes from, in words)")
    if len(origin) > ORIGIN_MAX or not origin.isascii() or not origin.isprintable() \
            or xrun._bad_text(origin) is not None:
        raise xrun.RunRefused(f"--origin is a short ASCII text in words (at most {ORIGIN_MAX} characters): no path "
                              f"and no link")
    src = xrun.guard_path(args.source, "COCO checkpoint source")
    target = xrun.weights_root(None) / COCO_NAME
    side = target.with_name(COCO_NAME + SHA_SUFFIX)
    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(target)):
        raise xrun.RunRefused("--source is the copy itself")
    if os.path.islink(src) or not src.is_file():
        raise xrun.RunRefused("--source is not a regular file")
    data = src.read_bytes()
    sha, size = xrun.sha256_bytes(data), len(data)
    old = log.get(KEY_PREPARE)
    if old is not None:
        raise xrun.WriteOnceRefused(f"phase1.{KEY_PREPARE} is written once (the COCO copy exists)")
    if os.path.lexists(target) and (os.path.islink(target) or xrun.sha256_file(target) != sha):
        raise xrun.RunRefused(f"{COCO_REL} exists with other content: refused (never replaced)")
    if os.path.lexists(side) and sidecar_sha(side) != sha:
        raise xrun.RunRefused(f"{COCO_REL}{SHA_SUFFIX} exists with another SHA-256: refused")
    try:
        facts = checkpoint_provenance(data)
    except ProvenanceError as e:
        _stop(f"B18: {e}: stop and ask the author (nothing copied)", "coco_provenance", sha256=sha, bytes=size)
    if not facts["train_data_names_coco"]:
        _stop(f"B18: the embedded training arguments name {facts['train_data']!r}, not COCO: stop and ask the author "
              f"(nothing copied)", "coco_provenance", sha256=sha, bytes=size, provenance=facts)
    if not facts["architecture_is_yolo11s"]:
        _stop(f"s7.1: the checkpoint's model is not YOLO11s (configuration {facts['architecture']}): stop and ask the "
              f"author (nothing copied)", "coco_architecture", sha256=sha, bytes=size, provenance=facts)
    disk = xrun.start_guard(target.parent, 2 * size, step="prepare")
    xrun.pre_write_check(target.parent, size, step="prepare")
    w1 = xrun.atomic_write_bytes(target, data, what="COCO checkpoint copy", identical_ok=True)
    w2 = xrun.atomic_write_bytes(side, sidecar_text(sha, COCO_NAME).encode("ascii"), what="SHA-256 file",
                                 identical_ok=True)
    if xrun.sha256_file(target) != sha:
        raise RuntimeError("the COCO copy differs from its source after the write")
    rec = xrun.make_record(
        KEY_PREPARE, tool=TOOL, gate_report_sha256=ctx.gate_sha, source_name=_basename(str(src)), origin=origin,
        bytes=size, sha256=sha, provenance=facts, copy={"file": COCO_REL, "sha256_file": COCO_REL + SHA_SUFFIX,
                                            "existed": bool(w1["existed"]), "sha256_file_existed": bool(w2["existed"])},
        disk={"start": x_phase1._guard_numbers(disk)}, environment=ctx.env)
    log.write_once(KEY_PREPARE, rec)
    lines = [f"COCO checkpoint copied to {COCO_REL} ({size} bytes, SHA-256 {sha})",
             f"B18 (read without unpickling): training data {facts['train_data']}, Ultralytics "
             f"{facts['ultralytics_version']}, date {facts['date']}, licence {facts['license']}; model "
             f"{facts['architecture']['yaml_file']} (scale {facts['architecture']['scale']})"]
    return EXIT_OK, log.write_summary("x_detector prepare", lines)


# ------------------------------------------------------------------ training segments


def _segment(ctx, *, step: str, phase: str, segment: int, run_name: str, spec: TrainSpec,
             deadline: Optional[float], safe: Optional[Path], attempt: Optional[int] = None,
             best_sha: Optional[str] = None, best_epoch: Optional[int] = None,
             safe_sha: Optional[str] = None) -> Tuple[str, EpochMonitor, dict]:
    """One training segment under the network guard: ("done" | "timeout", monitor, engine facts). A crash is
    logged (event of the step's kind) and re-raised."""
    monitor = EpochMonitor(step=step, phase=phase, segment=segment, run_name=run_name, clock=EPOCH_CLOCK,
                           wall=WALL_CLOCK, deadline=deadline, safe_path=safe, emit=ctx.log.append_event,
                           best_sha=best_sha, best_epoch=best_epoch, attempt=attempt, safe_sha=safe_sha)
    kind = KEY_DRY if step == "dry-run" else KEY_TRAIN
    with xnet.network_guard() as guard:
        try:
            facts = dict(_engine()(spec, monitor) or {})
            status = "done"
        except TrainingTimeout:
            facts, status = {}, "timeout"
        except Exception as e:
            done = monitor.ends[-1][0] if monitor.ends else None
            ctx.log.append_event(xrun.make_record(
                kind, event="crash", phase=phase, segment=segment, attempt=attempt, run_name=run_name,
                last_epoch_ended=done, error=type(e).__name__, message=xrun.scrub_text(str(e))[:500],
                disk_pause=isinstance(e, xrun.DiskPause)))
            raise
    facts["network_attempts"] = len(guard.attempts)
    sd = facts.get("save_dir")
    if sd is not None and os.path.normcase(os.path.abspath(sd)) != os.path.normcase(os.path.abspath(spec.run_dir)):
        raise RuntimeError("Ultralytics trained into another run folder than the one planned")
    facts.pop("save_dir", None)
    return status, monitor, facts


def _freeze(src: Path, *, ctx, rerun: Optional[xrun.Rerun]) -> dict:
    """Freeze ``src`` to weights/x_yolo11s_best.pt with its .sha256 (atomic, write once); under a re-run (C10)
    the earlier pair is superseded first (Trash, supersede records)."""
    src = xrun.guard_path(src, "weights to freeze")
    data = src.read_bytes()
    sha = xrun.sha256_bytes(data)
    target = xrun.weights_root(None) / BEST_NAME
    side = target.with_name(BEST_NAME + SHA_SUFFIX)
    xrun.pre_write_check(target.parent, len(data) + 4096, step="freeze")
    if rerun is not None:
        for p, rel in ((target, BEST_REL), (side, BEST_REL + SHA_SUFFIX)):
            if os.path.lexists(p) and not (p == target and xrun.sha256_file(p) == sha):
                xrun.supersede_file(p, supersede=True, reason=rerun.reason, fix=rerun.fix, record_name=rel, log=ctx.log)
    xrun.atomic_write_bytes(target, data, what="detector weights", identical_ok=True)
    xrun.atomic_write_bytes(side, sidecar_text(sha, BEST_NAME).encode("ascii"), what="SHA-256 file", identical_ok=True)
    return {"file": BEST_REL, "sha256": sha, "bytes": len(data), "sha256_file": BEST_REL + SHA_SUFFIX}


def _phase_epochs(log: xrun.Phase1Log, phase: str, run_name: str) -> List[dict]:
    return [e for e in _epoch_events(log, phase=phase, run_name=run_name) if e.get("step") != "dry-run"]


def _finish_training(ctx, *, phase: str, start: Mapping[str, object], status: str, crops: dict, coco_sha: str,
                     offline: dict, facts: dict, sessions: List[dict], restart: Optional[dict]) -> Tuple[int, str]:
    log = ctx.log
    name = str(start["run_name"])
    run_dir = run_dir_of(name)
    epochs = _phase_epochs(log, phase, name)
    done = max((int(e["epoch"]) for e in epochs), default=0)
    best_events = [e for e in epochs if e.get("best_changed")]
    best_epoch = int(best_events[-1]["epoch"]) if best_events else None
    rerun = None
    if phase == "retrain":
        c10 = log.get(KEY_C10)
        rerun = xrun.Rerun(f"C10 retrain after the logged fix ({c10['fix_kind']}, {c10['case']})", str(c10["fix"]))
    if status == "timeout":
        safe = safe_path_of(name)
        if not safe.is_file() or best_epoch is None:
            _stop("the 14 h limit passed before any epoch ended: no weights were selected; stop and ask the author",
                  "timeout_without_weights", phase=phase)
        want = best_events[-1].get("safe_copy_sha256")
        if xrun.sha256_file(safe) != want:
            _stop("the safe copy differs from the one logged at its epoch: stop and ask the author", "safe_copy_changed")
        frozen = {**_freeze(safe, ctx=ctx, rerun=rerun), "from": "safe_copy", "epoch": best_epoch}
    else:
        best = run_dir / "weights" / "best.pt"
        if not best.is_file():
            _stop("training ended without best.pt: stop and ask the author", "no_best", phase=phase)
        frozen = {**_freeze(best, ctx=ctx, rerun=rerun), "from": "final_best", "epoch": best_epoch}
    first_wall = float(start["first_lock_wall_s"])
    E = int(start["epochs"])
    rec = xrun.make_record(
        KEY_TRAIN, tool=TOOL, phase=phase, c10=phase == "retrain", gate_report_sha256=ctx.gate_sha, run_name=name,
        config=start["config"], config_sha256=start["config_sha256"], epochs=E, patience=int(start["patience"]),
        epochs_completed=done, best_epoch=best_epoch, timeout=status == "timeout",
        stopped_early=status != "timeout" and done < E, resumed=restart is not None,
        infra_restarts=0 if restart is None else 1, first_lock_utc=start["first_lock_utc"],
        deadline_utc=start["deadline_utc"], wall_s=round(float(WALL_CLOCK()) - first_wall, 3),
        timeout_s=TIMEOUT_S, segments=sessions, frozen=frozen, coco_sha256=coco_sha,
        dry_run_config_sha256=(log.get(KEY_DRY) or {}).get("config_sha256"),
        crops={"manifest_sha256": crops["manifest_sha256"], "val_list_sha256": crops["val_list_sha256"],
               "n_train": len(crops["train"]), "n_val": len(crops["val"])},
        offline=offline, network_attempts=facts.get("network_attempts"), network_attempts_run=_run_attempts(ctx),
        provenance=xrun.provenance(WEIGHTS_KIND, gate_report_sha256=ctx.gate_sha, files=xrun.WEIGHTS_PRODUCERS),
        environment=ctx.env)
    log.write_once(KEY_TRAIN, rec, rerun=rerun)
    lines = [f"detector {phase}: {done} of {E} epochs (patience {start['patience']})"
             f"{', stopped by the 14 h limit' if status == 'timeout' else ''}"
             f"{', resumed once after a crash (infrastructure restart)' if restart is not None else ''}",
             f"best epoch {best_epoch}; frozen {BEST_REL} from the {frozen['from'].replace('_', ' ')}, SHA-256 "
             f"{frozen['sha256']}"]
    return EXIT_OK, log.write_summary(f"x_detector {phase}", lines)


def _train_checks(ctx, phase: str) -> Tuple[dict, dict, str, dict]:
    """The refusals of train and retrain; returns (dry-run record, crops, COCO SHA-256, config)."""
    log = ctx.log
    dry = log.get(KEY_DRY)
    if not isinstance(dry, Mapping):
        raise xrun.RunRefused("no dry-run record: run x_detector.py dry-run first (E and patience come from it)")
    training = log.get(KEY_TRAIN)
    starts = _events(log, KEY_TRAIN, event="start", phase=phase)
    if phase == "train":
        if training is not None:
            raise xrun.WriteOnceRefused("the detector is trained (phase1.detector_training exists); a second training "
                                        "is only the C10 retrain")
        if starts:
            raise xrun.RunRefused("a training run was started already: after a crash use x_detector.py resume")
    else:
        _retrain_checks(ctx, training, starts)
    crops = verify_crops(ctx, hash_all=True)
    coco = verify_coco(ctx)
    cfg = train_config(epochs=int(dry["epochs"]), patience=int(dry["patience"]), name=RUN_OF_PHASE[phase])
    want = {k: v for k, v in hyperparameters(dry["config"]).items() if k != "epochs"}
    got = {k: v for k, v in hyperparameters(cfg).items() if k not in ("epochs", "patience")}
    if want != got:
        raise xrun.RunRefused("the training configuration differs from the dry run's beyond E and patience: "
                              f"{_diff_keys(want, got)}")
    if phase == "retrain" and hyperparameters(cfg) != hyperparameters(training["config"]):
        raise xrun.RunRefused("the retrain changes hyperparameters of the first training (s14 C10: never a "
                              f"hyperparameter search): {_diff_keys(hyperparameters(cfg), hyperparameters(training['config']))}")
    return dict(dry), crops, coco, cfg


def _diff_keys(a: Mapping[str, object], b: Mapping[str, object]) -> List[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _newer(rec: Optional[Mapping[str, object]], c10: Mapping[str, object], g2_gate: str) -> bool:
    return (isinstance(rec, Mapping) and str(rec.get("utc") or "") >= str(c10.get("utc") or "~")
            and rec.get("gate_report_sha256") not in (None, g2_gate))


def _retrain_checks(ctx, training, starts) -> None:
    log = ctx.log
    c10 = log.get(KEY_C10)
    if not isinstance(c10, Mapping):
        raise xrun.RunRefused("retrain needs the C10 fix record: run x_detector.py c10 first")
    if log.get(KEY_G2_FAILED) is not None:
        raise xrun.RunRefused("B12: G2 is reported as failed (phase1.g2_failed exists): no further retrain")
    if not isinstance(training, Mapping):
        raise xrun.RunRefused("no training record")
    if training.get("phase") == "retrain" or starts:
        raise xrun.RunRefused("s14 C10 allows one retrain: a second retrain is refused (after a crash use resume)")
    g2 = log.get(KEY_G2) or {}
    g2_gate = str(g2.get("gate_report_sha256") or "")
    if not _newer(log.get("crops"), c10, g2_gate):
        raise xrun.RunRefused("the crop store was not rebuilt after the C10 fix: run x_crops.py --supersede first")
    if c10.get("case") == "shared":
        missing = [f"pass_a.{s}" for s in ctx.d if not _newer(log.get("pass_a", s), c10, g2_gate)
                   or ((((log.get("pass_a", s) or {}).get("caches") or {}).get("labels") or {}).get("provenance") or {}
                       ).get("gate_report_sha256") in (None, g2_gate)]
        missing += [k for k in ("c2x", "item15", "g1") if not _newer(log.get(k), c10, g2_gate)]
        if missing:
            raise xrun.RunRefused(f"B13: a shared-code fix needs the labels caches, C2-X, item 15 and G1 re-run after "
                                  f"the fix; not yet: {x_phase1._names_text(missing)}")


def run_train(ctx, phase: str = "train") -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    dry, crops, coco_sha, cfg = _train_checks(ctx, phase)
    name = cfg["name"]
    run_dir = run_dir_of(name)
    if os.path.lexists(run_dir):
        raise xrun.RunRefused(f"the run folder {xrun.ULTRALYTICS_RUNS_REL}/{name} exists: move it away first")
    disk = xrun.start_guard(xnet.runs_root(), TRAIN_PLANNED_BYTES, step=phase)
    offline = _go_offline()
    spec = TrainSpec(weights=xrun.weights_root(None) / COCO_NAME, kwargs=call_kwargs(cfg), resume=False,
                     run_dir=run_dir)
    with _lock(ctx, phase) as sess:
        first = float(WALL_CLOCK())
        deadline = first + TIMEOUT_S
        start = xrun.make_record(
            KEY_TRAIN, event="start", phase=phase, segment=1, run_name=name, config=cfg,
            config_sha256=config_sha256(cfg), epochs=int(dry["epochs"]), patience=int(dry["patience"]),
            first_lock_utc=sess.acquired_utc, first_lock_wall_s=first, deadline_wall_s=deadline,
            deadline_utc=_utc_of(deadline), coco_sha256=coco_sha, manifest_sha256=crops["manifest_sha256"],
            gate_report_sha256=ctx.gate_sha, disk={"start": x_phase1._guard_numbers(disk)}, offline=offline)
        log.append_event(start)
        status, monitor, facts = _segment(ctx, step=phase, phase=phase, segment=1, run_name=name, spec=spec,
                                          deadline=deadline, safe=safe_path_of(name))
        sessions = [{"segment": 1, **sess.fields(), "status": status}]
    return _finish_training(ctx, phase=phase, start=start, status=status, crops=crops, coco_sha=coco_sha,
                            offline=offline, facts=facts, sessions=sessions, restart=None)


def run_retrain(ctx) -> Tuple[int, str]:
    return run_train(ctx, "retrain")


def run_resume(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    training = log.get(KEY_TRAIN)
    starts = _events(log, KEY_TRAIN, event="start", segment=1)
    closed = set()
    if isinstance(training, Mapping):
        closed = {"train", "retrain"} if training.get("phase") == "retrain" else {"train"}
    open_phases = [s for s in starts if s["phase"] not in closed]
    if not open_phases:
        raise xrun.RunRefused("no interrupted training to resume")
    start = open_phases[-1]
    phase, name = str(start["phase"]), str(start["run_name"])
    restarts = _events(log, "infra_restart", phase=phase)
    run_dir = run_dir_of(name)
    crops = verify_crops(ctx, hash_all=True)
    coco_sha = verify_coco(ctx)
    cfg = train_config(epochs=int(start["epochs"]), patience=int(start["patience"]), name=name)
    if cfg != start["config"]:
        raise xrun.RunRefused("the configuration differs from the interrupted run's (B14: the same configuration)")
    # A11 start guard before the lock and before the infra_restart record: a disk pause here (exit 3) does not
    # use up the one resume of B14
    disk = xrun.start_guard(xnet.runs_root(), TRAIN_PLANNED_BYTES, step="resume")
    offline = _go_offline()
    with _lock(ctx, "resume", wait=False) as sess:
        if restarts:  # B14: a second crash is a stop
            moved = _trash_weights(sorted((run_dir / "weights").glob("*.pt")) + [safe_path_of(name)],
                                   f"{name}_second_crash")
            _stop("B14: the resumed training crashed too (a second crash): stop and ask the author; the partial "
                  "weights were moved to the Trash", "second_crash", phase=phase, run_name=name, moved=moved)
        epochs = _phase_epochs(log, phase, name)
        last_ep = epochs[-1] if epochs else None
        crash = _events(log, KEY_TRAIN, event="crash", phase=phase, segment=1)
        last = run_dir / "weights" / "last.pt"
        now = float(WALL_CLOCK())
        deadline = float(start["deadline_wall_s"])
        restart = xrun.make_record(
            "infra_restart", step="resume", phase=phase, segment=2, run_name=name,
            cause="crash event logged" if crash else "the run ended without a record (hard kill or power loss)",
            last_epoch_ended=None if last_ep is None else int(last_ep["epoch"]),
            last_pt_sha256=xrun.sha256_file(last) if last.is_file() else None,
            elapsed_wall_s=round(now - float(start["first_lock_wall_s"]), 3), remaining_s=round(deadline - now, 3),
            lock=sess.fields(), not_c10=True, gate_report_sha256=ctx.gate_sha,
            disk={"start": x_phase1._guard_numbers(disk)})
        log.append_event(restart)
        sessions = [{"segment": 1, "acquired_utc": start["first_lock_utc"]}]
        if now >= deadline:
            status, facts = "timeout", {}
        elif last_ep is not None and last_ep.get("final"):
            status, facts = "done", {}  # the last epoch had ended; only the final evaluation was lost
        else:
            if not last.is_file():
                _stop("B14: no last.pt to resume from: stop and ask the author", "no_last_pt", phase=phase)
            spec = TrainSpec(weights=last, kwargs=call_kwargs(cfg), resume=True, run_dir=run_dir)
            best_ev = [e for e in epochs if e.get("best_changed")]
            try:
                status, _mon, facts = _segment(
                    ctx, step="resume", phase=phase, segment=2, run_name=name, spec=spec, deadline=deadline,
                    safe=safe_path_of(name), best_sha=best_ev[-1].get("best_sha256") if best_ev else None,
                    best_epoch=int(best_ev[-1]["epoch"]) if best_ev else None,
                    safe_sha=best_ev[-1].get("safe_copy_sha256") if best_ev else None)
            except xrun.DiskPause:
                raise
            except Exception:
                moved = _trash_weights(sorted((run_dir / "weights").glob("*.pt")) + [safe_path_of(name)],
                                       f"{name}_second_crash")
                _stop("B14: the resumed training crashed (a second crash): stop and ask the author; the partial "
                      "weights were moved to the Trash", "second_crash", phase=phase, run_name=name, moved=moved)
        sessions.append({"segment": 2, **sess.fields(), "status": status})
    return _finish_training(ctx, phase=phase, start=start, status=status, crops=crops, coco_sha=coco_sha,
                            offline=offline, facts=facts, sessions=sessions, restart=restart)


# ------------------------------------------------------------------ dry run (B7, B8, B9)


def run_dry_run(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    if log.get(KEY_DRY) is not None:
        raise xrun.WriteOnceRefused("s7.1: exactly one dry run (phase1.detector_dry_run exists)")
    starts = _events(log, KEY_DRY, event="start")
    b8 = None
    if starts:
        prev = starts[-1]
        ended = [int(e["epoch"]) for e in _epoch_events(log, step="dry-run", attempt=prev["attempt"])]
        if max(ended, default=0) >= rule_v3.DRY_RUN_TIMED_EPOCH:
            _stop("the dry run passed the end of epoch 2 but has no record: stop and ask the author", "dry_run_unrecorded",
                  attempt=prev["attempt"])
        if len(starts) >= 2:
            _stop("B8: the dry-run rerun crashed before epoch 2 ended too: stop and ask the author", "dry_run_second_crash",
                  attempt=prev["attempt"])
        b8 = {"previous_attempt": prev["attempt"], "previous_epochs_ended": max(ended, default=0)}
    attempt = len(starts) + 1
    crops = verify_crops(ctx, hash_all=True)
    coco_sha = verify_coco(ctx)
    name = RUN_DRY.format(attempt)
    cfg = train_config(epochs=rule_v3.DRY_RUN_EPOCHS, patience=None, name=name)
    run_dir = run_dir_of(name)
    if os.path.lexists(run_dir):
        raise xrun.RunRefused(f"the run folder {xrun.ULTRALYTICS_RUNS_REL}/{name} exists: move it away first")
    disk = xrun.start_guard(xnet.runs_root(), TRAIN_PLANNED_BYTES, step="dry-run")
    offline = _go_offline()
    spec = TrainSpec(weights=xrun.weights_root(None) / COCO_NAME, kwargs=call_kwargs(cfg), resume=False,
                     run_dir=run_dir)
    with _lock(ctx, "dry-run") as sess:
        moved_prev = []
        if b8 is not None:
            prev_dir = run_dir_of(RUN_DRY.format(b8["previous_attempt"]))
            moved_prev = _trash_weights(sorted((prev_dir / "weights").glob("*.pt")), f"dry_run_{b8['previous_attempt']}")
        log.append_event(xrun.make_record(
            KEY_DRY, event="start", attempt=attempt, run_name=name, config=cfg, config_sha256=config_sha256(cfg),
            b8_rerun=b8 is not None, b8=b8, b8_moved=moved_prev, lock=sess.fields(), conditions=sess.conditions,
            gate_report_sha256=ctx.gate_sha))
        try:
            status, monitor, facts = _segment(ctx, step="dry-run", phase="dry-run", segment=1, run_name=name,
                                              spec=spec, deadline=None, safe=None, attempt=attempt)
        except xrun.DiskPause:
            raise
        except Exception as e:
            if b8 is None:
                raise  # B8: the next dry-run is the one logged rerun if epoch 2 had not ended
            _stop(f"B8: the dry-run rerun crashed too ({type(e).__name__}): stop and ask the author",
                  "dry_run_second_crash", attempt=attempt)
        lock = sess.fields()
        conditions, before = sess.conditions, sess.conditions_before_wait
    ends = monitor.ends
    if [n for n, _ in ends] != list(range(1, rule_v3.DRY_RUN_EPOCHS + 1)):
        _stop(f"the dry run logged the epoch ends {[n for n, _ in ends]}, not 1 and 2: stop and ask the author",
              "dry_run_epochs")
    t_epoch = float(ends[1][1]) - float(ends[0][1])
    E = rule_v3.epochs_for(t_epoch)
    P = rule_v3.patience_for(E)
    moved = _trash_weights(sorted((run_dir / "weights").glob("*.pt")), name)
    rec = xrun.make_record(
        KEY_DRY, tool=TOOL, gate_report_sha256=ctx.gate_sha, attempt=attempt, b8_rerun=b8 is not None, b8=b8,
        run_name=name, config=cfg, config_sha256=config_sha256(cfg), epoch_end_s=[t for _, t in ends],
        timed_epoch=rule_v3.DRY_RUN_TIMED_EPOCH, t_epoch_s=t_epoch, epochs=E, patience=P,
        epochs_rule="max(1, min(100, floor(43200 / t_epoch)))", patience_rule="max(1, min(30, floor(E / 3)))",
        weights_moved=moved, weights_kept=sorted(_rel_under_runs(p) for p in (run_dir / "weights").glob("*.pt")),
        conditions=conditions, conditions_before_wait=before, lock=lock, coco_sha256=coco_sha,
        crops={"manifest_sha256": crops["manifest_sha256"], "n_train": len(crops["train"]), "n_val": len(crops["val"])},
        offline=offline, network_attempts=facts.get("network_attempts"), network_attempts_run=_run_attempts(ctx),
        fit_epoch_end_calls=monitor.fit_calls,
        disk={"start": x_phase1._guard_numbers(disk)}, environment=ctx.env)
    log.write_once(KEY_DRY, rec)
    lines = [f"dry run {attempt}{' (B8 rerun)' if b8 else ''}: t_epoch = {t_epoch:.3f} s (end of epoch 2 minus end "
             f"of epoch 1), E = {E}, patience = {P}",
             f"{len(moved)} dry-run weights file(s) moved to the Trash; load {conditions.get('load_1min')} "
             f"(target below {conditions.get('load_target')})"]
    return EXIT_OK, log.write_summary("x_detector dry-run", lines)


# ------------------------------------------------------------------ g2


def _current_weights(ctx) -> Tuple[dict, str]:
    training = ctx.log.get(KEY_TRAIN)
    if not isinstance(training, Mapping):
        raise xrun.RunRefused("no training record: train the detector first")
    sha = _check_frozen(xrun.weights_root(None) / BEST_NAME, BEST_REL, (training.get("frozen") or {}).get("sha256"),
                        "detector weights")
    a7_check(ctx, training.get("provenance"), WEIGHTS_KIND, "the detector weights")
    return dict(training), sha


def _trained_on(training: Mapping[str, object], crops: Mapping[str, object]) -> None:
    """Refused unless the detector was trained on the current crop store (its manifest and val.txt)."""
    t = training.get("crops") or {}
    if (t.get("manifest_sha256"), t.get("val_list_sha256")) != (crops["manifest_sha256"], crops["val_list_sha256"]):
        raise xrun.RunRefused("the detector was trained on another crop store than the current one: retrain on it "
                              "first (s14 C10)")


def _rerun_for(ctx, key: str, old: Optional[Mapping[str, object]], weights_sha: str, training: Mapping[str, object]
               ) -> Optional[xrun.Rerun]:
    if old is None:
        return None
    if old.get("weights_sha256") == weights_sha:
        raise xrun.WriteOnceRefused(f"phase1.{key} is written once for this detector")
    if training.get("phase") != "retrain" or old.get("retrain"):
        _stop(f"phase1.{key} was computed on other weights than the frozen detector: stop and ask the author",
              f"{key}_weights")
    c10 = ctx.log.get(KEY_C10) or {}
    return xrun.Rerun(f"C10: {key} on the retrained detector", str(c10.get("fix")))


def run_g2(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    training, wsha = _current_weights(ctx)
    old = log.get(KEY_G2)
    rerun = _rerun_for(ctx, KEY_G2, old, wsha, training)
    crops = verify_crops(ctx, hash_all=False)
    _trained_on(training, crops)
    val = crops["val"]
    if not val:
        raise xrun.RunRefused("the crop store has no validation crop")
    labels = _val_labels(ctx, val)
    store = xrun.crop_root(None)
    cache = xrun.detector_cache_root(None) / G2_CACHE_NAME
    if os.path.lexists(cache) and rerun is None:
        _stop(f"{G2_CACHE_REL} exists without a g2 record for this detector (an interrupted g2 run): stop and ask the "
              f"author", "g2_cache_orphan", file=G2_CACHE_REL)
    disk = xrun.start_guard(cache.parent, G2_PLANNED_BYTES, step="g2")
    offline = _go_offline()
    with _lock(ctx, "g2") as sess:
        boxes: List[np.ndarray] = []
        confs: List[np.ndarray] = []
        with xnet.network_guard() as guard:  # the model load and the inference
            det = _detector_factory()(xrun.weights_root(None) / BEST_NAME, sha256=wsha, input_size=IMGSZ,
                                      device=DEVICE, runs_root=xnet.runs_root())
            for i in range(0, len(val), xnet.PREDICT_BATCH):
                chunk = val[i:i + xnet.PREDICT_BATCH]
                out = det.predict([load_crop_png(store, e) for e in chunk])
                if len(out) != len(chunk):
                    raise RuntimeError("the detector returned another number of results than crops")
                for d in out:
                    if np.asarray(d.boxes).dtype != np.float32 or np.asarray(d.conf).dtype != np.float32:
                        raise RuntimeError("detector outputs are not float32")
                    boxes.append(np.asarray(d.boxes, np.float32).reshape(-1, 4))
                    confs.append(np.asarray(d.conf, np.float32).reshape(-1))
        lock = sess.fields()
        info = dict(det.info()) if hasattr(det, "info") else {}
    origins = [tuple(int(v) for v in e["origin"]) for e in val]
    truths = [g2_truth(labels[e["scene"]], o) for e, o in zip(val, origins)]
    triples = crop_triples(boxes, confs, origins, truths)
    ap = float(xdetect.ap_pt(triples))
    n_gt = int(sum(t[2] for t in triples))
    n_det = int(sum(len(c) for c in confs))
    n_kept = int(sum(len(t[0]) for t in triples))
    arrays = detections_arrays(boxes, confs)
    meta = {"format": G2_CACHE_FORMAT, "crops": [e["name"] for e in val], "scenes": [e["scene"] for e in val],
            "origins": [list(o) for o in origins], "weights_sha256": wsha, "manifest_sha256": crops["manifest_sha256"],
            "val_list_sha256": crops["val_list_sha256"], "input_size": IMGSZ, "settings": dict(xnet.PREDICT_SETTINGS),
            "device": DEVICE, "n_detections": n_det}
    prov = xrun.provenance(G2_CACHE_KIND, gate_report_sha256=ctx.gate_sha, files=G2_PRODUCERS)
    xrun.pre_write_check(cache.parent, sum(a.nbytes for a in arrays.values()) + (1 << 20), step="g2")
    if rerun is not None and os.path.lexists(cache):
        xrun.supersede_file(cache, supersede=True, reason=rerun.reason, fix=rerun.fix, record_name=G2_CACHE_REL, log=log)
    wc = xrun.write_cache_npz(cache, arrays, meta, provenance=prov, record_name=G2_CACHE_REL)
    passed = ap >= G2_THRESHOLD
    rec = xrun.make_record(
        KEY_G2, tool=TOOL, gate_report_sha256=ctx.gate_sha, retrain=training.get("phase") == "retrain",
        weights_sha256=wsha, weights={"file": BEST_REL, "sha256": wsha}, input_size=IMGSZ,
        settings=dict(xnet.PREDICT_SETTINGS), device=DEVICE, detector=info, n_crops=len(val),
        n_crops_with_objects=int(sum(1 for t in triples if t[2] > 0)), n_gt=n_gt, n_detections=n_det,
        n_removed_low=n_det - n_kept, ap_pt=ap, threshold=G2_THRESHOLD, passed=bool(passed),
        verdict="pass" if passed else "fail", post_filter="not applied (s7.5 applies it to Table I rows; B11)",
        truth="non-error label rows in the core: HIGH and MEDIUM count, LOW remove, no row outside the core",
        cache={k: wc[k] for k in ("file", "sha256", "bytes", "provenance")}, manifest_sha256=crops["manifest_sha256"],
        val_list_sha256=crops["val_list_sha256"],
        inputs=x_phase1._inputs(ctx, sorted(labels, key=list(ctx.d).index), ("labels",)), lock=lock,
        offline=offline, network_attempts=len(guard.attempts), network_attempts_run=_run_attempts(ctx),
        disk={"start": x_phase1._guard_numbers(disk)},
        environment=ctx.env)
    log.write_once(KEY_G2, rec, rerun=rerun)
    lines = [f"G2: AP_pt = {ap:.6f} on {len(val)} validation crops ({n_gt} objects, {n_det} detections, "
             f"{n_det - n_kept} removed by LOW rows): {'PASS' if passed else 'FAIL'} against {G2_THRESHOLD}",
             f"detections cached in {G2_CACHE_REL} (SHA-256 {wc['sha256']})"
             + ("" if passed else "; G2 failed: debug, then the C10 record (x_detector.py c10) or report the failure")]
    return EXIT_OK, log.write_summary("x_detector g2", lines)


# ------------------------------------------------------------------ cf1


def read_g2_cache(g2: Mapping[str, object]) -> Tuple[Dict[str, np.ndarray], dict]:
    """The cached detections, refused unless the file has the SHA-256 of the g2 record."""
    cache = xrun.detector_cache_root(None) / G2_CACHE_NAME
    want = (g2.get("cache") or {}).get("sha256")
    if not cache.is_file() or xrun.sha256_file(cache) != want:
        raise xrun.RunRefused(f"{G2_CACHE_REL} is missing or differs from the g2 record: the cached detections do "
                              f"not verify")
    arrays, meta = xrun.read_cache_npz(cache)
    return arrays, dict(meta)


def run_cf1(ctx) -> Tuple[int, str]:
    log = ctx.log
    _common(ctx)
    g2 = log.get(KEY_G2)
    if not isinstance(g2, Mapping):
        raise xrun.RunRefused("no g2 record: run x_detector.py g2 first")
    training, wsha = _current_weights(ctx)
    if log.get(KEY_C10) is not None and training.get("phase") != "retrain":
        raise xrun.RunRefused("the C10 record is in force: retrain, then g2, then cf1 on the final detector")
    if g2.get("weights_sha256") != wsha:
        raise xrun.RunRefused("the g2 record belongs to other weights: run g2 on the current detector first")
    old = log.get(KEY_CF1)
    rerun = _rerun_for(ctx, KEY_CF1, old, wsha, training)
    arrays, meta = read_g2_cache(g2)
    a7_check(ctx, (g2.get("cache") or {}).get("provenance"), G2_CACHE_KIND, "the cached G2 detections")
    stale_g2 = x_phase1._stale_inputs(ctx, g2)
    if stale_g2:
        raise xrun.RunRefused(f"the g2 record was computed from labels caches that changed since "
                              f"({x_phase1._names_text(stale_g2)}): the cached detections are stale (A6)")
    crops = verify_crops(ctx, hash_all=False)
    _trained_on(training, crops)
    if (g2.get("manifest_sha256"), g2.get("val_list_sha256")) != (crops["manifest_sha256"], crops["val_list_sha256"]):
        raise xrun.RunRefused("the g2 record names another crop store than the current one: run g2 first")
    val = crops["val"]
    if meta.get("weights_sha256") != wsha or meta.get("crops") != [e["name"] for e in val] \
            or meta.get("manifest_sha256") != crops["manifest_sha256"]:
        raise xrun.RunRefused("the cached detections name other weights or other validation crops")
    boxes, confs = split_detections(arrays)
    if len(boxes) != len(val):
        raise xrun.RunRefused("the cached detections hold another number of crops than val.txt")
    labels = _val_labels(ctx, val)
    origins = [tuple(int(v) for v in e["origin"]) for e in val]
    triples = crop_triples(boxes, confs, origins, [g2_truth(labels[e["scene"]], o) for e, o in zip(val, origins)])
    ap = float(xdetect.ap_pt(triples))
    if ap != g2.get("ap_pt"):
        _stop(f"the cached detections give AP_pt {ap!r}, the g2 record {g2.get('ap_pt')!r}: stop and ask the author",
              "g2_not_reproduced")
    curve = xdetect.f1_curve(triples)
    c = xdetect.choose_c_f1(triples)
    k = int(np.flatnonzero(curve["grid"] == c)[0])
    rec = xrun.make_record(
        KEY_CF1, tool=TOOL, gate_report_sha256=ctx.gate_sha, retrain=training.get("phase") == "retrain",
        weights_sha256=wsha, c_f1=c, f1=float(curve["f1"][k]), tp=int(curve["tp"][k]), fp=int(curve["fp"][k]),
        fn=int(curve["fn"][k]), grid="0.01 to 0.99 in steps of 0.01 (ties to the smallest)",
        f1_curve=[float(v) for v in curve["f1"]], comparison="float32 (DEVIATIONS entry 20)",
        g2={"ap_pt": ap, "reproduced": True, "cache_sha256": (g2.get("cache") or {}).get("sha256")},
        manifest_sha256=crops["manifest_sha256"], val_list_sha256=crops["val_list_sha256"],
        n_crops=len(val), n_gt=int(sum(t[2] for t in triples)),
        inputs=x_phase1._inputs(ctx, sorted(labels, key=list(ctx.d).index), ("labels",)), environment=ctx.env)
    log.write_once(KEY_CF1, rec, rerun=rerun)
    lines = [f"c_F1 = {c} (F1 {float(curve['f1'][k]):.6f}: TP {int(curve['tp'][k])}, FP {int(curve['fp'][k])}, "
             f"FN {int(curve['fn'][k])}) from the cached detections; AP_pt reproduced exactly ({ap:.6f})"]
    return EXIT_OK, log.write_summary("x_detector cf1", lines)


# ------------------------------------------------------------------ c10


def run_c10(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    _common(ctx)
    if log.get(KEY_G2_FAILED) is not None:
        raise xrun.RunRefused("B12: G2 is reported as failed (phase1.g2_failed exists): no C10 fix record and no "
                              "retrain after it")
    g2 = log.get(KEY_G2)
    if not isinstance(g2, Mapping):
        raise xrun.RunRefused("C10 follows a failed G2: no g2 record")
    if g2.get("passed") is not False or g2.get("retrain"):
        raise xrun.RunRefused("C10 runs only after a failed first G2")
    if log.get(KEY_C10) is not None:
        raise xrun.WriteOnceRefused("s14 C10 runs once (phase1.c10 exists)")
    if args.kind not in C10_KINDS or args.case not in C10_CASES:
        raise xrun.RunRefused(f"c10 needs --kind {'|'.join(C10_KINDS)} and --case {'|'.join(C10_CASES)}")
    rr = x_phase1._rerun_of(args.reason, args.fix, "the C10 fix record (--reason and --fix)")
    if rr is None:
        raise xrun.RunRefused("the C10 fix record needs --reason TEXT and --fix REF")
    if ctx.gate_sha == g2.get("gate_report_sha256"):
        raise xrun.RunRefused("the gate report is unchanged since G2: the fix has not been gated (a code round, its "
                              "DEVIATIONS entry and a gate run come first)")
    rec = xrun.make_record(KEY_C10, tool=TOOL, gate_report_sha256=ctx.gate_sha, fix_kind=args.kind, case=args.case,
                           reason=rr.reason, fix=rr.fix, g2_ap_pt=g2.get("ap_pt"), g2_weights_sha256=g2.get("weights_sha256"),
                           g2_gate_report_sha256=g2.get("gate_report_sha256"), environment=ctx.env)
    log.write_once(KEY_C10, rec)
    need = "the crop store" + (", the labels caches, C2-X, item 15 and G1" if args.case == "shared" else "")
    lines = [f"C10 fix record: {args.kind}, case {args.case}; before retrain: rebuild {need} (B13)"]
    return EXIT_OK, log.write_summary("x_detector c10", lines)


# ------------------------------------------------------------------ report-g2-failed (code round R2c, F1)


def _g2_failed_reason_checks(log: xrun.Phase1Log, reason: str, g2: Mapping[str, object]) -> None:
    """The refusals of each reason (records only, before any file is read): no_fix_found without a c10 record,
    failed_after_c10 after the complete C10 chain (xphase1.c10_chain_complete)."""
    c10, training, cf1 = log.get(KEY_C10), log.get(KEY_TRAIN), log.get(KEY_CF1)
    if reason == "no_fix_found":
        if c10 is not None:
            raise xrun.RunRefused("no_fix_found: a C10 record exists (the C10 round ran): after its retrain, g2 and "
                                  "cf1 report failed_after_c10 instead")
        if not isinstance(training, Mapping) or training.get("phase") != "train" or g2.get("retrain"):
            raise xrun.RunRefused("no_fix_found: the detector record is not the first training")
        return
    if not isinstance(c10, Mapping):
        raise xrun.RunRefused("failed_after_c10 needs the C10 record: none exists (report no_fix_found instead)")
    if not isinstance(training, Mapping) or training.get("phase") != "retrain":
        raise xrun.RunRefused("failed_after_c10: the C10 retrain has not run (x_detector.py retrain first)")
    if not g2.get("retrain") or not _newer(g2, c10, str(c10.get("g2_gate_report_sha256") or "")):
        raise xrun.RunRefused("failed_after_c10: G2 has not been re-run on the retrained detector (x_detector.py g2 "
                              "after the retrain)")
    if not isinstance(cf1, Mapping) or not cf1.get("retrain") or cf1.get("weights_sha256") != g2.get("weights_sha256"):
        raise xrun.RunRefused("failed_after_c10: c_F1 has not been re-run on the final detector (x_detector.py cf1 "
                              "after g2)")
    if not xphase1.c10_chain_complete(c10, training, g2, cf1):
        raise xrun.RunRefused("failed_after_c10: the C10 chain is not complete (c10, retrain, g2 newer than the c10 "
                              "record and cf1 on the final detector)")


def run_report_g2_failed(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    _common(ctx)
    if log.get(KEY_G2_FAILED) is not None:
        raise xrun.WriteOnceRefused("phase1.g2_failed is written once (G2 is reported as failed)")
    reason = args.reason
    if reason not in G2_FAILED_REASONS:
        raise xrun.RunRefused(f"report-g2-failed needs --reason {'|'.join(G2_FAILED_REASONS)}")
    g2 = log.get(KEY_G2)
    if not isinstance(g2, Mapping):
        raise xrun.RunRefused("report-g2-failed follows a failed G2: no g2 record (run x_detector.py g2 first)")
    if g2.get("passed") is True:
        raise xrun.RunRefused(f"G2 passed (AP_pt {g2.get('ap_pt')} against {G2_THRESHOLD}): there is no G2 failure to "
                              f"report")
    if g2.get("passed") is not False:
        raise xrun.RunRefused("the g2 record has no pass field: run x_detector.py g2 first")
    _g2_failed_reason_checks(log, reason, g2)
    training, wsha = _current_weights(ctx)
    if g2.get("weights_sha256") != wsha:
        raise xrun.RunRefused("the g2 record belongs to other weights than the frozen detector: run g2 on it first")
    crops = verify_crops(ctx, hash_all=False)  # as cf1: G2 and the detector belong to the current crop store
    if (g2.get("manifest_sha256"), g2.get("val_list_sha256")) != (crops["manifest_sha256"], crops["val_list_sha256"]):
        raise xrun.RunRefused("the g2 record names another crop store than the current one: a rebuilt crop store "
                              "after a failed G2 is a C10 fix (c10, retrain, g2 and cf1 first)")
    _trained_on(training, crops)
    stale = x_phase1._stale_inputs(ctx, g2)
    if stale:
        raise xrun.RunRefused(f"the g2 record was computed from labels caches that changed since "
                              f"({x_phase1._names_text(stale)}): re-run g2 first (A6)")
    c10, cf1 = log.get(KEY_C10), log.get(KEY_CF1)
    rec = xrun.make_record(
        KEY_G2_FAILED, tool=TOOL, gate_report_sha256=ctx.gate_sha, reason=reason, g2_ap_pt=g2.get("ap_pt"),
        g2_threshold=G2_THRESHOLD, g2=xphase1.g2_identity(g2), c10_attempted=isinstance(c10, Mapping),
        c10={"utc": c10.get("utc"), "gate_report_sha256": c10.get("gate_report_sha256")}
        if isinstance(c10, Mapping) else None,
        c_f1={"utc": cf1.get("utc"), "weights_sha256": cf1.get("weights_sha256")}
        if reason == "failed_after_c10" else None,
        environment=ctx.env)
    probs = xphase1.g2_failed_problems(rec, g2, c10=c10, training=training, cf1=cf1)
    if probs:  # the refusals above cover every check of the verifier; a difference is a code error
        raise RuntimeError(f"the g2_failed record would not verify: {probs}")
    log.write_once(KEY_G2_FAILED, rec)
    lines = [f"G2 reported as failed under B12 ({reason}): AP_pt {g2.get('ap_pt')} below {G2_THRESHOLD} on the "
             f"{'retrained' if g2.get('retrain') else 'first'} detector; no further retrain",
             "S-CLS (x_scls.py) may run on this detector; the failure is reported in the letter (B16)"]
    return EXIT_OK, log.write_summary("x_detector report-g2-failed", lines)


# ------------------------------------------------------------------ entry

RUNNERS: Dict[str, Callable] = {"prepare": run_prepare, "dry-run": run_dry_run, "train": run_train,
                                "resume": run_resume, "g2": run_g2, "cf1": run_cf1, "c10": run_c10,
                                "retrain": run_retrain, "report-g2-failed": run_report_g2_failed}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Detector of phase 1 (rule version 4.0, sections 7.1, 7.3, 8.12, G2, "
                                             "C10; code rounds R2a and R2c).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=x_phase1._path, default=None,
                        help="data root (the downloader's --dest); default xroot.data_root(None)")
    lock = argparse.ArgumentParser(add_help=False)
    lock.add_argument("--lock-timeout", type=float, default=None,
                      help="seconds to wait for the MPS lock (default: wait); the lock is never removed")
    pp = sub.add_parser("prepare", parents=[common], help="copy the local COCO checkpoint (B18)")
    pp.add_argument("--source", type=x_phase1._path, default=None, help="the local COCO checkpoint")
    pp.add_argument("--origin", default=None,
                    help="B18: where the checkpoint comes from, in words (no path, no link), for example a local "
                         "copy verified at P1-01")
    sub.add_parser("dry-run", parents=[common, lock], help="the one 2-epoch dry run (E, patience)")
    sub.add_parser("train", parents=[common, lock], help="training with E and patience of the dry run")
    sub.add_parser("resume", parents=[common], help="the one resume after a crash (B14; never waits for the lock)")
    sub.add_parser("g2", parents=[common, lock], help="G2 on the validation crops (B11)")
    sub.add_parser("cf1", parents=[common], help="c_F1 from the cached G2 detections")
    pc = sub.add_parser("c10", parents=[common], help="the C10 fix record (s14, B13)")
    pc.add_argument("--kind", choices=C10_KINDS, default=None)
    pc.add_argument("--case", choices=C10_CASES, default=None)
    pc.add_argument("--reason", default=None, help="the fix in words")
    pc.add_argument("--fix", default=None, help="the logged implementation fix (for example a DEVIATIONS entry)")
    sub.add_parser("retrain", parents=[common, lock], help="the one C10 retrain")
    pr = sub.add_parser("report-g2-failed", parents=[common], help="report a failed G2 under B12 (code round R2c)")
    pr.add_argument("--reason", choices=G2_FAILED_REASONS, default=None,
                    help="no_fix_found (no C10 round) or failed_after_c10 (after the C10 retrain, g2 and cf1)")
    return ap


def _preflight(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> "x_phase1.Ctx":
    """The freeze, the draw tool's view of it, the pins with the run environment (A12) and the read gate, in
    this order, before anything else (as x_crops and x_phase1)."""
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
    """The freeze first, then the pins and the gate, then the subcommand, all inside xnet.network_guard (the
    training and G2 steps add their own guard around Ultralytics); refusals and stops mapped as in x_crops."""
    try:
        with xnet.network_guard() as outer:
            ctx = _preflight(args, project, log, env_out)
            ctx.outer_guard = outer  # its attempts (nested guards record in each) go into the run records
            return RUNNERS[args.cmd](ctx)
    except (xrun.ProjectPathRefused, x_holds.RealLogRefused, x_holds.HoldLogError) as e:
        raise xrun.RunRefused(str(e)) from None
    except x_g0x.RuleStop as e:
        raise xrun.RunStop(str(e), record_fields={"reason": "d_walk"}) from None
    except (x_g0x.Refused, x_draw.DrawRefused, x_download.Refused) as e:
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
        return int(e.code) if isinstance(e.code, int) else EXIT_REFUSED
    try:
        x_phase1._refuse_public(args, PATH_ARGUMENTS)
        log = xrun.Phase1Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_detector: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return EXIT_REFUSED
    env: dict = {}
    return xrun.guarded_run(args.cmd, lambda: _body(args, proj, log, env), log=log, extra=lambda: env)


if __name__ == "__main__":
    sys.exit(main())
