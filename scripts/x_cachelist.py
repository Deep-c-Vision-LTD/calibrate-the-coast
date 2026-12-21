"""Frozen list of the phase-1 caches (code round R1 of xview3_dev/PHASE1_PLAN.md, section 3 P1-03).

Rule version 4.0, section 15 Phase-1 caches, and author answer A7 of 8 Dec 2026: every cache phase 1 writes,
the learning caches of the later code rounds included, is named here once, so later rounds do not change the
list. The phase-1 verifier (``x_phase1.py verify``) and, from code round R3, the downloader read it.

Standard library only and no project import (the downloader imports it without the scientific packages); no
entry point. Paths are project-relative POSIX names; a log record is named by its key in the "phase1" section
of the validation G0-X log (``PHASE1_LOG``, rule section 12).

Per scene of D (D order), code round R1:
  cache/xview3/<scene>/<kind>.npz for kind in SCENE_KINDS, and the quicklooks
  cache/xview3_quicklooks/<scene>_<layer>.png for layer in QUICKLOOK_LAYERS (no "official" quicklook for a
  scene whose official land mask is unavailable).
Per scene of D2 (the last scenes of D), code round R2b: cache/xview3/<scene>/scls_half.npz.
Global: the R1 records c2x (which also holds the quicklook names and SHA-256 values, answer A8) and g1; the
learning caches of rounds R2a (crop store with its manifest, data file and validation-crop list, COCO copy,
detector weights, dry run, training, G2, c_F1, C10 if it runs, the g2_failed record of code round R2c if G2
is reported as failed, cached validation detections; answer C1) and
R2b (the S-CLS backbone file copied into weights/ by the C11 step, answer B17: GoogLeNet unless contingent
C11 is in force, then ResNet-50; S-CLS weights at 800 and 400 px and of the half split with their AUC logs
and records, the C11 record and the D2 score record).

Code round R3, S1 (13) (author decision 11 of DEC11, 10 Dec 2026): the one implementation of the cache check
that the downloader (phase 2 refuses unless it passes), x_phase1.py read-only, remove-d and exit-report
(checklist item 13) all call. The list above is unchanged (LIST_ID stays). Hashing only, never parsing:

  sha256_file(path)          SHA-256 of a regular file (a link or any other entry is a ValueError), 1 MiB chunks.
  record_sha256(value)       SHA-256 of the canonical JSON of a log record: json.dumps(value, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=True, allow_nan=False), ASCII bytes.
  folder_digest(path)        (n_files, SHA-256) of a folder: every regular file under it, links never followed,
                             names ".DS_Store" skipped (Finder metadata), empty folders ignored; the digest is the
                             SHA-256 of the UTF-8 lines "<relative POSIX name>\\t<file SHA-256>\\n" sorted by name.
                             A link, a special entry or a name with a control character is a ValueError, and so
                             is a ``path`` that is not itself a real folder.
  list_entries(args)         required_caches(stage "all") for the list arguments of a cache_hashes block, with
                             weights/<args["backbone"]> as the scls_backbone entry.
  latest_verification(sec)   (index in "events", record) of the last verification event of stage "all", or None.
  verification_problems(sec, project, d_order)
                             [] when the latest stage-all verification record is complete and every listed
                             cache under ``project`` still has its recorded hash; otherwise the problems.

The cache_hashes block (written by x_phase1.py verify --stage all into its verification record, only when that
verification passes; never in a stage "p1" or "learning" record):

  {"list_id": LIST_ID,
   "args": {"d_order": [20 IDs, D order], "d2": [the last 10], "official_unavailable": [IDs, D order],
            "c10": bool, "c11": bool, "g2_failed": bool, "backbone": <file name of the S-CLS backbone copy>},
   "files": {<project-relative name>: <SHA-256>, ...},             every form "file" entry of list_entries
   "folders": {<name>: {"n_files": int, "sha256": <digest>}},      every form "folder" entry (the crop store)
   "records": {"phase1.<name>": <record_sha256>, ...}}             every form "log_key" entry

Test rail: while a test runs (``PYTEST_CURRENT_TEST`` set) verification_problems refuses a ``project`` in the
project folder (``REAL_PROJECT``, string comparison) before any file-system call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

LIST_ID = "x_cachelist 1 (code round R1, rule version 4.0)"
CACHE_ROOT = "cache/xview3"
QUICKLOOK_ROOT = "cache/xview3_quicklooks"
CROP_ROOT = "cache/xview3_crops"
DETECTOR_CACHE_ROOT = "cache/xview3_detector"
WEIGHTS_ROOT = "weights"
PHASE1_LOG = "logs/x_day1_checks.json"  # rule section 12: the G0-X log of D (rule_v3.G0X_LOG["D"])
PHASE1_SECTION = "phase1"
D_SIZE = 20  # rule section 1 (rule_v3.D_SIZE)
D1_SIZE = 10  # rule section 1: D1 = the first 10 scenes of D in D order, D2 = the other 10 (rule_v3.D1_SIZE)

STAGES = ("p1", "all")  # "p1": the caches of code round R1 (verify --stage p1); "all": every cache
ROUNDS = ("R1", "R2a", "R2b")
SCENE_KINDS = ("geometry", "validity", "landmask", "official", "groups", "cfar_cells", "bmax", "labels")
D2_SCENE_KINDS = ("scls_half",)
QUICKLOOK_LAYERS = ("L_V1", "L_V2", "L_V3", "N", "official")
#: the S-CLS backbone files of rule section 4 and contingent C11 (rule_v3.CLS_CHECKPOINT and
#: rule_v3.CLS_FALLBACK_CHECKPOINT; a test checks the equality); B17 copies the chosen one into weights/
CLS_CHECKPOINT = "googlenet-1378be20.pth"
CLS_FALLBACK_CHECKPOINT = "resnet50-0676ba61.pth"

# code round R3, S1 (13): the cache_hashes block of the stage-all verification record and the cache check
CACHE_HASHES_KEY = "cache_hashes"
CACHE_HASHES_FIELDS = ("list_id", "args", "files", "folders", "records")
ARGS_FIELDS = ("d_order", "d2", "official_unavailable", "c10", "c11", "g2_failed", "backbone")
COMPLETE_ROUNDS = ("R2a", "R2b")  # parts.learning.rounds of a complete stage-all record
SKIPPED_NAMES = (".DS_Store",)  # never part of a folder digest (Finder writes them; Spotlight is off for cache/)
CHUNK = 1 << 20
WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
READ_ONLY_KIND = "read_only"  # the phase1 event of x_phase1.py read-only (xrun.R3_RECORD_KINDS)
NO_RECORD = "no verification record of stage all (x_phase1.py verify --stage all)"
REAL_PROJECT = Path(__file__).resolve().parents[1]  # never replaced: the folder the test rail protects
TEST_ENV = "PYTEST_CURRENT_TEST"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class RealProjectRefused(PermissionError):
    """While a test runs, the cache check was given the project folder; refused before any file-system call."""


class CacheEntry(NamedTuple):
    """One required cache. form "file" or "folder" (``path`` is the project-relative name) or "log_key"
    (``path`` is PHASE1_LOG and ``key`` the dotted key in it); scope "scene" (``scene`` set) or "global";
    stage "p1" (code round R1) or "learning" (rounds R2a and R2b)."""

    path: str
    kind: str
    scope: str
    scene: Optional[str]
    form: str
    key: Optional[str]
    stage: str
    round: str


def log_key(name: str) -> str:
    """Dotted key of a phase-1 record: "phase1.<name>"."""
    return f"{PHASE1_SECTION}.{_check_id(name, 'record name')}"


def _check_id(value, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not _ID_RE.match(value):
        raise ValueError(f"unsafe {what} {value!r}")
    return value


def scene_cache_path(scene_id: str, kind: str) -> str:
    """cache/xview3/<scene>/<kind>.npz (the layout of xview3.cache_path)."""
    if kind not in SCENE_KINDS + D2_SCENE_KINDS:
        raise ValueError(f"unknown scene cache kind {kind!r}")
    return f"{CACHE_ROOT}/{_check_id(scene_id, 'scene ID')}/{kind}.npz"


def quicklook_path(scene_id: str, layer: str) -> str:
    """cache/xview3_quicklooks/<scene>_<layer>.png."""
    if layer not in QUICKLOOK_LAYERS:
        raise ValueError(f"unknown quicklook layer {layer!r}")
    return f"{QUICKLOOK_ROOT}/{_check_id(scene_id, 'scene ID')}_{layer}.png"


def default_d2(d_order: Sequence[str]) -> List[str]:
    """D2 = the scenes of D after the first D1_SIZE, in D order (rule section 1)."""
    return list(d_order[D1_SIZE:])


def _file(path: str, kind: str, rnd: str, stage: str = "learning") -> CacheEntry:
    return CacheEntry(path, kind, "global", None, "file", None, stage, rnd)


def _record(name: str, kind: str, rnd: str, stage: str = "learning") -> CacheEntry:
    return CacheEntry(PHASE1_LOG, kind, "global", None, "log_key", log_key(name), stage, rnd)


def _learning(c10: bool, c11: bool, g2_failed: bool = False) -> List[CacheEntry]:
    out = [
        CacheEntry(CROP_ROOT, "crop_store", "global", None, "folder", None, "learning", "R2a"),
        _file(f"{CROP_ROOT}/manifest.json", "crop_manifest", "R2a"),
        _file(f"{CROP_ROOT}/data.yaml", "crop_data_yaml", "R2a"),
        _file(f"{CROP_ROOT}/val.txt", "crop_val_list", "R2a"),
        _file(f"{WEIGHTS_ROOT}/yolo11s_coco.pt", "coco_checkpoint", "R2a"),
        _file(f"{WEIGHTS_ROOT}/yolo11s_coco.pt.sha256", "coco_checkpoint_sha256", "R2a"),
        _record("detector_dry_run", "detector_dry_run_record", "R2a"),
        _record("detector_training", "detector_training_record", "R2a"),
        _file(f"{WEIGHTS_ROOT}/x_yolo11s_best.pt", "detector_weights", "R2a"),
        _file(f"{WEIGHTS_ROOT}/x_yolo11s_best.pt.sha256", "detector_weights_sha256", "R2a"),
        _file(f"{DETECTOR_CACHE_ROOT}/g2_detections.npz", "g2_detections", "R2a"),
        _record("g2", "g2_record", "R2a"),
        _record("c_f1", "c_f1_record", "R2a"),
    ]
    if c10:
        out.append(_record("c10", "c10_record", "R2a"))
    if g2_failed:  # code round R2c (F1, B12 and B16): the report of a failed G2, contingent as the C10 record
        out.append(_record("g2_failed", "g2_failed_record", "R2a"))
    out.append(_file(f"{WEIGHTS_ROOT}/{CLS_FALLBACK_CHECKPOINT if c11 else CLS_CHECKPOINT}", "scls_backbone", "R2b"))
    for tag in ("800", "400", "half"):
        out += [_file(f"{WEIGHTS_ROOT}/x_scls_{tag}.pt", f"scls_weights_{tag}", "R2b"),
                _file(f"{WEIGHTS_ROOT}/x_scls_{tag}_auc.json", f"scls_auc_{tag}", "R2b"),
                _record(f"scls_{tag}", f"scls_record_{tag}", "R2b")]
    out += [_record("c11", "c11_record", "R2b"), _record("scls_d2_scores", "scls_d2_scores_record", "R2b")]
    return out


def _check_lists(d_order, d2, official_unavailable) -> Tuple[Tuple[str, ...], Tuple[str, ...], frozenset]:
    if isinstance(d_order, str) or isinstance(d2, str):
        raise TypeError("d_order and d2 are sequences of scene IDs")
    d = tuple(_check_id(s, "scene ID") for s in d_order)
    if not d:
        raise ValueError("D is empty")
    if len(set(d)) != len(d):
        raise ValueError("D lists a scene more than once")
    tail = tuple(_check_id(s, "scene ID") for s in d2)
    if tail and tail != d[len(d) - len(tail):]:
        raise ValueError("D2 must be the last scenes of D, in D order")
    off = frozenset(_check_id(s, "scene ID") for s in official_unavailable)
    if not off <= set(d):
        raise ValueError("official_unavailable names scenes outside D")
    return d, tail, off


def required_caches(d_order: Sequence[str], d2: Sequence[str], *, stage: str = "all",
                    official_unavailable: Sequence[str] = (), c10: bool = False,
                    c11: bool = False, g2_failed: bool = False) -> Tuple[CacheEntry, ...]:
    """Every cache required for D (``d_order``) and D2 (``d2``, the tail of D in D order): the scene caches of
    each D scene (scene-major, SCENE_KINDS order), the quicklooks of each D scene (QUICKLOOK_LAYERS order, no
    official layer for the scenes of ``official_unavailable``), the R1 records, then (stage "all") the learning
    caches of rounds R2a and R2b (the C10 record only if ``c10``; the g2_failed record of code round R2c, after
    the C10 entry, only if ``g2_failed``; the ResNet-50 backbone copy instead of the GoogLeNet one if ``c11``) and
    scls_half for each D2 scene."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if not isinstance(c10, bool) or not isinstance(c11, bool) or not isinstance(g2_failed, bool):
        raise TypeError("c10, c11 and g2_failed must be True or False")
    d, tail, off = _check_lists(d_order, d2, official_unavailable)
    out: List[CacheEntry] = []
    for s in d:
        out += [CacheEntry(scene_cache_path(s, k), k, "scene", s, "file", None, "p1", "R1") for k in SCENE_KINDS]
    for s in d:
        out += [CacheEntry(quicklook_path(s, layer), "quicklook", "scene", s, "file", None, "p1", "R1")
                for layer in QUICKLOOK_LAYERS if not (layer == "official" and s in off)]
    out += [_record("c2x", "c2x_record", "R1", "p1"), _record("g1", "g1_record", "R1", "p1")]
    if stage == "all":
        out += _learning(c10, c11, g2_failed)
        out += [CacheEntry(scene_cache_path(s, k), k, "scene", s, "file", None, "learning", "R2b")
                for s in tail for k in D2_SCENE_KINDS]
    return tuple(out)


def required_files(d_order: Sequence[str], d2: Sequence[str], *, stage: str = "all",
                   official_unavailable: Sequence[str] = (), c10: bool = False,
                   c11: bool = False, g2_failed: bool = False) -> Tuple[str, ...]:
    """The project-relative names of the required files (form "file") of ``required_caches``, in its order."""
    return tuple(e.path for e in required_caches(d_order, d2, stage=stage, official_unavailable=official_unavailable,
                                                 c10=c10, c11=c11, g2_failed=g2_failed) if e.form == "file")


# ------------------------------------------------------------------ code round R3, S1 (13): hashes and the check


def sha256_file(path) -> str:
    """SHA-256 of a regular file, read in 1 MiB chunks. A link (even to a regular file), a folder or any other
    entry is a ValueError; a missing name is a FileNotFoundError. The file is opened without following a link."""
    p = os.fspath(path)
    name = os.path.basename(p)
    if not stat.S_ISREG(os.lstat(p).st_mode):
        raise ValueError(f"{name} is not a regular file (a link, a folder or another entry)")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{name} is not a regular file (a link, a folder or another entry)")
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            h.update(chunk)
    finally:
        os.close(fd)
    return h.hexdigest()


def record_sha256(value) -> str:
    """SHA-256 of the canonical JSON of a log record (key order ignored, fixed separators, ASCII escapes; NaN and
    infinity are a ValueError, a value that is not a JSON type a TypeError)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _walk(folder: str, prefix: str, rows: List[Tuple[str, str]]) -> None:
    with os.scandir(folder) as it:
        names = sorted(e.name for e in it)
    for name in names:
        rel = prefix + name
        if any(ord(c) < 0x20 for c in name):
            raise ValueError("a name in the folder holds a control character (a tab or a line break)")
        full = os.path.join(folder, name)
        mode = os.lstat(full).st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"{rel} is a link (links are never followed)")
        if stat.S_ISDIR(mode):
            _walk(full, rel + "/", rows)
        elif stat.S_ISREG(mode):
            if name not in SKIPPED_NAMES:
                rows.append((rel, sha256_file(full)))
        else:
            raise ValueError(f"{rel} is neither a regular file nor a folder")


def folder_digest(path) -> Tuple[int, str]:
    """(n_files, digest) of a real folder (not a link): every regular file under it (links never followed;
    ".DS_Store" skipped; empty folders not counted), the digest being the SHA-256 of the UTF-8 lines
    "<relative POSIX name>\\t<SHA-256 of the file>\\n" sorted by name. A link or any other entry under it, or a
    name with a control character, is a ValueError; a missing folder a FileNotFoundError."""
    top = os.fspath(path)
    if not stat.S_ISDIR(os.lstat(top).st_mode):
        raise ValueError(f"{os.path.basename(top)} is not a folder (a link, a file or another entry)")
    rows: List[Tuple[str, str]] = []
    _walk(top, "", rows)
    rows.sort()
    body = "".join(f"{rel}\t{sha}\n" for rel, sha in rows)
    return len(rows), hashlib.sha256(body.encode("utf-8")).hexdigest()


def list_entries(args, *, backbone_names: Sequence[str] = (CLS_CHECKPOINT, CLS_FALLBACK_CHECKPOINT)
                 ) -> Tuple[CacheEntry, ...]:
    """The stage-all list for the list arguments ``args`` of a cache_hashes block (exactly ARGS_FIELDS):
    required_caches(args["d_order"], args["d2"], stage="all", official_unavailable=..., c10=..., c11=...,
    g2_failed=...), with the scls_backbone entry at weights/<args["backbone"]>. ``backbone_names`` are the
    GoogLeNet and the ResNet-50 file names (x_phase1.SCLS_BACKBONE_NAMES; the S-CLS test worlds use their own),
    and args["backbone"] must be backbone_names[args["c11"]]. TypeError or ValueError otherwise."""
    if not isinstance(args, Mapping):
        raise TypeError("the list arguments are a JSON object")
    if set(args) != set(ARGS_FIELDS):
        raise ValueError(f"the list arguments have exactly the fields {list(ARGS_FIELDS)}")
    for k in ("d_order", "d2", "official_unavailable"):
        if not isinstance(args[k], (list, tuple)):
            raise TypeError(f"args.{k} is a list of scene IDs")
    for k in ("c10", "c11", "g2_failed"):
        if not isinstance(args[k], bool):
            raise TypeError(f"args.{k} must be True or False")
    names = tuple(backbone_names)
    if len(names) != 2 or not all(isinstance(n, str) and _FILE_NAME_RE.match(n) for n in names):
        raise ValueError("backbone_names are two plain file names (GoogLeNet, then the C11 fallback)")
    if args["backbone"] != names[int(args["c11"])]:
        raise ValueError("args.backbone is not the backbone file of args.c11")
    path = f"{WEIGHTS_ROOT}/{args['backbone']}"
    return tuple(e._replace(path=path) if e.kind == "scls_backbone" else e
                 for e in required_caches(args["d_order"], args["d2"], stage="all",
                                          official_unavailable=args["official_unavailable"], c10=args["c10"],
                                          c11=args["c11"], g2_failed=args["g2_failed"]))


def _events(section) -> Optional[list]:
    ev = section.get("events") if isinstance(section, Mapping) else None
    return list(ev) if isinstance(ev, (list, tuple)) else None


def latest_verification(section) -> Optional[Tuple[int, dict]]:
    """(index in the phase1 "events", record) of the last verification event of stage "all" (passing or not), or
    None if there is none (or the section or its events are not in the expected form)."""
    ev = _events(section)
    for i in range(len(ev or []) - 1, -1, -1):
        e = ev[i]
        if isinstance(e, Mapping) and e.get("kind") == "verification" and e.get("stage") == "all":
            return i, dict(e)
    return None


def _norm(path) -> str:
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return os.path.normpath(os.path.abspath(os.path.expanduser(p))).casefold()


def _guard_project(project) -> None:
    """While a test runs, RealProjectRefused for a project in the project folder (string comparison only,
    case-insensitive like the default macOS volume; no file-system call)."""
    if TEST_ENV in os.environ:
        a, r = _norm(project), _norm(REAL_PROJECT)
        if a == r or a.startswith(r + os.sep):
            raise RealProjectRefused("the cache check names the project folder, which no test may read")


def _open_holds(ev: list) -> List[int]:
    """The indices of the open driver holds (a copy of xrun.open_holds_of: every stop event that no later
    release event names by its index)."""
    released = set()
    for i, e in enumerate(ev):
        if isinstance(e, Mapping) and e.get("kind") == "release":
            j = e.get("stop_index")
            if isinstance(j, int) and not isinstance(j, bool) and 0 <= j < i:
                released.add(j)
    return [i for i, e in enumerate(ev) if isinstance(e, Mapping) and e.get("kind") == "stop" and i not in released]


def _args_reasons(section: Mapping, args: Mapping, d: List[str]) -> List[str]:
    """The list arguments against D and the phase1 records, with the expressions of x_phase1.py verify
    (_p1_result and _learning_result)."""
    out = []
    if list(args["d_order"]) != d:
        out.append("args.d_order differs from D")
    if list(args["d2"]) != default_d2(list(args["d_order"])):
        out.append(f"args.d2 is not D2 (the scenes of D after the first {D1_SIZE})")
    c10 = section.get("c10") is not None
    if args["c10"] is not c10:
        out.append(f"args.c10 contradicts the phase1 records (a c10 record {'exists' if c10 else 'does not exist'})")
    c11_rec = section.get("c11")
    if args["c11"] is not (isinstance(c11_rec, Mapping) and bool(c11_rec.get("in_force"))):
        out.append("args.c11 contradicts the c11 record")
    g2 = section.get("g2")
    if args["g2_failed"] is not (section.get("g2_failed") is not None
                                 or (isinstance(g2, Mapping) and g2.get("passed") is not True)):
        out.append("args.g2_failed contradicts the g2 and g2_failed records")
    pass_a = section.get("pass_a")
    unavailable = [s for s in d if isinstance(pass_a, Mapping) and isinstance(pass_a.get(s), Mapping)
                   and pass_a[s].get("official_status") == "unavailable"]
    if list(args["official_unavailable"]) != unavailable:
        out.append("args.official_unavailable contradicts the pass-A records (official_status unavailable)")
    return out


def _wanted(entries: Sequence[CacheEntry]) -> Dict[str, List[str]]:
    return {"files": [e.path for e in entries if e.form == "file"],
            "folders": [e.path for e in entries if e.form == "folder"],
            "records": [e.key for e in entries if e.form == "log_key"]}


def _hash_form_ok(group: str, value) -> bool:
    if group == "folders":
        n = value.get("n_files") if isinstance(value, Mapping) else None
        return (isinstance(n, int) and not isinstance(n, bool) and n >= 0 and isinstance(value.get("sha256"), str)
                and bool(_HEX_RE.match(value["sha256"])))
    return isinstance(value, str) and bool(_HEX_RE.match(value))


def _hash_reasons(entries: Sequence[CacheEntry], block: Mapping) -> List[str]:
    out = []
    missing, extra, bad = [], [], []
    for group, names in _wanted(entries).items():
        have = block.get(group)
        have = have if isinstance(have, Mapping) else {}
        want = set(names)
        missing += [n for n in names if n not in have]
        extra += [str(n) for n in have if n not in want]
        bad += [n for n in names if n in have and not _hash_form_ok(group, have[n])]
    if missing:
        out.append(f"{len(missing)} listed cache(s) without a hash in cache_hashes (first: {missing[0]})")
    if extra:
        out.append(f"{len(extra)} name(s) in cache_hashes that the list does not name (first: {extra[0]})")
    if bad:
        out.append(f"{len(bad)} hash value(s) in cache_hashes not in the expected form (first: {bad[0]})")
    return out


def _log_reasons(section: Mapping, ev: list, index: int, rec: Mapping) -> List[str]:
    out = []
    holds = _open_holds(ev)
    if holds:
        out.append(f"{len(holds)} open driver hold(s) in the phase1 section (first: phase1 event {holds[0]})")
    for kind in ("supersede", "stale_reason"):
        later = [i for i, e in enumerate(ev) if i > index and isinstance(e, Mapping) and e.get("kind") == kind]
        if later:
            out.append(f"a {kind} record follows it (phase1 event {later[0]})")
    utc = rec.get("utc")
    reruns = section.get("reruns")
    if not isinstance(utc, str) or not _UTC_RE.match(utc):
        out.append("the record has no time (utc)")
    elif reruns is not None and not isinstance(reruns, (list, tuple)):
        out.append("the reruns of the phase1 section are not a list")
    else:
        late = [r for r in reruns or [] if not (isinstance(r, Mapping) and isinstance(r.get("utc"), str)
                                               and r["utc"] < utc)]
        if late:
            out.append(f"{len(late)} write-once record(s) re-run at or after it (reruns of the phase1 section)")
    return out


def _record_reasons(section: Mapping, ev: list, index: int, rec: Mapping, d: List[str],
                    backbone_names: Sequence[str]) -> Tuple[List[str], Tuple[CacheEntry, ...]]:
    """Why the stage-all record at ``index`` is not complete ([] if it is), and the entries of its list."""
    out: List[str] = []
    entries: Tuple[CacheEntry, ...] = ()
    if rec.get("ok") is not True:
        out.append("ok is not true")
    n = rec.get("n_problems")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == 0):
        out.append("n_problems is not 0")
    parts = rec.get("parts") if isinstance(rec.get("parts"), Mapping) else {}
    p1, lrn = parts.get("p1"), parts.get("learning")
    rounds = lrn.get("rounds") if isinstance(lrn, Mapping) else None
    if not (isinstance(p1, Mapping) and p1.get("ok") is True and isinstance(lrn, Mapping) and lrn.get("ok") is True
            and isinstance(rounds, (list, tuple)) and list(rounds) == list(COMPLETE_ROUNDS)):
        out.append(f"parts p1 and learning are not both ok with rounds {' and '.join(COMPLETE_ROUNDS)}")
    block = rec.get(CACHE_HASHES_KEY)
    if not isinstance(block, Mapping):
        out.append("no cache_hashes block (a record of the code before R3: run x_phase1.py verify --stage all again)")
    elif block.get("list_id") != LIST_ID:
        out.append("cache_hashes names another cache list (its list_id is not the LIST_ID of this code)")
    else:
        try:
            entries = list_entries(block.get("args"), backbone_names=backbone_names)
        except (TypeError, ValueError) as e:
            out.append(f"the list arguments are not valid ({e})")
        else:
            out += _args_reasons(section, block["args"], d)
            out += _hash_reasons(entries, block)
    out += _log_reasons(section, ev, index, rec)
    return out, entries


def _rehash_problems(section: Mapping, ev: list, project, entries: Sequence[CacheEntry],
                     block: Mapping) -> List[str]:
    root = Path(os.fspath(project))
    sealed = next((i for i, e in enumerate(ev) if isinstance(e, Mapping) and e.get("kind") == READ_ONLY_KIND), None)
    differ: List[str] = []
    missing: List[str] = []
    writable: List[str] = []
    for e in entries:
        if e.form == "log_key":
            value = section.get(e.key.split(".", 1)[1])
            if value is None:
                missing.append(e.key)
                continue
            try:
                same = record_sha256(value) == block["records"][e.key]
            except (TypeError, ValueError):
                same = False
            if not same:
                differ.append(e.key)
            continue
        p = root.joinpath(*e.path.split("/"))
        try:
            if e.form == "folder":
                got = folder_digest(p)
                want = block["folders"][e.path]
                same = got == (want["n_files"], want["sha256"])
                mode = 0
            else:
                mode = os.lstat(p).st_mode
                same = sha256_file(p) == block["files"][e.path]
        except (OSError, ValueError):
            missing.append(e.path)
            continue
        if not same:
            differ.append(e.path)
        if e.form == "file" and sealed is not None and mode & WRITE_BITS:
            writable.append(e.path)
    out = []
    if differ:
        out.append(f"{len(differ)} listed cache(s) differ from the verification record (first: {differ[0]})")
    if missing:
        out.append(f"{len(missing)} listed cache(s) missing or not regular files (first: {missing[0]})")
    if writable:
        out.append(f"{len(writable)} listed cache file(s) still writable although the caches are read-only since "
                   f"phase1 event {sealed} (first: {writable[0]})")
    return out


def verification_problems(section, project, d_order: Sequence[str], *,
                          backbone_names: Sequence[str] = (CLS_CHECKPOINT, CLS_FALLBACK_CHECKPOINT),
                          rehash: bool = True) -> List[str]:
    """The S1 (13) cache check, [] when it passes. ``section`` is the phase1 section of the validation G0-X log,
    ``project`` the folder the listed names are relative to, ``d_order`` the 20 scenes of D in D order (a
    TypeError or ValueError if it is not a valid D). In this order:

    (a) [NO_RECORD] when the section has no verification event of stage "all";
    (b) one problem "the verification record of stage all (phase1 event N) is incomplete: r1; r2; ..." (at most
        five reasons, then "(and K more)") when the latest such record is not complete: ok True, n_problems 0,
        parts p1 and learning both ok with rounds R2a and R2b, a cache_hashes block of this LIST_ID whose list
        arguments give a valid list (list_entries), equal D and D2, and agree with the phase1 records (c10, c11,
        g2_failed, official_unavailable; the backbone name follows c11), a hash in the expected form for every
        file, folder and record of that list and no other name; no open driver hold in the section; no supersede
        or stale_reason event after the record; no reruns entry at or after its time. Nothing is hashed then;
    (c) with ``rehash`` (the default), every listed file under ``project`` hashed again (sha256_file), the folder
        digested again (folder_digest) and every listed record hashed from ``section`` (record_sha256), giving
        "N listed cache(s) differ from the verification record (first: NAME)", then "N listed cache(s) missing
        or not regular files (first: NAME)" (NAME the first in list order); and, once a read_only event exists
        in the section, "N listed cache file(s) still writable although the caches are read-only since phase1
        event K (first: NAME)" for listed files (not folders) with a write bit. Without ``rehash`` no file-system
        call is made.

    While a test runs, a ``project`` in the project folder raises RealProjectRefused first."""
    _guard_project(project)
    d = list(_check_lists(d_order, (), ())[0])
    found = latest_verification(section)
    if found is None:
        return [NO_RECORD]
    index, rec = found
    ev = _events(section) or []
    reasons, entries = _record_reasons(section, ev, index, rec, d, backbone_names)
    if reasons:
        more = f" (and {len(reasons) - 5} more)" if len(reasons) > 5 else ""
        return [f"the verification record of stage all (phase1 event {index}) is incomplete: "
                f"{'; '.join(reasons[:5])}{more}"]
    if not rehash:
        return []
    return _rehash_problems(section, ev, project, entries, rec[CACHE_HASHES_KEY])
