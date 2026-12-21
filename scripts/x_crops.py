"""Detector crop store of D (code round R2a of xview3_dev/PHASE1_PLAN.md, section 3 P1-04; rule version 4.0).

Rule section 7.1, training data of the detector: 800 x 800 cores of D's units in the three uint8 channels of
the network input mapping (g_VV, g_VH, g_mean), stored as lossless PNG; labels are 20 x 20 px squares centred
on (col + 0.5, row + 0.5) of every object (HIGH or MEDIUM, vessels and non-vessels, one class), clipped to the
crop and kept if at least 50% of their area is inside and both sides are at least 2 px; LOW rows are not
boxed. The set is every object-bearing core, capped at 1,500 (seed 0), plus an equal number of empty cores
(no label row of any confidence), or all empty cores if there are fewer; validation 10% stratified by scene
(seed 0; integer half-up rounding, author answer B1; one generator, answer B15).

  x_crops.py [--root DEST]
  x_crops.py [--root DEST] --supersede --reason TEXT --fix REF

Steps (D only, the scenes one at a time in D order, never in parallel):

1. The freeze (xroot.verify_freeze, then the draw tool's view of it), the pins (A12) with the run environment
   and the read gate, before anything else; the public split is refused by name (lookalikes included) before
   any file call. Refused while a driver hold is open, and unless D, C1 and the D-sets record of
   ``x_phase1.py check`` still hold, the pass-A record of every D scene, the c2x record (on this D) and the
   pass-B record of every D scene exist with inputs that have not changed since, the last
   ``verify --stage p1`` record passed with no R1 cache replaced after it, and the producing modules of the
   caches read here are unchanged or covered by a logged stale reason (A7).
2. Per D scene, the core tuples (k, r, c, n_objects, n_any) over its units in row-major order (1-based cells),
   from the verified geometry, validity and labels caches (each checked against the SHA-256 of its record):
   n_objects = ``labels.counts["object"]`` (HIGH or MEDIUM rows, vessels and non-vessels) and n_any =
   ``labels.counts["any"]`` (rows of any confidence); label errors are in neither (xlabels.scene_labels).
3. ``xdetect.plan_crops`` with seed 0, cap 1,500 and validation share 0.10 (the module constants below).
4. The A11 start guard with the planned write (an upper bound per file not yet on disk), then per scene that
   has a crop: the scene decoded through the pass-A path (x_phase1's locate and headers, then
   ``xview3.decode_scene`` with ``xp1cache.DECODE_KWARGS``; no backscatter cache exists), its geometry, value
   counts and validity checked against the caches; per crop ``xdetect.network_window(vv, vh, y0, x0, 800)`` at
   the core corner, written with ``xdetect.write_png`` under a temporary name, read back with
   ``cv2.imread(IMREAD_UNCHANGED)`` and compared with the array (a difference is a stop), then renamed; the
   label text from ``object_boxes`` (every object of the scene, so a box of a neighbour core's object that
   crosses the core is offered to the rule), ``crop_labels`` and ``yolo_label_text``. The 60 GiB check of A11
   runs before each file.
5. Under the crop store (xrun.crop_root(), cache/xview3_crops): val.txt, data.yaml and manifest.json, then the
   write-once crops record in the phase1 section (counts per split, the cap, the empties, the realised
   validation share, the SHA-256 of the three files and the inputs), then the console summary.

Layout of the store (names relative to it; <name> = <scene>_<rrr>_<ccc> with the 1-based cell, zero-padded):
images/train/<name>.png, images/val/<name>.png, labels/train/<name>.txt, labels/val/<name>.txt (one line per
box, "0 cx cy w h" normalised with six decimals; an empty file for a crop without a box), val.txt (one line
"./images/val/<name>.png" per validation crop, canonical order), data.yaml (train: images/train, val:
images/val, nc 1, names {0: object}; no "path" key, so the folders resolve against the file's own folder) and
manifest.json (sorted keys, no time field, so a recomputation gives the same bytes).

Write once: a second run refuses (exit 2). A run interrupted before its record (a disk pause, a crash) leaves
files that the next run keeps when they equal the recomputation; a planned file that differs is a stop and a
file the plan does not name refuses. The store is replaced only as a whole, with --supersede --reason TEXT
--fix REF after a logged implementation fix (a new gate report): the old store goes to the Trash with a
supersede record (file cache/xview3_crops, the old manifest SHA-256), the store is rebuilt and the crops
record is re-run (the old one moves to "reruns").

Exit codes: 0 done; 2 refused, nothing written; 3 a disk pause (record kind disk_pause) or an internal error
(record kind internal_error); 4 a stop held for the author (record kind stop). Every run writes its record
before its summary. Records carry scene IDs, project-relative names, counts and numbers only.

The tool never runs on its own; the author runs it on the real D only after the gate report of the synthetic
tests is fresh. tests/test_x_crops_script.py runs it on synthetic scenes behind a synthetic gate.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import x_download  # noqa: E402
import x_draw  # noqa: E402
import x_g0x  # noqa: E402
import x_holds  # noqa: E402
import x_phase1  # noqa: E402
from sarscreen import rule_v3, xdetect, xlabels, xp1cache, xphase1, xroot, xrun, xview3  # noqa: E402

TOOL = "scripts/x_crops.py"
STEP = "crops"
RECORD_KEY = "crops"  # phase1.crops in the validation G0-X log
D_SPLIT = rule_v3.D_SPLIT
STORE_REL = xrun.CROP_ROOT_REL  # cache/xview3_crops
CROP_PX = rule_v3.CELL_PX  # 800: the core of a unit (rule_v3.DET_IMGSZ is the same 800)
CROP_SEED = rule_v3.CROP_SEED  # 0
CROP_CAP = rule_v3.CROP_CAP  # 1,500 (read at call time, so a test may lower it)
PROVENANCE_KIND = "crop_store"  # A7: the crops record holds the SHA-256 of xrun.CROP_PRODUCERS
CROP_VAL_SHARE = rule_v3.CROP_VAL_SHARE  # 0.10
CLASS_NAMES: Tuple[str, ...] = ("object",)  # s7.1 "one class" for every object (vessels and non-vessels)
SPLITS: Tuple[str, ...] = ("train", "val")
INPUT_KINDS: Tuple[str, ...] = ("geometry", "validity", "labels")  # the verified R1 caches read here
MANIFEST_NAME, DATA_YAML_NAME, VAL_LIST_NAME = "manifest.json", "data.yaml", "val.txt"
META_NAMES: Tuple[str, ...] = (VAL_LIST_NAME, DATA_YAML_NAME, MANIFEST_NAME)  # written in this order
MANIFEST_FORMAT = "x_crops manifest 1"
R1_CACHE_PREFIXES = (xrun.CACHE_ROOT_REL + "/", xrun.QUICKLOOK_ROOT_REL + "/")
VAL_ROUNDING = "floor(val_share * n + 1/2) validation crops per scene, (n + 5) // 10 at 0.10 (answer B1)"
LABEL_SETS = {
    "n_objects": 'labels.counts["object"]: HIGH or MEDIUM rows, vessels and non-vessels, label errors excluded',
    "n_any": 'labels.counts["any"]: rows of any confidence, label errors excluded (the empty-core test)',
    "boxes": 'xdetect.object_boxes: labels.sets["object"] of the whole scene; LOW rows are not boxed',
}
EXIT_OK, EXIT_REFUSED, EXIT_PAUSE, EXIT_STOP = xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP
KiB, MiB = 1 << 10, 1 << 20
# A11 planned writes (upper bounds, bytes): a PNG of an 800 x 800 x 3 uint8 core (raw rows with their filter
# byte, plus a generous allowance for the zlib and PNG overhead) and the three metadata files; a label file is
# planned with its exact length (its text is computed before the start guard)
PNG_PLANNED = CROP_PX * (CROP_PX * 3 + 1) + 64 * KiB
META_PLANNED_BASE = MiB
META_PLANNED_PER_CROP = KiB
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")  # a scene ID is a plain name (as scripts/x_cachelist.py)


# ------------------------------------------------------------------ pure helpers (stage C reads these names)


def core_tuples(k: int, validity, labels) -> List[Tuple[int, int, int, int, int]]:
    """(k, r, c, n_objects, n_any) of every unit of one scene (``validity.unit_mask``) in row-major order with
    1-based cells: n_objects = ``labels.counts["object"][r - 1, c - 1]``, n_any = ``labels.counts["any"]`` at the
    same cell. ValueError if the counts are not on the cell grid, negative, n_objects > n_any, or non-zero
    outside the units (a label row outside a unit is a label error and in no set)."""
    um = np.asarray(validity.unit_mask, dtype=bool)
    obj = np.asarray(labels.counts["object"])
    anyc = np.asarray(labels.counts["any"])
    if um.ndim != 2 or obj.shape != um.shape or anyc.shape != um.shape:
        raise ValueError(f"label counts {obj.shape}, {anyc.shape} are not on the unit grid {um.shape}")
    if (obj < 0).any() or (anyc < obj).any():
        raise ValueError("label counts with n_objects < 0 or n_objects > n_any")
    if anyc[~um].any():
        raise ValueError("label rows counted outside the units of the scene")
    rr, cc = np.nonzero(um)
    return [(int(k), int(r) + 1, int(c) + 1, int(obj[r, c]), int(anyc[r, c])) for r, c in zip(rr, cc)]


def crop_name(scene_id: str, r: int, c: int) -> str:
    """<scene>_<rrr>_<ccc>: the 1-based cell of the core, zero-padded to three digits."""
    if not isinstance(scene_id, str) or not _ID_RE.match(scene_id):
        raise ValueError(f"unsafe scene ID {scene_id!r}")
    if not (1 <= int(r) <= 999 and 1 <= int(c) <= 999):
        raise ValueError(f"cell ({r}, {c}) outside 1..999")
    return f"{scene_id}_{int(r):03d}_{int(c):03d}"


def image_rel(split: str, name: str) -> str:
    """images/<split>/<name>.png (relative to the store)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return f"images/{split}/{name}.png"


def label_rel(split: str, name: str) -> str:
    """labels/<split>/<name>.txt (relative to the store; Ultralytics maps images/ to labels/)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return f"labels/{split}/{name}.txt"


def core_origin(r: int, c: int) -> Tuple[int, int]:
    """(y0, x0) of the core of the 1-based cell (r, c): xdetect.window_origin with margin 0."""
    return xdetect.window_origin(r, c, margin=0, unit=CROP_PX)


def crop_label_rows(labels, r: int, c: int) -> np.ndarray:
    """``crop_labels(object_boxes(labels), y0, x0, 800)`` of the core (r, c): every object of the scene is
    offered, the rule's 50% and 2 px conditions decide."""
    y0, x0 = core_origin(r, c)
    return xdetect.crop_labels(xdetect.object_boxes(labels), y0, x0, CROP_PX)


def crop_label_text(labels, r: int, c: int) -> Tuple[str, int]:
    """(label file text, number of boxes) of the core (r, c)."""
    rows = crop_label_rows(labels, r, c)
    return xdetect.yolo_label_text(rows), int(len(rows))


def plan(tuples: Sequence[Tuple[int, int, int, int, int]]) -> "xdetect.CropPlan":
    """``xdetect.plan_crops`` with the module's seed, cap and validation share (read at call time)."""
    return xdetect.plan_crops(tuples, seed=CROP_SEED, cap=CROP_CAP, val_share=CROP_VAL_SHARE)


def data_yaml_text() -> str:
    """data.yaml of the store: relative folders (no "path" key: Ultralytics resolves them against the folder of
    the file) and the one class."""
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
    return ("# detector crop store of rule version 4.0, section 7.1 (scripts/x_crops.py); folders relative to this\n"
            "# file's folder\n"
            f"train: images/train\nval: images/val\nnc: {len(CLASS_NAMES)}\nnames:\n{names}")


def val_list_text(val_names: Sequence[str]) -> str:
    """val.txt: one "./images/val/<name>.png" line per validation crop (the local form Ultralytics resolves
    against the folder of the list)."""
    return "".join(f"./{image_rel('val', n)}\n" for n in val_names)


def manifest_bytes(manifest: Mapping[str, object]) -> bytes:
    """The deterministic bytes of manifest.json (sorted keys, ASCII, one trailing newline); every key and string
    passes the record check of rail 8 (no link, no absolute path)."""
    plain = xrun.jsonable(manifest)
    xrun.check_record(dict(plain, kind="crops"))
    return (json.dumps(plain, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def store_names(manifest: Mapping[str, object]) -> List[str]:
    """Every file of the store a manifest names (relative to the store), the manifest itself included."""
    out = [e[k] for e in manifest["crops"] for k in ("image", "label")]
    return out + list(manifest["files"]) + [MANIFEST_NAME]


# ------------------------------------------------------------------ the run


def _preflight(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> "x_phase1.Ctx":
    """The freeze, the draw tool's view of it, the pins with the run environment (A12) and the read gate, in
    this order, before any read of D (as x_phase1)."""
    freeze = xroot.verify_freeze(project)
    rule_check = x_draw.verify_freeze(project)
    env = xrun.run_environment()
    if env_out is not None:
        env_out["environment"] = env
    gate = xroot.open_gate(xroot.data_root(args.root))
    return x_phase1.Ctx(args=args, project=Path(project), log=log, gate=gate,
                        gate_sha=x_phase1._gate_sha(gate, project), freeze=freeze, rule_check=rule_check,
                        pins=env["pins"], env=env)


def _supersede_of(args) -> Optional[xrun.Rerun]:
    if not args.supersede:
        if args.reason is not None or args.fix is not None:
            raise xrun.RunRefused("--reason and --fix go with --supersede")
        return None
    if not args.reason or not args.fix:
        raise xrun.RunRefused("--supersede needs --reason TEXT and --fix REF (the logged implementation fix)")
    try:
        return xrun.Rerun(args.reason, args.fix)
    except ValueError as e:
        raise xrun.RunRefused(str(e)) from None


def _write_once_state(ctx, rerun: Optional[xrun.Rerun]) -> Optional[dict]:
    """The earlier crops record, if a supersede may replace it; refusals for a second run and a supersede
    without a record or without a new gate report (nothing written)."""
    old = ctx.log.get(RECORD_KEY)
    if old is None:
        if rerun is not None:
            raise xrun.WriteOnceRefused("phase1.crops: nothing to supersede (no crops record)")
        return None
    if rerun is None:
        raise xrun.WriteOnceRefused("phase1.crops is written once; the crop store is replaced only as a whole with "
                                    "--supersede --reason TEXT --fix REF after a logged implementation fix")
    if old.get("gate_report_sha256") == ctx.gate_sha:
        raise xrun.WriteOnceRefused("phase1.crops: the gate report is unchanged since the crops record, so no logged "
                                    "implementation fix has run")
    return dict(old)


def _require_r1(ctx) -> dict:
    """Refusals unless the R1 records the crop store rests on exist, are current and were verified."""
    log, d = ctx.log, ctx.d
    missing = [s for s in d if log.get("pass_a", s) is None]
    if missing:
        raise xrun.RunRefused(f"x_crops needs the pass-A record of every D scene; missing: {missing}")
    c2x = log.get("c2x")
    if not isinstance(c2x, Mapping):
        raise xrun.RunRefused("x_crops needs the c2x record: run x_phase1.py c2x first")
    if list(c2x.get("d_order") or []) != d:
        x_phase1._stop("the c2x record names another D: stop and ask the author", "c2x_d_order")
    stale = x_phase1._stale_inputs(ctx, c2x)
    if stale:
        raise xrun.RunRefused(f"the c2x record was computed from caches that changed since "
                              f"({x_phase1._names_text(stale)}): re-run c2x first (A6)")
    missing = [s for s in d if log.get("pass_b", s) is None]
    if missing:
        raise xrun.RunRefused(f"x_crops needs the pass-B record of every D scene; missing: {missing}")
    stale_b = [s for s in d if x_phase1._stale_inputs(ctx, log.get("pass_b", s))]
    if stale_b:
        raise xrun.RunRefused(f"the pass-B record of {stale_b} was computed from caches that changed since: "
                              f"recompute them first (A6)")
    sec = log.read()
    ev = sec.get("events") or []
    ver = [i for i, e in enumerate(ev) if isinstance(e, Mapping) and e.get("kind") == "verification"
           and e.get("stage") == "p1"]
    if not ver:
        raise xrun.RunRefused("no verify --stage p1 record: run x_phase1.py verify --stage p1 first")
    last = ver[-1]
    if ev[last].get("ok") is not True:
        raise xrun.RunRefused(f"the last verify --stage p1 record (event {last}) did not pass")
    later = [i for i, e in enumerate(ev[last + 1:], last + 1) if isinstance(e, Mapping) and e.get("kind") == "supersede"
             and str(e.get("file") or "").startswith(R1_CACHE_PREFIXES)]
    if later:
        raise xrun.RunRefused(f"an R1 cache was replaced after the last verify --stage p1 record (event {later[0]}): "
                              f"run x_phase1.py verify --stage p1 again")
    current = xrun.module_hashes(xrun.PRODUCERS)
    reasons = xrun.stale_reasons_of(sec) or None
    refused: List[str] = []
    accepted: Dict[str, List[str]] = {}
    for s in d:
        recs = x_phase1._scene_records(ctx, s)
        for kind in INPUT_KINDS:
            name = xphase1.scene_cache_name(s, kind)
            prov = (recs.get(kind) or {}).get("provenance") if isinstance(recs.get(kind), Mapping) else None
            mods = prov.get("modules") if isinstance(prov, Mapping) else None
            if not isinstance(mods, Mapping) or not mods:
                raise xrun.RunRefused(f"{name}: no cache record with its provenance")
            sc = xphase1.stale_check(mods, current, reasons, kind=kind)
            if sc["refused"]:
                refused.append(name)
            if sc["accepted"]:
                accepted[name] = list(sc["accepted"])
    if refused:
        raise xrun.RunRefused(f"producing modules of {len(refused)} cache(s) changed without a logged reason "
                              f"({x_phase1._names_text(refused)}): log a stale reason or recompute (A7)")
    return {"verification": {"event_index": last, "utc": ev[last].get("utc")}, "stale_accepted": accepted}


def _scene_inputs(ctx) -> List[dict]:
    """Per D scene (D order): the verified geometry, validity and labels caches and the core tuples."""
    out = []
    for k, sid in enumerate(ctx.d):
        caches = x_phase1.load_scene_caches(ctx, sid, INPUT_KINDS, x_phase1._scene_records(ctx, sid))
        geom = xphase1.geometry_from_cache(*caches["geometry"])
        if geom.scene_id != sid or geom.unit != CROP_PX:
            x_phase1._stop(f"{sid}: the geometry cache names scene {geom.scene_id} with unit {geom.unit}: stop and ask "
                           f"the author", "geometry_cache", sid)
        validity = xphase1.validity_from_cache(caches["validity"][0])
        labels = xphase1.labels_from_cache(*caches["labels"])
        out.append({"scene": sid, "k": k, "geom": geom, "validity": validity, "labels": labels,
                    "value_counts": caches["validity"][1].get("value_counts"),
                    "tuples": core_tuples(k, validity, labels)})
    return out


def _entries(scenes: Sequence[dict], cplan: "xdetect.CropPlan") -> List[dict]:
    """The crops in canonical order (D order, then row-major), each with its names and label text."""
    info = {t[:3]: t for s in scenes for t in s["tuples"]}
    split_of = {tuple(t): "train" for t in cplan.train}
    for t in cplan.val:
        if tuple(t) in split_of:
            raise ValueError(f"crop {t} in both splits")
        split_of[tuple(t)] = "val"
    out = []
    for key in sorted(split_of):
        k, r, c = key
        _, _, _, n_obj, n_any = info[key]
        if n_obj == 0 and n_any != 0:
            raise ValueError(f"crop {key} is a LOW-only core")
        s = scenes[k]
        name = crop_name(s["scene"], r, c)
        split = split_of[key]
        text, n_boxes = crop_label_text(s["labels"], r, c)
        out.append({"name": name, "scene": s["scene"], "d_index": k, "unit": [r, c], "origin": list(core_origin(r, c)),
                    "split": split, "kind": "object" if n_obj >= 1 else "empty", "n_objects": n_obj, "n_any": n_any,
                    "n_boxes": n_boxes, "image": image_rel(split, name), "label": label_rel(split, name),
                    "_text": text})
    return out


def _store_files(store: Path) -> List[str]:
    """The files under the store (relative POSIX names, sorted); a link or a non-folder store refuses."""
    p = xrun.guard_path(store, "crop store")
    if not os.path.lexists(p):
        return []
    if os.path.islink(p) or not p.is_dir():
        raise xrun.RunRefused(f"{STORE_REL} exists and is not a folder")
    out = []
    for dirpath, dirnames, filenames in os.walk(p):
        rel = Path(dirpath).relative_to(p).as_posix()
        pre = "" if rel == "." else rel + "/"
        out += [pre + n + "/" for n in dirnames if os.path.islink(os.path.join(dirpath, n))]
        out += [pre + n for n in filenames]
    return sorted(out)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _png_equal(path: Path, img: np.ndarray) -> bool:
    back = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return back is not None and back.dtype == img.dtype and back.shape == img.shape and np.array_equal(back, img)


def _put_png(store: Path, rel: str, img: np.ndarray, *, step: str) -> Tuple[str, bool]:
    """Write one crop PNG once (temporary name, read back and compared, fsync, rename); an existing file is kept
    when it reads back as ``img`` (an interrupted run), else a stop. Returns (SHA-256, existed)."""
    final = xrun.guard_path(store.joinpath(*rel.split("/")), "crop image")
    if os.path.lexists(final):
        if os.path.islink(final) or not final.is_file() or not _png_equal(final, img):
            x_phase1._stop(f"{STORE_REL}/{rel}: the crop image of an interrupted run differs from the recomputation: "
                           f"stop and ask the author", "resume_mismatch", file=f"{STORE_REL}/{rel}")
        return xrun.sha256_file(final), True
    xrun.pre_write_check(store, PNG_PLANNED, step=f"{step} {rel}")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = xrun.guard_path(final.with_name(f".{final.stem}.{os.getpid()}.{secrets.token_hex(4)}.partial.png"),
                          "crop image")
    try:
        xdetect.write_png(tmp, img)
        if not _png_equal(tmp, img):
            x_phase1._stop(f"{STORE_REL}/{rel}: the PNG does not read back as the network input (s7.1 lossless): "
                           f"stop and ask the author", "png_round_trip", file=f"{STORE_REL}/{rel}")
        _fsync_file(tmp)
        sha = xrun.sha256_file(tmp)
        if os.path.lexists(final):
            raise xrun.WriteOnceRefused(f"{rel} appeared during the write; nothing replaced")
        os.replace(tmp, final)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return sha, False


def _put_bytes(store: Path, rel: str, data: bytes, *, step: str, what: str) -> Tuple[str, bool]:
    """Write one text file of the store once (xrun.atomic_write_bytes); an existing file is kept when its bytes
    are equal (an interrupted run), else a stop. Returns (SHA-256, existed)."""
    final = xrun.guard_path(store.joinpath(*rel.split("/")), what)
    sha = xrun.sha256_bytes(data)
    if os.path.lexists(final):
        if os.path.islink(final) or not final.is_file() or xrun.sha256_file(final) != sha:
            x_phase1._stop(f"{STORE_REL}/{rel}: the file of an interrupted run differs from the recomputation: stop and "
                           f"ask the author", "resume_mismatch", file=f"{STORE_REL}/{rel}")
        return sha, True
    xrun.pre_write_check(store, len(data), step=f"{step} {rel}")
    out = xrun.atomic_write_bytes(final, data, what=what)
    return out["sha256"], False


def _decode(ctx, s: dict):
    """The scene through the pass-A path, checked against its verified caches (geometry, value counts,
    validity): a difference is a stop."""
    sid = s["scene"]
    files, infos = x_phase1._locate(ctx, sid)
    geom = xview3.scene_geometry(infos["vv"], sid, D_SPLIT)
    if geom != s["geom"]:
        x_phase1._stop(f"{sid}: the raster geometry differs from the geometry cache: stop and ask the author",
                       "geometry_changed", sid)
    dec = xview3.decode_scene(files, infos, gate=ctx.gate, **xp1cache.DECODE_KWARGS)
    if dec.vh is None:
        x_phase1._stop(f"{sid}: no VH plane, but C1 is not in force: stop and ask the author", "vh_missing", sid)
    now = json.loads(json.dumps(xrun.jsonable(dec.value_counts), sort_keys=True, allow_nan=False))
    if now != s["value_counts"]:
        x_phase1._stop(f"{sid}: the decode value counts differ from the validity cache: stop and ask the author (A5)",
                       "decode_changed", sid)
    val = xp1cache.scene_validity(dec, geom)
    cached = s["validity"]
    if not (np.array_equal(val.valid_count, cached.valid_count) and np.array_equal(val.N, cached.N)
            and np.array_equal(val.unit_mask, cached.unit_mask)):
        x_phase1._stop(f"{sid}: the validity of the decode differs from the validity cache: stop and ask the author "
                       f"(A5)", "validity_changed", sid)
    return dec


def _supersede_store(ctx, store: Path, old: Mapping[str, object], rerun: xrun.Rerun) -> dict:
    """The whole store to the Trash (never deleted) and its supersede record; the store is moved back if the
    record cannot be written."""
    p = xrun.guard_path(store, "crop store")
    moved_to = None
    if os.path.lexists(p):
        moved_to = xrun.move_to_trash(p, label=Path(STORE_REL).name)
    rec = xrun.make_record("supersede", file=STORE_REL, scene=None, form="folder",
                           old_sha256=old.get("manifest_sha256"), moved_to=moved_to, reason=rerun.reason,
                           fix=rerun.fix)
    try:
        return ctx.log.append_event(rec)
    except BaseException:
        if moved_to is not None and not os.path.lexists(p):
            back = xrun.guard_path(xrun.trash_dir(None), "Trash") / moved_to.split("/", 1)[1]
            with contextlib.suppress(OSError):
                os.rename(back, p)
        raise


def _scene_summary(s: dict, entries: Sequence[dict]) -> dict:
    t = s["tuples"]
    mine = [e for e in entries if e["d_index"] == s["k"]]
    return {"scene": s["scene"], "d_index": s["k"], "n_units": len(t),
            "n_object_cores": sum(1 for x in t if x[3] >= 1), "n_empty_cores": sum(1 for x in t if x[4] == 0),
            "n_low_only_cores": sum(1 for x in t if x[3] == 0 and x[4] > 0), "n_crops": len(mine),
            "n_train": sum(1 for e in mine if e["split"] == "train"),
            "n_val": sum(1 for e in mine if e["split"] == "val"),
            "n_object_crops": sum(1 for e in mine if e["kind"] == "object"),
            "n_empty_crops": sum(1 for e in mine if e["kind"] == "empty"),
            "n_boxes": sum(e["n_boxes"] for e in mine)}


def _split_counts(entries: Sequence[dict]) -> dict:
    out = {}
    for split in SPLITS + ("all",):
        mine = [e for e in entries if split == "all" or e["split"] == split]
        out[split] = {"n_crops": len(mine), "n_object_crops": sum(1 for e in mine if e["kind"] == "object"),
                      "n_empty_crops": sum(1 for e in mine if e["kind"] == "empty"),
                      "n_boxes": sum(e["n_boxes"] for e in mine)}
    return out


def run_crops(ctx) -> Tuple[int, str]:
    args, log = ctx.args, ctx.log
    rerun = _supersede_of(args)
    x_phase1._require_no_hold(ctx)
    old = _write_once_state(ctx, rerun)
    x_phase1._d_state(ctx)
    x_phase1._require_check(ctx)
    r1 = _require_r1(ctx)
    # 1. the core tuples from the verified caches, 2. the plan
    scenes = _scene_inputs(ctx)
    tuples = [t for s in scenes for t in s["tuples"]]
    cplan = plan(tuples)
    entries = _entries(scenes, cplan)
    names = [e["image"] for e in entries] + [e["label"] for e in entries]
    store = xrun.crop_root(None)
    # the store: a supersede moves it as a whole; otherwise a file the plan does not name refuses
    present = [] if rerun is not None else _store_files(store)
    foreign = sorted(set(present) - set(names) - set(META_NAMES))
    if foreign:
        raise xrun.RunRefused(f"{STORE_REL} holds {len(foreign)} file(s) the crop plan does not name "
                              f"({x_phase1._names_text(foreign)}): move them away first")
    have = set(present)
    planned = sum(PNG_PLANNED for e in entries if e["image"] not in have)
    planned += sum(len(e["_text"]) for e in entries if e["label"] not in have)
    planned += META_PLANNED_BASE + META_PLANNED_PER_CROP * len(entries)
    disk = xrun.start_guard(store, planned, step=STEP)
    if rerun is not None:
        _supersede_store(ctx, store, old, rerun)
    # 3 and 4. per scene in D order: decode, then the crops of the scene
    written = existed = 0
    decode_seconds = 0.0
    n_pre = 0
    for s in scenes:
        mine = [e for e in entries if e["d_index"] == s["k"]]
        if not mine:
            continue
        t0 = time.perf_counter()
        dec = _decode(ctx, s)
        decode_seconds += time.perf_counter() - t0
        for e in mine:
            y0, x0 = e["origin"]
            img = xdetect.network_window(dec.vv, dec.vh, y0, x0, CROP_PX)
            e["image_sha256"], was = _put_png(store, e["image"], img, step=STEP)
            existed, written, n_pre = existed + was, written + (not was), n_pre + (not was)
            e["label_sha256"], was = _put_bytes(store, e["label"], e["_text"].encode("ascii"), step=STEP,
                                                what="crop label")
            existed, written, n_pre = existed + was, written + (not was), n_pre + (not was)
        del dec
    # 5. val.txt, data.yaml, manifest.json, then the record
    val_names = [e["name"] for e in entries if e["split"] == "val"]
    meta: Dict[str, str] = {}
    for rel, data in ((VAL_LIST_NAME, val_list_text(val_names).encode("ascii")),
                      (DATA_YAML_NAME, data_yaml_text().encode("ascii"))):
        meta[rel], was = _put_bytes(store, rel, data, step=STEP, what="crop store file")
        existed, written, n_pre = existed + was, written + (not was), n_pre + (not was)
    crops = [{k: v for k, v in e.items() if k != "_text"} for e in entries]
    per_scene = [_scene_summary(s, entries) for s in scenes]
    counts = {
        "n_units": len(tuples), "n_object_cores": cplan.n_object_cores,
        "n_empty_cores": sum(1 for t in tuples if t[4] == 0),
        "n_low_only_cores": sum(1 for t in tuples if t[3] == 0 and t[4] > 0), "capped": bool(cplan.capped),
        "n_object_crops": sum(1 for e in entries if e["kind"] == "object"),
        "n_empty_crops": sum(1 for e in entries if e["kind"] == "empty"),
        "n_crops": len(entries), "n_train": len(cplan.train), "n_val": len(cplan.val),
        "n_boxes": sum(e["n_boxes"] for e in entries),
        "n_scenes_without_crop": sum(1 for x in per_scene if x["n_crops"] == 0)}
    manifest = {"format": MANIFEST_FORMAT, "rule_version": xrun.RULE_VERSION, "tool": TOOL, "store": STORE_REL,
                "d_order": list(ctx.d), "crop_px": CROP_PX, "channels": list(rule_v3.NET_CHANNELS),
                "class_names": list(CLASS_NAMES), "seed": CROP_SEED, "cap": CROP_CAP, "val_share": CROP_VAL_SHARE,
                "val_rounding": VAL_ROUNDING, "label_sets": LABEL_SETS, **counts, "scenes": per_scene,
                "crops": crops, "files": dict(meta), "splits": _split_counts(entries)}
    msha, was = _put_bytes(store, MANIFEST_NAME, manifest_bytes(manifest), step=STEP, what="crop manifest")
    existed, written, n_pre = existed + was, written + (not was), n_pre + (not was)
    n = len(entries)
    rec = xrun.make_record(
        "crops", tool=TOOL, gate_report_sha256=ctx.gate_sha, d_order=list(ctx.d), store=STORE_REL,
        seed=CROP_SEED, cap=CROP_CAP, val_share=CROP_VAL_SHARE, val_rounding=VAL_ROUNDING, **counts,
        splits=_split_counts(entries), val_share_realised=round(len(val_names) / n, 6) if n else None,
        val_share_exact=f"{len(val_names)}/{n}", class_names=list(CLASS_NAMES), label_sets=LABEL_SETS,
        manifest_sha256=msha, data_yaml_sha256=meta[DATA_YAML_NAME], val_list_sha256=meta[VAL_LIST_NAME],
        files={"written": written, "existed": existed}, inputs=x_phase1._inputs(ctx, ctx.d, INPUT_KINDS),
        provenance=xrun.provenance(PROVENANCE_KIND, gate_report_sha256=ctx.gate_sha, files=xrun.CROP_PRODUCERS),
        verification=r1["verification"], stale_accepted=r1["stale_accepted"], superseded=rerun is not None,
        decode_seconds=round(decode_seconds, 3), disk={"start": x_phase1._guard_numbers(disk), "n_pre_write": n_pre},
        environment=ctx.env)
    log.write_once(RECORD_KEY, rec, rerun=rerun if old is not None else None)
    lines = [f"crop store {STORE_REL}: {n} crops, {counts['n_train']} training and {counts['n_val']} validation "
             f"(realised validation share {len(val_names)}/{n}); {counts['n_boxes']} boxes",
             f"object-bearing cores {counts['n_object_cores']} (cap {CROP_CAP} "
             f"{'applied' if counts['capped'] else 'not applied'}), {counts['n_object_crops']} in the set; empty "
             f"cores {counts['n_empty_cores']}, {counts['n_empty_crops']} in the set; LOW-only cores "
             f"{counts['n_low_only_cores']} excluded; {counts['n_scenes_without_crop']} D scene(s) without a crop",
             f"files written {written}, kept from an interrupted run {existed}"
             f"{'; the old store was superseded (Trash)' if rerun is not None else ''}",
             f"manifest SHA-256 {msha}; {disk['free_gib']} GiB free at the start"]
    return EXIT_OK, log.write_summary("x_crops", lines)


# ------------------------------------------------------------------ entry


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Detector crop store of D (rule version 4.0, section 7.1; code round R2a).")
    ap.add_argument("--root", type=x_phase1._path, default=None,
                    help="data root (the downloader's --dest); default xroot.data_root(None)")
    ap.add_argument("--supersede", action="store_true", help="replace the whole crop store (after a logged fix)")
    ap.add_argument("--reason", default=None, help="why the store is replaced")
    ap.add_argument("--fix", default=None, help="the logged implementation fix (for example a DEVIATIONS entry)")
    return ap


def _body(args, project: Path, log: xrun.Phase1Log, env_out: Optional[dict] = None) -> Tuple[int, str]:
    """The freeze first, then the gate, the hold check and the run; refusals and stops mapped as in x_phase1."""
    try:
        ctx = _preflight(args, project, log, env_out)
        return run_crops(ctx)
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
        x_phase1._refuse_public(args)
        log = xrun.Phase1Log()
    except (xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused, xroot.DataAccessRefused) as e:
        print(f"x_crops: refused: {xrun.scrub_text(str(e))}", file=sys.stderr)
        return EXIT_REFUSED
    env: dict = {}
    return xrun.guarded_run(STEP, lambda: _body(args, proj, log, env), log=log, extra=lambda: env)


if __name__ == "__main__":
    sys.exit(main())
