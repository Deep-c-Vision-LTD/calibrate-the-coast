"""scripts/x_phase2.py (code rounds R4b and R5 of xview3_dev/PHASE2_PLAN.md, section 3 P2-04 and P2-06) on a synthetic
phase 2.

The world: one folder ``proj`` that holds the stand-in frozen files, the draw, the gate report, the two G0-X logs and
every cache root (so xp2run.cache_project() is this folder), and a data root beside it. D is two validation scenes whose
sealed inputs and cfar_cells caches were built by the phase-1 builders and whose rasters were then removed; the other
files of the stage-all list are stand-ins, hashed in a passing verification record. The public order is five scenes: T
is the first three that pass G0-X (one on the footprint of a D scene, one without bathymetry.tif and so under C-X3, one
nested and in another UTM zone and region), the second position failed G0-X item 3 and was replaced, the last was never
streamed. The G0-X records are genuine (scripts/x_g0x.py wrote them). The manifest SHA-1 values are those of real
archives of the scene folders, so the real downloader can stream a scene again from a local server.

Every world is a copy of one of six snapshots built once: "g0x" (nothing of phase 2), "sets" (check and sets done),
"done" (pass-t, d-cells and the three learned steps scls-t, detect-t and sdet-t done), "sealed" (verify and seal-t
done, the producing modules read from a copy of the code that a test may change), "stopped" (then the public labels
run of the real x_g0x.py with a synthetic bug: its record holds an item 13 stop) and "second" (from "sealed": the
labels run without a fault, a fix, and generation 1 made by rerun, verified and sealed, with the labels run again). The
clock from "sealed" on is moved by hours (``at``), so that every "later than" is decided. The networks of the learned
steps are stand-ins, functions of the pixels (``Networks``); tests/test_x_phase2_infer.py tests these steps. CPU only,
no torch, no skips, loopback only.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import numpy as np
import pytest

import _xsynth as xs
import conftest
import test_x_g0x_binding as gb
import test_x_phase1_script as p1
import test_x_tooling as tool
import test_xguard as tg
import x_cachelist
import x_download
import x_draw
import x_g0x
import x_holds
import x_phase1
import x_phase2
import x_tcachelist as tcl
from test_x_tooling import server  # noqa: F401  (the fixture: an HTTP server on the loopback address)
from sarscreen import (geo, geotiff, rule_v3, xcfar, xg0x, xguard, xmask, xnet, xp1cache, xp2cache, xp2infer, xp2run,
                       xphase1, xphase2, xroot, xrun, xview3)

PROJECT = Path(__file__).resolve().parents[1]
GiB = 1 << 30
H, W = 1000, 1300
LAND = 200
D_IDS = [f"{0xa1 + i:016x}v" for i in range(2)]
P_IDS = [f"{0xf1 + i:016x}p" for i in range(5)]
N_T, T_MIN = 3, 2
LIST_COUNTS = {"validation": len(D_IDS), "public": len(P_IDS)}
DRAW_PARAMS = {"d_size": len(D_IDS), "t_size": N_T, "timing_size": 1, "expected_counts": None}
ACCEPTED = "2026-12-10T10:00:00Z"  # every receipt
GATE_1 = "<testsuites><!-- synthetic gate report 1 --></testsuites>\n"
#: positions of the public order
POS_SHARED, POS_FAILED, POS_CX3, POS_FAR, POS_OPEN = range(5)
#: easting offset, northing and EPSG code of D 0, D 1 and the streamed public positions (Adriatic, the last Iceland)
SITE = {("v", 0): (0.0, xs.Y0, xs.EPSG), ("v", 1): (60000.0, xs.Y0, xs.EPSG), ("p", POS_SHARED): (0.0, xs.Y0, xs.EPSG),
        ("p", POS_FAILED): (90000.0, xs.Y0, xs.EPSG), ("p", POS_CX3): (120000.0, xs.Y0, xs.EPSG),
        ("p", POS_FAR): (0.0, 7210000.0, 32628)}
FINE = xp2cache.D_CELL_KINDS
SEALED = (*xp2cache.D_CELL_INPUT_KINDS, "cfar_cells")
GATE, ENV = "gate_report_sha256", "environment"
NOW = datetime.now(timezone.utc).replace(microsecond=0)  # the snapshots up to "done" are made within its first minute
#: every producing module of the phase-1 caches of D, and those of the T caches
D_PRODUCERS = {m: [n for n in x_phase2.D_PRODUCER_LISTS if m in getattr(xrun, n)] for m in sorted(
    {m for n in x_phase2.D_PRODUCER_LISTS for m in getattr(xrun, n)})}
XG0X, XLABELS = xphase2.LABEL_TOOL_FILES
XP2CACHE, DRIVER, XCFAR = "src/sarscreen/xp2cache.py", "scripts/x_phase2.py", "src/sarscreen/xcfar.py"
INFER = {"scls-t": "scls_t", "detect-t": "det_t", "sdet-t": "sdet_t"}  # the learned steps and their record groups
YOLO_VARIABLES = ("YOLO_OFFLINE", "YOLO_AUTOINSTALL", "YOLO_CONFIG_DIR", "MPLCONFIGDIR")


# ------------------------------------------------------------------ the synthetic world


def contours() -> List[np.ndarray]:
    rows = np.arange(0, H, 25, dtype=np.float64)
    return [np.column_stack([rows, np.full(rows.shape, float(W - LAND))])]  # (row, col) on the land boundary


def scene_archive(folder: Path, sid: str) -> bytes:
    """The archive of a scene folder as the downloader gets it: <sid>/<file>, with fixed times."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tar:
        for p in sorted(folder.iterdir()):
            ti = tarfile.TarInfo(f"{sid}/{p.name}")
            ti.size, ti.mode = p.stat().st_size, 0o644
            tar.addfile(ti, io.BytesIO(p.read_bytes()))
    return buf.getvalue()


@dataclass
class World:
    base: Path
    proj: Path  # the project folder, the log root and the folder of the cache roots
    root: Path
    order: List[str]  # the public order
    d: List[str]
    sha1: Dict[str, str]  # item 9: {"shoreline": ..., "label": ...}

    @property
    def t(self) -> List[str]:
        return [self.order[i] for i in (POS_SHARED, POS_CX3, POS_FAR)]

    @property
    def shoreline(self) -> Path:
        return self.root / "shoreline" / "public.tar.gz"

    @property
    def code(self) -> Path:
        return self.base / "code"

    def folder(self, sid: str) -> Path:
        return self.root / "public" / sid

    def path(self, name: str) -> Path:
        return self.proj.joinpath(*name.split("/"))

    def log_path(self, split: str) -> Path:
        return self.path(x_holds.G0X_LOG_REL[split])

    def log(self, split: str = "public") -> dict:
        p = self.log_path(split)
        return json.loads(p.read_text()) if p.is_file() else {}

    def put(self, data: dict, split: str = "public") -> None:
        """The G0-X log of a split set to ``data``."""
        self.log_path(split).write_text(json.dumps(data), encoding="utf-8")

    def phase2(self) -> dict:
        return self.log().get("phase2") or {}

    def events(self, kind: str) -> List[dict]:
        return [e for e in self.phase2().get("events") or [] if e["kind"] == kind]

    def edit(self, split: str, fn) -> None:
        """Apply ``fn`` to the parsed G0-X log of a split and write it back."""
        data = self.log(split)
        fn(data)
        self.put(data, split)

    def copy(self, dest: Path, *, share_scenes: bool = True) -> "World":
        """A copy of the world; the public scene folders (read only for most tests) are shared through a link."""
        scenes, top = (self.root / "public").resolve(), os.path.normpath(str(self.root))
        shutil.copytree(self.base, dest, symlinks=True,
                        ignore=lambda d, names: ["public"] if os.path.normpath(d) == top else [])
        if share_scenes:
            os.symlink(scenes, dest / "data" / "public", target_is_directory=True)
        else:
            shutil.copytree(scenes, dest / "data" / "public")
        return replace(self, base=dest, proj=dest / "proj", root=dest / "data")


class Networks:
    """Stand-ins for the trained networks: fixed functions of the pixels that check what the real ones check (the
    SHA-256 of the weight file, the size of a window, at most 16 of them) and log how they were loaded. An S-CLS logit
    is the mean of the core plus a number of its model; a detection is a box on a bright pixel (a target, the land), at
    most 300 a window, highest confidence first, between 0.0011 and 0.89 by pixel and position (so that a filter at c_F1
    in the driver shows). ``shift`` changes every output: another result of the same networks.
    ``runs`` holds one entry per batch: (model, size, batch, device, inputs, network guard active, MPS lock held).
    ``before``, if set, is called with ("<grid model or input size>", first input of the batch) before every batch."""

    OFFSET = {"800": 1.0, "400": 2.0, "half": 3.0}

    def __init__(self) -> None:
        self.made, self.runs, self.shift, self.before = [], [], 0.0, lambda what, x: None

    @staticmethod
    def _held() -> tuple:
        return xnet.guard_active(), Path(xnet.DEFAULT_MPS_LOCK).is_dir()

    def _load(self, path, sha256: str, device: str, size: int) -> None:
        if xrun.sha256_file(path) != sha256:
            raise xnet.WeightsMismatch(f"stand-in: {Path(path).name} has another SHA-256")
        self.made.append({"file": Path(path).name, "size": size, "device": device, "held": self._held(),
                          **{k: os.environ.get(k) for k in (*xp2run.MPS_LIMITS, *YOLO_VARIABLES)}})

    def weights(self, path, *, sha256, device):
        tag = Path(path).stem.removeprefix("x_scls_")
        self._load(path, sha256, device, 400 if tag == "400" else 800)
        return xnet.SclsWeights(model=tag, arch="stub", tag=tag, size=self.made[-1]["size"], meta={}, sha256=sha256)

    def logits(self, model, store, positions, *, size, batch, device):
        cores = store.batch(positions)
        self.runs.append((model, size, batch, device, len(cores), *self._held()))
        self.before(model, cores)
        return cores.mean(axis=(1, 2, 3)) / 100 + self.OFFSET[model] + self.shift

    def detector(self, path, *, sha256, input_size, device, runs_root):
        self._load(path, sha256, device, input_size)
        self.made[-1]["runs_root"] = Path(runs_root)

        def predict(images):
            assert 0 < len(images) <= xnet.PREDICT_BATCH
            if any(a.shape != (input_size, input_size, 3) or a.dtype != np.uint8 for a in images):
                raise ValueError(f"stand-in: a window is not a uint8 image of {input_size} px")
            self.runs.append((str(input_size), input_size, len(images), device, len(images), *self._held()))
            self.before(str(input_size), images)
            return [self._detections(a) for a in images]
        return SimpleNamespace(predict=predict)

    def _detections(self, image: np.ndarray):
        y, x = np.nonzero(image[..., 0] >= 220)
        conf = (0.0011 + (image[y, x, 1] + 7 * y + 13 * x) % 16 / 17 + self.shift).astype(np.float32)
        best = np.argsort(-conf, kind="stable")[:rule_v3.DET_MAX_DET]
        y, x, conf = y[best], x[best], conf[best]
        return xnet.Detections(boxes=np.stack([x - 9.5, y - 5.5, x + 10.5, y + 6.5], 1).astype(np.float32), conf=conf)


def power(battery: bool = False):
    """The runner behind the B9 conditions: mains power or the battery, Low Power Mode off."""
    def answer(cmd, **kw):
        assert list(cmd) in ([xnet.PMSET, "-g", "batt"], [xnet.PMSET, "-g"])
        source = f"Now drawing from '{'Battery' if battery else 'AC'} Power'\n"
        return SimpleNamespace(returncode=0, stderr="", stdout=source if cmd[-1] == "batt" else " lowpowermode  0\n")
    return answer


def networks(mp: pytest.MonkeyPatch) -> Networks:
    """New stand-in networks behind the learned steps, on the CPU and on mains power."""
    nets = Networks()
    mp.setattr(x_phase2, "DEVICE", "cpu")
    mp.setattr(x_phase2, "WEIGHTS_LOADER", nets.weights)
    mp.setattr(x_phase2, "DETECTOR_FACTORY", nets.detector)
    mp.setattr(x_phase2, "COND_RUN", power())
    mp.setattr(xnet, "scls_logits", nets.logits)
    return nets


REFUSE_REAL = xroot.refuse_real


def counts_as_real(mp: pytest.MonkeyPatch, root: Path) -> None:
    """The made-up data root counts as the real one for xroot.refuse_real (in memory only), so everything behind it,
    xrun.guard_path and the hashes and caches of xrun and xview3, refuses every path below it, as on the real run: only
    the gate admits one. On 20 Dec 2026 the first pass-t on real data was refused so, which no test had seen. A refusal
    is added and none taken away: the true folders are refused first, and the gate stays the synthetic one."""
    def refuse_real(path, what: str = "path") -> Path:
        p = REFUSE_REAL(path, what)
        if xroot._touches(path, root):
            raise xroot.DataAccessRefused(f"{what} lies under the data root that counts as the real one")
        return p
    for mod in (xroot, xview3):
        mp.setattr(mod, "refuse_real", refuse_real)


def point_defaults(mp: pytest.MonkeyPatch, w: World) -> None:
    """Every default root of the tools into the world's copy, the synthetic gate in place of the real one, the data root
    as the real one for every other rail, the sizes of the synthetic draw, the item 9 SHA-1 of the synthetic archive, a
    free-disk reading and the stand-in networks. The MPS lock lies in a folder of the world; the Ultralytics folders
    stay those of the session (conftest.py). What the learned steps write into os.environ is put back with ``mp``."""
    counts_as_real(mp, w.root)
    mp.setattr(xroot, "DEFAULT_DATA_ROOT", w.root)
    mp.setattr(x_holds, "DEFAULT_LOG_ROOT", w.proj)
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        mp.setattr(xrun, attr, w.path(rel))
    mp.setattr(xrun, "DEFAULT_ULTRALYTICS_CONFIG", conftest.SESSION_ULTRALYTICS_CONFIG)
    mp.setattr(xrun, "DEFAULT_ULTRALYTICS_RUNS", conftest.SESSION_ULTRALYTICS_RUNS)
    for name in (*xp2run.MPS_LIMITS, *YOLO_VARIABLES):
        mp.setenv(name, os.environ.get(name, ""))
    (w.base / "locks").mkdir(exist_ok=True)
    mp.setattr(xnet, "DEFAULT_MPS_LOCK", str(w.base / "locks" / ".mps_lock"))
    networks(mp)
    mp.setattr(xrun, "DEFAULT_TRASH", w.base / "Trash")
    mp.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    mp.setattr(xp2run, "SYSTEM_RUN", conftest._synthetic_system(xp2run))  # the fixture of a module runs before it
    mp.setattr(x_download, "DRAW_PARAMS", dict(DRAW_PARAMS))
    mp.setattr(x_download, "T_MIN", T_MIN)
    mp.setattr(x_g0x, "D_SIZE", len(D_IDS))
    mp.setattr(x_g0x, "T_SIZE", N_T)
    mp.setattr(x_g0x, "T_MIN", T_MIN)
    mp.setattr(rule_v3, "LIST_COUNTS", dict(LIST_COUNTS))
    mp.setattr(xg0x, "expected_sha1", lambda kind, split: w.sha1[kind])
    mp.setattr(xroot, "open_gate", lambda r=None, *, purpose="read", report=None: xroot.synthetic_gate(
        xroot.data_root(r), purpose=purpose))
    mp.setattr(x_g0x, "_manifest", lambda: json.loads((w.proj / x_draw.MANIFEST_REL).read_text()))
    # the producing modules are read from the world's own copy of the code once it has one (own_code)
    mp.setattr(xrun, "_project", lambda project: Path(project) if project is not None else
               w.code if w.code.is_dir() else PROJECT)


def at(mp: pytest.MonkeyPatch, hours: float) -> str:
    """The clock of every tool set to ``hours`` after NOW; returns the time."""
    now = NOW + timedelta(hours=hours)
    mp.setattr(x_download, "_now", lambda: now)
    for mod, name in ((xguard, "utc_now"), (xrun, "_utc"), (x_g0x, "_utc")):
        mp.setattr(mod, name, lambda: x_download._utc(now))
    return x_download._utc(now)


def _project(proj: Path, sha1: Dict[str, str]) -> dict:
    """The stand-in frozen files, the manifest, the draw and the gate report; returns the manifest."""
    for name in sorted(set(x_draw.REQUIRED_LISTED) | set(x_draw.V3_REQUIRED_LISTED)):
        if name != x_draw.MANIFEST_REL:
            p1._write(proj / name, f"stand-in content of {name}\n")
    manifest = {"scenes": [{"split": "validation", "scene_id": s, "sha1": sha1[s]} for s in D_IDS]
                + [{"split": "public", "scene_id": s, "sha1": sha1[s]} for s in P_IDS], "name_from_url": False}
    p1._write(proj / x_draw.MANIFEST_REL, json.dumps(manifest))
    p1._freeze(proj)
    draw = {"tool": "scripts/x_draw.py",
            "rule_check": x_draw.verify_rule_hashes(proj, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED),
            "manifest_sha256": p1._sha256(proj / x_draw.MANIFEST_REL), **x_draw.draw(manifest, **DRAW_PARAMS)}
    p1._freeze(proj, p1._sha256(p1._write(proj / x_draw.DRAW_RECORD_REL, json.dumps(draw))))
    p1._write(proj / x_phase2.GATE_REPORT_REL, GATE_1)
    return manifest


def _sealed_builders(files, infos, geom, gate) -> dict:
    """The five phase-1 caches that phase 2 reads of a D scene, by the phase-1 builders from its rasters."""
    dec = xview3.decode_scene(files, infos, gate=gate, **xp1cache.DECODE_KWARGS)
    val = xp1cache.scene_validity(dec, geom)
    masks, bmax = xp1cache.scene_masks(dec, val, geom), xp1cache.scene_bmax(dec, geom)
    landmask = xp1cache.landmask_cache(geom, masks, c1=False)
    landmask[0]["L_V2"] = landmask[0]["L_V3"] = ~masks["V1"].L  # no scene this small tells the three apart by itself
    return {"geometry": xp1cache.geometry_cache(geom), "validity": xp1cache.validity_cache(geom, val, dec.value_counts),
            "landmask": landmask,
            "bmax": xp1cache.bmax_cache(geom, bmax, strip_rows=1600, halo=32, workers=10),
            "cfar_cells": xp1cache.cfar_cells_cache(geom, xcfar.cfar_cells(bmax, masks["V1"].L, val.N, geom),
                                                    variant="V1")}


def _phase1(w: World, gate) -> None:
    """The phase1 section and the files of the stage-all list as phase 1 left them: genuine caches for what phase 2
    reads, any bytes for the rest, the passing verification with its cache_hashes block; then every listed file made
    read-only and the read_only record with the hashes of every producing module."""
    args = {"d_order": w.d, "d2": w.d[10:], "official_unavailable": [], "c10": False, "c11": False,
            "g2_failed": False, "backbone": x_cachelist.CLS_CHECKPOINT}
    built, sets = {}, {"D": w.d, "D1": w.d[:10], "D2": w.d[10:]}
    for sid in w.d:
        files = xview3.locate_scene(w.root, "validation", sid, gate=gate)
        infos = xview3.read_headers(files, gate=gate)
        for k, c in _sealed_builders(files, infos, xview3.scene_geometry(infos["vv"], sid, "validation"), gate).items():
            built[xphase1.scene_cache_name(sid, k)] = c
    sec = {"pass_a": {}, "pass_b": {}, "g2": {"kind": "g2", "passed": True}, "c11": {"kind": "c11", "in_force": False},
           "c1": {"kind": "c1", "consequence": "none", "passed": True}, "c2x": {"kind": "c2x", "variant": "V1"},
           "d_sets": {"kind": "d_sets", **sets}}
    files, folders, records = {}, {}, {}
    entries = x_cachelist.list_entries(args)
    for rel, data in tool._VC_CROPS:
        p1._write(w.proj / "cache" / "xview3_crops" / rel, data)
    for e in entries:
        if e.form == "file":
            if e.path in built:
                arrays, meta = built[e.path]
                xrun.write_cache_npz(w.path(e.path), arrays, meta, record_name=e.path,
                                     provenance=xrun.provenance(e.kind, gate_report_sha256="a" * 64))
            else:
                p1._write(w.path(e.path), f"stand-in {e.path}".encode())
            files[e.path] = p1._sha256(w.path(e.path))
            if e.path.startswith("cache/xview3/"):
                group = "pass_b" if e.kind in xp1cache.PASS_B_KINDS else "pass_a"
                rec = sec[group].setdefault(e.scene, {"kind": f"{group}_scene", "official_status": "ok", "caches": {}})
                rec["caches"][e.kind] = {"file": e.path, "sha256": files[e.path],
                                         "provenance": xrun.provenance(e.kind, gate_report_sha256="a" * 64)}
        elif e.form == "log_key":
            sec.setdefault(e.key.split(".", 1)[1], {"kind": e.kind})
    for key, path, kind in xphase1.LEARNING_PROVENANCE:  # the learning records name the code that made their files
        node = sec.setdefault(key, {"kind": key})
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = xrun.provenance(kind, gate_report_sha256="a" * 64, files=xrun.LEARNING_PRODUCERS[kind])
    for e in entries:
        if e.form == "folder":
            folders[e.path] = tool._vc_folder_digest(w.path(e.path))
        elif e.form == "log_key":
            records[e.key] = tool._vc_record_sha(sec[e.key.split(".", 1)[1]])
    sec["events"] = [{"kind": "verification", "utc": "2026-12-10T11:30:00Z", "rule_version": "4.0", "stage": "all",
                      "ok": True, "n_files": len(files), "n_files_ok": len(files), "n_problems": 0, "problems": [],
                      "parts": {"p1": {"ok": True, "chosen": "V1"},
                                "learning": {"ok": True, "rounds": ["R2a", "R2b"]}},
                      "cache_hashes": {"list_id": x_cachelist.LIST_ID, "args": args, "files": files,
                                       "folders": folders, "records": records}},
                     {"kind": "read_only", "utc": "2026-12-10T11:45:00Z", "rule_version": "4.0",
                      "producer_hashes": xrun.module_hashes(D_PRODUCERS)}]
    w.edit("validation", lambda data: data.__setitem__("phase1", sec))
    for name in files:
        os.chmod(w.path(name), 0o444)


def build_world(base: Path, mp: pytest.MonkeyPatch) -> World:
    root, proj = base / "data", base / "proj"
    rows = {}  # the label rows of T: one vessel each
    d = x_draw.split_order(D_IDS)
    order = x_draw.split_order(P_IDS)
    sha1 = {s: hashlib.sha1(s.encode()).hexdigest() for s in D_IDS + P_IDS}
    for (letter, i), (dx, y0, epsg) in SITE.items():
        split, sid = ("validation", d[i]) if letter == "v" else ("public", order[i])
        bathy, vh = (letter, i) != ("p", POS_CX3), (letter, i) != ("p", POS_FAILED)
        planes = xs.make_planes(H, W, seed=10 * i + (letter == "p"), land_cols=LAND, wedge_cols=60)
        if (letter, i) == ("p", POS_FAR):  # its cell (1, 0) is no unit: not one valid pixel
            planes["vv"][800:, :800] = planes["vh"][800:, :800] = xs.NODATA
        sc = xs.write_scene(root, split, sid, land_cols=LAND, x0=xs.X0 + dx, y0=y0, epsg=epsg, with_bathy=bathy,
                            with_vh=vh, planes=planes)
        if letter == "p":
            rows[i] = xs.label_rows(sc, [500], [600])
            data = scene_archive(sc.folder, sid)
            sha1[sid] = hashlib.sha1(data).hexdigest()
            p1._write(base / "archives" / f"{sid}.tar.gz", data)
            if i == POS_FAR:  # the nested layout of the extraction
                tmp = sc.folder.with_name("tmp")
                sc.folder.rename(tmp)
                sc.folder.mkdir()
                tmp.rename(sc.folder / sid)
    w = World(base, proj, root, order, d, {})
    w.shoreline.parent.mkdir(parents=True)
    xs.write_shoreline_archive(w.shoreline, {s: contours() for s in order[:POS_OPEN]})
    w.sha1["shoreline"] = hashlib.sha1(w.shoreline.read_bytes()).hexdigest()
    csv = xs.write_label_csv(root / "public.csv", *[rows[i] for i in (POS_SHARED, POS_CX3, POS_FAR)])
    w.sha1["label"] = hashlib.sha1(csv.read_bytes()).hexdigest()
    manifest = _project(proj, sha1)
    (proj / "DEVIATIONS.md").write_text(gb.DEVIATIONS_TEXT, encoding="utf-8")
    with open(root / x_download.LOG_NAME, "w", encoding="utf-8") as f:
        for s, split in [(s, "validation") for s in d] + [(s, "public") for s in order[:POS_OPEN]]:
            f.write(json.dumps({"status": "accepted", "scene": s, "split": split, "sha1": sha1[s],
                                "started_utc": "2026-12-10T09:59:00Z", "accepted_utc": ACCEPTED}) + "\n")
    point_defaults(mp, w)
    gate = xroot.synthetic_gate(root)
    v_log, t_log = x_holds.default_log("validation"), x_holds.default_log("public")
    assert x_g0x.run_lists(manifest, log_path=v_log)[0] == x_g0x.EXIT_OK
    assert x_g0x.run_scenes(root, "validation", d, gate=gate, log_path=v_log, trash_dir=base / "Trash")[0] == 0
    for path, kind in ((w.shoreline, "shoreline"), (csv, "label")):
        assert x_g0x.run_hash(path, kind, "public", gate=xroot.synthetic_gate(root, purpose="hash"),
                              log_path=t_log)[0] == x_g0x.EXIT_OK
    assert x_g0x.run_scenes(root, "public", order[:POS_OPEN], gate=gate, log_path=t_log, trash_dir=base / "Trash",
                            shoreline=w.shoreline)[0] == x_g0x.EXIT_OK
    _phase1(w, gate)
    (root / "validation").rename(base / "removed_D")  # the rasters of D were removed after phase 1
    return w


def run(w: World, *argv: str) -> int:
    return x_phase2.main([str(a) for a in argv], project=w.proj)


def pass_t(w: World, *extra: str) -> int:
    return run(w, "pass-t", "--shoreline", w.shoreline, *extra)


VERIFY = ("verify", "--stage", tcl.SEAL_STAGE)


def own_code(w: World) -> None:
    """The producing modules copied beside the world: a "fix" of a test changes the copy."""
    for m in {*D_PRODUCERS, *xp2run.INFER_PRODUCERS}:
        p1._write(w.code / m, (PROJECT / m).read_bytes())


def labels(w: World, *extra: str) -> int:
    """The public labels run of the real x_g0x.py."""
    return x_g0x.main(["labels", "--split", "public", "--root", str(w.root), "--labels", str(w.root / "public.csv"),
                       *extra], project=w.proj)


def labels_with_a_bug(w: World, mp: pytest.MonkeyPatch, *items: int) -> int:
    """The same with a fault of the label tool that shows as a stopping result of each of the items: 13 (the default),
    12 (label_join) or 10."""
    names = {13: "item13_coordinates", 12: "item12_label_join", 10: "item10_label_values"}
    with mp.context() as m:
        for item in items or (13,):
            bad = xg0x.G0XResult(item, False, "stop", {"ok": False}, check="label_join" if item == 12 else "")
            m.setattr(xg0x, names[item], lambda *a, bad=bad, **k: bad)
        return labels(w)


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    base = tmp_path_factory.mktemp("x_phase2_world")
    with pytest.MonkeyPatch.context() as mp:
        g = build_world(base / "g0x", mp)
    out = {"g0x": g}
    for name, prev in (("sets", "g0x"), ("done", "sets"), ("sealed", "done"), ("stopped", "sealed"),
                       ("second", "sealed")):
        with pytest.MonkeyPatch.context() as mp:
            w = out[prev].copy(base / name)
            point_defaults(mp, w)
            if name == "sets":
                assert [run(w, "check"), run(w, "sets")] == [0, 0]
            elif name == "done":
                assert [pass_t(w), run(w, "d-cells"), *[run(w, cmd) for cmd in INFER]] == [0] * 5
            elif name == "sealed":
                own_code(w)
                for hours, argv in ((1, VERIFY), (2, ("seal-t",))):
                    at(mp, hours)
                    assert run(w, *argv) == 0
            elif name == "stopped":
                at(mp, 3)
                assert labels_with_a_bug(w, mp) == x_g0x.EXIT_STOP
            else:
                at(mp, 3)
                assert labels(w) == 0
                fix, approved = fixed(w, XP2CACHE), at(mp, 4)
                for hours, argv in ((5, rerun_argv(w, approved)), (6, VERIFY), (7, ("seal-t",))):
                    at(mp, hours)
                    assert run(w, *argv) == 0
                at(mp, 8)
                n = event_kinds(w).index("t_rerun")
                assert labels(w, "--rerun-after-fix", fix, "--trigger", f"t_rerun:{n}") == 0
        out[name] = w
    yield out
    write_bits_back(base)


def write_bits_back(top: Path) -> None:
    """The sealed folders can be removed again when the session ends."""
    for p in [top, *top.rglob("*")]:
        if p.is_dir() and not p.is_symlink():
            p.chmod(0o755)


def _fixture(name: str, share: bool = True):
    @pytest.fixture
    def world(worlds, tmp_path, monkeypatch):
        w = worlds[name].copy(tmp_path / name, share_scenes=share)
        point_defaults(monkeypatch, w)
        yield w
        write_bits_back(tmp_path)
    return world


gw, sw, dw = _fixture("g0x"), _fixture("sets"), _fixture("done")
sealed, stop13, second = _fixture("sealed"), _fixture("stopped"), _fixture("second")
#: with their own copies of the public scene folders
gw_own, dw_own = _fixture("g0x", False), _fixture("done", False)


# ------------------------------------------------------------------ helpers of the tests


def add_event(w: World, kind: str, split: str = "public", **fields) -> int:
    """Append one event to the phase2 (public) or phase1 (validation) section; returns its index."""
    sec, out = {"public": "phase2", "validation": "phase1"}[split], []

    def fn(data):
        ev = data.setdefault(sec, {"rule_version": "4.0"}).setdefault("events", [])
        ev.append({"kind": kind, "utc": xguard.utc_now(), "rule_version": "4.0", **fields})
        out.append(len(ev) - 1)

    w.edit(split, fn)
    return out[0]


def add_line(w: World, name: str, **fields) -> None:
    with open(w.root / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(fields) + "\n")


def add_gate(w: World, n: int = 2) -> str:
    """A new gate report (a logged fix ran the synthetic tests again); returns its SHA-256."""
    return p1._sha256(p1._write(w.proj / x_phase2.GATE_REPORT_REL, GATE_1.replace("1 -->", f"{n} -->")))


def tree(*tops: Path) -> dict:
    """{path: (mode, SHA-256)} of every file and folder under the folders."""
    out = {}
    for top in tops:
        for p in sorted(Path(top).rglob("*")) if Path(top).exists() else []:
            out[str(p)] = (p.stat().st_mode, p1._sha256(p) if p.is_file() else None)
    return out


def refused(w: World, capsys, text: str, *argv) -> None:
    """Exit 2 with ``text``; no file of the project (logs, caches, summaries) changed and none of the data root."""
    before = tree(w.proj, w.root)
    capsys.readouterr()
    assert run(w, *argv) == 2, capsys.readouterr()
    err = capsys.readouterr().err
    assert text in err, err
    assert tree(w.proj, w.root) == before


def stopped(w: World, reason: str, *argv, scene: str = None, new: Sequence[str] = ()) -> dict:
    """Exit 4: the last phase2 event is the stop with ``reason`` (and ``scene``), an open hold; before it the run left
    only the events ``new``, and no cache file and no record. Returns the stop record."""
    caches = tree(w.proj / "cache")
    before = w.phase2()
    assert run(w, *argv) == 4
    sec = w.phase2()
    ev = sec["events"][len(before.get("events") or []):]
    assert [e["kind"] for e in ev] == [*new, "stop"]
    assert ev[-1]["reason"] == reason and ev[-1].get("scene") == scene, ev[-1]
    assert ev[-1]["step"] == argv[0] and "ask the author" in ev[-1]["message"]
    assert {"power", "peak_rss_bytes", "environment"} <= set(ev[-1])
    assert xp2run.Phase2Log().open_holds()[-1]["index"] == len(sec["events"]) - 1
    skip = ("events", "updated_utc", "rule_version")
    assert {k: v for k, v in sec.items() if k not in skip} == {k: v for k, v in before.items() if k not in skip}
    assert tree(w.proj / "cache") == caches
    return ev[-1]


def shoreline_argv(w: World, *extra: str) -> list:
    return ["pass-t", "--shoreline", w.shoreline, *extra]


def commands(w: World) -> List[list]:
    """The subcommands that the holds bind (open-guard names them itself)."""
    return [["env", "--before", "stream"], ["sets"], shoreline_argv(w), ["d-cells"], *[[cmd] for cmd in INFER],
            [*VERIFY], ["seal-t"], ["rerun", "--trigger", "crs"]]


def seal(w: World) -> int:
    """The passing verification of the last stage and the t_read_only event over the caches and records as they are (the
    file modes are left alone); returns the index of the seal."""
    def fn(data):
        sec = data["phase2"]
        block = gb._block(w.proj, sec, {"t_order": w.t, "d_order": w.d, "generation": 0})
        head = {"utc": xguard.utc_now(), "rule_version": "4.0", "generation": 0, GATE: "a" * 64}
        sec["events"].append({**head, "kind": "t_verification", "stage": tcl.SEAL_STAGE, "ok": True, "n_problems": 0,
                              "problems": [], "cache_hashes": block})
        v = {"index": len(sec["events"]) - 1, "utc": head["utc"], GATE: head[GATE]}
        sec["events"].append({**head, "kind": "t_read_only", "tool": "x_phase2.py seal-t", "verification": v,
                              "files": {n: {"sha256": h, "mode_before": "0644", "mode_after": "0444"}
                                        for n, h in block["files"].items()}, "deviations_last_entry": 30})

    w.edit("public", fn)
    assert tcl.t_seal_problems(w.proj, w.phase2(), t_order=w.t, d_order=w.d, rehash=False) == []
    return len(w.phase2()["events"]) - 1


def read_labels(w: World) -> None:
    """The append-only record of a public label read (x_g0x.py labels writes it before the file is parsed)."""
    rec = {"kind": "label_read", "utc": xguard.utc_now(), "t_read_only_index": 0, "t_read_only_utc": xguard.utc_now(),
           GATE: "a" * 64}
    w.edit("public", lambda data: data["g0x"].setdefault("label_reads", {}).setdefault("public", []).append(rec))
    assert x_g0x.public_labels_read(w.log())


def edit_item(w: World, split: str, sid: str, item: int, fn) -> None:
    """``fn`` applied to the latest result of an item in the detailed G0-X record of a scene."""
    w.edit(split, lambda data: fn([r for r in data["g0x"]["scenes"][sid]["results"] if r["item"] == item][-1]))


def flip_pixel(path: Path, row: int = 500, col: int = 700, value: float = -52.0) -> None:
    """One valid sea pixel of a float16 strip raster changed in place; the file keeps its size."""
    info = geotiff.parse_tiff(path)
    plane = geotiff.read_geotiff(path, out_dtype=np.float32)
    assert np.isfinite(plane[row, col]) and plane[row, col] != xs.NODATA and plane[row, col] != value
    rps = 64
    off = int(info.offsets[row // rps]) + ((row % rps) * W + col) * 2
    with open(path, "r+b") as f:
        f.seek(off)
        f.write(np.float16(value).tobytes())
    assert geotiff.read_geotiff(path, out_dtype=np.float32)[row, col] == np.float32(value)


def raster(w: World, sid: str, key: str = "vv") -> Path:
    name = rule_v3.SCENE_FILES[key]
    return next(p for p in (w.folder(sid) / name, w.folder(sid) / sid / name) if p.is_file())


def direct(w: World, sid: str, **kw) -> "xp2cache.TCompute":
    """The scene computed without the driver."""
    gate = xroot.synthetic_gate(w.root)
    files = xview3.locate_scene(w.root, "public", sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    return xp2cache.pass_t_compute(files, infos, xview3.scene_geometry(infos["vv"], sid, "public"), contours(),
                                   gate=gate, **kw)


def same(a: tuple, b: tuple) -> bool:
    """Equal caches (arrays, meta), the provenance left out."""
    return xp1cache.npz_bytes(a[0], {k: v for k, v in a[1].items() if k != "provenance"}) \
        == xp1cache.npz_bytes(b[0], {k: v for k, v in b[1].items() if k != "provenance"})


#: the fields of section 20.6 beside kind, utc, rule_version, power and peak_rss_bytes
FIELDS = {
    "p2_preconditions": {"t_order", "t_end", "t_size", "cx3_scenes", "d_order", "pins", "macos", "machine",
                         "free_bytes", "freeze_digest", GATE, "phase1_cache_check", "lists", "manifest_sha256",
                         "draw_sha256", "c1", ENV},
    "p2_env": {"before", "machine", "macos", "python", ENV},
    "t_sets": {"T_order", "T_size", "T_end", "timing", "D", "D1", "D2", "results_digest", "draw_sha256",
               "manifest_sha256", "source", GATE, ENV},
    "locations": {"iou", "max", "n_locations", "location_of", "region_of", "footprint_of", "split_of", "shared",
                  "scenes_per_location", "scenes_per_region", GATE},
    "pass_t_scene": {"scene", "t_index", "generation", GATE, "cx3", "cx3_reason", "official_status", "item7", "member",
                     "n_cells", "n_units", "region", "footprint", "land_blocks_V1", "item8_masks", "caches", "seconds",
                     "disk", ENV},
    "t_item8_completion": {"scene", "generation", "passed", "counts", GATE},
    "d_cells_scene": {"scene", "generation", "inputs", "caches", "anchor_check", "seconds", GATE, ENV},
    **{kind: {"scene", "generation", "weights", "units", "grids", "passes", "caches", "seconds", "mps", "disk", GATE,
              ENV} for kind in xrun.R5_RECORD_KINDS},
    "t_raster_check": {"scenes", "all_ok", GATE, ENV},
    "t_verification": {"stage", "ok", "n_files", "n_files_ok", "n_problems", "problems", "generation", GATE, ENV,
                       "cache_hashes"},
    "t_read_only": {"tool", "verification", "generation", "files", "folders", "tolerated", "already_read_only",
                    "producer_hashes", "deviations_last_entry", "disk", ENV, GATE},
    "t_rerun": {"trigger", "fix", "reason", "approved", "generation", "previous", "abandoned", "changed_modules",
                "files", "deviation", "note", GATE, ENV},
    "release": {"stop_index", "stop", "reason", "fix", GATE, ENV},
    "stale_reason": {"module", "entries", ENV}}


def check_fields(rec: dict, *extra: str) -> None:
    assert set(rec) == FIELDS[rec["kind"]] | {"kind", "utc", "rule_version", "power", "peak_rss_bytes"} | set(extra)
    assert rec["peak_rss_bytes"] > 0 and rec["power"]["powermode"] == "2" and rec["rule_version"] == "4.0"


# ------------------------------------------------------------------ the frame


#: the events of the world "done": check, pass-t, then the lock of each learned step, taken and given back
EVENTS_OF_DONE = ["p2_preconditions", "member_log", "strip_check"] + 2 * len(INFER) * ["mps_lock"]


def test_the_whole_first_half_runs_and_leaves_only_the_records_of_section_20_6(dw):
    sec = dw.phase2()
    assert set(sec) == {"rule_version", "updated_utc", "events", "t_sets", "locations", "pass_t", "t_item8_completion",
                        "d_cells", *INFER.values()}
    assert [e["kind"] for e in sec["events"]] == EVENTS_OF_DONE
    assert [(e["event"], e["step"]) for e in dw.events("mps_lock")] == [
        (e, cmd) for cmd in INFER for e in ("acquire", "release")]
    for rec in (sec["events"][0], sec["t_sets"], sec["locations"], *[r for g in tcl.RECORD_GROUPS
                                                                     for r in sec[g].values()]):
        check_fields(rec)
        assert GATE not in rec or rec[GATE] == p1._sha256(dw.proj / x_phase2.GATE_REPORT_REL)
        assert ENV not in rec or set(rec[ENV]) == {"pins", "macos", "python", "seeds", "machine"}
    assert "x_phase2 pass-t" in (dw.proj / "logs" / "x_phase2_checks_phase2_summary.txt").read_text()
    assert dw.log("validation") == json.loads((dw.proj / "logs" / "x_day1_checks.json").read_text())


LABEL_ARGV = [[c, "--root", "ROOT/validation.csv.gz"] for c in x_phase2.RUNNERS if c not in ("env", "verify", "rerun")]
LABEL_ARGV += [["env", "--before", "labels", "--root", "ROOT/public.csv/x"], ["verify", "--stage", "t-pass", "--root",
                                                                              "ROOT/Public.CSV"],
               ["rerun", "--trigger", "other", "--shoreline", "ROOT/public.csv"],
               ["pass-t", "--shoreline", "ROOT/public.csv"], ["pass-t", "--shoreline", "ROOT/PUBLIC.CSV~"],
               ["pass-t", "--scene", "public.csv"], ["d-cells", "--scene", "validation.csv"],
               ["check", "--rasters", "--scene", "public.csv"]]


@pytest.mark.parametrize("argv", LABEL_ARGV, ids=lambda a: " ".join(a).replace("/", "|"))
def test_a_label_file_is_refused_before_any_file_call(gw, monkeypatch, capsys, argv):
    seen = []

    def spy(mod, name):
        real = getattr(mod, name)

        def call(p, *a, **k):
            if isinstance(p, (str, bytes, os.PathLike)) and str(gw.base) in os.fsdecode(os.fspath(p)):
                seen.append((name, p))
            return real(p, *a, **k)
        monkeypatch.setattr(mod, name, call)

    logs = tree(gw.proj / "logs")
    import builtins
    for mod, name in ((os, "stat"), (os, "lstat"), (os, "open"), (os, "scandir"), (os, "listdir"), (io, "open"),
                      (builtins, "open")):
        spy(mod, name)
    assert run(gw, *[str(a).replace("ROOT", str(gw.root)) for a in argv]) == 2
    assert seen == []
    monkeypatch.undo()
    assert "label file" in capsys.readouterr().err and tree(gw.proj / "logs") == logs


def test_the_public_split_folder_and_archive_are_no_label_files():
    parse = x_phase2._parser().parse_args
    for argv in (["pass-t", "--root", "r/public", "--shoreline", "r/shoreline/public.tar.gz"],
                 ["check", "--rasters", "--scene", P_IDS[0]], ["sets", "--root", "r/xcsv/a.csvx"]):
        x_phase2._refuse_labels(parse(argv))


ALL_ARGV = [["check"], ["check", "--rasters"], ["env", "--before", "labels"], ["sets"], ["pass-t"], ["d-cells"],
            *[[cmd] for cmd in INFER], ["verify", "--stage", "t-scores"], ["seal-t"], ["rerun", "--trigger", "crs"],
            ["open-guard"], ["release"], ["stale-reason"]]


@pytest.mark.parametrize("argv", ALL_ARGV, ids=lambda a: " ".join(a))
def test_every_subcommand_verifies_the_freeze_the_pins_and_the_gate_before_anything_else(gw, monkeypatch, argv):
    seen = []

    def spy(mod, name, label):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, **k: (seen.append(label), real(*a, **k))[1])

    spy(xroot, "verify_freeze", "freeze")
    spy(x_draw, "verify_freeze", "draw freeze")
    spy(xp2run, "run_environment", "environment")
    spy(xroot, "open_gate", "gate")
    spy(x_draw, "read_frozen_manifest", "manifest")
    spy(x_g0x, "read_log", "log")
    spy(xp2run.Phase2Log, "read", "log")
    run(gw, *argv)
    assert seen[:4] == ["freeze", "draw freeze", "environment", "gate"]
    assert {a[0] for a in ALL_ARGV} == set(x_phase2.RUNNERS)


@pytest.mark.parametrize("case", ["freeze", "pins", "gate", "draw"])
def test_freeze_pins_gate_and_draw_refuse_without_a_record(gw, monkeypatch, capsys, case):
    if case == "freeze":
        (gw.proj / x_draw.REQUIRED_LISTED[0]).write_text("changed\n")
        text = "frozen rule check failed"
    elif case == "pins":
        monkeypatch.setattr(xrun, "check_pins", lambda **k: (_ for _ in ()).throw(xrun.PinMismatch("a pin differs")))
        text = "a pin differs"
    elif case == "gate":
        def closed(*a, **k):
            raise xroot.DataAccessRefused("the gate report is stale")
        monkeypatch.setattr(xroot, "open_gate", closed)
        text = "the gate report is stale"
    else:
        p = gw.proj / x_draw.DRAW_RECORD_REL
        p.write_text(p.read_text() + " ")
        text = "x_draw.json"
    for argv in (["check"], ["check", "--rasters"], *commands(gw)):
        refused(gw, capsys, text, *argv)
    for argv in (["open-guard"], ["release"], ["stale-reason"]):  # they read no draw
        refused(gw, capsys, text if case != "draw" else "", *argv)


def test_the_records_hold_the_gate_report_that_the_read_gate_verified(gw, monkeypatch):
    """A real gate brings the SHA-256 of the report it verified; only a synthetic run hashes its project's report."""
    args = x_phase2._parser().parse_args(["check"])
    synthetic = xroot.synthetic_gate(gw.root)
    os.utime(gw.proj / x_phase2.GATE_REPORT_REL, (86400.75, 86400.75))
    ctx = x_phase2._preflight(args, gw.proj, xp2run.Phase2Log(), {})
    assert ctx.gate_sha == p1._sha256(gw.proj / x_phase2.GATE_REPORT_REL) and ctx.gate_utc == "1970-01-02T00:00:00Z"

    class Real:
        real, root = True, synthetic.root
        record = {"kind": "real", "junit_sha256": "c" * 64, "junit_mtime": 2 * 86400 + 0.5}
    monkeypatch.setattr(xroot, "open_gate", lambda *a, **k: Real())
    ctx = x_phase2._preflight(args, gw.proj, xp2run.Phase2Log(), {})
    assert (ctx.gate_sha, ctx.gate_utc) == ("c" * 64, "1970-01-03T00:00:00Z")


def test_a_draw_record_that_is_no_object_is_a_refusal(gw, capsys):
    for text, what in ((b"\xff", "not valid JSON"), (b"{", "not valid JSON"), (b"[]", "not a JSON object")):
        (gw.proj / x_draw.DRAW_RECORD_REL).write_bytes(text)
        with pytest.raises(xrun.RunRefused, match=what):
            x_phase2._read_draw(gw.proj)


def test_the_real_data_root_and_the_project_folder_are_refused_before_they_are_touched(gw, monkeypatch, capsys):
    hits = xs.real_folder_spy(monkeypatch)
    for argv in (["check"], ["check", "--rasters"], *commands(gw)):
        refused(gw, capsys, "the real xView3 data root", *argv, "--root", xroot.REAL_DATA_ROOT)
    assert hits == []
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", PROJECT)
    assert run(gw, "check") == 2 and "x_phase2: refused" in capsys.readouterr().err
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", gw.proj)
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        monkeypatch.setattr(xrun, attr, PROJECT.joinpath(*rel.split("/")))
    refused(gw, capsys, "project folder", "check")


def test_the_root_defaults_to_the_data_root_at_call_time(gw, monkeypatch):
    seen, real = [], xroot.data_root
    monkeypatch.setattr(xroot, "data_root", lambda arg=None: (seen.append(arg), real(arg))[1])
    assert run(gw, "check") == 0 and seen[0] is None
    assert run(gw, "check", "--root", gw.root) == 0 and gw.root in seen


def test_the_parser_offers_the_subcommands_and_options_of_section_20_23():
    parse = x_phase2._parser().parse_args
    a = parse(["rerun", "--trigger", "label_join", "--fix", "deviations:31", "--reason", "r", "--approved", "U",
               "--shoreline", "s"])
    assert (a.trigger, a.fix, a.reason, a.approved, str(a.shoreline)) == ("label_join", "deviations:31", "r", "U", "s")
    assert parse(["open-guard"]).table1_code_complete is False and parse(["open-guard"]).approved is None
    assert parse(["open-guard", "--table1-code-complete"]).table1_code_complete is True
    assert parse(["release", "--stop-index", "3", "--stop-index", "5"]).stop_index == [3, 5]
    assert parse(["stale-reason", "--kind", "bmax", "--kind", "det896"]).kind == ["bmax", "det896"]
    for cmd in INFER:
        a = parse([cmd, "--root", "r", "--scene", "s", *SUPER])
        assert set(vars(a)) == {"cmd", "root", "scene", "supersede", "reason", "fix"}
        assert (a.scene, a.supersede, a.reason, a.fix) == ("s", True, "a logged fix", "deviations:31")
    for bad in ([], ["verify"], ["verify", "--stage", "all"], ["env"], ["env", "--before", "x"], ["rerun"],
                ["rerun", "--trigger", "x"], ["rerun", "--trigger", "crs", "--scene", "x"], ["sets", "--scene", "x"],
                ["stale-reason", "--kind", "labels"], ["scls-t", "--shoreline", "x"]):
        assert x_phase2.main(bad) == 2


# ------------------------------------------------------------------ holds


def hold_driver(w):
    add_event(w, "stop", step="pass-t", reason="raster_counts", scene=w.t[0], message="m")
    return f"raster_counts ({w.t[0]})"


def hold_validation(w):
    w.edit("validation", lambda data: data["g0x"].__setitem__("labels", {"validation": {
        "split": "validation", "results": [{"item": 12, "passed": False, "consequence": "stop"}]}}))
    return "validation labels"


def hold_public(w):
    add_line(w, x_download.G0X_LOG_NAME, scene=w.t[0], split="public", passed=False, failed_items=[7], stop=True)
    return "hold the run"


def hold_restream(w):
    add_line(w, x_download.LOG_NAME, status="accepted", scene=w.t[1], split="public", restream=True,
             restream_reason="cache", started_utc=ACCEPTED, accepted_utc="2026-12-11T10:00:00Z",
             sha1=[json.loads(x) for x in (w.root / x_download.LOG_NAME).read_text().splitlines()
                   if w.t[1] in x][0]["sha1"])
    return "were streamed again"


@pytest.mark.parametrize("hold, free", [(hold_driver, (["check"], ["check", "--rasters"])), (hold_validation, ()),
                                        (hold_public, ()), (hold_restream, (["check", "--rasters"],))])
def test_holds_refuse_every_subcommand_that_is_not_free_of_them(sw, capsys, hold, free):
    text = hold(sw)
    every = [["check"], ["check", "--rasters"], *commands(sw)]
    for argv in every:
        if argv not in free:
            refused(sw, capsys, text, *argv)
    for argv in free:
        assert run(sw, *argv) == 0, capsys.readouterr()
    if hold is hold_driver:
        assert "1 open driver hold(s): event 1: raster_counts" in capsys.readouterr().out  # check names the holds
        xp2run.Phase2Log().release(1, reason="read again", fix="deviations:31")
    if hold in (hold_driver, hold_restream):  # released: by the author, by the passing raster check
        assert run(sw, "d-cells") == 0


def test_a_hold_comes_before_the_stops(sw, capsys):
    """A run that a hold refuses adds no second stop for a state that would stop it."""
    hold_driver(sw)
    sw.edit("validation", lambda data: data["phase1"]["c2x"].__setitem__("variant", "V3"))
    refused(sw, capsys, "open driver hold", "sets")


# ------------------------------------------------------------------ the T state


def test_phase1_records_that_changed_are_stops(sw):
    other = sw.d[::-1]
    sw.edit("validation", lambda data: data["phase1"]["d_sets"].__setitem__("D", other))
    rec = stopped(sw, "d_sets_changed", "check")
    assert rec["record"] == other and rec["now"] == sw.d


@pytest.mark.parametrize("argv", [["check"], ["check", "--rasters"], ["sets"], ["pass-t"], ["d-cells"],
                                  *[[cmd] for cmd in INFER], [*VERIFY], ["seal-t"], ["rerun", "--trigger", "crs"]],
                         ids=lambda a: " ".join(a))
def test_another_variant_of_c2x_is_a_stop(sw, argv):
    sw.edit("validation", lambda data: data["phase1"]["c2x"].__setitem__("variant", "V3"))
    assert stopped(sw, "chosen_variant", *argv)["variant"] == "V3"


@pytest.mark.parametrize("argv", [["check"], ["sets"], ["pass-t"], ["d-cells"], *[[cmd] for cmd in INFER],
                                  [*VERIFY], ["rerun", "--trigger", "crs"]], ids=lambda a: a[0])
def test_a_changed_phase1_cache_is_a_stop_before_any_cache_is_read(sw, monkeypatch, argv):
    p = sw.path(xphase1.scene_cache_name(sw.d[1], "labels"))  # a file that phase 2 itself never reads
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"x")
    p.chmod(0o444)
    for name in ("read_cache_npz", "write_cache_npz"):
        monkeypatch.setattr(xrun, name, lambda *a, **k: pytest.fail("a cache was touched before the S1 (13) check"))
    rec = stopped(sw, "phase1_caches_changed", *argv)
    assert "1 listed cache(s) differ from the verification record" in rec["problems"][0]
    monkeypatch.setattr(x_cachelist, "verification_problems", lambda *a, **k: pytest.fail("hashed again"))
    assert run(sw, "check", "--rasters") == 0  # it reads no phase-1 cache: a re-stream can go on


def test_no_d_sets_record_is_a_refusal(sw, capsys):
    sw.edit("validation", lambda data: data["phase1"].pop("d_sets"))
    refused(sw, capsys, "no phase-1 d_sets record", "check")


def test_t_incomplete_is_a_refusal_and_a_walk_that_the_rule_stops_a_stop(sw, monkeypatch, capsys):
    monkeypatch.setattr(x_g0x, "T_SIZE", 4)
    monkeypatch.setattr(x_g0x, "T_MIN", 4)
    for argv in (["check"], ["check", "--rasters"], ["sets"], ["pass-t"], ["d-cells"], *[[cmd] for cmd in INFER],
                 VERIFY, ["seal-t"], ["rerun", "--trigger", "crs"]):
        refused(sw, capsys, "T is not complete", *argv)
    add_line(sw, x_download.FAIL_LOG_NAME, status="failed", kind="disk", split="public", scene=sw.order[POS_OPEN],
             check="before the scene", utc=ACCEPTED)
    assert "C-X2" in stopped(sw, "t_walk", "check")["message"]


def test_a_t_scene_without_item8_details_is_a_refusal(sw, capsys):
    edit_item(sw, "public", sw.t[0], 8, lambda r: r.__setitem__("details", {}))
    refused(sw, capsys, "item 8 details missing", "check", "--rasters")


# ------------------------------------------------------------------ check


def test_check_writes_the_preconditions(gw, capsys):
    assert run(gw, "check") == 0
    (rec,) = gw.events("p2_preconditions")
    check_fields(rec)
    assert (rec["t_order"], rec["t_end"], rec["t_size"], rec["d_order"]) == (gw.t, "complete", 3, gw.d)
    assert rec["cx3_scenes"] == [gw.t[1]] and rec["free_bytes"] == 500 * GiB
    assert rec["freeze_digest"] == p1._sha256(gw.proj / x_draw.HASH_FILE)
    assert rec["manifest_sha256"] == p1._sha256(gw.proj / x_draw.MANIFEST_REL)
    assert rec["draw_sha256"] == p1._sha256(gw.proj / x_draw.DRAW_RECORD_REL)
    assert rec["phase1_cache_check"] == {"ok": True, "verification_index": 0}
    assert rec["lists"] == {"passed": True, "counts": LIST_COUNTS}
    assert rec["c1"] == {"in_force": False, "vv_only": False}
    assert all(rec[k] == rec[ENV][k] for k in ("pins", "macos", "machine"))
    assert "no open driver hold" in capsys.readouterr().out
    gw.edit("validation", lambda data: data["phase1"].pop("c1"))
    assert run(gw, "check") == 0  # an append-only event; the latest counts
    assert [e["c1"]["in_force"] for e in gw.events("p2_preconditions")] == [False, True]
    assert "IN FORCE or not recorded" in capsys.readouterr().out


def test_check_refuses_an_undecided_scene_a_missing_list_record_and_a_scene_option(gw, capsys):
    refused(gw, capsys, "--scene belongs to check --rasters", "check", "--scene", gw.t[0])
    saved = gw.log(), gw.log("validation")

    def back():
        for split, data in zip(("public", "validation"), saved):
            gw.put(data, split)

    for item, rec, text in ((6, {"passed": False, "consequence": "replace"}, "item 6 is not passed"),
                            (7, {"passed": None, "consequence": "pending"}, "item 7 is not decided")):
        edit_item(gw, "public", gw.t[2], item, lambda r: r.update(rec))
        refused(gw, capsys, f"{gw.t[2]}: {text}", "check")
        back()
    gw.edit("validation", lambda data: data["g0x"].pop("lists"))
    refused(gw, capsys, "run x_g0x.py lists first", "check")
    back()


def test_the_stop_of_the_lists_record_comes_before_the_refusal_of_an_incomplete_t(gw, monkeypatch, capsys):
    monkeypatch.setattr(x_g0x, "T_SIZE", 4)
    monkeypatch.setattr(x_g0x, "T_MIN", 4)
    refused(gw, capsys, "T is not complete", "check")
    gw.edit("validation", lambda data: data["g0x"]["lists"].__setitem__("passed", False))
    stopped(gw, "lists_record", "check")


def test_check_compares_the_lists_record_with_the_manifest(gw, monkeypatch, capsys):
    def counts(data):
        data["g0x"]["lists"]["details"]["counts"] = {"validation": 2, "public": 4}
    whole = gw.log("validation")
    gw.edit("validation", counts)
    rec = stopped(gw, "lists_record", "check")
    assert rec["record"]["counts"]["public"] == 4 and rec["now"]["counts"] == LIST_COUNTS
    gw.put(whole, "validation")
    xp2run.Phase2Log().release(0, reason="r", fix="deviations:31")
    gw.edit("validation", lambda data: data["g0x"]["lists"].__setitem__("passed", False))
    assert stopped(gw, "lists_record", "check")["record"]["passed"] is False
    xp2run.Phase2Log().release(2, reason="r", fix="deviations:31")
    monkeypatch.setattr(rule_v3, "LIST_COUNTS", {"validation": 50, "public": 150})  # a failing record that is true
    refused(gw, capsys, "no passing G0-X item 1 record", "check")


@pytest.mark.parametrize("module", [XCFAR, "src/sarscreen/xmask.py", "scripts/x_scls.py"])
def test_a_changed_producer_of_d_stops_every_step_that_makes_caches(sw, monkeypatch, capsys, module):
    """QA6 and DEC22 item 3: generation 0 too is made by the code of the sealed caches of D, also in the recompute mode.
    The label tool is no part of that code (DEC23 item 10)."""
    own_code(sw)
    change(sw, XLABELS)
    assert run(sw, "check") == 0
    change(sw, module)
    for argv in (["check"], shoreline_argv(sw), ["d-cells"], shoreline_argv(sw, "--scene", sw.t[0], *SUPER),
                 ["d-cells", "--scene", sw.d[0], *SUPER], *[[cmd] for cmd in INFER],
                 ["detect-t", "--scene", sw.t[0], *SUPER]):
        rec = stopped(sw, "d_producer_changed", *argv)
        assert rec["changed_modules"] == sorted([module, XLABELS]) and rec["d_scenes"] == sw.d
        assert rec["producer_lists"] == {m: D_PRODUCERS[m] for m in (module, XLABELS)} and module in rec["message"]
        assert rec["message"].startswith(f"{module} changed") and "x_phase1.py stale-reason" in rec["message"]
        assert f"no phase-1 reason covers {', '.join(sorted([module, XLABELS]))})" in rec["message"]
        release_last(sw)
    own_code(sw)
    assert [pass_t(sw), run(sw, "d-cells")] == [0, 0]


def test_an_output_neutral_change_of_a_producer_of_d_goes_on_after_its_phase_1_reason(sw, monkeypatch, capsys):
    """Sheet S6 R2': rule section 14 C-X1 lets the earlier decodes stand when a reader gives bit-identical planes, and
    QA6 gives stale-reason for an output-neutral change. The real x_phase1.py stale-reason writes the record after the
    phase-1 seal and after the rasters of D are gone; it ends the stage-all verification of phase 1 (S1 (13)), so
    x_phase1.py verify --stage all is run once more. Then every step that makes caches goes on and names the modules.
    The files of the label tool made the phase-1 caches too: phase 1 verifies again only with a reason for each that
    changed, also once the other change is taken back, so the stop names them before the first reason is logged."""
    own_code(sw)
    code = (sw.code / XCFAR).read_bytes()
    change(sw, XCFAR, XLABELS)
    message = stopped(sw, "d_producer_changed", "check")["message"]
    assert f"no phase-1 reason covers {XCFAR}, {XLABELS}" in message and x_phase2.D_PRODUCER_ROUTE in message
    release_last(sw)
    assert not (sw.root / "validation").exists()
    caches, n = tree(sw.proj / "cache"), len(sw.log("validation")["phase1"]["events"])
    assert phase1_reason(sw, XCFAR) == 0, capsys.readouterr()
    (rec,) = sw.log("validation")["phase1"]["events"][n:]
    assert (rec["kind"], rec["module"]) == ("stale_reason", XCFAR) and tree(sw.proj / "cache") == caches
    problem = stopped(sw, "phase1_caches_changed", "check")["problems"]
    assert len(problem) == 1 and "a stale_reason record follows it" in problem[0]
    release_last(sw)
    for now in (code, (sw.code / XCFAR).read_bytes()):
        (sw.code / XCFAR).write_bytes(now)
        assert phase1_verify(sw, monkeypatch) == 4 and XLABELS in capsys.readouterr().err
        stopped(sw, "phase1_caches_changed", "check")
        release_last(sw)
        stop = len(sw.log("validation")["phase1"]["events"]) - 1
        assert x_phase1.main(["release", "--stop-index", str(stop), "--reason", "r", "--fix", "deviations:31", "--root",
                              str(sw.root)], project=sw.proj) == 0
    assert phase1_reason(sw, XLABELS) == 0 and phase1_verify(sw, monkeypatch) == 0, capsys.readouterr()
    for argv in (["check"], shoreline_argv(sw), ["d-cells"]):
        capsys.readouterr()
        assert run(sw, *argv) == 0, capsys.readouterr()
        (line,) = [x for x in capsys.readouterr().out.splitlines() if "covered by stale_reason records" in x]
        assert XCFAR in line and XLABELS in line
    change(sw, XCFAR)  # the reasons lead to the code before this change
    assert f"no phase-1 reason covers {XCFAR})" in stopped(sw, "d_producer_changed", "check")["message"]


def test_the_route_of_a_producer_of_d_says_when_no_reason_may_be_logged():
    """The first stale_reason record ends the valid phase-1 verification for good, so what could keep the next one from
    passing belongs into the text that names the command."""
    for text in ("x_phase1.py stale-reason for every producing module that changed, xg0x.py and xlabels.py included",
                 "x_phase1.py verify --stage all after", "changes a phase-1 label result has no such reason: log none"):
        assert text in x_phase2.D_PRODUCER_ROUTE


def test_a_changed_label_tool_is_named_by_every_step_that_makes_caches(sw, monkeypatch, capsys):
    """DEC23 item 10, sheet S6 R17': it is no stop, but three functions of xg0x.py that pass-t uses made the caches of D
    too, and no code compares them: the line asks for the entry while the caches of T are still to be made."""
    own_code(sw)
    change(sw, XG0X)
    for argv in (["check"], shoreline_argv(sw), ["d-cells"]):
        capsys.readouterr()
        assert run(sw, *argv) == 0, capsys.readouterr()
        (line,) = [x for x in capsys.readouterr().out.splitlines() if "item8_masks" in x]
        assert XG0X in line and "item7_ancillary, item8_masks and jsonable are unchanged" in line


def test_a_phase_1_reason_covers_every_cache_kind_of_the_module_or_none(sw, monkeypatch):
    """Sheet S6 R2': the kinds are those that x_phase1.py stale-reason takes by default, and a deleted file is never
    covered."""
    own_code(sw)
    modules = [m for m in D_PRODUCERS if m not in (XG0X, XLABELS)]
    change(sw, *modules)
    for m in modules:
        assert phase1_reason(sw, m) == 0
    assert phase1_verify(sw, monkeypatch) == 0
    ctx = a_context(sw, "check")
    (line,) = x_phase2._d_producers_unchanged(ctx)
    assert all(m in line for m in modules)
    reasons = {e["module"]: e for e in ctx.phase1["events"] if e["kind"] == "stale_reason"}
    assert set(reasons["scripts/x_detector.py"]["entries"][0]["kinds"]) == {"detector_weights", "g2_detections"}
    assert len(reasons[XCFAR]["entries"][0]["kinds"]) == 8 + 3
    for m in modules:
        (entry,) = reasons[m]["entries"]
        kinds = entry["kinds"]
        for k in kinds:
            entry["kinds"] = [x for x in kinds if x != k]
            with pytest.raises(xrun.RunStop, match="^" + m):
                x_phase2._d_producers_unchanged(ctx)
        entry["kinds"] = kinds
        (sw.code / m).rename(sw.base / "gone.py")
        with pytest.raises(xrun.RunStop, match="^" + m):
            x_phase2._d_producers_unchanged(ctx)
        (sw.base / "gone.py").rename(sw.code / m)
    assert x_phase2._d_producers_unchanged(ctx) == [line]


def test_check_pauses_on_a_full_disk(gw, monkeypatch):
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 62 * GiB)
    assert run(gw, "check") == 3
    assert [e["kind"] for e in gw.phase2()["events"]] == ["disk_pause"]


# ------------------------------------------------------------------ check --rasters


def test_check_rasters_compares_every_scene_and_writes_one_event(sw, monkeypatch):
    order, now = [], iter(f"2026-12-12T00:00:{i:02d}Z" for i in range(60))
    real = xview3.locate_scene
    monkeypatch.setattr(xguard, "utc_now", lambda: (order.append("utc"), next(now))[1])
    monkeypatch.setattr(xview3, "locate_scene", lambda *a, **k: (order.append(a[2]), real(*a, **k))[1])
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 0)  # nothing is written but the record
    caches = tree(sw.proj / "cache")
    assert run(sw, "check", "--rasters") == 0
    assert order == ["utc", sw.t[0], "utc", sw.t[1], "utc", sw.t[2]]  # the utc before the folder is located
    (rec,) = sw.events("t_raster_check")
    check_fields(rec)
    assert rec["all_ok"] is True and [e["scene"] for e in rec["scenes"]] == sw.t
    for i, e in enumerate(rec["scenes"]):
        assert set(e) == {"scene", "ok", "utc", "decode_seconds", "differences"}
        assert e["ok"] is True and e["differences"] == [] and e["decode_seconds"] > 0
        assert e["utc"] == f"2026-12-12T00:00:{i:02d}Z"
    assert tree(sw.proj / "cache") == caches


def test_check_rasters_of_one_scene_decodes_that_scene_alone(sw, monkeypatch, capsys):
    seen, real = [], xview3.decode_scene
    monkeypatch.setattr(xview3, "decode_scene", lambda f, *a, **k: (seen.append(f.scene_id), real(f, *a, **k))[1])
    refused(sw, capsys, "is not a scene of T", "check", "--rasters", "--scene", sw.order[POS_FAILED])
    refused(sw, capsys, "is not a scene of T", "check", "--rasters", "--scene", sw.d[0])
    assert run(sw, "check", "--rasters", "--scene", sw.t[2]) == 0
    assert seen == [sw.t[2]] and [e["scene"] for e in sw.events("t_raster_check")[0]["scenes"]] == [sw.t[2]]


def one_pixel(w, sid):
    flip_pixel(raster(w, sid))
    return "value_counts"


def folder_gone(w, sid):
    shutil.move(w.folder(sid), w.base / "lost")
    return "folder missing"


def truncated(w, sid):
    with open(raster(w, sid), "r+b") as f:
        f.truncate(100_000)
    return "TiffFormatError"


def no_header(w, sid):
    raster(w, sid).write_bytes(b"not a tiff")
    return "TiffFormatError"


def no_vv(w, sid):
    raster(w, sid).unlink()
    return "VV_dB.tif is missing"


def no_vh(w, sid):
    raster(w, sid, "vh").unlink()
    return "VH_dB.tif is absent"


def two_layouts(w, sid):
    shutil.copytree(w.folder(sid), w.base / "copy")
    shutil.move(w.base / "copy", w.folder(sid) / sid)
    return "both extraction layouts"


BROKEN = [folder_gone, truncated, no_header, no_vv, no_vh, two_layouts]


@pytest.mark.parametrize("damage", [one_pixel, *BROKEN])
def test_check_rasters_writes_the_failing_entry_before_its_stop(gw_own, damage):
    w, sid = gw_own, gw_own.t[0]
    text = damage(w, sid)
    rec = stopped(w, "raster_counts", "check", "--rasters", scene=sid, new=["t_raster_check"])
    assert rec["scenes"] == [sid]
    (ev,) = w.events("t_raster_check")
    assert ev["all_ok"] is False and [e["ok"] for e in ev["scenes"]] == [False, True, True]  # every scene is checked
    bad = ev["scenes"][0]
    assert any(text in d for d in bad["differences"]), bad
    assert (bad["decode_seconds"] == 0.0) is (damage is not one_pixel) and str(w.base) not in json.dumps(ev)
    if damage is folder_gone:
        assert bad["differences"] == ["folder missing"]
    if damage is one_pixel:  # valid before and after: no count of valid pixels or of units changed
        assert {d.split(": logged")[0] for d in bad["differences"]} == {
            f"value_counts {k}" for k in ("bands", "counts", "shares")}


def test_check_rasters_leaves_rail_refusals_and_memory_errors_alone(sw, monkeypatch, capsys):
    """Neither is a broken raster, so neither may leave an entry that a re-stream could answer."""
    def outside(*a, **k):
        raise xroot.DataAccessRefused("outside the data root")
    monkeypatch.setattr(xview3, "read_headers", outside)
    refused(sw, capsys, "outside the data root", "check", "--rasters")
    monkeypatch.undo()
    point_defaults(monkeypatch, sw)

    def full(*a, **k):
        raise MemoryError("no memory")
    monkeypatch.setattr(xview3, "decode_scene", full)
    assert run(sw, "check", "--rasters") == 3
    assert [e["kind"] for e in sw.phase2()["events"]][-1] == "internal_error" and not sw.events("t_raster_check")


def test_check_rasters_runs_after_the_seal_and_after_the_public_labels(dw):
    seal(dw)
    read_labels(dw)
    assert run(dw, "check", "--rasters") == 0 and run(dw, "check") == 0
    assert dw.events("t_raster_check")[-1]["all_ok"] is True


# ------------------------------------------------------------------ env


@pytest.mark.parametrize("before", ["stream", "labels"])
def test_env_writes_the_environment_and_nothing_else(gw, monkeypatch, before):
    monkeypatch.setattr(x_g0x, "T_SIZE", 5)  # it runs before T is streamed
    logs = {p.name for p in (gw.proj / "logs").iterdir()}
    caches = tree(gw.proj / "cache")
    assert run(gw, "env", "--before", before) == 0
    sec = gw.phase2()
    assert set(sec) == {"rule_version", "updated_utc", "events"} and len(sec["events"]) == 1
    (rec,) = sec["events"]
    check_fields(rec)
    assert rec["kind"] == "p2_env" and rec["before"] == before and rec["python"] == rec[ENV]["python"]
    assert rec["machine"] == rec[ENV]["machine"] and rec["macos"] == rec[ENV]["macos"]
    assert {p.name for p in (gw.proj / "logs").iterdir()} == logs and tree(gw.proj / "cache") == caches
    if before == "labels":  # the reader of x_g0x.py labels finds it
        assert x_g0x._section_of(gw.log(), "phase2")["events"][0]["before"] == "labels"


# ------------------------------------------------------------------ sets


def test_sets_writes_the_t_sets_and_the_locations_of_direct_calls(gw, monkeypatch):
    assert run(gw, "check") == 0
    headers, real = [], xview3.read_headers
    monkeypatch.setattr(xview3, "read_headers", lambda f, **k: (headers.append(f.scene_id), real(f, **k))[1])
    assert run(gw, "sets") == 0
    assert headers == gw.t  # D has no raster any more: its footprints come from the sealed caches
    assert not (gw.root / "validation").exists()
    rec, loc = gw.phase2()["t_sets"], gw.phase2()["locations"]
    check_fields(rec)
    check_fields(loc)
    states = x_g0x.scene_states(gw.root, json.loads((gw.proj / x_draw.MANIFEST_REL).read_text()),
                                gate=xroot.synthetic_gate(gw.root))
    results = {s: {"passed": "pass", "failed_g0x": "fail"}[states[s].outcome()] for s in gw.d + gw.order[:4]}
    draw = json.loads((gw.proj / x_draw.DRAW_RECORD_REL).read_text())
    fs = x_draw.final_sets(draw, results, d_size=len(D_IDS), t_size=N_T, timing_size=10, t_min=T_MIN)
    assert states[gw.order[POS_FAILED]].outcome() == "failed_g0x" and gw.order[POS_FAILED] not in fs["T_order"]
    assert (rec["T_order"], rec["T_end"], rec["T_size"]) == (fs["T_order"], "complete", 3) == (gw.t, "complete", 3)
    assert rec["timing"] == gw.t and (rec["D"], rec["D1"], rec["D2"]) == (gw.d, gw.d, [])
    assert rec["source"] == "x_draw.final_sets" and rec["results_digest"] == x_cachelist.record_sha256(results)
    assert rec["draw_sha256"] == p1._sha256(gw.proj / x_draw.DRAW_RECORD_REL)
    assert rec["manifest_sha256"] == p1._sha256(gw.proj / x_draw.MANIFEST_REL)

    fp = {s: [float(x) for x in xrun.read_cache_npz(gw.path(xphase1.scene_cache_name(s, "geometry")))[0]["footprint"]]
          for s in gw.d}
    gate = xroot.synthetic_gate(gw.root)
    for s in gw.t:
        infos = real(xview3.locate_scene(gw.root, "public", s, gate=gate), gate=gate)
        fp[s] = [float(x) for x in xview3.scene_footprint(xview3.scene_geometry(infos["vv"], s, "public"))]
    assert loc["footprint_of"] == fp and loc["location_of"] == geo.locations_from_footprints(fp, 0.5)
    assert loc["location_of"] != geo.locations_from_footprints({s: fp[s] for s in gw.t}, 0.5)
    assert loc["location_of"][gw.d[0]] == loc["location_of"][gw.t[0]] and loc["shared"] == [
        loc["location_of"][gw.d[0]]]
    assert (loc["iou"], loc["max"], loc["n_locations"]) == (0.5, 50, 4)
    assert loc["region_of"] == {s: xview3.scene_region(fp[s]) for s in fp}
    assert loc["region_of"][gw.t[2]] == "Iceland" != loc["region_of"][gw.t[0]] == "Adriatic"


def test_sets_under_a_cut_of_t(gw, monkeypatch):
    """T of four wanted, the disk cut before the fourth: the final sets get t_cut and end T so."""
    monkeypatch.setattr(x_g0x, "T_SIZE", 4)
    add_line(gw, x_download.FAIL_LOG_NAME, status="failed", kind="disk", split="public", scene=gw.order[POS_OPEN],
             check="before the scene", utc=ACCEPTED)
    assert run(gw, "check") == 0 and run(gw, "sets") == 0
    rec = gw.phase2()["t_sets"]
    assert rec["T_end"] == gw.events("p2_preconditions")[0]["t_end"] == "cut under contingent C-X2"
    assert rec["T_order"] == gw.t


def test_sets_needs_a_check_of_the_present_t_d_manifest_and_draw(gw, capsys):
    refused(gw, capsys, "run x_phase2.py check first", "sets")
    assert run(gw, "check") == 0 and run(gw, "check") == 0  # the latest of the two counts
    for k in ("t_order", "t_end", "d_order", "manifest_sha256", "draw_sha256"):
        whole = gw.log()
        gw.edit("public", lambda data: data["phase2"]["events"][-1].__setitem__(k, "another"))
        refused(gw, capsys, f"['{k}'] changed since the latest p2_preconditions event", "sets")
        gw.put(whole)
    assert run(gw, "sets") == 0


def test_sets_compares_d1_and_d2_with_phase_1(gw):
    assert run(gw, "check") == 0
    gw.edit("validation", lambda data: data["phase1"]["d_sets"].__setitem__("D2", [gw.d[1]]))
    rec = stopped(gw, "d_sets_changed", "sets")
    assert [(d["field"], d["logged"], d["now"]) for d in rec["differences"]] == [("D2", [gw.d[1]], [])]


@pytest.mark.parametrize("field, change", [("footprint", lambda v: [v[0] + 1e-12, *v[1:]]),
                                           ("region", lambda v: "Gulf of Guinea")])
@pytest.mark.parametrize("split", ["validation", "public"])
def test_a_footprint_or_region_that_differs_from_item8_is_a_stop(gw, split, field, change):
    assert run(gw, "check") == 0
    sid = {"validation": gw.d, "public": gw.t}[split][1]
    edit_item(gw, split, sid, 8, lambda r: r["details"].__setitem__(field, change(r["details"][field])))
    stopped(gw, {"validation": "footprint_d", "public": "footprint_t"}[split], "sets", scene=sid)


def test_a_d_scene_without_item8_details_is_a_stop(gw):
    assert run(gw, "check") == 0
    edit_item(gw, "validation", gw.d[0], 8, lambda r: r.__setitem__("details", {}))
    assert stopped(gw, "footprint_d", "sets", scene=gw.d[0])["record"] == [None, None]


@pytest.mark.parametrize("damage", [folder_gone, no_header, no_vv, two_layouts])
def test_t_headers_that_cannot_be_read_stop_sets_with_the_way_out(gw_own, damage):
    w, sid = gw_own, gw_own.t[0]
    assert run(w, "check") == 0
    damage(w, sid)
    rec = stopped(w, "footprint_t", "sets", scene=sid)
    assert "check --rasters" in rec["message"] and str(w.base) not in json.dumps(rec)


def test_the_headers_of_a_held_back_rail_stay_refusals(gw, monkeypatch, capsys):
    assert run(gw, "check") == 0

    def outside(*a, **k):
        raise xroot.DataAccessRefused("outside the data root")
    monkeypatch.setattr(xview3, "read_headers", outside)
    refused(gw, capsys, "outside the data root", "sets")


def test_more_than_the_frozen_number_of_locations_is_a_stop_before_any_record(gw, monkeypatch):
    assert run(gw, "check") == 0
    monkeypatch.setattr(rule_v3, "MAX_LOCATIONS", 3)
    rec = stopped(gw, "locations_over_50", "sets")
    assert (rec["n_locations"], rec["max"]) == (4, 3)
    xp2run.Phase2Log().release(len(gw.phase2()["events"]) - 1, reason="r", fix="deviations:31")
    monkeypatch.setattr(rule_v3, "MAX_LOCATIONS", 4)  # exactly the number allowed
    assert run(gw, "sets") == 0 and gw.phase2()["locations"]["max"] == 4


def test_sets_again_keeps_equal_records_and_stops_at_different_ones(sw):
    add_gate(sw)  # another gate report alone changes no set
    before = {k: sw.phase2()[k] for k in ("t_sets", "locations")}
    assert run(sw, "sets") == 0
    assert {k: sw.phase2()[k] for k in before} == before and not sw.events("stop")
    for key, field, value in (("t_sets", "timing", []), ("locations", "n_locations", 5)):
        whole = sw.log()
        sw.edit("public", lambda data: data["phase2"][key].__setitem__(field, value))
        assert stopped(sw, "resume_mismatch", "sets")["key"] == [key]
        sw.put(whole)


def test_sets_goes_on_under_another_environment(gw, monkeypatch):
    """Interrupted between its two records, then a macOS update: the record keeps the environment of its own run."""
    real, env = xp2run.Phase2Log.write_once, xp2run.run_environment
    assert run(gw, "check") == 0

    def broken(self, key, rec, **k):
        if tuple(key) == ("locations",):
            raise KeyboardInterrupt
        return real(self, key, rec, **k)
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", broken)
    assert run(gw, "sets") == 3 and "locations" not in gw.phase2()
    first = gw.phase2()["t_sets"]
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", real)
    monkeypatch.setattr(xp2run, "run_environment", lambda: {**env(), "macos": "another build"})
    assert run(gw, "sets") == 0 and gw.phase2()["t_sets"] == first and "locations" in gw.phase2()


# ------------------------------------------------------------------ pass-t


def test_pass_t_writes_the_caches_of_a_direct_computation(dw, worlds):
    sec = dw.phase2()
    assert set(sec["pass_t"]) == set(dw.t)
    assert {p.name for p in (dw.proj / "cache").iterdir()} == {p.name for p in (worlds["g0x"].proj / "cache").iterdir()
                                                               } | {"xview3_t", "xview3_dcells"}
    for i, sid in enumerate(dw.t):
        tc = direct(dw, sid)
        built, rec = xp2cache.pass_t_caches(tc), sec["pass_t"][sid]
        folder = dw.proj / "cache" / "xview3_t" / sid
        assert {p.name for p in folder.iterdir()} == {f"{k}.npz" for k in T_KINDS} and len(built) == 10
        for k, c in built.items():
            got = xrun.read_cache_npz(folder / f"{k}.npz")
            assert same(got, c), (sid, k)
            prov = got[1]["provenance"]
            assert set(prov["modules"]) == set(xp2run.P2_PRODUCERS) and prov[GATE] == rec[GATE]
            assert rec["caches"][k] == {"path": f"cache/xview3_t/{sid}/{k}.npz",
                                        "sha256": p1._sha256(folder / f"{k}.npz")}
        assert (rec["scene"], rec["t_index"], rec["generation"]) == (sid, i, 0)
        assert rec["cx3"] is (i == 1) and rec["cx3_reason"] == ("missing" if i == 1 else None)
        assert rec["official_status"] == ("unavailable" if i == 1 else "used")
        assert rec["n_cells"] == 4 and rec["n_units"] == int(tc.validity.unit_mask.sum()) == (3 if i == 2 else 4)
        assert rec["land_blocks_V1"] == int(tc.mask.n_land) > 0
        assert rec["item8_masks"] == xrun.jsonable(built["landmask"][1]["item8_masks"])
        assert rec["item7"] == {"state": "decided", "compared": True}
        assert rec["region"] == sec["locations"]["region_of"][sid]
        assert rec["footprint"] == sec["locations"]["footprint_of"][sid]
        assert rec["member"] == xrun.jsonable(xp1cache.member_entry(sid, True, contours(), tc.geom))
        assert rec["seconds"] >= 0 and set(rec["disk"]) == {"start", "pre_write"}
        assert set(rec["disk"]["pre_write"]) == set(xp2cache.T_SCENE_KINDS)
        assert rec["disk"]["start"]["planned_bytes"] == 3 * x_phase2.PASS_T_SCENE_PLANNED
        done = sec["t_item8_completion"][sid]
        assert done["passed"] is True and done["counts"] == xphase2.t_item8_completion(
            sid, built["landmask"], tc.validity.unit_mask, tc.cells[800].ak, tc.cells[800].no_sea,
            generation=0)["counts"]


def test_pass_t_uses_v1_alone_once_per_scene_and_the_strip_check_on_the_first_scene(sw, monkeypatch):
    seen, real = [], xmask.land_mask_v4
    strips, seconds, compute = [], {}, xp2cache.pass_t_compute

    def spy(files, infos, geom, *a, **k):
        strips.append((geom.scene_id, k["strip"], k["vv_only"]))
        out = compute(files, infos, geom, *a, **k)
        seconds[geom.scene_id] = dict.fromkeys(out.seconds, 0.25)  # exact sums
        return out._replace(seconds=seconds[geom.scene_id])
    monkeypatch.setattr(xmask, "land_mask_v4", lambda A, N, v, *a, **k: (seen.append(v), real(A, N, v, *a, **k))[1])
    monkeypatch.setattr(xp2cache, "pass_t_compute", spy)
    assert pass_t(sw) == 0
    monkeypatch.setattr(xp2cache, "pass_t_compute", compute)
    assert {s: r["seconds"] for s, r in sw.phase2()["pass_t"].items()} == {
        s: 0.25 * len(x) for s, x in seconds.items()} and all(len(x) > 1 for x in seconds.values())  # every stage
    assert seen == ["V1"] * 3 and strips == [(s, s == sw.t[0], False) for s in sw.t]  # in T order
    (ev,) = sw.events("strip_check")
    tc = direct(sw, sw.t[0], strip=True)
    want = xphase1.strip_check(tc.bmax, tc.strip_bmax, strip_rows=xp2cache.STRIP_CHECK_ROWS)
    assert ev["scene"] == sw.t[0] and {k: ev[k] for k in want} == xrun.jsonable(want)
    assert ev["strip_rows"] == [1600, 800] and ev[GATE] == p1._sha256(sw.proj / x_phase2.GATE_REPORT_REL)


def test_a_strip_check_above_its_threshold_is_logged_and_never_a_stop(sw, monkeypatch, capsys):
    real = xphase1.strip_check
    monkeypatch.setattr(xphase1, "strip_check", lambda *a, **k: {**real(*a, **k),
                                                                 "possible_implementation_error": True})
    assert pass_t(sw) == 0 and len(sw.phase2()["pass_t"]) == 3
    assert "log only" in capsys.readouterr().out and not sw.events("stop")


def test_pass_t_logs_the_members_it_read_from_the_bound_archive(dw):
    (ev,) = dw.events("member_log")
    assert ev["step"] == "pass-t" and ev["sha256"] == p1._sha256(dw.shoreline) and ev["archive"] == "public.tar.gz"
    n = len(contours()[0])
    assert ev["scenes"] == [{"scene": s, "present": True, "n_contours": 1, "n_vertices": n} for s in dw.t]
    assert ev["n_missing"] == 0


def pending7(w, sid):
    edit_item(w, "public", sid, 7, lambda r: r.update(passed=None, consequence="pending"))


def unexpected7(w, sid):
    edit_item(w, "public", sid, 7, lambda r: r.update(passed=True, consequence="C-X3"))


def other7(w, sid):
    def fn(r):
        r["details"]["bathy_epsg"] = 32699
    edit_item(w, "public", sid, 7, fn)


def set8(field, value):
    def change(w, sid):
        edit_item(w, "public", sid, 8, lambda r: r["details"].__setitem__(field, value))
    return change


def counts8(w, sid):
    edit_item(w, "public", sid, 8, lambda r: r["details"]["counts"].__setitem__("n_floor", -1))


def region8(w, sid):
    """The record of sets agrees with the raster, the log of G0-X does not."""
    edit_item(w, "public", sid, 8, lambda r: r["details"].__setitem__("region", "Gulf of Guinea"))


def footprint8(w, sid):
    edit_item(w, "public", sid, 8, lambda r: r["details"]["footprint"].__setitem__(0, 1.0))


def locations_footprint(w, sid):
    w.edit("public", lambda data: data["phase2"]["locations"]["footprint_of"][sid].__setitem__(0, 1.0))


def locations_region(w, sid):
    w.edit("public", lambda data: data["phase2"]["locations"]["region_of"].__setitem__(sid, "Iceland"))


@pytest.mark.parametrize("damage, reason", [
    (counts8, "item8_value_counts"), (set8("n_units", 3), "item8_units"), (set8("n_cells", 5), "item8_grid"),
    (region8, "item8_footprint_region"), (footprint8, "item8_footprint_region"),
    (locations_footprint, "item8_footprint_region"), (locations_region, "item8_footprint_region"),
    (pending7, "item7_state"), (unexpected7, "item7_state"), (other7, "item7")],
    ids=lambda x: getattr(x, "__name__", x))
def test_every_difference_from_g0x_or_the_locations_stops_before_a_write(sw, monkeypatch, damage, reason):
    """The first scene of T differs: a stop with nothing written for it, before the decode where the headers or the log
    show it."""
    sid = sw.t[0]
    damage(sw, sid)
    if reason in ("item8_grid", "item7_state"):
        monkeypatch.setattr(xview3, "decode_scene", lambda *a, **k: pytest.fail("the scene was decoded"))
    rec = stopped(sw, reason, *shoreline_argv(sw), scene=sid, new=["member_log"])
    assert sid in rec["message"]


@pytest.mark.parametrize("damage", [truncated, folder_gone, no_vh, no_header])
def test_a_raster_that_cannot_be_read_stops_pass_t_with_the_way_out(sw, damage):
    sid = sw.t[0]
    scenes = sw.root / "public"
    real = scenes.resolve()
    scenes.unlink()
    shutil.copytree(real, scenes)
    damage(sw, sid)
    rec = stopped(sw, "raster_counts", *shoreline_argv(sw), scene=sid, new=["member_log"])
    assert f"check --rasters --scene {sid}" in rec["message"] and str(sw.base) not in json.dumps(rec)


def test_a_broken_small_raster_has_its_own_way_out(sw):
    """check --rasters decodes VV and VH alone, so the pixels of bathymetry.tif are not its matter: the stop of pass-t
    says how the failing entry for the re-stream comes about."""
    sid, scenes = sw.t[0], sw.root / "public"
    real = scenes.resolve()
    scenes.unlink()
    shutil.copytree(real, scenes)
    p = raster(sw, sid, "bathymetry")
    with open(p, "r+b") as f:
        f.truncate(p.stat().st_size * 6 // 10)
    rec = stopped(sw, "raster_counts", *shoreline_argv(sw), scene=sid, new=["member_log"])
    assert "check --rasters decodes VV and VH alone" in rec["message"]
    assert "move the scene folder away and run it then" in rec["message"]
    release_last(sw)
    check = ["check", "--rasters", "--scene", sid]
    assert run(sw, *check) == 0
    folder_gone(sw, sid)
    stopped(sw, "raster_counts", *check, scene=sid, new=["t_raster_check"])
    assert sw.events("t_raster_check")[-1]["scenes"][0]["differences"] == ["folder missing"]


@pytest.mark.parametrize("error, reason", [
    (xmask.CrsUndecided("no EPSG code"), "item7_crs_undecided"),
    (ValueError("G0-X item 7 stops: the raster is not finite"), "item7_stops")], ids=["crs", "stops"])
def test_the_two_item7_stops_of_the_computation(sw, monkeypatch, error, reason):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(xp2cache, "pass_t_compute", fail)
    assert "entry 21" in stopped(sw, reason, *shoreline_argv(sw), scene=sw.t[0], new=["member_log"])["message"]


def test_a_rail_refusal_and_another_value_error_of_the_computation_are_no_stops(sw, monkeypatch):
    for error, code in ((ValueError("a bug"), 3), (xroot.DataAccessRefused("outside the data root"), 2)):
        def fail(*a, **k):
            raise error
        monkeypatch.setattr(xp2cache, "pass_t_compute", fail)
        assert pass_t(sw) == code and not sw.events("stop") and "pass_t" not in sw.phase2()


def test_an_item8_completion_that_does_not_hold_is_a_stop(sw, monkeypatch):
    def fail(*a, **k):
        raise ValueError("the V1 record fails")
    monkeypatch.setattr(xphase2, "t_item8_completion", fail)
    stopped(sw, "item8_units", *shoreline_argv(sw), scene=sw.t[0], new=["member_log"])


def test_a_missing_member_is_a_stop(sw, monkeypatch):
    """D1: no T scene loses its land mask without the author knowing."""
    sid = sw.t[0]
    xs.write_shoreline_archive(sw.shoreline, {s: contours() for s in sw.order if s != sid})
    monkeypatch.setitem(sw.sha1, "shoreline", hashlib.sha1(sw.shoreline.read_bytes()).hexdigest())
    assert x_g0x.run_hash(sw.shoreline, "shoreline", "public", gate=xroot.synthetic_gate(sw.root, purpose="hash"),
                          log_path=x_holds.default_log("public"))[0] == 0
    rec = stopped(sw, "shoreline_member_missing", *shoreline_argv(sw), scene=sid, new=["member_log"])
    assert f"{sid}_shoreline.npy" in rec["message"] and sw.events("member_log")[0]["n_missing"] == 1


def test_only_the_archive_of_item9_is_read(sw, monkeypatch, capsys):
    """DEC22 item 13: another file, another content or no passing record is a refusal before the file is parsed."""
    monkeypatch.setattr(xview3, "read_contour_members", lambda *a, **k: pytest.fail("the archive was parsed"))
    refused(sw, capsys, "--shoreline (the public shoreline archive", "pass-t")
    other = sw.shoreline.with_name("other.tar.gz")
    shutil.copy(sw.shoreline, other)
    refused(sw, capsys, "other.tar.gz", "pass-t", "--shoreline", other)
    refused(sw, capsys, "outside", "pass-t", "--shoreline", shutil.copy(sw.shoreline, sw.base / "public.tar.gz"))
    saved = sw.shoreline.read_bytes()
    sw.shoreline.write_bytes(saved + b"\0")
    refused(sw, capsys, "SHA-256", "pass-t", "--shoreline", sw.shoreline)
    sw.shoreline.write_bytes(saved)
    sw.edit("public", lambda data: data["g0x"]["files"].pop("shoreline/public"))
    refused(sw, capsys, "item 9", "pass-t", "--shoreline", sw.shoreline)


@pytest.mark.parametrize("change, text", [
    (lambda p: p.write_bytes(p.read_bytes() + b"\0"), "has SHA-256"), (Path.unlink, "is missing"),
    (lambda p: p.chmod(0), "cannot be read (PermissionError)"),
    (lambda p: os.symlink(p.rename(p.with_name("moved")), p), "is not a regular file")],
    ids=["content", "gone", "unreadable", "link"])
def test_an_archive_that_changes_while_it_is_read_is_a_stop(sw, monkeypatch, change, text):
    real = xview3.read_contour_members

    def changed(path, *a, **k):
        out = real(path, *a, **k)
        change(path)
        return out
    monkeypatch.setattr(xview3, "read_contour_members", changed)
    rec = stopped(sw, "item9", *shoreline_argv(sw))
    assert f"changed while it was read (the public shoreline archive {sw.shoreline.name} {text}" in rec["message"]


def test_pass_t_reads_a_data_root_that_every_rail_but_the_gate_refuses(sw):
    """20 Dec 2026: on the real data pass-t was refused by the rail behind xrun.sha256_file, on the shoreline archive
    that the gate had admitted. The data root of every world here counts as the real one (``counts_as_real``)."""
    for fn in (xroot.refuse_real, xrun.guard_path, xrun.sha256_file, xview3.sha256_file):
        with pytest.raises(xroot.DataAccessRefused, match="counts as the real one"):
            fn(sw.shoreline)
    with pytest.raises(xroot.DataAccessRefused, match="the real xView3 data root"):
        xroot.refuse_real(xroot.REAL_DATA_ROOT / "shoreline")
    assert pass_t(sw) == 0 and set(sw.phase2()["pass_t"]) == set(sw.t)
    (rec,) = sw.events("member_log")
    assert (rec["archive"], rec["sha256"]) == (sw.shoreline.name, p1._sha256(sw.shoreline))


@pytest.mark.parametrize("c1, vv_only", [({"kind": "c1", "consequence": "C1", "passed": False}, True), (None, False),
                                         ({"kind": "c1"}, False)], ids=["in force", "no record", "no consequence"])
def test_c1_in_force_or_not_recorded_stops_before_anything_is_decoded(sw, monkeypatch, c1, vv_only):
    def fn(data):
        data["phase1"].pop("c1")
        if c1 is not None:
            data["phase1"]["c1"] = c1
    sw.edit("validation", fn)
    for name in ("read_headers", "decode_scene", "read_contour_members"):
        monkeypatch.setattr(xview3, name, lambda *a, **k: pytest.fail("T data was read"))
    stopped(sw, "c1_in_force", *shoreline_argv(sw))
    assert run(sw, "check") == 0
    assert sw.events("p2_preconditions")[-1]["c1"] == {"in_force": True, "vv_only": vv_only}


def test_a_t_that_changed_since_sets_is_a_stop(sw):
    sw.edit("public", lambda data: data["phase2"]["t_sets"].__setitem__("T_order", sw.t[::-1]))
    rec = stopped(sw, "t_sets_disagree", *shoreline_argv(sw))
    assert (rec["record"], rec["now"]) == (sw.t[::-1], sw.t)
    xp2run.Phase2Log().release(len(sw.phase2()["events"]) - 1, reason="r", fix="deviations:31")
    sw.edit("public", lambda data: data["phase2"]["t_sets"].update(T_order=sw.t, T_end="public order exhausted"))
    stopped(sw, "t_sets_disagree", *shoreline_argv(sw))


def test_pass_t_needs_check_and_sets(gw, capsys):
    refused(gw, capsys, "run x_phase2.py sets first", *shoreline_argv(gw))
    refused(gw, capsys, "run x_phase2.py check first", "d-cells")
    assert run(gw, "check") == 0 and run(gw, "sets") == 0
    whole = gw.log()
    gw.edit("public", lambda data: data["phase2"].pop("locations"))
    refused(gw, capsys, "run x_phase2.py sets first", *shoreline_argv(gw))
    gw.put(whole)
    gw.edit("public", lambda data: data["phase2"].__setitem__("events", []))
    refused(gw, capsys, "run x_phase2.py check first", *shoreline_argv(gw))


SUPER = ("--supersede", "--reason", "a logged fix", "--fix", "deviations:31")
T_KINDS = tcl.STAGE_KINDS[tcl.SEAL_STAGE]  # every cache kind of a T scene
ALL_KINDS = [x for k in T_KINDS for x in ("--kind", k)]


@pytest.mark.parametrize("closed, text", [
    (seal, "the T caches were sealed (phase2 event {})"), (read_labels, "the public labels were read"),
    (lambda w: add_event(w, "t_rerun", generation=1, trigger="crs", fix="deviations:31"), "generation 1 was opened")],
    ids=["sealed", "labels", "rerun"])
def test_no_cache_is_written_once_t_is_closed(dw, capsys, closed, text):
    """After the seal, a label read or a re-run only rerun writes T and D fine-cell caches (QA17): the plain run, one
    with work left to do and the recompute mode are refused."""
    text = text.format(closed(dw))
    add_gate(dw)
    for argv in (shoreline_argv(dw), ["d-cells"], shoreline_argv(dw, "--scene", dw.t[1], *SUPER),
                 ["d-cells", "--scene", dw.d[0], *SUPER], *[[cmd] for cmd in INFER],
                 *[[cmd, "--scene", dw.t[1], *SUPER] for cmd in INFER]):
        refused(dw, capsys, text, *argv)
    assert run(dw, "check") == 0  # the read-only steps go on


def test_a_phase2_section_out_of_form_is_a_refusal(dw, capsys):
    add_event(dw, "t_rerun", generation="1")
    refused(dw, capsys, "not in the expected form", "d-cells")


# ------------------------------------------------------------------ interruption, resume, disk


def cache_files(w: World, rel: str = "cache/xview3_t") -> dict:
    return {str(p.relative_to(w.proj)): p1._sha256(p) for p in sorted((w.proj / rel).rglob("*.npz"))}


def without_learned(w: World, rel: str = "cache/xview3_t") -> dict:
    """The cache files of pass-t or d-cells alone."""
    return {n: sha for n, sha in cache_files(w, rel).items() if Path(n).stem not in xp2infer.INFER_KINDS}


def records_of(w: World, *groups: str) -> dict:
    return {g: {s: xp2run.strip_volatile(r) for s, r in w.phase2()[g].items()} for g in groups}


@pytest.mark.parametrize("at", [0, 4, 10, 14])
@pytest.mark.parametrize("how", [KeyboardInterrupt, RuntimeError])
def test_pass_t_resumes_after_an_interruption_in_or_between_scenes(sw, worlds, monkeypatch, at, how):
    """Interrupted before the cache number ``at`` (0 and 10: between scenes; 4 and 14: in the middle of one): exit 3
    with its record, every scene either complete or without a record; the next run ends as one without interruption."""
    real, n = xrun.write_cache_npz, []

    def broken(*a, **k):
        if len(n) == at:
            raise how("power cut")
        n.append(a[0])
        return real(*a, **k)
    monkeypatch.setattr(xrun, "write_cache_npz", broken)
    assert pass_t(sw) == 3
    kind = "interrupted" if how is KeyboardInterrupt else "internal_error"
    assert sw.phase2()["events"][-1]["kind"] == kind and xp2run.Phase2Log().open_holds() == []
    assert list(sw.phase2().get("pass_t") or {}) == sw.t[:at // 10] and len(cache_files(sw)) == at
    first = cache_files(sw)
    monkeypatch.setattr(xrun, "write_cache_npz", real)
    assert pass_t(sw) == 0
    assert first.items() <= cache_files(sw).items() and cache_files(sw) == without_learned(worlds["done"])
    groups = ("pass_t", "t_item8_completion")
    assert records_of(sw, *groups) == records_of(worlds["done"], *groups)
    assert len(sw.events("strip_check")) == 1


def test_a_scene_interrupted_before_its_last_record_resumes(sw, worlds, monkeypatch):
    real = xp2run.Phase2Log.write_once

    def broken(self, key, rec, **k):
        if tuple(key) == ("pass_t", sw.t[1]):
            raise KeyboardInterrupt
        return real(self, key, rec, **k)
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", broken)
    assert pass_t(sw) == 3
    assert set(sw.phase2()["t_item8_completion"]) == set(sw.t[:2]) and list(sw.phase2()["pass_t"]) == sw.t[:1]
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", real)
    whole = sw.log()
    sw.edit("public", lambda data: data["phase2"]["t_item8_completion"][sw.t[1]]["counts"].__setitem__("n_land", -1))
    rec = stopped(sw, "resume_mismatch", *shoreline_argv(sw), scene=sw.t[1], new=["member_log"])
    assert rec["key"] == ["t_item8_completion", sw.t[1]]
    sw.put(whole)
    assert pass_t(sw) == 0 and cache_files(sw) == without_learned(worlds["done"])


def test_the_strip_check_is_logged_before_the_record_of_its_scene(sw, monkeypatch):
    """The other way round, an interruption between the two would lose it for good."""
    real = xp2run.Phase2Log.write_once

    def broken(self, key, rec, **k):
        if tuple(key) == ("pass_t", sw.t[0]):
            raise KeyboardInterrupt
        return real(self, key, rec, **k)
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", broken)
    assert pass_t(sw) == 3 and "pass_t" not in sw.phase2()
    (ev,) = sw.events("strip_check")
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", real)
    assert pass_t(sw) == 0 and sw.events("strip_check") == [ev]


def test_a_different_file_of_an_interrupted_scene_is_a_refusal(sw, capsys):
    """Write-once: a file that differs from the recomputation is never replaced without the recompute mode, which also
    ends a scene that an interrupted run of an older gate report left half written."""
    p = sw.path(tcl.t_cache_path(sw.t[0], "validity"))
    p1._write(p, b"another file")
    assert pass_t(sw) == 2 and p.read_bytes() == b"another file" and "pass_t" not in sw.phase2()
    assert f"{sw.t[0]}: cache file validity.npz" in capsys.readouterr().err  # the scene of the recompute command
    assert pass_t(sw, "--scene", sw.t[0], *SUPER) == 0
    assert [e["file"] for e in sw.events("supersede")] == [
        tcl.t_cache_path(sw.t[0], k) for k in ("geometry", "validity")]
    assert list(sw.phase2()["pass_t"]) == sw.t[:1]


def test_a_second_run_does_nothing(dw):
    caches, sec = tree(dw.proj / "cache"), dw.phase2()
    (dw.root / "public").unlink()  # not even a T scene folder is needed
    (dw.root / "public").mkdir()
    assert pass_t(dw) == 0 and run(dw, "d-cells") == 0
    now = dw.phase2()
    assert tree(dw.proj / "cache") == caches
    assert {k: v for k, v in now.items() if k != "updated_utc"} == {k: v for k, v in sec.items() if k != "updated_utc"}


def test_code_that_changes_while_a_step_runs_makes_no_cache(sw, monkeypatch, capsys):
    """The provenance names the files on disk, the process runs what it imported: nothing is written once the two
    differ, and the recompute mode moves nothing."""
    own_code(sw)
    real = xp2cache.pass_t_compute

    def edited(files, infos, geom, *a, **k):
        if geom.scene_id == sw.t[1]:
            change(sw, XP2CACHE)
        return real(files, infos, geom, *a, **k)
    monkeypatch.setattr(xp2cache, "pass_t_compute", edited)
    assert pass_t(sw) == 2
    assert f"{XP2CACHE} changed while this step ran" in capsys.readouterr().err
    assert list(sw.phase2()["pass_t"]) == sw.t[:1] and len(cache_files(sw)) == 10 and not sw.events("stop")
    monkeypatch.setattr(xp2cache, "pass_t_compute", real)
    assert pass_t(sw) == 0
    monkeypatch.setattr(xp2cache, "pass_t_compute", edited)
    add_gate(sw)
    caches = tree(sw.proj / "cache", sw.base / "Trash")
    assert pass_t(sw, "--scene", sw.t[1], *SUPER) == 2 and sw.events("supersede") == []
    assert tree(sw.proj / "cache", sw.base / "Trash") == caches


@pytest.mark.parametrize("cmd, kinds, left", [("pass-t", 10, {"pass_t": 1}), ("d-cells", 2, {"d_cells": 1})])
def test_a_full_disk_pauses_and_the_next_run_goes_on(sw, worlds, monkeypatch, cmd, kinds, left):
    """Rule section 1: below 63 GiB at the start or 60 GiB before a file, exit 3 with a disk_pause event, never a stop
    and never a cut of T."""
    argv = shoreline_argv(sw) if cmd == "pass-t" else [cmd]
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 62 * GiB)
    assert run(sw, *argv) == 3
    (ev,) = sw.events("disk_pause")
    planned = {"pass-t": 3 * x_phase2.PASS_T_SCENE_PLANNED, "d-cells": 2 * x_phase2.D_CELLS_SCENE_PLANNED}[cmd]
    assert (ev["guard"], ev["step"], ev["planned_bytes"]) == ("start", cmd, planned)
    assert {"power", "peak_rss_bytes", ENV} <= set(ev)
    calls = []

    def filling(p):
        calls.append(p)
        return 100 * GiB if len(calls) <= 1 + kinds + 1 else 59 * GiB  # the start, one scene and one file
    monkeypatch.setattr(xrun, "FREE_DISK_READER", filling)
    assert run(sw, *argv) == 3
    ev = sw.events("disk_pause")[-1]
    assert ev["guard"] == "pre_write" and ev["step"].startswith(f"{cmd} ") and not sw.events("stop")
    (group, n), = left.items()
    assert len(sw.phase2()[group]) == n
    rel = {"pass-t": "cache/xview3_t", "d-cells": "cache/xview3_dcells"}[cmd]
    assert len(cache_files(sw, rel)) == kinds + 1
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    assert run(sw, *argv) == 0 and cache_files(sw, rel) == without_learned(worlds["done"], rel)


# ------------------------------------------------------------------ the single-scene recompute mode (A7)


@pytest.mark.parametrize("cmd", ["pass-t", "d-cells", *INFER])
def test_the_recompute_mode_needs_its_four_options_and_a_new_gate_report(dw, capsys, cmd):
    head = shoreline_argv(dw) if cmd == "pass-t" else [cmd]
    sid, other = (dw.t[0], dw.d[0]) if cmd != "d-cells" else (dw.d[0], dw.t[0])
    for part in (["--scene", sid], ["--supersede"], ["--reason", "r"], ["--fix", "f"], ["--scene", sid, *SUPER[:3]],
                 ["--scene", sid, "--supersede", "--fix", "deviations:31"], ["--scene", sid, *SUPER[1:]], SUPER):
        refused(dw, capsys, "together (A7)", *head, *part)
    refused(dw, capsys, f"--scene {sid[:-2]}", *head, "--scene", sid[:-2], *SUPER)
    refused(dw, capsys, "is not a scene of", *head, "--scene", other, *SUPER)
    refused(dw, capsys, "the gate report is unchanged", *head, "--scene", sid, *SUPER)
    add_gate(dw)
    refused(dw, capsys, "reason", *head, "--scene", sid, "--supersede", "--reason", " ", "--fix", "deviations:31")


def test_pass_t_supersedes_one_scene_after_a_logged_fix(dw):
    sid, kinds = dw.t[1], xp2cache.T_SCENE_KINDS
    old, before, n = dw.phase2(), cache_files(dw), len(dw.phase2()["events"])
    gate = add_gate(dw)
    assert pass_t(dw, "--scene", sid, *SUPER) == 0
    sec, after = dw.phase2(), cache_files(dw)
    ev = sec["events"][n:]
    assert [e["kind"] for e in ev if e["kind"] == "supersede"] == ["supersede"] * 10
    for k, e in zip(kinds, [e for e in ev if e["kind"] == "supersede"]):
        name = tcl.t_cache_path(sid, k)
        assert (e["file"], e["scene"], e["old_sha256"]) == (name, sid, before[name])
        assert (e["reason"], e["fix"]) == ("a logged fix", "deviations:31")
        assert p1._sha256(dw.base / "Trash" / e["moved_to"].split("/", 1)[1]) == before[name]
    assert {k for k in after if after[k] != before[k]} == {tcl.t_cache_path(sid, k) for k in kinds}  # its gate SHA
    for g in ("pass_t", "t_item8_completion"):
        assert sec[g][sid][GATE] == gate and {s: r for s, r in sec[g].items() if s != sid} == {
            s: r for s, r in old[g].items() if s != sid}
    assert "strip_check" not in [e["kind"] for e in ev]
    for k in kinds:
        assert same(xrun.read_cache_npz(dw.path(tcl.t_cache_path(sid, k))),
                    xrun.read_cache_npz(dw.base / "Trash" / [e for e in ev if e.get("file") == tcl.t_cache_path(
                        sid, k)][0]["moved_to"].split("/", 1)[1]))


@pytest.mark.parametrize("group, gone", [("pass_t", False), ("pass_t", True), ("d_cells", False), ("scls_t", True),
                                         ("det_t", False), ("sdet_t", False)])
def test_a_cache_damaged_before_the_seal_is_made_again_after_a_new_gate_run(dw, capsys, group, gone):
    """No code changed and there is no copy yet: the recompute mode is the one way on. It asks for a gate report of its
    own (A6), so the tests run once more; the refusal names that way and that the author comes first."""
    w = dw
    sid = (w.d if group == "d_cells" else w.t)[1]
    kind = {"pass_t": "bmax"}.get(group, tcl.GROUP_KINDS[group][0])
    p = w.path(x_phase2.GROUPS[group][2](sid, kind, 0))
    good = p.read_bytes()
    p.rename(w.base / "gone.npz") if gone else p.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    assert run(w, *VERIFY) == 4
    release_last(w)
    argv = shoreline_argv(w) if group == "pass_t" else [{"d_cells": "d-cells", "scls_t": "scls-t", "det_t": "detect-t",
                                                         "sdet_t": "sdet-t"}[group]]
    assert run(w, *argv) == 0 and run(w, *VERIFY) == 4  # the plain command looks at the records alone
    release_last(w)
    argv += ["--scene", sid, *SUPER]
    refused(w, capsys, "a cache damaged on disk while no code changed: ask the author", *argv)
    add_gate(w)
    assert run(w, *argv) == 0, capsys.readouterr()
    assert run(w, *VERIFY) == 0, capsys.readouterr()


def test_an_interrupted_recompute_is_ended_by_the_same_command(dw, monkeypatch):
    sid, gate, real = dw.t[0], add_gate(dw), xp2run.Phase2Log.write_once

    def broken(self, key, rec, **k):
        if tuple(key) == ("pass_t", sid):
            raise KeyboardInterrupt
        return real(self, key, rec, **k)
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", broken)
    assert pass_t(dw, "--scene", sid, *SUPER) == 3
    assert dw.phase2()["t_item8_completion"][sid][GATE] == gate != dw.phase2()["pass_t"][sid][GATE]
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", real)
    assert pass_t(dw, "--scene", sid, *SUPER) == 0
    rec = dw.phase2()["pass_t"][sid]
    assert rec[GATE] == gate == dw.phase2()["t_item8_completion"][sid][GATE]
    assert {k: c["sha256"] for k, c in rec["caches"].items()} == {
        k: p1._sha256(dw.path(tcl.t_cache_path(sid, k))) for k in xp2cache.T_SCENE_KINDS}


def test_d_cells_supersedes_one_scene_after_a_logged_fix(dw):
    sid = dw.d[1]
    before, gate = cache_files(dw, "cache/xview3_dcells"), add_gate(dw)
    assert run(dw, "d-cells", "--scene", sid, *SUPER) == 0
    assert [e["file"] for e in dw.events("supersede")] == [tcl.d_cells_path(sid, k) for k in FINE]
    after = cache_files(dw, "cache/xview3_dcells")
    assert {k for k in after if after[k] != before[k]} == {tcl.d_cells_path(sid, k) for k in FINE}
    assert dw.phase2()["d_cells"][sid][GATE] == gate != dw.phase2()["d_cells"][dw.d[0]][GATE]
    add_gate(dw, 3)
    shutil.move(dw.path(tcl.d_cells_path(sid, FINE[0])).parent, dw.base / "moved")  # a folder that is gone is made anew
    assert run(dw, "d-cells", "--scene", sid, *SUPER) == 0 and len(dw.events("supersede")) == len(FINE)


@pytest.mark.parametrize("cmd", ["pass-t", "d-cells", *INFER])
def test_the_recompute_mode_names_the_folder_that_a_half_seal_left_read_only(dw, monkeypatch, capsys, cmd):
    """A seal-t that ended between its mode changes and its record: seal-t goes on, or the author gives the folder its
    write bit back. Nothing is decoded and nothing moved before that."""
    argv, sid, root = {"pass-t": (shoreline_argv(dw), dw.t[1], "cache/xview3_t"),
                       "d-cells": (["d-cells"], dw.d[1], "cache/xview3_dcells")}.get(
                           cmd, ([cmd], dw.t[1], "cache/xview3_t"))
    own_code(dw)
    assert run(dw, *VERIFY) == 0
    real = xrun.make_read_only

    def broken(path, **k):
        if Path(path) == dw.path("cache/xview3_dcells"):  # the last one
            raise KeyboardInterrupt
        return real(path, **k)
    monkeypatch.setattr(xrun, "make_read_only", broken)
    assert run(dw, "seal-t") == 3 and dw.events("t_read_only") == []
    fixed(dw, XP2CACHE)
    argv = [*argv, "--scene", sid, *SUPER]
    with monkeypatch.context() as mp:
        for mod, name in ((xview3, "decode_scene"), (xp2cache, "d_cells_compute")):
            mp.setattr(mod, name, lambda *a, **k: pytest.fail("computed"))
        refused(dw, capsys, f"{root}/{sid} is read-only: a seal-t ended before its record", *argv)
    dw.path(f"{root}/{sid}").chmod(0o755)
    assert run(dw, *argv) == 0, capsys.readouterr()


@pytest.mark.parametrize("field, value", [("cx3", True), ("cx3_reason", "misaligned"), ("official_status", "other")])
def test_a_recompute_that_changes_the_c_x3_state_stops_with_nothing_moved(dw, field, value):
    sid, trash = dw.t[0], tree(dw.base / "Trash")
    dw.edit("public", lambda data: data["phase2"]["pass_t"][sid].__setitem__(field, value))
    add_gate(dw)
    rec = stopped(dw, "changed_on_rerun", *shoreline_argv(dw, "--scene", sid, *SUPER), scene=sid, new=["member_log"])
    assert rec["fields"] == [field] and rec["previous"] == {field: value} != rec["new"]
    assert tree(dw.base / "Trash") == trash


# ------------------------------------------------------------------ d-cells


def test_d_cells_equal_the_cells_of_the_rasters_and_leave_phase_1_alone(dw, worlds, tmp_path):
    """QA18: from the sealed caches alone (D has no raster), equal to S-CFAR on the rasters with V1."""
    phase1 = [tree(x.proj / "cache" / "xview3") for x in (worlds["g0x"], dw)]
    names = [{os.path.relpath(k, x.proj): v for k, v in t.items()} for x, t in zip((worlds["g0x"], dw), phase1)]
    assert names[0] == names[1] and names[0]
    root = tmp_path / "rasters"
    root.mkdir()
    os.symlink((worlds["g0x"].base / "removed_D"), root / "validation", target_is_directory=True)
    gate = xroot.synthetic_gate(root)
    for sid in dw.d:
        files = xview3.locate_scene(root, "validation", sid, gate=gate)
        infos = xview3.read_headers(files, gate=gate)
        geom = xview3.scene_geometry(infos["vv"], sid, "validation")
        dec = xview3.decode_scene(files, infos, gate=gate, **xp1cache.DECODE_KWARGS)
        val = xp1cache.scene_validity(dec, geom)
        L, bmax = xp1cache.scene_masks(dec, val, geom)["V1"].L, xp1cache.scene_bmax(dec, geom)
        rec = dw.phase2()["d_cells"][sid]
        check_fields(rec)
        shas = {k: p1._sha256(dw.path(xphase1.scene_cache_name(sid, k))) for k in xp2cache.D_CELL_INPUT_KINDS}
        assert rec["inputs"] == shas and rec["anchor_check"] == {"ok": True, "verification_index": 0}
        for cell, kind in zip((400, 160), FINE):
            cf = xcfar.cfar_cells(bmax, L, val.N, geom, cell)
            got = xrun.read_cache_npz(dw.path(tcl.d_cells_path(sid, kind)))
            assert same(got, xp2cache.fine_cells_cache(geom, cf, cell=cell, inputs=shas))
            assert set(got[1]["provenance"]["modules"]) == set(xp2run.P2_PRODUCERS)
            assert rec["caches"][kind] == {"path": f"cache/xview3_dcells/{sid}/{kind}.npz",
                                           "sha256": p1._sha256(dw.path(tcl.d_cells_path(sid, kind)))}


def replace_cache(w: World, sid: str, kind: str, fn, *, verified: bool = True, recorded: bool = True) -> str:
    """A sealed phase-1 cache written again after ``fn(arrays, meta)``, with the verification's and the record's hash
    following on request; returns its name."""
    name = xphase1.scene_cache_name(sid, kind)
    arrays, meta = xrun.read_cache_npz(w.path(name))
    fn(arrays, meta)
    w.path(name).chmod(0o644)
    w.path(name).write_bytes(xp1cache.npz_bytes(arrays, meta))
    w.path(name).chmod(0o444)
    sha = p1._sha256(w.path(name))

    def edit(data):
        if verified:
            data["phase1"]["events"][0]["cache_hashes"]["files"][name] = sha
        if recorded:
            for g in ("pass_a", "pass_b"):
                if kind in data["phase1"][g].get(sid, {}).get("caches", {}):
                    data["phase1"][g][sid]["caches"][kind]["sha256"] = sha
    w.edit("validation", edit)
    return name


@pytest.mark.parametrize("kind", SEALED)
def test_a_sealed_input_that_is_not_the_one_of_its_record_is_a_stop(sw, monkeypatch, kind):
    """The verification of stage all agrees with the file, the pass-A or pass-B record of the scene does not."""
    name = replace_cache(sw, sw.d[0], kind, lambda a, m: m.__setitem__("note", "other"), recorded=False)
    reads, real = [], xphase1.FolderReader.load_npz
    monkeypatch.setattr(xphase1.FolderReader, "load_npz", lambda self, n: (reads.append(n), real(self, n))[1])
    rec = stopped(sw, "phase1_cache_changed", "d-cells", scene=sw.d[0])
    assert rec["file"] == name and name not in reads
    if kind == "geometry":
        xp2run.Phase2Log().release(1, reason="r", fix="deviations:31")
        stopped(sw, "phase1_cache_changed", "sets", scene=sw.d[0])


@pytest.mark.parametrize("gone", [False, True])
def test_a_sealed_input_that_is_not_the_verified_one_is_a_stop(sw, monkeypatch, gone):
    """Both checks stand alone: here the S1 (13) check sees nothing (it is replaced), the scene's own check does."""
    name = replace_cache(sw, sw.d[1], "bmax", lambda a, m: m.__setitem__("note", "other"), verified=False)
    if gone:
        os.rename(sw.path(name), sw.base / "bmax.npz")
    monkeypatch.setattr(x_cachelist, "verification_problems", lambda *a, **k: [])
    assert run(sw, "d-cells") == 4  # the scene before it is done and stays done
    ev = sw.phase2()["events"][-1]
    assert (ev["kind"], ev["reason"], ev["scene"]) == ("stop", "phase1_cache_changed", sw.d[1])
    assert list(sw.phase2()["d_cells"]) == sw.d[:1]


def test_the_anchor_stops_before_anything_is_written(sw):
    def other(arrays, meta):
        k = next(k for k, a in arrays.items() if np.asarray(a).dtype.kind == "f" and np.asarray(a).size)
        arrays[k] = np.asarray(arrays[k]) + 1
    replace_cache(sw, sw.d[0], "cfar_cells", other)
    stopped(sw, "d_cells_anchor", "d-cells", scene=sw.d[0])


# ------------------------------------------------------------------ the calls of rerun (the second half)


def a_context(w: World, *argv) -> "x_phase2.Ctx":
    args = x_phase2._parser().parse_args([str(a) for a in argv])
    ctx = x_phase2._preflight(args, w.proj, xp2run.Phase2Log(), {})
    x_phase2._logs_state(ctx)
    x_phase2._phase1_state(ctx)
    x_phase2._t_complete(ctx)
    return ctx


def test_both_writers_fill_a_later_generation_and_resume_it(dw, monkeypatch):
    seal(dw)
    read_labels(dw)
    add_gate(dw)
    before, old = tree(dw.proj / "cache"), dw.phase2()
    field = {"trigger": "crs", "fix": "deviations:31", "approved": "2026-12-12T00:00:00Z", "reason": "r"}
    ctx = a_context(dw, "rerun", "--trigger", "crs", "--shoreline", dw.shoreline)
    real, n = xrun.write_cache_npz, []

    def broken(*a, **k):
        n.append(a[0])
        if len(n) == 15:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(xrun, "write_cache_npz", broken)
    with pytest.raises(KeyboardInterrupt):
        x_phase2._pass_t(ctx, ctx.args.shoreline, generation=2, rerun=field)
    monkeypatch.setattr(xrun, "write_cache_npz", real)
    assert list(dw.phase2()["pass_t_gen2"]) == dw.t[:1] and list(xp2run.Phase2Log().get("t_item8_completion_gen2")
                                                                 ) == dw.t[:1]
    assert "pass-t done for 3 of 3 T scenes (generation 2)" in x_phase2._pass_t(ctx, ctx.args.shoreline, generation=2,
                                                                                rerun=field)
    assert "d-cells done for 2 of 2 D scenes (generation 2)" in x_phase2._d_cells(ctx, generation=2, rerun=field)
    sec = dw.phase2()
    assert {k: sec[k] for k in old if k not in ("events", "updated_utc")} == {
        k: old[k] for k in old if k not in ("events", "updated_utc")}
    assert before.items() <= tree(dw.proj / "cache").items()
    assert len(dw.events("strip_check")) == 1  # the one of generation 0
    for g, order, kinds, path in (("pass_t", dw.t, xp2cache.T_SCENE_KINDS, tcl.t_cache_path),
                                  ("d_cells", dw.d, FINE, tcl.d_cells_path)):
        assert set(sec[f"{g}_gen2"]) == set(order)
        for sid in order:
            rec = sec[f"{g}_gen2"][sid]
            check_fields(rec, "rerun")
            assert rec["generation"] == 2 and rec["rerun"] == field and rec[GATE] == ctx.gate_sha
            for k in kinds:
                assert rec["caches"][k]["path"] == path(sid, k, 2)
                assert same(xrun.read_cache_npz(dw.path(path(sid, k, 2))), xrun.read_cache_npz(dw.path(path(sid, k))))
    assert set(sec["t_item8_completion_gen2"]) == set(dw.t)
    assert all(r["generation"] == 2 for r in sec["t_item8_completion_gen2"].values())


# ------------------------------------------------------------------ a lost raster after the seal, with the real tools


def moved_away(w: World, sid: str, name: str) -> None:
    shutil.move(w.folder(sid), w.base / name)


@pytest.mark.parametrize("damage", [folder_gone, truncated])
def test_a_lost_raster_is_checked_streamed_again_and_checked_again(dw_own, monkeypatch, server, capsys, damage):
    """The required integration test of INTERFACES.md section 20.6, with the real x_download re-stream and the labels
    run of x_g0x: T complete and sealed, one scene folder gone (or one raster broken)."""
    w, sid = dw_own, dw_own.t[0]
    tool_manifest = json.loads((w.proj / x_draw.MANIFEST_REL).read_text())
    monkeypatch.setattr(x_g0x, "_manifest", lambda: tool_manifest)
    labels = ["labels", "--split", "public", "--root", str(w.root), "--labels", str(w.root / "public.csv")]
    receipt = x_download._parse_utc(ACCEPTED)

    def at(hours: float) -> None:
        now = receipt + timedelta(hours=hours)
        monkeypatch.setattr(x_download, "_now", lambda: now)
        for mod, name in ((xguard, "utc_now"), (xrun, "_utc")):
            monkeypatch.setattr(mod, name, lambda: x_download._utc(now))

    at(1)
    seal(w)
    sealed = tree(w.proj / "cache")
    damage(w, sid)

    at(2)
    check = ["check", "--rasters", "--scene", sid]
    stop = stopped(w, "raster_counts", *check, scene=sid, new=["t_raster_check"])
    entry = w.events("t_raster_check")[-1]["scenes"][0]
    assert entry["ok"] is False and entry["utc"] == x_download._utc(receipt + timedelta(hours=2)) and stop
    if damage is truncated:  # the operator moves the folder away: the downloader streams only a scene without one
        moved_away(w, sid, "broken")

    data = (w.base / "archives" / f"{sid}.tar.gz").read_bytes()
    server.routes[f"/xview3/{sid}.tar.gz"] = ("ok", data)
    lst = p1._write(w.base / "public.txt", tool.make_list([(s, tool_manifest["scenes"][2 + i]["sha1"])
                                                           for i, s in enumerate(P_IDS)], base=tool.local_base(server)))
    (w.root / "validation").mkdir(exist_ok=True)
    stream = ["--list", f"public={lst}", "--manifest", str(w.proj / x_draw.MANIFEST_REL), "--draw",
              str(w.proj / x_draw.DRAW_RECORD_REL), "--dest", str(w.root), "--set", "T", "--restream", sid,
              "--restream-reason", "cache", "--approved"]
    at(4)
    monkeypatch.setattr(x_download, "DEFAULT_TRASH", w.base / "Trash")
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: SimpleNamespace(total=1000 * GiB, used=100 * GiB,
                                                                                  free=900 * GiB))
    early = x_download._utc(receipt + timedelta(hours=1.5))  # not an answer to the failing check
    assert x_download.main([*stream, early], project=w.proj) == 2 and server.hits == []
    approved = x_download._utc(receipt + timedelta(hours=3))
    assert x_download.main([*stream, approved], project=w.proj) == 0, capsys.readouterr()
    assert server.hits == [f"/xview3/{sid}.tar.gz"] and w.folder(sid).is_dir()

    xp2run.Phase2Log().release(len(w.phase2()["events"]) - 1, reason="streamed again", fix="deviations:31")
    for argv in (["check"], *commands(w)):  # the scene is pending
        refused(w, capsys, "streamed again", *argv)
    assert x_g0x.main(labels, project=w.proj) == 4 and sid in capsys.readouterr().out
    states = x_g0x.scene_states(w.root, tool_manifest, gate=xroot.synthetic_gate(w.root))
    guard = xguard.t_state(t_order=w.t, t_end="complete", d_order=w.d, states=states, phase2_section=w.phase2(),
                           public_log=w.log())
    assert guard.pending == [sid] and guard.seal_index is not None  # the outcome guard refuses too

    at(5)
    assert run(w, *check) == 0, capsys.readouterr()
    assert w.events("t_raster_check")[-1]["scenes"][0]["ok"] is True
    assert run(w, "check") == 0  # released
    assert x_g0x.labels_held("public", states, w.order, w.log(), rerun_asked=False) is None
    assert tree(w.proj / "cache") == sealed


# ------------------------------------------------------------------ the second half: helpers


def change(w: World, *modules: str) -> None:
    """A fix of producing modules (in the world's own copy of the code)."""
    for m in modules:
        with open(w.code / m, "a", encoding="utf-8") as f:
            f.write("# a fix\n")


def fixed(w: World, *modules: str, entry: int = 31, gate: int = 2) -> str:
    """A logged fix: the modules changed, a DEVIATIONS entry, the synthetic tests run again; returns the reference."""
    change(w, *modules)
    add_gate(w, gate)
    return gb.add_entry(w.proj, entry)


def phase1_reason(w: World, module: str, *extra: str) -> int:
    """The real x_phase1.py stale-reason."""
    return x_phase1.main(["stale-reason", "--module", module, "--reason", "every output is bit-identical", "--fix",
                          "deviations:31", "--root", str(w.root), *extra], project=w.proj)


def phase1_verify(w: World, mp: pytest.MonkeyPatch) -> int:
    """The real x_phase1.py verify --stage all as far as this small world allows: the hashes, the record, its place in
    the log and the rule on changed producers (A7) are real; the rest of what it reads of a D of 20 scenes and of
    trained models is a stand-in that finds nothing."""
    args = w.log("validation")["phase1"]["events"][0]["cache_hashes"]["args"]

    def part(ctx, **fields):
        """The stale check of xphase1.verify_p1 and verify_learning over the provenance of every phase-1 record."""
        ctx.d, reasons = w.d, xrun.stale_reasons_of(ctx.log.read())
        hashes = {m: x_phase1._record_hashes(x_phase1._cache_records(ctx), m)
                  + x_phase1._learning_record_hashes(ctx.log, m) for m in D_PRODUCERS}
        bad = [m for m, pairs in hashes.items() if any(xphase1.stale_check(
            {m: old}, xrun.module_hashes([m]), reasons, kind)["refused"] for kind, old in pairs)]
        problems = [f"producing modules changed without a logged reason: {bad}"] if bad else []
        return {}, {"ok": not bad, "n_files": 1, "n_files_ok": int(not bad), "n_problems": len(problems),
                    "problems": problems, **fields}, "a part"
    with mp.context() as m:
        for name, value in (("_d_state", lambda ctx: None), ("_require_check", lambda ctx, *, sealed_ok: None),
                            ("_cache_list_args", lambda ctx: args), ("_learning_prereq", lambda ctx, *, need_scls: ()),
                            ("_p1_result", lambda ctx, c2x: part(ctx, chosen="V1")),
                            ("_learning_result", lambda ctx: part(ctx, rounds=["R2a", "R2b"]))):
            m.setattr(x_phase1, name, value)
        return x_phase1.main(["verify", "--stage", "all", "--root", str(w.root)], project=w.proj)


def rerun_argv(w: World, approved: str, trigger: str = "extractor", fix: str = "deviations:31",
               reason: str = "the cells are fixed") -> list:
    return ["rerun", "--trigger", trigger, "--fix", fix, "--reason", reason, "--approved", approved, "--shoreline",
            w.shoreline]


def listed_files(w: World, k: int = 0) -> List[str]:
    args = {"t_order": w.t, "d_order": w.d, "generation": k}
    return [e.path for e in tcl.t_entries(args) if e.form == "file"]


def shas(w: World, k: int = 0) -> Dict[str, str]:
    """{name under the root of its group: SHA-256} of the listed files of a generation."""
    return {n.replace(f"_gen{k}/", "/"): p1._sha256(w.path(n)) for n in listed_files(w, k)}


def generation_tree(w: World, k: int = 0) -> dict:
    return tree(*[w.path(f(k)) for f in (tcl.t_root_rel, tcl.dcells_root_rel)])


def writable(w: World, name: str) -> Path:
    p = w.path(name)
    for q in (p, p.parent, p.parent.parent):
        if q.exists():
            q.chmod(0o755 if q.is_dir() else 0o644)
    return p


def intact(w: World) -> bool:
    return tcl.t_seal_problems(w.proj, w.phase2(), t_order=w.t, d_order=w.d) == []


def event_kinds(w: World) -> List[str]:
    return [e["kind"] for e in w.phase2()["events"]]


def release_last(w: World) -> None:
    assert run(w, "release", "--stop-index", len(w.phase2()["events"]) - 1, "--reason", "looked into", "--fix",
               "deviations:30") == 0


# ------------------------------------------------------------------ verify


def test_verify_writes_the_cache_hashes_that_the_seal_check_reads(dw, monkeypatch, capsys):
    before, real, stages = tree(dw.proj / "cache"), xphase2.verify_t, []
    monkeypatch.setattr(xphase2, "verify_t", lambda *a, **k: stages.append(k["stage"]) or real(*a, **k))
    for stage in tcl.T_STAGES:
        assert run(dw, "verify", "--stage", stage) == 0
        rec = dw.events("t_verification")[-1]
        check_fields(rec)
        block = gb._block(dw.proj, dw.phase2(), {"t_order": dw.t, "d_order": dw.d, "generation": 0})
        listed = tcl.t_entries(block["args"], stage=stage)  # the block above is that of the last stage
        block["files"] = {e.path: block["files"][e.path] for e in listed if e.form == "file"}
        block["records"] = {e.key: block["records"][e.key] for e in listed if e.form == "log_key"}
        n, m = len(block["files"]), len(block["records"])
        assert (n, m) == {"t-pass": (3 * 10 + 2 * 2, 2 + 2 * 3 + 2), "t-scores": (3 * 14 + 2 * 2, 2 + 5 * 3 + 2)}[stage]
        assert (rec["stage"], rec["ok"], rec["n_files"], rec["n_files_ok"], rec["n_problems"], rec["problems"],
                rec["generation"]) == (stage, True, n, n, 0, [], 0)
        assert rec["cache_hashes"] == block and rec[GATE] == p1._sha256(dw.proj / x_phase2.GATE_REPORT_REL)
        assert f"{n} of {n} files pass every check; {m} records" in capsys.readouterr().out
    assert tree(dw.proj / "cache") == before and stages == list(tcl.T_STAGES)


def test_verify_before_every_scene_is_done_is_a_refusal(sw, monkeypatch, capsys):
    """Those of the stage: the learned steps belong to t-scores."""
    first = ("verify", "--stage", "t-pass")
    refused(sw, capsys, "5 scene record(s) of generation 0 are missing (pass_t", *first)
    refused(sw, capsys, "14 scene record(s) of generation 0 are missing (pass_t", *VERIFY)
    refused(sw, capsys, "run the steps that make them to their end first (pass-t, d-cells, scls-t, detect-t and "
                        "sdet-t)", *VERIFY)
    assert pass_t(sw) == 0
    refused(sw, capsys, f"2 scene record(s) of generation 0 are missing (d_cells {sw.d[0]}", *first)
    assert run(sw, "d-cells") == 0
    refused(sw, capsys, f"9 scene record(s) of generation 0 are missing (scls_t {sw.t[0]}", *VERIFY)
    sw.edit("public", lambda data: data["phase2"]["d_cells"].pop(sw.d[1]))
    refused(sw, capsys, f"1 scene record(s) of generation 0 are missing (d_cells {sw.d[1]})", *first)


def test_the_later_steps_need_the_check_of_this_t(dw, sealed, monkeypatch, capsys):
    for w, argvs in ((dw, (VERIFY, ["seal-t"])), (sealed, [rerun_argv(sealed, "2026-12-01T00:00:00Z")])):
        point_defaults(monkeypatch, w)
        w.edit("public", lambda data: [e.__setitem__("t_end", "x") for e in data["phase2"]["events"]
                                       if e["kind"] == "p2_preconditions"])
        for argv in argvs:
            refused(w, capsys, "run x_phase2.py check again", *argv)


def spoil(w: World, name: str) -> None:
    p = writable(w, name)
    p.write_bytes(p.read_bytes() + b"x")


def test_a_failed_verification_is_a_record_without_hashes_and_a_stop(dw, capsys):
    name = tcl.t_cache_path(dw.t[1], "sea")
    spoil(dw, name)
    caches = tree(dw.proj / "cache")
    assert run(dw, *VERIFY) == 4
    rec, stop = dw.phase2()["events"][-2:]
    assert "cache_hashes" not in rec
    check_fields({**rec, "cache_hashes": {}})
    n = len(listed_files(dw))
    assert (rec["kind"], rec["ok"], rec["n_files"], rec["n_files_ok"]) == ("t_verification", False, n, n - 1)
    assert rec["n_problems"] == len(rec["problems"]) >= 1 and any(name in p for p in rec["problems"])
    assert (stop["kind"], stop["reason"], stop["step"]) == ("stop", "verification_failed", "verify")
    assert stop["n_problems"] == rec["n_problems"] and name in stop["message"]
    assert tree(dw.proj / "cache") == caches
    release_last(dw)
    refused(dw, capsys, "ok is not true", "seal-t")


def test_a_record_holds_the_first_500_problems_and_counts_all(dw, sealed, monkeypatch):
    real = xphase2.verify_t
    point_defaults(monkeypatch, dw)

    def many(*a, **k):
        return {**real(*a, **k), "ok": False, "problems": [f"p{i}" for i in range(600)], "n_problems": 600}
    monkeypatch.setattr(xphase2, "verify_t", many)
    assert run(dw, *VERIFY) == 4
    rec, stop = dw.phase2()["events"][-2:]
    assert rec["n_problems"] == stop["n_problems"] == 600 and rec["problems"] == [f"p{i}" for i in range(500)]
    point_defaults(monkeypatch, sealed)
    stop = stopped(sealed, "verification_failed", *VERIFY)
    assert stop["n_problems"] == 600 and len(stop["problems"]) == 500


def test_a_cache_that_changes_during_the_verification_is_a_problem(dw, monkeypatch):
    real, name = xphase2.verify_t, tcl.d_cells_path(dw.d[1], FINE[1])

    def late(*a, **k):
        out = real(*a, **k)
        spoil(dw, name)
        return out
    monkeypatch.setattr(xphase2, "verify_t", late)
    assert run(dw, *VERIFY) == 4
    assert dw.events("t_verification")[-1]["problems"] == ["a listed cache or record changed during the verification"]


def test_verify_names_what_will_keep_the_seal_from_being_made(dw, capsys):
    """A hidden .partial file of a killed write is no listed cache: verify passes and says that seal-t will refuse."""
    assert run(dw, *VERIFY) == 0 and "does not hold" not in capsys.readouterr().out
    name = f"{tcl.t_root_rel(0)}/{dw.t[1]}/.sea.npz.123.abc.partial"
    dw.path(name).write_bytes(b"x")
    assert run(dw, *VERIFY) == 0
    assert (f"1 name(s) that the cache list does not hold ({name}): seal-t will refuse; move them away and run verify "
            f"again") in capsys.readouterr().out


def test_a_link_in_place_of_a_cache_is_a_problem(dw):
    """xphase2.verify_t reads through a link; the cache list hashes regular files only."""
    p = dw.path(tcl.t_cache_path(dw.t[0], "bmax"))
    p.rename(dw.base / "bmax.npz")
    os.symlink(dw.base / "bmax.npz", p)
    assert run(dw, *VERIFY) == 4
    problems = dw.events("t_verification")[-1]["problems"]
    assert problems == [f"{tcl.t_cache_path(dw.t[0], 'bmax')}: cannot be hashed", "cache/xview3_t: cannot be hashed"]


@pytest.mark.parametrize("module", [XCFAR, XP2CACHE, XLABELS])
def test_a_changed_producer_is_a_problem_before_the_seal_until_a_reason_covers_it(dw, monkeypatch, capsys, module):
    own_code(dw)
    change(dw, module)
    assert run(dw, *VERIFY) == 4
    rec = dw.events("t_verification")[-1]
    assert rec["n_files_ok"] == len(listed_files(dw)) and rec["n_problems"] == 1
    assert rec["problems"][0].startswith(f"{module}: changed ")
    release_last(dw)
    why = ["--reason", "a comment", "--fix", "deviations:31"]
    assert run(dw, "stale-reason", *ALL_KINDS[2:], *why) == 0  # the first kind is not covered yet
    assert run(dw, *VERIFY) == 4
    release_last(dw)
    assert run(dw, "stale-reason", *ALL_KINDS[:2], *why) == 0
    assert run(dw, *VERIFY) == 0, capsys.readouterr()


def test_a_change_taken_back_is_covered_by_one_reason(dw, monkeypatch, capsys):
    """A -> B with its reason, one scene made by B, then the code of A again with its reason: the caches of B follow the
    reasons to A and those of A come back to A, so one stale-reason is enough for verify, whatever the order in which
    the code went back and forth. A second run of it finds nothing to log."""
    own_code(dw)
    a, why = (dw.code / XP2CACHE).read_bytes(), ["--reason", "a comment", "--fix", "deviations:31"]
    change(dw, XP2CACHE)
    b = (dw.code / XP2CACHE).read_bytes()
    assert run(dw, "stale-reason", *ALL_KINDS, *why) == 0
    add_gate(dw)
    assert pass_t(dw, "--scene", dw.t[2], *SUPER) == 0
    assert run(dw, *VERIFY) == 0, capsys.readouterr()
    for code in (a, b, a):
        (dw.code / XP2CACHE).write_bytes(code)
        assert run(dw, *VERIFY) == 4
        release_last(dw)
        assert run(dw, "stale-reason", *ALL_KINDS, *why) == 0, capsys.readouterr()
        assert run(dw, *VERIFY) == 0, capsys.readouterr()
        refused(dw, capsys, "nothing to log", "stale-reason", *ALL_KINDS, *why)


def test_a_seal_made_while_verify_runs_is_not_spoiled_by_its_record(dw, monkeypatch, capsys):
    """Two terminals: the later t_verification event would spoil the new seal (DEC23 item 8)."""
    assert run(dw, *VERIFY) == 0
    real = xphase2.verify_t

    def late(*a, **k):
        out = real(*a, **k)
        monkeypatch.setattr(xphase2, "verify_t", real)
        assert run(dw, "seal-t") == 0
        return out
    monkeypatch.setattr(xphase2, "verify_t", late)
    assert run(dw, *VERIFY) == 2
    assert "generation 0 was sealed while this verification ran" in capsys.readouterr().err
    assert event_kinds(dw)[-2:] == ["t_verification", "t_read_only"] and intact(dw)


# -- verify while the seal stands (DEC23 item 8)


def test_verify_of_a_standing_seal_leaves_no_event(sealed, capsys):
    before = sealed.phase2()
    for stage in tcl.T_STAGES:
        assert run(sealed, "verify", "--stage", stage) == 0
    assert "generation 0 is as sealed: 34 files" in capsys.readouterr().out
    assert sealed.phase2() == before and intact(sealed)


def seal_writable_file(w):
    writable(w, tcl.t_cache_path(w.t[2], "groups"))
    return "still writable"


def seal_writable_root(w):
    w.path(tcl.dcells_root_rel(0)).chmod(0o755)
    return "still writable"


def seal_changed_file(w):
    spoil(w, tcl.d_cells_path(w.d[0], FINE[0]))
    return "differ from the sealed verification"


def seal_missing_file(w):
    writable(w, tcl.t_cache_path(w.t[0], "validity")).rename(w.base / "validity.npz")
    return "missing or not regular files"


def seal_changed_record(w):
    w.edit("public", lambda data: data["phase2"]["pass_t"][w.t[0]].__setitem__("n_units", 1))
    return "differ from the sealed verification"


@pytest.mark.parametrize("fault", [seal_writable_file, seal_writable_root, seal_changed_file, seal_missing_file,
                                   seal_changed_record])
def test_a_sealed_cache_that_changed_is_a_stop_of_verify(sealed, fault):
    text = fault(sealed)
    rec = stopped(sealed, "cache_changed_after_verification", *VERIFY)
    assert any(text in p for p in rec["problems"]) and not any("incomplete" in p for p in rec["problems"])


def test_a_sealed_file_damaged_on_disk_is_put_back_from_the_local_copy(sealed, monkeypatch, capsys):
    """Sheet S6 R23, the procedure of the README with its commands: no code path. The stop holds verify too, so it is
    released before the verification that proves the file. Two files of the same name in two folders, then one of them
    once more, then one that is missing: no damaged file replaces another one, and the folders end as sealed."""
    w, copy = sealed, sealed.base / "copy of T"
    text = (x_phase2.PROJECT / "README.md").read_text(encoding="utf-8")
    block = next(b for b in text.split("```")[1::2] if "chmod u+w" in b and "mv -n" in b)  # a fenced block, no prose
    commands = "\n".join(block.splitlines()[1:])
    at(monkeypatch, 3)
    copy.mkdir()
    subprocess.run(["cp", "-Rp", tcl.t_root_rel(0), tcl.dcells_root_rel(0), str(copy)], check=True, cwd=w.proj)
    names = [tcl.d_cells_path(s, FINE[0]) for s in w.d[:2]]
    names += [names[0], tcl.t_cache_path(w.t[0], "bmax")]
    good, caches, kept = {n: w.path(n).read_bytes() for n in names}, tree(w.proj / "cache"), []
    for i, n in enumerate(names):
        p = w.path(n)
        if i < 3:
            kept.append((n, good[n][:-1] + bytes([good[n][-1] ^ (1 + i)])))
            p.chmod(0o644)
            p.write_bytes(kept[-1][1])
            p.chmod(0o444)  # the modes stay as sealed
        else:
            p.parent.chmod(0o755)
            p.rename(w.base / "lost.npz")
            p.parent.chmod(0o555)
        if i == 0:
            stopped(w, "cache_changed_after_verification", *VERIFY)
        subprocess.run(["/bin/zsh", "-f", "-c", commands], check=True, cwd=w.proj,
                       env={"COPY": str(copy), "F": n, "PATH": "/usr/bin:/bin"})
        assert tree(w.proj / "cache") == caches
    damaged = [(p.relative_to(copy).as_posix().partition("/")[2], p.read_bytes())
               for p in copy.glob("damaged.*/**/*.npz")]
    assert sorted(damaged) == sorted(kept)
    refused(w, capsys, "open", *VERIFY)
    assert run(w, "release", "--stop-index", len(w.phase2()["events"]) - 1, "--reason", "damaged on disk, put back",
               "--fix", gb.add_entry(w.proj, 31)) == 0
    events = len(w.phase2()["events"])
    assert run(w, *VERIFY) == 0, capsys.readouterr()
    assert len(w.phase2()["events"]) == events and labels(w) == 0  # the seal of before holds


def test_any_other_problem_of_a_sealed_generation_is_verification_failed(sealed):
    edit_item(sealed, "public", sealed.t[2], 8, lambda r: r["details"].__setitem__("region", "Adriatic?"))
    rec = stopped(sealed, "verification_failed", *VERIFY)
    assert rec["n_problems"] == len(rec["problems"]) >= 1 and any(sealed.t[2] in p for p in rec["problems"])


@pytest.mark.parametrize("modules, text", [((XLABELS,), "item8_masks, jsonable"), ((XG0X, XLABELS), "DEC23 item 10"),
                                           ((XP2CACHE,), "needs x_phase2.py stale-reason"),
                                           ((XG0X, DRIVER), "needs x_phase2.py stale-reason")])
def test_a_changed_producer_is_only_named_while_the_seal_stands(sealed, capsys, modules, text):
    change(sealed, *modules)
    before = sealed.phase2()
    assert run(sealed, *VERIFY) == 0
    out = capsys.readouterr().out
    assert f"changed since the caches were made: {', '.join(sorted(modules))}" in out and text in out
    assert (x_phase2.LABEL_TOOL_ROUTE in out) is (set(modules) <= {XG0X, XLABELS})
    assert ("a fix that changes them needs x_phase2.py rerun" in out) is (not set(modules) <= {XG0X, XLABELS})
    assert sealed.phase2() == before
    read_labels(sealed)
    assert run(sealed, *VERIFY) == 0
    out = capsys.readouterr().out
    assert ("is taken back or needs x_phase2.py rerun too: no second seal" in out) is (
        not set(modules) <= {XG0X, XLABELS})
    assert "stale-reason" not in out.replace(x_phase2.LABEL_TOOL_ROUTE, "")


def test_a_spoiled_seal_is_verified_and_sealed_again_until_the_labels_are_read(sealed, monkeypatch, capsys):
    change(sealed, XP2CACHE)
    add_event(sealed, "supersede", file="x")
    at(monkeypatch, 3)
    assert run(sealed, "stale-reason", *ALL_KINDS, "--reason", "a comment", "--fix", "deviations:30") == 0
    assert "verify and seal-t" in capsys.readouterr().out
    refused(sealed, capsys, "a supersede record follows it", "seal-t")
    assert run(sealed, *VERIFY) == 0
    assert run(sealed, "seal-t") == 0 and intact(sealed)
    first, second = sealed.events("t_read_only")
    assert second["already_read_only"] == len(second["files"]) + len(second["folders"]) == (
        len(listed_files(sealed)) + len(sealed.t) + len(sealed.d) + 2)  # the scene folders and the two roots
    assert first["already_read_only"] == 0 and second["producer_hashes"] != first["producer_hashes"]
    add_event(sealed, "supersede", file="x")
    assert run(sealed, *VERIFY) == 0
    read_labels(sealed)
    for argv in (VERIFY, ["seal-t"]):
        refused(sealed, capsys, "the public labels were read", *argv)


# ------------------------------------------------------------------ seal-t


def test_seal_t_makes_the_verified_caches_read_only(dw, monkeypatch, capsys):
    ds = dw.path(tcl.t_root_rel(0)) / dw.t[0] / ".DS_Store"
    ds.write_bytes(b"finder")
    ds.chmod(0o640)
    at(monkeypatch, 1)
    assert run(dw, *VERIFY) == 0
    before = {n: p1._sha256(dw.path(n)) for n in listed_files(dw)}
    at(monkeypatch, 2)
    assert run(dw, "seal-t") == 0
    rec, v = dw.events("t_read_only")[-1], dw.events("t_verification")[-1]
    check_fields(rec)
    assert rec["tool"] == "x_phase2.py seal-t" and rec["generation"] == 0 and rec["already_read_only"] == 0
    assert rec["verification"] == {"index": len(dw.phase2()["events"]) - 2, "utc": v["utc"], GATE: v[GATE]}
    assert rec["files"] == {n: {"sha256": h, "mode_before": "0644", "mode_after": "0444"} for n, h in before.items()}
    scenes = [f"{tcl.t_root_rel(0)}/{s}" for s in dw.t] + [f"{tcl.dcells_root_rel(0)}/{s}" for s in dw.d]
    assert rec["folders"] == {n: {"mode_before": "0755", "mode_after": "0555"}
                              for n in [*scenes, tcl.t_root_rel(0), tcl.dcells_root_rel(0)]}
    assert rec["tolerated"] == [{"name": f"{tcl.t_root_rel(0)}/{dw.t[0]}/.DS_Store", "mode": "0640"}]
    assert ds.stat().st_mode & 0o777 == 0o640
    assert rec["producer_hashes"] == xrun.module_hashes(xp2run.INFER_PRODUCERS)
    assert rec["deviations_last_entry"] == 30 and rec["disk"] == {"free_bytes": 500 * GiB}
    for n in [*before, *rec["folders"]]:
        assert dw.path(n).stat().st_mode & 0o222 == 0
    assert {n: p1._sha256(dw.path(n)) for n in before} == before and intact(dw)
    refused(dw, capsys, "generation 0 is sealed already", "seal-t")
    for argv in (shoreline_argv(dw), ["d-cells"], shoreline_argv(dw, "--scene", dw.t[0], *SUPER),
                 *[[cmd] for cmd in INFER]):
        refused(dw, capsys, "only x_phase2.py rerun writes new", *argv)


def no_verification(w, mp):
    return "no t_verification record"


def last_stage_is_t_pass(w, mp):
    assert [run(w, "verify", "--stage", s) for s in ("t-scores", "t-pass")] == [0, 0]
    return "stage is 't-pass', not the seal stage 't-scores'"


def another_gate(w, mp):
    assert run(w, *VERIFY) == 0
    add_gate(w)
    return "it was made under another gate report"


def followed(kind):
    def fn(w, mp):
        assert run(w, *VERIFY) == 0
        add_event(w, kind, **({"generation": 1} if kind == "t_rerun" else {}))
        return "t_verification record" if kind == "t_verification" else f"a {kind} record follows it"
    fn.__name__ = f"followed_by_{kind}"
    return fn


def another_generation(w, mp):
    add_event(w, "t_rerun", generation=1)
    assert run(w, *VERIFY) == 2  # generation 1 has no record
    w.edit("public", lambda data: data["phase2"]["events"].pop())
    assert run(w, *VERIFY) == 0
    w.edit("public", lambda data: data["phase2"]["events"].insert(0, {"kind": "t_rerun", "generation": 1}))
    return "generations of the verification"


def no_entry(w, mp):
    assert run(w, *VERIFY) == 0
    (w.proj / "DEVIATIONS.md").write_text("# Deviations\n\nnone yet\n")
    return "DEVIATIONS.md has no numbered entry"


def unlisted(where, form="file", first=False):
    """A name that the list does not hold: made after the verification, or before it (``first``: then the folder digests
    agree, as they do for an empty folder at any time)."""
    def fn(w, mp):
        assert first or run(w, *VERIFY) == 0
        p = w.path(where(w))
        if form == "link":
            os.symlink(w.path(listed_files(w)[0]), p)
        elif form == "folder":
            p.mkdir()
        else:
            p.write_bytes(b"x")
        assert not first or run(w, *VERIFY) == 0
        return f"1 name(s) that the cache list does not hold ({where(w)}): nothing is sealed"
    fn.__name__ = f"unlisted_{form}{'_first' if first else ''}"
    return fn


def file_gone_since(w, mp):
    extra = w.path(tcl.t_root_rel(0)) / "notes.txt"
    extra.write_bytes(b"x")
    assert run(w, *VERIFY) == 0
    extra.rename(w.base / "notes.txt")
    return "do not hold what the verification found"


@pytest.mark.parametrize("case", [
    no_verification, last_stage_is_t_pass, another_gate, *[followed(k) for k in tcl.LATER_KINDS], another_generation,
    no_entry, unlisted(lambda w: f"{tcl.t_root_rel(0)}/notes.txt"),
    unlisted(lambda w: f"{tcl.dcells_root_rel(0)}/{w.d[1]}/cfar_cells.npz"),
    unlisted(lambda w: f"{tcl.t_root_rel(0)}/{w.t[1]}/notes.txt", first=True),
    unlisted(lambda w: f"{tcl.dcells_root_rel(0)}/{w.t[0]}", "folder"),
    unlisted(lambda w: f"{tcl.t_root_rel(0)}/.DS_Store", "link"), file_gone_since], ids=lambda f: f.__name__)
def test_seal_t_refuses_with_nothing_sealed(dw, monkeypatch, capsys, case):
    refused(dw, capsys, case(dw, monkeypatch), "seal-t")


def checked_again(w: World, sid: str, *extra: str) -> int:
    """The real x_g0x.py scenes --split public --scenes ID."""
    return x_g0x.main(["scenes", "--split", "public", "--scenes", sid, "--root", str(w.root), "--trash-dir",
                       str(w.base / "Trash"), *extra], project=w.proj)


def test_seal_t_needs_every_g0x_item_decided_as_the_caches_hold_it(dw, monkeypatch, capsys):
    """A decided T scene may be checked again until T is sealed. Without --shoreline its item 7 is pending then, and
    neither the caches nor their records know it: only the guard would refuse, after the one read of the labels, when
    the scene cannot be checked again any more. So the seal, the last step before, refuses."""
    w, sid = dw, dw.t[0]
    assert checked_again(w, sid) == 0 and run(w, *VERIFY) == 0
    refused(w, capsys, f"{sid}: item 7 is not decided (consequence pending)", "seal-t")
    assert checked_again(w, sid, "--shoreline", str(w.shoreline)) == 0  # the way on, and the verification still holds
    other = w.log()
    edit_item(w, "public", sid, 7, lambda r: r.__setitem__("consequence", "C-X3"))
    refused(w, capsys, f"{sid}: the pass_t_scene record and G0-X item 7 differ on C-X3", "seal-t")
    w.put(other)
    real = xrun.make_read_only

    def late(path, **k):  # checked again while the modes are changed
        monkeypatch.setattr(xrun, "make_read_only", real)
        assert checked_again(w, sid) == 0
        return real(path, **k)
    monkeypatch.setattr(xrun, "make_read_only", late)
    assert run(w, "seal-t") == 2 and "consequence pending" in capsys.readouterr().err
    assert w.events("t_read_only") == [] and checked_again(w, sid, "--shoreline", str(w.shoreline)) == 0
    at(monkeypatch, 1)
    assert run(w, "seal-t") == 0 and intact(w), capsys.readouterr()


def test_a_g0x_check_that_ends_after_the_seal_records_nothing(dw, monkeypatch, capsys):
    """The other order of the two terminals: the check without --shoreline began before seal-t and ends after it. A
    pending item 7 under a standing seal would show in the guard only, after the one read of the labels."""
    w, real = dw, xg0x.item7_ancillary
    assert run(w, *VERIFY) == 0

    def late(*a, **k):
        monkeypatch.setattr(xg0x, "item7_ancillary", real)
        at(monkeypatch, 1)
        assert run(w, "seal-t") == 0
        return real(*a, **k)
    monkeypatch.setattr(xg0x, "item7_ancillary", late)
    g0x = w.log()["g0x"]
    assert checked_again(w, w.t[0]) == 2 and "this check is not recorded" in capsys.readouterr().err
    assert w.log()["g0x"] == g0x and intact(w)


@pytest.mark.parametrize("fault", [seal_changed_file, seal_missing_file, seal_changed_record])
def test_a_cache_that_changed_since_the_verification_stops_the_seal(dw, fault):
    assert run(dw, *VERIFY) == 0
    fault(dw)
    rec = stopped(dw, "cache_changed_after_verification", "seal-t")  # with the modes as they were
    assert len(rec["problems"]) == 1


def test_a_mode_that_cannot_be_changed_is_a_stop_and_the_seal_goes_on_later(dw, monkeypatch):
    assert run(dw, *VERIFY) == 0
    real, n = xrun.make_read_only, []

    def broken(path, **k):
        n.append(path)
        if len(n) == 3:
            raise PermissionError("no")
        return real(path, **k)
    monkeypatch.setattr(xrun, "make_read_only", broken)
    assert run(dw, "seal-t") == 4
    stop, names = dw.phase2()["events"][-1], sorted(listed_files(dw))  # the order of the log
    assert (stop["reason"], stop["name"], stop["n_done"], stop["n_left"]) == (
        "read_only_failed", names[2], 2, len(names) + 7 - 2)
    assert [dw.path(x).stat().st_mode & 0o222 == 0 for x in names[:4]] == [True, True, False, False]
    assert dw.events("t_read_only") == []
    monkeypatch.setattr(xrun, "make_read_only", real)
    release_last(dw)
    assert run(dw, "seal-t") == 0 and intact(dw)  # a release does not spoil the verification
    assert dw.events("t_read_only")[-1]["already_read_only"] == 2


def test_what_happens_while_the_modes_change_counts_for_the_seal(dw, sealed, monkeypatch, capsys):
    """The last DEVIATIONS entry and the verification are those of the moment the record is written; a label read ends a
    second seal."""
    real, done = xrun.make_read_only, []

    def during(fn):
        def call(path, **k):
            if not done:
                done.append(fn())
            return real(path, **k)
        monkeypatch.setattr(xrun, "make_read_only", call)

    def entry_and_verification():
        gb.add_entry(dw.proj, 31)
        assert run(dw, *VERIFY) == 0

    point_defaults(monkeypatch, dw)
    assert run(dw, *VERIFY) == 0
    during(entry_and_verification)
    assert run(dw, "seal-t") == 0 and intact(dw)
    rec = dw.events("t_read_only")[-1]
    assert rec["deviations_last_entry"] == 31 and event_kinds(dw)[-3:] == ["t_verification"] * 2 + ["t_read_only"]
    assert rec["verification"]["index"] == len(event_kinds(dw)) - 2  # the newest one: an older one spoils the seal
    done.clear()
    point_defaults(monkeypatch, sealed)
    add_event(sealed, "supersede", file="x")
    at(monkeypatch, 3)
    assert run(sealed, *VERIFY) == 0
    during(lambda: read_labels(sealed))
    assert run(sealed, "seal-t") == 2 and "no second seal of it" in capsys.readouterr().err
    assert len(sealed.events("t_read_only")) == 1


# ------------------------------------------------------------------ rerun: stops and refusals


def edit_read_only(w, fn):
    w.edit("validation", lambda data: fn(data["phase1"]["events"][1]))


@pytest.mark.parametrize("module", [m for m in D_PRODUCERS if m not in (XG0X, XLABELS)])
def test_a_changed_producer_of_d_stops_the_rerun(stop13, monkeypatch, module):
    """DEC22 item 3: also together with a file of the label tool."""
    fixed(stop13, module, XLABELS, XP2CACHE)
    at(monkeypatch, 6)
    rec = stopped(stop13, "d_producer_changed", *rerun_argv(stop13, at(monkeypatch, 5), "item13"))
    assert rec["changed_modules"] == sorted([module, XLABELS]) and rec["d_scenes"] == stop13.d
    assert rec["producer_lists"] == {m: D_PRODUCERS[m] for m in (module, XLABELS)}
    assert module in rec["message"] and all(rec["producer_lists"].values())


def test_a_covered_change_of_a_producer_of_d_alone_is_answered_by_a_rerun(stop13, monkeypatch, capsys):
    """Sheet S6 R2': an output-neutral change that the phase-1 reasons cover leaves the caches of D as they are, but the
    T caches are of superseded code. The re-run goes on although neither xp2cache.py nor x_phase2.py changed, up to the
    labels run under the new seal."""
    w, fix = stop13, fixed(stop13, XCFAR)
    argv = rerun_argv(w, at(monkeypatch, 5), "item13", fix)
    at(monkeypatch, 6)
    stopped(w, "d_producer_changed", *argv)
    release_last(w)
    assert phase1_reason(w, XCFAR) == 0
    assert phase1_verify(w, monkeypatch) == 0
    capsys.readouterr()
    assert run(w, *argv) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert out.count("covered by stale_reason records") == 1 and XCFAR in out
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["changed_modules"]) == (1, [XCFAR])
    trigger = f"t_rerun:{len(w.phase2()['events']) - 1}"
    for hours, step in ((7, VERIFY), (8, ("seal-t",))):
        at(monkeypatch, hours)
        assert run(w, *step) == 0, capsys.readouterr()
    at(monkeypatch, 9)
    assert labels(w, "--rerun-after-fix", fix, "--trigger", trigger) == 0, capsys.readouterr()


def test_every_producer_of_d_is_compared_with_the_phase_1_seal(sealed, monkeypatch, capsys):
    assert set(D_PRODUCERS) == {*xrun.PRODUCERS, "scripts/x_crops.py", "src/sarscreen/xdetect.py",
                                "scripts/x_detector.py", "src/sarscreen/xnet.py", "scripts/x_scls.py"}
    fixed(sealed, XP2CACHE)
    argv = rerun_argv(sealed, at(monkeypatch, 5))
    edit_read_only(sealed, lambda e: e["producer_hashes"].pop("scripts/x_scls.py"))  # fail-closed
    assert stopped(sealed, "d_producer_changed", *argv)["changed_modules"] == ["scripts/x_scls.py"]
    release_last(sealed)
    for entry in (lambda e: e.__setitem__("producer_hashes", {}), lambda e: e.pop("producer_hashes"),
                  lambda e: e.__setitem__("kind", "other")):
        edit_read_only(sealed, entry)
        refused(sealed, capsys, "no read_only record with producer_hashes", *argv)


def test_the_stops_of_pass_t_come_before_the_refusals_of_rerun(sealed, monkeypatch):
    argv = ["rerun", "--trigger", "crs"]  # refused in any case
    sealed.edit("validation", lambda data: data["phase1"].pop("c1"))
    stopped(sealed, "c1_in_force", *argv)
    sealed.edit("validation", lambda data: data["phase1"].__setitem__("c1", {"kind": "c1", "consequence": "none"}))
    release_last(sealed)
    sealed.edit("public", lambda data: data["phase2"]["t_sets"]["T_order"].reverse())
    stopped(sealed, "t_sets_disagree", *argv)


def test_rerun_needs_a_seal_and_every_option(dw, sealed, monkeypatch, capsys):
    argv = rerun_argv(sealed, at(monkeypatch, 5))
    fixed(sealed, XP2CACHE)
    for option, text in (("--fix", "needs --reason TEXT and --fix REF"), ("--reason", "needs --reason TEXT and --fix"),
                         ("--approved", "needs --shoreline"), ("--shoreline", "needs --shoreline")):
        i = argv.index(option)
        refused(sealed, capsys, text, *argv[:i], *argv[i + 2:])
    point_defaults(monkeypatch, dw)
    own_code(dw)
    refused(dw, capsys, "no t_read_only record", *rerun_argv(dw, at(monkeypatch, 5)))


def test_rerun_needs_a_fix_of_the_t_caches(sealed, monkeypatch, capsys):
    argv = rerun_argv(sealed, at(monkeypatch, 5))
    fixed(sealed)
    refused(sealed, capsys, "no producing module of the T caches changed since the seal", *argv)
    for m in (XG0X, XLABELS):
        change(sealed, m)
        refused(sealed, capsys, x_phase2.LABEL_TOOL_ROUTE, *argv)
    for text in ("a DEVIATIONS entry that says whether the fix changes the phase-1 label results",
                 "(item7_ancillary, item8_masks, jsonable) are unchanged", "a new gate",
                 "x_g0x.py labels --rerun-after-fix deviations:<M> --trigger item13|label_join",
                 "if one of them changed, the route is not open: they also made the phase-1 caches of D, so ask the "
                 "author", "the plain run while no labels record exists",
                 "--rerun-after-fix REF --trigger t_rerun:<N>, REF the fix of that t_rerun event and not the new entry",
                 "a labels record of this seal without a stop is never replaced"):
        assert text in x_phase2.LABEL_TOOL_ROUTE
    assert "x_phase2.py rerun" not in x_phase2.LABEL_TOOL_ROUTE  # sheet S6 R17': no text sends them to a re-run


def test_the_label_tool_alone_is_fixed_before_the_labels_of_a_rerun(sealed, monkeypatch, capsys):
    """Row H of section 20.27: the labels were read under the seal of generation 0, T was made again, and then only the
    label tool is fixed. The command that LABEL_TOOL_ROUTE names takes the fix of the t_rerun event, not the new one."""
    w = sealed
    at(monkeypatch, 3)
    assert labels(w) == 0
    fix = fixed(w, XP2CACHE)
    argv = rerun_argv(w, at(monkeypatch, 4), fix=fix)
    for hours, step in ((5, argv), (6, VERIFY), (7, ("seal-t",))):
        at(monkeypatch, hours)
        assert run(w, *step) == 0, capsys.readouterr()
    new, trigger = fixed(w, XLABELS, entry=32, gate=3), f"t_rerun:{event_kinds(w).index('t_rerun')}"
    at(monkeypatch, 8)
    assert run(w, *VERIFY) == 0 and x_phase2.LABEL_TOOL_ROUTE in capsys.readouterr().out
    assert labels(w, "--rerun-after-fix", new, "--trigger", trigger) == 2
    assert "differs from the fix of the t_rerun record" in capsys.readouterr().err
    assert labels(w, "--rerun-after-fix", fix, "--trigger", trigger) == 0, capsys.readouterr()


def test_rerun_needs_a_fix_reference_later_than_the_seal_and_a_new_gate(sealed, monkeypatch, capsys):
    approved = at(monkeypatch, 5)
    change(sealed, DRIVER)
    for fix, text in (("deviations:30", "does not postdate the sealed generation"),
                      ("deviations:31", "DEVIATIONS.md has no entry 31"), ("entry 31", "a fix reference is"),
                      ("stale_reason:1", "phase2 event 1 is not a stale_reason record")):
        refused(sealed, capsys, text, *rerun_argv(sealed, approved, fix=fix))
    gb.add_entry(sealed.proj, 31)
    refused(sealed, capsys, "the gate report is that of the seal", *rerun_argv(sealed, approved))
    sealed.edit("public", lambda data: data["phase2"]["events"][-1].pop("deviations_last_entry"))
    refused(sealed, capsys, "the t_read_only record cannot date the fix", *rerun_argv(sealed, approved))


def test_the_approval_is_later_than_the_seal_and_every_label_read_and_not_in_the_future(sealed, stop13, monkeypatch,
                                                                                      capsys):
    for w, hours, trigger in ((sealed, 2, "extractor"), (stop13, 3, "item13")):  # the seal; the labels record
        point_defaults(monkeypatch, w)
        fixed(w, XP2CACHE)
        early, late = at(monkeypatch, hours), at(monkeypatch, 7)
        at(monkeypatch, 6)
        for value, text in ((early, "is not later than the seal, the gate report, the labels record and every label"),
                            (late, "lies in the future"), ("2026-12-32T00:00:00Z", "--approved:"),
                            (early[:-1], "--approved:"), ("", "--approved:")):
            refused(w, capsys, text, *rerun_argv(w, value, trigger))
    stop13.edit("public", lambda data: data["g0x"]["labels"]["public"].__setitem__(
        "checked_utc", x_download._utc(NOW + timedelta(hours=5))))  # the record is written after its read
    between = x_download._utc(NOW + timedelta(hours=4))
    refused(stop13, capsys, "is not later than", *rerun_argv(stop13, between, "item13"))
    at(monkeypatch, 5)
    read_labels(sealed)  # a read without a record
    at(monkeypatch, 6)
    point_defaults(monkeypatch, sealed)
    refused(sealed, capsys, "is not later than", *rerun_argv(sealed, between))


def test_the_approval_of_a_rerun_is_later_than_the_gate_report_of_the_fix(sealed, monkeypatch, capsys):
    """Sheet S6 R19: an approval belongs to the fixed and tested code, so the one of an earlier fix does not count."""
    w = sealed
    argv = rerun_argv(w, at(monkeypatch, 5), fix=fixed(w, XP2CACHE))
    at(monkeypatch, 8)
    for hours in (5, 6):  # the same second is not later
        t = (NOW + timedelta(hours=hours)).timestamp()
        os.utime(w.proj / x_phase2.GATE_REPORT_REL, (t, t))
        refused(w, capsys, "is not later than the seal, the gate report, the labels record", *argv)
    stand_ins(w, monkeypatch)
    assert run(w, *rerun_argv(w, at(monkeypatch, 7))) == 0, capsys.readouterr()


def open_guard_record(w: World) -> None:
    w.edit("public", lambda data: data["phase2"].__setitem__("guard_open", {"a" * 64: {"kind": "guard_open"}}))


def test_gate_v_is_a_trigger_only_once_the_guard_was_opened(sealed, monkeypatch, capsys):
    """Sheet S6 R20: gate V runs only behind the guard, so without a guard_open record it cannot have asked for this."""
    w = sealed
    argv = rerun_argv(w, at(monkeypatch, 5), "gate_v", fixed(w, XP2CACHE))
    at(monkeypatch, 6)
    refused(w, capsys, "--trigger gate_v needs a guard_open record", *argv)
    w.edit("public", lambda data: data["phase2"].__setitem__("guard_open", {}))
    refused(w, capsys, "--trigger gate_v needs a guard_open record", *argv)
    open_guard_record(w)
    stand_ins(w, monkeypatch)
    assert run(w, *argv) == 0, capsys.readouterr()
    assert w.events("t_rerun")[-1]["trigger"] == "gate_v"


def test_a_stop_of_the_labels_needs_its_own_trigger_and_entry(sealed, stop13, monkeypatch, capsys):
    approved = at(monkeypatch, 5)
    at(monkeypatch, 6)
    point_defaults(monkeypatch, sealed)
    fixed(sealed, XP2CACHE)
    for trigger in x_g0x.TRIGGER_STOPS:  # no labels record
        refused(sealed, capsys, f"--trigger {trigger} needs the matching stop", *rerun_argv(sealed, approved, trigger))
    w = stop13
    point_defaults(monkeypatch, w)
    fixed(w, XP2CACHE)
    refused(w, capsys, "--trigger label_join needs the matching stop (item 12)", *rerun_argv(w, approved, "label_join"))

    def last_entry(where, n):
        def fn(data):
            rec = data["g0x"]["labels"]["public"] if where == "record" else data["g0x"]["label_reads"]["public"][0]
            rec.pop("deviations_last_entry") if n is None else rec.__setitem__("deviations_last_entry", n)
        return fn
    stale = add_event(w, "stale_reason", module=XP2CACHE, entries=[])
    saved = w.log()
    assert {r["deviations_last_entry"] for r in (saved["g0x"]["labels"]["public"],
                                                 saved["g0x"]["label_reads"]["public"][0])} == {30}
    for trigger in ("item13", "crs"):  # whatever the trigger: the record holds the stop (DEC23 item 2)
        for where in ("record", "read"):
            w.edit("public", last_entry(where, 31))
            refused(w, capsys, "a DEVIATIONS entry of its own", *rerun_argv(w, approved, trigger))
            w.edit("public", last_entry(where, None))
            refused(w, capsys, "holds no deviations_last_entry", *rerun_argv(w, approved, trigger))
            w.put(saved)
        refused(w, capsys, "a DEVIATIONS entry of its own", *rerun_argv(w, approved, trigger, f"stale_reason:{stale}"))
    for _ in range(40):  # the index of a stale_reason event is no entry number, however large it is
        stale = add_event(w, "stale_reason", module=XP2CACHE, entries=[])
    assert stale > 30
    refused(w, capsys, "a DEVIATIONS entry of its own", *rerun_argv(w, approved, "crs", f"stale_reason:{stale}"))


@pytest.mark.parametrize("where", ["record", "read"])
def test_rerun_needs_a_gate_later_than_every_label_read(stop13, monkeypatch, capsys, where):
    """DEC23 item 3: the labels run that follows needs a gate report of its own, so caches made under the one of an
    earlier read would be of no use."""
    argv = rerun_argv(stop13, at(monkeypatch, 5), "item13")
    at(monkeypatch, 6)
    fixed(stop13, XP2CACHE)
    gate = p1._sha256(stop13.proj / x_phase2.GATE_REPORT_REL)
    stop13.edit("public", lambda data: (data["g0x"]["labels"]["public"] if where == "record" else
                                        data["g0x"]["label_reads"]["public"][0]).__setitem__(GATE, gate))
    refused(stop13, capsys, "the gate report is that of the public labels record or of a label read", *argv)


def test_an_item_10_stop_has_no_rerun_path(sealed, monkeypatch, capsys):
    at(monkeypatch, 3)
    assert labels_with_a_bug(sealed, monkeypatch, 10) == x_g0x.EXIT_STOP
    approved = at(monkeypatch, 5)
    fixed(sealed, XP2CACHE)
    for trigger in ("item13", "other"):
        refused(sealed, capsys, "item 10 stop, which no T re-run answers", *rerun_argv(sealed, approved, trigger))


def test_an_item_10_stop_beside_a_label_join_stop_has_no_rerun_path(sealed, monkeypatch, capsys):
    """Items 10 and 12 (label_join) are computed together, so one record may hold both stops."""
    at(monkeypatch, 3)
    assert labels_with_a_bug(sealed, monkeypatch, 10, 12) == x_g0x.EXIT_STOP
    assert [r["item"] for r in x_g0x._record_stops(sealed.log()["g0x"]["labels"]["public"], "public")] == [10, 12]
    argv = rerun_argv(sealed, at(monkeypatch, 5), "label_join")
    fixed(sealed, XP2CACHE)
    refused(sealed, capsys, "item 10 stop, which no T re-run answers", *argv)


def test_rerun_binds_the_archive_of_item_9(sealed, monkeypatch, capsys):
    argv = rerun_argv(sealed, at(monkeypatch, 5))
    fixed(sealed, XP2CACHE)
    other = sealed.root / "shoreline" / "copy" / "public.tar.gz"
    p1._write(other, sealed.shoreline.read_bytes() + b"x")
    refused(sealed, capsys, "item 9", *argv[:-1], other)


# ------------------------------------------------------------------ the second seal: every rule binds to the latest one


def test_the_next_rerun_needs_a_fix_since_the_second_seal(second, monkeypatch, capsys):
    """The modules, the entry and the gate that a re-run compares are those of the seal it replaces (sheet S3 R2, R3):
    what generation 1 already answered does not count again."""
    w = second
    (seal0, seal1), gate = w.events("t_read_only"), p1._sha256(w.proj / x_phase2.GATE_REPORT_REL)
    assert (seal1["generation"], seal1["deviations_last_entry"], seal1[GATE]) == (1, 31, gate) and intact(w)
    assert seal0[GATE] != gate and seal0["producer_hashes"] != seal1["producer_hashes"]
    approved = at(monkeypatch, 9)
    at(monkeypatch, 10)
    fix = fixed(w, entry=32, gate=3)
    refused(w, capsys, "no producing module of the T caches changed since the seal", *rerun_argv(w, approved, fix=fix))
    change(w, XP2CACHE)
    refused(w, capsys, "DEVIATIONS entry 31 does not postdate the sealed generation", *rerun_argv(w, approved))
    add_gate(w, 2)
    refused(w, capsys, "the gate report is that of the seal", *rerun_argv(w, approved, fix=fix))
    add_gate(w, 3)
    stand_ins(w, monkeypatch)
    assert run(w, *rerun_argv(w, approved, fix=fix)) == 0, capsys.readouterr()
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["changed_modules"]) == (2, 1, [XP2CACHE])


def test_a_spoiled_second_seal_is_not_made_again_after_a_label_read(second, capsys):
    """DEC23 item 8 holds for every generation."""
    add_event(second, "supersede", file="x")
    for argv in (VERIFY, ["seal-t"]):
        refused(second, capsys, "the public labels were read", *argv)


def test_the_label_tool_alone_does_not_spoil_the_second_seal(second, capsys):
    change(second, XLABELS)
    refused(second, capsys, "would spoil the seal of generation 1 for nothing", "stale-reason", *ALL_KINDS, "--reason",
            "r", "--fix", "deviations:32")


# ------------------------------------------------------------------ rerun: the new generation


def test_a_rerun_equals_a_fresh_pass_t_on_the_fixed_code(stop13, worlds, tmp_path, monkeypatch, capsys):
    w, old, log = stop13, generation_tree(stop13), stop13.phase2()
    fix = fixed(w, XP2CACHE, XLABELS)
    approved = at(monkeypatch, 5)
    at(monkeypatch, 6)
    assert run(w, *rerun_argv(w, approved, "item13", fix)) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    sec = w.phase2()
    (rec,) = w.events("t_rerun")
    check_fields(rec)
    assert sec["events"][-1] == rec and f"t_rerun at phase2 event {len(sec['events']) - 1}" in out
    assert "whether that fix changes the phase-1 label results and that item7_ancillary, item8_masks" in out
    gate = p1._sha256(w.proj / x_phase2.GATE_REPORT_REL)
    assert {k: rec[k] for k in ("trigger", "fix", "reason", "approved", "generation", "previous", "abandoned",
                                "changed_modules", "deviation", "note", GATE)} == {
        "trigger": "item13", "fix": fix, "reason": "the cells are fixed", "approved": approved, "generation": 1,
        "previous": 0, "abandoned": [], "changed_modules": [XLABELS, XP2CACHE], "deviation": False,
        "note": "not a deviation (s0.2)", GATE: gate}
    assert rec["files"] == [{"name": n, "old_sha256": p1._sha256(w.path(o)), "new_sha256": p1._sha256(w.path(n))}
                            for o, n in zip(listed_files(w), listed_files(w, 1))]
    assert all(f["old_sha256"] != f["new_sha256"] for f in rec["files"])  # at least the provenance
    assert generation_tree(w) == old  # byte-identical, with the modes of the seal
    assert {k: sec[k] for k in log if k not in ("events", "updated_utc")} == {
        k: log[k] for k in log if k not in ("events", "updated_utc")}
    assert sec["events"][:len(log["events"])] == log["events"]
    assert set(sec) - set(log) == {tcl.gen_key(g, 1) for g in tcl.RECORD_GROUPS}
    want = {"trigger": "item13", "fix": fix, "approved": approved, "reason": "the cells are fixed"}
    for g in x_phase2.GROUPS:
        for r in sec[tcl.gen_key(g, 1)].values():
            check_fields(r, "rerun")
            assert r["rerun"] == want and r["generation"] == 1 and r[GATE] == gate

    fresh = worlds["sets"].copy(tmp_path / "fresh")
    shutil.copytree(w.code, fresh.code)
    shutil.copy(w.proj / x_phase2.GATE_REPORT_REL, fresh.proj / x_phase2.GATE_REPORT_REL)
    point_defaults(monkeypatch, fresh)
    assert [pass_t(fresh), run(fresh, "d-cells"), *[run(fresh, cmd) for cmd in INFER]] == [0] * 5
    assert shas(fresh) == shas(w, 1)


@pytest.mark.parametrize("trigger", ["gate_v", "extractor", "label_join", "crs", "other"])
def test_the_note_of_a_rerun_says_whether_it_is_a_deviation(sealed, monkeypatch, capsys, trigger):
    if trigger == "label_join":
        at(monkeypatch, 3)
        assert labels_with_a_bug(sealed, monkeypatch, 12) == x_g0x.EXIT_STOP
    if trigger == "gate_v":
        open_guard_record(sealed)
    argv = rerun_argv(sealed, at(monkeypatch, 5), trigger, fixed(sealed, DRIVER))
    stand_ins(sealed, monkeypatch)  # the scenes are the matter of the test above: copies of the records
    at(monkeypatch, 6)
    assert run(sealed, *argv) == 0, capsys.readouterr()
    rec = sealed.events("t_rerun")[-1]
    want = {"other": (True, "deviation"),
            "gate_v": (None, "open: the entry after the new gate V decides (DEC28 item 2)")}
    assert (rec["trigger"], rec["deviation"], rec["note"]) == (
        trigger, *want.get(trigger, (False, "not a deviation (s0.2)")))
    assert "phase-1 label results" not in capsys.readouterr().out


def copied(w: World, group: str, k: dict) -> List[str]:
    """Stand-in of _pass_t, _d_cells and _infer: the records of the sealed generation under the new one, without
    files."""
    def fn(data):
        sec = data["phase2"]
        sec[tcl.gen_key(group, k["generation"])] = {
            s: {**r, "generation": k["generation"], "rerun": k["rerun"],
                GATE: p1._sha256(w.proj / x_phase2.GATE_REPORT_REL)} for s, r in sec[group].items()}
    w.edit("public", fn)
    return []


def interrupt_at(mp: pytest.MonkeyPatch, n: int) -> list:
    """Ctrl-C at the n-th cache write; returns the list of writes."""
    real, seen = xrun.write_cache_npz, []

    def broken(*a, **k):
        seen.append(a[0])
        if len(seen) == n:
            raise KeyboardInterrupt
        return real(*a, **k)
    mp.setattr(xrun, "write_cache_npz", broken)
    return seen


def test_an_interrupted_rerun_goes_on_and_another_command_takes_the_next_number(sealed, monkeypatch, capsys):
    w = sealed
    fixed(w, XP2CACHE)
    gb.add_entry(w.proj, 32)
    approved, later = at(monkeypatch, 4), at(monkeypatch, 5)
    at(monkeypatch, 6)
    argv = rerun_argv(w, approved)
    with monkeypatch.context() as mp:
        interrupt_at(mp, 12)  # in the second scene
        assert run(w, *argv) == 3
    assert list(w.phase2()["pass_t_gen1"]) == w.t[:1] and w.events("t_rerun") == []
    assert run(w, *VERIFY) == 0  # the sealed generation is still the current one
    first, records = generation_tree(w, 1), w.phase2()["pass_t_gen1"]

    with monkeypatch.context() as mp:  # each command that is not the same one leaves generation 1
        calls = []
        mp.setattr(x_phase2, "_pass_t", lambda *a, **k: calls.append(k["generation"]) or (_ for _ in ()).throw(
            xrun.RunRefused("far enough")))
        others = [rerun_argv(w, approved, "crs"), rerun_argv(w, approved, fix="deviations:32"),
                  rerun_argv(w, later)]
        for other in others:
            refused(w, capsys, "far enough", *other)
        refused(w, capsys, "far enough", *rerun_argv(w, approved, reason="said in other words"))  # the same command
        add_gate(w, 3)
        refused(w, capsys, "far enough", *argv)
        add_gate(w, 2)
        assert calls == [2, 2, 2, 1, 2]

    with monkeypatch.context() as mp:
        seen = interrupt_at(mp, 10 ** 6)
        assert run(w, *argv) == 0, capsys.readouterr()
        assert len(seen) == 2 * 10 + 2 * 2 + 3 * 4  # two T scenes, the D scenes and the learned caches of T
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (1, 0, [])
    assert first.items() <= generation_tree(w, 1).items() and w.phase2()["pass_t_gen1"][w.t[0]] == records[w.t[0]]
    refused(w, capsys, "this re-run is done (generation 1): run x_phase2.py verify and seal-t", *argv)


def test_an_abandoned_generation_is_left_as_it_is(sealed, monkeypatch, capsys):
    w = sealed
    fixed(w, XP2CACHE)
    approved = at(monkeypatch, 4)
    at(monkeypatch, 6)
    with monkeypatch.context() as mp:
        interrupt_at(mp, 12)
        assert run(w, *rerun_argv(w, approved)) == 3
    w.path(tcl.dcells_root_rel(2)).mkdir()  # a root folder alone makes a number used, and so does a record group
    w.edit("public", lambda data: data["phase2"].__setitem__("t_item8_completion_gen3", {}))
    left, records = generation_tree(w, 1), {k: v for k, v in w.phase2().items() if k.endswith("_gen1")}
    assert run(w, *rerun_argv(w, approved, "crs")) == 0, capsys.readouterr()
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (4, 0, [1, 2, 3])
    assert "generation(s) [1, 2, 3] never sealed: left as they are" in capsys.readouterr().out
    assert generation_tree(w, 1) == left and records == {k: v for k, v in w.phase2().items() if k.endswith("_gen1")}
    at(monkeypatch, 7)
    assert run(w, *VERIFY) == 0
    at(monkeypatch, 8)
    assert run(w, "seal-t") == 0 and w.events("t_read_only")[-1]["generation"] == 4 and intact(w)

    add_gate(w, 5)  # the next fix replaces the new seal, and the old generations are not counted again
    gb.add_entry(w.proj, 33)
    change(w, XP2CACHE)
    argv = rerun_argv(w, at(monkeypatch, 9), fix="deviations:33")
    stand_ins(w, monkeypatch)
    assert run(w, *argv) == 0, capsys.readouterr()
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (5, 4, [])
    assert all("_gen4/" in n for n in w.events("t_read_only")[-1]["files"])


@pytest.mark.parametrize("other", [{GATE: "b" * 64}, {"fix": "deviations:30"}], ids=["gate", "fix"])
def test_a_generation_with_a_record_of_another_command_is_passed_over(sealed, monkeypatch, capsys, other):
    """Sheet S3 R4: an unfinished generation goes on only when every scene record is of this command and gate report."""
    w = sealed
    argv = rerun_argv(w, at(monkeypatch, 4), fix=fixed(w, XP2CACHE))
    at(monkeypatch, 5)
    mine = {"trigger": "extractor", "fix": "deviations:31", "approved": argv[argv.index("--approved") + 1],
            "reason": "r"}
    gate = p1._sha256(w.proj / x_phase2.GATE_REPORT_REL)

    def mixed(data):
        old = data["phase2"]["pass_t"]
        data["phase2"]["pass_t_gen1"] = {
            w.t[0]: {**old[w.t[0]], "generation": 1, "rerun": mine, GATE: gate},
            w.t[1]: {**old[w.t[1]], "generation": 1, "rerun": {**mine, "fix": other.get("fix", mine["fix"])},
                     GATE: other.get(GATE, gate)}}
    w.edit("public", mixed)
    stand_ins(w, monkeypatch)
    assert run(w, *argv) == 0, capsys.readouterr()
    (rec,) = w.events("t_rerun")
    assert (rec["generation"], rec["abandoned"]) == (2, [1])


def test_a_generation_that_fails_its_verification_is_replaced_by_the_next_fix(sealed, monkeypatch, capsys):
    """No dead end: the seal that the next re-run replaces is still the one of generation 0."""
    w = sealed
    fixed(w, XP2CACHE)
    argv = rerun_argv(w, at(monkeypatch, 4))
    at(monkeypatch, 5)
    assert run(w, *argv) == 0
    spoil(w, tcl.t_cache_path(w.t[0], "sea", 1))
    assert run(w, *VERIFY) == 4 and w.events("t_verification")[-1]["generation"] == 1
    release_last(w)
    refused(w, capsys, "run x_phase2.py verify --stage t-scores first", "seal-t")
    refused(w, capsys, "only x_phase2.py rerun writes new", "d-cells")
    fix = fixed(w, XP2CACHE, entry=32, gate=3)
    stand_ins(w, monkeypatch)
    assert run(w, *rerun_argv(w, at(monkeypatch, 6), fix=fix)) == 0, capsys.readouterr()
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (2, 0, [1])
    add_gate(w, 2)  # the first command once more, as it was given
    refused(w, capsys, "this re-run is done (generation 1)", *argv)


def stand_ins(w: World, mp: pytest.MonkeyPatch, during=None) -> None:
    """The scenes of a re-run as copies of the sealed records; ``during()`` runs while the D scenes are computed."""
    def call(*a, name, **k):
        if during is not None and name == "_d_cells":
            during()
        return copied(w, INFER[a[1]] if name == "_infer" else name[1:], k)
    for name in ("_pass_t", "_d_cells", "_infer"):
        mp.setattr(x_phase2, name, partial(call, name=name))


def test_a_cache_damaged_before_the_seal_of_a_rerun_needs_the_same_command_with_a_new_approval(sealed, monkeypatch,
                                                                                               capsys):
    """State G of section 20.27, no code changed: the recompute mode belongs to the time before the first seal."""
    w, fix = sealed, fixed(sealed, XP2CACHE)
    argv = rerun_argv(w, at(monkeypatch, 4), fix=fix)
    at(monkeypatch, 5)
    assert run(w, *argv) == 0
    spoil(w, tcl.t_cache_path(w.t[0], "bmax", 1))
    assert run(w, *VERIFY) == 4
    release_last(w)
    refused(w, capsys, "only x_phase2.py rerun writes new", *shoreline_argv(w), "--scene", w.t[0], *SUPER)
    refused(w, capsys, "this re-run is done (generation 1)", *argv)
    argv = rerun_argv(w, at(monkeypatch, 6), fix=fix)
    at(monkeypatch, 7)
    assert run(w, *argv) == 0, capsys.readouterr()
    rec = w.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (2, 0, [1])
    for hours, step in ((8, VERIFY), (9, ("seal-t",))):
        at(monkeypatch, hours)
        assert run(w, *step) == 0, capsys.readouterr()


@pytest.mark.parametrize("items, text", [
    ((13,), "a DEVIATIONS entry of its own"), ((12,), "a DEVIATIONS entry of its own"),
    ((10,), "item 10 stop, which no T re-run answers"),
    ((), "is not later than the seal, the gate report, the labels record and every label read")],
    ids=["13", "12", "10", "clean"])
def test_what_the_labels_say_during_a_rerun_is_not_passed_over(sealed, monkeypatch, capsys, items, text):
    """DEC23 item 2: the seal stands until t_rerun is written, so a labels run that began before the fix (after it none
    begins, sheet S6 R21) may end meanwhile. Its stop is not answered by the entry and the approval that came before it:
    no t_rerun record, and the next command, with an entry and an approval of its own, takes the next number."""
    w = sealed
    argv = rerun_argv(w, at(monkeypatch, 4), fix=fixed(w, XP2CACHE))
    at(monkeypatch, 5)

    def during():
        at(monkeypatch, 6)
        assert labels(w) == 2
        with monkeypatch.context() as mp:
            mp.setattr(x_g0x, "_refuse_superseded_caches", lambda phase2: None)  # asked before the fix
            assert (labels_with_a_bug(w, monkeypatch, *items) if items else labels(w)) == (4 if items else 0)
    with monkeypatch.context() as mp:
        stand_ins(w, mp, during)
        capsys.readouterr()
        assert run(w, *argv) == 2
    assert text in capsys.readouterr().err and w.events("t_rerun") == [] and intact(w)
    assert set(w.phase2()["pass_t_gen1"]) == set(w.t)
    if items == (13,):
        add_gate(w, 3)
        argv = rerun_argv(w, at(monkeypatch, 7), "item13", gb.add_entry(w.proj, 32))
        at(monkeypatch, 8)
        stand_ins(w, monkeypatch)
        assert run(w, *argv) == 0, capsys.readouterr()
        (rec,) = w.events("t_rerun")
        assert (rec["generation"], rec["abandoned"], rec["fix"]) == (2, [1], "deviations:32")


@pytest.mark.parametrize("seal_it", [False, True])
def test_a_stop_of_the_labels_that_came_after_the_t_rerun_record_has_a_fix_of_its_own(sealed, monkeypatch, capsys,
                                                                                    seal_it):
    """DEC23 item 2, sheet S6 R22: the labels run began before the re-run and stopped after its t_rerun record. The
    entry of that re-run is older than the stop, so the labels take no t_rerun:<N> of it; a re-run with an entry written
    after the stop goes on as long as generation 1 is not sealed, since it is compared with the seal of generation 0."""
    w, real = sealed, gb.xlabels.read_label_file

    def during(path, *, gate):
        fix, approved = fixed(w, XP2CACHE), at(monkeypatch, 4)
        at(monkeypatch, 5)
        assert run(w, *rerun_argv(w, approved, fix=fix)) == 0
        return real(path, gate=gate)
    at(monkeypatch, 3)
    with monkeypatch.context() as mp:
        mp.setattr(gb.xlabels, "read_label_file", during)
        assert labels_with_a_bug(w, monkeypatch) == x_g0x.EXIT_STOP
    assert event_kinds(w)[-1] == "t_rerun" and w.log()["g0x"]["labels"]["public"]["deviations_last_entry"] == 31
    trigger = f"t_rerun:{len(w.phase2()['events']) - 1}"
    at(monkeypatch, 6)
    if seal_it:
        assert [run(w, *VERIFY), run(w, "seal-t")] == [0, 0]
        add_gate(w, 3)
        at(monkeypatch, 6.5)
        capsys.readouterr()
        assert labels(w, "--rerun-after-fix", "deviations:31", "--trigger", trigger) == 2
        assert "entry 31 does not postdate the public labels record it answers" in capsys.readouterr().err
    add_gate(w, 3)
    fix = gb.add_entry(w.proj, 32)
    argv = rerun_argv(w, at(monkeypatch, 7), "item13", fix)
    at(monkeypatch, 8)
    if seal_it:
        refused(w, capsys, "no producing module of the T caches changed since the seal", *argv)  # the author decides
    else:
        stand_ins(w, monkeypatch)
        assert run(w, *argv) == 0, capsys.readouterr()
        rec = w.events("t_rerun")[-1]
        assert (rec["generation"], rec["previous"], rec["fix"]) == (2, 0, fix)


def test_a_rerun_whose_seal_or_code_changed_meanwhile_writes_no_record(sealed, monkeypatch, capsys):
    w = sealed
    argv = rerun_argv(w, at(monkeypatch, 4), fix=fixed(w, XP2CACHE))
    at(monkeypatch, 5)

    def seal_again():
        w.edit("public", lambda data: data["phase2"]["events"].append({**w.events("t_read_only")[0], "note": "again"}))
    for during in (lambda: change(w, DRIVER), seal_again):
        with monkeypatch.context() as mp:
            stand_ins(w, mp, during)
            capsys.readouterr()
            assert run(w, *argv) == 2
        assert "changed while this re-run ran" in capsys.readouterr().err and w.events("t_rerun") == []


def test_a_rerun_interrupted_in_its_first_scene_starts_the_next_number(sealed, monkeypatch, capsys):
    """Without a scene record nothing says which command began generation 1."""
    fixed(sealed, XP2CACHE)
    argv = rerun_argv(sealed, at(monkeypatch, 4))
    at(monkeypatch, 5)
    with monkeypatch.context() as mp:
        interrupt_at(mp, 4)
        assert run(sealed, *argv) == 3
    left = generation_tree(sealed, 1)
    assert run(sealed, *argv) == 0, capsys.readouterr()
    rec = sealed.events("t_rerun")[-1]
    assert (rec["generation"], rec["previous"], rec["abandoned"]) == (2, 0, [1])
    assert generation_tree(sealed, 1) == left and left


def test_a_stop_in_a_rerun_leaves_no_rerun_record(sealed, monkeypatch):
    fixed(sealed, XP2CACHE)
    argv = rerun_argv(sealed, at(monkeypatch, 4))
    at(monkeypatch, 5)
    edit_item(sealed, "public", sealed.t[0], 8, lambda r: r["details"].__setitem__("n_cells", 7))
    stopped(sealed, "item8_grid", *argv, scene=sealed.t[0], new=["member_log"])
    assert sealed.events("t_rerun") == []


# ------------------------------------------------------------------ release and stale-reason


def test_release_answers_named_open_stops_only(sw, capsys):
    for reason in ("raster_counts", "item7"):
        add_event(sw, "stop", step="pass-t", reason=reason, scene=sw.t[0], message="m")
    hold_restream(sw)  # release runs with every hold
    why = ["--reason", "the folder was streamed again", "--fix", "deviations:31"]
    for argv, text in ((why, "names each stop record once"), (["--stop-index", "1", "--stop-index", "1", *why], "once"),
                       (["--stop-index", "0", *why], "phase2 event(s) [0] are not open driver holds; open: [1, 2]"),
                       (["--stop-index", "1", "--stop-index", "7", *why], "phase2 event(s) [7]"),
                       (["--stop-index", "1"], "release needs --reason TEXT and --fix REF"),
                       (["--stop-index", "1", *why[:2]], "release needs --reason TEXT and --fix REF"),
                       (["--stop-index", "1", "--reason", " ", *why[2:]], "release needs")):
        refused(sw, capsys, text, "release", *argv)
    assert run(sw, "release", "--stop-index", "2", *why) == 0
    rec = sw.phase2()["events"][-1]
    check_fields(rec)
    stop = sw.phase2()["events"][2]
    assert rec["stop_index"] == 2 and rec["stop"] == {k: stop[k] for k in ("step", "reason", "scene", "utc")}
    assert (rec["reason"], rec["fix"], rec[GATE]) == (why[1], why[3], p1._sha256(sw.proj / x_phase2.GATE_REPORT_REL))
    out = capsys.readouterr().out
    assert f"released event 2: item7 ({sw.t[0]})" in out and "1 open driver hold(s) left: event 1: raster_counts" in out
    refused(sw, capsys, "phase2 event(s) [2] are not open", "release", "--stop-index", "2", *why)
    for reason in ("raster_counts", "item7"):
        add_event(sw, "stop", step="pass-t", reason=reason, scene=sw.t[1], message="m")
    left = [h["index"] for h in xp2run.Phase2Log().open_holds()]
    assert len(left) == 3 and run(sw, "release", *[x for i in left for x in ("--stop-index", i)], *why) == 0
    assert xp2run.Phase2Log().open_holds() == []
    assert [e["stop_index"] for e in sw.events("release")] == [2, *left]


def test_release_does_not_look_at_the_phase_1_caches(sw):
    """The stop phase1_caches_changed can be released, after which the next step finds the change again."""
    name = replace_cache(sw, sw.d[0], "geometry", lambda a, m: m.__setitem__("x", 1), verified=False)
    for _ in range(2):
        assert run(sw, "sets") == 4 and name in sw.phase2()["events"][-1]["message"]
        release_last(sw)


def test_stale_reason_logs_one_chain_per_changed_module(dw, monkeypatch, capsys):
    own_code(dw)
    old = xrun.module_hashes([XP2CACHE, XLABELS])
    why = ["--reason", "a comment only", "--fix", "deviations:31"]
    refused(dw, capsys, "is stale in generation 0: nothing to log", "stale-reason", "--kind", "bmax", *why)
    change(dw, XP2CACHE, XLABELS)
    for argv, text in ((why, "names each cache kind"), (["--kind", "sea", "--kind", "sea", *why], "covers once"),
                       (["--kind", "sea"], "stale-reason needs --reason TEXT and --fix REF")):
        refused(dw, capsys, text, "stale-reason", *argv)
    hold_driver(dw)  # it runs with open holds, also of a re-stream
    hold_restream(dw)
    n = len(dw.phase2()["events"])
    assert run(dw, "stale-reason", "--kind", "bmax", "--kind", "cfar_cells_400", *why) == 0
    new, now = dw.phase2()["events"][n:], xrun.module_hashes([XP2CACHE, XLABELS])
    assert [e["module"] for e in new] == [XLABELS, XP2CACHE]  # before the seal the label tool counts like the rest
    for e in new:
        check_fields(e)
        assert e["entries"] == [{"old_sha256": old[e["module"]], "new_sha256": now[e["module"]], "reason": why[1],
                                 "fix": why[3], "kinds": ["bmax", "cfar_cells_400"],
                                 "gate_report_sha256": p1._sha256(dw.proj / x_phase2.GATE_REPORT_REL)}]
    out = capsys.readouterr().out
    assert "run x_phase2.py verify and seal-t (again)" in out
    rest = [k for k in T_KINDS if k not in ("bmax", "cfar_cells_400")]
    assert f"no reason for the kinds {rest}: verify still refuses" in out
    refused(dw, capsys, "nothing to log", "stale-reason", "--kind", "bmax", *why)
    change(dw, XP2CACHE)
    refused(dw, capsys, "invalid choice", "stale-reason", "--kind", "geometries", *why)
    assert run(dw, "stale-reason", "--kind", "bmax", *why) == 0  # the chain goes on from the last reason
    last = dw.phase2()["events"][-1]["entries"]
    assert [(e["old_sha256"], e["kinds"]) for e in last] == [(now[XP2CACHE], ["bmax"])]


def test_stale_reason_reads_the_d_cells_too(dw, monkeypatch):
    """The fine cells of D were made by the code before the fix, those of T after it."""
    own_code(dw)
    old = xrun.module_hashes([XP2CACHE])[XP2CACHE]
    change(dw, XP2CACHE)
    add_gate(dw)
    for sid in dw.t:
        assert pass_t(dw, "--scene", sid, *SUPER) == 0
    why = ["--reason", "a comment only", "--fix", "deviations:31"]
    assert run(dw, "stale-reason", "--kind", "bmax", *why) == 2
    assert run(dw, "stale-reason", "--kind", "cfar_cells_160", *why) == 0
    (rec,) = dw.events("stale_reason")
    assert [e["old_sha256"] for e in rec["entries"]] == [old]


@pytest.mark.parametrize("gone", [False, True])
def test_stale_reason_trusts_only_the_files_of_the_records(dw, monkeypatch, capsys, gone):
    own_code(dw)
    change(dw, XP2CACHE)
    name = tcl.t_cache_path(dw.t[1], "groups")
    if gone:
        dw.path(name).rename(dw.base / "groups.npz")
    else:
        spoil(dw, name)
    refused(dw, capsys, f"{name} is not the file of its scene record", "stale-reason", "--kind", "groups",
            "--reason", "r", "--fix", "deviations:31")


SEALED_AND_READ = ("was sealed and the public labels were read: a stale_reason record could only spoil the seal, no "
                   "second seal follows (DEC23 item 8); x_phase2.py rerun makes new caches, or take the change back")


def test_stale_reason_while_the_seal_stands(sealed, monkeypatch, capsys):
    why = ["stale-reason", "--kind", "geometry", "--reason", "a comment", "--fix", "deviations:31"]
    change(sealed, XG0X)
    refused(sealed, capsys, x_phase2.LABEL_TOOL_ROUTE, *why)
    add_event(sealed, "stop", step="verify", reason="verification_failed", message="m")
    refused(sealed, capsys, "would spoil the seal of generation 0", *why)  # an open hold does not spoil a seal
    release_last(sealed)
    change(sealed, XP2CACHE)
    assert run(sealed, *why) == 0
    assert [e["module"] for e in sealed.events("stale_reason")] == [XG0X, XP2CACHE] and not intact(sealed)
    assert "verify and seal-t (again)" in capsys.readouterr().out
    change(sealed, XLABELS)
    assert run(sealed, *why) == 0  # the seal is spoiled already: the next verification needs the reason
    assert sealed.events("stale_reason")[-1]["module"] == XLABELS
    read_labels(sealed)  # a read is enough, and a spoiled seal is one too
    change(sealed, XLABELS)
    refused(sealed, capsys, f"generation 0 {SEALED_AND_READ}", *why)


@pytest.mark.parametrize("module", [XCFAR, "src/sarscreen/xview3.py", XP2CACHE, DRIVER])
def test_no_stale_reason_once_the_labels_were_read_and_the_generation_is_sealed(second, capsys, module):
    """Sheet S6 R7': DEC23 item 8 allows no second seal then, so a record could only spoil the one that stands, whatever
    the module; also once something else has spoiled it. The change taken back, everything is as before."""
    w, argv = second, ["stale-reason", *ALL_KINDS, "--reason", "a comment", "--fix", "deviations:32"]
    code = (w.code / module).read_bytes()
    fixed(w, module, entry=32, gate=3)
    refused(w, capsys, f"generation 1 {SEALED_AND_READ}", *argv)
    assert intact(w) and run(w, *VERIFY) == 0
    out = capsys.readouterr().out
    assert "needs x_phase2.py rerun" in out and "x_phase2.py stale-reason" not in out
    assert all((text in out) is (module in D_PRODUCERS) for text in (
        f"{module} made the phase-1 caches of D", "d_producer_changed", "x_phase1.py stale-reason",
        "x_phase1.py verify --stage all"))
    (w.code / module).write_bytes(code)
    assert run(w, *VERIFY) == 0 and "changed since" not in capsys.readouterr().out
    change(w, module)
    add_event(w, "supersede", file="x")
    refused(w, capsys, f"generation 1 {SEALED_AND_READ}", *argv)


def test_before_the_labels_a_stale_reason_for_a_producer_of_d_needs_a_new_seal(sealed, monkeypatch, capsys):
    """QA6: an output-neutral change. The text says that a re-run stops, and names the phase-1 route that opens it."""
    change(sealed, XCFAR)
    assert run(sealed, *VERIFY) == 0
    out = capsys.readouterr().out
    assert "needs x_phase2.py stale-reason, then verify and seal-t again" in out and "d_producer_changed" in out
    assert "x_phase1.py stale-reason" in out and "x_phase1.py verify --stage all" in out
    at(monkeypatch, 3)
    assert run(sealed, "stale-reason", *ALL_KINDS, "--reason", "a comment", "--fix", "deviations:31") == 0
    assert [run(sealed, *VERIFY), run(sealed, "seal-t")] == [0, 0] and intact(sealed)


def test_stale_reason_is_about_the_newest_generation(sealed, monkeypatch, capsys):
    why = ["stale-reason", "--kind", "geometry", "--reason", "a comment", "--fix", "deviations:31"]
    fixed(sealed, XP2CACHE)
    argv = rerun_argv(sealed, at(monkeypatch, 4))
    at(monkeypatch, 5)
    assert run(sealed, *argv) == 0
    refused(sealed, capsys, "is stale in generation 1: nothing to log", *why)
    change(sealed, XLABELS)
    read_labels(sealed)
    assert run(sealed, *why) == 0  # generation 1 has no seal yet, so its first seal still follows
    assert "of generation 1" in capsys.readouterr().out


@pytest.mark.parametrize("field", [{"generation": "1"}, {}, {"generation": 0}, {"generation": True}],
                         ids=["text", "missing", "zero", "bool"])
def test_stale_reason_refuses_a_damaged_rerun_record(sealed, capsys, field):
    """DEC23 item 6: a damaged t_rerun record blocks until the author decides."""
    change(sealed, XP2CACHE)
    add_event(sealed, "t_rerun", **field)
    refused(sealed, capsys, "a t_rerun event holds no generation of 1 or more", "stale-reason", *ALL_KINDS, "--reason",
            "r", "--fix", "deviations:31")


# ------------------------------------------------------------------ open-guard


def outside_pytest(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(xguard, "PYTEST_ENV", "X_PHASE2_TEST_NO_SUCH_VARIABLE")


def guard_code(w: World, mp: pytest.MonkeyPatch) -> None:
    """What the guard reads of the code: the producing modules as they are now, a stub of every planned test file and a
    full gate report; no outcome script."""
    for m in xp2run.INFER_PRODUCERS:
        tg._write(w.proj / m, (w.code / m).read_text(encoding="utf-8"))
    for t in xguard.PLANNED_TEST_FILES:
        tg._write(w.proj / t, "def test_stub():\n    pass\n")
    for script, tests in xguard.OUTCOME_TEST_FILES.items():
        for t in tests:
            tg._write(w.proj / t, f"import {Path(script).stem}\n\n\ndef test_stub():\n    pass\n")
    for name in ("conftest.py", "pytest.ini"):
        tg._write(w.proj / name, f"# stand-in of {name}\n")
    tg._report(w.proj)
    mp.setattr(xroot, "REQUIRED_TEST_FILES", tuple(xguard.PLANNED_TEST_FILES))
    real = xroot.junit_status
    mp.setattr(xroot, "junit_status", lambda report, project, *, required: real(report, project, required, {}, {}))


def ready_for_guard(w: World, mp: pytest.MonkeyPatch, entry: int = 37) -> list:
    """The steps after a good labels record (plan P2-26) with the real tools, the entry that logs it included (its
    number is given; None: not written); returns the open-guard command. Only the six outcome scripts are missing
    then."""
    at(mp, 10)
    assert run(w, "check", "--rasters") == 0
    guard_code(w, mp)
    if entry is not None:
        gb.add_entry(w.proj, entry)
    approved = at(mp, 11)
    at(mp, 12)
    outside_pytest(mp)
    return ["open-guard", "--table1-code-complete", "--approved", approved]


def outcome_scripts(w: World) -> None:
    for script in xguard.OUTCOME_SCRIPTS:
        tg._write(w.proj / script, "X = 1\n")


def test_open_guard_hands_the_options_to_the_guard(gw, monkeypatch):
    seen = []

    def opened(project, log, **k):
        seen.append((project, log.path, k))
        return SimpleNamespace(gate_report_sha256="c" * 64, generation=2, approved=k["approved"])
    monkeypatch.setattr(xguard, "open_outcome_gate", opened)
    assert run(gw, "open-guard") == 0
    assert run(gw, "open-guard", "--table1-code-complete", "--approved", "U") == 0
    for (project, path, k), flag, approved in zip(seen, (False, True), (None, "U")):
        assert project == gw.proj and path == gw.log_path("public") and k["gate"].root == gw.root
        assert (k["table1_code_complete"], k["approved"]) == (flag, approved)
        assert set(k["environment"]) == {"pins", "macos", "python", "seeds", "machine"}
    text = (gw.proj / "logs" / "x_phase2_checks_phase2_summary.txt").read_text()
    assert "open for the gate report cccccccccccc... (T caches of generation 2, approved U)" in text


def test_open_guard_prints_one_line_per_condition(sealed, monkeypatch, capsys):
    refused(sealed, capsys, "refused during a pytest run", "open-guard")
    outside_pytest(monkeypatch)
    hold_driver(sealed)  # the guard itself names the holds, with everything else that fails
    hold_restream(sealed)
    refused(sealed, capsys, "condition (5) hold: 1 open driver hold(s)", "open-guard", "--table1-code-complete")
    assert run(sealed, "open-guard") == 2
    lines = capsys.readouterr().err.strip().splitlines()
    assert lines[0].startswith("refused at step open-guard: ")
    names = [x.split(" ")[2].rstrip(":") for x in lines[1:]]
    assert all(x.startswith("condition (") for x in lines[1:])
    assert {"hold", "restream_pending", "labels_record_missing", "outcome_script_missing", "table1_flag",
            "entry37_missing"} <= set(names)


def test_open_guard_refuses_whatever_the_plan_lists_and_then_opens_once(sealed, monkeypatch, capsys):
    """The refusals of plan P2-04 one by one, on a world in which the guard opens otherwise."""
    w = sealed
    at(monkeypatch, 3)
    assert labels(w) == 0, capsys.readouterr()
    argv = ready_for_guard(w, monkeypatch)
    outcome_scripts(w)
    saved, hour = w.log(), lambda h: x_download._utc(NOW + timedelta(hours=h))
    rec = saved["g0x"]["labels"]["public"]
    script, stub = w.proj / xguard.OUTCOME_SCRIPTS[0], w.proj / xguard.OUTCOME_TEST_FILES[xguard.OUTCOME_SCRIPTS[0]][0]

    def names(*a):
        before = tree(w.proj)
        capsys.readouterr()
        assert run(w, *a) == 2
        assert tree(w.proj) == before
        return {x.split(" ")[2].rstrip(":") for x in capsys.readouterr().err.strip().splitlines()[1:]}

    def in_log(fn):
        w.edit("public", fn)
        got = names(*argv)
        w.put(saved)
        return got

    def moved(p):
        p.rename(w.base / p.name)
        got = names(*argv)
        (w.base / p.name).rename(p)
        return got
    assert names("open-guard", *argv[2:]) == {"table1_flag"}
    assert names(*argv[:2]) == {"approval_missing"}
    assert names(*argv[:3], hour(13)) == {"approval_in_future"}
    assert {"approval_before_labels", "approval_before_raster_check"} <= names(*argv[:3], hour(2.5))
    assert "t_caches_unsealed" in in_log(lambda d: d["phase2"]["events"].pop(
        [e["kind"] for e in d["phase2"]["events"]].index("t_read_only")))
    assert "labels_record_missing" in in_log(lambda d: d["g0x"].pop("labels"))
    assert in_log(lambda d: d["g0x"]["labels"]["public"].__setitem__("checked_utc", hour(1))) == {"labels_before_seal"}
    assert in_log(lambda d: d["g0x"]["labels"]["public"]["results"][0].__setitem__("consequence", "stop")) == {
        "labels_record_stops"}
    assert "outcome_script_missing" in moved(script) and "outcome_tests_missing" in moved(stub)
    os.utime(script, (NOW.timestamp(), NOW.timestamp()))  # edited after the gate report
    assert names(*argv) == {"report_stale"}
    outcome_scripts(w)
    assert run(w, *argv) == 0, capsys.readouterr()
    assert w.log()["g0x"]["labels"]["public"] == rec and len(w.phase2()["guard_open"]) == 1
    assert names(*argv) == {"already_open"}


def test_the_entry_of_a_fix_is_not_the_entry_of_the_guard(sealed, monkeypatch, capsys):
    """Plan P2-24 writes entry 36 before the label parse, so the fix of a stop of the labels gets number 37; the entry
    that logs the label read and the approval of the guard (P2-26 step 3) is still to come, under the next number."""
    w = sealed
    gb.add_entry(w.proj, 36)
    at(monkeypatch, 3)
    assert labels_with_a_bug(w, monkeypatch) == x_g0x.EXIT_STOP
    fix = fixed(w, XG0X, entry=37)
    at(monkeypatch, 6)
    assert labels(w, "--rerun-after-fix", fix, "--trigger", "item13") == 0, capsys.readouterr()
    argv = ready_for_guard(w, monkeypatch, None)
    outcome_scripts(w)
    assert run(w, *argv) == 2
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 2 and lines[1].startswith("condition (8) entry37_missing: "), lines
    gb.add_entry(w.proj, 38)
    assert run(w, *argv) == 0, capsys.readouterr()
    (rec,) = w.phase2()["guard_open"].values()
    assert rec["entry37"] == 38 == rec["deviations"]["last_entry"]


@pytest.mark.parametrize("module, problem", [
    (XCFAR, "(5) t_caches_stale"), (XP2CACHE, "(5) t_caches_stale"), (DRIVER, "(5) t_caches_stale"),
    (XLABELS, "(6) labels_tool_changed"), (XG0X, "(6) labels_tool_changed")])
def test_the_guard_does_not_open_after_a_change_of_the_code(sealed, monkeypatch, capsys, module, problem):
    """DEC22 item 3: a changed producing module needs new caches or the author, and the guard says so like rerun and
    verify. A change of the label tool leaves the T caches as sealed, but not the labels record that it made."""
    w = sealed
    at(monkeypatch, 3)
    assert labels(w) == 0
    fixed(w, module)
    argv = ready_for_guard(w, monkeypatch)
    outcome_scripts(w)
    capsys.readouterr()
    assert run(w, *argv) == 2
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 2 and lines[1].startswith(f"condition {problem}: ") and module in lines[1], lines


@pytest.mark.parametrize("module", [XLABELS, XG0X])
@pytest.mark.parametrize("owner, step", [(tcl, "t_seal_problems"), (x_g0x, "run_labels")])
def test_the_label_tool_is_changed_while_the_labels_run_goes_on(sealed, monkeypatch, capsys, owner, step, module):
    """The record names the files as they were before the sealed caches are hashed again and the rasters are decoded:
    the code in memory, not what was written to the disk meanwhile."""
    w, real = sealed, getattr(owner, step)
    old = xrun.module_hashes(xphase2.LABEL_TOOL_FILES)

    def edited(*a, **k):
        out = real(*a, **k) if owner is tcl else None
        change(w, module)
        return out if owner is tcl else real(*a, **k)

    at(monkeypatch, 3)
    with monkeypatch.context() as m:
        m.setattr(owner, step, edited)
        assert labels(w) == 0, capsys.readouterr()
    assert w.log()["g0x"]["labels"]["public"]["label_tool_hashes"] == old != xrun.module_hashes(old)
    fixed(w)
    argv = ready_for_guard(w, monkeypatch)
    outcome_scripts(w)
    capsys.readouterr()
    assert run(w, *argv) == 2
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 2 and lines[1].startswith("condition (6) labels_tool_changed: ") and module in lines[1], lines


@pytest.mark.parametrize("module", [XLABELS, XG0X])
def test_the_guard_opens_after_a_fix_of_the_label_tool_before_the_labels(sealed, monkeypatch, capsys, module):
    """DEC23 item 10: the sealed T caches stay, and the labels record is made by the fixed tool."""
    w = sealed
    fixed(w, module)
    at(monkeypatch, 3)
    assert labels(w) == 0, capsys.readouterr()
    argv = ready_for_guard(w, monkeypatch)
    outcome_scripts(w)
    assert run(w, *argv) == 0, capsys.readouterr()
    (rec,) = w.phase2()["guard_open"].values()
    assert rec["stale_modules"] == [module]


# ------------------------------------------------------------------ the chain with the real tools


def test_the_label_tool_alone_is_fixed_without_a_rerun(stop13, monkeypatch, capsys):
    """DEC23 item 10: no stale reason, no T re-run; the T caches stay sealed and the labels run again."""
    w, caches = stop13, tree(stop13.proj / "cache")
    fix = fixed(w, XG0X)
    approved = at(monkeypatch, 5)
    at(monkeypatch, 6)
    refused(w, capsys, x_phase2.LABEL_TOOL_ROUTE, *rerun_argv(w, approved, "item13", fix))
    refused(w, capsys, x_phase2.LABEL_TOOL_ROUTE, "stale-reason", "--kind", "landmask", "--reason", "r", "--fix", fix)
    before = w.phase2()
    assert run(w, *VERIFY) == 0 and x_phase2.LABEL_TOOL_ROUTE in capsys.readouterr().out
    assert w.phase2() == before
    assert labels(w) == x_g0x.EXIT_STOP  # held by its stop
    assert labels(w, "--rerun-after-fix", fix, "--trigger", "item13") == 0, capsys.readouterr()
    rec = w.log()["g0x"]["labels"]["public"]
    assert (rec["rerun"]["trigger"], rec["rerun"]["fix"]) == ("item13", fix) and not x_g0x._record_stops(rec, "public")
    assert intact(w) and tree(w.proj / "cache") == caches and event_kinds(w) == [e["kind"] for e in before["events"]]


def test_a_stop_of_the_labels_is_answered_through_a_t_rerun_up_to_the_guard(stop13, monkeypatch, capsys):
    """check, sets, pass-t, d-cells, verify, seal-t and the stopped labels run are the snapshots; then the fix, rerun,
    verify, seal-t, the labels with t_rerun:<N>, check --rasters and open-guard, each with the real tool."""
    w = stop13
    assert event_kinds(w) == EVENTS_OF_DONE + ["t_verification", "t_read_only"]
    locks, at_seal = 2 * len(INFER) * ["mps_lock"], len(EVENTS_OF_DONE) + 1
    assert [r["item"] for r in x_g0x._record_stops(w.log()["g0x"]["labels"]["public"], "public")] == [13]
    sealed_files = generation_tree(w)
    fix = fixed(w, XP2CACHE, XG0X)
    approved = at(monkeypatch, 5)
    at(monkeypatch, 6)
    trigger = f"t_rerun:{len(w.phase2()['events']) + 1 + len(locks)}"
    rerun_labels = ["--rerun-after-fix", fix, "--trigger", trigger]
    assert labels(w, *rerun_labels) == 2
    assert run(w, *rerun_argv(w, approved, "item13", fix)) == 0, capsys.readouterr()
    assert event_kinds(w)[at_seal + 1:] == ["member_log", *locks, "t_rerun"]
    assert labels(w, *rerun_labels) == 2  # generation 1 is not sealed
    at(monkeypatch, 7)
    assert run(w, "seal-t") == 2
    assert run(w, *VERIFY) == 0, capsys.readouterr()
    at(monkeypatch, 8)
    assert run(w, "seal-t") == 0, capsys.readouterr()
    assert intact(w) and w.events("t_read_only")[-1]["generation"] == 1 and generation_tree(w) == sealed_files
    at(monkeypatch, 9)
    for argv in (["--rerun-after-fix", fix, "--trigger", "item13"],  # the one way through
                 ["--rerun-after-fix", "deviations:30", "--trigger", trigger],
                 ["--rerun-after-fix", fix, "--trigger", f"t_rerun:{at_seal}"]):
        assert labels(w, *argv) == 2, argv
    assert labels(w, *rerun_labels) == 0, capsys.readouterr()
    rec = w.log()["g0x"]["labels"]["public"]
    assert rec["t_generation"] == 1 and rec["previous"]["t_generation"] == 0 and rec["accepted"] == w.t
    for argv in (["seal-t"], rerun_argv(w, approved, "item13", fix)):
        assert run(w, *argv) == 2

    argv = ready_for_guard(w, monkeypatch)
    log = w.log()
    capsys.readouterr()
    assert run(w, *argv) == 2
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 2 and lines[1].startswith("condition (3) outcome_script_missing: 6 of 6 missing"), lines
    assert w.log() == log
    outcome_scripts(w)  # with them, and nothing else, it opens
    assert run(w, *argv) == 0, capsys.readouterr()
    (rec,) = w.phase2()["guard_open"].values()
    assert rec["generation"] == 1 and rec["approved"] == argv[-1]
    assert run(w, *argv) == 2 and "already_open" in capsys.readouterr().err


# ------------------------------------------------------------------ constants and source scans


def test_the_constants_of_the_rule_and_the_planned_sizes(worlds):
    assert rule_v3.MAX_LOCATIONS == 50 and rule_v3.LOCATION_IOU == 0.5 and rule_v3.TIMING_SIZE == 10
    assert xp2cache.CHOSEN == "V1" and tuple(xp2cache.FINE_CELLS) == tuple(xphase1.ABLATION_CELLS) == (400, 160)
    assert x_phase2.P2_HOLD_FREE == ("check", "release", "stale-reason")
    assert (x_g0x.D_SIZE, x_g0x.T_SIZE, x_g0x.T_MIN) == (20, 30, 20)
    w, full = worlds["done"], 29_400 * 24_400 / (1600 * 1600)  # a large scene against the padded synthetic one
    for group, folder, planned in (("pass_t", "xview3_t", x_phase2.PASS_T_SCENE_PLANNED),
                                   ("d_cells", "xview3_dcells", x_phase2.D_CELLS_SCENE_PLANNED)):
        for sid in w.phase2()[group]:
            files = [xrun.read_cache_npz(p)[0] for p in (w.proj / "cache" / folder / sid).iterdir()]
            assert sum(a.nbytes for f in files for a in f.values()) * full < planned


SOURCE = (PROJECT / "scripts" / "x_phase2.py").read_text(encoding="utf-8")


def test_the_driver_imports_no_label_module_and_no_phase_1_driver():
    names = set()
    for node in ast.walk(ast.parse(SOURCE)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module, *(a.name for a in node.names)}
    assert not names & {"x_phase1", "xlabels", "xp2labels", "xexit", "xphase1b", "torch", "ultralytics", "pandas"}
    assert not any(n.startswith(("xlabel", "xp2label")) for n in names if n)


def test_open_guard_is_a_thin_handler():
    """The driver is a producing module: the guard itself lives in xguard, which is none."""
    assert SOURCE.count("open_outcome_gate(") == 1 and xguard.GUARD_KIND not in SOURCE
    assert "src/sarscreen/xguard.py" not in xp2run.P2_PRODUCERS


def test_the_source_names_no_other_variant_no_link_and_no_user_path():
    for text in ('"V2"', '"V3"', "'V2'", "'V3'", "scene_masks", "http", "/Users/", "shutil", "rmtree", "unlink",
                 "os.remove", "data/xview3", "xview3_lists", "CACHE_PRODUCERS"):
        assert text not in SOURCE, text
    assert SOURCE.isascii() and "data_root(" in SOURCE
    assert all(f in xp2run.P2_PRODUCERS for f in ("scripts/x_phase2.py", "src/sarscreen/xp2cache.py"))
