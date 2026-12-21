"""scripts/x_detector.py (code round R2a of xview3_dev/PHASE1_PLAN.md, section 3 P1-04, stage C) on synthetic crops.

The world is the crop world of tests/test_x_crops_script.py (a fake project, 20 synthetic D scenes behind a
synthetic gate, the whole R1 driver, then x_crops). The subcommands run in this process with stubs in place of
Ultralytics: a stub trainer that calls the EpochMonitor callbacks in the order of the Ultralytics 8.4.66 trainer
(on_train_epoch_start, batch ends, a validation batch end, the checkpoint save, the in-loop on_fit_epoch_end,
then the final best.pt evaluation with its own on_fit_epoch_end at epoch + 1) on a simulated clock, and a stub
detector that returns planned float32 detections. The real trainer, the real callbacks and the model loader run
in a child interpreter (tests/_xnet_child.py, mode "detector") on a tiny model at imgsz 64, CPU only.

Snapshots are built once per module ("crops", "prepared", "dry", "trained", "g2" with a failed G2); every test
that writes runs on a copy with every default root, the MPS lock path (a temporary folder) and the hooks of
x_detector pointed into the copy. No network, no skips, no real model file.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import pickle
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

import _xsynth as xs
import test_x_crops_script as xc
import test_x_phase1_script as p1
import x_cachelist
import x_crops
import x_detector
import x_phase1
from _xstandin import run_child
from sarscreen import rule_v3, xdetect, xnet, xphase1, xroot, xrun

PROJECT = Path(__file__).resolve().parents[1]
CHILD = Path(__file__).with_name("_xnet_child.py")
GiB = 1 << 30
CODES = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
DRY_DURATIONS = (1500.0, 1000.0)  # epoch 1 and epoch 2 of the dry run (simulated seconds)
DRY_FINAL_S = 200.0  # the final best.pt evaluation
E_WANT = rule_v3.epochs_for(1000.0)  # 43
P_WANT = rule_v3.patience_for(E_WANT)  # 14
DETONATED: List[str] = []
VAL_SHARE = 0.5  # the synthetic world's validation share (the rule's 0.10 leaves one validation crop of 80)
ORIGIN = "local copy, verified at P1-01 (synthetic)"  # B18 origin text


# ------------------------------------------------------------------ stubs


class Sim:
    """A simulated monotonic clock and wall clock that advance together."""

    def __init__(self, t0: float = 1000.0, wall0: float = 1.8e9):
        self.t, self.wall = t0, wall0

    def advance(self, s: float) -> None:
        self.t += s
        self.wall += s

    def clock(self) -> float:
        return self.t

    def wall_clock(self) -> float:
        return self.wall


class HardKill(BaseException):
    """A simulated hard kill (not an Exception: nothing in x_detector catches it)."""


class StubEngine:
    """The callback order of the Ultralytics 8.4.66 trainer on a simulated clock (see the module text)."""

    def __init__(self, sim: Sim, *, durations=(), default: float = 1000.0, final_s: float = 50.0,
                 crash_in: Optional[int] = None, kill_in: Optional[int] = None, best=None, batches: int = 3):
        self.sim, self.durations, self.default, self.final_s = sim, tuple(durations), default, final_s
        self.crash_in, self.kill_in, self.best, self.batches = crash_in, kill_in, best, batches
        self.calls: List[dict] = []

    def duration(self, n: int) -> float:
        return self.durations[n - 1] if n <= len(self.durations) else self.default

    def __call__(self, spec, monitor):
        store = xrun.crop_root(None)
        self.calls.append({"weights": spec.weights, "kwargs": dict(spec.kwargs), "resume": spec.resume,
                           "run_dir": spec.run_dir, "guard": xnet.guard_active(),
                           "train_pngs": sorted(p.name for p in (store / "images" / "train").glob("*.png")),
                           "val_pngs": sorted(p.name for p in (store / "images" / "val").glob("*.png"))})
        cb = monitor.callbacks()
        wdir = spec.run_dir / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        tr = SimpleNamespace(epoch=0, epochs=int(spec.kwargs["epochs"]), stop=False, best=wdir / "best.pt",
                             last=wdir / "last.pt", save_dir=spec.run_dir)
        ep = int(spec.weights.read_text().split()[-1]) + 1 if spec.resume else 0
        while True:
            tr.epoch = ep
            cb["on_train_epoch_start"](tr)
            d = self.duration(ep + 1)
            for b in range(self.batches):
                self.sim.advance(d / (self.batches + 1))
                if b == 1 and self.crash_in == ep + 1:
                    raise RuntimeError("simulated crash")
                if b == 1 and self.kill_in == ep + 1:
                    raise HardKill()
                cb["on_train_batch_end"](tr)
            self.sim.advance(d / (self.batches + 1))
            cb["on_val_batch_end"](SimpleNamespace())
            tr.last.write_bytes(f"last of {spec.run_dir.name} epoch {ep}".encode())
            if self.best is None or (ep + 1) in self.best:
                tr.best.write_bytes(f"best of {spec.run_dir.name} epoch {ep}".encode())
            tr.stop = ep + 1 >= tr.epochs
            cb["on_fit_epoch_end"](tr)
            if tr.stop:
                break
            ep += 1
        if tr.best.exists():  # final_eval: strip_optimizer rewrites best.pt, then on_fit_epoch_end at epoch + 1
            tr.best.write_bytes(b"stripped " + tr.best.read_bytes())
            self.sim.advance(self.final_s)
            tr.epoch += 1
            cb["on_fit_epoch_end"](tr)
            tr.epoch -= 1
        return {"save_dir": str(spec.run_dir), "epochs": tr.epochs}


class StubDetector:
    """XDetector's interface: the weights SHA-256 checked before use, predict returns planned detections in the
    order the crops arrive."""

    def __init__(self, state: dict, weights, *, sha256, input_size, device, runs_root):
        if xrun.sha256_file(weights) != sha256:
            raise xnet.WeightsMismatch("stub: SHA-256 mismatch")
        state["made"].append({"weights": Path(weights).name, "sha256": sha256, "input_size": input_size,
                              "device": device, "guard": xnet.guard_active()})
        self.state = state

    def predict(self, images):
        out = []
        for img in images:
            self.state["seen"].append(np.array(img, copy=True))
            b, c = self.state["plan"][len(self.state["seen"]) - 1]
            out.append(xnet.Detections(boxes=b.copy(), conf=c.copy()))
        return out

    def info(self) -> dict:
        return {"stub": True}


def factory(plan) -> Tuple[object, dict]:
    state = {"plan": plan, "seen": [], "made": []}
    return (lambda *a, **k: StubDetector(state, *a, **k)), state


class _Proc:
    def __init__(self, out: str):
        self.stdout, self.returncode, self.stderr = out, 0, ""


def cond_run(battery: bool = False):
    def run(cmd, **kw):
        cmd = list(cmd)
        if cmd == [xnet.PMSET, "-g", "batt"]:
            return _Proc("Now drawing from 'Battery Power'\n" if battery else "Now drawing from 'AC Power'\n")
        if cmd == [xnet.PMSET, "-g"]:
            return _Proc(" lowpowermode         0\n")
        if cmd == [xnet.SYSCTL, "vm.swapusage"]:
            return _Proc("vm.swapusage: total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)\n")
        raise AssertionError(f"unexpected command {cmd}")
    return run


def _detonate(word: str) -> str:
    DETONATED.append(word)
    return word


class _Bomb:
    """A model entry that would call _detonate if unpickled; its state carries the model configuration the way
    an Ultralytics model keeps it (model.yaml with yaml_file and the scale letter; "scales" with the letters as
    keys first, so the scale value is a memo get under protocol 2)."""

    def __init__(self, yaml_file: Optional[str] = "yolo11s.yaml", scale: Optional[str] = "s"):
        self.yaml_file, self.scale = yaml_file, scale

    def __reduce__(self):
        y = {"nc": 80, "scales": {k: [0.5, 0.5, 1024] for k in "nslmx"}}
        if self.yaml_file is not None:
            y["yaml_file"] = self.yaml_file
        if self.scale is not None:
            y["scale"] = self.scale
        return (_detonate, ("unpickled",), {"yaml": y, "stride": 32.0})


def checkpoint_bytes(*, data: str = "coco.yaml", protocol: int = 2, memo_first: bool = True,
                     drop: Tuple[str, ...] = (), yaml_file: Optional[str] = "yolo11s.yaml",
                     scale: Optional[str] = "s", model_arg: Optional[str] = None) -> bytes:
    """A tiny synthetic torch zip checkpoint (no torch): data.pkl with the facts of an Ultralytics checkpoint, a
    model entry that would call _detonate if unpickled (with its configuration, yaml_file and scale), and "data"
    used as a key before train_args (so the train_args key is a memo get under protocol 2)."""
    ck = {"epoch": -1, "best_fitness": None}
    if memo_first:
        ck["names"] = {"data": "x"}
    args = {"task": "detect", "mode": "train", "data": data, "epochs": 600, "scale": 0.5}
    if model_arg is not None:
        args["model"] = model_arg
    ck.update({"model": _Bomb(yaml_file, scale), "train_args": args,
               "date": "2024-09-30T21:42:27.123456", "version": "8.3.0",
               "license": "AGPL-3.0 License (see the licence page)", "docs": "the documentation"})
    for k in drop:
        ck.pop(k, None)
    raw = pickle.dumps(ck, protocol=protocol)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("tiny_ckpt/data.pkl", raw)
        zf.writestr("tiny_ckpt/version", "3\n")
        zf.writestr("tiny_ckpt/data/0", bytes(range(256)) * 4)
    return buf.getvalue()


# ------------------------------------------------------------------ the world


def point(mp: pytest.MonkeyPatch, w: p1.World, *, sim: Optional[Sim] = None, engine=None, det=None,
          free_gib: float = 500.0) -> Sim:
    """Every default of the tools into the world (p1.point_defaults), the MPS lock in a temporary folder of the
    world, the B9 readers, the CPU, the clocks of ``sim``, the stub trainer and the stub detector."""
    p1.point_defaults(mp, w, free_gib=free_gib)
    mp.setattr(x_crops, "CROP_VAL_SHARE", VAL_SHARE)
    locks = w.base / "locks"
    locks.mkdir(exist_ok=True)
    mp.setattr(xnet, "DEFAULT_MPS_LOCK", str(locks / ".mps_lock"))
    for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR", "YOLO_OFFLINE", "YOLO_AUTOINSTALL"):
        mp.setenv(k, os.environ.get(k, ""))
    # xnet.check_offline also checks an Ultralytics already imported in this process (an earlier test of the
    # suite may have imported it with the session config folder); the stubs here never import it, so the
    # world's offline check runs as in a fresh process (restored after the test)
    mp.delitem(sys.modules, "ultralytics.utils", raising=False)
    sim = sim or Sim()
    mp.setattr(x_detector, "COND_RUN", cond_run())
    mp.setattr(x_detector, "COND_LOADAVG", lambda: (0.5, 0.4, 0.3))
    mp.setattr(x_detector, "DEVICE", "cpu")
    mp.setattr(x_detector, "LOCK_POLL_S", 0.01)
    mp.setattr(x_detector, "EPOCH_CLOCK", sim.clock)
    mp.setattr(x_detector, "WALL_CLOCK", sim.wall_clock)
    mp.setattr(x_detector, "ENGINE", engine if engine is not None else StubEngine(sim))
    mp.setattr(x_detector, "DETECTOR_FACTORY", det if det is not None else factory([])[0])
    return sim


def run(w: p1.World, *argv: str) -> int:
    return x_detector.main(list(argv), project=w.proj)


def val_entries(w: p1.World) -> List[dict]:
    return [e for e in xc.manifest_of(w)["crops"] if e["split"] == "val"]


def plan_for(w: p1.World, mode: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Planned detections per validation crop (val.txt order), from the label file: a detection near every HIGH
    or MEDIUM row in the core (conf 0.9 "good", 0.003 "weak"), one on every LOW row in the core (0.97, removed),
    one inside the crop next to every row just outside the core (0.85: a false positive, never matched to it)
    and a grid of 49 detections over sea and land (0.002 to 0.6)."""
    df = xc.label_table(w)
    rng = np.random.default_rng(11)
    out = []
    for e in val_entries(w):
        y0, x0 = e["origin"]
        cen, conf = [], []
        for _, r in df[df["scene_id"] == e["scene"]].iterrows():
            dy, dx = int(r["r"]) - y0, int(r["c"]) - x0
            if 0 <= dy < 800 and 0 <= dx < 800:
                if r["confidence"] == "LOW":
                    cen.append((dx + 0.5, dy + 0.5))
                    conf.append(0.97)
                else:
                    cen.append((dx + 3.5, dy - 1.5))
                    conf.append(0.9 if mode == "good" else 0.003)
            elif -20 < dy < 820 and -20 < dx < 820:
                cen.append((min(max(dx + 0.5, 1.0), 799.0), min(max(dy + 0.5, 1.0), 799.0)))
                conf.append(0.85)
        for gy in range(40, 800, 120):
            for gx in range(40, 800, 120):
                cen.append((float(gx), float(gy)))
                conf.append(float(rng.uniform(0.002, 0.6)))
        c = np.asarray(cen, np.float64).reshape(-1, 2)
        out.append((np.concatenate([c - 10.0, c + 10.0], axis=1).astype(np.float32), np.asarray(conf, np.float32)))
    return out


def expected_triples(w: p1.World, plan) -> List[tuple]:
    """The per-crop matching computed here from the label file: candidates are the rows in the core only."""
    df = xc.label_table(w)
    out = []
    for e, (b, c) in zip(val_entries(w), plan):
        y0, x0 = e["origin"]
        sel = df[(df["scene_id"] == e["scene"]) & (df["r"] >= y0) & (df["r"] < y0 + 800) & (df["c"] >= x0)
                 & (df["c"] < x0 + 800)]
        lxy = np.stack([sel["c"].to_numpy() + 0.5, sel["r"].to_numpy() + 0.5], axis=1).reshape(-1, 2)
        lc = np.array([CODES[v] for v in sel["confidence"]], dtype=np.int8)
        b64 = b.astype(np.float64)
        dxy = np.stack([0.5 * (b64[:, 0] + b64[:, 2]), 0.5 * (b64[:, 1] + b64[:, 3])], axis=1) \
            + np.array([float(x0), float(y0)])
        out.append(xdetect.scene_match(dxy, c, lxy, lc, sel.index.to_numpy(dtype=np.int64)))
    return out


@pytest.fixture(scope="module")
def dworlds(tmp_path_factory):
    """Snapshots, built once: "crops" (R1 pipeline and x_crops), "prepared" (prepare from a synthetic
    checkpoint), "dry" (the dry run), "trained" (training) and "g2" (a failed G2 with weak detections)."""
    base = tmp_path_factory.mktemp("x_detector_world")
    with pytest.MonkeyPatch.context() as mp:
        c = xc.build_crop_world(base / "crops")
        p1.point_defaults(mp, c)
        mp.setattr(x_crops, "CROP_VAL_SHARE", VAL_SHARE)
        p1.run_g0x(c)
        p1.full_pipeline(c)
        assert x_crops.main([], project=c.proj) == 0
    src = base / "coco_source" / "tiny_coco_like.pt"
    src.parent.mkdir()
    src.write_bytes(checkpoint_bytes())
    with pytest.MonkeyPatch.context() as mp:
        p = c.copy(base / "prepared")
        point(mp, p)
        assert run(p, "prepare", "--source", str(src), "--origin", ORIGIN) == 0
    with pytest.MonkeyPatch.context() as mp:
        d = p.copy(base / "dry")
        sim = Sim()
        point(mp, d, sim=sim, engine=StubEngine(sim, durations=DRY_DURATIONS, final_s=DRY_FINAL_S))
        assert run(d, "dry-run") == 0
    with pytest.MonkeyPatch.context() as mp:
        t = d.copy(base / "trained")
        sim = Sim()
        point(mp, t, sim=sim, engine=StubEngine(sim, best=set(range(1, 31))))
        assert run(t, "train") == 0
    with pytest.MonkeyPatch.context() as mp:
        g = t.copy(base / "g2")
        point(mp, g, det=factory(plan_for(g, "weak"))[0])
        assert run(g, "g2") == 0
    return {"crops": c, "prepared": p, "dry": d, "trained": t, "g2": g, "source": src}


def _copy(dworlds, name, tmp_path, mp, **kw) -> Tuple[p1.World, Sim]:
    w = dworlds[name].copy(tmp_path / "w")
    return w, point(mp, w, **kw)


def section(w: p1.World) -> dict:
    return xc.section(w)


def events(w: p1.World, kind: Optional[str] = None, **match) -> List[dict]:
    return [e for e in section(w).get("events") or [] if (kind is None or e.get("kind") == kind)
            and all(e.get(k) == v for k, v in match.items())]


def weights(w: p1.World) -> Path:
    return w.phase1 / "weights"


def runs(w: p1.World) -> Path:
    return w.phase1 / "cache" / "ultralytics_runs"


def trash(w: p1.World) -> Path:
    return w.phase1 / "Trash"


def lock_dir(w: p1.World) -> Path:
    return w.base / "locks" / ".mps_lock"


# ------------------------------------------------------------------ prepare (B18)


def test_prepare_copies_the_checkpoint_with_its_sha256_and_reads_b18_without_unpickling(dworlds):
    w = dworlds["prepared"]
    src = dworlds["source"]
    data = src.read_bytes()
    sha = xrun.sha256_bytes(data)
    assert (weights(w) / "yolo11s_coco.pt").read_bytes() == data
    assert (weights(w) / "yolo11s_coco.pt.sha256").read_text() == f"{sha}  yolo11s_coco.pt\n"
    rec = section(w)["detector_prepare"]
    assert rec["kind"] == "detector_prepare" and rec["sha256"] == sha and rec["bytes"] == len(data)
    assert rec["source_name"] == "tiny_coco_like.pt"
    assert rec["provenance"] == {"zip_members": 3, "pickle_bytes": rec["provenance"]["pickle_bytes"],
                                 "train_data": "coco.yaml", "train_data_names_coco": True,
                                 "ultralytics_version": "8.3.0", "date": "2024-09-30T21:42:27.123456",
                                 "license": "AGPL-3.0 License", "read_without_unpickling": True,
                                 "architecture": {"yaml_file": "yolo11s.yaml", "scale": "s", "train_args_model": None},
                                 "architecture_is_yolo11s": True}
    assert rec["copy"]["file"] == "weights/yolo11s_coco.pt" and xrun._bad_text(json.dumps(rec)) is None
    assert DETONATED == []


@pytest.mark.parametrize("protocol", [2, 4])
def test_checkpoint_facts_come_from_the_opcodes_with_memo_gets_resolved_and_nothing_runs(monkeypatch, protocol):
    def refuse(*a, **k):
        raise AssertionError("unpickling is not allowed")

    for name in ("load", "loads", "Unpickler"):
        monkeypatch.setattr(pickle, name, refuse)
    raw = checkpoint_bytes(protocol=protocol, data="/some/where/datasets/coco.yaml")
    facts = x_detector.checkpoint_provenance(raw)
    assert facts["train_data"] == "coco.yaml" and facts["train_data_names_coco"]
    assert facts["ultralytics_version"] == "8.3.0" and facts["license"] == "AGPL-3.0 License"
    toks = x_detector.pickle_tokens(zipfile.ZipFile(io.BytesIO(raw)).read("tiny_ckpt/data.pkl"))
    assert ("str", "train_args") in toks and DETONATED == []
    assert not x_detector.checkpoint_provenance(checkpoint_bytes(data="coco8.yaml"))["train_data_names_coco"]
    with pytest.raises(x_detector.ProvenanceError):
        x_detector.checkpoint_provenance(checkpoint_bytes(drop=("train_args",)))
    with pytest.raises(x_detector.ProvenanceError):
        x_detector.checkpoint_provenance(b"not a zip file at all")


def test_prepare_refuses_a_different_existing_copy_and_a_second_prepare(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "crops", tmp_path, monkeypatch)
    weights(w).mkdir(parents=True, exist_ok=True)
    other = weights(w) / "yolo11s_coco.pt"
    other.write_bytes(b"another checkpoint")
    n = len(events(w))
    assert run(w, "prepare", "--source", str(dworlds["source"]), "--origin", ORIGIN) == 2
    assert other.read_bytes() == b"another checkpoint" and not (weights(w) / "yolo11s_coco.pt.sha256").exists()
    assert "detector_prepare" not in section(w) and len(events(w)) == n
    assert run(w, "prepare") == 2  # no --source
    w2, _ = _copy(dworlds, "prepared", tmp_path / "b", monkeypatch)
    before = (weights(w2) / "yolo11s_coco.pt").read_bytes()
    assert run(w2, "prepare", "--source", str(dworlds["source"]), "--origin", ORIGIN) == 2
    assert (weights(w2) / "yolo11s_coco.pt").read_bytes() == before


def test_prepare_and_cf1_run_inside_the_network_guard(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "crops", tmp_path, monkeypatch)
    seen = []
    real_prov, real_curve = x_detector.checkpoint_provenance, xdetect.f1_curve
    monkeypatch.setattr(x_detector, "checkpoint_provenance", lambda d: (seen.append(xnet.guard_active()), real_prov(d))[1])
    assert run(w, "prepare", "--source", str(dworlds["source"]), "--origin", ORIGIN) == 0
    w2, _ = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    monkeypatch.setattr(xdetect, "f1_curve", lambda *a, **k: (seen.append(xnet.guard_active()), real_curve(*a, **k))[1])
    assert run(w2, "cf1") == 0
    assert len(seen) >= 2 and all(seen) and not xnet.guard_active()


@pytest.mark.parametrize("bad", ["coco8", "unreadable"])
def test_a_checkpoint_that_is_not_the_coco_release_is_a_stop_and_nothing_is_copied(dworlds, tmp_path, monkeypatch, bad):
    w, _ = _copy(dworlds, "crops", tmp_path, monkeypatch)
    src = tmp_path / "src" / "ckpt.pt"
    src.parent.mkdir()
    src.write_bytes(checkpoint_bytes(data="coco8.yaml") if bad == "coco8" else checkpoint_bytes(drop=("version",)))
    assert run(w, "prepare", "--source", str(src), "--origin", ORIGIN) == 4
    assert not (weights(w) / "yolo11s_coco.pt").exists()
    assert events(w, "stop")[-1]["reason"] == "coco_provenance"


def test_prepare_records_the_origin_in_words_and_refuses_a_missing_or_unsafe_one(dworlds, tmp_path, monkeypatch):
    """B18 "record its origin": --origin TEXT is required, ASCII words only (no path, no link: rail 8)."""
    assert section(dworlds["prepared"])["detector_prepare"]["origin"] == ORIGIN
    w, _ = _copy(dworlds, "crops", tmp_path, monkeypatch)
    hits = xs.real_folder_spy(monkeypatch)
    n = len(events(w))
    src = str(dworlds["source"])
    for extra in ([], ["--origin", ""], ["--origin", "   "], ["--origin", "copied from /some/where/coco.pt"],
                  ["--origin", "see " + "https" + ":/" + "/host.invalid/x"], ["--origin", "x" * 301],
                  ["--origin", "caf\u00e9 copy"], ["--origin", "line\nbreak"]):
        assert run(w, "prepare", "--source", src, *extra) == 2, extra
    assert len(events(w)) == n and "detector_prepare" not in section(w) and not (weights(w) / "yolo11s_coco.pt").exists()
    assert hits == []


@pytest.mark.parametrize("protocol", [2, 4])
def test_the_architecture_of_the_checkpoint_is_read_from_the_model_configuration(protocol):
    """s7.1: YOLO11s is the only detector. The model's yaml_file and scale letter (and the embedded training
    "model", if any) are read from the opcodes; anything but YOLO11s is not accepted."""
    facts = x_detector.checkpoint_provenance(checkpoint_bytes(protocol=protocol, model_arg="yolo11s.yaml"))
    assert facts["architecture"] == {"yaml_file": "yolo11s.yaml", "scale": "s", "train_args_model": "yolo11s.yaml"}
    assert facts["architecture_is_yolo11s"] is True and DETONATED == []
    ok = x_detector.checkpoint_provenance(checkpoint_bytes(protocol=protocol))
    assert ok["architecture"]["train_args_model"] is None and ok["architecture_is_yolo11s"] is True
    for kw in ({"yaml_file": "yolo11n.yaml", "scale": "n"}, {"scale": "n"}, {"yaml_file": "yolov8s.yaml"},
               {"yaml_file": "yolo11m.yaml", "scale": "m"}, {"yaml_file": None}, {"scale": None},
               {"model_arg": "/x/yolo11n.pt"}, {"model_arg": "yolov8s.yaml"}):
        f = x_detector.checkpoint_provenance(checkpoint_bytes(protocol=protocol, **kw))
        assert f["architecture_is_yolo11s"] is False, kw
    assert x_detector.architecture_is_yolo11s({"yaml_file": "YOLO11s.yaml", "scale": "s", "train_args_model": None})
    assert not x_detector.architecture_is_yolo11s({"yaml_file": ["yolo11s.yaml", "yolo11n.yaml"], "scale": "s"})


def test_a_coco_checkpoint_of_another_architecture_is_a_stop_and_nothing_is_copied(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "crops", tmp_path, monkeypatch)
    src = tmp_path / "src" / "ckpt.pt"
    src.parent.mkdir()
    src.write_bytes(checkpoint_bytes(yaml_file="yolo11n.yaml", scale="n"))
    assert run(w, "prepare", "--source", str(src), "--origin", ORIGIN) == 4
    assert not (weights(w) / "yolo11s_coco.pt").exists() and "detector_prepare" not in section(w)
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "coco_architecture" and stop["provenance"]["architecture"]["yaml_file"] == "yolo11n.yaml"


def test_the_prepare_record_names_the_yolo11s_architecture(dworlds):
    facts = section(dworlds["prepared"])["detector_prepare"]["provenance"]
    assert facts["architecture"]["yaml_file"] == "yolo11s.yaml" and facts["architecture"]["scale"] == "s"
    assert facts["architecture_is_yolo11s"] is True


# ------------------------------------------------------------------ dry run (B7, B8, B9)


def test_the_dry_run_takes_t_epoch_from_the_end_of_epoch_two_and_discards_its_weights(dworlds):
    w = dworlds["dry"]
    rec = section(w)["detector_dry_run"]
    # epoch 1 lasts 1,500 s, epoch 2 1,000 s and the final evaluation 200 s: only epoch 2 sets E
    assert rec["t_epoch_s"] == 1000.0 and rec["epochs"] == E_WANT == 43 and rec["patience"] == P_WANT == 14
    assert rec["epoch_end_s"] == [1000.0 + 1500.0, 1000.0 + 2500.0] and rec["fit_epoch_end_calls"] == 3
    assert rec["config"] == x_detector.train_config(epochs=2, patience=None, name="dry_run_1", device="cpu")
    assert "patience" not in rec["config"] and "workers" not in rec["config"]
    moved = {m["file"] for m in rec["weights_moved"]}
    assert moved == {"cache/ultralytics_runs/dry_run_1/weights/best.pt",
                     "cache/ultralytics_runs/dry_run_1/weights/last.pt"} and rec["weights_kept"] == []
    assert not list(runs(w).rglob("*.pt"))
    assert sorted(p.name.split("_dry_run_1_")[0] for p in trash(w).iterdir()) == ["x_phase1_superseded"] * 2
    assert rec["conditions"]["conditions_met"] and rec["conditions"]["load_1min"] == 0.5
    acq = events(w, "mps_lock", event="acquire", step="dry-run")
    rel = events(w, "mps_lock", event="release", step="dry-run")
    assert len(acq) == len(rel) == 1 and rel[0]["lock_intact"]
    ep = events(w, "detector_epoch", step="dry-run")
    assert [e["epoch"] for e in ep] == [1, 2] and all(e["swap"]["swap_used_mib"] == 512.25 for e in ep)
    assert rec["offline"]["yolo_offline"] == "true" and rec["network_attempts"] == 0


def test_the_dry_run_passes_the_rule_configuration_and_training_crops_only(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "dry-run") == 0
    call = eng.calls[0]
    kw = call["kwargs"]
    assert kw == {"data": str(w.phase1 / "cache" / "xview3_crops" / "data.yaml"), "epochs": 2, "imgsz": 800,
                  "batch": 16, "seed": 0, "deterministic": True, "plots": False, "hsv_h": 0.0, "hsv_s": 0.0,
                  "hsv_v": 0.2, "flipud": 0.5, "fliplr": 0.5, "device": "cpu", "project": str(runs(w)),
                  "name": "dry_run_1"}
    assert call["weights"] == weights(w) / "yolo11s_coco.pt" and call["guard"] and not call["resume"]
    m = xc.manifest_of(w)
    assert call["train_pngs"] == sorted(f"{e['name']}.png" for e in m["crops"] if e["split"] == "train")
    assert not set(call["train_pngs"]) & set(call["val_pngs"]) and call["val_pngs"]
    assert (xc.store_of(w) / "data.yaml").read_text() == x_crops.data_yaml_text()


def test_a_validation_crop_in_the_training_folder_is_a_stop(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    v = val_entries(w)[0]
    shutil.copy(xc.store_of(w) / v["image"], xc.store_of(w) / "images" / "train" / f"{v['name']}.png")
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "dry-run") == 4 and eng.calls == []
    assert events(w, "stop")[-1]["reason"] == "crop_split"


def test_a_second_dry_run_is_refused(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    n = len(events(w))
    assert run(w, "dry-run") == 2 and eng.calls == [] and len(events(w)) == n


def test_b8_a_crash_before_epoch_two_allows_one_logged_rerun_and_a_second_crash_stops(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS, crash_in=2))
    assert run(w, "dry-run") == 3
    crash = events(w, "detector_dry_run", event="crash")
    assert len(crash) == 1 and crash[0]["last_epoch_ended"] == 1 and crash[0]["attempt"] == 1
    assert events(w, "internal_error")
    assert (runs(w) / "dry_run_1" / "weights" / "last.pt").is_file()
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS))
    assert run(w, "dry-run") == 0
    rec = section(w)["detector_dry_run"]
    assert rec["attempt"] == 2 and rec["b8_rerun"] and rec["b8"] == {"previous_attempt": 1, "previous_epochs_ended": 1}
    start = events(w, "detector_dry_run", event="start")[-1]
    assert {m["file"] for m in start["b8_moved"]} == {"cache/ultralytics_runs/dry_run_1/weights/best.pt",
                                                      "cache/ultralytics_runs/dry_run_1/weights/last.pt"}
    assert not list(runs(w).rglob("*.pt")) and rec["t_epoch_s"] == 1000.0
    # the rerun is the only one: a crashing rerun is a stop
    w2, sim2 = _copy(dworlds, "prepared", tmp_path / "b", monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim2, durations=DRY_DURATIONS, crash_in=1))
    assert run(w2, "dry-run") == 3
    assert run(w2, "dry-run") == 4
    assert events(w2, "stop")[-1]["reason"] == "dry_run_second_crash" and "detector_dry_run" not in section(w2)


def test_b8_a_crash_after_epoch_two_ended_is_a_stop(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)

    class LateCrash(StubEngine):
        def __call__(self, spec, monitor):
            super().__call__(spec, monitor)
            raise RuntimeError("crash after the last epoch")

    monkeypatch.setattr(x_detector, "ENGINE", LateCrash(sim, durations=DRY_DURATIONS))
    assert run(w, "dry-run") == 3
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS))
    assert run(w, "dry-run") == 4
    assert events(w, "stop")[-1]["reason"] == "dry_run_unrecorded"


def test_dry_run_refuses_without_the_coco_copy_and_when_b9_conditions_fail(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "crops", tmp_path, monkeypatch)
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "dry-run") == 2 and eng.calls == []
    w2, sim2 = _copy(dworlds, "prepared", tmp_path / "b", monkeypatch)
    eng2 = StubEngine(sim2, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng2)
    monkeypatch.setattr(x_detector, "COND_RUN", cond_run(battery=True))
    assert run(w2, "dry-run") == 2 and eng2.calls == []
    assert not events(w2, "detector_dry_run") and not lock_dir(w2).exists()


# ------------------------------------------------------------------ training, the safe copy, timeout and resume


def test_training_uses_e_and_patience_of_the_dry_run_and_freezes_best_pt(dworlds):
    w = dworlds["trained"]
    rec = section(w)["detector_training"]
    assert rec["epochs"] == E_WANT and rec["patience"] == P_WANT and rec["phase"] == "train" and not rec["c10"]
    assert rec["config"] == x_detector.train_config(epochs=E_WANT, patience=P_WANT, name="train", device="cpu")
    assert rec["epochs_completed"] == E_WANT and rec["best_epoch"] == 30 and not rec["timeout"]
    assert not rec["resumed"] and rec["infra_restarts"] == 0
    best = runs(w) / "train" / "weights" / "best.pt"
    frozen = weights(w) / "x_yolo11s_best.pt"
    assert frozen.read_bytes() == best.read_bytes() == b"stripped best of train epoch 29"
    assert rec["frozen"] == {"file": "weights/x_yolo11s_best.pt", "sha256": xrun.sha256_file(frozen),
                             "bytes": frozen.stat().st_size, "sha256_file": "weights/x_yolo11s_best.pt.sha256",
                             "from": "final_best", "epoch": 30}
    assert (weights(w) / "x_yolo11s_best.pt.sha256").read_text().split()[0] == rec["frozen"]["sha256"]
    ep = events(w, "detector_epoch", step="train")
    assert [e["epoch"] for e in ep] == list(range(1, E_WANT + 1))
    assert [e["best_changed"] for e in ep] == [n <= 30 for n in range(1, E_WANT + 1)]
    safe = runs(w) / "x_detector_safe" / "train_best.pt"
    assert safe.read_bytes() == b"best of train epoch 29" and ep[0]["safe_copy_sha256"] != ep[29]["safe_copy_sha256"]
    assert all(e["safe_copy_sha256"] == xrun.sha256_file(safe) for e in ep[29:]) and ep[-1]["final"]
    assert all(e["disk"]["alarm"] is False and e["disk"]["free_gib"] == 500.0 for e in ep)
    start = events(w, "detector_training", event="start")[0]
    assert start["deadline_wall_s"] - start["first_lock_wall_s"] == 14 * 3600


def test_training_refuses_without_the_dry_run_and_a_second_training(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "train") == 2 and eng.calls == []
    w2, sim2 = _copy(dworlds, "trained", tmp_path / "b", monkeypatch)
    eng2 = StubEngine(sim2)
    monkeypatch.setattr(x_detector, "ENGINE", eng2)
    assert run(w2, "train") == 2 and eng2.calls == []


def test_a_timeout_freezes_the_safe_copy_of_the_last_complete_best(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, default=2000.0, best={1, 2, 3, 10, 24, 30}))
    assert run(w, "train") == 0
    rec = section(w)["detector_training"]
    # 25 epochs of 2,000 s end at 50,000 s; the 14 h (50,400 s) pass during epoch 26
    assert rec["timeout"] and rec["epochs_completed"] == 25 and rec["best_epoch"] == 24
    assert rec["frozen"]["from"] == "safe_copy" and rec["frozen"]["epoch"] == 24
    assert (weights(w) / "x_yolo11s_best.pt").read_bytes() == b"best of train epoch 23"
    assert rec["wall_s"] >= 14 * 3600 and not rec["stopped_early"]


def test_a_crash_then_one_resume_counts_the_14_h_in_wall_time_across_segments(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, default=2000.0, crash_in=10))
    assert run(w, "train") == 3
    crash = events(w, "detector_training", event="crash")
    assert len(crash) == 1 and crash[0]["last_epoch_ended"] == 9 and crash[0]["segment"] == 1
    assert not lock_dir(w).exists() and "detector_training" not in section(w)
    sim.advance(20000.0)  # the machine stands still between the crash and the resume: the clock runs on
    eng = StubEngine(sim, default=2000.0)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "resume") == 0
    assert eng.calls[0]["resume"] and eng.calls[0]["weights"] == runs(w) / "train" / "weights" / "last.pt"
    rs = events(w, "infra_restart")
    assert len(rs) == 1 and rs[0]["not_c10"] and rs[0]["last_epoch_ended"] == 9 and rs[0]["segment"] == 2
    assert rs[0]["cause"] == "crash event logged" and abs(rs[0]["elapsed_wall_s"] - 39000.0) < 1e-6
    rec = section(w)["detector_training"]
    # 9 epochs (18,000 s) + 1,000 s of epoch 10 + 20,000 s idle = 39,000 s; epochs 10 to 14 end at 49,000 s,
    # epoch 15 would end at 51,000 s > 50,400 s
    assert rec["timeout"] and rec["resumed"] and rec["infra_restarts"] == 1 and rec["epochs_completed"] == 14
    assert rec["frozen"]["from"] == "safe_copy" and rec["frozen"]["epoch"] == 14
    assert [s["segment"] for s in rec["segments"]] == [1, 2]
    assert not events(w, "c10") and "c10" not in section(w)


def test_a_second_crash_is_a_stop_and_the_partial_weights_go_to_the_trash(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=5))
    assert run(w, "train") == 3
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=8))
    assert run(w, "resume") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "second_crash"
    assert {m["file"] for m in stop["moved"]} == {"cache/ultralytics_runs/train/weights/best.pt",
                                                  "cache/ultralytics_runs/train/weights/last.pt",
                                                  "cache/ultralytics_runs/x_detector_safe/train_best.pt"}
    assert not list(runs(w).rglob("*.pt")) and len([p for p in trash(w).iterdir() if "dry_run" not in p.name]) == 3
    assert "detector_training" not in section(w) and not (weights(w) / "x_yolo11s_best.pt").exists()


def test_a_resumed_segment_that_never_ended_counts_as_the_second_crash(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=5))
    assert run(w, "train") == 3
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, kill_in=7))
    with pytest.raises(HardKill):
        run(w, "resume")
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "resume") == 4 and eng.calls == []
    assert events(w, "stop")[-1]["reason"] == "second_crash"


def test_a_stale_lock_is_never_broken(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=3))
    assert run(w, "train") == 3
    lock = lock_dir(w)
    lock.mkdir()  # left behind by a hard kill
    st = lock.stat()
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    n = len(events(w))
    assert run(w, "resume") == 2  # never waits, never removes
    w2, sim2 = _copy(dworlds, "dry", tmp_path / "b", monkeypatch)
    lock_dir(w2).mkdir()
    eng2 = StubEngine(sim2)
    monkeypatch.setattr(x_detector, "ENGINE", eng2)
    assert run(w2, "train", "--lock-timeout", "0.05") == 2
    assert lock.is_dir() and lock.stat().st_ino == st.st_ino and lock_dir(w2).is_dir()
    assert eng.calls == [] and eng2.calls == [] and len(events(w)) == n
    assert not events(w2, "detector_training")


def test_resume_without_an_interrupted_training_refuses(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "trained", tmp_path, monkeypatch)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "resume") == 2 and eng.calls == []


def test_a_disk_pause_at_the_resume_start_does_not_use_up_the_one_resume(dworlds, tmp_path, monkeypatch):
    """A11 at the resume: the start guard runs before the lock and before the infra_restart record, so a low disk
    exits 3 with a disk_pause record, no lock is taken and the one resume of B14 is still available."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=3))
    assert run(w, "train") == 3
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(64 * GiB))  # 64 - 2 GiB planned < 63 GiB
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    n_lock = len(events(w, "mps_lock"))
    assert run(w, "resume") == 3 and eng.calls == []
    assert events(w, "disk_pause")[-1]["step"] == "resume" and not events(w, "infra_restart")
    assert len(events(w, "mps_lock")) == n_lock
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(500 * GiB))
    assert run(w, "resume") == 0 and len(events(w, "infra_restart")) == 1
    assert section(w)["detector_training"]["infra_restarts"] == 1


def test_a_disk_alarm_is_logged_below_63_gib_during_training(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    reads = {"n": 0}

    def reader(p):
        reads["n"] += 1
        return int((70.0 if reads["n"] <= 1 else 62.5) * GiB)

    monkeypatch.setattr(xrun, "FREE_DISK_READER", reader)
    assert run(w, "train") == 0
    ep = events(w, "detector_epoch", step="train")
    assert ep and all(e["disk"]["alarm"] and e["disk"]["free_gib"] == 62.5 for e in ep)


# P1-06 item 1 (code round R3): the training stops that had no test of their own. They exist already, so they
# cannot fail first; each is checked by a mutation run instead (the stop removed or weakened in a scratch copy).


class _SafeCopyGone(StubEngine):
    """The stub trainer, with the safe copy moved away (os.rename to ``away``) once the 14 h limit has passed,
    before x_detector._finish_training reads it."""

    def __init__(self, sim: Sim, away: Path, **kw):
        super().__init__(sim, **kw)
        self.away = away

    def __call__(self, spec, monitor):
        try:
            return super().__call__(spec, monitor)
        except x_detector.TrainingTimeout:
            os.rename(x_detector.safe_path_of(spec.run_dir.name), self.away)
            raise


def _hold_refuses(w: p1.World, capsys, *argv: str) -> None:
    capsys.readouterr()
    assert run(w, *argv) == 2
    out = capsys.readouterr()
    assert "open driver hold" in out.out + out.err, out.out + out.err


@pytest.mark.parametrize("case", ["no_epoch_ended", "no_best_pt", "safe_copy_without_best_epoch",
                                  "best_epoch_without_safe_copy"])
def test_a_timeout_before_any_selected_weights_is_a_stop(dworlds, tmp_path, monkeypatch, capsys, case):
    """P1-06 item 1 (code round R3): after the 14 h limit (status timeout) x_detector._finish_training freezes the
    safe copy of the best epoch; without the safe copy or without a best epoch it is the stop
    timeout_without_weights (exit 4, phase train): nothing is frozen, no training record is written and the stop
    holds. (i) the limit passes inside epoch 1; (ii) 25 epochs end but best.pt is never written; (iii) as (ii) with
    a file at the safe-copy path (a safe copy, no best epoch); (iv) best epochs 1 to 3, then the safe copy is gone
    when the limit passes. (iii) and (iv) need each half of the condition on its own."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    safe = runs(w) / "x_detector_safe" / "train_best.pt"
    assert safe == x_detector.safe_path_of("train") and not safe.exists()
    away = tmp_path / "safe_copy_moved_away.pt"
    if case == "no_epoch_ended":
        eng = StubEngine(sim, default=60000.0)  # 14 h = 50,400 s pass inside epoch 1 (at 60,000 s)
    elif case == "best_epoch_without_safe_copy":
        eng = _SafeCopyGone(sim, away, default=2000.0, best={1, 2, 3})
    else:
        eng = StubEngine(sim, default=2000.0, best=set())  # 25 epochs end by 50,000 s; best.pt never written
    if case == "safe_copy_without_best_epoch":
        safe.parent.mkdir(parents=True, exist_ok=True)
        safe.write_bytes(b"a safe copy without a logged best epoch (synthetic)")
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "train") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "timeout_without_weights" and stop["phase"] == "train" and stop["step"] == "train"
    ep = events(w, "detector_epoch", step="train")
    assert len(ep) == (0 if case == "no_epoch_ended" else 25)
    assert [e["epoch"] for e in ep if e["best_changed"]] == ([1, 2, 3] if case == "best_epoch_without_safe_copy"
                                                              else [])
    assert away.is_file() is (case == "best_epoch_without_safe_copy")
    assert safe.is_file() is (case == "safe_copy_without_best_epoch")
    assert "detector_training" not in section(w) and not lock_dir(w).exists()
    assert not (weights(w) / "x_yolo11s_best.pt").exists() and not (weights(w) / "x_yolo11s_best.pt.sha256").exists()
    _hold_refuses(w, capsys, "train")
    _hold_refuses(w, capsys, "resume")


def test_a_training_that_ends_without_best_pt_is_a_stop(dworlds, tmp_path, monkeypatch, capsys):
    """P1-06 item 1 (code round R3): a training that ends (status done: 43 epochs, the last one final) without
    runs/train/weights/best.pt is the stop no_best (exit 4, phase train) before anything is frozen: no training
    record, no frozen weights, no supersede record and nothing new in the Trash; the stop holds."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    in_trash = sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, best=set()))  # 43 epochs of 1,000 s, no best.pt
    assert run(w, "train") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "no_best" and stop["phase"] == "train" and stop["step"] == "train"
    ep = events(w, "detector_epoch", step="train")
    assert len(ep) == E_WANT and ep[-1]["final"] and not any(e["best_changed"] for e in ep)
    wdir = runs(w) / "train" / "weights"
    assert (wdir / "last.pt").is_file() and not (wdir / "best.pt").exists()
    assert "detector_training" not in section(w) and not lock_dir(w).exists()
    assert not (weights(w) / "x_yolo11s_best.pt").exists() and not (weights(w) / "x_yolo11s_best.pt.sha256").exists()
    assert [e for e in events(w, "supersede") if str(e.get("file", "")).startswith("weights/")] == []
    assert (sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []) == in_trash
    _hold_refuses(w, capsys, "train")


@pytest.mark.parametrize("crash_in", [1, 5])
def test_a_resume_without_last_pt_is_a_stop(dworlds, tmp_path, monkeypatch, capsys, crash_in):
    """P1-06 item 1 (code round R3): resume after a crash, with the last epoch not final and the 14 h not passed,
    needs runs/train/weights/last.pt; without it the stop no_last_pt (exit 4, phase train) follows the
    infra_restart record (segment 2) and comes before any engine call. (i) the crash in epoch 1, before any
    last.pt; (ii) the crash in epoch 5, then last.pt moved away: best.pt and the safe copy stay in place and
    nothing goes to the Trash (unlike second_crash)."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=crash_in))
    assert run(w, "train") == 3
    wdir = runs(w) / "train" / "weights"
    safe = runs(w) / "x_detector_safe" / "train_best.pt"
    if crash_in == 1:
        assert not (wdir / "last.pt").exists() and not safe.exists()
    else:
        assert (wdir / "best.pt").is_file() and safe.is_file()
        os.rename(wdir / "last.pt", tmp_path / "last_moved_away.pt")
    kept = {p.name: p.read_bytes() for p in sorted(wdir.glob("*.pt")) + ([safe] if safe.exists() else [])}
    in_trash = sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "resume") == 4 and eng.calls == []
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "no_last_pt" and stop["phase"] == "train" and stop["step"] == "resume"
    rs = events(w, "infra_restart")
    assert len(rs) == 1 and rs[0]["segment"] == 2 and rs[0]["phase"] == "train" and rs[0]["last_pt_sha256"] is None
    assert rs[0]["last_epoch_ended"] == (None if crash_in == 1 else 4)
    assert events(w).index(rs[0]) < events(w).index(stop)
    assert "detector_training" not in section(w) and not (weights(w) / "x_yolo11s_best.pt").exists()
    assert {p.name: p.read_bytes() for p in sorted(wdir.glob("*.pt")) + ([safe] if safe.exists() else [])} == kept
    assert set(kept) == (set() if crash_in == 1 else {"best.pt", "train_best.pt"})
    assert (sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []) == in_trash
    assert not lock_dir(w).exists()
    _hold_refuses(w, capsys, "resume")
    assert len(events(w, "infra_restart")) == 1


# ------------------------------------------------------------------ G2 and c_F1 (B11)


def _labels(rows, cols, conf, err=None):
    n = len(rows)
    return SimpleNamespace(row=np.array(rows, np.int64), col=np.array(cols, np.int64),
                           confidence=np.array(conf, np.int8), error=np.zeros(n, np.int8) if err is None
                           else np.array(err, np.int8), file_row=np.arange(n, dtype=np.int64))


def test_g2_truth_takes_only_rows_in_the_core_and_keeps_low_rows_for_removal():
    lab = _labels([100, 805, 799, 400, 400, 10], [100, 100, 799, 800, 799, 10], [0, 0, 1, 0, 2, 0],
                  [0, 0, 0, 0, 0, 1])
    xy, conf, frow = x_detector.g2_truth(lab, (0, 0))
    assert frow.tolist() == [0, 2, 4] and conf.tolist() == [0, 1, 2]
    assert xy.tolist() == [[100.5, 100.5], [799.5, 799.5], [799.5, 400.5]]
    # a detection inside the crop next to the row at (805, 100) of the core below is a false positive, a
    # detection on the LOW row is removed, and the edge row at (799, 799) is matched
    b = np.array([[90, 790, 110, 810], [789, 389, 809, 409], [790, 790, 808, 808], [90, 90, 110, 110]], np.float32)
    c = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    (conf_o, tp, n_gt), = x_detector.crop_triples([b], [c], [(0, 0)], [(xy, conf, frow)])
    assert n_gt == 2 and conf_o.tolist() == pytest.approx([0.9, 0.7, 0.6]) and tp.tolist() == [False, True, True]
    assert conf_o.dtype == np.float32
    # the same crop offset into a scene: (y0, x0) = (800, 1600)
    lab2 = _labels([905, 1650, 1605], [1700, 1700, 2405], [0, 0, 0])
    xy2, _, f2 = x_detector.g2_truth(lab2, (800, 1600))
    assert f2.tolist() == [0] and xy2.tolist() == [[1700.5, 905.5]]
    (_, tp2, n2), = x_detector.crop_triples([np.array([[90, 95, 110, 115]], np.float32)], [np.array([0.5], np.float32)],
                                            [(800, 1600)], [x_detector.g2_truth(lab2, (800, 1600))])
    assert n2 == 1 and tp2.tolist() == [True]


def test_g2_uses_every_detection_and_the_core_rows_only_and_caches_the_raw_detections(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    plan = plan_for(w, "good")
    fac, state = factory(plan)
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w, "g2") == 0
    val = val_entries(w)
    rec = section(w)["g2"]
    want = expected_triples(w, plan)
    assert rec["ap_pt"] == xdetect.ap_pt(want) and rec["n_gt"] == sum(t[2] for t in want) > 0
    assert rec["passed"] and rec["verdict"] == "pass" and rec["threshold"] == 0.6 and not rec["retrain"]
    assert rec["n_detections"] == sum(len(c) for _, c in plan) and rec["n_crops"] == len(val)
    assert rec["n_removed_low"] == sum(len(c) for _, c in plan) - sum(len(t[0]) for t in want) > 0
    assert state["made"] == [{"weights": "x_yolo11s_best.pt", "sha256": section(w)["detector_training"]["frozen"]["sha256"],
                              "input_size": 800, "device": "cpu", "guard": True}]
    # the network inputs are the PNGs exactly as stored (no channel change)
    assert len(state["seen"]) == len(val)
    for img, e in zip(state["seen"], val):
        assert np.array_equal(img, cv2.imread(str(xc.store_of(w) / e["image"]), cv2.IMREAD_UNCHANGED))
    arrays, meta = xrun.read_cache_npz(w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz")
    assert np.array_equal(arrays["boxes"], np.concatenate([b for b, _ in plan])) and arrays["boxes"].dtype == np.float32
    assert np.array_equal(arrays["conf"], np.concatenate([c for _, c in plan])) and arrays["conf"].dtype == np.float32
    assert arrays["offsets"].tolist() == np.r_[0, np.cumsum([len(c) for _, c in plan])].tolist()
    assert meta["crops"] == [e["name"] for e in val] and meta["weights_sha256"] == rec["weights_sha256"]
    assert meta["provenance"]["kind"] == "g2_detections" and set(meta["provenance"]["modules"]) == set(x_detector.G2_PRODUCERS)
    assert rec["cache"]["sha256"] == xrun.sha256_file(w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz")
    assert events(w, "mps_lock", event="acquire", step="g2")


def test_g2_matches_every_detection_without_a_post_filter(dworlds, tmp_path, monkeypatch):
    """No land or other post-filter: every detection of the network reaches the matcher, crop by crop."""
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    plan = plan_for(w, "weak")
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan)[0])
    real, sizes = xdetect.scene_match, []

    def spy(det_xy, det_conf, *a, **k):
        sizes.append((len(det_xy), len(det_conf)))
        return real(det_xy, det_conf, *a, **k)

    monkeypatch.setattr(xdetect, "scene_match", spy)
    assert run(w, "g2") == 0
    assert sizes == [(len(c), len(c)) for _, c in plan]


def _g(x: np.ndarray) -> np.ndarray:
    """g of s7.1 written out here: 255 (x + 50) / 60 rounded half to even, clipped to [0, 255], 0 where invalid."""
    v = np.rint((np.asarray(x, np.float64) + 50.0) * (255.0 / 60.0))
    return np.where(np.isfinite(v), np.clip(v, 0, 255), 0).astype(np.uint8)


def test_the_g2_network_inputs_are_g_vv_g_vh_and_g_of_the_mean(dworlds, tmp_path, monkeypatch):
    """The arrays G2 hands to the detector, against the synthetic scenes: channel 0 g(VV), channel 1 g(VH),
    channel 2 g((VV + VH) / 2) (not (g(VV) + g(VH)) / 2), so neither a VV/VH swap nor the other mean passes."""
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    fac, state = factory(plan_for(w, "weak"))
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w, "g2") == 0
    n_differ = 0
    for img, e in zip(state["seen"], val_entries(w)):
        i = w.order.index(e["scene"])
        p = xc.scene_planes(i, w.specs[i])
        vv, vh = xs.expected_planes(p["vv"], p["vh"])
        y0, x0 = e["origin"]
        a = np.full((800, 800), np.nan)
        b = np.full((800, 800), np.nan)
        hh, ww = min(800, vv.shape[0] - y0), min(800, vv.shape[1] - x0)
        a[:hh, :ww], b[:hh, :ww] = vv[y0:y0 + hh, x0:x0 + ww], vh[y0:y0 + hh, x0:x0 + ww]
        assert np.array_equal(img[..., 0], _g(a)) and np.array_equal(img[..., 1], _g(b)), e["name"]
        assert np.array_equal(img[..., 2], _g((a + b) / 2.0)), e["name"]
        other = ((img[..., 0].astype(np.float64) + img[..., 1]) / 2.0)
        n_differ += int(np.count_nonzero(np.abs(other - img[..., 2]) >= 1.0))
    assert n_differ > 0  # the two means differ on these crops, so the check above tells them apart


def test_the_failed_g2_snapshot_records_fail(dworlds):
    rec = section(dworlds["g2"])["g2"]
    assert rec["verdict"] == "fail" and not rec["passed"] and rec["ap_pt"] < 0.6
    assert rec["ap_pt"] == xdetect.ap_pt(expected_triples(dworlds["g2"], plan_for(dworlds["g2"], "weak")))


def test_the_cached_detections_reproduce_g2_and_c_f1_exactly(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    fac, state = factory([])
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w, "cf1") == 0 and state["made"] == []  # c_F1 runs on the cache only
    rec = section(w)["c_f1"]
    want = expected_triples(w, plan_for(w, "weak"))
    curve = xdetect.f1_curve(want)
    assert rec["c_f1"] == xdetect.choose_c_f1(want) and rec["f1_curve"] == [float(v) for v in curve["f1"]]
    assert rec["g2"]["reproduced"] and rec["g2"]["ap_pt"] == section(w)["g2"]["ap_pt"]
    assert rec["comparison"].startswith("float32") and rec["weights_sha256"] == section(w)["g2"]["weights_sha256"]
    assert run(w, "cf1") == 2  # written once


def test_c_f1_refuses_cached_detections_that_do_not_verify(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    cache = w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
    data = bytearray(cache.read_bytes())
    data[-10] ^= 0xFF
    cache.write_bytes(bytes(data))
    assert run(w, "cf1") == 2 and "c_f1" not in section(w)
    cache.unlink()
    assert run(w, "cf1") == 2


def test_a_cache_whose_detections_differ_from_g2_is_a_stop(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    cache = w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
    arrays, meta = xrun.read_cache_npz(cache)
    prov = meta.pop("provenance")
    arrays["conf"] = arrays["conf"].copy()
    arrays["conf"][0] = np.float32(0.999)
    cache.unlink()
    out = xrun.write_cache_npz(cache, arrays, meta, provenance=prov, record_name=x_detector.G2_CACHE_REL)
    p1.edit_log(w, lambda d: d["phase1"]["g2"]["cache"].update(sha256=out["sha256"]))
    assert run(w, "cf1") == 4 and events(w, "stop")[-1]["reason"] == "g2_not_reproduced"


@pytest.mark.parametrize("what", ["weights", "sidecar", "png"])
def test_loaders_refuse_a_sha256_mismatch(dworlds, tmp_path, monkeypatch, what):
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    fac, state = factory(plan_for(w, "good"))
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    if what == "weights":
        (weights(w) / "x_yolo11s_best.pt").write_bytes(b"other weights")
    elif what == "sidecar":
        (weights(w) / "x_yolo11s_best.pt.sha256").write_text("0" * 64 + "  x_yolo11s_best.pt\n")
    else:
        p = xc.store_of(w) / val_entries(w)[-1]["image"]
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        img[0, 0, 0] ^= 1
        p.unlink()
        cv2.imwrite(str(p), img)
    assert run(w, "g2") == 4 and "g2" not in section(w)
    assert not (w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz").exists()
    assert events(w, "stop")[-1]["reason"] in ("file_changed", "crop_store_changed")
    if what != "png":
        assert state["made"] == []


def test_g2_is_written_once_and_needs_a_trained_detector(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    fac, state = factory(plan_for(w, "good"))
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w, "g2") == 2 and state["made"] == []
    w2, _ = _copy(dworlds, "dry", tmp_path / "b", monkeypatch)
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w2, "g2") == 2 and state["made"] == []


@pytest.mark.parametrize("key", ["g2", "c_f1"])
def test_a_g2_or_c_f1_record_on_other_weights_is_the_integrity_stop(dworlds, tmp_path, monkeypatch, key):
    """P1-06 extra (code round R3, author decision 12 of 10 Dec 2026): the integrity stops g2_weights and
    c_f1_weights of x_detector._rerun_for, by log edits. An earlier record of the key on other weights than the
    frozen detector is accepted only as the one C10 re-run (the training record is the retrain and the earlier
    record is not itself a re-run); otherwise it is the stop <key>_weights (exit 4) before any model load or cache
    write, the record unchanged, and the stop holds. Case 1: after the first training. Case 2: after the retrain,
    the earlier record being the re-run already. Not fail-first (the stops exist): checked by mutation."""
    cmd = "g2" if key == "g2" else "cf1"

    def check(world: p1.World) -> None:
        p1.edit_log(world, lambda d: d["phase1"][key].update(weights_sha256="0" * 64))
        rec, n_reruns = section(world)[key], len(section(world).get("reruns") or [])
        cache = world.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
        before = cache.read_bytes()
        fac, state = factory([])
        monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
        assert run(world, cmd) == 4
        stop = events(world, "stop")[-1]
        assert stop["reason"] == f"{key}_weights" and stop["step"] == cmd
        assert section(world)[key] == rec and len(section(world).get("reruns") or []) == n_reruns
        assert state["made"] == [] and cache.read_bytes() == before
        assert run(world, cmd) == 2  # the stop is an open hold

    w, _ = _copy(dworlds, "g2", tmp_path / "first", monkeypatch)
    assert run(w, "cf1") == 0
    assert section(w)["detector_training"]["phase"] == "train" and section(w)[key]["retrain"] is False
    check(w)
    w2 = _retrained(dworlds, tmp_path / "retrained", monkeypatch)  # retrain, then g2 and cf1 on it (the re-runs)
    assert section(w2)["detector_training"]["phase"] == "retrain" and section(w2)[key]["retrain"] is True
    check(w2)


# ------------------------------------------------------------------ C10 (s14, B12, B13)


C10_ARGS = ("c10", "--kind", "labels", "--case", "crop_builder", "--reason", "boxes were shifted by one pixel",
            "--fix", "DEVIATIONS entry 30")


def test_c10_needs_a_failed_g2_a_new_gate_report_and_runs_once(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    assert run(w, *C10_ARGS) == 2  # the fix has not been gated
    p1.bump_gate(w)
    assert run(w, "c10", "--kind", "labels", "--case", "shared") == 2  # no reason and fix
    assert run(w, *C10_ARGS) == 0
    rec = section(w)["c10"]
    assert (rec["fix_kind"], rec["case"], rec["fix"]) == ("labels", "crop_builder", "DEVIATIONS entry 30")
    assert run(w, *C10_ARGS) == 2
    w2, _ = _copy(dworlds, "trained", tmp_path / "b", monkeypatch)
    fac, _ = factory(plan_for(w2, "good"))
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w2, "g2") == 0
    p1.bump_gate(w2)
    assert run(w2, *C10_ARGS) == 2  # G2 passed: no C10


def test_cf1_after_a_c10_record_waits_for_the_retrained_detector(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    p1.bump_gate(w)
    assert run(w, *C10_ARGS) == 0
    assert run(w, "cf1") == 2


def _c10_world(dworlds, tmp_path, monkeypatch, case: str = "crop_builder") -> Tuple[p1.World, Sim]:
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)
    p1.bump_gate(w)
    args = list(C10_ARGS)
    args[4] = case
    assert run(w, *args) == 0
    return w, sim


def test_retrain_refuses_until_the_crops_are_rebuilt_after_the_fix(dworlds, tmp_path, monkeypatch):
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "retrain") == 2 and eng.calls == []
    w2, sim2 = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    eng2 = StubEngine(sim2)
    monkeypatch.setattr(x_detector, "ENGINE", eng2)
    assert run(w2, "retrain") == 2 and eng2.calls == []  # no C10 record


def test_retrain_then_g2_and_cf1_on_the_retrained_detector_keep_the_first_records(dworlds, tmp_path, monkeypatch):
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch)
    first = {k: section(w)[k] for k in ("detector_training", "g2")}
    old_weights = (weights(w) / "x_yolo11s_best.pt").read_bytes()
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    eng = StubEngine(sim, best=set(range(1, 21)))
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "retrain") == 0
    rec = section(w)["detector_training"]
    assert rec["phase"] == "retrain" and rec["c10"] and rec["run_name"] == "retrain" and rec["best_epoch"] == 20
    assert x_detector.hyperparameters(rec["config"]) == x_detector.hyperparameters(first["detector_training"]["config"])
    assert eng.calls[0]["kwargs"]["epochs"] == E_WANT and eng.calls[0]["kwargs"]["patience"] == P_WANT
    reruns = section(w)["reruns"]
    assert reruns[-1]["key"] == ["detector_training"] and reruns[-1]["previous"] == first["detector_training"]
    assert (weights(w) / "x_yolo11s_best.pt").read_bytes() == b"stripped best of retrain epoch 19"
    sup = [e for e in events(w, "supersede") if e["file"].startswith("weights/x_yolo11s_best.pt")]
    assert len(sup) == 2 and any(p.is_file() and p.read_bytes() == old_weights for p in trash(w).iterdir())
    assert run(w, "retrain") == 2  # one retrain
    fac, _ = factory(plan_for(w, "good"))
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", fac)
    assert run(w, "g2") == 0
    g2 = section(w)["g2"]
    assert g2["retrain"] and g2["passed"] and g2["weights_sha256"] == rec["frozen"]["sha256"]
    assert [r for r in section(w)["reruns"] if r["key"] == ["g2"]][0]["previous"] == first["g2"]
    assert any(e["file"] == x_detector.G2_CACHE_REL for e in events(w, "supersede"))
    assert run(w, "cf1") == 0 and section(w)["c_f1"]["retrain"]
    assert run(w, "g2") == 2 and run(w, "cf1") == 2


def test_a_shared_code_fix_needs_the_labels_caches_c2x_item15_and_g1_rerun(dworlds, tmp_path, monkeypatch):
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch, case="shared")
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "retrain") == 2 and eng.calls == []
    c10 = section(w)["c10"]
    gate = c10["gate_report_sha256"]

    def rerun_all(d, skip=None):
        sec = d["phase1"]
        for sid, rec in sec["pass_a"].items():
            if sid == skip:
                continue
            rec["utc"], rec["gate_report_sha256"] = c10["utc"], gate
            rec["caches"]["labels"]["provenance"]["gate_report_sha256"] = gate
        for k in ("c2x", "item15", "g1"):
            if k != skip:
                sec[k]["utc"], sec[k]["gate_report_sha256"] = c10["utc"], gate

    orig = w.log.read_text(encoding="utf-8")
    for skip in ("g1", "item15", "c2x", w.order[3]):
        w.log.write_text(orig, encoding="utf-8")
        p1.edit_log(w, lambda d: rerun_all(d, skip))
        assert run(w, "retrain") == 2 and eng.calls == [], skip
    w.log.write_text(orig, encoding="utf-8")
    p1.edit_log(w, rerun_all)
    assert run(w, "retrain") == 0 and len(eng.calls) == 1


def test_retrain_refuses_a_changed_hyperparameter(dworlds, tmp_path, monkeypatch):
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch)
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    monkeypatch.setattr(x_detector, "TRAIN_BATCH", 8)
    assert run(w, "retrain") == 2
    monkeypatch.setattr(x_detector, "TRAIN_BATCH", rule_v3.DET_TRAIN_BATCH)
    p1.edit_log(w, lambda d: d["phase1"]["detector_training"]["config"].update(hsv_v=0.3))
    assert run(w, "retrain") == 2 and eng.calls == []


# ------------------------------------------------------------------ report-g2-failed and B12 (code round R2c, F1)


def _report(w: p1.World, *reason: str) -> int:
    return run(w, "report-g2-failed", *(("--reason", reason[0]) if reason else ()))


def _retrained(dworlds, tmp_path, monkeypatch, *, plan: Optional[str] = "weak", cf1: bool = True) -> p1.World:
    """The C10 chain of P1-19c on stubs: the failed first G2, the c10 record under a new gate report, the crop store
    rebuilt, one retrain, then (unless ``plan`` is None) G2 on the retrained detector with ``plan`` and (``cf1``)
    c_F1 on it."""
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch)
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, best=set(range(1, 21))))
    assert run(w, "retrain") == 0
    if plan is not None:
        monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, plan))[0])
        assert run(w, "g2") == 0
        assert section(w)["g2"]["retrain"] and section(w)["g2"]["passed"] is (plan == "good")
        if cf1:
            assert run(w, "cf1") == 0
    return w


def _refused(w: p1.World, capsys, want: str, *reason: str) -> None:
    before = w.log.read_bytes()
    capsys.readouterr()
    assert _report(w, *reason) == 2
    out = capsys.readouterr()
    assert want in out.out + out.err, out.out + out.err
    assert w.log.read_bytes() == before and "g2_failed" not in section(w)


def test_report_g2_failed_refuses_without_a_failed_g2(dworlds, tmp_path, monkeypatch, capsys):
    """R2c F1: report-g2-failed runs only while the latest G2 record fails (its own pass field against 0.60);
    without a G2 record, after a passing G2 or without --reason it refuses (exit 2, nothing written)."""
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    _refused(w, capsys, "no g2 record", "no_fix_found")
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, "good"))[0])
    assert run(w, "g2") == 0 and section(w)["g2"]["passed"] is True
    _refused(w, capsys, "G2 passed", "no_fix_found")
    w2, _ = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    _refused(w2, capsys, "needs --reason")
    assert run(w2, "report-g2-failed", "--reason", "other") == 2 and "g2_failed" not in section(w2)


def test_report_g2_failed_needs_its_reason_to_follow_the_c10_chain(dworlds, tmp_path, monkeypatch, capsys):
    """R2c F1: no_fix_found only without a C10 record; failed_after_c10 only after the whole C10 chain (the c10
    record, the retrain, G2 newer than the c10 record on the retrained detector and c_F1 on it) with G2 still
    failing."""
    w, _ = _copy(dworlds, "g2", tmp_path / "a", monkeypatch)
    _refused(w, capsys, "needs the C10 record", "failed_after_c10")
    w, _ = _c10_world(dworlds, tmp_path / "b", monkeypatch)
    _refused(w, capsys, "a C10 record exists", "no_fix_found")
    _refused(w, capsys, "the C10 retrain has not run", "failed_after_c10")
    w = _retrained(dworlds, tmp_path / "c", monkeypatch, plan=None)
    _refused(w, capsys, "G2 has not been re-run on the retrained detector", "failed_after_c10")
    w = _retrained(dworlds, tmp_path / "d", monkeypatch, plan="good")
    _refused(w, capsys, "G2 passed", "failed_after_c10")
    w = _retrained(dworlds, tmp_path / "e", monkeypatch, cf1=False)
    _refused(w, capsys, "c_F1 has not been re-run on the final detector", "failed_after_c10")
    _refused(w, capsys, "a C10 record exists", "no_fix_found")


def test_report_g2_failed_is_written_once_and_refuses_stale_g2_inputs_and_an_open_hold(dworlds, tmp_path,
                                                                                    monkeypatch, capsys):
    w, _ = _copy(dworlds, "g2", tmp_path / "a", monkeypatch)
    p1.edit_log(w, lambda d: d["phase1"]["g2"]["inputs"].update({sorted(d["phase1"]["g2"]["inputs"])[0]: "0" * 64}))
    _refused(w, capsys, "changed since", "no_fix_found")
    w, _ = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    xrun.Phase1Log().append_event(xrun.make_record("stop", step="g2", reason="test_hold"))
    _refused(w, capsys, "open driver hold", "no_fix_found")
    w, _ = _copy(dworlds, "g2", tmp_path / "c", monkeypatch)
    assert _report(w, "no_fix_found") == 0
    before = w.log.read_bytes()
    for reason in ("no_fix_found", "failed_after_c10"):
        capsys.readouterr()
        assert _report(w, reason) == 2
        assert "written once" in "".join(capsys.readouterr())
    assert w.log.read_bytes() == before


def test_report_g2_failed_no_fix_found_writes_the_record_before_its_summary(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    g2 = section(w)["g2"]
    n = len(events(w))
    assert _report(w, "no_fix_found") == 0
    rec = section(w)["g2_failed"]
    assert rec["kind"] == "g2_failed" and rec["tool"] == "scripts/x_detector.py" and rec["reason"] == "no_fix_found"
    assert rec["g2_ap_pt"] == g2["ap_pt"] < 0.6 and rec["g2_threshold"] == 0.6 == x_detector.G2_THRESHOLD
    assert rec["g2"] == {"utc": g2["utc"], "gate_report_sha256": g2["gate_report_sha256"],
                         "weights_sha256": g2["weights_sha256"], "cache_sha256": g2["cache"]["sha256"],
                         "retrain": False}
    assert rec["g2"] == xphase1.g2_identity(g2) and rec["c10_attempted"] is False and rec["c10"] is None
    assert rec["c_f1"] is None and rec["gate_report_sha256"] and rec["utc"] and rec["environment"]
    assert xphase1.g2_failed_problems(rec, g2, c10=None, training=section(w)["detector_training"], cf1=None) == []
    assert len(events(w)) == n and xrun._bad_text(json.dumps(rec)) is None
    summary = xrun.phase1_summary_path(w.log).read_text()
    assert "x_detector report-g2-failed" in summary and "no_fix_found" in summary


def test_report_g2_failed_after_c10_refers_to_the_g2_of_the_retrained_detector(dworlds, tmp_path, monkeypatch):
    w = _retrained(dworlds, tmp_path, monkeypatch)
    sec = section(w)
    assert _report(w, "failed_after_c10") == 0
    rec = section(w)["g2_failed"]
    assert rec["reason"] == "failed_after_c10" and rec["c10_attempted"] is True
    assert rec["g2"] == xphase1.g2_identity(sec["g2"]) and rec["g2"]["retrain"] is True
    assert rec["g2"]["weights_sha256"] == sec["detector_training"]["frozen"]["sha256"]
    assert rec["c10"] == {"utc": sec["c10"]["utc"], "gate_report_sha256": sec["c10"]["gate_report_sha256"]}
    assert rec["c_f1"] == {"utc": sec["c_f1"]["utc"], "weights_sha256": sec["c_f1"]["weights_sha256"]}
    monkeypatch.setattr(x_phase1, "LEARNING_MODEL_LOADER", _loader)
    assert p1.run(w, "verify", "--stage", "learning") == 0
    ev = events(w, "verification", stage="learning")[-1]
    assert ev["records"]["c10"] and ev["records"]["g2_failed"] and ev["listed"]["g2_failed"] == "failed_after_c10"


def test_b12_no_c10_record_and_no_retrain_after_the_g2_failed_record(dworlds, tmp_path, monkeypatch, capsys):
    """B12: once G2 is reported as failed, c10 and retrain refuse (exit 2, nothing written): no further retrain."""
    w, sim = _copy(dworlds, "g2", tmp_path / "a", monkeypatch)
    assert _report(w, "no_fix_found") == 0
    p1.bump_gate(w)
    before = w.log.read_bytes()
    capsys.readouterr()
    assert run(w, *C10_ARGS) == 2  # would pass without B12: G2 failed and the gate report is new
    assert "B12" in "".join(capsys.readouterr()) and w.log.read_bytes() == before and "c10" not in section(w)
    w, sim = _c10_world(dworlds, tmp_path / "b", monkeypatch)
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    g2 = section(w)["g2"]
    p1.edit_log(w, lambda d: d["phase1"].update(g2_failed=xrun.make_record(
        "g2_failed", tool="scripts/x_detector.py", gate_report_sha256="2" * 64, reason="no_fix_found",
        g2_ap_pt=g2["ap_pt"], g2_threshold=0.6, g2=xphase1.g2_identity(g2), c10_attempted=False, c10=None,
        c_f1=None)))
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    before = w.log.read_bytes()
    capsys.readouterr()
    assert run(w, "retrain") == 2 and eng.calls == []
    assert "B12" in "".join(capsys.readouterr()) and w.log.read_bytes() == before


def test_report_g2_failed_reads_the_pass_field_and_writes_its_record_before_the_summary(dworlds, tmp_path,
                                                                                         monkeypatch, capsys):
    """R2c F1 (fixer round 1): report-g2-failed reads G2's own pass field, never a threshold of its own (a g2 record
    at exactly AP_pt 0.60 passed: nothing to report); a g2 record on other weights than the frozen detector or
    without its pass field is refused too (exit 2, nothing written). The record is written before the summary:
    a summary that cannot be written (exit 3) leaves the record in place."""
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    orig = w.log.read_text(encoding="utf-8")
    for edit, want in ((lambda d: d["phase1"]["g2"].update(ap_pt=0.6, passed=True, verdict="pass"), "G2 passed"),
                       (lambda d: d["phase1"]["g2"].update(weights_sha256="0" * 64), "belongs to other weights"),
                       (lambda d: d["phase1"]["g2"].pop("passed"), "no pass field")):
        w.log.write_text(orig, encoding="utf-8")
        p1.edit_log(w, edit)
        _refused(w, capsys, want, "no_fix_found")
    w.log.write_text(orig, encoding="utf-8")

    def no_summary(self, title, lines):
        raise OSError("synthetic: the summary cannot be written")

    with monkeypatch.context() as m:
        m.setattr(xrun.Phase1Log, "write_summary", no_summary)
        assert _report(w, "no_fix_found") == 3
    assert section(w)["g2_failed"]["reason"] == "no_fix_found" and events(w, "internal_error")
    assert _report(w, "no_fix_found") == 2  # written once


def test_report_g2_failed_refuses_a_g2_record_of_an_earlier_crop_store(dworlds, tmp_path, monkeypatch, capsys):
    """R2c F1 (fixer round 1): as cf1, report-g2-failed verifies the crop store and needs G2 and the detector on
    it. After a gated crop rebuild without a C10 record (a C10-type fix out of order) the failed G2 belongs to an
    earlier crop store: the report is refused (exit 2, nothing written), so B12 does not close the C10 path.

    Code round R3 (R2c item 11): x_phase1._require_check now refuses that crop rebuild itself
    (test_r3_crop_supersede_after_a_failed_g2_without_c10_is_refused); the state stays reachable only through logs
    of the code before R3 (the real P1-16 to P1-21 logs), so the new guard is switched off around the rebuild to
    keep this later check under test."""
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    assert run(w, "cf1") == 0
    p1.bump_gate(w)
    m0 = section(w)["crops"]["manifest_sha256"]
    monkeypatch.setattr(x_crops, "CROP_VAL_SHARE", 0.4)
    with monkeypatch.context() as m:  # the crop rebuild of the code before R3 (R2c item 11 switched off)
        m.setattr(x_phase1, "_require_logged_fix_for_crop_supersede", lambda ctx: None)
        assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    assert section(w)["crops"]["manifest_sha256"] != m0
    _refused(w, capsys, "the g2 record names another crop store than the current one", "no_fix_found")
    assert run(w, *C10_ARGS) == 0 and "c10" in section(w)  # the C10 path stays open


def test_r3_crop_supersede_after_a_failed_g2_without_c10_is_refused(dworlds, tmp_path, monkeypatch, capsys):
    """R2c item 11 (code round R3, author decision 2 of 10 Dec 2026): after a failed G2 and a new gate report, the
    crop-store supersede of x_crops.py without a c10 record would be an unlogged fix (B12, B13). It is refused
    (exit 2) through x_phase1._require_check, before any file call on the store and before any record: the log,
    the store (every file, manifest.json included) and the Trash are unchanged and the refusal names C10. A
    g2_failed record (no_fix_found) does not open it (the narrow rule, decision 12). With the c10 record the same
    supersede runs (the C10 path stays open)."""
    argv = ("--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30")
    w, _ = _copy(dworlds, "g2", tmp_path / "a", monkeypatch)
    assert section(w)["g2"]["passed"] is False and "c10" not in section(w)
    p1.bump_gate(w)

    def refused() -> None:
        log, store = w.log.read_bytes(), xc.store_hashes(w)
        manifest = xrun.sha256_file(xc.store_of(w) / "manifest.json")
        in_trash = sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []
        capsys.readouterr()
        assert xc.run_crops(w, *argv) == 2
        out = capsys.readouterr()
        assert "G2 failed and no C10 fix record exists" in out.out + out.err, out.out + out.err
        assert w.log.read_bytes() == log and xc.store_hashes(w) == store
        assert xrun.sha256_file(xc.store_of(w) / "manifest.json") == manifest
        assert (sorted(p.name for p in trash(w).iterdir()) if trash(w).is_dir() else []) == in_trash

    refused()
    assert _report(w, "no_fix_found") == 0 and section(w)["g2_failed"]["reason"] == "no_fix_found"
    refused()
    w2, _ = _c10_world(dworlds, tmp_path / "b", monkeypatch)  # the c10 record under the new gate report
    assert xc.run_crops(w2, *argv) == 0
    assert section(w2)["crops"]["gate_report_sha256"] == section(w2)["c10"]["gate_report_sha256"]


def test_verify_learning_checks_every_field_of_a_failed_after_c10_report(dworlds, tmp_path, monkeypatch):
    """R2c F1 (fixer round 1): the verifier (and x_scls, through xphase1.g2_failed_problems) checks a
    failed_after_c10 report against the C10 records, also when the log was edited: reason no_fix_found after a
    C10 chain, a re-run G2 older than the c10 record or under the first G2's gate report (the report's g2
    identity kept consistent), and c10_attempted, the c10 identity and the c_f1 identity of the report."""
    w = _retrained(dworlds, tmp_path, monkeypatch)
    assert _report(w, "failed_after_c10") == 0
    monkeypatch.setattr(x_phase1, "LEARNING_MODEL_LOADER", _loader)
    c10 = section(w)["c10"]
    orig = w.log.read_text(encoding="utf-8")

    def g2_edit(**kw):
        def edit(d):
            d["phase1"]["g2"].update(kw)
            d["phase1"]["g2_failed"]["g2"] = xphase1.g2_identity(d["phase1"]["g2"])
        return edit

    chain = "reason failed_after_c10 without the complete C10 chain"
    cases = {
        "no_fix_found_after_c10": (lambda d: d["phase1"]["g2_failed"].update(reason="no_fix_found", c_f1=None),
                                   "reason no_fix_found but a C10 record or a retrain exists"),
        "g2_before_c10": (g2_edit(utc="2000-01-01T00:00:00Z"), chain),
        "g2_first_gate": (g2_edit(gate_report_sha256=c10["g2_gate_report_sha256"]), chain),
        "c10_attempted": (lambda d: d["phase1"]["g2_failed"].update(c10_attempted=False),
                          "c10_attempted does not follow the C10 record"),
        "c10_utc": (lambda d: d["phase1"]["g2_failed"]["c10"].update(utc="2000-01-01T00:00:00Z"),
                    "names another C10 record than the log's"),
        "c_f1_utc": (lambda d: d["phase1"]["g2_failed"]["c_f1"].update(utc="2000-01-01T00:00:00Z"),
                     "names another c_F1 record than the log's"),
    }
    for name, (edit, want) in cases.items():
        w.log.write_text(orig, encoding="utf-8")
        p1.edit_log(w, edit)
        assert p1.run(w, "verify", "--stage", "learning") == 4, name
        probs = events(w, "verification", stage="learning")[-1]["problems"]
        assert any(f"phase1.g2_failed: {want}" in p for p in probs), (name, probs)


def test_c10_chain_complete_needs_every_link():
    """P1-19c (fixer round 1 of R2c): xphase1.c10_chain_complete needs the c10 record, the retrain, G2 on the
    retrained detector newer than the c10 record and under another gate report than the first G2, and c_F1 on
    the same weights after the retrain; each link is required on its own."""
    wsha = "a" * 64
    c10 = {"utc": "2026-12-09T10:00:00Z", "g2_gate_report_sha256": "1" * 64}
    training = {"phase": "retrain", "frozen": {"sha256": wsha}}
    g2 = {"utc": "2026-12-09T11:00:00Z", "gate_report_sha256": "2" * 64, "weights_sha256": wsha, "retrain": True}
    cf1 = {"retrain": True, "weights_sha256": wsha}
    assert xphase1.c10_chain_complete(c10, training, g2, cf1) is True
    for which, key, value in (("training", "phase", "train"), ("training", "frozen", {}), ("g2", "retrain", False),
                              ("g2", "utc", "2026-12-09T09:00:00Z"), ("g2", "gate_report_sha256", "1" * 64),
                              ("g2", "gate_report_sha256", None), ("g2", "weights_sha256", "b" * 64),
                              ("cf1", "retrain", False), ("cf1", "weights_sha256", "b" * 64)):
        recs = {"c10": dict(c10), "training": dict(training), "g2": dict(g2), "cf1": dict(cf1)}
        recs[which][key] = value
        assert xphase1.c10_chain_complete(recs["c10"], recs["training"], recs["g2"], recs["cf1"]) is False, (which,
                                                                                                             key, value)
    for missing in range(4):
        args = [c10, training, g2, cf1]
        args[missing] = None
        assert xphase1.c10_chain_complete(*args) is False


def test_the_cache_list_names_the_g2_failed_record_only_on_request():
    """R2c F1: x_cachelist.required_caches(..., g2_failed=True) adds the contingent record entry phase1.g2_failed
    (round R2a, after the C10 entry, as the c10 entry); the default list and every existing name are unchanged."""
    d = [f"v{i:02d}x" for i in range(20)]
    base = x_cachelist.required_caches(d, d[10:])
    assert x_cachelist.required_caches(d, d[10:], g2_failed=False) == base
    entry = x_cachelist.CacheEntry("logs/x_day1_checks.json", "g2_failed_record", "global", None, "log_key",
                                   "phase1.g2_failed", "learning", "R2a")
    with_f = x_cachelist.required_caches(d, d[10:], g2_failed=True)
    assert [e for e in with_f if e != entry] == list(base) and with_f.count(entry) == 1
    both = x_cachelist.required_caches(d, d[10:], c10=True, g2_failed=True)
    kinds = [e.kind for e in both]
    assert kinds.index("g2_failed_record") == kinds.index("c10_record") + 1 == kinds.index("c_f1_record") + 2
    assert x_cachelist.required_files(d, d[10:], g2_failed=True) == x_cachelist.required_files(d, d[10:])
    assert [e.kind for e in base if e.round == "R2a"] == [
        "crop_store", "crop_manifest", "crop_data_yaml", "crop_val_list", "coco_checkpoint", "coco_checkpoint_sha256",
        "detector_dry_run_record", "detector_training_record", "detector_weights", "detector_weights_sha256",
        "g2_detections", "g2_record", "c_f1_record"]
    assert x_cachelist.ROUNDS == ("R1", "R2a", "R2b") and "g2_failed_record" in xphase1.R2A_KINDS
    with pytest.raises(TypeError):
        x_cachelist.required_caches(d, d[10:], g2_failed=1)


def test_the_g2_failed_record_kind_follows_the_earlier_rounds():
    """R2c appends its one kind after the R2b kinds; code round R3 appends its four kinds after it, at the end of
    sarscreen.xrun (RECORD_KINDS = RECORD_KINDS + R3_RECORD_KINDS), so every earlier kind keeps its place. Code
    round R4a (DEC22 item 15 (c)) appends the phase-2 kinds after the R3 kinds: the phase-1 kinds are pinned as a
    prefix, so later rounds append without editing this file."""
    assert xrun.R2C_RECORD_KINDS == ("g2_failed",)
    assert xrun.R3_RECORD_KINDS == ("read_only", "exit_report", "remove_d_move", "remove_d")
    phase1_kinds = (xrun.R1_RECORD_KINDS + xrun.R2A_RECORD_KINDS + xrun.R2B_RECORD_KINDS + xrun.R2C_RECORD_KINDS
                    + xrun.R3_RECORD_KINDS)
    n = len(phase1_kinds)
    assert xrun.RECORD_KINDS[n - 4:n] == xrun.R3_RECORD_KINDS
    assert xrun.RECORD_KINDS[:n] == phase1_kinds
    assert x_detector.KEY_G2_FAILED == xphase1.G2_FAILED_KEY == "g2_failed"
    assert x_detector.G2_FAILED_REASONS == xphase1.G2_FAILED_REASONS == ("no_fix_found", "failed_after_c10")


# ------------------------------------------------------------------ verify --stage learning (C1)


YOLO11S = {"yaml_file": "yolo11s.yaml", "scale": "s"}


def _loader(path, sha):
    assert xrun.sha256_file(path) == sha
    return {"n_classes": 1 if Path(path).name == "x_yolo11s_best.pt" else 80, "stride": 32,
            "architecture": dict(YOLO11S)}


def _complete(dworlds, tmp_path, monkeypatch) -> p1.World:
    """The failed first G2 with c_F1, reported as failed under B12 (R2c F1: verify accepts a failed G2 only with
    the g2_failed record)."""
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    assert run(w, "cf1") == 0
    assert run(w, "report-g2-failed", "--reason", "no_fix_found") == 0
    monkeypatch.setattr(x_phase1, "LEARNING_MODEL_LOADER", _loader)
    return w


def test_verify_learning_passes_on_the_complete_r2a_caches_and_all_stays_refused(dworlds, tmp_path, monkeypatch):
    w = _complete(dworlds, tmp_path, monkeypatch)
    assert p1.run(w, "verify", "--stage", "learning") == 0
    ev = events(w, "verification", stage="learning")[-1]
    assert ev["ok"] and ev["rounds"] == ["R2a"] and ev["n_problems"] == 0
    assert ev["records"] == {"detector_dry_run": True, "detector_training": True, "g2": True, "c_f1": True,
                             "g2_failed": True}
    assert ev["listed"]["g2_failed"] == "no_fix_found"
    lst = ev["listed"]
    assert lst["detector_weights"] == section(w)["detector_training"]["frozen"]["sha256"]
    assert lst["cached_detections"] == section(w)["g2"]["cache"]["sha256"]
    assert lst["validation_crops"]["n"] == len(val_entries(w)) and not lst["c10"]
    assert ev["files"]["weights/x_yolo11s_best.pt"]["model"] == {"n_classes": 1, "stride": 32,
                                                                 "architecture": YOLO11S}
    assert ev["files"]["weights/yolo11s_coco.pt"]["model"]["architecture"] == YOLO11S
    assert ev["files"]["cache/xview3_crops/<crops>"]["n_crops"] == len(xc.manifest_of(w)["crops"])
    n = len(events(w))
    assert p1.run(w, "verify", "--stage", "all") == 2 and len(events(w)) == n


@pytest.mark.parametrize("missing", ["detector_prepare", "detector_dry_run", "detector_training", "g2", "c_f1",
                                     "c10_chain", "g2_failed"])
def test_a_premature_verify_learning_is_refused_without_a_record_or_a_hold(dworlds, tmp_path, monkeypatch, missing):
    """verify --stage learning closes P1-19 (or P1-19c): run before the whole chain it is refused (exit 2), with
    no verification record and no stop (no hold); with a C10 record in force it waits for the retrain chain, and
    with a failed G2 for the C10 round or the g2_failed record (R2c F1, B12)."""
    w = _complete(dworlds, tmp_path, monkeypatch)
    if missing == "c10_chain":
        p1.edit_log(w, lambda d: d["phase1"].update(c10={"kind": "c10", "utc": "2026-12-09T00:00:00Z",
                                                         "case": "crop_builder", "fix_kind": "labels", "fix": "x"}))
    else:
        p1.edit_log(w, lambda d: d["phase1"].pop(missing))
    n = len(events(w))
    assert p1.run(w, "verify", "--stage", "learning") == 2
    assert len(events(w)) == n and not events(w, "stop")


@pytest.mark.parametrize("what", ["png", "label", "weights", "cache", "scene_entry", "model", "architecture",
                                  "crops_module", "weights_module", "crops_inputs", "g2_inputs", "c_f1_inputs",
                                  "training_store", "c_f1_store", "g2_failed_stale", "g2_failed_reason",
                                  "g2_failed_passing", "g2_failed_ap", "g2_failed_unknown"])
def test_verify_learning_finds_each_problem(dworlds, tmp_path, monkeypatch, what):
    w = _complete(dworlds, tmp_path, monkeypatch)
    store = xc.store_of(w)
    m = xc.manifest_of(w)
    if what == "png":
        p = store / m["crops"][0]["image"]
        p.write_bytes(p.read_bytes() + b"\0")
    elif what == "label":
        e = next(c for c in m["crops"] if c["n_boxes"] > 0)
        (store / e["label"]).write_text("0 0.5 0.5\n")
    elif what == "weights":
        (weights(w) / "yolo11s_coco.pt.sha256").write_text("1" * 64 + "  yolo11s_coco.pt\n")
    elif what == "cache":
        (w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz").unlink()
    elif what == "scene_entry":
        m2 = dict(m, scenes=m["scenes"][1:])
        raw = x_crops.manifest_bytes(m2)
        (store / "manifest.json").write_bytes(raw)
        p1.edit_log(w, lambda d: d["phase1"]["crops"].update(manifest_sha256=xrun.sha256_bytes(raw)))
    elif what == "model":
        monkeypatch.setattr(x_phase1, "LEARNING_MODEL_LOADER",
                            lambda p, s: {"n_classes": 3, "stride": 32, "architecture": dict(YOLO11S)})
    elif what == "architecture":  # s7.1: a model that loads but is not YOLO11s
        monkeypatch.setattr(x_phase1, "LEARNING_MODEL_LOADER", lambda p, s: dict(
            _loader(p, s), architecture={"yaml_file": "yolo11n.yaml", "scale": "n"}))
    elif what in ("crops_module", "weights_module"):  # A7: a producing module changed without a logged reason
        key = "crops" if what == "crops_module" else "detector_training"

        def edit(d):
            mods = d["phase1"][key]["provenance"]["modules"]
            mods[sorted(mods)[-1]] = "0" * 64
        p1.edit_log(w, edit)
    elif what.endswith("_inputs"):  # A6: the record was computed from R1 caches that changed since
        key = what[:-len("_inputs")]

        def edit(d):
            ins = d["phase1"][key]["inputs"]
            ins[sorted(ins)[0]] = "0" * 64
        p1.edit_log(w, edit)
    elif what == "training_store":
        p1.edit_log(w, lambda d: d["phase1"]["detector_training"]["crops"].update(manifest_sha256="0" * 64))
    elif what == "g2_failed_stale":  # R2c F1: the report refers to an older G2 record
        p1.edit_log(w, lambda d: d["phase1"]["g2_failed"]["g2"].update(utc="2026-01-01T00:00:00Z"))
    elif what == "g2_failed_reason":  # the reason does not follow the C10 records
        p1.edit_log(w, lambda d: d["phase1"]["g2_failed"].update(reason="failed_after_c10"))
    elif what == "g2_failed_passing":  # a report while the latest G2 passes
        p1.edit_log(w, lambda d: d["phase1"]["g2"].update(passed=True, verdict="pass"))
    elif what == "g2_failed_ap":
        p1.edit_log(w, lambda d: d["phase1"]["g2_failed"].update(g2_ap_pt=0.5))
    elif what == "g2_failed_unknown":  # fixer round 1: a reason outside the two of B12
        p1.edit_log(w, lambda d: d["phase1"]["g2_failed"].update(reason="other"))
    else:
        p1.edit_log(w, lambda d: d["phase1"]["c_f1"].update(manifest_sha256="0" * 64))
    assert p1.run(w, "verify", "--stage", "learning") == 4
    ev = events(w, "verification", stage="learning")[-1]
    assert not ev["ok"] and ev["n_problems"] >= 1
    assert events(w, "stop")[-1]["reason"] == "verification_failed"
    want = {"architecture": "configuration", "crops_module": "phase1.crops: producing modules",
            "weights_module": "phase1.detector_training: producing modules", "crops_inputs": "phase1.crops: computed",
            "g2_inputs": "phase1.g2: computed", "c_f1_inputs": "phase1.c_f1: computed",
            "training_store": "cross: the training record names another crop store",
            "c_f1_store": "cross: the c_f1 record names another crop store",
            "g2_failed_stale": "phase1.g2_failed: refers to another G2 record than the latest",
            "g2_failed_reason": "phase1.g2_failed: reason failed_after_c10 without the complete C10 chain",
            "g2_failed_passing": "phase1.g2_failed: the latest G2 passes",
            "g2_failed_ap": "phase1.g2_failed: its AP_pt differs from the G2 record",
            "g2_failed_unknown": "phase1.g2_failed: unknown reason 'other'"}.get(what)
    assert want is None or any(want in p for p in ev["problems"]), ev["problems"]


def test_verify_learning_accepts_a_changed_module_with_a_logged_reason(dworlds, tmp_path, monkeypatch):
    """A7: a producing module of the crop store, the weights or the cached detections that changed since is
    accepted once x_phase1.py stale-reason logged the reason for its kind; before that the detector steps refuse
    and the verifier stops. R2c: the g2_failed record of the complete chain is a decision record without A7
    provenance (as c10): stale-reason works with it present and never names it as a kind."""
    w2 = _complete(dworlds, tmp_path / "b", monkeypatch)
    assert "g2_failed" in section(w2) and "provenance" not in section(w2)["g2_failed"]
    w = _complete(dworlds, tmp_path, monkeypatch)
    target = "src/sarscreen/xnet.py"
    old = section(w)["detector_training"]["provenance"]["modules"][target]
    fake = "1" * 64
    real = xrun.module_hashes

    def mh(files, project=None):
        return {f: (fake if f == target else h) for f, h in real(files, project=project).items()}

    monkeypatch.setattr(xrun, "module_hashes", mh)
    assert x_detector.current_module_hashes([target]) == {target: fake}
    n = len(events(w))
    assert run(w, "cf1") == 2 and len(events(w)) == n  # refused: the weights' producing module changed
    assert p1.run(w, "verify", "--stage", "learning") == 4
    point(monkeypatch, w2)  # back to the second world (copied and completed before the change)
    sr = ["stale-reason", "--module", target, "--reason", "a comment only (synthetic)", "--fix", "DEVIATIONS entry 99"]
    assert p1.run(w2, *sr) == 0
    logged = xrun.stale_reasons_of(section(w2))[target]
    assert logged[-1]["old_sha256"] == old and logged[-1]["new_sha256"] == fake
    assert logged[-1]["kinds"] == ["detector_weights", "g2_detections"]
    assert p1.run(w2, "verify", "--stage", "learning") == 0
    assert p1.run(w2, "stale-reason", "--module", target, "--kinds", "g2_failed", "--reason", "x", "--fix", "y") == 2
    assert p1.run(w2, *sr) == 2  # nothing stale any more for the module
    assert p1.run(w2, "stale-reason", "--module", target, "--kinds", "labels", "--reason", "x", "--fix", "y") == 2
    assert p1.run(w2, "stale-reason", "--module", "scripts/x_phase1.py", "--reason", "x", "--fix", "y") == 2


def test_the_detector_steps_refuse_a_crop_store_whose_r1_inputs_or_producing_modules_changed(dworlds, tmp_path,
                                                                                         monkeypatch):
    """A6 and A7 in the detector steps: a crop store built from R1 caches that changed since, or whose producing
    modules changed without a logged reason, is refused (exit 2) before any training or inference."""
    for what in ("inputs", "module", "no_provenance"):
        w, sim = _copy(dworlds, "dry", tmp_path / what, monkeypatch)
        sid = w.order[0]
        if what == "inputs":
            p1.edit_log(w, lambda d: d["phase1"]["pass_a"][sid]["caches"]["geometry"].update(sha256="0" * 64))
        elif what == "module":
            def edit(d):
                mods = d["phase1"]["crops"]["provenance"]["modules"]
                mods["scripts/x_crops.py"] = "0" * 64
            p1.edit_log(w, edit)
        else:
            p1.edit_log(w, lambda d: d["phase1"]["crops"].pop("provenance"))
        eng = StubEngine(sim)
        monkeypatch.setattr(x_detector, "ENGINE", eng)
        n = len(events(w))
        assert run(w, "train") == 2 and eng.calls == [] and len(events(w)) == n, what
        assert "detector_training" not in section(w)


def test_g2_and_cf1_refuse_a_detector_trained_on_another_crop_store(dworlds, tmp_path, monkeypatch):
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, "weak"))[0])
    p1.edit_log(w, lambda d: d["phase1"]["detector_training"]["crops"].update(val_list_sha256="0" * 64))
    assert run(w, "g2") == 2 and "g2" not in section(w)
    w2, _ = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    p1.edit_log(w2, lambda d: d["phase1"]["g2"].update(manifest_sha256="0" * 64))
    assert run(w2, "cf1") == 2 and "c_f1" not in section(w2)
    w3, _ = _copy(dworlds, "g2", tmp_path / "c", monkeypatch)

    def stale(d):
        ins = d["phase1"]["g2"]["inputs"]
        ins[sorted(ins)[0]] = "0" * 64
    p1.edit_log(w3, stale)
    assert run(w3, "cf1") == 2 and "c_f1" not in section(w3)


def test_g2_and_cf1_refuse_weights_and_cached_detections_whose_producing_modules_changed(dworlds, tmp_path,
                                                                                         monkeypatch):
    """A7 in the detector steps: g2 and cf1 refuse weights whose producing modules (training provenance) changed
    without a logged reason, and cf1 refuses cached detections whose producing modules changed (the cache and
    the g2 record made consistent, so only the A7 check can see it)."""
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, "weak"))[0])
    p1.edit_log(w, lambda d: d["phase1"]["detector_training"]["provenance"]["modules"].update(
        {"scripts/x_detector.py": "0" * 64}))
    n = len(events(w))
    assert run(w, "g2") == 2 and "g2" not in section(w) and len(events(w)) == n
    w2, _ = _copy(dworlds, "g2", tmp_path / "b", monkeypatch)
    p1.edit_log(w2, lambda d: d["phase1"]["detector_training"]["provenance"]["modules"].update(
        {"src/sarscreen/xnet.py": "0" * 64}))
    assert run(w2, "cf1") == 2 and "c_f1" not in section(w2)
    w3, _ = _copy(dworlds, "g2", tmp_path / "c", monkeypatch)
    cache = w3.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
    arrays, meta = xrun.read_cache_npz(cache)
    prov = dict(meta.pop("provenance"))
    prov["modules"] = dict(prov["modules"], **{"src/sarscreen/xnet.py": "0" * 64})
    cache.unlink()
    out = xrun.write_cache_npz(cache, arrays, meta, provenance=prov, record_name=x_detector.G2_CACHE_REL)
    prov2 = xrun.read_cache_npz(cache)[1]["provenance"]
    p1.edit_log(w3, lambda d: d["phase1"]["g2"]["cache"].update(sha256=out["sha256"], provenance=prov2))
    assert run(w3, "cf1") == 2 and "c_f1" not in section(w3)


def test_the_crops_and_training_records_carry_their_a7_provenance(dworlds):
    sec = section(dworlds["trained"])
    for key, kind, files in (("crops", "crop_store", xrun.CROP_PRODUCERS),
                             ("detector_training", "detector_weights", xrun.WEIGHTS_PRODUCERS)):
        prov = sec[key]["provenance"]
        assert prov["kind"] == kind and sorted(prov["modules"]) == sorted(files), key
        assert prov["modules"] == xrun.module_hashes(files) and prov["gate_report_sha256"] == sec[key][
            "gate_report_sha256"]
    rec = section(dworlds["g2"])
    assert rec["g2"]["cache"]["provenance"]["kind"] == "g2_detections"


# ------------------------------------------------------------------ the real trainer in a child interpreter


def test_the_real_trainer_follows_b7_the_deadline_the_safe_copy_and_the_resume(tmp_path):
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_path / "tmp")
    env.pop("PYTHONPATH", None)
    r = run_child([str(CHILD), "detector", str(tmp_path), str(PROJECT / "src")], library_helpers_ok=True,
                  cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("XNET_CHILD ")]
    assert r.returncode == 0 and lines, (r.returncode, r.stdout[-3000:], r.stderr[-6000:])
    rep = json.loads(lines[-1][len("XNET_CHILD "):])
    dry = rep["dry"]
    # B7: the clock is read exactly at the two in-loop epoch ends; the final evaluation's call is ignored
    assert dry["ends"] == [[1, 100.0], [2, 400.0]] and dry["clock_reads"] == 2 and dry["fit_calls"] == 3
    assert dry["best"] and "workers" not in dry["kwargs_keys"] and "patience" not in dry["kwargs_keys"]
    to = rep["timeout"]
    assert to["timed_out"] and to["ends"] == [1] and to["safe_equals_best"] and to["last_exists"] and to["safe_sha"]
    rs = rep["resume"]
    assert rs["ends"] == [2] and rs["fit_calls"] == 2 and rs["final_differs_from_safe"]
    assert rep["info"]["n_classes"] == 1 and rep["info"]["stride"] == 32 and rep["mismatch_refused"]
    # the G2 input path (load_crop_png, then XDetector.predict on the array) feeds the model the tensor that
    # Ultralytics builds from the PNG file itself, with the same detections; a VV/VH swap changes the tensor
    ch = rep["channel"]
    assert ch["n_inputs"] == 3 and ch["array_equals_file"] and ch["swap_differs"] and ch["png_equals_window"]
    assert ch["boxes_equal"] and ch["n_boxes"] > 0
    assert [(e["step"], e["epoch"], e["segment"]) for e in rep["events"]] == [
        ("dry-run", 1, 1), ("dry-run", 2, 1), ("train", 1, 1), ("resume", 2, 2)]
    assert rep["events"][2]["safe_copy_sha256"] == to["safe_sha"] and rep["events"][3]["final"]
    assert "alarm" in rep["disk_alarm_keys"] and rep["swap"]["swap_used_mib"] == 512.25
    assert all(f.startswith("proj/cache/ultralytics_runs/") for f in rep["runs_files"])
    assert "proj/cache/ultralytics_runs/x_detector_safe/train_best.pt" in rep["runs_files"]
    assert rep["root_runs"] == [] and rep["attempts"] == [] and rep["socket_events"] == [] and rep["refused"] == []


# ------------------------------------------------------------------ rails and the source


def test_nothing_is_written_outside_the_temporary_roots_and_no_runs_folder_appears(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS))
    allowed = os.path.realpath(str(tmp_path))
    session = os.path.realpath(os.environ.get("YOLO_CONFIG_DIR", str(tmp_path)))
    hits: List[tuple] = []

    def outside(p) -> bool:
        if not isinstance(p, (str, bytes, os.PathLike)):
            return False
        rp = os.path.realpath(os.fsdecode(os.fspath(p)))
        return not (rp == allowed or rp.startswith(allowed + os.sep))

    def wrap(owner, attr, check):
        orig = getattr(owner, attr)

        def spied(*a, **k):
            for p in check(a, k):
                if outside(p):
                    hits.append((attr, os.fsdecode(os.fspath(p))))
            return orig(*a, **k)

        monkeypatch.setattr(owner, attr, spied)

    def open_check(a, k):
        mode = a[1] if len(a) > 1 else k.get("mode", "r")
        return [a[0]] if isinstance(mode, str) and any(ch in mode for ch in "wax+") else []

    def os_open_check(a, k):
        flags = a[1] if len(a) > 1 else k.get("flags", 0)
        return [a[0]] if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) else []

    wrap(builtins, "open", open_check)
    wrap(io, "open", open_check)
    wrap(os, "open", os_open_check)
    for attr in ("replace", "rename"):
        wrap(os, attr, lambda a, k: list(a[:2]))
    for attr in ("mkdir", "makedirs", "unlink", "remove", "rmdir"):
        wrap(os, attr, lambda a, k: list(a[:1]))
    wrap(shutil, "move", lambda a, k: list(a[:2]))
    assert run(w, "dry-run") == 0
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim))
    assert run(w, "train") == 0
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, "weak"))[0])
    assert run(w, "g2") == 0 and run(w, "cf1") == 0
    assert hits == [] and session
    assert not (PROJECT / "runs").exists() and not (Path.home() / "runs").exists()
    assert not list(w.base.rglob("runs")) and (runs(w) / "train").is_dir()


def test_the_records_count_the_attempts_of_the_whole_run_and_g2_loads_its_model_inside_the_guard(dworlds, tmp_path,
                                                                                                monkeypatch):
    """Rails review F6: the model load of g2 runs inside the inner guard, and every record of a training or G2
    step carries the attempts of the outer guard of the run too (network_attempts_run), so an attempt refused
    outside the inner guard is not hidden."""
    import socket

    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    fac, _ = factory(plan_for(w, "weak"))
    seen = []

    def lookup():
        try:
            socket.getaddrinfo("example.invalid", 0)
        except xnet.NetworkBlocked:
            seen.append("blocked")

    def det_factory(*a, **k):
        seen.append(xnet.guard_active())
        lookup()
        return fac(*a, **k)

    real_verify = x_detector.verify_crops

    def verify(ctx, **k):
        lookup()  # outside the inner guard, inside the outer one
        return real_verify(ctx, **k)

    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", det_factory)
    monkeypatch.setattr(x_detector, "verify_crops", verify)
    assert run(w, "g2") == 0
    rec = section(w)["g2"]
    assert seen == ["blocked", True, "blocked"]
    assert rec["network_attempts"] == 1 and rec["network_attempts_run"] == 2
    tr = section(dworlds["trained"])["detector_training"]
    assert tr["network_attempts"] == 0 and tr["network_attempts_run"] == 0
    assert section(dworlds["dry"])["detector_dry_run"]["network_attempts_run"] == 0


def _argv_of(w: p1.World, cmd: str, src: str) -> List[str]:
    return {"prepare": ["prepare", "--source", src, "--origin", ORIGIN],
            "c10": ["c10", "--kind", "labels", "--case", "crop_builder", "--reason", "x", "--fix", "y"],
            "report-g2-failed": ["report-g2-failed", "--reason", "no_fix_found"]}.get(cmd, [cmd])


SUBCOMMANDS = ("prepare", "dry-run", "train", "resume", "g2", "cf1", "c10", "retrain", "report-g2-failed")


def _untouched(w: p1.World, before: bytes, eng: "StubEngine") -> None:
    assert w.log.read_bytes() == before and eng.calls == []


def test_a_failing_freeze_refuses_every_subcommand_before_the_gate_and_any_read(dworlds, tmp_path, monkeypatch):
    """Test (19) for x_detector: the freeze check comes first; when it fails nothing else runs (exit 2)."""
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)
    calls = []

    def refuse(project):
        calls.append("verify_freeze")
        raise xroot.DataAccessRefused("frozen rule check failed (synthetic)")

    def no(*a, **k):
        raise AssertionError("called after a failed freeze check")

    monkeypatch.setattr(xroot, "verify_freeze", refuse)
    for owner, name in ((xroot, "open_gate"), (x_detector.x_draw, "verify_freeze"), (xrun, "check_pins"),
                        (xrun, "run_environment"), (x_detector, "verify_crops"), (x_detector, "verify_coco")):
        monkeypatch.setattr(owner, name, no)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    before = w.log.read_bytes()
    for cmd in SUBCOMMANDS:
        calls.clear()
        assert run(w, *_argv_of(w, cmd, str(dworlds["source"]))) == 2, cmd
        assert calls == ["verify_freeze"], cmd
    _untouched(w, before, eng)


def test_a_failing_gate_refuses_every_subcommand_before_any_record(dworlds, tmp_path, monkeypatch):
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)

    def refuse_gate(r=None, *, purpose="read", report=None):
        raise xroot.DataAccessRefused("the gate report is stale (synthetic)")

    def no(*a, **k):
        raise AssertionError("called after a failed gate")

    monkeypatch.setattr(xroot, "open_gate", refuse_gate)
    monkeypatch.setattr(x_detector, "verify_crops", no)
    monkeypatch.setattr(x_detector, "verify_coco", no)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    before = w.log.read_bytes()
    for cmd in SUBCOMMANDS:
        assert run(w, *_argv_of(w, cmd, str(dworlds["source"]))) == 2, cmd
    _untouched(w, before, eng)


@pytest.mark.parametrize("bad", ["public", "data/Public", "public.tgz", "public_shoreline", "public.csv"])
def test_the_public_split_is_refused_by_name_in_every_path_argument_before_any_file_call(dworlds, tmp_path,
                                                                                       monkeypatch, bad):
    """Every path argument of x_detector (--root of each subcommand and prepare's --source) is checked against
    the public names before anything else (no freeze check, no log, no file call)."""
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(xroot, "verify_freeze", lambda project: calls.append("freeze"))
    monkeypatch.setattr(xrun, "Phase1Log", lambda *a, **k: calls.append("log"))
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    path = str(w.base / bad)
    for cmd in SUBCOMMANDS:
        assert run(w, *_argv_of(w, cmd, str(dworlds["source"])), "--root", path) == 2, cmd
    assert run(w, "prepare", "--source", str(w.base / bad / "ckpt.pt"), "--origin", ORIGIN) == 2
    assert run(w, "prepare", "--source", path, "--origin", ORIGIN) == 2
    assert calls == [] and eng.calls == []


def test_the_real_data_root_is_refused_by_every_subcommand_before_it_is_touched(dworlds, tmp_path, monkeypatch):
    """Test (19): --root naming the real data root is refused (exit 2) under the real-folder spy: no file call
    on it and no record. The author's list folder is never passed to the tool (decision D3)."""
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)
    hits = xs.real_folder_spy(monkeypatch)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    before = w.log.read_bytes()
    for cmd in SUBCOMMANDS:
        assert run(w, *_argv_of(w, cmd, str(dworlds["source"])), "--root", str(xroot.REAL_DATA_ROOT)) == 2, cmd
    assert run(w, "prepare", "--source", str(xroot.REAL_DATA_ROOT / "c.pt"), "--origin", ORIGIN) == 2
    assert hits == []
    _untouched(w, before, eng)


# ------------------------------------------------------------------ kill tests of the mutation review (fixer round 1)


def test_b8_a_hard_killed_rerun_is_the_second_crash(dworlds, tmp_path, monkeypatch):
    """B8 allows one rerun: a rerun that ends without a crash event (hard kill) still uses it up."""
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS, crash_in=1))
    assert run(w, "dry-run") == 3
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS, kill_in=1))
    with pytest.raises(HardKill):
        run(w, "dry-run")
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "dry-run") == 4 and eng.calls == []
    assert events(w, "stop")[-1]["reason"] == "dry_run_second_crash" and "detector_dry_run" not in section(w)


def test_resume_refuses_a_changed_configuration(dworlds, tmp_path, monkeypatch):
    """B14: the resume runs with the configuration of the interrupted run; a changed constant refuses."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, crash_in=3))
    assert run(w, "train") == 3
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    monkeypatch.setattr(x_detector, "AUGMENT", {**dict(rule_v3.DET_AUGMENT), "hsv_v": 0.3})
    assert run(w, "resume") == 2 and eng.calls == []


def test_g2_passes_at_exactly_0_60_and_fails_just_below(dworlds, tmp_path, monkeypatch):
    """s12 G2: AP_pt >= 0.60 passes (the boundary itself passes)."""
    for ap, want in ((0.6, True), (np.nextafter(0.6, 0.0), False)):
        w, _ = _copy(dworlds, "trained", tmp_path / str(want), monkeypatch)
        monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan_for(w, "weak"))[0])
        monkeypatch.setattr(xdetect, "ap_pt", lambda triples, _ap=ap: float(_ap))
        assert run(w, "g2") == 0
        rec = section(w)["g2"]
        assert rec["ap_pt"] == float(ap) and rec["passed"] is want and rec["verdict"] == ("pass" if want else "fail")


def test_c_f1_compares_float32_confidences_at_a_grid_value(dworlds, tmp_path, monkeypatch):
    """DEVIATIONS entry 20: the matched detections of the good plan have conf float32(0.9), below 0.9 in float64;
    c_F1 from the cache must count them at c = 0.9 (float32 comparison), as xdetect.f1_curve does."""
    w, _ = _copy(dworlds, "trained", tmp_path, monkeypatch)
    plan = plan_for(w, "good")
    monkeypatch.setattr(x_detector, "DETECTOR_FACTORY", factory(plan)[0])
    assert run(w, "g2") == 0 and run(w, "cf1") == 0
    want = expected_triples(w, plan)
    curve = xdetect.f1_curve(want)
    k = list(rule_v3.F1_CONF_GRID).index(0.9)
    assert curve["tp"][k] > 0  # the float32 comparison keeps the 0.9 detections at c = 0.9
    rec = section(w)["c_f1"]
    assert rec["f1_curve"] == [float(v) for v in curve["f1"]] and rec["c_f1"] == xdetect.choose_c_f1(want)


def test_a_second_retrain_refuses_even_without_the_run_folder(dworlds, tmp_path, monkeypatch):
    """s14 C10: one retrain; the refusal must not depend on the retrain run folder still being there."""
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch)
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, best=set(range(1, 21))))
    assert run(w, "retrain") == 0
    shutil.move(str(runs(w) / "retrain"), str(tmp_path / "moved_retrain_run"))
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "retrain") == 2 and eng.calls == []


def test_retrain_without_a_c10_record_refuses_after_a_crop_rebuild(dworlds, tmp_path, monkeypatch, capsys):
    """s14 C10: no retrain without the logged fix record, even when the crop store was rebuilt under a new gate;
    the refusal names the missing record (not a later check).

    Code round R3 (R2c item 11): x_phase1._require_check now refuses that crop rebuild itself
    (test_r3_crop_supersede_after_a_failed_g2_without_c10_is_refused); the state stays reachable only through logs
    of the code before R3 (the real P1-16 to P1-21 logs), so the new guard is switched off around the rebuild to
    keep this later refusal under test."""
    w, sim = _copy(dworlds, "g2", tmp_path, monkeypatch)
    p1.bump_gate(w)
    with monkeypatch.context() as m:  # the crop rebuild of the code before R3 (R2c item 11 switched off)
        m.setattr(x_phase1, "_require_logged_fix_for_crop_supersede", lambda ctx: None)
        assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    capsys.readouterr()
    assert run(w, "retrain") == 2 and eng.calls == [] and "c10" not in section(w)
    out = capsys.readouterr()
    assert "retrain needs the C10 fix record" in out.out + out.err


def test_a_shared_fix_needs_the_labels_cache_provenance_of_every_scene(dworlds, tmp_path, monkeypatch):
    """B13: a shared-code fix needs the labels caches rebuilt under the new gate; newer pass-A records whose
    labels cache still carries the old gate in its provenance refuse."""
    w, sim = _c10_world(dworlds, tmp_path, monkeypatch, case="shared")
    assert xc.run_crops(w, "--supersede", "--reason", "labels fixed", "--fix", "DEVIATIONS entry 30") == 0
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    c10 = section(w)["c10"]
    gate, lone = c10["gate_report_sha256"], w.order[3]

    def rerun_records(d):
        sec = d["phase1"]
        for sid, rec in sec["pass_a"].items():
            rec["utc"], rec["gate_report_sha256"] = c10["utc"], gate
            if sid != lone:
                rec["caches"]["labels"]["provenance"]["gate_report_sha256"] = gate
        for k in ("c2x", "item15", "g1"):
            sec[k]["utc"], sec[k]["gate_report_sha256"] = c10["utc"], gate

    p1.edit_log(w, rerun_records)
    assert run(w, "retrain") == 2 and eng.calls == []


def test_cf1_refuses_cached_detections_that_name_other_weights(dworlds, tmp_path, monkeypatch):
    """cf1: the cache must name the frozen weights (and the validation crops), even when its SHA-256 matches."""
    w, _ = _copy(dworlds, "g2", tmp_path, monkeypatch)
    cache = w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
    arrays, meta = xrun.read_cache_npz(cache)
    prov = meta.pop("provenance")
    meta["weights_sha256"] = "f" * 64
    cache.unlink()
    out = xrun.write_cache_npz(cache, arrays, meta, provenance=prov, record_name=x_detector.G2_CACHE_REL)
    p1.edit_log(w, lambda d: d["phase1"]["g2"]["cache"].update(sha256=out["sha256"]))
    assert run(w, "cf1") == 2 and "c_f1" not in section(w)


def test_a_changed_training_png_is_a_stop_before_the_dry_run(dworlds, tmp_path, monkeypatch):
    """Training reads the PNGs from disk: every training image is hashed against the manifest first."""
    w, sim = _copy(dworlds, "prepared", tmp_path, monkeypatch)
    e = [c for c in xc.manifest_of(w)["crops"] if c["split"] == "train"][0]
    p = xc.store_of(w) / e["image"]
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    img[0, 0, 0] ^= 1
    p.unlink()
    cv2.imwrite(str(p), img)
    eng = StubEngine(sim, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "dry-run") == 4 and eng.calls == []
    assert events(w, "stop")[-1]["reason"] == "crop_store_changed"


def test_training_and_the_dry_run_start_from_the_coco_copy(dworlds, tmp_path, monkeypatch):
    """s7.1: training (and the dry run) start from the verified COCO copy, never from another file."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "train") == 0
    got = Path(eng.calls[0]["weights"])
    assert got.name == x_detector.COCO_NAME and got.resolve() == (weights(w) / x_detector.COCO_NAME).resolve()
    assert not eng.calls[0]["resume"]
    w2, sim2 = _copy(dworlds, "prepared", tmp_path / "dry", monkeypatch)
    eng2 = StubEngine(sim2, durations=DRY_DURATIONS)
    monkeypatch.setattr(x_detector, "ENGINE", eng2)
    assert run(w2, "dry-run") == 0
    got2 = Path(eng2.calls[0]["weights"])
    assert got2.resolve() == (weights(w2) / x_detector.COCO_NAME).resolve() and not eng2.calls[0]["resume"]


class _OtherSaveDir(StubEngine):
    def __call__(self, spec, monitor):
        out = super().__call__(spec, monitor)
        out["save_dir"] = str(spec.run_dir.parent / "train2")
        return out


def test_training_into_another_run_folder_is_refused(dworlds, tmp_path, monkeypatch):
    """Ultralytics must train into the planned run folder; another save_dir is not recorded as a training."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    monkeypatch.setattr(x_detector, "ENGINE", _OtherSaveDir(sim))
    assert run(w, "train") != 0 and "detector_training" not in section(w)


def test_train_refuses_an_existing_run_folder(dworlds, tmp_path, monkeypatch):
    """train never trains into an existing run folder (Ultralytics would rename or mix runs)."""
    w, sim = _copy(dworlds, "dry", tmp_path, monkeypatch)
    (runs(w) / "train").mkdir(parents=True)
    eng = StubEngine(sim)
    monkeypatch.setattr(x_detector, "ENGINE", eng)
    assert run(w, "train") == 2 and eng.calls == [] and "detector_training" not in section(w)


def _set_log(w, **paths):
    def edit(d):
        for dotted, value in paths.items():
            keys = dotted.split("__")
            cur = d["phase1"]
            for k in keys[:-1]:
                cur = cur[k]
            cur[keys[-1]] = value
    p1.edit_log(w, edit)


@pytest.mark.parametrize("what", ["png_shape", "cross", "stale_module", "val_list_content"])
def test_verify_learning_finds_each_hidden_problem(dworlds, tmp_path, monkeypatch, what):
    """Problems whose SHA-256 values were made consistent: only the decode, cross-reference, module and val.txt
    content checks see them."""
    w = _complete(dworlds, tmp_path, monkeypatch)
    store = xc.store_of(w)
    m = xc.manifest_of(w)
    if what == "png_shape":
        e = m["crops"][0]
        ok, buf = cv2.imencode(".png", np.zeros((16, 16, 3), np.uint8))
        data = buf.tobytes()
        (store / e["image"]).write_bytes(data)
        crops = [dict(c, image_sha256=xrun.sha256_bytes(data)) if c["name"] == e["name"] else c for c in m["crops"]]
        raw = x_crops.manifest_bytes(dict(m, crops=crops))
        (store / x_crops.MANIFEST_NAME).write_bytes(raw)
        sha = xrun.sha256_bytes(raw)
        _set_log(w, crops__manifest_sha256=sha, g2__manifest_sha256=sha, c_f1__manifest_sha256=sha,
                 detector_training__crops__manifest_sha256=sha)
    elif what == "cross":
        _set_log(w, c_f1__g2__cache_sha256="0" * 64)
    elif what == "stale_module":
        cache = w.phase1 / "cache" / "xview3_detector" / "g2_detections.npz"
        arrays, meta = xrun.read_cache_npz(cache)
        prov = dict(meta.pop("provenance"))
        mods = dict(prov["modules"])
        mods[sorted(mods)[0]] = "0" * 64
        prov["modules"] = mods
        cache.unlink()
        out = xrun.write_cache_npz(cache, arrays, meta, provenance=prov, record_name=x_detector.G2_CACHE_REL)
        prov2 = xrun.read_cache_npz(cache)[1]["provenance"]
        _set_log(w, g2__cache__sha256=out["sha256"], g2__cache__provenance=prov2,
                 c_f1__g2__cache_sha256=out["sha256"])
    else:
        vl = store / x_crops.VAL_LIST_NAME
        lines = vl.read_text(encoding="ascii").splitlines(keepends=True)
        assert len(lines) >= 2
        raw = "".join(lines[::-1]).encode("ascii")
        vl.write_bytes(raw)
        sha = xrun.sha256_bytes(raw)
        _set_log(w, crops__val_list_sha256=sha, g2__val_list_sha256=sha, c_f1__val_list_sha256=sha,
                 detector_training__crops__val_list_sha256=sha)
    assert p1.run(w, "verify", "--stage", "learning") == 4
    ev = events(w, "verification", stage="learning")[-1]
    assert not ev["ok"] and ev["n_problems"] >= 1
    want = {"png_shape": "does not decode", "cross": "cross: the c_f1 record was computed from other cached",
            "stale_module": "producing modules changed since", "val_list_content": "does not list exactly"}[what]
    assert any(want in p for p in ev["problems"]), ev["problems"]


def test_the_label_caches_of_ultralytics_in_the_store_are_tolerated(dworlds, tmp_path, monkeypatch):
    """Ultralytics writes labels/train.cache and labels/val.cache into the crop store during training: they are
    not in the manifest, and neither the detector steps nor verify --stage learning treat them as foreign."""
    w = _complete(dworlds, tmp_path, monkeypatch)
    store = xc.store_of(w)
    for split in ("train", "val"):
        (store / "labels" / f"{split}.cache").write_bytes(b"label cache of Ultralytics (synthetic)")
    assert p1.run(w, "verify", "--stage", "learning") == 0
    w2, sim = _copy(dworlds, "prepared", tmp_path / "b", monkeypatch)
    for split in ("train", "val"):
        (xc.store_of(w2) / "labels" / f"{split}.cache").write_bytes(b"x")
    monkeypatch.setattr(x_detector, "ENGINE", StubEngine(sim, durations=DRY_DURATIONS))
    assert run(w2, "dry-run") == 0


def test_the_script_source_holds_no_link_no_path_and_no_parallel_loop():
    src = (PROJECT / "scripts" / "x_detector.py").read_text(encoding="utf-8")
    assert "://" not in src and "www." not in src and "/Users" not in src and "yolo11s.pt" not in src
    assert src.isascii() and "\u2013" not in src and "\u2014" not in src
    for word in ("ThreadPoolExecutor", "ProcessPool", "multiprocessing", "concurrent.futures", "pickle.load",
                 "torch.load", "import torch"):
        assert word not in src
    tree = ast.parse(src)
    top = {n.names[0].name for n in tree.body if isinstance(n, ast.Import)}
    assert "ultralytics" not in top and "torch" not in top
    assert p1._has_entry_point(tree) and p1._first_guard_from_main(tree)
    assert x_detector.G2_CACHE_REL == "cache/xview3_detector/g2_detections.npz"
    assert (x_detector.COCO_REL, x_detector.BEST_REL) == ("weights/yolo11s_coco.pt", "weights/x_yolo11s_best.pt")


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_x_detector_script.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(xroot.PHASE1_TEST_FILES)


def test_the_conftest_rail_puts_the_detector_on_the_cpu_and_refuses_its_default_trainer_and_detector():
    assert x_detector.DEVICE == "cpu"
    for hook in (x_detector.ENGINE, x_detector.DETECTOR_FACTORY, x_detector.COND_RUN, x_phase1.LEARNING_MODEL_LOADER):
        with pytest.raises(AssertionError, match="stand-in"):
            hook()
