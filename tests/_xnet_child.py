"""Child process of tests/test_xnet.py: Ultralytics work under sarscreen.xnet, in its own interpreter.

Run as ``python -I -B _xnet_child.py MODE ROOT SRC`` with the working folder and TMPDIR inside ROOT. Importing
Ultralytics changes process-wide state (OpenCV and OpenMP thread counts, numpy print options, the
environment), so the suite never imports it in its own process. Before anything else this child installs an
audit hook that records every socket event and refuses (raises) every write outside ROOT and every read of the
project's data, logs, cache and weights folders, the author's list folder and the user's Ultralytics settings
folder. Every default root of sarscreen.xrun and the MPS lock path of sarscreen.xnet are pointed into ROOT, as
tests/conftest.py does in the test process. The last line of stdout is "XNET_CHILD " and a JSON report.

Modes (synthetic data only, CPU only, tiny models built from a yaml config, no file named like a released
checkpoint):

* import: xnet.offline_env, then Ultralytics imported inside xnet.network_guard; the check of its offline
  state, and its own online check with the offline switch removed (the guard intercepts both lookups).
* convention: a network_window image written with xdetect.write_png, loaded by the Ultralytics training
  loader (build_yolo_dataset, validation mode: no augmentation) and passed to xnet.XDetector.predict as the
  array; the tensors that reach the model are compared, and the detector outputs are checked (float32).
* train: one training epoch of a tiny model on two synthetic PNGs (one training, one validation crop) with
  the rule's settings; the first training batch that reaches the model is captured for the channel order.
* detector (tests/test_x_detector_script.py): scripts/x_detector.ultralytics_train with x_detector.EpochMonitor
  on a tiny model at imgsz 64: a 2-epoch dry run under a fake clock (the epoch ends of B7, the final
  evaluation's callback ignored), a run stopped by the deadline after epoch 1 (the safe copy), the resume of
  that run from last.pt (B14), and x_phase1.load_model_info with the right and a wrong SHA-256.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

MODE, ROOT, SRC = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
_ROOT = os.path.realpath(str(ROOT))
_PROJECT = os.path.realpath(str(Path(SRC).resolve().parent))
_HOME = os.path.realpath(str(Path.home()))
_PROTECTED = [os.path.join(_PROJECT, n) for n in ("data", "logs", "cache", "weights", "runs")] + [
    os.path.join(_HOME, "Downloads", "xview3" + "_lists"), os.path.join(_HOME, "runs"),
    os.path.join(_HOME, "Library", "Application Support", "Ultralytics")]

SOCKET_EVENTS: list = []
REFUSED: list = []
_WRITE_EVENTS = ("os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.symlink", "os.link", "os.truncate",
                 "os.chmod", "os.chown", "os.utime", "shutil.copyfile", "shutil.copytree", "shutil.move",
                 "shutil.rmtree", "tempfile.mkstemp", "tempfile.mkdtemp")


def _real(p) -> str:
    s = os.fsdecode(p)
    if not os.path.isabs(s):
        s = os.path.join(os.getcwd(), s)
    return os.path.realpath(s)


def _under(p: str, root: str) -> bool:
    return p == root or p.startswith(root + os.sep)


_LOOKUPS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo")
_ADDRESSED = ("socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind")


def _network(event, args) -> bool:
    if event in _LOOKUPS:
        return True
    if event in _ADDRESSED:
        return getattr(args[0] if args else None, "family", None) != socket.AF_UNIX
    return False


def _hook(event, args):
    if event.startswith("socket.") and event not in ("socket.__new__", "socket.gethostname"):
        SOCKET_EVENTS.append(event)
        # rails review F8: with no xnet guard active, a lookup or a connection that is not a local Unix socket
        # is refused here; while a guard is active, xnet's own hook (installed after this one) refuses and
        # records it
        xn = sys.modules.get("sarscreen.xnet")
        if _network(event, args) and not (xn is not None and getattr(xn, "_ACTIVE", None)):
            REFUSED.append((event, "network"))
            raise PermissionError(f"the xnet test child refuses {event} outside the network guard")
        return
    paths, write = [], False
    if event == "open":
        path, mode, flags = args
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        paths = [path]
        if mode is not None:
            write = any(c in str(mode) for c in "wax+")
        else:
            write = bool(int(flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    elif event in _WRITE_EVENTS:
        paths = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
        write = True
    else:
        return
    for p in paths:
        r = _real(p)
        if any(_under(r, q) for q in _PROTECTED):
            REFUSED.append((event, "protected"))
            raise PermissionError(f"the xnet test child refuses {event} on a protected folder")
        if write and not (_under(r, _ROOT) or r.startswith("/dev/")):
            REFUSED.append((event, "outside"))
            raise PermissionError(f"the xnet test child refuses {event} outside its temporary root")


# Code round R2b: importing torchvision in the suite's own process (tests/test_xnet_scls.py builds GoogLeNet and
# ResNet-50 there) sets TORCHINDUCTOR_CACHE_DIR to a folder of the suite's temporary tree, and every child started
# later inherits it; torch then creates that folder, outside this child's root, which the hook above refuses. The
# child never takes the variable over: torch falls back to a folder under the child's own TMPDIR (inside ROOT).
os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
sys.addaudithook(_hook)
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402

from sarscreen import rule_v3, xdetect, xnet, xrun  # noqa: E402

for _attr, _rel in xrun.DEFAULT_ROOTS.items():
    setattr(xrun, _attr, ROOT.joinpath("proj", *_rel.split("/")))
xrun.DEFAULT_TRASH = ROOT / "Trash"
xnet.DEFAULT_MPS_LOCK = str(ROOT / "no_lock_parent" / ".mps_lock")

TINY_YAML = ("nc: 1\nbackbone:\n  - [-1, 1, Conv, [8, 3, 2]]\n  - [-1, 1, Conv, [8, 3, 2]]\n"
             "  - [-1, 1, Conv, [8, 3, 2]]\n  - [-1, 1, Conv, [8, 3, 2]]\n  - [-1, 1, Conv, [8, 3, 2]]\n"
             "head:\n  - [[2, 3, 4], 1, Detect, [nc]]\n")


def files_under(root: Path) -> list:
    return sorted(p.relative_to(ROOT).as_posix() for p in root.rglob("*") if p.is_file())


def tiny_checkpoint(name: str = "tiny_random.pt") -> Path:
    """A tiny detector with random weights (torch seed 0), saved as an Ultralytics checkpoint."""
    import torch
    from ultralytics import YOLO

    cfg = ROOT / "tiny.yaml"
    cfg.write_text(TINY_YAML)
    torch.manual_seed(0)
    ck = xrun.weights_root() / name
    ck.parent.mkdir(parents=True, exist_ok=True)
    YOLO(str(cfg), task="detect").save(str(ck))
    return ck


def crop_store(images: dict) -> Path:
    """images: {split: {stem: (uint8 array, label text)}} written as the crop store of stage B would."""
    store = xrun.crop_root()
    for split, items in images.items():
        (store / "images" / split).mkdir(parents=True, exist_ok=True)
        (store / "labels" / split).mkdir(parents=True, exist_ok=True)
        for stem, (img, text) in items.items():
            xdetect.write_png(store / "images" / split / f"{stem}.png", img)
            (store / "labels" / split / f"{stem}.txt").write_text(text)
    (store / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: object\n")
    return store


def capture_inputs(module, store: list):
    """Forward pre-hook: the input tensor of every forward call of ``module`` (prediction calls only)."""
    def pre(mod, args):
        x = args[0]
        if hasattr(x, "detach"):
            store.append(x.detach().cpu().numpy().copy())
    return module.register_forward_pre_hook(pre)


def mode_import() -> dict:
    env = xnet.offline_env()
    with xnet.network_guard() as g:
        uu = xnet.import_ultralytics()
        state = xnet.check_offline()
        saved = os.environ.pop("YOLO_OFFLINE")
        try:
            online = uu.is_online()
        finally:
            os.environ["YOLO_OFFLINE"] = saved
        attempts_by_ultralytics = list(g.attempts)
        try:
            socket.create_connection(("127.0.0.1", 9), timeout=1)
            blocked = False
        except xnet.NetworkBlocked:
            blocked = True
    return {"env": env, "state": state, "online_flag": uu.ONLINE, "autoinstall": uu.AUTOINSTALL,
            "config_ok": Path(uu.USER_CONFIG_DIR) == xrun.ultralytics_config_root() / "Ultralytics",
            "settings_sync": uu.SETTINGS["sync"], "is_online_without_switch": online,
            "attempts_by_ultralytics": attempts_by_ultralytics, "attempts": list(g.attempts),
            "direct_connect_blocked": blocked, "guard_active_after": xnet.guard_active(),
            "version": sys.modules["ultralytics"].__version__}


def _window(size: int) -> np.ndarray:
    """A network_window with a gradient, an invalid patch (NaN) and the raster edge inside the window."""
    yy, xx = np.mgrid[0:size - 8, 0:size - 4].astype(np.float32)
    vv = -40.0 + 0.5 * xx + 0.25 * yy
    vh = -48.0 + 0.3 * yy
    vv[5:9, 10:20] = np.nan
    img = xdetect.network_window(vv, vh, 0, 0, size)
    assert img.dtype == np.uint8 and img.shape == (size, size, 3)
    return img


def mode_convention() -> dict:
    import cv2
    import torch

    xnet.offline_env()
    size = 64
    img = _window(size)
    with xnet.network_guard() as g:
        xnet.import_ultralytics()
        from ultralytics.cfg import DEFAULT_CFG, get_cfg
        from ultralytics.data import build_yolo_dataset
        from ultralytics.data.utils import check_det_dataset

        store = crop_store({"train": {"w0": (img, "0 0.5 0.5 0.25 0.25\n")},
                            "val": {"w0": (img, "0 0.5 0.5 0.25 0.25\n")}})
        png = cv2.imread(str(store / "images" / "val" / "w0.png"), cv2.IMREAD_UNCHANGED)
        data = check_det_dataset(str(store / "data.yaml"))
        cfg = get_cfg(overrides={"imgsz": size, **dict(rule_v3.DET_AUGMENT)})
        ds = build_yolo_dataset(cfg, data["val"], 1, data, mode="val", stride=32)
        item = ds[0]
        train_input = item["img"].numpy()  # uint8 (3, h, w) as the trainer gets it, before preprocess_batch
        ck = tiny_checkpoint()
        det = xnet.XDetector(ck, sha256=xrun.sha256_file(ck), input_size=size, device="cpu")
        seen: list = []
        handle = capture_inputs(det.model.model, seen)
        out = det.predict([img])
        handle.remove()
        many = det.predict([img, img[::-1].copy(), np.zeros_like(img)])
        windows = det.detect_windows(img[..., 0].astype(np.float32) * 0 - 20.0, None, [(0, 0), (-8, 16)])
        info = det.info()
        torch_dtype = str(next(det.model.model.parameters()).dtype)
    pred_input = seen[-1][0]
    stored_reversed = img[..., ::-1].transpose(2, 0, 1)
    return {
        "png_equal": bool(png is not None and png.dtype == np.uint8 and np.array_equal(png, img)),
        "bgr_hyp": float(DEFAULT_CFG.bgr),
        "train_shape": list(train_input.shape), "pred_shape": list(pred_input.shape),
        "same_input": bool(np.array_equal(np.rint(pred_input * 255.0).astype(np.uint8), train_input)
                           and np.allclose(pred_input * 255.0, train_input, atol=1e-4)),
        "train_is_reversed_file_order": bool(np.array_equal(train_input, stored_reversed)),
        "channel_means_stored": [float(img[..., c].mean()) for c in range(3)],
        "channel_means_model": [float(train_input[c].mean()) for c in range(3)],
        "n_results": [len(out), len(many), len(windows)],
        "dtypes": sorted({str(d.boxes.dtype) for d in out + many + windows}
                         | {str(d.conf.dtype) for d in out + many + windows}),
        "shapes_ok": all(d.boxes.ndim == 2 and d.boxes.shape[1] == 4 and d.conf.shape == (d.boxes.shape[0],)
                         for d in out + many + windows),
        "max_det_ok": all(d.boxes.shape[0] <= rule_v3.DET_MAX_DET for d in out + many + windows),
        "conf_floor_ok": all(bool((d.conf >= rule_v3.DET_CONF).all()) for d in out + many + windows),
        "info": info, "torch_dtype": torch_dtype, "attempts": list(g.attempts),
        "runs_files": files_under(xrun.ultralytics_runs_root()) if xrun.ultralytics_runs_root().exists() else [],
    }


def mode_train() -> dict:
    xnet.offline_env()
    size = 64
    vv = np.full((size, size), -10.0, np.float32)  # g_VV = 170
    vh = np.full((size, size), -30.0, np.float32)  # g_VH = 85, g_mean = g(-20) = rint(127.5) = 128
    img = xdetect.network_window(vv, vh, 0, 0, size)
    text = xdetect.yolo_label_text(xdetect.crop_labels(np.array([[22.0, 22.0, 42.0, 42.0]]), 0, 0, size))
    with xnet.network_guard() as g:
        xnet.import_ultralytics()
        from ultralytics import YOLO

        store = crop_store({"train": {"a": (img, text)}, "val": {"b": (img, text)}})
        before = files_under(store)
        ck = tiny_checkpoint()
        model = YOLO(str(ck), task="detect")
        batches: list = []

        def on_pretrain_routine_end(trainer):
            def pre(mod, args):
                if mod.training and isinstance(args[0], dict) and not batches:
                    batches.append(args[0]["img"].detach().cpu().numpy().copy())
            trainer.model.register_forward_pre_hook(pre)

        model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)
        model.train(data=str(store / "data.yaml"), epochs=1, imgsz=size, batch=rule_v3.DET_TRAIN_BATCH,
                    device="cpu", workers=0, project=str(xnet.runs_root()), name="train", exist_ok=False,
                    plots=False, deterministic=True, seed=rule_v3.DET_TRAIN_SEED, verbose=False,
                    **dict(rule_v3.DET_AUGMENT))
        best = xnet.runs_root() / "train" / "weights" / "best.pt"
        det = xnet.XDetector(best, sha256=xrun.sha256_file(best), input_size=size, device="cpu")
        seen: list = []
        handle = capture_inputs(det.model.model, seen)
        det.predict([img])
        handle.remove()
    b = np.rint(batches[0][0] * 255.0).astype(np.int32)  # (3, h, w), first image of the first batch
    grey = (b[0] == b[1]) & (b[1] == b[2])
    content = ~grey
    ordered = (b[2] > b[0]) & (b[0] > b[1])
    p = np.rint(seen[-1][0] * 255.0).astype(np.int32)
    return {
        "store_before": before, "store_after": files_under(store),
        "runs_files": files_under(xnet.runs_root()),
        "config_files": files_under(xrun.ultralytics_config_root()),
        "train_batch_shape": list(batches[0].shape), "content_share": float(content.mean()),
        "ordered_share": float(ordered[content].mean()) if content.any() else 0.0,
        "pred_values": sorted({tuple(int(v) for v in p[:, i, j]) for i in range(0, size, 7) for j in range(0, size, 7)}),
        "attempts": list(g.attempts),
    }


def mode_detector() -> dict:
    sys.path.insert(0, str(Path(SRC).resolve().parent / "scripts"))
    import x_detector
    import x_phase1

    class _Proc:
        def __init__(self, out):
            self.stdout, self.returncode, self.stderr = out, 0, ""

    swap = "vm.swapusage: total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)\n"
    x_detector.COND_RUN = lambda cmd, **kw: _Proc(swap if "vm.swapusage" in cmd else "")
    x_detector.DEVICE = "cpu"
    # rails review F9: the disk guard reads a fixed 500 GiB here (its own tests are in the main suite), so this
    # test does not depend on the free space of the temporary volume
    xrun.FREE_DISK_READER = lambda p: 500 * (1 << 30)
    xnet.offline_env()
    size = 64
    vv = np.full((size, size), -30.0, np.float32)
    vh = np.full((size, size), -40.0, np.float32)
    vv[20:30, 20:30], vh[20:30, 20:30] = 10.0, 0.0
    img = xdetect.network_window(vv, vh, 0, 0, size)
    text = xdetect.yolo_label_text(xdetect.crop_labels(np.array([[15.0, 15.0, 35.0, 35.0]]), 0, 0, size))
    events: list = []
    with xnet.network_guard() as g:
        xnet.import_ultralytics()
        store = crop_store({"train": {"a": (img, text), "b": (img[:, ::-1].copy(), text)}, "val": {"c": (img, text)}})
        ck = tiny_checkpoint()
        # 1. the dry run: two epochs, a clock that gives 100, 400, 900, ... at its successive reads
        reads = {"n": 0}

        def clock():
            reads["n"] += 1
            return 100.0 * reads["n"] ** 2

        cfg = x_detector.train_config(epochs=2, patience=None, name="dry_run_1", imgsz=size)
        spec = x_detector.TrainSpec(weights=ck, kwargs=x_detector.call_kwargs(cfg), resume=False,
                                    run_dir=x_detector.run_dir_of("dry_run_1"))
        mon = x_detector.EpochMonitor(step="dry-run", phase="dry-run", segment=1, run_name="dry_run_1", clock=clock,
                                      wall=lambda: 0.0, deadline=None, safe_path=None, emit=events.append, attempt=1)
        facts = x_detector.ultralytics_train(spec, mon)
        dry = {"ends": mon.ends, "fit_calls": mon.fit_calls, "clock_reads": reads["n"], "facts": facts,
               "kwargs_keys": sorted(spec.kwargs), "best": (spec.run_dir / "weights" / "best.pt").is_file()}
        # 2. a run stopped by the deadline at the end of epoch 1
        wall = {"t": 0.0}

        def emit(rec):
            events.append(rec)
            if rec["epoch"] == 1:
                wall["t"] = 50.0

        cfg2 = x_detector.train_config(epochs=2, patience=1, name="train", imgsz=size)
        run2 = x_detector.run_dir_of("train")
        spec2 = x_detector.TrainSpec(weights=ck, kwargs=x_detector.call_kwargs(cfg2), resume=False, run_dir=run2)
        safe = x_detector.safe_path_of("train")
        mon2 = x_detector.EpochMonitor(step="train", phase="train", segment=1, run_name="train", clock=time_mono,
                                       wall=lambda: wall["t"], deadline=10.0, safe_path=safe, emit=emit)
        try:
            x_detector.ultralytics_train(spec2, mon2)
            timed_out = False
        except x_detector.TrainingTimeout:
            timed_out = True
        best2 = run2 / "weights" / "best.pt"
        timeout = {"timed_out": timed_out, "ends": [n for n, _ in mon2.ends], "safe_sha": mon2.safe_sha,
                   "safe_equals_best": xrun.sha256_file(safe) == xrun.sha256_file(best2),
                   "last_exists": (run2 / "weights" / "last.pt").is_file()}
        # 3. the resume from last.pt (same configuration, read from the checkpoint)
        spec3 = x_detector.TrainSpec(weights=run2 / "weights" / "last.pt", kwargs=x_detector.call_kwargs(cfg2),
                                     resume=True, run_dir=run2)
        mon3 = x_detector.EpochMonitor(step="resume", phase="train", segment=2, run_name="train", clock=time_mono,
                                       wall=lambda: 0.0, deadline=1e12, safe_path=safe, emit=events.append,
                                       best_sha=mon2.best_sha, best_epoch=mon2.best_epoch)
        facts3 = x_detector.ultralytics_train(spec3, mon3)
        best_sha = xrun.sha256_file(best2)
        resume = {"ends": [n for n, _ in mon3.ends], "fit_calls": mon3.fit_calls, "facts": facts3,
                  "final_differs_from_safe": best_sha != xrun.sha256_file(safe)}
        # 4. the G2 input path (x_detector.load_crop_png, then XDetector.predict on the array) against
        # Ultralytics reading the same PNG from its file: the tensors that reach the model are identical, a
        # VV/VH swap is not
        x_detector.CROP_PX = size
        png = store / "images" / "val" / "c.png"
        arr = x_detector.load_crop_png(store, {"image": "images/val/c.png", "image_sha256": xrun.sha256_file(png)})
        seen: list = []

        def grab(_mod, args):
            seen.append(args[0].detach().cpu().numpy().copy())

        det = xnet.XDetector(best2, sha256=best_sha, input_size=size, device="cpu", runs_root=xnet.runs_root())
        h = det.model.model.register_forward_pre_hook(grab)
        got = det.predict([arr])[0]
        det.predict([np.ascontiguousarray(arr[..., [1, 0, 2]])])
        h.remove()
        from ultralytics import YOLO
        ref = YOLO(str(best2), task="detect")
        h = ref.model.register_forward_pre_hook(grab)
        res = ref.predict(source=str(png), imgsz=size, conf=xnet.PREDICT_CONF, iou=xnet.PREDICT_IOU,
                          max_det=xnet.PREDICT_MAX_DET, half=False, device="cpu", verbose=False, save=False)[0]
        h.remove()
        channel = {"n_inputs": len(seen), "array_equals_file": bool(np.array_equal(seen[0], seen[2])),
                   "swap_differs": not np.array_equal(seen[1], seen[0]),
                   "boxes_equal": bool(np.array_equal(got.boxes, res.boxes.xyxy.cpu().numpy().astype(np.float32))
                                       and np.array_equal(got.conf, res.boxes.conf.cpu().numpy().astype(np.float32))),
                   "n_boxes": int(len(got.conf)), "png_equals_window": bool(np.array_equal(arr, img))}
        # 5. the model loader of verify --stage learning
        info = x_phase1.load_model_info(best2, best_sha)
        try:
            x_phase1.load_model_info(best2, "0" * 64)
            mismatch = False
        except xnet.WeightsMismatch:
            mismatch = True
    return {"dry": dry, "timeout": timeout, "resume": resume, "info": info, "mismatch_refused": mismatch,
            "channel": channel,
            "events": [{k: e.get(k) for k in ("epoch", "segment", "best_changed", "best_epoch", "safe_copy_sha256",
                                              "final", "step")} for e in events],
            "disk_alarm_keys": sorted(events[0]["disk"]) if events else [], "swap": events[0]["swap"] if events else None,
            "runs_files": files_under(xnet.runs_root()), "store_files": files_under(store),
            "root_runs": sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("runs")),
            "attempts": list(g.attempts)}


def mode_unguarded() -> dict:
    """Outside any xnet guard: the child's own hook refuses a lookup and an internet connection (rails review
    F8); a local Unix socket pair stays allowed."""
    out = {}
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for name, call in (("lookup", lambda: socket.getaddrinfo("example.invalid", 0)),
                       ("connect", lambda: s.connect(("127.0.0.1", 9)))):
        try:
            call()
            out[name] = "allowed"
        except PermissionError:
            out[name] = "refused_by_child"
        except OSError as e:
            out[name] = type(e).__name__
    s.close()
    a, b = socket.socketpair()
    a.close()
    b.close()
    return {"results": out, "guard_active": xnet.guard_active()}


def time_mono() -> float:
    import time
    return time.monotonic()


try:
    report = {"import": mode_import, "convention": mode_convention, "train": mode_train,
              "detector": mode_detector, "unguarded": mode_unguarded}[MODE]()
    report["socket_events"] = SOCKET_EVENTS
    report["refused"] = REFUSED
    print("XNET_CHILD " + json.dumps(report, default=str))
except BaseException:
    import traceback
    traceback.print_exc()
    print("XNET_CHILD " + json.dumps({"error": True, "socket_events": SOCKET_EVENTS, "refused": REFUSED}))
    sys.exit(1)
