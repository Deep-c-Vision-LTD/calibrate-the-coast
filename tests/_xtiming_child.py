"""Child process of tests/test_x_timing_script.py: the parts of the speed test that need torch, OpenCV or Ultralytics
(code round R7, R7_SHEET.md section 8.4; DEC21 items 3 and 4; QD8), in their own interpreter.

Run as ``python -I -B _xtiming_child.py MODE ROOT SRC`` with the working folder and TMPDIR inside ROOT (SRC: the src
folder of the project; its scripts folder lies beside it). Importing Ultralytics changes process-wide state (OpenCV and
OpenMP thread counts, the environment), so the suite never imports it in its own process. Before anything else this
child installs an audit hook that refuses (raises) every network lookup or connection outside xnet.network_guard and
every write outside ROOT, as tests/_xnet_child.py does; every default root of sarscreen.xrun and the MPS lock path of
sarscreen.xnet are pointed into ROOT. The last line of stdout is "XTIMING_CHILD " and a JSON report. CPU only, no
weights file, no released checkpoint.

Modes:

* threads: xnet.offline_env, Ultralytics imported (xnet.import_ultralytics), then timing.set_threads(10) and the
  thread counts of x_timing.THREADS (DEC21 item 3: (10, 14)); then, if a detector can be built offline from the
  packaged model file without weights (yolo11s.yaml), a predict, timing.set_threads(10) and a second predict, and the
  counts again (else the class of the error that stopped it).
* flops: xtiming.network_flops of Conv2d(3, 8, 3, padding=1, bias=False), Flatten, Linear(2048, 4) at size 16.
* nnpack: x_timing.NNPACK_OFF; its check with NNPACK off, then with NNPACK switched on again (DEC21 item 4).
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

MODE, ROOT, SRC = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
_ROOT = os.path.realpath(str(ROOT))
_WRITE_EVENTS = ("os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.symlink", "os.link", "os.truncate",
                 "os.chmod", "os.chown", "os.utime", "shutil.copyfile", "shutil.copytree", "shutil.move",
                 "shutil.rmtree", "tempfile.mkstemp", "tempfile.mkdtemp")
_LOOKUPS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo")
_ADDRESSED = ("socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind")
REFUSED: list = []


def _real(p) -> str:
    s = os.fsdecode(p)
    return os.path.realpath(s if os.path.isabs(s) else os.path.join(os.getcwd(), s))


def _hook(event, args):
    if event in _LOOKUPS or (event in _ADDRESSED and getattr(args[0] if args else None, "family", None)
                             != socket.AF_UNIX):
        xn = sys.modules.get("sarscreen.xnet")
        if not (xn is not None and getattr(xn, "_ACTIVE", None)):
            REFUSED.append((event, "network"))
            raise PermissionError(f"the x_timing test child refuses {event} outside the network guard")
        return
    if event == "open":
        path, mode, flags = args
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        write = any(c in str(mode) for c in "wax+") if mode is not None else bool(
            int(flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        paths = [path] if write else []
    elif event in _WRITE_EVENTS:
        paths = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
    else:
        return
    for p in paths:
        r = _real(p)
        if not (r == _ROOT or r.startswith(_ROOT + os.sep) or r.startswith("/dev/")):
            REFUSED.append((event, "outside"))
            raise PermissionError(f"the x_timing test child refuses {event} outside its temporary root")


os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
sys.addaudithook(_hook)
sys.path[:0] = [SRC, str(Path(SRC).parent / "scripts")]

import numpy as np  # noqa: E402

from sarscreen import timing, xnet, xrun, xtiming  # noqa: E402

for _attr, _rel in xrun.DEFAULT_ROOTS.items():
    setattr(xrun, _attr, ROOT.joinpath("proj", *_rel.split("/")))
xrun.DEFAULT_TRASH = ROOT / "Trash"
xnet.DEFAULT_MPS_LOCK = str(ROOT / "no_lock_parent" / ".mps_lock")

import x_timing  # noqa: E402


def mode_threads() -> dict:
    xnet.offline_env()
    xnet.import_ultralytics()
    timing.set_threads(10)
    out = {"after_import": list(x_timing.THREADS())}
    try:
        with xnet.network_guard():
            from ultralytics import YOLO

            model = YOLO("yolo11s.yaml", task="detect")
            image = np.zeros((64, 64, 3), np.uint8)
            model.predict(image, imgsz=64, device="cpu", verbose=False)
            timing.set_threads(10)
            model.predict(image, imgsz=64, device="cpu", verbose=False)
        out["after_second_predict"] = list(x_timing.THREADS())
    except Exception as e:  # noqa: BLE001 - the main session records why no detector could be built
        out["no_detector"] = type(e).__name__
    return out


def mode_flops() -> dict:
    import torch

    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1, bias=False), torch.nn.Flatten(),
                              torch.nn.Linear(2048, 4)).eval()
    return {"flops": int(xtiming.network_flops(net, 16))}


def mode_nnpack() -> dict:
    import torch

    check = x_timing.NNPACK_OFF()
    check()
    out = {"off": torch._C._get_nnpack_enabled()}
    torch.backends.nnpack.set_flags(True)
    try:
        check()
        out["on"] = "passed"
    except RuntimeError:
        out["on"] = "raised"
    return out


if __name__ == "__main__":
    report = {"threads": mode_threads, "flops": mode_flops, "nnpack": mode_nnpack}[MODE]()
    print("XTIMING_CHILD " + json.dumps({**report, "refused": REFUSED}, sort_keys=True), flush=True)
