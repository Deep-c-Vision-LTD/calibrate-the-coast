"""Learning infrastructure of phase 1 (code round R2a of xview3_dev/PHASE1_PLAN.md, P1-04, infrastructure part).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 7.1 and 7.3, 8.9, 15 and 16), the author answers of 8 Dec 2026,
22:15Z (B9 run conditions, B10, B14 crashes and stale locks) and the decisions D1 to D3 of 9 Dec 2026:

* ``offline_env``: Ultralytics 8.4.66 is offline only if YOLO_OFFLINE is "true" (the string; "1" is not
  recognised, and its import then resolves two public host names). Its settings live in a project-local
  folder (YOLO_CONFIG_DIR, the folder ``xrun.ultralytics_config_root``), written before the first import with
  the exact key set of its settings schema 0.0.6 (a different key set or type makes it reset the file to its
  defaults, sync on): sync off, every integration off, no key, runs under ``xrun.ultralytics_runs_root``.
  Package installs are off (YOLO_AUTOINSTALL "false"), matplotlib keeps its cache in the same folder
  (MPLCONFIGDIR), and ULTRALYTICS_API_KEY is removed. ``check_offline`` refuses when any of this does not hold,
  before and after the import.
* ``network_guard``: a fail-closed guard (an audit hook, so it also covers the C socket layer). While a guard
  is active in the process, every connect, send to an address or bind of a socket that is not a local Unix
  socket, every host name lookup, and every start of a downloader program (curl, wget, git, pip, ...) raises
  ``NetworkBlocked`` (an OSError, so libraries take their offline path) and is recorded. A program is found
  behind a shell command string (sh, bash, zsh and others with -c, every command of the string, nested shells),
  behind env-style prefixes (env, nohup, timeout, ...) and behind a leading VAR=value; os.system strings go
  through the same check; a string that does not parse is refused. The test suite's session guard
  (``rail=True``, ``allow_loopback=True``) admits the loopback interface only and is not counted by
  ``guard_active``.
* ``check_pins``: the pin check of rule section 15 (``xrun.check_pins``).
* ``mps_session``: the shared MPS lock (``mpslock.mps_lock``, an atomic mkdir lock that other local GPU jobs also
  use) with the run conditions of B9: mains power and Low Power Mode off are required before the wait and again
  once the lock is held; the 1-minute load average is logged against the target 2.0 of section 8.9. Acquire and
  release times are logged as mps_lock records. The wrapper never breaks, removes or replaces a lock: a held lock
  is waited on or refused, and only ``mpslock.mps_lock`` releases the lock this run took, and only while the
  folder at the lock path is still the one this run created (device, inode, birth time); otherwise it is left in
  place and the block ends in a stop for the author (``xrun.RunStop``, reason mps_lock_not_intact).
* ``XDetector``: the inference wrapper of section 7.3: the weights SHA-256 is checked before (and again after)
  loading; imgsz equal to the input size (no resizing: the size must be a multiple of the model stride), conf
  0.001, NMS IoU 0.7, max_det 300, FP32 (half=False), batches of 16, device MPS unless another is passed; boxes
  (x0, y0, x1, y1 in window pixels) and confidences come out as float32.
* Channel convention: ``xdetect.write_png`` stores the network input array as it is and ``cv2.imread`` returns it;
  the Ultralytics training loader reads a PNG with OpenCV and reverses the channels (Format, bgr 0.0), and its
  predict path reverses the channels of a numpy input. Arrays are therefore passed to ``XDetector.predict``
  exactly as ``xdetect.network_window`` returns them (or as read back from the crop PNG), and the model sees the
  same order in training and inference (tests/test_xnet.py proves it on a tiny model). Network inputs come
  only from ``xdetect.network_window`` (``window_inputs``), never from the version 2.0 classifier input.

* S-CLS (code round R2b, P1-05, library part; INTERFACES section 18): ``build_scls`` (rule s4 backbone with the
  C11 fallback and the B17 name-prefix check), ``scls_input`` (B5), ``dihedral`` (B3), ``scls_units`` and
  ``scls_split`` (label of critique R5, split of B1), ``sampler_weights`` and ``epoch_draws`` (B2),
  ``CoreStoreBuilder`` (B6 memory or temporary-file core store), ``train_scls`` and ``resume_scls`` (s4 recipe,
  B4 selection, B14 checkpoints, A11 per-epoch disk and swap), weights and AUC-log bytes, and
  ``scls_score_grid`` (the D2 scores of the half-split model).

Ultralytics and torch are imported only when a detector is loaded (``import_ultralytics``), and torch,
torchvision and scikit-learn only when an S-CLS function needs them, so this module imports from src alone
without them. OpenCV is imported with the module, through ``sarscreen.xdetect`` (network
windows, PNG writer); on some systems its import adds a library search path variable to os.environ (rails review
F7 of round R2a), so importing xnet is not free of environment changes. Rail 8: no record, message or exception
text carries a link or an absolute path. While PYTEST_CURRENT_TEST is set, every path goes through
``xrun.guard_path`` and the shared lock of ``rule.MPS_LOCK`` is refused by string comparison before any
file-system call.
"""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import math
import zlib
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import mpslock, rule, rule_v3, xdetect, xrun

# ------------------------------------------------------------------ constants

ULTRALYTICS_VERSION = rule_v3.ULTRALYTICS_VERSION
SETTINGS_VERSION = "0.0.6"  # schema version of the settings of Ultralytics 8.4.66 (SettingsManager)
SETTINGS_SUBDIR = "Ultralytics"  # Ultralytics uses YOLO_CONFIG_DIR/Ultralytics as its config folder
SETTINGS_NAME = "settings.json"
MPL_SUBDIR = "matplotlib"
INTEGRATIONS: Tuple[str, ...] = ("clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard",
                                 "wandb")
#: the key order of the Ultralytics 8.4.66 settings schema
SETTINGS_KEYS: Tuple[str, ...] = ("settings_version", "datasets_dir", "weights_dir", "runs_dir", "uuid", "sync",
                                  "api_key", "openai_api_key") + INTEGRATIONS + ("vscode_msg", "openvino_msg")
REMOVED_ENV = ("ULTRALYTICS_API_KEY",)

# s7.3 inference settings
PREDICT_CONF = rule_v3.DET_CONF
PREDICT_IOU = rule_v3.DET_NMS_IOU
PREDICT_MAX_DET = rule_v3.DET_MAX_DET
PREDICT_BATCH = rule_v3.DET_BATCH
PREDICT_HALF = False  # FP32
PREDICT_SETTINGS: Mapping[str, object] = MappingProxyType({
    "conf": PREDICT_CONF, "iou": PREDICT_IOU, "max_det": PREDICT_MAX_DET, "half": PREDICT_HALF,
    "batch": PREDICT_BATCH})
DEFAULT_DEVICE = "mps"
PREDICT_RUN_NAME = "predict"  # run name under the runs folder (nothing is saved: save=False)

# B9 run conditions
LOAD_TARGET = rule_v3.TIMING_MAX_LOADAVG  # s8.9: 1-minute load average below 2.0 (logged)
PMSET = "/usr/bin/pmset"
SYSCTL = "/usr/sbin/sysctl"
READER_TIMEOUT_S = 10
#: the shared MPS lock, read at call time; tests/conftest.py points it to a temporary path for every test
DEFAULT_MPS_LOCK: str = rule.MPS_LOCK


# ------------------------------------------------------------------ exceptions


class OfflineRefused(xrun.RunRefused):
    """The Ultralytics environment is not offline (or its settings are not the project-local ones)."""


class WeightsMismatch(xrun.RunRefused):
    """The weights file differs from its recorded SHA-256 (checked before loading and again after)."""


class ConditionsRefused(xrun.RunRefused):
    """B9: not on mains power, Low Power Mode on, or either unknown."""


class LockUnavailable(xrun.RunRefused):
    """The MPS lock is held by another job (wait=False or the wait timed out) or its folder is missing."""


class NetworkBlocked(OSError):
    """A network call inside ``network_guard`` (an OSError, so libraries take their offline path)."""


# ------------------------------------------------------------------ offline environment


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _config_folder(arg=None) -> Path:
    return xrun.guard_path(xrun.ultralytics_config_root(arg), "Ultralytics config folder")


def _runs_folder(arg=None) -> Path:
    return xrun.guard_path(xrun.ultralytics_runs_root(arg), "Ultralytics runs folder")


def config_root(arg=None) -> Path:
    """The project-local Ultralytics config folder (YOLO_CONFIG_DIR): ``xrun.ultralytics_config_root``, guarded."""
    return _config_folder(arg)


def runs_root(arg=None) -> Path:
    """The folder of every Ultralytics run (the training ``project``): ``xrun.ultralytics_runs_root``, guarded."""
    return _runs_folder(arg)


def settings_payload(cfg, runs) -> Dict[str, object]:
    """The Ultralytics settings written by ``offline_env`` (key order of ``SETTINGS_KEYS``)."""
    cfg, runs = Path(cfg), Path(runs)
    out: Dict[str, object] = {"settings_version": SETTINGS_VERSION, "datasets_dir": str(cfg / "datasets"),
                              "weights_dir": str(cfg / "weights"), "runs_dir": str(runs), "uuid": "offline",
                              "sync": False, "api_key": "", "openai_api_key": ""}
    out.update({k: False for k in INTEGRATIONS})
    out.update({"vscode_msg": False, "openvino_msg": False})
    assert tuple(out) == SETTINGS_KEYS
    return out


def _replace_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same folder (fsync, os.replace)."""
    p = xrun.guard_path(path, "Ultralytics settings file")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    with open(tmp, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def offline_env(config_root=None, *, runs_root=None, environ=None) -> dict:
    """Set the offline environment of Ultralytics in ``environ`` (default os.environ) and write its settings
    file under ``config_root`` (default ``xrun.ultralytics_config_root()``) with the runs folder ``runs_root``
    (default ``xrun.ultralytics_runs_root()``); returns the loggable facts (no path). Call it before Ultralytics
    is first imported; if it is already imported, its state is checked (``check_offline``) and a difference is
    refused. Both folders are guarded (``xrun.guard_path``) before any file-system call."""
    env = os.environ if environ is None else environ
    cfg = _config_folder(config_root)
    runs = _runs_folder(runs_root)
    xrun.guard_path(cfg / SETTINGS_SUBDIR / SETTINGS_NAME, "Ultralytics settings file")
    payload = settings_payload(cfg, runs)
    text = json.dumps(payload, indent=2) + "\n"
    target = cfg / SETTINGS_SUBDIR / SETTINGS_NAME
    current = None
    if target.is_file():
        try:
            current = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = None
    if current != payload:
        _replace_text(target, text)
    (cfg / MPL_SUBDIR).mkdir(parents=True, exist_ok=True)
    removed = False
    for k in REMOVED_ENV:
        if k in env:
            del env[k]
            removed = True
    env["YOLO_OFFLINE"] = "true"
    env["YOLO_AUTOINSTALL"] = "false"
    env["YOLO_CONFIG_DIR"] = str(cfg)
    env["MPLCONFIGDIR"] = str(cfg / MPL_SUBDIR)
    if environ is None and "ultralytics.utils" in sys.modules:
        check_offline(cfg, runs_root=runs)
    return {"yolo_offline": "true", "yolo_autoinstall": "false", "settings_version": SETTINGS_VERSION,
            "sync": False, "integrations": False, "api_key_removed": removed,
            "ultralytics_imported": "ultralytics" in sys.modules}


def _same_path(a, b) -> bool:
    na = os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(a))))
    nb = os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(b))))
    return na.casefold() == nb.casefold()


def check_offline(config_root=None, *, environ=None, utils=None, runs_root=None) -> dict:
    """{"offline": True, "ultralytics_imported"} if the environment holds the offline switches of
    ``offline_env`` for ``config_root`` and, once Ultralytics is imported (``utils``: default its module
    ultralytics.utils if imported), its module state is offline: ONLINE and AUTOINSTALL False, its config folder
    the project-local one, sync and every integration off, no key, and (if ``runs_root`` is given) its runs
    folder that one. Otherwise OfflineRefused naming the problems (no path)."""
    env = os.environ if environ is None else environ
    cfg = Path(xrun.ultralytics_config_root(config_root))
    problems: List[str] = []
    if str(env.get("YOLO_OFFLINE", "")).lower() != "true":
        problems.append('YOLO_OFFLINE is not "true"')
    if str(env.get("YOLO_AUTOINSTALL", "")).lower() != "false":
        problems.append('YOLO_AUTOINSTALL is not "false"')
    if not env.get("YOLO_CONFIG_DIR") or not _same_path(env["YOLO_CONFIG_DIR"], cfg):
        problems.append("YOLO_CONFIG_DIR is not the project-local config folder")
    if not env.get("MPLCONFIGDIR") or not _same_path(env["MPLCONFIGDIR"], cfg / MPL_SUBDIR):
        problems.append("MPLCONFIGDIR is not inside the project-local config folder")
    for k in REMOVED_ENV:
        if k in env:
            problems.append(f"{k} is set")
    u = utils if utils is not None else sys.modules.get("ultralytics.utils")
    if u is not None:
        if getattr(u, "ONLINE", None) is not False:
            problems.append("Ultralytics ONLINE is not False")
        if getattr(u, "AUTOINSTALL", None) is not False:
            problems.append("Ultralytics AUTOINSTALL is not False")
        ucfg = getattr(u, "USER_CONFIG_DIR", None)
        if ucfg is None or not _same_path(ucfg, cfg / SETTINGS_SUBDIR):
            problems.append("the Ultralytics config folder is not the project-local one")
        s = getattr(u, "SETTINGS", None) or {}
        if s.get("sync") is not False:
            problems.append("Ultralytics settings sync is not off")
        on = [k for k in INTEGRATIONS if s.get(k) is not False]
        if on:
            problems.append("Ultralytics integrations not off: " + ", ".join(on))
        if s.get("api_key") or s.get("openai_api_key"):
            problems.append("an Ultralytics key is set")
        if runs_root is not None and not _same_path(s.get("runs_dir", ""), runs_root):
            problems.append("the Ultralytics runs folder is not the project-local one")
    if problems:
        raise OfflineRefused("Ultralytics is not offline: " + "; ".join(problems))
    return {"offline": True, "ultralytics_imported": u is not None}


def import_ultralytics(config_root=None):
    """``ultralytics.utils`` after ``check_offline`` (environment first), the import inside ``network_guard``,
    the version check against rule section 15 and ``check_offline`` of the imported state."""
    check_offline(config_root)
    with network_guard():
        import ultralytics
        import ultralytics.utils as uu
    if getattr(ultralytics, "__version__", None) != ULTRALYTICS_VERSION:
        raise xrun.PinMismatch(f"ultralytics {getattr(ultralytics, '__version__', None)} differs from the pin "
                               f"{ULTRALYTICS_VERSION}")
    check_offline(config_root)
    return uu


# ------------------------------------------------------------------ fail-closed network guard

_GUARD_LOCK = threading.Lock()
_ACTIVE: List["NetworkGuard"] = []
_HOOK_INSTALLED = False
_LOOKUP_EVENTS = frozenset({"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                            "socket.getnameinfo"})
_ADDRESS_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind"})
_PROCESS_EVENTS = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn"})
#: programs that reach the network (downloaders, version control, package installers, remote shells)
NETWORK_PROGRAMS = frozenset({"curl", "wget", "git", "pip", "pip3", "uv", "conda", "mamba", "ssh", "scp", "sftp",
                              "rsync", "nc", "ncat", "ftp", "telnet", "aria2c", "gsutil", "huggingface-cli"})


@dataclass(eq=False)  # identity, not the attempts, tells nested guards apart
class NetworkGuard:
    """The attempts recorded while the guard was active (event names only)."""

    attempts: List[str] = field(default_factory=list)
    allow_loopback: bool = False
    rail: bool = False


#: shells whose command string (-c, also in combined flags such as -lc) is split and checked word by word
SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish"})
#: env-style prefixes: after one of them every later word may be the program, so every word is checked
PREFIX_PROGRAMS = frozenset({"env", "nohup", "nice", "timeout", "command", "exec", "xargs", "sudo", "caffeinate",
                             "time", "stdbuf"})
_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_MAX_SHELL_DEPTH = 4


def _shell_words(cmd: str) -> Optional[List[str]]:
    """The words of a shell command string (shlex, with ; | & ( ) as separate words), or None if it does not
    parse (the guard then refuses: fail closed)."""
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        return list(lex)
    except ValueError:
        return None


def _runs_network(words: Sequence[str], depth: int = 0, anywhere: bool = False) -> bool:
    """True if a program word list (executable and argv) may start a network program: one of the first two
    words, a Python "-m X" of one, after an env-style prefix or a leading VAR=value any word, and in the command
    string of a shell (-c) any word (a command string may hold several commands, so there every word counts and
    every shell in it is followed, recursively; nested shells beyond four levels are refused)."""
    if depth > _MAX_SHELL_DEPTH:
        return True
    words = [w for w in words if isinstance(w, str)]
    names = [os.path.basename(w) for w in words]
    if any(words[i] == "-m" and words[i + 1] in NETWORK_PROGRAMS for i in range(len(words) - 1)):
        return True
    anywhere = anywhere or any(n in PREFIX_PROGRAMS for n in names[:2]) or bool(words and _ASSIGN_RE.match(words[0]))
    heads = range(len(names)) if anywhere else range(min(2, len(names)))
    if any(names[i] in NETWORK_PROGRAMS for i in heads):
        return True
    for i in heads:
        if names[i] not in SHELLS:
            continue
        for j in range(i + 1, len(words)):
            w = words[j]
            if w.startswith("-") and not w.startswith("--") and "c" in w[1:]:
                sub: List[str] = []
                for rest in words[j + 1:]:
                    got = _shell_words(rest)
                    if got is None:
                        return True
                    sub += got
                if _runs_network(sub, depth + 1, anywhere=True):
                    return True
                break
    return False


def _program_tokens(event: str, args) -> List[str]:
    if event == "os.system":
        cmd = os.fsdecode(args[0]) if args and isinstance(args[0], (str, bytes)) else ""
        return ["sh", "-c", cmd]  # os.system runs its string through the shell
    if event == "subprocess.Popen":
        executable, argv = (args + (None, None))[:2]
        toks = [os.fsdecode(executable)] if isinstance(executable, (str, bytes, os.PathLike)) else []
        if isinstance(argv, (str, bytes)):
            toks += ["sh", "-c", os.fsdecode(argv)]  # a command string (shell=True before the shell is added)
        elif isinstance(argv, (list, tuple)):
            toks += [os.fsdecode(a) for a in argv if isinstance(a, (str, bytes, os.PathLike))]
        return toks
    path, argv = (tuple(args) + (None, None))[:2]
    toks = [os.fsdecode(path)] if isinstance(path, (str, bytes, os.PathLike)) else []
    if isinstance(argv, (list, tuple)):
        toks += [os.fsdecode(a) for a in argv if isinstance(a, (str, bytes, os.PathLike))]
    return toks


def _blocked(event: str, args) -> bool:
    """True if the audited ``event`` is a network call the guard refuses."""
    if event in _LOOKUP_EVENTS:
        return True
    if event in _ADDRESS_EVENTS:
        sock = args[0] if args else None
        return getattr(sock, "family", None) != socket.AF_UNIX
    if event in _PROCESS_EVENTS:
        toks = _program_tokens(event, tuple(args))
        if len(toks) >= 2 and toks[0] == toks[1]:
            toks = toks[1:]  # subprocess passes the executable and argv[0]
        return _runs_network(toks)
    return False


_LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_loopback_host(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str) or not host:
        return False
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _loopback_only(event: str, args) -> bool:
    """True if the audited socket ``event`` stays on this machine's loopback interface (a lookup of a loopback
    name or address, or a connect, send or bind to a loopback address). Process events never are."""
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        return bool(args) and _is_loopback_host(args[0])
    if event == "socket.getnameinfo":
        return bool(args) and isinstance(args[0], tuple) and bool(args[0]) and _is_loopback_host(args[0][0])
    if event in _ADDRESS_EVENTS:
        addr = args[1] if len(args) > 1 else None
        return isinstance(addr, tuple) and bool(addr) and _is_loopback_host(addr[0])
    return False


def _audit(event: str, args) -> None:
    if not _ACTIVE:
        return
    if not (event.startswith("socket.") or event in _PROCESS_EVENTS):
        return
    if _blocked(event, args):
        active = list(_ACTIVE)
        if all(g.allow_loopback for g in active) and _loopback_only(event, args):
            return  # every active guard admits the loopback interface (the test rail only)
        for g in active:
            g.attempts.append(event)
        raise NetworkBlocked(f"network access is blocked by xnet.network_guard ({event})")


def guard_active() -> bool:
    """True while a guard of the tools is active (the session rail of the tests does not count)."""
    return any(not g.rail for g in _ACTIVE)


@contextmanager
def network_guard(*, allow_loopback: bool = False, rail: bool = False) -> Iterator[NetworkGuard]:
    """While active (process-wide, every thread), every network call raises NetworkBlocked and is recorded in
    the yielded guard's ``attempts`` (nested guards record in each). The tools always use the default.
    ``allow_loopback`` admits lookups of and connections to the loopback interface, but only while every
    active guard admits it (so a guard of the tools inside it still refuses them); ``rail`` marks the session
    guard of the tests (tests/conftest.py), which ``guard_active`` does not count."""
    global _HOOK_INSTALLED
    g = NetworkGuard(allow_loopback=bool(allow_loopback), rail=bool(rail))
    with _GUARD_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit)  # permanent by design; a no-op while no guard is active
            _HOOK_INSTALLED = True
        _ACTIVE.append(g)
    try:
        yield g
    finally:
        with _GUARD_LOCK:
            _ACTIVE.remove(g)


# ------------------------------------------------------------------ pins (rule section 15)


def check_pins(*, version_of: Optional[Callable[[str], str]] = None) -> dict:
    """``xrun.check_pins``: every pin of rule section 15 installed at its version, else PinMismatch."""
    return xrun.check_pins(version_of=version_of)


# ------------------------------------------------------------------ run conditions (B9) and swap


def _read(cmd: Sequence[str], run) -> Optional[str]:
    runner = run if run is not None else subprocess.run
    try:
        r = runner(list(cmd), capture_output=True, text=True, timeout=READER_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if getattr(r, "returncode", 1) != 0:
        return None
    return str(getattr(r, "stdout", "") or "")


_SOURCE_RE = re.compile(r"Now drawing from '([^']+)'")
_LPM_RE = re.compile(r"^\s*lowpowermode\s+(\d+)\s*$", re.MULTILINE)
_POWERMODE_RE = re.compile(r"^\s*powermode\s+(\d+)\s*$", re.MULTILINE)


def read_power(*, run=None) -> dict:
    """{"on_mains", "power_source", "low_power_mode"} from ``pmset -g batt`` and ``pmset -g`` (None where the
    output does not say). Low Power Mode: "lowpowermode 1", or "powermode 1" (0 automatic, 1 low, 2 high)."""
    batt = _read([PMSET, "-g", "batt"], run)
    m = _SOURCE_RE.search(batt or "")
    source = m.group(1) if m else None
    on_mains = None if source is None else (source == "AC Power")
    general = _read([PMSET, "-g"], run) or ""
    low = None
    m1 = _LPM_RE.search(general)
    m2 = _POWERMODE_RE.search(general)
    if m1:
        low = m1.group(1) != "0"
    elif m2:
        low = m2.group(1) == "1"
    return {"on_mains": on_mains, "power_source": source, "low_power_mode": low}


def run_conditions(*, run=None, loadavg: Optional[Callable[[], Tuple[float, float, float]]] = None) -> dict:
    """B9: power source, Low Power Mode and the 1-minute load average with the target of section 8.9.
    "conditions_met" needs mains power and Low Power Mode off (an unknown reading does not meet them); the load
    is logged, not required."""
    p = read_power(run=run)
    load1 = float((loadavg if loadavg is not None else os.getloadavg)()[0])
    return {"on_mains": p["on_mains"], "power_source": p["power_source"], "low_power_mode": p["low_power_mode"],
            "load_1min": round(load1, 2), "load_target": LOAD_TARGET, "load_below_target": load1 < LOAD_TARGET,
            "conditions_met": p["on_mains"] is True and p["low_power_mode"] is False}


_SWAP_RE = re.compile(r"(total|used|free)\s*=\s*([0-9.]+)([KMG])")
_UNIT_MIB = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0}


def swap_usage(*, run=None) -> dict:
    """{"swap_total_mib", "swap_used_mib", "swap_free_mib"} from ``sysctl vm.swapusage`` (None if unreadable)."""
    out = _read([SYSCTL, "vm.swapusage"], run) or ""
    found = {k: round(float(v) * _UNIT_MIB[u], 2) for k, v, u in _SWAP_RE.findall(out)}
    return {f"swap_{k}_mib": found.get(k) for k in ("total", "used", "free")}


# ------------------------------------------------------------------ MPS lock wrapper (B9, B14)


def _is_shared_lock(path) -> bool:
    return _same_path(path, rule.MPS_LOCK)


def mps_lock_path(arg=None) -> Path:
    """The lock folder (default ``DEFAULT_MPS_LOCK``, read at call time). While a test runs, the shared lock of
    rule.MPS_LOCK is refused by string comparison before any file-system call."""
    p = Path(os.fspath(arg)) if arg is not None else Path(DEFAULT_MPS_LOCK)
    if xrun.is_testing() and _is_shared_lock(p):
        raise xrun.RunRefused("the shared MPS lock is never used while tests run (pass a temporary lock path)")
    return xrun.guard_path(p, "MPS lock")


@dataclass
class MPSSession:
    """One holding of the MPS lock. Times are UTC strings; ``waited_s`` is the wait for the lock and ``held_s``
    (set at release) the holding time, both from a monotonic clock."""

    step: str
    requested_utc: str
    acquired_utc: str
    waited_s: float
    conditions: dict
    conditions_before_wait: dict
    released_utc: Optional[str] = None
    held_s: Optional[float] = None
    _t_acquired: float = 0.0
    _clock: Callable[[], float] = time.monotonic

    def elapsed_s(self) -> float:
        """Seconds since the lock was acquired."""
        return self._clock() - self._t_acquired

    def fields(self) -> dict:
        return {"step": self.step, "lock": "held_by_this_run", "requested_utc": self.requested_utc,
                "acquired_utc": self.acquired_utc, "waited_s": round(self.waited_s, 3)}


def _identity(p: Path) -> Optional[tuple]:
    """Device, inode and (where the system has it) birth time of the lock folder, or None if it is gone. The
    birth time tells a new folder that reuses the inode number of a removed one apart."""
    try:
        st = os.lstat(p)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, getattr(st, "st_birthtime", None))


class _KeepLockOs:
    """Stands in for the os module of mpslock (version 2.0 code, not edited) while a lock folder that is no longer
    the one this run created is released: every name is os's own except rmdir, which leaves the folder in place
    and reports it as gone (the case mpslock already tolerates). So the folder of another job is never removed,
    not even when the generator of mpslock.mps_lock is closed later."""

    def __getattr__(self, name: str):
        return getattr(os, name)

    @staticmethod
    def rmdir(path, *args, **kwargs):
        raise FileNotFoundError(2, "left in place: not the lock folder this run created")


_KEEP_LOCK_OS = _KeepLockOs()
_MPSLOCK_OS_SWAP = threading.Lock()


def _release_keeping(cm, exc_info: Tuple) -> None:
    """Finish ``cm`` (an mpslock.mps_lock context) without removing the lock folder."""
    with _MPSLOCK_OS_SWAP:
        real = mpslock.os
        mpslock.os = _KEEP_LOCK_OS
        try:
            cm.__exit__(*exc_info)
        finally:
            mpslock.os = real


@contextmanager
def mps_session(lock_path=None, *, step: str, wait: bool = True, poll_s: float = 30.0,
                timeout_s: Optional[float] = None, run=None,
                loadavg: Optional[Callable[[], Tuple[float, float, float]]] = None,
                record: Optional[Callable[[dict], None]] = None, log: Optional[Callable[[str], None]] = None,
                clock: Callable[[], float] = time.monotonic) -> Iterator[MPSSession]:
    """Hold the MPS lock (``mpslock.mps_lock``) for the block, under the run conditions of B9.

    The conditions are read before the wait (ConditionsRefused if not met, the lock untouched) and again once
    the lock is held (if not met: a refused_after_wait record, our lock released by mpslock.mps_lock,
    ConditionsRefused). A lock held by another job is waited on (``wait``, polling every ``poll_s`` seconds,
    up to ``timeout_s``) or refused (LockUnavailable); it is never removed. A missing lock folder is refused too
    (nothing is created). Records (kind mps_lock, through ``record``): "acquire" with the request, acquire and
    wait times and both condition readings; "release" with the release time, the holding time and whether the
    lock folder was still the one this run created. Messages (``log``, default stderr) carry no path.

    Our lock is removed at the end only if the folder at the lock path is still the one this run created (same
    device, inode and birth time). Otherwise (the folder was removed, or replaced by the lock of another job)
    whatever is at the path is left in place, the release record says lock_intact False and the block ends in
    xrun.RunStop (reason mps_lock_not_intact): a stop for the author, since two jobs may have used MPS at once."""
    if not isinstance(step, str) or not step:
        raise ValueError("step must be a non-empty string")
    p = mps_lock_path(lock_path)
    say = log if log is not None else (lambda s: print(s, file=sys.stderr, flush=True))
    emit = record if record is not None else (lambda r: None)
    before = run_conditions(run=run, loadavg=loadavg)
    if not before["conditions_met"]:
        raise ConditionsRefused(_conditions_text(before))
    requested = _utc()
    t0 = clock()
    quiet = [False]  # mpslock's "vanished" message is replaced by ours when the folder is left in place
    cm = mpslock.mps_lock(p, wait=wait, poll_s=poll_s, timeout_s=timeout_s,
                          log=lambda s: None if quiet[0] else say(xrun.scrub_text(s)))
    try:
        held = cm.__enter__()
    except mpslock.LockBusy:
        raise LockUnavailable("the MPS lock is held by another job (not waiting; the lock is left as it is)"
                              ) from None
    except TimeoutError:
        raise LockUnavailable(f"the MPS lock is still held by another job after {timeout_s} s (the lock is left "
                              f"as it is)") from None
    except FileNotFoundError:
        raise LockUnavailable("the folder of the MPS lock does not exist (not created here)") from None
    exc_info: Tuple = (None, None, None)
    ident = None
    try:
        ident = _identity(Path(held))
        acquired, t_acq = _utc(), clock()
        cond = run_conditions(run=run, loadavg=loadavg)
        session = MPSSession(step=step, requested_utc=requested, acquired_utc=acquired, waited_s=t_acq - t0,
                             conditions=cond, conditions_before_wait=before, _t_acquired=t_acq, _clock=clock)
        if not cond["conditions_met"]:
            emit(xrun.make_record("mps_lock", event="refused_after_wait", **session.fields(), conditions=cond,
                                  refused_utc=_utc()))
            raise ConditionsRefused(_conditions_text(cond))
        emit(xrun.make_record("mps_lock", event="acquire", **session.fields(), conditions=cond,
                              conditions_before_wait=before))
        try:
            yield session
        finally:
            session.held_s = round(clock() - t_acq, 3)
            session.released_utc = _utc()
            intact = _identity(Path(held)) == ident and ident is not None
            emit(xrun.make_record("mps_lock", event="release", **session.fields(), released_utc=session.released_utc,
                                  held_s=session.held_s, lock_intact=intact))
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        intact = ident is not None and _identity(Path(held)) == ident
        if intact:
            cm.__exit__(*exc_info)
        else:
            quiet[0] = True
            _release_keeping(cm, exc_info)
            say("the MPS lock folder is no longer the one this run created: it is left in place (stop for the "
                "author)")
            if exc_info[0] is None or issubclass(exc_info[0], Exception):
                raise xrun.RunStop("the MPS lock folder changed while this run held it (removed or replaced by "
                                   "another job); it was left in place", record_fields={
                                       "reason": "mps_lock_not_intact", "lock_step": step}) from exc_info[1]


def _conditions_text(c: Mapping[str, object]) -> str:
    return (f"run conditions of B9 not met: mains power {c.get('on_mains')}, Low Power Mode "
            f"{c.get('low_power_mode')} (mains power and Low Power Mode off are required; an unknown reading counts "
            f"as not met)")


# ------------------------------------------------------------------ XDetector (s7.3)

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Detections:
    """Detections of one window: float32 boxes (n, 4) as (x0, y0, x1, y1) in window pixels (x = column) and
    float32 confidences (n,), in the order Ultralytics returns them (descending confidence)."""

    boxes: np.ndarray
    conf: np.ndarray


def window_inputs(vv: np.ndarray, vh: Optional[np.ndarray], origins: Sequence[Tuple[int, int]],
                  size: int) -> List[np.ndarray]:
    """The network inputs of the windows at ``origins`` ((y0, x0) each), only through
    ``xdetect.network_window`` (s7.1, s7.2; vh None under contingent C1)."""
    return [xdetect.network_window(vv, vh, int(y0), int(x0), int(size)) for y0, x0 in origins]


def _load_model(path: Path):
    """The Ultralytics model of a local checkpoint (never a name it could fetch)."""
    import_ultralytics()
    with network_guard():
        from ultralytics import YOLO
        return YOLO(str(path), task="detect")


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


class XDetector:
    """Section 7.3 inference with a trained YOLO11s checkpoint (see the module text).

    ``weights``: a local checkpoint; ``sha256``: its recorded SHA-256 (lowercase hex), checked before loading
    (WeightsMismatch, nothing loaded) and after. ``input_size``: the window size (800 for the training cores and
    row 1, 896 for rows 2 to 10); imgsz equals it and it must be a multiple of the model stride, so Ultralytics
    neither resizes nor pads. ``device``: "mps" unless another is passed (tests pass "cpu"). ``runs_root``: the
    run folder Ultralytics is given (nothing is written there: save=False). The pin check of rule section 15 runs
    first unless ``pins=False``."""

    def __init__(self, weights, *, sha256: str, input_size: int, device: str = DEFAULT_DEVICE, runs_root=None,
                 pins: bool = True) -> None:
        if not isinstance(sha256, str) or not _SHA_RE.match(sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
        if isinstance(input_size, bool) or not isinstance(input_size, int):
            raise TypeError("input_size must be an int")
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        if not isinstance(device, str) or not device:
            raise TypeError("device must be a non-empty string")
        self.weights = xrun.guard_path(weights, "detector weights")
        self.sha256, self.input_size, self.device = sha256, int(input_size), device
        self.runs_root = _runs_folder(runs_root)
        if pins:
            check_pins()
        if not self.weights.is_file():
            raise xrun.RunRefused(f"detector weights {self.weights.name} do not exist")
        got = xrun.sha256_file(self.weights)
        if got != sha256:
            raise WeightsMismatch(f"detector weights {self.weights.name}: SHA-256 {got} differs from the recorded "
                                  f"{sha256}; nothing loaded")
        self.model = _load_model(self.weights)
        if xrun.sha256_file(self.weights) != sha256:
            raise WeightsMismatch(f"detector weights {self.weights.name} changed while they were loaded")
        if getattr(self.model, "task", "detect") != "detect":
            raise xrun.RunRefused("the checkpoint is not a detection model")
        strides = [float(s) for s in _to_numpy(self.model.model.stride).reshape(-1)]
        self.stride = int(max(strides))
        if self.input_size % self.stride:
            raise xrun.RunRefused(f"input size {self.input_size} is not a multiple of the model stride {self.stride}: "
                                  f"Ultralytics would pad the window (s7.3: no resizing)")

    def architecture(self) -> dict:
        """The configuration the loaded model was built from (Ultralytics keeps it in model.yaml): the base name of
        its yaml_file and its scale letter (s7.1: "yolo11s.yaml" and "s"); None where the model has none."""
        y = getattr(getattr(self.model, "model", None), "yaml", None)
        y = y if isinstance(y, Mapping) else {}
        yf = y.get("yaml_file")
        sc = y.get("scale")
        return {"yaml_file": Path(str(yf)).name if isinstance(yf, (str, os.PathLike)) and str(yf) else None,
                "scale": sc if isinstance(sc, str) and sc else None}

    def info(self) -> dict:
        """Loggable facts (no path)."""
        names = getattr(self.model, "names", None) or {}
        return {"weights_file": self.weights.name, "weights_sha256": self.sha256, "input_size": self.input_size,
                "device": self.device, "settings": dict(PREDICT_SETTINGS), "stride": self.stride,
                "n_classes": len(names), "architecture": self.architecture()}

    def _check(self, img) -> np.ndarray:
        a = np.asarray(img)
        n = len(rule_v3.NET_CHANNELS)
        if a.dtype != np.uint8 or a.shape != (self.input_size, self.input_size, n):
            raise ValueError(f"a network input is a uint8 ({self.input_size}, {self.input_size}, {n}) array from "
                             f"xdetect.network_window; got {a.dtype} {a.shape}")
        return np.ascontiguousarray(a)

    def predict(self, images: Sequence[np.ndarray]) -> List[Detections]:
        """Detections of each network input (arrays as ``xdetect.network_window`` returns them), in batches of
        16 with the section 7.3 settings."""
        arrays = [self._check(a) for a in images]
        out: List[Detections] = []
        for i in range(0, len(arrays), PREDICT_BATCH):
            chunk = arrays[i:i + PREDICT_BATCH]
            with network_guard():
                results = self.model.predict(chunk, imgsz=self.input_size, conf=PREDICT_CONF, iou=PREDICT_IOU,
                                             max_det=PREDICT_MAX_DET, half=PREDICT_HALF, batch=PREDICT_BATCH,
                                             device=self.device, verbose=False, save=False, stream=False,
                                             project=str(self.runs_root), name=PREDICT_RUN_NAME, exist_ok=True)
            if len(results) != len(chunk):
                raise RuntimeError(f"Ultralytics returned {len(results)} results for {len(chunk)} inputs")
            for r in results:
                if tuple(getattr(r, "orig_shape", ())) != (self.input_size, self.input_size):
                    raise RuntimeError("a result does not have the shape of its input window")
                boxes = _to_numpy(r.boxes.xyxy)
                conf = _to_numpy(r.boxes.conf)
                if boxes.dtype != np.float32 or conf.dtype != np.float32:
                    raise RuntimeError(f"detector outputs are {boxes.dtype} and {conf.dtype}, not float32: the "
                                       f"detector did not run in FP32")
                boxes = boxes.reshape(-1, 4)
                conf = conf.reshape(-1)
                if len(conf) != len(boxes) or len(conf) > PREDICT_MAX_DET:
                    raise RuntimeError("inconsistent detector output")
                out.append(Detections(boxes=boxes.copy(), conf=conf.copy()))
        return out

    def detect_windows(self, vv: np.ndarray, vh: Optional[np.ndarray],
                       origins: Sequence[Tuple[int, int]]) -> List[Detections]:
        """``predict`` on ``window_inputs(vv, vh, origins, input_size)``."""
        return self.predict(window_inputs(vv, vh, origins, self.input_size))


# ================================================================== S-CLS (code round R2b, P1-05, library part)
#
# Rule section 4 S-CLS, 7.1 input mapping, 14 (C11) and 15 (seeds), with the author answers B1 to B6, B14 and B17
# of 8 Dec 2026 and A11 (disk); INTERFACES section 18. torch, torchvision and scikit-learn are imported inside
# network_guard when first needed; no model name is ever passed to a builder (weights=None always) and torch.hub
# is never asked for its folder or for a download: every checkpoint is a local file whose 8-hex name prefix must
# equal the start of its SHA-256.

SCLS_ARCHS: Tuple[str, ...] = ("googlenet", "resnet50")  # s4 primary, C11 fallback
SCLS_TAGS: Tuple[str, ...] = ("800", "400", "half")  # the three models of s4 (half: D1 training, D2 scores)
SCLS_SIZES: Tuple[int, ...] = tuple(rule_v3.CLS_SIZES)  # (800, 400)
SCLS_SEED = rule_v3.SEED_DRAW  # s15 Seeds: 0 for the split, the sampler, the augmentation and training
CORE_PX = rule_v3.CELL_PX  # 800: S-CLS reads the uint8 core of xdetect.network_window at margin 0
CORE_SHAPE: Tuple[int, int, int] = (CORE_PX, CORE_PX, len(rule_v3.NET_CHANNELS))
CORE_BYTES = CORE_PX * CORE_PX * len(rule_v3.NET_CHANNELS)
CORE_ZLIB_LEVEL = 1  # B6: lossless compression of the in-memory cores (zlib, level 1)
CORE_MEMORY_LIMIT_BYTES = 28 * xrun.GiB  # B6: compressed cores plus the training peak above 28 GiB -> file
CORE_FILE_NAME = "x_scls_cores.u8"  # the temporary uint8 core file under xrun.scls_tmp_root
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)  # s4: ImageNet normalisation
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
DIHEDRAL: Tuple[str, ...] = ("identity", "rot90", "rot180", "rot270",
                             "flip", "flip_rot90", "flip_rot180", "flip_rot270")  # B3, index t
SELECTION = "maximum validation ROC AUC (sklearn roc_auc_score), ties to the earliest epoch"  # B4
WEIGHTS_FORMAT = "x_scls weights 1"
CHECKPOINT_FORMAT = "x_scls checkpoint 1"
AUC_LOG_FORMAT = "x_scls auc log 1"
SCLS_DISK_ALARM_BYTES = xrun.START_GUARD_BYTES  # A11: per-epoch alarm below 63 GiB free (logged, not a pause)
_PTH_RE = re.compile(r"^([a-z][a-z0-9_]*)-([0-9a-f]{8})\.pth$")
_AUX_PREFIXES = ("aux1.", "aux2.")


def checkpoint_prefix(name: str) -> str:
    """The 8-hex SHA-256 prefix of a released checkpoint name ``<stem>-<8 lowercase hex>.pth`` (B17)."""
    m = _PTH_RE.match(name) if isinstance(name, str) else None
    if not m:
        raise ValueError(f"checkpoint name {name!r} does not follow <stem>-<8 lowercase hex>.pth")
    return m.group(2)


def checkpoint_name(tag: str) -> str:
    """File name of the per-epoch resume checkpoint of one model (B14), under xrun.scls_tmp_root."""
    if tag not in SCLS_TAGS:
        raise ValueError(f"unknown S-CLS tag {tag!r}")
    return f"x_scls_{tag}_last.pt"


def core_file_path(root=None) -> Path:
    """The temporary core file of B6 (``xrun.scls_tmp_root`` / CORE_FILE_NAME), guarded."""
    return xrun.guard_path(xrun.scls_tmp_root(root) / CORE_FILE_NAME, "S-CLS core file")


def scls_checkpoint_path(tag: str, root=None) -> Path:
    """The resume checkpoint of one model (``xrun.scls_tmp_root`` / checkpoint_name(tag)), guarded."""
    return xrun.guard_path(xrun.scls_tmp_root(root) / checkpoint_name(tag), "S-CLS checkpoint")


def _torch():
    with network_guard():
        import torch
        import torchvision
    return torch, torchvision


def _device_type(device) -> str:
    return str(device).split(":", 1)[0]


def _read_payload(data: bytes):
    """torch.load of in-memory bytes with weights_only=True on the CPU (never a pickle of code)."""
    torch, _ = _torch()
    with network_guard():
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _state_of(obj) -> Dict[str, object]:
    torch, _ = _torch()
    if not isinstance(obj, Mapping) or not obj:
        raise ValueError("the file does not hold a state dict")
    if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in obj.items()):
        raise ValueError("the state dict holds a key that is not a string or a value that is not a tensor")
    return dict(obj)


def _skeleton(arch: str, *, classes: int):
    """The architecture on the meta device (no initialisation, no random numbers drawn): GoogLeNet with
    aux_logits=False and transform_input=False, or ResNet-50; ``classes`` outputs."""
    torch, tv = _torch()
    with network_guard(), torch.device("meta"):
        if arch == "googlenet":
            return tv.models.GoogLeNet(num_classes=classes, aux_logits=False, transform_input=False,
                                       init_weights=False)
        if arch == "resnet50":
            return tv.models.resnet50(weights=None, num_classes=classes)
    raise ValueError(f"unknown S-CLS architecture {arch!r}")


def _check_materialised(model) -> None:
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"tensor {name} was not loaded")


def _seeded_head(in_features: int, seed: int):
    """Linear(in_features, 1) initialised as torch initialises Linear (kaiming_uniform_ with a = sqrt(5), bias
    uniform in +-1/sqrt(fan_in)) from its own CPU generator seeded ``seed`` (the global generators are not used)."""
    torch, _ = _torch()
    nn = torch.nn
    head = nn.Linear(int(in_features), 1, device="meta").to_empty(device="cpu")
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    bound = 1.0 / math.sqrt(int(in_features))
    with torch.no_grad():
        nn.init.kaiming_uniform_(head.weight, a=math.sqrt(5), generator=g)
        nn.init.uniform_(head.bias, -bound, bound, generator=g)
    return head


def _load_released(model, arch: str, data: bytes) -> int:
    """The file steps only (B17, critique R6): torch.load of the bytes, the state-dict check, the GoogLeNet aux1
    and aux2 keys dropped, the strict load into ``model`` (the 1000-class skeleton) and the check that every
    tensor came from the file. An exception here means the file does not load; returns the dropped key count."""
    sd = _state_of(_read_payload(data))
    dropped = 0
    if arch == "googlenet":
        aux = {k for k in sd if k.startswith(_AUX_PREFIXES)}
        dropped = len(aux)
        sd = {k: v for k, v in sd.items() if k not in aux}
    model.load_state_dict(sd, strict=True, assign=True)
    _check_materialised(model)
    return dropped


def _with_head(model, seed: int):
    """The one-logit head of s4 on a loaded backbone (outside the file steps: an error here is a crash)."""
    model.fc = _seeded_head(model.fc.in_features, seed)
    return model


def _backbone_from_bytes(arch: str, data: bytes, seed: int):
    """(model, number of dropped aux keys): the released state dict loaded strictly into the s4 architecture
    (GoogLeNet: the aux1 and aux2 keys of the released file dropped first), then the one-logit head."""
    model = _skeleton(arch, classes=1000)
    dropped = _load_released(model, arch, data)
    return _with_head(model, seed), dropped


@dataclass(frozen=True)
class SclsBuild:
    """The backbone chosen by ``build_scls``: the model (one-logit head), its architecture, the file it came from
    with SHA-256, size and bytes (``data``, for the write-once copy into weights/), whether C11 applied, the
    facts of both expected files, why GoogLeNet failed (None if it loaded) and how many aux keys were dropped."""

    model: object
    arch: str
    file: str
    sha256: str
    bytes: int
    data: bytes = field(repr=False)
    c11: bool
    files: Mapping[str, dict]
    googlenet_failure: Optional[dict]
    dropped_aux_keys: int

    def facts(self) -> dict:
        """Loggable facts (no model, no bytes, no path)."""
        return {"arch": self.arch, "file": self.file, "sha256": self.sha256, "bytes": self.bytes, "c11": self.c11,
                "files": {k: dict(v) for k, v in self.files.items()}, "googlenet_failure": self.googlenet_failure,
                "dropped_aux_keys": self.dropped_aux_keys}


#: C11 scope (code round R2c, F2): the only failure reason of GoogLeNet under which C11 is in force
C11_REASON = "googlenet_absent"
#: the stop of a present GoogLeNet file that matches its name prefix but does not load (R2c, F2)
GENUINE_FAILED_STOP = "scls_genuine_backbone_failed"
#: the stop of an entry under the GoogLeNet name that is not a regular file (a folder, or a link whose target is
#: missing): not absent, so never C11 (fixer round 1 of R2c, F2)
NOT_A_FILE_STOP = "scls_googlenet_not_a_file"


def _failure(reason: str, exc: Optional[BaseException] = None) -> dict:
    out = {"reason": reason}
    if exc is not None:
        out["error"] = xrun.scrub_text(f"{type(exc).__name__}: {exc}")[:300]
    return out


def build_scls(folder, *, names: Optional[Tuple[str, str]] = None, seed: int = SCLS_SEED) -> SclsBuild:
    """Rule s4 and C11 (s14): the S-CLS backbone from the released checkpoints in ``folder``.

    ``names`` = (GoogLeNet file, ResNet-50 file), default (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT).
    B17: every present file is read once and its SHA-256 compared with the 8-hex prefix of its name, both files
    before any load; a mismatch is a stop (RunStop, reason scls_checkpoint_prefix), never C11. GoogLeNet: built
    with aux_logits=False and transform_input=False, the aux1 and aux2 keys dropped, loaded strictly. C11 scope
    (code round R2c, author decision F2 of 9 Dec 2026): C11 is in force only when the GoogLeNet file is absent from
    ``folder`` (failure reason C11_REASON, "googlenet_absent": no entry at all under its name; an entry that is
    not a regular file, a folder or a link whose target is missing, is the stop NOT_A_FILE_STOP,
    scls_googlenet_not_a_file, fixer round 1); ResNet-50 is then loaded strictly from its file.
    A GoogLeNet file that is present and matches its prefix is the genuine release: if a file step fails
    (torch.load, the state-dict check, the strict load) that is the stop GENUINE_FAILED_STOP
    (scls_genuine_backbone_failed), never C11. An error while building the architecture or the head, a
    MemoryError or a blocked network call propagates (a crash, never C11 and never a stop). Under C11 a ResNet-50
    file that is missing or does not load is the stop scls_backbones_failed. The 1000-class head becomes one
    logit (``_seeded_head``)."""
    gname, rname = names if names is not None else (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT)
    for name, stem in ((gname, "googlenet"), (rname, "resnet50")):
        checkpoint_prefix(name)
        if _PTH_RE.match(name).group(1) != stem:
            raise ValueError(f"checkpoint {name} is not a {stem} file (names = (GoogLeNet file, ResNet-50 file))")
    base = xrun.guard_path(folder, "checkpoint folder")
    files: Dict[str, dict] = {}
    blobs: Dict[str, bytes] = {}
    for name in (gname, rname):
        p = base / name
        if p.is_file():
            data = p.read_bytes()
            sha = xrun.sha256_bytes(data)
            files[name] = {"present": True, "sha256": sha, "bytes": len(data), "expected_prefix": checkpoint_prefix(name),
                           "prefix_ok": sha[:8] == checkpoint_prefix(name)}
            blobs[name] = data
        else:
            files[name] = {"present": False, "sha256": None, "bytes": None, "expected_prefix": checkpoint_prefix(name),
                           "prefix_ok": None}
    for name in (gname, rname):
        f = files[name]
        if f["present"] and not f["prefix_ok"]:
            raise xrun.RunStop(
                f"checkpoint {name}: SHA-256 starts {f['sha256'][:8]}, not {f['expected_prefix']} as its name says "
                f"(B17: a stop, not C11)",
                record_fields={"reason": "scls_checkpoint_prefix", "file": name, "sha256": f["sha256"],
                               "expected_prefix": f["expected_prefix"]})
    g_entry = base / gname
    if not files[gname]["present"] and os.path.lexists(g_entry):  # F2: only an absent GoogLeNet file is C11
        entry = "link" if os.path.islink(g_entry) else ("folder" if os.path.isdir(g_entry) else "other")
        raise xrun.RunStop(
            f"the GoogLeNet entry {gname} is in the folder but is not a regular file ({entry}): not absent, so C11 "
            f"is not in force (R2c F2, B17): stop and ask the author",
            record_fields={"reason": NOT_A_FILE_STOP, "file": gname, "arch": "googlenet", "entry": entry,
                           "files": files})

    def attempt(arch: str, name: str):
        """(model, dropped, None) or (None, 0, failure). Only the file steps of ``_load_released`` can fail (B17,
        critique R6): the skeleton is built before and the head added after, outside the except, so a code error
        there is a crash (internal error), as is a MemoryError or a blocked network call."""
        if name not in blobs:
            return None, 0, _failure("missing")
        model = _skeleton(arch, classes=1000)
        try:
            dropped = _load_released(model, arch, blobs[name])
        except (MemoryError, NetworkBlocked):
            raise
        except Exception as e:  # noqa: BLE001 - the file does not load
            return None, 0, _failure("load_failed", e)
        return _with_head(model, seed), dropped, None

    if gname in blobs:  # present with a matching prefix: the genuine release (R2c, F2)
        model, dropped, g_fail = attempt("googlenet", gname)
        if model is None:
            raise xrun.RunStop(
                f"checkpoint {gname} matches the SHA-256 prefix of its name (the genuine release) but does not load "
                f"(R2c F2, B17: a code or environment error, not C11): stop and ask the author",
                record_fields={"reason": GENUINE_FAILED_STOP, "file": gname, "sha256": files[gname]["sha256"],
                               "arch": "googlenet", "error": g_fail.get("error"), "files": files})
        return SclsBuild(model=model, arch="googlenet", file=gname, sha256=files[gname]["sha256"],
                         bytes=len(blobs[gname]), data=blobs[gname], c11=False, files=files,
                         googlenet_failure=None, dropped_aux_keys=dropped)
    g_fail = {"reason": C11_REASON}  # C11 in force: the GoogLeNet file is absent (R2c, F2)
    model, _, r_fail = attempt("resnet50", rname)
    if model is not None:
        return SclsBuild(model=model, arch="resnet50", file=rname, sha256=files[rname]["sha256"],
                         bytes=len(blobs[rname]), data=blobs[rname], c11=True, files=files,
                         googlenet_failure=g_fail, dropped_aux_keys=0)
    raise xrun.RunStop("the GoogLeNet file is absent (C11) and the ResNet-50 checkpoint is missing or does not load "
                       "(s14 C11): stop and ask the author",
                       record_fields={"reason": "scls_backbones_failed", "googlenet": g_fail, "resnet50": r_fail,
                                      "files": files})


def load_backbone(path, arch: str, *, sha256: str, seed: int = SCLS_SEED):
    """The backbone of ``build_scls`` again, from the write-once copy in weights/ (training runs): the file's
    SHA-256 must equal the recorded one (else RunStop, reason scls_backbone_changed); same loading and head."""
    if not isinstance(sha256, str) or not _SHA_RE.match(sha256):
        raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    if arch not in SCLS_ARCHS:
        raise ValueError(f"unknown S-CLS architecture {arch!r}")
    p = xrun.guard_path(path, "S-CLS backbone")
    if not p.is_file():
        raise xrun.RunRefused(f"backbone {p.name} does not exist")
    data = p.read_bytes()
    got = xrun.sha256_bytes(data)
    if got != sha256:
        raise xrun.RunStop(f"backbone {p.name}: SHA-256 {got} differs from the recorded {sha256}",
                           record_fields={"reason": "scls_backbone_changed", "file": p.name, "sha256": got,
                                          "expected_sha256": sha256})
    return _backbone_from_bytes(arch, data, seed)[0]


def new_scls_model(arch: str, *, seed: int = SCLS_SEED):
    """An untrained model of the architecture with the one-logit head (default initialisation under a forked
    CPU generator seeded ``seed``, so the global state is unchanged); for the format checks and tests."""
    torch, tv = _torch()
    if arch not in SCLS_ARCHS:
        raise ValueError(f"unknown S-CLS architecture {arch!r}")
    with network_guard(), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        if arch == "googlenet":
            m = tv.models.GoogLeNet(num_classes=1000, aux_logits=False, transform_input=False, init_weights=False)
        else:
            m = tv.models.resnet50(weights=None)
    m.fc = _seeded_head(m.fc.in_features, seed)
    return m


@dataclass(frozen=True)
class SclsWeights:
    """A trained S-CLS model loaded by ``load_scls_weights`` (eval mode): architecture, tag ("800", "400",
    "half"), input size, the meta of the weights file and its SHA-256."""

    model: object
    arch: str
    tag: str
    size: int
    meta: Mapping[str, object]
    sha256: str


def weights_bytes(state: Mapping[str, object], *, arch: str, tag: str, size: int,
                  meta: Mapping[str, object]) -> bytes:
    """The bytes of weights/x_scls_{tag}.pt: {"format", "arch", "tag", "size", "meta" (JSON text, rail 8
    checked), "state" (CPU tensors)}, saved with torch.save."""
    torch, _ = _torch()
    if tag not in SCLS_TAGS or int(size) not in SCLS_SIZES:
        raise ValueError(f"unknown S-CLS tag {tag!r} or size {size!r}")
    meta = xrun.jsonable(dict(meta))
    xrun._check_value(meta, "meta")
    payload = {"format": WEIGHTS_FORMAT, "arch": str(arch), "tag": tag, "size": int(size),
               "meta": json.dumps(meta, sort_keys=True),
               "state": {k: v.detach().to("cpu").contiguous() for k, v in _state_of(state).items()}}
    buf = io.BytesIO()
    with network_guard():
        torch.save(payload, buf)
    return buf.getvalue()


def _weights_payload(data: bytes) -> dict:
    obj = _read_payload(data)
    if not isinstance(obj, Mapping) or obj.get("format") != WEIGHTS_FORMAT:
        raise xrun.RunRefused(f"not an S-CLS weights file of format {WEIGHTS_FORMAT!r}")
    return dict(obj)


def weights_header(data: bytes) -> dict:
    """{"format", "arch", "tag", "size", "meta"} of weights-file bytes (the state is not loaded into a model)."""
    obj = _weights_payload(data)
    return {"format": obj["format"], "arch": obj["arch"], "tag": obj["tag"], "size": int(obj["size"]),
            "meta": json.loads(obj["meta"])}


def load_scls_weights(path, *, sha256: str, device: str = "cpu") -> SclsWeights:
    """C1: a trained S-CLS model from its weights file: SHA-256 equal to the recorded one (else WeightsMismatch,
    nothing loaded), loaded strictly into its architecture (RuntimeError on any missing or unexpected key)."""
    if not isinstance(sha256, str) or not _SHA_RE.match(sha256):
        raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    p = xrun.guard_path(path, "S-CLS weights")
    if not p.is_file():
        raise xrun.RunRefused(f"S-CLS weights {p.name} do not exist")
    data = p.read_bytes()
    got = xrun.sha256_bytes(data)
    if got != sha256:
        raise WeightsMismatch(f"S-CLS weights {p.name}: SHA-256 {got} differs from the recorded {sha256}; "
                              f"nothing loaded")
    obj = _weights_payload(data)
    if obj["arch"] not in SCLS_ARCHS:
        raise xrun.RunRefused(f"S-CLS weights {p.name}: unknown architecture {obj['arch']!r}")
    model = _skeleton(obj["arch"], classes=1)
    model.load_state_dict(_state_of(obj["state"]), strict=True, assign=True)
    _check_materialised(model)
    model.to(device)
    model.eval()
    return SclsWeights(model=model, arch=obj["arch"], tag=obj["tag"], size=int(obj["size"]),
                       meta=json.loads(obj["meta"]), sha256=got)


# ------------------------------------------------------------------ input (s4, s7.1, B5) and augmentation (B3)


def scls_input(cores: np.ndarray, size: int) -> np.ndarray:
    """float32 (k, 3, size, size) network input of uint8 cores (k, 800, 800, 3) (or one core (800, 800, 3)):
    x = core / 255; at 400 px cv2.resize with INTER_AREA of the float [0, 1] image (B5: never of the uint8
    image); then (x - ImageNet mean) / ImageNet std per channel."""
    a = np.asarray(cores)
    if a.ndim == 3:
        a = a[None]
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1:] != CORE_SHAPE:
        raise ValueError(f"S-CLS cores are uint8 (k, {CORE_PX}, {CORE_PX}, 3) arrays from xdetect.network_window; "
                         f"got {a.dtype} {a.shape}")
    if isinstance(size, bool) or int(size) not in SCLS_SIZES:
        raise ValueError(f"S-CLS input size must be one of {SCLS_SIZES}, got {size!r}")
    size = int(size)
    x = a.astype(np.float32) / 255.0
    if size != CORE_PX:
        import cv2
        x = np.stack([cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA) for img in x])
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)


def dihedral(core: np.ndarray, t: int) -> np.ndarray:
    """B3: transform ``t`` of the 8 of the dihedral group (DIHEDRAL[t]): a left-right flip if t >= 4, then t % 4
    quarter turns (numpy.rot90 on the first two axes); a C-contiguous copy of the same dtype and shape."""
    if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)) or not 0 <= int(t) < len(DIHEDRAL):
        raise ValueError(f"dihedral transform index must be an integer in [0, {len(DIHEDRAL)}), got {t!r}")
    a = np.asarray(core)
    if int(t) >= 4:
        a = np.flip(a, axis=1)
    return np.ascontiguousarray(np.rot90(a, int(t) % 4, axes=(0, 1)))


# ------------------------------------------------------------------ units, label (s4, critique R5) and split (B1)


@dataclass(frozen=True, eq=False)
class SclsUnits:
    """The units of D in canonical order (scenes in D order, each scene's units row-major): scene index,
    1-based cell (r, c), ships of the primary set in the cell and the S-CLS label 1{n_ships >= 1} (uint8).
    ``scenes`` are the scene IDs in D order and ``shapes`` their cell grids (R, C)."""

    scenes: Tuple[str, ...]
    shapes: Tuple[Tuple[int, int], ...]
    scene: np.ndarray
    r: np.ndarray
    c: np.ndarray
    n_ships: np.ndarray
    label: np.ndarray

    @classmethod
    def from_arrays(cls, scenes, shapes, scene, r, c, n_ships) -> "SclsUnits":
        scenes = tuple(str(s) for s in scenes)
        shapes = tuple((int(R), int(C)) for R, C in shapes)
        if len(set(scenes)) != len(scenes) or len(shapes) != len(scenes):
            raise ValueError("scene IDs must be distinct, one cell grid each")
        arrs = [np.asarray(x).astype(np.int64).reshape(-1) for x in (scene, r, c, n_ships)]
        if len({a.size for a in arrs}) != 1:
            raise ValueError("unit arrays differ in length")
        sc, rr, cc, ns = arrs
        if sc.size:
            if sc.min() < 0 or sc.max() >= len(scenes) or (np.diff(sc) < 0).any():
                raise ValueError("unit scene indices must be in D order")
            R = np.array([s[0] for s in shapes], np.int64)[sc]
            C = np.array([s[1] for s in shapes], np.int64)[sc]
            if (rr < 1).any() or (cc < 1).any() or (rr > R).any() or (cc > C).any():
                raise ValueError("unit cells must be 1-based and inside their scene's grid")
            flat = (rr - 1) * C + (cc - 1)
            same = sc[1:] == sc[:-1]
            if (same & (np.diff(flat) <= 0)).any():
                raise ValueError("the units of a scene must be row-major and distinct")
            if (ns < 0).any():
                raise ValueError("ship counts must be non-negative")
        for a in arrs:
            a.setflags(write=False)
        label = (ns >= 1).astype(np.uint8)
        label.setflags(write=False)
        return cls(scenes=scenes, shapes=shapes, scene=sc, r=rr, c=cc, n_ships=ns, label=label)

    @property
    def n(self) -> int:
        return int(self.scene.size)

    def positions(self, k: int) -> np.ndarray:
        """int64 positions of the units of scene ``k`` (contiguous, canonical order)."""
        return np.flatnonzero(self.scene == int(k)).astype(np.int64)

    @property
    def sha256(self) -> str:
        """Fingerprint of the scene IDs, grids, cells and labels (the split and the checkpoints carry it)."""
        h = hashlib.sha256(json.dumps({"scenes": list(self.scenes), "shapes": [list(s) for s in self.shapes]},
                                      sort_keys=True).encode())
        for a in (self.scene, self.r, self.c, self.n_ships):
            h.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
        return h.hexdigest()

    def facts(self) -> dict:
        per = [{"scene": s, "n_units": int((self.scene == k).sum()),
                "n_positive": int(self.label[self.scene == k].sum())} for k, s in enumerate(self.scenes)]
        return {"n_units": self.n, "n_positive": int(self.label.sum()), "per_scene": per, "sha256": self.sha256}


def scls_units(scenes: Sequence[Tuple[str, np.ndarray, object]], *, unit: int = rule_v3.CELL_PX) -> SclsUnits:
    """The S-CLS units of D from (scene ID, unit mask (R, C), SceneLabels) in D order: every unit cell in
    row-major order with n_ships = counts["ship"] of the cell (the primary set of s2: HIGH or MEDIUM, is_vessel
    True or missing, label-error rows excluded) and the label 1{n_ships >= 1} (critique R5). The counts are
    checked against the cells of the ship rows (no label-error row, none outside a unit)."""
    ids, shapes, sc, rr, cc, ns = [], [], [], [], [], []
    for k, (sid, um, lab) in enumerate(scenes):
        um = np.asarray(um, dtype=bool)
        if um.ndim != 2:
            raise ValueError("a unit mask is a 2-D (R, C) array")
        if getattr(lab, "scene_id", None) != sid:
            raise ValueError(f"labels of another scene passed for {sid}")
        ship = np.asarray(lab.counts["ship"])
        R, C = um.shape
        if ship.shape != (R, C):
            raise ValueError(f"{sid}: ship counts {ship.shape} differ from the cell grid {(R, C)}")
        m = np.asarray(lab.sets["ship"], dtype=bool)
        if (np.asarray(lab.error)[m] != 0).any():
            raise ValueError(f"{sid}: a label-error row is in the ship set")
        rows, cols = np.asarray(lab.row)[m].astype(np.int64), np.asarray(lab.col)[m].astype(np.int64)
        if rows.size and ((rows < 0) | (cols < 0) | (rows >= R * unit) | (cols >= C * unit)).any():
            raise ValueError(f"{sid}: a ship row lies outside the cell grid")
        cells = np.bincount((rows // unit) * C + cols // unit, minlength=R * C).reshape(R, C)
        if not np.array_equal(cells, ship):
            raise ValueError(f"{sid}: counts['ship'] disagree with the cells of the ship rows")
        if ship[~um].any():
            raise ValueError(f"{sid}: ships counted in a cell that is not a unit")
        r0, c0 = np.nonzero(um)
        ids.append(str(sid))
        shapes.append((R, C))
        sc.append(np.full(r0.size, k, np.int64))
        rr.append(r0 + 1)
        cc.append(c0 + 1)
        ns.append(ship[r0, c0].astype(np.int64))
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64))
    return SclsUnits.from_arrays(ids, shapes, cat(sc), cat(rr), cat(cc), cat(ns))


@dataclass(frozen=True, eq=False)
class SclsSplit:
    """The S-CLS validation split (B1): role "full" (D; shared by the 800 and 400 px models) or "half" (D1
    only), the scenes it covers, seed, share, sorted unit positions of training and validation, the strata
    with their realised shares, the fingerprint of the units it was drawn on and its own SHA-256."""

    role: str
    scenes: Tuple[str, ...]
    seed: int
    share: float
    train: np.ndarray
    val: np.ndarray
    strata: Tuple[dict, ...]
    units_sha256: str
    sha256: str

    def facts(self) -> dict:
        return {"role": self.role, "scenes": list(self.scenes), "seed": self.seed, "share": self.share,
                "n_train": int(self.train.size), "n_val": int(self.val.size),
                "strata": [dict(s) for s in self.strata], "units_sha256": self.units_sha256, "sha256": self.sha256}


def scls_split(units: SclsUnits, *, half: bool = False, d1_size: int = rule_v3.D1_SIZE, seed: int = SCLS_SEED,
               share: float = rule_v3.CLS_VAL_SHARE) -> SclsSplit:
    """B1 and critique R5: one ``numpy.random.default_rng(seed)``; strata in order scene (D order), then label
    0, then label 1; one ``permutation`` per stratum, of which the first floor(share n + 1/2) positions
    ((n + 5) // 10 at 0.10, ``xdetect._half_up_count``) go to validation. ``half``: the split of the half-split
    model, drawn on D1 (the first ``d1_size`` scenes) alone with its own generator; D2 is never in it."""
    if half:
        if not 0 < int(d1_size) < len(units.scenes):
            raise ValueError("the half split needs a non-empty D1 and a non-empty D2")
        n_scenes = int(d1_size)
    else:
        n_scenes = len(units.scenes)
    rng = np.random.default_rng(int(seed))
    val: List[int] = []
    strata: List[dict] = []
    for k in range(n_scenes):
        for y in (0, 1):
            pos = np.flatnonzero((units.scene == k) & (units.label == y))
            perm = rng.permutation(pos.size)
            n_val = xdetect._half_up_count(share, pos.size)
            val.extend(pos[perm[:n_val]].tolist())
            strata.append({"scene": units.scenes[k], "label": y, "n": int(pos.size), "n_val": int(n_val),
                           "share_realised": round(n_val / pos.size, 6) if pos.size else None,
                           "share_exact": f"{n_val}/{pos.size}"})
    covered = np.flatnonzero(units.scene < n_scenes)
    v = np.array(sorted(val), dtype=np.int64)
    t = np.setdiff1d(covered, v).astype(np.int64)
    for a in (v, t):
        a.setflags(write=False)
    role = "half" if half else "full"
    scenes = tuple(units.scenes[:n_scenes])
    h = hashlib.sha256(json.dumps({"role": role, "scenes": list(scenes), "seed": int(seed), "share": repr(float(share)),
                                   "units": units.sha256}, sort_keys=True).encode())
    h.update(v.astype("<i8").tobytes())
    h.update(b"|")
    h.update(t.astype("<i8").tobytes())
    return SclsSplit(role=role, scenes=scenes, seed=int(seed), share=float(share), train=t, val=v,
                     strata=tuple(strata), units_sha256=units.sha256, sha256=h.hexdigest())


# ------------------------------------------------------------------ sampler (B2) and selection (B4)


def sampler_weights(labels: np.ndarray) -> np.ndarray:
    """B2: float64 draw probabilities 1 / (2 n_class) per training unit (both classes drawn equally often).
    Training units of one class only are a stop (reason scls_training_one_class)."""
    y = np.asarray(labels).reshape(-1)
    n1 = int(np.count_nonzero(y == 1))
    n0 = int(np.count_nonzero(y == 0))
    if n0 + n1 != y.size:
        raise ValueError("S-CLS labels are 0 or 1")
    if n0 == 0 or n1 == 0:
        raise xrun.RunStop("the S-CLS training units hold one class only: stop and ask the author",
                           record_fields={"reason": "scls_training_one_class", "n_train": int(y.size),
                                          "n_train_positive": n1})
    return np.where(y == 1, 1.0 / (2 * n1), 1.0 / (2 * n0))


def epoch_draws(rng: np.random.Generator, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One epoch of B2 and B3 on one generator: ``rng.choice(n, n, replace=True, p=sampler_weights)`` (epoch
    length = number of training units), then ``rng.integers(0, 8, n)``, the dihedral transform of each draw."""
    w = sampler_weights(labels)
    n = int(w.size)
    idx = rng.choice(n, size=n, replace=True, p=w)
    tf = rng.integers(0, len(DIHEDRAL), size=n)
    return idx.astype(np.int64), tf.astype(np.int64)


def select_epoch(aucs: Sequence[float]) -> Tuple[int, float]:
    """B4: (1-based epoch, AUC) of the maximum validation AUC, ties to the earliest epoch."""
    a = [float(x) for x in aucs]
    if not a or not all(np.isfinite(a)):
        raise ValueError("selection needs at least one finite AUC")
    best = max(a)
    return a.index(best) + 1, best


# ------------------------------------------------------------------ core stores (B6)


class _CoreStore:
    kind = ""

    def __init__(self, n: int, facts: dict) -> None:
        self.n = int(n)
        self._facts = dict(facts)

    def _index(self, i) -> int:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= int(i) < self.n:
            raise IndexError(f"core index {i!r} outside [0, {self.n})")
        return int(i)

    def get(self, i) -> np.ndarray:
        raise NotImplementedError

    def batch(self, indices) -> np.ndarray:
        """uint8 (k, 800, 800, 3) cores of the unit positions ``indices`` (a new array)."""
        idx = [self._index(i) for i in np.asarray(indices).reshape(-1).tolist()]
        out = np.empty((len(idx),) + CORE_SHAPE, dtype=np.uint8)
        for j, i in enumerate(idx):
            out[j] = self.get(i)
        return out

    def facts(self) -> dict:
        """Loggable facts of the B6 choice (no path): choice, sizes, peak, limit, switch point, file name."""
        return dict(self._facts)


class MemoryCoreStore(_CoreStore):
    """The cores in memory, each zlib-compressed (level 1) and checked bit-exact when stored."""

    kind = "memory"

    def __init__(self, blobs: List[bytes], facts: dict) -> None:
        super().__init__(len(blobs), facts)
        self._blobs = blobs

    def get(self, i) -> np.ndarray:
        """The uint8 core of unit position ``i`` (read-only)."""
        return np.frombuffer(zlib.decompress(self._blobs[self._index(i)]), dtype=np.uint8).reshape(CORE_SHAPE)


class FileCoreStore(_CoreStore):
    """The cores in a temporary uint8 file (unit order, 800 x 800 x 3 bytes each), read through a read-only
    memory map."""

    kind = "file"

    def __init__(self, path: Path, n: int, facts: dict) -> None:
        super().__init__(n, facts)
        self.path = xrun.guard_path(path, "S-CLS core file")
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(self.n,) + CORE_SHAPE)

    def get(self, i) -> np.ndarray:
        if self._mm is None:
            raise xrun.RunRefused("the core file was discarded")
        return np.array(self._mm[self._index(i)])

    def close(self) -> None:
        mm, self._mm = self._mm, None
        if mm is not None:
            mm._mmap.close()


class CoreStoreBuilder:
    """B6: the uint8 cores of ``units`` (``xdetect.network_window`` at the core corner, size 800), added scene by
    scene in D order. Each core is compressed (zlib level 1) and the round trip checked bit-exact; as soon as
    the compressed total plus ``peak_bytes`` (the training peak, a command-line value) exceeds ``limit_bytes``
    (28 GiB), the held cores and every later core go to the temporary uint8 file ``file_path`` instead (the
    whole file is planned with the A11 pre-write check at the switch, each later scene again). The final
    total exceeds the limit exactly when the running total does, so this is the rule's switch. ``finish``
    returns a MemoryCoreStore or a FileCoreStore (its bytes re-hashed against the cores); both give the same
    bytes for every unit."""

    def __init__(self, units: SclsUnits, *, peak_bytes: int, file_path, limit_bytes: int = CORE_MEMORY_LIMIT_BYTES,
                 step: str = "scls_cores", disk_reader: Optional[Callable[[Path], int]] = None,
                 level: int = CORE_ZLIB_LEVEL) -> None:
        self.units = units
        self.peak = xrun._check_bytes(peak_bytes, "training peak")
        self.limit = xrun._check_bytes(limit_bytes, "memory limit")
        self.path = xrun.guard_path(file_path, "S-CLS core file")
        if os.path.lexists(self.path):
            raise xrun.RunRefused(f"the core file {self.path.name} exists: an earlier run left it (move it to the "
                                  f"Trash with a record before a new store)")
        self.step, self.reader, self.level = str(step), disk_reader, int(level)
        self._next_scene = 0
        self._next_unit = 0
        self._blobs: List[bytes] = []
        self._compressed = 0
        self._compressed_at_switch: Optional[int] = None
        self._switched_at: Optional[int] = None
        self._fd: Optional[int] = None
        self._sha = hashlib.sha256()
        self._finished = False

    def _check_scene(self, k: int) -> np.ndarray:
        if self._finished:
            raise ValueError("the store is finished")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < self._next_scene \
                or int(k) >= len(self.units.scenes):
            raise ValueError(f"scenes are added once each in D order (next {self._next_scene}), got {k!r}")
        skipped = (self.units.scene >= self._next_scene) & (self.units.scene < int(k))
        if skipped.any():
            raise ValueError(f"scene {k} added before scene {int(self.units.scene[skipped][0])} (D order)")
        return self.units.positions(int(k))

    def _write(self, raw: bytes) -> None:
        view = memoryview(raw)
        while view:
            n = os.write(self._fd, view)
            view = view[n:]

    def _switch(self, at: int) -> None:
        xrun.pre_write_check(self.path, self.units.n * CORE_BYTES, step=self.step, reader=self.reader)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise xrun.RunRefused(f"the core file {self.path.name} appeared during the build") from None
        self._switched_at, self._compressed_at_switch = int(at), int(self._compressed)
        for blob in self._blobs:
            self._write(zlib.decompress(blob))
        self._blobs = []

    def add_scene(self, k: int, vv: np.ndarray, vh: Optional[np.ndarray]) -> None:
        """The cores of scene ``k`` (its units of ``units``) from its decoded planes (vh None under C1)."""
        pos = self._check_scene(k)
        if self._fd is not None and pos.size:
            xrun.pre_write_check(self.path, pos.size * CORE_BYTES, step=self.step, reader=self.reader)
        for i in pos.tolist():
            y0, x0 = xdetect.window_origin(int(self.units.r[i]), int(self.units.c[i]), margin=0, unit=CORE_PX)
            core = xdetect.network_window(vv, vh, y0, x0, CORE_PX)
            raw = np.ascontiguousarray(core).tobytes()
            if len(raw) != CORE_BYTES:
                raise RuntimeError("a core does not have 800 x 800 x 3 bytes")
            self._sha.update(raw)
            if self._fd is None:
                blob = zlib.compress(raw, self.level)
                if zlib.decompress(blob) != raw:
                    raise xrun.RunStop("a compressed core does not decompress bit-exact",
                                       record_fields={"reason": "scls_core_compression_mismatch", "unit": i})
                self._blobs.append(blob)
                self._compressed += len(blob)
                if self._compressed + self.peak > self.limit:
                    self._switch(i)
            else:
                self._write(raw)
        self._next_scene = int(k) + 1
        self._next_unit += int(pos.size)

    def _facts(self, choice: str) -> dict:
        return {"choice": choice, "n_units": self.units.n, "raw_bytes": self.units.n * CORE_BYTES,
                "compressed_bytes": self._compressed if choice == "memory" else self._compressed_at_switch,
                "zlib_level": self.level, "peak_bytes": self.peak, "limit_bytes": self.limit,
                "switched_at_unit": self._switched_at, "file": self.path.name if choice == "file" else None,
                "file_bytes": self.units.n * CORE_BYTES if choice == "file" else None,
                "cores_sha256": self._sha.hexdigest(), "units_sha256": self.units.sha256}

    def finish(self):
        """The store, once every unit is added (ValueError otherwise)."""
        if self._next_unit != self.units.n or self._finished:
            raise ValueError(f"{self._next_unit} of {self.units.n} units added")
        self._finished = True
        if self._fd is None:
            return MemoryCoreStore(self._blobs, self._facts("memory"))
        try:
            os.fsync(self._fd)
        finally:
            os.close(self._fd)
            self._fd = None
        xrun._fsync_dir(self.path.parent)
        facts = self._facts("file")
        if xrun.sha256_file(self.path) != facts["cores_sha256"]:
            raise xrun.RunStop("the core file differs from the cores written to it",
                               record_fields={"reason": "scls_core_file_mismatch", "file": self.path.name})
        return FileCoreStore(self.path, self.units.n, facts)

    def abort(self, *, trash=None) -> Optional[dict]:
        """After a failed build (a disk pause, a stop): close and move a partial core file to the Trash;
        {"file", "moved_to", "bytes"} or None when no file was started."""
        self._finished = True
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if not os.path.lexists(self.path) or self._switched_at is None:
            return None
        size = os.path.getsize(self.path)
        return {"file": self.path.name, "moved_to": xrun.move_to_trash(self.path, label="scls_cores_partial",
                                                                       trash=trash), "bytes": int(size)}


def discard_core_file(store, *, trash=None) -> Optional[dict]:
    """After scoring: move the temporary core file of a FileCoreStore to the Trash ({"file", "moved_to", "bytes"}
    for an scls_cleanup record); None for a MemoryCoreStore."""
    if not isinstance(store, FileCoreStore):
        return None
    size = int(store.facts()["file_bytes"])
    store.close()
    return {"file": store.path.name, "moved_to": xrun.move_to_trash(store.path, label="scls_cores", trash=trash),
            "bytes": size}


# ------------------------------------------------------------------ training (s4, B2 to B4, B14, A11)


@dataclass(frozen=True)
class SclsSpec:
    """The training settings of one model (s4): tag, input size, batch, epochs, AdamW learning rate and weight
    decay, seed."""

    tag: str
    size: int
    batch: int
    epochs: int = rule_v3.CLS_EPOCHS
    lr: float = rule_v3.CLS_LR
    weight_decay: float = rule_v3.CLS_WEIGHT_DECAY
    seed: int = SCLS_SEED


def scls_spec(tag: str) -> SclsSpec:
    """s4: "800" (800 px, batch 16), "400" (400 px, batch 32), "half" (800 px, batch 16); 15 epochs, AdamW lr
    1e-4 and weight decay 1e-4, seed 0."""
    if tag not in SCLS_TAGS:
        raise ValueError(f"unknown S-CLS tag {tag!r}")
    size = 400 if tag == "400" else 800
    return SclsSpec(tag=tag, size=size, batch=int(rule_v3.CLS_BATCH[size]))


@dataclass
class SclsResult:
    """A finished training run: per-epoch validation AUCs and mean training losses, the selected epoch (B4)
    with its state (CPU tensors), the number of epochs completed, the epoch a resume started after (None for an
    uninterrupted run), and the split it used."""

    tag: str
    size: int
    spec: SclsSpec
    best_epoch: int
    best_auc: float
    aucs: List[float]
    losses: List[float]
    best_state: Dict[str, object]
    epochs_completed: int
    resumed_from: Optional[int]
    split_sha256: str
    n_train: int
    n_val: int


def _check_spec(spec: SclsSpec) -> None:
    if spec.tag not in SCLS_TAGS:
        raise ValueError(f"unknown S-CLS tag {spec.tag!r}")
    if int(spec.size) != (400 if spec.tag == "400" else 800):
        raise ValueError(f"model {spec.tag} has input size {400 if spec.tag == '400' else 800}, got {spec.size}")
    if int(spec.batch) < 1 or int(spec.epochs) < 1:
        raise ValueError("batch and epochs must be positive")


def _to_cpu(obj):
    import torch
    if torch.is_tensor(obj):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, Mapping):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _rng_states(rng: np.random.Generator, device) -> dict:
    import torch
    mps = _device_type(device) == "mps"
    return {"numpy": json.dumps(rng.bit_generator.state, sort_keys=True),
            "torch_cpu": torch.get_rng_state().numpy().tobytes(),
            "torch_mps": torch.mps.get_rng_state().numpy().tobytes() if mps else None}


def _restore_rng(states: Mapping[str, object], device) -> np.random.Generator:
    import torch
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(states["numpy"])
    torch.set_rng_state(torch.frombuffer(bytearray(states["torch_cpu"]), dtype=torch.uint8))
    if _device_type(device) == "mps":
        if states.get("torch_mps") is None:
            raise xrun.RunRefused("the checkpoint holds no MPS generator state (it was written on another device)")
        torch.mps.set_rng_state(torch.frombuffer(bytearray(states["torch_mps"]), dtype=torch.uint8))
    return rng


def _seed_torch(seed: int, device) -> None:
    import torch
    torch.default_generator.manual_seed(int(seed))  # the CPU generator only (torch.manual_seed also seeds MPS)
    if _device_type(device) == "mps":
        torch.mps.manual_seed(int(seed))


def read_checkpoint(path) -> dict:
    """The resume checkpoint of B14 (format CHECKPOINT_FORMAT), loaded on the CPU with weights_only=True."""
    p = xrun.guard_path(path, "S-CLS checkpoint")
    if not p.is_file():
        raise xrun.RunRefused(f"no S-CLS checkpoint {p.name} to resume")
    obj = _read_payload(p.read_bytes())
    if not isinstance(obj, Mapping) or obj.get("format") != CHECKPOINT_FORMAT:
        raise xrun.RunRefused(f"{p.name} is not an S-CLS checkpoint of format {CHECKPOINT_FORMAT!r}")
    return dict(obj)


def checkpoint_facts(path) -> dict:
    """{"file", "sha256", "bytes", "format", "tag", "epochs_completed"} of a resume checkpoint (no path)."""
    p = xrun.guard_path(path, "S-CLS checkpoint")
    ck = read_checkpoint(p)
    return {"file": p.name, "sha256": xrun.sha256_file(p), "bytes": int(p.stat().st_size), "format": ck["format"],
            "tag": ck["tag"], "epochs_completed": int(ck["epochs_completed"])}


def discard_checkpoint(path, *, tag: str, trash=None) -> dict:
    """Move a resume checkpoint to the Trash once its weights file is written ({"file", "moved_to", "sha256",
    "bytes"} for an scls_cleanup record)."""
    p = xrun.guard_path(path, "S-CLS checkpoint")
    if tag not in SCLS_TAGS:
        raise ValueError(f"unknown S-CLS tag {tag!r}")
    sha, size = xrun.sha256_file(p), int(p.stat().st_size)
    return {"file": p.name, "moved_to": xrun.move_to_trash(p, label=f"scls_{tag}_checkpoint", trash=trash),
            "sha256": sha, "bytes": size}


def scls_logits(model, store, positions, *, size: int, batch: int, device: str = DEFAULT_DEVICE) -> np.ndarray:
    """float64 logits of the units at ``positions`` (eval mode, no gradients, batches of ``batch``)."""
    torch, _ = _torch()
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    out = np.empty(pos.size, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for b0 in range(0, pos.size, int(batch)):
            x = torch.from_numpy(scls_input(store.batch(pos[b0:b0 + int(batch)]), size)).to(device)
            y = model(x)
            out[b0:b0 + x.shape[0]] = y.detach().to("cpu").reshape(-1).numpy().astype(np.float64)
    return out


def train_scls(spec: SclsSpec, model, store, units: SclsUnits, split: SclsSplit, *, checkpoint_path,
               emit: Optional[Callable[[dict], None]] = None, device: str = DEFAULT_DEVICE,
               disk_reader: Optional[Callable[[Path], int]] = None, swap: Optional[Callable[[], dict]] = None,
               step: Optional[str] = None, resume: bool = False, clock: Callable[[], float] = time.monotonic
               ) -> SclsResult:
    """s4 training of one S-CLS model with B2 to B4, B14 and A11.

    The full models ("800", "400") train on the one split of role "full", the half model on the split of role
    "half" (RunRefused otherwise). A validation set of one class is a stop (reason scls_validation_one_class)
    before anything runs. BCEWithLogits, AdamW (lr, weight decay of ``spec``); torch generators seeded ``spec.seed``
    on the device (CPU generator, plus the MPS one on MPS); one numpy generator seeded ``spec.seed`` for the
    sampler draws and the transforms of every epoch (``epoch_draws``). Per epoch: training on the draws (each core
    transformed by ``dihedral`` before ``scls_input``), validation logits and sklearn roc_auc_score, selection
    (B4), the resume checkpoint (model, optimiser and generator states, AUCs, losses, best state; A11 pre-write
    check, a DiskPause propagates and counts as the B14 crash), then one scls_epoch record to ``emit`` with the
    free disk (alarm below 63 GiB) and swap. ``resume``: continue after the last completed epoch of the
    checkpoint (same spec, split and units, else RunRefused); a fresh run refuses an existing checkpoint."""
    _check_spec(spec)
    if (split.role == "half") != (spec.tag == "half"):
        raise xrun.RunRefused(f"model {spec.tag} trains on the {'half' if spec.tag == 'half' else 'full'} split, "
                              f"not on a split of role {split.role} (one split serves the 800 and 400 px models)")
    if split.units_sha256 != units.sha256:
        raise xrun.RunRefused("the split was drawn on other units")
    if getattr(store, "n", None) != units.n:
        raise ValueError("the core store does not hold the units")
    step = step or f"scls_{spec.tag}"
    ck_path = xrun.guard_path(checkpoint_path, "S-CLS checkpoint")
    val_labels = units.label[split.val].astype(np.int64)
    if np.unique(val_labels).size < 2:
        raise xrun.RunStop(f"the validation units of model {spec.tag} hold one class only: stop and ask the author",
                           record_fields={"reason": "scls_validation_one_class", "tag": spec.tag,
                                          "n_val": int(val_labels.size), "n_val_positive": int(val_labels.sum())})
    train_labels = units.label[split.train]
    sampler_weights(train_labels)  # a stop for one training class, before anything runs
    swap_fn = swap if swap is not None else swap_usage
    torch, _ = _torch()
    with network_guard():
        from sklearn.metrics import roc_auc_score
    nn = torch.nn
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(spec.lr), weight_decay=float(spec.weight_decay))
    loss_fn = nn.BCEWithLogitsLoss()
    spec_d = {k: getattr(spec, k) for k in SclsSpec.__dataclass_fields__}
    if resume:
        ck = read_checkpoint(ck_path)
        if ck.get("spec") != spec_d or ck.get("split_sha256") != split.sha256 or ck.get("units_sha256") != units.sha256:
            raise xrun.RunRefused(f"checkpoint {ck_path.name} belongs to another run (spec, split or units differ)")
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        rng = _restore_rng(ck["rng"], device)
        aucs, losses = [float(a) for a in ck["aucs"]], [float(x) for x in ck["losses"]]
        best_state = ck["best_state"]
        start = int(ck["epochs_completed"])
    else:
        if os.path.lexists(ck_path):
            raise xrun.RunRefused(f"checkpoint {ck_path.name} exists: resume it (B14) or move it to the Trash first")
        rng = np.random.default_rng(int(spec.seed))
        _seed_torch(spec.seed, device)
        aucs, losses, best_state, start = [], [], None, 0
    for epoch in range(start + 1, int(spec.epochs) + 1):
        t0 = clock()
        model.train()
        idx, tf = epoch_draws(rng, train_labels)
        total = 0.0
        for b0 in range(0, idx.size, int(spec.batch)):
            sel, tt = idx[b0:b0 + int(spec.batch)], tf[b0:b0 + int(spec.batch)]
            cores = np.stack([dihedral(store.get(int(split.train[i])), int(t)) for i, t in zip(sel, tt)])
            x = torch.from_numpy(scls_input(cores, spec.size)).to(device)
            y = torch.from_numpy(train_labels[sel].astype(np.float32)).reshape(-1, 1).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x).reshape(-1, 1), y)
            loss.backward()
            opt.step()
            total += float(loss.detach().to("cpu")) * int(sel.size)
        losses.append(total / idx.size)
        logits = scls_logits(model, store, split.val, size=spec.size, batch=spec.batch, device=device)
        if not np.isfinite(logits).all():
            raise xrun.RunStop(f"model {spec.tag}: non-finite validation logits in epoch {epoch}",
                               record_fields={"reason": "scls_nonfinite_logits", "tag": spec.tag, "epoch": epoch})
        aucs.append(float(roc_auc_score(val_labels, logits)))
        best_epoch, best_auc = select_epoch(aucs)
        changed = best_epoch == epoch
        if changed:
            best_state = _to_cpu(model.state_dict())
        buf = io.BytesIO()
        torch.save({"format": CHECKPOINT_FORMAT, "tag": spec.tag, "spec": spec_d, "split_sha256": split.sha256,
                    "units_sha256": units.sha256, "epochs_completed": epoch, "aucs": list(aucs),
                    "losses": list(losses), "best_epoch": best_epoch, "best_auc": best_auc,
                    "best_state": best_state, "model": _to_cpu(model.state_dict()),
                    "optimizer": _to_cpu(opt.state_dict()), "rng": _rng_states(rng, device),
                    "device": _device_type(device)}, buf)
        data = buf.getvalue()
        xrun.pre_write_check(ck_path, len(data), step=step, reader=disk_reader)
        xrun.replace_bytes(ck_path, data, what="S-CLS checkpoint")
        free = xrun.free_bytes(ck_path, reader=disk_reader)
        rec = xrun.make_record(
            "scls_epoch", step=step, tag=spec.tag, size=int(spec.size), epoch=epoch, epochs=int(spec.epochs),
            loss=losses[-1], auc=aucs[-1], best_epoch=best_epoch, best_auc=best_auc, best_changed=changed,
            n_train=int(split.train.size), n_val=int(split.val.size), n_draws=int(idx.size),
            checkpoint={"file": ck_path.name, "sha256": xrun.sha256_bytes(data), "bytes": len(data)},
            disk={**xrun.disk_numbers(free, 0, SCLS_DISK_ALARM_BYTES), "alarm": free < SCLS_DISK_ALARM_BYTES},
            swap=swap_fn(), device=_device_type(device), resumed_from=start if resume else None,
            seconds=round(clock() - t0, 3))
        if emit is not None:
            emit(rec)
    best_epoch, best_auc = select_epoch(aucs)
    return SclsResult(tag=spec.tag, size=int(spec.size), spec=spec, best_epoch=best_epoch, best_auc=best_auc,
                      aucs=list(aucs), losses=list(losses), best_state=best_state, epochs_completed=len(aucs),
                      resumed_from=start if resume else None, split_sha256=split.sha256,
                      n_train=int(split.train.size), n_val=int(split.val.size))


def resume_scls(spec: SclsSpec, model, store, units: SclsUnits, split: SclsSplit, *, checkpoint_path,
                **kwargs) -> SclsResult:
    """B14: ``train_scls`` resumed from the checkpoint of its last completed epoch."""
    return train_scls(spec, model, store, units, split, checkpoint_path=checkpoint_path, resume=True, **kwargs)


def weights_meta(result: SclsResult, split: SclsSplit) -> dict:
    """The meta of a weights file: selected epoch and AUC, every AUC, the spec and the split (its scenes too:
    ``scls_score_grid`` refuses them)."""
    return {"best_epoch": result.best_epoch, "best_auc": result.best_auc, "aucs": list(result.aucs),
            "spec": {k: getattr(result.spec, k) for k in SclsSpec.__dataclass_fields__},
            "split_role": split.role, "split_sha256": split.sha256, "split_scenes": list(split.scenes),
            "selection": SELECTION}


def auc_log_bytes(result: SclsResult, split: SclsSplit, *, arch: str, backbone: Mapping[str, object],
                  weights_sha256: str) -> bytes:
    """The bytes of weights/x_scls_{tag}_auc.json (C1: the verifier reads it): every epoch's AUC and loss, the
    selection, the spec, the split with its strata, the backbone facts and the weights SHA-256."""
    if result.split_sha256 != split.sha256:
        raise ValueError("the result was trained on another split")
    log = {"format": AUC_LOG_FORMAT, "rule_version": xrun.RULE_VERSION, "tag": result.tag, "size": result.size,
           "arch": arch, "backbone": dict(backbone), "epochs": result.epochs_completed, "aucs": list(result.aucs),
           "losses": list(result.losses), "best_epoch": result.best_epoch, "best_auc": result.best_auc,
           "selection": SELECTION, "spec": {k: getattr(result.spec, k) for k in SclsSpec.__dataclass_fields__},
           "resumed_from": result.resumed_from, "split": split.facts(), "weights_sha256": weights_sha256}
    log = xrun.jsonable(log)
    xrun._check_value(log, "auc log")
    return (json.dumps(log, indent=1) + "\n").encode("ascii")


def scls_score_grid(weights: SclsWeights, store, units: SclsUnits, k: int, *, batch: int = rule_v3.CLS_BATCH[800],
                    device: str = DEFAULT_DEVICE) -> np.ndarray:
    """s4: s_u = the logit of the half-split model on every unit of scene ``k`` (a D2 scene), as a float64 (R, C)
    grid with NaN off the units. Only the half model at 800 px is scored on D, and never on a scene of its
    split (D1): RunRefused."""
    if weights.tag != "half" or int(weights.size) != 800:
        raise xrun.RunRefused(f"only the half-split model at 800 px is scored on D (s4), not model {weights.tag}")
    d1 = weights.meta.get("split_scenes") if isinstance(weights.meta, Mapping) else None
    if not isinstance(d1, (list, tuple)) or not d1:
        raise xrun.RunRefused("the weights do not name the scenes of their split")
    sid = units.scenes[int(k)]
    if sid in d1:
        raise xrun.RunRefused(f"scene {sid} is in the half model's split (D1): it is not scored")
    pos = units.positions(int(k))
    R, C = units.shapes[int(k)]
    grid = np.full((R, C), np.nan, dtype=np.float64)
    if pos.size:
        grid[units.r[pos] - 1, units.c[pos] - 1] = scls_logits(weights.model, store, pos, size=800, batch=batch,
                                                              device=device)
    return grid
