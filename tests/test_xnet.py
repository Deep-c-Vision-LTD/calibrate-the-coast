"""Learning infrastructure of phase 1 (sarscreen.xnet; code round R2a of xview3_dev/PHASE1_PLAN.md, P1-04,
infrastructure part) and the carried fixes of the round (B1 and B15 in xdetect.plan_crops, D2 in
scripts/x_g0x.py update_log; D3 is in tests/test_xrun.py).

Rule version 4.0 (ANALYSIS_RULE_v4.md sections 7.1 and 7.3, 8.9 run conditions, 15 software), the author
answers B1, B9, B10, B14 and B15 of 8 Dec 2026 (22:15Z) and the decisions D2 and D3 of 9 Dec 2026.

Synthetic data and temporary folders only, CPU only, no network: the unit tests here never import
Ultralytics (its import changes process-wide state); every test that needs it runs tests/_xnet_child.py in its
own interpreter (python -I -B, working folder and TMPDIR inside tmp_path) behind an audit hook that refuses
writes outside tmp_path and reads of the protected folders. Tiny detectors are built from a yaml config with
random weights; no released checkpoint is named or opened. Every MPS lock path is a temporary folder: the shared
lock of rule.MPS_LOCK is never created, listed, waited on or removed.
"""

from __future__ import annotations

import ast
import gc
import json
import math
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import x_g0x
from _xstandin import run_child
from sarscreen import mpslock, rule, rule_v3, xdetect, xnet, xroot, xrun

ROOT = Path(__file__).resolve().parents[1]
CHILD = Path(__file__).with_name("_xnet_child.py")
USER_SETTINGS = Path.home() / "Library" / "Application Support" / "Ultralytics"


# ------------------------------------------------------------------ helpers


def _under(p, root) -> bool:
    a = os.path.normpath(os.path.abspath(os.fsdecode(os.fspath(p)))).casefold()
    r = os.path.normpath(os.path.abspath(os.fsdecode(os.fspath(root)))).casefold()
    return a == r or a.startswith(r + os.sep)


def _spy(monkeypatch) -> list:
    """Records and refuses (never delegates) every file-system call that names the project's cache, weights, logs
    or data folder, the author's list folder, the folder of the shared MPS lock or the user's Trash."""
    import builtins
    import io
    import shutil

    hits: list = []
    roots = [xrun.REAL_PROJECT / n for n in ("cache", "weights", "logs", "data", "runs")] + [
        xroot.REAL_LISTS_DIR, Path(rule.MPS_LOCK).parent, xrun.REAL_TRASH]
    calls = ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat"), (os, "lstat"), (os, "mkdir"),
             (os, "makedirs"), (os, "replace"), (os, "rename"), (os, "rmdir"), (os, "unlink"), (os, "listdir"),
             (os, "scandir"), (os.path, "exists"), (os.path, "lexists"), (os.path, "isdir"), (os.path, "isfile"),
             (shutil, "rmtree"), (shutil, "copyfile"))
    for owner, attr in calls:
        orig = getattr(owner, attr)

        def guarded(*a, _orig=orig, _attr=attr, **k):
            for v in list(a[:2]) + [k.get(x) for x in ("file", "path", "src", "dst", "name")]:
                if isinstance(v, (str, bytes, os.PathLike)) and any(_under(v, r) for r in roots):
                    hits.append(_attr)
                    raise AssertionError(f"{_attr} called on a protected path")
            return _orig(*a, **k)

        monkeypatch.setattr(owner, attr, guarded)
    return hits


def _no_path_or_link(obj) -> bool:
    return xrun._bad_text(json.dumps(obj, sort_keys=True)) is None


def _snapshot(folder: Path):
    """Names, sizes and modification times of the entries of a folder (None if it does not exist)."""
    if not folder.is_dir():
        return None
    return sorted((e.name, e.stat(follow_symlinks=False).st_size, e.stat(follow_symlinks=False).st_mtime_ns)
                  for e in os.scandir(folder))


def _run_child(mode: str, tmp_path: Path, timeout: float = 300.0) -> dict:
    (tmp_path / "tmp").mkdir(exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_path / "tmp")
    env.pop("PYTHONPATH", None)
    # DEC33 item 3: the modes that load Ultralytics or torch list the four library helpers; "unguarded" loads neither
    r = run_child([str(CHILD), mode, str(tmp_path), str(ROOT / "src")],
                  library_helpers_ok=mode in ("import", "convention", "train", "detector"), cwd=str(tmp_path), env=env,
                  capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("XNET_CHILD ")]
    assert r.returncode == 0 and lines, (r.returncode, r.stdout[-3000:], r.stderr[-6000:])
    return json.loads(lines[-1][len("XNET_CHILD "):])


class _Proc:
    def __init__(self, stdout: str, returncode: int = 0):
        self.stdout, self.returncode, self.stderr = stdout, returncode, ""


def _pmset(batt: str, general: str):
    calls = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        assert kw.get("timeout") and kw.get("capture_output") and kw.get("text")
        if list(cmd) == [xnet.PMSET, "-g", "batt"]:
            return _Proc(batt)
        if list(cmd) == [xnet.PMSET, "-g"]:
            return _Proc(general)
        if list(cmd) == [xnet.SYSCTL, "vm.swapusage"]:
            return _Proc("vm.swapusage: total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)\n")
        raise AssertionError(f"unexpected command {cmd}")

    run.calls = calls
    return run


AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining present: true\n"
BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t80%; discharging; 5:00 remaining\n"
GENERAL_HIGH = "System-wide power settings:\nCurrently in use:\n standby              1\n powermode            2\n"
GENERAL_LOW = "System-wide power settings:\nCurrently in use:\n standby              1\n powermode            1\n"
GENERAL_OLD_LOW = "Currently in use:\n lowpowermode         1\n sleep                1\n"
GENERAL_OLD_OFF = "Currently in use:\n lowpowermode         0\n sleep                1\n"
GENERAL_NONE = "Currently in use:\n sleep                1\n"
OK_RUN = _pmset(AC, GENERAL_HIGH)
LOAD_LOW = (lambda: (1.25, 1.0, 0.9))


# ------------------------------------------------------------------ offline environment (s15, s16 local use)


def test_offline_env_sets_the_switches_and_a_project_local_settings_file(tmp_path, monkeypatch):
    cfg, runs = tmp_path / "cache" / "ultralytics_config", tmp_path / "cache" / "ultralytics_runs"
    env = {"ULTRALYTICS_API_KEY": "secret", "YOLO_OFFLINE": "1", "OTHER": "kept"}
    info = xnet.offline_env(cfg, runs_root=runs, environ=env)
    assert env["YOLO_OFFLINE"] == "true" and env["YOLO_AUTOINSTALL"] == "false"  # "1" is not offline in 8.4.66
    assert env["YOLO_CONFIG_DIR"] == str(cfg) and env["MPLCONFIGDIR"] == str(cfg / "matplotlib")
    assert "ULTRALYTICS_API_KEY" not in env and env["OTHER"] == "kept"
    settings = json.loads((cfg / "Ultralytics" / "settings.json").read_text())
    assert tuple(settings) == xnet.SETTINGS_KEYS and settings["settings_version"] == xnet.SETTINGS_VERSION == "0.0.6"
    assert settings["sync"] is False and settings["api_key"] == "" and settings["openai_api_key"] == ""
    assert all(settings[k] is False for k in xnet.INTEGRATIONS) and set(xnet.INTEGRATIONS) == {
        "clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb"}
    assert settings["vscode_msg"] is False and settings["openvino_msg"] is False
    assert settings["runs_dir"] == str(runs) and settings["datasets_dir"] != settings["runs_dir"]
    assert Path(settings["datasets_dir"]).parent == cfg and Path(settings["weights_dir"]).parent == cfg
    assert settings == xnet.settings_payload(cfg, runs)
    assert _no_path_or_link(info) and info["yolo_offline"] == "true" and info["sync"] is False
    assert info["api_key_removed"] is True
    xrun.check_record({"kind": "mps_lock", **info})
    # idempotent; a changed settings file is put back
    (cfg / "Ultralytics" / "settings.json").write_text(json.dumps({**settings, "sync": True}))
    xnet.offline_env(cfg, runs_root=runs, environ=env)
    assert json.loads((cfg / "Ultralytics" / "settings.json").read_text()) == settings
    assert sorted(p.name for p in (cfg / "Ultralytics").iterdir()) == ["settings.json"]
    # defaults: the xrun roots, read at call time (here a temporary config root, not the session one)
    monkeypatch.setattr(xrun, "DEFAULT_ULTRALYTICS_CONFIG", tmp_path / "default_cfg")
    env2: dict = {}
    xnet.offline_env(environ=env2)
    assert env2["YOLO_CONFIG_DIR"] == str(xrun.ultralytics_config_root())
    assert json.loads((xrun.ultralytics_config_root() / "Ultralytics" / "settings.json").read_text())[
        "runs_dir"] == str(xrun.ultralytics_runs_root())


def test_offline_env_refuses_the_project_and_the_data_root_before_any_file_call(tmp_path, monkeypatch):
    hits = _spy(monkeypatch)
    for bad in (xrun.REAL_PROJECT / "cache" / "ultralytics_config", xroot.REAL_DATA_ROOT / "cfg"):
        with pytest.raises((xrun.ProjectPathRefused, xroot.DataAccessRefused)):
            xnet.offline_env(bad, runs_root=tmp_path / "runs", environ={})
        with pytest.raises((xrun.ProjectPathRefused, xroot.DataAccessRefused)):
            xnet.offline_env(tmp_path / "cfg", runs_root=bad, environ={})
    assert hits == [] and not (tmp_path / "cfg").exists()


def test_the_session_environment_is_offline_before_ultralytics_is_imported():
    """tests/conftest.py sets the Ultralytics environment for the whole session when it is imported, before any
    test module. No R2a test imports Ultralytics in the test process; the older timing.environment_info (version
    2.0, called by timing.run_session in tests/test_screens_pipeline.py) does, and then finds the offline switches
    and the session settings, so its import is offline too (checked here whenever it has happened)."""
    cfg = xrun.ultralytics_config_root()
    assert os.environ["YOLO_OFFLINE"] == "true" and os.environ["YOLO_AUTOINSTALL"] == "false"
    assert os.environ["YOLO_CONFIG_DIR"] == str(cfg) and os.environ["MPLCONFIGDIR"] == str(cfg / "matplotlib")
    assert "ULTRALYTICS_API_KEY" not in os.environ
    tmp = os.path.realpath(tempfile.gettempdir())
    assert os.path.realpath(cfg).startswith(tmp + os.sep) and not str(cfg).startswith(str(USER_SETTINGS))
    assert json.loads((cfg / "Ultralytics" / "settings.json").read_text())["sync"] is False
    imported = "ultralytics.utils" in sys.modules
    assert xnet.check_offline() == {"offline": True, "ultralytics_imported": imported}


def _fake_utils(cfg: Path, runs: Path):
    return SimpleNamespace(ONLINE=False, AUTOINSTALL=False, USER_CONFIG_DIR=cfg / "Ultralytics",
                           SETTINGS=dict(xnet.settings_payload(cfg, runs)))


def test_check_offline_refuses_a_wrong_environment_or_an_online_ultralytics(tmp_path, monkeypatch):
    # An earlier test of the session may have imported Ultralytics in this process (for example through
    # timing.environment_info); its module state names the session config folder, not ``cfg`` here, so the
    # default reading of check_offline is tested with the module hidden for this test only.
    monkeypatch.delitem(sys.modules, "ultralytics.utils", raising=False)
    cfg, runs = tmp_path / "cfg", tmp_path / "runs"
    good: dict = {}
    xnet.offline_env(cfg, runs_root=runs, environ=good)
    assert xnet.check_offline(cfg, environ=good) == {"offline": True, "ultralytics_imported": False}
    assert xnet.check_offline(cfg, environ=good, utils=_fake_utils(cfg, runs), runs_root=runs)[
        "ultralytics_imported"] is True
    for change in ({"YOLO_OFFLINE": "1"}, {"YOLO_OFFLINE": None}, {"YOLO_AUTOINSTALL": "true"},
                   {"YOLO_AUTOINSTALL": None}, {"YOLO_CONFIG_DIR": str(tmp_path / "other")},
                   {"MPLCONFIGDIR": None}, {"ULTRALYTICS_API_KEY": "k"}):
        env = dict(good)
        for k, v in change.items():
            env.pop(k, None) if v is None else env.__setitem__(k, v)
        with pytest.raises(xnet.OfflineRefused) as e:
            xnet.check_offline(cfg, environ=env)
        assert _no_path_or_link(str(e.value))
    for attr, value in (("ONLINE", True), ("AUTOINSTALL", True), ("USER_CONFIG_DIR", USER_SETTINGS)):
        u = _fake_utils(cfg, runs)
        setattr(u, attr, value)
        with pytest.raises(xnet.OfflineRefused):
            xnet.check_offline(cfg, environ=good, utils=u)
    for key, value in (("sync", True), ("hub", True), ("mlflow", True), ("api_key", "k"),
                       ("runs_dir", str(tmp_path / "elsewhere"))):
        u = _fake_utils(cfg, runs)
        u.SETTINGS[key] = value
        with pytest.raises(xnet.OfflineRefused) as e:
            xnet.check_offline(cfg, environ=good, utils=u, runs_root=runs)
        assert _no_path_or_link(str(e.value))
    assert issubclass(xnet.OfflineRefused, xrun.RunRefused)


# ------------------------------------------------------------------ fail-closed network guard


def test_the_network_guard_blocks_every_connection_and_lookup_and_records_it():
    import _socket

    assert not xnet.guard_active()
    with xnet.network_guard() as g:
        assert xnet.guard_active()
        calls = (lambda: socket.create_connection(("127.0.0.1", 9), timeout=1),
                 lambda: socket.getaddrinfo("example.invalid", 0),
                 lambda: socket.gethostbyname("localhost"),
                 lambda: socket.gethostbyaddr("127.0.0.1"),
                 lambda: socket.getnameinfo(("127.0.0.1", 9), 0))
        for call in calls:
            with pytest.raises(xnet.NetworkBlocked):
                call()
        for make, act in ((lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM), lambda s: s.connect(("127.0.0.1", 9))),
                          (lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM), lambda s: s.connect_ex(("127.0.0.1", 9))),
                          (lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM), lambda s: s.connect(("::1", 9))),
                          (lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM), lambda s: s.sendto(b"x", ("127.0.0.1", 9))),
                          (lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM), lambda s: s.bind(("127.0.0.1", 0))),
                          (lambda: _socket.socket(socket.AF_INET, socket.SOCK_STREAM), lambda s: s.connect(("127.0.0.1", 9)))):
            s = make()
            try:
                with pytest.raises(xnet.NetworkBlocked):
                    act(s)
            finally:
                s.close()
        with pytest.raises(xnet.NetworkBlocked):  # a downloader program is never started
            subprocess.run(["curl", "--version"], capture_output=True, timeout=5)
        with pytest.raises(xnet.NetworkBlocked):
            subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, timeout=5)
        out = []
        t = threading.Thread(target=lambda: out.append(_raises(lambda: socket.getaddrinfo("example.invalid", 0))))
        t.start()
        t.join()
        assert out == [True]  # other threads too
        with xnet.network_guard() as inner:  # nested guards record into both
            with xnet.network_guard() as empty:  # two guards with equal (empty) attempts are told apart
                pass
            assert xnet.guard_active() and empty.attempts == []
            with pytest.raises(xnet.NetworkBlocked):
                socket.getaddrinfo("example.invalid", 0)
        assert inner.attempts == ["socket.getaddrinfo"] and xnet.guard_active()
    assert not xnet.guard_active()
    assert g.attempts.count("socket.getaddrinfo") == 4 and "socket.connect" in g.attempts
    assert {"socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo", "socket.sendto",
            "socket.bind", "subprocess.Popen"} <= set(g.attempts)
    assert _no_path_or_link(g.attempts)
    assert issubclass(xnet.NetworkBlocked, OSError)  # libraries take their offline path on an OSError
    with pytest.raises(xnet.NetworkBlocked):  # the guard also blocks when the exception escapes the block
        with xnet.network_guard():
            socket.getaddrinfo("example.invalid", 0)
    assert not xnet.guard_active()


def _raises(call) -> bool:
    try:
        call()
    except xnet.NetworkBlocked:
        return True
    return False


def test_the_guard_decision_allows_local_unix_sockets_and_ordinary_programs_only():
    unix = SimpleNamespace(family=socket.AF_UNIX)
    inet = SimpleNamespace(family=socket.AF_INET)
    assert xnet._blocked("socket.connect", (unix, "/x.sock")) is False
    assert xnet._blocked("socket.connect", (inet, ("127.0.0.1", 9))) is True
    assert xnet._blocked("socket.getaddrinfo", ("localhost", 0, 0, 0, 0)) is True
    assert xnet._blocked("socket.__new__", (inet, 2, 1, 0)) is False
    assert xnet._blocked("socket.gethostname", ()) is False
    assert xnet._blocked("subprocess.Popen", (xnet.PMSET, [xnet.PMSET, "-g"], None, None)) is False
    assert xnet._blocked("subprocess.Popen", ("/usr/bin/git", ["git", "fetch"], None, None)) is True
    assert xnet._blocked("subprocess.Popen", (sys.executable, [sys.executable, "-m", "pip", "install", "x"], None,
                                              None)) is True
    assert xnet._blocked("os.system", (b"curl -s x",)) is True
    assert xnet._blocked("open", ("/a", "r", 0)) is False


@pytest.mark.parametrize("argv", [
    ["/bin/sh", "-c", "pip install x"],  # the form of Ultralytics check_requirements (shell=True)
    ["/bin/sh", "-c", "uv pip install x"], ["/bin/sh", "-c", "curl -s x"], ["/usr/bin/env", "curl", "x"],
    ["env", "-i", "A=1", "wget", "x"], ["/bin/bash", "-lc", "cd /tmp; git fetch"],
    ["/bin/zsh", "-ec", "true && rsync a b"], ["sh", "-c", "cd /tmp && bash -c 'curl x'"],
    ["sh", "-c", "echo \"unbalanced"], ["timeout", "5", "ssh", "h"], ["A=1", "curl", "x"],
    ["/usr/bin/nohup", "/usr/bin/python3", "-m", "pip", "install", "x"]])
def test_the_guard_follows_shell_strings_and_env_style_prefixes(argv):
    """Rails review F2: a network program behind sh/bash/zsh -c (combined flags too, every command of the string,
    nested shells), an env-style prefix or a VAR=value prefix is refused; a string that does not parse is
    refused (fail closed); os.system runs its string through the shell."""
    assert xnet._blocked("subprocess.Popen", (argv[0], argv, None, None)) is True
    if argv[0].endswith("sh") and len(argv) == 3:
        assert xnet._blocked("os.system", (argv[2],)) is True


@pytest.mark.parametrize("argv", [
    ["/usr/bin/fc-list", ":", "family"], ["/usr/sbin/sysctl", "-n", "hw.memsize"],
    ["/usr/sbin/system_profiler", "SPPowerDataType"], [xnet.PMSET, "-g", "batt"], [xnet.SYSCTL, "vm.swapusage"],
    ["/bin/sh", "-c", "ls -l | wc -l"], [sys.executable, "-I", "-c", "print(1)"]])
def test_the_guard_still_admits_the_ordinary_programs(argv):
    assert xnet._blocked("subprocess.Popen", (argv[0], argv, None, None)) is False


def test_a_shell_started_through_subprocess_is_refused_under_the_guard():
    with xnet.network_guard() as g:
        with pytest.raises(xnet.NetworkBlocked):
            subprocess.run("pip --version", shell=True, capture_output=True, timeout=5)
        with pytest.raises(xnet.NetworkBlocked):
            os.system("curl --version")
    assert g.attempts == ["subprocess.Popen", "os.system"]


def test_the_session_rail_guard_admits_only_the_loopback_interface_and_does_not_count_as_a_tool_guard():
    """Rail 9 read literally (rails review F3): tests/conftest.py keeps a guard active for the whole session that
    admits the loopback interface only (the downloader tests talk to a local server); a guard of the tools inside
    it still refuses loopback too."""
    rails = [g for g in xnet._ACTIVE if g.rail]
    assert len(rails) == 1 and rails[0].allow_loopback and not xnet.guard_active()
    with pytest.raises(xnet.NetworkBlocked):
        socket.getaddrinfo("example.invalid", 0)
    with pytest.raises(xnet.NetworkBlocked):
        subprocess.run(["curl", "--version"], capture_output=True, timeout=5)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(xnet.NetworkBlocked):
            s.connect(("192.0.2.1", 9))  # TEST-NET-1: refused by the rail before any packet
        s.bind(("127.0.0.1", 0))  # loopback is admitted by the rail alone
    finally:
        s.close()
    assert socket.getaddrinfo("localhost", 0) and xnet._loopback_only("socket.getnameinfo", (("::1", 9), 0))
    with xnet.network_guard(allow_loopback=True) as both:
        socket.getaddrinfo("127.0.0.1", 0)
        assert xnet.guard_active() and both.attempts == []
    with xnet.network_guard():
        with pytest.raises(xnet.NetworkBlocked):
            socket.getaddrinfo("localhost", 0)
    for host, want in (("127.0.0.1", True), ("::1", True), ("127.8.9.10", True), ("LOCALHOST", True),
                       ("0.0.0.0", False), ("", False), ("10.0.0.1", False), ("example.invalid", False)):
        assert xnet._is_loopback_host(host) is want, host


# ------------------------------------------------------------------ pins (s15)


def test_the_pin_check_is_the_one_of_xrun():
    assert xnet.check_pins() == xrun.check_pins()
    with pytest.raises(xrun.PinMismatch):
        xnet.check_pins(version_of=lambda d: "0.0.1")


# ------------------------------------------------------------------ run conditions (B9) and swap


def test_run_conditions_read_mains_power_low_power_mode_and_the_load_average():
    c = xnet.run_conditions(run=OK_RUN, loadavg=LOAD_LOW)
    assert c == {"on_mains": True, "power_source": "AC Power", "low_power_mode": False, "load_1min": 1.25,
                 "load_target": rule_v3.TIMING_MAX_LOADAVG, "load_below_target": True, "conditions_met": True}
    assert xnet.LOAD_TARGET == 2.0
    high = xnet.run_conditions(run=OK_RUN, loadavg=lambda: (3.5, 2.0, 1.0))
    assert high["conditions_met"] is True and high["load_below_target"] is False  # the load is logged only
    cases = ((BATTERY, GENERAL_HIGH, False, False), (AC, GENERAL_LOW, True, True), (AC, GENERAL_OLD_LOW, True, True),
             (AC, GENERAL_OLD_OFF, True, False), (AC, GENERAL_NONE, True, None), ("garbled", GENERAL_HIGH, None, False))
    for batt, general, mains, low in cases:
        c = xnet.run_conditions(run=_pmset(batt, general), loadavg=LOAD_LOW)
        assert (c["on_mains"], c["low_power_mode"]) == (mains, low), (batt, general)
        assert c["conditions_met"] is (mains is True and low is False)

    def broken(cmd, **kw):
        raise OSError("pmset missing")

    c = xnet.run_conditions(run=broken, loadavg=LOAD_LOW)
    assert c["on_mains"] is None and c["low_power_mode"] is None and c["conditions_met"] is False
    assert _no_path_or_link(c)


def test_swap_usage_is_read_from_sysctl():
    assert xnet.swap_usage(run=OK_RUN) == {"swap_total_mib": 2048.0, "swap_used_mib": 512.25,
                                           "swap_free_mib": 1535.75}
    g = _Proc("vm.swapusage: total = 2.00G  used = 0.50G  free = 1.50G  (encrypted)\n")
    assert xnet.swap_usage(run=lambda cmd, **kw: g) == {"swap_total_mib": 2048.0, "swap_used_mib": 512.0,
                                                         "swap_free_mib": 1536.0}
    assert xnet.swap_usage(run=lambda cmd, **kw: _Proc("nonsense")) == {
        "swap_total_mib": None, "swap_used_mib": None, "swap_free_mib": None}


# ------------------------------------------------------------------ MPS lock wrapper (B9, B14)


def _lock(tmp_path) -> Path:
    (tmp_path / "locks").mkdir(exist_ok=True)
    return tmp_path / "locks" / ".mps_lock"


def test_mps_session_logs_acquire_and_release_times_and_the_run_conditions(tmp_path):
    lock, records, msgs = _lock(tmp_path), [], []
    with xnet.mps_session(lock, step="dry-run", run=OK_RUN, loadavg=LOAD_LOW, record=records.append,
                          log=msgs.append) as s:
        assert lock.is_dir() and list(lock.iterdir()) == []  # the bare folder of the shared protocol
        assert s.step == "dry-run" and s.waited_s >= 0 and s.held_s is None and s.elapsed_s() >= 0
        assert [r["event"] for r in records] == ["acquire"]
    assert not lock.exists()  # our own lock is released
    assert [r["event"] for r in records] == ["acquire", "release"] and {r["kind"] for r in records} == {"mps_lock"}
    acq, rel = records
    for r in records:
        xrun.check_record(r)
        assert r["step"] == "dry-run" and r["lock"] == "held_by_this_run"
    assert acq["conditions"] == xnet.run_conditions(run=OK_RUN, loadavg=LOAD_LOW)
    assert acq["conditions_before_wait"]["conditions_met"] is True
    assert acq["requested_utc"] <= acq["acquired_utc"] <= rel["released_utc"]
    assert rel["held_s"] >= 0 and rel["acquired_utc"] == acq["acquired_utc"] and rel["lock_intact"] is True
    assert s.released_utc == rel["released_utc"] and s.held_s == rel["held_s"]
    assert _no_path_or_link(records) and _no_path_or_link(msgs)


def test_mps_session_refuses_on_battery_or_in_low_power_mode_without_taking_the_lock(tmp_path):
    lock = _lock(tmp_path)
    for run in (_pmset(BATTERY, GENERAL_HIGH), _pmset(AC, GENERAL_LOW), _pmset(AC, GENERAL_NONE)):
        records = []
        with pytest.raises(xnet.ConditionsRefused) as e:
            with xnet.mps_session(lock, step="train", run=run, loadavg=LOAD_LOW, record=records.append):
                raise AssertionError("must not run")
        assert not lock.exists() and records == [] and _no_path_or_link(str(e.value))
    assert issubclass(xnet.ConditionsRefused, xrun.RunRefused)


def test_conditions_that_fail_after_the_wait_release_our_lock_and_log_the_refusal(tmp_path):
    lock, records = _lock(tmp_path), []
    seq = iter([_pmset(AC, GENERAL_HIGH), _pmset(BATTERY, GENERAL_HIGH)])
    state = {"run": next(seq)}

    def run(cmd, **kw):
        out = state["run"](cmd, **kw)
        if cmd == [xnet.PMSET, "-g"]:
            state["run"] = next(seq, state["run"])
        return out

    with pytest.raises(xnet.ConditionsRefused):
        with xnet.mps_session(lock, step="train", run=run, loadavg=LOAD_LOW, record=records.append):
            raise AssertionError("must not run")
    assert not lock.exists()
    assert [r["event"] for r in records] == ["refused_after_wait"] and records[0]["conditions"]["on_mains"] is False


def test_a_held_lock_is_refused_or_waited_on_and_never_removed(tmp_path):
    lock = _lock(tmp_path)
    os.mkdir(lock)  # another local GPU job holds the shared lock
    before = os.stat(lock)
    msgs, records = [], []
    with pytest.raises(xnet.LockUnavailable) as e:
        with xnet.mps_session(lock, step="train", wait=False, run=OK_RUN, loadavg=LOAD_LOW, record=records.append,
                              log=msgs.append):
            raise AssertionError("must not run")
    assert _no_path_or_link(str(e.value))
    with pytest.raises(xnet.LockUnavailable):
        with xnet.mps_session(lock, step="train", poll_s=0.01, timeout_s=0.05, run=OK_RUN, loadavg=LOAD_LOW,
                              record=records.append, log=msgs.append):
            raise AssertionError("must not run")
    after = os.stat(lock)
    assert lock.is_dir() and (after.st_ino, after.st_dev, after.st_mtime_ns) == (before.st_ino, before.st_dev,
                                                                                  before.st_mtime_ns)
    assert records == [] and msgs and all(_no_path_or_link(m) for m in msgs)
    assert any("waiting for MPS lock" in m for m in msgs)
    # the other job releases its lock: the session waits, then takes and releases its own
    t = threading.Timer(0.15, os.rmdir, args=(lock,))
    t.start()
    with xnet.mps_session(lock, step="train", poll_s=0.01, timeout_s=10, run=OK_RUN, loadavg=LOAD_LOW,
                          record=records.append, log=msgs.append) as s:
        assert lock.is_dir() and os.stat(lock).st_ino is not None
    t.join()
    assert s.waited_s >= 0.1 and records[0]["waited_s"] >= 0.1 and not lock.exists()
    assert issubclass(xnet.LockUnavailable, xrun.RunRefused)


def test_the_shared_mps_lock_is_never_used_by_tests(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("mpslock.mps_lock must not be reached")

    assert xnet.DEFAULT_MPS_LOCK != rule.MPS_LOCK
    assert os.path.realpath(xnet.DEFAULT_MPS_LOCK).startswith(os.path.realpath(tempfile.gettempdir()) + os.sep)
    with monkeypatch.context() as m:  # never monkeypatch.undo(): it would also undo the conftest rails
        m.setattr(mpslock, "mps_lock", never)
        hits = _spy(m)
        for p in (rule.MPS_LOCK, Path(rule.MPS_LOCK), rule.MPS_LOCK + "/", rule.MPS_LOCK.upper()):
            with pytest.raises(xrun.RunRefused):
                with xnet.mps_session(p, step="x", run=OK_RUN, loadavg=LOAD_LOW):
                    raise AssertionError("must not run")
        assert hits == []
    # the default (tests/conftest.py: a temporary path whose folder does not exist) is refused, nothing created
    with pytest.raises(xnet.LockUnavailable):
        with xnet.mps_session(step="x", run=OK_RUN, loadavg=LOAD_LOW):
            raise AssertionError("must not run")
    assert not Path(xnet.DEFAULT_MPS_LOCK).parent.exists()
    src = Path(xnet.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = {getattr(n.func, "attr", None) or getattr(n.func, "id", None) for n in calls}
    assert not names & {"rmdir", "rmtree", "unlink", "removedirs"}  # xnet never removes a lock (mpslock does)
    assert not [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "remove"
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "os"]
    assert "shutil" not in src


def test_a_lock_folder_replaced_while_held_is_left_in_place_and_stops(tmp_path):
    """Check (8): never remove a lock this run did not create. Our folder is removed while held and another job
    creates its lock at the same path: the release leaves that lock in place (now and when the generator of
    mpslock.mps_lock is collected), records lock_intact False and ends in a stop for the author."""
    lock, records, msgs = _lock(tmp_path), [], []
    with pytest.raises(xrun.RunStop) as e:
        with xnet.mps_session(lock, step="train", run=OK_RUN, loadavg=LOAD_LOW, record=records.append,
                              log=msgs.append):
            os.rmdir(lock)
            os.mkdir(lock)  # the lock of another job now
            (lock / "owner").write_text("other job")
            other = os.stat(lock)
    assert e.value.record_fields["reason"] == "mps_lock_not_intact" and _no_path_or_link(str(e.value))
    assert lock.is_dir() and (lock / "owner").read_text() == "other job"
    assert (os.stat(lock).st_ino, os.stat(lock).st_dev) == (other.st_ino, other.st_dev)
    assert [r["event"] for r in records] == ["acquire", "release"] and records[1]["lock_intact"] is False
    assert mpslock.os is os  # the module of mpslock is restored
    gc.collect()
    assert lock.is_dir() and (lock / "owner").is_file()
    assert all(_no_path_or_link(m) for m in msgs) and not any("vanished" in m for m in msgs)


def test_a_lock_folder_removed_while_held_stops_and_an_error_of_the_block_becomes_the_stop(tmp_path):
    lock, records = _lock(tmp_path), []
    with pytest.raises(xrun.RunStop) as e:
        with xnet.mps_session(lock, step="train", run=OK_RUN, loadavg=LOAD_LOW, record=records.append,
                              log=lambda s: None):
            os.rmdir(lock)
            raise RuntimeError("the block failed too")
    assert isinstance(e.value.__cause__, RuntimeError) and not lock.exists()
    assert records[-1]["lock_intact"] is False and mpslock.os is os
    # an intact lock is still released normally after an error of the block
    with pytest.raises(RuntimeError):
        with xnet.mps_session(lock, step="train", run=OK_RUN, loadavg=LOAD_LOW, record=records.append):
            raise RuntimeError("x")
    assert not lock.exists() and records[-1]["lock_intact"] is True


# ------------------------------------------------------------------ XDetector (s7.3) without Ultralytics


def test_inference_settings_are_the_rule_constants():
    assert xnet.PREDICT_SETTINGS == {"conf": 0.001, "iou": 0.7, "max_det": 300, "half": False, "batch": 16}
    assert (xnet.PREDICT_CONF, xnet.PREDICT_IOU, xnet.PREDICT_MAX_DET, xnet.PREDICT_BATCH) == (
        rule_v3.DET_CONF, rule_v3.DET_NMS_IOU, rule_v3.DET_MAX_DET, rule_v3.DET_BATCH)
    assert xnet.PREDICT_HALF is False and xnet.DEFAULT_DEVICE == "mps"


def _weights(tmp_path, data=b"tiny synthetic checkpoint bytes") -> tuple:
    p = tmp_path / "w" / "tiny.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p, xrun.sha256_bytes(data)


def test_xdetector_checks_the_weights_hash_before_loading(tmp_path, monkeypatch):
    loads = []

    def load(path):
        loads.append(path)
        raise AssertionError("loaded")

    monkeypatch.setattr(xnet, "_load_model", load)
    w, sha = _weights(tmp_path)
    with pytest.raises(xnet.WeightsMismatch) as e:
        xnet.XDetector(w, sha256="0" * 64, input_size=64, device="cpu")
    assert loads == [] and _no_path_or_link(str(e.value)) and issubclass(xnet.WeightsMismatch, xrun.RunRefused)
    for bad in ("", "0" * 63, "G" * 64, sha.upper(), None):
        with pytest.raises((ValueError, TypeError)):
            xnet.XDetector(w, sha256=bad, input_size=64, device="cpu")
    with pytest.raises(xrun.RunRefused):
        xnet.XDetector(tmp_path / "missing.pt", sha256=sha, input_size=64, device="cpu")
    for size in (0, -32, 64.5, True):
        with pytest.raises((ValueError, TypeError)):
            xnet.XDetector(w, sha256=sha, input_size=size, device="cpu")
    hits = _spy(monkeypatch)
    with pytest.raises(xrun.ProjectPathRefused):
        xnet.XDetector(xrun.REAL_PROJECT / "weights" / "x.pt", sha256=sha, input_size=64, device="cpu")
    assert hits == [] and loads == []


class _FakeTensor:
    def __init__(self, a):
        self.a = a

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _FakeYOLO:
    """Stands in for ultralytics.YOLO in the unit tests (the real one runs in tests/_xnet_child.py)."""

    def __init__(self, stride=(8.0, 16.0, 32.0), dtype=np.float32, n=3):
        self.task = "detect"
        self.names = {0: "object"}
        self.model = SimpleNamespace(stride=np.array(stride),
                                     yaml={"yaml_file": "some/folder/yolo11s.yaml", "scale": "s", "nc": 1})
        self.calls = []
        self.dtype, self.n = dtype, n

    def predict(self, source, **kw):
        self.calls.append((len(source), kw))
        out = []
        for img in source:
            h, w = img.shape[:2]
            xyxy = np.tile(np.array([1.0, 2.0, 11.0, 12.0], self.dtype), (self.n, 1))
            conf = np.linspace(0.9, 0.1, self.n).astype(self.dtype)
            out.append(SimpleNamespace(boxes=SimpleNamespace(xyxy=_FakeTensor(xyxy), conf=_FakeTensor(conf)),
                                       orig_shape=(h, w)))
        return out


def test_xdetector_predicts_in_batches_of_16_with_the_s7_3_settings_and_returns_float32(tmp_path, monkeypatch):
    fake = _FakeYOLO()
    monkeypatch.setattr(xnet, "_load_model", lambda path: fake)
    w, sha = _weights(tmp_path)
    det = xnet.XDetector(w, sha256=sha, input_size=64, device="cpu", runs_root=tmp_path / "runs")
    imgs = [np.full((64, 64, 3), i, np.uint8) for i in range(35)]
    out = det.predict(imgs)
    assert [n for n, _ in fake.calls] == [16, 16, 3]
    for _, kw in fake.calls:
        assert kw == {"imgsz": 64, "conf": 0.001, "iou": 0.7, "max_det": 300, "half": False, "batch": 16,
                      "device": "cpu", "verbose": False, "save": False, "stream": False,
                      "project": str(tmp_path / "runs"), "name": "predict", "exist_ok": True}
    assert len(out) == 35 and all(isinstance(d, xnet.Detections) for d in out)
    assert all(d.boxes.dtype == np.float32 and d.conf.dtype == np.float32 for d in out)
    assert out[0].boxes.shape == (3, 4) and out[0].conf.shape == (3,)
    assert not (tmp_path / "runs").exists()  # save=False: prediction writes nothing
    info = det.info()
    assert info["weights_sha256"] == sha and info["input_size"] == 64 and info["device"] == "cpu"
    assert info["settings"] == dict(xnet.PREDICT_SETTINGS) and info["stride"] == 32 and _no_path_or_link(info)
    assert info["architecture"] == {"yaml_file": "yolo11s.yaml", "scale": "s"} and info["n_classes"] == 1
    fake.model.yaml = {}
    assert det.architecture() == {"yaml_file": None, "scale": None}
    fake.model.yaml = {"yaml_file": "yolo11s.yaml", "scale": "s"}
    assert det.predict([]) == []
    for bad in ([np.zeros((64, 64, 3), np.float32)], [np.zeros((64, 63, 3), np.uint8)], [np.zeros((64, 64), np.uint8)],
                [np.zeros((32, 32, 3), np.uint8)], [np.zeros((64, 64, 4), np.uint8)]):
        with pytest.raises(ValueError):
            det.predict(bad)
    assert len(fake.calls) == 3


def test_weights_that_change_while_loading_are_refused(tmp_path, monkeypatch):
    """XDetector checks the SHA-256 after loading too: weights replaced during the load are refused."""
    w, sha = _weights(tmp_path)

    def load(path):
        Path(path).write_bytes(b"replaced while loading")
        return SimpleNamespace(task="detect", model=SimpleNamespace(stride=np.array([32.0])), names={0: "vessel"})

    monkeypatch.setattr(xnet, "_load_model", load)
    with pytest.raises(xnet.WeightsMismatch):
        xnet.XDetector(w, sha256=sha, input_size=64, device="cpu")


def test_xdetector_refuses_non_fp32_outputs_and_an_input_size_off_the_stride(tmp_path, monkeypatch):
    w, sha = _weights(tmp_path)
    monkeypatch.setattr(xnet, "_load_model", lambda path: _FakeYOLO(dtype=np.float16))
    det = xnet.XDetector(w, sha256=sha, input_size=64, device="cpu")
    with pytest.raises(RuntimeError):
        det.predict([np.zeros((64, 64, 3), np.uint8)])
    monkeypatch.setattr(xnet, "_load_model", lambda path: _FakeYOLO())
    with pytest.raises(xrun.RunRefused):
        xnet.XDetector(w, sha256=sha, input_size=80, device="cpu")  # 80 is not a multiple of 32: resizing
    for size in (rule_v3.DET_IMGSZ, rule_v3.WINDOW_PX):  # 800 (training cores, row 1) and 896 (rows 2 to 10)
        assert xnet.XDetector(w, sha256=sha, input_size=size, device="cpu").input_size == size


def test_xdetector_detects_windows_through_network_window_only(tmp_path, monkeypatch):
    fake = _FakeYOLO()
    monkeypatch.setattr(xnet, "_load_model", lambda path: fake)
    w, sha = _weights(tmp_path)
    det = xnet.XDetector(w, sha256=sha, input_size=64, device="cpu")
    calls = []
    real = xdetect.network_window

    def spy(vv, vh, y0, x0, size):
        calls.append((y0, x0, size))
        return real(vv, vh, y0, x0, size)

    monkeypatch.setattr(xdetect, "network_window", spy)
    vv = np.full((100, 120), -20.0, np.float32)
    vh = np.full((100, 120), -30.0, np.float32)
    origins = [(0, 0), (-16, 48), (64, 96)]
    wins = xnet.window_inputs(vv, vh, origins, 64)
    assert calls == [(0, 0, 64), (-16, 48, 64), (64, 96, 64)]
    assert all(np.array_equal(a, real(vv, vh, y, x, 64)) for a, (y, x) in zip(wins, origins))
    out = det.detect_windows(vv, vh, origins)
    assert len(out) == 3 and len(calls) == 6 and fake.calls[-1][0] == 3
    tree = ast.parse(Path(xnet.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "classifier_input" not in names and "screens" not in names and "screens" not in imported
    assert "network_window" in names


# ------------------------------------------------------------------ Ultralytics in a child interpreter


def test_ultralytics_imported_under_the_guard_is_offline_and_attempts_no_connection(tmp_path):
    before = _snapshot(USER_SETTINGS)
    r = _run_child("import", tmp_path)
    assert r["version"] == rule_v3.ULTRALYTICS_VERSION
    assert r["online_flag"] is False and r["autoinstall"] is False and r["config_ok"] is True
    assert r["settings_sync"] is False and r["state"] == {"offline": True, "ultralytics_imported": True}
    # without the offline switch, Ultralytics' own online check resolves two hosts: both are intercepted
    assert r["is_online_without_switch"] is False
    assert r["attempts_by_ultralytics"] == ["socket.getaddrinfo", "socket.getaddrinfo"]
    assert r["direct_connect_blocked"] is True and r["guard_active_after"] is False
    # the import itself made no socket call at all; the only events are the three blocked ones above
    assert r["socket_events"] == ["socket.getaddrinfo", "socket.getaddrinfo", "socket.getaddrinfo"]
    assert r["attempts"] == r["socket_events"] and r["refused"] == []
    assert _snapshot(USER_SETTINGS) == before


def test_the_child_interpreter_refuses_network_calls_outside_the_guard_itself(tmp_path):
    """Rails review F8: the child's audit hook does not only record socket events: outside an xnet guard it
    refuses lookups and connections that are not local Unix sockets (inside a guard xnet refuses and records)."""
    r = _run_child("unguarded", tmp_path, timeout=120)
    assert r["results"] == {"lookup": "refused_by_child", "connect": "refused_by_child"}
    assert [tuple(x) for x in r["refused"]] == [("socket.getaddrinfo", "network"), ("socket.connect", "network")]
    assert r["guard_active"] is False


def test_the_png_training_path_and_the_predict_path_feed_the_model_the_same_channel_order(tmp_path):
    r = _run_child("convention", tmp_path)
    assert r["png_equal"] is True  # write_png is lossless and cv2.imread returns the stored array
    assert r["bgr_hyp"] == 0.0  # Ultralytics default: the training loader always reverses the channels
    assert r["train_shape"] == r["pred_shape"] == [3, 64, 64]
    assert r["same_input"] is True and r["train_is_reversed_file_order"] is True
    assert r["channel_means_model"] == r["channel_means_stored"][::-1]
    assert r["n_results"] == [1, 3, 2] and r["dtypes"] == ["float32"]
    assert r["shapes_ok"] and r["max_det_ok"] and r["conf_floor_ok"]
    assert r["torch_dtype"] == "torch.float32" and r["info"]["device"] == "cpu" and r["info"]["stride"] == 32
    assert r["attempts"] == [] and r["socket_events"] == [] and r["refused"] == []
    assert r["runs_files"] == []  # prediction writes nothing under the runs folder


def test_a_tiny_model_trains_one_epoch_offline_and_writes_only_inside_the_temporary_roots(tmp_path):
    before = (_snapshot(USER_SETTINGS), os.path.lexists(ROOT / "runs"), os.path.lexists(Path.home() / "runs"))
    t0 = time.monotonic()
    r = _run_child("train", tmp_path)
    assert time.monotonic() - t0 < 120
    assert r["attempts"] == [] and r["socket_events"] == [] and r["refused"] == []
    store = "proj/cache/xview3_crops"
    assert r["store_before"] == sorted(f"{store}/{p}" for p in ("data.yaml", "images/train/a.png", "images/val/b.png",
                                                                "labels/train/a.txt", "labels/val/b.txt"))
    # Ultralytics adds its label caches next to the label folders of the crop store (open point for stage B)
    assert sorted(set(r["store_after"]) - set(r["store_before"])) == [f"{store}/labels/train.cache",
                                                                     f"{store}/labels/val.cache"]
    runs = "proj/cache/ultralytics_runs/train"
    assert {f"{runs}/weights/best.pt", f"{runs}/weights/last.pt", f"{runs}/args.yaml"} <= set(r["runs_files"])
    assert all(f.startswith(runs + "/") for f in r["runs_files"])
    assert all(f.startswith("proj/cache/ultralytics_config/") for f in r["config_files"])
    # the first training batch has the channel order of the predict path: (g_mean, g_VH, g_VV) = (128, 85, 170)
    assert r["train_batch_shape"][1:] == [3, 64, 64] and r["content_share"] > 0.5 and r["ordered_share"] > 0.95
    assert r["pred_values"] == [[128, 85, 170]]
    after = (_snapshot(USER_SETTINGS), os.path.lexists(ROOT / "runs"), os.path.lexists(Path.home() / "runs"))
    assert after == before and before[1:] == (False, False)


# ------------------------------------------------------------------ gate file list and record kinds


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_xnet.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))


def test_r2a_record_kinds_are_added_and_the_r1_kinds_kept():
    r1 = ("preconditions", "c1", "d_sets", "pass_a_scene", "item7_completion", "member_log", "strip_check", "c2x",
          "pass_b_scene", "item8_completion", "item15", "g1", "verification", "supersede", "stale_reason", "release",
          "disk_pause", "internal_error", "stop")
    assert xrun.RECORD_KINDS[:len(r1)] == r1
    assert xrun.R2A_RECORD_KINDS == xrun.RECORD_KINDS[len(r1):len(r1) + len(xrun.R2A_RECORD_KINDS)]
    assert {"mps_lock", "crops", "detector_prepare", "detector_dry_run", "detector_training", "detector_epoch",
            "infra_restart", "g2", "c_f1", "c10"} == set(xrun.R2A_RECORD_KINDS)
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)


# ------------------------------------------------------------------ D2 and E1: update_log fsyncs around the replace


def test_update_log_fsyncs_the_temporary_file_and_its_folder_before_the_replace(tmp_path, monkeypatch):
    """D2 (code round R2a): the temporary file and its folder are fsynced before os.replace; E1 (author decision
    of 9 Dec 2026, code round R2b): the folder is fsynced again after os.replace, so the rename is durable."""
    log = tmp_path / "logs" / "x_day1_checks.json"
    x_g0x.update_log(log, lambda sec: sec.__setitem__("a", 1))
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        st = os.fstat(fd)
        events.append(("fsync", "dir" if stat.S_ISDIR(st.st_mode) else "file", st.st_ino))
        return real_fsync(fd)

    def replace(src, dst, *a, **k):
        events.append(("replace", os.stat(src).st_ino, Path(dst).name))
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    data = x_g0x.update_log(log, lambda sec: sec.__setitem__("b", 2))
    assert [e[:2] for e in events] == [("fsync", "file"), ("fsync", "dir"), ("replace", events[0][2]),
                                       ("fsync", "dir")]
    assert events[1][2] == events[3][2] == os.stat(log.parent).st_ino and events[2][2] == "x_day1_checks.json"
    on_disk = json.loads(log.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(data)) and on_disk["g0x"]["a"] == 1 and on_disk["g0x"]["b"] == 2
    # no partial file left; the lock file stays beside the log (code round R4a, DEC22 item 11)
    assert sorted(p.name for p in log.parent.iterdir()) == ["x_day1_checks.json",
                                                            "x_day1_checks.json" + x_g0x.LOCK_SUFFIX]


# ------------------------------------------------------------------ B1 and B15: plan_crops validation count


def _scene_cores(k: int, n: int):
    """One scene whose crop set has exactly n crops: n - e object cores and e <= n - e empty cores (all used)."""
    e = n // 2
    kinds = [(1, 1)] * (n - e) + [(0, 0)] * e
    return [(k, 1 + i // 10, 1 + i % 10, a, b) for i, (a, b) in enumerate(kinds)]


@pytest.mark.parametrize("n, n_val", [(5, 1), (15, 2), (25, 3)])
def test_plan_crops_validation_count_is_integer_half_up(n, n_val):
    plan = xdetect.plan_crops(_scene_cores(0, n))
    assert len(plan.train) + len(plan.val) == n and len(plan.val) == n_val == (n + 5) // 10
    assert int(round(0.1 * n)) != n_val or n == 15  # Python's round gives 0 at 5 and 2 at 25 (B1)


def test_plan_crops_keeps_the_one_generator_draw_with_the_half_up_count():
    cores = _scene_cores(0, 5) + _scene_cores(1, 15) + _scene_cores(2, 25)
    plan = xdetect.plan_crops(cores)
    rng = np.random.default_rng(rule_v3.CROP_SEED)  # B15: cap (none here), empties, split on one generator
    obj = [i for i, t in enumerate(cores) if t[3] >= 1]
    empty = [i for i, t in enumerate(cores) if t[4] == 0]
    take = sorted(rng.choice(len(empty), size=min(len(obj), len(empty)), replace=False))
    crops = obj + [empty[t] for t in take]
    val = set()
    for k in (0, 1, 2):
        idx = list(rng.permutation([m for m, i in enumerate(crops) if cores[i][0] == k]))
        val |= {crops[m] for m in idx[: (len(idx) + 5) // 10]}
    assert sorted(plan.val) == sorted(cores[i][:3] for i in val)
    assert [sum(1 for t in plan.val if t[0] == k) for k in (0, 1, 2)] == [1, 2, 3]
    assert sorted(plan.train + plan.val) == sorted(cores[i][:3] for i in crops)
    # other shares: floor(share * n + 1/2) on the decimal value of the share
    for share, n in ((0.25, 6), (0.25, 10), (0.5, 3)):
        p = xdetect.plan_crops(_scene_cores(0, n), val_share=share)
        assert len(p.val) == math.floor(Fraction(str(share)) * n + Fraction(1, 2))
