import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Code round R2b (S-CLS, rail 11): torch and torchvision keep their hub folder (downloaded checkpoints) under
# TORCH_HOME (torch.hub reads XDG_CACHE_HOME only when TORCH_HOME is unset; torchvision reads no other cache
# variable). For the whole session it is a folder inside the session's temporary tree, set here before any
# project module, and so before torch or torchvision, is imported; torch.hub reads it at call time anyway. The S-CLS
# code never asks the hub for its folder (tests/test_xnet_scls.py proves it with refusing stand-ins), so nothing
# is expected there; the folder is not created. The tree is removed when the session ends.
_SESSION_ROOT = Path(tempfile.mkdtemp(prefix="xnet_session_"))
SESSION_TORCH_HOME = _SESSION_ROOT / "torch_home"
os.environ["TORCH_HOME"] = str(SESSION_TORCH_HOME)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _xstandin  # noqa: E402
import x_holds  # noqa: E402
from sarscreen import lsssdd  # noqa: E402
from sarscreen import timing  # noqa: E402
from sarscreen import xnet  # noqa: E402
from sarscreen import xroot  # noqa: E402
from sarscreen import xrun  # noqa: E402
from sarscreen import xtypes  # noqa: E402

# Code round R2a (sarscreen.xnet): the Ultralytics environment of the whole session, set when this file is imported,
# before any test module and so before Ultralytics could be imported anywhere in this process. The tests of code
# rounds R2a and R2b never import it in this process: tests/test_xnet.py and tests/test_x_detector_script.py run
# it in child interpreters (tests/_xnet_child.py) with their own roots. Two version 2.0 tests import it in this
# process, after this environment is set, both through timing.environment_info (which imports numpy, scipy, cv2,
# torch and ultralytics to log their versions): tests/test_screens_pipeline.py (timing.run_session) and
# tests/test_lsssdd.py::test_day1_landmask_and_g1_dry_run (day1_cfar_g1.main); tests/test_lsssdd.py::
# test_ultralytics_import_is_offline_under_the_rails imports it in a child interpreter as well. YOLO_OFFLINE "true",
# YOLO_AUTOINSTALL "false", ULTRALYTICS_API_KEY removed, and YOLO_CONFIG_DIR and MPLCONFIGDIR in a fresh temporary
# folder that holds the offline settings file (sync and integrations off, runs in the same temporary tree). The
# folder is removed when the session ends. Every test sees xrun.DEFAULT_ULTRALYTICS_CONFIG = this folder.
SESSION_ULTRALYTICS_CONFIG = _SESSION_ROOT.joinpath(*xrun.ULTRALYTICS_CONFIG_REL.split("/"))
SESSION_ULTRALYTICS_RUNS = _SESSION_ROOT.joinpath(*xrun.ULTRALYTICS_RUNS_REL.split("/"))
xnet.offline_env(SESSION_ULTRALYTICS_CONFIG, runs_root=SESSION_ULTRALYTICS_RUNS)

# Rail 9 (every test inside the socket guard; fixer round 1 of code round R2a, rails review F3): one
# xnet.network_guard is active from the import of this file (so collection is covered too) to the end of the
# session. It admits the loopback interface only (the downloader tests talk to a local server on 127.0.0.1);
# every other lookup, connection, send or bind and every network program raises NetworkBlocked. It is marked as
# the test rail, so xnet.guard_active() does not count it, and a guard of the tools inside it still refuses
# loopback as well. Child interpreters install their own guards (tests/_xnet_child.py).
_NETWORK_RAIL_CM = xnet.network_guard(allow_loopback=True, rail=True)
NETWORK_RAIL = _NETWORK_RAIL_CM.__enter__()

# Code round R8a (DEC32 item 2; DEC33 item 3; R8A_SHEET.md section 2): the stand-in for the real machine
# (tests/_xstandin.py). Its audit hook is added after the network rail's, so a network program is still NetworkBlocked
# first. From here (collection too) to pytest_unconfigure every other program start but Python, /bin/zsh (the README
# blocks) and cp is refused (StandInRefused, an OSError) and recorded; a test with a record fails at its teardown, and
# a record made after the last test fails the run. Python children start through _xstandin.run_child. Fixer F (review
# findings V1 to V3, V5; stricter than the sheet): a Python start that is not run_child's outside the named exceptions,
# a /bin/zsh start that names a machine reader, a fork, and (wrapped here, at once or right after its import, since it
# raises no audit event) every start through multiprocessing.util.spawnv_passfds are refused and recorded as well.
sys.addaudithook(_xstandin.parent_hook)
_xstandin.ACTIVE = True
_xstandin.guard_multiprocessing()


def pytest_unconfigure(config):
    _xstandin.ACTIVE = False
    _NETWORK_RAIL_CM.__exit__(None, None, None)
    shutil.rmtree(_SESSION_ROOT, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _standin_for_the_real_machine():
    """DEC32 item 2, DEC33 item 3 (R8A_SHEET.md section 2): for the whole session, set up before every module fixture
    (the worlds built once per file need it), the machine is the synthetic one: xrun.macos_build answers the fixed R7
    text (a test that passes its own ``run`` keeps it), timing._cmd is the stub of tests/_xstandin.py, platform never
    starts a program (platform, processor, architecture; its uname cache reset) and os.getloadavg is (1.0, 1.0, 1.0)
    (a test that sets its own still wins). Its teardown fails the run if anything was refused after the last test's
    check (module fixture teardowns)."""
    with pytest.MonkeyPatch.context() as mp:
        for obj, name, value in (*_xstandin.module_fixes(xrun), *_xstandin.module_fixes(timing),
                                 *_xstandin.machine_fixes()):
            mp.setattr(obj, name, value)
        yield
    _xstandin.check_record("after the last test (module fixture teardowns)")


@pytest.fixture(autouse=True)
def _standin_record_is_empty():
    """DEC32 item 2 (the test that fails if any test reaches the real sw_vers), for every refused program: an error at
    this test's teardown if the stand-in refused a program while it ran (also when the code under test swallowed the
    refusal) or after the previous check."""
    yield
    _xstandin.check_record("in this test or since the previous test's check")


@pytest.fixture(autouse=True)
def _inside_the_network_rail():
    """The session guard is active when every test starts and when it ends."""
    if NETWORK_RAIL not in xnet._ACTIVE:
        raise AssertionError("the session network guard of tests/conftest.py is not active")
    yield
    if NETWORK_RAIL not in xnet._ACTIVE:
        raise AssertionError("a test removed the session network guard of tests/conftest.py")

# Gate report records (tests/_gateplugin.py): the s15 markers as testcase properties and the collection
# counts as testsuite properties, both checked by xroot.junit_status.
from _gateplugin import gate_collection_record, pytest_collection_modifyitems, pytest_deselected  # noqa: E402,F401

# The shared data classes are the project module src/sarscreen/xtypes.py (xview3_dev/INTERFACES.md
# section 3); no test may stand in for it.
_XTYPES_FILE = (ROOT / "src" / "sarscreen" / "xtypes.py").resolve()
if Path(getattr(xtypes, "__file__", "") or "").resolve() != _XTYPES_FILE:
    raise ImportError("sarscreen.xtypes is not src/sarscreen/xtypes.py: test stand-ins are not allowed")

# Data-blindness rail: the test suite must never list, open or stat anything in the real dataset folder.
# Paths are compared as strings (os.path.abspath and normpath do not touch the file system).
_REAL_DATA = os.path.normpath(os.path.abspath(str(lsssdd.DEFAULT_ROOT)))


def _is_real_data(path) -> bool:
    a = os.path.normpath(os.path.abspath(os.fspath(path)))
    return a == _REAL_DATA or a.startswith(_REAL_DATA + os.sep)


@pytest.fixture(autouse=True)
def _never_touch_the_real_dataset(monkeypatch, tmp_path_factory):
    """Every script's --root default becomes a non-existent temporary path, and lsssdd.discover refuses
    the real dataset folder, so no test can reach it even if a script's argument checks change."""
    monkeypatch.setattr(lsssdd, "DEFAULT_ROOT", tmp_path_factory.getbasetemp() / "no_real_data" / "LS-SSDD")
    original = lsssdd.discover

    def guarded(root=None, *args, **kwargs):
        root = lsssdd.DEFAULT_ROOT if root is None else root
        if _is_real_data(root):
            raise AssertionError("tests must never touch the real LS-SSDD folder")
        return original(root, *args, **kwargs)

    monkeypatch.setattr(lsssdd, "discover", guarded)


@pytest.fixture(autouse=True)
def _never_touch_real_xview3(monkeypatch, tmp_path_factory):
    """Rule section 15 test (19): every xView3 data root defaults to a non-existent temporary folder."""
    monkeypatch.setattr(xroot, "DEFAULT_DATA_ROOT", tmp_path_factory.getbasetemp() / "no_real_data" / "xview3")


@pytest.fixture(autouse=True)
def _never_touch_real_logs(monkeypatch, tmp_path_factory):
    """Author decision R2 (2) of 8 Dec 2026: the default G0-X logs (logs/x_day1_checks.json and
    logs/x_phase2_checks.json) are where the holds are read from, so every test gets its own fresh
    temporary folder in their place (x_holds.DEFAULT_LOG_ROOT, read at call time). While a test runs,
    x_holds.guard_log refuses any G0-X log path under the project's logs folder before any file-system
    call, so no test reads or writes the real logs."""
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", tmp_path_factory.mktemp("g0x_default_logs"))


@pytest.fixture(autouse=True)
def _never_touch_real_phase1_outputs(monkeypatch, tmp_path_factory):
    """Code round R1 of the phase-1 plan (critique M2): every default output folder of the phase-1 tools (the
    cache root cache/xview3, the quicklook folder, the crop store, the detector cache, weights/ and the
    Ultralytics runs folder) and the Trash of the supersede protocol become folders of a fresh temporary tree
    laid out like the project, for every test (the sarscreen.xrun accessors read them at call time). Code round
    R4a of the phase-2 plan (P2-04): the four phase-2 roots of xrun.DEFAULT_ROOTS (the T caches cache/xview3_t,
    the D fine cells cache/xview3_dcells, the T labels cache/xview3_tlabels and results/xview3) are redirected by
    the same loop, and the sarscreen.xp2run accessors also refuse a project path themselves. The
    Ultralytics config folder is the session one prepared above (code round R2a), and YOLO_CONFIG_DIR points to
    it. The MPS lock of sarscreen.xnet (code round R2a) defaults to a temporary path whose folder does not exist,
    so a test that forgot its own lock path is refused and the shared lock is never reached. While a test runs,
    every sarscreen.xrun writer and reader refuses a path in the project folder or the user's Trash before any
    file-system call (xrun.guard_path); the phase-1 log sits behind the x_holds rail above. Code round R8b (DEC35):
    the Trash defaults of scripts/x_g0x.py and scripts/x_download.py, read at call time, are redirected too, so a
    command run without --trash-dir never reaches the user's Trash."""
    base = tmp_path_factory.mktemp("phase1_roots")
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        monkeypatch.setattr(xrun, attr, base.joinpath(*rel.split("/")))
    monkeypatch.setattr(xrun, "DEFAULT_ULTRALYTICS_CONFIG", SESSION_ULTRALYTICS_CONFIG)
    monkeypatch.setattr(xrun, "DEFAULT_TRASH", base / "Trash")
    for name in ("x_g0x", "x_download"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "DEFAULT_TRASH", base / "Trash")
    monkeypatch.setattr(xrun, "FREE_DISK_READER", None)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(SESSION_ULTRALYTICS_CONFIG))
    monkeypatch.setattr(xnet, "DEFAULT_MPS_LOCK", str(base / "no_mps_lock_folder" / ".mps_lock"))


def _refusing(what: str):
    def refuse(*args, **kwargs):
        raise AssertionError(f"a test reached the default {what}: tests pass their own stand-in")
    return refuse


@pytest.fixture(autouse=True)
def _detector_defaults_refuse(monkeypatch):
    """Code round R2a stage C (scripts/x_detector.py): in every test the detector driver's device is the CPU
    and its default trainer, detector factory and B9 command runner refuse, as does the model loader of
    x_phase1 verify --stage learning, so a test that forgot its stand-in never trains, loads a model or runs
    pmset and sysctl in this process (the real trainer runs only in child interpreters with their own roots)."""
    det = sys.modules.get("x_detector")
    if det is not None:
        monkeypatch.setattr(det, "DEVICE", "cpu")
        monkeypatch.setattr(det, "ENGINE", _refusing("trainer"))
        monkeypatch.setattr(det, "DETECTOR_FACTORY", _refusing("detector factory"))
        monkeypatch.setattr(det, "COND_RUN", _refusing("B9 command runner"))
    drv = sys.modules.get("x_phase1")
    if drv is not None and hasattr(drv, "LEARNING_MODEL_LOADER"):
        monkeypatch.setattr(drv, "LEARNING_MODEL_LOADER", _refusing("model loader"))
    if drv is not None and hasattr(drv, "SCLS_LOADER"):  # code round R2b stage C: the S-CLS checks of verify
        monkeypatch.setattr(drv, "SCLS_LOADER", _refusing("S-CLS model loader"))


@pytest.fixture(autouse=True)
def _scls_defaults_refuse(monkeypatch):
    """Code round R2b stage B (scripts/x_scls.py): in every test the S-CLS driver's device is the CPU and its
    default backbone loader, weights loader and B9 command runner refuse, so a test that forgot its stand-in
    never loads a released checkpoint or runs pmset and sysctl in this process."""
    scls = sys.modules.get("x_scls")
    if scls is not None:
        monkeypatch.setattr(scls, "DEVICE", "cpu")
        monkeypatch.setattr(scls, "MODEL_LOADER", _refusing("S-CLS backbone loader"))
        monkeypatch.setattr(scls, "WEIGHTS_LOADER", _refusing("S-CLS weights loader"))
        monkeypatch.setattr(scls, "COND_RUN", _refusing("B9 command runner"))


@pytest.fixture(autouse=True)
def _learned_step_defaults_refuse(monkeypatch):
    """Code round R5 (scripts/x_phase2.py: scls-t, detect-t, sdet-t and the lock check of rerun): in every test the
    phase-2 driver's device is the CPU and its default S-CLS weights loader, detector factory and B9 command runner
    refuse, so a test that forgot its stand-in never loads a network or runs pmset in this process."""
    drv = sys.modules.get("x_phase2")
    if drv is not None:
        monkeypatch.setattr(drv, "DEVICE", "cpu")
        monkeypatch.setattr(drv, "WEIGHTS_LOADER", _refusing("S-CLS weights loader"))
        monkeypatch.setattr(drv, "DETECTOR_FACTORY", _refusing("detector factory"))
        monkeypatch.setattr(drv, "COND_RUN", _refusing("B9 command runner"))


@pytest.fixture(autouse=True)
def _timing_hooks_refuse(monkeypatch):
    """Code round R7 (scripts/x_timing.py): in every test its readers of the machine's load, clock, sleep, thread
    counts, NNPACK switch and MPS sync refuse, so a test that forgot its stand-in never sleeps, reads the load or
    imports torch. Its ps commands run through xp2run.SYSTEM_RUN, which refuses already; sarscreen.timing itself is
    left as it is but for its _cmd, the stub of the session stand-in above (scripts/day1_cfar_g1.py and
    scripts/benchmark_screen_cost.py call it in tests/test_lsssdd.py)."""
    tim = sys.modules.get("x_timing")
    if tim is not None:
        for hook in ("LOADAVG", "SLEEP", "CLOCK", "SET_THREADS", "THREADS", "NNPACK_OFF", "SYNC"):
            monkeypatch.setattr(tim, hook, _refusing(f"x_timing.{hook}"))


@pytest.fixture(autouse=True)
def _report_plotter_off(monkeypatch):
    """Code round R8b (scripts/x_report.py; DEC35 item 16): in every test the report has no plotter, so ``figures``
    takes the way of a machine without matplotlib (QE2 (b)) and no test loads matplotlib or starts its font helpers in
    this process; the one child test of the real plotter runs in its own interpreter."""
    rep = sys.modules.get("x_report")
    if rep is not None:
        monkeypatch.setattr(rep, "PLOTTER", None)


# Code round R4a (DEC21 decision 6, DEC22 item 9): the synthetic machine of every test, the s8.9 timing machine with
# pmset reporting powermode 2. sarscreen.xp2run reads pmset -g and five sysctl keys through one injected runner. The
# values live in tests/_xstandin.py since code round R8a (DEC33 item 3), so a child gets them without this file.
from _xstandin import SYNTHETIC_PMSET_OUTPUT, SYNTHETIC_SYSCTL  # noqa: E402


def _synthetic_system(mod):
    """A system runner (argv) -> (return code, stdout) that answers pmset -g and the five sysctl keys of the
    synthetic machine and refuses every other command."""
    def run(argv):
        argv = list(argv)
        if argv == [mod.PMSET, "-g"]:
            return 0, SYNTHETIC_PMSET_OUTPUT
        if len(argv) == 3 and argv[:2] == [mod.SYSCTL, "-n"] and argv[2] in SYNTHETIC_SYSCTL:
            return 0, SYNTHETIC_SYSCTL[argv[2]] + "\n"
        raise AssertionError(f"a test asked the synthetic system runner for {argv!r}: tests pass their own stand-in")
    return run


@pytest.fixture(autouse=True)
def _phase2_defaults(monkeypatch):
    """Code round R4a (DEC21 decision 6, DEC22 item 9): every phase-2 run record carries the raw pmset powermode
    value, read by sarscreen.xp2run through its injected runner (xp2run.SYSTEM_RUN). In every test that runner is
    the synthetic one above, so no test runs pmset or sysctl in this process; xp2run refuses the real runner by
    itself while a test runs (RuntimeError when SYSTEM_RUN is None and no runner is passed)."""
    p2 = sys.modules.get("sarscreen.xp2run")
    if p2 is not None:
        monkeypatch.setattr(p2, "SYSTEM_RUN", _synthetic_system(p2))


@pytest.fixture(autouse=True)
def _real_xtypes_only():
    """sys.modules["sarscreen.xtypes"] stays the project module before and after every test."""
    if sys.modules.get("sarscreen.xtypes") is not xtypes:
        raise AssertionError("sarscreen.xtypes was replaced before this test: stand-ins are not allowed")
    yield
    if sys.modules.get("sarscreen.xtypes") is not xtypes:
        raise AssertionError("sarscreen.xtypes was replaced during this test: stand-ins are not allowed")
