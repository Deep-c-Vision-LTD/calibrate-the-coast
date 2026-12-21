"""The stand-in for the real machine in the tests (code round R8a: DEC32 item 2; DEC33 item 3; R8A_SHEET.md section 2).

Standard library only, and no project module is imported here, so a child interpreter loads nothing of the project
through it. tests/conftest.py and the test files that start a Python child import it; run as a script, it is the
runner of those children.

* The synthetic machine: the fixed R7 sw_vers text and its runner (the build of rule s8.9; moved here from
  tests/test_x_timing_script.py), the pmset and sysctl values of code round R4a (moved here from tests/conftest.py),
  the stub of sarscreen.timing._cmd, the platform fixes (platform never starts uname -p or file -b) and the load.
* The refusal: an audit hook that refuses every program start but the allowed ones, by raising StandInRefused (an
  OSError, so library code that handles a missing program carries on), and records it. In the test process
  (parent_hook, added by tests/conftest.py after the network rail's hook; on from conftest's import, so collection
  too, to pytest_unconfigure) a test with a record fails at its teardown (check_record) and a record after the last
  test fails the run. Allowed there, each record entry named:
  - Python as run_child's runner (argv[1:4] == ['-I', '-B', RUNNER]), or in a test of LAUNCH_ALLOWED (the named
    exceptions, by PYTEST_CURRENT_TEST); else '<base name> without run_child' (review finding V3; stricter than the
    sheet, which allows sys.executable whatever it runs);
  - /bin/zsh for the README blocks (looser than DEC32 item 2, which names only Python children; DEC33 item 3), unless
    its argv names a machine reader as a word (readers_in): 'zsh <readers>' (review finding V1; stricter than the
    sheet);
  - cp and /bin/cp (one older test; looser than DEC32 item 2);
  - any other program: its base name; os.fork and os.forkpty: 'fork' (review finding V2: os.spawnv and fork+exec
    start their program in the fork, whose record is not this one); every start through
    multiprocessing.util.spawnv_passfds: 'multiprocessing' (review finding V5; it raises no audit event, so
    tests/conftest.py wraps it at its import, guard_multiprocessing; a Python child started that way has no stand-in).
* The children: run_child([<-c CODE | -m MOD | SCRIPT>, args...], library_helpers_ok=False, **kwargs) runs
  ``sys.executable -I -B <this file> --record <file> [--library-helpers-ok] <same args>``. The runner installs the
  stand-in before the target and runs the target as __main__; run_child then reads the record, removes it and fails
  on a refused program (before check_returncode() when the caller passes check=True: review finding V6). In a child
  (install) only Python is allowed, also through multiprocessing.util.spawnv_passfds (wrapped right after the child
  itself imports it), and each such start is listed as python-grandchild (a grandchild runs without the stand-in); a
  fork that starts a program is refused there, in the fork, through the record handle. With library_helpers_ok (only
  where the child loads torch or Ultralytics or plots with matplotlib, DEC35 item 16) the four library helpers sw_vers,
  sysctl, system_profiler and fc-list are still refused, but listed (a StandInListed warning and ``standin_listed`` of
  the result), not failing.

Not seen: what a /bin/zsh block starts beyond the words of its argv (a reader's name built at run time or spelled
through shell quoting, escapes or a glob, or one that a program of the block starts; the README scan of
tests/test_xrun.py pins the blocks that tests run and the number of "/bin/zsh" constants per tests file); inside a test
of LAUNCH_ALLOWED, a Python start that is not run_child's through any route (the run-time allowance is per test
function; the launch scan of tests/test_xrun.py pins each launch site by file and function, but it does not see a launch
through a parameter or a default); what a Python grandchild starts; a start that raises no audit event other than
through spawnv_passfds (_posixsubprocess.fork_exec called directly).
"""

import os
import sys
from types import SimpleNamespace

#: the fixed R7 text of sw_vers (tests/test_x_timing_script.py of code round R7): the macOS build of rule s8.9
SW_VERS = "ProductName:\t\tmacOS\nProductVersion:\t\t27.2.1\nBuildVersion:\t\t26B131\n"
# Code round R4a (DEC21 decision 6, DEC22 item 9): the synthetic machine of every test, the s8.9 timing machine with
# pmset reporting powermode 2. sarscreen.xp2run reads pmset -g and five sysctl keys through one injected runner.
SYNTHETIC_PMSET_OUTPUT = ("System-wide power settings:\nCurrently in use:\n standby              1\n"
                          " powermode            2\n")
SYNTHETIC_SYSCTL = {"machdep.cpu.brand_string": "Apple M4 Pro", "hw.ncpu": "14", "hw.perflevel0.physicalcpu": "10",
                    "hw.perflevel1.physicalcpu": "4", "hw.memsize": str(48 << 30)}
POWER_SOURCE = "Now drawing from 'AC Power'"
PLATFORM = "macOS-27.2.1-arm64-arm-64bit"
PROCESSOR = "arm"
LOAD = (1.0, 1.0, 1.0)
#: the answer of timing._cmd for any command outside the table: _cmd's own fallback form
CMD_FALLBACK = "unavailable: StandInRefused"
#: the helpers that torch and Ultralytics start themselves, and matplotlib (fc-list and system_profiler) when it builds
#: its font cache: refused in every child, listed (not failing) only with library_helpers_ok (DEC33 item 3; DEC35 item
#: 16)
LIBRARY_HELPERS = frozenset({"sw_vers", "sysctl", "system_profiler", "fc-list"})
#: the audit events of a program start (as xnet._PROCESS_EVENTS)
PROGRAM_EVENTS = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn"})
#: the audit events of a fork, refused in the test process (review finding V2): os.spawnv and fork+exec start their
#: program in the fork, where the hook refuses it but records it in the fork's copy of RECORD
FORK_EVENTS = frozenset({"os.fork", "os.forkpty"})
PYTHON = frozenset({sys.executable, os.path.realpath(sys.executable)})
ZSH = "/bin/zsh"
#: the programs a test may start in the test process (looser than DEC32 item 2: /bin/zsh and cp; DEC33 item 3)
TEST_PROGRAMS = PYTHON | {ZSH, "cp", "/bin/cp"}
#: the 13 machine readers of DEC33 item 3: no README block that a test runs names one, and a /bin/zsh start whose
#: argv names one is refused (review finding V1; stricter than the sheet)
MACHINE_READERS = frozenset({"pmset", "sysctl", "sw_vers", "ps", "top", "ioreg", "system_profiler", "tmutil",
                             "caffeinate", "df", "stat", "diskutil", "uname"})
RUNNER = os.path.abspath(__file__)
#: the launches of a Python child that do not go through run_child, each with its reason (sheet section 2), by (file,
#: function); pinned by the launch scan of tests/test_xrun.py
LAUNCH_EXCEPTIONS = {
    ("_xstandin.py", "run_child"): "run_child itself",
    ("test_xnet.py", "test_the_network_guard_blocks_every_connection_and_lookup_and_records_it"):
        "-m pip --version under the network guard: the network rail refuses it before it starts",
    ("test_xp2run.py", "test_importing_this_file_stays_light"): "an import-light sys.modules check",
    ("test_xp2run.py", "test_xp2run_imports_from_src_alone_without_the_script_side"):
        "an import-light sys.modules check",
    ("test_xroot.py", "_run_pytest"): "a nested -m pytest on a synthetic project whose own conftest imports only "
                                      "_gateplugin, so it runs without the stand-in; its tests start no program",
    ("test_xroot.py", "test_production_modules_import_in_an_isolated_interpreter"):
        "a bare interpreter by design: no conftest, no test helper",
    ("test_xrun.py", "test_xrun_imports_from_src_alone_in_an_isolated_interpreter"):
        "an import-light sys.modules check by design: no conftest, no test helper",
}
#: the test functions that call an exception keyed by a helper (by AST; the launch scan of tests/test_xrun.py checks it)
HELPER_CALLERS = {
    ("test_xroot.py", "_run_pytest"): frozenset({"test_s15_19_f_gate_plugin_end_to_end_with_real_pytest_runs"})}
#: exceptions that need no run-time allowance: the launch is refused by the network rail's hook (added first) before
#: parent_hook sees it (recheck W)
NOT_AT_RUN_TIME = frozenset({
    ("test_xnet.py", "test_the_network_guard_blocks_every_connection_and_lookup_and_records_it")})
#: the tests in which parent_hook allows a Python start that is not run_child's (review finding V3): the exceptions
#: keyed by a test function and the callers of those keyed by a helper, less NOT_AT_RUN_TIME; run_child's entry needs
#: none (its argv carries the runner)
LAUNCH_ALLOWED = frozenset(({k for k in LAUNCH_EXCEPTIONS if k[1].startswith("test")}
                            | {(f, t) for (f, _), tests in HELPER_CALLERS.items() for t in tests}) - NOT_AT_RUN_TIME)
#: the module flag of the test process's hook: on from tests/conftest.py's import to pytest_unconfigure
ACTIVE = False
#: what was refused in the test process (base names, 'zsh <readers>', '<base name> without run_child', 'fork',
#: 'multiprocessing'), read and cleared by check_record
RECORD: list = []
#: the note function of a child's record (set by install; None in the test process): spawnv_passfds_of notes through it
NOTE = None


class StandInRefused(OSError):
    """A program start that the stand-in for the real machine refuses (DEC32 item 2; DEC33 item 3)."""


class StandInListed(UserWarning):
    """A child's library helper or Python grandchild, listed instead of failing the test (DEC33 item 3)."""


def standin_sw_vers(argv, **kw):
    """The sw_vers runner of xrun.macos_build: the fixed R7 text, whatever it is asked."""
    return SimpleNamespace(returncode=0, stdout=SW_VERS, stderr="")


def macos_build_of(real):
    """xrun.macos_build answered by standin_sw_vers, unless the caller passes its own ``run`` (which it keeps)."""
    def standin_macos_build(*, run=None):
        return real(run=run or standin_sw_vers)
    standin_macos_build.__wrapped__ = real
    return standin_macos_build


def standin_cmd(args):
    """sarscreen.timing._cmd of the synthetic machine: never raises and records nothing; the answers of the table
    (the four commands of timing.environment_info), else _cmd's own fallback text."""
    args = list(args) if isinstance(args, (list, tuple)) else []
    if len(args) == 3 and args[:2] == ["sysctl", "-n"] and args[2] in ("machdep.cpu.brand_string", "hw.memsize"):
        return SYNTHETIC_SYSCTL[args[2]]
    if args == ["pmset", "-g", "ps"]:
        return POWER_SOURCE
    if args == ["pmset", "-g"]:
        return SYNTHETIC_PMSET_OUTPUT.strip()
    return CMD_FALLBACK


def standin_platform(aliased=False, terse=False):
    return PLATFORM


PROCESSOR_GET = classmethod(lambda cls: PROCESSOR)  # platform._Processor.get: processor() and unpacking uname()


def standin_syscmd_file(target, default=""):
    """platform._syscmd_file: its ``default`` (architecture() then gives its own fallback), never ``file -b``."""
    return default


def standin_loadavg():
    return LOAD


def machine_fixes() -> tuple:
    """(object, name, stand-in) of the standard library: platform never starts a program, and the load is fixed.
    _uname_cache is reset, so a uname result cached before (with its processor) is not kept."""
    import platform
    return ((platform, "platform", standin_platform), (platform._Processor, "get", PROCESSOR_GET),
            (platform, "_syscmd_file", standin_syscmd_file), (platform, "_uname_cache", None),
            (os, "getloadavg", standin_loadavg))


def spawnv_passfds_of(real):
    """multiprocessing.util.spawnv_passfds, which starts a process through _posixsubprocess.fork_exec and so raises no
    audit event (review finding V5). In a child (NOTE set by install) a Python path is noted as python-grandchild and
    started, any other path is noted refused and refused; in the test process, while ACTIVE, every start is recorded
    as 'multiprocessing' and refused (a Python child started this way would run without the stand-in)."""
    def standin_spawnv_passfds(path, args, passfds):
        program = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
        if NOTE is not None:
            if program in PYTHON:
                NOTE("python-grandchild", program)
                return real(path, args, passfds)
            NOTE("refused", program)
            raise _refused(os.path.basename(program) or "?")
        if ACTIVE:
            RECORD.append("multiprocessing")
            raise _refused(f"multiprocessing ({os.path.basename(program) or '?'})")
        return real(path, args, passfds)
    standin_spawnv_passfds.__wrapped__ = real
    return standin_spawnv_passfds


def module_fixes(module) -> tuple:
    """(object, name, stand-in) of sarscreen.xrun (macos_build), sarscreen.timing (_cmd) and multiprocessing.util
    (spawnv_passfds); none for another."""
    if module.__name__ == "sarscreen.xrun":
        return ((module, "macos_build", macos_build_of(module.macos_build)),)
    if module.__name__ == "sarscreen.timing":
        return ((module, "_cmd", standin_cmd),)
    if module.__name__ == "multiprocessing.util":
        return ((module, "spawnv_passfds", spawnv_passfds_of(module.spawnv_passfds)),)
    return ()


def program_of(event, args) -> str:
    """The program of an audited start: the executable of subprocess.Popen, the path of os.exec and os.posix_spawn,
    the second argument of os.spawn (the first is its mode) and the shell of os.system."""
    if event == "os.system":
        return "/bin/sh"
    a = (args[1] if len(args) > 1 else None) if event == "os.spawn" else (args[0] if args else None)
    return os.fsdecode(a) if isinstance(a, (str, bytes, os.PathLike)) else ""


def argv_of(event, args) -> list:
    """The argv of an audited start: the second argument of subprocess.Popen, os.exec and os.posix_spawn, the third of
    os.spawn; none for os.system (its command runs through /bin/sh, which is refused) or an argv of another type."""
    i = {"subprocess.Popen": 1, "os.exec": 1, "os.posix_spawn": 1, "os.spawn": 2}.get(event)
    a = args[i] if i is not None and len(args) > i else None
    return list(a) if isinstance(a, (list, tuple)) else []


def readers_in(argv) -> list:
    """The machine readers named as a word of argv's strings, sorted (the last part of a path counts:
    /usr/sbin/sysctl) in any letter case (the default macOS volume ignores case; recheck W); a single string is one
    argument (the word rule of the README scan; review finding V1)."""
    import re  # loaded at every interpreter start anyway; imported here so that this module adds nothing to a child
    argv = [argv] if isinstance(argv, (str, bytes, os.PathLike)) else argv
    text = " ".join(os.fsdecode(a) for a in argv if isinstance(a, (str, bytes, os.PathLike)))
    return sorted({w.lower() for w in re.findall(r"[A-Za-z_][\w.-]*", text)} & MACHINE_READERS)


def current_test():
    """(file base name, test function without its parameters) of the running test, from PYTEST_CURRENT_TEST (read
    only; pytest sets it for each test's setup, call and teardown), else None (outside a test, e.g. at collection)."""
    nodeid = (os.environ.get("PYTEST_CURRENT_TEST") or "").rsplit(" (", 1)[0]
    path, sep, rest = nodeid.partition("::")
    return (os.path.basename(path), rest.split("[", 1)[0].rsplit("::", 1)[-1]) if sep else None


def _refused(what: str) -> StandInRefused:
    return StandInRefused(f"the stand-in for the real machine refuses {what} in the tests (DEC32 item 2; DEC33 item 3)")


def parent_hook(event, args):
    """The audit hook of the test process (tests/conftest.py adds it after the network rail's hook): while ACTIVE, a
    fork is recorded as 'fork' (review finding V2), a start of a program outside TEST_PROGRAMS by its base name, a
    /bin/zsh start whose argv names a machine reader as 'zsh <readers>' (V1) and a Python start that is not
    run_child's runner, outside a test of LAUNCH_ALLOWED, as '<base name> without run_child' (V3); each is refused.
    V1 to V3 are stricter than the sheet."""
    if not ACTIVE:
        return
    if event in FORK_EVENTS:
        RECORD.append("fork")
        raise _refused(event)
    if event not in PROGRAM_EVENTS:
        return
    program, argv = program_of(event, args), argv_of(event, args)
    name = os.path.basename(program) or "?"
    if program not in TEST_PROGRAMS:
        what = name
    elif program == ZSH and readers_in(argv):
        what = "zsh " + ",".join(readers_in(argv))
    elif program in PYTHON and argv[1:4] != ["-I", "-B", RUNNER] and current_test() not in LAUNCH_ALLOWED:
        what = f"{name} without run_child"
    else:
        return
    RECORD.append(what)
    raise _refused(what)


def check_record(where: str) -> None:
    """The test of DEC32 item 2 that fails if any test reaches the real sw_vers, for every refused program: an
    AssertionError when the record is not empty (also when the code under test swallowed the refusal); the record is
    cleared, so the next test starts clean."""
    if RECORD:
        got = list(RECORD)
        RECORD.clear()
        raise AssertionError(f"the stand-in for the real machine refused {got} {where}: a test starts no program but "
                             "Python through run_child (or in a named exception), /bin/zsh naming no machine reader "
                             "and cp, and forks nothing (DEC32 item 2; DEC33 item 3)")


class _AfterImport:
    """A sys.meta_path finder that imports nothing: only when one of ``names`` is imported (in a child: sarscreen.xrun,
    sarscreen.timing and multiprocessing.util; in the test process: multiprocessing.util), the module's own loader
    runs it and module_fixes are then put in."""

    def __init__(self, names):
        self.names = frozenset(names)

    def find_spec(self, name, path=None, target=None):
        if name not in self.names:
            return None
        for finder in sys.meta_path:
            spec = None if finder is self else getattr(finder, "find_spec", lambda *a: None)(name, path, target)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                real = spec.loader.exec_module

                def exec_module(module, real=real):
                    real(module)
                    for obj, attr, value in module_fixes(module):
                        setattr(obj, attr, value)
                spec.loader.exec_module = exec_module  # on this module's own loader object only
                return spec
            if spec is not None:
                return spec
        return None


def guard_multiprocessing(modules=None, meta_path=None):
    """The test process (tests/conftest.py at its import; review finding V5): multiprocessing.util.spawnv_passfds is
    wrapped at once if multiprocessing.util is imported, else right after its import (a finder in front of
    sys.meta_path). ``modules`` and ``meta_path`` default to sys.modules and sys.meta_path."""
    modules = sys.modules if modules is None else modules
    meta_path = sys.meta_path if meta_path is None else meta_path
    if "multiprocessing.util" in modules:
        for obj, attr, value in module_fixes(modules["multiprocessing.util"]):
            setattr(obj, attr, value)
    else:
        meta_path.insert(0, _AfterImport(("multiprocessing.util",)))


def install(record_path, library_helpers_ok=False):
    """The stand-in in a child, before its target runs (so its hook is the first): the record is opened ONCE here,
    before any hook of the target (a refusal then opens no file, which the torch children's hooks would refuse
    outside their root); a header line shows that the stand-in was installed. The hook writes and flushes each
    refused program's base name and each allowed Python start (python-grandchild); a fork that starts a program is
    refused in the fork, which writes through the same handle (review finding V2). Then the machine fixes and the
    finder of sarscreen.xrun, sarscreen.timing and multiprocessing.util (whose spawnv_passfds notes through the same
    handle, NOTE; review finding V5). Standard library only; no project module is imported."""
    global NOTE
    record = open(record_path, "a", encoding="utf-8")
    record.write(f"standin\tlibrary_helpers_ok={int(bool(library_helpers_ok))}\n")
    record.flush()

    def note(kind, program):
        record.write(f"{kind}\t{os.path.basename(program) or '?'}\n")
        record.flush()

    def hook(event, args):
        if event in PROGRAM_EVENTS:
            program = program_of(event, args)
            if program in PYTHON:
                note("python-grandchild", program)
            else:
                note("refused", program)
                raise _refused(os.path.basename(program) or "?")
    sys.addaudithook(hook)
    NOTE = note
    for obj, attr, value in machine_fixes():
        setattr(obj, attr, value)
    sys.meta_path.insert(0, _AfterImport(("sarscreen.xrun", "sarscreen.timing", "multiprocessing.util")))
    return record


def main(argv) -> None:
    """The runner: --record FILE [--library-helpers-ok] then -c CODE, -m MOD or SCRIPT, and the target's args. Nothing
    is added to sys.path (the targets insert their own paths); sys.argv is what the target would see; stdout,
    stderr, environment, working folder and exit code are the target's."""
    if len(argv) < 3 or argv[0] != "--record":
        raise SystemExit("usage: _xstandin.py --record FILE [--library-helpers-ok] (-c CODE | -m MOD | SCRIPT) ...")
    record, rest = argv[1], argv[2:]
    ok = rest[:1] == ["--library-helpers-ok"]
    rest = rest[1:] if ok else rest
    if not rest or (rest[0] in ("-c", "-m") and len(rest) < 2):
        raise SystemExit("_xstandin.py: no target")
    install(record, library_helpers_ok=ok)
    if rest[0] == "-c":
        sys.argv = ["-c", *rest[2:]]
        module = type(sys)("__main__")
        sys.modules["__main__"] = module  # the runner's own module stays referenced by its functions
        exec(compile(rest[1], "<string>", "exec"), module.__dict__)
        return
    import runpy
    if rest[0] == "-m":
        sys.argv = ["-m", *rest[2:]]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(rest)
        runpy.run_path(rest[0], run_name="__main__")


if __name__ != "__main__":  # the test process: run_child
    import subprocess
    import tempfile
    import warnings

    _RUN = subprocess.run  # the real one, bound at import (some test modules replace subprocess.run)

    def run_child(argv, library_helpers_ok=False, **kwargs):
        """subprocess.run of ``sys.executable -I -B <this file> --record <file> [--library-helpers-ok] <argv>``.
        ``<file>`` is a new empty file under the TMPDIR of the environment given to the child (else this process's);
        it is read after the child ends and removed. A refused program fails (AssertionError); with
        library_helpers_ok only where the child loads torch or Ultralytics or plots with matplotlib (DEC35 item 16),
        the four library helpers are listed instead, as are Python grandchildren (a StandInListed warning and
        ``standin_listed`` of the result). A ``check`` is taken out and applied only after the record (review finding
        V6: CalledProcessError hid it)."""
        check = kwargs.pop("check", False)
        argv = [os.fspath(a) for a in argv]
        if not argv or (argv[0].startswith("-") and argv[0] not in ("-c", "-m")) or (argv[0] in ("-c", "-m")
                                                                                     and len(argv) < 2):
            raise ValueError(f"run_child takes (-c CODE | -m MOD | SCRIPT) and its args, not {argv[:2]!r}")
        if {"args", "executable", "shell"} & set(kwargs):
            raise ValueError("run_child starts the runner itself: no args, executable or shell")
        folder = (kwargs.get("env") or {}).get("TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir()
        fd, record = tempfile.mkstemp(prefix="xstandin_", suffix=".record", dir=folder)
        os.close(fd)
        flag = ["--library-helpers-ok"] if library_helpers_ok else []
        try:
            done = _RUN([sys.executable, "-I", "-B", RUNNER, "--record", record, *flag, *argv], **kwargs)
            with open(record, encoding="utf-8") as f:
                lines = f.read().splitlines()
        finally:
            try:
                os.remove(record)
            except FileNotFoundError:
                pass
        header = f"standin\tlibrary_helpers_ok={int(bool(library_helpers_ok))}"
        if lines[:1] != [header]:
            raise AssertionError(f"the stand-in was not installed in the child (record {lines[:1]!r})")
        listed, refused = [], []
        for line in lines[1:]:
            kind, _, name = line.partition("\t")
            ok = kind == "python-grandchild" or (kind == "refused" and library_helpers_ok and name in LIBRARY_HELPERS)
            (listed if ok else refused).append(line)
        if refused:
            raise AssertionError(f"a test child started programs that the stand-in refuses: {refused} (listed: "
                                 f"{listed}; DEC32 item 2; DEC33 item 3)")
        if listed:
            warnings.warn(StandInListed(f"refused or allowed in the child, listed: {listed} (DEC33 item 3)"),
                          stacklevel=2)
        done.standin_listed = tuple(listed)
        if check:
            done.check_returncode()
        return done


if __name__ == "__main__":
    main(sys.argv[1:])
