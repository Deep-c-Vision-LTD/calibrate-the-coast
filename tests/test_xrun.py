"""Phase-1 run helpers (sarscreen.xrun) and the frozen cache list (scripts/x_cachelist.py), code round R1 of the
phase-1 plan (xview3_dev/PHASE1_PLAN.md section 3, P1-03; author answers A6, A7, A11 and A12 of 8 Dec 2026), and the
cache check of code round R3, S1 (13) (author decision 11 of 10 Dec 2026): the hash helpers of x_cachelist and the
cache_hashes format, pinned with an independent hashlib (tests test_s1_13_*).

Code round R8a (DEC32 item 2; DEC33 item 3; R8A_SHEET.md section 2): the proof tests of the stand-in for the real
machine (tests/conftest.py, tests/_xstandin.py; tests test_standin_runner_*) and its two scans (every Python child
through run_child; no machine reader in a README block that a test runs through /bin/zsh, and the number of
/bin/zsh launches per file), with the run-time checks of fixer F (review findings V1 to V8). Every program they
call but Python (standard-library children) is /nonexistent/dir/<name>, so a broken stand-in gives
FileNotFoundError and nothing real runs.

Synthetic data and temporary folders only. The test rail of tests/conftest.py points every default output
folder of the phase-1 tools to a fresh temporary folder for each test; the tests marked s15(19) check that rail
and that every xrun writer refuses the project folder and the user's Trash before any file-system call while a
test runs. Link-like strings are assembled at run time from parts, so no link appears in this file.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _xstandin
import conftest
import x_cachelist as cl
import x_download
import x_g0x
import x_holds
import x_tcachelist as tcl
from _xstandin import run_child
from sarscreen import rule_v3, rule_v4, timing, xnet, xp1cache, xroot, xrun, xview3

GiB = 1 << 30
SEP = ":" + "//"  # the scheme separator of a link, never written out whole in this file
GATE_A, GATE_B, GATE_C = "a" * 64, "b" * 64, "c" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ test rail: default roots and writer guard


def _norm(p) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(os.fsdecode(os.fspath(p))))).casefold()


def _under(p, root) -> bool:
    a, r = _norm(p), _norm(root)
    return a == r or a.startswith(r + os.sep)


_WRITE_CALLS = ((os, "mkdir"), (os, "makedirs"), (os, "replace"), (os, "rename"), (os, "link"), (os, "symlink"),
                (os, "unlink"), (os, "remove"), (os, "rmdir"), (shutil, "move"), (shutil, "copyfile"))
_ANY_CALLS = ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat"), (os, "lstat"), (os, "listdir"),
              (os, "scandir"), (os, "statvfs"), (os.path, "exists"), (os.path, "lexists"), (os.path, "isfile"),
              (os.path, "isdir"), (shutil, "disk_usage"), (np, "load"))


def _spy_roots() -> dict:
    """The roots of the spy: write calls are refused under "write", every file-system call under "any"."""
    proj = xrun.REAL_PROJECT
    return {"write": [proj, xrun.REAL_TRASH, xroot.REAL_LISTS_DIR],
            "any": [proj / "cache", proj / "weights", proj / "logs", proj / "data", xrun.REAL_TRASH,
                    xroot.REAL_LISTS_DIR]}


def _at(v, k: dict):
    """The path a call names. A relative name with dir_fd names an entry of that open folder, not of the working
    folder: it is joined to the folder's path (F_GETPATH), so pytest's own removal of a passed test's tmp_path
    (-o tmp_path_retention_policy=failed, which unlinks with dir_fd) is not taken for a project path (mutation
    review F12 of code round R2b, fixer round 1)."""
    fd = k.get("dir_fd")
    name = os.fsdecode(os.fspath(v))
    if fd is None or os.path.isabs(name):
        return v
    folder = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0]
    return os.path.join(os.fsdecode(folder), name)


def _project_spy(monkeypatch) -> list:
    """Records and refuses (never delegates) every write call naming a path in the project folder or the author's
    list folder, and every file-system call naming the project's cache, weights, logs or data folder, the list
    folder or the user's Trash (decision D3 of 9 Dec 2026: the list folder is a spy root, so a writer that
    skipped xrun.guard_path fails on the spy before any file-system call there)."""
    hits: list = []
    roots = _spy_roots()
    sensitive = roots["any"]

    def wrap(owner, attr, roots):
        orig = getattr(owner, attr)

        def guarded(*a, **k):
            for v in list(a[:2]) + [k.get(x) for x in ("file", "path", "src", "dst", "name")]:
                if isinstance(v, (str, bytes, os.PathLike)) and any(_under(_at(v, k), r) for r in roots):
                    hits.append((attr, os.fsdecode(os.fspath(v))))
                    raise AssertionError(f"{attr} called on a project path")
            return orig(*a, **k)

        monkeypatch.setattr(owner, attr, guarded)

    for owner, attr in _WRITE_CALLS:
        wrap(owner, attr, roots["write"])
    for owner, attr in _ANY_CALLS:
        wrap(owner, attr, sensitive)
    return hits


@pytest.mark.s15(19)
def test_default_output_roots_are_temporary_while_tests_run(tmp_path_factory, tmp_path):
    """tests/conftest.py points every default output folder of the phase-1 tools and the Trash of the supersede
    protocol to a fresh temporary folder laid out like the project; the accessors read them at call time. Code
    round R4a (DEC22 item 15 (c), C7): the four phase-2 roots join DEFAULT_ROOTS (12 roots), so the same rail
    redirects them; their accessors are those of sarscreen.xp2run and their names those of scripts/x_tcachelist.py."""
    from sarscreen import xp2run  # code round R4a
    base = os.path.realpath(tmp_path_factory.getbasetemp())
    assert set(xrun.DEFAULT_ROOTS) == {"DEFAULT_CACHE_ROOT", "DEFAULT_QUICKLOOK_ROOT", "DEFAULT_CROP_ROOT",
                                       "DEFAULT_DETECTOR_CACHE_ROOT", "DEFAULT_WEIGHTS_ROOT",
                                       "DEFAULT_ULTRALYTICS_RUNS", "DEFAULT_ULTRALYTICS_CONFIG",
                                       "DEFAULT_SCLS_TMP_ROOT", "DEFAULT_T_CACHE_ROOT", "DEFAULT_DCELLS_ROOT",
                                       "DEFAULT_TLABEL_ROOT", "DEFAULT_RESULTS_ROOT"}
    accessors = {"DEFAULT_CACHE_ROOT": xrun.cache_root, "DEFAULT_QUICKLOOK_ROOT": xrun.quicklook_root,
                 "DEFAULT_CROP_ROOT": xrun.crop_root, "DEFAULT_DETECTOR_CACHE_ROOT": xrun.detector_cache_root,
                 "DEFAULT_WEIGHTS_ROOT": xrun.weights_root, "DEFAULT_ULTRALYTICS_RUNS": xrun.ultralytics_runs_root,
                 "DEFAULT_ULTRALYTICS_CONFIG": xrun.ultralytics_config_root,
                 "DEFAULT_SCLS_TMP_ROOT": xrun.scls_tmp_root, "DEFAULT_T_CACHE_ROOT": xp2run.t_cache_root,
                 "DEFAULT_DCELLS_ROOT": xp2run.d_cells_root, "DEFAULT_TLABEL_ROOT": xp2run.t_label_root,
                 "DEFAULT_RESULTS_ROOT": xp2run.results_root}
    # the Ultralytics config folder is the one prepared for the whole session when tests/conftest.py is imported
    # (code round R2a: offline settings in place before Ultralytics could be imported), in the temporary folder
    session = os.path.realpath(tempfile.gettempdir())
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        p = getattr(xrun, attr)
        assert os.path.realpath(p).startswith((session if attr == "DEFAULT_ULTRALYTICS_CONFIG" else base) + os.sep), attr
        assert not _under(p, xrun.REAL_PROJECT) and Path(p).as_posix().endswith("/" + rel), attr
        assert accessors[attr]() == Path(p) and accessors[attr](tmp_path / "x") == tmp_path / "x"
    assert os.path.realpath(xrun.trash_dir()).startswith(base + os.sep) and not _under(xrun.trash_dir(), Path.home())
    assert os.path.realpath(os.environ["YOLO_CONFIG_DIR"]) == os.path.realpath(xrun.ultralytics_config_root())
    assert (xrun.ultralytics_config_root() / "Ultralytics" / "settings.json").is_file()
    assert xrun.REAL_PROJECT == xroot.PROJECT and xrun.REAL_TRASH == Path.home() / ".Trash"
    assert xrun.is_testing()
    # the project-relative names of the roots are those of the frozen cache list
    assert xrun.DEFAULT_ROOTS["DEFAULT_CACHE_ROOT"] == xrun.CACHE_ROOT_REL == cl.CACHE_ROOT == "cache/xview3"
    assert xrun.DEFAULT_ROOTS["DEFAULT_QUICKLOOK_ROOT"] == cl.QUICKLOOK_ROOT == "cache/xview3_quicklooks"
    assert xrun.DEFAULT_ROOTS["DEFAULT_CROP_ROOT"] == cl.CROP_ROOT == "cache/xview3_crops"
    assert xrun.DEFAULT_ROOTS["DEFAULT_DETECTOR_CACHE_ROOT"] == cl.DETECTOR_CACHE_ROOT == "cache/xview3_detector"
    assert xrun.DEFAULT_ROOTS["DEFAULT_WEIGHTS_ROOT"] == cl.WEIGHTS_ROOT == "weights"
    # code round R4a (C7): the phase-2 roots carry the names of scripts/x_tcachelist.py, their one owner
    assert xrun.DEFAULT_ROOTS["DEFAULT_T_CACHE_ROOT"] == xrun.T_CACHE_ROOT_REL == tcl.T_CACHE_ROOT == "cache/xview3_t"
    assert xrun.DEFAULT_ROOTS["DEFAULT_DCELLS_ROOT"] == xrun.DCELLS_ROOT_REL == tcl.DCELLS_ROOT == "cache/xview3_dcells"
    assert (xrun.DEFAULT_ROOTS["DEFAULT_TLABEL_ROOT"] == xrun.TLABEL_ROOT_REL == tcl.TLABEL_ROOT
            == "cache/xview3_tlabels")
    assert xrun.DEFAULT_ROOTS["DEFAULT_RESULTS_ROOT"] == xrun.RESULTS_ROOT_REL == tcl.RESULTS_ROOT == "results/xview3"


@pytest.mark.s15(19)
def test_the_trash_of_the_g0x_script_and_of_the_downloader_is_the_tests_own(tmp_path_factory):
    """Code round R8b (DEC35): x_g0x.DEFAULT_TRASH and x_download.DEFAULT_TRASH, the user's Trash outside tests and read
    at call time when a command is run without --trash-dir, lie under this test's base folder, as xrun's does."""
    base = os.path.realpath(tmp_path_factory.getbasetemp())
    for mod in (x_g0x, x_download, xrun):
        assert os.path.realpath(mod.DEFAULT_TRASH).startswith(base + os.sep), mod.__name__
        assert not _under(mod.DEFAULT_TRASH, Path.home()), mod.__name__
    assert x_g0x.DEFAULT_TRASH == x_download.DEFAULT_TRASH == xrun.DEFAULT_TRASH


@pytest.mark.s15(19)
def test_every_writer_refuses_the_project_and_the_trash_while_tests_run(monkeypatch, tmp_path):
    """Every xrun writer and reader refuses a path in the project folder (and the user's Trash) while a test runs,
    by string comparison before any file-system call; so does each default root put back on the project, as it
    would be without the conftest rail. The real data root and the list folder are refused in every case."""
    hits = _project_spy(monkeypatch)
    proj = xrun.REAL_PROJECT
    targets = [proj / "cache" / "xview3" / "s1" / "geometry.npz", proj / "weights" / "x.pt",
               proj / "logs" / "x_day1_checks.json", proj / "src" / "new.txt", Path(str(proj / "cache").upper()) / "a",
               proj / "cache" / "sub" / ".." / "a.npz", xrun.REAL_TRASH / "x.npz"]
    prov = {"kind": "geometry", "gate_report_sha256": GATE_A, "modules": {}, "rule_version": "4.0"}
    for t in targets:
        calls = (lambda: xrun.atomic_write_bytes(t, b"x"),
                 lambda: xrun.write_cache_npz(t, {"a": np.zeros(2)}, {}, provenance=prov, record_name=Path(t).name),
                 lambda: xrun.sha256_file(t), lambda: xrun.read_cache_npz(t),
                 lambda: xrun.move_to_trash(t, label="x", trash=tmp_path / "trash"),
                 lambda: xrun.free_bytes(t, reader=lambda p: 100 * GiB),
                 lambda: xrun.gate_report_sha256(report=t))
        for call in calls:
            with pytest.raises(xrun.ProjectPathRefused):
                call()
    (tmp_path / "f.npz").write_bytes(b"x")
    for trash in (xrun.REAL_TRASH, proj / "cache" / "Trash"):
        with pytest.raises(xrun.ProjectPathRefused):
            xrun.move_to_trash(tmp_path / "f.npz", label="x", trash=trash)
    # the phase-1 log with the G0-X log root put back on the project
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", x_holds.PROJECT)
    with pytest.raises(xrun.ProjectPathRefused):
        xrun.Phase1Log()
    # the default roots put back on the project
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        monkeypatch.setattr(xrun, attr, proj.joinpath(*rel.split("/")))
    monkeypatch.setattr(xrun, "DEFAULT_TRASH", xrun.REAL_TRASH)
    for root in (xrun.cache_root(), xrun.quicklook_root(), xrun.crop_root(), xrun.detector_cache_root(),
                 xrun.weights_root(), xrun.ultralytics_runs_root(), xrun.ultralytics_config_root(),
                 xrun.scls_tmp_root()):
        with pytest.raises(xrun.ProjectPathRefused):
            xrun.atomic_write_bytes(root / "s1" / "a.npz", b"x")
    # code round R4a: the phase-2 accessors guard their root themselves (string-only, before any file call), the
    # generation roots of a re-run included
    from sarscreen import xp2run
    for call in (xp2run.t_cache_root, xp2run.d_cells_root, xp2run.t_label_root, xp2run.results_root,
                 lambda: xp2run.t_cache_root(generation=1), lambda: xp2run.d_cells_root(generation=2)):
        with pytest.raises(xrun.ProjectPathRefused):
            call()
    with pytest.raises(xrun.ProjectPathRefused):
        xrun.move_to_trash(tmp_path / "f.npz", label="x")
    assert hits == [] and (tmp_path / "f.npz").read_bytes() == b"x"


@pytest.mark.s15(19)
def test_the_list_folder_and_the_real_data_root_are_refused_before_any_file_call(monkeypatch):
    """Decision D3 of 9 Dec 2026: the author's list folder (first) and the real data root are refused by
    xrun.guard_path by string comparison; both are also spy roots, so a writer that skipped the guard fails on
    the spy (which refuses and never delegates) before any file-system call on them. D3 also says that no path
    inside the list folder is ever passed to a writer, not even in a test: the list folder is checked through
    the string-only guard and the spy's root lists; only the real data root goes to the writers."""
    hits = _project_spy(monkeypatch)
    inside_lists = xroot.REAL_LISTS_DIR / "a.npz"
    with pytest.raises(xroot.DataAccessRefused):
        xrun.guard_path(inside_lists)
    with pytest.raises(xroot.DataAccessRefused):
        xroot.refuse_real(inside_lists)
    roots = _spy_roots()
    assert xroot.REAL_LISTS_DIR in roots["write"] and xroot.REAL_LISTS_DIR in roots["any"]
    real = xroot.REAL_DATA_ROOT / "validation" / "a.npz"
    with pytest.raises(xroot.DataAccessRefused):
        xrun.atomic_write_bytes(real, b"x")
    with pytest.raises(xroot.DataAccessRefused):
        xrun.module_hashes(["src/sarscreen/xrun.py"], project=real)
    assert hits == []


def test_guard_path_outside_tests_admits_the_project(monkeypatch):
    """Outside a test run the guard admits project paths (the real runs write cache/ and logs/); the real data
    root and the list folder stay refused."""
    monkeypatch.setattr(xrun, "TEST_ENV", "X_RUN_TEST_NO_SUCH_VARIABLE")
    assert not xrun.is_testing()
    p = xrun.REAL_PROJECT / "cache" / "xview3" / "s1" / "geometry.npz"
    assert xrun.guard_path(p) == p
    with pytest.raises(xroot.DataAccessRefused):
        xrun.guard_path(xroot.REAL_DATA_ROOT / "x")


# ------------------------------------------------------------------ exit codes, record kinds, records


def test_exit_codes_are_shared_with_x_g0x_and_x_download():
    assert (xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_PAUSE, xrun.EXIT_STOP) == (0, 2, 3, 4)
    assert (x_g0x.EXIT_OK, x_g0x.EXIT_REFUSED, x_g0x.EXIT_INTERNAL, x_g0x.EXIT_STOP) == (
        xrun.EXIT_OK, xrun.EXIT_REFUSED, xrun.EXIT_INTERNAL, xrun.EXIT_STOP)
    assert x_download.EXIT_DISK == xrun.EXIT_DISK == xrun.EXIT_INTERNAL == xrun.EXIT_PAUSE
    assert x_download.EXIT_ASK == xrun.EXIT_STOP


def test_record_kinds_and_the_mandatory_kind_field():
    required = {"preconditions", "c1", "d_sets", "pass_a_scene", "item7_completion", "member_log", "c2x",
                "pass_b_scene", "item8_completion", "item15", "g1", "verification", "supersede", "stale_reason",
                "release", "disk_pause", "internal_error", "stop"}
    assert required <= set(xrun.RECORD_KINDS) and len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    assert "quicklooks" not in xrun.RECORD_KINDS  # A8: the quicklook SHA-256 values are in the c2x record
    r = xrun.make_record("g1", t_g={"open_sea": float("-inf")}, kept=np.int64(3), passed=np.bool_(True),
                         ratio="2/20")
    assert r["kind"] == "g1" and r["rule_version"] == rule_v4.RULE_VERSION and r["utc"].endswith("Z")
    assert r["t_g"]["open_sea"] == "-inf" and r["kept"] == 3 and r["passed"] is True
    json.dumps(r, allow_nan=False)
    assert xrun.check_record(r) == r
    with pytest.raises(ValueError):
        xrun.make_record("nope")
    with pytest.raises(ValueError):
        xrun.make_record("g1", kind="c2x")
    with pytest.raises(ValueError):
        xrun.make_record("g1", utc="now")
    with pytest.raises(ValueError):
        xrun.check_record({"choice": "V1"})
    with pytest.raises(ValueError):
        xrun.check_record({"kind": "unknown"})
    with pytest.raises(ValueError):
        xrun.check_record(["kind", "stop"])
    assert xrun.exit_code_for("disk_pause") == xrun.exit_code_for("internal_error") == xrun.EXIT_PAUSE
    assert xrun.exit_code_for("stop") == xrun.EXIT_STOP
    with pytest.raises(ValueError):
        xrun.exit_code_for("c2x")


def test_record_json_form_equals_xg0x_jsonable(tmp_path):
    from sarscreen import xg0x
    sample = {"a": (1, np.int32(2)), "b": np.array([[1.5, np.inf]]), "c": {np.float32(-np.inf), 3.0},
              "d": np.bool_(False), "e": tmp_path / "x.npz", "f": None, "g": float("nan"), 7: "k"}
    assert xrun.jsonable(sample) == xg0x.jsonable(sample)
    assert xrun.jsonable(sample)["e"] == "x.npz" and xrun.jsonable(sample)["g"] == "nan"


def test_records_carry_no_link_and_no_absolute_path(tmp_path):
    link = "https" + SEP + "host.invalid/a?token=1"
    bad = [{"kind": "stop", "note": "see " + link}, {"kind": "stop", "x": ["ok", {"y": "ftp" + SEP + "h"}]},
           {"kind": "stop", "w" * 3 + ".host.invalid": 1}, {"kind": "stop", "where": str(tmp_path / "x.npz")},
           {"kind": "stop", "p": "~" + os.sep + "Downloads"}, {"kind": "stop", "m": "file " + str(tmp_path)},
           {"kind": "stop", ("k" + SEP + "v"): 1}]
    for rec in bad:
        with pytest.raises(ValueError):
            xrun.check_record(rec)
    ok = {"kind": "stop", "file": "cache/xview3/s1/bmax.npz", "moved_to": "Trash/x.npz", "share": "3/20",
          "text": "rows / cols"}
    assert xrun.check_record(ok)["file"] == "cache/xview3/s1/bmax.npz"
    msg = f"failed to read {tmp_path / 'deep' / 'x.npz'} from {link} (and ~{os.sep}y)"
    s = xrun.scrub_text(msg)
    assert SEP not in s and str(tmp_path) not in s and "x.npz" in s
    xrun.check_record({"kind": "internal_error", "message": s})


# ------------------------------------------------------------------ pins and the macOS build (A12)


def _version_of(**over):
    base = {"numpy": "2.4.6", "scipy": "1.17.1", "opencv-python": "4.13.0.92", "torch": "2.12.0",
            "torchvision": "0.27.0", "ultralytics": "8.4.66", "scikit-learn": "1.8.0", "pandas": "2.3.3"}
    base.update(over)

    def version_of(dist):
        if base.get(dist) is None:
            raise importlib.metadata.PackageNotFoundError(dist)
        return base[dist]

    return version_of


def test_pins_match_the_installed_packages():
    """Rule section 15 Software: the project's venv holds exactly the pinned versions (A12: every new tool refuses
    a mismatch), read with importlib.metadata."""
    r = xrun.check_pins()
    assert r["ok"] and r["pins"] == dict(rule_v3.SOFTWARE) and set(r["installed"]) == set(rule_v3.SOFTWARE)
    assert set(xrun.PIN_DISTRIBUTIONS) == set(rule_v3.SOFTWARE)
    assert xrun.check_pins(version_of=_version_of())["ok"]


@pytest.mark.parametrize("over", [{"numpy": "2.4.5"}, {"scipy": "1.17.10"}, {"opencv-python": "4.13.1"},
                                  {"opencv-python": "4.13.0.92", "opencv-python-headless": "4.13.0.92"},
                                  {"opencv-python": None}, {"opencv-python": "4.13.0.dev1"}, {"torch": "2.12.0+cpu"},
                                  {"torchvision": "0.27.1"}, {"ultralytics": "8.4.66.1"}, {"scikit-learn": "1.8"},
                                  {"pandas": None}])
def test_a_package_version_that_differs_from_its_pin_is_refused(over):
    with pytest.raises(xrun.PinMismatch):
        xrun.check_pins(version_of=_version_of(**over))
    assert issubclass(xrun.PinMismatch, xrun.RunRefused)


@pytest.mark.parametrize("v", ["4.13.0", "4.13.0.92", "4.13.0.80"])
def test_the_opencv_wheel_build_number_is_not_part_of_the_pin(v):
    assert xrun.check_pins(version_of=_version_of(**{"opencv-python": v}))["installed"]["opencv"] == {
        "opencv-python": v}
    assert xrun.check_pins(version_of=_version_of(**{"opencv-python": None, "opencv-python-headless": v}))["ok"]


def test_macos_build_is_logged_and_compared_with_section_8_9():
    calls = []

    def run(args, **kw):
        calls.append((tuple(args), kw.get("shell", False)))
        return SimpleNamespace(returncode=0, stdout="ProductName:\t\tmacOS\nProductVersion:\t\t27.2.1\n"
                                                    "BuildVersion:\t\t26B131\n", stderr="")

    m = xrun.macos_build(run=run)
    assert (m["product_version"], m["build"], m["matches_s8_9"], m["source"]) == ("27.2.1", "26B131", True, "sw_vers")
    assert m["s8_9"] == rule_v3.TIMING_OS and calls == [((xrun.SW_VERS,), False)]
    other = xrun.macos_build(run=lambda a, **k: SimpleNamespace(returncode=0, stdout="ProductVersion: 27.3\n"
                                                                                       "BuildVersion: 26C1\n"))
    assert other["matches_s8_9"] is False and other["build"] == "26C1"  # logged, never a refusal

    def broken(args, **kw):
        raise OSError("no sw_vers")

    fb = xrun.macos_build(run=broken)
    assert fb["source"] == "platform" and fb["build"] is None and fb["matches_s8_9"] is False
    env = xrun.run_environment(version_of=_version_of(), run=run)
    assert env["pins"]["ok"] and env["macos"]["build"] == "26B131" and env["python"].startswith("3.")
    assert env["seeds"] == {"draw": 0, "splits": 0, "crops": 0, "train": 0, "timing": 7, "bootstrap": 20261129}
    assert env["seeds"]["bootstrap"] == rule_v3.SEED_BOOTSTRAP and env["seeds"]["timing"] == rule_v3.SEED_TIMING
    with pytest.raises(xrun.PinMismatch):
        xrun.run_environment(version_of=_version_of(numpy="1.0"), run=run)


# ------------------------------------------------------------------ disk guard (A11)


def test_start_guard_needs_63_gib_after_the_planned_write(tmp_path):
    planned = 5 * GiB
    n = xrun.start_guard(tmp_path, planned, step="pass-a", reader=lambda p: 68 * GiB)
    assert n["free_bytes"] == 68 * GiB and n["planned_bytes"] == planned and n["required_free_after_bytes"] == 63 * GiB
    with pytest.raises(xrun.DiskPause) as e:
        xrun.start_guard(tmp_path, planned, step="pass-a", reader=lambda p: 68 * GiB - 1)
    rec = e.value.record()
    assert rec["kind"] == "disk_pause" and rec["guard"] == "start" and rec["step"] == "pass-a"
    assert rec["free_bytes"] == 68 * GiB - 1 and rec["required_free_after_bytes"] == 63 * GiB
    assert xrun.exit_code_for(rec["kind"]) == 3 and str(tmp_path) not in json.dumps(rec)
    assert (xrun.START_GUARD_GIB, xrun.FLOOR_GIB) == (63, rule_v3.MIN_FREE_GIB) == (63, 60)


def test_pre_write_check_never_goes_below_60_gib(tmp_path):
    assert xrun.pre_write_check(tmp_path, 5 * GiB, step="pass-a", reader=lambda p: 65 * GiB)["free_bytes"] == 65 * GiB
    with pytest.raises(xrun.DiskPause) as e:
        xrun.pre_write_check(tmp_path, 5 * GiB, step="pass-a", reader=lambda p: 65 * GiB - 1)
    assert e.value.record()["guard"] == "pre_write" and e.value.required == 60 * GiB
    assert xrun.pre_write_check(tmp_path, 0, step="c2x", reader=lambda p: 60 * GiB)["planned_bytes"] == 0
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            xrun.pre_write_check(tmp_path, bad, step="c2x", reader=lambda p: 100 * GiB)
    with pytest.raises(ValueError):
        xrun.free_bytes(tmp_path, reader=lambda p: -5)


def test_free_disk_reader_default_and_module_override(tmp_path, monkeypatch):
    assert xrun.free_bytes(tmp_path / "not" / "yet") == shutil.disk_usage(tmp_path).free or \
        abs(xrun.free_bytes(tmp_path / "not" / "yet") - shutil.disk_usage(tmp_path).free) < 64 * (1 << 20)
    seen = []
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: seen.append(p) or 61 * GiB)
    with pytest.raises(xrun.DiskPause):
        xrun.start_guard(tmp_path, 0, step="check")
    assert seen == [tmp_path]


# ------------------------------------------------------------------ atomic write-once writer and caches


def test_atomic_write_is_write_once_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    p = tmp_path / "c" / "s1" / "a.bin"
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    r = xrun.atomic_write_bytes(p, b"abc")
    assert p.read_bytes() == b"abc" and r == {"sha256": _sha(b"abc"), "bytes": 3, "existed": False}
    assert order[:2] == ["fsync", "replace"]
    with pytest.raises(xrun.WriteOnceRefused):
        xrun.atomic_write_bytes(p, b"xyz")
    assert p.read_bytes() == b"abc"
    assert xrun.atomic_write_bytes(p, b"abc", identical_ok=True) == {"sha256": _sha(b"abc"), "bytes": 3, "existed": True}
    with pytest.raises(xrun.WriteOnceRefused):
        xrun.atomic_write_bytes(p, b"abd", identical_ok=True)
    assert sorted(os.listdir(p.parent)) == ["a.bin"] and p.read_bytes() == b"abc"
    (tmp_path / "d").mkdir()
    os.symlink(tmp_path / "nowhere", tmp_path / "l")
    for t in (tmp_path / "d", tmp_path / "l"):
        with pytest.raises(xrun.WriteOnceRefused):
            xrun.atomic_write_bytes(t, b"abc", identical_ok=True)
    assert not (tmp_path / "nowhere").exists()
    with pytest.raises(TypeError):
        xrun.atomic_write_bytes(tmp_path / "s.txt", "text")


def test_a_failed_write_leaves_neither_target_nor_temporary(tmp_path, monkeypatch):
    def broken(fd, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "write", broken)
    with pytest.raises(OSError):
        xrun.atomic_write_bytes(tmp_path / "x" / "a.bin", b"abc")
    assert os.listdir(tmp_path / "x") == []


def test_cache_npz_round_trip_provenance_and_determinism(tmp_path):
    files = ("src/sarscreen/xrun.py", "scripts/x_cachelist.py")
    prov = xrun.provenance("geometry", gate_report_sha256=GATE_A, files=files)
    assert prov == {"kind": "geometry", "gate_report_sha256": GATE_A, "modules": xrun.module_hashes(files),
                    "rule_version": rule_v4.RULE_VERSION}
    arrays = {"H": np.array(5), "grid": np.arange(12, dtype=np.float32).reshape(3, 4), "flag": np.ones((2, 2), bool)}
    name = "cache/xview3/s1/geometry.npz"
    p1 = tmp_path / "one" / "cache" / "xview3" / "s1" / "geometry.npz"
    rec = xrun.write_cache_npz(p1, arrays, {"scene": "s1", "t": float("inf")}, provenance=prov, record_name=name)
    assert rec["file"] == name and rec["sha256"] == _sha(p1.read_bytes()) == xrun.sha256_file(p1)
    assert rec["bytes"] == p1.stat().st_size and rec["provenance"] == prov and rec["existed"] is False
    a, meta = xview3.load_cache(p1, {"grid": (3, 4)})
    a2, meta2 = xrun.read_cache_npz(p1, {"grid": (3, 4)})
    assert meta == meta2 and meta["provenance"] == prov and meta["scene"] == "s1" and meta["t"] == "inf"
    for k, v in arrays.items():
        np.testing.assert_array_equal(a[k], v)
        assert a[k].dtype == v.dtype and a2[k].dtype == v.dtype
    p2 = tmp_path / "two" / "cache" / "xview3" / "s1" / "geometry.npz"
    assert xrun.write_cache_npz(p2, arrays, {"scene": "s1", "t": float("inf")}, provenance=prov,
                                record_name=name)["sha256"] == rec["sha256"]  # deterministic bytes
    assert xrun.write_cache_npz(p1, arrays, {"scene": "s1", "t": float("inf")}, provenance=prov, record_name=name,
                                identical_ok=True)["existed"] is True
    with pytest.raises(xrun.WriteOnceRefused):
        xrun.write_cache_npz(p1, arrays, {"scene": "s1"}, provenance=prov, record_name=name)
    q = tmp_path / "three" / "x.npz"
    with pytest.raises(ValueError):  # the record name must be the file's project-relative name
        xrun.write_cache_npz(q, arrays, {}, provenance=prov, record_name=name)
    for bad_arrays in ({"o": np.array([object()])}, {xview3.META_KEY: np.zeros(1)}, {"allow_pickle": np.zeros(1)}):
        with pytest.raises((TypeError, ValueError)):
            xrun.write_cache_npz(tmp_path / "x.npz", bad_arrays, {}, provenance=prov, record_name="x.npz")
    with pytest.raises(ValueError):
        xrun.write_cache_npz(tmp_path / "y.npz", arrays, {"provenance": 1}, provenance=prov, record_name="y.npz")
    with pytest.raises(ValueError):
        xrun.write_cache_npz(tmp_path / "z.npz", arrays, {}, provenance={"kind": "x"}, record_name="z.npz")
    assert not (tmp_path / "x.npz").exists() and not q.exists()


# ------------------------------------------------------------------ provenance (A7)


def test_module_hashes_and_stale_provenance(tmp_path):
    files = ("src/sarscreen/xrun.py", "scripts/x_cachelist.py", "src/sarscreen/xroot.py")
    h = xrun.module_hashes(files)
    assert h == {f: _sha((xroot.PROJECT / f).read_bytes()) for f in files} and list(h) == sorted(files)
    assert xrun.stale_modules(h) == []
    bad = dict(h)
    bad["src/sarscreen/xrun.py"] = "0" * 64
    assert xrun.stale_modules(bad) == ["src/sarscreen/xrun.py"]
    proj = tmp_path / "proj"
    (proj / "src" / "sarscreen").mkdir(parents=True)
    (proj / "src" / "sarscreen" / "a.py").write_text("x = 1\n")
    ha = xrun.module_hashes(["src/sarscreen/a.py"], project=proj)
    (proj / "src" / "sarscreen" / "a.py").write_text("x = 2\n")
    assert xrun.stale_modules(ha, project=proj) == ["src/sarscreen/a.py"]
    (proj / "src" / "sarscreen" / "a.py").unlink()
    assert xrun.stale_modules(ha, project=proj) == ["src/sarscreen/a.py"]
    for name in ("data/x.py", "../x.py", "src/sarscreen/../x.py", "logs/a.json", "cache/xview3/x.py",
                 "src/sarscreen/sub/x.py", "/abs/x.py", "src/sarscreen/x.txt", "tests/test_xrun.py"):
        with pytest.raises(ValueError):
            xrun.module_hashes([name])
    with pytest.raises(ValueError):
        xrun.provenance("geometry", gate_report_sha256="not a hash", files=files)
    with pytest.raises(KeyError):
        xrun.provenance("nope", gate_report_sha256=GATE_A)


def _walk_runtime(node):
    """ast.walk without the bodies of ``if TYPE_CHECKING:`` (imports for type checkers only)."""
    todo = [node]
    while todo:
        n = todo.pop()
        yield n
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.If) and isinstance(c.test, ast.Name) and c.test.id == "TYPE_CHECKING":
                todo.extend(c.orelse)
                continue
            todo.append(c)


def _package_imports(name: str) -> set:
    """Modules of src/sarscreen that src/sarscreen/<name>.py imports at run time (source scan, no import)."""
    tree = ast.parse((xroot.PROJECT / "src" / "sarscreen" / f"{name}.py").read_text(encoding="utf-8"))
    out = set()
    for n in _walk_runtime(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 1:
            out.update([n.module.split(".")[0]] if n.module else [a.name for a in n.names])
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").split(".")[0] == "sarscreen":
            parts = n.module.split(".")
            out.update([parts[1]] if len(parts) > 1 else [a.name for a in n.names])
    return out


def _closure(names) -> set:
    seen, todo = set(), list(names)
    while todo:
        m = todo.pop()
        if m not in seen and (xroot.PROJECT / "src" / "sarscreen" / f"{m}.py").is_file():
            seen.add(m)
            todo.extend(_package_imports(m))
    return seen


def test_cache_producers_are_the_build_module_its_imports_and_the_decode_chain():
    """A7, narrowed in the fixes of round R1: each R1 scene cache records the SHA-256 of the files that compute
    its content: sarscreen.xp1cache and the package modules it and xview3 import, transitively; xroot.py is
    left out (the gate decides access, not content). The driver, sarscreen.xphase1, sarscreen.xrun and
    sarscreen.xcalibrate only read, decide, write or log, so they are not producers, and xp1cache imports none
    of them. A change of the package imports fails here until CACHE_PRODUCERS follows it."""
    assert tuple(xrun.CACHE_PRODUCERS) == cl.SCENE_KINDS
    want = {f"src/sarscreen/{m}.py" for m in _closure({"xp1cache", "xview3"}) - {"xroot"}}
    assert set(xrun.PRODUCERS) == want and list(xrun.PRODUCERS) == sorted(want)
    for kind, files in xrun.CACHE_PRODUCERS.items():
        assert files == xrun.PRODUCERS, kind
    for f in xrun.PRODUCERS:
        assert xrun._MODULE_RE.match(f) and (xroot.PROJECT / f).is_file(), f
    for not_producer in ("scripts/x_phase1.py", "src/sarscreen/xphase1.py", "src/sarscreen/xrun.py",
                         "src/sarscreen/xcalibrate.py", "src/sarscreen/xroot.py"):
        assert not_producer not in xrun.PRODUCERS
    assert not ({"xrun", "xphase1", "xcalibrate"} & _closure({"xp1cache"}))
    # xrun reaches the build code only through npz_bytes (the byte format belongs to xp1cache)
    assert not ({"xg0x", "xmask", "xlabels", "xcfar"} & _package_imports("xrun"))
    assert xrun.npz_bytes({"a": np.zeros(2)}, {"k": 1}) == xp1cache.npz_bytes({"a": np.zeros(2)}, {"k": 1})


def test_learning_producers_extend_a7_to_the_crop_store_the_weights_and_the_cached_detections():
    """A7 for round R2a (fixer round 1): the crop store is produced by x_crops.py and xdetect (and its package
    imports) from the R1 caches; the weights and the cached G2 detections through x_detector.py and xnet. Round
    R2b (stage C) appends the three S-CLS kinds, all produced by xrun.SCLS_PRODUCERS."""
    assert xrun.LEARNING_KINDS == ("crop_store", "detector_weights", "g2_detections", "scls_core_store",
                                   "scls_weights", "scls_half")
    for kind in ("scls_core_store", "scls_weights", "scls_half"):
        assert xrun.LEARNING_PRODUCERS[kind] == xrun.SCLS_PRODUCERS
    want = set(xrun.PRODUCERS) | {"scripts/x_crops.py"} | {f"src/sarscreen/{m}.py" for m in
                                                          _closure({"xdetect"}) - {"xroot"}}
    assert set(xrun.CROP_PRODUCERS) == want and list(xrun.CROP_PRODUCERS) == sorted(want)
    assert xrun.LEARNING_PRODUCERS["crop_store"] == xrun.CROP_PRODUCERS
    assert xrun.LEARNING_PRODUCERS["detector_weights"] == xrun.WEIGHTS_PRODUCERS == (
        "scripts/x_detector.py", "src/sarscreen/xnet.py")
    assert xrun.LEARNING_PRODUCERS["g2_detections"] == xrun.WEIGHTS_PRODUCERS
    for files in xrun.LEARNING_PRODUCERS.values():
        for f in files:
            assert xrun._MODULE_RE.match(f) and (xroot.PROJECT / f).is_file(), f
    assert not set(xrun.LEARNING_KINDS) & set(cl.SCENE_KINDS)


def test_xp1cache_imports_no_script_and_opens_no_file(tmp_path):
    """The producing module imports in an isolated interpreter from src alone, without the run side."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sarscreen.xp1cache; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('x_g0x', 'x_holds', 'x_phase1') or m in "
            "('sarscreen.xrun', 'sarscreen.xphase1', 'sarscreen.xcalibrate')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(xroot.PROJECT / "src")], cwd=tmp_path, env=env, capture_output=True, text=True,
                  timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr
    src = (xroot.PROJECT / "src" / "sarscreen" / "xp1cache.py").read_text(encoding="utf-8")
    assert "open(" not in src and "Path(" not in src


def test_gate_report_sha256_from_a_real_gate_record_or_a_report(tmp_path):
    rep = tmp_path / "logs" / "x_synthetic_tests.xml"
    rep.parent.mkdir()
    rep.write_bytes(b"<testsuites/>")
    assert xrun.gate_report_sha256(report=rep) == _sha(b"<testsuites/>")
    assert xrun.gate_report_sha256({"kind": "real", "junit_sha256": GATE_C}) == GATE_C
    assert xrun.gate_report_sha256(dict(xroot.synthetic_gate(tmp_path).record), report=rep) == _sha(b"<testsuites/>")
    for rec in ({"kind": "real"}, {"kind": "real", "junit_sha256": "x"}):
        with pytest.raises(xrun.RunRefused):
            xrun.gate_report_sha256(rec)
    with pytest.raises(xrun.RunRefused):
        xrun.gate_report_sha256(dict(xroot.synthetic_gate(tmp_path).record))
    with pytest.raises(xrun.RunRefused):
        xrun.gate_report_sha256()
    with pytest.raises(xrun.ProjectPathRefused):
        xrun.gate_report_sha256(report=xroot.JUNIT_REPORT)


# ------------------------------------------------------------------ the phase1 section of the validation G0-X log


def _g0x_seed(path):
    def fn(sec):
        sec["scenes"] = {"v1": {"split": "validation", "line": {"stop": False}}}
        sec[x_g0x.S_VH_KEY] = {"n_45": 1, "n_valid": 100, "s_VH": 0.01, "v2_admissible": True}
    x_g0x.update_log(path, fn)
    return json.loads(Path(path).read_text(encoding="utf-8"))["g0x"]


def test_the_phase1_section_goes_through_x_g0x_update_log_and_never_touches_g0x(monkeypatch):
    path = x_holds.default_log("validation")
    before = _g0x_seed(path)
    seen = []
    real_update = x_g0x.update_log

    def spy(log_path, fn, **kw):
        seen.append((Path(log_path), kw))
        return real_update(log_path, fn, **kw)

    monkeypatch.setattr(x_g0x, "update_log", spy)
    log = xrun.Phase1Log()
    assert log.path == path == xrun.default_phase1_log().path
    log.write_once("preconditions", xrun.make_record("preconditions", ok=True))
    log.write_once(("pass_a", "v1"), xrun.make_record("pass_a_scene", scene="v1"))
    ev = log.append_event(xrun.make_record("stop", step="pass-a", reason="member missing"))
    assert seen == [(path, {"section": "phase1"})] * 3
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["g0x"] == before and set(data) == {"g0x", "phase1"}
    sec = data["phase1"]
    assert sec["preconditions"]["ok"] is True and sec["pass_a"]["v1"]["scene"] == "v1" and sec["events"] == [ev]
    assert log.read() == sec and log.get("pass_a", "v1") == sec["pass_a"]["v1"] and log.get("c2x") is None
    assert xrun.PHASE1_SECTION == "phase1" != x_g0x.LOG_KEY
    # x_g0x.update_log knows three sections (code round R4a, DEC22 item 2: "phase2" of the T log) and no other
    assert x_g0x.LOG_SECTIONS == ("g0x", "phase1", "phase2")
    with pytest.raises(ValueError):
        real_update(path, lambda s: None, section="other")
    # x_g0x.update_log without a section still writes the "g0x" section only
    real_update(path, lambda s: s.__setitem__("extra", 1))
    data2 = json.loads(path.read_text(encoding="utf-8"))
    assert data2["g0x"]["extra"] == 1 and data2["phase1"] == sec


def test_a_write_once_key_refuses_a_second_write_and_bad_records():
    path = x_holds.default_log("validation")
    log = xrun.Phase1Log()
    log.write_once("c1", xrun.make_record("c1", in_force=False))
    raw = path.read_bytes()
    with pytest.raises(xrun.WriteOnceRefused):
        log.write_once("c1", xrun.make_record("c1", in_force=True))
    for key in ("events", "reruns", "rule_version", "updated_utc", "", "a.b", ("pass_a", ""), (), 3, ("c1", "x")):
        with pytest.raises((ValueError, xrun.WriteOnceRefused)):
            log.write_once(key, xrun.make_record("c1", in_force=False))
    with pytest.raises(ValueError):
        log.write_once("d_sets", {"no": "kind"})
    with pytest.raises(ValueError):
        log.write_once("d_sets", {"kind": "d_sets", "note": "x" + SEP + "y"})
    with pytest.raises(ValueError):
        log.append_event({"kind": "nope"})
    assert path.read_bytes() == raw
    with pytest.raises(xrun.WriteOnceRefused):  # nothing to re-run
        log.write_once("g1", xrun.make_record("g1", passed=True, gate_report_sha256=GATE_B),
                       rerun=xrun.Rerun("fix", "entry 25"))
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(xrun.RunRefused):
        log.read()
    with pytest.raises(xrun.RunRefused):
        log.append_event(xrun.make_record("stop", step="x"))


def test_a_rerun_needs_a_logged_fix_and_a_changed_verdict_is_a_stop():
    log = xrun.Phase1Log()
    log.write_once("c2x", xrun.make_record("c2x", choice="V1", gate_report_sha256=GATE_A), verdict_fields=("choice",))
    fix = xrun.Rerun("halo fix in the strip loop", "DEVIATIONS entry 25")
    for bad in (dict(reason="", fix="x"), dict(reason="x", fix=" "), dict(reason="x" + SEP + "y", fix="z"),
                dict(reason=3, fix="z")):
        with pytest.raises(ValueError):
            xrun.Rerun(**bad)
    # the gate report did not change since the original record: no logged implementation fix
    with pytest.raises(xrun.WriteOnceRefused):
        log.write_once("c2x", xrun.make_record("c2x", choice="V1", gate_report_sha256=GATE_A), rerun=fix,
                       verdict_fields=("choice",))
    with pytest.raises(xrun.WriteOnceRefused):
        log.write_once("c2x", xrun.make_record("c2x", choice="V1"), rerun=fix, verdict_fields=("choice",))
    with pytest.raises(xrun.WriteOnceRefused):  # a verdict field missing from the new record
        log.write_once("c2x", xrun.make_record("c2x", gate_report_sha256=GATE_B), rerun=fix, verdict_fields=("choice",))
    out = log.write_once("c2x", xrun.make_record("c2x", choice="V1", gate_report_sha256=GATE_B, n=np.int64(2)),
                         rerun=fix, verdict_fields=("choice",))
    assert out["rerun"] is True and out["previous"]["gate_report_sha256"] == GATE_A
    sec = log.read()
    assert sec["c2x"]["gate_report_sha256"] == GATE_B and sec["c2x"]["n"] == 2
    assert [(r["key"], r["reason"], r["fix"], r["previous"]["gate_report_sha256"]) for r in sec["reruns"]] == [
        (["c2x"], fix.reason, fix.fix, GATE_A)]
    with pytest.raises(xrun.ChangedOnRerun) as e:
        log.write_once("c2x", xrun.make_record("c2x", choice="V2", gate_report_sha256=GATE_C), rerun=fix,
                       verdict_fields=("choice",))
    assert isinstance(e.value, xrun.RunStop) and e.value.record_written and e.value.fields == ["choice"]
    sec = log.read()
    assert sec["c2x"]["choice"] == "V1" and sec["c2x"]["gate_report_sha256"] == GATE_B and len(sec["reruns"]) == 1
    stop = sec["events"][-1]
    assert stop["kind"] == "stop" and stop["reason"] == "changed_on_rerun" and stop["key"] == ["c2x"]
    assert stop["previous"] == {"choice": "V1"} and stop["new"] == {"choice": "V2"} and stop["fix"] == fix.fix
    # a numpy bool equal to the logged verdict is no change (comparison through the JSON form)
    log.write_once("g1", xrun.make_record("g1", passed=True, gate_report_sha256=GATE_A), verdict_fields=("passed",))
    log.write_once("g1", xrun.make_record("g1", passed=np.bool_(True), gate_report_sha256=GATE_B), rerun=fix,
                   verdict_fields=("passed",))
    assert log.get("g1")["gate_report_sha256"] == GATE_B


def test_phase1_summary_follows_its_record():
    log = xrun.Phase1Log()
    text = log.write_summary("phase-1 check", ["line one", "  line two"])
    assert "\n  line two" in text
    with pytest.raises(ValueError):
        log.write_summary("phase-1 check", ["see " + "https" + SEP + "h.invalid"])
    p = xrun.phase1_summary_path(log.path)
    assert p.name == "x_day1_checks_phase1_summary.txt" and p.read_text(encoding="utf-8").startswith(text.splitlines()[0])
    assert "line two" in text


# ------------------------------------------------------------------ the run wrapper: records before summaries


def test_guarded_run_writes_the_record_before_the_summary_and_tells_exit_3_apart(tmp_path):
    log = xrun.Phase1Log()
    seen = []

    def emit(text, err=False):
        seen.append((len(log.read().get("events", [])), text, err))

    def pause():
        raise xrun.DiskPause(guard="pre_write", step="pass-a", free=61 * GiB, planned=2 * GiB, required=60 * GiB)

    assert xrun.guarded_run("pass-a", pause, log=log, emit=emit) == 3
    assert log.read()["events"][-1]["kind"] == "disk_pause" and seen[-1][0] == 1

    def crash():
        raise RuntimeError(f"boom at {tmp_path / 'x.npz'} via " + "https" + SEP + "h.invalid/q")

    assert xrun.guarded_run("pass-a", crash, log=log, emit=emit) == 3
    rec = log.read()["events"][-1]
    assert rec["kind"] == "internal_error" and rec["error_type"] == "RuntimeError" and rec["step"] == "pass-a"
    assert str(tmp_path) not in json.dumps(rec) and SEP not in json.dumps(rec) and seen[-1][0] == 2

    def stop():
        raise xrun.RunStop("shoreline member missing", record_fields={"scene": "v1", "reason": "member_missing"})

    assert xrun.guarded_run("pass-a", stop, log=log, emit=emit) == 4
    rec = log.read()["events"][-1]
    assert rec["kind"] == "stop" and rec["scene"] == "v1" and rec["reason"] == "member_missing" and seen[-1][0] == 3

    def refused():
        raise xrun.RunRefused("item 7 pending for v1")

    assert xrun.guarded_run("c2x", refused, log=log, emit=emit) == 2
    assert len(log.read()["events"]) == 3 and seen[-1][2] is True  # a refusal writes no record

    def changed():
        log.write_once("g1", xrun.make_record("g1", passed=True, gate_report_sha256=GATE_A), verdict_fields=("passed",))
        log.write_once("g1", xrun.make_record("g1", passed=False, gate_report_sha256=GATE_B),
                       rerun=xrun.Rerun("r", "f"), verdict_fields=("passed",))

    assert xrun.guarded_run("g1", changed, log=log, emit=emit) == 4
    assert len(log.read()["events"]) == 4  # the stop record of write_once, not a second one
    assert xrun.guarded_run("check", lambda: (0, "done"), log=log, emit=emit) == 0 and seen[-1][1] == "done"
    with pytest.raises(ValueError):
        xrun.guarded_run("check", lambda: (1, "no such code"), log=log, emit=emit)


@pytest.mark.parametrize("message", ["cannot open '/a//b.npz'", "bad 1" + SEP + "x"])
def test_guarded_run_keeps_its_exit_code_and_record_when_a_field_cannot_enter_a_record(message):
    """Review rails F1: an end record is never lost to its own message (a field that still fails the record
    check is withheld by name) and guarded_run never lets that failure escape with another exit code."""
    log = xrun.Phase1Log()
    out = []

    def crash():
        raise OSError(message)

    assert xrun.guarded_run("check", crash, log=log, emit=lambda t, err=False: out.append(t)) == 3
    rec = log.read()["events"][-1]
    assert rec["kind"] == "internal_error" and SEP not in json.dumps(rec) and "//" not in json.dumps(rec)

    def stop():
        raise xrun.RunStop("a stop", record_fields={"reason": "x", "file": message})

    assert xrun.guarded_run("pass-a", stop, log=log, emit=lambda t, err=False: out.append(t)) == 4
    rec = log.read()["events"][-1]
    assert rec["kind"] == "stop" and rec["withheld_fields"] == ["file"] and rec["reason"] == "x"
    assert all(SEP not in t and "/a/" not in t for t in out)
    env = {"environment": {"python": "3.12"}}
    assert xrun.guarded_run("g1", crash, log=log, emit=lambda t, err=False: None, extra=lambda: env) == 3
    assert log.read()["events"][-1]["environment"] == {"python": "3.12"}

    def broken_extra():
        raise RuntimeError("no environment")

    assert xrun.guarded_run("g1", crash, log=log, emit=lambda t, err=False: None, extra=broken_extra) == 3
    assert "environment" not in log.read()["events"][-1]


def test_guarded_run_reports_an_end_record_that_cannot_be_written(monkeypatch):
    log = xrun.Phase1Log()
    out = []

    def broken(record):
        raise OSError("log volume gone")

    monkeypatch.setattr(log, "append_event", broken)

    def stop():
        raise xrun.RunStop("a stop", record_fields={"reason": "x"})

    assert xrun.guarded_run("pass-a", stop, log=log, emit=lambda t, err=False: out.append(t)) == xrun.EXIT_INTERNAL
    assert "the end record could not be written" in out[-1]


def test_scrub_text_removes_glued_and_relative_list_paths_and_scheme_less_links():
    """Review rails F2: a path glued to text, a "~/" path, a relative path into the list folder, a link without
    its scheme and a query string with a value never reach a record; ordinary messages pass unchanged."""
    home = str(Path.home())
    lists = os.sep.join([home, "Downloads", "xview3_lists", "validation.txt"])
    host = "files.example" + ".invalid" + "/key/scene.tar.gz" + "?X-Sig=abc"
    raw = ["at" + lists, "at~" + os.sep + "Downloads" + os.sep + "xview3_lists" + os.sep + "x.txt",
           "Downloads/xview3_lists/validation.txt", "see " + host, "cannot open '/a//b.npz'", "bad 1" + SEP + "x",
           "key?Signature=abc", "xview3_lists", "b'" + lists + "'", "x" + "https" + SEP + "h.invalid/a"]
    for text in raw:
        with pytest.raises(ValueError):
            xrun.check_record({"kind": "stop", "message": text})
        out = xrun.scrub_text(text)
        assert xrun._bad_text(out) is None, (text, out)
        assert "xview3_lists" not in out and SEP not in out and home not in out and "Sig" not in out
        xrun.check_record({"kind": "internal_error", "message": out})
    ok = "cache/xview3/abc/bmax.npz: SHA-256 differs; C2-X chose V1 (1/81 = 0.0123); x_phase1.py:12; rows / cols"
    assert xrun.scrub_text(ok) == ok
    assert xrun.scrub_text("a/" * 20000)  # long input is cut and scrubbed in linear time
    assert xrun.scrub_text("x" * (xrun.SCRUB_MAX_CHARS + 50)) == "x" * xrun.SCRUB_MAX_CHARS


def test_g0x_and_stale_reasons_are_reserved_keys_of_the_phase1_section():
    log = xrun.Phase1Log()
    for key in ("g0x", ("g0x", "scenes"), "stale_reasons"):
        with pytest.raises((ValueError, xrun.WriteOnceRefused)):
            log.write_once(key, xrun.make_record("c1", in_force=False))


def test_open_holds_release_records_and_stale_reasons_from_the_events():
    log = xrun.Phase1Log()
    log.append_event(xrun.make_record("member_log", step="pass-a"))
    log.append_event(xrun.make_record("stop", step="pass-a v1", reason="item7", scene="v1"))
    log.append_event(xrun.make_record("stop", step="c2x", reason="changed_on_rerun"))
    assert [(h["index"], h["reason"], h["scene"]) for h in log.open_holds()] == [(1, "item7", "v1"),
                                                                                 (2, "changed_on_rerun", None)]
    for bad in (0, 5, -1, True, "1"):
        with pytest.raises(xrun.RunRefused):
            log.release(bad, reason="seen", fix="decision 1")
    with pytest.raises(xrun.RunRefused):
        log.release(1, reason="", fix="decision 1")
    rec = log.release(1, reason="the member is back", fix="decision 1", note="synthetic")
    assert rec["kind"] == "release" and rec["stop_index"] == 1 and rec["stop"]["reason"] == "item7"
    assert [h["index"] for h in log.open_holds()] == [2]
    with pytest.raises(xrun.RunRefused):
        log.release(1, reason="again", fix="decision 2")
    # a release must come after its stop: a forged release before it does not count
    sec = {"events": [{"kind": "release", "stop_index": 1}, {"kind": "stop", "reason": "x"}]}
    assert [h["index"] for h in xrun.open_holds_of(sec)] == [1]
    e = {"old_sha256": "1" * 64, "new_sha256": "2" * 64, "reason": "r", "fix": "f", "kinds": ["labels"]}
    log.append_event(xrun.make_record("stale_reason", module="src/sarscreen/xlabels.py", entries=[e]))
    log.append_event(xrun.make_record("stale_reason", module="src/sarscreen/xlabels.py", entries=[dict(e, kinds=None)]))
    got = xrun.stale_reasons_of(log.read())
    assert list(got) == ["src/sarscreen/xlabels.py"] and [x["kinds"] for x in got["src/sarscreen/xlabels.py"]] == [
        ["labels"], None]
    assert xrun.stale_reasons_of({}) == {}


def test_safe_record_withholds_only_the_fields_that_cannot_enter_a_record(tmp_path):
    rec = xrun.safe_record("stop", reason="x", where=str(tmp_path / "a.npz"), n=3)
    assert rec["reason"] == "x" and rec["n"] == 3 and rec["withheld_fields"] == ["where"] and "where" not in rec
    assert "withheld_fields" not in xrun.safe_record("stop", reason="x")


def test_write_once_refuses_before_any_write(tmp_path, monkeypatch):
    p = tmp_path / "a.bin"
    xrun.atomic_write_bytes(p, b"x")
    calls = []
    real_open = os.open
    monkeypatch.setattr(os, "open", lambda *a, **k: calls.append(a[0]) or real_open(*a, **k))
    with pytest.raises(xrun.WriteOnceRefused, match="exists and is written once"):
        xrun.atomic_write_bytes(p, b"y")
    assert calls == [] and p.read_bytes() == b"x"


# ------------------------------------------------------------------ supersede protocol (A7)


def test_supersede_moves_the_old_cache_to_the_trash_and_appends_a_record():
    log = xrun.Phase1Log()
    name = "cache/xview3/v1/bmax.npz"
    p = xrun.cache_root() / "v1" / "bmax.npz"
    xrun.atomic_write_bytes(p, b"old")
    for kw in (dict(supersede=False, reason="r", fix="f"), dict(supersede=True, reason="", fix="f"),
               dict(supersede=True, reason="r", fix=""), dict(supersede="yes", reason="r", fix="f")):
        with pytest.raises((xrun.RunRefused, ValueError)):
            xrun.supersede_file(p, record_name=name, scene="v1", log=log, **kw)
    assert p.read_bytes() == b"old" and log.read() == {}
    with pytest.raises(ValueError):
        xrun.supersede_file(p, supersede=True, reason="r", fix="f", record_name="cache/xview3/v2/bmax.npz",
                            scene="v1", log=log)
    rec = xrun.supersede_file(p, supersede=True, reason="halo fix", fix="DEVIATIONS entry 25", record_name=name,
                              scene="v1", log=log)
    assert not p.exists() and rec["kind"] == "supersede" and rec["file"] == name and rec["old_sha256"] == _sha(b"old")
    assert rec["reason"] == "halo fix" and rec["fix"] == "DEVIATIONS entry 25" and rec["moved_to"].startswith("Trash/")
    moved = xrun.trash_dir() / rec["moved_to"].split("/", 1)[1]
    assert moved.read_bytes() == b"old" and log.read()["events"] == [rec]
    xrun.atomic_write_bytes(p, b"new")
    rec2 = xrun.supersede_file(p, supersede=True, reason="second fix", fix="entry 26", record_name=name, scene="v1",
                               log=log)
    assert rec2["moved_to"] != rec["moved_to"] and moved.read_bytes() == b"old"
    assert (xrun.trash_dir() / rec2["moved_to"].split("/", 1)[1]).read_bytes() == b"new"
    with pytest.raises(xrun.RunRefused):  # nothing left to supersede
        xrun.supersede_file(p, supersede=True, reason="r", fix="f", record_name=name, scene="v1", log=log)


def test_supersede_puts_the_file_back_when_its_record_cannot_be_written(monkeypatch):
    log = xrun.Phase1Log()
    name = "cache/xview3/v1/labels.npz"
    p = xrun.cache_root() / "v1" / "labels.npz"
    xrun.atomic_write_bytes(p, b"rows")

    def broken(record):
        raise OSError("log volume gone")

    monkeypatch.setattr(log, "append_event", broken)
    with pytest.raises(OSError):
        xrun.supersede_file(p, supersede=True, reason="r", fix="f", record_name=name, scene="v1", log=log)
    assert p.read_bytes() == b"rows" and (not xrun.trash_dir().exists() or os.listdir(xrun.trash_dir()) == [])


# ------------------------------------------------------------------ the frozen cache list (scripts/x_cachelist.py)


def test_x_cachelist_is_standard_library_only_without_an_entry_point(tmp_path):
    src = Path(cl.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            mods.add((node.module or "").split(".")[0])
    assert mods and all(m == "__future__" or m in sys.stdlib_module_names for m in mods), mods
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "__main__" not in src and src.isascii()
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import x_cachelist; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('sarscreen', 'numpy', 'x_holds', 'x_g0x')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(xroot.PROJECT / "scripts")], cwd=tmp_path, env=env, capture_output=True, text=True,
                  timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


def _d(n=20):
    return [f"v{i:02d}x" for i in range(n)]


def test_required_caches_for_a_full_d():
    d = _d()
    d2 = d[10:]
    entries = cl.required_caches(d, d2)
    scene_files = [e for e in entries if e.scope == "scene" and e.kind in cl.SCENE_KINDS]
    assert [(e.scene, e.kind) for e in scene_files] == [(s, k) for s in d for k in cl.SCENE_KINDS]
    assert all(e.path == f"cache/xview3/{e.scene}/{e.kind}.npz" and e.form == "file" and e.round == "R1"
               and e.stage == "p1" for e in scene_files)
    assert cl.SCENE_KINDS == ("geometry", "validity", "landmask", "official", "groups", "cfar_cells", "bmax", "labels")
    scls = [e for e in entries if e.kind == "scls_half" and e.scope == "scene"]
    assert [e.scene for e in scls] == d2 and all(e.round == "R2b" and e.stage == "learning" for e in scls)
    assert all(e.path == f"cache/xview3/{e.scene}/scls_half.npz" for e in scls)
    ql = [e for e in entries if e.kind == "quicklook"]
    assert [(e.scene, e.path) for e in ql] == [(s, f"cache/xview3_quicklooks/{s}_{layer}.png") for s in d
                                               for layer in cl.QUICKLOOK_LAYERS]
    assert cl.QUICKLOOK_LAYERS == ("L_V1", "L_V2", "L_V3", "N", "official")
    glob = {e.kind: e for e in entries if e.scope == "global"}
    assert {k: (e.path if e.form != "log_key" else e.key) for k, e in glob.items()} == {
        "c2x_record": "phase1.c2x", "g1_record": "phase1.g1",
        "crop_store": "cache/xview3_crops", "crop_manifest": "cache/xview3_crops/manifest.json",
        "crop_data_yaml": "cache/xview3_crops/data.yaml", "crop_val_list": "cache/xview3_crops/val.txt",
        "scls_backbone": "weights/googlenet-1378be20.pth", "coco_checkpoint": "weights/yolo11s_coco.pt",
        "coco_checkpoint_sha256": "weights/yolo11s_coco.pt.sha256", "detector_weights": "weights/x_yolo11s_best.pt",
        "detector_weights_sha256": "weights/x_yolo11s_best.pt.sha256",
        "g2_detections": "cache/xview3_detector/g2_detections.npz",
        "detector_dry_run_record": "phase1.detector_dry_run", "detector_training_record": "phase1.detector_training",
        "g2_record": "phase1.g2", "c_f1_record": "phase1.c_f1", "c11_record": "phase1.c11",
        "scls_weights_800": "weights/x_scls_800.pt", "scls_auc_800": "weights/x_scls_800_auc.json",
        "scls_record_800": "phase1.scls_800", "scls_weights_400": "weights/x_scls_400.pt",
        "scls_auc_400": "weights/x_scls_400_auc.json", "scls_record_400": "phase1.scls_400",
        "scls_weights_half": "weights/x_scls_half.pt", "scls_auc_half": "weights/x_scls_half_auc.json",
        "scls_record_half": "phase1.scls_half", "scls_d2_scores_record": "phase1.scls_d2_scores"}
    assert glob["crop_store"].form == "folder" and all(e.path == cl.PHASE1_LOG for e in glob.values()
                                                       if e.form == "log_key")
    assert {e.round for e in glob.values() if e.form == "log_key" and e.key in ("phase1.c2x", "phase1.g1")} == {"R1"}
    assert glob["scls_backbone"].round == "R2b" and glob["crop_val_list"].round == "R2a"
    assert (cl.CLS_CHECKPOINT, cl.CLS_FALLBACK_CHECKPOINT) == (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT)
    with_c11 = cl.required_caches(d, d2, c11=True)
    assert [e.path for e in with_c11 if e.kind == "scls_backbone"] == ["weights/resnet50-0676ba61.pth"]
    assert len(with_c11) == len(entries)
    with pytest.raises(TypeError):
        cl.required_caches(d, d2, c11=1)
    with_c10 = cl.required_caches(d, d2, c10=True)
    assert [e.key for e in with_c10 if e.kind == "c10_record"] == ["phase1.c10"] and len(with_c10) == len(entries) + 1
    paths = [e.path for e in entries if e.form != "log_key"]
    assert len(paths) == len(set(paths)) and all(not p.startswith("/") and ".." not in p.split("/") for p in paths)
    assert all(p.isascii() and "\\" not in p for p in paths)
    p1 = cl.required_caches(d, d2, stage="p1")
    assert all(e.round == "R1" and e.stage == "p1" for e in p1) and len(p1) == 20 * 8 + 20 * 5 + 2
    assert cl.required_files(d, d2, stage="p1") == tuple(e.path for e in p1 if e.form == "file")
    assert set(cl.required_files(d, d2)) == {e.path for e in entries if e.form == "file"}
    noq = cl.required_caches(d, d2, official_unavailable=[d[3]])
    assert [e for e in entries if e not in noq] == [e for e in ql if e.scene == d[3] and e.path.endswith("_official.png")]
    assert cl.scene_cache_path(d[3], "official") in {e.path for e in noq}


def test_required_caches_refusals_and_small_synthetic_d():
    d = _d(4)
    assert len(cl.required_caches(d, d[2:], stage="p1")) == 4 * 13 + 2
    assert len([e for e in cl.required_caches(d, [], stage="all") if e.kind == "scls_half"]) == 0
    for bad_d2 in (d[:2], [d[3], d[2]], ["zz"], d[1:3], [d[3], d[3]]):
        with pytest.raises(ValueError):
            cl.required_caches(d, bad_d2)
    for bad in ([], ["a", "a"], ["", "b"], ["."], [".."], ["a/b"], ["a\\b"], [" a"], ["a\0"], ["a b"], [3],
                [".hidden"]):
        with pytest.raises((ValueError, TypeError)):
            cl.required_caches(bad, [])
    with pytest.raises(ValueError):
        cl.required_caches(d, d[2:], stage="p2")
    with pytest.raises(ValueError):
        cl.required_caches(d, d[2:], official_unavailable=["zz"])
    with pytest.raises(ValueError):
        cl.scene_cache_path("a", "nope")
    with pytest.raises(ValueError):
        cl.quicklook_path("a", "backscatter")
    assert cl.default_d2(_d(20)) == _d(20)[10:] and cl.default_d2(d) == []


def test_cache_list_names_agree_with_the_code():
    assert cl.scene_cache_path("s1", "geometry") == xview3.cache_path(cl.CACHE_ROOT, "s1", "geometry").as_posix()
    assert cl.D1_SIZE == rule_v3.D1_SIZE and cl.D_SIZE == rule_v3.D_SIZE
    assert cl.PHASE1_LOG == rule_v3.G0X_LOG["D"] == x_holds.G0X_LOG_REL["validation"]
    assert cl.PHASE1_SECTION == xrun.PHASE1_SECTION and cl.log_key("c2x") == "phase1.c2x"
    assert dataclasses.is_dataclass(cl.CacheEntry) or hasattr(cl.CacheEntry, "_fields")
    assert cl.STAGES == ("p1", "all") and cl.ROUNDS == ("R1", "R2a", "R2b")


# ------------------------------------------------------------------ code round R3, S1 (13): the cache hashes


#: stand-in backbone file names (the S-CLS test worlds substitute their own names the same way)
_S113_NAMES = ("tiny_googlenet.pth", "tiny_resnet50.pth")
_S113_UTC = "2026-12-10T12:00:00Z"
_S113_CROPS = (("images/train/a.png", b"png a"), ("images/val/b.png", b"png b"), ("labels/train/a.txt", b"0 0.5 0.5"))


def _indep_folder_digest(root: Path):
    """The folder digest of the cache_hashes format, built here without x_cachelist: every regular file under
    the folder except .DS_Store, as "<relative POSIX name>\\t<SHA-256>\\n" lines sorted by name, hashed whole."""
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f != ".DS_Store":
                p = Path(dirpath) / f
                rows.append((p.relative_to(root).as_posix(), _sha(p.read_bytes())))
    rows.sort()
    return {"n_files": len(rows), "sha256": _sha("".join(f"{r}\t{h}\n" for r, h in rows).encode("utf-8"))}


def _indep_record_sha(value) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))


def _s113_world(root: Path, *, n=11, c10=False, c11=False, g2_failed=False, unavailable=(), names=None):
    """A synthetic project with every cache of the stage-all list of a D of ``n`` scenes (D2 = the scenes after
    the first 10), a phase1 section with the records the list names and a passing stage-all verification record
    whose cache_hashes block is built with an independent hashlib (the format is pinned, not re-derived)."""
    d = _d(n)
    names = tuple(names or (cl.CLS_CHECKPOINT, cl.CLS_FALLBACK_CHECKPOINT))
    proj = root / "proj"
    unav = [s for s in d if s in unavailable]
    args = {"d_order": list(d), "d2": list(d[10:]), "official_unavailable": unav, "c10": c10, "c11": c11,
            "g2_failed": g2_failed, "backbone": names[int(c11)]}
    entries = [e._replace(path=f"weights/{names[int(c11)]}") if e.kind == "scls_backbone" else e
               for e in cl.required_caches(d, d[10:], stage="all", official_unavailable=unav, c10=c10, c11=c11,
                                           g2_failed=g2_failed)]
    section = {"pass_a": {s: {"kind": "pass_a_scene", "official_status": "unavailable" if s in unav else "ok"}
                          for s in d},
               "g2": {"kind": "g2", "passed": not g2_failed}, "c11": {"kind": "c11", "in_force": c11}}
    if c10:
        section["c10"] = {"kind": "c10", "fix": "DEVIATIONS entry 30"}
    if g2_failed:
        section["g2_failed"] = {"kind": "g2_failed", "reason": "no_fix_found"}
    files = {}
    for i, e in enumerate(entries):
        if e.form == "file":
            data = f"{e.kind} {e.path} {i}".encode()
            p = proj.joinpath(*e.path.split("/"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files[e.path] = _sha(data)
        elif e.form == "log_key":
            section.setdefault(e.key.split(".", 1)[1], {"kind": e.kind, "n": i, "value": 0.25})
    crop = proj / "cache" / "xview3_crops"
    for rel, data in _S113_CROPS:
        (crop / rel).parent.mkdir(parents=True, exist_ok=True)
        (crop / rel).write_bytes(data)
    folders = {e.path: _indep_folder_digest(proj / e.path) for e in entries if e.form == "folder"}
    records = {e.key: _indep_record_sha(section[e.key.split(".", 1)[1]]) for e in entries if e.form == "log_key"}
    rec = {"kind": "verification", "utc": _S113_UTC, "rule_version": "4.0", "stage": "all",
           "gate_report_sha256": GATE_A, "ok": True, "n_files": len(files), "n_files_ok": len(files), "n_problems": 0,
           "problems": [],
           "parts": {"p1": {"ok": True, "chosen": "V1"}, "learning": {"ok": True, "rounds": ["R2a", "R2b"]}},
           "cache_hashes": {"list_id": cl.LIST_ID, "args": args, "files": files, "folders": folders,
                            "records": records}}
    section["events"] = [  # a released stop, a supersede and a stage-p1 verification come before the record
        {"kind": "stop", "utc": "2026-12-09T10:00:00Z", "step": "c2x", "reason": "verification_failed"},
        {"kind": "release", "utc": "2026-12-09T10:30:00Z", "stop_index": 0, "reason": "r", "fix": "f"},
        {"kind": "supersede", "utc": "2026-12-09T11:00:00Z", "file": f"cache/xview3/{d[0]}/labels.npz"},
        {"kind": "verification", "utc": "2026-12-10T11:00:00Z", "stage": "p1", "ok": True, "n_problems": 0},
        rec]
    section["reruns"] = [{"key": ["g1"], "reason": "r", "fix": "f", "utc": "2026-12-09T12:00:00Z", "previous": {}}]
    return SimpleNamespace(proj=proj, d=d, names=names, args=args, entries=entries, section=section, rec=rec,
                           index=4, files=files, folders=folders, records=records)


def _no_hashing(monkeypatch) -> list:
    """sha256_file and folder_digest of x_cachelist record every call and refuse it."""
    calls = []

    def refuse(p):
        calls.append(os.fspath(p))
        raise AssertionError("the cache check hashed a file")

    monkeypatch.setattr(cl, "sha256_file", refuse)
    monkeypatch.setattr(cl, "folder_digest", refuse)
    return calls


def test_s1_13_sha256_file_hashes_regular_files_only(tmp_path):
    data = bytes(range(256)) * (3 * 4096 + 7)  # a little over 3 MiB: several 1 MiB chunks and a partial one
    p = tmp_path / "big.bin"
    p.write_bytes(data)
    assert cl.sha256_file(p) == _sha(data) == cl.sha256_file(str(p))
    (tmp_path / "empty").write_bytes(b"")
    assert cl.sha256_file(tmp_path / "empty") == _sha(b"")
    (tmp_path / "link.bin").symlink_to(p)
    (tmp_path / "folder").mkdir()
    for bad in (tmp_path / "link.bin", tmp_path / "folder"):
        with pytest.raises(ValueError) as e:
            cl.sha256_file(bad)
        assert str(tmp_path) not in str(e.value)  # the message names no absolute path
    with pytest.raises(FileNotFoundError):
        cl.sha256_file(tmp_path / "missing.bin")
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    with pytest.raises(ValueError):
        cl.sha256_file(tmp_path / "dangling")


def test_s1_13_record_sha256_is_canonical_json():
    assert cl.record_sha256({"b": 1, "a": [1.5, None, True]}) == cl.record_sha256({"a": [1.5, None, True], "b": 1})
    assert cl.record_sha256({"b": 1, "a": "\u00e9"}) == _sha(b'{"a":"\\u00e9","b":1}')
    assert cl.record_sha256({"k": {"z": 0, "y": [2, "x"]}}) == _sha(b'{"k":{"y":[2,"x"],"z":0}}')
    assert cl.record_sha256([]) == _sha(b"[]") and cl.record_sha256(None) == _sha(b"null")
    assert cl.record_sha256({"a": 1}) != cl.record_sha256({"a": 1.0}) != cl.record_sha256({"a": "1"})
    for bad in ({"a": float("nan")}, {"a": float("inf")}):
        with pytest.raises(ValueError):
            cl.record_sha256(bad)
    with pytest.raises(TypeError):
        cl.record_sha256({"a": {1, 2}})


def test_s1_13_folder_digest_walks_regular_files_skips_ds_store_and_refuses_links(tmp_path):
    top = tmp_path / "crops"
    for rel, data in (("b.txt", b"b"), ("a/z.png", b"z"), ("a/b/c.png", b"c"), ("a.b", b"ab"), ("Zed", b"cap")):
        (top / rel).parent.mkdir(parents=True, exist_ok=True)
        (top / rel).write_bytes(data)
    rows = sorted([("b.txt", _sha(b"b")), ("a/z.png", _sha(b"z")), ("a/b/c.png", _sha(b"c")), ("a.b", _sha(b"ab")),
                   ("Zed", _sha(b"cap"))])
    want = (5, _sha("".join(f"{r}\t{h}\n" for r, h in rows).encode("ascii")))
    assert [r for r, _ in rows] == ["Zed", "a.b", "a/b/c.png", "a/z.png", "b.txt"]  # code-point order
    assert cl.folder_digest(top) == want == cl.folder_digest(str(top))
    assert want == tuple(_indep_folder_digest(top).values())
    (top / "a" / "empty_folder").mkdir()
    (top / ".DS_Store").write_bytes(b"finder")
    (top / "a" / "b" / ".DS_Store").write_bytes(b"finder 2")
    assert cl.folder_digest(top) == want  # empty folders and Finder's metadata are not part of the digest
    (top / "a" / "b" / "c.png").write_bytes(b"C")
    assert cl.folder_digest(top)[0] == 5 and cl.folder_digest(top) != want
    (top / "a" / "b" / "c.png").write_bytes(b"c")
    (top / "a" / "new.png").write_bytes(b"")
    assert cl.folder_digest(top)[0] == 6
    (top / "a" / "new.png").unlink()
    assert cl.folder_digest(top) == want
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cl.folder_digest(empty) == (0, _sha(b""))
    for make in (lambda: (top / "a" / "l.png").symlink_to(top / "b.txt"),
                 lambda: (top / "a" / "ldir").symlink_to(top / "a" / "b", target_is_directory=True),
                 lambda: (top / "a" / ".DS_Store_link").symlink_to(tmp_path / "nowhere"),
                 lambda: os.mkfifo(top / "a" / "fifo")):
        make()
        with pytest.raises(ValueError) as e:
            cl.folder_digest(top)
        assert str(tmp_path) not in str(e.value)
        for name in ("l.png", "ldir", ".DS_Store_link", "fifo"):
            if os.path.lexists(top / "a" / name):
                os.unlink(top / "a" / name)
        assert cl.folder_digest(top) == want
    (tmp_path / "top_link").symlink_to(top, target_is_directory=True)
    (tmp_path / "file").write_bytes(b"x")
    for bad in (tmp_path / "top_link", tmp_path / "file"):
        with pytest.raises(ValueError):
            cl.folder_digest(bad)
    with pytest.raises(FileNotFoundError):
        cl.folder_digest(tmp_path / "missing")
    (top / "a" / "tab\tname").write_bytes(b"t")
    with pytest.raises(ValueError):
        cl.folder_digest(top)


def test_s1_13_list_entries_follow_required_caches_with_the_chosen_backbone_name():
    d = _d()
    args = {"d_order": d, "d2": d[10:], "official_unavailable": [], "c10": False, "c11": False, "g2_failed": False,
            "backbone": cl.CLS_CHECKPOINT}
    assert cl.ARGS_FIELDS == ("d_order", "d2", "official_unavailable", "c10", "c11", "g2_failed", "backbone")
    assert cl.CACHE_HASHES_KEY == "cache_hashes"
    assert cl.CACHE_HASHES_FIELDS == ("list_id", "args", "files", "folders", "records")
    assert cl.list_entries(args) == cl.required_caches(d, d[10:], stage="all")
    full = dict(args, official_unavailable=[d[2]], c10=True, c11=True, g2_failed=True, backbone=_S113_NAMES[1])
    got = cl.list_entries(full, backbone_names=_S113_NAMES)
    ref = cl.required_caches(d, d[10:], stage="all", official_unavailable=[d[2]], c10=True, c11=True, g2_failed=True)
    assert [e.path for e in got if e.kind == "scls_backbone"] == ["weights/tiny_resnet50.pth"]
    assert [e for e in got if e.kind != "scls_backbone"] == [e for e in ref if e.kind != "scls_backbone"]
    assert [e.kind for e in got] == [e.kind for e in ref]
    plain = cl.list_entries(dict(args, backbone=_S113_NAMES[0]), backbone_names=_S113_NAMES)
    assert [e.path for e in plain if e.kind == "scls_backbone"] == ["weights/tiny_googlenet.pth"]
    for bad in (dict(args, c10=1), dict(args, c11="yes"), dict(args, backbone=cl.CLS_FALLBACK_CHECKPOINT),
                dict(args, backbone="a/b.pth"), dict(args, d2=d[9:19]), dict(args, d_order="v00x"),
                dict(args, official_unavailable=["zz"]), dict(args, extra=1),
                {k: v for k, v in args.items() if k != "g2_failed"}, [args], None):
        with pytest.raises((TypeError, ValueError)):
            cl.list_entries(bad)
    with pytest.raises((TypeError, ValueError)):
        cl.list_entries(args, backbone_names=("a/b.pth", "c.pth"))


def test_s1_13_latest_verification_is_the_last_stage_all_verification_event():
    others = [{"kind": "verification", "stage": "p1"}, {"kind": "verification", "stage": "learning"}]
    for section in ({}, {"events": []}, {"events": "not a list"}, [], None, {"events": others}):
        assert cl.latest_verification(section) is None
    ev = [{"kind": "verification", "stage": "all", "ok": True, "utc": "a"}, "junk",
          {"kind": "verification", "stage": "learning"}, {"kind": "verification", "stage": "all", "ok": False},
          {"kind": "stop", "stage": "all"}, {"kind": "read_only"}]
    assert cl.latest_verification({"events": ev}) == (3, ev[3])
    assert cl.latest_verification({"events": ev[:3]}) == (0, ev[0])


def test_s1_13_a_cache_hashes_block_built_with_an_independent_hashlib_passes(tmp_path):
    for i, kw in enumerate(({}, {"c10": True, "c11": True, "g2_failed": True, "unavailable": ("v03x",),
                                 "names": _S113_NAMES}, {"n": 4})):
        w = _s113_world(tmp_path / f"w{i}", **kw)
        assert cl.verification_problems(w.section, w.proj, w.d, backbone_names=w.names) == [], kw
        assert cl.verification_problems(w.section, str(w.proj), tuple(w.d), backbone_names=w.names) == []
        assert cl.latest_verification(w.section) == (w.index, w.rec)
        entries = cl.list_entries(w.args, backbone_names=w.names)
        assert tuple(w.entries) == entries
        assert set(w.files) == {e.path for e in entries if e.form == "file"}
        assert set(w.records) == {e.key for e in entries if e.form == "log_key"}
        assert set(w.folders) == {"cache/xview3_crops"} == {e.path for e in entries if e.form == "folder"}
    # a record written with stand-in backbone names needs those names: with the default names its arguments are not
    # valid (args.backbone is not the backbone file of args.c11)
    w1 = _s113_world(tmp_path / "w_names", c11=True, names=_S113_NAMES)
    [msg] = cl.verification_problems(w1.section, w1.proj, w1.d)
    assert "is incomplete" in msg and "list arguments are not valid" in msg
    w = _s113_world(tmp_path / "w_ds")
    (w.proj / "cache" / "xview3_crops" / ".DS_Store").write_bytes(b"finder")
    (w.proj / "cache" / "xview3_crops" / "images" / ".DS_Store").write_bytes(b"finder")
    assert cl.verification_problems(w.section, w.proj, w.d) == []
    # two problems at once: the differing caches come first, then the missing ones, each in list order
    (w.proj / "cache" / "xview3" / w.d[5] / "labels.npz").write_bytes(b"changed")
    (w.proj / "cache" / "xview3" / w.d[2] / "bmax.npz").write_bytes(b"changed")
    (w.proj / "weights" / "x_scls_400.pt").unlink()
    assert cl.verification_problems(w.section, w.proj, w.d) == [
        f"2 listed cache(s) differ from the verification record (first: cache/xview3/{w.d[2]}/bmax.npz)",
        "1 listed cache(s) missing or not regular files (first: weights/x_scls_400.pt)"]
    # rehash=False checks the record alone: no file call, even for a project that does not exist
    assert cl.verification_problems(w.section, tmp_path / "nowhere", w.d, rehash=False) == []


def test_s1_13_no_verification_record_of_stage_all(tmp_path, monkeypatch):
    w = _s113_world(tmp_path)
    calls = _no_hashing(monkeypatch)
    want = ["no verification record of stage all (x_phase1.py verify --stage all)"]
    for events in ([], w.section["events"][:4], [dict(w.rec, stage="learning")], [dict(w.rec, stage="p1")]):
        assert cl.verification_problems(dict(w.section, events=events), w.proj, w.d) == want
    for section in ({}, {"events": "x"}, [], None):
        assert cl.verification_problems(section, w.proj, w.d) == want
    assert calls == []


def _later(w, record):
    w.section["events"].append(record)


_S113_INCOMPLETE = {
    "ok_false": (lambda w: w.rec.update(ok=False), "ok is not true"),
    "n_problems": (lambda w: w.rec.update(n_problems=1), "n_problems is not 0"),
    "n_problems_missing": (lambda w: w.rec.pop("n_problems"), "n_problems is not 0"),
    "part_p1_not_ok": (lambda w: w.rec["parts"]["p1"].update(ok=False), "parts p1 and learning"),
    "learning_rounds_r2a_only": (lambda w: w.rec["parts"]["learning"].update(rounds=["R2a"]), "parts p1 and learning"),
    "no_parts": (lambda w: w.rec.pop("parts"), "parts p1 and learning"),
    "no_cache_hashes_P1_21_format": (lambda w: w.rec.pop("cache_hashes"), "no cache_hashes block"),
    "cache_hashes_not_an_object": (lambda w: w.rec.update(cache_hashes=[1]), "no cache_hashes block"),
    "list_id_differs": (lambda w: w.rec["cache_hashes"].update(list_id="x_cachelist 0"), "another cache list"),
    "args_not_valid": (lambda w: w.rec["cache_hashes"]["args"].update(c10=1), "list arguments are not valid"),
    "args_missing": (lambda w: w.rec["cache_hashes"].pop("args"), "list arguments are not valid"),
    "d_order_differs": (lambda w: w.d.__setitem__(-1, "v99x"), "args.d_order differs from D"),
    "d2_differs": (lambda w: w.rec["cache_hashes"]["args"].update(d2=[]), "args.d2"),
    "file_entry_missing": (lambda w: w.rec["cache_hashes"]["files"].pop(f"cache/xview3/{w.d[3]}/groups.npz"),
                           "1 listed cache(s) without a hash"),
    "files_not_an_object": (lambda w: w.rec["cache_hashes"].update(files=[]), "without a hash"),
    "extra_name": (lambda w: w.rec["cache_hashes"]["files"].update({"cache/xview3/zz/extra.npz": "a" * 64}),
                   "that the list does not name"),
    "hash_not_hex": (lambda w: w.rec["cache_hashes"]["files"].update({f"cache/xview3/{w.d[0]}/bmax.npz": "XYZ"}),
                     "not in the expected form"),
    "log_key_missing": (lambda w: w.rec["cache_hashes"]["records"].pop("phase1.g1"), "without a hash"),
    "crop_folder_missing": (lambda w: w.rec["cache_hashes"]["folders"].pop("cache/xview3_crops"), "without a hash"),
    "folder_count_not_an_integer": (lambda w: w.rec["cache_hashes"]["folders"]["cache/xview3_crops"].update(
        n_files=True), "not in the expected form"),
    "c10_arg_contradicts_record": (lambda w: w.section.update(c10={"kind": "c10"}), "args.c10"),
    "c11_arg_contradicts_record": (lambda w: w.section["c11"].update(in_force=True), "args.c11"),
    "g2_failed_arg_contradicts_g2": (lambda w: w.section["g2"].update(passed=False), "args.g2_failed"),
    "g2_failed_arg_contradicts_g2_failed": (lambda w: w.section.update(g2_failed={"kind": "g2_failed"}),
                                            "args.g2_failed"),
    "official_unavailable_contradicts_pass_a": (
        lambda w: w.section["pass_a"][w.d[3]].update(official_status="unavailable"), "args.official_unavailable"),
    "later_failed_stage_all": (
        lambda w: (_later(w, dict(w.rec, ok=False, n_problems=2, utc="2026-12-10T13:00:00Z")),
                   _later(w, {"kind": "stop", "step": "verify", "reason": "verification_failed"})), "ok is not true"),
    "supersede_after": (lambda w: _later(w, {"kind": "supersede", "file": "cache/xview3/x/labels.npz"}),
                        "a supersede record follows it (phase1 event 5)"),
    "stale_reason_after": (lambda w: _later(w, {"kind": "stale_reason", "module": "src/sarscreen/xmask.py"}),
                           "a stale_reason record follows it (phase1 event 5)"),
    "rerun_at_or_after": (lambda w: w.section["reruns"].append({"key": ["g1"], "utc": _S113_UTC}), "re-run"),
    "open_driver_hold": (lambda w: _later(w, {"kind": "stop", "step": "exit-report", "reason": "x"}),
                         "1 open driver hold(s) in the phase1 section (first: phase1 event 5)"),
    "release_names_a_later_stop": (lambda w: (w.section["events"][1].update(stop_index=1)), "open driver hold"),
    "record_without_time": (lambda w: w.rec.pop("utc"), "no time"),
}


@pytest.mark.parametrize("case", sorted(_S113_INCOMPLETE))
def test_s1_13_an_incomplete_verification_record_is_reported_without_hashing(tmp_path, monkeypatch, case):
    w = _s113_world(tmp_path)
    mutate, fragment = _S113_INCOMPLETE[case]
    mutate(w)
    calls = _no_hashing(monkeypatch)
    out = cl.verification_problems(w.section, w.proj, w.d)
    assert len(out) == 1 and out[0].startswith("the verification record of stage all (phase1 event "), out
    assert "is incomplete: " in out[0] and fragment in out[0], out
    assert calls == []  # an incomplete record is never re-hashed
    assert cl.verification_problems(w.section, w.proj, w.d, rehash=False) == out


def test_s1_13_more_than_five_reasons_are_cut_with_a_count(tmp_path):
    w = _s113_world(tmp_path)
    w.rec.update(ok=False, n_problems=3, utc=None)
    w.rec["parts"]["p1"]["ok"] = False
    w.rec["cache_hashes"]["args"]["d2"] = []
    w.section["c10"] = {"kind": "c10"}
    w.section["c11"]["in_force"] = True
    [msg] = cl.verification_problems(w.section, w.proj, w.d, rehash=False)
    assert msg.startswith("the verification record of stage all (phase1 event 4) is incomplete: ok is not true; ")
    assert msg.count("; ") == 4 and msg.endswith(" more)") and " (and " in msg


def _flip(p: Path):
    b = bytearray(p.read_bytes())
    b[0] ^= 1
    p.write_bytes(bytes(b))


def _relink(w, rel, tmp_path):
    p = w.proj / rel
    copy = tmp_path / "elsewhere.bin"
    copy.write_bytes(p.read_bytes())
    p.unlink()
    p.symlink_to(copy)


_S113_CHANGED = {
    "scene_cache_byte": (lambda w, t: _flip(w.proj / "cache" / "xview3" / w.d[0] / "geometry.npz"), "differ",
                         lambda w: f"cache/xview3/{w.d[0]}/geometry.npz", 1),
    "quicklook_removed": (lambda w, t: (w.proj / "cache" / "xview3_quicklooks" / f"{w.d[1]}_N.png").unlink(),
                          "missing or not regular", lambda w: f"cache/xview3_quicklooks/{w.d[1]}_N.png", 1),
    "scene_folder_removed": (lambda w, t: shutil.rmtree(w.proj / "cache" / "xview3" / w.d[2]),
                             "missing or not regular", lambda w: f"cache/xview3/{w.d[2]}/geometry.npz", 8),
    "crop_file_changed": (lambda w, t: _flip(w.proj / "cache" / "xview3_crops" / "images" / "train" / "a.png"),
                          "differ", lambda w: "cache/xview3_crops", 1),
    "crop_file_added": (lambda w, t: (w.proj / "cache" / "xview3_crops" / "images" / "val" / "c.png").write_bytes(
        b"png c"), "differ", lambda w: "cache/xview3_crops", 1),
    "crop_file_removed": (lambda w, t: (w.proj / "cache" / "xview3_crops" / "labels" / "train" / "a.txt").unlink(),
                          "differ", lambda w: "cache/xview3_crops", 1),
    "crop_link_added": (lambda w, t: (w.proj / "cache" / "xview3_crops" / "images" / "l.png").symlink_to(
        w.proj / "cache" / "xview3_crops" / "images" / "train" / "a.png"), "missing or not regular",
                        lambda w: "cache/xview3_crops", 1),
    "manifest_changed": (lambda w, t: _flip(w.proj / "cache" / "xview3_crops" / "manifest.json"), "differ",
                         lambda w: "cache/xview3_crops", 2),
    "weights_replaced_by_symlink": (lambda w, t: _relink(w, "weights/x_yolo11s_best.pt", t),
                                    "missing or not regular", lambda w: "weights/x_yolo11s_best.pt", 1),
    "sidecar_changed": (lambda w, t: (w.proj / "weights" / "x_yolo11s_best.pt.sha256").write_bytes(b"0" * 64),
                        "differ", lambda w: "weights/x_yolo11s_best.pt.sha256", 1),
    "scls_half_cache_changed": (lambda w, t: _flip(w.proj / "cache" / "xview3" / w.d[10] / "scls_half.npz"),
                                "differ", lambda w: f"cache/xview3/{w.d[10]}/scls_half.npz", 1),
    "phase1_record_edited": (lambda w, t: w.section["g1"].update(value=0.5), "differ", lambda w: "phase1.g1", 1),
    "phase1_record_key_order_only": (lambda w, t: w.section.update(g1=dict(reversed(list(w.section["g1"].items())))),
                                     None, None, 0),
    "phase1_record_removed": (lambda w, t: w.section.pop("c2x"), "missing or not regular", lambda w: "phase1.c2x", 1),
}


@pytest.mark.parametrize("case", sorted(_S113_CHANGED))
def test_s1_13_a_changed_or_missing_cache_is_named(tmp_path, case):
    w = _s113_world(tmp_path)
    mutate, what, first, n = _S113_CHANGED[case]
    mutate(w, tmp_path)
    out = cl.verification_problems(w.section, w.proj, w.d)
    if what is None:
        assert out == []
        return
    text = {"differ": "differ from the verification record", "missing or not regular": "missing or not regular files"}
    assert out == [f"{n} listed cache(s) {text[what]} (first: {first(w)})"]
    assert cl.verification_problems(w.section, w.proj, w.d, rehash=False) == []


def test_s1_13_write_bits_are_checked_once_a_read_only_record_exists(tmp_path):
    w = _s113_world(tmp_path)
    listed = [w.proj / name for name in w.files]
    assert all(os.lstat(p).st_mode & 0o222 for p in listed)
    assert cl.verification_problems(w.section, w.proj, w.d) == []  # writable files are fine before the seal
    w.section["events"] += [{"kind": "exit_report"}, {"kind": "read_only", "utc": "2026-12-10T12:30:00Z"},
                            {"kind": "read_only", "utc": "2026-12-10T12:40:00Z"}]
    first = next(iter(w.files))
    assert cl.verification_problems(w.section, w.proj, w.d) == [
        f"{len(listed)} listed cache file(s) still writable although the caches are read-only since phase1 event 6 "
        f"(first: {first})"]
    assert cl.verification_problems(w.section, w.proj, w.d, rehash=False) == []
    for p in listed:
        os.chmod(p, 0o444)
    assert cl.verification_problems(w.section, w.proj, w.d) == []
    os.chmod(w.proj / "weights" / "x_scls_800.pt", 0o640)  # one write bit is enough
    os.chmod(w.proj / "cache" / "xview3_crops" / "images" / "train" / "a.png", 0o644)  # in the folder: not checked
    assert cl.verification_problems(w.section, w.proj, w.d) == [
        "1 listed cache file(s) still writable although the caches are read-only since phase1 event 6 "
        "(first: weights/x_scls_800.pt)"]
    _flip_ro = w.proj / "cache" / "xview3" / w.d[0] / "labels.npz"
    os.chmod(_flip_ro, 0o644)
    _flip(_flip_ro)
    out = cl.verification_problems(w.section, w.proj, w.d)
    assert out[0] == f"1 listed cache(s) differ from the verification record (first: cache/xview3/{w.d[0]}/labels.npz)"
    assert out[1].startswith("2 listed cache file(s) still writable") and out[1].endswith(
        f"(first: cache/xview3/{w.d[0]}/labels.npz)")


def test_s1_13_the_cache_check_refuses_the_real_project_in_a_test_before_any_file_call(tmp_path, monkeypatch):
    w = _s113_world(tmp_path)
    assert cl.REAL_PROJECT == x_holds.PROJECT == xroot.PROJECT and cl.TEST_ENV == "PYTEST_CURRENT_TEST"
    assert issubclass(cl.RealProjectRefused, PermissionError)
    calls = _no_hashing(monkeypatch)
    hits = []
    real = {name: getattr(os, name) for name in ("lstat", "stat", "open", "scandir", "listdir")}
    root = os.path.normpath(os.fspath(cl.REAL_PROJECT)).casefold()

    def watch(fn):
        # blocking, not recording only: a file call on the project folder fails the test before it is made
        def wrapped(p=".", *a, **k):
            s = os.fsdecode(os.fspath(p)) if isinstance(p, (str, bytes, os.PathLike)) else ""
            s = os.path.normpath(os.path.abspath(s)).casefold() if s else ""
            if s and (s == root or s.startswith(root + os.sep)):
                hits.append(s)
                raise AssertionError("the cache check made a file call in the project folder")
            return fn(p, *a, **k)
        return wrapped

    with monkeypatch.context() as m:
        for name, fn in real.items():
            m.setattr(os, name, watch(fn))
        for project in (cl.REAL_PROJECT, str(cl.REAL_PROJECT), cl.REAL_PROJECT / "cache",
                        str(cl.REAL_PROJECT).upper() if sys.platform == "darwin" else cl.REAL_PROJECT):
            for section in (w.section, {}):
                with pytest.raises(cl.RealProjectRefused):
                    cl.verification_problems(section, project, w.d)
                with pytest.raises(cl.RealProjectRefused):
                    cl.verification_problems(section, project, w.d, rehash=False)
        assert calls == [] and hits == []
        # outside a test run the project is the normal argument; an empty section needs no file call, and the
        # blocking watchers above would fail the test before any call in the project folder were made
        m.delenv(cl.TEST_ENV)
        assert cl.verification_problems({}, cl.REAL_PROJECT, w.d) == [
            "no verification record of stage all (x_phase1.py verify --stage all)"]
    assert hits == []


def test_s1_13_x_cachelist_stays_standard_library_only(tmp_path):
    src = Path(cl.__file__).read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert "hashlib" in mods and all(m == "__future__" or m in sys.stdlib_module_names for m in mods), mods
    assert src.isascii() and "\u2014" not in src and "\u2013" not in src and SEP not in src
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import x_cachelist as c; from pathlib import Path; "
            "p = Path(sys.argv[2]); (p / 'f' / 'g').mkdir(parents=True); (p / 'f' / 'g' / 'a').write_bytes(b'x'); "
            "out = [c.sha256_file(p / 'f' / 'g' / 'a'), list(c.folder_digest(p / 'f')), c.record_sha256({'a': 1}), "
            "c.verification_problems({}, p, ['v1'])]; "
            "print(json.dumps([out, sorted(m for m in sys.modules if m.split('.')[0] in ('sarscreen', 'numpy', "
            "'x_holds', 'x_g0x', 'x_download', 'x_phase1', 'torch'))]))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(xroot.PROJECT / "scripts"), str(tmp_path)], cwd=tmp_path, env=env,
                  capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out, loaded = json.loads(r.stdout)
    assert loaded == [] and out[0] == _sha(b"x") and out[1] == [1, _sha(f"g/a\t{_sha(b'x')}\n".encode())]
    assert out[2] == _sha(b'{"a":1}') and out[3] == ["no verification record of stage all (x_phase1.py verify "
                                                     "--stage all)"]


def test_r3_record_kinds_are_fixed_by_the_contract():
    """Code round R3 (contract): the four phase1 record kinds of the exit tools, new to the earlier rounds."""
    assert xrun.R3_RECORD_KINDS == ("read_only", "exit_report", "remove_d_move", "remove_d")
    earlier = xrun.R1_RECORD_KINDS + xrun.R2A_RECORD_KINDS + xrun.R2B_RECORD_KINDS + xrun.R2C_RECORD_KINDS
    assert not set(xrun.R3_RECORD_KINDS) & set(earlier) and len(set(xrun.R3_RECORD_KINDS)) == 4


def test_r4_record_kinds_follow_the_r3_kinds_and_an_interrupted_run_ends_with_exit_3():
    """Code round R4a (INTERFACES.md section 20.5; DEC22 items 9 and 10): the thirteen phase-2 kinds are appended
    after the R3 kinds at the end of sarscreen.xrun, so every earlier kind keeps its offset (later rounds append
    after them); make_record takes each; the interrupted record of a Ctrl-C ends a run with exit 3 (like a pause or
    an internal error, never a hold); no other phase-2 kind ends a run."""
    want = ("p2_preconditions", "p2_env", "t_sets", "locations", "pass_t_scene", "d_cells_scene",
            "t_item8_completion", "t_raster_check", "t_verification", "t_read_only", "t_rerun", "guard_open",
            "interrupted")
    assert xrun.P2_RECORD_KINDS == want and xrun.R4_RECORD_KINDS is xrun.P2_RECORD_KINDS
    earlier = (xrun.R1_RECORD_KINDS + xrun.R2A_RECORD_KINDS + xrun.R2B_RECORD_KINDS + xrun.R2C_RECORD_KINDS
               + xrun.R3_RECORD_KINDS)
    n = len(earlier)
    assert xrun.RECORD_KINDS[:n] == earlier and xrun.RECORD_KINDS[n:n + len(want)] == want
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS) and not set(want) & set(earlier)
    for kind in want:
        assert xrun.make_record(kind, n=1)["kind"] == kind
    with pytest.raises(ValueError):
        xrun.make_record("pass_t")  # the record group is a key, the kind is pass_t_scene
    assert xrun.exit_code_for("interrupted") == xrun.EXIT_INTERNAL == xrun.EXIT_PAUSE == 3
    assert xrun.exit_code_for("disk_pause") == xrun.exit_code_for("internal_error") == 3
    assert xrun.exit_code_for("stop") == xrun.EXIT_STOP
    for kind in set(want) - {"interrupted"}:
        with pytest.raises(ValueError):
            xrun.exit_code_for(kind)


def test_r5_record_kinds_follow_the_r4_kinds():
    """Code round R5 (DEC25 item 3 (l)): the record kinds of the three learned steps, <record group>_scene, are
    appended after the phase-2 kinds of R4, so every earlier kind keeps its offset; make_record takes each, the name
    of a record group is no kind, and none of them ends a run."""
    want = ("scls_t_scene", "det_t_scene", "sdet_t_scene")
    assert xrun.R5_RECORD_KINDS == want == tuple(f"{g}_scene" for g in ("scls_t", "det_t", "sdet_t"))
    assert {"scls_t", "det_t", "sdet_t"} <= set(tcl.RECORD_GROUPS)
    n = xrun.RECORD_KINDS.index(xrun.P2_RECORD_KINDS[-1]) + 1
    assert xrun.RECORD_KINDS[n - len(xrun.P2_RECORD_KINDS):n] == xrun.P2_RECORD_KINDS
    assert xrun.RECORD_KINDS[n:n + len(want)] == want
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    for kind in want:
        assert xrun.make_record(kind, n=1)["kind"] == kind
        with pytest.raises(ValueError):
            xrun.make_record(kind.removesuffix("_scene"))
        with pytest.raises(ValueError):
            xrun.exit_code_for(kind)


def test_r6a_record_kinds_follow_the_r5_kinds():
    """Code round R6a (DEC27): the kinds of the label store and of the calibration runner are appended after the R5
    kinds, so every earlier kind keeps its offset; make_record takes each and none of them ends a run."""
    want = ("t_labels", "t_labels_read_only", "t_item15", "gate_v", "gate_v_accepted", "e1", "designs")
    assert xrun.R6A_RECORD_KINDS == want
    n = xrun.RECORD_KINDS.index(xrun.R5_RECORD_KINDS[-1]) + 1
    assert xrun.RECORD_KINDS[n - len(xrun.R5_RECORD_KINDS):n] == xrun.R5_RECORD_KINDS
    assert xrun.RECORD_KINDS[n:n + len(want)] == want
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    for kind in want:
        assert xrun.make_record(kind, n=1)["kind"] == kind
        with pytest.raises(ValueError):
            xrun.exit_code_for(kind)

def test_r6b_record_kinds_follow_the_r6a_kinds():
    """Code round R6b (DEC29): the five kinds of scripts/x_table1.py, appended after the R6a kinds."""
    want = ("table1_rows", "table1_match", "table1_f1", "family", "decisions")
    assert xrun.R6B_RECORD_KINDS == want
    n = xrun.RECORD_KINDS.index(xrun.R6A_RECORD_KINDS[-1]) + 1
    assert xrun.RECORD_KINDS[n - len(xrun.R6A_RECORD_KINDS):n] == xrun.R6A_RECORD_KINDS
    assert xrun.RECORD_KINDS[n:n + len(want)] == want
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    for kind in want:
        assert xrun.make_record(kind, n=1)["kind"] == kind
        with pytest.raises(ValueError):
            xrun.exit_code_for(kind)


def test_r8b_record_kinds_follow_the_r8a_kinds():
    """Code round R8b (DEC33 items 2 and 11): the kinds of scripts/x_report.py, the two events last, appended after the
    R8a kinds; make_record takes each, none ends a run, and none is the name of a module of the project or of a
    function that the caller scans of tests/test_xp2calib.py look for (they count string constants)."""
    import test_xp2calib as scans

    want = ("results_report", "results_figures", "results_read_only", "t_final_verification", "p2_exit_report")
    assert xrun.R8B_RECORD_KINDS == want
    n = xrun.RECORD_KINDS.index(xrun.R8A_RECORD_KINDS[-1]) + 1
    assert xrun.RECORD_KINDS[n - len(xrun.R8A_RECORD_KINDS):n] == xrun.R8A_RECORD_KINDS
    assert xrun.RECORD_KINDS[n:n + len(want)] == want
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    for kind in want:
        assert xrun.make_record(kind, n=1)["kind"] == kind
        with pytest.raises(ValueError):
            xrun.exit_code_for(kind)
    stems = {p.stem for top in ("src/sarscreen", "scripts") for p in (xroot.PROJECT / top).glob("*.py")}
    named = {f for table in scans.CALLERS.values() for f in table} | set(scans.CALLERS)
    assert not set(want) & (stems | named) and "x_secondary" in stems


# ------------------------------------------------------------------ Phase1Log made section-generic (code round R4a)


def test_phase1_log_messages_names_and_trash_prefix_stay_as_they_were():
    """M12 of the R4 design critique: making Phase1Log section-generic changes no byte of phase 1. Pinned here
    (this test passes on the code before code round R4a as well): the section written, the default log, every
    message that names the section, the summary file name, the Trash name prefix of the supersede protocol, and
    records written exactly as given (no stamped field)."""
    path = x_holds.default_log("validation")
    log = xrun.Phase1Log()
    assert log.path == path and path.name == "x_day1_checks.json"
    rec = xrun.make_record("stop", step="pass-a v1", reason="item7", scene="v1")
    assert log.append_event(rec) == rec
    out = log.write_once(("pass_a", "v1"), xrun.make_record("pass_a_scene", scene="v1"))
    assert out["record"] == log.get("pass_a", "v1") and set(out["record"]) == {"kind", "utc", "rule_version", "scene"}
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"phase1"} and data["phase1"]["events"] == [rec]
    with pytest.raises(ValueError) as e:
        log.write_once("events", xrun.make_record("c1", in_force=False))
    assert str(e.value) == "'events' is reserved in the phase1 section"
    for bad, msg in ((True, "a release names the index of a stop record in the phase1 events"),
                     (5, "phase1 event 5 is not a stop record")):
        with pytest.raises(xrun.RunRefused) as e:
            log.release(bad, reason="seen", fix="decision 1")
        assert str(e.value) == msg
    rel = log.release(0, reason="seen", fix="decision 1")
    assert set(rel) == {"kind", "utc", "rule_version", "stop_index", "stop", "reason", "fix"}
    with pytest.raises(xrun.RunRefused) as e:
        log.release(0, reason="again", fix="decision 2")
    assert str(e.value) == "the stop record at phase1 event 0 is released already"
    log.write_once("c2x", xrun.make_record("c2x", choice="V1", gate_report_sha256=GATE_A), verdict_fields=("choice",))
    with pytest.raises(xrun.ChangedOnRerun):
        log.write_once("c2x", xrun.make_record("c2x", choice="V2", gate_report_sha256=GATE_B),
                       rerun=xrun.Rerun("r", "f"), verdict_fields=("choice",))
    stop = log.read()["events"][-1]
    assert stop["reason"] == "changed_on_rerun" and "power" not in stop and "peak_rss_bytes" not in stop
    text = log.write_summary("phase-1 check", ["a line"])
    summary = path.with_name("x_day1_checks_phase1_summary.txt")
    assert xrun.phase1_summary_path(path) == summary and summary.read_text(encoding="utf-8").startswith(
        text.splitlines()[0])
    path.write_text(json.dumps({"phase1": []}), encoding="utf-8")
    with pytest.raises(xrun.RunRefused) as e:
        log.read()
    assert str(e.value) == "x_day1_checks.json: the phase1 section is not a JSON object"
    p = xrun.cache_root() / "v1" / "bmax.npz"
    xrun.atomic_write_bytes(p, b"old")
    moved = xrun.move_to_trash(p, label="v1_bmax")
    assert moved.startswith("Trash/x_phase1_superseded_v1_bmax_") and moved.endswith(".npz")


def test_phase1_log_messages_on_the_project_log_stay_as_they_were(monkeypatch):
    """The refusals of the phase-1 log and its summary name "phase-1 log" and "phase-1 summary" as before."""
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", x_holds.PROJECT)
    with pytest.raises(xrun.ProjectPathRefused) as e:
        xrun.Phase1Log()
    assert str(e.value) == "phase-1 log lies in the project folder, which no test may write or read"


class _StampedLog(xrun.Phase1Log):
    """A Phase1Log subclass of the shape code round R4a gives sarscreen.xp2run.Phase2Log (another section, split,
    summary suffix, wording, Trash prefix and a stamp hook), independent of xp2run."""

    SECTION = "phase2"
    LOG_SPLIT = "public"
    SUMMARY_SUFFIX = "_phase2_summary.txt"
    WHAT = "phase-2 log"
    TRASH_PREFIX = "x_phase2_superseded_"
    calls: list = []

    def _stamp_fields(self) -> dict:
        type(self).calls.append("stamp")
        return {"power": {"powermode": "2"}, "peak_rss_bytes": 7}


def test_phase1_log_is_section_generic_for_a_subclass(monkeypatch):
    """Code round R4a (INTERFACES.md section 20.11, M12): Phase1Log reads its section, default split, summary
    suffix, wording and Trash prefix from class attributes, and merges the fields of its _stamp_fields hook ({} in
    Phase1Log) under the caller's fields into every record that append_event, write_once (the changed_on_rerun stop
    included) and release write; the hook runs once per write call, before x_g0x.update_log."""
    assert (xrun.Phase1Log.SECTION, xrun.Phase1Log.LOG_SPLIT, xrun.Phase1Log.SUMMARY_SUFFIX, xrun.Phase1Log.WHAT,
            xrun.Phase1Log.TRASH_PREFIX) == ("phase1", "validation", "_phase1_summary.txt", "phase-1 log",
                                             "x_phase1_superseded_")
    assert xrun.PHASE1_SECTION == xrun.Phase1Log.SECTION and xrun.SUMMARY_SUFFIX == xrun.Phase1Log.SUMMARY_SUFFIX
    assert xrun.TRASH_PREFIX == xrun.Phase1Log.TRASH_PREFIX
    p1 = xrun.Phase1Log()
    assert p1._stamp_fields() == {} and p1.summary_path() == xrun.phase1_summary_path(p1.path)
    order: list = []
    real_update = x_g0x.update_log

    def spy(log_path, fn, **kw):
        order.append(("update", kw.get("section")))
        return real_update(log_path, fn, **kw)

    monkeypatch.setattr(x_g0x, "update_log", spy)
    monkeypatch.setattr(_StampedLog, "calls", order)
    pub = x_holds.default_log("public")
    _seed_public = {"g0x": {"accepted": ["t1"]}}
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(_seed_public), encoding="utf-8")
    log = _StampedLog()
    assert log.path == pub and log.summary_path() == pub.with_name("x_phase2_checks_phase2_summary.txt")
    ev = log.append_event(xrun.make_record("stop", step="pass-t t1", reason="item7", scene="t1"))
    assert order == ["stamp", ("update", "phase2")]
    assert ev["power"] == {"powermode": "2"} and ev["peak_rss_bytes"] == 7 and ev["reason"] == "item7"
    own = log.append_event(xrun.make_record("member_log", step="pass-t", power={"powermode": "own"}))
    assert own["power"] == {"powermode": "own"} and own["peak_rss_bytes"] == 7  # the caller's field is kept
    del order[:]
    rec = log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=False,
                                                              gate_report_sha256=GATE_A), verdict_fields=("cx3",))
    assert order == ["stamp", ("update", "phase2")] and rec["record"]["power"] == {"powermode": "2"}
    del order[:]
    with pytest.raises(xrun.ChangedOnRerun):
        log.write_once(("pass_t", "t1"), xrun.make_record("pass_t_scene", scene="t1", cx3=True,
                                                          gate_report_sha256=GATE_B),
                       rerun=xrun.Rerun("halo fix", "stale_reason:3"), verdict_fields=("cx3",))
    assert order == ["stamp", ("update", "phase2")]
    data = json.loads(pub.read_text(encoding="utf-8"))
    assert data["g0x"] == _seed_public["g0x"] and set(data) == {"g0x", "phase2"}
    sec = data["phase2"]
    stop = sec["events"][-1]
    assert stop["reason"] == "changed_on_rerun" and stop["power"] == {"powermode": "2"} and stop["peak_rss_bytes"] == 7
    assert sec["pass_t"]["t1"]["cx3"] is False and log.read() == sec
    # messages name the section of the subclass
    with pytest.raises(ValueError) as e:
        log.write_once("events", xrun.make_record("t_sets", n=1))
    assert str(e.value) == "'events' is reserved in the phase2 section"
    for bad, msg in ((True, "a release names the index of a stop record in the phase2 events"),
                     (1, "phase2 event 1 is not a stop record")):
        with pytest.raises(xrun.RunRefused) as e:
            log.release(bad, reason="seen", fix="stale_reason:1")
        assert str(e.value) == msg
    assert [h["index"] for h in log.open_holds()] == [0, 2]
    del order[:]
    rel = log.release(0, reason="the member is back", fix="deviations:31", note="synthetic")
    assert order == ["stamp", ("update", "phase2")]
    assert rel["power"] == {"powermode": "2"} and rel["stop_index"] == 0 and rel["note"] == "synthetic"
    with pytest.raises(xrun.RunRefused) as e:
        log.release(0, reason="again", fix="deviations:32")
    assert str(e.value) == "the stop record at phase2 event 0 is released already"
    assert [h["index"] for h in log.open_holds()] == [2]
    # the summary goes to <stem>_phase2_summary.txt; the supersede protocol names the Trash file with the prefix
    log.write_summary("phase-2 check", ["a line"])
    assert pub.with_name("x_phase2_checks_phase2_summary.txt").is_file()
    assert not xrun.phase1_summary_path(pub).exists()
    p = xrun.cache_root() / "t1" / "bmax.npz"
    xrun.atomic_write_bytes(p, b"old")
    sup = xrun.supersede_file(p, supersede=True, reason="r", fix="f", record_name="cache/xview3/t1/bmax.npz",
                              scene="t1", log=log)
    assert sup["moved_to"].startswith("Trash/x_phase2_superseded_t1_bmax_") and sup["power"] == {"powermode": "2"}
    pub.write_text(json.dumps({"phase2": 3}), encoding="utf-8")
    with pytest.raises(xrun.RunRefused) as e:
        log.read()
    assert str(e.value) == "x_phase2_checks.json: the phase2 section is not a JSON object"
    # the summary and log guards name the subclass's wording
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", x_holds.PROJECT)
    with pytest.raises(xrun.ProjectPathRefused) as e:
        _StampedLog()
    assert str(e.value) == "phase-2 log lies in the project folder, which no test may write or read"


def test_move_to_trash_takes_a_name_prefix_and_keeps_the_phase1_default(tmp_path):
    """Code round R4a (M12): move_to_trash names the Trash file with ``prefix`` (default "x_phase1_superseded_",
    so the existing callers in xnet, x_crops, x_scls, x_detector and x_phase1 are unchanged); a prefix that is not
    a plain name is a ValueError before anything moves."""
    f = tmp_path / "a.npz"
    f.write_bytes(b"x")
    for bad in ("", "a/b", "../x", ".hidden", "x y", 3, None):
        with pytest.raises(ValueError):
            xrun.move_to_trash(f, label="x", prefix=bad)
    assert f.read_bytes() == b"x"
    moved = xrun.move_to_trash(f, label="t1_bmax", prefix="x_phase2_superseded_")
    assert moved.startswith("Trash/x_phase2_superseded_t1_bmax_") and not f.exists()
    assert (xrun.trash_dir() / moved.split("/", 1)[1]).read_bytes() == b"x"


# ------------------------------------------------------------------ production import


def test_xrun_imports_from_src_alone_in_an_isolated_interpreter(tmp_path):
    """sarscreen.xrun imports from src alone (no conftest, no test helper, no script module: the script-side log
    helpers are imported only when the phase-1 log is used)."""
    src = xroot.PROJECT / "src"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sarscreen.xrun as r; "
            "print(sorted(m for m in sys.modules if m in ('conftest', '_xsynth', '_gateplugin', 'x_holds', 'x_g0x', "
            "'x_download', 'x_cachelist', 'torch', 'ultralytics')))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(src)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)  # -B (review finding V8): no bytecode in src
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


# ------------------------------------------------------------------ the stand-in for the real machine (code round R8a)
# DEC32 item 2, DEC33 item 3, R8A_SHEET.md section 2. Every program called below is /nonexistent/dir/<name>: if patch
# and hook were both broken, the call would give FileNotFoundError and nothing real would run. Fixer F (review findings
# V1 to V8 of reviewer V): the launch exceptions (LAUNCH_EXCEPTIONS) and the machine readers with their word rule
# (MACHINE_READERS, readers_in) live in tests/_xstandin.py, whose hook applies them at run time.

NOWHERE = "/nonexistent/dir"
MACHINE_PROGRAMS = ("sw_vers", "pmset", "sysctl", "ps", "top", "ioreg", "system_profiler", "uname", "file")
CHILD_KW = {"capture_output": True, "text": True, "timeout": 120}
RUN_CHILD_FILES = {"test_x_detector_script.py", "test_x_g0x_binding.py", "test_x_phase2_infer.py",
                   "test_x_report_script.py", "test_x_tcachelist.py", "test_x_timing_script.py", "test_x_tooling.py",
                   "test_xguard.py", "test_xnet.py", "test_xp2cache.py", "test_xrun.py"}
#: the 13 machine readers of DEC33 item 3, written out here so that tests/_xstandin.py's set is checked against them
DEC33_READERS = ("pmset", "sysctl", "sw_vers", "ps", "top", "ioreg", "system_profiler", "tmutil", "caffeinate", "df",
                 "stat", "diskutil", "uname")
#: the README blocks that tests run through /bin/zsh, by the texts with which each test selects them
ZSH_README_BLOCKS = {"test_x_calib_script.py": (("$COPY/xview3_tlabels",), ("chmod u+w",)),
                     "test_x_phase2_script.py": (("chmod u+w", "mv -n"),),
                     "test_x_table1_script.py": (('cp -Rpn "results/xview3/open_$G12"',),
                                                 ('"$COPY/xview3_results/$F"',))}
#: the number of "/bin/zsh" string constants per tests file, by AST (review finding V1; stricter than the sheet): a
#: new zsh launch, also a second one in a known file or one through a name, fails the README scan even when its test
#: is not run. test_xnet.py's is network-rail data that is never started; test_xrun.py's are the proofs below.
ZSH_CONSTANTS = {"_xstandin.py": 1, "test_x_calib_script.py": 1, "test_x_phase2_script.py": 1,
                 "test_x_table1_script.py": 1, "test_xnet.py": 1, "test_xrun.py": 8}
#: the module flag when this module is imported, at collection (review finding V4): tests/conftest.py sets it first
ACTIVE_AT_COLLECTION = _xstandin.ACTIVE
#: the Python launches of this file's proofs that do not go through run_child (number of launches, reason): pinned by
#: the launch scan, and NOT in tests/_xstandin.py LAUNCH_EXCEPTIONS, so the hook allows them no more than any other
PROOF_LAUNCHES = {("test_xrun.py", "test_standin_runner_refuses_a_python_child_outside_run_child"): (
    2, "the proof of review finding V3: refused, then allowed under the name of a named exception (a fake "
       "PYTEST_CURRENT_TEST)")}


def _child_env(tmp_path: Path) -> dict:
    """The child's environment with a TMPDIR of its own (run_child makes the record there), so a proof can see that
    the record is gone."""
    (tmp_path / "tmp").mkdir(exist_ok=True)
    return {**os.environ, "TMPDIR": str(tmp_path / "tmp")}


@pytest.fixture(scope="module")
def seen_by_a_module_fixture():
    """What a module fixture sees when it is set up: the session fixture of tests/conftest.py came before it."""
    return xrun.macos_build.__name__, timing._cmd is _xstandin.standin_cmd, os.getloadavg is _xstandin.standin_loadavg


def test_standin_runner_is_set_up_before_every_module_fixture(seen_by_a_module_fixture, request):
    """Sheet section 2: SESSION-scoped, so the worlds built once per file see the stand-in; the record check is an
    autouse fixture of every test. The hook was already on when this module was imported, at collection (review
    finding V4: tests/conftest.py turns it on at its import, not in the session fixture)."""
    assert ACTIVE_AT_COLLECTION is True
    assert seen_by_a_module_fixture == ("standin_macos_build", True, True)
    assert {"_standin_for_the_real_machine", "_standin_record_is_empty"} <= set(request.fixturenames)


def test_standin_runner_run_environment_gives_the_fixed_macos_build(monkeypatch):
    """run_environment()["macos"] is the answer of the fixed R7 text (the build of s8.9), through the real code path,
    with a sw_vers path and a PATH that cannot exist; xrun.macos_build IS the stand-in."""
    monkeypatch.setattr(xrun, "SW_VERS", f"{NOWHERE}/sw_vers")
    monkeypatch.setenv("PATH", NOWHERE)
    assert xrun.macos_build.__name__ == "standin_macos_build"
    assert xrun.macos_build.__wrapped__.__module__ == "sarscreen.xrun"
    assert xrun.run_environment(version_of=_version_of())["macos"] == {
        "product_version": "27.2.1", "build": "26B131", "matches_s8_9": True, "s8_9": rule_v3.TIMING_OS,
        "source": "sw_vers"}
    assert _xstandin.SW_VERS == "ProductName:\t\tmacOS\nProductVersion:\t\t27.2.1\nBuildVersion:\t\t26B131\n"
    assert _xstandin.RECORD == []


def test_standin_runner_keeps_the_runner_that_a_test_passes():
    """macos_build(run=stub) still uses the stub (tests/test_xrun.py, test_x_timing_script.py, test_xsession.py)."""
    calls = []

    def run(argv, **kw):
        calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="ProductVersion: 27.3\nBuildVersion: 26C1\n", stderr="")
    m = xrun.macos_build(run=run)
    assert (m["product_version"], m["build"], m["matches_s8_9"], m["source"]) == ("27.3", "26C1", False, "sw_vers")
    assert calls == [[xrun.SW_VERS]] and xrun.macos_build.__name__ == "standin_macos_build"


def test_standin_runner_refuses_and_records_every_other_program():
    """The machine readers are refused before they start (StandInRefused, an OSError) and recorded by base name,
    through subprocess, os.posix_spawn and os.exec, and os.system (its shell) through the hook itself. Review finding
    V2: os.spawnv forks first and starts its program in the fork, so the fork itself is refused in this process and
    recorded as 'fork' (a real os.spawnv; nothing is forked), as is os.forkpty (through the hook itself: this proof
    never forks the test process). The test clears the record, so its own teardown check passes."""
    assert issubclass(_xstandin.StandInRefused, OSError)
    for name in MACHINE_PROGRAMS:
        with pytest.raises(_xstandin.StandInRefused, match=name):
            subprocess.run([f"{NOWHERE}/{name}", "-n"], capture_output=True, timeout=5)
    with pytest.raises(_xstandin.StandInRefused):
        os.posix_spawn(f"{NOWHERE}/ioreg", ["ioreg"], dict(os.environ))
    with pytest.raises(_xstandin.StandInRefused):
        os.execv(f"{NOWHERE}/uname", ["uname", "-p"])
    with pytest.raises(_xstandin.StandInRefused):
        _xstandin.parent_hook("os.system", (f"{NOWHERE}/top",))
    assert _xstandin.RECORD == [*MACHINE_PROGRAMS, "ioreg", "uname", "sh"]
    _xstandin.RECORD.clear()
    with pytest.raises(_xstandin.StandInRefused, match="os.fork"):
        os.spawnv(os.P_WAIT, f"{NOWHERE}/ps", ["ps"])
    assert _xstandin.RECORD == ["fork"]
    _xstandin.RECORD.clear()
    with pytest.raises(_xstandin.StandInRefused, match="os.forkpty"):
        _xstandin.parent_hook("os.forkpty", ())
    assert _xstandin.RECORD == ["fork"] and _xstandin.FORK_EVENTS == {"os.fork", "os.forkpty"}
    _xstandin.RECORD.clear()


def test_standin_runner_allows_python_zsh_and_cp_only(monkeypatch):
    """The allow-list, matched as the program string itself: sys.executable and its resolved path as run_child's
    runner (review finding V3), and (looser than DEC32 item 2; DEC33 item 3) /bin/zsh of the README blocks and cp;
    any other spelling is refused. Other events pass, and nothing is refused once the module flag is off
    (pytest_unconfigure). Since fixer F the Python starts here carry the runner's argv (``-I -B RUNNER``): a bare
    Python start is refused outside the named exceptions (the proof of review finding V3 below)."""
    for exe in (sys.executable, os.path.realpath(sys.executable), "/bin/zsh", "cp", "/bin/cp"):
        argv = [exe, "-I", "-B", _xstandin.RUNNER, "--record", f"{NOWHERE}/r", "-c", "x"]
        assert _xstandin.parent_hook("subprocess.Popen", (exe, argv, None, None)) is None
        assert _xstandin.parent_hook("os.posix_spawn", (exe, tuple(argv), {})) is None
        assert _xstandin.parent_hook("os.exec", (exe, argv, None)) is None
        assert _xstandin.parent_hook("os.spawn", (0, exe, argv, None)) is None  # (an event of Windows only)
    for exe in ("/bin/sh", "zsh", "/usr/bin/cp", "python3", f"{NOWHERE}/python3", b"/bin/bash", None):
        with pytest.raises(_xstandin.StandInRefused):
            _xstandin.parent_hook("subprocess.Popen", (exe, [exe], None, None))
    with pytest.raises(_xstandin.StandInRefused):
        _xstandin.parent_hook("os.spawn", (0, f"{NOWHERE}/ps", ["ps"], None))  # its program is the second argument
    assert _xstandin.RECORD == ["sh", "zsh", "cp", "python3", "python3", "bash", "?", "ps"]
    _xstandin.RECORD.clear()
    assert _xstandin.parent_hook("open", (f"{NOWHERE}/sw_vers", "r", 0)) is None
    monkeypatch.setattr(_xstandin, "ACTIVE", False)
    assert _xstandin.parent_hook("subprocess.Popen", (f"{NOWHERE}/sw_vers", ["sw_vers"], None, None)) is None
    assert _xstandin.parent_hook("subprocess.Popen", ("/bin/zsh", ["zsh", "-c", "sw_vers"], None, None)) is None
    assert _xstandin.parent_hook("subprocess.Popen", (sys.executable, [sys.executable, "-c", "x"], None, None)) is None
    assert _xstandin.parent_hook("os.fork", ()) is None
    assert _xstandin.RECORD == [] and _xstandin.PROGRAM_EVENTS == xnet._PROCESS_EVENTS


def test_standin_runner_cmd_of_sarscreen_timing_is_the_stub(monkeypatch):
    """timing._cmd IS the stub: the synthetic machine's answers to the four commands of timing.environment_info and
    _cmd's own fallback text for any other; it never raises and records nothing (subprocess.run refuses here)."""
    def refuse(*args, **kwargs):
        raise AssertionError("timing._cmd reached subprocess.run")
    monkeypatch.setattr(timing.subprocess, "run", refuse)
    assert timing._cmd is _xstandin.standin_cmd
    assert timing._cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) == "Apple M4 Pro"
    assert timing._cmd(["sysctl", "-n", "hw.memsize"]) == str(48 << 30)
    assert timing._cmd(["pmset", "-g", "ps"]) == "Now drawing from 'AC Power'"
    assert timing._cmd(["pmset", "-g"]) == _xstandin.SYNTHETIC_PMSET_OUTPUT.strip()
    for other in (["sw_vers"], ["sysctl", "-n", "hw.ncpu"], ["pmset", "-g", "batt"], ["ps", "-A"], [], "pmset", None):
        assert timing._cmd(other) == "unavailable: StandInRefused"
    assert conftest.SYNTHETIC_SYSCTL is _xstandin.SYNTHETIC_SYSCTL
    assert conftest.SYNTHETIC_PMSET_OUTPUT is _xstandin.SYNTHETIC_PMSET_OUTPUT
    assert _xstandin.RECORD == []


def test_standin_runner_platform_gives_fixed_answers_and_starts_nothing(monkeypatch):
    """platform.platform(), platform.processor() (also unpacking platform.uname()) and platform.architecture() give
    the fixed answers with a PATH that cannot exist, and the patched names ARE the stand-ins (for architecture() the
    only way to fail: its fixed answer equals platform's own fallback); _uname_cache is reset where they are set.
    Review finding V7: the session fixture of tests/conftest.py, driven one step through its own generator function,
    resets a cached uname result (a sentinel here) to None, and its end puts the sentinel back without a record."""
    monkeypatch.setattr(xrun, "SW_VERS", f"{NOWHERE}/sw_vers")
    monkeypatch.setenv("PATH", NOWHERE)
    assert platform.platform is _xstandin.standin_platform
    assert platform._Processor.__dict__["get"] is _xstandin.PROCESSOR_GET
    assert platform._syscmd_file is _xstandin.standin_syscmd_file
    assert (platform, "_uname_cache", None) in _xstandin.machine_fixes()
    assert platform.platform() == platform.platform(terse=True) == "macOS-27.2.1-arm64-arm-64bit"
    monkeypatch.setattr(platform, "_uname_cache", None)
    assert platform.processor() == "arm" and tuple(platform.uname())[5] == "arm"
    assert platform.architecture() == ("64bit", "")
    sentinel = ("a uname result cached before the session fixture",)
    monkeypatch.setattr(platform, "_uname_cache", sentinel)
    session = conftest._standin_for_the_real_machine.__wrapped__()
    try:
        next(session)
        assert platform._uname_cache is None
        with pytest.raises(StopIteration):  # its end: the record check passes (nothing was refused)
            next(session)
    finally:
        session.close()  # a failed step leaves none of the generator's patches behind for later tests
    assert platform._uname_cache is sentinel and platform.platform is _xstandin.standin_platform
    assert _xstandin.RECORD == []


def test_standin_runner_load_is_the_fake(monkeypatch):
    assert os.getloadavg is _xstandin.standin_loadavg  # before the call: the real load is never read
    assert os.getloadavg() == (1.0, 1.0, 1.0)
    monkeypatch.setattr(os, "getloadavg", lambda: (3.0, 2.0, 1.0))  # a test that sets its own still wins
    assert os.getloadavg() == (3.0, 2.0, 1.0)


def test_standin_runner_record_fails_the_test_at_teardown_and_the_run_at_the_end():
    """The function-scoped check (an error at teardown, also when the code under test swallowed the refusal) and the
    session fixture's teardown (a record made after the last test) raise on a non-empty record and clear it; the
    fixtures of tests/conftest.py are driven through their own generator functions."""
    check = conftest._standin_record_is_empty.__wrapped__()
    next(check)
    _xstandin.RECORD.append("sw_vers")  # a refusal that the code under test swallowed
    with pytest.raises(AssertionError, match="sw_vers"):
        next(check)
    assert _xstandin.RECORD == []
    session = conftest._standin_for_the_real_machine.__wrapped__()
    next(session)
    _xstandin.RECORD.append("pmset")  # a module fixture's teardown after the last test
    with pytest.raises(AssertionError, match="pmset"):
        next(session)
    assert _xstandin.RECORD == [] and xrun.macos_build.__wrapped__.__module__ == "sarscreen.xrun"
    for fixture in (conftest._standin_record_is_empty, conftest._standin_for_the_real_machine):
        clean = fixture.__wrapped__()
        next(clean)
        with pytest.raises(StopIteration):
            next(clean)


def test_standin_runner_leaves_network_programs_to_the_network_rail():
    """The stand-in's hook comes after the network rail's: curl is still NetworkBlocked and the stand-in records
    nothing."""
    with pytest.raises(xnet.NetworkBlocked):
        subprocess.run([f"{NOWHERE}/curl", "--version"], capture_output=True, timeout=5)
    assert _xstandin.RECORD == []


def test_standin_runner_python_child_runs_with_the_record_empty_and_removed(tmp_path):
    """A child that imports nothing: the code runs as __main__ with the argv that a -c child sees, nothing is added to
    sys.path, and no project module, numpy, test helper, subprocess or multiprocessing is loaded (the stand-in's wrap
    of multiprocessing, review finding V5, is put in only when the child imports it); its record holds the header
    only and is removed."""
    code = ("import sys; print(sys.argv, __name__, [p for p in sys.path if p.endswith('tests')], sorted(m for m in "
            "sys.modules if m.split('.')[0] in ('sarscreen', 'numpy', 'conftest', '_xstandin', 'subprocess', "
            "'tempfile', 'multiprocessing')))")
    r = run_child(["-c", code, "a", "b"], env=_child_env(tmp_path), cwd=tmp_path, **CHILD_KW)
    assert r.returncode == 0 and r.stdout.strip() == "['-c', 'a', 'b'] __main__ [] []", r.stderr
    assert r.standin_listed == () and os.listdir(tmp_path / "tmp") == []


def test_standin_runner_child_gets_the_fixed_machine(tmp_path):
    """In a child, platform and the load are the stand-ins as in the test process (a PATH that cannot exist)."""
    code = ("import os, platform; os.environ['PATH'] = '/nonexistent/dir'; "
            "print(platform.platform(), platform.processor(), platform.architecture(), os.getloadavg.__name__); "
            "print(os.getloadavg() if os.getloadavg.__name__ == 'standin_loadavg' else 'real')")
    r = run_child(["-c", code], env=_child_env(tmp_path), **CHILD_KW)
    assert r.returncode == 0 and r.stdout.splitlines() == [
        "macOS-27.2.1-arm64-arm-64bit arm ('64bit', '') standin_loadavg", "(1.0, 1.0, 1.0)"], r.stderr


def test_standin_runner_child_refusal_fails_run_child_unless_a_listed_library_helper(tmp_path):
    """A program the child starts is refused there and recorded, and run_child fails on it. With library_helpers_ok
    the four library helpers are still refused but listed (a warning and r.standin_listed), not failing; anything
    else still fails. The record is removed either way."""
    env = _child_env(tmp_path)
    code = ("import subprocess, sys\nfor name in sys.argv[1:]:\n    try:\n"
            "        subprocess.run(['/nonexistent/dir/' + name], capture_output=True, timeout=5)\n"
            "    except OSError as e:\n        print(name, type(e).__name__)\n")
    with pytest.raises(AssertionError, match="sw_vers"):
        run_child(["-c", code, "sw_vers"], env=env, **CHILD_KW)
    helpers = ["sw_vers", "sysctl", "system_profiler", "fc-list"]
    with pytest.warns(_xstandin.StandInListed, match="fc-list"):
        r = run_child(["-c", code, *helpers], library_helpers_ok=True, env=env, **CHILD_KW)
    assert r.returncode == 0 and r.stdout.splitlines() == [f"{n} StandInRefused" for n in helpers], r.stderr
    assert r.standin_listed == tuple(f"refused\t{n}" for n in helpers)
    with pytest.raises(AssertionError, match="pmset"):
        run_child(["-c", code, "sw_vers", "pmset"], library_helpers_ok=True, env=env, **CHILD_KW)
    assert os.listdir(tmp_path / "tmp") == []


def test_standin_runner_record_is_opened_once_before_the_child_hooks(tmp_path):
    """A standard-library child whose record lies OUTSIDE its root adds its own hook that refuses write opens outside
    its root (as the torch children do), then starts /nonexistent/dir/sw_vers: the stand-in refuses and lists it,
    and the child's own refusal list stays empty (a stand-in that opened the record at refusal time fails here)."""
    root = tmp_path / "root"
    root.mkdir()
    code = ("import os, sys\nROOT = os.path.realpath(sys.argv[1])\nREFUSED = []\n\n\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], str) and any(c in str(args[1]) for c in 'wax+'):\n"
            "        if not os.path.realpath(args[0]).startswith(ROOT + os.sep):\n"
            "            REFUSED.append(event)\n"
            "            raise PermissionError('outside the root')\n\n\n"
            "sys.addaudithook(hook)\nimport subprocess\n"
            "try:\n    subprocess.run(['/nonexistent/dir/sw_vers'], capture_output=True, timeout=5)\n"
            "except OSError as e:\n    print(type(e).__name__, REFUSED)\n")
    env = _child_env(tmp_path)
    assert not _under(env["TMPDIR"], root)
    with pytest.warns(_xstandin.StandInListed, match="sw_vers"):
        r = run_child(["-c", code, str(root)], library_helpers_ok=True, cwd=root, env=env, **CHILD_KW)
    assert r.returncode == 0 and r.stdout.strip() == "StandInRefused []", r.stderr
    assert r.standin_listed == ("refused\tsw_vers",) and os.listdir(tmp_path / "tmp") == []


def test_standin_runner_runs_script_and_module_targets_as_main(tmp_path):
    """SCRIPT by runpy.run_path and -m by runpy.run_module, both as __main__ with the argv the target would see; the
    target's exit code is the child's; interpreter options are not run_child's arguments."""
    script = tmp_path / "target.py"
    script.write_text("import sys\nprint('top', __name__)\nif __name__ == '__main__':\n    print('main', sys.argv)\n"
                      "    raise SystemExit(3)\n", encoding="utf-8")
    env = _child_env(tmp_path)
    r = run_child([str(script), "x", "-c"], env=env, **CHILD_KW)
    assert r.returncode == 3 and r.stdout.splitlines() == ["top __main__", f"main {[str(script), 'x', '-c']}"], r.stderr
    data = tmp_path / "d.json"
    data.write_text('{"b": 1, "a": [2]}', encoding="utf-8")
    r = run_child(["-m", "json.tool", "--sort-keys", "--compact", str(data)], env=env, **CHILD_KW)
    assert r.returncode == 0 and r.stdout == '{"a":[2],"b":1}\n', r.stderr
    for argv, kw in ((["-I", "-c", "pass"], {}), (["-c"], {}), ([], {}), (["-c", "pass"], {"shell": True})):
        with pytest.raises(ValueError):
            run_child(argv, env=env, **kw)
    assert os.listdir(tmp_path / "tmp") == []


def test_standin_runner_child_that_imports_xrun_gets_the_stand_in(tmp_path):
    """Only when the child itself imports sarscreen.xrun or sarscreen.timing are macos_build and _cmd patched, right
    after the module executed (it keeps its own loader); with a sw_vers path and a PATH that cannot exist."""
    code = ("import os, sys; os.environ['PATH'] = '/nonexistent/dir'; sys.path.insert(0, sys.argv[1]); "
            "before = sorted(m for m in sys.modules if m.startswith('sarscreen')); "
            "import sarscreen.xrun as x, sarscreen.timing as t; x.SW_VERS = '/nonexistent/dir/sw_vers'; "
            "m = x.macos_build(); print(before, x.macos_build.__name__, m['product_version'], m['build'], m['source'], "
            "type(x.__loader__).__name__); print(t._cmd(['pmset', '-g', 'ps']))")
    r = run_child(["-c", code, str(xroot.PROJECT / "src")], env=_child_env(tmp_path), **CHILD_KW)
    assert r.returncode == 0 and r.stdout.splitlines() == [
        "[] standin_macos_build 27.2.1 26B131 sw_vers SourceFileLoader", "Now drawing from 'AC Power'"], r.stderr


def test_standin_runner_lists_a_python_grandchild(tmp_path):
    """A Python start in a child is allowed and listed as python-grandchild (a grandchild runs without the stand-in)."""
    code = ("import subprocess, sys; print(subprocess.run([sys.executable, '-I', '-B', '-c', 'print(7)'], "
            "capture_output=True, text=True).stdout.strip())")
    with pytest.warns(_xstandin.StandInListed, match="python-grandchild"):
        r = run_child(["-c", code], env=_child_env(tmp_path), **CHILD_KW)
    assert r.returncode == 0 and r.stdout.strip() == "7", r.stderr
    assert r.standin_listed == (f"python-grandchild\t{os.path.basename(sys.executable)}",)


def test_standin_runner_refuses_zsh_that_names_a_machine_reader():
    """Review finding V1 (stricter than the sheet, which allows /bin/zsh whatever it runs): a /bin/zsh start whose
    argv names one of the 13 machine readers as a word (_xstandin.readers_in, the word rule of the README scan) is
    refused and recorded as 'zsh <readers>' (one entry per start, sorted and joined by ','), through every program
    event; /bin/zsh -f -c true and a block without a reader are allowed (through the hook itself: no zsh starts
    here). Then the event that subprocess raises goes through the registered hooks (sys.audit: the network rail,
    then the stand-in), so nothing is started in this proof even with an unregistered hook (recheck W); the real
    subprocess route is proved by test_standin_runner_refuses_and_records_every_other_program."""
    argv = ["/bin/zsh", "-f", "-c", f"{NOWHERE}/sw_vers -buildVersion"]
    with pytest.raises(_xstandin.StandInRefused, match="zsh sw_vers"):
        _xstandin.parent_hook("subprocess.Popen", (argv[0], argv, None, None))
    with pytest.raises(_xstandin.StandInRefused, match="zsh sw_vers"):
        sys.audit("subprocess.Popen", argv[0], argv, None, None)  # the event subprocess raises: the registered hooks
    assert _xstandin.RECORD == ["zsh sw_vers", "zsh sw_vers"]
    block = f"{NOWHERE}/tmutil listlocalsnapshots /; df -g /"
    for event, args in (("os.posix_spawn", ("/bin/zsh", ("zsh", "-f", "-c", block), {})),
                        ("os.exec", ("/bin/zsh", ["zsh", "-c", block.encode()], None)),
                        ("os.spawn", (0, "/bin/zsh", ["zsh", "-c", block], None))):
        with pytest.raises(_xstandin.StandInRefused, match="zsh df,tmutil"):
            _xstandin.parent_hook(event, args)
    assert _xstandin.RECORD == ["zsh sw_vers"] * 2 + ["zsh df,tmutil"] * 3
    _xstandin.RECORD.clear()
    for block in ("true", 'mkdir -p "$D" && chmod u+w "$S"; status=1 stats; cp -Rpn top-level/a b'):
        argv = ["/bin/zsh", "-f", "-c", block]
        assert _xstandin.parent_hook("subprocess.Popen", (argv[0], argv, None, None)) is None
    assert _xstandin.readers_in(["x=$(/usr/sbin/sysctl -n hw.memsize); df -g / | top", b"ps -A", Path("/a/uname"), 3,
                                 None]) == ["df", "ps", "sysctl", "top", "uname"]
    assert _xstandin.RECORD == []


def test_standin_runner_refuses_a_python_child_outside_run_child(monkeypatch):
    """Review finding V3 (stricter than the sheet, which allows sys.executable whatever it runs): a Python start whose
    argv[1:4] is not run_child's ['-I', '-B', RUNNER] is refused and recorded as '<base name> without run_child',
    unless the running test (PYTEST_CURRENT_TEST: file base name, function without parameters) is in LAUNCH_ALLOWED,
    which holds the exceptions keyed by a test function and the callers of the one keyed by a helper, less
    NOT_AT_RUN_TIME (test_xnet's launch, which the network rail refuses first; recheck W); no running test
    (collection), the run_child entry and test_xnet's allow nothing. The allowed start below is a real
    standard-library child; the refused one has the same argv (-I -B: a broken hook would start an isolated child
    that writes nothing)."""
    base = os.path.basename(sys.executable)
    with pytest.raises(_xstandin.StandInRefused, match="without run_child"):
        subprocess.run([sys.executable, "-I", "-B", "-c", "pass"], capture_output=True, timeout=60)
    assert _xstandin.RECORD == [f"{base} without run_child"]
    _xstandin.RECORD.clear()
    runner = [sys.executable, "-I", "-B", _xstandin.RUNNER, "--record", f"{NOWHERE}/r", "-c", "pass"]
    assert _xstandin.parent_hook("subprocess.Popen", (sys.executable, runner, None, None)) is None
    monkeypatch.setenv("PYTEST_CURRENT_TEST",
                       "tests/test_xroot.py::test_production_modules_import_in_an_isolated_interpreter (call)")
    assert subprocess.run([sys.executable, "-I", "-B", "-c", "pass"], capture_output=True, timeout=60).returncode == 0
    bare = (sys.executable, [sys.executable, "-I", "-c", "pass"], None, None)
    for now in ("tests/test_xroot.py::test_s15_19_f_gate_plugin_end_to_end_with_real_pytest_runs (call)",
                "tests/test_xp2run.py::test_importing_this_file_stays_light[x::y (z)] (setup)",
                "tests/test_xrun.py::TestGroup::test_xrun_imports_from_src_alone_in_an_isolated_interpreter "
                "(teardown)"):
        monkeypatch.setenv("PYTEST_CURRENT_TEST", now)
        assert _xstandin.parent_hook("subprocess.Popen", bare) is None, now
    for now in ("tests/test_xroot.py::_run_pytest (call)", "tests/_xstandin.py::run_child (call)",
                "tests/test_xp2cache.py::test_production_modules_import_in_an_isolated_interpreter (call)",
                "tests/test_xroot.py::test_production_modules_import_in_an_isolated_interpreter_too (call)",
                "tests/test_xroot.py (call)", "",
                # NOT_AT_RUN_TIME (recheck W): the network rail refuses its launch before parent_hook sees it
                "tests/test_xnet.py::test_the_network_guard_blocks_every_connection_and_lookup_and_records_it (call)"):
        monkeypatch.setenv("PYTEST_CURRENT_TEST", now)
        with pytest.raises(_xstandin.StandInRefused, match="without run_child"):
            _xstandin.parent_hook("subprocess.Popen", bare)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    with pytest.raises(_xstandin.StandInRefused, match="without run_child"):
        _xstandin.parent_hook("os.posix_spawn", (sys.executable, bare[1], {}))
    assert _xstandin.RECORD == [f"{base} without run_child"] * 8
    _xstandin.RECORD.clear()


def test_standin_runner_refuses_a_multiprocessing_start_in_the_test_process(monkeypatch):
    """Review finding V5: multiprocessing.util.spawnv_passfds starts a process through _posixsubprocess.fork_exec,
    which raises no audit event, so tests/conftest.py wraps it at its import (at once if multiprocessing.util is
    imported, else right after its import, guard_multiprocessing): in the test process every start through it, a
    Python one too (it would run without the stand-in), is recorded as 'multiprocessing' and refused while the module
    flag is on. In a child (NOTE set by install) the same wrap lists a Python start and refuses any other."""
    import multiprocessing.util as mpu
    assert mpu.spawnv_passfds.__name__ == "standin_spawnv_passfds"
    assert mpu.spawnv_passfds.__wrapped__.__module__ == "multiprocessing.util"
    with pytest.raises(_xstandin.StandInRefused, match="multiprocessing"):
        mpu.spawnv_passfds(f"{NOWHERE}/sw_vers", ["sw_vers"], ())
    with pytest.raises(_xstandin.StandInRefused, match="multiprocessing"):
        mpu.spawnv_passfds(os.fsencode(sys.executable), [sys.executable, "-I", "-B", "-c", "pass"], ())
    assert _xstandin.RECORD == ["multiprocessing", "multiprocessing"]
    _xstandin.RECORD.clear()
    calls, notes = [], []
    wrapped = _xstandin.spawnv_passfds_of(lambda path, args, fds: calls.append(path) or 7)
    monkeypatch.setattr(_xstandin, "ACTIVE", False)
    assert wrapped(f"{NOWHERE}/sw_vers", ["sw_vers"], ()) == 7 and calls == [f"{NOWHERE}/sw_vers"]
    monkeypatch.setattr(_xstandin, "NOTE", lambda kind, program: notes.append((kind, os.path.basename(program))))
    assert wrapped(os.fsencode(sys.executable), [sys.executable], ()) == 7 and len(calls) == 2
    with pytest.raises(_xstandin.StandInRefused, match="sw_vers"):
        wrapped(f"{NOWHERE}/sw_vers", ["sw_vers"], ())
    assert notes == [("python-grandchild", os.path.basename(sys.executable)), ("refused", "sw_vers")]
    module, finders = SimpleNamespace(__name__="multiprocessing.util", spawnv_passfds=print), []
    _xstandin.guard_multiprocessing({"multiprocessing.util": module}, finders)
    assert module.spawnv_passfds.__wrapped__ is print and finders == []
    _xstandin.guard_multiprocessing({}, finders)
    assert len(finders) == 1 and finders[0].names == {"multiprocessing.util"} and finders[0].find_spec("json") is None
    assert len(calls) == 2 and _xstandin.RECORD == []


def test_standin_runner_child_lists_or_refuses_a_multiprocessing_start(tmp_path):
    """Review finding V5 in a child: multiprocessing.util is wrapped right after the child itself imports it (before,
    nothing of multiprocessing is loaded). A spawn-context Process with a standard-library target starts, and its
    Python starts through spawnv_passfds (the resource tracker and the process) are listed as python-grandchild; a
    start of any other program through spawnv_passfds is refused there and recorded, and run_child fails."""
    env = _child_env(tmp_path)
    code = ("import os, sys\nbefore = sorted(m for m in sys.modules if m.startswith('multiprocessing'))\n"
            "import multiprocessing, multiprocessing.util as u\n"
            "p = multiprocessing.get_context('spawn').Process(target=os.getpid)\np.start()\np.join(60)\n"
            "print(before, u.spawnv_passfds.__name__, p.exitcode)\n")
    with pytest.warns(_xstandin.StandInListed, match="python-grandchild"):
        r = run_child(["-c", code], env=env, **CHILD_KW)
    assert r.returncode == 0 and r.stdout.strip() == "[] standin_spawnv_passfds 0", r.stderr
    assert r.standin_listed == (f"python-grandchild\t{os.path.basename(sys.executable)}",) * 2
    code = ("import multiprocessing.util as u\ntry:\n    u.spawnv_passfds('/nonexistent/dir/sw_vers', ['sw_vers'], "
            "())\nexcept OSError as e:\n    print(type(e).__name__)\n")
    with pytest.raises(AssertionError, match=r"refused\\tsw_vers"):
        run_child(["-c", code], env=env, **CHILD_KW)
    assert os.listdir(tmp_path / "tmp") == []


def test_standin_runner_child_fork_then_exec_is_recorded(tmp_path):
    """Review finding V2 in a child: os.spawnv forks and starts its program in the fork, whose copy of the stand-in's
    hook refuses it there and writes it through the record handle opened before the fork, so run_child fails on it
    (install needs no fork rule; reviewer V's probe P7)."""
    code = "import os\nprint(os.spawnv(os.P_WAIT, '/nonexistent/dir/ps', ['ps']))\n"
    with pytest.raises(AssertionError, match=r"refused\\tps"):
        run_child(["-c", code], env=_child_env(tmp_path), **CHILD_KW)
    assert os.listdir(tmp_path / "tmp") == []


def test_standin_runner_check_true_reports_the_record_first(tmp_path):
    """Review finding V6: run_child takes ``check`` out of the arguments, reads the record first and only then calls
    check_returncode(): a child that refuses a program and exits 1 under check=True fails with the record's
    AssertionError, not with CalledProcessError (which hid it: reviewer V's probe P7); a clean child that exits 1
    still gives CalledProcessError, and one that exits 0 passes."""
    env = _child_env(tmp_path)
    code = ("import subprocess, sys\ntry:\n    subprocess.run(['/nonexistent/dir/sw_vers'], capture_output=True, "
            "timeout=5)\nexcept OSError as e:\n    print(type(e).__name__)\nsys.exit(1)\n")
    with pytest.raises(AssertionError, match="sw_vers"):
        with pytest.raises(subprocess.CalledProcessError):
            run_child(["-c", code], check=True, env=env, **CHILD_KW)
    with pytest.raises(subprocess.CalledProcessError):
        run_child(["-c", "raise SystemExit(1)"], check=True, env=env, **CHILD_KW)
    r = run_child(["-c", "print(5)"], check=True, env=env, **CHILD_KW)
    assert r.returncode == 0 and r.stdout == "5\n" and r.standin_listed == ()
    assert os.listdir(tmp_path / "tmp") == []


def test_standin_runner_module_is_standard_library_only():
    """tests/_xstandin.py imports the standard library only (a child loads no project module through it), and is
    ASCII with lines of at most 120 characters and no link."""
    src = Path(_xstandin.__file__).read_text(encoding="utf-8")
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods and mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
    assert src.isascii() and max(len(x) for x in src.splitlines()) <= 120 and SEP not in src
    assert _xstandin.RUNNER == os.path.abspath(_xstandin.__file__) and _xstandin.RUNNER.endswith("/tests/_xstandin.py")


def _python_launches(source: str) -> list:
    """(enclosing function, line) of every call in ``source`` that starts sys.executable, or a name bound to it,
    through subprocess, os, asyncio.create_subprocess_exec or _shell (review finding V3) or a name bound to one of
    these functions (sheet section 2: the launch scan); run_child is none of these. A name in the arguments is
    followed to the values assigned to it (two levels)."""
    tree = ast.parse(source)
    asyncs = ("create_subprocess_exec", "create_subprocess_shell")
    subs, oses, aios, runs, exes, values = {"subprocess"}, {"os"}, {"asyncio"}, set(), set(), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                {"subprocess": subs, "os": oses, "asyncio": aios, "asyncio.subprocess": aios}.get(
                    a.name, set()).add(a.asname or a.name)
        elif isinstance(n, ast.ImportFrom) and n.module in ("subprocess", "sys", "asyncio", "asyncio.subprocess"):
            for a in n.names:
                if n.module == "subprocess" or (n.module != "sys" and a.name in asyncs):
                    runs.add(a.asname or a.name)
                elif n.module == "sys" and a.name == "executable":
                    exes.add(a.asname or a.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    values.setdefault(t.id, []).append(n.value)

    def is_exe(node) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "executable" and isinstance(node.value, ast.Name)
                and node.value.id == "sys") or (isinstance(node, ast.Name) and node.id in exes)

    def is_launcher(node) -> bool:
        if isinstance(node, ast.Name):
            return node.id in runs
        if not isinstance(node, ast.Attribute):
            return False
        base = node.value.value if isinstance(node.value, ast.Attribute) and node.value.attr == "subprocess" else (
            node.value)  # asyncio.subprocess.create_subprocess_exec
        if node.attr in asyncs and isinstance(base, ast.Name) and base.id in aios:
            return True
        return isinstance(node.value, ast.Name) and (
            node.value.id in subs or (node.value.id in oses and node.attr.startswith(
                ("system", "popen", "exec", "spawn", "posix_spawn"))))

    grown = True
    while grown:
        grown = False
        for name, vals in values.items():
            for kind, test in ((exes, is_exe), (runs, is_launcher)):
                if name not in kind and any(test(v) for v in vals):
                    kind.add(name)
                    grown = True

    def mentions_exe(node, depth=0) -> bool:
        return any(is_exe(m) or (depth < 2 and isinstance(m, ast.Name) and any(
            mentions_exe(v, depth + 1) for v in values.get(m.id, ()))) for m in ast.walk(node))

    found = []

    def visit(node, fn):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if isinstance(child, ast.Call) and is_launcher(child.func) and any(
                    mentions_exe(a) for a in (*child.args, *(k.value for k in child.keywords))):
                found.append((name, child.lineno))
            visit(child, name)
    visit(tree, "<module>")
    return found


def test_standin_runner_scan_finds_every_form_of_a_python_launch():
    """The launch scan itself, on a synthetic source: direct, through the aliases of sys.executable and of the
    subprocess functions (PY, RUN, an import alias), through a list assigned first, through os.exec and (review
    finding V3) through asyncio.create_subprocess_exec and _shell (also by an import alias and through
    asyncio.subprocess); not a zsh block, not run_child and not a mere mention of sys.executable."""
    src = ("import os, subprocess, sys\nimport subprocess as sp\nfrom subprocess import Popen as P\n"
           "from sys import executable as EXE\nPY = sys.executable\nRUN = subprocess.run\n\n\n"
           "def direct():\n    subprocess.run([sys.executable, '-c', '1'])\n\n\n"
           "def through_aliases():\n    RUN([PY, '-c', '1'])\n    sp.check_output([EXE, '-c', '1'])\n"
           "    P([sys.executable])\n\n\n"
           "def through_a_list():\n    cmd = [sys.executable, '-I', '-c', '1']\n    subprocess.Popen(cmd)\n"
           "    os.execv(sys.executable, [sys.executable])\n\n\n"
           "def not_a_python_child():\n    subprocess.run(['/bin/zsh', '-f', '-c', 'true'])\n"
           "    run_child(['-c', '1'])\n    blocked('subprocess.Popen', (sys.executable, []))\n\n\n"
           "async def through_asyncio():\n    import asyncio\n    from asyncio import create_subprocess_shell as CSS\n"
           "    await asyncio.create_subprocess_exec(sys.executable, '-c', '1')\n    await CSS(f'{PY} -c 1')\n"
           "    await asyncio.subprocess.create_subprocess_exec(EXE)\n    await asyncio.sleep(0, sys.executable)\n")
    assert _python_launches(src) == [("direct", 10), ("through_aliases", 14), ("through_aliases", 15),
                                     ("through_aliases", 16), ("through_a_list", 21), ("through_a_list", 22),
                                     ("through_asyncio", 34), ("through_asyncio", 35), ("through_asyncio", 36)]


def test_standin_runner_scan_every_python_child_goes_through_run_child():
    """Sheet section 2: no call in tests/*.py starts sys.executable (or a name bound to it or to a subprocess or
    asyncio function) without run_child, outside the named exceptions (tests/_xstandin.py LAUNCH_EXCEPTIONS), each
    found exactly once (and the proof launches of this file, PROOF_LAUNCHES, as often as pinned); the files that start
    their children through run_child are the ones the sheet lists (and this one). Review finding V3: the test
    functions that call an exception keyed by a helper are found by AST and are the pinned HELPER_CALLERS, and the
    hook's run-time allowance LAUNCH_ALLOWED is the exceptions keyed by a test function plus those callers, less
    NOT_AT_RUN_TIME (recheck W: test_xnet's launch is refused by the network rail before the stand-in's hook);
    run_child's own entry allows nothing (its argv carries the runner)."""
    exceptions = _xstandin.LAUNCH_EXCEPTIONS
    helpers = {k for k in exceptions if not k[1].startswith("test") and k != ("_xstandin.py", "run_child")}
    found, users, callers = [], set(), {k: set() for k in helpers}
    for p in sorted((xroot.PROJECT / "tests").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src)
        found += [(p.name, fn) for fn, _ in _python_launches(src)]
        if any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_child" for n in ast.walk(tree)):
            users.add(p.name)
        for f in ast.walk(tree):
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name.startswith("test"):
                for file, helper in helpers:
                    if file == p.name and any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == helper
                                              for n in ast.walk(f)):
                        callers[(file, helper)].add(f.name)
    expected = [*exceptions, *(k for k, (n, _) in PROOF_LAUNCHES.items() for _ in range(n))]
    assert sorted(found) == sorted(expected), sorted(set(found) ^ set(expected))
    assert all(exceptions.values()) and users == RUN_CHILD_FILES, users ^ RUN_CHILD_FILES
    assert not set(PROOF_LAUNCHES) & set(exceptions) and all(r for _, r in PROOF_LAUNCHES.values())
    assert _xstandin.HELPER_CALLERS == callers and all(callers.values()), callers
    assert callers == {("test_xroot.py", "_run_pytest"): {"test_s15_19_f_gate_plugin_end_to_end_with_real_pytest_runs"}}
    assert _xstandin.NOT_AT_RUN_TIME == {("test_xnet.py",
                                         "test_the_network_guard_blocks_every_connection_and_lookup_and_records_it")}
    assert _xstandin.NOT_AT_RUN_TIME <= set(exceptions)
    assert _xstandin.LAUNCH_ALLOWED == ({k for k in exceptions if k[1].startswith("test")} | {
        (file, t) for (file, _), tests in callers.items() for t in tests}) - _xstandin.NOT_AT_RUN_TIME
    assert ("_xstandin.py", "run_child") in exceptions and len(_xstandin.LAUNCH_ALLOWED) == 5


def test_standin_runner_scan_readme_blocks_run_by_zsh_name_no_machine_reader():
    """Sheet section 2: the stand-in cannot see what a /bin/zsh block starts, so no README block that a test runs
    through /bin/zsh names one of the 13 machine readers (tests/_xstandin.py readers_in, the word rule that the hook
    also applies to every /bin/zsh start since review finding V1). The blocks are found by the texts each test
    selects them with (pinned in its source); README blocks are not rewritten in R8a. Review finding V1 (stricter
    than the sheet): the number of "/bin/zsh" string constants per tests file is pinned (ZSH_CONSTANTS), so a new
    zsh launch, also a second one in a known file or one through a name, fails this scan even when it is not run."""
    zsh, constants = set(), {}
    for p in sorted((xroot.PROJECT / "tests").glob("*.py")):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            first = n.args[0] if isinstance(n, ast.Call) and n.args else None
            if isinstance(first, (ast.List, ast.Tuple)) and first.elts and getattr(first.elts[0], "value", None) == (
                    _xstandin.ZSH):
                zsh.add(p.name)
            if isinstance(n, ast.Constant) and n.value == _xstandin.ZSH:
                constants[p.name] = constants.get(p.name, 0) + 1
    assert zsh == set(ZSH_README_BLOCKS)
    assert constants == ZSH_CONSTANTS, constants
    blocks = (xroot.PROJECT / "README.md").read_text(encoding="utf-8").split("```")[1::2]  # as those tests pick them
    for name, selectors in ZSH_README_BLOCKS.items():
        src = (xroot.PROJECT / "tests" / name).read_text(encoding="utf-8")
        for texts in selectors:
            assert all(t in src for t in texts), (name, texts)
            block = next(b for b in blocks if all(t in b for t in texts))
            assert _xstandin.readers_in(block) == [], (name, texts, _xstandin.readers_in(block))
    assert _xstandin.readers_in("x=$(/usr/sbin/sysctl -n hw.memsize); df -g / | top; status=1 stats") == [
        "df", "sysctl", "top"]
    assert _xstandin.readers_in(["SW_VERS -buildVersion", "Sysctl -a"]) == ["sw_vers", "sysctl"]  # letter case
    assert _xstandin.MACHINE_READERS == frozenset(DEC33_READERS)
    assert len(set(DEC33_READERS)) == len(DEC33_READERS) == len(_xstandin.MACHINE_READERS) == 13
    assert _xstandin.ZSH == "/bin/zsh" and _xstandin.ZSH in _xstandin.TEST_PROGRAMS
