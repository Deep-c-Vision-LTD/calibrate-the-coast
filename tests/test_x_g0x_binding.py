"""Tests of the R4a changes of scripts/x_g0x.py (code round R4a of xview3_dev/PHASE2_PLAN.md P2-04, DEC22).

This file starts with ``x_g0x.update_log``: the "phase2" section of the T log (DEC22 item 2) and the exclusive lock
on a sibling lock file around read, apply and replace (DEC22 item 11), each written fail-first against the code
before R4a. Synthetic logs in temporary folders only; no xView3 file, list or log is used.

The second part holds the label-tool binding of R4a (INTERFACES.md sections 20.8 to 20.10 and 20.16; DEC22 items 5,
8, 12 and 13; QA12; B1 minor (iv)): the labels run bound to the latest passing item 9 record of its label file, the
phase-1 D order and the complete T seal, the write-once public record and its re-run path, the item 10 stop record
of a label file without a required column, and the public shoreline archive bound to its item 9 record. Synthetic
scenes, label files, shoreline archives, logs and sealed T caches under tmp_path only.

The third part holds the seams of the round: x_g0x with the real sarscreen.xp2run (the project P, the phase-2 log
and its exit mapper) and the one t_raster_check schema, written by Phase2Log and read by both readers of
scripts/x_download.py.
"""

from __future__ import annotations

import ast
import contextlib
import fcntl
import hashlib
import inspect
import json
import os
import re
import shutil
import stat
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _xsynth as xs
import x_download
import x_g0x
import x_holds
import x_tcachelist as tc
import x_cachelist
from _xstandin import run_child
from sarscreen import rule_v3, rule_v4, xg0x, xlabels, xp2run, xroot, xrun

UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True)


def _seed(log: Path) -> dict:
    """A T log with a g0x and a phase1 section (the phase1 one stands for any other section a phase-2 write must
    leave alone)."""
    x_g0x.update_log(log, lambda sec: sec.__setitem__("lists", {"item": 1, "passed": True}))
    x_g0x.update_log(log, lambda sec: sec.__setitem__("pass_a", {"v1": {"kind": "pass_a_scene"}}), section="phase1")
    return json.loads(log.read_text(encoding="utf-8"))


def _lock_free(lock: Path) -> bool:
    """Whether a shared lock on ``lock`` can be taken now from a new descriptor (released at once): only an exclusive
    holder keeps it away, so a writer that took a shared lock itself would show here as "free"."""
    fd = os.open(lock, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


# ------------------------------------------------------------------ the phase2 section (DEC22 item 2)


def test_update_log_knows_the_g0x_phase1_and_phase2_sections():
    assert x_g0x.LOG_SECTIONS == ("g0x", "phase1", "phase2")
    assert x_g0x.LOG_SECTIONS[0] == x_g0x.LOG_KEY


def test_update_log_accepts_the_phase2_section_and_leaves_g0x_and_phase1_unchanged(tmp_path):
    log = tmp_path / "logs" / "x_phase2_checks.json"
    before = _seed(log)
    data = x_g0x.update_log(log, lambda sec: sec.setdefault("events", []).append({"kind": "p2_env", "n": 1}),
                            section="phase2")
    on_disk = json.loads(log.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(data)) and set(on_disk) == {"g0x", "phase1", "phase2"}
    assert _canon(on_disk["g0x"]) == _canon(before["g0x"]) and _canon(on_disk["phase1"]) == _canon(before["phase1"])
    sec = on_disk["phase2"]
    assert set(sec) == {"events", "rule_version", "updated_utc"} and sec["events"] == [{"kind": "p2_env", "n": 1}]
    assert sec["rule_version"] == rule_v4.RULE_VERSION and UTC_RE.match(sec["updated_utc"])
    x_g0x.update_log(log, lambda s: s["events"].append({"kind": "p2_env", "n": 2}), section="phase2")
    again = json.loads(log.read_text(encoding="utf-8"))
    assert [e["n"] for e in again["phase2"]["events"]] == [1, 2]
    assert _canon(again["g0x"]) == _canon(before["g0x"]) and _canon(again["phase1"]) == _canon(before["phase1"])
    # a write of the default section ("g0x") leaves the phase2 section as it was
    x_g0x.update_log(log, lambda s: s.__setitem__("extra", 1))
    last = json.loads(log.read_text(encoding="utf-8"))
    assert last["g0x"]["extra"] == 1 and _canon(last["phase2"]) == _canon(again["phase2"])
    assert log.read_text(encoding="utf-8").endswith("\n") and log.read_text(encoding="utf-8").isascii()


def test_update_log_refuses_an_unknown_section_before_any_file_call(tmp_path):
    log = tmp_path / "logs" / "x_phase2_checks.json"
    for bad in ("other", "PHASE2", "phase3", "", "events"):
        with pytest.raises(ValueError, match="unknown G0-X log section"):
            x_g0x.update_log(log, lambda sec: sec.__setitem__("x", 1), section=bad)
    assert not (tmp_path / "logs").exists()


def test_update_log_refuses_a_phase2_section_that_is_not_an_object(tmp_path):
    log = tmp_path / "logs" / "x_phase2_checks.json"
    log.parent.mkdir()
    log.write_text(json.dumps({"g0x": {}, "phase2": []}), encoding="utf-8")
    raw = log.read_bytes()
    with pytest.raises(x_g0x.Refused, match="the phase2 section is not a JSON object"):
        x_g0x.update_log(log, lambda sec: sec.__setitem__("x", 1), section="phase2")
    assert log.read_bytes() == raw


# ------------------------------------------------------------------ the exclusive lock (DEC22 item 11)


def test_update_log_holds_an_exclusive_lock_on_the_sibling_lock_file(tmp_path):
    log = tmp_path / "logs" / "x_phase2_checks.json"
    lock = log.with_name("x_phase2_checks.json.lock")
    seen = []

    def fn(sec):
        seen.append(lock.is_file() and not _lock_free(lock))
        sec["n"] = len(seen)

    x_g0x.update_log(log, fn)
    x_g0x.update_log(log, fn, section="phase2")
    x_g0x.update_log(log, fn, section="phase1")
    assert seen == [True, True, True]  # held while fn runs, for every section
    assert x_g0x.LOCK_SUFFIX == ".lock" and x_g0x.lock_path(log) == lock and x_g0x.lock_path(str(log)) == lock
    st = os.lstat(lock)
    assert stat.S_ISREG(st.st_mode) and st.st_size == 0 and _lock_free(lock)  # kept, never written, released
    assert sorted(p.name for p in log.parent.iterdir()) == ["x_phase2_checks.json", "x_phase2_checks.json.lock"]

    def boom(sec):
        assert not _lock_free(lock)
        raise RuntimeError("fn failed")

    raw = log.read_bytes()
    with pytest.raises(RuntimeError, match="fn failed"):
        x_g0x.update_log(log, boom, section="phase2")
    assert _lock_free(lock) and log.read_bytes() == raw  # released on the error path, log unchanged


@pytest.mark.parametrize("held", ["exclusive", "shared"])
def test_a_second_writer_waits_while_the_lock_is_held(tmp_path, held):
    """update_log asks for the exclusive lock: it waits for another writer, and also for a holder of a shared lock,
    which a writer asking for a shared lock itself would not do."""
    log = tmp_path / "logs" / "x_phase2_checks.json"
    x_g0x.update_log(log, lambda sec: sec.__setitem__("n", 0))
    lock = log.with_name(log.name + ".lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX if held == "exclusive" else fcntl.LOCK_SH)
    done, errors = threading.Event(), []

    def writer():
        try:
            x_g0x.update_log(log, lambda sec: sec.__setitem__("n", sec["n"] + 1))
        except BaseException as e:  # noqa: BLE001  (reported by the assert below)
            errors.append(e)
        finally:
            done.set()

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    try:
        assert not done.wait(0.6), "update_log wrote while another holder had the lock"
        assert json.loads(log.read_text(encoding="utf-8"))["g0x"]["n"] == 0
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert done.wait(2.0) and not errors, errors
    t.join(2.0)
    assert json.loads(log.read_text(encoding="utf-8"))["g0x"]["n"] == 1


def test_update_log_refuses_a_lock_path_that_is_a_link(tmp_path):
    log = tmp_path / "logs" / "x_phase2_checks.json"
    x_g0x.update_log(log, lambda sec: sec.__setitem__("n", 0))
    lock = log.with_name(log.name + ".lock")
    if lock.exists():
        os.rename(lock, tmp_path / "old_lock")
    target = tmp_path / "elsewhere"
    target.write_bytes(b"")
    os.symlink(target, lock)
    raw = log.read_bytes()
    with pytest.raises(x_g0x.Refused, match="lock file"):
        x_g0x.update_log(log, lambda sec: sec.__setitem__("n", 1))
    assert log.read_bytes() == raw and target.read_bytes() == b""


def test_update_log_keeps_the_fsync_order_with_the_lock(tmp_path, monkeypatch):
    """D2 and E1 kept: the temporary file and the folder are fsynced before os.replace and the folder again after
    it; the lock adds no fsync and no partial file is left (the folder holds the log and its lock file)."""
    log = tmp_path / "logs" / "x_phase2_checks.json"
    x_g0x.update_log(log, lambda sec: sec.__setitem__("a", 1))
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(f):
        st = os.fstat(f)
        events.append(("fsync", "dir" if stat.S_ISDIR(st.st_mode) else "file", st.st_ino))
        return real_fsync(f)

    def replace(src, dst, *a, **k):
        events.append(("replace", os.stat(src).st_ino, Path(dst).name))
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    x_g0x.update_log(log, lambda sec: sec.__setitem__("b", 2))
    assert [e[:2] for e in events] == [("fsync", "file"), ("fsync", "dir"), ("replace", events[0][2]),
                                       ("fsync", "dir")]
    assert events[1][2] == events[3][2] == os.stat(log.parent).st_ino and events[2][2] == "x_phase2_checks.json"
    assert sorted(p.name for p in log.parent.iterdir()) == ["x_phase2_checks.json", "x_phase2_checks.json.lock"]


# ============================================ R4a: the label-tool binding (INTERFACES.md sections 20.8 to 20.10)
# DEC22 items 5, 8, 12, 13 and 15 (d); QA3, QA11 (b), QA12; B1 minor (iv). Synthetic scenes, label files, shoreline
# archives, logs and sealed T caches under tmp_path only; the project P of x_g0x.main(argv, project=P) is a
# temporary folder with a synthetic gate report and a DEVIATIONS.md.

H, W = 300, 420
GATE_XML = b'<testsuites name="x_synthetic_tests" tests="1"/>\n'
DEVIATIONS_TEXT = "# Deviations\n\n**30. R4 design of the T caches**\n"  # the entries when a seal is written
GATE = "a" * 64  # the gate of the synthetic verification records
ITEM9_UTC, ITEM9_LATER = "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"
V0, R0 = "2026-01-02T00:00:00Z", "2026-01-02T00:05:00Z"  # the first T seal: t_verification, t_read_only
OLD = "2026-01-03T00:00:00Z"  # an earlier labels record (the re-run tests move its time back to here)
STALE = "2026-01-03T12:00:00Z"  # a stale_reason record after the first seal
RR, V1, R1 = "2026-01-04T00:00:00Z", "2026-01-04T01:00:00Z", "2026-01-04T01:05:00Z"  # a T re-run (generation 1)
D_ORDER = ("dd1",)
SEAL_STAGE_TEXT = "T seal"
_SEALED: list = []


@pytest.fixture(autouse=True)
def _write_bits_back():
    """Sealed T caches are read-only (DEC22 item 7); their write bits are given back after each test."""
    yield
    restore_sealed()


def restore_sealed() -> None:
    while _SEALED:
        top = _SEALED.pop()
        if top.exists():
            _set_modes(top, 0o644, 0o755)


def _set_modes(top: Path, file_mode: int, dir_mode: int) -> None:
    for dirpath, _dirnames, filenames in os.walk(top, topdown=False):
        for n in filenames:
            os.chmod(os.path.join(dirpath, n), file_mode)
        os.chmod(dirpath, dir_mode)


def make_project(folder: Path) -> Path:
    """The injected project P: the synthetic gate report (its SHA-256 is the gate of a synthetic run, as in
    x_phase1) and a DEVIATIONS.md with entry 30 (the entry of a later fix: add_entry)."""
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "logs" / "x_synthetic_tests.xml").write_bytes(GATE_XML)
    (folder / "DEVIATIONS.md").write_text(DEVIATIONS_TEXT, encoding="utf-8")
    return folder


def add_entry(project: Path, n: int = 31, title: str = "A fix of the label tool") -> str:
    """DEVIATIONS.md gains entry ``n`` (append-only); returns the fix reference that names it."""
    with open(project / "DEVIATIONS.md", "a", encoding="utf-8") as f:
        f.write(f"\n**{n}. {title}**\n")
    return f"deviations:{n}"


def last_entry(project: Path) -> int:
    return max(tc.deviation_entry_numbers((project / "DEVIATIONS.md").read_text(encoding="utf-8")))


def gate_sha(project: Path) -> str:
    return hashlib.sha256((project / "logs" / "x_synthetic_tests.xml").read_bytes()).hexdigest()


def new_gate(project: Path, tag: str) -> str:
    """The synthetic tests run again under fixed code: another gate report (and so another gate SHA-256)."""
    (project / "logs" / "x_synthetic_tests.xml").write_bytes(GATE_XML.replace(b"tests=", b"run=" + tag.encode()
                                                                              + b" tests="))
    return gate_sha(project)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_bytes(split: str) -> bytes:
    p = x_g0x.default_log(split)
    return p.read_bytes() if p.exists() else b""


def label_reads() -> list:
    """The append-only label_reads list of the public split in the T log."""
    return ((x_g0x.read_log(x_g0x.default_log("public")).get("g0x") or {}).get("label_reads") or {}).get("public", [])


def labels_record(split: str):
    return ((x_g0x.read_log(x_g0x.default_log(split)).get("g0x") or {}).get("labels") or {}).get(split)


def put_item9(split: str, kind: str, path, *, sha256=None, name=None, passed=True, consequence="none",
              utc=ITEM9_UTC) -> dict:
    """An item 9 record in the split's G0-X log in the form run_hash writes it (G0XResult.to_dict with
    checked_utc); the SHA-256 and the name default to those of the regular file at ``path``."""
    p = Path(path)
    data = p.read_bytes() if p.is_file() and not p.is_symlink() else b""
    sha1 = hashlib.sha1(data).hexdigest()
    d = {"file": name or p.name, "bytes": len(data), "sha1": sha1, "sha256": sha256 or hashlib.sha256(data).hexdigest(),
         "expected_sha1": sha1, "attempt": 1, "downloads_max": rule_v3.FILE_SHA1_DOWNLOADS_MAX}
    rec = dict(xg0x.G0XResult(9, passed, consequence, d).to_dict(), checked_utc=utc)
    x_g0x.update_log(x_g0x.default_log(split),
                     lambda sec: sec.setdefault("files", {}).setdefault(f"{kind}/{split}", []).append(rec))
    return rec


def put_d_sets(d=D_ORDER) -> None:
    """The phase-1 D order: the write-once d_sets record of the phase1 section of the validation log."""
    x_g0x.update_log(x_g0x.default_log("validation"),
                     lambda sec: sec.__setitem__("d_sets", {"kind": "d_sets", "D": list(d)}), section="phase1")


def add_event(rec: dict) -> int:
    """Append one event to the phase2 section of the T log; returns its index."""
    out = []

    def fn(sec):
        ev = sec.setdefault("events", [])
        ev.append(rec)
        out.append(len(ev) - 1)

    x_g0x.update_log(x_g0x.default_log("public"), fn, section="phase2")
    return out[0]


def _resolve(section, key):
    node = section
    for part in key.split(".")[1:]:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _block(proj: Path, sec: dict, args: dict) -> dict:
    files, folders, records = {}, {}, {}
    for e in tc.t_entries(args):
        if e.form == "file":
            files[e.path] = x_cachelist.sha256_file(proj.joinpath(*e.path.split("/")))
        elif e.form == "folder":
            n, sha = x_cachelist.folder_digest(proj.joinpath(*e.path.split("/")))
            folders[e.path] = {"n_files": n, "sha256": sha}
        else:
            records[e.key] = x_cachelist.record_sha256(_resolve(sec, e.key))
    return {"list_id": tc.T_LIST_ID, "args": args, "files": files, "folders": folders, "records": records}


def seal(project: Path, t_order, d_order=D_ORDER, k: int = 0, *, v_utc=V0, r_utc=R0, rerun_utc=RR,
         fix="deviations:31", stage=tc.SEAL_STAGE, read_only=True, t_rerun=True) -> dict:
    """Generation k of the T caches of ``t_order`` and of the D fine cells of ``d_order`` under ``project`` with
    their phase2 records in the T log (the x_tcachelist names), then (k >= 1, unless ``t_rerun`` is false: it was
    recorded before) the t_rerun record, the t_verification record of ``stage`` and the t_read_only seal; the
    generation's roots made read-only. Returns the indices of the events written."""
    t, d = list(t_order), list(d_order)
    for s in t:
        for kind in tc.STAGE_KINDS[tc.SEAL_STAGE]:
            f = project.joinpath(*tc.t_cache_path(s, kind, k).split("/"))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(f"{s} {kind} {k}".encode())
    for s in d:
        for kind in tc.D_CELL_KINDS:
            f = project.joinpath(*tc.d_cells_path(s, kind, k).split("/"))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(f"{s} {kind} {k}".encode())
    idx = {}

    def fn(sec):
        ev = sec.setdefault("events", [])
        sec.setdefault("t_sets", {"kind": "t_sets", "T_order": t, "D": d})
        sec.setdefault("locations", {"kind": "locations", "n_locations": len(t) + len(d)})
        for s in t:
            sec.setdefault(tc.gen_key("pass_t", k), {})[s] = {"kind": "pass_t_scene", "scene": s, "generation": k}
            sec.setdefault(tc.gen_key("t_item8_completion", k), {})[s] = {"kind": "t_item8_completion", "scene": s,
                                                                          "passed": True}
        for s in d:
            sec.setdefault(tc.gen_key("d_cells", k), {})[s] = {"kind": "d_cells_scene", "scene": s, "generation": k}
        for group in ("scls_t", "det_t", "sdet_t"):
            sec.setdefault(tc.gen_key(group, k), {}).update(
                {s: {"kind": f"{group}_scene", "scene": s, "generation": k} for s in t})
        if k >= 1 and t_rerun:
            ev.append({"kind": "t_rerun", "utc": rerun_utc, "generation": k, "previous": k - 1, "trigger": "gate_v",
                       "fix": fix})
            idx["t_rerun"] = len(ev) - 1
        args = {"t_order": t, "d_order": d, "generation": k}
        block = _block(project, sec, args)
        ev.append({"kind": "t_verification", "utc": v_utc, "rule_version": "4.0", "stage": stage, "ok": True,
                   "n_files": len(block["files"]), "n_files_ok": len(block["files"]), "n_problems": 0, "problems": [],
                   "generation": k, "gate_report_sha256": GATE, "cache_hashes": block})
        idx["verification"] = vi = len(ev) - 1
        ev.append({"kind": "t_read_only", "utc": r_utc, "rule_version": "4.0", "tool": "x_phase2.py seal-t",
                   "verification": {"index": vi, "utc": v_utc, "gate_report_sha256": GATE}, "generation": k,
                   "files": {n: {"sha256": h, "mode_before": "0644", "mode_after": "0444"}
                             for n, h in block["files"].items()},
                   "producer_hashes": xrun.module_hashes(xp2run.INFER_PRODUCERS),
                   "deviations_last_entry": last_entry(project), "gate_report_sha256": GATE})
        idx["read_only"] = len(ev) - 1

    x_g0x.update_log(x_g0x.default_log("public"), fn, section="phase2")
    if read_only:
        for base in (tc.t_root_rel(k), tc.dcells_root_rel(k)):
            top = project.joinpath(*base.split("/"))
            _SEALED.append(top)
            _set_modes(top, 0o444, 0o555)
    return idx


def _downloader(root: Path, split: str, ids) -> dict:
    """Accepted downloader lines for ``ids`` and the synthetic manifest they match."""
    sha = {s: hashlib.sha1(s.encode()).hexdigest() for s in ids}
    root.mkdir(parents=True, exist_ok=True)
    with open(root / x_download.LOG_NAME, "a", encoding="utf-8") as f:
        for s in ids:
            f.write(json.dumps({"status": "accepted", "scene": s, "split": split, "sha1": sha[s],
                                "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    return {"scenes": [{"scene_id": s, "split": split, "sha1": sha[s]} for s in ids]}


def _synthetic(monkeypatch, manifest: dict) -> None:
    """A synthetic gate instead of the real one (which refuses during the tests) and the synthetic manifest."""
    monkeypatch.setattr(xroot, "open_gate", lambda r=None, *, purpose="read", report=None: xroot.synthetic_gate(r))
    monkeypatch.setattr(x_g0x, "_manifest", lambda: manifest)


def label_spy(monkeypatch) -> list:
    """The names of the label files xlabels.read_label_file is called for (the real parse still runs)."""
    real = xlabels.read_label_file
    calls = []

    def spy(path, *, gate):
        calls.append(Path(path).name)
        return real(path, gate=gate)

    monkeypatch.setattr(xlabels, "read_label_file", spy)
    return calls


def check_spy(monkeypatch) -> list:
    real = x_g0x.check_scene
    seen = []

    def spy(root_, split, scene_id, **kw):
        seen.append(scene_id)
        return real(root_, split, scene_id, **kw)

    monkeypatch.setattr(x_g0x, "check_scene", spy)
    return seen


def run(argv, project=None) -> int:
    """x_g0x.main with the injected project (main(argv, *, project) of INTERFACES.md section 20.8). Before R4a main
    took argv only, so the fail-first runs of these tests show the missing behaviour rather than a TypeError."""
    if "project" in inspect.signature(x_g0x.main).parameters:
        return x_g0x.main(list(argv), project=project)
    return x_g0x.main(list(argv))


def public_world(tmp_path, monkeypatch, ids=("p1", "p2"), *, t_size=2, t_min=1, d=D_ORDER, bind=True, sealed=True):
    """Public scenes received and checked (T = the first t_size in public order), public.csv over T, the project P,
    the phase-1 D order and (bind) the passing item 9 record of public.csv and (sealed) the T seal."""
    monkeypatch.setattr(x_g0x, "T_SIZE", t_size)
    monkeypatch.setattr(x_g0x, "T_MIN", t_min)
    root = tmp_path / "root"
    manifest = _downloader(root, "public", ids)
    _synthetic(monkeypatch, manifest)
    order = x_g0x.split_order(manifest, "public")
    scenes = {s: xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=200 + i, wedge_cols=60)
              for i, s in enumerate(order)}
    assert x_g0x.main(["scenes", "--split", "public", "--root", str(root), "--trash-dir",
                       str(tmp_path / "trash")]) == x_g0x.EXIT_OK
    t = order[:t_size]
    csv = xs.write_label_csv(root / "public.csv", *[xs.label_rows(scenes[s], [150], [250]) for s in t])
    proj = make_project(tmp_path / "proj")
    if bind:
        put_item9("public", "label", csv)
    put_d_sets(d)
    idx = seal(proj, t, d) if sealed else {}
    argv = ["labels", "--split", "public", "--root", str(root), "--labels", str(csv)]
    return SimpleNamespace(root=root, order=order, t=t, csv=csv, proj=proj, argv=argv, scenes=scenes, idx=idx)


def validation_world(tmp_path, monkeypatch, ids=("v1",), *, bind=True):
    """A complete synthetic D (D_SIZE = len(ids)) received and checked, validation.csv, the project P and (bind)
    the passing item 9 record of validation.csv."""
    monkeypatch.setattr(x_g0x, "D_SIZE", len(ids))
    root = tmp_path / "vroot"
    manifest = _downloader(root, "validation", ids)
    _synthetic(monkeypatch, manifest)
    order = x_g0x.split_order(manifest, "validation")
    scenes = {s: xs.write_scene(root, "validation", s, H=H, W=W, land_cols=60, seed=30 + i, wedge_cols=60)
              for i, s in enumerate(order)}
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir",
                       str(tmp_path / "trash")]) == x_g0x.EXIT_OK
    csv = xs.write_label_csv(root / "validation.csv", *[xs.label_rows(scenes[s], [150], [250]) for s in order])
    proj = make_project(tmp_path / "proj")
    if bind:
        put_item9("validation", "label", csv)
    argv = ["labels", "--split", "validation", "--root", str(root), "--labels", str(csv)]
    return SimpleNamespace(root=root, order=order, csv=csv, proj=proj, argv=argv, scenes=scenes, manifest=manifest)


def world(split, tmp_path, monkeypatch, **kw):
    return (public_world if split == "public" else validation_world)(tmp_path, monkeypatch, **kw)


def _stop_result(kind: str) -> xg0x.G0XResult:
    return {"item10": xg0x.G0XResult(10, False, "stop", {"error": "a value outside its range"}),
            "item13": xg0x.G0XResult(13, False, "stop", {"ok": False}),
            "label_join": xg0x.G0XResult(12, False, "stop", {"ok": False}, check="label_join")}[kind]


def _move_read(sec: dict, split: str, utc: str) -> None:
    """The label read of the labels record of the split, moved to ``utc`` with the record (public runs only)."""
    i = sec["labels"][split].get("label_read_index")
    if i is not None:
        sec["label_reads"][split][i]["utc"] = utc


def make_stop(split: str, kind: str, utc: str = OLD) -> dict:
    """Turn the labels record of the split into one with a stopping result of ``kind`` (its time moved to utc)."""
    stop = _stop_result(kind)

    def fn(sec):
        rec = sec["labels"][split]
        rec["results"] = [r for r in rec["results"] if (r["item"], r["check"]) != (stop.item, stop.check)] + [
            stop.to_dict()]
        rec["checked_utc"] = utc
        _move_read(sec, split, utc)

    x_g0x.update_log(x_g0x.default_log(split), fn)
    return labels_record(split)


def no_stamp(section: dict, *drop) -> dict:
    """A log section without its time stamp and the keys given."""
    return {k: v for k, v in section.items() if k not in ("updated_utc", *drop)}


def set_checked_utc(split: str, utc: str) -> dict:
    def fn(sec):
        sec["labels"][split]["checked_utc"] = utc
        _move_read(sec, split, utc)

    x_g0x.update_log(x_g0x.default_log(split), fn)
    return labels_record(split)


@contextlib.contextmanager
def closed_path(path):
    """``path`` (a file, a folder, or None for nothing) without any permission bit while the block runs."""
    mode = None if path is None else stat.S_IMODE(os.lstat(path).st_mode)
    if mode is not None:
        os.chmod(path, 0)
    try:
        yield
    finally:
        if mode is not None:
            os.chmod(path, mode)


def opts(fix="deviations:31", trigger="item13") -> list:
    return ["--rerun-after-fix", fix, "--trigger", trigger]


# ------------------------------------------------------------------ main and the project P (section 20.8)


def test_main_takes_the_project_as_a_keyword_only_argument():
    sig = inspect.signature(x_g0x.main)
    assert list(sig.parameters) == ["argv", "project"]
    assert sig.parameters["argv"].default is None
    p = sig.parameters["project"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None


def _fake_xp2run(monkeypatch, cache_project):
    import sarscreen
    fake = types.ModuleType("sarscreen.xp2run")
    fake.cache_project = cache_project
    monkeypatch.setitem(sys.modules, "sarscreen.xp2run", fake)
    monkeypatch.setattr(sarscreen, "xp2run", fake, raising=False)
    return fake


def test_project_none_means_xp2run_cache_project(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.8: main(argv) without a project takes P from xp2run.cache_project() (imported at
    call time); the seal is checked and the gate report hashed under that P."""
    w = public_world(tmp_path, monkeypatch)
    calls = []
    _fake_xp2run(monkeypatch, lambda: calls.append(1) or w.proj)
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert calls and rec["gate_report_sha256"] == gate_sha(w.proj) and rec["t_read_only_index"] == w.idx["read_only"]


@pytest.mark.parametrize("how", ["refused", "missing"])
def test_a_project_that_cannot_be_resolved_is_a_refusal(tmp_path, monkeypatch, capsys, how):
    """A refusal of xp2run.cache_project (the roots do not lie in one project folder), or no xp2run module, is a
    refusal (exit 2) before the label file is read; nothing is written."""
    w = validation_world(tmp_path, monkeypatch)
    if how == "refused":
        def refuse():
            raise xrun.RunRefused("the phase-1 and phase-2 roots do not lie in one project folder")

        _fake_xp2run(monkeypatch, refuse)
    else:
        import sarscreen
        monkeypatch.setitem(sys.modules, "sarscreen.xp2run", None)  # an import of it raises ImportError
        monkeypatch.delattr(sarscreen, "xp2run", raising=False)
    calls = label_spy(monkeypatch)
    before = log_bytes("validation")
    assert x_g0x.main(w.argv) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "x_g0x: refused:" in err and calls == [] and log_bytes("validation") == before, err


# ------------------------------------------------------------------ B1, B2: the label file and its item 9 record


@pytest.mark.parametrize("split", ["validation", "public"])
def test_b1_the_label_file_is_named_as_the_rule_names_it(tmp_path, monkeypatch, capsys, split):
    """B1: the --labels name equals rule_v3.LABEL_FILES[split]; a copy under another name (here the other split's
    name, bound to an item 9 record of its own bytes) is refused before anything is parsed or written."""
    w = world(split, tmp_path, monkeypatch)
    other = w.root / rule_v3.LABEL_FILES["validation" if split == "public" else "public"]
    shutil.copyfile(w.csv, other)
    put_item9(split, "label", other, utc=ITEM9_LATER)
    calls = label_spy(monkeypatch)
    before = log_bytes(split)
    argv = [str(other) if a == str(w.csv) else a for a in w.argv]
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "must be named" in err and rule_v3.LABEL_FILES[split] in err and "nothing is parsed or written" in err, err
    assert calls == [] and log_bytes(split) == before


B2_CASES = {"no_record": "has no item 9 record", "changed_bytes": "item 9 recorded",
            "latest_redownload": "did not pass", "latest_other_sha": "item 9 recorded",
            "other_name": "is not the file item 9 recorded", "link": "is not a regular file", "folder": "is a folder",
            "below_a_file": "is missing", "unreadable": "cannot be read (PermissionError)",
            "closed_folder": "cannot be read (PermissionError)", "no_time": "has no time (checked_utc)"}


@pytest.mark.parametrize("split", ["validation", "public"])
@pytest.mark.parametrize("case", sorted(B2_CASES))
def test_b2_the_label_file_is_bound_to_the_latest_passing_item9_record(tmp_path, monkeypatch, capsys, split, case):
    """B2 (DEC22 item 13): the SHA-256 of the label file equals details.sha256 of the latest item 9 record of
    label/<split>, which passed (consequence none), names this file and has its time; a link or a folder is never
    hashed; a name below a regular file is missing, and a file or folder that cannot be read is a refusal too, never
    an internal error. Any other state is a refusal (exit 2) before the parse, and before s_VH is computed or logged
    (validation)."""
    w = world(split, tmp_path, monkeypatch, bind=case != "no_record")
    argv, closed = list(w.argv), None
    if case == "changed_bytes":
        with open(w.csv, "a", encoding="utf-8") as f:
            f.write("\n")
    elif case == "latest_redownload":
        put_item9(split, "label", w.csv, passed=False, consequence="redownload", utc=ITEM9_LATER)
    elif case == "latest_other_sha":
        put_item9(split, "label", w.csv, sha256="0" * 64, utc=ITEM9_LATER)
    elif case == "other_name":
        put_item9(split, "label", w.csv, name="old_" + w.csv.name, utc=ITEM9_LATER)
    elif case in ("link", "folder"):
        kept = w.root / "kept" / w.csv.name
        kept.parent.mkdir()
        os.replace(w.csv, kept)
        if case == "link":
            os.symlink(kept, w.csv)
        else:
            w.csv.mkdir()
    elif case == "below_a_file":  # <root>/public.csv/public.csv: lstat raises NotADirectoryError
        argv[-1] = str(w.csv / w.csv.name)
    elif case == "unreadable":
        closed = w.csv
    elif case == "closed_folder":  # lstat itself raises PermissionError
        closed = w.root / "closed"
        closed.mkdir()
        shutil.copyfile(w.csv, closed / w.csv.name)
        argv[-1] = str(closed / w.csv.name)
    elif case == "no_time":
        x_g0x.update_log(x_g0x.default_log(split), lambda sec: sec["files"][f"label/{split}"][-1].pop("checked_utc"))
    calls = label_spy(monkeypatch)
    before = log_bytes(split)
    with closed_path(closed):
        assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert B2_CASES[case] in err and "nothing is parsed or written" in err and str(tmp_path) not in err, err
    assert calls == [] and log_bytes(split) == before
    assert x_g0x.S_VH_KEY not in (x_g0x.read_log(x_g0x.default_log(split)).get("g0x") or {})


def test_b2_a_bound_validation_run_records_the_binding_fields(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.8: the validation labels record gains label_file_sha256, item9_checked_utc and
    gate_report_sha256 only (no seal fields); a validation run before remove_d may run again (B5 is public only)."""
    w = validation_world(tmp_path, monkeypatch)
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("validation")
    assert rec["label_file_sha256"] == sha256_of(w.csv) and rec["item9_checked_utc"] == ITEM9_UTC
    assert rec["gate_report_sha256"] == gate_sha(w.proj) and calls == ["validation.csv"]
    assert not {"t_read_only_index", "t_read_only_utc", "t_generation", "p2_env", "rerun", "previous",
                "label_tool_hashes"} & set(rec)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK and calls == ["validation.csv"] * 2


def test_an_s_vh_stop_record_carries_the_binding_fields(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.8: the validation labels record of an s_VH mismatch (DEC11 decision 7), written by a
    bound run, has the binding fields too; the label file is not read."""
    w = validation_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    x_g0x.update_log(x_g0x.default_log("validation"),
                     lambda sec: sec[x_g0x.S_VH_KEY].__setitem__("n_45", sec[x_g0x.S_VH_KEY]["n_45"] + 1))
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    assert "differs from the record logged before" in capsys.readouterr().out and calls == []
    rec = labels_record("validation")
    assert [(r["item"], r["check"]) for r in rec["results"]] == [(8, x_g0x.S_VH_KEY)]
    assert rec["label_file_sha256"] == sha256_of(w.csv) and rec["item9_checked_utc"] == ITEM9_UTC
    assert rec["gate_report_sha256"] == gate_sha(w.proj) and "previous" in rec


CHANGES = {"before_the_parse": "has SHA-256", "after_the_parse": "has SHA-256", "column_dropped": "has SHA-256",
           "removed_after_the_parse": "is missing", "unreadable_after_the_parse": "cannot be read"}


@pytest.mark.parametrize("split", ["validation", "public"])
@pytest.mark.parametrize("case", sorted(CHANGES))
def test_the_label_file_is_hashed_again_after_the_parse(tmp_path, monkeypatch, capsys, split, case):
    """Code round R4a (builder review of B2): the labels record is permanent evidence, so its label_file_sha256 is
    that of the bytes parsed. The label file is hashed again after the parse, before any item is computed or the
    record written; a file that changed between the two hashes (before or after the parse, also one that lost a
    required column, which would otherwise be an item 10 stop), or that is gone or unreadable, is a refusal (exit 2)
    and no labels record is written."""
    w = world(split, tmp_path, monkeypatch)
    real = xlabels.read_label_file
    asked = []

    def changing(path, *, gate):
        asked.append(Path(path).name)
        text = w.csv.read_text(encoding="utf-8")
        if case == "before_the_parse":
            w.csv.write_text(text + "\n", encoding="utf-8")
        elif case == "column_dropped":
            w.csv.write_text(text.replace("confidence", "konfidence", 1), encoding="utf-8")
        df = real(path, gate=gate)
        if case == "after_the_parse":
            w.csv.write_text(text + "\n", encoding="utf-8")
        elif case == "removed_after_the_parse":
            os.replace(w.csv, w.root / "moved.csv")
        elif case == "unreadable_after_the_parse":
            os.chmod(w.csv, 0)
        return df

    monkeypatch.setattr(xlabels, "read_label_file", changing)
    want, before = sha256_of(w.csv), log_bytes(split)
    try:
        assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    finally:
        if case == "unreadable_after_the_parse":
            os.chmod(w.csv, 0o644)
    err = capsys.readouterr().err
    assert CHANGES[case] in err and "no labels record is written" in err and str(tmp_path) not in err, err
    if CHANGES[case] == "has SHA-256":
        assert f"has SHA-256 {sha256_of(w.csv)} after the parse, {want} before it" in err, err
    assert asked == [w.csv.name] and labels_record(split) is None
    if split == "public":  # the label file was read: that stays in the log (the validation run logs its s_VH there)
        (read, end), old = label_reads(), json.loads(before)
        assert (read["kind"], read["label_file_sha256"]) == ("label_read", want)
        assert (end["kind"], end["read_index"], end["reason"]) == ("label_read_ended", 0, "refused")
        assert no_stamp(old["g0x"]) == no_stamp(json.loads(log_bytes(split))["g0x"], "label_reads")
        assert old["phase2"] == json.loads(log_bytes(split))["phase2"]


def test_b3_the_validation_labels_are_refused_once_d_is_removed(tmp_path, monkeypatch, capsys):
    w = validation_world(tmp_path, monkeypatch)
    x_g0x.update_log(x_g0x.default_log("validation"),
                     lambda sec: sec.__setitem__("remove_d", {"kind": "remove_d", "utc": "2026-01-05T00:00:00Z"}),
                     section="phase1")
    calls = label_spy(monkeypatch)
    before = log_bytes("validation")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "remove_d" in err and "nothing is parsed or written" in err and calls == []
    assert log_bytes("validation") == before


# ------------------------------------------------------------------ B4: the complete T seal (DEC22 items 5 and 7)


def _cache_file(w, k: int = 0, kind: str = tc.T_SCENE_KINDS[0]) -> Path:
    return w.proj.joinpath(*tc.t_cache_path(w.t[0], kind, k).split("/"))


SEAL_CASES = {"no_phase2": SEAL_STAGE_TEXT, "verification_only": SEAL_STAGE_TEXT, "t_pass_stage": SEAL_STAGE_TEXT,
              "missing_t_scene": SEAL_STAGE_TEXT, "other_d_order": SEAL_STAGE_TEXT, "changed_cache": SEAL_STAGE_TEXT,
              "changed_learned_cache": "det896.npz", "no_learned_record": "phase2.sdet_t.",
              "writable_cache": SEAL_STAGE_TEXT, "t_rerun_after_seal": SEAL_STAGE_TEXT,
              "stale_reason_after_seal": SEAL_STAGE_TEXT, "no_d_sets": "D order",
              "replaced_generation": "generation 0 is replaced by the t_rerun at phase2 event 2",
              "generation_false": SEAL_STAGE_TEXT, "empty_d_order": "missing or not a list of scene IDs",
              "d_order_with_a_t_scene": "the T seal cannot be checked"}


@pytest.mark.parametrize("case", sorted(SEAL_CASES))
def test_b4_the_public_labels_need_the_complete_t_seal(tmp_path, monkeypatch, capsys, case):
    """B4 (DEC22 items 5 and 7): x_tcachelist.t_seal_problems(P, phase2, t_order = the accepted T, d_order = the
    phase-1 D order) must be empty: no seal, a verification without its t_read_only record, a seal of another
    stage, of another T or D, a changed or writable cache (a learned one of R5 included, or its scene record gone),
    a t_rerun or stale_reason record after the seal, a new
    verification and seal of a generation that a t_rerun record has replaced, a generation that is no number, or no
    phase-1 D order (also an empty one, or one that shares a scene with T): refused (exit 2) before the parse,
    nothing written."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    if case == "verification_only":
        seal(w.proj, w.t)
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["events"].pop(), section="phase2")
    elif case == "t_pass_stage":
        seal(w.proj, w.t, stage="t-pass")
    elif case == "missing_t_scene":
        seal(w.proj, w.t[:1])
    elif case == "other_d_order":
        seal(w.proj, w.t, ("dd2",))
    elif case == "no_learned_record":
        seal(w.proj, w.t)
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["sdet_t"].pop(w.t[0]), section="phase2")
    elif case in ("changed_cache", "changed_learned_cache", "writable_cache"):
        seal(w.proj, w.t)
        f = _cache_file(w, kind="det896") if case == "changed_learned_cache" else _cache_file(w)
        os.chmod(f, 0o644)
        if case != "writable_cache":
            f.write_bytes(b"another byte string")
            os.chmod(f, 0o444)
    elif case == "t_rerun_after_seal":
        seal(w.proj, w.t)
        add_event({"kind": "t_rerun", "utc": RR, "generation": 1, "previous": 0, "trigger": "gate_v",
                   "fix": "deviations:31"})
    elif case == "stale_reason_after_seal":
        seal(w.proj, w.t)
        add_event({"kind": "stale_reason", "utc": STALE, "reason": "a fix of the T cache code"})
    elif case == "replaced_generation":  # the caches of generation 0 verified and sealed again after a t_rerun of 1
        seal(w.proj, w.t)
        add_event({"kind": "t_rerun", "utc": RR, "generation": 1, "previous": 0, "trigger": "gate_v",
                   "fix": "deviations:31"})
        v, r = (dict(e) for e in x_g0x.read_log(x_g0x.default_log("public"))["phase2"]["events"][:2])
        i = add_event(dict(v, utc=V1))
        add_event(dict(r, utc=R1, verification=dict(r["verification"], index=i, utc=V1)))
    elif case == "generation_false":
        idx = seal(w.proj, w.t)
        x_g0x.update_log(x_g0x.default_log("public"),
                         lambda sec: sec["events"][idx["read_only"]].__setitem__("generation", False), section="phase2")
    elif case in ("empty_d_order", "d_order_with_a_t_scene"):
        seal(w.proj, w.t)
        put_d_sets([] if case == "empty_d_order" else [w.t[0]])
    elif case == "no_d_sets":
        seal(w.proj, w.t)
        x_g0x.update_log(x_g0x.default_log("validation"), lambda sec: sec.pop("d_sets"), section="phase1")
    calls = label_spy(monkeypatch)
    before = log_bytes("public")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert SEAL_CASES[case] in err and "nothing is parsed or written" in err, err
    assert calls == [] and log_bytes("public") == before and labels_record("public") is None


LABELS_FORMS = ("first", "item13", "label_join", "t_rerun")


def _labels_with(tmp_path, monkeypatch, form, change) -> tuple:
    """(world, argv) of a labels run of ``form`` whose other conditions all hold; ``change(producer_hashes)`` edits the
    latest t_read_only record as if the code had changed since."""
    if form == "t_rerun":
        w, _first, idx, _gate = _t_rerun_world(tmp_path, monkeypatch)
        argv = w.argv + opts(trigger=f"t_rerun:{idx['t_rerun']}")
    else:
        w = public_world(tmp_path, monkeypatch)
        argv, idx = w.argv, w.idx
        if form != "first":
            assert run(w.argv, w.proj) == x_g0x.EXIT_OK
            make_stop("public", form)
            new_gate(w.proj, "2")
            argv = w.argv + opts(add_entry(w.proj), form)
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: change(
        sec["events"][idx["read_only"]]["producer_hashes"]), section="phase2")
    return w, argv


@pytest.mark.parametrize("form", LABELS_FORMS)
@pytest.mark.parametrize("names", [("scripts/x_phase2.py",), ("src/sarscreen/xmask.py", "src/sarscreen/xg0x.py"),
                                   ("src/sarscreen/xp2infer.py",), ("no_producing_file.py",), ()])
def test_the_labels_are_refused_once_more_than_the_label_tool_changed(tmp_path, monkeypatch, capsys, names, form):
    """DEC23 item 10 and sheet S6 R21 (code round R4b): whatever the form of the run, nothing that made the sealed
    caches may have changed but the two files of the label tool: the guard would refuse them (t_caches_stale), so the
    labels would be read for nothing. No producer_hashes, or a name that is no producing file: refused too."""
    w, argv = _labels_with(tmp_path, monkeypatch, form,
                           (lambda h: h.update({n: "0" * 64 for n in names})) if names else lambda h: h.clear())
    capsys.readouterr()
    calls, before = label_spy(monkeypatch), log_bytes("public")
    monkeypatch.setattr(x_g0x, "item9_bound_problem", lambda *a: calls.append("hashed"))  # nor opened for its SHA-256
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    want = (f"{', '.join(n for n in names if 'xg0x' not in n)} changed since the T seal"
            if names and "no_producing" not in names[0] else "holds no producer_hashes")
    assert want in err and "nothing is parsed or written" in err, err
    assert calls == [] and log_bytes("public") == before


@pytest.mark.parametrize("form", LABELS_FORMS)
def test_a_fix_of_the_label_tool_alone_leaves_every_form_of_the_labels_run_open(tmp_path, monkeypatch, capsys, form):
    """DEC23 item 10: a fix of xg0x.py and xlabels.py asks for no stale_reason record and no T re-run."""
    w, argv = _labels_with(tmp_path, monkeypatch, form, lambda h: h.update(
        {"src/sarscreen/xg0x.py": "0" * 64, "src/sarscreen/xlabels.py": "0" * 64}))
    assert run(argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec.get("rerun", {"trigger": "first"})["trigger"].split(":")[0] == form


def test_b4_a_sealed_public_run_records_the_seal_and_the_binding_fields(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.8: the public labels record carries label_file_sha256, item9_checked_utc,
    gate_report_sha256, t_read_only_index, t_read_only_utc, t_generation and p2_env (the latest p2_env event with
    before "labels"); its checked_utc is later than the seal (DEC22 item 5)."""
    w = public_world(tmp_path, monkeypatch)
    add_event({"kind": "p2_env", "utc": "2026-01-02T00:30:00Z", "before": "labels"})  # not the latest
    i_env = add_event({"kind": "p2_env", "utc": "2026-01-02T01:00:00Z", "before": "labels"})
    add_event({"kind": "p2_env", "utc": "2026-01-02T02:00:00Z", "before": "stream"})  # another step
    add_event({"kind": "member_log", "utc": "2026-01-02T02:30:00Z", "before": "labels"})  # another kind
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["t_read_only_index"] == w.idx["read_only"] and rec["t_read_only_utc"] == R0 and rec["t_generation"] == 0
    assert rec["p2_env"] == {"index": i_env, "utc": "2026-01-02T01:00:00Z"}
    assert rec["label_file_sha256"] == sha256_of(w.csv) and rec["item9_checked_utc"] == ITEM9_UTC
    assert rec["gate_report_sha256"] == gate_sha(w.proj) and rec["accepted"] == w.t and rec["t_end"] == "complete"
    assert rec["checked_utc"] > R0 and "rerun" not in rec and "previous" not in rec and calls == ["public.csv"]
    assert rec["deviations_last_entry"] == 30 and "p2_env" not in capsys.readouterr().out
    assert rec["label_tool_hashes"] == {m: sha256_of(xrun.REAL_PROJECT / m) for m in (
        "src/sarscreen/xg0x.py", "src/sarscreen/xlabels.py")}
    (read,) = label_reads()
    assert (rec["label_read_index"], rec["earlier_label_reads"]) == (0, []) and read["rerun"] is None
    for k in ("label_file_sha256", "gate_report_sha256", "t_read_only_index", "t_read_only_utc", "t_generation",
              "deviations_last_entry", "label_file"):
        assert read[k] == rec[k], k
    assert set(read) == {"kind", "utc", "rerun", "label_file_sha256", "gate_report_sha256", "t_read_only_index",
                         "t_read_only_utc", "t_generation", "deviations_last_entry", "label_file"}


NO_P2_ENV = "no p2_env record for this labels run: run x_phase2.py env first (DEC22 item 9)"


@pytest.mark.parametrize("case", ["none", "before_the_seal", "new", "rerun_old", "rerun_same_second", "rerun_new"])
def test_the_p2_env_of_the_labels_record_is_one_of_this_run(tmp_path, monkeypatch, capsys, case):
    """DEC22 item 9: the p2_env record bound to the labels record is one written for this run: later than the seal
    and, on a re-run, later than the record it replaces. An older one is never bound in silence: the field is null
    and one line says so; the run goes on (the environment record is logged evidence, no condition)."""
    w = public_world(tmp_path, monkeypatch, sealed=False)

    def env(utc):
        return {"index": add_event({"kind": "p2_env", "utc": utc, "before": "labels"}), "utc": utc}

    want = None
    if case != "none":
        old = env("2026-01-01T12:00:00Z")
    seal(w.proj, w.t)
    if case not in ("none", "before_the_seal"):
        want = env("2026-01-02T01:00:00Z")
        assert want["index"] > old["index"]
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    out = capsys.readouterr().out
    assert labels_record("public")["p2_env"] == want and (f"x_g0x: {NO_P2_ENV}" in out) == (want is None)
    if not case.startswith("rerun"):
        return
    make_stop("public", "item13")  # its time is OLD
    new_gate(w.proj, "2")
    utc = {"rerun_old": None, "rerun_same_second": OLD, "rerun_new": "2026-01-03T00:00:01Z"}[case]
    got = env(utc) if utc else None
    want = got if case == "rerun_new" else None
    assert run(w.argv + opts(add_entry(w.proj)), w.proj) == x_g0x.EXIT_OK
    out = capsys.readouterr().out
    assert labels_record("public")["p2_env"] == want and (f"x_g0x: {NO_P2_ENV}" in out) == (want is None)


def test_the_p2_env_of_a_run_that_died_is_not_that_of_its_repeat(tmp_path, monkeypatch, capsys):
    """Section 20.8: later than every earlier label read too, also one that left no labels record."""
    w = public_world(tmp_path, monkeypatch)
    add_event({"kind": "p2_env", "utc": "2026-01-02T01:00:00Z", "before": "labels"})
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    assert NO_P2_ENV not in capsys.readouterr().out  # it was the record of that run
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    assert labels_record("public")["p2_env"] is None and f"x_g0x: {NO_P2_ENV}" in capsys.readouterr().out


def test_the_labels_record_must_be_later_than_the_latest_seal(tmp_path, monkeypatch, capsys):
    """DEC22 item 5: the labels record is later than the latest t_read_only record; a seal that is not earlier
    than the run (here one dated in the future) is a refusal."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    seal(w.proj, w.t, v_utc="2999-01-01T00:00:00Z", r_utc="2999-01-01T00:05:00Z")
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "DEC22 item 5" in err and calls == [] and labels_record("public") is None, err
    # a seal of the same second is not earlier than the run either
    monkeypatch.setattr(x_g0x, "_utc", lambda: "2999-01-01T00:05:00Z")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "is not earlier than this run" in capsys.readouterr().err and calls == [] and label_reads() == []
    monkeypatch.setattr(x_g0x, "_utc", lambda: "2999-01-01T00:05:01Z")
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


# ------------------------------------------------------------------ B5, B6, A3 and the re-run path (section 20.16)


def test_b5_the_public_labels_record_is_write_once(tmp_path, monkeypatch, capsys):
    w = public_world(tmp_path, monkeypatch)
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    assert labels_record("public")["p2_env"] is None
    capsys.readouterr()
    before = log_bytes("public")
    new_gate(w.proj, "2")  # even under a new gate
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "write-once" in err and "nothing is parsed or written" in err and calls == ["public.csv"], err
    assert log_bytes("public") == before


@pytest.mark.parametrize("when", ["before_the_parse", "during_the_parse"])
@pytest.mark.parametrize("what", ["first", "rerun"])
def test_the_write_once_check_is_made_again_when_the_record_is_written(tmp_path, monkeypatch, capsys, what, when):
    """A labels record written by another run between the checks and the write is never replaced, on a first run and
    on a re-run (whose racing record keeps the time of the one it replaces: the whole record is compared, not its
    time): the read and the write check the record of the split again under the log lock and refuse. When the other
    record is there before the label file is read, nothing is parsed."""
    w = public_world(tmp_path, monkeypatch)
    argv = list(w.argv)
    if what == "rerun":
        assert run(w.argv, w.proj) == x_g0x.EXIT_OK
        make_stop("public", "item13")
        new_gate(w.proj, "2")
        argv += opts(add_entry(w.proj))
    n = len(label_reads())
    calls = label_spy(monkeypatch)
    other = dict(labels_record("public") or {"checked_utc": OLD, "accepted": list(w.t), "label_file": "public.csv"},
                 results=[], note="written by another run")

    def racing(real):
        def call(*a, **k):
            x_g0x.update_log(x_g0x.default_log("public"),
                             lambda sec: sec.setdefault("labels", {}).__setitem__("public", dict(other)))
            return real(*a, **k)
        return call

    owner, name = (x_g0x, "check_c1_records") if when == "before_the_parse" else (xlabels, "read_label_file")
    monkeypatch.setattr(owner, name, racing(getattr(owner, name)))
    capsys.readouterr()
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "write-once" in capsys.readouterr().err and labels_record("public") == other
    got = [e["kind"] for e in label_reads()[n:]]
    if when == "before_the_parse":
        assert calls == [] and got == []
    else:
        assert calls == ["public.csv"] and got == ["label_read", "label_read_ended"]


def _accept_again(w, scene: str) -> None:
    """The downloader's record of ``scene`` streamed again for reason cache."""
    with open(w.root / x_download.LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"status": "accepted", "scene": scene, "split": "public",
                            "sha1": hashlib.sha1(scene.encode()).hexdigest(), "started_utc": "2026-01-05T00:00:00Z",
                            "accepted_utc": "2026-01-05T00:00:00Z", "restream": True, "restream_reason": "cache",
                            "receipts_before": 1}) + "\n")


def _other_read(sec: dict) -> None:
    sec.setdefault("label_reads", {}).setdefault("public", []).append(
        {"kind": "label_read", "utc": OLD, "t_read_only_index": 0, "t_read_only_utc": R0, "gate_report_sha256": GATE})


#: case -> (what another tool logs meanwhile, the exit code of the plain run after it)
MEANWHILE = {
    "stop": (lambda w: add_event({"kind": "stop", "utc": RR, "step": "check", "reason": "raster_counts"}), 4),
    "restream": (lambda w: _accept_again(w, w.t[0]), 4),
    "t_rerun": (lambda w: add_event({"kind": "t_rerun", "utc": RR, "generation": 1, "fix": "deviations:31"}), 2),
    "stale_reason": (lambda w: add_event({"kind": "stale_reason", "utc": RR, "reason": "a fix"}), 2),
    "write_once_rerun": (lambda w: x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.__setitem__(
        "reruns", [{"key": ["t_sets"], "utc": RR}]), section="phase2"), 2),
    "label_read": (lambda w: x_g0x.update_log(x_g0x.default_log("public"), _other_read), 2),
    "item9": (lambda w: put_item9("public", "label", w.csv, passed=False, consequence="stop", utc=ITEM9_LATER), 2),
}


@pytest.mark.parametrize("when", ["rehash", "after_the_checks"])
@pytest.mark.parametrize("case", sorted(MEANWHILE))
def test_what_another_tool_logs_before_the_parse_is_seen(tmp_path, monkeypatch, capsys, case, when):
    """DEC22 items 5 and 8: the checks of a labels run read the logs once, and the sealed T caches are hashed after
    that (minutes of time). Whatever another tool logs until the label file is parsed (a stop, a T cache re-stream, a
    T re-run, a stale_reason, a re-run write-once record, a read of the label file, an item 9 record) could forbid the
    run, so the last step before the parse, under the log lock, refuses when the logs are not the ones the checks
    read. Nothing is parsed and no label read is logged; the next run judges the new records."""
    w = public_world(tmp_path, monkeypatch)
    change, code = MEANWHILE[case]
    owner, name = (tc, "_rehash_problems") if when == "rehash" else (x_g0x, "check_c1_records")
    real, calls, done = getattr(owner, name), label_spy(monkeypatch), []

    def racing(*a, **k):
        if not done:
            done.append(1)
            change(w)
        return real(*a, **k)

    monkeypatch.setattr(owner, name, racing)
    capsys.readouterr()
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "changed after the checks of this run" in err and "nothing is parsed or written" in err, err
    assert done == [1] and calls == [] and labels_record("public") is None
    assert len(label_reads()) == (1 if case == "label_read" else 0)
    assert run(w.argv, w.proj) == code and calls == []


def test_a_scene_stop_logged_right_after_the_held_scenes_were_judged_is_seen(tmp_path, monkeypatch, capsys):
    """The log the run compares at its last step is the one all of its stops were judged on, the held scenes first (here
    a received scene after the last one of T, whose record no other check of the run reads)."""
    w = public_world(tmp_path, monkeypatch, t_size=1)
    after_t = w.order[1]
    real, calls, done = x_g0x.held_in_order, label_spy(monkeypatch), []

    def held(*a, **k):
        out = real(*a, **k)
        if not done:
            done.append(1)
            x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["scenes"].__setitem__(
                after_t, {"split": "public", "checked_utc": RR, "results": [], "line": None}))
        return out

    monkeypatch.setattr(x_g0x, "held_in_order", held)
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "changed after the checks of this run" in capsys.readouterr().err and calls == [] and label_reads() == []
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP and calls == []


@pytest.mark.parametrize("kind", ["item10", "item13", "label_join"])
def test_a3_a_stopping_public_record_holds_the_labels_run(tmp_path, monkeypatch, capsys, kind):
    """A3 (DEC22 item 12): an existing public labels record with a stopping result: exit 4, nothing read or
    written, also with one re-run option alone (a stop before a refusal); an item 10 stop has no re-run path, so
    it exits 4 even with both options."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    make_stop("public", kind)
    new_gate(w.proj, "2")
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    before = log_bytes("public")
    trigger = "label_join" if kind == "label_join" else "item13"
    argvs = [w.argv, w.argv + ["--rerun-after-fix", "deviations:31"], w.argv + ["--trigger", trigger]]
    if kind == "item10":
        argvs.append(w.argv + opts(trigger=trigger))
    for argv in argvs:
        assert run(argv, w.proj) == x_g0x.EXIT_STOP, argv
        out = capsys.readouterr().out
        assert "holds a stopping result" in out and "nothing is read or written" in out, out
        if kind == "item10":
            assert "no re-run path" in out
    assert calls == [] and log_bytes("public") == before


def test_a3_an_item10_stop_beside_another_stop_has_no_rerun_path(tmp_path, monkeypatch, capsys):
    """DEC22 item 12: one item 10 stop in the record is enough; a record that stops on item 10 and on the item 12
    join stays held (exit 4) with both re-run options and the trigger that matches its other stop."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    make_stop("public", "item10")
    rec = make_stop("public", "label_join")
    assert [(r["item"], r["check"]) for r in rec["results"] if r["consequence"] in xg0x.STOP_CONSEQUENCES] == [
        (10, ""), (12, "label_join")]
    new_gate(w.proj, "2")
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    before = log_bytes("public")
    for argv in (w.argv + opts(trigger="label_join"), w.argv):
        assert run(argv, w.proj) == x_g0x.EXIT_STOP
        assert "no re-run path" in capsys.readouterr().out
    assert calls == [] and log_bytes("public") == before


def test_a3_a_stopping_validation_record_holds_the_validation_labels_run(tmp_path, monkeypatch, capsys):
    """A3 holds the validation split too; with both re-run options, which are for the public labels only, the stop
    (exit 4) still comes before that refusal (exit 2)."""
    w = validation_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    make_stop("validation", "item13")
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    before = log_bytes("validation")
    for argv in (w.argv, w.argv + opts()):
        assert run(argv, w.proj) == x_g0x.EXIT_STOP
        assert "holds a stopping result" in capsys.readouterr().out and calls == []
    assert log_bytes("validation") == before


@pytest.mark.parametrize("results", [None, {}, ["item 13"]], ids=["null", "object", "strings"])
def test_a_labels_record_out_of_form_is_a_refusal_never_no_stop(tmp_path, monkeypatch, capsys, results):
    """A labels record whose results are not a list of results cannot say that nothing stops: exit 2, nothing read or
    written, for a validation run, a plain public run and a public re-run that meets every other condition."""
    v = validation_world(tmp_path / "v", monkeypatch)
    assert run(v.argv, v.proj) == x_g0x.EXIT_OK
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)  # its gate and manifest are the public ones
    for split in ("validation", "public"):
        x_g0x.update_log(x_g0x.default_log(split), lambda sec: sec["labels"][split].__setitem__("results", results))
    calls = label_spy(monkeypatch)
    runs = [("public", w, w.argv), ("public", w, w.argv + opts(trigger=f"t_rerun:{idx['t_rerun']}"))]
    # the public runs first read the validation log (x_holds.phase_two_hold), so its record is put right for them
    good = labels_record("validation")
    x_g0x.update_log(x_g0x.default_log("validation"),
                     lambda sec: sec["labels"]["validation"].__setitem__("results", []))
    for split, wd, argv in runs:
        before = log_bytes(split)
        capsys.readouterr()
        assert run(argv, wd.proj) == x_g0x.EXIT_REFUSED, argv
        err = capsys.readouterr().err
        assert f"the {split} labels record of the G0-X log is not in the expected form" in err, err
        assert calls == [] and log_bytes(split) == before
    x_g0x.update_log(x_g0x.default_log("validation"), lambda sec: sec["labels"].__setitem__("validation", good))
    _synthetic(monkeypatch, v.manifest)
    before = log_bytes("validation")
    assert run(v.argv, v.proj) == x_g0x.EXIT_REFUSED
    assert "the validation labels record of the G0-X log is not in the expected form" in capsys.readouterr().err
    assert calls == [] and log_bytes("validation") == before


@pytest.mark.parametrize("trigger", ["item13", "label_join"])
def test_a_rerun_after_a_label_tool_fix(tmp_path, monkeypatch, capsys, trigger):
    """INTERFACES.md section 20.16: an item 13 or item 12 (label_join) stop may be run again with --rerun-after-fix
    REF (a DEVIATIONS entry after the sealed generation) and the matching --trigger under a new gate; the new record
    keeps the earlier one whole under "previous" and records rerun {trigger, fix, utc}. The passing record is
    write-once again."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    first = make_stop("public", trigger)
    g2 = new_gate(w.proj, "2")
    calls = label_spy(monkeypatch)
    capsys.readouterr()
    argv = w.argv + opts(add_entry(w.proj), trigger)
    assert run(argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["rerun"]["trigger"] == trigger and rec["rerun"]["fix"] == "deviations:31"
    assert UTC_RE.match(rec["rerun"]["utc"]) and rec["previous"] == first and rec["gate_report_sha256"] == g2
    assert not any(r["consequence"] in xg0x.STOP_CONSEQUENCES for r in rec["results"]) and calls == ["public.csv"]
    new_gate(w.proj, "3")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED and "write-once" in capsys.readouterr().err
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED  # the trigger needs a stopping result now
    assert "matching stopping result" in capsys.readouterr().err and calls == ["public.csv"]


RERUN_REFUSALS = {"fix_only": "go together", "trigger_only": "go together", "same_gate": "gate report",
                  "wrong_trigger": "matching stopping result", "trigger_form": "--trigger is",
                  "fix_form": "a fix reference is", "fix_not_after_seal": "does not postdate",
                  "fix_no_entry": "has no entry 32", "stale_reason_spoils_seal": SEAL_STAGE_TEXT,
                  "later_seal": "t_rerun:<N>", "no_seal_index": "holds no seal fields",
                  "no_seal_utc": "holds no seal fields", "no_record_utc": "holds no seal fields",
                  "no_deviations_floor": "holds no deviations_last_entry", "index_of_no_seal": "deviations_last_entry",
                  "later_seal_earlier_time": "t_rerun:<N>", "index_out_of_range": "holds no deviations_last_entry",
                  "no_record_entry": "the existing public labels record holds no deviations_last_entry"}


@pytest.mark.parametrize("case", sorted(RERUN_REFUSALS))
def test_a_rerun_is_refused_unless_every_condition_holds(tmp_path, monkeypatch, capsys, case):
    """INTERFACES.md section 20.16: one option without the other; the same gate as the earlier record; a trigger
    without the matching stopping result or not in the form item13 | label_join | t_rerun:<N> (a CRS fix reaches the
    labels through a T re-run); a fix reference out of form, not after the sealed generation or naming no entry; a
    stale_reason record after the seal (the T caches are stale, so the seal is incomplete, and item13 and label_join
    never take a stale_reason reference); an item13 or label_join trigger after a later seal (that needs
    t_rerun:<N>); an existing record without its seal fields, or whose t_read_only record holds no
    deviations_last_entry, so nothing dates the fix: refused (exit 2), nothing read or written."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    if case not in ("fix_only", "trigger_only"):
        make_stop("public", "item13")
    if case != "same_gate":
        new_gate(w.proj, "2")
    fix, trigger = add_entry(w.proj), "item13"
    if case == "wrong_trigger":
        trigger = "label_join"
    elif case == "trigger_form":
        trigger = "crs"
    elif case == "fix_form":
        fix = "entry 31"
    elif case == "fix_not_after_seal":
        fix = "deviations:30"
    elif case == "fix_no_entry":
        fix = "deviations:32"
    elif case == "stale_reason_spoils_seal":
        fix = f"stale_reason:{add_event({'kind': 'stale_reason', 'utc': STALE, 'reason': 'a label-tool fix'})}"
    elif case == "later_seal":
        seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1)
    elif case == "later_seal_earlier_time":  # the order of the log decides, not the clock
        seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1)
        set_checked_utc("public", "2026-01-09T00:00:00Z")
    elif case == "no_record_entry":
        x_g0x.update_log(x_g0x.default_log("public"),
                         lambda sec: sec["labels"]["public"].pop("deviations_last_entry"))
    elif case == "index_out_of_range":
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].__setitem__(
            "t_read_only_index", 99))
    elif case in ("no_seal_index", "no_seal_utc", "no_record_utc"):
        field = {"no_seal_index": "t_read_only_index", "no_seal_utc": "t_read_only_utc",
                 "no_record_utc": "checked_utc"}[case]
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].pop(field))
    elif case == "no_deviations_floor":
        x_g0x.update_log(x_g0x.default_log("public"),
                         lambda sec: sec["events"][w.idx["read_only"]].pop("deviations_last_entry"), section="phase2")
    elif case == "index_of_no_seal":  # the index names an event that is no t_read_only record
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].__setitem__(
            "t_read_only_index", w.idx["verification"]))
    extra = {"fix_only": ["--rerun-after-fix", fix], "trigger_only": ["--trigger", trigger]}.get(case,
                                                                                                opts(fix, trigger))
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    before = log_bytes("public")
    assert run(w.argv + extra, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert RERUN_REFUSALS[case] in err and "x_g0x: refused:" in err, err
    assert calls == [] and log_bytes("public") == before


def test_the_rerun_options_are_for_the_public_labels_only(tmp_path, monkeypatch, capsys):
    w = validation_world(tmp_path, monkeypatch)
    calls = label_spy(monkeypatch)
    assert run(w.argv + opts(), w.proj) == x_g0x.EXIT_REFUSED
    assert "public labels only" in capsys.readouterr().err and calls == [] and labels_record("validation") is None


def _t_rerun_world(tmp_path, monkeypatch):
    """A passing public labels record (its time moved back to OLD), then DEVIATIONS entry 31 and a T re-run of
    generation 1 (t_rerun at RR, sealed at R1) and a new gate."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    first = set_checked_utc("public", OLD)
    add_entry(w.proj)
    idx = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1)
    g2 = new_gate(w.proj, "2")
    return w, first, idx, g2


def test_a_rerun_after_a_t_rerun_names_the_t_rerun_record(tmp_path, monkeypatch, capsys):
    """DEC22 item 5: a labels run after a T re-run whose seal is later than the public labels record needs
    --trigger t_rerun:<N> (N the t_rerun record, later than the labels record, of the generation the latest seal
    seals) with --rerun-after-fix and a new gate; the record is bound to the new seal."""
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED and "write-once" in capsys.readouterr().err
    assert run(w.argv + opts(), w.proj) == x_g0x.EXIT_REFUSED and calls == []
    capsys.readouterr()
    trigger = f"t_rerun:{idx['t_rerun']}"
    assert run(w.argv + opts(trigger=trigger), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["t_generation"] == 1 and rec["t_read_only_index"] == idx["read_only"] and rec["t_read_only_utc"] == R1
    assert rec["rerun"] == {"trigger": trigger, "fix": "deviations:31", "utc": rec["rerun"]["utc"]}
    assert rec["previous"] == first and rec["gate_report_sha256"] == g2 and calls == ["public.csv"]


def test_a_stale_reason_reference_works_with_t_rerun_after_the_new_seal(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.16: stale_reason:<N> is accepted only with --trigger t_rerun:<M> once the T re-run
    is sealed (the stale_reason record postdates the old seal and comes before the new one); between the
    stale_reason record and the new seal, and with item13 at any time, the same reference is refused. Sheet S6 R22: it
    is no fix of a stop of the labels, which has a DEVIATIONS entry of its own."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    clean = labels_record("public")
    make_stop("public", "item13")
    fix = f"stale_reason:{add_event({'kind': 'stale_reason', 'utc': STALE, 'reason': 'a fix of the T cache code'})}"
    new_gate(w.proj, "2")
    capsys.readouterr()
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_REFUSED and SEAL_STAGE_TEXT in capsys.readouterr().err
    idx = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1, fix=fix)
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_REFUSED
    assert "needs --trigger t_rerun:<N>" in capsys.readouterr().err
    argv = w.argv + opts(fix, f"t_rerun:{idx['t_rerun']}")
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "the fix of a stop of the public labels is a DEVIATIONS entry of its own" in capsys.readouterr().err
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"].__setitem__("public", clean))
    set_checked_utc("public", OLD)
    assert run(argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert labels_record("public")["rerun"]["fix"] == fix


def test_the_help_and_the_docstring_say_which_fix_reference_goes_with_which_trigger():
    """Builder review of B2: item13 and label_join take deviations:<M> only; stale_reason:<N> works only with
    t_rerun:<N> after a new seal (a stale_reason record spoils the seal it postdates)."""
    subs = next(a for a in x_g0x._parser()._actions if a.dest == "cmd").choices
    help_text = {a.dest: " ".join((a.help or "").split()) for a in subs["labels"]._actions}
    for text in (help_text["rerun_after_fix"], " ".join(x_g0x.__doc__.split())):
        assert "item13 and label_join take deviations:<M> only" in text, text
        assert "stale_reason:<N> works only with t_rerun:<N> after a new seal" in text, text
        assert "item 13 or label_join stop" in text and "with every trigger, an entry" in text, text


T_RERUN_REFUSALS = {"not_a_t_rerun": "is not a t_rerun record", "no_such_event": "is not a t_rerun record",
                    "no_time": "not later than",
                    "no_later_seal": "and its seal (DEC22 item 5)",
                    "other_generation": "generation", "other_fix": "differs from the fix",
                    "same_gate": "gate report", "fix_before_seal": "does not postdate"}


@pytest.mark.parametrize("case", sorted(T_RERUN_REFUSALS))
def test_a_t_rerun_trigger_is_refused_unless_it_names_the_right_record(tmp_path, monkeypatch, capsys, case):
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    n, fix = idx["t_rerun"], "deviations:31"
    if case == "not_a_t_rerun":
        n = idx["verification"]
    elif case == "no_such_event":
        n = 99
    elif case == "no_time":
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["events"][n].pop("utc"), section="phase2")
    elif case == "no_later_seal":  # sealed before the record although its t_rerun record is later (a clock set back)
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: [
            sec["events"][idx[k]].__setitem__("utc", u) for k, u in (("verification", V0), ("read_only", R0))]
            + [sec["events"][idx["read_only"]]["verification"].__setitem__("utc", V0)], section="phase2")
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].update(
            t_read_only_index=idx["read_only"], t_read_only_utc=R0, t_generation=1))
        fix = add_entry(w.proj, 32)  # later than the entries that seal had counted
    elif case == "other_generation":
        seal(w.proj, w.t, k=2, rerun_utc="2026-01-05T00:00:00Z", v_utc="2026-01-05T01:00:00Z",
             r_utc="2026-01-05T01:05:00Z")
    elif case == "other_fix":
        fix = add_entry(w.proj, 32, "Another fix")
    elif case == "same_gate":
        (w.proj / "logs" / "x_synthetic_tests.xml").write_bytes(GATE_XML)
    elif case == "fix_before_seal":
        fix = "deviations:30"
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    before = log_bytes("public")
    assert run(w.argv + opts(fix, f"t_rerun:{n}"), w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert T_RERUN_REFUSALS[case] in err, err
    assert calls == [] and log_bytes("public") == before


def test_a_rerun_chain_keeps_every_record_and_needs_a_gate_unlike_each(tmp_path, monkeypatch, capsys):
    """The earlier records are nested whole under "previous", never stripped; a re-run needs a gate report SHA-256
    unlike the first labels record's and unlike the record it replaces (INTERFACES.md section 20.16)."""
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    assert run(w.argv + opts(trigger=f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_OK
    second = set_checked_utc("public", "2026-01-04T02:00:00Z")
    fix = add_entry(w.proj, 32)
    idx2 = seal(w.proj, w.t, k=2, rerun_utc="2026-01-05T00:00:00Z", v_utc="2026-01-05T01:00:00Z",
                r_utc="2026-01-05T01:05:00Z", fix=fix)
    argv = w.argv + opts(fix, f"t_rerun:{idx2['t_rerun']}")
    capsys.readouterr()
    for gate_bytes in (GATE_XML, None):  # the first record's gate, then the second record's gate (g2)
        if gate_bytes is not None:
            (w.proj / "logs" / "x_synthetic_tests.xml").write_bytes(gate_bytes)
        else:
            new_gate(w.proj, "2")
        assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
        assert "gate report" in capsys.readouterr().err
    assert labels_record("public") == second
    g3 = new_gate(w.proj, "3")
    assert run(argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    third = labels_record("public")
    assert third["previous"] == second and third["previous"]["previous"] == first and third["t_generation"] == 2
    assert [third["gate_report_sha256"], second["gate_report_sha256"], first["gate_report_sha256"]] == [
        g3, g2, hashlib.sha256(GATE_XML).hexdigest()]


@pytest.mark.parametrize("trigger", ["item13", "label_join"])
def test_a_stop_after_a_t_rerun_is_answered_by_its_own_trigger(tmp_path, monkeypatch, capsys, trigger):
    """A labels record under the newest seal that stops takes item13 or label_join, also when the label file was read
    under an earlier seal too: that read was answered by the t_rerun run and asks for no further T re-run."""
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    assert run(w.argv + opts(trigger=f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_OK
    second = make_stop("public", trigger, utc="2026-01-04T02:00:00Z")
    assert second["t_read_only_index"] == idx["read_only"] and second["previous"] == first
    g3, fix = new_gate(w.proj, "3"), add_entry(w.proj, 32)
    capsys.readouterr()
    assert run(w.argv + opts(fix, trigger), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    third = labels_record("public")
    assert third["previous"] == second and third["gate_report_sha256"] == g3 and third["t_generation"] == 1
    assert third["rerun"] == {"trigger": trigger, "fix": fix, "utc": third["rerun"]["utc"]}


def test_b6_an_open_guard_refuses_the_labels_unless_on_the_rerun_path(tmp_path, monkeypatch, capsys):
    """B6: a guard_open record in the phase2 section refuses the public labels (exit 2) unless the run is a valid
    re-run (INTERFACES.md section 20.16)."""
    w = public_world(tmp_path, monkeypatch)
    guard = {GATE: {"kind": "guard_open", "utc": "2026-01-02T03:00:00Z", "gate": GATE}}
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.__setitem__("guard_open", guard), section="phase2")
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "guard_open" in capsys.readouterr().err and calls == [] and labels_record("public") is None
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.pop("guard_open"), section="phase2")
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    first = make_stop("public", "item13")
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.__setitem__("guard_open", guard), section="phase2")
    new_gate(w.proj, "2")
    capsys.readouterr()
    assert run(w.argv + opts(add_entry(w.proj)), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert labels_record("public")["previous"] == first and calls == ["public.csv"] * 2


# ------------------------------------------------------------------ the entry a fix reference names (section 20.16)


@pytest.mark.parametrize("trigger", ["item13", "label_join"])
def test_the_fix_entry_must_postdate_the_stopped_record_not_only_its_seal(tmp_path, monkeypatch, capsys, trigger):
    """DEC22 item 12 ("after a fix"): an entry written between the seal and the stopped run says nothing about that
    stop, so every public labels record keeps the number of the last DEVIATIONS entry at its run, and item13 and
    label_join take only a later one."""
    w = public_world(tmp_path, monkeypatch)
    early = add_entry(w.proj, 31, "Written after the seal, before the labels run")
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    assert make_stop("public", trigger)["deviations_last_entry"] == 31
    new_gate(w.proj, "2")
    capsys.readouterr()
    calls, before = label_spy(monkeypatch), log_bytes("public")
    assert run(w.argv + opts(early, trigger), w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "entry 31 does not postdate the public labels record it answers (last entry 31)" in err, err
    assert calls == [] and log_bytes("public") == before
    assert run(w.argv + opts(add_entry(w.proj, 32), trigger), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert labels_record("public")["deviations_last_entry"] == 32


@pytest.mark.parametrize("kind", ["item13", "label_join"])
@pytest.mark.parametrize("order", ["record_first", "t_rerun_first"])
def test_the_fix_of_a_stop_is_an_entry_after_it_through_a_t_rerun_too(tmp_path, monkeypatch, capsys, order, kind):
    """DEC23 item 2, sheet S6 R22: the stop of the labels record is answered by a DEVIATIONS entry written after it,
    whatever the order of the t_rerun record and the labels record in time. The entry that the T re-run names, 31, was
    there when the labels stopped, so it says nothing about that stop; 32 does."""
    w, real, n = public_world(tmp_path, monkeypatch), xlabels.read_label_file, []
    add_entry(w.proj)

    def rerun_event():
        n.append(add_event({"kind": "t_rerun", "utc": RR, "generation": 1, "previous": 0, "trigger": "crs",
                            "fix": "deviations:31"}))

    def during(path, *, gate):
        rerun_event()
        return real(path, gate=gate)
    with monkeypatch.context() as mp:
        if order == "t_rerun_first":  # recorded while the label file is read
            mp.setattr(xlabels, "read_label_file", during)
        assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    if order == "record_first":
        rerun_event()
    assert make_stop("public", kind)["deviations_last_entry"] == 31
    argv = w.argv + opts("deviations:31", f"t_rerun:{n[0]}")
    seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1, t_rerun=False)
    new_gate(w.proj, "2")
    calls, before = label_spy(monkeypatch), log_bytes("public")
    capsys.readouterr()
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "entry 31 does not postdate the public labels record it answers (last entry 31)" in err, err
    assert calls == [] and log_bytes("public") == before
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].pop("deviations_last_entry"))
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "labels record holds no deviations_last_entry" in capsys.readouterr().err
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["labels"]["public"].__setitem__(
        "deviations_last_entry", 31))
    fix = add_entry(w.proj, 32)
    idx = seal(w.proj, w.t, k=2, rerun_utc="2026-01-05T00:00:00Z", v_utc="2026-01-05T01:00:00Z",
               r_utc="2026-01-05T01:05:00Z", fix=fix)
    assert run(w.argv + opts(fix, f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


def test_one_fix_entry_answers_one_stop(tmp_path, monkeypatch, capsys):
    """A re-run that stops again needs an entry of its own: the one named before does not postdate its record."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    make_stop("public", "item13")
    new_gate(w.proj, "2")
    fix = add_entry(w.proj)
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_OK
    second = make_stop("public", "item13", utc="2026-01-03T01:00:00Z")
    new_gate(w.proj, "3")
    capsys.readouterr()
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_REFUSED
    assert "does not postdate the public labels record it answers" in capsys.readouterr().err
    assert labels_record("public") == second
    assert run(w.argv + opts(add_entry(w.proj, 32)), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


def test_the_gate_of_the_first_record_is_used_up_under_the_same_seal_too(tmp_path, monkeypatch, capsys):
    """DEC22 item 5: a gate unlike the first labels record's. Two label-tool fixes under one seal: the reads of that
    seal do not count as used up, so only the nested "previous" records keep the first gate from coming back."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    make_stop("public", "item13")
    new_gate(w.proj, "2")
    assert run(w.argv + opts(add_entry(w.proj)), w.proj) == x_g0x.EXIT_OK
    second = make_stop("public", "item13", utc="2026-01-03T01:00:00Z")
    (w.proj / "logs" / "x_synthetic_tests.xml").write_bytes(GATE_XML)  # the gate of the first record
    assert second["previous"]["gate_report_sha256"] == gate_sha(w.proj) != second["gate_report_sha256"]
    fix = add_entry(w.proj, 32)
    calls, before = label_spy(monkeypatch), log_bytes("public")
    capsys.readouterr()
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_REFUSED
    assert "gate report" in capsys.readouterr().err and calls == [] and log_bytes("public") == before
    new_gate(w.proj, "3")
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


def test_an_entry_written_while_the_labels_run_goes_on_is_no_fix_of_its_stop(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.16: an entry written before the stop is no fix of it. The record keeps the last entry
    at its own writing, not at the checks of the run, which may be many minutes earlier."""
    w = public_world(tmp_path, monkeypatch)
    real, early = xg0x.item11_label_summary, []

    def during(df):
        early.append(add_entry(w.proj, 31, "Written while the items were computed"))
        return real(df)

    monkeypatch.setattr(xg0x, "item11_label_summary", during)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    monkeypatch.setattr(xg0x, "item11_label_summary", real)
    assert make_stop("public", "item13")["deviations_last_entry"] == 31
    assert label_reads()[0]["deviations_last_entry"] == 30  # the read keeps the number of the checks
    new_gate(w.proj, "2")
    capsys.readouterr()
    assert run(w.argv + opts(early[0]), w.proj) == x_g0x.EXIT_REFUSED
    assert "does not postdate the public labels record it answers (last entry 31)" in capsys.readouterr().err
    assert run(w.argv + opts(add_entry(w.proj, 32)), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


def test_the_last_entry_of_the_record_never_falls_below_that_of_the_checks(tmp_path, monkeypatch):
    """DEVIATIONS.md is append-only; should it be gone when the record is written, the number of the checks stays."""
    w = public_world(tmp_path, monkeypatch)
    real = xg0x.item11_label_summary

    def during(df):
        os.replace(w.proj / "DEVIATIONS.md", w.proj / "moved.md")
        return real(df)

    monkeypatch.setattr(xg0x, "item11_label_summary", during)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    assert labels_record("public")["deviations_last_entry"] == 30


def test_a_public_run_needs_the_numbered_entries_of_deviations_md(tmp_path, monkeypatch, capsys):
    """Without a numbered entry no later fix could be dated, so the run is refused before the label file is read."""
    w = public_world(tmp_path, monkeypatch)
    calls, before = label_spy(monkeypatch), log_bytes("public")
    for text in ("# Deviations\n", None):
        dev = w.proj / "DEVIATIONS.md"
        if text is None:
            os.replace(dev, w.proj / "moved.md")
        else:
            dev.write_text(text, encoding="utf-8")
        assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "DEVIATIONS.md" in err and "no numbered entry" in err and calls == [], err
        assert log_bytes("public") == before


def test_a_first_entry_may_answer_a_seal_of_an_empty_list(tmp_path, monkeypatch, capsys):
    """A seal whose deviations_last_entry is 0 is dated (0 is a number, not a missing field)."""
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    (w.proj / "DEVIATIONS.md").write_text("**1. The first entry**\n", encoding="utf-8")

    def fn(sec):
        sec["events"][w.idx["read_only"]]["deviations_last_entry"] = 0
        sec["events"][idx["t_rerun"]]["fix"] = "deviations:1"

    x_g0x.update_log(x_g0x.default_log("public"), fn, section="phase2")
    capsys.readouterr()
    assert run(w.argv + opts("deviations:1", f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_OK, (
        capsys.readouterr().err)


@pytest.mark.parametrize("fix", ["entry 31 secret", "deviations:", "deviations:-1", "stale_reason:x", ""])
def test_a_fix_reference_out_of_form_is_refused_first_and_never_shown(tmp_path, monkeypatch, capsys, fix):
    """The form of --rerun-after-fix is checked with that of --trigger, before the label file is looked at (here it
    is missing), and the value is not repeated."""
    w = public_world(tmp_path, monkeypatch)
    os.replace(w.csv, w.root / "moved.csv")
    before = log_bytes("public")
    capsys.readouterr()
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "a fix reference is" in err and "nothing is parsed or written" in err and "secret" not in err, err
    assert "is missing" not in err and log_bytes("public") == before


def test_the_rerun_options_without_a_public_labels_record_are_refused(tmp_path, monkeypatch, capsys):
    """The re-run path replaces a record: with none there (and no earlier read of the label file) both options are
    refused, for every trigger, and nothing is read or written."""
    w = public_world(tmp_path, monkeypatch)
    fix = add_entry(w.proj)
    calls, before = label_spy(monkeypatch), log_bytes("public")
    for trigger in ("item13", "label_join", "t_rerun:0"):
        capsys.readouterr()
        assert run(w.argv + opts(fix, trigger), w.proj) == x_g0x.EXIT_REFUSED
        assert "there is none" in capsys.readouterr().err
    assert calls == [] and log_bytes("public") == before


def test_a_t_rerun_recorded_while_the_labels_run_goes_on_is_answered_by_its_own_trigger(tmp_path, monkeypatch, capsys):
    """DEC22 item 5: what a labels record answers is decided by its seal, by the order of the log and not by the
    clock. A t_rerun record written while the label file is read is later than the seal of that record, although
    the record is written after it: the run says so, and the labels run again with --trigger t_rerun:<N>."""
    w = public_world(tmp_path, monkeypatch)
    real, got = xlabels.read_label_file, []

    def during(path, *, gate):
        df = real(path, gate=gate)
        if not got:
            got.append(add_event({"kind": "t_rerun", "utc": RR, "generation": 1, "previous": 0, "trigger": "gate_v",
                                  "fix": add_entry(w.proj)}))
        return df

    monkeypatch.setattr(xlabels, "read_label_file", during)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    out = capsys.readouterr().out
    first = labels_record("public")
    assert first["t_read_only_index"] == w.idx["read_only"] < got[0] and first["checked_utc"] > RR
    assert f"phase2 event {got[0]} (t_rerun) came after the T seal of this labels record" in out, out
    idx = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1, t_rerun=False)
    g2 = new_gate(w.proj, "2")
    assert run(w.argv + opts(), w.proj) == x_g0x.EXIT_REFUSED
    assert run(w.argv + opts(trigger=f"t_rerun:{got[0]}"), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["previous"] == first and rec["gate_report_sha256"] == g2 and rec["t_generation"] == 1
    assert rec["t_read_only_index"] == idx["read_only"]
    assert "came after the T seal" not in capsys.readouterr().out


# ------------------------------------------------------------------ every read of the public label file is in the log


def _end_once(monkeypatch, exc, owner=xg0x, name="item11_label_summary") -> list:
    """``exc`` raised by the first call of owner.name (by default after the parse, while the items are computed)."""
    real, hits = getattr(owner, name), []

    def call(*a, **k):
        if not hits:
            hits.append(1)
            raise exc
        return real(*a, **k)

    monkeypatch.setattr(owner, name, call)
    return hits


ENDS = {"internal_error": (RuntimeError("row 17 holds secret 3.5"), "internal_error", "RuntimeError"),
        "interrupted": (KeyboardInterrupt(), "interrupted", "KeyboardInterrupt"),
        "refused": (xroot.DataAccessRefused("a path outside the root"), "refused", "DataAccessRefused")}


def _run_to_code(argv, project) -> int:
    """``run``; a KeyboardInterrupt that leaves main is a failure of the test, not the end of pytest."""
    try:
        return run(argv, project)
    except KeyboardInterrupt:  # pragma: no cover
        pytest.fail("the KeyboardInterrupt left x_g0x.main")


@pytest.mark.parametrize("case", sorted(ENDS))
def test_a_run_that_ends_after_the_parse_leaves_its_read_in_the_log(tmp_path, monkeypatch, capsys, case):
    """DEC22 items 5 and 12: a public labels run that read the label file and wrote no labels record (an error, a
    Ctrl-C, a refusal) is not invisible: the read is in the log before the parse starts, and a note says how the
    run ended (the error class only: its message may repeat a label value). The same seal still holds, so the plain
    run may be made again, also under the same gate; its record names the earlier read."""
    w = public_world(tmp_path, monkeypatch)
    exc, reason, error_type = ENDS[case]
    _end_once(monkeypatch, exc)
    real, seen = xlabels.read_label_file, []

    def parse(path, *, gate):
        seen.append([e["kind"] for e in label_reads()])
        return real(path, gate=gate)

    monkeypatch.setattr(xlabels, "read_label_file", parse)
    phase2 = _canon(phase2_section())
    code = _run_to_code(w.argv, w.proj)
    assert code == (x_g0x.EXIT_REFUSED if case == "refused" else x_g0x.EXIT_INTERNAL)
    cap = capsys.readouterr()
    assert "secret" not in cap.out + cap.err
    if case == "internal_error":
        assert "internal error (RuntimeError at " in cap.err and ":_read_and_record" in cap.err
    if case == "interrupted":
        assert "interrupted" in cap.out and "label read 0" in cap.out and "no labels record" in cap.out, cap
    assert seen == [["label_read"]] and labels_record("public") is None and _canon(phase2_section()) == phase2
    read, end = label_reads()
    assert read["kind"] == "label_read" and read["t_read_only_index"] == w.idx["read_only"]
    assert read["label_file_sha256"] == sha256_of(w.csv) and read["gate_report_sha256"] == gate_sha(w.proj)
    assert {k: v for k, v in end.items() if k != "utc"} == {
        "kind": "label_read_ended", "read_index": 0, "reason": reason, "error_type": error_type}
    assert UTC_RE.match(end["utc"]) and "secret" not in log_bytes("public").decode()
    assert run(w.argv + opts(add_entry(w.proj)), w.proj) == x_g0x.EXIT_REFUSED  # no record to re-run
    assert "there is none" in capsys.readouterr().err
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert (rec["label_read_index"], rec["earlier_label_reads"]) == (2, [0]) and "previous" not in rec
    out = capsys.readouterr().out
    assert "1 earlier read(s) of the public label file without a labels record (label read 0)" in out, out
    assert [e["kind"] for e in label_reads()] == ["label_read", "label_read_ended", "label_read"]


@pytest.mark.parametrize("killed", [True, False], ids=["killed", "ended"])
def test_a_read_without_a_record_counts_as_a_labels_record_for_a_t_rerun(tmp_path, monkeypatch, capsys, killed):
    """DEC22 item 5: the label file was read, then the T caches were made again: what was seen of the labels cannot
    be unseen, so the next run is a re-run that names the t_rerun record, under a new gate, exactly as after a
    labels record. Also when the first run was killed and could not write how it ended."""
    w = public_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    if killed:
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["label_reads"]["public"].pop())
    fix = add_entry(w.proj)
    idx = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1)
    calls, before = label_spy(monkeypatch), log_bytes("public")
    trigger = f"t_rerun:{idx['t_rerun']}"
    for argv, text in ((w.argv, "was read before under another T seal"), (w.argv + opts(fix), "there is none"),
                       (w.argv + opts(fix, trigger), "gate report"),
                       (w.argv + opts(fix, f"t_rerun:{idx['verification']}"), "is not a t_rerun record")):
        capsys.readouterr()
        assert run(argv, w.proj) == x_g0x.EXIT_REFUSED, argv
        err = capsys.readouterr().err
        assert text in err and "nothing is parsed or written" in err, err
    assert calls == [] and log_bytes("public") == before
    g2 = new_gate(w.proj, "2")
    assert run(w.argv + opts(fix, trigger), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["rerun"] == {"trigger": trigger, "fix": fix, "utc": rec["rerun"]["utc"]} and "previous" not in rec
    assert rec["gate_report_sha256"] == g2 and rec["earlier_label_reads"] == [0] and calls == ["public.csv"]
    assert label_reads()[rec["label_read_index"]]["rerun"] == {"trigger": trigger, "fix": fix}


def test_a_rerun_that_ended_without_a_record_may_be_made_again(tmp_path, monkeypatch, capsys):
    """The re-run of a stopped record that ended after its parse: the same command again, under the same gate (the
    code has not changed), while the seal is the same; after a T re-run only as t_rerun:<N> dated by the read."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    first = make_stop("public", "item13")
    g2, fix = new_gate(w.proj, "2"), add_entry(w.proj)
    _end_once(monkeypatch, KeyboardInterrupt())
    assert _run_to_code(w.argv + opts(fix), w.proj) == x_g0x.EXIT_INTERNAL and labels_record("public") == first
    assert run(w.argv + opts(fix), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["previous"] == first and rec["gate_report_sha256"] == g2
    assert (rec["label_read_index"], rec["earlier_label_reads"]) == (3, [1])  # read 0 made the replaced record


def test_a_read_under_a_seal_between_two_records_dates_the_next_rerun(tmp_path, monkeypatch, capsys):
    """Record under seal 0, a re-run under seal 1 that read the labels and died, then a T re-run to generation 2:
    the t_rerun of generation 1 and the gate of the dead run are used up; the next run names the t_rerun of 2."""
    w, first, idx, g2 = _t_rerun_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv + opts(trigger=f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_INTERNAL
    fix = add_entry(w.proj, 32)
    idx2 = seal(w.proj, w.t, k=2, rerun_utc="2026-01-05T00:00:00Z", v_utc="2026-01-05T01:00:00Z",
                r_utc="2026-01-05T01:05:00Z", fix=fix)
    argv = w.argv + opts(fix, f"t_rerun:{idx2['t_rerun']}")
    capsys.readouterr()
    assert run(w.argv + opts(fix, f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "is not later than the label read of" in err, err
    assert run(argv, w.proj) == x_g0x.EXIT_REFUSED and "gate report" in capsys.readouterr().err  # the dead run's gate
    new_gate(w.proj, "3")
    assert run(argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["previous"] == first and rec["t_generation"] == 2 and rec["earlier_label_reads"] == [1]


def test_the_fix_of_a_rerun_is_dated_by_the_latest_read_not_by_the_older_record(tmp_path, monkeypatch, capsys):
    """DEC22 item 12: the fix postdates the sealed generation it replaces. With a record under seal 0 and a dead re-run
    under seal 1, that is generation 1: a stale_reason record dated between the two seals, and an entry that seal 1
    had counted already, answered generation 0 and answer nothing now."""
    w = public_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    set_checked_utc("public", OLD)
    stale = f"stale_reason:{add_event({'kind': 'stale_reason', 'utc': STALE, 'reason': 'a fix of the T cache code'})}"
    entry = add_entry(w.proj)
    idx = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1, fix=stale)
    new_gate(w.proj, "2")
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv + opts(stale, f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_INTERNAL  # read, no record
    idx2 = seal(w.proj, w.t, k=2, rerun_utc="2026-01-05T00:00:00Z", v_utc="2026-01-05T01:00:00Z",
                r_utc="2026-01-05T01:05:00Z")
    new_gate(w.proj, "3")
    calls, trigger = label_spy(monkeypatch), f"t_rerun:{idx2['t_rerun']}"

    def name_the_fix(fix):  # the t_rerun record of generation 2 cites the same fix, so only its date is wrong
        x_g0x.update_log(x_g0x.default_log("public"),
                         lambda sec: sec["events"][idx2["t_rerun"]].__setitem__("fix", fix), section="phase2")

    for fix in (stale, entry):
        name_the_fix(fix)
        capsys.readouterr()
        assert run(w.argv + opts(fix, trigger), w.proj) == x_g0x.EXIT_REFUSED, fix
        assert "does not postdate the sealed generation" in capsys.readouterr().err
    assert calls == []
    late = add_entry(w.proj, 32)
    name_the_fix(late)
    assert run(w.argv + opts(late, trigger), w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err


def test_a_ctrl_c_after_the_labels_record_is_written_says_so(tmp_path, monkeypatch, capsys):
    w = public_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, KeyboardInterrupt(), x_g0x, "write_summary")
    assert _run_to_code(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    assert "the labels record had been written" in capsys.readouterr().out
    assert labels_record("public")["label_read_index"] == 0 and [e["kind"] for e in label_reads()] == ["label_read"]


def _fail_from_the_read_on(monkeypatch, exc) -> list:
    """x_g0x.update_log raises ``exc`` from its call after the label_read record on (a log that cannot be written any
    more, or a second Ctrl-C), from the moment _log_read_ended is reached."""
    real, hits = x_g0x._log_read_ended, []

    def ended(*a, **k):
        def broken(*_a, **_k):
            hits.append(1)
            raise exc

        with monkeypatch.context() as m:
            m.setattr(x_g0x, "update_log", broken)
            return real(*a, **k)

    monkeypatch.setattr(x_g0x, "_log_read_ended", ended)
    return hits


def test_a_ctrl_c_after_a_stopping_labels_record_names_the_stop_and_exits_4(tmp_path, monkeypatch, capsys):
    """As xp2run.guarded_main does: a Ctrl-C never replaces a stop that is in the log already."""
    w = public_world(tmp_path, monkeypatch)
    monkeypatch.setattr(xg0x, "item13_coordinates", lambda residuals: _stop_result("item13"))
    _end_once(monkeypatch, KeyboardInterrupt(), x_g0x, "write_summary")
    assert _run_to_code(w.argv, w.proj) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "the labels record had been written" in out and "STOP: " in out and "item 13" in out, out
    assert "ask the author" in out and [e["kind"] for e in label_reads()] == ["label_read"]
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP  # A3 holds the next run


@pytest.mark.parametrize("written", [True, False], ids=["written", "not_written"])
def test_a_second_ctrl_c_never_says_that_there_is_no_labels_record(tmp_path, monkeypatch, capsys, written):
    """When the log could not be looked at, the summary says that, not that no record exists (it may hold a stop)."""
    w = public_world(tmp_path, monkeypatch)
    monkeypatch.setattr(xg0x, "item13_coordinates", lambda residuals: _stop_result("item13"))
    if written:
        _end_once(monkeypatch, KeyboardInterrupt(), x_g0x, "write_summary")
    else:
        _end_once(monkeypatch, KeyboardInterrupt())
    hits = _fail_from_the_read_on(monkeypatch, KeyboardInterrupt())
    assert _run_to_code(w.argv, w.proj) == x_g0x.EXIT_INTERNAL and hits == [1]
    out = capsys.readouterr().out
    assert "could not be checked: read the G0-X log" in out and "no labels record" not in out, out
    assert (labels_record("public") is not None) == written


@pytest.mark.parametrize("exc", [x_g0x.Refused("the lock file cannot be opened"), KeyboardInterrupt()],
                         ids=["refused", "second_ctrl_c"])
def test_a_log_that_cannot_say_how_the_run_ended_changes_nothing_about_the_end(tmp_path, monkeypatch, capsys, exc):
    """The label_read_ended record is a note: the error that ended the run is reported as it is, with its exit code."""
    w = public_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, RuntimeError("boom"))
    hits = _fail_from_the_read_on(monkeypatch, exc)
    assert _run_to_code(w.argv, w.proj) == x_g0x.EXIT_INTERNAL and hits == [1]
    err = capsys.readouterr().err
    assert err.startswith("x_g0x: internal error (RuntimeError at ") and "boom" not in err
    assert [e["kind"] for e in label_reads()] == ["label_read"] and labels_record("public") is None


@pytest.mark.parametrize("kind, ends", [("t_rerun", True), ("stale_reason", True), ("supersede", True),
                                        ("t_verification", True), ("t_read_only", True), ("p2_env", False)])
def test_every_event_that_ends_the_seal_while_the_run_goes_on_is_named(tmp_path, monkeypatch, capsys, kind, ends):
    """INTERFACES.md section 20.8: the record stays, bound to its seal, and the summary names the event and the way
    on; another event is no such end."""
    w = public_world(tmp_path, monkeypatch)
    real, got = xlabels.read_label_file, []

    def during(path, *, gate):
        got.append(add_event({"kind": kind, "utc": RR, "generation": 1}))
        return real(path, gate=gate)

    monkeypatch.setattr(xlabels, "read_label_file", during)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    note = f"phase2 event {got[0]} ({kind}) came after the T seal of this labels record"
    out = capsys.readouterr().out
    assert (note in out) == ends and ("--trigger t_rerun:<N>" in out) == ends, out
    assert labels_record("public")["t_read_only_index"] == w.idx["read_only"] < got[0]


def test_an_open_guard_refuses_a_run_whose_only_trace_is_a_read(tmp_path, monkeypatch, capsys):
    """B6 is lifted for the re-run of a labels record only: a read that left no record opens no guard."""
    w = public_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    idx, fix = seal(w.proj, w.t, k=1, v_utc=V1, r_utc=R1), add_entry(w.proj)
    new_gate(w.proj, "2")
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.__setitem__("guard_open", {GATE: {}}),
                     section="phase2")
    capsys.readouterr()
    assert run(w.argv + opts(fix, f"t_rerun:{idx['t_rerun']}"), w.proj) == x_g0x.EXIT_REFUSED
    assert "guard_open" in capsys.readouterr().err


BAD_READS = {"not_an_object": [], "list_not_a_list": {"public": {}}, "entry_not_an_object": {"public": ["x"]},
             "unknown_kind": {"public": [{"kind": "other"}]},
             "no_seal": {"public": [{"kind": "label_read", "utc": OLD, "gate_report_sha256": GATE}]}}


@pytest.mark.parametrize("case", sorted(BAD_READS))
def test_label_reads_out_of_form_are_a_refusal_never_no_read(tmp_path, monkeypatch, capsys, case):
    w = public_world(tmp_path, monkeypatch)
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.__setitem__("label_reads", BAD_READS[case]))
    calls, before = label_spy(monkeypatch), log_bytes("public")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "label_reads" in capsys.readouterr().err and calls == [] and log_bytes("public") == before
    with pytest.raises(x_g0x.Refused, match="label_reads"):
        x_g0x.public_labels_read(x_g0x.read_log(x_g0x.default_log("public")))


@pytest.mark.parametrize("drop", ["utc", "t_read_only_index", "t_read_only_utc", "gate_report_sha256"])
def test_a_label_read_without_one_of_its_fields_is_a_refusal(tmp_path, monkeypatch, capsys, drop):
    """Each field dates a later run or keeps a gate from being used again, so a read that lost one is out of form."""
    w = public_world(tmp_path, monkeypatch)
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["label_reads"]["public"][0].pop(drop))
    calls, before = label_spy(monkeypatch), log_bytes("public")
    capsys.readouterr()
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "label_reads" in capsys.readouterr().err and calls == [] and log_bytes("public") == before


def test_public_labels_read_is_true_from_the_first_read_on(tmp_path, monkeypatch):
    """The one question of phase 2 about the public labels (cache writes, the guard, the data state: R4b): has their
    file been read? A labels record or a read without a record says yes; a validation record says nothing."""
    assert x_g0x.public_labels_read({}) is False
    assert x_g0x.public_labels_read({"g0x": {"labels": {"validation": {"results": []}}}}) is False
    assert x_g0x.public_labels_read({"g0x": {"labels": {"public": {"results": []}}}}) is True
    assert x_g0x.public_labels_read({"g0x": {"labels": {"public": None}}}) is False
    with pytest.raises(x_g0x.Refused):
        x_g0x.public_labels_read({"g0x": {"labels": []}})
    w = public_world(tmp_path, monkeypatch)
    assert x_g0x.public_labels_read(x_g0x.read_log(x_g0x.default_log("public"))) is False
    _end_once(monkeypatch, RuntimeError("boom"))
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    assert x_g0x.public_labels_read(x_g0x.read_log(x_g0x.default_log("public"))) is True


def test_a_validation_run_leaves_no_label_read(tmp_path, monkeypatch):
    """The validation labels are not write-once: their log keeps its form."""
    w = validation_world(tmp_path, monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    assert "label_reads" not in x_g0x.read_log(x_g0x.default_log("validation"))["g0x"]


# ------------------------------------------------------------------ the rest of the refusals


def test_the_gate_report_sha256_of_a_real_gate_is_that_of_its_record(tmp_path):
    """A real read gate names the report it was opened with; a synthetic one hashes the report under P. Neither
    without a report: a refusal, never an empty field."""
    asked = []

    def project():
        asked.append(1)
        return tmp_path

    real = SimpleNamespace(real=True, record={"kind": "real", "junit_sha256": GATE})
    assert x_g0x._gate_report_sha(real, project) == GATE and asked == []
    for gate in (SimpleNamespace(real=True, record={"kind": "real"}), SimpleNamespace(real=False, record={})):
        with pytest.raises(x_g0x.Refused, match="no gate report SHA-256"):
            x_g0x._gate_report_sha(gate, project)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "x_synthetic_tests.xml").write_bytes(GATE_XML)
    assert x_g0x._gate_report_sha(SimpleNamespace(real=False, record={}), project) == gate_sha(tmp_path)


@pytest.mark.parametrize("where, value, text", [
    ("phase2", [], "the phase2 section of the G0-X log is not a JSON object"),
    ("g0x", [], "g0x section"), ("labels", [], "the labels section of the G0-X log is not a JSON object")],
    ids=["phase2", "g0x", "labels"])
def test_a_section_out_of_form_is_a_refusal_of_the_public_labels(tmp_path, monkeypatch, capsys, where, value, text):
    w = public_world(tmp_path, monkeypatch)
    log = x_g0x.default_log("public")
    data = json.loads(log.read_text(encoding="utf-8"))
    if where == "labels":
        data["g0x"]["labels"] = value
    else:
        data[where] = value
    log.write_text(json.dumps(data), encoding="utf-8")
    calls, before = label_spy(monkeypatch), log_bytes("public")
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert text in capsys.readouterr().err and calls == [] and log_bytes("public") == before


def test_an_item9_record_without_a_sha256_binds_nothing(tmp_path, monkeypatch, capsys):
    w = public_world(tmp_path, monkeypatch)
    x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec["files"]["label/public"][-1]["details"].pop("sha256"))
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_REFUSED
    assert "names no file and SHA-256" in capsys.readouterr().err and calls == []


@pytest.mark.parametrize("exc", [xrun.RunRefused("a"), xrun.ProjectPathRefused("b"),
                                 x_cachelist.RealProjectRefused("c"),
                                 x_holds.HoldLogError("d"), x_holds.RealLogRefused("e")],
                         ids=lambda e: type(e).__name__)
def test_main_maps_every_refusal_class_to_exit_2(monkeypatch, capsys, exc):
    def refuse(argv, project):
        raise exc

    monkeypatch.setattr(x_g0x, "_main", refuse)
    assert x_g0x.main([]) == x_g0x.EXIT_REFUSED
    assert capsys.readouterr().err == f"x_g0x: refused: {exc}\n"


# ------------------------------------------------------------------ A1, A2: the phase-2 stops come first


def test_a1_an_open_phase2_hold_stops_the_public_labels_before_any_refusal(tmp_path, monkeypatch, capsys):
    """A1: an open driver hold of the phase2 section (a stop event no later release names) exits 4 naming it,
    before any refusal (here the label file has no item 9 record); once released the run goes on."""
    w = public_world(tmp_path, monkeypatch, bind=False)
    i = add_event({"kind": "stop", "utc": "2026-01-02T01:00:00Z", "step": "pass_t", "reason": "t_walk"})
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "open phase-2 hold" in out and f"phase2 event {i}" in out and calls == [], out
    add_event({"kind": "release", "utc": "2026-01-02T02:00:00Z", "stop_index": i})
    put_item9("public", "label", w.csv)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK and calls == ["public.csv"]


def test_a2_a_pending_t_restream_is_reported_as_held(tmp_path, monkeypatch, capsys):
    """A2 (QA11 (b), DEC22 item 8): a T scene streamed again for reason cache and not yet released by a passing
    t_raster_check entry holds the public labels (exit 4, the text of x_download.restream_pending_text), before
    any refusal; the label file is not read. After the raster check the run goes on."""
    w = public_world(tmp_path, monkeypatch, bind=False)
    s = w.t[0]
    _accept_again(w, s)
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert x_download.restream_pending_text([s], "the public label file") in out and calls == [], out
    add_event({"kind": x_download.RASTER_CHECK_KIND, "utc": "2026-01-05T01:00:00Z", "all_ok": True,
               "scenes": [{"scene": s, "ok": True, "utc": "2026-01-05T01:00:00Z"}]})
    put_item9("public", "label", w.csv)
    assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert calls == ["public.csv"]


def test_a2_a_pending_restream_of_a_replaced_scene_holds_the_labels_too(tmp_path, monkeypatch, capsys):
    """A2 asks for every received public scene, not only for those of T: a scene that G0-X replaced and that was
    streamed again for reason cache has a raster nobody has checked yet (fail closed)."""
    w = public_world(tmp_path, monkeypatch, t_size=1)
    s = w.order[1]
    assert w.t == w.order[:1]
    with open(w.root / x_download.G0X_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"scene": s, "split": "public", "passed": False, "failed_items": [3], "stop": False,
                            "checked_utc": "2026-01-03T00:00:00Z"}) + "\n")
    _accept_again(w, s)
    calls = label_spy(monkeypatch)
    capsys.readouterr()
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    assert x_download.restream_pending_text([s], "the public label file") in capsys.readouterr().out and calls == []


# ------------------------------------------------------------------ no second look at an accepted T scene (R3, S1)


def _scenes_argv(w, *ids, split="public") -> list:
    return ["scenes", "--split", split, "--root", str(w.root), "--trash-dir", str(w.root.parent / "trash"),
            "--scenes", *ids]


@pytest.mark.parametrize("what", ["sealed", "read", "labels"])
def test_an_accepted_public_scene_is_not_checked_again_after_the_seal_or_the_labels(tmp_path, monkeypatch, capsys,
                                                                                     what):
    """A re-check with --scenes writes a new G0-X line that decides whether the scene is in T. Once T is sealed or its
    label file has been read, T is fixed: the re-check of an accepted scene that holds no stop is refused (exit 2),
    nothing checked or written; the raster of a scene is checked with x_phase2.py check --rasters."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    seen = check_spy(monkeypatch)
    assert x_g0x.main(_scenes_argv(w, w.t[0])) == x_g0x.EXIT_OK and seen == [w.t[0]]  # before the seal: allowed
    seal(w.proj, w.t)
    if what == "read":
        _end_once(monkeypatch, RuntimeError("boom"))
        assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    elif what == "labels":
        assert run(w.argv, w.proj) == x_g0x.EXIT_OK
    if what != "sealed":  # the label file was read: also without a t_read_only record
        x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.pop("events"), section="phase2")
    capsys.readouterr()
    lines, before = (w.root / xg0x.G0X_LOG_NAME).read_bytes(), log_bytes("public")
    assert x_g0x.main(_scenes_argv(w, *w.t)) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "check --rasters" in err and all(s in err for s in w.t) and "nothing is checked or written" in err, err
    assert seen == [w.t[0]] and log_bytes("public") == before
    assert (w.root / xg0x.G0X_LOG_NAME).read_bytes() == lines


@pytest.mark.parametrize("found", ["accepted", "undecided", "folder_gone"])
@pytest.mark.parametrize("what", ["sealed", "read"])
def test_a_public_scene_is_not_recorded_again_when_t_was_fixed_during_its_check(tmp_path, monkeypatch, capsys, what,
                                                                                 found):
    """Two terminals: seal-t, or the label read after it, ends while the scene is decoded. Its new record could hold
    an undecided item under the seal, and nothing could repair that any more: the question is asked again under the log
    lock, and neither a record nor a line is written."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    real, held = x_g0x.check_scene, []

    def check(*a, **k):
        chk = real(*a, **k)
        seal(w.proj, w.t)
        if what == "read":
            _end_once(monkeypatch, RuntimeError("boom"))
            assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
            x_g0x.update_log(x_g0x.default_log("public"), lambda sec: sec.pop("events"), section="phase2")
        held.append(log_bytes("public"))
        if found == "folder_gone":
            raise x_g0x.SceneFolderMissing("moved away")
        return chk if found == "accepted" else x_g0x.SceneCheck(chk.scene, [r for r in chk.results if r.item > 5])

    monkeypatch.setattr(x_g0x, "check_scene", check)
    lines = (w.root / xg0x.G0X_LOG_NAME).read_bytes()
    capsys.readouterr()
    assert x_g0x.main(_scenes_argv(w, *w.t)) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"{w.t[0]}: no public scene is checked again" in err and "this check is not recorded" in err, err
    assert held == [log_bytes("public")] and (w.root / xg0x.G0X_LOG_NAME).read_bytes() == lines


def test_a_scene_streamed_again_during_the_run_keeps_its_item8_record(tmp_path, monkeypatch, capsys):
    """The re-stream of the second scene is accepted while the first one is decoded: its record stays, since
    check --rasters has to reproduce its counts (DEC22 item 8); the first scene keeps its new record and line."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    a, b = w.t
    real = x_g0x.check_scene

    def check(root, split, sid, **k):
        if sid == a:
            _accept_again(w, b)
        return real(root, split, sid, **k)

    def mark(sec):
        for rec in sec["scenes"].values():
            rec["earlier"] = True

    monkeypatch.setattr(x_g0x, "check_scene", check)
    x_g0x.update_log(x_g0x.default_log("public"), mark)
    lines = (w.root / xg0x.G0X_LOG_NAME).read_text().splitlines()
    capsys.readouterr()
    assert x_g0x.main(_scenes_argv(w, a, b)) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"T scene(s) {b} were streamed again for reason cache" in err, err
    assert "this check is not recorded; those of the scenes before it in this run are" in err, err
    scenes = x_g0x.read_log(x_g0x.default_log("public"))["g0x"]["scenes"]
    assert "earlier" not in scenes[a] and scenes[b]["earlier"] is True
    new = (w.root / xg0x.G0X_LOG_NAME).read_text().splitlines()[len(lines):]
    assert [json.loads(line)["scene"] for line in new] == [a]


def test_the_second_question_of_a_recheck_is_asked_under_the_log_lock(tmp_path, monkeypatch):
    w = public_world(tmp_path, monkeypatch, sealed=False)
    asked, real = [], x_g0x._refuse_public_recheck

    def ask(scenes, *a):
        with open(x_g0x.lock_path(x_g0x.default_log("public")), "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                asked.append((list(scenes), "free"))
            except BlockingIOError:
                asked.append((list(scenes), "held"))
        return real(scenes, *a)

    monkeypatch.setattr(x_g0x, "_refuse_public_recheck", ask)
    assert x_g0x.main(_scenes_argv(w, *w.t)) == x_g0x.EXIT_OK
    assert asked == [(w.t, "free")] + [([s], "held") for s in w.t]


@pytest.mark.parametrize("what", ["sealed", "labels"])
def test_a_replaced_public_scene_is_not_checked_again_once_t_is_fixed(tmp_path, monkeypatch, capsys, what):
    """A scene that G0-X replaced, its folder back in the data root: a passing re-check would put it into T and push
    another scene out, after T was sealed or its labels were read, and nothing could undo it."""
    w = public_world(tmp_path, monkeypatch, ids=("p1", "p2", "p3"), bind=False, sealed=False)
    gone, t = w.order[0], w.order[1:]
    with open(w.root / x_download.G0X_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"scene": gone, "split": "public", "passed": False, "failed_items": [3], "stop": False,
                            "checked_utc": "2026-01-01T00:00:00Z"}) + "\n")
    xs.write_label_csv(w.csv, *[xs.label_rows(w.scenes[s], [150], [250]) for s in t])
    put_item9("public", "label", w.csv)
    seal(w.proj, t)
    if what == "labels":
        assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
    seen = check_spy(monkeypatch)
    capsys.readouterr()
    lines, before = (w.root / xg0x.G0X_LOG_NAME).read_bytes(), log_bytes("public")
    assert x_g0x.main(_scenes_argv(w, gone)) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert gone in err and "T is fixed" in err and "nothing is checked or written" in err, err
    assert seen == [] and log_bytes("public") == before and (w.root / xg0x.G0X_LOG_NAME).read_bytes() == lines
    if what == "sealed":  # T is still the sealed one
        assert run(w.argv, w.proj) == x_g0x.EXIT_OK, capsys.readouterr().err
        assert labels_record("public")["accepted"] == t


def test_a_pending_t_restream_is_not_checked_again_with_scenes(tmp_path, monkeypatch, capsys):
    """DEC22 item 8: a T scene streamed again for reason cache is released when check --rasters reproduces its item 8
    counts. A --scenes re-check before the seal would put the counts of the new raster in their place, and the raster
    check would compare the raster with itself."""
    w = public_world(tmp_path, monkeypatch, sealed=False)
    s, other = w.t
    _accept_again(w, s)
    seen = check_spy(monkeypatch)
    capsys.readouterr()
    lines, before = (w.root / xg0x.G0X_LOG_NAME).read_bytes(), log_bytes("public")
    for ids in ((s,), (s, other)):
        assert x_g0x.main(_scenes_argv(w, *ids)) == x_g0x.EXIT_REFUSED
        err = capsys.readouterr().err
        assert f"T scene(s) {s} were streamed again for reason cache" in err and "check --rasters" in err, err
        assert "nothing is checked or written" in err
    assert seen == [] and log_bytes("public") == before and (w.root / xg0x.G0X_LOG_NAME).read_bytes() == lines
    assert x_g0x.main(_scenes_argv(w, other)) == x_g0x.EXIT_OK and seen == [other]  # another scene: as before
    add_event({"kind": x_download.RASTER_CHECK_KIND, "utc": "2026-01-05T01:00:00Z", "all_ok": True,
               "scenes": [{"scene": s, "ok": True, "utc": "2026-01-05T01:00:00Z"}]})
    assert x_g0x.main(_scenes_argv(w, s)) == x_g0x.EXIT_OK and seen == [other, s]


def test_the_help_of_scenes_names_the_refusals_for_public_scenes():
    subs = next(a for a in x_g0x._parser()._actions if a.dest == "cmd").choices
    text = next(" ".join(a.help.split()) for a in subs["scenes"]._actions if a.dest == "scenes")
    assert "public: refused once T is sealed or the public label file was read" in text, text
    assert "unless the scene holds a stop" in text and "streamed again for reason cache" in text, text


def test_a_held_public_scene_may_still_be_checked_again_after_the_seal(tmp_path, monkeypatch, capsys):
    """The rule of the held scene stays (author decision Q1): its re-check is how a stop is resolved."""
    w = public_world(tmp_path, monkeypatch)
    with open(w.root / x_download.G0X_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"scene": w.t[0], "split": "public", "passed": True, "failed_items": [6], "stop": True,
                            "checked_utc": "2026-01-03T00:00:00Z"}) + "\n")
    seen = check_spy(monkeypatch)
    assert x_g0x.main(_scenes_argv(w, w.t[0])) == x_g0x.EXIT_OK, capsys.readouterr()
    assert seen == [w.t[0]]


# ------------------------------------------------------------------ QA12: the item 10 stop record (section 20.9)


def _without(w, column: str, utc=ITEM9_LATER) -> None:
    """Rewrite the label file without ``column`` and bind it to a new item 9 record."""
    scenes = getattr(w, "t", w.order)
    xs.write_label_csv(w.csv, *[xs.label_rows(w.scenes[s], [150], [250]).drop(columns=[column]) for s in scenes])
    put_item9("public" if w.csv.name == "public.csv" else "validation", "label", w.csv, utc=utc)


@pytest.mark.parametrize("column", xlabels.REQUIRED_LABEL_COLUMNS)
def test_qa12_a_label_file_without_a_required_column_writes_an_item10_stop(tmp_path, monkeypatch, capsys, column):
    """QA12 (INTERFACES.md section 20.9): a label file without a required column writes the labels record with one
    stopping result of item 10 (check "columns", the scrubbed error), the binding fields and the text "items 11 to
    14 not computed", and exits 4; x_holds reads the stop, and the next labels run of the split exits 4 unread."""
    w = validation_world(tmp_path, monkeypatch)
    _without(w, column)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    out = capsys.readouterr().out
    assert "items 11 to 14 not computed: the label file lacks a required column" in out, out
    rec = labels_record("validation")
    assert rec["results"] == [{"item": 10, "check": "columns", "passed": False, "consequence": "stop",
                               "details": {"error": f"label file lacks the columns {[column]}"}}]
    assert rec["label_file_sha256"] == sha256_of(w.csv) and rec["item9_checked_utc"] == ITEM9_LATER
    assert rec["gate_report_sha256"] == gate_sha(w.proj) and rec["accepted"] == w.order
    stops = x_holds.validation_labels_stops(read=x_g0x.read_log)
    assert [(s["item"], s["check"]) for s in stops] == [(10, "columns")]
    calls = label_spy(monkeypatch)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP and calls == []


def test_qa12_on_the_public_split_the_stop_is_bound_and_has_no_rerun_path(tmp_path, monkeypatch, capsys):
    w = public_world(tmp_path, monkeypatch)
    _without(w, "confidence")
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    rec = labels_record("public")
    assert [(r["item"], r["check"], r["consequence"]) for r in rec["results"]] == [(10, "columns", "stop")]
    assert rec["t_read_only_index"] == w.idx["read_only"] and rec["t_generation"] == 0
    new_gate(w.proj, "2")
    capsys.readouterr()
    calls = label_spy(monkeypatch)
    assert run(w.argv + opts(), w.proj) == x_g0x.EXIT_STOP
    assert "no re-run path" in capsys.readouterr().out and calls == []


def test_qa12_a_file_row_column_is_the_same_stop_and_the_error_is_scrubbed(tmp_path, monkeypatch, capsys):
    w = validation_world(tmp_path, monkeypatch)
    frames = [xs.label_rows(w.scenes[s], [150], [250]).assign(file_row="0") for s in w.order]
    xs.write_label_csv(w.csv, *frames)
    put_item9("validation", "label", w.csv, utc=ITEM9_LATER)
    assert run(w.argv, w.proj) == x_g0x.EXIT_STOP
    assert "items 11 to 14 not computed" in capsys.readouterr().out
    rec = labels_record("validation")
    assert rec["results"][0]["details"] == {"error": "label file already has a column named file_row"}
    # a message with a path keeps only its last component in the record (xrun.scrub_text); a fresh log root
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", tmp_path / "w2_logs")
    w2 = validation_world(tmp_path / "w2", monkeypatch)

    def failing(path, *, gate):
        raise xlabels.LabelValueError(f"label file lacks the columns ['x'] (read from {path})")

    monkeypatch.setattr(xlabels, "read_label_file", failing)
    assert run(w2.argv, w2.proj) == x_g0x.EXIT_STOP
    err = labels_record("validation")["results"][0]["details"]["error"]
    assert str(tmp_path) not in err and "validation.csv" in err and err.startswith("label file lacks")


def test_qa12_only_a_label_value_error_writes_the_record(tmp_path, monkeypatch, capsys):
    """Any other error of the parse (here an OSError) is an internal error (exit 3) and writes no labels record."""
    w = validation_world(tmp_path, monkeypatch)

    def failing(path, *, gate):
        raise OSError("the disk did not answer")

    monkeypatch.setattr(xlabels, "read_label_file", failing)
    assert run(w.argv, w.proj) == x_g0x.EXIT_INTERNAL
    assert "internal error" in capsys.readouterr().err and labels_record("validation") is None


# ------------------------------------------------------------------ the dispatch (section 20.8)


def test_only_the_dispatch_calls_run_labels_and_it_passes_the_binding():
    tree = ast.parse(Path(x_g0x.__file__).read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def calls_of(fn, name):
        return [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                and c.func.id == name]

    assert [n for n, fn in funcs.items() if calls_of(fn, "run_labels")] == ["_dispatch"]
    (call,) = calls_of(funcs["_dispatch"], "run_labels")
    assert "binding" in {k.arg for k in call.keywords}
    assert "item9_bound_problem" in funcs and "project" in {a.arg for a in funcs["main"].args.kwonlyargs}


# ------------------------------------------------------------------ the public shoreline archive (section 20.10)


def _contours():
    return []  # a member present with no contour: checked as before (point D1 controls)


def shore_world(tmp_path, monkeypatch, ids=("s1", "s2"), *, bind=True, stop_first=False):
    root = tmp_path / "root"
    manifest = _downloader(root, "public", ids)
    _synthetic(monkeypatch, manifest)
    order = x_g0x.split_order(manifest, "public")
    for i, s in enumerate(order):
        xs.write_scene(root, "public", s, H=H, W=W, land_cols=60, seed=40 + i, wedge_cols=60,
                       bathy_epsg=32767 if stop_first and i == 0 else None)
    arch = xs.write_shoreline_archive(root / "shoreline_public.tar.gz", {s: _contours() for s in order})
    if bind:
        put_item9("public", "shoreline", arch)
    argv = ["scenes", "--split", "public", "--root", str(root), "--trash-dir", str(tmp_path / "trash"),
            "--shoreline", str(arch)]
    return SimpleNamespace(root=root, order=order, arch=arch, argv=argv)


def test_a_bound_public_shoreline_archive_is_read(tmp_path, monkeypatch, capsys):
    w = shore_world(tmp_path, monkeypatch)
    seen = check_spy(monkeypatch)
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK, capsys.readouterr()
    assert seen == w.order


SHORE_CASES = {"missing": "is missing", "folder": "is a folder (refused for public)", "other_sha": "item 9 recorded",
               "no_record": "has no item 9 record", "latest_failed": "did not pass",
               "renamed_copy": "is not the file item 9 recorded", "link": "is not a regular file",
               "below_a_file": "is missing", "unreadable": "cannot be read (PermissionError)",
               "closed_folder": "cannot be read (PermissionError)"}


@pytest.mark.parametrize("case", sorted(SHORE_CASES))
def test_the_public_shoreline_archive_is_bound_to_its_item9_record(tmp_path, monkeypatch, capsys, case):
    """INTERFACES.md section 20.10 (B1 minor (iv), DEC22 item 13): scenes --split public --shoreline P checks,
    before any scene, that P is a regular file (not a link, not a folder: the folder form is refused for public)
    named like the latest passing item 9 record of shoreline/public, whose SHA-256 it has; otherwise (also for a
    name below a regular file, or an archive or folder that cannot be read) refused (exit 2), nothing checked or
    written."""
    w = shore_world(tmp_path, monkeypatch, bind=case != "no_record")
    path, closed = w.arch, None
    if case == "missing":
        os.replace(w.arch, w.root / "kept.tar.gz")
    elif case == "folder":
        path = w.root / "shoreline_public"
        path.mkdir()
        for s in w.order:
            (path / rule_v3.SHORELINE_FILE_PATTERN.format(scene_id=s)).write_bytes(xs.contour_npy_bytes([]))
    elif case == "other_sha":
        put_item9("public", "shoreline", w.arch, sha256="0" * 64, utc=ITEM9_LATER)
    elif case == "latest_failed":
        put_item9("public", "shoreline", w.arch, passed=False, consequence="redownload", utc=ITEM9_LATER)
    elif case == "renamed_copy":
        path = w.root / "shoreline_copy.tar.gz"
        shutil.copyfile(w.arch, path)
    elif case == "link":
        kept = w.root / "kept" / w.arch.name
        kept.parent.mkdir()
        os.replace(w.arch, kept)
        os.symlink(kept, w.arch)
    elif case == "below_a_file":
        path = w.arch / w.arch.name
    elif case == "unreadable":
        closed = w.arch
    elif case == "closed_folder":
        closed = w.root / "closed"
        closed.mkdir()
        path = closed / w.arch.name
        shutil.copyfile(w.arch, path)
    seen = check_spy(monkeypatch)
    before = log_bytes("public")
    with closed_path(closed):
        assert x_g0x.main(w.argv[:-1] + [str(path)]) == x_g0x.EXIT_REFUSED
    err = capsys.readouterr().err
    assert SHORE_CASES[case] in err and "nothing is checked or written (B1 minor (iv), DEC22 item 13)" in err, err
    assert str(tmp_path) not in err, err
    if case == "other_sha":
        assert f"has SHA-256 {sha256_of(w.arch)}, item 9 recorded {'0' * 64}" in err
    assert seen == [] and log_bytes("public") == before and not (w.root / xg0x.G0X_LOG_NAME).exists()


def test_an_unbound_public_shoreline_is_refused_also_when_no_scene_is_left(tmp_path, monkeypatch, capsys):
    """INTERFACES.md section 20.10: the binding is checked whenever --shoreline is given for the public split, also
    when every received scene is decided already (a wrong archive is reported, never passed over)."""
    w = shore_world(tmp_path, monkeypatch)
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK  # nothing left, the bound archive
    put_item9("public", "shoreline", w.arch, sha256="0" * 64, utc=ITEM9_LATER)
    capsys.readouterr()
    before = log_bytes("public")
    assert x_g0x.main(w.argv) == x_g0x.EXIT_REFUSED
    assert "item 9 recorded" in capsys.readouterr().err and log_bytes("public") == before


def test_a_held_public_stop_comes_before_the_shoreline_refusal(tmp_path, monkeypatch, capsys):
    w = shore_world(tmp_path, monkeypatch, bind=False, stop_first=True)
    assert x_g0x.main(w.argv[:-2]) == x_g0x.EXIT_STOP  # the first scene stops (undecided bathymetry CRS)
    capsys.readouterr()
    seen = check_spy(monkeypatch)
    assert x_g0x.main(w.argv) == x_g0x.EXIT_STOP
    assert "hold the run" in capsys.readouterr().out and seen == []


def test_the_validation_shoreline_is_unchanged(tmp_path, monkeypatch, capsys):
    """The binding is for the public archive: a validation run keeps the folder form without an item 9 record."""
    root = tmp_path / "vroot"
    manifest = _downloader(root, "validation", ["w1"])
    _synthetic(monkeypatch, manifest)
    xs.write_scene(root, "validation", "w1", H=H, W=W, land_cols=60, seed=50, wedge_cols=60)
    folder = root / "shoreline_validation"
    folder.mkdir()
    seen = check_spy(monkeypatch)
    assert x_g0x.main(["scenes", "--split", "validation", "--root", str(root), "--trash-dir", str(tmp_path / "t"),
                       "--shoreline", str(folder)]) == x_g0x.EXIT_OK, capsys.readouterr()
    assert seen == ["w1"]


def test_item9_bound_problem_reads_the_latest_item9_record(tmp_path):
    """The shared helper of INTERFACES.md sections 20.8 (B2) and 20.10: None when ``path`` is the regular file the
    latest passing item 9 record of <kind>/<split> names, with its SHA-256; otherwise one text naming the problem.
    The log is the JSON object of the split's G0-X log or its g0x section."""
    f = tmp_path / "public.csv"
    f.write_bytes(b"a,b\n1,2\n")
    sha = sha256_of(f)

    def rec(passed=True, consequence="none", name="public.csv", sha256=sha):
        return dict(xg0x.G0XResult(9, passed, consequence, {"file": name, "sha256": sha256}).to_dict(),
                    checked_utc=ITEM9_UTC)

    def log(*recs, key="label/public"):
        return {"g0x": {"files": {key: list(recs)}}}

    bound = x_g0x.item9_bound_problem
    assert bound(log(rec()), "label", "public", f) is None
    assert bound(log(rec())["g0x"], "label", "public", f) is None
    assert bound(log(rec(sha256="0" * 64), rec()), "label", "public", f) is None  # the latest record counts
    assert bound({}, "label", "public", f) == ("the public label file public.csv has no item 9 record "
                                               "(x_g0x.py hash --split public --kind label)")
    assert bound(log(rec(), key="shoreline/public"), "label", "public", f).endswith("has no item 9 record "
                                                                                     "(x_g0x.py hash --split public "
                                                                                     "--kind label)")
    assert "did not pass" in bound(log(rec(), rec(False, "redownload")), "label", "public", f)
    assert "did not pass" in bound(log(rec(), rec(False, "stop")), "label", "public", f)
    assert bound(log(rec(sha256="0" * 64)), "label", "public", f) == (
        f"the public label file public.csv has SHA-256 {sha}, item 9 recorded {'0' * 64}")
    assert bound(log(rec(name="other.csv")), "label", "public", f) == (
        "the public label file public.csv is not the file item 9 recorded (other.csv)")
    absent = tmp_path / "absent.csv"
    assert bound(log(rec()), "label", "public", absent) == "the public label file absent.csv is missing"
    d = tmp_path / "dir.csv"
    d.mkdir()
    assert bound(log(rec()), "label", "public", d) == "the public label file dir.csv is a folder (refused for public)"
    ln = tmp_path / "ln" / "public.csv"
    ln.parent.mkdir()
    os.symlink(f, ln)
    assert bound(log(rec()), "label", "public", ln) == "the public label file public.csv is not a regular file"
    dangling = tmp_path / "dangling" / "public.csv"  # a link is never followed, also one that leads nowhere
    dangling.parent.mkdir()
    os.symlink(tmp_path / "nowhere.csv", dangling)
    assert bound(log(rec()), "label", "public", dangling) == "the public label file public.csv is not a regular file"
    below = f / "public.csv"  # a name below a regular file does not exist (NotADirectoryError)
    assert bound(log(rec()), "label", "public", below) == "the public label file public.csv is missing"
    # the hash alone (also the second one, after the parse) names the same problems, never an OSError
    assert x_g0x._sha256_or_problem(f) == (sha, None)
    assert x_g0x._sha256_or_problem(below) == x_g0x._sha256_or_problem(absent) == (None, "is missing")
    assert x_g0x._sha256_or_problem(ln) == x_g0x._sha256_or_problem(d) == (None, "is not a regular file")
    with closed_path(f):  # lstat answers, the hash does not
        assert x_g0x._sha256_or_problem(f) == (None, "cannot be read (PermissionError)")
        assert bound(log(rec()), "label", "public", f) == ("the public label file public.csv cannot be read "
                                                           "(PermissionError)")
        assert bound({}, "label", "public", f).endswith("(x_g0x.py hash --split public --kind label)")
    with closed_path(ln.parent):
        assert bound(log(rec()), "label", "public", ln) == ("the public label file public.csv cannot be read "
                                                            "(PermissionError)")
    a = tmp_path / "shoreline_public.tar.gz"
    a.write_bytes(b"archive bytes")
    srec = dict(rec(name=a.name, sha256=sha256_of(a)))
    assert bound(log(srec, key="shoreline/public"), "shoreline", "public", a) is None
    assert bound(log(srec, key="shoreline/public"), "shoreline", "validation", a).startswith(
        "the validation shoreline archive shoreline_public.tar.gz has no item 9 record")
    for bad in ({"g0x": []}, {"g0x": {"files": []}}, log("not a record")):
        assert "item 9" in bound(bad, "label", "public", f)
    for kind, split in (("other", "public"), ("label", "train")):
        with pytest.raises(ValueError):
            bound(log(rec()), kind, split, f)


# ================================================================== R4a: the seams between the builders' modules
# x_g0x (B2), x_download (B0, B1), x_tcachelist (B0) and xp2run (B3) in one tree, no stand-in for any of them; the
# roots of xrun are pointed at the temporary project P and pmset is the synthetic runner of tests/conftest.py.


def real_roots(monkeypatch, project: Path) -> None:
    """Every default root of xrun at its name under the temporary project P, as in the real project."""
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        monkeypatch.setattr(xrun, attr, project.joinpath(*rel.split("/")))


def phase2_section() -> dict:
    return json.loads(log_bytes("public"))["phase2"]


def test_x_g0x_imports_the_real_xp2run_only_when_it_asks_for_the_project(tmp_path):
    """The lazy import of x_g0x._cache_project in an isolated interpreter: importing x_g0x does not import
    sarscreen.xp2run, the call does, and the answer is the folder that holds the roots (string-only: nothing is
    created); roots in different folders are a refusal of x_g0x."""
    code = ("import sys; from pathlib import Path; sys.path[:0] = sys.argv[1:3]; import x_g0x; "
            "from sarscreen import xrun; P = Path(sys.argv[3]); "
            "[setattr(xrun, a, P.joinpath(*r.split('/'))) for a, r in xrun.DEFAULT_ROOTS.items()]; "
            "before = 'sarscreen.xp2run' in sys.modules; got = x_g0x._cache_project(); "
            "print(before, 'sarscreen.xp2run' in sys.modules, got == P, P.exists()); "
            "xrun.DEFAULT_T_CACHE_ROOT = P / 'elsewhere' / 'xview3_t'\n"
            "try:\n    x_g0x._cache_project()\n"
            "except x_g0x.Refused as e:\n    print('refused', 'one project folder' in str(e))")
    top = Path(x_g0x.__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(top / "src"), str(top / "scripts"), str(tmp_path / "p")], cwd=tmp_path, env=env,
                  capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.split("\n")[:2] == ["False True True False", "refused True"], r.stderr


def test_the_public_labels_run_under_the_project_of_the_real_xp2run(tmp_path, monkeypatch, capsys):
    """INTERFACES.md sections 20.3, 20.8 and 20.11 with the real modules: main(argv) without a project takes P from
    xp2run.cache_project(), checks the seal and hashes the gate report under it, and binds the p2_env event that
    xp2run.Phase2Log wrote; a root outside P is a refusal (exit 2) before the label file is read. The labels write
    leaves the phase2 section byte-identical, the Phase2Log write leaves the g0x section byte-identical."""
    assert sys.modules["sarscreen.xp2run"] is xp2run and Path(xp2run.__file__).name == "xp2run.py"
    w = public_world(tmp_path, monkeypatch)
    real_roots(monkeypatch, w.proj)
    assert xp2run.cache_project() == w.proj
    g0x_before = _canon(json.loads(log_bytes("public"))["g0x"])
    env = xp2run.Phase2Log().append_event(xrun.make_record("p2_env", before="labels"))
    assert env["power"]["powermode"] == "2" and _canon(json.loads(log_bytes("public"))["g0x"]) == g0x_before
    calls, before = label_spy(monkeypatch), log_bytes("public")
    good = xrun.DEFAULT_RESULTS_ROOT
    monkeypatch.setattr(xrun, "DEFAULT_RESULTS_ROOT", tmp_path / "elsewhere" / "xview3")
    capsys.readouterr()
    assert x_g0x.main(w.argv) == x_g0x.EXIT_REFUSED
    assert "one project folder" in capsys.readouterr().err and calls == [] and log_bytes("public") == before
    monkeypatch.setattr(xrun, "DEFAULT_RESULTS_ROOT", good)
    phase2 = _canon(phase2_section())
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK, capsys.readouterr().err
    rec = labels_record("public")
    assert rec["gate_report_sha256"] == gate_sha(w.proj) and rec["t_read_only_index"] == w.idx["read_only"]
    events = phase2_section()["events"]
    assert rec["p2_env"] == {"index": len(events) - 1, "utc": env["utc"]} and events[-1] == env
    assert calls == ["public.csv"] and _canon(phase2_section()) == phase2
    assert sorted(p.name for p in x_g0x.default_log("public").parent.iterdir() if "phase2" in p.name) == [
        "x_phase2_checks.json", "x_phase2_checks.json.lock", "x_phase2_checks_g0x_summary.txt"]


def test_a_hold_written_by_guarded_main_holds_the_labels_until_phase2log_releases_it(tmp_path, monkeypatch, capsys):
    """A1 with the real records: a stop of xp2run.guarded_main (exit 4) is an open phase-2 hold of x_g0x labels
    (exit 4, naming its event); disk pauses and interrupts are no holds; Phase2Log.release lets the run go on."""
    w = public_world(tmp_path, monkeypatch)
    real_roots(monkeypatch, w.proj)
    log = xp2run.Phase2Log()

    def ends_with(exc):
        def body():
            raise exc
        return xp2run.guarded_main("check", body, log=log, emit=lambda text, err=False: None)

    assert ends_with(xrun.DiskPause(guard="start", step="check", free=1, planned=0, required=2)) == 3
    assert ends_with(KeyboardInterrupt()) == 3
    assert ends_with(x_g0x.RuleStop("the walk stopped")) == 4
    (hold,) = log.open_holds()
    assert tc.phase2_open_holds(phase2_section()) == [hold["index"]]
    calls = label_spy(monkeypatch)
    capsys.readouterr()
    assert x_g0x.main(w.argv) == x_g0x.EXIT_STOP
    assert f"phase2 event {hold['index']}" in capsys.readouterr().out and calls == []
    log.release(hold["index"], reason="decided", fix="deviations:31")
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert calls == ["public.csv"]


def test_one_raster_check_record_serves_both_readers_and_the_labels(tmp_path, monkeypatch, capsys):
    """INTERFACES.md sections 20.6 and 20.18: a t_raster_check event in its one form, written by the real Phase2Log,
    is the failing check a cache re-stream answers (B1's reader, from the default T log), then the passing one
    releases the scene (B0's reader) and the public labels, which were held (exit 4) until then."""
    w = public_world(tmp_path, monkeypatch)
    real_roots(monkeypatch, w.proj)
    s, log = w.t[0], xp2run.Phase2Log()

    def check(ok, utc):
        return log.append_event(xrun.make_record(
            "t_raster_check", all_ok=ok, gate_report_sha256=GATE, environment={"python": "3.12"},
            scenes=[{"scene": s, "ok": ok, "utc": utc, "decode_seconds": 5.0,
                     "differences": [] if ok else ["folder missing"]}]))

    receipt = x_download.SceneState(s, accepted={"accepted_utc": "2026-01-03T00:00:00Z"}, n_accepted=1)
    failing = check(False, "2026-01-04T00:00:00Z")
    monkeypatch.setattr(x_download, "_now", lambda: x_download._parse_utc("2999-01-01T00:00:00Z"))
    assert x_download._t_cache_approval_problem(s, receipt, "2998-01-01T00:00:00Z") is None
    assert "not later than the failing" in x_download._t_cache_approval_problem(s, receipt, failing["utc"])
    with open(w.root / x_download.LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"status": "accepted", "scene": s, "split": "public",
                            "sha1": hashlib.sha1(s.encode()).hexdigest(), "started_utc": "2026-01-05T00:00:00Z",
                            "accepted_utc": "2026-01-05T00:00:00Z", "restream": True, "restream_reason": "cache",
                            "receipts_before": 1}) + "\n")
    calls = label_spy(monkeypatch)
    capsys.readouterr()
    assert x_g0x.main(w.argv) == x_g0x.EXIT_STOP
    assert x_download.restream_pending_text([s], "the public label file") in capsys.readouterr().out and calls == []
    check(True, "2026-01-05T00:00:00Z")  # the second of the receipt: no check of the new raster
    assert x_g0x.main(w.argv) == x_g0x.EXIT_STOP and calls == []
    check(True, "2026-01-05T00:00:01Z")
    assert x_g0x.main(w.argv) == x_g0x.EXIT_OK, capsys.readouterr().err
    assert calls == ["public.csv"]


def test_the_names_of_the_phase2_log_agree_across_the_modules():
    """One section name, one log file, one set of record kinds: x_g0x writes what x_tcachelist, x_download and
    xp2run read (the root names are compared in tests/test_xrun.py and tests/test_xp2run.py)."""
    assert (x_g0x.LOG_SECTIONS[2] == xp2run.PHASE2_SECTION == xp2run.Phase2Log.SECTION == tc.PHASE2_SECTION
            == x_download.T_LOG_SECTION)
    assert Path(tc.PHASE2_LOG).name == x_g0x.default_log("public").name == xp2run.Phase2Log().path.name
    assert {tc.VERIFICATION_KIND, tc.READ_ONLY_KIND, tc.RERUN_KIND, x_download.RASTER_CHECK_KIND, "p2_env",
            "guard_open"} <= set(xrun.P2_RECORD_KINDS)
    assert {"stop", "release", "stale_reason", "supersede"} <= set(xrun.RECORD_KINDS)
