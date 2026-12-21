"""Code round R3 of xview3_dev/PHASE1_PLAN.md: the exit tools of the phase-1 driver (P1-22 to P1-26) and the
driver side of S1 (13), tested without a synthetic world (temporary folders, fake logs and the light synthetic
project of tests/test_xrun.py; no torch, no Ultralytics, nothing near the data root of the author).

Author decisions of 10 Dec 2026 (amendment_work/c2v4/author_decisions_r3_design_20261210.md): 2 (A7 through
_require_check, discard-core), 3 and 5 (remove-d: stop on a failed rename, no rollback, own Trash only), 4 (the
read-only scope), 6 (exit-report and sarscreen.xexit), 11 (the S1 (13) writer) and 13 (light tests only while the
learning runs). The world tests of the same tools are in tests/test_x_scls_verify.py (the complete S-CLS world).
"""

from __future__ import annotations

import ast
import errno
import hashlib
import inspect
import os
import stat
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import x_cachelist as cl
import x_phase1
from sarscreen import xphase1, xroot, xrun
from test_xrun import GATE_A, GATE_B, _d, _s113_world

PROJECT = Path(__file__).resolve().parents[1]
D20 = [f"{0xa0 + i:016x}v" for i in range(20)]
STAMP = "2026-12-10T12:00:00Z"


class SecLog:
    """A phase1 section in memory with the reading side of xrun.Phase1Log (read, get)."""

    def __init__(self, sec):
        self.sec = sec

    def read(self):
        return self.sec

    def get(self, *keys):
        node = self.sec
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return None
            node = node[k]
        return node

    def open_holds(self):
        return xrun.open_holds_of(self.sec)


def _point_roots(mp, proj: Path) -> None:
    """Every phase-1 root of sarscreen.xrun into ``proj`` laid out like the project."""
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        mp.setattr(xrun, attr, proj.joinpath(*rel.split("/")))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ contract: subcommands, kinds, gate files


def test_r3_subcommands_hold_free_and_record_kinds():
    """Interface sheet section 9: twelve subcommands, four hold-free; the four R3 kinds follow the R2c kind in
    RECORD_KINDS and make_record takes each of them. Code round R4a (DEC22 item 15 (c)) appends the phase-2 kinds
    after them, so the phase-1 kinds are pinned as a prefix (later rounds append without editing this file)."""
    assert x_phase1.SUBCOMMANDS == ("check", "pass-a", "c2x", "pass-b", "g1", "verify", "release", "stale-reason",
                                    "read-only", "exit-report", "remove-d", "discard-core")
    assert x_phase1.HOLD_FREE == ("check", "release", "stale-reason", "exit-report")
    assert set(x_phase1.RUNNERS) == set(x_phase1.SUBCOMMANDS)
    phase1_kinds = (xrun.R1_RECORD_KINDS + xrun.R2A_RECORD_KINDS + xrun.R2B_RECORD_KINDS + xrun.R2C_RECORD_KINDS
                    + xrun.R3_RECORD_KINDS)
    assert xrun.RECORD_KINDS[:len(phase1_kinds)] == phase1_kinds
    for kind in xrun.R3_RECORD_KINDS:
        assert xrun.make_record(kind, n=1)["kind"] == kind
    sub = x_phase1._parser()._subparsers._group_actions[0].choices
    assert set(sub) == set(x_phase1.SUBCOMMANDS)
    # remove-d --approved is not an argparse requirement: a missing flag is a coded refusal (exit 2, no record)
    assert x_phase1._parser().parse_args(["remove-d"]).approved is None
    assert x_phase1._parser().parse_args(["exit-report", "--confirmed", "2=" + STAMP]).confirmed == ["2=" + STAMP]
    assert x_phase1._parser().parse_args(["discard-core", "--reason", "r"]).reason == "r"
    # the Trash is the user's own (xrun.trash_dir): the command line names no other (DEC11 decision 5 (iii))
    assert not [o for a in sub["remove-d"]._actions for o in a.option_strings if "trash" in o.casefold()]


def test_the_exit_test_file_is_a_required_gate_test_file():
    rel = "tests/test_x_phase1_exit.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))


def _import_names(path: Path) -> set:
    """Dotted names of every import statement of a module ("pkg.mod" for "from pkg import mod"; a relative
    import keeps its leading dots)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            mod = "." * n.level + (n.module or "")
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in n.names)
    return out


def test_r3_xexit_is_pure_and_only_the_driver_imports_it():
    """Author decision 6 (DEC11): sarscreen.xexit is stdlib-only, opens no file and is imported by the driver and,
    since code round R8b, by scripts/x_report.py (deviations_entries) only; it is no producer (A7), so the 21
    producer files do not change with it."""
    src = PROJECT / "src" / "sarscreen" / "xexit.py"
    text = src.read_text(encoding="utf-8")
    assert text.isascii() and "\u2014" not in text and "open(" not in text and "Path(" not in text
    import sys
    std = set(sys.stdlib_module_names) | {"__future__"}
    tree = ast.parse(text)
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    mods += ["." * n.level + (n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert mods and all(m.split(".")[0] in std for m in mods), mods
    users = []
    for folder in (PROJECT / "src" / "sarscreen", PROJECT / "scripts"):
        for p in sorted(folder.glob("*.py")):
            if p.name != "xexit.py" and any("xexit" in n.split(".") for n in _import_names(p)):
                users.append(p.relative_to(PROJECT).as_posix())
    assert users == ["scripts/x_phase1.py", "scripts/x_report.py"]
    producers = set(xrun.PRODUCERS) | {f for files in xrun.LEARNING_PRODUCERS.values() for f in files}
    assert "src/sarscreen/xexit.py" not in producers and "scripts/x_phase1.py" not in producers


# ------------------------------------------------------------------ R2c item 11 and the sealed branch of _require_check


def _check_ctx(events=(), *, args=None, extra=None):
    ctx = NS(args=args or NS(cmd="pass-a"), d=list(D20), order=list(D20), draw_sha256="a" * 64,
             manifest_sha256="b" * 64)
    sec = {"d_sets": {"kind": "d_sets", **x_phase1._d_sets_body(ctx)}, "c1": {"kind": "c1", "consequence": "none"},
           "events": list(events), **(extra or {})}
    ctx.log = SecLog(sec)
    return ctx


def test_r3_require_check_refuses_while_the_caches_are_read_only_unless_sealed_ok():
    """Interface sheet section 9 and P1-24 question C2: after a read_only record every subcommand that writes a
    cache refuses (exit 2) through _require_check, the producer drivers included; verify, read-only, exit-report
    and remove-d pass sealed_ok=True. The R2c item 11 check runs last, by its module-level name."""
    sig = inspect.signature(x_phase1._require_check)
    assert list(sig.parameters) == ["ctx", "sealed_ok"]
    assert sig.parameters["sealed_ok"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["sealed_ok"].default is False
    ev = [{"kind": "verification", "stage": "all"}, {"kind": "member_log"}, {"kind": "read_only"},
          {"kind": "read_only"}]
    assert x_phase1._require_check(_check_ctx(ev[:2])) is None
    with pytest.raises(xrun.RunRefused, match=r"the caches are read-only since phase1 event 2 \(P1-24, question C2\)"):
        x_phase1._require_check(_check_ctx(ev))
    assert x_phase1._require_check(_check_ctx(ev), sealed_ok=True) is None
    crop = NS(supersede=True, reason="r", fix="f")  # the x_crops.py parser: no subcommand, so no cmd attribute
    g2 = {"g2": {"kind": "g2", "passed": False}}
    with pytest.raises(xrun.RunRefused, match="B12, B13: G2 failed and no C10 fix record exists"):
        x_phase1._require_check(_check_ctx(ev[:2], args=crop, extra=g2))
    with pytest.raises(xrun.RunRefused, match="read-only since phase1 event 2"):
        x_phase1._require_check(_check_ctx(ev, args=crop, extra=g2))
    calls = []
    real = x_phase1._require_logged_fix_for_crop_supersede
    try:
        x_phase1._require_logged_fix_for_crop_supersede = lambda c: calls.append(c)
        c = _check_ctx(ev[:2])
        x_phase1._require_check(c)
    finally:
        x_phase1._require_logged_fix_for_crop_supersede = real
    assert calls == [c]


# ------------------------------------------------------------------ S1 (13): the writer of run_verify


def _ctx_of(w, **kw):
    return NS(log=SecLog(w.section), d=list(w.d), gate_sha=kw.get("gate_sha", GATE_A), project=w.proj,
              args=NS(cmd="verify", stage="all"), env={})


@pytest.mark.parametrize("kw", [{}, {"c10": True}, {"c11": True}, {"g2_failed": True}, {"unavailable": True}])
def test_s1_13_writer_list_arguments_follow_the_phase1_records(tmp_path, monkeypatch, kw):
    """Interface sheet section 4: d_order = D, d2 = D2, official_unavailable as in _p1_result (a list in D order),
    c10 = a c10 record exists, c11 and g2_failed as in _learning_result, backbone = SCLS_BACKBONE_NAMES[c11]."""
    kw = dict(kw)
    unav = (_d(20)[3],) if kw.pop("unavailable", None) else ()
    w = _s113_world(tmp_path, n=20, unavailable=unav, **kw)
    assert w.args["official_unavailable"] == list(unav)
    assert x_phase1._cache_list_args(_ctx_of(w)) == w.args


def test_s1_13_cache_project_is_the_folder_of_the_phase1_roots(tmp_path, monkeypatch):
    proj = tmp_path / "p"
    _point_roots(monkeypatch, proj)
    assert x_phase1._cache_project() == proj
    monkeypatch.setattr(xrun, "DEFAULT_WEIGHTS_ROOT", tmp_path / "elsewhere" / "weights")
    with pytest.raises(xrun.RunRefused, match="one project folder"):
        x_phase1._cache_project()


def test_s1_13_writer_hashes_before_the_reads_and_sees_a_change_during_them(tmp_path, monkeypatch):
    """S1 (13) writer (DEC11 decision 11): the listed files, the crop tree and the listed records hashed before
    the p1 and learning reads give the cache_hashes block that x_cachelist.verification_problems re-derives;
    a listed file, a crop file or a record that changes during the verification is the problem "a listed cache
    changed during the verification" (no block then)."""
    w = _s113_world(tmp_path, n=20)
    _point_roots(monkeypatch, w.proj)
    entries = cl.list_entries(w.args, backbone_names=w.names)
    snap = x_phase1._snapshot_caches(w.proj, entries, w.section)
    assert snap["problems"] == []
    assert snap["block"] == {"files": w.files, "folders": w.folders, "records": w.records}
    assert x_phase1._cache_changes(w.proj, entries, w.section, snap) == []
    first = next(e.path for e in entries if e.form == "file")
    p = w.proj / first
    data = p.read_bytes()
    p.write_bytes(data[::-1] + b"!")
    got = x_phase1._cache_changes(w.proj, entries, w.section, snap)
    assert len(got) == 1 and got[0].startswith("a listed cache changed during the verification") and first in got[0]
    p.write_bytes(data)
    snap = x_phase1._snapshot_caches(w.proj, entries, w.section)
    assert snap["block"]["files"] == w.files and x_phase1._cache_changes(w.proj, entries, w.section, snap) == []
    crop = w.proj / "cache" / "xview3_crops" / "images" / "train" / "a.png"
    crop.write_bytes(b"other png")
    got = x_phase1._cache_changes(w.proj, entries, w.section, snap)
    assert len(got) == 1 and "cache/xview3_crops" in got[0]
    crop.write_bytes(b"png a")
    snap = x_phase1._snapshot_caches(w.proj, entries, w.section)
    key = next(e.key for e in entries if e.form == "log_key")
    sec = dict(w.section, **{key.split(".", 1)[1]: {"kind": "x", "changed": True}})
    got = x_phase1._cache_changes(w.proj, entries, sec, snap)
    assert len(got) == 1 and key in got[0]
    # a listed file that cannot be hashed before the reads is a problem of its own (and no block)
    os.unlink(p)
    snap2 = x_phase1._snapshot_caches(w.proj, entries, w.section)
    assert snap2["problems"] and "could not be hashed before the verification" in snap2["problems"][0]
    p.write_bytes(data)


# ------------------------------------------------------------------ the final chain


def test_r3_final_chain_builds_on_the_cache_check_and_orders_by_event_index(tmp_path, monkeypatch):
    """EXIT-0: _final_chain builds only on x_cachelist.latest_verification and verification_problems (one cache
    check, folder digest included) and adds the gate report of this run, a read_only record after the
    verification and an exit_report record after that, by event index (records of the same second keep their
    log order). A changed cache is reported apart from the refusals (it is a stop for the callers, R1)."""
    w = _s113_world(tmp_path, n=20)
    _point_roots(monkeypatch, w.proj)
    ctx = _ctx_of(w)
    ch = x_phase1._final_chain(ctx, need=("verification",))
    assert (ch["verification"], ch["refusals"], ch["changed"], ch["writable"]) == (w.index, [], [], [])
    ch = x_phase1._final_chain(ctx)
    assert ch["read_only"] is None and any("read_only" in r for r in ch["refusals"])
    utc = w.rec["utc"]
    w.section["events"].append({"kind": "exit_report", "utc": utc})  # before any read_only: not a link
    w.section["events"].append({"kind": "read_only", "utc": utc})
    ch = x_phase1._final_chain(ctx)
    assert ch["read_only"] == w.index + 2 and ch["exit_report"] is None
    assert any("exit_report" in r for r in ch["refusals"])
    assert any("still writable" in x for x in ch["writable"])  # the listed files still have their write bits
    w.section["events"].append({"kind": "exit_report", "utc": utc})
    ch = x_phase1._final_chain(ctx)
    assert ch["exit_report"] == w.index + 3 and ch["refusals"] == [] and ch["changed"] == []
    assert x_phase1._final_chain(_ctx_of(w, gate_sha=GATE_B))["refusals"] == [
        "the verification record names another gate report than this run (a new gate report needs x_phase1.py "
        "verify --stage all again)"]
    first = next(e.path for e in cl.list_entries(w.args, backbone_names=w.names) if e.form == "file")
    (w.proj / first).write_bytes(b"changed")
    ch = x_phase1._final_chain(ctx)
    assert ch["changed"] and "differ from the verification record" in ch["changed"][0]
    w.section["events"].append({"kind": "supersede", "utc": utc})
    ch = x_phase1._final_chain(ctx)
    assert ch["refusals"] and "is incomplete" in ch["refusals"][0] and ch["changed"] == []
    ch = x_phase1._final_chain(NS(log=SecLog({"events": []}), d=list(w.d), gate_sha=GATE_A))
    assert ch["verification"] is None and ch["refusals"] == [cl.NO_RECORD]


# ------------------------------------------------------------------ make_read_only (xrun)


def test_make_read_only_clears_the_write_bits_once_and_keeps_the_rest(tmp_path):
    f = tmp_path / "a.npz"
    f.write_bytes(b"x")
    os.chmod(f, 0o664)
    d = tmp_path / "scene"
    d.mkdir()
    os.chmod(d, 0o775)
    try:
        assert xrun.make_read_only(f, what="cache") == {"mode_before": "0664", "mode_after": "0444", "changed": True}
        assert xrun.make_read_only(f, what="cache") == {"mode_before": "0444", "mode_after": "0444", "changed": False}
        assert xrun.is_read_only(f) and not xrun.is_read_only(d)
        assert xrun.make_read_only(d, what="folder") == {"mode_before": "0775", "mode_after": "0555", "changed": True}
        assert xrun.is_read_only(d) and f.read_bytes() == b"x"
        assert xrun.WRITE_BITS == stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    finally:
        os.chmod(d, 0o755)


def test_make_read_only_refuses_the_project_the_real_trash_the_data_root_and_links_before_any_call(tmp_path,
                                                                                                    monkeypatch):
    calls = []

    def spy(name):
        def f(p, *a, **k):
            calls.append((name, os.fspath(p)))
            raise AssertionError(f"{name} reached the file system")
        return f

    target = tmp_path / "t"
    target.write_bytes(b"x")
    link = tmp_path / "l"
    os.symlink(target, link)
    for p, exc in ((xrun.REAL_PROJECT / "cache" / "xview3" / "a.npz", xrun.ProjectPathRefused),
                   (xrun.REAL_TRASH / "x", xrun.ProjectPathRefused),
                   (xroot.REAL_DATA_ROOT / "validation" / "s", xroot.DataAccessRefused)):
        with monkeypatch.context() as m:
            for name in ("lstat", "stat", "chmod"):
                m.setattr(os, name, spy(name))
            with pytest.raises(exc):
                xrun.make_read_only(p, what="cache")
            with pytest.raises(exc):
                xrun.is_read_only(p)
    assert calls == []
    mode = os.lstat(target).st_mode
    with pytest.raises(ValueError, match="link"):
        xrun.make_read_only(link, what="cache")
    assert os.lstat(target).st_mode == mode


# ------------------------------------------------------------------ remove-d: the plan and the moves


def _d_tree(tmp_path, n=3, extra=()):
    root = tmp_path / "data"
    ids = [f"{0xa0 + i:016x}v" for i in range(n)]
    for s in list(ids) + list(extra):
        (root / "validation" / s).mkdir(parents=True)
        (root / "validation" / s / "VV_dB.tif").write_bytes(b"vv")
    return root, ids


def _forbid(monkeypatch, *roots):
    """Every deleting, copying or mode-changing call on a path under ``roots`` fails the test."""
    import shutil

    rs = [os.path.normpath(str(r)) for r in roots]

    def guard(owner, name):
        real = getattr(owner, name)

        def f(p, *a, **k):
            s = os.path.normpath(os.fsdecode(os.fspath(p)))
            if any(s == r or s.startswith(r + os.sep) for r in rs):
                raise AssertionError(f"{name} on {s}")
            return real(p, *a, **k)
        monkeypatch.setattr(owner, name, f)

    for owner, name in ((os, "unlink"), (os, "remove"), (os, "rmdir"), (os, "chmod"), (shutil, "rmtree"),
                        (shutil, "move"), (shutil, "copytree"), (shutil, "copy2")):
        guard(owner, name)


def _rename_spy(monkeypatch, fail_at=None, err=errno.EACCES):
    calls = []

    def ren(a, b):
        calls.append((Path(a).name, Path(b).name))
        if fail_at is not None and len(calls) == fail_at:
            raise OSError(err, os.strerror(err))
        os.rename(a, b)
    monkeypatch.setattr(x_phase1, "RENAME", ren)
    return calls


def test_r3_remove_d_moves_each_folder_into_the_own_trash_with_a_record_each(tmp_path, monkeypatch):
    """DEC11 decisions 3 and 5: os.rename into the Trash of xrun.trash_dir (the test seam; the command line has
    no Trash option), one remove_d_move record per folder in D order, nothing deleted, copied or chmod-ed."""
    root, ids = _d_tree(tmp_path)
    trash = xrun.trash_dir(None)
    gate = xroot.synthetic_gate(root)
    _forbid(monkeypatch, root, trash)
    calls = _rename_spy(monkeypatch)
    log = xrun.Phase1Log()
    todo = x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    assert [s for _i, s, _p in todo] == ids
    moves = x_phase1._remove_d_moves(log, todo, trash, gate_sha=GATE_A, env={"python": "3.12"})
    ev = [e for e in log.read()["events"] if e["kind"] == "remove_d_move"]
    assert [e["scene"] for e in ev] == ids and [e["d_index"] for e in ev] == [0, 1, 2] and moves == ev
    for e, s in zip(ev, ids):
        assert e["from"] == f"validation/{s}" and e["to"].startswith(f"Trash/x_phase1_removed_d_{s}_")
        assert (trash / e["to"].split("/", 1)[1] / "VV_dB.tif").read_bytes() == b"vv"
        assert not (root / "validation" / s).exists()
    assert len(calls) == 3 and (root / "validation").is_dir()
    # everything moved: a second plan has nothing to move and refuses nothing
    assert x_phase1._remove_d_plan(gate, root, ids, ids, trash, {e["scene"]: e for e in ev}) == []


def test_r3_remove_d_failed_rename_is_a_stop_without_rollback_and_a_new_run_moves_the_rest(tmp_path, monkeypatch):
    root, ids = _d_tree(tmp_path)
    trash = xrun.trash_dir(None)
    gate = xroot.synthetic_gate(root)
    _forbid(monkeypatch, root, trash)
    _rename_spy(monkeypatch, fail_at=2)
    log = xrun.Phase1Log()
    todo = x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    with pytest.raises(xrun.RunStop) as ei:
        x_phase1._remove_d_moves(log, todo, trash, gate_sha=GATE_A, env={})
    rf = ei.value.record_fields
    assert (rf["reason"], rf["scene"], rf["errno"], rf["n_moved"], rf["n_left"]) == (
        "remove_d_move_failed", ids[1], "EACCES", 1, 2)
    ev = [e for e in log.read()["events"] if e["kind"] == "remove_d_move"]
    assert [e["scene"] for e in ev] == [ids[0]]
    assert not (root / "validation" / ids[0]).exists() and (root / "validation" / ids[1]).is_dir()
    calls = _rename_spy(monkeypatch)
    todo = x_phase1._remove_d_plan(gate, root, ids, ids, trash, {e["scene"]: e for e in ev})
    assert [s for _i, s, _p in todo] == ids[1:]
    x_phase1._remove_d_moves(log, todo, trash, gate_sha=GATE_A, env={})
    assert len(calls) == 2 and not any((root / "validation" / s).exists() for s in ids)


def test_r3_remove_d_record_failure_moves_the_folder_back_and_stops(tmp_path, monkeypatch):
    root, ids = _d_tree(tmp_path, n=2)
    trash = xrun.trash_dir(None)
    gate = xroot.synthetic_gate(root)
    _rename_spy(monkeypatch)

    class BrokenLog:
        def append_event(self, rec):
            raise xrun.RunRefused("the log cannot be written (synthetic)")

    todo = x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    with pytest.raises(xrun.RunStop) as ei:
        x_phase1._remove_d_moves(BrokenLog(), todo, trash, gate_sha=GATE_A, env={})
    assert ei.value.record_fields["reason"] == "remove_d_record_failed"
    assert ei.value.record_fields["scene"] == ids[0]
    assert (root / "validation" / ids[0] / "VV_dB.tif").read_bytes() == b"vv"
    assert not trash.exists() or os.listdir(trash) == []


def test_r3_remove_d_plan_refuses_before_any_move(tmp_path, monkeypatch):
    """The pre-checks of all folders come before the first move: a linked validation folder, a linked or absent
    D folder (absent counts as moved only when a remove_d_move record names it), a folder of the validation order
    outside D, a folder without write access and another volume than the Trash are refusals."""
    calls = _rename_spy(monkeypatch)
    trash = xrun.trash_dir(None)
    root, ids = _d_tree(tmp_path / "a", extra=("00000000000000ffv",))
    gate = xroot.synthetic_gate(root)
    with pytest.raises(xrun.RunRefused, match="outside D"):
        x_phase1._remove_d_plan(gate, root, ids + ["00000000000000ffv"], ids, trash, {})
    root, ids = _d_tree(tmp_path / "b")
    gate = xroot.synthetic_gate(root)
    os.rename(root / "validation" / ids[1], tmp_path / "b" / "away")
    with pytest.raises(xrun.RunRefused, match="no remove_d_move record"):
        x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    assert [s for _i, s, _p in x_phase1._remove_d_plan(gate, root, ids, ids, trash, {ids[1]: {}})] == [ids[0], ids[2]]
    os.symlink(tmp_path / "b" / "away", root / "validation" / ids[1])
    with pytest.raises(xrun.RunRefused, match="not a real folder"):
        x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    root, ids = _d_tree(tmp_path / "c")
    gate = xroot.synthetic_gate(root)
    monkeypatch.setattr(x_phase1, "DEVICE_OF", lambda p: 7 if "Trash" in str(p) or "phase1_roots" in str(p) else 8)
    with pytest.raises(xrun.RunRefused, match="another volume"):
        x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    monkeypatch.setattr(x_phase1, "DEVICE_OF", lambda p: 7)
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda p, m, **k: False if Path(p).name == ids[2] else real_access(p, m, **k))
    with pytest.raises(xrun.RunRefused, match="write access"):
        x_phase1._remove_d_plan(gate, root, ids, ids, trash, {})
    monkeypatch.setattr(os, "access", real_access)
    real = tmp_path / "d_real"
    real.mkdir()
    (tmp_path / "d").mkdir()
    os.symlink(real, tmp_path / "d" / "validation")
    with pytest.raises(xrun.RunRefused, match="not a real folder"):
        x_phase1._remove_d_plan(xroot.synthetic_gate(tmp_path / "d"), tmp_path / "d", ids, ids, trash, {})
    assert calls == []


def test_r3_remove_d_approval_time_is_strict(monkeypatch):
    """--approved UTC (DEC11 decision 5): YYYY-MM-DDTHH:MM:SSZ, a real calendar time, not after now."""
    for bad in (None, "", "2026-12-10 12:00:00Z", "2026-12-10T12:00:00", "2026-02-30T12:00:00Z",
                "2026-12-10T12:00:00.5Z", "2999-01-01T00:00:00Z"):
        with pytest.raises(xrun.RunRefused):
            x_phase1._approved_utc(bad)
    assert x_phase1._approved_utc(STAMP) == STAMP


# ------------------------------------------------------------------ exit-report: sarscreen.xexit


def test_r3_checklist_parsers_and_chain_indices():
    from sarscreen import xexit

    assert [n for n, _t in xexit.CHECKLIST] == list(range(1, 22))
    assert xexit.CONFIRMABLE == (2, 3, 17, 20, 21) and xexit.STATUSES == ("met", "not_met", "pending",
                                                                          "needs_confirmation")
    assert xexit.REMOVE_D_ITEMS == tuple(range(1, 19)) and xexit.AFTER_REMOVAL == (19, 20, 21)
    assert xexit.S1_TESTS == (2, 3, 4, 5, 7, 8, 9, 15, 13)
    assert xexit.parse_utc(STAMP) == STAMP
    for bad in ("2026-12-10T12:00Z", "2026-13-10T12:00:00Z", 5, None, "2026-12-10T12:00:00+00:00"):
        with pytest.raises(ValueError):
            xexit.parse_utc(bad)
    text = ("intro\n**25. Code round R1 (record).** Data state: none.\n\n**26. R2 rounds.** text\nmore\n"
            "**27. P1-01.** the data state of entries 13 to 26 is unchanged\n**28. Something else.** data state\n"
            "**29. Code round R3, the exit tools (record).**\nData state: unchanged.\n")
    e = xexit.deviations_entries(text)
    assert sorted(e) == [25, 26, 27, 28, 29]
    assert e[25]["has_data_state"] and not e[26]["has_data_state"] and e[27]["has_data_state"]
    assert xexit.r3_entry(e) == 29 and xexit.r3_entry({28: {"title": "R30 work"}}) is None
    sec = {"events": [{"kind": "verification", "stage": "all", "utc": STAMP}, {"kind": "read_only", "utc": STAMP},
                      {"kind": "exit_report", "utc": STAMP}, {"kind": "verification", "stage": "p1", "utc": STAMP},
                      {"kind": "exit_report", "utc": STAMP}]}
    assert xexit.chain_indices(sec) == {"verification": 0, "read_only": 1, "exit_report": 4}
    sec["events"].append({"kind": "verification", "stage": "all", "utc": STAMP})
    assert xexit.chain_indices(sec) == {"verification": 5, "read_only": None, "exit_report": None}
    assert xexit.free_readings({"a": [{"free_bytes": 5}, {"disk": {"free_bytes": 3}}], "free_bytes": True}) == [5, 3]


def _inputs(**kw):
    from sarscreen import xexit

    base = dict(d=("s1",), section={"events": []}, g0x={})
    base.update(kw)
    return xexit.ExitInputs(**base)


def _status(results, n):
    return next(r.status for r in results if r.item == n)


def test_r3_exit_items_follow_their_evidence():
    """Plan section 7 items through xexit.evaluate: each machine part flips with its evidence, a confirmable item
    waits for its confirmation, items 19 to 21 are pending before the removal of D."""
    from sarscreen import xexit

    r = xexit.evaluate(_inputs())
    assert [x.item for x in r] == list(range(1, 22)) and all(x.status in xexit.STATUSES for x in r)
    assert [_status(r, n) for n in (19, 20, 21)] == ["pending"] * 3
    assert _status(r, 1) == "not_met"
    assert _status(xexit.evaluate(_inputs(freeze_ok=True, frozen_files={"a": False, "b": False})), 1) == "met"
    assert _status(xexit.evaluate(_inputs(freeze_ok=True, frozen_files={"a": False, "b": True})), 1) == "not_met"
    assert _status(r, 2) == "not_met"
    assert _status(xexit.evaluate(_inputs(gate={"real": True})), 2) == "needs_confirmation"
    r2 = xexit.evaluate(_inputs(gate={"real": True}, confirmations={2: STAMP}))
    assert _status(r2, 2) == "met" and next(x for x in r2 if x.item == 2).confirmed_utc == STAMP
    # item 4 reads the open holds the driver passes (xrun.open_holds_of, the logic of _require_no_hold); none passed
    # is not met. A release written before the stop it names does not release it (0 <= stop_index < own index).
    assert _status(r, 4) == "not_met"
    held = {"events": [{"kind": "stop", "reason": "x"}]}
    rel = {"events": [{"kind": "stop", "reason": "x"}, {"kind": "release", "stop_index": 0}]}
    early = {"events": [{"kind": "release", "stop_index": 1}, {"kind": "stop", "reason": "x"}]}
    for sec, want in ((held, "not_met"), (rel, "met"), (early, "not_met"), ({"events": []}, "met")):
        got = xexit.evaluate(_inputs(section=sec, open_holds=tuple(xrun.open_holds_of(sec))))
        assert _status(got, 4) == want, sec
    disk = {"events": [{"kind": "x", "disk": {"free_bytes": 61 * xexit.GiB}}]}
    assert _status(xexit.evaluate(_inputs(section=disk)), 16) == "met"
    disk["events"].append({"kind": "y", "free_bytes": 59 * xexit.GiB})
    assert _status(xexit.evaluate(_inputs(section=disk)), 16) == "not_met"
    assert _status(r, 17) == "needs_confirmation"
    assert _status(xexit.evaluate(_inputs(public_g0x={"labels": {"public": {}}}, confirmations={17: STAMP})),
                   17) == "not_met"
    req = ("tests/test_xrun.py",)
    cases = tuple(("tests/test_xrun.py", f"test_s1_{n}_x", True) for n in xexit.S1_TESTS)
    assert _status(xexit.evaluate(_inputs(testcases=cases, required_files=req)), 18) == "met"
    assert _status(xexit.evaluate(_inputs(testcases=cases[:-1] + (("tests/test_xrun.py", "test_s1_13_x", False),),
                                          required_files=req)), 18) == "not_met"
    assert _status(xexit.evaluate(_inputs(testcases=cases, required_files=())), 18) == "not_met"
    # items 13 and 14 read the final chain
    ver = {"kind": "verification", "stage": "all", "parts": {"p1": {"assembly": {"ok": True}, "stale": {"a": 1}}}}
    sec = {"events": [ver, {"kind": "read_only"}]}
    ok = _inputs(section=sec, chain={"verification": 0, "read_only": 1, "refusals": [], "changed": [],
                                     "writable": []})
    r3 = xexit.evaluate(ok)
    assert _status(r3, 13) == "met" and "accepted as stale" in next(x for x in r3 if x.item == 13).evidence
    assert _status(r3, 14) == "met"
    assert _status(xexit.evaluate(_inputs(section=sec, chain={"verification": 0, "read_only": 1, "refusals": [],
                                                               "changed": [], "writable": []},
                                          sealed_writable=("cache/xview3_quicklooks",))), 14) == "not_met"
    assert _status(xexit.evaluate(_inputs(section=sec, chain={"verification": 0, "read_only": None,
                                                               "refusals": [], "changed": []})), 14) == "not_met"
    assert _status(xexit.evaluate(_inputs(section=sec, chain={"verification": 0, "changed": ["c"],
                                                               "refusals": []})), 13) == "not_met"
    # after the removal: items 19 to 21
    rd = {"kind": "remove_d", "utc": "2026-12-11T10:00:00Z", "approved_utc": "2026-12-11T09:00:00Z",
          "exit_report": {"utc": "2026-12-11T08:00:00Z"}, "n_moved": 1, "moves": [{"scene": "s1"}]}
    after = dict(section={"events": [], "remove_d": rd}, free_bytes=80 * xexit.GiB, phase_two_problems=(),
                 public_g0x={"files": {"label/public": [{"item": 9, "passed": True}],
                                       "shoreline/public": [{"item": 9, "passed": True}]}})
    r4 = xexit.evaluate(_inputs(**after))
    assert [_status(r4, n) for n in (19, 20, 21)] == ["met", "needs_confirmation", "needs_confirmation"]
    r5 = xexit.evaluate(_inputs(**after, confirmations={20: "2026-12-11T11:00:00Z", 21: STAMP}))
    assert [_status(r5, n) for n in (20, 21)] == ["met", "met"]
    early = xexit.evaluate(_inputs(**after, confirmations={20: "2026-12-11T09:30:00Z"}))
    assert _status(early, 20) == "not_met"
    for change in ({"free_bytes": 77 * xexit.GiB}, {"phase_two_problems": ("D is not complete",)},
                   {"d_folders_present": ("s1",)}, {"phase_two_problems": None}):
        assert _status(xexit.evaluate(_inputs(**dict(after, **change), confirmations={20: "2026-12-11T11:00:00Z"})),
                       20) == "not_met", change
    # the S1 (3) boundary: 78.0 GiB met, 77.9 GiB (and one byte less than 78 GiB) not met
    for free, want in ((78 * xexit.GiB, "met"), (int(77.9 * xexit.GiB), "not_met"), (78 * xexit.GiB - 1, "not_met")):
        assert _status(xexit.evaluate(_inputs(**dict(after, free_bytes=free),
                                              confirmations={20: "2026-12-11T11:00:00Z"})), 20) == want, free


def test_r3_exit_report_text_is_ascii_without_paths():
    from sarscreen import xexit

    r = xexit.evaluate(_inputs())
    text = xexit.render(r, {"utc": STAMP, "gate report SHA-256": GATE_A})
    rows = [line for line in text.splitlines() if line[:2] == "| " and line[2:3].isdigit()]
    assert text.isascii() and len(rows) == 21 and "/Users" not in text and "http" not in text
    assert xexit.counts(r)["pending"] == 3


# ------------------------------------------------------------------ discard-core (R2c item 12)


def _scls_log(core: bytes, *, with_store=True):
    log = xrun.Phase1Log()
    for k in x_phase1.SCLS_CHAIN_KEYS:
        log.write_once(k, xrun.make_record(k, n=1))
    if with_store:
        log.append_event(xrun.make_record("scls_core_store", step="score-d2", tag="half", reopened=False,
                                          choice="file", file=xphase1.SCLS_CORE_FILE, file_bytes=len(core),
                                          cores_sha256=_sha(core)))
    p = xrun.scls_tmp_root(None) / xphase1.SCLS_CORE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(core)
    return log, p


def test_r3_discard_core_moves_the_checked_core_file_to_the_trash_with_a_cleanup_record(tmp_path):
    """R2c item 12 (DEC11 decision 2): after a failed move at the end of score-d2 the author moves the temporary
    core file with discard-core: its size and SHA-256 against the store record, then xrun.move_to_trash and one
    scls_cleanup record (step discard-core, what core_file, cause score_d2_move_failed)."""
    log, p = _scls_log(b"core" * 16)
    ctx = NS(args=NS(reason="the move after score-d2 failed (synthetic)"), log=log, gate_sha=GATE_A, env={})
    lines = x_phase1._discard_core(ctx)
    ev = log.read()["events"][-1]
    assert (ev["kind"], ev["step"], ev["what"], ev["tag"], ev["cause"]) == (
        "scls_cleanup", "discard-core", "core_file", "half", "score_d2_move_failed")
    assert ev["bytes"] == 64 and ev["sha256"] == _sha(b"core" * 16) and ev["moved_to"].startswith("Trash/")
    assert ev["reason"] == ctx.args.reason and not p.exists() and lines
    assert (xrun.trash_dir(None) / ev["moved_to"].split("/", 1)[1]).read_bytes() == b"core" * 16
    assert xphase1.core_file_event(log.read()["events"]) is None


def test_r3_discard_core_refusals_and_the_changed_file_stop(tmp_path):
    log, p = _scls_log(b"core" * 16)
    ctx = NS(args=NS(reason=None), log=log, gate_sha=GATE_A, env={})
    with pytest.raises(xrun.RunRefused, match="--reason"):
        x_phase1._discard_core(ctx)
    ctx.args.reason = "r"
    p.write_bytes(b"core" * 15 + b"cora")
    with pytest.raises(xrun.RunStop) as ei:
        x_phase1._discard_core(ctx)
    assert ei.value.record_fields["reason"] == "scls_core_file_changed" and p.exists()
    os.unlink(p)
    with pytest.raises(xrun.RunRefused, match="absent"):
        x_phase1._discard_core(ctx)
    log2 = NS(get=lambda *k: None, read=lambda: {"events": []})
    with pytest.raises(xrun.RunRefused, match="scls_d2_scores"):
        x_phase1._discard_core(NS(args=NS(reason="r"), log=log2, gate_sha=GATE_A, env={}))


def test_r3_discard_core_moves_the_file_back_when_its_record_cannot_be_written(tmp_path):
    """R2c item 12: the scls_cleanup record is written after the move; when it cannot be written the core file is
    renamed back into place (nothing left in the Trash, the store record still without its cleanup record)."""
    log, p = _scls_log(b"core" * 16)

    def broken(rec):
        raise xrun.RunRefused("the log cannot be written (synthetic)")

    ctx = NS(args=NS(reason="r"), log=NS(get=log.get, read=log.read, append_event=broken), gate_sha=GATE_A, env={})
    with pytest.raises(xrun.RunRefused, match="cannot be written"):
        x_phase1._discard_core(ctx)
    assert p.read_bytes() == b"core" * 16
    trash = xrun.trash_dir(None)
    assert not trash.exists() or list(trash.iterdir()) == []
    assert xphase1.core_file_event(log.read()["events"]) is not None


# ------------------------------------------------------------------ read-only and exit-report on the light project


def _light_driver(tmp_path, monkeypatch, **ctx_extra):
    """The light S1 (13) project as the driver sees it: the phase1 section in the (temporary) G0-X log, the roots
    of sarscreen.xrun in the project, _d_state replaced (it reads the data root) and _require_check recorded."""
    import json

    import x_holds

    w = _s113_world(tmp_path, n=20)
    _point_roots(monkeypatch, w.proj)
    path = x_holds.default_log(x_holds.VALIDATION)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"phase1": w.section}), encoding="utf-8")
    checks = []
    monkeypatch.setattr(x_phase1, "_d_state", lambda ctx: None)
    monkeypatch.setattr(x_phase1, "_require_check", lambda ctx, *, sealed_ok=False: checks.append(sealed_ok))
    ctx = NS(args=NS(cmd="read-only", confirmed=None), log=xrun.Phase1Log(), d=list(w.d), gate_sha=GATE_A,
             env={"python": "3.12"}, project=w.proj, **ctx_extra)
    return w, ctx, checks


def _unseal(proj: Path) -> None:
    for dirpath, _dirs, files in os.walk(proj):
        os.chmod(dirpath, 0o755)
        for f in files:
            os.chmod(os.path.join(dirpath, f), 0o644)


def test_r3_read_only_seals_the_listed_caches_and_the_phase1_folders_only(tmp_path, monkeypatch):
    """EXIT-1 (DEC11 decision 4) on the light project: the listed files, the crop tree, the scene folders of D
    and the quicklook folder lose their write bits; cache/xview3, weights/ and the log keep them; an unlisted
    entry is a refusal before any change, a changed cache the stop cache_changed_after_verification."""
    w, ctx, checks = _light_driver(tmp_path, monkeypatch)
    stray = w.proj / "cache" / "xview3" / w.d[0] / "stray.tmp"
    stray.write_bytes(b"x")
    with pytest.raises(xrun.RunRefused, match="stray.tmp is not a listed cache"):
        x_phase1.run_read_only(ctx)
    assert all(os.lstat(w.proj / f).st_mode & 0o222 for f in w.files)
    os.unlink(stray)
    (w.proj / "cache" / "xview3_quicklooks" / ".DS_Store").write_bytes(b"finder")
    try:
        code, _summary = x_phase1.run_read_only(ctx)
        assert code == 0 and checks == [True, True]
        ev = ctx.log.read()["events"][-1]
        assert ev["kind"] == "read_only" and ev["verification"]["index"] == w.index
        assert set(ev["files"]) == set(w.files) and ev["already_read_only"] == 0
        assert ev["tolerated"] == [{"name": "cache/xview3_quicklooks/.DS_Store", "mode": "0644"}]
        assert ev["crops"]["n_files"] == 3 and ev["crops"]["sha256"] == w.folders["cache/xview3_crops"]["sha256"]
        for f in w.files:
            assert not os.lstat(w.proj / f).st_mode & 0o222, f
        for rel in [f"cache/xview3/{s}" for s in w.d] + ["cache/xview3_quicklooks", "cache/xview3_crops",
                                                          "cache/xview3_crops/images/train"]:
            assert not os.lstat(w.proj / rel).st_mode & 0o222, rel
        for rel in ("cache/xview3", "weights"):
            assert os.lstat(w.proj / rel).st_mode & 0o200, rel
        assert os.lstat(w.proj / "cache" / "xview3_quicklooks" / ".DS_Store").st_mode & 0o200
        assert x_phase1.run_read_only(ctx)[0] == 0  # a second seal changes nothing
        n_all = len(ev["files"]) + ev["crops"]["n_files"] + ev["crops"]["n_folders"] + len(ev["folders"])
        assert ev["crops"]["n_folders"] == 6 and ctx.log.read()["events"][-1]["already_read_only"] == n_all
    finally:
        _unseal(w.proj)
    first = sorted(w.files)[0]
    (w.proj / first).write_bytes(b"changed")
    n = len(ctx.log.read()["events"])
    with pytest.raises(xrun.RunStop) as ei:
        x_phase1.run_read_only(ctx)
    assert ei.value.record_fields["reason"] == "cache_changed_after_verification"
    assert len(ctx.log.read()["events"]) == n


def test_r3_exit_report_writes_one_report_file_and_one_record(tmp_path, monkeypatch):
    """EXIT-3 (DEC11 decision 6) on the light project: one report file per run (written once, its SHA-256 in the
    exit_report record), the confirmations recorded and carried forward, items 19 to 21 pending before the
    removal of D; a confirmation of another item, in the future or malformed is a refusal (no file, no record)."""
    from sarscreen import xexit

    frozen = tmp_path / "w_frozen.md"
    w, ctx, checks = _light_driver(tmp_path, monkeypatch, freeze={"ok": True, "files": {"w_frozen.md": {}}},
                                   gate=NS(real=False, record={}, root=tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    frozen.write_bytes(b"frozen")
    os.chmod(frozen, 0o444)
    folder = ctx.log.path.parent
    for bad in (["4=" + STAMP], ["2=2999-01-01T00:00:00Z"], ["2=yesterday"], ["2=" + STAMP, "2=" + STAMP]):
        ctx.args.confirmed = bad
        with pytest.raises(xrun.RunRefused):
            x_phase1.run_exit_report(ctx)
    assert not list(folder.glob("x_phase1_exit_report_*"))
    ctx.args.confirmed = ["2=" + STAMP]
    assert x_phase1.run_exit_report(ctx)[0] == 0 and checks[-1] is True
    ev = ctx.log.read()["events"][-1]
    assert ev["kind"] == "exit_report" and ev["confirmations"] == {"2": STAMP}
    report = folder / ev["report_file"]
    assert report.read_bytes().isascii() and xrun.sha256_file(report) == ev["report_sha256"]
    st = {i["item"]: i["status"] for i in ev["items"]}
    assert [st[n] for n in (19, 20, 21)] == ["pending"] * 3 and st[1] == "met" and st[2] == "not_met"
    assert ev["chain"]["verification"]["index"] == w.index and ev["chain"]["read_only"] is None
    assert ev["n_met"] + ev["n_not_met"] + ev["n_pending"] + ev["n_needs_confirmation"] == 21
    ctx.args.confirmed = None
    monkeypatch.setattr(x_phase1, "EXIT_GATE_FACTS", lambda c: {"real": True, "tests": 9, "junit_sha256": "e" * 64})
    assert x_phase1.run_exit_report(ctx)[0] == 0
    ev2 = ctx.log.read()["events"][-1]
    assert ev2["confirmations"] == {"2": STAMP} and ev2["report_file"] != ev["report_file"]
    assert {i["item"]: i["status"] for i in ev2["items"]}[2] == "met"
    assert len(list(folder.glob("x_phase1_exit_report_*.md"))) == 2
    assert xexit.CONFIRMABLE == (2, 3, 17, 20, 21)


# ------------------------------------------------------------------ review fixes of R3: items 1, 4, 15 and 20, removal


def _freeze() -> dict:
    """A freeze record as xroot.verify_freeze returns it: the name of each hash file under "hash_file", apart from
    the files it lists."""
    return {"ok": True, "hash_file": "ANALYSIS_RULE_v4.sha256", "files": {"w_frozen.md": {}},
            "v3_record": {"hash_file": "ANALYSIS_RULE_v3.sha256", "files": {"w_frozen.md": {}}}}


def _hash_files(proj: Path, *, v4_mode=0o444, v3_mode=0o444) -> None:
    for name, mode in (("ANALYSIS_RULE_v4.sha256", v4_mode), ("ANALYSIS_RULE_v3.sha256", v3_mode),
                       ("w_frozen.md", 0o444)):
        p = proj / name
        if not p.exists():
            p.write_bytes(name.encode("ascii"))
        os.chmod(p, mode)


def _not_met_of(refusal: Exception) -> list:
    """The item numbers of remove-d's "exit items [...] are not met" problem ([] if the refusal has none)."""
    import re

    m = re.search(r"exit items (\[[0-9, ]*\]) are not met", str(refusal))
    return ast.literal_eval(m.group(1)) if m else []


def test_r3_exit_item_1_checks_both_hash_files_and_remove_d_refuses_while_one_has_a_write_bit(tmp_path,
                                                                                             monkeypatch):
    """EXIT-3 item 1 (design): every file listed in ANALYSIS_RULE_v4.sha256 and ANALYSIS_RULE_v3.sha256, plus both
    hash files, has no write bit. xroot.verify_freeze names each hash file under "hash_file", apart from its "files":
    a hash file with a write bit makes item 1 not met, and remove-d (items 1 to 18 met in the approved report)
    refuses naming item 1; with every frozen file read-only item 1 is met and drops out of the refusal."""
    from sarscreen import xexit

    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(),
                                    gate=NS(real=False, record={}, root=tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    _hash_files(tmp_path, v4_mode=0o644)
    assert x_phase1._frozen_files(ctx) == {"ANALYSIS_RULE_v3.sha256": False, "ANALYSIS_RULE_v4.sha256": True,
                                           "w_frozen.md": False}
    try:
        assert x_phase1.run_read_only(ctx)[0] == 0
        for v4_mode, v3_mode, writable in ((0o644, 0o444, "ANALYSIS_RULE_v4.sha256"),
                                           (0o444, 0o664, "ANALYSIS_RULE_v3.sha256"), (0o444, 0o444, None)):
            _hash_files(tmp_path, v4_mode=v4_mode, v3_mode=v3_mode)
            ctx.args.cmd, ctx.args.confirmed = "exit-report", None
            assert x_phase1.run_exit_report(ctx)[0] == 0
            item1 = ctx.log.read()["events"][-1]["items"][0]
            ctx.args.cmd, ctx.args.approved = "remove-d", xexit.utc_now()
            with pytest.raises(xrun.RunRefused) as ei:
                x_phase1.run_remove_d(ctx)
            not_met = _not_met_of(ei.value)
            assert item1["item"] == 1 and not_met, str(ei.value)
            if writable:
                assert item1["status"] == "not_met" and writable in item1["evidence"] and 1 in not_met
            else:
                assert item1["status"] == "met" and 1 not in not_met
    finally:
        _unseal(w.proj)
        _hash_files(tmp_path, v4_mode=0o644, v3_mode=0o644)


def test_r3_remove_d_stops_on_a_cache_changed_after_the_verification(tmp_path, monkeypatch):
    """EXIT-2 step (5) (design test test_remove_d_stops_on_a_cache_changed_after_the_final_verification, light form):
    after the seal and an exit report, a sealed cache given its write bit back and changed is the stop
    cache_changed_after_verification, reported before the refusals (R1); nothing is renamed and no remove_d record
    is written."""
    from sarscreen import xexit

    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(),
                                    gate=xroot.synthetic_gate(tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    _hash_files(tmp_path)
    renames = _rename_spy(monkeypatch)
    try:
        assert x_phase1.run_read_only(ctx)[0] == 0
        ctx.args.cmd, ctx.args.confirmed = "exit-report", None
        assert x_phase1.run_exit_report(ctx)[0] == 0
        first = w.proj / sorted(w.files)[0]
        os.chmod(first, 0o644)
        first.write_bytes(b"changed after the verification")
        ctx.args.cmd, ctx.args.approved = "remove-d", xexit.utc_now()
        n = len(ctx.log.read()["events"])
        with pytest.raises(xrun.RunStop) as ei:
            x_phase1.run_remove_d(ctx)
        assert ei.value.record_fields["reason"] == "cache_changed_after_verification"
        assert renames == [] and ctx.log.get("remove_d") is None and len(ctx.log.read()["events"]) == n
    finally:
        _unseal(w.proj)
        _hash_files(tmp_path, v4_mode=0o644, v3_mode=0o644)


def test_r3_exit_report_runs_with_an_open_hold_and_reports_item_4(tmp_path, monkeypatch):
    """EXIT-3 design test: exit-report is hold-free (it reports item 4). With an open stop record it exits 0, item 4
    is not met and names the event index, and remove-d and read-only refuse. Item 4 reads the holds through
    xrun.open_holds_of, as _require_no_hold does: a release record written before the stop it names does not
    release it."""
    from sarscreen import xexit

    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(),
                                    gate=NS(real=False, record={}, root=tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    _hash_files(tmp_path)
    log = ctx.log
    log.append_event(xrun.make_record("stop", step="c2x", reason="verification_failed"))
    n = len(log.read()["events"]) - 1
    ctx.args.cmd = "exit-report"
    assert x_phase1.run_exit_report(ctx)[0] == 0
    item4 = log.read()["events"][-1]["items"][3]
    assert item4["item"] == 4 and item4["status"] == "not_met" and f"phase1 event {n}" in item4["evidence"]
    ctx.args.approved = xexit.utc_now()
    for run in (x_phase1.run_remove_d, x_phase1.run_read_only):
        with pytest.raises(xrun.RunRefused, match="open driver hold"):
            run(ctx)
    log.release(n, reason="r", fix="f")
    assert x_phase1.run_exit_report(ctx)[0] == 0
    assert log.read()["events"][-1]["items"][3]["status"] == "met"
    k = len(log.read()["events"])
    log.append_event(xrun.make_record("release", stop_index=k + 1, reason="r", fix="f"))
    log.append_event(xrun.make_record("stop", step="c2x", reason="verification_failed"))
    assert [h["index"] for h in log.open_holds()] == [k + 1]
    assert x_phase1.run_exit_report(ctx)[0] == 0
    item4 = log.read()["events"][-1]["items"][3]
    assert item4["status"] == "not_met" and f"phase1 event {k + 1}" in item4["evidence"]
    with pytest.raises(xrun.RunRefused, match="open driver hold"):
        x_phase1.run_remove_d(ctx)


def test_r3_exit_report_after_the_removal_checks_items_19_to_21_and_the_78_gib_boundary(tmp_path, monkeypatch):
    """EXIT-3 design test, light form (the world form in tests/test_x_scls_verify.py runs after the merge with the
    phase-2 check of scripts/x_download.py; here that check is a stub). With a remove_d record item 19 reads the
    approval, item 20 the D folders (gate.check, then os.path.lexists), the free disk of the cache root against the
    S1 (3) constant of the downloader (78.0 GiB met, 77.9 GiB not) and the phase-2 start check, called with the
    project of the caches; item 21 reads the public item 9 records. --confirmed 20 is refused before the removal
    and when it is earlier than the removal (no file, no record). The driver passes the pins of rule section 15 and
    the open holds to sarscreen.xexit."""
    import json

    import x_download
    import x_draw
    import x_holds
    from sarscreen import rule_v3, xexit

    gate = xroot.synthetic_gate(tmp_path / "data")
    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(), gate=gate, g0x={}, rule_check={})
    ctx.project = tmp_path
    _hash_files(tmp_path)
    log, folder = ctx.log, ctx.log.path.parent
    ctx.args.cmd = "exit-report"
    ctx.args.confirmed = ["20=" + xexit.utc_now()]
    with pytest.raises(xrun.RunRefused, match="--confirmed 20"):
        x_phase1.run_exit_report(ctx)
    assert not list(folder.glob("x_phase1_exit_report_*")) and "events" in log.read()
    n0 = len(log.read()["events"])
    log.write_once("remove_d", xrun.make_record(
        "remove_d", tool=x_phase1.TOOL, approved_utc=STAMP,
        exit_report={"index": 7, "utc": STAMP, "report_sha256": "e" * 64},
        moves=[{"scene": s, "d_index": i, "from": f"validation/{s}", "to": f"Trash/x_phase1_removed_d_{s}_x"}
               for i, s in enumerate(w.d)], n_moved=len(w.d)))
    pub = x_holds.default_log(x_holds.PUBLIC)
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps({"g0x": {"files": {"label/public": [{"item": 9, "passed": True}],
                                                 "shoreline/public": [{"item": 9, "passed": True}]}}}),
                   encoding="utf-8")
    calls, seen = [], []
    monkeypatch.setattr(x_draw, "read_frozen_manifest", lambda project, rc: ({"scenes": [{"scene_id": "m1"}]},
                                                                             "a" * 64, None))
    monkeypatch.setattr(x_phase1, "_read_draw", lambda project: ({}, "b" * 64))
    monkeypatch.setattr(x_download, "checked_draw", lambda *a: {"checked": True})

    def phase_two(dest, expected, mrecs, **kw):
        calls.append((dest, expected, sorted(mrecs), kw))
        return []

    monkeypatch.setattr(x_download, "_phase_two_problems", phase_two)
    real_evaluate = xexit.evaluate
    monkeypatch.setattr(xexit, "evaluate", lambda inp: seen.append(inp) or real_evaluate(inp))

    def report(free_gib, *confirmed):
        monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(free_gib * xexit.GiB))
        ctx.args.confirmed = list(confirmed) or None
        assert x_phase1.run_exit_report(ctx)[0] == 0
        return {i["item"]: i for i in log.read()["events"][-1]["items"]}

    ctx.args.confirmed = ["20=2026-01-01T00:00:00Z"]
    with pytest.raises(xrun.RunRefused, match="earlier than the removal"):
        x_phase1.run_exit_report(ctx)
    assert not list(folder.glob("x_phase1_exit_report_*")) and len(log.read()["events"]) == n0
    now = xexit.utc_now()
    it = report(77.9, "20=" + now, "21=" + now)
    assert [it[k]["status"] for k in (19, 20, 21)] == ["met", "not_met", "met"]
    assert "77.900 GiB" in it[20]["evidence"]
    it = report(78.0)  # the confirmations are carried forward
    assert [it[k]["status"] for k in (19, 20, 21)] == ["met", "met", "met"]
    assert log.read()["events"][-1]["confirmations"] == {"20": now, "21": now}
    # the reader names the backbone files of the writer's hook (S1 (13): one source of truth for both sides)
    assert calls and all(c[0] == gate.root and c[1] == {"checked": True} and c[2] == ["m1"]
                         and c[3] == {"project": w.proj, "backbone_names": tuple(x_phase1.SCLS_BACKBONE_NAMES)}
                         for c in calls)
    inp = seen[-1]
    assert inp.software == dict(rule_v3.SOFTWARE) and inp.version_matches is xrun._version_matches
    assert inp.open_holds == tuple(xrun.open_holds_of(inp.section)) and inp.phase_two_free_bytes == 78 * xexit.GiB
    monkeypatch.setattr(x_download, "PHASE2_START_FREE_BYTES", 79 * xexit.GiB, raising=False)
    assert report(78.0)[20]["status"] == "not_met"  # the S1 (3) constant of the downloader is the threshold
    monkeypatch.setattr(x_download, "PHASE2_START_FREE_BYTES", 78 * xexit.GiB, raising=False)
    (tmp_path / "data" / "validation" / w.d[0]).mkdir(parents=True)
    it = report(78.0)
    assert it[20]["status"] == "not_met" and w.d[0] in it[20]["evidence"]


def test_r3_after_the_removal_the_cache_writers_refuse_and_the_sealed_callers_pass(monkeypatch):
    """EXIT-2 (design): after the remove_d record pass-a, c2x, pass-b, g1 and discard-core refuse through the
    read-only check of _require_check (exit 2, no record; remove-d needs a read_only record, so the seal comes
    first), while the callers with sealed_ok=True (verify, read-only, exit-report, remove-d) pass it. exit-report
    after the removal runs in the test above; check and verify after it in the world test of
    tests/test_x_scls_verify.py."""
    ev = [{"kind": "verification", "stage": "all"}, {"kind": "read_only"}, {"kind": "exit_report"},
          {"kind": "remove_d_move", "scene": D20[0]}]
    removed = {"remove_d": {"kind": "remove_d", "n_moved": 20}}
    monkeypatch.setattr(x_phase1, "_d_state", lambda ctx: None)
    for run in (x_phase1.run_pass_a, x_phase1.run_c2x, x_phase1.run_pass_b, x_phase1.run_g1,
                x_phase1.run_discard_core):
        with pytest.raises(xrun.RunRefused, match=r"the caches are read-only since phase1 event 1 \(P1-24"):
            run(_check_ctx(ev, extra=removed))
    assert x_phase1._require_check(_check_ctx(ev, extra=removed), sealed_ok=True) is None


def test_r3_exit_item_15_compares_every_environment_with_the_rule_pins():
    """EXIT-3 item 15 (design): every record carrying an environment has pins equal to rule_v3.SOFTWARE (each
    installed version through xrun._version_matches), the macOS build of section 8.9 and the seeds of this run
    (the constants of rule section 15). A pin-compatible build other than this run's (an opencv wheel build
    number) still meets the item and is listed in the evidence."""
    from sarscreen import rule_v3, xexit

    sw = dict(rule_v3.SOFTWARE)

    def env(**inst):
        installed = {p: {f"{p}-dist": v} for p, v in sw.items()}
        installed["opencv"] = {"opencv-python": sw["opencv"] + ".92"}
        for p, v in inst.items():
            installed[p] = v if isinstance(v, dict) else {f"{p}-dist": v}
        return {"pins": {"ok": True, "pins": dict(sw), "installed": installed}, "macos": {"matches_s8_9": True},
                "seeds": {"draw": 1, "splits": 2}}

    def item15(*records, **kw):
        sec = {"events": [{"kind": "x", "environment": e} for e in records]}
        args = dict(section=sec, expected_env=env(), software=sw, version_matches=xrun._version_matches)
        args.update(kw)
        return next(r for r in xexit.evaluate(_inputs(**args)) if r.item == 15)

    assert item15(env(), env()).status == "met"
    other = item15(env(), env(opencv={"opencv-python": sw["opencv"] + ".93"}))
    assert other.status == "met" and "within the pins" in other.evidence
    pins_other = dict(env()["pins"], pins=dict(sw, numpy="0.0.1"))
    bad = [env(torch=sw["torch"] + "+cpu"), env(numpy={"numpy": sw["numpy"], "numpy-copy": sw["numpy"]}),
           env(opencv={"opencv-python": sw["opencv"] + "rc1"}), env(scipy={}), dict(env(), seeds={"draw": 9}),
           dict(env(), macos={"matches_s8_9": False}), dict(env(), pins=pins_other),
           dict(env(), pins=dict(env()["pins"], ok=False))]
    for e in bad:
        r = item15(env(), e)
        assert r.status == "not_met" and "1 of 2 records" in r.evidence, e
    assert item15().status == "not_met"  # no record carries an environment
    assert item15(env(), software={}).status == "not_met"
    assert item15(env(), version_matches=None).status == "not_met"  # exact versions by default: the opencv build
    assert item15(env(), expected_env=dict(env(), macos={"matches_s8_9": False})).status == "not_met"


# ------------------------------------------------------------------ fixes after the merge of R3 (merged-tree review)


def test_r3_the_driver_maps_the_real_project_refusal_of_the_cache_check_to_a_refusal(tmp_path, monkeypatch):
    """x_cachelist.RealProjectRefused (the test rail of the S1 (13) cache check, a PermissionError) is a refusal of
    the driver as it is of the downloader: exit 2 and no record, never an internal error with its record."""
    def refuse(*a, **k):
        raise cl.RealProjectRefused("the cache check names the project folder, which no test may read")

    monkeypatch.setattr(x_phase1, "_preflight", refuse)
    with pytest.raises(xrun.RunRefused, match="project folder"):
        x_phase1._body(NS(cmd="exit-report"), tmp_path, xrun.Phase1Log())
    assert x_phase1.main(["exit-report"], project=tmp_path) == xrun.EXIT_REFUSED
    assert not (xrun.Phase1Log().read().get("events") or [])


def test_r3_discard_core_moves_the_file_back_across_volumes_when_its_record_cannot_be_written(tmp_path,
                                                                                              monkeypatch):
    """R2c item 12, another volume: xrun.move_to_trash falls back to shutil.move when os.rename gives EXDEV, and so
    does the move back after an scls_cleanup record that cannot be written. The core file is back in place, the
    Trash holds nothing, and the error of the record is raised (not the EXDEV of a rename)."""
    log, p = _scls_log(b"core" * 16)
    renames = []

    def exdev(a, b, *args, **kw):
        renames.append((Path(a).name, Path(b).name))
        raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))

    def broken(rec):
        raise xrun.RunRefused("the log cannot be written (synthetic)")

    ctx = NS(args=NS(reason="r"), log=NS(get=log.get, read=log.read, append_event=broken), gate_sha=GATE_A, env={})
    with monkeypatch.context() as m:
        m.setattr(os, "rename", exdev)
        with pytest.raises(xrun.RunRefused, match="cannot be written"):
            x_phase1._discard_core(ctx)
    assert len(renames) >= 2 and p.read_bytes() == b"core" * 16
    trash = xrun.trash_dir(None)
    assert not trash.exists() or list(trash.iterdir()) == []
    assert xphase1.core_file_event(log.read()["events"]) is not None


def _discard_core_with_its_place_taken(monkeypatch, take):
    """R2c item 12: discard-core with an scls_cleanup record that cannot be written, where ``take(p)`` puts an entry
    in the core file's place p before the record fails. Checks that the move back never goes over that entry: the
    core file stays in the (test) Trash with its bytes, the record's error gets a note that names the Trash
    location, and that error is raised; no scls_cleanup record is written. Returns p, for the checks on the entry."""
    log, p = _scls_log(b"core" * 16)
    n = len(log.read()["events"])
    err = xrun.RunRefused("the log cannot be written (synthetic)")

    def broken(rec):
        take(p)  # an entry takes the core file's place before the record fails
        raise err

    ctx = NS(args=NS(reason="r"), log=NS(get=log.get, read=log.read, append_event=broken), gate_sha=GATE_A, env={})
    with monkeypatch.context() as m:
        hits = _block_real_trash(m)
        with pytest.raises(xrun.RunRefused) as ei:
            x_phase1._discard_core(ctx)
    assert hits == [] and ei.value is err
    left = sorted(xrun.trash_dir(None).iterdir())
    assert len(left) == 1 and left[0].name.startswith("x_phase1_superseded_scls_cores_")
    assert left[0].read_bytes() == b"core" * 16
    assert getattr(ei.value, "__notes__", []) == [f"the core file stays in the Trash (Trash/{left[0].name}): "
                                                  f"{x_phase1.CORE_FILE_REL} exists again"]
    events = log.read()["events"]
    assert len(events) == n and not [e for e in events if e.get("kind") == xphase1.SCLS_CLEANUP_KIND]
    assert xphase1.core_file_event(events) is not None
    return p


def test_r3_discard_core_leaves_the_file_in_the_trash_when_its_place_is_taken(tmp_path, monkeypatch):
    """R2c item 12: when the scls_cleanup record cannot be written and a file is in the core file's place again,
    the move back never goes over it. The file is untouched, the core file stays in the (test) Trash with its
    bytes, the record's error gets a note that names the Trash location, and that error is raised; no
    scls_cleanup record is written."""
    p = _discard_core_with_its_place_taken(monkeypatch, lambda q: q.write_bytes(b"another entry"))
    assert p.read_bytes() == b"another entry"


def test_r3_discard_core_never_moves_the_file_back_over_a_dangling_link(tmp_path, monkeypatch):
    """R2c item 12: as test_r3_discard_core_leaves_the_file_in_the_trash_when_its_place_is_taken with a link that
    points nowhere in the core file's place. Such a link is an entry too (os.path.lexists, not os.path.exists),
    so the move back never replaces it: the link is untouched and the core file stays in the (test) Trash."""
    p = _discard_core_with_its_place_taken(monkeypatch, lambda q: os.symlink("nowhere", q))
    assert os.path.islink(p) and os.readlink(p) == "nowhere" and not os.path.exists(p)


def _discard_core_with_a_failed_move_back(monkeypatch, code):
    """R2c item 12: discard-core with an scls_cleanup record that cannot be written, where the move back out of the
    (test) Trash fails with OSError(code), code not EXDEV. Checks that no shutil.move is tried and the core file
    stays in the Trash with its bytes; the failure is a note (with the errno name of code) on the record's error,
    and that error is raised (never the OSError of the move back); no scls_cleanup record is written."""
    import shutil

    log, p = _scls_log(b"core" * 16)
    n = len(log.read()["events"])
    err = xrun.RunRefused("the log cannot be written (synthetic)")
    trash = xrun.trash_dir(None)
    calls = []

    def broken(rec):
        raise err

    ctx = NS(args=NS(reason="r"), log=NS(get=log.get, read=log.read, append_event=broken), gate_sha=GATE_A, env={})
    with monkeypatch.context() as m:
        hits = _block_real_trash(m)
        rename, move = os.rename, shutil.move  # the blocking spies of _block_real_trash

        def refuse_back(a, b, *args, **kw):
            calls.append(("rename", Path(a).name, Path(b).name))
            if Path(a).parent == trash:  # the move back out of the Trash
                raise OSError(code, os.strerror(code))
            return rename(a, b, *args, **kw)

        def record_move(*a, **k):
            calls.append(("move",) + a)
            return move(*a, **k)

        m.setattr(os, "rename", refuse_back)
        m.setattr(shutil, "move", record_move)
        with pytest.raises(xrun.RunRefused) as ei:
            x_phase1._discard_core(ctx)
    assert hits == [] and ei.value is err
    assert not os.path.lexists(p)
    left = sorted(trash.iterdir())
    assert len(left) == 1 and left[0].read_bytes() == b"core" * 16
    assert calls == [("rename", xphase1.SCLS_CORE_FILE, left[0].name),
                     ("rename", left[0].name, xphase1.SCLS_CORE_FILE)]
    assert getattr(ei.value, "__notes__", []) == ["the core file could not be moved back from the Trash "
                                                  f"(Trash/{left[0].name}): {errno.errorcode[code]}"]
    events = log.read()["events"]
    assert len(events) == n and not [e for e in events if e.get("kind") == xphase1.SCLS_CLEANUP_KIND]
    assert xphase1.core_file_event(events) is not None


def test_r3_discard_core_notes_a_failed_move_back(tmp_path, monkeypatch):
    """R2c item 12: when the scls_cleanup record cannot be written and the move back fails with an error that is
    not EXDEV (EACCES here, which Python raises as a PermissionError), no shutil.move is tried and the core file
    stays in the (test) Trash. The failure is a note on the record's error, and that error is raised (never the
    OSError of the move back); no scls_cleanup record is written."""
    _discard_core_with_a_failed_move_back(monkeypatch, errno.EACCES)


def test_r3_discard_core_notes_a_failed_move_back_with_a_plain_os_error(tmp_path, monkeypatch):
    """R2c item 12: as test_r3_discard_core_notes_a_failed_move_back with EIO, which Python raises as a plain
    OSError (no subclass such as PermissionError or FileNotFoundError). Every OSError of the move back is a note
    on the record's error, so an except clause narrowed to a subclass of OSError fails here."""
    assert type(OSError(errno.EIO, os.strerror(errno.EIO))) is OSError
    _discard_core_with_a_failed_move_back(monkeypatch, errno.EIO)


def _accepted_world():
    """Learning records whose A7 provenance names the producing modules of their kind at hash "1"*64, and the
    current hashes with the first detector-weights module changed to "2"*64."""
    old, new = "1" * 64, "2" * 64
    m0 = xrun.LEARNING_PRODUCERS["detector_weights"][0]
    current = {m: old for files in xrun.LEARNING_PRODUCERS.values() for m in files}
    current[m0] = new

    def prov(kind):
        return {"kind": kind, "modules": {m: old for m in xrun.LEARNING_PRODUCERS[kind]}}

    records = {"crops": {"kind": "crops", "provenance": prov("crop_store")},
               "detector_training": {"kind": "detector_training", "provenance": prov("detector_weights")},
               "g2": {"kind": "g2", "passed": True, "cache": {"provenance": prov("g2_detections")}}}
    reason = {"old_sha256": old, "new_sha256": new, "reason": "a comment changed (synthetic)"}
    return m0, current, records, reason


def test_r3_learning_caches_accepted_as_stale_are_listed_by_verify(monkeypatch):
    """DEC11 decision 6 (exit item 13 lists the caches accepted as stale): xphase1.learning_a7_accepted lists, by
    record key, the producing modules that changed with a logged reason covering the kind (stale_check "accepted");
    a reason for another kind lists nothing (learning_a7_refused reports it). verify_learning returns that map as
    "stale", and the driver writes it into the learning part of the verification record."""
    m0, current, records, reason = _accepted_world()
    covers = {m0: [dict(reason, kinds=["detector_weights"])]}
    assert xphase1.learning_a7_accepted(records, current, covers) == {"phase1.detector_training": [m0]}
    every = {m0: [reason]}  # an entry without kinds covers every kind
    want = {f"phase1.{k}": [m0] for k, kind in (("crops", "crop_store"), ("detector_training", "detector_weights"),
                                                ("g2", "g2_detections")) if m0 in xrun.LEARNING_PRODUCERS[kind]}
    assert xphase1.learning_a7_accepted(records, current, every) == want
    other = {m0: [dict(reason, kinds=["crop_store"])]}
    assert "phase1.detector_training" not in xphase1.learning_a7_accepted(records, current, other)
    assert xphase1.learning_a7_refused(records["detector_training"]["provenance"], "detector_weights", current,
                                       other) == [m0]
    assert xphase1.learning_a7_accepted(records, current, None) == {}
    bad = dict(records, detector_training={"provenance": {"kind": "detector_weights", "modules": {m0: "1" * 64}}})
    assert "phase1.detector_training" not in xphase1.learning_a7_accepted(bad, current, every)
    res = xphase1.verify_learning((), None, d_order=D20, records=records, load_model=None, n_classes=1, crop_px=800,
                                  current_modules=current, reasons=covers)
    assert res["stale"] == {"phase1.detector_training": [m0]}
    # the driver: the map of verify_learning is the field "stale" of the learning part
    stub = {"ok": True, "problems": [], "files": {}, "records": {}, "stale": {"phase1.detector_training": [m0]},
            "validation_crops": {"n": 0, "val_list_sha256": None}}
    monkeypatch.setattr(xphase1, "verify_learning", lambda entries, reader, **kw: dict(stub))
    monkeypatch.setattr(x_phase1, "_cache_records", lambda ctx: {})
    ctx = NS(log=SecLog({"events": []}), d=list(D20))
    _res, fields, _line = x_phase1._learning_result(ctx, {}, False, ("R2a",))
    assert fields["stale"] == {"phase1.detector_training": [m0]}


def test_r3_exit_item_13_lists_the_learning_caches_accepted_as_stale():
    """DEC11 decision 6: item 13 counts caches accepted as stale as met and lists them, the R1 caches of part p1
    and the learning records of part learning together; "no stale cache" only when neither part names one."""
    from sarscreen import xexit

    m0 = xrun.LEARNING_PRODUCERS["detector_weights"][0]
    ver = {"kind": "verification", "stage": "all",
           "parts": {"p1": {"assembly": {"ok": True}, "stale": {}},
                     "learning": {"ok": True, "stale": {"phase1.detector_training": [m0]}}}}
    chain = {"verification": 0, "refusals": [], "changed": []}

    def item13():
        return next(r for r in xexit.evaluate(_inputs(section={"events": [ver]}, chain=chain)) if r.item == 13)

    r = item13()
    assert r.status == "met" and "1 cache(s) accepted as stale" in r.evidence
    assert "phase1.detector_training" in r.evidence and "no stale cache" not in r.evidence
    ver["parts"]["p1"]["stale"] = {"cache/xview3/s1/groups.npz": ["src/sarscreen/xcfar.py"]}
    r = item13()
    assert r.status == "met" and "2 cache(s) accepted as stale" in r.evidence
    assert "cache/xview3/s1/groups.npz" in r.evidence and "phase1.detector_training" in r.evidence
    ver["parts"]["p1"]["stale"], ver["parts"]["learning"]["stale"] = {}, {}
    assert item13().status == "met" and "no stale cache" in item13().evidence


def _met_report(ctx) -> dict:
    """An exit report written by the driver, then items 1 to 18 set to met in its record (a log edit that stands
    for a project on which every item holds; the report file and its SHA-256 stay as written)."""
    import json

    from sarscreen import xexit

    ctx.args.cmd, ctx.args.confirmed = "exit-report", None
    assert x_phase1.run_exit_report(ctx)[0] == 0
    data = json.loads(ctx.log.path.read_text(encoding="utf-8"))
    rec = next(e for e in reversed(data["phase1"]["events"]) if e.get("kind") == "exit_report")
    for it in rec["items"]:
        if it["item"] in xexit.REMOVE_D_ITEMS:
            it["status"] = "met"
    ctx.log.path.write_text(json.dumps(data), encoding="utf-8")
    return rec


class _ReachedPlan(Exception):
    """remove-d passed every refusal before the folder plan."""


@pytest.mark.parametrize("what", ["scene_folder", "quicklook_folder", "crop_file", "listed_file"])
def test_r3_remove_d_refuses_while_a_sealed_entry_has_its_write_bit_back(tmp_path, monkeypatch, what):
    """DEC11 decision 5 (i): remove-d moves nothing unless the caches are still read-only. After the seal and an
    exit report with items 1 to 18 met, the run passes every refusal (it reaches the folder plan); a write bit put
    back on a sealed scene folder, the quicklook folder, a file of the crop tree or a listed cache file is then a
    refusal naming it: no rename, no remove_d record, no event."""
    from sarscreen import xexit

    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(),
                                    gate=xroot.synthetic_gate(tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    _hash_files(tmp_path)
    renames = _rename_spy(monkeypatch)

    def plan(*a, **k):
        raise _ReachedPlan()

    monkeypatch.setattr(x_phase1, "_remove_d_plan", plan)
    ctx.order = list(w.d)
    rel = {"scene_folder": f"cache/xview3/{w.d[0]}", "quicklook_folder": "cache/xview3_quicklooks",
           "crop_file": "cache/xview3_crops/labels/train/a.txt",
           "listed_file": next(f for f in sorted(w.files) if f.startswith("cache/xview3/"))}[what]
    target = w.proj / rel
    try:
        assert x_phase1.run_read_only(ctx)[0] == 0
        _met_report(ctx)
        ctx.args.cmd, ctx.args.approved = "remove-d", xexit.utc_now()
        with pytest.raises(_ReachedPlan):
            x_phase1.run_remove_d(ctx)
        assert not os.lstat(target).st_mode & 0o222
        os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | stat.S_IWUSR)
        n = len(ctx.log.read()["events"])
        with pytest.raises(xrun.RunRefused) as ei:
            x_phase1.run_remove_d(ctx)
        text = str(ei.value)
        assert text.startswith("remove-d refused (1 problem(s)): ") and rel in text, text
        assert "has a write bit" in text or "still writable" in text
        assert renames == [] and ctx.log.get("remove_d") is None and len(ctx.log.read()["events"]) == n
    finally:
        _unseal(w.proj)
        _hash_files(tmp_path, v4_mode=0o644, v3_mode=0o644)


def test_r3_read_only_failed_is_a_stop_that_restores_nothing(tmp_path, monkeypatch):
    """P1-24, the stop read_only_failed (section 19.5): a mode change that fails part way is a stop naming the
    entry with the counts done and left; the entries already sealed stay sealed and no read_only record is
    written."""
    w, ctx, _checks = _light_driver(tmp_path, monkeypatch)
    listed = [e.path for e in cl.list_entries(w.args, backbone_names=w.names) if e.form == "file"]
    real = xrun.make_read_only
    done = []

    def flaky(p, *, what):
        if len(done) == 3:
            raise PermissionError(errno.EPERM, "synthetic")
        done.append(Path(p))
        return real(p, what=what)

    monkeypatch.setattr(xrun, "make_read_only", flaky)
    n = len(ctx.log.read()["events"])
    try:
        with pytest.raises(xrun.RunStop) as ei:
            x_phase1.run_read_only(ctx)
        rf = ei.value.record_fields
        assert (rf["reason"], rf["name"], rf["n_done"]) == ("read_only_failed", listed[3], 3)
        assert rf["n_left"] == len(listed) + 3 + 6 + 21 - 3  # listed files, 3 crop files, 6 crop and 21 folders
        assert len(done) == 3 and all(not os.lstat(p).st_mode & 0o222 for p in done)
        assert os.lstat(w.proj / listed[3]).st_mode & 0o200
        assert len(ctx.log.read()["events"]) == n
    finally:
        _unseal(w.proj)


def _block_real_trash(mp) -> list:
    """Blocking spies: a file call on a path in the user's real Trash fails the test before it is made (os.lstat,
    os.stat, os.mkdir, os.makedirs, os.rename, os.replace, os.scandir, os.listdir, os.chmod, os.unlink, os.rmdir,
    shutil.move and the RENAME hook of x_phase1). Returns the list of blocked calls."""
    import shutil

    hits = []
    root = os.path.normpath(os.fspath(xrun.REAL_TRASH)).casefold()

    def under(x) -> bool:
        if not isinstance(x, (str, bytes, os.PathLike)):
            return False
        s = os.path.normpath(os.path.abspath(os.path.expanduser(os.fsdecode(os.fspath(x))))).casefold()
        return s == root or s.startswith(root + os.sep)

    def block(owner, name):
        real = getattr(owner, name)

        def f(*a, **k):
            if any(under(x) for x in a[:2]):
                hits.append((name, [os.fsdecode(os.fspath(x)) for x in a[:2] if under(x)]))
                raise AssertionError(f"{name} reached the real Trash")
            return real(*a, **k)
        mp.setattr(owner, name, f)

    for name in ("lstat", "stat", "mkdir", "makedirs", "rename", "replace", "scandir", "listdir", "chmod", "unlink",
                 "rmdir"):
        block(os, name)
    block(shutil, "move")
    block(x_phase1, "RENAME")
    return hits


def test_r3_remove_d_never_reaches_the_real_trash_in_tests(tmp_path, monkeypatch):
    """Design test (EXIT-2): with the Trash default put back to the user's own Trash (as if the conftest
    redirection were lost), remove-d after a passing chain and _remove_d_moves given that Trash directly refuse
    (xrun.ProjectPathRefused, which the driver maps to exit 2) before any file call on it; nothing is moved."""
    from sarscreen import xexit

    w, ctx, _checks = _light_driver(tmp_path, monkeypatch, freeze=_freeze(),
                                    gate=xroot.synthetic_gate(tmp_path / "data"), g0x={})
    ctx.project = tmp_path
    ctx.order = list(w.d)
    _hash_files(tmp_path)
    for s in w.d:
        (tmp_path / "data" / "validation" / s).mkdir(parents=True)
    todo = [(0, w.d[0], tmp_path / "data" / "validation" / w.d[0])]
    try:
        assert x_phase1.run_read_only(ctx)[0] == 0
        _met_report(ctx)
        ctx.args.cmd, ctx.args.approved = "remove-d", xexit.utc_now()
        with monkeypatch.context() as m:
            hits = _block_real_trash(m)
            m.setattr(xrun, "DEFAULT_TRASH", xrun.REAL_TRASH)
            with pytest.raises(xrun.ProjectPathRefused):
                x_phase1.run_remove_d(ctx)
            with pytest.raises(xrun.ProjectPathRefused):
                x_phase1._remove_d_moves(ctx.log, todo, xrun.REAL_TRASH, gate_sha=GATE_A, env={})
        assert hits == []
        assert all((tmp_path / "data" / "validation" / s).is_dir() for s in w.d)
        assert ctx.log.get("remove_d") is None
        assert not [e for e in ctx.log.read()["events"] if e.get("kind") == "remove_d_move"]
    finally:
        _unseal(w.proj)
        _hash_files(tmp_path, v4_mode=0o644, v3_mode=0o644)


def test_r3_discard_core_never_reaches_the_real_trash_in_tests(tmp_path, monkeypatch):
    """Design test (EXIT-2), discard-core: with the Trash default put back to the user's own Trash, the move of the
    checked core file is refused (xrun.ProjectPathRefused) before any file call on the Trash; the file stays and
    no scls_cleanup record is written."""
    log, p = _scls_log(b"core" * 16)
    n = len(log.read()["events"])
    ctx = NS(args=NS(reason="r"), log=log, gate_sha=GATE_A, env={})
    with monkeypatch.context() as m:
        hits = _block_real_trash(m)
        m.setattr(xrun, "DEFAULT_TRASH", xrun.REAL_TRASH)
        with pytest.raises(xrun.ProjectPathRefused):
            x_phase1._discard_core(ctx)
    assert hits == [] and p.read_bytes() == b"core" * 16 and len(log.read()["events"]) == n
