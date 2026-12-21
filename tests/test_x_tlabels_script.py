"""scripts/x_tlabels.py (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; DEC27) behind the real guard.

The world is that of tests/test_x_phase2_script.py with more label rows for every T scene (ships, the LOW set, an
object that is no vessel, the label errors 1 to 4, a ship near a cell border), taken by the real tools to the end of
open-guard: check, sets, pass-t, d-cells, the learned steps on the stand-in networks, verify, seal-t, the public labels
run, check --rasters, the gate report and open-guard. The producing modules are read from the copy of the code beside
the world, which holds xp2labels.py and x_tlabels.py too, and both lie in the project that the guard hashes. Every test
has a copy of the opened world and its own clock. The token is the real one everywhere: no test makes one. CPU only, no
torch, no skips, no network.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _xsynth as xs
import test_x_g0x_binding as gb
import test_x_phase2_script as ps
import test_xguard as tg
import x_cachelist
import x_phase2
import x_tcachelist as tcl
import x_tlabels
from sarscreen import rule_v3, xg0x, xguard, xlabels, xp1cache, xp2labels, xp2run, xphase2, xroot, xrun

PROJECT = Path(__file__).resolve().parents[1]
MODULE, SCRIPT = xp2labels.P2_LABEL_PRODUCERS[-2:]
XG0X = "src/sarscreen/xg0x.py"  # a file of the label tool that makes no T label cache
SOURCE = (PROJECT / SCRIPT).read_text(encoding="utf-8")
ERRORS = ("unparseable_position", "outside_raster", "invalid_pixel", "non_unit_cell")
#: the rows of every T scene: (row, col, confidence, is_vessel, source). Land lies from column 1100, the left 60 px or
#: so hold no data; the cell (1, 0) of the third scene is no unit and has not one valid pixel.
ROWS = [(500, 600, "HIGH", "True", "manual"), (510, 600, "MEDIUM", "", "AIS"), (520, 600, "LOW", "True", ""),
        (530, 600, "HIGH", "False", ""), (300, 797, "HIGH", "True", "AIS"), (400, 900, "HIGH", "True", "AIS"),
        (900, 700, "HIGH", "True", "AIS"), (5, 5, "HIGH", "True", ""), (1000, 600, "HIGH", "True", ""),
        (540, 600, "HIGH", "True", "")]
SHIPS = [[(500, 600), (510, 600), (300, 797), (400, 900), (900, 700)]] * 2 + [
    [(500, 600), (510, 600), (300, 797), (400, 900)]]
N_ROWS = len(ROWS)


def rich_rows(sc, real=xs.label_rows):
    """ROWS for one scene; the last one has no readable row number (label error 1)."""
    df = real(sc, [r[0] for r in ROWS], [r[1] for r in ROWS], confidence=[r[2] for r in ROWS],
              is_vessel=[r[3] for r in ROWS], source=[r[4] for r in ROWS])
    df["detect_scene_row"] = [*df["detect_scene_row"].iloc[:-1], "abc"]
    return df


def tlabels(w: ps.World, *argv) -> int:
    return x_tlabels.main([str(a) for a in argv], project=w.proj)


def csv_of(w: ps.World) -> Path:
    return w.root / "public.csv"


def labels_t(w: ps.World) -> int:
    return tlabels(w, "labels-t", "--labels", csv_of(w))


def guard_env(mp: pytest.MonkeyPatch, w: ps.World, hours: float = 13) -> None:
    """The world as the module sees it after the opening: every root, the clock, and the guard outside pytest with the
    small gate report of ps.guard_code."""
    ps.point_defaults(mp, w)
    ps.at(mp, hours)
    ps.outside_pytest(mp)
    mp.setattr(xroot, "REQUIRED_TEST_FILES", tuple(xguard.PLANNED_TEST_FILES))
    real = xroot.junit_status
    mp.setattr(xroot, "junit_status", lambda report, project, *, required: real(report, project, required, {}, {}))


def to_both(w: ps.World, module: str, text: str) -> None:
    """A module in the copy of the code and, older than every gate report, in the project that the guard hashes."""
    (w.code / module).parent.mkdir(parents=True, exist_ok=True)
    (w.code / module).write_text(text, encoding="utf-8")
    tg._write(w.proj / module, text)


def opening(w: ps.World, mp: pytest.MonkeyPatch, hours: float, entry: int, note: str) -> str:
    """Another opening after a change of the code: the entry, the gate report, the approval, open-guard; returns the
    SHA-256 of the gate report."""
    gb.add_entry(w.proj, entry)
    sha = tg._report(w.proj, note=note)
    approved = ps.at(mp, hours)
    ps.at(mp, hours + 1)
    assert ps.run(w, "open-guard", "--table1-code-complete", "--approved", approved) == 0
    return sha


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    base = tmp_path_factory.mktemp("x_tlabels_world")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xs, "label_rows", lambda sc, rows, cols: rich_rows(sc))
        w = ps.build_world(base / "opened", mp)
        assert [ps.run(w, "check"), ps.run(w, "sets"), ps.pass_t(w), ps.run(w, "d-cells"),
                *[ps.run(w, cmd) for cmd in ps.INFER]] == [0] * 7
        ps.own_code(w)
        for m in (MODULE, SCRIPT, XG0X):
            to_both(w, m, (PROJECT / m).read_text(encoding="utf-8"))
        for hours, argv in ((1, ps.VERIFY), (2, ("seal-t",))):
            ps.at(mp, hours)
            assert ps.run(w, *argv) == 0
        ps.at(mp, 3)
        assert ps.labels(w) == 0
        argv = ps.ready_for_guard(w, mp)
        ps.outcome_scripts(w)
        for m in (MODULE, SCRIPT):
            to_both(w, m, (PROJECT / m).read_text(encoding="utf-8"))
        assert ps.run(w, *argv) == 0
    yield w
    ps.write_bits_back(base)


def _fixture(*steps: str, share: bool = True):
    @pytest.fixture
    def world(opened, tmp_path, monkeypatch):
        w = opened.copy(tmp_path / "w", share_scenes=share)
        guard_env(monkeypatch, w)
        for s in steps:
            assert (labels_t(w) if s == "labels-t" else tlabels(w, s)) == 0
        yield w
        ps.write_bits_back(tmp_path)
    return world


w0, made, stored = _fixture(), _fixture("labels-t"), _fixture("labels-t", "seal-labels")
w0_own = _fixture(share=False)  # with its own copy of the public scene folders


def gate_of(w: ps.World) -> str:
    """The SHA-256 of the gate report, the key of every record."""
    return xrun.sha256_file(xroot.standard_report(w.proj))


def folder(w: ps.World, gate: str = None) -> Path:
    return w.path(f"cache/xview3_tlabels/open_{(gate or gate_of(w))[:12]}")


def name_of(w: ps.World, sid: str, gate: str = None) -> str:
    return f"cache/xview3_tlabels/open_{(gate or gate_of(w))[:12]}/{sid}/labels.npz"


def record(w: ps.World, kind: str, gate: str = None) -> dict:
    return w.phase2()[kind][gate or gate_of(w)]


def closed(w: ps.World, capsys, text: str, *argv) -> str:
    """Exit 2 with ``text``; not one file of the project or the data root changed. Returns the message."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    code = tlabels(w, *argv)
    err = capsys.readouterr().err
    assert code == 2 and text in err, (code, err)
    assert ps.tree(w.proj, w.root) == before
    return err


def ended(w: ps.World, code: int, kind: str, *argv, modes: bool = False) -> dict:
    """The run ends with ``code`` and one event of ``kind``, its last; no record and no file of a store is new (with
    ``modes`` the file modes may differ). Returns the event."""
    def files():
        return {p: (v[1] if modes else v) for p, v in ps.tree(w.proj / "cache").items()}
    before, sec = files(), w.phase2()
    assert tlabels(w, *argv) == code
    now = w.phase2()
    new = now["events"][len(sec["events"]):]
    assert [e["kind"] for e in new] == [kind] and new[0]["step"] == argv[0]
    skip = ("events", "updated_utc")
    assert {k: v for k, v in now.items() if k not in skip} == {k: v for k, v in sec.items() if k not in skip}
    assert files() == before
    assert not {"500", "510", "600", "797", "900"} & set(json.dumps(new[0].get("message", "")).split())
    return new[0]


def labels_argv(w: ps.World) -> tuple:
    return ("labels-t", "--labels", csv_of(w))


def no_parse(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(xlabels, "read_label_file", lambda *a, **k: pytest.fail("the label file was parsed"))


# ------------------------------------------------------------------ labels-t


def test_labels_t_writes_one_cache_per_scene_and_one_record(w0):
    w, gate = w0, gate_of(w0)
    assert labels_t(w) == 0
    assert sorted(p.relative_to(w.proj).as_posix() for p in folder(w).rglob("*") if p.is_file()) == sorted(
        name_of(w, s) for s in w.t)
    rec, token = record(w, "t_labels"), record(w, "guard_open")["token"]
    assert set(w.phase2()["t_labels"]) == {gate} and rec["kind"] == "t_labels"
    assert {f: rec[f] for f in xp2labels.BINDING} == {f: token[f] for f in xp2labels.BINDING}
    assert rec["opening"] == rec["gate_report_sha256"] == gate and rec["t_order"] == w.t
    assert rec["label_file"] == "public.csv" and rec["label_file_sha256"] == x_cachelist.sha256_file(csv_of(w))
    assert rec["caches"] == {name_of(w, s): {"sha256": xrun.sha256_file(w.path(name_of(w, s))),
                                             "bytes": w.path(name_of(w, s)).stat().st_size} for s in w.t}
    assert rec["producer_hashes"] == xrun.module_hashes(xp2labels.P2_LABEL_PRODUCERS)
    assert rec["earlier_store_not_used"] is None and rec["environment"] == record(w, "guard_open")["environment"]
    assert rec["disk"]["free_bytes"] == 500 * ps.GiB and rec["seconds"] >= 0
    for i, sid in enumerate(w.t):  # the cell (1, 0) of the third scene has no valid pixel: the ship there is an error 3
        want = {"unparseable_position": 1, "outside_raster": 1, "invalid_pixel": 1 + (i == 2), "non_unit_cell": 0}
        ships = len(SHIPS[i])
        assert rec["per_scene"][sid] == {
            "n_rows": N_ROWS, "n_errors": 3 + (i == 2), "n_units": 4 - (i == 2), "error_counts": want,
            "set_totals": {"ship": ships, "object": ships + 1, "ship_low": ships + 1, "manual": 1, "low": 1}}


def test_a_cache_of_the_store_is_made_with_the_sealed_geometry_and_units(made):
    df = xlabels.read_label_file(csv_of(made), gate=xroot.synthetic_gate(made.root))
    for i, sid in enumerate(made.t):
        arrays, meta = xrun.read_cache_npz(made.path(name_of(made, sid)))
        labels = xp1cache.labels_from_cache(arrays, meta)
        rows, cols = xlabels.ship_positions(labels, "ship")
        assert sorted(zip(rows.tolist(), cols.tolist())) == sorted(SHIPS[i])
        assert labels.n == N_ROWS == len(xlabels.rows_of_scene(df, sid)) and labels.file_row[0] == i * N_ROWS
        validity = xrun.read_cache_npz(made.path(tcl.t_cache_path(sid, "validity", 0)))[0]
        assert meta["n_units"] == int(validity["unit_mask"].sum())
        assert meta["provenance"]["gate_report_sha256"] == gate_of(made)


def test_no_record_and_no_text_of_a_run_holds_a_position_or_a_value_per_unit(stored, capsys):
    assert tlabels(stored, "item15-t") == 0
    out, w = capsys.readouterr().out, stored
    allowed = {"t_labels": {"label_file", "label_file_sha256", "t_order", "per_scene", "caches", "disk", "seconds",
                            "producer_hashes", "earlier_store_not_used"},
               "t_labels_read_only": {"files", "folders", "tolerated", "already_read_only"},
               "t_item15": {"item15", "ship_set", "grouping", "t_label_seal_sha256", "secondary13"}}
    common = {"kind", "utc", "rule_version", "power", "peak_rss_bytes", "gate_report_sha256", "environment", "opening",
              *xp2labels.BINDING}
    for kind, fields in allowed.items():
        rec = record(w, kind)
        assert set(rec) == fields | common, kind
        assert rec["opening"] == rec["gate_report_sha256"] == gate_of(w)
        text = json.dumps({k: v for k, v in rec.items() if k in fields})
        for key in ("row", "col", "lat", "lon", "far", "unavailable", "unit_index", "cell_rc", "file_row"):
            assert f'"{key}"' not in text, (kind, key)
        assert not {"500", "510", "797"} & set(text.replace(",", " ").replace("}", " ").split()), kind
    for r, c in SHIPS[0]:
        assert f"{r}, {c}" not in out


@pytest.mark.parametrize("argv", [("labels-t", "--labels", "validation.csv"), ("labels-t", "--labels", "x/public.txt"),
                                  ("labels-t", "--labels", "public.csv.gz"), ("labels-t", "--labels", "Public.csv")])
def test_a_label_file_of_another_name_is_refused_before_any_file_call(w0, monkeypatch, capsys, argv):
    seen = []

    def spy(mod, name):
        real = getattr(mod, name)

        def call(p, *a, **k):
            if isinstance(p, (str, bytes, os.PathLike)) and ("csv" in os.fsdecode(os.fspath(p))
                                                             or str(w0.base) in os.fsdecode(os.fspath(p))):
                seen.append((name, p))
            return real(p, *a, **k)
        monkeypatch.setattr(mod, name, call)
    before = ps.tree(w0.proj)
    for mod, name in ((os, "stat"), (os, "lstat"), (os, "open"), (os, "scandir"), (io, "open"), (builtins, "open")):
        spy(mod, name)
    assert tlabels(w0, *argv[:2], w0.root / argv[2]) == 2
    assert seen == []
    monkeypatch.undo()
    assert "is not public.csv" in capsys.readouterr().err and ps.tree(w0.proj) == before


def test_the_command_line():
    for argv in ([], ["labels-t"], ["labels-t", "--root", "r"], ["seal-labels", "--labels", "public.csv"],
                 ["item15-t", "--scene", "x"], ["labels"]):
        assert x_tlabels.main(argv) == 2
    assert x_tlabels.main(["--help"]) == 0


@pytest.mark.parametrize("cmd", ["labels-t", "seal-labels", "item15-t"])
def test_every_command_needs_an_open_guard(w0, capsys, monkeypatch, cmd):
    argv = labels_argv(w0) if cmd == "labels-t" else (cmd,)
    no_parse(monkeypatch)
    with monkeypatch.context() as mp:
        mp.setattr(xguard, "PYTEST_ENV", "PYTEST_CURRENT_TEST")
        closed(w0, capsys, "refused during a pytest run", *argv)
    ps.hold_driver(w0)
    closed(w0, capsys, "open driver hold", *argv)
    w0.edit("public", lambda d: d["phase2"]["events"].pop())
    w0.edit("public", lambda d: d["phase2"].pop("guard_open"))
    closed(w0, capsys, "no guard_open record for the current gate report", *argv)


@pytest.mark.parametrize("cmd", ["labels-t", "seal-labels", "item15-t"])
def test_every_command_checks_the_freeze_first(w0, capsys, monkeypatch, cmd):
    monkeypatch.setattr(x_tlabels.x_outcome, "start", lambda *a: pytest.fail("the freeze comes first"))
    (w0.proj / "ANALYSIS_RULE_v4.md").write_text("another rule\n", encoding="utf-8")
    closed(w0, capsys, "ANALYSIS_RULE_v4.md", *(labels_argv(w0) if cmd == "labels-t" else (cmd,)))


def stale_verification(w):
    ps.add_event(w, "stale_reason", split="validation", module="src/sarscreen/xlabels.py")


def failed_verification(w):
    p = w.path("cache/xview3/" + w.d[0] + "/labels.npz")
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"x")
    p.chmod(0o444)


@pytest.mark.parametrize("fault, text", [(stale_verification, "is incomplete"),
                                         (failed_verification, "differ from the")])
def test_a_phase_1_verification_that_is_stale_or_fails_stops_the_run(w0, monkeypatch, fault, text):
    no_parse(monkeypatch)
    fault(w0)
    rec = ended(w0, 4, "stop", *labels_argv(w0))
    assert rec["reason"] == "phase1_caches_changed" and text in rec["problems"][0]


def test_the_label_file_must_be_the_one_of_item_9(w0, monkeypatch, capsys):
    """The gate's own check of the path first, then the SHA-256; no parse before either."""
    w, csv = w0, csv_of(w0)
    no_parse(monkeypatch)
    monkeypatch.setattr(xrun, "start_guard", lambda *a, **k: pytest.fail("the disk was asked before the label file"))
    elsewhere = w.base / "public.csv"
    elsewhere.write_bytes(csv.read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(x_tlabels.x_g0x, "item9_bound_problem", lambda *a: pytest.fail("a path outside the data root"))
        closed(w, capsys, "path outside the gate's root", "labels-t", "--labels", elsewhere)
    data = csv.read_bytes()
    csv.write_bytes(data.replace(b"HIGH", b"LOW", 1))
    closed(w, capsys, "has SHA-256", *labels_argv(w))
    csv.rename(w.root / "other.csv")
    closed(w, capsys, "is missing", *labels_argv(w))


def test_too_little_disk_is_a_pause_before_the_label_file_is_read(w0, monkeypatch):
    with monkeypatch.context() as mp:
        no_parse(mp)
        mp.setattr(xrun, "FREE_DISK_READER", lambda p: 63 * ps.GiB)  # the plan needs more than nothing
        rec = ended(w0, 3, "disk_pause", *labels_argv(w0))
    assert rec["guard"] == "start" and not xp2run.Phase2Log().open_holds()
    assert labels_t(w0) == 0


def test_too_little_disk_before_the_label_files_is_a_pause_too(w0, monkeypatch):
    """QA16: asked again after the labels are made, before the first file."""
    free = iter([500 * ps.GiB, 60 * ps.GiB])
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "FREE_DISK_READER", lambda p: next(free))
        rec = ended(w0, 3, "disk_pause", *labels_argv(w0))
    assert (rec["guard"], rec["step"]) == ("pre_write", "labels-t") and not folder(w0).exists()
    assert "t_labels" not in w0.phase2() and not xp2run.Phase2Log().open_holds()
    assert labels_t(w0) == 0


def after_parse(mp: pytest.MonkeyPatch, do) -> None:
    """``do()`` right after the label file was parsed."""
    real = xlabels.read_label_file

    def read(path, **k):
        df = real(path, **k)
        do()
        return df
    mp.setattr(xlabels, "read_label_file", read)


def test_a_label_file_that_changes_while_it_is_read_is_refused(w0, monkeypatch, capsys):
    csv, data = csv_of(w0), csv_of(w0).read_bytes()
    monkeypatch.setattr(x_phase2, "_decode_checked", lambda *a: pytest.fail("a scene was decoded"))
    with monkeypatch.context() as mp:
        after_parse(mp, lambda: csv.write_bytes(data + b"\n"))
        before = w0.log()
        assert labels_t(w0) == 2
    assert "changed while it was read" in capsys.readouterr().err
    assert w0.log() == before and not folder(w0).exists()


def test_a_changed_pixel_is_the_stop_raster_counts(w0_own, monkeypatch, capsys):
    w, sid = w0_own, w0_own.t[1]
    path = ps.raster(w, sid)
    data = path.read_bytes()
    ps.flip_pixel(path, value=xs.NODATA)
    decoded, real = [], x_phase2._decode_checked
    monkeypatch.setattr(x_phase2, "_decode_checked", lambda ctx, s: decoded.append(s) or real(ctx, s))
    rec = ended(w, 4, "stop", *labels_argv(w))
    assert rec["reason"] == "raster_counts" and rec["scene"] == sid and rec["differences"]
    assert decoded == w.t[:2] and not folder(w).exists()
    closed(w, capsys, "open driver hold", *labels_argv(w))
    path.write_bytes(data)
    ps.release_last(w)
    assert labels_t(w) == 0


def test_a_raster_that_cannot_be_read_is_the_stop_raster_counts_too(w0, monkeypatch):
    def broken(ctx, sid):
        raise x_phase2.RasterProblem("folder missing")
    monkeypatch.setattr(x_phase2, "_open_scene", broken)
    rec = ended(w0, 4, "stop", *labels_argv(w0))
    assert (rec["reason"], rec["scene"], rec["differences"]) == ("raster_counts", w0.t[0], ["folder missing"])
    assert not folder(w0).exists()


def test_another_unit_mask_than_the_sealed_one_is_a_stop_of_its_own(w0, monkeypatch):
    real, sid = x_phase2._decode_checked, w0.t[0]

    def decode(ctx, s):
        dec, geom, validity, found, seconds = real(ctx, s)
        um = validity.unit_mask.copy()
        um[1, 1] ^= s == sid
        return dec, geom, SimpleNamespace(unit_mask=um), found, seconds
    monkeypatch.setattr(x_phase2, "_decode_checked", decode)
    rec = ended(w0, 4, "stop", *labels_argv(w0))
    assert rec["reason"] == "unit_mask" and rec["scene"] == sid and rec["n_units"] == {"sealed": 4, "now": 3}
    assert not folder(w0).exists()


def test_totals_that_differ_from_the_labels_record_are_a_stop_before_any_write(w0, monkeypatch):
    real, sid = xp1cache.scene_label_rows, w0.t[2]
    monkeypatch.setattr(xp1cache, "scene_label_rows",
                        lambda df, s, *a: real(df.iloc[1:] if s == w0.t[0] else df, s, *a))
    monkeypatch.setattr(xrun, "write_cache_npz", lambda *a, **k: pytest.fail("a cache was written"))
    rec = ended(w0, 4, "stop", *labels_argv(w0))
    assert rec["reason"] == "label_totals" and sid not in rec["message"]
    assert f"item 12 per_scene.{w0.t[0]}.n_rows: logged {N_ROWS}, now {N_ROWS - 1}" in rec["differences"]
    assert "item 14 n_ships: logged 14, now 13" in rec["differences"]


def test_a_producer_that_changes_while_the_run_goes_on_is_a_refusal_with_nothing_written(w0, monkeypatch, capsys):
    for module in (SCRIPT, "src/sarscreen/xlabels.py"):
        text = (w0.code / module).read_text(encoding="utf-8")
        with monkeypatch.context() as mp:
            after_parse(mp, lambda: ps.change(w0, module))
            before = w0.log()
            assert labels_t(w0) == 2
        err = capsys.readouterr().err
        assert module in err and "changed while" in err and w0.log() == before and not folder(w0).exists()
        (w0.code / module).write_text(text, encoding="utf-8")
    assert labels_t(w0) == 0


def test_the_hashes_of_the_producers_are_taken_before_the_checks(w0, monkeypatch, capsys):
    real = x_tlabels.x_outcome.start

    def start(*a):
        ps.change(w0, MODULE)
        return real(*a)
    monkeypatch.setattr(x_tlabels.x_outcome, "start", start)
    assert labels_t(w0) == 2 and MODULE in capsys.readouterr().err and not folder(w0).exists()


def test_one_decoded_scene_is_in_memory_at_a_time(w0, monkeypatch):
    real, alive = x_phase2._decode_checked, []

    def decode(ctx, sid):
        assert not [r for r in alive if r() is not None]
        out = real(ctx, sid)
        alive.extend(weakref.ref(a) for a in (out[0].vv, out[0].vh))
        return out
    monkeypatch.setattr(x_phase2, "_decode_checked", decode)
    assert labels_t(w0) == 0 and len(alive) == 6


def test_a_second_run_is_refused_and_the_label_file_stays_closed(made, monkeypatch, capsys):
    no_parse(monkeypatch)
    monkeypatch.setattr(x_tlabels.x_g0x, "item9_bound_problem", lambda *a: pytest.fail("the label file was opened"))
    closed(made, capsys, "has its T label store", *labels_argv(made))
    assert tlabels(made, "seal-labels") == 0
    closed(made, capsys, "has its T label store", *labels_argv(made))


def names_in(w: ps.World) -> list:
    return [folder(w) / "other", folder(w) / w.t[0] / "labels.npz.partial", folder(w) / w.t[1] / "scls.npz",
            folder(w) / "labels.npz", folder(w) / w.t[2]]  # the last one is a file with the name of a scene folder


@pytest.mark.parametrize("i", range(5))
def test_a_name_that_is_no_label_file_is_refused_and_named(w0, monkeypatch, capsys, i):
    p = names_in(w0)[i]
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    (p.parent / ".DS_Store").write_bytes(b"x")
    with monkeypatch.context() as mp:
        mp.setattr(x_tlabels.x_g0x, "item9_bound_problem", lambda *a: pytest.fail("the label file was opened"))
        err = closed(w0, capsys, p.relative_to(w0.proj).as_posix(), *labels_argv(w0))
        assert "1 name(s)" in err
    p.rename(w0.base / "moved")
    assert labels_t(w0) == 0


def test_an_interrupted_run_is_given_again_and_its_files_are_taken_with_the_same_bytes_alone(w0, monkeypatch, capsys):
    """The record is the last write: an end before it leaves files that the same command finds again."""
    with monkeypatch.context() as mp:
        def interrupt(self, key, rec, **k):
            assert key == ("t_labels", gate_of(w0)) and len(list(folder(w0).rglob("labels.npz"))) == 3
            raise KeyboardInterrupt
        mp.setattr(xp2run.Phase2Log, "write_once", interrupt)
        assert labels_t(w0) == 3
    assert w0.phase2()["events"][-1]["kind"] == "interrupted" and "t_labels" not in w0.phase2()
    files = ps.tree(folder(w0))
    ps.at(monkeypatch, 14)
    p = w0.path(name_of(w0, w0.t[0]))
    good = p.read_bytes()
    p.write_bytes(good + b"x")
    assert labels_t(w0) == 2
    err = capsys.readouterr().err
    assert name_of(w0, w0.t[0]) in err or "labels.npz" in err
    assert p.read_bytes() == good + b"x" and "t_labels" not in w0.phase2()
    p.write_bytes(good)
    assert labels_t(w0) == 0
    assert {k: v[1] for k, v in ps.tree(folder(w0)).items()} == {k: v[1] for k, v in files.items()}


@pytest.mark.parametrize("error", [ValueError, xlabels.LabelValueError, RuntimeError])
@pytest.mark.parametrize("where", ["read_label_file", "t_label_cache"])
def test_an_error_after_the_parse_is_recorded_by_class_and_place_alone(w0, monkeypatch, capsys, where, error):
    def fail(*a, **k):
        raise error("detect_lat 43.396819117 of the label file")
    monkeypatch.setattr(xlabels if where == "read_label_file" else xp2labels, where, fail)
    capsys.readouterr()
    rec = ended(w0, 3, "internal_error", *labels_argv(w0))
    text = json.dumps(rec) + "".join(capsys.readouterr())
    assert error.__name__ in rec["message"] and "x_tlabels.py:" in rec["message"] and ":fail" in rec["message"]
    assert "left out" in rec["message"]
    assert "43.39" not in text and "detect_lat" not in text and not folder(w0).exists()


def test_the_error_behind_it_keeps_no_text_either():
    """After a Ctrl-C xp2run.guarded_main looks at the exceptions behind it, and makes a stop of a LabelValueError."""
    with pytest.raises(x_tlabels.x_outcome.LabelsError) as e:
        with x_tlabels.x_outcome.no_label_text():
            raise xlabels.LabelValueError("detect_lat 43.396819117")
    assert isinstance(e.value.__context__, xlabels.LabelValueError)
    assert "43.39" not in f"{e.value} {e.value.__context__}"


def test_a_stop_after_the_parse_stays_the_stop_that_it_is(w0, monkeypatch):
    def fail(*a, **k):
        raise xroot.DataAccessRefused("not this path")
    with monkeypatch.context() as mp:
        mp.setattr(xp2labels, "t_label_cache", fail)
        assert labels_t(w0) == 2

    def pause(*a, **k):
        raise xrun.DiskPause(guard="pre_write", step="labels-t", free=1, planned=1, required=1)
    with monkeypatch.context() as mp:
        mp.setattr(xp2labels, "write_t_labels", pause)
        assert ended(w0, 3, "disk_pause", *labels_argv(w0))["guard"] == "pre_write"


# ------------------------------------------------------------------ seal-labels


def mode(p: Path) -> int:
    return p.stat().st_mode & 0o777


def test_seal_labels_makes_the_files_and_folders_of_this_opening_read_only(made):
    w, top = made, folder(made)
    (top / w.t[0] / ".DS_Store").write_bytes(b"x")
    (top / w.t[0] / ".DS_Store").chmod(0o644)
    w.path(name_of(w, w.t[1])).chmod(0o444)  # as a run that ended left it
    root = top.parent
    before = {p: mode(p) for p in (root, *w.path("cache/xview3_t").rglob("*"))}
    assert tlabels(w, "seal-labels") == 0
    rec = record(w, "t_labels_read_only")
    store = record(w, "t_labels")["caches"]
    assert rec["files"] == {n: {"sha256": store[n]["sha256"], "mode_after": "0444",
                                "mode_before": "0444" if w.t[1] in n else "0644"} for n in store}
    rel = top.relative_to(w.proj).as_posix()
    assert set(rec["folders"]) == {rel, *(f"{rel}/{s}" for s in w.t)}
    assert {m["mode_after"] for m in rec["folders"].values()} == {"0555"} and rec["already_read_only"] == 1
    assert rec["tolerated"] == [{"name": f"{rel}/{w.t[0]}/.DS_Store", "mode": "0644"}]
    assert all(not mode(p) & 0o222 for p in (top, *top.rglob("*")) if p.name != ".DS_Store")
    assert {p: mode(p) for p in before} == before
    assert {f: rec[f] for f in xp2labels.BINDING} == {f: record(w, "t_labels")[f] for f in xp2labels.BINDING}


def test_seal_labels_refuses_without_a_store_twice_and_with_an_unlisted_name(made, capsys):
    w, saved = made, made.log()
    w.edit("public", lambda d: d["phase2"].pop("t_labels"))
    closed(w, capsys, "this opening has made no T label store: run x_tlabels.py labels-t", "seal-labels")
    w.put(saved)
    for p in names_in(w)[:3]:
        p.write_bytes(b"x")
        err = closed(w, capsys, p.relative_to(w.proj).as_posix(), "seal-labels")
        assert "nothing is sealed" in err
        p.rename(w.base / p.name)
    assert tlabels(w, "seal-labels") == 0
    closed(w, capsys, "is sealed already", "seal-labels")


@pytest.mark.parametrize("fault", ["changed", "missing", "link", "folder"])
def test_a_store_file_that_changed_or_is_missing_stops_its_readers(made, fault):
    """A link to the right bytes and a folder are no label file either."""
    w, p = made, made.path(name_of(made, made.t[1]))
    if fault == "changed":
        p.write_bytes(p.read_bytes() + b"x")
    else:
        p.rename(w.base / "gone.npz")
    if fault == "link":
        p.symlink_to(w.base / "gone.npz")
    elif fault == "folder":
        p.mkdir()
    rec = ended(w, 4, "stop", "seal-labels")
    assert rec["reason"] == "t_labels_changed" and rec["files"] == [name_of(w, w.t[1])]
    assert mode(folder(w)) & 0o200


def test_a_mode_that_cannot_be_changed_is_a_stop_and_the_seal_goes_on_later(made, monkeypatch):
    real, names, w = xrun.make_read_only, [], made

    def fail(p):
        names.append(p)
        if len(names) == 3:
            raise PermissionError("no")
        return real(p)
    with monkeypatch.context() as mp:
        mp.setattr(xrun, "make_read_only", fail)
        rec = ended(w, 4, "stop", "seal-labels", modes=True)
    assert (rec["reason"], rec["name"], rec["n_done"], rec["n_left"]) == (
        "read_only_failed", name_of(w, w.t[2]), 2, 5)
    assert "PermissionError" in rec["message"] and "no" not in rec["message"].split(" ")
    ps.release_last(w)
    assert tlabels(w, "seal-labels") == 0 and record(w, "t_labels_read_only")["already_read_only"] == 2


# ------------------------------------------------------------------ item15-t


def test_item_15_and_the_secondary_analysis_by_hand(stored, monkeypatch):
    """In this world no unit is without sea, so the sealed arrays are changed on their way: the unit (0, 0) of every
    scene has no sea; its ships are those at rows 500, 510 and 300. The distance to official land is a stand-in: far
    from it above row 505. The second scene is under C-X3: there the distance is unavailable."""
    w, real, seen = stored, xphase2.TFolderReader.load_npz, []

    def load(self, name):
        seen.append(name)
        arrays, meta = real(self, name)
        if name.endswith("/cfar_cells.npz"):
            # the cell (1, 0) of the third scene is no unit, so it counts nowhere
            assert arrays["no_sea"].tolist() == [[False, False], [w.t[2] in name, False]]
            arrays["no_sea"][0, 0] = True
        if name.endswith("/official.npz") and w.t[1] in name:
            arrays["official"] = np.zeros((63, 100), bool)  # a C-X3 scene may have official blocks (misaligned)
        if name.endswith("/groups.npz"):
            arrays["group"] = np.array([[1 if w.t[2] in name else 0, 1], [0, 0]], np.int8)
        return arrays, meta
    monkeypatch.setattr(xphase2.TFolderReader, "load_npz", load)
    far = {}
    monkeypatch.setattr(x_tlabels.xmask, "far_from_official_land", lambda official, geom, r, c: far.setdefault(
        geom.scene_id, np.asarray(r) < 505))
    open_, coastal = (rule_v3.GROUP_OPEN, rule_v3.GROUP_COASTAL)
    assert (open_, coastal) == (0, 1)
    assert tlabels(w, "item15-t") == 0, w.phase2()["events"][-1]
    rec = record(w, "t_item15")
    assert rec["ship_set"] == "ship" and rec["grouping"] == "primary"
    assert rec["t_label_seal_sha256"] == x_cachelist.record_sha256(record(w, "t_labels_read_only"))
    got = rec["item15"]
    assert got["total"] == {"units": 3, "ships": 9} and got["n_units"] == 11
    assert got["per_group"] == {"open_sea": {"units": 2, "ships": 6}, "coastal": {"units": 1, "ships": 3}}
    regions = [xrun.read_cache_npz(w.path(tcl.t_cache_path(s, "geometry", 0)))[1]["region"] for s in w.t]
    assert regions[0] == regions[1] != regions[2]
    assert got["per_region"] == {regions[0]: {"units": 2, "ships": 6}, regions[2]: {"units": 1, "ships": 3}}
    a, b, c = (rec["secondary13"][s] for s in w.t)
    assert set(a) == {"n_ships", "n_far", "n_unavailable", "units_far", "units_unavailable", "groups", "cx3"}
    assert [x["cx3"] for x in (a, b, c)] == [False, True, False] and set(far) == {w.t[0], w.t[2]}
    assert (a["n_ships"], a["n_far"], a["units_far"], a["n_unavailable"]) == (5, 2, 1, 0)  # rows 500 and 300
    assert (b["n_ships"], b["n_far"], b["n_unavailable"], b["units_unavailable"]) == (5, 0, 3, 1)
    assert (c["n_ships"], c["n_far"], c["units_far"]) == (4, 2, 1)
    assert c["groups"]["coastal"]["n_ships"] == 4 and c["groups"]["open"]["n_ships"] == 0
    assert a["groups"]["open"]["n_far"] == 2 and a["groups"]["coastal"] == {
        "n_ships": 1, "n_far": 0, "n_unavailable": 0, "units_far": 0, "units_unavailable": 0}
    kinds = ["geometry", "validity", "groups", "cfar_cells"]
    assert {n.split("/")[-1][:-4] for n in seen} == {*kinds, "official"}


def test_item_15_needs_the_sealed_store_and_runs_once(made, monkeypatch, capsys):
    closed(made, capsys, "run x_tlabels.py seal-labels", "item15-t")
    assert tlabels(made, "seal-labels") == 0
    monkeypatch.setattr(xlabels, "read_label_file", lambda *a, **k: pytest.fail("the label file was parsed"))
    assert tlabels(made, "item15-t") == 0
    closed(made, capsys, "has its item 15", "item15-t")


def test_the_generation_of_the_token_is_read(stored, monkeypatch):
    """The token says which generation is the sealed one; the folders of another one are never opened."""
    seen, real = [], xphase2.TFolderReader

    def reader(t_root, dcells_root, *, generation):
        seen.append((Path(t_root).name, Path(dcells_root).name, generation))
        raise xrun.RunRefused("far enough")
    monkeypatch.setattr(xphase2, "TFolderReader", reader)
    tok = SimpleNamespace(**{**record(stored, "guard_open")["token"], "generation": 3})
    with pytest.raises(xrun.RunRefused, match="far enough"):
        x_tlabels._reader(tok)
    assert seen == [("xview3_t_gen3", "xview3_dcells_gen3", 3)] and real is not reader


def test_an_error_of_item_15_names_no_label(stored, monkeypatch):
    def fail(*a, **k):
        raise ValueError("a ship at 43.396819117")
    monkeypatch.setattr(x_tlabels.xmask, "item13_scene", fail)
    rec = ended(stored, 3, "internal_error", "item15-t")
    assert "43.39" not in json.dumps(rec) and "a ship at" not in json.dumps(rec) and "ValueError" in rec["message"]


# ------------------------------------------------------------------ the route and the openings


def test_the_route_with_the_real_token(w0, monkeypatch, capsys):
    """Plan P2-27 and P2-28, then the second opening: an unchanged label code keeps the store, a fix of it makes a new
    one."""
    w, first = w0, gate_of(w0)

    def intact():
        assert tcl.t_seal_problems(w.proj, w.phase2(), t_order=w.t, d_order=w.d) == []
        return xguard.current_token(w.proj, xp2run.Phase2Log(), gate=xroot.synthetic_gate(w.root))
    assert intact().real
    for step in (labels_argv(w), ("seal-labels",), ("item15-t",)):
        assert tlabels(w, *step) == 0, capsys.readouterr()
        assert intact().gate_report_sha256 == first
    assert [e["kind"] for e in w.phase2()["events"]].count("stop") == 0
    # a new gate report closes every command
    sha2 = tg._report(w.proj, note="two")
    for step in (labels_argv(w), ("seal-labels",), ("item15-t",)):
        closed(w, capsys, "no guard_open record for the current gate report", *step)
    # a fix outside the label code: the store of the first opening counts, its files are looked at again
    to_both(w, XG0X, (w.code / XG0X).read_text(encoding="utf-8"))
    assert opening(w, monkeypatch, 20, 38, "two") == sha2
    closed(w, capsys, "accepts the T label store of the opening " + first[:12], *labels_argv(w))
    closed(w, capsys, f"this opening uses the sealed T label store of the opening {first[:12]}: nothing is to be "
           f"sealed; run x_tlabels.py item15-t next", "seal-labels")
    assert tlabels(w, "item15-t") == 0
    two = record(w, "t_item15", sha2)
    assert two["opening"] == first and two["gate_report_sha256"] == sha2
    assert two["item15"] == record(w, "t_item15", first)["item15"]
    # a fix of the label code: the old store is not taken, whatever is left of it
    to_both(w, MODULE, (w.code / MODULE).read_text(encoding="utf-8") + "# a fix\n")
    sha3 = opening(w, monkeypatch, 30, 39, "three")
    closed(w, capsys, MODULE, "item15-t")
    lost = ps.writable(w, name_of(w, w.t[0], first))
    lost.rename(w.base / "lost.npz")
    assert tlabels(w, *labels_argv(w)) == 0, capsys.readouterr()
    rec = record(w, "t_labels", sha3)
    assert MODULE in rec["earlier_store_not_used"] and "changed since" in rec["earlier_store_not_used"]
    closed(w, capsys, "run x_tlabels.py seal-labels", "item15-t")  # the new store is the newest one
    assert tlabels(w, "seal-labels") == 0 and tlabels(w, "item15-t") == 0
    assert record(w, "t_item15", sha3)["opening"] == sha3 and intact().gate_report_sha256 == sha3
    assert record(w, "t_item15", sha3)["secondary13"] == two["secondary13"]
    assert set(w.phase2()["t_labels"]) == {first, sha3}


def test_an_earlier_store_with_a_lost_file_is_made_again_and_the_reason_is_recorded(stored, monkeypatch, capsys):
    """Only the readers stop on t_labels_changed: labels-t of the next opening goes on."""
    w, first = stored, gate_of(stored)
    sha2 = opening(w, monkeypatch, 20, 38, "two")
    p = ps.writable(w, name_of(w, w.t[0], first))
    p.rename(w.base / "lost.npz")
    events = len(w.phase2()["events"])
    capsys.readouterr()
    assert tlabels(w, *labels_argv(w)) == 0
    why = record(w, "t_labels", sha2)["earlier_store_not_used"]
    assert why == f"1 file(s) of the T label store of the opening {first[:12]} are missing or changed (" \
        f"{name_of(w, w.t[0], first)})"
    out = capsys.readouterr().out  # one command to give next, not that of the store that was left aside
    assert why in out and "ask the author" not in out and out.count("run x_tlabels.py") == 1
    assert len(w.phase2()["events"]) == events


def test_seal_labels_names_why_the_store_of_an_earlier_opening_cannot_be_used(stored, monkeypatch, capsys):
    """One changed byte in a label file of the earlier store: no stop and no hold (labels-t of this opening is the way
    on, as when it makes its store), and the refusal says why."""
    w, first = stored, gate_of(stored)
    opening(w, monkeypatch, 20, 38, "two")
    p = ps.writable(w, name_of(w, w.t[0], first))
    p.write_bytes(p.read_bytes()[:-1] + bytes([p.read_bytes()[-1] ^ 1]))
    closed(w, capsys, f"this opening has made no T label store and cannot use that of an earlier one (1 file(s) of the "
           f"T label store of the opening {first[:12]} are missing or changed ({name_of(w, w.t[0], first)})): run "
           f"x_tlabels.py labels-t", "seal-labels")


@pytest.mark.parametrize("world, cmd, kind, text", [
    ("w0", "labels-t", "t_labels",
     "this opening has its T label store: run x_tlabels.py seal-labels if it has no seal"),
    ("made", "seal-labels", "t_labels_read_only", "the T label store of this opening is sealed already"),
    ("stored", "item15-t", "t_item15", "this opening has its item 15 record")],
    ids=["labels-t", "seal-labels", "item15-t"])
def test_two_copies_at_once_get_the_refusal_of_a_second_run(request, monkeypatch, capsys, world, cmd, kind, text):
    """The other copy writes its record between the checks of this one and its record: the write-once refusal of the
    log becomes the text that a second run of the command gets (INTERFACES.md section 20.29)."""
    w, real = request.getfixturevalue(world), xp2run.Phase2Log.write_once

    def other_copy_first(log, key, record, **kw):
        if key[0] == kind:
            real(log, key, record, **kw)
        return real(log, key, record, **kw)
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", other_copy_first)
    capsys.readouterr()
    assert tlabels(w, *(labels_argv(w) if cmd == "labels-t" else (cmd,))) == 2
    assert capsys.readouterr().err.endswith(f"refused at step {cmd}: {text}\n")


def test_another_refusal_of_the_log_keeps_its_text(stored, monkeypatch, capsys):
    """Without a record of this opening the write-once refusal is no second run."""
    def refuse(log, key, record, **kw):
        raise xrun.WriteOnceRefused("t_item15: a broken group of records")
    monkeypatch.setattr(xp2run.Phase2Log, "write_once", refuse)
    capsys.readouterr()
    assert tlabels(stored, "item15-t") == 2
    assert capsys.readouterr().err.endswith("refused at step item15-t: t_item15: a broken group of records\n")


def test_an_unsealed_earlier_store_is_not_taken(made, monkeypatch, capsys):
    opening(made, monkeypatch, 20, 38, "two")
    closed(made, capsys, "run x_tlabels.py labels-t", "item15-t")
    err = closed(made, capsys, " has no seal): run x_tlabels.py labels-t", "seal-labels")
    assert "has made no T label store and cannot use that of an earlier one (the T label store of the opening " in err
    assert labels_t(made) == 0
    assert record(made, "t_labels")["earlier_store_not_used"].endswith(" has no seal")


# ------------------------------------------------------------------ source scans


def test_the_source_reads_the_label_file_once_and_makes_no_event_that_would_spoil_the_seal():
    tree = ast.parse(SOURCE)
    calls = [getattr(n.func, "attr", getattr(n.func, "id", "")) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls.count("read_label_file") == 1 and calls.count("write_once") == 1
    for text in ("append_event", "supersede", "move_to_trash", "Rerun(", "rerun=", "unlink", "rmtree", "os.remove",
                 "open_gate(", "torch", "subprocess", "http", "/Users/"):
        assert text not in SOURCE, text
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120
    assert "xroot.data_root(None)" in SOURCE
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body")
    assert ast.unparse(body.body[0]) == "xroot.verify_freeze(project)"
