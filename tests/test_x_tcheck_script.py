"""scripts/x_tcheck.py (code round R8b of xview3_dev/PHASE2_PLAN.md; DEC26 items 1 and 2, DEC33 item 2, DEC35 item 19):
the per-scene numbers with the rank correlations of the sealed T caches, and the differences after a re-run.

The world and its snapshots are those of tests/test_x_phase2_script.py: T of three scenes with at most four units (the
second with C-X3, the third with a cell that is no unit), D of two. Caches and records are put in by hand, so that the
expected numbers are literals. Every call compares the files of the project and the data root before and after: nothing
is written, whatever the exit code. No torch, no network.
"""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

import test_x_phase1_script as p1
import test_x_phase2_script as ps
import x_holds
import x_phase2
import x_tcachelist as tcl
import x_tcheck
from sarscreen import xguard, xp2labels, xp2run, xroot, xrun
from test_x_phase2_script import dw, sealed, second, worlds  # noqa: F401

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (PROJECT / "scripts" / "x_tcheck.py").read_text(encoding="utf-8")
INF = np.inf
NONE = -13.815509557963773  # logit(1e-6): the DET2 score of a unit without a detection
SEAL_TEXT = ("x_tcheck: refused: the T seal has 1 problem(s); run x_phase2.py verify --stage t-scores and seal-t "
             "(README step 17)\n")


def check(w: ps.World, capsys, code: int, *argv: str) -> Tuple[List[str], str]:
    """The lines of stdout and the text of stderr of one call that ends with ``code``; nothing was written, and neither
    names a public scene."""
    before = ps.tree(w.proj, w.root)
    capsys.readouterr()
    try:
        got = x_tcheck.main([*argv, "--root", str(w.root)], project=w.proj)
    except KeyboardInterrupt:
        pytest.fail("a Ctrl-C left main")
    out, err = capsys.readouterr()
    assert got == code, (out, err)
    assert ps.tree(w.proj, w.root) == before
    assert not [s for s in w.order if s in out + err]
    assert (out == "") == (code != 0) and (err == "") == (code == 0)
    return out.splitlines(), err


def refused(w: ps.World, capsys, text: str, *argv: str) -> None:
    assert check(w, capsys, 2, *argv)[1] == f"x_tcheck: refused: {text}\n"


def forge(w: ps.World, sid: str, kind: str, k: int = 0, **arrays) -> None:
    """Arrays of a cache of generation ``k`` set to the values given (None: taken out); its record and, for k = 1, the
    t_rerun event name the new file."""
    d = sid in w.d
    name = (tcl.d_cells_path if d else tcl.t_cache_path)(sid, kind, k)
    have, meta = xrun.read_cache_npz(w.path(name))
    for key, value in arrays.items():
        have.pop(key) if value is None else have.__setitem__(key, np.asarray(value, have[key].dtype))
    ps.writable(w, name).write_bytes(xrun.npz_bytes(have, meta))
    sha = p1._sha256(w.path(name))
    group = "d_cells" if d else next(g for g, kinds in tcl.GROUP_KINDS.items() if kind in kinds and g != "d_cells")

    def fn(data):
        data["phase2"][tcl.gen_key(group, k)][sid]["caches"][kind]["sha256"] = sha
        for f in (f for e in data["phase2"]["events"] if k and e["kind"] == "t_rerun" for f in e["files"]):
            if f["name"] == name:
                f["new_sha256"] = sha
    w.edit("public", fn)


def array(w: ps.World, sid: str, kind: str, name: str, k: int = 0) -> np.ndarray:
    return xrun.read_cache_npz(w.path((tcl.d_cells_path if sid in w.d else tcl.t_cache_path)(sid, kind, k)))[0][name]


def record(w: ps.World, group: str, sid: str, **fields) -> None:
    w.edit("public", lambda data: data["phase2"][group][sid].update(fields))


def seal(w: ps.World) -> None:
    """Generation 0 as it is made read-only and sealed."""
    for top in (w.path(tcl.t_root_rel(0)), w.path(tcl.dcells_root_rel(0))):
        for p in [*top.rglob("*"), top]:
            p.chmod(0o555 if p.is_dir() else 0o444)
    ps.seal(w)


# ------------------------------------------------------------------ summary


MPS = {"device": "mps", "driver_allocated_bytes": 41, "recommended_max_bytes": 42}
PLACE_1 = """\
T place 1: units 4, cells 4, AK units 1, no-sea units 2, V1 land blocks 77, C-X3 no
  units per group: open_sea 3, coastal 1
  score_CFAR [-2.25, 3], 1 not finite
  score_CFAR_VV [1, 4], 0 not finite
  score_CFAR_VH null, 4 not finite
  score_CFAR_DB [0, 0.125], 0 not finite
  s_sea [-3, 2], 0 not finite
  s_sea_o [-4, 0.5], 1 not finite
  scls_t as logged: CLS800 [-7.5, 8.5], CLS400 null
  det_t as logged: det800 {"windows": 4, "detections": 11}, det896 {"windows": 4, "detections": 12}
  sdet_t as logged: DET2 [-1.0, 1.0], tile_2 {"windows": 1, "detections": 13}, tile_4 {"windows": 1, "detections": 14}
  rank correlations: rho(CLS800, CLS400) 0.833333, rho(CLS800, CLS800_HALF) null, rho(CLS800, DET2) -0.816497
  DET2 differs from the value of no detection at 0.25 of the units
  pass_t: seconds 1.5, peak_rss_bytes 101
  scls_t: seconds 2.5, peak_rss_bytes 102, mps {"device": "mps", "driver_allocated_bytes": 41, \
"recommended_max_bytes": 42}
  det_t: seconds 3.5, peak_rss_bytes 103, mps {"device": "mps", "driver_allocated_bytes": 41, \
"recommended_max_bytes": 42}
  sdet_t: seconds 4.5, peak_rss_bytes 104, mps {"device": "mps", "driver_allocated_bytes": 41, \
"recommended_max_bytes": 42}""".splitlines()
D_PLACE_1 = """\
D place 1: d_cells: seconds 5.5, peak_rss_bytes 105
  cfar_cells_400: cells 16, AK cells 3, no-sea cells 2
  cfar_cells_400 score_CFAR [-1.5, 6], 14 not finite
  cfar_cells_400 score_CFAR_VV [2, 2], 0 not finite
  cfar_cells_400 score_CFAR_VH null, 16 not finite
  cfar_cells_400 score_CFAR_DB [0, 0], 0 not finite
  cfar_cells_160: cells 100, AK cells 1, no-sea cells 0""".splitlines()


@pytest.fixture
def tw(dw) -> ps.World:  # noqa: F811
    """The done world with the values of PLACE_1 and D_PLACE_1 in the caches and records of T place 1 and D place 1, an
    empty mask and three forged grids at T place 3, sealed."""
    w, (a, _, c), d = dw, dw.t, dw.d[0]
    forge(w, a, "cfar_cells", score_CFAR=[[1.5, INF], [-2.25, 3]], score_CFAR_VV=[[1, 2], [3, 4]],
          score_CFAR_VH=np.full((2, 2), INF), score_CFAR_DB=[[0, 0], [0, 0.125]])
    forge(w, a, "sea", s_sea=[[-3, 0.5], [1, 2]], s_sea_o=[[-4, -INF], [0.5, 0]])
    forge(w, a, "groups", group=[[0, 1], [0, 0]])
    forge(w, a, "scls", CLS800=[[1, 2], [2, 3]], CLS400=[[1, 2], [3, 3]], CLS800_HALF=np.full((2, 2), 5))
    forge(w, a, "sdet", DET2=[[0.7, NONE], [NONE, NONE]])
    um = np.isfinite(array(w, c, "scls", "CLS800"))
    assert um.shape == (2, 2) and um.sum() == 3
    for kind, values in (("scls", {"CLS800": [1, 2, 3], "CLS400": [3, 2, 1], "CLS800_HALF": [1, 3, 2]}),
                         ("sdet", {"DET2": [NONE, NONE, 0.7]})):
        grids = {g: np.full((2, 2), -INF) for g in values}
        for g, v in values.items():
            grids[g][um] = v
        forge(w, c, kind, **grids)
    record(w, "pass_t", a, land_blocks_V1=77, seconds=1.5, peak_rss_bytes=101)
    record(w, "pass_t", c, land_blocks_V1=0)
    record(w, "t_item8_completion", a, counts={"n_cells": 4, "n_units": 4, "n_ak_units": 1, "n_no_sea_units": 2})
    for i, (group, grids, passes) in enumerate((
            ("scls_t", {"CLS800": [-7.5, 8.5], "CLS400": None}, ()), ("det_t", {}, ("det800", "det896")),
            ("sdet_t", {"DET2": [-1.0, 1.0]}, ("tile_2", "tile_4")))):
        record(w, group, a, grids=grids, seconds=2.5 + i, peak_rss_bytes=102 + i, mps=MPS,
               passes={p: {"windows": 4 if i == 1 else 1, "detections": 9 + 2 * i + j} for j, p in enumerate(passes)})
    record(w, "d_cells", d, seconds=5.5, peak_rss_bytes=105)
    flat, few = np.full(16, INF), np.arange(16).reshape(4, 4)
    flat[[4, 9]] = 6, -1.5
    forge(w, d, "cfar_cells_400", score_CFAR=flat.reshape(4, 4), score_CFAR_VV=np.full((4, 4), 2),
          score_CFAR_VH=np.full((4, 4), -INF), score_CFAR_DB=np.zeros((4, 4)), ak=few < 3, no_sea=few > 13)
    forge(w, d, "cfar_cells_160", ak=np.arange(100).reshape(10, 10) == 7, no_sea=np.zeros((10, 10)))
    seal(w)
    return w


def blocks(lines: List[str]) -> dict:
    """{"T place 1": its lines, ...}."""
    out: dict = {}
    for line in lines:
        m = re.match(r"([TD] place \d+):", line)
        if m:
            here = out[m.group(1)] = []
        if out:
            here.append(line)
    return out


def test_summary_prints_every_field_of_every_place(tw, capsys):
    lines, _ = check(tw, capsys, 0, "summary")
    assert lines[0] == "x_tcheck summary: generation 0, 3 T places, 2 D places"
    got = blocks(lines)
    assert list(got) == ["T place 1", "T place 2", "T place 3", "D place 1", "D place 2"]
    assert got["T place 1"] == PLACE_1
    assert got["D place 1"][:len(D_PLACE_1)] == D_PLACE_1
    heads = [line.split("[")[0].split(" null")[0] for line in got["D place 1"][len(D_PLACE_1):]]
    assert [h.strip() for h in heads] == [f"cfar_cells_160 score_CFAR{x}" for x in ("", "_VV", "_VH", "_DB")]


def test_summary_of_a_c_x3_scene_and_of_a_scene_with_an_empty_mask(tw, capsys):
    got = blocks(check(tw, capsys, 0, "summary")[0])
    rec = tw.phase2()["pass_t"][tw.t[1]]
    assert rec["cx3"] and rec["cx3_reason"] and got["T place 2"][0].endswith(f", C-X3 yes ({rec['cx3_reason']})")
    for k, n in ((1, 1), (2, 0), (3, 1)):  # no score of the official land mask under C-X3
        assert sum(line.startswith("  s_sea_o ") for line in got[f"T place {k}"]) == n
        assert sum(line.startswith("  s_sea ") for line in got[f"T place {k}"]) == 1
    assert ", V1 land blocks 0 (empty mask), C-X3 no" in got["T place 3"][0]
    assert "empty mask" not in got["T place 1"][0] + got["T place 2"][0]


def test_the_units_alone_make_the_ranges_the_correlations_and_the_share(tw, capsys):
    """T place 3 has three units and one cell that is none (finite S-CFAR scores there would count otherwise)."""
    got = blocks(check(tw, capsys, 0, "summary")[0])["T place 3"]
    assert got[0].startswith("T place 3: units 3, cells 4, ")
    assert ("  rank correlations: rho(CLS800, CLS400) -1, rho(CLS800, CLS800_HALF) 0.5, rho(CLS800, DET2) 0.866025"
            in got)
    assert "  DET2 differs from the value of no detection at 0.333333 of the units" in got
    sid, um = tw.t[2], np.isfinite(array(tw, tw.t[2], "scls", "CLS800"))
    group = array(tw, sid, "groups", "group")
    open_sea = sum(1 for r in range(2) for c in range(2) if um[r, c] and group[r, c] == 0)
    assert got[1] == f"  units per group: open_sea {open_sea}, coastal {3 - open_sea}"
    for name, kind in (("score_CFAR", "cfar_cells"), ("s_sea", "sea")):
        line, = [x for x in got if x.startswith(f"  {name} ")]
        off = sum(1 for r in range(2) for c in range(2) if um[r, c] and abs(array(tw, sid, kind, name)[r, c]) == INF)
        assert line.endswith(f", {off} not finite")


def test_a_value_outside_the_units_never_counts(tw, capsys):
    """The same place with another value in its one cell that is no unit: the same lines."""
    before = blocks(check(tw, capsys, 0, "summary")[0])["T place 3"]
    sid, um = tw.t[2], np.isfinite(array(tw, tw.t[2], "scls", "CLS800"))
    for kind, names in (("cfar_cells", ("score_CFAR", "score_CFAR_VV", "score_CFAR_VH", "score_CFAR_DB")),
                        ("sea", ("s_sea", "s_sea_o")), ("groups", ("group",)), ("sdet", ("DET2",))):
        forge(tw, sid, kind, **{n: np.where(um, array(tw, sid, kind, n), 99) for n in names})
    seal(tw)
    assert blocks(check(tw, capsys, 0, "summary")[0])["T place 3"] == before


def test_a_scene_without_units_has_null_in_every_place(tw, capsys):
    forge(tw, tw.t[2], "scls", CLS800=np.full((2, 2), -INF))
    seal(tw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = blocks(check(tw, capsys, 0, "summary")[0])["T place 3"]
    assert got[1:5] == ["  units per group: open_sea 0, coastal 0", "  score_CFAR null, 0 not finite",
                        "  score_CFAR_VV null, 0 not finite", "  score_CFAR_VH null, 0 not finite"]
    assert "  rank correlations: rho(CLS800, CLS400) null, rho(CLS800, CLS800_HALF) null, rho(CLS800, DET2) null" in got
    assert "  DET2 differs from the value of no detection at null of the units" in got


# ------------------------------------------------------------------ the rank correlation (DEC35 item 19)


def test_the_hand_case_with_ties():
    """Average ranks (1 2.5 2.5 4 6 6 6 ... by hand below); ordinal ranks would give 0.857142857143."""
    a, b = [1, 2, 2, 3, 5, 5, 5, 0.5], [0.1, 0.3, 0.2, 0.2, 0.9, 0.8, 0.8, 0.0]
    ra, rb = [2, 3.5, 3.5, 5, 7, 7, 7, 1], [2, 5, 3.5, 3.5, 8, 6.5, 6.5, 1]
    da, db = [x - 4.5 for x in ra], [x - 4.5 for x in rb]
    rho = sum(x * y for x, y in zip(da, db)) / (sum(x * x for x in da) * sum(y * y for y in db)) ** 0.5
    assert abs(rho - 0.925626545314) < 1e-12
    got = x_tcheck._spearman(np.array(a, float), np.array(b, float))
    assert type(got) is float and abs(got - 0.925626545314) < 1e-12


def test_a_shifted_grid_is_seen_and_a_monotone_change_is_not():
    """Twelve units with other values: the same order gives 1; every value one unit further on, the last one first,
    gives 1 - 6 * (11 * 1 + 121) / (12 * 143) = 0.538461538462."""
    a = np.array([0.1, 0.4, 0.5, 0.9, 1.3, 1.4, 2.0, 2.2, 3.1, 3.3, 4.0, 4.5])
    assert x_tcheck._spearman(a, a ** 3 + 7) == pytest.approx(1.0, abs=1e-12)
    assert x_tcheck._spearman(a, np.roll(a, 1)) == pytest.approx(0.538461538462, abs=1e-12)


@pytest.mark.parametrize("a, b", [([1.0, 1, 1], [1.0, 2, 3]), ([1.0, 2, 3], [4.0, 4, 4]), ([1.0], [2.0]), ([], [])])
def test_a_constant_vector_or_fewer_than_two_units_give_null_without_a_warning(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert x_tcheck._spearman(np.array(a), np.array(b)) is None


def test_the_value_of_no_detection():
    assert x_tcheck.NO_DETECTION == NONE


# ------------------------------------------------------------------ the refusals of summary


def test_summary_needs_the_seal(dw, capsys):  # noqa: F811
    assert check(dw, capsys, 2, "summary")[1] == SEAL_TEXT


def test_an_open_hold_a_changed_and_a_writable_file_and_a_new_rerun_are_seal_problems(sealed, capsys):  # noqa: F811
    w = sealed
    check(w, capsys, 0, "summary")
    log = w.log()
    ps.add_event(w, "stop", step="verify", reason="synthetic")
    assert check(w, capsys, 2, "summary")[1] == SEAL_TEXT
    w.put(log)
    ps.add_event(w, "t_rerun", generation=1, previous=0)
    assert check(w, capsys, 2, "summary")[1] == SEAL_TEXT
    w.put(log)
    check(w, capsys, 0, "summary")
    name = tcl.t_cache_path(w.t[1], "sdet")
    w.path(name).chmod(0o644)
    assert check(w, capsys, 2, "summary")[1] == SEAL_TEXT
    with open(w.path(name), "ab") as f:
        f.write(b"x")
    assert check(w, capsys, 2, "summary")[1] == SEAL_TEXT.replace("1 problem", "2 problem")  # changed and writable
    w.path(name).chmod(0o444)
    assert check(w, capsys, 2, "summary")[1] == SEAL_TEXT


def test_summary_reads_the_newest_sealed_generation(second, capsys):  # noqa: F811
    lines, _ = check(second, capsys, 0, "summary")
    assert lines[0] == "x_tcheck summary: generation 1, 3 T places, 2 D places"
    record(second, "pass_t", second.t[0], seconds=12345.5)  # of generation 0, which is listed no more
    assert check(second, capsys, 0, "summary")[0] == lines


# ------------------------------------------------------------------ rerun-diff


@pytest.fixture
def rw(second) -> ps.World:  # noqa: F811
    """The world after a re-run whose fix changed no value, with known changes put into the caches of generation 1."""
    w, (a, b, c), d = second, second.t, second.d[1]
    um = np.isfinite(array(w, c, "scls", "CLS800"))
    forge(w, a, "scls", 1, CLS800=array(w, a, "scls", "CLS800") + [[0, 0.25], [-0.5, 0]],
          CLS400=np.where([[True, False], [True, True]], array(w, a, "scls", "CLS400"), -INF))
    forge(w, c, "scls", 1, CLS800=np.where(um, array(w, c, "scls", "CLS800") + 0.375, -INF))
    for sid, kind, change in ((b, "det800", -1), (a, "det896", -1), (b, "det896", 1)):
        have = {n: array(w, sid, kind, n) for n in ("unit", "box", "conf")}
        assert len(have["conf"]) > 1
        forge(w, sid, kind, 1, **{n: x[:-1] if change < 0 else np.concatenate([x, x[-1:]]) for n, x in have.items()})
    forge(w, c, "sdet", 1, conf_4=array(w, c, "sdet", "conf_4") + np.float32(0.0625))
    forge(w, a, "sea", 1, s_sea_o=None)
    forge(w, d, "cfar_cells_400", 1, n_sea=array(w, d, "cfar_cells_400", "n_sea") - 3)
    forge(w, b, "cfar_cells_400", 1, ak=~array(w, b, "cfar_cells_400", "ak"))
    return w


def n_conf(w: ps.World, kind: str, name: str) -> List[int]:
    return [len(array(w, sid, kind, name)) for sid in w.t]


def test_rerun_diff_prints_the_largest_difference_and_the_detection_counts(rw, capsys):
    lines, _ = check(rw, capsys, 0, "rerun-diff")
    n = ps.event_kinds(rw).index("t_rerun")
    assert lines[0] == f"x_tcheck rerun-diff: generation 1 against generation 0 (t_rerun at phase2 event {n})"
    none = "largest difference 0, finiteness differs at 0 cells"
    for line in ("T scls CLS800: largest difference 0.5, finiteness differs at 0 cells",
                 "T scls CLS400: largest difference 0, finiteness differs at 1 cells",
                 f"T scls CLS800_HALF: {none}",
                 f"T det800 conf: {none}, another shape at T place(s) [2]",
                 f"T det896 unit: {none}, another shape at T place(s) [1, 2]",
                 "T sdet conf_4: largest difference 0.0625, finiteness differs at 0 cells", f"T sdet DET2: {none}",
                 f"T sea s_sea: {none}", f"T sea s_sea_o: {none}, another shape at T place(s) [1]",
                 "D cfar_cells_400 n_sea: largest difference 3, finiteness differs at 0 cells",
                 f"D cfar_cells_400 ak: {none}", f"T cfar_cells_400 n_sea: {none}",
                 "T cfar_cells_400 ak: largest difference 1, finiteness differs at 0 cells",
                 f"T landmask L_V1: {none}", f"D cfar_cells_160 score_CFAR: {none}"):
        assert line in lines, line
    kinds = {tuple(line.split()[:2]) for line in lines[1:] if line[:2] in ("T ", "D ")}
    assert kinds == {*(("T", k) for k in tcl.STAGE_KINDS[tcl.SEAL_STAGE]), *(("D", k) for k in tcl.D_CELL_KINDS)}
    x, y, z = (n_conf(rw, "det896", "conf"), n_conf(rw, "sdet", "conf_2"), n_conf(rw, "sdet", "conf_4"))
    v = n_conf(rw, "det800", "conf")
    assert lines[-4:] == [
        f"detections det800 conf: {sum(v)} before, {sum(v) - 1} now, another count at 1 T place(s)",
        f"detections det896 conf: {sum(x)} before, {sum(x)} now, another count at 2 T place(s)",
        f"detections sdet conf_2: {sum(y)} before, {sum(y)} now, another count at 0 T place(s)",
        f"detections sdet conf_4: {sum(z)} before, {sum(z)} now, another count at 0 T place(s)"]


def test_an_array_without_a_finite_value_in_both_has_no_difference(rw, capsys):
    for sid in rw.t:
        forge(rw, sid, "cfar_cells", 1, score_CFAR_DB=np.full((2, 2), -INF))
    lines = check(rw, capsys, 0, "rerun-diff")[0]
    line, = [x for x in lines if x.startswith("T cfar_cells score_CFAR_DB:")]
    off = sum(int(np.isfinite(array(rw, s, "cfar_cells", "score_CFAR_DB")).sum()) for s in rw.t)
    assert off > 0 and line == (f"T cfar_cells score_CFAR_DB: largest difference null, finiteness differs at {off} "
                                f"cells")


def test_rerun_diff_takes_the_latest_rerun_and_needs_no_seal_of_it(rw, capsys):
    """DEC26 item 1: the numbers are for the entry written after rerun and before step 17; an older t_rerun event of the
    log does not count, and neither does an open hold."""
    lines = check(rw, capsys, 0, "rerun-diff")[0]
    n = ps.event_kinds(rw).index("t_rerun")

    def fn(data):
        ev = data["phase2"]["events"]
        del ev[n + 1:]
        ev.insert(0, {"kind": "t_rerun", "generation": 7, "previous": 6, "files": []})
    rw.edit("public", fn)
    ps.add_event(rw, "stop", step="verify", reason="synthetic")
    assert check(rw, capsys, 0, "rerun-diff")[0] == [lines[0].replace(f"event {n})", f"event {n + 1})"), *lines[1:]]


def test_rerun_diff_needs_a_rerun(sealed, capsys):  # noqa: F811
    refused(sealed, capsys, "the phase2 section has no t_rerun event: there is no re-run to compare", "rerun-diff")


DIFFER = "{n} cache file(s) differ from the t_rerun event (first: {which} {kind} of {place}); ask the author"


@pytest.mark.parametrize("k, which", [(0, "the old"), (1, "the new")])
def test_a_changed_or_missing_file_of_either_generation_is_refused(second, capsys, k, which):  # noqa: F811
    w = second
    d_name, t_name = tcl.d_cells_path(w.d[1], "cfar_cells_160", k), tcl.t_cache_path(w.t[2], "groups", k)
    with open(ps.writable(w, d_name), "ab") as f:
        f.write(b"x")
    refused(w, capsys, DIFFER.format(n=1, which=which, kind="cfar_cells_160", place="D place 2"), "rerun-diff")
    ps.writable(w, t_name).rename(w.base / "elsewhere.npz")
    refused(w, capsys, DIFFER.format(n=2, which=which, kind="groups", place="T place 3"), "rerun-diff")


@pytest.mark.parametrize("field, k, which", [("old_sha256", 0, "the old"), ("new_sha256", 1, "the new")])
def test_the_event_the_record_and_the_file_have_one_sha256(second, capsys, field, k, which):  # noqa: F811
    w, log, name = second, second.log(), tcl.t_cache_path(second.t[0], "det896", 1)

    def event(data):
        for e in data["phase2"]["events"]:
            for f in e["files"] if e["kind"] == "t_rerun" else []:
                f.update({field: "0" * 64} if f["name"] == name else {})
    text = DIFFER.format(n=1, which=which, kind="det896", place="T place 1")
    w.edit("public", event)
    refused(w, capsys, text, "rerun-diff")
    w.put(log)
    w.edit("public", lambda data: data["phase2"][tcl.gen_key("det_t", k)][w.t[0]]["caches"]["det896"].update(
        sha256="0" * 64))
    refused(w, capsys, text, "rerun-diff")


@pytest.mark.parametrize("fault", [lambda files: files.pop(), lambda files: files.append(dict(files[0])),
                                   lambda files: files[0].update(name="cache/other.npz")])
def test_an_event_that_lists_other_caches_is_refused(second, capsys, fault):  # noqa: F811
    second.edit("public", lambda data: [fault(e["files"]) for e in data["phase2"]["events"] if e["kind"] == "t_rerun"])
    refused(second, capsys, "the t_rerun event does not list the caches that the records of its generation name; ask "
                            "the author", "rerun-diff")


# ------------------------------------------------------------------ the preflight, the exits, what is printed


def test_the_gate_and_the_freeze_are_asked_first(sealed, monkeypatch, capsys):  # noqa: F811
    asked = []

    def closed(root, **kw):
        asked.append(root)
        raise xroot.DataAccessRefused("the gate report is stale")
    with monkeypatch.context() as m:
        m.setattr(xroot, "open_gate", closed)
        m.setattr(xrun, "read_cache_npz", lambda *a, **k: pytest.fail("a cache was read behind a closed gate"))
        for cmd in ("summary", "rerun-diff"):
            refused(sealed, capsys, "the gate report is stale", cmd)
        other = sealed.base / "other"  # not the default, which is the world's own root
        assert x_tcheck.main(["summary", "--root", str(other)], project=sealed.proj) == 2
    assert asked == [sealed.root, sealed.root, other]
    frozen = sealed.proj / x_phase2.x_draw.MANIFEST_REL
    frozen.write_text(frozen.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(x_phase2, "_preflight", lambda *a: pytest.fail("the freeze is asked first"))
        assert "x_tcheck: refused: " in check(sealed, capsys, 2, "summary")[1]


def test_a_log_without_the_sets_or_with_broken_json_is_refused(sealed, capsys):  # noqa: F811
    sealed.edit("public", lambda data: data["phase2"].pop("t_sets"))
    for cmd in ("summary", "rerun-diff"):
        refused(sealed, capsys, "the phase2 section has no t_sets record: run x_phase2.py sets", cmd)
    log = sealed.log_path("public")
    log.write_text("{", encoding="utf-8")
    refused(sealed, capsys, f"{log.name} is not valid JSON", "summary")


@pytest.mark.parametrize("error", [xrun.RunRefused, xrun.ProjectPathRefused, x_holds.RealLogRefused,
                                   xroot.DataAccessRefused])
def test_the_four_refusals_end_with_2(sealed, monkeypatch, capsys, error):  # noqa: F811
    def preflight(*a):
        raise error("a text")
    monkeypatch.setattr(x_phase2, "_preflight", preflight)
    refused(sealed, capsys, "a text", "summary")


@pytest.mark.parametrize("cmd", ["summary", "rerun-diff"])
@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, xrun.RunRefused])
def test_an_error_prints_its_class_and_place_alone(second, monkeypatch, capsys, cmd, error):  # noqa: F811
    """Also a refusal whose text names a T scene: its exit code stays."""
    def read(path, *a):
        raise error(f"{second.t[0]} at {path}")
    monkeypatch.setattr(xrun, "read_cache_npz", read)
    code, head = (2, "refused: ") if error is xrun.RunRefused else (3, "")
    err = check(second, capsys, code, cmd)[1]
    assert re.fullmatch(rf"x_tcheck: {head}{error.__name__} at ([\w<>.]+:\d+:[\w<>]+( > )?)+\n", err), err
    assert "x_tcheck.py:" in err and "/" not in err


@pytest.mark.parametrize("source", ["t_sets", "g0x"])
def test_a_line_with_a_t_scene_id_is_never_printed(sealed, monkeypatch, capsys, source):  # noqa: F811
    """Over the T order of the t_sets record and every scene of the public G0-X log (one that was replaced too)."""
    sid = sealed.t[0] if source == "t_sets" else sealed.order[ps.POS_FAILED]
    assert (sid in sealed.t) == (source == "t_sets") and sid in sealed.log()["g0x"]["scenes"]
    if source == "t_sets":
        sealed.edit("public", lambda data: data["g0x"]["scenes"].pop(sid))
    monkeypatch.setitem(x_tcheck.RUNNERS, "summary", lambda ctx: ["a line", f"  at {sid}/scls.npz", "a line"])
    assert check(sealed, capsys, 3, "summary")[1].startswith("x_tcheck: RuntimeError at x_tcheck.py:")


def test_the_command_line(capsys):
    for argv in ([], ["summary", "--scene", "x"], ["verify"]):
        assert x_tcheck.main(argv) == 2
    assert x_tcheck.main(["summary", "--help"]) == 0
    assert "default xroot.data_root(None)" in " ".join(capsys.readouterr().out.split())


# ------------------------------------------------------------------ label-free, read-only, no producer


def names_of(source: str) -> set:
    """Every module, name, attribute and whole string of a source."""
    out = set()
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {p for a in n.names for p in (*a.name.split("."), *(getattr(n, "module", None) or "").split("."))}
        elif isinstance(n, (ast.Name, ast.Attribute)):
            out.add(n.id if isinstance(n, ast.Name) else n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
    return out


def test_the_script_names_no_label_module_and_no_writer():
    """Sheet section 6: a scan of the source, since x_phase2.py loads the label modules by itself."""
    labels = {"xlabels", "xp2labels", "x_tlabels", "x_outcome", "xp2report", "x_report", "xp2secondary"}
    writers = {"guarded_main", "write_summary", "append_event", "write_once", "open", "write_text", "write_bytes",
               "mkdir", "chmod", "update_log", "savez", "save_cache"}
    for text in ("import xlabels", "from sarscreen import xlabels", "from sarscreen.xlabels import a", "xrun.xlabels.a",
                 "__import__('xlabels')"):
        assert "xlabels" in names_of(text)
    names = names_of(SOURCE)
    assert not names & (labels | writers) and {"x_phase2", "spearmanr", "_preflight", "verify_freeze"} <= names
    assert "public.csv" not in SOURCE and SOURCE.isascii()


@pytest.mark.parametrize("cmd", ["summary", "rerun-diff"])
def test_a_label_record_of_the_log_never_reaches_the_output(second, capsys, cmd):  # noqa: F811
    before = check(second, capsys, 0, cmd)[0]
    second.edit("public", lambda data: data["phase2"].update(t_labels={"n_ships": 31415926, "rows": [27182818.5]}))
    after = check(second, capsys, 0, cmd)[0]
    assert after == before and not any(x in "\n".join(after) for x in ("31415926", "27182818"))


def test_the_script_is_no_producer_and_no_outcome_script():
    lists = [xrun.PRODUCERS, *xrun.CACHE_PRODUCERS.values(), xrun.CROP_PRODUCERS, xrun.SCLS_PRODUCERS,
             xrun.WEIGHTS_PRODUCERS, *xrun.LEARNING_PRODUCERS.values(), xp2run.P2_PRODUCERS, xp2run.INFER_PRODUCERS,
             xp2labels.P2_LABEL_PRODUCERS, xguard.OUTCOME_SCRIPTS]
    assert all(len(x) and "scripts/x_tcheck.py" not in x for x in lists)
    for files in (xroot.PHASE2_TEST_FILES, xguard.PLANNED_TEST_FILES):
        assert "tests/test_x_tcheck_script.py" in files
