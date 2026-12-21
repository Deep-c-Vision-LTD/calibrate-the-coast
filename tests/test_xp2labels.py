"""Tests of sarscreen.xp2labels, the T label store (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; DEC27).

Three synthetic public scenes of 1,000 x 1,300 px (2 x 2 cells) under a temporary folder, decoded by the real reader,
and a hand-made public.csv; the expected errors, sets and counts are written out by hand from rule sections 2.1 to 2.3
and 2.7. The phase2 section of the loader tests is hand-made too; every token is synthetic. No real file is named.
"""

from __future__ import annotations

import ast
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _xsynth as xs
import x_cachelist
from sarscreen import (rule_v3, xg0x, xguard, xlabels, xp1cache, xp2cache, xp2labels, xp2run, xphase1, xroot, xrun,
                       xview3)

PROJECT = Path(__file__).resolve().parents[1]
SIDS = [f"{0xe1 + i:016x}p" for i in range(3)]  # T order; the third scene has no label row
H, W = 1000, 1300
SOURCE = (PROJECT / "src" / "sarscreen" / "xp2labels.py").read_text(encoding="utf-8")
PUBLIC = ("binding", "store_root", "t_label_cache", "check_against_g0x", "write_t_labels", "load_t_labels")
#: two gate reports whose order as texts is the reverse of their order in time
EARLY, LATE = "f" * 64, "1" * 64
LATER_STILL = "8" * 64


def token(gate: str = EARLY, **fields):
    return xguard.synthetic_token(**{"gate_report_sha256": gate, "generation": 0, "t_read_only_index": 7,
                                     "t_cache_hashes_sha256": "c" * 64, "labels_record_sha256": "d" * 64, **fields})


# ------------------------------------------------------------------ the world


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    """{scene: geometry, decoded planes, validity, the joint-rule pixels}, the label frame and the public.csv."""
    root = tmp_path_factory.mktemp("xp2labels") / "data"
    gate, out, frames = xroot.synthetic_gate(root), {}, []
    for i, sid in enumerate(SIDS):
        planes = xs.make_planes(H, W, seed=20 + i, wedge_cols=60)
        empty = np.zeros((H, W), bool)  # the cell (1, 0) is no unit: 64 valid pixels are too few for a block
        empty[800:, :800], empty[896:904, 96:104] = True, False
        planes["vv"][empty] = planes["vh"][empty] = xs.NODATA
        sc = xs.write_scene(root, "public", sid, planes=planes, x0=xs.X0 + 60000.0 * i)
        files = xview3.locate_scene(root, "public", sid, gate=gate)
        infos = xview3.read_headers(files, gate=gate)
        geom = xview3.scene_geometry(infos["vv"], sid, "public")
        dec = xview3.decode_scene(files, infos, gate=gate, **xp2cache.T_DECODE_KWARGS)
        bad = {k: divmod(planes[k], W) for k in ("vh_nodata_px", "vv_nan_px")}
        stored = {k: tuple(bool(np.isfinite(planes[b][px]) and planes[b][px] != xs.NODATA) for b in ("vv", "vh"))
                  for k, px in bad.items()}
        out[sid] = SimpleNamespace(geom=geom, dec=dec, validity=xp1cache.scene_validity(dec, geom), stored=stored,
                                   **bad)
        if i == 0:
            frames.append(first_scene(sc, **bad))
        elif i == 1:
            frames.append(xs.label_rows(sc, [400, 410], [300, 900], source="AIS"))
    csv = xs.write_label_csv(root / "public.csv", frames[1].iloc[:1], frames[0], frames[1].iloc[1:])
    out["df"] = xlabels.read_label_file(csv, gate=gate)
    return out


#: the rows of the first scene beside the two pixels without data: (row, col, confidence, is_vessel, source, error)
ROWS = [(500, 600, "HIGH", "True", "manual", 0), (510, 600, "MEDIUM", "", "AIS", 0), (520, 600, "HIGH", "False", "", 0),
        (530, 600, "LOW", "True", "manual", 0), (540, 600, "LOW", "False", "", 0), (300, 797, "HIGH", "true", "AIS", 0),
        (400, 900, "HIGH", "", "Manual ", 0), ("abc", 5, "HIGH", "True", "", 1), (1000, 5, "HIGH", "True", "", 2),
        (900, 100, "HIGH", "True", "manual", 4)]


def first_scene(sc, vh_nodata_px, vv_nan_px):
    """ROWS, then a ship on the pixel without VH data alone and one on the pixel without VV data alone."""
    rows = [r[0] for r in ROWS] + [vh_nodata_px[0], vv_nan_px[0]]
    cols = [r[1] for r in ROWS] + [vh_nodata_px[1], vv_nan_px[1]]
    return xs.label_rows(sc, rows, cols, latlon=False, confidence=[r[2] for r in ROWS] + ["HIGH"] * 2,
                         is_vessel=[r[3] for r in ROWS] + ["True"] * 2, source=[r[4] for r in ROWS] + ["AIS"] * 2)


def made(scenes, sid: str, validity=None):
    s = scenes[sid]
    return xp2labels.t_label_cache(token(), scenes["df"], sid, s.geom, s.dec, validity or s.validity)


@pytest.fixture(scope="module")
def built(scenes):
    """{scene: (SceneLabels, arrays, meta)} of the three scenes."""
    return {sid: made(scenes, sid) for sid in SIDS}


def caches_of(built) -> dict:
    return {sid: (arrays, meta) for sid, (_, arrays, meta) in built.items()}


def same(a: tuple, b: tuple) -> bool:
    """Equal caches (arrays, meta), the provenance left out."""
    def content(c):
        return xp1cache.npz_bytes(c[0], {k: v for k, v in c[1].items() if k != "provenance"})
    return content(a) == content(b)


# ------------------------------------------------------------------ the token and the names


@pytest.mark.parametrize("forged", [False, True])
@pytest.mark.parametrize("name", PUBLIC)
def test_every_public_function_needs_the_token_before_anything_else(name, forged):
    """Arguments that could not be used show that the token is asked first."""
    bad = SimpleNamespace(**token().as_dict(), real=False) if forged else None
    n = {"binding": 0, "store_root": 0, "t_label_cache": 5, "check_against_g0x": 3, "write_t_labels": 1,
         "load_t_labels": 1}[name]
    with pytest.raises(xguard.GuardRefused, match="no token of the s0.3 guard was given"):
        getattr(xp2labels, name)(bad, *[object()] * n)


def test_the_token_is_the_first_statement_of_every_public_function():
    funcs = [n for n in ast.parse(SOURCE).body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    assert sorted(f.name for f in funcs) == sorted(PUBLIC)
    for f in funcs:
        assert f.args.args[0].arg == "token" and ast.get_docstring(f)
        call = f.body[1].value
        assert ast.unparse(call.func) == "xguard.require_token" and ast.unparse(call.args[0]) == "token", f.name


def test_the_names_of_the_store():
    assert (xp2labels.STORE, xp2labels.SEAL) == xrun.R6A_RECORD_KINDS[:2]
    assert xp2labels.P2_LABEL_PRODUCERS == (*xrun.PRODUCERS, "src/sarscreen/xp2labels.py", "scripts/x_tlabels.py")
    assert all((PROJECT / m).is_file() for m in xp2labels.P2_LABEL_PRODUCERS)
    t = token("0123456789abcdef" * 4, generation=3)
    assert xp2labels.store_root(t) == xp2run.t_label_root() / "open_0123456789ab"  # no generation in the name
    assert xp2labels.binding(t) == {"generation": 3, "t_read_only_index": 7, "t_cache_hashes_sha256": "c" * 64,
                                    "labels_record_sha256": "d" * 64}
    assert tuple(xp2labels.binding(t)) == xp2labels.BINDING


# ------------------------------------------------------------------ one scene


def test_the_rows_errors_sets_and_counts_of_a_scene_by_hand(scenes, built):
    labels, arrays, meta = built[SIDS[0]]
    s = scenes[SIDS[0]]
    assert s.stored == {"vh_nodata_px": (True, False), "vv_nan_px": (False, True)}  # data in one band alone
    for px in (s.vh_nodata_px, s.vv_nan_px):
        assert np.isnan(s.dec.vv[px]) and s.validity.unit_mask[px[0] // 800, px[1] // 800]
    assert labels.error.tolist() == [r[5] for r in ROWS] + [3, 3]
    assert labels.file_row.tolist() == list(range(1, 13))  # the row of the label file, not of the scene
    T, F = True, False
    none = [F] * 5
    assert labels.sets["ship"].tolist() == [T, T, F, F, F, T, T, *none]
    assert labels.sets["object"].tolist() == [T, T, T, F, F, T, T, *none]
    assert labels.sets["ship_low"].tolist() == [T, T, F, T, F, T, T, *none]
    assert labels.sets["manual"].tolist() == [T, F, F, F, F, F, T, *none]
    assert labels.sets["low"].tolist() == [F, F, F, T, T, F, F, *none]
    assert arrays["count_ship"].tolist() == [[3, 1], [0, 0]] and arrays["count_any"].tolist() == [[6, 1], [0, 0]]
    assert arrays["unit_index"].tolist() == [0, 0, 0, 0, 0, 0, 1, -1, -1, -1, -1, -1]
    assert meta["n_rows"] == 12 and meta["n_errors"] == 5 and meta["n_units"] == 3
    assert meta["error_counts"] == {"unparseable_position": 1, "outside_raster": 1, "invalid_pixel": 2,
                                    "non_unit_cell": 1}
    assert meta["set_totals"] == {"ship": 4, "object": 5, "ship_low": 5, "manual": 2, "low": 2}


def test_a_t_label_cache_is_the_label_cache_of_the_same_scene_of_d(scenes, built):
    for sid in SIDS:
        s, (labels, arrays, meta) = scenes[sid], built[sid]
        rows = xp1cache.scene_label_rows(scenes["df"], sid, s.geom, s.dec, s.validity)
        assert same((arrays, meta), xp1cache.labels_cache(s.geom, rows, s.validity.unit_mask))
        assert same((arrays, meta), xp1cache.labels_cache(s.geom, labels, s.validity.unit_mask))
        assert xphase1.check_cache("labels", arrays, meta, s.geom) == []


def test_a_scene_without_rows_has_an_empty_cache(built):
    labels, arrays, meta = built[SIDS[2]]
    assert labels.n == meta["n_rows"] == 0 and arrays["cell_rc"].shape == (0, 2)
    assert arrays["count_ship"].shape == (2, 2) and not arrays["count_any"].any() and meta["n_units"] == 3


def test_the_unit_mask_given_decides_not_the_decoded_one(scenes):
    sid = SIDS[0]
    um = scenes[sid].validity.unit_mask.copy()
    um[0, 1] = False
    labels, arrays, meta = made(scenes, sid, SimpleNamespace(unit_mask=um))
    assert labels.error.tolist()[6] == 4 and arrays["count_ship"].tolist() == [[3, 0], [0, 0]] and meta["n_units"] == 2


def test_a_cache_that_fails_its_check_is_no_cache(scenes, monkeypatch):
    seen = []
    monkeypatch.setattr(xphase1, "check_cache", lambda *a: seen.append(a[0]) or ["n_rows is wrong"])
    with pytest.raises(ValueError, match="n_rows is wrong"):
        made(scenes, SIDS[0])
    assert seen == ["labels"]


# ------------------------------------------------------------------ against the labels record of G0-X


def g0x_record(scenes, built) -> dict:
    """The two results of the public labels record that do not stop, as x_g0x.py writes them, read back from JSON."""
    labels, geoms = [built[s][0] for s in SIDS], [scenes[s].geom for s in SIDS]
    results = [xg0x.G0XResult(12, True, "none", {"ok": True}, check="label_join"),
               xg0x.item12_label_errors(labels, ["public"] * 3), xg0x.item14_cell_border(labels, geoms)]
    return json.loads(json.dumps({"results": [r.to_dict() for r in results]}, allow_nan=False))


def with_rows(scenes, sid: str, **changes):
    """The labels of a scene after a change of its rows: {column: {index in the scene: value}}."""
    s, df = scenes[sid], xlabels.rows_of_scene(scenes["df"], sid).copy()
    for column, values in changes.items():
        for i, v in values.items():
            df.iloc[i, df.columns.get_loc(column)] = v
    return xlabels.scene_labels(df, s.geom, s.dec.vv, s.validity.unit_mask)


def test_the_totals_of_the_store_equal_the_labels_record(scenes, built):
    rec = g0x_record(scenes, built)
    labels, geoms = [built[s][0] for s in SIDS], [scenes[s].geom for s in SIDS]
    assert xp2labels.check_against_g0x(token(), labels, geoms, rec) == []
    per = rec["results"][2]["details"]
    assert (per["n_ships"], per["n_near"]) == (6, 1)  # the ship at column 797


def test_every_total_that_differs_from_the_labels_record_is_named_without_a_position(scenes, built):
    rec, geoms = g0x_record(scenes, built), [scenes[s].geom for s in SIDS]
    labels = {s: built[s][0] for s in SIDS}

    def found(**changed):
        texts = xp2labels.check_against_g0x(token(), [changed.get(f"s{i}", labels[s]) for i, s in enumerate(SIDS)],
                                            geoms, rec)
        assert texts and all(re.fullmatch(r"item 1[24] [a-z_0-9.]+: logged \S+, now \S+", x) for x in texts), texts
        numbers = {n for x in texts for n in re.findall(r"(?:logged|now) ([0-9.]+)", x)}
        assert not numbers & {"500", "510", "600", "797", "300", "900"}
        return texts
    moved = found(s0=with_rows(scenes, SIDS[0], detect_scene_column={5: "700"}))  # away from the border
    assert moved == ["item 14 n_near: logged 1, now 0", f"item 14 per_scene.{SIDS[0]}.n_near: logged 1, now 0",
                     f"item 14 share: logged {1 / 6!r}, now 0.0"]
    other = found(s0=with_rows(scenes, SIDS[0], detect_scene_row={8: "abc"}))  # another error, the same number of them
    assert f"item 12 per_scene.{SIDS[0]}.outside_raster: logged 1, now 0" in other
    assert "item 12 total.unparseable_position: logged 1, now 2" in other and not any("n_errors" in x for x in other)
    one_less = found(s1=with_rows(scenes, SIDS[1], confidence={0: "LOW"}))  # a ship that became a LOW row
    assert f"item 14 per_scene.{SIDS[1]}.n_ships: logged 2, now 1" in one_less
    s = scenes[SIDS[1]]
    dropped = found(s1=xlabels.scene_labels(xlabels.rows_of_scene(scenes["df"], SIDS[1]).iloc[:1], s.geom, s.dec.vv,
                                            s.validity.unit_mask))
    assert f"item 12 per_scene.{SIDS[1]}.n_rows: logged 2, now 1" in dropped


def test_a_total_that_is_null_is_not_a_total_that_is_missing(scenes, built):
    """Scenes without ships have the share None."""
    labels, geoms = [built[SIDS[2]][0]], [scenes[SIDS[2]].geom]
    rec = json.loads(json.dumps({"results": [r.to_dict() for r in (xg0x.item12_label_errors(labels, ["public"]),
                                                                   xg0x.item14_cell_border(labels, geoms))]}))
    assert xp2labels.check_against_g0x(token(), labels, geoms, rec) == []
    assert rec["results"][1]["details"].pop("share") is None
    assert xp2labels.check_against_g0x(token(), labels, geoms, rec) == ["item 14 share: logged nothing, now None"]


@pytest.mark.parametrize("index, item", [(1, 12), (2, 14)])
def test_a_labels_record_without_one_of_the_two_results_differs(scenes, built, index, item):
    rec = g0x_record(scenes, built)
    del rec["results"][index]
    texts = xp2labels.check_against_g0x(token(), [built[s][0] for s in SIDS], [scenes[s].geom for s in SIDS], rec)
    assert texts and all(x.startswith(f"item {item} ") and "logged nothing" in x for x in texts)


# ------------------------------------------------------------------ writing and loading


def name_of(gate: str, sid: str) -> str:
    return f"cache/xview3_tlabels/open_{gate[:12]}/{sid}/labels.npz"


def path_of(gate: str, sid: str) -> Path:
    return xp2run.t_label_root() / f"open_{gate[:12]}" / sid / "labels.npz"


def store(built, gate: str = EARLY, utc: str = "2026-12-20T10:00:00Z", *, section=None, sealed=True, **fields) -> dict:
    """A store written by the module, with the records of labels-t and seal-labels in a phase2 section."""
    t, section = token(gate, **fields), {} if section is None else section
    files = xp2labels.write_t_labels(t, caches_of(built))
    section.setdefault("t_labels", {})[gate] = {
        "kind": "t_labels", "utc": utc, "t_order": SIDS, "caches": files, "gate_report_sha256": gate,
        "producer_hashes": xrun.module_hashes(xp2labels.P2_LABEL_PRODUCERS), **xp2labels.binding(t)}
    if sealed:
        section.setdefault("t_labels_read_only", {})[gate] = {"kind": "t_labels_read_only", "utc": utc, "by": gate}
    return section


def test_the_files_of_a_store(built):
    t = token()
    files = xp2labels.write_t_labels(t, caches_of(built))
    assert list(files) == [name_of(EARLY, s) for s in SIDS]
    for sid in SIDS:
        p = path_of(EARLY, sid)
        assert files[name_of(EARLY, sid)] == {"sha256": xrun.sha256_file(p), "bytes": p.stat().st_size}
        arrays, meta = xrun.read_cache_npz(p)
        assert same((arrays, meta), built[sid][1:])
        prov = meta["provenance"]
        assert prov["kind"] == "labels" and prov["gate_report_sha256"] == EARLY
        assert prov["modules"] == xrun.module_hashes(xp2labels.P2_LABEL_PRODUCERS)


def test_a_store_is_written_once_and_the_same_bytes_are_accepted(built):
    t = token()
    first = xp2labels.write_t_labels(t, caches_of(built))
    stat = path_of(EARLY, SIDS[0]).stat()
    assert xp2labels.write_t_labels(t, caches_of(built)) == first
    assert path_of(EARLY, SIDS[0]).stat() == stat
    arrays, meta = built[SIDS[0]][1:]
    other = {**arrays, "distance_km": arrays["distance_km"] + 1.0}
    with pytest.raises(xrun.WriteOnceRefused):
        xp2labels.write_t_labels(t, {SIDS[0]: (other, meta)})
    assert path_of(EARLY, SIDS[0]).stat() == stat


def test_the_loader_returns_the_caches_the_files_the_seal_and_the_opening(built):
    section = store(built)
    got = xp2labels.load_t_labels(token(), section)
    assert list(got.caches) == SIDS and all(same(got.caches[s], built[s][1:]) for s in SIDS)
    assert got.files == {name_of(EARLY, s): xrun.sha256_file(path_of(EARLY, s)) for s in SIDS}
    assert got.seal_sha256 == x_cachelist.record_sha256(section["t_labels_read_only"][EARLY])
    assert got.opening == EARLY
    again = xp1cache.labels_from_cache(*got.caches[SIDS[0]])
    assert again.counts["ship"].tolist() == [[3, 1], [0, 0]]


def test_no_store_is_a_refusal_that_names_the_command():
    for section in ({}, {"t_labels": {}}, {"events": []}):
        for sealed in (True, False):
            with pytest.raises(xrun.RunRefused, match="run x_tlabels.py labels-t"):
                xp2labels.load_t_labels(token(), section, sealed=sealed)


@pytest.mark.parametrize("field, value", [("generation", 1), ("t_read_only_index", 8),
                                          ("t_cache_hashes_sha256", "e" * 64), ("labels_record_sha256", "e" * 64)])
def test_a_store_of_other_t_caches_or_another_labels_record_is_none(built, field, value):
    section = store(built)
    with pytest.raises(xrun.RunRefused, match="run x_tlabels.py labels-t"):
        xp2labels.load_t_labels(token(**{field: value}), section)
    xp2labels.load_t_labels(token(LATE, approved="2026-12-21T00:00:00Z", code_digest="9" * 64), section)  # not bound


def test_a_store_without_its_seal_is_for_seal_labels_alone(built):
    section = store(built, sealed=False)
    with pytest.raises(xrun.RunRefused, match="run x_tlabels.py seal-labels"):
        xp2labels.load_t_labels(token(), section)
    got = xp2labels.load_t_labels(token(), section, sealed=False)
    assert got.seal_sha256 is None and got.opening == EARLY and list(got.caches) == SIDS
    with pytest.raises(xrun.RunRefused, match="run x_tlabels.py labels-t"):  # of an earlier opening: never sealed there
        xp2labels.load_t_labels(token(LATE), section)
    store(built, section=section)
    xp2labels.load_t_labels(token(LATE), section)
    with pytest.raises(xrun.RunRefused, match="this opening has made no T label store: run x_tlabels.py labels-t"):
        xp2labels.load_t_labels(token(LATE), section, sealed=False)  # seal-labels seals no store of another


def test_the_newest_store_counts_whatever_the_order_of_the_log(built):
    """The log is written with sorted keys: here the later opening comes first in it."""
    section = store(built, EARLY, "2026-12-20T10:00:00Z")
    store(built, LATE, "2026-12-21T10:00:00Z", section=section)
    in_log = json.loads(json.dumps(section, sort_keys=True))
    assert list(in_log["t_labels"]) == [LATE, EARLY]
    assert xp2labels.load_t_labels(token(LATER_STILL), in_log).opening == LATE
    in_log["t_labels"][EARLY]["utc"] = "2026-12-22T10:00:00Z"
    assert xp2labels.load_t_labels(token(LATER_STILL), in_log).opening == EARLY
    in_log["t_labels"][EARLY]["generation"] = 1  # the newest one of these T caches
    assert xp2labels.load_t_labels(token(LATER_STILL), in_log).opening == LATE
    del in_log["t_labels_read_only"][LATE]
    in_log["t_labels"][EARLY].update(generation=0, utc="2026-12-20T10:00:00Z")
    with pytest.raises(xrun.RunRefused, match="has no seal"):  # an older sealed one does not take its place
        xp2labels.load_t_labels(token(LATER_STILL), in_log)


def test_the_store_of_the_opening_itself_comes_before_a_newer_one(built):
    """labels-t makes it only when no earlier store is accepted. With a clock that was set back an earlier one can have
    the later time; its changed producer would then be the refusal of every reader."""
    section = store(built, EARLY, "2026-12-22T10:00:00Z")
    section["t_labels"][EARLY]["producer_hashes"] = {"src/sarscreen/xlabels.py": "0" * 64}
    store(built, LATE, "2026-12-21T10:00:00Z", section=section)
    assert xp2labels.load_t_labels(token(LATE), section).opening == LATE
    with pytest.raises(xrun.RunRefused, match="xlabels.py changed"):
        xp2labels.load_t_labels(token(LATER_STILL), section)


def test_a_missing_or_changed_file_stops(built):
    section, names = store(built), [name_of(EARLY, s) for s in SIDS]
    p, q = path_of(EARLY, SIDS[0]), path_of(EARLY, SIDS[2])
    p.write_bytes(p.read_bytes() + b"x")
    q.rename(q.with_name("gone.npz"))
    for sealed in (True, False):
        with pytest.raises(xrun.RunStop) as e:
            xp2labels.load_t_labels(token(), section, sealed=sealed)
        assert e.value.record_fields == {"reason": "t_labels_changed", "files": [names[0], names[2]]}
        assert "stop and ask the author" in str(e.value) and names[0] in str(e.value)


def own_code(tmp_path, monkeypatch) -> Path:
    """The producers read from a copy that a test may change."""
    code = tmp_path / "code"
    for m in xp2labels.P2_LABEL_PRODUCERS:
        (code / m).parent.mkdir(parents=True, exist_ok=True)
        (code / m).write_bytes((PROJECT / m).read_bytes())
    monkeypatch.setattr(xrun, "_project", lambda project: code if project is None else Path(project))
    return code


@pytest.mark.parametrize("module", ["src/sarscreen/xp2labels.py", "scripts/x_tlabels.py", "src/sarscreen/xlabels.py"])
def test_a_changed_producer_refuses_before_a_file_is_looked_at(built, tmp_path, monkeypatch, module):
    code = own_code(tmp_path, monkeypatch)
    section = store(built)
    path_of(EARLY, SIDS[1]).unlink()
    with pytest.raises(xrun.RunStop):
        xp2labels.load_t_labels(token(), section)
    (code / module).write_bytes((code / module).read_bytes() + b"# a fix\n")
    with pytest.raises(xrun.RunRefused, match="run x_tlabels.py labels-t") as e:
        xp2labels.load_t_labels(token(), section)
    assert module in str(e.value) and not isinstance(e.value, xrun.WriteOnceRefused)


def test_the_producers_are_those_of_the_record_not_of_the_files(built, tmp_path, monkeypatch):
    """The files may have been written after a change that labels-t no longer saw; the record says what made them."""
    own_code(tmp_path, monkeypatch)
    section = store(built)
    section = copy.deepcopy(section)
    section["t_labels"][EARLY]["producer_hashes"]["src/sarscreen/xlabels.py"] = "0" * 64
    with pytest.raises(xrun.RunRefused, match="src/sarscreen/xlabels.py"):
        xp2labels.load_t_labels(token(), section)


# ------------------------------------------------------------------ source scans


def callers(name: str) -> set:
    """The project files (tests excluded) that call ``name``, without the one that defines it."""
    out = set()
    for p in [*(PROJECT / "src" / "sarscreen").glob("*.py"), *(PROJECT / "scripts").glob("*.py")]:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and name in (getattr(node.func, a, None) for a in ("attr", "id")):
                out.add(p.name)
    return out


def test_who_reads_labels_and_who_combines_them_with_masks():
    """QA2: the label file and the functions of items 13 and 15 have no other caller than these ([R8a] item13_report:
    the item 13 shares of xp2secondary.run_far, R8A_SHEET.md section 5.2, as the CALLERS table of test_xp2calib.py)."""
    assert callers("read_label_file") == {"x_g0x.py", "x_phase1.py", "x_tlabels.py"}
    assert callers("t_label_root") == {"xp2labels.py"}
    assert callers("item15_no_sea_ships") == {"xphase1.py", "x_tlabels.py"}
    assert callers("item13_scene") == {"x_tlabels.py"} and callers("item13_report") == {"xp2secondary.py"}
    assert callers("write_t_labels") == {"x_tlabels.py"} and callers("t_label_cache") == {"x_tlabels.py"}


def test_no_producer_of_the_t_caches_names_a_module_of_the_outcomes():
    for m in xp2run.INFER_PRODUCERS:
        text = (PROJECT / m).read_text(encoding="utf-8")
        assert not any(n in text for n in ("xp2labels", "xp2calib", "xgates", "x_tlabels", "x_calib", "x_outcome")), m


def test_the_source_writes_no_log_record_and_names_no_path():
    for text in ("append_event", "write_once(", "supersede_file", "move_to_trash", "Rerun(", "unlink", "rmtree",
                 "os.remove", "/Users/", "://"):
        assert text not in SOURCE, text
    assert SOURCE.isascii() and max(len(x) for x in SOURCE.splitlines()) <= 120
    assert rule_v3.LABEL_FILES["public"] not in SOURCE  # the label file is read by the script alone
