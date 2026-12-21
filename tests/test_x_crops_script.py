"""scripts/x_crops.py (code round R2a of xview3_dev/PHASE1_PLAN.md, section 3 P1-04, stage B) on synthetic D sets.

The world is the synthetic world of tests/test_x_phase1_script.py (a fake project, 20 synthetic D scenes behind
a synthetic gate, genuine G0-X records, then the whole R1 driver: check, pass A, c2x, pass B, g1 and verify),
with one change: the scene at D position B1_POS is 1,700 x 1,300 px (3 x 2 cells) and carries the label rows
of the crop tests (an object on the last row of a core and one on the first row of the core below, so each
box crosses into the neighbour core; an object at the shared corner of four cores; an object at the top edge
of the raster; a MEDIUM non-vessel; a LOW row inside an object core and a LOW-only core). Its five
object-bearing cores give exactly five crops, so the half-up rounding of answer B1 gives that scene one
validation crop where Python's round gives none.

The world is built once per module; the tests that write run on copies, with every default root of the tools
pointed into the copy. CPU only, no network, no skips.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import pytest

import _xsynth as xs
import test_x_phase1_script as p1
import x_crops
import x_download
import x_draw
import x_g0x
import x_holds
from sarscreen import rule_v3, xdetect, xp1cache, xroot, xrun, xview3

PROJECT = Path(__file__).resolve().parents[1]
GiB = 1 << 30
B1_POS = 8  # a D1 position without a special scene kind in the R1 world
B1_H, B1_W = 1700, 1300
B1_HIGH = [(799, 400), (805, 400), (400, 1000), (3, 900), (800, 800)]  # HIGH vessels (row, col)
B1_MEDIUM_NON_VESSEL = [(1650, 400)]
B1_LOW = [(500, 500), (1650, 1000)]  # inside the object core (1, 1); alone in core (3, 2)
STORE = "cache/xview3_crops"
LINE_RE = re.compile(r"^0 \d\.\d{6} \d\.\d{6} \d\.\d{6} \d\.\d{6}$")


# ------------------------------------------------------------------ the world


def b1_planes(sp: p1.Spec) -> dict:
    p = xs.make_planes(B1_H, B1_W, seed=100 + B1_POS, wedge_cols=sp.wedge_cols, land_cols=sp.land_cols,
                       n_targets=0)
    vv, vh = p["vv"].astype(np.float32), p["vh"].astype(np.float32)
    for r, c in B1_HIGH + B1_MEDIUM_NON_VESSEL:
        vv[r, c], vh[r, c] = 15.0, 8.0
    p["vv"], p["vh"] = vv.astype(np.float16), vh.astype(np.float16)
    p["targets"] = list(B1_HIGH + B1_MEDIUM_NON_VESSEL)
    valid = np.isfinite(xs.expected_planes(p["vv"], p["vh"])[0])
    assert all(valid[r, c] for r, c in B1_HIGH + B1_MEDIUM_NON_VESSEL + B1_LOW)
    return p


def scene_planes(i: int, sp: p1.Spec) -> dict:
    """The planes of D position i, exactly as the world writes them (regenerated on demand)."""
    if i == B1_POS:
        return b1_planes(sp)
    if sp.vh_strips:
        return p1.variant_planes(sp, 100 + i)
    return xs.make_planes(p1.H, p1.W, seed=100 + i, wedge_cols=sp.wedge_cols, land_cols=sp.land_cols, n_targets=4)


def build_crop_world(base: Path) -> p1.World:
    """p1.build_world with the scene at B1_POS replaced (see the module docstring)."""
    proj = base / "proj"
    info = p1.make_project(proj)
    order = info["order"]
    root, logs, phase1 = base / "data", base / "logs", base / "phase1"
    for p in (root, logs, phase1):
        p.mkdir(parents=True, exist_ok=True)
    specs = p1.scene_specs()
    assert specs[B1_POS] == p1.Spec(land_cols=specs[B1_POS].land_cols) and B1_POS < p1.N_DECIDED
    w = p1.World(base, proj, root, logs, phase1, order, specs, {}, {})
    frames = []
    for i, sid in enumerate(order):
        sp = specs[i]
        sc = xs.write_scene(root, "validation", sid, seed=100 + i, land_cols=sp.land_cols, wedge_cols=sp.wedge_cols,
                            raster_type=sp.raster_type, with_bathy=sp.with_bathy, n_targets=4,
                            planes=scene_planes(i, sp))
        w.targets[sid] = list(sc.targets)
        if i == B1_POS:
            w.contours[sid] = [p1._contour_at(B1_W - sp.land_cols, h=B1_H)]
            frames.append(xs.label_rows(sc, [r for r, _ in B1_HIGH], [c for _, c in B1_HIGH]))
            frames.append(xs.label_rows(sc, [r for r, _ in B1_MEDIUM_NON_VESSEL],
                                        [c for _, c in B1_MEDIUM_NON_VESSEL], confidence="MEDIUM", is_vessel="False"))
            frames.append(xs.label_rows(sc, [r for r, _ in B1_LOW], [c for _, c in B1_LOW], confidence="LOW"))
            continue
        w.contours[sid] = p1.contours_of(sp)
        rows, cols = zip(*sc.targets)
        frames.append(xs.label_rows(sc, list(rows), list(cols)))
        frames.append(xs.label_rows(sc, [rows[0] + 3], [cols[0] + 3], confidence="LOW"))
        if i == p1.POS_MISALIGNED:
            frames.append(xs.label_rows(sc, [p1.LAND_SHIP[0]], [p1.LAND_SHIP[1]]))
            w.targets[sid].append(p1.LAND_SHIP)
    xs.write_label_csv(w.labels, *frames)
    w.shoreline.parent.mkdir(parents=True, exist_ok=True)
    xs.write_shoreline_archive(w.shoreline, {s: w.contours[s] for s in order})
    w.expected_sha1 = {"label": hashlib.sha1(w.labels.read_bytes()).hexdigest(),
                       "shoreline": hashlib.sha1(w.shoreline.read_bytes()).hexdigest()}
    with open(root / x_download.LOG_NAME, "w", encoding="utf-8") as f:
        for s in order:
            f.write(json.dumps({"status": "accepted", "scene": s, "split": "validation", "sha1": info["sha1"][s],
                                "started_utc": "2026-12-08T10:00:00Z"}) + "\n")
    return w


def run_crops(w: p1.World, *argv: str) -> int:
    return x_crops.main(list(argv), project=w.proj)


@pytest.fixture(scope="module")
def cworlds(tmp_path_factory):
    """Two snapshots, built once: "done" (the whole R1 pipeline, no crop store) and "crops" (x_crops run on a
    copy of it). The defaults point into each snapshot while it is built."""
    base = tmp_path_factory.mktemp("x_crops_world")
    with pytest.MonkeyPatch.context() as mp:
        d = build_crop_world(base / "done")
        p1.point_defaults(mp, d)
        p1.run_g0x(d)
        p1.full_pipeline(d)
    with pytest.MonkeyPatch.context() as mp:
        c = d.copy(base / "crops")
        p1.point_defaults(mp, c)
        assert run_crops(c) == 0
    return {"done": d, "crops": c}


def _copy(cworlds, name, tmp_path, monkeypatch) -> p1.World:
    w = cworlds[name].copy(tmp_path / "w")
    p1.point_defaults(monkeypatch, w)
    return w


@pytest.fixture
def dw(cworlds, tmp_path, monkeypatch) -> p1.World:
    """A fresh copy of the R1 snapshot (no crop store) with every default pointed into it."""
    return _copy(cworlds, "done", tmp_path, monkeypatch)


@pytest.fixture
def cw(cworlds, tmp_path, monkeypatch) -> p1.World:
    """A fresh copy of the snapshot after the crop run."""
    return _copy(cworlds, "crops", tmp_path, monkeypatch)


@pytest.fixture
def snap(cworlds) -> p1.World:
    """The crop snapshot itself, read only (nothing may write to it)."""
    return cworlds["crops"]


# ------------------------------------------------------------------ helpers


def store_of(w: p1.World) -> Path:
    return w.phase1.joinpath(*STORE.split("/"))


def manifest_of(w: p1.World) -> dict:
    return json.loads((store_of(w) / "manifest.json").read_text(encoding="utf-8"))


def log_path(w: p1.World) -> Path:
    """The validation G0-X log of the world (read from its own folder, so the read-only snapshot needs no
    pointed defaults)."""
    return w.logs / x_holds.G0X_LOG_REL["validation"]


def section(w: p1.World) -> dict:
    p = log_path(w)
    return (json.loads(p.read_text(encoding="utf-8")).get("phase1") or {}) if p.is_file() else {}


def store_hashes(w: p1.World) -> Dict[str, str]:
    root = store_of(w)
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def label_table(w: p1.World) -> pd.DataFrame:
    df = pd.read_csv(w.labels, dtype=str)
    df["r"] = df["detect_scene_row"].astype(int)
    df["c"] = df["detect_scene_column"].astype(int)
    return df


def validity_npz(w: p1.World, sid: str) -> dict:
    arrays, _ = xrun.read_cache_npz(w.phase1 / "cache" / "xview3" / sid / "validity.npz")
    return arrays


def scene_caches(w: p1.World, sid: str):
    root = w.phase1 / "cache" / "xview3" / sid
    va, vm = xrun.read_cache_npz(root / "validity.npz")
    la, lm = xrun.read_cache_npz(root / "labels.npz")
    return xp1cache.validity_from_cache(va), xp1cache.labels_from_cache(la, lm)


def expected_tuples(w: p1.World) -> List[tuple]:
    """The core tuples computed here from the label file and the unit masks (not through the script): units in
    row-major order, scenes in D order; n_objects = HIGH and MEDIUM rows in the core, n_any = rows of any
    confidence (the world has no label error, pass A would have stopped)."""
    df = label_table(w)
    out = []
    for k, sid in enumerate(w.order):
        um = validity_npz(w, sid)["unit_mask"]
        rows = df[df["scene_id"] == sid]
        hm = rows["confidence"].isin(["HIGH", "MEDIUM"]).to_numpy()
        cell = list(zip((rows["r"] // 800).to_numpy(), (rows["c"] // 800).to_numpy()))
        for i, j in zip(*np.nonzero(um)):
            inside = np.array([(a, b) == (i, j) for a, b in cell], dtype=bool)
            out.append((k, int(i) + 1, int(j) + 1, int((inside & hm).sum()), int(inside.sum())))
    return out


def expected_boxes(w: p1.World, sid: str, r: int, c: int) -> List[tuple]:
    """(cx, cy, w, h) normalised, computed here: the 20 x 20 square around (col + 0.5, row + 0.5) of every HIGH or
    MEDIUM row of the scene (file order), clipped to the core, kept with >= 50% inside and both sides >= 2."""
    df = label_table(w)
    rows = df[(df["scene_id"] == sid) & df["confidence"].isin(["HIGH", "MEDIUM"])]
    y0, x0 = 800 * (r - 1), 800 * (c - 1)
    out = []
    for row, col in zip(rows["r"], rows["c"]):
        bx0, by0 = col + 0.5 - 10 - x0, row + 0.5 - 10 - y0
        cx0, cy0 = min(max(bx0, 0.0), 800.0), min(max(by0, 0.0), 800.0)
        cx1, cy1 = min(max(bx0 + 20, 0.0), 800.0), min(max(by0 + 20, 0.0), 800.0)
        bw, bh = cx1 - cx0, cy1 - cy0
        if bw * bh >= 200.0 and bw >= 2 and bh >= 2:
            out.append(((cx0 + bw / 2) / 800, (cy0 + bh / 2) / 800, bw / 800, bh / 800))
    return out


def parse_label(text: str) -> List[tuple]:
    lines = text.splitlines()
    assert all(LINE_RE.match(x) for x in lines), lines
    return [tuple(float(v) for v in x.split()[1:]) for x in lines]


def same_boxes(a: List[tuple], b: List[tuple]) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= 1.0000001e-6 for p, q in zip(a, b) for x, y in zip(p, q))


def crops_by_unit(m: dict) -> Dict[tuple, dict]:
    return {(e["scene"], e["unit"][0], e["unit"][1]): e for e in m["crops"]}


def b1(w: p1.World) -> str:
    return w.order[B1_POS]


def events_since(w: p1.World, n: int) -> List[dict]:
    return (section(w).get("events") or [])[n:]


# ------------------------------------------------------------------ the store, the record and the manifest


def test_the_run_writes_the_store_the_manifest_and_the_record_before_its_summary(snap):
    sec = section(snap)
    rec = sec["crops"]
    assert rec["kind"] == "crops" and rec["tool"] == "scripts/x_crops.py" and rec["store"] == STORE
    assert not [e for e in sec.get("events") or [] if e["kind"] in ("stop", "internal_error", "disk_pause")]
    root = store_of(snap)
    for name in ("manifest.json", "data.yaml", "val.txt"):
        assert (root / name).is_file()
    assert rec["manifest_sha256"] == hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    m = manifest_of(snap)
    assert m["files"] == {"data.yaml": hashlib.sha256((root / "data.yaml").read_bytes()).hexdigest(),
                          "val.txt": hashlib.sha256((root / "val.txt").read_bytes()).hexdigest()}
    assert rec["data_yaml_sha256"] == m["files"]["data.yaml"] and rec["val_list_sha256"] == m["files"]["val.txt"]
    summary = xrun.phase1_summary_path(log_path(snap)).read_text(encoding="utf-8")
    assert "x_crops" in summary and rec["manifest_sha256"] in summary
    # every file of the store is in the manifest, and nothing else is there
    listed = {e["image"] for e in m["crops"]} | {e["label"] for e in m["crops"]} | {"manifest.json", "data.yaml",
                                                                                   "val.txt"}
    assert set(store_hashes(snap)) == listed
    for e in m["crops"]:
        assert hashlib.sha256((root / e["image"]).read_bytes()).hexdigest() == e["image_sha256"]
        assert hashlib.sha256((root / e["label"]).read_bytes()).hexdigest() == e["label_sha256"]
    # the record names the inputs (the caches it read) and no link or absolute path
    assert set(rec["inputs"]) == {f"cache/xview3/{s}/{k}.npz" for s in snap.order
                                  for k in ("geometry", "validity", "labels")}
    text = json.dumps(rec) + json.dumps(m)
    assert "://" not in text and str(snap.base) not in text and not re.search(r'"/', text)


def test_core_tuples_follow_the_units_and_the_label_sets(snap):
    tuples = []
    for k, sid in enumerate(snap.order):
        validity, labels = scene_caches(snap, sid)
        tuples += x_crops.core_tuples(k, validity, labels)
    assert tuples == expected_tuples(snap)
    by = {(t[0], t[1], t[2]): t for t in tuples}
    assert by[(B1_POS, 3, 2)][3:] == (0, 1)  # the LOW-only core: no object, one row of any confidence
    assert by[(B1_POS, 1, 1)][3:] == (1, 2)  # one object and the LOW row
    assert by[(B1_POS, 2, 2)][3:] == (1, 1)  # the corner object belongs to the core (2, 2)
    assert by[(B1_POS, 3, 1)][3:] == (1, 1)  # the MEDIUM non-vessel is an object
    with pytest.raises(ValueError):
        bad = scene_caches(snap, b1(snap))[1]
        bad.counts["object"][0, 0] = bad.counts["any"][0, 0] + 1  # more objects than rows
        x_crops.core_tuples(0, scene_caches(snap, b1(snap))[0], bad)


def test_counts_without_a_cap_take_every_object_core_and_the_empties(snap):
    rec, m = section(snap)["crops"], manifest_of(snap)
    tuples = expected_tuples(snap)
    n_obj = sum(1 for t in tuples if t[3] >= 1)
    n_empty = sum(1 for t in tuples if t[4] == 0)
    n_low_only = sum(1 for t in tuples if t[3] == 0 and t[4] > 0)
    assert n_obj <= rule_v3.CROP_CAP and n_low_only >= 1
    plan = xdetect.plan_crops(tuples, seed=0, cap=1500, val_share=0.10)
    assert rec["capped"] is False and plan.capped is False
    assert (rec["n_object_cores"], rec["n_empty_cores"], rec["n_low_only_cores"], rec["n_units"]) == (
        n_obj, n_empty, n_low_only, len(tuples))
    assert rec["n_object_crops"] == n_obj and rec["n_empty_crops"] == min(n_obj, n_empty)
    want = {(snap.order[k], r, c, "train") for k, r, c in plan.train} | {(snap.order[k], r, c, "val")
                                                                          for k, r, c in plan.val}
    assert {(e["scene"], e["unit"][0], e["unit"][1], e["split"]) for e in m["crops"]} == want
    assert rec["n_crops"] == len(m["crops"]) == len(want) == rec["n_train"] + rec["n_val"]
    assert rec["splits"]["train"]["n_crops"] == rec["n_train"] and rec["splits"]["val"]["n_crops"] == rec["n_val"]
    kinds = {e["kind"] for e in m["crops"]}
    assert kinds == {"object", "empty"}
    assert all((e["n_objects"] >= 1) == (e["kind"] == "object") for e in m["crops"])
    assert all(e["n_any"] == 0 for e in m["crops"] if e["kind"] == "empty")
    assert rec["n_boxes"] == sum(e["n_boxes"] for e in m["crops"])
    assert [e["name"] for e in m["crops"]] == [x_crops.crop_name(e["scene"], *e["unit"]) for e in m["crops"]]
    # canonical order: D order, then row-major
    keys = [(snap.order.index(e["scene"]), e["unit"][0], e["unit"][1]) for e in m["crops"]]
    assert keys == sorted(keys)


def test_low_only_cores_are_neither_object_nor_empty_crops(snap):
    m = manifest_of(snap)
    units = set(crops_by_unit(m))
    low_only = [(snap.order[t[0]], t[1], t[2]) for t in expected_tuples(snap) if t[3] == 0 and t[4] > 0]
    assert (b1(snap), 3, 2) in low_only
    assert not units & set(low_only)
    sc = {s["scene"]: s for s in m["scenes"]}[b1(snap)]
    assert (sc["n_units"], sc["n_object_cores"], sc["n_empty_cores"], sc["n_low_only_cores"]) == (6, 5, 0, 1)


def test_a_small_cap_applies_with_an_equal_number_of_empties_and_scenes_without_crops_are_listed(dw, monkeypatch):
    monkeypatch.setattr(x_crops, "CROP_CAP", 3)
    assert run_crops(dw) == 0
    rec, m = section(dw)["crops"], manifest_of(dw)
    tuples = expected_tuples(dw)
    plan = xdetect.plan_crops(tuples, seed=0, cap=3, val_share=0.10)
    assert rec["capped"] is True and rec["cap"] == 3 and m["cap"] == 3
    assert rec["n_object_cores"] == sum(1 for t in tuples if t[3] >= 1) > 3
    assert rec["n_object_crops"] == 3 and rec["n_empty_crops"] == 3 and len(m["crops"]) == 6
    want = {(dw.order[k], r, c) for k, r, c in plan.train + plan.val}
    assert set(crops_by_unit(m)) == want
    # an entry for every D scene, in D order, also for the scenes without a crop
    assert [s["scene"] for s in m["scenes"]] == dw.order == m["d_order"]
    without = [s for s in m["scenes"] if s["n_crops"] == 0]
    assert len(without) >= 14
    for s in without:
        assert s["n_train"] == s["n_val"] == s["n_boxes"] == 0 and s["n_units"] >= 1
    assert sum(s["n_crops"] for s in m["scenes"]) == 6
    assert rec["n_scenes_without_crop"] == len(without)


# ------------------------------------------------------------------ labels


def test_label_files_hold_every_object_box_of_the_scene_and_no_low_row(snap):
    m = manifest_of(snap)
    root = store_of(snap)
    for e in m["crops"]:
        text = (root / e["label"]).read_text(encoding="ascii")
        got = parse_label(text)
        assert same_boxes(got, expected_boxes(snap, e["scene"], *e["unit"])), e["name"]
        assert len(got) == e["n_boxes"]
        if e["kind"] == "empty":
            assert text == ""
    by = crops_by_unit(m)
    s = b1(snap)
    lab = {u: parse_label((root / by[(s,) + u]["label"]).read_text()) for u in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]}
    # (1, 1): the object on row 799 keeps its box clipped at the core edge (10.5 of 20 px inside, 52.5%); the
    # object on row 805 (22.5% inside) and the LOW row get none
    assert same_boxes(lab[(1, 1)], [(400.5 / 800, 794.75 / 800, 20 / 800, 10.5 / 800)])
    # (2, 1): the object on row 805, clipped (77.5% inside); the neighbour on row 799 is 47.5% inside: no box
    assert same_boxes(lab[(2, 1)], [(400.5 / 800, 7.75 / 800, 20 / 800, 15.5 / 800)])
    # (1, 2): a whole box and the top-edge object clipped at the raster edge (13.5 of 20 px)
    assert same_boxes(lab[(1, 2)], [(200.5 / 800, 400.5 / 800, 0.025, 0.025), (100.5 / 800, 6.75 / 800, 0.025,
                                                                              13.5 / 800)])
    # (2, 2): the object at the corner of four cores is 27.6% inside its own core: an object core without a box
    assert lab[(2, 2)] == [] and by[(s, 2, 2)]["n_objects"] == 1 and by[(s, 2, 2)]["kind"] == "object"
    # (3, 1): the MEDIUM non-vessel is boxed (one class for vessels and non-vessels)
    assert same_boxes(lab[(3, 1)], [(400.5 / 800, 50.5 / 800, 0.025, 0.025)])
    assert m["class_names"] == ["object"]


def test_neighbour_unit_objects_reach_the_box_rule_and_never_pass_its_50_percent(snap, monkeypatch):
    validity, labels = scene_caches(snap, b1(snap))
    text, n = x_crops.crop_label_text(labels, 2, 1)
    assert n == 1 and len(parse_label(text)) == 1
    # every object of the scene reaches crop_labels: with the share lowered below 47.5% the neighbour's box on
    # row 799 (9.5 of 20 px inside the core below) appears; a builder that boxed only the core's own objects
    # would still give one box
    monkeypatch.setattr(rule_v3, "BOX_MIN_INSIDE_SHARE", 0.45)
    text2, n2 = x_crops.crop_label_text(labels, 2, 1)
    assert n2 == 2
    assert same_boxes(parse_label(text2), [(400.5 / 800, 4.75 / 800, 0.025, 9.5 / 800),
                                           (400.5 / 800, 7.75 / 800, 0.025, 15.5 / 800)])
    monkeypatch.setattr(rule_v3, "BOX_MIN_INSIDE_SHARE", 0.5)
    # the most a neighbour core's object can have inside is 9.5 of 20 px along the crossing axis
    for row in (799, 800):
        rows = xdetect.crop_labels(np.array([[390.5, row + 0.5 - 10, 410.5, row + 0.5 + 10]]), 800 if row < 800 else 0,
                                   0, 800)
        assert len(rows) == 0
    assert x_crops.crop_label_text(labels, 3, 2) == ("", 0)  # LOW-only core: no box


def test_label_text_format_is_the_version_2_format():
    rows = np.array([[0, 0.5, 0.25, 0.025, 0.0125], [0, 1.0, 0.0, 0.025, 0.025]])
    assert xdetect.yolo_label_text(rows) == "0 0.500000 0.250000 0.025000 0.012500\n0 1.000000 0.000000 0.025000 0.025000\n"


# ------------------------------------------------------------------ images


def test_pngs_round_trip_losslessly_and_equal_the_network_window_of_the_scene(snap):
    m = manifest_of(snap)
    root = store_of(snap)
    planes: Dict[str, tuple] = {}
    for e in m["crops"]:
        i = snap.order.index(e["scene"])
        if e["scene"] not in planes:
            p = scene_planes(i, snap.specs[i])
            planes[e["scene"]] = xs.expected_planes(p["vv"], p["vh"])
        vv, vh = planes[e["scene"]]
        r, c = e["unit"]
        assert e["origin"] == [800 * (r - 1), 800 * (c - 1)]
        want = xdetect.network_window(vv, vh, 800 * (r - 1), 800 * (c - 1), 800)
        got = cv2.imread(str(root / e["image"]), cv2.IMREAD_UNCHANGED)
        assert got.dtype == np.uint8 and got.shape == (800, 800, 3)
        assert np.array_equal(got, want), e["name"]
    # the B1 scene's bottom cores reach past the raster: rows beyond row 1,699 are 0 in every channel
    s = b1(snap)
    got = cv2.imread(str(root / crops_by_unit(m)[(s, 3, 1)]["image"]), cv2.IMREAD_UNCHANGED)
    assert not got[100:].any() and got[:100].any()
    # channel order (g_VV, g_VH, g_mean): the bright target at (400, 1000) of core (1, 2)
    got = cv2.imread(str(root / crops_by_unit(m)[(s, 1, 2)]["image"]), cv2.IMREAD_UNCHANGED)
    g = lambda x: int(np.clip(np.rint(255 * (x + 50) / 60), 0, 255))  # noqa: E731
    assert tuple(int(v) for v in got[400, 200]) == (g(15.0), g(8.0), g((15.0 + 8.0) / 2))


def test_a_png_that_does_not_read_back_identically_is_a_stop(dw, monkeypatch):
    real = cv2.imread

    def flipped(path, flags=None):
        a = real(path, flags) if flags is not None else real(path)
        if a is not None:
            a = a.copy()
            a[0, 0, 0] ^= 1
        return a

    monkeypatch.setattr(cv2, "imread", flipped)
    n = len(section(dw).get("events") or [])
    assert run_crops(dw) == 4
    ev = events_since(dw, n)
    assert [e["kind"] for e in ev] == ["stop"] and ev[0]["reason"] == "png_round_trip"
    assert "crops" not in section(dw)
    assert not [k for k in store_hashes(dw) if k.endswith(".png")]
    assert not [p for p in store_of(dw).rglob("*") if p.name.startswith(".")]


# ------------------------------------------------------------------ validation split and data files


def test_validation_is_stratified_by_scene_with_half_up_rounding_and_never_in_training(snap):
    m = manifest_of(snap)
    rec = section(snap)["crops"]
    for s in m["scenes"]:
        assert s["n_val"] == (s["n_crops"] + 5) // 10 and s["n_train"] == s["n_crops"] - s["n_val"]
    sc = {s["scene"]: s for s in m["scenes"]}[b1(snap)]
    assert sc["n_crops"] == 5 and sc["n_val"] == 1 and round(0.10 * 5) == 0  # B1 at crop level
    val = [e for e in m["crops"] if e["split"] == "val"]
    train = [e for e in m["crops"] if e["split"] == "train"]
    assert len(val) == rec["n_val"] == sum(s["n_val"] for s in m["scenes"]) >= 1
    assert not {e["name"] for e in val} & {e["name"] for e in train}
    assert not {(e["scene"], tuple(e["unit"])) for e in val} & {(e["scene"], tuple(e["unit"])) for e in train}
    root = store_of(snap)
    assert sorted(p.stem for p in (root / "images" / "train").iterdir()) == sorted(e["name"] for e in train)
    assert sorted(p.stem for p in (root / "images" / "val").iterdir()) == sorted(e["name"] for e in val)
    assert sorted(p.stem for p in (root / "labels" / "train").iterdir()) == sorted(e["name"] for e in train)
    assert sorted(p.stem for p in (root / "labels" / "val").iterdir()) == sorted(e["name"] for e in val)
    assert all(e["image"] == f"images/val/{e['name']}.png" and e["label"] == f"labels/val/{e['name']}.txt"
               for e in val)
    assert (root / "val.txt").read_text(encoding="ascii") == "".join(f"./images/val/{e['name']}.png\n" for e in val)
    assert rec["val_share_exact"] == f"{len(val)}/{len(m['crops'])}"
    assert rec["val_share_realised"] == round(len(val) / len(m["crops"]), 6)


def test_data_yaml_names_relative_folders_and_the_one_class(snap):
    text = (store_of(snap) / "data.yaml").read_text(encoding="ascii")
    assert text == x_crops.data_yaml_text()
    lines = [x for x in text.splitlines() if x and not x.startswith("#")]
    assert lines == ["train: images/train", "val: images/val", "nc: 1", "names:", "  0: object"]
    assert "path:" not in text and "/Users" not in text and "://" not in text


# ------------------------------------------------------------------ refusals


def _no_record(w: p1.World, n_events: int) -> None:
    assert "crops" not in section(w)
    assert events_since(w, n_events) == []
    assert store_hashes(w) == {}


def test_a_failing_freeze_refuses_before_the_gate_and_any_read(dw, monkeypatch):
    calls = []

    def refuse(project):
        calls.append("verify_freeze")
        raise xroot.DataAccessRefused("frozen rule check failed (synthetic)")

    def no(*a, **k):
        raise AssertionError("called after a failed freeze check")

    monkeypatch.setattr(xroot, "verify_freeze", refuse)
    for owner, name in ((xroot, "open_gate"), (x_draw, "verify_freeze"), (xrun, "check_pins"),
                        (x_g0x, "scene_states"), (xview3, "locate_scene"), (xview3, "decode_scene")):
        monkeypatch.setattr(owner, name, no)
    before = dw.log.read_bytes()
    assert run_crops(dw) == 2
    assert calls == ["verify_freeze"] and dw.log.read_bytes() == before and store_hashes(dw) == {}


def test_an_edited_frozen_file_refuses(dw):
    before = dw.log.read_bytes()
    p1._write(dw.proj / x_draw.REQUIRED_LISTED[0], "edited after the freeze\n")
    assert run_crops(dw) == 2
    assert dw.log.read_bytes() == before and store_hashes(dw) == {}


def test_a_failing_gate_refuses_before_any_record(dw, monkeypatch):
    def refuse_gate(r=None, *, purpose="read", report=None):
        raise xroot.DataAccessRefused("the gate report is stale (synthetic)")

    monkeypatch.setattr(xroot, "open_gate", refuse_gate)
    before = dw.log.read_bytes()
    assert run_crops(dw) == 2
    assert dw.log.read_bytes() == before and store_hashes(dw) == {}


@pytest.mark.parametrize("root", ["public", "data/Public", "public.tgz", "public_shoreline"])
def test_the_public_split_is_refused_by_name_before_any_file_call(dw, monkeypatch, root):
    calls = []
    monkeypatch.setattr(xroot, "verify_freeze", lambda project: calls.append("freeze"))
    monkeypatch.setattr(xrun, "Phase1Log", lambda *a, **k: calls.append("log"))
    assert run_crops(dw, "--root", str(dw.base / root)) == 2
    assert calls == []


def test_the_real_data_root_is_refused_before_it_is_touched(dw, monkeypatch):
    """Test (19) for x_crops: --root naming the real data root is refused (exit 2) under the real-folder spy, with
    no file call on it, no record and no crop file. The author's list folder is never passed (decision D3)."""
    hits = xs.real_folder_spy(monkeypatch)
    before = dw.log.read_bytes()
    assert run_crops(dw, "--root", str(xroot.REAL_DATA_ROOT)) == 2
    assert run_crops(dw, "--root", str(xroot.REAL_DATA_ROOT / "validation")) == 2
    assert hits == [] and dw.log.read_bytes() == before and store_hashes(dw) == {}


def test_an_open_hold_refuses(dw):
    xrun.Phase1Log().append_event(xrun.make_record("stop", step="pass-a", reason="test_hold"))
    n = len(section(dw)["events"])
    assert run_crops(dw) == 2
    _no_record(dw, n)


@pytest.mark.parametrize("what", ["c2x", "pass_b", "pass_a", "verification", "failed_verification",
                                  "supersede_after_verification"])
def test_missing_or_unverified_r1_records_refuse(dw, what):
    sid = dw.order[3]

    def edit(data):
        sec = data["phase1"]
        if what == "c2x":
            del sec["c2x"]
        elif what == "pass_b":
            del sec["pass_b"][sid]
        elif what == "pass_a":
            del sec["pass_a"][sid]
        elif what == "verification":
            sec["events"] = [e for e in sec["events"] if e["kind"] != "verification"]
        elif what == "failed_verification":
            sec["events"].append(dict(sec["events"][-1], kind="verification", stage="p1", ok=False))
        else:
            sec["events"].append(xrun.make_record("supersede", file=f"cache/xview3/{sid}/bmax.npz", scene=sid,
                                                  old_sha256="0" * 64, moved_to="Trash/x", reason="r", fix="f"))

    p1.edit_log(dw, edit)
    n = len(section(dw)["events"])
    assert run_crops(dw) == 2
    _no_record(dw, n)


@pytest.mark.parametrize("what", ["c2x_input", "shared_input", "pass_b_input", "provenance"])
def test_stale_inputs_refuse(dw, what):
    sid = dw.order[2]

    def edit(data):
        sec = data["phase1"]
        caches = sec["pass_a"][sid]["caches"]
        if what == "c2x_input":
            sec["c2x"]["inputs"][f"cache/xview3/{sid}/labels.npz"] = "0" * 64  # an input of c2x, not of pass B
        elif what == "shared_input":
            caches["landmask"]["sha256"] = "0" * 64  # an input of c2x and pass B, not read by the crop builder
        elif what == "pass_b_input":
            sec["pass_b"][sid]["inputs"][f"cache/xview3/{sid}/bmax.npz"] = "0" * 64
        else:
            mods = caches["labels"]["provenance"]["modules"]
            mods[sorted(mods)[0]] = "0" * 64  # a producing module changed without a logged reason

    p1.edit_log(dw, edit)
    n = len(section(dw)["events"])
    assert run_crops(dw) == 2
    _no_record(dw, n)


@pytest.mark.parametrize("what", ["geometry", "value_counts", "validity"])
def test_a_decode_that_differs_from_the_verified_caches_is_a_stop(dw, monkeypatch, what):
    real_decode, real_geometry = xview3.decode_scene, xview3.scene_geometry

    def geometry(info, sid, split, *a, **k):
        g = real_geometry(info, sid, split, *a, **k)
        return dataclasses.replace(g, epsg=g.epsg + 1)

    def decode(files, infos, **k):
        dec = real_decode(files, infos, **k)
        if what == "value_counts":
            vc = dict(dec.value_counts)
            vc["n_valid"] = int(vc["n_valid"]) + 1
            return dataclasses.replace(dec, value_counts=vc)
        vv, vh = dec.vv.copy(), dec.vh.copy()
        vv[200:400, 300:500] = np.nan  # whole blocks invalid, the counts left as decoded
        vh[200:400, 300:500] = np.nan
        return dataclasses.replace(dec, vv=vv, vh=vh)

    if what == "geometry":
        monkeypatch.setattr(xview3, "scene_geometry", geometry)
    else:
        monkeypatch.setattr(xview3, "decode_scene", decode)
    n = len(section(dw)["events"])
    assert run_crops(dw) == 4
    ev = events_since(dw, n)
    assert [e["kind"] for e in ev] == ["stop"]
    assert ev[0]["reason"] == {"geometry": "geometry_changed", "value_counts": "decode_changed",
                               "validity": "validity_changed"}[what]
    assert ev[0]["scene"] in dw.order and "crops" not in section(dw)
    assert not [k for k in store_hashes(dw) if k.endswith(".png")]


def test_a_second_run_refuses_before_any_read_of_d_and_leaves_the_store_unchanged(cw, monkeypatch):
    before, rec = store_hashes(cw), section(cw)["crops"]
    n = len(section(cw)["events"])

    def no(*a, **k):
        raise AssertionError("a second run reads D")

    for owner, name in ((x_g0x, "scene_states"), (xview3, "locate_scene"), (xview3, "decode_scene")):
        monkeypatch.setattr(owner, name, no)
    assert run_crops(cw) == 2
    assert store_hashes(cw) == before and section(cw)["crops"] == rec and events_since(cw, n) == []


def test_foreign_files_in_the_store_refuse(dw):
    extra = store_of(dw) / "images" / "train" / "foreign.png"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"not a crop")
    n = len(section(dw)["events"])
    assert run_crops(dw) == 2
    assert "crops" not in section(dw) and events_since(dw, n) == []
    assert list(store_hashes(dw)) == ["images/train/foreign.png"]


# ------------------------------------------------------------------ disk guard, resume and supersede


def test_a_disk_pause_at_start_exits_3_with_a_disk_pause_record(dw, monkeypatch):
    p1.point_defaults(monkeypatch, dw, free_gib=62.0)
    n = len(section(dw)["events"])
    assert run_crops(dw) == 3
    ev = events_since(dw, n)
    assert [e["kind"] for e in ev] == ["disk_pause"] and ev[0]["guard"] == "start" and ev[0]["step"] == "crops"
    assert ev[0]["planned_bytes"] > 0
    assert "crops" not in section(dw) and store_hashes(dw) == {}


def test_a_pause_before_a_file_then_a_resume_gives_the_same_store(dw, snap, monkeypatch):
    calls = []

    def reader(p):
        calls.append(1)
        return int(500 * GiB) if len(calls) <= 4 else int(60 * GiB)

    monkeypatch.setattr(xrun, "FREE_DISK_READER", reader)
    n = len(section(dw)["events"])
    assert run_crops(dw) == 3
    ev = events_since(dw, n)
    assert [e["kind"] for e in ev] == ["disk_pause"] and ev[0]["guard"] == "pre_write"
    written = store_hashes(dw)
    assert len(written) == 3 and "crops" not in section(dw)
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(500 * GiB))
    assert run_crops(dw) == 0
    rec = section(dw)["crops"]
    assert rec["files"]["existed"] == 3 and rec["files"]["written"] == len(store_hashes(snap)) - 3
    assert store_hashes(dw) == store_hashes(snap)
    assert rec["manifest_sha256"] == section(snap)["crops"]["manifest_sha256"]


def test_a_planned_file_that_differs_on_resume_is_a_stop(dw, monkeypatch):
    calls = []
    monkeypatch.setattr(xrun, "FREE_DISK_READER",
                        lambda p: (calls.append(1), int(500 * GiB) if len(calls) <= 6 else int(60 * GiB))[1])
    assert run_crops(dw) == 3
    labels = [k for k in store_hashes(dw) if k.startswith("labels/")]
    assert labels
    (store_of(dw) / labels[0]).write_text("0 0.5 0.5 0.1 0.1\n")
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(500 * GiB))
    n = len(section(dw)["events"])
    assert run_crops(dw) == 4
    ev = events_since(dw, n)
    assert [e["kind"] for e in ev] == ["stop"] and ev[0]["reason"] == "resume_mismatch"
    assert ev[0]["file"] == f"{STORE}/{labels[0]}" and "crops" not in section(dw)


def test_a_supersede_replaces_the_whole_store_only_after_a_logged_fix(cw):
    old = section(cw)["crops"]
    before = store_hashes(cw)
    n = len(section(cw)["events"])
    assert run_crops(cw, "--supersede", "--reason", "crop builder fix") == 2  # no --fix
    assert run_crops(cw, "--reason", "r", "--fix", "f") == 2  # --reason without --supersede
    assert run_crops(cw, "--supersede", "--reason", "r", "--fix", "DEVIATIONS entry 26") == 2  # gate unchanged
    assert events_since(cw, n) == [] and store_hashes(cw) == before
    p1.bump_gate(cw)
    assert run_crops(cw, "--supersede", "--reason", "crop builder fix", "--fix", "DEVIATIONS entry 26") == 0
    sec = section(cw)
    sup = [e for e in events_since(cw, n) if e["kind"] == "supersede"]
    assert len(sup) == 1 and sup[0]["file"] == STORE and sup[0]["old_sha256"] == old["manifest_sha256"]
    assert sup[0]["moved_to"].startswith("Trash/x_phase1_superseded_xview3_crops_")
    trash = cw.phase1 / "Trash" / sup[0]["moved_to"].split("/", 1)[1]
    assert trash.is_dir() and (trash / "manifest.json").is_file()
    assert sec["crops"]["gate_report_sha256"] != old["gate_report_sha256"]
    assert sec["crops"]["manifest_sha256"] == old["manifest_sha256"] and store_hashes(cw) == before
    assert [r["key"] for r in sec["reruns"]] == [["crops"]] and sec["reruns"][0]["previous"] == old
    assert sec["crops"]["superseded"] is True


def test_supersede_without_a_record_refuses(dw):
    p1.bump_gate(dw)
    n = len(section(dw)["events"])
    assert run_crops(dw, "--supersede", "--reason", "r", "--fix", "f") == 2
    _no_record(dw, n)


# ------------------------------------------------------------------ writes stay in the temporary roots


def test_nothing_is_written_outside_the_temporary_roots(dw, tmp_path, monkeypatch):
    allowed = os.path.realpath(str(tmp_path))
    hits: List[tuple] = []

    def outside(p) -> bool:
        if not isinstance(p, (str, bytes, os.PathLike)):
            return False
        rp = os.path.realpath(os.fsdecode(os.fspath(p)))
        return not (rp == allowed or rp.startswith(allowed + os.sep))

    def wrap(owner, attr, check):
        orig = getattr(owner, attr)

        def spied(*a, **k):
            for p in check(a, k):
                if outside(p):
                    hits.append((attr, os.fsdecode(os.fspath(p))))
            return orig(*a, **k)

        monkeypatch.setattr(owner, attr, spied)

    def open_check(a, k):
        mode = a[1] if len(a) > 1 else k.get("mode", "r")
        return [a[0]] if isinstance(mode, str) and any(ch in mode for ch in "wax+") else []

    def os_open_check(a, k):
        flags = a[1] if len(a) > 1 else k.get("flags", 0)
        return [a[0]] if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) else []

    wrap(builtins, "open", open_check)
    wrap(io, "open", open_check)
    wrap(os, "open", os_open_check)
    for attr in ("replace", "rename"):
        wrap(os, attr, lambda a, k: list(a[:2]))
    for attr in ("mkdir", "makedirs", "unlink", "remove", "rmdir"):
        wrap(os, attr, lambda a, k: list(a[:1]))
    wrap(shutil, "move", lambda a, k: list(a[:2]))
    wrap(cv2, "imwrite", lambda a, k: list(a[:1]))
    assert run_crops(dw) == 0
    assert hits == []
    assert store_hashes(dw)


# ------------------------------------------------------------------ the source


# ------------------------------------------------------------------ kill tests of the mutation review (fixer round 1)


def test_the_default_cap_is_the_rule_cap(snap):
    """s7: the crop cap is 1,500 unless a test lowers it; the record and the manifest carry it."""
    rec, m = section(snap)["crops"], manifest_of(snap)
    assert x_crops.CROP_CAP == rule_v3.CROP_CAP == 1500
    assert rec["cap"] == 1500 and m["cap"] == 1500 and rec["seed"] == 0 and rec["val_share"] == 0.10


def test_every_planned_validation_crop_is_written_as_validation(snap):
    """No validation crop of the plan is written as a training crop (and none is missing)."""
    m = manifest_of(snap)
    plan = xdetect.plan_crops(expected_tuples(snap), seed=0, cap=rule_v3.CROP_CAP, val_share=0.10)
    want_val = {(snap.order[k], r, c) for k, r, c in plan.val}
    got_val = {(e["scene"], e["unit"][0], e["unit"][1]) for e in m["crops"] if e["split"] == "val"}
    assert got_val == want_val
    assert all(e["image"].startswith("images/val/") for e in m["crops"] if e["split"] == "val")


def test_the_script_source_holds_no_link_no_public_read_and_no_parallel_loop():
    src = (PROJECT / "scripts" / "x_crops.py").read_text(encoding="utf-8")
    assert "://" not in src and "www." not in src and "/Users" not in src
    assert src.isascii() and "\u2013" not in src and "\u2014" not in src
    for word in ("ThreadPoolExecutor", "ProcessPool", "multiprocessing", "concurrent.futures", "ultralytics",
                 "torch"):
        assert word not in src
    tree = ast.parse(src)
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not any(c.endswith("public.csv") or c.endswith("public.tar.gz") for c in consts)
    assert p1._has_entry_point(tree) and p1._first_guard_from_main(tree)


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_x_crops_script.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(xroot.PHASE1_TEST_FILES)
