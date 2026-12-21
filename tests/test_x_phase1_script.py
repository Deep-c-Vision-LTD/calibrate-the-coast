"""scripts/x_phase1.py (code round R1 of xview3_dev/PHASE1_PLAN.md, section 3 P1-03) on synthetic D sets.

Every test runs the driver on a synthetic world: a fake project (stand-in frozen files, a scene manifest of
20 validation and 3 public scenes, the draw record made as x_draw makes it, a stand-in gate report), 20
synthetic _xsynth scenes under a temporary data root behind a synthetic gate, the downloader's accepted
lines, and genuine G0-X records written by scripts/x_g0x.py (scenes, item 9 hashes, labels with s_VH). The
world is built once per module and copied per test; every default root of the tools points into the copy.
CPU only, no skips, no network.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

import _xsynth as xs
import x_cachelist
import x_download
import x_draw
import x_g0x
import x_holds
import x_phase1
from sarscreen import (rule_v3, xcalibrate, xcfar, xg0x, xlabels, xmask, xp1cache, xphase1, xroot, xrun,
                       xview3)

PROJECT = Path(__file__).resolve().parents[1]
GiB = 1 << 30
H, W = 1000, 1300
N_D = rule_v3.D_SIZE
VAL_IDS = [f"{0xa0 + i:016x}v" for i in range(N_D)]
PUB_IDS = [f"{0xf0 + i:016x}p" for i in range(3)]
DRAW_PARAMS = {"d_size": N_D, "t_size": 1, "timing_size": 1, "expected_counts": None}
LABELS_REL = "validation.csv"
SHORE_REL = "shoreline/validation.tar.gz"
N_DECIDED = 12  # D positions 0 to 11 are checked by G0-X with the shoreline archive (item 7 decided)
# scene kinds by D position (test (14) through the archive path, question A4)
POS_ALIGNED, POS_POINT, POS_NO_LAND, POS_MISALIGNED, POS_NO_BATHY = 0, 1, 2, 3, 4
POS_PENDING = 15  # a scene whose G0-X item 7 waited for the contours (completed in pass A, A1)
# a scene whose land masks differ by variant (review finding: a variant-insensitive world cannot tell the chosen
# mask from another one): VH-only bright strips (land for the VH source of V2, sea for the mean source of V1 and
# V3) and a nodata corner, so that with L of V2 the cell (1, 1) is AK and with L of V1 or V3 it is not
POS_VARIANT = 5
VARIANT_STRIPS = ((100, 300, 500, 660), (800, 1000, 850, 1100))  # (row0, row1, col0, col1)
VARIANT_NODATA = (800, 800)  # rows from 800, columns below 800: nodata in both bands (cell (1, 0) not a unit)
LAND_SHIP = (500, W - 100)  # (row, col) of a labelled ship on land


# ------------------------------------------------------------------ the synthetic world


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash_lines(proj: Path, names) -> List[str]:
    return [f"{_sha256(proj / n)}  {n}" for n in names]


def _freeze(proj: Path, draw_sha: str = None) -> None:
    """ANALYSIS_RULE_v3.sha256 and ANALYSIS_RULE_v4.sha256 over the stand-in files, as the freezes wrote them:
    the v4 file records the SHA-256 of the v3 file and of logs/x_draw.json in comment lines."""
    v3 = ["# rule version 3.0 freeze (synthetic)", "# frozen_at_utc: 2026-12-07T12:47:23Z"]
    _write(proj / x_draw.V3_HASH_FILE, "\n".join(v3 + _hash_lines(proj, x_draw.V3_REQUIRED_LISTED)) + "\n")
    lines = ["# rule version 4.0 freeze (synthetic)", "# frozen_at_utc: 2026-12-08T08:32:01Z",
             f"# {x_draw.V3_HASH_FILE} (version 3.0, unchanged, verifies): {_sha256(proj / x_draw.V3_HASH_FILE)}"]
    if draw_sha is not None:
        lines.append(f"# {x_draw.DRAW_RECORD_REL} (seeded draw, synthetic): {draw_sha}")
    _write(proj / x_draw.HASH_FILE, "\n".join(lines + _hash_lines(proj, x_draw.REQUIRED_LISTED)) + "\n")


def make_project(proj: Path) -> dict:
    """The fake project: stand-in frozen files, the manifest, the draw record and the gate report."""
    for name in sorted(set(x_draw.REQUIRED_LISTED) | set(x_draw.V3_REQUIRED_LISTED)):
        if name != x_draw.MANIFEST_REL:
            _write(proj / name, f"stand-in content of {name}\n")
    sha1 = {s: hashlib.sha1(s.encode()).hexdigest() for s in VAL_IDS + PUB_IDS}
    manifest = {"scenes": [{"split": "validation", "scene_id": s, "sha1": sha1[s]} for s in VAL_IDS]
                + [{"split": "public", "scene_id": s, "sha1": sha1[s]} for s in PUB_IDS], "name_from_url": False}
    _write(proj / x_draw.MANIFEST_REL, json.dumps(manifest))
    _freeze(proj)
    v3_check = x_draw.verify_rule_hashes(proj, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED)
    draw = {"tool": "scripts/x_draw.py", "rule_check": v3_check,
            "manifest_sha256": _sha256(proj / x_draw.MANIFEST_REL), **x_draw.draw(manifest, **DRAW_PARAMS)}
    dp = _write(proj / x_draw.DRAW_RECORD_REL, json.dumps(draw))
    _freeze(proj, _sha256(dp))
    _write(proj / x_phase1.GATE_REPORT_REL, "<testsuites><!-- synthetic gate report 1 --></testsuites>\n")
    return {"manifest": manifest, "sha1": sha1, "order": x_g0x.split_order(manifest, "validation")}


def _contour_at(col: int, h: int = H) -> np.ndarray:
    rows = np.arange(0, h, 25, dtype=np.float64)
    return np.column_stack([rows, np.full(rows.shape, float(col))])  # (row, col): the metric.py order


@dataclass
class Spec:
    land_cols: int = 200
    raster_type: int = 1
    with_bathy: bool = True
    wedge_cols: int = 60
    contour_col: object = "boundary"  # "boundary", "none" (empty member) or a column
    vh_strips: tuple = ()  # VARIANT_STRIPS for the variant scene
    nodata: tuple = ()  # VARIANT_NODATA for the variant scene


def scene_specs() -> Dict[int, Spec]:
    out = {i: Spec(land_cols=150 + 10 * (i % 7)) for i in range(N_D)}
    out[POS_POINT] = Spec(raster_type=2)
    out[POS_NO_LAND] = Spec(land_cols=0, contour_col="none")
    out[POS_MISALIGNED] = Spec(contour_col=60)
    out[POS_NO_BATHY] = Spec(with_bathy=False)
    out[POS_VARIANT] = Spec(land_cols=200, vh_strips=VARIANT_STRIPS, nodata=VARIANT_NODATA)
    return out


def variant_planes(sp: Spec, seed: int) -> dict:
    """The planes of make_planes with the VH-only strips and the nodata corner of the variant scene; targets in
    or near a strip or in the corner are dropped (none for the seed in use, which a test checks)."""
    p = xs.make_planes(H, W, seed=seed, wedge_cols=sp.wedge_cols, land_cols=sp.land_cols, n_targets=4)
    vv, vh = p["vv"].astype(np.float32), p["vh"].astype(np.float32)
    for r0, r1, c0, c1 in sp.vh_strips:
        vv[r0:r1, c0:c1] = -30.0
        vh[r0:r1, c0:c1] = -2.0
    r, c = sp.nodata
    vv[r:, :c] = xs.NODATA
    vh[r:, :c] = xs.NODATA
    p["targets"] = [(tr, tc) for tr, tc in p["targets"] if not (tr >= r and tc < c) and not any(
        r0 - 40 <= tr < r1 + 40 and c0 - 40 <= tc < c1 + 40 for r0, r1, c0, c1 in sp.vh_strips)]
    p["vv"], p["vh"] = vv.astype(np.float16), vh.astype(np.float16)
    return p


def contours_of(spec: Spec) -> List[np.ndarray]:
    if spec.contour_col == "none":
        return []
    col = W - spec.land_cols if spec.contour_col == "boundary" else int(spec.contour_col)
    return [_contour_at(col)]


@dataclass
class World:
    base: Path
    proj: Path
    root: Path
    logs: Path
    phase1: Path
    order: List[str]
    specs: Dict[int, Spec]
    contours: Dict[str, List[np.ndarray]]
    expected_sha1: Dict[str, str]
    targets: Dict[str, list] = field(default_factory=dict)

    @property
    def labels(self) -> Path:
        return self.root / LABELS_REL

    @property
    def shoreline(self) -> Path:
        return self.root / SHORE_REL

    @property
    def log(self) -> Path:
        return x_holds.default_log("validation")

    def phase1_section(self) -> dict:
        return json.loads(self.log.read_text())["phase1"]

    def g0x_section(self) -> dict:
        return json.loads(self.log.read_text())["g0x"]

    def copy(self, dest: Path, *, share_scenes: bool = True) -> "World":
        """A copy of the world. The scene folders (read only for most tests) are shared through a link unless
        ``share_scenes`` is False; every log, record, cache and the project are copied."""
        scenes = (self.root / "validation").resolve()
        root_norm = os.path.normpath(str(self.root))
        shutil.copytree(self.base, dest, symlinks=True,
                        ignore=lambda d, names: ["validation"] if os.path.normpath(d) == root_norm else [])
        if share_scenes:
            os.symlink(scenes, dest / "data" / "validation", target_is_directory=True)
        else:
            shutil.copytree(scenes, dest / "data" / "validation")
        return World(dest, dest / "proj", dest / "data", dest / "logs", dest / "phase1", list(self.order),
                     dict(self.specs), dict(self.contours), dict(self.expected_sha1), dict(self.targets))


def point_defaults(mp: pytest.MonkeyPatch, w: World, *, free_gib: float = 500.0) -> None:
    """Every default root of the tools into the world's copy, the synthetic gate in place of the real one, the
    small draw sizes of the synthetic draw, the frozen item 9 SHA-1 values of the synthetic files and a
    free-disk reading."""
    mp.setattr(xroot, "DEFAULT_DATA_ROOT", w.root)
    mp.setattr(x_holds, "DEFAULT_LOG_ROOT", w.logs)
    for attr, rel in xrun.DEFAULT_ROOTS.items():
        mp.setattr(xrun, attr, w.phase1.joinpath(*rel.split("/")))
    mp.setattr(xrun, "DEFAULT_TRASH", w.phase1 / "Trash")
    mp.setattr(xrun, "FREE_DISK_READER", lambda p: int(free_gib * GiB))
    mp.setattr(x_download, "DRAW_PARAMS", dict(DRAW_PARAMS))
    mp.setattr(xg0x, "expected_sha1", lambda kind, split: w.expected_sha1[kind])

    def fake_open_gate(r=None, *, purpose="read", report=None):
        return xroot.synthetic_gate(xroot.data_root(r), purpose=purpose)

    mp.setattr(xroot, "open_gate", fake_open_gate)


def build_world(base: Path) -> World:
    proj = base / "proj"
    info = make_project(proj)
    order = info["order"]
    root, logs, phase1 = base / "data", base / "logs", base / "phase1"
    for p in (root, logs, phase1):
        p.mkdir(parents=True, exist_ok=True)
    specs = scene_specs()
    w = World(base, proj, root, logs, phase1, order, specs, {}, {})
    frames = []
    for i, sid in enumerate(order):
        sp = specs[i]
        sc = xs.write_scene(root, "validation", sid, H=H, W=W, seed=100 + i, land_cols=sp.land_cols,
                            wedge_cols=sp.wedge_cols, raster_type=sp.raster_type, with_bathy=sp.with_bathy,
                            n_targets=4, planes=variant_planes(sp, 100 + i) if sp.vh_strips else None)
        w.contours[sid] = contours_of(sp)
        w.targets[sid] = list(sc.targets)
        rows, cols = zip(*sc.targets)
        frames.append(xs.label_rows(sc, list(rows), list(cols)))
        frames.append(xs.label_rows(sc, [rows[0] + 3], [cols[0] + 3], confidence="LOW"))
        if i == POS_MISALIGNED:  # a ship deep on land in a C-X3 scene: criterion (i) pools it (hits > 0)
            frames.append(xs.label_rows(sc, [LAND_SHIP[0]], [LAND_SHIP[1]]))
            w.targets[sid].append(LAND_SHIP)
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


def run_g0x(w: World) -> None:
    """The G0-X records of D as scripts/x_g0x.py writes them: items 3 to 8 per scene (the first N_DECIDED with
    the shoreline archive, so item 7 is decided; the others without, so a usable raster leaves item 7
    pending, A1), item 9 of the label file and the archive, then items 10 to 14 with s_VH."""
    gate = xroot.synthetic_gate(w.root)
    log = w.log
    code, _ = x_g0x.run_scenes(w.root, "validation", w.order[:N_DECIDED], gate=gate, log_path=log,
                               trash_dir=w.phase1 / "Trash", shoreline=w.shoreline)
    assert code == x_g0x.EXIT_OK
    code, _ = x_g0x.run_scenes(w.root, "validation", w.order[N_DECIDED:], gate=gate, log_path=log,
                               trash_dir=w.phase1 / "Trash")
    assert code == x_g0x.EXIT_OK
    hgate = xroot.synthetic_gate(w.root, purpose="hash")
    for kind, p in (("label", w.labels), ("shoreline", w.shoreline)):
        code, _ = x_g0x.run_hash(p, kind, "validation", gate=hgate, log_path=log)
        assert code == x_g0x.EXIT_OK
    code, _ = x_g0x.run_labels(w.root, "validation", w.labels, list(w.order), list(w.order), gate=gate, log_path=log)
    assert code == x_g0x.EXIT_OK


def run(w: World, *argv: str) -> int:
    return x_phase1.main(list(argv), project=w.proj)


def pass_a_argv(w: World, *extra: str) -> List[str]:
    return ["pass-a", "--labels", str(w.labels), "--shoreline", str(w.shoreline), *extra]


def full_pipeline(w: World) -> None:
    assert run(w, "check") == 0
    assert run(w, *pass_a_argv(w)) == 0
    assert run(w, "c2x") == 0
    assert run(w, "pass-b", "--shoreline", str(w.shoreline)) == 0
    assert run(w, "g1") == 0
    assert run(w, "verify", "--stage", "p1") == 0


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    """Three snapshots, built once: "g0x" (G0-X records of D complete, nothing of phase 1), "passa" (check and
    pass A done) and "done" (the whole R1 pipeline). The defaults point into each snapshot while it is built."""
    base = tmp_path_factory.mktemp("x_phase1_world")
    with pytest.MonkeyPatch.context() as mp:
        g = build_world(base / "g0x")
        point_defaults(mp, g)
        run_g0x(g)
    with pytest.MonkeyPatch.context() as mp:
        a = g.copy(base / "passa")
        point_defaults(mp, a)
        assert run(a, "check") == 0
        assert run(a, *pass_a_argv(a)) == 0
    with pytest.MonkeyPatch.context() as mp:
        d = a.copy(base / "done")
        point_defaults(mp, d)
        assert run(d, "c2x") == 0
        assert run(d, "pass-b", "--shoreline", str(d.shoreline)) == 0
        assert run(d, "g1") == 0
        assert run(d, "verify", "--stage", "p1") == 0
    return {"g0x": g, "passa": a, "done": d}


def _world(worlds, name, tmp_path, monkeypatch, *, share_scenes: bool = True) -> World:
    w = worlds[name].copy(tmp_path / "w", share_scenes=share_scenes)
    point_defaults(monkeypatch, w)
    return w


@pytest.fixture
def gw(worlds, tmp_path, monkeypatch) -> World:
    """A fresh copy of the G0-X snapshot with every default pointed into it."""
    return _world(worlds, "g0x", tmp_path, monkeypatch)


@pytest.fixture
def aw(worlds, tmp_path, monkeypatch) -> World:
    """A fresh copy of the snapshot after check and pass A."""
    return _world(worlds, "passa", tmp_path, monkeypatch)


@pytest.fixture
def dw(worlds, tmp_path, monkeypatch) -> World:
    """A fresh copy of the snapshot after the whole R1 pipeline."""
    return _world(worlds, "done", tmp_path, monkeypatch)


# ------------------------------------------------------------------ the pipeline


def test_full_pipeline_writes_every_record_and_cache_and_verifies(dw, capsys):
    sec = dw.phase1_section()
    d = dw.order
    assert sec["d_sets"]["D"] == d and sec["d_sets"]["D1"] == d[:10] and sec["d_sets"]["D2"] == d[10:]
    assert sec["c1"]["consequence"] == "none"
    assert sorted(sec["pass_a"]) == sorted(d) and sorted(sec["pass_b"]) == sorted(d)
    for k in ("c2x", "item15", "g1", "strip_check"):
        assert sec[k]["kind"] in xrun.RECORD_KINDS, k
    assert "quicklooks" not in sec and len(sec["c2x"]["quicklooks"]["files"]) == 5 * N_D - 1  # A8
    # A12 and P1-08: the run environment in every main record; df readings and decode times logged
    env = events(dw, "preconditions")[-1]["environment"]
    assert set(env) >= {"pins", "macos", "python", "seeds"} and events(dw, "preconditions")[-1]["holds"] == []
    mains = [sec["c2x"], sec["item15"], sec["g1"], *sec["pass_a"].values(), *sec["pass_b"].values()]
    assert all(r["environment"] == env for r in mains)
    for r in [*sec["pass_a"].values(), *sec["pass_b"].values()]:
        assert r["disk"]["start"]["free_bytes"] > 0 and set(r["disk"]["pre_write"]) == set(r["caches"])
    assert all(r["decode_seconds"] >= 0 for r in sec["pass_a"].values())
    assert sec["c2x"]["disk"]["free_bytes"] > 0
    names = x_cachelist.required_files(d, d[10:], stage="p1",
                                       official_unavailable=[d[POS_NO_BATHY]])
    reader = xphase1.FolderReader(cache_root=xrun.cache_root(None), quicklook_root=xrun.quicklook_root(None))
    assert all(reader.exists(n) for n in names)
    kinds = [e["kind"] for e in sec["events"]]
    assert kinds.count("verification") == 1 and "stop" not in kinds and "internal_error" not in kinds
    ver = [e for e in sec["events"] if e["kind"] == "verification"][0]
    assert ver["ok"] is True and ver["n_problems"] == 0
    assert run(dw, "verify", "--stage", "p1") == 0



# ------------------------------------------------------------------ helpers of the tests


def edit_log(w: World, fn) -> None:
    """Apply ``fn`` to the parsed G0-X log of D (both sections) and write it back."""
    data = json.loads(w.log.read_text())
    fn(data)
    w.log.write_text(json.dumps(data), encoding="utf-8")


def events(w: World, kind: str = None) -> List[dict]:
    ev = (json.loads(w.log.read_text()).get("phase1") or {}).get("events") or []
    return [e for e in ev if kind is None or e["kind"] == kind]


def phase1_or_empty(w: World) -> dict:
    return json.loads(w.log.read_text()).get("phase1") or {} if w.log.is_file() else {}


def bump_gate(w: World, n: int = 2) -> None:
    """A new gate report (a logged implementation fix re-ran the synthetic tests)."""
    _write(w.proj / x_phase1.GATE_REPORT_REL, f"<testsuites><!-- synthetic gate report {n} --></testsuites>\n")


def caches_of(w: World, sid: str, kinds=xphase1.SCENE_KINDS) -> Dict[str, tuple]:
    reader = xphase1.FolderReader(cache_root=xrun.cache_root(None), quicklook_root=xrun.quicklook_root(None))
    out = {}
    for k in kinds:
        a, m = reader.load_npz(xphase1.scene_cache_name(sid, k))
        m = dict(m)
        m.pop("provenance", None)
        out[k] = (a, m)
    return out


def cache_file(sid: str, kind: str) -> Path:
    return xrun.cache_root(None) / sid / f"{kind}.npz"


def direct_scene(w: World, sid: str):
    """The scene read directly through the loaders (no driver): files, headers, geometry, planes, validity."""
    gate = xroot.synthetic_gate(w.root)
    files = xview3.locate_scene(w.root, "validation", sid, gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    geom = xview3.scene_geometry(infos["vv"], sid, "validation")
    dec = xview3.decode_scene(files, infos, gate=gate, count_values=True)
    return gate, files, infos, geom, dec, xview3.validity_grid(dec.vv, geom)


def direct_masks(dec, val, geom, workers: int) -> Dict[str, object]:
    planes = {"vv": dec.vv, "vh": dec.vh}
    out = {}
    fill = xmask.nearest_valid_index(val.N)
    for v in ("V1", "V2", "V3"):
        names, weights = xmask.variant_source(v)
        A = xmask.grey_values(xview3.block_sums([planes[n] for n in names], weights, geom), val.valid_count)
        out[v] = xmask.land_mask_v4(A, val.N, v, workers=workers, fill_index=fill, valid_count=val.valid_count)
    return out


def item_of(scene_record: dict, item: int) -> dict:
    return [r for r in scene_record["results"] if r["item"] == item and r.get("check", "") == ""][0]


# ------------------------------------------------------------------ check, D sets, C1


def test_d_sets_equal_the_d_part_of_final_sets_and_name_the_draw(dw):
    """Critique R3: D order = complete_d, D1 = D[:10], D2 = D[10:]; on a synthetic complete D and T they equal
    the D part of x_draw.final_sets (which check does not call: it refuses while T is incomplete)."""
    rec = dw.phase1_section()["d_sets"]
    draw = json.loads((dw.proj / x_draw.DRAW_RECORD_REL).read_text())
    results = {s: "pass" for s in VAL_IDS + PUB_IDS}
    fs = x_draw.final_sets(draw, results, d_size=N_D, t_size=1, timing_size=1)
    assert rec["D"] == fs["D_order"] and rec["D1"] == fs["D1"] and rec["D2"] == fs["D2"]
    assert rec["draw_sha256"] == _sha256(dw.proj / x_draw.DRAW_RECORD_REL)
    assert rec["manifest_sha256"] == _sha256(dw.proj / x_draw.MANIFEST_REL)
    with pytest.raises(x_draw.DrawRefused):  # T incomplete in the world: final_sets cannot give D1 here
        x_draw.final_sets(draw, {s: "pass" for s in VAL_IDS}, d_size=N_D, t_size=1, timing_size=1)
    c1 = dw.phase1_section()["c1"]
    assert c1["consequence"] == "none" and [p["scene"] for p in c1["positions"]] == dw.order
    assert all(p["passed_items_3_and_4"] is True for p in c1["positions"])
    pre = events(dw, "preconditions")[0]
    assert pre["n_d"] == N_D and pre["c1"] == "none" and pre["gate"]["real"] is False
    assert pre["s_vh"]["v2_admissible"] is True and pre["label_totals"]["n_errors"] == 0


def test_check_is_repeatable_and_a_changed_d_stops(aw):
    assert run(aw, "check") == 0
    assert len(events(aw, "preconditions")) == 2
    edit_log(aw, lambda d: d["phase1"]["d_sets"].__setitem__("D1", aw.order[1:11]))
    assert run(aw, "check") == 4
    assert events(aw, "stop")[-1]["reason"] == "d_sets_changed"


# ------------------------------------------------------------------ refusals (exit 2, no record)


@pytest.mark.parametrize("cmd", [["check"], ["c2x"], ["g1"], ["verify", "--stage", "p1"], ["pass-b", "--shoreline", "x.tar.gz"]])
def test_a_failing_freeze_refuses_before_any_record(gw, cmd):
    before = gw.log.read_bytes()
    _write(gw.proj / x_draw.REQUIRED_LISTED[0], "edited after the freeze\n")
    assert run(gw, *cmd) == 2
    assert gw.log.read_bytes() == before


def test_verify_freeze_comes_first_and_nothing_is_read_when_it_refuses(gw, monkeypatch):
    """Every subcommand calls xroot.verify_freeze before the gate, the pins and any file of D."""
    calls = []

    def refuse(project):
        calls.append("verify_freeze")
        raise xroot.DataAccessRefused("frozen rule check failed (synthetic)")

    def no(*a, **k):
        raise AssertionError("called after a failed freeze check")

    monkeypatch.setattr(xroot, "verify_freeze", refuse)
    for owner, name in ((xroot, "open_gate"), (x_draw, "verify_freeze"), (xrun, "check_pins"),
                        (x_g0x, "scene_states"), (xview3, "locate_scene")):
        monkeypatch.setattr(owner, name, no)
    before = gw.log.read_bytes()
    for argv in (["check"], pass_a_argv(gw), ["c2x"], ["pass-b", "--shoreline", str(gw.shoreline)], ["g1"],
                 ["verify", "--stage", "p1"]):
        assert run(gw, *argv) == 2
    assert calls == ["verify_freeze"] * 6 and gw.log.read_bytes() == before


def test_a_failing_gate_refuses(gw, monkeypatch):
    def refuse(r=None, *, purpose="read", report=None):
        raise xroot.DataAccessRefused("the gate report is stale (synthetic)")

    monkeypatch.setattr(xroot, "open_gate", refuse)
    before = gw.log.read_bytes()
    assert run(gw, "check") == 2 and run(gw, *pass_a_argv(gw)) == 2
    assert gw.log.read_bytes() == before


@pytest.mark.parametrize("which", ["root", "root_case", "labels", "labels_case", "shoreline", "shoreline_case"])
def test_public_split_and_files_are_refused_by_name_before_any_file_call(gw, monkeypatch, which):
    def no(*a, **k):
        raise AssertionError("a file call after a public name")

    monkeypatch.setattr(xroot, "verify_freeze", no)
    argv = {"root": ["check", "--root", str(gw.root / "public")],
            "root_case": ["check", "--root", str(gw.root / "Public")],
            "labels": pass_a_argv(gw)[:1] + ["--labels", str(gw.root / "public.csv"), "--shoreline", str(gw.shoreline)],
            "labels_case": ["pass-a", "--labels", str(gw.root / "PUBLIC.CSV"), "--shoreline", str(gw.shoreline)],
            "shoreline": ["pass-b", "--shoreline", str(gw.root / "shoreline" / "public.tar.gz")],
            "shoreline_case": ["pass-a", "--labels", str(gw.labels), "--shoreline",
                               str(gw.root / "shoreline" / "Public.tar.gz")]}[which]
    before = gw.log.read_bytes()
    assert run(gw, *argv) == 2
    assert gw.log.read_bytes() == before


def test_package_versions_that_differ_refuse(gw, monkeypatch):
    real = xrun.check_pins
    monkeypatch.setattr(xrun, "check_pins", lambda **kw: real(version_of=lambda name: "0.0.1"))
    before = gw.log.read_bytes()
    assert run(gw, "check") == 2
    assert gw.log.read_bytes() == before


def test_an_incomplete_d_refuses_and_an_exhausted_walk_stops(gw):
    lines = (gw.root / x_download.LOG_NAME).read_text().splitlines()
    (gw.root / x_download.LOG_NAME).write_text("\n".join(lines[:-1]) + "\n")  # the last D scene not received
    assert run(gw, "check") == 2 and "phase1" not in json.loads(gw.log.read_text())
    (gw.root / x_download.LOG_NAME).write_text("\n".join(lines) + "\n")
    res = [json.loads(x) for x in (gw.root / xg0x.G0X_LOG_NAME).read_text().splitlines()]
    failed = dict([r for r in res if r["scene"] == gw.order[7]][-1], passed=False, failed_items=[5])
    with open(gw.root / xg0x.G0X_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(failed) + "\n")  # D position 7 fails item 5: 19 pass and the order is exhausted
    assert run(gw, "check") == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "d_walk" and "exhausted" in stop["message"] and "d_sets" not in gw.phase1_section()


def test_a_held_scene_stops_before_any_refusal(gw):
    """Author decision R1 of 8 Dec 2026: a held G0-X stop is reported first (exit 4), before the refusal of a
    missing s_VH record."""
    res = [json.loads(x) for x in (gw.root / xg0x.G0X_LOG_NAME).read_text().splitlines()]
    held = dict([r for r in res if r["scene"] == gw.order[4]][-1], stop=True)
    with open(gw.root / xg0x.G0X_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(held) + "\n")
    edit_log(gw, lambda d: d["g0x"].pop(x_g0x.S_VH_KEY))
    assert run(gw, "check") == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "g0x_hold" and stop["held"] == [gw.order[4]] and "d_sets" not in gw.phase1_section()


@pytest.mark.parametrize("consequence", ["C1", "pending"])
def test_c1_in_force_or_undecided_refuses(gw, monkeypatch, consequence):
    res = xg0x.G0XResult(4, False if consequence == "C1" else None, consequence,
                         {"n_known": 20 if consequence == "C1" else 3, "n_passed": 0, "n": 20}, check="c1")
    monkeypatch.setattr(xg0x, "c1_evidence", lambda *a, **k: res)
    assert run(gw, "check") == 2
    assert "phase1" not in json.loads(gw.log.read_text())


def test_missing_s_vh_or_labels_records_refuse_and_a_stopping_labels_record_stops(gw):
    data = json.loads(gw.log.read_text())
    edit_log(gw, lambda d: d["g0x"].pop(x_g0x.S_VH_KEY))
    assert run(gw, "check") == 2
    gw.log.write_text(json.dumps(data))
    edit_log(gw, lambda d: d["g0x"].pop("labels"))
    assert run(gw, "check") == 2
    assert "phase1" not in json.loads(gw.log.read_text())
    gw.log.write_text(json.dumps(data))

    def stopping(d):
        d["g0x"]["labels"]["validation"]["results"][0].update(passed=False, consequence="stop")

    edit_log(gw, stopping)
    assert run(gw, "check") == 4 and events(gw, "stop")[-1]["reason"] == "labels_record_stops"


def test_subcommands_refuse_out_of_order(gw):
    before = gw.log.read_bytes()
    for argv in (["c2x"], ["pass-b", "--shoreline", str(gw.shoreline)], ["g1"], ["verify", "--stage", "p1"],
                 pass_a_argv(gw)):
        assert run(gw, *argv) == 2, argv  # no D-sets record: check first
    assert gw.log.read_bytes() == before
    assert run(gw, "check") == 0
    for argv in (["c2x"], ["pass-b", "--shoreline", str(gw.shoreline)], ["g1"], ["verify", "--stage", "p1"],
                 ["verify", "--stage", "all"]):
        assert run(gw, *argv) == 2, argv
    assert "pass_a" not in gw.phase1_section()


def test_pass_b_before_c2x_and_g1_before_pass_b_refuse(aw):
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 2
    assert run(aw, "g1") == 2
    assert run(aw, "c2x") == 0
    assert run(aw, "g1") == 2
    assert "g1" not in aw.phase1_section() and "pass_b" not in aw.phase1_section()


def test_item7_pending_refuses_c2x(aw):
    pend = aw.order[POS_PENDING]
    assert pend in aw.phase1_section()["item7_completion"]
    edit_log(aw, lambda d: d["phase1"]["item7_completion"].pop(pend))
    assert run(aw, "c2x") == 2 and "c2x" not in aw.phase1_section()


def test_a_second_c2x_or_g1_needs_the_rerun_conditions(dw):
    sec = dw.phase1_section()
    assert run(dw, "c2x") == 2 and run(dw, "g1") == 2
    assert run(dw, "c2x", "--rerun-reason", "fix") == 2  # the fix reference is missing
    assert run(dw, "c2x", "--rerun-reason", "a fix", "--rerun-fix", "DEVIATIONS entry 99") == 2  # gate unchanged
    assert dw.phase1_section()["c2x"] == sec["c2x"] and "reruns" not in dw.phase1_section()
    bump_gate(dw)
    assert run(dw, "c2x", "--rerun-reason", "a fix", "--rerun-fix", "DEVIATIONS entry 99") == 0
    assert run(dw, "g1", "--rerun-reason", "a fix", "--rerun-fix", "DEVIATIONS entry 99") == 0
    now = dw.phase1_section()
    assert [r["key"] for r in now["reruns"]] == [["c2x"], ["g1"]]
    assert now["c2x"]["variant"] == sec["c2x"]["variant"] and now["g1"]["verdict"] == sec["g1"]["verdict"]
    assert now["reruns"][0]["previous"] == sec["c2x"] and now["c2x"]["gate_report_sha256"] != sec["c2x"]["gate_report_sha256"]


def test_a_rerun_that_changes_the_choice_stops_and_keeps_the_record(dw, monkeypatch):
    old = dw.phase1_section()["c2x"]
    other = "V3" if old["variant"] != "V3" else "V1"
    monkeypatch.setattr(xmask, "c2x_select", lambda stats, *, c1, v2_admissible: (other, "patched"))
    bump_gate(dw)
    assert run(dw, "c2x", "--rerun-reason", "a fix", "--rerun-fix", "DEVIATIONS entry 99") == 4
    stop = events(dw, "stop")[-1]
    assert stop["reason"] == "changed_on_rerun" and stop["fields"] == ["variant"]
    assert dw.phase1_section()["c2x"] == old


# ------------------------------------------------------------------ stops in pass A and pass B


def test_a_missing_shoreline_member_stops_at_its_scene_and_the_next_run_starts_there(gw):
    """A2: a D scene without a member in the validation shoreline archive is a stop, never an empty list.
    The scenes before it keep their records and caches; nothing of the held scene is written."""
    k = 3
    gone = gw.order[k]
    xs.write_shoreline_archive(gw.shoreline, {s: gw.contours[s] for s in gw.order if s != gone})
    gw.expected_sha1["shoreline"] = hashlib.sha1(gw.shoreline.read_bytes()).hexdigest()
    code, _ = x_g0x.run_hash(gw.shoreline, "shoreline", "validation", gate=xroot.synthetic_gate(gw.root, purpose="hash"),
                             log_path=gw.log)
    assert code == 0
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 4
    sec = gw.phase1_section()
    assert sorted(sec["pass_a"]) == sorted(gw.order[:k])
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "shoreline_member_missing" and stop["scene"] == gone
    log_ev = events(gw, "member_log")[-1]
    assert log_ev["n_missing"] == 1 and [e["present"] for e in log_ev["scenes"]].count(False) == 1
    assert not (xrun.cache_root(None) / gone).exists()
    before = {s: sec["pass_a"][s] for s in gw.order[:k]}
    log_bytes = gw.log.read_bytes()
    assert run(gw, *pass_a_argv(gw)) == 2  # the stop is an open driver hold until the author releases it
    assert gw.log.read_bytes() == log_bytes
    idx = len(events(gw)) - 1 - events(gw)[::-1].index(stop)
    assert run(gw, "release", "--stop-index", str(idx), "--reason", "the member is restored",
               "--fix", "author decision 9 Dec") == 0
    assert run(gw, *pass_a_argv(gw)) == 4  # the next run starts at the held scene and stops again
    assert {s: gw.phase1_section()["pass_a"][s] for s in gw.order[:k]} == before
    assert events(gw, "stop")[-1]["scene"] == gone and len(events(gw, "stop")) == 2


def _item8(sid):
    def get(d):
        return item_of(d["g0x"]["scenes"][sid], 8)["details"]
    return get


EDITS = {
    "value_counts": (POS_POINT, lambda d, s: _item8(s)(d).__setitem__("n_valid", _item8(s)(d)["n_valid"] + 1),
                     "item8_value_counts"),
    "grid": (POS_POINT, lambda d, s: _item8(s)(d).__setitem__("n_cells", _item8(s)(d)["n_cells"] + 1), "item8_grid"),
    "units": (POS_POINT, lambda d, s: _item8(s)(d).__setitem__("n_units", _item8(s)(d)["n_units"] - 1), "item8_units"),
    "region": (POS_POINT, lambda d, s: _item8(s)(d).__setitem__("region", "elsewhere"), "item8_footprint_region"),
    "footprint": (POS_POINT, lambda d, s: _item8(s)(d)["footprint"].__setitem__(0, _item8(s)(d)["footprint"][0] + 1e-6),
                  "item8_footprint_region"),
    "item7": (POS_ALIGNED, lambda d, s: item_of(d["g0x"]["scenes"][s], 7)["details"]["alignment"].__setitem__(
        "n_boundary_blocks", 1), "item7"),
}


@pytest.mark.parametrize("what", sorted(EDITS))
def test_a_disagreement_with_g0x_stops_at_its_scene(gw, what):
    """A5: value counts, units, the cell grid (R x C against n_cells), region, footprint and a decided item 7
    recomputed in pass A must equal the G0-X records; any difference stops at that scene."""
    pos, fn, reason = EDITS[what]
    sid = gw.order[pos]
    edit_log(gw, lambda d: fn(d, sid))
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == reason and stop["scene"] == sid and stop["differences"]
    assert sorted(gw.phase1_section().get("pass_a", {})) == sorted(gw.order[:pos])
    assert not (xrun.cache_root(None) / sid).exists()


@pytest.mark.parametrize("kind", ["label", "shoreline"])
def test_a_sha256_that_differs_from_item9_stops_before_any_scene(gw, kind):
    def edit(d):
        d["g0x"]["files"][f"{kind}/validation"][-1]["details"]["sha256"] = "0" * 64

    edit_log(gw, edit)
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 4
    assert events(gw, "stop")[-1]["reason"] == "item9" and "pass_a" not in gw.phase1_section()
    assert not events(gw, "member_log")


def test_label_totals_that_differ_stop(gw):
    sid = gw.order[2]

    def edit(d):
        i12 = item_of(d["g0x"]["labels"]["validation"], 12)["details"]
        i12["per_scene"][sid]["n_rows"] += 1
        i12["total"]["n_rows"] += 1

    edit_log(gw, edit)
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "labels" and stop["scene"] == sid
    assert sorted(gw.phase1_section()["pass_a"]) == sorted(gw.order[:2])


def test_a_label_error_stops_even_when_g0x_logged_it(gw):
    """P1-03 pass A step 10: stop on any label error (G0-X item 12 only logs it)."""
    sid = gw.order[1]
    df = xlabels.read_label_file(gw.labels, gate=xroot.synthetic_gate(gw.root)).drop(columns=["file_row"])
    extra = xs.label_rows(sid, [0], [0], latlon=False)  # row 0, column 0 lies in the no-data wedge (error 3)
    xs.write_label_csv(gw.labels, df, extra)
    gw.expected_sha1["label"] = hashlib.sha1(gw.labels.read_bytes()).hexdigest()
    hgate = xroot.synthetic_gate(gw.root, purpose="hash")
    assert x_g0x.run_hash(gw.labels, "label", "validation", gate=hgate, log_path=gw.log)[0] == 0
    assert x_g0x.run_labels(gw.root, "validation", gw.labels, list(gw.order), list(gw.order),
                            gate=xroot.synthetic_gate(gw.root), log_path=gw.log)[0] == 0
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "labels" and stop["scene"] == sid
    assert any(x["category"] == "label_errors" for x in stop["differences"])


def test_official_land_that_differs_between_pass_a_and_pass_b_stops(worlds, tmp_path, monkeypatch):
    w = _world(worlds, "passa", tmp_path, monkeypatch, share_scenes=False)
    assert run(w, "c2x") == 0
    sid, sp = w.order[0], w.specs[0]
    xs.write_scene(w.root, "validation", sid, H=H, W=W, seed=100, land_cols=sp.land_cols, wedge_cols=sp.wedge_cols,
                   n_targets=4, land_boundary_x=xs.X0 + (W - sp.land_cols - 300) * xs.PIX_M)
    assert run(w, "pass-b", "--shoreline", str(w.shoreline)) == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "official_pass_b" and stop["scene"] == sid
    assert "pass_b" not in w.phase1_section()
    assert not cache_file(sid, "groups").exists()


# ------------------------------------------------------------------ equalities


def test_pass_a_masks_share_one_fill_index_and_equal_direct_calls(gw, monkeypatch):
    """P1-03 pass A steps 5 and 6: nearest_valid_index(N) once per scene, the same index passed to V1, V2 and V3
    with workers 4; the cached masks equal direct land_mask_v4 calls with one shared fill index for workers 1
    and 4."""
    fills, masks = [], []
    real_fill, real_mask = xmask.nearest_valid_index, xmask.land_mask_v4

    def spy_fill(N):
        out = real_fill(N)
        fills.append(out)
        return out

    def spy_mask(A, N, variant, workers=1, fill_index=None, **kw):
        masks.append((variant, workers, fill_index))
        return real_mask(A, N, variant, workers, fill_index, **kw)

    monkeypatch.setattr(xmask, "nearest_valid_index", spy_fill)
    monkeypatch.setattr(xmask, "land_mask_v4", spy_mask)
    assert run(gw, "check") == 0
    assert run(gw, *pass_a_argv(gw)) == 0
    assert len(fills) == N_D and len(masks) == 3 * N_D
    for k in range(N_D):
        trio = masks[3 * k:3 * k + 3]
        assert [t[0] for t in trio] == ["V1", "V2", "V3"] and all(t[1] == 4 for t in trio)
        assert all(t[2] is fills[k] for t in trio)
    monkeypatch.setattr(xmask, "nearest_valid_index", real_fill)
    monkeypatch.setattr(xmask, "land_mask_v4", real_mask)
    for pos in (POS_ALIGNED, POS_NO_LAND):
        sid = gw.order[pos]
        _g, _f, _i, geom, dec, val = direct_scene(gw, sid)
        assert val.N.any() and not val.N.all()
        cached = xphase1.landmasks_from_cache(*caches_of(gw, sid, ("landmask",))["landmask"])
        for workers in (1, 4):
            direct = direct_masks(dec, val, geom, workers)
            for v in ("V1", "V2", "V3"):
                assert np.array_equal(cached[v], direct[v].L), (sid, v, workers)


def test_c2x_record_equals_a_direct_computation_from_the_caches(dw):
    """Criterion (i) pools every ship of D, C-X3 scenes included (the land ship of the misaligned scene), as
    integer hits and total equal to xmask.ship_on_land; criterion (ii) runs over the units of the scenes
    outside C-X3; V2 admissibility is the logged bool."""
    rec = dw.phase1_section()["c2x"]
    caches = {s: caches_of(dw, s, ("geometry", "validity", "landmask", "official", "labels")) for s in dw.order}
    scenes = [xphase1.c2x_scene_from_caches(caches[s]) for s in dw.order]
    stats = xphase1.c2x_statistics(scenes, c1=False)
    want = xphase1.c2x_decide(stats, v2_admissible=dw.g0x_section()[x_g0x.S_VH_KEY]["v2_admissible"], c1=False)
    want.pop("rule_version")
    assert {k: rec[k] for k in want} == json.loads(json.dumps(xrun.jsonable(want)))
    cx3 = [s for s in dw.order if dw.phase1_section()["pass_a"][s]["cx3"]]
    assert rec["cx3_scenes"] == cx3 and dw.order[POS_MISALIGNED] in cx3 and dw.order[POS_NO_BATHY] in cx3
    for v in ("V1", "V2", "V3"):
        hits = total = 0
        for sc in scenes:
            h, n = xphase1.ship_on_land_counts(sc.masks[v], sc.ship_rows, sc.ship_cols)
            hits, total = hits + h, total + n
        share = xmask.ship_on_land([sc.masks[v] for sc in scenes], [(sc.ship_rows, sc.ship_cols) for sc in scenes])
        c = rec["criteria"][v]
        assert (c["hits"], c["total"]) == (hits, total) and c["ship_on_land"] == share == hits / total
        assert c["per_scene"][dw.order[POS_MISALIGNED]][0] >= 1  # the C-X3 land ship counts
        assert c["excluded_cx3"] == cx3 and set(c["scenes"]) == set(dw.order) - set(cx3)
        n_units = sum(int(caches[s]["validity"][0]["unit_mask"].sum()) for s in dw.order if s not in cx3)
        assert c["n_units"] == n_units
    assert rec["v2_admissible"] is True and rec["v2_admissible_source"] == "logged s_VH record"


def test_c2x_reads_v2_admissibility_from_the_logged_s_vh_record(aw):
    def inadmissible(d):
        r = d["g0x"][x_g0x.S_VH_KEY]
        r["n_45"] = r["n_valid"] // 10
        r["s_VH"] = r["n_45"] / r["n_valid"]
        r["v2_admissible"] = False

    edit_log(aw, inadmissible)
    assert run(aw, "c2x") == 0
    rec = aw.phase1_section()["c2x"]
    assert rec["v2_admissible"] is False and "V2" not in rec["admissible"] and rec["variant"] != "V2"


def test_pass_b_groups_and_cell_scores_equal_direct_calls(dw):
    chosen = dw.phase1_section()["c2x"]["variant"]
    for pos in (POS_ALIGNED, POS_POINT, POS_NO_LAND, POS_MISALIGNED, POS_NO_BATHY):
        sid = dw.order[pos]
        gate, files, infos, geom, dec, val = direct_scene(dw, sid)
        L = direct_masks(dec, val, geom, 1)[chosen].L
        bathy = xview3.load_bathymetry(files, infos, gate=gate)
        gr = xmask.scene_groups(geom, L, bathy, dw.contours[sid], bathy_info=infos.get("bathymetry"),
                                vv_info=infos["vv"])
        cf = xcfar.cfar_cells(xcfar.block_max_x3(dec.vv, dec.vh, geom), L, val.N, geom)
        c = caches_of(dw, sid, ("groups", "cfar_cells"))
        ga, gm = c["groups"]
        for k in ("group", "group_a", "group_contour", "f_land"):
            assert np.array_equal(ga[k], getattr(gr, k)), (sid, k)
        if not gr.cx3:
            assert np.array_equal(ga["group_b"], gr.group_b) and np.array_equal(ga["f_off"], gr.f_off)
        assert gm["source"] == gr.source and gm["cx3"] == gr.cx3
        ca = c["cfar_cells"][0]
        for k in ("n_sea", "n_vis", "ak", "no_sea", "visible"):
            assert np.array_equal(ca[k], getattr(cf, k)), (sid, k)
        for k in xphase1.SCORE_KEYS:
            assert np.array_equal(ca[f"score_{k}"], cf.scores[k]), (sid, k)


def test_item8_completion_item15_and_g1_equal_direct_computations(dw):
    sec = dw.phase1_section()
    chosen = sec["c2x"]["variant"]
    for sid in dw.order:
        comp = sec["item8_completion"][sid]
        c = caches_of(dw, sid, ("validity", "cfar_cells", "landmask"))
        um = c["validity"][0]["unit_mask"]
        ca = c["cfar_cells"][0]
        assert sorted(comp["land_mask"]) == ["V1", "V2", "V3"] and comp["variant"] == chosen
        assert comp["n_ak_units"] == int((ca["ak"] & um).sum()) and comp["n_no_sea_units"] == int((ca["no_sea"] & um).sum())
        assert comp["n_units"] == int(um.sum()) and comp["counted_over"] == "units"
    table = xphase1.d_unit_table({s: caches_of(dw, s) for s in dw.order}, dw.order, chosen)
    want15 = xphase1.item15_record(table)
    want15.pop("rule_version")
    assert {k: sec["item15"][k] for k in want15} == json.loads(json.dumps(xrun.jsonable(want15)))
    assert sec["item15"]["n_units"] == sum(sec["pass_a"][s]["n_units"] for s in dw.order)
    want1 = xphase1.g1_record(table)
    want1.pop("rule_version")
    assert {k: sec["g1"][k] for k in want1} == json.loads(json.dumps(xrun.jsonable(want1)))
    g = sec["g1"]["gate"]
    assert sec["g1"]["verdict"] == ("pass" if 100 * g["kept"] <= 60 * g["n_units"] else "fail")


def test_strip_check_is_logged_once_for_the_first_d_scene(dw):
    rec = dw.phase1_section()["strip_check"]
    assert rec["scene"] == dw.order[0] and rec["log_only"] is True and rec["strip_rows"] == [1600, 800]
    assert rec["possible_implementation_error"] is False


def test_contour_order_through_the_archive_path_a4_and_test_14(dw):
    """Question A4 and test (14): the archive holds the contours in the metric.py (row, col) order; read through
    the same archive path as pass A (one streamed pass, xview3.read_contour_members) they give the known
    alignment and groups. Rule B on known bathymetry, a scene without official land (every unit open sea), a
    PixelIsPoint raster, and the C-X3 trigger and fallback ("misaligned", "missing")."""
    sec = dw.phase1_section()
    got = xview3.read_contour_members(dw.shoreline, dw.order, gate=xroot.synthetic_gate(dw.root))
    for sid in dw.order:
        assert len(got[sid]) == len(dw.contours[sid])
        assert all(np.array_equal(a, b) for a, b in zip(got[sid], dw.contours[sid]))
    for pos in (POS_ALIGNED, POS_POINT, POS_NO_LAND, POS_MISALIGNED):
        sid = dw.order[pos]
        gate, files, infos, geom, _dec, _val = direct_scene(dw, sid)
        bathy = xview3.load_bathymetry(files, infos, gate=gate)
        off = xmask.official_land_blocks(bathy, geom)
        al = xmask.contour_alignment(xmask.contour_vertices_xy(dw.contours[sid]), off, geom)
        oa, om = caches_of(dw, sid, ("official",))["official"]
        assert om["alignment"]["misaligned"] is al.misaligned and om["alignment"]["reason"] == al.reason
        assert om["alignment"]["n_vertices_inside"] == al.n_vertices_inside
        assert np.array_equal(oa["official"], off)
        ga, gm = caches_of(dw, sid, ("groups",))["groups"]
        um = caches_of(dw, sid, ("validity",))["validity"][0]["unit_mask"]
        if pos == POS_MISALIGNED:
            assert al.misaligned and om["cx3_reason"] == "misaligned" and om["status"] == "not_used_cx3"
            assert gm["source"] == "cx3_contour" and gm["group_b_status"] == "not_primary"
            assert np.array_equal(ga["group"], ga["group_contour"])
            assert np.array_equal(ga["group_b"], xmask.groups_rule_b(off, geom))
        else:
            assert not al.misaligned and not om["cx3"] and gm["source"] == "rule_b"
            assert np.array_equal(ga["group"], xmask.groups_rule_b(off, geom))
        if pos == POS_NO_LAND:
            assert not off.any() and al.reason == "no_vertex_no_boundary"
            assert (ga["group"][um] == rule_v3.GROUP_OPEN).all()
        if pos == POS_ALIGNED:
            assert al.n_vertices_inside == len(dw.contours[sid][0]) and (ga["group"][um] == rule_v3.GROUP_COASTAL).any()
            swapped = [c[:, ::-1] for c in dw.contours[sid]]  # (col, row): the order mutant
            assert xmask.contour_alignment(xmask.contour_vertices_xy(swapped), off, geom).misaligned
        if pos == POS_POINT:
            gt = caches_of(dw, sid, ("geometry",))["geometry"][0]["geotransform"]
            assert tuple(gt) == (xs.X0 - xs.PIX_M / 2, xs.PIX_M, 0.0, xs.Y0 + xs.PIX_M / 2, 0.0, -xs.PIX_M)
    sid = dw.order[POS_NO_BATHY]
    oa, om = caches_of(dw, sid, ("official",))["official"]
    assert om["status"] == "unavailable" and om["cx3_reason"] == "missing" and "official" not in oa
    assert sec["pass_b"][sid]["group_b_status"] == "unavailable"
    assert sec["pass_a"][sid]["member"]["present"] is True


def test_the_pending_scene_is_completed_label_free_and_decided_scenes_are_compared(dw):
    sec = dw.phase1_section()
    for k, sid in enumerate(dw.order):
        st = xphase1.item7_state(item_of(dw.g0x_section()["scenes"][sid], 7))
        assert sec["pass_a"][sid]["item7"]["state"] == st
        if st == "pending":
            comp = sec["item7_completion"][sid]
            assert k >= N_DECIDED and comp["cx3"] is sec["pass_a"][sid]["cx3"] and comp["member"]["present"]
        else:
            assert sid not in sec.get("item7_completion", {})
    assert dw.order[POS_PENDING] in sec["item7_completion"]


# ------------------------------------------------------------------ process


def test_quicklooks_follow_the_c2x_record_and_hold_masks_only(aw, monkeypatch):
    order = []
    real_once, real_bytes = xrun.Phase1Log.write_once, xrun.atomic_write_bytes

    def spy_once(self, key, record, **kw):
        order.append(("record", key if isinstance(key, str) else tuple(key)))
        return real_once(self, key, record, **kw)

    def spy_bytes(path, data, **kw):
        order.append(("file", Path(path).name))
        return real_bytes(path, data, **kw)

    monkeypatch.setattr(xrun.Phase1Log, "write_once", spy_once)
    monkeypatch.setattr(xrun, "atomic_write_bytes", spy_bytes)
    assert run(aw, "c2x") == 0
    assert order[0] == ("record", "c2x") and len(order) == 1 + 5 * N_D - 1
    assert all(o[0] == "file" and o[1].endswith(".png") for o in order[1:])
    rec = aw.phase1_section()["c2x"]["quicklooks"]
    no_off = aw.order[POS_NO_BATHY]
    assert rec["official_unavailable"] == [no_off]
    for name, sha in rec["files"].items():
        data = (xrun.quicklook_root(None) / Path(name).name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha
        plane = xphase1.png_plane(data)
        assert set(np.unique(plane).tolist()) <= {0, 255}
    layers = {Path(n).name.rsplit("_", 1)[-1] for n in rec["files"]}
    assert {Path(n).stem.split("_", 1)[1] for n in rec["files"]} == {"L_V1", "L_V2", "L_V3", "N", "official"}
    assert not any(Path(n).name.startswith(no_off) and n.endswith("_official.png") for n in rec["files"])
    assert layers


def test_no_quicklook_is_written_when_the_c2x_record_fails(aw, monkeypatch):
    real_once = xrun.Phase1Log.write_once

    def failing(self, key, record, **kw):
        if key == "c2x":
            raise RuntimeError("the record write failed (synthetic)")
        return real_once(self, key, record, **kw)

    monkeypatch.setattr(xrun.Phase1Log, "write_once", failing)
    assert run(aw, "c2x") == 3
    err = events(aw, "internal_error")[-1]
    assert err["step"] == "c2x" and err["error_type"] == "RuntimeError"
    assert not xrun.quicklook_root(None).exists() or not any(xrun.quicklook_root(None).iterdir())


def test_the_disk_guard_pauses_with_a_record_and_the_run_resumes(gw, monkeypatch):
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 62 * GiB)
    assert run(gw, "check") == 3
    pause = events(gw, "disk_pause")[-1]
    assert pause["guard"] == "start" and pause["step"] == "check" and "d_sets" not in gw.phase1_section()
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    assert run(gw, "check") == 0
    calls = []

    def shrinking(p):
        calls.append(1)
        return 70 * GiB if len(calls) <= 7 else 60 * GiB  # start guard, then the six caches of the first scene

    monkeypatch.setattr(xrun, "FREE_DISK_READER", shrinking)
    assert run(gw, *pass_a_argv(gw)) == 3
    pause = events(gw, "disk_pause")[-1]
    assert pause["guard"] == "pre_write" and pause["step"] == f"pass-a {gw.order[1]} geometry"
    assert sorted(gw.phase1_section()["pass_a"]) == [gw.order[0]]
    assert not (xrun.cache_root(None) / gw.order[1]).exists()
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    assert run(gw, *pass_a_argv(gw)) == 0
    assert sorted(gw.phase1_section()["pass_a"]) == sorted(gw.order)


def test_an_internal_error_writes_its_record_and_nothing_of_the_scene(gw, monkeypatch):
    assert run(gw, "check") == 0

    def boom(*a, **k):
        raise RuntimeError("synthetic failure in the block maxima")

    monkeypatch.setattr(xcfar, "block_max_x3", boom)
    assert run(gw, *pass_a_argv(gw)) == 3
    err = events(gw, "internal_error")[-1]
    assert err["step"] == "pass-a" and err["error_type"] == "RuntimeError" and "block maxima" in err["message"]
    assert "pass_a" not in gw.phase1_section() and not (xrun.cache_root(None) / gw.order[0]).exists()


def _break_missing(w, sid):
    cache_file(sid, "bmax").unlink()
    return "missing"


def _break_truncated(w, sid):
    p = cache_file(sid, "labels")
    p.write_bytes(p.read_bytes()[:200])
    return "does not load"


def _break_shape(w, sid):
    p = cache_file(sid, "validity")
    a, m = xrun.read_cache_npz(p)
    a = dict(a)
    a["N"] = a["N"][:-1]
    p.write_bytes(xrun.npz_bytes(a, m))
    return "shape"


def _break_hash(w, sid):
    edit_log(w, lambda d: d["phase1"]["pass_a"][sid]["caches"]["geometry"].__setitem__("sha256", "0" * 64))
    return "SHA-256 differs from the record"


BREAKS = {"missing": _break_missing, "truncated": _break_truncated, "shape": _break_shape, "hash": _break_hash}


@pytest.mark.parametrize("what", sorted(BREAKS))
def test_the_verifier_catches_a_broken_cache(dw, what):
    sid = dw.order[2]
    needle = BREAKS[what](dw, sid)
    assert run(dw, "verify", "--stage", "p1") == 4
    ver = events(dw, "verification")[-1]
    assert ver["ok"] is False and any(needle in p and sid in p for p in ver["problems"]), ver["problems"][:5]
    assert events(dw, "stop")[-1]["reason"] == "verification_failed"


def _release_last_stop(w: World) -> None:
    ev = events(w)
    idx = max(i for i, e in enumerate(ev) if e["kind"] == "stop")
    assert run(w, "release", "--stop-index", str(idx), "--reason", "seen by the author (synthetic)",
               "--fix", "author decision 9 Dec") == 0


def test_the_verifier_refuses_stale_provenance_unless_a_reason_is_logged(dw, monkeypatch):
    """A7: a changed producing module stales the caches until x_phase1.py stale-reason logs the reason (per
    cache kind); the driver itself is not a producer."""
    name = "src/sarscreen/xmask.py"
    real_hashes = xrun.module_hashes
    real = real_hashes([name])[name]
    monkeypatch.setattr(xrun, "module_hashes", lambda files, **kw: {
        k: ("f" * 64 if k == name else v) for k, v in real_hashes(files, **kw).items()})
    assert run(dw, "verify", "--stage", "p1") == 4
    ver = events(dw, "verification")[-1]
    assert any("producing modules changed without a logged reason" in p for p in ver["problems"])
    _release_last_stop(dw)
    sr = ["stale-reason", "--module", name, "--reason", "a comment only (synthetic)", "--fix", "DEVIATIONS entry 99"]
    assert run(dw, *sr, "--kinds", "labels") == 0
    assert run(dw, "verify", "--stage", "p1") == 4  # the other seven kinds are still stale
    assert not any("labels.npz: producing modules changed" in p for p in events(dw, "verification")[-1]["problems"])
    _release_last_stop(dw)
    assert run(dw, *sr) == 0
    logged = xrun.stale_reasons_of(dw.phase1_section())[name]
    assert [(e["old_sha256"], e["new_sha256"]) for e in logged] == [(real, "f" * 64)] * 2
    assert logged[0]["kinds"] == ["labels"] and logged[1]["kinds"] == list(x_phase1.SCENE_KINDS)
    assert run(dw, "verify", "--stage", "p1") == 0
    ver = events(dw, "verification")[-1]
    assert ver["ok"] is True and ver["stale"]
    before = dw.log.read_bytes()
    assert run(dw, *sr) == 2  # nothing is stale any more
    assert run(dw, "stale-reason", "--module", "scripts/x_phase1.py", "--reason", "x", "--fix", "y") == 2
    assert run(dw, "stale-reason", "--module", name, "--reason", "x") == 2  # no fix reference
    assert dw.log.read_bytes() == before


def test_the_supersede_protocol_replaces_one_scene_with_records(aw):
    sid = aw.order[5]
    old = aw.phase1_section()["pass_a"][sid]
    flags = ["--scene", sid, "--supersede", "--reason", "a fix in the grey values", "--fix", "DEVIATIONS entry 99"]
    old_bytes = {k: cache_file(sid, k).read_bytes() for k in x_phase1.PASS_A_KINDS}
    assert run(aw, *pass_a_argv(aw, *flags)) == 2  # the gate report is unchanged: no logged fix has run
    assert run(aw, *pass_a_argv(aw, "--scene", sid, "--supersede", "--reason", "x")) == 2  # no --fix
    assert run(aw, *pass_a_argv(aw, "--scene", sid, "--reason", "x", "--fix", "y")) == 2  # no --supersede
    assert run(aw, *pass_a_argv(aw, "--scene", "0000000000000000v", "--supersede", "--reason", "x", "--fix", "y")) == 2
    assert {k: cache_file(sid, k).read_bytes() for k in x_phase1.PASS_A_KINDS} == old_bytes
    bump_gate(aw)
    assert run(aw, *pass_a_argv(aw, *flags)) == 0
    sec = aw.phase1_section()
    sup = events(aw, "supersede")
    assert [e["file"] for e in sup] == [xphase1.scene_cache_name(sid, k) for k in x_phase1.PASS_A_KINDS]
    trash = xrun.trash_dir(None)
    for e, k in zip(sup, x_phase1.PASS_A_KINDS):
        moved = trash / e["moved_to"].split("/", 1)[1]
        assert moved.read_bytes() == old_bytes[k] and e["old_sha256"] == hashlib.sha256(old_bytes[k]).hexdigest()
        assert e["reason"] == "a fix in the grey values" and e["fix"] == "DEVIATIONS entry 99"
    assert sec["pass_a"][sid]["gate_report_sha256"] != old["gate_report_sha256"]
    assert sec["reruns"][-1]["key"] == ["pass_a", sid] and sec["reruns"][-1]["previous"] == old
    assert run(aw, "c2x") == 0
    bump_gate(aw, 3)
    assert run(aw, *pass_a_argv(aw, *flags)) == 0  # also after the c2x record (P1-13, B13)
    before = aw.log.read_bytes()
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 2  # c2x was computed from the replaced caches
    assert aw.log.read_bytes() == before


def test_a_recompute_that_changes_a_verdict_stops_before_any_file_moves(aw, monkeypatch):
    sid = aw.order[POS_PENDING]
    real = xmask.contour_alignment

    def misaligned(v, off, geom):
        return dataclasses.replace(real(v, off, geom), misaligned=True, median_distance_m=5000.0)

    monkeypatch.setattr(xmask, "contour_alignment", misaligned)
    before = {k: cache_file(sid, k).read_bytes() for k in x_phase1.PASS_A_KINDS}
    bump_gate(aw)
    flags = ["--scene", sid, "--supersede", "--reason", "a fix", "--fix", "DEVIATIONS entry 99"]
    assert run(aw, *pass_a_argv(aw, *flags)) == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "changed_on_rerun" and "cx3" in stop["fields"]
    assert not events(aw, "supersede")
    assert {k: cache_file(sid, k).read_bytes() for k in x_phase1.PASS_A_KINDS} == before


# ------------------------------------------------------------------ rails and test (19)


def test_the_real_data_root_is_refused_before_it_is_touched(gw, monkeypatch):
    hits = xs.real_folder_spy(monkeypatch)
    before = gw.log.read_bytes()
    assert run(gw, "check", "--root", str(xroot.REAL_DATA_ROOT)) == 2
    assert run(gw, *pass_a_argv(gw), "--root", str(xroot.REAL_DATA_ROOT)) == 2
    assert hits == [] and gw.log.read_bytes() == before


def test_every_writer_refuses_the_project_folder_and_the_real_trash(aw, monkeypatch):
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", PROJECT / "logs")
    assert run(aw, "check") == 2  # the phase-1 log in the project's logs folder (x_holds rail)
    monkeypatch.setattr(x_holds, "DEFAULT_LOG_ROOT", aw.logs)
    for attr in ("DEFAULT_CACHE_ROOT", "DEFAULT_QUICKLOOK_ROOT"):
        old = getattr(xrun, attr)
        monkeypatch.setattr(xrun, attr, PROJECT.joinpath(*xrun.DEFAULT_ROOTS[attr].split("/")))
        assert run(aw, "c2x" if attr == "DEFAULT_QUICKLOOK_ROOT" else "check") == 2, attr
        monkeypatch.setattr(xrun, attr, old)
    assert "c2x" not in aw.phase1_section()
    with pytest.raises(xrun.ProjectPathRefused):
        x_phase1._read_draw(PROJECT)  # the real draw record is never read by a test (string check first)
    sid = aw.order[0]
    before = cache_file(sid, "geometry").read_bytes()
    monkeypatch.setattr(xrun, "DEFAULT_TRASH", xrun.REAL_TRASH)
    bump_gate(aw)
    assert run(aw, *pass_a_argv(aw, "--scene", sid, "--supersede", "--reason", "x", "--fix", "y")) == 2
    assert cache_file(sid, "geometry").read_bytes() == before and not events(aw, "supersede")


def test_the_root_defaults_to_data_root_at_call_time(gw, monkeypatch):
    """Test (19): without --root the driver reads xroot.data_root(None) at call time (the world's root here;
    every pipeline run of this module omits --root); with the conftest default it finds no D."""
    assert run(gw, "check") == 0
    monkeypatch.setattr(xroot, "DEFAULT_DATA_ROOT", gw.base / "no_real_data" / "xview3")
    assert run(gw, "check") == 2
    src = (PROJECT / "scripts" / "x_phase1.py").read_text(encoding="utf-8")
    assert "xroot.data_root(args.root)" in src and "--root" in src


# ------------------------------------------------------------------ the fixes of round R1 (review findings)


RR = ["--rerun-reason", "a fix (synthetic)", "--rerun-fix", "DEVIATIONS entry 99"]


def _scene_flags(sid: str) -> List[str]:
    return ["--scene", sid, "--supersede", "--reason", "a fix in shared code (synthetic)", "--fix", "DEVIATIONS entry 99"]


def _release_all(w: World) -> None:
    idx = [h["index"] for h in xrun.open_holds_of(w.phase1_section())]
    args = ["release"] + [x for i in idx for x in ("--stop-index", str(i))]
    assert run(w, *args, "--reason", "seen by the author (synthetic)", "--fix", "author decision 9 Dec") == 0
    assert xrun.open_holds_of(w.phase1_section()) == []


def test_the_variant_scene_tells_the_chosen_mask_from_the_others(dw):
    """Review finding (completeness F5, mutant D13; mutation M35): in the variant scene L of V2 differs from L
    of V1 and V3 and makes the cell (1, 1) AK, so pass B, item 8 completion, item 15 and G1 depend on the chosen
    variant (V1 in this world)."""
    sid = dw.order[POS_VARIANT]
    assert len(dw.targets[sid]) == 4  # no target was dropped near the strips
    sec = dw.phase1_section()
    assert sec["c2x"]["variant"] == "V1"
    c = caches_of(dw, sid)
    Ls = xphase1.landmasks_from_cache(*c["landmask"])
    assert not np.array_equal(Ls["V1"], Ls["V2"]) and np.array_equal(Ls["V1"], Ls["V3"])
    val = xphase1.validity_from_cache(c["validity"][0])
    geom = xphase1.geometry_from_cache(*c["geometry"])
    bm = xphase1.bmax_from_cache(c["bmax"][0])
    ak = {v: int((np.asarray(xcfar.cfar_cells(bm, Ls[v], val.N, geom).ak) & np.asarray(val.unit_mask)).sum())
          for v in ("V1", "V2")}
    assert ak == {"V1": 0, "V2": 1}
    assert sec["pass_b"][sid]["n_ak_units"] == sec["item8_completion"][sid]["n_ak_units"] == ak["V1"]
    assert c["cfar_cells"][1]["variant"] == c["groups"][1]["variant"] == "V1"


def test_pass_b_uses_only_the_chosen_variant(aw, monkeypatch):
    assert run(aw, "c2x") == 0
    chosen = aw.phase1_section()["c2x"]["variant"]
    seen = []
    real = xcfar.cfar_cells

    def spy(bmax, L, N, geom, *a, **k):
        seen.append((geom.scene_id, np.asarray(L).copy()))
        return real(bmax, L, N, geom, *a, **k)

    monkeypatch.setattr(xcfar, "cfar_cells", spy)
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 0
    assert len(seen) == N_D
    for sid, L in seen:
        Ls = xphase1.landmasks_from_cache(*caches_of(aw, sid, ("landmask",))["landmask"])
        assert np.array_equal(L, Ls[chosen])
    assert any(not np.array_equal(L, xphase1.landmasks_from_cache(*caches_of(aw, sid, ("landmask",))["landmask"])["V2"])
               for sid, L in seen)


def test_an_undecidable_bathymetry_crs_is_the_entry_21_stop(gw, monkeypatch):
    """P1-03 pass A step 8 (DEVIATIONS entry 21): an undecidable CRS is a stop (exit 4), never C-X3 "crs" and
    never an internal error; the stop record carries the run environment (A12)."""
    assert run(gw, "check") == 0
    sid = gw.order[POS_POINT]
    real = xp1cache.item7_recompute

    def undecided(geom, *a, **k):
        if geom.scene_id == sid:
            raise xmask.CrsUndecided("the reader gave no EPSG code for bathymetry.tif (synthetic)")
        return real(geom, *a, **k)

    monkeypatch.setattr(xp1cache, "item7_recompute", undecided)
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == "item7_crs_undecided" and stop["scene"] == sid
    assert set(stop["environment"]) >= {"pins", "macos", "seeds"}
    assert sorted(gw.phase1_section()["pass_a"]) == sorted(gw.order[:POS_POINT])


def test_the_d_label_totals_are_checked_after_the_pass_a_loop(aw):
    """P1-03 pass A step 10 (mutant D07): per-scene totals that agree with a D total that does not are a stop
    after the loop; the item 7 completion of the resumed scene is kept (it equals the recomputation)."""
    last = aw.order[-1]
    comp = aw.phase1_section()["item7_completion"][last]

    def edit(d):
        item_of(d["g0x"]["labels"]["validation"], 12)["details"]["total"]["n_rows"] += 1
        d["phase1"]["pass_a"].pop(last)

    edit_log(aw, edit)
    shutil.rmtree(xrun.cache_root(None) / last)
    assert run(aw, *pass_a_argv(aw)) == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "label_totals" and stop["totals"]["n_rows"] + 1 == stop["record"]["n_rows"]
    sec = aw.phase1_section()
    assert last in sec["pass_a"] and sec["item7_completion"][last] == comp


def test_a_missing_pass_a_cache_stops_c2x(aw):
    sid = aw.order[POS_ALIGNED]
    cache_file(sid, "labels").unlink()
    assert run(aw, "c2x") == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "cache_missing" and stop["scene"] == sid and "c2x" not in aw.phase1_section()


def test_a_tampered_pass_a_cache_stops_c2x(aw):
    sid = aw.order[POS_ALIGNED]
    p = cache_file(sid, "landmask")
    a, m = xrun.read_cache_npz(p)
    a = dict(a)
    a["L_V1"] = a["L_V1"].copy()
    a["L_V1"][0, 0] = not a["L_V1"][0, 0]
    p.write_bytes(xrun.npz_bytes(a, m))
    assert run(aw, "c2x") == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "cache_changed" and stop["scene"] == sid and "c2x" not in aw.phase1_section()


def test_a_stop_holds_every_later_subcommand_until_the_author_releases_it(aw, monkeypatch, capsys):
    """P1-03 "no open hold" and exit checklist item 4 (review fidelity F1, completeness F3): a c2x re-run whose
    choice changes stops and keeps the old record; every subcommand except check, release and stale-reason
    then refuses (exit 2, no record, the refusal names the stop) until a release record names the stop."""
    assert run(aw, "c2x") == 0
    old = aw.phase1_section()["c2x"]
    patched = {"on": True}
    real = xmask.c2x_select

    def select(stats, *, c1, v2_admissible):
        return ("V3", "patched") if patched["on"] else real(stats, c1=c1, v2_admissible=v2_admissible)

    monkeypatch.setattr(xmask, "c2x_select", select)
    bump_gate(aw)
    assert run(aw, "c2x", *RR) == 4
    stop_i = len(events(aw)) - 1
    assert events(aw)[stop_i]["reason"] == "changed_on_rerun" and aw.phase1_section()["c2x"] == old
    before = aw.log.read_bytes()
    # the refusal is the hold itself: exit 2 alone does not prove it, because in this world read-only, remove-d and
    # discard-core also refuse for other reasons (no verification of stage all, no scls_d2_scores record); without
    # its hold check discard-core still exits 2 here but moves the core file under an open hold in a world where
    # score-d2 left it (review of the R3 proofs, ff_b2 important finding)
    want = f"1 open driver hold(s) (event {stop_i}: changed_on_rerun"
    for argv in (["pass-b", "--shoreline", str(aw.shoreline)], ["g1"], ["verify", "--stage", "p1"], ["c2x", *RR],
                 pass_a_argv(aw), pass_a_argv(aw, *_scene_flags(aw.order[0])), ["read-only"],
                 ["remove-d", "--approved", "2026-12-10T12:00:00Z"], ["discard-core", "--reason", "x"]):
        assert argv[0] not in x_phase1.HOLD_FREE
        capsys.readouterr()
        assert run(aw, *argv) == 2, argv
        out = capsys.readouterr()
        assert want in out.out + out.err, (argv, (out.out + out.err)[-600:])
    assert aw.log.read_bytes() == before
    assert run(aw, "check") == 0
    assert [h["index"] for h in events(aw, "preconditions")[-1]["holds"]] == [stop_i]
    rel = ["--reason", "the patched choice was a test (synthetic)", "--fix", "author decision 9 Dec"]
    assert run(aw, "release", "--stop-index", str(stop_i - 1), *rel) == 2  # not a stop record
    assert run(aw, "release", "--stop-index", str(stop_i), "--reason", "x") == 2  # no fix reference
    assert run(aw, "release", *rel) == 2  # no index
    assert run(aw, "release", "--stop-index", str(stop_i), *rel) == 0
    r = events(aw, "release")[-1]
    assert r["stop_index"] == stop_i and r["stop"]["reason"] == "changed_on_rerun" and r["environment"]
    assert run(aw, "release", "--stop-index", str(stop_i), *rel) == 2  # released already
    patched["on"] = False
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 0
    assert all(r["variant"] == old["variant"] for r in aw.phase1_section()["pass_b"].values())


class _GetLog:
    """The reading side of a phase1 log for a decision table: get(name) of top-level records."""

    def __init__(self, recs):
        self.recs = recs

    def get(self, *keys):
        return self.recs.get(keys[0]) if len(keys) == 1 else None


def test_r3_crop_supersede_guard_decision_table():
    """R2c item 11 (author decision 2 of 10 Dec 2026; B12, B13): the crop-store supersede of x_crops.py (args
    with supersede True and no subcommand) is refused while G2 fails and no C10 fix record exists; every other row
    passes. Narrow: a g2_failed record does not extend the refusal (DEC11 decision 12)."""
    from types import SimpleNamespace as NS

    guard = x_phase1._require_logged_fix_for_crop_supersede
    failed, passed = {"kind": "g2", "passed": False}, {"kind": "g2", "passed": True}
    c10 = {"kind": "c10", "fix": "DEVIATIONS entry 30"}
    g2f = {"kind": "g2_failed", "reason": "no_fix_found"}

    def ctx(recs, **args):
        return NS(args=NS(**args), log=_GetLog(recs))

    for recs in ({"g2": failed}, {"g2": failed, xphase1.G2_FAILED_KEY: g2f}, {"g2": {"kind": "g2"}}):
        with pytest.raises(xrun.RunRefused) as ei:
            guard(ctx(recs, supersede=True, reason="r", fix="f"))
        assert str(ei.value) == ("B12, B13: G2 failed and no C10 fix record exists: a crop-store supersede now would "
                                 "be an unlogged fix; log the fix first with x_detector.py c10, or report the failure "
                                 "with x_detector.py report-g2-failed")
    rows = (({"g2": failed, "c10": c10}, {"supersede": True}), ({"g2": passed}, {"supersede": True}),
            ({}, {"supersede": True}), ({xphase1.G2_FAILED_KEY: g2f}, {"supersede": True}),
            ({"g2": failed}, {"supersede": True, "cmd": "pass-a"}),
            ({"g2": failed}, {"supersede": True, "cmd": "pass-b"}), ({"g2": failed}, {"supersede": False}),
            ({"g2": failed}, {"supersede": 1}), ({"g2": failed}, {}))
    for recs, args in rows:
        assert guard(ctx(recs, **args)) is None, (recs, args)


def test_a_g1_rerun_that_changes_the_verdict_stops_and_holds_verify(dw, monkeypatch):
    old = dw.phase1_section()["g1"]
    real = xphase1.g1_record

    def flipped(table):
        r = real(table)
        r["verdict"] = "fail" if r["verdict"] == "pass" else "pass"
        return r

    monkeypatch.setattr(xphase1, "g1_record", flipped)
    bump_gate(dw)
    assert run(dw, "g1", *RR) == 4
    stop = events(dw, "stop")[-1]
    assert stop["reason"] == "changed_on_rerun" and stop["fields"] == ["verdict"]
    assert dw.phase1_section()["g1"] == old
    assert run(dw, "verify", "--stage", "p1") == 2


def test_a_verdict_change_on_a_pass_a_recompute_holds_c2x(aw, monkeypatch):
    sid = aw.order[POS_PENDING]
    real = xmask.contour_alignment
    monkeypatch.setattr(xmask, "contour_alignment", lambda v, off, geom: dataclasses.replace(
        real(v, off, geom), misaligned=True, median_distance_m=5000.0))
    bump_gate(aw)
    assert run(aw, *pass_a_argv(aw, *_scene_flags(sid))) == 4
    assert run(aw, "c2x") == 2 and "c2x" not in aw.phase1_section()


def test_a_shared_code_fix_after_g1_recomputes_one_scene_and_reruns_every_derived_record(dw):
    """P1-13 and P1-19c step 5 / B13 (review completeness F1): after the whole pipeline a pass-A cache is
    replaced through the single-scene recompute mode; every record built on it is stale (pass-b, g1 and verify
    refuse or fail) until c2x is re-run, the scene's pass B is recomputed (with item 15 again) and g1 is
    re-run; then verify passes."""
    sid = dw.order[7]
    sh = ["--shoreline", str(dw.shoreline)]
    old = dw.phase1_section()
    bump_gate(dw)
    assert run(dw, *pass_a_argv(dw, *_scene_flags(sid))) == 0
    before = dw.log.read_bytes()
    assert run(dw, "pass-b", *sh) == 2 and run(dw, "g1", *RR) == 2
    assert dw.log.read_bytes() == before
    assert run(dw, "verify", "--stage", "p1") == 4
    ver = events(dw, "verification")[-1]
    assert ver["inputs_ok"] is False and any(p.startswith("phase1.c2x: computed from caches") for p in ver["problems"])
    _release_all(dw)
    assert run(dw, "c2x", *RR) == 0
    assert run(dw, "pass-b", *sh) == 2  # the pass-B record of the scene is stale
    assert run(dw, "pass-b", *sh, *RR) == 2
    assert run(dw, "g1", *RR) == 2
    assert run(dw, "pass-b", *sh, *_scene_flags(sid), *RR) == 2  # one reason and fix per run
    assert run(dw, "pass-b", *sh, *_scene_flags(sid)) == 0
    sec = dw.phase1_section()
    keys = [r["key"] for r in sec["reruns"]]
    assert ["pass_a", sid] in keys and ["c2x"] in keys and ["item8_completion", sid] in keys
    assert ["pass_b", sid] in keys and ["item15"] in keys
    sup = [e["file"] for e in events(dw, "supersede")]
    assert sup == [xphase1.scene_cache_name(sid, k) for k in (*x_phase1.PASS_A_KINDS, *x_phase1.PASS_B_KINDS)]
    assert sec["pass_b"][sid]["gate_report_sha256"] != old["pass_b"][sid]["gate_report_sha256"]
    assert run(dw, "g1", *RR) == 0
    assert run(dw, "verify", "--stage", "p1") == 0
    assert dw.phase1_section()["g1"]["verdict"] == old["g1"]["verdict"]


def test_item15_is_rerun_only_with_a_logged_reason_and_fix(dw):
    sh = ["--shoreline", str(dw.shoreline)]
    old = dw.phase1_section()["item15"]
    assert run(dw, "pass-b", *sh) == 0  # complete; item 15 recorded before
    assert dw.phase1_section()["item15"] == old
    assert run(dw, "pass-b", *sh, *RR) == 2  # the gate report is unchanged
    bump_gate(dw)
    assert run(dw, "pass-b", *sh, *RR) == 0
    now = dw.phase1_section()
    assert now["reruns"][-1]["key"] == ["item15"] and now["reruns"][-1]["previous"] == old
    assert now["item15"]["item15"] == old["item15"] and now["item15"]["inputs"] == old["inputs"]


def test_an_interrupted_c2x_writes_its_missing_quicklooks_on_the_next_run(aw, monkeypatch):
    """A8 (review fidelity F6, completeness F4): the quicklook SHA-256 values are in the c2x record, computed
    before it; a run that stops after the record writes the missing files next time, checked against it."""
    real = xrun.atomic_write_bytes
    n = {"k": 0}

    def failing(path, data, **kw):
        n["k"] += 1
        if n["k"] > 3:
            raise OSError("the disk went away (synthetic)")
        return real(path, data, **kw)

    monkeypatch.setattr(xrun, "atomic_write_bytes", failing)
    assert run(aw, "c2x") == 3
    rec = aw.phase1_section()["c2x"]
    assert len(list(xrun.quicklook_root(None).iterdir())) == 3
    monkeypatch.setattr(xrun, "atomic_write_bytes", real)
    assert run(aw, "c2x") == 0
    assert aw.phase1_section()["c2x"] == rec and "reruns" not in aw.phase1_section()
    for name, sha in rec["quicklooks"]["files"].items():
        assert hashlib.sha256((xrun.quicklook_root(None) / Path(name).name).read_bytes()).hexdigest() == sha
    assert run(aw, "c2x") == 2  # written once, nothing to resume
    p = next(iter(sorted(xrun.quicklook_root(None).iterdir())))
    p.write_bytes(b"not a png")
    assert run(aw, "c2x") == 4 and events(aw, "stop")[-1]["reason"] == "quicklook_changed"


def test_a_resumed_c2x_that_chooses_another_variant_stops(aw, monkeypatch):
    """The resume of an interrupted c2x recomputes the choice; another variant than the record's is the stop
    c2x_changed (an open hold), and nothing more is written."""
    real = xrun.atomic_write_bytes

    def failing(path, data, **kw):
        raise OSError("the disk went away (synthetic)")

    monkeypatch.setattr(xrun, "atomic_write_bytes", failing)
    assert run(aw, "c2x") == 3
    rec = aw.phase1_section()["c2x"]
    monkeypatch.setattr(xrun, "atomic_write_bytes", real)
    real_decide = xphase1.c2x_decide
    other = {"V1": "V3", "V2": "V1", "V3": "V1"}[rec["variant"]]
    monkeypatch.setattr(xphase1, "c2x_decide", lambda stats, **k: dict(real_decide(stats, **k), variant=other))
    assert run(aw, "c2x") == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "c2x_changed" and stop["previous"] == rec["variant"] and stop["new"] == other
    assert aw.phase1_section()["c2x"] == rec and not list(xrun.quicklook_root(None).glob("*.png"))
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 2  # held


def test_a_pass_a_record_that_disagrees_with_item_7_on_cx3_stops_c2x(aw):
    sid = aw.order[POS_ALIGNED]

    def edit(d):
        rec = d["phase1"]["pass_a"][sid]
        rec["cx3"] = not rec["cx3"]

    edit_log(aw, edit)
    assert run(aw, "c2x") == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "cx3_record" and stop["scene"] == sid and "c2x" not in aw.phase1_section()


def test_an_interrupted_pass_b_keeps_an_equal_completion_and_stops_on_a_different_one(aw, monkeypatch):
    """Review completeness F7: a crash between the item 8 completion and the pass-B record does not block the
    resume; a completion that differs from the recomputation is a stop."""
    assert run(aw, "c2x") == 0
    sid = aw.order[0]
    real = xrun.Phase1Log.write_once

    def failing(self, key, record, **kw):
        if key == ("pass_b", sid):
            raise RuntimeError("crash before the pass-B record (synthetic)")
        return real(self, key, record, **kw)

    monkeypatch.setattr(xrun.Phase1Log, "write_once", failing)
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 3
    monkeypatch.setattr(xrun.Phase1Log, "write_once", real)
    comp = aw.phase1_section()["item8_completion"][sid]
    edit_log(aw, lambda d: d["phase1"]["item8_completion"][sid].__setitem__("n_units", comp["n_units"] + 1))
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 4
    assert events(aw, "stop")[-1]["reason"] == "resume_mismatch" and events(aw, "stop")[-1]["scene"] == sid
    edit_log(aw, lambda d: d["phase1"]["item8_completion"].__setitem__(sid, comp))
    _release_all(aw)
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 0
    sec = aw.phase1_section()
    assert sec["item8_completion"][sid] == comp and sorted(sec["pass_b"]) == sorted(aw.order)


def test_check_logs_the_free_disk_with_a_planned_write_of_zero(gw, monkeypatch):
    """A11 binds writing steps (review fidelity F3): check starts at 63 GiB free and logs its df reading."""
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: int(63.5 * GiB))
    assert run(gw, "check") == 0
    disk = events(gw, "preconditions")[-1]["disk"]
    assert disk["planned_bytes"] == 0 and disk["free_bytes"] == int(63.5 * GiB)


@pytest.mark.parametrize("which", ["root", "labels", "labels_gz", "shoreline_tgz", "shoreline_tar", "shoreline_named"])
def test_lookalike_public_names_are_refused_by_name(gw, monkeypatch, which):
    def no(*a, **k):
        raise AssertionError("a file call ran before the public name was refused")

    monkeypatch.setattr(xroot, "verify_freeze", no)
    sh = str(gw.shoreline)
    argv = {"root": ["check", "--root", str(gw.root / "public_scenes")],
            "labels": ["pass-a", "--labels", str(gw.root / "Public-2.csv"), "--shoreline", sh],
            "labels_gz": ["pass-a", "--labels", str(gw.root / "public.csv.gz"), "--shoreline", sh],
            "shoreline_tgz": ["pass-b", "--shoreline", str(gw.root / "shoreline" / "public.tgz")],
            "shoreline_tar": ["pass-b", "--shoreline", str(gw.root / "shoreline" / "PUBLIC.tar")],
            "shoreline_named": ["pass-b", "--shoreline", str(gw.root / "shoreline" / "public_shoreline.tar.gz")]}[which]
    before = gw.log.read_bytes()
    assert run(gw, *argv) == 2
    assert gw.log.read_bytes() == before
    assert not x_phase1._PUBLIC_RE.match("publication") and not x_phase1._PUBLIC_RE.match("validation")


_AUDIT = {"root": None, "hits": []}
_FILE_EVENTS = ("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.replace", "os.remove", "os.rmdir",
                "os.chmod", "os.utime", "os.truncate", "shutil.copyfile", "shutil.rmtree", "os.symlink", "os.link")


def _audit_hook(event, args):  # installed once per session; active only while _AUDIT["root"] is set
    root = _AUDIT["root"]
    if root is None or event not in _FILE_EVENTS:
        return
    for a in args:
        if isinstance(a, (str, bytes, os.PathLike)):
            try:
                p = os.fsdecode(a)
            except TypeError:
                continue
            if p == root or p.startswith(root + os.sep):
                _AUDIT["hits"].append((event, Path(p).name))


def test_a_closed_gate_refuses_every_subcommand_before_any_file_call_under_the_data_root(gw, monkeypatch):
    """P1-03 and review rails F4 (mutation M30a): with open_gate refusing, every subcommand exits 2, the gate is
    asked once per run, no loader of D files runs and no file call reaches the data root (or the folder its
    scenes link to); the log is unchanged."""
    calls = []

    def refuse(r=None, *, purpose="read", report=None):
        calls.append("open_gate")
        raise xroot.DataAccessRefused("the gate report is stale (synthetic)")

    def no(*a, **k):
        raise AssertionError("a loader of D files ran before open_gate")

    monkeypatch.setattr(xroot, "open_gate", refuse)
    for owner, name in ((x_g0x, "result_lines"), (x_g0x, "scene_states"), (x_download, "read_states"),
                        (xview3, "locate_scene"), (xview3, "read_contour_members"), (xg0x, "item9_file_hash")):
        monkeypatch.setattr(owner, name, no)
    stats = []
    real_stat, real_lstat = os.stat, os.lstat
    roots = [os.path.normpath(str(gw.root)), os.path.normpath(str((gw.root / "validation").resolve()))]

    def watch(fn):
        def wrapped(p, *a, **k):
            s = os.fsdecode(p) if isinstance(p, (str, bytes, os.PathLike)) else ""
            if any(s == r or s.startswith(r + os.sep) for r in roots):
                stats.append(Path(s).name)
            return fn(p, *a, **k)
        return wrapped

    monkeypatch.setattr(os, "stat", watch(real_stat))
    monkeypatch.setattr(os, "lstat", watch(real_lstat))
    if not getattr(_audit_hook, "installed", False):
        sys.addaudithook(_audit_hook)
        _audit_hook.installed = True
    before = gw.log.read_bytes()
    argvs = (["check"], pass_a_argv(gw), ["c2x"], ["pass-b", "--shoreline", str(gw.shoreline)], ["g1"],
             ["verify", "--stage", "p1"], ["release", "--stop-index", "0", "--reason", "x", "--fix", "y"],
             ["stale-reason", "--module", "src/sarscreen/xmask.py", "--reason", "x", "--fix", "y"],
             ["read-only"], ["exit-report", "--confirmed", "2=2026-12-10T12:00:00Z"],
             ["remove-d", "--approved", "2026-12-10T12:00:00Z"], ["discard-core", "--reason", "x"])
    assert sorted(a[0] for a in argvs) == sorted(x_phase1.SUBCOMMANDS) and len(argvs) == 12
    hits = []
    for r in roots:
        _AUDIT["root"], _AUDIT["hits"] = r, []
        try:
            for argv in argvs:
                assert run(gw, *argv) == 2, argv
        finally:
            _AUDIT["root"] = None
        hits += _AUDIT["hits"]
    assert calls == ["open_gate"] * 2 * len(argvs)
    assert hits == [] and stats == [] and gw.log.read_bytes() == before


def test_every_subcommand_refuses_a_pin_mismatch(dw, monkeypatch):
    real = xrun.check_pins
    monkeypatch.setattr(xrun, "check_pins", lambda **kw: real(version_of=lambda name: "0.0.1"))
    before = dw.log.read_bytes()
    assert run(dw, "verify", "--stage", "p1") == 2
    assert run(dw, "g1", *RR) == 2
    assert run(dw, "release", "--stop-index", "0", "--reason", "x", "--fix", "y") == 2
    assert dw.log.read_bytes() == before


def test_a_second_c2x_is_refused_before_any_computation(dw, monkeypatch):
    before = dw.log.read_bytes()

    def boom(*a, **k):
        raise AssertionError("C2-X recomputed on a second run without the re-run conditions")

    monkeypatch.setattr(xphase1, "c2x_statistics", boom)
    assert run(dw, "c2x") == 2
    assert dw.log.read_bytes() == before


def test_official_land_one_block_differs_in_pass_b(aw, monkeypatch):
    """One official land block far from the coast changes between pass A and pass B (no C-X3 change)."""
    assert run(aw, "c2x") == 0
    sid = aw.order[POS_ALIGNED]
    real = xmask.official_land_blocks

    def flipped(bathy, geom, *a, **k):
        off = np.array(real(bathy, geom, *a, **k), copy=True)
        if geom.scene_id == sid:
            off[0, 0] = not off[0, 0]
        return off

    monkeypatch.setattr(xmask, "official_land_blocks", flipped)
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "official_pass_b" and stop["scene"] == sid
    assert any(d["category"] == "official" and d["field"] == "blocks" for d in stop.get("differences") or [])


def test_s_vh_or_labels_records_of_other_scenes_stop(gw):
    edit_log(gw, lambda d: d["g0x"][x_g0x.S_VH_KEY]["scenes"].reverse())
    assert run(gw, "check") == 4 and events(gw, "stop")[-1]["reason"] == "s_vh_scenes"
    _release_all(gw)
    edit_log(gw, lambda d: d["g0x"][x_g0x.S_VH_KEY]["scenes"].reverse())
    edit_log(gw, lambda d: d["g0x"]["labels"]["validation"]["accepted"].reverse())
    assert run(gw, "check") == 4 and events(gw, "stop")[-1]["reason"] == "labels_scenes"


def test_an_inconsistent_s_vh_record_stops(gw):
    """The s_VH record is read, not recomputed; a record whose v2_admissible contradicts its counts stops."""
    edit_log(gw, lambda d: d["g0x"][x_g0x.S_VH_KEY].__setitem__(
        "v2_admissible", not d["g0x"][x_g0x.S_VH_KEY]["v2_admissible"]))
    assert run(gw, "check") == 4 and events(gw, "stop")[-1]["reason"] == "s_vh_record"
    assert "c1" not in phase1_or_empty(gw) and "d_sets" not in phase1_or_empty(gw)


def test_changed_c1_evidence_on_a_repeated_check_stops(aw, monkeypatch):
    real = xg0x.c1_evidence

    def changed(*a, **k):
        r = real(*a, **k)
        return dataclasses.replace(r, details=dict(r.details, n_passed=int(r.details["n_passed"]) - 1))

    monkeypatch.setattr(xg0x, "c1_evidence", changed)
    assert run(aw, "check") == 4 and events(aw, "stop")[-1]["reason"] == "c1_changed"


def test_contours_that_differ_from_pass_a_stop_in_pass_b(aw):
    assert run(aw, "c2x") == 0
    sid = aw.order[POS_ALIGNED]
    shifted = {s: ([c + np.array([0.0, 1.0]) for c in aw.contours[s]] if s == sid else aw.contours[s])
               for s in aw.order}
    xs.write_shoreline_archive(aw.shoreline, shifted)
    aw.expected_sha1["shoreline"] = hashlib.sha1(aw.shoreline.read_bytes()).hexdigest()
    hgate = xroot.synthetic_gate(aw.root, purpose="hash")
    assert x_g0x.run_hash(aw.shoreline, "shoreline", "validation", gate=hgate, log_path=aw.log)[0] == 0
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "contours" and stop["scene"] == sid


def test_geometry_that_differs_from_pass_a_stops_in_pass_b(aw, monkeypatch):
    assert run(aw, "c2x") == 0
    sid = aw.order[POS_ALIGNED]
    real = xview3.scene_geometry

    def moved(info, scene_id, split):
        g = real(info, scene_id, split)
        if scene_id != sid:
            return g
        gt = list(g.geotransform)
        gt[0] += 1.0
        return dataclasses.replace(g, geotransform=tuple(gt))

    monkeypatch.setattr(xview3, "scene_geometry", moved)
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 4
    stop = events(aw, "stop")[-1]
    assert stop["reason"] == "geometry" and stop["scene"] == sid


def test_a_c2x_record_of_another_d_stops_pass_b(aw):
    assert run(aw, "c2x") == 0
    edit_log(aw, lambda d: d["phase1"]["c2x"]["d_order"].reverse())
    assert run(aw, "pass-b", "--shoreline", str(aw.shoreline)) == 4
    assert events(aw, "stop")[-1]["reason"] == "c2x_d_order" and "pass_b" not in aw.phase1_section()


def test_c2x_rechecks_the_d_label_totals(aw):
    def edit(d):
        item_of(d["g0x"]["labels"]["validation"], 12)["details"]["total"]["n_rows"] += 1

    edit_log(aw, edit)
    assert run(aw, "c2x") == 4
    assert events(aw, "stop")[-1]["reason"] == "label_totals" and "c2x" not in aw.phase1_section()


def test_a_grid_mismatch_stops_before_the_decode(gw, monkeypatch):
    sid = gw.order[POS_POINT]

    def edit(d):
        item_of(d["g0x"]["scenes"][sid], 8)["details"]["n_cells"] += 1

    edit_log(gw, edit)
    assert run(gw, "check") == 0
    decoded = []
    real = xview3.decode_scene

    def spy(files, infos, **k):
        decoded.append(files)
        return real(files, infos, **k)

    monkeypatch.setattr(xview3, "decode_scene", spy)
    assert run(gw, *pass_a_argv(gw)) == 4
    assert events(gw, "stop")[-1]["reason"] == "item8_grid"
    assert len(decoded) == POS_POINT  # the scenes before it only


@pytest.mark.parametrize("case", ["scene_folder_missing", "ambiguous_layout", "vv_missing", "ContourFormatError",
                                  "LabelValueError", "item7_stops"])
def test_the_reader_stops_of_pass_a_are_stops_with_their_reasons(gw, monkeypatch, case):
    """Review completeness F9: the pass-A stops raised by the readers (scene folder, layout, VV band, archive and
    label formats, a G0-X item 7 stop) are stops (exit 4) with their reasons, never internal errors."""
    assert run(gw, "check") == 0
    sid = gw.order[0]
    real_locate, real_headers = xview3.locate_scene, xview3.read_headers

    def locate(root, split, scene, **k):
        if scene == sid and case == "scene_folder_missing":
            raise FileNotFoundError("synthetic")
        if scene == sid and case == "ambiguous_layout":
            raise ValueError("synthetic")
        return real_locate(root, split, scene, **k)

    def headers(files, **k):
        out = dict(real_headers(files, **k))
        if case == "vv_missing" and files.scene_id == sid:
            out.pop("vv")
        return out

    def broken(*a, **k):
        raise {"ContourFormatError": xview3.ContourFormatError,
               "LabelValueError": xlabels.LabelValueError}[case]("synthetic format error")

    def item7(geom, *a, **k):
        raise ValueError("G0-X item 7 stops: synthetic")

    monkeypatch.setattr(xview3, "locate_scene", locate)
    monkeypatch.setattr(xview3, "read_headers", headers)
    if case == "ContourFormatError":
        monkeypatch.setattr(xview3, "read_contour_members", broken)
    if case == "LabelValueError":
        monkeypatch.setattr(xlabels, "read_label_file", broken)
    if case == "item7_stops":
        monkeypatch.setattr(xp1cache, "item7_of_scene", item7)
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == case and phase1_or_empty(gw).get("pass_a") in (None, {})
    assert stop.get("scene") in (sid, None)


@pytest.mark.parametrize("case", ["item7_state", "disagreement"])
def test_an_item7_state_pass_a_cannot_complete_and_a_disagreement_are_stops(gw, monkeypatch, case):
    """Review completeness F9: a G0-X item 7 that pass A cannot complete (A1) and an integrity disagreement
    raised by a comparison (A5) are stops with their reasons, before any cache of the scene is written."""
    assert run(gw, "check") == 0
    sid = gw.order[0]
    if case == "item7_state":  # the driver's only call is the pass-A state of the scene being processed
        monkeypatch.setattr(xphase1, "item7_state", lambda logged: "pending_other")
    else:
        def disagree(*a, **k):
            raise xphase1.Disagreement("synthetic disagreement", [{"category": "item8", "field": "n_valid",
                                                                   "logged": 1, "now": 2}])

        monkeypatch.setattr(xphase1, "item8_compare", disagree)
    assert run(gw, *pass_a_argv(gw)) == 4
    stop = events(gw, "stop")[-1]
    assert stop["reason"] == case and not (xrun.cache_root(None) / sid).exists()
    if case == "item7_state":
        assert stop["scene"] == sid and stop["state"] == "pending_other"
    else:
        assert stop["differences"][0]["field"] == "n_valid"


# ------------------------------------------------------------------ source scans


ENTRY_GUARDS = ("verify_freeze", "open_gate")
DATA_LOADERS = ("read_states", "scene_states", "result_lines", "locate_scene", "read_headers", "decode_scene",
                "load_bathymetry", "owi_value_counts", "read_label_file", "read_contour_members",
                "read_contours_from_archive", "read_contour_file", "item9_file_hash", "parse_tiff", "read_geotiff")
HELPER_SCRIPTS = ("x_cachelist.py", "x_holds.py", "x_outcome.py", "x_tcachelist.py")  # scripts/x_*.py without an entry point


def _has_entry_point(tree: ast.Module) -> bool:
    for n in tree.body:
        if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) \
                and n.test.left.id == "__name__":
            return True
    return False


def _first_guard_from_main(tree: ast.Module) -> bool:
    """True if the code reachable from main() (module functions called by name, followed in evaluation order)
    calls verify_freeze or open_gate before the first loader of D files (DATA_LOADERS: the downloader's logs
    and result lines in the data root, scene folders, rasters, label files, shoreline archives and contour
    files, item 9 hashing). Reading a log or the project's frozen files is not a read of D files."""
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    readers = set(DATA_LOADERS)
    seen = set()

    def in_eval_order(node):
        """The calls under ``node`` in evaluation order: statements in source order, the arguments of a call
        before the call itself."""
        for child in ast.iter_child_nodes(node):
            yield from in_eval_order(child)
        if isinstance(node, ast.Call):
            yield node

    def walk(fn) -> str:
        if fn.name in seen:
            return ""
        seen.add(fn.name)
        for c in in_eval_order(fn):
            name = c.func.attr if isinstance(c.func, ast.Attribute) else (c.func.id if isinstance(c.func, ast.Name)
                                                                          else "")
            if name in ENTRY_GUARDS:
                return "guard"
            if name in readers:
                return "read"
            if name in funcs:
                got = walk(funcs[name])
                if got:
                    return got
        return ""

    return "main" in funcs and walk(funcs["main"]) == "guard"


def test_entry_point_scripts_call_verify_freeze_or_open_gate_first():
    """P1-03 source scan: every scripts/x_*.py with an entry point, except x_lists.py (the list parser, which
    reads the lists only to write the link-free manifest), reaches verify_freeze or open_gate from main()
    before any loader of D files; the helper modules without an entry point are listed by name. A scan that
    sees no guard before a loader fails (checked on a toy source below)."""
    scripts = sorted((PROJECT / "scripts").glob("x_*.py"))
    helpers, checked = [], []
    for p in scripts:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        if not _has_entry_point(tree):
            helpers.append(p.name)
            continue
        if p.name == "x_lists.py":
            continue
        assert _first_guard_from_main(tree), p.name
        checked.append(p.name)
    assert tuple(helpers) == HELPER_SCRIPTS
    assert "x_phase1.py" in checked and "x_g0x.py" in checked and "x_draw.py" in checked
    bad = ast.parse("def helper(root):\n    return xview3.locate_scene(root)\n\ndef main():\n    helper(1)\n"
                    "    xroot.verify_freeze(2)\n\nif __name__ == '__main__':\n    main()\n")
    good = ast.parse("def main():\n    g = xroot.open_gate(xroot.data_root(None))\n    xview3.locate_scene(g)\n")
    assert _has_entry_point(bad) and not _first_guard_from_main(bad) and _first_guard_from_main(good)


def test_the_driver_source_holds_no_link_no_public_read_and_no_parallel_scene_loop():
    src = (PROJECT / "scripts" / "x_phase1.py").read_text(encoding="utf-8")
    assert "://" not in src and "www." not in src
    assert src.isascii() and "\u2013" not in src and "\u2014" not in src
    for word in ("ThreadPoolExecutor", "ProcessPool", "multiprocessing", "concurrent.futures"):
        assert word not in src
    tree = ast.parse(src)
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not any(c.endswith("public.csv") or c.endswith("public.tar.gz") for c in consts)


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_x_phase1_script.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(xroot.PHASE1_TEST_FILES)
