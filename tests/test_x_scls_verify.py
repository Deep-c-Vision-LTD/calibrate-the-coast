"""verify --stage learning and --stage all over the S-CLS caches (code round R2b of xview3_dev/PHASE1_PLAN.md,
P1-05, stage C; answer C1, the section 7 table and exit checklist item 12).

The world is the S-CLS world of tests/test_x_scls_script.py (its module fixtures are built again here): the R1
driver, the crop store and the detector chain on stubs, c11 on synthetic torchvision-format state dicts, the
three models trained with the tiny stand-in on the temporary core file, then score-d2 (snapshot "complete"). The
verifier's S-CLS loader is replaced by a stand-in that loads the trained weights strictly into the stand-in model
and the backbone copy through the real x_phase1.load_scls_info (GoogLeNet built on the meta device, the synthetic
state dict loaded strictly). Every test that writes runs on a copy; no network, no download, no real model file.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

import test_x_detector_script as xd
import test_x_phase1_script as p1
import test_x_scls_script as ts
import x_cachelist
import x_phase1
import x_scls
from sarscreen import rule_v3, xnet, xphase1, xroot, xrun
from test_x_scls_script import backbones, sworlds  # noqa: F401  (module fixtures, built again for this module)

CPU = "cpu"


@pytest.fixture(scope="module")
def complete(sworlds, tmp_path_factory):  # noqa: F811
    """The trained snapshot after score-d2: every record of the S-CLS chain, the core file in the Trash."""
    base = tmp_path_factory.mktemp("x_scls_verify")
    with pytest.MonkeyPatch.context() as mp:
        w = sworlds["trained"].copy(base / "complete")
        ts.point(mp, w, sworlds["names"])
        assert ts.run(w, "score-d2") == 0
    return w


def scls_loader(calls: List[tuple]):
    def load(path, sha256, what, arch):
        assert xrun.sha256_file(path) == sha256 and xnet.guard_active() is False
        calls.append((Path(path).name, what, arch))
        if what == "backbone":  # the real strict load of the synthetic GoogLeNet state dict
            return x_phase1.load_scls_info(path, sha256, what, arch)
        data = Path(path).read_bytes()
        head = xnet.weights_header(data)
        m = ts.Tiny()
        m.load_state_dict(xnet._weights_payload(data)["state"], strict=True)
        return {"arch": head["arch"], "tag": head["tag"], "size": head["size"], "n_outputs": int(m.fc.out_features),
                "meta": head["meta"]}
    return load


def vpoint(mp: pytest.MonkeyPatch, w: p1.World, sw) -> List[tuple]:
    ts.point(mp, w, sw["names"])
    calls: List[tuple] = []
    mp.setattr(x_phase1, "LEARNING_MODEL_LOADER", xd._loader)
    mp.setattr(x_phase1, "SCLS_LOADER", scls_loader(calls))
    mp.setattr(x_phase1, "SCLS_BACKBONE_NAMES", tuple(sw["names"]))
    return calls


def _copy(src: p1.World, sw, tmp_path: Path, mp) -> tuple:
    w = src.copy(tmp_path / "w")
    return w, vpoint(mp, w, sw)


def section(w: p1.World) -> dict:
    return ts.section(w)


def events(w: p1.World, kind=None, **match) -> List[dict]:
    return ts.events(w, kind, **match)


def score_path(w: p1.World, sid: str) -> Path:
    return w.phase1 / "cache" / "xview3" / sid / "scls_half.npz"


def rewrite_scores(w: p1.World, sid: str, fn) -> None:
    """Rewrite one D2 score cache through the cache writer (same meta and provenance) and give its record the new
    SHA-256: only the content checks of the verifier can see the change."""
    path = score_path(w, sid)
    arrays, meta = xrun.read_cache_npz(path)
    prov = meta.pop("provenance")
    grid = fn(np.array(arrays["scores"]))
    path.unlink()
    out = xrun.write_cache_npz(path, {"scores": grid}, meta, provenance=prov,
                               record_name=x_cachelist.scene_cache_path(sid, "scls_half"))
    p1.edit_log(w, lambda d: d["phase1"]["scls_d2_scores"]["scenes"][sid].update(sha256=out["sha256"]))


def verification(w: p1.World) -> dict:
    return events(w, "verification")[-1]


# ------------------------------------------------------------------ the complete chain (P1-21)


def test_verify_all_passes_on_the_complete_chain_and_learning_covers_both_rounds(complete, sworlds, tmp_path,
                                                                                monkeypatch):
    w, calls = _copy(complete, sworlds, tmp_path, monkeypatch)
    sec = section(w)
    bb = sworlds["bb"]
    d2 = list(w.order[10:])
    assert p1.run(w, "verify", "--stage", "all") == 0
    ev = verification(w)
    assert ev["stage"] == "all" and ev["ok"] and ev["n_problems"] == 0 and set(ev["parts"]) == {"p1", "learning"}
    assert ev["parts"]["p1"]["ok"] and ev["parts"]["p1"]["assembly"]["ok"]
    lrn = ev["parts"]["learning"]
    assert lrn["rounds"] == ["R2a", "R2b"] and lrn["ok"]
    assert ev["n_files"] == ev["parts"]["p1"]["n_files"] + lrn["n_files"] == ev["n_files_ok"]
    assert all(lrn["records"][k] for k in ("c11", "scls_800", "scls_400", "scls_half", "scls_d2_scores", "g2"))
    sc = lrn["listed"]["scls"]
    assert sc["c11"] == {"in_force": False, "arch": "googlenet", "backbone_sha256": sec["c11"]["chosen"]["sha256"]}
    for tag, size in (("800", 800), ("400", 400), ("half", 800)):
        assert sc["models"][tag]["weights_sha256"] == sec[f"scls_{tag}"]["weights"]["sha256"]
        assert sc["models"][tag]["size"] == size and sc["models"][tag]["best_epoch"] == sec[f"scls_{tag}"]["best_epoch"]
        assert lrn["files"][f"weights/x_scls_{tag}.pt"]["model"] == {"arch": "googlenet", "tag": tag, "size": size,
                                                                      "n_outputs": 1}
        assert lrn["files"][f"weights/x_scls_{tag}_auc.json"]["ok"]
    assert lrn["files"][f"weights/{bb['g']}"]["model"] == {"arch": "googlenet", "n_outputs": 1}
    assert sc["d2_scores"]["scenes"] == sorted(d2) and sc["d2_scores"]["n_units"] > 0
    assert sc["core_store"] == {"choices": ["file"], "core_file_moved": True}
    assert all(lrn["files"][f"cache/xview3/{sid}/scls_half.npz"]["ok"] for sid in d2)
    assert sorted(c[1:] for c in calls) == [("backbone", "googlenet")] + [("weights", "googlenet")] * 3
    calls.clear()
    assert p1.run(w, "verify", "--stage", "learning") == 0
    assert verification(w)["stage"] == "learning" and verification(w)["rounds"] == ["R2a", "R2b"]
    assert len(calls) == 4 and not events(w, "stop")


@pytest.mark.parametrize("missing", ["scls_800", "scls_400", "scls_half", "scls_d2_scores", "g2", "c2x",
                                     "interrupted"])
def test_a_premature_verify_all_is_refused_without_a_record_or_a_hold(complete, sworlds, tmp_path, monkeypatch,
                                                                     missing):
    """verify --stage all (P1-21) runs after the R1, detector and S-CLS chains; verify --stage learning is refused
    while S-CLS is under way (some S-CLS records, or a crash waiting for its resume). Exit 2, no record, no hold."""
    w, calls = _copy(sworlds["crashed"] if missing == "interrupted" else complete, sworlds, tmp_path, monkeypatch)
    if missing != "interrupted":
        p1.edit_log(w, lambda d: d["phase1"].pop(missing))
    n = len(events(w))
    assert p1.run(w, "verify", "--stage", "all") == 2
    if missing != "c2x":
        assert p1.run(w, "verify", "--stage", "learning") == 2
    assert len(events(w)) == n and not events(w, "stop") and calls == []


def test_verify_learning_before_s_cls_covers_round_r2a_only(sworlds, tmp_path, monkeypatch):
    """After the detector chain and the c11 step (P1-15 comes first) but before S-CLS training, verify --stage
    learning closes P1-19 with round R2a only; --stage all is refused."""
    w, calls = _copy(sworlds["ready"], sworlds, tmp_path, monkeypatch)
    assert p1.run(w, "verify", "--stage", "learning") == 0
    ev = verification(w)
    assert ev["rounds"] == ["R2a"] and "scls" not in ev["listed"] and calls == []
    assert not any(k.startswith("weights/x_scls") for k in ev["files"])
    n = len(events(w))
    assert p1.run(w, "verify", "--stage", "all") == 2 and len(events(w)) == n


# ------------------------------------------------------------------ each hidden problem (C1, section 7, item 12)


def _non_strict(w: p1.World) -> None:
    p = w.phase1 / "weights" / "x_scls_400.pt"
    data = p.read_bytes()
    head = xnet.weights_header(data)
    state = dict(xnet._weights_payload(data)["state"], extra=torch.zeros(1))
    new = xnet.weights_bytes(state, arch=head["arch"], tag="400", size=400, meta=head["meta"])
    p.write_bytes(new)
    p1.edit_log(w, lambda d: d["phase1"]["scls_400"]["weights"].update(sha256=xrun.sha256_bytes(new)))


def _auc_epoch(w: p1.World) -> None:
    p = w.phase1 / "weights" / "x_scls_half_auc.json"
    log = json.loads(p.read_text())
    log["best_epoch"] = 3 - log["best_epoch"]
    raw = (json.dumps(log, indent=1) + "\n").encode("ascii")
    p.write_bytes(raw)
    p1.edit_log(w, lambda d: d["phase1"]["scls_half"]["auc_log"].update(sha256=xrun.sha256_bytes(raw)))


def _cell(w: p1.World, unit: bool) -> tuple:
    for sid in w.order[10:]:
        cells = np.argwhere(ts.unit_mask(w, sid) == unit)
        if len(cells):
            return sid, tuple(int(v) for v in cells[0])
    raise AssertionError("no such cell in D2")


def _set(w: p1.World, unit: bool, value: float) -> None:
    sid, (r, c) = _cell(w, unit)

    def fn(g):
        g[r, c] = value
        return g
    rewrite_scores(w, sid, fn)


def _off_unit(w: p1.World, mp: pytest.MonkeyPatch) -> None:
    """A finite score at a cell that is not a unit: every cell of the synthetic D2 scenes is a unit, so the R1
    reader of the verifier is replaced by one that reports the first cell of one D2 scene as not a unit (the
    validity cache itself and its SHA-256 are unchanged)."""
    sid, (r, c) = _cell(w, True)

    class OffUnit(xphase1.FolderReader):
        def load_npz(self, name, expect_shapes=None):
            arrays, meta = super().load_npz(name, expect_shapes)
            if name == x_cachelist.scene_cache_path(sid, "validity"):
                arrays = dict(arrays, unit_mask=np.array(arrays["unit_mask"], dtype=bool))
                arrays["unit_mask"][r, c] = False
            return arrays, meta

    mp.setattr(x_phase1, "_reader", lambda: OffUnit(cache_root=xrun.cache_root(None),
                                                     quicklook_root=xrun.quicklook_root(None)))


def _drop_events(w: p1.World, keep) -> None:
    p1.edit_log(w, lambda d: d["phase1"].update(events=[e for e in d["phase1"]["events"] if keep(e)]))


def _stale_module(d):
    d["phase1"]["scls_800"]["provenance"]["modules"]["scripts/x_scls.py"] = "0" * 64


def _weights(w: p1.World, tag: str, *, head_tag=None, meta=None) -> None:
    """Rewrite the weights of one model with another header tag or meta, the record's SHA-256 updated."""
    p = w.phase1 / "weights" / f"x_scls_{tag}.pt"
    data = p.read_bytes()
    head = xnet.weights_header(data)
    new = xnet.weights_bytes(xnet._weights_payload(data)["state"], arch=head["arch"], tag=head_tag or head["tag"],
                             size=head["size"], meta=dict(head["meta"], **(meta or {})))
    p.write_bytes(new)
    p1.edit_log(w, lambda d: d["phase1"][f"scls_{tag}"]["weights"].update(sha256=xrun.sha256_bytes(new)))


def _scores(w: p1.World, *, meta=None, prov=None, grid=None, update_record=True) -> None:
    """Rewrite one D2 score cache with other meta, provenance or values (the record's SHA-256 updated or not)."""
    sid = w.order[12]
    path = score_path(w, sid)
    arrays, m = xrun.read_cache_npz(path)
    pv = m.pop("provenance")
    path.unlink()
    out = xrun.write_cache_npz(path, {"scores": grid(np.array(arrays["scores"])) if grid else arrays["scores"]},
                               dict(m, **(meta or {})), provenance=dict(pv, **(prov or {})),
                               record_name=x_cachelist.scene_cache_path(sid, "scls_half"))
    if update_record:
        p1.edit_log(w, lambda d: d["phase1"]["scls_d2_scores"]["scenes"][sid].update(sha256=out["sha256"]))


def _first_input(d: dict, key: str) -> None:
    d["phase1"][key]["inputs"][sorted(d["phase1"][key]["inputs"])[0]] = "0" * 64


def _n_units(d: dict) -> None:
    d["phase1"]["scls_d2_scores"]["scenes"][sorted(d["phase1"]["scls_d2_scores"]["scenes"])[0]]["n_units"] -= 1


def _auc(d: dict) -> None:
    rec = d["phase1"]["scls_800"]
    i = next(k for k in range(len(rec["aucs"])) if k != rec["best_epoch"] - 1)
    rec["aucs"][i] = rec["aucs"][i] / 2


def _auc_log_edit(w: p1.World) -> None:
    p = w.phase1 / "weights" / "x_scls_800_auc.json"
    log = json.loads(p.read_text())
    log["note"] = "edited"
    p.write_text(json.dumps(log, indent=1) + "\n")


def _checkpoint_left(w: p1.World) -> None:
    d = w.phase1 / "cache" / "xview3_scls_tmp"
    d.mkdir(parents=True, exist_ok=True)
    (d / xphase1.SCLS_CHECKPOINTS[0]).write_bytes(b"left behind")


def _broken_backbone(w: p1.World, mp: pytest.MonkeyPatch) -> None:
    real = x_phase1.SCLS_LOADER

    def load(path, sha256, what, arch):
        if what == "backbone":
            raise RuntimeError("Error(s) in loading state_dict")
        return real(path, sha256, what, arch)
    mp.setattr(x_phase1, "SCLS_LOADER", load)


def _other_cores(d: dict) -> None:
    d["phase1"]["scls_400"]["core_store"]["cores_sha256"] = "0" * 64


def _edit(fn):
    """A log edit as a hidden-problem step."""
    return lambda w, mp: p1.edit_log(w, fn)


# each entry: (step(w, monkeypatch), a text the verification record must name); the fixer round 1 cases of the
# mutation review (survivors M41c, M41d, X10 to X23) and of the completeness review (F8, the cores) follow the
# stage C cases
HIDDEN = {
    "weights_sha": (lambda w, mp: (w.phase1 / "weights" / "x_scls_800.pt").open("ab").write(b"\0"),
                    "weights/x_scls_800.pt: SHA-256 differs from phase1.scls_800"),
    "non_strict": (lambda w, mp: _non_strict(w),
                   "weights/x_scls_400.pt: does not load strictly into its architecture (RuntimeError)"),
    "auc_log_missing": (lambda w, mp: (w.phase1 / "weights" / "x_scls_half_auc.json").unlink(),
                        "weights/x_scls_half_auc.json: missing"),
    "auc_chosen_epoch": (lambda w, mp: _auc_epoch(w),
                         "x_scls_half_auc.json: the chosen epoch is not the earliest maximum AUC"),
    "grid_shape": (lambda w, mp: rewrite_scores(w, w.order[12], lambda g: np.vstack([g, np.full((1, g.shape[1]),
                                                                                              np.nan)])),
                   "not the cell grid"),
    "finite_off_unit": (_off_unit, "a cell that is not a unit has a value other than NaN"),
    "nan_at_unit": (lambda w, mp: _set(w, True, np.nan), "a unit has no finite score"),
    "missing_d2_scene": (lambda w, mp: score_path(w, w.order[15]).unlink(), "scls_half.npz: missing"),
    "d1_scene_scored": (lambda w, mp: shutil.copyfile(score_path(w, w.order[10]), score_path(w, w.order[3])),
                        "a scene outside D2 holds S-CLS scores (D1"),
    "d2_record_scenes": (_edit(lambda d: d["phase1"]["scls_d2_scores"].update(
        d2=d["phase1"]["scls_d2_scores"]["d2"][1:])), "does not hold exactly the D2 scenes"),
    "core_file_left": (lambda w, mp: (w.phase1 / "cache" / "xview3_scls_tmp").mkdir(parents=True, exist_ok=True) or (
        w.phase1 / "cache" / "xview3_scls_tmp" / xnet.CORE_FILE_NAME).write_bytes(b"left behind"),
        "cache/xview3_scls_tmp/x_scls_cores.u8 is still in cache/"),
    "no_core_cleanup": (lambda w, mp: _drop_events(w, lambda e: not (e.get("kind") == "scls_cleanup"
                                                                     and e.get("what") == "core_file")),
                        "the temporary core file was not moved to the Trash"),
    "no_store_record": (lambda w, mp: _drop_events(w, lambda e: e.get("kind") != "scls_core_store"),
                        "no scls_core_store record"),
    "c11_missing": (_edit(lambda d: d["phase1"].pop("c11")), "phase1.c11: missing"),
    "backbone_changed": (lambda w, mp: (w.phase1 / "weights" / w.bb_name).open("ab").write(b"\0"),
                         "SHA-256 differs from the c11 record"),
    "split_changed": (_edit(lambda d: d["phase1"]["scls_400"]["split"].update(sha256="0" * 64)),
                      "cross: the 800 and 400 px models were trained on different splits"),
    "stale_module": (_edit(_stale_module),
                     "phase1.scls_800: producing modules changed since without a logged reason (A7)"),
    "score_sha": (lambda w, mp: _scores(w, grid=lambda g: g + 1.0, update_record=False),
                  "scls_half.npz: SHA-256 differs from phase1.scls_d2_scores"),
    "auc_sha": (lambda w, mp: _auc_log_edit(w), "x_scls_800_auc.json: SHA-256 differs from phase1.scls_800"),
    "split_role": (_edit(lambda d: d["phase1"]["scls_half"]["split"].update(role="full")),
                   "phase1.scls_half: the split is not the D1-only half split"),
    "c11_rule": (_edit(lambda d: d["phase1"]["c11"].update(in_force=True)), "does not follow C11"),
    "meta_epoch": (lambda w, mp: _weights(w, "400", meta={"best_epoch": 99}),
                   "x_scls_400.pt: its meta names another epoch, split, units or backbone"),
    "meta_role": (lambda w, mp: _weights(w, "400", meta={"split_role": "half"}),
                  "x_scls_400.pt: its meta names another split role or other split scenes"),
    "loaded_tag": (lambda w, mp: _weights(w, "400", head_tag="800"), "x_scls_400.pt: loads as"),
    "score_meta": (lambda w, mp: _scores(w, meta={"size": 400}),
                   "its meta names another scene, kind, model, size, weights or units"),
    "score_prov": (lambda w, mp: _scores(w, prov={"gate_report_sha256": "f" * 64}),
                   "provenance differs from phase1.scls_d2_scores"),
    "model_inputs": (_edit(lambda d: _first_input(d, "scls_800")),
                     "phase1.scls_800: computed from R1 caches that changed since"),
    "score_inputs": (_edit(lambda d: _first_input(d, "scls_d2_scores")),
                     "phase1.scls_d2_scores: computed from R1 caches that changed since"),
    "n_units": (_edit(_n_units), "phase1.scls_d2_scores names another shape or unit count"),
    "checkpoint_left": (lambda w, mp: _checkpoint_left(w), "x_scls_800_last.pt is still in cache/"),
    "auc_list": (_edit(_auc), "x_scls_800_auc.json: its AUCs differ from the record's"),
    "auc_epochs": (_edit(lambda d: d["phase1"]["scls_800"].update(
        epochs_completed=d["phase1"]["scls_800"]["epochs_completed"] - 1)),
        "x_scls_800_auc.json: does not hold one AUC for every epoch"),
    "backbone_load": (_broken_backbone, "does not load strictly into its architecture (RuntimeError)"),
    "other_cores": (_edit(_other_cores), "cross: the S-CLS records and store records name different cores"),
}


@pytest.mark.parametrize("what", sorted(HIDDEN))
def test_verify_learning_finds_each_hidden_s_cls_problem(complete, sworlds, tmp_path, monkeypatch, what):
    """Every check of round R2b sees its problem (most with consistent SHA-256 values in the records, so only the
    content, load, grid, cross-reference, store or module check can find it): exit 4, the verification record
    names the problem, the stop verification_failed is an open hold."""
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    w.bb_name = sworlds["bb"]["g"]
    edit, want = HIDDEN[what]
    edit(w, monkeypatch)
    assert p1.run(w, "verify", "--stage", "learning") == 4
    ev = verification(w)
    assert not ev["ok"] and ev["n_problems"] >= 1 and ev["rounds"] == ["R2a", "R2b"]
    assert any(want in p for p in ev["problems"]), ev["problems"]
    assert events(w, "stop")[-1]["reason"] == "verification_failed"
    assert p1.run(w, "verify", "--stage", "learning") == 2  # the stop is an open hold


# ------------------------------------------------------------------ A7: stale-reason over the S-CLS kinds


def _fake_hash(monkeypatch, target: str) -> str:
    fake = "1" * 64
    real = xrun.module_hashes

    def mh(files, project=None):
        return {f: (fake if f == target else h) for f, h in real(files, project=project).items()}

    monkeypatch.setattr(xrun, "module_hashes", mh)
    return fake


def test_stale_reason_covers_the_s_cls_kinds_and_the_verifier_accepts_them(complete, sworlds, tmp_path, monkeypatch):
    """A7 for round R2b: a changed producing module of the S-CLS caches stops the verifier until x_phase1.py
    stale-reason logs its reason; without --kinds the reason covers the S-CLS kinds whose records exist."""
    target = "scripts/x_scls.py"
    w2, _ = _copy(complete, sworlds, tmp_path / "b", monkeypatch)
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    old = section(w)["scls_800"]["provenance"]["modules"][target]
    fake = _fake_hash(monkeypatch, target)
    assert p1.run(w, "verify", "--stage", "learning") == 4
    probs = verification(w)["problems"]
    assert any("phase1.scls_half: producing modules changed" in p for p in probs)
    assert any("phase1.scls_d2_scores: producing modules changed" in p for p in probs)
    vpoint(monkeypatch, w2, sworlds)
    sr = ["stale-reason", "--module", target, "--reason", "a comment only (synthetic)", "--fix", "DEVIATIONS entry 99"]
    assert p1.run(w2, *sr) == 0
    logged = xrun.stale_reasons_of(section(w2))[target][-1]
    assert (logged["old_sha256"], logged["new_sha256"]) == (old, fake)
    assert logged["kinds"] == ["scls_weights", "scls_half"]  # no core file in place: no store record to cover
    assert p1.run(w2, "verify", "--stage", "learning") == 0
    assert p1.run(w2, *sr) == 2  # nothing stale any more
    for kinds in (["scls_core_store"], ["crop_store"]):
        assert p1.run(w2, "stale-reason", "--module", target, "--kinds", *kinds, "--reason", "x", "--fix", "y") == 2


def test_a_logged_reason_for_the_store_lets_score_d2_reopen_the_core_file(sworlds, tmp_path, monkeypatch):
    """Stage B's open point: with the core file in place, a changed producing module refuses score-d2 (A7 of the
    half weights and of the core file's store record) until stale-reason logs a reason; without --kinds the reason
    then covers scls_core_store too, so the reopen of the core file accepts it and score-d2 runs."""
    target = "src/sarscreen/xnet.py"
    w, _ = _copy(sworlds["trained"], sworlds, tmp_path, monkeypatch)
    _fake_hash(monkeypatch, target)
    n = len(events(w))
    assert ts.run(w, "score-d2") == 2 and len(events(w)) == n
    assert p1.run(w, "stale-reason", "--module", target, "--reason", "a comment only (synthetic)", "--fix", "x") == 0
    kinds = xrun.stale_reasons_of(section(w))[target][-1]["kinds"]
    assert kinds == ["detector_weights", "g2_detections", "scls_core_store", "scls_weights"]
    assert ts.run(w, "score-d2") == 0 and "scls_d2_scores" in section(w)


def test_a_reason_that_does_not_cover_the_store_kind_does_not_reopen_the_core_file(sworlds, tmp_path, monkeypatch,
                                                                                    capsys):
    """A7 of the core file's store record on reopen (mutation review F08, fixer round 1): a logged reason that
    covers the weights but not scls_core_store leaves score-d2 refused (exit 2, no score and no record)."""
    target = "src/sarscreen/xnet.py"
    w, _ = _copy(sworlds["trained"], sworlds, tmp_path, monkeypatch)
    _fake_hash(monkeypatch, target)
    assert p1.run(w, "stale-reason", "--module", target, "--kinds", "detector_weights", "g2_detections",
                  "scls_weights", "--reason", "a comment only (synthetic)", "--fix", "x") == 0
    capsys.readouterr()
    assert ts.run(w, "score-d2") == 2 and "scls_d2_scores" not in section(w)
    out = capsys.readouterr()
    assert "x_scls_cores.u8: producing modules changed since without a logged reason" in out.out + out.err
    assert ts.core_file(w).is_file() and not list((w.phase1 / "cache" / "xview3").glob("*/scls_half.npz"))


# ------------------------------------------------------------------ code round R2c (F1 B16 and B12, F3 rebuild)


@pytest.mark.parametrize("state", ["no_report", "report", "stale_report", "reason_c10"])
def test_verify_accepts_a_failed_g2_only_with_a_valid_report(complete, sworlds, tmp_path, monkeypatch, state):
    """F1 (R2c): with a failed G2, verify --stage learning and all accept the chain only with a g2_failed record
    that refers to the latest G2 record and whose reason follows the C10 records; S-CLS records with a failed G2
    and no valid report are reported (B16)."""
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    p1.edit_log(w, ts._fail_g2)
    if state != "no_report":
        assert ts._report(w) == 0
    if state == "stale_report":
        p1.edit_log(w, ts._stale_report)
    elif state == "reason_c10":
        p1.edit_log(w, lambda d: d["phase1"]["g2_failed"].update(reason="failed_after_c10"))
    if state == "report":
        assert p1.run(w, "verify", "--stage", "all") == 0
        lrn = verification(w)["parts"]["learning"]
        assert lrn["records"]["g2_failed"] is True and lrn["listed"]["g2_failed"] == "no_fix_found"
        assert p1.run(w, "verify", "--stage", "learning") == 0
        return
    assert p1.run(w, "verify", "--stage", "learning") == 4
    probs = verification(w)["problems"]
    want = {"no_report": "phase1.g2_failed: missing",
            "stale_report": "phase1.g2_failed: refers to another G2 record than the latest",
            "reason_c10": "phase1.g2_failed: reason failed_after_c10 without the complete C10 chain"}[state]
    assert any(want in p for p in probs), probs
    assert any("cross: S-CLS records exist while G2 fails without a valid g2_failed record (B16)" in p
               for p in probs), probs
    assert events(w, "stop")[-1]["reason"] == "verification_failed"


def _c11_present_in_force(d: dict) -> None:
    c = d["phase1"]["c11"]
    c.update(in_force=True, arch="resnet50", googlenet_failure={"reason": "googlenet_absent"})


def _c11_in_force_other_reason(d: dict) -> None:
    """C11 in force with the GoogLeNet file absent but another failure reason than googlenet_absent (fixer round
    1 of R2c: the in-force branch checks the reason too, not only the file facts)."""
    c = d["phase1"]["c11"]
    c.update(in_force=True, arch="resnet50", googlenet_failure={"reason": "load_failed"})
    c["files"][next(k for k in c["files"] if k.startswith("googlenet-"))].update(present=False)


C11_SCOPE = {
    "failure_reason": (lambda d: d["phase1"]["c11"].update(googlenet_failure={"reason": "load_failed"}),
                       "the c11 record does not follow the C11 scope"),
    "in_force_with_googlenet": (_c11_present_in_force, "the c11 record does not follow the C11 scope"),
    "in_force_other_reason": (_c11_in_force_other_reason, "the c11 record does not follow the C11 scope"),
}


@pytest.mark.parametrize("what", sorted(C11_SCOPE))
def test_verify_checks_the_c11_scope(complete, sworlds, tmp_path, monkeypatch, what):
    """F2 (R2c): C11 is in force exactly when the GoogLeNet file was absent (googlenet_failure reason
    googlenet_absent and the GoogLeNet file not present); not in force means GoogLeNet present, prefix-matching,
    and no failure."""
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    edit, want = C11_SCOPE[what]
    p1.edit_log(w, edit)
    assert p1.run(w, "verify", "--stage", "learning") == 4
    assert any(want in p for p in verification(w)["problems"]), verification(w)["problems"]


def test_a_core_file_rebuilt_after_a_stop_and_the_release_passes_every_cores_check(sworlds, tmp_path, monkeypatch):
    """F3 (R2c): a stop of train moves the core file to the Trash; after the author's release the next train
    rebuilds it from the decoded scenes with the recorded cores SHA-256, the later runs reopen it after the
    scls_core_file_changed check, score-d2 moves it to the Trash again, and verify --stage all (the cores
    cross-check and the B6 store check) passes."""
    w, _ = _copy(sworlds["ready"], sworlds, tmp_path, monkeypatch)
    bb = sworlds["bb"]
    assert ts.run(w, "train", "--size", "800", "--train-peak-gib", "28") == 0
    first = events(w, "scls_core_store")[0]
    (w.phase1 / "weights" / bb["g"]).write_bytes(b"changed")
    assert ts.run(w, "train", "--size", "400", "--train-peak-gib", "28") == 4
    assert not ts.core_file(w).exists() and len(events(w, "scls_cleanup", what="core_file", cause="stop")) == 1
    (w.phase1 / "weights" / bb["g"]).write_bytes(bb["gdata"])
    idx = len(section(w)["events"]) - 1
    assert p1.run(w, "release", "--stop-index", str(idx), "--reason", "backbone copy restored (synthetic)",
                  "--fix", "DEVIATIONS entry 99") == 0
    for argv in (["--size", "400"], ["--half"]):
        assert ts.run(w, "train", *argv, "--train-peak-gib", "28") == 0, argv
    st = events(w, "scls_core_store")
    assert [(e["tag"], e["reopened"]) for e in st] == [("800", False), ("400", False), ("half", True)]
    assert {e["cores_sha256"] for e in st} == {first["cores_sha256"]}
    assert ts.run(w, "score-d2") == 0 and not ts.core_file(w).exists()
    assert p1.run(w, "verify", "--stage", "all") == 0
    lrn = verification(w)["parts"]["learning"]
    assert lrn["ok"] and lrn["listed"]["scls"]["core_store"] == {"choices": ["file"], "core_file_moved": True}


# ------------------------------------------------------------------ the library parts and the names


def test_load_scls_info_loads_strictly_into_the_real_architectures(tmp_path):
    """The default loader of the verifier on real torchvision models (weights=None, CPU): trained weights load
    strictly into the architecture they name with the one-logit head; an extra key, another architecture or another
    SHA-256 fails; the backbone copy (aux keys included) loads strictly into GoogLeNet."""
    import torchvision
    state = xnet.new_scls_model("googlenet").state_dict()

    def write(name, data):
        p = tmp_path / name
        p.write_bytes(data)
        return p, xrun.sha256_bytes(data)

    p, sha = write("x_scls_half.pt", xnet.weights_bytes(state, arch="googlenet", tag="half", size=800,
                                                         meta={"best_epoch": 1}))
    assert x_phase1.load_scls_info(p, sha, "weights", "googlenet") == {
        "arch": "googlenet", "tag": "half", "size": 800, "n_outputs": 1, "meta": {"best_epoch": 1}}
    with pytest.raises(xnet.WeightsMismatch):
        x_phase1.load_scls_info(p, "0" * 64, "weights", "googlenet")
    for bad_state, arch in ((dict(state, extra=torch.zeros(1)), "googlenet"), (state, "resnet50")):
        pb, shb = write(f"bad_{arch}.pt", xnet.weights_bytes(bad_state, arch=arch, tag="800", size=800, meta={}))
        with pytest.raises(RuntimeError):
            x_phase1.load_scls_info(pb, shb, "weights", arch)
    g = torchvision.models.googlenet(weights=None, aux_logits=True, transform_input=False, init_weights=False)
    pg, shg = write("googlenet-00000000.pth", ts._state_bytes(g.state_dict()))
    assert x_phase1.load_scls_info(pg, shg, "backbone", "googlenet") == {"arch": "googlenet", "n_outputs": 1}
    with pytest.raises(ValueError):
        x_phase1.load_scls_info(pg, shg, "other", "googlenet")


def test_core_file_event_follows_the_store_and_cleanup_records():
    def store(choice, reopened=False, n=0):
        return {"kind": "scls_core_store", "choice": choice, "reopened": reopened, "n": n}

    clean = {"kind": "scls_cleanup", "what": "core_file"}
    assert xphase1.core_file_event([]) is None and xphase1.core_file_event([store("memory")]) is None
    assert xphase1.core_file_event([store("file", n=1), store("file", True, 2)]) == store("file", n=1)
    assert xphase1.core_file_event([store("file"), clean]) is None
    assert xphase1.core_file_event([store("file"), clean, store("file", n=3)]) == store("file", n=3)
    assert xphase1.core_file_event([store("file"), {"kind": "scls_cleanup", "what": "partial_core_file"}]) is None
    assert xphase1.core_file_event([store("file"), {"kind": "scls_cleanup", "what": "checkpoint"}]) == store("file")


def test_the_verifier_names_equal_the_driver_the_library_and_the_frozen_list(tmp_path):
    assert (xphase1.SCLS_STORE_KIND, xphase1.SCLS_CLEANUP_KIND, xphase1.SCLS_WEIGHTS_KIND, xphase1.SCLS_SCORES_KIND,
            xphase1.SCLS_SCORES_ARRAY) == (x_scls.STORE_KIND, x_scls.CLEANUP_KIND, x_scls.WEIGHTS_KIND,
                                           x_scls.SCORE_KIND, x_scls.SCORE_ARRAY)
    assert xphase1.SCLS_AUC_FORMAT == xnet.AUC_LOG_FORMAT and xphase1.SCLS_CORE_FILE == xnet.CORE_FILE_NAME
    assert xphase1.SCLS_C11_REASON == xnet.C11_REASON == "googlenet_absent"  # R2c F2
    assert xphase1.SCLS_CHECKPOINTS == tuple(xnet.checkpoint_name(t) for t in xnet.SCLS_TAGS)
    assert dict(xphase1.SCLS_TAG_SIZES) == {t: xnet.scls_spec(t).size for t in xnet.SCLS_TAGS}
    d = [f"S{i:02d}" for i in range(20)]
    r2b = [e for e in x_cachelist.required_caches(d, d[10:], stage="all") if e.round == "R2b"]
    assert {e.kind for e in r2b} == set(xphase1.R2B_KINDS) and xphase1.LEARNING_ROUNDS == ("R2a", "R2b")
    assert [e.scene for e in r2b if e.kind == "scls_half"] == d[10:]
    assert x_phase1.SCLS_BACKBONE_NAMES == (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT)
    assert x_phase1.SCLS_CHAIN_KEYS == ("scls_800", "scls_400", "scls_half", "scls_d2_scores")
    for kind in ("scls_core_store", "scls_weights", "scls_half"):
        assert xrun.LEARNING_PRODUCERS[kind] == xrun.SCLS_PRODUCERS and kind in xrun.LEARNING_KINDS
    reader = xphase1.LearningReader(crop_root=tmp_path / "c", weights_root=tmp_path / "w", detector_root=tmp_path / "d")
    with pytest.raises(ValueError):
        xphase1.verify_learning(r2b, reader, d_order=d, records={}, load_model=None, n_classes=1, crop_px=800,
                                current_modules={})
    with pytest.raises(ValueError):  # the D2 caches need the cache root
        reader.path(r2b[-1].path)
    assert reader.scenes_with("scls_half.npz") == []


def test_the_conftest_rail_refuses_the_default_s_cls_loader_of_the_verifier():
    with pytest.raises(AssertionError, match="stand-in"):
        x_phase1.SCLS_LOADER()


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_x_scls_verify.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))


# ------------------------------------------------------------------ code round R3: S1 (13), the exit tools, discard-core
# (world tests: heavy, deferred while the learning runs, author decision 13 of 10 Dec 2026)


def _d(w: p1.World) -> List[str]:
    return list(section(w)["d_sets"]["D"])


def test_s1_13_verify_all_writes_the_cache_hashes_block_the_cache_check_accepts(complete, sworlds, tmp_path,
                                                                                monkeypatch):
    """S1 (13) writer (DEC11 decision 11): a passing verify --stage all carries the cache_hashes block of every
    listed cache (hashed before the p1 and learning reads); x_cachelist.verification_problems re-derives it."""
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    assert p1.run(w, "verify", "--stage", "all") == 0
    block = verification(w)["cache_hashes"]
    names = tuple(sworlds["names"])
    assert block["list_id"] == x_cachelist.LIST_ID and block["args"]["backbone"] == names[0]
    assert block["args"]["d_order"] == _d(w) and block["args"]["d2"] == _d(w)[10:]
    assert block["folders"]["cache/xview3_crops"]["n_files"] > 0 and "phase1.c2x" in block["records"]
    assert x_cachelist.verification_problems(section(w), w.phase1, _d(w), backbone_names=names) == []


def test_s1_13_a_listed_cache_that_changes_during_the_verification_fails_it(complete, sworlds, tmp_path, monkeypatch):
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    real = x_phase1._learning_result
    sid = _d(w)[0]

    def touch_then_read(ctx, *a, **k):
        import os as _os

        p = w.phase1 / "cache" / "xview3" / sid / "groups.npz"
        st = p.stat()
        _os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # a write during the reads (same bytes)
        return real(ctx, *a, **k)

    monkeypatch.setattr(x_phase1, "_learning_result", touch_then_read)
    assert p1.run(w, "verify", "--stage", "all") == 4
    ev = verification(w)
    assert not ev["ok"] and "cache_hashes" not in ev
    assert any("a listed cache changed during the verification" in p for p in ev["problems"])
    assert events(w, "stop")[-1]["reason"] == "verification_failed"


def _seal(w: p1.World, monkeypatch) -> dict:
    from sarscreen import xexit  # noqa: F401  (the driver's checklist module)

    assert p1.run(w, "verify", "--stage", "all") == 0
    assert p1.run(w, "read-only") == 0
    return events(w, "read_only")[-1]


def _writable(p: Path) -> bool:
    return bool(p.lstat().st_mode & 0o222)


def _unseal(w: p1.World) -> None:
    """Give the sealed caches their write bits back so the temporary tree can be removed."""
    import os as _os

    for top in (w.phase1 / "cache", w.phase1 / "weights"):
        for dirpath, dirs, files in _os.walk(top):
            _os.chmod(dirpath, 0o755)
            for f in files:
                if not _os.path.islink(_os.path.join(dirpath, f)):
                    _os.chmod(_os.path.join(dirpath, f), 0o644)


def test_r3_read_only_seals_the_phase1_caches_and_the_cache_writers_refuse(complete, sworlds, tmp_path, monkeypatch):
    """EXIT-1 (DEC11 decision 4): the listed cache files, the 20 scene folders under cache/xview3, the quicklook
    folder and the crop tree lose their write bits; cache/xview3 itself, the detector cache, weights/ and the log
    stay writable. Afterwards every subcommand that writes a cache refuses through _require_check (exit 2)."""
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    try:
        ro = _seal(w, monkeypatch)
        assert ro["verification"]["index"] == len(section(w)["events"]) - 2 and ro["files"] and ro["folders"]
        assert ro["gate_report_sha256"] == verification(w)["gate_report_sha256"]
        for sid in _d(w):
            assert not _writable(w.phase1 / "cache" / "xview3" / sid)
            assert not _writable(w.phase1 / "cache" / "xview3" / sid / "groups.npz")
        assert not _writable(w.phase1 / "cache" / "xview3_quicklooks")
        assert not _writable(w.phase1 / "cache" / "xview3_crops")
        for keep in (w.phase1 / "cache" / "xview3", w.phase1 / "weights", w.log):
            assert _writable(keep), keep
        before = w.log.read_bytes()
        assert p1.run(w, "g1", "--rerun-reason", "r", "--rerun-fix", "f") == 2
        assert ts.run(w, "score-d2") == 2
        assert w.log.read_bytes() == before
        assert p1.run(w, "read-only") == 0  # a second seal: everything already read-only
        assert events(w, "read_only")[-1]["already_read_only"] > 0
    finally:
        _unseal(w)


def test_r3_exit_report_then_remove_d_on_the_complete_world(complete, sworlds, tmp_path, monkeypatch):
    """EXIT-2 and EXIT-3 (DEC11 decisions 3, 5, 6): exit-report writes one report file and one exit_report record
    (items 19 to 21 pending before the removal); remove-d refuses without an approval bound to that report, then
    moves the 20 D folders into the Trash of the test (xrun.DEFAULT_TRASH of the world) with a record each and the
    write-once remove_d record."""
    from sarscreen import xexit

    w = complete.copy(tmp_path / "w", share_scenes=False)
    vpoint(monkeypatch, w, sworlds)
    monkeypatch.setattr(x_phase1, "EXIT_GATE_FACTS", lambda ctx: {"real": True, "tests": 1, "junit_sha256": "e" * 64})
    try:
        _seal(w, monkeypatch)
        assert p1.run(w, "remove-d", "--approved", xexit.utc_now()) == 2  # no exit report yet
        assert p1.run(w, "exit-report", "--confirmed", "2=" + xexit.utc_now()) == 0
        er = events(w, "exit_report")[-1]
        assert er["confirmations"] == {"2": er["confirmations"]["2"]} and er["report_file"].startswith(
            "x_phase1_exit_report_")
        report = w.log.parent / er["report_file"]
        assert xrun.sha256_file(report) == er["report_sha256"]
        assert [i["status"] for i in er["items"][18:]] == ["pending"] * 3
        assert er["chain"]["read_only"]["index"] == len(section(w)["events"]) - 2
        assert p1.run(w, "remove-d") == 2  # no --approved
        assert p1.run(w, "remove-d", "--approved", "2026-01-01T00:00:00Z") == 2  # before the report
        # the author's review of the report is outside this test: the items of the synthetic world are set met
        p1.edit_log(w, lambda d: [i.update(status="met") for i in d["phase1"]["events"][-1]["items"][:18]])
        assert p1.run(w, "remove-d", "--approved", xexit.utc_now()) == 0
        rd = section(w)["remove_d"]
        assert rd["n_moved"] == 20 and [m["scene"] for m in rd["moves"]] == _d(w)
        assert rd["exit_report"]["report_sha256"] == er["report_sha256"]
        assert len(events(w, "remove_d_move")) == 20
        assert not any((w.root / "validation" / s).exists() for s in _d(w))
        assert len([n for n in (w.phase1 / "Trash").iterdir() if n.name.startswith("x_phase1_removed_d_")]) == 20
        assert p1.run(w, "remove-d", "--approved", xexit.utc_now()) == 2  # written once
    finally:
        _unseal(w)


def _failed_core_move(sworlds, tmp_path, monkeypatch) -> p1.World:
    w = sworlds["trained"].copy(tmp_path / "w")
    vpoint(monkeypatch, w, sworlds)

    def broken(store, *, trash=None):
        store.close()
        raise OSError(13, "the Trash refused the move (synthetic)")

    with monkeypatch.context() as m:  # only this patch is undone (the rails of conftest stay in place)
        m.setattr(xnet, "discard_core_file", broken)
        assert ts.run(w, "score-d2") == 3
    assert ts.core_file(w).exists() and xphase1.core_file_event(section(w)["events"]) is not None
    return w


def test_r3_discard_core_moves_the_core_file_a_failed_score_d2_move_left(sworlds, tmp_path, monkeypatch):
    """R2c item 12 (DEC11 decision 2): after a failed move at the end of score-d2, discard-core checks the core
    file against its store record, moves it to the Trash with an scls_cleanup record, and verify --stage all
    passes the B6 store check."""
    w = _failed_core_move(sworlds, tmp_path, monkeypatch)
    assert p1.run(w, "discard-core", "--reason", "the move after score-d2 failed (synthetic)") == 0
    ev = events(w, "scls_cleanup", step="discard-core")[-1]
    assert (ev["what"], ev["cause"], ev["tag"]) == ("core_file", "score_d2_move_failed", "half")
    assert not ts.core_file(w).exists() and xphase1.core_file_event(section(w)["events"]) is None
    assert p1.run(w, "verify", "--stage", "all") == 0


def test_r3_discard_core_refusals(complete, sworlds, tmp_path, monkeypatch):
    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    wlog = w.log  # read now: the log path follows the world the roots point to
    before = wlog.read_bytes()
    assert p1.run(w, "discard-core", "--reason", "r") == 2  # the core file was moved by score-d2 already
    t = sworlds["trained"].copy(tmp_path / "t")
    vpoint(monkeypatch, t, sworlds)
    assert p1.run(t, "discard-core", "--reason", "r") == 2  # no D2 score record yet
    w2 = _failed_core_move(sworlds, tmp_path / "f", monkeypatch)
    assert p1.run(w2, "discard-core") == 2  # no --reason
    assert wlog.read_bytes() == before and ts.core_file(w2).exists()


def test_r3_discard_core_stops_on_a_changed_core_file(sworlds, tmp_path, monkeypatch):
    w = _failed_core_move(sworlds, tmp_path, monkeypatch)
    p = ts.core_file(w)
    data = bytearray(p.read_bytes())
    data[0] ^= 1
    p.write_bytes(bytes(data))
    assert p1.run(w, "discard-core", "--reason", "r") == 4
    assert events(w, "stop")[-1]["reason"] == "scls_core_file_changed" and p.exists()


# ------------------------------------------------------------------ review fixes of R3 (world tests, deferred)


SEALED = "the caches are read-only since phase1 event"


def test_r3_the_producer_drivers_refuse_after_the_seal(complete, sworlds, tmp_path, monkeypatch, capsys):
    """DEC11 decision 2 (A7 through _require_check, no producer byte changed): after the seal the producer drivers
    refuse through the shared check, exit 2 and no record: x_detector.py g2 and x_scls.py score-d2 (their common
    checks come first) and x_crops.py --supersede (its write-once rule comes first, so the check is reached only
    with a new gate report: one byte added to the synthetic gate report, then restored)."""
    import x_crops

    w, _ = _copy(complete, sworlds, tmp_path, monkeypatch)
    try:
        _seal(w, monkeypatch)
        capsys.readouterr()
        before = w.log.read_bytes()
        assert xd.run(w, "g2") == 2
        assert ts.run(w, "score-d2") == 2
        report = w.proj / x_phase1.GATE_REPORT_REL
        old = report.read_bytes()
        report.write_bytes(old + b"\n")
        try:
            assert x_crops.main(["--supersede", "--reason", "r", "--fix", "f"], project=w.proj) == 2
        finally:
            report.write_bytes(old)
        out = capsys.readouterr()
        assert (out.out + out.err).count(SEALED) == 3, out.err
        assert w.log.read_bytes() == before
    finally:
        _unseal(w)


def test_r3_after_remove_d_pass_a_refuses_and_check_verify_and_exit_report_still_run(complete, sworlds, tmp_path,
                                                                                      monkeypatch, capsys):
    """EXIT-2 and EXIT-3 design tests, integration form: runs once code round R3's phase-2 check of
    scripts/x_download.py (_phase_two_problems(..., project=...)) is in the tree. After remove-d, pass-a and pass-b
    refuse (the read-only check, exit 2, no record) while check, verify --stage p1 and exit-report run. exit-report
    then reads item 19 from the remove_d record, item 20 from the D folders, the free disk of the cache root (78.0
    GiB met, 77.9 GiB not) and the phase-2 start check, and item 21 from the public item 9 records; --confirmed 20
    earlier than the removal is refused (no file, no record)."""
    import x_holds
    from sarscreen import xexit

    w = complete.copy(tmp_path / "w", share_scenes=False)
    vpoint(monkeypatch, w, sworlds)
    monkeypatch.setattr(x_phase1, "EXIT_GATE_FACTS", lambda ctx: {"real": True, "tests": 1, "junit_sha256": "e" * 64})
    try:
        _seal(w, monkeypatch)
        assert p1.run(w, "exit-report", "--confirmed", "2=" + xexit.utc_now()) == 0
        # the author's review of the report is outside this test: the items of the synthetic world are set met
        p1.edit_log(w, lambda d: [i.update(status="met") for i in d["phase1"]["events"][-1]["items"][:18]])
        assert p1.run(w, "remove-d", "--approved", xexit.utc_now()) == 0
        assert not any((w.root / "validation" / s).exists() for s in _d(w))
        capsys.readouterr()
        before = w.log.read_bytes()
        assert p1.run(w, *p1.pass_a_argv(w)) == 2
        assert p1.run(w, "pass-b", "--shoreline", str(w.shoreline)) == 2
        out = capsys.readouterr()
        assert (out.out + out.err).count(SEALED) == 2, out.err
        assert w.log.read_bytes() == before
        assert p1.run(w, "check") == 0
        assert p1.run(w, "verify", "--stage", "p1") == 0
        n = len(section(w)["events"])
        folder = w.log.parent
        n_reports = len(list(folder.glob("x_phase1_exit_report_*.md")))
        assert p1.run(w, "exit-report", "--confirmed", "20=2026-01-01T00:00:00Z") == 2
        assert len(section(w)["events"]) == n and len(list(folder.glob("x_phase1_exit_report_*.md"))) == n_reports
        pub = x_holds.default_log(x_holds.PUBLIC)
        data = x_holds.read_g0x_log(pub)
        files = data.setdefault("g0x", {}).setdefault("files", {})
        for key in ("label/public", "shoreline/public"):
            files.setdefault(key, []).append({"item": 9, "passed": True})
        pub.parent.mkdir(parents=True, exist_ok=True)
        pub.write_text(json.dumps(data), encoding="utf-8")
        now = xexit.utc_now()
        for gib, want in ((77.9, "not_met"), (78.0, "met")):
            monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p, g=gib: int(g * xexit.GiB))
            conf = ["--confirmed", "20=" + now, "--confirmed", "21=" + now] if want == "not_met" else []
            assert p1.run(w, "exit-report", *conf) == 0
            st = {i["item"]: i for i in events(w, "exit_report")[-1]["items"]}
            assert [st[k]["status"] for k in (19, 20, 21)] == ["met", want, "met"], st[20]["evidence"]
            assert "the phase-2 start check refuses" not in st[20]["evidence"]
    finally:
        _unseal(w)
