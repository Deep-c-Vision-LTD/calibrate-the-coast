"""scripts/x_scls.py (code round R2b of xview3_dev/PHASE1_PLAN.md, section 3 P1-05, stage B) on synthetic D.

The world is the crop world of tests/test_x_crops_script.py (a fake project, 20 synthetic D scenes behind a
synthetic gate, the whole R1 driver, x_crops) with the detector chain of tests/test_x_detector_script.py run on
stubs through G2 (a passing one) and c_F1. The backbone files are torchvision-format state dicts written by this
file (weights=None builders: GoogLeNet with its aux heads and ResNet-50) under names whose 8-hex prefix equals
their own SHA-256 prefix; x_scls.CHECKPOINT_NAMES is pointed at them. c11 runs the real decision of
sarscreen.xnet.build_scls on them. Training, resume and scoring use a tiny stand-in model (MODEL_LOADER and
WEIGHTS_LOADER replaced) for 2 epochs on the CPU, with the validation share of the synthetic world at 0.5 (the
rule's 0.10 leaves no validation unit in strata of four units).

Snapshots are built once per module ("chain", "ready" after c11, "trained" with the three models on the
temporary core file); every test that writes runs on a copy with every default root, the MPS lock path (a
temporary folder) and the hooks of x_scls pointed into the copy. No network, no download, no real model file.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import io
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

import _xsynth as xs
import test_x_crops_script as xc
import test_x_detector_script as xd
import test_x_phase1_script as p1
import x_crops
import x_detector
import x_scls
from sarscreen import rule_v3, xnet, xphase1, xroot, xrun

PROJECT = Path(__file__).resolve().parents[1]
GiB = 1 << 30
CPU = "cpu"
EPOCHS = 2
VAL_SHARE = 0.5
SUBCOMMANDS = ("c11", "train", "resume", "score-d2")


# ------------------------------------------------------------------ stand-ins


class Tiny(nn.Module):
    """The stand-in classifier: average pool to 4 x 4, one linear logit, fixed initial weights. ``crash``:
    "after_eval" raises at the first training batch after a validation pass (epoch 2 of a fresh run), "always" at
    the first training batch, "kill" raises a BaseException there (a hard kill); "nonfinite" (code round R3)
    returns NaN logits in eval mode (the validation pass of epoch 1)."""

    def __init__(self, crash: Optional[str] = None):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(48, 1)
        with torch.no_grad():
            w = np.random.default_rng(0).normal(0.0, 0.1, (1, 48)).astype(np.float32)
            self.fc.weight.copy_(torch.from_numpy(w))
            self.fc.bias.zero_()
        self.crash, self.evals = crash, 0

    def forward(self, x):
        if not self.training:
            self.evals += 1
            if self.crash == "nonfinite":
                return torch.full((x.shape[0], 1), float("nan"), device=x.device)
        elif self.crash == "after_eval" and self.evals:
            raise RuntimeError("simulated crash in epoch 2")
        elif self.crash == "always":
            raise RuntimeError("simulated crash")
        elif self.crash == "kill":
            raise xd.HardKill()
        return self.fc(torch.flatten(self.pool(x), 1))


def _spec(tag: str):
    return dataclasses.replace(xnet.scls_spec(tag), epochs=EPOCHS)


def model_loader(state: dict, crash: Optional[str]):
    def load(path, arch, *, sha256):
        assert xrun.sha256_file(path) == sha256
        state["loads"].append({"file": Path(path).name, "arch": arch, "guard": xnet.guard_active()})
        return Tiny(crash)
    return load


def weights_loader(state: dict):
    def load(path, *, sha256, device):
        data = Path(path).read_bytes()
        if xrun.sha256_bytes(data) != sha256:
            raise xnet.WeightsMismatch("stand-in: SHA-256 mismatch")
        h = xnet.weights_header(data)
        m = Tiny()
        m.load_state_dict(xnet._weights_payload(data)["state"], strict=True)
        m.eval()
        state["weights"].append({"file": Path(path).name, "device": device, "guard": xnet.guard_active()})
        return xnet.SclsWeights(model=m, arch=h["arch"], tag=h["tag"], size=h["size"], meta=h["meta"], sha256=sha256)
    return load


def point(mp: pytest.MonkeyPatch, w: p1.World, names, *, free_gib: float = 500.0, crash: Optional[str] = None,
          battery: bool = False) -> dict:
    """xd.point (every default root into the world, the MPS lock in a temporary folder of the world), then the
    hooks of x_scls: B9 readers, CPU, the synthetic backbone names, the stand-in loaders, 2 epochs, share 0.5."""
    xd.point(mp, w, free_gib=free_gib)
    state = {"loads": [], "weights": []}
    mp.setattr(x_scls, "COND_RUN", xd.cond_run(battery))
    mp.setattr(x_scls, "COND_LOADAVG", lambda: (0.5, 0.4, 0.3))
    mp.setattr(x_scls, "DEVICE", CPU)
    mp.setattr(x_scls, "LOCK_POLL_S", 0.01)
    mp.setattr(x_scls, "SPEC", _spec)
    mp.setattr(x_scls, "SCLS_VAL_SHARE", VAL_SHARE)
    mp.setattr(x_scls, "CHECKPOINT_NAMES", tuple(names))
    mp.setattr(x_scls, "MODEL_LOADER", model_loader(state, crash))
    mp.setattr(x_scls, "WEIGHTS_LOADER", weights_loader(state))
    return state


def run(w: p1.World, *argv: str) -> int:
    return x_scls.main(list(argv), project=w.proj)


def _sha(data: bytes) -> str:
    return xrun.sha256_bytes(data)


def _named(folder: Path, stem: str, data: bytes) -> str:
    name = f"{stem}-{_sha(data)[:8]}.pth"
    (folder / name).write_bytes(data)
    return name


def _state_bytes(state) -> bytes:
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def backbones(tmp_path_factory):
    import torchvision
    folder = tmp_path_factory.mktemp("backbones")
    g = torchvision.models.googlenet(weights=None, aux_logits=True, transform_input=False, init_weights=False)
    gdata = _state_bytes(g.state_dict())
    rdata = _state_bytes(torchvision.models.resnet50(weights=None).state_dict())
    return {"folder": folder, "g": _named(folder, "googlenet", gdata), "r": _named(folder, "resnet50", rdata),
            "gdata": gdata, "rdata": rdata}


@pytest.fixture(scope="module")
def sworlds(tmp_path_factory, backbones):
    """Snapshots, built once: "chain" (R1, x_crops, the detector chain through a passing G2 and c_F1), "ready"
    (c11 chose GoogLeNet), "trained" (800, 400 and half trained on the temporary core file: --train-peak-gib 28
    puts the cores in the file at once) and "crashed" (the 800 px run on the core file crashed in epoch 2)."""
    base = tmp_path_factory.mktemp("x_scls_world")
    names = (backbones["g"], backbones["r"])
    with pytest.MonkeyPatch.context() as mp:
        w = xc.build_crop_world(base / "chain")
        sim = xd.Sim()
        xd.point(mp, w, sim=sim, engine=xd.StubEngine(sim, durations=xd.DRY_DURATIONS, final_s=xd.DRY_FINAL_S))
        p1.run_g0x(w)
        p1.full_pipeline(w)
        assert x_crops.main([], project=w.proj) == 0
        src = base / "coco" / "tiny_coco_like.pt"
        src.parent.mkdir()
        src.write_bytes(xd.checkpoint_bytes())
        assert xd.run(w, "prepare", "--source", str(src), "--origin", xd.ORIGIN) == 0
        assert xd.run(w, "dry-run") == 0
        mp.setattr(x_detector, "ENGINE", xd.StubEngine(sim, best=set(range(1, 31))))
        assert xd.run(w, "train") == 0
        mp.setattr(x_detector, "DETECTOR_FACTORY", xd.factory(xd.plan_for(w, "good"))[0])
        assert xd.run(w, "g2") == 0 and xd.run(w, "cf1") == 0
    with pytest.MonkeyPatch.context() as mp:
        r = w.copy(base / "ready")
        point(mp, r, names)
        assert run(r, "c11", "--source", str(backbones["folder"])) == 0
    with pytest.MonkeyPatch.context() as mp:
        t = r.copy(base / "trained")
        state = point(mp, t, names)
        for argv in (["--size", "800"], ["--size", "400"], ["--half"]):
            assert run(t, "train", *argv, "--train-peak-gib", "28") == 0, argv
    with pytest.MonkeyPatch.context() as mp:
        c = r.copy(base / "crashed")
        point(mp, c, names, crash="after_eval")
        assert run(c, "train", "--size", "800", "--train-peak-gib", "28") == 3  # E4: a first crash is exit 3
    return {"chain": w, "ready": r, "trained": t, "crashed": c, "names": names, "bb": backbones,
            "train_state": state}


def _copy(sw, name: str, tmp_path: Path, mp, **kw):
    w = sw[name].copy(tmp_path / "w")
    return w, point(mp, w, sw["names"], **kw)


def section(w: p1.World) -> dict:
    return xc.section(w)


def events(w: p1.World, kind: Optional[str] = None, **match) -> List[dict]:
    return [e for e in section(w).get("events") or [] if (kind is None or e.get("kind") == kind)
            and all(e.get(k) == v for k, v in match.items())]


def weights_dir(w: p1.World) -> Path:
    return w.phase1 / "weights"


def tmp_dir(w: p1.World) -> Path:
    return w.phase1 / "cache" / "xview3_scls_tmp"


def core_file(w: p1.World) -> Path:
    return tmp_dir(w) / xnet.CORE_FILE_NAME


def lock_dir(w: p1.World) -> Path:
    return w.base / "locks" / ".mps_lock"


def state_of(path: Path) -> Dict[str, torch.Tensor]:
    return xnet._weights_payload(path.read_bytes())["state"]


def same_state(a: Path, b: Path) -> bool:
    sa, sb = state_of(a), state_of(b)
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def unit_mask(w: p1.World, sid: str) -> np.ndarray:
    arrays, _ = xrun.read_cache_npz(w.phase1 / "cache" / "xview3" / sid / "validity.npz")
    return np.asarray(arrays["unit_mask"], dtype=bool)


def _argv(cmd: str, sw) -> List[str]:
    return {"c11": ["c11", "--source", str(sw["bb"]["folder"])],
            "train": ["train", "--size", "800", "--train-peak-gib", "1"]}.get(cmd, [cmd])


def _no_training_trace(w: p1.World, state: dict, tag: str = "800") -> None:
    assert events(w, f"scls_{tag}") == [] and events(w, "scls_core_store") == [] and events(w, "scls_epoch") == []
    assert f"scls_{tag}" not in section(w) and state["loads"] == []
    assert not (tmp_dir(w) / f"x_scls_{tag}_last.pt").exists() and not (weights_dir(w) / f"x_scls_{tag}.pt").exists()


# ------------------------------------------------------------------ c11 (s4, s14 C11, B17)


def test_c11_copies_googlenet_when_it_loads_strictly_and_records_both_hashes(sworlds):
    w, bb = sworlds["ready"], sworlds["bb"]
    rec = section(w)["c11"]
    gsha, rsha = _sha(bb["gdata"]), _sha(bb["rdata"])
    assert (weights_dir(w) / bb["g"]).read_bytes() == bb["gdata"]
    assert sorted(p.name for p in weights_dir(w).iterdir()) == sorted(["yolo11s_coco.pt", "yolo11s_coco.pt.sha256",
                                                                        "x_yolo11s_best.pt", "x_yolo11s_best.pt.sha256",
                                                                        bb["g"]])  # no sidecar for the backbone
    assert rec["in_force"] is False and rec["arch"] == "googlenet" and rec["dropped_aux_keys"] > 0
    assert rec["chosen"] == {"file": f"weights/{bb['g']}", "name": bb["g"], "sha256": gsha, "bytes": len(bb["gdata"])}
    assert rec["files"][bb["g"]]["sha256"] == gsha and rec["files"][bb["r"]]["sha256"] == rsha
    assert rec["files"][bb["r"]]["prefix_ok"] and rec["googlenet_failure"] is None and "GoogLeNet" in rec["reason"]
    assert rec["gate_report_sha256"] and rec["environment"] and xrun._bad_text(json.dumps(rec)) is None


def test_c11_falls_back_to_resnet50_only_when_googlenet_is_absent(sworlds, tmp_path, monkeypatch):
    """C11 when the GoogLeNet file is absent from the source folder (R2c, F2): ResNet-50 is loaded strictly and
    copied, the record names the reason googlenet_absent; no hub helper is ever asked (TORCH_HOME is a session
    folder; the helpers are replaced by refusing stand-ins)."""
    import torchvision.models._api as tv_api
    w, _ = _copy(sworlds, "chain", tmp_path, monkeypatch)
    bb = sworlds["bb"]
    src = tmp_path / "src"
    src.mkdir()
    os.link(bb["folder"] / bb["r"], src / bb["r"])
    gname = bb["g"]
    monkeypatch.setattr(x_scls, "CHECKPOINT_NAMES", (gname, bb["r"]))
    asked = []

    def refuse(name):
        def f(*a, **k):
            asked.append(name)
            raise AssertionError(f"{name} called")
        return f

    for owner, attr in ((torch.hub, "load_state_dict_from_url"), (torch.hub, "download_url_to_file"),
                        (torch.hub, "load"), (torch.hub, "get_dir"), (tv_api.WeightsEnum, "get_state_dict")):
        monkeypatch.setattr(owner, attr, refuse(attr))
    assert run(w, "c11", "--source", str(src)) == 0
    rec = section(w)["c11"]
    assert rec["in_force"] is True and rec["arch"] == "resnet50" and rec["chosen"]["name"] == bb["r"]
    assert rec["googlenet_failure"] == {"reason": "googlenet_absent"} and "googlenet_absent" in rec["reason"]
    assert (weights_dir(w) / bb["r"]).read_bytes() == bb["rdata"] and not (weights_dir(w) / gname).exists()
    assert rec["files"][gname]["present"] is False and asked == []


@pytest.mark.parametrize("case", ["prefix", "genuine_broken", "absent_and_resnet_broken", "both_absent",
                                  "googlenet_dangling_link", "googlenet_folder"])
def test_c11_stops_and_copies_nothing(sworlds, tmp_path, monkeypatch, case):
    """B17 and F2 (R2c): a prefix mismatch is the stop scls_checkpoint_prefix; a GoogLeNet file whose SHA-256
    matches its name prefix but does not load is the stop scls_genuine_backbone_failed (never C11); under C11 a
    ResNet-50 file that is missing or does not load is the stop scls_backbones_failed; an entry under the
    GoogLeNet name that is not a regular file (a link whose target is missing, a folder) is the stop
    scls_googlenet_not_a_file (fixer round 1: not absent, never C11). Exit 4, nothing copied, no c11 record."""
    w, _ = _copy(sworlds, "chain", tmp_path, monkeypatch)
    bb = sworlds["bb"]
    src = tmp_path / "src"
    src.mkdir()
    if case == "prefix":
        names = ("googlenet-deadbeef.pth", bb["r"])
        os.link(bb["folder"] / bb["g"], src / names[0])
        os.link(bb["folder"] / bb["r"], src / names[1])
    elif case == "genuine_broken":
        names = (_named(src, "googlenet", b"broken googlenet"), bb["r"])
        os.link(bb["folder"] / bb["r"], src / names[1])
    elif case == "absent_and_resnet_broken":
        names = (bb["g"], _named(src, "resnet50", b"broken resnet"))
    elif case.startswith("googlenet_"):
        names = (bb["g"], bb["r"])
        os.link(bb["folder"] / bb["r"], src / names[1])
        if case == "googlenet_folder":
            (src / names[0]).mkdir()
        else:
            os.symlink(tmp_path / "nowhere.pth", src / names[0])
    else:
        names = (bb["g"], bb["r"])
    monkeypatch.setattr(x_scls, "CHECKPOINT_NAMES", names)
    assert run(w, "c11", "--source", str(src)) == 4
    stop = events(w, "stop")[-1]
    want = {"prefix": "scls_checkpoint_prefix", "genuine_broken": "scls_genuine_backbone_failed",
            "googlenet_dangling_link": "scls_googlenet_not_a_file",
            "googlenet_folder": "scls_googlenet_not_a_file"}.get(case, "scls_backbones_failed")
    assert stop["reason"] == want and stop["step"] == "c11"
    if case == "genuine_broken":
        assert stop["file"] == names[0] and stop["arch"] == "googlenet" and stop["error"]
    assert "c11" not in section(w) and not any(weights_dir(w).glob("*.pth")) and events(w, "scls_cleanup") == []


def test_c11_needs_a_source_folder_and_is_written_once(sworlds, tmp_path, monkeypatch, capsys):
    w, _ = _copy(sworlds, "chain", tmp_path, monkeypatch)
    bb = sworlds["bb"]
    n = len(events(w))
    assert run(w, "c11") == 2  # no default folder
    assert run(w, "c11", "--source", str(bb["folder"] / bb["g"])) == 2  # a file, not a folder
    assert run(w, "c11", "--source", str(tmp_path / "missing")) == 2
    weights_dir(w).mkdir(parents=True, exist_ok=True)
    (weights_dir(w) / bb["g"]).write_bytes(b"another file")
    capsys.readouterr()
    assert run(w, "c11", "--source", str(bb["folder"])) == 2  # an existing different copy is never replaced
    out = capsys.readouterr()
    assert "exists with other content" in out.out + out.err  # refused before the disk guard and the writer
    assert (weights_dir(w) / bb["g"]).read_bytes() == b"another file" and "c11" not in section(w)
    assert len(events(w)) == n
    w2, _ = _copy(sworlds, "ready", tmp_path / "b", monkeypatch)
    before = (weights_dir(w2) / bb["g"]).read_bytes()
    log_before = w2.log.read_bytes()
    assert run(w2, "c11", "--source", str(bb["folder"])) == 2  # written once
    assert (weights_dir(w2) / bb["g"]).read_bytes() == before and w2.log.read_bytes() == log_before


# ------------------------------------------------------------------ train: refusals (B16, B6, A6)


@pytest.mark.parametrize("what", ["no_c11", "no_cf1", "no_g2", "c10_pending", "other_weights", "stale_g2",
                                  "other_crop_store", "other_val_list"])
def test_train_refuses_without_c11_or_a_complete_detector_chain(sworlds, tmp_path, monkeypatch, capsys, what):
    """B16: the detector chain through G2 and c_F1 on one set of weights, current inputs and (fixer round 1 of R2c)
    the crop store of the crops record: a crops record rebuilt after the detector chain refuses (records only)."""
    w, state = _copy(sworlds, "chain" if what == "no_c11" else "ready", tmp_path, monkeypatch)
    edits = {
        "no_cf1": lambda d: d["phase1"].pop("c_f1"),
        "no_g2": lambda d: d["phase1"].pop("g2"),
        "c10_pending": lambda d: d["phase1"].update(c10={"kind": "c10", "fix_kind": "labels", "case": "shared"}),
        "other_weights": lambda d: d["phase1"]["c_f1"].update(weights_sha256="0" * 64),
        "stale_g2": lambda d: d["phase1"]["g2"]["inputs"].update({sorted(d["phase1"]["g2"]["inputs"])[0]: "0" * 64}),
        "other_crop_store": lambda d: d["phase1"]["crops"].update(manifest_sha256="0" * 64),
        "other_val_list": lambda d: d["phase1"]["crops"].update(val_list_sha256="0" * 64),
    }
    if what in edits:
        p1.edit_log(w, edits[what])
    n = len(events(w))
    capsys.readouterr()
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1") == 2
    if what.startswith("other_") and what != "other_weights":
        assert "names another crop store than the crops record" in capsys.readouterr().err
    assert len(events(w)) == n
    _no_training_trace(w, state)


def test_train_needs_one_model_and_a_valid_training_peak(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    before = w.log.read_bytes()
    for argv in ([], ["--size", "800"], ["--size", "600", "--train-peak-gib", "1"], ["--half", "--size", "800",
                 "--train-peak-gib", "1"], ["--size", "800", "--train-peak-gib", "0"],
                 ["--size", "800", "--train-peak-gib", "nan"], ["--size", "800", "--train-peak-gib", "-3"],
                 ["--size", "800", "--train-peak-gib", "5000"]):
        assert run(w, "train", *argv) == 2, argv
    assert w.log.read_bytes() == before
    _no_training_trace(w, state)


def test_a_changed_backbone_copy_is_a_stop_before_training(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    (weights_dir(w) / sworlds["bb"]["g"]).write_bytes(b"changed")
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1") == 4
    assert events(w, "stop")[-1]["reason"] == "scls_backbone_changed"
    _no_training_trace(w, state)


def test_the_400_model_stops_on_a_split_other_than_the_800_split(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    p1.edit_log(w, lambda d: d["phase1"].update(scls_800={"kind": "scls_800", "split": {"sha256": "0" * 64}}))
    assert run(w, "train", "--size", "400", "--train-peak-gib", "1") == 4
    assert events(w, "stop")[-1]["reason"] == "scls_split_changed"
    _no_training_trace(w, state, "400")


# ------------------------------------------------------------------ train: the three models


def test_the_three_models_have_records_weights_auc_logs_and_epoch_records(sworlds):
    w, bb = sworlds["trained"], sworlds["bb"]
    sec = section(w)
    d, d1 = list(w.order), list(w.order[:10])
    gsha = _sha(bb["gdata"])
    for tag, size in (("800", 800), ("400", 400), ("half", 800)):
        rec = sec[f"scls_{tag}"]
        data = (weights_dir(w) / f"x_scls_{tag}.pt").read_bytes()
        assert rec["weights"] == {"file": f"weights/x_scls_{tag}.pt", "sha256": _sha(data), "bytes": len(data)}
        head = xnet.weights_header(data)
        assert (head["arch"], head["tag"], head["size"]) == ("googlenet", tag, size)
        assert head["meta"]["split_sha256"] == rec["split"]["sha256"] and head["meta"]["backbone"]["sha256"] == gsha
        auc_bytes = (weights_dir(w) / f"x_scls_{tag}_auc.json").read_bytes()
        auc = json.loads(auc_bytes)
        assert rec["auc_log"] == {"file": f"weights/x_scls_{tag}_auc.json", "sha256": _sha(auc_bytes),
                                  "bytes": len(auc_bytes)}
        assert auc["format"] == xnet.AUC_LOG_FORMAT and auc["weights_sha256"] == _sha(data) and auc["tag"] == tag
        assert auc["aucs"] == rec["aucs"] and len(rec["aucs"]) == EPOCHS == rec["epochs_completed"]
        assert rec["best_epoch"] == int(np.argmax(rec["aucs"])) + 1 and rec["best_auc"] == max(rec["aucs"])
        assert rec["size"] == size and rec["arch"] == "googlenet" and rec["c11"] is False and not rec["resumed"]
        assert rec["backbone"] == {"file": f"weights/{bb['g']}", "sha256": gsha}
        assert set(rec["provenance"]["modules"]) == set(xrun.SCLS_PRODUCERS) and rec["device"] == CPU
        assert rec["core_store"]["choice"] == "file" and rec["peak_bytes"] == 28 * GiB
        assert rec["chain"]["g2_passed"] is True and rec["chain"]["c10"] is False
        ep = events(w, "scls_epoch", tag=tag)
        assert [e["epoch"] for e in ep] == [1, 2] and all(e["segment"] == 1 and e["device"] == CPU for e in ep)
        assert all(e["swap"]["swap_total_mib"] == 2048.0 and e["disk"]["alarm"] is False for e in ep)
        assert [e["auc"] for e in ep] == rec["aucs"]
        assert len(events(w, f"scls_{tag}", event="start")) == 1 and events(w, f"scls_{tag}", event="crash") == []
        clean = events(w, "scls_cleanup", what="checkpoint", tag=tag)
        assert len(clean) == 1 and clean[0]["moved_to"].startswith("Trash/")
        assert (w.phase1 / clean[0]["moved_to"]).is_file()
        assert xrun._bad_text(json.dumps(rec)) is None
        acq = [e for e in events(w, "mps_lock") if e.get("step") == f"scls_{tag}"]
        assert {e.get("event") for e in acq} >= {"acquire", "release"}
    assert sec["scls_800"]["split"] == sec["scls_400"]["split"] and sec["scls_800"]["split"]["role"] == "full"
    assert sec["scls_800"]["split"]["scenes"] == d and sec["scls_half"]["split"]["scenes"] == d1
    assert sec["scls_half"]["split"]["role"] == "half" and sec["scls_half"]["split"]["n_val"] > 0
    assert not any(tmp_dir(w).glob("*_last.pt")) and core_file(w).is_file()
    loads = sworlds["train_state"]["loads"]
    assert [x["file"] for x in loads] == [bb["g"]] * 3 and all(x["guard"] for x in loads)


def test_the_core_file_is_built_once_and_reopened_after_a_full_check(sworlds, tmp_path, monkeypatch):
    """B6: the first run builds the temporary core file (the choice and the measured sizes in a store record),
    later runs reopen it after checking its size and SHA-256 against that record (no decode); a changed core
    file is a stop, a core file without a store record refuses."""
    w = sworlds["trained"]
    st = events(w, "scls_core_store")
    assert [(e["tag"], e["reopened"]) for e in st] == [("800", False), ("400", True), ("half", True)]
    first = st[0]
    n = first["n_units"]
    assert first["choice"] == "file" and first["file_bytes"] == n * xnet.CORE_BYTES == core_file(w).stat().st_size
    assert first["cores_sha256"] == xrun.sha256_file(core_file(w)) and first["peak_bytes"] == 28 * GiB
    assert first["limit_bytes"] == 28 * GiB and first["compressed_bytes"] > 0 and first["switched_at_unit"] == 0
    assert all(e["cores_sha256"] == first["cores_sha256"] for e in st)
    w2, _ = _copy(sworlds, "trained", tmp_path / "b", monkeypatch)
    with open(core_file(w2), "r+b") as f:
        f.seek(100)
        f.write(b"\x01\x02\x03")
    assert run(w2, "score-d2") == 4 and events(w2, "stop")[-1]["reason"] == "scls_core_file_changed"
    w3, state = _copy(sworlds, "ready", tmp_path / "c", monkeypatch)
    tmp_dir(w3).mkdir(parents=True)
    core_file(w3).write_bytes(b"left by a hard kill")
    assert run(w3, "train", "--size", "800", "--train-peak-gib", "1") == 2
    assert core_file(w3).read_bytes() == b"left by a hard kill" and events(w3, "scls_800") == []


def test_a_memory_store_trains_the_same_model_as_the_core_file(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    calls = []
    real = x_crops._decode
    monkeypatch.setattr(x_crops, "_decode", lambda ctx, s: (calls.append(s["scene"]), real(ctx, s))[1])
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1") == 0
    st = events(w, "scls_core_store")
    assert len(st) == 1 and st[0]["choice"] == "memory" and st[0]["file"] is None and st[0]["compressed_bytes"] > 0
    assert st[0]["peak_bytes"] == GiB and not core_file(w).exists() and calls == list(w.order)
    t = sworlds["trained"]
    assert same_state(weights_dir(w) / "x_scls_800.pt", weights_dir(t) / "x_scls_800.pt")
    assert section(w)["scls_800"]["aucs"] == section(t)["scls_800"]["aucs"]


def test_a_second_train_of_a_model_is_refused_and_changes_nothing(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "trained", tmp_path, monkeypatch)
    files = {p.name: p.read_bytes() for p in weights_dir(w).iterdir()}
    before = w.log.read_bytes()
    for argv in (["--size", "800"], ["--size", "400"], ["--half"]):
        assert run(w, "train", *argv, "--train-peak-gib", "1") == 2, argv
    assert run(w, "resume") == 2  # nothing interrupted
    assert {p.name: p.read_bytes() for p in weights_dir(w).iterdir()} == files and w.log.read_bytes() == before
    assert state["loads"] == []


# ------------------------------------------------------------------ score-d2


def test_score_d2_writes_the_half_model_logits_for_the_d2_scenes_only(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "trained", tmp_path, monkeypatch)
    size = core_file(w).stat().st_size
    assert run(w, "score-d2") == 0
    sec = section(w)
    rec = sec["scls_d2_scores"]
    d1, d2 = list(w.order[:10]), list(w.order[10:])
    assert rec["d2"] == d2 == sec["d_sets"]["D2"] and sorted(rec["scenes"]) == sorted(d2)
    assert rec["weights"]["sha256"] == sec["scls_half"]["weights"]["sha256"]
    for sid in d2:
        path = w.phase1 / "cache" / "xview3" / sid / "scls_half.npz"
        arrays, meta = xrun.read_cache_npz(path)
        grid, um = arrays["scores"], unit_mask(w, sid)
        assert grid.dtype == np.float64 and grid.shape == um.shape
        assert np.isfinite(grid[um]).all() and np.isnan(grid[~um]).all()
        assert rec["scenes"][sid] == {"file": f"cache/xview3/{sid}/scls_half.npz", "sha256": xrun.sha256_file(path),
                                      "bytes": path.stat().st_size, "shape": list(um.shape),
                                      "n_units": int(um.sum()), "n_finite": int(um.sum())}
        assert meta["provenance"]["kind"] == "scls_half" and meta["weights_sha256"] == rec["weights"]["sha256"]
        assert set(meta["provenance"]["modules"]) == set(xrun.SCLS_PRODUCERS) and meta["scene"] == sid
    assert not any((w.phase1 / "cache" / "xview3" / sid / "scls_half.npz").exists() for sid in d1)
    assert [x["file"] for x in state["weights"]] == ["x_scls_half.pt"] and state["weights"][0]["guard"]
    clean = events(w, "scls_cleanup", what="core_file")
    assert len(clean) == 1 and clean[0]["bytes"] == size and not core_file(w).exists()
    assert (w.phase1 / clean[0]["moved_to"]).stat().st_size == size
    assert events(w).index(clean[0]) > max(i for i, e in enumerate(events(w)) if e.get("kind") == "scls_core_store")
    assert xrun._bad_text(json.dumps(rec)) is None
    before = w.log.read_bytes()
    assert run(w, "score-d2") == 2 and w.log.read_bytes() == before  # written once


@pytest.mark.parametrize("what", ["no_half", "sha", "module", "inputs"])
def test_score_d2_refuses_before_the_half_model_and_on_changed_or_stale_half_weights(sworlds, tmp_path, monkeypatch,
                                                                                    what):
    w, state = _copy(sworlds, "ready" if what == "no_half" else "trained", tmp_path, monkeypatch)
    if what == "sha":
        p1.edit_log(w, lambda d: d["phase1"]["scls_half"]["weights"].update(sha256="0" * 64))
    elif what == "module":
        p1.edit_log(w, lambda d: d["phase1"]["scls_half"]["provenance"]["modules"].update(
            {"scripts/x_scls.py": "0" * 64}))
    elif what == "inputs":
        p1.edit_log(w, lambda d: d["phase1"]["scls_half"]["inputs"].update(
            {sorted(d["phase1"]["scls_half"]["inputs"])[0]: "0" * 64}))
    n = len(events(w))
    assert run(w, "score-d2") == 2
    assert len(events(w)) == n and "scls_d2_scores" not in section(w)
    assert not any((w.phase1 / "cache" / "xview3").glob("*/scls_half.npz"))
    assert what == "no_half" or core_file(w).is_file()


def test_score_d2_writes_nan_at_a_d2_cell_that_is_not_a_unit(sworlds, tmp_path, monkeypatch):
    """The NaN of a non-unit cell reaches the written cache (mutation review F05, fixer round 1). Every cell of
    the synthetic D2 scenes is a unit, so the driver is shown one non-unit cell: its validity mask and its score
    grid are patched alike, the units and the records stay as they are."""
    w, _ = _copy(sworlds, "trained", tmp_path, monkeypatch)
    sid = w.order[12]
    real_units, real_grid = x_scls._units, xnet.scls_score_grid
    cell = {}

    def units_(ctx):
        r1, scenes, units = real_units(ctx)
        for sc in scenes:
            if sc["scene"] == sid:
                um = np.array(sc["validity"].unit_mask, dtype=bool)
                cell["rc"], cell["k"] = tuple(int(v) for v in np.argwhere(um)[0]), sc["k"]
                um[cell["rc"]] = False
                sc["validity"] = dataclasses.replace(sc["validity"], unit_mask=um)
        return r1, scenes, units

    def grid_(weights, store, units, k, **kw):
        g = real_grid(weights, store, units, k, **kw)
        if k == cell["k"]:
            g[cell["rc"]] = np.nan
        return g

    monkeypatch.setattr(x_scls, "_units", units_)
    monkeypatch.setattr(xnet, "scls_score_grid", grid_)
    assert run(w, "score-d2") == 0
    arrays, _ = xrun.read_cache_npz(w.phase1 / "cache" / "xview3" / sid / "scls_half.npz")
    g = arrays["scores"]
    assert int(np.isnan(g).sum()) == 1 and np.isnan(g[cell["rc"]]) and g.dtype == np.float64
    assert section(w)["scls_d2_scores"]["scenes"][sid]["n_finite"] == g.size - 1


def test_p1_20_order_score_d2_after_the_three_models_and_no_training_after_the_scores(sworlds, tmp_path,
                                                                                    monkeypatch, capsys):
    """Completeness review F1 (fixer round 1): score-d2 refuses (exit 2, nothing written) until the records of the
    800, 400 and half models exist, and train refuses once the D2 scores exist, so score-d2 always runs last and
    the temporary core file always goes to the Trash (B6, exit checklist item 12)."""
    w, state = _copy(sworlds, "trained", tmp_path, monkeypatch)
    full = w.log.read_bytes()
    for tag in ("800", "400"):
        p1.edit_log(w, lambda d: d["phase1"].pop(f"scls_{tag}"))
        before = w.log.read_bytes()
        capsys.readouterr()
        assert run(w, "score-d2") == 2 and w.log.read_bytes() == before
        out = capsys.readouterr()
        assert f"missing: {tag}" in out.out + out.err
        assert core_file(w).is_file() and not any((w.phase1 / "cache" / "xview3").glob("*/scls_half.npz"))
        w.log.write_bytes(full)
    assert run(w, "score-d2") == 0 and not core_file(w).exists()
    before = w.log.read_bytes()
    for argv in (["--size", "400"], ["--half"]):
        capsys.readouterr()
        assert run(w, "train", *argv, "--train-peak-gib", "28") == 2
        out = capsys.readouterr()
        assert "no S-CLS training after the D2 scores" in out.out + out.err
    assert w.log.read_bytes() == before and not core_file(w).exists() and state["loads"] == []


# ------------------------------------------------------------------ crashes (B14, E2, E4) and the lock (B9)


def test_a_crash_is_resumed_once_from_the_last_epoch_checkpoint_as_an_infra_restart(sworlds, tmp_path, monkeypatch):
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch)
    crash = events(w, "scls_800", event="crash")  # E4: the first crash ended with exit 3 (the fixture checks it)
    assert len(crash) == 1 and crash[0]["last_epoch_ended"] == 1 and crash[0]["disk_pause"] is False
    assert events(w, "internal_error")[-1]["step"] == "train" and "scls_800" not in section(w)
    ck = tmp_dir(w) / "x_scls_800_last.pt"
    assert xnet.checkpoint_facts(ck)["epochs_completed"] == 1 and core_file(w).is_file()
    assert run(w, "train", "--size", "400", "--train-peak-gib", "1") == 2  # an interrupted run waits for resume
    assert run(w, "score-d2") == 2
    real_lock, waits = x_scls._lock, []

    def lock_spy(ctx, step, *, wait=True):  # B14: resume opens the lock with wait=False (fails fast, never hangs)
        waits.append((step, wait))
        if step == "resume" and wait:
            raise AssertionError("resume waits for the MPS lock")
        return real_lock(ctx, step, wait=wait)

    monkeypatch.setattr(x_scls, "_lock", lock_spy)
    lock_dir(w).mkdir()  # a lock left behind (another job or a hard kill): resume never waits and never breaks it
    assert run(w, "resume") == 2 and lock_dir(w).is_dir() and events(w, "infra_restart") == []
    lock_dir(w).rmdir()  # the author's step, after confirming that no process lives
    assert run(w, "resume") == 0
    rs = events(w, "infra_restart")
    assert len(rs) == 1 and rs[0]["tag"] == "800" and rs[0]["segment"] == 2 and rs[0]["not_c10"] is True
    assert rs[0]["last_epoch_ended"] == 1 and rs[0]["checkpoint"]["epochs_completed"] == 1
    assert rs[0]["cause"] == "crash event logged" and rs[0]["lock"]["lock"] == "held_by_this_run"
    assert events(w, "scls_core_store")[-1]["reopened"] is True
    rec = section(w)["scls_800"]
    assert rec["resumed"] is True and rec["infra_restarts"] == 1 and rec["resumed_from"] == 1
    assert [e["segment"] for e in events(w, "scls_epoch", tag="800")] == [1, 2]
    t = sworlds["trained"]
    assert rec["aucs"] == section(t)["scls_800"]["aucs"]
    assert same_state(weights_dir(w) / "x_scls_800.pt", weights_dir(t) / "x_scls_800.pt")
    assert not ck.exists() and run(w, "resume") == 2
    assert waits and all(wt is False for st, wt in waits if st == "resume")


@pytest.mark.parametrize("how", ["crash", "kill"])
def test_a_second_crash_is_a_stop_and_the_partial_weights_go_to_the_trash(sworlds, tmp_path, monkeypatch, how):
    """B14: a crash of the resumed run is a stop at once; a resumed run that never ended (hard kill) used up the
    one resume too, so the next resume is the stop. The checkpoint (the partial weights) goes to the Trash."""
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch, crash="always" if how == "crash" else "kill")
    ck = tmp_dir(w) / "x_scls_800_last.pt"
    sha = xrun.sha256_file(ck)
    if how == "kill":
        with pytest.raises(xd.HardKill):
            run(w, "resume")
        point(monkeypatch, w, sworlds["names"])
    assert run(w, "resume") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "second_crash" and stop["tag"] == "800" and len(stop["moved"]) == 1
    assert stop["moved"][0]["sha256"] == sha and (w.phase1 / stop["moved"][0]["moved_to"]).is_file()
    assert not ck.exists() and not (weights_dir(w) / "x_scls_800.pt").exists() and "scls_800" not in section(w)
    assert len(events(w, "infra_restart")) == 1 and run(w, "resume") == 2  # the stop holds


def test_resume_stops_on_cores_other_than_the_interrupted_runs(sworlds, tmp_path, monkeypatch):
    """B14 "the same configuration" (completeness review F8, fixer round 1): the resumed run's cores must have the
    SHA-256 its start event logged; otherwise the stop scls_cores_changed, before the infra_restart record, with
    the checkpoint kept for the author."""
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch)

    def edit(d):
        for e in d["phase1"]["events"]:
            if e.get("kind") == "scls_800" and e.get("event") == "start":
                e["store"]["cores_sha256"] = "0" * 64
    p1.edit_log(w, edit)
    assert run(w, "resume") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "scls_cores_changed" and stop["tag"] == "800"
    assert events(w, "infra_restart") == [] and (tmp_dir(w) / "x_scls_800_last.pt").is_file()
    assert "scls_800" not in section(w) and not (weights_dir(w) / "x_scls_800.pt").exists()


def test_resume_stops_when_epochs_ended_but_the_checkpoint_is_gone(sworlds, tmp_path, monkeypatch):
    """P1-06 item 1 (code round R3): resume of the crashed 800 px run (epoch 1 ended) whose checkpoint is gone is
    the stop scls_no_checkpoint (exit 4, tag 800), before the model load, the store and the infra_restart record
    (without it the run would train model 800 again from the start). F3: the temporary core file goes to the Trash
    (scls_cleanup, cause stop) and the stop holds. Not fail-first (the stop exists): checked by mutation."""
    w, state = _copy(sworlds, "crashed", tmp_path, monkeypatch)
    ck = tmp_dir(w) / "x_scls_800_last.pt"
    assert xnet.checkpoint_facts(ck)["epochs_completed"] == 1 and events(w, "scls_epoch", tag="800")
    os.rename(ck, tmp_path / "x_scls_800_last_moved_away.pt")
    size = core_file(w).stat().st_size
    n_store = len(events(w, "scls_core_store"))
    assert run(w, "resume") == 4
    stop = events(w, "stop")[-1]
    assert stop["reason"] == "scls_no_checkpoint" and stop["tag"] == "800" and stop["step"] == "resume"
    assert events(w, "infra_restart") == [] and state["loads"] == [] and len(events(w, "scls_core_store")) == n_store
    assert "scls_800" not in section(w) and not (weights_dir(w) / "x_scls_800.pt").exists() and not ck.exists()
    _moved_after_stop(w, "scls_no_checkpoint", "resume", size)
    assert run(w, "resume") == 2  # the stop is an open hold


def test_a_disk_pause_in_training_counts_as_the_crash_and_resume_guards_the_disk_before_the_lock(sworlds, tmp_path,
                                                                                                 monkeypatch):
    """E2: a disk pause during training is the B14 crash (exit 3, crash event with disk_pause); resume runs its
    start guard before it takes the lock, so a pause there (exit 3) does not use up the one resume."""
    w, _ = _copy(sworlds, "ready", tmp_path, monkeypatch)
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 59 * GiB if p.name.endswith("_last.pt") else 500 * GiB)
    assert run(w, "train", "--size", "800", "--train-peak-gib", "28") == 3
    pause = events(w, "disk_pause")[-1]
    assert pause["step"] == "scls_800" and pause["guard"] == "pre_write"
    crash = events(w, "scls_800", event="crash")[-1]
    assert crash["disk_pause"] is True and crash["last_epoch_ended"] is None
    assert not (tmp_dir(w) / "x_scls_800_last.pt").exists()
    n_lock = len(events(w, "mps_lock"))
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 62 * GiB)
    assert run(w, "resume") == 3
    assert events(w, "disk_pause")[-1]["guard"] == "start" and events(w, "infra_restart") == []
    assert len(events(w, "mps_lock")) == n_lock
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    assert run(w, "resume") == 0
    rs = events(w, "infra_restart")[-1]
    assert rs["disk_pause"] is True and rs["checkpoint"] is None and rs["last_epoch_ended"] is None
    t = sworlds["trained"]
    assert same_state(weights_dir(w) / "x_scls_800.pt", weights_dir(t) / "x_scls_800.pt")


def test_b9_conditions_and_a_held_lock_refuse_training_and_the_lock_is_never_broken(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch, battery=True)
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1") == 2
    _no_training_trace(w, state)
    point(monkeypatch, w, sworlds["names"])
    lock_dir(w).mkdir()
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1", "--lock-timeout", "0.05") == 2
    assert lock_dir(w).is_dir() and events(w, "scls_800") == [] and events(w, "scls_core_store") == []


# ------------------------------------------------------------------ refusals before anything (19, P1-03)


def test_a_failing_freeze_or_gate_refuses_every_subcommand_first(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    calls = []

    def refuse(project):
        calls.append("verify_freeze")
        raise xroot.DataAccessRefused("frozen rule check failed (synthetic)")

    def no(*a, **k):
        raise AssertionError("called after a failed freeze check")

    before = w.log.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(xroot, "verify_freeze", refuse)
        for owner, name in ((xroot, "open_gate"), (x_scls.x_draw, "verify_freeze"), (xrun, "check_pins"),
                            (xrun, "run_environment"), (x_crops, "_decode")):
            m.setattr(owner, name, no)
        for cmd in SUBCOMMANDS:
            calls.clear()
            assert run(w, *_argv(cmd, sworlds)) == 2, cmd
            assert calls == ["verify_freeze"], cmd
    w2, state2 = _copy(sworlds, "ready", tmp_path / "b", monkeypatch)

    def refuse_gate(r=None, *, purpose="read", report=None):
        raise xroot.DataAccessRefused("the gate report is stale (synthetic)")

    monkeypatch.setattr(xroot, "open_gate", refuse_gate)
    # rails review F3 (fixer round 1): with the gate closed no file call reaches the data root, the folder its
    # scenes link to, the cache root (the R1 caches and the S-CLS temporary folder), weights/ or the backbone
    # folder (the stat and audit spy of tests/test_x_phase1_script.py)
    roots = [os.path.normpath(str(r)) for r in (w2.root, (w2.root / "validation").resolve(), xrun.cache_root(None),
                                                xrun.scls_tmp_root(None), xrun.weights_root(None),
                                                sworlds["bb"]["folder"])]
    stats: List[str] = []

    def watch(fn):
        def wrapped(pth, *a, **k):
            txt = os.fsdecode(pth) if isinstance(pth, (str, bytes, os.PathLike)) else ""
            if any(txt == r or txt.startswith(r + os.sep) for r in roots):
                stats.append(Path(txt).name)
            return fn(pth, *a, **k)
        return wrapped

    monkeypatch.setattr(os, "stat", watch(os.stat))
    monkeypatch.setattr(os, "lstat", watch(os.lstat))
    if not getattr(p1._audit_hook, "installed", False):
        sys.addaudithook(p1._audit_hook)
        p1._audit_hook.installed = True
    before2 = w2.log.read_bytes()
    hits: List[tuple] = []
    for r in roots:
        p1._AUDIT["root"], p1._AUDIT["hits"] = r, []
        try:
            for cmd in SUBCOMMANDS:
                assert run(w2, *_argv(cmd, sworlds)) == 2, cmd
        finally:
            p1._AUDIT["root"] = None
        hits += p1._AUDIT["hits"]
    assert hits == [] and stats == []
    assert w.log.read_bytes() == before and w2.log.read_bytes() == before2
    assert state["loads"] == state2["loads"] == [] and state2["weights"] == []


@pytest.mark.parametrize("bad", ["public", "data/Public", "public.tgz", "public_shoreline", "public.csv"])
def test_the_public_split_is_refused_by_name_in_every_path_argument_before_any_file_call(sworlds, tmp_path,
                                                                                       monkeypatch, bad):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(xroot, "verify_freeze", lambda project: calls.append("freeze"))
    monkeypatch.setattr(xrun, "Phase1Log", lambda *a, **k: calls.append("log"))
    path = str(w.base / bad)
    for cmd in SUBCOMMANDS:
        assert run(w, *_argv(cmd, sworlds), "--root", path) == 2, cmd
    assert run(w, "c11", "--source", path) == 2
    assert run(w, "c11", "--source", str(w.base / bad / "checkpoints")) == 2
    assert calls == [] and state["loads"] == []


def test_an_open_hold_and_the_real_data_root_refuse_every_subcommand(sworlds, tmp_path, monkeypatch):
    w, state = _copy(sworlds, "ready", tmp_path, monkeypatch)
    hits = xs.real_folder_spy(monkeypatch)
    before = w.log.read_bytes()
    for cmd in SUBCOMMANDS:
        assert run(w, *_argv(cmd, sworlds), "--root", str(xroot.REAL_DATA_ROOT)) == 2, cmd
    assert run(w, "c11", "--source", str(xroot.REAL_DATA_ROOT / "checkpoints")) == 2
    assert hits == [] and w.log.read_bytes() == before
    w2, state2 = _copy(sworlds, "ready", tmp_path / "b", monkeypatch)
    xrun.Phase1Log().append_event(xrun.make_record("stop", step="train", reason="test_hold"))
    n = len(events(w2))
    for cmd in SUBCOMMANDS:
        assert run(w2, *_argv(cmd, sworlds)) == 2, cmd
    assert len(events(w2)) == n and state2["loads"] == []


# ------------------------------------------------------------------ code round R2c: B16 with a failed G2 (F1)


def _fail_g2(d: dict) -> None:
    """Inject a failed G2 (AP_pt below 0.60) into the g2 record (no training, no inference)."""
    d["phase1"]["g2"].update(ap_pt=0.25, passed=False, verdict="fail")


def _c10_record(d: dict) -> None:
    d["phase1"]["c10"] = {"kind": "c10", "utc": "2026-12-09T00:00:00Z", "rule_version": "4.0", "fix_kind": "labels",
                          "case": "crop_builder", "fix": "DEVIATIONS entry 30", "gate_report_sha256": "1" * 64}


def _retrained(d: dict, *, g2_retrain: bool = True) -> None:
    """The records of a C10 retrain chain: c10, the retrain, and (``g2_retrain``) G2 and c_F1 on the retrained
    detector (the detector weights stay those of the synthetic chain)."""
    _c10_record(d)
    d["phase1"]["detector_training"]["phase"] = "retrain"
    d["phase1"]["g2"]["retrain"] = g2_retrain
    d["phase1"]["c_f1"]["retrain"] = g2_retrain


def _report(w: p1.World, reason: str = "no_fix_found") -> int:
    return xd.run(w, "report-g2-failed", "--reason", reason)


def _stale_report(d: dict) -> None:
    d["phase1"]["g2"]["utc"] = "2099-01-01T00:00:00Z"  # a later G2 record than the one the report refers to


TRAIN_ARGV = {"800": ["--size", "800"], "400": ["--size", "400"], "half": ["--half"]}


@pytest.mark.parametrize("state", ["no_report", "c10_without_retrain", "c10_old_g2", "c10_retrained_still_failing",
                                   "stale_report", "report_reason", "report_ap_pt"])
def test_s_cls_refuses_while_g2_fails_without_a_valid_report(sworlds, tmp_path, monkeypatch, capsys, state):
    """B16 with B12 (R2c, F1): train (every tag) and score-d2 refuse, exit 2 with a message starting "B16: G2
    failed" and nothing written, while the latest G2 fails, unless a valid g2_failed record refers to that G2
    record: none at all, a C10 record without the retrain (or with the retrain but G2 not re-run), the complete
    C10 chain whose re-run G2 still fails without a report (fixer round 1), a report that refers to an older G2
    record (stale) or a current report whose reason or AP_pt does not follow the records never lets S-CLS
    through."""
    for name in ("ready", "trained"):
        w, state_ = _copy(sworlds, name, tmp_path / name, monkeypatch)
        p1.edit_log(w, _fail_g2)
        if state == "c10_without_retrain":
            p1.edit_log(w, _c10_record)
        elif state == "c10_old_g2":
            p1.edit_log(w, lambda d: _retrained(d, g2_retrain=False))
        elif state == "c10_retrained_still_failing":
            p1.edit_log(w, _retrained)
        elif state == "stale_report":
            assert _report(w) == 0
            p1.edit_log(w, _stale_report)
        elif state in ("report_reason", "report_ap_pt"):
            assert _report(w) == 0
            p1.edit_log(w, lambda d: d["phase1"]["g2_failed"].update(
                **({"reason": "failed_after_c10"} if state == "report_reason" else {"g2_ap_pt": 0.5})))
        before = w.log.read_bytes()
        cmds = [["train", *argv, "--train-peak-gib", "1"] for argv in TRAIN_ARGV.values()] if name == "ready" \
            else [["score-d2"]]
        for argv in cmds:
            capsys.readouterr()
            assert run(w, *argv) == 2, argv
            out = capsys.readouterr()
            assert f"refused at step {argv[0]}: B16: G2 failed" in out.err, out.err
            if state == "stale_report":
                assert "older G2 record" in out.err
            elif state.startswith("report_"):
                assert "B16: G2 failed and phase1.g2_failed does not follow the records" in out.err, out.err
                assert ("without the complete C10 chain" if state == "report_reason"
                        else "its AP_pt differs from the G2 record") in out.err, out.err
            elif state == "c10_retrained_still_failing":
                assert "is not reported as failed" in out.err, out.err
        assert w.log.read_bytes() == before and state_["loads"] == [] and state_["weights"] == []
        if name == "ready":
            _no_training_trace(w, state_)
        else:
            assert core_file(w).is_file() and not any((w.phase1 / "cache" / "xview3").glob("*/scls_half.npz"))


def test_s_cls_goes_ahead_with_a_valid_report_and_after_a_c10_retrain_whose_g2_passes(sworlds, tmp_path,
                                                                                    monkeypatch):
    """F1: with a g2_failed record that refers to the latest (failed) G2 record, train and score-d2 go ahead and the
    records carry the report in their chain; after a C10 retrain whose G2 (and c_F1) were re-run and passes, S-CLS
    goes ahead as before."""
    w, _ = _copy(sworlds, "ready", tmp_path / "a", monkeypatch)
    p1.edit_log(w, _fail_g2)
    assert _report(w) == 0
    assert run(w, "train", "--size", "800", "--train-peak-gib", "1") == 0
    chain = section(w)["scls_800"]["chain"]
    assert chain["g2_passed"] is False and chain["g2_failed"] == "no_fix_found" and chain["g2_ap_pt"] == 0.25
    w2, _ = _copy(sworlds, "trained", tmp_path / "b", monkeypatch)
    p1.edit_log(w2, _fail_g2)
    assert _report(w2) == 0
    assert run(w2, "score-d2") == 0 and section(w2)["scls_d2_scores"]["chain"]["g2_failed"] == "no_fix_found"
    w3, _ = _copy(sworlds, "ready", tmp_path / "c", monkeypatch)
    p1.edit_log(w3, _retrained)
    assert run(w3, "train", "--half", "--train-peak-gib", "1") == 0
    chain = section(w3)["scls_half"]["chain"]
    assert chain["c10"] is True and chain["g2_passed"] is True and chain["g2_failed"] is None
    w4, _ = _copy(sworlds, "ready", tmp_path / "d", monkeypatch)
    p1.edit_log(w4, lambda d: (_retrained(d), d["phase1"]["c_f1"].update(retrain=False)))
    assert run(w4, "train", "--half", "--train-peak-gib", "1") == 2  # c_F1 not re-run: P1-19c step 6 first


def test_s_cls_needs_no_report_for_a_g2_at_exactly_the_limit(sworlds, tmp_path, monkeypatch):
    """F1 (fixer round 1): S-CLS reads G2's own pass field (s12: AP_pt >= 0.60), never a threshold of its own: a
    g2 record at exactly AP_pt 0.60 passes, so train goes ahead without a g2_failed record."""
    w, _ = _copy(sworlds, "ready", tmp_path, monkeypatch)
    p1.edit_log(w, lambda d: d["phase1"]["g2"].update(ap_pt=0.6, passed=True, verdict="pass"))
    assert run(w, "train", "--half", "--train-peak-gib", "1") == 0
    chain = section(w)["scls_half"]["chain"]
    assert chain["g2_passed"] is True and chain["g2_failed"] is None and chain["g2_ap_pt"] == 0.6
    assert "g2_failed" not in section(w)


# ------------------------------------------------------------------ code round R2c: the core file after a stop (F3)


@pytest.fixture(scope="module")
def one(sworlds, tmp_path_factory):
    """The 800 px model trained on the temporary core file (--train-peak-gib 28), the core file in place."""
    with pytest.MonkeyPatch.context() as mp:
        w = sworlds["ready"].copy(tmp_path_factory.mktemp("x_scls_one") / "one")
        point(mp, w, sworlds["names"])
        assert run(w, "train", "--size", "800", "--train-peak-gib", "28") == 0
    assert core_file(w).is_file()
    return w


def _moved_after_stop(w: p1.World, reason: str, step: str, size: int) -> dict:
    """The core file went to the Trash after the stop ``reason``: one scls_cleanup event (what core_file, cause
    stop) before the stop record, the file in the Trash with its size, nothing left in cache/."""
    clean = events(w, "scls_cleanup", what="core_file", cause="stop")
    assert len(clean) == 1, clean
    c = clean[0]
    assert (c["stop_reason"], c["step"], c["file"]) == (reason, step, xnet.CORE_FILE_NAME)
    assert c["moved_to"].startswith("Trash/") and (w.phase1 / c["moved_to"]).stat().st_size == size == c["bytes"]
    assert not core_file(w).exists()
    stop = events(w, "stop")[-1]
    assert stop["reason"] == reason and stop["step"] == step
    assert [x["what"] for x in stop["cleanup"]] == [x["what"] for x in events(w, "scls_cleanup", cause="stop")]
    assert events(w).index(c) < events(w).index(stop)
    assert xphase1.core_file_event(section(w)["events"]) is None
    return c


@pytest.mark.parametrize("what", ["backbone", "core_file", "split", "nonfinite", "score_core_file",
                                  "score_invalid"])
def test_a_stop_moves_the_core_file_to_the_trash(sworlds, one, tmp_path, monkeypatch, capsys, what):
    """F3 (R2c): a stop (exit 4) of train or score-d2 after the core file may exist moves the temporary core file,
    if present, to the Trash with an scls_cleanup event naming it; the stop record is unchanged apart from the
    cleanup list, and the resume checkpoint of another model is not touched. "nonfinite" (code round R3, P1-06
    extra of author decision 12): the stop scls_nonfinite_logits raised inside xnet.train_scls (NaN validation
    logits in epoch 1 of model 400) ends the same way."""
    w = (one if what in ("backbone", "core_file", "split", "nonfinite") else sworlds["trained"]).copy(tmp_path / "w")
    point(monkeypatch, w, sworlds["names"])
    size = core_file(w).stat().st_size
    if what == "backbone":
        (weights_dir(w) / sworlds["bb"]["g"]).write_bytes(b"changed")
        argv, reason = ["train", "--size", "400", "--train-peak-gib", "28"], "scls_backbone_changed"
    elif what == "core_file":
        with open(core_file(w), "r+b") as f:
            f.seek(100)
            f.write(b"\x01\x02\x03")
        argv, reason = ["train", "--size", "400", "--train-peak-gib", "28"], "scls_core_file_changed"
    elif what == "split":
        p1.edit_log(w, lambda d: d["phase1"]["scls_800"]["split"].update(sha256="0" * 64))
        argv, reason = ["train", "--size", "400", "--train-peak-gib", "28"], "scls_split_changed"
    elif what == "nonfinite":
        monkeypatch.setattr(x_scls, "MODEL_LOADER", model_loader({"loads": []}, "nonfinite"))
        argv, reason = ["train", "--size", "400", "--train-peak-gib", "28"], "scls_nonfinite_logits"
    elif what == "score_core_file":
        with open(core_file(w), "r+b") as f:
            f.seek(100)
            f.write(b"\x01\x02\x03")
        argv, reason = ["score-d2"], "scls_core_file_changed"
    else:
        real = xnet.scls_score_grid
        monkeypatch.setattr(xnet, "scls_score_grid", lambda *a, **k: real(*a, **k) + np.inf)
        argv, reason = ["score-d2"], "scls_scores_invalid"
    assert run(w, *argv) == 4
    holds = xrun.open_holds_of(section(w))  # P1-03: the stop record of this run is the one open driver hold
    assert [(h["step"], h["reason"]) for h in holds] == [(argv[0], reason)], holds
    _moved_after_stop(w, reason, argv[0], size)
    assert holds[0]["index"] == events(w).index(events(w, "stop")[-1])
    if what == "nonfinite":  # raised before the AUC, the checkpoint and the epoch record of epoch 1
        stop = events(w, "stop")[-1]
        assert (stop["tag"], stop["epoch"]) == ("400", 1) and events(w, "scls_epoch", tag="400") == []
        assert not (tmp_dir(w) / "x_scls_400_last.pt").exists() and "scls_400" not in section(w)
    # the stop is an open hold: the refusal names it. Exit 2 alone does not prove it for "nonfinite", where the
    # scls_400 start event is written before the stop, so 'the training of model 400 started and did not
    # finish' would also refuse (review of B3, minor finding 1).
    capsys.readouterr()
    assert run(w, *argv) == 2
    out = capsys.readouterr()
    want = f"1 open driver hold(s) (event {holds[0]['index']}: {reason}"  # a scene, if any, follows the reason
    assert want in out.out + out.err, out.out + out.err
    assert xrun.open_holds_of(section(w)) == holds  # the refusal writes nothing and releases nothing


@pytest.mark.parametrize("how", ["crash", "kill"])
def test_second_crash_moves_the_core_file_and_the_checkpoint_to_the_trash(sworlds, tmp_path, monkeypatch, how):
    """F3: on second_crash the checkpoint (the partial weights, B14) and the core file go to the Trash, each with an
    scls_cleanup event (cause stop)."""
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch, crash="always" if how == "crash" else "kill")
    size, ck = core_file(w).stat().st_size, tmp_dir(w) / "x_scls_800_last.pt"
    if how == "kill":
        with pytest.raises(xd.HardKill):
            run(w, "resume")
        assert core_file(w).is_file() and ck.is_file()  # a hard kill leaves both for the next resume
        point(monkeypatch, w, sworlds["names"])
    assert run(w, "resume") == 4
    _moved_after_stop(w, "second_crash", "resume", size)
    ckc = events(w, "scls_cleanup", what="checkpoint", cause="stop")
    assert len(ckc) == 1 and ckc[0]["file"] == ck.name and (w.phase1 / ckc[0]["moved_to"]).is_file()
    assert ckc[0]["stop_reason"] == "second_crash" and not ck.exists()
    assert events(w, "stop")[-1]["moved"][0]["moved_to"] == ckc[0]["moved_to"]


def test_a_pause_a_crash_and_a_refusal_keep_the_core_file_and_the_checkpoint(sworlds, tmp_path, monkeypatch):
    """F3: exit 3 (a disk pause, or a crash that leaves the resume possible) keeps the core file and the checkpoint;
    an exit 2 refusal touches nothing."""
    c = sworlds["crashed"]
    assert core_file(c).is_file() and (tmp_dir(c) / "x_scls_800_last.pt").is_file()  # the first crash (exit 3)
    assert events(c, "scls_cleanup") == []
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch)
    files = {p.name: p.read_bytes() for p in tmp_dir(w).iterdir()}
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 62 * GiB)
    assert run(w, "resume") == 3 and events(w, "disk_pause")[-1]["guard"] == "start"
    monkeypatch.setattr(xrun, "FREE_DISK_READER", lambda p: 500 * GiB)
    before = w.log.read_bytes()
    assert run(w, "train", "--size", "400", "--train-peak-gib", "1") == 2  # the interrupted run waits for resume
    assert run(w, "score-d2") == 2 and w.log.read_bytes() == before
    assert {p.name: p.read_bytes() for p in tmp_dir(w).iterdir()} == files and events(w, "scls_cleanup") == []


@pytest.mark.parametrize("where", ["score-d2", "second_crash"])
def test_a_failed_cleanup_never_masks_the_stop(sworlds, tmp_path, monkeypatch, where):
    """F3: when the move to the Trash fails, the run still exits 4 with the original stop; the failed cleanup is
    logged (scls_cleanup, what cleanup_failed) and the core file stays in place (it is still the file of its store
    record)."""
    w, _ = _copy(sworlds, "trained" if where == "score-d2" else "crashed", tmp_path, monkeypatch,
                 crash="always" if where == "second_crash" else None)
    if where == "score-d2":
        with open(core_file(w), "r+b") as f:
            f.seek(100)
            f.write(b"\x01\x02\x03")
    data = core_file(w).read_bytes()
    n_internal = len(events(w, "internal_error"))

    def no_trash(path, *, label, trash=None):
        raise OSError("synthetic: the Trash cannot be written")

    monkeypatch.setattr(xrun, "move_to_trash", no_trash)
    assert run(w, "score-d2" if where == "score-d2" else "resume") == 4
    reason = "scls_core_file_changed" if where == "score-d2" else "second_crash"
    stop = events(w, "stop")[-1]
    assert stop["reason"] == reason and len(events(w, "internal_error")) == n_internal
    assert [x["what"] for x in stop["cleanup"]] == ["cleanup_failed"] * len(stop["cleanup"]) and stop["cleanup"]
    failed = events(w, "scls_cleanup", what="cleanup_failed")
    targets = [f["target"] for f in failed]
    assert "core_file" in targets and all("synthetic" in f["error"] for f in failed)
    assert where == "score-d2" or "checkpoint" in targets
    assert core_file(w).read_bytes() == data and events(w, "scls_cleanup", what="core_file", cause="stop") == []
    assert xphase1.core_file_event(section(w)["events"]) is not None


def _no_trash(path, *, label, trash=None):
    raise OSError("synthetic: the Trash cannot be written")


@pytest.mark.parametrize("how", ["stop", "stop_no_trash", "pause", "pause_no_trash"])
def test_an_interrupted_core_build_moves_the_partial_file_and_a_failed_move_never_masks_it(sworlds, tmp_path,
                                                                                         monkeypatch, how):
    """B6 and F3 (fixer round 1 of R2c): a stop or a disk pause while the temporary core file is being built (here
    in the decode of the second scene; --train-peak-gib 28 starts the file at unit 0). The partial file has no
    store record and is never reopened, so CoreStoreBuilder.abort moves it to the Trash on every exit, exit 3
    included (scls_cleanup, what partial_core_file; after a stop with cause stop, listed in the stop record).
    When that move fails the run still ends with the original stop (exit 4) or pause (exit 3), never an internal
    error: the failure is an scls_cleanup event (what cleanup_failed, target partial_core_file) and the partial
    file stays, so the next train refuses it as a core file without a store record."""
    w, _ = _copy(sworlds, "ready", tmp_path, monkeypatch)
    real, real_move = x_crops._decode, xrun.move_to_trash
    seen = []

    def dec(ctx, s):
        seen.append(s["scene"])
        if len(seen) == 2:
            if how.startswith("pause"):
                raise xrun.DiskPause(guard="pre_write", step="scls_800", free=1, planned=2, required=3)
            x_scls._stop(f"{s['scene']}: synthetic decode stop", "decode_changed", s["scene"])
        return real(ctx, s)

    monkeypatch.setattr(x_crops, "_decode", dec)
    if how.endswith("no_trash"):
        monkeypatch.setattr(xrun, "move_to_trash", _no_trash)
    rc = run(w, "train", "--size", "800", "--train-peak-gib", "28")
    assert rc == (4 if how.startswith("stop") else 3) and events(w, "internal_error") == []
    assert events(w, "scls_core_store") == [] and events(w, "scls_800", event="start") == []
    part = events(w, "scls_cleanup", what="partial_core_file")
    failed = events(w, "scls_cleanup", what="cleanup_failed", target="partial_core_file")
    if how.endswith("no_trash"):
        assert part == [] and len(failed) == 1 and "synthetic" in failed[0]["error"]
        assert core_file(w).is_file()
    else:
        assert failed == [] and len(part) == 1 and part[0]["moved_to"].startswith("Trash/")
        assert (w.phase1 / part[0]["moved_to"]).is_file() and not core_file(w).exists()
    if how.startswith("stop"):
        stop = events(w, "stop")[-1]
        assert stop["reason"] == "decode_changed" and stop["step"] == "train"
        assert (part or failed)[0]["cause"] == "stop" and (part or failed)[0]["stop_reason"] == "decode_changed"
        assert [x["what"] for x in stop["cleanup"]] == [x["what"] for x in events(w, "scls_cleanup", cause="stop")]
        assert stop["cleanup"][0]["what"] == ("cleanup_failed" if failed else "partial_core_file")
        if failed:  # the after-stop cleanup tried the same file again and failed again: logged, never raised
            assert [x.get("target") for x in stop["cleanup"]] == ["partial_core_file", "core_file"]
    else:
        assert events(w, "stop") == [] and events(w, "disk_pause")[-1]["step"] == "scls_800"
        assert failed[0]["cause"] == "interrupted_build" if failed else "cause" not in part[0]
    if how == "pause_no_trash":  # (never monkeypatch.undo(): it would also undo the conftest rails)
        monkeypatch.setattr(x_crops, "_decode", real)
        monkeypatch.setattr(xrun, "move_to_trash", real_move)
        before = w.log.read_bytes()
        assert run(w, "train", "--size", "800", "--train-peak-gib", "28") == 2  # an orphan core file refuses
        assert w.log.read_bytes() == before and core_file(w).is_file()


def test_the_stop_cleanup_runs_inside_the_network_guard_and_a_refused_path_never_masks_the_stop(sworlds, one,
                                                                                                tmp_path,
                                                                                                monkeypatch):
    """F3 (fixer round 1 of R2c): the cleanup after a stop runs inside xnet.network_guard; a refused path while it
    looks for the core file (here DataAccessRefused) is logged as cleanup_failed and never replaces the stop
    (exit 4, the stop record written with the failed cleanup)."""
    w = one.copy(tmp_path / "a")
    point(monkeypatch, w, sworlds["names"])
    (weights_dir(w) / sworlds["bb"]["g"]).write_bytes(b"changed")
    seen = []
    real = xrun.move_to_trash

    def spy(path, *, label, trash=None):
        seen.append((label, xnet.guard_active()))
        return real(path, label=label, trash=trash)

    with monkeypatch.context() as m:  # never monkeypatch.undo(): it would also undo the conftest rails
        m.setattr(xrun, "move_to_trash", spy)
        assert run(w, "train", "--size", "400", "--train-peak-gib", "28") == 4
    assert seen == [("scls_cores", True)] and not core_file(w).exists()
    w2 = one.copy(tmp_path / "b")
    point(monkeypatch, w2, sworlds["names"])
    (weights_dir(w2) / sworlds["bb"]["g"]).write_bytes(b"changed")
    flag = {"on": False}
    real_path, real_model = xnet.core_file_path, x_scls._model

    def core_path(root=None):
        if flag["on"]:
            raise xroot.DataAccessRefused("synthetic: a refused path")
        return real_path(root)

    def model(c11):
        flag["on"] = True  # the stop of the changed backbone copy follows at once
        return real_model(c11)

    with monkeypatch.context() as m:
        m.setattr(xnet, "core_file_path", core_path)
        m.setattr(x_scls, "_model", model)
        assert run(w2, "train", "--size", "400", "--train-peak-gib", "28") == 4
    stop = events(w2, "stop")[-1]
    failed = events(w2, "scls_cleanup", what="cleanup_failed")
    assert stop["reason"] == "scls_backbone_changed" and len(failed) == 1 and "DataAccessRefused" in failed[0]["error"]
    assert stop["cleanup"] == [{"what": "cleanup_failed", "target": "core_file", "file": xnet.CORE_FILE_NAME,
                                "error": failed[0]["error"]}]
    assert core_file(w2).is_file() and events(w2, "internal_error") == []


def test_after_the_release_resume_rebuilds_the_core_file_and_the_cores_check_accepts_it(sworlds, tmp_path,
                                                                                        monkeypatch):
    """F3: a stop in resume before the infra_restart record (the backbone copy changed) moves the core file to the
    Trash and keeps the checkpoint; after the author's release the resume rebuilds the core file from the decoded
    scenes, its cores SHA-256 equals the start event's (scls_cores_changed does not fire) and the model ends with
    the weights of an uninterrupted run."""
    w, _ = _copy(sworlds, "crashed", tmp_path, monkeypatch)
    bb = sworlds["bb"]
    size = core_file(w).stat().st_size
    start = events(w, "scls_800", event="start")[0]
    (weights_dir(w) / bb["g"]).write_bytes(b"changed")
    assert run(w, "resume") == 4
    _moved_after_stop(w, "scls_backbone_changed", "resume", size)
    assert (tmp_dir(w) / "x_scls_800_last.pt").is_file() and events(w, "infra_restart") == []
    (weights_dir(w) / bb["g"]).write_bytes(bb["gdata"])
    idx = len(section(w)["events"]) - 1
    assert events(w)[idx]["kind"] == "stop"
    assert p1.run(w, "release", "--stop-index", str(idx), "--reason", "backbone copy restored (synthetic)",
                  "--fix", "DEVIATIONS entry 99") == 0
    assert run(w, "resume") == 0
    rebuilt = events(w, "scls_core_store")[-1]
    assert rebuilt["reopened"] is False and rebuilt["choice"] == "file"
    assert rebuilt["cores_sha256"] == start["store"]["cores_sha256"] == xrun.sha256_file(core_file(w))
    rec = section(w)["scls_800"]
    assert rec["resumed"] is True and rec["core_store"]["cores_sha256"] == start["store"]["cores_sha256"]
    t = sworlds["trained"]
    assert same_state(weights_dir(w) / "x_scls_800.pt", weights_dir(t) / "x_scls_800.pt")


# ------------------------------------------------------------------ rails


def test_nothing_is_written_outside_the_temporary_roots_and_no_download_or_runs_folder(sworlds, tmp_path, monkeypatch):
    """c11 and a training run with the temporary core file, then score-d2 on a copy of the trained snapshot (P1-20
    order), under a spy on every write call: nothing outside this test's folder, no runs folder, no hub or
    download helper asked."""
    import torchvision.models._api as tv_api
    w, state = _copy(sworlds, "chain", tmp_path, monkeypatch)
    allowed = os.path.realpath(str(tmp_path))
    hits: List[tuple] = []
    asked: List[str] = []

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

    def refuse(name):
        def f(*a, **k):
            asked.append(name)
            raise AssertionError(f"{name} called")
        return f

    for owner, attr in ((torch.hub, "load_state_dict_from_url"), (torch.hub, "download_url_to_file"),
                        (torch.hub, "load"), (torch.hub, "get_dir"), (tv_api.WeightsEnum, "get_state_dict")):
        monkeypatch.setattr(owner, attr, refuse(attr))
    assert run(w, "c11", "--source", str(sworlds["bb"]["folder"])) == 0
    assert run(w, "train", "--half", "--train-peak-gib", "28") == 0
    assert core_file(w).is_file()
    t = sworlds["trained"].copy(tmp_path / "t")  # P1-20 order: score-d2 after the three models (a trained copy)
    point(monkeypatch, t, sworlds["names"])
    assert run(t, "score-d2") == 0
    assert hits == [] and asked == []
    assert not (PROJECT / "runs").exists() and not (Path.home() / "runs").exists()
    assert not list(w.base.rglob("runs")) and not list(t.base.rglob("runs")) and not core_file(t).exists()


def test_the_script_source_holds_no_link_no_path_and_no_parallel_loop():
    src = (PROJECT / "scripts" / "x_scls.py").read_text(encoding="utf-8")
    assert "://" not in src and "www." not in src and "/Users" not in src and ".cache/" not in src
    assert src.isascii() and "\u2013" not in src and "\u2014" not in src
    for word in ("ThreadPoolExecutor", "ProcessPool", "multiprocessing", "concurrent.futures", "pickle.load",
                 "torch.load", "import torch", "torch.hub", "load_state_dict_from_url", "download_url"):
        assert word not in src, word
    tree = ast.parse(src)
    top = {n.names[0].name for n in tree.body if isinstance(n, ast.Import)}
    assert "torch" not in top and "torchvision" not in top
    assert p1._has_entry_point(tree) and p1._first_guard_from_main(tree)
    assert x_scls.PATH_ARGUMENTS == ("root", "source")
    assert x_scls.weights_rel("half") == "weights/x_scls_half.pt"
    assert x_scls.auc_rel("800") == "weights/x_scls_800_auc.json"
    assert x_scls.CORE_FILE_REL == "cache/xview3_scls_tmp/x_scls_cores.u8"


def test_the_driver_hook_defaults_are_the_rule_values():
    """Every test replaces the hooks, so their defaults are pinned from the source (mutation review F04, fixer round
    1): the s4 spec, the 10 percent validation share of B1, the MPS device and the two released file names."""
    tree = ast.parse((PROJECT / "scripts" / "x_scls.py").read_text(encoding="utf-8"))
    vals = {}
    for n in tree.body:
        targets = [n.target] if isinstance(n, ast.AnnAssign) else n.targets if isinstance(n, ast.Assign) else []
        for t in targets:
            if isinstance(t, ast.Name):
                vals[t.id] = ast.unparse(n.value)
    assert vals["SPEC"] == "xnet.scls_spec" and vals["SCLS_VAL_SHARE"] == "rule_v3.CLS_VAL_SHARE"
    assert vals["DEVICE"] == "xnet.DEFAULT_DEVICE" and xnet.DEFAULT_DEVICE == "mps"
    assert vals["CHECKPOINT_NAMES"] == "(rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT)"
    assert (rule_v3.CLS_CHECKPOINT, rule_v3.CLS_FALLBACK_CHECKPOINT) == ("googlenet-1378be20.pth",
                                                                         "resnet50-0676ba61.pth")
    assert rule_v3.CLS_VAL_SHARE == 0.10 and vals["MODEL_LOADER"] == vals["WEIGHTS_LOADER"] == "None"


def test_this_file_is_a_required_gate_test_file():
    rel = "tests/test_x_scls_script.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))
