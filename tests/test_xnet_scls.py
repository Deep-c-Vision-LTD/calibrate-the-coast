"""S-CLS part of sarscreen.xnet (code round R2b of xview3_dev/PHASE1_PLAN.md, P1-05, library part).

Rule version 4.0 (ANALYSIS_RULE_v4.md section 4 S-CLS, 7.1 input mapping, 14 C11, 15 seeds and caches) and the
author answers B1 to B6, B14 and B17 of 8 Dec 2026 (22:15Z), with critique entries R5, R6, M4 and m17 of the plan:
the backbone and its C11 fallback, the input of B5, the core stores of B6, the label and split of B1 and R5,
the sampler of B2, the dihedral augmentation of B3, the AUC selection of B4, the per-epoch checkpoint and the
resume of B14, the per-epoch disk and swap reading of A11 and the D2 score grid.

Synthetic data and temporary folders only, CPU only (device "cpu" in every call), no network. Real torchvision
GoogLeNet and ResNet-50 are built with weights=None for the build, load and output-shape tests only; their
torchvision-format state dicts are written by this file into a temporary folder under names whose 8-hex prefix
equals their own SHA-256 prefix. No released checkpoint and no hub folder is named, listed or opened: the hub
helpers are replaced by refusing stand-ins to prove the code never asks for them. Training, resume, sampler and
selection tests use tiny stand-in models on a handful of synthetic units.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from sarscreen import rule_v3, xdetect, xlabels, xnet, xroot, xrun
from sarscreen.xtypes import SceneGeometry

GiB = xrun.GiB
CPU = "cpu"
GT = (500000.0, 10.0, 0.0, 4800000.0, 0.0, -10.0)


# ------------------------------------------------------------------ helpers


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _named(folder: Path, stem: str, data: bytes) -> str:
    """Write ``data`` as <stem>-<its own 8-hex SHA-256 prefix>.pth; returns the name."""
    name = f"{stem}-{_sha(data)[:8]}.pth"
    (folder / name).write_bytes(data)
    return name


def _state_bytes(state) -> bytes:
    import io
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def _cores(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(n, 800, 800, 3), dtype=np.uint8)


def _planes(H: int, W: int, seed: int, ships=()):
    """Float32 dB planes: noisy sea, bright 5 x 5 targets at ``ships`` (row, col), an invalid corner."""
    rng = np.random.default_rng(seed)
    vv = (-20.0 + rng.normal(0.0, 1.5, (H, W))).astype(np.float32)
    vh = (-27.0 + rng.normal(0.0, 1.5, (H, W))).astype(np.float32)
    for r, c in ships:
        vv[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = -3.0
        vh[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = -10.0
    vv[:40, :60] = np.nan
    vh[:40, :60] = np.nan
    return vv, vh


def _scene_labels(sid: str, H: int, W: int, vv: np.ndarray, um: np.ndarray, rows, cols, **kw):
    import _xsynth as xs
    g = SceneGeometry(scene_id=sid, split="validation", H=H, W=W, geotransform=GT, epsg=xs.EPSG)
    df = xs.label_rows(sid, list(rows), list(cols), latlon=False, **kw)
    df["file_row"] = np.arange(len(df), dtype=np.int64)
    return xlabels.scene_labels(df, g, vv, um)


class World:
    """A small synthetic D: scenes of 1,600 x 1,600 px (2 x 2 cells), a ship in some cells, a non-unit cell in
    the last scene; the planes, the units and the stores built from them."""

    def __init__(self, tmp: Path, n_scenes: int = 4, size: int = 1600, ship_cells=None):
        self.tmp = tmp
        self.ids = [f"scene{k}" for k in range(n_scenes)]
        self.planes, scenes = [], []
        for k, sid in enumerate(self.ids):
            R = C = size // 800
            um = np.ones((R, C), bool)
            if k == n_scenes - 1:
                um[R - 1, C - 1] = False
            cells = ship_cells[k] if ship_cells is not None else [(1, 1), (2, 2)] if k % 2 == 0 else [(1, 2)]
            cells = [(r, c) for r, c in cells if um[r - 1, c - 1]]
            ships = [(800 * (r - 1) + 400, 800 * (c - 1) + 400) for r, c in cells]
            vv, vh = _planes(size, size, seed=10 + k, ships=ships)
            lab = _scene_labels(sid, size, size, vv, um, [s[0] for s in ships], [s[1] for s in ships])
            self.planes.append((vv, vh))
            scenes.append((sid, um, lab))
        self.units = xnet.scls_units(scenes)

    def store(self, *, limit_bytes=xnet.CORE_MEMORY_LIMIT_BYTES, peak_bytes=0, name="cores.u8"):
        b = xnet.CoreStoreBuilder(self.units, peak_bytes=peak_bytes, file_path=self.tmp / "scls_tmp" / name,
                                  limit_bytes=limit_bytes, disk_reader=lambda p: 500 * GiB)
        for k, (vv, vh) in enumerate(self.planes):
            b.add_scene(k, vv, vh)
        return b.finish()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return World(tmp_path_factory.mktemp("scls_world"))


@pytest.fixture(scope="module")
def mem_store(world):
    return world.store()


class Tiny(nn.Module):
    """A tiny presence classifier for (B, 3, S, S) inputs with dropout (the torch generator matters)."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(48, 1)
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            self.fc.weight.copy_(torch.from_numpy(rng.normal(0.0, 0.1, (1, 48)).astype(np.float32)))
            self.fc.bias.zero_()

    def forward(self, x):
        return self.fc(self.drop(torch.flatten(self.pool(x), 1)))


def _spec(tag: str = "400", **kw):
    return dataclasses.replace(xnet.scls_spec(tag), **{"epochs": 3, "batch": 4, **kw})


def _quiet():
    return {"device": CPU, "disk_reader": lambda p: 500 * GiB,
            "swap": lambda: {"swap_total_mib": 0.0, "swap_used_mib": 0.0, "swap_free_mib": 0.0}}


# ------------------------------------------------------------------ backbone files (rule s4, C11, B17)


@pytest.fixture(scope="module")
def backbones(tmp_path_factory):
    """torchvision-format state dicts (weights=None builders, init off where torchvision allows): GoogLeNet with
    its aux1 and aux2 heads, as the released file holds them, and ResNet-50; each under its own prefix name."""
    import torchvision
    folder = tmp_path_factory.mktemp("backbones")
    g = torchvision.models.googlenet(weights=None, aux_logits=True, transform_input=False, init_weights=False)
    g_sd = g.state_dict()
    assert any(k.startswith("aux1.") for k in g_sd) and any(k.startswith("aux2.") for k in g_sd)
    r_sd = torchvision.models.resnet50(weights=None).state_dict()
    gname = _named(folder, "googlenet", _state_bytes(g_sd))
    rname = _named(folder, "resnet50", _state_bytes(r_sd))
    return {"folder": folder, "g": gname, "r": rname, "g_sd": g_sd, "r_sd": r_sd}


def _folder_with(tmp: Path, bb, *, g=None, r=None) -> Path:
    """A folder holding hard links of the fixture files (g/r True), or the given bytes, or nothing (None)."""
    tmp.mkdir(parents=True, exist_ok=True)
    names = {}
    for key, val in (("g", g), ("r", r)):
        stem = "googlenet" if key == "g" else "resnet50"
        if val is True:
            os.link(bb["folder"] / bb[key], tmp / bb[key])
            names[key] = bb[key]
        elif isinstance(val, bytes):
            names[key] = _named(tmp, stem, val)
        elif isinstance(val, str):  # a name given explicitly: link the fixture file under it
            os.link(bb["folder"] / bb[key], tmp / val)
            names[key] = val
        else:
            names[key] = f"{stem}-00000000.pth"
    return tmp, (names["g"], names["r"])


def test_session_torch_home_is_temporary_and_the_hub_is_never_asked(backbones, monkeypatch, tmp_path):
    """tests/conftest.py sets TORCH_HOME to a session folder before torch is imported (string checks only, no
    listing); building and loading never asks torch.hub for its folder and never calls a download helper."""
    import torchvision.models._api as tv_api
    home = os.environ.get("TORCH_HOME", "")
    assert home and os.path.realpath(home).startswith(os.path.realpath(tempfile.gettempdir()) + os.sep)
    # string-only on the home side (os.path.abspath and normpath touch no file; the hub folder is never stat-ed)
    assert not os.path.realpath(home).startswith(os.path.normpath(os.path.abspath(Path.home() / ".cache")))
    asked = []

    def refuse(name):
        def f(*a, **k):
            asked.append(name)
            raise AssertionError(f"{name} called")
        return f

    for owner, attr in ((torch.hub, "get_dir"), (torch.hub, "load_state_dict_from_url"),
                        (torch.hub, "download_url_to_file"), (torch.hub, "load"),
                        (tv_api.WeightsEnum, "get_state_dict"), (tv_api, "load_state_dict_from_url")):
        monkeypatch.setattr(owner, attr, refuse(attr))
    built = xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))
    assert built.arch == "googlenet" and not built.c11
    m = xnet.load_backbone(backbones["folder"] / backbones["g"], "googlenet", sha256=built.sha256)
    assert asked == [] and isinstance(m, nn.Module)


def test_googlenet_with_aux_keys_loads_strictly_without_c11(backbones):
    built = xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))
    m = built.model
    assert built.arch == "googlenet" and built.c11 is False and built.googlenet_failure is None
    assert built.file == backbones["g"] and built.sha256 == _sha((backbones["folder"] / backbones["g"]).read_bytes())
    assert built.data == (backbones["folder"] / backbones["g"]).read_bytes()
    n_aux = sum(1 for k in backbones["g_sd"] if k.startswith(("aux1.", "aux2.")))
    assert built.dropped_aux_keys == n_aux > 0
    assert m.transform_input is False and m.aux_logits is False and m.aux1 is None and m.aux2 is None
    assert isinstance(m.fc, nn.Linear) and m.fc.out_features == 1 and m.fc.in_features == 1024
    sd = m.state_dict()
    for k in ("conv1.conv.weight", "inception5b.branch4.1.bn.running_var"):
        assert torch.equal(sd[k], backbones["g_sd"][k])
    assert not any(k.startswith(("aux1.", "aux2.")) for k in sd)
    # both files are hashed and prefix-checked (B17)
    for name in (backbones["g"], backbones["r"]):
        f = built.files[name]
        assert f["present"] and f["prefix_ok"] and f["sha256"] == _sha((backbones["folder"] / name).read_bytes())
    # the head is seeded: a second build gives the same head; transform_input really is off
    again = xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"])).model
    assert torch.equal(again.fc.weight, m.fc.weight) and torch.equal(again.fc.bias, m.fc.bias)
    x = torch.from_numpy(xnet.scls_input(_cores(1), 400)).to(CPU)
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m._forward(x)[0])
    facts = built.facts()
    json.dumps(facts)
    assert facts["arch"] == "googlenet" and "data" not in facts and "model" not in facts


@pytest.mark.parametrize("arch", ["googlenet", "resnet50"])
def test_output_shapes_at_800_and_400_px(backbones, tmp_path, arch):
    if arch == "googlenet":
        built = xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))
    else:
        folder, names = _folder_with(tmp_path / "f", backbones, g=None, r=True)
        built = xnet.build_scls(folder, names=names)
    assert built.arch == arch
    m = built.model.eval()
    with torch.no_grad():
        y800 = m(torch.from_numpy(xnet.scls_input(_cores(1), 800)).to(CPU))
        y400 = m(torch.from_numpy(xnet.scls_input(_cores(2), 400)).to(CPU))
    assert tuple(y800.shape) == (1, 1) and tuple(y400.shape) == (2, 1)
    assert y800.dtype == torch.float32 and torch.isfinite(y400).all()


def test_c11_only_when_the_googlenet_file_is_absent(backbones, tmp_path):
    """C11 scope (code round R2c, F2): only a GoogLeNet file absent from the source folder puts C11 in force;
    ResNet-50 is then loaded strictly with the same recipe and the failure reason is "googlenet_absent"."""
    folder, names = _folder_with(tmp_path / "f", backbones, g=None, r=True)
    built = xnet.build_scls(folder, names=names)
    assert built.arch == "resnet50" and built.c11 is True and built.file == names[1]
    assert built.googlenet_failure == {"reason": "googlenet_absent"} == {"reason": xnet.C11_REASON}
    assert built.model.fc.out_features == 1 and built.model.fc.in_features == 2048
    assert torch.equal(built.model.state_dict()["layer4.2.conv3.weight"], backbones["r_sd"]["layer4.2.conv3.weight"])
    assert built.files[names[0]]["present"] is False and built.files[names[1]]["prefix_ok"] is True
    assert built.facts()["googlenet_failure"] == {"reason": "googlenet_absent"}


@pytest.mark.parametrize("case", ["truncated", "wrong_keys", "not_a_state_dict", "extra_key"])
def test_a_genuine_googlenet_file_that_does_not_load_is_a_stop_not_c11(backbones, tmp_path, case):
    """F2 (B17, critique R6): a GoogLeNet file that is present and whose SHA-256 starts with the prefix of its name
    is the genuine release, so a failure of torch.load, of the state-dict check or of the strict load (an extra
    non-aux key included: never a silent load) can only be a code or environment error: the stop
    scls_genuine_backbone_failed, and ResNet-50 is never consulted."""
    if case == "truncated":
        g = (backbones["folder"] / backbones["g"]).read_bytes()[:4096]
    elif case == "wrong_keys":
        g = _state_bytes({"conv1.weight": torch.zeros(2, 2, device=CPU)})
    elif case == "not_a_state_dict":
        g = _state_bytes([torch.zeros(1, device=CPU)])
    else:
        g = _state_bytes(dict(backbones["g_sd"], **{"extra.weight": torch.zeros(1, device=CPU)}))
    folder, names = _folder_with(tmp_path / "f", backbones, g=g, r=True)
    assert _sha(g)[:8] == xnet.checkpoint_prefix(names[0])  # the name prefix matches: the genuine file
    with pytest.raises(xrun.RunStop) as e:
        xnet.build_scls(folder, names=names)
    f = e.value.record_fields
    assert f["reason"] == "scls_genuine_backbone_failed" == xnet.GENUINE_FAILED_STOP
    assert f["file"] == names[0] and f["sha256"] == _sha(g) and f["arch"] == "googlenet" and f["error"]
    assert f["files"][names[0]]["prefix_ok"] is True and f["files"][names[1]]["present"] is True
    if case == "extra_key":
        assert "extra.weight" in f["error"]
    assert xrun._bad_text(json.dumps(f)) is None


def test_a_corrupted_googlenet_file_under_its_release_name_is_the_prefix_stop(backbones, tmp_path):
    """F2: a corrupt copy kept under the release name no longer matches the prefix of its name: the B17 prefix stop
    (checked for both files before any load), never C11 and never the genuine-file stop."""
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / backbones["g"]).write_bytes((backbones["folder"] / backbones["g"]).read_bytes()[:4096])
    os.link(backbones["folder"] / backbones["r"], folder / backbones["r"])
    with pytest.raises(xrun.RunStop) as e:
        xnet.build_scls(folder, names=(backbones["g"], backbones["r"]))
    assert e.value.record_fields["reason"] == "scls_checkpoint_prefix"
    assert e.value.record_fields["file"] == backbones["g"]


@pytest.mark.parametrize("entry", ["dangling_link", "folder", "link_to_folder", "link_to_genuine"])
def test_a_googlenet_entry_that_is_not_a_regular_file_is_a_stop_never_c11(backbones, tmp_path, entry):
    """F2 (fixer round 1 of R2c): C11 is in force only when nothing at all lies under the GoogLeNet name. A folder
    or a link whose target is missing (or is a folder) under that name is the stop scls_googlenet_not_a_file
    (never C11, although the ResNet-50 file would load); a link to the genuine file loads GoogLeNet."""
    folder, names = _folder_with(tmp_path / "f", backbones, g=None, r=True)
    gname = backbones["g"]
    target = folder / gname
    if entry == "dangling_link":
        os.symlink(tmp_path / "nowhere.pth", target)
    elif entry == "folder":
        target.mkdir()
    elif entry == "link_to_folder":
        (tmp_path / "a_folder").mkdir()
        os.symlink(tmp_path / "a_folder", target)
    else:
        os.symlink(backbones["folder"] / gname, target)
    names = (gname, names[1])
    if entry == "link_to_genuine":
        built = xnet.build_scls(folder, names=names)
        assert built.arch == "googlenet" and built.c11 is False and built.googlenet_failure is None
        return
    with pytest.raises(xrun.RunStop) as e:
        xnet.build_scls(folder, names=names)
    f = e.value.record_fields
    assert f["reason"] == "scls_googlenet_not_a_file" == xnet.NOT_A_FILE_STOP
    assert f["file"] == gname and f["arch"] == "googlenet" and f["files"][gname]["present"] is False
    assert f["entry"] == ("folder" if entry == "folder" else "link")
    assert xrun._bad_text(json.dumps(f)) is None


@pytest.mark.parametrize("which", ["googlenet", "resnet50"])
def test_a_filename_prefix_mismatch_is_a_stop_not_c11(backbones, tmp_path, which):
    if which == "googlenet":
        folder, names = _folder_with(tmp_path / "f", backbones, g="googlenet-deadbeef.pth", r=True)
    else:  # GoogLeNet would load, but the other file is hashed too and its prefix is wrong
        folder, names = _folder_with(tmp_path / "f", backbones, g=True, r="resnet50-0badf00d.pth")
    with pytest.raises(xrun.RunStop) as e:
        xnet.build_scls(folder, names=names)
    assert e.value.record_fields["reason"] == "scls_checkpoint_prefix"
    assert e.value.record_fields["file"] == (names[0] if which == "googlenet" else names[1])


@pytest.mark.parametrize("g, r, reason", [
    (None, None, "scls_backbones_failed"), (None, b"broken resnet", "scls_backbones_failed"),
    (b"broken googlenet", b"broken resnet", "scls_genuine_backbone_failed"),
    (b"broken googlenet", None, "scls_genuine_backbone_failed")])
def test_backbone_stops_under_and_outside_c11(backbones, tmp_path, g, r, reason):
    """F2: under C11 (GoogLeNet absent) ResNet-50 must be present, prefix-matching and loadable, otherwise the stop
    scls_backbones_failed as before; a genuine GoogLeNet file that does not load is the new stop whatever the
    ResNet-50 file holds."""
    folder, names = _folder_with(tmp_path / "f", backbones, g=g, r=r)
    with pytest.raises(xrun.RunStop) as e:
        xnet.build_scls(folder, names=names)
    f = e.value.record_fields
    assert f["reason"] == reason
    if reason == "scls_backbones_failed":
        assert f["googlenet"] == {"reason": "googlenet_absent"}
        assert f["resnet50"]["reason"] == ("missing" if r is None else "load_failed")


@pytest.mark.parametrize("where", ["skeleton", "head", "memory", "memory_c11", "network_c11", "memory_present",
                                   "network_present"])
def test_a_code_error_around_the_strict_load_is_a_crash_never_c11(backbones, monkeypatch, tmp_path, where):
    """B17 and critique R6 (fixer round 1): an error while building the architecture or the head, or a MemoryError
    while reading, propagates and nothing is chosen; under C11 (R2c, F2: GoogLeNet absent) a MemoryError or a
    blocked network call while loading ResNet-50 propagates too (a crash, never the stop). Fixer round 1 of R2c:
    a MemoryError or a blocked network call while the PRESENT GoogLeNet file loads propagates although the
    ResNet-50 file would load (never C11, never a stop)."""
    if where in ("memory_c11", "network_c11"):
        folder, names = _folder_with(tmp_path / "f", backbones, g=None, r=True)
        exc = MemoryError() if where == "memory_c11" else xnet.NetworkBlocked("synthetic blocked call")
        monkeypatch.setattr(xnet, "_read_payload", lambda data: (_ for _ in ()).throw(exc))
        with pytest.raises(type(exc)):
            xnet.build_scls(folder, names=names)
        return
    if where in ("memory_present", "network_present"):
        gdata = (backbones["folder"] / backbones["g"]).read_bytes()
        exc = MemoryError() if where == "memory_present" else xnet.NetworkBlocked("synthetic blocked call")
        real_read = xnet._read_payload
        reads = []

        def read(data):
            reads.append(data == gdata)
            if data == gdata:
                raise exc
            return real_read(data)

        monkeypatch.setattr(xnet, "_read_payload", read)
        with pytest.raises(type(exc)):
            xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))
        assert reads == [True]  # the ResNet-50 file was never loaded
        return
    if where == "skeleton":
        real = xnet._skeleton
        monkeypatch.setattr(xnet, "_skeleton", lambda arch, *, classes: (_ for _ in ()).throw(TypeError("code"))
                            if arch == "googlenet" else real(arch, classes=classes))
        err = TypeError
    elif where == "head":
        real_head = xnet._seeded_head
        monkeypatch.setattr(xnet, "_seeded_head", lambda n, seed: (_ for _ in ()).throw(TypeError("code"))
                            if n == 1024 else real_head(n, seed))
        err = TypeError
    else:
        monkeypatch.setattr(xnet, "_read_payload", lambda data: (_ for _ in ()).throw(MemoryError()))
        err = MemoryError
    with pytest.raises(err):
        xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))


def test_names_must_follow_the_prefix_pattern(backbones):
    assert xnet.checkpoint_prefix(rule_v3.CLS_CHECKPOINT) == "1378be20"
    assert xnet.checkpoint_prefix(rule_v3.CLS_FALLBACK_CHECKPOINT) == "0676ba61"
    for bad in ("googlenet.pth", "googlenet-1378BE20.pth", "googlenet-1378be2.pth", "x/googlenet-1378be20.pth"):
        with pytest.raises(ValueError):
            xnet.checkpoint_prefix(bad)
    with pytest.raises(ValueError):  # the primary must be a GoogLeNet file and the fallback a ResNet-50 file
        xnet.build_scls(backbones["folder"], names=(backbones["r"], backbones["g"]))


def test_load_backbone_checks_the_recorded_sha256_and_rebuilds_the_same_model(backbones):
    built = xnet.build_scls(backbones["folder"], names=(backbones["g"], backbones["r"]))
    m = xnet.load_backbone(backbones["folder"] / backbones["g"], "googlenet", sha256=built.sha256)
    a, b = m.state_dict(), built.model.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(xrun.RunStop) as e:
        xnet.load_backbone(backbones["folder"] / backbones["g"], "googlenet", sha256="0" * 64)
    assert e.value.record_fields["reason"] == "scls_backbone_changed"


def test_trained_weights_round_trip_strictly_into_their_architecture(tmp_path):
    sd = xnet.new_scls_model("googlenet").state_dict()
    data = xnet.weights_bytes(sd, arch="googlenet", tag="half", size=800, meta={"best_epoch": 3,
                                                                                  "split_scenes": ["scene0"]})
    p = tmp_path / "x_scls_half.pt"
    p.write_bytes(data)
    w = xnet.load_scls_weights(p, sha256=_sha(data))
    assert w.arch == "googlenet" and w.tag == "half" and w.size == 800 and w.sha256 == _sha(data)
    assert w.meta["best_epoch"] == 3 and w.model.transform_input is False and w.model.fc.out_features == 1
    got = w.model.state_dict()
    assert all(torch.equal(got[k], sd[k]) for k in sd)
    with pytest.raises(xnet.WeightsMismatch):
        xnet.load_scls_weights(p, sha256="0" * 64)
    extra = dict(sd)
    extra["aux1.fc2.bias"] = torch.zeros(1, device=CPU)  # not strict-loadable into the architecture
    q = tmp_path / "x_scls_800.pt"
    q.write_bytes(xnet.weights_bytes(extra, arch="googlenet", tag="800", size=800, meta={}))
    with pytest.raises(RuntimeError):
        xnet.load_scls_weights(q, sha256=_sha(q.read_bytes()))


# ------------------------------------------------------------------ input (s4, s7.1, B5) and augmentation (B3)


def test_scls_input_scales_resizes_the_float_image_and_normalises():
    c = _cores(2, seed=3)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    assert np.array_equal(xnet.IMAGENET_MEAN, mean) and np.array_equal(xnet.IMAGENET_STD, std)
    from sarscreen import screens  # version 2.0 constants (read only)
    assert np.array_equal(screens.IMAGENET_MEAN, mean) and np.array_equal(screens.IMAGENET_STD, std)
    x800 = xnet.scls_input(c, 800)
    want = ((c.astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2)
    assert x800.dtype == np.float32 and x800.shape == (2, 3, 800, 800) and np.array_equal(x800, want)
    x400 = xnet.scls_input(c, 400)
    f = [cv2.resize(img.astype(np.float32) / 255.0, (400, 400), interpolation=cv2.INTER_AREA) for img in c]
    want4 = ((np.stack(f) - mean) / std).transpose(0, 3, 1, 2)
    assert x400.shape == (2, 3, 400, 400) and np.array_equal(x400, want4)
    # B5: resizing the uint8 image first would round the area means; the float path does not
    u8 = np.stack([cv2.resize(img, (400, 400), interpolation=cv2.INTER_AREA) for img in c])
    assert not np.array_equal(x400, ((u8.astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2))
    assert np.array_equal(xnet.scls_input(c[0], 800), x800[:1])
    for bad in (c.astype(np.int16), c[:, :799], c[..., :2]):
        with pytest.raises(ValueError):
            xnet.scls_input(bad, 800)
    with pytest.raises(ValueError):
        xnet.scls_input(c, 600)


def test_the_eight_dihedral_transforms():
    a = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    outs = [xnet.dihedral(a, t) for t in range(8)]
    assert len(xnet.DIHEDRAL) == 8 and np.array_equal(outs[0], a)
    assert len({o.tobytes() for o in outs}) == 8
    assert all(o.flags["C_CONTIGUOUS"] and o.shape == a.shape and o.dtype == a.dtype for o in outs)
    keys = {o.tobytes() for o in outs}
    for t in range(8):  # closed under composition: a group of order 8
        for s in range(8):
            assert xnet.dihedral(outs[t], s).tobytes() in keys
    want = {np.rot90(np.flip(a, 1) if f else a, k, axes=(0, 1)).tobytes() for f in (0, 1) for k in range(4)}
    assert keys == want
    with pytest.raises(ValueError):
        xnet.dihedral(a, 8)


# ------------------------------------------------------------------ label (s4, critique R5) and split (B1)


def test_the_label_comes_from_the_primary_ship_counts_with_label_errors_excluded():
    H = W = 2400
    vv = np.full((H, W), -20.0, np.float32)
    vv[1700:1720, 100:120] = np.nan  # an invalid pixel area in cell (3, 1)
    um = np.ones((3, 3), bool)
    um[0, 2] = False
    rows = [100, 900, 1000, 900, 1710, 100, 1800, 1801, 1900]
    cols = [100, 900, 1700, 100, 110, 1700, 1800, 1801, 900]
    conf = ["HIGH", "MEDIUM", "HIGH", "LOW", "HIGH", "HIGH", "HIGH", "HIGH", "HIGH"]
    vessel = ["True", "", "False", "True", "True", "True", "True", "True", "False"]
    lab = _scene_labels("s", H, W, vv, um, rows, cols, confidence=conf, is_vessel=vessel)
    assert list(lab.error) == [0, 0, 0, 0, 3, 4, 0, 0, 0]
    units = xnet.scls_units([("s", um, lab)])
    cells = list(zip(units.r.tolist(), units.c.tolist()))
    assert cells == [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]  # row-major, no (1, 3)
    got = dict(zip(cells, units.label.tolist()))
    # (1, 1) HIGH vessel; (2, 2) MEDIUM with is_vessel missing; (3, 3) two HIGH vessels
    assert {k for k, v in got.items() if v} == {(1, 1), (2, 2), (3, 3)}
    assert dict(zip(cells, units.n_ships.tolist()))[(3, 3)] == 2
    # (2, 3) holds only a non-vessel object, (2, 1) only a LOW vessel, (3, 1) only an error row on an invalid
    # pixel, (3, 2) a non-vessel object: none is ship-bearing (an "object" or "any" label would differ)
    assert got[(2, 3)] == got[(2, 1)] == got[(3, 1)] == got[(3, 2)] == 0
    assert lab.counts["object"][1, 2] == 1 and lab.counts["any"][1, 0] == 1
    assert units.label.dtype == np.uint8 and units.scenes == ("s",) and units.shapes == ((3, 3),)
    bad = dataclasses.replace(lab, counts={**lab.counts, "ship": lab.counts["object"]})
    with pytest.raises(ValueError):  # counts that disagree with the ship rows are refused
        xnet.scls_units([("s", um, bad)])


def _units(strata):
    """SclsUnits with strata = {scene index: (n label 0, n label 1)}, labels interleaved in canonical order."""
    scenes, shapes, sc, rr, cc, ns = [], [], [], [], [], []
    for k, (n0, n1) in enumerate(strata):
        n = n0 + n1
        C = 10
        R = max(1, -(-n // C))
        scenes.append(f"s{k}")
        shapes.append((R, C))
        lab = np.array([1] * n1 + [0] * n0)
        np.random.default_rng(100 + k).shuffle(lab)
        for i in range(n):
            sc.append(k)
            rr.append(1 + i // C)
            cc.append(1 + i % C)
            ns.append(int(lab[i]))
    return xnet.SclsUnits.from_arrays(scenes, shapes, np.array(sc), np.array(rr), np.array(cc), np.array(ns))


def test_split_is_half_up_per_stratum_reproducible_with_the_realised_share():
    u = _units([(5, 15), (25, 0), (0, 3), (14, 6)])
    sp = xnet.scls_split(u)
    assert sp.role == "full" and sp.scenes == u.scenes and sp.seed == 0 and sp.share == rule_v3.CLS_VAL_SHARE
    want_n = {("s0", 0): 1, ("s0", 1): 2, ("s1", 0): 3, ("s1", 1): 0, ("s2", 0): 0, ("s2", 1): 0,
              ("s3", 0): 1, ("s3", 1): 1}
    got = {(s["scene"], s["label"]): s["n_val"] for s in sp.strata}
    assert got == want_n and all(s["n_val"] == (s["n"] + 5) // 10 for s in sp.strata)
    assert [(s["scene"], s["label"]) for s in sp.strata] == [(f"s{k}", y) for k in range(4) for y in (0, 1)]
    s0 = sp.strata[0]
    assert s0["share_realised"] == round(1 / 5, 6) and s0["share_exact"] == "1/5"
    assert sp.strata[3]["share_realised"] is None and sp.strata[3]["share_exact"] == "0/0"
    assert sp.strata[5]["share_realised"] == 0.0 and sp.strata[5]["share_exact"] == "0/3"  # Python round: 0 too
    # the reference draw: one default_rng(0), strata in (scene, label) order, one permutation each
    rng = np.random.default_rng(0)
    ref = []
    for k in range(4):
        for y in (0, 1):
            pos = np.flatnonzero((u.scene == k) & (u.label == y))
            perm = rng.permutation(len(pos))
            ref += pos[perm[:(len(pos) + 5) // 10]].tolist()
    assert sp.val.tolist() == sorted(ref)
    assert not set(sp.val.tolist()) & set(sp.train.tolist())
    assert sorted(sp.val.tolist() + sp.train.tolist()) == list(range(u.n))
    again = xnet.scls_split(u)
    assert np.array_equal(again.val, sp.val) and again.sha256 == sp.sha256
    facts = sp.facts()
    json.dumps(facts)
    assert facts["n_val"] == len(sp.val) and facts["n_train"] == len(sp.train) and facts["sha256"] == sp.sha256


def test_one_split_for_800_and_400_and_the_half_split_on_d1_only(world, mem_store):
    full = xnet.scls_split(world.units, share=0.5)
    half = xnet.scls_split(world.units, half=True, d1_size=2, share=0.5)
    assert half.role == "half" and half.scenes == tuple(world.ids[:2])
    d1 = np.flatnonzero(world.units.scene < 2)
    assert set(half.train.tolist()) | set(half.val.tolist()) == set(d1.tolist())
    rng = np.random.default_rng(0)  # the half split draws on D1 alone with its own generator
    ref = []
    for k in range(2):
        for y in (0, 1):
            pos = np.flatnonzero((world.units.scene == k) & (world.units.label == y))
            ref += pos[rng.permutation(len(pos))[:int(np.floor(0.5 * len(pos) + 0.5))]].tolist()
    assert half.val.tolist() == sorted(ref)
    kw = _quiet()
    r8 = xnet.train_scls(_spec("800", epochs=1), Tiny(), mem_store, world.units, full,
                         checkpoint_path=world.tmp / "c800.pt", **kw)
    r4 = xnet.train_scls(_spec("400", epochs=1), Tiny(), mem_store, world.units, full,
                         checkpoint_path=world.tmp / "c400.pt", **kw)
    assert r8.split_sha256 == r4.split_sha256 == full.sha256 and r8.n_val == r4.n_val == len(full.val)
    with pytest.raises(xrun.RunRefused):  # the 400 px model never runs on a split of its own kind
        xnet.train_scls(_spec("400", epochs=1), Tiny(), mem_store, world.units, half,
                        checkpoint_path=world.tmp / "x.pt", **kw)
    with pytest.raises(xrun.RunRefused):
        xnet.train_scls(_spec("half", epochs=1), Tiny(), mem_store, world.units, full,
                        checkpoint_path=world.tmp / "y.pt", **kw)
    with pytest.raises(ValueError):  # D2 must not be empty
        xnet.scls_split(world.units, half=True, d1_size=4)


# ------------------------------------------------------------------ sampler (B2) and selection (B4)


def test_sampler_is_class_balanced_with_replacement_and_epoch_length_n():
    labels = np.array([0] * 90 + [1] * 10, dtype=np.uint8)
    w = xnet.sampler_weights(labels)
    assert np.isclose(w.sum(), 1.0) and np.allclose(w[:90], 1 / 180) and np.allclose(w[90:], 1 / 20)
    rng = np.random.default_rng(0)
    idx, tf = xnet.epoch_draws(rng, labels)
    ref = np.random.default_rng(0)
    assert np.array_equal(idx, ref.choice(100, size=100, replace=True, p=w))
    assert np.array_equal(tf, ref.integers(0, 8, size=100))
    assert len(idx) == len(tf) == 100 and len(set(idx.tolist())) < 100  # with replacement
    pos = [np.mean(labels[xnet.epoch_draws(rng, labels)[0]]) for _ in range(300)]
    assert abs(np.mean(pos) - 0.5) < 0.02
    with pytest.raises(xrun.RunStop):
        xnet.sampler_weights(np.zeros(5, np.uint8))


def test_epoch_selection_is_the_best_auc_with_ties_to_the_earliest():
    assert xnet.select_epoch([0.5, 0.75, 0.75, 0.6]) == (2, 0.75)
    assert xnet.select_epoch([0.9]) == (1, 0.9)
    assert xnet.select_epoch([0.7, 0.6, 0.8, 0.8, 0.8]) == (3, 0.8)
    with pytest.raises(ValueError):
        xnet.select_epoch([])


def _const_world(tmp: Path, values, ships):
    """One scene of 800 x (800 n) px whose core j is the constant VV = VH = values[j] dB (ship-bearing if j is in
    ``ships``)."""
    n = len(values)
    vv = np.concatenate([np.full((800, 800), v, np.float32) for v in values], axis=1)
    um = np.ones((1, n), bool)
    lab = _scene_labels("c0", 800, 800 * n, vv, um, [400] * len(ships), [800 * j + 400 for j in ships])
    units = xnet.scls_units([("c0", um, lab)])
    b = xnet.CoreStoreBuilder(units, peak_bytes=0, file_path=tmp / "c.u8", disk_reader=lambda p: 500 * GiB)
    b.add_scene(0, vv, vv.copy())
    return units, b.finish()


class Schedule(nn.Module):
    """Training loss falls every epoch (train-mode logits +-s_k, s_k = epoch), while the validation logits follow a
    schedule: AUC 0.5, 1.0, 1.0, 0.0 over four epochs."""

    FACTORS = (0.0, 1.0, 1.0, -1.0)

    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(1, device=CPU))
        self.epoch = 0

    def train(self, mode: bool = True):
        if mode:
            self.epoch += 1
        return super().train(mode)

    def forward(self, x):
        sign = torch.where(x[:, 0].mean(dim=(1, 2)) > 0.0, 1.0, -1.0).reshape(-1, 1)
        if self.training:
            return sign * float(self.epoch) + self.b
        return sign * self.FACTORS[self.epoch - 1] + 0.0 * self.b


def test_training_selects_by_validation_auc_not_loss_and_keeps_that_state(tmp_path):
    values = [-40.0, -38.0, -36.0, -34.0, 0.0, 2.0, 4.0, 6.0]  # grey 42..68 (dark) and 212..238 (bright)
    units, store = _const_world(tmp_path, values, ships=[4, 5, 6, 7])
    split = xnet.scls_split(units, share=0.5)
    assert sorted(units.label[split.val].tolist()) == [0, 0, 1, 1]
    model, states, recs = Schedule(), [], []

    def emit(rec):
        recs.append(rec)
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    res = xnet.train_scls(_spec("800", epochs=4, batch=2), model, store, units, split,
                          checkpoint_path=tmp_path / "ck.pt", emit=emit, **_quiet())
    assert res.aucs == [0.5, 1.0, 1.0, 0.0] and res.best_epoch == 2 and res.best_auc == 1.0
    assert res.losses == sorted(res.losses, reverse=True) and res.losses[3] < res.losses[1]  # loss would pick 4
    assert torch.equal(res.best_state["b"], states[1]["b"]) and not torch.equal(states[1]["b"], states[3]["b"])
    assert [r["kind"] for r in recs] == ["scls_epoch"] * 4 and [r["epoch"] for r in recs] == [1, 2, 3, 4]
    assert [r["best_epoch"] for r in recs] == [1, 2, 2, 2] and recs[1]["best_changed"] is True
    assert res.epochs_completed == 4 and res.resumed_from is None
    # the AUC log of the weights file (C1: the verifier checks it): every epoch, the selected one, the split
    log = json.loads(xnet.auc_log_bytes(res, split, arch="googlenet", weights_sha256="a" * 64,
                                        backbone={"file": "googlenet-1378be20.pth", "sha256": "b" * 64,
                                                  "c11": False}))
    assert log["format"] == xnet.AUC_LOG_FORMAT and log["aucs"] == [0.5, 1.0, 1.0, 0.0] and log["best_epoch"] == 2
    assert log["split"]["sha256"] == split.sha256 and log["tag"] == "800" and log["weights_sha256"] == "a" * 64
    assert log["selection"] == xnet.SELECTION and log["backbone"]["c11"] is False
    w = xnet.weights_bytes(res.best_state, arch="schedule", tag="800", size=800, meta=xnet.weights_meta(res, split))
    meta = xnet.weights_header(w)
    assert meta["arch"] == "schedule" and meta["meta"]["best_epoch"] == 2 and meta["meta"]["split_sha256"] == split.sha256
    assert meta["meta"]["split_scenes"] == ["c0"]


class Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)
        self.seen = {"train": [], "eval": []}

    def forward(self, x):
        self.seen["train" if self.training else "eval"].append(x.detach().clone())
        return self.fc(x.mean(dim=(2, 3)))


def test_training_draws_and_augments_only_the_training_units(world, mem_store):
    split = xnet.scls_split(world.units, share=0.5)
    spec = _spec("400", epochs=2, batch=3)
    m = Recorder()
    xnet.train_scls(spec, m, mem_store, world.units, split, checkpoint_path=world.tmp / "rec.pt", **_quiet())
    rng = np.random.default_rng(spec.seed)
    labels = world.units.label[split.train]
    want_train, want_eval = [], []
    for _ in range(spec.epochs):
        idx, tf = xnet.epoch_draws(rng, labels)
        for b0 in range(0, len(idx), spec.batch):
            cores = np.stack([xnet.dihedral(mem_store.get(int(split.train[i])), int(t))
                              for i, t in zip(idx[b0:b0 + spec.batch], tf[b0:b0 + spec.batch])])
            want_train.append(xnet.scls_input(cores, spec.size))
        for b0 in range(0, len(split.val), spec.batch):
            want_eval.append(xnet.scls_input(mem_store.batch(split.val[b0:b0 + spec.batch]), spec.size))
    assert len(m.seen["train"]) == len(want_train) and len(m.seen["eval"]) == len(want_eval)
    assert all(np.array_equal(a.numpy(), b) for a, b in zip(m.seen["train"], want_train))
    assert all(np.array_equal(a.numpy(), b) for a, b in zip(m.seen["eval"], want_eval))
    assert any(t != 0 for t in xnet.epoch_draws(np.random.default_rng(0), labels)[1])  # augmentation was drawn


def test_a_one_class_validation_set_is_a_stop(tmp_path):
    units, store = _const_world(tmp_path, [-40.0, -38.0, -36.0, 0.0, 2.0], ships=[3, 4])
    split = xnet.scls_split(units, share=0.2)  # validation: one unit of label 0 (of 3), none of label 1 (of 2)
    assert units.label[split.val].tolist() == [0]
    with pytest.raises(xrun.RunStop) as e:
        xnet.train_scls(_spec("800", epochs=1, batch=2), Tiny(), store, units, split,
                        checkpoint_path=tmp_path / "ck.pt", **_quiet())
    assert e.value.record_fields["reason"] == "scls_validation_one_class"
    assert not (tmp_path / "ck.pt").exists()


class NonFinite(Schedule):
    """Schedule's training logits and validation logits, with ``value`` in the first validation logit of every
    validation batch of epoch ``at``."""

    def __init__(self, value: float, at: int):
        super().__init__()
        self.value, self.at = float(value), int(at)

    def forward(self, x):
        out = super().forward(x)
        if not self.training and self.epoch == self.at:
            out = torch.cat([torch.full_like(out[:1], self.value), out[1:]])
        return out


@pytest.mark.parametrize("at", [1, 2])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_validation_logits_are_a_stop_before_the_epoch_checkpoint(tmp_path, value, at):
    """P1-06 item 1 (code round R3): a non-finite validation logit in epoch k of xnet.train_scls is the stop
    scls_nonfinite_logits (tag, epoch k), raised before the AUC, the checkpoint and the epoch record of epoch k:
    k - 1 epoch records, and the checkpoint of epoch k - 1 (none for k = 1). Not fail-first (the stop exists):
    checked by mutation (without it sklearn's roc_auc_score raises ValueError, not RunStop)."""
    values = [-40.0, -38.0, -36.0, -34.0, 0.0, 2.0, 4.0, 6.0]
    units, store = _const_world(tmp_path, values, ships=[4, 5, 6, 7])
    split = xnet.scls_split(units, share=0.5)
    assert sorted(units.label[split.val].tolist()) == [0, 0, 1, 1]
    recs = []
    ck = tmp_path / "ck.pt"
    with pytest.raises(xrun.RunStop) as e:
        xnet.train_scls(_spec("800", epochs=3, batch=2), NonFinite(value, at), store, units, split,
                        checkpoint_path=ck, emit=recs.append, **_quiet())
    assert e.value.record_fields == {"reason": "scls_nonfinite_logits", "tag": "800", "epoch": at}
    assert [r["epoch"] for r in recs] == list(range(1, at))
    if at == 1:
        assert not ck.exists()
    else:
        c = xnet.read_checkpoint(ck)
        assert c["epochs_completed"] == at - 1 and c["aucs"] == [0.5]


def test_the_recipe_of_rule_s4_for_every_model():
    """s4 (fixer round 1): the specs the driver trains with, pinned by the literal rule values (every other test
    replaces epochs and batch); rule_v3 holds the same numbers."""
    want = {"800": (800, 16), "400": (400, 32), "half": (800, 16)}
    for tag, (size, batch) in want.items():
        assert xnet.scls_spec(tag) == xnet.SclsSpec(tag=tag, size=size, batch=batch, epochs=15, lr=1e-4,
                                                    weight_decay=1e-4, seed=0)
    assert (rule_v3.CLS_LR, rule_v3.CLS_WEIGHT_DECAY, rule_v3.CLS_EPOCHS, rule_v3.CLS_VAL_SHARE) == (1e-4, 1e-4, 15,
                                                                                                    0.10)
    assert dict(rule_v3.CLS_BATCH) == {800: 16, 400: 32} and rule_v3.SEED_DRAW == xnet.SCLS_SEED == 0


class Lin(nn.Module):
    """A deterministic linear logit (no dropout) for the hand-written recipe."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(12, 1)
        with torch.no_grad():
            self.fc.weight.copy_(torch.linspace(-0.3, 0.3, 12).reshape(1, 12))
            self.fc.bias.fill_(0.1)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(x), 1))


def test_one_epoch_equals_the_hand_written_adamw_and_bce_with_logits_recipe(world, mem_store, tmp_path, monkeypatch):
    """s4 (fixer round 1): one epoch of train_scls equals, tensor for tensor, a loop written from the rule: the
    B2 draws, the B3 transforms, scls_input, torch.optim.AdamW(lr 1e-4, weight decay 1e-4) and an unweighted
    nn.BCEWithLogitsLoss (mutants: lr, weight decay, Adam, pos_weight, no zero_grad). The AdamW settings are
    also read from the optimiser itself: at lr 1e-4 the decoupled decay factor 1 - 1e-8 rounds to 1.0 in
    float32, so a weight decay of 0 gives the same tensors and only the spy sees it."""
    made, real_adamw = [], torch.optim.AdamW

    class AdamWSpy(real_adamw):
        def __init__(self, params, **kw):
            super().__init__(params, **kw)
            made.append({k: self.defaults[k] for k in ("lr", "weight_decay", "betas", "eps", "amsgrad")})

    monkeypatch.setattr(torch.optim, "AdamW", AdamWSpy)
    split = xnet.scls_split(world.units, share=0.5)
    spec = dataclasses.replace(xnet.scls_spec("400"), epochs=1, batch=3)
    res = xnet.train_scls(spec, Lin(), mem_store, world.units, split, checkpoint_path=tmp_path / "k.pt", **_quiet())
    monkeypatch.setattr(torch.optim, "AdamW", real_adamw)  # only this patch is reverted (the rails stay)
    assert made == [{"lr": 1e-4, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False}]
    ref = Lin()
    opt = torch.optim.AdamW(ref.parameters(), lr=1e-4, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    labels = world.units.label[split.train]
    idx, tf = xnet.epoch_draws(np.random.default_rng(0), labels)
    for b0 in range(0, len(idx), 3):
        sel, tt = idx[b0:b0 + 3], tf[b0:b0 + 3]
        cores = np.stack([xnet.dihedral(mem_store.get(int(split.train[i])), int(t)) for i, t in zip(sel, tt)])
        x = torch.from_numpy(xnet.scls_input(cores, 400)).to(CPU)
        y = torch.from_numpy(labels[sel].astype(np.float32)).reshape(-1, 1).to(CPU)
        opt.zero_grad()
        lossf(ref(x), y).backward()
        opt.step()
    assert set(res.best_state) == set(ref.state_dict())
    assert all(torch.equal(res.best_state[k], v) for k, v in ref.state_dict().items())


# ------------------------------------------------------------------ core stores (B6)


def test_memory_and_temporary_file_stores_give_bit_identical_batches(world, mem_store, tmp_path):
    u = world.units
    assert mem_store.kind == "memory" and mem_store.n == u.n
    direct = []
    for k, (vv, vh) in enumerate(world.planes):
        for i in u.positions(k):
            y0, x0 = xdetect.window_origin(int(u.r[i]), int(u.c[i]), margin=0)
            direct.append(xdetect.network_window(vv, vh, y0, x0, 800))
    direct = np.stack(direct)
    forced = world.store(limit_bytes=0, name="forced.u8")
    mid = world.store(limit_bytes=mem_store.facts()["compressed_bytes"] // 2, name="mid.u8")
    assert forced.kind == mid.kind == "file"
    assert forced.facts()["switched_at_unit"] == 0 and 0 < mid.facts()["switched_at_unit"] < u.n
    idx = np.array([3, 0, u.n - 1, 3, 5])
    for s in (mem_store, forced, mid):
        b = s.batch(idx)
        assert b.dtype == np.uint8 and b.shape == (5, 800, 800, 3) and np.array_equal(b, direct[idx])
        assert np.array_equal(s.get(2), direct[2])
    fm, ff = mem_store.facts(), forced.facts()
    assert fm["cores_sha256"] == ff["cores_sha256"] == mid.facts()["cores_sha256"]
    assert fm["cores_sha256"] == _sha(direct.tobytes()) and fm["raw_bytes"] == u.n * 800 * 800 * 3
    assert fm["choice"] == "memory" and fm["file"] is None and ff["file"] == "forced.u8"
    assert ff["file_bytes"] == u.n * xnet.CORE_BYTES and fm["limit_bytes"] == 28 * GiB
    json.dumps(fm)
    # an existing temporary file refuses a new store; the file goes to the Trash after scoring (with its facts)
    with pytest.raises(xrun.RunRefused):
        xnet.CoreStoreBuilder(u, peak_bytes=0, file_path=world.tmp / "scls_tmp" / "forced.u8")
    gone = xnet.discard_core_file(forced, trash=tmp_path / "Trash")
    assert gone["file"] == "forced.u8" and gone["moved_to"].startswith("Trash/") and gone["bytes"] == ff["file_bytes"]
    assert not (world.tmp / "scls_tmp" / "forced.u8").exists() and len(list((tmp_path / "Trash").iterdir())) == 1
    assert xnet.discard_core_file(mem_store, trash=tmp_path / "Trash") is None


def test_the_peak_counts_towards_the_28_gib_switch(world):
    s = world.store(peak_bytes=28 * GiB, name="peak.u8")
    assert s.kind == "file" and s.facts()["peak_bytes"] == 28 * GiB
    b = xnet.CoreStoreBuilder(world.units, peak_bytes=0, file_path=world.tmp / "scls_tmp" / "order.u8")
    with pytest.raises(ValueError):  # scenes are added in D order
        b.add_scene(1, *world.planes[1])
    with pytest.raises(ValueError):  # every unit before finish
        b.finish()


def test_the_28_gib_switch_fires_only_above_the_limit(world, mem_store):
    """B6 (fixer round 1): compressed cores plus the peak equal to the limit stay in memory; one byte more goes
    to the file (at the last unit, where the running total reaches the final one)."""
    c = mem_store.facts()["compressed_bytes"]
    assert world.store(peak_bytes=5 * GiB, limit_bytes=c + 5 * GiB, name="equal.u8").kind == "memory"
    s = world.store(peak_bytes=5 * GiB, limit_bytes=c + 5 * GiB - 1, name="above.u8")
    assert s.kind == "file" and s.facts()["switched_at_unit"] == world.units.n - 1


def test_the_file_store_guards_its_path_before_any_file_call(monkeypatch):
    """Rails review F7 (fixer round 1): FileCoreStore passes its path through xrun.guard_path, so a project path
    is refused before numpy maps anything."""
    monkeypatch.setattr(np, "memmap", lambda *a, **k: (_ for _ in ()).throw(AssertionError("memmap called")))
    with pytest.raises(xrun.ProjectPathRefused):
        xnet.FileCoreStore(xrun.REAL_PROJECT / "cache" / "xview3_scls_tmp" / xnet.CORE_FILE_NAME, 1, {})


def test_a_core_file_changed_before_finish_is_a_stop_and_a_failed_build_is_aborted(world, tmp_path):
    b = xnet.CoreStoreBuilder(world.units, peak_bytes=0, limit_bytes=0, file_path=tmp_path / "c.u8",
                              disk_reader=lambda p: 500 * GiB)
    for k, (vv, vh) in enumerate(world.planes):
        b.add_scene(k, vv, vh)
    with open(tmp_path / "c.u8", "r+b") as f:  # one bit flipped behind the builder's back
        f.seek(12345)
        x = f.read(1)
        f.seek(12345)
        f.write(bytes([x[0] ^ 1]))
    with pytest.raises(xrun.RunStop) as e:
        b.finish()
    assert e.value.record_fields["reason"] == "scls_core_file_mismatch"
    moved = b.abort(trash=tmp_path / "Trash")
    assert moved["file"] == "c.u8" and moved["bytes"] == world.units.n * xnet.CORE_BYTES
    assert not (tmp_path / "c.u8").exists()
    # the switch plans the whole file with the A11 pre-write check: a pause before any file exists
    p = xnet.CoreStoreBuilder(world.units, peak_bytes=0, limit_bytes=0, file_path=tmp_path / "d.u8",
                              disk_reader=lambda p: int(60.01 * GiB))
    with pytest.raises(xrun.DiskPause):
        p.add_scene(0, *world.planes[0])
    assert not (tmp_path / "d.u8").exists() and p.abort(trash=tmp_path / "Trash") is None


# ------------------------------------------------------------------ resume (B14), records (A11), D2 scores


def test_resume_from_the_last_epoch_checkpoint_equals_the_uninterrupted_run(world, mem_store, tmp_path):
    split = xnet.scls_split(world.units, share=0.5)
    spec = _spec("400", epochs=3, batch=4)
    full = xnet.train_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "a.pt",
                           **_quiet())

    class Crash(Exception):
        pass

    def crash_after_2(rec):
        if rec["epoch"] == 2:
            raise Crash()

    with pytest.raises(Crash):
        xnet.train_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "b.pt",
                        emit=crash_after_2, **_quiet())
    ck = xnet.read_checkpoint(tmp_path / "b.pt")
    assert ck["epochs_completed"] == 2 and ck["format"] == xnet.CHECKPOINT_FORMAT
    assert set(ck) >= {"model", "optimizer", "rng", "aucs", "losses", "best_state"}
    res = xnet.resume_scls(spec, Tiny(seed=99), mem_store, world.units, split, checkpoint_path=tmp_path / "b.pt",
                           **_quiet())
    assert res.resumed_from == 2 and res.epochs_completed == 3
    assert res.aucs == full.aucs and res.losses == full.losses and res.best_epoch == full.best_epoch
    assert all(torch.equal(res.best_state[k], full.best_state[k]) for k in full.best_state)
    a, b = xnet.read_checkpoint(tmp_path / "a.pt"), xnet.read_checkpoint(tmp_path / "b.pt")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["rng"] == b["rng"] and a["optimizer"]["state"].keys() == b["optimizer"]["state"].keys()
    for k in a["optimizer"]["state"]:
        assert all(torch.equal(a["optimizer"]["state"][k][n], b["optimizer"]["state"][k][n])
                   for n in a["optimizer"]["state"][k])
    facts = xnet.checkpoint_facts(tmp_path / "b.pt")
    assert facts["epochs_completed"] == 3 and facts["tag"] == "400" and len(facts["sha256"]) == 64


def test_resume_refuses_a_checkpoint_of_another_run(world, mem_store, tmp_path):
    split = xnet.scls_split(world.units, share=0.5)
    spec = _spec("400", epochs=2, batch=4)

    class Crash(Exception):
        pass

    def stop(rec):
        raise Crash()

    with pytest.raises(Crash):  # a crash after the first epoch's checkpoint
        xnet.train_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "c.pt",
                        emit=stop, **_quiet())
    with pytest.raises(xrun.RunRefused):  # a fresh run never overwrites a checkpoint (B14: resume it)
        xnet.train_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "c.pt",
                        **_quiet())
    for other in (dataclasses.replace(spec, batch=3), _spec("800", epochs=2, batch=4)):
        with pytest.raises(xrun.RunRefused):
            xnet.resume_scls(other, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "c.pt",
                             **_quiet())
    with pytest.raises(xrun.RunRefused):  # another split
        xnet.resume_scls(spec, Tiny(), mem_store, world.units, xnet.scls_split(world.units, share=0.25),
                         checkpoint_path=tmp_path / "c.pt", **_quiet())
    with pytest.raises(xrun.RunRefused):  # nothing to resume
        xnet.resume_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "none.pt",
                         **_quiet())
    res = xnet.resume_scls(spec, Tiny(), mem_store, world.units, split, checkpoint_path=tmp_path / "c.pt",
                           **_quiet())
    assert res.resumed_from == 1 and res.epochs_completed == 2 and len(res.aucs) == 2
    moved = xnet.discard_checkpoint(tmp_path / "c.pt", tag="400", trash=tmp_path / "Trash")
    assert moved["file"] == "c.pt" and moved["moved_to"].startswith("Trash/") and len(moved["sha256"]) == 64
    assert not (tmp_path / "c.pt").exists()


def test_epoch_records_log_free_disk_and_swap_with_the_alarm_below_63_gib(world, mem_store, tmp_path):
    split = xnet.scls_split(world.units, share=0.5)
    recs = []
    swap = {"swap_total_mib": 2048.0, "swap_used_mib": 512.0, "swap_free_mib": 1536.0}
    for free, alarm in ((62.5, True), (70.0, False)):
        recs.clear()
        xnet.train_scls(_spec("400", epochs=1), Tiny(), mem_store, world.units, split,
                        checkpoint_path=tmp_path / f"d{free}.pt", emit=recs.append, device=CPU,
                        disk_reader=lambda p, f=free: int(f * GiB), swap=lambda: dict(swap), step="scls_400")
        (rec,) = recs
        assert rec["kind"] == "scls_epoch" and rec["step"] == "scls_400" and rec["tag"] == "400"
        assert rec["disk"]["alarm"] is alarm and rec["disk"]["free_gib"] == free and rec["swap"] == swap
        assert rec["checkpoint"]["sha256"] == _sha((tmp_path / f"d{free}.pt").read_bytes())
        assert 0.0 <= rec["auc"] <= 1.0 and rec["epoch"] == 1 and rec["epochs"] == 1
        xrun.check_record(rec)
    with pytest.raises(xrun.DiskPause):  # the checkpoint write keeps 60 GiB free (A11 pre-write check)
        xnet.train_scls(_spec("400", epochs=1), Tiny(), mem_store, world.units, split,
                        checkpoint_path=tmp_path / "e.pt", device=CPU, disk_reader=lambda p: int(60 * GiB),
                        swap=lambda: dict(swap))
    assert not (tmp_path / "e.pt").exists()


def test_d2_score_grid_is_float64_with_nan_outside_units_and_only_for_the_half_model(world, mem_store):
    m = Tiny().eval()
    w = xnet.SclsWeights(model=m, arch="tiny", tag="half", size=800, meta={"split_scenes": world.ids[:2]},
                         sha256="0" * 64)
    k = 3  # the scene with a non-unit cell
    grid = xnet.scls_score_grid(w, mem_store, world.units, k, device=CPU)
    R, C = world.units.shapes[k]
    pos = world.units.positions(k)
    assert grid.shape == (R, C) and grid.dtype == np.float64
    um = np.zeros((R, C), bool)
    um[world.units.r[pos] - 1, world.units.c[pos] - 1] = True
    assert np.isnan(grid[~um]).all() and np.isfinite(grid[um]).all() and (~um).sum() == 1
    logits = xnet.scls_logits(m, mem_store, pos, size=800, batch=16, device=CPU)
    assert np.array_equal(grid[world.units.r[pos] - 1, world.units.c[pos] - 1], logits)
    for tag in ("800", "400"):  # the full models are never scored on D
        with pytest.raises(xrun.RunRefused):
            xnet.scls_score_grid(dataclasses.replace(w, tag=tag), mem_store, world.units, k, device=CPU)
    with pytest.raises(xrun.RunRefused):  # never a scene the half model was trained or validated on (D1)
        xnet.scls_score_grid(w, mem_store, world.units, 1, device=CPU)


@pytest.mark.parametrize("tag", ["800", "400"])
def test_scls_logits_equal_direct_model_calls_at_both_sizes_over_the_batch_edges(world, mem_store, tag):
    """Code round R5 of the phase-2 plan (P2-06): the 15 real cores of the world, in another order than stored, in three
    batches of 4 and one of 3. Every logit equals that of a direct call of the model, in eval mode, on xnet.scls_input
    of the same cores cut anew with xdetect.network_window."""
    u, size = world.units, xnet.scls_spec(tag).size
    pos = np.random.default_rng(1).permutation(mem_store.n)
    m, shapes = Tiny(), []  # in train mode: its dropout would change the logits
    m.pool.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape)))
    got = xnet.scls_logits(m, mem_store, pos, size=size, batch=4, device=CPU)
    assert shapes == [(4, 3, size, size)] * 3 + [(3, 3, size, size)]
    cores = np.stack([xdetect.network_window(*world.planes[u.scene[i]], 800 * (u.r[i] - 1), 800 * (u.c[i] - 1), 800)
                      for i in pos])
    m.eval()
    with torch.no_grad():
        want = [m(torch.from_numpy(xnet.scls_input(part, size))).numpy().reshape(-1)
                for part in (cores[:4], cores[4:8], cores[8:12], cores[12:])]
    assert got.dtype == np.float64 and np.array_equal(got, np.concatenate(want).astype(np.float64))
    assert got.shape == (15,) and len(set(got.tolist())) == 15


# ------------------------------------------------------------------ xrun additions and the gate file


def test_r2b_record_kinds_tmp_root_and_producers():
    assert xrun.R2B_RECORD_KINDS == ("c11", "scls_800", "scls_400", "scls_half", "scls_d2_scores", "scls_epoch",
                                     "scls_core_store", "scls_cleanup")
    n = len(xrun.R1_RECORD_KINDS) + len(xrun.R2A_RECORD_KINDS)  # R2c appends its kind after the R2b kinds
    assert xrun.RECORD_KINDS[n:n + len(xrun.R2B_RECORD_KINDS)] == xrun.R2B_RECORD_KINDS
    assert len(set(xrun.RECORD_KINDS)) == len(xrun.RECORD_KINDS)
    assert xrun.DEFAULT_ROOTS["DEFAULT_SCLS_TMP_ROOT"] == xrun.SCLS_TMP_ROOT_REL == "cache/xview3_scls_tmp"
    assert xrun.scls_tmp_root() == Path(xrun.DEFAULT_SCLS_TMP_ROOT) and not str(xrun.scls_tmp_root()).startswith(
        str(xrun.REAL_PROJECT))
    # fixer round 1 (completeness review F4): scripts/x_crops.py too, whose _require_r1, _scene_inputs and
    # _decode give the driver its units and decoded planes
    assert set(xrun.SCLS_PRODUCERS) == set(xrun.PRODUCERS) | {"scripts/x_crops.py", "scripts/x_scls.py",
                                                              "src/sarscreen/xdetect.py", "src/sarscreen/xnet.py"}
    assert list(xrun.SCLS_PRODUCERS) == sorted(xrun.SCLS_PRODUCERS)
    with pytest.raises(xrun.ProjectPathRefused):
        xrun.guard_path(xrun.REAL_PROJECT / xrun.SCLS_TMP_ROOT_REL / xnet.CORE_FILE_NAME)


def test_replace_bytes_replaces_atomically_and_a_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    p = tmp_path / "sub" / "ck.pt"
    assert xrun.replace_bytes(p, b"one", what="S-CLS checkpoint") == {"sha256": _sha(b"one"), "bytes": 3}
    assert xrun.replace_bytes(p, b"two") == {"sha256": _sha(b"two"), "bytes": 3} and p.read_bytes() == b"two"
    real = os.replace

    def broken(a, b):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        xrun.replace_bytes(p, b"three")
    monkeypatch.setattr(os, "replace", real)
    assert p.read_bytes() == b"two" and sorted(x.name for x in p.parent.iterdir()) == ["ck.pt"]
    with pytest.raises(xrun.ProjectPathRefused):
        xrun.replace_bytes(xrun.REAL_PROJECT / xrun.SCLS_TMP_ROOT_REL / "x.pt", b"x")


def test_torchvision_in_this_process_does_not_leak_a_cache_folder_into_the_children(backbones, monkeypatch,
                                                                                   tmp_path):
    """Importing torchvision here sets TORCHINDUCTOR_CACHE_DIR in os.environ (a folder of this session's temporary
    tree); the children of tests/_xnet_child.py (tests/test_xnet.py, tests/test_x_detector_script.py) must still
    write nothing outside their roots whatever the test order."""
    from test_xnet import _run_child
    assert "TORCHINDUCTOR_CACHE_DIR" in os.environ  # set by the torchvision import of the fixture
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "outside_child_root"))
    (tmp_path / "child").mkdir()
    r = _run_child("convention", tmp_path / "child")
    assert r["refused"] == [] and r["attempts"] == [] and r["same_input"] is True
    assert not (tmp_path / "outside_child_root").exists()


def test_this_file_is_a_required_gate_file():
    rel = "tests/test_xnet_scls.py"
    assert rel in xroot.PHASE1_TEST_FILES and rel in xroot.REQUIRED_TEST_FILES
    assert list(xroot.PHASE1_TEST_FILES) == sorted(set(xroot.PHASE1_TEST_FILES))
