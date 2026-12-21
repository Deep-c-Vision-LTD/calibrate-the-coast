"""Tests of sarscreen.xview3 (rule version 4.0, section 15 test (13) with the floor rule of Amendment 3,
plus the scene loaders).

Synthetic data only (tests/_xsynth.py, tests/_tiffwrite.py) written under tmp_path; every loader
goes through xroot.synthetic_gate(tmp_path). Expected values are hand-computed where possible.
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import tarfile

import numpy as np
import pytest

import _tiffwrite as tw
import _xsynth as xs
from sarscreen import calibrate, geo, rule, rule_v3, xroot, xview3
from sarscreen.xtypes import SceneGeometry

GT = (xs.X0, 10.0, 0.0, xs.Y0, 0.0, -10.0)


def _geom(H, W, unit=800, sid="s1"):
    return SceneGeometry(scene_id=sid, split="validation", H=H, W=W, geotransform=GT, epsg=xs.EPSG, unit=unit)


def _padded(x, geom, fill=np.nan):
    out = np.full((geom.Hp, geom.Wp), fill, dtype=x.dtype)
    out[: geom.H, : geom.W] = x
    return out


def _same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------ s15 (13): validity and the clip


@pytest.mark.s15(13)
def test_s15_13_make_valid_hand_cases():
    """Section 3 (rule version 4.0): valid iff both bands finite and != -32768 and not both at or below
    -49.9 dB (floor rule, on the values as read); invalid -> NaN in both; clip at -50 dB."""
    vv = np.array([[-10, -32768, np.nan, -60, -50, -20, np.inf, -20, -50.0001]], np.float32)
    vh = np.array([[-17, -20, -20, -70, -49.5, -32768, -20, -np.inf, -80]], np.float32)
    xview3.make_valid(vv, vh)
    nan = np.nan
    # index 3 (VV -60, VH -70) and index 8 (VV -50.0001, VH -80): both at or below -49.9 dB, invalid
    assert np.array_equal(vv, np.array([[-10, nan, nan, nan, -50, nan, nan, nan, nan]], np.float32), equal_nan=True)
    assert np.array_equal(vh, np.array([[-17, nan, nan, nan, -49.5, nan, nan, nan, nan]], np.float32), equal_nan=True)
    assert np.array_equal(np.isfinite(vv), np.isfinite(vh))
    # floor-rule hand cases: one channel at -50 or -62.5 dB stays valid and is clipped; -49.85 dB in both
    # stays valid; -49.9, -49.98 and -50 dB in both are invalid; float16 -49.90625 invalid, -49.875 valid
    vv = np.array([[-50, -62.5, -18, -18, -49.85, -49.9, -49.98, -50, -49.90625, -49.875]], np.float32)
    vh = np.array([[-25, -25, -50, -62.5, -49.85, -49.9, -49.98, -50, -49.90625, -49.875]], np.float32)
    xview3.make_valid(vv, vh)
    assert np.isfinite(vv).tolist() == [[True] * 5 + [False] * 4 + [True]]
    assert np.array_equal(vv[0, :5], np.array([-50, -50, -18, -18, -49.85], np.float32))
    assert np.array_equal(vh[0, :5], np.array([-25, -25, -50, -50, -49.85], np.float32))
    assert np.array_equal(np.isfinite(vv), np.isfinite(vh))
    for v16 in (-49.96875, -49.9375, -49.90625):  # float16 storage of the thermal-noise floor
        a = np.array([[v16]], np.float16).astype(np.float32)
        b = a.copy()
        xview3.make_valid(a, b)
        assert not np.isfinite(a).any() and not np.isfinite(b).any()
    # contingent C1: VV alone decides validity, the floor rule on VV alone (whatever VH would be)
    vv1 = np.array([[-10, -32768, np.nan, -60, -50, -49.9, -49.85, -49.875]], np.float32)
    xview3.make_valid(vv1, None)
    assert np.array_equal(vv1, np.array([[-10, nan, nan, nan, nan, nan, -49.85, -49.875]], np.float32),
                          equal_nan=True)


@pytest.mark.s15(13)
def test_s15_13_make_valid_workers_identical_and_input_checks():
    rng = np.random.default_rng(3)
    a = rng.normal(-30, 15, (1700, 90)).astype(np.float32)
    b = rng.normal(-35, 15, (1700, 90)).astype(np.float32)
    a[rng.random(a.shape) < 0.05] = -32768
    b[rng.random(b.shape) < 0.05] = np.nan
    a1, b1, a4, b4 = a.copy(), b.copy(), a.copy(), b.copy()
    xview3.make_valid(a1, b1, workers=1)
    xview3.make_valid(a4, b4, workers=4)
    assert _same_bits(a1, a4) and _same_bits(b1, b4)
    assert np.nanmin(a1) >= -50.0 and np.nanmin(b1) >= -50.0
    with pytest.raises(TypeError):
        xview3.make_valid(np.zeros((2, 2), np.int16), None)
    with pytest.raises(ValueError):
        xview3.make_valid(np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))


# ------------------------------------------------------------------ s15 (13): padding, N, units


@pytest.mark.s15(13)
@pytest.mark.parametrize("H,W,expect", [
    (1000, 1300, (1600, 1600, 2, 2, 100, 100)),
    (801, 799, (1600, 800, 2, 1, 100, 50)),
    (1600, 1601, (1600, 2400, 2, 3, 100, 150)),
    (1, 1, (800, 800, 1, 1, 50, 50)),
])
def test_s15_13_padding_to_multiples_of_800(H, W, expect):
    g = _geom(H, W)
    assert (g.Hp, g.Wp, g.R, g.C, g.block_rows, g.block_cols) == expect
    assert g.grid() == rule.Geometry(H=expect[0], W=expect[1], unit=800, block=16)


@pytest.mark.s15(13)
def test_s15_13_block_valid_counts_padding_and_n_threshold(monkeypatch):
    """H = 1000, W = 1300: block row 62 holds 8 real rows (8 x 16 = 128 valid: not N), block column 81
    holds 4 real columns (16 x 4 = 64: N); padding is invalid. A block with 128 valid pixels is not N,
    one with 127 is (fewer than 128)."""
    g = _geom(1000, 1300)
    vv = np.zeros((1000, 1300), np.float32)
    first = np.arange(256).reshape(16, 16)
    vv[0:16, 0:16][first < 128] = np.nan  # block (0, 0): 128 valid
    vv[0:16, 16:32][first < 129] = np.nan  # block (0, 1): 127 valid
    vc = xview3.block_valid_counts(vv, g)
    assert vc.shape == (100, 100) and vc.dtype == np.int32
    assert vc[0, 0] == 128 and vc[0, 1] == 127
    assert vc[5, 5] == 256 and vc[62, 5] == 128 and vc[5, 81] == 64 and vc[62, 81] == 32
    assert vc[63:, :].max() == 0 and vc[:, 82:].max() == 0
    N = xview3.nodata_blocks(vc)
    assert not N[0, 0] and N[0, 1] and not N[62, 5] and N[5, 81] and N[62, 81] and N[63, 0]
    ref = np.isfinite(_padded(vv, g)).reshape(100, 16, 100, 16).sum(axis=(1, 3))
    assert np.array_equal(vc, ref)
    for band in (16, 48, 800):
        monkeypatch.setattr(xview3, "BAND_ROWS", band)
        assert np.array_equal(xview3.block_valid_counts(vv, g, workers=4), ref)
    with pytest.raises(ValueError):
        xview3.block_valid_counts(vv[:-1], g)


@pytest.mark.s15(13)
def test_s15_13_unit_mask_hand_cases():
    """unit = 64 (4 x 4 blocks per cell), H = 69, W = 150: the second cell row holds only 5 real rows,
    so each of its blocks has at most 80 valid pixels (N) and none of its cells is a unit; cell (1, 1)
    is all invalid (not a unit); cell (1, 2) keeps one valid block (a unit)."""
    g = _geom(69, 150, unit=64)
    assert (g.R, g.C, g.block_rows, g.block_cols) == (2, 3, 8, 12)
    vv = np.zeros((69, 150), np.float32)
    vv[0:64, 0:64] = np.nan
    vv[0:64, 64:128] = np.nan
    vv[16:32, 80:96] = -20.0  # one valid block in cell (1, 2)
    vg = xview3.validity_grid(vv, g)
    assert vg.valid_count[4].max() == 80 and vg.N[4:].all()
    assert vg.unit_mask.tolist() == [[False, True, True], [False, False, False]]
    assert vg.unit_mask.dtype == bool and vg.rblock_raw.tolist() == [[0, 0, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        xview3.unit_mask(vg.N[:-1], g)


@pytest.mark.s15(13)
def test_s15_13_partial_resampling_blocks():
    """R = 7, C = 12: 5 x 5 cells from the origin, partial at the bottom and right; ceil(12 / 5) = 3."""
    g = _geom(7 * 64 - 10, 12 * 64 - 3, unit=64)
    assert (g.R, g.C) == (7, 12)
    rb = xview3.resampling_blocks(g)
    assert rb.shape == (7, 12) and rb.dtype == np.int32
    for (r, c), raw in {(1, 1): 0, (1, 5): 0, (1, 6): 1, (1, 11): 2, (1, 12): 2, (5, 5): 0, (6, 1): 3,
                        (6, 10): 4, (7, 12): 5}.items():
        assert rb[r - 1, c - 1] == raw
    # the version 2.0 formula of calibrate.build_units on the same cell grid
    u = calibrate.build_units({0: dict(score=np.zeros((7, 12)), group=np.zeros((7, 12), np.int8),
                                       n_ships=np.zeros((7, 12), np.int64))},
                              rule.Geometry(H=g.Hp, W=g.Wp, unit=64, block=16))
    assert np.array_equal(u.block, rb.ravel())
    # compaction: raw blocks 1 and 4 hold no unit -> {0, 2, 3, 5} become 0..3; -1 at non-units
    um = np.ones((7, 12), bool)
    um[0:5, 5:10] = False
    um[5:7, 5:10] = False
    cb, nb = xview3.compact_blocks(rb, um)
    assert nb == 4 and cb.dtype == np.int64
    assert cb[0, 0] == 0 and cb[0, 10] == 1 and cb[5, 0] == 2 and cb[6, 11] == 3
    assert (cb[~um] == -1).all()
    full, nfull = xview3.compact_blocks(rb, np.ones((7, 12), bool))
    assert nfull == 6 and np.array_equal(full, rb)
    empty, nempty = xview3.compact_blocks(rb, np.zeros((7, 12), bool))
    assert nempty == 0 and (empty == -1).all()


@pytest.mark.s15(13)
def test_s15_13_validity_on_a_decoded_scene_not_multiple_of_800(tmp_path):
    """A 1700 x 900 float16 scene with a -32768 wedge: H' = 2400, W' = 1600, three cell rows."""
    sc = xs.write_scene(tmp_path, "validation", "aaa1v", H=1700, W=900, seed=5, wedge_cols=700,
                        with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "aaa1v", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    g = xview3.scene_geometry(infos["vv"], "aaa1v", "validation")
    assert (g.H, g.W, g.Hp, g.Wp, g.R, g.C) == (1700, 900, 2400, 1600, 3, 2)
    dec = xview3.decode_scene(files, infos, gate=gate)
    vg = xview3.validity_grid(dec.vv, g, workers=3)
    ref_valid = ~_padded(sc.invalid, g, fill=True)
    ref_count = ref_valid.reshape(g.block_rows, 16, g.block_cols, 16).sum(axis=(1, 3))
    assert np.array_equal(vg.valid_count, ref_count)
    assert np.array_equal(vg.N, ref_count < 128)
    f = 50
    assert np.array_equal(vg.unit_mask, (ref_count >= 128).reshape(3, f, 2, f).any(axis=(1, 3)))
    assert vg.unit_mask[:, 1].all()  # right column: no wedge
    assert np.array_equal(vg.rblock_raw, np.zeros((3, 2), np.int32))


# ------------------------------------------------------------------ s15 (13): decode


@pytest.mark.s15(8, 13)
def test_s15_13_decode_concurrent_equals_sequential(tmp_path):
    """Section 8.8 decode (v3 analog of test 8): two threads, bit-identical to sequential reading,
    for strip and tiled deflate layouts, and equal to the rule applied to the written float16."""
    gate = xroot.synthetic_gate(tmp_path)
    for i, kw in enumerate(({}, dict(tile=(128, 96), compression=8, predictor=3))):
        sid = f"dec{i}"
        sc = xs.write_scene(tmp_path, "public", sid, H=1000, W=1300, seed=11 + i, land_cols=100,
                            with_bathy=False, with_owi=False, tiff_kw=kw)
        files = xview3.locate_scene(tmp_path, "public", sid, gate=gate)
        infos = xview3.read_headers(files, gate=gate)
        runs = [xview3.decode_scene(files, infos, gate=gate, concurrent=c, threads_per_band=t)
                for c, t in ((False, 1), (True, 1), (True, 3))]
        for r in runs[1:]:
            assert _same_bits(r.vv, runs[0].vv) and _same_bits(r.vh, runs[0].vh)
        ev, eh = sc.expected()
        assert runs[0].vv.dtype == np.float32
        assert np.array_equal(runs[0].vv, ev, equal_nan=True) and np.array_equal(runs[0].vh, eh, equal_nan=True)
        assert np.array_equal(np.isfinite(runs[0].vv), ~sc.invalid)


@pytest.mark.s15(13)
def test_s15_13_decode_value_counts_and_vv_only(tmp_path):
    p = xs.make_planes(300, 420, seed=2, wedge_cols=100, n_targets=2, below_clip=5)
    assert p["floor_px"] == []
    xs.write_scene(tmp_path, "validation", "cnt1", planes=p, with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "cnt1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    dec = xview3.decode_scene(files, infos, gate=gate, count_values=True)
    n_wedge = int(p["wedge"].sum())
    vc = dec.value_counts
    assert vc["vv"]["dtype"] == "float16" and vc["vv"]["nodata_tag"] == -32768.0
    assert vc["vv"]["n_pixels"] == 300 * 420
    assert vc["vv"]["n_nodata"] == n_wedge and vc["vh"]["n_nodata"] == n_wedge + 1
    assert vc["vv"]["n_nonfinite"] == 1 and vc["vh"]["n_nonfinite"] == 0
    assert vc["vv"]["n_below_clip"] == 5 and vc["vh"]["n_below_clip"] == 0
    assert vc["n_valid"] == 300 * 420 - n_wedge - 2
    # largest and smallest valid value per band before the clip (G0-X item 8; review LOW 5)
    ev, eh = xs.expected_planes(p["vv"], p["vh"])
    joint = np.isfinite(ev)
    assert vc["vv"]["max_valid"] == float(p["vv"].astype(np.float32)[joint].max()) == 15.0
    assert vc["vv"]["min_valid"] == -62.5
    assert vc["vh"]["max_valid"] == float(p["vh"].astype(np.float32)[joint].max())
    assert vc["vh"]["min_valid"] == float(p["vh"].astype(np.float32)[joint].min())
    assert np.nanmin(dec.vv) == -50.0
    # rule version 4.0 counts: no pixel has both values at or below -49.9 dB (the five VV -62.5 dB pixels
    # have VH near -25 dB and stay valid); VH at or below -45 dB, near-floor and one-channel floor counts
    raw_vv, raw_vh = p["vv"].astype(np.float32), p["vh"].astype(np.float32)
    assert vc["n_floor"] == 0 and vc["n_pixels"] == 300 * 420
    assert vc["n_vh_le_45"] == int(np.count_nonzero(joint & (raw_vh <= -45.0)))
    assert vc["n_vv_only_floor"] == 5 and vc["n_vh_only_floor"] == 0 and vc["n_near_floor"] == 0
    # contingent C1: VH is not read; the VH-only no-data pixel stays valid in VV
    dec1 = xview3.decode_scene(files, infos, gate=gate, vv_only=True)
    assert dec1.vh is None and dec1.value_counts is None
    k = p["vh_nodata_px"]
    assert np.isfinite(dec1.vv.ravel()[k]) and not np.isfinite(dec.vv.ravel()[k])
    # under C1 the floor rule acts on VV alone: the five VV -62.5 dB pixels become invalid
    dec1c = xview3.decode_scene(files, infos, gate=gate, vv_only=True, count_values=True)
    vc1 = dec1c.value_counts
    assert set(vc1) == {"vv", "n_pixels", "n_valid", "n_floor"} and vc1["n_floor"] == 5
    assert not np.isfinite(dec1c.vv.ravel()[p["below_clip_px"]]).any()
    assert vc1["n_valid"] == 300 * 420 - n_wedge - 1 - 5 and vc1["vv"]["n_below_clip"] == 0
    assert int(np.isfinite(dec1c.vv).sum()) == vc1["n_valid"]
    files_novh = xview3.SceneFiles("cnt1", "validation", files.folder, files.vv, None, None, None)
    with pytest.raises(FileNotFoundError):
        xview3.decode_scene(files_novh, infos, gate=gate)
    assert xview3.decode_scene(files_novh, infos, gate=gate, vv_only=True).vh is None


@pytest.mark.s15(13)
def test_s15_13_decode_applies_the_floor_rule(tmp_path):
    """Pixels stored at -50 dB in both float16 bands are invalid after the decode (rule version 4.0), counted
    in n_floor and in no other count; the decoded planes equal the rule applied to the written values."""
    p = xs.make_planes(300, 420, seed=7, wedge_cols=100, n_targets=2, below_clip=3, floor_px=6)
    xs.write_scene(tmp_path, "validation", "flr1", planes=p, with_bathy=False, with_owi=False)
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "flr1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    dec = xview3.decode_scene(files, infos, gate=gate, count_values=True)
    ev, eh = xs.expected_planes(p["vv"], p["vh"])
    assert np.array_equal(dec.vv, ev, equal_nan=True) and np.array_equal(dec.vh, eh, equal_nan=True)
    assert not np.isfinite(dec.vv.ravel()[p["floor_px"]]).any() and len(p["floor_px"]) == 6
    vc = dec.value_counts
    n_wedge = int(p["wedge"].sum())
    assert vc["n_floor"] == 6 and vc["n_valid"] == 300 * 420 - n_wedge - 2 - 6 == int(np.isfinite(dec.vv).sum())
    assert vc["n_vh_only_floor"] == 0 and vc["n_vv_only_floor"] == 3
    assert vc["n_vh_le_45"] == 0  # the floor pixels are invalid, so they are not counted in n_45


def test_decode_refuses_unequal_shapes(tmp_path):
    xs.write_scene(tmp_path, "validation", "sh1", H=64, W=80, with_bathy=False, with_owi=False)
    folder = tmp_path / "validation" / "sh1"
    tw.write_tiff(folder / "VH_dB.tif", np.zeros((64, 81), np.float16), geo=xs.utm_geo(xs.X0, xs.Y0, 10.0))
    gate = xroot.synthetic_gate(tmp_path)
    files = xview3.locate_scene(tmp_path, "validation", "sh1", gate=gate)
    with pytest.raises(ValueError):
        xview3.decode_scene(files, xview3.read_headers(files, gate=gate), gate=gate)


# ------------------------------------------------------------------ block sums (grey-value input)


@pytest.mark.s15(13)
def test_s15_13_block_functions_use_the_validity_predicate_on_raw_planes():
    """Validity predicate (finite and not -32768) inside the block functions (review LOW 6): a raw plane
    whose no-data pixels hold -32768 in both bands and no pixel with both values at or below -49.9 dB counts
    like the prepared plane; block_sums refuses unclipped planes. Under rule version 4.0 a raw plane is not
    enough in general: pixels at -50 dB in both raw planes are invalid by the floor rule, so the prepared
    plane counts fewer valid pixels, and validity_grid refuses the raw planes."""
    rng = np.random.default_rng(4)
    g = _geom(70, 100, unit=64)
    raw_vv = rng.normal(-20, 4, (70, 100)).astype(np.float32)
    raw_vh = rng.normal(-27, 4, (70, 100)).astype(np.float32)
    nod = rng.random(raw_vv.shape) < 0.3
    raw_vv[nod] = -32768.0
    raw_vh[nod] = -32768.0
    raw_vv[0:16, 0:16] = -32768.0  # a block without a valid pixel
    raw_vh[0:16, 0:16] = -32768.0
    vv, vh = raw_vv.copy(), raw_vh.copy()
    xview3.make_valid(vv, vh)
    assert np.array_equal(xview3.block_valid_counts(raw_vv, g), xview3.block_valid_counts(vv, g))
    for a, b in ((xview3.validity_grid(raw_vv, g), xview3.validity_grid(vv, g)),):
        assert np.array_equal(a.valid_count, b.valid_count) and np.array_equal(a.N, b.N)
        assert np.array_equal(a.unit_mask, b.unit_mask)
    assert xview3.block_valid_counts(raw_vv, g)[0, 0] == 0
    clipped_vv, clipped_vh = np.maximum(raw_vv, -50.0), np.maximum(raw_vh, -50.0)
    clipped_vv[nod | (np.arange(70)[:, None] < 16) & (np.arange(100)[None, :] < 16)] = -32768.0
    clipped_vh[nod | (np.arange(70)[:, None] < 16) & (np.arange(100)[None, :] < 16)] = -32768.0
    assert _same_bits(xview3.block_sums([clipped_vv, clipped_vh], [0.5, 0.5], g),
                      xview3.block_sums([vv, vh], [0.5, 0.5], g))
    # the floor rule: pixels stored at -50 dB in both raw planes (the log floor) are invalid
    fv, fh = raw_vv.copy(), raw_vh.copy()
    fv[40:48, 50:60] = -50.0
    fh[40:48, 50:60] = -50.0
    n_floor = 8 * 10  # every pixel of the box, the former -32768 ones included
    pv, ph = fv.copy(), fh.copy()
    xview3.make_valid(pv, ph)
    assert not np.isfinite(pv[40:48, 50:60]).any()
    assert xview3.block_valid_counts(fv, g).sum() - xview3.block_valid_counts(pv, g).sum() == n_floor > 0
    assert np.array_equal(xview3.validity_grid(pv, g, vh=ph).valid_count, xview3.block_valid_counts(pv, g))
    with pytest.raises(ValueError, match="floor rule"):
        xview3.validity_grid(fv, g, vh=fh)
    raw_vv[30, 30] = -60.0  # a valid value below the clip floor: not a prepared plane
    with pytest.raises(ValueError, match="make_valid"):
        xview3.block_sums([raw_vv, raw_vh], [0.5, 0.5], g)
    with pytest.raises(ValueError, match="make_valid"):
        xview3.validity_grid(raw_vv, g)


def test_block_sums_match_padded_reference(monkeypatch):
    rng = np.random.default_rng(9)
    g = _geom(70, 100, unit=64)
    vv = rng.normal(-20, 4, (70, 100)).astype(np.float32)
    vh = rng.normal(-27, 4, (70, 100)).astype(np.float32)
    vv[rng.random(vv.shape) < 0.2] = -32768
    vv[0:16, 0:16] = np.nan  # a block without a valid pixel
    xview3.make_valid(vv, vh)
    s = xview3.block_sums([vv, vh], [0.5, 0.5], g)
    pv, ph = _padded(vv.astype(np.float64), g), _padded(vh.astype(np.float64), g)
    a = 0.5 * pv + 0.5 * ph
    a[~np.isfinite(a)] = 0.0
    ref = a.reshape(g.block_rows, 16, g.block_cols, 16).sum(axis=(1, 3))
    assert s.dtype == np.float64 and s.shape == (8, 8)
    assert np.allclose(s, ref, rtol=0, atol=1e-9)
    assert s[0, 0] == 0.0 and (s[5:, :] == 0).all() and (s[:, 7:] == 0).all()
    # (VV + VH) / 2 summed equals 0.5 VV + 0.5 VH summed; one plane with weight 1 is the plain sum
    one = xview3.block_sums([vh], [1.0], g)
    b = _padded(vh.astype(np.float64), g)
    b[~np.isfinite(b)] = 0.0
    assert np.allclose(one, b.reshape(8, 16, 8, 16).sum(axis=(1, 3)), rtol=0, atol=1e-9)
    for band in (16, 32, 800):
        monkeypatch.setattr(xview3, "BAND_ROWS", band)
        assert _same_bits(xview3.block_sums([vv, vh], [0.5, 0.5], g, workers=3), s)
    with pytest.raises(ValueError):
        xview3.block_sums([vv], [0.5, 0.5], g)


# ------------------------------------------------------------------ scene folders and headers


def test_locate_scene_layouts(tmp_path):
    gate = xroot.synthetic_gate(tmp_path)
    xs.write_scene(tmp_path, "validation", "flat1", H=40, W=50, with_owi=False)
    xs.write_scene(tmp_path, "validation", "nest1", H=40, W=50, nested=True)
    f1 = xview3.locate_scene(tmp_path, "validation", "flat1", gate=gate)
    assert f1.folder == tmp_path / "validation" / "flat1" and f1.vv.name == "VV_dB.tif" and f1.owi_mask is None
    f2 = xview3.locate_scene(tmp_path, "validation", "nest1", gate=gate)
    assert f2.folder == tmp_path / "validation" / "nest1" / "nest1" and f2.bathymetry.name == "bathymetry.tif"
    # both layouts hold VV: refuse
    xs.write_scene(tmp_path, "validation", "both1", H=40, W=50)
    xs.write_scene(tmp_path, "validation", "both1", H=40, W=50, nested=True)
    with pytest.raises(ValueError):
        xview3.locate_scene(tmp_path, "validation", "both1", gate=gate)
    # G0-X item 3: VV absent -> None, the folder is still found
    xs.write_scene(tmp_path, "public", "novv1", H=40, W=50, with_vv=False, nested=True)
    f3 = xview3.locate_scene(tmp_path, "public", "novv1", gate=gate)
    assert f3.vv is None and f3.vh is not None and f3.folder.name == "novv1"
    with pytest.raises(FileNotFoundError):
        xview3.locate_scene(tmp_path, "public", "missing", gate=gate)
    for bad in ("", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            xview3.scene_dir_candidates(tmp_path, "validation", bad)
    with pytest.raises(ValueError):
        xview3.scene_dir_candidates(tmp_path, "train", "abc")
    assert xview3.scene_dir_candidates("r", "public", "x") == (
        xview3.Path("r") / "public" / "x", xview3.Path("r") / "public" / "x" / "x")


def test_read_headers_and_scene_geometry(tmp_path):
    gate = xroot.synthetic_gate(tmp_path)
    xs.write_scene(tmp_path, "validation", "hd1", H=50, W=70, raster_type=2)
    files = xview3.locate_scene(tmp_path, "validation", "hd1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    assert set(infos) == {"vv", "vh", "bathymetry", "owi_mask"}
    g = xview3.scene_geometry(infos["vv"], "hd1", "validation")
    # PixelIsPoint: the tie point is the centre of pixel (0, 0), so the corner is half a pixel up-left
    assert g.geotransform == (xs.X0 - 5.0, 10.0, 0.0, xs.Y0 + 5.0, 0.0, -10.0)
    assert (g.H, g.W, g.epsg, g.unit) == (50, 70, xs.EPSG, 800)
    assert xview3.scene_geometry(infos["vv"], "hd1", "validation", unit=64).unit == 64
    p = tw.write_tiff(tmp_path / "nogeo.tif", np.zeros((4, 4), np.float16))
    from sarscreen import geotiff
    with pytest.raises(ValueError):
        xview3.scene_geometry(geotiff.parse_tiff(p), "x", "validation")
    with pytest.raises(ValueError):
        xview3.scene_geometry(infos["vv"], "hd1", "holdout")


def test_load_bathymetry_as_read_and_owi_counts(tmp_path):
    gate = xroot.synthetic_gate(tmp_path)
    sc = xs.write_scene(tmp_path, "validation", "ba1", H=300, W=420, land_cols=100, bathy_raster_type=2)
    files = xview3.locate_scene(tmp_path, "validation", "ba1", gate=gate)
    infos = xview3.read_headers(files, gate=gate)
    b = xview3.load_bathymetry(files, infos, gate=gate)
    assert b.values.dtype == np.float32 and np.array_equal(b.values, sc.bathy)
    assert b.values[-1, -1] == -32768.0  # kept as read
    assert b.epsg == xs.EPSG and b.raster_type == "point"
    assert b.geotransform == sc.bathy_geotransform  # half-pixel shift of PixelIsPoint undone by the reader
    assert xview3.load_bathymetry(files, {}, gate=gate).values.shape == sc.bathy.shape  # header parsed here
    owi = xview3.owi_value_counts(files, infos, gate=gate)
    n_land = int((sc.bathy >= 0).sum())
    assert owi == {"present": True, "dtype": "float16", "values": {0.0: sc.bathy.size - n_land, 1.0: n_land},
                   "error": None}
    xs.write_scene(tmp_path, "validation", "ba2", H=40, W=50, with_bathy=False, with_owi=False)
    f2 = xview3.locate_scene(tmp_path, "validation", "ba2", gate=gate)
    assert xview3.load_bathymetry(f2, {}, gate=gate) is None and xview3.owi_value_counts(f2, {}, gate=gate) is None
    # an owiMask the reader cannot decode (LZW) is logged with its error, never raised (no rule uses it)
    tw.write_tiff(f2.folder / "owiMask.tif", np.zeros((3, 3), np.uint8), tag_overrides={259: (tw.SHORT, [5])})
    f2 = xview3.locate_scene(tmp_path, "validation", "ba2", gate=gate)
    r = xview3.owi_value_counts(f2, {}, gate=gate)
    assert r["present"] and r["values"] is None and "C-X1" in r["error"] and "Compression" in r["error"]


# ------------------------------------------------------------------ shoreline contours (s14 C-X3)


C1 = np.array([[10.0, 20.0], [11.0, 21.0], [12.5, 22.0]])
C2 = np.array([[100, 5], [101, 6]], dtype=np.int64)


def test_parse_contours_forms():
    out = xview3.parse_contours(C1)
    assert len(out) == 1 and out[0].dtype == np.float64 and np.array_equal(out[0], C1)
    stacked = xview3.parse_contours(np.stack([C1, C1 + 1]))
    assert len(stacked) == 2 and np.array_equal(stacked[1], C1 + 1)
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = C1, C2
    o = xview3.parse_contours(obj)
    assert [a.shape for a in o] == [(3, 2), (2, 2)] and o[1].dtype == np.float64
    assert [a.shape for a in xview3.parse_contours([C1, [[1, 2]], np.zeros(0)])] == [(3, 2), (1, 2), (0, 2)]
    assert xview3.parse_contours(np.zeros(0)) == [] and xview3.parse_contours(np.empty(0, dtype=object)) == []
    bad_obj2d = np.empty((1, 1), dtype=object)
    bad_obj2d[0, 0] = C1
    for bad in (np.zeros((3, 3)), np.zeros((2, 2, 3)), np.array(["a", "b"]), bad_obj2d, np.zeros((2, 2), bool),
                np.array([[1.0, np.nan]]), [np.zeros((2, 3))], ["text"], {"a": 1}, 3.0):
        with pytest.raises(xview3.ContourFormatError):
            xview3.parse_contours(bad)


def test_read_contour_file_forms_and_missing(tmp_path):
    gate = xroot.synthetic_gate(tmp_path)
    p = xs.write_contour_npy(tmp_path / "a_shoreline.npy", [C1, C2], form="object")
    got = xview3.read_contour_file(p, gate=gate)
    assert len(got) == 2 and np.array_equal(got[0], C1) and np.array_equal(got[1], C2.astype(float))
    p = xs.write_contour_npy(tmp_path / "b_shoreline.npy", [C1], form="numeric")
    assert np.array_equal(xview3.read_contour_file(p, gate=gate)[0], C1)
    p = xs.write_contour_npy(tmp_path / "c_shoreline.npy", [C1, C1 * 2], form="stacked")
    assert len(xview3.read_contour_file(p, gate=gate)) == 2
    assert xview3.read_contour_file(tmp_path / "missing_shoreline.npy", gate=gate) == []
    (tmp_path / "junk_shoreline.npy").write_bytes(b"not numpy")
    with pytest.raises(xview3.ContourFormatError):
        xview3.read_contour_file(tmp_path / "junk_shoreline.npy", gate=gate)
    assert xview3.contour_file_name("abc") == "abc_shoreline.npy"


def _object_npy(payload: bytes, shape=(1,)) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "|O", "fortran_order": False, "shape": shape})
    return buf.getvalue() + payload


def test_read_contour_file_numpy1_pickle_and_foreign_globals(tmp_path):
    """Object arrays written by numpy 1.x name numpy.core.multiarray (protocol 3, GLOBAL opcode); the
    restricted unpickler admits them. A pickle that names any other global (here os.system) is
    refused before the global is resolved, so nothing is called."""
    gate = xroot.synthetic_gate(tmp_path)
    arr = np.empty(2, dtype=object)
    arr[0], arr[1] = C1, C2.astype(float)
    data = pickle.dumps(arr, protocol=3)
    assert b"numpy._core.multiarray\n_reconstruct" in data
    old = data.replace(b"numpy._core.multiarray\n", b"numpy.core.multiarray\n")
    p = tmp_path / "old_shoreline.npy"
    p.write_bytes(_object_npy(old, (2,)))
    got = xview3.read_contour_file(p, gate=gate)
    assert len(got) == 2 and np.array_equal(got[1], C2.astype(float))

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo should-never-run",))

    evil = pickle.dumps(np.array([Evil()], dtype=object), protocol=3)
    p = tmp_path / "evil_shoreline.npy"
    p.write_bytes(_object_npy(evil, (1,)))
    with pytest.raises(xview3.ContourFormatError, match="not admitted"):
        xview3.read_contour_file(p, gate=gate)
    p.write_bytes(_object_npy(pickle.dumps(np.array([C1], dtype=object), protocol=3), (5,)))
    with pytest.raises(xview3.ContourFormatError, match="header"):
        xview3.read_contour_file(p, gate=gate)


def test_read_contour_from_archive(tmp_path):
    gate = xroot.synthetic_gate(tmp_path)
    arch = xs.write_shoreline_archive(tmp_path / "validation.tar.gz", {"s1": [C1, C2], "s2": [C2]},
                                      prefix="validation/")
    got = xview3.read_contour_from_archive(arch, "s1", gate=gate)
    assert len(got) == 2 and np.array_equal(got[0], C1)
    assert xview3.read_contour_from_archive(arch, "s3", gate=gate) == []  # zero members: no contour
    many = xview3.read_contours_from_archive(arch, ["s2", "s3", "s1"], gate=gate)
    assert list(many) == ["s2", "s3", "s1"] and many["s3"] == [] and len(many["s1"]) == 2
    dup = xs.write_shoreline_archive(tmp_path / "dup.tar.gz", {"s1": [C1]}, prefix="a/",
                                     extra_members=[("b/s1_shoreline.npy", xs.contour_npy_bytes([C2]))])
    with pytest.raises(xview3.ContourFormatError, match="two members"):
        xview3.read_contour_from_archive(dup, "s1", gate=gate)
    assert len(xview3.read_contour_from_archive(dup, "zz", gate=gate)) == 0
    for name in ("../s9_shoreline.npy", "/abs/s9_shoreline.npy", "ok/../../x.npy"):
        bad = xs.write_shoreline_archive(tmp_path / "bad.tar.gz", {"s1": [C1]},
                                         extra_members=[(name, xs.contour_npy_bytes([C2]))])
        with pytest.raises(xview3.ContourFormatError, match="unsafe"):
            xview3.read_contour_from_archive(bad, "s1", gate=gate)
    lnk = tmp_path / "link.tar.gz"
    with tarfile.open(lnk, "w:gz") as tf:
        info = tarfile.TarInfo("s1_shoreline.npy")
        info.type, info.linkname = tarfile.SYMTYPE, "elsewhere.npy"
        tf.addfile(info)
    with pytest.raises(xview3.ContourFormatError, match="regular file"):
        xview3.read_contour_from_archive(lnk, "s1", gate=gate)
    with pytest.raises(FileNotFoundError):
        xview3.read_contour_from_archive(tmp_path / "absent.tar.gz", "s1", gate=gate)


# ------------------------------------------------------------------ footprints and regions


def test_scene_footprint_and_region():
    g = _geom(1000, 1300)
    fp = xview3.scene_footprint(g)
    assert fp == geo.footprint_lonlat(g)
    assert fp[0] < fp[2] and fp[1] < fp[3] and xview3.scene_region(fp) == "Adriatic"
    # the four raster corners (pixel corners (0, 0), (W, 0), (0, H), (W, H)) through the UTM inverse
    lon, lat = geo.utm_to_lonlat(np.array([xs.X0, xs.X0 + 13000.0, xs.X0, xs.X0 + 13000.0]),
                                 np.array([xs.Y0, xs.Y0, xs.Y0 - 10000.0, xs.Y0 - 10000.0]), 33, True)
    assert np.allclose(fp, (lon.min(), lat.min(), lon.max(), lat.max()), rtol=0, atol=1e-12)
    norway = SceneGeometry("n1", "public", 500, 500, (420000.0, 10.0, 0.0, 7320000.0, 0.0, -10.0), 32633)
    assert xview3.scene_region(xview3.scene_footprint(norway)) == "Norway"


# ------------------------------------------------------------------ s15 (13): caches


@pytest.mark.s15(13)
def test_s15_13_cache_round_trip(tmp_path):
    g = _geom(1000, 1300)
    vv = np.zeros((1000, 1300), np.float32)
    vv[:, :300] = np.nan
    vg = xview3.validity_grid(vv, g)
    p = xview3.cache_path(tmp_path / "cache", "s1", "validity")
    assert p == tmp_path / "cache" / "s1" / "validity.npz"
    arrays = {"valid_count": vg.valid_count, "N": vg.N, "unit_mask": vg.unit_mask, "rblock_raw": vg.rblock_raw}
    meta = {"scene_id": "s1", "H": 1000, "W": 1300, "geotransform": list(GT), "epsg": xs.EPSG}
    digest = xview3.save_cache(p, arrays, meta)
    assert digest == hashlib.sha256(p.read_bytes()).hexdigest() == xview3.sha256_file(p)
    assert not p.with_name(p.name + ".partial").exists()
    shapes = {"valid_count": (100, 100), "N": (100, 100), "unit_mask": (2, 2), "rblock_raw": (2, 2)}
    got, m = xview3.load_cache(p, shapes)
    assert m == meta and set(got) == set(arrays)
    for k, v in arrays.items():
        assert got[k].dtype == v.dtype and np.array_equal(got[k], v)
    with pytest.raises(ValueError):
        xview3.load_cache(p, {"N": (100, 99)})
    with pytest.raises(KeyError):
        xview3.load_cache(p, {"L_V1": (100, 100)})
    np.savez(tmp_path / "nometa.npz", a=np.zeros(2))
    with pytest.raises(KeyError):
        xview3.load_cache(tmp_path / "nometa.npz")
    with pytest.raises(TypeError):
        xview3.save_cache(tmp_path / "o.npz", {"o": np.array([None], dtype=object)}, {})
    with pytest.raises(ValueError):
        xview3.save_cache(tmp_path / "n.npz", {"a": np.zeros(2)}, {"x": float("nan")})
    with pytest.raises(ValueError):
        xview3.save_cache(tmp_path / "r.npz", {xview3.META_KEY: np.zeros(2)}, {})
    for bad in (("..", "x"), ("s1", "a/b")):
        with pytest.raises(ValueError):
            xview3.cache_path(tmp_path, *bad)


def test_caches_refuse_the_real_folders(monkeypatch):
    hits = xs.real_folder_spy(monkeypatch)
    for p in (xroot.REAL_DATA_ROOT / "c.npz", xroot.REAL_LISTS_DIR / "c.npz"):
        if p.parent == xroot.REAL_DATA_ROOT:  # D3: no list-folder path is passed to a writer, even in a test
            with pytest.raises(xroot.DataAccessRefused):
                xview3.save_cache(p, {"a": np.zeros(1)}, {})
        with pytest.raises(xroot.DataAccessRefused):
            xview3.load_cache(p)
        with pytest.raises(xroot.DataAccessRefused):
            xview3.sha256_file(p)
    assert hits == []


def test_loaders_refuse_paths_outside_the_gate_root(tmp_path):
    xs.write_scene(tmp_path / "a", "validation", "g1", H=40, W=50)
    gate = xroot.synthetic_gate(tmp_path / "b")
    with pytest.raises(xroot.DataAccessRefused):
        xview3.locate_scene(tmp_path / "a", "validation", "g1", gate=gate)
    files = xview3.locate_scene(tmp_path / "a", "validation", "g1", gate=xroot.synthetic_gate(tmp_path / "a"))
    for call in (lambda: xview3.read_headers(files, gate=gate), lambda: xview3.decode_scene(files, {}, gate=gate),
                 lambda: xview3.load_bathymetry(files, {}, gate=gate),
                 lambda: xview3.owi_value_counts(files, {}, gate=gate)):
        with pytest.raises(xroot.DataAccessRefused):
            call()
    hash_gate = xroot.synthetic_gate(tmp_path / "a", purpose="hash")
    with pytest.raises(xroot.DataAccessRefused):
        xview3.read_headers(files, gate=hash_gate)
