"""Numpy GeoTIFF reader (sarscreen.geotiff): round trips, independent cross-checks against OpenCV
and Pillow (both built on libtiff), hand-built byte-level fixtures, edge tiles, row bands, sparse
blocks, refused variants (contingent C-X1), malformed files and georeferencing."""

import io
import itertools
import struct
import warnings
import zlib

import numpy as np
import pytest

from sarscreen import geotiff as gt

import _tiffwrite as tw

cv2 = pytest.importorskip("cv2")
PIL_Image = pytest.importorskip("PIL.Image")
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:  # pragma: no cover - older OpenCV builds
    pass

DTYPES = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8"]
CODECS = [(1, 1), (8, 1), (8, 2), (8, 3), (32946, 1), (32946, 2), (32773, 1)]  # (compression, predictor)
LAYOUTS = {"strip": dict(rows_per_strip=5), "tile": dict(tile=(16, 32))}


def _array(dtype, shape=(37, 53), seed=0):
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt.kind == "f":
        a = rng.normal(-20.0, 30.0, shape).astype(dt)
        a.flat[::97] = -32768.0
        return a
    info = np.iinfo(dt)
    lo = info.min if dt.kind == "i" else 0
    return rng.integers(lo, info.max, size=shape, dtype=dt, endpoint=True)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))


# ------------------------------------------------------------------ round trips


GRID = [(d, c, p) for d in DTYPES for c, p in CODECS if p != 3 or np.dtype(d).kind == "f"]


@pytest.mark.s15(9)
@pytest.mark.parametrize("dtype,comp,pred", GRID, ids=[f"{d}-c{c}p{p}" for d, c, p in GRID])
def test_round_trip_grid(tmp_path, dtype, comp, pred):
    a = _array(dtype)
    for bo, big, layout, threads in itertools.product("<>", (False, True), LAYOUTS, (1, 3)):
        p = tw.write_tiff(tmp_path / "t.tif", a, byteorder=bo, bigtiff=big, compression=comp, predictor=pred,
                          **LAYOUTS[layout])
        info = gt.parse_tiff(p)
        assert (info.byteorder, info.bigtiff, info.layout, info.compression) == (bo, big, layout, comp)
        assert info.effective_predictor == pred
        got = gt.read_geotiff(p, out_dtype=None, threads=threads)
        assert _same(got, a), (bo, big, layout, threads)
        f32 = gt.read_geotiff(p, threads=threads)
        assert f32.dtype == np.float32
        assert np.array_equal(f32, a.astype(np.float32), equal_nan=True)


@pytest.mark.s15(9)
@pytest.mark.parametrize("variant", [
    dict(write_rows_per_strip=False),  # RowsPerStrip absent: one strip = whole image
    dict(rows_per_strip=1000),  # RowsPerStrip > height: clamped
    dict(rows_per_strip=1),
    dict(rows_per_strip=6, last_strip_full=True, pad_value=99),  # last strip stored full height
    dict(rows_per_strip=6, last_strip_full=True, pad_value=99, compression=8, predictor=2),
    dict(rows_per_strip=4, ifd_first=False),  # IFD after the image data
    dict(rows_per_strip=4, block_order="reverse"),  # strips stored in reverse file order
    dict(tile=(16, 16), block_order="reverse"),
    dict(rows_per_strip=4, overviews=2),  # overview IFDs are counted and ignored
    dict(rows_per_strip=4, offset_type=tw.SHORT),  # SHORT offsets (small file)
    dict(rows_per_strip=4, bigtiff=True, offset_type=tw.LONG),  # LONG offsets in a BigTIFF
    dict(rows_per_strip=4, bigtiff=True, offset_type=tw.LONG8),
    dict(rows_per_strip=4, tag_overrides={284: (tw.SHORT, [2])}),  # planar 2 with one sample: irrelevant
    dict(rows_per_strip=4, compression=1, tag_overrides={317: (tw.SHORT, [2])}),  # predictor tag ignored
    dict(rows_per_strip=4, compression=32773, tag_overrides={317: (tw.SHORT, [3])}),
], ids=lambda v: "-".join(f"{k}={v[k]}" for k in v)[:60])
def test_layout_variants(tmp_path, variant):
    a = _array("i2", shape=(23, 19), seed=3)
    p = tw.write_tiff(tmp_path / "v.tif", a, **variant)
    info = gt.parse_tiff(p)
    assert info.n_ifds == 1 + variant.get("overviews", 0)
    assert _same(gt.read_geotiff(p, out_dtype=None, threads=2), a)


def test_planar2_with_one_sample_parses_as_given(tmp_path):
    a = _array("u2", shape=(9, 7))
    p = tw.write_tiff(tmp_path / "p.tif", a, tag_overrides={284: (tw.SHORT, [2])})
    assert gt.parse_tiff(p).planar_config == 2
    assert gt.unsupported_reason(gt.parse_tiff(p)) is None


def test_many_small_chunks_and_threads(tmp_path, monkeypatch):
    """Force many read units (contiguous runs split into chunks) and check threads agree."""
    a = _array("f2", shape=(61, 45), seed=5)
    for kw in (dict(rows_per_strip=3), dict(rows_per_strip=3, block_order="reverse"), dict(tile=(16, 16)),
               dict(rows_per_strip=3, compression=8, predictor=3)):
        p = tw.write_tiff(tmp_path / "c.tif", a, **kw)
        monkeypatch.setattr(gt, "_CHUNK_BYTES", 200)
        r1 = gt.read_geotiff(p, threads=1)
        r4 = gt.read_geotiff(p, threads=4)
        n4 = gt.read_geotiff(p, threads=4, out_dtype=None)  # direct path into the output buffer
        monkeypatch.setattr(gt, "_CHUNK_BYTES", 4 << 20)
        assert np.array_equal(r1, a.astype(np.float32)) and np.array_equal(r4, r1)
        assert _same(n4, a)


@pytest.mark.s15(9)
def test_xview3_like_float16_db_plane(tmp_path):
    """float16 dB with a -32768 no-data wedge, GDAL_NODATA and UTM GeoKeys (A_facts_licence 3.3)."""
    rng = np.random.default_rng(7)
    vv = rng.normal(-18.0, 3.0, (90, 130)).astype(np.float16)
    vh = (vv - 7.0).astype(np.float16)
    wedge = np.add.outer(np.arange(90), np.arange(130)) < 40
    vv[wedge] = -32768.0
    vh[wedge] = -32768.0
    vh[50, 60] = np.nan
    geo = dict(epsg=32633, model_type=1, raster_type=1, pixel_scale=(10.0, 10.0, 0.0),
               tiepoint=(0, 0, 0, 455000.0, 4810000.0, 0), citation="WGS 84 / UTM zone 33N")
    pv = tw.write_tiff(tmp_path / "VV_dB.tif", vv, rows_per_strip=1, nodata=-32768, geo=geo)
    ph = tw.write_tiff(tmp_path / "VH_dB.tif", vh, rows_per_strip=1, nodata=-32768, geo=geo)
    info = gt.parse_tiff(pv)
    assert info.nodata == -32768.0 and info.epsg == 32633 and info.raster_type == "area"
    assert info.geotransform == (455000.0, 10.0, 0.0, 4810000.0, 0.0, -10.0)
    assert info.geokeys[3073] == "WGS 84 / UTM zone 33N"
    a, b = gt.read_geotiff(pv), gt.read_geotiff(ph)
    assert a.dtype == np.float32 and a[0, 0] == -32768.0
    m = gt.valid_mask(a, b)
    expect = ~wedge
    expect[50, 60] = False
    assert np.array_equal(m, expect)


# ------------------------------------------------------------------ independent cross-checks

XC_SHAPE = (101, 150)  # tiles 64 x 48 do not divide it
XC_LAYOUTS = {"strip": dict(rows_per_strip=7), "tile": dict(tile=(64, 48))}
XC_CODECS = [(1, 1), (8, 1), (8, 2), (8, 3), (32773, 1)]


def _xc_variants(dtype, byteorders="<>", bigtiffs=(False, True), codecs=XC_CODECS):
    for bo, big, layout, (comp, pred) in itertools.product(byteorders, bigtiffs, XC_LAYOUTS, codecs):
        if pred == 3 and np.dtype(dtype).kind != "f":
            continue
        yield dict(byteorder=bo, bigtiff=big, compression=comp, predictor=pred, **XC_LAYOUTS[layout])


def _pillow_read(buf):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(PIL_Image.open(io.BytesIO(buf)))


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "i4", "f4", "f8"])
def test_cross_check_opencv_reads_our_files(tmp_path, dtype):
    """OpenCV (libtiff) decodes every variant of these dtypes: both byte orders, classic and BigTIFF,
    strips and cropped tiles, none / deflate / PackBits, predictors 2 and 3."""
    a = _array(dtype, XC_SHAPE, seed=11)
    n = 0
    for kw in _xc_variants(dtype):
        buf = tw.encode_tiff(a, **kw)
        ref = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
        assert ref is not None, kw
        p = tmp_path / "x.tif"
        p.write_bytes(buf)
        ours = gt.read_geotiff(p, out_dtype=None)
        assert ref.dtype == ours.dtype and np.array_equal(ref, ours), kw
        assert _same(ours, a), kw
        n += 1
    assert n >= 32


@pytest.mark.parametrize("dtype", ["u1", "u2", "i2", "u4", "i4", "f4"])
def test_cross_check_pillow_reads_our_files(tmp_path, dtype):
    """Pillow: II files in every codec (classic and BigTIFF) and MM uncompressed classic files.
    (Pillow mis-decodes big-endian compressed data and opens neither MM BigTIFF nor MM uint32, so
    those are covered by OpenCV only; big-endian uint32 is read by neither library.)"""
    a = _array(dtype, XC_SHAPE, seed=12)
    variants = list(_xc_variants(dtype, byteorders="<"))
    if dtype != "u4":  # Pillow does not open big-endian uint32
        variants += list(_xc_variants(dtype, byteorders=">", bigtiffs=(False,), codecs=[(1, 1)]))
    for kw in variants:
        buf = tw.encode_tiff(a, **kw)
        ref = _pillow_read(buf)
        p = tmp_path / "x.tif"
        p.write_bytes(buf)
        ours = gt.read_geotiff(p, out_dtype=None)
        # Pillow returns uint32 as int32 (mode "I"): compare after a wrapping cast to our dtype
        assert ref.shape == ours.shape and np.array_equal(ref.astype(ours.dtype), ours), kw
        assert _same(ours, a), kw


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "i4", "f4", "f8"])
@pytest.mark.parametrize("compression,predictor", [(1, 1), (8, 1), (8, 2), (32946, 1), (32773, 1)])
@pytest.mark.parametrize("rps", [7, 101])
def test_cross_check_opencv_written_files(tmp_path, dtype, compression, predictor, rps):
    """Files written by OpenCV (libtiff) are read identically (OpenCV stores floats uncompressed)."""
    a = _array(dtype, XC_SHAPE, seed=13)
    p = str(tmp_path / "cv.tif")
    params = [cv2.IMWRITE_TIFF_COMPRESSION, compression, cv2.IMWRITE_TIFF_PREDICTOR, predictor,
              cv2.IMWRITE_TIFF_ROWSPERSTRIP, rps]
    assert cv2.imwrite(p, a, params)
    info = gt.parse_tiff(p)
    assert info.rows_per_strip == rps and not info.tiled
    assert _same(gt.read_geotiff(p, out_dtype=None), a)


PIL_WRITES = [(d, c, p, b) for d in ["u1", "u2", "i4", "f4"]
              for c in ["raw", "tiff_deflate", "tiff_adobe_deflate", "packbits"] for p in [None, 2, 3]
              for b in [False, True]
              if not (p == 3 and d != "f4" and c.endswith("deflate"))]  # libtiff refuses that combination


@pytest.mark.parametrize("dtype,compression,predictor,big", PIL_WRITES,
                         ids=[f"{d}-{c}-p{p}-{'big' if b else 'classic'}" for d, c, p, b in PIL_WRITES])
def test_cross_check_pillow_written_files(tmp_path, dtype, compression, predictor, big):
    """Files written by Pillow (its own writer for raw data, libtiff otherwise), including float32 with
    deflate and predictor 3 or 2, and raw data carrying a Predictor tag that libtiff ignores."""
    a = _array(dtype, XC_SHAPE, seed=14)
    p = tmp_path / "pil.tif"
    kw = dict(compression=compression)
    if predictor:
        kw["tiffinfo"] = {317: predictor}
    if big:
        kw["big_tiff"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PIL_Image.fromarray(a).save(p, **kw)
    info = gt.parse_tiff(p)
    if predictor:
        assert info.predictor == predictor
    assert _same(gt.read_geotiff(p, out_dtype=None), a)


# ------------------------------------------------------------------ hand-built byte-level fixtures


def _hand_tiff(bo, width, height, bits, sample_format, compression, predictor, data: bytes) -> bytes:
    """One strip, every tag value inline; written with struct only (no project code)."""
    entries = [(256, 3, width), (257, 3, height), (258, 3, bits), (259, 3, compression), (262, 3, 1),
               (273, 4, None), (277, 3, 1), (278, 3, height), (279, 4, len(data)), (284, 3, 1)]
    if predictor != 1:
        entries.append((317, 3, predictor))
    entries.append((339, 3, sample_format))
    data_off = 8 + 2 + 12 * len(entries) + 4
    out = (b"II" if bo == "<" else b"MM") + struct.pack(bo + "HI", 42, 8) + struct.pack(bo + "H", len(entries))
    for tag, typ, val in entries:
        val = data_off if val is None else val
        if typ == 3:
            out += struct.pack(bo + "HHIH", tag, typ, 1, val) + b"\0\0"  # SHORT left-justified in the field
        else:
            out += struct.pack(bo + "HHII", tag, typ, 1, val)
    out += struct.pack(bo + "I", 0)
    assert len(out) == data_off
    return out + data


# Two rows of three float16 samples and their IEEE 754 binary16 bit patterns:
#   row 0: 1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800
#   row 1: 65504 (largest finite) = 0x7BFF, -0.0 = 0x8000, 2**-24 (smallest subnormal) = 0x0001
HALF_VALUES = np.array([[1.0, -2.0, 0.5], [65504.0, -0.0, 2.0 ** -24]])
# Floating-point predictor (Adobe TIFF Technical Note 3), worked by hand, row by row:
#   1. byte planes, most significant byte of every sample first, then the low bytes:
#        row 0: 3C C0 38 | 00 00 00        row 1: 7B 80 00 | FF 00 01
#   2. horizontal differencing over the 6 bytes of the row, modulo 256 (first byte kept):
#        row 0: 3C, C0-3C=84, 38-C0=78, 00-38=C8, 00-00=00, 00-00=00
#        row 1: 7B, 80-7B=05, 00-80=80, FF-00=FF, 00-FF=01, 01-00=01
HAND_PRED3 = bytes.fromhex("3C8478C80000" "7B0580FF0101")


@pytest.mark.parametrize("bo", ["<", ">"])
def test_hand_fixture_float16_predictor3(tmp_path, bo):
    p = tmp_path / "pred3.tif"
    p.write_bytes(_hand_tiff(bo, 3, 2, 16, 3, 8, 3, zlib.compress(HAND_PRED3)))
    info = gt.parse_tiff(p)
    assert (info.width, info.height, info.bits_per_sample, info.predictor) == (3, 2, 16, 3)
    got = gt.read_geotiff(p, out_dtype=None)
    assert got.dtype == np.float16
    assert np.array_equal(got.astype(np.float64), HALF_VALUES)
    assert np.signbit(got[1, 1]) and not np.signbit(got[0, 0])
    assert got.view(np.uint16).tolist() == [[0x3C00, 0xC000, 0x3800], [0x7BFF, 0x8000, 0x0001]]


def test_writer_predictor3_matches_hand_bytes():
    """The test writer's encoder reproduces the hand-worked bytes (so the grid tests are anchored)."""
    vals = HALF_VALUES.astype(np.float16)
    assert tw.predict(vals, 3, np.dtype("<f2")) == HAND_PRED3
    assert tw.predict(vals, 3, np.dtype(">f2")) == HAND_PRED3  # byte order does not change the planes


@pytest.mark.parametrize("bo", ["<", ">"])
def test_hand_fixture_float16_uncompressed(tmp_path, bo):
    """Plain binary16 samples in the file byte order: 0x3C00 is stored 00 3C in II and 3C 00 in MM."""
    words = [0x3C00, 0xC000, 0x3800, 0x7BFF, 0x8000, 0x0001]
    data = b"".join(struct.pack(bo + "H", w) for w in words)
    p = tmp_path / "half.tif"
    p.write_bytes(_hand_tiff(bo, 3, 2, 16, 3, 1, 1, data))
    got = gt.read_geotiff(p)
    assert got.dtype == np.float32
    assert np.array_equal(got.astype(np.float64), HALF_VALUES)


@pytest.mark.parametrize("bo", ["<", ">"])
def test_hand_fixture_int16_predictor2(tmp_path, bo):
    """Horizontal differencing on int16 values with wraparound, worked by hand:
    samples 100, -200, 32767, -32768 -> differences 100, -300, 32967 = -32569 (mod 2**16), -65535 = 1."""
    diffs = [100, -300, -32569, 1]
    data = zlib.compress(b"".join(struct.pack(bo + "h", d) for d in diffs))
    p = tmp_path / "pred2.tif"
    p.write_bytes(_hand_tiff(bo, 4, 1, 16, 2, 8, 2, data))
    assert gt.read_geotiff(p, out_dtype=None).tolist() == [[100, -200, 32767, -32768]]


def test_packbits_decoder_on_spec_example():
    """TIFF 6.0 section 9 example: packed bytes and their unpacked form."""
    packed = bytes.fromhex("FEAA" "0280002A" "FDAA" "0380002A22" "F7AA")
    unpacked = bytes.fromhex("AAAAAA80002AAAAAAAAA80002A22AAAAAAAAAAAAAAAAAAAA")
    assert gt.packbits_decode(packed, len(unpacked)) == unpacked
    assert gt.packbits_decode(tw.packbits_encode(unpacked), len(unpacked)) == unpacked
    rng = np.random.default_rng(0)
    for _ in range(20):
        raw = bytes(rng.choice([0, 1, 255], size=int(rng.integers(1, 700))).astype(np.uint8))
        assert gt.packbits_decode(tw.packbits_encode(raw), len(raw)) == raw


# ------------------------------------------------------------------ edge tiles, row bands, sparse blocks


@pytest.mark.parametrize("compression,predictor", [(1, 1), (8, 2), (32773, 1)])
def test_edge_tiles_are_cropped(tmp_path, compression, predictor):
    a = _array("u2", shape=(100, 70), seed=21) % 50000
    p = tw.write_tiff(tmp_path / "e.tif", a, tile=(32, 48), compression=compression, predictor=predictor,
                      pad_value=65535)
    info = gt.parse_tiff(p)
    assert info.tiled and info.offsets.size == 3 * 3 == info.n_blocks
    got = gt.read_geotiff(p, out_dtype=None)
    assert got.shape == (100, 70) and _same(got, a)
    assert not (got == 65535).any()


@pytest.mark.parametrize("kw", [dict(rows_per_strip=7), dict(rows_per_strip=7, compression=8, predictor=2),
                                dict(rows_per_strip=7, compression=32773), dict(tile=(16, 16)),
                                dict(tile=(16, 32), compression=8, predictor=3),
                                dict(rows_per_strip=7, block_order="reverse")],
                         ids=["strip", "strip-deflate", "strip-packbits", "tile", "tile-deflate-p3", "strip-rev"])
def test_row_bands_equal_slices(tmp_path, kw):
    a = _array("f4", shape=(61, 45), seed=22)
    p = tw.write_tiff(tmp_path / "b.tif", a, **kw)
    full = gt.read_geotiff(p)
    for r0, r1 in [(0, 1), (3, 10), (6, 8), (13, 14), (14, 30), (0, 61), (60, 61), (20, 20), (31, 47)]:
        for threads in (1, 3):
            band = gt.read_geotiff(p, rows=(r0, r1), threads=threads)
            assert band.shape == (r1 - r0, 45)
            assert np.array_equal(band, full[r0:r1], equal_nan=True), (r0, r1)
    with pytest.raises(ValueError):
        gt.read_geotiff(p, rows=(10, 62))
    with pytest.raises(ValueError):
        gt.read_geotiff(p, rows=(5, 4))


@pytest.mark.parametrize("compression", [1, 8])
def test_sparse_tiles_filled_with_nodata(tmp_path, compression):
    a = _array("f2", shape=(40, 50), seed=23)  # 3 x 4 tiles of 16 x 16
    p = tw.write_tiff(tmp_path / "s.tif", a, tile=(16, 16), compression=compression, sparse=[1, 6], nodata=-32768)
    info = gt.parse_tiff(p)
    assert info.offsets[1] == 0 and info.bytecounts[6] == 0
    got = gt.read_geotiff(p)
    expect = a.astype(np.float32)
    expect[0:16, 16:32] = -32768.0  # tile 1 = row 0, column 1
    expect[16:32, 32:48] = -32768.0  # tile 6 = row 1, column 2
    assert np.array_equal(got, expect)
    band = gt.read_geotiff(p, rows=(10, 20))
    assert np.array_equal(band, expect[10:20])
    # without GDAL_NODATA the fill is 0
    p0 = tw.write_tiff(tmp_path / "s0.tif", a, tile=(16, 16), compression=compression, sparse=[1, 6])
    expect[0:16, 16:32] = 0.0
    expect[16:32, 32:48] = 0.0
    assert np.array_equal(gt.read_geotiff(p0), expect)


def test_sparse_strips_and_integer_nodata(tmp_path):
    a = _array("u1", shape=(20, 9), seed=24)
    p = tw.write_tiff(tmp_path / "s.tif", a, rows_per_strip=6, sparse=[1, 3], nodata=255)
    expect = a.copy()
    expect[6:12] = 255
    expect[18:20] = 255  # last strip is short
    assert _same(gt.read_geotiff(p, out_dtype=None), expect)
    bad = tw.write_tiff(tmp_path / "bad.tif", a, rows_per_strip=6, sparse=[1], nodata=-1)
    with pytest.raises(gt.TiffFormatError, match="not representable"):
        gt.read_geotiff(bad)
    # the unrepresentable nodata only matters where a sparse block is read
    assert _same(gt.read_geotiff(bad, rows=(0, 6), out_dtype=None), a[:6])


# ------------------------------------------------------------------ refused variants (contingent C-X1)

UNSUPPORTED = [
    ("LZW", {259: (tw.SHORT, [5])}, "Compression (tag 259) = 5 (LZW)"),
    ("old JPEG", {259: (tw.SHORT, [6])}, "= 6"),
    ("JPEG", {259: (tw.SHORT, [7])}, "Compression (tag 259) = 7 (JPEG)"),
    ("ZSTD", {259: (tw.LONG, [50000])}, "= 50000 (ZSTD)"),
    ("LERC", {259: (tw.LONG, [34887])}, "= 34887 (LERC)"),
    ("LZMA", {259: (tw.LONG, [34925])}, "= 34925 (LZMA)"),
    ("WebP", {259: (tw.LONG, [50001])}, "= 50001 (WebP)"),
    ("JPEG XL GDAL", {259: (tw.LONG, [50002])}, "= 50002 (JPEG XL"),
    ("JPEG XL", {259: (tw.LONG, [52546])}, "= 52546 (JPEG XL)"),
    ("CCITT", {259: (tw.SHORT, [3])}, "= 3 (CCITT Group 3)"),
    ("unknown codec", {259: (tw.SHORT, [9999])}, "= 9999 (unknown codec)"),
    ("3 samples", {277: (tw.SHORT, [3]), 258: (tw.SHORT, [16, 16, 16])}, "SamplesPerPixel (tag 277) = 3"),
    ("planar 2, 2 samples", {277: (tw.SHORT, [2]), 284: (tw.SHORT, [2])}, "SamplesPerPixel (tag 277) = 2"),
    ("planar 3", {284: (tw.SHORT, [3])}, "PlanarConfiguration (tag 284) = 3"),
    ("fill order 2", {266: (tw.SHORT, [2])}, "FillOrder (tag 266) = 2"),
    ("1 bit", {258: (tw.SHORT, [1])}, "BitsPerSample (tag 258) = 1"),
    ("4 bits", {258: (tw.SHORT, [4])}, "BitsPerSample (tag 258) = 4"),
    ("12 bits", {258: (tw.SHORT, [12])}, "BitsPerSample (tag 258) = 12"),
    ("24 bits", {258: (tw.SHORT, [24])}, "BitsPerSample (tag 258) = 24"),
    ("8-bit float", {258: (tw.SHORT, [8]), 339: (tw.SHORT, [3])}, "no 8-bit IEEE float"),
    ("void samples", {339: (tw.SHORT, [4])}, "SampleFormat (tag 339) = 4"),
    ("complex int", {339: (tw.SHORT, [5])}, "SampleFormat (tag 339) = 5"),
    ("complex float", {339: (tw.SHORT, [6])}, "SampleFormat (tag 339) = 6"),
    ("unequal bits", {258: (tw.SHORT, [16, 8])}, "unequal per sample"),
    ("predictor 4", {259: (tw.SHORT, [8]), 317: (tw.SHORT, [4])}, "Predictor (tag 317) = 4"),
    ("predictor 3 on int", {259: (tw.SHORT, [8]), 317: (tw.SHORT, [3])}, "Predictor (tag 317) = 3 with SampleFormat"),
]


@pytest.mark.s15(9)
@pytest.mark.parametrize("name,overrides,needle", UNSUPPORTED, ids=[u[0] for u in UNSUPPORTED])
def test_unsupported_variants_raise_c_x1(tmp_path, name, overrides, needle):
    a = _array("u2", shape=(8, 6), seed=31)
    p = tw.write_tiff(tmp_path / "u.tif", a, rows_per_strip=4, tag_overrides=overrides)
    info = gt.parse_tiff(p)  # parsing (and so footprints) still works
    assert gt.unsupported_reason(info) is not None
    for call in (lambda: gt.read_geotiff(p), lambda: gt.check_supported(info), lambda: info.dtype):
        with pytest.raises(gt.UnsupportedTiffError) as exc:
            call()
        msg = str(exc.value)
        assert needle in msg
        assert "contingent C-X1" in msg
        assert "the author decides whether to approve installing tifffile and imagecodecs" in msg


# ------------------------------------------------------------------ malformed files


def test_malformed_files_raise_format_error(tmp_path):
    a = _array("u2", shape=(10, 8), seed=41)
    good = tw.encode_tiff(a, rows_per_strip=5)
    cases = {
        "not_tiff": b"PK\x03\x04" + b"\0" * 20,
        "bad_version": b"II" + struct.pack("<HI", 44, 8) + b"\0" * 20,
        "short": b"II*",
        "ifd_outside": b"II" + struct.pack("<HI", 42, 10 ** 6),
        "truncated_data": good[:-30],
        "bad_bigtiff": b"II" + struct.pack("<HHHQ", 43, 4, 0, 16) + b"\0" * 8,
    }
    for name, data in cases.items():
        p = tmp_path / f"{name}.tif"
        p.write_bytes(data)
        with pytest.raises(gt.TiffFormatError):
            gt.read_geotiff(p)

    # strip count inconsistent with RowsPerStrip
    p = tw.write_tiff(tmp_path / "count.tif", a, rows_per_strip=5, tag_overrides={278: (tw.LONG, [3])})
    with pytest.raises(gt.TiffFormatError, match="strips"):
        gt.read_geotiff(p)
    # uncompressed strip byte count smaller than its rows
    buf = bytearray(tw.encode_tiff(a, rows_per_strip=10))
    info = gt.parse_tiff(_write(tmp_path / "ok.tif", bytes(buf)))
    assert info.bytecounts[0] == 160
    p = tw.write_tiff(tmp_path / "small.tif", a, rows_per_strip=10, tag_overrides={})
    data = bytearray(p.read_bytes())
    _patch_tag(data, 279, 100)
    p.write_bytes(bytes(data))
    with pytest.raises(gt.TiffFormatError, match="truncated"):
        gt.read_geotiff(p)
    # corrupt deflate stream
    p = tw.write_tiff(tmp_path / "z.tif", a, rows_per_strip=10, compression=8)
    data = bytearray(p.read_bytes())
    off = gt.parse_tiff(p).offsets[0]
    data[off:off + 4] = b"\xff\xff\xff\xff"
    p.write_bytes(bytes(data))
    with pytest.raises(gt.TiffFormatError):
        gt.read_geotiff(p)
    # bad GDAL_NODATA text
    p = tw.write_tiff(tmp_path / "nd.tif", a, nodata="abc")
    with pytest.raises(gt.TiffFormatError, match="GDAL_NODATA"):
        gt.parse_tiff(p)


def _write(path, data):
    path.write_bytes(data)
    return path


def _patch_tag(data: bytearray, tag: int, value: int):
    """Overwrite the inline LONG value of a tag in a little-endian classic TIFF."""
    (ifd,) = struct.unpack("<I", data[4:8])
    (n,) = struct.unpack("<H", data[ifd:ifd + 2])
    for i in range(n):
        e = ifd + 2 + 12 * i
        t, typ, cnt = struct.unpack("<HHI", data[e:e + 8])
        if t == tag:
            assert typ == tw.LONG and cnt == 1
            data[e + 8:e + 12] = struct.pack("<I", value)
            return
    raise KeyError(tag)


def _patch_type(data: bytearray, tag: int, typ: int):
    """Overwrite the field type of a tag in a little-endian classic TIFF."""
    (ifd,) = struct.unpack("<I", data[4:8])
    (n,) = struct.unpack("<H", data[ifd:ifd + 2])
    for i in range(n):
        e = ifd + 2 + 12 * i
        if struct.unpack("<H", data[e:e + 2])[0] == tag:
            data[e + 2:e + 4] = struct.pack("<H", typ)
            return
    raise KeyError(tag)


def test_block_tags_with_non_integer_types_raise_format_error(tmp_path):
    """StripOffsets / StripByteCounts / TileOffsets / TileByteCounts with an unknown, ASCII,
    rational or floating-point field type are malformed (TiffFormatError, not TypeError)."""
    a = _array("f2", shape=(40, 37), seed=5)
    for tag, kw in [(273, dict(rows_per_strip=6)), (279, dict(rows_per_strip=6)),
                    (324, dict(tile=(16, 16))), (325, dict(tile=(16, 16)))]:
        for typ in (0, 2, 5, 11, 12, 14, 15, 19):
            data = bytearray(tw.encode_tiff(a, **kw))
            _patch_type(data, tag, typ)
            p = _write(tmp_path / "t.tif", bytes(data))
            with pytest.raises(gt.TiffFormatError):
                gt.read_geotiff(p)


def test_corrupt_image_size_raises_before_allocation(tmp_path, monkeypatch):
    """A corrupted ImageWidth / ImageLength raises TiffFormatError from the block checks, before the
    output array is allocated (no MemoryError on a huge implied size)."""
    a = _array("f2", shape=(40, 37), seed=6)
    allocated = []
    real_empty = np.empty

    def spy_empty(shape, *args, **kwargs):
        allocated.append(shape)
        return real_empty(shape, *args, **kwargs)

    big = 2 ** 31 - 1
    huge_tile = {322: (tw.LONG, [2 ** 20]), 323: (tw.LONG, [2 ** 20])}  # still one tile
    cases = [
        (256, big, dict(rows_per_strip=40), "truncated"),  # one uncompressed strip
        (256, big, dict(rows_per_strip=40, compression=8, predictor=3), "truncated"),  # one deflate strip
        (256, big, dict(rows_per_strip=40, compression=32773), "truncated"),  # one PackBits strip
        (257, big, dict(rows_per_strip=6), "strips"),  # strip count no longer matches
        (257, big, dict(rows_per_strip=6, compression=8), "strips"),
        (256, big, dict(tile=(16, 16), compression=8), "tiles"),  # tile count no longer matches
        (None, None, dict(tile=(64, 64), compression=8, tag_overrides=huge_tile), "cannot hold"),
        (None, None, dict(tile=(64, 64), tag_overrides=huge_tile), "truncated"),
    ]
    for tag, value, kw, needle in cases:
        data = bytearray(tw.encode_tiff(a, **kw))
        if tag is not None:
            _patch_tag(data, tag, value)
        p = _write(tmp_path / "c.tif", bytes(data))
        info = gt.parse_tiff(p)
        monkeypatch.setattr(gt.np, "empty", spy_empty)
        allocated.clear()
        with pytest.raises(gt.TiffFormatError, match=needle):
            gt.read_geotiff(p, info=info)
        monkeypatch.setattr(gt.np, "empty", real_empty)
        assert all(np.prod(s) * 4 < 1 << 24 for s in allocated), (tag, kw, allocated)
    # sizes beyond 2**31 - 1 are refused when parsing (GDAL refuses them as well)
    data = bytearray(tw.encode_tiff(a, rows_per_strip=40))
    _patch_tag(data, 256, 2 ** 31)
    with pytest.raises(gt.TiffFormatError, match="exceeds"):
        gt.parse_tiff(_write(tmp_path / "w.tif", bytes(data)))


def test_ifd_loop_detected(tmp_path):
    a = _array("u1", shape=(4, 4))
    data = bytearray(tw.encode_tiff(a))
    (ifd,) = struct.unpack("<I", data[4:8])
    (n,) = struct.unpack("<H", data[ifd:ifd + 2])
    nxt = ifd + 2 + 12 * n
    data[nxt:nxt + 4] = struct.pack("<I", ifd)  # next IFD points to itself
    p = _write(tmp_path / "loop.tif", bytes(data))
    with pytest.raises(gt.TiffFormatError, match="IFD chain"):
        gt.parse_tiff(p)


# ------------------------------------------------------------------ georeferencing


def _geo_file(tmp_path, geo, name="g.tif", shape=(20, 30), **kw):
    return gt.parse_tiff(tw.write_tiff(tmp_path / name, np.zeros(shape, np.float32), geo=geo, **kw))


@pytest.mark.s15(9)
def test_geotransform_from_scale_and_tiepoint(tmp_path):
    base = dict(epsg=32633, model_type=1, pixel_scale=(10.0, 10.0, 0.0))
    info = _geo_file(tmp_path, dict(base, raster_type=1, tiepoint=(0, 0, 0, 400000.0, 7000000.0, 0)))
    assert info.raster_type == "area"
    assert info.geotransform == (400000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)
    # tiepoint at raster (I, J) = (10, 20): the origin moves back by (10 dx, 20 dy)
    info = _geo_file(tmp_path, dict(base, raster_type=1, tiepoint=(10, 20, 0, 400100.0, 6999800.0, 0)))
    assert info.geotransform == (400000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)
    # PixelIsPoint: the tiepoint names the centre of pixel (0, 0), so the corner is half a pixel out
    info = _geo_file(tmp_path, dict(base, raster_type=2, tiepoint=(0, 0, 0, 400005.0, 6999995.0, 0)))
    assert info.raster_type == "point"
    assert info.geotransform == (400000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)
    # no raster type key: treated as area (GDAL default)
    info = _geo_file(tmp_path, dict(base, tiepoint=(0, 0, 0, 1.0, 2.0, 0)))
    assert info.raster_type is None and info.geotransform == (1.0, 10.0, 0.0, 2.0, 0.0, -10.0)
    # several tiepoints and no scale are ground control points: no affine transform
    info = _geo_file(tmp_path, dict(epsg=32633, tiepoint=(0, 0, 0, 1, 2, 0, 30, 20, 0, 301, 202, 0)))
    assert info.geotransform is None


@pytest.mark.s15(9)
def test_geotransform_from_model_transformation(tmp_path):
    # X = 3 I + 0.5 J + 100, Y = -0.25 I - 4 J + 200 (rotation / shear terms present)
    m = (3.0, 0.5, 0.0, 100.0, -0.25, -4.0, 0.0, 200.0, 0, 0, 0, 0, 0, 0, 0, 1.0)
    info = _geo_file(tmp_path, dict(epsg=32630, model_type=1, raster_type=1, transformation=m))
    assert info.geotransform == (100.0, 3.0, 0.5, 200.0, -0.25, -4.0)
    x, y = gt.pixel_to_map(info.geotransform, 2.0, 5.0)
    assert (x, y) == (3 * 2 + 0.5 * 5 + 100, -0.25 * 2 - 4 * 5 + 200)
    c, r = gt.map_to_pixel(info.geotransform, x, y)
    assert np.allclose([c, r], [2.0, 5.0], atol=1e-12)
    # PixelIsPoint shifts by half a pixel along both raster axes
    info = _geo_file(tmp_path, dict(epsg=32630, raster_type=2, transformation=m))
    assert info.geotransform == (100.0 - 1.5 - 0.25, 3.0, 0.5, 200.0 + 0.125 + 2.0, -0.25, -4.0)
    # a matrix needs exactly 16 values (GDAL)
    assert _geo_file(tmp_path, dict(epsg=32630, transformation=m[:12])).geotransform is None
    assert _geo_file(tmp_path, dict(epsg=32630, transformation=m + (0.0,))).geotransform is None


def test_geotransform_precedence_follows_gdal(tmp_path):
    """GDAL's GeoTIFF driver: a valid pixel scale (>= 2 values, both non-zero) with a tiepoint wins
    over a ModelTransformation; the matrix is read only when there is no valid pixel scale."""
    m = (20.0, 0.0, 0.0, 100.0, 0.0, -20.0, 0.0, 200.0, 0, 0, 0, 0, 0, 0, 0, 1.0)
    both = dict(epsg=32633, raster_type=1, transformation=m, pixel_scale=(10.0, 10.0, 0.0),
                tiepoint=(0, 0, 0, 500000.0, 7000000.0, 0))
    assert _geo_file(tmp_path, both).geotransform == (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)
    assert _geo_file(tmp_path, dict(both, raster_type=2)).geotransform == (
        499995.0, 10.0, 0.0, 7000005.0, 0.0, -10.0)
    # a valid scale without a tiepoint: no transform, and the matrix is not consulted either
    no_tie = dict(epsg=32633, transformation=m, pixel_scale=(10.0, 10.0, 0.0))
    assert _geo_file(tmp_path, no_tie).geotransform is None
    # a scale with a zero value, or fewer than two values, is not valid: the matrix is used
    for scale in [(0.0, 10.0, 0.0), (10.0, 0.0, 0.0), (10.0,)]:
        info = _geo_file(tmp_path, dict(both, pixel_scale=scale))
        assert info.geotransform == (100.0, 20.0, 0.0, 200.0, 0.0, -20.0), scale
    # a negative ScaleY is read as north-up, as GDAL does without GTIFF_HONOUR_NEGATIVE_SCALEY
    info = _geo_file(tmp_path, dict(epsg=32633, pixel_scale=(10.0, -10.0, 0.0),
                                    tiepoint=(2, 3, 0, 500020.0, 6999970.0, 0)))
    assert info.geotransform == (500000.0, 10.0, 0.0, 7000000.0, 0.0, -10.0)


@pytest.mark.s15(9)
def test_geokeys_and_epsg(tmp_path):
    info = _geo_file(tmp_path, dict(epsg=32734, model_type=1, raster_type=1, citation="UTM 34S",
                                    double_keys={2057: 6378137.0, 2059: (1.0, 2.0)}))
    assert info.epsg == 32734 and info.model_type == 1
    assert info.geokeys[3073] == "UTM 34S" and info.geokeys[2057] == 6378137.0 and info.geokeys[2059] == (1.0, 2.0)
    assert _geo_file(tmp_path, dict(geographic=4326, model_type=2)).epsg == 4326
    assert _geo_file(tmp_path, dict(epsg=32767, geographic=4326, model_type=1)).epsg is None  # user-defined
    assert _geo_file(tmp_path, dict(geographic=4326, model_type=1)).epsg is None  # projected, no code
    plain = gt.parse_tiff(tw.write_tiff(tmp_path / "p.tif", np.zeros((3, 3), np.uint8)))
    assert plain.epsg is None and plain.geotransform is None and plain.geokeys == {} and plain.nodata is None
    assert info.epsg_source == "ProjectedCSTypeGeoKey" and plain.epsg_source is None
    assert _geo_file(tmp_path, dict(geographic=4326, model_type=2)).epsg_source == "GeographicTypeGeoKey"


def test_epsg_from_utm_projection_key(tmp_path):
    """GeoTIFF 1.0 style: user-defined (or absent) projected CS plus ProjectionGeoKey 160zz / 161zz on
    WGS 84 in metres maps to EPSG 326zz / 327zz (as GDAL resolves it); anything else stays None."""
    def epsg(**geo):
        info = _geo_file(tmp_path, geo)
        return info.epsg, info.epsg_source

    assert epsg(model_type=1, epsg=32767, short_keys={3074: 16033}) == (32633, "ProjectionGeoKey")
    assert epsg(model_type=1, epsg=32767, geographic=4326, short_keys={3074: 16001, 3076: 9001}) == (
        32601, "ProjectionGeoKey")
    assert epsg(model_type=1, short_keys={3074: 16160}) == (32760, "ProjectionGeoKey")  # 3072 absent
    assert epsg(model_type=1, epsg=32767, short_keys={3074: 16128}) == (32728, "ProjectionGeoKey")
    # an explicit projected CS code still wins over the projection key
    assert epsg(model_type=1, epsg=32634, short_keys={3074: 16033}) == (32634, "ProjectedCSTypeGeoKey")
    refused = [
        dict(model_type=1, epsg=32767, short_keys={3074: 16061}),  # not a UTM projection code
        dict(model_type=1, epsg=32767, short_keys={3074: 16100}),
        dict(model_type=1, epsg=32767, short_keys={3074: 16161}),
        dict(model_type=1, epsg=32767, geographic=4267, short_keys={3074: 16033}),  # NAD27, not WGS 84
        dict(model_type=1, epsg=32767, geographic=32767, short_keys={3074: 16033}),  # user-defined datum
        dict(model_type=1, epsg=32767, short_keys={3074: 16033, 2050: 6326}),  # datum key, no GCS code
        dict(model_type=1, epsg=32767, short_keys={3074: 16033, 3076: 9002}),  # feet
        dict(model_type=1, epsg=32767),  # no projection key at all
        dict(model_type=1, epsg=40000, short_keys={3074: 16033}),  # 3072 above 32767: neither a code nor user-defined
    ]
    for geo in refused:
        assert epsg(**geo) == (None, None), geo
    # any explicit projected CS code is returned as such (geo.epsg_to_utm refuses non-UTM codes later)
    assert epsg(model_type=1, epsg=3857, short_keys={3074: 16033}) == (3857, "ProjectedCSTypeGeoKey")


def test_ascii_geokey_count_including_the_nul(tmp_path):
    """A writer whose citation count also counts the terminating NUL (libgeotiff clamps it)."""
    text = "WGS 84 / UTM zone 33N"
    info = _geo_file(tmp_path, dict(epsg=32633, model_type=1, citation=text, citation_count_pad=1))
    assert info.geokeys[3073] == text and info.epsg == 32633
    # a count running further past the end is clamped as well; an offset past the end is refused
    info = _geo_file(tmp_path, dict(epsg=32633, model_type=1, citation=text, citation_count_pad=5))
    assert info.geokeys[3073] == text
    keys = gt._parse_geokeys([1, 1, 0, 3, 1026, 34737, 3, 0, 3073, 34737, 1, 4, 3074, 34737, 2, 4], None, "ab|")
    assert keys == {1026: "ab", 3073: None, 3074: None}
    keys = gt._parse_geokeys([1, 1, 0, 2, 3073, 34737, 1, 3, 3074, 34737, 2, 5], None, "ab|")
    assert keys == {3073: "", 3074: None}


def test_nodata_parsing(tmp_path):
    a = np.zeros((2, 2), np.float32)
    for text, expect in [("-32768", -32768.0), (" -32768.0 ", -32768.0), ("1e+30", 1e30), ("0", 0.0)]:
        assert gt.parse_tiff(tw.write_tiff(tmp_path / "n.tif", a, nodata=text)).nodata == expect
    assert np.isnan(gt.parse_tiff(tw.write_tiff(tmp_path / "n.tif", a, nodata="nan")).nodata)
    # a C string, as GDAL reads it: text after the first NUL is ignored
    for text in ["-32768\0junk\0", "-32768\0\0", " -32768 \0abc"]:
        assert gt.parse_tiff(tw.write_tiff(tmp_path / "n.tif", a, nodata=text)).nodata == -32768.0


def test_big_endian_bigtiff_geokeys_out_of_line(tmp_path):
    """GeoKeys, doubles and offsets stored out of line in an MM BigTIFF."""
    geo = dict(epsg=32628, model_type=1, raster_type=1, pixel_scale=(10.0, 10.0, 0.0),
               tiepoint=(0, 0, 0, 300000.0, 1600000.0, 0), citation="WGS 84 / UTM zone 28N")
    a = _array("f2", shape=(33, 21))
    p = tw.write_tiff(tmp_path / "mm.tif", a, byteorder=">", bigtiff=True, tile=(16, 16), geo=geo, nodata=-32768)
    info = gt.parse_tiff(p)
    assert info.byteorder == ">" and info.bigtiff and info.epsg == 32628 and info.nodata == -32768.0
    assert info.geotransform == (300000.0, 10.0, 0.0, 1600000.0, 0.0, -10.0)
    assert _same(gt.read_geotiff(p, out_dtype=None), a)


# ------------------------------------------------------------------ validity


def test_valid_mask():
    vv = np.array([[-10.0, np.nan, -32768.0, -20.0, np.inf], [1.0, 2.0, 3.0, -np.inf, -32768.0]], np.float32)
    vh = np.array([[-15.0, -15.0, -15.0, -32768.0, -15.0], [np.nan, 2.0, 3.0, 4.0, 5.0]], np.float32)
    expect = np.array([[True, False, False, False, False], [False, True, True, False, False]])
    assert np.array_equal(gt.valid_mask(vv, vh), expect)
    assert np.array_equal(gt.valid_mask(vv, vh, threads=1, band_rows=1), expect)
    assert np.array_equal(gt.valid_mask(vv.ravel(), vh.ravel()), expect.ravel())
    rng = np.random.default_rng(0)
    big_vv = rng.normal(size=(1000, 37)).astype(np.float32)
    big_vh = rng.normal(size=(1000, 37)).astype(np.float32)
    big_vv[rng.random(big_vv.shape) < 0.1] = -32768.0
    big_vh[rng.random(big_vh.shape) < 0.05] = np.nan
    ref = np.isfinite(big_vv) & np.isfinite(big_vh) & (big_vv != -32768) & (big_vh != -32768)
    assert np.array_equal(gt.valid_mask(big_vv, big_vh, threads=3, band_rows=64), ref)
    with pytest.raises(ValueError):
        gt.valid_mask(vv, vh[:, :3])
