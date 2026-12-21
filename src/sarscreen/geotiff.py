"""Minimal numpy GeoTIFF reader for the xView3-SAR rasters (rule version 3.0, Amendment 2).

The venv has no GeoTIFF reader that handles float16 (tifffile, rasterio, GDAL and imagecodecs are
absent; OpenCV and Pillow refuse float16). This module reads the first image (IFD) of a TIFF or
BigTIFF file into a numpy array and parses the GeoTIFF georeferencing. It serves every row of
Table I, so no analysis number depends on the choice of reader (xview3_groundwork/C_fit_plan.md
section 2.9).

Supported (anything else raises ``UnsupportedTiffError``, never silently wrong data):

* byte orders II and MM; classic TIFF (42) and BigTIFF (43); SHORT, LONG and LONG8 offsets;
  inline and out-of-line tag values;
* strips (RowsPerStrip default = image height, last strip short) and tiles (edge tiles cropped);
* SamplesPerPixel 1. PlanarConfiguration 1, and 2 only together with SamplesPerPixel 1, where the
  TIFF 6.0 specification (section 8, PlanarConfiguration) says the field is irrelevant and the
  bytes are identical to PlanarConfiguration 1;
* Compression 1 (none), 8 and 32946 (deflate via zlib) and 32773 (PackBits);
* Predictor 1; 2 (horizontal differencing per row on the integer value of each sample, after
  decoding the file byte order, as libtiff does for every sample format); 3 (the floating-point
  predictor of Adobe TIFF Technical Note 3: per row the bytes are regrouped into planes, most
  significant byte first whatever the file byte order, then differenced byte by byte) for
  float16, float32 and float64. The predictor is applied with deflate only and ignored for
  Compression 1 and 32773, exactly as libtiff (hence GDAL and rasterio) ignores it there: TIFF 6.0
  defines the predictor for LZW, and Adobe extended it to deflate (Pillow, for one, writes a
  Predictor tag with undifferenced uncompressed data);
* SampleFormat 1 (uint), 2 (int) and 3 (IEEE float) with 8, 16, 32 or 64 bits (float: 16, 32, 64);
* sparse strips or tiles (offset or byte count 0), filled with GDAL_NODATA if present, else 0.

Refused with ``UnsupportedTiffError`` (message names the tag value and contingent C-X1): LZW (5),
JPEG (6, 7), ZSTD (50000), LERC (34887), WebP (50001), JPEG XL (50002, 52546) and every other
compression code; SamplesPerPixel > 1; PlanarConfiguration other than 1 or 2; FillOrder 2;
BitsPerSample outside {8, 16, 32, 64} or unequal per sample; 8-bit floats; SampleFormat 4 to 6;
Predictor outside {1, 2, 3} or Predictor 3 on integer samples, both with deflate.
Malformed or truncated files raise ``TiffFormatError``; so do images wider or taller than
2**31 - 1 pixels (GDAL refuses them too). Block counts, extents and the largest size each compressed
block can decode to (deflate 1032:1, PackBits 64:1) are checked before the output is allocated.

Georeferencing: ModelPixelScale (33550), ModelTiepoint (33922), ModelTransformation (34264),
GeoKeyDirectory (34735) with its double (34736) and ASCII (34737) parameters. ``TiffInfo.epsg`` is
ProjectedCSTypeGeoKey (3072), else GeographicTypeGeoKey (2048); None for a user-defined
(32767) or missing code, with one exception: a user-defined or absent projected CS whose
ProjectionGeoKey (3074) is a UTM code (16001 to 16060 north, 16101 to 16160 south, the GeoTIFF 1.0
style), on WGS 84 (GeographicTypeGeoKey 4326, or absent with no datum or ellipsoid key) in metres
(ProjLinearUnitsGeoKey 9001 or absent), maps to EPSG 326zz / 327zz, as GDAL resolves it;
``TiffInfo.epsg_source`` names the key that gave the code, so the mapping can be logged.
``TiffInfo.geotransform`` is
(x0, dx, rx, y0, ry, dy) with X = x0 + col dx + row rx and Y = y0 + col ry + row dy, where
(col, row) are pixel-corner coordinates: (0, 0) is the outer corner of the first pixel and
(col + 0.5, row + 0.5) the centre of pixel (row, col). The precedence follows GDAL
(frmts/gtiff/gtiffdataset_read.cpp, hence rasterio, which the xView3 reference dataloader uses): a
pixel scale with at least two values, both non-zero, is used with the first tiepoint (at least six
values); only when there is no such pixel scale is the ModelTransformation used, and only with
exactly 16 values. A negative ScaleY is read as north-up (dy = -|ScaleY|), as GDAL does when
GTIFF_HONOUR_NEGATIVE_SCALEY is not set; for RasterPixelIsPoint
(GTRasterTypeGeoKey 1025 = 2) the transform is shifted by half a pixel so that it still maps pixel
corners, as GDAL does by default. Overview IFDs are counted (``n_ifds``) and otherwise ignored.

Speed: uncompressed strips are read with ``os.preadv`` straight into preallocated memory, after
merging strips that are contiguous in the file, and converted to ``out_dtype`` in row bands across
``threads`` threads (no per-pixel Python loop).
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

C_X1 = "contingent C-X1: the author decides whether to approve installing tifffile and imagecodecs"


class TiffFormatError(ValueError):
    """The file is not a readable TIFF (bad header, truncated data, inconsistent tags)."""


class UnsupportedTiffError(ValueError):
    """A valid TIFF variant this reader does not decode (see contingent C-X1)."""


# ------------------------------------------------------------------ constants

# TIFF field types: size in bytes and numpy kind (5 and 10 are pairs of 32-bit integers).
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
_TYPE_NP = {1: "u1", 2: "u1", 3: "u2", 4: "u4", 5: "u4", 6: "i1", 7: "u1", 8: "i2", 9: "i4", 10: "i4",
            11: "f4", 12: "f8", 13: "u4", 16: "u8", 17: "i8", 18: "u8"}

TAG_NAMES = {
    256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample", 259: "Compression",
    262: "PhotometricInterpretation", 266: "FillOrder", 273: "StripOffsets", 277: "SamplesPerPixel",
    278: "RowsPerStrip", 279: "StripByteCounts", 284: "PlanarConfiguration", 317: "Predictor",
    322: "TileWidth", 323: "TileLength", 324: "TileOffsets", 325: "TileByteCounts", 339: "SampleFormat",
    33550: "ModelPixelScale", 33922: "ModelTiepoint", 34264: "ModelTransformation",
    34735: "GeoKeyDirectory", 34736: "GeoDoubleParams", 34737: "GeoAsciiParams",
    42112: "GDAL_METADATA", 42113: "GDAL_NODATA",
}

SUPPORTED_COMPRESSION = {1: "none", 8: "deflate (Adobe)", 32946: "deflate (old code)", 32773: "PackBits"}
COMPRESSION_NAMES = {
    1: "none", 2: "CCITT RLE", 3: "CCITT Group 3", 4: "CCITT Group 4", 5: "LZW", 6: "old-style JPEG",
    7: "JPEG", 8: "deflate (Adobe)", 32773: "PackBits", 32946: "deflate (old code)", 34712: "JPEG 2000",
    34887: "LERC", 34925: "LZMA", 50000: "ZSTD", 50001: "WebP", 50002: "JPEG XL (GDAL code)",
    52546: "JPEG XL",
}
_SAMPLE_KIND = {1: "u", 2: "i", 3: "f"}
_DEFLATE = (8, 32946)

# GeoKeys used here.
KEY_MODEL_TYPE = 1024
KEY_RASTER_TYPE = 1025
KEY_GEOGRAPHIC_TYPE = 2048
KEY_PROJECTED_CS_TYPE = 3072
KEY_PROJECTION = 3074
KEY_PROJ_LINEAR_UNITS = 3076
_USER_DEFINED = 32767
_METRE = 9001
# GeogGeodeticDatum, GeogPrimeMeridian, GeogEllipsoid, GeogSemiMajorAxis, GeogSemiMinorAxis,
# GeogInvFlattening, GeogPrimeMeridianLong: any of them may define a non-WGS 84 geodetic frame.
_GEODETIC_KEYS = (2050, 2051, 2056, 2057, 2058, 2059, 2061)

_MAX_DIM = 2 ** 31 - 1  # GDAL refuses larger raster sizes (INT_MAX)
# Largest decoded size per compressed byte: deflate codes at most 258 bytes in 2 bits (RFC 1951),
# PackBits at most 128 bytes in 2 bytes (TIFF 6.0 section 9). A block whose byte count cannot hold
# its rows is malformed whatever its content.
_MAX_EXPANSION = {8: 1032, 32946: 1032, 32773: 64}

_CHUNK_BYTES = 4 << 20  # raw bytes per uncompressed read unit (tuned on the M4 Pro benchmark)
_PREAD_MAX = 1 << 30  # largest single preadv request


# ------------------------------------------------------------------ parsed header


@dataclass
class TiffInfo:
    """Header of the first IFD of a TIFF file plus its GeoTIFF georeferencing."""

    path: str
    file_size: int
    byteorder: str  # "<" (II) or ">" (MM)
    bigtiff: bool
    width: int
    height: int
    bits_per_sample: int
    sample_format: int
    samples_per_pixel: int
    planar_config: int
    compression: int
    predictor: int
    fill_order: int
    photometric: Optional[int]
    tiled: bool
    rows_per_strip: Optional[int]  # strips only, clamped to the image height
    tile_width: Optional[int]
    tile_length: Optional[int]
    offsets: np.ndarray = field(repr=False)  # int64, one per strip or tile
    bytecounts: np.ndarray = field(repr=False)
    n_ifds: int = 1
    nodata: Optional[float] = None
    gdal_metadata: Optional[str] = field(default=None, repr=False)
    bits_per_sample_all: Tuple[int, ...] = ()
    sample_format_all: Tuple[int, ...] = ()
    pixel_scale: Optional[Tuple[float, ...]] = None
    tiepoints: Optional[Tuple[float, ...]] = None
    transformation: Optional[Tuple[float, ...]] = None
    geokeys: Dict[int, object] = field(default_factory=dict, repr=False)
    epsg: Optional[int] = None
    epsg_source: Optional[str] = None  # GeoKey name that gave epsg (see the module docstring)
    model_type: Optional[int] = None
    raster_type: Optional[str] = None  # "area", "point" or None when GTRasterTypeGeoKey is absent
    geotransform: Optional[Tuple[float, float, float, float, float, float]] = None

    @property
    def layout(self) -> str:
        return "tile" if self.tiled else "strip"

    @property
    def effective_predictor(self) -> int:
        """Predictor applied when decoding: libtiff honours the tag only for codecs that set up a
        predictor (here deflate) and ignores it for Compression 1 and 32773."""
        return self.predictor if self.compression in _DEFLATE else 1

    @property
    def bytes_per_sample(self) -> int:
        return self.bits_per_sample // 8

    @property
    def dtype(self) -> np.dtype:
        """Sample dtype in the file byte order (raises UnsupportedTiffError if there is none)."""
        check_supported(self)
        return np.dtype(f"{self.byteorder}{_SAMPLE_KIND[self.sample_format]}{self.bits_per_sample // 8}")

    @property
    def n_blocks(self) -> int:
        """Number of strips or tiles the image geometry implies."""
        if self.tiled:
            return _ceil_div(self.width, self.tile_width) * _ceil_div(self.height, self.tile_length)
        return _ceil_div(self.height, self.rows_per_strip)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ------------------------------------------------------------------ IFD parsing


class _Reader:
    def __init__(self, f, file_size: int, bo: str, big: bool):
        self.f, self.file_size, self.bo, self.big = f, file_size, bo, big

    def read_at(self, offset: int, n: int) -> bytes:
        if offset < 0 or offset + n > self.file_size:
            raise TiffFormatError(f"tag data at offset {offset} (+{n} bytes) lies beyond the end of the file")
        self.f.seek(offset)
        data = self.f.read(n)
        if len(data) != n:
            raise TiffFormatError("unexpected end of file")
        return data

    def read_ifd(self, offset: int):
        big, bo = self.big, self.bo
        nfmt, esize, nsize, osize = ("Q", 20, 8, 8) if big else ("H", 12, 2, 4)
        (n,) = struct.unpack(bo + nfmt, self.read_at(offset, nsize))
        if n == 0 or n > 100000:
            raise TiffFormatError(f"implausible IFD entry count {n} at offset {offset}")
        raw = self.read_at(offset + nsize, n * esize + osize)
        entries = {}
        for i in range(n):
            e = raw[i * esize:(i + 1) * esize]
            if big:
                tag, typ, count = struct.unpack(bo + "HHQ", e[:12])
                fieldbytes = e[12:20]
            else:
                tag, typ, count = struct.unpack(bo + "HHI", e[:8])
                fieldbytes = e[8:12]
            entries[tag] = (typ, count, fieldbytes)
        (nxt,) = struct.unpack(bo + ("Q" if big else "I"), raw[n * esize:])
        return entries, nxt

    def value(self, entry):
        """Decode one IFD entry: str for ASCII, float array for rationals, else a native numpy array."""
        typ, count, fieldbytes = entry
        size = _TYPE_SIZE.get(typ)
        if size is None:
            return None  # unknown field type: skipped, as the TIFF specification requires
        nbytes = size * count
        inline = 8 if self.big else 4
        if nbytes <= inline:
            data = fieldbytes[:nbytes]
        else:
            (off,) = struct.unpack(self.bo + ("Q" if self.big else "I"), fieldbytes)
            data = self.read_at(off, nbytes)
        if typ == 2:
            return data.decode("latin-1").rstrip("\0")
        arr = np.frombuffer(data, dtype=np.dtype(self.bo + _TYPE_NP[typ]))
        if typ in (5, 10):
            pairs = arr.astype(np.float64).reshape(-1, 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                return pairs[:, 0] / pairs[:, 1]
        return arr.astype(arr.dtype.newbyteorder("="))


def _ints(v, name: str) -> Tuple[int, ...]:
    if v is None or isinstance(v, str) or len(v) == 0:
        raise TiffFormatError(f"tag {name} has no integer value")
    return tuple(int(x) for x in v)


def _parse_geokeys(directory, doubles, ascii_params) -> Dict[int, object]:
    """GeoKeyDirectory (GeoTIFF 1.1 section 7.1.3): header of 4 shorts, then 4 shorts per key."""
    if directory is None:
        return {}
    d = [int(x) for x in directory]
    if len(d) < 4:
        raise TiffFormatError("GeoKeyDirectory shorter than its header")
    nkeys = d[3]
    if len(d) < 4 + 4 * nkeys:
        raise TiffFormatError("GeoKeyDirectory shorter than its key count")
    keys: Dict[int, object] = {}
    for k in range(nkeys):
        key, loc, count, val = d[4 + 4 * k: 8 + 4 * k]
        if loc == 0:
            keys[key] = val
        elif loc == 34736:
            if doubles is None or val + count > len(doubles):
                keys[key] = None
            else:
                vals = tuple(float(x) for x in doubles[val:val + count])
                keys[key] = vals[0] if count == 1 else vals
        elif loc == 34737:
            # as libgeotiff: a count that runs past the end (for example one that includes the
            # terminating NUL, stripped when the tag was read) is clamped; an offset past the end is
            # refused
            n_ascii = -1 if ascii_params is None else len(ascii_params)
            if ascii_params is None or val > n_ascii or (val == n_ascii and count > 1):
                keys[key] = None
            else:
                keys[key] = ascii_params[val:val + count].rstrip("\0").rstrip("|")
        elif loc == 34735:
            keys[key] = tuple(d[val:val + count]) if val + count <= len(d) else None
        else:
            keys[key] = None
    return keys


def _utm_from_projection_key(keys: Dict[int, object]) -> Optional[int]:
    """EPSG 326zz / 327zz from ProjectionGeoKey 160zz / 161zz (UTM zone zz N / S) on WGS 84 in
    metres; None if any of these conditions fails."""
    proj = keys.get(KEY_PROJECTION)
    if not isinstance(proj, int):
        return None
    if 16001 <= proj <= 16060:
        epsg = 32600 + proj - 16000
    elif 16101 <= proj <= 16160:
        epsg = 32700 + proj - 16100
    else:
        return None
    if KEY_GEOGRAPHIC_TYPE in keys:
        if keys[KEY_GEOGRAPHIC_TYPE] != 4326:
            return None
    elif any(k in keys for k in _GEODETIC_KEYS):
        return None
    if keys.get(KEY_PROJ_LINEAR_UNITS, _METRE) != _METRE:
        return None
    return epsg


def _epsg_from_keys(keys: Dict[int, object]) -> Tuple[Optional[int], Optional[str]]:
    """(EPSG code, name of the GeoKey it came from), or (None, None)."""
    def code(v):
        return v if isinstance(v, int) and 0 < v < _USER_DEFINED else None

    if KEY_PROJECTED_CS_TYPE in keys:
        pcs = keys[KEY_PROJECTED_CS_TYPE]
        if code(pcs) is not None:
            return pcs, "ProjectedCSTypeGeoKey"
        if pcs != _USER_DEFINED:
            return None, None
        utm = _utm_from_projection_key(keys)  # user-defined projected CS
        return (utm, "ProjectionGeoKey") if utm is not None else (None, None)
    if keys.get(KEY_MODEL_TYPE) == 1:  # projected model without a projected CS code
        utm = _utm_from_projection_key(keys)
        return (utm, "ProjectionGeoKey") if utm is not None else (None, None)
    if KEY_GEOGRAPHIC_TYPE in keys and code(keys[KEY_GEOGRAPHIC_TYPE]) is not None:
        return keys[KEY_GEOGRAPHIC_TYPE], "GeographicTypeGeoKey"
    return None, None


def geotransform_from_tags(pixel_scale, tiepoints, transformation, raster_type) -> Optional[Tuple[float, ...]]:
    """Affine (x0, dx, rx, y0, ry, dy) mapping pixel corners to map coordinates (GDAL precedence).

    As GDAL's GeoTIFF driver: a pixel scale with >= 2 values, both non-zero, wins and needs a
    tiepoint (>= 6 values; the first one is used); the ModelTransformation (exactly 16 values) is
    read only when there is no such pixel scale. A valid scale without a tiepoint gives None, and so
    do tiepoints without a scale or matrix (ground control points)."""
    gt = None
    scale_ok = (pixel_scale is not None and len(pixel_scale) >= 2
                and pixel_scale[0] != 0 and pixel_scale[1] != 0)
    if scale_ok:
        if tiepoints is not None and len(tiepoints) >= 6:
            i, j, _k, x, y, _z = (float(v) for v in tiepoints[:6])
            sx = float(pixel_scale[0])
            dy = -abs(float(pixel_scale[1]))  # GDAL reads a negative ScaleY as north-up
            gt = (x - i * sx, sx, 0.0, y - j * dy, 0.0, dy)
    elif transformation is not None and len(transformation) == 16:
        m = [float(v) for v in transformation]
        gt = (m[3], m[0], m[1], m[7], m[4], m[5])
    if gt is not None and raster_type == "point":
        x0, dx, rx, y0, ry, dy = gt
        gt = (x0 - 0.5 * dx - 0.5 * rx, dx, rx, y0 - 0.5 * ry - 0.5 * dy, ry, dy)
    return gt


def _parse_nodata(s) -> Optional[float]:
    if s is None or not isinstance(s, str):
        return None
    s = s.split("\0", 1)[0].strip()  # a C string, as GDAL reads it: up to the first NUL
    if not s:
        return None
    try:
        return float(s)
    except ValueError as exc:
        raise TiffFormatError(f"GDAL_NODATA (tag 42113) is not a number: {s!r}") from exc


def parse_tiff(path) -> TiffInfo:
    """Parse the header, the first IFD and the GeoTIFF tags of a TIFF or BigTIFF file.

    Never decodes pixels and never raises UnsupportedTiffError, so footprints can be computed
    for any parseable file; ``check_supported`` (called by ``read_geotiff``) decides decodability."""
    path = os.fspath(path)
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        head = f.read(16)
        if len(head) < 8:
            raise TiffFormatError(f"{path}: too short to be a TIFF file")
        if head[:2] == b"II":
            bo = "<"
        elif head[:2] == b"MM":
            bo = ">"
        else:
            raise TiffFormatError(f"{path}: not a TIFF file (byte order mark {head[:2]!r})")
        (magic,) = struct.unpack(bo + "H", head[2:4])
        if magic == 42:
            big = False
            (first,) = struct.unpack(bo + "I", head[4:8])
        elif magic == 43:
            if len(head) < 16:
                raise TiffFormatError(f"{path}: truncated BigTIFF header")
            bytesize, zero = struct.unpack(bo + "HH", head[4:8])
            if bytesize != 8 or zero != 0:
                raise TiffFormatError(f"{path}: invalid BigTIFF header")
            big = True
            (first,) = struct.unpack(bo + "Q", head[8:16])
        else:
            raise TiffFormatError(f"{path}: not a TIFF file (version {magic})")
        if first < 8 or first >= file_size:
            raise TiffFormatError(f"{path}: first IFD offset {first} outside the file")

        rd = _Reader(f, file_size, bo, big)
        entries, nxt = rd.read_ifd(first)
        n_ifds, seen = 1, {first}
        while nxt:
            if nxt in seen or nxt >= file_size or len(seen) > 100000:
                raise TiffFormatError(f"{path}: corrupt IFD chain (offset {nxt})")
            seen.add(nxt)
            _, nxt = rd.read_ifd(nxt)
            n_ifds += 1

        def get(tag, default=None):
            return rd.value(entries[tag]) if tag in entries else default

        if 256 not in entries or 257 not in entries:
            raise TiffFormatError(f"{path}: ImageWidth or ImageLength missing")
        width = _ints(get(256), "ImageWidth")[0]
        height = _ints(get(257), "ImageLength")[0]
        if width <= 0 or height <= 0:
            raise TiffFormatError(f"{path}: empty image ({width} x {height})")
        if width > _MAX_DIM or height > _MAX_DIM:
            raise TiffFormatError(f"{path}: image size {width} x {height} exceeds 2**31 - 1 pixels")
        bits_all = _ints(get(258, [1]), "BitsPerSample")
        sf_all = _ints(get(339, [1]), "SampleFormat")
        compression = _ints(get(259, [1]), "Compression")[0]
        photometric = _ints(get(262), "PhotometricInterpretation")[0] if 262 in entries else None
        fill_order = _ints(get(266, [1]), "FillOrder")[0]
        spp = _ints(get(277, [1]), "SamplesPerPixel")[0]
        planar = _ints(get(284, [1]), "PlanarConfiguration")[0]
        predictor = _ints(get(317, [1]), "Predictor")[0]

        tiled = 322 in entries or 323 in entries or 324 in entries
        if tiled:
            if 322 not in entries or 323 not in entries:
                raise TiffFormatError(f"{path}: TileWidth or TileLength missing")
            tw = _ints(get(322), "TileWidth")[0]
            tl = _ints(get(323), "TileLength")[0]
            if tw <= 0 or tl <= 0:
                raise TiffFormatError(f"{path}: invalid tile size {tw} x {tl}")
            rps = None
            otag, ctag = 324, 325
        else:
            tw = tl = None
            rps = _ints(get(278, [0xFFFFFFFF]), "RowsPerStrip")[0]
            if rps <= 0:
                raise TiffFormatError(f"{path}: RowsPerStrip = {rps}")
            rps = min(rps, height)
            otag, ctag = 273, 279
        if otag not in entries:
            raise TiffFormatError(f"{path}: {TAG_NAMES[otag]} missing")
        if ctag not in entries:
            raise TiffFormatError(f"{path}: {TAG_NAMES[ctag]} missing")
        offsets, counts = get(otag), get(ctag)
        for tag, v in ((otag, offsets), (ctag, counts)):
            if not isinstance(v, np.ndarray) or v.dtype.kind not in "ui":
                raise TiffFormatError(f"{path}: {TAG_NAMES[tag]} (tag {tag}) has no integer values")
        offsets = offsets.astype(np.uint64)  # negative signed values wrap and fail the check below
        counts = counts.astype(np.uint64)
        if offsets.size != counts.size:
            raise TiffFormatError(f"{path}: {offsets.size} block offsets but {counts.size} byte counts")
        if offsets.size and (offsets.max() > np.uint64(2 ** 62) or counts.max() > np.uint64(2 ** 62)):
            raise TiffFormatError(f"{path}: implausible block offset or byte count")

        nodata = _parse_nodata(get(42113))
        gdal_md = get(42112)
        scale = get(33550)
        ties = get(33922)
        trans = get(34264)
        keys = _parse_geokeys(get(34735), get(34736), get(34737))

    rt = keys.get(KEY_RASTER_TYPE)
    raster_type = {1: "area", 2: "point"}.get(rt) if isinstance(rt, int) else None
    to_tuple = (lambda v: None if v is None else tuple(float(x) for x in v))
    scale, ties, trans = to_tuple(scale), to_tuple(ties), to_tuple(trans)
    mt = keys.get(KEY_MODEL_TYPE)
    epsg, epsg_source = _epsg_from_keys(keys)
    return TiffInfo(
        path=path, file_size=file_size, byteorder=bo, bigtiff=big, width=width, height=height,
        bits_per_sample=bits_all[0], sample_format=sf_all[0], samples_per_pixel=spp, planar_config=planar,
        compression=compression, predictor=predictor, fill_order=fill_order, photometric=photometric,
        tiled=tiled, rows_per_strip=rps, tile_width=tw, tile_length=tl,
        offsets=offsets.astype(np.int64), bytecounts=counts.astype(np.int64), n_ifds=n_ifds, nodata=nodata,
        gdal_metadata=gdal_md if isinstance(gdal_md, str) else None,
        bits_per_sample_all=bits_all, sample_format_all=sf_all,
        pixel_scale=scale, tiepoints=ties, transformation=trans, geokeys=keys,
        epsg=epsg, epsg_source=epsg_source, model_type=mt if isinstance(mt, int) else None,
        raster_type=raster_type,
        geotransform=geotransform_from_tags(scale, ties, trans, raster_type),
    )


# ------------------------------------------------------------------ support check


def unsupported_reason(info: TiffInfo) -> Optional[str]:
    """None if ``read_geotiff`` decodes this variant, else a description naming the tag value."""
    c, p, sf, bits = info.compression, info.predictor, info.sample_format, info.bits_per_sample
    if c not in SUPPORTED_COMPRESSION:
        return f"Compression (tag 259) = {c} ({COMPRESSION_NAMES.get(c, 'unknown codec')})"
    if info.samples_per_pixel != 1:
        return f"SamplesPerPixel (tag 277) = {info.samples_per_pixel}"
    if info.planar_config not in (1, 2):
        return f"PlanarConfiguration (tag 284) = {info.planar_config}"
    if info.fill_order != 1:
        return f"FillOrder (tag 266) = {info.fill_order}"
    if len(set(info.bits_per_sample_all)) > 1:
        return f"BitsPerSample (tag 258) = {info.bits_per_sample_all} (unequal per sample)"
    if len(set(info.sample_format_all)) > 1:
        return f"SampleFormat (tag 339) = {info.sample_format_all} (unequal per sample)"
    if sf not in _SAMPLE_KIND:
        return f"SampleFormat (tag 339) = {sf}"
    if bits not in (8, 16, 32, 64):
        return f"BitsPerSample (tag 258) = {bits}"
    if sf == 3 and bits == 8:
        return "BitsPerSample (tag 258) = 8 with SampleFormat (tag 339) = 3 (no 8-bit IEEE float)"
    if c in _DEFLATE:  # elsewhere libtiff ignores the Predictor tag, and so does this reader
        if p not in (1, 2, 3):
            return f"Predictor (tag 317) = {p}"
        if p == 3 and sf != 3:
            return f"Predictor (tag 317) = 3 with SampleFormat (tag 339) = {sf} (needs IEEE float samples)"
    return None


def check_supported(info: TiffInfo) -> None:
    reason = unsupported_reason(info)
    if reason is not None:
        raise UnsupportedTiffError(f"unsupported TIFF variant in {info.path}: {reason}; {C_X1}")


# ------------------------------------------------------------------ decoding helpers


def packbits_decode(data: bytes, expected: int) -> bytes:
    """PackBits (TIFF 6.0 section 9); stops once ``expected`` bytes are produced, as libtiff does."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n and len(out) < expected:
        h = data[i]
        i += 1
        if h < 128:
            cnt = h + 1
            if i + cnt > n:
                raise TiffFormatError("PackBits literal run past the end of the block")
            out += data[i:i + cnt]
            i += cnt
        elif h > 128:
            if i >= n:
                raise TiffFormatError("PackBits repeat run past the end of the block")
            out += bytes((data[i],)) * (257 - h)
            i += 1
        # h == 128 is a no-op
    return bytes(out)


def _decompress(data: bytes, compression: int, expected: int) -> bytes:
    if compression in _DEFLATE:
        try:
            d = zlib.decompressobj()
            out = d.decompress(data, expected)
        except zlib.error as exc:
            raise TiffFormatError(f"deflate stream error: {exc}") from exc
    elif compression == 32773:
        out = packbits_decode(data, expected)
    else:  # pragma: no cover - guarded by check_supported
        raise UnsupportedTiffError(f"Compression (tag 259) = {compression}; {C_X1}")
    if len(out) < expected:
        raise TiffFormatError(f"block decodes to {len(out)} bytes, {expected} expected")
    return out


def _undo_predictor(raw: np.ndarray, nrows: int, ncols: int, fdt: np.dtype, predictor: int) -> np.ndarray:
    """raw: uint8 bytes of at least nrows full rows of ncols samples of dtype fdt (file byte
    order); returns the (nrows, ncols) sample values."""
    bps = fdt.itemsize
    rows = raw[: nrows * ncols * bps].reshape(nrows, ncols * bps)
    if predictor == 1:
        return rows.view(fdt)
    if predictor == 2:
        ufile = np.dtype(f"=u{bps}").newbyteorder(fdt.byteorder)
        unative = np.dtype(f"=u{bps}")
        u = rows.view(ufile).astype(unative)
        acc = np.cumsum(u, axis=1, dtype=unative)  # wraps modulo 2**bits, as libtiff's horAcc
        return acc.view(fdt.newbyteorder("="))
    # predictor 3: undo the byte differencing over the whole row, then regroup the byte planes
    acc = np.cumsum(rows, axis=1, dtype=np.uint8)
    planes = acc.reshape(nrows, bps, ncols).transpose(0, 2, 1)
    return np.ascontiguousarray(planes).view(np.dtype(f">f{bps}")).reshape(nrows, ncols)


def _pread_into(fd: int, target: np.ndarray, offset: int) -> None:
    """Fill the contiguous uint8 array ``target`` from the file at ``offset`` (no extra copy)."""
    mv = memoryview(target).cast("B")
    n, done = len(mv), 0
    while done < n:
        want = min(n - done, _PREAD_MAX)
        if hasattr(os, "preadv"):
            got = os.preadv(fd, [mv[done:done + want]], offset + done)
        else:  # pragma: no cover - platforms without preadv
            chunk = os.pread(fd, want, offset + done)
            got = len(chunk)
            mv[done:done + got] = chunk
        if got <= 0:
            raise TiffFormatError("unexpected end of file while reading image data")
        done += got


def _fill_value(info: TiffInfo, out_dtype: np.dtype):
    native = info.dtype.newbyteorder("=")
    v = 0.0 if info.nodata is None else float(info.nodata)
    if native.kind in "ui":
        lim = np.iinfo(native)
        if not np.isfinite(v) or v != round(v) or v < lim.min or v > lim.max:
            raise TiffFormatError(f"GDAL_NODATA {info.nodata} is not representable as {native} (sparse block fill)")
        f = np.array(int(v), dtype=native)
    else:
        f = np.array(v, dtype=np.float64).astype(native)
    return f.astype(out_dtype)


# ------------------------------------------------------------------ planning


def _strip_plan(info: TiffInfo, r0: int, r1: int, chunk_bytes: int):
    """Work tasks for strips; each task is a list of items with output rows relative to r0."""
    H, W = info.height, info.width
    rps = info.rows_per_strip
    nstrips = _ceil_div(H, rps)
    if info.offsets.size != nstrips:
        raise TiffFormatError(f"{info.offsets.size} strips for {nstrips} implied by RowsPerStrip {rps}")
    rowbytes = W * info.bytes_per_sample
    if rps * rowbytes > 2 ** 62:  # also keeps the int64 arithmetic below exact
        raise TiffFormatError(f"implausible strip size: {rps} rows of {rowbytes} bytes")
    s = np.arange(r0 // rps, (r1 - 1) // rps + 1, dtype=np.int64)
    a = np.maximum(r0, s * rps)
    b = np.minimum(np.minimum((s + 1) * rps, H), r1)
    n_in = np.minimum(rps, H - s * rps)  # rows stored in each strip (last strip short)
    off = info.offsets[s]
    cnt = info.bytecounts[s]
    sparse = (off == 0) | (cnt == 0)
    if info.compression == 1:
        need = n_in * rowbytes
        bad = ~sparse & ((cnt < need) | (off + need > info.file_size))
    else:
        need = n_in * rowbytes
        room = _MAX_EXPANSION[info.compression] * np.minimum(cnt, info.file_size)
        bad = ~sparse & ((off + cnt > info.file_size) | (need > room))
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise TiffFormatError(f"strip {int(s[k])} is truncated or lies beyond the end of the file")

    max_rows = max(1, chunk_bytes // rowbytes)
    tasks: List[list] = []
    if info.compression == 1:
        start = off + (a - s * rps) * rowbytes
        cont = np.zeros(s.size, dtype=bool)
        if s.size > 1:
            both_data = ~sparse[1:] & ~sparse[:-1]
            adjacent = start[1:] == start[:-1] + (b[:-1] - a[:-1]) * rowbytes
            cont[1:] = (both_data & adjacent) | (sparse[1:] & sparse[:-1])
        heads = np.flatnonzero(~cont).tolist() + [s.size]
        for h0, h1 in zip(heads[:-1], heads[1:]):
            ra, rb = int(a[h0]), int(b[h1 - 1])
            base = None if sparse[h0] else int(start[h0])
            for c0 in range(ra, rb, max_rows):
                c1 = min(rb, c0 + max_rows)
                if base is None:
                    tasks.append([("fill", c0 - r0, c1 - r0, 0, W)])
                else:
                    tasks.append([("run", c0 - r0, c1 - r0, base + (c0 - ra) * rowbytes)])
        return tasks

    task: list = []
    task_rows = 0
    for k in range(s.size):
        o0, o1 = int(a[k]) - r0, int(b[k]) - r0
        if sparse[k]:
            item = ("fill", o0, o1, 0, W)
        else:
            item = ("block", int(off[k]), int(cnt[k]), int(n_in[k]), W, int(a[k] - s[k] * rps), o0, o1, 0, W)
        task.append(item)
        task_rows += o1 - o0
        if task_rows >= max_rows:
            tasks.append(task)
            task, task_rows = [], 0
    if task:
        tasks.append(task)
    return tasks


def _tile_plan(info: TiffInfo, r0: int, r1: int):
    H, W = info.height, info.width
    tw, tl = info.tile_width, info.tile_length
    ntx, nty = _ceil_div(W, tw), _ceil_div(H, tl)
    if info.offsets.size != ntx * nty:
        raise TiffFormatError(f"{info.offsets.size} tiles for {ntx} x {nty} implied by the tile size")
    bps = info.bytes_per_sample
    tile_bytes = tw * tl * bps
    tasks: List[list] = []
    for ty in range(r0 // tl, (r1 - 1) // tl + 1):
        a, b = max(r0, ty * tl), min(r1, (ty + 1) * tl, H)
        j0 = a - ty * tl
        task = []
        for tx in range(ntx):
            t = ty * ntx + tx
            c0, c1 = tx * tw, min(W, (tx + 1) * tw)
            off, cnt = int(info.offsets[t]), int(info.bytecounts[t])
            if off == 0 or cnt == 0:
                task.append(("fill", a - r0, b - r0, c0, c1))
                continue
            if info.compression == 1:
                if cnt < tile_bytes or off + tile_bytes > info.file_size:
                    raise TiffFormatError(f"tile {t} is truncated or lies beyond the end of the file")
                task.append(("tile", a - r0, b - r0, c0, c1, off + j0 * tw * bps, tw))
            else:
                if off + cnt > info.file_size:
                    raise TiffFormatError(f"tile {t} lies beyond the end of the file")
                if tile_bytes > _MAX_EXPANSION[info.compression] * cnt:
                    raise TiffFormatError(f"tile {t}: {cnt} compressed bytes cannot hold {tile_bytes} bytes")
                task.append(("block", off, cnt, tl, tw, j0, a - r0, b - r0, c0, c1))
        tasks.append(task)
    return tasks


# ------------------------------------------------------------------ reading


def read_geotiff(path, rows: Optional[Sequence[int]] = None, out_dtype=np.float32, threads: int = 2,
                 info: Optional[TiffInfo] = None) -> np.ndarray:
    """Read the first image of a TIFF / GeoTIFF into a C-contiguous (rows, width) array.

    rows: optional (r0, r1) half-open band of image rows; the result equals full[r0:r1].
    out_dtype: output dtype (default float32); None keeps the sample dtype in native byte order.
        Conversion is numpy casting ('unsafe'), applied after decoding.
    threads: worker threads for reading and conversion (1 = no thread pool).
    info: a TiffInfo from parse_tiff(path), to skip parsing again."""
    path = os.fspath(path)
    info = parse_tiff(path) if info is None else info
    check_supported(info)
    H, W = info.height, info.width
    r0, r1 = (0, H) if rows is None else (int(rows[0]), int(rows[1]))
    if not 0 <= r0 <= r1 <= H:
        raise ValueError(f"row band {(r0, r1)} outside 0..{H}")
    fdt = info.dtype
    native = fdt.newbyteorder("=")
    odt = native if out_dtype is None else np.dtype(out_dtype)
    if r1 == r0:
        return np.empty((0, W), dtype=odt)
    # plan first: it checks block counts, extents and sizes before the output is allocated
    if info.tiled:
        tasks = _tile_plan(info, r0, r1)
    else:
        tasks = _strip_plan(info, r0, r1, _CHUNK_BYTES)
    out = np.empty((r1 - r0, W), dtype=odt)
    direct = odt == fdt  # same dtype and byte order: read straight into the output
    out_bytes = out.reshape(-1).view(np.uint8)
    rowbytes_out = W * odt.itemsize
    bps = info.bytes_per_sample
    predictor = info.effective_predictor
    local = threading.local()
    fill_cache: list = []

    def scratch(nbytes: int) -> np.ndarray:
        buf = getattr(local, "buf", None)
        if buf is None or buf.size < nbytes:
            buf = np.empty(nbytes, dtype=np.uint8)
            local.buf = buf
        return buf[:nbytes]

    def fill_value():
        if not fill_cache:
            fill_cache.append(_fill_value(info, odt))
        return fill_cache[0]

    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size != info.file_size:
            raise TiffFormatError(f"{path} changed size since it was parsed")
        fd = f.fileno()

        def run_task(task) -> None:
            for item in task:
                kind = item[0]
                if kind == "run":
                    _, o0, o1, off = item
                    n = o1 - o0
                    if direct:
                        _pread_into(fd, out_bytes[o0 * rowbytes_out:o1 * rowbytes_out], off)
                    else:
                        raw = scratch(n * W * bps)
                        _pread_into(fd, raw, off)
                        np.copyto(out[o0:o1], raw.view(fdt).reshape(n, W), casting="unsafe")
                elif kind == "fill":
                    _, o0, o1, c0, c1 = item
                    out[o0:o1, c0:c1] = fill_value()
                elif kind == "tile":
                    _, o0, o1, c0, c1, off, tw = item
                    n = o1 - o0
                    raw = scratch(n * tw * bps)
                    _pread_into(fd, raw, off)
                    np.copyto(out[o0:o1, c0:c1], raw.view(fdt).reshape(n, tw)[:, : c1 - c0], casting="unsafe")
                else:  # compressed strip or tile
                    _, off, cnt, nrows_block, ncols, j0, o0, o1, c0, c1 = item
                    data = os.pread(fd, cnt, off)
                    if len(data) != cnt:
                        raise TiffFormatError("unexpected end of file while reading a compressed block")
                    expected = nrows_block * ncols * bps
                    dec = np.frombuffer(_decompress(data, info.compression, expected), dtype=np.uint8)
                    n = o1 - o0
                    vals = _undo_predictor(dec, j0 + n, ncols, fdt, predictor)
                    np.copyto(out[o0:o1, c0:c1], vals[j0:j0 + n, : c1 - c0], casting="unsafe")

        if threads <= 1 or len(tasks) == 1:
            for t in tasks:
                run_task(t)
        else:
            with ThreadPoolExecutor(max_workers=min(int(threads), len(tasks))) as ex:
                for _ in ex.map(run_task, tasks):
                    pass
    return out


# ------------------------------------------------------------------ georeferencing helpers


def pixel_to_map(geotransform, col, row):
    """Map coordinates of pixel-corner coordinates (col, row); pixel centres are (c + 0.5, r + 0.5)."""
    x0, dx, rx, y0, ry, dy = geotransform
    col = np.asarray(col, dtype=np.float64)
    row = np.asarray(row, dtype=np.float64)
    return x0 + col * dx + row * rx, y0 + col * ry + row * dy


def map_to_pixel(geotransform, x, y):
    """Inverse of pixel_to_map: pixel-corner coordinates (col, row) of map coordinates."""
    x0, dx, rx, y0, ry, dy = geotransform
    det = dx * dy - rx * ry
    if det == 0:
        raise ValueError("singular geotransform")
    u = np.asarray(x, dtype=np.float64) - x0
    v = np.asarray(y, dtype=np.float64) - y0
    return (dy * u - rx * v) / det, (-ry * u + dx * v) / det


def valid_mask(vv: np.ndarray, vh: np.ndarray, nodata: float = -32768.0, threads: int = 2,
               band_rows: int = 256) -> np.ndarray:
    """Pixel validity (C_fit_plan section 2.3): VV and VH both finite and both not equal to nodata."""
    vv = np.asarray(vv)
    vh = np.asarray(vh)
    if vv.shape != vh.shape:
        raise ValueError(f"VV {vv.shape} and VH {vh.shape} differ in shape")
    out = np.empty(vv.shape, dtype=bool)
    if vv.ndim != 2:
        np.logical_and(np.isfinite(vv) & (vv != nodata), np.isfinite(vh) & (vh != nodata), out=out)
        return out

    def band(r0: int) -> None:
        r1 = min(vv.shape[0], r0 + band_rows)
        a, b = vv[r0:r1], vh[r0:r1]
        o = out[r0:r1]
        np.isfinite(a, out=o)
        o &= a != nodata
        o &= np.isfinite(b)
        o &= b != nodata

    starts = range(0, vv.shape[0], band_rows)
    if threads <= 1:
        for r0 in starts:
            band(r0)
    else:
        with ThreadPoolExecutor(max_workers=int(threads)) as ex:
            list(ex.map(band, starts))
    return out
