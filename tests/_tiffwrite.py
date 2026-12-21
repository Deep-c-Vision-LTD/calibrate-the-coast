"""Test-only minimal TIFF / BigTIFF / GeoTIFF writer (never imported by the package).

Produces every variant ``sarscreen.geotiff`` reads (II and MM byte orders, classic and BigTIFF,
strips with any RowsPerStrip, tiles whose size does not divide the image, compression none,
deflate and PackBits, predictors 1, 2 and 3, uint / int / float samples of 8 to 64 bits,
GDAL_NODATA, GeoKeys with a pixel scale and tiepoint or with a ModelTransformation, sparse blocks,
overview IFDs, blocks stored out of order) and, through ``tag_overrides``, the unsupported
variants used by the error tests.

The predictors are written from their definitions (TIFF 6.0 section 14 for predictor 2; Adobe TIFF
Technical Note 3 for predictor 3), independently of the reader's decoding code.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

_FMT = {1: "B", 2: "s", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q"}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 6: 1, 7: 1, 8: 2, 9: 4, 11: 4, 12: 8, 16: 8, 17: 8}
SHORT, LONG, DOUBLE, ASCII, LONG8 = 3, 4, 12, 2, 16


def sample_format_of(dtype) -> int:
    return {"u": 1, "i": 2, "f": 3}[np.dtype(dtype).kind]


# ------------------------------------------------------------------ codecs


def packbits_encode(data: bytes) -> bytes:
    """PackBits (TIFF 6.0 section 9): repeat runs of 2 to 128 bytes, literal runs of 1 to 128."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        j = i + 1
        while j < n and j - i < 128 and data[j] == data[i]:
            j += 1
        if j - i >= 2:
            out.append(257 - (j - i))
            out.append(data[i])
            i = j
            continue
        j = i + 1
        while j < n and j - i < 128 and not (j + 1 < n and data[j] == data[j + 1]):
            j += 1
        out.append(j - i - 1)
        out += data[i:j]
        i = j
    return bytes(out)


def predict(block: np.ndarray, predictor: int, file_dtype: np.dtype) -> bytes:
    """Encode a 2-D block (rows of samples) with the given predictor, in the file byte order."""
    file_dtype = np.dtype(file_dtype)
    block = np.ascontiguousarray(block, dtype=file_dtype.newbyteorder("="))
    rows, cols = block.shape
    bps = file_dtype.itemsize
    if predictor == 1:
        return block.astype(file_dtype).tobytes()
    if predictor == 2:
        u = block.view(np.dtype(f"=u{bps}"))
        d = u.copy()
        d[:, 1:] = u[:, 1:] - u[:, :-1]  # unsigned arithmetic wraps modulo 2**bits
        return d.astype(np.dtype(f"=u{bps}").newbyteorder(file_dtype.byteorder)).tobytes()
    if predictor == 3:
        be = block.astype(np.dtype(f">f{bps}"))  # most significant byte first
        planes = be.view(np.uint8).reshape(rows, cols, bps).transpose(0, 2, 1).reshape(rows, bps * cols)
        d = planes.copy()
        d[:, 1:] = planes[:, 1:] - planes[:, :-1]
        return d.tobytes()
    raise ValueError(f"predictor {predictor}")


def compress(payload: bytes, compression: int) -> bytes:
    if compression in (8, 32946):
        return zlib.compress(payload, 6)
    if compression == 32773:
        return packbits_encode(payload)
    return payload  # 1, and unsupported codes whose payload is never decoded


# ------------------------------------------------------------------ pages and layout


@dataclass
class Page:
    tags: Dict[int, Tuple[int, object]]  # tag -> (type, values); values: sequence, bytes or str
    blocks: List[Optional[bytes]]  # None = sparse (offset 0, count 0)
    offsets_tag: int
    counts_tag: int
    offset_type: int


def _payload(typ: int, values, bo: str) -> Tuple[bytes, int]:
    if typ == ASCII:
        b = values.encode("latin-1") if isinstance(values, str) else bytes(values)
        if not b.endswith(b"\0"):
            b += b"\0"
        return b, len(b)
    if isinstance(values, (bytes, bytearray)):
        return bytes(values), len(values) // _SIZE[typ]
    values = list(values)
    return struct.pack(bo + _FMT[typ] * len(values), *values), len(values)


def _assemble(pages: List[Page], bo: str, big: bool, ifd_first: bool, block_order: str) -> bytes:
    inline = 8 if big else 4
    esize = 20 if big else 12
    nsize, osize = (8, 8) if big else (2, 4)
    header_size = 16 if big else 8

    # sizes: IFDs and their overflow areas do not depend on offset values
    ifd_sizes, extra_sizes = [], []
    for p in pages:
        p.tags[p.offsets_tag] = (p.offset_type, [0] * len(p.blocks))
        p.tags[p.counts_tag] = (p.offset_type, [0] * len(p.blocks))
        extra = 0
        for tag, (typ, vals) in p.tags.items():
            b, _ = _payload(typ, vals, bo)
            if len(b) > inline:
                extra += len(b) + (len(b) & 1)
        ifd_sizes.append(nsize + len(p.tags) * esize + osize)
        extra_sizes.append(extra)
    meta_size = sum(ifd_sizes) + sum(extra_sizes)
    data_size = sum(len(b) for p in pages for b in p.blocks if b is not None)

    meta_start = header_size if ifd_first else header_size + data_size + (data_size & 1)
    data_start = header_size + meta_size if ifd_first else header_size

    # block offsets
    pos = data_start
    data_parts = []
    for p in pages:
        order = list(range(len(p.blocks)))
        if block_order == "reverse":
            order = order[::-1]
        offs = [0] * len(p.blocks)
        cnts = [0] * len(p.blocks)
        for i in order:
            b = p.blocks[i]
            if b is None or len(b) == 0:
                continue
            offs[i], cnts[i] = pos, len(b)
            data_parts.append(b)
            pos += len(b)
        if p.offset_type == SHORT and max(offs + cnts, default=0) > 0xFFFF:
            raise ValueError("SHORT offsets need a file smaller than 64 KiB")
        p.tags[p.offsets_tag] = (p.offset_type, offs)
        p.tags[p.counts_tag] = (p.offset_type, cnts)

    # IFDs
    ifd_offsets = []
    pos = meta_start
    for k in range(len(pages)):
        ifd_offsets.append(pos)
        pos += ifd_sizes[k] + extra_sizes[k]
    meta = bytearray()
    for k, p in enumerate(pages):
        ifd_off = ifd_offsets[k]
        extra_pos = ifd_off + ifd_sizes[k]
        entries = bytearray()
        extra = bytearray()
        for tag in sorted(p.tags):
            typ, vals = p.tags[tag]
            b, count = _payload(typ, vals, bo)
            if len(b) <= inline:
                field_bytes = b.ljust(inline, b"\0")
            else:
                field_bytes = struct.pack(bo + ("Q" if big else "I"), extra_pos + len(extra))
                extra += b
                if len(b) & 1:
                    extra += b"\0"
            if big:
                entries += struct.pack(bo + "HHQ", tag, typ, count) + field_bytes
            else:
                entries += struct.pack(bo + "HHI", tag, typ, count) + field_bytes
        nxt = ifd_offsets[k + 1] if k + 1 < len(pages) else 0
        meta += struct.pack(bo + ("Q" if big else "H"), len(p.tags)) + entries
        meta += struct.pack(bo + ("Q" if big else "I"), nxt) + extra
    assert len(meta) == meta_size

    mark = b"II" if bo == "<" else b"MM"
    if big:
        header = mark + struct.pack(bo + "HHHQ", 43, 8, 0, ifd_offsets[0])
    else:
        header = mark + struct.pack(bo + "HI", 42, ifd_offsets[0])
    data = b"".join(data_parts)
    if ifd_first:
        return header + bytes(meta) + data
    return header + data + (b"\0" if data_size & 1 else b"") + bytes(meta)


def geokey_tags(geo: Optional[dict]) -> Dict[int, Tuple[int, object]]:
    """GeoTIFF tags from a dict with keys: epsg, geographic, model_type, raster_type, pixel_scale,
    tiepoint (6 values or a multiple of 6), transformation (16 values), citation (ASCII key 3073),
    citation_count_pad (added to the citation key's count, e.g. 1 for a writer that also counts the
    terminating NUL), short_keys ({key: value} stored in the directory) and double_keys
    ({key: value or tuple})."""
    if not geo:
        return {}
    tags: Dict[int, Tuple[int, object]] = {}
    keys = []  # (key, location, count, value)
    doubles: List[float] = []
    ascii_params = ""
    if geo.get("model_type") is not None:
        keys.append((1024, 0, 1, int(geo["model_type"])))
    if geo.get("raster_type") is not None:
        keys.append((1025, 0, 1, int(geo["raster_type"])))
    if geo.get("geographic") is not None:
        keys.append((2048, 0, 1, int(geo["geographic"])))
    if geo.get("epsg") is not None:
        keys.append((3072, 0, 1, int(geo["epsg"])))
    for key, val in sorted((geo.get("short_keys") or {}).items()):
        keys.append((int(key), 0, 1, int(val)))
    if geo.get("citation"):
        s = geo["citation"] + "|"
        keys.append((3073, 34737, len(s) + int(geo.get("citation_count_pad", 0)), len(ascii_params)))
        ascii_params += s
    for key, val in sorted((geo.get("double_keys") or {}).items()):
        vals = list(val) if isinstance(val, (tuple, list)) else [val]
        keys.append((int(key), 34736, len(vals), len(doubles)))
        doubles.extend(float(v) for v in vals)
    keys.sort()
    directory = [1, 1, 0, len(keys)]
    for k in keys:
        directory.extend(k)
    tags[34735] = (SHORT, directory)
    if doubles:
        tags[34736] = (DOUBLE, doubles)
    if ascii_params:
        tags[34737] = (ASCII, ascii_params)
    if geo.get("pixel_scale") is not None:
        tags[33550] = (DOUBLE, list(geo["pixel_scale"]))
    if geo.get("tiepoint") is not None:
        tags[33922] = (DOUBLE, list(geo["tiepoint"]))
    if geo.get("transformation") is not None:
        tags[34264] = (DOUBLE, list(geo["transformation"]))
    return tags


def _blocks(array: np.ndarray, file_dtype: np.dtype, tile, rows_per_strip, compression, predictor,
            sparse, pad_value, last_strip_full):
    H, W = array.shape
    blocks: List[Optional[bytes]] = []
    if tile is not None:
        tw, tl = tile
        for ty in range(0, H, tl):
            for tx in range(0, W, tw):
                t = np.full((tl, tw), pad_value, dtype=file_dtype.newbyteorder("="))
                sub = array[ty:ty + tl, tx:tx + tw]
                t[: sub.shape[0], : sub.shape[1]] = sub
                blocks.append(compress(predict(t, predictor, file_dtype), compression))
    else:
        rps = rows_per_strip
        for y in range(0, H, rps):
            sub = array[y:y + rps]
            if last_strip_full and sub.shape[0] < rps:
                full = np.full((rps, W), pad_value, dtype=file_dtype.newbyteorder("="))
                full[: sub.shape[0]] = sub
                sub = full
            blocks.append(compress(predict(sub, predictor, file_dtype), compression))
    for i in sparse:
        blocks[i] = None
    return blocks


def encode_tiff(array: np.ndarray, *, byteorder: str = "<", bigtiff: bool = False,
                tile: Optional[Tuple[int, int]] = None, rows_per_strip: Optional[int] = None,
                write_rows_per_strip: bool = True, compression: int = 1, predictor: int = 1,
                nodata=None, geo: Optional[dict] = None, sparse: Iterable[int] = (),
                offset_type: Optional[int] = None, ifd_first: bool = True, block_order: str = "forward",
                overviews: int = 0, pad_value=0, last_strip_full: bool = False,
                tag_overrides: Optional[Dict[int, Optional[Tuple[int, object]]]] = None,
                file_dtype=None) -> bytes:
    """Encode a 2-D array as a single-band TIFF. ``tile`` = (TileWidth, TileLength).

    tag_overrides: {tag: (type, values)} replaces or adds a tag after the normal ones are set;
    {tag: None} removes it. Used to label data with unsupported values for the error tests."""
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError("2-D arrays only")
    native = np.dtype(file_dtype) if file_dtype is not None else array.dtype.newbyteorder("=")
    fdt = native.newbyteorder(byteorder)
    array = array.astype(native, copy=False)
    big = bigtiff
    if offset_type is None:
        offset_type = LONG8 if big else LONG

    def page(arr: np.ndarray, subfile: int) -> Page:
        H, W = arr.shape
        rps = H if rows_per_strip is None else min(rows_per_strip, H)
        tags: Dict[int, Tuple[int, object]] = {
            256: (LONG, [W]), 257: (LONG, [H]), 258: (SHORT, [fdt.itemsize * 8]),
            259: (SHORT, [compression]), 262: (SHORT, [1]), 277: (SHORT, [1]), 284: (SHORT, [1]),
            339: (SHORT, [sample_format_of(fdt)]),
        }
        if subfile:
            tags[254] = (LONG, [1])
        if predictor != 1:
            tags[317] = (SHORT, [predictor])
        if tile is not None:
            tags[322] = (LONG, [tile[0]])
            tags[323] = (LONG, [tile[1]])
            otag, ctag = 324, 325
        else:
            if write_rows_per_strip:
                tags[278] = (LONG, [rps])
            otag, ctag = 273, 279
        if nodata is not None:
            tags[42113] = (ASCII, nodata if isinstance(nodata, str) else repr(float(nodata)))
        if not subfile:
            tags.update(geokey_tags(geo))
            for tag, val in (tag_overrides or {}).items():
                if val is None:
                    tags.pop(tag, None)
                else:
                    tags[tag] = val
        blocks = _blocks(arr, fdt, tile, rps, compression, predictor, sparse if not subfile else (),
                         pad_value, last_strip_full)
        return Page(tags, blocks, otag, ctag, offset_type)

    pages = [page(array, 0)]
    sub = array
    for _ in range(overviews):
        sub = sub[::2, ::2]
        pages.append(page(np.ascontiguousarray(sub), 1))
    return _assemble(pages, byteorder, big, ifd_first, block_order)


def write_tiff(path, array: np.ndarray, **kw) -> Path:
    path = Path(path)
    path.write_bytes(encode_tiff(array, **kw))
    return path


# ------------------------------------------------------------------ large uncompressed files


def write_large_uncompressed(path, height: int, width: int, dtype, rows_fn: Callable[[int, int], np.ndarray], *,
                             rows_per_strip: Optional[int] = 1, tile: Optional[Tuple[int, int]] = None,
                             byteorder: str = "<", bigtiff: bool = True, nodata=None, geo: Optional[dict] = None,
                             band_rows: int = 512) -> Path:
    """Stream a large uncompressed strip or tile file (IFD first, data contiguous after it).

    rows_fn(r0, r1) returns rows r0..r1 of the image; band_rows bounds the memory used."""
    path = Path(path)
    fdt = np.dtype(dtype).newbyteorder(byteorder)
    bps = fdt.itemsize
    if tile is None:
        rps = min(rows_per_strip or height, height)
        sizes = [min(rps, height - y) * width * bps for y in range(0, height, rps)]
    else:
        tw, tl = tile
        ntx, nty = -(-width // tw), -(-height // tl)
        sizes = [tw * tl * bps] * (ntx * nty)
    tags = {
        256: (LONG, [width]), 257: (LONG, [height]), 258: (SHORT, [bps * 8]), 259: (SHORT, [1]),
        262: (SHORT, [1]), 277: (SHORT, [1]), 284: (SHORT, [1]), 339: (SHORT, [sample_format_of(fdt)]),
    }
    if tile is None:
        tags[278] = (LONG, [rps])
        otag, ctag = 273, 279
    else:
        tags[322] = (LONG, [tile[0]])
        tags[323] = (LONG, [tile[1]])
        otag, ctag = 324, 325
    if nodata is not None:
        tags[42113] = (ASCII, repr(float(nodata)))
    tags.update(geokey_tags(geo))
    otype = LONG8 if bigtiff else LONG
    p = Page(tags, [], otag, ctag, otype)
    # the metadata size does not depend on the offset values, so lay it out once with zeros
    p.tags[otag] = (otype, [0] * len(sizes))
    p.tags[ctag] = (otype, sizes)
    data_start = len(_assemble_fixed(p, byteorder, bigtiff))
    offs = (data_start + np.concatenate([[0], np.cumsum(sizes)[:-1]])).astype(np.int64).tolist()
    p.tags[otag] = (otype, offs)
    meta2 = _assemble_fixed(p, byteorder, bigtiff)
    assert len(meta2) == data_start
    with open(path, "wb") as f:
        f.write(meta2)
        if tile is None:
            for r0 in range(0, height, band_rows):
                r1 = min(height, r0 + band_rows)
                f.write(np.ascontiguousarray(rows_fn(r0, r1), dtype=fdt).tobytes())
        else:
            tw, tl = tile
            ntx = -(-width // tw)
            for ty in range(0, height, tl):
                band = np.zeros((tl, ntx * tw), dtype=fdt)
                r1 = min(height, ty + tl)
                band[: r1 - ty, :width] = rows_fn(ty, r1)
                f.write(band.reshape(tl, ntx, tw).transpose(1, 0, 2).tobytes())
    return path


def _assemble_fixed(p: Page, bo: str, big: bool) -> bytes:
    """Header + IFD of a single page whose offset and count tags already hold their final values."""
    inline = 8 if big else 4
    esize = 20 if big else 12
    nsize, osize = (8, 8) if big else (2, 4)
    header_size = 16 if big else 8
    ifd_off = header_size
    extra_pos = ifd_off + nsize + len(p.tags) * esize + osize
    entries, extra = bytearray(), bytearray()
    for tag in sorted(p.tags):
        typ, vals = p.tags[tag]
        b, count = _payload(typ, vals, bo)
        if len(b) <= inline:
            fb = b.ljust(inline, b"\0")
        else:
            fb = struct.pack(bo + ("Q" if big else "I"), extra_pos + len(extra))
            extra += b + (b"\0" if len(b) & 1 else b"")
        entries += struct.pack(bo + ("HHQ" if big else "HHI"), tag, typ, count) + fb
    mark = b"II" if bo == "<" else b"MM"
    header = mark + (struct.pack(bo + "HHHQ", 43, 8, 0, ifd_off) if big else struct.pack(bo + "HI", 42, ifd_off))
    ifd = struct.pack(bo + ("Q" if big else "H"), len(p.tags)) + bytes(entries) + struct.pack(bo + ("Q" if big else "I"), 0)
    return header + ifd + bytes(extra)
