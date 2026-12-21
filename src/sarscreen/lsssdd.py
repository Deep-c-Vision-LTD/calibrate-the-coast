"""Loaders for LS-SSDD-v1.0 in its documented layout (official usage instruction).

Documented layout (verified on day 1 by ``scripts/day1_check.py``)::

    LS-SSDD/
      JPEGImages/            15 VV scenes, 8-bit JPEG, 16,000 rows x 24,000 columns
      JPEGImages_VH/         15 VH scenes, same grid
      Annotations/           15 scene XMLs (VOC style, class "ship")
      JPEGImages_sub_train/  6,000 VV sub-images of 800 x 800, named NN_R_C
      JPEGImages_sub_test/   3,000 VV sub-images
      <sub-image XML dir>    9,000 sub-image XMLs (folder name not documented)
      ImageSets/             train, test, test_inshore, test_offshore (.txt)
      images_stitch.py       official stitching tool (never executed here)

Folder and file names are discovered case-insensitively (depth <= 4) because
the exact spelling is only known once the data is on disk. Ambiguities are
reported as problems, never guessed silently.

Coordinates: pixel coordinates are 0-based (x = column, y = row). Boxes are
converted to 0-based continuous coordinates by subtracting the convention
offset (0 or 1, contingent C5) from all four values. A unit is addressed
internally by its grid index (i, j) = (row band, column band), 0-based; the
file name NN_R_C maps to (i, j) = (R - 1, C - 1), or to (C - 1, R - 1) under
contingent C9 (scenes stored transposed).

The data are untrusted input: XML files are size-limited before parsing, and
``images_stitch.py`` from the download is never imported or run.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**31))  # before the first cv2 import

import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from . import rule

DEFAULT_ROOT = Path.home() / "LS-SSDD"  # public copy: neutral path
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
XML_MAX_BYTES = 64 * 1024 * 1024
SUBID_RE = re.compile(r"^(\d{1,2})_(\d{1,2})_(\d{1,2})$")
IMAGESET_NAMES = ("train", "test", "test_inshore", "test_offshore")

DIR_NAMES = {
    "vv": "jpegimages",
    "vh": "jpegimages_vh",
    "ann": "annotations",
    "sub_train": "jpegimages_sub_train",
    "sub_test": "jpegimages_sub_test",
    "imagesets": "imagesets",
}

# ------------------------------------------------------------------ ids


def parse_subid(name: str) -> tuple[int, int, int]:
    """'NN_R_C' (with or without extension or folders) -> (scene, R, C), 1-based."""
    stem = Path(name.strip()).stem if "." in Path(name.strip()).name else Path(name.strip()).name
    m = SUBID_RE.match(stem)
    if not m:
        raise ValueError(f"not a sub-image id: {name!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def subid(scene: int, r: int, c: int) -> str:
    return f"{scene:02d}_{r}_{c}"


def named_to_grid(r: int, c: int, swap_rc: bool = False) -> tuple[int, int]:
    """File-name (R, C), 1-based -> grid (i, j), 0-based."""
    return (c - 1, r - 1) if swap_rc else (r - 1, c - 1)


def grid_to_named(i: int, j: int, swap_rc: bool = False) -> tuple[int, int]:
    return (j + 1, i + 1) if swap_rc else (i + 1, j + 1)


def grid_offset(i: int, j: int, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> tuple[int, int]:
    """Top-left pixel (y0, x0) of grid unit (i, j)."""
    return i * geom.unit, j * geom.unit


def unit_index(i, j, geom: rule.Geometry = rule.DEFAULT_GEOMETRY):
    """Flat unit index within a scene (row-major over the grid)."""
    return np.asarray(i) * geom.n_cols + np.asarray(j)


def global_unit_index(scene, i, j, geom: rule.Geometry = rule.DEFAULT_GEOMETRY):
    """Scene-major flat index over all scenes (scene 1 first)."""
    return (np.asarray(scene) - 1) * geom.n_units + unit_index(i, j, geom)


# ------------------------------------------------------------------ discovery


@dataclass
class Layout:
    root: Path
    dirs: dict = field(default_factory=dict)
    scene_vv: dict = field(default_factory=dict)
    scene_vh: dict = field(default_factory=dict)
    scene_xml: dict = field(default_factory=dict)
    sub_images: dict = field(default_factory=dict)  # id -> path
    sub_split: dict = field(default_factory=dict)  # id -> "train" / "test"
    sub_xml: dict = field(default_factory=dict)  # id -> path
    imagesets: dict = field(default_factory=dict)  # name -> path
    stitch_tool: Optional[Path] = None
    problems: list = field(default_factory=list)


def _walk_dirs(root: Path, max_depth: int = 4) -> list[Path]:
    out = [root]
    root_depth = len(root.parts)
    for dirpath, dirnames, _ in os.walk(root):
        d = Path(dirpath)
        if len(d.parts) - root_depth >= max_depth:
            dirnames[:] = []
            continue
        dirnames[:] = sorted(n for n in dirnames if not n.startswith("."))
        out.extend(d / n for n in dirnames)
    return out


def _scene_files(d: Path, exts: tuple, problems: list, label: str) -> dict:
    found: dict = {}
    for p in sorted(d.iterdir()):
        if p.name.startswith(".") or p.suffix.lower() not in exts:
            continue
        nums = re.findall(r"\d+", p.stem)
        if SUBID_RE.match(p.stem) or len(nums) != 1 or not 1 <= int(nums[0]) <= 99:
            problems.append(f"{label}: unexpected file name {p.name}")
            continue
        k = int(nums[0])
        if k in found:
            problems.append(f"{label}: two files for scene {k}: {found[k].name}, {p.name}")
        found[k] = p
    return found


def discover(root: Path | str = DEFAULT_ROOT, max_depth: int = 4) -> Layout:
    """Find every documented component under ``root``; record problems instead of guessing."""
    root = Path(root)
    lay = Layout(root=root)
    if not root.is_dir():
        lay.problems.append(f"root does not exist: {root}")
        return lay
    dirs = _walk_dirs(root, max_depth)
    by_name: dict = {}
    for d in dirs:
        by_name.setdefault(d.name.lower(), []).append(d)
    for key, name in DIR_NAMES.items():
        hits = by_name.get(name, [])
        if len(hits) == 1:
            lay.dirs[key] = hits[0]
        elif len(hits) > 1:
            lay.problems.append(f"ambiguous folder {name}: {[str(h) for h in hits]}")
        else:
            lay.problems.append(f"missing folder {name}")
    if "vv" in lay.dirs:
        lay.scene_vv = _scene_files(lay.dirs["vv"], IMG_EXT, lay.problems, "JPEGImages")
    if "vh" in lay.dirs:
        lay.scene_vh = _scene_files(lay.dirs["vh"], IMG_EXT, lay.problems, "JPEGImages_VH")
    if "ann" in lay.dirs:
        lay.scene_xml = _scene_files(lay.dirs["ann"], (".xml",), lay.problems, "Annotations")
    for split in ("train", "test"):
        d = lay.dirs.get(f"sub_{split}")
        if d is None:
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            try:
                k, r, c = parse_subid(p.name)
            except ValueError:
                lay.problems.append(f"sub-image folder {d.name}: unexpected file {p.name}")
                continue
            sid = subid(k, r, c)
            if sid in lay.sub_images:
                lay.problems.append(f"duplicate sub-image {sid}")
            lay.sub_images[sid] = p
            lay.sub_split[sid] = split
    # sub-image XMLs: any folder other than the scene Annotations folder holding NN_R_C.xml
    ann = lay.dirs.get("ann")
    sub_xml_dirs = []
    for d in dirs:
        if ann is not None and d == ann:
            continue
        try:
            names = [p for p in d.iterdir() if p.suffix.lower() == ".xml"]
        except OSError:
            continue
        hits = [p for p in names if SUBID_RE.match(p.stem)]
        if hits:
            sub_xml_dirs.append(d)
            for p in hits:
                k, r, c = parse_subid(p.name)
                sid = subid(k, r, c)
                if sid in lay.sub_xml:
                    lay.problems.append(f"duplicate sub-image XML {sid}")
                lay.sub_xml[sid] = p
    lay.dirs["sub_xml"] = sub_xml_dirs
    if "imagesets" in lay.dirs:
        for p in sorted(lay.dirs["imagesets"].rglob("*.txt")):
            n = p.stem.lower()
            if n in IMAGESET_NAMES:
                if n in lay.imagesets:
                    lay.problems.append(f"ambiguous ImageSets file {n}: {lay.imagesets[n]}, {p}")
                lay.imagesets[n] = p
        for n in IMAGESET_NAMES:
            if n not in lay.imagesets:
                lay.problems.append(f"missing ImageSets file {n}.txt")
    st = [p for p in root.rglob("images_stitch.py")]
    lay.stitch_tool = st[0] if st else None
    return lay


# ------------------------------------------------------------------ XML


@dataclass
class VocAnnotation:
    width: Optional[int]
    height: Optional[int]
    depth: Optional[int]
    boxes: np.ndarray  # (N, 4) xmin, ymin, xmax, ymax as stored
    names: list
    difficult: np.ndarray  # (N,) int


def parse_voc(path: Path | str) -> VocAnnotation:
    path = Path(path)
    if path.stat().st_size > XML_MAX_BYTES:
        raise ValueError(f"refusing to parse oversized XML {path}")
    root = ET.parse(path).getroot()

    def _int(node, tag):
        e = node.find(tag) if node is not None else None
        try:
            return int(float(e.text)) if e is not None and e.text else None
        except ValueError:
            return None

    size = root.find("size")
    boxes, names, diff = [], [], []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        vals = [float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append(vals)
        n = obj.find("name")
        names.append(n.text.strip() if n is not None and n.text else "")
        d = obj.find("difficult")
        diff.append(int(float(d.text)) if d is not None and d.text else 0)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return VocAnnotation(_int(size, "width"), _int(size, "height"), _int(size, "depth"), b, names, np.asarray(diff, int))


def to_zero_based(boxes: np.ndarray, one_based: bool) -> np.ndarray:
    """Contingent C5: subtract 1 from all four coordinates if the XMLs are 1-based."""
    b = np.asarray(boxes, dtype=np.float64).copy()
    if one_based:
        b -= 1.0
    return b


def scene_boxes(lay: Layout, scene: int, one_based: bool = False) -> np.ndarray:
    """All ship boxes of a scene XML in 0-based coordinates (every difficult flag counts)."""
    return to_zero_based(parse_voc(lay.scene_xml[scene]).boxes, one_based)


def sub_boxes_in_scene(
    lay: Layout, sid: str, one_based: bool = False, swap_rc: bool = False, geom: rule.Geometry = rule.DEFAULT_GEOMETRY
) -> np.ndarray:
    """Boxes of a sub-image XML, shifted into scene coordinates."""
    k, r, c = parse_subid(sid)
    i, j = named_to_grid(r, c, swap_rc)
    y0, x0 = grid_offset(i, j, geom)
    b = to_zero_based(parse_voc(lay.sub_xml[sid]).boxes, one_based)
    return b + np.array([x0, y0, x0, y0], dtype=np.float64)


def centres(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])


def ship_units(boxes: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY, cell: Optional[int] = None):
    """Grid cell (i, j) of each ship centre (section 2.2, clipped to the grid)."""
    cell = geom.unit if cell is None else cell
    cx, cy = centres(boxes)
    i = np.clip(np.floor(cy / cell).astype(int), 0, geom.H // cell - 1)
    j = np.clip(np.floor(cx / cell).astype(int), 0, geom.W // cell - 1)
    return i, j


def ships_per_unit(boxes: np.ndarray, geom: rule.Geometry = rule.DEFAULT_GEOMETRY) -> np.ndarray:
    """n_u on the unit grid, shape (n_rows, n_cols)."""
    i, j = ship_units(boxes, geom)
    n = np.zeros((geom.n_rows, geom.n_cols), dtype=np.int64)
    np.add.at(n, (i, j), 1)
    return n


# ------------------------------------------------------------------ ImageSets


def read_imageset(path: Path | str) -> list[str]:
    """Sub-image ids listed in an ImageSets file, normalised to 'NN_R_C'."""
    out = []
    for line in Path(path).read_text(errors="replace").splitlines():
        t = line.strip().split()[0] if line.strip() else ""
        if not t:
            continue
        k, r, c = parse_subid(t)
        out.append(subid(k, r, c))
    return out


# ------------------------------------------------------------------ images


def jpeg_info(path: Path | str) -> dict:
    """Read a JPEG header (SOF marker) without decoding: size, components, precision."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            return {"jpeg": False}
        while True:
            b = f.read(1)
            if not b:
                return {"jpeg": True, "error": "no SOF marker"}
            if b != b"\xff":
                continue
            m = f.read(1)
            while m == b"\xff":
                m = f.read(1)
            mk = m[0]
            if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
                continue
            seg_len = struct.unpack(">H", f.read(2))[0]
            if mk in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                prec, h, w, nc = struct.unpack(">BHHB", f.read(6))
                return {
                    "jpeg": True,
                    "precision_bits": prec,
                    "height": h,
                    "width": w,
                    "components": nc,
                    "progressive": mk in (0xC2, 0xC6, 0xCA, 0xCE),
                    "sof": hex(mk),
                }
            f.seek(seg_len - 2, 1)


def load_plane(path: Path | str, geom: Optional[rule.Geometry] = None) -> np.ndarray:
    """Decode a scene or sub-image to a uint8 2-D plane (kept in RAM only)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"could not decode {path}")
    if geom is not None and img.shape != (geom.H, geom.W):
        raise ValueError(f"{path}: shape {img.shape} != expected {(geom.H, geom.W)}")
    return img


def load_planes(vv_path: Path | str, vh_path: Optional[Path | str], geom: Optional[rule.Geometry] = None,
                concurrent: bool = True) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode VV and VH. concurrent=True (ANALYSIS_RULE_v2.md section 8.8 [A1]): two threads, one
    libjpeg decode each (OpenCV releases the GIL); the planes are identical to sequential decoding
    (tests/test_lsssdd.py). The decode stage ends when both planes are in memory. vh_path None:
    VV only (rows 1, 2, 9v and contingent C1)."""
    if vh_path is None:
        return load_plane(vv_path, geom), None
    if not concurrent:
        return load_plane(vv_path, geom), load_plane(vh_path, geom)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as ex:
        fv = ex.submit(load_plane, vv_path, geom)
        fh = ex.submit(load_plane, vh_path, geom)
        return fv.result(), fh.result()


def load_unchanged(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"could not decode {path}")
    return img


def iter_plane_strips(
    plane: np.ndarray, strip_rows: int = rule.CFAR_STRIP_ROWS, halo: int = rule.CFAR_HALO
) -> Iterator[tuple[int, int, int, np.ndarray]]:
    """Yield (r0, r1, a0, view) with view = plane[a0:a1] (a strip plus halo, no copy)."""
    H = plane.shape[0]
    for r0 in range(0, H, strip_rows):
        r1 = min(H, r0 + strip_rows)
        a0, a1 = max(0, r0 - halo), min(H, r1 + halo)
        yield r0, r1, a0, plane[a0:a1]


def crop_unit(plane: np.ndarray, i: int, j: int, geom: rule.Geometry = rule.DEFAULT_GEOMETRY, margin: int = 0) -> np.ndarray:
    """Core of unit (i, j) plus a margin, zero padding outside the scene."""
    y0, x0 = grid_offset(i, j, geom)
    return crop_padded(plane, y0 - margin, x0 - margin, geom.unit + 2 * margin, geom.unit + 2 * margin)


def crop_padded(plane: np.ndarray, y0: int, x0: int, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=plane.dtype)
    H, W = plane.shape[:2]
    ya, yb = max(0, y0), min(H, y0 + h)
    xa, xb = max(0, x0), min(W, x0 + w)
    if ya < yb and xa < xb:
        out[ya - y0 : yb - y0, xa - x0 : xb - x0] = plane[ya:yb, xa:xb]
    return out


def scene_split(scene: int) -> str:
    return "train" if scene in rule.TRAIN_SCENES else "test"
