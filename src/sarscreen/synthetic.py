"""Synthetic SAR-like scenes for tests (no LS-SSDD pixel is used anywhere here).

* Speckle: gamma intensity with L looks (L = 1 is exponential).
* K-distributed clutter: gamma speckle times a gamma texture of shape nu
  (block-constant texture when texture_px > 1).
* Land: a smooth random coastline; land is brighter and strongly textured,
  more so in VH (volume scattering).
* Targets: point-like ships (small bright blobs) and extended ships (bright
  elongated rectangles), placed at sea only; boxes are their extents.
* 8-bit product: log (dB) stretch with percentile clipping, optional JPEG
  round trip, mimicking how LS-SSDD JPEGs differ from linear intensity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import rule


def gamma_intensity(shape, looks: float, mean: float, rng: np.random.Generator) -> np.ndarray:
    return rng.gamma(looks, mean / looks, size=shape)


def k_intensity(shape, looks: float, nu: float, mean: float, rng: np.random.Generator, texture_px: int = 1) -> np.ndarray:
    H, W = shape
    if texture_px > 1:
        th, tw = -(-H // texture_px), -(-W // texture_px)
        tex = rng.gamma(nu, 1.0 / nu, size=(th, tw))
        tex = np.repeat(np.repeat(tex, texture_px, 0), texture_px, 1)[:H, :W]
    else:
        tex = rng.gamma(nu, 1.0 / nu, size=shape)
    return mean * tex * rng.gamma(looks, 1.0 / looks, size=shape)


def coastline_mask(H: int, W: int, rng: np.random.Generator, frac: float = 0.25, amp: float = 0.06,
                   waves: float = 2.0) -> np.ndarray:
    """Land on the left of a sinusoidal coastline x < W (frac + amp sin(...))."""
    y = np.arange(H)[:, None]
    x = np.arange(W)[None, :]
    phase = rng.uniform(0, 2 * np.pi)
    edge = W * (frac + amp * np.sin(2 * np.pi * waves * y / H + phase))
    return x < edge


def to_uint8(intensity: np.ndarray, db_lo: float, db_hi: float) -> np.ndarray:
    """Log stretch: dB values in [db_lo, db_hi] mapped linearly to [0, 255], clipped."""
    db = 10.0 * np.log10(np.maximum(intensity, 1e-12))
    u = (db - db_lo) / (db_hi - db_lo) * 255.0
    return np.clip(np.rint(u), 0, 255).astype(np.uint8)


def jpeg_roundtrip(u8: np.ndarray, quality: int = 92) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


@dataclass
class SyntheticScene:
    vv: np.ndarray
    vh: np.ndarray
    boxes: np.ndarray  # (N, 4) xmin, ymin, xmax, ymax, 0-based continuous
    land_px: np.ndarray  # true land mask (pixels)
    kinds: list = field(default_factory=list)


def make_scene(geom: rule.Geometry, seed: int, n_point: int = 40, n_extended: int = 10, coast: bool = True,
               coast_frac: float = 0.25, looks: float = 4.0, nu: float = 6.0, ship_db: tuple = (8.0, 18.0),
               nodata_cols: int = 0, jpeg: bool = True, n_harbour: int = 6,
               range_gradient_db: float = 0.0, harbour_dist: tuple = (4, 60)) -> SyntheticScene:
    """A synthetic dual-pol scene on ``geom`` with ships, optional coastline and no-data border.

    range_gradient_db: sea backscatter falls linearly (in dB) by this amount from the
    first to the last column, like the incidence-angle trend of a Sentinel-1 IW scene.
    n_harbour ships are placed near the coast: the box's distance to land lies in
    harbour_dist = (min, max) px. The default (4, 60) is the original setting; (1, 12) puts
    moored ships against the coast (no pixel on land), inside the exclusion band."""
    rng = np.random.default_rng(seed)
    H, W = geom.H, geom.W
    land = coastline_mask(H, W, rng, frac=coast_frac) if coast else np.zeros((H, W), bool)
    trend = 10 ** (-np.linspace(0.0, range_gradient_db, W)[None, :] / 10.0)
    vv = k_intensity((H, W), looks, nu, 1.0, rng) * trend
    vh = k_intensity((H, W), looks, nu, 0.2, rng) * trend
    if land.any():
        # land texture is shared by VV and VH (same scatterers); speckle is independent
        tex = k_intensity((H, W), 1e6, 1.5, 1.0, rng, texture_px=8)
        vv_land = 6.0 * tex * rng.gamma(looks, 1.0 / looks, size=(H, W))
        vh_land = 2.5 * tex * rng.gamma(looks, 1.0 / looks, size=(H, W))
        vv[land] = vv_land[land]
        vh[land] = vh_land[land]
    boxes, kinds = [], []
    sea = ~land
    dist_land = cv2.distanceTransform(sea.astype(np.uint8), cv2.DIST_L2, 3) if land.any() else np.full((H, W), 1e9)

    def place(w: int, h: int, near_coast: bool) -> Optional[tuple[int, int]]:
        for _ in range(200):
            x0 = int(rng.integers(max(nodata_cols, 0) + 2, W - w - 2))
            y0 = int(rng.integers(2, H - h - 2))
            d = dist_land[y0 : y0 + h, x0 : x0 + w]
            if d.min() < (harbour_dist[0] if near_coast else 4):
                continue
            if near_coast and d.min() > harbour_dist[1]:
                continue
            return x0, y0
        return None

    specs = [("point", False)] * n_point + [("extended", False)] * n_extended + [("point", True)] * (n_harbour if coast else 0)
    for kind, near in specs:
        if kind == "point":
            w, h = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        else:
            if rng.random() < 0.5:
                w, h = int(rng.integers(14, 30)), int(rng.integers(5, 9))
            else:
                w, h = int(rng.integers(5, 9)), int(rng.integers(14, 30))
        pos = place(w, h, near)
        if pos is None:
            continue
        x0, y0 = pos
        amp = 10 ** (rng.uniform(*ship_db) / 10.0)
        blob = amp * rng.gamma(looks, 1.0 / looks, size=(h, w))
        vv[y0 : y0 + h, x0 : x0 + w] += blob
        vh[y0 : y0 + h, x0 : x0 + w] += 0.5 * blob
        boxes.append([x0, y0, x0 + w, y0 + h])
        kinds.append(kind)
    vv8 = to_uint8(vv, -12.0, 22.0)
    vh8 = to_uint8(vh, -18.0, 16.0)
    if nodata_cols > 0:
        vv8[:, :nodata_cols] = 0
        vh8[:, :nodata_cols] = 0
    if jpeg:
        vv8, vh8 = jpeg_roundtrip(vv8), jpeg_roundtrip(vh8)
        if nodata_cols > 0:
            vv8[:, :nodata_cols] = 0
            vh8[:, :nodata_cols] = 0
    return SyntheticScene(vv8, vh8, np.asarray(boxes, dtype=np.float64).reshape(-1, 4), land, kinds)


TEST_GEOMETRY = rule.Geometry(H=1600, W=2400, unit=80, block=16)
"""Scaled geometry for tests: 20 x 30 units of 80 px, 16 px blocks, so every frozen
filter size (61 / 31 px ring, 7 x 7 block median, 64-block components) still applies."""


# ------------------------------------------------------------------ fake dataset in the documented layout


def _voc_xml(name: str, w: int, h: int, boxes: np.ndarray) -> str:
    objs = "".join(
        f"<object><name>ship</name><difficult>0</difficult><bndbox><xmin>{b[0]:g}</xmin><ymin>{b[1]:g}</ymin>"
        f"<xmax>{b[2]:g}</xmax><ymax>{b[3]:g}</ymax></bndbox></object>"
        for b in boxes
    )
    return (f"<annotation><filename>{name}</filename><size><width>{w}</width><height>{h}</height>"
            f"<depth>1</depth></size>{objs}</annotation>")


def write_fake_dataset(root, geom: rule.Geometry = TEST_GEOMETRY, seed: int = 0, one_based: bool = False,
                       plant: tuple = (), quality: int = 95) -> dict:
    """Write a miniature LS-SSDD-like dataset (documented layout, scaled geometry) for tests
    and dry runs. ``plant`` may contain: "shift_vh" (VH rolled by 3 px in scene 2),
    "missing_vh" (scene 15 VH deleted), "box_offset" (sub-image boxes shifted by 5 px).
    Returns the ground truth used (boxes and land masks per scene)."""
    from pathlib import Path

    root = Path(root)
    for d in ("JPEGImages", "JPEGImages_VH", "Annotations", "JPEGImages_sub_train", "JPEGImages_sub_test",
              "Annotations_sub", "ImageSets/Main"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "images_stitch.py").write_text("raise SystemExit('never run')\n")
    off = 1.0 if one_based else 0.0
    truth = {}
    ids = {"train": [], "test": [], "test_inshore": [], "test_offshore": []}
    for k in rule.SCENES:
        sc = make_scene(geom, seed=seed + 101 * k, coast=(k % 4 != 0), n_point=30, n_extended=6,
                        nodata_cols=32 if k == 5 else 0, range_gradient_db=4.0)
        vh = sc.vh
        if "shift_vh" in plant and k == 2:
            vh = np.roll(vh, (3, 3), axis=(0, 1))
        cv2.imwrite(str(root / "JPEGImages" / f"{k:02d}.jpg"), sc.vv, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ("missing_vh" in plant and k == 15):
            cv2.imwrite(str(root / "JPEGImages_VH" / f"{k:02d}.jpg"), vh, [cv2.IMWRITE_JPEG_QUALITY, quality])
        (root / "Annotations" / f"{k:02d}.xml").write_text(_voc_xml(f"{k:02d}.jpg", geom.W, geom.H, sc.boxes + off))
        vv_dec = cv2.imread(str(root / "JPEGImages" / f"{k:02d}.jpg"), cv2.IMREAD_GRAYSCALE)
        split = "train" if k in rule.TRAIN_SCENES else "test"
        land_units = sc.land_px.reshape(geom.n_rows, geom.unit, geom.n_cols, geom.unit).any(axis=(1, 3))
        for i in range(geom.n_rows):
            for j in range(geom.n_cols):
                r, c = i + 1, j + 1
                sid = f"{k:02d}_{r}_{c}"
                y0, x0 = i * geom.unit, j * geom.unit
                sub = vv_dec[y0 : y0 + geom.unit, x0 : x0 + geom.unit]
                cv2.imwrite(str(root / f"JPEGImages_sub_{split}" / f"{sid}.jpg"), sub, [cv2.IMWRITE_JPEG_QUALITY, quality])
                b = sc.boxes.copy()
                vis = (b[:, 2] > x0) & (b[:, 0] < x0 + geom.unit) & (b[:, 3] > y0) & (b[:, 1] < y0 + geom.unit)
                bb = b[vis] - np.array([x0, y0, x0, y0], float)
                bb = np.clip(bb, 0, geom.unit)
                if "box_offset" in plant:
                    bb = bb + 5.0
                (root / "Annotations_sub" / f"{sid}.xml").write_text(_voc_xml(f"{sid}.jpg", geom.unit, geom.unit, bb + off))
                ids[split].append(sid)
                if split == "test":
                    ids["test_inshore" if land_units[i, j] else "test_offshore"].append(sid)
        truth[k] = {"boxes": sc.boxes, "land_px": sc.land_px}
    for name, lst in ids.items():
        (root / "ImageSets" / "Main" / f"{name}.txt").write_text("\n".join(lst) + "\n")
    return truth
