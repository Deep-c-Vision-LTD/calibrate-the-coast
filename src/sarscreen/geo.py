"""Geodesy helpers for the xView3-SAR location rule (rule version 3.0, Amendment 2).

pyproj is absent, so the UTM conversions are a short numpy implementation of the transverse
Mercator projection with the Krueger series to sixth order in the third flattening n, as given by
C. F. F. Karney, "Transverse Mercator with an accuracy of a few nanometers", Journal of Geodesy
85(8):475-485, 2011 (eqs. 7 to 21, 35 and 36). Within a UTM zone the series error is a few
nanometres; the inverse solves for the latitude with Newton's method (Karney eqs. 19 to 21).

Location rule (ANALYSIS_RULE_v3.md [A2] Locations and AMENDMENT_2.md G15; metadata only, no
pixel, no label): the footprint of a scene is the lon/lat bounding box of the four corners of its
VV raster extent (pixel-corner coordinates (0, 0), (W, 0), (0, H) and (W, H), mapped through the
GeoTIFF georeferencing and the UTM inverse); two scenes share a location if their footprints have
intersection over union >= 0.5 (IoU computed on the lon/lat boxes in degrees); locations are the
connected components, with IDs 1, 2, ... in the order of the smallest scene ID (Python str order)
of each component. The region
(descriptive only) is the nearest of four centres by great-circle distance from the footprint
centre. Footprints crossing the antimeridian are refused (no xView3 region is near it).
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
UTM_K0 = 0.9996
UTM_FALSE_EASTING = 500000.0
UTM_FALSE_NORTHING_SOUTH = 10000000.0
EARTH_MEAN_RADIUS_KM = 6371.0088  # IUGG mean radius R1 = (2a + b) / 3 of WGS84

# Region centres (lat, lon) in degrees, in the fixed order of C_fit_plan section 1.3.
REGIONS: Tuple[Tuple[str, float, float], ...] = (
    ("Adriatic", 43.0, 15.5),
    ("Gulf of Guinea", 3.0, 4.0),
    ("Iceland", 65.0, -18.0),
    ("Norway", 66.0, 13.0),
)

Bbox = Tuple[float, float, float, float]  # (lon_min, lat_min, lon_max, lat_max)


# ------------------------------------------------------------------ Krueger series


def _series(f: float):
    """Rectifying radius A and the alpha (forward) and beta (inverse) coefficients, Karney eqs. 14, 35, 36."""
    n = f / (2.0 - f)
    n2, n3, n4, n5, n6 = n ** 2, n ** 3, n ** 4, n ** 5, n ** 6
    a_fac = (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0) / (1.0 + n)
    alpha = (
        n / 2 - 2 * n2 / 3 + 5 * n3 / 16 + 41 * n4 / 180 - 127 * n5 / 288 + 7891 * n6 / 37800,
        13 * n2 / 48 - 3 * n3 / 5 + 557 * n4 / 1440 + 281 * n5 / 630 - 1983433 * n6 / 1935360,
        61 * n3 / 240 - 103 * n4 / 140 + 15061 * n5 / 26880 + 167603 * n6 / 181440,
        49561 * n4 / 161280 - 179 * n5 / 168 + 6601661 * n6 / 7257600,
        34729 * n5 / 80640 - 3418889 * n6 / 1995840,
        212378941 * n6 / 319334400,
    )
    beta = (
        n / 2 - 2 * n2 / 3 + 37 * n3 / 96 - n4 / 360 - 81 * n5 / 512 + 96199 * n6 / 604800,
        n2 / 48 + n3 / 15 - 437 * n4 / 1440 + 46 * n5 / 105 - 1118711 * n6 / 3870720,
        17 * n3 / 480 - 37 * n4 / 840 - 209 * n5 / 4480 + 5569 * n6 / 90720,
        4397 * n4 / 161280 - 11 * n5 / 504 - 830251 * n6 / 7257600,
        4583 * n5 / 161280 - 108847 * n6 / 3991680,
        20648693 * n6 / 638668800,
    )
    return a_fac, alpha, beta


def _taup(tau: np.ndarray, e: float) -> np.ndarray:
    """tan of the conformal latitude from tau = tan(phi) (Karney eqs. 7 to 9)."""
    tau1 = np.hypot(1.0, tau)
    sig = np.sinh(e * np.arctanh(e * tau / tau1))
    return tau * np.hypot(1.0, sig) - sig * tau1


def _tau_from_taup(taup: np.ndarray, e: float, iterations: int = 5) -> np.ndarray:
    """Invert _taup by Newton's method (Karney eqs. 19 to 21)."""
    e2m = 1.0 - e * e
    tau = taup / e2m
    for _ in range(iterations):
        tau1 = np.hypot(1.0, tau)
        taupa = _taup(tau, e)
        tau = tau + (taup - taupa) / np.hypot(1.0, taupa) * (1.0 + e2m * tau * tau) / (e2m * tau1)
    return tau


def tm_forward(lon, lat, lon0: float, k0: float = UTM_K0, a: float = WGS84_A, f: float = WGS84_F,
               lat0: float = 0.0, false_easting: float = 0.0, false_northing: float = 0.0):
    """Transverse Mercator (lon, lat in degrees) -> (x, y) in metres on any ellipsoid.

    y is measured from the latitude of origin lat0 (0 for UTM)."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    e = np.sqrt(f * (2.0 - f))
    a_fac, alpha, _ = _series(f)
    big_a = a * a_fac
    lam = np.radians((lon - lon0 + 180.0) % 360.0 - 180.0)
    taup = _taup(np.tan(np.radians(lat)), e)
    xip = np.arctan2(taup, np.cos(lam))
    etap = np.arcsinh(np.sin(lam) / np.hypot(taup, np.cos(lam)))
    xi, eta = xip.copy(), etap.copy()
    for j, al in enumerate(alpha, start=1):
        xi = xi + al * np.sin(2 * j * xip) * np.cosh(2 * j * etap)
        eta = eta + al * np.cos(2 * j * xip) * np.sinh(2 * j * etap)
    y0 = 0.0
    if lat0 != 0.0:
        xi0 = np.arctan(_taup(np.tan(np.radians(lat0)), e))
        y0 = xi0 + sum(al * np.sin(2 * j * xi0) for j, al in enumerate(alpha, start=1))
    x = false_easting + k0 * big_a * eta
    y = false_northing + k0 * big_a * (xi - y0)
    return x, y


def tm_inverse(x, y, lon0: float, k0: float = UTM_K0, a: float = WGS84_A, f: float = WGS84_F,
               lat0: float = 0.0, false_easting: float = 0.0, false_northing: float = 0.0):
    """Inverse of tm_forward: (x, y) in metres -> (lon, lat) in degrees."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e = np.sqrt(f * (2.0 - f))
    a_fac, alpha, beta = _series(f)
    big_a = a * a_fac
    y0 = 0.0
    if lat0 != 0.0:
        xi0 = np.arctan(_taup(np.tan(np.radians(lat0)), e))
        y0 = xi0 + sum(al * np.sin(2 * j * xi0) for j, al in enumerate(alpha, start=1))
    xi = (y - false_northing) / (k0 * big_a) + y0
    eta = (x - false_easting) / (k0 * big_a)
    xip, etap = xi.copy(), eta.copy()
    for j, be in enumerate(beta, start=1):
        xip = xip - be * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        etap = etap - be * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    s, c = np.sinh(etap), np.cos(xip)
    taup = np.sin(xip) / np.hypot(s, c)
    lam = np.arctan2(s, c)
    lat = np.degrees(np.arctan(_tau_from_taup(taup, e)))
    lon = (lon0 + np.degrees(lam) + 180.0) % 360.0 - 180.0
    return lon, lat


# ------------------------------------------------------------------ UTM


def utm_central_meridian(zone: int) -> float:
    if not 1 <= int(zone) <= 60:
        raise ValueError(f"UTM zone {zone} outside 1..60")
    return 6.0 * int(zone) - 183.0


def utm_to_lonlat(easting, northing, zone: int, northern: bool):
    """WGS84 UTM (metres) -> (lon, lat) in degrees, vectorised."""
    fn = 0.0 if northern else UTM_FALSE_NORTHING_SOUTH
    return tm_inverse(easting, northing, utm_central_meridian(zone), UTM_K0, WGS84_A, WGS84_F,
                      0.0, UTM_FALSE_EASTING, fn)


def lonlat_to_utm(lon, lat, zone: int, northern: bool):
    """(lon, lat) in degrees -> WGS84 UTM (easting, northing) in metres in the given zone."""
    fn = 0.0 if northern else UTM_FALSE_NORTHING_SOUTH
    return tm_forward(lon, lat, utm_central_meridian(zone), UTM_K0, WGS84_A, WGS84_F,
                      0.0, UTM_FALSE_EASTING, fn)


def epsg_to_utm(epsg: int) -> Tuple[int, bool]:
    """EPSG 326zz (WGS 84 / UTM zone zz N) or 327zz (zone zz S) -> (zone, northern)."""
    epsg = int(epsg)
    if 32601 <= epsg <= 32660:
        return epsg - 32600, True
    if 32701 <= epsg <= 32760:
        return epsg - 32700, False
    raise ValueError(f"EPSG {epsg} is not a WGS 84 / UTM code (32601..32660, 32701..32760)")


# ------------------------------------------------------------------ pixels and footprints


def _check_geo(info):
    if info.geotransform is None:
        raise ValueError(f"{getattr(info, 'path', 'raster')}: no affine georeferencing")
    if info.epsg is None:
        raise ValueError(f"{getattr(info, 'path', 'raster')}: no EPSG code in the GeoKeys")


def map_to_lonlat(x, y, epsg: int):
    if int(epsg) == 4326:  # GeoTIFF stores geographic coordinates as x = lon, y = lat
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    zone, northern = epsg_to_utm(epsg)
    return utm_to_lonlat(x, y, zone, northern)


def lonlat_to_map(lon, lat, epsg: int):
    if int(epsg) == 4326:
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    zone, northern = epsg_to_utm(epsg)
    return lonlat_to_utm(lon, lat, zone, northern)


def pixel_to_lonlat(info, col, row):
    """lon/lat of pixel-corner coordinates (col, row); the centre of pixel (r, c) is (c + 0.5, r + 0.5)."""
    from .geotiff import pixel_to_map

    _check_geo(info)
    x, y = pixel_to_map(info.geotransform, col, row)
    return map_to_lonlat(x, y, info.epsg)


def lonlat_to_pixel(info, lon, lat):
    """Pixel-corner coordinates (col, row) of lon/lat; floor() gives the pixel index."""
    from .geotiff import map_to_pixel

    _check_geo(info)
    x, y = lonlat_to_map(lon, lat, info.epsg)
    return map_to_pixel(info.geotransform, x, y)


def footprint_lonlat(info) -> Bbox:
    """lon/lat bounding box (lon_min, lat_min, lon_max, lat_max) of the four raster corners.

    Exactly the four outer corners of the raster (pixel-corner coordinates (0, 0), (W, 0), (0, H)
    and (W, H)), as ANALYSIS_RULE_v3.md [A2] Locations states; no edge point is added, so the box
    can miss the edge bulge of a UTM grid in lon/lat (the rule defines the footprint this way)."""
    w, h = float(info.width), float(info.height)
    cols = np.array([0.0, w, 0.0, w])
    rows = np.array([0.0, 0.0, h, h])
    lon, lat = pixel_to_lonlat(info, cols, rows)
    if float(lon.max() - lon.min()) > 180.0:
        raise ValueError("footprint crosses the antimeridian (not supported)")
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


def footprint_centre(bbox: Bbox) -> Tuple[float, float]:
    """(lon, lat) centre of a lon/lat bounding box."""
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


# ------------------------------------------------------------------ locations


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x_min, y_min, x_max, y_max) boxes (0 if the union is empty)."""
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    if ax1 < ax0 or ay1 < ay0 or bx1 < bx0 or by1 < by0:
        raise ValueError("box with max < min")
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def locations_from_footprints(footprints: Mapping[str, Sequence[float]], iou: float = 0.5) -> Dict[str, int]:
    """Location label of each scene: connected components of the graph 'footprint IoU >= iou'.

    Labels are 1, 2, 3, ... in the order of the smallest scene ID (Python str order) of each
    component (ANALYSIS_RULE_v3.md [A2] Locations), so they do not depend on the input order.
    Returns {scene_id: label} in ID order."""
    ids = sorted(footprints)
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = [footprints[s] for s in ids]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if bbox_iou(boxes[i], boxes[j]) >= iou:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)  # the root is always the smallest index
    labels: Dict[int, int] = {}
    out: Dict[str, int] = {}
    for i, s in enumerate(ids):  # ids are sorted, so roots appear in order of their smallest ID
        r = find(i)
        if r not in labels:
            labels[r] = len(labels) + 1  # location IDs start at 1
        out[s] = labels[r]
    return out


# ------------------------------------------------------------------ distances and regions


def great_circle_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km on a sphere of radius 6371.0088 km (haversine formula)."""
    p1, p2 = np.radians(np.asarray(lat1, dtype=np.float64)), np.radians(np.asarray(lat2, dtype=np.float64))
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    h = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_MEAN_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def region_distances_km(lon, lat) -> np.ndarray:
    """Distances (km) to the REGIONS centres, shape (..., 4) in REGIONS order."""
    return np.stack([great_circle_km(lon, lat, rlon, rlat) for _, rlat, rlon in REGIONS], axis=-1)


def nearest_region(lon, lat):
    """Name of the nearest REGIONS centre (ties go to the earlier region); array input gives an array."""
    d = region_distances_km(lon, lat)
    names = np.array([r[0] for r in REGIONS], dtype=object)
    k = np.argmin(d, axis=-1)
    if np.ndim(k) == 0:
        return str(names[int(k)])
    return names[k]
