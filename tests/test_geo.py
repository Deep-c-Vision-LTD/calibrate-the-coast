"""Geodesy helpers (sarscreen.geo): UTM forward and inverse against published worked examples,
round trips, independent checks (meridian arc by quadrature, conformality), footprints, IoU,
location components and regions."""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from sarscreen import geo
from sarscreen import geotiff as gt

import _tiffwrite as tw


def _dms(d, m, s):
    return d + m / 60.0 + s / 3600.0


# ------------------------------------------------------------------ published reference points


@pytest.mark.s15(15)
def test_snyder_1987_transverse_mercator_example():
    """J. P. Snyder, "Map Projections: A Working Manual", USGS Professional Paper 1395 (1987),
    Appendix A, numerical example for the ellipsoidal Transverse Mercator: Clarke 1866 ellipsoid
    (a = 6378206.4 m, e^2 = 0.00676866), lambda0 = 75 W, phi0 = 0, k0 = 0.9996;
    point 40 30' N, 73 30' W -> x = 127,106.5 m, y = 4,484,124.4 m (given to 0.1 m)."""
    a, e2 = 6378206.4, 0.00676866
    f = 1.0 - math.sqrt(1.0 - e2)
    x, y = geo.tm_forward(-73.5, 40.5, -75.0, 0.9996, a, f)
    assert abs(x - 127106.5) < 0.06 and abs(y - 4484124.4) < 0.06
    lon, lat = geo.tm_inverse(127106.5, 4484124.4, -75.0, 0.9996, a, f)
    assert abs(lat - 40.5) * 111000 < 0.06 and abs(lon + 73.5) * 111000 * math.cos(math.radians(40.5)) < 0.06


@pytest.mark.s15(15)
def test_ordnance_survey_national_grid_example():
    """Ordnance Survey, "A guide to coordinate systems in Great Britain", Annex C worked example
    (latitude and longitude to eastings and northings): Airy 1830 ellipsoid (a = 6377563.396 m,
    b = 6356256.909 m), F0 = 0.9996012717, true origin 49 N 2 W, false origin E0 = 400,000 m,
    N0 = -100,000 m; point 52 39' 27.2531" N, 1 43' 4.5177" E -> E = 651,409.903 m, N = 313,177.270 m."""
    a, b = 6377563.396, 6356256.909
    f = (a - b) / a
    lat, lon = _dms(52, 39, 27.2531), _dms(1, 43, 4.5177)
    kw = dict(k0=0.9996012717, a=a, f=f, lat0=49.0, false_easting=400000.0, false_northing=-100000.0)
    e, n = geo.tm_forward(lon, lat, -2.0, **kw)
    assert abs(e - 651409.903) < 0.001 and abs(n - 313177.270) < 0.001
    lon2, lat2 = geo.tm_inverse(651409.903, 313177.270, -2.0, **kw)
    assert abs(lat2 - lat) * 111000 < 0.001 and abs(lon2 - lon) * 111000 < 0.001


@pytest.mark.s15(15)
def test_geographiclib_geoconvert_example():
    """C. F. F. Karney, GeographicLib, GeoConvert manual page, example
    "echo 33.3 44.4 | GeoConvert -u" -> "38n 444140.54 3684706.36" (WGS84, UTM zone 38 N, cm)."""
    e, n = geo.lonlat_to_utm(44.4, 33.3, 38, True)
    assert abs(e - 444140.54) < 0.01 and abs(n - 3684706.36) < 0.01
    lon, lat = geo.utm_to_lonlat(444140.54, 3684706.36, 38, True)
    assert abs(lat - 33.3) * 111000 < 0.01 and abs(lon - 44.4) * 111000 < 0.01


# ------------------------------------------------------------------ round trips and independent checks

ROUND_TRIP_ZONES = [(z, True) for z in range(28, 35)] + [(33, False)]
M_PER_DEG = 111700.0  # upper bound of metres per degree of latitude on WGS84


@pytest.mark.s15(15)
@pytest.mark.parametrize("zone,northern", ROUND_TRIP_ZONES)
def test_utm_round_trip_below_1mm(zone, northern):
    lon0 = geo.utm_central_meridian(zone)
    lats = np.linspace(0.0, 84.0, 85) if northern else np.linspace(-80.0, 0.0, 81)
    lat, dl = np.meshgrid(lats, np.linspace(-3.5, 3.5, 29))
    lon = lon0 + dl
    e, n = geo.lonlat_to_utm(lon, lat, zone, northern)
    lon2, lat2 = geo.utm_to_lonlat(e, n, zone, northern)
    err_n = np.abs(lat2 - lat) * M_PER_DEG
    err_e = np.abs(lon2 - lon) * M_PER_DEG * np.cos(np.radians(lat))
    assert err_n.max() < 1e-3 and err_e.max() < 1e-3  # requirement: below 1 mm
    # observed residuals are a few nm (float64); 2e-7 m also catches a mistyped 4th-order beta term
    assert err_n.max() < 2e-7 and err_e.max() < 2e-7
    # and the other way, over the whole zone on the grid
    north = np.linspace(0.0, 9300000.0, 40) if northern else np.linspace(1100000.0, 10000000.0, 40)
    ee, nn = np.meshgrid(np.linspace(160000.0, 840000.0, 35), north)
    lo, la = geo.utm_to_lonlat(ee, nn, zone, northern)
    e2, n2 = geo.lonlat_to_utm(lo, la, zone, northern)
    assert np.abs(e2 - ee).max() < 1e-3 and np.abs(n2 - nn).max() < 1e-3
    assert np.abs(e2 - ee).max() < 2e-7 and np.abs(n2 - nn).max() < 2e-7
    assert (la >= 0).all() if northern else (la <= 0).all()


def test_central_meridian_northing_equals_meridian_arc():
    """On the central meridian, northing = k0 x meridian arc length; the arc is integrated numerically
    (64-point Gauss-Legendre, spectrally accurate for this smooth integrand) from the radius of
    curvature M = a (1 - e^2) / (1 - e^2 sin^2 phi)^(3/2), independently of the series."""
    a, f = geo.WGS84_A, geo.WGS84_F
    e2 = f * (2.0 - f)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    for lat in (0.5, 10.0, 30.0, 45.0, 60.0, 75.0, 84.0):
        half = math.radians(lat) / 2.0
        phi = half * (nodes + 1.0)
        arc = half * float(np.sum(weights * a * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5))
        e, n = geo.lonlat_to_utm(15.0, lat, 33, True)
        assert abs(e - 500000.0) < 1e-6
        assert abs(n - 0.9996 * arc) < 1e-7, lat  # observed: about 3 nm


@pytest.mark.parametrize("lat,dlon", [(5.0, 3.0), (43.0, -2.5), (66.0, 3.5), (70.0, -3.0), (-35.0, 2.0)])
def test_projection_is_conformal(lat, dlon):
    """Finite-difference check: equal scale north and east and a right angle between the images of
    the meridian and the parallel (the defining property of the transverse Mercator)."""
    a, f = geo.WGS84_A, geo.WGS84_F
    e2 = f * (2.0 - f)
    lon0 = 15.0
    h = 1e-5  # degrees
    s = math.sin(math.radians(lat))
    m_rad = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    n_rad = a / math.sqrt(1 - e2 * s * s)

    def xy(lo, la):
        x, y = geo.tm_forward(lo, la, lon0)
        return np.array([float(x), float(y)])

    d_north = (xy(lon0 + dlon, lat + h) - xy(lon0 + dlon, lat - h)) / (2 * math.radians(h) * m_rad)
    d_east = (xy(lon0 + dlon + h, lat) - xy(lon0 + dlon - h, lat)) / (
        2 * math.radians(h) * n_rad * math.cos(math.radians(lat)))
    k_n, k_e = np.hypot(*d_north), np.hypot(*d_east)
    assert abs(k_n / k_e - 1.0) < 1e-8
    assert abs(float(d_north @ d_east)) / (k_n * k_e) < 1e-8
    # point scale on the central meridian is k0
    d_cm = (xy(lon0 + h, lat) - xy(lon0 - h, lat)) / (2 * math.radians(h) * n_rad * math.cos(math.radians(lat)))
    assert abs(np.hypot(*d_cm) - 0.9996) < 1e-9


def test_vectorised_shapes_and_scalars():
    e, n = geo.lonlat_to_utm(np.full((3, 4), 15.0), np.full((3, 4), 45.0), 33, True)
    assert e.shape == (3, 4) and np.allclose(e, 500000.0)
    lon, lat = geo.utm_to_lonlat(500000.0, 0.0, 33, True)
    assert np.ndim(lon) == 0 and abs(float(lon) - 15.0) < 1e-12 and abs(float(lat)) < 1e-12
    lon, lat = geo.utm_to_lonlat(500000.0, 10000000.0, 33, False)
    assert abs(float(lat)) < 1e-12
    with pytest.raises(ValueError):
        geo.utm_central_meridian(61)


def test_epsg_to_utm():
    assert geo.epsg_to_utm(32633) == (33, True)
    assert geo.epsg_to_utm(32601) == (1, True) and geo.epsg_to_utm(32660) == (60, True)
    assert geo.epsg_to_utm(32728) == (28, False)
    for bad in (4326, 32600, 32661, 32700, 32761, 3857):
        with pytest.raises(ValueError):
            geo.epsg_to_utm(bad)


# ------------------------------------------------------------------ footprints and pixels


def _utm_file(tmp_path, epsg=32633, x0=350000.0, y0=7000000.0, res=1000.0, shape=(200, 300), name="f.tif",
              raster_type=1):
    geo_tags = dict(epsg=epsg, model_type=1, raster_type=raster_type, pixel_scale=(res, res, 0.0),
                    tiepoint=(0, 0, 0, x0, y0, 0))
    return gt.parse_tiff(tw.write_tiff(tmp_path / name, np.zeros(shape, np.float16), geo=geo_tags))


@pytest.mark.s15(15)
def test_footprint_uses_the_four_corners_only(tmp_path):
    """A 300 km x 200 km raster centred on the central meridian of zone 33 N near 63 N. The rule
    (ANALYSIS_RULE_v3.md [A2] Locations) takes the box of the four raster corners only: the top edge
    is a line of constant northing whose midpoint lies higher in latitude than its corners, and that
    midpoint must not move lat_max."""
    info = _utm_file(tmp_path)
    bbox = geo.footprint_lonlat(info)
    w, h = 300 * 1000.0, 200 * 1000.0
    xs = 350000.0 + np.array([0, w, 0, w])
    ys = 7000000.0 - np.array([0, 0, h, h])
    lon, lat = geo.utm_to_lonlat(xs, ys, 33, True)
    assert bbox == pytest.approx((lon.min(), lat.min(), lon.max(), lat.max()), abs=1e-12)
    _, top_mid_lat = geo.utm_to_lonlat(350000.0 + w / 2, 7000000.0, 33, True)
    assert bbox[3] == pytest.approx(max(lat[0], lat[1]), abs=1e-12) and float(top_mid_lat) > bbox[3] + 0.01
    assert geo.footprint_centre(bbox) == pytest.approx(((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))
    assert 61.0 < bbox[1] < bbox[3] < 64.0 and 11.0 < bbox[0] < 15.0 < bbox[2] < 19.0


def test_footprint_four_corner_rule_decides_iou_threshold():
    """Regression for the corner-only rule near 66 N: the pair below shares a location under an
    8-point (corners plus edge midpoints) box but not under the four-corner box the rule defines."""
    def scene(e0):
        return SimpleNamespace(path="x", width=29400, height=24400, epsg=32633,
                               geotransform=(e0, 10.0, 0.0, 7450000.0, 0.0, -10.0))

    a, b = scene(353000.0), scene(353000.0 - 95000.0)
    iou = geo.bbox_iou(geo.footprint_lonlat(a), geo.footprint_lonlat(b))
    assert 0.49 < iou < 0.5
    assert geo.locations_from_footprints({"a": geo.footprint_lonlat(a), "b": geo.footprint_lonlat(b)}) == {
        "a": 1, "b": 2}


def test_footprint_geographic_and_errors(tmp_path):
    p = tw.write_tiff(tmp_path / "g.tif", np.zeros((50, 80), np.float32),
                      geo=dict(geographic=4326, model_type=2, raster_type=1, pixel_scale=(0.01, 0.01, 0.0),
                               tiepoint=(0, 0, 0, 10.0, 45.0, 0)))
    assert geo.footprint_lonlat(gt.parse_tiff(p)) == pytest.approx((10.0, 44.5, 10.8, 45.0), abs=1e-12)
    plain = gt.parse_tiff(tw.write_tiff(tmp_path / "p.tif", np.zeros((5, 5), np.uint8)))
    with pytest.raises(ValueError, match="georeferencing"):
        geo.footprint_lonlat(plain)
    merc = gt.parse_tiff(tw.write_tiff(tmp_path / "m.tif", np.zeros((5, 5), np.uint8),
                                       geo=dict(epsg=3857, model_type=1, pixel_scale=(1, 1, 0),
                                                tiepoint=(0, 0, 0, 0, 0, 0))))
    with pytest.raises(ValueError, match="UTM"):
        geo.footprint_lonlat(merc)
    wrap = SimpleNamespace(width=10, height=10, epsg=4326, geotransform=(-179.0, 35.0, 0.0, 10.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="antimeridian"):
        geo.footprint_lonlat(wrap)


def test_footprint_southern_zone_and_point_raster(tmp_path):
    info = _utm_file(tmp_path, epsg=32732, x0=400000.0, y0=9900000.0, res=500.0, shape=(100, 120))
    lon0, lat0, lon1, lat1 = geo.footprint_lonlat(info)
    assert -1.5 < lat0 < lat1 < 0.0 and 7.0 < lon0 < lon1 < 11.0
    # the same grid declared PixelIsPoint with the tiepoint on the first pixel centre gives the same box
    pt = _utm_file(tmp_path, epsg=32732, x0=400250.0, y0=9899750.0, res=500.0, shape=(100, 120), name="pt.tif",
                   raster_type=2)
    assert geo.footprint_lonlat(pt) == pytest.approx((lon0, lat0, lon1, lat1), abs=1e-12)


def test_pixel_lonlat_round_trip_and_conventions(tmp_path):
    info = _utm_file(tmp_path, x0=450000.0, y0=4800000.0, res=10.0, shape=(64, 64), name="px.tif")
    rows, cols = np.meshgrid(np.arange(0, 30000, 977), np.arange(0, 25000, 1231), indexing="ij")
    lon, lat = geo.pixel_to_lonlat(info, cols + 0.5, rows + 0.5)  # pixel centres
    c, r = geo.lonlat_to_pixel(info, lon, lat)
    assert np.abs(c - (cols + 0.5)).max() < 1e-6 and np.abs(r - (rows + 0.5)).max() < 1e-6
    assert np.array_equal(np.floor(c).astype(int), cols) and np.array_equal(np.floor(r).astype(int), rows)
    # upper-left corner convention sits half a pixel up and left of the centre
    lon_ul, lat_ul = geo.pixel_to_lonlat(info, cols, rows)
    c2, r2 = geo.lonlat_to_pixel(info, lon_ul, lat_ul)
    assert np.abs((c - c2) - 0.5).max() < 1e-6 and np.abs((r - r2) - 0.5).max() < 1e-6


# ------------------------------------------------------------------ IoU and locations


@pytest.mark.s15(15)
def test_bbox_iou_toy_cases():
    assert geo.bbox_iou((0, 0, 2, 2), (0, 0, 2, 2)) == 1.0
    assert geo.bbox_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert geo.bbox_iou((0, 0, 1, 1), (1, 0, 2, 1)) == 0.0  # touching edges
    assert geo.bbox_iou((0, 0, 2, 1), (1, 0, 3, 1)) == pytest.approx(1 / 3)
    assert geo.bbox_iou((0, 0, 4, 4), (1, 1, 3, 3)) == pytest.approx(0.25)
    assert geo.bbox_iou((0, 0, 2, 1), (0, 0, 1, 1)) == 0.5  # exactly the threshold
    a, b = (10.0, 40.0, 13.0, 42.0), (11.0, 40.5, 14.5, 43.0)
    assert geo.bbox_iou(a, b) == geo.bbox_iou(b, a)
    assert geo.bbox_iou((1, 1, 1, 1), (1, 1, 1, 1)) == 0.0  # empty union
    with pytest.raises(ValueError):
        geo.bbox_iou((2, 0, 1, 1), (0, 0, 1, 1))


@pytest.mark.s15(15)
def test_locations_connected_components_and_labels():
    fp = {
        "s5_b": (0.0, 0.0, 10.0, 10.0),
        "s2_c": (2.0, 0.0, 12.0, 10.0),  # IoU with s5_b = 80/120 = 0.667
        "s9_d": (4.5, 0.0, 14.5, 10.0),  # IoU with s2_c = 0.6, with s5_b = 0.38: joins through s2_c
        "s7_lone": (50.0, 50.0, 51.0, 51.0),
        "s1_x": (20.0, 0.0, 22.0, 1.0),
        "s3_y": (20.0, 0.0, 21.0, 1.0),  # IoU with s1_x exactly 0.5: joins (>= 0.5)
        "s8_z": (20.0, 0.0, 20.9, 1.0),  # IoU with s1_x = 0.45, with s3_y = 0.9: joins through s3_y
    }
    labels = geo.locations_from_footprints(fp)
    assert list(labels) == sorted(fp)
    # IDs start at 1, ordered by smallest ID: {s1_x, s3_y, s8_z} -> 1, {s2_c, s5_b, s9_d} -> 2, {s7_lone} -> 3
    assert labels == {"s1_x": 1, "s2_c": 2, "s3_y": 1, "s5_b": 2, "s7_lone": 3, "s8_z": 1, "s9_d": 2}
    # independent of the input order
    items = list(fp.items())
    random.Random(0).shuffle(items)
    assert geo.locations_from_footprints(dict(items)) == labels
    # a stricter threshold splits the chains
    strict = geo.locations_from_footprints(fp, iou=0.7)
    assert len(set(strict.values())) == 6 and strict["s3_y"] == strict["s8_z"]
    assert sorted(set(strict.values())) == [1, 2, 3, 4, 5, 6]
    assert geo.locations_from_footprints({}) == {}


@pytest.mark.s15(15)
def test_locations_use_python_string_order():
    fp = {"B": (0, 0, 1, 1), "a": (5, 5, 6, 6), "A": (9, 9, 10, 10)}
    assert geo.locations_from_footprints(fp) == {"A": 1, "B": 2, "a": 3}


# ------------------------------------------------------------------ distances and regions


def test_great_circle_km():
    r = geo.EARTH_MEAN_RADIUS_KM
    assert geo.great_circle_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(2 * math.pi * r / 360, rel=1e-12)
    assert geo.great_circle_km(0.0, 0.0, 0.0, 90.0) == pytest.approx(math.pi * r / 2, rel=1e-12)
    assert geo.great_circle_km(0.0, 0.0, 180.0, 0.0) == pytest.approx(math.pi * r, rel=1e-12)
    assert geo.great_circle_km(-18.0, 65.0, -18.0, 65.0) == 0.0
    assert geo.great_circle_km(4.0, 3.0, 15.5, 43.0) == pytest.approx(geo.great_circle_km(15.5, 43.0, 4.0, 3.0))
    d = geo.great_circle_km(np.zeros(3), np.zeros(3), np.array([0.0, 90.0, 180.0]), np.zeros(3))
    assert d.shape == (3,) and d[1] == pytest.approx(math.pi * r / 2)


@pytest.mark.s15(15)
def test_nearest_region():
    for name, lat, lon in geo.REGIONS:
        assert geo.nearest_region(lon, lat) == name
    assert geo.nearest_region(14.0, 45.0) == "Adriatic"
    assert geo.nearest_region(3.4, 6.4) == "Gulf of Guinea"
    assert geo.nearest_region(-21.9, 64.1) == "Iceland"
    assert geo.nearest_region(14.0, 68.2) == "Norway"
    assert geo.nearest_region(5.3, 60.4) == "Norway"
    names = geo.nearest_region(np.array([16.0, 2.0, -15.0]), np.array([42.0, 1.0, 66.0]))
    assert list(names) == ["Adriatic", "Gulf of Guinea", "Iceland"]
    d = geo.region_distances_km(15.5, 43.0)
    assert d.shape == (4,) and d[0] == 0.0 and (d[1:] > 1000).all()
