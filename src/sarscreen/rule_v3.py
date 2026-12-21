"""Frozen constants of rule version 3.0 (ANALYSIS_RULE_v3.md, Amendment 2: xView3-SAR primary;
frozen 2026-12-07T12:47:23Z, hashes in ANALYSIS_RULE_v3.sha256).

Every number the xView3 code uses lives here, with the section of ANALYSIS_RULE_v3.md that fixes it:
"s4.3" is section 4, item or step 3; "G0-X 7" is section 12, G0-X item 7; "AMD2 G5" is gap choice G5
of AMENDMENT_2.md section 6, which fixes in words a detail the rule text relies on.

Values that rule version 3.0 keeps from version 2.0 are taken from ``sarscreen.rule`` (the frozen
version 2.0 constants) through ``_same``, which checks at import time that the version 2.0 value
equals the value written in the version 3.0 text, so the two versions cannot drift apart silently
(the check also runs under ``python -O``, unlike ``assert``). Values that changed get a name here;
the version 2.0 name in ``rule`` keeps its version 2.0 meaning (for example ``rule.CFAR_SIGMA_FLOOR``
is 1.0, ``CFAR_SIGMA_FLOOR_DB`` here is 0.1).

A few inputs are facts the rule refers to without writing them out (the file names inside a scene
folder, the reference metric's handling of the shore subset). They are marked "fact:" with their
source in ``xview3_groundwork/``; they are not rule choices.

Nothing in this module may change without an amendment of the rule (new version number, new hash
file, entry in DEVIATIONS.md). ``tests/test_rule_v3.py`` checks every value against the frozen text.
"""

from __future__ import annotations

import math
from fractions import Fraction
from types import MappingProxyType

from scipy import stats as _stats

from . import rule


def _same(name: str, v2_value, v3_text_value):
    """Return the version 2.0 value after checking it equals the value in the version 3.0 text."""
    if type(v2_value) is not type(v3_text_value) or v2_value != v3_text_value:
        raise RuntimeError(f"rule_v3.{name}: version 2.0 value {v2_value!r} differs from the version 3.0 "
                           f"text value {v3_text_value!r}; the rule says it is unchanged")
    return v2_value


# ---------------------------------------------------------------- version and integrity (s0, s15 Integrity)
RULE_VERSION = "3.0"
RULE_FILE = "ANALYSIS_RULE_v3.md"
AMENDMENT_FILE = "AMENDMENT_2.md"
RULE_HASH_FILE = "ANALYSIS_RULE_v3.sha256"
FREEZE_UTC = "2026-12-07T12:47:23Z"  # frozen_at_utc line of ANALYSIS_RULE_v3.sha256 (DEVIATIONS.md entry 11)
SCENE_MANIFEST = "xview3_manifest/manifest.json"  # s1 Scene IDs; the only manifest the draw and downloader read
RULE_HASHED_FILES = ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md", "AMENDMENT_2.md",
                     "ANALYSIS_RULE_v3.md", SCENE_MANIFEST)  # s15 Integrity, in the order of the hash file
LIST_PARSER = "scripts/x_lists.py"  # s15 Integrity: the one xView3 script exempt from the freeze gate
V2_RULE_VERSION = _same("V2_RULE_VERSION", rule.RULE_VERSION, "2.0")  # s0.6, s17.1: v2.0 stays the LS-SSDD rule

# ---------------------------------------------------------------- s1 dataset, splits, draw, acquisition
SPLITS = ("validation", "public")  # s1 Dataset: validation and public splits only
UNUSED_SPLITS = ("train", "holdout", "tiny")  # s1 Dataset: not used
D_SPLIT = "validation"  # s1: D = 20 validation scenes
T_SPLIT = "public"  # s1: T = 30 public scenes
LIST_FILES = MappingProxyType({"validation": "validation.txt", "public": "public.txt"})  # s1 Scene IDs
LABEL_FILES = MappingProxyType({"validation": "validation.csv", "public": "public.csv"})  # s2.1
SCENE_ARCHIVE_SUFFIX = ".tar.gz"  # s1 Scene IDs: the suffix removed from the scene file name
LIST_COUNTS = MappingProxyType({"validation": 50, "public": 150})  # G0-X 1
DRAW_SEED = 0  # s1 Seeded draw: numpy.random.default_rng(0), a fresh generator per split
D_SIZE = 20  # s1: the first 20 IDs of the validation order that pass G0-X
T_SIZE = 30  # s1: the first 30 IDs of the public order that pass G0-X; T never grows beyond 30
T_MIN = 20  # s1, C-X2: T is never cut below 20
TIMING_SIZE = 10  # s1: timing subset = the first 10 scenes of T in T order
D1_SIZE = 10  # s1: D1 = the first 10 scenes of D in D order; D2 = the other 10
G0X_PASS_ITEMS = (2, 3, 4, 5)  # s1: a scene passes G0-X if it passes items 2 to 5 of section 12
CONSECUTIVE_NOT_RECEIVED_STOP = 3  # s1: three consecutive scenes not received: stop and ask the author
SHA1_STREAMS_MAX = 2  # s1 Acquisition: a wrong SHA-1 is streamed once more; a second mismatch fails G0-X 2
TRANSFER_FAILURES_TO_REPLACE = 3  # s1 Acquisition: at least three transfer failures ...
TRANSFER_SPAN_HOURS = 24  # ... the latest at least 24 hours after the scene's first attempt
MIN_FREE_GIB = 60  # s1 Acquisition: at least 60 GiB free at all times (df, GiB)
CX2_SCENE_GIB = 3  # C-X2: one extracted scene, upper value
CX2_WORKING_RESERVE_GIB = 15  # C-X2: working reserve for crops, caches, weights and logs
CX2_MIN_FREE_AFTER_SCENE_GIB = 75  # C-X2: free space minus 3 GiB must be at least 75 GiB before each scene
# s1 Locations (metadata only)
LOCATION_IOU = 0.5  # footprint intersection over union >= 0.5 (areas in degrees squared)
MAX_LOCATIONS = 50  # connected components over the accepted scenes of D and T (at most 50)
LOCATION_ID_START = 1  # location IDs 1, 2, ... by the smallest scene ID (Python str order)
# s1 Regions (descriptive): (name, latitude in degrees north, longitude in degrees east), in rule order
REGION_CENTRES = (("Adriatic", 43.0, 15.5), ("Gulf of Guinea", 3.0, 4.0), ("Iceland", 65.0, -18.0),
                  ("Norway", 66.0, 13.0))
# s1 coordinates and grid
PIXEL_SIZE_M = 10.0  # s1 Dataset (10 m pixels); G0-X 5; s8.12 (pixel distance times 10 m)
PIXEL_CENTRE_OFFSET = 0.5  # s1: the centre of pixel (y, x) is (x + 0.5, y + 0.5)
CELL_PX = _same("CELL_PX", rule.UNIT_PX, 800)  # s1 Cell: 800 px cores; scenes padded to multiples of 800
BLOCK_PX = _same("BLOCK_PX", rule.BLOCK_PX, 16)  # s1 Block: 16 x 16 px
BLOCKS_PER_CELL_SIDE = CELL_PX // BLOCK_PX  # s1 Block: each core is 50 x 50 blocks
BLOCKS_PER_CELL = BLOCKS_PER_CELL_SIDE**2  # 2,500 (s3 land fractions are counts / 2,500)
RESAMPLING_BLOCK_CELLS = _same("RESAMPLING_BLOCK_CELLS", rule.RESAMPLING_BLOCK_UNITS, 5)  # s1: 5 x 5 cells
ALPHAS = _same("ALPHAS", rule.ALPHAS, (0.02, 0.05, 0.10))  # s1: miss budgets
PRIMARY_ALPHA = _same("PRIMARY_ALPHA", rule.PRIMARY_ALPHA, 0.05)  # s1: primary alpha

# ---------------------------------------------------------------- s2 labels, ships, loss
LABEL_COLUMNS = ("scene_id", "detect_scene_row", "detect_scene_column", "detect_lat", "detect_lon",
                 "confidence", "is_vessel", "source", "distance_from_shore_km", "top", "left", "bottom",
                 "right")  # s2.1, s8.12, G0-X 10, 11, 13 (column names: A_facts_licence.md section 4.1)
BOX_COLUMNS = ("top", "left", "bottom", "right")  # G0-X 11: a row carries a box if all four are present
CONFIDENCES = ("HIGH", "MEDIUM", "LOW")  # G0-X 10: allowed values of confidence
GT_CONFIDENCES = ("HIGH", "MEDIUM")  # s2.1: ships and objects are HIGH or MEDIUM rows
LOW_CONFIDENCE = "LOW"  # s2.1: LOW rows enter only the matching of s8.3 and secondary loss (ii)
MANUAL_SOURCE = "manual"  # s2.7 (iii), G0-X 10: source after lower-casing and stripping spaces
SHIP_SETS = ("ship", "object", "ship_low", "manual")  # s2.7: primary ships, then secondary losses (i), (ii), (iii)
LOSS_BOUND = _same("LOSS_BOUND", rule.LOSS_BOUND, 1.0)  # s2.5: B = 1
DISTANCE_PLACEHOLDER_KM = 9999.99  # G0-X 11, s8.12: distance_from_shore_km placeholder

# ---------------------------------------------------------------- s3 validity, clip, mapping, masks, groups
NODATA_VALUE = -32768.0  # s3 Inputs: a pixel is valid iff VV and VH are finite and differ from -32768
DB_CLIP_FLOOR = -50.0  # s3 Inputs: valid values below -50 dB are set to -50 dB before any use
GREY_DB_FLOOR = -50.0  # s3 V1.1: A = 255 (a + 50) / 60 (-50 dB is the clip floor ...)
GREY_DB_CEIL = 10.0  # ... and +10 dB lies above sea and most land backscatter
GREY_DB_SPAN = GREY_DB_CEIL - GREY_DB_FLOOR  # 60 dB
GREY_MAX = 255.0  # s3 V1.1: clipped to [0, 255], kept as float (not rounded)
GREY_EMPTY_BLOCK = 0.0  # s3 V1.1: A = 0 for a block without a valid pixel (AMD2 G3)
NODATA_BLOCK_MIN_VALID = 128  # s3 N: blocks with fewer than 128 valid pixels (50% of 256) are no-data
NODATA_BLOCK_SHARE = 0.5  # s3 N: the same threshold as a share (tests with scaled blocks use share * block^2)
VARIANT_ORDER = ("V1", "V2", "V3")  # s3: tie-break by the lower variant number
LANDMASK_VARIANTS = _same("LANDMASK_VARIANTS", rule.LANDMASK_VARIANTS, {
    # name: (source of a, eta guard or None, minimum component size in blocks); s3 V1, V2, V3
    "V1": ("mean", 0.80, 64),  # a = (VV + VH) / 2 over valid pixels, eta >= 0.80, components >= 64
    "V2": ("vh", 0.70, 64),  # a = VH over valid pixels, eta >= 0.70
    "V3": ("mean", None, 256),  # no eta guard, components >= 256
})
LANDMASK_MEDIAN_SIZE = _same("LANDMASK_MEDIAN_SIZE", rule.LANDMASK_MEDIAN_SIZE, 7)  # s3 V1.2 (mode nearest)
LANDMASK_MEDIAN_MODE = "nearest"  # s3 V1.2
LANDMASK_MEDIAN_HALO = _same("LANDMASK_MEDIAN_HALO", rule.LANDMASK_MEDIAN_HALO, 3)  # s3 Implementation
LANDMASK_MEDIAN_WORKERS = _same("LANDMASK_MEDIAN_WORKERS", rule.LANDMASK_MEDIAN_WORKERS, 4)  # s8.9
OTSU_BINS = _same("OTSU_BINS", rule.LANDMASK_OTSU_BINS, 256)  # s3 V1.3: 256 bins on [0, 255]
OTSU_RANGE = (0.0, 255.0)  # s3 V1.3
LANDMASK_OPEN_SIZE = _same("LANDMASK_OPEN_SIZE", rule.LANDMASK_OPEN_SIZE, 3)  # s3 V1.5: 3 x 3 opening
COMPONENT_CONNECTIVITY = 8  # s3 V1.5: 8-connected components; no hole filling
EXCLUSION_DILATE_SIZE = _same("EXCLUSION_DILATE_SIZE", rule.EXCLUSION_DILATE_SIZE, 3)  # s3 E
AK_VISIBLE_FRACTION = _same("AK_VISIBLE_FRACTION", rule.AK_VISIBLE_FRACTION, 0.5)  # s3: AK iff n_vis < n_sea / 2
SHIP_ON_LAND_ERODE_SIZE = _same("SHIP_ON_LAND_ERODE_SIZE", rule.SHIP_ON_LAND_ERODE_SIZE, 5)  # C2-X (i)
SHIP_ON_LAND_MAX_SHARE = _same("SHIP_ON_LAND_MAX_SHARE", rule.SHIP_ON_LAND_MAX_SHARE, 0.01)  # C2-X (i): <= 1%
KAPPA_TIE = _same("KAPPA_TIE", rule.KAPPA_TIE, 0.01)  # C2-X: kappas within 0.01 are ties
KAPPA_UNDEFINED = 0.0  # C2-X (ii), C7: an undefined kappa counts as 0 (AMD2 G4)
C2X_LAND_INDICATOR_FRACTION = 0.01  # C2-X (ii): "f_land,u >= 0.01" (the variant's mask)
RULE_A_LAND_FRACTION = _same("RULE_A_LAND_FRACTION", rule.COASTAL_LAND_FRACTION, 0.01)  # s3 rule A
OFFICIAL_LAND_MIN_ELEVATION_M = 0.0  # s3 Official land: finite, not -32768 and >= 0 m
BLOCK_CENTRE_PX = BLOCK_PX // 2  # s3 Official land: block centre (16j + 8, 16i + 8) on the VV raster
BLOCK_M = BLOCK_PX * PIXEL_SIZE_M  # s3 rule B: distances in block units times 160 m
COASTAL_BAND_M = 2000.0  # s3 rule B: coastal iff the minimum core distance is <= 2,000 m
GROUP_OPEN = 0  # group codes (the version 2.0 calibrate.OPEN and calibrate.COASTAL)
GROUP_COASTAL = 1
CX3_CONTOUR_BAND_M = 2000.0  # C-X3 fallback: coastal iff the core lies within 2,000 m of a contour vertex
CX3_MISALIGNED_MEDIAN_M = 1000.0  # C-X3: misaligned if the median vertex distance to a boundary block > 1,000 m
BATHY_EXTENT_TOLERANCE_PX = 1.0  # G0-X 7, C-X3: covers the VV extent to within one bathymetry pixel

# ---------------------------------------------------------------- s4 screens
CFAR_PRE_BOX = _same("CFAR_PRE_BOX", rule.CFAR_PRE_BOX, 3)  # s4.1: 3 x 3 box sums
CFAR_BORDER = "BORDER_REFLECT_101"  # s4.1 and s4.3 (cv2.BORDER_REFLECT_101, as cfar.BORDER)
CFAR_POOL = _same("CFAR_POOL", rule.CFAR_POOL, 2)  # s4.2: 2 x 2 pooled grid
CFAR_OUTER = _same("CFAR_OUTER", rule.CFAR_P2_OUTER, 31)  # s4.3: outer square, pooled pixels (62 px)
CFAR_GUARD = _same("CFAR_GUARD", rule.CFAR_P2_GUARD, 17)  # s4.3: guard square, pooled pixels (34 px)
CFAR_N_RING = _same("CFAR_N_RING", rule.CFAR_P2_N_RING, 672)  # s4.3: 961 - 289 ring cells
CFAR_MIN_VALID_RING = 336  # s4.4: z only where n_q >= 336 (at least half of the ring valid), else -inf
CFAR_SIGMA_FLOOR_DB = 0.1  # s4.4: sigma floor 0.1 dB (rule.CFAR_SIGMA_FLOOR = 1.0 is the version 2.0 value)
CFAR_POOLED_PER_BLOCK = BLOCK_PX // CFAR_POOL  # s4: each 16 px block is 8 x 8 pooled pixels
CFAR_HALO = _same("CFAR_HALO", rule.CFAR_HALO, 32)  # s4: 32-row halo above and below each strip
CFAR_STRIP_ROWS = _same("CFAR_STRIP_ROWS", rule.CFAR_STRIP_ROWS, 1600)  # s4, s8.9: 1,600-row strips
CFAR_STRIP_MULTIPLE = _same("CFAR_STRIP_MULTIPLE", rule.CFAR_STRIP_MULTIPLE, 16)  # s4: heights multiple of 16
CFAR_WORKERS = _same("CFAR_WORKERS", rule.CFAR_WORKERS, 10)  # s4, s8.9: 10 strip threads
CFAR_STRIP_TEST_CROP = _same("CFAR_STRIP_TEST_CROP", rule.CFAR_STRIP_TEST_CROP, 4000)  # s4: 4,000 x 4,000 crop
CFAR_STRIP_TEST_TOL = _same("CFAR_STRIP_TEST_TOL", rule.CFAR_STRIP_TEST_TOL, 1e-4)  # s4: to within 1e-4
# s4 statistics: primary z = max(z_VV, z_VH); ablations z_VV only, z_VH only, dB-domain J (dual-pol max)
CFAR_STATISTICS = ("max", "vv", "vh", "db")
CFAR_SCREEN_OF_STATISTIC = MappingProxyType({"max": "CFAR", "vv": "CFAR_VV", "vh": "CFAR_VH", "db": "CFAR_DB"})
NOMINAL_PFAS = _same("NOMINAL_PFAS", rule.NOMINAL_PFAS, (1e-4, 1e-6, 1e-8))  # s4 Nominal-Pfa variant
NOMINAL_PFA_TABLE = _same("NOMINAL_PFA_TABLE", rule.NOMINAL_PFA_TABLE, 1e-6)  # s4: the Table I row 7
NOMINAL_THRESHOLDS_TEXT = (3.719, 4.753, 5.612)  # s4: t_nom as printed in the rule (3 decimals)


def nominal_threshold(pfa: float) -> float:
    """s4 row 7: t_nom = Phi^{-1}(1 - Pfa) = scipy.stats.norm.isf(Pfa), unrounded (the rule prints 3 decimals)."""
    return float(_stats.norm.isf(pfa))


# s4 S-CLS
CLS_SIZES = _same("CLS_SIZES", rule.CLS_SIZES, (800, 400))  # primary native 800 px, secondary 400 px
CLS_CHECKPOINT = "googlenet-1378be20.pth"  # s4 S-CLS (contingent C11)
CLS_FALLBACK_CHECKPOINT = "resnet50-0676ba61.pth"  # C11
CLS_LR = 1e-4  # s4 S-CLS: AdamW, learning rate 1e-4
CLS_WEIGHT_DECAY = 1e-4  # weight decay 1e-4
CLS_BATCH = MappingProxyType({800: 16, 400: 32})  # batch 16 (800 px) or 32 (400 px)
CLS_EPOCHS = 15  # 15 epochs, selection by the best validation ROC AUC
CLS_VAL_SHARE = 0.10  # validation 10% stratified by scene and label, seed 0
# s4 S-DET
DET_FACTORS = _same("DET_FACTORS", rule.DET_FACTORS, (2, 4))  # downsampling f in {2 (family), 4 (secondary)}
DET_SCORE_EPS = _same("DET_SCORE_EPS", rule.DET_SCORE_EPS, 1e-6)  # s4 S-DET: logit(clip(., 1e-6, 1 - 1e-6))
DET_DOWNSAMPLE_INTERPOLATION = "INTER_AREA"  # s4 S-DET (cv2.INTER_AREA)
# screen keys used by the xView3 code -> threshold grid of s5.1 (rule.threshold_grid prefixes)
SCREEN_GRID = MappingProxyType({
    "CFAR": "CFAR", "CFAR_VV": "CFAR", "CFAR_VH": "CFAR", "CFAR_DB": "CFAR",
    "SEA": "SEA", "SEA_O": "SEA",  # s5.1: the same grid for S-SEA-O
    "CLS800": "CLS", "CLS400": "CLS", "CLS800_HALF": "CLS", "DET2": "DET", "DET4": "DET",
    "ORACLE": "ORACLE",
})

# ---------------------------------------------------------------- s5 calibration
threshold_grid = rule.threshold_grid  # s5.1: grids unchanged (CFAR [-10, 250] step 0.01; SEA [0, 1] step 0.001; ...)
LTT_DELTA = _same("LTT_DELTA", rule.LTT_DELTA, 0.10)  # s5.4: delta = 0.10
POOLED_SPLITS = _same("POOLED_SPLITS", rule.POOLED_SPLITS, 200)  # s6 (c): R = 200 splits, seeds 0..199
POOLED_SEEDS = tuple(range(POOLED_SPLITS))  # s6 (c), s15 Seeds


def location_crc_min_n(alpha: float) -> int:
    """s5.5: CRC at level alpha needs n >= ceil(1/alpha) - 1 calibration locations (exact arithmetic:
    alpha is read as the decimal it is written as, so 0.10 gives ceil(10) - 1 = 9)."""
    a = Fraction(str(alpha))
    if not 0 < a < 1:
        raise ValueError(f"alpha {alpha!r} outside (0, 1)")
    return math.ceil(1 / a) - 1


LOCATION_CRC_MIN_N = MappingProxyType({a: location_crc_min_n(a) for a in ALPHAS})  # s5.5: 49, 19 and 9

# ---------------------------------------------------------------- s6 designs
DESIGNS = ("a", "b", "b'", "c", "d-b", "d-a")  # s6 table (design d in its two forms, AMD2 G16)

# ---------------------------------------------------------------- s7 detector and pipeline
DETECTOR_ARCH = "YOLO11s"  # s7.1: the only detector
ULTRALYTICS_VERSION = "8.4.66"  # s7.1, s15 Software
NET_DB_FLOOR = -50.0  # s7.1: g(x) = 255 (x + 50) / 60, clipped to [0, 255], numpy.rint, uint8
NET_DB_SPAN = 60.0
NET_MAX = 255
NET_INVALID = 0  # s7.1: invalid pixels and pixels outside the raster are 0
NET_CHANNELS = ("g_VV", "g_VH", "g_mean")  # s7.1: g(VV), g(VH), g((VV + VH) / 2); under C1 all g(VV)
DET_IMGSZ = 800  # s7.1: imgsz 800 for training on the 800 x 800 cores
BOX_PX = 20  # s7.1: 20 x 20 px squares centred on the pixel centre of every object
BOX_MIN_INSIDE_SHARE = 0.5  # s7.1: kept if >= 50% of the area is inside the crop ...
BOX_MIN_SIDE_PX = 2  # ... and both sides are >= 2 px
CROP_CAP = 1500  # s7.1: object-bearing cores capped at 1,500 (uniform sampling without replacement, seed 0)
CROP_SEED = 0  # s7.1: cap, empty-core draw and validation split all use seed 0
CROP_VAL_SHARE = 0.10  # s7.1: validation 10% stratified by scene
EPOCH_BUDGET_S = 43_200  # s7.1: E = max(1, min(100, floor(43,200 s / t_epoch)))
EPOCHS_MIN = 1
EPOCHS_MAX = 100
PATIENCE_MIN = 1  # s7.1: patience max(1, min(30, floor(E / 3)))
PATIENCE_MAX = 30
PATIENCE_DIVISOR = 3
DRY_RUN_EPOCHS = 2  # s7.1: t_epoch = wall time of the second epoch of exactly one 2-epoch dry run
DRY_RUN_TIMED_EPOCH = 2
DET_TIMEOUT_H = 14  # s7.1: 14 h timeout under the MPS lock
DET_TRAIN_BATCH = 16  # s7.1: batch 16, seed 0, deterministic=True, plots=False
DET_TRAIN_SEED = 0
DET_AUGMENT = MappingProxyType({"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.2, "flipud": 0.5, "fliplr": 0.5})  # s7.1


def epochs_for(t_epoch_s: float) -> int:
    """s7.1: E = max(1, min(100, floor(43,200 / t_epoch))), t_epoch in seconds (> 0)."""
    if not t_epoch_s > 0:
        raise ValueError("t_epoch must be positive")
    return max(EPOCHS_MIN, min(EPOCHS_MAX, math.floor(EPOCH_BUDGET_S / float(t_epoch_s))))


def patience_for(epochs: int) -> int:
    """s7.1: patience = max(1, min(30, floor(E / 3)))."""
    return max(PATIENCE_MIN, min(PATIENCE_MAX, int(epochs) // PATIENCE_DIVISOR))


WINDOW_MARGIN = _same("WINDOW_MARGIN", rule.WINDOW_MARGIN, 48)  # s7.2, C3: m = 48 px
WINDOW_PX = CELL_PX + 2 * WINDOW_MARGIN  # s7.2: 896 x 896 windows
ROW1_MARGIN = 0  # s7.6: row 1 windows are the 800 px cores (m = 0)
DET_CONF = _same("DET_CONF", rule.DET_CONF, 0.001)  # s7.3
DET_NMS_IOU = _same("DET_NMS_IOU", rule.DET_NMS_IOU, 0.7)  # s7.3
DET_MAX_DET = _same("DET_MAX_DET", rule.DET_MAX_DET, 300)  # s7.3
DET_BATCH = _same("DET_BATCH", rule.DET_BATCH, 16)  # s7.3
TABLE_ROWS = ("1", "2", "3", "4", "4o", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")  # s7.8
UNTIMED_ROWS = ("4o",)  # s4 S-SEA-O, s8.9: row 4o is not timed
POST_FILTER_ROWS = ("3", "4", "4o", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")  # s7.5: rows 3-10 and 4o
GROUPWISE_ROWS = ("4", "5", "5b", "6", "6b", "9", "9b")  # s8.8: rows whose thresholds differ by group

# ---------------------------------------------------------------- s8 metrics and timing
MATCH_RADIUS_PX = 20.0  # s8.3: distance <= 20 px (200 m) from the detection's box centre
R_STAR = _same("R_STAR", rule.R_STAR, 0.70)  # s8.6
R_STAR_FALLBACKS = _same("R_STAR_FALLBACKS", rule.R_STAR_FALLBACKS, (0.65, 0.60, 0.55, 0.50, 0.45, 0.40))  # C4
R_SECONDARY = _same("R_SECONDARY", rule.R_SECONDARY, 0.60)  # s8.6
R_STAR_NEVER_SETS = ("7", "4o", "9v")  # C4: rows 7, 4o and 9v never set r* (rule.R_STAR_NEVER_SETS lacks 4o)
TIMING_REPEATS = _same("TIMING_REPEATS", rule.TIMING_REPEATS, 5)  # s8.9
TIMING_WARMUP = _same("TIMING_WARMUP", rule.TIMING_WARMUP, 1)  # s8.9
TIMING_THREADS = _same("TIMING_THREADS", rule.TIMING_THREADS, 10)  # s8.9: cv2 and torch threads
TIMING_MAX_LOADAVG = _same("TIMING_MAX_LOADAVG", rule.TIMING_MAX_LOADAVG, 2.0)  # s8.9
TIMING_ORDER_SEED = _same("TIMING_ORDER_SEED", rule.TIMING_ORDER_SEED, 7)  # s8.9
TIMING_MACHINE = "Apple M4 Pro, 14 CPU cores (10 performance, 4 efficiency), 48 GiB"  # s8.9
TIMING_OS = "macOS 27.2.1 (build 26B131)"  # s8.9
DECODE_THREADS = 2  # s8.8: VV and VH decoded in two concurrent threads
# s8.12 official metrics (secondary), metric.py convention
F1_ROWS = ("2", "3", "9")  # rows 2, 3 and 9 (design b'), pooled over T
F1_CONF_GRID = tuple(round(0.01 * k, 2) for k in range(1, 100))  # c_F1 in {0.01, ..., 0.99}, ties: smallest
METRIC_PIX_TO_M = PIXEL_SIZE_M  # pixel distance times 10 m
METRIC_DISTANCE_TOLERANCE_M = 200.0  # 200 m tolerance, distances above it made prohibitive
METRIC_SHORE_TOLERANCE_KM = 2.0  # shore tolerance 2 km with the shoreline contour files
F1S_GT_MAX_SHORE_KM = 2.0  # F1_S ground truth: distance_from_shore_km <= 2
SUBMIT_OFFSET_PX = 0.5  # a detection with box centre (x, y) is submitted as row y - 0.5, column x - 0.5
# fact: A_facts_licence.md section 5 and B_literature.md record that metric.py keeps for F1_S the predictions
# within 2.2 km of a shoreline contour vertex (the ground-truth side uses the 2 km above). The rule text says
# only "shore tolerance 2 km". Confirmed by the reference metric.py (xview3-reference commit 7aa5537, cited in
# xdetect) line 449: shore_tolerance + distance_tolerance / 1000 = 2 + 200 / 1000 = 2.2 km (INTERFACES.md open
# point 1, resolved).
METRIC_PRED_SHORE_KM = 2.2

# ---------------------------------------------------------------- s9, s10, s12 endpoints, family, gates
E1_POOLED_MAX = _same("E1_POOLED_MAX", rule.E1_POOLED_MAX, 0.06)  # s9 E1: SMR_g <= 0.06
E1_P95_MAX = _same("E1_P95_MAX", rule.E1_P95_MAX, 0.08)  # s9 E1: bootstrap p95 <= 0.08; fails if SMR_g > 0.08
E2_SPEEDUP_SUM = _same("E2_SPEEDUP_SUM", rule.E2_SPEEDUP_SUM, 2.0)  # s9 E2 primary level
E2_SPEEDUP_SCENE = _same("E2_SPEEDUP_SCENE", rule.E2_SPEEDUP_SCENE, 1.5)
E2_SECONDARY_SUM = _same("E2_SECONDARY_SUM", rule.E2_SECONDARY_SUM, 1.5)  # s9 E2 secondary level
E2_SECONDARY_SCENE = _same("E2_SECONDARY_SCENE", rule.E2_SECONDARY_SCENE, 1.0)
BOOTSTRAP_B = _same("BOOTSTRAP_B", rule.BOOTSTRAP_B, 10_000)  # s10: B = 10,000 (both bootstraps)
BOOTSTRAP_SEED = _same("BOOTSTRAP_SEED", rule.BOOTSTRAP_SEED, 20261129)  # s10: seed 20261129
FAMILY_ALPHA = _same("FAMILY_ALPHA", rule.FAMILY_ALPHA, 0.05)  # s10: familywise error rate 0.05
HOLM_FAMILY = ("H1", "H2", "H3", "H4", "H5")  # s10: Holm step-down over m = 5
H1_NULL_SMR = 0.05  # s10 H1: H0 is SMR_coastal <= 0.05
CI_LEVEL = 0.95  # s10: 95% percentile CIs
G1_SMR = _same("G1_SMR", rule.G1_SMR, 0.02)  # s12 G1: in-sample SMR <= 0.02 per group
G1_MAX_KEPT = _same("G1_MAX_KEPT", rule.G1_MAX_KEPT, 0.60)  # s12 G1: keeps <= 60% of all units of D
G2_MIN_AP_PT = _same("G2_MIN_AP_PT", rule.G2_MIN_AP50, 0.60)  # s12 G2: number unchanged, now on AP_pt
K1_ROWS = _same("K1_ROWS", rule.K1_ROWS, ("4", "5", "5b", "6", "6b", "8", "9", "9b"))  # s12 K1
K1_MIN_FASTER_SHARE = 0.8  # s12 K1: faster than row 2 on >= 80% of the timing scenes ...
K1_MIN_FASTER_SCENES = 8  # ... (at least 8 of 10)
K3_KAPPA_MARGIN = 0.10  # s12 K3: kappa(CFAR) > kappa(CLS) by more than 0.10 in both groups
H2_EQUIVALENCE_MARGIN = 0.05  # s13.3: "matches" only if the 95% CI of the H2 Delta lies inside [-0.05, +0.05]
# s12 G0-X items
G0X_PIXEL_SIZE_REL_TOL = 0.01  # G0-X 5: pixel size within 1% of 10 m in both axes
UTM_EPSG_RANGES = ((32601, 32660), (32701, 32760))  # G0-X 5: WGS 84 / UTM north and south (inclusive)
READER_SCOPE_COMPRESSIONS = (1, 8, 32946)  # G0-X 6: compression none or deflate (both deflate codes)
READER_SCOPE_PREDICTORS = (1, 2, 3)  # G0-X 6
READER_SCOPE_FLOAT_BITS = (16, 32)  # G0-X 6: IEEE float samples of 16 or 32 bits
CX1_PACKAGES = ("tifffile", "imagecodecs")  # C-X1: the only installs the author may approve
G0X_COORD_RESIDUAL_PX = 3.0  # G0-X 13: residual <= 3 px under each convention
G0X_COORD_MIN_SHARE = 0.95  # G0-X 13: stop if the larger of the two shares is below 95%
G0X_CELL_BORDER_PX = 5  # G0-X 14: ships within 5 px of a cell border
LABEL_FILE_SHA1 = MappingProxyType({  # G0-X 9
    "validation": "ad89b7763b2cc4c72ab90f5c253b1d6ed83b5cd1",
    "public": "8ed2431d0af36bfcc1de51bca4b50af59d1ae16f",
})
SHORELINE_ARCHIVE_SHA1 = MappingProxyType({  # G0-X 9
    "validation": "0256d98a42583ffa3785bc6c997d3910b2ea46a0",
    "public": "67e6389d71a0c0148c05ae836b738f2bfb465986",
})
FILE_SHA1_DOWNLOADS_MAX = 2  # G0-X 9: a wrong SHA-1 is downloaded once more; a second mismatch: stop
G0X_LOG = MappingProxyType({"D": "logs/x_day1_checks.json", "T": "logs/x_phase2_checks.json"})  # s12, s3 C2-X
# fact: file names inside a scene folder <scene_id>/ (A_facts_licence.md section 3.3; s1 Dataset, s3, G0-X 3, 7)
SCENE_FILES = MappingProxyType({"vv": "VV_dB.tif", "vh": "VH_dB.tif", "bathymetry": "bathymetry.tif",
                                "owi_mask": "owiMask.tif"})
# fact: per-scene shoreline contour file inside an extracted shoreline archive (A_facts_licence.md section 3.4)
SHORELINE_FILE_PATTERN = "{scene_id}_shoreline.npy"

# ---------------------------------------------------------------- s11 exploratory
CELL_SIZE_ABLATION_PX = (400, 160)  # s11 exploratory 2: cells of 400 and 160 px (25 x 25 and 10 x 10 blocks)
GREEDY_LATTICE_PX = 160  # s11 exploratory 2: greedy cover on a 160 px lattice from the grid origin

# ---------------------------------------------------------------- s15 seeds and software
SEED_DRAW = DRAW_SEED  # s15 Seeds: 0 for the draws, data splits, crop sampling and capping, training
SEED_SPLITS = _same("SEED_SPLITS", rule.SEED_SPLITS, 0)
SEED_CROPS = CROP_SEED
SEED_TRAIN = DET_TRAIN_SEED
SEED_TIMING = _same("SEED_TIMING", rule.SEED_TIMING, 7)  # s15 Seeds: 7 (timing order)
SEED_BOOTSTRAP = BOOTSTRAP_SEED  # s15 Seeds: 20261129 (bootstraps)
SOFTWARE = MappingProxyType({  # s15 Software (the project's Python 3.12 venv, unchanged since version 2.0)
    "numpy": "2.4.6", "scipy": "1.17.1", "opencv": "4.13.0", "torch": "2.12.0", "torchvision": "0.27.0",
    "ultralytics": "8.4.66", "scikit-learn": "1.8.0", "pandas": "2.3.3",
})
SECTION15_TESTS = tuple(range(1, 21))  # s15: tests (1) to (20) must all pass before real data (DEVIATIONS 11)

# ---------------------------------------------------------------- consistency checks on derived values
for _name, _value, _text in (
    ("BLOCKS_PER_CELL", BLOCKS_PER_CELL, 2500),
    ("NODATA_BLOCK_MIN_VALID", NODATA_BLOCK_MIN_VALID, int(NODATA_BLOCK_SHARE * BLOCK_PX * BLOCK_PX)),
    ("CFAR_N_RING", CFAR_N_RING, CFAR_OUTER**2 - CFAR_GUARD**2),
    ("CFAR_MIN_VALID_RING", CFAR_MIN_VALID_RING, CFAR_N_RING // 2),
    ("CFAR_HALO", CFAR_HALO, CFAR_POOL * (CFAR_OUTER // 2 + 1)),
    ("CFAR_POOLED_PER_BLOCK", CFAR_POOLED_PER_BLOCK, 8),
    ("BLOCK_M", BLOCK_M, 160.0),
    ("WINDOW_PX", WINDOW_PX, 896),
    ("CX2_MIN_FREE_AFTER_SCENE_GIB", CX2_MIN_FREE_AFTER_SCENE_GIB, MIN_FREE_GIB + CX2_WORKING_RESERVE_GIB),
    ("MAX_LOCATIONS", MAX_LOCATIONS, D_SIZE + T_SIZE),
    ("K1_MIN_FASTER_SCENES", K1_MIN_FASTER_SCENES, math.ceil(K1_MIN_FASTER_SHARE * TIMING_SIZE)),
    ("LOCATION_CRC_MIN_N", dict(LOCATION_CRC_MIN_N), {0.02: 49, 0.05: 19, 0.10: 9}),
    ("NOMINAL_THRESHOLDS_TEXT", NOMINAL_THRESHOLDS_TEXT, tuple(round(nominal_threshold(p), 3) for p in NOMINAL_PFAS)),
    ("H1_NULL_SMR", H1_NULL_SMR, PRIMARY_ALPHA),
):
    if _value != _text:
        raise RuntimeError(f"rule_v3.{_name} = {_value!r} disagrees with the rule ({_text!r})")
del _name, _value, _text
