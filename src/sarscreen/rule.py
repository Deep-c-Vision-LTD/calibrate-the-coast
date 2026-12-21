"""Frozen constants from ANALYSIS_RULE_v2.md (rule version 2.0, Amendment 1,
frozen 2026-11-29T12:28:32Z; version 1.0 frozen 2026-11-29T10:33:50Z).

Nothing in this module may change without an amendment of the rule (new
version, new hash file, entry in DEVIATIONS.md). Section numbers refer to
ANALYSIS_RULE_v2.md; constants changed or added by Amendment 1 are marked
[A1]. The version 1.0 S-CFAR constants are kept (prefix CFAR_V1_) because
the descriptive version 1.0 form of gate G1 (section 12) still needs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- version and integrity (section 15)
RULE_VERSION = "2.0"  # [A1]
RULE_FILE = "ANALYSIS_RULE_v2.md"  # [A1]
RULE_HASH_FILE = "ANALYSIS_RULE_v2.sha256"  # [A1] verified by scripts/_common.verify_rule_hashes
RULE_HASHED_FILES = ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md")  # [A1]

# ---------------------------------------------------------------- section 1
SCENES = tuple(range(1, 16))
TRAIN_SCENES = tuple(range(1, 11))
TEST_SCENES = tuple(range(11, 16))
SCENE_H = 16_000  # rows
SCENE_W = 24_000  # columns
UNIT_PX = 800
BLOCK_PX = 16
RESAMPLING_BLOCK_UNITS = 5  # 5 x 5 units, 24 per scene
ALPHAS = (0.02, 0.05, 0.10)
PRIMARY_ALPHA = 0.05


@dataclass(frozen=True)
class Geometry:
    """Pixel geometry of one scene. Defaults are the frozen LS-SSDD values.

    Tests use a scaled geometry (for example unit=40) so that every code path
    runs on small synthetic scenes; the real study always uses the defaults
    (or the C9 transposed variant, H and W swapped).
    """

    H: int = SCENE_H
    W: int = SCENE_W
    unit: int = UNIT_PX
    block: int = BLOCK_PX

    def __post_init__(self) -> None:
        if self.H % self.unit or self.W % self.unit:
            raise ValueError("scene size must be a multiple of the unit size")
        if self.unit % self.block:
            raise ValueError("unit size must be a multiple of the block size")

    @property
    def n_rows(self) -> int:
        return self.H // self.unit

    @property
    def n_cols(self) -> int:
        return self.W // self.unit

    @property
    def n_units(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def blocks_per_unit(self) -> int:
        return self.unit // self.block

    @property
    def block_rows(self) -> int:
        return self.H // self.block

    @property
    def block_cols(self) -> int:
        return self.W // self.block


DEFAULT_GEOMETRY = Geometry()

# ---------------------------------------------------------------- section 3
NODATA_MEAN_MAX = 1.0  # block mean < 1.0 in VV and in VH
LANDMASK_VARIANTS = {
    # name: (source, eta_guard or None, min_component_blocks)
    "V1": ("mean", 0.80, 64),
    "V2": ("vh", 0.70, 64),
    "V3": ("mean", None, 256),
}
LANDMASK_MEDIAN_SIZE = 7
LANDMASK_OTSU_BINS = 256
LANDMASK_OPEN_SIZE = 3
EXCLUSION_DILATE_SIZE = 3  # unchanged by Amendment 1 (the band stays frozen)
AK_VISIBLE_FRACTION = 0.5  # [A1] always kept iff n_sea > 0 and n_vis < n_sea * 1/2
LANDMASK_MEDIAN_HALO = LANDMASK_MEDIAN_SIZE // 2  # [A1] 3-row halo of the banded 7 x 7 median
LANDMASK_MEDIAN_WORKERS = 4  # [A1] threads of the banded median (section 8.9)
LANDMASK_BLOCK_MEAN_WORKERS = 2  # threads per polarisation for the banded block means (implementation choice; [A1] allows bands)
SHIP_ON_LAND_ERODE_SIZE = 5
SHIP_ON_LAND_MAX_SHARE = 0.01
KAPPA_TIE = 0.01
LISTS_MIN_SIZE = 100
COASTAL_LAND_FRACTION = 0.01

# ---------------------------------------------------------------- section 4
# S-CFAR-P2 [A1]: z on the 2 x 2 block maximum of the 3 x 3 mean J, ring in pooled pixels.
CFAR_PRE_BOX = 3
CFAR_POOL = 2  # [A1] pooling factor (2 x 2 block maximum of J)
CFAR_P2_OUTER = 31  # [A1] outer square, pooled pixels (62 px)
CFAR_P2_GUARD = 17  # [A1] guard square, pooled pixels (34 px)
CFAR_P2_N_RING = CFAR_P2_OUTER**2 - CFAR_P2_GUARD**2  # [A1] 672
CFAR_SIGMA_FLOOR = 1.0
CFAR_HALO = 32  # [A1] = CFAR_POOL * (CFAR_P2_OUTER // 2 + 1); also covers the version 1.0 radius of 31 px
CFAR_STRIP_MULTIPLE = 16  # [A1] strip heights: any multiple of 16 rows
CFAR_STRIP_ROWS = 1600  # [A1] strip height in the timed pipelines (section 8.9)
CFAR_WORKERS = 10  # [A1] CFAR strip threads (section 8.9)
CFAR_STRIP_TEST_CROP = 4000
CFAR_STRIP_TEST_TOL = 1e-4
# Version 1.0 statistic (61 / 31 px ring on J at full resolution): descriptive G1 form only (section 12).
CFAR_V1_OUTER = 61
CFAR_V1_GUARD = 31
CFAR_V1_N_RING = CFAR_V1_OUTER**2 - CFAR_V1_GUARD**2  # 2,760
CFAR_V1_STRIP_ROWS = 2000
CFAR_V1_WORKERS = 4
# Version 1.0 names, kept as aliases of the version 1.0 statistic so that the Amendment 1 evidence
# scripts (amendment_work/amend_lib.py derives the pooled rings from them) still reproduce.
# They are NOT the frozen version 2.0 ring; use CFAR_P2_OUTER / CFAR_P2_GUARD.
CFAR_OUTER = CFAR_V1_OUTER
CFAR_GUARD = CFAR_V1_GUARD
CFAR_N_RING = CFAR_V1_N_RING
NOMINAL_PFAS = (1e-4, 1e-6, 1e-8)
NOMINAL_PFA_TABLE = 1e-6

CLS_SIZES = (800, 400)  # primary 800, secondary 400
DET_FACTORS = (2, 4)  # primary 2, secondary 4
DET_SCORE_EPS = 1e-6

# ---------------------------------------------------------------- section 5


def _grid(lo: float, hi: float, step: float, decimals: int) -> np.ndarray:
    n = int(round((hi - lo) / step)) + 1
    g = np.round(lo + step * np.arange(n, dtype=np.float64), decimals)
    return np.concatenate([[-np.inf], g])


def threshold_grid(screen: str) -> np.ndarray:
    """Data-independent threshold grid T of section 5.1 (ascending, starts at -inf)."""
    s = screen.upper()
    if s.startswith("CFAR"):
        return _grid(-10.0, 250.0, 0.01, 2)
    if s.startswith("SEA"):
        return _grid(0.0, 1.0, 0.001, 3)
    if s.startswith("CLS") or s.startswith("DET"):
        return _grid(-14.0, 14.0, 0.01, 2)
    if s.startswith("ORACLE"):
        return np.array([-np.inf, 0.5])
    raise KeyError(f"no frozen grid for screen {screen!r}")


LOSS_BOUND = 1.0
LTT_DELTA = 0.10
POOLED_SPLITS = 200  # seeds 0..199

# ---------------------------------------------------------------- section 7
WINDOW_MARGIN = 48
WINDOW_MARGIN_WIDE = 96  # contingent C3
DET_CONF = 0.001
DET_NMS_IOU = 0.7
DET_MAX_DET = 300
DET_BATCH = 16

# ---------------------------------------------------------------- section 8
MATCH_IOU = 0.5
R_STAR = 0.70
R_STAR_FALLBACKS = (0.65, 0.60, 0.55, 0.50, 0.45, 0.40)
R_STAR_NEVER_SETS = ("7", "9v")  # C4: row 7 never sets r*; [A1] row 9v never sets r*
R_SECONDARY = 0.60
TIMING_REPEATS = 5
TIMING_WARMUP = 1
TIMING_THREADS = 10
TIMING_MAX_LOADAVG = 2.0
TIMING_ORDER_SEED = 7

# ---------------------------------------------------------------- sections 9, 10, 12
E1_POOLED_MAX = 0.06
E1_P95_MAX = 0.08
E2_SPEEDUP_SUM = 2.0  # primary level (unchanged)
E2_SPEEDUP_SCENE = 1.5  # primary level (unchanged)
E2_SECONDARY_SUM = 1.5  # [A1] pre-declared secondary level
E2_SECONDARY_SCENE = 1.0  # [A1] pre-declared secondary level
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 20261129
FAMILY_ALPHA = 0.05
G1_SMR = 0.02
G1_MAX_KEPT = 0.60  # [A1] judged on the row-9 policy (group-wise, AK kept), section 12
K1_ROWS = ("4", "5", "5b", "6", "6b", "8", "9", "9b")  # [A1] row 9v is explicitly not in K1
G2_MIN_AP50 = 0.60
G0_MIN_BOX_MATCH = 0.99
G0_BOX_IOU = 0.9
C3_SHIP_SHARE = 0.01

# ---------------------------------------------------------------- section 15
SEED_SPLITS = 0
SEED_TIMING = 7
MPS_LOCK = str(Path.home() / ".sarscreen" / ".mps_lock")  # public copy: neutral path
