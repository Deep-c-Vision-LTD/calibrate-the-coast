"""Shared data classes of the xView3 modules (ANALYSIS_RULE_v3.md sections 1 to 4).

Pure containers: no file access, no computation beyond derived sizes. Array conventions:
block-grid arrays have shape (BR, BC) = (H' / 16, W' / 16) of the padded scene; cell arrays have
shape (R, C) = (H' / 800, W' / 800) and index [r - 1, c - 1] for the 1-based cell (k, r, c) of
section 1; per-unit arrays of a UnitTable have one entry per unit in canonical order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Tuple

import numpy as np

from . import rule, rule_v3
from .seamask import LandMask  # noqa: F401  (re-exported: the land masks of section 3 reuse it unchanged)

if TYPE_CHECKING:  # xmask imports this module, so the rule version 4.0 land mask is named for type checkers only
    from .xmask import LandMaskV4

Geotransform = Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class SceneGeometry:
    """Section 1: VV raster size, georeferencing and the padded grid of one scene.

    geotransform: pixel-corner convention, PixelIsPoint already shifted by half a pixel
    (``geotiff.TiffInfo.geotransform``). ``width``, ``height``, ``geotransform`` and ``epsg`` make
    an instance usable wherever ``geo`` expects a TiffInfo (footprints, G0-X item 13)."""

    scene_id: str
    split: str  # "validation" or "public"
    H: int  # VV rows, unpadded
    W: int  # VV columns, unpadded
    geotransform: Geotransform
    epsg: int
    unit: int = rule_v3.CELL_PX  # 800; synthetic tests may use a smaller multiple of the block
    block: int = rule_v3.BLOCK_PX  # 16; never changed (N uses 128 of 256 pixels)

    def __post_init__(self) -> None:
        if self.H <= 0 or self.W <= 0:
            raise ValueError("empty raster")
        if self.unit % self.block:
            raise ValueError("cell size must be a multiple of the block size")

    @property
    def Hp(self) -> int:  # H' = 800 ceil(H / 800)
        return self.unit * (-(-self.H // self.unit))

    @property
    def Wp(self) -> int:
        return self.unit * (-(-self.W // self.unit))

    @property
    def R(self) -> int:
        return self.Hp // self.unit

    @property
    def C(self) -> int:
        return self.Wp // self.unit

    @property
    def block_rows(self) -> int:
        return self.Hp // self.block

    @property
    def block_cols(self) -> int:
        return self.Wp // self.block

    @property
    def width(self) -> int:
        return self.W

    @property
    def height(self) -> int:
        return self.H

    def grid(self) -> rule.Geometry:
        """The padded scene as a version 2.0 ``rule.Geometry``, for reusing v2 functions."""
        return rule.Geometry(H=self.Hp, W=self.Wp, unit=self.unit, block=self.block)


@dataclass
class ValidityGrid:
    """Sections 1 and 3: validity per 16 px block of the padded grid and what follows from it."""

    valid_count: np.ndarray  # int32 (BR, BC): valid pixels per block, 0..256; padding pixels are invalid
    N: np.ndarray  # bool (BR, BC): valid_count < 128
    unit_mask: np.ndarray  # bool (R, C): the core holds at least one block not in N
    rblock_raw: np.ndarray  # int32 (R, C): ((r - 1) // 5) * ceil(C / 5) + (c - 1) // 5


@dataclass
class BathyRaster:
    """Section 3 official land indicator input: ``bathymetry.tif`` as read (no clip, no masking)."""

    values: np.ndarray  # float32 (Hb, Wb); -32768 and non-finite values kept as read
    geotransform: Optional[Geotransform]
    epsg: Optional[int]
    raster_type: Optional[str]  # "area", "point" or None (geotiff.TiffInfo.raster_type)


@dataclass
class AlignmentResult:
    """Contingent C-X3 misalignment test (section 14)."""

    n_vertices_inside: int  # contour vertices inside the unpadded VV extent
    n_boundary_blocks: int  # boundary blocks of the official land indicator
    median_distance_m: Optional[float]  # None when either count is 0
    misaligned: bool
    reason: str  # "median", "no_boundary_block", "no_vertex_with_boundary", "no_vertex_no_boundary"


@dataclass
class GroupResult:
    """Section 3 groups of one scene (codes rule_v3.GROUP_OPEN = 0, rule_v3.GROUP_COASTAL = 1)."""

    group: np.ndarray  # int8 (R, C): primary grouping (rule B, or the C-X3 fallback)
    group_a: np.ndarray  # int8 (R, C): secondary rule A (f_land >= 0.01)
    group_b: Optional[np.ndarray]  # int8 (R, C): rule B; None for a C-X3 scene
    group_contour: Optional[np.ndarray]  # int8 (R, C): contour grouping of C-X3; None without contour file
    f_land: np.ndarray  # float64 (R, C)
    f_off: Optional[np.ndarray]  # float64 (R, C); None for a C-X3 scene (excluded from row 4o)
    official_land: Optional[np.ndarray]  # bool (BR, BC); None when bathymetry is missing or unusable
    source: str  # "rule_b" or "cx3_contour"
    cx3: bool
    cx3_reason: Optional[str]  # None, "missing", "crs", "extent" or "misaligned" (first that applies)
    alignment: Optional[AlignmentResult] = None


@dataclass
class CfarResult:
    """Sections 3 and 4: block maxima, visibility, AK and cell scores of the S-CFAR family."""

    bmax: Dict[str, np.ndarray]  # rule_v3.CFAR_STATISTICS key -> float32 (BR, BC); -inf where no valid z
    E: np.ndarray  # bool (BR, BC): (L | N) dilated by 3 x 3
    visible: np.ndarray  # bool (BR, BC): ~E & isfinite(bmax["max"])
    n_sea: np.ndarray  # int64 (R, C): blocks not in L | N
    n_vis: np.ndarray  # int64 (R, C): visible blocks
    ak: np.ndarray  # bool (R, C)
    no_sea: np.ndarray  # bool (R, C): n_sea == 0
    scores: Dict[str, np.ndarray]  # screen key (CFAR, CFAR_VV, CFAR_VH, CFAR_DB) -> float64 (R, C)


@dataclass
class SceneLabels:
    """Section 2 label rows of one scene, parsed (G0-X items 10 to 14)."""

    scene_id: str
    file_row: np.ndarray  # int64 (n,): 0-based data-row index in the split's label file (s8.3 ties)
    row: np.ndarray  # int64 (n,): detect_scene_row; -1 where unparseable
    col: np.ndarray  # int64 (n,): detect_scene_column; -1 where unparseable
    confidence: np.ndarray  # int8 (n,): 0 HIGH, 1 MEDIUM, 2 LOW
    is_vessel: np.ndarray  # int8 (n,): 1 True, 0 False, -1 missing
    manual: np.ndarray  # bool (n,): source.strip().lower() == "manual"
    distance_km: np.ndarray  # float64 (n,): distance_from_shore_km as read (9999.99 kept), NaN if missing
    lat: np.ndarray  # float64 (n,): detect_lat (G0-X 13), NaN if missing
    lon: np.ndarray  # float64 (n,): detect_lon
    error: np.ndarray  # int8 (n,): 0 none, 1 unparseable position, 2 outside raster, 3 invalid pixel, 4 non-unit cell
    sets: Dict[str, np.ndarray]  # rule_v3.SHIP_SETS + ("low",) -> bool (n,); error rows are in no set
    counts: Dict[str, np.ndarray]  # rule_v3.SHIP_SETS + ("any",) -> int32 (R, C); "any" = rows of any confidence

    @property
    def n(self) -> int:
        return int(self.file_row.size)


@dataclass
class SceneRecord:
    """Everything phase 1 (D) or phase 2 (T) derives for one scene; fields fill in pipeline order."""

    geometry: SceneGeometry
    footprint: Tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max (geo.footprint_lonlat)
    region: str  # geo.nearest_region of the footprint centre
    validity: ValidityGrid
    bathy_present: bool
    bathy_same_crs: Optional[bool]
    bathy_covers: Optional[bool]
    masks: Dict[str, "LandMaskV4"] = field(default_factory=dict)  # V1, V2, V3 until C2-X, then the chosen one
    variant: Optional[str] = None
    groups: Optional[GroupResult] = None
    cfar: Optional[CfarResult] = None
    labels: Optional[SceneLabels] = None


@dataclass
class UnitTable:
    """All units of D and T in canonical order: scenes in D order then T order, cells row-major.

    Scene index k (0-based position in ``scenes``) is the ``scene`` field of every calibrate.Units
    built from the table. NaN in ``scores`` means "not defined for this unit" (for example S-SEA-O
    on a C-X3 scene, or a learned screen outside its scenes); calibrate.Units refuses NaN, so
    ``xcalibrate.units_for`` selects only units where the requested score is defined."""

    scenes: Tuple[str, ...]
    scene_split: Tuple[str, ...]  # "validation" or "public" per scene
    scene_set: Tuple[str, ...]  # "D" or "T" per scene
    location_of_scene: np.ndarray  # int64 (n_scenes,): location IDs 1..n_loc (geo.locations_from_footprints)
    region_of_scene: Tuple[str, ...]
    cx3_of_scene: np.ndarray  # bool (n_scenes,)
    scene: np.ndarray  # int64 (n_units,): scene index
    r: np.ndarray  # int32 (n_units,): 1-based cell row
    c: np.ndarray  # int32 (n_units,): 1-based cell column
    group: np.ndarray  # int8 (n_units,): primary grouping
    group_a: np.ndarray  # int8 (n_units,): rule A
    group_contour: np.ndarray  # int8 (n_units,): contour grouping, -1 where unavailable
    ak: np.ndarray  # bool (n_units,): S-CFAR AK flag
    no_sea: np.ndarray  # bool (n_units,)
    f_land: np.ndarray  # float64 (n_units,)
    f_off: np.ndarray  # float64 (n_units,): NaN for C-X3 scenes
    rblock_raw: np.ndarray  # int32 (n_units,)
    rblock: np.ndarray  # int64 (n_units,): resampling block compacted per scene, 0..nb_k - 1 in raw-id order
    n_ships: Dict[str, np.ndarray]  # rule_v3.SHIP_SETS -> int64 (n_units,)
    scores: Dict[str, np.ndarray]  # rule_v3.SCREEN_GRID key -> float64 (n_units,)

    @property
    def n_units(self) -> int:
        return int(self.scene.size)

    @property
    def n_scenes(self) -> int:
        return len(self.scenes)

    def n_blocks_of_scene(self) -> np.ndarray:
        """int64 (n_scenes,): resampling blocks holding at least one unit, per scene."""
        out = np.zeros(self.n_scenes, dtype=np.int64)
        np.maximum.at(out, self.scene, self.rblock + 1)
        return out

    def scene_indices(self, which: str) -> Tuple[int, ...]:
        """Scene indices of "D" or "T", in canonical order."""
        return tuple(k for k, s in enumerate(self.scene_set) if s == which)

    def location_map(self) -> Mapping[int, int]:
        """{scene index: location ID}, the ``location`` argument of xcalibrate and xstats."""
        return {k: int(v) for k, v in enumerate(self.location_of_scene)}


@dataclass
class DOnlyUnitTable(UnitTable):
    """The units of D alone, for the phase-1 quantities that never use locations (C2-X, G1, crops, S-CLS;
    xview3_dev/INTERFACES.md section 13 item 15): location IDs need the final D and T lists, which phase 1
    cannot have. Every scene is a D scene of the validation split, and ``location_of_scene`` holds 0 (no
    location) for every scene. ``location_map`` refuses, and every design function of xcalibrate refuses the
    Units built from this table (``xcalibrate.build_d_unit_table``, ``xcalibrate.DOnlyUnits``)."""

    def __post_init__(self) -> None:
        if any(s != "D" for s in self.scene_set) or any(s != rule_v3.D_SPLIT for s in self.scene_split):
            raise ValueError("a D-only unit table holds D scenes of the validation split only")
        loc = np.asarray(self.location_of_scene)
        if loc.shape != (len(self.scenes),) or (loc != 0).any():
            raise ValueError("a D-only unit table carries no location IDs (location_of_scene must be all 0)")

    def location_map(self) -> Mapping[int, int]:
        raise ValueError("a D-only unit table has no locations (INTERFACES section 13 item 15: location IDs need "
                         "the final D and T lists; build the full table with xcalibrate.build_unit_table then)")
