"""The producing code of the T scene caches and the D fine-cell caches (code round R4b of xview3_dev/PHASE2_PLAN.md,
P2-04; INTERFACES.md section 20.4).

Rule version 4.0: section 3 (validity, N, the land mask of the variant C2-X chose on D, "the only variant computed for
T", groups, f_land and f_off, E, n_sea, n_vis, AK and no-sea), section 4 (S-CFAR with its three ablations, S-SEA and
S-SEA-O), section 11 exploratory 2 (cells of 400 and 160 px over D and T) and section 14 C-X3; the author decisions on
the R4 design (DEC22 items 1, 14 and 15 (a) and (b)) and DEC9 (the chosen variant is V1).

* ``pass_t_compute``: every label-free quantity of one T scene, in memory, with the functions of sarscreen.xp1cache
  that computed the D caches (decode arguments, validity, block maxima, item 7) and one land mask, V1;
  ``pass_t_caches`` builds the ten caches of T_SCENE_KINDS from it. The kinds of R1_LAYOUT_KINDS come from the
  xp1cache builders (layout xp1cache.LAYOUT); landmask (V1 only), cfar_cells_400, cfar_cells_160 and sea are built
  here (layout LAYOUT_T).
* ``d_cells_compute``: the 400 and 160 px cell grids from block maxima, L and N; for a D scene these come from the
  sealed phase-1 caches (D_CELL_INPUT_KINDS), whose SHA-256 values go into the cache metadata "inputs", never into the
  provenance. ``anchor_800`` is the 800 px grid from the same inputs, which must equal the sealed cfar_cells.npz.

Producer (xp2run.P2_PRODUCERS, A7): after the T caches exist any edit of this file makes them stale. The driver
scripts/x_phase2.py locates, reads the headers and the shoreline members, compares with the G0-X records, writes and
logs. This module opens no file itself (the gated loaders of xview3 do), reads no label file, and imports no script and
none of the run, verification and guard modules (tests/test_xp2cache.py checks it).
"""

from __future__ import annotations

import re
import time
from types import MappingProxyType
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import rule_v3, rule_v4, xcfar, xg0x, xmask, xp1cache, xview3
from .xtypes import CfarResult, GroupResult, SceneGeometry, ValidityGrid

LAYOUT_T = "xphase2 R4 layout 1"  # metadata "layout" of the caches built here
CHOSEN = "V1"  # C2-X on D (DEC9); the driver compares it with the phase-1 c2x record
FINE_CELLS: Tuple[int, ...] = (400, 160)  # rule section 11 exploratory 2 (25 x 25 and 10 x 10 blocks)
T_SCENE_KINDS: Tuple[str, ...] = ("geometry", "validity", "landmask", "official", "groups", "bmax", "cfar_cells",
                                  "cfar_cells_400", "cfar_cells_160", "sea")
D_CELL_KINDS: Tuple[str, ...] = ("cfar_cells_400", "cfar_cells_160")
#: the sealed phase-1 D caches that the D fine cells are derived from (DEC22 item 15 (b))
D_CELL_INPUT_KINDS: Tuple[str, ...] = ("geometry", "validity", "landmask", "bmax")
#: the T kinds built by the xp1cache builders (layout xp1cache.LAYOUT)
R1_LAYOUT_KINDS: Tuple[str, ...] = ("geometry", "validity", "official", "groups", "bmax", "cfar_cells")
#: decode_scene arguments of pass-t and check --rasters: those of pass A, both bands in concurrent threads
T_DECODE_KWARGS: Mapping[str, object] = MappingProxyType({**xp1cache.DECODE_KWARGS, "concurrent": True})
#: strip heights of the log-only strip check of the first T scene (A13): the cached one, then strip_bmax's
STRIP_CHECK_ROWS: Tuple[int, int] = (xp1cache.CFAR_STRIP_ROWS, 800)

_SHA_RE = re.compile(r"[0-9a-f]{64}")
_Cache = Tuple[Dict[str, np.ndarray], dict]  # (arrays, metadata)


# ------------------------------------------------------------------ layout of the caches built here


def _checked(kind: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object], geom: SceneGeometry) -> _Cache:
    """(arrays, meta) of a LAYOUT_T cache, or ValueError: the metadata names this kind, scene, layout, rule version
    and V1; exactly the arrays of the kind with their dtype and shape; no NaN in any array (DEC22 item 15 (a)). Every
    builder ends and every reader starts here."""
    want = {"cache_kind": kind, "layout": LAYOUT_T, "scene_id": geom.scene_id, "rule_version": rule_v4.RULE_VERSION}
    blk, cell = (geom.block_rows, geom.block_cols), (geom.R, geom.C)
    if kind == "landmask":
        want.update(variants=[CHOSEN], chosen=CHOSEN, c1=False)
        spec = {f"L_{CHOSEN}": (bool, blk)}
    elif kind == "sea":
        cx3 = bool(meta.get("cx3"))
        want.update(variant=CHOSEN, cx3=cx3, f_off_status=xp1cache.F_OFF_STATUSES[int(cx3)])
        spec = {"s_sea": (np.float64, cell), **({} if cx3 else {"s_sea_o": (np.float64, cell)})}
    elif kind in D_CELL_KINDS:
        px = FINE_CELLS[D_CELL_KINDS.index(kind)]
        fine = (geom.Hp // px, geom.Wp // px)
        want.update(variant=CHOSEN, cell_px=px, statistics=list(xp1cache.STATISTICS))
        spec = {"n_sea": (np.int64, fine), "n_vis": (np.int64, fine), "ak": (bool, fine), "no_sea": (bool, fine),
                "visible": (bool, blk), **{f"score_{k}": (np.float64, fine) for k in xp1cache.SCORE_KEYS}}
        _check_inputs(meta.get("inputs"), geom)
    else:
        raise ValueError(f"no cache kind {kind!r} in the layout {LAYOUT_T!r}")
    wrong = [k for k, v in want.items() if meta.get(k) != v]
    if wrong:
        raise ValueError(f"{geom.scene_id} {kind}: the metadata {wrong} are not those of this cache")
    if set(arrays) != set(spec):
        raise ValueError(f"{geom.scene_id} {kind}: the arrays {sorted(arrays)} must be exactly {sorted(spec)}")
    for k, (dtype, shape) in spec.items():
        a = arrays[k]
        if a.dtype != np.dtype(dtype) or a.shape != shape:
            raise ValueError(f"{geom.scene_id} {kind}: {k} is {a.dtype} {a.shape}, expected {np.dtype(dtype)} {shape}")
        if a.dtype.kind == "f" and np.isnan(a).any():
            raise ValueError(f"{geom.scene_id} {kind}: {k} holds NaN")
    return dict(arrays), dict(meta)


def _check_inputs(inputs, geom: SceneGeometry) -> None:
    """A D fine-cell cache names the SHA-256 of its four sealed inputs; a T one is computed with its scene (None)."""
    if geom.split != rule_v3.D_SPLIT:
        if inputs is not None:
            raise ValueError(f"{geom.scene_id}: only the fine cells of a D scene have input caches")
    elif not isinstance(inputs, Mapping) or set(inputs) != set(D_CELL_INPUT_KINDS) or not all(
            isinstance(v, str) and _SHA_RE.fullmatch(v) for v in inputs.values()):
        raise ValueError(f"{geom.scene_id}: inputs must map exactly {D_CELL_INPUT_KINDS} to SHA-256 hex digests")


def _meta_t(kind: str, geom: SceneGeometry, **extra) -> dict:
    return {**xp1cache._meta(kind, geom, **extra), "layout": LAYOUT_T}


# ------------------------------------------------------------------ builders and readers


def landmask_t_cache(geom: SceneGeometry, mask: "xmask.LandMaskV4") -> _Cache:
    """landmask.npz of a T scene: L of V1 with its item 8 record. xg0x.item8_masks refuses (ValueError) a D scene,
    another variant, a C1 mask and a mask without the number of blocks of N with 1 to 127 valid pixels."""
    records = xg0x.item8_masks({CHOSEN: mask}, False, split=geom.split, chosen=CHOSEN)
    return _checked("landmask", {f"L_{CHOSEN}": np.asarray(mask.L, dtype=bool)},
                    _meta_t("landmask", geom, variants=[CHOSEN], chosen=CHOSEN, c1=False,
                            item8_masks=xp1cache._plain(records)), geom)


def landmask_t_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                          geom: SceneGeometry) -> np.ndarray:
    """L of V1, bool (BR, BC); a cache of D (three variants, the phase-1 layout) is refused."""
    return _checked("landmask", arrays, meta, geom)[0][f"L_{CHOSEN}"]


class FineCells(NamedTuple):
    """A cfar_cells_400 or cfar_cells_160 cache: the fields of xtypes.CfarResult that the cell size decides, on the
    grid (Hp / cell, Wp / cell), with the visible blocks."""

    cell: int
    n_sea: np.ndarray
    n_vis: np.ndarray
    ak: np.ndarray
    no_sea: np.ndarray
    visible: np.ndarray  # bool (BR, BC)
    scores: Dict[str, np.ndarray]


def fine_cells_cache(geom: SceneGeometry, cf: CfarResult, *, cell: int,
                     inputs: Optional[Mapping[str, str]] = None) -> _Cache:
    """cfar_cells_<cell>.npz (xcfar.cfar_cells with L of V1 and cell = 400 or 160): the arrays of the 800 px cache
    on the fine grid. ``inputs``: {kind: SHA-256} of the four D_CELL_INPUT_KINDS for a D scene, None for a T scene."""
    missing = [k for k in xp1cache.SCORE_KEYS if k not in cf.scores]
    if missing:
        raise ValueError(f"a fine-cell cache needs every S-CFAR score grid; missing {missing}")
    kind = f"cfar_cells_{cell}"
    arrays = {"n_sea": np.asarray(cf.n_sea, dtype=np.int64), "n_vis": np.asarray(cf.n_vis, dtype=np.int64),
              "ak": np.asarray(cf.ak, dtype=bool), "no_sea": np.asarray(cf.no_sea, dtype=bool),
              "visible": np.asarray(cf.visible, dtype=bool),
              **{f"score_{k}": np.asarray(cf.scores[k], dtype=np.float64) for k in xp1cache.SCORE_KEYS}}
    return _checked(kind, arrays, _meta_t(kind, geom, variant=CHOSEN, cell_px=cell,
                                          statistics=list(xp1cache.STATISTICS),
                                          inputs=None if inputs is None else dict(inputs)), geom)


def fine_cells_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                          geom: SceneGeometry) -> FineCells:
    kind = meta.get("cache_kind")
    if kind not in D_CELL_KINDS:
        raise ValueError(f"{geom.scene_id}: {kind!r} is not a fine-cell cache ({D_CELL_KINDS})")
    a, m = _checked(kind, arrays, meta, geom)
    return FineCells(m["cell_px"], a["n_sea"], a["n_vis"], a["ak"], a["no_sea"], a["visible"],
                     {k: a[f"score_{k}"] for k in xp1cache.SCORE_KEYS})


def sea_cache(geom: SceneGeometry, gr: GroupResult) -> _Cache:
    """sea.npz (rule section 4): s_sea = 1 - f_land always; s_sea_o = 1 - f_off, or no array and the marker
    "unavailable_cx3" for a C-X3 scene, which S-SEA-O excludes (section 14). Both on the cell grid (R, C)."""
    arrays = {"s_sea": xmask.sea_scores(gr.f_land)}
    if gr.f_off is not None:
        arrays["s_sea_o"] = xmask.sea_scores(gr.f_off)
    cx3 = bool(gr.cx3)
    return _checked("sea", arrays, _meta_t("sea", geom, variant=CHOSEN, cx3=cx3,
                                           f_off_status=xp1cache.F_OFF_STATUSES[int(cx3)]), geom)


def sea_from_cache(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                   geom: SceneGeometry) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """(s_sea, s_sea_o), s_sea_o None for a C-X3 scene."""
    a = _checked("sea", arrays, meta, geom)[0]
    return a["s_sea"], a.get("s_sea_o")


# ------------------------------------------------------------------ the cell grids


def d_cells_compute(geom: SceneGeometry, bmax: Mapping[str, np.ndarray], L: np.ndarray,
                    N: np.ndarray) -> Dict[int, CfarResult]:
    """{400: ..., 160: ...}: xcfar.cfar_cells at both cell sizes from the block maxima, L of V1 and N (D: the sealed
    caches; T: the scene just computed). The AK and no-sea rules apply per cell (section 11 exploratory 2)."""
    return {c: xcfar.cfar_cells(bmax, L, N, geom, cell=c) for c in FINE_CELLS}


def anchor_800(geom: SceneGeometry, bmax: Mapping[str, np.ndarray], L: np.ndarray, N: np.ndarray) -> CfarResult:
    """The 800 px unit grid from the same inputs (pass B step 4 on D, pass-t step 9 on T)."""
    return xcfar.cfar_cells(bmax, L, N, geom)


# ------------------------------------------------------------------ pass-t


class TCompute(NamedTuple):
    """Everything pass-t derives for one T scene; nothing is compared or written yet."""

    geom: SceneGeometry
    validity: ValidityGrid
    value_counts: dict  # the item 8 counts of the decode
    mask: "xmask.LandMaskV4"  # V1
    item8_records: Dict[str, dict]  # xg0x.item8_masks: {"V1": record}
    rec7: "xp1cache.Item7Recompute"
    contours: Sequence[np.ndarray]
    groups: GroupResult
    bmax: Dict[str, np.ndarray]
    cells: Dict[int, CfarResult]  # 800, 400, 160
    strip_bmax: Optional[Dict[str, np.ndarray]]  # block maxima from 800-row strips; None unless asked
    seconds: Dict[str, float]  # per stage


def _land_mask(dec: "xview3.DecodedScene", validity: ValidityGrid, geom: SceneGeometry, *,
               vv_only: bool) -> "xmask.LandMaskV4":
    """pass-t step 4: the grey values of V1, the nearest-valid fill index once from N and the V1 mask, as pass A
    computed it for D (a scene with every block in N has no fill index and an empty L)."""
    planes = {"vv": dec.vv, "vh": dec.vh}
    names, weights = xmask.variant_source(CHOSEN, vv_only=vv_only)
    A = xmask.grey_values(xview3.block_sums([planes[n] for n in names], weights, geom), validity.valid_count)
    N = np.asarray(validity.N, dtype=bool)
    fill = None if N.all() else xmask.nearest_valid_index(N)
    return xmask.land_mask_v4(A, N, CHOSEN, workers=xp1cache.LANDMASK_WORKERS, fill_index=fill, c1=False,
                              valid_count=validity.valid_count)


def pass_t_compute(files: "xview3.SceneFiles", infos: Mapping[str, object], geom: SceneGeometry,
                   contours: List[np.ndarray], *, gate, vv_only: bool = False, strip: bool = False) -> TCompute:
    """Steps 2 to 10 of pass-t (P2-04) for one T scene, with the block maxima (and, for ``strip``, those of the strip
    check) before the decoded planes are released and the bathymetry is read, so that the later steps do not add to
    the peak. A D scene is a ValueError (xg0x.item8_masks). xmask.CrsUndecided and the ValueError "G0-X item 7 stops
    ..." of xp1cache.item7_of_scene reach the driver, which makes them stops.

    vv_only: of the phase-1 C1 record (DEC22 item 14). The driver stops before this call when C1 is in force, so the
    mask is made with c1 False, and True gives no result: the VH block maxima then raise ValueError."""
    if type(vv_only) is not bool:
        raise TypeError("vv_only must be True or False (the phase-1 C1 record)")
    seconds: Dict[str, float] = {}
    last = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal last
        now = time.perf_counter()
        seconds[stage], last = round(now - last, 3), now

    dec = xview3.decode_scene(files, infos, gate=gate, **{**T_DECODE_KWARGS, "vv_only": vv_only})
    value_counts = dec.value_counts
    lap("decode")
    validity = xp1cache.scene_validity(dec, geom)
    lap("validity")
    mask = _land_mask(dec, validity, geom, vv_only=vv_only)
    records = xg0x.item8_masks({CHOSEN: mask}, False, split=geom.split, chosen=CHOSEN)
    lap("landmask")
    bmax = xp1cache.scene_bmax(dec, geom)
    lap("bmax")
    strip_bmax = None
    if strip:
        strip_bmax = xp1cache.scene_bmax(dec, geom, strip_rows=STRIP_CHECK_ROWS[1])
        lap("strip")
    del dec  # both planes
    bathy = xview3.load_bathymetry(files, infos, gate=gate)
    owi = xview3.owi_value_counts(files, infos, gate=gate)
    rec7 = xp1cache.item7_of_scene(geom, bathy, contours, infos, owi)
    lap("item7")
    gr = xmask.scene_groups(geom, mask.L, bathy, contours, bathy_info=infos.get("bathymetry"),
                            vv_info=infos.get("vv"))
    lap("groups")
    cells = {rule_v3.CELL_PX: anchor_800(geom, bmax, mask.L, validity.N),
             **d_cells_compute(geom, bmax, mask.L, validity.N)}
    lap("cells")
    return TCompute(geom, validity, value_counts, mask, records, rec7, contours, gr, bmax, cells, strip_bmax, seconds)


def pass_t_caches(tc: TCompute) -> Dict[str, _Cache]:
    """Step 13 of pass-t: {kind: (arrays, meta)} in T_SCENE_KINDS order, all built before anything is written, so a
    scene that cannot be cached writes nothing."""
    geom = tc.geom
    return {"geometry": xp1cache.geometry_cache(geom),
            "validity": xp1cache.validity_cache(geom, tc.validity, tc.value_counts),
            "landmask": landmask_t_cache(geom, tc.mask),
            "official": xp1cache.official_cache(geom, tc.rec7, tc.contours, member_present=True),
            "groups": xp1cache.groups_cache(geom, tc.groups, variant=CHOSEN, official=tc.rec7.official),
            "bmax": xp1cache.bmax_cache(geom, tc.bmax, strip_rows=xp1cache.CFAR_STRIP_ROWS, halo=xp1cache.CFAR_HALO,
                                        workers=xp1cache.CFAR_WORKERS),
            "cfar_cells": xp1cache.cfar_cells_cache(geom, tc.cells[rule_v3.CELL_PX], variant=CHOSEN),
            **{f"cfar_cells_{c}": fine_cells_cache(geom, tc.cells[c], cell=c) for c in FINE_CELLS},
            "sea": sea_cache(geom, tc.groups)}
