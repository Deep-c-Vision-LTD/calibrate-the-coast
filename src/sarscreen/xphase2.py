"""Pure phase-2 logic: the T sets, the locations, the checks of the T caches and their verification (code rounds R4b
and R5 of xview3_dev/PHASE2_PLAN.md, P2-04 and P2-06; INTERFACES.md sections 20.4 to 20.7).

Rule version 4.0: section 1 (T order, timing subset, locations, regions), section 3 (V1, AK and no-sea), section 4
(S-CFAR, S-SEA, S-SEA-O, S-CLS, S-DET), sections 7.3 and 7.4 (confidence, ownership merge), section 12 G0-X item 8,
section 14 C-X3 and section 15 (caches); the author decisions on the R4 design (DEC22 items 1, 4 and 15), on the R4a
rules (DEC23 item 10) and on the R5 design (DEC25 item 3). scripts/x_phase2.py locates, reads, writes and logs; it
calls these functions on what it has read. Not a producer: a change here makes no cache stale.

No function opens a file: verify_t reads only through the two readers it is given. The module names no label module;
one is loaded only transitively, by the phase-1 modules imported here (xg0x, xp1cache, xphase1) and, at call time, by
scripts/x_g0x.py through xrun._scripts. The names of the T caches and of their records are those of
scripts/x_tcachelist.py, imported at call time.

  TFolderReader(t_root, dcells_root, *, generation=0)
      exists, sha256 and load_npz on the names x_tcachelist.t_cache_path and d_cells_path of that generation; the roots
      are xp2run.t_cache_root(None, generation=k) and d_cells_root(None, generation=k). Any other name is a ValueError.
  check_t_cache(kind, arrays, meta, geom) -> [problem]
      one T cache or D fine-cell cache ([] when consistent); ``meta`` without its "provenance" or with it
  stale_check_t(recorded, current, reasons=None, kind=None) -> {"stale", "accepted", "refused"}
  stale_reason_olds_t(record_hashes, now, chain, kinds) -> [SHA-256]
      the A7 rules of xphase1.stale_check and stale_reason_olds for the phase-2 cache kinds, the reasons of a module
      followed in the order of the log
  covered_in_phase1(module, old, now, reasons) -> bool
      whether the stale_reason records of phase 1 cover a changed producing module of the phase-1 caches of D
  results_of(states, order) -> {scene: "pass" | "fail" | "not_received"}
      the ``results`` of x_draw.final_sets, from {scene: x_download.SceneState}; a scene still open is left out
  t_sets(fs, t_order, t_end, d_sets) -> dict
      the t_sets record: T_order, T_size, T_end, timing, D, D1, D2. The driver adds results_digest, draw_sha256,
      manifest_sha256, source, gate_report_sha256 and environment. fs: x_draw.final_sets; (t_order, t_end):
      x_g0x.complete_t; d_sets: the phase-1 d_sets record. A difference raises xphase1.Disagreement; the "category" of
      each difference is the stop reason, "d_sets_changed" (listed first) or "t_sets_disagree".
  locations(footprints_d, footprints_t, *, iou=0.5, max_locations=50) -> dict
      the locations record: iou, max, n_locations, location_of, region_of, footprint_of, split_of, shared,
      scenes_per_location, scenes_per_region. The driver adds gate_report_sha256, and stops with locations_over_50
      before it writes the record when n_locations is above max.
  t_item8_completion(sid, landmask, unit_mask, ak, no_sea, *, generation) -> dict
      the t_item8_completion record: scene, generation, passed, counts {n_cells, n_units, n_ak_units, n_no_sea_units,
      n_land}. The driver adds gate_report_sha256. landmask: (arrays, meta) of landmask.npz; ak, no_sea: the 800 px
      unit grid. Whatever does not hold is a ValueError, so a record always has passed true.
  verify_t(reader, d_reader, section, *, stage, t_order, d_order, generation, item8_t, current_modules) -> dict
      {"ok", "problems", "stale", "files", "cross", "n_files", "n_files_ok", "n_problems"}, see the function.
      reader: TFolderReader; d_reader: xphase1.FolderReader on the sealed phase-1 caches; section: the phase2 section;
      item8_t: {T scene: details of its G0-X item 8}; current_modules: xrun.module_hashes(xp2run.INFER_PRODUCERS).
      "stale" lists the producing modules that changed without a logged reason; they are in no problem (a fix of
      LABEL_TOOL_FILES alone leaves the sealed caches as they are, DEC23 item 10), but "ok" is False with any.
  CHECKLIST, checklist_skeleton()      the 22 exit items of plan section 7, for the exit report of code round R8
  LABEL_TOOL_FILES                     the two label-tool files of DEC23 item 10
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import geo, rule_v3, rule_v4, seamask, xg0x, xp1cache, xp2cache, xp2infer, xp2run, xphase1, xrun, xview3
from .xtypes import SceneGeometry

#: DEC23 item 10: a fix of these files alone needs a DEVIATIONS entry and a new gate, no stale reason and no T re-run
LABEL_TOOL_FILES: Tuple[str, ...] = ("src/sarscreen/xg0x.py", "src/sarscreen/xlabels.py")
_KINDS = frozenset(xp2cache.T_SCENE_KINDS) | frozenset(xp2cache.D_CELL_KINDS) | frozenset(xp2infer.INFER_KINDS)
#: x_download.SceneState.outcome() -> x_draw.RESULTS; None: not resolved yet
_RESULT_OF: Mapping[str, Optional[str]] = {"passed": "pass", "failed_g0x": "fail", "failed_item2": "fail",
                                           "not_received": "not_received", "received": None, "open": None}
_Cache = Tuple[Mapping[str, np.ndarray], Mapping[str, object]]  # (arrays, metadata)


def _tcachelist():
    xrun._scripts()  # puts the scripts folder on sys.path
    import x_tcachelist  # noqa: E402
    return x_tcachelist


def _get(node, *keys):
    """The value under ``keys``, or None where one is missing or a node on the way is not an object."""
    for k in keys:
        node = node.get(k) if isinstance(node, Mapping) else None
    return node


# ------------------------------------------------------------------ the reader


class TFolderReader:
    """Read-only access to the T caches and the D fine-cell caches of one generation under explicit roots (no
    default). Names are project-relative; every path goes through xrun.guard_path."""

    def __init__(self, t_root, dcells_root, *, generation: int = 0):
        self.t_root, self.dcells_root, self.generation = Path(t_root), Path(dcells_root), generation

    def path(self, name: str) -> Path:
        """The file of a name that x_tcachelist gives for this generation, under the root of its kind; a root that
        does not end in that name's own folders (another generation, another root) is refused too."""
        tc = _tcachelist()
        scene, file = ["", *str(name).split("/")][-2:]
        for root, name_of in ((self.t_root, tc.t_cache_path), (self.dcells_root, tc.d_cells_path)):
            try:
                listed = name_of(scene, file.removesuffix(".npz"), self.generation) == name
            except ValueError:  # an unsafe scene ID, or a kind of the other root
                listed = False
            p = root / scene / file
            if listed and p.as_posix().endswith("/" + name):
                return xrun.guard_path(p, "cache file")
        raise ValueError(f"{name!r} is no T cache or D fine-cell cache of generation {self.generation} in these roots")

    def exists(self, name: str) -> bool:
        return self.path(name).is_file()

    def sha256(self, name: str) -> str:
        return xrun.sha256_file(self.path(name))

    def load_npz(self, name: str) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
        return xrun.read_cache_npz(self.path(name))


# ------------------------------------------------------------------ one cache


def _item8_v1(arrays: Mapping[str, np.ndarray], meta: Mapping[str, object]) -> Dict[str, dict]:
    """{"V1": record} of a T landmask cache through xg0x.item8_masks (split public, chosen V1). ValueError for another
    set of variants or records, a record of another variant, one whose c1 is not False or without n_partial, or one
    whose n_land is not that of L."""
    v = xp2cache.CHOSEN
    if set(arrays) != {f"L_{v}"} or meta.get("variants") != [v] or meta.get("chosen") != v:
        raise ValueError(f"a T landmask cache holds {v} only (rule section 3 C2-X)")
    rec, L = _get(meta, "item8_masks", v), np.asarray(arrays[f"L_{v}"], dtype=bool)
    if not isinstance(rec, Mapping) or len(meta["item8_masks"]) != 1:
        raise ValueError(f"the item 8 records must be the record of {v} alone")
    if rec.get("c1") is not False:
        raise ValueError(f"the item 8 record of {v} has c1 {rec.get('c1')!r}, not False: no T cache is made under "
                         "contingent C1")
    if rec.get("n_land") != int(L.sum()):
        raise ValueError(f"L_{v} holds {int(L.sum())} land blocks; its item 8 record says {rec.get('n_land')}")
    mask = xphase1._CachedMask(rec.get("variant"), False, rec, L)
    return xg0x.item8_masks({v: mask}, False, split=rule_v3.T_SPLIT, chosen=v)


def _check_landmask(arrays, meta, geom) -> List[str]:
    xp2cache.landmask_t_from_cache(arrays, meta, geom)
    _item8_v1(arrays, meta)
    return []


def _check_fine_cells(arrays, meta, geom) -> List[str]:
    """The verify rule of DEC22 item 15 (a) and the rules of xphase1's 800 px check on the fine grid: no NaN (the
    reader), +inf exactly at AK cells, -inf exactly at no-sea cells (cells outside the units included)."""
    fc = xp2cache.fine_cells_from_cache(arrays, meta, geom)
    f, (rows, cols) = fc.cell // geom.block, fc.n_sea.shape
    out = []
    if fc.n_vis.min() < 0 or (fc.n_vis > fc.n_sea).any() or fc.n_sea.max() > f * f:
        out.append(f"counts must satisfy 0 <= n_vis <= n_sea <= {f * f}")
    if not np.array_equal(fc.n_vis, fc.visible.reshape(rows, f, cols, f).sum(axis=(1, 3))):
        out.append("n_vis is not the number of visible blocks of each cell")
    if not np.array_equal(fc.no_sea, fc.n_sea == 0):
        out.append("no_sea is not n_sea == 0")
    if not np.array_equal(fc.ak, seamask.always_keep(fc.n_sea, fc.n_vis)):
        out.append("ak is not the always-keep rule of n_sea and n_vis")
    for k, s in fc.scores.items():
        if not np.array_equal(np.isposinf(s), fc.ak):
            out.append(f"score_{k} is not +inf exactly at the AK cells")
        if not np.array_equal(np.isneginf(s), fc.no_sea):
            out.append(f"score_{k} is not -inf exactly at the no-sea cells")
    return out


def _check_sea(arrays, meta, geom) -> List[str]:
    """S-SEA finite everywhere; S-SEA-O finite, or absent with the C-X3 marker (the reader)."""
    xp2cache.sea_from_cache(arrays, meta, geom)
    return [f"{k} is not finite everywhere" for k, a in arrays.items() if not np.isfinite(a).all()]


def _check_learned(arrays, meta, geom) -> List[str]:
    """The reader of xp2infer: names, dtypes, shapes, metadata, no NaN."""
    xp2infer.infer_from_cache(meta["cache_kind"], arrays, meta, geom)
    return []


_CHECKS_T = {"landmask": _check_landmask, "cfar_cells_400": _check_fine_cells, "cfar_cells_160": _check_fine_cells,
             "sea": _check_sea, **dict.fromkeys(xp2infer.INFER_KINDS, _check_learned)}


def check_t_cache(kind: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, object],
                  geom: SceneGeometry) -> List[str]:
    """Problems of one T cache or D fine-cell cache, [] when consistent: the metadata names this kind, scene, layout,
    rule version and V1, exactly the arrays of the kind with their dtype and shape and without NaN, then the value
    rules. The six kinds of the phase-1 layout go through xphase1.check_cache; the values of a learned kind are checked
    by ``_infer_cross``, which knows the units. An unknown kind is a ValueError."""
    if kind not in _KINDS:
        raise ValueError(f"unknown phase-2 cache kind {kind!r}")
    if _get(meta, "cache_kind") != kind:
        return [f"metadata cache_kind is {_get(meta, 'cache_kind')!r}, expected {kind!r}"]
    if kind in xp2cache.R1_LAYOUT_KINDS:
        out = xphase1.check_cache(kind, arrays, meta, geom)
        if kind in ("groups", "cfar_cells") and meta.get("variant") != xp2cache.CHOSEN:
            out.append(f"made with {meta.get('variant')!r}, not {xp2cache.CHOSEN}")
        return out
    try:
        return _CHECKS_T[kind](arrays, meta, geom)
    except Exception as e:  # a check that cannot run is a problem of the cache, never a pass
        return [f"{type(e).__name__}: {e}"]


# ------------------------------------------------------------------ stale producers (A7)


def _check_chain(module: str, chain: Sequence[Mapping[str, object]]) -> None:
    """ValueError for a logged reason out of form: the hashes and the reason by the rule of xphase1, "kinds" None or a
    list of phase-2 cache kinds."""
    for e in chain:
        kinds = _get(e, "kinds")
        if kinds is not None and (not isinstance(kinds, (list, tuple)) or not set(kinds) <= _KINDS):
            raise ValueError(f"a stale-module reason for {module} names unknown cache kinds {kinds!r}")
        xphase1._check_reasons({module: [{**e, "kinds": None} if isinstance(e, Mapping) else e]})


def _chain_end(chain: Sequence[Mapping[str, object]], kind: Optional[str], start: str) -> str:
    """The hash that the logged reasons of one module for cache ``kind`` lead to from ``start``, followed in the order
    of the log: a module that went from A to B and back to A ends at A, for a cache made by either."""
    for e in chain:
        if e["old_sha256"] == start and (kind is None or e.get("kinds") is None or kind in e["kinds"]):
            start = e["new_sha256"]
    return start


def stale_check_t(recorded: Mapping[str, str], current: Mapping[str, Optional[str]],
                  reasons: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
                  kind: Optional[str] = None) -> dict:
    """xphase1.stale_check for a phase-2 cache ``kind``: the producing modules whose current SHA-256 differs from the
    recorded one ("stale"), split into "accepted" (the logged reasons that cover ``kind`` lead from the recorded to the
    current hash) and "refused" (they do not, or the module is deleted or has no current hash)."""
    for m, chain in (reasons or {}).items():
        _check_chain(m, chain)
    stale = [m for m in sorted(recorded) if current.get(m) != recorded[m]]
    accepted = [m for m in stale if _chain_end((reasons or {}).get(m, []), kind, recorded[m]) == current.get(m)]
    return {"stale": stale, "accepted": accepted, "refused": [m for m in stale if m not in accepted]}


def stale_reason_olds_t(record_hashes: Sequence[Tuple[str, str]], now: str, chain: Sequence[Mapping[str, object]],
                        kinds: Sequence[str]) -> List[str]:
    """xphase1.stale_reason_olds for phase-2 cache kinds: the hashes a new stale reason of one module must start from,
    for the (cache kind, recorded hash) pairs of the cache records; empty when nothing is stale."""
    _check_chain("module", chain)
    return sorted({_chain_end(chain, k, h) for k, h in record_hashes if k in kinds} - {now})


def covered_in_phase1(module: str, old: str, now: str, reasons: Mapping[str, Sequence[Mapping[str, object]]]) -> bool:
    """Whether the logged reasons of phase 1 (xrun.stale_reasons_of of the phase1 section) lead from the hash ``old`` of
    the phase-1 seal to ``now`` for every phase-1 cache kind that ``module`` makes: those that x_phase1.py stale-reason
    takes by default on a complete phase 1, where no temporary core store is left. A module that makes none is not."""
    kinds = {k for k, files in xrun.CACHE_PRODUCERS.items() if module in files}
    kinds |= {k for _, _, k in xphase1.LEARNING_PROVENANCE if module in xrun.LEARNING_PRODUCERS[k]}
    return bool(kinds) and not any(
        xphase1.stale_check({module: old}, {module: now}, reasons, kind=k)["refused"] for k in kinds)


# ------------------------------------------------------------------ the sets and the locations


def results_of(states: Mapping[str, object], order: Sequence[str]) -> Dict[str, str]:
    """{scene: x_draw result} of the scenes of ``order``; a scene that is not resolved (no state, open, or received
    without a G0-X result) is left out, where x_draw.final_sets ends its walk. An unknown outcome is a KeyError."""
    out = {s: _RESULT_OF[states[s].outcome()] for s in order if s in states}
    return {s: r for s, r in out.items() if r is not None}


def t_sets(fs: Mapping[str, object], t_order: Sequence[str], t_end: str, d_sets: Mapping[str, object]) -> dict:
    """The t_sets record from x_draw.final_sets (rule section 1), which must give the complete T of the logs, how it
    ended, the first 10 scenes of T as the timing subset, and the D, D1 and D2 of phase 1 (module docstring)."""
    out = {"T_order": list(fs["T_order"]), "T_size": len(fs["T_order"]), "T_end": fs["T_end"] or "complete",
           "timing": list(fs["timing"]), "D": list(fs["D_order"]), "D1": list(fs["D1"]), "D2": list(fs["D2"])}
    want = {"d_sets_changed": {k: d_sets.get(k) for k in ("D", "D1", "D2")},
            "t_sets_disagree": {"T_order": list(t_order), "T_end": t_end,
                                "timing": list(t_order)[:rule_v3.TIMING_SIZE]}}
    diffs = [xphase1._diff(reason, k, v, out[k]) for reason, fields in want.items() for k, v in fields.items()
             if out[k] != v]
    if diffs:
        raise xphase1.Disagreement("the sets of the draw and the results differ from the records", diffs)
    return out


def locations(footprints_d: Mapping[str, Sequence[float]], footprints_t: Mapping[str, Sequence[float]], *,
              iou: float = rule_v3.LOCATION_IOU, max_locations: int = rule_v3.MAX_LOCATIONS) -> dict:
    """The locations record over D and T (rule section 1): the connected components of "footprint IoU >= iou" with the
    IDs 1, 2, ... in the order of their smallest scene ID (geo.locations_from_footprints), the region of each scene
    from its own footprint, the IDs that hold scenes of both splits ("shared") and the numbers of scenes per location
    and region. D comes from the sealed geometry caches, T from the headers or the T geometry caches."""
    if not footprints_d or not footprints_t or set(footprints_d) & set(footprints_t):
        raise ValueError("the locations need the footprints of D and of T, and no scene in both")
    fps = {s: [float(x) for x in fp] for s, fp in sorted({**footprints_d, **footprints_t}.items())}
    bad = [s for s, fp in fps.items() if len(fp) != 4 or not all(math.isfinite(x) for x in fp)]
    if bad:
        raise ValueError(f"a footprint is four finite numbers; not so for {bad[:3]}")
    loc = geo.locations_from_footprints(fps, iou)
    region = {s: xview3.scene_region(fp) for s, fp in fps.items()}
    return {"iou": float(iou), "max": int(max_locations), "n_locations": len(set(loc.values())), "location_of": loc,
            "region_of": region, "footprint_of": fps,
            "split_of": {s: rule_v3.D_SPLIT if s in footprints_d else rule_v3.T_SPLIT for s in fps},
            "shared": sorted({loc[s] for s in footprints_d} & {loc[s] for s in footprints_t}),
            "scenes_per_location": {str(k): n for k, n in sorted(Counter(loc.values()).items())},
            "scenes_per_region": dict(sorted(Counter(region.values()).items()))}


# ------------------------------------------------------------------ item 8 completion


def t_item8_completion(sid: str, landmask: _Cache, unit_mask: np.ndarray, ak: np.ndarray, no_sea: np.ndarray, *,
                       generation: int) -> dict:
    """The completion of G0-X item 8 for one T scene (rule section 12 item 8: the chosen variant on T): the V1 record
    passes xg0x.item8_masks and has the land blocks of the cached L, and the cells, units, AK units and no-sea units
    are counted, the flags over units only."""
    arrays, meta = landmask
    if meta.get("scene_id") != sid:
        raise ValueError(f"the landmask cache of {meta.get('scene_id')!r} was given for {sid}")
    rec = _item8_v1(arrays, meta)[xp2cache.CHOSEN]
    um, ak, no_sea = (np.asarray(a, dtype=bool) for a in (unit_mask, ak, no_sea))
    if not um.shape == ak.shape == no_sea.shape:
        raise ValueError("AK and no-sea flags must have the shape of the unit mask")
    return {"scene": sid, "generation": generation, "passed": True,
            "counts": {"n_cells": int(um.size), "n_units": int(um.sum()), "n_ak_units": int((ak & um).sum()),
                       "n_no_sea_units": int((no_sea & um).sum()), "n_land": int(rec["n_land"])}}


# ------------------------------------------------------------------ verification


def _verify_file(e, reader: TFolderReader, record, geom: Optional[SceneGeometry], current_modules,
                 reasons) -> Tuple[dict, Optional[_Cache], Optional[SceneGeometry]]:
    """(status, cache or None, geometry) of one listed file against the scene record of its group. The geometry cache of
    a T scene gives the geometry its other caches are checked with."""
    p: List[str] = []
    st = {"kind": e.kind, "scene": e.scene, "ok": False, "problems": p, "stale": [], "stale_accepted": []}
    logged = _get(record, "caches", e.kind)
    if _get(logged, "path") != e.path:
        p.append("no cache record of this file")
    if not reader.exists(e.path):
        p.append("missing")
        return st, None, geom
    if logged is not None and reader.sha256(e.path) != _get(logged, "sha256"):
        p.append("SHA-256 differs from the record")
    try:
        arrays, meta = reader.load_npz(e.path)
    except Exception as ex:  # a truncated or foreign file is a finding, not a crash of the verifier
        p.append(f"does not load ({type(ex).__name__})")
        return st, None, geom
    prov = meta.pop("provenance", None)
    if not isinstance(_get(prov, "modules"), Mapping):
        p.append("no provenance")
    else:
        gate = _get(record, "gate_report_sha256")
        if not isinstance(gate, str) or [prov.get(k) for k in ("kind", "rule_version", "gate_report_sha256")] != [
                e.kind, rule_v4.RULE_VERSION, gate]:
            p.append("the provenance names another kind, rule version or gate report than the record")
        if set(prov["modules"]) != set(xp2run.producers_of(e.kind)):
            p.append("the provenance does not name exactly the producing modules")
        sc = stale_check_t(prov["modules"], current_modules, reasons, e.kind)
        st["stale"], st["stale_accepted"] = sc["refused"], sc["accepted"]
    if e.kind == "geometry":
        try:
            geom = xp1cache.geometry_from_cache(arrays, meta)
        except Exception as ex:
            p.append(f"geometry unreadable ({type(ex).__name__})")
            return st, None, None
        if (geom.scene_id, geom.split) != (e.scene, rule_v3.T_SPLIT):
            p.append(f"the geometry is that of {geom.scene_id} ({geom.split})")
    if geom is None:
        p.append("the geometry of the scene is unusable, so the cache cannot be checked")
        return st, None, None
    p += check_t_cache(e.kind, arrays, meta, geom)
    st["ok"] = not p
    return st, ((arrays, meta) if st["ok"] else None), geom


def _cache_diff(kind: str, cache: _Cache, want: _Cache) -> List[str]:
    """Where a cache differs from its recomputation, exactly (arrays, then metadata)."""
    (a, m), (wa, wm) = cache, want
    wm = xp1cache._plain(wm)
    return ([f"{kind}: {k} differs from its recomputation" for k in wa if not np.array_equal(a[k], wa[k])]
            + [f"{kind}: metadata {k} differs from its recomputation" for k in wm if m.get(k) != wm[k]])


def _t_cross(out: List[str], sid: str, c: Mapping[str, _Cache], geom: SceneGeometry, record, item8, completion,
             generation: int) -> None:
    """The cross checks of one T scene, appended to ``out``: the pass_t_scene record and G0-X item 8 (grid, units,
    region, footprint and value counts) against the caches, L against N, every quantity derived from the cached masks,
    block maxima, official blocks and contours recomputed (xphase1's scene check, the fine cells, the sea scores), and
    the item 8 completion record."""
    val = xp1cache.validity_from_cache(c["validity"][0])
    (la, lm), cells, om = c["landmask"], c["cfar_cells"][0], c["official"][1]
    L = la[f"L_{xp2cache.CHOSEN}"]
    now = xphase1.item8_recompute(c["validity"][1]["value_counts"], geom, val)
    held = {"cx3": om["cx3"], "cx3_reason": om["cx3_reason"], "official_status": om["status"],
            **{k: now[k] for k in ("n_cells", "n_units", "region", "footprint")},
            f"land_blocks_{xp2cache.CHOSEN}": int(L.sum()), "item8_masks": lm["item8_masks"]}
    out += [f"{k} of the pass_t_scene record differs from the caches" for k, v in held.items() if _get(record, k) != v]
    out += [f"{d['field']} differs from G0-X item 8" for d in xphase1.item8_compare(item8, now)]
    if (L & val.N).any():
        out.append("L holds blocks of N")
    if lm["item8_masks"][xp2cache.CHOSEN].get("n_val") != int((~val.N).sum()):
        out.append("the n_val of the mask record differs from the blocks outside N")
    out += xphase1._scene_recompute(sid, c, xp2cache.CHOSEN)[0]
    fine = xp2cache.d_cells_compute(geom, xp1cache.bmax_from_cache(c["bmax"][0]), L, val.N)
    for cell, cf in fine.items():
        kind = f"cfar_cells_{cell}"
        out += _cache_diff(kind, c[kind], xp2cache.fine_cells_cache(geom, cf, cell=cell))
    groups = xp1cache.group_result_from_cache(c["groups"], c["official"])
    out += _cache_diff("sea", c["sea"], xp2cache.sea_cache(geom, groups))
    want = t_item8_completion(sid, c["landmask"], val.unit_mask, cells["ak"], cells["no_sea"], generation=generation)
    if any(_get(completion, k) != v for k, v in want.items()):
        out.append("the t_item8_completion record differs from its recomputation")


def _infer_cross(out: List[str], c: Mapping[str, _Cache], geom: SceneGeometry,
                 records: Mapping[str, Mapping[str, object]]) -> None:
    """The value checks of the learned caches of one T scene against the units of its validity cache, appended to
    ``out``. ``records``: {group: record} of their steps.

    The three records count these units and the four caches name them (units_sha256: a window that never ran looks like
    one without a detection). A cache and its record name the same weight files with the same SHA-256 (DEC25 item 3
    (f)). The five score grids are finite at the units and -inf at every other cell (DEC22 item 15 (a)). Every window or
    tile of a list is one that runs, in row-major order, with float32(0.001) <= conf <= 1 (rule section 7.3). The two
    merged lists are unchanged by the ownership merge (7.4), and DET2 and DET4 are, bit for bit, the S-DET scores of
    their raw lists. The networks are not run again (DEC25 item 3 (j))."""
    um = c["validity"][0]["unit_mask"]
    n, sha = int(um.sum()), xp2infer.units_sha256(geom.scene_id, um)
    out += [f"the {g} record names {_get(r, 'units')!r} units, the validity cache holds {n}"
            for g, r in records.items() if _get(r, "units") != n]
    out += [f"{kind}.npz: the weight files are not those of the {g} record" for g, r in records.items()
            for kind in _tcachelist().GROUP_KINDS[g] if c[kind][1]["weights"] != _get(r, "weights")]
    for kind, grids in xp2infer.GRIDS.items():
        arrays, meta = c[kind]
        if meta["units_sha256"] != sha:
            out.append(f"{kind}.npz: units_sha256 is not that of the validity cache")
        out += [f"{kind}.npz: {g} is not finite at the units and -inf at every other cell" for g in grids
                if not np.where(um, np.isfinite(arrays[g]), np.isneginf(arrays[g])).all()]
    for kind, f in (("det800", None), ("det896", None), *(("sdet", f) for f in rule_v3.DET_FACTORS)):
        arrays, file = c[kind][0], f"{kind}.npz" + (f", f = {f}" if f else "")
        d = xp2infer.dets_of(kind, arrays, geom, f)
        runs = np.isin(d.cell, xp2infer.tiles_of(um, f)[0] if f else np.flatnonzero(um)).all()
        if not runs:
            out.append(f"{file}: a window that does not run")
        if (np.diff(d.cell) < 0).any():
            out.append(f"{file}: the windows are not in row-major order")
        if not ((d.conf >= np.float32(rule_v3.DET_CONF)) & (d.conf <= 1)).all():
            out.append(f"{file}: a confidence outside [0.001, 1]")
        if not f and xp2infer.merge(d).cell.size != d.cell.size:
            out.append(f"{file}: a box centre outside the core of its window")
        if f and runs and arrays[f"DET{f}"].tobytes() != xp2infer.sdet_grid(d, um, f).tobytes():
            out.append(f"{file}: DET{f} differs from its recomputation")


def _d_inputs(d_reader, sid: str) -> Tuple[Dict[str, str], Dict[str, _Cache]]:
    """SHA-256 and content of the four sealed phase-1 caches behind the fine cells of a D scene."""
    names = {k: xphase1.scene_cache_name(sid, k) for k in xp2cache.D_CELL_INPUT_KINDS}
    return {k: d_reader.sha256(n) for k, n in names.items()}, {k: d_reader.load_npz(n) for k, n in names.items()}


def _d_cross(out: List[str], c: Mapping[str, _Cache], geom: SceneGeometry, shas: Mapping[str, str],
             inputs: Mapping[str, _Cache], record) -> None:
    """The fine cells of one D scene equal their recomputation from the sealed caches, which have the SHA-256 values
    that the cache metadata and the record name (DEC22 item 15 (b))."""
    if _get(record, "inputs") != shas:
        out.append("the inputs of the d_cells record are not the sealed caches")
    L = xp1cache.landmasks_from_cache(*inputs["landmask"])[xp2cache.CHOSEN]
    N = xp1cache.validity_from_cache(inputs["validity"][0]).N
    for cell, cf in xp2cache.d_cells_compute(geom, xp1cache.bmax_from_cache(inputs["bmax"][0]), L, N).items():
        kind = f"cfar_cells_{cell}"
        out += _cache_diff(kind, c[kind], xp2cache.fine_cells_cache(geom, cf, cell=cell, inputs=shas))


def _locations_cross(out: List[str], fp_d, fp_t, record) -> None:
    """The locations record equals ``locations`` over the footprints of the geometry caches."""
    wrong = [k for k, v in locations(fp_d, fp_t).items() if _get(record, k) != v]
    if wrong:
        out.append(f"{wrong} differ from the geometry caches")


def verify_t(reader: TFolderReader, d_reader, section: Mapping[str, object], *, stage: str, t_order: Sequence[str],
             d_order: Sequence[str], generation: int, item8_t: Mapping[str, Mapping[str, object]],
             current_modules: Mapping[str, Optional[str]]) -> dict:
    """x_phase2.py verify on the list x_tcachelist.t_entries of one generation, read through the readers only, one
    scene in memory at a time.

    Every listed file exists, has the path and the SHA-256 of the scene record of its group (x_tcachelist.GROUP_KINDS:
    pass_t, d_cells and, at t-scores, scls_t, det_t and sdet_t of the generation), loads, names its kind, the rule
    version, the gate report of that record and exactly the producers of its kind (xp2run.producers_of) in its
    provenance, and passes ``check_t_cache``; every listed record exists, a scene record names its scene and this
    generation, and t_sets names this T and D. Cross checks per T scene: ``_t_cross`` and, at t-scores,
    ``_infer_cross``; per D scene: ``_d_cross``; the locations record equals ``locations`` over the sealed D geometry
    caches and the T geometry caches (``_locations_cross``). A scene with a problem in a file is not cross-checked,
    which is a problem too.

    Returns {"ok": no problem and nothing stale, "problems": [every problem, with its file or scene], "stale": [each
    producing module that changed without a logged reason for a kind it produced], "files": {name: {"kind", "scene",
    "ok", "problems", "stale", "stale_accepted"}}, "cross": {"ok", "problems"} (also in "problems"), "n_files",
    "n_files_ok" (files without a problem), "n_problems"}. Stale producers are in "stale" and in the "stale" of the
    files only, never in a problem or a count. A reason out of form in ``section`` is a ValueError."""
    tc = _tcachelist()
    t_order, d_order = list(t_order), list(d_order)
    entries = tc.t_entries({"t_order": t_order, "d_order": d_order, "generation": generation}, stage=stage)
    reasons = xrun.stale_reasons_of(section)
    records = {g: _get(section, tc.gen_key(g, generation)) for g in tc.RECORD_GROUPS}
    problems = [f"{e.key}: record missing" for e in entries
                if e.form == "log_key" and not _get(section, *e.key.split(".")[1:])]
    for k, order in (("T_order", t_order), ("D", d_order)):
        if _get(section, "t_sets", k) != order:
            problems.append(f"phase2.t_sets: {k} differs from the order verified")
    files: Dict[str, dict] = {}
    cross: List[str] = []
    fp_t: Dict[str, List[float]] = {}
    fp_d: Dict[str, List[float]] = {}

    def listed(sid, recs, geom):
        """The listed files of one scene, each against the record of its group in ``recs``: ({kind: cache}, geometry),
        or None without a cross check."""
        c: Dict[str, Optional[_Cache]] = {}
        for g, record in recs.items():
            named = _get(record, "scene"), _get(record, "generation")
            if record and named != (sid, generation):  # a record that is missing is a problem already
                problems.append(f"{sid}: the {g} record is that of scene {named[0]!r}, generation {named[1]!r}")
        record_of = {kind: record for g, record in recs.items() for kind in tc.GROUP_KINDS[g]}
        for e in entries:
            if e.form == "file" and e.scene == sid:  # the geometry comes first in T_SCENE_KINDS
                files[e.path], c[e.kind], geom = _verify_file(e, reader, record_of[e.kind], geom, current_modules,
                                                              reasons)
                problems.extend(f"{e.path}: {x}" for x in files[e.path]["problems"])
        if None in c.values():
            cross.append(f"{sid}: not cross-checked (a cache of the scene failed its checks)")
            return None
        return c, geom

    def checked(what, check, *args):
        found: List[str] = []
        try:
            check(found, *args)
        except Exception as ex:  # a recomputation that cannot run is a finding of the verifier
            found.append(f"recomputation failed: {type(ex).__name__}: {ex}")
        cross.extend(f"{what}: {x}" for x in found)

    t_groups = [g for g in tc.STAGE_GROUPS[stage] if tc.GROUP_KINDS[g] and g != "d_cells"]
    for sid in t_order:
        recs = {g: _get(records[g], sid) for g in t_groups}
        got = listed(sid, recs, None)
        if got is not None:
            fp_t[sid] = got[0]["geometry"][0]["footprint"].tolist()
            checked(sid, _t_cross, sid, *got, recs["pass_t"], item8_t.get(sid),
                    _get(records["t_item8_completion"], sid), generation)
            learned = {g: r for g, r in recs.items() if g != "pass_t"}
            if learned:  # none at t-pass
                checked(sid, _infer_cross, *got, learned)
    for sid in d_order:
        record, inputs, geom = _get(records["d_cells"], sid), None, None
        try:
            inputs = _d_inputs(d_reader, sid)
            geom = xp1cache.geometry_from_cache(*inputs[1]["geometry"])
            fp_d[sid] = inputs[1]["geometry"][0]["footprint"].tolist()
        except Exception as ex:
            cross.append(f"{sid}: the sealed phase-1 inputs cannot be read ({type(ex).__name__})")
        got = listed(sid, {"d_cells": record}, geom)
        if got is not None:
            checked(sid, _d_cross, *got, *inputs, record)
    if len(fp_t) == len(t_order) and len(fp_d) == len(d_order):
        checked("phase2.locations", _locations_cross, fp_d, fp_t, _get(section, "locations"))
    else:
        cross.append("phase2.locations: not compared (a scene failed its checks)")
    problems += cross
    stale = sorted({m for st in files.values() for m in st["stale"]})
    return {"ok": not problems and not stale, "problems": problems, "stale": stale, "files": files,
            "cross": {"ok": not cross, "problems": cross}, "n_files": len(files),
            "n_files_ok": sum(st["ok"] for st in files.values()), "n_problems": len(problems)}


# ------------------------------------------------------------------ the phase-2 exit checklist (plan section 7)

#: (text of the plan, the record kinds or keys of section 20.6 and of the g0x section that hold it); no record is named
#: where a later round (R5 to R8) defines it or the item is a DEVIATIONS.md entry
CHECKLIST: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Entries 30 to 35 appended before streaming; the code-complete gate report cited by the guard.", ("guard_open",)),
    ("For every streaming sitting: the list swapped in by rename, the fresh list check and the T dry run passed, with "
     "the time, the SHA-256 of the link-free fresh.json, the comparison result and the dry-run exit code.", ()),
    ("T complete or fixed: size, order, replacements with reasons, C-X3 scenes, any C-X2 cut record, no hold.",
     ("p2_preconditions", "t_sets", "stop", "release")),
    ("G0-X items 2 to 8 for every T scene; item 8 completion with V1 only.", ("g0x.scenes", "t_item8_completion")),
    ("p2_preconditions (with a passing G0-X item 1 record, QO7), t_sets and locations; timing subset = first 10 of T.",
     ("p2_preconditions", "t_sets", "locations")),
    ("Every label-free T cache and every D fine-cell cache verified (cache_hashes) and sealed before the G0-X labels "
     "record (timestamps).", ("t_verification", "t_read_only", "g0x.labels.public")),
    ("Entry 36 appended before P2-25; the access-time records and the attestation of P2-24.", ()),
    ("G0-X items 10 to 14 on T passed (item 13 share stated); the labels record write-once, its label file bound to "
     "item 9.", ("g0x.labels.public",)),
    ("The raster check of P2-26; entry 37 appended before guard_open.", ("t_raster_check", "guard_open")),
    ("The guard record: conditions, gate report, outcome scripts, labels record SHA-256, approval time; no [TM] or "
     "[TL] record older than it.", ("guard_open",)),
    ("T label store totals and label error counts equal the G0-X labels record; the store sealed; no label count in a "
     "score cache.", ()),
    ("Item 15 and secondary 13 records.", ()),
    ("Gate V passed (or its stop and fix chain recorded); the time from which outcome data were seen.", ()),
    ("E1 category, G3, H1, every design at every alpha, design (d) feasibility; thresholds.json written once with its "
     "SHA-256 in the designs record.", ()),
    ("Table I at alpha 0.05 (and 0.02, 0.10), C4 record, FP at r*, r = 0.60, AP_pt, official F1 rows 2, 3, 9.", ()),
    ("H1 to H5 with unadjusted and Holm-adjusted p-values; K2 and K3 decisions; headline conditions.", ()),
    ("Timing session complete: 13 rows x 10 scenes x 5 repeats, environment record (machine, build, pins), round "
     "loads; timed-output checks passed; the thresholds SHA-256 matched; E2 level, K1, G5.", ()),
    ("Exploratory 3 and GFLOPs; timing records verified; the end of the update pause recorded (QE5).", ()),
    ("Secondary 1 to 13 and exploratory 1 and 2 with CIs.", ()),
    ("Results report with every number traced; the wording flags of s13 items 1 to 10; the reporting duties (s0.2, "
     "s8.12, C-X3 count); figure data free of imagery (C8); results/xview3/ sealed.", ()),
    ("verify --stage all passed; no open hold; gate report fresh; every t_rerun and every T re-stream recorded with "
     "its trigger and approval.", ("t_verification", "t_rerun", "t_raster_check", "stop", "release")),
    ("Every phase-2 DEVIATIONS entry states its data state; entry 38 appended; the author's exit approval and T "
     "raster decision recorded.", ()),
)


def checklist_skeleton() -> List[dict]:
    """A new list of the 22 exit items, {"item", "text", "records", "status"}, none evaluated yet (R8 fills it)."""
    return [{"item": i, "text": text, "records": list(records), "status": "not_evaluated"}
            for i, (text, records) in enumerate(CHECKLIST, start=1)]
