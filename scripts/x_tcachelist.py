"""Names of the phase-2 T caches and the check of their seal (code rounds R4a and R5 of xview3_dev/PHASE2_PLAN.md).

Rule version 4.0, sections 15 and 16, and the author decisions on the R4 design (DEC22, 15 Dec 2026), items 4, 7
and 12, with the resolutions C7, C9 and C10 of the R4 design critique, and on the R5 design (DEC25, 16 Dec 2026),
item 3 (e): the one place that names the phase-2 cache roots and their generations, the one seal stage, and the one
implementation of the T seal re-hash that the label tool (``x_g0x.py labels --split public``), the outcome guard
(``sarscreen.xguard``) and the phase-2 driver (``x_phase2.py``) all call. Names and fields: INTERFACES.md section 20
(20.2, 20.4, 20.7, 20.15 and 20.16).

Standard library plus scripts/x_cachelist.py only (no numpy, no sarscreen), so the label tool and the downloader
side can import it without the scientific packages; src/sarscreen modules import it at call time. No entry point.
Paths are project-relative POSIX names; a record is named by its dotted key in the "phase2" section of the T log
(PHASE2_LOG, rule section 12).

Roots and generations: T_CACHE_ROOT (cache/xview3_t) and DCELLS_ROOT (cache/xview3_dcells) take generations; a
re-run after a code fix (DEC22 items 3 and 4) rebuilds generation k >= 1 of both as one unit, at
cache/xview3_t_gen<k> and cache/xview3_dcells_gen<k>, verified and sealed together. TLABEL_ROOT and RESULTS_ROOT
have no generations.

  T scene caches   <T root of k>/<scene>/<kind>.npz       for kind in STAGE_KINDS[stage]: the ten T_SCENE_KINDS of
                   pass-t, and at t-scores the four T_INFER_KINDS too (scls-t, detect-t and sdet-t, code round R5)
  D fine cells     <D-cells root of k>/<scene>/<kind>.npz  for kind in D_CELL_KINDS
  records          phase2.t_sets, phase2.locations, and phase2.<group of k>.<scene> for group in STAGE_GROUPS[stage]
                   (d_cells: the D scenes, the others: the T scenes); GROUP_KINDS names the caches of each group

The cache_hashes block of a passing t_verification event (written by x_phase2.py verify, R4b):

  {"list_id": T_LIST_ID,
   "args": {"t_order": [T, T order], "d_order": [D, phase-1 D order], "generation": k},
   "files": {<name>: <sha256_file>}, "folders": {<root>: {"n_files", "sha256"}}, "records": {<key>: <sha256>}}

  t_entries(args, stage)     the list of a block (files, the two generation roots as folders, the records)
  latest_t_verification(sec) (index in the phase2 "events", record) of the last t_verification, or None
  latest_t_read_only(sec)    the same for t_read_only (x_phase2.py seal-t)
  t_seal_problems(project, sec, t_order=..., d_order=...)
                             [] when the latest t_read_only names an earlier t_verification of stage SEAL_STAGE
                             ("t-scores") that is complete over the T order and the D order, both of the newest
                             generation (the highest one a t_rerun opened), and every listed file, folder and record
                             still has its hash and no write bit; otherwise the problems
  fix_ref_problems(...)      DEC22 item 12: a re-run cites a stale_reason record or a DEVIATIONS entry that
                             postdates the sealed generation it replaces

Test rail: while a test runs (PYTEST_CURRENT_TEST set) t_seal_problems refuses a ``project`` in the project folder
(x_cachelist's rule, string comparison) before any file-system call.
"""

from __future__ import annotations

import os
import re
import stat
import sys
from pathlib import Path
from types import MappingProxyType
from typing import List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x_cachelist  # noqa: E402

T_CACHE_ROOT = "cache/xview3_t"
DCELLS_ROOT = "cache/xview3_dcells"
TLABEL_ROOT = "cache/xview3_tlabels"
RESULTS_ROOT = "results/xview3"
GENERATION_BASES = (T_CACHE_ROOT, DCELLS_ROOT)
PHASE2_LOG = "logs/x_phase2_checks.json"  # rule section 12: the G0-X log of T (rule_v3.G0X_LOG["T"])
PHASE2_SECTION = "phase2"

SEAL_STAGE = "t-scores"  # DEC22 item 7: the final label-free stage; the labels binding and the guard need it
T_STAGES = ("t-pass", "t-scores")
T_LIST_ID = "x_tcachelist 2 (code round R5, rule version 4.0)"
T_ARGS_FIELDS = ("t_order", "d_order", "generation")
T_SCENE_KINDS = ("geometry", "validity", "landmask", "official", "groups", "bmax", "cfar_cells", "cfar_cells_400",
                 "cfar_cells_160", "sea")
T_INFER_KINDS = ("scls", "det800", "det896", "sdet")  # the learned kinds of R5 (xp2run.INFER_KINDS)
D_CELL_KINDS = ("cfar_cells_400", "cfar_cells_160")
#: per-scene write-once record groups, one per generation, and the cache kinds that a record of each group names
RECORD_GROUPS = ("pass_t", "t_item8_completion", "d_cells", "scls_t", "det_t", "sdet_t")
GROUP_KINDS = MappingProxyType({"pass_t": T_SCENE_KINDS, "t_item8_completion": (), "d_cells": D_CELL_KINDS,
                                "scls_t": ("scls",), "det_t": ("det800", "det896"), "sdet_t": ("sdet",)})
STAGE_GROUPS = MappingProxyType({"t-pass": ("pass_t", "t_item8_completion", "d_cells"), "t-scores": RECORD_GROUPS})
#: the T scene kinds of a stage, in the order of its groups (the D fine cells are kinds of D scenes)
STAGE_KINDS = MappingProxyType({stage: tuple(kind for group in groups if group != "d_cells"
                                             for kind in GROUP_KINDS[group])
                                for stage, groups in STAGE_GROUPS.items()})
GLOBAL_RECORDS = ("t_sets", "locations")  # write-once records that no generation replaces
VERIFICATION_KIND = "t_verification"
READ_ONLY_KIND = "t_read_only"
RERUN_KIND = "t_rerun"
ROUND = "R5"
NO_SEAL = "no t_read_only record in the phase2 section (x_phase2.py verify --stage t-scores, then seal-t)"
FIX_KINDS = ("stale_reason", "deviations")
MAX_REASONS = 5
LATER_KINDS = ("supersede", "stale_reason", RERUN_KIND, VERIFICATION_KIND)  # spoil a verification they follow
_FIX_RE = re.compile(r"^(stale_reason|deviations):([0-9]+)$")
_ENTRY_RE = re.compile(r"^\*\*(\d+)\.")  # a numbered DEVIATIONS.md entry (the rule of sarscreen.xexit)
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


# ------------------------------------------------------------------ names


def _generation(k) -> int:
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError(f"a generation is an integer, got {type(k).__name__}")
    if k < 0:
        raise ValueError(f"a generation is 0 or more, got {k}")
    return k


def gen_rel(base: str, k: int = 0) -> str:
    """The root of generation ``k`` of a base in GENERATION_BASES: the base for 0, "<base>_gen<k>" from 1."""
    k = _generation(k)
    if base not in GENERATION_BASES:
        raise ValueError(f"{base!r} takes no generations (only {list(GENERATION_BASES)})")
    return base if k == 0 else f"{base}_gen{k}"


def t_root_rel(k: int = 0) -> str:
    return gen_rel(T_CACHE_ROOT, k)


def dcells_root_rel(k: int = 0) -> str:
    return gen_rel(DCELLS_ROOT, k)


def gen_key(group: str, k: int = 0) -> str:
    """The phase2 key of a per-scene record group for generation ``k``: the group for 0, "<group>_gen<k>" from 1."""
    k = _generation(k)
    if group not in RECORD_GROUPS:
        raise ValueError(f"{group!r} is not a per-scene record group ({list(RECORD_GROUPS)})")
    return group if k == 0 else f"{group}_gen{k}"


def t_cache_path(scene: str, kind: str, generation: int = 0) -> str:
    if kind not in T_SCENE_KINDS + T_INFER_KINDS:
        raise ValueError(f"unknown T cache kind {kind!r}")
    return f"{t_root_rel(generation)}/{x_cachelist._check_id(scene, 'scene ID')}/{kind}.npz"


def d_cells_path(scene: str, kind: str, generation: int = 0) -> str:
    if kind not in D_CELL_KINDS:
        raise ValueError(f"unknown D fine-cell cache kind {kind!r}")
    return f"{dcells_root_rel(generation)}/{x_cachelist._check_id(scene, 'scene ID')}/{kind}.npz"


def record_key(group: str, k: int, scene: str) -> str:
    """Dotted key of a per-scene record: "phase2.<gen_key(group, k)>.<scene>"."""
    return f"{PHASE2_SECTION}.{gen_key(group, k)}.{x_cachelist._check_id(scene, 'scene ID')}"


def _check_order(order, what: str) -> Tuple[str, ...]:
    if isinstance(order, (str, bytes)) or not isinstance(order, (list, tuple)):
        raise TypeError(f"{what} is a list of scene IDs")
    ids = tuple(x_cachelist._check_id(s, "scene ID") for s in order)
    if not ids:
        raise ValueError(f"{what} is empty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{what} lists a scene more than once")
    return ids


def _check_orders(t_order, d_order) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    t, d = _check_order(t_order, "the T order"), _check_order(d_order, "the D order")
    both = sorted(set(t) & set(d))
    if both:
        raise ValueError(f"T and D share scene(s) {both[:3]}")
    return t, d


def t_entries(args, *, stage: str = SEAL_STAGE) -> Tuple[x_cachelist.CacheEntry, ...]:
    """The list of a T cache_hashes block for its list arguments (exactly T_ARGS_FIELDS): the STAGE_KINDS[stage]
    files of each T scene (T order), the D_CELL_KINDS files of each D scene (D order), the two generation roots as
    folders, then the records (GLOBAL_RECORDS, then each group of STAGE_GROUPS[stage]: d_cells of each D scene, the
    others of each T scene, of the generation). TypeError or ValueError for arguments out of form."""
    if stage not in STAGE_KINDS:
        raise ValueError(f"stage must be one of {list(STAGE_KINDS)}")
    if not isinstance(args, Mapping):
        raise TypeError("the list arguments are a JSON object")
    if set(args) != set(T_ARGS_FIELDS):
        raise ValueError(f"the list arguments have exactly the fields {list(T_ARGS_FIELDS)}")
    t, d = _check_orders(args["t_order"], args["d_order"])
    k = _generation(args["generation"])
    entry = x_cachelist.CacheEntry
    out: List[x_cachelist.CacheEntry] = []
    for s in t:
        out += [entry(t_cache_path(s, kind, k), kind, "scene", s, "file", None, stage, ROUND)
                for kind in STAGE_KINDS[stage]]
    for s in d:
        out += [entry(d_cells_path(s, kind, k), kind, "scene", s, "file", None, stage, ROUND) for kind in D_CELL_KINDS]
    out += [entry(t_root_rel(k), "t_cache_root", "global", None, "folder", None, stage, ROUND),
            entry(dcells_root_rel(k), "d_cells_root", "global", None, "folder", None, stage, ROUND)]
    out += [entry(PHASE2_LOG, name, "global", None, "log_key", f"{PHASE2_SECTION}.{name}", stage, ROUND)
            for name in GLOBAL_RECORDS]
    for group in STAGE_GROUPS[stage]:
        out += [entry(PHASE2_LOG, group, "scene", s, "log_key", record_key(group, k, s), stage, ROUND)
                for s in (d if group == "d_cells" else t)]
    return tuple(out)


# ------------------------------------------------------------------ readers


def _latest(section, kind: str, stage: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    ev = x_cachelist._events(section)
    for i in range(len(ev or []) - 1, -1, -1):
        e = ev[i]
        if isinstance(e, Mapping) and e.get("kind") == kind and (stage is None or e.get("stage") == stage):
            return i, dict(e)
    return None


def latest_t_verification(section, stage: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    """(index in the phase2 "events", record) of the last t_verification event (of ``stage`` when given), passing
    or not; None if there is none or the section or its events are not in the expected form."""
    return _latest(section, VERIFICATION_KIND, stage)


def latest_t_read_only(section) -> Optional[Tuple[int, dict]]:
    """(index in the phase2 "events", record) of the last t_read_only event, or None."""
    return _latest(section, READ_ONLY_KIND)


def phase2_open_holds(section) -> List[int]:
    """The indices of the open driver holds of the phase2 section (stop events no later release names)."""
    return x_cachelist._open_holds(x_cachelist._events(section) or [])


# ------------------------------------------------------------------ the seal check


def _same_int(value, k: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == k


def _utc_ok(value) -> bool:
    return isinstance(value, str) and bool(_UTC_RE.match(value))


def _resolve(section: Mapping, key: str):
    node = section
    for part in key.split(".")[1:]:
        node = node.get(part) if isinstance(node, Mapping) else None
    return node


def _generation_reasons(ev: list, vi: int, k: int) -> List[str]:
    """Why generation ``k`` is not the newest one: every t_rerun event before the verification at ``vi`` opened the
    generation it names (1 or more), so k is the highest of them (0 without one). Once a t_rerun has opened another
    generation, a new verification and seal of an earlier one is no T seal; a t_rerun after the verification spoils
    it in any case (LATER_KINDS)."""
    opened = [(i, e.get("generation")) for i, e in enumerate(ev[:vi])
              if isinstance(e, Mapping) and e.get("kind") == RERUN_KIND]
    bad = [i for i, g in opened if not isinstance(g, int) or isinstance(g, bool) or g < 1]
    if bad:
        return [f"the t_rerun record at phase2 event {bad[0]} names no generation 1 or more"]
    out = []
    if k >= 1 and k not in [g for _, g in opened]:
        out.append(f"generation {k} has no earlier t_rerun record")
    newer = [i for i, g in opened if g > k]
    if newer:
        out.append(f"generation {k} is replaced by the t_rerun at phase2 event {newer[-1]}")
    return out


def _seal_reasons(section: Mapping, ev: list, r_index: int, ro: Mapping, t: Tuple[str, ...], d: Tuple[str, ...]
                  ) -> Tuple[List[str], Tuple[x_cachelist.CacheEntry, ...], Optional[Mapping]]:
    """Why the seal at ``r_index`` is not complete ([] if it is), the entries of its list and its block."""
    ref = ro.get("verification")
    vi = ref.get("index") if isinstance(ref, Mapping) else None
    if not (isinstance(vi, int) and not isinstance(vi, bool) and 0 <= vi < r_index and isinstance(ev[vi], Mapping)
            and ev[vi].get("kind") == VERIFICATION_KIND):
        return ["the t_read_only record names no earlier t_verification record (verification.index)"], (), None
    v = ev[vi]
    out: List[str] = []
    entries: Tuple[x_cachelist.CacheEntry, ...] = ()
    if ref.get("utc") != v.get("utc") or ref.get("gate_report_sha256") != v.get("gate_report_sha256"):
        out.append(f"the t_read_only record does not match phase2 event {vi} (verification utc or gate report)")
    if v.get("ok") is not True:
        out.append("ok is not true")
    if not _same_int(v.get("n_problems"), 0):
        out.append("n_problems is not 0")
    if v.get("stage") != SEAL_STAGE:
        out.append(f"stage is {v.get('stage')!r}, not the seal stage {SEAL_STAGE!r}")
    block = v.get(x_cachelist.CACHE_HASHES_KEY)
    if not isinstance(block, Mapping):
        out.append("no cache_hashes block")
        block = None
    elif block.get("list_id") != T_LIST_ID:
        out.append("cache_hashes names another cache list (its list_id is not the T_LIST_ID of this code)")
    else:
        try:
            entries = t_entries(block.get("args"), stage=SEAL_STAGE)
        except (TypeError, ValueError) as e:
            out.append(f"the list arguments are not valid ({e})")
        else:
            args = block["args"]
            if tuple(args["t_order"]) != t:
                out.append("args.t_order differs from the T order")
            if tuple(args["d_order"]) != d:
                out.append("args.d_order differs from the D order")
            k = args["generation"]
            if not (_same_int(v.get("generation"), k) and _same_int(ro.get("generation"), k)):
                out.append("the generations of the verification, its list arguments and the t_read_only record differ")
            out += _generation_reasons(ev, vi, k)
            out += x_cachelist._hash_reasons(entries, block)
            files, want = ro.get("files"), block.get("files")
            want = want if isinstance(want, Mapping) else {}
            if not (isinstance(files, Mapping) and set(files) == set(want)
                    and all(isinstance(files[n], Mapping) and files[n].get("sha256") == want[n] for n in want)):
                out.append("the t_read_only record does not seal exactly the verified files with their SHA-256 values")
    v_utc = v.get("utc")
    if not _utc_ok(v_utc):
        out.append("the verification record has no time (utc)")
    elif not _utc_ok(ro.get("utc")) or v_utc > ro["utc"]:
        out.append("the seal has no time, or the verification is later than it (utc)")
    holds = x_cachelist._open_holds(ev)
    if holds:
        out.append(f"{len(holds)} open driver hold(s) in the phase2 section (first: phase2 event {holds[0]})")
    for kind in LATER_KINDS:
        later = [i for i, e in enumerate(ev) if i > vi and isinstance(e, Mapping) and e.get("kind") == kind]
        if later:
            out.append(f"a {kind} record follows it (phase2 event {later[0]})")
    reruns = section.get("reruns")
    if reruns is not None and not isinstance(reruns, (list, tuple)):
        out.append("the reruns of the phase2 section are not a list")
    elif _utc_ok(v_utc):
        late = [r for r in reruns or [] if not (isinstance(r, Mapping) and _utc_ok(r.get("utc")) and r["utc"] < v_utc)]
        if late:
            out.append(f"{len(late)} write-once record(s) re-run at or after it (reruns of the phase2 section)")
    return out, entries, block


def _tree_writable(top: Path) -> bool:
    """Whether a folder, or any folder or file under it (.DS_Store skipped; links never followed), has a write bit."""
    if os.lstat(top).st_mode & x_cachelist.WRITE_BITS:
        return True
    with os.scandir(top) as it:
        children = sorted(it, key=lambda e: e.name)
    for c in children:
        if c.name in x_cachelist.SKIPPED_NAMES:
            continue
        mode = os.lstat(c.path).st_mode
        if mode & x_cachelist.WRITE_BITS:
            return True
        if stat.S_ISDIR(mode) and _tree_writable(Path(c.path)):
            return True
    return False


def _rehash_problems(section: Mapping, project, entries: Sequence[x_cachelist.CacheEntry], block: Mapping,
                     r_index: int) -> List[str]:
    root = Path(os.fspath(project))
    differ: List[str] = []
    missing: List[str] = []
    writable: List[str] = []
    for e in entries:
        if e.form == "log_key":
            value = _resolve(section, e.key)
            if value is None:
                missing.append(e.key)
                continue
            try:
                same = x_cachelist.record_sha256(value) == block["records"][e.key]
            except (TypeError, ValueError):
                same = False
            if not same:
                differ.append(e.key)
            continue
        p = root.joinpath(*e.path.split("/"))
        try:
            if e.form == "folder":
                got = x_cachelist.folder_digest(p)
                want = block["folders"][e.path]
                same = got == (want["n_files"], want["sha256"])
                open_bits = _tree_writable(p)
            else:
                mode = os.lstat(p).st_mode
                same = x_cachelist.sha256_file(p) == block["files"][e.path]
                open_bits = bool(mode & x_cachelist.WRITE_BITS)
        except (OSError, ValueError):
            missing.append(e.path)
            continue
        if not same:
            differ.append(e.path)
        if open_bits:
            writable.append(e.path)
    out = []
    if differ:
        out.append(f"{len(differ)} listed T cache(s) differ from the sealed verification (first: {differ[0]})")
    if missing:
        out.append(f"{len(missing)} listed T cache(s) missing or not regular files (first: {missing[0]})")
    if writable:
        out.append(f"{len(writable)} listed T cache(s) still writable although sealed at phase2 event {r_index} "
                   f"(first: {writable[0]})")
    return out


def t_seal_problems(project, phase2_section, *, t_order: Sequence[str], d_order: Sequence[str],
                    rehash: bool = True) -> List[str]:
    """The T seal check of DEC22 item 7, [] when it holds. ``phase2_section`` is the phase2 section of the T log,
    ``project`` the folder the listed names are relative to, ``t_order`` the accepted T scenes in T order and
    ``d_order`` the phase-1 D order. In this order:

    (0) while a test runs, a ``project`` in the project folder raises RealProjectRefused before any file-system
        call; an invalid T or D order (a string, empty, a repeated or unsafe ID, a scene in both) raises TypeError
        or ValueError;
    (1) [NO_SEAL] when the section has no t_read_only event;
    (2) one problem "the T seal (t_read_only at phase2 event R) is incomplete: r1; r2; ..." (at most five
        reasons, then "(and K more)") when the latest t_read_only does not name an earlier t_verification record
        (verification index, utc and gate report) that is ok with n_problems 0 at stage SEAL_STAGE, whose
        cache_hashes block has this T_LIST_ID, valid list arguments equal to the T order and the D order, the
        generation of the verification and of the t_read_only, which is the newest one (the highest generation
        of the t_rerun events before the verification, 0 without one; a t_rerun that names no generation 1 or
        more is a reason too), a hash in the expected form for every listed name and no other, and whose files
        the t_read_only seals with the same SHA-256 values; or when the verification is later than the seal (the
        same second is accepted) or one of them has no time, an open driver hold exists, a supersede,
        stale_reason, t_rerun or t_verification event follows the verification, before or after the seal, or a
        write-once record of the section was re-run at or after it. Nothing is hashed then;
    (3) with ``rehash`` (the default) every listed file under ``project`` hashed again, every listed folder
        digested again and every listed record hashed from the section: "N listed T cache(s) differ from the
        sealed verification (first: NAME)", "N listed T cache(s) missing or not regular files (first: NAME)" and
        "N listed T cache(s) still writable although sealed at phase2 event R (first: NAME)" (a listed file with a
        write bit, or a listed folder with a write bit on itself or on anything under it), NAME the first in list
        order. Without ``rehash`` no file-system call is made."""
    x_cachelist._guard_project(project)
    t, d = _check_orders(t_order, d_order)
    found = latest_t_read_only(phase2_section)
    if found is None:
        return [NO_SEAL]
    r_index, ro = found
    ev = x_cachelist._events(phase2_section) or []
    reasons, entries, block = _seal_reasons(phase2_section, ev, r_index, ro, t, d)
    if reasons:
        more = f" (and {len(reasons) - MAX_REASONS} more)" if len(reasons) > MAX_REASONS else ""
        return [f"the T seal (t_read_only at phase2 event {r_index}) is incomplete: "
                f"{'; '.join(reasons[:MAX_REASONS])}{more}"]
    if not rehash:
        return []
    return _rehash_problems(phase2_section, project, entries, block, r_index)


# ------------------------------------------------------------------ fix references (DEC22 item 12)


def parse_fix_ref(text) -> Tuple[str, int]:
    """("stale_reason", N) for "stale_reason:<N>" or ("deviations", M) for "deviations:<M>"; ValueError otherwise
    (TypeError for a value that is not a string)."""
    if not isinstance(text, str):
        raise TypeError("a fix reference is a string")
    m = _FIX_RE.match(text)
    if not m:
        raise ValueError("a fix reference is stale_reason:<phase2 event index> or deviations:<DEVIATIONS entry "
                         "number> (DEC22 item 12)")
    return m.group(1), int(m.group(2))


def deviation_entry_numbers(text) -> List[int]:
    """The numbers of the entries of DEVIATIONS.md, lines starting "**M." (in file order)."""
    out = []
    for line in str(text).splitlines():
        m = _ENTRY_RE.match(line)
        if m:
            out.append(int(m.group(1)))
    return out


def fix_ref_problems(section, fix, *, sealed_utc: str, deviations_floor: int,
                     deviation_numbers: Sequence[int]) -> List[str]:
    """[] when ``fix`` names a stale_reason event of the phase2 section whose utc is later than ``sealed_utc`` (the
    t_read_only time of the sealed generation it replaces), or a DEVIATIONS entry in ``deviation_numbers`` whose
    number is above ``deviations_floor`` (the deviations_last_entry of that t_read_only); otherwise one problem."""
    if not _utc_ok(sealed_utc):
        raise ValueError("sealed_utc is a UTC time YYYY-MM-DDTHH:MM:SSZ")
    if not isinstance(deviations_floor, int) or isinstance(deviations_floor, bool):
        raise TypeError("deviations_floor is an integer")
    if deviations_floor < 0:
        raise ValueError("deviations_floor is 0 or more")
    try:
        kind, n = parse_fix_ref(fix)
    except (TypeError, ValueError) as e:
        return [str(e)]
    if kind == "stale_reason":
        ev = x_cachelist._events(section) or []
        e = ev[n] if n < len(ev) else None
        if not (isinstance(e, Mapping) and e.get("kind") == "stale_reason"):
            return [f"phase2 event {n} is not a stale_reason record"]
        if not (_utc_ok(e.get("utc")) and e["utc"] > sealed_utc):
            return [f"the stale_reason record at phase2 event {n} does not postdate the sealed generation (sealed at "
                    f"{sealed_utc})"]
        return []
    if n not in set(deviation_numbers):
        return [f"DEVIATIONS.md has no entry {n}"]
    if n <= deviations_floor:
        return [f"DEVIATIONS entry {n} does not postdate the sealed generation (the seal recorded entries up to "
                f"{deviations_floor})"]
    return []
