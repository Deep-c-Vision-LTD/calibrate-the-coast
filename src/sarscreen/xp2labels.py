"""The T label store (code round R6a of xview3_dev/PHASE2_PLAN.md, P2-08; QA2, QA4, DEC27; rule version 4.0 section
0.3; contract: INTERFACES.md section 20.29).

The only module that writes or reads cache/xview3_tlabels/open_<first 12 hex digits of the gate report>/<scene>/
labels.npz, one folder per opening of the guard. Every public function starts with xguard.require_token, before any file
call. The rows, the label errors of section 2.1 and the counts come from the functions that made the label caches of D
(xp1cache.scene_label_rows, xp1cache.labels_cache), so D and T have one layout and one reader
(xp1cache.labels_from_cache).

It writes no log record and no supersede, stale_reason, t_verification or t_rerun event: any of these after the T seal
makes the seal incomplete, and the guard would refuse every later run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import rule_v3, xg0x, xguard, xp1cache, xp2run, xphase1, xrun
from .xtypes import SceneGeometry, SceneLabels, ValidityGrid

#: the record kinds; each record lies in the phase2 section under (kind, SHA-256 of the gate report)
STORE, SEAL = "t_labels", "t_labels_read_only"
#: the A7 producers of a T label cache: those of the D label caches, this module, and the script that decodes the scene
#: and hands it over with the sealed geometry and validity
P2_LABEL_PRODUCERS: Tuple[str, ...] = xrun.PRODUCERS + ("src/sarscreen/xp2labels.py", "scripts/x_tlabels.py")
#: the token fields that say to which T caches and labels record a store belongs: a new opening without a re-run of T
#: changes none of them
BINDING: Tuple[str, ...] = ("generation", "t_read_only_index", "t_cache_hashes_sha256", "labels_record_sha256")


class TLabels(NamedTuple):
    """What ``load_t_labels`` returns."""

    caches: Dict[str, Tuple[Dict[str, np.ndarray], dict]]  # {scene: (arrays, meta) of labels.npz} in T order
    files: Dict[str, str]  # {name: SHA-256}
    seal_sha256: Optional[str]  # x_cachelist.record_sha256 of the SEAL record; None with sealed=False
    opening: str  # the gate report SHA-256 of the opening that made the store


def _cachelist():
    xrun._scripts()  # puts the scripts folder on sys.path
    import x_cachelist  # noqa: E402
    return x_cachelist


def _label_name(opening: str, scene: str) -> str:
    """The project-relative name of the labels.npz of a scene in the store of an opening."""
    return f"{xrun.TLABEL_ROOT_REL}/open_{opening[:12]}/{scene}/labels.npz"


def _label_path(opening: str, scene: str) -> Path:
    return xp2run.t_label_root() / f"open_{opening[:12]}" / scene / "labels.npz"


def binding(token) -> dict:
    """{field: value} of BINDING from the token."""
    xguard.require_token(token, "the binding of the T label store")
    return {f: getattr(token, f) for f in BINDING}


def store_root(token) -> Path:
    """The folder of the store that this opening makes: cache/xview3_tlabels/open_<first 12 hex digits of the gate
    report SHA-256 of the token>."""
    xguard.require_token(token, "the folder of the T label store")
    return xp2run.t_label_root() / f"open_{token.gate_report_sha256[:12]}"


# ------------------------------------------------------------------ making


def t_label_cache(token, df, scene: str, geom: SceneGeometry, dec, validity: ValidityGrid
                  ) -> Tuple[SceneLabels, Dict[str, np.ndarray], dict]:
    """(labels, arrays, meta) of one T scene: every row of the scene in ``df`` (xlabels.read_label_file). ``dec``: the
    decoded scene, for the label error 3; ``geom`` and ``validity``: rebuilt from the SEALED caches, so the unit index
    of a label is that of the sealed score grids. A cache that fails xphase1.check_cache is a ValueError."""
    xguard.require_token(token, "the labels of a T scene")
    labels = xp1cache.scene_label_rows(df, scene, geom, dec, validity)
    arrays, meta = xp1cache.labels_cache(geom, labels, validity.unit_mask)
    problems = xphase1.check_cache("labels", arrays, meta, geom)
    if problems:
        raise ValueError(f"the label cache of {scene} fails its check ({'; '.join(problems)})")
    return labels, arrays, meta


def _flat(node, name: str = "") -> Iterator[Tuple[str, object]]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _flat(v, f"{name}.{k}" if name else str(k))
    else:
        yield name, node


def check_against_g0x(token, labels: Sequence[SceneLabels], geoms: Sequence[SceneGeometry],
                      labels_record: Mapping[str, object]) -> List[str]:
    """Differences between the labels of all T scenes and the public labels record of G0-X ([] = equal): its two results
    that never stop, item 12 (the label errors) and item 14 (the ships near a cell border), computed again as x_g0x.py
    did. Together they hold, per scene and over T, the rows, every label error code, the ships and the ships near a cell
    border; items 10 and 11 are facts of the file, which its SHA-256 binds. A text names the item, the scene, the field
    and both totals, never a position."""
    xguard.require_token(token, "the comparison of the T labels with G0-X")
    errors, missing = xg0x.item12_label_errors(labels, [rule_v3.T_SPLIT] * len(labels)), "nothing"
    out = []
    for r in (errors, xg0x.item14_cell_border(labels, geoms)):
        now = dict(_flat(r.to_dict()["details"]))
        logged = dict(_flat((xphase1.g0x_item(labels_record, r.item) or {}).get("details") or {}))
        out += [f"item {r.item} {k}: logged {logged.get(k, missing)}, now {now.get(k, missing)}"
                for k in sorted({*now, *logged}) if logged.get(k, missing) != now.get(k, missing)]
    return out


def write_t_labels(token, built: Mapping[str, Tuple[Mapping[str, np.ndarray], Mapping[str, object]]]
                   ) -> Dict[str, dict]:
    """Write labels.npz of every scene of ``built``, {scene: (arrays, meta)} in T order, into ``store_root(token)``
    (write-once; a file that an ended run left is accepted only with the same bytes). Returns {name: {"sha256",
    "bytes"}}."""
    xguard.require_token(token, "the T label store")
    gate = token.gate_report_sha256
    made_by = xrun.provenance("labels", gate_report_sha256=gate, files=P2_LABEL_PRODUCERS)
    out = {}
    for scene, (arrays, meta) in built.items():
        name = _label_name(gate, scene)
        done = xrun.write_cache_npz(_label_path(gate, scene), arrays, meta, provenance=made_by, record_name=name,
                                    identical_ok=True)
        out[name] = {"sha256": done["sha256"], "bytes": done["bytes"]}
    return out


# ------------------------------------------------------------------ reading


def _sha256(path: Path) -> Optional[str]:
    """The SHA-256 of a regular file; None for a missing or unreadable one and for any other entry."""
    try:
        return _cachelist().sha256_file(path)
    except (OSError, ValueError):
        return None


def load_t_labels(token, section: Mapping[str, object], *, sealed: bool = True) -> TLabels:
    """THE reader of the store. ``section``: the phase2 section (Phase2Log.read()). Of the t_labels records whose
    BINDING fields equal those of the token it takes that of this opening, else the newest one (greatest utc; the log is
    written with sorted keys, so its order says nothing): a later opening may use the store of an earlier one, and has
    its own only when no earlier one was accepted. Then, in this order: no such record, no seal, a changed producer
    (each a RunRefused that names the command to give), a missing or changed file (the RunStop t_labels_changed). The
    producers are those of the record: the provenance in a file is taken when it is written.
    ``sealed=False`` is for x_tlabels.py seal-labels alone: the record of this very opening, without its seal."""
    xguard.require_token(token, "the T labels")
    gate, want = token.gate_report_sha256, binding(token)
    found = [(g == gate, r["utc"], g) for g, r in (section.get(STORE) or {}).items()
             if (sealed or g == gate) and {f: r.get(f) for f in BINDING} == want]
    if not found:
        raise xrun.RunRefused(("no T label store belongs to these T caches and this labels record" if sealed else
                               "this opening has made no T label store") + ": run x_tlabels.py labels-t")
    opening = max(found)[2]
    rec, seal = section[STORE][opening], (section.get(SEAL) or {}).get(opening)
    head = f"the T label store of the opening {opening[:12]}"
    if sealed and seal is None:
        raise xrun.RunRefused(f"{head} has no seal: run x_tlabels.py " + (
            "seal-labels" if opening == gate else "labels-t (a later opening seals no store of an earlier one)"))
    stale = xrun.stale_modules(rec["producer_hashes"])
    if stale:
        raise xrun.RunRefused(f"{', '.join(stale)} changed since {head} was made: run x_tlabels.py labels-t")
    paths = {_label_name(opening, s): _label_path(opening, s) for s in rec["t_order"]}
    files = {n: rec["caches"][n]["sha256"] for n in paths}
    changed = [n for n, p in paths.items() if _sha256(p) != files[n]]
    if changed:
        raise xrun.RunStop(f"{len(changed)} file(s) of {head} are missing or changed ({'; '.join(changed[:6])}): stop "
                           f"and ask the author", record_fields={"reason": "t_labels_changed", "files": changed})
    return TLabels(caches={s: xrun.read_cache_npz(_label_path(opening, s)) for s in rec["t_order"]}, files=files,
                   seal_sha256=_cachelist().record_sha256(seal) if sealed else None, opening=opening)
