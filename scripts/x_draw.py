#!/usr/bin/env python
"""Seeded draw of the xView3 scene orders (rule version 4.0, section 1, unchanged since version 3.0;
author decision 2). The draw was run once under the version 3.0 freeze (logs/x_draw.json) and is not
repeated.

The draw, exactly as decided on 7 Dec 2026, run separately for each split with a fresh generator:

    ids = sorted(scene_ids_of_split)            # lexicographic, Python str order
    perm = numpy.random.default_rng(0).permutation(len(ids))
    order = [ids[i] for i in perm]

The draw fixes the two split orders. D, T and the timing subset are not fixed by the draw alone:
D = the first 20 IDs of the validation order that pass G0-X, T = the first 30 IDs of the public
order that pass (cut only under contingent C-X2), timing subset = the first 10 of T in T order,
D1 and D2 = the first and the second 10 of D in D order. A scene that fails G0-X, or is not
received, is replaced by the next unused ID of its split's order, and a replacement keeps its own
position in the order. The output therefore names the first 20 / 30 / 10 IDs of the orders only
as the initial positions ("D_initial", "T_initial", "timing_initial"); the final sets follow from
the orders and the per-scene results with final_sets() (rule section 1, test 11).

Input: the frozen scene manifest xview3_manifest/manifest.json, written by scripts/x_lists.py.
Scene IDs come from the "out=" option of the download lists or, for blocks without it (the lists
of 7 Dec 2026), from the last path component of the link (rule section 1; AMENDMENT_2.md G25).
Only scene IDs enter the draw. Output: a JSON with the full order per split, the initial
positions, the replacement queues (the rest of each order), the numpy and Python versions, the
SHA-256 of the manifest and the rule check.

Guard: the draw runs only after the freeze. The script refuses to run unless ANALYSIS_RULE_v4.sha256
exists in the project folder, lists at least the files in REQUIRED_LISTED (the scene manifest
included), and every listed file matches its SHA-256 (lines starting with '#' and blank lines are
ignored); the version 3.0 record ANALYSIS_RULE_v3.sha256 (V3_REQUIRED_LISTED) must still verify, and
the scene manifest must have the same line in both files (verify_freeze; rule section 15, Integrity).
The manifest read is the listed one: --manifest, if given, must name that same file, and the bytes
read must match its line in the hash file. --check-only runs the guard alone. The draw is
also refused if the manifest does not hold exactly the official split sizes (50 validation, 150
public): G0-X item 1 then says stop and ask the author. --allow-count-mismatch overrides that stop;
under rule section 0.2 using it is a deviation, to be approved by the author and logged in
DEVIATIONS.md (the override is recorded in the output).

    python -I scripts/x_draw.py --check-only
    python -I scripts/x_draw.py [--manifest xview3_manifest/manifest.json] [--out logs/x_draw.json]

Exit codes: 0 done; 2 refused (guard, counts, inputs, output exists); 3 internal error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
HASH_FILE = "ANALYSIS_RULE_v4.sha256"          # the current freeze (rule version 4.0)
V3_HASH_FILE = "ANALYSIS_RULE_v3.sha256"       # the freeze under which logs/x_draw.json was made (kept verifying)
MANIFEST_REL = "xview3_manifest/manifest.json"   # the scene manifest of rule section 1 (frozen)
V3_REQUIRED_LISTED = ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md",
                      "AMENDMENT_2.md", "ANALYSIS_RULE_v3.md", MANIFEST_REL)
REQUIRED_LISTED = ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md",
                   "AMENDMENT_2.md", "ANALYSIS_RULE_v3.md", "AMENDMENT_3.md", "ANALYSIS_RULE_v4.md", MANIFEST_REL)
DRAW_RECORD_REL = "logs/x_draw.json"           # the draw record, made once under version 3.0
DEFAULT_OUT = PROJECT / "logs" / "x_draw.json"

DRAW_SEED = 0
D_SPLIT, D_SIZE = "validation", 20
T_SPLIT, T_SIZE = "public", 30
TIMING_SIZE = 10
D1_SIZE = 10
T_MIN_UNDER_CX2 = 20
EXPECTED_COUNTS = {"validation": 50, "public": 150}

PROCEDURE = ("per split, fresh generator: ids = sorted(scene_ids_of_split); "
             "perm = numpy.random.default_rng(0).permutation(len(ids)); order = [ids[i] for i in perm]")
INITIAL_NOTE = ("initial positions only (the first 20 / 30 / 10 IDs of the orders), before any G0-X result; "
                "D, T, D1, D2 and the timing subset follow from the split orders and the per-scene results "
                "(rule section 1; x_draw.final_sets)")
REPLACEMENT_RULE = ("a scene failing G0-X, or not received, is replaced by the next unused ID of the same split's "
                    "order; a replacement keeps its own position in the order; scenes are streamed and accepted "
                    "strictly in split order (rule section 1)")
CX2_RULE = ("contingent C-X2 (disk): in phase 2 no further T scene is streamed and T = the T scenes accepted so "
            "far, never below 20 (else stop and ask the author); T never grows beyond 30")

_HASH_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(\S.*)$")
_FROZEN_AT_RE = re.compile(r"^#\s*frozen_at_utc:\s*(\S+)")
# a comment line of the v4 hash file that records the SHA-256 of a file: "# <name> (...): <sha256>"
_RECORDED_RE = re.compile(r"^#\s*(?P<name>[^\s:]+)(?:\s.*)?:\s*(?P<sha>[0-9a-fA-F]{64})\s*$")


class DrawRefused(Exception):
    """The guard or an input check refused the draw. The message is safe to print."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_rule_hashes(project: Path = PROJECT, hash_file: str = HASH_FILE,
                       required: tuple = REQUIRED_LISTED) -> dict:
    """Recompute the SHA-256 of every file listed in one frozen hash file (default the current freeze,
    ANALYSIS_RULE_v4.sha256 with REQUIRED_LISTED; the version 3.0 record is checked with
    (V3_HASH_FILE, V3_REQUIRED_LISTED)); raise DrawRefused on any problem. The same checks as
    sarscreen.xroot.verify_rule_hashes. Returns {"hash_file", "hash_file_sha256", "files", "ok",
    "frozen_at_utc", "checked_at_utc"}."""
    project = Path(project)
    hf = project / hash_file
    if not hf.is_file():
        raise DrawRefused(f"{hash_file} not found in the project folder: no xView3 draw or download before the "
                          f"freeze of rule version 4.0")
    files: dict[str, dict] = {}
    problems: list[str] = []
    frozen_at = None
    for n, line in enumerate(hf.read_text(encoding="utf-8").splitlines(), 1):
        m_at = _FROZEN_AT_RE.match(line.strip())
        if m_at and frozen_at is None:
            frozen_at = m_at.group(1)
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _HASH_LINE_RE.match(line.strip())
        if not m:
            problems.append(f"line {n} is not '<sha256>  <file>'")
            continue
        digest, name = m.group(1).lower(), m.group(2).strip()
        if Path(name).is_absolute() or ".." in Path(name).parts:
            problems.append(f"line {n}: file name must be relative to the project folder")
            continue
        if name in files:
            problems.append(f"{name} listed twice")
            continue
        f = project / name
        actual = _sha256(f) if f.is_file() else None
        ok = actual == digest
        files[name] = {"sha256": digest, "ok": ok}
        if not ok:
            problems.append(f"{name}: {'missing' if actual is None else 'hash differs'}")
    if not files and not problems:
        problems.append("no file listed")
    missing = [r for r in required if r not in files]
    if missing:
        problems.append(f"{hash_file} does not list {', '.join(missing)}")
    if problems:
        raise DrawRefused(f"frozen rule check failed ({hash_file}): {'; '.join(problems)}")
    return {"hash_file": hash_file, "hash_file_sha256": _sha256(hf), "files": files, "ok": True,
            "frozen_at_utc": frozen_at, "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def recorded_sha256(project: Path = PROJECT, hash_file: str = HASH_FILE) -> dict[str, str]:
    """The SHA-256 values that comment lines of a hash file record for other files ("# <name> (...): <sha256>";
    the v4 file records ANALYSIS_RULE_v3.sha256 and logs/x_draw.json this way). {name: lower-case hex}; a
    name recorded twice with different values raises DrawRefused."""
    hf = Path(project) / hash_file
    if not hf.is_file():
        raise DrawRefused(f"{hash_file} not found in the project folder")
    out: dict[str, str] = {}
    for line in hf.read_text(encoding="utf-8").splitlines():
        m = _RECORDED_RE.match(line.strip())
        if not m:
            continue
        name, sha = m.group("name"), m.group("sha").lower()
        if out.get(name, sha) != sha:
            raise DrawRefused(f"{hash_file} records two SHA-256 values for {name}")
        out[name] = sha
    return out


def verify_freeze(project: Path = PROJECT) -> dict:
    """The freeze check of the draw and the downloader (rule version 4.0, section 15 Integrity):
    ANALYSIS_RULE_v4.sha256 verifies with REQUIRED_LISTED, ANALYSIS_RULE_v3.sha256 (not edited, "keeps
    verifying") verifies with V3_REQUIRED_LISTED, and the scene manifest has the same line in both.
    Returns the v4 result of verify_rule_hashes plus "v3_record" (the v3 result) and "recorded" (the
    SHA-256 values that comment lines of the v4 file record, recorded_sha256). The v4 file is checked
    first, so a project without it is refused with "ANALYSIS_RULE_v4.sha256 not found". Raises DrawRefused."""
    v4 = verify_rule_hashes(project, HASH_FILE, REQUIRED_LISTED)
    v3 = verify_rule_hashes(project, V3_HASH_FILE, V3_REQUIRED_LISTED)
    if v4["files"][MANIFEST_REL]["sha256"] != v3["files"][MANIFEST_REL]["sha256"]:
        raise DrawRefused(f"the line of {MANIFEST_REL} differs between {HASH_FILE} and {V3_HASH_FILE}")
    out = dict(v4)
    out["v3_record"] = v3
    out["recorded"] = recorded_sha256(project, HASH_FILE)
    return out


def read_frozen_manifest(project: Path, rule_check: dict, manifest_arg=None) -> tuple[dict, str, Path]:
    """The frozen scene manifest: (parsed JSON, SHA-256 of the bytes read, path).

    Only the manifest listed in the hash file is accepted: a --manifest that names another file is
    refused, and the bytes actually read must match the listed SHA-256 (no swap between check and read)."""
    frozen = Path(project) / MANIFEST_REL
    listed = rule_check.get("files", {}).get(MANIFEST_REL)
    hash_file = rule_check.get("hash_file", HASH_FILE)
    if not listed:
        raise DrawRefused(f"{hash_file} does not list {MANIFEST_REL}")
    if manifest_arg is not None:
        given = Path(manifest_arg).expanduser()
        try:
            same = given.is_file() and frozen.is_file() and os.path.samefile(given, frozen)
        except OSError:
            same = False
        if not same:
            raise DrawRefused(f"only the frozen scene manifest {MANIFEST_REL} of the project folder is read "
                              f"(the file given is another one: {given.name})")
    if not frozen.is_file():
        raise DrawRefused(f"{MANIFEST_REL} not found in the project folder")
    data = frozen.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != listed["sha256"]:
        raise DrawRefused(f"{MANIFEST_REL}: hash differs from its line in {hash_file}")
    try:
        manifest = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise DrawRefused(f"{MANIFEST_REL} is not valid JSON") from None
    if not isinstance(manifest, dict):
        raise DrawRefused(f"{MANIFEST_REL} is not in the expected form")
    return manifest, digest, frozen


def split_order(scene_ids) -> list[str]:
    """Author decision 2, verbatim: sort, fresh default_rng(0), permutation(len(ids))."""
    ids = sorted(scene_ids)
    perm = np.random.default_rng(DRAW_SEED).permutation(len(ids))
    return [ids[i] for i in perm]


def scene_ids_by_split(manifest: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for rec in manifest.get("scenes", []):
        sid, split = rec.get("scene_id"), rec.get("split")
        if not isinstance(sid, str) or not isinstance(split, str) or not sid:
            raise DrawRefused("manifest record without a scene_id or split")
        if sid in seen:
            raise DrawRefused(f"scene ID {sid} appears twice in the manifest")
        seen.add(sid)
        out.setdefault(split, []).append(sid)
    return out


def draw(manifest: dict, *, d_size: int = D_SIZE, t_size: int = T_SIZE, timing_size: int = TIMING_SIZE,
         expected_counts: dict | None = EXPECTED_COUNTS, allow_count_mismatch: bool = False) -> dict:
    """The draw on a manifest dict. Sizes are parameters for tests only; the CLI uses the frozen values."""
    by_split = scene_ids_by_split(manifest)
    for split, need in ((D_SPLIT, d_size), (T_SPLIT, t_size)):
        n = len(by_split.get(split, []))
        if n < need:
            raise DrawRefused(f"the manifest holds {n} {split} scenes; the draw needs at least {need}")
    observed = {s: len(by_split.get(s, [])) for s in (D_SPLIT, T_SPLIT)}
    counts_ok = expected_counts is None or all(observed[s] == expected_counts[s] for s in expected_counts)
    if not counts_ok and not allow_count_mismatch:
        raise DrawRefused(f"split sizes {observed} differ from the official {expected_counts}: G0-X item 1 says stop "
                          f"and ask the author before the draw (--allow-count-mismatch overrides this stop; using it "
                          f"is a deviation under rule section 0.2, to be logged in DEVIATIONS.md)")
    orders = {}
    for split in (D_SPLIT, T_SPLIT):  # each split gets its own fresh generator inside split_order
        orders[split] = split_order(by_split[split])
    D = orders[D_SPLIT][:d_size]
    T = orders[T_SPLIT][:t_size]
    return {
        "seed": DRAW_SEED,
        "procedure": PROCEDURE,
        "splits": {s: {"n_ids": len(orders[s]), "order": orders[s]} for s in (D_SPLIT, T_SPLIT)},
        "initial_note": INITIAL_NOTE,
        "D_initial": {"split": D_SPLIT, "size": len(D), "scenes": D},
        "T_initial": {"split": T_SPLIT, "size": len(T), "scenes": T, "min_under_cx2": T_MIN_UNDER_CX2},
        "timing_initial": {"from": "T_initial", "size": len(T[:timing_size]), "scenes": T[:timing_size]},
        "replacement_queue": {D_SPLIT: orders[D_SPLIT][d_size:], T_SPLIT: orders[T_SPLIT][t_size:]},
        "rules": {"replacement": REPLACEMENT_RULE, "cx2": CX2_RULE},
        "count_check": {"expected": expected_counts, "observed": observed, "ok": counts_ok,
                        "override": bool(allow_count_mismatch and not counts_ok),
                        **({"deviation": "G0-X item 1 stop overridden: a deviation under rule section 0.2; "
                                         "log it in DEVIATIONS.md"} if allow_count_mismatch and not counts_ok else {})},
        "other_splits_ignored": sorted(s for s in by_split if s not in (D_SPLIT, T_SPLIT)),
    }


# ---------------------------------------------------------------- final sets (rule section 1, test 11)

RESULTS = ("pass", "fail", "not_received")


def _walk(order: list[str], results: dict, size: int) -> tuple[list[str], str]:
    """The passing IDs of an order, in order, up to `size`; the walk stops at the first unresolved ID.

    Returns (accepted, state) with state "complete" (size reached), "open" (an unresolved ID ends the
    walk) or "exhausted" (the order ran out)."""
    acc: list[str] = []
    for sid in order:
        if len(acc) == size:
            return acc, "complete"
        r = results.get(sid)
        if r == "pass":
            acc.append(sid)
        elif r in ("fail", "not_received"):
            continue
        elif r is None:
            return acc, "open"
        else:
            raise DrawRefused(f"unknown result {r!r} for {sid} (expected one of {', '.join(RESULTS)})")
    return acc, ("complete" if len(acc) == size else "exhausted")


def final_sets(draw_result: dict, results: dict, *, d_size: int = D_SIZE, t_size: int = T_SIZE,
               timing_size: int = TIMING_SIZE, d1_size: int = D1_SIZE, t_min: int = T_MIN_UNDER_CX2,
               t_cut: bool = False) -> dict:
    """D order, T order, D1, D2 and the timing subset from the split orders and the per-scene results.

    results maps scene ID -> "pass" (passes G0-X items 2 to 5), "fail" (fails one of them) or
    "not_received". A replacement keeps its own position: the sets are functions of the orders and the
    results alone (no replacement_for or other provenance field is read). t_cut: contingent C-X2 stopped
    phase 2, so T = the T scenes accepted so far (the last positions of T removed), never below t_min.
    If the public order is exhausted with t_min to t_size - 1 accepted scenes, T = those scenes."""
    orders = {s: draw_result["splits"][s]["order"] for s in (D_SPLIT, T_SPLIT)}
    D, d_state = _walk(orders[D_SPLIT], results, d_size)
    if d_state != "complete":
        raise DrawRefused("D is not complete: " + ("the validation order is exhausted before enough scenes pass; stop "
                                                   "and ask the author" if d_state == "exhausted" else
                                                   "an unresolved validation scene ends the order walk"))
    T, t_state = _walk(orders[T_SPLIT], results, t_size)
    t_end = None
    if t_state != "complete":
        if t_cut or t_state == "exhausted":
            if len(T) < t_min:
                raise DrawRefused(f"only {len(T)} T scenes accepted (fewer than {t_min}): stop and ask the author")
            t_end = "cut under contingent C-X2" if t_cut else "public order exhausted"
        else:
            raise DrawRefused("T is not complete: an unresolved public scene ends the order walk")
    return {"D_order": D, "D1": D[:d1_size], "D2": D[d1_size:], "T_order": T, "T_size": len(T),
            "T_end": t_end, "timing": T[:timing_size]}


# ---------------------------------------------------------------- command line

def _display_path(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(PROJECT))
    except ValueError:
        return Path(p).name


def _path_arg(s: str) -> Path:
    """argparse type for a file path; a link is refused and no part of it is echoed."""
    if "://" in s:
        raise argparse.ArgumentTypeError("the value given is a link, not a file (nothing of it is shown)")
    return Path(s)


def _main(argv, project: Path) -> int:
    ap = argparse.ArgumentParser(description="Seeded xView3 draw (rule version 4.0 section 1, author decision 2; "
                                             "run once under version 3.0).")
    ap.add_argument("--manifest", type=_path_arg, default=None,
                    help=f"the frozen scene manifest (default and only accepted file: {MANIFEST_REL})")
    ap.add_argument("--out", type=_path_arg, default=None, help="draw JSON (default logs/x_draw.json)")
    ap.add_argument("--check-only", action="store_true",
                    help="verify ANALYSIS_RULE_v4.sha256 (and the version 3.0 record ANALYSIS_RULE_v3.sha256) and stop")
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="draw although the split sizes differ from 50 / 150; this overrides the G0-X item 1 stop and "
                         "is a deviation under rule section 0.2 (author approval, logged in DEVIATIONS.md; recorded)")
    args = ap.parse_args(argv)

    try:
        check = verify_freeze(project)
    except DrawRefused as e:
        print(f"x_draw: refused: {e}", file=sys.stderr)
        return 2
    print(f"x_draw: rule check ok ({len(check['files'])} files in {HASH_FILE}; the version 3.0 record "
          f"{V3_HASH_FILE} verifies with the same manifest line)")
    if args.check_only:
        return 0
    out = Path(args.out).expanduser() if args.out else Path(project) / "logs" / "x_draw.json"
    if out.exists():
        print(f"x_draw: {_display_path(out)} exists; choose another --out or move the old file to the Trash", file=sys.stderr)
        return 2
    try:
        manifest, manifest_sha256, manifest_path = read_frozen_manifest(project, check, args.manifest)
        result = draw(manifest, allow_count_mismatch=args.allow_count_mismatch)
    except DrawRefused as e:
        print(f"x_draw: refused: {e}", file=sys.stderr)
        return 2
    record = {
        "tool": "scripts/x_draw.py",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule_check": check,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "manifest_file": MANIFEST_REL,
        "manifest_sha256": manifest_sha256,
        **result,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1) + "\n")
    print(f"x_draw: orders of {result['splits'][D_SPLIT]['n_ids']} {D_SPLIT} and {result['splits'][T_SPLIT]['n_ids']} "
          f"{T_SPLIT} IDs; initial positions D {result['D_initial']['size']}, T {result['T_initial']['size']}, "
          f"timing {result['timing_initial']['size']}; written to {_display_path(out)}")
    if result["count_check"]["override"]:
        print("x_draw: split sizes differ from the official counts; the override of the G0-X item 1 stop is recorded "
              "in the output and is a deviation: log it in DEVIATIONS.md")
    return 0


def main(argv=None, project: Path = PROJECT) -> int:
    """CLI entry. `project` is injectable for tests only; the command line has no way to change it."""
    try:
        return _main(argv, Path(project))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2
    except Exception as e:  # noqa: BLE001
        print(f"x_draw: internal error ({type(e).__name__})", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
