"""The start of every outcome script, the filter for errors while labels are in memory, and the reader of earlier result
files (code rounds R6a and R6b of xview3_dev/PHASE2_PLAN.md, P2-08 and P2-09; DEC27, DEC29; rule version 4.0 section
0.3; contract: INTERFACES.md sections 20.26, 20.29 and 20.31).

``start`` is called by every subcommand of the scripts that read T labels or combine them with anything
(sarscreen.xguard.OUTCOME_SCRIPTS). It runs the checks of scripts/x_phase2.py and, between them, the guard:

  the freeze, the pins and the read gate                  x_phase2._preflight
  the token of the opening that cites this gate report    xguard.current_token: a hold, a changed .py file, another T
                                                          seal or another labels record is a refusal
  no link on the way to the results or the label store    ``_no_link``: a refusal that names the folder or entry
  the manifest, the draw, the logs and the holds          x_phase2._logs_state
  every sealed phase-1 cache against the verification     x_phase2._phase1_state (its stop phase1_caches_changed)
  T complete, with the item 8 details of every scene      x_phase2._t_complete

It opens no label file or raster and uses no score; it reads the sealed caches only to compare their checksums.
``results`` reads the result files of earlier commands of the same opening, each
against the SHA-256 in its record (DEC29 item 4); ``earlier_results`` those of an earlier opening for the timing carry
of x_timing.py (code round R8a; DEC31 item 5, DEC33 item 5). A helper without a command line of its own: it is neither
an outcome script nor a producer of the label store, so a later round can change it without a new decode of T. It is
loaded by x_timing.py, so its code is timed code: a change after the timing day forbids the carry (DEC31 item 5).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT / "src", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_phase2  # noqa: E402
from sarscreen import xguard, xp2calib, xp2labels, xp2run, xroot, xrun  # noqa: E402

#: the command that makes the record of a kind, for the refusal of ``results``
COMMANDS = {"gate_v": "x_calib.py gate-v", "e1": "x_calib.py e1", "designs": "x_calib.py designs",
            "table1_rows": "x_table1.py rows", "table1_match": "x_table1.py match", "table1_f1": "x_table1.py f1",
            "family": "x_table1.py family", "decisions": "x_table1.py decide",
            "timing_session": "x_timing.py session", "timing_decisions": "x_timing.py decide",
            "timing_cpu": "x_timing.py cpu", "timing_gflops": "x_timing.py gflops",
            "timing_verify": "x_timing.py verify",
            "secondary_designs": "x_secondary.py designs", "secondary_locations": "x_secondary.py locations",
            "secondary_detection": "x_secondary.py detection", "secondary_rule_a": "x_secondary.py rule-a",
            "secondary_ak": "x_secondary.py ak", "secondary_losses": "x_secondary.py losses",
            "secondary_g1": "x_secondary.py g1", "secondary_f1": "x_secondary.py f1",
            "secondary_regions": "x_secondary.py regions", "secondary_far": "x_secondary.py far",
            "exploratory_cells": "x_secondary.py cells", "secondary_frontier": "x_secondary.py frontier"}


class LabelsError(Exception):
    """An error while labels were in memory, by its class and its place in the code."""


@contextlib.contextmanager
def no_label_text():
    """Refusals, named stops and disk pauses pass; of every other exception, xlabels.LabelValueError too, only the class
    and the place in the code stay."""
    try:
        yield
    except (xrun.RunRefused, xrun.RunStop, xrun.DiskPause, xrun.ProjectPathRefused, xroot.DataAccessRefused):
        raise
    except Exception as e:  # noqa: BLE001
        text = (f"{type(e).__name__} at {' > '.join(xrun._where(e))}; the message may repeat a label value and is left "
                f"out")
        e.args = ()  # xp2run.guarded_main reads the text of the error behind when a Ctrl-C comes now
        raise LabelsError(text) from None


def start(args, project: Path, log: xp2run.Phase2Log, env_out: dict) -> Tuple["x_phase2.Ctx", "xguard.OutcomeToken"]:
    """(ctx, token) of one guarded run. ``args`` has ``cmd`` and ``root``; the caller has checked the freeze itself
    before (the entry-point scan of tests/test_x_phase1_script.py)."""
    ctx = x_phase2._preflight(args, project, log, env_out)
    token = xguard.current_token(project, log, gate=ctx.gate)
    _no_link(token)
    x_phase2._logs_state(ctx)
    x_phase2._phase1_state(ctx)
    x_phase2._t_complete(ctx)
    return ctx, token


def _no_link(token) -> None:
    """A link on the way to the results folder or the label store of the opening is a refusal: results, results/xview3,
    results/xview3/open_<G12>, cache, cache/xview3_tlabels and cache/xview3_tlabels/open_<G12>, each where it exists,
    against the real path of the project folder, then every entry of results/xview3 and of the label store folder (the
    result and store folders of earlier openings, which a later opening may read, whatever the letter case of their
    names, as the disk ignores it) (INTERFACES.md section 20.29; DEVIATIONS entry 33; results/xview3 since code round
    R8a, for the timing carry: R8A_SHEET.md section 7). A folder that is a link itself is refused also where its real
    path cannot be found (a loop). A file behind a link would be compared, read and written in a folder that the
    records and the copies of the README do not see."""
    top, out, store = xp2run.cache_project(), xp2calib.results_dir(token), xp2labels.store_root(token)
    real = Path(os.path.realpath(top))

    def refuse(folder: Path) -> None:
        rel = folder.relative_to(top)
        if os.path.islink(folder) or Path(os.path.realpath(folder)) != real / rel:  # a missing one resolves to itself
            raise xrun.RunRefused(f"{rel.as_posix()} is a link or lies behind one: the results and the T label store "
                                  f"of an opening stay in the project folder; nothing is read")
    for folder in (out.parent.parent, out.parent, out, store.parent.parent, store.parent, store):
        refuse(folder)
    for parent in (out.parent, store.parent):
        if os.path.isdir(parent):
            for folder in sorted(parent.iterdir()):
                refuse(folder)


def results(ctx, token, wanted: Mapping[str, Sequence[str]]) -> Dict[str, object]:
    """{file name: content} of earlier result files of this opening; ``wanted`` = {record kind: file names}. A missing
    record is a refusal that names its command. Every file is compared before one is parsed, and parsed from the bytes
    that were compared: a file that is missing, no regular file, unreadable or different from its record is the stop
    result_file_changed, one stop for all of them (DEC29 item 4; the way on is a deviation, DEC28 item 1)."""
    section, folder, data, bad = ctx.log.read(), xp2calib.results_dir(token), {}, []
    for kind, names in wanted.items():
        if token.gate_report_sha256 not in (section.get(kind) or {}):
            raise xrun.RunRefused(f"no {kind} record of this opening of the guard: run {COMMANDS[kind]} first")
    for kind, names in wanted.items():
        files = section[kind][token.gate_report_sha256]["files"]
        for name in names:
            key, found = f"{xrun.RESULTS_ROOT_REL}/{folder.name}/{name}", None
            path = xrun.guard_path(folder / name, "result file")
            with contextlib.suppress(OSError):
                if path.is_file() and not path.is_symlink():
                    data[name] = path.read_bytes()
                    found = xrun.sha256_bytes(data[name])
            if found != files[key]["sha256"]:
                bad.append({"name": key, "expected": files[key]["sha256"], "found": found})
    if bad:
        x_phase2._stop(f"{len(bad)} result file(s) of this opening are missing or differ from their record "
                       f"({x_phase2._some([b['name'] for b in bad])}); nothing is computed", "result_file_changed",
                       files=bad)
    return {name: _parsed(name, raw) for name, raw in data.items()}


def earlier_results(ctx, token, gate_sha256: str, names: Mapping[str, Sequence[str]]) -> Dict[str, bytes]:
    """{file name: bytes} of result files of the EARLIER opening whose gate report has ``gate_sha256`` (the timing carry
    of x_timing.py; R8A_SHEET.md section 7, DEC33 item 5); ``names`` = {record kind: file names} of its records. Its
    folder results/xview3/open_<first 12 hex digits> is a refusal when it is a link, lies behind one or is there only
    under another letter case of its name (as ``_no_link`` for the folder of this opening; the disk ignores case). Every
    file is compared before one is used, and the bytes that were compared are returned: a file that is missing, no
    regular file, unreadable or different from its record is the stop result_file_changed that names the folder, one
    stop for all of them (DEC29 item 4; the way on is a deviation, DEC28 item 1)."""
    section, top, project = ctx.log.read(), xp2calib.results_dir(token).parent, xp2run.cache_project()
    folder = top / f"open_{gate_sha256[:12]}"
    rel, listed = folder.relative_to(project), os.listdir(top) if os.path.isdir(top) else []
    if (os.path.islink(folder) or Path(os.path.realpath(folder)) != Path(os.path.realpath(project)) / rel
            or (folder.name not in listed and folder.name.lower() in {n.lower() for n in listed})):
        raise xrun.RunRefused(f"{rel.as_posix()} is a link, lies behind one or is named in another letter case: the "
                              f"results of an opening stay in the project folder under their own names; nothing is "
                              f"read")
    data, bad = {}, []
    for kind, wanted in names.items():
        files = section[kind][gate_sha256]["files"]
        for name in wanted:
            key, found = f"{xrun.RESULTS_ROOT_REL}/{folder.name}/{name}", None
            path = xrun.guard_path(folder / name, "result file")
            with contextlib.suppress(OSError):
                if path.is_file() and not path.is_symlink():
                    data[name] = path.read_bytes()
                    found = xrun.sha256_bytes(data[name])
            if found != files[key]["sha256"]:
                bad.append({"name": key, "expected": files[key]["sha256"], "found": found})
    if bad:
        x_phase2._stop(f"{len(bad)} result file(s) of the earlier opening in {rel.as_posix()} are missing or differ "
                       f"from their record ({x_phase2._some([b['name'] for b in bad])}); nothing is computed",
                       "result_file_changed", files=bad)
    return data


def _parsed(name: str, raw: bytes):
    """The content of a compared result file: a .jsonl file is the list of the objects of its non-empty lines, a .npy
    file stays the compared bytes (code round R7: the session files and the C-X3 contour files of x_timing.py), every
    other file is one JSON value."""
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if name.endswith(".npy"):
        return raw
    return json.loads(raw)
