#!/usr/bin/env python
"""xView3 download lists to a link-free scene manifest (groundwork for rule version 3.0, Amendment 2).

The official download lists (validation.txt, public.txt) are aria2 input files holding personal,
time-limited signed links: one block per scene, a link line followed by indented option lines
("Each scene is represented as two lines of instructions to aria2c"). This script reads one or
more lists and writes a manifest with, per scene,

    split, scene_id, out_name, sha1, n_options, line_no   (plus list_file, name_source, n_uris,
                                                            options, dropped_option_keys)

and nothing that could carry a link or a token.

Parsing rules (aria2 input-file format, read robustly):
  * a block starts at a non-indented, non-empty line that is not a comment ('#'); that line holds
    one or more links separated by white space (aria2 mirrors), the first link is the one used;
  * indented lines are "key=value" options of the current block; blank lines and comment lines
    are ignored; a BOM and CRLF line ends are accepted; a key appears at most once per block,
    except header and index-out, which aria2 accepts repeatedly (a repeated one is kept as its
    key only);
  * every block needs a checksum option "checksum=sha-1=<40 hex>" and an "out=<name>.tar.gz"
    option; scene_id = the last component of out minus ".tar.gz". With --name-from-url a block
    without out takes the name from the last path component of its first link instead (never
    the query; a component holding an encoded '/' is refused); name_source records which rule
    gave the name;
  * option values are kept only for a fixed list of harmless keys and only if the value looks
    like a plain name or number; every other option is reduced to its key (dropped_option_keys);
  * the manifest holds no timestamp, so the same lists give a byte-identical manifest (fresh
    links after expiry do not change it).

Validation (exit code 1 on any problem, and then no manifest is written): unique scene IDs and
SHA-1 values over all lists, a 40-hex SHA-1, every block has out (or a link-path name under
--name-from-url) and checksum, well-formed option lines, a link on every block line.

Secrets: the links are never printed, logged, written or placed in exception text. Messages are
built from line numbers, counts, fixed reason codes and validated names only, and every printed
line passes through redact() as a second rail. Links live only in memory, wrapped in Secret,
whose repr and str are "<link redacted>" and which refuses to be pickled or JSON-encoded. A link
given where a file path is expected is refused without echoing any part of it.

    python -I scripts/x_lists.py --list validation=PATH --list public=PATH --name-from-url \
        [--out xview3_manifest/manifest.json]

The default output is the scene manifest of rule section 1, xview3_manifest/manifest.json, whose
SHA-256 is listed in ANALYSIS_RULE_v3.sha256 and ANALYSIS_RULE_v4.sha256 (the same line in both); an
existing file is never overwritten. The list parser keeps its exception: it runs without a freeze
check (rule version 4.0, section 15, Integrity), because it only turns the download lists into the
link-free manifest.

Exit codes: 0 manifest written; 1 malformed list (nothing written); 2 usage error (unknown split,
unreadable file, output exists); 3 internal error (details withheld).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT / "xview3_manifest" / "manifest.json"  # the frozen scene manifest (rule section 1)
MANIFEST_VERSION = 1

SPLITS = ("validation", "public", "tiny", "train")
REDACTED = "<link redacted>"
TAR_SUFFIX = ".tar.gz"

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")
NAME_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
LINK_START_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
XVIEW3_ID_RE = re.compile(r"^[0-9a-f]{16}[a-z]$")  # diagnostic only, never enforced

# Option values kept in the manifest: only these keys, only plain values. Anything else (headers,
# credentials, referers, proxies, cookies, unknown keys) is reduced to its key.
SAFE_OPTION_KEYS = frozenset({
    "out", "checksum", "dir", "index-out", "select-file", "split", "max-connection-per-server",
    "min-split-size", "continue", "allow-overwrite", "auto-file-renaming", "conditional-get",
    "remote-time", "file-allocation", "check-integrity", "piece-length",
})
# aria2 options that may be given more than once per block. A repeated one is kept as its key only
# (dropped_option_keys); every other key (out, checksum, dir, ...) must appear at most once.
MULTI_VALUED_KEYS = frozenset({"header", "index-out"})
SAFE_VALUE_RE = re.compile(r"^[A-Za-z0-9._,:/+-]{0,128}$")
CHECKSUM_VALUE_RE = re.compile(r"^[A-Za-z0-9-]{1,16}=[0-9A-Fa-f]{1,128}$")

_LINK_ANYWHERE_RE = re.compile(r"(?i)[a-z][a-z0-9+.\-]*://\S*")
_QUERY_ANYWHERE_RE = re.compile(r"\?\S*=\S*")

REASONS = {
    "not_utf8": "file is not UTF-8 text",
    "option_before_link": "indented option line before any link line",
    "not_a_link": "block line does not start with a link",
    "option_without_equals": "option line without '='",
    "bad_option_key": "option key is not a plain aria2 option name",
    "duplicate_option": "option key repeated within one block",
    "missing_checksum": "block has no checksum option",
    "bad_checksum": "checksum is not sha-1 with 40 hex digits",
    "missing_out": "block has no out option (see --name-from-url)",
    "bad_out_name": "out is not a safe relative <name>.tar.gz",
    "bad_link_name": "the link path does not end in a safe <name>.tar.gz (an encoded '/' is refused)",
    "duplicate_scene_id": "scene ID already seen",
    "duplicate_sha1": "SHA-1 already seen for another scene",
    "empty_list": "list holds no scene block",
}


def redact(text) -> str:
    """Replace anything that looks like a link or a query string by '<link redacted>'."""
    s = _LINK_ANYWHERE_RE.sub(REDACTED, str(text))
    return _QUERY_ANYWHERE_RE.sub(REDACTED, s)


def say(*parts, file=None) -> None:
    print(redact(" ".join(str(p) for p in parts)), file=file or sys.stdout, flush=True)


class Secret:
    """A signed link held in memory only. str, repr and format give '<link redacted>'."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return REDACTED

    __str__ = __repr__

    def __format__(self, spec) -> str:
        return REDACTED

    def __reduce__(self):
        raise TypeError("signed links are not serialisable")

    def __eq__(self, other):
        return isinstance(other, Secret) and other._value == self._value

    def __hash__(self):
        return hash(self._value)


@dataclass
class Scene:
    split: str
    scene_id: str
    out_name: str
    sha1: str
    n_options: int
    line_no: int
    list_file: str
    name_source: str  # "out" or "link_path"
    n_uris: int
    options: dict
    dropped_option_keys: list
    uri: Secret = field(repr=False, compare=False)
    name_matches_link_path: bool | None = field(default=None, repr=False)

    def manifest_record(self) -> dict:
        """The link-free record written to the manifest (built field by field, never from vars())."""
        return {
            "split": self.split, "scene_id": self.scene_id, "out_name": self.out_name, "sha1": self.sha1,
            "n_options": self.n_options, "line_no": self.line_no, "list_file": self.list_file,
            "name_source": self.name_source, "n_uris": self.n_uris, "options": dict(self.options),
            "dropped_option_keys": list(self.dropped_option_keys),
        }


@dataclass
class Problem:
    list_file: str
    line_no: int
    reason: str

    def text(self) -> str:
        return f"{self.list_file} line {self.line_no}: {REASONS.get(self.reason, self.reason)}"


@dataclass
class ListResult:
    split: str
    list_file: str
    scenes: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    n_lines: int = 0
    n_blocks: int = 0
    n_comment_lines: int = 0
    lines_per_block: Counter = field(default_factory=Counter)
    option_keys: Counter = field(default_factory=Counter)


def _safe_relative_name(value: str) -> str | None:
    """Return value if it is a relative path of safe components ending in .tar.gz, else None."""
    if not value or value.startswith("/") or "\\" in value:
        return None
    parts = value.split("/")
    if any(p in ("", ".", "..") or not NAME_COMPONENT_RE.match(p) for p in parts):
        return None
    last = parts[-1]
    if not last.endswith(TAR_SUFFIX) or len(last) <= len(TAR_SUFFIX):
        return None
    stem = last[: -len(TAR_SUFFIX)]
    if not NAME_COMPONENT_RE.match(stem):
        return None
    return value


def _name_from_link(uri: str) -> str | None:
    try:
        path = urllib.parse.urlsplit(uri).path
    except ValueError:
        return None
    last = urllib.parse.unquote(path.rsplit("/", 1)[-1]) if path else ""
    if "/" in last:  # an encoded '/' (%2F) would make a path, and the scene ID only its last part
        return None
    return _safe_relative_name(last)


def _keep_option(key: str, value: str) -> bool:
    if key not in SAFE_OPTION_KEYS or "://" in value or "?" in value or "&" in value:
        return False
    if key == "checksum":
        return bool(CHECKSUM_VALUE_RE.match(value))
    return bool(SAFE_VALUE_RE.match(value))


def parse_text(text: str, split: str, list_file: str, name_from_url: bool = False) -> ListResult:
    """Parse the text of one aria2 input file. Links stay inside Secret objects."""
    res = ListResult(split=split, list_file=list_file)
    lines = text.splitlines()
    res.n_lines = len(lines)
    blocks: list[dict] = []
    cur = None
    for i, raw in enumerate(lines, 1):
        line = raw.lstrip("﻿") if i == 1 else raw
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            res.n_comment_lines += 1
            continue
        if line[0] in " \t":
            if cur is None:
                res.problems.append(Problem(list_file, i, "option_before_link"))
                continue
            cur["options"].append((i, line.strip()))
        else:
            cur = {"line_no": i, "links": line.split(), "options": []}
            blocks.append(cur)
    res.n_blocks = len(blocks)
    if not blocks and not res.problems:
        res.problems.append(Problem(list_file, 0, "empty_list"))

    for b in blocks:
        ln = b["line_no"]
        res.lines_per_block[1 + len(b["options"])] += 1
        links = b["links"]
        if not links or not all(LINK_START_RE.match(u) for u in links):
            res.problems.append(Problem(list_file, ln, "not_a_link"))
            continue
        raw_opts: dict[str, str] = {}
        repeated: set[str] = set()
        bad = False
        for oln, otext in b["options"]:
            if "=" not in otext:
                res.problems.append(Problem(list_file, oln, "option_without_equals"))
                bad = True
                continue
            key, value = otext.split("=", 1)
            key, value = key.strip(), value.strip()
            if not KEY_RE.match(key):
                res.problems.append(Problem(list_file, oln, "bad_option_key"))
                bad = True
                continue
            if key in raw_opts:
                if key in MULTI_VALUED_KEYS:
                    repeated.add(key)
                    res.option_keys[key] += 1
                    continue
                res.problems.append(Problem(list_file, oln, "duplicate_option"))
                bad = True
                continue
            raw_opts[key] = value
            res.option_keys[key] += 1
        if bad:
            continue

        if "checksum" not in raw_opts:
            res.problems.append(Problem(list_file, ln, "missing_checksum"))
            continue
        ctype, _, digest = raw_opts["checksum"].partition("=")
        digest = digest.strip().lower()
        if ctype.strip().lower() not in ("sha-1", "sha1") or not SHA1_RE.match(digest):
            res.problems.append(Problem(list_file, ln, "bad_checksum"))
            continue

        link_name = _name_from_link(links[0])
        if "out" in raw_opts:
            out_name = _safe_relative_name(raw_opts["out"])
            if out_name is None:
                res.problems.append(Problem(list_file, ln, "bad_out_name"))
                continue
            source = "out"
        elif name_from_url:
            out_name = link_name
            if out_name is None:
                res.problems.append(Problem(list_file, ln, "bad_link_name"))
                continue
            source = "link_path"
        else:
            res.problems.append(Problem(list_file, ln, "missing_out"))
            continue
        base = out_name.rsplit("/", 1)[-1]
        scene_id = base[: -len(TAR_SUFFIX)]
        options = {k: v for k, v in raw_opts.items() if k not in repeated and _keep_option(k, v)}
        dropped = sorted(k for k in raw_opts if k not in options)
        matches = None
        if source == "out" and link_name is not None:
            matches = link_name.rsplit("/", 1)[-1] == base
        res.scenes.append(Scene(
            split=split, scene_id=scene_id, out_name=out_name, sha1=digest, n_options=len(b["options"]),
            line_no=ln, list_file=list_file, name_source=source, n_uris=len(links), options=options,
            dropped_option_keys=dropped, uri=Secret(links[0]), name_matches_link_path=matches))
    return res


def parse_list_file(path, split: str, name_from_url: bool = False) -> ListResult:
    """Read one list file (bytes, strict UTF-8) and parse it. Raises nothing that carries content."""
    p = Path(path)
    name = p.name
    data = p.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        res = ListResult(split=split, list_file=name)
        res.problems.append(Problem(name, 0, "not_utf8"))
        return res
    return parse_text(text, split, name, name_from_url=name_from_url)


def check_duplicates(results: list[ListResult]) -> None:
    """Scene IDs and SHA-1 values must be unique over all lists (problems are appended in place)."""
    seen_id: dict[str, Scene] = {}
    seen_sha: dict[str, Scene] = {}
    for res in results:
        keep = []
        for s in res.scenes:
            if s.scene_id in seen_id:
                res.problems.append(Problem(res.list_file, s.line_no, "duplicate_scene_id"))
                continue
            if s.sha1 in seen_sha:
                res.problems.append(Problem(res.list_file, s.line_no, "duplicate_sha1"))
                continue
            seen_id[s.scene_id] = s
            seen_sha[s.sha1] = s
            keep.append(s)
        res.scenes = keep


def parse_lists(specs: list[tuple[str, Path]], name_from_url: bool = False) -> list[ListResult]:
    results = [parse_list_file(p, split, name_from_url=name_from_url) for split, p in specs]
    check_duplicates(results)
    return results


def build_manifest(results: list[ListResult], name_from_url: bool) -> dict:
    scenes = [s.manifest_record() for r in results for s in r.scenes]
    counts = Counter(s["split"] for s in scenes)
    return {
        "manifest_version": MANIFEST_VERSION,
        "tool": "scripts/x_lists.py",
        "name_from_url": bool(name_from_url),
        "lists": [{"split": r.split, "list_file": r.list_file, "n_lines": r.n_lines, "n_blocks": r.n_blocks,
                   "n_comment_lines": r.n_comment_lines, "n_scenes": len(r.scenes)} for r in results],
        "counts": {k: counts[k] for k in sorted(counts)},
        "scenes": scenes,
    }


def summary_lines(results: list[ListResult]) -> list[str]:
    """Counts and fixed-wording diagnostics only; no option value, no link."""
    out = []
    problems = [p for r in results for p in r.problems]
    by_split = Counter()
    for r in results:
        by_split[r.split] += len(r.scenes)
        out.append(f"  {r.split}: {len(r.scenes)} scenes from {r.list_file} ({r.n_blocks} blocks, {r.n_lines} lines, "
                   f"{r.n_comment_lines} comment lines)")
    lpb = Counter()
    keys = Counter()
    for r in results:
        lpb.update(r.lines_per_block)
        keys.update(r.option_keys)
    scenes = [s for r in results for s in r.scenes]
    out.append("  lines per block: " + (", ".join(f"{k} lines x {v}" for k, v in sorted(lpb.items())) or "none"))
    out.append("  option keys seen: " + (", ".join(f"{k} x {v}" for k, v in sorted(keys.items())) or "none"))
    src = Counter(s.name_source for s in scenes)
    out.append("  scene name taken from: " + (", ".join(f"{k} x {v}" for k, v in sorted(src.items())) or "none"))
    mism = sum(1 for s in scenes if s.name_matches_link_path is False)
    if any(s.name_matches_link_path is not None for s in scenes):
        out.append(f"  out name differs from the link path name: {mism} blocks")
    multi = sum(1 for s in scenes if s.n_uris > 1)
    if multi:
        out.append(f"  blocks with more than one link (first one used): {multi}")
    dropped = Counter(k for s in scenes for k in s.dropped_option_keys)
    if dropped:
        out.append("  option values not kept (key only): " + ", ".join(f"{k} x {v}" for k, v in sorted(dropped.items())))
    pat = sum(1 for s in scenes if XVIEW3_ID_RE.match(s.scene_id))
    last = Counter(s.scene_id[-1] for s in scenes if s.scene_id)
    out.append(f"  scene IDs of the form 16 hex + 1 letter: {pat} of {len(scenes)}; last characters: "
               + (", ".join(f"{k} x {v}" for k, v in sorted(last.items())) or "none"))
    reasons = Counter(p.reason for p in problems)
    out.append(f"  duplicates: {reasons.get('duplicate_scene_id', 0)} scene IDs, {reasons.get('duplicate_sha1', 0)} SHA-1 values")
    out.append(f"  malformed or rejected: {len(problems)}"
               + (" (" + ", ".join(f"{k} x {v}" for k, v in sorted(reasons.items())) + ")" if problems else ""))
    for p in problems[:20]:
        out.append("    " + p.text())
    if len(problems) > 20:
        out.append(f"    ... {len(problems) - 20} more")
    if reasons.get("missing_out"):
        out.append("  hint: blocks without out= can take the name from the link path with --name-from-url "
                   "(the link itself is never shown)")
    return out


class SafeArgumentParser(argparse.ArgumentParser):
    """argparse with its error text passed through redact() (a mistyped link must not be echoed)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, redact(f"{self.prog}: error: {message}") + "\n")


LINK_GIVEN = "the value given is a link, not a file (nothing of it is shown)"


def path_arg(s: str) -> Path:
    """argparse type for a file path: a link is refused before any Path is built, and never echoed."""
    if "://" in s:
        raise argparse.ArgumentTypeError(LINK_GIVEN)
    return Path(s).expanduser()


def _parse_list_arg(s: str) -> tuple[str, Path]:
    if "=" not in s:
        raise argparse.ArgumentTypeError("expected SPLIT=PATH")
    split, path = s.split("=", 1)
    split = split.strip()
    if split not in SPLITS:
        raise argparse.ArgumentTypeError(f"unknown split (use one of {', '.join(SPLITS)})")
    return split, path_arg(path)


def _display_path(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(PROJECT))
    except ValueError:
        return Path(p).name


def _main(argv) -> int:
    ap = SafeArgumentParser(description="xView3 download lists to a link-free manifest.")
    ap.add_argument("--list", dest="lists", action="append", type=_parse_list_arg, required=True,
                    metavar="SPLIT=PATH", help="a list file and its split (repeatable)")
    ap.add_argument("--out", type=path_arg, default=DEFAULT_OUT, help="manifest JSON (default xview3_manifest/manifest.json, never overwritten)")
    ap.add_argument("--name-from-url", action="store_true",
                    help="blocks without out= take the scene name from the last path component of the link")
    args = ap.parse_args(argv)

    out = Path(args.out).expanduser()
    if out.exists():
        say(f"x_lists: {_display_path(out)} exists; choose another --out or move the old file to the Trash", file=sys.stderr)
        return 2
    for split, p in args.lists:
        if not p.is_file():
            say(f"x_lists: list file for {split} not found: {p.name}", file=sys.stderr)
            return 2

    results = parse_lists(args.lists, name_from_url=args.name_from_url)
    n_scenes = sum(len(r.scenes) for r in results)
    problems = [p for r in results for p in r.problems]
    say(f"x_lists: {len(results)} list file(s), {n_scenes} scenes accepted")
    for line in summary_lines(results):
        say(line)
    if problems:
        say(f"x_lists: {len(problems)} problem(s); no manifest written", file=sys.stderr)
        return 1
    manifest = build_manifest(results, args.name_from_url)
    text = json.dumps(manifest, indent=1)
    if redact(text) != text:  # last rail: never write anything that looks like a link
        say("x_lists: manifest text failed the link check; nothing written", file=sys.stderr)
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        f.write(text + "\n")
    say(f"x_lists: manifest written to {_display_path(out)} ({', '.join(f'{k} {v}' for k, v in manifest['counts'].items())})")
    return 0


def main(argv=None) -> int:
    """CLI entry. Exceptions never escape with their text (it could hold input content)."""
    try:
        return _main(argv)
    except SystemExit as e:  # argparse
        return int(e.code) if isinstance(e.code, int) else 2
    except KeyboardInterrupt:
        say("x_lists: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001
        kind = type(e).__name__
    say(f"x_lists: internal error ({kind}); details withheld because input lines may carry links", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
