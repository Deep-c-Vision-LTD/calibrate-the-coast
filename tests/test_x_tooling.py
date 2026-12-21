"""Tests for the xView3 list parser, seeded draw and streaming downloader (synthetic only).

No xView3 file or list is used. List files are synthetic and carry fake signed links whose query
holds planted tokens; the downloader talks to a local server on 127.0.0.1 that serves synthetic
.tar.gz scenes, under a fake frozen project (ANALYSIS_RULE_v4.sha256 over nine files, with the
version 3.0 record ANALYSIS_RULE_v3.sha256 over seven files) and a draw made exactly as x_draw makes it
under the version 3.0 record, with small sizes. Every test checks that no output, manifest, draw file, log or
exception text contains a planted token, a link scheme or the fake host.
"""

from __future__ import annotations

import builtins
import errno
import gzip
import hashlib
import http.client
import http.server
import io
import json
import os
import pickle
import tarfile
import threading
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import x_cachelist
import x_download
import x_draw
import x_holds
import x_lists
from _xstandin import run_child

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
QUERY = "Signature=SECRET123&token=SECRET456&Expires=SECRET789"
FAKE_BASE = "https://downloads.example.invalid/xview3/"


# ---------------------------------------------------------------- helpers

def assert_clean(*texts) -> None:
    for t in texts:
        if isinstance(t, bytes):
            t = t.decode("utf-8", "replace")
        t = str(t)
        assert "SECRET" not in t, "planted token leaked"
        assert "http" not in t.lower(), "link scheme leaked"
        assert "example.invalid" not in t.lower(), "fake host leaked"
        assert "127.0.0.1" not in t, "server host leaked"


def assert_files_clean(*paths) -> None:
    for p in paths:
        p = Path(p)
        if p.is_file():
            assert_clean(p.read_text(encoding="utf-8"))


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def sid_of(i: int, letter: str = "v") -> str:
    return f"{i:016x}{letter}"


def make_list(entries, base=FAKE_BASE, with_out=True, extra_options=()) -> str:
    lines = []
    for sid, digest in entries:
        lines.append(f"{base}{sid}.tar.gz?{QUERY}")
        if with_out:
            lines.append(f"  out={sid}.tar.gz")
        lines.append(f"  checksum=sha-1={digest}")
        lines.extend(f"  {o}" for o in extra_options)
    return "\n".join(lines) + "\n"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def fake_digest(i: int) -> str:
    return hashlib.sha1(f"scene {i}".encode()).hexdigest()


def make_scene_tgz(sid: str, extra=(), seed: int = 0, size: int = 600_000) -> bytes:
    """A synthetic scene tarball: <sid>/ with three files of random bytes, plus optional extra members."""
    rng = np.random.default_rng(seed)
    files = {"VV_dB.tif": rng.bytes(size), "VH_dB.tif": rng.bytes(size // 2), "bathymetry.tif": b"\x01" * 5000}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        d = tarfile.TarInfo(sid)
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        tar.addfile(d)
        for name, data in files.items():
            ti = tarfile.TarInfo(f"{sid}/{name}")
            ti.size = len(data)
            ti.mode = 0o644
            tar.addfile(ti, io.BytesIO(data))
        for ti, data in extra:
            if data is not None:
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
            else:
                tar.addfile(ti)
    return buf.getvalue()


# ---------------------------------------------------------------- local server

class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        srv = self.server
        path = urllib.parse.urlsplit(self.path).path
        srv.hits.append(path)
        route = srv.routes.get(path)
        if route is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if route[0] == "seq":  # one (mode, data) per request, the last one repeated
            k = srv.seq_pos.get(path, 0)
            srv.seq_pos[path] = k + 1
            route = route[1][min(k, len(route[1]) - 1)]
        mode, data = route
        if mode == "forbidden":
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if mode == "redirect":
            self.send_response(302)
            self.send_header("Location", data)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/gzip")
        if mode != "truncate_nolength":
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        body = data[: len(data) // 2] if mode.startswith("truncate") else data
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):  # the request line holds the fake signed query: never log it
        pass


class _QuietServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a client hanging up mid-body is expected here
        pass


@pytest.fixture
def server():
    srv = _QuietServer(("127.0.0.1", 0), _Handler)
    srv.routes = {}
    srv.hits = []
    srv.seq_pos = {}
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def local_base(srv) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}/xview3/"


@pytest.fixture
def trash(tmp_path) -> Path:
    return tmp_path / "FakeTrash"


@pytest.fixture(autouse=True)
def _safety(monkeypatch, tmp_path):
    """No test may reach the real Trash, and the disk guard sees plenty of space unless a test says otherwise."""
    monkeypatch.setattr(x_download, "DEFAULT_TRASH", tmp_path / "DefaultTrashNeverUsed")

    class _Usage:
        total, used, free = 1000 * x_download.GiB, 100 * x_download.GiB, 900 * x_download.GiB

    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage())


def serve_scenes(srv, tmp_path, scenes, split="validation", list_name=None):
    """scenes: list of (sid, data, mode, digest or None). Returns (list path, manifest path)."""
    entries = []
    for sid, data, mode, digest in scenes:
        srv.routes[f"/xview3/{sid}.tar.gz"] = (mode, data)
        entries.append((sid, digest or sha1(data)))
    lst = write(tmp_path / "lists" / (list_name or f"{split}.txt"), make_list(entries, base=local_base(srv)))
    manifest = tmp_path / f"manifest_{split}_{len(list(tmp_path.glob('manifest_*')))}.json"
    assert x_lists.main(["--list", f"{split}={lst}", "--out", str(manifest)]) == 0
    return lst, manifest


def run_download(capfd, args, trash, project):
    rc = x_download.main(args, trash_dir=trash, project=project)
    out, err = capfd.readouterr()
    assert_clean(out, err)
    return rc, out, err


def trash_entries(trash: Path) -> list[str]:
    return sorted(p.name for p in trash.iterdir()) if trash.exists() else []


# ---------------------------------------------------------------- x_lists

def test_redact_and_secret_wrapper():
    s = x_lists.Secret(FAKE_BASE + "a.tar.gz?" + QUERY)
    assert_clean(str(s), repr(s), f"{s}", "%s" % s, repr([s]), repr({"k": s}))
    with pytest.raises(TypeError) as ei:
        json.dumps({"u": s})
    assert_clean(str(ei.value))
    with pytest.raises(TypeError) as ei:
        pickle.dumps(s)
    assert_clean(str(ei.value))
    assert_clean(x_lists.redact(f"see {FAKE_BASE}x.tar.gz?{QUERY} and ?{QUERY}"))
    assert s.reveal().startswith("https://")


def test_lists_parse_manifest_is_link_free_and_deterministic(tmp_path, capfd):
    val = [(sid_of(i), fake_digest(i).upper()) for i in range(3)]
    pub = [(sid_of(100 + i, "p"), fake_digest(100 + i)) for i in range(2)]
    text = "\ufeff# aria2 input file\n\n" + make_list(val).replace("\n", "\r\n")
    v = write(tmp_path / "lists" / "validation.txt", text)
    p = write(tmp_path / "lists" / "public.txt", make_list(pub))
    out1, out2 = tmp_path / "m1.json", tmp_path / "m2.json"
    assert x_lists.main(["--list", f"validation={v}", "--list", f"public={p}", "--out", str(out1)]) == 0
    assert x_lists.main(["--list", f"validation={v}", "--list", f"public={p}", "--out", str(out2)]) == 0
    so, se = capfd.readouterr()
    assert_clean(so, se)
    assert_files_clean(out1)
    assert out1.read_bytes() == out2.read_bytes()
    m = json.loads(out1.read_text())
    assert m["counts"] == {"public": 2, "validation": 3}
    recs = {r["scene_id"]: r for r in m["scenes"]}
    r0 = recs[sid_of(0)]
    assert r0["sha1"] == fake_digest(0)  # lower-cased
    assert r0["split"] == "validation" and r0["out_name"] == f"{sid_of(0)}.tar.gz"
    assert r0["n_options"] == 2 and r0["line_no"] == 3 and r0["name_source"] == "out"
    assert set(r0["options"]) == {"out", "checksum"} and r0["dropped_option_keys"] == []
    assert recs[sid_of(100, "p")]["split"] == "public"
    assert "lines per block: 3 lines x 5" in so
    # the output exists now: refused, never overwritten
    assert x_lists.main(["--list", f"validation={v}", "--out", str(out1)]) == 2
    assert_clean(*capfd.readouterr())


def test_lists_malformed_input_exits_nonzero_without_echo(tmp_path, capfd):
    good = make_list([(sid_of(1), fake_digest(1))])
    bad = "\n".join([
        f"  {FAKE_BASE}orphan.tar.gz?{QUERY}",                       # option line before any link
        f"{FAKE_BASE}{sid_of(2)}.tar.gz?{QUERY}",                    # no checksum
        f"  out={sid_of(2)}.tar.gz",
        f"{FAKE_BASE}{sid_of(3)}.tar.gz?{QUERY}",                    # short SHA-1
        f"  out={sid_of(3)}.tar.gz",
        f"  checksum=sha-1={fake_digest(3)[:39]}",
        "SECRET999 is not a link",                                     # block line without a link
        f"  checksum=sha-1={fake_digest(4)}",
        f"{FAKE_BASE}{sid_of(5)}.tar.gz?{QUERY}",                    # indented link as an option
        f"  {FAKE_BASE}{sid_of(5)}.tar.gz?{QUERY}",
        f"{FAKE_BASE}{sid_of(6)}.tar.gz?{QUERY}",                    # repeated option
        f"  out={sid_of(6)}.tar.gz",
        f"  out={sid_of(6)}.tar.gz",
        f"  checksum=sha-1={fake_digest(6)}",
        f"{FAKE_BASE}{sid_of(7)}.tar.gz?{QUERY}",                    # unsafe out name
        f"  out=../{sid_of(7)}.tar.gz?token=SECRET111",
        f"  checksum=sha-1={fake_digest(7)}",
        f"{FAKE_BASE}{sid_of(1)}.tar.gz?{QUERY}",                    # duplicate of the other list
        f"  out={sid_of(1)}.tar.gz",
        f"  checksum=sha-1={fake_digest(8)}",
    ]) + "\n"
    a = write(tmp_path / "lists" / "validation.txt", good)
    b = write(tmp_path / "lists" / "public.txt", bad)
    out = tmp_path / "m.json"
    rc = x_lists.main(["--list", f"validation={a}", "--list", f"public={b}", "--out", str(out)])
    so, se = capfd.readouterr()
    assert rc == 1 and not out.exists()
    assert_clean(so, se)
    for reason in ("option_before_link", "missing_checksum", "bad_checksum", "not_a_link", "bad_option_key",
                   "duplicate_option", "bad_out_name", "duplicate_scene_id"):
        assert reason in so, reason
    res = x_lists.parse_list_file(b, "public")
    for p in res.problems:
        assert_clean(p.text())


def test_lists_missing_out_needs_name_from_url(tmp_path, capfd):
    lst = write(tmp_path / "lists" / "validation.txt", make_list([(sid_of(i), fake_digest(i)) for i in range(2)],
                                                                 with_out=False))
    out = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(out)]) == 1
    so, se = capfd.readouterr()
    assert "missing_out" in so and "--name-from-url" in so and not out.exists()
    assert_clean(so, se)
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(out), "--name-from-url"]) == 0
    assert_clean(*capfd.readouterr())
    m = json.loads(out.read_text())
    assert m["name_from_url"] is True
    assert [r["scene_id"] for r in m["scenes"]] == [sid_of(0), sid_of(1)]
    assert {r["name_source"] for r in m["scenes"]} == {"link_path"}
    assert_files_clean(out)
    # a link path that is not <name>.tar.gz is rejected, not guessed
    odd = write(tmp_path / "lists" / "odd.txt", f"{FAKE_BASE}download?file=x&{QUERY}\n  checksum=sha-1={fake_digest(9)}\n")
    res = x_lists.parse_list_file(odd, "validation", name_from_url=True)
    assert [p.reason for p in res.problems] == ["bad_link_name"] and not res.scenes


def test_lists_option_values_reduced_to_keys(tmp_path, capfd):
    extra = ("header=Authorization: Bearer SECRETTOKEN", f"referer={FAKE_BASE}?a=SECRET1",
             "load-cookies=SECRETCOOKIE", "all-proxy=SECRETPROXY", "dir=downloaded", "max-connection-per-server=4")
    lst = write(tmp_path / "lists" / "validation.txt", make_list([(sid_of(1), fake_digest(1))], extra_options=extra))
    out = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(out)]) == 0
    assert_clean(*capfd.readouterr())
    assert_files_clean(out)
    r = json.loads(out.read_text())["scenes"][0]
    assert r["options"] == {"out": f"{sid_of(1)}.tar.gz", "checksum": f"sha-1={fake_digest(1)}", "dir": "downloaded",
                            "max-connection-per-server": "4"}
    assert r["dropped_option_keys"] == ["all-proxy", "header", "load-cookies", "referer"]
    assert r["n_options"] == 8


def test_lists_repeated_multi_valued_options_allowed(tmp_path, capfd):
    """aria2 accepts header and index-out more than once per block; out, checksum, dir only once."""
    extra = ("header=X-A: SECRETA", "header=X-B: SECRETB", "index-out=1=a.tif", "index-out=2=b.tif")
    lst = write(tmp_path / "lists" / "validation.txt", make_list([(sid_of(1), fake_digest(1))], extra_options=extra))
    out = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(out)]) == 0
    so, se = capfd.readouterr()
    assert_clean(so, se)
    assert_files_clean(out)
    r = json.loads(out.read_text())["scenes"][0]
    assert set(r["options"]) == {"out", "checksum"} and r["dropped_option_keys"] == ["header", "index-out"]
    assert r["n_options"] == 6 and "header x 2" in so and "index-out x 2" in so
    for extra_twice in (("dir=a", "dir=a"), ("checksum=sha-1=" + fake_digest(2),), ("out=other.tar.gz",)):
        # make_list already writes one out and one checksum line per block
        twice = write(tmp_path / "lists" / "twice.txt",
                      make_list([(sid_of(3), fake_digest(3))], extra_options=extra_twice))
        res = x_lists.parse_list_file(twice, "validation")
        assert [p.reason for p in res.problems] == ["duplicate_option"] and not res.scenes


def test_lists_encoded_slash_in_link_name_refused():
    for enc in ("%2F", "%2f"):
        text = f"{FAKE_BASE}a{enc}{sid_of(1)}.tar.gz?{QUERY}\n  checksum=sha-1={fake_digest(1)}\n"
        res = x_lists.parse_text(text, "validation", "validation.txt", name_from_url=True)
        assert [p.reason for p in res.problems] == ["bad_link_name"] and not res.scenes
        assert_clean(*(p.text() for p in res.problems))
    ok = x_lists.parse_text(f"{FAKE_BASE}{sid_of(2)}.tar.gz?{QUERY}\n  checksum=sha-1={fake_digest(2)}\n",
                            "validation", "validation.txt", name_from_url=True)
    assert [s.scene_id for s in ok.scenes] == [sid_of(2)] and not ok.problems


def test_link_given_as_path_is_never_echoed(tmp_path, capfd):
    link = "https://dl.example.invalid/x/SECRETTOKENabc"
    assert x_lists.main(["--list", f"validation={link}", "--out", str(tmp_path / "m.json")]) == 2
    good = write(tmp_path / "lists" / "validation.txt", make_list([(sid_of(1), fake_digest(1))]))
    assert x_lists.main(["--list", f"validation={good}", "--out", link]) == 2
    so, se = capfd.readouterr()
    assert_clean(so, se)
    assert "is a link, not a file" in se
    base = ["--list", f"validation={good}", "--manifest", str(tmp_path / "m.json"), "--draw", str(tmp_path / "d.json"),
            "--dest", str(tmp_path / "data"), "--set", "D", "--scenes", sid_of(1)]
    for flag in ("--list", "--manifest", "--draw", "--dest", "--trash-dir"):
        args = list(base) + ([flag, link] if flag == "--trash-dir" else [])
        if flag != "--trash-dir":
            i = args.index(flag)
            args[i + 1] = f"validation={link}" if flag == "--list" else link
        assert x_download.main(args, trash_dir=tmp_path / "FakeTrash") == 2, flag
        so, se = capfd.readouterr()
        assert_clean(so, se)
        assert "is a link, not a file" in se, flag
    assert x_draw.main(["--manifest", link], project=tmp_path) == 2
    so, se = capfd.readouterr()
    assert_clean(so, se)


def test_lists_mirror_links_first_one_kept_in_memory_only():
    text = f"{FAKE_BASE}{sid_of(1)}.tar.gz?{QUERY}\thttps://mirror.example.invalid/{sid_of(1)}.tar.gz?{QUERY}\n" \
           f" checksum=sha-1={fake_digest(1)}\n out={sid_of(1)}.tar.gz\n"
    res = x_lists.parse_text(text, "validation", "validation.txt")
    assert not res.problems and len(res.scenes) == 1
    s = res.scenes[0]
    assert s.n_uris == 2 and s.uri.reveal().startswith(FAKE_BASE)
    assert_clean(repr(s), str(s.manifest_record()), json.dumps(s.manifest_record()))


def test_lists_cli_isolated_subprocess(tmp_path):
    good = write(tmp_path / "lists" / "validation.txt", make_list([(sid_of(i), fake_digest(i)) for i in range(4)]))
    bad = write(tmp_path / "lists" / "public.txt", f"{FAKE_BASE}x.tar.gz?{QUERY}\n  checksum=sha-1=zz\n")
    out = tmp_path / "m.json"
    r = run_child([str(SCRIPTS / "x_lists.py"), "--list", f"validation={good}", "--list", f"public={bad}", "--out",
                   str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and not out.exists()
    assert_clean(r.stdout, r.stderr)
    r = run_child([str(SCRIPTS / "x_lists.py"), "--list", f"validation={good}", "--out", str(out)],
                  capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and out.is_file()
    assert_clean(r.stdout, r.stderr)
    assert_files_clean(out)
    # a link mistyped as an argument is not echoed by argparse
    r = run_child([str(SCRIPTS / "x_lists.py"), "--list", f"validation={good}", "--out", str(tmp_path / "m2.json"),
                   f"{FAKE_BASE}y.tar.gz?{QUERY}"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2
    assert_clean(r.stdout, r.stderr)


# ---------------------------------------------------------------- x_draw

def toy_manifest(n_val: int, n_pub: int, val_ids=None, pub_ids=None) -> dict:
    val_ids = val_ids or [sid_of(i) for i in range(n_val)]
    pub_ids = pub_ids or [sid_of(1000 + i, "p") for i in range(n_pub)]
    scenes = [{"split": "validation", "scene_id": s, "sha1": fake_digest(i)} for i, s in enumerate(val_ids)]
    scenes += [{"split": "public", "scene_id": s, "sha1": fake_digest(500 + i)} for i, s in enumerate(pub_ids)]
    return {"scenes": scenes, "name_from_url": False}


@pytest.mark.s15(11)
def test_draw_order_matches_hand_computed_example():
    # default_rng(0).permutation(5) = [2, 4, 3, 0, 1]; permutation(7) = [2, 4, 3, 6, 5, 0, 1];
    # permutation(4) = [2, 0, 1, 3] (numpy PCG64; a change here would change every draw)
    assert x_draw.split_order(["e", "c", "a", "d", "b"]) == ["c", "e", "d", "a", "b"]
    assert x_draw.split_order(list("gfedcba")) == ["c", "e", "d", "g", "f", "a", "b"]
    # Python str order: upper case before lower case, 'a10' before 'a9'
    assert x_draw.split_order(["b1", "B2", "a10", "a9"]) == ["a9", "B2", "a10", "b1"]
    m = toy_manifest(5, 7, val_ids=list("edcba"), pub_ids=[c + "p" for c in "gfedcba"])
    d = x_draw.draw(m, d_size=3, t_size=4, timing_size=2, expected_counts=None)
    assert d["splits"]["validation"]["order"] == ["c", "e", "d", "a", "b"]
    assert d["D_initial"]["scenes"] == ["c", "e", "d"]
    assert d["T_initial"]["scenes"] == ["cp", "ep", "dp", "gp"]
    assert d["timing_initial"]["scenes"] == ["cp", "ep"]
    assert d["replacement_queue"] == {"validation": ["a", "b"], "public": ["fp", "ap", "bp"]}
    assert "D" not in d and "T" not in d and "timing" not in d  # final sets need the G0-X results
    assert "initial positions only" in d["initial_note"]


@pytest.mark.s15(11)
def test_draw_exact_call_sequence(monkeypatch):
    calls, gens = [], []
    real = np.random.default_rng

    class Spy:
        def __init__(self, g, idx):
            self.g, self.idx = g, idx

        def permutation(self, x):
            calls.append(("permutation", self.idx, x, type(x)))
            return self.g.permutation(x)

        def __getattr__(self, name):
            calls.append(("other", self.idx, name))
            return getattr(self.g, name)

    def fake_default_rng(*args, **kwargs):
        calls.append(("default_rng", args, kwargs))
        spy = Spy(real(*args, **kwargs), len(gens))
        gens.append(spy)
        return spy

    monkeypatch.setattr(np.random, "default_rng", fake_default_rng)
    m = toy_manifest(5, 7)
    x_draw.draw(m, d_size=3, t_size=4, timing_size=2, expected_counts=None)
    assert calls == [("default_rng", (0,), {}), ("permutation", 0, 5, int),
                     ("default_rng", (0,), {}), ("permutation", 1, 7, int)]
    assert len(gens) == 2 and gens[0] is not gens[1]


def _hash_lines(proj: Path, names, digests_override=None, omit=()) -> list[str]:
    lines = []
    for name in names:
        if name in omit:
            continue
        digest = (digests_override or {}).get(name, hashlib.sha256((proj / name).read_bytes()).hexdigest())
        lines.append(f"{digest}  {name}")
    return lines


def write_hash_file(proj: Path, digests_override=None, omit=(), extra_lines=("# rule version 4.0 freeze (test)",),
                    draw_sha256=None, v3_omit=None):
    """The version 3.0 record (V3_REQUIRED_LISTED) and the version 4.0 hash file (REQUIRED_LISTED), as the
    freezes wrote them: the v4 file records the SHA-256 of the v3 file and (draw_sha256) of the draw record
    logs/x_draw.json in comment lines (rule section 15, Integrity). digests_override and omit apply to the v4
    file, and to the v3 file too unless v3_omit is given."""
    v3 = ["# rule version 3.0 freeze (test)", "# frozen_at_utc: 2026-12-07T12:47:23Z"]
    v3 += _hash_lines(proj, x_draw.V3_REQUIRED_LISTED, digests_override, omit if v3_omit is None else v3_omit)
    write(proj / x_draw.V3_HASH_FILE, "\n".join(v3) + "\n")
    v3_sha = hashlib.sha256((proj / x_draw.V3_HASH_FILE).read_bytes()).hexdigest()
    lines = list(extra_lines) + ["# frozen_at_utc: 2026-12-08T08:32:01Z",
                                 f"# {x_draw.V3_HASH_FILE} (version 3.0, unchanged, verifies): {v3_sha}"]
    if draw_sha256 is not None:
        lines.append(f"# {x_draw.DRAW_RECORD_REL} (seeded draw run once under v3.0 at 2026-12-07T12:47:46Z, "
                     f"not repeated): {draw_sha256}")
    lines += _hash_lines(proj, x_draw.REQUIRED_LISTED, digests_override, omit)
    write(proj / x_draw.HASH_FILE, "\n".join(lines) + "\n")


def record_draw_in_v4(proj: Path, draw_path: Path) -> None:
    """Add the comment line with the SHA-256 of the draw file to the fake v4 hash file (as the version 4.0
    freeze recorded logs/x_draw.json); the rest of the file is kept."""
    hf = proj / x_draw.HASH_FILE
    digest = hashlib.sha256(Path(draw_path).read_bytes()).hexdigest()
    lines = [ln for ln in hf.read_text().splitlines() if not ln.startswith(f"# {x_draw.DRAW_RECORD_REL}")]
    lines.insert(1, f"# {x_draw.DRAW_RECORD_REL} (seeded draw run once under v3.0, not repeated): {digest}")
    write(hf, "\n".join(lines) + "\n")


def _fake_project(tmp_path, digests_override=None, omit=(), extra_lines=("# rule version 4.0 freeze (test)",),
                  manifest=None):
    """A fake project folder with the frozen files and the scene manifest (a dict, a file to copy, or
    the default toy manifest), frozen in ANALYSIS_RULE_v4.sha256 with the version 3.0 record
    ANALYSIS_RULE_v3.sha256 (stand-in AMENDMENT_3.md and ANALYSIS_RULE_v4.md included)."""
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    for name in x_draw.REQUIRED_LISTED:
        if name != x_draw.MANIFEST_REL:
            write(proj / name, f"content of {name}\n")
    if isinstance(manifest, (str, Path)):
        data = Path(manifest).read_text(encoding="utf-8")
    else:
        data = json.dumps(manifest if manifest is not None else toy_manifest(50, 150))
    write(proj / x_draw.MANIFEST_REL, data)
    write_hash_file(proj, digests_override, omit, extra_lines)
    return proj


def test_draw_guard_refuses_missing_hash_file(tmp_path, capfd):
    proj = tmp_path / "empty_project"
    proj.mkdir()
    man = write(tmp_path / "m.json", json.dumps(toy_manifest(50, 150)))
    assert x_draw.main(["--check-only"], project=proj) == 2
    assert x_draw.main(["--manifest", str(man), "--out", str(tmp_path / "d.json")], project=proj) == 2
    so, se = capfd.readouterr()
    assert "ANALYSIS_RULE_v4.sha256 not found" in se
    assert not (tmp_path / "d.json").exists()


def test_draw_guard_refuses_mismatching_hash_file(tmp_path, capfd):
    proj = _fake_project(tmp_path, digests_override={"PLAN.md": "0" * 64})
    assert x_draw.main(["--check-only"], project=proj) == 2
    assert "PLAN.md: hash differs" in capfd.readouterr().err
    with pytest.raises(x_draw.DrawRefused, match="AMENDMENT_2.md"):
        x_draw.verify_rule_hashes(_fake_project(tmp_path / "b", omit=("AMENDMENT_2.md",)))
    with pytest.raises(x_draw.DrawRefused, match="does not list xview3_manifest/manifest.json"):
        x_draw.verify_rule_hashes(_fake_project(tmp_path / "b2", omit=(x_draw.MANIFEST_REL,)))
    for i, new in enumerate(("AMENDMENT_3.md", "ANALYSIS_RULE_v4.md")):  # the two files that version 4.0 adds
        pr = _fake_project(tmp_path / f"new{i}", omit=(new,))
        with pytest.raises(x_draw.DrawRefused, match=f"ANALYSIS_RULE_v4.sha256 does not list {new}"):
            x_draw.verify_rule_hashes(pr)
        assert x_draw.main(["--check-only"], project=pr) == 2
        x_draw.verify_rule_hashes(pr, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED)  # the v3 record still verifies
        with pytest.raises(x_draw.DrawRefused, match=new):
            x_draw.verify_freeze(pr)
    proj_c = _fake_project(tmp_path / "c")
    (proj_c / "AMENDMENT_1.md").write_text("edited after the freeze\n")
    with pytest.raises(x_draw.DrawRefused, match="AMENDMENT_1.md: hash differs"):
        x_draw.verify_rule_hashes(proj_c)
    proj_d = _fake_project(tmp_path / "d")
    (proj_d / "ANALYSIS_RULE_v3.md").rename(proj_d / "moved.md")
    with pytest.raises(x_draw.DrawRefused, match="ANALYSIS_RULE_v3.md: missing"):
        x_draw.verify_rule_hashes(proj_d)
    proj_e = _fake_project(tmp_path / "e", extra_lines=("not a hash line",))
    with pytest.raises(x_draw.DrawRefused, match="line 1"):
        x_draw.verify_rule_hashes(proj_e)
    proj_f = _fake_project(tmp_path / "f")
    (proj_f / x_draw.MANIFEST_REL).write_text(json.dumps(toy_manifest(50, 149)))
    with pytest.raises(x_draw.DrawRefused, match="manifest.json: hash differs"):
        x_draw.verify_rule_hashes(proj_f)
    assert x_draw.REQUIRED_LISTED == ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md",
                                      "AMENDMENT_2.md", "ANALYSIS_RULE_v3.md", "AMENDMENT_3.md", "ANALYSIS_RULE_v4.md",
                                      "xview3_manifest/manifest.json")
    assert x_draw.V3_REQUIRED_LISTED == ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md",
                                         "AMENDMENT_2.md", "ANALYSIS_RULE_v3.md", "xview3_manifest/manifest.json")
    assert (x_draw.HASH_FILE, x_draw.V3_HASH_FILE) == ("ANALYSIS_RULE_v4.sha256", "ANALYSIS_RULE_v3.sha256")


def test_draw_constants_agree_with_rule_v4():
    """x_draw keeps no import of the package; its freeze constants equal those of sarscreen.rule_v4."""
    from sarscreen import rule_v3, rule_v4

    assert x_draw.HASH_FILE == rule_v4.RULE_HASH_FILE and x_draw.REQUIRED_LISTED == rule_v4.RULE_HASHED_FILES
    assert x_draw.V3_HASH_FILE == rule_v4.V3_RULE_HASH_FILE == rule_v3.RULE_HASH_FILE
    assert x_draw.V3_REQUIRED_LISTED == rule_v4.V3_RULE_HASHED_FILES == rule_v3.RULE_HASHED_FILES
    assert x_draw.DRAW_RECORD_REL == rule_v4.DRAW_RECORD and x_draw.MANIFEST_REL == rule_v4.SCENE_MANIFEST


def test_draw_check_needs_the_v4_file_and_the_verifying_v3_record(tmp_path, capfd):
    """Rule version 4.0, section 15 Integrity: every xView3 script refuses unless ANALYSIS_RULE_v4.sha256
    verifies; ANALYSIS_RULE_v3.sha256 is not edited and keeps verifying; the manifest line is the same."""
    proj = _fake_project(tmp_path / "ok")
    r = x_draw.verify_freeze(proj)
    assert r["hash_file"] == x_draw.HASH_FILE and list(r["files"]) == list(x_draw.REQUIRED_LISTED)
    assert r["frozen_at_utc"] == "2026-12-08T08:32:01Z"
    assert r["v3_record"]["hash_file"] == x_draw.V3_HASH_FILE and r["v3_record"]["ok"]
    assert r["recorded"] == {x_draw.V3_HASH_FILE: r["v3_record"]["hash_file_sha256"]}
    assert x_draw.main(["--check-only"], project=proj) == 0
    assert "ANALYSIS_RULE_v4.sha256" in capfd.readouterr().out
    # the v4 file missing although the v3 record verifies: refused (no xView3 run under version 3.0)
    p2 = _fake_project(tmp_path / "no_v4")
    (p2 / x_draw.HASH_FILE).unlink()
    x_draw.verify_rule_hashes(p2, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED)
    assert x_draw.main(["--check-only"], project=p2) == 2
    assert "ANALYSIS_RULE_v4.sha256 not found" in capfd.readouterr().err
    # the v3 record missing or failing: refused although the v4 file verifies
    p3 = _fake_project(tmp_path / "no_v3")
    (p3 / x_draw.V3_HASH_FILE).unlink()
    x_draw.verify_rule_hashes(p3)
    with pytest.raises(x_draw.DrawRefused, match="ANALYSIS_RULE_v3.sha256 not found"):
        x_draw.verify_freeze(p3)
    p4 = _fake_project(tmp_path / "v3_bad")
    write(p4 / x_draw.V3_HASH_FILE, (p4 / x_draw.V3_HASH_FILE).read_text().replace("ANALYSIS_RULE_v3.md", "x.md"))
    with pytest.raises(x_draw.DrawRefused, match="ANALYSIS_RULE_v3.sha256"):
        x_draw.verify_freeze(p4)
    # a manifest changed after the version 3.0 freeze, with a v4 file written for the new manifest: the two
    # manifest lines differ and the v3 record no longer verifies; refused
    p5 = _fake_project(tmp_path / "manifest")
    v3_text = (p5 / x_draw.V3_HASH_FILE).read_text()
    write(p5 / x_draw.MANIFEST_REL, json.dumps(toy_manifest(50, 150, val_ids=[sid_of(i + 3) for i in range(50)])))
    write_hash_file(p5)
    write(p5 / x_draw.V3_HASH_FILE, v3_text)
    x_draw.verify_rule_hashes(p5)  # the v4 file alone verifies
    with pytest.raises(x_draw.DrawRefused, match="ANALYSIS_RULE_v3.sha256"):
        x_draw.verify_freeze(p5)
    assert x_draw.main(["--check-only"], project=p5) == 2
    # comment lines recording two different values for one file are refused
    p6 = _fake_project(tmp_path / "twice")
    text = (p6 / x_draw.HASH_FILE).read_text()
    write(p6 / x_draw.HASH_FILE, f"# {x_draw.V3_HASH_FILE}: {'2' * 64}\n" + text)
    with pytest.raises(x_draw.DrawRefused, match="two SHA-256 values"):
        x_draw.verify_freeze(p6)


def test_draw_full_cli_with_frozen_sizes(tmp_path, capfd):
    m = toy_manifest(50, 150)
    proj = _fake_project(tmp_path, manifest=m)
    man = proj / x_draw.MANIFEST_REL
    assert x_draw.main(["--check-only"], project=proj) == 0
    out = tmp_path / "d.json"
    assert x_draw.main(["--out", str(out)], project=proj) == 0  # the frozen manifest is the default input
    d = json.loads(out.read_text())

    def by_hand(split):
        ids = sorted(r["scene_id"] for r in m["scenes"] if r["split"] == split)
        perm = np.random.default_rng(0).permutation(len(ids))
        return [ids[i] for i in perm]

    v, p = by_hand("validation"), by_hand("public")
    assert d["splits"]["validation"]["order"] == v and d["splits"]["public"]["order"] == p
    assert d["D_initial"]["scenes"] == v[:20] and d["T_initial"]["scenes"] == p[:30]
    assert d["timing_initial"]["scenes"] == p[:10]
    assert d["replacement_queue"]["validation"] == v[20:] and d["replacement_queue"]["public"] == p[30:]
    assert len(d["replacement_queue"]["public"]) == 120
    assert d["numpy_version"] == np.__version__
    assert d["manifest_file"] == x_draw.MANIFEST_REL
    assert d["manifest_sha256"] == hashlib.sha256(man.read_bytes()).hexdigest()
    assert d["rule_check"]["ok"] and set(d["rule_check"]["files"]) == set(x_draw.REQUIRED_LISTED)
    assert d["count_check"] == {"expected": {"validation": 50, "public": 150},
                                "observed": {"validation": 50, "public": 150}, "ok": True, "override": False}
    assert x_draw.main(["--out", str(out)], project=proj) == 2  # never overwritten
    assert x_draw.main(["--manifest", str(man), "--out", str(tmp_path / "d2.json")], project=proj) == 0
    assert json.loads((tmp_path / "d2.json").read_text())["splits"] == d["splits"]
    assert_clean(*capfd.readouterr())


def test_draw_reads_only_the_frozen_manifest(tmp_path, capfd):
    proj = _fake_project(tmp_path)
    other = write(tmp_path / "elsewhere" / "manifest.json", (proj / x_draw.MANIFEST_REL).read_text())
    assert x_draw.main(["--manifest", str(other), "--out", str(tmp_path / "d.json")], project=proj) == 2
    assert "only the frozen scene manifest" in capfd.readouterr().err and not (tmp_path / "d.json").exists()
    check = x_draw.verify_rule_hashes(proj)
    (proj / x_draw.MANIFEST_REL).write_text(json.dumps(toy_manifest(50, 150, val_ids=[sid_of(i + 7) for i in range(50)])))
    with pytest.raises(x_draw.DrawRefused, match="hash differs"):  # changed between the check and the read
        x_draw.read_frozen_manifest(proj, check)


def test_draw_refuses_count_mismatch_unless_overridden(tmp_path, capfd):
    proj = _fake_project(tmp_path, manifest=toy_manifest(49, 150))
    assert x_draw.main(["--out", str(tmp_path / "d.json")], project=proj) == 2
    err = capfd.readouterr().err
    assert "differ from the official" in err and "stop and ask the author" in err and "deviation" in err
    assert x_draw.main(["--out", str(tmp_path / "d.json"), "--allow-count-mismatch"], project=proj) == 0
    assert "deviation" in capfd.readouterr().out
    d = json.loads((tmp_path / "d.json").read_text())
    assert d["count_check"]["override"] is True and d["count_check"]["observed"]["validation"] == 49
    assert "DEVIATIONS.md" in d["count_check"]["deviation"]
    few = _fake_project(tmp_path / "few", manifest=toy_manifest(19, 150))
    assert x_draw.main(["--out", str(tmp_path / "e.json"), "--allow-count-mismatch"], project=few) == 2


@pytest.mark.s15(11)
def test_draw_final_sets_follow_the_order_and_results():
    """Rule section 1 (test 11): a replacement keeps its own position; D order, T order, D1, D2 and the
    timing subset are functions of the orders and the results; the C-X2 cut removes the last positions."""
    m = toy_manifest(8, 9)
    d = x_draw.draw(m, d_size=4, t_size=5, timing_size=2, expected_counts=None)
    v, p = d["splits"]["validation"]["order"], d["splits"]["public"]["order"]
    kw = {"d_size": 4, "t_size": 5, "timing_size": 2, "d1_size": 2, "t_min": 3}
    res = {v[0]: "pass", v[1]: "fail", v[2]: "pass", v[3]: "not_received", v[4]: "pass", v[5]: "pass", v[6]: "pass"}
    res.update({p[0]: "fail", p[1]: "pass", p[2]: "pass", p[3]: "pass", p[4]: "pass", p[5]: "pass", p[6]: "pass"})
    f = x_draw.final_sets(d, res, **kw)
    assert f["D_order"] == [v[0], v[2], v[4], v[5]]       # v[6] is never reached: D is complete at v[5]
    assert f["D1"] == [v[0], v[2]] and f["D2"] == [v[4], v[5]]
    assert f["T_order"] == [p[1], p[2], p[3], p[4], p[5]] and f["timing"] == [p[1], p[2]] and f["T_end"] is None
    # the provenance of a replacement plays no part: only positions and results
    cut = dict(res)
    for s in (p[4], p[5], p[6]):
        cut.pop(s)
    f2 = x_draw.final_sets(d, cut, t_cut=True, **kw)
    assert f2["T_order"] == [p[1], p[2], p[3]] and f2["T_end"] == "cut under contingent C-X2"
    with pytest.raises(x_draw.DrawRefused, match="not complete"):
        x_draw.final_sets(d, cut, **kw)                   # without a cut an unresolved position ends T
    few = dict(cut)
    few.pop(p[3])
    with pytest.raises(x_draw.DrawRefused, match="stop and ask the author"):
        x_draw.final_sets(d, few, t_cut=True, **kw)       # a cut never below t_min
    ex = dict(res)
    for s in p[4:]:
        ex[s] = "fail"
    f3 = x_draw.final_sets(d, ex, **kw)                   # public order exhausted with t_min..t_size-1 scenes
    assert f3["T_order"] == [p[1], p[2], p[3]] and f3["T_end"] == "public order exhausted"
    dfail = dict(res)
    for s in v[4:]:
        dfail[s] = "fail"
    with pytest.raises(x_draw.DrawRefused, match="stop and ask the author"):
        x_draw.final_sets(d, dfail, **kw)                 # validation order exhausted


def test_lists_to_draw_pipeline_carries_no_link(tmp_path, capfd):
    val = [(sid_of(i), fake_digest(i)) for i in range(50)]
    pub = [(sid_of(1000 + i, "p"), fake_digest(1000 + i)) for i in range(150)]
    v = write(tmp_path / "lists" / "validation.txt", make_list(val))
    p = write(tmp_path / "lists" / "public.txt", make_list(pub))
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={v}", "--list", f"public={p}", "--out", str(man)]) == 0
    proj = _fake_project(tmp_path, manifest=man)
    out = tmp_path / "d.json"
    assert x_draw.main(["--out", str(out)], project=proj) == 0
    assert_clean(*capfd.readouterr())
    assert_files_clean(proj / x_draw.MANIFEST_REL, out)


# ---------------------------------------------------------------- x_download

def prepare(tmp_path, monkeypatch, man, *, d_size=None, t_size=1, timing_size=1, n_pub=3):
    """Freeze a fake project whose scene manifest is `man` (public scenes, in no list, are added if it has
    none), and write a draw made exactly as x_draw makes it, with small sizes that the downloader also
    uses. D defaults to every validation scene. Returns (frozen manifest path, draw path, project)."""
    m = json.loads(Path(man).read_text())
    if not any(r["split"] == "public" for r in m["scenes"]):
        m["scenes"] += [{"split": "public", "scene_id": sid_of(900 + i, "p"), "sha1": fake_digest(900 + i)}
                        for i in range(n_pub)]
    n_val = sum(r["split"] == "validation" for r in m["scenes"])
    params = {"d_size": n_val if d_size is None else d_size, "t_size": t_size, "timing_size": timing_size,
              "expected_counts": None}
    monkeypatch.setattr(x_download, "DRAW_PARAMS", params)
    proj = _fake_project(tmp_path, manifest=m)
    frozen = proj / x_draw.MANIFEST_REL
    v3_check = x_draw.verify_rule_hashes(proj, x_draw.V3_HASH_FILE, x_draw.V3_REQUIRED_LISTED)
    d = {"tool": "scripts/x_draw.py", "rule_check": v3_check,  # made under the version 3.0 freeze, as the real one
         "manifest_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(), **x_draw.draw(m, **params)}
    dp = write(Path(man).with_name(Path(man).stem + "_draw.json"), json.dumps(d))
    record_draw_in_v4(proj, dp)  # the version 4.0 freeze records the SHA-256 of the draw record
    return frozen, dp, proj


def dl(lst, man, dp, dest, *rest, split="validation"):
    args = ["--list", f"{split}={lst}", "--manifest", str(man), "--draw", str(dp), "--dest", str(dest)]
    if "--set" not in rest:
        args += ["--set", "D" if split == "validation" else "T"]
    return args + list(rest)


def log_lines(path: Path, status=None) -> list[dict]:
    recs = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    return [r for r in recs if status is None or r.get("status") == status]


def fails(dest: Path) -> list[dict]:
    return log_lines(dest / "download_failures.jsonl", "failed")


def g0x(dest: Path, sid: str, split: str = "validation", failed=()) -> None:
    """A G0-X result line as the G0-X tooling writes it."""
    rec = {"scene": sid, "split": split, "passed": not failed, "failed_items": list(failed)}
    with open(dest / "g0x_scene_results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def plain_tar(sid: str, names=("VV_dB.tif", "VH_dB.tif"), size: int = 10240) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        d = tarfile.TarInfo(sid)
        d.type, d.mode = tarfile.DIRTYPE, 0o755
        tar.addfile(d)
        for k, name in enumerate(names):
            ti = tarfile.TarInfo(f"{sid}/{name}")
            ti.size, ti.mode = size, 0o644
            tar.addfile(ti, io.BytesIO(bytes([k + 1]) * size))
    return buf.getvalue()


def data_end(tar_bytes: bytes) -> int:
    """Offset of the first byte after the last member's (padded) data."""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        m = tf.getmembers()[-1]
    return m.offset_data + -(-m.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE


@pytest.mark.s15(10)
def test_download_accepts_matching_scene(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(1)
    data = make_scene_tgz(sid)
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    real_open = builtins.open

    def no_raster_reads(file, mode="r", *a, **k):  # data blindness: no raster is ever opened for reading
        if str(file).endswith(".tif") and not any(c in mode for c in "wax"):
            raise AssertionError("a raster was opened for reading")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", no_raster_reads)
    monkeypatch.setattr(io, "open", no_raster_reads)
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 0, err
    assert "D is complete" in out
    final = dest / "validation" / sid
    assert (final / sid / "VV_dB.tif").stat().st_size == 600_000
    assert (final / sid / "VH_dB.tif").stat().st_size == 300_000
    assert not (dest / ".partial" / sid).exists() and trash_entries(trash) == []
    recs = log_lines(dest / "download_log.jsonl")
    assert len(recs) == 1
    r = recs[0]
    assert r["scene"] == sid and r["split"] == "validation" and r["bytes"] == len(data) and r["sha1"] == sha1(data)
    assert r["selected_as"] == "D" and r["position"] == 1 and "replacement_for" not in r
    assert r["gzip_members"] == 1 and r["trailing_bytes"] == 0 and r["gzip_padding_bytes"] == 0
    assert r["tar_end_nul_bytes"] >= 2 * tarfile.BLOCKSIZE
    assert r["n_files"] == 3 and {f["path"] for f in r["files"]} == {f"{sid}/VV_dB.tif", f"{sid}/VH_dB.tif",
                                                                      f"{sid}/bathymetry.tif"}
    assert r["seconds"] >= 0 and r["attempt"] == 1 and x_download._parse_utc(r["started_utc"]) is not None
    assert_files_clean(dest / "download_log.jsonl", man)
    assert server.hits == [f"/xview3/{sid}.tar.gz"]


def test_download_with_names_from_link_paths(tmp_path, server, trash, capfd, monkeypatch):
    """The real list format: a link line and one checksum line, no out= option."""
    sid = sid_of(15)
    data = make_scene_tgz(sid, size=80_000)
    server.routes[f"/xview3/{sid}.tar.gz"] = ("ok", data)
    lst = write(tmp_path / "lists" / "validation.txt",
                f"{local_base(server)}{sid}.tar.gz?{QUERY}\n checksum=sha-1={sha1(data)}\n")
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(man), "--name-from-url"]) == 0
    assert_clean(*capfd.readouterr())
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    rc, _, err = run_download(capfd, dl(lst, man, dp, tmp_path / "data"), trash, proj)
    assert rc == 0, err
    assert (tmp_path / "data" / "validation" / sid / sid / "VV_dB.tif").stat().st_size == 80_000


def test_download_skips_already_accepted(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(2)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    args = dl(lst, man, dp, dest, "--scenes", sid)
    assert run_download(capfd, args, trash, proj)[0] == 0
    rc, out, _ = run_download(capfd, args, trash, proj)
    assert rc == 0 and "already accepted" in out
    assert len(server.hits) == 1
    assert len((dest / "download_log.jsonl").read_text().splitlines()) == 1
    # a received scene is never streamed again, also after its folder was removed (D's rasters in phase 1)
    (dest / "validation" / sid).rename(tmp_path / "moved")
    rc, out, _ = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out and len(server.hits) == 1


def test_download_conflict_folder_without_log_is_not_touched(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(3)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    (dest / "validation" / sid).mkdir(parents=True)
    (dest / "validation" / sid / "keep.txt").write_text("author's file")
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 1 and "CONFLICT" in err and server.hits == []
    assert (dest / "validation" / sid / "keep.txt").read_text() == "author's file"


@pytest.mark.s15(10)
def test_download_two_sha1_mismatches_fail_item_2(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(4)
    data = make_scene_tgz(sid)
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", sha1(b"something else"))])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    # the only validation scene fails G0-X item 2, so the order is exhausted before D is complete
    assert rc == x_download.EXIT_ASK and "SHA-1" in err and "fails G0-X item 2" in err
    assert "stop and ask the author" in err
    assert not (dest / "validation" / sid).exists()
    assert not (dest / ".partial" / sid).exists()
    moved = trash_entries(trash)
    assert len(moved) == 2 and all(n.startswith(f"x_download_{sid}_a") for n in moved)
    assert any((trash / n / sid / "VV_dB.tif").exists() for n in moved)  # moved, never deleted
    f = fails(dest)
    assert [x["kind"] for x in f] == ["sha1_mismatch", "sha1_mismatch"] and [x["attempt"] for x in f] == [1, 2]
    assert {x["selected_as"] for x in f} == {"D"} and {x["position"] for x in f} == {1}
    assert all(x_download._parse_utc(x["started_utc"]) for x in f)
    res = log_lines(dest / "download_failures.jsonl", "resolved")
    assert [(r["scene"], r["outcome"]) for r in res] == [(sid, "failed_item2")]
    assert not (dest / "download_log.jsonl").exists()
    assert len(server.hits) == 2
    rc, _, _ = run_download(capfd, dl(lst, man, dp, dest), trash, proj)  # resolved: never streamed again
    assert rc == x_download.EXIT_ASK and len(server.hits) == 2
    assert_files_clean(dest / "download_failures.jsonl")


@pytest.mark.s15(10)
@pytest.mark.parametrize("mode", ["truncate", "truncate_nolength"])
def test_download_rejects_truncated_stream(tmp_path, server, trash, capfd, monkeypatch, mode):
    sid = sid_of(5)
    data = make_scene_tgz(sid)
    lst, man = serve_scenes(server, tmp_path, [(sid, data, mode, None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 1 and "Streaming stops at this position" in err and "not received yet" in err
    assert not (dest / "validation" / sid).exists()
    assert len(trash_entries(trash)) == 2 and len(server.hits) == 2
    assert [f["kind"] for f in fails(dest)] == ["transfer", "transfer"]
    assert_files_clean(dest / "download_failures.jsonl")


@pytest.mark.parametrize("first", ["transfer_then_mismatch", "mismatch_then_transfer"])
def test_download_mismatches_and_transfer_failures_are_counted_apart(tmp_path, server, trash, capfd, monkeypatch,
                                                                     first):
    """One SHA-1 mismatch next to a transfer failure neither fails the scene nor ends its streaming."""
    sid = sid_of(16)
    good = make_scene_tgz(sid, size=30_000)
    bad = make_scene_tgz(sid, seed=5, size=30_000)
    seq = [("truncate", good), ("ok", bad)] if first == "transfer_then_mismatch" else [("ok", bad), ("truncate", good)]
    lst, man = serve_scenes(server, tmp_path, [(sid, b"", "ok", sha1(good))])
    server.routes[f"/xview3/{sid}.tar.gz"] = ("seq", seq + [("ok", good)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0, err
    kinds = [f["kind"] for f in fails(dest)]
    assert sorted(kinds) == ["sha1_mismatch", "transfer"]
    assert [r["scene"] for r in log_lines(dest / "download_log.jsonl")] == [sid]
    assert log_lines(dest / "download_log.jsonl")[0]["attempt"] == 3 and len(server.hits) == 3


@pytest.mark.s15(10)
def test_download_transfer_failures_need_three_and_24_hours(tmp_path, server, trash, capfd, monkeypatch):
    sids = [sid_of(90 + i) for i in range(3)]
    order = x_draw.split_order(sids)
    lst, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", None)
                                               for i, s in enumerate(order)])
    server.routes[f"/xview3/{order[0]}.tar.gz"] = ("forbidden", b"")
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    t0 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}
    monkeypatch.setattr(x_download, "_now", lambda: clock["now"])
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 1 and "not received yet" in err and "links expired" in err
    clock["now"] = t0 + timedelta(hours=1)  # a later run, still inside 24 h of the first attempt
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 1 and "not received yet" in err
    assert [f["attempt"] for f in fails(dest)] == [1, 2, 3, 4] and {f["kind"] for f in fails(dest)} == {"transfer"}
    clock["now"] = t0 + timedelta(hours=24)  # the next failure is 24 h after the first attempt
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0, err
    assert "not received (5 transfer failures" in err and "D is complete" in out
    res = log_lines(dest / "download_failures.jsonl", "resolved")
    assert [(r["scene"], r["outcome"]) for r in res] == [(order[0], "not_received")]
    acc = log_lines(dest / "download_log.jsonl")
    assert [(r["scene"], r["position"], r["selected_as"]) for r in acc] == [(order[1], 2, "replacement")]
    assert server.hits == [f"/xview3/{order[0]}.tar.gz"] * 5 + [f"/xview3/{order[1]}.tar.gz"]


def test_download_three_consecutive_not_received_stop_for_the_author(tmp_path, server, trash, capfd, monkeypatch):
    sids = [sid_of(110 + i) for i in range(4)]
    order = x_draw.split_order(sids)
    lst, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", None)
                                               for i, s in enumerate(order)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    dest.mkdir()
    t0 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
    with open(dest / "download_failures.jsonl", "w", encoding="utf-8") as f:
        for pos, sid in enumerate(order[:3], 1):
            for h in (0, 1, 25):
                t = x_download._utc(t0 + timedelta(hours=h))
                f.write(json.dumps({"status": "failed", "scene": sid, "split": "validation", "position": pos,
                                    "kind": "transfer", "started_utc": t, "utc": t}) + "\n")
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == x_download.EXIT_ASK and "3 consecutive positions" in err and "stop and ask the author" in err
    assert server.hits == []


def _bad_member(kind: str, sid: str, tmp_path: Path):
    if kind == "dotdot":
        return tarfile.TarInfo("../evil"), b"bad"
    if kind == "dotdot_inner":
        return tarfile.TarInfo(f"{sid}/../../evil"), b"bad"
    if kind == "absolute":
        return tarfile.TarInfo(str(tmp_path / "abs_evil")), b"bad"
    ti = tarfile.TarInfo(f"{sid}/odd")
    if kind == "symlink":
        ti.type, ti.linkname = tarfile.SYMTYPE, str(tmp_path / "evil_target")
    elif kind == "hardlink":
        ti.type, ti.linkname = tarfile.LNKTYPE, f"{sid}/VV_dB.tif"
    elif kind == "fifo":
        ti.type = tarfile.FIFOTYPE
    elif kind == "device":
        ti.type = tarfile.CHRTYPE
    return ti, None


AUTHENTIC = "the archive itself is like this"


@pytest.mark.parametrize("kind", ["dotdot", "dotdot_inner", "absolute", "symlink", "hardlink", "fifo", "device"])
def test_download_rejects_unsafe_members(tmp_path, server, trash, capfd, monkeypatch, kind):
    sid = sid_of(6)
    data = make_scene_tgz(sid, extra=[_bad_member(kind, sid, tmp_path)])
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "work" / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == x_download.EXIT_ASK  # author decision S1 (7): the extractor-refusal halt is a stop (exit 4)
    assert AUTHENTIC in err and "streaming halts" in err  # stream hashed to the end, SHA-1 matched: no retry
    assert len(server.hits) == 1 and len(trash_entries(trash)) == 1
    assert not (dest / "validation" / sid).exists()
    for p in (tmp_path / "evil", tmp_path / "work" / "evil", tmp_path / "abs_evil", tmp_path / "evil_target"):
        assert not p.exists() and not p.is_symlink()
    moved = trash / trash_entries(trash)[0]
    assert not any(q.is_symlink() for q in moved.rglob("*"))
    assert [f["kind"] for f in fails(dest)] == ["archive_refused"]


@pytest.mark.s15(10)
def test_download_refused_archive_halts_until_item_3_is_recorded(tmp_path, server, trash, capfd, monkeypatch):
    sids = [sid_of(120), sid_of(121)]
    order = x_draw.split_order(sids)
    bad = make_scene_tgz(order[0], extra=[_bad_member("symlink", order[0], tmp_path)], size=20_000)
    lst, man = serve_scenes(server, tmp_path, [(order[0], bad, "ok", None),
                                               (order[1], make_scene_tgz(order[1], seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == x_download.EXIT_ASK and "G0-X item 3" in err
    rc, _, _ = run_download(capfd, dl(lst, man, dp, dest), trash, proj)  # still halted: streamed again
    assert rc == x_download.EXIT_ASK and server.hits.count(f"/xview3/{order[0]}.tar.gz") == 2
    g0x(dest, order[0], failed=[3])  # the extractor was checked and no implementation error was found
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0, err
    acc = log_lines(dest / "download_log.jsonl")
    assert [(r["scene"], r["position"], r["selected_as"]) for r in acc] == [(order[1], 2, "replacement")]


def test_download_member_checks_unit():
    for name in ("../x", "a/../../x", "/etc/x", "a\\b", "C:/x"):
        with pytest.raises(x_download.UnsafeArchive) as ei:
            x_download.member_path(tarfile.TarInfo(name))
        assert_clean(ei.value.safe)
    assert x_download.member_path(tarfile.TarInfo("./a/b.tif")) == "a/b.tif"
    root = tarfile.TarInfo(".")
    root.type = tarfile.DIRTYPE
    assert x_download.member_path(root) is None


# ---- archive completeness (multi-member gzip, early end markers, trailing bytes)

def test_gunzip_reader_reads_every_member_byte_by_byte():
    a, b = b"first member " * 300, b"second member " * 400

    class OneByte:
        def __init__(self, data):
            self.data, self.i = data, 0

        def read(self, n=-1):
            out = self.data[self.i:self.i + 1]
            self.i += len(out)
            return out

    gz = x_download.GunzipReader(OneByte(gzip.compress(a) + b"\x00" * 7 + gzip.compress(b) + b"JUNK"))
    out = b"".join(iter(lambda: gz.read(1000), b""))
    assert out == a + b and gz.members == 2 and gz.padding_bytes == 7 and gz.trailing_bytes >= 1
    cut = x_download.GunzipReader(io.BytesIO(gzip.compress(a)[:-10]))
    with pytest.raises(EOFError):
        while cut.read(1000):
            pass
    with pytest.raises(tarfile.ReadError):
        x_download.GunzipReader(io.BytesIO(b"not gzip at all")).read(100)


def test_download_multimember_gzip_extracts_every_member(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(70)
    full = plain_tar(sid)
    cut = 3 * tarfile.BLOCKSIZE + 10240 - tarfile.BLOCKSIZE  # after the first file, before the second header
    data = gzip.compress(full[:cut]) + gzip.compress(full[cut:])
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:  # the reference reader sees both files
        assert len([m for m in tf.getmembers() if m.isfile()]) == 2
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 0, err
    assert sorted(p.name for p in (dest / "validation" / sid / sid).iterdir()) == ["VH_dB.tif", "VV_dB.tif"]
    r = log_lines(dest / "download_log.jsonl")[0]
    assert r["gzip_members"] == 2 and r["n_files"] == 2 and r["tar_end_nul_bytes"] >= 2 * tarfile.BLOCKSIZE
    assert "2 gzip member(s)" in out


@pytest.mark.parametrize("layout", ["concatenated", "garbage_header", "no_end_marker", "concatenated_members"])
def test_download_refuses_incomplete_archive_layouts(tmp_path, server, trash, capfd, monkeypatch, layout):
    """tarfile ends its member loop silently at these layouts; the end check refuses them instead."""
    sid = sid_of(71)
    a = plain_tar(sid)
    end = data_end(a)
    second = plain_tar(sid, names=("extra.tif",))
    raw = {"concatenated": a + second,
           "garbage_header": a[:end] + b"\x01" * tarfile.BLOCKSIZE + a[end:],
           "no_end_marker": a[:end]}.get(layout)
    data = gzip.compress(a) + gzip.compress(second) if layout == "concatenated_members" else gzip.compress(raw)
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == x_download.EXIT_ASK and AUTHENTIC in err and "end-of-archive marker" in err
    assert len(server.hits) == 1 and not (dest / "validation" / sid).exists()
    assert [f["kind"] for f in fails(dest)] == ["archive_refused"]


def test_download_trailing_bytes_after_gzip_are_hashed_and_logged(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(72)
    junk = b"TRAILINGJUNK" * 10
    data = gzip.compress(plain_tar(sid)) + b"\x00" * 100 + junk
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 0, err
    r = log_lines(dest / "download_log.jsonl")[0]
    assert r["sha1"] == sha1(data) and r["bytes"] == len(data)
    assert r["gzip_members"] == 1 and r["gzip_padding_bytes"] == 100 and r["trailing_bytes"] == len(junk)
    assert f"{len(junk)} trailing byte(s)" in out


# ---- names the file system would merge, local write errors

@pytest.mark.parametrize("kind", ["case", "unicode", "under_file", "dir_over_file"])
def test_download_name_collisions_are_unsafe_not_retried(tmp_path, server, trash, capfd, monkeypatch, kind):
    sid = sid_of(73)
    if kind == "case":
        extra = [(tarfile.TarInfo(f"{sid}/vv_db.tif"), b"abc")]
    elif kind == "unicode":
        extra = [(tarfile.TarInfo(f"{sid}/caf\u00e9.tif"), b"a"), (tarfile.TarInfo(f"{sid}/cafe\u0301.tif"), b"b")]
    elif kind == "under_file":
        extra = [(tarfile.TarInfo(f"{sid}/VV_dB.tif/x"), b"a")]
    else:
        d = tarfile.TarInfo(f"{sid}/vh_DB.TIF")
        d.type = tarfile.DIRTYPE
        extra = [(d, None)]
    data = make_scene_tgz(sid, extra=extra, size=20_000)
    lst, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == x_download.EXIT_ASK and AUTHENTIC in err and "sizes differ" not in err
    assert len(server.hits) == 1
    assert [f["kind"] for f in fails(dest)] == ["archive_refused"]


def test_download_local_write_error_is_not_retried(tmp_path, server, trash, capfd, monkeypatch):
    first, second = x_draw.split_order([sid_of(74), sid_of(75)])
    long_name = "a" * 300 + ".tif"  # longer than a file name may be: the write fails on this machine
    lst, man = serve_scenes(server, tmp_path, [
        (first, make_scene_tgz(first, extra=[(tarfile.TarInfo(f"{first}/{long_name}"), b"abc")], size=20_000), "ok",
         None),
        (second, make_scene_tgz(second, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 1 and "not a transfer error" in err and "fix the cause" in err
    assert server.hits == [f"/xview3/{first}.tar.gz"]  # no retry, and strict order: the next scene waits
    assert [f["kind"] for f in fails(dest)] == ["local"]
    assert not (dest / "download_log.jsonl").exists()


def test_download_no_space_while_writing_stops_like_the_disk_guard(tmp_path, server, trash, capfd, monkeypatch):
    first, second = x_draw.split_order([sid_of(76), sid_of(77)])
    lst, man = serve_scenes(server, tmp_path, [(first, make_scene_tgz(first, size=20_000), "ok", None),
                                               (second, make_scene_tgz(second, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    real_extract = tarfile.TarFile.extract

    def extract(self, member, *a, **k):
        if member.isfile():
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_extract(self, member, *a, **k)

    monkeypatch.setattr(tarfile.TarFile, "extract", extract)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 3 and "no space left" in err and "C-X2" in err
    assert server.hits == [f"/xview3/{first}.tar.gz"]  # no retry, the next scene never starts
    assert [f["kind"] for f in fails(dest)] == ["disk"]


# ---- disk guard (C-X2)

class _Usage:
    def __init__(self, free):
        self.total, self.used, self.free = 1000 * x_download.GiB, 0, free


def test_download_disk_guard_stops_before_any_request(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(7)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage(10 * x_download.GiB))
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 3 and "C-X2" in err and "disk guard" in err
    assert "streaming pauses until the author frees space" in err and "not a deviation" in err
    assert server.hits == [] and trash_entries(trash) == []
    assert not (dest / ".partial" / sid).exists()


def test_download_start_threshold_is_75_gib_plus_one_scene(tmp_path, server, trash, capfd, monkeypatch):
    """C-X2: a scene starts only if free space minus 3 GiB is at least 75 GiB."""
    assert x_download.START_FREE_BYTES == 78 * x_download.GiB
    sid = sid_of(78)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage(78 * x_download.GiB - 1))
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 3 and "C-X2" in err and server.hits == []
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage(78 * x_download.GiB))
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 0, err


def test_download_disk_guard_during_stream(tmp_path, server, trash, capfd, monkeypatch):
    first, second = x_draw.split_order([sid_of(8), sid_of(9)])
    lst, man = serve_scenes(server, tmp_path, [(first, make_scene_tgz(first, size=2_000_000), "ok", None),
                                               (second, make_scene_tgz(second, seed=2), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    calls = []

    def usage(p):
        calls.append(p)
        return _Usage(900 * x_download.GiB if len(calls) == 1 else 59 * x_download.GiB)

    monkeypatch.setattr(x_download.shutil, "disk_usage", usage)
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 3 and "C-X2" in err
    assert len(server.hits) == 1  # no retry, and the second scene never starts
    assert len(trash_entries(trash)) == 1 and not (dest / "validation" / first).exists()
    assert [f["kind"] for f in fails(dest)] == ["disk"]  # a failed check, not a transfer failure


def test_download_disk_guard_before_each_member(tmp_path, server, trash, capfd, monkeypatch):
    """A member is written only if 60 GiB stay free after it (the periodic check alone would pass here)."""
    sid = sid_of(79)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid, size=2_000_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    calls = []

    def usage(p):
        calls.append(p)
        return _Usage(900 * x_download.GiB if len(calls) == 1 else 60 * x_download.GiB + (1 << 20))

    monkeypatch.setattr(x_download.shutil, "disk_usage", usage)
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 3 and "disk guard" in err and len(server.hits) == 1
    moved = trash / trash_entries(trash)[0]
    assert not list(moved.rglob("VV_dB.tif"))  # the 2 MB member was never written


# ---- transfer errors, redirects, interrupts, dry runs

def test_download_server_error_is_reduced_to_status(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(10)
    lst, man = serve_scenes(server, tmp_path, [(sid, b"", "forbidden", fake_digest(10))])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 1 and "server status 403" in err and "links expired" in err
    assert len(server.hits) == 2 and len(trash_entries(trash)) == 2
    assert_files_clean(dest / "download_failures.jsonl")


def test_download_redirect_to_plain_remote_link_refused(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(11)
    lst, man = serve_scenes(server, tmp_path, [(sid, f"http://downloads.example.invalid/{sid}.tar.gz?{QUERY}",
                                                "redirect", fake_digest(11))])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 1 and "redirect refused" in err and "not a transfer failure" in err
    assert len(server.hits) == 1  # a refused redirect is not retried
    f = fails(dest)
    assert [x["kind"] for x in f] == ["refused"]  # not a transfer failure under rule section 1, not an attempt
    assert f[0]["transfer_failure"] is False and f[0]["rule_attempt"] is False
    assert_files_clean(dest / "download_failures.jsonl")


@pytest.mark.s15(10)
def test_download_interrupt_moves_partial_to_trash(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(12)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid, size=2_000_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    real_read = x_download.HashingReader.read

    def read(self, n=-1):
        if self.n > 300_000:
            raise KeyboardInterrupt
        return real_read(self, n)

    monkeypatch.setattr(x_download.HashingReader, "read", read)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert rc == 130 and "interrupted" in err
    assert len(trash_entries(trash)) == 1 and not (dest / ".partial" / sid).exists()
    assert not (dest / "validation" / sid).exists()
    assert fails(dest) == []  # an interrupt by the operator is no attempt


def test_download_dry_run_has_no_network_and_writes_nothing(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(13)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    rc, out, _ = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid, "--dry-run"), trash, proj)
    assert rc == 0 and "dry run" in out and "links passing the link rule (TLS; plain links only to this machine): 1 of 1" in out
    assert server.hits == [] and not dest.exists() and trash_entries(trash) == []


def test_download_dry_run_with_tls_links(tmp_path, trash, capfd, monkeypatch):
    sids = [sid_of(20), sid_of(21)]
    lst = write(tmp_path / "lists" / "validation.txt", make_list([(s, fake_digest(i)) for i, s in enumerate(sids)]))
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(man)]) == 0
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    rc, out, _ = run_download(capfd, dl(lst, man, dp, tmp_path / "data", "--dry-run"), trash, proj)
    assert rc == 0 and "1 of 1" not in out and "this machine): 2 of 2" in out and "2 to download" in out


def test_download_fresh_list_disagreeing_with_the_manifest_stops_for_the_author(tmp_path, server, trash, capfd,
                                                                                monkeypatch):
    sid = sid_of(14)
    data = make_scene_tgz(sid)
    _, man = serve_scenes(server, tmp_path, [(sid, data, "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    fresh = write(tmp_path / "fresh" / "validation.txt",
                  make_list([(sid, sha1(b"another archive"))], base=local_base(server)))
    rc, _, err = run_download(capfd, dl(fresh, man, dp, tmp_path / "data", "--scenes", sid), trash, proj)
    assert rc == x_download.EXIT_ASK and "differs from the frozen scene manifest" in err
    assert "stop and ask the author" in err and server.hits == []
    lacking = write(tmp_path / "fresh2" / "validation.txt", make_list([(sid_of(98), fake_digest(98))],
                                                                       base=local_base(server)))
    rc, _, err = run_download(capfd, dl(lacking, man, dp, tmp_path / "data"), trash, proj)
    assert rc == x_download.EXIT_ASK and "does not hold this scene" in err and server.hits == []
    rc, _, err = run_download(capfd, dl(fresh, man, dp, tmp_path / "data", "--scenes", sid_of(99)), trash, proj)
    assert rc == 2 and "not a position of the validation order" in err


# ---- the protocol around the draw (freeze, frozen manifest, recomputed draw, split order, phases)

def serve_two(srv, tmp_path, val, pub):
    """Both lists and one manifest made from them by x_lists. val, pub: lists of (sid, data, digest or None)."""
    for sid, data, _ in val + pub:
        srv.routes[f"/xview3/{sid}.tar.gz"] = ("ok", data)
    lv = write(tmp_path / "lists" / "validation.txt",
               make_list([(s, dg or sha1(d)) for s, d, dg in val], base=local_base(srv)))
    lp = write(tmp_path / "lists" / "public.txt",
               make_list([(s, dg or sha1(d)) for s, d, dg in pub], base=local_base(srv)))
    man = tmp_path / "m_both.json"
    assert x_lists.main(["--list", f"validation={lv}", "--list", f"public={lp}", "--out", str(man)]) == 0
    return lv, lp, man


@pytest.mark.s15(10)
def test_download_D_then_T_in_phase_order(tmp_path, server, trash, capfd, monkeypatch):
    vids = [sid_of(30 + i) for i in range(4)]
    pids = [sid_of(130 + i, "p") for i in range(3)]
    porder = x_draw.split_order(pids)
    val = [(s, make_scene_tgz(s, seed=i, size=20_000), None) for i, s in enumerate(vids)]
    pub = [(s, make_scene_tgz(s, seed=10 + i, size=20_000), sha1(b"x") if s == porder[1] else None)
           for i, s in enumerate(pids)]
    lv, lp, man0 = serve_two(server, tmp_path, val, pub)
    man, dp, proj = prepare(tmp_path, monkeypatch, man0, d_size=2, t_size=3, timing_size=1)
    d = json.loads(dp.read_text())
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lv, man, dp, dest, "--set", "D"), trash, proj)
    assert rc == 0 and "D is complete" in out, err
    recs = log_lines(dest / "download_log.jsonl")
    assert [r["scene"] for r in recs] == d["D_initial"]["scenes"] and {r["selected_as"] for r in recs} == {"D"}
    assert [r["position"] for r in recs] == [1, 2]
    hits = len(server.hits)
    rc, _, err = run_download(capfd, dl(lp, man, dp, dest, split="public"), trash, proj)
    assert rc == 2 and "phase 2 (T) starts only after" in err and "G0-X" in err
    for sid in d["D_initial"]["scenes"]:
        g0x(dest, sid)
    rc, _, err = run_download(capfd, dl(lp, man, dp, dest, split="public"), trash, proj)
    assert rc == 2 and "still in the destination" in err
    (dest / "validation").rename(tmp_path / "moved_D")  # D's rasters removed after phase 1
    rc, _, err = run_download(capfd, dl(lp, man, dp, dest, split="public"), trash, proj)
    assert rc == 2 and "no verification record of stage all" in err and len(server.hits) == hits  # S1 (13)
    _verified_caches(proj, d["D_initial"]["scenes"])  # the phase-1 caches verified (x_phase1.py verify --stage all)
    rc, _, err = run_download(capfd, dl(lv, man, dp, dest, "--set", "T"), trash, proj)
    assert rc == 2 and "no public list given" in err and len(server.hits) == hits
    monkeypatch.setattr(x_download, "T_MIN", 2)
    rc, out, err = run_download(capfd, dl(lp, man, dp, dest, split="public"), trash, proj)
    # porder[1] fails G0-X item 2; the public order (3 IDs) is exhausted with 2 >= T_MIN scenes: T = those
    assert rc == 0 and "exhausted with 2 T scenes" in out, err
    trecs = [r for r in log_lines(dest / "download_log.jsonl") if r["split"] == "public"]
    assert [(r["scene"], r["position"], r["selected_as"]) for r in trecs] == [(porder[0], 1, "T"), (porder[2], 3, "T")]
    # a draw made from another manifest, or a manifest other than the frozen one, is refused
    rc, _, err = run_download(capfd, dl(lv, man0, dp, dest, "--set", "D"), trash, proj)
    assert rc == 2 and "only the frozen scene manifest" in err
    rc, _, err = run_download(capfd, ["--list", f"validation={lv}", "--draw", str(dp), "--dest", str(dest)], trash,
                              proj)
    assert rc == 2 and "--set" in err


def test_download_refuses_without_freeze_or_with_a_changed_draw(tmp_path, server, trash, capfd, monkeypatch):
    sids = [sid_of(60 + i) for i in range(3)]
    lst, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", None)
                                               for i, s in enumerate(sids)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=2)
    d = json.loads(dp.read_text())
    later = d["splits"]["validation"]["order"][2]
    dest = tmp_path / "data"
    unfrozen = tmp_path / "unfrozen"
    unfrozen.mkdir()
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, unfrozen)
    assert rc == 2 and "ANALYSIS_RULE_v4.sha256 not found" in err and "before the freeze" in err
    edited = write(tmp_path / "edited.json", json.dumps({**d, "D_initial": {**d["D_initial"], "scenes": [later]}}))
    rc, _, err = run_download(capfd, dl(lst, man, edited, dest), trash, proj)
    assert rc == 2 and "differs from the draw recomputed" in err and "D_initial" in err
    queue = write(tmp_path / "queue.json", json.dumps({**d, "replacement_queue": {"validation": [], "public": []}}))
    rc, _, err = run_download(capfd, dl(lst, man, queue, dest), trash, proj)
    assert rc == 2 and "replacement_queue" in err
    other_freeze = write(tmp_path / "other.json",
                         json.dumps({**d, "rule_check": {**d["rule_check"], "hash_file_sha256": "0" * 64}}))
    rc, _, err = run_download(capfd, dl(lst, man, other_freeze, dest), trash, proj)
    assert rc == 2 and "current freeze" in err
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", later), trash, proj)
    assert rc == 2 and "would skip the unresolved position 1" in err
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid_of(901, "p")), trash, proj)
    assert rc == 2 and "not a position of the validation order" in err  # a public scene, or Tier B
    copy = write(tmp_path / "copy" / "manifest.json", man.read_text())
    rc, _, err = run_download(capfd, dl(lst, copy, dp, dest), trash, proj)
    assert rc == 2 and "only the frozen scene manifest" in err
    (proj / "PLAN.md").write_text("edited after the freeze\n")
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 2 and "PLAN.md: hash differs" in err
    assert server.hits == [] and not dest.exists()


def _refusal(man, dp, proj, tmp_path) -> str:
    """The Refused text of x_download.prepare_run for set D without any list: "no validation list given"
    means that the freeze and every draw provenance check passed (the lists are read only after them)."""
    with pytest.raises(x_download.Refused) as exc:
        x_download.prepare_run([], man, dp, "D", None, dest=tmp_path / "data", trash_dir=tmp_path / "trash",
                               timeout=5.0, project=proj)
    return str(exc.value)


def test_download_accepts_the_draw_made_under_v3_only_with_the_v3_record(tmp_path, monkeypatch):
    """Rule version 4.0, section 15 Integrity [A3]: the draw record, made once under version 3.0, is used
    while ANALYSIS_RULE_v3.sha256 verifies and its manifest line equals that of ANALYSIS_RULE_v4.sha256; the
    SHA-256 of logs/x_draw.json and of ANALYSIS_RULE_v3.sha256 are comment lines of the v4 file."""
    sids = [sid_of(70 + i) for i in range(2)]
    man0 = write(tmp_path / "m0.json", json.dumps(
        {"scenes": [{"split": "validation", "scene_id": s, "sha1": fake_digest(70 + i)} for i, s in enumerate(sids)]}))
    man, dp, proj = prepare(tmp_path, monkeypatch, man0)
    d = json.loads(dp.read_text())
    assert d["rule_check"]["hash_file"] == x_draw.V3_HASH_FILE
    assert "no validation list given" in _refusal(man, dp, proj, tmp_path)  # accepted under the v3 + v4 freeze
    fz = x_draw.verify_freeze(proj)
    assert fz["recorded"][x_draw.DRAW_RECORD_REL] == hashlib.sha256(dp.read_bytes()).hexdigest()
    expected = x_download.checked_draw(json.loads(man.read_text()), d["manifest_sha256"], d, fz,
                                       hashlib.sha256(dp.read_bytes()).hexdigest())
    assert expected["splits"] == d["splits"]
    v3_text, v4_text = (proj / x_draw.V3_HASH_FILE).read_text(), (proj / x_draw.HASH_FILE).read_text()

    def restore():
        write(proj / x_draw.V3_HASH_FILE, v3_text)
        write(proj / x_draw.HASH_FILE, v4_text)
        for name in x_draw.REQUIRED_LISTED:
            if name != x_draw.MANIFEST_REL:
                write(proj / name, f"content of {name}\n")
        assert "no validation list given" in _refusal(man, dp, proj, tmp_path)

    # the v3 hash file edited (a comment added: it still verifies, but it is not the file the draw names)
    write(proj / x_draw.V3_HASH_FILE, v3_text + "# edited after the freeze\n")
    assert "current freeze record" in _refusal(man, dp, proj, tmp_path)
    restore()
    # the v4 file missing, or not verifying
    (proj / x_draw.HASH_FILE).unlink()
    msg = _refusal(man, dp, proj, tmp_path)
    assert "ANALYSIS_RULE_v4.sha256 not found" in msg and "before the freeze" in msg
    restore()
    write(proj / "AMENDMENT_3.md", "edited after the freeze\n")
    assert "AMENDMENT_3.md: hash differs" in _refusal(man, dp, proj, tmp_path)
    restore()
    # the v3 record missing
    (proj / x_draw.V3_HASH_FILE).unlink()
    assert "ANALYSIS_RULE_v3.sha256 not found" in _refusal(man, dp, proj, tmp_path)
    restore()
    # the two manifest lines differ (a v4 file written for another manifest): refused
    lines = [ln if not ln.endswith(x_draw.MANIFEST_REL) else f"{'1' * 64}  {x_draw.MANIFEST_REL}"
             for ln in v4_text.splitlines()]
    write(proj / x_draw.HASH_FILE, "\n".join(lines) + "\n")
    assert "manifest.json: hash differs" in _refusal(man, dp, proj, tmp_path)
    restore()
    # the v4 file records no SHA-256 for the draw record, or another one; or a wrong one for the v3 file
    write(proj / x_draw.HASH_FILE, "\n".join(ln for ln in v4_text.splitlines()
                                             if not ln.startswith(f"# {x_draw.DRAW_RECORD_REL}")) + "\n")
    assert "records no SHA-256 for logs/x_draw.json" in _refusal(man, dp, proj, tmp_path)
    restore()
    same = write(tmp_path / "same_content.json", json.dumps(d, indent=2))  # same draw, other bytes
    assert "is not the draw record logs/x_draw.json" in _refusal(man, same, proj, tmp_path)
    write(proj / x_draw.HASH_FILE, v4_text.replace(fz["v3_record"]["hash_file_sha256"], "3" * 64))
    assert "does not record the SHA-256 of the verifying ANALYSIS_RULE_v3.sha256" in _refusal(man, dp, proj, tmp_path)
    restore()
    # a draw remade under the version 4.0 freeze is not the draw record (the draw is run once, under v3.0)
    redo = write(tmp_path / "redo.json", json.dumps({**d, "rule_check": x_draw.verify_rule_hashes(proj)}))
    record_draw_in_v4(proj, redo)
    assert "current freeze record" in _refusal(man, redo, proj, tmp_path)
    # a rule check without the v3 record (not from verify_freeze) is refused by checked_draw itself
    with pytest.raises(x_download.Refused, match="version 3.0 record"):
        x_download.checked_draw(json.loads(man.read_text()), d["manifest_sha256"], d, x_draw.verify_rule_hashes(proj))


def test_real_freeze_accepts_the_frozen_draw_record():
    """The real project: ANALYSIS_RULE_v4.sha256 and the version 3.0 record verify, the v4 file records the
    SHA-256 of ANALYSIS_RULE_v3.sha256 and of logs/x_draw.json as they are, and the downloader's draw check
    accepts the frozen draw record (read only; no data file, list or link is touched)."""
    proj = x_draw.PROJECT
    fz = x_draw.verify_freeze(proj)
    assert fz["frozen_at_utc"] == "2026-12-08T08:32:01Z" and fz["v3_record"]["frozen_at_utc"] == "2026-12-07T12:47:23Z"
    assert fz["recorded"][x_draw.V3_HASH_FILE] == fz["v3_record"]["hash_file_sha256"]
    draw_bytes = (proj / x_draw.DRAW_RECORD_REL).read_bytes()
    assert fz["recorded"][x_draw.DRAW_RECORD_REL] == hashlib.sha256(draw_bytes).hexdigest()
    manifest, manifest_sha256, _ = x_draw.read_frozen_manifest(proj, fz)
    d = json.loads(draw_bytes.decode("utf-8"))
    assert d["rule_check"]["hash_file"] == x_draw.V3_HASH_FILE
    expected = x_download.checked_draw(manifest, manifest_sha256, d, fz, hashlib.sha256(draw_bytes).hexdigest())
    assert expected["splits"] == d["splits"]


@pytest.mark.s15(10, 11)
def test_download_replacements_are_the_next_positions(tmp_path, server, trash, capfd, monkeypatch):
    sids = [sid_of(50 + i) for i in range(6)]
    order = x_draw.split_order(sids)
    scenes = [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", sha1(b"wrong") if s == order[0] else None)
              for i, s in enumerate(order)]
    lst, man = serve_scenes(server, tmp_path, scenes)
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=2)
    d = json.loads(dp.read_text())
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out, err
    acc = [(r["scene"], r["position"], r["selected_as"]) for r in log_lines(dest / "download_log.jsonl")]
    assert acc == [(order[1], 2, "D"), (order[2], 3, "replacement")]
    g0x(dest, order[1], failed=[4])  # the G0-X tooling: VV and VH differ in shape
    g0x(dest, order[2])
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", order[4]), trash, proj)
    assert rc == 2 and "would skip the unresolved position 4" in err
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", order[3]), trash, proj)
    assert rc == 0, err
    acc = [(r["scene"], r["position"], r["selected_as"]) for r in log_lines(dest / "download_log.jsonl")]
    assert acc[-1] == (order[3], 4, "replacement")
    assert server.hits == [f"/xview3/{s}.tar.gz" for s in (order[0], order[0], order[1], order[2], order[3])]
    g0x(dest, order[3])
    results = {order[0]: "fail", order[1]: "fail", order[2]: "pass", order[3]: "pass"}
    results.update({s: "pass" for s in d["splits"]["public"]["order"]})
    f = x_draw.final_sets(d, results, d_size=2, t_size=1, timing_size=1, d1_size=1, t_min=1)
    assert f["D_order"] == [order[2], order[3]] and f["D1"] == [order[2]] and f["D2"] == [order[3]]


# ---- secrets and logs

def test_download_link_policy_and_safe_reasons():
    for bad in (f"http://downloads.example.invalid/a.tar.gz?{QUERY}", f"ftp://downloads.example.invalid/a?{QUERY}",
                "https:///nohost"):
        with pytest.raises(x_download.Refused) as ei:
            x_download._link_policy(bad)
        assert_clean(ei.value.safe, str(ei.value))
    assert x_download._link_policy(FAKE_BASE + "a.tar.gz?" + QUERY)[0] == "https"
    assert x_download._link_policy("http://127.0.0.1:8000/a.tar.gz")[0] == "http"
    url = FAKE_BASE + "a.tar.gz?" + QUERY
    excs = [urllib.error.HTTPError(url, 403, f"Forbidden {url}", {"Location": url}, None),
            urllib.error.URLError(f"cannot reach {url}"), urllib.error.URLError(OSError(f"dns {url}")),
            http.client.IncompleteRead(b"x" * 10, 5), TimeoutError(url), OSError(5, f"io {url}"),
            tarfile.ReadError(f"bad {url}"), ValueError(url)]
    for e in excs:
        assert_clean(x_download.safe_reason(e))
    scrub = x_download.Scrubber()
    scrub.add(x_lists.Secret(url))
    assert_clean(scrub(f"oops {url} host downloads.example.invalid query {QUERY}"))
    token = "SECRETlongsignature0123456789"
    digest = fake_digest(1)
    long_url = (FAKE_BASE + f"a.tar.gz?dataset=validation&st=2026-12-07&se=2026-12-07T12:00:00Z&Expires=1733600000"
                f"&id={sid_of(1)}&checksum={digest}&Signature={token}")
    scrub2 = x_download.Scrubber()
    scrub2.add(x_lists.Secret(long_url), public=(sid_of(1), digest, "validation"))
    assert scrub2(f"value {token} end") == f"value {x_lists.REDACTED} end"
    kept = f"[1/1] {sid_of(1)} (validation) 2026-12-07 2026-12-07T12:00:00Z 1733600000 {digest}"
    assert scrub2(kept) == kept


def test_download_query_values_never_break_the_logs(tmp_path, server, trash, capfd, monkeypatch):
    """Query values equal to a split name, a date, the scene ID or its SHA-1 neither garble output nor
    block a log line; the long signature value is still scrubbed."""
    bad, good = x_draw.split_order([sid_of(80), sid_of(81)])
    bd, gd = make_scene_tgz(bad, size=30_000), make_scene_tgz(good, seed=1, size=30_000)
    server.routes[f"/xview3/{bad}.tar.gz"] = ("ok", bd)
    server.routes[f"/xview3/{good}.tar.gz"] = ("ok", gd)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def block(sid, data, listed):
        return (f"{local_base(server)}{sid}.tar.gz?dataset=validation&st={today}&id={sid}&checksum={sha1(data)}"
                f"&Signature=SECRET{'s' * 30}\n  out={sid}.tar.gz\n  checksum=sha-1={listed}\n")

    lst = write(tmp_path / "lists" / "validation.txt", block(bad, bd, sha1(b"not this")) + block(good, gd, sha1(gd)))
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(man)]) == 0
    capfd.readouterr()
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0, err
    assert f"{good} (validation): accepted" in out and "<link redacted>" not in out + err
    assert server.hits == [f"/xview3/{bad}.tar.gz"] * 2 + [f"/xview3/{good}.tar.gz"]
    assert [f["kind"] for f in fails(dest)] == ["sha1_mismatch"] * 2
    assert [r["scene"] for r in log_lines(dest / "download_log.jsonl")] == [good]
    assert_files_clean(dest / "download_log.jsonl", dest / "download_failures.jsonl")


@pytest.mark.parametrize("failure", ["record_refused", "write_error"])
def test_download_log_problem_leaves_no_folder_and_the_run_stops(tmp_path, server, trash, capfd, monkeypatch,
                                                                 failure):
    first, second = x_draw.split_order([sid_of(82), sid_of(83)])
    lst, man = serve_scenes(server, tmp_path, [(first, make_scene_tgz(first, size=20_000), "ok", None),
                                               (second, make_scene_tgz(second, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    real_record, real_write = x_download._record_line, x_download._write_line

    def record(rec):
        if failure == "record_refused" and rec.get("status") == "accepted" and rec["scene"] == first:
            raise x_download.Refused("log record failed the link check; not written")
        return real_record(rec)

    def write_line(path, text):
        if failure == "write_error" and Path(path).name == x_download.LOG_NAME and f'"scene": "{first}"' in text:
            raise OSError(errno.EIO, "input/output error")
        return real_write(path, text)

    monkeypatch.setattr(x_download, "_record_line", record)
    monkeypatch.setattr(x_download, "_write_line", write_line)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 1 and "nothing accepted" in err
    assert not (dest / "validation" / first).exists() and not (dest / "validation" / second).exists()
    assert server.hits == [f"/xview3/{first}.tar.gz"]
    assert [f["kind"] for f in fails(dest)] == ["local"]
    monkeypatch.setattr(x_download, "_record_line", real_record)
    monkeypatch.setattr(x_download, "_write_line", real_write)
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "CONFLICT" not in err, err
    assert [r["scene"] for r in log_lines(dest / "download_log.jsonl")] == [first, second]


def test_download_failure_log_problem_stops_the_run(tmp_path, server, trash, capfd, monkeypatch):
    bad, good = x_draw.split_order([sid_of(84), sid_of(85)])
    lst, man = serve_scenes(server, tmp_path, [(bad, make_scene_tgz(bad, size=20_000), "ok", sha1(b"x")),
                                               (good, make_scene_tgz(good, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    real_record = x_download._record_line

    def record(rec):
        if rec.get("status") == "failed":
            raise x_download.Refused("log record failed the link check; not written")
        return real_record(rec)

    monkeypatch.setattr(x_download, "_record_line", record)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 1 and "failure log line was not written" in err and "internal error" not in err
    assert server.hits == [f"/xview3/{bad}.tar.gz"]  # the retry rule reads that log: no blind retry
    assert not (dest / "download_log.jsonl").exists()


def test_download_scrubber_is_fresh_for_every_run(tmp_path, server, trash, capfd, monkeypatch):
    sid = sid_of(86)
    token = "SECRETtoken" + "t" * 25
    data = make_scene_tgz(sid, size=20_000)
    server.routes[f"/xview3/{sid}.tar.gz"] = ("ok", data)
    lst = write(tmp_path / "lists" / "validation.txt",
                f"{local_base(server)}{sid}.tar.gz?sig={token}\n  out={sid}.tar.gz\n  checksum=sha-1={sha1(data)}\n")
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(man)]) == 0
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    assert run_download(capfd, dl(lst, man, dp, tmp_path / "data", "--scenes", sid, "--dry-run"), trash, proj)[0] == 0
    assert x_download.SCRUB(token) == x_lists.REDACTED  # known during that run
    assert x_download.main(["--help"], trash_dir=trash) == 0
    capfd.readouterr()
    assert x_download.SCRUB(token) == token  # a new run starts with no link of the earlier one


def test_download_cli_isolated_subprocess(tmp_path, server, trash, monkeypatch):
    bad, good = x_draw.split_order([sid_of(40), sid_of(41)])
    lst, man = serve_scenes(server, tmp_path, [(good, make_scene_tgz(good, size=100_000), "ok", None),
                                               (bad, make_scene_tgz(bad, seed=3, size=100_000), "ok",
                                                sha1(b"not this"))])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    # the real command line, with the real project folder: a draw not made under the real freeze (or no freeze
    # yet) is refused before any request, and nothing is echoed
    r = run_child([str(SCRIPTS / "x_download.py"), *dl(lst, man, dp, dest), "--trash-dir", str(trash)],
                  capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "refused" in r.stderr, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert server.hits == [] and not dest.exists()
    # the same code in an isolated interpreter, with the test project, the small draw sizes and the free space
    # injected. Question QA14 (code round R4a): x_download.free_bytes, which every disk check of a run reads as a
    # module global at call time, reports the free space given on the command line, so the result never depends on
    # the free space of this volume and the test can never be skipped (it skipped below 78 GiB free, which a gate
    # run with the T rasters on disk can reach, and xroot.junit_status counts a skip as not passing)
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import x_download; "
            "x_download.DRAW_PARAMS = json.loads(sys.argv[2]); x_download.free_bytes = lambda p: int(sys.argv[4]); "
            "sys.exit(x_download.main(sys.argv[5:], project=Path(sys.argv[3])))")

    def isolated(free: int, where: Path):
        return run_child(["-c", code, str(SCRIPTS), json.dumps(x_download.DRAW_PARAMS), str(proj), str(free),
                          *dl(lst, man, dp, where), "--trash-dir", str(trash)], capture_output=True, text=True,
                         timeout=120)

    low = tmp_path / "data_low"  # 70 GiB free: the phase-1 pause of the disk guard (C-X2), nothing requested
    r = isolated(70 * x_download.GiB, low)
    assert r.returncode == 3 and "C-X2" in r.stderr and "streaming pauses until the author frees space" in r.stderr, (
        r.returncode, r.stderr)
    assert_clean(r.stdout, r.stderr)
    assert server.hits == [] and _names(low) == [] and trash_entries(trash) == []
    r = isolated(900 * x_download.GiB, dest)
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert (dest / "validation" / good / good / "VV_dB.tif").is_file()
    assert not (dest / "validation" / bad).exists() and len(trash_entries(trash)) == 2
    assert_files_clean(dest / "download_log.jsonl", dest / "download_failures.jsonl")


# ---- rule section 1 after the go/no-go review: the 24 h clock, not-received positions, re-streams, refusals

T0 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)


def write_failures(dest: Path, sid: str, events, t0: datetime = T0, position: int = 1,
                   split: str = "validation") -> None:
    """Failure records as the downloader writes them: events = [(kind, hours after t0), ...]."""
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "download_failures.jsonl", "a", encoding="utf-8") as f:
        for kind, hours in events:
            t = x_download._utc(t0 + timedelta(hours=hours))
            f.write(json.dumps({"status": "failed", "scene": sid, "split": split, "position": position,
                                "kind": kind, "started_utc": t, "utc": t}) + "\n")


@pytest.mark.parametrize("first", ["disk", "local", "error", "conflict", "refused"])
def test_transfer_clock_ignores_records_that_are_not_attempts(tmp_path, first):
    """V-M1: a C-X2 disk-guard stop (a failed check before the scene) and the halts on this side neither start
    the 24 h clock nor count towards the three transfer failures."""
    sid = sid_of(200)
    dest = tmp_path / "data"
    write_failures(dest, sid, [(first, 0), ("transfer", 1), ("transfer", 2), ("transfer", 24)])
    st = x_download.read_states(dest, {})[sid]
    assert st.first_attempt == T0 + timedelta(hours=1)  # the first transfer failure, not the earlier record
    assert st.transfer_failures == 3 and st.attempts == 4
    assert st.outcome() == "open"  # 23 h between the first attempt and the latest transfer failure
    write_failures(dest, sid, [("transfer", 25)])
    assert x_download.read_states(dest, {})[sid].outcome() == "not_received"


@pytest.mark.parametrize("first", ["sha1_mismatch", "archive_refused"])
def test_transfer_clock_starts_at_the_first_attempt_of_the_rule(tmp_path, first):
    """The rule says "the latest at least 24 hours after its first attempt": a completed stream with a wrong
    SHA-1, or one the extractor refused, is an attempt and starts the clock."""
    sid = sid_of(201)
    dest = tmp_path / "data"
    write_failures(dest, sid, [(first, 0), ("transfer", 1), ("transfer", 2), ("transfer", 24)])
    st = x_download.read_states(dest, {})[sid]
    assert st.first_attempt == T0 and st.transfer_failures == 3
    assert st.outcome() == "not_received"


def test_only_transfer_failures_count_towards_three(tmp_path):
    sid = sid_of(202)
    dest = tmp_path / "data"
    write_failures(dest, sid, [("transfer", 0), ("disk", 1), ("local", 2), ("refused", 3), ("error", 4),
                               ("conflict", 5), ("sha1_mismatch", 6), ("transfer", 30)])
    st = x_download.read_states(dest, {})[sid]
    assert st.transfer_failures == 2 and st.mismatches == 1 and st.outcome() == "open"
    write_failures(dest, sid, [("refused", 31), ("refused", 32), ("disk", 33)])
    assert x_download.read_states(dest, {})[sid].outcome() == "open"
    write_failures(dest, sid, [("transfer", 34)])
    assert x_download.read_states(dest, {})[sid].outcome() == "not_received"


def test_download_disk_stop_does_not_start_the_24h_clock(tmp_path, server, trash, capfd, monkeypatch):
    """V-M1 end to end: a disk-guard stop at t0, then transfer failures from t0 + 1 h. The scene is replaced
    only once a transfer failure comes 24 h after t0 + 1 h (the first attempt), not 24 h after t0."""
    first, second = x_draw.split_order([sid_of(210), sid_of(211)])
    lst, man = serve_scenes(server, tmp_path, [(first, make_scene_tgz(first, size=2_000_000), "ok", None),
                                               (second, make_scene_tgz(second, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    clock = {"now": T0}
    monkeypatch.setattr(x_download, "_now", lambda: clock["now"])
    disk = {"low": True, "calls": 0}

    def usage(p):
        disk["calls"] += 1
        low = disk["low"] and disk["calls"] > 1  # the start check passes, the checks during the stream fail
        return _Usage(59 * x_download.GiB if low else 900 * x_download.GiB)

    monkeypatch.setattr(x_download.shutil, "disk_usage", usage)
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 3 and "C-X2" in err
    disk["low"] = False
    server.routes[f"/xview3/{first}.tar.gz"] = ("forbidden", b"")
    for hours in (1, 24):
        clock["now"] = T0 + timedelta(hours=hours)
        rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
        assert rc == 1 and "not received yet" in err, err
    assert log_lines(dest / "download_failures.jsonl", "resolved") == []
    f = fails(dest)
    assert [x["kind"] for x in f] == ["disk"] + ["transfer"] * 4
    assert (f[0]["rule_attempt"], f[0]["transfer_failure"]) == (False, False)
    assert all(x["rule_attempt"] and x["transfer_failure"] for x in f[1:])
    clock["now"] = T0 + timedelta(hours=25)
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out, err
    assert "not received (5 transfer failures" in err
    assert [(r["scene"], r["outcome"]) for r in log_lines(dest / "download_failures.jsonl", "resolved")] == [
        (first, "not_received")]
    assert [(r["scene"], r["position"]) for r in log_lines(dest / "download_log.jsonl")] == [(second, 2)]


def test_download_item2_failures_count_as_not_received(tmp_path, server, trash, capfd, monkeypatch):
    """V-M2: three consecutive positions that fail G0-X item 2 (two SHA-1 mismatches each) were never received:
    a systematic failure, stop and ask the author; the fourth position is never streamed."""
    sids = [sid_of(220 + i) for i in range(4)]
    order = x_draw.split_order(sids)
    lst, man = serve_scenes(server, tmp_path, [
        (s, make_scene_tgz(s, seed=i, size=20_000), "ok", sha1(f"other {i}".encode()) if i < 3 else None)
        for i, s in enumerate(order)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == x_download.EXIT_ASK and "3 consecutive positions" in err and "stop and ask the author" in err
    assert "failed G0-X item 2" in err
    assert server.hits == [f"/xview3/{s}.tar.gz" for s in order[:3] for _ in range(2)]
    assert [(r["scene"], r["outcome"]) for r in log_lines(dest / "download_failures.jsonl", "resolved")] == [
        (s, "failed_item2") for s in order[:3]]
    rc, _, err = run_download(capfd, dl(lst, man, dp, dest, "--dry-run"), trash, proj)
    assert rc == x_download.EXIT_ASK and len(server.hits) == 6


def test_plan_counts_every_way_of_not_being_received():
    """V-M2 on the plan: transfer give-ups and item 2 failures in any mix; a received position (also one
    refused by the extractor or failing items 3 to 5) breaks the sequence; a G0-X line for a scene that was
    never received resolves nothing."""
    S = x_download.SceneState

    def item2(sid):
        return S(sid, mismatches=2)

    def gave_up(sid):
        return S(sid, transfer_failures=3, first_attempt=T0, last_transfer=T0 + timedelta(hours=24))

    order = list("abcdef")
    states = {"a": item2("a"), "b": gave_up("b"), "c": item2("c")}
    plan = x_download.plan_split(order, states, 1)
    assert plan.state == "systematic" and [oc for _, _, oc in plan.resolved] == [
        "failed_item2", "not_received", "failed_item2"]
    states = {"a": item2("a"), "b": S("b", accepted={"scene": "b"}, g0x={"failed_items": [4]}), "c": item2("c"),
              "d": gave_up("d")}
    plan = x_download.plan_split(order, states, 1)
    assert plan.state == "open" and plan.next_index == 4  # the received b broke the sequence
    states = {"a": item2("a"), "b": S("b", archive_refusals=1, g0x={"failed_items": [3]}), "c": item2("c"),
              "d": gave_up("d")}
    plan = x_download.plan_split(order, states, 1)
    assert plan.state == "open" and [oc for _, _, oc in plan.resolved][1] == "failed_g0x"
    stray = {"a": S("a", g0x={"scene": "a", "failed_items": [3]})}  # never received: the line resolves nothing
    assert x_download.plan_split(order, stray, 1).next_index == 0


@pytest.mark.parametrize("how", ["redirect", "plain_link"])
def test_download_refused_link_or_redirect_is_not_a_transfer_failure(tmp_path, server, trash, capfd, monkeypatch,
                                                                      how):
    """V-n1: rule section 1 lists the transfer failures (an interrupted or short stream, a network or server
    error, an expired link); a link or redirect refused by the link rule is none of them. It halts streaming,
    is never retried or counted, and never replaces the scene, however long it lasts."""
    first, second = x_draw.split_order([sid_of(230), sid_of(231)])
    d1, d2 = make_scene_tgz(first, size=20_000), make_scene_tgz(second, seed=1, size=20_000)
    server.routes[f"/xview3/{second}.tar.gz"] = ("ok", d2)
    if how == "redirect":
        server.routes[f"/xview3/{first}.tar.gz"] = ("redirect",
                                                    f"http://downloads.example.invalid/{first}.tar.gz?{QUERY}")
        text = make_list([(first, sha1(d1)), (second, sha1(d2))], base=local_base(server))
    else:  # a plain link to another machine in the list itself: refused before any request
        text = (make_list([(first, sha1(d1))], base="http://downloads.example.invalid/xview3/")
                + make_list([(second, sha1(d2))], base=local_base(server)))
    lst = write(tmp_path / "lists" / "validation.txt", text)
    man = tmp_path / "m.json"
    assert x_lists.main(["--list", f"validation={lst}", "--out", str(man)]) == 0
    capfd.readouterr()
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    clock = {"now": T0}
    monkeypatch.setattr(x_download, "_now", lambda: clock["now"])
    for hours in (0, 1, 2, 30):
        clock["now"] = T0 + timedelta(hours=hours)
        rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
        assert rc == 1 and "not a transfer failure" in err and "not retried" in err, err
    f = fails(dest)
    assert [x["kind"] for x in f] == ["refused"] * 4
    assert not any(x["transfer_failure"] or x["rule_attempt"] for x in f)
    st = x_download.read_states(dest, {})[first]
    assert st.transfer_failures == 0 and st.first_attempt is None and st.outcome() == "open"
    assert log_lines(dest / "download_failures.jsonl", "resolved") == []
    assert server.hits == ([f"/xview3/{first}.tar.gz"] * 4 if how == "redirect" else [])
    assert not (dest / "download_log.jsonl").exists()
    assert_files_clean(dest / "download_failures.jsonl")


@pytest.mark.s15(10)
def test_download_restream_only_for_a_received_scene_whose_folder_is_gone(tmp_path, server, trash, capfd,
                                                                         monkeypatch):
    """V-m2: --restream streams again one scene with an accepted log line whose folder is gone (C1 restart,
    phase-1 cache recomputation), with its reason recorded; nothing else is streamed."""
    order = x_draw.split_order([sid_of(240 + i) for i in range(3)])
    lst, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", None)
                                               for i, s in enumerate(order)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=2)
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out, err
    hits = list(server.hits)

    def restream(*extra):
        return run_download(capfd, dl(lst, man, dp, dest, *extra), trash, proj)

    rc, _, err = restream("--restream", order[0], "--restream-reason", "C1")
    assert rc == 2 and "still in the destination" in err
    (dest / "validation" / order[0]).rename(tmp_path / "moved_0")  # e.g. D's rasters removed after phase 1
    rc, _, err = restream("--restream", order[0])
    assert rc == 2 and "go together" in err
    rc, _, err = restream("--restream-reason", "cache")
    assert rc == 2 and "go together" in err
    rc, _, err = restream("--restream", order[0], "--restream-reason", "cache")
    assert rc == 2 and "passing G0-X result" in err  # cache: a D scene with a passing G0-X result only
    rc, _, err = restream("--restream", order[2], "--restream-reason", "C1")
    assert rc == 2 and "no accepted log line" in err  # never received: it follows the normal split order
    rc, _, err = restream("--restream", sid_of(901, "p"), "--restream-reason", "C1")
    assert rc == 2 and "not a position of the validation order" in err
    rc, _, err = restream("--restream", order[0], "--restream-reason", "C1", "--scenes", order[2])
    assert rc == 2 and "cannot be combined" in err
    rc, _, err = run_download(capfd, ["--list", f"public={lst}", "--manifest", str(man), "--draw", str(dp), "--dest",
                                      str(dest), "--set", "T", "--restream", sid_of(900, "p"), "--restream-reason",
                                      "C1"], trash, proj)
    assert rc == 2 and "phase 2 (T) starts only after" in err  # the phase order still applies
    assert server.hits == hits
    g0x(dest, order[0])
    g0x(dest, order[1])
    rc, out, _ = restream("--restream", order[0], "--restream-reason", "cache", "--dry-run")
    assert rc == 0 and "dry run" in out and "download" in out and server.hits == hits
    rc, out, err = restream("--restream", order[0], "--restream-reason", "cache")
    assert rc == 0 and "received again" in out, err
    assert server.hits == hits + [f"/xview3/{order[0]}.tar.gz"]
    assert (dest / "validation" / order[0] / order[0] / "VV_dB.tif").is_file()
    recs = log_lines(dest / "download_log.jsonl")
    assert [r["scene"] for r in recs] == [order[0], order[1], order[0]]
    first_rec, again = recs[0], recs[2]
    assert again["restream"] is True and again["restream_reason"] == "cache" and again["receipts_before"] == 1
    assert again["previous_accepted_utc"] == first_rec["accepted_utc"] and "restream" not in first_rec
    assert (again["position"], again["selected_as"], again["attempt"]) == (1, "D", 2)
    rc, out, _ = run_download(capfd, dl(lst, man, dp, dest), trash, proj)  # the plan is unchanged
    assert rc == 0 and "D is complete" in out and "2 of 2 received" in out and len(server.hits) == len(hits) + 1
    rc, _, err = restream("--restream", order[0], "--restream-reason", "cache")
    assert rc == 2 and "still in the destination" in err
    assert_files_clean(dest / "download_log.jsonl")


def test_download_restream_keeps_every_guard_and_never_changes_an_outcome(tmp_path, server, trash, capfd,
                                                                          monkeypatch):
    first, second = x_draw.split_order([sid_of(250), sid_of(251)])
    good = make_scene_tgz(first, size=20_000)
    lst, man = serve_scenes(server, tmp_path, [(first, good, "ok", None),
                                               (second, make_scene_tgz(second, seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    assert run_download(capfd, dl(lst, man, dp, dest), trash, proj)[0] == 0
    g0x(dest, first, failed=[3])  # VH missing: replaced, and its files moved to the Trash by the G0-X tooling
    (dest / "validation" / first).rename(tmp_path / "trashed_by_g0x")
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out, err
    mrecs = {r["scene_id"]: r for r in json.loads(man.read_text())["scenes"]}

    def outcome():
        return x_download.read_states(dest, mrecs)[first].outcome()

    def restream(lst_path=lst, reason="C1", project=proj):
        return run_download(capfd, dl(lst_path, man, dp, dest, "--restream", first, "--restream-reason", reason),
                            trash, project)

    assert outcome() == "failed_g0x"
    hits = len(server.hits)
    rc, _, err = restream(reason="cache")
    assert rc == 2 and "passing G0-X result" in err
    unfrozen = tmp_path / "unfrozen"
    unfrozen.mkdir()
    rc, _, err = restream(project=unfrozen)
    assert rc == 2 and "before the freeze" in err
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage(70 * x_download.GiB))
    rc, _, err = restream()
    assert rc == 3 and "C-X2" in err
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda p: _Usage(900 * x_download.GiB))
    fresh = write(tmp_path / "fresh" / "validation.txt", make_list([(first, sha1(b"another archive"))],
                                                                    base=local_base(server)))
    rc, _, err = restream(lst_path=fresh)
    assert rc == x_download.EXIT_ASK and "differs from the frozen scene manifest" in err
    assert len(server.hits) == hits
    server.routes[f"/xview3/{first}.tar.gz"] = ("forbidden", b"")
    rc, _, err = restream()
    assert rc == 1 and "stays received" in err and len(server.hits) == hits + 2
    r = fails(dest)
    assert [(x["kind"], x["restream"], x["restream_reason"], x["receipts_before"]) for x in r] == [
        ("transfer", True, "C1", 1)] * 2
    st = x_download.read_states(dest, mrecs)[first]
    assert st.transfer_failures == 0 and st.attempts == 3 and outcome() == "failed_g0x"
    server.routes[f"/xview3/{first}.tar.gz"] = ("ok", make_scene_tgz(first, seed=9, size=20_000))
    rc, _, err = restream()
    assert rc == x_download.EXIT_ASK and "second SHA-1 mismatch since the latest receipt" in err
    assert [x["kind"] for x in fails(dest)][-2:] == ["sha1_mismatch"] * 2 and len(server.hits) == hits + 4
    st = x_download.read_states(dest, mrecs)[first]
    assert st.mismatches == 0 and st.restream_mismatches == 2 and outcome() == "failed_g0x"
    rc, out, _ = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out and len(server.hits) == hits + 4
    server.routes[f"/xview3/{first}.tar.gz"] = ("ok", good)
    rc, out, err = restream()
    assert rc == 0 and "received again" in out, err
    again = log_lines(dest / "download_log.jsonl")[-1]
    assert (again["scene"], again["restream_reason"], again["attempt"]) == (first, "C1", 6)
    assert x_download.read_states(dest, mrecs)[first].restream_mismatches == 0  # counted since the latest receipt
    assert_files_clean(dest / "download_log.jsonl", dest / "download_failures.jsonl")


def _refused_then_big_scene(sid):
    """An archive the extractor refuses early (a symlink member), followed by enough bytes to drain."""
    rng = np.random.default_rng(3)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        d = tarfile.TarInfo(sid); d.type = tarfile.DIRTYPE; d.mode = 0o755; tar.addfile(d)
        ln = tarfile.TarInfo(f"{sid}/odd"); ln.type = tarfile.SYMTYPE; ln.linkname = "x"; tar.addfile(ln)
        data = rng.bytes(3_000_000)
        ti = tarfile.TarInfo(f"{sid}/VV_dB.tif"); ti.size = len(data); tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_download_disk_stop_during_drain_after_refusal_is_not_a_transfer_failure(tmp_path, server, trash, capfd,
                                                                                    monkeypatch):
    """C-X2: free space falling below 60 GiB while the rest of a refused archive is drained is a disk stop."""
    sid = sid_of(300)
    lst, man = serve_scenes(server, tmp_path, [(sid, _refused_then_big_scene(sid), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    flag = {"low": False}
    orig = x_download.member_path

    def mp(m):
        if m.issym():
            flag["low"] = True
        return orig(m)

    monkeypatch.setattr(x_download, "member_path", mp)
    monkeypatch.setattr(x_download.shutil, "disk_usage",
                        lambda p: _Usage(59 * x_download.GiB if flag["low"] else 900 * x_download.GiB))
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    dest = tmp_path / "data"
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--scenes", sid), trash, proj)
    assert [f["kind"] for f in fails(dest)] == ["disk"]
    assert rc == 3


# ---- author decisions R1 and R3 of 8 Dec 2026: rule stops exit 4; the phase-2 guards of contingent C-X2

# ---- S1 (13), code round R3: the verified phase-1 caches that phase 2 needs

_VC_UTC = "2026-12-10T11:30:00Z"
_VC_CROPS = (("images/train/a.png", b"crop a"), ("images/val/b.png", b"crop b"),
             ("labels/train/a.txt", b"0 0.5 0.5 0.1 0.1\n"))


def _vc_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _vc_folder_digest(root: Path) -> dict:
    """The folder digest of the cache_hashes format, built here without x_cachelist: every regular file under
    the folder except .DS_Store, as "<relative POSIX name>\\t<SHA-256>\\n" lines sorted by name, hashed whole."""
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f != ".DS_Store":
                q = Path(dirpath) / f
                rows.append((q.relative_to(root).as_posix(), _vc_sha(q.read_bytes())))
    rows.sort()
    return {"n_files": len(rows), "sha256": _vc_sha("".join(f"{r}\t{h}\n" for r, h in rows).encode("utf-8"))}


def _vc_record_sha(value) -> str:
    return _vc_sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))


def _edit_vlog(edit) -> Path:
    """Apply edit(data) to the JSON object of the default validation G0-X log (an empty object if the file does
    not exist) and write it back whole; the other sections (g0x, phase1) are kept. Through the test rail."""
    vlog = _default_g0x_log("validation")
    data = json.loads(vlog.read_text()) if vlog.is_file() else {}
    edit(data)
    vlog.parent.mkdir(parents=True, exist_ok=True)
    vlog.write_text(json.dumps(data))
    return vlog


def _verified_caches(proj, d_order) -> dict:
    """S1 (13) (author decision 11 of DEC11, 10 Dec 2026): the state after a passing x_phase1.py verify --stage
    all, for a D of any size (D2 = the scenes after the first 10, none for a small D). Every file of the
    stage-all list (x_cachelist.list_entries) is written under proj (any bytes; the crop store holds a few
    files besides manifest.json, data.yaml and val.txt), and the phase1 section of the default validation G0-X
    log (the same JSON as its g0x section) gets an object for every record of the list, pass-A records, g2
    passed, c11 not in force (no c10, no g2_failed), and events ending with the passing stage-all record whose
    cache_hashes block is built here with an independent hashlib (the format is pinned, not re-derived); no
    driver hold. Returns {"section", "rec", "args", "entries", "files", "log"}."""
    d = list(d_order)
    names = (x_cachelist.CLS_CHECKPOINT, x_cachelist.CLS_FALLBACK_CHECKPOINT)
    args = {"d_order": d, "d2": d[10:], "official_unavailable": [], "c10": False, "c11": False, "g2_failed": False,
            "backbone": names[0]}
    entries = list(x_cachelist.list_entries(args))
    section = {"pass_a": {s: {"kind": "pass_a_scene", "official_status": "ok"} for s in d},
               "g2": {"kind": "g2", "passed": True}, "c11": {"kind": "c11", "in_force": False}}
    files = {}
    for i, e in enumerate(entries):
        if e.form == "file":
            data = f"{e.kind} {e.path} {i}".encode()
            q = Path(proj).joinpath(*e.path.split("/"))
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(data)
            files[e.path] = _vc_sha(data)
        elif e.form == "log_key":
            section.setdefault(e.key.split(".", 1)[1], {"kind": e.kind, "n": i, "value": 0.25})
    crop = Path(proj) / "cache" / "xview3_crops"
    for rel, data in _VC_CROPS:
        (crop / rel).parent.mkdir(parents=True, exist_ok=True)
        (crop / rel).write_bytes(data)
    folders = {e.path: _vc_folder_digest(Path(proj) / e.path) for e in entries if e.form == "folder"}
    records = {e.key: _vc_record_sha(section[e.key.split(".", 1)[1]]) for e in entries if e.form == "log_key"}
    rec = {"kind": "verification", "utc": _VC_UTC, "rule_version": "4.0", "stage": "all", "ok": True,
           "n_files": len(files), "n_files_ok": len(files), "n_problems": 0, "problems": [],
           "parts": {"p1": {"ok": True, "chosen": "V1"}, "learning": {"ok": True, "rounds": ["R2a", "R2b"]}},
           "cache_hashes": {"list_id": x_cachelist.LIST_ID, "args": args, "files": files, "folders": folders,
                            "records": records}}
    section["events"] = [{"kind": "verification", "utc": "2026-12-10T11:00:00Z", "stage": "p1", "ok": True,
                          "n_problems": 0}, rec]
    vlog = _edit_vlog(lambda data: data.__setitem__("phase1", section))
    return {"section": section, "rec": rec, "args": args, "entries": entries, "files": files, "log": vlog}


def _phase2(tmp_path, server, capfd, monkeypatch, *, n_pub=4, t_size=4, t_min=2, size=20_000, pub_digests=None):
    """A fake frozen project whose D (one validation scene) was streamed, passed G0-X and was removed, and a
    fresh public list of n_pub synthetic scenes on the local server (fake links). T_MIN of the downloader is
    set to t_min. The phase-1 caches of D are verified (_verified_caches, S1 (13)). Returns a dict with the
    lists, manifest, draw, project, destination and both orders."""
    vid = sid_of(500)
    pids = [sid_of(510 + i, "p") for i in range(n_pub)]
    val = [(vid, make_scene_tgz(vid, seed=1, size=20_000), None)]
    pub = [(s, make_scene_tgz(s, seed=60 + i, size=size), (pub_digests or {}).get(s)) for i, s in enumerate(pids)]
    lv, lp, man0 = serve_two(server, tmp_path, val, pub)
    man, dp, proj = prepare(tmp_path, monkeypatch, man0, d_size=1, t_size=t_size, timing_size=1)
    dest = tmp_path / "data"
    rc, out, err = x_download.main(dl(lv, man, dp, dest, "--set", "D"), trash_dir=tmp_path / "FakeTrash",
                                   project=proj), *capfd.readouterr()
    assert rc == 0 and "D is complete" in out, err
    g0x(dest, vid)
    (dest / "validation").rename(tmp_path / "moved_D")  # D's rasters removed after phase 1
    _verified_caches(proj, [vid])  # S1 (13): the phase-1 caches verified and unchanged
    monkeypatch.setattr(x_download, "T_MIN", t_min)
    return {"lv": lv, "lp": lp, "man": man, "dp": dp, "proj": proj, "dest": dest, "vid": vid,
            "porder": x_draw.split_order(pids)}


def _t_run(capfd, p, trash, *rest):
    return run_download(capfd, dl(p["lp"], p["man"], p["dp"], p["dest"], *rest, split="public"), trash, p["proj"])


def _default_g0x_log(split):
    """The default G0-X log of a split for a test to write, passed through the test rail first
    (x_holds.guard_log), so a test can never create a file in the project's logs folder even if the conftest
    redirection were lost (review F3 of round 3)."""
    import x_holds
    p = x_holds.guard_log(x_holds.default_log(split))
    assert "PYTEST_CURRENT_TEST" in os.environ and not str(os.path.realpath(p)).casefold().startswith(
        str(os.path.realpath(x_holds.REAL_LOG_DIR)).casefold() + os.sep)
    return p


def _cut_records(dest):
    """The C-X2 records as scripts/x_g0x.py reads them (x_g0x.cx2_cut_records through a synthetic gate)."""
    import x_g0x
    from sarscreen import xroot
    return x_g0x.cx2_cut_records(dest, gate=xroot.synthetic_gate(dest))


def test_r3_i_a_failed_disk_check_before_a_t_scene_is_the_logged_cut(tmp_path, server, trash, capfd, monkeypatch):
    """Author decision R3 (i), (iii) (rule section 14 C-X2: "In phase 2, if the condition fails, no further T scene
    is streamed and T = the T scenes accepted so far, provided there are at least 20 ...; A cut is logged"). Two
    T scenes received; the disk check before the third fails: one record for the scene that would have been
    streamed, in exactly the form x_g0x.cx2_cut_records reads, with the df numbers and no link; nothing is
    streamed; with at least T_MIN accepted T is fixed (exit 0), and no later run streams a public scene."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po = p["porder"]
    rc, out, err = _t_run(capfd, p, trash, "--scenes", po[0], po[1])
    assert rc == 0, err
    hits = len(server.hits)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is fixed" in out and f"public position 3 ({po[2]})" in out, err
    assert "C-X2" in err and len(server.hits) == hits and not (p["dest"] / ".partial" / po[2]).exists()
    recs = fails(p["dest"])
    assert len(recs) == 1 and _cut_records(p["dest"]) == recs
    r = recs[0]
    assert {k: r[k] for k in ("status", "kind", "split", "scene", "position", "check", "stream_started",
                              "rule_attempt", "transfer_failure")} == {
        "status": "failed", "kind": "disk", "split": "public", "scene": po[2], "position": 3,
        "check": "before the scene", "stream_started": False, "rule_attempt": False, "transfer_failure": False}
    assert (r["free_bytes"], r["required_bytes"]) == (70 * x_download.GiB, x_download.START_FREE_BYTES)
    assert (r["free_gib"], r["required_gib"]) == (70.0, 78.0) and "restream" not in r
    assert_clean(json.dumps(r))  # no link, host or token
    assert_files_clean(p["dest"] / "download_failures.jsonl", p["dest"] / "download_log.jsonl")
    st = x_download.read_states(p["dest"], {})
    assert st[po[2]].attempts == 0 and st[po[2]].outcome() == "open"  # no stream, no attempt
    # plenty of space again: the cut stands, no further public scene is streamed (and the cut is not repeated)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * x_download.GiB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is fixed" in out and "no further T scene is streamed" in out, err
    assert len(server.hits) == hits and len(fails(p["dest"])) == 1
    rc, out, err = _t_run(capfd, p, trash, "--dry-run")
    assert rc == 0 and "T is fixed" in out and len(server.hits) == hits


def test_r3_iii_a_cut_below_t_min_is_a_stop_and_ask(tmp_path, server, trash, capfd, monkeypatch):
    """R3 (iii) and R1 (c): a phase-2 disk failure with fewer than T_MIN accepted T scenes is a stop and ask
    (exit 4, rule section 14 C-X2: "with fewer than 20, stop and ask the author"), at the failure and at every
    later run; nothing more is streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch, t_min=3)
    po = p["porder"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
    hits = len(server.hits)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == x_download.EXIT_ASK and "fewer than 3" in err and "stop and ask the author" in err
    assert [r["scene"] for r in _cut_records(p["dest"])] == [po[2]] and len(server.hits) == hits
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * x_download.GiB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == x_download.EXIT_ASK and "stop and ask the author (rule section 14 C-X2)" in err
    assert len(server.hits) == hits


def test_r3_iii_streaming_after_a_logged_cut_is_a_stop_and_ask(tmp_path, server, trash, capfd, monkeypatch):
    """R3 (iii) and R1 (c): a public position resolved at or after a logged cut (here: a cut record written
    before this rule existed, followed by more streaming) leaves the walk inconsistent with the cut: every T run
    exits 4 and streams nothing (the same verdict x_g0x.complete_t gives)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po = p["porder"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1], po[2])[0] == 0
    with open(p["dest"] / "download_failures.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"status": "failed", "scene": po[1], "split": "public", "position": 2, "kind": "disk",
                            "rule_attempt": False, "transfer_failure": False}) + "\n")
    hits = len(server.hits)
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == x_download.EXIT_ASK and "resolved later" in err and po[1] in err and len(server.hits) == hits


def test_r3_ii_a_t_stream_stopped_below_60_gib_is_a_disk_record_not_a_transfer_failure(tmp_path, server, trash,
                                                                                        capfd, monkeypatch):
    """R3 (ii) (rule section 14 C-X2: "A stream stopped because the free space fell below 60 GiB counts as a
    failed check before that scene, not as a transfer failure"): the phase-2 record is kind "disk" for that
    scene, the form cx2_cut_records reads, with the df numbers; its extracted files go to the Trash; it is no
    attempt of the rule; T is fixed with the scenes accepted before it."""
    p = _phase2(tmp_path, server, capfd, monkeypatch, size=2_000_000)
    po = p["porder"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
    calls = []

    def usage(q):
        calls.append(q)
        return _Usage(900 * x_download.GiB if len(calls) == 1 else 59 * x_download.GiB)

    monkeypatch.setattr(x_download.shutil, "disk_usage", usage)
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    before = len(trash_entries(trash))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is fixed" in out and f"public position 3 ({po[2]})" in out, err
    recs = fails(p["dest"])
    assert len(recs) == 1 and _cut_records(p["dest"]) == recs
    r = recs[0]
    assert (r["kind"], r["split"], r["scene"], r["check"], r["transfer_failure"], r["rule_attempt"]) == (
        "disk", "public", po[2], "during the stream", False, False)
    assert r["free_bytes"] == 59 * x_download.GiB and r["required_bytes"] >= x_download.MIN_FREE_BYTES
    assert_clean(json.dumps(r))
    assert len(trash_entries(trash)) == before + 1 and not (p["dest"] / "public" / po[2]).exists()
    st = x_download.read_states(p["dest"], {})[po[2]]
    assert st.transfer_failures == 0 and st.first_attempt is None and st.outcome() == "open"


def test_r3_iv_phase_1_disk_failures_pause_and_never_write_a_public_record(tmp_path, server, trash, capfd,
                                                                             monkeypatch):
    """R3 (iv) (rule section 14 C-X2: "In phase 1 a failure pauses streaming until the author has freed space (D is
    never cut); resuming is not a deviation"): the phase-1 pause keeps its exit code 3, a failed check before a
    D scene writes nothing, a D stream stopped below 60 GiB writes a validation record only; no public C-X2
    record exists, and the run resumes once space is freed."""
    first, second = x_draw.split_order([sid_of(520), sid_of(521)])
    lst, man = serve_scenes(server, tmp_path, [(first, make_scene_tgz(first, size=2_000_000), "ok", None),
                                               (second, make_scene_tgz(second, seed=2, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == x_download.EXIT_DISK == 3 and "streaming pauses until the author frees space" in err
    assert server.hits == [] and fails(dest) == []
    calls = []

    def usage(q):
        calls.append(q)
        return _Usage(900 * x_download.GiB if len(calls) == 1 else 59 * x_download.GiB)

    monkeypatch.setattr(x_download.shutil, "disk_usage", usage)
    monkeypatch.setattr(x_download, "DISK_CHECK_EVERY", 64 << 10)
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 3 and len(server.hits) == 1
    recs = fails(dest)
    assert [(r["kind"], r["split"], r["check"]) for r in recs] == [("disk", "validation", "during the stream")]
    assert x_download.cx2_records(recs) == [] and _cut_records(dest) == []
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * x_download.GiB))
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0 and "D is complete" in out, err  # resumed after the pause; D was never cut


@pytest.mark.parametrize("how", ["stop_line", "unlined_record"])
def test_r3_v_a_held_validation_stop_blocks_phase_2(tmp_path, server, trash, capfd, monkeypatch, how):
    """R3 (v) (rule section 1: "phase 2 (T) starts only after that"; section 0.2): while a received validation
    scene holds a G0-X stop (a latest result line with stop = true, or a latest record without a line in the
    default validation G0-X log), --set T exits 4 naming it, before the phase-order checks, dry runs included,
    and nothing is streamed or written; once the stop is released, phase 2 runs."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    vid, dest = p["vid"], p["dest"]
    _default_g0x_log("validation")  # through the test rail first (review F3 of round 3)
    if how == "stop_line":
        with open(dest / "g0x_scene_results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"scene": vid, "split": "validation", "passed": True, "failed_items": [7],
                                "stop": True}) + "\n")
    else:
        _edit_vlog(lambda data: data.__setitem__("g0x", {"scenes": {vid: {"split": "validation", "line": None,
                                                                         "results": []}}}))
    names = sorted(q.name for q in dest.iterdir())
    hits = len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == x_download.EXIT_ASK and "hold a G0-X stop" in err and vid in err, err
        assert "phase 2 starts only after phase 1" in err and "nothing is streamed" in err
    assert len(server.hits) == hits and sorted(q.name for q in dest.iterdir()) == names
    assert not (dest / "public").exists() and fails(dest) == []
    # the D run (phase 1) is not held: acquisition is not analysis
    rc, out, err = run_download(capfd, dl(p["lv"], p["man"], p["dp"], dest, "--set", "D"), trash, p["proj"])
    assert rc == 0 and "D is complete" in out
    # released: a new line without a stop, and (for the record) a record with its line
    g0x(dest, vid)
    if how == "unlined_record":
        _edit_vlog(lambda data: data.__setitem__("g0x", {"scenes": {vid: {"split": "validation",
                                                                         "line": {"scene": vid}}}}))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and len(server.hits) > hits, err


@pytest.mark.parametrize("case", ["d_exhausted", "t_exhausted", "systematic", "list_lacks_next", "list_other_sha1",
                                  "cut_below_min", "after_cut", "validation_hold"])
def test_r1_c_downloader_rule_stops_exit_4(tmp_path, server, trash, capfd, monkeypatch, case):
    """Author decision R1 (c) (rule section 0.2): every "stop and ask the author" case of rule sections 1 and 14
    that the downloader meets exits 4 (EXIT_ASK) and streams nothing more: the validation order exhausted before
    D is complete, fewer than 20 T scenes after the public order is exhausted, three consecutive positions not
    received, a fresh list that lacks the next scene or gives it another SHA-1, a C-X2 cut with fewer than 20
    accepted, a position resolved after a cut, and (R3 (v)) a held validation stop before phase 2."""
    if case in ("d_exhausted", "systematic", "list_lacks_next", "list_other_sha1"):
        sids = x_draw.split_order([sid_of(530 + i) for i in range(3)])
        data = {s: make_scene_tgz(s, seed=i, size=20_000) for i, s in enumerate(sids)}
        lst, man = serve_scenes(server, tmp_path, [(s, data[s], "ok", None) for s in sids])
        man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=3)
        dest = tmp_path / "data"
        if case == "d_exhausted":  # one position fails G0-X item 3: 2 of 3 after the order ends
            assert run_download(capfd, dl(lst, man, dp, dest, "--scenes", *sids), trash, proj)[0] == 0
            g0x(dest, sids[0], failed=(3,))
            want = "exhausted"
        elif case == "systematic":
            for pos, s in enumerate(sids, 1):
                write_failures(dest, s, [("sha1_mismatch", 0), ("sha1_mismatch", 1)], position=pos)
            want = "3 consecutive positions"
        else:
            other = case == "list_other_sha1"  # each scene gets its own SHA-1, none the manifest one
            entries = ([(s, sha1(b"another archive " + s.encode())) for s in sids] if other
                       else [(sid_of(599), fake_digest(599))])
            lst = write(tmp_path / "fresh" / "validation.txt", make_list(entries, base=local_base(server)))
            want = "differs from the frozen scene manifest" if other else "does not hold this scene"
        hits = len(server.hits)
        rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    else:
        p = _phase2(tmp_path, server, capfd, monkeypatch, n_pub=3, t_size=3, t_min=3 if case != "after_cut" else 2)
        po, dest = p["porder"], p["dest"]
        if case == "t_exhausted":  # the second public scene fails G0-X item 3: 2 < T_MIN 3 when the order ends
            assert _t_run(capfd, p, trash, "--scenes", *po)[0] == 0
            g0x(dest, po[1], "public", failed=(3,))
            want = "exhausted"
        elif case == "cut_below_min":
            assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0
            monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
            want = "fewer than 3"
        elif case == "after_cut":
            assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
            with open(dest / "download_failures.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"status": "failed", "scene": po[0], "split": "public", "position": 1,
                                    "kind": "disk"}) + "\n")
            want = "resolved later"
        else:
            with open(dest / "g0x_scene_results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"scene": p["vid"], "split": "validation", "passed": True, "failed_items": [6],
                                    "stop": True}) + "\n")
            want = "hold a G0-X stop"
        hits = len(server.hits)
        rc, out, err = _t_run(capfd, p, trash)
    assert rc == x_download.EXIT_ASK == 4, (case, out, err)
    assert want in err and "stop and ask the author" in err and len(server.hits) == hits


# ---- fixes of the round-3 reviews (8 Dec 2026)

def test_r3_v_a_held_validation_stop_is_reported_before_the_phase_order_refusal(tmp_path, server, trash, capfd,
                                                                                monkeypatch):
    """Author decisions R1 and R3 (v) (round-3 mutation review): the realistic hold, a C-X1 header stop recorded
    without a line (so the D scene has no result line and its folder is still in the destination), is reported
    first with exit 4, not as the phase-order refusal (exit 2), and nothing is streamed."""
    vid = sid_of(540)
    pids = [sid_of(550 + i, "p") for i in range(2)]
    val = [(vid, make_scene_tgz(vid, seed=1, size=20_000), None)]
    pub = [(s, make_scene_tgz(s, seed=70 + i, size=20_000), None) for i, s in enumerate(pids)]
    lv, lp, man0 = serve_two(server, tmp_path, val, pub)
    man, dp, proj = prepare(tmp_path, monkeypatch, man0, d_size=1, t_size=2, timing_size=1)
    dest = tmp_path / "data"
    assert run_download(capfd, dl(lv, man, dp, dest, "--set", "D"), trash, proj)[0] == 0
    vlog = _default_g0x_log("validation")
    vlog.parent.mkdir(parents=True, exist_ok=True)
    vlog.write_text(json.dumps({"g0x": {"scenes": {vid: {"split": "validation", "line": None, "results": []}}}}))
    hits = len(server.hits)
    rc, out, err = run_download(capfd, dl(lp, man, dp, dest, split="public"), trash, proj)
    assert rc == x_download.EXIT_ASK, err
    assert "hold a G0-X stop" in err and vid in err and "phase 2 (T) starts only after D is complete" not in err
    assert len(server.hits) == hits


def test_r3_v_a_held_validation_stop_blocks_a_t_restream(tmp_path, server, trash, capfd, monkeypatch):
    """Author decision R3 (v) (round-3 mutation review): a --set T --restream run exits 4 while a received
    validation scene holds a G0-X stop, and nothing is streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0
    (dest / "public" / po[0]).rename(tmp_path / "moved_p0")  # its files are gone: a re-stream is allowed
    with open(dest / "g0x_scene_results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"scene": p["vid"], "split": "validation", "passed": True, "failed_items": [7],
                            "stop": True}) + "\n")
    hits = len(server.hits)
    rc, out, err = _t_run(capfd, p, trash, "--restream", po[0], "--restream-reason", "C1")
    assert rc == x_download.EXIT_ASK and "hold a G0-X stop" in err and p["vid"] in err, err
    assert len(server.hits) == hits


@pytest.mark.parametrize("text", ["[]", "{not json"])
def test_r3_v_an_unreadable_validation_log_refuses_phase_2(tmp_path, server, trash, capfd, monkeypatch, text):
    """Author decision R3 (v) (round-3 mutation review): the hold is read from the default validation G0-X log;
    if that log cannot be read, phase 2 is refused (exit 2) and nothing is streamed, never treated as "no
    hold"."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    vlog = _default_g0x_log("validation")
    vlog.parent.mkdir(parents=True, exist_ok=True)
    vlog.write_text(text)
    hits = len(server.hits)
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 2 and "cannot be read" in err and len(server.hits) == hits
    assert vlog.read_text() == text


def test_r3_i_an_unwritable_failure_log_is_not_success(tmp_path, server, trash, capfd, monkeypatch):
    """Author decision R3 (i) (round-3 mutation review): if the C-X2 record of a failed phase-2 disk check cannot
    be written, nothing is streamed and the run does not report success (exit 1), so the cut is never silently
    lost."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po = p["porder"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
    hits = len(server.hits)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
    orig = x_download._append_jsonl

    def refuse(path, rec):
        if Path(path).name == x_download.FAIL_LOG_NAME:
            raise OSError(errno.EROFS, "read-only file system")
        return orig(path, rec)

    monkeypatch.setattr(x_download, "_append_jsonl", refuse)
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 1 and "was not written" in err and len(server.hits) == hits and fails(p["dest"]) == []


@pytest.mark.parametrize("how", ["scenes", "bad_list", "restream", "restream_after"])
def test_r1_a_cut_stop_is_reported_before_every_other_check_of_a_t_run(tmp_path, server, trash, capfd, monkeypatch,
                                                                       how):
    """Review F3 of round 3 (author decision R1: every stop is reported first) and F6 (rule section 0.2: the
    analysis halts at a stop): once a logged C-X2 cut is a stop (fewer than T_MIN accepted before it, or a
    position resolved at or after it), a --set T run exits 4 with the stop before the --scenes check, before
    the checks of the fresh list, and for a re-stream of a received T scene too (it exited 2, or streamed the
    re-stream with exit 0); nothing is streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch, t_min=3 if how != "restream_after" else 2)
    po, dest = p["porder"], p["dest"]
    n = 1 if how != "restream_after" else 2
    assert _t_run(capfd, p, trash, "--scenes", *po[:n])[0] == 0
    if how == "restream_after":  # a cut record at position 1 although position 2 was streamed after it
        with open(dest / "download_failures.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"status": "failed", "scene": po[0], "split": "public", "position": 1,
                                "kind": "disk"}) + "\n")
        want = "resolved later"
    else:
        monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
        assert _t_run(capfd, p, trash)[0] == x_download.EXIT_ASK  # the cut at position 2, 1 < T_MIN 3
        monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * x_download.GiB))
        want = "fewer than 3"
    hits = len(server.hits)
    if how == "scenes":
        rc, out, err = _t_run(capfd, p, trash, "--scenes", po[2])  # would skip position 2: exit 2 before
    elif how == "bad_list":
        bad = write(tmp_path / "broken" / "public.txt", "this is not a download list\n")
        rc, out, err = run_download(capfd, dl(bad, p["man"], p["dp"], dest, split="public"), trash, p["proj"])
    else:
        (dest / "public" / po[0]).rename(tmp_path / "moved_p0")
        rc, out, err = _t_run(capfd, p, trash, "--restream", po[0], "--restream-reason", "C1")
        assert "the re-stream is refused too" in err
    assert rc == x_download.EXIT_ASK, (how, err)
    assert want in err and "stop and ask the author (rule section 14 C-X2)" in err and len(server.hits) == hits


@pytest.mark.parametrize("how", ["exhausted", "systematic"])
def test_r1_a_d_walk_stop_is_reported_when_phase_2_is_asked_for(tmp_path, server, trash, capfd, monkeypatch, how):
    """Review F3 of round 3 (rule section 1: "If the validation order is exhausted before 20 scenes pass ... or if
    three consecutive scenes of a split's order are not received (a systematic failure), stop and ask the
    author"): --set T while the D walk is one the rule stops exits 4 (it exited 2 as "D is not complete"), as
    --set D and x_g0x labels --split validation do; nothing is streamed."""
    n = 2 if how == "exhausted" else 3
    vids = x_draw.split_order([sid_of(700 + i) for i in range(n)])
    pids = [sid_of(710 + i, "p") for i in range(2)]
    val = [(s, make_scene_tgz(s, seed=i, size=20_000), None) for i, s in enumerate(vids)]
    pub = [(s, make_scene_tgz(s, seed=50 + i, size=20_000), None) for i, s in enumerate(pids)]
    lv, lp, man0 = serve_two(server, tmp_path, val, pub)
    man, dp, proj = prepare(tmp_path, monkeypatch, man0, d_size=n, t_size=2, timing_size=1)
    dest = tmp_path / "data"
    if how == "exhausted":  # the second position fails G0-X item 3: 1 of 2 when the order ends
        assert run_download(capfd, dl(lv, man, dp, dest, "--set", "D"), trash, proj)[0] == 0
        g0x(dest, vids[0])
        g0x(dest, vids[1], failed=(3,))
        (dest / "validation").rename(tmp_path / "moved_D")
        want = "the validation order is exhausted with 1 of 2"
    else:
        for pos, s in enumerate(vids, 1):
            write_failures(dest, s, [("sha1_mismatch", 0), ("sha1_mismatch", 1)], position=pos)
        want = "three consecutive positions of the validation order were not received"
    assert run_download(capfd, dl(lv, man, dp, dest, "--set", "D"), trash, proj)[0] == x_download.EXIT_ASK
    hits = len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = run_download(capfd, dl(lp, man, dp, dest, *extra, split="public"), trash, proj)
        assert rc == x_download.EXIT_ASK, err
        assert want in err and "stop and ask the author (rule section 1)" in err and "refused" not in err
    assert len(server.hits) == hits and not (dest / "public").exists()


def test_r3_a_phase_2_restream_stopped_by_the_disk_guard_is_no_cut(tmp_path, server, trash, capfd, monkeypatch):
    """Probe pd3 of round 3: a phase-2 re-stream of a received T scene stopped by the disk check before it keeps
    exit 3, writes no record and says that no C-X2 cut was made (a re-stream adds no T position)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0
    (dest / "public" / po[0]).rename(tmp_path / "moved_p0")
    hits = len(server.hits)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * x_download.GiB))
    rc, out, err = _t_run(capfd, p, trash, "--restream", po[0], "--restream-reason", "C1")
    assert rc == x_download.EXIT_DISK and "no C-X2 cut" in err and "adds no position" in err
    assert fails(dest) == [] and _cut_records(dest) == [] and len(server.hits) == hits


# ---- code round R3: author decisions S1 of 8 Dec 2026 and DEC11 of 10 Dec 2026 (the downloader side)

GIB = x_download.GiB


def _names(dest: Path) -> list:
    return sorted(q.relative_to(dest).as_posix() for q in dest.rglob("*")) if dest.exists() else []


@pytest.mark.parametrize("how", ["normal", "dry_run"])
def test_s1_3_phase_2_refuses_to_start_below_78_gib(tmp_path, server, trash, capfd, monkeypatch, how):
    """Author decision S1 (3), with DEC11 decision 9: phase 2 starts only with at least 78 GiB free before the
    first T position (the next unresolved public position is position 1), dry runs included. Below it a T run
    is refused (exit 2) before anything is streamed or written: no C-X2 record (it was a permanent cut at
    position 1 with exit 4 before), no server request, no new file. At 78 GiB the first scene is streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    extra = ["--dry-run"] if how == "dry_run" else []
    names, hits = _names(dest), len(server.hits)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(int(77.9 * GIB)))
    rc, out, err = _t_run(capfd, p, trash, *extra)
    assert rc == 2 and "78 GiB" in err and "refused" in err, (rc, out, err)
    assert "S1 (3)" in err and "empty the Trash" in err
    assert fails(dest) == [] and _cut_records(dest) == [] and len(server.hits) == hits and _names(dest) == names
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(78 * GIB))
    rc, out, err = _t_run(capfd, p, trash, "--scenes", po[0], *extra)
    assert rc == 0 and fails(dest) == [], err
    assert len(server.hits) == hits + (0 if extra else 1)


def test_s1_3_a_failed_guard_before_the_first_t_position_writes_no_cut(tmp_path, server, trash, capfd, monkeypatch):
    """Author decision S1 (3): free space that falls below 78 GiB between the start check and the disk check
    before public position 1 refuses the run there too (exit 2), with no C-X2 record (a cut at position 1 with
    exit 4 before); a later run with enough space streams position 1. The C-X2 cut after position 1 is
    unchanged (test_r3_i_a_failed_disk_check_before_a_t_scene_is_the_logged_cut, test_r1_c_* cut_below_min)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    dest = p["dest"]
    hits = len(server.hits)
    real_run = x_download.run

    def run_after_the_start_check(ctx, *, dry_run=False):
        monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(int(77.9 * GIB)))
        return real_run(ctx, dry_run=dry_run)

    monkeypatch.setattr(x_download, "run", run_after_the_start_check)
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 2 and "78 GiB" in err and "S1 (3)" in err, (rc, out, err)
    # B1 minor (iii) (DEVIATIONS entry 28 (e); plan question QA12, code round R4a): only the S1 (3) refusal is
    # printed, with the free space the failed check measured; the C-X2 text of the disk guard ("phase 2: no further
    # T scene is streamed ...") no longer comes first, so the two messages cannot contradict each other
    assert "disk guard:" not in err and "contingent C-X2 applies" not in err and "C-X2" not in err, err
    assert err.strip().splitlines() == [f"x_download: refused: {x_download._phase_two_start_text(int(77.9 * GIB))}"]
    assert fails(dest) == [] and _cut_records(dest) == [] and len(server.hits) == hits
    monkeypatch.setattr(x_download, "run", real_run)
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * GIB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and len(server.hits) > hits and fails(dest) == [], err


def test_s1_4_t_restream_refused_once_t_is_fixed_d_cache_restream_stays_open(tmp_path, server, trash, capfd,
                                                                            monkeypatch):
    """Author decision S1 (4) of 8 Dec 2026 (rule section 14 C-X2: no further T scene is streamed after a cut):
    once T is fixed by a logged C-X2 cut with at least T_MIN accepted, a --restream of a received T scene is
    refused (exit 2), dry runs included, and nothing is streamed or logged; a D cache re-stream (phase 1, set D)
    stays open (critique m18)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * GIB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is fixed" in out, err
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * GIB))
    (dest / "public" / po[0]).rename(tmp_path / "moved_p0")
    hits = len(server.hits)
    n_log = len(log_lines(dest / "download_log.jsonl"))
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, "--restream", po[0], "--restream-reason", "C1", *extra)
        assert rc == 2 and "T is fixed" in err and "re-stream" in err and "S1 (4)" in err, (extra, rc, err)
    assert len(server.hits) == hits and len(log_lines(dest / "download_log.jsonl")) == n_log
    assert not any(r.get("restream") for r in log_lines(dest / "download_log.jsonl") + fails(dest))
    rc, out, err = run_download(capfd, dl(p["lv"], p["man"], p["dp"], dest, "--set", "D", "--restream", p["vid"],
                                          "--restream-reason", "cache"), trash, p["proj"])
    assert rc == 0 and "received again" in out, err


@pytest.mark.s15(10)
def test_s1_7_the_extractor_refusal_halt_exits_4(tmp_path, server, trash, capfd, monkeypatch):
    """Author decision S1 (7): the halt after the extractor refused an archive whose SHA-1 matches the manifest
    (rule section 1: check the extractor; G0-X item 3 if no implementation error is found) is a stop and ask
    (exit 4, it was 1), at every run until the item-3 line is recorded; then the replacement is streamed."""
    sids = [sid_of(122), sid_of(123)]
    order = x_draw.split_order(sids)
    bad = make_scene_tgz(order[0], extra=[_bad_member("symlink", order[0], tmp_path)], size=20_000)
    lst, man = serve_scenes(server, tmp_path, [(order[0], bad, "ok", None),
                                               (order[1], make_scene_tgz(order[1], seed=1, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=1)
    dest = tmp_path / "data"
    for k in (1, 2):
        rc, _, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
        assert rc == x_download.EXIT_ASK and "G0-X item 3" in err and "stop and ask the author" in err, err
        assert "S1 (7)" in err and [f["kind"] for f in fails(dest)] == ["archive_refused"] * k
    assert server.hits.count(f"/xview3/{order[0]}.tar.gz") == 2
    g0x(dest, order[0], failed=[3])
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest), trash, proj)
    assert rc == 0, err
    assert [(r["scene"], r["position"]) for r in log_lines(dest / "download_log.jsonl")] == [(order[1], 2)]


def test_s1_7_a_restream_extractor_refusal_exits_4(tmp_path, server, trash, capfd, monkeypatch):
    """DEC11 decision 10: S1 (7) covers the extractor-refusal halt of a re-stream too (exit 4, it was 1); the
    failure record is kind archive_refused with restream true, and the position keeps its outcome."""
    sid = sid_of(124)
    lst, man = serve_scenes(server, tmp_path, [(sid, make_scene_tgz(sid, size=20_000), "ok", None)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man)
    dest = tmp_path / "data"
    assert run_download(capfd, dl(lst, man, dp, dest), trash, proj)[0] == 0
    g0x(dest, sid)
    (dest / "validation" / sid).rename(tmp_path / "moved")

    def refusing_extractor(reader, partial, dest_=None):
        reader.read(1024)
        raise x_download.UnsafeArchive("a member refused by the test extractor")

    monkeypatch.setattr(x_download, "extract_stream", refusing_extractor)
    rc, out, err = run_download(capfd, dl(lst, man, dp, dest, "--restream", sid, "--restream-reason", "cache"),
                                trash, proj)
    assert rc == x_download.EXIT_ASK and AUTHENTIC in err and "stop and ask the author" in err, (rc, err)
    last = fails(dest)[-1]
    assert last["kind"] == "archive_refused" and last["restream"] is True
    mrecs = {r["scene_id"]: r for r in json.loads(Path(man).read_text())["scenes"]}
    assert x_download.read_states(dest, mrecs)[sid].outcome() == "passed"


@pytest.mark.parametrize("case", ["lacks_next", "other_sha1", "lacks_later"])
def test_s1_8_dry_run_meeting_a_list_stop_exits_4(tmp_path, server, trash, capfd, monkeypatch, case):
    """Author decision S1 (8), with DEC11 decision 10: a dry run whose fresh list lacks a listed position (the
    next one or a later one it would stream) or gives it another SHA-1 exits 4 (it exited 1), as the real run
    stops there; the STOP line of the position is on stdout, the stop summary on stderr; no request, nothing
    written."""
    sids = x_draw.split_order([sid_of(14), sid_of(15)])
    _, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i), "ok", None) for i, s in enumerate(sids)])
    man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=2)
    if case == "lacks_next":
        entries = [(sid_of(98), fake_digest(98))]
    elif case == "other_sha1":
        entries = [(s, sha1(b"another archive " + s.encode())) for s in sids]
    else:  # only the next position is listed: the second one the dry run would stream is missing
        rec = {r["scene_id"]: r for r in json.loads(Path(man).read_text())["scenes"]}
        entries = [(sids[0], rec[sids[0]]["sha1"])]
    fresh = write(tmp_path / "fresh" / "validation.txt", make_list(entries, base=local_base(server)))
    rc, out, err = run_download(capfd, dl(fresh, man, dp, tmp_path / "data", "--dry-run"), trash, proj)
    assert rc == x_download.EXIT_ASK, (rc, out, err)
    assert "STOP" in out and "stop and ask the author" in err and "S1 (8)" in err
    assert server.hits == [] and not (tmp_path / "data").exists()


def _labels_record(results) -> dict:
    return {"checked_utc": "2026-12-10T12:00:00Z", "accepted": [], "label_file": "validation.csv",
            "results": results}


_PASSING_LABELS = [
    {"item": 10, "check": "", "passed": True, "consequence": "none", "details": {}},
    {"item": 11, "check": "", "passed": None, "consequence": "log", "details": {}},
    {"item": 12, "check": "label_join", "passed": True, "consequence": "none", "details": {"ok": True}},
    {"item": 12, "check": "", "passed": None, "consequence": "log", "details": {}},
    {"item": 13, "check": "", "passed": True, "consequence": "none", "details": {"ok": True}},
    {"item": 14, "check": "", "passed": None, "consequence": "log", "details": {}}]
_STOPPING_LABELS = {
    "item10": ([{"item": 10, "check": "", "passed": False, "consequence": "stop",
                 "details": {"error": "a value outside its range"}}], "item 10"),
    "label_join": (_PASSING_LABELS[:2] + [{"item": 12, "check": "label_join", "passed": False, "consequence": "stop",
                                           "details": {"ok": False}}], "item 12 (label_join)"),
    "item13": (_PASSING_LABELS[:4] + [{"item": 13, "check": "", "passed": False, "consequence": "stop",
                                       "details": {"ok": False}}] + _PASSING_LABELS[5:], "item 13"),
    "s_vh_mismatch": ([{"item": 8, "check": "c2x_s_vh", "passed": False, "consequence": "stop",
                        "details": {"reason": "s_VH recomputed from the item-8 counts differs from the record "
                                              "logged before"}}], "item 8 (c2x_s_vh)")}


@pytest.mark.parametrize("case", list(_STOPPING_LABELS))
def test_s1_5_a_stopping_validation_labels_record_holds_phase_2(tmp_path, server, trash, capfd, monkeypatch, case):
    """Author decision S1 (5), with DEC11 decision 7: a validation labels record of the default G0-X log with a
    stopping result (item 10, the item-12 join, item 13, or the s_VH mismatch of item 8) holds phase 2 like a
    held scene: --set T, its dry run and a T re-stream exit 4 naming the record and the item, and nothing is
    streamed or written; once the record passes, phase 2 runs."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0
    (dest / "public" / po[0]).rename(tmp_path / "moved_p0")
    results, item = _STOPPING_LABELS[case]
    _edit_vlog(lambda data: data.setdefault("g0x", {}).setdefault("labels", {}).__setitem__(
        "validation", _labels_record(results)))
    names, hits = _names(dest), len(server.hits)
    for extra in ([], ["--dry-run"], ["--restream", po[0], "--restream-reason", "C1"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == x_download.EXIT_ASK, (extra, rc, err)
        assert "labels record of the validation split" in err and item in err and "S1 (5)" in err, err
        assert "stop and ask the author" in err and "nothing is streamed" in err
    assert len(server.hits) == hits and _names(dest) == names and fails(dest) == []
    _edit_vlog(lambda data: data["g0x"]["labels"].__setitem__("validation", _labels_record(_PASSING_LABELS)))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and len(server.hits) > hits, err


@pytest.mark.parametrize("bad", ["not_object", "results_not_list", "entry_not_object"])
def test_s1_5_an_unreadable_validation_labels_record_refuses_phase_2(tmp_path, server, trash, capfd, monkeypatch,
                                                                     bad):
    """S1 (5) with S1 (6): a validation labels record that is not in the expected form (not an object, results not
    a list, a result not an object) is never read as "no stop": --set T is refused (exit 2), nothing is streamed,
    and the log is left as it was."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    value = {"not_object": [], "results_not_list": {"results": {}}, "entry_not_object": {"results": ["x"]}}[bad]
    vlog = _edit_vlog(lambda data: data.setdefault("g0x", {}).setdefault("labels", {}).__setitem__("validation",
                                                                                                    value))
    before, hits = vlog.read_bytes(), len(server.hits)
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 2 and "cannot be read" in err and len(server.hits) == hits, (rc, err)
    assert vlog.read_bytes() == before


@pytest.mark.parametrize("case", ["none", "only_stage_p1", "only_stage_learning"])
def test_s1_13_phase_2_refuses_without_a_verification_record(tmp_path, server, trash, capfd, monkeypatch, case):
    """Author decision S1 (13) (DEC11 decision 11): phase 2 needs a stage-all verification record of the
    phase-1 caches in the phase1 section of the validation G0-X log; without one (no phase1 section, or only
    records of other stages) --set T and its dry run are refused (exit 2) and nothing is streamed or written."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    dest = p["dest"]

    def edit(data):
        if case == "none":
            del data["phase1"]
        else:
            stage = case.split("_")[-1]
            data["phase1"]["events"] = [{"kind": "verification", "utc": "2026-12-10T11:00:00Z", "stage": stage,
                                         "ok": True, "n_problems": 0}]

    _edit_vlog(edit)
    names, hits = _names(dest), len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == 2 and x_cachelist.NO_RECORD in err, (extra, rc, err)
        assert "phase-1 caches of rule section 15 are verified and unchanged" in err
    assert len(server.hits) == hits and _names(dest) == names and fails(dest) == []


@pytest.mark.parametrize("bad", [[], "phase1", 7])
def test_s1_13_a_phase1_section_that_is_not_an_object_refuses_phase_2(tmp_path, server, trash, capfd, monkeypatch,
                                                                       bad):
    """S1 (13): a phase1 section of the validation G0-X log that is not a JSON object is a log that cannot be read
    (a refusal, exit 2, never "no record" and never a pass); nothing is streamed or written, the log is unchanged."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    dest = p["dest"]
    vlog = _edit_vlog(lambda data: data.__setitem__("phase1", bad))
    before, names, hits = vlog.read_bytes(), _names(dest), len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == 2 and "the validation G0-X log cannot be read" in err, (extra, rc, err)
        assert "phase-1 caches of rule section 15 are verified and unchanged" in err
    assert len(server.hits) == hits and _names(dest) == names and fails(dest) == []
    assert vlog.read_bytes() == before


def _first_file(vc, prefix: str) -> str:
    return next(e.path for e in vc["entries"] if e.form == "file" and e.path.startswith(prefix))


_INCOMPLETE = {
    "ok_false": lambda s, vc: vc["rec"].__setitem__("ok", False),
    "n_problems": lambda s, vc: vc["rec"].__setitem__("n_problems", 1),
    "no_cache_hashes": lambda s, vc: vc["rec"].pop("cache_hashes"),
    "file_entry_missing": lambda s, vc: vc["rec"]["cache_hashes"]["files"].pop(_first_file(vc, "cache/xview3/")),
    "log_key_missing": lambda s, vc: vc["rec"]["cache_hashes"]["records"].pop("phase1.g1"),
    "crop_folder_missing": lambda s, vc: vc["rec"]["cache_hashes"]["folders"].pop("cache/xview3_crops"),
    "list_id_differs": lambda s, vc: vc["rec"]["cache_hashes"].__setitem__("list_id", "x_cachelist 0"),
    "d_order_differs": lambda s, vc: vc["rec"]["cache_hashes"]["args"].__setitem__("d_order", [sid_of(501)]),
    "c10_arg_contradicts_record": lambda s, vc: vc["rec"]["cache_hashes"]["args"].__setitem__("c10", True),
    "official_unavailable_contradicts_pass_a": lambda s, vc: next(iter(s["pass_a"].values())).__setitem__(
        "official_status", "unavailable"),
    "later_failed_stage_all": lambda s, vc: s["events"].append(
        {"kind": "verification", "utc": "2026-12-10T12:00:00Z", "stage": "all", "ok": False, "n_problems": 3}),
    "supersede_after": lambda s, vc: s["events"].append(
        {"kind": "supersede", "utc": "2026-12-10T12:00:00Z", "file": "cache/xview3_crops/manifest.json"}),
    "open_driver_hold": lambda s, vc: s["events"].insert(
        0, {"kind": "stop", "utc": "2026-12-10T10:00:00Z", "step": "c2x", "reason": "verification_failed"}),
}


@pytest.mark.parametrize("case", list(_INCOMPLETE))
def test_s1_13_phase_2_refuses_an_incomplete_verification_record(tmp_path, server, trash, capfd, monkeypatch, case):
    """S1 (13): the latest stage-all record must be complete (ok, no problem, both parts with rounds R2a and R2b,
    a cache_hashes block of this cache list with a hash for every listed file, folder and record, list arguments
    that agree with D and with the phase1 records, no later failing stage-all record, no supersede after it, no
    open driver hold); otherwise phase 2 is refused (exit 2) with "incomplete", nothing is hashed or streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    vc = _verified_caches(p["proj"], [p["vid"]])
    _INCOMPLETE[case](vc["section"], vc)
    _edit_vlog(lambda data: data.__setitem__("phase1", vc["section"]))
    hits = len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == 2 and "the verification record of stage all" in err and "is incomplete" in err, (extra, err)
    assert len(server.hits) == hits and fails(p["dest"]) == []


def _changed_cache(case, proj: Path, vc) -> tuple:
    """Change one cache after the verification; returns (the problem text expected, the first name it names)."""
    crop = proj / "cache" / "xview3_crops"
    if case == "scene_cache_byte":
        name = _first_file(vc, "cache/xview3/")
        q = proj / name
        q.write_bytes(bytes([q.read_bytes()[0] ^ 1]) + q.read_bytes()[1:])
        return "differ from the verification record", name
    if case == "quicklook_removed":
        name = _first_file(vc, "cache/xview3_quicklooks/")
        (proj / name).unlink()
        return "missing or not regular files", name
    if case == "crop_file_changed":
        (crop / "images" / "train" / "a.png").write_bytes(b"crop a, changed")
    elif case == "crop_file_added":
        (crop / "images" / "val" / "c.png").write_bytes(b"crop c")
    elif case == "crop_file_removed":
        (crop / "labels" / "train" / "a.txt").unlink()
    if case.startswith("crop_"):
        return "differ from the verification record", "cache/xview3_crops"
    if case == "weights_replaced_by_symlink":
        name = "weights/x_yolo11s_best.pt"
        q = proj / name
        copy = proj / "weights_copy.pt"
        copy.write_bytes(q.read_bytes())
        q.unlink()
        q.symlink_to(copy)
        return "missing or not regular files", name
    if case == "sidecar_changed":
        name = "weights/x_yolo11s_best.pt.sha256"
        (proj / name).write_text("0" * 64 + "  x_yolo11s_best.pt\n")
        return "differ from the verification record", name
    assert case == "phase1_record_edited"
    _edit_vlog(lambda data: data["phase1"]["g1"].__setitem__("value", 0.5))
    return "differ from the verification record", "phase1.g1"


@pytest.mark.parametrize("case", ["scene_cache_byte", "quicklook_removed", "crop_file_changed", "crop_file_added",
                                  "crop_file_removed", "weights_replaced_by_symlink", "sidecar_changed",
                                  "phase1_record_edited"])
def test_s1_13_phase_2_refuses_a_changed_or_missing_cache(tmp_path, server, trash, capfd, monkeypatch, case):
    """S1 (13): every --set T run hashes the listed caches again (hashlib, through x_cachelist); a cache changed,
    added to or removed from the crop store, replaced by a link, or a phase1 record edited after the
    verification refuses phase 2 (exit 2), dry runs included, naming the first such cache; nothing is
    streamed."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    vc = _verified_caches(p["proj"], [p["vid"]])
    want, name = _changed_cache(case, Path(p["proj"]), vc)
    hits = len(server.hits)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, *extra)
        assert rc == 2 and want in err and f"(first: {name})" in err, (extra, rc, err)
    assert len(server.hits) == hits and fails(p["dest"]) == []


def test_s1_13_a_complete_verification_record_passes(tmp_path, server, trash, capfd, monkeypatch):
    """S1 (13), the control: with the phase-1 caches verified and unchanged, --set T --dry-run and --set T run
    (P1-26 step 5), and the caches are hashed again at each run."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    hashed = []
    real = x_cachelist.sha256_file

    def spy(path):
        hashed.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(x_cachelist, "sha256_file", spy)
    hits = len(server.hits)
    rc, out, err = _t_run(capfd, p, trash, "--dry-run")
    assert rc == 0 and "dry run" in out and len(server.hits) == hits, err
    n_dry = len(hashed)
    assert n_dry > 0
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and len(server.hits) > hits and len(hashed) > n_dry, err


def test_s1_13_the_cache_check_never_reads_the_real_project_in_a_test(tmp_path, server, trash, capfd, monkeypatch):
    """S1 (13) and the test rail: while a test runs, the phase-2 cache check refuses the project folder by a
    string comparison before any file is hashed; a temporary project is checked."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    expected = json.loads(Path(p["dp"]).read_text())
    mrecs = {r["scene_id"]: r for r in json.loads(Path(p["man"]).read_text())["scenes"]}
    calls = []
    real_file, real_folder = x_cachelist.sha256_file, x_cachelist.folder_digest
    monkeypatch.setattr(x_cachelist, "sha256_file", lambda q: calls.append(q) or real_file(q))
    monkeypatch.setattr(x_cachelist, "folder_digest", lambda q: calls.append(q) or real_folder(q))
    for proj in (x_holds.PROJECT, str(x_holds.PROJECT).upper(), x_holds.PROJECT / "cache"):
        with pytest.raises(x_download.Refused) as e:
            x_download._phase_two_problems(p["dest"], expected, mrecs, project=proj)
        assert "project folder" in e.value.safe and str(x_holds.PROJECT) not in e.value.safe
    assert calls == []
    assert x_download._phase_two_problems(p["dest"], expected, mrecs, project=p["proj"]) == [] and calls


def test_s1_13_the_phase_two_check_passes_the_backbone_names_to_the_cache_check(tmp_path, server, capfd,
                                                                               monkeypatch):
    """S1 (13): the writer (x_phase1 verify --stage all, through its SCLS_BACKBONE_NAMES hook) and the readers name
    the same backbone files. _phase_two_problems passes its backbone_names keyword (default: the pinned GoogLeNet
    and ResNet-50 names, which prepare_run uses) to x_cachelist.verification_problems unchanged; with other names
    the block written for the pinned names is not a valid list (x_phase1 passes its hook: tests/test_x_phase1_exit.py
    checks that)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    expected = json.loads(Path(p["dp"]).read_text())
    mrecs = {r["scene_id"]: r for r in json.loads(Path(p["man"]).read_text())["scenes"]}
    seen = []
    real = x_cachelist.verification_problems
    monkeypatch.setattr(x_cachelist, "verification_problems", lambda *a, **k: seen.append(k) or real(*a, **k))
    assert x_download._phase_two_problems(p["dest"], expected, mrecs, project=p["proj"]) == []
    names = ("other-01234567.pth", "other-89abcdef.pth")
    got = x_download._phase_two_problems(p["dest"], expected, mrecs, project=p["proj"], backbone_names=names)
    assert [k.get("backbone_names") for k in seen] == [
        (x_cachelist.CLS_CHECKPOINT, x_cachelist.CLS_FALLBACK_CHECKPOINT), names]
    assert len(got) == 1 and "args.backbone is not the backbone file of args.c11" in got[0], got


def test_s1_13_x_download_stays_standard_library_only(tmp_path):
    """S1 (13) (critique: x_download imports x_draw, which imports numpy, so numpy is allowed): importing
    x_download in an isolated interpreter loads the standard-library cache check (x_cachelist) and no sarscreen,
    torch, ultralytics, x_g0x or x_phase1 module."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import x_download; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('sarscreen', 'torch', 'torchvision', "
            "'ultralytics', 'x_g0x', 'x_phase1'))); print('x_cachelist' in sys.modules and 'x_holds' in sys.modules)")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    r = run_child(["-c", code, str(SCRIPTS)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.split("\n")[:2] == ["[]", "True"], (r.stdout, r.stderr)
    src = (SCRIPTS / "x_download.py").read_text(encoding="utf-8")
    assert "import x_cachelist" in src and src.isascii()


def _walk_stop_world(tmp_path, server, trash, capfd, monkeypatch, walk):
    """A walk that the rule stops (rule section 1): (run(*extra, lst=None) -> (rc, out, err), the received scene
    to re-stream with its folder moved away, the run for a broken list, extra stop asserts)."""
    if walk.startswith("d_"):
        n = 4 if walk == "d_systematic" else 2
        sids = x_draw.split_order([sid_of(800 + i) for i in range(n)])
        lst, man = serve_scenes(server, tmp_path, [(s, make_scene_tgz(s, seed=i, size=20_000), "ok", None)
                                                   for i, s in enumerate(sids)])
        man, dp, proj = prepare(tmp_path, monkeypatch, man, d_size=2)
        dest = tmp_path / "data"
        if walk == "d_systematic":  # position 1 passed, positions 2 to 4 fail G0-X item 2 (not received)
            assert run_download(capfd, dl(lst, man, dp, dest, "--scenes", sids[0]), trash, proj)[0] == 0
            g0x(dest, sids[0])
            for pos, s in enumerate(sids[1:], 2):
                write_failures(dest, s, [("sha1_mismatch", 0), ("sha1_mismatch", 1)], position=pos)
        else:  # position 2 fails G0-X item 3: 1 of 2 when the order ends
            assert run_download(capfd, dl(lst, man, dp, dest, "--scenes", *sids), trash, proj)[0] == 0
            g0x(dest, sids[1], failed=[3])
        received, folder = sids[0], dest / "validation" / sids[0]

        def run(*extra, lst_=lst):
            return run_download(capfd, dl(lst_, man, dp, dest, *extra), trash, proj)

        return run, received, folder, "validation", None
    p = _phase2(tmp_path, server, capfd, monkeypatch, n_pub=4 if walk == "t_systematic" else 3,
                t_size=4 if walk == "t_systematic" else 3, t_min=3)
    po, dest = p["porder"], p["dest"]
    if walk == "t_systematic":  # position 1 received, positions 2 to 4 fail G0-X item 2 (not received)
        assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0
        for pos, s in enumerate(po[1:], 2):
            write_failures(dest, s, [("sha1_mismatch", 0), ("sha1_mismatch", 1)], position=pos, split="public")
    else:  # the second public scene fails G0-X item 3: 2 < T_MIN 3 when the order ends
        assert _t_run(capfd, p, trash, "--scenes", *po)[0] == 0
        g0x(dest, po[1], "public", failed=[3])

    def run(*extra, lst_=p["lp"]):
        return run_download(capfd, dl(lst_, p["man"], p["dp"], dest, *extra, split="public"), trash, p["proj"])

    return run, po[0], dest / "public" / po[0], "public", p


@pytest.mark.parametrize("how", ["scenes", "bad_list", "restream"])
@pytest.mark.parametrize("walk", ["d_systematic", "d_exhausted", "t_systematic", "t_exhausted"])
def test_s1_15_own_walk_stop_is_reported_before_every_other_check(tmp_path, server, trash, capfd, monkeypatch, walk,
                                                                  how):
    """Author decision S1 (15) (rule section 1; R1: every stop is reported first): a run of a set whose own walk
    the rule stops (three consecutive positions not received, or the order exhausted below its size, below
    T_MIN for T) exits 4 in prepare_run before every other check: a --scenes that names no position and a
    broken list (both exit 2 before) and a re-stream (streamed before) exit 4, and nothing is streamed. A D
    cache re-stream is not affected by a stopped T walk (critique m18)."""
    run, received, folder, split, p = _walk_stop_world(tmp_path, server, trash, capfd, monkeypatch, walk)
    want = "3 consecutive positions" if walk.endswith("systematic") else f"the {split} order is exhausted"
    hits = len(server.hits)
    if how == "scenes":
        rc, out, err = run("--scenes", sid_of(999))
    elif how == "bad_list":
        rc, out, err = run(lst_=write(tmp_path / "broken" / f"{split}.txt", "this is not a download list\n"))
    else:
        folder.rename(tmp_path / "moved_received")
        rc, out, err = run("--restream", received, "--restream-reason", "C1")
        assert "the re-stream is refused too" in err, err
    assert rc == x_download.EXIT_ASK, (walk, how, rc, err)
    assert want in err and "nothing is streamed; stop and ask the author (rule section 1)" in err, err
    assert len(server.hits) == hits
    if walk == "t_systematic" and how == "restream":
        rc, out, err = run_download(capfd, dl(p["lv"], p["man"], p["dp"], p["dest"], "--set", "D", "--restream",
                                              p["vid"], "--restream-reason", "cache"), trash, p["proj"])
        assert rc == 0 and "received again" in out, err


# ---------------------------------------------------------------- code round R4a: the re-stream readers (QA11 (b))
# DEC22 item 8 and critique M1: one reader of the re-stream records, in the downloader (x_g0x imports x_download,
# never the reverse). Synthetic SceneState values and phase2 sections only; the readers make no file call.

R4A_T0 = "2026-12-20T10:00:00Z"  # the re-stream's accepted_utc in these tests


def _r4a_state(sid, *, reason=None, utc=R4A_T0, split="public"):
    rec = {"status": "accepted", "scene": sid, "split": split, "accepted_utc": utc, "sha1": "0" * 40}
    if reason is not None:
        rec.update(restream=True, restream_reason=reason, receipts_before=1,
                   previous_accepted_utc="2026-12-16T09:00:00Z")
    return x_download.SceneState(sid, accepted=rec, n_accepted=1 if reason is None else 2)


def _r4a_check(*entries, kind="t_raster_check", all_ok=None):
    scenes = [{"scene": s, "ok": ok, "utc": u, "decode_seconds": 5.0, "differences": []} for s, ok, u in entries]
    return {"kind": kind, "utc": entries[-1][2] if entries else R4A_T0, "rule_version": "4.0", "scenes": scenes,
            "all_ok": all(e[1] for e in entries) if all_ok is None else all_ok, "gate_report_sha256": "0" * 64}


def _r4a_states():
    return {"t1": _r4a_state("t1", reason="cache"), "t2": _r4a_state("t2"), "t3": _r4a_state("t3", reason="C1"),
            "t4": _r4a_state("t4", reason="cache", utc="2026-12-20T11:00:00Z"),
            "v1": _r4a_state("v1", reason="cache", split="validation"),
            "t5": x_download.SceneState("t5")}


def test_r4a_restreamed_t_scenes_lists_the_cache_restreams_of_t_in_t_order():
    states = _r4a_states()
    t = ["t4", "t2", "t3", "t1", "t5", "t9"]
    assert x_download.restreamed_t_scenes(states, t) == [("t4", "2026-12-20T11:00:00Z"), ("t1", R4A_T0)]
    assert x_download.restreamed_t_scenes(states, []) == []
    assert x_download.restreamed_t_scenes(states, ["v1", "t3"]) == [("v1", R4A_T0)]  # the caller names T only
    # a scene whose latest accepted record is no re-stream is never listed, whatever came before
    plain = dict(states, t1=_r4a_state("t1"))
    assert x_download.restreamed_t_scenes(plain, ["t1"]) == []
    restream_false = _r4a_state("t1")
    restream_false.accepted.update(restream=False, restream_reason="cache")
    assert x_download.restreamed_t_scenes({"t1": restream_false}, ["t1"]) == []
    no_time = _r4a_state("t1", reason="cache")
    del no_time.accepted["accepted_utc"]
    assert x_download.restreamed_t_scenes({"t1": no_time}, ["t1"]) == [("t1", None)]
    no_time.accepted["accepted_utc"] = 20261220
    assert x_download.restreamed_t_scenes({"t1": no_time}, ["t1"]) == [("t1", None)]
    for bad in ("t1", b"t1"):
        with pytest.raises(TypeError):
            x_download.restreamed_t_scenes(states, bad)
        with pytest.raises(TypeError):
            x_download.pending_t_restreams(states, bad, None)
    assert x_download.RASTER_CHECK_KIND == "t_raster_check"


def test_r4a_pending_t_restreams_until_a_later_passing_raster_check():
    states = _r4a_states()
    t = ["t1", "t2", "t3", "t4"]
    later, later4 = "2026-12-20T10:00:01Z", "2026-12-20T11:00:01Z"
    for section in (None, {}, {"events": []}, [], "x", {"events": None}, {"events": {"0": _r4a_check(("t1", True,
                                                                                                         later))}}):
        assert x_download.pending_t_restreams(states, t, section) == ["t1", "t4"], section
    sec = {"events": [_r4a_check(("t1", True, later))]}
    assert x_download.pending_t_restreams(states, t, sec) == ["t4"]
    sec["events"].append(_r4a_check(("t2", True, later4), ("t4", True, later4)))
    assert x_download.pending_t_restreams(states, t, sec) == []
    assert x_download.pending_t_restreams(states, ["t4", "t1"], {"events": [_r4a_check(("t1", True, later))]}) \
        == ["t4"]
    # not a release: the same second, an earlier check, a failing entry, another scene, another kind, bad entries
    for ev in (_r4a_check(("t1", True, R4A_T0)), _r4a_check(("t1", True, "2026-12-20T09:59:59Z")),
               _r4a_check(("t1", False, later)), _r4a_check(("t1", "true", later)), _r4a_check(("t2", True, later)),
               _r4a_check(("t1", True, later), kind="t_verification"), _r4a_check(("t1", 1, later)),
               _r4a_check(("t1", True, "2026-12-20 10:00:01")), _r4a_check(("t1", True, None)),
               {"kind": "t_raster_check", "scenes": "t1", "all_ok": True},
               {"kind": "t_raster_check", "scenes": None, "all_ok": True}, {"kind": "t_raster_check", "all_ok": True},
               {"kind": "t_raster_check", "utc": later, "all_ok": True, "scenes": [{"scene": "t1", "ok": True}]},
               {"kind": "t_raster_check", "scenes": [["t1", True, later]], "all_ok": True},
               {"kind": "t_raster_check", "scenes": [{"ok": True, "utc": later}], "all_ok": True}, "t1", None):
        assert x_download.pending_t_restreams(states, ["t1"], {"events": [ev]}) == ["t1"], ev
    # one passing entry of a check whose other scene failed releases its scene
    mixed = {"events": [_r4a_check(("t1", True, later), ("t4", False, later4))]}
    assert x_download.pending_t_restreams(states, t, mixed) == ["t4"]


def test_r4a_pending_t_restreams_fails_closed_and_follows_a_new_restream():
    later = "2026-12-20T10:00:01Z"
    bad = {"t1": _r4a_state("t1", reason="cache", utc="not a time")}
    assert x_download.pending_t_restreams(bad, ["t1"], {"events": [_r4a_check(("t1", True, later))]}) == ["t1"]
    gone = _r4a_state("t1", reason="cache")
    del gone.accepted["accepted_utc"]
    assert x_download.pending_t_restreams({"t1": gone}, ["t1"], {"events": [_r4a_check(("t1", True, later))]}) \
        == ["t1"]
    # a second cache re-stream after a passing check waits for a new check
    again = {"t1": _r4a_state("t1", reason="cache", utc="2026-12-21T08:00:00Z")}
    sec = {"events": [_r4a_check(("t1", True, later))]}
    assert x_download.pending_t_restreams(again, ["t1"], sec) == ["t1"]
    sec["events"].append(_r4a_check(("t1", True, "2026-12-21T08:00:05Z")))
    assert x_download.pending_t_restreams(again, ["t1"], sec) == []
    # a C1 re-stream or a plain receipt is never pending, with or without checks
    states = {"t3": _r4a_state("t3", reason="C1"), "t2": _r4a_state("t2")}
    assert x_download.pending_t_restreams(states, ["t2", "t3"], None) == []


def test_r4a_restream_readers_make_no_file_call(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the re-stream readers made a file-system call")

    states = _r4a_states()
    sec = {"events": [_r4a_check(("t1", True, "2026-12-20T10:00:01Z"))]}
    with monkeypatch.context() as m:  # only around the calls, so a failure is still reported
        for name in ("open", "stat", "lstat", "scandir", "listdir"):
            m.setattr(os, name, refuse)
        m.setattr(builtins, "open", refuse)
        got = []
        try:
            got = [x_download.pending_t_restreams(states, ["t1", "t4"], sec),
                   x_download.restreamed_t_scenes(states, ["t1"]),
                   x_download.restream_pending_text(["t4"], "the public labels run")]
        except Exception as e:  # noqa: BLE001  (reported after the patches are undone)
            got = [e]
    assert got[:2] == [["t4"], [("t1", R4A_T0)]] and "t4" in got[2], got


def test_r4a_restream_pending_text_names_the_scenes_and_the_way_out():
    text = x_download.restream_pending_text(["t4", "t1"], "every other x_phase2 subcommand")
    assert text.startswith("T scene(s) t4, t1 were streamed again for reason cache") and text.isascii()
    assert "x_phase2.py check --rasters --scene ID" in text and "QA11 (b)" in text and "DEC22 item 8" in text
    assert text.endswith("every other x_phase2 subcommand waits")
    for bad in ([], (), "t1"):
        with pytest.raises((ValueError, TypeError)):
            x_download.restream_pending_text(bad, "x")


# ---------------------------------------------------------------- code round R4a: QA11 (b), B1 minor (iii), QA14
# The downloader side of the R4 design (plan P2-04, questions QA11 (b), QA12 and QA14; DEC22 items 8 and 13). Once
# T is complete without a C-X2 cut (x_download.t_complete_without_cut, computed with plan_split and cx2_verdict in
# the downloader, which never imports x_g0x), a re-stream that could change T is refused (exit 2, no record), and
# the one re-stream left is the raster-only re-stream of an accepted T scene, --restream ID --restream-reason cache
# --approved UTC: the same SHA-1, no sealed cache touched, the approval later than the scene's latest receipt and
# than the failing x_phase2.py check --rasters entry it answers, and not in the future. Its accepted line carries
# the fields of INTERFACES.md section 20.18, so the re-stream readers above hold the scene until a later
# passing check --rasters entry exists. Under a C-X2 cut the S1 (4) refusal stays as decided.

def _r4a_mrecs(p) -> dict:
    return {r["scene_id"]: r for r in json.loads(Path(p["man"]).read_text())["scenes"]}


def _r4a_accepted(dest: Path, sid: str) -> list:
    return [r for r in log_lines(dest / x_download.LOG_NAME, "accepted") if r["scene"] == sid]


def _r4a_logs(dest: Path) -> tuple:
    """The bytes of the downloader's two logs (None for a log that does not exist)."""
    return tuple((dest / n).read_bytes() if (dest / n).is_file() else None
                 for n in (x_download.LOG_NAME, x_download.FAIL_LOG_NAME))


def _r4a_t_log(*events) -> Path:
    """The phase2 section of the default public G0-X log (logs/x_phase2_checks.json, the T log, through the test
    rail) set to these events; the other sections of the file are kept."""
    log = _default_g0x_log("public")
    data = json.loads(log.read_text()) if log.is_file() else {}
    data["phase2"] = {"rule_version": "4.0", "events": list(events)}
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(data))
    return log


def _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash, *, how="complete"):
    """T complete without a cut ("complete": the 3 public scenes of a T of 3; "exhausted": the public order of 3
    exhausted with 2 >= T_MIN 2 after the second scene failed G0-X item 3), every other T scene with a passing
    G0-X line, and the folder of the first T scene moved away (a lost raster). The returned _phase2 dict gains
    "lost" (that scene) and "acc" (the accepted_utc of its receipt, a datetime)."""
    p = _phase2(tmp_path, server, capfd, monkeypatch, n_pub=3, t_size=3, t_min=2)
    po, dest = p["porder"], p["dest"]
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is complete" in out, (rc, out, err)
    for i, sid in enumerate(po):
        g0x(dest, sid, "public", failed=(3,) if how == "exhausted" and i == 1 else ())
    plan = x_download.plan_split(po, x_download.read_states(dest, _r4a_mrecs(p)), 3)
    assert (plan.state, plan.n_pass) == (("complete", 3) if how == "complete" else ("exhausted", 2))
    (dest / "public" / po[0]).rename(tmp_path / "lost_p0")
    p.update(lost=po[0], acc=x_download._parse_utc(_r4a_accepted(dest, po[0])[-1]["accepted_utc"]))
    return p


def _r4a_clock(monkeypatch, p, hours: float = 3.0) -> datetime:
    """The downloader's clock moved to `hours` after the lost scene's receipt (approvals before it are past)."""
    now = p["acc"] + timedelta(hours=hours)
    monkeypatch.setattr(x_download, "_now", lambda: now)
    return now


def _r4a_cache(capfd, p, trash, *extra):
    return _t_run(capfd, p, trash, "--restream", p["lost"], "--restream-reason", "cache", *extra)


def _r4a_h(p, hours: float) -> str:
    return x_download._utc(p["acc"] + timedelta(hours=hours))


@pytest.mark.parametrize("case", ["complete", "exhausted", "exhausted_below", "open", "systematic", "cut",
                                  "cut_below", "after_cut", "cut_beyond"])
def test_r4a_t_complete_without_cut_agrees_with_x_g0x_complete_t(tmp_path, monkeypatch, case):
    """QA11 (b): the downloader decides "T complete without a cut" itself, from plan_split and cx2_verdict (it never
    imports x_g0x); on synthetic states (every received scene with a G0-X line) it agrees with x_g0x.complete_t
    ending T as "complete" or "public order exhausted": true for a complete walk, an order exhausted with at least
    T_MIN and a cut logged beyond a complete walk; false for an open walk, a walk the rule stops and every cut."""
    import x_g0x
    from sarscreen import xroot
    monkeypatch.setattr(x_g0x, "T_SIZE", 3)
    monkeypatch.setattr(x_g0x, "T_MIN", 2)
    monkeypatch.setattr(x_download, "T_MIN", 2)
    order = [sid_of(560 + i, "p") for i in range(5)]
    spec, cut_at = {"complete": ("ppp", None), "exhausted": ("pgpgg", None), "exhausted_below": ("pgggg", None),
                    "open": ("pp", None), "systematic": ("nnn", None), "cut": ("pp", 2), "cut_below": ("p", 1),
                    "after_cut": ("ppp", 0), "cut_beyond": ("ppp", 4)}[case]
    states = {}
    for sid, c in zip(order, spec):
        if c == "n":  # failed G0-X item 2 after a second SHA-1 mismatch: not received
            states[sid] = x_download.SceneState(sid, mismatches=2)
            continue
        line = {"scene": sid, "split": "public", "passed": c == "p", "failed_items": [] if c == "p" else [3]}
        states[sid] = x_download.SceneState(sid, accepted={"status": "accepted", "scene": sid, "split": "public"},
                                            n_accepted=1, g0x=line)
    recs = [] if cut_at is None else [{"status": "failed", "scene": order[cut_at], "split": "public", "kind": "disk"}]
    (tmp_path / x_download.FAIL_LOG_NAME).write_text("".join(json.dumps(r) + "\n" for r in recs))
    plan = x_download.plan_split(order, states, 3)
    verdict = x_download.cx2_verdict(plan, x_download.cx2_cut_index(order, recs), x_download.T_MIN)[0]
    got = x_download.t_complete_without_cut(plan, verdict)
    try:
        _t, end = x_g0x.complete_t(order, states, tmp_path, gate=xroot.synthetic_gate(tmp_path))
    except x_g0x.Refused:  # RuleStop included
        end = None
    assert got is (end in ("complete", "public order exhausted"))
    assert got is (case in ("complete", "exhausted", "cut_beyond")), (case, plan, verdict)
    monkeypatch.setattr(x_download, "T_MIN", 3)  # T_MIN is read at call time
    assert x_download.t_complete_without_cut(plan, verdict) is (case in ("complete", "cut_beyond"))


def test_r4a_qa11_names_and_the_record_fields(capfd):
    """INTERFACES.md sections 20.2 and 20.18: the T log section read by the downloader is the one x_tcachelist
    names, RunContext.approved defaults to None, the T cache text says what the re-stream is, and --approved is an
    option of the command line."""
    import dataclasses
    import x_tcachelist
    assert x_download.T_LOG_SECTION == x_tcachelist.PHASE2_SECTION == "phase2"
    assert x_holds.G0X_LOG_REL[x_holds.PUBLIC] == x_tcachelist.PHASE2_LOG
    assert {f.name: f.default for f in dataclasses.fields(x_download.RunContext)}["approved"] is None
    text = x_download.RESTREAM_T_CACHE_TEXT
    assert text.isascii() and "same SHA-1" in text and "no sealed cache" in text and "QA11 (b)" in text
    assert "x_phase2.py check --rasters --scene ID" in text
    assert set(x_download.RESTREAM_REASONS) == {"C1", "cache"}
    assert x_download.main(["--help"]) == 0
    out = capfd.readouterr()[0]
    assert "--approved UTC" in out and "QA11 (b)" in out


@pytest.mark.parametrize("how", ["complete", "exhausted"])
def test_r4a_qa11_c1_restream_refused_once_t_is_complete_without_a_cut(tmp_path, server, trash, capfd, monkeypatch,
                                                                       how):
    """QA11 (b) (fail-first): once T is complete without a cut (its size reached, or the public order exhausted
    with at least T_MIN), a T re-stream for reason C1 could change T and is refused (exit 2, no record), dry runs
    included, naming the one re-stream left; nothing is streamed and neither downloader log changes. It was
    streamed and logged as a second accepted line (exit 0)."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash, how=how)
    dest, lost = p["dest"], p["lost"]
    hits, logs = len(server.hits), _r4a_logs(dest)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _t_run(capfd, p, trash, "--restream", lost, "--restream-reason", "C1", *extra)
        assert rc == 2 and "--restream refused: T is complete without a cut" in err, (extra, rc, out, err)
        assert "could change T" in err and "--restream-reason cache --approved UTC" in err and "QA11 (b)" in err
        assert "nothing is streamed" in err
    assert len(server.hits) == hits and _r4a_logs(dest) == logs and not (dest / "public" / lost).exists()


def test_r4a_qa11_t_cache_restream_needs_the_approval_time(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b), DEC22 item 13 (fail-first): the raster-only re-stream of an accepted T scene once T is complete is
    refused (exit 2, nothing streamed or logged) without --approved, with a time not in the UTC form, in the
    future, not later than the scene's latest receipt, or not later than the failing check --rasters entry it
    answers; with a valid approval (dry run first) it streams the scene again with the same SHA-1 and appends one
    accepted line with restream true, reason cache, receipts_before, previous_accepted_utc and approved_utc. The
    scene then waits for check --rasters (x_download.pending_t_restreams) until a later passing entry exists, and
    the walk is unchanged. It was refused as "D scenes only" (and --approved was no option)."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash)
    dest, lost, po = p["dest"], p["lost"], p["porder"]
    _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, 1))))  # the failing check the re-stream answers
    now = _r4a_clock(monkeypatch, p)
    hits, logs = len(server.hits), _r4a_logs(dest)
    for extra, want in (([], "needs --approved UTC"),
                        (["--approved", "2026-12-20 10:00:00"], "not a UTC time of the form"),
                        (["--approved", _r4a_h(p, 2)[:-1]], "not a UTC time of the form"),
                        (["--approved", _r4a_h(p, 2).lower()], "not a UTC time of the form"),  # parses, not canonical
                        (["--approved", x_download._utc(now + timedelta(seconds=1))], "lies in the future"),
                        (["--approved", _r4a_h(p, 0)], "not later than the scene's latest receipt"),
                        (["--approved", _r4a_h(p, -24)], "not later than the scene's latest receipt"),
                        (["--approved", _r4a_h(p, 1)], "not later than the failing x_phase2.py check --rasters entry"),
                        (["--approved", _r4a_h(p, 0.5)], "not later than the failing x_phase2.py check --rasters")):
        rc, out, err = _r4a_cache(capfd, p, trash, *extra)
        assert rc == 2 and "--restream refused" in err and want in err, (extra, rc, out, err)
        assert "nothing is streamed" in err
    assert len(server.hits) == hits and _r4a_logs(dest) == logs
    ok = _r4a_h(p, 2)
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", ok, "--dry-run")
    assert rc == 0 and "dry run" in out and "same SHA-1" in out and len(server.hits) == hits, (rc, out, err)
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", x_download._utc(now))  # the approval may be now
    assert rc == 0 and "received again" in out, (rc, out, err)
    assert f"the scene waits for x_phase2.py check --rasters --scene {lost} before any other phase-2 step" in out
    assert server.hits[hits:] == [f"/xview3/{lost}.tar.gz"]
    recs = _r4a_accepted(dest, lost)
    assert len(recs) == 2
    first, again = recs
    assert (again["restream"], again["restream_reason"], again["receipts_before"]) == (True, "cache", 1)
    assert again["approved_utc"] == x_download._utc(now) and again["accepted_utc"] == x_download._utc(now)
    assert again["previous_accepted_utc"] == first["accepted_utc"] and again["sha1"] == first["sha1"]
    assert (again["position"], again["selected_as"], again["split"]) == (first["position"], first["selected_as"],
                                                                         "public")
    assert "approved_utc" not in first and "restream" not in first
    assert (dest / "public" / lost / lost / "VV_dB.tif").is_file()
    assert_files_clean(dest / x_download.LOG_NAME)
    # the readers of INTERFACES.md section 20.18 hold the scene until a passing check --rasters entry later
    # than the re-stream's receipt
    states = x_download.read_states(dest, _r4a_mrecs(p))
    sec = json.loads(_default_g0x_log("public").read_text())["phase2"]
    assert x_download.restreamed_t_scenes(states, po) == [(lost, x_download._utc(now))]
    assert x_download.pending_t_restreams(states, po, sec) == [lost]
    sec["events"].append(_r4a_check((lost, True, x_download._utc(now))))  # the same second releases nothing
    assert x_download.pending_t_restreams(states, po, sec) == [lost]
    sec["events"].append(_r4a_check((lost, True, x_download._utc(now + timedelta(seconds=1)))))
    assert x_download.pending_t_restreams(states, po, sec) == []
    # the walk is unchanged: T complete, nothing more streamed by a normal run
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is complete: 3 of 3" in out and len(server.hits) == hits + 1, (rc, out, err)


def test_r4a_qa11_the_failing_check_a_cache_restream_answers():
    """DEC22 item 13: _failing_check_problem(scene, approved, accepted, phase2 section) is None only when the
    latest t_raster_check entry of the scene whose own utc is later than its receipt failed and the approval is
    strictly later than it (the later of the entry's time and its event's time). No such entry, a latest entry that
    passed, or a section, event or entry of the scene out of form is a refusal (fail-closed); other scenes and other
    kinds of events are read past."""
    f = x_download._failing_check_problem
    acc = datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc)

    def h(x):
        return acc + timedelta(hours=x)

    def u(x):
        return x_download._utc(h(x))

    fail1 = _r4a_check(("t1", False, u(1)))
    assert f("t1", h(2), acc, {"events": [fail1]}) is None
    assert f("t1", h(1) + timedelta(seconds=1), acc, {"events": [fail1]}) is None
    assert "not later than the failing" in f("t1", h(1), acc, {"events": [fail1]})
    late_event = dict(fail1, utc=u(2))  # the event written after the entry: the later time bounds the approval
    assert "not later than the failing" in f("t1", h(1.5), acc, {"events": [late_event]})
    assert f("t1", h(2) + timedelta(seconds=1), acc, {"events": [late_event]}) is None
    # an earlier pass and a later failure: the failure is the latest; a mixed check with another scene
    mixed = _r4a_check(("t2", True, u(1)), ("t1", False, u(1.25)))
    assert f("t1", h(2), acc, {"events": [_r4a_check(("t1", True, u(0.5))), fail1, mixed]}) is None
    assert "not later than the failing" in f("t1", h(1.25), acc, {"events": [fail1, mixed]})
    # read past: other scenes, other kinds (even out of form), an entry of another scene out of form
    other = {"events": [{"kind": "t_verification", "scenes": "x"}, {"kind": "stop", "utc": "x"},
                        _r4a_check(("t2", False, u(1))), dict(_r4a_check(("t2", "no", u(1))), utc="x"), fail1]}
    assert f("t1", h(2), acc, other) is None
    # no failing check of the scene after its receipt
    for sec in (None, {}, {"events": []}, {"rule_version": "4.0"}, {"events": [_r4a_check(("t2", False, u(1)))]},
                {"events": [_r4a_check(("t1", False, u(-1)))]}, {"events": [_r4a_check(("t1", False, u(0)))]},
                {"events": [dict(fail1, kind="t_verification")]}):
        got = f("t1", h(2), acc, sec)
        assert got is not None and "no x_phase2.py check --rasters entry of the scene after its latest receipt" \
            in got and "check --rasters --scene t1 first" in got, sec
    # the entry's own utc decides whether the check saw the receipt's raster: a check that read the raster before (or
    # in the second of) the latest receipt is no check of that receipt, whenever its event was written
    for x in (-1, 0):
        overlap = dict(_r4a_check(("t1", False, u(x))), utc=u(1))
        got = f("t1", h(3), acc, {"events": [overlap]})
        assert got is not None and "no x_phase2.py check --rasters entry of the scene after its latest receipt" in got
        assert f("t1", h(3), acc, {"events": [fail1, dict(overlap, utc=u(2))]}) is None  # nor does it hide fail1
        assert f("t1", h(3), acc, {"events": [fail1, dict(_r4a_check(("t1", True, u(x))), utc=u(2))]}) is None
        assert f("t1", h(1.5), acc, {"events": [fail1, dict(overlap, utc=u(2))]}) is None  # nor bound the approval
    # the latest entry passed: nothing to answer (also when it shares the second with a failure written before it)
    for evs in ([fail1, _r4a_check(("t1", True, u(1.5)))], [_r4a_check(("t1", False, u(1)), ("t1", True, u(1)))]):
        got = f("t1", h(2), acc, {"events": evs})
        assert got is not None and "passed" in got and "no failing check" in got, evs
    # out of form: refused, never read past (fail-closed)
    bad_entries = ({"scene": "t1", "ok": "false", "utc": u(1)}, {"scene": "t1", "ok": 0, "utc": u(1)},
                   {"scene": "t1", "utc": u(1)}, {"scene": "t1", "ok": False, "utc": "2026-12-20 11:00:00"},
                   {"scene": "t1", "ok": False}, {"scene": "t1", "ok": False, "utc": 20261220},
                   {"scene": 7, "ok": False, "utc": u(1)}, {"ok": False, "utc": u(1)}, ["t1", False, u(1)], "t1")
    for entry in bad_entries:
        sec = {"events": [fail1, dict(fail1, scenes=[entry])]}
        got = f("t1", h(2), acc, sec)
        assert got is not None and "not in the expected form" in got, entry
    for sec in ([], "x", {"events": {}}, {"events": "x"}, {"events": [fail1, "x"]}, {"events": [fail1, None]},
                {"events": [fail1, dict(fail1, scenes="t1")]}, {"events": [fail1, dict(fail1, scenes=None)]},
                {"events": [fail1, {k: v for k, v in fail1.items() if k != "scenes"}]},
                {"events": [dict(fail1, utc="not a time")]},
                {"events": [{k: v for k, v in fail1.items() if k != "utc"}]}):
        got = f("t1", h(2), acc, sec)
        assert got is not None and "not in the expected form" in got, sec
    for got in (f("t1", h(2), acc, None), f("t1", h(1), acc, {"events": [fail1]}), f("t1", h(2), acc, [])):
        assert got.isascii() and "DEC22 item 13" in got


def test_r4a_both_raster_check_readers_use_one_clock_rule():
    """Seam of code round R4a (INTERFACES.md sections 20.6 and 20.18): the release reader (pending_t_restreams) and
    the failing-check reader (_failing_check_problem) read the one t_raster_check schema with one clock rule: an
    entry is a check of the latest receipt when its own utc is strictly later than the receipt's accepted_utc,
    whatever the event's utc is. So an entry that releases the scene when it passes is the entry that the next
    re-stream answers when it fails, and no other."""
    receipt = x_download._parse_utc(R4A_T0)
    states = {"t1": _r4a_state("t1", reason="cache")}

    def u(s):
        return x_download._utc(receipt + timedelta(seconds=s))

    seen = []
    for entry_s in (-3600, -1, 0, 1, 3600):
        for event_s in (-3600, -1, 0, 1, 3600, 7200):
            passing, failing = ({"events": [dict(_r4a_check(("t1", ok, u(entry_s))), utc=u(event_s))]}
                                for ok in (True, False))
            released = x_download.pending_t_restreams(states, ["t1"], passing) == []
            answers = x_download._failing_check_problem("t1", receipt + timedelta(hours=3), receipt, failing) is None
            assert released == answers == (entry_s > 0), (entry_s, event_s)
            assert x_download.pending_t_restreams(states, ["t1"], failing) == ["t1"]
            assert x_download._failing_check_problem("t1", receipt + timedelta(hours=3), receipt, passing) is not None
            seen.append(released)
    assert seen.count(True) == 12 and seen.count(False) == 18


def test_r4a_qa11_the_approval_bounds_fail_closed(monkeypatch):
    """DEC22 item 13, pure: _t_cache_approval_problem needs the approval, refuses a future one and bounds it by the
    scene's latest receipt; a scene without a receipt or with an accepted_utc out of form refuses (fail-closed),
    before the T log is read (the read is pinned to fail if reached)."""
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(x_download, "_now", lambda: now)

    def no_read(*a, **k):
        raise AssertionError("the T log is read only when the time bounds hold")
    monkeypatch.setattr(x_download.x_holds, "read_g0x_log", no_read)
    ok_state = x_download.SceneState("t1", accepted={"accepted_utc": "2026-12-20T09:00:00Z"}, n_accepted=1)
    msg = x_download._t_cache_approval_problem("t1", ok_state, None)
    assert "needs --approved UTC" in msg and "DEC22 item 13" in msg
    assert "lies in the future" in x_download._t_cache_approval_problem("t1", ok_state, "2026-12-20T12:00:01Z")
    for at in ("2026-12-20T09:00:00Z", "2026-12-19T09:00:00Z"):
        assert "not later than the scene's latest receipt" in x_download._t_cache_approval_problem("t1", ok_state, at)
    for st in (None, x_download.SceneState("t1"), x_download.SceneState("t1", accepted={}),
               x_download.SceneState("t1", accepted={"accepted_utc": "not a time"}),
               x_download.SceneState("t1", accepted={"accepted_utc": 7})):
        msg = x_download._t_cache_approval_problem("t1", st, "2026-12-20T11:00:00Z")
        assert "no valid accepted_utc" in msg and msg.isascii(), (st, msg)


@pytest.mark.parametrize("case", ["no_log", "no_section", "not_json", "not_object", "latest_passed", "bad_entry",
                                  "before_receipt"])
def test_r4a_qa11_a_cache_restream_reads_the_failing_check_from_the_t_log(tmp_path, server, trash, capfd,
                                                                         monkeypatch, case):
    """DEC22 item 13: the downloader reads the failing check from the phase2 section of the default public G0-X log
    (logs/x_phase2_checks.json, x_holds.default_log) only for a T cache re-stream; no log or section, a log that
    cannot be read, a latest entry that passed, an entry out of form or only an entry older than the receipt
    refuse the re-stream (exit 2) with a valid approval; nothing is streamed or logged."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash)
    dest, lost = p["dest"], p["lost"]
    log = _default_g0x_log("public")
    if case == "no_section":
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps({"g0x": {}}))
    elif case in ("not_json", "not_object"):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("{not json" if case == "not_json" else "[]")
    elif case == "latest_passed":
        _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, 1))), _r4a_check((lost, True, _r4a_h(p, 1.5))))
    elif case == "bad_entry":
        _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, 1))), _r4a_check((lost, "false", _r4a_h(p, 1.5))))
    elif case == "before_receipt":
        _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, -1))))
    if case == "no_log":
        assert not log.exists()
    _r4a_clock(monkeypatch, p)
    hits, logs = len(server.hits), _r4a_logs(dest)
    want = {"no_log": "no x_phase2.py check --rasters entry", "no_section": "no x_phase2.py check --rasters entry",
            "before_receipt": "no x_phase2.py check --rasters entry", "not_json": "cannot be read",
            "not_object": "cannot be read", "latest_passed": "passed", "bad_entry": "not in the expected form"}[case]
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", _r4a_h(p, 2))
    assert rc == 2 and "--restream refused" in err and want in err, (rc, out, err)
    assert len(server.hits) == hits and _r4a_logs(dest) == logs


def test_r4a_qa11_t_cache_restream_leaves_sealed_caches_unchanged(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b): a raster-only T re-stream changes no sealed cache and no G0-X log: the phase-1 caches of the test
    project (_verified_caches), a stand-in sealed T cache tree and D fine-cell tree (read-only files) and both
    default G0-X logs are byte-identical, with the same modes, after the re-stream (the downloader writes only the
    scene folder and its own logs under the destination)."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash)
    proj, dest, lost = p["proj"], p["dest"], p["lost"]
    for rel, data in ((f"cache/xview3_t/{p['porder'][1]}/geometry.npz", b"sealed T cache"),
                      (f"cache/xview3_t/{p['porder'][2]}/sea.npz", b"sealed T cache 2"),
                      (f"cache/xview3_dcells/{p['vid']}/cfar_cells_400.npz", b"sealed D fine cells")):
        q = proj.joinpath(*rel.split("/"))
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(data)
        q.chmod(0o444)
    _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, 1))))
    _r4a_clock(monkeypatch, p)

    def snapshot():
        files = sorted(q for q in (proj / "cache").rglob("*") if q.is_file())
        logs = [_default_g0x_log(s) for s in ("validation", "public")]
        return (x_cachelist.folder_digest(proj / "cache"), [(q, q.stat().st_mode) for q in files],
                [q.read_bytes() for q in logs])

    before = snapshot()
    assert before[0][0] >= 3
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", _r4a_h(p, 2))
    assert rc == 0 and "received again" in out, (rc, out, err)
    assert snapshot() == before


def test_r4a_qa11_t_cache_restream_with_another_sha1_stops(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b) ("needs the same SHA-1"): a server that sends other bytes for the scene gives a SHA-1 mismatch,
    streamed once more; the second mismatch since the latest receipt stops (exit 4) with no new accepted line;
    both failure records carry restream true, reason cache and the approval; the scene stays as it was (no folder
    back, nothing pending) and T is unchanged."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash)
    dest, lost, po = p["dest"], p["lost"], p["porder"]
    server.routes[f"/xview3/{lost}.tar.gz"] = ("ok", make_scene_tgz(lost, seed=99, size=20_000))
    _r4a_t_log(_r4a_check((lost, False, _r4a_h(p, 1))))
    _r4a_clock(monkeypatch, p)
    hits, ok = len(server.hits), _r4a_h(p, 2)
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", ok)
    assert rc == x_download.EXIT_ASK and "second SHA-1 mismatch since the latest receipt" in err, (rc, out, err)
    assert len(server.hits) == hits + 2 and len(_r4a_accepted(dest, lost)) == 1
    assert not (dest / "public" / lost).exists()
    r = [x for x in fails(dest) if x["scene"] == lost]
    assert [(x["kind"], x["restream"], x["restream_reason"], x["receipts_before"], x["approved_utc"]) for x in r] == [
        ("sha1_mismatch", True, "cache", 1, ok)] * 2
    states = x_download.read_states(dest, _r4a_mrecs(p))
    assert x_download.pending_t_restreams(states, po, None) == []
    assert states[lost].restream_mismatches == 2 and states[lost].outcome() == "passed"
    plan = x_download.plan_split(po, states, 3)
    assert (plan.state, plan.n_pass) == ("complete", 3) and _cut_records(dest) == []


def test_r4a_qa11_t_cache_restream_needs_a_passing_g0x_result(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b) ("a raster-only re-stream of an accepted T scene"): with T complete (the order exhausted with 2 >=
    T_MIN), the T scene that failed G0-X item 3 is no scene of T, and its cache re-stream is refused (exit 2) even
    with a valid approval and a failing check; nothing is streamed or logged."""
    p = _r4a_complete_t(tmp_path, server, capfd, monkeypatch, trash, how="exhausted")
    dest, failed = p["dest"], p["porder"][1]
    (dest / "public" / failed).rename(tmp_path / "failed_p1")  # moved to the Trash by the G0-X tooling
    p.update(lost=failed, acc=x_download._parse_utc(_r4a_accepted(dest, failed)[-1]["accepted_utc"]))
    _r4a_t_log(_r4a_check((failed, False, _r4a_h(p, 1))))
    _r4a_clock(monkeypatch, p)
    hits, logs = len(server.hits), _r4a_logs(dest)
    rc, out, err = _r4a_cache(capfd, p, trash, "--approved", _r4a_h(p, 2))
    assert rc == 2 and "reason cache needs a T scene with a passing G0-X result" in err, (rc, out, err)
    assert "failed G0-X (items 3 to 5)" in err
    assert len(server.hits) == hits and _r4a_logs(dest) == logs


def test_r4a_qa11_cache_and_approved_scope(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b): before T is complete a T re-stream for reason cache is refused (with or without an approval) and
    reason C1 stays open (a lost raster while T is streamed); --approved is refused (exit 2) with reason C1, without
    --restream, with --scenes and with set D; a D cache re-stream needs no approval (its phase-1 meaning). Nothing
    is streamed or logged by the refusals."""
    p = _phase2(tmp_path, server, capfd, monkeypatch, n_pub=3, t_size=3, t_min=2)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0])[0] == 0  # T open: 1 of 3
    g0x(dest, po[0], "public")
    (dest / "public" / po[0]).rename(tmp_path / "lost_p0")
    p.update(lost=po[0], acc=x_download._parse_utc(_r4a_accepted(dest, po[0])[-1]["accepted_utc"]))
    _r4a_t_log(_r4a_check((po[0], False, _r4a_h(p, 1))))
    _r4a_clock(monkeypatch, p)
    ok = _r4a_h(p, 2)
    hits, logs = len(server.hits), _r4a_logs(dest)
    scope = "--approved UTC goes only with --set T --restream ID --restream-reason cache"
    d_cache = dl(p["lv"], p["man"], p["dp"], dest, "--set", "D", "--restream", p["vid"], "--restream-reason", "cache")
    for args, want in ((["--restream", po[0], "--restream-reason", "cache", "--approved", ok], "T is not complete"),
                       (["--restream", po[0], "--restream-reason", "cache"], "T is not complete"),
                       (["--restream", po[0], "--restream-reason", "C1", "--approved", ok], scope),
                       (["--approved", ok], scope), (["--scenes", po[1], "--approved", ok], scope),
                       (["--approved", ok, "--dry-run"], scope)):
        rc, out, err = _t_run(capfd, p, trash, *args)
        assert rc == 2 and want in err, (args, rc, out, err)
    rc, out, err = run_download(capfd, d_cache + ["--approved", ok], trash, p["proj"])
    assert rc == 2 and scope in err, (rc, out, err)
    assert len(server.hits) == hits and _r4a_logs(dest) == logs
    rc, out, err = _t_run(capfd, p, trash, "--restream", po[0], "--restream-reason", "C1")
    assert rc == 0 and "received again" in out, (rc, out, err)
    again = _r4a_accepted(dest, po[0])[-1]
    assert (again["restream"], again["restream_reason"]) == (True, "C1") and "approved_utc" not in again
    rc, out, err = run_download(capfd, d_cache, trash, p["proj"])
    assert rc == 0 and "received again" in out, err
    assert "approved_utc" not in log_lines(dest / x_download.LOG_NAME)[-1]
    # a D cache re-stream is none of T: its own reason text, and no word of the raster check a T scene waits for
    assert x_download.RESTREAM_REASONS["cache"] in out and x_download.RESTREAM_T_CACHE_TEXT not in out + err
    assert "waits for x_phase2.py check" not in out + err


def test_r4a_qa11_a_cut_keeps_s1_4_also_for_cache_with_approval(tmp_path, server, trash, capfd, monkeypatch):
    """QA11 (b) ("under a cut the S1 (4) refusal stays") and DEC22 item 13: once T is fixed by a logged C-X2 cut,
    a raster-only cache re-stream with a valid approval and a failing check is refused by S1 (4) (exit 2), dry runs
    included; nothing is streamed or logged."""
    p = _phase2(tmp_path, server, capfd, monkeypatch)
    po, dest = p["porder"], p["dest"]
    assert _t_run(capfd, p, trash, "--scenes", po[0], po[1])[0] == 0
    for sid in po[:2]:
        g0x(dest, sid, "public")
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(70 * GIB))
    rc, out, err = _t_run(capfd, p, trash)
    assert rc == 0 and "T is fixed" in out, err
    monkeypatch.setattr(x_download.shutil, "disk_usage", lambda q: _Usage(900 * GIB))
    (dest / "public" / po[0]).rename(tmp_path / "lost_p0")
    p.update(lost=po[0], acc=x_download._parse_utc(_r4a_accepted(dest, po[0])[-1]["accepted_utc"]))
    _r4a_t_log(_r4a_check((po[0], False, _r4a_h(p, 1))))
    _r4a_clock(monkeypatch, p)
    hits, logs = len(server.hits), _r4a_logs(dest)
    for extra in ([], ["--dry-run"]):
        rc, out, err = _r4a_cache(capfd, p, trash, "--approved", _r4a_h(p, 2), *extra)
        assert rc == 2 and "T is fixed" in err and "S1 (4)" in err, (extra, rc, out, err)
        assert "QA11" not in err
    assert len(server.hits) == hits and _r4a_logs(dest) == logs


def test_r4a_qa14_no_test_in_this_file_can_skip():
    """Question QA14 (code round R4a): xroot.junit_status counts a skipped test as not passing, so a skip in this
    file could leave a gate run open; the syntax tree of this file holds no skip of any kind (pytest.skip,
    pytest.importorskip, pytest.xfail, the skip, skipif and xfail marks, unittest's SkipTest), as a call, a mark,
    a name or an import. The free space of the isolated downloader test is injected instead."""
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    banned = {"skip", "skipif", "importorskip", "xfail", "SkipTest", "skipTest"}
    found = sorted({(n.lineno, n.attr) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in banned}
                   | {(n.lineno, n.id) for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in banned}
                   | {(n.lineno, a.name) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                      for a in n.names if a.name.split(".")[-1] in banned})
    assert found == [], found
    src = Path(__file__).read_text(encoding="utf-8")
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_download_cli_isolated_subprocess"]
    assert len(fn) == 1 and src.isascii()
    body = ast.get_source_segment(src, fn[0])
    assert "x_download.free_bytes = lambda p: int(sys.argv[4]); " in body and "sys.argv[5:]" in body
