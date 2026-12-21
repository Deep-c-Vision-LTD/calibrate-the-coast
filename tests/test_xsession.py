"""Tests of sarscreen.xsession (code round R7, P2-10; rule sections 8.9 and 8.10; QD1, DEC21 items 3, 5 and 6, DEC31
items 3, 4 and 7): the order of the timed runs, the append-only session file, run_timing with stub pipelines on a fake
clock, the checks of a session file and its per-place medians, the earlier session files of an opening, the conditions
of section 8.9, the process list and the 10-minute load trace. No test imports torch, sleeps or reads the machine: every
reader, runner and clock is a stand-in written here (timing's own readers are patched where a test runs them)."""

import hashlib
import json
import os
import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from sarscreen import rule_v3, timing, xnet, xp2run, xrun, xsession

ROWS = ("1", "2", "3", "4", "5", "5b", "6", "6b", "7", "8", "9", "9b", "10")  # the 13 timed rows in Table I order
PLACES = tuple(range(1, 11))  # the places of the 10 timing scenes


class Clock:
    """A fake clock: ``sleep`` moves it on and is recorded."""

    def __init__(self, t: float = 0.0):
        self.t, self.slept = t, []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


# ------------------------------------------------------------------ the order (QD1)


def test_the_order_is_that_of_timing_run_session(monkeypatch):
    """run_session with max_load=None, as tests/test_screens_pipeline.py calls it; its environment_info (sysctl, pmset,
    torch) is replaced."""
    monkeypatch.setattr(timing, "environment_info", lambda: {})
    calls = []

    def make(row):
        def fn(scene):
            calls.append((row, scene))
            return None, {"total": 0.0}
        return fn

    timing.run_session({r: make(r) for r in ROWS}, list(PLACES), repeats=5, warmup=1, seed=7, max_load=None,
                       log=lambda m: None)
    assert calls[:13] == [(r, 1) for r in ROWS] and len(calls) == 13 + 650  # its warm-ups first
    got = xsession.timing_order(ROWS, PLACES)
    assert [(row, s) for _, row, s in got] == calls[13:]
    assert [k for k, _, _ in got] == [k for k in range(5) for _ in range(130)]
    # literal pins (numpy.random.default_rng(7) alone, by hand): kills a change of the pair order
    assert (got[0], got[129], got[520], got[649]) == ((0, "1", 3), (0, "8", 9), (4, "4", 5), (4, "10", 10))


def test_the_single_round_of_the_cpu_step_is_that_of_run_session(monkeypatch):
    monkeypatch.setattr(timing, "environment_info", lambda: {})
    calls = []
    pipes = {r: (lambda r: lambda s: (calls.append((r, s)), (None, {"total": 0.0}))[1])(r) for r in ("2", "6b", "9")}
    timing.run_session(pipes, list(PLACES), repeats=1, warmup=1, seed=7, max_load=None, log=lambda m: None)
    got = xsession.timing_order(("2", "6b", "9"), PLACES, repeats=1)
    assert [(r, s) for _, r, s in got] == calls[3:] and {k for k, _, _ in got} == {0} and len(got) == 30


def test_each_round_has_its_own_permutation():
    got = xsession.timing_order(ROWS, PLACES)
    rounds = [tuple((r, s) for k, r, s in got if k == i) for i in range(5)]
    pairs = sorted((r, s) for r in ROWS for s in PLACES)
    assert all(sorted(x) == pairs for x in rounds)
    assert len(set(rounds)) == 5  # kills "one permutation for all rounds"
    assert xsession.timing_order(ROWS, PLACES) == got  # seed 7, the same every time


@pytest.mark.parametrize("rows, text", [(("1", "4o"), "4o is not timed"), (("4o",), "4o is not timed"),
                                        (("9v",), "9v is not timed"), (("2", "11"), "11 is not timed"),
                                        (("2", "1"), "Table I order"), (("2", "2"), "Table I order"),
                                        (("9", "9b", "8"), "Table I order")])
def test_row_4o_and_rows_out_of_order_are_refused(rows, text):
    with pytest.raises(xrun.RunRefused, match=re.escape(text)):
        xsession.timing_order(rows, PLACES)


# ------------------------------------------------------------------ the session file


def test_the_session_file_is_new_append_only_and_keeps_its_inode(tmp_path, monkeypatch):
    path = tmp_path / "timing_session_20261217T000000Z.jsonl"
    opened, real_open = [], os.open

    def spy(p, flags, mode=0o777, *a, **k):
        opened.append((os.fspath(p), flags, mode))
        return real_open(p, flags, mode, *a, **k)

    synced, real_fsync = [], os.fsync
    monkeypatch.setattr(xsession.os, "open", spy)
    monkeypatch.setattr(xsession.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    f = xsession.SessionFile(path)
    assert [(fl, m) for p, fl, m in opened if p == str(path)] == [
        (os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)]
    assert f.path == path and path.read_bytes() == b""
    ino = os.stat(path).st_ino
    objs = [{"x": 0.1 + 0.2, "kind": "start"}, {"kind": "run", "total": 1e-300, "t": [123456.789, 2.5]},
            {"kind": "end", "runs": 2}]
    before = b""
    for obj in objs:
        f.append(obj)
        now = path.read_bytes()
        assert now.startswith(before) and now.count(b"\n") == now.count(b"\n", 0, len(before)) + 1
        assert os.stat(path).st_ino == ino and len(synced) == objs.index(obj) + 1 and f.bytes == len(now)
        before = now
    data = f.final()
    f.close()
    assert data == path.read_bytes()
    assert [json.loads(x) for x in data.decode("ascii").splitlines()] == objs  # floats round-trip exactly
    assert data.decode("ascii").splitlines()[0] == '{"kind":"start","x":0.30000000000000004}'  # sorted, no spaces


def test_an_existing_name_is_refused_and_left_as_it_is(tmp_path):
    path = tmp_path / "timing_session_x.jsonl"
    path.write_bytes(b"old\n")
    with pytest.raises(FileExistsError):
        xsession.SessionFile(path)
    assert path.read_bytes() == b"old\n"


def test_the_session_file_goes_through_the_path_rail():
    with pytest.raises(xrun.ProjectPathRefused):
        xsession.SessionFile(xrun.REAL_PROJECT / "results" / "xview3" / "timing_session_x.jsonl")


@pytest.mark.parametrize("change", ["renamed", "replaced", "edited", "appended"])
def test_a_changed_session_file_is_the_stop_result_file_changed(tmp_path, change):
    path = tmp_path / "open_abcdef012345" / "timing_session_x.jsonl"
    path.parent.mkdir()
    f = xsession.SessionFile(path)
    f.append({"kind": "start", "rows": ["2"]})
    data = path.read_bytes()
    if change in ("renamed", "replaced"):
        os.rename(path, tmp_path / "moved.jsonl")
        if change == "replaced":  # the same bytes under the name, another file
            path.write_bytes(data)
    elif change == "edited":
        with open(path, "r+b") as g:
            g.write(b'{"kind":"start","rows":["9"]}')
    else:
        with open(path, "ab") as g:
            g.write(b'{"kind":"end","runs":0}\n')
    with pytest.raises(xrun.RunStop, match="stop and ask the author") as e:
        f.final()
    f.close()
    fields = e.value.record_fields
    assert fields["reason"] == "result_file_changed"
    assert [x["name"] for x in fields["files"]] == ["results/xview3/open_abcdef012345/timing_session_x.jsonl"]
    assert fields["files"][0]["expected"] == hashlib.sha256(data).hexdigest()


def test_a_short_write_raises_and_final_then_fails(tmp_path, monkeypatch):
    path = tmp_path / "open_abcdef012345" / "timing_session_x.jsonl"
    path.parent.mkdir()
    f = xsession.SessionFile(path)
    f.append({"kind": "start"})
    real = os.write
    monkeypatch.setattr(xsession.os, "write", lambda fd, b: real(fd, bytes(b)[:5]))
    with pytest.raises(OSError, match="short write"):
        f.append({"kind": "warmup", "row": "1", "place": 1})
    monkeypatch.setattr(xsession.os, "write", real)
    with pytest.raises(xrun.RunStop) as e:
        f.final()
    f.close()
    assert e.value.record_fields["reason"] == "result_file_changed"


# ------------------------------------------------------------------ the load wait (timing.wait_for_load)


@pytest.mark.parametrize("values", [[1.5], [1.9999], [3.0, 2.5, 2.0, 1.99], [2.0] * 200, [5.0] * 119 + [1.0]])
def test_wait_load_is_timing_wait_for_load_with_injected_readers(monkeypatch, values):
    def ours():
        clock, logs, it = Clock(100.0), [], iter(values)
        try:
            got = xsession.wait_load(loadavg=lambda: (next(it), 9.0, 9.0), clock=clock, sleep=clock.sleep,
                                     log=logs.append)
        except TimeoutError as e:
            got = ("TimeoutError", str(e))
        return got, clock.slept, logs

    def theirs():
        clock, logs, it = Clock(100.0), [], iter(values)
        monkeypatch.setattr(timing, "load_average", lambda: float(next(it)))
        monkeypatch.setattr(timing, "time", SimpleNamespace(monotonic=clock, sleep=clock.sleep))
        try:
            got = timing.wait_for_load(log=logs.append)
        except TimeoutError as e:
            got = ("TimeoutError", str(e))
        return got, clock.slept, logs

    a = ours()
    assert a == theirs()
    if values == [3.0, 2.5, 2.0, 1.99]:
        assert a[0] == 1.99 and a[1] == [15, 15, 15] and len(a[2]) == 3
    if values == [2.0] * 200:  # 2.0 is not below 2.0; the 122nd reading comes after 1,815 s > 1,800 s
        assert a[0] == ("TimeoutError", "1-minute load average still 2.00 >= 2.0") and a[1] == [15] * 121
    if values[-1] == 1.0:
        assert a[0] == 1.0 and len(a[1]) == 119  # 1,785 s: still inside the 30 minutes


# ------------------------------------------------------------------ run_timing


class Bench:
    """Stub pipelines on a fake clock (timing.Stopwatch reads it) and the callables of run_timing; every call goes into
    ``events``. A run of (row, place) in round k takes decode 1, screen 0 (row 2) or 2, detector = place and merge
    EXTRA[k] seconds, so T_{2,k} = place + 3 and T_{9,k} = place + 5 (medians); a warm-up takes 1,024 s. ``lost_at``
    and ``lpm_at``: the n-th conditions() reads battery power, or mains with Low Power Mode on; ``threads_bad_at``: the
    n-th threads() gives ``threads_bad``; ``extra``: the items the ``extra`` of run_timing gives (DEC21 item 4)."""

    EXTRA = (0.0, 1.0, 2.0, 3.0, 100.0)  # median 2, mean 21.2

    def __init__(self, monkeypatch, tmp_path, rows=("2", "9"), n=3, *, repeats=5, timeout_at=None, lost_at=None,
                 lpm_at=None, threads_bad_at=None, threads_bad=(8, 14), differs=None, extra=None):
        self.t = 1000.0
        monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter=lambda: self.t))
        self.rows, self.events, self.seen_at, self.warmed, self.count = rows, [], [], set(), {}
        self.timeout_at, self.lost_at, self.threads_bad_at, self.differs = timeout_at, lost_at, threads_bad_at, differs
        self.lpm_at, self.threads_bad, self.extra = lpm_at, threads_bad, extra
        self.n_wait = self.n_cond = self.n_threads = 0
        self.at = {"environment": {"pins": "kept"}}
        self.scenes = [SimpleNamespace(place=k) for k in range(1, n + 1)]
        self.order = xsession.timing_order(rows, range(1, n + 1), repeats=repeats)
        self.path = tmp_path / "open_abcdef012345" / "timing_session_20261217T000000Z.jsonl"
        self.path.parent.mkdir()
        self.out = xsession.SessionFile(self.path)
        self.out.append({"kind": "start", "rows": list(rows), "scenes": [f"T{k}" for k in range(1, n + 1)],
                         "repeats": repeats, "seed": 7})
        self.pipelines = {r: self.pipeline(r) for r in rows}

    def pipeline(self, row):
        def fn(scene):
            p = scene.place
            self.events.append(("call", row, p))
            self.seen_at.append(dict(self.at["at"]))
            first = row not in self.warmed
            self.warmed.add(row)
            c = None if first else self.count.setdefault((row, p), [-1])
            if c is not None:
                c[0] += 1
            sw = timing.Stopwatch()
            with sw.stage("decode"):
                self.t += 1024.0 if first else 1.0
            with sw.stage("screen"):
                self.t += 0.0 if row == "2" else 2.0
            with sw.stage("detector"):
                self.t += float(p)
            with sw.stage("merge"):
                self.t += 0.0 if first else self.EXTRA[c[0]]
            self.events.append(("done", row, p))
            return ("output", row, p), sw.result()
        return fn

    def before_run(self, row, scene):
        self.events.append(("before", row, scene.place))

    def wait(self):
        self.events.append(("wait",))
        self.n_wait += 1
        if self.n_wait == self.timeout_at:
            raise TimeoutError("1-minute load average still 2.50 >= 2.0")
        return 1.0 + self.n_wait / 8

    def conditions(self):
        self.events.append(("conditions",))
        self.n_cond += 1
        mains, lpm = self.n_cond != self.lost_at, self.n_cond == self.lpm_at
        return {"on_mains": mains, "power_source": "AC Power" if mains else "Battery Power", "low_power_mode": lpm,
                "load_1min": 1.0, "conditions_met": mains and not lpm}

    def threads(self):
        self.events.append(("threads",))
        self.n_threads += 1
        return self.threads_bad if self.n_threads == self.threads_bad_at else (10, 14)

    def add(self):
        """The ``extra`` of run_timing: recorded, and 4,096 fake seconds that no run may hold."""
        self.events.append(("extra",))
        self.t += 4096.0
        return dict(self.extra)

    def check(self, row, scene, output):
        self.events.append(("check", row, scene.place))
        assert output == ("output", row, scene.place)
        return {"exact": {"L": True, "keep": (row, scene.place) != self.differs},
                "logged": {"dets_equal": True, "dets_timed": 3}}

    def run(self):
        more = {} if self.extra is None else {"extra": self.add}  # no extra: run_timing's default None
        return xsession.run_timing(self.pipelines, self.scenes, self.order, out=self.out, before_run=self.before_run,
                                   wait=self.wait, conditions=self.conditions, threads=self.threads, check=self.check,
                                   at=self.at, **more)

    def lines(self):
        return [json.loads(x) for x in self.path.read_text(encoding="ascii").splitlines()]

    def expected_events(self, rounds=5, runs=None):
        """The calls in their order, by plain loops: warm-ups, then per round the wait, the conditions and the runs."""
        exp = []
        for row in self.rows:
            exp += [("before", row, 1), ("call", row, 1), ("done", row, 1)]
        n = 0
        for k in range(rounds):
            exp += [("wait",), ("conditions",)]
            for kk, row, p in self.order:
                if kk == k and (runs is None or n < runs):
                    exp += [("before", row, p), ("call", row, p), ("done", row, p), ("threads",)]
                    exp += [("extra",)] if self.extra is not None else []
                    exp += [("check", row, p)] if k == 0 else []
                    n += 1
        return exp


def test_run_timing_follows_the_order_and_writes_a_file_that_read_session_accepts(monkeypatch, tmp_path):
    b = Bench(monkeypatch, tmp_path)
    assert b.run() == {"void": None, "runs": 30}
    assert b.events == b.expected_events()  # warm-ups once per pipeline on place 1; wait before every round
    lines = b.lines()
    assert xsession.read_session(lines, "timing_session") is None
    assert lines[1:3] == [{"kind": "warmup", "row": "2", "place": 1}, {"kind": "warmup", "row": "9", "place": 1}]
    assert lines[3] == {"kind": "round", "round": 0, "load_1min": 1.125, "power": "AC Power"}
    k, row, p = b.order[0]
    screen = 0.0 if row == "2" else 2.0
    assert lines[4] == {"kind": "run", "round": 0, "row": row, "place": p, "decode": 1.0, "screen": screen,
                        "detector": float(p), "merge": 0.0, "total": 1.0 + screen + p, "threads": [10, 14]}
    assert lines[5] == {"kind": "check", "row": row, "place": p, "exact": {"L": True, "keep": True},
                        "logged": {"dets_equal": True, "dets_timed": 3}}
    assert lines[-1] == {"kind": "end", "runs": 30}
    assert [x["load_1min"] for x in lines if x["kind"] == "round"] == [1.125, 1.25, 1.375, 1.5, 1.625]
    # the warm-ups took 1,024 s each and are in no run: T = place + 3 (row 2) and place + 5 (row 9)
    assert xsession.summarise(lines)["T"] == {"2": {1: 4.0, 2: 5.0, 3: 6.0}, "9": {1: 6.0, 2: 7.0, 3: 8.0}}


def test_run_timing_names_the_run_under_way_and_removes_it(monkeypatch, tmp_path):
    b = Bench(monkeypatch, tmp_path)
    b.run()
    assert b.at == {"environment": {"pins": "kept"}}
    assert b.seen_at[:2] == [{"round": "warmup", "row": "2", "place": 1}, {"round": "warmup", "row": "9", "place": 1}]
    assert b.seen_at[2:] == [{"round": k, "row": r, "place": p} for k, r, p in b.order]


def test_the_items_of_extra_go_on_every_run_line_and_extra_runs_outside_the_timed_call(monkeypatch, tmp_path):
    """DEC21 item 4, NNPACK "logged per run" (review finding C3): extra() once after each timed run, right after the
    thread check and before the check of round 0; its items on every run line and on no warm-up line; the 4,096 fake s
    of each extra() are in no run's time."""
    b = Bench(monkeypatch, tmp_path, repeats=1, extra={"nnpack": False})
    assert b.run() == {"void": None, "runs": 6}
    assert b.events == b.expected_events(1)  # (..., "done"), ("threads",), ("extra",), ("check", ...) per run
    assert b.events[:6] == [("before", "2", 1), ("call", "2", 1), ("done", "2", 1), ("before", "9", 1),
                            ("call", "9", 1), ("done", "9", 1)]  # no extra after a warm-up
    lines = b.lines()
    runs = [x for x in lines if x["kind"] == "run"]
    assert [x["nnpack"] for x in runs] == [False] * 6
    assert [x["kind"] for x in lines if "nnpack" in x] == ["run"] * 6
    assert [x["total"] for x in runs] == [1.0 + (0.0 if r == "2" else 2.0) + p for _, r, p in b.order]
    assert xsession.read_session(lines, "timing_cpu") is None


def test_an_item_of_extra_never_replaces_a_field_of_the_run_line(monkeypatch, tmp_path):
    b = Bench(monkeypatch, tmp_path, repeats=1, extra={"nnpack": False, "kind": "end", "total": -1.0, "place": 0})
    b.run()
    runs = [x for x in b.lines() if x.get("nnpack") is False]
    assert len(runs) == 6 and [(x["kind"], x["place"]) for x in runs] == [("run", p) for _, _, p in b.order]
    assert [x["total"] for x in runs] == [1.0 + (0.0 if r == "2" else 2.0) + p for _, r, p in b.order]


@pytest.mark.parametrize("void, rounds_done, runs_done", [
    ({"timeout_at": 4}, 3, 18),  # a load wait over 30 minutes before round 3 (QD1)
    ({"lost_at": 3}, 2, 12),  # mains power lost before round 2
    ({"lpm_at": 3}, 2, 12),  # Low Power Mode on before round 2, still on mains (review finding RB-04)
    ({"threads_bad_at": 5}, 0, 4),  # torch at 8 threads after the 5th timed run (DEC31 item 3)
    ({"threads_bad_at": 5, "threads_bad": (10, 8)}, 0, 4)])  # OpenCV at 8 threads (review finding RB-03)
def test_a_void_writes_its_line_and_no_end_and_returns_the_reason(monkeypatch, tmp_path, void, rounds_done, runs_done):
    reason = {"timeout_at": "load_wait", "lost_at": "conditions", "lpm_at": "conditions",
              "threads_bad_at": "threads"}[next(iter(void))]
    b = Bench(monkeypatch, tmp_path, **void)
    assert b.run() == {"void": reason, "rounds_done": rounds_done, "runs_done": runs_done}
    lines = b.lines()
    assert lines[-1] == {"kind": "void", "reason": reason, "rounds_done": rounds_done, "runs_done": runs_done}
    assert not [x for x in lines if x["kind"] == "end"] and sum(x["kind"] == "run" for x in lines) == runs_done
    assert [(x["round"], x["row"], x["place"]) for x in lines if x["kind"] == "run"] == b.order[:runs_done]
    exp = b.expected_events(rounds_done + 1, runs_done + (reason == "threads"))
    if reason in ("load_wait", "threads"):
        exp = exp[:-1]  # the wait raised (no conditions read), or the thread count voided the run before its check
    assert b.events == exp
    with pytest.raises(ValueError):
        xsession.read_session(lines, "timing_session")


def test_an_exact_check_that_is_not_true_stops_the_loop(monkeypatch, tmp_path):
    b = Bench(monkeypatch, tmp_path)
    row, place = b.order[3][1:]
    b.differs = (row, place)
    with pytest.raises(xrun.RunStop) as e:
        b.run()
    assert e.value.record_fields == {"reason": "timed_output_differs", "row": row, "place": place, "check": ["keep"],
                                     "session_file": "timing_session_20261217T000000Z.jsonl"}
    assert "T1" not in str(e.value) and "T2" not in str(e.value) and "stop and ask the author" in str(e.value)
    assert b.events == b.expected_events(1, 4)  # nothing after the check of the 4th run
    assert b.lines()[-1]["kind"] == "check" and b.lines()[-1]["exact"] == {"L": True, "keep": False}
    assert b.at["at"] == {"round": 0, "row": row, "place": place}  # kept for the stop record (no finally)


@pytest.mark.parametrize("value", [None, 0, "true", 1])
def test_an_exact_value_that_is_not_true_is_a_difference(monkeypatch, tmp_path, value):
    b = Bench(monkeypatch, tmp_path)
    b.check = lambda row, scene, output: {"exact": {"L": True, "group": value}, "logged": {}}
    with pytest.raises(xrun.RunStop) as e:
        b.run()
    assert e.value.record_fields["check"] == ["group"] and e.value.record_fields["row"] == b.order[0][1]


def test_any_other_error_passes_through_with_the_place(monkeypatch, tmp_path):
    b = Bench(monkeypatch, tmp_path)
    row, place = b.order[7][1:]
    inner = b.pipelines[row]

    def broken(scene):
        if scene.place == place and len(b.seen_at) > 2:
            raise RuntimeError("NMS time limit")
        return inner(scene)

    b.pipelines[row] = broken
    with pytest.raises(RuntimeError, match="NMS time limit"):
        b.run()
    assert b.at["at"] == {"round": 0, "row": row, "place": place}
    assert [x["kind"] for x in b.lines()][-1] in ("check", "round") and "void" not in [x["kind"] for x in b.lines()]


# ------------------------------------------------------------------ read_session and summarise


def session_lines(rows, n, repeats=5):
    """A complete session file's lines by plain loops over the order; one round (a cpu file) logs nnpack false on
    every run line (DEC21 item 4)."""
    order = xsession.timing_order(rows, range(1, n + 1), repeats=repeats)
    lines = [{"kind": "start", "rows": list(rows), "scenes": [f"T{k}" for k in range(1, n + 1)], "repeats": repeats,
              "seed": 7, "device": "mps"}]
    lines += [{"kind": "warmup", "row": r, "place": 1} for r in rows]
    for k in range(repeats):
        lines.append({"kind": "round", "round": k, "load_1min": 1.0, "power": "AC Power"})
        for kk, r, p in order:
            if kk == k:
                lines.append({"kind": "run", "round": k, "row": r, "place": p, "decode": 1.0, "screen": 0.0,
                              "detector": 2.0, "merge": 0.5, "total": 3.5, "threads": [10, 14],
                              **({"nnpack": False} if repeats == 1 else {})})
                if k == 0:
                    lines.append({"kind": "check", "row": r, "place": p, "exact": {"L": True}, "logged": {}})
    lines.append({"kind": "end", "runs": len(order)})
    return lines


def runs_at(lines):
    return [i for i, x in enumerate(lines) if x["kind"] == "run"]


def test_read_session_accepts_a_complete_session_and_a_cpu_run():
    assert xsession.read_session(session_lines(("2", "9"), 3), "timing_session") is None
    assert xsession.read_session(session_lines(ROWS, 10), "timing_session") is None
    assert xsession.read_session(session_lines(("2", "6b", "9"), 10, repeats=1), "timing_cpu") is None
    no_check = session_lines(("1", "2"), 2)
    for x in no_check:
        if x["kind"] == "check":
            x["exact"] = {}  # rows 1 and 2 have no exact check
    assert xsession.read_session(no_check, "timing_session") is None


def _swap_runs(lines):
    i, j = [i for i in runs_at(lines) if lines[i]["round"] == 1][:2]
    lines[i], lines[j] = lines[j], lines[i]


def _set(i, **fields):
    def change(lines):
        lines[i if i >= 0 else len(lines) + i].update(fields)
    return change


def _del(i, name):
    def change(lines):
        del lines[i][name]
    return change


@pytest.mark.parametrize("change, line, field", [
    (lambda x: x.pop(), "last+1", "kind"),  # the end line missing
    (lambda x: x.append({"kind": "void", "reason": "load_wait", "rounds_done": 5, "runs_done": 30}), "last", "kind"),
    (_set(-1, kind="void", reason="load_wait"), "last", "kind"),
    (_set(-1, runs=29), "last", "runs"),
    (_swap_runs, None, "row|place"),  # a run out of order
    (lambda x: x[runs_at(x)[2] + 1]["exact"].update(L=False), None, "exact"),
    (lambda x: x[runs_at(x)[2] + 1]["exact"].update(L="true"), None, "exact"),
    (lambda x: x.pop(runs_at(x)[2] + 1), None, "kind"),  # a check line missing in round 0
    (lambda x: x.insert(1, dict(x[0])), 2, "kind"),  # a second start line
    (lambda x: x.pop(0), 1, "kind"),
    (_set(0, seed=8), 1, "seed"),
    (_set(0, repeats=4), 1, "repeats"),
    (_set(0, rows=["2", "4o"]), 1, "rows"),
    (_set(0, rows="29"), 1, "rows"),  # a text, not a list of rows
    (_set(0, scenes=[]), 1, "scenes"),
    (_set(2, place=2), 3, "place"),
    (_set(1, row="9"), 2, "row"),
    (_set(4, round=1), 5, "round"),
    (_del(4, "total"), 5, "total"),
    (_set(4, total="3.5"), 5, "total"),
    (_set(4, merge=True), 5, "merge")])
def test_read_session_refuses_a_broken_file_by_line_and_field_never_by_value(change, line, field):
    lines = session_lines(("2", "9"), 3)
    change(lines)
    n = {"last+1": len(lines) + 1, "last": len(lines)}.get(line, line)
    with pytest.raises(ValueError) as e:
        xsession.read_session(lines, "timing_session")
    text = str(e.value)
    assert re.fullmatch(rf"line {n if n is not None else '[0-9]+'}: field ({field})(: .*)?", text), text
    assert not any(v in text for v in ("T1", "T2", "T3", "3.5", "load_wait", "4o", '"9"', "'9'"))


def test_read_session_knows_the_two_kinds():
    with pytest.raises(ValueError, match="^line 1: field repeats"):
        xsession.read_session(session_lines(("2", "6b", "9"), 3, repeats=1), "timing_session")
    with pytest.raises(ValueError, match="^line 1: field repeats"):
        xsession.read_session(session_lines(("2", "9"), 3), "timing_cpu")
    with pytest.raises(ValueError, match="timing_session or timing_cpu"):
        xsession.read_session(session_lines(("2", "9"), 3), "session")


@pytest.mark.parametrize("kind, value", [("timing_cpu", "missing"), ("timing_cpu", True), ("timing_cpu", 0),
                                         ("timing_cpu", None), ("timing_cpu", "false"), ("timing_session", False)])
def test_read_session_wants_nnpack_false_on_every_cpu_run_line_and_none_on_a_session_run_line(kind, value):
    """DEC21 item 4, NNPACK "logged per run" (review finding C3): every run line of a cpu file holds nnpack False (the
    bool: 0 is refused); no run line of a session file holds nnpack."""
    lines = session_lines(("2", "6b", "9"), 3, repeats=1 if kind == "timing_cpu" else 5)
    i = runs_at(lines)[4]
    if value == "missing":
        del lines[i]["nnpack"]
    else:
        lines[i]["nnpack"] = value
    with pytest.raises(ValueError) as e:
        xsession.read_session(lines, kind)
    assert str(e.value) == f"line {i + 1}: field nnpack"


def test_summarise_takes_medians_keyed_by_place():
    lines = session_lines(("2",), 2)
    totals = {1: [100.0, 1.0, 4.0, 2.0, 3.0], 2: [10.0] * 5}  # by round
    for x in lines:
        if x["kind"] == "run":
            x["total"] = totals[x["place"]][x["round"]]
            x["decode"] = 2.0 * x["total"]
    got = xsession.summarise(lines)
    assert got["T"] == {"2": {1: 3.0, 2: 10.0}}  # the mean of place 1 would be 22.0
    assert got["runs"] == {"2": {1: {"median": 3.0, "q1": 2.0, "q3": 4.0, "iqr": 2.0, "n": 5},
                                 2: {"median": 10.0, "q1": 10.0, "q3": 10.0, "iqr": 0.0, "n": 5}}}
    assert got["stages"] == {"2": {"decode": {1: 6.0, 2: 20.0}, "screen": {1: 0.0, 2: 0.0},
                                   "detector": {1: 2.0, 2: 2.0}, "merge": {1: 0.5, 2: 0.5}}}
    assert got["scenes"] == ["T1", "T2"] and got["rows"] == ["2"]
    assert got["stages_label"] == "per-stage medians"
    assert all(type(k) is int for k in got["T"]["2"])


# ------------------------------------------------------------------ earlier session files (QD1, DEC31 item 4)


def test_earlier_sessions_goes_through_the_path_rail():
    with pytest.raises(xrun.ProjectPathRefused):
        xsession.earlier_sessions(xrun.REAL_PROJECT / "results" / "xview3", "timing_session_", exclude=None)


def test_earlier_sessions_lists_every_file_of_the_prefix_with_how_far_it_got(tmp_path, monkeypatch):
    """DEC31 item 4 ("with its checksum and how far it got"; review finding C5): rounds and runs count the round and run
    lines among the lines that parse as JSON objects."""
    folder = tmp_path / "open_abcdef012345"
    folder.mkdir()
    files = {
        "timing_session_a.jsonl": b"",
        "timing_session_b.jsonl": (b'{"kind":"start"}\n{"kind":"warmup"}\n{"kind":"round"}\n{"kind":"run"}\n'
                                   b'{"kind":"check"}\n{"kind":"run"}\n{"kind":"ru'),
        "timing_session_c.jsonl": (b'{"kind":"start"}\n{"kind":"round"}\n{"kind":"run"}\n{"kind":"round"}\n'
                                   b'{"kind":"void","reason":"load_wait"}\n'),
        "timing_session_d.jsonl": (b'{"kind":"start"}\n{"kind":"round"}\n{"kind":"run"}\n{"kind":"run"}\n'
                                   b'{"kind":"round"}\n{"kind":"run"}\n{"kind":"run"}\n{"kind":"run"}\n'
                                   b'{"kind":"end","runs":5}\n'),
        "timing_session_e.jsonl": b'{"kind":"start"}\n{"kind":"round"}\n["round"]\n"run"\n{"kind":"run"\n5\n',
        "timing_session_now.jsonl": b'{"kind":"start"}\n',
        "timing_cpu_f.jsonl": b'{"kind":"start"}\n',
        "timing_session_g.json": b"{}",
        "notes.txt": b"x"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    reads, real = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (reads.append(self.name), real(self))[1])
    got = xsession.earlier_sessions(folder, "timing_session_", exclude="timing_session_now.jsonl")

    def entry(name, last, rounds, runs, reason=None):
        return {"sha256": hashlib.sha256(files[name]).hexdigest(), "bytes": len(files[name]), "last_line": last,
                "reason": reason, "rounds": rounds, "runs": runs}

    assert got == {"timing_session_a.jsonl": entry("timing_session_a.jsonl", None, 0, 0),  # empty
                   "timing_session_b.jsonl": entry("timing_session_b.jsonl", "unreadable", 1, 2),  # partial
                   "timing_session_c.jsonl": entry("timing_session_c.jsonl", "void", 2, 1, "load_wait"),  # void
                   "timing_session_d.jsonl": entry("timing_session_d.jsonl", "end", 2, 5),  # complete
                   "timing_session_e.jsonl": entry("timing_session_e.jsonl", "unreadable", 1, 0)}  # no object: none
    assert sorted(reads) == sorted(got)  # each read once
    assert set(xsession.earlier_sessions(folder, "timing_session_", exclude=None)) == set(got) | {
        "timing_session_now.jsonl"}
    assert list(xsession.earlier_sessions(folder, "timing_cpu_", exclude=None)) == ["timing_cpu_f.jsonl"]


# ------------------------------------------------------------------ preflight (rule section 8.9)


SYSCTL = {"machdep.cpu.brand_string": "Apple M4 Pro", "hw.ncpu": "14", "hw.perflevel0.physicalcpu": "10",
          "hw.perflevel1.physicalcpu": "4", "hw.memsize": str(48 << 30)}


def readings(*, sysctl=None, build="26B131", powermode="2", pmset_ok=True, batt="AC Power", lpm="0", lock=False,
             processes=()):
    """The arguments of preflight from the real readers with stand-in runners."""
    keys = {**SYSCTL, **(sysctl or {})}

    def sys_run(argv):
        assert argv[:2] == [xp2run.SYSCTL, "-n"]
        return 0, keys[argv[2]] + "\n"

    def pm_run(argv):
        assert argv == [xp2run.PMSET, "-g"]
        return (0 if pmset_ok else 1), f"System-wide power settings:\n powermode            {powermode}\n"

    def sw_vers(args, **kw):
        return SimpleNamespace(returncode=0, stdout=f"ProductVersion:\t27.2.1\nBuildVersion:\t{build}\n")

    def power(cmd, **kw):
        if list(cmd) == [xnet.PMSET, "-g", "batt"]:
            return SimpleNamespace(returncode=0, stdout=f"Now drawing from '{batt}'\n")
        return SimpleNamespace(returncode=0, stdout=f"Currently in use:\n lowpowermode         {lpm}\n")

    return {"machine": xp2run.read_machine(run=sys_run), "macos": xrun.macos_build(run=sw_vers),
            "powermode": xp2run.read_powermode(run=pm_run),
            "conditions": xnet.run_conditions(run=power, loadavg=lambda: (1.0, 1.0, 1.0)), "lock_present": lock,
            "processes": list(processes)}


def test_preflight_passes_on_the_machine_of_section_8_9():
    r = readings()
    assert r["machine"]["matches_s8_9"] and r["macos"]["matches_s8_9"] and r["conditions"]["conditions_met"]
    assert xsession.preflight(**r) == []


@pytest.mark.parametrize("change, words", [
    ({"sysctl": {"machdep.cpu.brand_string": "Apple M4 Max"}}, ("rule section 8.9", "Apple M4 Max")),
    ({"sysctl": {"hw.ncpu": "12"}}, ("rule section 8.9", "12 CPU cores")),
    ({"sysctl": {"hw.ncpu": "13", "hw.perflevel0.physicalcpu": "9"}}, ("rule section 8.9", "9 performance")),
    ({"sysctl": {"hw.memsize": str(36 << 30)}}, ("rule section 8.9", "36.0 GiB")),
    ({"sysctl": {"hw.memsize": "lots"}}, ("rule section 8.9", "None GiB")),
    ({"build": "26C5"}, ("26C5", "QD7", "ask the author")),
    ({"powermode": "1"}, ("powermode is 1", "DEC21 item 6", "ask the author")),
    ({"pmset_ok": False}, ("powermode is None", "ask the author")),
    ({"batt": "Battery Power"}, ("mains power", "Battery Power")),
    ({"lpm": "1"}, ("Low Power Mode",)),
    ({"lock": True}, ("MPS lock folder",)),
    ({"processes": ["x_phase2.py"]}, ("1 other process", "x_phase2.py")),
    ({"processes": ["pytest", "x_calib.py"]}, ("2 other process", "pytest, x_calib.py"))])
def test_preflight_refuses_each_condition_once(change, words):
    got = xsession.preflight(**readings(**change))
    assert len(got) == 1 and all(w in got[0] for w in words), got


def test_preflight_lists_every_failed_condition():
    got = xsession.preflight(**readings(build="26C5", powermode="0", batt="Battery Power", lock=True))
    assert len(got) == 4


# ------------------------------------------------------------------ the process list


PS = """    1     0 /sbin/launchd
  500     1 /bin/zsh -c caffeinate -i -s /venv/bin/python -I scripts/x_table1.py decide
  501   500 /usr/bin/caffeinate -i -s /venv/bin/python -I scripts/x_table1.py decide
  502   501 /venv/bin/python -I scripts/x_table1.py decide
  503   502 /bin/ps -A -o pid=,ppid=,args=
  600     1 /venv/bin/python -I /opt/project/scripts/x_phase2.py check --rasters
  601     1 /venv/bin/python -m pytest -q tests/test_xgates.py
  602     1 /venv/bin/pytest -x
  603     1 /Applications/Claude.app/Contents/MacOS/Claude --type=renderer
  604     1 /usr/libexec/mds_stores
  605   600 /venv/bin/python -c import x_phase2_helpers
"""


def test_parse_ps_counts_other_project_scripts_and_pytest_by_base_name():
    assert xsession.parse_ps(True, PS, me=502) == ["x_phase2.py", "pytest", "pytest"]
    # a process that is not in the list has no known ancestors: its caffeinate parent and the shell above it count
    assert xsession.parse_ps(True, PS, me=999) == ["x_table1.py", "x_table1.py", "x_table1.py", "x_phase2.py",
                                                    "pytest", "pytest"]
    assert xsession.parse_ps(True, "    1     0 /sbin/launchd\n  502     1 python scripts/x_calib.py\n", me=502) == []


#: the layout of this Mac (seen on 20 Dec 2026): the command keeps the pid of the prefix, its caffeinate is a child
PS_MAC = """  500     1 /bin/zsh -c caffeinate -i -s /venv/bin/python -I scripts/x_timing.py session
  502   500 /venv/bin/python -I scripts/x_timing.py session
  501   502 caffeinate -i -s /venv/bin/python -I scripts/x_timing.py session
  503   502 /bin/ps -A -o pid=,ppid=,args=
"""


@pytest.mark.parametrize("more, want", [
    ("", []), ("  504   502 /usr/bin/caffeinate -i -s /venv/bin/python -I scripts/x_timing.py session\n", []),
    ("  600     1 /venv/bin/python -I scripts/x_phase2.py verify\n"
     "  601   600 caffeinate -i -s /venv/bin/python -I scripts/x_phase2.py verify\n", ["x_phase2.py"] * 2),
    ("  504   500 caffeinate -i -s /venv/bin/python -I scripts/x_calib.py e1\n", ["x_calib.py"]),
    ("  504   502 /venv/bin/python -I scripts/x_calib.py caffeinate\n", ["x_calib.py"]),
    ("  504   503 caffeinate -i -s /venv/bin/python -I scripts/x_calib.py e1\n", ["x_calib.py"]),
    ("  504   502\n", [])],
    ids=["own", "own by path", "of another", "below the shell", "only an argument", "two below", "no arguments"])
def test_parse_ps_leaves_out_its_own_caffeinate_alone(more, want):
    assert xsession.parse_ps(True, PS_MAC + more, me=502) == want


def test_parse_ps_fails_closed():
    for ok, text in ((False, ""), (False, PS), (True, "  12 x python scripts/x_calib.py\n"), (True, "  12\n")):
        with pytest.raises(xrun.RunRefused, match=re.escape("the process list cannot be read (ps): nothing is timed")):
            xsession.parse_ps(ok, text, me=502)


# ------------------------------------------------------------------ the 10-minute load trace (DEC21 item 5)


def trace(values, tops=None, *, top_takes=0.0):
    clock, logs, it, seen = Clock(50.0), [], iter(values), {"load": [], "top": []}

    def loadavg():
        seen["load"].append(clock.t)
        return next(it), 0.0, 0.0

    def top():
        seen["top"].append(clock.t)
        clock.t += top_takes
        return tops(len(seen["top"])) if tops else [("Claude", 12.5), ("WindowServer", 3.0)]

    out = xsession.load_trace(loadavg=loadavg, clock=clock, sleep=clock.sleep, top=top, log=logs.append)
    return out, seen, logs


def test_the_trace_reads_121_values_every_5_s_and_top_every_minute():
    values = [1.0] * 60 + [1.49] + [2.5] * 60
    out, seen, logs = trace(values, top_takes=2.0)
    assert seen["load"] == [50.0 + 5 * i for i in range(121)] and seen["top"] == [50.0 + 60 * m for m in range(11)]
    assert {k: out[k] for k in ("median", "min", "max", "n", "flagged")} == {
        "median": 1.49, "min": 1.0, "max": 2.5, "n": 121, "flagged": []}
    assert out["top"] == [[["Claude", 12.5], ["WindowServer", 3.0]]] * 11
    assert len(logs) == 10 and all("load" in x for x in logs)


def test_a_trace_median_of_1_5_is_a_refusal():
    with pytest.raises(xrun.RunRefused, match="postpone and ask the author"):
        trace([1.0] * 60 + [1.5] + [2.5] * 60)
    with pytest.raises(xrun.RunRefused, match="flagged: mds_stores"):
        trace([3.0] * 121, lambda m: [("mds_stores", 40.0)])


def test_the_trace_flags_and_withholds_top_names():
    def tops(m):
        if m == 2:
            return "unreadable"
        return [("mds_stores", 30.0), ("mediaanalysisd", 80.0), ("Claude", 5.0), ("mdworker_shared", 2.0),
                ("md", 1.0), ("www.example.com/x", 1.0), ("/usr/libexec/trustd", 0.5)]

    out, _, _ = trace([1.0] * 121, tops)
    assert out["flagged"] == ["mds_stores", "mdworker_shared", "mediaanalysisd"]
    assert out["top"][1] == "unreadable" and len(out["top"]) == 11
    assert out["top"][0] == [["mds_stores", 30.0], ["mediaanalysisd", 80.0], ["Claude", 5.0], ["mdworker_shared", 2.0],
                             ["md", 1.0], [xrun.WITHHELD, 1.0], [xrun.WITHHELD, 0.5]]
    assert xrun.check_record(xrun.make_record("timing_session", trace=out))


def test_the_constants_of_the_harness():
    assert (xsession.TRACE_S, xsession.TRACE_EVERY_S, xsession.TOP_EVERY_S, xsession.TRACE_MEDIAN_BELOW) == (
        600, 5, 60, 1.5)
    assert xsession.FLAGGED == ("mediaanalysisd", "mds", "mdworker") and xsession.THREADS_AS_S8_9 == (10, 14)
    assert (xsession.LOAD_WAIT_S, xsession.LOAD_POLL_S) == (1800, 15)
    assert xsession.LINE_KINDS == ("start", "warmup", "round", "run", "check", "void", "end")
    assert Fraction(xsession.TRACE_S, xsession.TRACE_EVERY_S) + 1 == 121
    assert rule_v3.TIMING_REPEATS == 5 and rule_v3.TIMING_ORDER_SEED == 7 and rule_v3.TIMING_MAX_LOADAVG == 2.0
