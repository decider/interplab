"""interplab/common/progress.py and watch.py: atomic, throttled progress writes, the finished flag, ETA math, the watch
exit codes and a SIGUSR1 stack dump from a real child process."""
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from interplab.common import progress as P, watch as W

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def load(path):
    return json.loads(Path(path).read_text())


def test_throttled_writes_first_and_last_always(tmp_path):
    path, clock = tmp_path / "p.json", Clock()
    p = P.Progress(path, total=5, every_s=60, label="t", stack_dump=False, _clock=clock)
    assert load(path)["done"] == 0                     # written at start
    clock.t += 1
    p.step(note="a")
    assert load(path)["done"] == 1                     # the first update always writes
    clock.t += 1
    p.step(note="b")
    assert load(path)["done"] == 1                     # throttled: 1 s after the last write
    clock.t += 60
    p.step()
    assert load(path)["done"] == 3                     # 60 s later it writes again
    clock.t += 1
    p.set(5, note="end")
    d = load(path)
    assert (d["done"], d["note"], d["finished"]) == (5, "end", False)   # done == total always writes
    assert set(os.listdir(tmp_path)) == {"p.json"}     # no temp file left behind
    for k in ("label", "pid", "done", "total", "rate_per_min", "eta_min", "note", "started", "updated", "finished"):
        assert k in d


def test_atomic_write_keeps_old_file_and_never_raises(tmp_path, monkeypatch):
    path, clock = tmp_path / "p.json", Clock()
    p = P.Progress(path, total=10, every_s=0, stack_dump=False, _clock=clock)
    p.step()
    before = path.read_text()

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(P.os, "replace", boom)
    clock.t += 5
    p.step(note="lost")                                # must not raise
    assert path.read_text() == before                  # the reader still sees the last whole file
    assert set(os.listdir(tmp_path)) == {"p.json"}     # the temp file was removed
    monkeypatch.undo()
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    q = P.Progress(blocker / "sub" / "p.json", stack_dump=False)   # parent is a file: every write fails quietly
    q.step(note=object())
    q.close()


def test_finished_flag_and_error(tmp_path):
    path = tmp_path / "p.json"
    with P.Progress(path, total=3, every_s=3600, stack_dump=False) as p:
        p.step()
        p.step()
        assert load(path)["finished"] is False
    d = load(path)
    assert d["finished"] is True and d["done"] == 2 and d["error"] is None
    path2 = tmp_path / "q.json"
    with pytest.raises(ValueError):
        with P.Progress(path2, stack_dump=False) as p:
            p.step()
            raise ValueError("bad shard")
    d = load(path2)
    assert d["finished"] is False and d["error"] == "ValueError: bad shard"


def test_eta_math(tmp_path):
    clock = Clock(0.0)
    p = P.Progress(tmp_path / "p.json", total=100, every_s=0, stack_dump=False, _clock=clock)
    assert p.eta_min() is None                         # no time has passed, no rate yet
    clock.t = 120.0
    p.set(10)
    d = load(tmp_path / "p.json")
    assert d["rate_per_min"] == pytest.approx(5.0) and d["eta_min"] == pytest.approx(18.0)
    r = P.Progress(tmp_path / "r.json", total=100, done=40, every_s=0, stack_dump=False, _clock=clock)
    clock.t = 180.0                                    # resumed at 40: rate counts only the 20 new items in 1 min
    r.set(60)
    assert r.rate_per_min() == pytest.approx(20.0) and r.eta_min() == pytest.approx(2.0)
    u = P.Progress(tmp_path / "u.json", every_s=0, stack_dump=False, _clock=clock)
    clock.t = 240.0
    u.step(3)
    assert u.eta_min() is None and u.rate_per_min() == pytest.approx(3.0)   # no total, no ETA


# ------------------------------------------------------------------------------------------------- watch

def write_state(path, **kw):
    now = time.time()
    d = dict(label="job", pid=os.getpid(), done=1, total=10, rate_per_min=1.0, eta_min=9.0, note=None,
             started=now - 60, updated=now, changed=now, finished=False, stack_dump=None)
    d.update(kw)
    Path(path).write_text(json.dumps(d))


@pytest.fixture
def sleeper():
    """A live pid that ignores SIGUSR1, so a stall signal never reaches pytest itself."""
    code = "import signal, sys, time; signal.signal(signal.SIGUSR1, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    child.stdout.readline()                            # the handler is set
    yield child.pid
    child.kill()
    child.wait()


def run_watch(*args):
    return W.main([str(a) for a in args] + ["--poll-s", "0.05"])


def test_watch_exit_0_finished(tmp_path, capsys):
    path = tmp_path / "p.json"
    with P.Progress(path, total=2, stack_dump=False) as p:
        p.step(2)
    assert run_watch(path, "--pid", os.getpid(), "--max-wait-s", "2") == 0
    assert capsys.readouterr().out.startswith("finished: ")
    r = subprocess.run([sys.executable, "-m", "interplab.common.watch", str(path), "--max-wait-min", "0.05"], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.startswith("finished: ") and "2/2 (100%)" in r.stdout


def test_watch_exit_3_running(tmp_path, capsys):
    path = tmp_path / "p.json"
    p = P.Progress(path, total=10, every_s=0, label="reader", stack_dump=False)
    p.step(note="part 1")
    t0 = time.time()
    assert run_watch(path, "--pid", os.getpid(), "--stall-s", "60", "--max-wait-s", "0.5") == 3
    assert time.time() - t0 < 5
    out = capsys.readouterr().out
    assert out.startswith("running: reader 1/10 (10%)") and "note: part 1" in out and "ETA" in out


def test_watch_exit_4_stalled_without_pid(tmp_path, capsys):
    path = tmp_path / "p.json"
    write_state(path, changed=time.time() - 30, note="part 7")
    assert run_watch(path, "--stall-s", "10", "--max-wait-s", "5") == 4
    assert "STALLED" in capsys.readouterr().out


def test_watch_exit_4_when_nothing_moves_during_the_wait(tmp_path, sleeper, capsys):
    path = tmp_path / "p.json"
    write_state(path, pid=sleeper)                     # fresh now, then nothing changes
    t0 = time.time()
    assert run_watch(path, "--pid", sleeper, "--stall-s", "0.4", "--max-wait-s", "5") == 4
    assert time.time() - t0 < 4
    out = capsys.readouterr().out
    assert "STALLED" in out and "sent SIGUSR1" in out


def test_watch_counts_a_change_seen_during_the_wait(tmp_path, sleeper):
    path = tmp_path / "p.json"
    write_state(path, changed=time.time() - 0.3)
    clock_calls = []

    def sleep(s):                                      # the job moves on while the watcher sleeps
        clock_calls.append(s)
        write_state(path, done=1 + len(clock_calls), changed=time.time() - 0.3)
        time.sleep(s)
    code = W.watch(str(path), pid=sleeper, stall_s=0.5, max_wait_s=1.0, poll_s=0.1, out=lambda m: None,
                   sleep=sleep)
    assert code == 3


def test_watch_exit_5_dead_pid_reaped_or_zombie(tmp_path, capsys):
    path = tmp_path / "p.json"
    code = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(ROOT)!r})
        from interplab.common.progress import Progress
        p = Progress({str(path)!r}, total=10, stack_dump=False)
        p.step(note="then crash")
        os._exit(1)
    """)
    child = subprocess.Popen([sys.executable, "-c", code])
    deadline = time.time() + 30
    while time.time() < deadline and W.pid_alive(child.pid):   # exited but not reaped: a zombie counts as dead
        time.sleep(0.05)
    assert (W.read(path) or {}).get("note") == "then crash"
    assert run_watch(path, "--pid", child.pid, "--max-wait-s", "2") == 5
    child.wait()
    assert run_watch(path, "--pid", child.pid, "--max-wait-s", "2") == 5
    assert "died" in capsys.readouterr().out


def test_watch_exit_6_no_file(tmp_path, capsys):
    assert run_watch(tmp_path / "none.json", "--max-wait-s", "0.2") == 6
    assert "no progress file" in capsys.readouterr().out


def test_stack_dump_on_stall_from_real_child(tmp_path, capsys):
    path, dump = tmp_path / "p.json", tmp_path / "p.stacks.txt"
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from interplab.common.progress import Progress

        def stuck_in_this_function():
            time.sleep(60)

        p = Progress({str(path)!r}, total=10, label="child")
        p.step(note="before the hang")
        stuck_in_this_function()
    """)
    child = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.time() + 30
        while time.time() < deadline and (W.read(path) or {}).get("note") != "before the hang":
            time.sleep(0.05)
        d = W.read(path)
        assert d["stack_dump"] == str(dump) and d["pid"] == child.pid
        assert run_watch(path, "--pid", child.pid, "--stall-s", "0.3", "--max-wait-s", "10") == 4
        out = capsys.readouterr().out
        assert f"stack dump: {dump}" in out
        text = dump.read_text()
        assert "stuck_in_this_function" in text        # the dump shows where the job is
        assert child.poll() is None                    # the signal did not kill the job
    finally:
        child.kill()
        child.wait()
