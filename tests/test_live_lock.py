"""The live-run lock: a test run refuses to start in a checkout that a live paid run uses."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from interplab.common import live_lock


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _write(root, pid, study="s1"):
    (root / live_lock.LOCK_NAME).write_text(json.dumps(dict(pid=pid, study=study, started="t")))


def test_no_lock_means_no_refusal(tmp_path):
    assert live_lock.refuse_if_live(tmp_path, environ={}) is None


def test_live_holder_refuses_with_a_clear_message(tmp_path):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _write(tmp_path, sleeper.pid, "study99")
        msg = live_lock.refuse_if_live(tmp_path, environ={})
        assert "study99" in msg and str(sleeper.pid) in msg and "separate checkout" in msg
        assert live_lock.refuse_if_live(tmp_path, environ={live_lock.OVERRIDE_ENV: "1"}) is None
    finally:
        sleeper.kill()
        sleeper.wait()


def test_dead_holder_is_stale_and_removed(tmp_path):
    _write(tmp_path, _dead_pid())
    assert live_lock.refuse_if_live(tmp_path, environ={}) is None
    assert not (tmp_path / live_lock.LOCK_NAME).exists()


def test_own_pid_and_garbage_do_not_refuse(tmp_path):
    _write(tmp_path, os.getpid())
    assert live_lock.refuse_if_live(tmp_path, environ={}) is None
    (tmp_path / live_lock.LOCK_NAME).write_text("not json")
    assert live_lock.refuse_if_live(tmp_path, environ={}) is None


def test_hold_writes_then_removes_and_blocks_a_second_holder(tmp_path):
    with live_lock.hold("study-a", root=tmp_path) as doc:
        assert live_lock.read(tmp_path)["study"] == "study-a" and doc["pid"] == os.getpid()
    assert not (tmp_path / live_lock.LOCK_NAME).exists()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _write(tmp_path, sleeper.pid)
        with pytest.raises(RuntimeError, match="already in use"):
            with live_lock.hold("study-b", root=tmp_path):
                pass
    finally:
        sleeper.kill()
        sleeper.wait()


def test_pytest_itself_refuses_in_a_locked_checkout(tmp_path):
    """End to end: a copy of conftest in a folder whose lock is held by a live process stops pytest before any test."""
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        root = live_lock.REPO_ROOT
        lock = root / live_lock.LOCK_NAME
        assert not lock.exists(), "a real live run holds this checkout"
        (tmp_path / "test_x.py").write_text("def test_x():\n    pass\n")
        (tmp_path / "conftest.py").write_text(textwrap.dedent(f"""
            import pytest
            from interplab.common import live_lock
            def pytest_sessionstart(session):
                problem = live_lock.refuse_if_live(root={str(tmp_path)!r}, environ={{}})
                if problem:
                    raise pytest.UsageError(problem)
        """))
        _write(tmp_path, sleeper.pid, "livestudy")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
                           capture_output=True, text=True, cwd=root)
        assert r.returncode != 0 and "livestudy" in (r.stdout + r.stderr) and "1 passed" not in r.stdout
    finally:
        sleeper.kill()
        sleeper.wait()
