"""A lock file that marks a checkout as in use by a live paid run.

A paid GPU run executes from the checkout it was started in. A test run in that same checkout rewrites tracked files
and can break the run. `interplab.exp run` writes `.live_run.lock` (pid, study, start time) at the checkout
root while it runs. `tests/conftest.py` calls `refuse_if_live()` and stops at once if that pid is still alive.

A lock whose pid is dead is stale: it is ignored and removed. To run tests anyway, use a separate checkout
(`git worktree add`); `INTERPLAB_ALLOW_TESTS_IN_LIVE_CHECKOUT=1` overrides, for the rare case you know the run is idle.
"""
import contextlib
import json
import os
import time
from pathlib import Path

LOCK_NAME = ".live_run.lock"
OVERRIDE_ENV = "INTERPLAB_ALLOW_TESTS_IN_LIVE_CHECKOUT"
REPO_ROOT = Path(__file__).resolve().parents[2]


def lock_path(root=None):
    return Path(root or REPO_ROOT) / LOCK_NAME


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read(root=None):
    """The lock document, or None when there is no readable lock."""
    try:
        doc = json.loads(lock_path(root).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def live_holder(root=None):
    """The lock document if its process is alive and is not this process, else None (a stale lock is removed)."""
    doc = read(root)
    if doc is None:
        return None
    if doc.get("pid") == os.getpid():
        return None
    if pid_alive(doc.get("pid")):
        return doc
    with contextlib.suppress(OSError):
        lock_path(root).unlink()
    return None


def message(doc, root=None):
    return (f"refusing to run tests: this checkout ({Path(root or REPO_ROOT)}) is in use by a live run "
            f"(study {doc.get('study')!r}, pid {doc.get('pid')}, started {doc.get('started')}). Tests rewrite tracked "
            f"files and could break it. Run them from a separate checkout (git worktree add ../tests-wt origin/main), "
            f"or set {OVERRIDE_ENV}=1 if you are sure the run is idle.")


def refuse_if_live(root=None, environ=None):
    """Return an error text when a live run holds this checkout, else None."""
    if (environ if environ is not None else os.environ).get(OVERRIDE_ENV) == "1":
        return None
    doc = live_holder(root)
    return message(doc, root) if doc else None


@contextlib.contextmanager
def hold(study, root=None):
    """Write the lock for this process while the block runs; remove it afterwards (only if still ours).
    Refuses to start when another live process already holds it."""
    other = live_holder(root)
    if other:
        raise RuntimeError(f"checkout already in use by study {other.get('study')!r} (pid {other.get('pid')})")
    path = lock_path(root)
    doc = dict(pid=os.getpid(), study=study, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, path)
    try:
        yield doc
    finally:
        cur = read(root)
        if cur and cur.get("pid") == os.getpid():
            with contextlib.suppress(OSError):
                path.unlink()
