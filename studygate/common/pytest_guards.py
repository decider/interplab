"""Guards for test runs. ``tests/conftest.py`` calls them; they only read and decide, they never delete anything.

- ``torch_problem``: tests that need torch skip without it, so a torch-less run checks far less than it seems. Once a
  torch-less venv skipped about 400 tests and its green run was taken as a merge gate. A whole-suite run without torch
  refuses to start, and any run with ``TORCH_SKIP_LIMIT`` or more torch skips fails at the end, unless
  ``STUDYGATE_ALLOW_NO_TORCH=1`` (CI sets it: CI has no torch, and the local full suite is the merge gate).
- ``basetemp_problem``: pytest DELETES the ``--basetemp`` folder when a run starts. Only a new folder, an empty one or one
  an earlier run here made (it holds ``MARKER``) is allowed; never a checkout, a folder inside or around one, the home
  folder or a filesystem root (a cleanup aimed at a test temp folder once removed a whole worktree).
- ``disk_note``: a warning line when the temp folder's disk is low (one full run once left 6.2 GB behind; pyproject's
  ``tmp_path_retention_policy = "failed"`` now deletes each passing test's folder).
"""
import importlib.util
import os
import shutil
import tempfile

MARKER = ".studygate-pytest-basetemp"
TORCH_SKIP_LIMIT = 20
LOW_DISK_GB = 3.0
ALLOW_NO_TORCH = "STUDYGATE_ALLOW_NO_TORCH"
INSTALL_TORCH = ("uv pip install torch==2.8.0 transformers==5.22.1 accelerate==1.10.1 --torch-backend cpu")


def torch_missing():
    return importlib.util.find_spec("torch") is None


def skip_reason(report):
    """The reason text of a skipped test or module report (a (path, line, reason) tuple, or a list after xdist)."""
    lr = getattr(report, "longrepr", None)
    if isinstance(lr, (tuple, list)) and len(lr) == 3:
        return str(lr[2])
    return str(lr or "")


def torch_skips(reports):
    """How many skipped reports name torch (``importorskip("torch")`` and the skipif reasons that mention it)."""
    return sum("torch" in skip_reason(r) for r in reports)


def allowed(env=None):
    return (os.environ if env is None else env).get(ALLOW_NO_TORCH) == "1"


def torch_problem(n_skips, missing, env=None, limit=TORCH_SKIP_LIMIT):
    """Why a finished run must fail for missing torch, or None."""
    if not missing or n_skips < limit or allowed(env):
        return None
    return (f"{n_skips} tests or modules skipped because torch is not installed for this Python, so this run is not a "
            f"merge gate. Install pinned CPU torch ({INSTALL_TORCH}) or use a venv that has it; {ALLOW_NO_TORCH}=1 accepts "
            "a torch-less run.")


def start_problem(whole_suite, missing, env=None):
    """Why a run must not start for missing torch, or None: only a whole-suite run refuses at once."""
    if not (whole_suite and missing) or allowed(env):
        return None
    return (f"torch is not installed for this Python, so about 400 tests would skip and the run would prove little. "
            f"Install pinned CPU torch ({INSTALL_TORCH}) or use a venv that has it; {ALLOW_NO_TORCH}=1 runs anyway.")


def _inside(path, folder):
    """``path`` is ``folder`` or lies inside it (both real, absolute)."""
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def basetemp_problem(basetemp, rootdir, home=None):
    """Why pytest must not be given ``basetemp`` (it deletes that folder when the run starts), or None."""
    if not basetemp:
        return None
    p = os.path.realpath(os.path.abspath(str(basetemp)))
    root = os.path.realpath(str(rootdir))
    home = os.path.realpath(home or os.path.expanduser("~"))
    if p == os.path.dirname(p):
        why = "is a filesystem root"
    elif _inside(home, p):
        why = "is the home folder or holds it"
    elif _inside(root, p):
        why = "is this checkout or holds it"
    elif _inside(p, root):
        why = "is inside this checkout"
    elif os.path.lexists(p) and not os.path.isdir(p):
        why = "is a file"
    elif os.path.lexists(os.path.join(p, ".git")):
        why = "holds .git (a checkout or worktree)"
    elif os.path.isdir(p) and os.listdir(p) and not os.path.exists(os.path.join(p, MARKER)):
        why = f"already holds files that no earlier test run here made (no {MARKER} in it)"
    else:
        return None
    return (f"--basetemp {basetemp} {why}. pytest deletes that folder when the run starts. Give a new folder, for "
            "example one under $TMPDIR.")


def mark_basetemp(path):
    """Write ``MARKER`` into a basetemp pytest has just made, so a later run may reuse (and delete) it. Never raises."""
    try:
        with open(os.path.join(str(path), MARKER), "w") as fh:
            fh.write("made by tests/conftest.py for pytest's --basetemp; pytest deletes this folder on the next run\n")
    except OSError:
        pass


def disk_note(basetemp=None, min_gb=LOW_DISK_GB, usage=shutil.disk_usage):
    """A warning line when the disk that holds the test temp folders has less than ``min_gb`` free, else None."""
    where = os.path.dirname(os.path.realpath(os.path.abspath(str(basetemp)))) if basetemp else tempfile.gettempdir()
    try:
        free_gb = usage(where).free / 1e9
    except OSError:
        return None
    if free_gb >= min_gb:
        return None
    return (f"WARNING: only {free_gb:.1f} GB free under {where}; tests write temp files there. Free space first "
            "(old pytest folders, caches, stale worktrees).")
