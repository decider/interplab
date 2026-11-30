"""Test-run guards (studygate/common/pytest_guards.py, wired in tests/conftest.py). Every folder here lives under the test's
own tmp_path; the one test that gives pytest a --basetemp (which pytest deletes) gives it a fake checkout made here."""
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import conftest
from studygate.common import pytest_guards as PG

REPO = Path(__file__).resolve().parents[1]


class Rep:
    def __init__(self, longrepr):
        self.longrepr = longrepr


# ------------------------------------------------------------------------------------------------------- torch
def test_torch_skips_reads_tuple_list_and_text_reasons():
    reps = [Rep(("a.py", 1, "Skipped: could not import 'torch': No module named 'torch'")),
            Rep(["b.py", 2, "needs torch"]),                  # xdist sends the tuple as a list
            Rep("Skipped: needs torch (nm_label_cost_source)"),
            Rep(("c.py", 3, "Skipped: no GPU")), Rep(None)]
    assert PG.torch_skips(reps) == 3


def test_torch_problem_only_when_missing_many_and_not_allowed():
    assert PG.torch_problem(25, missing=True, env={}) is not None
    assert "STUDYGATE_ALLOW_NO_TORCH=1" in PG.torch_problem(25, missing=True, env={})
    assert PG.torch_problem(19, missing=True, env={}) is None
    assert PG.torch_problem(400, missing=False, env={}) is None
    assert PG.torch_problem(400, missing=True, env={"STUDYGATE_ALLOW_NO_TORCH": "1"}) is None


def test_start_problem_only_for_a_whole_suite_run():
    assert PG.start_problem(True, True, env={}) is not None
    assert PG.start_problem(False, True, env={}) is None
    assert PG.start_problem(True, False, env={}) is None
    assert PG.start_problem(True, True, env={"STUDYGATE_ALLOW_NO_TORCH": "1"}) is None


def cfg(args, source, root, here):
    return types.SimpleNamespace(args=args, args_source=source, rootpath=root,
                                 invocation_params=types.SimpleNamespace(dir=here))


def test_whole_suite_means_testpaths_the_tests_folder_or_the_root(tmp_path):
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    S = pytest.Config.ArgsSource
    assert conftest._whole_suite(cfg(["tests"], S.TESTPATHS, root, root))
    assert conftest._whole_suite(cfg(["tests"], S.ARGS, root, root))
    assert conftest._whole_suite(cfg(["."], S.ARGS, root, root))
    assert conftest._whole_suite(cfg([".."], S.ARGS, root, root / "tests"))
    assert not conftest._whole_suite(cfg(["tests/test_x.py"], S.ARGS, root, root))
    assert not conftest._whole_suite(cfg(["tests/test_x.py::test_a"], S.ARGS, root, root))


# ---------------------------------------------------------------------------------------------------- basetemp
@pytest.fixture
def places(tmp_path):
    root = tmp_path / "work" / "repo"
    (root / "tests").mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    return tmp_path, root, home


def test_basetemp_new_empty_or_marked_folders_pass(places):
    t, root, home = places
    assert PG.basetemp_problem(None, root, home) is None
    assert PG.basetemp_problem(t / "fresh", root, home) is None                     # not there yet
    (t / "empty").mkdir()
    assert PG.basetemp_problem(t / "empty", root, home) is None
    marked = t / "marked"
    marked.mkdir()
    (marked / "test_a0").mkdir()
    PG.mark_basetemp(marked)
    assert (marked / PG.MARKER).exists()
    assert PG.basetemp_problem(marked, root, home) is None                          # an earlier run here made it


def test_basetemp_refuses_what_pytest_must_not_delete(places):
    t, root, home = places
    def why(p):
        problem = PG.basetemp_problem(p, root, home)
        assert problem is not None, p
        return problem
    assert "this checkout" in why(root)
    assert "this checkout" in why(root.parent)                                      # holds the checkout
    assert "inside this checkout" in why(root / "tests")
    assert "home folder" in why(home)
    assert "home folder" in why(home.parent)
    other = t / "other_checkout"
    other.mkdir()
    (other / ".git").mkdir()
    assert ".git" in why(other)
    wt = t / "worktree"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /elsewhere\n")                               # a worktree's .git is a file
    assert ".git" in why(wt)
    notes = t / "scratch"
    notes.mkdir()
    (notes / "notes.md").write_text("keep me\n")
    assert "no earlier test run" in why(notes)
    f = t / "a_file"
    f.write_text("x\n")
    assert "is a file" in why(f)
    # read-only check: basetemp_problem never deletes; the filesystem root is refused before anything is listed
    assert "filesystem root" in why(Path(os.sep))


def test_disk_note_warns_only_when_low(tmp_path):
    usage = lambda gb: (lambda where: types.SimpleNamespace(free=gb * 1e9))
    assert PG.disk_note(tmp_path / "bt", usage=usage(10.0)) is None
    note = PG.disk_note(tmp_path / "bt", usage=usage(1.2))
    assert note.startswith("WARNING") and "1.2 GB" in note and str(tmp_path) in note

    def broken(where):
        raise OSError("gone")
    assert PG.disk_note(None, usage=broken) is None


def run_pytest(args, cwd):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def test_pytest_refuses_a_checkout_as_basetemp_before_deleting_it(tmp_path):
    """End to end: pytest wipes --basetemp at start; the conftest guard must stop it first (here a fake checkout)."""
    fake = tmp_path / "fake_checkout"
    fake.mkdir()
    (fake / ".git").mkdir()
    (fake / "keep.txt").write_text("must survive\n")
    out = run_pytest(["-n", "1", "--basetemp", str(fake), "tests/test_pytest_guards.py::test_disk_note_warns_only_when_low"], REPO)
    assert out.returncode == pytest.ExitCode.USAGE_ERROR, out.stdout + out.stderr
    assert "holds .git" in out.stderr
    assert (fake / "keep.txt").read_text() == "must survive\n"


def test_pytest_marks_a_new_basetemp_and_may_reuse_it(tmp_path):
    bt = tmp_path / "bt"
    target = "tests/test_pytest_guards.py::test_disk_note_warns_only_when_low"
    out = run_pytest(["--basetemp", str(bt), target], REPO)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (bt / PG.MARKER).exists()
    out = run_pytest(["--basetemp", str(bt), target], REPO)                         # marked: reuse is allowed
    assert out.returncode == 0, out.stdout + out.stderr
