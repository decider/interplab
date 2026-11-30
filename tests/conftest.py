"""Test setup for the kit's CPU tests.

No test needs a GPU, a network or a key. A few need torch and the tiny test model in the local cache
(``python -m interplab.doctor --fetch-tiny``).

Guards (``interplab/common/pytest_guards.py``): a whole-suite run without torch refuses to start, and a run that
skipped many tests for missing torch fails at the end (``INTERPLAB_ALLOW_NO_TORCH=1`` accepts it); a ``--basetemp``
that holds a checkout or files no test run made is refused, because pytest deletes that folder when a run starts.
A run also refuses to start in a checkout that a live paid run executes from (``interplab/common/live_lock.py``).

Tests marked ``slow`` take 8 seconds or more; ``pytest -m "not slow"`` skips them.
"""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("INTERPLAB_MAX_INSTANCES", "6")      # the tests were written for a limit of six GPU instances
# The quickstart tells a new user to `export INTERPLAB_TEST=1`, and the suite is the next thing they run. A test that
# needs the test switch sets it itself; a value left in the shell must not change what the other tests check (two
# tests of the real API caller once failed for a new user only for this reason).
os.environ.pop("INTERPLAB_TEST", None)

from interplab.common import live_lock                      # noqa: E402
from interplab.common import pytest_guards as PG            # noqa: E402

KIT = Path(__file__).resolve().parent.parent
SLOW_LIST = Path(__file__).with_name("slow_tests.txt")
CREDENTIAL_VARS = ("LAMBDA_CLOUD_API", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "INTERPLAB_ANTHROPIC_KEY", "ANTHROPIC_API_KEY")


def pytest_sessionstart(session):
    if hasattr(session.config, "workerinput"):      # an xdist worker: the controller already checked
        return
    problem = live_lock.refuse_if_live()
    if problem:
        raise pytest.UsageError(problem)
    if session.config.option.basetemp:
        PG.mark_basetemp(session.config._tmp_path_factory.getbasetemp())


def slow_ids():
    """Node ids (path from the kit root, no parameters) listed in tests/slow_tests.txt."""
    if not SLOW_LIST.exists():
        return set()
    lines = (line.strip() for line in SLOW_LIST.read_text().splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def _whole_suite(config):
    """No test paths given (pytest falls back to testpaths), or the tests folder or the kit root given."""
    source = getattr(getattr(pytest.Config, "ArgsSource", None), "TESTPATHS", object())
    if getattr(config, "args_source", None) == source:
        return True
    root = Path(str(config.rootpath)).resolve()
    here = Path(str(config.invocation_params.dir))
    return any((here / a.split("::")[0]).resolve() in (root, root / "tests") for a in config.args)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a test that takes 8 s or more; skip with -m 'not slow'")
    if hasattr(config, "workerinput"):
        return
    problem = PG.basetemp_problem(config.option.basetemp, config.rootpath)
    if problem:
        raise pytest.UsageError(problem)
    missing = PG.torch_missing()
    problem = PG.start_problem(_whole_suite(config), missing)
    if problem:
        raise pytest.UsageError(problem)
    notes = [PG.disk_note(config.option.basetemp)]
    if missing:
        notes.append(f"NOTE: torch is not installed for {sys.executable}; the tests that need it skip.")
    for note in filter(None, notes):
        sys.stderr.write(note + "\n")


_TORCH_NOTE = pytest.StashKey[str]()


def pytest_sessionfinish(session, exitstatus):
    """A run that skipped many tests for missing torch fails, unless it failed already."""
    if hasattr(session.config, "workerinput"):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter is not None else []
    problem = PG.torch_problem(PG.torch_skips(skipped), PG.torch_missing())
    if problem:
        session.config.stash[_TORCH_NOTE] = problem
        if exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    note = config.stash.get(_TORCH_NOTE, None)
    if note:
        terminalreporter.write_sep("=", "run failed: torch is missing", red=True)
        terminalreporter.write_line(note)


def pytest_collection_modifyitems(config, items):
    slow = slow_ids()
    for item in items:
        if item.nodeid.split("[")[0] in slow:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch):
    """No test may see a real key: a test that needs a key variable sets a fake one itself."""
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _private_capacity_cache(tmp_path, monkeypatch):
    """The launcher shares capacity reads through a cache file in the temp dir; a test must never read a real
    snapshot that a live run on this machine wrote, nor leave one behind."""
    monkeypatch.setenv("INTERPLAB_CAPACITY_CACHE", str(tmp_path / "capacity_cache.json"))


@pytest.fixture(autouse=True)
def _gpu_board_off_in_tests(monkeypatch):
    """A test must never reach a real board branch: the board is off for every test, and a test that wants one sets
    ``INTERPLAB_GPU_BOARD`` to a local bare repository."""
    monkeypatch.setenv("INTERPLAB_GPU_BOARD", "off")


@pytest.fixture(autouse=True)
def _restore_environ():
    """Every test starts from the environment it found and leaves it unchanged (some helpers set variables for good)."""
    before = dict(os.environ)
    yield
    if dict(os.environ) != before:
        os.environ.clear()
        os.environ.update(before)


@pytest.fixture(autouse=True, scope="module")
def _restore_environ_per_module():
    """Module-scoped fixtures set variables before any test starts; restore the environment when the module ends."""
    before = dict(os.environ)
    yield
    if dict(os.environ) != before:
        os.environ.clear()
        os.environ.update(before)


_TRACKED_RECORD_FILES = ("smoke_receipt.json", "lock.json")


@pytest.fixture(autouse=True)
def _no_writes_to_example_study_records(tmp_path_factory, monkeypatch):
    """A test that smokes or locks one of the kit's example studies must not write its ``smoke_receipt.json`` or
    ``lock.json`` into the kit: ``git status`` stays clean after the suite. Those two files of a record folder inside
    the kit are redirected to a temp folder; an existing file is copied there on first use, so reads still see it."""
    import shutil

    from interplab.exp import records

    shadow = tmp_path_factory.mktemp("record_shadow")
    real = records.Record.path
    kit = str(KIT)

    def path(self, *parts):
        p = real(self, *parts)
        if parts and parts[-1] in _TRACKED_RECORD_FILES and os.path.abspath(p).startswith(kit + os.sep) \
                and not os.path.abspath(p).startswith(str(shadow)):
            dst = os.path.join(str(shadow), os.path.relpath(os.path.abspath(p), kit))
            if not os.path.exists(dst) and os.path.exists(p):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(p, dst)
            return dst
        return p

    monkeypatch.setattr(records.Record, "path", path)
