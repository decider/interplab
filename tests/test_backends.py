"""The backends (interplab/infra/backends.py) without launching anything: no network, no cloud call, no spend.

``subprocess.run`` and ``subprocess.Popen`` are replaced, so the launch command and the cost-cap controller's command are
read, never run. The pre-launch check reads no network either: ``repo_info`` answers "public" for every repo."""
import json
import os
import subprocess
import time

import pytest

from interplab.host import nm_orders
from interplab.infra import backends, gpu_session
from interplab.infra.backends import LambdaWaitBackend, LaunchRefused, LocalBackend
from interplab.smoke import common

ECHO = os.path.join(os.path.dirname(__file__), "fixtures", "transport_echo", "nm_echo.py")
HOURLY = 3.29


def public(repo, rev, kind):
    return dict(gated=False, private=False, sha=rev)


class Recorder:
    """Stands in for subprocess.run and subprocess.Popen: records each command, starts nothing."""

    def __init__(self):
        self.runs, self.popens = [], []

    def run(self, cmd, *a, **kw):
        self.runs.append(list(cmd))
        os.makedirs(cmd[cmd.index("--session") + 1], exist_ok=True)     # the real launch makes the session folder
        return subprocess.CompletedProcess(cmd, 0)

    def popen(self, cmd, *a, **kw):
        self.popens.append(list(cmd))

        class P:
            pid = 1
        return P()


@pytest.fixture
def rec(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(subprocess, "run", r.run)
    monkeypatch.setattr(subprocess, "Popen", r.popen)
    monkeypatch.delenv("INTERPLAB_LAUNCH_TYPES", raising=False)
    return r


def wait_backend(tmp_path, files=None, allow=True, **kw):
    cfg = common.smoke_config()
    be = LambdaWaitBackend(cfg, files if files is not None else common.host_files(), str(tmp_path / "sessions"),
                           allow=allow, wait_capacity=180, hourly_usd=HOURLY, **kw)
    be.inner.repo_info = public
    return be


def value_after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


# ------------------------------------------------------------------------------------------------ LambdaWaitBackend
def test_launch_carries_the_costed_price_as_its_ceiling_by_default(tmp_path, rec):
    be = wait_backend(tmp_path)
    assert be.max_hourly_usd == HOURLY
    session = be.open("gpu_phase-20261106T000000-abcd", 60)
    (cmd,) = rec.runs
    assert cmd[1:6] == ["-m", "interplab.core.launch", "start", "--allow-launch", "--experimental"]
    assert float(value_after(cmd, "--max-hourly-usd")) == HOURLY
    assert value_after(cmd, "--wait-capacity") == "180" and value_after(cmd, "--max-minutes") == "60"
    assert value_after(cmd, "--session") == session.dir
    # the cost-cap controller watches the same session: the session's hard limit at the costed price
    (ctl,) = rec.popens
    assert "interplab.infra.attach_controller" in ctl and ctl[ctl.index("--max-usd") + 1] == f"{60 / 60 * HOURLY:.2f}"


def test_an_explicit_price_ceiling_replaces_the_default(tmp_path, rec):
    wait_backend(tmp_path, max_hourly_usd=5.5).open("gpu_phase-20261106T000000-abcd", 30)
    assert float(value_after(rec.runs[0], "--max-hourly-usd")) == 5.5


def test_the_plan_cap_lowers_the_controller_cap(tmp_path, rec):
    wait_backend(tmp_path, max_usd=1.0).open("gpu_phase-20261106T000000-abcd", 60)
    assert rec.popens[0][rec.popens[0].index("--max-usd") + 1] == "1.00"


def types_of(cmd):
    i = cmd.index("--types")
    return cmd[i + 1:cmd.index("--max-minutes")]


NAMED = ["gpu_1x_a10", "gpu_1x_h100_pcie", "gpu_1x_a100"]     # a run's own list, cheapest first


def test_a_launch_takes_the_types_the_run_names(tmp_path, rec):
    """The config's list (for a study, its hardware.gpu_types), or the list named on a command line in its place."""
    be = wait_backend(tmp_path)
    be.open("gpu_phase-20261106T000000-abcd", 30)
    assert types_of(rec.runs[0]) == list(be.inner.cfg["host.instance_types"])
    wait_backend(tmp_path, types=NAMED).open("gpu_phase-20261106T000001-abcd", 30)
    assert types_of(rec.runs[1]) == NAMED


def test_the_launch_types_setting_narrows_the_list_and_keeps_its_order(tmp_path, rec, monkeypatch):
    monkeypatch.setenv("INTERPLAB_LAUNCH_TYPES", "gpu_1x_a100 gpu_1x_h100_pcie")
    wait_backend(tmp_path, types=NAMED).open("gpu_phase-20261106T000000-abcd", 30)
    assert types_of(rec.runs[0]) == ["gpu_1x_h100_pcie", "gpu_1x_a100"]


def test_the_launch_types_setting_can_never_add_a_type(tmp_path, rec, monkeypatch):
    """A variable left over in a shell must not rent a machine the run never named: refused, and nothing is started."""
    monkeypatch.setenv("INTERPLAB_LAUNCH_TYPES", "gpu_8x_a100 gpu_1x_a10")
    with pytest.raises(LaunchRefused, match="INTERPLAB_LAUNCH_TYPES names gpu_8x_a100, which this run does not list"):
        wait_backend(tmp_path, types=NAMED).open("gpu_phase-20261106T000000-abcd", 30)
    with pytest.raises(LaunchRefused, match="can only narrow"):
        wait_backend(tmp_path).open("gpu_phase-20261106T000001-abcd", 30)       # the config's own list: gpu_8x is not in it
    assert rec.runs == [] and rec.popens == []


def test_a_launch_without_allow_is_refused_and_starts_nothing(tmp_path, rec):
    be = wait_backend(tmp_path, allow=False)
    with pytest.raises(LaunchRefused, match="--allow-launch"):
        be.open("gpu_phase-20261106T000000-abcd", 60)
    assert rec.runs == [] and rec.popens == []


def test_the_inner_backend_is_refused_without_allow_too(tmp_path, rec):
    inner = backends.LambdaBackend(common.smoke_config(), common.host_files(), str(tmp_path / "s"), allow_launch=False,
                                   repo_info=public)
    with pytest.raises(LaunchRefused, match="--allow-launch"):
        inner.open("gpu_phase-20261106T000000-abcd", 60)
    assert rec.runs == [] and rec.popens == []


def test_a_key_in_the_job_folder_refuses_the_launch_even_with_allow(tmp_path, rec):
    notes = tmp_path / "notes.txt"
    notes.write_text("token hf_" + "a" * 34 + "\n")            # built at run time: no file here holds a key
    be = wait_backend(tmp_path, files=common.host_files() + [str(notes)])
    with pytest.raises(LaunchRefused, match="pre-launch check") as err:
        be.open("gpu_phase-20261106T000000-abcd", 60)
    assert "notes.txt" in str(err.value) and "key pattern" in str(err.value)
    assert "a" * 34 not in str(err.value)                        # the message names the file, never the key
    assert rec.runs == [] and rec.popens == []


def test_a_gated_repo_refuses_the_launch(tmp_path, rec):
    be = wait_backend(tmp_path)
    be.inner.repo_info = lambda repo, rev, kind: dict(gated="auto", private=False, sha=rev)
    with pytest.raises(LaunchRefused, match="gated"):
        be.open("gpu_phase-20261106T000000-abcd", 60)
    assert rec.runs == []


def test_the_session_dir_is_known_before_the_launch(tmp_path):
    be = wait_backend(tmp_path)
    info = be.session_info("gpu_phase-x")
    assert info == dict(backend="lambda", dir=str(tmp_path / "sessions" / "gpu_phase-x" / "session"))


def test_the_controller_cap_follows_the_launched_price(tmp_path):
    be = wait_backend(tmp_path, max_usd=10.0)
    assert be.controller_usd(60) == pytest.approx(HOURLY)                     # the costed price when none is known
    assert be.controller_usd(60, launched_hourly_usd=4.29) == pytest.approx(4.29)
    assert be.controller_usd(600, launched_hourly_usd=4.29) == 10.0           # never above the plan's cap
    s = tmp_path / "s"
    s.mkdir()
    assert LambdaWaitBackend.launched_hourly_usd(str(s)) is None              # no receipt yet
    (s / "receipt.json").write_text(json.dumps(dict(hourly_usd=4.29)))
    assert LambdaWaitBackend.launched_hourly_usd(str(s)) == 4.29


# ------------------------------------------------------------------------------------------------ LocalBackend
def test_local_backend_opens_and_closes_an_emulated_host(tmp_path):
    cfg = common.smoke_config({"job.handler_modules": ["nm_echo"], "job.poll_seconds": 0.05})
    host_files = [os.path.join(common.HOST_DIR, f) for f in ("nm_job.py", "nm_config.py", "nm_orders.py", "nm_ids.py")]
    be = LocalBackend(cfg, host_files + [ECHO], str(tmp_path / "phases"), hourly_usd=2.0)
    session = be.open("gpu_phase-20261106T000000-abcd", 5)
    try:
        assert session.alive() and session.info["backend"] == "local" and os.path.isdir(session.info["job"])
        assert session.local_dirs() == [] and backends.early_dir(session) is None
        assert os.path.exists(os.path.join(session.info["job"], "runner.py"))
        again = be.attach(dict(session=session.info))                          # a restart re-attaches to the same job
        assert again.info["job"] == session.info["job"]
        hs = gpu_session.Handshake(session.transport, str(tmp_path / "hs"))
        hs.send_stop()
        t0 = time.time()
        while session.alive() and time.time() - t0 < 60:
            time.sleep(0.05)
        assert not session.alive()
    finally:
        if session.alive():
            session.host.kill()
    info = be.close(session, timeout=30)
    assert info["host"] == "local" and info["finish_rc"] == 0 and info["cost_usd"] >= 0
    assert json.load(open(os.path.join(session.info["job"], "status.json")))["phase"] == "all_done"


def test_local_backend_close_kills_a_host_that_does_not_stop(tmp_path):
    cfg = common.smoke_config({"job.handler_modules": ["nm_echo"], "job.poll_seconds": 0.05})
    host_files = [os.path.join(common.HOST_DIR, f) for f in ("nm_job.py", "nm_config.py", "nm_orders.py", "nm_ids.py")]
    be = LocalBackend(cfg, host_files + [ECHO], str(tmp_path / "phases"))
    session = be.open("gpu_phase-20261106T000000-abce", 5)
    info = be.close(session, timeout=0.3)                  # no stop file was sent: the close ends the host itself
    assert not session.alive() and info["host"] == "local"


def test_host_files_are_the_flat_py_files_of_the_host_folder():
    files = backends.host_files()
    assert files and all(f.endswith(".py") and os.path.basename(f) != "__init__.py" for f in files)
    assert {"nm_job.py", "nm_orders.py"} <= {os.path.basename(f) for f in files}
    assert nm_orders.sha256_file(files[0])
