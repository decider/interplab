"""The launcher (studygate/core/launch.py) and the Lambda session script (studygate/infra/lambda_session.py): the side
fetcher's acknowledgements, binary uploads, the boot script, `launch start` and a rebuild. No network."""
import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.parse

import pytest

from studygate.core import launch
from studygate.infra import lambda_session as ls
from studygate.host import nm_orders

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(b):
    return nm_orders.sha256_bytes(b)


def test_side_fetcher_acks_only_nm_files_an_index_vouches_for(tmp_path):
    out = tmp_path / "early"
    out.mkdir()
    good, bad, ck = b"result", b"other", b"ckpt-part"
    (out / "nm_trace_0001-1.json").write_bytes(good)
    (out / "nm_trace_0001-2.json").write_bytes(bad)
    (out / "nm_ckpt_2_00.npz").write_bytes(ck)
    (out / "nm_job.py").write_bytes(b"code")
    (out / "nm_trace_0002-1.json").write_bytes(b"not yet indexed")
    idx = dict(schema=nm_orders.INDEX_SCHEMA, results=[
        dict(name="nm_trace_0001-1.json", sha256=sha(good), bytes=len(good)),
        dict(name="nm_trace_0001-2.json", sha256=sha(b"what the host wrote"), bytes=19),   # a damaged fetch
        dict(name="nm_job.py", sha256=sha(b"code"), bytes=4)],
        checkpoints=[dict(name="nm_ckpt_2_00.npz", sha256=sha(ck), bytes=len(ck))])
    (out / "nm_index_0001.json").write_text(json.dumps(idx))
    got = set(os.listdir(out))
    acked = launch.nm_verified(str(out), got)
    assert acked == ["nm_ckpt_2_00.npz", "nm_index_0001.json", "nm_trace_0001-1.json"]
    # a checkpoint index ("parts") vouches for its parts too
    (out / "nm_ckpt_5_00.npz").write_bytes(ck)
    (out / "nm_ckpt_5_index.json").write_text(json.dumps({"parts": [dict(name="nm_ckpt_5_00.npz", sha256=sha(ck))]}))
    acked = launch.nm_verified(str(out), set(os.listdir(out)))
    assert "nm_ckpt_5_00.npz" in acked and "nm_ckpt_5_index.json" in acked
    assert not {"nm_trace_0001-2.json", "nm_job.py", "nm_trace_0002-1.json"} & set(acked)
    # nothing is acknowledged by its name alone: a file that no index vouches for stays on the host
    (out / "act_0001.npz").write_bytes(b"array")
    (out / "capture_0001.npz").write_bytes(b"array")
    acked = launch.nm_verified(str(out), set(os.listdir(out)))
    assert not {"act_0001.npz", "capture_0001.npz"} & set(acked)
    assert not hasattr(launch, "ACK") and launch.FETCH == [] and launch.SETUP == "true"


class FakeJupyter:
    """The contents API on a dict: PUT stores, GET returns, as lambda_session's http() sees it."""

    def __init__(self):
        self.files = {}

    def http(self, method, url, body=None, headers=None, timeout=60, raw=False):
        path = urllib.parse.urlsplit(url).path
        name = urllib.parse.unquote(path.split("/api/contents/job/")[-1])
        if method == "PUT":
            assert name not in self.files, f"replaced {name}"   # new files only
            self.files[name] = base64.b64decode(body["content"]) if body["format"] == "base64" else body["content"].encode()
            return {}
        raise AssertionError(method)


def test_binary_upload_as_parts_and_manifest(tmp_path, monkeypatch):
    fj = FakeJupyter()
    monkeypatch.setattr(ls, "http", fj.http)
    src = tmp_path / "nm_ckpt_4_00.npz"
    data = os.urandom(3 * 2 ** 20 + 17)
    src.write_bytes(data)
    ls.upload_binary(("https://host", {}), str(src), chunk_mb=1)
    names = list(fj.files)
    assert names[-1] == "up_nm_ckpt_4_00.npz.json" and len(names) == 5   # 4 parts, then the manifest
    host = tmp_path / "host"
    host.mkdir()
    for n, b in fj.files.items():
        (host / n).write_bytes(b)
    assert nm_orders.read_upload(str(host), "nm_ckpt_4_00.npz") == data
    assert not any(nm_orders.is_fetched(n) for n in names)   # uploads are never fetched back


def test_boot_script_exports_the_deadline_only_when_asked(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "runner.py").write_text("print(1)\n")
    plain = ls.boot_script(str(job), "true", ["python runner.py finish"])
    assert "STUDYGATE_DEADLINE_UNIX" not in plain
    with_env = ls.boot_script(str(job), "true", ["python runner.py finish"], env={"STUDYGATE_DEADLINE_UNIX": 1793950000.5})
    assert "export STUDYGATE_DEADLINE_UNIX=1793950000.5\n( python runner.py finish )" in with_env
    with pytest.raises(ValueError):
        ls.boot_script(str(job), "true", ["x"], env={"STUDYGATE_DEADLINE_UNIX": "1; rm -rf /"})


@pytest.mark.parametrize("code", [
    "import hashlib,pathlib; pins={'source.zip':'abc'}; assert all(pathlib.Path(n).is_file() for n in pins)",
    "print(\"a quoted 'word', $HOME, $(echo literal), and `literal`\")",
    "values = {'a': 1}\nassert values['a'] == 1",
])
def test_boot_script_quoted_python_commands_parse_as_bash(tmp_path, code):
    """Validate the final consumer syntax, including branches never executed on success."""
    job = tmp_path / "job"
    job.mkdir()
    command = shlex.join([sys.executable, "-c", code])
    script = ls.boot_script(str(job), "true", [command],
                            env={"STUDYGATE_DEADLINE_UNIX": 1793950000.5})
    result = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_boot_script_failure_diagnostic_is_literal_and_commands_run_once(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    succeeded = shlex.join([sys.executable, "-c", "from pathlib import Path; Path('ran-once').open('a').write('x')"])
    # These substitutions are quoted in the actual failed command and must
    # remain inert when that command is repeated in the diagnostic.
    failed = shlex.join([sys.executable, "-c",
                         "from pathlib import Path; Path('failed-once').open('a').write('x'); raise SystemExit(7)",
                         "$(touch dollar-expanded)", "`touch backtick-expanded`",
                         "single' and double\" quotes", "%s\\n", "line one\nline two"])
    marker = ": TEST_SETUP_END"
    script = ls.boot_script(str(job), marker, [succeeded, failed, "printf '%s\\n' continued"])
    parsed = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    assert parsed.returncode == 0, parsed.stderr
    # Execute only the generated run section, never GPU/provisioning setup.
    commands = script.split("\n" + marker + "\n", 1)[1].rsplit("\nchmod -R", 1)[0]
    result = subprocess.run(["bash"], input=commands, cwd=job, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "RUN FAILED: " + failed + "\ncontinued\n"
    assert (job / "ran-once").read_text() == "x"
    assert (job / "failed-once").read_text() == "x"
    assert not (job / "dollar-expanded").exists()
    assert not (job / "backtick-expanded").exists()


def test_launch_start_forwards_upload_binary(tmp_path, monkeypatch):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "nm_test"}))
    seen = {}

    class Done:
        pid = 1

        def poll(self):
            return 0

    class Watchdog:
        pid = 2

        def poll(self):
            return 0 if seen.get("watchdog_stopped") else None

        def terminate(self):
            seen["watchdog_stopped"] = True

    def fake_detached(cmd, log_path, handle=False):
        if "watchdog" in cmd:
            ready = cmd[cmd.index("--ready-file") + 1]
            with open(ready, "w") as stream:
                json.dump(dict(ready=True, pid=Watchdog.pid), stream)
            seen["watchdog_started"] = True
            return Watchdog()
        assert seen.get("watchdog_started")
        seen["cmd"] = cmd
        open(log_path, "a").write("refused\n")
        return Done()

    def empty_account(method, path, **kwargs):
        assert (method, path) == ("GET", "/instances")
        return {"data": []}

    monkeypatch.setattr(ls, "api", empty_account)
    monkeypatch.setattr(launch, "detached", fake_detached)
    (tmp_path / "ckpt.npz").write_bytes(b"weights")      # an upload must exist at launch: it is checked for keys first
    monkeypatch.setattr(sys, "argv", ["launch", "start", "--allow-launch", "--experimental", "--spec", str(spec), "--session", str(tmp_path / "s"),
                                      "--types", "gpu_1x_a10", "--upload-binary", str(tmp_path / "ckpt.npz"),
                                      "--fetch", "nm_*"])
    with pytest.raises(SystemExit):
        launch.main()
    cmd = seen["cmd"]
    assert cmd[cmd.index("--upload-binary") + 1] == str(tmp_path / "ckpt.npz")
    assert "nm_*" in cmd
    # the launcher adds no setup line and no fetch pattern of its own
    assert cmd[cmd.index("--setup") + 1] == "true"
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--fetch"] == ["nm_*"]
    assert cmd[cmd.index("--types") + 1] == "gpu_1x_a10"
    assert json.load(open(tmp_path / "s" / "launch_args.json"))["upload_binary"] == [str(tmp_path / "ckpt.npz")]
    assert seen["watchdog_stopped"]
    assert not (tmp_path / "s" / "receipt.json").exists()


class FakeLambda:
    def __init__(self, status="active"):
        self.inst = dict(id="i-abc", status=status, name="studygate-20261106-x", instance_type={"name": "gpu_1x_a100"},
                         region={"name": "us-east-1"})
        self.terminated = False

    def api(self, method, path, body=None):
        if method == "GET" and path == "/instances":
            return {"data": [self.inst] if not self.terminated else [dict(self.inst, status="terminated")]}
        if method == "POST" and path == "/instance-operations/terminate":
            assert body == {"instance_ids": ["i-abc"]}
            self.terminated = True
            return {}
        raise AssertionError((method, path))


def rebuild_args(state, **kw):
    a = dict(state=str(state), instance_id="i-abc", hourly_usd=1.99, launch_requested_unix=time.time() - 600,
             deadline_unix=time.time() + 600, fetch=["nm_*"], source="plan notes")
    a.update(kw)
    return argparse.Namespace(**a)


def test_fresh_container_rebuild_against_a_faked_lambda_api(tmp_path, monkeypatch):
    """Rebuild a session dir from the plan's records; the watchdog then enforces its deadline."""
    fake = FakeLambda()
    monkeypatch.setattr(ls, "api", fake.api)
    monkeypatch.setattr(ls.time, "sleep", lambda s: None)
    state = tmp_path / "session_a"
    ls.rebuild(rebuild_args(state))
    r = json.load(open(state / "receipt.json"))
    for k in ("instance_id", "hourly_usd", "launch_requested_unix", "deadline_unix"):
        assert k in r
    assert r["termination_verified"] is False and r["type"] == "gpu_1x_a100" and r["rebuilt_from"] == "plan notes"
    assert json.load(open(state / "fetch_extra.json")) == ["nm_*"]
    s = ls.Session(str(state))
    assert s.find()["id"] == "i-abc"                      # what attach_controller and the fetcher read
    with pytest.raises(SystemExit, match="fresh dir"):     # never over an existing receipt
        ls.rebuild(rebuild_args(state))
    # the watchdog at the deadline terminates and verifies, from the rebuilt receipt alone
    r["deadline_unix"] = time.time() - 1
    json.dump(r, open(state / "receipt.json", "w"))
    ls.watchdog(argparse.Namespace(state=str(state)))
    r = json.load(open(state / "receipt.json"))
    assert fake.terminated and r["termination_verified"] and r["terminate_reason"] == "watchdog_hard_deadline"
    assert 0 < r["cost_upper_bound_usd"] < 1.99


def test_rebuild_refuses_a_dead_instance_or_bad_times(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "api", FakeLambda(status="terminated").api)
    with pytest.raises(SystemExit, match="not live"):
        ls.rebuild(rebuild_args(tmp_path / "a"))
    monkeypatch.setattr(ls, "api", FakeLambda().api)
    with pytest.raises(SystemExit, match="deadline_unix after"):
        ls.rebuild(rebuild_args(tmp_path / "b", deadline_unix=0))
