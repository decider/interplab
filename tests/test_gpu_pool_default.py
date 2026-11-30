"""The default one-GPU path launches, caps and closes the same way for a single session and for a pool worker.

``PINNED`` is what ``make_backend`` + ``HostSession`` send out, recorded once with ``subprocess`` replaced: the
``launch start`` command line (with ``--allow-launch`` and the price ceiling ``--max-hourly-usd``, which defaults to the
costed price), the cost-cap controller's command line, the close call and its receipt. The test runs the scenario and
compares. The pool worker is checked against the same list: a pool worker opens its host through the same backend and
session code.
"""
import json
import os
import re
import subprocess
import sys
from unittest import mock

import pytest

from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from interplab.infra import gpu_transport as GT
from interplab.infra import backends, gpu_session
from interplab.smoke import common

PINNED = json.loads(r"""[
 [
  "run",
  true,
  "<PY>",
  "-m",
  "interplab.core.launch",
  "start",
  "--allow-launch",
  "--experimental",
  "--spec",
  "<ROOT>/sessions/<RUN>/prep/spec_nm.json",
  "--session",
  "<ROOT>/sessions/<RUN>/session",
  "--types",
  "gpu_1x_h100_pcie",
  "--max-minutes",
  "120.0",
  "--setup",
  "<SETUP>",
  "--file",
  "<ROOT>/sessions/<RUN>/prep/host_config.json",
  "--file",
  "<ROOT>/sessions/<RUN>/prep/job.json",
  "--run",
  "python nm_job.py serve",
  "--run",
  "python runner.py finish",
  "--fetch",
  "nm_*.json",
  "--fetch",
  "nm_*.jsonl",
  "--fetch",
  "nm_*.npz",
  "--fetch",
  "nm_*.npy",
  "--fetch",
  "nm_*.parquet",
  "--wait-capacity",
  "180",
  "--max-hourly-usd",
  "3.29"
 ],
 [
  "popen",
  true,
  "<PY>",
  "-m",
  "interplab.infra.attach_controller",
  "<ROOT>/sessions/<RUN>/session",
  "all_done",
  "--max-usd",
  "6.00"
 ],
 [
  "close",
  3600
 ],
 [
  "receipt",
  {
   "seconds": 1.0,
   "cost_usd": 0.5,
   "host": "lambda"
  }
 ]
]""")


def _norm(cmd, tmp):
    out, skip = [], False
    for x in cmd:
        x = str(x)
        if skip:
            skip = False
            out.append("<SETUP>")
            continue
        if x == "--setup":
            skip = True
        x = x.replace(tmp, "<ROOT>").replace(sys.executable, "<PY>")
        out.append(re.sub(r"gpu_phase-\d{8}T\d{6}-[0-9a-f]{4}", "<RUN>", x))
    return out


def record(tmp, body):
    """Run ``body(backend, cfg)`` with subprocess, the pre-launch check and the close wait replaced; return the calls."""
    calls = []
    cfg = common.smoke_config({"job.handler_modules": ["nm_echo"]})

    def fake_run(cmd, *a, **kw):
        calls.append(["run", kw.get("check"), *_norm(cmd, tmp)])
        sdir = cmd[cmd.index("--session") + 1]
        os.makedirs(sdir, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0)

    class FakePopen:
        def __init__(self, cmd, *a, **kw):
            calls.append(["popen", kw.get("start_new_session"), *_norm(cmd, tmp)])
            self.pid = 1

    def fake_close(session, timeout=3600, verify_every_s=180):
        calls.append(["close", timeout])
        return dict(seconds=1.0, cost_usd=0.5, host="lambda")

    with mock.patch.object(gpu_session, "prelaunch_check", lambda *a, **k: []), \
            mock.patch("subprocess.run", fake_run), mock.patch("subprocess.Popen", FakePopen), \
            mock.patch.object(backends, "lambda_close", fake_close), \
            mock.patch.object(GT.HostSession, "wait_reachable", lambda self, s, st: True):
        info = body(cfg, os.path.join(tmp, "sessions"))
    calls.append(["receipt", info])
    return calls


TYPES = ["gpu_1x_h100_pcie"]      # named as `gpu_pool run --gpu-types` would name them, in place of the config's list


@pytest.fixture(autouse=True)
def no_type_setting(monkeypatch):
    monkeypatch.delenv("INTERPLAB_LAUNCH_TYPES", raising=False)


def test_the_single_session_makes_the_pinned_launch_cap_and_close_calls(tmp_path):
    def body(cfg, root):
        backend = GT.make_backend("lambda", cfg, root, allow=True, wait_capacity=180, hourly_usd=3.29, files=[],
                                  max_usd=6.0, types=TYPES)
        hs = GT.HostSession(os.path.join(str(tmp_path), "session.json"), os.path.join(str(tmp_path), "hs"), backend,
                            cfg, 120, label="session", log=lambda *a: None, instance_count=lambda: 0)
        session, h = hs.open()
        return hs.close(session, h)
    assert record(str(tmp_path), body) == PINNED


def test_a_pool_worker_makes_the_same_calls_as_the_single_session(tmp_path):
    """The worker's host is opened and closed by the same backend and HostSession, so one worker at ``--max-gpus 1``
    sends the same launch command, controller command and close call."""
    def body(cfg, root):
        adapter = TOY.ToyAdapter()
        adapter.cfg = lambda: cfg
        factory = GP.step_backend_factory("lambda", cfg, root, allow=True, wait_capacity=180, hourly_usd=3.29,
                                          files=[], max_usd=6.0, types=TYPES)
        pool = GP.Pool(str(tmp_path / "work"), adapter, factory, max_gpus=1, max_usd=10, max_minutes=120,
                       hourly_usd=3.29, instance_count=lambda: 0, log=lambda *a: None)
        w = GP.Worker(pool, "w01")
        w._open()
        return w.host.close(w.session, w.hs)
    got = record(str(tmp_path), body)
    assert got == PINNED


def test_max_gpus_defaults_to_one_and_a_step_without_units_refuses_more():
    import argparse
    ap = GT.add_max_gpus_arg(argparse.ArgumentParser())
    assert ap.parse_args([]).max_gpus == 1
    assert GT.check_max_gpus(1) == 1 and GT.check_max_gpus(1, units=[]) == 1
    assert GT.check_max_gpus(3, units=[dict(unit_id="a")]) == 3
    with pytest.raises(SystemExit, match="one order"):
        GT.check_max_gpus(2)
    with pytest.raises(SystemExit, match="at least 1"):
        GT.check_max_gpus(0)
