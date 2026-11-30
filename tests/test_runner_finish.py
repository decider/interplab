"""``interplab/core/runner.py``, the last command of every job on a GPU host: ``python runner.py finish``.

It runs flat in a job folder, as on a host: these tests copy it to a temp folder and run it there."""
import json
import os
import subprocess
import sys

import pytest

from interplab.core import job_util


@pytest.fixture
def job(tmp_path):
    d = tmp_path / "job"
    d.mkdir()
    job_util.copy_runner(str(d))
    return d


def run(job, *args):
    return subprocess.run([sys.executable, "runner.py", *args], cwd=job, capture_output=True, text=True)


def test_finish_removes_only_acknowledged_nm_result_files(job, tmp_path):
    evil = tmp_path / "evil.json"
    evil.write_text("outside the job folder")
    files = ["nm_trace_0001-1.json", "nm_trace_0001-1_graph.json", "nm_index_0001.json", "nm_ckpt_3_00.npz",
             "nm_ckpt_3_index.json",                                  # acknowledged result files: removed
             "nm_job.py", "nm_config.py",                              # code, even when acknowledged: kept
             "nm_unacked_0001-2.json",                                 # a result nobody acknowledged: kept
             "act_x.npz", "nmx_keep.json", "other_keep.json", "host_config.json", "orders_0001.jsonl",   # other names: kept
             "up_ckpt.npz.p00"]
    for f in files:
        (job / f).write_text("x")
    acked = ["nm_trace_0001-1.json", "nm_trace_0001-1_graph.json", "nm_index_0001.json", "nm_ckpt_3_00.npz",
             "nm_ckpt_3_index.json", "nm_job.py", "act_x.npz", "nmx_keep.json", "other_keep.json", "orders_0001.jsonl",
             "nm_not_there.json",                                      # named but absent: no error
             "../evil.json", "nm_../x", "/etc/passwd"]                 # names that point outside the folder
    (job / "fetched_received.txt").write_text("\n".join(acked) + "\n")
    r = run(job, "finish")
    assert r.returncode == 0, r.stderr
    removed = {"nm_trace_0001-1.json", "nm_trace_0001-1_graph.json", "nm_index_0001.json", "nm_ckpt_3_00.npz",
               "nm_ckpt_3_index.json"}
    left = set(os.listdir(job))
    assert removed.isdisjoint(left)
    for f in set(files) - removed:
        assert f in left, f
    assert evil.read_text() == "outside the job folder"


def test_finish_never_removes_a_py_file_even_when_every_name_is_acknowledged(job):
    for f in ("nm_job.py", "nm_orders.py", "nm_handlers.py"):
        (job / f).write_text("code")
    (job / "fetched_received.txt").write_text("nm_job.py\nnm_orders.py\nnm_handlers.py\nrunner.py\n")
    assert run(job, "finish").returncode == 0
    assert {"nm_job.py", "nm_orders.py", "nm_handlers.py", "runner.py"} <= set(os.listdir(job))


def test_finish_writes_status_all_done(job):
    r = run(job, "finish")
    assert r.returncode == 0, r.stderr
    doc = json.load(open(job / "status.json"))
    assert doc["phase"] == "all_done" and isinstance(doc["t"], float)
    assert not (job / "status.json.tmp").exists()               # written atomically: no half file is left


def test_finish_without_an_acknowledgement_file_still_finishes(job):
    (job / "nm_result_0001-1.json").write_text("{}")
    assert run(job, "finish").returncode == 0
    assert (job / "nm_result_0001-1.json").exists()               # nothing was acknowledged: nothing is removed
    assert json.load(open(job / "status.json"))["phase"] == "all_done"


@pytest.mark.parametrize("args", [(), ("scan",), ("train",), ("serve",), ("finish_now",), ("--help",)])
def test_any_other_command_exits_2_and_changes_nothing(job, args):
    (job / "nm_result_0001-1.json").write_text("{}")
    (job / "fetched_received.txt").write_text("nm_result_0001-1.json\n")
    r = run(job, *args)
    assert r.returncode == 2 and "usage" in r.stderr
    assert (job / "nm_result_0001-1.json").exists() and not (job / "status.json").exists()


def test_the_runner_reads_no_key_and_imports_only_the_standard_library():
    src = open(os.path.join(job_util.ROOT, "interplab", "core", "runner.py")).read()
    code = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert code == ["import json", "import os", "import re", "import sys", "import time"]
    assert "environ" not in src and "getenv" not in src
