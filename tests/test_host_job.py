"""The host job (studygate/host/nm_job.py) through the emulated host, with torch-free fixture handlers.

Covers the host job contract: orders read only after the end marker, results written atomically and indexed with sha256, the size
limit, failures with tracebacks, stop and deadline signals, a crashed worker restarted without rerunning finished
orders, and a restart kind resumed from its checkpoint. Stdlib subprocesses only.
"""
import json
import os
import signal
import time

import pytest

from studygate.host import nm_config, nm_orders
from studygate.smoke import common

FIX = os.path.join(common.PKG, "fixtures", "echo", "nm_echo.py")
HOST = [os.path.join(common.HOST_DIR, f)                       # nm_config imports nm_ids (one model_key)
        for f in ("nm_job.py", "nm_config.py", "nm_orders.py", "nm_ids.py")]


def make_host(tmp_path, **over):
    o = {"job.handler_modules": ["nm_echo"], "job.restart_kinds": ["ckpt"], "job.poll_seconds": 0.05,
         "job.idle_minutes": 5, "orders.result_max_bytes": 4096}
    o.update(over)
    cfg = common.smoke_config(o)
    job = str(tmp_path / "job")
    common.build_job_dir(job, cfg, "gpu_phase-20261106T000000-abcd", files=HOST + [FIX],
                         job_extra=dict(deadline_unix=time.time() + 3600))
    host = common.LocalHost(job)
    host.mark_uploaded(os.listdir(job))
    return cfg, host


def send(host, n, cfg, orders, config_hash=None):
    o = nm_orders.make_orders(n, orders, config_hash or cfg.hash)
    host.jput(nm_orders.orders_name(n), nm_orders.orders_text(n, o))
    return o


def wait_for(pred, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    raise AssertionError("timed out")


def index(host, n):
    p = os.path.join(host.dir, nm_orders.index_name(n))
    return json.load(open(p)) if os.path.exists(p) else None


def ran(host):
    p = os.path.join(host.dir, "ran.log")
    return open(p).read().split() if os.path.exists(p) else []


def stop(host, n=1):
    host.jput(nm_orders.stop_name(n), "stop\n")
    assert host.wait(timeout=60) == 0


def test_orders_results_index_and_stop(tmp_path):
    cfg, host = make_host(tmp_path)
    host.start()
    # a file without its end line is not read (the job waits), even though its orders are complete lines
    o = nm_orders.make_orders(1, [("echo", {"i": 1}), ("parts", {"n": 3})], cfg.hash)
    partial = "\n".join(nm_orders.orders_text(1, o).splitlines()[:-1]) + "\n"
    with open(os.path.join(host.dir, "orders_0001.jsonl"), "w") as fh:   # a slow upload, seen half-way
        fh.write(partial)
    time.sleep(1.0)
    assert index(host, 1) is None and ran(host) == []
    with open(os.path.join(host.dir, "orders_0001.jsonl"), "w") as fh:
        fh.write(nm_orders.orders_text(1, o))
    wait_for(lambda: index(host, 1))
    doc = index(host, 1)
    assert nm_orders.check_index(doc, 1) == []
    assert [x["status"] for x in doc["orders"]] == ["done", "done"]
    assert doc["config_hash"] == cfg.hash and doc["model_key"] == cfg.model_pin()["key"]
    names = sorted(r["name"] for r in doc["results"])
    assert names == ["nm_echo_0001-1.json", "nm_parts_0001-2_meta.json", "nm_parts_0001-2_p00.npy",
                     "nm_parts_0001-2_p01.npy", "nm_parts_0001-2_p02.npy"]
    assert all(nm_orders.verify_results(doc, host.dir).values())
    echo = json.loads(host.jget("nm_echo_0001-1.json"))
    assert echo["args"] == {"i": 1} and echo["model_key"] == common.TINY_KEY
    hard = json.load(open(os.path.join(host.dir, "job.json")))["deadline_unix"]   # the deadline margin is applied
    assert abs(echo["deadline_unix"] - (hard - cfg["job.deadline_margin_minutes"] * 60)) < 1e-6
    # a second file, then a stop signal: the job exits 0 and indexes nothing twice
    send(host, 2, cfg, [("echo", {"i": 2})])
    wait_for(lambda: index(host, 2))
    stop(host)
    assert ran(host) == ["0001-1", "0001-2", "0002-1"]
    assert host.status()["phase"] == "nm_stopped" and host.status()["reason"] == "stop"
    assert not host.replaced()   # the sandbox sent only new files
    # finish deletes nothing that was not acknowledged
    r = host.finish()
    assert r.returncode == 0 and host.status()["phase"] == "all_done"
    assert all(os.path.exists(os.path.join(host.dir, n)) for n in names)


def test_failures_size_limit_hash_and_unknown_kind(tmp_path):
    cfg, host = make_host(tmp_path)
    host.start()
    send(host, 1, cfg, [("big", {}), ("boom", {}), ("nosuch", {}), ("echo", {"after": True})])
    send(host, 2, cfg, [("echo", {})], config_hash="0" * 16)
    wait_for(lambda: index(host, 2))
    stop(host)
    d1, d2 = index(host, 1), index(host, 2)
    st = {x["order_id"]: x for x in d1["orders"]}
    assert st["0001-1"]["status"] == "failed" and "above 4096" in st["0001-1"]["traceback"]
    assert st["0001-2"]["status"] == "failed" and "planted failure" in st["0001-2"]["traceback"]
    assert st["0001-3"]["status"] == "failed" and "no handler" in st["0001-3"]["traceback"]
    assert st["0001-4"]["status"] == "done"
    assert {f["order_id"] for f in d1["failed"]} == {"0001-1", "0001-2", "0001-3"}
    # failed orders leave no results, and nothing above the limit is ever on disk
    assert [r["name"] for r in d1["results"]] == ["nm_echo_0001-4.json"]
    assert not any(n.startswith(("nm_big_", "nm_boom_")) for n in host.jlist())
    # the limit applies to result files; an index is not a result (its failed-order tracebacks carry absolute
    # paths, so its size depends on how long the temp dir name is)
    assert all(os.path.getsize(os.path.join(host.dir, n)) <= 4096 for n in host.jlist()
               if nm_orders.parse_result_name(n))
    assert d2["orders"][0]["status"] == "failed" and "config_hash" in d2["orders"][0]["traceback"]


def test_crashed_worker_restarts_without_rerunning_finished_orders(tmp_path):
    cfg, host = make_host(tmp_path)
    host.start()
    send(host, 1, cfg, [("echo", {"i": 1}), ("crash", {}), ("echo", {"i": 3}), ("crash", {"always": True}),
                        ("echo", {"i": 5})])
    wait_for(lambda: index(host, 1))
    stop(host)
    st = {x["order_id"]: x for x in index(host, 1)["orders"]}
    assert [st[f"0001-{i}"]["status"] for i in range(1, 6)] == ["done", "done", "done", "failed", "done"]
    assert st["0001-2"]["restarts"] == 1                      # ran again after the crash, and finished
    assert "exited with code 9" in st["0001-4"]["traceback"]  # gave up after job.max_restarts
    runs = ran(host)
    assert runs.count("0001-1") == 1 and runs.count("0001-3") == 1 and runs.count("0001-5") == 1
    assert runs.count("0001-2") == 2 and runs.count("0001-4") == 1 + cfg["job.max_restarts"]


def test_restart_kind_resumes_from_checkpoint(tmp_path):
    cfg, host = make_host(tmp_path)
    host.start()
    send(host, 1, cfg, [("ckpt", {"chunks": 5, "fail_until": 2})])
    wait_for(lambda: index(host, 1))
    stop(host)
    doc = index(host, 1)
    res = json.loads(host.jget("nm_ckpt_0001-1.json"))
    assert doc["orders"][0]["status"] == "done" and res == {"resumed_from": 2, "restarts": 2}
    kept = sorted(n for n in host.jlist() if n.startswith("nm_ckpt_") and n.endswith("_index.json"))
    assert kept == ["nm_ckpt_3_index.json", "nm_ckpt_4_index.json"]   # the two newest stay on disk
    assert all(nm_orders.is_fetched(c["name"]) for c in doc["checkpoints"])


def test_killed_job_restart_skips_finished_orders(tmp_path):
    """Kill the whole job by PID mid-file, start it again: finished orders are not run twice."""
    cfg, host = make_host(tmp_path)
    host.start()
    send(host, 1, cfg, [("echo", {"i": 1}), ("slow", {"s": 3}), ("echo", {"i": 3})])
    wait_for(lambda: "0001-2" in ran(host))
    host.kill(signal.SIGKILL)
    assert index(host, 1) is None
    host.start()
    wait_for(lambda: index(host, 1), timeout=90)
    stop(host)
    runs = ran(host)
    assert runs.count("0001-1") == 1 and runs.count("0001-3") == 1
    assert [x["status"] for x in index(host, 1)["orders"]] == ["done", "done", "done"]


def test_deadline_signal_stops_and_indexes_not_run(tmp_path):
    cfg, host = make_host(tmp_path, **{"job.deadline_margin_minutes": 0})
    host.start()
    send(host, 1, cfg, [("slow", {"s": 1.5}), ("echo", {}), ("echo", {})])
    wait_for(lambda: "0001-1" in ran(host))
    host.jput(nm_orders.deadline_name(1), json.dumps({"deadline_unix": time.time()}))
    assert host.wait(timeout=60) == 0
    doc = index(host, 1)
    assert doc["stop_reason"] == "deadline"
    assert [x["status"] for x in doc["orders"]] == ["done", "not_run", "not_run"]


def test_job_files_never_import_the_kit_or_read_keys():
    """Host code is flat: no kit imports and no key variables."""
    from studygate.infra import gpu_session
    cfg = nm_config.load(common.CONFIG_PATH, test=False)
    for p in HOST + [FIX]:
        assert gpu_session.host_file_problems(p, cfg["host.key_vars"]) == [], p


@pytest.mark.parametrize("n", [1, 2])
def test_upload_seen_by_ctx(tmp_path, n):
    cfg, host = make_host(tmp_path)
    data = os.urandom(5000 * n)
    files = nm_orders.upload_files("ckpt.npz", data, 2048)
    from studygate.host import nm_job
    ctx = nm_job.Ctx(cfg, {"run_id": "r"}, time.time(), out_dir=host.dir)
    for name, b in files[:-1]:
        host.jput(name, b)
        assert ctx.uploaded("ckpt.npz") is None
    host.jput(*files[-1])
    assert ctx.uploaded("ckpt.npz") == data
