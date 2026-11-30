"""The GPU work pool (studygate/infra/gpu_pool.py) on emulated hosts: no GPU, no network, no money.

The hosts are ``gpu_pool_toy.ToyHost`` threads: they read orders files like ``nm_job.py``, run the toy handler through
the real ``nm_job.Ctx`` and write each unit's result file as the unit finishes. ``CapacityGate`` stands in for
``launch.py --wait-capacity`` (the k-th launch gets capacity at a set time). The smoke test
(``studygate/infra/smoke_gpu_pool.py``) runs the same flows on real ``nm_job.py serve`` processes.
"""
import json
import os
import threading
import time

import pytest

from studygate.common import io as cio
from studygate.infra import gpu_pool as GP
from studygate.infra import gpu_pool_toy as TOY
from studygate.infra import gpu_transport as GT
from studygate.host import nm_orders
from studygate.infra import backends


def quiet(*a):
    pass


@pytest.fixture(autouse=True)
def no_leftover_hosts():
    """End every emulated host after each test: a host thread left polling would show up in other tests' sleep counts."""
    yield
    for h in list(TOY.ToyBackend.HOSTS.values()):
        h.kill()
    TOY.ToyBackend.HOSTS.clear()


def write_units(path, n, **row):
    with open(path, "w") as fh:
        for i in range(n):
            fh.write(json.dumps(dict(unit_id=f"u{i:03d}", **row)) + "\n")
    return str(path)


class Rig:
    """A pool on toy hosts. ``schedule``: seconds (after the run starts) at which each launch gets capacity."""

    def __init__(self, tmp_path, schedule, *, units=None, n=20, minutes=1.0, sleep_s=0.05, rows=None, **over):
        self.work = str(tmp_path / "work")
        self.units_path = str(tmp_path / "units.jsonl")
        if rows is not None:
            with open(self.units_path, "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        else:
            write_units(self.units_path, n)
        self.adapter = TOY.ToyAdapter(minutes=minutes, sleep_s=sleep_s)
        self.cfg = self.adapter.cfg()
        self.gate = TOY.CapacityGate(schedule, wait_s=0.2)
        self.box = [0]
        root = os.path.join(self.work, "sessions")
        self.backends = []

        def factory(wid):
            b = TOY.ToyBackend(self.cfg, root, self.gate, hourly_usd=2.0, max_minutes=30)
            self.backends.append(b)
            return b
        kw = dict(max_gpus=1, max_usd=100.0, max_minutes=30, hourly_usd=2.0, batch_minutes=5, min_work_minutes=2,
                  wait_capacity=0.05, give_up_minutes=0.05, stall_minutes=10, tick_s=0.02,
                  open_poll_s=0.01, status_every_s=0.1, net_wait_s=0.01, instance_retry_s=0.05, index_wait_s=2,
                  instance_count=lambda: self.box[0] + sum(1 for h in self.my_hosts() if h.alive()), log=quiet)
        kw.update(over)
        self.kw, self.factory = kw, factory
        self.pool = GP.Pool(self.work, self.adapter, factory, **kw)

    def run(self, **kw):
        self.gate.start()
        return self.pool.run(self.units_path)

    def in_thread(self):
        out = {}

        def go():
            try:
                self.gate.start()
                out["summary"] = self.pool.run(self.units_path)
            except GP.Crashed:
                out["crashed"] = True
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t, out

    def hosts(self):
        return list(TOY.ToyBackend.HOSTS.values())

    def my_hosts(self):
        mine = [os.path.join(self.work, "sessions")]
        return [h for h in self.hosts() if h.dir.startswith(mine[0])]

    def runs(self):
        """Every unit completion on every host of this rig, in host order."""
        out = []
        for h in self.my_hosts():
            out += h.unit_runs()
        return out

    def results(self, uid):
        p = os.path.join(self.work, "results", uid, GP.part_for(uid) + ".json")
        return json.load(open(p)) if os.path.exists(p) else None


def wait_for(pred, timeout=20.0, step=0.005):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    raise AssertionError("timed out")


def all_done(rig, n=None):
    c = rig.pool.queue.counts()
    return c["done"] == (n if n is not None else len(rig.pool.queue.units))


# ------------------------------------------------------------------------------------------------ one worker
def test_one_worker_drains_the_queue(tmp_path):
    rig = Rig(tmp_path, [0], n=20)
    out = rig.run()
    c = rig.pool.queue.counts()
    assert c == dict(pending=0, claimed=0, done=20, failed=0) and out["left"] == 0 and out["fatal"] is None
    assert len(rig.pool.workers) == 1 and rig.gate.taken == 1
    w = rig.pool.workers["w01"]
    assert w.units_done == 20 and w.batches == 4 and w.reason == "queue empty" and w.state == "closed"
    for i in range(20):
        r = rig.results(f"u{i:03d}")
        assert r["unit_id"] == f"u{i:03d}"
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(20)]
    # the order's index checked every file against its sha256 (the unit folder is the handshake's result path)
    assert os.path.exists(os.path.join(rig.work, "pool_status.json"))
    wr = cio.read_json(os.path.join(rig.work, "receipts", "w01.json"))
    assert wr["units_done"] == 20 and not wr["cost_unknown"] and wr["cost_usd"] < 0.01
    pr = cio.read_json(os.path.join(rig.work, "pool_receipt.json"))
    assert pr["total_usd"] == pytest.approx(sum(w["cost_usd"] for w in pr["workers"]), abs=1e-3)
    assert pr["units"]["done"] == 20 and not pr["cost_unknown_workers"]


# ------------------------------------------------------------------------------------------------ late workers
def test_second_and_third_worker_join_late_and_share_the_rest(tmp_path):
    rig = Rig(tmp_path, [0, 0.8, 1.5], n=80, sleep_s=0.05, max_gpus=3)
    out = rig.run()
    assert out["left"] == 0 and rig.pool.queue.counts()["done"] == 80
    ws = rig.pool.workers
    assert sorted(ws) == ["w01", "w02", "w03"]
    assert all(w.units_done > 0 for w in ws.values()), {k: w.units_done for k, w in ws.items()}
    assert sum(w.units_done for w in ws.values()) == 80
    assert rig.gate.opened[1] >= 0.8 and rig.gate.opened[2] >= 1.5
    # the worker whose host opened first had the queue to itself, so it did more than the last one to open. Rank by
    # open time, not by name: the three worker threads race to the capacity gate, so w01 can get the last slot
    first, *_, last = sorted(ws.values(), key=lambda w: w.opened_at)
    assert first.units_done > last.units_done, {w.wid: (w.opened_at, w.units_done) for w in ws.values()}
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(80)]   # each unit finished exactly once


# ------------------------------------------------------------------------------------------------ a worker dies
def test_a_worker_that_dies_mid_batch_loses_only_its_unfinished_units(tmp_path):
    rig = Rig(tmp_path, [0, 0.3, 0.6], n=40, max_gpus=2)
    t, out = rig.in_thread()
    wait_for(lambda: rig.my_hosts() and len(rig.my_hosts()[0].unit_runs()) >= 3)
    first = rig.my_hosts()[0]
    first.kill()
    t.join(30)
    assert not t.is_alive() and out["summary"]["left"] == 0
    q = rig.pool.queue
    assert q.counts()["done"] == 40 and q.counts()["failed"] == 0
    lost = [u for u in q.order if q.st[u]["losses"] == 1]
    assert 1 <= len(lost) <= 3, lost                         # the rest of that batch (5 units, at least 3 were done)
    assert all(q.st[u]["tries"] == 0 for u in q.order)       # a lost worker is not the unit's fault
    runs = rig.runs()
    assert sorted(runs) == [f"u{i:03d}" for i in range(40)]  # nothing done twice, nothing missed
    done_by_first = set(first.unit_runs())
    assert all(u not in done_by_first for u in lost)         # the lost ones were redone, once, elsewhere
    victim = next(w for w in rig.pool.workers.values() if w.session is not None and w.session.host is first)
    assert victim.reason == "lost" and victim.state == "closed"
    assert any(e["event"] == "worker_lost" for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")))


# ------------------------------------------------------------------------------------------------ a failing unit
def test_a_unit_that_fails_twice_is_failed_and_reported_not_retried(tmp_path):
    rows = [dict(unit_id=f"u{i:03d}") for i in range(12)]
    rows[3] = dict(unit_id="bad", fail="raise")
    rig = Rig(tmp_path, [0, 0.1], rows=rows, max_gpus=1)
    out = rig.run()
    q = rig.pool.queue
    assert out["left"] == 0 and q.counts() == dict(pending=0, claimed=0, done=11, failed=1)
    assert q.st["bad"]["state"] == "failed" and q.st["bad"]["tries"] == GP.MAX_TRIES
    assert "planted failure" in q.st["bad"]["error"]
    assert [f["unit_id"] for f in q.failed()] == ["bad"]
    # the units after it in the failed batch went back for free, then ran
    assert all(q.st[u]["tries"] == 0 for u in q.order if u != "bad")
    pr = cio.read_json(os.path.join(rig.work, "pool_receipt.json"))
    assert [f["unit_id"] for f in pr["failed_units"]] == ["bad"]
    st = cio.read_json(os.path.join(rig.work, "pool_status.json"))
    assert st["units"]["failed"] == 1 and st["failed_units"][0]["unit_id"] == "bad"


# ------------------------------------------------------------------------------------------------ the money
def test_max_usd_projection_blocks_a_launch(tmp_path):
    # one worker's hard limit is 30 min x 2 USD/h = 1.00; a second would make 2.00 > 1.50
    rig = Rig(tmp_path, [0, 0, 0], n=40, max_usd=1.5, max_gpus=3)
    out = rig.run()
    assert rig.gate.taken == 1 and out["left"] == 0
    st = cio.read_json(os.path.join(rig.work, "pool_status.json"))
    assert st["usd_projected_worst_case"] <= 1.5 + 1e-9


def test_can_launch_says_why_the_budget_blocks(tmp_path):
    rig = Rig(tmp_path, [0], n=40, max_usd=1.5, max_gpus=3)
    rig.pool.start(rig.units_path)
    ok, why, retry = rig.pool.can_launch()
    assert ok and not why
    rig.pool.start_worker()
    ok, why, retry = rig.pool.can_launch()
    assert not ok and "--max-usd 1.50" in why and "2.00" in why and not retry
    rig.pool.crash()   # end the worker thread without touching the toy host's queue
    rig.pool.workers["w01"].thread.join(10)


def test_a_closed_worker_frees_its_reservation_at_its_receipt(tmp_path):
    rig = Rig(tmp_path, [0], n=5, minutes=1.0, min_work_minutes=0)
    rig.run()
    w = rig.pool.workers["w01"]
    assert w.cost_usd() < 0.01 and rig.pool.committed_usd() < 0.01      # receipt (seconds), not the 1.00 hard limit
    assert rig.pool.committed_usd(extra_new=1) == pytest.approx(1.0, abs=0.01)


def test_unknown_cost_counts_at_the_hard_limit(tmp_path):
    rig = Rig(tmp_path, [0], n=5, min_work_minutes=0)
    rig.run()
    w = rig.pool.workers["w01"]
    w.cost = dict(cost_unknown=True, cost_unknown_reason="no price on the receipt")
    assert w.cost_usd() == pytest.approx(1.0)
    pr = rig.pool.write_receipt()
    assert pr["cost_unknown_workers"] == ["w01"] and pr["total_usd"] == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------ max_gpus file
def test_raising_max_gpus_while_running_adds_workers(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=100, sleep_s=0.05, max_gpus=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    assert len(rig.pool.workers) == 1 and rig.gate.taken == 1
    cio.write_json(os.path.join(rig.work, "max_gpus.json"), dict(max_gpus=3))
    t.join(60)
    assert out["summary"]["left"] == 0
    assert len(rig.pool.workers) == 3 and rig.gate.taken == 3
    assert rig.gate.opened[1] > 0.05    # not before the file changed


def test_lowering_max_gpus_retires_the_newest_workers_after_their_batch(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=150, sleep_s=0.05, max_gpus=3)
    t, out = rig.in_thread()
    wait_for(lambda: len([w for w in rig.pool.workers.values() if w.state == "live"]) == 3)
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 6)
    cio.write_json(os.path.join(rig.work, "max_gpus.json"), dict(max_gpus=1))
    t.join(90)
    assert out["summary"]["left"] == 0
    ws = rig.pool.workers
    retired = [w for w in ws.values() if w.reason == "max_gpus lowered"]
    assert len(retired) == 2 and all(w.batch is None for w in retired)
    assert all(w.units_done % 5 == 0 or w.reason != "max_gpus lowered" for w in ws.values())   # whole batches
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(150)]


# ------------------------------------------------------------------------------------------------ restart
def test_a_restart_reattaches_the_live_worker_and_resumes_without_redoing_done_units(tmp_path):
    rig = Rig(tmp_path, [0, 0.2], n=60, sleep_s=0.05, max_gpus=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 8)
    rig.pool.crash()                 # the driver process dies; the emulated instance keeps running
    t.join(10)
    assert out.get("crashed")
    before = rig.pool.queue.counts()["done"]
    assert 8 <= before < 60
    first_hosts = set(TOY.ToyBackend.HOSTS) & {b for b in rig.backends[0].opened}
    assert len(first_hosts) == 1
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    out2 = pool2.run(rig.units_path)
    assert out2["left"] == 0 and pool2.queue.counts()["done"] == 60
    w = pool2.workers["w01"]
    assert w.resumed and w.units_done > 0
    assert len(rig.gate.opened) == 1                    # no second launch: it re-attached
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(60)]   # no done unit was run again
    assert not any(e["event"] == "release" and e.get("kind") == "loss"
                   for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")))


def restart_with_the_host_gone(tmp_path, done_first, n=30, sleep_s=0.05, wait_for_a_late_unit=False):
    """A driver crash, then the host dies, then a new pool finishes the work. Returns (pool2, runs, unrecorded, late):
    every unit completion on every host; the units the dead host finished that the first driver never recorded; and,
    of those, the ones it finished after every thread of that driver had ended."""
    rig = Rig(tmp_path, [0, 0.2], n=n, sleep_s=sleep_s, max_gpus=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= done_first)
    rig.pool.crash()
    t.join(10)
    for w in list(rig.pool.workers.values()):     # a worker thread ends at its next host call: wait for it too, so
        if w.thread is not None:                  # nothing of the first driver can record a unit after this line
            w.thread.join(10)
    q1, host = rig.pool.queue, rig.my_hosts()[0]
    recorded = {u for u in q1.order if q1.st[u]["state"] == "done"}
    at_crash = set(host.unit_runs())
    if wait_for_a_late_unit:          # the emulated host keeps working after the driver dies, as a live instance does
        wait_for(lambda: len(host.unit_runs()) > len(at_crash))
    host.kill()                       # the instance died while the driver was down
    ran = set(host.unit_runs())
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    out2 = pool2.run(rig.units_path)
    assert out2["left"] == 0 and pool2.queue.counts()["done"] == n
    return pool2, rig.runs(), ran - recorded, ran - at_crash


def test_a_restart_with_the_host_gone_gives_its_units_back_and_launches_again(tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    pool2, runs, unrecorded, _ = restart_with_the_host_gone(first, 6)
    # Every unit ran. A unit ran twice only if the dead host had finished it and the driver had not recorded it: that
    # result died with the host. This test asked for "each unit once" and failed about one run in 160 under load,
    # when the host finished a unit between the driver's crash and its own end. The second half forces that case.
    assert sorted(set(runs)) == [f"u{i:03d}" for i in range(30)]
    assert {u for u in runs if runs.count(u) > 1} <= unrecorded and max(runs.count(u) for u in runs) <= 2
    q = pool2.queue
    assert any(q.st[u]["losses"] == 1 for u in q.order)       # the dead worker's claimed units were lost once
    # Forced: slow units and an early crash leave the host most of its first batch (5 units) still to do when the driver
    # is gone, so it is certain to finish one more before it is killed. That unit must run again.
    forced = tmp_path / "forced"
    forced.mkdir()
    pool2, runs, unrecorded, late = restart_with_the_host_gone(forced, 1, n=8, sleep_s=0.2, wait_for_a_late_unit=True)
    assert late and late <= unrecorded
    assert sorted(set(runs)) == [f"u{i:03d}" for i in range(8)] and all(runs.count(u) == 2 for u in late)
    assert {u for u in runs if runs.count(u) > 1} <= unrecorded and max(runs.count(u) for u in runs) == 2


def test_a_rerun_with_more_units_adds_them_and_changes_nothing_else(tmp_path):
    rig = Rig(tmp_path, [0], n=5, min_work_minutes=0)
    rig.run()
    assert rig.pool.queue.counts()["done"] == 5
    write_units(rig.units_path, 8)
    q = GP.UnitQueue(rig.work, lambda row: 1.0)
    assert q.load(rig.units_path) == 3
    assert q.counts() == dict(pending=3, claimed=0, done=5, failed=0)
    assert q.load(rig.units_path) == 0


# ------------------------------------------------------------------------------------------------ the 6-instance limit
def test_no_launch_when_the_account_is_at_six_instances(tmp_path):
    rig = Rig(tmp_path, [0], n=20, give_up_minutes=0.03)
    rig.box[0] = 6
    out = rig.run()
    assert rig.gate.taken == 0 and out["left"] == 20 and not rig.pool.workers
    assert "giving up" in out["why_stopped"]
    ok, why, retry = rig.pool.can_launch()
    assert "giving up" in why or "limit 6" in why


def test_one_slot_left_means_one_launch_at_a_time(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=40, max_gpus=3)
    rig.box[0] = 5                    # 5 live on the account: our first launch makes 6, so no second one
    rig.run()
    assert rig.gate.taken == 1 and rig.pool.queue.counts()["done"] == 40


def test_host_session_refuses_at_six_and_the_worker_waits_for_a_slot(tmp_path):
    rig = Rig(tmp_path, [0], n=10, max_gpus=1, give_up_minutes=1.0, count_ttl_s=0.0)
    seq = iter([5])

    def count():                      # the watcher sees 5; by the time HostSession counts, it is 6, then 5 again
        return next(seq, 6 if time.time() - rig.t0 < 0.4 else 5)
    rig.t0 = time.time()
    rig.pool.instance_count = count
    out = rig.run()
    assert out["left"] == 0 and rig.pool.queue.counts()["done"] == 10
    assert rig.gate.opened[0] >= 0.3          # it waited for the count to drop


def test_the_cli_check_uses_the_real_limit_constant():
    assert GT.MAX_INSTANCES == 6
    with pytest.raises(GT.InstanceLimit):
        GT.check_instance_limit(lambda: 6, GT.MAX_INSTANCES, log=quiet)


# ------------------------------------------------------------------------------------------------ not worth a boot
def test_the_first_gpu_always_launches_and_min_work_gates_only_extra_gpus(tmp_path):
    # 5 min of work, threshold 20: the first GPU still launches and finishes it; no second one is worth a boot
    rig = Rig(tmp_path, [0, 0, 0], n=5, minutes=1.0, min_work_minutes=20, max_gpus=3)
    out = rig.run()
    assert rig.gate.taken == 1 and out["left"] == 0 and rig.pool.queue.counts()["done"] == 5
    assert "not worth another boot" in rig.pool.launch_note or rig.pool.launch_note == "no unclaimed work"


def test_work_above_the_threshold_launches_extra_gpus(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=60, minutes=1.0, min_work_minutes=20, max_gpus=3, batch_minutes=5,
              sleep_s=0.1)
    rig.run()
    assert rig.gate.taken >= 2 and rig.pool.queue.counts()["done"] == 60


def test_an_extra_boot_is_judged_by_the_work_left_after_one_batch_per_booting_gpu(tmp_path):
    rig = Rig(tmp_path, [0], n=40, minutes=1.0, min_work_minutes=25, batch_minutes=5, max_gpus=3)
    rig.pool.start(rig.units_path)
    assert rig.pool.worth_launch() == (True, "")                  # nothing up: the first GPU always launches
    w = GP.Worker(rig.pool, "w09")
    rig.pool.workers["w09"] = w
    w.state = "live"
    assert rig.pool.worth_launch() == (True, "")                  # 40 min unclaimed, above 25
    w.state = "launching"
    rig.pool.workers["w10"] = w2 = GP.Worker(rig.pool, "w10")
    w2.state = "launching"
    ok, why = rig.pool.worth_launch()                             # 40 - 2 x 5 = 30 > 25
    assert ok
    rig.pool.min_work_minutes = 31
    ok, why = rig.pool.worth_launch()
    assert not ok and "2 booting x 5 min batch" in why
    w.state = w2.state = "closed"


# ------------------------------------------------------------------------------------------------ stall rule
def test_a_stalled_worker_gets_its_stacks_dumped_its_batch_back_and_is_closed(tmp_path):
    rows = [dict(unit_id=f"u{i:03d}") for i in range(10)]
    rows[1] = dict(unit_id="hang", fail="hang")
    rig = Rig(tmp_path, [0, 0.05, 0.1, 0.15], rows=rows, minutes=0.01, batch_minutes=0.05, min_work_minutes=0,
              max_gpus=1, stall_minutes=0.02)
    out = rig.run()
    q = rig.pool.queue
    assert out["left"] == 0
    assert q.st["hang"]["state"] == "failed" and q.st["hang"]["tries"] == 2 and "stalled" in q.st["hang"]["error"]
    assert q.counts()["done"] == 9
    stalled = [w for w in rig.pool.workers.values() if w.reason == "stalled"]
    assert len(stalled) == 2
    for w in stalled:
        dumps = [f for f in os.listdir(w.dir) if f.startswith("stall_")]
        assert dumps, w.dir
        text = open(os.path.join(w.dir, dumps[0])).read()
        assert "no unit finished" in text and "pool threads" in text and "Thread" in text
    assert any(e["event"] == "worker_stalled" for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")))


def test_the_stall_limit_is_at_least_one_and_a_half_times_the_longest_unit():
    pool = GP.Pool.__new__(GP.Pool)
    pool.stall_minutes = 10.0
    assert pool.stall_seconds([2.0, 3.0]) == 600.0
    assert pool.stall_seconds([20.0, 3.0]) == 1800.0
    assert pool.stall_seconds([]) == 600.0


# ------------------------------------------------------------------------------------------------ stop
def test_stop_finishes_current_batches_and_launches_nothing_new(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=200, sleep_s=0.05, max_gpus=2)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    open(os.path.join(rig.work, "STOP"), "w").write("x")
    t.join(30)
    assert not t.is_alive()
    c = rig.pool.queue.counts()
    assert c["claimed"] == 0 and 5 <= c["done"] < 200 and c["pending"] == 200 - c["done"]
    assert all(w.state == "closed" for w in rig.pool.workers.values())
    assert rig.gate.taken <= 2


def closed_at(rig, wid="w01"):
    """When the worker's close finished (its last worker.json write)."""
    return cio.read_json(os.path.join(rig.work, "workers", wid, "worker.json"))["updated"]


def test_cancel_mid_batch_cuts_the_running_order_keeps_finished_units_and_closes_in_the_grace(tmp_path):
    """A health cancel once stopped new claims while the order on the host ran on for 14 minutes. A cancel must
    send the host the cut file, keep what finished, put the rest back at no cost and close the host at once."""
    rig = Rig(tmp_path, [0], n=40, sleep_s=0.1, batch_minutes=40, hold=True, cancel_grace_s=5)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 3)
    t0 = time.time()
    rig.pool.cancel("health check failed: cut_share_excess = 0.4 > max 0.2 after 3 units")
    wait_for(lambda: rig.pool.workers["w01"].state == "closed", timeout=10)
    took = time.time() - t0
    t.join(10)
    assert not t.is_alive()
    host = rig.my_hosts()[0]
    w = rig.pool.workers["w01"]
    assert w.reason == "cancelled" and not w.cut_overdue and w.batches == 1
    assert nm_orders.CUT_NAME in host.jlist()                      # the cut went to the running order
    assert w.hs is not None and nm_orders.CUT_NAME in w.hs.sent
    assert took < rig.pool.cancel_grace_s + 2, took                # closed well inside the grace, not at the deadline
    assert rig.backends[0].closed == [w.session.info["run_id"]]   # the host was closed (the toy kills it)
    q = rig.pool.queue
    c = q.counts()
    done = {u for u in q.order if q.st[u]["state"] == "done"}
    assert set(host.unit_runs()) == done and 3 <= len(done) < 40   # every unit the host finished was kept
    assert all(rig.results(u)["unit_id"] == u for u in done)
    assert c["claimed"] == 0 and c["failed"] == 0 and c["pending"] == 40 - len(done)
    assert all(q.st[u]["tries"] == 0 and q.st[u]["losses"] == 0 for u in q.order)   # put back at no cost
    assert os.path.exists(os.path.join(rig.work, "STOP")) and os.path.exists(os.path.join(rig.work, "CANCEL"))
    ev = [e["event"] for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl"))]
    assert "cancel" in ev and "worker_cut" in ev
    assert rig.gate.taken == 1 and out["summary"]["left"] == 40 - len(done)
    assert cio.read_json(os.path.join(rig.work, "pool_status.json"))["cancelling"] is True


def test_a_host_that_does_not_end_a_cut_order_is_terminated_after_the_grace(tmp_path, monkeypatch):
    rows = [dict(unit_id="u000", sleep_s=0.02), dict(unit_id="slow", sleep_s=3.0), dict(unit_id="u002")]
    rig = Rig(tmp_path, [0], rows=rows, batch_minutes=40, hold=True, cancel_grace_s=0.3)
    terminated = []
    monkeypatch.setattr(GP.Worker, "_terminate_now", lambda self: terminated.append(self.wid))
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.state_of("u000") == "done")
    t0 = time.time()
    rig.pool.cancel("spend cap")
    wait_for(lambda: rig.pool.workers["w01"].state == "closed", timeout=10)
    t.join(10)
    w = rig.pool.workers["w01"]
    assert w.reason == "cancelled" and w.cut_overdue and terminated == ["w01"]
    assert time.time() - t0 < 6                                   # the toy's kill waits for the slow sleep to end
    q = rig.pool.queue
    assert q.state_of("u000") == "done" and q.state_of("slow") == "pending" and q.state_of("u002") == "pending"
    assert q.st["slow"]["tries"] == 0 and "slow" not in rig.my_hosts()[0].unit_runs()


def test_cancel_while_idle_in_hold_mode_closes_the_worker_without_a_cut(tmp_path):
    rig = Rig(tmp_path, [0], n=3, hold=True, hold_idle_minutes=5, cancel_grace_s=5)
    t, out = rig.in_thread()
    wait_for(lambda: all_done(rig, 3))
    rig.pool.cancel("done early")
    t.join(10)
    assert not t.is_alive()
    w = rig.pool.workers["w01"]
    # The close is the same either way, the label is not: a cancel that lands after the worker's own stop check and
    # before its hold check closes it as "queue empty". This test asked for "stop file" only and failed about one run
    # in a hundred (2 of 220 by itself). The second half forces that case.
    assert w.state == "closed" and w.reason in ("stop file", "queue empty") and nm_orders.CUT_NAME not in w.hs.sent
    late = tmp_path / "late"
    late.mkdir()
    rig = Rig(late, [0], n=3, hold=True, hold_idle_minutes=5, cancel_grace_s=5)
    claim, fired = rig.pool._claim_once, []

    def claim_then_cancel(w):
        why, ids = claim(w)
        if why == "queue empty" and not fired and all_done(rig, 3):
            fired.append(1)
            rig.pool.cancel("lands between the two checks")
        return why, ids
    rig.pool._claim_once = claim_then_cancel
    t, out = rig.in_thread()
    t.join(20)
    assert fired and not t.is_alive()
    w = rig.pool.workers["w01"]
    assert w.state == "closed" and w.reason == "queue empty" and nm_orders.CUT_NAME not in w.hs.sent


def test_cli_cancel_writes_stop_and_cancel(tmp_path, capsys):
    work = tmp_path / "w"
    work.mkdir()
    GP.main(["cancel", "--work", str(work)])
    assert (work / "STOP").exists() and (work / "CANCEL").exists()
    assert "CANCEL written" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ the pieces
def test_queue_claim_respects_batch_size_and_time_left(tmp_path):
    q = GP.UnitQueue(str(tmp_path), lambda row: row.get("m", 1.0))
    with open(tmp_path / "u.jsonl", "w") as fh:
        for i, m in enumerate([4, 4, 4, 4, 2, 2]):
            fh.write(json.dumps(dict(unit_id=f"u{i}", m=m)) + "\n")
    q.load(str(tmp_path / "u.jsonl"))
    assert q.claim("w1", "b1", 10, 100) == ["u0", "u1", "u2"]            # 4+4 < 10, +4 = 12 <= 15 (stretch 1.5)
    assert q.claim("w2", "b2", 10, 3) == ["u4"]                          # only 2-minute units fit 3 min: one of them
    assert q.claim("w3", "b3", 10, 1) == []                              # nothing fits one minute
    assert q.claim("w3", "b3", 10, 100) == ["u3", "u5"]
    assert q.counts() == dict(pending=0, claimed=6, done=0, failed=0)


def test_queue_release_counts_tries_and_losses_separately(tmp_path):
    q = GP.UnitQueue(str(tmp_path), lambda row: 1.0)
    write_units(tmp_path / "u.jsonl", 3)
    q.load(str(tmp_path / "u.jsonl"))
    for k in range(GP.MAX_LOSSES - 1):
        q.claim("w", f"b{k}", 5, 100)
        assert q.release(["u000", "u001", "u002"], "loss") == []
    assert q.st["u000"]["losses"] == GP.MAX_LOSSES - 1 and q.st["u000"]["tries"] == 0
    q.claim("w", "bx", 5, 100)
    q.release(["u000"], "blame")
    q.claim("w", "by", 5, 100)
    assert q.release(["u000"], "blame") == ["u000"]                     # second failed try: failed
    assert q.release(["u000"], "loss") == []                            # not claimed any more: untouched
    assert q.release(["u001"], "loss") == ["u001"]                      # its third loss: failed
    assert q.counts()["failed"] == 2 and q.counts()["claimed"] == 1


def test_queue_survives_a_reload_and_rejects_bad_ids(tmp_path):
    q = GP.UnitQueue(str(tmp_path), lambda row: 1.0)
    write_units(tmp_path / "u.jsonl", 3)
    q.load(str(tmp_path / "u.jsonl"))
    q.claim("w", "b", 5, 100)
    q.done("u000", dict(f=1), worker="w")
    q2 = GP.UnitQueue(str(tmp_path), lambda row: 1.0)
    q2.load()
    assert q2.counts() == dict(pending=0, claimed=2, done=1, failed=0)
    assert q2.st["u001"]["worker"] == "w"
    with open(tmp_path / "bad.jsonl", "w") as fh:
        fh.write(json.dumps(dict(unit_id="../x")) + "\n")
    with pytest.raises(SystemExit):
        GP.UnitQueue(str(tmp_path / "other"), lambda row: 1.0).load(str(tmp_path / "bad.jsonl"))
    with open(tmp_path / "dup.jsonl", "w") as fh:
        fh.write(json.dumps(dict(unit_id="a")) + "\n" + json.dumps(dict(unit_id="a")) + "\n")
    with pytest.raises(SystemExit):
        GP.UnitQueue(str(tmp_path / "other2"), lambda row: 1.0).load(str(tmp_path / "dup.jsonl"))


def test_part_for_is_safe_and_unique():
    assert GP.part_for("u1") == "uu1" and GP.part_for("a-b") == "ua-b"
    a, b = GP.part_for("a_b"), GP.part_for("a.b")
    assert a != b and GP.PART_RE.match(a) and GP.PART_RE.match(b)
    nm_orders.result_name("pool_toy", "0001-1", a, "json")   # a valid result name


def test_pool_handshake_replaces_a_fetched_file_that_does_not_match_the_index(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    host = TOY.ToyHost.__new__(TOY.ToyHost)
    host.dir = str(job)
    host.jlist = lambda: sorted(os.listdir(job))
    host.jget = lambda name, binary=False: open(job / name, "rb").read()
    name = nm_orders.result_name("pool_toy", "0001-1", "uu1", "json")
    data = b'{"ok":true}'
    nm_orders.atomic_write(str(job / name), data)
    doc = nm_orders.make_index(1, [dict(order_id="0001-1", kind="pool_toy", status="done", seconds=1, restarts=0,
                                        results=[name])],
                               [dict(name=name, order_id="0001-1", kind="pool_toy",
                                     sha256=nm_orders.sha256_bytes(data), bytes=len(data))], "h", "r", "k")
    nm_orders.atomic_json(str(job / nm_orders.index_name(1)), doc)
    hs = GP.PoolHandshake(host, str(tmp_path / "hs"))
    dest = str(tmp_path / "results" / "u1" / "uu1.json")
    os.makedirs(os.path.dirname(dest))
    hs.dest[name] = dest
    nm_orders.atomic_write(dest, b'{"ok":false}')               # a bad copy fetched before the index
    hs.poll()
    assert open(dest, "rb").read() == data
    assert not os.path.exists(os.path.join(hs.results_dir, name))   # it went to the unit's folder only


# ------------------------------------------------------------------------------------------------ status and CLI
def test_status_file_has_counts_workers_rate_eta_and_usd(tmp_path):
    rig = Rig(tmp_path, [0], n=60, sleep_s=0.05, max_gpus=1, rate_window_s=30)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 10)
    st = rig.pool.status()
    t.join(60)
    assert st["units"]["done"] >= 10 and st["units_total"] == 60 and st["max_gpus"] == 1
    assert st["workers_live"] == 1 and st["workers"][0]["type"] in (None, "toy") and st["workers"][0]["units_done"] > 0
    assert st["rate_units_per_min"] > 0 and st["eta_min"] is not None and st["eta_min"] > 0
    assert 0 < st["usd_projected_worst_case"] <= 1.0 + 1e-9 and st["usd_so_far"] is not None
    assert st["max_usd"] == 100.0 and st["updated_utc"].endswith("Z")
    final = cio.read_json(os.path.join(rig.work, "pool_status.json"))
    assert final["ended"] and final["units"]["done"] == 60


def test_status_is_rewritten_at_least_once_a_minute_even_when_nothing_happens(tmp_path):
    rig = Rig(tmp_path, [0], n=5, status_every_s=300.0)
    rig.pool.start(rig.units_path)
    path = os.path.join(rig.work, "pool_status.json")
    rig.pool.write_status()
    assert os.path.exists(path)
    os.remove(path)
    rig.pool.write_status()                       # too soon: status_every_s is long but the cap is 55 s
    assert not os.path.exists(path)
    rig.pool._status_at -= 61                     # a minute has passed
    rig.pool.write_status()
    assert os.path.exists(path)


def test_cli_status_stop_and_set_max_gpus(tmp_path, capsys):
    rig = Rig(tmp_path, [0], n=10, min_work_minutes=0)
    rig.run()
    GP.main(["status", "--work", rig.work])
    out = capsys.readouterr().out
    assert "10 done" in out and "max_gpus" in out and "w01" in out
    GP.main(["set-max-gpus", "--work", rig.work, "4"])
    assert cio.read_json(os.path.join(rig.work, "max_gpus.json")) == dict(max_gpus=4)
    GP.main(["stop", "--work", rig.work])
    assert os.path.exists(os.path.join(rig.work, "STOP"))


def test_cli_run_with_the_local_backend_needs_no_flag_but_lambda_needs_allow_launch(tmp_path):
    base = ["run", "--work", str(tmp_path / "w"), "--units", write_units(tmp_path / "u.jsonl", 3),
            "--adapter", "studygate.infra.gpu_pool_toy:ToyAdapter", "--max-gpus", "2", "--max-usd", "5",
            "--max-minutes", "30", "--hourly-usd", "2"]
    with pytest.raises(SystemExit, match="--experimental"):
        GP.main(base)                                   # lambda is the default backend
    with pytest.raises(SystemExit, match="--experimental"):
        GP.main(base + ["--allow-launch", "--wait-capacity", "180"])
    with pytest.raises(SystemExit, match="--allow-launch"):
        GP.main(base + ["--experimental", "--wait-capacity", "180"])
    with pytest.raises(SystemExit, match="--wait-capacity"):
        GP.main(base + ["--experimental", "--allow-launch"])
    with pytest.raises(SystemExit, match="above --max-usd"):
        GP.main(["run", "--work", str(tmp_path / "w2"), "--units", str(tmp_path / "u.jsonl"), "--adapter",
                 "studygate.infra.gpu_pool_toy:ToyAdapter", "--max-gpus", "1", "--max-usd", "0.5", "--max-minutes", "30",
                 "--hourly-usd", "2", "--backend", "local"])
    assert not os.path.exists(tmp_path / "w" / "sessions")      # nothing was started


def test_parse_types_and_adapter_options():
    assert GP.parse_types(["gpu_a:1.99", "gpu_b:3.29", "gpu_c"]) == (["gpu_a", "gpu_b", "gpu_c"], 3.29)
    assert GP.parse_types([], 2.0) == ([], 2.0)
    assert GP.parse_options(["minutes=2", "name=x", "flag=true"]) == dict(minutes=2, name="x", flag=True)
    a = GP.load_adapter("studygate.infra.gpu_pool_toy:ToyAdapter", dict(minutes=2))
    assert a.unit_minutes(dict(unit_id="a")) == 2.0
    with pytest.raises(SystemExit):
        GP.load_adapter("nocolon")


def test_the_adapter_check_names_what_is_missing():
    class Bad:
        kind = "x"
    with pytest.raises(SystemExit, match="cfg"):
        GP.check_adapter(Bad())

    class BadKind(TOY.ToyAdapter):
        kind = "Bad-Kind"
    with pytest.raises(SystemExit, match="order kind"):
        GP.check_adapter(BadKind())
    GP.check_adapter(TOY.ToyAdapter())


def test_make_order_accepts_a_pair_or_a_dict():
    class A(TOY.ToyAdapter):
        def make_order(self, units):
            return ("pool_toy", dict(units=[]))
    assert GP.order_of(A(), []) == ("pool_toy", dict(units=[]))
    assert GP.order_of(TOY.ToyAdapter(), [dict(unit_id="a")])[0] == "pool_toy"


def test_shared_host_restart_helpers_is_the_one_copy():
    from studygate.infra import shared_host as SH
    assert SH.restart_helpers is not None and "restart_helpers" in open(SH.__file__).read().split(
        "def reattach")[1].split("def stop")[0]


# ------------------------------------------------------------------------------------------------ deadline-aware reservation
def test_default_reservation_is_unchanged_without_a_deadline(tmp_path):
    rig = Rig(tmp_path, [0], n=40, max_usd=1.5, max_gpus=3)
    rig.pool.start(rig.units_path)
    assert rig.pool.new_worker_minutes() == 30 and rig.pool.committed_usd(extra_new=1) == pytest.approx(1.0)
    assert rig.pool.read_max_usd() == 1.5          # no max_usd.json: nothing changes


def test_a_new_worker_is_costed_to_the_pool_deadline_plus_boot(tmp_path):
    rig = Rig(tmp_path, [0], n=40, max_usd=1.5, max_gpus=3, deadline_unix=time.time() + 600, boot_minutes=5)
    rig.pool.start(rig.units_path)
    assert 14.8 < rig.pool.new_worker_minutes() <= 15.0           # 10 min left + 5 boot, under the 30 min limit
    assert rig.pool.committed_usd(extra_new=1) == pytest.approx(0.5, abs=0.01)
    rig.pool.deadline_unix = time.time() - 10
    assert rig.pool.new_worker_minutes() == 5.0                    # past the deadline: boot only
    rig.pool.deadline_unix = time.time() + 99999
    assert rig.pool.new_worker_minutes() == 30                      # never above max_minutes


def test_a_second_gpu_fits_under_the_cap_once_the_deadline_is_near(tmp_path):
    rig = Rig(tmp_path, [0, 0], n=40, max_usd=1.5, max_gpus=3, deadline_unix=time.time() + 600)
    rig.pool.start(rig.units_path)
    rig.pool.start_worker()
    ok, why, _ = rig.pool.can_launch()
    assert ok, why        # 1.00 committed + 10 min x 2 USD/h = 1.33 <= 1.5 (was refused at 2.00 without the deadline)
    rig.pool.crash()
    rig.pool.workers["w01"].thread.join(10)


def test_set_max_usd_raises_a_running_pools_cap_by_the_amount_given(tmp_path):
    rig = Rig(tmp_path, [0, 0], n=40, max_usd=1.5, max_gpus=3)
    rig.pool.start(rig.units_path)
    rig.pool.start_worker()
    ok, why, _ = rig.pool.can_launch()
    assert not ok and "--max-usd 1.50" in why
    GP.main(["set-max-usd", "--work", rig.work, "1.0"])
    assert cio.read_json(os.path.join(rig.work, "max_usd.json")) == dict(add_usd=1.0)
    assert rig.pool.read_max_usd() == 2.5
    ok, why, _ = rig.pool.can_launch()
    assert ok, why
    GP.main(["set-max-usd", "--work", rig.work, "1.0"])           # the same amount again: still 1.5 + 1.0, not 3.5
    assert rig.pool.read_max_usd() == 2.5
    with pytest.raises(SystemExit):
        GP.main(["set-max-usd", "--work", rig.work, "-1"])
    rig.pool.crash()
    rig.pool.workers["w01"].thread.join(10)


# ------------------------------------------------------------------------------------------------ re-attach, one order
def one_batch_rig(tmp_path, n=30):
    # a batch of all n units: 0.5 min each, batch cap 15 min
    return Rig(tmp_path, [0, 0.2], n=n, minutes=0.5, sleep_s=0.05, max_gpus=1, batch_minutes=15)



def test_a_crash_mid_batch_then_reattach_sends_no_second_order(tmp_path):
    rig = one_batch_rig(tmp_path)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    rig.pool.crash()
    t.join(10)
    assert rig.pool.queue.counts()["done"] < 30
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    out2 = pool2.run(rig.units_path)
    assert out2["left"] == 0 and pool2.queue.counts()["done"] == 30
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(30)]       # every unit ran exactly once
    assert len(rig.gate.opened) == 1
    sent = [e for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")) if e["event"] == "claim"]
    assert len(sent) == 1                                               # one batch, one claim, one order


def test_units_put_back_by_a_crash_path_are_adopted_not_sent_again(tmp_path):
    """A failure seen once: the batch's units were pending at re-attach, so a new order for the same units was sent."""
    rig = one_batch_rig(tmp_path)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    rig.pool.crash()
    t.join(10)
    q = rig.pool.queue
    q.release(q.claimed_by("w01"), "loss", "worker ended: error")      # what the old crash path did
    assert q.counts()["claimed"] == 0 and q.counts()["pending"] > 0
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    out2 = pool2.run(rig.units_path)
    assert out2["left"] == 0 and pool2.queue.counts()["done"] == 30
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(30)]
    claims = [e for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")) if e["event"] == "claim"]
    assert len(claims) == 1
    assert any(e["event"] == "adopt" for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")))


def test_a_full_disk_while_fetching_keeps_the_batch_and_a_rerun_finishes_it(tmp_path, monkeypatch):
    rig = one_batch_rig(tmp_path)
    real = nm_orders.atomic_write
    state = dict(full=False)

    def write(path, data, *a, **kw):
        if state["full"] and os.sep + "results" + os.sep in str(path):
            raise OSError(28, "No space left on device")
        return real(path, data, *a, **kw)
    monkeypatch.setattr(nm_orders, "atomic_write", write)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    state["full"] = True
    wait_for(lambda: rig.pool.workers["w01"].keep_batch)
    wait_for(lambda: rig.pool.workers["w01"].state == "failed")
    rig.pool.crash()
    t.join(10)
    q = rig.pool.queue
    assert len(q.claimed_by("w01")) > 0                    # nothing was given back
    assert not any(e["event"] == "release" for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")))
    assert any(h.alive() for h in rig.my_hosts())          # the host was not closed
    state["full"] = False                                  # space is back
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    out2 = pool2.run(rig.units_path)
    assert out2["left"] == 0 and pool2.queue.counts()["done"] == 30
    assert sorted(rig.runs()) == [f"u{i:03d}" for i in range(30)]
    assert len(rig.gate.opened) == 1
    claims = [e for e in cio.read_jsonl(os.path.join(rig.work, "queue_events.jsonl")) if e["event"] == "claim"]
    assert len(claims) == 1


def test_a_transport_error_after_the_order_is_sent_still_releases_and_closes(tmp_path, monkeypatch):
    """Only disk errors keep the batch; a ConnectionError (an OSError too) ends the worker as before."""
    rig = one_batch_rig(tmp_path)
    real = nm_orders.atomic_write
    state = dict(bad=False)

    def write(path, data, *a, **kw):
        if state["bad"] and os.sep + "results" + os.sep in str(path):
            raise ConnectionError("connection reset")
        return real(path, data, *a, **kw)
    monkeypatch.setattr(nm_orders, "atomic_write", write)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    state["bad"] = True
    wait_for(lambda: rig.pool.workers["w01"].state in ("closed", "failed"))
    w = rig.pool.workers["w01"]
    assert not w.keep_batch and w.error and "ConnectionError" in w.error
    assert w.closed_ok                                     # the host was closed
    assert rig.pool.queue.claimed_by("w01") == []          # units were given back
    rig.pool.crash()
    t.join(10)


def test_a_disk_error_is_not_retried_but_a_transport_error_is(tmp_path):
    rig = one_batch_rig(tmp_path)
    w = GP.Worker(rig.pool, "w09")
    calls = dict(disk=0, net=0)

    def disk():
        calls["disk"] += 1
        raise OSError(28, "No space left on device")

    def flaky():
        calls["net"] += 1
        if calls["net"] < 3:
            raise ConnectionError("reset")
        return "ok"
    with pytest.raises(OSError):
        w.net(disk)
    assert calls["disk"] == 1
    assert w.net(flaky) == "ok" and calls["net"] == 3
    assert GP.is_disk_error(OSError(errno := 28, "x")) and not GP.is_disk_error(ConnectionError("x"))
    DiskLow = type("DiskLow", (RuntimeError,), {})
    assert GP.is_disk_error(DiskLow("low"))


def test_before_order_hook_runs_once_per_batch_before_the_order_and_changes_nothing_stored(tmp_path):
    """The optional ``before_order(hs, units)`` hook: called once per sent batch with the worker handshake and the unit rows."""
    rig = Rig(tmp_path, [0.0], n=6)
    seen = []

    def hook(hs, units):
        seen.append((hs is not None, [u["unit_id"] for u in units]))
        for u in units:
            u["marked_in_memory"] = True
    rig.adapter.before_order = hook
    rig.run()
    assert seen and all(ok for ok, _ in seen)
    assert sorted(i for _, ids in seen for i in ids) == [f"u{i:03d}" for i in range(6)]       # every unit seen once
    assert all(len(set(ids)) == len(ids) for _, ids in seen)
    assert not any("marked_in_memory" in json.dumps(r) for r in open(rig.units_path).read().splitlines())


# ------------------------------------------------------------------------------------------------ repeated refusal
class RefusingBackend(TOY.ToyBackend):
    """Every launch is refused with one fixed reason (a warm host with older host files than the run folder)."""
    calls = []

    def open(self, run_id, max_minutes):
        self.calls.append(run_id)
        raise backends.LaunchRefused("pre-launch check: host files differ from the run folder")


def test_three_identical_launch_refusals_stop_the_pool_instead_of_booting_workers_in_a_loop(tmp_path):
    RefusingBackend.calls = []
    rig = Rig(tmp_path, [0], n=6, give_up_minutes=5.0)
    rig.pool.backend_factory = lambda wid: RefusingBackend(rig.cfg, os.path.join(rig.work, "sessions"), rig.gate)
    out = rig.run()
    assert len(RefusingBackend.calls) == 3 and out["fatal"] and "3 launches in a row" in out["fatal"]
    assert "host files differ" in out["fatal"] and out["left"] == 6


def test_refusals_with_different_reasons_do_not_trip_the_guard(tmp_path):
    rig = Rig(tmp_path, [0], n=2)
    e = [backends.LaunchRefused(f"reason {i}") for i in range(5)]
    assert [rig.pool.refused_by_launch(x, str(x)) for x in e] == [False] * 5
    same = backends.LaunchRefused("same")
    assert [rig.pool.refused_by_launch(same, "same") for _ in range(3)] == [False, False, True]
    assert not rig.pool.refused_by_launch(RuntimeError("same"), "same")

# ------------------------------------------------------------------------------------------------ skipped units
def test_a_skipped_pending_unit_leaves_the_queue_and_no_worker_claims_it(tmp_path):
    rig = Rig(tmp_path, [0], n=6)
    q = rig.pool.queue
    q.load(rig.units_path)
    uid = q.order[2]
    assert q.skip([uid, "no-such-unit"], "unclosed final thinking") == [uid]
    assert q.state_of(uid) == "skipped" and uid not in q.unfinished()
    out = rig.run()
    c = q.counts()
    assert c == dict(pending=0, claimed=0, done=5, failed=0) and out["left"] == 0 and out["fatal"] is None
    assert rig.results(uid) is None and q.state_of(uid) == "skipped"
    ev = [json.loads(x) for x in open(q.events_path)]
    assert [e["unit_id"] for e in ev if e["event"] == "skip"] == [uid]


def test_skip_leaves_claimed_done_and_failed_units_alone(tmp_path):
    rig = Rig(tmp_path, [0], n=4)
    q = rig.pool.queue
    q.load(rig.units_path)
    a, b, c, d = q.order
    q.done(b, [], "w01")
    q.st[c]["state"] = "claimed"
    q.st[d]["state"] = "failed"
    assert q.skip([a, b, c, d], "x") == [a]
    assert [q.state_of(u) for u in (a, b, c, d)] == ["skipped", "done", "claimed", "failed"]


def test_the_types_named_on_the_command_line_reach_the_launch_without_the_environment(tmp_path, monkeypatch):
    """`run --gpu-types` names the launch's types in place of the config's list. They travel to the backend as an
    argument: the process environment is not written, so nothing is left behind for a later launch to pick up."""
    import argparse
    monkeypatch.delenv("STUDYGATE_LAUNCH_TYPES", raising=False)
    monkeypatch.setenv("STUDYGATE_GPU_BOARD", "off")
    ap = argparse.ArgumentParser()
    GP.run_args(ap)
    a = ap.parse_args(["--work", str(tmp_path / "w"), "--units", write_units(tmp_path / "u.jsonl", 2), "--adapter",
                       "studygate.infra.gpu_pool_toy:ToyAdapter", "--max-gpus", "1", "--max-usd", "5", "--max-minutes", "30",
                       "--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "1",
                       "--gpu-types", "gpu_a:1.5", "gpu_b:2"])
    pool = GP.build_pool(a)
    backend = pool.backend_factory("w01")
    assert backend.types == ["gpu_a", "gpu_b"] and backend.launch_types({}) == ["gpu_a", "gpu_b"]
    assert backend.launch_types({"STUDYGATE_LAUNCH_TYPES": "gpu_b"}) == ["gpu_b"]
    assert "STUDYGATE_LAUNCH_TYPES" not in os.environ
    assert not os.path.exists(tmp_path / "w" / "sessions")      # building the pool starts nothing
