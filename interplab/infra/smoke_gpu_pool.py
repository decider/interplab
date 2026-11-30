"""CPU smoke test of the GPU pool (interplab/infra/gpu_pool.py) on real ``nm_job.py serve`` processes.

  INTERPLAB_TEST=1 uv run --frozen python -m interplab.infra.smoke_gpu_pool --work runs/smoke_gpu_pool

No GPU, no API call, no network, no money. Each "GPU" is a local ``nm_job.py serve`` in its own job dir with the toy
handler (interplab/fixtures/pool/nm_pool_toy.py): the same orders files, handshake, atomic result files and
index a rented host uses. A capacity gate stands in for ``launch.py --wait-capacity``, so the workers join at
different times. The run:

  - 40 units, up to 3 GPUs; the 2nd GPU gets capacity 3 s after the start and the 3rd 6 s after it;
  - the 2nd worker's process is killed (SIGKILL by exact PID) once it has finished a unit: its unfinished units go
    back to the queue and other workers finish them, each unit finishing exactly once;
  - every unit has one result file in ``<work>/results/<unit_id>/``, checked against the unit's own content.

Writes ``<work>/smoke_gpu_pool_report.json`` and prints SMOKE OK.
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time

from interplab.common import io as cio
from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from interplab.infra import backends
from interplab.smoke import common

N_UNITS = 40


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


class GatedLocalBackend(backends.LocalBackend):
    """``backends.LocalBackend`` (a real ``nm_job.py serve`` process) that opens only when the capacity gate lets it."""

    def __init__(self, gate, *a, **kw):
        super().__init__(*a, **kw)
        self.gate = gate

    def open(self, run_id, max_minutes):
        self.gate.wait()
        return super().open(run_id, max_minutes)


def wait_for(pred, timeout=120.0, step=0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    raise AssertionError("timed out")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/smoke_gpu_pool")
    a = ap.parse_args(argv)
    common.run_rules()
    work = os.path.abspath(a.work)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    units = os.path.join(work, "units.jsonl")
    with open(units, "w") as fh:
        for i in range(N_UNITS):
            fh.write(json.dumps(dict(unit_id=f"u{i:03d}")) + "\n")
    adapter = TOY.ToyAdapter(minutes=1.0, sleep_s=0.4)
    cfg = adapter.cfg()
    files = adapter.host_files()
    gate = TOY.CapacityGate([0, 3, 9], wait_s=1.0)

    def factory(wid):
        return GatedLocalBackend(gate, cfg, files, os.path.join(work, "sessions"), python=sys.executable,
                                 hourly_usd=2.0)
    pool = GP.Pool(os.path.join(work, "pool"), adapter, factory, max_gpus=3, max_usd=50.0, max_minutes=30,
                   hourly_usd=2.0, batch_minutes=3, min_work_minutes=2, wait_capacity=0.5, give_up_minutes=1.0,
                   tick_s=0.2, open_poll_s=0.2, status_every_s=1.0, net_wait_s=0.1, index_wait_s=10.0)
    out = {}

    def go():
        gate.start()
        out["summary"] = pool.run(units)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    wait_for(lambda: "w02" in pool.workers and pool.workers["w02"].units_done >= 1)
    victim = pool.workers["w02"]
    pid = victim.session.host.pid
    print(f"killing worker w02's host process {pid}")
    victim.session.host.kill()
    t.join(300)
    check(not t.is_alive(), "the pool did not finish")
    s = out["summary"]
    q = pool.queue
    check(s["left"] == 0 and q.counts() == dict(pending=0, claimed=0, done=N_UNITS, failed=0), q.counts())
    ws = pool.workers
    check(victim.reason == "lost", victim.reason)
    check(len([w for w in ws.values() if w.units_done]) >= 2, {k: w.units_done for k, w in ws.items()})
    check(gate.opened[1] >= 3 and gate.opened[0] < gate.opened[1], gate.opened)
    ran = []
    for w in ws.values():
        if w.session is not None:
            p = os.path.join(w.session.host.dir, "ran.log")
            ran += open(p).read().split() if os.path.exists(p) else []
    check(sorted(ran) == [f"u{i:03d}" for i in range(N_UNITS)], "a unit finished twice or not at all")
    for i in range(N_UNITS):
        uid = f"u{i:03d}"
        doc = cio.read_json(os.path.join(pool.work, "results", uid, GP.part_for(uid) + ".json"))
        check(doc["unit_id"] == uid, doc)
    lost = [u for u in q.order if q.st[u]["losses"]]
    check(lost and all(q.st[u]["tries"] == 0 for u in q.order), "the killed worker's units should be lost once, not tried")
    check(os.path.exists(os.path.join(pool.work, "pool_receipt.json")), "no pool receipt")
    st = cio.read_json(os.path.join(pool.work, "pool_status.json"))
    check(st["ended"] and st["units"]["done"] == N_UNITS, st["units"])
    report = dict(units=N_UNITS, workers={k: dict(units=w.units_done, batches=w.batches, reason=w.reason)
                                          for k, w in ws.items()}, capacity_at=gate.opened, requeued=lost,
                  total_usd=s["total_usd"])
    cio.write_json(os.path.join(work, "smoke_gpu_pool_report.json"), report)
    print(json.dumps(report, indent=1))
    print("SMOKE OK")
    return report


if __name__ == "__main__":
    main()
