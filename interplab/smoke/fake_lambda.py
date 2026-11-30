"""Lambda-like fakes for tests of the shared GPU and API layer (tests only; never used for a launch).

A live run once hit three bugs in paths the local backend never takes: Jupyter answering minutes after the
instance is "active", ``local_dirs()`` returning two directories where poll() wanted one, and host
tensors on the CPU. This backend runs the local host (``nm_job.py serve`` in a job dir, the tiny model) behind the
Lambda session's shape:

- ``session_info(run_id)`` before the launch, ``attach`` from the saved info after a restart (as a real backend does);
- the transport raises ``RuntimeError("Jupyter not reachable yet")`` for its first ``unreachable_polls`` calls;
- ``local_dirs()`` returns ``[early, out]``, two directories, and a side fetcher copies about half of the host's
  result files into ``early/`` as Lambda's side fetcher does, so poll() takes some results from there;
- ``hourly_usd`` and a receipt-like cost at close.

``FakeOrdersBackend`` is the same session shape over a model-free host (``FakeOrdersHost``): it answers every orders
file with one small JSON result per order and an index, in a thread, so pool tests need no torch.
The Messages API fake is ``interplab.common.llm.MockClient``.
"""
import os
import shutil
import time

from interplab.host import nm_orders
from interplab.infra import backends

UNREACHABLE_POLLS = 3


class FlakyTransport:
    def __init__(self, host, fail_first, early):
        self.h, self.left, self.early = host, int(fail_first), early

    def _gate(self):
        if self.left > 0:
            self.left -= 1
            raise RuntimeError("Jupyter not reachable yet")

    def _side_fetch(self, names):
        for i, n in enumerate(sorted(names)):   # half the results land early, as the side fetcher does
            if nm_orders.is_fetched(n) and nm_orders.parse_result_name(n) and i % 2 == 0:
                src, dst = os.path.join(self.h.dir, n), os.path.join(self.early, n)
                if not os.path.exists(dst) and os.path.exists(src):
                    shutil.copy(src, dst + ".part")
                    os.replace(dst + ".part", dst)

    def jlist(self):
        self._gate()
        names = self.h.jlist()
        self._side_fetch(names)
        return names

    def jget(self, name, binary=False):
        self._gate()
        return self.h.jget(name, binary=binary)

    def jput(self, name, data):
        self._gate()
        return self.h.jput(name, data)


class FakeLambdaSession(backends.LocalSession):
    def __init__(self, host, info, fail_first):
        super().__init__(host, info)
        self.early, self.out = info["early"], info["out"]
        for d in (self.early, self.out):
            os.makedirs(d, exist_ok=True)
        self.transport = FlakyTransport(host, fail_first, self.early)

    def local_dirs(self):
        return [self.early, self.out]


class FakeLambdaBackend(backends.LocalBackend):
    name = "fake-lambda"

    def __init__(self, cfg, files, phases_root, python=None, hourly_usd=None, env=None, allow_launch=False,
                 max_usd=None, unreachable_polls=UNREACHABLE_POLLS, **_):
        super().__init__(cfg, files, phases_root, python=python, hourly_usd=hourly_usd, env=env)
        self.unreachable = int(unreachable_polls)
        self.opened = []

    def session_info(self, run_id):
        base = self.root_for(run_id)
        return dict(backend=self.name, job=os.path.join(base, "job"), early=os.path.join(base, "early"),
                    out=os.path.join(base, "out"), started=time.time())

    def open(self, run_id, max_minutes):
        s = super().open(run_id, max_minutes)
        info = dict(self.session_info(run_id), pid=s.info.get("pid"), started=s.info.get("started"))
        self.opened.append(run_id)
        return FakeLambdaSession(s.host, info, self.unreachable)

    def attach(self, st):
        from interplab.smoke import common
        info = st.get("session") or {}
        return FakeLambdaSession(common.LocalHost(info["job"]), info, self.unreachable)


# ------------------------------------------------------------------------------------------------ model-free host
class FakeOrdersHost:
    """A job dir served by a thread: each complete orders file gets one result per order and an index."""

    def __init__(self, job_dir, run_id="gpu_phase-fake", config_hash="fake", seconds=0.01):
        import json as _json
        import threading
        self.dir, self.run_id, self.hash, self.seconds = job_dir, run_id, config_hash, float(seconds)
        os.makedirs(job_dir, exist_ok=True)
        self._json, self._stop, self.pid = _json, threading.Event(), os.getpid()
        self.served = []   # (orders file number, order ids)
        self._t = threading.Thread(target=self._serve, daemon=True)
        self._t.start()

    def _serve(self):
        while not self._stop.is_set():
            names = set(os.listdir(self.dir))
            if any(nm_orders.STOP_RE.match(n) for n in names):
                self._stop.set()
                break
            for n in sorted(names):
                m = nm_orders.ORDERS_RE.match(n)
                if not m or nm_orders.index_name(int(m.group(1))) in names:
                    continue
                k = int(m.group(1))
                orders = nm_orders.read_orders(os.path.join(self.dir, n))
                if orders is None:
                    continue
                rows, results = [], []
                for o in orders:
                    name = nm_orders.result_name(o["kind"], o["order_id"])
                    data = self._json.dumps(dict(order_id=o["order_id"], kind=o["kind"], args=o["args"],
                                                 served_by=self.run_id)).encode()
                    nm_orders.atomic_write(os.path.join(self.dir, name), data)
                    results.append(dict(name=name, order_id=o["order_id"], kind=o["kind"],
                                        sha256=nm_orders.sha256_bytes(data), bytes=len(data)))
                    rows.append(dict(order_id=o["order_id"], kind=o["kind"], status="done", seconds=self.seconds,
                                     restarts=0, results=[name]))
                doc = nm_orders.make_index(k, rows, results, self.hash, self.run_id, "fake")
                nm_orders.atomic_write(os.path.join(self.dir, nm_orders.index_name(k)), self._json.dumps(doc))
                self.served.append((k, [o["order_id"] for o in orders]))
            time.sleep(0.02)

    # the transport (jlist, jget, jput), as LocalHost offers it
    def jlist(self):
        return sorted(n for n in os.listdir(self.dir) if os.path.isfile(os.path.join(self.dir, n)))

    def jget(self, name, binary=False):   # bytes, as LocalHost and the Jupyter transport return
        with open(os.path.join(self.dir, name), "rb") as fh:
            return fh.read()

    def jput(self, name, data):
        nm_orders.atomic_write(os.path.join(self.dir, name), data if isinstance(data, (bytes, bytearray)) else
                               data.encode())

    def alive(self):
        return not self._stop.is_set()

    def kill(self):
        self._stop.set()


class FakeOrdersSession(FakeLambdaSession):
    def alive(self):
        return self.host.alive()


class FakeOrdersBackend:
    """N fake hosts behind the Lambda session shape; hosts are kept by run_id so attach() finds a live one."""
    name = "fake-orders"
    HOSTS = {}

    def __init__(self, cfg, files, phases_root, unreachable_polls=UNREACHABLE_POLLS, hourly_usd=1.99, **_):
        self.cfg, self.phases_root, self.unreachable = cfg, phases_root, int(unreachable_polls)
        self.hourly_usd = float(hourly_usd)
        self.opened, self.closed = [], []

    def session_info(self, run_id):
        base = os.path.join(self.phases_root, run_id)
        return dict(backend=self.name, job=os.path.join(base, "job"), early=os.path.join(base, "early"),
                    out=os.path.join(base, "out"), run_id=run_id, started=time.time())

    def open(self, run_id, max_minutes):
        info = self.session_info(run_id)
        host = FakeOrdersHost(info["job"], run_id=run_id, config_hash=self.cfg.hash)
        self.HOSTS[run_id] = host
        self.opened.append(run_id)
        return FakeOrdersSession(host, info, self.unreachable)

    def attach(self, st):
        info = st.get("session") or {}
        return FakeOrdersSession(self.HOSTS[info["run_id"]], info, self.unreachable)

    def close(self, session, timeout=30):
        t0 = time.time()
        while session.alive() and time.time() - t0 < timeout:
            time.sleep(0.02)
        session.host.kill()
        self.closed.append(session.info["run_id"])
        return dict(seconds=time.time() - session.info["started"], cost_usd=0.01, host=self.name)


# ------------------------------------------------------------------------------------------------ direct client
