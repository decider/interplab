"""A toy adapter and emulated hosts for the GPU pool (tests and smoke only; nothing here launches anything).

- ``ToyAdapter``: each unit "computes" by sleeping (``sleep_s``, default 0.05 s) on the host and gets one result file.
  Use it from the CLI too: ``--adapter studygate.infra.gpu_pool_toy:ToyAdapter --backend local``, which runs the real
  ``nm_job.py serve`` on this machine with the toy handler (``studygate/fixtures/pool/nm_pool_toy.py``).
- ``ToyHost``: a model-free host in a thread behind the Lambda session's shape. It reads complete orders files in
  number order like ``nm_job.py``, runs the toy handler through the real ``nm_job.Ctx`` (so result names, atomic
  writes and the order index are the real ones), and writes each unit's file as soon as the unit is done.
- ``ToyBackend``: opens a ToyHost when ``CapacityGate`` lets it. The gate emulates ``launch.py --wait-capacity``: the
  k-th launch gets capacity at ``schedule[k]`` seconds, and a launch past the schedule waits ``wait_s`` and then ends
  as ``launch.py`` does with no capacity (exit code 3). Hosts are kept by run id in ``ToyBackend.HOSTS``, so a new
  Pool in the same process re-attaches live hosts as a restarted driver finds live Lambda instances.
"""
import importlib.util
import json
import os
import subprocess
import threading
import time
import traceback

from studygate.infra.gpu_pool import PoolAdapter, part_for
from studygate.host import nm_job, nm_orders
from studygate.infra import backends

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "pool",
                       "nm_pool_toy.py")


class ToyAdapter(PoolAdapter):
    kind = "pool_toy"

    def __init__(self, minutes=1.0, sleep_s=0.05):
        self.minutes, self.sleep_s = float(minutes), float(sleep_s)

    def cfg(self):
        from studygate.smoke import common
        return common.smoke_config({"job.handler_modules": ["nm_pool_toy"], "job.poll_seconds": 0.05,
                                    "job.idle_minutes": 5})

    def host_files(self):
        from studygate.smoke import common
        return common.host_files([FIXTURE])

    def unit_minutes(self, unit):
        return float(unit.get("minutes", self.minutes))

    def make_order(self, units):
        return dict(kind=self.kind, args=dict(units=[
            dict(unit_id=u["unit_id"], part=part_for(u["unit_id"]), sleep_s=float(u.get("sleep_s", self.sleep_s)),
                 fail=u.get("fail")) for u in units]))

    def unit_results(self, unit):
        return [part_for(unit["unit_id"]) + ".json"]


class Killed(Exception):
    """The emulated host was killed while a handler ran."""


class ToyCtx(nm_job.Ctx):
    def __init__(self, host, *a, **kw):
        super().__init__(*a, **kw)
        self._host = host

    def stopped(self):
        names = os.listdir(self.out_dir)
        return self._host.killed.is_set() or bool(nm_orders.list_numbered(names, nm_orders.STOP_RE)) or \
            nm_orders.CUT_NAME in names

    def write(self, name, data):
        if self._host.killed.is_set():
            raise Killed()
        if self._host.writer is not None:
            self._host.writer(name, data)   # the emulated nm_job writer (see ToyHost.DEFAULT_WRITER)
        return super().write(name, data)


def load_handlers(path=FIXTURE):
    spec = importlib.util.spec_from_file_location("nm_pool_toy", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.HANDLERS


class ToyHost:
    """A job dir served by a thread. ``jlist``, ``jget`` and ``jput`` are the transport the sandbox uses.

    Emulated core code: the host's writer check (stands for ``nm_job.py``'s writer) is read when the host starts and
    again on a restart reload: ``<job>/nm_job.py`` with a ``check(name, data)`` function if one was uploaded, else
    ``DEFAULT_WRITER`` (the code the host started with; tests plant a bug there). ``restarts`` counts restarts."""
    DEFAULT_WRITER = None

    def __init__(self, job_dir, cfg, run_id, max_minutes=30.0, handlers=None):
        self.dir, self.cfg, self.run_id = job_dir, cfg, run_id
        os.makedirs(job_dir, exist_ok=True)
        self.handlers = handlers or load_handlers()
        self.restarts = 0
        self.writer = self._load_writer()
        self.killed, self.pid = threading.Event(), os.getpid()
        self.ended = threading.Event()
        self.deadline = time.time() + float(max_minutes) * 60
        self.ctx = ToyCtx(self, cfg, dict(run_id=run_id, deadline_unix=self.deadline), time.time(), out_dir=job_dir)
        self.served = []
        self._t = threading.Thread(target=self._serve, daemon=True, name=f"toyhost-{run_id}")
        self._t.start()

    def _load_writer(self):
        path = os.path.join(self.dir, "nm_job.py")
        if not os.path.exists(path):
            return type(self).DEFAULT_WRITER
        spec = importlib.util.spec_from_file_location("nm_job_toy", path)
        m = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(m)
        except Exception:   # noqa: BLE001  the real nm_job.py is not importable as a toy module
            return type(self).DEFAULT_WRITER
        return getattr(m, "check", None) or type(self).DEFAULT_WRITER   # an uploaded real nm_job.py has no check

    def _reload(self, names, seen):
        """Emulates ``nm_job.apply_reloads``: re-load the toy handler from the job dir (if one was uploaded), drop the cut
        file, answer with ``nm_reloaded_<n>.json``."""
        for n in nm_orders.list_numbered(names, nm_orders.RELOAD_RE):
            if n in seen:
                continue
            seen.add(n)
            path = os.path.join(self.dir, "nm_pool_toy.py")
            try:
                req = json.load(open(os.path.join(self.dir, nm_orders.reload_name(n))))
                if req.get("restart"):   # re-exec in place: every job file is read again, the deadline stays
                    self.writer = self._load_writer()
                    self.restarts += 1
                if os.path.exists(path):   # no uploaded toy handler: keep the handlers this host was started with
                    self.handlers = load_handlers(path)
                doc = dict(ok=True, error=None, handlers=sorted(self.handlers))
                try:
                    os.remove(os.path.join(self.dir, nm_orders.CUT_NAME))
                except OSError:
                    pass
            except Exception:   # noqa: BLE001
                doc = dict(ok=False, error=traceback.format_exc()[-500:], handlers=sorted(self.handlers))
            nm_orders.atomic_json(os.path.join(self.dir, nm_orders.reloaded_name(n)), dict(doc, n=n))

    def _serve(self):
        done, reloads = set(), set()
        try:
            while not self.killed.is_set():
                names = set(os.listdir(self.dir))
                self._reload(names, reloads)
                if nm_orders.list_numbered(names, nm_orders.STOP_RE):
                    break
                for n in sorted(names):
                    m = nm_orders.ORDERS_RE.match(n)
                    if not m or int(m.group(1)) in done:
                        continue
                    k = int(m.group(1))
                    orders = nm_orders.read_orders(os.path.join(self.dir, n))
                    if orders is None:
                        continue
                    self._run_file(k, orders)
                    done.add(k)
                time.sleep(0.02)
        except Killed:
            pass
        finally:
            self.ended.set()

    def _run_file(self, k, orders):
        rows, results, ok = [], [], True
        for o in orders:
            if not ok:
                rows.append(dict(order_id=o["order_id"], kind=o["kind"], status="not_run", seconds=0, restarts=0,
                                 results=[]))
                continue
            t0 = time.time()
            self.ctx.begin(o)
            status, tb = "done", None
            try:
                self.handlers[o["kind"]](o, self.ctx)
            except Killed:
                raise
            except Exception:   # noqa: BLE001  a failing handler fails its order, as nm_job.py does
                status, tb, ok = "failed", traceback.format_exc(), False
            res, _ = self.ctx.results()
            results += res
            row = dict(order_id=o["order_id"], kind=o["kind"], status=status, seconds=round(time.time() - t0, 3),
                       restarts=0, results=[r["name"] for r in res])
            if tb:
                row["traceback"] = tb
            rows.append(row)
            self.served.append((self.run_id, o["order_id"], status))
        if self.killed.is_set():
            raise Killed()
        doc = nm_orders.make_index(k, rows, results, self.cfg.hash, self.run_id, self.ctx.model_key)
        nm_orders.atomic_json(os.path.join(self.dir, nm_orders.index_name(k)), doc)

    # -- the transport
    def jlist(self):
        return sorted(n for n in os.listdir(self.dir) if os.path.isfile(os.path.join(self.dir, n)))

    def jget(self, name, binary=False):
        with open(os.path.join(self.dir, name), "rb") as fh:
            return fh.read()

    def jput(self, name, data):
        nm_orders.atomic_write(os.path.join(self.dir, name), data if isinstance(data, (bytes, bytearray)) else
                               data.encode())

    def alive(self):
        return self._t.is_alive() and not self.killed.is_set() and not self.ended.is_set()

    def kill(self):
        self.killed.set()
        self._t.join(timeout=10)

    def unit_runs(self):
        """Unit ids in the order the handler finished them (from ran.log)."""
        p = os.path.join(self.dir, "ran.log")
        return open(p).read().split() if os.path.exists(p) else []


class CapacityGate:
    """Capacity for the k-th launch at ``schedule[k]`` seconds after ``start()``; none after the schedule."""

    def __init__(self, schedule, wait_s=5.0, now=time.time, sleep=time.sleep):
        self.schedule, self.wait_s, self.now, self.sleep = list(schedule), float(wait_s), now, sleep
        self.t0 = None
        self.taken = 0
        self.lock = threading.Lock()
        self.opened = []   # seconds after start() at which each launch got its capacity

    def start(self):
        self.t0 = self.now()
        return self

    def wait(self):
        with self.lock:
            if self.t0 is None:
                self.start()
            k = self.taken
            self.taken += 1
        if k >= len(self.schedule):
            self.sleep(self.wait_s)
            raise subprocess.CalledProcessError(3, "launch start", output="no capacity; nothing launched")
        while self.now() - self.t0 < self.schedule[k]:
            self.sleep(0.01)
        self.opened.append(round(self.now() - self.t0, 3))


class ToyBackend:
    """An emulated Lambda backend over ToyHost: ``open`` waits for the gate, ``attach`` finds a live host by run id."""
    name = "toy"
    HOSTS = {}

    def __init__(self, cfg, root, gate, hourly_usd=2.0, handlers=None, max_minutes=30.0):
        self.cfg, self.root, self.gate, self.hourly_usd = cfg, root, gate, float(hourly_usd)
        self.handlers, self.max_minutes = handlers, float(max_minutes)
        self.opened, self.closed = [], []

    def session_info(self, run_id):
        return dict(backend=self.name, job=os.path.join(self.root, run_id, "job"), run_id=run_id,
                    started=time.time())

    def open(self, run_id, max_minutes):
        self.gate.wait()
        info = self.session_info(run_id)
        host = ToyHost(info["job"], self.cfg, run_id, max_minutes, self.handlers)
        self.HOSTS[run_id] = host
        self.opened.append(run_id)
        return backends.LocalSession(host, info)

    def attach(self, st):
        info = st.get("session") or {}
        host = self.HOSTS.get(info.get("run_id"))
        if host is None:   # the host is not in this process: a dead stand-in
            host = ToyHost.__new__(ToyHost)
            host.killed, host.ended = threading.Event(), threading.Event()
            host.killed.set()
            host.dir = info.get("job", "")
            host._t = threading.Thread()
        return backends.LocalSession(host, info)

    def close(self, session, timeout=30):
        host = session.host
        if hasattr(host, "kill") and getattr(host, "_t", None) is not None and host._t.ident is not None:
            host.kill()
        self.closed.append(session.info.get("run_id"))
        secs = time.time() - float(session.info.get("started", time.time()))
        return dict(seconds=secs, cost_usd=secs / 3600 * self.hourly_usd, host=self.name)


def count_fn(box):
    """An ``instance_count`` for tests: reads an int from ``box[0]``."""
    return lambda: box[0]


__all__ = ["ToyAdapter", "ToyHost", "ToyBackend", "CapacityGate", "FIXTURE", "count_fn"]
