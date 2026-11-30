"""A reusable GPU work pool: any experiment's independent work units run on 1..N rented GPUs that pull from one queue.

Booting a GPU takes 6-25 minutes and capacity comes and goes. So the pool does not plan which GPU gets which units. It
keeps one local queue of units. Each GPU is a worker: once it is up it claims a batch of about ``--batch-minutes`` of
work, runs it, and claims the next. A capacity watcher keeps searching for GPUs (``launch.py --wait-capacity``) while
fewer than ``--max-gpus`` are up and there is enough work left to be worth a boot. A worker leaves when the queue has
nothing left for it. One GPU is enough to finish; more GPUs only make it faster, whenever they arrive.

  python -m interplab.infra.gpu_pool run --work runs/pool_x --units units.jsonl \\
      --adapter interplab.infra.gpu_pool_toy:ToyAdapter --max-gpus 3 --gpu-types gpu_1x_h100_pcie:3.29 \\
      --wait-capacity 180 --max-usd 25 --max-minutes 120 --allow-launch          # paid: the user's go-ahead + ledger first
  python -m interplab.infra.gpu_pool status --work runs/pool_x                       # counts, workers, rate, ETA, USD
  python -m interplab.infra.gpu_pool set-max-gpus --work runs/pool_x 4               # raise or lower it while it runs
  python -m interplab.infra.gpu_pool set-max-usd  --work runs/pool_x 6.5             # raise --max-usd by 6.5 USD (approved money only)
  python -m interplab.infra.gpu_pool stop --work runs/pool_x                         # finish current batches, no new ones
  python -m interplab.infra.gpu_pool cancel --work runs/pool_x                       # cut running orders, close the GPUs

Run ``run`` again with the same ``--work`` after a container restart: it re-attaches the live workers, restarts their
helpers (controller, watchdog, side fetcher) and goes on. Units already done are never redone.

The experiment adapter (what an experiment provides; ``PoolAdapter`` below is the base class)
---------------------------------------------------------------------------------------------
``--adapter pkg.module:Name`` names a class, a function that returns the adapter, or an object. A class or function is called
with ``--adapter-arg KEY=VALUE`` pairs as keyword arguments (values parse as JSON when they can). The result offers:

- ``kind``: the order kind the host's handler serves (a name ``nm_orders`` accepts, e.g. ``"generate"``).
- ``cfg() -> config``: the host job's config (``nm_config.Config``: ``.hash``, ``["job.handler_modules"]``, ``.write``).
- ``host_files() -> [path]``: the files of the job bundle (default ``gpu_transport.host_files()``).
- ``unit_minutes(unit) -> float``: the estimated GPU minutes of one unit (default 1.0).
- ``make_order(units) -> {"kind": str, "args": dict}``: the one order that runs this batch of units (``units`` are the
  rows of units.jsonl, as given). A ``(kind, args)`` pair is accepted too.
- ``unit_results(unit) -> ["<part>.<ext>", ...]``: the result files of one unit. The host handler writes each as
  ``ctx.write("<part>.<ext>", data)`` the moment that unit is finished, so the file on the host is
  ``nm_<kind>_<order_id>_<part>.<ext>``. ``part`` holds letters, digits and ``-`` only; ``ext`` is one of
  ``nm_orders.RESULT_EXTS``. ``part_for(unit_id)`` makes a safe, unique part name.

A unit is a JSON row with a ``unit_id`` (letters, digits, ``_``, ``.``, ``-``; at most 120 characters) and anything
else the adapter needs; the pool never reads the rest. Each unit's files end up in ``<work>/results/<unit_id>/``
under their ``<part>.<ext>`` names.

Guarantees
----------
- **Queue** (``queue.json``, ``units.jsonl``, ``queue_events.jsonl`` in the work dir; every write atomic): each unit is
  pending, claimed (worker, batch, time), done or failed. A claimed unit whose worker dies, stalls or is closed goes back
  to pending. A unit whose host work failed twice (an error in its order, a missing result, a stall) is failed and
  reported, never retried again. A unit that lost its worker three times is failed the same way.
- **Per-unit fetch.** The host writes each unit's files as that unit finishes, each by an atomic rename. The pool
  lists the host every poll, fetches the files of each finished unit and marks it done. A killed worker loses only
  the units that were still running. When the order's index arrives, every fetched file is checked against its sha256
  (``Handshake.poll``, with ``result_path`` pointing into the unit's folder) and refetched on a mismatch.
- **Capacity.** The watcher starts a launch attempt (``HostSession.open``, so recorded before launch, the 6-instance
  check, ``launch.py --wait-capacity`` polling every 5 s) for each missing GPU up to ``max_gpus``. The first GPU always
  launches when there is work; an extra one only if more than ``--min-work-minutes`` of unclaimed work is left after one
  batch for each GPU still booting. ``max_gpus.json`` is re-read every tick.
- **Money.** ``--max-usd`` bounds the pool's worst case: each worker still up counts at its hard limit
  (``--max-minutes`` at its hourly price), each closed one at its receipt. A launch that would pass ``--max-usd`` is
  refused. Lambda needs ``--allow-launch`` and ``--wait-capacity``.
- **Receipts.** ``receipts/<worker>.json`` per worker (the session receipt's fields, ``cost_upper_bound_usd`` included,
  so the budget-ledger skill can settle from it) and ``pool_receipt.json`` with the total.
- **Progress.** ``pool_status.json`` is rewritten at least once a minute; ``progress.json`` follows
  ``interplab/common/progress.py`` (``kill -USR1 <pid>`` dumps the pool's stacks). A worker whose batch finishes no unit
  for 10 minutes gets its stacks dumped (``workers/<id>/stall_*.txt``); its units go back to the queue and it is closed.
- **Stop and cancel.** ``STOP`` in the work dir: nothing new is claimed or launched; running batches finish.
  ``CANCEL`` (``Pool.cancel``, the ``cancel`` command, a interplab/exp health or spend cancel) also cuts the running
  orders: each worker in a batch sends the host the cut file (``nm_orders.CUT_NAME``), fetches what finishes within
  ``cancel_grace_s`` (default 120 s, until the order's index arrives), puts the rest back as pending at no cost, and
  closes its host (termination verified as usual). A host that has not ended the order by then is terminated at once,
  as a stalled one is.

- **Hold on fail.** ``Pool.hold_on_fail(reason, minutes, requeue)`` (interplab/exp ``run --hold-on-fail MINUTES``) is a cancel
  that keeps the booted GPUs: it writes ``HOLD``, cuts the running orders, puts the cut units and the ``requeue`` ones
  (done, but with a failed result) back to pending, and the workers wait, idle and still paid, until ``Pool.resume(code_dir)``
  (each worker uploads the job's code files that differ from the host's copy, from that checkout; the host re-imports its
  handlers and drops the cut file, or, when ``nm_job.py``, ``nm_orders.py`` or ``runner.py`` changed, restarts its worker
  process in place; then the queue goes on), ``Pool.cancel`` (release: close at once) or the minutes run out (STOP: close as for any
  stop). The hold never passes ``--max-minutes``. Receipts and the summary carry ``held_minutes`` and ``hold_usd``.

Single session by default: each worker's backend is made by ``gpu_transport.make_backend`` (``step_backend_factory``),
and a step driver offers ``--max-gpus`` (default 1) with ``gpu_transport.add_max_gpus_arg``. At 1 with no unit list the
driver keeps its one session and does not use the pool.

Files in the work dir: ``units.jsonl``, ``queue.json``, ``queue_events.jsonl``, ``max_gpus.json``, ``STOP``, ``CANCEL``,
``pool_status.json``, ``progress.json``, ``pool.log``, ``pool_receipt.json``, ``results/``, ``receipts/``,
``workers/<id>/`` (``session.json`` the HostSession record, ``hs_*`` handshake, ``worker.json``, ``batches.jsonl``).
"""
import argparse
import collections
import errno
import faulthandler
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from interplab.common import paid
from interplab.common.cliargs import amount
from interplab.common import io as cio
from interplab.core import job_util
from interplab.infra import gpu_transport as GT
from interplab.host import nm_orders
from interplab.infra import gpu_session

MAX_TRIES = 2            # host-side failures of one unit before it is failed
MAX_LOSSES = 3           # workers one unit may lose before it is failed
UNIT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
PART_RE = re.compile(r"^[A-Za-z0-9-]+$")
RECEIPT_KEYS = ("type", "region", "hourly_usd", "launch_requested_unix", "terminated_observed_unix",
                "termination_verified", "final_phase", "cost_upper_bound_usd")
CORE_HOST_FILES = ("nm_job.py", "nm_orders.py", "runner.py")   # read once per host process: a change needs a restart
OPEN_STATES = ("launching", "live", "closing")
SCHEMA = "gpu_pool.v1"


def part_for(unit_id):
    """A result part name for a unit id: ``u<id>`` when the id is letters, digits and ``-``, else ``u`` + a hash."""
    if PART_RE.match(unit_id):
        return "u" + unit_id
    return "u" + hashlib.sha256(unit_id.encode()).hexdigest()[:16]


def _usd(x):
    return None if x is None else round(float(x), 4)


def resume_code_problems(adapter, files, env=None):
    """The launch checks (``gpu_session.prelaunch_check``) for code a resume sends to a live host: no file may hold a key
    pattern or the value of a key variable, and a host Python file may not import ``interplab`` or name a key variable.
    ``files`` are (name, bytes) pairs: the exact bytes that will be sent, so a file changed on disk after it was read
    cannot slip past. The names and shapes come from the adapter's host config, as at launch (the kit's host config if
    it has none)."""
    try:
        cfg = adapter.cfg()
        names, shapes = cfg["host.key_vars"], cfg["host.key_patterns"]
    except Exception:   # noqa: BLE001  an adapter without a host config: the kit's own lists
        from interplab.common.hostcfg import HOST_CONFIG
        from interplab.host import nm_config
        cfg = nm_config.load(HOST_CONFIG, test=False)
        names, shapes = cfg["host.key_vars"], cfg["host.key_patterns"]
    out = []
    for name, data in files:
        out += gpu_session.bytes_key_problems(name, data, shapes, names, env)
        if name.endswith(".py"):
            out += gpu_session.host_source_problems(name, data, names)
    return out


# ------------------------------------------------------------------------------------------------------ the adapter
class PoolAdapter:
    """Base class of an experiment adapter (see the module doc). Subclass it, or offer the same methods."""
    kind = None

    def cfg(self):
        raise NotImplementedError("the adapter must return the host job's config")

    def host_files(self):
        return GT.host_files()

    def unit_minutes(self, unit):
        return 1.0

    def make_order(self, units):
        raise NotImplementedError

    def unit_results(self, unit):
        raise NotImplementedError

    def before_order(self, hs, units):
        """Optional. Called once for a batch, before its order is built and sent (not on a re-attach to a sent order), with the
        worker's handshake ``hs`` (``hs.t.jput`` writes a file into the host's job dir, ``hs.upload_binary`` sends one in parts) and the
        batch's unit rows. It may change a row's ``args`` in memory only: the stored unit stays as it was (a one-use links file
        for ``adapter_import``). The default does nothing."""


def order_of(adapter, units):
    """``(kind, args)`` from the adapter's ``make_order``: a dict or a pair."""
    o = adapter.make_order(units)
    kind, args = (o["kind"], o["args"]) if isinstance(o, dict) else o
    if not isinstance(args, dict):
        raise ValueError("make_order must give order args as an object")
    return kind, args


def load_adapter(spec, options=None):
    """``module:name`` (a dotted module path, then a class, function or object) to an adapter. A class or function is
    called with ``options`` as keyword arguments."""
    import importlib
    mod, _, name = spec.partition(":")
    if not mod or not name:
        raise SystemExit(f"--adapter {spec!r}: expected module:name, e.g. interplab.infra.gpu_pool_toy:ToyAdapter")
    obj = getattr(importlib.import_module(mod), name)
    return obj(**(options or {})) if callable(obj) else obj


def parse_options(pairs):
    out = {}
    for p in pairs or []:
        k, eq, v = p.partition("=")
        if not eq:
            raise SystemExit(f"--adapter-arg {p!r}: expected KEY=VALUE")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def check_adapter(adapter):
    for m in ("cfg", "make_order", "unit_results"):
        if not callable(getattr(adapter, m, None)):
            raise SystemExit(f"the adapter has no {m}()")
    if not getattr(adapter, "kind", None) or not nm_orders.KIND_RE.match(adapter.kind):
        raise SystemExit(f"the adapter's kind {getattr(adapter, 'kind', None)!r} is not a valid order kind")


# ------------------------------------------------------------------------------------------------------ the queue
class UnitQueue:
    """The units and their states, in ``<work>/units.jsonl`` and ``<work>/queue.json``. Thread-safe; every change is
    written before the call returns. ``est`` maps a unit row to its estimated minutes."""

    def __init__(self, work, est, now=time.time):
        self.work, self.est, self.now = work, est, now
        self.path = os.path.join(work, "queue.json")
        self.units_path = os.path.join(work, "units.jsonl")
        self.events_path = os.path.join(work, "queue_events.jsonl")
        self.lock = threading.RLock()
        self.units, self.order, self.st, self.minutes = {}, [], {}, {}

    # -- load
    def load(self, units_path=None):
        """Read the stored units, then add the new ids of ``units_path`` (a rerun with a longer file adds work and
        changes nothing else). Returns the number of units added."""
        with self.lock:
            os.makedirs(self.work, exist_ok=True)
            self.units.clear()
            self.order.clear()
            self.st.clear()
            self.minutes.clear()
            for row in cio.read_jsonl(self.units_path):
                self._register(row)
            saved = cio.read_json(self.path, {}, missing_ok=True) or {}
            for uid, s in (saved.get("units") or {}).items():
                if uid in self.units:
                    self.st[uid] = s
            added = []
            if units_path:
                seen = set()
                for row in cio.read_jsonl(units_path):
                    uid = row.get("unit_id") if isinstance(row, dict) else None
                    if not isinstance(uid, str) or not UNIT_ID_RE.match(uid) or uid in (".", ".."):
                        raise SystemExit(f"{units_path}: bad unit_id {uid!r} (letters, digits, _ . -; at most 120)")
                    if uid in seen:
                        raise SystemExit(f"{units_path}: unit_id {uid!r} appears twice")
                    seen.add(uid)
                    if uid in self.units:
                        continue
                    self._register(row)
                    added.append(row)
            if added:
                with open(self.units_path, "a") as fh:
                    for row in added:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")
            for uid in self.units:
                self.st.setdefault(uid, self._fresh())
            self._save()
            return len(added)

    def _register(self, row):
        uid = row["unit_id"]
        if uid in self.units:
            raise SystemExit(f"unit_id {uid!r} appears twice")
        self.units[uid] = row
        self.order.append(uid)
        self.minutes[uid] = max(float(self.est(row)), 0.0)

    @staticmethod
    def _fresh():
        return dict(state="pending", tries=0, losses=0)

    def _save(self):
        nm_orders.atomic_json(self.path, dict(schema=SCHEMA, saved=self.now(), units=self.st))

    def _event(self, event, **kw):
        with open(self.events_path, "a") as fh:
            fh.write(json.dumps(dict(t=round(self.now(), 3), event=event, **kw), sort_keys=True) + "\n")

    # -- views
    def counts(self):
        with self.lock:
            c = collections.Counter(s["state"] for s in self.st.values())
            return {k: c.get(k, 0) for k in ("pending", "claimed", "done", "failed")}

    def pending_minutes(self):
        with self.lock:
            return sum(self.minutes[u] for u in self.order if self.st[u]["state"] == "pending")

    def remaining_minutes(self):
        with self.lock:
            return sum(self.minutes[u] for u in self.order if self.st[u]["state"] in ("pending", "claimed"))

    def unfinished(self):
        with self.lock:
            return [u for u in self.order if self.st[u]["state"] in ("pending", "claimed")]

    def state_of(self, uid):
        with self.lock:
            return self.st[uid]["state"]

    def claimed_by(self, worker):
        with self.lock:
            return [u for u in self.order if self.st[u]["state"] == "claimed" and self.st[u].get("worker") == worker]

    def failed(self):
        with self.lock:
            return [dict(unit_id=u, **{k: v for k, v in self.st[u].items() if k in ("tries", "losses", "error")})
                    for u in self.order if self.st[u]["state"] == "failed"]

    # -- changes
    def claim(self, worker, batch, batch_minutes, fit_minutes, stretch=1.5):
        """Claim pending units in order for ``worker``: until ``batch_minutes`` is reached, each unit fitting in
        ``fit_minutes`` of the worker's time left and the batch staying under ``stretch`` x ``batch_minutes`` (the
        first unit always counts if it fits). Returns the claimed ids ([] when nothing fits)."""
        with self.lock:
            got, total = [], 0.0
            for uid in self.order:
                if self.st[uid]["state"] != "pending":
                    continue
                m = self.minutes[uid]
                if total + m > fit_minutes + 1e-9 or (got and total + m > batch_minutes * stretch + 1e-9):
                    if got:
                        break
                    continue   # this one does not fit the worker's time; a shorter one later may
                got.append(uid)
                total += m
                if total >= batch_minutes - 1e-9:
                    break
            for uid in got:
                self.st[uid].update(state="claimed", worker=worker, batch=batch, claimed_at=self.now())
            if got:
                self._save()
                self._event("claim", worker=worker, batch=batch, units=got, minutes=round(total, 3))
            return got

    def adopt(self, uids, worker, batch):
        """Claim again, for ``worker`` and ``batch``, those of ``uids`` that are pending: units an order on the
        worker's host still covers, put back by a crash path. Returns the ids adopted (done and failed are kept)."""
        got = []
        with self.lock:
            for uid in uids:
                s = self.st.get(uid)
                if s and s["state"] == "pending":
                    s.update(state="claimed", worker=worker, batch=batch, claimed_at=self.now())
                    got.append(uid)
            if got:
                self._save()
                self._event("adopt", worker=worker, batch=batch, units=got)
        return got

    def done(self, uid, files, worker=None):
        with self.lock:
            s = self.st[uid]
            if s["state"] == "done":
                return False
            s.update(state="done", done_at=self.now(), files=files)
            if worker:
                s["worker"] = worker
            s.pop("error", None)
            self._save()
            self._event("done", unit_id=uid, worker=s.get("worker"))
            return True

    def release(self, uids, kind, why=""):
        """Put unfinished claimed units back. ``kind``: ``free`` (no count against the unit), ``blame`` (one failed
        try) or ``loss`` (the worker was lost). A unit over its limit becomes failed. Returns the failed ids."""
        failed = []
        with self.lock:
            for uid in uids:
                s = self.st[uid]
                if s["state"] != "claimed":
                    continue
                if kind == "blame":
                    s["tries"] += 1
                elif kind == "loss":
                    s["losses"] += 1
                s.pop("worker", None)
                s.pop("batch", None)
                if s["tries"] >= MAX_TRIES or s["losses"] >= MAX_LOSSES:
                    s.update(state="failed", error=why or kind)
                    failed.append(uid)
                else:
                    s["state"] = "pending"
                self._event("release", unit_id=uid, kind=kind, why=why[:300], state=s["state"])
            self._save()
        return failed

    def skip(self, uids, why=""):
        """Take pending units out of the queue for good (state ``skipped``: not pending, not unfinished, no result file).
        The study found their input unusable after an earlier run queued them. Claimed, done and failed units stay as
        they are. Returns the ids skipped."""
        out = []
        with self.lock:
            for uid in uids:
                s = self.st.get(uid)
                if not s or s["state"] != "pending":
                    continue
                s.update(state="skipped", skipped_why=why[:200])
                self._event("skip", unit_id=uid, why=why[:300])
                out.append(uid)
            if out:
                self._save()
        return out

    def reopen(self, uids, why=""):
        """Put finished units back to pending (their result failed a health check); their tries are kept."""
        n = 0
        with self.lock:
            for uid in uids:
                s = self.st.get(uid)
                if not s or s["state"] != "done":
                    continue
                for k in ("worker", "batch", "files", "done_at"):
                    s.pop(k, None)
                s["state"] = "pending"
                self._event("reopen", unit_id=uid, why=why[:300])
                n += 1
            if n:
                self._save()
        return n

    def retry_errors(self, uids, why=""):
        """Put the given units back to pending whether they are ``done`` (their result is an error) or ``failed``
        (the pool gave up); a failed unit's tries and losses restart at 0. Returns the ids reopened."""
        out = []
        with self.lock:
            for uid in uids:
                s = self.st.get(uid)
                if not s or s["state"] not in ("done", "failed"):
                    continue
                for k in ("worker", "batch", "files", "done_at", "error"):
                    s.pop(k, None)
                if s["state"] == "failed":
                    s.update(tries=0, losses=0)
                s["state"] = "pending"
                self._event("reopen", unit_id=uid, why=why[:300])
                out.append(uid)
            if out:
                self._save()
        return out

    def release_worker(self, worker, kind, why=""):
        with self.lock:
            return self.release(self.claimed_by(worker), kind, why)


# ------------------------------------------------------------------------------------------------------ handshake
class PoolHandshake(gpu_session.Handshake):
    """``Handshake`` whose indexed results go to the unit's own folder (``dest`` maps a host result name to a path);
    names without an entry go to ``results/`` as before. Files fetched earlier, as each unit finished, are checked
    against the index by size and sha256 and fetched again only when they differ."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.dest = {}

    raw_root = None      # the pool's work dir, where ``hf_sync.json`` lives (set by the worker)
    min_free_gb = None   # the disk guard's threshold; None = ``hf_sync.FETCH_FREE_GB`` or $INTERPLAB_MIN_FREE_GB
    log = staticmethod(print)

    def result_path(self, name):
        return self.dest.get(name) or super().result_path(name)

    def accepted_without_file(self, dst, r):
        """A result whose local copy hf-sync evicted after a verified upload (manifest: same size and sha256) passes the
        index check without a second download ."""
        if not self.raw_root:
            return False
        from interplab.exp import hf_sync
        return hf_sync.evicted_ok(self.raw_root, os.path.relpath(dst, self.raw_root), r["bytes"], r["sha256"])

    def before_download(self, r):
        if self.raw_root:
            from interplab.exp import hf_sync
            hf_sync.ensure_free(self.raw_root, self.min_free_gb, log=self.log)


def drop_early(early_dir, host_name):
    """Leave an empty file in place of the side fetcher's copy of a result the pool holds itself (it keeps the name known to
    the fetcher and the final retrieval, and stops a late copy). Call it only after the pool's own copy is verified."""
    if not early_dir or not os.path.isdir(early_dir):
        return
    src = os.path.join(early_dir, host_name)
    try:
        if os.path.exists(src):
            if os.path.getsize(src) > 0:
                _tombstone(src)
        else:
            open(src, "wb").close()
    except OSError:
        pass


def _tombstone(path):
    """Replace ``path`` by an empty file of the same name. The old file is unlinked, never truncated: it may be hard-linked
    to a result in ``results/`` (``Handshake._fetch_verified_body`` links), which must keep its bytes."""
    os.remove(path)
    open(path, "wb").close()


def take_early(early_dir, host_name, dest, expect=None):
    """Take the side fetcher's copy of a result as the unit's file: one local copy, not two. The file moves to ``dest``
    (a copy and delete across disks) and an empty file of the same name stays in ``early/``, so a restarted side fetcher
    does not fetch it again. ``expect`` = (bytes, sha256) from an index that already arrived: a copy that differs is left alone.
    Returns ``dict(bytes, sha256)``, or None when ``early/`` holds no usable copy (absent, empty or different)."""
    if not early_dir:
        return None
    src = os.path.join(early_dir, host_name)
    try:
        size = os.path.getsize(src)
        if size == 0:
            return None
        if expect is not None and (size != expect[0] or nm_orders.sha256_file(src) != expect[1]):
            return None          # differs from the host's index: not ours to take, the caller fetches it
    except OSError:
        return None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.samefile(src, dest):
        pass                     # already hard-linked by the index check: one inode, only the early name goes
    else:
        try:
            os.replace(src, dest)
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            shutil.move(src, dest)
    if os.path.exists(src):
        _tombstone(src)          # the name stays known to the fetcher, no bytes stay on disk
    else:
        open(src, "wb").close()
    return dict(bytes=os.path.getsize(dest), sha256=nm_orders.sha256_file(dest))


# ------------------------------------------------------------------------------------------------------ a worker
class Crashed(BaseException):
    """Tests only (``Pool.crash()``): ends the pool's threads at their next host call with no cleanup, as a killed driver
    process would. The emulated hosts keep running, as live Lambda instances do."""


DISK_ERRNOS = (errno.ENOSPC, errno.EDQUOT, errno.EROFS)


def is_disk_error(e):
    """True for a local disk problem: a full or read-only disk (errno), or ``hf_sync.DiskLow`` (matched by class name
    so this works whether or not that class exists yet). Transport errors, also OSError subclasses, are not."""
    return (isinstance(e, OSError) and e.errno in DISK_ERRNOS) or type(e).__name__ == "DiskLow"


class Giveup(RuntimeError):
    """A launch attempt that should end quietly (nothing left to do, or stopping)."""


class Worker:
    """One GPU: a thread that boots (``HostSession.open``), then claims, runs and fetches batches until it leaves."""

    def __init__(self, pool, wid, resumed=False):
        self.pool, self.wid, self.resumed = pool, wid, resumed
        self.dir = os.path.join(pool.work, "workers", wid)
        os.makedirs(self.dir, exist_ok=True)
        self.state = "launching"
        self.thread = None
        self.host = self.session = self.hs = None
        self.rate = pool.rate_usd_h
        self.type = self.region = None
        self.opened_at = self.launched_at = None
        self.units_done = self.batches = 0
        self.pool_fetched = {}         # host result name -> (dest, bytes, sha256) this worker downloaded itself
        self.last_done_at = None
        self.batch = None            # the current batch record (batch.json)
        self.reason = None
        self.cost = None             # close receipt info
        self.error = None
        self.closed_ok = None
        self.stalled = False
        self.cut_overdue = False     # cancelled, and the host had not ended the order within the grace period
        self.resumed_at = None
        self.launch_path = None      # "launched", or "took offer X" (GPU board hand-over)
        self.held_s = 0.0            # seconds spent idle under a hold on fail
        self.resume_seen = 0         # the last ``Pool.resume`` this worker answered
        self.keep_batch = False      # a local disk error mid-batch: keep the claim and the host for a re-attach

    # -- records
    def path(self, name):
        return os.path.join(self.dir, name)

    def record(self):
        return dict(worker=self.wid, state=self.state, type=self.type, region=self.region, hourly_usd=self.rate,
                    launched_at=self.launched_at, opened_at=self.opened_at, units_done=self.units_done,
                    batches=self.batches, batch=None if not self.batch else self.batch["batch_id"],
                    batch_units=None if not self.batch else len(self.batch["units"]), reason=self.reason,
                    error=self.error, cost=self.cost, closed_ok=self.closed_ok, launch_path=self.launch_path, held_minutes=round(self.held_s / 60.0, 3),
                    updated=self.pool.now())

    def save(self):
        nm_orders.atomic_json(self.path("worker.json"), self.record())

    def hard_limit_usd(self):
        return self.pool.max_minutes / 60.0 * self.rate

    def time_left_s(self):
        return self.host.time_left() if self.host is not None else self.pool.max_minutes * 60.0

    def say(self, msg):
        self.pool.log(f"[{self.wid}] {msg}")

    def net(self, fn, *args):
        p = self.pool
        if p._crash.is_set():
            raise Crashed()
        return GT.net_retry(fn, *args, tries=p.net_tries, wait_s=p.net_wait_s, sleep=p.sleep, log=self.say,
                            retry_if=lambda e: not is_disk_error(e))   # a full disk is not fixed by waiting

    # -- thread
    def start(self):
        self.thread = threading.Thread(target=self.run, name=f"worker-{self.wid}", daemon=True)
        self.thread.start()

    def alive(self):
        return self.thread is not None and self.thread.is_alive()

    def run(self):
        p = self.pool
        try:
            self.save()
            self._open()
            self._serve()
        except Crashed:
            pass
        except Giveup as e:
            self.reason = self.reason or f"gave up: {e}"
        except Exception as e:   # noqa: BLE001  one worker's failure never ends the pool
            if is_disk_error(e) and self.batch is not None and self.batch.get("sent_at"):
                self._keep_for_reattach(e)
            else:
                self._on_error(e)
        finally:
            if not self.pool._crash.is_set():
                self._finish()

    def _on_error(self, e):
        p = self.pool
        self.error = f"{type(e).__name__}: {str(e)[:400]}"
        self.reason = self.reason or "error"
        self.say(f"ended by an error: {self.error}")
        p.event("worker_error", worker=self.wid, error=self.error)
        if isinstance(e, p.fatal_types):
            p.fatal = self.error
        elif p.refused_by_launch(e, self.error):
            p.fatal = f"{p.refused_limit} launches in a row refused with the same reason: {self.error}"
            self.say(f"pool stops: {p.fatal}")

    def _keep_for_reattach(self, e):
        """A local write failed (a full disk) while an order runs on the host. The order is still running, so give
        nothing back and close nothing: the units stay claimed, ``batch.json`` stays, and the host stays open. The next
        run of the same command re-attaches and fetches the files the order writes."""
        self.keep_batch = True
        self.error = f"{type(e).__name__}: {str(e)[:400]}"
        self.reason = "local write failed; batch kept for a re-attach"
        self.say(f"local write failed ({self.error}); order of {self.batch['batch_id']} is left running, units stay "
                 "claimed; run the same command again to re-attach")
        self.pool.event("worker_kept", worker=self.wid, batch=self.batch["batch_id"], error=self.error)

    # -- open
    def _open(self):
        p = self.pool
        backend = None
        was_open = (cio.read_json(self.path("session.json"), {}, missing_ok=True) or {}).get("status") in ("open", "launching")
        if p.shared_take is not None and not was_open:     # opt-in: an offered warm host first, else launch as today
            try:
                backend = p.shared_take(self.wid)
            except Exception as e:   # noqa: BLE001  the board never stops a launch
                self.say(f"shared take failed ({type(e).__name__}: {str(e)[:120]}); launching")
        self.launch_path = getattr(backend, "launch_path", None) or ("launched" if p.shared_take is not None else None)
        if p.shared_take is not None:
            self.say(f"launch path: {self.launch_path}")
            p.event("launch_path", worker=self.wid, path=self.launch_path)
        self.host = GT.HostSession(self.path("session.json"), self.path("hs"), backend or p.backend_factory(self.wid), p.cfg,
                                   p.max_minutes, closed="fresh", label=self.wid, log=p.log, now=p.now,
                                   sleep=p.sleep, poll_s=p.open_poll_s, extra=dict(max_minutes=p.max_minutes,
                                                                                    worker=self.wid),
                                   instance_count=p.instance_count, instance_limit=p.instance_limit)
        was = self.host.state()
        self.resumed = bool(was.get("info") and was.get("status") in ("open", "launching"))
        self.resumed_at = p.now() if self.resumed else None
        self.launched_at = was.get("launch_started_at") or p.now()
        t0 = p.now()
        while True:
            self.state = "launching"
            self.save()
            try:
                self.session, hs0 = self.host.open()
                break
            except GT.InstanceLimit as e:
                if p.stopping() or not p.queue.unfinished():
                    raise Giveup(str(e)) from e
                if p.now() - t0 > p.give_up_s:
                    raise Giveup(f"no free instance slot after {p.give_up_s / 60:.0f} minutes") from e
                self.say(f"{e}; retrying in {p.instance_retry_s:.0f} s")
                p.sleep(p.instance_retry_s)
            except subprocess.CalledProcessError as e:
                self._cleanup_failed_launch()
                if e.returncode == 3:
                    raise Giveup(f"no capacity within {p.wait_capacity} minutes") from e
                raise
            except RuntimeError:
                self._cleanup_failed_launch()
                raise
        self.hs = PoolHandshake(self.session.transport, hs0.dir, p.cfg["job.upload_chunk_mb"])
        self.hs.raw_root, self.hs.log = p.work, self.say
        self.hs.make_ballast()
        self.host.hs = self.hs
        self.opened_at = self.host.state().get("opened_at")
        self._read_receipt()
        if self.resumed and self.session.info.get("backend") == "lambda":
            from interplab.infra.shared_host import restart_helpers
            st = self.host.state()
            st["helpers"] = restart_helpers(self.session.info["dir"], self.hard_limit_usd(), st.get("helpers"),
                                            self.say)
            self.host.put(st)
        self.state = "live"
        p._count_cache = (0.0, None)   # our own instance is on the account now: count again before the next launch
        self.save()
        p.event("worker_live", worker=self.wid, type=self.type, resumed=self.resumed)
        self.say(f"live ({self.type or 'emulated'}, {self.rate:.2f} USD/h)")

    def _session_receipt(self):
        info = (self.host.state().get("info") if self.host else None) or {}
        if info.get("backend") != "lambda" or not info.get("dir"):
            return {}
        return cio.read_json(os.path.join(info["dir"], "receipt.json"), {}, missing_ok=True) or {}

    def _read_receipt(self):
        r = self._session_receipt()
        self.type = r.get("type") or (self.session.info.get("backend") if self.session else None)
        self.region = r.get("region")
        if r.get("hourly_usd"):
            self.rate = float(r["hourly_usd"])
        elif getattr(self.host.backend, "hourly_usd", None):
            self.rate = float(self.host.backend.hourly_usd)

    def _cleanup_failed_launch(self):
        """A launch that raised: if its receipt shows an instance, close it (termination verified); else it cost
        nothing. The slot is not reused."""
        p = self.pool
        st = self.host.state()
        info = st.get("info")
        r = self._session_receipt()
        if info and r.get("instance_id") and not r.get("termination_verified"):
            self.say("the launch failed after an instance was requested; closing it")
            try:
                self.cost = self.host.backend.close(self.host.backend.attach(dict(session=info)), timeout=p.close_timeout_s)
            except Exception as e:   # noqa: BLE001
                self.say(f"close failed ({repr(e)[:200]}); its watchdog ends it at the deadline")
                self.cost = dict(cost_unknown=True, cost_unknown_reason="close after a failed launch did not finish")
        else:
            self.cost = dict(cost_usd=0.0, note="no instance was launched")
        self.closed_ok = True
        st.update(status="closed", receipt=self.cost, closed_at=p.now())
        self.host.put(st)

    # -- serve
    def _serve(self):
        p = self.pool
        if self.resumed:
            self._resume_batch()
        while True:
            if self.batch is None:
                why, batch = p.claim_batch(self)
                if batch is None:
                    self.reason = why
                    return
                self._start_batch(batch)
            outcome = self._run_batch()
            self.batch = None
            self._drop_batch_file()
            if outcome == "cancelled" and p.held() and not self.cut_overdue:
                continue     # hold on fail: the order is cut, the host stays; claim_batch waits for resume or release
            if outcome != "ok":
                self.reason = outcome
                return

    def _drop_batch_file(self):
        try:
            os.remove(self.path("batch.json"))
        except OSError:
            pass

    def _start_batch(self, ids):
        p = self.pool
        n = self.batches + 1
        b = dict(batch_id=f"{self.wid}-b{n:04d}", units=ids, run_id=self.host.state().get("run_id"),
                 claimed_at=p.now(), sent_at=None)
        self.batches = n
        nm_orders.atomic_json(self.path("batch.json"), b)
        with open(self.path("batches.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(batch_id=b["batch_id"], units=ids, t=round(p.now(), 3))) + "\n")
        self.batch = b
        self.say(f"claimed {b['batch_id']}: {len(ids)} units, {sum(p.queue.minutes[u] for u in ids):.1f} min")

    def _resume_batch(self):
        """After a restart: go on with the recorded batch if its session is the one we re-attached to; else its units
        were lost with that session and go back to the queue."""
        p = self.pool
        b = cio.read_json(self.path("batch.json"), None, missing_ok=True)
        self.batches = sum(1 for _ in cio.read_jsonl(self.path("batches.jsonl")))
        mine = p.queue.claimed_by(self.wid)
        if b and b.get("run_id") == self.host.state().get("run_id"):
            # A crash path may have put the batch's units back to pending while the host still runs its order: take
            # them again, so no second order is sent for them and their files (named by this order) are fetched.
            back = p.queue.adopt(b["units"], self.wid, b["batch_id"])
            if back:
                self.say(f"{len(back)} units of {b['batch_id']} were back in the queue; adopted again")
            left = [u for u in b["units"] if p.queue.state_of(u) == "claimed"]
            self.batch = b
            self.say(f"re-attached; going on with {b['batch_id']} ({len(left)} units unfinished)")
            stray = [u for u in mine if u not in b["units"]]
            if stray:
                p.queue.release(stray, "free", "not in the recorded batch")
        else:
            if mine:
                self.say(f"its session is gone; {len(mine)} claimed units go back to the queue")
                p.queue.release(mine, "loss", "worker session lost across a restart")
            self._drop_batch_file()

    # -- one batch
    def _run_batch(self):
        """Send the batch's order and fetch each unit's files as they appear, until every unit is resolved (done or
        back in the queue). Returns ``ok`` or why the worker must leave."""
        p, q = self.pool, self.pool.queue
        b = self.batch
        units = {u: q.units[u] for u in b["units"]}
        hook = getattr(p.adapter, "before_order", None)
        if hook is not None and not b.get("sent_at"):
            hook(self.hs, list(units.values()))
        kind, args = order_of(p.adapter, list(units.values()))
        st = self.host.state()
        nums = GT.fix_stage(self.hs, st["stages"], b["batch_id"], [(kind, args)], p.cfg.hash)
        self.host.put(st)                                  # fixed locally and recorded before it is sent
        for n in nums:
            self.net(self.hs.send_orders, n)
        if not b.get("sent_at"):
            b["sent_at"] = p.now()
            nm_orders.atomic_json(self.path("batch.json"), b)
        oid = nm_orders.order_id(nums[0], 1)
        need = {}
        for uid, row in units.items():
            pairs = []
            for name in p.adapter.unit_results(row):
                part, _, ext = name.rpartition(".")
                host_name = nm_orders.result_name(kind, oid, part or None, ext)
                dest = p.result_file(uid, name)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                self.hs.dest[host_name] = dest
                pairs.append((host_name, dest))
            need[uid] = pairs
        ed = GT.early_dir(self.session)
        unresolved = [u for u in b["units"] if q.state_of(u) == "claimed"]
        stall_s = p.stall_seconds([q.minutes[u] for u in unresolved])
        index_doc = self.hs.indexed.get(str(nums[0]))
        while unresolved:
            self._sweep_early(ed)
            new = self.net(self.hs.poll, ed)
            for n, doc in new:
                if n == nums[0]:
                    index_doc = doc
            names = set(self.net(self.hs.t.jlist))
            for uid in list(unresolved):
                if all(h in names for h, _ in need[uid]):
                    self._fetch_unit(uid, need[uid])
                    unresolved.remove(uid)
            if not unresolved:
                break
            if p.cancelling():
                return self._cut(unresolved, need, nums[0], ed)
            if index_doc is not None:
                return self._resolve_index(index_doc, unresolved, need)
            if not self.session.alive():
                return self._lost(unresolved, need, kind, oid)
            last = max(b.get("sent_at") or 0, self.last_done_at or 0, self.resumed_at or 0)
            if p.now() - last > stall_s:
                return self._stalled(unresolved, stall_s)
            self.save()
            p.sleep(p.tick_s)
        self._sweep_early(ed)
        self.pool_fetched.clear()
        return "ok"

    def _copy_ok(self, dst, nbytes, sha, full=False):
        """Our own copy is there and matches: the file with this size (and sha256 when ``full``), or an hf-sync manifest
        entry (verified, same size and sha256) for a file it evicted."""
        if os.path.isfile(dst):
            return os.path.getsize(dst) == nbytes and (not full or nm_orders.sha256_file(dst) == sha)
        return self.hs.accepted_without_file(dst, dict(bytes=nbytes, sha256=sha))

    def _sweep_early_final(self):
        """After the host closed: empty every side-fetcher copy of an indexed result whose own copy matches the index
        (size and sha256, or a verified hf-sync entry). Never by order number; a result with no matching copy stays."""
        try:
            ed = GT.early_dir(self.session)
            for doc in list((self.hs.indexed or {}).values()):
                for r in doc.get("results", []):
                    if self._copy_ok(self.hs.result_path(r["name"]), r["bytes"], r["sha256"], full=True):
                        drop_early(ed, r["name"])
        except Exception as e:   # noqa: BLE001  tidying only
            self.say(f"early sweep error {repr(e)[:200]}")

    def _sweep_early(self, ed):
        """Empty the side fetcher's late copies of results this worker downloaded itself, while our copy still matches."""
        for h, (dest, nbytes, sha) in list(self.pool_fetched.items()):
            if self._copy_ok(dest, nbytes, sha):
                drop_early(ed, h)

    def _fetch_unit(self, uid, pairs):
        p = self.pool
        files = {}
        ed = GT.early_dir(self.session)
        known = {r["name"]: (r["bytes"], r["sha256"]) for d in self.hs.indexed.values() for r in d.get("results", [])}
        for host_name, dest in pairs:
            got = take_early(ed, host_name, dest, known.get(host_name))
            if got is None:
                self.hs.before_download(None)
                data = self.net(self.hs.t.jget, host_name, True)
                nm_orders.atomic_write(dest, data)
                got = dict(bytes=len(data), sha256=nm_orders.sha256_bytes(data))
                drop_early(ed, host_name)
                # the side fetcher may still write its copy: swept each tick while our own copy still matches
                self.pool_fetched[host_name] = (dest, got["bytes"], got["sha256"])
            files[os.path.basename(dest)] = dict(host_name=host_name, **got)
        if p.queue.done(uid, files, worker=self.wid):
            self.units_done += 1
            self.last_done_at = p.now()
            p.unit_done(uid)
        self.save()

    def _apply_resume(self, code_dir):
        """Hold on fail, on resume: put the job's code files from ``code_dir`` (a fresh checkout) on the host over the
        transport (new content replaces the uploaded copy), ask the host to re-import its handlers and drop the cut
        file (``nm_reload_<n>.json``), wait for its answer, and let the next cut be sent. Returns ``dict(ok, ...)``."""
        p = self.pool
        try:
            root = job_util.ROOT
            files = list(p.adapter.host_files()) + list(job_util.RUNNER_FILES)
            sent, seen, found = [], set(), 0
            restart = False
            on_host = set(self.net(self.hs.t.jlist))
            done = cio.read_json(self.path("code_uploads.json"), {}, missing_ok=True) or {}
            todo = []
            for f in files:
                f = os.path.abspath(f)
                rel = os.path.relpath(f, root)
                src = f if rel.startswith("..") else os.path.join(code_dir, rel)
                name = os.path.basename(f)
                if name in seen or not os.path.isfile(src):
                    continue
                seen.add(name)
                found += 1
                with open(src, "rb") as fh:
                    data = fh.read()
                sha = nm_orders.sha256_bytes(data)
                if name in on_host and nm_orders.sha256_bytes(self.net(self.hs.t.jget, name, True)) == sha:
                    continue                      # the host already has exactly this file
                todo.append((name, src, data, sha))
            if not found:
                return dict(ok=False, error=f"no job code files found under {code_dir}")
            bad = resume_code_problems(p.adapter, [(name, data) for name, _, data, _ in todo])
            if bad:                               # nothing is sent: the hold stays, fix and resume again
                return dict(ok=False, error="refused: nothing was uploaded. " + "; ".join(bad)[:600] + ". "
                            + gpu_session.KEY_REFUSAL, problems=bad)
            for name, src, data, sha in todo:
                self.net(self.session.transport.jput, name, data)
                done[name] = sha
                sent.append(name)
                restart = restart or name in CORE_HOST_FILES   # a running host does not re-read these: restart it
            nm_orders.atomic_json(self.path("code_uploads.json"), done)
            n = max(nm_orders.list_numbered(list(self.hs.sent) + list(self.net(self.hs.t.jlist)),
                                            nm_orders.RELOAD_RE), default=0) + 1
            self.net(self.hs.put_new, nm_orders.reload_name(n),
                     json.dumps(dict(files=sent, code_dir=code_dir, restart=restart)))
            ack = nm_orders.reloaded_name(n)
            end = p.now() + p.reload_wait_s
            while ack not in self.net(self.hs.t.jlist):
                if p.now() > end or not self.session.alive():
                    return dict(ok=False, error=f"the host did not answer the reload within {p.reload_wait_s:.0f} s")
                p.sleep(p.tick_s)
            doc = json.loads(self.net(self.hs.t.jget, ack))
            if not doc.get("ok"):
                return dict(ok=False, error="the host could not import the new code: " + str(doc.get("error"))[-600:])
            self.hs.sent.pop(nm_orders.CUT_NAME, None)   # the host dropped the cut file: a later cancel can send it again
            self.hs._save()
            self.say(f"resumed: {len(sent)} changed code files uploaded from {code_dir}, "
                     f"{'host restarted (core files changed)' if restart else 'handlers reloaded'}")
            return dict(ok=True, files=sent, restart=restart)
        except Exception as e:   # noqa: BLE001  reported to the controller; the hold goes on
            return dict(ok=False, error=f"{type(e).__name__}: {str(e)[:400]}")

    def _cut(self, unresolved, need, num, ed):
        """The pool is cancelled mid-batch: tell the host to cut the order, keep what finishes within the grace period
        (or until the order's index arrives), put the rest back as pending at no cost. ``_finish`` then closes the
        host, or terminates it at once when it has not ended the order (``cut_overdue``)."""
        p, q = self.pool, self.pool.queue
        t0 = p.now()
        try:
            self.net(self.hs.send_cut)
            self.say(f"pool cancelled: cut sent to the host; waiting up to {p.cancel_grace_s:.0f} s for "
                     f"{len(unresolved)} units' order to end")
        except Exception as e:   # noqa: BLE001  the host is terminated below instead
            self.say(f"pool cancelled: the cut file was not sent ({repr(e)[:200]})")
        p.event("worker_cut", worker=self.wid, batch=self.batch["batch_id"], units=len(unresolved))
        ended = False
        while unresolved:
            try:
                self.net(self.hs.poll, ed)
                names = set(self.net(self.hs.t.jlist))
            except Exception as e:   # noqa: BLE001  (Crashed is a BaseException and passes)
                self.say(f"cut wait error {repr(e)[:200]}")
                break
            for uid in list(unresolved):
                if all(h in names for h, _ in need[uid]):
                    self._fetch_unit(uid, need[uid])
                    unresolved.remove(uid)
            if str(num) in self.hs.indexed or not self.session.alive():
                ended = True
                break
            if p.now() - t0 >= p.cancel_grace_s:
                break
            p.sleep(p.tick_s)
        if unresolved and not ended:
            self.cut_overdue = True
        q.release(unresolved, "free", "pool cancelled before this unit finished")
        self.say(f"cut after {p.now() - t0:.1f} s: {len(unresolved)} units back to the queue"
                 f"{'' if ended or not unresolved else '; the host did not end the order, so it is terminated now'}")
        return "cancelled"

    def _resolve_index(self, doc, unresolved, need):
        """The order's index arrived and some units have no files: the order failed or skipped them."""
        q = self.pool.queue
        o = doc["orders"][0]
        if o["status"] == "done":
            failed = q.release(unresolved, "blame", "the order finished without this unit's result files")
            self.say(f"order done but {len(unresolved)} units have no result files: tried again or failed {failed}")
            return "ok"
        if o["status"] == "failed":
            first, rest = unresolved[0], unresolved[1:]
            tb = str(o.get("traceback"))[-400:]
            failed = q.release([first], "blame", f"order failed: {tb}")
            q.release(rest, "free", "order failed at an earlier unit")
            self.say(f"order failed; {first} blamed (failed: {failed}); {len(rest)} units back for free: {tb[-200:]}")
            return "ok"
        q.release(unresolved, "free", "order not run (the host was stopping)")
        self.say("the host did not run the order (stopping); leaving")
        return "host stopped"

    def _lost(self, unresolved, need, kind, oid):
        """The host is gone. Take what the side fetcher or the end-of-run retrieval already copied, requeue the rest."""
        p, q = self.pool, self.pool.queue
        dirs = list(self.session.local_dirs() or []) if hasattr(self.session, "local_dirs") else []
        saved = []
        for uid in list(unresolved):
            found = []
            for host_name, dest in need[uid]:
                for d in dirs:
                    src = os.path.join(d, host_name)
                    if os.path.isfile(src) and os.path.getsize(src) > 0:   # an empty file is a taken copy's tombstone
                        found.append((host_name, dest, src))
                        break
            if len(found) == len(need[uid]):
                files = {}
                for host_name, dest, src in found:
                    with open(src, "rb") as fh:
                        data = fh.read()
                    nm_orders.atomic_write(dest, data)
                    files[os.path.basename(dest)] = dict(host_name=host_name, bytes=len(data),
                                                         sha256=nm_orders.sha256_bytes(data), salvaged=True)
                if q.done(uid, files, worker=self.wid):
                    self.units_done += 1
                    p.unit_done(uid)
                saved.append(uid)
        rest = [u for u in unresolved if u not in saved]
        failed = q.release(rest, "loss", "the worker's host ended")
        self.say(f"the host ended: {len(saved)} units salvaged from local copies, {len(rest)} back to the queue "
                 f"(failed: {failed})")
        p.event("worker_lost", worker=self.wid, salvaged=len(saved), requeued=len(rest))
        return "lost"

    def _stalled(self, unresolved, stall_s):
        p, q = self.pool, self.pool.queue
        self.stalled = True
        path = self.path(f"stall_{int(p.now())}.txt")
        p.dump_stacks(self, path, f"no unit finished for {stall_s / 60:.1f} minutes (batch {self.batch['batch_id']}, "
                                  f"{len(unresolved)} units unfinished)")
        failed = q.release(unresolved[:1], "blame", "stalled: no unit finished in time")
        q.release(unresolved[1:], "free", "worker stalled at an earlier unit")
        self.say(f"STALL: no unit finished for {stall_s / 60:.1f} min; stacks in {os.path.basename(path)}; "
                 f"{unresolved[0]} blamed (failed: {failed}), batch back to the queue; closing this worker")
        p.event("worker_stalled", worker=self.wid, units=unresolved, dump=path)
        return "stalled"

    # -- end
    def _finish(self):
        """Always: give back what is not done, drain the last index, close the host, write the receipt."""
        p = self.pool
        if self.keep_batch:
            self.closed_ok = False       # still open: its cost counts at the hard limit
            self.state = "failed"
            try:
                self.save()
            except OSError:
                pass                     # the disk may still be full; worker.json keeps its older state, also resumable
            return
        self.state = "closing"
        self.save()
        try:
            mine = p.queue.claimed_by(self.wid)
            if mine:
                p.queue.release(mine, "loss" if self.error else "free", f"worker ended: {self.reason}")
            if self.session is not None and self.closed_ok is None:
                if self.stalled or self.cut_overdue:
                    self._terminate_now()
                else:
                    self._drain_index()
                self.cost = self.host.close(self.session, self.hs)
                self._sweep_early_final()
                self.closed_ok = self.cost is not None
                if not self.closed_ok:
                    self.say("could not close the host; it is left open in its state (its watchdog ends it at the "
                             "deadline). Its cost counts at its hard limit.")
        except Exception as e:   # noqa: BLE001
            self.say(f"finish error {repr(e)[:300]}")
        finally:
            if self.host is not None and self.session is None and self.closed_ok is None:
                self.closed_ok = True   # never booted: nothing to close
                self.cost = self.cost or dict(cost_usd=0.0, note="never booted")
            self.state = "closed" if self.closed_ok else "failed"
            try:
                self._write_receipt()
            except Exception as e:   # noqa: BLE001
                self.say(f"receipt error {repr(e)[:300]}")
            self.save()
            self.say(f"closed: {self.reason}; {self.units_done} units in {self.batches} batches")

    def _terminate_now(self):
        """A stalled host (or one that did not end a cut order) ignores the stop file, so end its instance now (a
        Lambda close would wait for the watchdog's deadline). The emulated hosts are killed by their backend's close."""
        info = self.session.info or {}
        if info.get("backend") != "lambda":
            return
        try:
            from interplab.infra import lambda_session as ls
            ls.Session(info["dir"]).terminate("gpu_pool: stalled worker")
        except Exception as e:   # noqa: BLE001  close() below still waits for the watchdog's deadline
            self.say(f"terminate failed ({repr(e)[:200]})")

    def _drain_index(self):
        """Wait a little for the last order's index so its files are checked against their sha256."""
        p = self.pool
        if self.hs is None or not self.session.alive() or not self.hs.sent:
            return
        end = p.now() + p.index_wait_s
        ed = GT.early_dir(self.session)
        want = [int(m.group(1)) for m in (nm_orders.ORDERS_RE.match(n) for n in self.hs.sent) if m]
        while p.now() < end:
            try:
                self.hs.poll(ed)
            except Exception as e:   # noqa: BLE001
                self.say(f"index check error {repr(e)[:300]}")
                return
            if all(str(n) in self.hs.indexed for n in want):
                return
            p.sleep(p.tick_s)

    def cost_usd(self):
        """The worker's cost so far or in the end: its receipt when closed with a price, else its hard limit."""
        c = self.cost
        if self.state == "closed" and c and not c.get("cost_unknown") and c.get("cost_usd") is not None:
            return float(c["cost_usd"])
        return self.hard_limit_usd()

    def accrued_usd(self, now):
        """A provisional cost for status lines: elapsed time x price, never above the hard limit."""
        if self.state == "closed" and self.cost_usd() is not None and not (self.cost or {}).get("cost_unknown"):
            return self.cost_usd()
        if not self.opened_at and not self.launched_at:
            return 0.0
        t0 = self.launched_at or self.opened_at
        return min(max(now - float(t0), 0.0) / 3600.0 * self.rate, self.hard_limit_usd())

    def _write_receipt(self):
        p = self.pool
        r = self._session_receipt()
        out = {k: r[k] for k in RECEIPT_KEYS if k in r}
        c = self.cost or {}
        unknown = bool(c.get("cost_unknown")) or not self.closed_ok
        out.update(worker=self.wid, cost_usd=_usd(self.cost_usd()), cost_unknown=unknown, units_done=self.units_done,
                   reason=self.reason, held_minutes=round(self.held_s / 60.0, 3),
                   hold_usd=_usd(self.held_s / 3600.0 * self.rate))
        if self.launch_path:
            out["launch_path"] = self.launch_path
        if "cost_upper_bound_usd" not in out and not unknown and c.get("cost_usd") is not None:
            out["cost_upper_bound_usd"] = _usd(c["cost_usd"])
        if self.opened_at is None and not unknown and not out.get("cost_usd"):
            return   # a launch attempt that found no capacity: nothing to settle
        cio.write_json(os.path.join(p.work, "receipts", f"{self.wid}.json"), out)


def write_stop(work, reason):
    """Write STOP only (nothing new is claimed or launched; running batches finish)."""
    path = os.path.join(work, "STOP")
    if not os.path.exists(path):
        with open(path, "w") as fh:
            fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" {reason}\n")


def write_cancel(work, reason):
    """Write STOP and CANCEL into a pool's work dir (each once); a running pool cuts its orders on its next poll."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" {reason}\n"
    for name in ("STOP", "CANCEL"):
        path = os.path.join(work, name)
        if not os.path.exists(path):
            with open(path, "w") as fh:
                fh.write(stamp)


#: A pool whose pid is alive but whose status file is older than this is neither live nor ended: leave its files alone.
STALE_STATUS_S = 600.0
CONTROL_FILES = ("STOP", "CANCEL", "HOLD")


def pool_liveness(work, now=time.time):
    """Is a pool running in ``work``? ``(state, why)``: ``none`` (no status file: no pool ever ran here), ``ended``
    (the status says ended, or its pid is gone), ``live`` (pid alive, status fresh) or ``unclear`` (pid alive but the
    status is older than ``STALE_STATUS_S``: a reused pid or a stalled pool). Only ``none`` and ``ended`` allow cleaning."""
    st = cio.read_json(os.path.join(work, "pool_status.json"), None, missing_ok=True)
    if not isinstance(st, dict):
        return "none", "no pool_status.json"
    if st.get("ended"):          # the pool's last write: it is done whatever its pid does now
        return "ended", f"pool ended at {st.get('updated_utc')}"
    pid = st.get("pid")
    alive = False
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
            alive = True
        except PermissionError:
            alive = True            # exists, owned by someone else
        except OSError:
            alive = False
    if not alive:
        return "ended", f"pid {pid} is not running (last status {st.get('updated_utc')})"
    age = now() - float(st.get("updated") or 0)
    if age > STALE_STATUS_S:
        return "unclear", f"pid {pid} is alive but the status is {age / 60:.0f} min old"
    return "live", f"pid {pid} is alive, status {age:.0f} s old"


def clear_stale_controls(work, log=print, now=time.time):
    """Move ``STOP``, ``CANCEL`` and ``HOLD`` left by an earlier pool that has ended to ``<name>.<UTC stamp>`` (the
    evidence stays) so a new pool does not read them and close a paid GPU at once. Never touches a live pool's files.
    Returns the moved names; raises ``RuntimeError`` when the holder is unclear (pid alive, status stale)."""
    present = [n for n in CONTROL_FILES if os.path.exists(os.path.join(work, n))]
    if not present:
        return []
    state, why = pool_liveness(work, now)
    if state == "live":
        return []              # a running pool owns them
    if state == "unclear":
        raise RuntimeError(f"{'/'.join(present)} in {work} and the pool's state is unclear ({why}). Check the pid, then "
                           f"remove or rename the file(s) by hand")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now()))
    for n in present:
        dest = os.path.join(work, f"{n}.{stamp}")
        k = 1
        while os.path.exists(dest):
            k += 1
            dest = os.path.join(work, f"{n}.{stamp}.{k}")
        os.replace(os.path.join(work, n), dest)
    log(f"moved stale {'/'.join(present)} left by an earlier pool ({why}) to <name>.{stamp}; a new run starts clean")
    return present


# ------------------------------------------------------------------------------------------------------ the pool
class Pool:
    """The queue, the workers and the capacity watcher. ``backend_factory(worker_id)`` gives a backend for one worker
    (``gpu_transport.make_backend``-style: Lambda through ``launch.py --wait-capacity``, or an emulated host)."""

    def __init__(self, work, adapter, backend_factory, *, max_gpus, max_usd, max_minutes, hourly_usd,
                 batch_minutes=15.0, min_work_minutes=20.0, wait_capacity=0.0,
                 give_up_minutes=None, stall_minutes=10.0, tick_s=5.0, open_poll_s=10.0, status_every_s=30.0,
                 instance_count=None, instance_limit=GT.MAX_INSTANCES, count_ttl_s=20.0, instance_retry_s=30.0,
                 net_tries=8, net_wait_s=30.0, index_wait_s=60.0, cancel_grace_s=120.0, close_timeout_s=3600,
                 rate_window_s=600.0, reload_wait_s=180.0, deadline_unix=None, boot_minutes=0.0, shared_take=None,
                 fit_share=0.9, fatal_types=(), refused_limit=3, now=time.time, sleep=time.sleep,
                 log=print, hold=False, hold_idle_minutes=10.0):
        self.work = os.path.abspath(work)
        os.makedirs(self.work, exist_ok=True)
        self.adapter, self.backend_factory = adapter, backend_factory
        self.initial_max_gpus = int(max_gpus)
        # opt-in (None = as before): a worker added mid-run is costed only to the pool's hard deadline, plus its boot
        self.deadline_unix, self.boot_minutes = deadline_unix, float(boot_minutes)
        self.base_max_usd_arg = float(max_usd)
        # opt-in (GPU board): ``shared_take(wid)`` returns a backend on an offered warm host, or None to launch as today
        self.shared_take = shared_take
        self.max_usd, self.max_minutes, self.rate_usd_h = float(max_usd), float(max_minutes), float(hourly_usd)
        self.batch_minutes, self.min_work_minutes = float(batch_minutes), float(min_work_minutes)
        self.wait_capacity = float(wait_capacity)
        self.give_up_s = 60.0 * float(max(wait_capacity, 5.0) if give_up_minutes is None else give_up_minutes)
        self.stall_minutes = float(stall_minutes)
        self.tick_s, self.open_poll_s, self.status_every_s = float(tick_s), float(open_poll_s), float(status_every_s)
        self.instance_count, self.instance_limit, self.count_ttl_s = instance_count, int(instance_limit), \
            float(count_ttl_s)
        self.instance_retry_s, self.net_tries, self.net_wait_s = float(instance_retry_s), int(net_tries), \
            float(net_wait_s)
        self.index_wait_s, self.close_timeout_s, self.rate_window_s = float(index_wait_s), close_timeout_s, \
            float(rate_window_s)
        self.cancel_grace_s = float(cancel_grace_s)
        self.fit_share, self.fatal_types = float(fit_share), tuple(fatal_types)
        self.refused_limit, self.refused_seen = int(refused_limit), {}
        self.now, self.sleep, self._log = now, sleep, log
        self.cfg = adapter.cfg()
        self.queue = UnitQueue(self.work, lambda row: adapter.unit_minutes(row), now)
        self.lock = threading.RLock()
        self._log_lock = threading.Lock()
        self.workers = {}
        self.fatal = None
        self.started = self.ended = None
        self.last_live_at = None
        self.launch_note = ""
        self._said = {}
        self._count_cache = (0.0, None)
        self._done_events = collections.deque()
        self._status_at = 0.0
        self.progress = None
        self.max_gpus = self.initial_max_gpus
        self.units = self.queue.units
        self._crash = threading.Event()
        # hold-open mode (interplab/exp waves and interactive orders): an empty queue does not end the pool or send
        # live workers home; they wait up to ``hold_idle_minutes`` for ``add_units`` until ``release_hold``
        self._hold = threading.Event()
        if hold:
            self._hold.set()
        self.hold_idle_s = 60.0 * float(hold_idle_minutes)
        self.reload_wait_s = float(reload_wait_s)
        self.hold_log = []                       # hold on fail: one row per hold (since, until, reason, outcome)
        self._resume = dict(seq=0, dir=None, acks={})

    # -- small helpers
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S', time.gmtime(self.now()))} {msg}"
        with self._log_lock:
            try:
                self._log(line)
                with open(os.path.join(self.work, "pool.log"), "a") as fh:
                    fh.write(line + "\n")
            except Exception:   # noqa: BLE001  a log line never stops the pool
                pass

    def say_every(self, key, seconds, msg):
        if self.now() - self._said.get(key, -1e18) >= seconds:
            self._said[key] = self.now()
            self.log(msg)

    def event(self, kind, **kw):
        with open(os.path.join(self.work, "queue_events.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(t=round(self.now(), 3), event=kind, **kw), sort_keys=True, default=str) + "\n")

    def result_file(self, uid, name):
        return os.path.join(self.work, "results", uid, name)

    def stopping(self):
        """STOP or CANCEL: claim and launch nothing new."""
        return os.path.exists(os.path.join(self.work, "STOP")) or os.path.exists(os.path.join(self.work, "CANCEL"))

    def cancelling(self):
        """CANCEL, or a hold on fail: also cut the orders running now (``Worker._cut``)."""
        return os.path.exists(os.path.join(self.work, "CANCEL")) or self.held()

    def held(self):
        """A hold on fail is on (``HOLD`` in the work dir) and no stop has ended it."""
        return os.path.exists(os.path.join(self.work, "HOLD")) and not os.path.exists(os.path.join(self.work, "STOP"))

    def hold_info(self):
        return cio.read_json(os.path.join(self.work, "HOLD"), None, missing_ok=True)

    def _end_hold(self, outcome):
        with self.lock:
            if self.hold_log and self.hold_log[-1].get("outcome") is None:
                self.hold_log[-1].update(outcome=outcome, ended=round(self.now(), 3))
        try:
            os.remove(os.path.join(self.work, "HOLD"))
        except OSError:
            pass
        self.event("hold_end", outcome=outcome)

    def hold_on_fail(self, reason, minutes, requeue=()):
        """A cancel that keeps the booted GPUs (see the module doc). Returns the hold document, or None when it cannot
        hold (no live worker, or less than 2 minutes of any host's time left): then it is a plain ``cancel``. The cut
        units and the ``requeue`` units (finished, but with a failed result) go back to pending."""
        with self.lock:
            live = self.by_state("live")
            left = [w.time_left_s() - 120.0 for w in live]
            hold_s = min([60.0 * float(minutes)] + left) if live else 0.0
            if hold_s <= 0 or self.stopping() or self.fatal:
                self.cancel(reason)
                return None
            now = self.now()
            doc = dict(reason=reason, minutes=round(hold_s / 60.0, 3), since=round(now, 3), until=round(now + hold_s, 3),
                       workers=[w.wid for w in live], hourly_usd=max(w.rate for w in live),
                       requeued=sorted(requeue))
            nm_orders.atomic_json(os.path.join(self.work, "HOLD"), doc)
            self.hold_log.append(dict(reason=reason, since=doc["since"], until=doc["until"], outcome=None))
            n = self.queue.reopen(list(requeue), "hold on fail: " + reason)
        self.log(f"hold on fail: {reason}; GPUs held up to {hold_s / 60:.2f} min, {n} finished units reopened")
        self.event("hold", reason=reason, minutes=doc["minutes"], reopened=n)
        return doc

    def resume(self, code_dir):
        """End a hold on fail by going on: every live worker uploads the code files from ``code_dir`` and reloads its
        host; when all did, the hold is lifted and the pending units run. Returns ``dict(ok, errors)``; on a failed
        upload or reload the hold stays (fix and resume again, or cancel). When a worker's code checks refused the files,
        ``problems`` holds its full list of findings."""
        if not self.held():
            return dict(ok=False, errors={"pool": "not held"})
        with self.lock:
            self._resume = dict(seq=self._resume["seq"] + 1, dir=os.path.abspath(code_dir), acks={})
            need = {w.wid for w in self.by_state("live")}
            rs = self._resume
        end = self.now() + self.reload_wait_s + 60.0
        while not need <= set(rs["acks"]) and self.now() < end and self.held():
            need &= {w.wid for w in self.by_state("live")}    # a worker that left (closed, failed) is not waited for
            if not need:
                return dict(ok=False, errors={"pool": "no live worker is held"})
            self.sleep(self.tick_s)
        errors = {w: a.get("error") for w, a in rs["acks"].items() if not a.get("ok")}
        errors.update({w: "no answer" for w in need - set(rs["acks"])})
        # every problem a check found, in full (an error line is cut short); each names a file and a variable, never a value
        problems = {w: list(a["problems"]) for w, a in rs["acks"].items() if not a.get("ok") and a.get("problems")}
        if errors or not self.held():
            out = dict(ok=False, errors=errors or {"pool": "the hold ended meanwhile"})
            return dict(out, problems=problems) if problems else out
        self._end_hold("resumed")
        self.log(f"hold lifted: resumed from {code_dir}")
        return dict(ok=True, errors={})

    def _wait_held(self, w):
        """One tick of a worker idle under a hold: None to keep waiting, or the reason to leave. A timeout (or too little
        time left on the host) writes STOP, so the pool closes every host as for any stop and launches none."""
        if self.stopping():
            return "stop file"
        rs = self._resume
        if rs["seq"] > w.resume_seen:
            w.resume_seen = rs["seq"]
            rs["acks"][w.wid] = w._apply_resume(rs["dir"])
            return None
        info = self.hold_info() or {}
        if self.now() > float(info.get("until") or 0) or w.time_left_s() < 120:
            self._end_hold("timeout")
            write_stop(self.work, "hold on fail ended: no resume in time")
            self.log("hold on fail timed out: closing the held GPUs")
            return "hold timed out"
        self.sleep(self.tick_s)
        return None

    def cancel(self, reason="cancelled"):
        """Stop claiming and launching, and cut every running order (see the module doc). Idempotent."""
        write_cancel(self.work, reason)
        if not getattr(self, "_cancel_logged", False):
            self._cancel_logged = True
            self.log(f"cancel: {reason}; running orders are cut")
            self.event("cancel", reason=reason)

    def read_max_gpus(self):
        d = cio.read_json(os.path.join(self.work, "max_gpus.json"), None, missing_ok=True)
        try:
            n = int(d["max_gpus"]) if isinstance(d, dict) else None
        except (KeyError, TypeError, ValueError):
            n = None
        if n is not None and n >= 0:
            if n != self.max_gpus:
                self.log(f"max_gpus {self.max_gpus} -> {n} (max_gpus.json)")
            self.max_gpus = n
        return self.max_gpus

    def read_max_usd(self):
        """``max_usd.json`` (``set-max-usd``): ``add_usd`` is added to the ``--max-usd`` the pool started with, so a
        running pool can take another GPU. Absent file: unchanged."""
        d = cio.read_json(os.path.join(self.work, "max_usd.json"), None, missing_ok=True)
        try:
            add = float(d["add_usd"]) if isinstance(d, dict) else 0.0
        except (KeyError, TypeError, ValueError):
            add = 0.0
        new = self.base_max_usd_arg + max(add, 0.0)
        if abs(new - self.max_usd) > 1e-9:
            self.log(f"max_usd {self.max_usd:.2f} -> {new:.2f} (max_usd.json)")
            self.max_usd = new
        return self.max_usd

    def stall_seconds(self, minutes_of_units):
        """The limit for a batch with no finished unit: ``--stall-minutes``, at least 1.5 x its longest unit."""
        longest = max(minutes_of_units) if minutes_of_units else 0.0
        return max(self.stall_minutes, 1.5 * longest) * 60.0

    def unit_done(self, uid):
        with self.lock:
            self._done_events.append((self.now(), self.queue.minutes[uid]))
        if self.progress is not None:
            c = self.queue.counts()
            self.progress.set(c["done"] + c["failed"], note=f"{c['done']} done, {c['failed']} failed")

    # -- workers
    def by_state(self, *states):
        with self.lock:
            return [w for w in self.workers.values() if w.state in states]

    def live_like(self):
        with self.lock:
            return [w for w in self.workers.values() if w.state in OPEN_STATES]

    def should_retire(self, w):
        """True when more workers are live than ``max_gpus`` and ``w`` is among the newest of them."""
        with self.lock:
            live = sorted((x for x in self.workers.values() if x.state == "live"), key=lambda x: x.opened_at or 0)
            excess = len(live) - self.max_gpus
            return excess > 0 and w in live[len(live) - excess:]

    def holding(self):
        return self._hold.is_set() and not self.stopping() and not self.fatal

    def release_hold(self):
        """End hold-open mode: workers leave once the queue is empty, and the pool ends."""
        self._hold.clear()

    def add_units(self, rows):
        """Add units to a running pool (new ids only; returns how many were added). Used with ``hold``."""
        path = os.path.join(self.work, f"add_{os.getpid()}_{threading.get_ident()}.jsonl")
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        try:
            with self.lock:
                n = self.queue.load(path)
                if self.progress is not None:
                    self.progress.total = len(self.queue.units)
        finally:
            os.remove(path)
        return n

    def claim_batch(self, w):
        """(reason, ids): the next batch for worker ``w``, or why it should leave. In hold-open mode a worker waits
        for new units instead of leaving at an empty queue, up to ``hold_idle_minutes``."""
        t_hold = None
        while self.held():
            t_hold = t_hold or self.now()
            why = self._wait_held(w)
            if why:
                w.held_s += self.now() - t_hold
                return why, None
        if t_hold is not None:
            w.held_s += self.now() - t_hold
        idle_since = self.now()
        while True:
            why, ids = self._claim_once(w)
            if why == "held":        # a hold on fail began between the checks: wait it out above
                return self.claim_batch(w)
            if ids is not None or why != "queue empty" or not self.holding():
                return why, ids
            if self.held():          # a hold on fail began while this worker idled for new units
                return self.claim_batch(w)
            if self.now() - idle_since > self.hold_idle_s:
                return "held idle too long", None
            if w.time_left_s() < 120:
                return "queue empty; too little time left to wait", None
            self.sleep(self.tick_s)

    def _claim_once(self, w):
        with self.lock:
            if self.stopping():
                return "stop file", None
            if self.held():
                return "held", None
            if self.fatal:
                return "pool error", None
            if self.should_retire(w):
                return "max_gpus lowered", None
            if self.queue.counts()["pending"] == 0:
                return "queue empty", None
            fit = max(w.time_left_s() / 60.0, 0.0) * self.fit_share
            n = w.batches + 1
            ids = self.queue.claim(w.wid, f"{w.wid}-b{n:04d}", self.batch_minutes, fit)
            if not ids:
                return "no unit fits its time left", None
            return "", ids

    def refused_by_launch(self, e, error):
        """True on the ``refused_limit``-th ``LaunchRefused`` with the same text. A refusal (the host holds older files
        than the run folder, a pin mismatch) repeats at once for each new worker, so without this the pool boots workers
        in a loop, a few seconds apart (several workers in a row). Any other error, or a different text, does not count."""
        from interplab.infra import backends
        if not isinstance(e, backends.LaunchRefused):
            return False
        with self.lock:
            self.refused_seen[error] = self.refused_seen.get(error, 0) + 1
            return self.refused_seen[error] >= self.refused_limit

    def next_wid(self):
        wroot = os.path.join(self.work, "workers")
        names = list(self.workers) + (os.listdir(wroot) if os.path.isdir(wroot) else [])
        nums = [int(m.group(1)) for m in (re.match(r"^w(\d+)$", x) for x in names) if m]
        return f"w{max(nums, default=0) + 1:02d}"

    def start_worker(self, wid=None, resumed=False):
        with self.lock:
            wid = wid or self.next_wid()
            w = Worker(self, wid, resumed)
            self.workers[wid] = w
        w.start()
        return w

    # -- money
    def committed_usd(self, extra_new=0):
        """The worst case: closed workers at their receipts, every other at its hard limit, plus ``extra_new`` new."""
        with self.lock:
            total = sum(w.cost_usd() for w in self.workers.values())
            return total + extra_new * self.new_worker_minutes() / 60.0 * self.rate_usd_h

    def new_worker_minutes(self):
        """Minutes a new worker is costed at: ``max_minutes``, or with ``deadline_unix`` set the minutes left to it plus
        ``boot_minutes`` (never above ``max_minutes``, never below 0)."""
        if self.deadline_unix is None:
            return self.max_minutes
        left = max(0.0, (float(self.deadline_unix) - self.now()) / 60.0)
        return min(self.max_minutes, left + self.boot_minutes)

    def spent_usd(self):
        with self.lock:
            return sum(w.accrued_usd(self.now()) for w in self.workers.values())

    # -- launch decisions
    def instances_on_account(self):
        if self.instance_count is None:
            return None
        t, v = self._count_cache
        if v is None or self.now() - t > self.count_ttl_s:
            try:
                v = int(self.instance_count())
            except Exception as e:   # noqa: BLE001  a count that cannot be read blocks the launch
                raise GT.InstanceLimit(f"could not count live GPU instances ({repr(e)[:200]}); nothing launched")
            self._count_cache = (self.now(), v)
        return v

    def worth_launch(self):
        """(ok, why). The first GPU always launches when there is any work. An extra GPU needs more than
        ``--min-work-minutes`` of unclaimed work left after one batch for each GPU still booting."""
        with self.lock:
            pending = self.queue.pending_minutes()
            if pending <= 0:
                return False, "no unclaimed work"
            if not self.live_like():
                return True, ""
            booting = len(self.by_state("launching"))
            avail = pending - booting * self.batch_minutes
            if avail > self.min_work_minutes + 1e-9:
                return True, ""
            return False, (f"not worth another boot: {pending:.1f} min unclaimed, less {booting} booting x "
                           f"{self.batch_minutes:.0f} min batch = {avail:.1f} min, threshold {self.min_work_minutes:.1f}")

    def can_launch(self):
        """``(ok, why, retry)`` for one more worker now. ``retry``: the block may lift by itself (the account's
        instance limit, ``max_gpus`` at 0), so a pool with no GPU waits instead of ending."""
        with self.lock:
            if self.stopping():
                return False, "stop file", False
            if self.held():
                return False, "held after a failed check", False
            if self.fatal:
                return False, f"pool error: {self.fatal}", False
            n_open = len(self.live_like())
            if n_open >= self.max_gpus:
                return False, f"{n_open} GPUs up or booting; max_gpus {self.max_gpus}", self.max_gpus == 0
            ok, why = self.worth_launch()
            if not ok:
                return False, why, False
            if n_open == 0 and self.now() - self.last_live_at > self.give_up_s:
                return False, f"no GPU for {self.give_up_s / 60:.0f} minutes; giving up", False
            new = self.committed_usd(extra_new=1)
            if new > self.max_usd + 1e-9:
                return False, (f"--max-usd {self.max_usd:.2f}: worst case with one more worker would be {new:.2f} "
                               f"({self.committed_usd():.2f} committed + "
                               f"{self.new_worker_minutes() / 60 * self.rate_usd_h:.2f})"), False
            booting = len(self.by_state("launching"))
            try:
                n_acc = self.instances_on_account()
            except GT.InstanceLimit as e:
                return False, str(e), True
            if n_acc is not None and n_acc + booting >= self.instance_limit:
                return False, (f"{n_acc} instances live on the account and {booting} of ours booting; limit "
                               f"{self.instance_limit} (the user's limit on GPU instances)"), True
            return True, "", False

    # -- the tick
    def tick(self):
        self.read_max_gpus()
        self.read_max_usd()
        with self.lock:
            if self.by_state("live"):
                self.last_live_at = self.now()
        while True:
            ok, why, _ = self.can_launch()
            if not ok:
                self.launch_note = why
                if len(self.live_like()) < self.max_gpus:
                    self.say_every("launch", 60, f"no launch: {why}")
                break
            w = self.start_worker()
            self.launch_note = f"launched {w.wid}"
            self.log(f"launching {w.wid} ({len(self.live_like())} of max {self.max_gpus}; "
                     f"{self.queue.pending_minutes():.0f} min unclaimed)")
        self.write_status()

    def finished(self):
        with self.lock:
            if self.live_like() or self.holding():
                return False
            if not self.queue.unfinished():
                return True
            ok, why, retry = self.can_launch()
            self.final_note = why
            return not ok and not retry

    # -- run
    def start(self, units_path=None):
        self.started = self.now()
        self.last_live_at = self.started
        added = self.queue.load(units_path)
        os.makedirs(os.path.join(self.work, "workers"), exist_ok=True)
        if not os.path.exists(os.path.join(self.work, "max_gpus.json")):
            cio.write_json(os.path.join(self.work, "max_gpus.json"), dict(max_gpus=self.initial_max_gpus))
        else:
            self.read_max_gpus()
        self.read_max_usd()
        from interplab.common.progress import Progress
        c = self.queue.counts()
        self.progress = Progress(os.path.join(self.work, "progress.json"), total=len(self.queue.units), every_s=60,
                                 label="gpu pool units", done=c["done"] + c["failed"])
        self.log(f"pool: {len(self.queue.units)} units ({c['done']} done, {c['failed']} failed, {c['pending']} pending, "
                 f"{c['claimed']} claimed), {self.queue.remaining_minutes():.0f} min of work, max_gpus {self.max_gpus}")
        self._resume_workers()
        return added

    def _resume_workers(self):
        """Re-attach every worker slot whose session is still recorded open; give back units claimed by others."""
        wroot = os.path.join(self.work, "workers")
        keep = set()
        for wid in sorted(os.listdir(wroot)):
            st = cio.read_json(os.path.join(wroot, wid, "session.json"), {}, missing_ok=True) or {}
            wj = cio.read_json(os.path.join(wroot, wid, "worker.json"), {}, missing_ok=True) or {}
            if st.get("status") not in ("open", "launching") or wj.get("state") == "closed":
                continue
            if st.get("status") == "launching" and not self.queue.unfinished():
                continue
            keep.add(wid)
        for uid in self.queue.unfinished():
            s = self.queue.st[uid]
            if s["state"] == "claimed" and s.get("worker") not in keep:
                self.queue.release([uid], "free", "claimed by a worker that is not running")
        for wid in sorted(keep):
            self.log(f"re-attaching worker {wid}")
            self.start_worker(wid, resumed=True)

    def run(self, units_path=None):
        self.start(units_path)
        try:
            while True:
                if self._crash.is_set():
                    raise Crashed()
                self.tick()
                if self.finished():
                    break
                self.sleep(self.tick_s)
        finally:
            if not self._crash.is_set():
                self.end()
        return self.summary()

    def crash(self):
        """Tests only: see ``Crashed``."""
        self._crash.set()

    def end(self):
        """Wait for workers still closing, write the final status and the pool receipt."""
        with self.lock:
            ws = list(self.workers.values())
        for w in ws:
            if w.thread is not None:
                w.thread.join(timeout=self.close_timeout_s)
        self.ended = self.now()
        self.write_status(force=True)
        self.write_receipt()
        if self.progress is not None:
            self.progress.close(error=self.fatal)
        c = self.queue.counts()
        self.log(f"pool ended: {c['done']} done, {c['failed']} failed, {c['pending'] + c['claimed']} left; "
                 f"{self.committed_usd():.2f} USD (receipts, hard limits for the unknown)")

    # -- status and receipts
    def rate_and_eta(self):
        now = self.now()
        with self.lock:
            while self._done_events and now - self._done_events[0][0] > self.rate_window_s:
                self._done_events.popleft()
            ev = list(self._done_events)
        if not ev:
            return None, None
        span = max(now - ev[0][0], 1.0) if len(ev) > 1 else max(now - (self.started or now), 1.0)
        span = max(span, 1.0)
        per_min_units = len(ev) / span * 60.0
        mins = sum(m for _, m in ev) / span * 60.0   # estimated GPU minutes finished per wall minute
        rem = self.queue.remaining_minutes()
        return round(per_min_units, 3), (None if mins <= 0 else round(rem / mins, 1))

    def status(self):
        now = self.now()
        c = self.queue.counts()
        rate, eta = self.rate_and_eta()
        with self.lock:
            ws = []
            for w in self.workers.values():
                r = w.record()
                r["last_unit_s_ago"] = None if w.last_done_at is None else round(now - w.last_done_at, 1)
                r["minutes_left"] = None if w.state != "live" else round(w.time_left_s() / 60.0, 1)
                r["usd_so_far"] = _usd(w.accrued_usd(now))
                ws.append(r)
            return dict(schema=SCHEMA, work=self.work, pid=os.getpid(), updated=round(now, 3),
                        updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), started=self.started,
                        ended=self.ended, stopping=self.stopping(), cancelling=self.cancelling(), fatal=self.fatal,
                        hold=self.hold_info() if self.held() else None,
                        max_gpus=self.max_gpus,
                        units=c, units_total=len(self.queue.units),
                        remaining_gpu_minutes=round(self.queue.remaining_minutes(), 1),
                        unclaimed_gpu_minutes=round(self.queue.pending_minutes(), 1),
                        rate_units_per_min=rate, eta_min=eta, workers=ws,
                        workers_live=len(self.by_state("live")), workers_booting=len(self.by_state("launching")),
                        usd_so_far=_usd(self.spent_usd()), usd_projected_worst_case=_usd(self.committed_usd()),
                        max_usd=self.max_usd, launch_note=self.launch_note,
                        failed_units=self.queue.failed())

    def write_status(self, force=False):
        now = self.now()
        if not force and now - self._status_at < min(self.status_every_s, 55.0):
            return
        self._status_at = now
        try:
            nm_orders.atomic_json(os.path.join(self.work, "pool_status.json"), self.status())
        except Exception as e:   # noqa: BLE001  a status write never stops the pool
            self.log(f"status write failed: {repr(e)[:200]}")

    def write_receipt(self):
        with self.lock:
            ws = sorted(self.workers.values(), key=lambda w: w.wid)
            rows = [dict(worker=w.wid, state=w.state, type=w.type, hourly_usd=w.rate, units_done=w.units_done,
                         cost_usd=_usd(w.cost_usd()), cost_unknown=bool((w.cost or {}).get("cost_unknown"))
                         or not w.closed_ok, closed=bool(w.closed_ok), reason=w.reason, error=w.error,
                         held_minutes=round(w.held_s / 60.0, 3), hold_usd=_usd(w.held_s / 3600.0 * w.rate))
                    for w in ws]
        c = self.queue.counts()
        unknown = [r["worker"] for r in rows if r["cost_unknown"]]
        out = dict(format_version=1, schema=SCHEMA, work=self.work, started=self.started, ended=self.ended,
                   total_usd=_usd(sum(r["cost_usd"] or 0 for r in rows)), max_usd=self.max_usd,
                   held_minutes=round(sum(r["held_minutes"] for r in rows), 3),
                   hold_usd=_usd(sum(r["hold_usd"] or 0 for r in rows)), holds=list(self.hold_log),
                   cost_unknown_workers=unknown, workers=rows, units=c, units_total=len(self.queue.units),
                   failed_units=self.queue.failed(),
                   leftover_units=[u for u in self.queue.unfinished()][:200],
                   note=("total_usd adds each worker's receipt cost (cost_upper_bound_usd); a worker with an unknown "
                         "cost counts at its hard limit. receipts/<worker>.json holds each worker's receipt."))
        cio.write_json(os.path.join(self.work, "pool_receipt.json"), out)
        return out

    def summary(self):
        c = self.queue.counts()
        r = self.write_receipt()
        return dict(units=c, total_usd=r["total_usd"], held_minutes=r["held_minutes"], hold_usd=r["hold_usd"],
                    fatal=self.fatal,
                    left=c["pending"] + c["claimed"], why_stopped=getattr(self, "final_note", ""))

    def dump_stacks(self, w, path, why):
        """The pool's thread stacks and the host's status.json, into ``path``."""
        try:
            with open(path, "w") as fh:
                fh.write(f"worker {w.wid}: {why}\n\n-- pool threads --\n")
                fh.flush()
                faulthandler.dump_traceback(file=fh, all_threads=True)
                fh.write("\n-- host status.json --\n")
                try:
                    fh.write(w.hs.t.jget("status.json").decode()[:4000] if w.hs is not None else "")
                except Exception as e:   # noqa: BLE001
                    fh.write(f"(not readable: {repr(e)[:200]})")
        except Exception as e:   # noqa: BLE001  a dump never stops the pool
            self.log(f"stack dump failed: {repr(e)[:200]}")


# ------------------------------------------------------------------------------------------- one-GPU order session
class OrderFailed(RuntimeError):
    pass


def stage_key(kind, args):
    """``<kind>-<first 16 hex of sha256 of the args>``: the same order twice is one stage."""
    return f"{kind}-{hashlib.sha256(json.dumps(args, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]}"


class OrderSession:
    """The pool's one-GPU order session (``--max-gpus 1``, the default): a driver whose step sends whole orders one at a
    time (``run(kind, args) -> main JSON``) holds one host open through the same ``gpu_transport.HostSession`` a pool
    worker uses. A session recorded in the state layout below re-attaches:

    - ``<work>/session.json`` holds the planned session info, written BEFORE the launch starts, and ``stages`` (stage key
      to orders-file numbers), written with the orders file fixed locally before anything is sent, so a restart sends
      nothing twice. A dead session is recorded in ``lost`` and a new one opened (a recovery for the ledger).
    - ``time_left()`` is opened_at + max_minutes - the job's deadline margin - now.
    - ``run_full`` also returns the order's result files (checked by size and sha256 as the handshake fetched them).

    A step with a unit list and an adapter runs on 1..N GPUs through :class:`Pool` instead."""
    POLL_S = 10

    def __init__(self, work, cfg, backend, max_minutes, log=print, sleep=time.sleep, now=time.time, tick=None,
                 poll_s=None):
        self.work, self.cfg, self.backend, self.max_minutes, self.log = work, cfg, backend, float(max_minutes), log
        self._sleep, self._now = sleep, now
        self.tick = float(tick if tick is not None else cfg["pool.tick_seconds"])
        self.poll_s = self.POLL_S if poll_s is None else poll_s
        os.makedirs(work, exist_ok=True)
        self.st_path = os.path.join(work, "session.json")
        self.session = self.hs = None
        self.host = GT.HostSession(self.st_path, os.path.join(work, "hs"), backend, cfg, self.max_minutes,
                                   closed="fresh", label="session", log=log, now=now, sleep=sleep, poll_s=self.poll_s,
                                   extra=dict(max_minutes=self.max_minutes))

    def open(self):
        """Attach to the recorded session, or launch one. Returns True once the host answers."""
        self.session, self.hs = self.host.open()
        self.log(f"session open ({self.host.run_id})")
        return True

    def time_left(self):
        """Seconds until the session's deadline, less the job's margin (a conservative bound for the planning gate)."""
        return self.host.time_left()

    def submit(self, kind, args):
        """Fix the order locally, record it, send it; return its stage key. Idempotent: the same order is one stage."""
        if self.hs is None:
            raise RuntimeError("open() the session first")
        key = stage_key(kind, args)
        st = self.host.state()
        if key not in st["stages"]:
            GT.fix_stage(self.hs, st["stages"], key, [(kind, args)], self.cfg.hash)
            self.host.put(st)                                          # fixed locally and recorded before it is sent
        for n in st["stages"][key]:
            self.hs.send_orders(n)
        return key

    def run(self, kind, args, timeout=None):
        key = self.submit(kind, args)
        nums = self.host.state()["stages"][key]
        GT.wait_indexes(self.session, self.hs, nums, tick=self.tick, timeout=timeout, key=key,
                        ended=f"the session ended before {kind} finished", now=self._now, sleep=self._sleep)
        o = self.hs.indexed[str(nums[0])]["orders"][0]
        if o["status"] != "done":
            raise OrderFailed(f"{kind} {o['status']}: {str(o.get('traceback'))[-800:]}")
        return GT.main_result(self.hs, o)

    def run_full(self, kind, args, timeout=None):
        """``run`` plus the order index's result list and the results directory (for ``tensor.verify``)."""
        doc = self.run(kind, args, timeout)
        n = self.host.state()["stages"][stage_key(kind, args)][0]
        return doc, list(self.hs.indexed[str(n)]["results"]), self.hs.results_dir

    def close(self):
        """Stop file, then wait for the instance to end; never raises (a failure leaves the session open in state)."""
        if self.session is None:
            return None
        info = self.host.close(self.session, self.hs)
        if info is None:
            return None
        self.log(f"session closed: {info}")
        self.session = self.hs = None
        return info


# ------------------------------------------------------------------------------------------------------ the CLI
def parse_types(items, default_usd=None):
    """``TYPE[:USD_PER_HOUR]`` items to ([types], worst hourly price)."""
    types, rates = [], []
    for it in items or []:
        t, _, usd = it.partition(":")
        types.append(t)
        if usd:
            rates.append(float(usd))
    if default_usd is not None:
        rates.append(float(default_usd))
    return types, (max(rates) if rates else None)


def make_shared_take(a, cfg, files, one_worker_usd, log=None):
    """The pool's ``shared_take`` when the GPU board is on (``INTERPLAB_GPU_BOARD``), else None: before a worker launches it
    looks at the board's offers and takes a fitting warm host (``gpu_handoff.auto_take``), which the worker then uses
    through a shared-host backend. ``--no-shared-take`` turns it off for the run. The taker's cap is one worker's
    ``--max-minutes`` and its USD, counted from the hand-over."""
    from interplab.infra import gpu_board as GB
    if not GB.enabled():
        return None
    board = GB.board_or_none()
    if board is None:
        return None
    from interplab.infra import gpu_handoff as GH
    from interplab.infra import shared_host as SH
    log = log or print
    types = [t.split(":")[0] for t in (getattr(a, "gpu_types", None) or [])] or None

    def take(wid):
        got = GH.auto_take(board, files=files, cfg=cfg, step=os.path.basename(os.path.abspath(a.work)),
                           reserved_usd=min(float(a.max_usd), one_worker_usd), max_minutes=a.max_minutes,
                           batch_minutes=a.batch_minutes, workdir=os.path.abspath(a.work), allowed_types=types, log=log)
        if got is None:
            return None
        be = SH.SharedBackend(got["dir"], cfg, files, GT.study_name(os.path.join(a.work, "sessions")),
                              max_usd=min(float(a.max_usd), one_worker_usd))
        be.launch_path = got["path"]
        return be

    return take


def step_backend_factory(kind, cfg, root, **kw):
    """One backend per worker, each made as a single-session driver makes its own (``gpu_transport.make_backend``), so a
    worker launches, caps, fetches and closes exactly as that driver's one session does today."""
    return lambda wid: GT.make_backend(kind, cfg, root, **kw)


def run_args(ap):
    ap.add_argument("--work", required=True)
    ap.add_argument("--units", help="units.jsonl: one JSON row per unit with a unit_id (required the first time)")
    ap.add_argument("--adapter", required=True, help="module:name of the experiment's adapter")
    ap.add_argument("--adapter-arg", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--max-gpus", type=int, required=True)
    ap.add_argument("--gpu-types", nargs="*", default=[], metavar="TYPE[:USD/h]",
                    help="instance types, cheapest first; a price after the colon sets the worst-case rate")
    ap.add_argument("--hourly-usd", type=amount, default=None, help="worst-case price per GPU hour (default: highest "
                                                                   "price in --gpu-types, else the config's)")
    ap.add_argument("--backend", choices=["lambda", "local", "fake-lambda"], default="lambda")
    paid.add_flag(ap)
    ap.add_argument("--allow-launch", action="store_true",
                    help="only the session that holds the user's approval, after the go-ahead and the budget reservation (a launch spends money)")
    ap.add_argument("--wait-capacity", type=amount, default=0, help="minutes each launch attempt searches for capacity "
                                                                   "(polls every 5 s); required for lambda")
    ap.add_argument("--no-shared-take", action="store_true",
                    help="do not take another session's offered warm GPU: always launch")
    ap.add_argument("--max-usd", type=amount, required=True, help="worst-case spend of the whole pool, boots included")
    ap.add_argument("--max-minutes", type=amount, required=True, help="each worker's hard limit, from its launch request")
    ap.add_argument("--batch-minutes", type=amount, default=15.0)
    ap.add_argument("--min-work-minutes", type=amount, default=20.0)
    ap.add_argument("--stall-minutes", type=amount, default=10.0)
    ap.add_argument("--tick-seconds", type=amount, default=5.0)
    ap.add_argument("--poll-seconds", type=amount, default=10.0, help="host reachability poll after a launch")
    ap.add_argument("--python", default=None, help="the interpreter of a local host")
    return ap


def build_pool(a, **over):
    adapter = load_adapter(a.adapter, parse_options(a.adapter_arg))
    check_adapter(adapter)
    cfg = adapter.cfg()
    types, rate = parse_types(a.gpu_types, a.hourly_usd)
    if rate is None:
        try:
            rate = float(cfg["host.hourly_usd"])
        except Exception:   # noqa: BLE001
            raise SystemExit("give --hourly-usd or a price in --gpu-types (TYPE:USD): the pool must project its spend")
    if a.backend == "lambda":
        paid.require(getattr(a, "experimental", False))      # first: before any ledger read or network call
        if not (a.allow_launch and a.wait_capacity):
            raise SystemExit("a Lambda run needs --allow-launch and --wait-capacity <minutes> (AGENTS.md), after the "
                             "the user's go-ahead and the ledger reservation")
    one = a.max_minutes / 60 * rate
    if one > a.max_usd + 1e-9:
        raise SystemExit(f"--max-minutes {a.max_minutes:g} at {rate:.2f} USD/h is {one:.2f} USD for one worker, above "
                         f"--max-usd {a.max_usd:g}")
    files = list(adapter.host_files() if hasattr(adapter, "host_files") else GT.host_files())
    from interplab.infra import backends
    kw = dict(max_gpus=a.max_gpus, max_usd=a.max_usd, max_minutes=a.max_minutes, hourly_usd=rate,
              batch_minutes=a.batch_minutes, min_work_minutes=a.min_work_minutes,
              wait_capacity=a.wait_capacity, stall_minutes=a.stall_minutes, tick_s=a.tick_seconds,
              open_poll_s=a.poll_seconds, fatal_types=(backends.LaunchRefused,),
              instance_count=GT.live_instance_count if a.backend == "lambda" else None)
    if a.backend == "lambda" and not getattr(a, "no_shared_take", False):
        kw["shared_take"] = make_shared_take(a, cfg, files, one)
    kw.update(over)
    factory = step_backend_factory(a.backend, cfg, os.path.join(a.work, "sessions"), allow=a.allow_launch,
                                   wait_capacity=a.wait_capacity, hourly_usd=rate, python=a.python, files=files,
                                   max_usd=min(a.max_usd, one) if a.backend == "lambda" else None,
                                   types=types or None)      # --gpu-types names the launch's types (else the config's)
    pool = Pool(a.work, adapter, factory, **kw)
    return pool


def cmd_run(a):
    pool = build_pool(a)
    if a.units is None and not os.path.exists(os.path.join(pool.work, "units.jsonl")):
        raise SystemExit("--units units.jsonl is needed the first time")
    out = pool.run(a.units)
    print(json.dumps(out, indent=1, default=str))
    return 0 if not out["left"] and not out["units"]["failed"] and not out["fatal"] else 3


def cmd_status(a):
    p = os.path.join(a.work, "pool_status.json")
    st = cio.read_json(p, None, missing_ok=True)
    if not st:
        raise SystemExit(f"{p} not found: has `run` been started with this --work?")
    age = time.time() - float(st["updated"])
    c = st["units"]
    print(f"units: {c['done']} done, {c['claimed']} claimed, {c['pending']} pending, {c['failed']} failed "
          f"of {st['units_total']}; {st['remaining_gpu_minutes']} GPU-min left; rate {st['rate_units_per_min']}/min, "
          f"ETA {st['eta_min']} min")
    print(f"GPUs: {st['workers_live']} live, {st['workers_booting']} booting, max_gpus {st['max_gpus']}"
          f"{', STOPPING' if st['stopping'] else ''}; USD so far {st['usd_so_far']}, worst case "
          f"{st['usd_projected_worst_case']} of {st['max_usd']}")
    for w in st["workers"]:
        print(f"  {w['worker']}: {w['state']:9} {w['type'] or '-':20} units {w['units_done']:4} batch "
              f"{w['batch'] or '-'}  left {w.get('minutes_left')} min  {w.get('usd_so_far')} USD  {w['reason'] or ''}")
    if st["failed_units"]:
        print("failed units:", ", ".join(f["unit_id"] for f in st["failed_units"][:20]))
    if st["launch_note"]:
        print("launch:", st["launch_note"])
    if not st["ended"] and age > 180:
        print(f"WARNING: the status is {age / 60:.1f} minutes old; the pool process may be down. Run the same `run` "
              "command again to re-attach and resume.")
    if a.json:
        print(json.dumps(st, indent=1, default=str))
    return st


def cmd_stop(a):
    open(os.path.join(a.work, "STOP"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("STOP written: current batches finish, nothing new is claimed or launched")


def cmd_cancel(a):
    write_cancel(a.work, "cancel command")
    print("CANCEL written: running orders are cut, finished units kept, the rest go back to pending; GPUs close")


def cmd_set_max_gpus(a):
    cio.write_json(os.path.join(a.work, "max_gpus.json"), dict(max_gpus=int(a.n)))
    print(f"max_gpus.json set to {a.n}; the running pool reads it on its next tick")


def cmd_set_max_usd(a):
    if a.add_usd < 0:
        raise SystemExit("add_usd must be >= 0 (the pool never lowers its cap this way)")
    cio.write_json(os.path.join(a.work, "max_usd.json"), dict(add_usd=float(a.add_usd)))
    print(f"max_usd.json: --max-usd raised by {a.add_usd:g} USD; the running pool reads it on its next tick. "
          "Only for money the user has approved and the ledger reserved.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run_args(sub.add_parser("run", help="run (or resume) the pool until the queue is done"))
    s = sub.add_parser("status")
    s.add_argument("--work", required=True)
    s.add_argument("--json", action="store_true")
    t = sub.add_parser("stop")
    t.add_argument("--work", required=True)
    c = sub.add_parser("cancel")
    c.add_argument("--work", required=True)
    m = sub.add_parser("set-max-gpus")
    m.add_argument("--work", required=True)
    m.add_argument("n", type=int)
    u = sub.add_parser("set-max-usd", help="raise --max-usd of a running pool by ADD_USD (approved, reserved money only)")
    u.add_argument("--work", required=True)
    u.add_argument("add_usd", type=amount)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "status": cmd_status, "stop": cmd_stop, "cancel": cmd_cancel,
            "set-max-gpus": cmd_set_max_gpus, "set-max-usd": cmd_set_max_usd}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
