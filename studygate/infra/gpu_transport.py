"""One shared transport for a long-lived GPU host: record, launch or re-attach, wait, send orders, read results, close.

The session code lives here once: ``gpu_pool.OrderSession`` and the pool's workers delegate to it, and keep their
own names, state files and log text.

Layers, bottom up (none is copied here):

- ``studygate/infra/lambda_session.py``: one Lambda instance: boot script, watchdog at the hard deadline, termination
  check and receipt (``termination_verified``, ``cost_upper_bound_usd``).
- ``studygate/core/launch.py start --wait-capacity M --max-minutes N``: waits for capacity, then starts the session,
  the watchdog and the side fetcher.
- A backend: ``backends.LambdaBackend``/``backends.LambdaWaitBackend`` (Lambda: ``launch.py`` with ``--wait-capacity``,
  prelaunch checks, the cost-cap controller), ``backends.LocalBackend`` or ``smoke.fake_lambda.FakeLambdaBackend``
  (emulated hosts for ``STUDYGATE_TEST=1``: ``nm_job.py serve`` on the tiny model). See ``emulated_backend``. With
  ``--shared-host DIR``, ``shared_host.SharedBackend``: a slot on a shared host that runs several studies in turn.
- ``gpu_session.Handshake``: orders files up, indexes and verified result files down.
- This module: :class:`HostSession` and the helpers below.

What :class:`HostSession` guarantees, for every caller:

- **Recorded before launch.** The planned session info is written to the state file before ``backend.open`` starts,
  so a restart during the capacity wait finds the instance.
- **Re-attach.** A new process attaches to the recorded session. A session found dead is moved to ``lost`` (a
  recovery, for the ledger) and a new one is opened.
- **Instance limit.** Before a Lambda launch it counts the account's live instances and refuses at ``MAX_INSTANCES``
  (the user's limit on GPU instances on the account), before anything is recorded.
- **Deadline.** ``wait_reachable`` gives up at opened_at + max_minutes - margin; ``time_left`` gives the same bound.
  The host's own deadline and the watchdog end the instance regardless.
- **Idle stop.** The host stops itself after ``job.idle_minutes`` with no new orders file; ``end_kind`` tells an idle
  stop or a deadline from a loss with work pending.
- **Close.** A stop file, then ``backend.close`` waits for the termination check. Never raises: a failure leaves the
  session open in its state for a restart to attach, and the watchdog's deadline ends it otherwise.
"""
from __future__ import annotations

import json
import os
import time

from studygate.common import io as cio
from studygate.common import settings

MAX_INSTANCES = settings.max_gpu_instances()   # the user's limit on GPU instances at once, every session counted
LAMBDA_BACKENDS = ("lambda",)


# ------------------------------------------------------------------------------------------------ instance limit
class InstanceLimit(RuntimeError):
    """The account already has MAX_INSTANCES live GPU instances; nothing was launched or recorded."""


def live_instance_count():
    """Instances on the Lambda account that are not terminated (read-only; needs LAMBDA_CLOUD_API)."""
    from studygate.infra.lambda_session import api
    rows = api("GET", "/instances")["data"]
    n = sum(1 for i in rows if i.get("status") != "terminated")
    from studygate.infra import gpu_board    # opt-in: STUDYGATE_GPU_BOARD adds other sessions' unmatched launch claims
    if gpu_board.enabled():
        board = gpu_board.board_or_none()
        if board is not None:
            n = board.count(rows)["total"]
    return n


def check_instance_limit(count_fn=live_instance_count, limit=MAX_INSTANCES, tries=3, sleep=time.sleep, log=print):
    """Raise InstanceLimit if ``count_fn()`` >= ``limit``. A count that cannot be read after ``tries`` also refuses: a
    launch is never made blind."""
    last = None
    for i in range(tries):
        try:
            n = int(count_fn())
            break
        except Exception as e:   # noqa: BLE001
            last = e
            if i < tries - 1:
                sleep(10)
    else:
        raise InstanceLimit(f"could not count live GPU instances ({repr(last)[:200]}); nothing launched")
    if n >= limit:
        raise InstanceLimit(f"{n} GPU instances are live on the account (limit {limit}, the user's limit on GPU instances); "
                            "nothing launched")
    log(f"instance check: {n} live of {limit}")
    return n


# ------------------------------------------------------------------------------------------------ backends
def planned_info(backend, run_id, now=time.time):
    """The session's info as the backend will write it (Lambda: its session dir; local: its job dir), known before
    the launch starts."""
    if hasattr(backend, "session_info"):
        return backend.session_info(run_id)
    return dict(backend="local", job=os.path.join(backend.root_for(run_id), "job"), started=now())


def emulated_backend(cfg, files, root, kind="local", **kw):
    """An emulated GPU host for STUDYGATE_TEST=1 runs and tests: ``local`` (backends.LocalBackend) or ``fake-lambda``
    (smoke.fake_lambda.FakeLambdaBackend: a slow Jupyter, early/ and out/ dirs, as a Lambda session looks)."""
    if kind == "local":
        from studygate.infra import backends
        return backends.LocalBackend(cfg, files, root, **kw)
    if kind == "fake-lambda":
        from studygate.smoke import fake_lambda
        return fake_lambda.FakeLambdaBackend(cfg, files, root, **kw)
    raise ValueError(kind)


def lambda_backend(cfg, files, root, allow, wait_capacity, hourly_usd, max_usd=None, types=None):
    """A Lambda session through ``launch.py --wait-capacity`` with the cost-cap controller (``backends.LambdaWaitBackend``):
    capped at the launched type's price for the session's minutes, and at ``max_usd`` when given. ``types``: instance
    types named on a command line, in place of the config's list."""
    from studygate.infra.backends import LambdaWaitBackend
    return LambdaWaitBackend(cfg, files, root, allow, wait_capacity, hourly_usd, max_usd=max_usd, types=types)


def host_files():
    """The host's job files (``studygate/host/*.py``)."""
    from studygate.infra.backends import host_files as files
    return files()


SHARED_HOST_HELP = ("attach to the shared GPU host recorded in DIR (python -m studygate.infra.shared_host start) instead "
                    "of launching one; the study runs in its own slot and detaches at the end without closing the host")


def add_shared_host_arg(ap):
    """The opt-in ``--shared-host DIR`` flag of a driver (default None: one host of its own, as before)."""
    ap.add_argument("--shared-host", default=None, metavar="DIR", help=SHARED_HOST_HELP)
    return ap


MAX_GPUS_HELP = ("most GPUs this step may rent at once (default 1: one session, exactly as before). More than 1 needs "
                 "a step that splits its work into units: see studygate/infra/gpu_pool.py")


def add_max_gpus_arg(ap):
    """The ``--max-gpus N`` flag of a driver (default 1: today's single session, nothing else changes)."""
    ap.add_argument("--max-gpus", type=int, default=1, metavar="N", help=MAX_GPUS_HELP)
    return ap


def check_max_gpus(max_gpus, units=None):
    """1 (the default) with no unit list is today's single session. A step with a unit list may run it on 1..N GPUs
    through ``gpu_pool.Pool``; a step without one cannot use more than one GPU, and says so instead of ignoring it."""
    if int(max_gpus) < 1:
        raise SystemExit("--max-gpus must be at least 1")
    if int(max_gpus) > 1 and not units:
        raise SystemExit(f"--max-gpus {max_gpus}: this step sends one order, not a list of units, so it can use one "
                         "GPU only (a step needs a unit list and a gpu_pool adapter first)")
    return int(max_gpus)


def study_name(root):
    """A study's name on a shared host: its work folder's name (drivers pass ``<work>/sessions`` as ``root``)."""
    root = os.path.abspath(root)
    return os.path.basename(os.path.dirname(root) if os.path.basename(root) == "sessions" else root)


def make_backend(kind, cfg, root, *, allow=False, wait_capacity=0, hourly_usd=None, python=None, env=None, files=None,
                 shared_host=None, max_usd=None, extra_files=(), types=None):
    """A driver's backend from its ``--backend`` flag: ``lambda`` (``lambda_backend``; refused at launch without
    ``allow``) or an emulated host (``local``/``fake-lambda``, priced at ``hourly_usd`` or the config's
    host.hourly_usd). ``shared_host`` (a driver's ``--shared-host DIR``) overrides ``kind``: the study attaches to that
    shared host (``studygate.infra.shared_host.SharedBackend``, its slot capped at ``max_usd`` if given) and launches
    nothing. For ``lambda``, ``max_usd`` (a plan's ``--max-gpu-usd``) caps the cost-cap controller."""
    files = host_files() if files is None else files
    if shared_host:      # a shared host runs the code it was launched with; a study's own op files go up when it attaches
        from studygate.infra.shared_host import SharedBackend
        return SharedBackend(shared_host, cfg, files, study_name(root), max_usd=max_usd, extra_files=extra_files)
    files = list(files) + [f for f in extra_files or () if f not in files]
    if kind == "lambda":
        return lambda_backend(cfg, files, root, allow, wait_capacity, hourly_usd, max_usd=max_usd, types=types)
    return emulated_backend(cfg, files, root, kind, python=python, hourly_usd=hourly_usd, env=env)


def early_dir(session):
    from studygate.infra import backends
    return backends.early_dir(session)


# ------------------------------------------------------------------------------------------------ helpers
def net_retry(fn, *args, tries=8, wait_s=30, sleep=time.sleep, log=print, retry_if=None):
    """Call ``fn`` and retry a transport error up to ``tries`` times, ``wait_s`` apart, so one dropped request does
    not end a driver while a paid session runs . ``retry_if(e)``, when given, picks the errors
    worth retrying; any other error is raised at once."""
    for i in range(tries):
        try:
            return fn(*args)
        except Exception as e:   # noqa: BLE001  network errors of any library
            if i == tries - 1 or (retry_if is not None and not retry_if(e)):
                raise
            log(f"transport error, retry {i + 1}/{tries - 1}: {repr(e)[:200]}")
            sleep(wait_s)


def fix_stage(hs, stages, stage, orders, cfg_hash, per=None, base=0):
    """Write a stage's orders files locally, ``per`` orders a file (all in one when None), numbered after every file
    in ``stages`` and at least ``base``; add them to ``stages`` and return the numbers. The caller saves ``stages``
    before anything is sent, so a restart sends nothing twice. A stage already in ``stages`` is returned as is."""
    from studygate.host import nm_orders
    if stage in stages:
        return stages[stage]
    per = int(per or max(len(orders), 1))
    known = [n for v in stages.values() for n in v]
    nums = []
    for k in range(0, len(orders), per):
        n = max(hs.next_orders_number(known + nums), base)
        hs.orders_text(n, nm_orders.make_orders(n, orders[k:k + per], cfg_hash))
        nums.append(n)
    stages[stage] = nums
    return nums


def wait_indexes(session, hs, nums, *, tick, timeout=None, key="", ended="", poll=None, now=time.time,
                 sleep=time.sleep):
    """Poll until every orders file in ``nums`` has its index. ``poll`` wraps the poll call (e.g. ``net_retry``); by
    default a transient network error (``lambda_session.transient_net_error``) is retried, so one dropped Jupyter
    request does not end the driver and close a paid session (a host was lost that way once). Raises
    RuntimeError(``ended``) when the session ends first, TimeoutError(``key``) after ``timeout`` seconds."""
    if poll is None:
        from studygate.infra.lambda_session import transient_net_error

        def poll(fn, *a):
            return net_retry(fn, *a, sleep=sleep, retry_if=transient_net_error)
    t0 = now()
    ed = early_dir(session)   # one path (early/), never the list
    while not all(str(n) in hs.indexed for n in nums):
        poll(hs.poll, ed)
        if all(str(n) in hs.indexed for n in nums):
            break
        if not session.alive():
            raise RuntimeError(ended or f"the session ended before {key} finished")
        if timeout and now() - t0 > timeout:
            raise TimeoutError(key)
        sleep(tick)


def main_result(hs, order):
    """An order's main result document: the first JSON result that is not a meta file (some orders list it first;
    a scan may list an .npy first), else the first result."""
    rs = order["results"]
    main = next((r for r in rs if r.endswith(".json") and not r.endswith("_meta.json")), rs[0])
    with open(hs.result_path(main)) as f:
        return json.load(f)


def end_kind(st, pending, max_minutes, now=time.time, slack_s=60):
    """Why a recorded host ended: ``lost_with_work`` (orders were pending: counts toward a loss stop rule),
    ``deadline`` (within ``slack_s`` of opened_at + max_minutes) or ``idle_stop`` (the host's own idle stop)."""
    if pending:
        return "lost_with_work"
    opened = float(st.get("opened_at") or 0)
    if opened and now() >= opened + float(max_minutes) * 60 - slack_s:
        return "deadline"
    return "idle_stop"


# ------------------------------------------------------------------------------------------------ the session
class HostSession:
    """One long-lived host session recorded in ``st_path``.

    ``closed``: what a state found ``closed`` means at the next ``open``:
      - ``"recover"``: it was closed before its phase finished, so it moves to ``lost`` with its stages;
      - ``"fresh"``: it is finished; a new session starts, carrying ``lost`` over;
      - ``"settle"`` (text generation): as ``fresh``, and the closed session's receipt is appended to ``lost``.
    ``now``/``sleep`` drive the reachability wait (tests replace them); ``clock`` stamps the records. ``margin_s`` is the job's deadline margin and ``chunk_mb`` the
    upload chunk (both from the config when None). ``extra`` adds fields to the
    record written before launch; ``stages=False`` keeps no per-stage orders map.
    """

    def __init__(self, st_path, hs_dir, backend, cfg, max_minutes, *, margin_s=None, chunk_mb=None, closed="fresh",
                 label="", log=print, now=time.time, sleep=time.sleep, clock=None, poll_s=10,
                 extra=None, stages=True, instance_count=None, instance_limit=MAX_INSTANCES):
        self.st_path, self.hs_dir, self.backend, self.cfg = st_path, hs_dir, backend, cfg
        self.max_minutes, self._margin_s, self._chunk_mb = float(max_minutes), margin_s, chunk_mb
        self.closed, self.label, self.log = closed, label, log
        self.now, self.sleep, self.poll_s = now, sleep, poll_s
        self.clock = clock or now
        self.extra, self.stages = dict(extra or {}), stages
        self.instance_count, self.instance_limit = instance_count, instance_limit
        self.session = self.hs = None

    @property
    def margin_s(self):
        """The job's deadline margin in seconds (default: the config's job.deadline_margin_minutes)."""
        if self._margin_s is None:
            return float(self.cfg["job.deadline_margin_minutes"]) * 60
        return float(self._margin_s)

    # -- state
    def state(self):
        return cio.read_json(self.st_path, {})

    def put(self, st):
        cio.write_json(self.st_path, st)

    def _say(self, msg):
        self.log(f"{self.label}: {msg}" if self.label else msg)

    def _lost_entry(self, st, receipt, **flags):
        e = dict(run_id=st.get("run_id"))
        if self.stages:
            e.update(info=st.get("info"), stages=st.get("stages", {}))
        e.update(receipt=receipt, at=self.clock(), **flags)
        return e

    # -- open
    def _carry_closed(self, st):
        if st.get("status") != "closed":
            return st
        if self.closed == "recover":
            st.setdefault("lost", []).append(self._lost_entry(st, st.get("receipt"), closed_early=True))
            st.update(info=None, status="lost", **({"stages": {}} if self.stages else {}))
            self._say("was closed before its phase finished; a new one reruns its stages")
            return st
        lost = list(st.get("lost", []))
        if self.closed == "settle":
            lost.append(dict(run_id=st.get("run_id"), receipt=st.get("receipt")))
        return dict(lost=lost)

    def open(self):
        """Attach to the recorded session, or launch one (recorded first); wait until the host answers; return
        (session, handshake). Raises RuntimeError if the host never answers before the deadline (recorded as lost)."""
        st = self._carry_closed(self.state())
        session = None
        if st.get("info") and st.get("status") in ("open", "launching"):
            session = self.backend.attach(dict(session=st["info"]))
            if not session.alive():   # lost: a container restart killed a local host, or the instance ended
                info = self.backend.close(session, timeout=5)
                st.setdefault("lost", []).append(self._lost_entry(st, info))
                st.update(info=None, **({"stages": {}} if self.stages else {}))
                self._say("was lost; a new one reruns its stages (recovery, logged in the ledger)")
                session = None
        if session is None:
            session, st = self._launch(st)
        if not self.wait_reachable(session, st):   # Jupyter comes up minutes after "active" on Lambda
            try:
                info = self.backend.close(session, timeout=5)
            except Exception as e:   # noqa: BLE001  never mask the reason with a close error
                info = dict(close_error=repr(e)[:300])
            st.setdefault("lost", []).append(self._lost_entry(st, info, unreachable=True))
            st.update(info=None, status="lost", **({"stages": {}} if self.stages else {}))
            self.put(st)
            raise RuntimeError(f"{self.label + ': ' if self.label else ''}the host never became reachable before the "
                               "session's deadline (or it ended); recorded as lost, a rerun opens a new session")
        from studygate.infra import gpu_session
        self.session = session
        chunk_mb = self.cfg["job.upload_chunk_mb"] if self._chunk_mb is None else self._chunk_mb
        self.hs = gpu_session.Handshake(session.transport, f"{self.hs_dir}_{st['run_id']}", chunk_mb)
        self.run_id = st["run_id"]
        return session, self.hs

    def _launch(self, st):
        if getattr(self.backend, "name", None) in LAMBDA_BACKENDS or self.instance_count is not None:
            check_instance_limit(self.instance_count or live_instance_count, self.instance_limit, sleep=self.sleep,
                                 log=self._say)
        from studygate.host.nm_ids import new_run_id
        run_id = new_run_id("gpu_phase")   # run id format: {kind}-{YYYYMMDDTHHMMSS}-{4 hex}
        st = dict(status="launching", info=planned_info(self.backend, run_id, self.clock), run_id=run_id,
                  **({"stages": {}} if self.stages else {}), launch_started_at=self.clock(), lost=st.get("lost", []),
                  **self.extra)
        self.put(st)                                          # recorded before the launch starts
        session = self.backend.open(run_id, self.max_minutes)
        st.update(status="open", info=session.info, opened_at=self.clock())
        self.put(st)
        return session, st

    def wait_reachable(self, session, st):
        """True once the session's transport answers (``jlist``); poll every ``poll_s``. False when the session ended
        or at its deadline less the margin (opened_at + max_minutes - margin)."""
        t = getattr(session, "transport", None)
        if t is None:
            return True
        give_up = float(st.get("opened_at") or self.now()) + self.max_minutes * 60 - self.margin_s
        n, last = 0, ""
        while True:
            try:
                t.jlist()
                if n:
                    self._say(f"host reachable after {n} tries")
                return True
            except Exception as e:   # noqa: BLE001  Jupyter not up yet, or a transient network error
                last = repr(e)[:200]
            if not session.alive():
                self._say(f"ended before its host became reachable ({last})")
                return False
            if self.now() >= give_up:
                self._say(f"host not reachable by the deadline margin ({last})")
                return False
            if n % 6 == 0:
                self._say(f"waiting for the host to become reachable ({last})")
            n += 1
            self.sleep(self.poll_s)

    # -- heartbeat
    def time_left(self):
        """Seconds until the session's deadline, less the margin (a conservative bound for planning)."""
        st = self.state()
        if not st.get("opened_at"):
            return self.max_minutes * 60
        return float(st["opened_at"]) + self.max_minutes * 60 - self.margin_s - self.now()

    def alive(self):
        return self.session is not None and self.session.alive()

    def heartbeat(self):
        st = self.state()
        return dict(run_id=st.get("run_id"), status=st.get("status"), alive=self.alive(), time_left_s=self.time_left())

    # -- close
    def close(self, session=None, hs=None):
        """Stop file, then wait for the instance to end (the backend's termination check). Returns the receipt, or
        None when it could not close (left open in its state for a restart to attach). Never raises."""
        session = session or self.session
        hs = hs or self.hs
        if session is None:
            return None
        st = self.state()
        if session.alive():
            try:
                hs.send_stop()
            except Exception as e:   # noqa: BLE001
                self._say(f"stop file not sent ({repr(e)[:200]}); left open for a restart to attach, the "
                          "controller's deadline ends it otherwise")
                return None
        try:
            info = self.backend.close(session)
        except Exception as e:   # noqa: BLE001
            self._say(f"close failed ({repr(e)[:200]}); left open in its state")
            return None
        st.update(status="closed", closed_at=self.clock(), receipt=info)
        self.put(st)
        self.session = self.hs = None
        return info
