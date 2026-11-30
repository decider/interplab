"""Compute: one interface for every backend. ``submit(units, raw, on_result, should_stop)`` runs the units and writes
each result into the study's raw store as it lands; ``close()`` ends the backend and returns its summary.

- ``LocalCompute``: this machine. GPU ops run through the host handler (``nm_exp_ops``) with a stand-in ``Ctx`` on the
  config's model (the tiny model under ``STUDYGATE_TEST=1``); API ops run through ``ApiCompute``.
- ``PoolCompute``: the GPU pool (``studygate/infra/gpu_pool.py``) in hold-open mode, so later waves reuse the GPUs
  already up. Its work folder is the raw store, so results land at ``results/<unit_id>/<part>.<ext>`` directly.
  ``max_gpus`` 1 is one GPU, as a single session was. Backends: ``lambda`` (paid; needs ``allow_launch``),
  ``local`` (real ``nm_job.py serve`` processes here) or a toy backend passed in by tests (``gpu_pool_toy.ToyBackend``).
  A cancel (``should_stop`` returns the reason) is ``Pool.cancel``: the running orders are cut, finished units kept.
- ``WarmHost`` (``run --keep-warm MINUTES``): the pool's one worker runs on a shared host that this run starts
  (``infra/shared_host.py``, idle stop = MINUTES) instead of a host of its own. A normal end leaves it up idle for the
  next study and records it in the warm registry (``warm.py``). A study-level failure (a failed unit, a health cancel, an
  exception in the study's code, Ctrl-C) leaves it up too, as ``warm.classify_end`` decides; a cost cap, a deadline, a
  host failure, ``--no-keep-warm`` or ``release`` closes it at once.
  This is the default for ``--backend lambda`` with one GPU. ``WarmAttach``: a study that joined a registered host.
- ``ApiCompute``: ops with ``gpu=False`` (``echo``, ``api_agent_episode``) on this machine, direct API calls only.
"""
from __future__ import annotations

import os
import threading
import time

from studygate.common import io as cio
from studygate.common import paid
from studygate.exp import ops as O
from studygate.exp import warm as W
from studygate.infra.gpu_pool import PoolAdapter, part_for


def _host():
    from studygate.host import nm_exp_ops
    return nm_exp_ops


class StopReason(str):
    """A cancel reason that may keep the booted GPUs (``run --hold-on-fail MINUTES``): ``hold_minutes`` > 0 asks the pool
    to hold; ``failed_fn()`` lists the unit ids whose finished results failed the check (they run again on resume)."""

    def __new__(cls, text, hold_minutes=0.0, failed_fn=None):
        o = super().__new__(cls, text)
        o.hold_minutes, o.failed_fn = float(hold_minutes), failed_fn
        return o


# ------------------------------------------------------------------------------------------------ API ops
class ApiCompute:
    """The ops that run on this machine (``OpSpec.gpu`` False). ``caller``: a ``Caller`` (``studygate/common/llm.py``) (tests: over
    ``MockClient``), needed by API agent episodes. ``ops``: a study's own sandbox-side ops, {name: fn(unit, ctx)}
    (``Study.local_ops()``); ``ctx`` is None for them. An op that spends money adds it to ``self.cost_usd`` through
    the ``cost_usd`` key of its result."""

    def __init__(self, caller=None, ops=None):
        self.caller = caller
        self.cost_usd = 0.0
        self.extra = dict(ops or {})

    def _api_episode(self, unit, ctx):
        from studygate.exp.policies import APIPolicy
        from studygate.host import nm_exp_agent as AG
        if self.caller is None:
            raise RuntimeError("api_agent_episode needs a Caller (direct calls, a cap)")
        a = unit["args"]
        pol = APIPolicy(self.caller, a["model"], a.get("effort", "low"), tag=f"episode:{unit['unit_id']}")
        ep = AG.run_episode(pol, AG.make_env(a["env"], a["task"]), a["task"], a["limits"])
        self.cost_usd += pol.cost_usd
        return dict(episode=ep, cut_at_cap=int(ep["cut_at_cap"]), cost_usd=round(pol.cost_usd, 6)), None

    def _extra(self, fn):
        def op(unit, ctx):
            res, arrays = fn(unit, ctx)
            self.cost_usd += float((res or {}).get("cost_usd") or 0.0)
            return res, arrays
        return op

    def ops(self):
        table = {"echo": _host().op_echo, "api_agent_episode": self._api_episode}
        for name, fn in self.extra.items():
            if name in table:
                raise ValueError(f"a study's local op may not replace the built-in {name!r}")
            table[name] = self._extra(fn)
        return table

    def run(self, unit):
        return _host().run_unit(unit, None, ops=self.ops())


class WarmHost:
    """``run --keep-warm MINUTES``: a shared GPU host that outlives the study. The study's one worker attaches to it as a
    slot (``--shared-host`` machinery), so when the study ends normally the host stays up and idle, and its own
    supervisor stops it after ``minutes`` with nothing queued (on the host: it holds without this process). The next
    study attaches with ``--shared-host <dir>``. ``stop_now`` closes it at once (a cost cap, a deadline, a health
    failure, ``release``). The host is started lazily, when the first unit goes out, never before the run's gates pass."""
    DOC = "WARM.json"

    def __init__(self, dir, kind, cfg, kw, minutes, *, allow_launch=False, wait_capacity=0.0, files=None, log=print,
                 host_factory=None, now=time.time, registry=None):
        self.registry = registry
        self.dir, self.kind, self.cfg, self.kw, self.minutes = os.path.abspath(dir), kind, cfg, dict(kw), float(minutes)
        self.allow_launch, self.wait_capacity, self.files, self.log, self.now = allow_launch, wait_capacity, files, log, now
        from studygate.infra import shared_host as SH
        self.host = (host_factory or SH.SharedHost)(self.dir, log=log)

    def ensure_started(self):
        """Start the host unless this directory already records an open, live one (a re-run after a restart)."""
        if self.host.is_open() and self.host.alive():
            return self.host
        self.host.start(self.kind, self.cfg, self.kw["max_minutes"], self.kw["max_usd"], self.kw["hourly_usd"],
                        idle_minutes=self.minutes, allow_launch=self.allow_launch, wait_capacity=self.wait_capacity,
                        files=self.files)
        return self.host

    def _idle_cap_s(self):
        """The host's own idle stop, in seconds (it may be shorter than ``minutes`` when this study attached to a host
        another study started); no limit when the host does not say."""
        idle = (self.host.state().get("settings") or {}).get("idle_minutes")
        return float(idle) * 60.0 if idle else float("inf")

    closed_because = None            # why ``leave`` closed the host instead (None while it was kept)

    def _host_down(self):
        """Why the host cannot be kept, or None: not alive (instance or Jupyter lost) or its supervisor has stopped."""
        try:
            if not self.host.alive():
                return "the host is not alive (instance, Jupyter or controller lost)"
            stopped = getattr(self.host, "stopped", None)
            if stopped is not None and stopped():
                return "the host's own supervisor has stopped"
        except Exception as e:   # noqa: BLE001  an unreadable host is not one to keep
            return f"the host could not be checked ({repr(e)[:80]})"
        return None

    def leave(self, raw_root, kept_after="normal"):
        """The study ended normally or with a study-level failure: keep the host idle for up to ``minutes``, capped at the
        host's time left less its deadline margin (at least 120 s under the deadline). Returns the WARM document, or None
        when the host is down or there is too little time left to be worth holding (the host is closed, and
        ``closed_because`` says why). The idle stop is the host's own, so no process has to stay."""
        down = self._host_down()
        if down:
            self.closed_because = down
            self.stop_now(down)
            return None
        left_s = min(self.minutes * 60.0, self.host.time_left_s(), self.host.deadline_unix() - self.now() - W.DEADLINE_MARGIN_S,
                     self._idle_cap_s())
        if left_s < 120.0:
            self.log(f"keep-warm: only {left_s / 60:.1f} min of the host's time left; closing it")
            self.closed_because = "keep-warm: too little time left"
            self.stop_now(self.closed_because)
            return None
        hourly = self.host.hourly_usd()
        doc = dict(dir=self.dir, kept=True, kept_after=kept_after, closed_because=None,
                   since=round(self.now(), 3), minutes=round(left_s / 60.0, 3),
                   until=round(self.now() + left_s, 3), hourly_usd=hourly,
                   worst_hold_usd=round(left_s / 3600.0 * hourly, 4), released=None, held_minutes=None, hold_usd=None,
                   attach=f"python -m studygate.exp run <next study.json> --shared-host {self.dir} ...",
                   release=f"python -m studygate.exp release <this study.json>   (or shared_host stop --dir {self.dir} --now)")
        cio.write_json(os.path.join(raw_root, self.DOC), doc)
        try:
            W.register(W.entry_for(self.host, doc, os.path.abspath(raw_root), os.path.basename(os.path.abspath(raw_root)),
                                   self.kind), self.registry)
        except OSError as e:         # the registry only helps the next study find the host; never fail a finished study
            self.log(f"keep-warm: could not write the warm registry ({e})")
        self._post_board_offer(doc, raw_root)
        self.log(f"KEEP-WARM ({kept_after}): the GPU host stays up idle until {time.strftime('%H:%M:%S UTC', time.gmtime(doc['until']))} "
                 f"({doc['minutes']:g} min, up to {doc['worst_hold_usd']:.2f} USD at {hourly:.2f} USD/h). A later `run` "
                 f"attaches only if it also passes --keep-warm; close it now: python -m studygate.exp warm release --all")
        return doc

    def _post_board_offer(self, doc, raw_root):
        """With a GPU board configured (``STUDYGATE_GPU_BOARD``): offer the idle host to other sessions until the hold ends
        (``gpu_handoff.offer_host``). Data only: a taker needs its own approval. Nothing happens without the board;
        a board error is logged and never fails the study."""
        try:
            from studygate.infra import gpu_board as GB
            if not GB.enabled():
                return
            board = GB.board_or_none()
            if board is not None:
                from studygate.infra import gpu_handoff as GH
                o = GH.offer_host(board, self.dir, warm_until=doc["until"], step=os.path.basename(os.path.abspath(raw_root)),
                                  registry=self.registry)
                w = GH.start_watcher(self.dir, doc["until"])
                self.log(f"gpu board: offer {o['offer_id']} posted until {time.strftime('%H:%M:%S UTC', time.gmtime(doc['until']))}; "
                         f"watcher pid {w['pid']} hands the host over by itself (it dies with a container restart: then the "
                         f"offer expires and the host closes as without the board)")
        except Exception as e:   # noqa: BLE001
            self.log(f"gpu board: offer not posted ({type(e).__name__}: {str(e)[:120]})")

    def stop_now(self, why="closed"):
        """Close the host at once and verify its termination (``SharedHost.close``)."""
        self.log(f"keep-warm: closing the shared host ({why})")
        try:
            return self.host.close()
        finally:
            W.unregister(self.dir, self.registry)


class WarmAttach(WarmHost):
    """A study that joined a warm host an earlier study left up (found in the warm registry). It starts nothing. At a
    normal end or study-level failure it renews the hold like ``WarmHost`` (so the registry and WARM.json show the new
    window) and releases only its own slot; at any other end (a money or host rule) it closes the host, unless another
    study is queued or running on it."""

    def __init__(self, dir, kind, minutes, *, log=print, host_factory=None, now=time.time, registry=None):
        self.registry = registry
        self.dir, self.kind, self.minutes, self.log, self.now = os.path.abspath(dir), kind, float(minutes), log, now
        self.allow_launch, self.wait_capacity, self.files, self.cfg, self.kw = False, 0.0, None, None, {}
        from studygate.infra import shared_host as SH
        self.host = (host_factory or SH.SharedHost)(self.dir, log=log)

    def ensure_started(self):
        if not (self.host.is_open() and self.host.alive()):
            raise SystemExit(f"the warm host {self.dir} is no longer up; run again to start a new one")
        return self.host

    def stop_now(self, why="closed"):
        try:
            others = [r for r in self.host.queue() if r.get("state") in ("requested", "queued", "running")]
        except Exception:        # noqa: BLE001  an unreadable queue is treated as empty: the study did not end well
            others = []
        if others:
            self.log(f"keep-warm: {len(others)} other study slot(s) on {self.dir}; leaving the host up ({why})")
            return None
        return super().stop_now(why)


def _close_and_record(doc, host, log, now):
    """Close ``doc['dir']``'s host if it is open, verify its termination, and fill ``doc`` with the minutes it was held and
    their cost (idle from the study's end to the host's end, at the host's price)."""
    if host.state().get("status") == "open":
        host.close()
    rec = host.lambda_receipt()
    end = float(rec.get("terminated_observed_unix") or now())
    held_s = max(0.0, min(end, doc["until"] + 60.0) - doc["since"])
    doc.update(released=round(now(), 3), held_minutes=round(held_s / 60.0, 3),
               hold_usd=round(held_s / 3600.0 * float(doc["hourly_usd"]), 4),
               termination_verified=bool(rec.get("termination_verified")) or host.state().get("status") == "closed")
    log(f"keep-warm released: held {doc['held_minutes']:g} min, {doc['hold_usd']:.4f} USD")
    bill = host_bill(host)
    if bill:
        doc["host_bill"] = bill
        for line in bill_lines(bill):
            log(line)
    return doc


def host_bill(host):
    """What a closed shared host cost, and who used it: the whole bill from the launch request to the observed
    termination (an upper bound at the receipt's price), each study's seconds on the host, and the rest (boot, idle
    waits and the close), which no study's own receipt counts. None when the host cannot say."""
    try:
        r = host.receipts(write=False)
    except Exception:   # noqa: BLE001  the bill is a help for settling; a host that cannot say does not fail a release
        return None
    if not r or r.get("total_usd") is None:
        return None
    return dict(dir=r.get("dir"), started_by=os.path.basename(os.path.dirname(os.path.abspath(r["dir"]))) if r.get("dir") else None,
                type=r.get("type"), hourly_usd=r.get("hourly_usd"), closed=bool(r.get("closed")),
                total_minutes=None if r.get("total_seconds") is None else round(float(r["total_seconds"]) / 60.0, 2),
                total_usd=r["total_usd"],
                studies={k: dict(seconds=v["seconds"], usd=v["usd"]) for k, v in (r.get("studies") or {}).items()},
                overhead_usd=(r.get("shared_idle") or {}).get("usd"),
                overhead_seconds=(r.get("shared_idle") or {}).get("seconds"))


def bill_lines(bill):
    """The bill as plain lines for a person who settles the ledger."""
    out = [f"host bill ({'closed' if bill['closed'] else 'still open, so far'}): {bill['total_minutes']:g} min of "
           f"{bill['type']} at {bill['hourly_usd']:.2f} USD/h = {bill['total_usd']:.4f} USD (an upper bound from the "
           "receipts; the provider's invoice is the bill)"]
    for study, row in sorted(bill["studies"].items()):
        out.append(f"  {study}: {row['seconds']:.0f} s on the host = {row['usd']:.4f} USD (in its own receipt)")
    if bill.get("overhead_usd") is not None:
        out.append(f"  boot, idle waits and the close: {bill['overhead_usd']:.4f} USD. No study's receipt holds this "
                   f"part: add it to the study that started the host ({bill['started_by']}) when you settle")
    return out


def release_warm(raw_root, log=print, host_factory=None, now=time.time, registry=None):
    """``studygate.exp release`` after a normal end under ``--keep-warm``: close the warm host at once, then fill the WARM
    document and the pool receipt with the minutes it was held and their cost. Returns the WARM document, or None when
    this store holds none. The host's warm-registry entry is removed."""
    p = os.path.join(raw_root, WarmHost.DOC)
    doc = cio.read_json(p, None, missing_ok=True)
    if not doc:
        return None
    from studygate.infra import shared_host as SH
    host = (host_factory or SH.SharedHost)(doc["dir"], log=log)
    _close_and_record(doc, host, log, now)
    cio.write_json(p, doc)
    _note_pool_receipt(raw_root, doc)
    W.unregister(doc["dir"], registry)
    return doc


def release_entry(entry, log=print, host_factory=None, now=time.time, registry=None):
    """``warm release --all``: the same for one warm-registry entry. Its study's WARM.json and pool receipt are updated
    when they still exist; the entry is removed whether or not the host was still up."""
    doc = dict(dir=entry["dir"], since=entry["since"], until=entry["until"], minutes=entry["minutes"],
               hourly_usd=entry["hourly_usd"], worst_hold_usd=entry["worst_hold_usd"])
    raw_root = entry.get("raw_root")
    p = os.path.join(raw_root, WarmHost.DOC) if raw_root else None
    if p and os.path.exists(p):
        return release_warm(raw_root, log=log, host_factory=host_factory, now=now, registry=registry)
    if not os.path.exists(os.path.join(doc["dir"], "host.json")):
        W.unregister(doc["dir"], registry)
        log(f"keep-warm: {doc['dir']} has no host record; entry removed")
        return dict(doc, released=round(now(), 3), held_minutes=None, hold_usd=None, termination_verified=False)
    from studygate.infra import shared_host as SH
    host = (host_factory or SH.SharedHost)(doc["dir"], log=log)
    _close_and_record(doc, host, log, now)
    W.unregister(doc["dir"], registry)
    return doc


def _note_pool_receipt(raw_root, doc):
    """Put the warm hold into ``pool_receipt.json`` beside the pool's own ``held_minutes`` and ``hold_usd`` (those count
    holds on fail; ``warm`` counts the keep-warm window, so the two never add into one another)."""
    path = os.path.join(raw_root, "pool_receipt.json")
    r = cio.read_json(path, None, missing_ok=True)
    if r is None:
        return
    r["warm"] = {k: doc.get(k) for k in ("dir", "kept", "kept_after", "closed_because", "since", "until", "minutes",
                                         "hourly_usd", "worst_hold_usd", "released", "held_minutes", "hold_usd")}
    cio.write_json(path, r)


def _wanted(unit):
    return unit["op"] in O.OPS and O.OPS[unit["op"]].gpu


# ------------------------------------------------------------------------------------------------ local
def host_roundtrip(res):
    """``res`` as the GPU host would save it: the same strict JSON encoding as ``nm_job.Ctx._write_file`` (NaN refused,
    numpy/torch scalars converted, anything else a TypeError), then read back. A result the host cannot write fails
    here, in the CPU smoke, not on the first paid unit."""
    import json
    from studygate.host import nm_job
    return json.loads(json.dumps(res, allow_nan=False, separators=(",", ":"), default=nm_job._plain))


class LocalCompute:
    name = "local"

    def __init__(self, cfg=None, api=None, out_dir=None, model=None, tok=None, op_files=()):
        self.cfg, self.api = cfg, api or ApiCompute()
        self.out_dir, self.model, self.tok = out_dir, model, tok
        self.op_files = [os.path.abspath(p) for p in op_files or ()]
        self._ctx = None
        self.n_done = 0

    def ctx(self, raw):
        if self._ctx is None:
            from studygate.smoke.common import StandInCtx, smoke_config
            cfg = self.cfg or smoke_config({"job.handler_modules": [O.HOST_MODULE],
                                            "exp.op_modules": [O.module_name(p) for p in self.op_files]})
            # the study's own ops, from its files (on a GPU host they sit flat in the job folder and load by name)
            _host().load_plugins([O.module_name(p) for p in self.op_files], {O.module_name(p): p for p in self.op_files})
            self._ctx = StandInCtx(cfg, self.out_dir or raw.path("local_host"), model=self.model, tok=self.tok)
            self._ctx.begin(dict(kind=O.ORDER_KIND, order_id="0000-1"))   # a valid order id, so ctx.write works locally
            from studygate.host import nm_hooks   # the host imports it by bare name from the job dir
            self._ctx._hooks = nm_hooks.NeuronHooks(self._ctx.model, self._ctx.model_key)
        return self._ctx

    def submit(self, units, raw, on_result=None, should_stop=None):
        for u in units:
            if should_stop and should_stop():
                return dict(stopped=True)
            res, arrays = (_host().run_unit(u, self.ctx(raw)) if _wanted(u) else self.api.run(u))
            res = host_roundtrip(res)
            raw.write_result(u["unit_id"], res, arrays)
            self.n_done += 1
            if on_result:
                on_result(u["unit_id"], res)
        return dict(stopped=False)

    def spent_usd(self):
        return self.api.cost_usd

    def accrued_usd(self):
        """Money actually spent so far (no worst case): what a running cost cap compares against."""
        return self.api.cost_usd

    def close(self, keep_warm=0.0, end=None):
        return dict(backend="local", done=self.n_done, usd=self.spent_usd())


# ------------------------------------------------------------------------------------------------ pool
def job_files(op_files=(), files=None):
    """The files a study's job ships to the GPU host: the kit's host files (or ``files``) plus the study's own op files."""
    from studygate.infra import backends
    return list(files or backends.host_files()) + [os.path.abspath(p) for p in op_files or ()]


class ExpAdapter(PoolAdapter):
    """The pool adapter of every studygate/exp study: one order kind, ``exp_ops``, whatever the ops."""
    kind = O.ORDER_KIND

    def __init__(self, cfg, files=None, before_order=None, op_files=()):
        self._cfg, self._files, self._before, self._op_files = cfg, files, before_order, list(op_files or ())

    def cfg(self):
        return self._cfg

    def before_order(self, hs, units):
        """The study's own hook (``Study.before_order(hs, units)``), if it has one: work on the host before a batch's order is sent."""
        if self._before is not None:
            self._before(hs, units)

    def host_files(self):
        return job_files(self._op_files, self._files)

    def unit_minutes(self, unit):
        if unit.get("minutes") is not None:
            return float(unit["minutes"])
        return float(O.OPS[unit["op"]].minutes_per_unit(unit.get("args") or {}))

    def make_order(self, units):
        return dict(kind=self.kind, args=dict(units=[
            dict(unit_id=u["unit_id"], part=part_for(u["unit_id"]), op=u["op"], args=u.get("args") or {},
                 arm=u.get("arm"), seed=u.get("seed", 0)) for u in units]))

    def unit_results(self, unit):
        exts = [e for e in O.OPS[unit["op"]].outputs if e != "json"]
        return [part_for(unit["unit_id"]) + "." + e for e in ["json"] + exts]


class PoolCompute:
    """A pool held open across waves. ``backend_factory(worker_id)`` gives one backend per worker (see the module
    doc). ``pool_kw``: the Pool's keyword arguments (max_gpus, max_usd, max_minutes, hourly_usd and the timings)."""
    name = "pool"

    def __init__(self, cfg, backend_factory, pool_kw, api=None, files=None, poll_s=0.05, log=print, warm=None, before_order=None,
                 op_files=()):
        self.before_order, self.op_files = before_order, list(op_files or ())
        self.warm, self.raw_root = warm, None      # a ``WarmHost`` under ``--keep-warm``
        self.cfg, self.factory, self.kw = cfg, backend_factory, dict(pool_kw)
        self.api, self.files, self.poll_s, self.log = api or ApiCompute(), files, float(poll_s), log
        self.pool = self.thread = None
        self.out = {}
        self.skipped = {}                          # unit id -> why: left out by the study, dropped from the pool queue

    def skip_units(self, skipped):
        """``{unit_id: why}`` the study will not run. A unit an earlier run left pending in the pool's queue is taken out
        of it when the pool is up (``submit``), so no worker claims it."""
        self.skipped.update(skipped)

    def _start(self, raw):
        from studygate.infra import gpu_pool as GP
        if self.pool is not None:
            return
        self.raw_root = raw.root
        if self.warm is not None:
            self.warm.ensure_started()      # the shared host this study and the next ones use; boots here, once
        kw = dict(self.kw)
        kw.setdefault("log", self.log)
        self.pool = GP.Pool(raw.root, ExpAdapter(self.cfg, self.files, self.before_order, self.op_files), self.factory,
                            hold=True, **kw)

        def go():
            try:
                self.out["summary"] = self.pool.run(None)
            except BaseException as e:   # noqa: BLE001  reported by submit
                self.out["error"] = repr(e)
        self.thread = threading.Thread(target=go, daemon=True, name="exp-pool")
        self.thread.start()

    def submit(self, units, raw, on_result=None, should_stop=None):
        local = [u for u in units if not _wanted(u)]
        gpu = [u for u in units if _wanted(u)]
        stopped = False
        for u in local:
            if should_stop and should_stop():
                return dict(stopped=True)
            res, arrays = self.api.run(u)
            raw.write_result(u["unit_id"], res, arrays)
            if on_result:
                on_result(u["unit_id"], res)
        if not gpu:
            return dict(stopped=False)
        self._start(raw)
        self.pool.add_units(gpu)
        gone = self.pool.queue.skip(list(self.skipped), "skipped by the study") if self.skipped else []
        if gone:
            self.log(f"{len(gone)} queued unit(s) the study skipped left the pool queue: " + ", ".join(gone[:5]))
        left = {u["unit_id"] for u in gpu}
        while left:
            for uid in sorted(left):
                st = self.pool.queue.state_of(uid)
                if st == "done":
                    left.discard(uid)
                    if on_result:
                        on_result(uid, raw.result(uid))
                elif st == "failed":
                    left.discard(uid)
                    res = dict(status="error", unit_id=uid, error="the pool gave up on this unit (see pool.log)")
                    raw.write_result(uid, res)
                    if on_result:
                        on_result(uid, res)
            if not left:
                break
            why = should_stop() if should_stop else None
            if why:
                held = self.hold(raw, why) if getattr(why, "hold_minutes", 0) > 0 else None
                if held is None:
                    self.stop(raw, why if isinstance(why, str) else "early cancel")
                stopped = True
                return dict(stopped=True, left=sorted(left), pool_error=self.out.get("error"), held=held)
            if not self.thread.is_alive():
                break
            time.sleep(self.poll_s)
        return dict(stopped=stopped, left=sorted(left), pool_error=self.out.get("error"))

    def hold(self, raw, why):
        """Hold on fail: keep the GPUs, put the cut units and the failed ones back to pending (the failed results move to
        ``failed_results/``), and return the hold document, or None (no live GPU: the caller cancels as usual)."""
        import shutil
        failed = list(why.failed_fn() if why.failed_fn else [])
        if self.pool is None:
            return None
        doc = self.pool.hold_on_fail(str(why), why.hold_minutes, requeue=failed)
        if doc:
            ids = []
            for wid in doc.get("workers") or []:
                w = self.pool.workers.get(wid)
                try:
                    iid = (w._session_receipt() or {}).get("instance_id") if w is not None else None
                except Exception:   # noqa: BLE001  a missing receipt only leaves the id out of the note
                    iid = None
                ids.append(iid or wid)
            doc["instances"] = ids
            # the workers still verify the cut order's result files against its index: move the failed results aside
            # only once every claimed unit is released (``Worker._cut`` done)
            end = time.time() + self.pool.cancel_grace_s + 30.0
            while self.pool.queue.counts()["claimed"] and time.time() < end and self.thread.is_alive():
                time.sleep(self.poll_s)
            # a failed unit still claimed when the hold began (its batch was being cut) is marked done only once the
            # worker settles that batch, after ``hold_on_fail``'s reopen skipped it: reopen again now (once 47 of 48
            # failed units stayed done, so the resume ran 1 unit and the wave closed on 4 rows)
            late = self.pool.queue.reopen(failed, "hold on fail (settled after the cut): " + str(why))
            if late:
                self.pool.log(f"hold on fail: {late} more failed units reopened once their batch settled")
            for uid in failed:
                src = raw.result_dir(uid)
                if os.path.isdir(src):
                    dst = raw.path("failed_results", f"{uid}_{int(time.time())}")
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
        return doc

    def held(self):
        return self.pool is not None and self.pool.held() and self.thread.is_alive()

    def resume(self, code_dir):
        return self.pool.resume(code_dir)

    def release(self, reason="released"):
        """Close the held GPUs at once (``Pool.cancel``)."""
        if self.pool is not None:
            self.pool.cancel(reason)

    def stop(self, raw, reason="early cancel"):
        """Cancel the pool: nothing new is claimed and the orders running on the hosts are cut (``Pool.cancel``)."""
        from studygate.infra import gpu_pool as GP
        if self.pool is not None:
            self.pool.cancel(reason)
        else:
            GP.write_cancel(raw.root, reason)

    def spent_usd(self):
        gpu = self.pool.committed_usd() if self.pool is not None else 0.0
        return gpu + self.api.cost_usd

    def accrued_usd(self):
        """Money actually spent so far: GPU time accrued by every worker, plus API calls. ``spent_usd`` is the worst case
        (each live worker at its hard limit), which equals the cap whenever ``--max-minutes`` was sized to it, so a running
        cap check on it once cancelled a run at its first result."""
        gpu = self.pool.spent_usd() if self.pool is not None else 0.0
        return gpu + self.api.cost_usd

    def close(self, timeout=600, keep_warm=0.0, end=None):
        """End the pool. Under ``--keep-warm`` the shared host is left up idle when ``keep_warm`` > 0 (the study ended
        normally or with a study-level failure; ``end`` is ``warm.classify_end``'s answer), else closed at once. The summary
        and ``pool_receipt.json`` then carry a ``warm`` block: the hold's plan (``WarmHost.leave``) with ``kept_after``, or
        ``kept: false`` with ``closed_because``."""
        if self.pool is None:
            if self.warm is not None and self.warm.host.is_open() and not isinstance(self.warm, WarmAttach):
                self.warm.stop_now("the study never started")
            return dict(backend="pool", usd=self.api.cost_usd)
        self.pool.release_hold()
        self.thread.join(timeout)
        s = dict(self.out.get("summary") or {})
        s.update(backend="pool", usd=round(self.spent_usd(), 4), error=self.out.get("error"))
        if self.warm is not None:
            end = dict(end or (W.classify_end() if keep_warm > 0 else
                               dict(keep=False, kept_after=None, closed_because="the study did not end normally")))
            if end["keep"] and (s.get("fatal") or s.get("error")):      # the pool itself failed: the host is suspect
                end = dict(keep=False, kept_after=None,
                           closed_because=f"host or pool failure: {s.get('fatal') or s.get('error')}"[:200])
            doc = self.warm.leave(self.raw_root, kept_after=end["kept_after"]) if end["keep"] and keep_warm > 0 else None
            if doc is None:
                why = self.warm.closed_because or end["closed_because"] or "no time left"
                doc = dict(kept=False, kept_after=None, closed_because=why)
                if not self.warm.host.state().get("status") == "closed":
                    if self.warm.stop_now(why) is None and isinstance(self.warm, WarmAttach):
                        doc = dict(kept=True, kept_after=None, closed_because=None,
                                   note="left up: other study slots are queued or running on this host")
            s["warm"] = doc
            _note_pool_receipt(self.raw_root, doc)
        return s


def pool_kw_for(spec, **over):
    """The Pool's limits from the spec's locked hardware block (worst-case price, hard minutes, max GPUs, cap)."""
    h = spec.hardware
    kw = dict(max_gpus=h.max_gpus, max_usd=h.worst_gpu_usd(), max_minutes=h.max_minutes,
              hourly_usd=h.worst_hourly_usd)
    kw.update(over)
    return kw


def make_compute(spec, backend, raw=None, *, cfg=None, caller=None, allow_launch=False, wait_capacity=0.0, max_gpus=None,
                 factory=None, pool_over=None, shared_host=None, keep_warm=0.0, warm_dir=None, warm_factory=None,
                 warm_attach=None, before_order=None, op_files=(), local_ops=None, experimental=False, log=print):
    """The compute of a run. ``backend``: ``local`` (this machine, in process), ``pool-local`` (the pool over real
    local ``nm_job.py`` hosts), ``lambda`` (paid) or ``factory`` (tests pass a backend factory through ``factory``). ``shared_host`` (``run
    --shared-host DIR``): the pool's one worker attaches to that shared host (``infra/shared_host.SharedBackend``, its
    slot capped at the spec's worst GPU cost) instead of launching; one GPU only; ``lambda`` still needs
    ``allow_launch`` (the slot spends the host's reserved money) but no capacity wait (nothing is launched).
    A shared host that is not an emulated local one is a paid host: whatever ``backend`` says, a slot on it needs
    ``experimental`` and ``allow_launch`` (refused before any network call). ``op_files``: the study's own host-side op files (``Study.op_files``), loaded here for ``local`` and shipped to the
    host for the pool backends. ``local_ops``: its sandbox-side ops (``Study.local_ops()``)."""
    api = ApiCompute(caller, local_ops)
    op_files = [os.path.abspath(p) for p in op_files or ()]
    keep_warm = max(float(keep_warm or 0.0), 0.0)
    if warm_attach:      # the registry's warm host (``run`` found it): a slot on it, and the hold renewed at a normal end
        if not keep_warm or shared_host:
            raise SystemExit("a warm-registry attach needs keep-warm minutes and no --shared-host")
        shared_host = os.path.abspath(warm_attach)
    elif keep_warm and (shared_host or backend not in ("lambda", "pool-local") or spec.kind != "gpu"):
        raise SystemExit("--keep-warm starts its own shared host: it needs a gpu study on lambda or pool-local and no "
                         "--shared-host (a study that attaches to a host leaves it as it found it; the host's idle stop "
                         "was set when it started)")
    if backend == "local" or spec.kind in ("api", "cpu"):
        if shared_host:
            raise SystemExit("--shared-host needs a pool backend (pool-local or lambda)")
        return LocalCompute(cfg, api, op_files=op_files)
    over = dict(pool_over or {})
    if max_gpus is not None:
        over["max_gpus"] = int(max_gpus)
    kw = pool_kw_for(spec, **over)
    if backend == "factory":
        return PoolCompute(cfg, factory, kw, api, log=log, warm=warm_factory, before_order=before_order, op_files=op_files)
    from studygate.infra import gpu_pool as GP
    warm = None
    if keep_warm and not warm_attach:
        if int(kw["max_gpus"]) != 1:
            raise SystemExit("--keep-warm runs the study on one shared GPU: use --max-gpus 1")
        warm_dir = os.path.abspath(warm_dir or os.path.join(raw.root, "warm_host"))
        warm = WarmHost(warm_dir, "lambda" if backend == "lambda" else "local", cfg, kw, keep_warm,
                        allow_launch=allow_launch, wait_capacity=wait_capacity, log=log, host_factory=warm_factory)
        if backend == "lambda" and (not allow_launch or wait_capacity <= 0):
            raise SystemExit("a lambda launch needs --allow-launch and --wait-capacity <minutes> (GPUs free up for "
                             "seconds at a time, so the launch must wait for capacity itself)")
        shared_host = warm_dir
    elif warm_attach:
        warm = WarmAttach(warm_attach, "lambda" if backend == "lambda" else "local", keep_warm, log=log,
                          host_factory=warm_factory)
    if shared_host:
        if int(kw["max_gpus"]) != 1:
            raise SystemExit("--shared-host runs on the shared host's one GPU: use --max-gpus 1")
        from studygate.infra import shared_host as SHM
        if SHM.host_is_paid(shared_host):       # the host's own record decides, not the --backend flag
            if backend != "lambda":
                paid.require(experimental)
            if not allow_launch:
                raise SystemExit("refused: a slot on a paid shared host needs --allow-launch (only the session holding "
                                 "the user's approval and the ledger reservation runs paid work)")
        if backend == "lambda" and not allow_launch:
            raise SystemExit("refused: a slot on a paid shared host needs --allow-launch (only the session holding "
                             "the user's approval and the ledger reservation runs paid work)")
        if backend not in ("lambda", "pool-local"):
            raise ValueError(f"unknown backend {backend!r}")
        fac = GP.step_backend_factory(backend, cfg, os.path.join(raw.root, "sessions"), shared_host=shared_host,
                                      max_usd=kw["max_usd"], extra_files=op_files)
        return PoolCompute(cfg, fac, kw, api, log=log, warm=warm, before_order=before_order, op_files=op_files)
    if backend == "lambda":
        if not allow_launch:
            raise SystemExit("refused: a paid launch needs --allow-launch (only the session holding the user's "
                             "approval and the ledger reservation launches)")
        if wait_capacity <= 0:
            raise SystemExit("a lambda launch needs --wait-capacity <minutes> (GPUs free up for seconds at a time, so "
                             "the launch must wait for capacity itself)")
        fac = GP.step_backend_factory("lambda", cfg, os.path.join(raw.root, "sessions"), allow=True, wait_capacity=wait_capacity,
                                      hourly_usd=kw["hourly_usd"], extra_files=op_files)
        return PoolCompute(cfg, fac, dict(kw, wait_capacity=wait_capacity), api, log=log, before_order=before_order,
                           op_files=op_files)
    if backend == "pool-local":
        fac = GP.step_backend_factory("local", cfg, os.path.join(raw.root, "sessions"), hourly_usd=kw["hourly_usd"], extra_files=op_files)
        return PoolCompute(cfg, fac, kw, api, log=log, before_order=before_order, op_files=op_files)
    raise ValueError(f"unknown backend {backend!r}")
