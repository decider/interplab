"""Shared GPU host: several studies run one after another on one rented GPU, which boots once.

Booting a host takes 6-19 minutes and a capacity wait can take an hour. A shared host pays both once: it is launched
once and holds a queue; each study attaches to it as a client instead of launching, runs its orders in its own slot,
and detaches without closing it. The host side is ``studygate/host/nm_shared.py``.

  python -m studygate.infra.shared_host start    --dir runs/shared_h1 --max-minutes 240 --reserved-usd 13.16 \\
      --hourly-usd 3.29 --types gpu_1x_h100_pcie --allow-launch --wait-capacity 180
  python -m studygate.infra.shared_host status   --dir runs/shared_h1     # host, current study, queue, progress
  python -m studygate.infra.shared_host queue    --dir runs/shared_h1     # one row per slot
  python -m studygate.infra.shared_host receipt  --dir runs/shared_h1     # per-study shares plus the shared idle line
  python -m studygate.infra.shared_host reattach --dir runs/shared_h1     # after a container restart: helpers again
  python -m studygate.infra.shared_host stop     --dir runs/shared_h1 [--now] [--wait]

A study joins with ``--shared-host runs/shared_h1`` (``python -m studygate.exp run`` takes it too). It attaches instead of launching and detaches at the end; the default (no flag) is unchanged: one study per
host, closed at the end.

What it guarantees:

- **Launch once, checked.** ``start`` refuses unless ``--max-minutes`` x ``--hourly-usd`` fits ``--reserved-usd`` (the
  ledger reservation), and a Lambda launch needs ``--allow-launch`` and ``--wait-capacity`` (AGENTS.md). It launches
  through ``gpu_transport.HostSession`` (recorded before launch, the at-most-6-instances check, re-attach) and
  ``LambdaWaitBackend`` (pre-launch key and repo checks, ``launch.py --wait-capacity``, the watchdog at the host's hard
  deadline, the cost-cap controller at the reservation). No credential goes to the host.
- **Attach, checked.** A study attaches only when its host files and package pins equal the host's, its config holds
  no key and its model repo is public, pinned and ungated. Its slot gets its own minutes: its ``--max-minutes``, cut to
  its ``--max-gpu-usd`` share at the host's price, counted from the slot's start, never past the host's deadline.
- **Money.** Each study's receipt is its slot's wall time on the host (its model load included) at the host's hourly
  price. ``receipt`` splits the host's receipt into those shares plus a "shared idle" line (boot, idle and teardown),
  in units of 0.0001 USD, so the shares and the idle line add up to the host's total exactly.
- **Safety.** A failing study ends only its own slot; the host stops itself after ``--idle-minutes`` (default 15) with
  nothing running or queued, and at its deadline margin; close and termination checks stay as they are
  (``lambda_session.verify_closed``, ``backends.lambda_close``); after a container restart a study re-attaches from its
  own state file and ``reattach`` restarts the host's controller, watchdog and side fetcher.
"""
import argparse
import contextlib
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time

from studygate.common import io as cio
from studygate.common import paid
from studygate.infra.backends import LambdaWaitBackend

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROGRESS_PY = os.path.join(ROOT, "studygate", "common", "progress.py")
SHARED_RUNS = ("python nm_shared.py serve", "python runner.py finish")
SHARED_FETCH = ("shared_progress.json", "shared_events.jsonl", "queue_*.json", "accepted_*.json", "slotstart_*.json",
                "slotdone_*.json")
PIN_KEYS = ("pins.host_packages", "pins.torch", "pins.transformers")
STOPPED_PHASES = ("shared_stopped", "shared_error", "all_done")
DEFAULT_IDLE_MINUTES = 15.0
UNIT = 10000   # receipts in 0.0001 USD units, so shares and idle add up exactly


def units(usd):
    return int(round(float(usd) * UNIT))


def share_units(seconds, hourly):
    return units(float(seconds) / 3600 * float(hourly))


def host_job_files():
    """What a shared host ships: every host file (nm_shared.py among them) and progress.py (stdlib only)."""
    from studygate.infra import gpu_transport as GT
    return GT.host_files() + [PROGRESS_PY]


def manifest(files):
    from studygate.host import nm_orders
    return {os.path.basename(f): nm_orders.sha256_file(f) for f in files}


def host_settings(**over):
    from studygate.host import nm_shared
    out = dict(nm_shared.DEFAULTS, schema=nm_shared.SCHEMA)
    out.update({k: v for k, v in over.items() if v is not None})
    return out


# ------------------------------------------------------------------------------------------------------ host backends
class SharedLambdaBackend(LambdaWaitBackend):
    """``LambdaWaitBackend`` running nm_shared.py instead of nm_job.py, with shared.json in the job and the cost-cap
    controller set to the ledger reservation."""
    RUNS = SHARED_RUNS
    FETCH = SHARED_FETCH

    def __init__(self, cfg, files, root, allow, wait_capacity, hourly_usd, settings, reserved_usd):
        super().__init__(cfg, files, root, allow, wait_capacity, hourly_usd)
        self.settings, self.reserved_usd = dict(settings), float(reserved_usd)

    def job_files(self, prep, run_id, max_minutes):
        spec, files = super().job_files(prep, run_id, max_minutes)
        p = os.path.join(prep, "shared.json")
        cio.write_json(p, self.settings)
        return spec, files + [p]

    def controller_usd(self, max_minutes, launched_hourly_usd=None):
        return self.reserved_usd


def _local_backend_class():
    from studygate.infra import backends

    class SharedLocalBackend(backends.LocalBackend):
        """An emulated shared host for STUDYGATE_TEST=1 runs and tests: nm_shared.py serve in a local job dir."""

        def __init__(self, cfg, files, root, python=None, hourly_usd=None, env=None, settings=None):
            super().__init__(cfg, files, root, python=python, hourly_usd=hourly_usd, env=env)
            self.settings = dict(settings or host_settings())

        def open(self, run_id, max_minutes):
            from studygate.smoke import common
            job = os.path.join(self.root_for(run_id), "job")
            common.build_job_dir(job, self.cfg, run_id, files=self.files,
                                 job_extra=dict(max_minutes=max_minutes, deadline_unix=time.time() + max_minutes * 60))
            cio.write_json(os.path.join(job, "shared.json"), self.settings)
            host = common.LocalHost(job)
            host.mark_uploaded(os.listdir(job))
            host.start(python=self.python, env=self.env, script="nm_shared.py")
            return backends.LocalSession(host, dict(backend="local", job=job, pid=host.pid, started=time.time()))
    return SharedLocalBackend


def host_is_paid(path):
    """True when the shared host recorded in ``<path>/host.json`` is not an emulated local one (a rented GPU bills by
    the hour). Reads the record only: no network call, no folder is created. A folder with no record holds no host
    to attach to, so it is not paid."""
    rec = cio.read_json(os.path.join(os.path.abspath(path), "host.json"), {}, missing_ok=True) or {}
    if not rec:
        return False
    kinds = {rec.get("kind"), (rec.get("info") or {}).get("backend")} - {None}
    return not kinds <= {"local"}                     # free only when every kind it records is local


# ------------------------------------------------------------------------------------------------------ the host
class SharedHost:
    """The shared host recorded in ``<dir>/host.json`` (a ``gpu_transport.HostSession`` state file plus the shared
    settings), seen from any process in this sandbox."""

    def __init__(self, path, log=print, sleep=time.sleep):
        self.dir = os.path.abspath(path)
        os.makedirs(self.dir, exist_ok=True)
        self.st_path = os.path.join(self.dir, "host.json")
        self.log, self.sleep = log, sleep

    # -- records
    def state(self):
        return cio.read_json(self.st_path, {}, missing_ok=True) or {}

    def put(self, st):
        cio.write_json(self.st_path, st)

    @contextlib.contextmanager
    def lock(self):
        """One writer of the host's base dir at a time in this sandbox (queue numbers, stop files)."""
        with open(os.path.join(self.dir, "attach.lock"), "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def run_id(self):
        return self.state().get("run_id")

    def info(self):
        return self.state().get("info") or {}

    def is_open(self):
        st = self.state()
        return st.get("status") == "open" and bool(st.get("info"))

    def base_session(self):
        """The host's session (backends.LambdaSession or LocalSession) from its record, or None."""
        info = self.info()
        if not info:
            return None
        from studygate.infra import backends
        if info.get("backend") == "lambda":
            return backends.LambdaSession(info["dir"], info)
        from studygate.smoke import common
        return backends.LocalSession(common.LocalHost(info["job"]), info)

    def alive(self):
        s = self.base_session()
        return bool(s is not None and self.state().get("status") == "open" and s.alive())

    def lambda_receipt(self):
        info = self.info()
        if info.get("backend") != "lambda":
            return {}
        return cio.read_json(os.path.join(info["dir"], "receipt.json"), {}, missing_ok=True) or {}

    def hourly_usd(self):
        """The host's actual price (the Lambda receipt's) when known, else the price given at start."""
        r = self.lambda_receipt()
        return float(r["hourly_usd"]) if r.get("hourly_usd") else float(self.state().get("hourly_usd") or 0.0)

    def host_type(self):
        return self.lambda_receipt().get("type") or self.info().get("backend") or "shared"

    def started_unix(self):
        r, info = self.lambda_receipt(), self.info()
        return float(r.get("launch_requested_unix") or info.get("started") or self.state().get("launch_started_at") or 0)

    def deadline_unix(self):
        r = self.lambda_receipt()
        if r.get("deadline_unix"):
            return float(r["deadline_unix"])
        st = self.state()
        return float(st.get("opened_at") or self.started_unix() or time.time()) + float(st.get("max_minutes") or 0) * 60

    def time_left_s(self):
        st = self.state()
        margin = float((st.get("settings") or {}).get("deadline_margin_minutes") or 0) * 60
        return self.deadline_unix() - margin - time.time()

    # -- the host's job dir
    def transport(self):
        s = self.base_session()
        return None if s is None else s.transport

    def slot_transport(self, slot):
        """A transport on the study's slot directory (``slots/<slot>`` of the host's job dir); names stay bare."""
        info = self.info()
        sub = f"slots/{slot}"
        if info.get("backend") == "lambda":
            from studygate.infra import gpu_session
            return gpu_session.LambdaTransport(info["dir"], sub=sub)
        from studygate.smoke import common
        return common.LocalHost(os.path.join(info["job"], sub))

    def handshake(self):
        """The base dir's handshake (new files only), shared by every process here: use it under ``lock()``."""
        from studygate.infra import gpu_session
        st = self.state()
        return gpu_session.Handshake(self.transport(), os.path.join(self.dir, f"hs_{st['run_id']}"),
                                     float(st.get("chunk_mb") or 16))

    def phase(self):
        """The host's status.json phase (shared_serving while it accepts studies), or None when unreadable."""
        t = self.transport()
        try:
            return json.loads(t.jget("status.json")).get("phase") if t is not None else None
        except Exception:   # noqa: BLE001
            return None

    def stopped(self):
        """True once the host's supervisor has stopped (the instance may live a minute longer until the controller
        sees all_done and terminates it): no new study can start there."""
        return self.phase() in STOPPED_PHASES

    def _copies(self):
        """Local folders that may hold copies of the base dir's small files: this host's done/ cache and the Lambda
        session's out/ (the end-of-run retrieval) and early/ (the side fetcher)."""
        out = [os.path.join(self.dir, "done", str(self.run_id()))]
        info = self.info()
        if info.get("backend") == "lambda":
            out += [os.path.join(info["dir"], "out"), os.path.join(info["dir"], "early")]
        elif info.get("job"):   # an emulated host's job dir is on this machine
            out.append(info["job"])
        return out

    def base_names(self):
        """File names in the base dir: the live listing, else the local copies."""
        t = self.transport()
        if t is not None and self.alive():
            try:
                return list(t.jlist())
            except Exception:   # noqa: BLE001  fall back to the copies
                pass
        names = set()
        for d in self._copies():
            if os.path.isdir(d):
                names.update(os.listdir(d))
        return sorted(names)

    def read_doc(self, name):
        """A small JSON file of the base dir: a local copy first (done/ keeps every slotdone already read), else the
        live host (the result is then cached in done/). None when it is not there."""
        for d in self._copies():
            p = os.path.join(d, name)
            if os.path.exists(p):
                try:
                    return json.load(open(p))
                except ValueError:
                    pass
        t = self.transport()
        if t is None or not self.alive():
            return None
        try:
            if name not in t.jlist():
                return None
            doc = json.loads(t.jget(name))
        except Exception:   # noqa: BLE001
            return None
        if name.startswith(("queue_", "accepted_", "slotstart_", "slotdone_")):   # written once: keep a copy
            cio.write_json(os.path.join(self._copies()[0], name), doc)
        return doc

    def final_retrieved(self):
        """True when the end-of-run retrieval landed (the Lambda session's out/status.json)."""
        info = self.info()
        return info.get("backend") == "lambda" and os.path.exists(os.path.join(info["dir"], "out", "status.json"))

    # -- start, reattach, stop
    def start(self, kind, cfg, max_minutes, reserved_usd, hourly_usd, *, idle_minutes=DEFAULT_IDLE_MINUTES,
              allow_launch=False, wait_capacity=0, python=None, env=None, files=None, settings=None, repo_info=None,
              instance_count=None):
        """Launch the shared host (recorded before launch) and wait until it answers; returns ``status()``."""
        from studygate.infra import gpu_transport as GT
        st = self.state()
        if st.get("status") in ("open", "launching"):
            raise SystemExit(f"{self.dir} already records a shared host ({st.get('status')}); use status or reattach")
        worst = float(max_minutes) / 60 * float(hourly_usd)
        if worst > float(reserved_usd) + 1e-9:
            raise SystemExit(f"--max-minutes {max_minutes} at {hourly_usd} USD/h is {worst:.2f} USD, above the ledger "
                             f"reservation --reserved-usd {reserved_usd}")
        if kind == "lambda" and not (allow_launch and wait_capacity):
            raise SystemExit("a Lambda launch needs --allow-launch and --wait-capacity <minutes> (AGENTS.md), after the "
                             "the user's go-ahead and the ledger reservation")
        files = list(files or host_job_files())
        sett = host_settings(idle_minutes=float(idle_minutes), **(settings or {}))
        root = os.path.join(self.dir, "sessions")
        if kind == "lambda":
            backend = SharedLambdaBackend(cfg, files, root, allow_launch, wait_capacity, hourly_usd, sett, reserved_usd)
            if repo_info is not None:
                backend.inner.repo_info = repo_info
        else:
            backend = _local_backend_class()(cfg, files, root, python=python, hourly_usd=hourly_usd, env=env,
                                             settings=sett)
        extra = dict(kind=kind, max_minutes=float(max_minutes), reserved_usd=float(reserved_usd),
                     hourly_usd=float(hourly_usd), settings=sett, manifest=manifest(files),
                     pins={k: cfg[k] for k in PIN_KEYS}, chunk_mb=float(cfg["job.upload_chunk_mb"]), created=time.time())
        hs = GT.HostSession(self.st_path, os.path.join(self.dir, "hs"), backend, cfg, max_minutes, closed="fresh",
                            label="shared host", log=self.log, extra=extra, stages=False, instance_count=instance_count)
        hs.open()
        self.log(f"shared host open ({self.run_id()}): {self.dir}; studies join with --shared-host {self.dir}")
        return self.status()

    def reattach(self):
        """After a container restart: restart the Lambda host's cost-cap controller, watchdog and side fetcher (the
        processes a restart kills; launch-gpu-session, "After a container restart"). The host itself keeps running."""
        st = self.state()
        info = self.info()
        if st.get("status") != "open" or info.get("backend") != "lambda":
            self.log(f"nothing to re-attach (status {st.get('status')}, backend {info.get('backend')})")
            return {}
        if self.lambda_receipt().get("termination_verified"):
            self.log("the host's instance is already terminated")
            return {}
        helpers = restart_helpers(info["dir"], float(st["reserved_usd"]), st.get("helpers"), self.log)
        st["helpers"] = helpers
        self.put(st)
        return helpers

    def stop(self, now=False):
        """A stop file in the base dir: the host accepts no new study, skips the queued ones and stops once the running
        slot ends. ``now`` also sends the running slot a stop file (its orders not yet started are indexed not_run)."""
        if not self.alive():
            self.log("the shared host is not alive; nothing to stop")
            return False
        with self.lock():
            self.handshake().send_stop()
        self.log("stop file sent to the shared host")
        if now:
            for row in self.queue():
                if row["state"] == "running":
                    from studygate.infra import gpu_session
                    hs = gpu_session.Handshake(self.slot_transport(row["slot"]),
                                               os.path.join(self.dir, "stops", row["slot"]))
                    hs.send_stop()
                    self.log(f"stop file sent to running slot {row['slot']}")
        return True

    def close(self, timeout=3600):
        """Stop the host and wait for its instance to end (the termination check); record the receipt; return it."""
        from studygate.infra import backends
        st = self.state()
        s = self.base_session()
        if s is None or st.get("status") != "open":
            return st.get("receipt")
        if s.alive():
            self.stop()
        if self.info().get("backend") == "lambda":
            info = backends.lambda_close(s, timeout)
        else:
            t0 = time.time()
            while s.alive() and time.time() - t0 < timeout:
                self.sleep(0.2)
            if s.alive():
                s.host.kill()
            s.host.finish()
            secs = time.time() - float(s.info.get("started", t0))
            info = dict(seconds=secs, cost_usd=secs / 3600 * float(st.get("hourly_usd") or 0), host="local")
        st = self.state()
        st.update(status="closed", closed_at=time.time(), receipt=info)
        self.put(st)
        self.log(f"shared host closed: {info}")
        self.receipts()
        return info

    # -- views
    def queue(self):
        """One row per slot: number, slot, study, state, minutes asked, seconds used and how it ended."""
        from studygate.host import nm_shared
        names = set(self.base_names())
        nums = sorted({int(n[6:10]) for n in names if nm_shared.QUEUE_RE.match(n)} |
                      {int(r["n"]) for r in self.clients()})
        st = self.state()   # a hand-over (gpu_handoff.py) splits the slots: the taker's start after first_n, the offerer's end at last_n
        nums = [n for n in nums if n > int(st.get("first_n") or 0) and (st.get("last_n") is None or n <= int(st["last_n"]))]
        rows = []
        for n in nums:
            req = {k: v for k, v in (self.read_doc(nm_shared.queue_name(n)) or {}).items() if k != "config"}
            acc = self.read_doc(nm_shared.accepted_name(n)) if nm_shared.accepted_name(n) in names else None
            start = self.read_doc(nm_shared.start_name(n)) if nm_shared.start_name(n) in names else None
            done = self.read_doc(nm_shared.done_name(n))
            state = ("done" if done else "refused" if acc and not acc.get("ok") else "running" if start
                     else "queued" if acc else "requested")
            rows.append(dict(n=n, slot=req.get("slot") or (acc or {}).get("slot"), study=req.get("study"), state=state,
                             minutes=req.get("max_minutes"), seconds=(done or {}).get("seconds"),
                             reason=(done or {}).get("reason"), model_reused=(done or {}).get("model_reused"),
                             load_seconds=(done or {}).get("load_seconds"), swap=(done or {}).get("swap")))
        return rows

    def clients(self):
        out = []
        for p in sorted(glob.glob(os.path.join(self.dir, "clients", str(self.run_id()), "*.json"))):
            r = cio.read_json(p, {}, missing_ok=True)
            if r:
                out.append(r)
        return out

    def status(self):
        st = self.state()
        prog = self.read_progress()
        return dict(dir=self.dir, status=st.get("status"), run_id=st.get("run_id"), kind=st.get("kind"),
                    alive=self.alive(), type=self.host_type(), hourly_usd=self.hourly_usd(),
                    reserved_usd=st.get("reserved_usd"), minutes_left=round(self.time_left_s() / 60, 1) if st else None,
                    progress=prog, queue=self.queue() if st.get("info") else [])

    def read_progress(self):
        t = self.transport()
        if t is not None and self.alive():
            try:
                return json.loads(t.jget("shared_progress.json"))
            except Exception:   # noqa: BLE001
                return None
        for d in self._copies():
            p = os.path.join(d, "shared_progress.json")
            if os.path.exists(p):
                return cio.read_json(p, {}, missing_ok=True)
        return None

    def receipts(self, write=True):
        """The host's receipt split into each study's share (its slots' seconds at the host's price) and the shared
        idle line (the rest: boot, idle waits, teardown). Units of 0.0001 USD, so they add up exactly. Before the host
        is closed the total is provisional (now - launch)."""
        st = self.state()
        hourly = self.hourly_usd()
        r = self.lambda_receipt()
        closed = st.get("status") == "closed" or bool(r.get("termination_verified"))
        total_units, total_s, unknown = None, None, None
        if st.get("handed_off_unix"):   # given to another session at this instant: this side's cost ends there
            closed = True
            total_s = float(st["handed_off_unix"]) - self.started_unix()
            total_units = share_units(total_s, hourly)
        elif r:
            end = r.get("terminated_observed_unix") or time.time()
            total_s = float(end) - float(r["launch_requested_unix"])
            if r.get("cost_upper_bound_usd") is not None:
                total_units = units(r["cost_upper_bound_usd"])
            elif r.get("termination_verified"):
                unknown = r.get("cost_unknown_reason") or "the receipt has no cost_upper_bound_usd"
            else:
                total_units = share_units(total_s, hourly)
        elif st.get("receipt"):
            total_s = float(st["receipt"].get("seconds") or 0)
            total_units = units(st["receipt"].get("cost_usd") or 0)
        elif st.get("info"):
            total_s = time.time() - self.started_unix()
            total_units = share_units(total_s, hourly)
        studies, slots = {}, []
        for row in self.queue():
            if row["state"] != "done":
                continue
            u = share_units(row["seconds"] or 0, hourly)
            slots.append(dict(row, usd=u / UNIT))
            s = studies.setdefault(row["study"], dict(seconds=0.0, units=0, slots=[]))
            s["seconds"] += float(row["seconds"] or 0)
            s["units"] += u
            s["slots"].append(row["slot"])
        used = sum(s["units"] for s in studies.values())
        out = dict(dir=self.dir, run_id=st.get("run_id"), closed=closed, hourly_usd=hourly, type=self.host_type(),
                   total_seconds=total_s, total_usd=None if total_units is None else total_units / UNIT,
                   studies={k: dict(seconds=round(v["seconds"], 3), usd=v["units"] / UNIT, slots=v["slots"])
                            for k, v in studies.items()},
                   slots=slots, shared_idle=None, cost_unknown_reason=unknown,
                   note="each study's share is its slots' wall time on the host (model load included) at the host's "
                        "price; the shared idle line is the rest; units of 0.0001 USD, so they add up exactly")
        if total_units is not None:
            idle = total_units - used
            out["shared_idle"] = dict(seconds=None if total_s is None else round(total_s - sum(
                v["seconds"] for v in studies.values()), 3), usd=idle / UNIT)
            out["check"] = dict(sum_units=used + idle, total_units=total_units, ok=used + idle == total_units and idle >= 0)
        if write:
            cio.write_json(os.path.join(self.dir, "shared_receipt.json"), dict(out, format_version=1))
        return out


def _board_guard(host):
    """With a GPU board configured: a study of this session attaching to a host it has offered withdraws the offer (or
    stops if the host was already granted to another session). Does nothing without the board."""
    from studygate.infra import gpu_board as GB
    if not GB.enabled():
        return
    board = GB.board_or_none()
    if board is not None:
        from studygate.infra import gpu_handoff as H
        H.guard_attach(board, host)


def restart_helpers(sdir, max_usd, helpers=None, log=print):
    """Start a Lambda session's cost-cap controller, watchdog and side fetcher again where their recorded PID is gone
    (a container restart kills them; the instance keeps running). Returns ``{name: pid}``; shared by this module's
    ``reattach`` and ``studygate/infra/gpu_pool.py``."""
    helpers = dict(helpers or {})
    cmds = dict(controller=[sys.executable, "-m", "studygate.infra.attach_controller", sdir, "all_done", "--max-usd",
                            f"{float(max_usd):.2f}"],
                watchdog=[sys.executable, "-m", "studygate.infra.lambda_session", "watchdog", "--state", sdir],
                fetch=[sys.executable, "-m", "studygate.core.launch", "fetch", "--session", sdir])
    for name, cmd in cmds.items():
        pid = helpers.get(name)
        if pid and _pid_alive(pid):
            continue
        p = subprocess.Popen(cmd, stdout=open(os.path.join(sdir, f"{name}.log"), "a"), stderr=subprocess.STDOUT,
                             start_new_session=True, cwd=ROOT)
        helpers[name] = p.pid
        log(f"started {name} (pid {p.pid})")
    return helpers


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------------------------------------------ the client
class HostStopped(RuntimeError):
    """The shared host's supervisor has stopped: no new study can start there."""


class SlotSession:
    """A study's session on the shared host: its slot's transport; alive while the host lives and the slot has not
    ended. ``local_dirs`` is empty: the side fetcher reads only the host's base dir."""

    def __init__(self, host, info, transport=None, ttl_s=10.0):
        self.host, self.info, self.ttl_s = host, dict(info), ttl_s
        self.transport = transport if transport is not None else (
            host.slot_transport(info["slot"]) if info.get("slot") else None)
        self._t, self._ended = 0.0, False

    def ended(self):
        """The slot has a slotdone file (it ended, was refused or was skipped); checked at most every ttl_s."""
        if self._ended:
            return True
        if time.time() - self._t >= self.ttl_s:
            from studygate.host import nm_shared
            self._t = time.time()
            self._ended = nm_shared.done_name(int(self.info["n"])) in set(self.host.base_names())
        return self._ended

    def alive(self):
        return bool(self.info.get("slot")) and self.host.alive() and not self.ended()

    def local_dirs(self):
        return []


class SharedBackend:
    """The backend of a study that attaches to a shared host instead of launching (``--shared-host DIR``). It has the
    interface every driver's backend has (``session_info``, ``open``, ``attach``, ``close``), so ``HostSession`` and
    ``ScoreService`` work unchanged: ``open`` queues the study's slot, ``close`` detaches (the study's stop file is
    already in its slot) and returns the study's receipt; neither launches nor terminates anything."""
    name = "shared"

    def __init__(self, shared_dir, cfg, files, study, max_usd=None, repo_info=None, log=print, poll_s=10.0,
                 sleep=time.sleep, extra_files=()):
        self.host = SharedHost(shared_dir, log=log, sleep=sleep)
        self.cfg, self.files, self.max_usd, self.log = cfg, list(files), max_usd, log
        # the study's own op files: not part of the host's launch bundle, sent to the host when the study attaches
        self.extra_files = [os.path.abspath(f) for f in extra_files or ()]
        self.study = re.sub(r"[^a-z0-9_-]+", "-", str(study).lower()).strip("-")[:40] or "study"
        self.repo_info, self.poll_s, self.sleep = repo_info, float(poll_s), sleep

    @property
    def hourly_usd(self):
        return self.host.hourly_usd()

    def session_info(self, run_id):
        return dict(backend="shared", shared=self.host.dir, run_id=run_id, study=self.study)

    def _client_path(self, run_id):
        return os.path.join(self.host.dir, "clients", str(self.host.run_id()), f"{run_id}.json")

    def _wait_open(self):
        """Wait while the shared host is still launching or booting (its Jupyter not up yet)."""
        t0, said = time.time(), 0.0
        while True:
            st = self.host.state()
            if st.get("status") in ("closed", "lost") or (st.get("status") == "open" and not self.host.alive()):
                raise RuntimeError(f"the shared host in {self.host.dir} is not open (status {st.get('status')}); start "
                                   "a new one, or run the study without --shared-host")
            if not st:
                raise RuntimeError(f"no shared host is recorded in {self.host.dir} (python -m studygate.infra.shared_host start)")
            if st.get("status") == "open":
                try:
                    self.host.transport().jlist()
                    if self.host.stopped():
                        raise HostStopped(f"the shared host in {self.host.dir} has stopped ({self.host.phase()}); "
                                          "start a new one, or run the study without --shared-host")
                    return
                except HostStopped:
                    raise
                except Exception as e:   # noqa: BLE001
                    last = repr(e)[:160]
            else:
                last = "launching"
            if time.time() > self.host.deadline_unix() and st.get("status") == "open":
                raise RuntimeError("the shared host reached its deadline")
            if time.time() - said >= 60:
                self.log(f"waiting for the shared host ({last}); {round((time.time() - t0) / 60, 1)} min so far")
                said = time.time()
            self.sleep(self.poll_s)

    def check(self, prep):
        """Every reason this study cannot run on this host (empty: it may attach)."""
        from studygate.host import nm_orders
        from studygate.infra import gpu_session
        st = self.host.state()
        man, out = st.get("manifest") or {}, []
        for f in self.files:
            b = os.path.basename(f)
            if b not in man:
                out.append(f"{b}: not on the shared host (launch it from a checkout that has it)")
            elif man[b] != nm_orders.sha256_file(f):
                out.append(f"{b}: differs from the shared host's copy (the host runs its launch checkout's host code: "
                           "changed host code needs a new host, `python -m studygate.exp warm release --all`)")
        for f in self.extra_files:
            b = os.path.basename(f)
            if b in man:
                out.append(f"{b}: a study's own op file may not have the name of a host file; rename it")
            out += gpu_session.host_file_problems(f, self.cfg["host.key_vars"])
        for k, v in (st.get("pins") or {}).items():
            if self.cfg[k] != v:
                out.append(f"{k}: {self.cfg[k]!r} differs from the host's {v!r} (installed at boot)")
        out += gpu_session.key_problems(prep, self.cfg["host.key_patterns"], self.cfg["host.key_vars"])
        out += gpu_session.repo_problems(gpu_session.host_repos(self.cfg), self.repo_info or gpu_session.hf_repo_info)
        return out

    def minutes(self, max_minutes):
        """The slot's minutes: the study's --max-minutes, cut to its --max-gpu-usd share at the host's price."""
        m = float(max_minutes)
        if self.max_usd is not None and self.hourly_usd > 0:
            m = min(m, float(self.max_usd) / self.hourly_usd * 60)
        return round(m, 3)

    def open(self, run_id, max_minutes):
        """Queue this study's slot (recorded here before it is sent; a rerun after a kill re-sends the same request)."""
        from studygate.host import nm_orders, nm_shared
        from studygate.infra import backends
        self._wait_open()
        _board_guard(self.host)
        path = self._client_path(run_id)
        rec = cio.read_json(path, {}, missing_ok=True) or None
        prep = os.path.join(os.path.dirname(path), run_id)
        if rec is None:
            os.makedirs(prep, exist_ok=True)
            minutes = self.minutes(max_minutes)
            job = dict(run_id=run_id, max_minutes=minutes, study=self.study)
            cfg_path = self.cfg.write(os.path.join(prep, "host_config.json"))
            nm_orders.atomic_write(os.path.join(prep, "job.json"), json.dumps(job, sort_keys=True))
            problems = self.check(prep)
            if problems:
                raise backends.LaunchRefused("shared host: " + "; ".join(problems))
            left = self.host.time_left_s() / 60
            if left < minutes:
                self.log(f"WARNING: the shared host has {left:.1f} min left, under this study's {minutes} min; its slot "
                         "ends at the host's deadline")
            from studygate.infra import gpu_transport as GT
            with self.host.lock():
                names = GT.net_retry(self.host.transport().jlist, tries=3, wait_s=10, sleep=self.sleep, log=self.log)
                nums = [int(n[6:10]) for n in names if nm_shared.QUEUE_RE.match(n)] + [
                    int(r["n"]) for r in self.host.clients()]
                n = max(nums, default=0) + 1
                slot = f"s{n:04d}_{self.study}"
                rec = dict(n=n, slot=slot, run_id=run_id, study=self.study, minutes=minutes, max_usd=self.max_usd,
                           requested_unix=time.time(), host_run_id=self.host.run_id(),
                           request=dict(schema=nm_shared.SCHEMA, n=n, slot=slot, study=self.study, run_id=run_id,
                                        config=open(cfg_path).read(), config_hash=self.cfg.hash, job=job,
                                        max_minutes=minutes, max_usd=self.max_usd, requested_unix=time.time()))
                cio.write_json(path, rec)   # recorded before it is sent
                for f in self.extra_files:   # before the request: the slot must find its op files when it starts
                    self._send_extra(f)
                GT.net_retry(self.host.handshake().put_new, nm_shared.queue_name(n),
                             json.dumps(rec["request"], sort_keys=True), tries=3, wait_s=10, sleep=self.sleep, log=self.log)
            self.log(f"queued on the shared host: {self.study} slot {slot} ({minutes} min)")
        else:
            with self.host.lock():
                self.host.handshake().put_new(nm_shared.queue_name(rec["n"]), json.dumps(rec["request"], sort_keys=True))
        self._wait_accepted(rec)
        return SlotSession(self.host, dict(self.session_info(run_id), slot=rec["slot"], n=rec["n"],
                                           host_run_id=rec["host_run_id"]))

    def _send_extra(self, path):
        """Send one of the study's own op files into the host's job folder: a new file, or the identical one this
        sandbox sent before. Another file of that name already on the host is refused, never replaced."""
        from studygate.infra import backends
        name = os.path.basename(path)
        with open(path) as fh:
            text = fh.read()
        try:
            self.host.handshake().put_new(name, text)
        except RuntimeError as e:
            raise backends.LaunchRefused(f"shared host: {name}: a different file of this name is already on the host "
                                         f"({e}). Rename your op file, or close the host and start a new one "
                                         "(python -m studygate.exp warm release --all)") from None

    def _wait_accepted(self, rec, limit_s=300):
        """Wait until the host has created the slot's directory (seconds), so the caller's reachability wait passes at
        once; a refusal (host stopping, a bad config) raises with the host's reason."""
        from studygate.host import nm_shared
        from studygate.infra import backends
        t0 = time.time()
        while time.time() - t0 < limit_s:
            acc = self.host.read_doc(nm_shared.accepted_name(rec["n"]))
            if acc is not None:
                if not acc.get("ok"):
                    raise backends.LaunchRefused(f"the shared host refused {rec['slot']}: {acc.get('why')}")
                return acc
            if not self.host.alive() or self.host.stopped():
                raise HostStopped("the shared host stopped before it accepted this study")
            self.sleep(min(self.poll_s, 1.0))
        raise TimeoutError(f"the shared host did not accept {rec['slot']} within {limit_s} s")

    def attach(self, st):
        info = dict(st.get("session") or {})
        if not info.get("slot") and info.get("run_id"):
            rec = cio.read_json(self._client_path(info["run_id"]), {}, missing_ok=True)
            if rec:
                info.update(slot=rec["slot"], n=rec["n"], host_run_id=rec["host_run_id"])
        if info.get("host_run_id") and info["host_run_id"] != self.host.run_id():
            info.pop("slot", None)   # recorded on an earlier shared host: that slot is gone
        return SlotSession(self.host, info)

    def close(self, session, timeout=3600):
        """Detach: wait for the slot's end (the caller sent its stop file) and return the study's receipt, its share."""
        from studygate.host import nm_shared
        from studygate.infra import backends
        info = session.info
        if not info.get("slot"):
            return dict(seconds=0.0, cost_usd=0.0, host="shared", shared_host=self.host.dir, note="never queued")
        n = int(info["n"])
        t0 = time.time()
        while True:
            doc = self.host.read_doc(nm_shared.done_name(n))
            if doc is not None or not self.host.alive() or time.time() - t0 >= timeout:
                break
            self.sleep(min(self.poll_s, 2.0))
        hourly = self.hourly_usd
        if doc is None:
            if self.host.final_retrieved() and self.host.read_doc(nm_shared.start_name(n)) is None:
                return dict(seconds=0.0, cost_usd=0.0, host=f"shared:{self.host.host_type()}", shared_host=self.host.dir,
                            slot=info["slot"], n=n, reason="never_started")
            why = f"slot {info['slot']} has no end record (host alive: {self.host.alive()}, waited {timeout} s)"
            path = self.host.st_path
            backends.warn_unknown_cost(path, why)
            return dict(seconds=None, cost_usd=None, cost_unknown=True, cost_unknown_reason=why, receipt_path=path,
                        host=f"shared:{self.host.host_type()}", shared_host=self.host.dir, slot=info["slot"], n=n)
        cost = share_units(doc["seconds"], hourly) / UNIT
        self.log(f"detached from the shared host: {info['slot']} {doc['seconds']:.0f} s, {cost} USD ({doc['reason']})")
        return dict(seconds=float(doc["seconds"]), cost_usd=cost, host=f"shared:{self.host.host_type()}",
                    shared_host=self.host.dir, slot=info["slot"], n=n, study=doc.get("study"), reason=doc["reason"],
                    hourly_usd=hourly, load_seconds=doc.get("load_seconds"), model_reused=doc.get("model_reused"),
                    swap=doc.get("swap"))


# ------------------------------------------------------------------------------------------------------ command line
def host_cfg(model_run, types, hourly_usd):
    """The shared host's own config: host_config.json with the first model to prefetch at boot (the tiny model under
    STUDYGATE_TEST), the instance types and the price. Each study brings its own config to its slot."""
    from studygate.common.hostcfg import build_cfg
    return build_cfg([], {"model.run": model_run, "host.instance_types": list(types), "host.hourly_usd": float(hourly_usd)})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m studygate.infra.shared_host", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="launch the shared host (paid: after the user's go-ahead and a ledger reservation)")
    s.add_argument("--dir", required=True)
    s.add_argument("--max-minutes", type=float, required=True, help="the host's hard limit")
    s.add_argument("--reserved-usd", type=float, required=True, help="the ledger reservation; the cost-cap controller's cap")
    s.add_argument("--hourly-usd", type=float, required=True, help="the price of --types (worst case: minutes x price)")
    s.add_argument("--types", nargs="+", required=True,
                   help="instance types to try, in order (no default: name the types that --hourly-usd prices)")
    s.add_argument("--model-run", default="model.default", help="the model the boot prefetches (each queued study's "
                                                               "own model is prefetched once its slot is accepted)")
    s.add_argument("--idle-minutes", type=float, default=DEFAULT_IDLE_MINUTES, help="stop with nothing queued this long")
    s.add_argument("--slot-idle-minutes", type=float, default=DEFAULT_IDLE_MINUTES,
                   help="end a study's slot after this long with no new orders (a dead driver frees the host)")
    s.add_argument("--backend", choices=["lambda", "local"], default="lambda", help="local: emulated (STUDYGATE_TEST=1)")
    paid.add_flag(s)
    s.add_argument("--allow-launch", action="store_true")
    s.add_argument("--wait-capacity", type=int, default=0)
    s.add_argument("--python", default=None, help="the interpreter of a local host")
    for name in ("status", "queue", "receipt", "reattach"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
    t = sub.add_parser("stop")
    t.add_argument("--dir", required=True)
    t.add_argument("--now", action="store_true", help="also stop the running study's slot")
    t.add_argument("--wait", action="store_true", help="wait for the instance's termination check and the receipt")
    a = ap.parse_args(argv)
    if a.cmd == "start" and a.backend == "lambda":
        paid.require(a.experimental)          # first: before the host folder, a ledger read or any network call
    h = SharedHost(a.dir)
    if a.cmd == "start":
        out = h.start(a.backend, host_cfg(a.model_run, a.types, a.hourly_usd), a.max_minutes, a.reserved_usd,
                      a.hourly_usd, idle_minutes=a.idle_minutes, allow_launch=a.allow_launch,
                      wait_capacity=a.wait_capacity, python=a.python,
                      settings=dict(slot_idle_minutes=a.slot_idle_minutes))
    elif a.cmd == "status":
        out = h.status()
    elif a.cmd == "queue":
        out = h.queue()
    elif a.cmd == "receipt":
        out = h.receipts()
    elif a.cmd == "reattach":
        out = dict(helpers=h.reattach(), status=h.status())
    else:
        out = h.stop(now=a.now)
        if a.wait:
            out = h.close()
    print(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()
