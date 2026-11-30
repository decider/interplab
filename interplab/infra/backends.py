"""Backends: where a GPU session runs. Each offers ``open(run_id, max_minutes) -> session``, ``attach(state)``
and ``close(session) -> {seconds, cost_usd, ...}``; a session offers ``alive()``, ``transport`` (jlist, jget, jput)
and ``local_dirs()``.

- ``LocalBackend``: an emulated GPU host on this machine: ``nm_job.py serve`` in a job folder, on the configured
  (tiny) model. Used by the smoke tests and by ``--backend pool-local``.
- ``LambdaBackend``: a rented GPU through ``python -m interplab.core.launch start``. It never launches unless
  ``allow_launch`` is set, and it always runs the pre-launch check on the exact job folder first.
- ``LambdaWaitBackend``: the same with a capacity wait and the cost-cap controller. This is the one paid runs use.
"""
import json
import os
import subprocess
import sys
import time

from interplab.infra import gpu_session


def host_files():
    """The files a job ships to the GPU host: every ``.py`` in ``interplab/host`` except ``__init__.py``."""
    h = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "host")
    return sorted(os.path.join(h, f) for f in os.listdir(h) if f.endswith(".py") and f != "__init__.py")


def early_dir(session):
    """The one directory Handshake.poll takes for already-fetched results: the side fetcher's ``early/`` (the first
    of a Lambda session's ``local_dirs()``, ``[early, out]``), or None (a local session has none). poll() joins it
    with a file name, so it must be a path, never the list."""
    dirs = session.local_dirs() if hasattr(session, "local_dirs") else None
    if not dirs:
        return None
    return dirs if isinstance(dirs, str) else dirs[0]


class LocalSession:
    def __init__(self, host, info):
        self.host, self.info, self.transport = host, info, host

    def alive(self):
        return self.host.alive()

    def local_dirs(self):
        return []


class LocalBackend:
    """An emulated GPU host on this machine: nm_job.py serve in a job dir, on the configured (tiny) model."""
    name = "local"

    def __init__(self, cfg, files, phases_root, python=None, hourly_usd=None, env=None):
        self.cfg, self.files, self.phases_root, self.python, self.env = cfg, list(files), phases_root, python, env
        self.hourly_usd = float(hourly_usd if hourly_usd is not None else cfg["host.hourly_usd"])

    def open(self, run_id, max_minutes):
        from interplab.smoke import common
        job = os.path.join(self.root_for(run_id), "job")
        common.build_job_dir(job, self.cfg, run_id, files=self.files,
                             job_extra=dict(max_minutes=max_minutes, deadline_unix=time.time() + max_minutes * 60))
        host = common.LocalHost(job)
        host.mark_uploaded(os.listdir(job))
        host.start(python=self.python, env=self.env)
        return LocalSession(host, dict(backend="local", job=job, pid=host.pid, started=time.time()))

    def root_for(self, run_id):
        return os.path.join(self.phases_root, run_id)

    def attach(self, st):
        from interplab.smoke import common
        info = st.get("session") or {}
        host = common.LocalHost(info["job"])
        return LocalSession(host, info)

    def close(self, session, timeout=300):
        t0 = time.time()
        while session.alive() and time.time() - t0 < timeout:
            time.sleep(0.1)
        if session.alive():
            session.host.kill()
        r = session.host.finish(python=self.python)
        secs = time.time() - float(session.info.get("started", t0))
        return dict(seconds=secs, cost_usd=secs / 3600 * self.hourly_usd, host="local", finish_rc=r.returncode)


class LaunchRefused(RuntimeError):
    pass


class LambdaSession:
    def __init__(self, session_dir, info):
        self.dir, self.info = session_dir, info
        self.transport = gpu_session.LambdaTransport(session_dir)

    def _receipt(self):
        p = os.path.join(self.dir, "receipt.json")
        return json.load(open(p)) if os.path.exists(p) else {}

    def alive(self):
        r = self._receipt()
        return bool(r.get("instance_id")) and not r.get("termination_verified")

    def terminate_accepted(self):
        return bool(self._receipt().get("terminate_accepted"))

    def verify_closed(self):
        """One termination check (lookup only, no terminate request) that records the close when it sees it."""
        from interplab.infra import lambda_session as ls
        return ls.Session(self.dir).verify_closed("close_wait_verify")

    def local_dirs(self):
        return [os.path.join(self.dir, "early"), os.path.join(self.dir, "out")]


class LambdaBackend:
    """A rented GPU through interplab.core.launch. Never launches unless allow_launch=True (the user's confirmation and
    a ledger reservation first); always runs gpu_session.prelaunch_check on the exact job dir first."""
    name = "lambda"

    def __init__(self, cfg, host_files, phases_root, allow_launch=False, max_usd=None, repo_info=gpu_session.hf_repo_info):
        self.cfg, self.files, self.phases_root = cfg, list(host_files), phases_root
        self.allow, self.max_usd, self.repo_info = allow_launch, max_usd, repo_info
        self.hourly_usd = float(cfg["host.hourly_usd"])

    def open(self, run_id, max_minutes):
        base = os.path.join(self.phases_root, run_id)
        spec, files = gpu_session.prepare_job_files(os.path.join(base, "prep"), self.cfg, run_id, self.files, max_minutes)
        job = gpu_session.preview_job_dir(os.path.join(base, "prep"), spec, files)
        problems = gpu_session.prelaunch_check(job, self.cfg, self.repo_info)
        if problems:
            raise LaunchRefused("pre-launch check: " + "; ".join(problems))
        if not self.allow:
            raise LaunchRefused("a launch needs --allow-launch, given only after the user's confirmation and a ledger "
                                "reservation (a launch spends money)")
        sdir = os.path.join(base, "session")
        subprocess.run(gpu_session.launch_command(spec, sdir, files, self.cfg, max_minutes), check=True)
        if self.max_usd is not None:   # the cost-cap controller
            subprocess.Popen([sys.executable, "-m", "interplab.infra.attach_controller", sdir, "all_done", "--max-usd",
                              str(self.max_usd)], stdout=open(os.path.join(sdir, "controller.log"), "a"),
                             stderr=subprocess.STDOUT, start_new_session=True)
        return LambdaSession(sdir, dict(backend="lambda", dir=sdir))

    def attach(self, st):
        info = st.get("session") or {}
        return LambdaSession(info["dir"], info)

    def close(self, session, timeout=3600, verify_every_s=180):
        return lambda_close(session, timeout, verify_every_s)


def lambda_close(session, timeout=3600, verify_every_s=180):
    """Wait for a LambdaSession to end and return its receipt (seconds, cost_usd or cost_unknown); the shared GPU host's
    close uses it too (interplab/infra/shared_host.py)."""
    # Wait for the session's own termination check, and once its terminate was accepted run a check of our own
    # every verify_every_s: Lambda can take longer to drop an instance than lambda_session waits, and the watchdog
    # re-checks only at the hard deadline (a driver once sat about 40 minutes on a host that was already closed).
    t0 = time.time()
    next_verify = t0 + verify_every_s
    while session.alive() and time.time() - t0 < timeout:
        time.sleep(30)
        if time.time() >= next_verify and session.alive() and session.terminate_accepted():
            next_verify = time.time() + verify_every_s
            session.verify_closed()
    r = session._receipt()
    out = dict(seconds=(r.get("terminated_observed_unix", time.time()) - r.get("launch_requested_unix", t0)),
               cost_usd=None, host=r.get("type", "lambda"))
    if r.get("cost_upper_bound_usd") is not None:
        out["cost_usd"] = float(r["cost_upper_bound_usd"])
        return out
    # No cost on the receipt (lambda_session records termination without a price) or the wait ended before
    # termination was verified: the cost is unknown, never 0. Callers count it at the host's hard limit.
    path = os.path.join(session.dir, "receipt.json")
    if r.get("cost_unknown_reason"):
        why = r["cost_unknown_reason"]
    elif not r.get("termination_verified"):
        why = f"termination not verified when the close wait ended ({timeout} s)"
    else:
        why = "the receipt has no cost_upper_bound_usd"
    out.update(cost_unknown=True, cost_unknown_reason=why, receipt_path=path)
    warn_unknown_cost(path, why)
    return out


def warn_unknown_cost(path, why):
    """The loud line for a host whose cost is unknown: where its receipt is and how to settle it by hand."""
    msg = (f"WARNING: GPU host cost UNKNOWN ({why}); receipt {path}. Not counted as 0: budgets count the host's hard "
           "limit. Settle the ledger by hand from the Lambda bill and pass the cost to analysis (analyze --gpu-usd <usd>).")
    print(msg, file=sys.stderr, flush=True)
    return msg


def unknown_cost(info):
    """True when a backend close() result carries no usable cost (unknown, never 0)."""
    return bool(info) and (bool(info.get("cost_unknown")) or ("cost_usd" in info and info["cost_usd"] is None))


class LambdaWaitBackend:
    """The LambdaBackend, launched with ``--wait-capacity`` (a paid launch always waits for capacity) and
    watched by the cost-cap controller (``interplab.infra.attach_controller --max-usd``) at
    the session's hard limit, --max-minutes / 60 x the hourly price of the type that was actually launched (read from
    the session's receipt), and never above ``max_usd`` (a plan's ``--max-gpu-usd``) when one is given. The controller
    stops the host at the time its cap buys at the launched price; with the design's rate on a pricier fallback type
    that came before the host's own deadline (25 minutes were once lost that way).

    A subclass changes the host's commands (``RUNS``), extra end-of-run fetch patterns (``FETCH``), the job files
    (``job_files``) or the controller's cap (``controller_usd``): the shared GPU host does (interplab/infra/shared_host.py)."""
    RUNS = None    # None: a job's (gpu_session.SERVE_RUNS)
    FETCH = ()

    def __init__(self, cfg, files, root, allow, wait_capacity, hourly_usd, max_hourly_usd=None, max_usd=None, types=None):
        self.inner = LambdaBackend(cfg, files, root, allow_launch=allow)
        self.wait, self.name, self.hourly_usd = wait_capacity, "lambda", float(hourly_usd)
        self.types = list(types) if types else None     # named on a command line (gpu_pool run --gpu-types)
        # The worst case was computed at ``hourly_usd``. A type the provider now quotes above that price is not
        # launched: the launch keeps waiting for a type within the price, and its log says which were skipped.
        self.max_hourly_usd = float(hourly_usd) if max_hourly_usd is None else max_hourly_usd
        self.max_usd = None if max_usd is None else float(max_usd)

    def session_info(self, run_id):
        """Where the session will live, known before the launch starts (the driver records it first)."""
        return dict(backend="lambda", dir=os.path.join(self.inner.phases_root, run_id, "session"))

    def job_files(self, prep, run_id, max_minutes):
        """(spec, --file list) for the launch: the effective config, job.json and the host files."""
        i = self.inner
        return gpu_session.prepare_job_files(prep, i.cfg, run_id, i.files, max_minutes)

    def launch_types(self, env=None):
        """The instance types this launch may take: the ones named on the command line, else the config's (for a study,
        its ``hardware.gpu_types``). ``INTERPLAB_LAUNCH_TYPES`` narrows that list to some of its types, without changing
        the config the host hashes. It can only take types away: one the design does not name is refused, so a
        variable left over in a shell never rents a machine that nobody costed."""
        env = os.environ if env is None else env
        named = list(self.types or self.inner.cfg["host.instance_types"])
        asked = env.get("INTERPLAB_LAUNCH_TYPES", "").split()
        extra = [t for t in asked if t not in named]
        if extra:
            raise LaunchRefused(f"INTERPLAB_LAUNCH_TYPES names {', '.join(extra)}, which this run does not list (it lists "
                                f"{', '.join(named)}). The variable can only narrow a launch to some of the run's own "
                                "types. Unset it, or add the type and its price to the study's hardware.gpu_types")
        return [t for t in named if t in asked] if asked else named      # the design's order: cheapest first

    def controller_usd(self, max_minutes, launched_hourly_usd=None):
        """The cost-cap controller's --max-usd: the session's hard limit at the launched type's hourly price (the
        design's ``hourly_usd`` when it is not known), never above ``max_usd`` when given. On the design's own type
        this is the old value, max_minutes / 60 x hourly_usd. Without ``max_usd`` the old value is kept on every type."""
        if self.max_usd is None:
            # No plan cap given: keep the old cap (the design's rate), so a pricier fallback type can never spend past
            # a reservation that was priced at that rate; the host may then stop early on such a type.
            return max_minutes / 60 * self.hourly_usd
        rate = float(launched_hourly_usd) if launched_hourly_usd else self.hourly_usd
        return min(max_minutes / 60 * rate, self.max_usd)

    @staticmethod
    def launched_hourly_usd(sdir):
        """The hourly price on the session's receipt (written by the launch once an instance is posted), or None."""
        import json
        try:
            with open(os.path.join(sdir, "receipt.json")) as fh:
                v = json.load(fh).get("hourly_usd")
        except (OSError, ValueError):
            return None
        return float(v) if isinstance(v, (int, float)) and v > 0 else None

    def open(self, run_id, max_minutes):
        i = self.inner
        runs = self.RUNS or gpu_session.SERVE_RUNS
        base = os.path.join(i.phases_root, run_id)
        spec, files = self.job_files(os.path.join(base, "prep"), run_id, max_minutes)
        job = gpu_session.preview_job_dir(os.path.join(base, "prep"), spec, files)
        problems = gpu_session.prelaunch_check(job, i.cfg, i.repo_info, runs=runs)
        if problems:
            raise LaunchRefused("pre-launch check: " + "; ".join(problems))
        if not i.allow:
            raise LaunchRefused("a launch needs --allow-launch, given only after the user's confirmation and a ledger "
                                "reservation (a launch spends money)")
        types = self.launch_types()            # refuses a type the run does not name, before anything is started
        sdir = self.session_info(run_id)["dir"]
        cap = {} if self.max_hourly_usd is None else {"max_hourly_usd": self.max_hourly_usd}
        subprocess.run(gpu_session.launch_command(spec, sdir, files, i.cfg, max_minutes, types=types,
                                                  wait_capacity=self.wait, runs=runs, fetch=self.FETCH, **cap), check=True)
        max_usd = self.controller_usd(max_minutes, self.launched_hourly_usd(sdir))
        subprocess.Popen([sys.executable, "-m", "interplab.infra.attach_controller", sdir, "all_done", "--max-usd",
                          f"{max_usd:.2f}"], stdout=open(os.path.join(sdir, "controller.log"), "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        return LambdaSession(sdir, self.session_info(run_id))

    def attach(self, st):
        return self.inner.attach(st)

    def close(self, session, timeout=3600):
        return self.inner.close(session, timeout)
