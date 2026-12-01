"""Launch a job on a rented GPU, fetch its result files as they land, and report status.

This is the low-level launcher. A study does not call it by hand: ``interplab.exp run --backend lambda`` builds the
command (``interplab/infra/gpu_session.py``, ``launch_command``), with the setup line, the job's commands and the fetch
patterns taken from the host config.

  python -m interplab.core.launch start --allow-launch --spec SPEC.json --session DIR --types gpu_1x_a10 [...]
         [--max-minutes 120]
         [--upload big_train_data.jsonl] [--upload-binary checkpoint.npz] [--regions us-east-1]
         [--wait-capacity 180 [--poll-seconds 5] [--max-instances N] [--max-hourly-usd USD] [--launch-mode direct|child]]
      Builds DIR/job (runner.py, spec.json, the small files the spec lists under "files"), then starts three
      detached processes (setsid, so stopping this shell cannot kill them): the Lambda session (launch -> run
      the job's commands -> retrieve -> terminate), its watchdog (hard deadline), and the side fetcher.
      With --wait-capacity M it first checks every --poll-seconds (default 5) for up to M minutes until one of
      --types has capacity. Single GPUs free up for seconds at a time, so poll fast. Nothing is billed while it
      waits, and --max-minutes still counts from the launch request.
      The job bundle and acknowledged cleanup watchdog are ready before the wait. When capacity appears, a fresh
      instance count and shared reservation protect the limit on GPU instances, and this process POSTs the launch directly,
      trying every listed type and region in order; the session process then adopts the instance
      (lambda_session launch --adopt). --launch-mode child keeps the old path (a new process re-reads capacity and
      launches). Lambda allows about one API request per second per account, so every waiter on this machine shares
      one capacity read per poll (a small cache file, CAPACITY_CACHE), and a 429 or failed read doubles the pause up
      to 30 s until a read succeeds.
      DIR/launch_timing.jsonl separates the local capacity callback, fresh account check, API-call entry and
      API result. It survives rejected receipt cleanup. Entry is not a wire-send timestamp, and a shared capacity
      snapshot can already be up to one poll old; these timings do not measure provider-side availability age.
  python -m interplab.core.launch fetch --session DIR      the side fetcher (normally started by `start`)
  python -m interplab.core.launch status --session DIR     receipt, phase, progress, fetched files

Results land in DIR/out (final retrieval) and DIR/early (files fetched during the run). Needs LAMBDA_CLOUD_API.
No credentials go to the host. The three processes run on THIS machine: if it stops, nothing on the host ends the
instance, so check the provider's instance list after a restart (docs/GPU.md, "If your machine restarts").
"""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from interplab.common import paid
from interplab.common.cliargs import amount
from interplab.core import job_util
from interplab.host import nm_orders
from interplab.infra.gpu_transport import MAX_INSTANCES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SETUP = "true"           # the host setup line when --setup is not given: install nothing
FETCH = []               # fetch patterns every launch gets; a job names its own with --fetch (the host protocol: nm_*)
POLL_SECONDS = 5.0       # 2 s is too fast; Lambda allows about 1 request/s per account
MAX_BACKOFF_S = 30.0     # a 429 or failed read doubles the pause up to this; a good read resets it
POLL_TIMEOUT_S = 10      # one capacity read; a hung read must not hold the shared lock for a minute
COUNT_EVERY_S = 60       # the live-instance count (for the instance limit) is refreshed this often during the wait, not at launch time
CAPACITY_CACHE = "INTERPLAB_CAPACITY_CACHE"   # env: path of the shared capacity snapshot (default in the temp dir)


def _receipt(state):
    try:
        with open(os.path.join(state, "receipt.json")) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


@contextlib.contextmanager
def launch_slot(state, limit, *, read=None, path=None, timing=None):
    """Reserve a local launch slot against a fresh account list, including pending POSTs.

    The lock covers the count and POST. A receipt-path reservation survives a
    process crash and delayed instance-list visibility; an unresolved launch
    cannot silently free a slot. Visible reserved IDs are counted only once.
    No credentials are written into this registry.
    """
    if not 1 <= limit <= MAX_INSTANCES:
        raise ValueError("max-instances must be between 1 and the account limit")
    from interplab.infra import lambda_session as ls
    path = path or capacity_cache_path() + ".launch-reservations.json"
    read = read or (lambda: ls.api("GET", "/instances", timeout=POLL_TIMEOUT_S)["data"])
    if timing is not None:
        timing.emit("slot_check_start")
    with open(path + ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if timing is not None:
                timing.emit("slot_check_end", allowed=False, reason="lock_busy")
            yield False
            return
        claim = board = None
        try:
            rows = read()
            if timing is not None:
                timing.emit("account_read_complete", listed_instances=len(rows))
            live = {row["id"] for row in rows if row.get("status") != "terminated"}
            try:
                with open(path) as stream:
                    old = json.load(stream)
            except FileNotFoundError:
                old = []
            if not isinstance(old, list) or any(not isinstance(p, str) for p in old):
                raise ValueError("invalid launch reservation registry")
            retained, unlisted = [], 0
            for previous in old:
                receipt = _receipt(previous)
                if receipt.get("termination_verified"):
                    continue
                if any(receipt.get(k) for k in ("instance_id", "launch_reserved", "launch_pending", "launch_unknown")):
                    retained.append(previous)
                    unlisted += receipt.get("instance_id") not in live
            allowed = len(live) + unlisted < limit
            claim = None
            if allowed:     # opt-in GPU board: the other sessions' launches count too, claimed in the same step
                board = _board()
                if board is not None:
                    try:
                        claim = board.claim_launch(os.environ.get("INTERPLAB_GPU_BOARD_STEP") or os.path.basename(os.path.normpath(state)),
                                                   rows=rows)
                    except Exception as error:   # BoardRefused: the limit; BoardError: no push; either way no launch
                        print("gpu board refused the launch:", str(error)[:200], flush=True)
                        allowed = False
            if allowed:
                retained.append(os.path.abspath(state))
            temporary = path + "." + str(os.getpid()) + ".tmp"
            with open(temporary, "w") as stream:
                json.dump(sorted(set(retained)), stream)
            os.replace(temporary, path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if timing is not None:
                timing.emit("slot_check_end", allowed=False, error_type=type(error).__name__)
            print("launch slot unavailable:", type(error).__name__, flush=True)
            if claim is not None:
                board.release(claim_id=claim["claim_id"], why="local slot record failed")
            yield False
            return
        if timing is not None:
            timing.emit("slot_check_end", allowed=allowed, live_instances=len(live), unlisted_reservations=unlisted)
        try:
            yield allowed
        finally:
            if claim is not None:
                from interplab.infra import gpu_board
                gpu_board.finish_launch(board, claim, _receipt(state), step=os.path.basename(os.path.normpath(state)))


def _board():
    """The GPU board, else None. Off by default: ``INTERPLAB_GPU_BOARD`` turns it on; ``--no-board`` forces it off."""
    from interplab.infra import gpu_board
    return gpu_board.board_or_none() if gpu_board.enabled() else None


def start_watchdog(state):
    """Acknowledge an independent cleanup process before any launch POST."""
    ready = os.path.join(state, "watchdog_ready.json")
    process = detached([sys.executable, "-m", "interplab.infra.lambda_session", "watchdog",
                        "--state", state, "--ready-file", ready],
                       os.path.join(state, "watchdog.log"), handle=True)
    end = time.monotonic() + 15
    try:
        while process.poll() is None and time.monotonic() < end:
            try:
                with open(ready) as stream:
                    observed = json.load(stream)
                if observed.get("ready") is True and observed.get("pid") == process.pid:
                    return process
            except (FileNotFoundError, ValueError):
                pass
            time.sleep(.05)
        raise RuntimeError("independent launch watchdog did not become ready")
    except BaseException:
        if process.poll() is None:
            process.terminate()
        raise


def detached(cmd, log_path, handle=False):
    with open(log_path, "a") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=os.environ.copy())
    return p if handle else p.pid


def _tm(event, note, **kw):
    """Telemetry for the capacity wait; never raises and writes only when INTERPLAB_EVENTS is set."""
    try:
        from interplab.common import telemetry
        telemetry.emit(event, actor="controller", phase="wait_capacity", wait="capacity", note=note, **kw)
    except Exception:
        pass


class CapacityReadError(RuntimeError):
    """The shared capacity read failed (for this waiter or another one within the same poll)."""


def capacity_cache_path():
    return os.environ.get(CAPACITY_CACHE) or os.path.join(tempfile.gettempdir(), "interplab_lambda_capacity.json")


def read_capacity(max_age, path=None, now=None, fetch=None):
    """GET /instance-types' "data", shared by every waiter on this machine: a snapshot younger than `max_age` seconds
    is reused, so N waiters still make one request per poll. A failed read is shared too, so all of them back off."""
    import fcntl
    path, now = path or capacity_cache_path(), now or time.time
    if fetch is None:
        def fetch():
            from interplab.infra.lambda_session import api
            return api("GET", "/instance-types", timeout=POLL_TIMEOUT_S)["data"]
    with open(path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # released when the file closes
        try:
            with open(path) as fh:
                snap = json.load(fh)
        except (OSError, ValueError):
            snap = None
        if not (isinstance(snap, dict) and 0 <= now() - float(snap.get("t", 0)) < max_age):
            try:
                snap = dict(t=now(), data=fetch())
            except Exception as e:
                snap = dict(t=now(), error=repr(e)[:200])
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                json.dump(snap, fh)
            os.replace(tmp, path)
    if "error" in snap:
        raise CapacityReadError(snap["error"])
    return snap["data"]


def wait_capacity(types, minutes, every=POLL_SECONDS, on_capacity=None, tick=None, read=None, sleep=None,
                  now=None, max_backoff=MAX_BACKOFF_S):
    """True once one of `types` shows capacity in some region (and `on_capacity(data)`, if given, returns true: it
    launched); False after `minutes`. Checks every `every` seconds; a failed read doubles the pause up to `max_backoff`
    and a good read resets it. `tick()` runs before each read (e.g. a slow refresh of the live-instance count).
    Read-only unless `on_capacity` launches; nothing is billed while it waits."""
    sleep, now = sleep or time.sleep, now or time.time
    read = read or (lambda: read_capacity(every, now=now))
    end, n, delay, seen = now() + minutes * 60, 0, every, None
    _tm("wait_start", f"types={list(types)}")
    while True:
        if tick is not None:
            tick()
        try:
            data = read()
        except Exception as e:   # a failed read is not a reason to stop waiting
            delay = min(delay * 2, max_backoff)
            print(time.strftime("%H:%M:%S"), "capacity check failed:", repr(e)[:200], f"; next check in {delay:g} s",
                  flush=True)
            data = None
        if data is not None:
            delay = every
            free = [t for t in types if data.get(t, {}).get("regions_with_capacity_available")]
            if free and free != seen:   # once per change, so a held launch does not print every poll
                print(time.strftime("%H:%M:%S"), f"capacity for {free[0]} after {n} checks"
                      + (f" (also {', '.join(free[1:])})" if free[1:] else ""), flush=True)
            seen = free or None
            if free and (on_capacity is None or on_capacity(data)):
                _tm("wait_end", f"capacity for {free[0]} after {n} checks", n_items=n)
                return True
        n += 1
        if now() + delay > end:
            _tm("wait_end", f"no capacity after {n} checks", n_items=n)
            return False
        sleep(delay)


class InstanceGate:
    """The limit on GPU instances, checked at launch time without a request in the launch gap: the account's
    live-instance count, refreshed every `every` seconds during the wait (tick) and read fresh only if the cached one
    is older than twice that. allows() is False at `limit` or when no count can be read (a launch is never made
    blind); limit 0 turns the gate off."""

    def __init__(self, limit, every=COUNT_EVERY_S, count=None, now=None):
        if count is None:
            from interplab.infra.gpu_transport import live_instance_count as count
        self.limit, self.every, self.count, self.now = int(limit), float(every), count, now or time.time
        self.n, self.t, self.said = None, float("-inf"), None

    def _say(self, msg):   # once per change: a held launch must not print every poll for hours
        if msg != self.said:
            print(time.strftime("%H:%M:%S"), msg, flush=True)
            self.said = msg

    def refresh(self):
        try:
            self.n, self.t = int(self.count()), self.now()
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "instance count failed:", repr(e)[:200], flush=True)

    def tick(self):
        if self.limit and self.now() - self.t >= self.every:
            self.refresh()

    def allows(self):
        if not self.limit:
            return True
        if self.now() - self.t > 2 * self.every:
            self.refresh()
        if self.n is None or self.now() - self.t > 2 * self.every:
            self._say("capacity, but the live-instance count is unknown; not launching blind")
            return False
        if self.n >= self.limit:
            self._say(f"capacity, but {self.n} GPU instances are live (limit {self.limit}); waiting")
            return False
        self.said = None
        return True


def launch_direct(a, job, runs, cmd, gate=None, launcher=None, before_post=None):
    """Wait for capacity and POST the launch from this process (see the module doc); then start the session process
    on the launched instance. Returns its handle, or raises SystemExit(3) when no capacity came in time."""
    from interplab.infra import lambda_session as ls
    wait_end = time.time() + a.wait_capacity * 60
    def checked_before_post():
        if time.time() >= wait_end:
            raise SystemExit(3)  # A slow fresh count must not extend the free wait.
        if before_post is not None:
            before_post()
    L = launcher or ls.Launcher(a.session, job, a.setup or SETUP, runs, a.max_minutes, a.types, a.regions,
                               max_hourly_usd=getattr(a, "max_hourly_usd", None), before_post=checked_before_post,
                               file_systems=[a.file_system] if getattr(a, "file_system", None) else (),
                               fs_region=getattr(a, "fs_region", None))
    gate = gate or InstanceGate(getattr(a, "max_instances", MAX_INSTANCES))
    timing = getattr(L, "timing", None) or ls.LaunchTiming(a.session)

    def go(data):
        cands = ls.candidates(data, a.types, a.regions)
        timing.observe(len(cands))
        if not cands or time.time() < L.next_post or not gate.allows():
            return False   # (next_post: the launch endpoint's 12 s spacing after a 429)
        with launch_slot(a.session, getattr(a, "max_instances", MAX_INSTANCES), timing=timing) as allowed:
            if not allowed:
                return False
            if L.try_launch(data):
                return True
        print(time.strftime("%H:%M:%S"), "capacity went before the launch landed; waiting again", flush=True)
        return False

    if not wait_capacity(a.types, a.wait_capacity, a.poll_seconds, on_capacity=go, tick=gate.tick):
        print(f"no capacity for {a.types} within {a.wait_capacity} min; nothing launched")
        raise SystemExit(3)
    return detached(cmd + ["--adopt"], os.path.join(a.session, "launch.log"), handle=True)


def start(a):
    paid.require(getattr(a, "experimental", False))      # first: before any ledger read or network call
    if not getattr(a, "allow_launch", False):
        raise SystemExit("refused: a paid launch needs --allow-launch (only the session that holds the user's approval "
                         "and the ledger reservation launches)")
    if not 1 <= getattr(a, "max_instances", MAX_INSTANCES) <= MAX_INSTANCES:
        raise ValueError("max-instances must be between 1 and the account limit")
    S = json.load(open(a.spec))
    job = os.path.join(a.session, "job")
    if os.path.exists(os.path.join(a.session, "receipt.json")):
        raise SystemExit("session dir already used; pick a new one")
    os.makedirs(job, exist_ok=True)
    job_util.copy_runner(job)                  # runner.py and the job_util.py it imports
    json.dump(S, open(os.path.join(job, "spec.json"), "w"))
    for f in S.get("files", []):
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(a.spec)), f), job)
    for f in a.file:   # extra job files (e.g. a step's own GPU script and data)
        shutil.copy(f, job)
    if bool(getattr(a, "file_system", None)) != bool(getattr(a, "fs_region", None)):
        raise SystemExit("--file-system and --fs-region go together")
    runs = a.run or ["python nm_job.py serve", "python runner.py finish"]
    from interplab.infra import gpu_session      # the key check of the job folder, the commands and the uploads
    leaks = gpu_session.launch_key_problems(
        job, [("--setup", a.setup or SETUP)] + [("--run", r) for r in runs],
        [os.path.abspath(u) for u in list(a.upload) + list(getattr(a, "upload_binary", None) or [])])
    if leaks:                                   # before any call to the provider: nothing is rented
        raise SystemExit("refused: this launch would send a key, or a file that could not be checked, to the host ("
                         + "; ".join(leaks[:6]) + "). " + gpu_session.KEY_REFUSAL)
    cmd = [sys.executable, "-m", "interplab.infra.lambda_session", "launch", "--allow-launch", "--experimental",   # both checked above
           "--job", job, "--state", a.session, "--setup", a.setup or SETUP, "--done-phase", "all_done", "--max-minutes", str(a.max_minutes), "--types", *a.types]
    for r in runs:
        cmd += ["--run", r]
    for f in FETCH + a.fetch:
        cmd += ["--fetch", f]
    for u in a.upload:
        cmd += ["--upload", os.path.abspath(u)]
    for u in getattr(a, "upload_binary", None) or []:   # e.g. a checkpoint to resume from
        cmd += ["--upload-binary", os.path.abspath(u)]
    if a.regions:
        cmd += ["--regions", *a.regions]
    if getattr(a, "file_system", None):   # attach at launch; region-locked (docs/GPU.md)
        cmd += ["--file-system", a.file_system, "--fs-region", a.fs_region]
    if getattr(a, "max_hourly_usd", None) is not None:
        cmd += ["--max-hourly-usd", str(a.max_hourly_usd)]
    json.dump(dict(spec=a.spec, run=getattr(a, "run", None), setup=getattr(a, "setup", None), file=getattr(a, "file", None),
                   fetch=a.fetch, upload=getattr(a, "upload", None), types=getattr(a, "types", None),
                   max_minutes=getattr(a, "max_minutes", None), max_hourly_usd=getattr(a, "max_hourly_usd", None),
                   **({"upload_binary": a.upload_binary} if getattr(a, "upload_binary", None) else {})),
              open(os.path.join(a.session, "launch_args.json"), "w"), indent=1)   # how to relaunch this session
    json.dump(a.fetch, open(os.path.join(a.session, "fetch_extra.json"), "w"))
    receipt = os.path.join(a.session, "receipt.json")
    watchdog = start_watchdog(a.session)
    def ensure_watchdog():
        if watchdog.poll() is not None:
            raise RuntimeError("independent watchdog exited before launch POST")
    try:
        return _start_guarded(a, job, runs, cmd, receipt, watchdog, ensure_watchdog)
    except BaseException:
        # Unknown POST outcomes keep the cleanup process and their durable
        # receipt. No-instance free waits leave no idle helper behind.
        row = _receipt(a.session)
        if not any(row.get(k) for k in ("instance_id", "launch_reserved", "launch_pending", "launch_unknown")):
            if watchdog.poll() is None:
                watchdog.terminate()
        raise


def _start_guarded(a, job, runs, cmd, receipt, watchdog, ensure_watchdog):
    wait_end = time.time() + a.wait_capacity * 60
    direct = a.wait_capacity > 0 and getattr(a, "launch_mode", "direct") == "direct"
    while not direct:   # the old path (--launch-mode child, or no wait): a new process re-reads capacity and launches
        left = (wait_end - time.time()) / 60
        if a.wait_capacity > 0 and not wait_capacity(a.types, max(left, 0), a.poll_seconds):
            print(f"no capacity for {a.types} within {a.wait_capacity} min; nothing launched")
            raise SystemExit(3)
        ensure_watchdog()
        with launch_slot(a.session, getattr(a, "max_instances", MAX_INSTANCES)) as allowed:
            if not allowed:
                if a.wait_capacity <= 0 or time.time() + a.poll_seconds >= wait_end:
                    raise SystemExit(3)
                time.sleep(a.poll_seconds)
                continue
            # The child has not POSTed yet. Preserve its slot across the process
            # handoff until Launcher replaces this marker with its pending name.
            temporary = receipt + ".reserved.tmp"
            with open(temporary, "w") as stream:
                json.dump(dict(launch_reserved=True), stream)
            os.replace(temporary, receipt)
            lp = detached(cmd, os.path.join(a.session, "launch.log"), handle=True)
        failed = False
        for _ in range(90):   # start the helpers only once an instance exists; a refused launch leaves no orphans
            if os.path.exists(receipt) and json.load(open(receipt)).get("instance_id"):
                break
            if lp.poll() is not None:
                failed = True
                break
            time.sleep(2)
        else:
            print("no instance after 180 s; helpers started anyway so the watchdog covers a late launch")
        if not failed:
            break
        tail = open(os.path.join(a.session, "launch.log")).read()[-500:]
        r = json.load(open(receipt)) if os.path.exists(receipt) else {}
        if r.get("launch_pending") or r.get("launch_unknown"):
            from interplab.infra.lambda_session import LaunchUnknown
            raise LaunchUnknown("launch outcome unresolved; named receipt and cleanup watchdog preserved")
        if r.get("launch_reserved") and not r.get("instance_id"):
            # This child is confirmed exited above and never reached its
            # durable pre-POST record, so its provisional slot can be released.
            os.remove(receipt)
            r = {}
        if a.wait_capacity > 0 and time.time() < wait_end and not r.get("instance_id"):
            if r:   # every region refused, so no instance exists; clear the receipt and keep waiting
                os.remove(receipt)
            print(time.strftime("%H:%M:%S"), "capacity went before the launch landed; waiting again", flush=True)
            continue
        print("launch failed:", tail)
        raise SystemExit(2)
    if direct:
        lp = launch_direct(a, job, runs, cmd, before_post=ensure_watchdog)
    pids = dict(launch=lp.pid)
    pids["watchdog"] = watchdog.pid
    pids["fetch"] = detached([sys.executable, "-m", "interplab.core.launch", "fetch", "--session", a.session],
                             os.path.join(a.session, "fetch.log"))
    json.dump(pids, open(os.path.join(a.session, "pids.json"), "w"))
    print(json.dumps(pids), open(os.path.join(a.session, "launch.log")).read()[-1500:])


def nm_verified(out, got, ok=None):
    """Result files (``nm_`` names, the host protocol) safe to acknowledge: every nm_ result or checkpoint part that a
    fetched index (nm_index_<NNNN>.json: "results", "checkpoints") or checkpoint index (nm_ckpt_<k>_index.json:
    "parts") lists with a sha256 that the local copy matches, plus those indexes themselves. A job's own .py files
    and anything no index vouches for are never acknowledged, so the end-of-run retrieval still fetches them.
    `ok` (a set) caches names already verified across calls."""
    import hashlib
    ok = set() if ok is None else ok
    for n in sorted(got):
        if not (n.startswith("nm_") and n.endswith(".json")) or n in ok:
            continue
        try:
            doc = json.load(open(os.path.join(out, n)))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        is_index = doc.get("schema") == nm_orders.INDEX_SCHEMA or (n.startswith("nm_ckpt_") and n.endswith("_index.json"))
        entries = [e for k in ("results", "checkpoints", "parts") for e in (doc.get(k) or []) if isinstance(e, dict)]
        for e in entries:
            name = e.get("name")
            if name in ok or name not in got or not str(name).startswith("nm_") or str(name).endswith(".py"):
                continue
            try:
                h = hashlib.sha256()
                with open(os.path.join(out, name), "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                if h.hexdigest() == e.get("sha256"):
                    ok.add(name)
            except OSError:
                pass
        if is_index:
            ok.add(n)
    return sorted(ok)


def fetch(a):
    """Fetch each finished result file once (the host writes them atomically, so a file that matches a fetch pattern
    is complete), then tell the host which ones arrived intact (``nm_verified``) so it can delete them."""
    import fnmatch
    sys.path.insert(0, ROOT)
    from interplab.infra import lambda_session as ls
    out = os.path.join(a.session, "early")
    os.makedirs(out, exist_ok=True)
    got = {n for n in os.listdir(out) if not n.startswith(".")}   # a ".<name>.tmp" is a write that never finished
    from interplab.exp import hf_sync
    min_free = hf_sync.fetch_free_gb() * 1e9   # never fill the disk (a full disk once stopped a run)
    extra_p = os.path.join(a.session, "fetch_extra.json")
    pats = FETCH + (json.load(open(extra_p)) if os.path.exists(extra_p) else [])
    s = ls.Session(a.session)
    acked, nm_ok = [], set()   # acked: written on the first pass too, so a restarted fetcher re-sends it
    while True:
        s.r = json.load(open(s.path)) if os.path.exists(s.path) else {}
        if s.r.get("termination_verified") or s.r.get("launch_error"):
            print("closed; fetcher stops", flush=True)
            return
        try:
            inst = s.find() if s.r.get("instance_id") else None
            j = ls.jupyter(inst) if inst else None
            if j:
                for n in ls.jlist(j):
                    if ".tmp" in n or not any(fnmatch.fnmatch(n, p) for p in pats):
                        continue
                    if n in got:
                        continue
                    if ls.is_taken(out, n):
                        got.add(n)   # the pool already took this result (an empty early/ file): never fetch it again
                        continue
                    if shutil.disk_usage(out).free < min_free:
                        print(time.strftime("%H:%M:%S"), "disk low; fetching paused", flush=True)
                        break
                    data = ls.jget(j, n, binary=not n.endswith((".json", ".jsonl", ".log", ".txt")))
                    tmp = os.path.join(out, f".{n}.tmp")   # whole file or none: the pool takes early/ files as complete
                    with open(tmp, "wb") as fh:
                        fh.write(data)
                    os.replace(tmp, os.path.join(out, n))
                    print(time.strftime("%H:%M:%S"), "fetched", n, len(data), flush=True)
                    got.add(n)
                new_ack = nm_verified(out, got, nm_ok)
                if new_ack != acked:   # a file this side wrote, so it may be replaced (job-written files may not)
                    ls.jput(j, "fetched_received.txt", "\n".join(new_ack) + "\n")
                    acked = new_ack
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "fetch error", type(e).__name__, str(e)[:150], flush=True)
        time.sleep(a.every)


def status(a):
    r = json.load(open(os.path.join(a.session, "receipt.json")))
    now = time.time()
    print(dict(type=r.get("type"), region=r.get("region"), hourly=r.get("hourly_usd"), terminated=r.get("termination_verified"),
               minutes=round((r.get("terminated_observed_unix", now) - r["launch_requested_unix"]) / 60, 1),
               cost_so_far=round((r.get("terminated_observed_unix", now) - r["launch_requested_unix"]) / 3600 * r.get("hourly_usd", 0), 3),
               final_phase=r.get("final_phase")))
    for d in ("early", "out"):
        p = os.path.join(a.session, d)
        if os.path.isdir(p):
            print(d, sorted(os.listdir(p)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--spec", required=True)
    s.add_argument("--session", required=True)
    paid.add_flag(s)
    s.add_argument("--allow-launch", action="store_true",
                   help="required: says the user approved this spend and the ledger holds the reservation")
    s.add_argument("--types", nargs="+", required=True,
                   help="instance types to take, in order of preference; there is no default, so a launch never "
                        "takes a type (and a price) nobody named")
    s.add_argument("--regions", nargs="+", default=None)
    s.add_argument("--max-minutes", type=amount, default=120)
    s.add_argument("--wait-capacity", type=amount, default=0, help="minutes to wait for capacity before launching")
    s.add_argument("--poll-seconds", type=amount, default=POLL_SECONDS, help="seconds between capacity checks")
    s.add_argument("--no-board", action="store_true", help="turn the GPU board off for this launch (no board claim)")
    s.add_argument("--max-instances", type=int, default=MAX_INSTANCES,
                   help="maximum live or pending local launches; 1 to the user's limit on GPU instances (settings.json)")
    s.add_argument("--max-hourly-usd", type=amount, default=None,
                   help="reject actual capacity quotes above this ceiling before the launch POST")
    s.add_argument("--launch-mode", choices=["direct", "child"], default="direct",
                   help="direct: POST the launch from this process the moment capacity shows; child: the old path")
    s.add_argument("--file-system", default=None, help="Lambda filesystem to attach at launch (cache for weights and venv)")
    s.add_argument("--fs-region", default=None, help="that filesystem's region; required with --file-system")
    s.add_argument("--upload", action="append", default=[])
    s.add_argument("--upload-binary", action="append", default=[],
                   help="binary file sent as parts plus a manifest once Jupyter is up (interplab/host/nm_orders.py)")
    s.add_argument("--setup", default=None, help="shell line run on the host before the job (default: install nothing)")
    s.add_argument("--file", action="append", default=[], help="extra file copied into the job dir")
    s.add_argument("--run", action="append", default=[], help="override the job's commands (in order)")
    s.add_argument("--fetch", action="append", default=[], help="extra fetch patterns")
    f = sub.add_parser("fetch")
    f.add_argument("--session", required=True)
    f.add_argument("--every", type=amount, default=60)
    t = sub.add_parser("status")
    t.add_argument("--session", required=True)
    a = ap.parse_args()
    if a.cmd == "start":
        paid.require(a.experimental)     # first: before the session folder, a ledger read or any network call
    if getattr(a, "no_board", False):
        os.environ["INTERPLAB_GPU_BOARD"] = "off"
    os.makedirs(getattr(a, "session"), exist_ok=True)
    {"start": start, "fetch": fetch, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
