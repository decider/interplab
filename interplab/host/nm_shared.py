"""The shared GPU host: one rented GPU that runs several studies one after another (interplab/infra/shared_host.py).

Self-contained like nm_job.py: it runs flat in the job dir on the rented host, imports its siblings by bare name and
never imports `interplab`. It holds no credentials and reads no key variable (no credentials on GPU hosts).

  python nm_shared.py serve    the supervisor: accepts studies, keeps one worker running and restarts it after a crash,
                               prefetches each queued study's model, stops the host when idle or near its deadline,
                               and writes shared_progress.json (items done, current study, ETA) at least once a minute
  python nm_shared.py worker   holds the model; runs each accepted study's slot in queue order with nm_job's order loop

Launch: --run "python nm_shared.py serve" --run "python runner.py finish". The job dir holds every host file, host_config.json
(the host's own config: setup pins and the first model), job.json, shared.json (settings below) and progress.py.

Files in the job dir. From the sandbox: queue_<NNNN>.json (a study asks for a slot: its config text, run id and
minutes), stop_<NNNN>.txt (stop the host: no new slot starts) and deadline_<NNNN>.json (an extension, as nm_job reads
it). From the host: accepted_<NNNN>.json, slotstart_<NNNN>.json, slotdone_<NNNN>.json (start, end, seconds, reason,
model swap and load times: the study's receipt), shared_progress.json, shared_events.jsonl and status.json. Each study's
orders, indexes and results live in slots/<slot>/, laid out as an nm_job job dir; the sandbox reads and writes them
through the same Jupyter API (a study's transport is scoped to its slot).

Slots. A slot runs nm_job.serve_orders on its own directory with the study's own config, so its orders, config-hash
check, idle stop and stop file work as on a host of its own. Its deadline is the earlier of slot start + its minutes
(the study's --max-minutes, cut to its --max-gpu-usd share by the sandbox) and the host's deadline. A study that
detaches (a stop file in its slot) before its slot starts is skipped at once and costs nothing.

Models. The worker keeps one model loaded. The next slot keeps it when its pin, tokenizer, dtype and attention
implementation are the same and the last slot left no hook on it; otherwise the old model is freed (GPU memory emptied)
and the next study loads its own, inside its slot's time. Handler modules are imported fresh for every slot, so no
module-level state (a LoRA bank, a cached matrix) passes from one study to the next. The tokenizer is reloaded too.

Failures. A failed order fails only itself (nm_job). A worker crash (out of memory, a killed process) is counted
against its order (nm_job.record_crash) and its slot; the supervisor restarts the worker, which resumes the slot. A slot
past max_slot_crashes, or still running kill_grace_s after its deadline, is ended and the next slot runs. An error
outside any order (a bad config) ends only that slot.

Stops. No slot running or queued for idle_minutes; the host deadline less deadline_margin_minutes; or a stop file.
Queued slots that never started are recorded as host_stopped; the running slot ends by its own stop, idle or deadline.
"""
import faulthandler
import fcntl
import gc
import importlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import uuid

if __package__:   # imported as interplab.host.nm_shared in the sandbox (tests); flat on the host
    from . import nm_config, nm_job, nm_orders
    from ..common import progress
else:
    import nm_config
    import nm_job
    import nm_orders
    import progress

BASE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 1
SLOTS = "slots"
QUEUE_RE = re.compile(r"^queue_(\d{4})\.json$")
SLOT_RE = re.compile(r"^s\d{4}_[a-z0-9_-]{1,40}$")
KEEP_MODULES = {"nm_shared", "nm_job", "nm_config", "nm_orders", "progress", "runner", "job_util"}
DEFAULTS = dict(idle_minutes=15.0, slot_idle_minutes=15.0, deadline_margin_minutes=5.0, poll_seconds=2.0, max_slot_crashes=3,
                max_worker_starts=30, kill_grace_s=120.0, prefetch=True, progress_every_s=30.0, loader_module=None)
HOOK_ATTRS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


# ------------------------------------------------------------------------------------------------------ names
def queue_name(n):
    return f"queue_{n:04d}.json"


def accepted_name(n):
    return f"accepted_{n:04d}.json"


def start_name(n):
    return f"slotstart_{n:04d}.json"


def done_name(n):
    return f"slotdone_{n:04d}.json"


def prefetch_name(n):
    return f".prefetch_{n:04d}.json"


def info_name(n):
    """The slot's swap and first load, kept across worker restarts."""
    return f".slotinfo_{n:04d}.json"


def slot_dir(slot, base=None):
    return os.path.join(base or BASE, SLOTS, slot)


# ------------------------------------------------------------------------------------------------------ small io
def read(name, default=None, base=None):
    return nm_job.read_json(name, default, base or BASE)


def write(name, obj, base=None):
    nm_job.write_json(name, obj, base or BASE)


def exists(name, base=None):
    return os.path.exists(os.path.join(base or BASE, name))


def event(kind, base=None, **fields):
    """One line of shared_events.jsonl (append-only; a full disk costs the line, not the host)."""
    try:
        with open(os.path.join(base or BASE, "shared_events.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(fields, kind=kind, t=round(time.time(), 3)), default=str) + "\n")
    except OSError:
        pass


class Lock:
    """The host-side lock between the supervisor and the worker (slot start, slot skip, slot end)."""

    def __init__(self, base=None):
        self.path = os.path.join(base or BASE, ".shared.lock")

    def __enter__(self):
        self.fh = open(self.path, "a")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()
        return False


def settings(base=None):
    out = dict(DEFAULTS)
    out.update(read("shared.json", {}, base) or {})
    return out


def host_deadline(base=None):
    """The host's hard deadline (nm_job.hard_deadline on the job dir: a deadline_<NNNN>.json, the boot script's
    INTERPLAB_DEADLINE_UNIX, job.json)."""
    b = base or BASE
    started = float(read(".shared_started.json", {}, b).get("t") or time.time())
    return nm_job.hard_deadline(read("job.json", {}, b), started, b)


def queue_numbers(base=None):
    return sorted(int(m.group(1)) for m in (QUEUE_RE.match(n) for n in nm_job.names(base or BASE)) if m)


def model_identity(cfg):
    """What must match for the next slot to keep the loaded model: pin, tokenizer, dtype, attention implementation."""
    pin = cfg.model_pin()
    return json.dumps(dict(repo=pin["repo"], revision=pin["revision"], tokenizer_repo=pin["tokenizer_repo"],
                           tokenizer_revision=pin["tokenizer_revision"], dtype=cfg["model.dtype"],
                           attn=cfg["model.attn_implementation"]), sort_keys=True)


def short_identity(key):
    """'Qwen/Qwen3-32B@9216db5 bfloat16 sdpa' for a model_identity() string (None stays None)."""
    if not key:
        return None
    d = json.loads(key)
    tok = "" if (d["tokenizer_repo"], d["tokenizer_revision"]) == (d["repo"], d["revision"]) else \
        f" tok {d['tokenizer_repo']}@{d['tokenizer_revision'][:7]}"
    return f"{d['repo']}@{d['revision'][:7]} {d['dtype']} {d['attn']}{tok}"


def hook_state(model):
    """{module id: hook keys} of every module, or None when the model cannot be walked (counts as changed)."""
    try:
        return {id(m): tuple(tuple(getattr(m, a, None) or ()) for a in HOOK_ATTRS) for m in model.modules()}
    except Exception:   # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------ slot state
def slot_status(n, base=None):
    """queued | refused | running | done, from the files the supervisor and worker write."""
    if exists(done_name(n), base):
        return "done"
    acc = read(accepted_name(n), None, base)
    if acc is None:
        return "requested"
    if not acc.get("ok"):
        return "refused"
    return "running" if exists(start_name(n), base) else "queued"


def pending_slots(base=None):
    """Accepted slots without a slotdone file, in queue order."""
    out = []
    for n in queue_numbers(base):
        acc = read(accepted_name(n), None, base)
        if acc and acc.get("ok") and not exists(done_name(n), base):
            out.append(n)
    return out


def finish_slot(n, reason, base=None, **fields):
    """Write slotdone_<n> once (under the lock): the slot's receipt. A slot never started costs 0 seconds."""
    b = base or BASE
    with Lock(b):
        if exists(done_name(n), b):
            return False
        st = read(start_name(n), None, b)
        acc = read(accepted_name(n), {}, b)
        now = time.time()
        started = float(st["started_unix"]) if st else None
        doc = dict(schema=SCHEMA, n=n, slot=acc.get("slot"), study=acc.get("study"), run_id=acc.get("run_id"),
                   reason=reason, started_unix=started, ended_unix=now if st else None,
                   seconds=round(now - started, 3) if st else 0.0)
        doc.update(fields)
        write(done_name(n), doc, b)
    event("slot_done", b, n=n, reason=reason, seconds=doc["seconds"])
    return True


# ------------------------------------------------------------------------------------------------------ model cache
def _default_loader():
    class Default:
        @staticmethod
        def load(ctx):
            nm_job.Ctx._load(ctx)
            return ctx._model, ctx._tok

        @staticmethod
        def tokenizer(cfg):
            import transformers as tr
            pin = cfg.model_pin()
            return tr.AutoTokenizer.from_pretrained(pin["tokenizer_repo"], revision=pin["tokenizer_revision"], token=False)

        @staticmethod
        def free():
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    return Default


def loader(cfg_settings):
    """The model loader: nm_job's own, or (INTERPLAB_TEST=1 only) a test module in the job dir with load/tokenizer/free."""
    name = cfg_settings.get("loader_module")
    if not name:
        return _default_loader()
    if os.environ.get("INTERPLAB_TEST") != "1":
        raise ValueError(f"loader_module {name!r} is for emulated tests only (INTERPLAB_TEST=1)")
    return importlib.import_module(name)


class ModelCache:
    """The one loaded model, kept between slots while its identity matches and no slot left a hook on it."""

    def __init__(self, ld, base=None):
        self.ld, self.base, self.key, self.model, self.serial, self.hooks0 = ld, base or BASE, None, None, None, None

    def put(self, key, model):
        self.key, self.model, self.serial, self.hooks0 = key, model, uuid.uuid4().hex[:12], hook_state(model)

    def changed(self):
        """True when the model's hooks differ from right after its load (a slot left one behind)."""
        if self.model is None:
            return False
        now = hook_state(self.model)
        return now is None or now != self.hooks0

    def release(self, why):
        """Free the model and empty GPU memory; returns the seconds it took (None if nothing was loaded)."""
        if self.model is None:
            return None
        t0 = time.time()
        old = self.key
        self.key = self.model = self.serial = self.hooks0 = None
        self.ld.free()
        s = round(time.time() - t0, 3)
        event("model_released", self.base, why=why, seconds=s, identity=old)
        return s


class SharedCtx(nm_job.Ctx):
    """nm_job's ctx for one slot: the slot directory for orders and results, the job dir for host code, the slot's
    deadline (never past the host's) and the shared model cache."""

    def __init__(self, cfg, job, started, out_dir, cache, slot_deadline, base=None, n=None, slot_idle_minutes=None):
        super().__init__(cfg, job, started, out_dir=out_dir, code_dir=base or BASE)
        self.cache, self.slot_deadline, self.base, self.n = cache, float(slot_deadline), base or BASE, n
        self.slot_idle_minutes = slot_idle_minutes
        self.model_reused, self.load_seconds, self.model_serial = None, None, None

    def idle_seconds(self):
        """The study's own idle stop, cut to the host's slot_idle_minutes: a study whose driver died (a full disk, a
        kill) holds the host at most that long before the next study starts."""
        own = super().idle_seconds()
        return own if self.slot_idle_minutes is None else min(own, float(self.slot_idle_minutes) * 60)

    @property
    def deadline_unix(self):
        nums = nm_orders.list_numbered(nm_job.names(self.out_dir), nm_orders.DEADLINE_RE)
        own = self.slot_deadline
        for n in reversed(nums):   # a study's own extension, never past the host's deadline
            d = nm_job.read_json(nm_orders.deadline_name(n), {}, self.out_dir)
            if isinstance(d.get("deadline_unix"), (int, float)):
                own = float(d["deadline_unix"])
                break
        return min(own, host_deadline(self.base)) - float(self.cfg["job.deadline_margin_minutes"]) * 60

    def _load(self):
        key = model_identity(self.cfg)
        c = self.cache
        t0 = time.time()
        if c.model is not None and c.key == key:
            nm_job.status_to(self.out_dir, "nm_loading", run_id=self.run_id, reuse=True)
            self._model, self._tok = c.model, c.ld.tokenizer(self.cfg)
            self.model_reused = True
        else:
            c.release("swap")
            self._model, self._tok = c.ld.load(self)
            c.put(key, self._model)
            self.model_reused = False
        self.model_serial = c.serial
        self.load_seconds = round(time.time() - t0, 3)
        event("model_ready", self.base, run_id=self.run_id, reused=self.model_reused, seconds=self.load_seconds)
        if self.n is not None:   # the slot's first load survives a worker restart (slotdone reports it)
            info = read(info_name(self.n), {}, self.base)
            info["loads"] = int(info.get("loads", 0)) + 1
            info.setdefault("first_load", dict(model_reused=self.model_reused, load_seconds=self.load_seconds,
                                               model_serial=self.model_serial))
            write(info_name(self.n), info, self.base)


def fresh_modules(base=None):
    """Drop every host module but the job's own from sys.modules, so the next slot imports its handlers fresh."""
    names = {f[:-3] for f in os.listdir(base or BASE) if f.endswith(".py")} - KEEP_MODULES
    for n in names:
        sys.modules.pop(n, None)
    importlib.invalidate_caches()


# ------------------------------------------------------------------------------------------------------ worker
def wait_prefetch(n, base, limit_s):
    t0 = time.time()
    while (read(prefetch_name(n), {}, base) or {}).get("state") == "running" and time.time() - t0 < limit_s:
        time.sleep(1.0)
    return round(time.time() - t0, 3)


def run_slot(n, cache, base=None):
    """Run slot n to its end and write its slotdone file. Errors outside any order end only this slot."""
    b = base or BASE
    acc = read(accepted_name(n), {}, b)
    req = read(queue_name(n), {}, b)
    with Lock(b):
        if exists(done_name(n), b):
            return
        st = read(start_name(n), None, b)
        resumed = st is not None
        if st is None:
            st = dict(schema=SCHEMA, n=n, slot=acc["slot"], study=acc.get("study"), started_unix=time.time(),
                      pid=os.getpid())
            write(start_name(n), st, b)
    event("slot_start", b, n=n, slot=acc["slot"], resumed=resumed)
    d = slot_dir(acc["slot"], b)
    extra = dict(model_reused=None, load_seconds=None, swap=None, prefetch_wait_s=None, resumed=resumed)
    try:
        cfg = nm_config.load(os.path.join(d, "host_config.json"), test=False)
        job = nm_job.read_json("job.json", {}, d)
        key = model_identity(cfg)
        info = read(info_name(n), {}, b)
        if "swap" not in info:   # the first segment of this slot (a resumed one keeps its own)
            info["swap"] = dict(needed=cache.key is not None and cache.key != key, unload_s=None,
                                previous=short_identity(cache.key), model=short_identity(key))
            if cache.key is not None and cache.key != key:
                info["swap"]["unload_s"] = cache.release("next study needs another model")
            write(info_name(n), info, b)
        swap = dict(info["swap"], hooks_left=False)
        if cache.key is not None and cache.key != key:   # resumed after a restart with another model loaded
            cache.release("next study needs another model")
        extra["swap"] = swap
        extra["prefetch_wait_s"] = wait_prefetch(n, b, float(cfg["job.prefetch_tries"]) * float(cfg["job.prefetch_timeout_s"]) + 60)
        fresh_modules(b)
        cache.ld.free()   # the last study's module state (a LoRA bank, a cached matrix) goes now, not at the next gc
        slot_deadline = float(st["started_unix"]) + float(req.get("max_minutes") or 60) * 60
        ctx = SharedCtx(cfg, job, float(st["started_unix"]), d, cache, slot_deadline, b, n,
                        settings(b).get("slot_idle_minutes"))
        write(".shared_current.json", dict(n=n, slot=acc["slot"], pid=os.getpid(),
                                           deadline_unix=min(slot_deadline, host_deadline(b))), b)
        reason = nm_job.serve_orders(ctx, nm_job.discover_handlers(cfg), nm_job.read_json(".nm_crashes.json", {}, d),
                                     restartable=False)   # one process serves every study: no restart for one
        first = read(info_name(n), {}, b).get("first_load") or {}
        extra.update(first, loads=read(info_name(n), {}, b).get("loads", 0))
        if cache.changed():   # a hook left on the model (e.g. an adapter still active): never hand it to the next study
            swap["hooks_left"] = True
            cache.release("hooks left by this slot")
    except SystemExit:
        raise   # a restart kind asked for a new worker (nm_job.run_order); the supervisor restarts and resumes
    except Exception:   # noqa: BLE001  one study's error must not end the host
        reason = "slot_error"
        extra["traceback"] = traceback.format_exc()[-3000:]
        if cache.model is not None and cache.changed():
            cache.release("slot error with hooks on the model")
    try:
        os.remove(os.path.join(b, ".shared_current.json"))
    except OSError:
        pass
    idx = nm_orders.list_numbered(nm_job.names(d) if os.path.isdir(d) else [], nm_orders.INDEX_RE)
    finish_slot(n, reason, b, orders_files=len(idx), **extra)


def worker(base=None):
    b = base or BASE
    progress.enable_stack_dumps(os.path.join(b, "shared_worker.stacks.txt"))
    s = settings(b)
    cache = ModelCache(loader(s), b)
    nm_job.status_to(b, "shared_serving", role="worker", pid=os.getpid())
    while True:
        todo = pending_slots(b)
        if todo:
            run_slot(todo[0], cache, b)
            continue
        if exists(".shared_stop", b):
            cache.release("host stopping")
            return 0
        time.sleep(float(s["poll_seconds"]))


# ------------------------------------------------------------------------------------------------------ supervisor
class Supervisor:
    def __init__(self, base=None, clock=time.time):
        self.b = base or BASE
        self.s = settings(self.b)
        self.clock = clock
        if not read(".shared_started.json", None, self.b):
            write(".shared_started.json", dict(t=time.time()), self.b)
        self.proc, self.starts, self.stopping, self.stop_reason = None, 0, False, None
        self.last_activity = self.clock()
        self.prefetch = None   # (n, Popen, try, started)
        self.prefetch_q = []
        self.progress = progress.Progress(os.path.join(self.b, "shared_progress.json"), total=0,
                                          every_s=float(self.s["progress_every_s"]), label="shared GPU host")

    # -- requests
    def accept(self):
        for n in queue_numbers(self.b):
            if exists(accepted_name(n), self.b):
                continue
            req = read(queue_name(n), None, self.b)
            if req is None:
                continue   # a torn read: try again next loop
            why = self._check(n, req)
            if why is None:
                try:
                    self._make_slot(req)
                except Exception as e:   # noqa: BLE001
                    why = f"slot not created: {type(e).__name__}: {e}"[:300]
            write(accepted_name(n), dict(n=n, slot=req.get("slot"), study=req.get("study"), run_id=req.get("run_id"),
                                         ok=why is None, why=why, accepted_unix=time.time()), self.b)
            event("accepted" if why is None else "refused", self.b, n=n, slot=req.get("slot"), why=why)
            if why is not None:
                finish_slot(n, "refused", self.b, why=why)
            else:
                self.last_activity = self.clock()
                if self.s["prefetch"]:
                    self.prefetch_q.append(n)

    def _check(self, n, req):
        if self.stopping:
            return f"host stopping ({self.stop_reason})"
        if req.get("schema") != SCHEMA or req.get("n") != n:
            return "bad request (schema or number)"
        if not SLOT_RE.match(str(req.get("slot") or "")):
            return f"bad slot name {req.get('slot')!r}"
        if not isinstance(req.get("config"), str) or not isinstance(req.get("job"), dict):
            return "request lacks config text or job"
        if os.path.exists(slot_dir(req["slot"], self.b)):
            return f"slot {req['slot']} already exists"
        return None

    def _make_slot(self, req):
        d = slot_dir(req["slot"], self.b)
        parent = os.path.dirname(d)
        os.makedirs(parent, exist_ok=True)
        tmp = d + ".tmp"
        os.makedirs(tmp, exist_ok=True)
        nm_orders.atomic_write(os.path.join(tmp, "host_config.json"), req["config"])
        nm_orders.atomic_write(os.path.join(tmp, "job.json"), json.dumps(req["job"], sort_keys=True))
        cfg = nm_config.load(os.path.join(tmp, "host_config.json"), test=False)
        if cfg.hash != req.get("config_hash"):
            raise ValueError(f"config hash {cfg.hash} differs from the request's {req.get('config_hash')}")
        st = os.stat(self.b)   # the Jupyter server writes as the job dir's owner, so the slot dir must be its too
        for p in (parent, tmp):
            try:
                os.chmod(p, 0o777)
                os.chown(p, st.st_uid, st.st_gid)
            except OSError:
                pass
        os.replace(tmp, d)

    def skip_detached(self):
        """A queued slot whose study already sent its stop file, with no orders waiting, ends now at no cost."""
        for n in pending_slots(self.b):
            if exists(start_name(n), self.b):
                continue
            acc = read(accepted_name(n), {}, self.b)
            names = nm_job.names(slot_dir(acc["slot"], self.b))
            stop = nm_orders.list_numbered(names, nm_orders.STOP_RE)
            orders = [k for k in nm_orders.list_numbered(names, nm_orders.ORDERS_RE)
                      if nm_orders.index_name(k) not in names]
            if stop and not orders:
                finish_slot(n, "detached_before_start", self.b)

    # -- prefetch (the next studies' models download while the current one runs)
    def run_prefetch(self):
        if self.prefetch is not None:
            n, proc, k, t0, tries, per = self.prefetch
            rc = proc.poll()
            if rc is None and time.time() - t0 < per:
                return
            if rc is None:
                proc.kill()
                proc.wait()
            if rc == 0:
                write(prefetch_name(n), dict(state="done", tries=k, t=time.time()), self.b)
                self.prefetch = None
            elif k < tries:
                self._start_prefetch(n, k + 1)
            else:
                write(prefetch_name(n), dict(state="failed", tries=k, t=time.time()), self.b)   # the load still runs
                self.prefetch = None
            return
        while self.prefetch_q:
            n = self.prefetch_q.pop(0)
            if exists(done_name(n), self.b):
                continue
            self._start_prefetch(n, 1)
            return

    def _start_prefetch(self, n, k):
        acc = read(accepted_name(n), {}, self.b)
        try:
            cfg = nm_config.load(os.path.join(slot_dir(acc["slot"], self.b), "host_config.json"), test=False)
        except Exception:   # noqa: BLE001
            return
        pin = cfg.model_pin()
        py = ("from huggingface_hub import snapshot_download as s; "
              f"s({pin['repo']!r}, revision={pin['revision']!r}, token=False, allow_patterns=['*.json', '*.safetensors', '*.txt'])")
        log = open(os.path.join(self.b, "shared_prefetch.log"), "a")
        proc = subprocess.Popen([sys.executable, "-c", py], cwd=self.b, stdout=log, stderr=subprocess.STDOUT)
        self.prefetch = (n, proc, k, time.time(), int(cfg["job.prefetch_tries"]), float(cfg["job.prefetch_timeout_s"]))
        write(prefetch_name(n), dict(state="running", tries=k, t=time.time()), self.b)

    # -- the worker
    def worker_alive(self):
        return self.proc is not None and self.proc.poll() is None

    def ensure_worker(self):
        """Keep one worker running while any slot is pending; count a worker that died with an error as a crash."""
        if self.worker_alive():
            return
        if self.proc is not None:   # it exited
            rc = self.proc.returncode
            self.proc = None
            if rc != 0:
                self.crashed(rc)
        if not pending_slots(self.b):
            return
        if self.starts >= int(self.s["max_worker_starts"]):
            self.stop("worker failed too often")
            for n in pending_slots(self.b):
                finish_slot(n, "host_failed", self.b)
            return
        self.starts += 1
        log = open(os.path.join(self.b, "shared_worker.log"), "a")
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(os.path.join(self.b, "nm_shared.py")), "worker"],
                                     cwd=self.b, stdout=log, stderr=subprocess.STDOUT)
        event("worker_start", self.b, pid=self.proc.pid, starts=self.starts)

    def crashed(self, rc):
        cur = read(".shared_current.json", None, self.b)
        event("worker_crash", self.b, rc=rc, slot=(cur or {}).get("slot"))
        if not cur:
            return
        n = int(cur["n"])
        d = slot_dir(cur["slot"], self.b)
        try:
            cfg = nm_config.load(os.path.join(d, "host_config.json"), test=False)
            nm_job.record_crash(rc, d, int(cfg["job.max_restarts"]))
        except Exception:   # noqa: BLE001
            pass
        crashes = read(".shared_crashes.json", {}, self.b)
        crashes[str(n)] = crashes.get(str(n), 0) + 1
        write(".shared_crashes.json", crashes, self.b)
        try:
            os.remove(os.path.join(self.b, ".shared_current.json"))
        except OSError:
            pass
        if crashes[str(n)] > int(self.s["max_slot_crashes"]):
            finish_slot(n, "worker_failed", self.b, crashes=crashes[str(n)])

    def kill_overrun(self):
        """The running slot is still busy kill_grace_s after its deadline (a hung handler): end it, keep the host."""
        cur = read(".shared_current.json", None, self.b)
        if not cur or not self.worker_alive():
            return
        if time.time() > float(cur["deadline_unix"]) + float(self.s["kill_grace_s"]):
            event("slot_killed", self.b, slot=cur["slot"])
            self.proc.kill()
            self.proc.wait()
            finish_slot(int(cur["n"]), "killed_past_deadline", self.b)
            self.proc = None
            try:
                os.remove(os.path.join(self.b, ".shared_current.json"))
            except OSError:
                pass

    # -- stops
    def stop(self, why):
        if not self.stopping:
            self.stopping, self.stop_reason = True, why
            event("host_stopping", self.b, why=why)

    def check_stops(self):
        now = self.clock()
        if nm_orders.list_numbered(nm_job.names(self.b), nm_orders.STOP_RE):
            self.stop("stop file")
        if time.time() >= host_deadline(self.b) - float(self.s["deadline_margin_minutes"]) * 60:
            self.stop("deadline")
        busy = bool(pending_slots(self.b))
        if busy:
            self.last_activity = now
        elif now - self.last_activity >= float(self.s["idle_minutes"]) * 60:
            self.stop("idle")
        if self.stopping:
            for n in pending_slots(self.b):
                if not exists(start_name(n), self.b):
                    finish_slot(n, "host_stopped", self.b, why=self.stop_reason)

    # -- progress
    def report(self):
        nums = queue_numbers(self.b)
        states = {n: slot_status(n, self.b) for n in nums}
        run = [n for n, s in states.items() if s == "running"]
        queued = [n for n, s in states.items() if s in ("queued", "requested")]
        done = sum(1 for s in states.values() if s in ("done", "refused"))
        left = round((host_deadline(self.b) - time.time()) / 60, 1)
        cur = None
        if run:
            acc = read(accepted_name(run[0]), {}, self.b)
            st = read(start_name(run[0]), {}, self.b)
            req = read(queue_name(run[0]), {}, self.b)
            sd = slot_dir(acc.get("slot", ""), self.b)
            names = nm_job.names(sd) if os.path.isdir(sd) else []
            n_orders = len(nm_orders.list_numbered(names, nm_orders.ORDERS_RE))
            n_index = len(nm_orders.list_numbered(names, nm_orders.INDEX_RE))
            ends = float(st.get("started_unix", time.time())) + float(req.get("max_minutes") or 0) * 60
            cur = dict(study=acc.get("study"), slot=acc.get("slot"), orders_files=n_orders, indexed=n_index,
                       stage=(nm_job.read_json("status.json", {}, sd) or {}).get("stage"),
                       minutes_in=round((time.time() - float(st.get("started_unix", time.time()))) / 60, 1),
                       ends_by_min=round(min(ends - time.time(), left * 60) / 60, 1))
        note = (f"study {cur['study']} ({cur['indexed']}/{cur['orders_files']} orders files, stage {cur['stage']}, "
                f"ends within {cur['ends_by_min']} min)" if cur else "no study running")
        note += f"; {len(queued)} queued; host deadline in {left} min"
        if self.stopping:
            note += f"; stopping ({self.stop_reason})"
        self.progress.total = len(nums)
        self.progress.set(done, note=note)
        nm_job.status_to(self.b, "shared_serving", current=cur, queued=len(queued), done=done, slots=len(nums),
                         stopping=self.stop_reason, host_minutes_left=left, worker_pid=self.proc.pid if self.proc else None)

    # -- the loop
    def tick(self):
        self.accept()
        self.skip_detached()
        self.check_stops()
        self.kill_overrun()
        self.ensure_worker()
        self.run_prefetch()
        self.report()

    def finished(self):
        return self.stopping and not pending_slots(self.b) and not self.worker_alive()

    def serve(self):
        event("host_start", self.b, pid=os.getpid())
        try:
            while True:
                self.tick()
                if self.stopping and not pending_slots(self.b) and not exists(".shared_stop", self.b):
                    write(".shared_stop", dict(why=self.stop_reason, t=time.time()), self.b)
                if self.finished():
                    break
                time.sleep(float(self.s["poll_seconds"]))
            if self.prefetch is not None and self.prefetch[1].poll() is None:
                self.prefetch[1].kill()
            self.report()
            self.progress.close()
            nm_job.status_to(self.b, "shared_stopped", reason=self.stop_reason)
            event("host_stopped", self.b, why=self.stop_reason)
            return 0
        except BaseException as e:
            self.progress.close(error=e)
            nm_job.status_to(self.b, "shared_error", traceback=traceback.format_exc()[-3000:])
            raise


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "serve"
    faulthandler.enable()
    if cmd == "serve":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit("SIGTERM")))
        return Supervisor().serve()
    if cmd == "worker":
        return worker()
    raise SystemExit(f"unknown command {cmd!r}; use serve or worker")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
