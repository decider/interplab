"""The GPU job: wait for work orders, run each through its handler, write results.

Self-contained like studygate/core/runner.py: it runs flat in the job dir on the rented host, imports its siblings by
bare name and never imports `studygate`. It holds no credentials and reads no key variable (no credentials on GPU hosts).

  python nm_job.py serve     the supervisor: runs `worker`, restarts it after a crash (bounded), then exits 0
  python nm_job.py worker    loads the model on first use and runs every complete orders file in number order
  python nm_job.py handlers  prints the order kinds the job dir's handler modules provide (no model load)

Launch: --run "python nm_job.py serve" --run "python runner.py finish" --fetch 'nm_*.<ext>' per result extension (nm_orders.launch_fetch).
Files read
from the job dir: host_config.json (the effective config, nm_config), job.json ({"run_id", optional "max_minutes",
"deadline_unix"}), orders_<NNNN>.jsonl, stop_<NNNN>.txt, deadline_<NNNN>.json and up_* uploads (nm_orders).

Handlers. Each module named in the config's `job.handler_modules` that exists in the job dir may define
HANDLERS = {"<kind>": handler}; `handler(order, ctx)` reads order["args"] and writes only through ctx.write.
`ctx` holds model, tok, hooks (loaded on first use), cfg, model_key, run_id, deadline_unix (hard deadline minus
`job.deadline_margin_minutes`), restarts, and status(**fields); see Ctx.

Stops: a stop_<NNNN>.txt, the deadline margin, or `job.idle_minutes` without a new orders file. Orders not started
by then are indexed as "not_run". Restarts: if the worker dies during an order (crash, out-of-memory kill), the
supervisor restarts it and the order runs again with ctx.restarts + 1, at most `job.max_restarts` times; an
order whose kind is in `job.restart_kinds` (the catalog passes) is also rerun after a Python error, so it resumes
from its newest checkpoint on disk. Per-order progress is kept in
.nm_progress_<NNNN>.jsonl, so a restarted worker never runs a finished order twice.
"""
import importlib
import json
import os
import subprocess
import sys
import time
import traceback

try:   # imported as studygate.host.nm_job in the sandbox (CI imports every module); flat on the host
    from . import nm_config, nm_orders
except ImportError:
    import nm_config
    import nm_orders

OUT = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------------ small io
def status_to(directory, phase, **extra):
    """status.json, written atomically, as studygate/core/runner.py does (the controller polls it)."""
    extra.update(phase=phase, t=time.time())
    nm_orders.atomic_write(os.path.join(directory, "status.json"), json.dumps(extra, default=str))


def status(phase, **extra):
    status_to(OUT, phase, **extra)


def read_json(name, default=None, directory=None):
    p = os.path.join(directory or OUT, name)
    if not os.path.exists(p):
        return default
    try:
        with open(p) as fh:
            return json.load(fh)
    except ValueError:
        return default


def write_json(name, obj, directory=None):
    nm_orders.atomic_write(os.path.join(directory or OUT, name), json.dumps(obj, sort_keys=True, default=str))


def names(directory=None):
    return sorted(os.listdir(directory or OUT))


def load_cfg():
    return nm_config.load(os.path.join(OUT, "host_config.json"), test=False)


def hard_deadline(job, started, directory=None):
    """The session's hard deadline: the newest deadline_<NNNN>.json signal, else STUDYGATE_DEADLINE_UNIX (set by the
    launcher's boot script), else job.json's deadline_unix, else the start plus job.json's max_minutes."""
    nums = nm_orders.list_numbered(names(directory), nm_orders.DEADLINE_RE)
    for n in reversed(nums):
        d = read_json(nm_orders.deadline_name(n), {}, directory)
        if isinstance(d.get("deadline_unix"), (int, float)):
            return float(d["deadline_unix"])
    if os.environ.get("STUDYGATE_DEADLINE_UNIX"):
        return float(os.environ["STUDYGATE_DEADLINE_UNIX"])
    if job.get("deadline_unix"):
        return float(job["deadline_unix"])
    return started + float(job.get("max_minutes", 60)) * 60


# ------------------------------------------------------------------------------------------------------ ctx

def _plain(o):
    """json ``default``: a numpy or torch scalar (``np.bool_`` prints as "bool" under numpy 2) becomes its Python
    value. A first GPU order once died on one. Anything else still raises, as before."""
    if callable(getattr(o, "item", None)) and tuple(getattr(o, "shape", (1,))) == ():
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

class Ctx:
    """What a handler gets besides its order."""

    def __init__(self, cfg, job, started, out_dir=None, code_dir=None):
        self.cfg = cfg
        self.job = job
        self.pin = cfg.model_pin()
        self.model_key = self.pin["key"]
        self.run_id = job["run_id"]
        self.started = started
        self.out_dir = out_dir or OUT
        self.code_dir = code_dir or self.out_dir   # where the host files are (nm_model.py); the shared host's slots differ
        self.order = None
        self.restarts = 0
        self._model = self._tok = self._hooks = None
        self._results, self._ckpts = [], []

    # deadline: re-read each time, so a deadline_<NNNN>.json extension takes effect at once
    @property
    def deadline_unix(self):
        return hard_deadline(self.job, self.started, self.out_dir) - float(self.cfg["job.deadline_margin_minutes"]) * 60

    def time_left(self):
        return self.deadline_unix - time.time()

    def idle_seconds(self):
        """How long the order loop waits for a new orders file before it stops (job.idle_minutes)."""
        return float(self.cfg["job.idle_minutes"]) * 60

    def status(self, **fields):
        """Progress into status.json. The phase stays nm_serving: a handler's own `phase` becomes `stage`."""
        o = self.order or {}
        f = dict(order_id=o.get("order_id"), kind=o.get("kind"), run_id=self.run_id)
        f.update({("stage" if k == "phase" else k): v for k, v in fields.items()})
        status_to(self.out_dir, "nm_serving", **f)

    # model, tokenizer and hooks, loaded on first use
    @property
    def model(self):
        if self._model is None:
            self._load()
        return self._model

    @property
    def tok(self):
        if self._tok is None:
            self._load()
        return self._tok

    @property
    def hooks(self):
        if self._hooks is None:
            import nm_hooks   # shipped in the job dir with --file
            self._hooks = nm_hooks.NeuronHooks(self.model, self.model_key)
        return self._hooks

    def _load(self):
        status_to(self.out_dir, "nm_loading", run_id=self.run_id)
        t0 = time.time()
        if os.path.exists(os.path.join(self.code_dir, "nm_model.py")):   # the pinned loader
            import nm_model
            import torch
            p = self.pin
            nm_model.check_pins(self.cfg["pins.torch"], self.cfg["pins.transformers"])
            ld = nm_model.load(p["repo"], p["revision"], dtype=self.cfg["model.dtype"],
                               attn=self.cfg["model.attn_implementation"],
                               device="cuda" if torch.cuda.is_available() else "cpu",
                               tokenizer_revision=p["tokenizer_revision"], tokenizer_repo=p["tokenizer_repo"])
            if ld.model_key != self.model_key:
                raise ValueError(f"loaded {ld.model_key}, config says {self.model_key}")
            self._model, self._tok = ld.model, ld.tok
        else:
            self._model, self._tok = load_model(self.cfg)
        shape = self.pin["shape"]   # sizes come from model.config; the config's table must agree
        c = self._model.config
        if shape and (c.num_hidden_layers, c.intermediate_size) != (shape["layers"], shape["neurons"]):
            raise ValueError(f"{self.model_key} has {c.num_hidden_layers} x {c.intermediate_size} neurons, "
                             f"model.shapes says {shape}")
        self.load_seconds = time.time() - t0

    # results
    def write(self, name, data):
        """Write one result of the current order atomically; returns its file name.

        name is "<part>.<ext>" (-> nm_<kind>_<order_id>_<part>.<ext>), ".<ext>" (-> nm_<kind>_<order_id>.<ext>) or
        a full result name for this order. data: bytes, str, a JSON-able dict or list, or a callable that writes to
        a binary file object (e.g. lambda f: numpy.savez(f, ...)). A file above 64 MB is refused: split it into parts.
        """
        kind, oid = self.order["kind"], self.order["order_id"]
        if name.startswith("nm_"):
            got = nm_orders.parse_result_name(name)
            if not got or got["kind"] != kind or got["order_id"] != oid:
                raise ValueError(f"{name!r} is not a result name of order {oid} ({kind})")
            fname = name
        else:
            part, dot, ext = name.rpartition(".")
            if not dot:
                raise ValueError(f"result name {name!r} needs an extension, e.g. 'graph.json' or '.json'")
            fname = nm_orders.result_name(kind, oid, part or None, ext)
        rec = self._write_file(fname, data)
        self._results = [r for r in self._results if r["name"] != fname] + [rec]
        return fname

    def write_checkpoint(self, k, part, data):
        """A catalog checkpoint part (nm_ckpt_<k>_<part>.npz) or, with part 'index', its index (.json), written
        last. Checkpoints survive a failed order, so a restart can resume from them."""
        fname = nm_orders.ckpt_name(k, part, "json" if part == "index" else "npz")
        rec = self._write_file(fname, data)
        self._ckpts = [r for r in self._ckpts if r["name"] != fname] + [rec]
        return fname

    def checkpoints(self):
        """{k: [file names]} of complete checkpoints on disk (their index file exists), newest last."""
        by_k = {}
        for n in names(self.out_dir):
            m = nm_orders.CKPT_RE.match(n)
            if m:
                by_k.setdefault(int(m["k"]), []).append(n)
        return {k: sorted(v) for k, v in sorted(by_k.items()) if nm_orders.ckpt_name(k, "index", "json") in v}

    def prune_checkpoints(self, keep=None):
        """Delete all but the `keep` newest complete checkpoints (default `checkpoint.keep_on_host`)."""
        keep = int(self.cfg["job.checkpoint_keep"] if keep is None else keep)
        done = self.checkpoints()
        for k in list(done)[:-keep] if keep > 0 else list(done):
            for n in done[k]:
                os.remove(os.path.join(self.out_dir, n))

    def uploaded(self, name):
        """The verified bytes of a binary upload (up_<name>.json and parts), or None until it is complete."""
        return nm_orders.read_upload(self.out_dir, name)

    def begin(self, order, restarts=0):
        """Make `order` the current one (results reset); used by the worker and by stand-in callers."""
        self.order, self.restarts, self._results, self._ckpts = order, int(restarts), [], []

    def results(self):
        return list(self._results), list(self._ckpts)

    def _write_file(self, fname, data):
        path = os.path.join(self.out_dir, fname)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as fh:
            if callable(data):
                data(fh)
            elif isinstance(data, (bytes, bytearray)):
                fh.write(data)
            elif isinstance(data, str):
                fh.write(data.encode())
            else:
                fh.write(json.dumps(data, allow_nan=False, separators=(",", ":"), default=_plain).encode())
        size = os.path.getsize(tmp)
        limit = min(int(self.cfg["orders.result_max_bytes"]), nm_orders.MAX_RESULT_BYTES)   # never above the runner's 64 MB chunk size
        if size > limit:
            os.remove(tmp)
            raise ValueError(f"{fname} would be {size} bytes, above {limit}; write it in parts")
        os.replace(tmp, path)
        return dict(name=fname, sha256=nm_orders.sha256_file(path), bytes=size)


def load_model(cfg):
    """Fallback loader until nm_model.py ships: pinned revision, eval mode, frozen parameters."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pin = cfg.model_pin()
    repo, rev = pin["repo"], pin["revision"]
    if not nm_config.is_pinned(rev):
        raise ValueError("the model revision must be a 40-hex commit")
    dtype = getattr(torch, cfg["model.dtype"])
    kw = dict(revision=rev, attn_implementation=cfg["model.attn_implementation"])
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, **kw)
    except TypeError:   # transformers < 5 names it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if torch.cuda.is_available():
        model.to("cuda")
    tok = AutoTokenizer.from_pretrained(pin["tokenizer_repo"], revision=pin["tokenizer_revision"])
    return model, tok


def discover_handlers(cfg):
    """{kind: handler} from the configured handler modules present in the job dir. A kind defined twice is an error."""
    found = {}
    for mod in cfg["job.handler_modules"]:
        if not os.path.exists(os.path.join(OUT, f"{mod}.py")):
            continue
        m = importlib.import_module(mod)
        for kind, h in getattr(m, "HANDLERS", {}).items():
            if kind in found:
                raise ValueError(f"order kind {kind!r} defined by two handler modules")
            if not nm_orders.KIND_RE.match(kind):
                raise ValueError(f"bad order kind {kind!r} in {mod}")
            found[kind] = h
    return found


def reload_handlers(handlers, cfg, directory=None):
    """Hold on fail: re-import the handler modules (and every other module imported from the job dir, except this one
    and ``nm_orders``) from the files now in the job dir, and swap the result into ``handlers`` in place. The cut file
    is removed too (a pool resumes after a cancel). Returns the answer document; on an import error the old handlers
    stay and ``ok`` is false."""
    d = os.path.abspath(directory or OUT)
    keep = {"__main__", "nm_job", "nm_orders", __name__}
    old = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if name not in keep and f and os.path.dirname(os.path.abspath(f)) == d:
            old[name] = sys.modules.pop(name)
    importlib.invalidate_caches()
    try:
        new = discover_handlers(cfg)
    except Exception:   # noqa: BLE001  keep serving the old code; the sandbox reads the error
        sys.modules.update(old)
        return dict(ok=False, error=traceback.format_exc()[-2000:], handlers=sorted(handlers))
    handlers.clear()
    handlers.update(new)
    try:
        os.remove(os.path.join(d, nm_orders.CUT_NAME))
    except OSError:
        pass
    return dict(ok=True, error=None, handlers=sorted(handlers), modules=sorted(old))


RESTART_RC = 75   # a worker that exits with it is restarted by ``serve`` at no cost (hold on fail, ``restart`` reload)


def apply_reloads(d, handlers, cfg, seen, restartable=True):
    """Answer each ``nm_reload_<NNNN>.json`` in ``d`` once (``seen``: numbers already answered). Called between orders.
    A request with ``"restart": true`` (core files such as this one changed) is answered, then the worker exits with
    ``RESTART_RC``: ``serve`` starts a fresh worker in the same dir with the same env, which reads every job file from
    disk again and keeps the deadline (``.nm_started.json``, ``deadline_*.json``); the model loads again."""
    present = names(d)
    for n in nm_orders.list_numbered(present, nm_orders.RELOAD_RE):
        if n in seen:
            continue
        seen.add(n)
        req = read_json(nm_orders.reload_name(n), {}, d) or {}
        restart = bool(req.get("restart")) and restartable
        doc = reload_handlers(handlers, cfg, d) if not restart else dict(
            ok=True, error=None, handlers=sorted(handlers), restarting=True)
        if restart:
            try:
                os.remove(os.path.join(d, nm_orders.CUT_NAME))
            except OSError:
                pass
        write_json(nm_orders.reloaded_name(n), dict(doc, n=n), d)
        if restart:
            print(f"nm_job: restarting the worker for reload {n}", flush=True)
            raise SystemExit(RESTART_RC)


# ------------------------------------------------------------------------------------------------------ worker
def progress_name(n):
    return f".nm_progress_{n:04d}.jsonl"


def read_progress(n, directory=None):
    p = os.path.join(directory or OUT, progress_name(n))
    out = {}
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue   # a torn last line from a crash
                out[r["order_id"]] = r
    return out


def append_progress(n, rec, directory=None):
    with open(os.path.join(directory or OUT, progress_name(n)), "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def stop_reason(ctx, last_new):
    if nm_orders.list_numbered(names(ctx.out_dir), nm_orders.STOP_RE):
        return "stop"
    if time.time() >= ctx.deadline_unix:
        return "deadline"
    if time.time() - last_new > ctx.idle_seconds():
        return "idle"
    return None


def run_order(o, ctx, handlers, crashes):
    oid, kind = o["order_id"], o["kind"]
    rec = dict(order_id=oid, kind=kind, restarts=int(crashes.get(oid, 0)), results=[], checkpoints=[])
    t0 = time.time()
    if o["config_hash"] != ctx.cfg.hash:
        return dict(rec, status="failed", seconds=0.0,
                    traceback=f"config_hash {o['config_hash']} differs from the job's {ctx.cfg.hash}")
    h = handlers.get(kind)
    if h is None:
        return dict(rec, status="failed", seconds=0.0, traceback=f"no handler for order kind {kind!r} in this job dir")
    ctx.begin(o, rec["restarts"])
    write_json(".nm_current.json", dict(order_id=oid, kind=kind, started=t0, pid=os.getpid()), ctx.out_dir)
    ctx.status(stage="start")
    try:
        h(o, ctx)
        rec.update(status="done", results=ctx._results)
    except Exception:
        tb = traceback.format_exc()[-4000:]
        if kind in ctx.cfg["job.restart_kinds"] and rec["restarts"] < int(ctx.cfg["job.max_restarts"]):
            print(tb, flush=True)
            raise SystemExit(3)   # the supervisor restarts the worker, which reruns this order from its checkpoint
        for r in ctx._results:   # a failed order leaves no results; its checkpoints stay
            p = os.path.join(ctx.out_dir, r["name"])
            if os.path.exists(p):
                os.remove(p)
        rec.update(status="failed", traceback=tb)
    finally:
        ctx.order = None
    rec.update(seconds=round(time.time() - t0, 3), checkpoints=ctx._ckpts)
    os.remove(os.path.join(ctx.out_dir, ".nm_current.json"))
    return rec


def write_index(n, orders, prog, ctx, reason=None):
    status_rows, results, ckpts = [], [], []
    for o in orders:
        r = prog.get(o["order_id"])
        if r is None:
            r = dict(order_id=o["order_id"], kind=o["kind"], status="not_run", seconds=0.0, restarts=0,
                     results=[], checkpoints=[], reason=reason or "stopped")
        status_rows.append(dict({k: v for k, v in r.items() if k not in ("results", "checkpoints")},
                                results=[x["name"] for x in r.get("results", [])]))
        results += [dict(x, order_id=r["order_id"], kind=r["kind"]) for x in r.get("results", [])]
        ckpts += r.get("checkpoints", [])
    doc = nm_orders.make_index(n, status_rows, results, ctx.cfg.hash, ctx.run_id, ctx.model_key,
                               extra=dict(checkpoints=ckpts, stop_reason=reason))
    write_json(nm_orders.index_name(n), doc, ctx.out_dir)


def worker():
    started = float(read_json(".nm_started.json", {}).get("t") or time.time())
    cfg, job = load_cfg(), read_json("job.json", {})
    ctx = Ctx(cfg, job, started)
    serve_orders(ctx, discover_handlers(cfg), read_json(".nm_crashes.json", {}))
    return 0


def serve_orders(ctx, handlers, crashes, restartable=True):
    """Run every complete orders file in ctx.out_dir in number order until a stop; return the stop reason. The shared
    host (nm_shared.py) runs this on each study's slot directory with its own ctx."""
    d, cfg = ctx.out_dir, ctx.cfg
    last_new = time.time()
    status_to(d, "nm_serving", run_id=ctx.run_id, kinds=sorted(handlers))
    answered = set(nm_orders.list_numbered(names(d), nm_orders.RELOADED_RE))
    seen = set(nm_orders.list_numbered(names(d), nm_orders.RELOAD_RE)) & answered
    while True:
        apply_reloads(d, handlers, cfg, seen, restartable)
        reason = stop_reason(ctx, last_new)
        nums = nm_orders.list_numbered(names(d), nm_orders.ORDERS_RE)
        todo = [n for n in nums if not os.path.exists(os.path.join(d, nm_orders.index_name(n)))]
        if reason:
            for n in todo:   # index what never ran, so the sandbox re-queues it
                orders = _safe_read(n, d)
                if orders:
                    write_index(n, orders, read_progress(n, d), ctx, reason)
            status_to(d, "nm_stopped", reason=reason, run_id=ctx.run_id)
            return reason
        busy = False
        for n in todo:
            try:
                orders = nm_orders.read_orders(os.path.join(d, nm_orders.orders_name(n)))
            except nm_orders.OrderFormatError as e:
                write_json(nm_orders.index_name(n), nm_orders.make_index(
                    n, [], [], cfg.hash, ctx.run_id, ctx.model_key, extra=dict(file_error=str(e), checkpoints=[])), d)
                continue
            if orders is None:
                break   # incomplete: wait for its end line, and keep the file order
            busy, last_new = True, time.time()
            prog = read_progress(n, d)
            for i, o in enumerate(orders):
                if o["order_id"] in prog:
                    continue
                r = stop_reason(ctx, last_new)
                if r:
                    break
                ctx.status(stage="queue", done=i, n=len(orders), orders_file=n)
                rec = run_order(o, ctx, handlers, crashes)
                append_progress(n, rec, d)
                prog[o["order_id"]] = rec
            if all(o["order_id"] in prog for o in orders):
                write_index(n, orders, prog, ctx)
            last_new = time.time()
        if not busy:
            status_to(d, "nm_serving", run_id=ctx.run_id, idle_s=round(time.time() - last_new), kinds=sorted(handlers))
            # Runtime transport tuning is opt-in; ordinary jobs retain their
            # frozen config interval. It never changes an order or model input.
            time.sleep(float(getattr(ctx, "transport_poll_seconds", cfg["job.poll_seconds"])))


def _safe_read(n, directory=None):
    try:
        return nm_orders.read_orders(os.path.join(directory or OUT, nm_orders.orders_name(n)))
    except nm_orders.OrderFormatError:
        return None


# ------------------------------------------------------------------------------------------------------ supervisor
def record_crash(rc, directory, max_restarts):
    """After the worker died with exit code ``rc``: count a crash against the order it was running (.nm_current.json
    in ``directory``) and, past ``max_restarts``, record that order as failed so the next worker goes on with the
    next one. Returns the current-order record, or None when no order was running."""
    cur = read_json(".nm_current.json", None, directory)
    crashes = read_json(".nm_crashes.json", {}, directory)
    if cur:
        oid = cur["order_id"]
        crashes[oid] = crashes.get(oid, 0) + 1
        write_json(".nm_crashes.json", crashes, directory)
        os.remove(os.path.join(directory, ".nm_current.json"))
        if crashes[oid] > max_restarts:   # give up on this order; the worker goes on with the next one
            n = int(oid.split("-")[0])
            append_progress(n, dict(order_id=oid, kind=cur["kind"], status="failed", seconds=0.0,
                                    restarts=crashes[oid] - 1, results=[], checkpoints=[],
                                    traceback=f"worker exited with code {rc} during this order "
                                              f"{crashes[oid]} times"), directory)
    return cur


def serve():
    if not read_json(".nm_started.json"):
        write_json(".nm_started.json", dict(t=time.time()))
    cfg = load_cfg()
    starts, max_starts = 0, int(cfg["job.max_worker_starts"])
    max_restarts = int(cfg["job.max_restarts"])
    while True:
        starts += 1
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "worker"], cwd=OUT)
        if rc == 0:
            return 0
        if rc == RESTART_RC:   # asked for by the sandbox after it replaced core job files: not a crash, not counted
            starts -= 1
            status("nm_worker_restart", rc=rc, starts=starts, requested=True)
            continue
        cur = record_crash(rc, OUT, max_restarts)
        status("nm_worker_restart", rc=rc, starts=starts, order=(cur or {}).get("order_id"))
        if starts >= max_starts:
            status("nm_serve_error", traceback=f"worker died {starts} times; last exit code {rc}")
            return 1


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "serve"
    if cmd == "serve":
        return serve()
    if cmd == "worker":
        try:
            return worker()
        except SystemExit:
            raise
        except Exception:
            tb = traceback.format_exc()
            status("nm_worker_error", traceback=tb[-3000:])
            print(tb, flush=True)
            return 2
    if cmd == "handlers":
        print(json.dumps(sorted(discover_handlers(load_cfg()))))
        return 0
    raise SystemExit(f"unknown command {cmd!r}; use serve, worker or handlers")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
