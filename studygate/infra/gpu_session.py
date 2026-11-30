"""The sandbox side of a GPU session: pre-launch checks, the launch command, and the file handshake.

- prelaunch_check(): refuses a job dir that holds a key pattern or a key's value, a host file that imports `studygate`
  or reads a key variable, a repo the host reads that is gated, private or unpinned, or a bundle above the
  user-data limit (no credentials on GPU hosts; hosts read only pinned, public, ungated repos).
- launch_command(): `python -m studygate.core.launch start ...` for a host job. The tests never
  run it; a launch needs the user's confirmation and a budget reservation first, because it spends money.
- Transports: LambdaTransport talks to a live session through its Jupyter API (studygate/infra/lambda_session.py);
  studygate.smoke.common.LocalHost emulates one on a directory. Both offer jlist, jget and jput.
- Handshake: new files only. Orders files get the next free number; a file's text is fixed and kept locally before
  it is sent, so a resumed sandbox re-sends the identical file only if the host does not have it yet. Results are
  read only from a complete nm_index_<NNNN>.json and accepted only when their sha256 and size match.
"""
import ast
import errno
import json
import os
import re
import shutil
import sys
import time

from studygate.host import nm_config, nm_orders

SERVE_RUNS = ("python nm_job.py serve", "python runner.py finish")


# ------------------------------------------------------------------------------------------------------ pre-launch
def _import_fallbacks(tree):
    """The ids of the import statements that sit inside an ``except ImportError`` (or ``ModuleNotFoundError``) handler:
    the branch a host file takes only on the sandbox, where its siblings live in the ``studygate.host`` package."""
    def catches_import_error(h):
        t = h.type
        names = [t] if not isinstance(t, ast.Tuple) else list(t.elts)
        return any(isinstance(n, ast.Name) and n.id in ("ImportError", "ModuleNotFoundError") for n in names)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for h in node.handlers:
                if h.type is not None and catches_import_error(h):
                    out |= {id(n) for n in ast.walk(h) if isinstance(n, (ast.Import, ast.ImportFrom))}
    return out


def host_file_problems(path, key_vars):
    """A host Python file must not import ``studygate`` (the package is not on the GPU host) and must not name a key
    variable (os.environ, getenv, ...). One import is allowed: a sibling from ``studygate.host`` inside an ``except
    ImportError`` handler, the fallback that makes the same file work on the sandbox::

        try:
            import nm_hooks                      # on the GPU host the files sit side by side
        except ImportError:
            from studygate.host import nm_hooks   # on the sandbox they are in the package
    """
    with open(path, "rb") as f:
        return host_source_problems(os.path.basename(path), f.read(), key_vars)


def host_source_problems(name, source, key_vars):
    """``host_file_problems`` for source text (str or bytes) already in memory, under the file name ``name``. A caller
    that sends bytes checks exactly those bytes, not the file on disk, which could change in between."""
    try:
        tree = ast.parse(source, filename=name)
    except (SyntaxError, ValueError) as e:
        return [f"{name}: does not parse ({e})"]
    out = []
    keys = set(key_vars)
    fallback = _import_fallbacks(tree)

    def allowed(node, module):
        return id(node) in fallback and (module == "studygate.host" or module.startswith("studygate.host."))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [f"{name}:{node.lineno}: imports {a.name}" for a in node.names
                    if a.name.split(".")[0] == "studygate" and not allowed(node, a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "studygate":
            if not allowed(node, node.module):
                out.append(f"{name}:{node.lineno}: imports from {node.module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in keys:
            out.append(f"{name}:{node.lineno}: names key variable {node.value}")
    return out


SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


def secret_vars(key_vars, env):
    """The variables whose value must never leave this machine: the named ``key_vars`` plus every variable in ``env``
    whose NAME looks like a secret (contains KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL, any case). Only those set to
    at least 8 characters count. {name: value}."""
    out = {v: env[v] for v in key_vars if env.get(v) and len(env[v]) >= 8}
    out.update({k: v for k, v in env.items() if SECRET_NAME.search(k) and isinstance(v, str) and len(v) >= 8})
    return out


def key_problems(job_dir, patterns, key_vars, env=None):
    """Files in job_dir that hold a key pattern (config host.key_patterns) or the value of a key variable in env."""
    env = os.environ if env is None else env
    regs = [re.compile(p.encode()) for p in patterns]
    values = [(k, v.encode()) for k, v in sorted(secret_vars(key_vars, env).items())]
    out = []
    for root, _, files in os.walk(job_dir):
        for f in files:
            p = os.path.join(root, f)
            data = open(p, "rb").read()
            rel = os.path.relpath(p, job_dir)
            out += [f"{rel}: matches key pattern {r.pattern.decode()}" for r in regs if r.search(data)]
            out += [f"{rel}: holds the value of {v}" for v, val in values if val in data]
    return out


def text_key_problems(label, text, patterns, key_vars, env=None):
    """The same check for one piece of text that goes to the host, such as a setup or run command line. A shell fills in
    `$HF_TOKEN` before the launcher starts, so a command written with the variable arrives here holding the value."""
    env = os.environ if env is None else env
    out = [f"{label}: matches key pattern {p}" for p in patterns if re.search(p, text)]
    return out + [f"{label}: holds the value of {k}" for k, v in sorted(secret_vars(key_vars, env).items()) if v in text]


def file_key_problems(path, patterns, key_vars, env=None, chunk=1 << 20, overlap=4096):
    """The same check for one file of any size, read in pieces: an uploaded checkpoint can be many gigabytes. Each
    piece is searched together with the end of the one before it, so a key that crosses two pieces is still found."""
    env = os.environ if env is None else env
    regs = [re.compile(p.encode()) for p in patterns]
    values = [(k, v.encode()) for k, v in sorted(secret_vars(key_vars, env).items())]
    keep = max([overlap] + [len(val) for _, val in values])
    name, found, tail = os.path.basename(path), [], b""
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            data = tail + block
            found += [f"{name}: matches key pattern {r.pattern.decode()}" for r in regs if r.search(data)]
            found += [f"{name}: holds the value of {v}" for v, val in values if val in data]
            tail = data[-keep:]
    return sorted(set(found), key=found.index)


def bytes_key_problems(name, data, patterns, key_vars, env=None):
    """The same check for bytes already in memory, such as a file read once to be sent: the bytes checked are the bytes
    sent, so a file swapped on disk between the read and the check cannot carry a key past it."""
    env = os.environ if env is None else env
    found = [f"{name}: matches key pattern {p}" for p in patterns if re.search(p.encode(), data)]
    return found + [f"{name}: holds the value of {k}" for k, v in sorted(secret_vars(key_vars, env).items())
                    if v.encode() in data]


def launch_key_problems(job, commands, uploads, env=None):
    """What would carry a key off this machine with a launch: the value of a key variable that is set, or text shaped
    like a key, in a file of the job folder, in a command line run on the host (``commands``: (label, text) pairs), or
    in a file uploaded to it. Each line names the place and the variable, never the value. The names and shapes are
    the host config's (`host.key_vars`, `host.key_patterns`). An upload that is not a file yet is a problem too: it
    could not be checked, and the host would wait for it while it bills."""
    from studygate.common.hostcfg import HOST_CONFIG
    cfg = nm_config.load(HOST_CONFIG, test=False)
    names, shapes = cfg["host.key_vars"], cfg["host.key_patterns"]
    out = key_problems(job, shapes, names, env) if job and os.path.isdir(job) else []
    for label, text in commands:
        out += text_key_problems(label, text or "", shapes, names, env)
    for path in uploads:
        if not os.path.isfile(path):
            out.append(f"{os.path.basename(path)}: the upload file does not exist ({path})")
        else:
            out += file_key_problems(path, shapes, names, env)
    return out


KEY_REFUSAL = ("Nothing was launched. A GPU host holds no credentials: take the key out of the command or the file, "
               "and let the host read only public, pinned repositories")


def hf_repo_info(repo, revision, kind="model"):
    """Public metadata of a repo at a revision, read without a token: {"gated", "private", "sha"}."""
    from huggingface_hub import HfApi
    api = HfApi(token=False)
    info = (api.dataset_info if kind == "dataset" else api.model_info)(repo, revision=revision)
    return dict(gated=bool(info.gated), private=bool(info.private), sha=info.sha)


def repo_problems(repos, repo_info=hf_repo_info):
    """Each repo the host reads must be pinned to a commit, public and ungated (pinned so the bytes cannot change; public and ungated because a host holds no
    credentials and so cannot fetch anything private)."""
    out = []
    for r in repos:
        name, rev, kind = r["repo"], r.get("revision"), r.get("type", "model")
        if not nm_config.is_pinned(rev):
            out.append(f"{name}: revision {rev!r} is not pinned to a 40-hex commit")
            continue
        try:
            info = repo_info(name, rev, kind)
        except Exception as e:   # a repo we cannot read anonymously is one the host cannot read either
            out.append(f"{name}@{rev[:7]}: not readable without a token ({type(e).__name__})")
            continue
        if info.get("gated"):
            out.append(f"{name}@{rev[:7]}: gated")
        if info.get("private"):
            out.append(f"{name}@{rev[:7]}: private")
        if info.get("sha") and info["sha"] != rev:
            out.append(f"{name}: resolved to {info['sha']}, not the pinned {rev}")
    return out


def bundle_problems(job_dir, setup, runs=SERVE_RUNS, limit=nm_orders.MAX_JOB_DIR_BYTES):
    """The boot script carrying the job dir must fit the instance's user data (lambda_session.py launch)."""
    from studygate.infra.lambda_session import boot_script
    n = len(boot_script(job_dir, setup, list(runs)).encode())
    return [] if n <= limit else [f"job bundle is {n} bytes in user data, above {limit}; send inputs as orders"]


def prelaunch_check(job_dir, cfg, repo_info=hf_repo_info, env=None, runs=SERVE_RUNS):
    """Every problem that must stop a launch, as a list of strings (empty: the job dir may go)."""
    out = key_problems(job_dir, cfg["host.key_patterns"], cfg["host.key_vars"], env)
    for f in sorted(os.listdir(job_dir)):
        if f.endswith(".py"):
            out += host_file_problems(os.path.join(job_dir, f), cfg["host.key_vars"])
    out += repo_problems(host_repos(cfg), repo_info)
    out += bundle_problems(job_dir, setup_command(cfg), runs)
    return out


def host_repos(cfg):
    """Every repo the host reads: the model.run pin (model and tokenizer) and host.repos (e.g. corpus datasets)."""
    pin = cfg.model_pin()
    out = [dict(repo=pin["repo"], revision=pin["revision"], type="model")]
    if (pin["tokenizer_repo"], pin["tokenizer_revision"]) != (pin["repo"], pin["revision"]):
        out.append(dict(repo=pin["tokenizer_repo"], revision=pin["tokenizer_revision"], type="model"))
    return out + list(cfg["host.repos"])


PREFETCH_PATTERNS = ["*.json", "*.safetensors", "*.txt"]


def prefetch_command(cfg):
    """Download the model.run pin into the host's HF cache before the job starts, each try under `timeout`.

    A host once sat 18 minutes in the model load on an open connection that carried no data; no library
    timeout fired. A killed try leaves partial files that the next try (or the job's own load) resumes. No token: the
    host reads only public, ungated, pinned repos. A failed prefetch is not fatal; the job's load still runs."""
    pin = cfg.model_pin()
    tries, per_try = int(cfg["job.prefetch_tries"]), int(cfg["job.prefetch_timeout_s"])
    py = ("from huggingface_hub import snapshot_download as s; "
          f"s({pin['repo']!r}, revision={pin['revision']!r}, token=False, allow_patterns={PREFETCH_PATTERNS!r})")
    return (f"for i in $(seq 1 {tries}); do timeout {per_try} python -c \"{py}\" && echo prefetch done && break; "
            "echo \"prefetch retry $i\"; done")


def setup_command(cfg):
    """The host --setup: the pinned packages (pins.host_packages), with retries as launch.py SETUP has, then the
    model prefetch (prefetch_command)."""
    pkgs = " ".join(f'"{p}"' for p in cfg["pins.host_packages"])
    # `bt` is the boot script's phase clock (lambda_session.boot_script); a no-op anywhere else
    return ("type bt >/dev/null 2>&1 || bt() { :; }; bt pip_start; "
            "export UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4; for i in 1 2 3; do timeout 900 uv pip install "
            f"{pkgs} && break; echo \"setup retry $i\"; done; bt pip_end; bt weights_start; " + prefetch_command(cfg))


# ------------------------------------------------------------------------------------------------------ launch
def launch_command(spec_path, session_dir, files, cfg, max_minutes, types=None, upload=(), upload_binary=(),
                   wait_capacity=0, runs=SERVE_RUNS, fetch=(), max_hourly_usd=None):
    """The `studygate.core.launch start` command line of a host job. ``runs`` and ``fetch``: the
    shared host's own (studygate/infra/shared_host.py); the defaults are a host job's."""
    cmd = [sys.executable, "-m", "studygate.core.launch", "start", "--allow-launch", "--experimental", "--spec", spec_path,
           "--session", session_dir,
           "--types", *(types or cfg["host.instance_types"]), "--max-minutes", str(max_minutes),
           "--setup", setup_command(cfg)]
    for f in files:
        cmd += ["--file", f]
    for r in runs:
        cmd += ["--run", r]
    for p in nm_orders.launch_fetch(cfg["host.fetch_patterns"]) + list(fetch):   # results, indexes, checkpoints; no host code
        cmd += ["--fetch", p]
    for u in upload:
        cmd += ["--upload", u]
    for u in upload_binary:
        cmd += ["--upload-binary", u]
    if wait_capacity:
        cmd += ["--wait-capacity", str(wait_capacity)]
    if max_hourly_usd is not None:
        cmd += ["--max-hourly-usd", str(max_hourly_usd)]
    return cmd


def prepare_job_files(prep_dir, cfg, run_id, host_files, max_minutes, name="nm_phase"):
    """Write the effective config, job.json and the spec for a launch into prep_dir; return (spec, --file list)."""
    os.makedirs(prep_dir, exist_ok=True)
    cfg_path = cfg.write(os.path.join(prep_dir, "host_config.json"))
    job_path = os.path.join(prep_dir, "job.json")
    nm_orders.atomic_write(job_path, json.dumps(dict(run_id=run_id, max_minutes=max_minutes)))
    spec = os.path.join(prep_dir, "spec_nm.json")
    nm_orders.atomic_write(spec, json.dumps({"name": name}))
    return spec, list(host_files) + [cfg_path, job_path]


def preview_job_dir(prep_dir, spec, files):
    """The job dir exactly as `launch start` will build it (runner.py, spec.json, files flat), for the check."""
    import shutil
    job = os.path.join(prep_dir, "job_preview")
    shutil.rmtree(job, ignore_errors=True)
    os.makedirs(job)
    from studygate.core.job_util import copy_runner
    copy_runner(job)
    shutil.copy(spec, os.path.join(job, "spec.json"))
    for f in files:
        shutil.copy(f, job)
    return job


# ------------------------------------------------------------------------------------------------------ transports
class LambdaTransport:
    """jlist, jget and jput on a live session's job dir, through its Jupyter API. ``sub``: a subdirectory of the job
    dir instead (a study's slot on a shared host, studygate/infra/shared_host.py); names stay bare."""

    def __init__(self, session_dir, ttl=120, sub=""):
        from studygate.infra import lambda_session as ls
        self.ls, self.s, self.ttl, self._j, self._t = ls, ls.Session(session_dir), ttl, None, 0.0
        self.sub = sub.strip("/")

    def _rel(self, name):
        return f"{self.sub}/{name}" if self.sub else name

    def _jupyter(self):
        if self._j is None or time.time() - self._t > self.ttl:
            self.s.r = json.load(open(self.s.path))
            self._j, self._t = self.ls.jupyter(self.s.find()), time.time()
            if self._j is None:
                raise RuntimeError("Jupyter not reachable yet")
        return self._j

    def jlist(self):
        return self.ls.jlist(self._jupyter(), self.sub) if self.sub else self.ls.jlist(self._jupyter())

    def jget(self, name, binary=False, timeout=None):
        extra = {} if timeout is None else {'timeout': timeout}
        return self.ls.jget(self._jupyter(), self._rel(name), binary=binary, **extra)

    def jput(self, name, data):
        if isinstance(data, (bytes, bytearray)):
            return self.ls.jput_binary(self._jupyter(), self._rel(name), bytes(data))
        return self.ls.jput(self._jupyter(), self._rel(name), data)


# ------------------------------------------------------------------------------------------------------ handshake
class Handshake:
    """New files only, in both directions. State in <local_dir>/handshake.json; results in <local_dir>/results/."""

    def __init__(self, transport, local_dir, chunk_mb=16):
        self.t = transport
        self.dir = local_dir
        self.results_dir = os.path.join(local_dir, "results")
        os.makedirs(self.results_dir, exist_ok=True)
        self.state_path = os.path.join(local_dir, "handshake.json")
        st = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        self.sent = st.get("sent", {})          # name -> sha256 of what this side sent
        self.indexed = st.get("indexed", {})    # orders number (str) -> index doc
        self.chunk = int(chunk_mb * 2 ** 20)

    def _save(self):
        nm_orders.atomic_write(self.state_path, json.dumps(dict(sent=self.sent, indexed=self.indexed), sort_keys=True))

    def put_new(self, name, data):
        """Send `name` as a new file. If the host already has it (a resumed sandbox), it must be our identical file."""
        b = data.encode() if isinstance(data, str) else bytes(data)
        sha = nm_orders.sha256_bytes(b)
        if name in self.t.jlist():
            if self.sent.get(name) == sha:
                return False   # sent before the restart; nothing to do
            raise RuntimeError(f"{name} already exists on the host and is not ours; refusing to replace it")
        self.sent[name] = sha   # recorded before the put: a kill between the two must not orphan our own file
        self._save()
        self.t.jput(name, data if isinstance(data, str) else b)
        return True

    def next_orders_number(self, known=()):
        """One above every orders file seen locally, on the host or in `known` (numbers the store recorded)."""
        nums = nm_orders.list_numbered(list(self.sent) + self.t.jlist(), nm_orders.ORDERS_RE) + list(known)
        return (max(nums) if nums else 0) + 1

    def orders_text(self, n, orders):
        """Fix the text of orders file n locally before sending (write-ahead), and return it."""
        p = os.path.join(self.dir, nm_orders.orders_name(n))
        text = nm_orders.orders_text(n, orders)
        if os.path.exists(p) and open(p).read() != text:
            raise RuntimeError(f"orders file {n} was already written with other orders")
        nm_orders.atomic_write(p, text)
        return text

    def send_orders(self, n):
        """Send the locally fixed orders file n (idempotent across restarts)."""
        p = os.path.join(self.dir, nm_orders.orders_name(n))
        return self.put_new(nm_orders.orders_name(n), open(p).read())

    def send_stop(self):
        try:
            self._send_stop()
        except OSError as e:   # a full disk must not leave a paid host open: free the ballast, then write the stop file
            if e.errno != errno.ENOSPC or not self.free_ballast():
                raise
            self._send_stop()

    def _send_stop(self):
        n = (max(nm_orders.list_numbered(list(self.sent) + self.t.jlist(), nm_orders.STOP_RE), default=0)) + 1
        self.put_new(nm_orders.stop_name(n), "stop\n")

    BALLAST = ".ballast"

    def make_ballast(self, mb=32):
        """Reserve ``mb`` MB of disk in a file that ``free_ballast`` deletes, so the stop file can still be written when
        results fill the disk. Returns True when it exists (nothing is created when the disk has less than 4 x ``mb`` free)."""
        path = os.path.join(self.dir, self.BALLAST)
        if os.path.exists(path):
            return True
        try:
            if shutil.disk_usage(self.dir).free < 4 * mb * 2 ** 20:
                return False
            with open(path, "wb") as fh:
                os.posix_fallocate(fh.fileno(), 0, int(mb * 2 ** 20))
            return True
        except (OSError, AttributeError):
            return False

    def free_ballast(self):
        try:
            os.remove(os.path.join(self.dir, self.BALLAST))
            return True
        except OSError:
            return False

    def accepted_without_file(self, dst, r):
        """True when result ``r`` needs no local file to count as fetched (a subclass: hf-sync evicted it after a verified
        upload). The default has no such case."""
        return False

    def before_download(self, r):
        """Called before a result is downloaded; a subclass may wait for disk space or raise."""

    def send_cut(self):
        """Ask the host to cut the running order now (``nm_orders.CUT_NAME``). Sent at most once; a no-op when the
        host already has the file. Returns True when it was sent now."""
        if nm_orders.CUT_NAME in self.sent or nm_orders.CUT_NAME in self.t.jlist():
            return False
        return self.put_new(nm_orders.CUT_NAME, "cut\n")

    def send_deadline(self, deadline_unix):
        n = (max(nm_orders.list_numbered(list(self.sent) + self.t.jlist(), nm_orders.DEADLINE_RE), default=0)) + 1
        self.put_new(nm_orders.deadline_name(n), json.dumps({"deadline_unix": float(deadline_unix)}))

    def upload_binary(self, name, data):
        """A binary file as parts plus a manifest written last (nm_orders.upload_files)."""
        for fname, b in nm_orders.upload_files(name, data, self.chunk):
            self.put_new(fname, b)

    def poll(self, early_dir=None):
        """New complete indexes as [(n, doc)], each result fetched and verified into results/ (or taken from the
        side fetcher's early/ when it already holds a verified copy)."""
        names = set(self.t.jlist())
        new = []
        for n in nm_orders.list_numbered(names, nm_orders.INDEX_RE):
            if str(n) in self.indexed:
                continue
            doc = json.loads(self.t.jget(nm_orders.index_name(n)))
            bad = nm_orders.check_index(doc, n)
            if bad:
                raise RuntimeError(f"index {n} breaks the order-file format: {bad}")
            for r in doc["results"]:
                self._fetch_verified(r, early_dir)
            self.indexed[str(n)] = doc
            self._save()
            new.append((n, doc))
        return new

    def _fetch_verified(self, r, early_dir):
        from contextlib import nullcontext
        recorder=getattr(self,'io_recorder',None)
        fields=dict(filename=r['name'],bytes=r['bytes'],**getattr(self,'telemetry_context',lambda:{})()) if recorder else {}
        span=recorder.span('result_materialization',fields) if recorder else nullcontext({})
        with span as metrics:
            return self._fetch_verified_body(r,early_dir,metrics)

    def _fetch_verified_body(self, r, early_dir, metrics):
        dst = self.result_path(r["name"])   # a subclass may place a result elsewhere (studygate/infra/gpu_pool.py)
        for cand in [dst] + ([os.path.join(early_dir, r["name"])] if early_dir else []):
            if os.path.exists(cand) and os.path.getsize(cand) == r["bytes"] and nm_orders.sha256_file(cand) == r["sha256"]:
                if cand != dst:   # a hard link where it can: a second copy of large results fills the sandbox disk
                    try:
                        if os.path.exists(dst):
                            os.remove(dst)
                        os.link(cand, dst)
                    except OSError:
                        import shutil
                        shutil.copy(cand, dst)
                metrics['state']='cached_local'if cand==dst else'cached_early'
                return dst
        if not os.path.exists(dst) and self.accepted_without_file(dst, r):
            metrics['state']='evicted_verified'   # hf-sync holds it, verified by size and sha256: no second download
            return dst
        self.before_download(r)
        for attempt in range(3):
            data = self.t.jget(r["name"], binary=not r["name"].endswith((".json", ".jsonl", ".txt")))
            if len(data) == r["bytes"] and nm_orders.sha256_bytes(data) == r["sha256"]:
                nm_orders.atomic_write(dst, data)
                metrics['state']='downloaded'
                return dst
            time.sleep(1 + attempt)
        raise RuntimeError(f"{r['name']}: sha256 or size does not match its index after 3 fetches")

    def result_path(self, name):
        return os.path.join(self.results_dir, name)
