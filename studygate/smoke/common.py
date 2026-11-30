"""Shared pieces of the CPU smoke tests.

- TINY: the tiny-model pin (`trl-internal-testing/tiny-Qwen3ForCausalLM` at 25bb9b8).
- ENV and run_rules(): STUDYGATE_TEST=1, HF_HUB_OFFLINE=1, one CPU thread, no credentials in the environment.
- smoke_config(): the repo config with test values and the tiny model's pins.
- StandInCtx: the job context for calling a handler directly, without nm_job.py.
- LocalHost: a GPU host emulated on a directory. It offers jput, jget and jlist as the Jupyter contents API does, and
  refuses, as the Jupyter proxy does, to let the sandbox replace or delete a file the job wrote (AGENTS.md,
  "Operating habits"). It records every put, so a test can check that the sandbox sent only new files. start() runs
  `python nm_job.py serve` in the directory; kill() stops it by exact PID; finish() runs `runner.py finish`.
- build_job_dir(): the job dir exactly as `python -m studygate.core.launch start` lays it out (runner.py, spec.json,
  the --file files flat), plus the effective config and job.json.

No work at import time; torch is imported only by the functions that load the tiny model.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from studygate.core.job_util import copy_runner
from studygate.host.nm_ids import new_run_id

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)              # the studygate package folder
ROOT = os.path.dirname(PKG)
HOST_DIR = os.path.join(PKG, "host")
CONFIG_PATH = os.path.join(PKG, "config", "host_config.json")
TINY = {"repo": "trl-internal-testing/tiny-Qwen3ForCausalLM", "rev": "25bb9b8963688237e94750f6f3e48f1947d3c7a3"}
TINY_KEY = "tiny-qwen3forcausallm@25bb9b8"
CREDENTIAL_VARS = ("STUDYGATE_ANTHROPIC_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "LAMBDA_CLOUD_API",
                   "LAMBDA_CLOUD_SSH_PASSPHRASE", "OPEN_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")


def run_env(extra=None):
    """The environment of every smoke subprocess: test mode, offline, one thread, no credentials."""
    env = {k: v for k, v in os.environ.items() if k not in CREDENTIAL_VARS}
    env.update(STUDYGATE_TEST="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # another agent shares the CPUs
        env.setdefault(k, "1")
    env.update(extra or {})
    return env


def run_rules():
    """Apply the run rules to this process (test mode, offline, one thread) and drop credentials from its environment."""
    for k in CREDENTIAL_VARS:
        os.environ.pop(k, None)
    os.environ.update(STUDYGATE_TEST="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def tiny_overrides(extra=None):
    """Config overrides that point the model at the tiny model, in float32 on the CPU."""
    o = {"model.run": "model.tiny", "model.dtype": "float32"}
    o.update(extra or {})
    return o


def smoke_config(extra=None, path=CONFIG_PATH):
    """The repo config with test values and the tiny model."""
    from studygate.host import nm_config
    return nm_config.load(path, test=True, overrides=tiny_overrides(extra))


def work_dir(path, fresh=True):
    if fresh:
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    return path


# ------------------------------------------------------------------------------------------------------ job dir
def host_files(extra=()):
    """The host files a job ships: every .py in studygate/host except __init__.py, plus `extra`."""
    fs = sorted(os.path.join(HOST_DIR, f) for f in os.listdir(HOST_DIR) if f.endswith(".py") and f != "__init__.py")
    return fs + list(extra)


def build_job_dir(job, cfg, run_id, files=(), job_extra=None, spec=None):
    """Lay out a job dir as `studygate.core.launch start` does: runner.py, spec.json and each --file flat by base name;
    plus host_config.json (the effective config) and job.json."""
    os.makedirs(job, exist_ok=True)
    copy_runner(job)
    with open(os.path.join(job, "spec.json"), "w") as fh:
        json.dump(spec or {"name": "nm_smoke"}, fh)
    for f in list(files) or host_files():
        shutil.copy(f, job)
    cfg.write(os.path.join(job, "host_config.json"))
    with open(os.path.join(job, "job.json"), "w") as fh:
        json.dump(dict(run_id=run_id, **(job_extra or {})), fh)
    return job


# ------------------------------------------------------------------------------------------------------ stand-in ctx
class StandInCtx:
    """The job context for a handler called directly. Same write rules as nm_job.Ctx (it is one), in `out_dir`."""

    def __new__(cls, cfg, out_dir, run_id=None, model=None, tok=None, deadline_unix=None):
        from studygate.host import nm_job
        os.makedirs(out_dir, exist_ok=True)
        ctx = nm_job.Ctx(cfg, dict(run_id=run_id or new_run_id("standin"),
                                   deadline_unix=deadline_unix or time.time() + 3600), time.time(), out_dir=out_dir)
        if model is not None:
            ctx._model, ctx._tok = model, tok
        elif tok is not None:
            ctx._tok = tok
        return ctx


def tiny_model(cfg=None):
    """(model, tokenizer) of the tiny model through the job's own fallback loader (offline cache)."""
    from studygate.host import nm_job
    return nm_job.load_model(cfg or smoke_config())


# ------------------------------------------------------------------------------------------------------ local host
class HostRefused(PermissionError):
    """The emulated Jupyter proxy refused a write (a job-written file cannot be replaced or deleted)."""


class LocalHost:
    """A GPU host emulated on a directory. State (which files the sandbox wrote, every put) persists in
    <dir>.host.json, so a restarted sandbox process sees the same rules."""

    def __init__(self, job_dir):
        self.dir = os.path.abspath(job_dir)
        self.state_path = self.dir.rstrip("/") + ".host.json"
        st = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        self.sandbox_files = set(st.get("sandbox_files", []))
        self.puts = st.get("puts", [])
        self.pid = st.get("pid")
        self._lock = threading.Lock()     # a relay may put from several threads, as it does over Jupyter

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(sandbox_files=sorted(self.sandbox_files), puts=self.puts, pid=self.pid), fh)
        os.replace(tmp, self.state_path)

    def mark_uploaded(self, names):
        """Files placed before the job started count as the sandbox's (the launcher's job bundle)."""
        self.sandbox_files.update(names)
        self._save()

    # the three Jupyter calls the sandbox uses (studygate/infra/lambda_session.py jlist, jget, jput)
    def jlist(self):
        return sorted(n for n in os.listdir(self.dir) if os.path.isfile(os.path.join(self.dir, n)))

    def jget(self, name, binary=False):
        with open(os.path.join(self.dir, name), "rb") as fh:
            return fh.read()

    def jput(self, name, data):
        with self._lock:
            return self._jput(name, data)

    def _jput(self, name, data):
        if "/" in name or name.startswith("."):
            raise HostRefused(f"refused: {name!r}")
        path = os.path.join(self.dir, name)
        existed = os.path.exists(path)
        if existed and name not in self.sandbox_files:
            raise HostRefused(f"403: {name} was written by the job; the sandbox may not replace it")
        tmp = os.path.join(self.dir, f".~{name}.upload")   # the contents API saves atomically
        with open(tmp, "wb") as fh:
            fh.write(data.encode() if isinstance(data, str) else data)
        os.replace(tmp, path)
        self.sandbox_files.add(name)
        self.puts.append(dict(name=name, replaced=existed, bytes=os.path.getsize(path), t=time.time()))
        self._save()

    def jdelete(self, name):
        if name not in self.sandbox_files:
            raise HostRefused(f"403: {name} was written by the job; the sandbox may not delete it")
        os.remove(os.path.join(self.dir, name))

    def job_written(self):
        """Names in the dir the sandbox did not write."""
        return sorted(set(self.jlist()) - self.sandbox_files)

    def replaced(self):
        """Puts that replaced an existing file (allowed only for the sandbox's own files, e.g. fetched_received.txt)."""
        return [p for p in self.puts if p["replaced"]]

    def status(self):
        p = os.path.join(self.dir, "status.json")
        try:
            return json.load(open(p)) if os.path.exists(p) else {}
        except ValueError:
            return {}

    # the job's processes
    def start(self, cmd=("serve",), env=None, python=None, script="nm_job.py"):
        """Run `python <script> <cmd>` in the dir (nm_job.py, or nm_shared.py for a shared host), detached; its PID is
        kept for kill()."""
        log = open(os.path.join(os.path.dirname(self.dir), os.path.basename(self.dir) + ".job.log"), "a")
        p = subprocess.Popen([python or sys.executable, script, *cmd], cwd=self.dir, env=run_env(env),
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.pid, self._proc = p.pid, p
        self._save()
        return p

    def alive(self):
        if not self.pid:
            return False
        p = getattr(self, "_proc", None)
        if p is not None:
            return p.poll() is None
        try:
            os.kill(self.pid, 0)
        except OSError:
            return False
        try:   # an exited child not yet reaped by the process that started it still answers kill(pid, 0)
            with open(f"/proc/{self.pid}/stat") as fh:
                return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return True

    def kill(self, sig=signal.SIGKILL):
        """Stop the job's process group by its exact PID (never by pattern)."""
        if self.pid and self.alive():
            os.killpg(self.pid, sig)
            p = getattr(self, "_proc", None)
            if p is not None:
                p.wait(timeout=30)

    def wait(self, timeout=None):
        p = getattr(self, "_proc", None)
        return p.wait(timeout=timeout) if p is not None else None

    def finish(self, python=None):
        """`python runner.py finish`, as the launch's last --run command."""
        return subprocess.run([python or sys.executable, "runner.py", "finish"], cwd=self.dir, env=run_env(),
                              capture_output=True, text=True)
