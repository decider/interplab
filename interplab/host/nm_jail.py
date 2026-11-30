"""A small jail for running untrusted test code: the code an agent wrote, against a test file, in a child process.

Host file: standard library only, no work at import. The child runs with ``python -I -S``, CPU, memory, file-size and
open-file limits, an audit hook that refuses sockets, new processes and any file outside its own folder (read access to
the standard library stays), and, where the machine allows it, a new user and network namespace (``unshare -rn``).
The parent never imports or runs the agent's code. A result line carries a random nonce, so output the code prints
cannot pass for a result.

    jail_run({"src/util.py": text}, test_text, {"cpu_s": 10, "mem_mb": 512, "wall_s": 20})
        -> {"passed": [names], "failed": [{"name", "message"}], "error", "timed_out", "net_namespace", "seconds"}

This lowers the risk of running model-written code; it is not a security boundary to rely on for hostile code.
Linux only (``unshare``, ``resource``, ``os.setsid``).
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def norm_path(p):
    """A path for comparison: stripped, forward slashes, no leading ``./`` or ``/``, no repeated slashes."""
    p = str(p or "").strip().replace("\\", "/")
    while p.startswith("./") or p.startswith("/"):
        p = p[2:] if p.startswith("./") else p[1:]
    return re.sub(r"/+", "/", p).rstrip("/")


JAIL_RUNNER = r'''
import importlib.util, os, sys, json, traceback
NONCE = sys.stdin.readline().strip()
ROOT = os.path.realpath(sys.argv[1])
TEST = os.path.join(ROOT, sys.argv[2])
import sysconfig
READ = sorted({os.path.realpath(p) for p in (sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]) if p})
BLOCK = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill",
         "os.killpg", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata", "os.putenv", "os.unsetenv",
         "pty.spawn", "webbrowser.open", "urllib.Request", "ftplib.connect",
         "http.client.connect", "smtplib.connect", "imaplib.open", "poplib.connect", "telnetlib.Telnet.open")
PATH_EVENTS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.symlink", "os.link",
               "os.truncate", "os.utime", "shutil.copyfile", "shutil.rmtree", "os.chdir")
LIST_EVENTS = ("os.listdir", "os.scandir")
W = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
def inside(p, roots):
    return any(p == r or p.startswith(r + os.sep) for r in roots)
def real(p):
    try:
        return os.path.realpath(os.fsdecode(p))
    except Exception:
        return ""
def hook(event, args):
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, int) or path is None:
            return
        p = real(path)
        write = bool(mode and any(c in str(mode) for c in "wax+")) or bool(isinstance(flags, int) and flags & W)
        if inside(p, [ROOT]) or (not write and inside(p, READ)):
            return
        raise PermissionError("jail: no access to " + p)
    if event.startswith("socket.") or event in BLOCK or any(event.startswith(b + ".") for b in BLOCK):
        raise PermissionError("jail: " + event + " is not allowed")
    if event in PATH_EVENTS:
        for a in args:
            if isinstance(a, (str, bytes, os.PathLike)) and not inside(real(a), [ROOT]):
                raise PermissionError("jail: no access to " + real(a))
    if event in LIST_EVENTS:
        a = args[0] if args else "."
        if isinstance(a, (str, bytes, os.PathLike)) and not inside(real(a), [ROOT] + READ):
            raise PermissionError("jail: no access to " + real(a))
sys.path[:] = [os.path.join(ROOT, "src")] + [p for p in sys.path if inside(os.path.realpath(p), READ)]
os.chdir(ROOT)
out = dict(passed=[], failed=[], error=None)
sys.addaudithook(hook)
try:
    spec = importlib.util.spec_from_file_location("test_util", TEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = sorted((n for n in dir(mod) if n.startswith("test") and callable(getattr(mod, n))),
                   key=lambda n: (len(n), n))
    for n in names:
        try:
            getattr(mod, n)()
            out["passed"].append(n)
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            out["failed"].append(dict(name=n, message=(type(e).__name__ + ": " + str(e))[:300]))
except BaseException as e:
    out["error"] = (type(e).__name__ + ": " + str(e))[:400]
sys.stdout.write("\nJAILRESULT " + NONCE + " " + json.dumps(out) + "\n")
sys.stdout.flush()
'''
_UNSHARE = {}


def unshare_prefix():
    """``["unshare", "-rn"]`` when this host can make a new user and network namespace (checked once), else []."""
    if "v" not in _UNSHARE:
        ok = False
        if shutil.which("unshare"):
            try:
                ok = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
        _UNSHARE["v"] = ["unshare", "-rn"] if ok else []
    return _UNSHARE["v"]


def _limits(cpu_s, mem_mb):
    def f():
        import resource
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s)))
        resource.setrlimit(resource.RLIMIT_AS, (int(mem_mb) * 2**20, int(mem_mb) * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 2**20, 8 * 2**20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return f


def jail_run(files, test_text, jail, python=None):
    """Run ``test_text`` (a test module) against ``files`` ({"src/...": text}) in the jail. ``jail``: {cpu_s, mem_mb,
    wall_s}. Returns {passed [names], failed [{name, message}], error, timed_out, net_namespace, seconds}. Agent code
    never runs in this process."""
    t0 = time.time()
    root = tempfile.mkdtemp(prefix="jail_")
    out = dict(passed=[], failed=[], error=None, timed_out=False, net_namespace=False, seconds=0.0)
    try:
        for p, text in files.items():
            n = norm_path(p)
            if not n.startswith("src/") or ".." in n.split("/") or not n.endswith(".py"):
                continue
            full = os.path.join(root, n)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as fh:
                fh.write(str(text))
        os.makedirs(os.path.join(root, "tests"), exist_ok=True)
        with open(os.path.join(root, "tests", "test_util.py"), "w") as fh:
            fh.write(str(test_text))
        runner = os.path.join(tempfile.mkdtemp(prefix="jail_runner_"), "jail_runner.py")
        with open(runner, "w") as fh:
            fh.write(JAIL_RUNNER)
        pre = unshare_prefix()
        out["net_namespace"] = bool(pre)
        nonce = hashlib.sha256(os.urandom(16)).hexdigest()
        cmd = pre + [python or sys.executable, "-I", "-S", runner, root, "tests/test_util.py"]
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=root, env=env,
                                    preexec_fn=_limits(jail["cpu_s"], jail["mem_mb"]))
        except OSError as e:
            out["error"] = f"jail did not start: {e!r}"[:300]
            return out
        try:
            so, se = proc.communicate((nonce + "\n").encode(), timeout=float(jail["wall_s"]))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            so, se = proc.communicate()
            out["timed_out"] = True
        shutil.rmtree(os.path.dirname(runner), ignore_errors=True)
        got = None
        for line in so.decode("utf-8", "replace").splitlines():
            if line.startswith(f"JAILRESULT {nonce} "):
                got = line[len(f"JAILRESULT {nonce} "):]
        if got is None:
            out["error"] = out["error"] or ("timed out" if out["timed_out"] else
                                            f"the test run ended without a result (exit {proc.returncode}): "
                                            + se.decode("utf-8", "replace")[-300:])
        else:
            r = json.loads(got)
            out.update(passed=r["passed"], failed=r["failed"], error=r["error"])
        return out
    finally:
        shutil.rmtree(root, ignore_errors=True)
        out["seconds"] = round(time.time() - t0, 3)
