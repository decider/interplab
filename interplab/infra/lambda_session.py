"""One bounded Lambda Cloud GPU session: launch -> run a job dir -> retrieve -> terminate.

The host is reached only through its Jupyter HTTPS API (SSH egress is blocked from our sandboxes).
A cloud-init script unpacks the job, installs dependencies with uv and runs the job's commands;
the job writes status.json, which we poll. Termination happens in `finally`, and an independent
`watchdog` process enforces the hard deadline even if the controller dies.

  python -m interplab.infra.lambda_session launch --experimental --allow-launch --types TYPE --job JOBDIR --state STATEDIR \
      --setup "uv pip install ..." --run "python gpu_job.py generate" --run "python gpu_job.py readout" \
      --done-phase ro_done --fetch gen.jsonl --fetch 'readout_part*.npz' [--max-minutes 75] [--upload big_input.jsonl]
  python -m interplab.infra.lambda_session launch ... --adopt   (the instance is already in STATEDIR/receipt.json: launch.py
      start posted it from its own process the moment capacity showed; this runs the rest of the session)
  python -m interplab.infra.lambda_session watchdog --state STATEDIR
  python -m interplab.infra.lambda_session rebuild --state NEWDIR --instance-id ID --hourly-usd 1.99 \
      --launch-requested-unix T0 --deadline-unix T1 [--fetch 'nm_*']   (a fresh container finds a live instance)

The job may read INTERPLAB_DEADLINE_UNIX, the session's hard deadline, exported by the boot script. --upload-binary
sends a binary input as up_<name>.pNN parts plus a manifest written last (interplab/host/nm_orders.py).

Receipts (launch/active/jupyter/terminate times, cost upper bound) go to STATEDIR/receipt.json.
Needs LAMBDA_CLOUD_API. No credentials are sent to the host.
"""
from __future__ import annotations

import argparse
import base64
import copy
import fnmatch
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import re
import shlex
import signal
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from interplab.common import paid

API = "https://cloud.lambda.ai/api/v1"
UA = "interplab/0.1 (+python-urllib)"   # says what this client is; the provider's front end refuses Python's default name
REMOTE = "/home/ubuntu/job"
USER_DATA_LIMIT = 900_000
LAUNCH_GAP_S = 12   # the provider's API documents that /instance-operations/launch takes one request per 12 s; 429 above
# After an accepted terminate, Lambda can list the instance as "terminating" (or keep listing it) for longer than the
# old 6-minute check: a driver once gave up twice and then waited for the watchdog at the hard deadline. Keep
# checking for VERIFY_ACCEPTED_S, backing off from 10 s to 30 s. A terminate never accepted keeps the short check.
VERIFY_ACCEPTED_S = 25 * 60
VERIFY_UNACCEPTED_SLEEPS = [10] * 36


def verify_sleeps(accepted):
    """The waits between termination checks: a schedule, not a wall clock, so a frozen test clock still ends."""
    if not accepted:
        return list(VERIFY_UNACCEPTED_SLEEPS)
    out, step = [], 10
    while sum(out) < VERIFY_ACCEPTED_S:
        out.append(step)
        step = min(30, step + 5)
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def http(method, url, body=None, headers=None, timeout=60, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    h = {"User-Agent": UA, "Accept": "application/json", **(headers or {})}
    if data is not None:
        h["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=timeout) as r:
        payload = r.read()
    return payload if raw else json.loads(payload)


NET_DOWN_MAX_S = 900   # how long the session loop rides out a network outage before it gives the host up


def transient_net_error(e):
    """A network failure that says nothing about the host: a URLError or socket error (proxy refusal, dropped tunnel,
    timeout) or an HTTP 429 / 5xx from the API. Other HTTP errors (401, 404) are real answers and are not retried."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (urllib.error.URLError, OSError, TimeoutError))


def api(method, path, body=None, timeout=60):
    return http(method, API + path, body, {"Authorization": "Bearer " + os.environ["LAMBDA_CLOUD_API"]}, timeout=timeout)


def resolve_ssh_key(api_fn=None):
    """The name of the SSH key a launch request must carry. The provider's API wants one on every launch, although
    this code never uses SSH (the host is reached through Jupyter). In order: ``INTERPLAB_LAMBDA_SSH_KEY``, then
    ``lambda_ssh_key`` in settings.json, then the account's only key, read from the API. With no key on the account,
    or several and none chosen, it stops with a message that says what to do."""
    from interplab.common import settings
    name = settings.lambda_ssh_key()
    if name:
        return name
    try:
        keys = [k.get("name") for k in (api_fn or api)("GET", "/ssh-keys")["data"] if k.get("name")]
    except Exception as e:   # noqa: BLE001  the launch cannot go on without a key name
        raise SystemExit(f"could not read the account's SSH keys ({type(e).__name__}); put the key's name in "
                         "settings.json as \"lambda_ssh_key\" (or set INTERPLAB_LAMBDA_SSH_KEY)") from None
    if len(keys) == 1:
        return keys[0]
    if not keys:
        raise SystemExit("the cloud account has no SSH key: the provider's API needs one on every launch. Add any "
                         "public key on the provider's SSH-keys page, then launch again.")
    raise SystemExit(f"the cloud account has {len(keys)} SSH keys: put the name of the one to use in settings.json as "
                     "\"lambda_ssh_key\" (or set INTERPLAB_LAMBDA_SSH_KEY)")


class Session:
    def __init__(self, state):
        self.state = state
        os.makedirs(state, exist_ok=True)
        self.path = os.path.join(state, "receipt.json")
        self.r = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self._saved = copy.deepcopy(self.r)

    def save(self):
        # Merge only this writer's changes: a watchdog may have recorded termination
        # since the controller last read the receipt.
        changes = {k: v for k, v in self.r.items() if k not in self._saved or self._saved[k] != v}
        self._write(changes, removed=set(self._saved) - set(self.r))

    def _write(self, changes, removed=(), expected_name=None, compute=None):
        """compute(current) -> changes, or None to write nothing; it runs under the lock on the latest receipt."""
        with open(self.path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = json.load(open(self.path)) if os.path.exists(self.path) else {}
            if compute is not None:
                changes = compute(current)
            if changes is None or (expected_name is not None and current.get("name") != expected_name):
                self.r = current
                self._saved = copy.deepcopy(current)
                return False
            if current.get("name") == changes.get("name", current.get("name")):
                changes = dict(changes)
                if current.get("termination_verified"):
                    changes.pop("termination_verified", None)
                if current.get("instance_id") and changes.get("launch_pending"):
                    changes.update(launch_pending=False, launch_unknown=None, billing_unknown=False)
            current.update(changes)
            for k in removed:
                current.pop(k, None)
            fd, tmp = tempfile.mkstemp(prefix="receipt-", suffix=".tmp", dir=self.state)
            try:
                with os.fdopen(fd, "w") as fh:
                    json.dump(current, fh, indent=1)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            self.r = current
            self._saved = copy.deepcopy(current)
            return True

    def update(self, **fields):
        return self._write(fields)

    def discard(self):
        """Remove the receipt and forget it. save() writes only fields that differ from the last read, so once the
        file is gone the remembered copy must go too: otherwise the next attempt's unchanged fields (type,
        hourly_usd, ...) are never written (seen once)."""
        with open(self.path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if os.path.exists(self.path):
                os.remove(self.path)
            self.r, self._saved = {}, {}

    def update_for_attempt(self, name, **fields):
        return self._write(fields, expected_name=name)

    def find(self):
        rows = api("GET", "/instances")["data"]
        return next((i for i in rows if i["id"] == self.r.get("instance_id")), None)

    def latest(self):
        """The receipt on disk now, without touching this writer's copy (another process may have closed it)."""
        return json.load(open(self.path)) if os.path.exists(self.path) else {}

    def closed(self, cur, receipt=None):
        # Listing absence is eventual-consistency evidence, not termination
        # evidence, until this exact ID's termination request was accepted.
        r = self.r if receipt is None else receipt
        return ((cur is not None and cur.get("status") == "terminated") or
                (cur is None and bool(r.get("terminate_accepted"))))

    def record_closed(self, why):
        """Record a verified close once, at the first time any check saw it (first_seen_gone_unix), so a later or
        concurrent check never moves the end time or the cost upper bound later. Termination is recorded even when the
        cost cannot be: a missing receipt field must never leave a closed instance looking open (callers wait on
        termination_verified). A receipt another process (controller, watchdog, a driver's close wait) already closed
        is left as it is."""
        now = time.time()
        self._write(None, compute=lambda cur: None if cur.get("first_seen_gone_unix") is not None
                    else dict(first_seen_gone_unix=now))
        out = {}

        def compute(cur):
            if cur.get("termination_verified"):
                return None
            end = min(float(cur.get("first_seen_gone_unix", now)), now)
            fields = dict(termination_verified=True, terminated_observed_unix=end, terminate_reason=why,
                          termination_unresolved=False, billing_unknown=False)
            try:
                cost = round((end - float(cur["launch_requested_unix"])) / 3600 * float(cur["hourly_usd"]), 4)
                if not math.isfinite(cost):
                    raise ValueError(f"cost not finite: {cost}")
            except (KeyError, TypeError, ValueError) as e:
                out["reason"] = f"{type(e).__name__}: {e}"[:200]
                return dict(fields, cost_upper_bound_usd=None, cost_unknown=True, cost_unknown_reason=out["reason"])
            out["cost"] = cost
            return dict(fields, cost_upper_bound_usd=cost)

        if not self._write(None, compute=compute):
            log("termination already verified elsewhere; receipt kept as it was")
        elif "reason" in out:
            log("WARNING: termination verified but the cost is UNKNOWN: the receipt lacks a usable",
                "launch_requested_unix/hourly_usd", f"({out['reason']}); settle the ledger by hand")
        else:
            log("termination verified; cost upper bound $", out["cost"])

    def verify_closed(self, why):
        """One lookup and no terminate request: record the close if this check sees it. Returns True once termination
        is verified. Never raises: a driver's close wait calls it every few minutes ."""
        try:
            r = self.latest()
            if r.get("termination_verified") or not r.get("instance_id"):
                return bool(r.get("termination_verified"))
            if self.closed(self.find(), r):
                self.record_closed(why)
            return bool(self.latest().get("termination_verified"))
        except Exception as e:
            log("verify error", type(e).__name__, str(e)[:160])
            return False

    def terminate(self, why):
        if not self.r.get("instance_id") or self.r.get("termination_verified"):
            return
        log("terminating", self.r["instance_id"], why)
        for attempt in range(8):
            try:
                if self.closed(self.find()):
                    self.record_closed(why)
                    return
            except Exception as e:
                log("pre-terminate lookup error", type(e).__name__, str(e)[:160])
            try:
                # A known ID can still be absent from the listing just after
                # launch. Attempt cleanup by that ID even if its lookup failed.
                api("POST", "/instance-operations/terminate", {"instance_ids": [self.r["instance_id"]]})
                self.update(terminate_accepted=True,
                            terminate_requested_unix=self.r.get("terminate_requested_unix", time.time()))
                break
            except Exception as e:
                log("terminate error", type(e).__name__, str(e)[:160])
            time.sleep(10 * (attempt + 1))
        seen = None
        for wait in verify_sleeps(bool(self.r.get("terminate_accepted"))):
            try:
                cur = self.find()
                if self.closed(cur):
                    self.record_closed(why)
                    return
                status = "unlisted" if cur is None else cur.get("status")
                if status != seen:
                    log("verify: instance", status)
                    seen = status
                if self.latest().get("termination_verified"):   # another process recorded the close meanwhile
                    self._write(None, compute=lambda cur: None)   # adopt that receipt; write nothing
                    log("termination verified elsewhere")
                    return
            except Exception as e:
                log("verify error", type(e).__name__, str(e)[:160])
            time.sleep(wait)
        self.update(termination_unresolved=True, billing_unknown=True)
        log("WARNING: termination not verified yet")


def jupyter(inst):
    p = urllib.parse.urlsplit(inst.get("jupyter_url") or "")
    if p.scheme != "https" or not inst.get("jupyter_token"):
        return None
    return f"https://{p.netloc}", {"Authorization": "token " + inst["jupyter_token"]}


def jget(j, rel, binary=False, timeout=300):
    fmt = "base64" if binary else "text"
    meta = http("GET", f"{j[0]}/api/contents/job/{urllib.parse.quote(rel)}?content=1&format={fmt}", headers=j[1], timeout=timeout)
    return base64.b64decode(meta["content"]) if binary else meta["content"].encode()


def jput(j, rel, text):
    """Replace a text file in the host's job dir (e.g. patch a later phase's script while an earlier one runs)."""
    return http("PUT", f"{j[0]}/api/contents/job/{urllib.parse.quote(rel)}",
                body={"type": "file", "format": "text", "content": text}, headers=j[1], timeout=120)


def jlist(j, sub=""):
    """File names in the host's job dir, or in its subdirectory ``sub`` (a shared host's slot, interplab/infra/shared_host.py)."""
    where = "job/" + urllib.parse.quote(sub.strip("/")) if sub else "job"
    meta = http("GET", f"{j[0]}/api/contents/{where}?content=1", headers=j[1], timeout=60)
    return [c["name"] for c in meta.get("content", []) if c.get("type") == "file"]


def jput_binary(j, rel, data, timeout=300):
    """Write a new binary file into the host's job dir (Jupyter's base64 format)."""
    return http("PUT", f"{j[0]}/api/contents/job/{urllib.parse.quote(rel)}",
                body={"type": "file", "format": "base64", "content": base64.b64encode(data).decode()},
                headers=j[1], timeout=timeout)


def upload_binary(j, path, chunk_mb=16, retries=4, *, deadline_unix=None, progress=None,
                  expected_bytes=None, expected_sha256=None):
    """Stream the existing parts/manifest protocol, publishing the manifest only after verification.

    Optional pins are checked against the bytes actually sent. ``progress(event)`` runs only after a
    successful part PUT, with name, part, parts_done, bytes_done and total_bytes. A deadline bounds each
    request and retry sleep; the session watchdog still owns the rental's hard termination deadline.
    """
    from interplab.host import nm_orders   # stdlib only
    name = os.path.basename(path)
    chunk_bytes = int(chunk_mb * 2 ** 20)
    if not nm_orders.NAME_SAFE_RE.fullmatch(name) or name in (".", ".."):
        raise ValueError(f"bad upload name {name!r}")
    if chunk_bytes < 1 or retries < 1:
        raise ValueError("chunk size and retries must be positive")
    if expected_bytes is not None and (type(expected_bytes) is not int or expected_bytes < 0):
        raise ValueError("expected_bytes must be a nonnegative integer")
    if expected_sha256 is not None and (not isinstance(expected_sha256, str) or
                                        not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)):
        raise ValueError("expected_sha256 must be a lowercase SHA256")
    if deadline_unix is not None and not math.isfinite(deadline_unix):
        raise ValueError("deadline must be finite")

    def remaining():
        if deadline_unix is None:
            return 300.0
        left = deadline_unix - time.time()
        if left <= 0:
            raise TimeoutError("binary upload deadline reached")
        return left

    def put(part_name, data):
        for attempt in range(retries):
            timeout = min(300.0, remaining())
            try:
                jput_binary(j, part_name, data, timeout=timeout)
                return
            except Exception as e:
                if attempt == retries - 1:
                    raise
                left = remaining()
                delay = 10 * (attempt + 1)
                if deadline_unix is not None and delay >= left:
                    raise TimeoutError("binary upload deadline prevents retry") from e
                log("upload retry", part_name, type(e).__name__, str(e)[:120])
                time.sleep(delay)

    def identity(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    remaining()
    with open(path, "rb") as fh:
        initial = os.fstat(fh.fileno())
        total = initial.st_size
        if expected_bytes is not None and total != expected_bytes:
            raise ValueError("binary upload size differs from expected_bytes")
        whole = hashlib.sha256()
        parts = []
        sent = 0
        while True:
            remaining()
            data = fh.read(chunk_bytes)
            if not data and parts:
                break
            part_name = f"up_{name}.p{len(parts):02d}"
            whole.update(data)
            part = dict(name=part_name, bytes=len(data), sha256=nm_orders.sha256_bytes(data))
            put(part_name, data)
            parts.append(part)
            sent += len(data)
            if progress is not None:
                progress(dict(name=name, part=part_name, parts_done=len(parts), bytes_done=sent,
                              total_bytes=total))
            if not data:
                break
        if identity(initial) != identity(os.fstat(fh.fileno())) or \
                identity(initial) != identity(os.stat(path)) or sent != total:
            raise ValueError("binary upload source changed during transfer")
        digest = whole.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("binary upload SHA256 differs from expected_sha256")
        manifest = dict(schema=nm_orders.UPLOAD_SCHEMA, name=name, bytes=sent, sha256=digest, parts=parts)
        put(f"up_{name}.json", json.dumps(manifest, sort_keys=True).encode())
    remaining()
    log("uploaded (binary)", name, sent, "bytes")


def bundle(job_dir):
    """The job dir as base64 tar.gz text for the boot script; the slow part of building it, so a launch builds it once."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in sorted(os.listdir(job_dir)):
            tar.add(os.path.join(job_dir, name), arcname=name)
    return base64.b64encode(buf.getvalue()).decode()


FS_ROOT = "/lambda/nfs"   # where Lambda mounts an attached filesystem: <FS_ROOT>/<name>; the script also tries /home/ubuntu/<name>
                          # (older images). Unverified until the first boot: see docs/GPU.md
FS_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
READY_PHASES = ("nm_serving", "shared_serving", "fs_ready")   # the first of these in status.json is "first order ready"


def check_fs_name(name):
    if not isinstance(name, str) or not FS_NAME.match(name):
        raise ValueError(f"bad filesystem name {name!r}: letters, digits, '.', '_' and '-' only")
    return name


def boot_script(job_dir, setup, runs, env=None, blob=None, file_system=None):
    """The cloud-init script. Every traced line carries a Unix clock (PS4), and `bt NAME` writes a BOOT_T line at each
    phase boundary; both land in job.log, which every session fetches.
    With ``file_system`` (a name Lambda attached at launch) and the mount present, the HF cache, uv's cache and
    Python builds, and a tar of the venv live on it; with the mount missing or no name it is today's script."""
    blob = bundle(job_dir) if blob is None else blob
    # Commands are shell code; their diagnostic copies must remain literal data.
    run_lines = "\n".join(f"( {cmd} ) || printf '%s\\n' {shlex.quote('RUN FAILED: ' + cmd)}" for cmd in runs)
    if env:   # numbers the job may read, e.g. its hard deadline (INTERPLAB_DEADLINE_UNIX); never a credential
        bad = [k for k, v in env.items() if not (k.isidentifier() and isinstance(v, (int, float)))]
        if bad:
            raise ValueError(f"boot env takes numbers only: {bad}")
        run_lines = "\n".join(f"export {k}={float(v)!r}" for k, v in sorted(env.items())) + "\n" + run_lines
    if file_system:
        mount = f"{FS_ROOT}/{check_fs_name(file_system)}"
        key = hashlib.sha256((setup + "|py3.12").encode()).hexdigest()[:12]   # a new setup string is a new venv tar
        fs_block = f"""MNT=
for d in {mount} /home/ubuntu/{file_system}; do [ -d "$d" ] && MNT=$d && break; done
FS=$MNT/interplab-cache
if [ -n "$MNT" ] && mkdir -p $FS; then
  FS_ON=1
  export HF_HOME=$FS/hf UV_CACHE_DIR=$FS/uv UV_PYTHON_INSTALL_DIR=$FS/python
  bt fs_attached
else
  FS_ON=0
  bt fs_missing
fi
VT=$FS/venv-{key}.tar
"""
        venv_block = """if [ "$FS_ON" = 1 ] && [ -f "$VT" ] && rm -rf /opt/venv && tar -xf "$VT" -C /opt && [ -x /opt/venv/bin/python ]; then
  . /opt/venv/bin/activate
  bt venv_restored
else
  rm -rf /opt/venv
  uv venv -p 3.12 /opt/venv && . /opt/venv/bin/activate
  bt venv_built
fi
"""
        save_block = """if [ "$FS_ON" = 1 ] && [ ! -f "$VT" ]; then
  tar -cf "$VT.tmp" -C /opt venv && mv "$VT.tmp" "$VT" && bt venv_saved
fi
"""
    else:
        fs_block, save_block = "FS_ON=0\n", ""
        venv_block = "uv venv -p 3.12 /opt/venv && . /opt/venv/bin/activate\n"
    return f"""#!/bin/bash
mkdir -p {REMOTE} && cd {REMOTE}
exec >>{REMOTE}/job.log 2>&1
export PS4='+ [$(date +%s)] '
set -x
bt() {{ echo "BOOT_T $1 $(date +%s.%N)"; }}
bt cloud_init_start
printf '{{"phase":"boot","booting_unix":%s}}\\n' "$(date +%s)" > status.json
echo '{blob}' | base64 -d | tar -xz
chown -R ubuntu:ubuntu {REMOTE}
bt job_unpacked
export HOME=/root
nvidia-smi
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
bt uv_installed
{fs_block}{venv_block}bt venv_done
echo '{{"phase":"setup"}}' > status.json
( set +x; while true; do echo "BOOT_T hf_bytes $(date +%s) $(du -sb "${{HF_HOME:-/root/.cache/huggingface}}" 2>/dev/null | cut -f1)"; sleep 10; done ) &
BT_SAMPLER=$!
bt setup_start
{setup}
bt setup_done
kill $BT_SAMPLER 2>/dev/null
{save_block}{run_lines}
chmod -R a+rX {REMOTE}
"""


def candidates(data, types, regions=None):
    """(type, region, hourly_usd) to try, in the order of `types`: every listed type that shows capacity, and each
    type's regions with the preferred `regions` first. `data` is GET /instance-types' "data"."""
    out = []
    for t in types:
        info = data.get(t) or {}
        have = [r["name"] if isinstance(r, dict) else r for r in info.get("regions_with_capacity_available") or []]
        if regions:   # preferred regions first (e.g. after a host with stalled downloads)
            have = [r for r in regions if r in have] + [r for r in have if r not in regions]
        cents = (info.get("instance_type") or {}).get("price_cents_per_hour")
        out += [(t, r, cents / 100 if cents is not None else None) for r in have]
    return out


class LaunchUnknown(SystemExit):
    """A launch request failed in a way that does not say whether an instance exists, and no lookup could tell."""


class LaunchTiming:
    """Local API-call timing, independent of receipts that a refusal deletes.

    API-call entry is not a wire-send timestamp: serialization and HTTP work
    still happen inside api(). Monotonic differences measure local intervals;
    wall times permit correlation with provider logs. Best-effort telemetry
    must never change launch ownership or cleanup behavior.
    """

    def __init__(self, state, now=None, monotonic=None):
        from interplab.common.telemetry import _write
        self.path = os.path.join(state, "launch_timing.jsonl")
        self.write = _write
        self.now, self.monotonic = now or time.time, monotonic or time.monotonic
        self.observation_seq, self.observed = 0, None

    def mark(self):
        return dict(unix_seconds=self.now(), monotonic_seconds=self.monotonic())

    def emit(self, event, *, stamp=None, **fields):
        try:
            self.write(self.path, dict(v=1, event=event, pid=os.getpid(),
                observation_seq=self.observation_seq, **(stamp or self.mark()), **fields))
        except Exception:
            pass

    def observe(self, candidate_count):
        self.observation_seq += 1
        self.observed = self.mark()
        self.emit("capacity_observed", stamp=self.observed, candidate_count=candidate_count)


class Launcher:
    """Everything a launch needs, built before the capacity wait: the state check, the job bundle and its size check.
    try_launch(data) then goes straight to the POST, in this process, when a capacity listing shows a type.

    Every listed type and region with capacity is tried in one pass, in the order given. A refusal moves to the next;
    a 429 ends the pass (the launch endpoint takes one request per LAUNCH_GAP_S). A request that fails without an HTTP
    answer (a timeout, a dropped connection) may still have launched: the instance is looked up by its unique name and
    adopted if found; any unresolved lookup stops with LaunchUnknown rather than risk a second instance.
    The receipt is written before each POST. An empty listing after an uncertain
    response is not proof of refusal; the independent watchdog keeps reconciling it."""

    def __init__(self, state, job, setup, runs, max_minutes, types, regions=None, ssh_key=None, log=log,
                 sleep=None, now=None, max_hourly_usd=None, before_post=None, file_systems=(), fs_region=None):
        self.s = Session(state)
        if self.s.r.get("launch_pending") or self.s.r.get("launch_unknown") or (
                self.s.r.get("instance_id") and not self.s.r.get("termination_verified")):
            raise SystemExit("state dir already holds an open instance; resume or terminate it first")
        if max_hourly_usd is not None and (not math.isfinite(float(max_hourly_usd)) or float(max_hourly_usd) <= 0):
            raise ValueError("max_hourly_usd must be finite and positive")
        self.max_hourly_usd = float(max_hourly_usd) if max_hourly_usd is not None else None
        self.before_post = before_post
        self.setup, self.runs, self.max_minutes = setup, list(runs), float(max_minutes)
        self.types, self.regions, self.ssh_key = list(types), regions, ssh_key
        # A filesystem is region-locked and can only be attached at launch: with one, launch there and nowhere else.
        self.file_systems = [check_fs_name(n) for n in file_systems or ()]
        if len(self.file_systems) > 1:
            raise ValueError("one filesystem per instance: the boot script mounts one cache")
        if self.file_systems and not fs_region:
            raise ValueError("a filesystem needs its region (fs_region): it cannot be attached in another one")
        self.fs_region = fs_region if self.file_systems else None
        self.log, self.sleep, self.now = log, sleep or time.sleep, now or time.time
        self.timing = LaunchTiming(state, now=self.now)
        self.blob = bundle(job)
        self.next_post = 0.0
        if len(self.user_data(self.now() + 10 * 365 * 86400).encode()) > USER_DATA_LIMIT:
            raise SystemExit("job bundle too large for user_data; trim the job dir")


    def key_name(self):
        """The SSH key name for the launch request, resolved once (``resolve_ssh_key``)."""
        if not self.ssh_key:
            self.ssh_key = resolve_ssh_key()
        return self.ssh_key

    def user_data(self, deadline):
        # the job may read the deadline (a job can stop at its margin before it)
        return boot_script(None, self.setup, self.runs, env={"INTERPLAB_DEADLINE_UNIX": round(deadline, 1)}, blob=self.blob,
                           file_system=self.file_systems[0] if self.file_systems else None)

    def find_by_name(self, name, tries=3, wait_s=5):
        """The instance launched under `name`, None if the account has none, or "unknown" if no listing answered."""
        answered = False
        for i in range(tries):
            try:
                rows = api("GET", "/instances")["data"]
                answered = True
                hits = [x for x in rows if x.get("name") == name]
                if len(hits) > 1:
                    return "unknown"
                if hits:
                    return hits[0]
            except Exception as e:
                self.log("instance lookup failed", type(e).__name__, str(e)[:120])
            if i < tries - 1:
                self.sleep(wait_s)
        return None if answered else "unknown"

    def try_launch(self, data):
        """POST a launch for the first candidate that takes it; True once an instance id is in the receipt."""
        latest = Session(self.s.state).r
        if latest.get("launch_pending") or latest.get("launch_unknown"):
            raise LaunchUnknown("the prior launch remains unresolved; no second POST is allowed")
        if latest.get("instance_id") and not latest.get("termination_verified"):
            raise SystemExit("the session already has an open instance")
        cands = candidates(data, self.types, self.regions)
        if self.fs_region:
            cands = [c for c in cands if c[1] == self.fs_region]
        if not cands:
            return False
        if self.now() < self.next_post:
            self.log(f"launch endpoint busy (one request per {LAUNCH_GAP_S} s); next try in "
                     f"{self.next_post - self.now():.0f} s")
            return False
        s = self.s
        for t, region, hourly in cands:
            if hourly is None or not math.isfinite(hourly) or hourly <= 0 or (
                    self.max_hourly_usd is not None and hourly > self.max_hourly_usd):
                self.log(f"skipped {t}: its price ({hourly} USD/h) is missing, invalid or above the limit this launch "
                         f"was costed at ({self.max_hourly_usd} USD/h); update the spec's price if the provider raised it")
                continue
            name = "interplab-" + time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
            t_req = self.now()
            deadline = t_req + self.max_minutes * 60
            ud = self.user_data(deadline)
            s.r = dict(name=name, type=t, region=region, hourly_usd=hourly, launch_requested_unix=t_req,
                       deadline_unix=deadline, termination_verified=False, launch_pending=True, billing_unknown=True)
            s.save()
            if self.before_post is not None:
                try:
                    self.before_post()
                except BaseException:
                    s.update(launch_pending=False, billing_unknown=False, launch_error="pre-POST guard refused")
                    raise
            attempt = dict(name=name, instance_type=t, region=region, hourly_usd=hourly)
            # Preserve a pre-call marker even if the process dies in the API.
            # The result event records the more precise mark immediately below.
            self.timing.emit("post_call_prepared", **attempt)
            entered = self.timing.mark()
            dispatch_seconds = (None if self.timing.observed is None else
                                entered["monotonic_seconds"] - self.timing.observed["monotonic_seconds"])
            returned = False
            try:
                out = api("POST", "/instance-operations/launch", dict(region_name=region, instance_type_name=t,
                          ssh_key_names=[self.key_name()], file_system_names=list(self.file_systems), name=name, user_data=ud))
                returned = True
                self.timing.emit("post_call_returned", **attempt, api_call_enter=entered,
                    dispatch_seconds=dispatch_seconds,
                    api_seconds=self.timing.monotonic() - entered["monotonic_seconds"])
                iid = (out.get("data") or out)["instance_ids"][0]
                if not isinstance(iid, str) or not iid:
                    raise ValueError("launch response lacks a valid instance id")
            except urllib.error.HTTPError as e:
                self.timing.emit("post_http_error", **attempt, api_call_enter=entered,
                    dispatch_seconds=dispatch_seconds, http_status=e.code,
                    api_seconds=self.timing.monotonic() - entered["monotonic_seconds"])
                self.log("launch HTTP response", t, region, e.code, e.read()[:200])
                if e.code in {400, 401, 403, 404, 409, 422, 429}:
                    s.update(launch_pending=False, billing_unknown=False)
                    if e.code == 429:
                        self.next_post = self.now() + LAUNCH_GAP_S
                        break
                    continue
                iid = self.resolve_uncertain(name, e)
            except Exception as e:   # no HTTP answer: the launch may have gone through
                self.timing.emit("response_invalid" if returned else "post_call_exception", **attempt,
                    api_call_enter=entered, dispatch_seconds=dispatch_seconds, error_type=type(e).__name__,
                    api_seconds=self.timing.monotonic() - entered["monotonic_seconds"])
                iid = self.resolve_uncertain(name, e)
            # type and hourly_usd again beside the id: the cost controller and record_closed need them
            s.update_for_attempt(name, instance_id=iid, type=t, region=region, hourly_usd=hourly, launch_pending=False,
                                 launch_unknown=None, billing_unknown=False)
            self.log("launched", t, region, iid, f"${hourly}/h")
            return True
        s.discard()   # nothing launched, so no instance exists; leave no stale receipt and no stale memory of it
        return False

    def resolve_uncertain(self, name, error):
        self.log("launch outcome uncertain", name, type(error).__name__, "; looking it up by name")
        hit = self.find_by_name(name)
        if isinstance(hit, dict) and hit.get("id"):
            return hit["id"]
        self.s.update_for_attempt(name, launch_unknown=f"{type(error).__name__}: {str(error)[:200]}",
                                  launch_pending=True, billing_unknown=True)
        raise LaunchUnknown(f"launch {name} may exist; watchdog reconciliation must resolve it before another launch")


def launch(args):
    if getattr(args, "adopt", False):   # launch.py start already posted the launch; run the rest of the session
        s = Session(args.state)
        if not s.r.get("instance_id") or s.r.get("termination_verified"):
            raise SystemExit("--adopt needs a receipt with an open instance")
        log("adopted", s.r.get("type"), s.r.get("region"), s.r["instance_id"], f"${s.r.get('hourly_usd')}/h")
        missing = [k for k in ("type", "region", "hourly_usd") if s.r.get(k) is None]
        if missing:   # run anyway (run_session terminates in `finally`), but no cost cap or receipt cost is possible
            log("WARNING: adopted receipt lacks", ", ".join(missing), "; the cost controller cannot start")
        return run_session(s, args)
    paid.require(getattr(args, "experimental", False))     # first: before any ledger read or network call
    if not getattr(args, "allow_launch", False):
        raise SystemExit("refused: a paid launch needs --allow-launch (only the session that holds the user's approval "
                         "and the ledger reservation launches). This command checks no ledger and no instance limit: "
                         "launch a study with `python -m interplab.exp run` instead")
    if not getattr(args, "types", None):
        raise SystemExit("refused: --types is required. There is no default instance type, so a launch never takes a "
                         "type, and a price, that nobody named")
    from interplab.infra import gpu_session      # the same key check the core launcher runs, before any API call
    leaks = gpu_session.launch_key_problems(
        args.job, [("--setup", args.setup)] + [("--run", r) for r in args.run or []],
        [os.path.abspath(u) for u in list(getattr(args, "upload", None) or []) + list(getattr(args, "upload_binary", None) or [])])
    if leaks:
        raise SystemExit("refused: this launch would send a key, or a file that could not be checked, to the host ("
                         + "; ".join(leaks[:6]) + "). " + gpu_session.KEY_REFUSAL)
    fs = getattr(args, "file_system", None)
    L = Launcher(args.state, args.job, args.setup, args.run, args.max_minutes, args.types, args.regions, args.ssh_key,
                 max_hourly_usd=getattr(args, "max_hourly_usd", None), file_systems=[fs] if fs else (),
                 fs_region=getattr(args, "fs_region", None))
    types = api("GET", "/instance-types")["data"]
    if not [c for c in candidates(types, args.types, args.regions) if not fs or c[1] == args.fs_region]:
        raise SystemExit("no preferred instance type has capacity right now")
    if not L.try_launch(types):
        L.s.r["launch_error"] = "all regions refused"
        L.s.save()
        raise SystemExit("launch failed")
    return run_session(L.s, args)


def run_session(s, args):
    """Watch a launched instance: Jupyter, uploads, phases, retrieval; terminate in `finally`."""
    done = False
    try:
        j, phase = None, None
        net_down_since = None
        while time.time() < s.r["deadline_unix"] - 240:
            try:
                inst = s.find()
                net_down_since = None
            except Exception as e:
                if not transient_net_error(e):
                    raise
                # A proxy refusal or a dropped tunnel is not a lost host: a booted host was once lost to one 403.
                net_down_since = net_down_since or time.time()
                if time.time() - net_down_since > NET_DOWN_MAX_S:
                    raise
                log("listing error (retrying)", type(e).__name__, str(e)[:120])
                time.sleep(20)
                continue
            if inst is None:
                raise RuntimeError("instance vanished")
            if inst["status"] != "active" and "booting_unix" not in s.r:
                s.r["booting_unix"] = time.time(); s.save(); log("status", inst["status"])   # first sighting before active
            if inst["status"] == "active" and "active_unix" not in s.r:
                s.r["active_unix"] = time.time(); s.save(); log("active")
            if inst["status"] == "active" and j is None:
                cand = jupyter(inst)
                if cand:
                    try:
                        http("GET", cand[0] + "/api/contents", headers=cand[1], timeout=30)
                        j = cand
                        s.r["jupyter_unix"] = time.time(); s.save(); log("jupyter reachable")
                        for up in args.upload:   # inputs too large for user_data (the job waits for them)
                            for attempt in range(4):
                                try:
                                    jput(j, os.path.basename(up), open(up).read())
                                    log("uploaded", os.path.basename(up), os.path.getsize(up), "bytes")
                                    break
                                except Exception as e:
                                    log("upload retry", os.path.basename(up), type(e).__name__, str(e)[:120])
                                    time.sleep(10 * (attempt + 1))
                        for up in getattr(args, "upload_binary", None) or []:   # binary inputs: parts + manifest
                            try:
                                upload_binary(j, up)
                            except Exception as e:
                                log("binary upload failed", os.path.basename(up), type(e).__name__, str(e)[:120])
                    except Exception as e:
                        log("jupyter not ready", type(e).__name__)
                elif time.time() - s.r.get("active_unix", time.time()) > args.endpoint_wait:
                    raise RuntimeError("no Jupyter endpoint within the allowed wait")
            if j is not None:
                try:
                    st = json.loads(jget(j, "status.json"))
                    if st.get("phase") != phase:
                        phase = st.get("phase")
                        s.r.setdefault("phases", []).append([phase, time.time()])
                        if phase in READY_PHASES and "first_ready_unix" not in s.r:
                            s.r["first_ready_unix"] = time.time()   # first order can be sent
                        s.save()
                        log("phase", phase, {k: v for k, v in st.items() if k not in ("phase", "traceback", "t")})
                        if st.get("traceback"):
                            log(st["traceback"][-1500:])
                    elif "done" in st and st.get("done") != s.r.get("_last_done"):
                        s.r["_last_done"] = st["done"]; log("progress", st.get("done"), "/", st.get("n"))
                    if phase == args.done_phase or phase in args.fail_phase or (phase and phase.endswith("_error") and args.stop_on_error):
                        break
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        log("jupyter http", e.code)
                except Exception as e:
                    log("poll error", type(e).__name__, str(e)[:120])
            time.sleep(20)
        if j is not None:
            out_dir = os.path.join(args.state, "out")
            os.makedirs(out_dir, exist_ok=True)
            names = jlist(j)
            wanted = [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in args.fetch + ["status.json", "job.log"])]
            retrieve_final(j, wanted, out_dir, os.path.join(args.state, "early"), log)
            s.r["retrieved"] = wanted; s.r["final_phase"] = phase; s.save()
            done = phase == args.done_phase
    finally:
        s.terminate("completed" if done else "stopped_early")


def is_taken(early_dir, name):
    """True when ``early/<name>`` is an empty file: the pool took that result into its own results/ and left a marker
    (``gpu_pool.take_early``), so neither the side fetcher nor the final retrieval fetches it again ."""
    p = os.path.join(early_dir, name)
    try:
        return os.path.isfile(p) and os.path.getsize(p) == 0
    except OSError:
        return False


def retrieve_final(j, wanted, out_dir, early_dir, log=print, jget_fn=None, min_free_gb=None):
    """The end-of-run retrieval: each name of ``wanted`` into ``out_dir`` through a temporary name, except names the pool
    took (``is_taken``), and none once free disk is under ``min_free_gb`` (default ``hf_sync.fetch_free_gb()``: ``$INTERPLAB_MIN_FREE_GB`` or 1)."""
    jget_fn = jget_fn or jget
    from interplab.exp import hf_sync
    min_free = hf_sync.fetch_free_gb() if min_free_gb is None else float(min_free_gb)
    got = []
    for n in wanted:
        try:
            if is_taken(early_dir, n):
                continue
            if shutil.disk_usage(out_dir).free < min_free * 1e9:
                log("retrieve skipped (disk low)", n)
                continue
            data = jget_fn(j, n, binary=not n.endswith((".json", ".jsonl", ".log", ".txt")))
            tmp = os.path.join(out_dir, f".{n}.tmp")
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, os.path.join(out_dir, n))
            log("retrieved", n, len(data), "bytes")
            got.append(n)
        except Exception as e:
            log("retrieve failed", n, type(e).__name__, str(e)[:120])
    return got


def rebuild(args):
    """A minimal session dir for a live instance found from a fresh container that has no local receipt
    (see docs/GPU.md). The fields come from the plan's records (the plan notes, the ledger row); the instance
    must exist and not be terminated. Afterwards attach a controller and start the watchdog as after a restart."""
    s = Session(args.state)
    if os.path.exists(s.path):
        raise SystemExit("state dir already holds a receipt; rebuild only into a fresh dir")
    if args.hourly_usd <= 0 or args.deadline_unix <= args.launch_requested_unix:
        raise SystemExit("need hourly_usd > 0 and deadline_unix after launch_requested_unix")
    inst = next((i for i in api("GET", "/instances")["data"] if i["id"] == args.instance_id), None)
    if inst is None or inst.get("status") in ("terminated", "terminating"):
        raise SystemExit(f"instance {args.instance_id} is not live; nothing to attach")
    s.r = dict(instance_id=args.instance_id, hourly_usd=args.hourly_usd, launch_requested_unix=args.launch_requested_unix,
               deadline_unix=args.deadline_unix, termination_verified=False, rebuilt_unix=time.time(),
               rebuilt_from=args.source, name=inst.get("name"), type=(inst.get("instance_type") or {}).get("name"),
               region=(inst.get("region") or {}).get("name"))
    s.save()
    with open(os.path.join(args.state, "fetch_extra.json"), "w") as fh:
        json.dump(args.fetch, fh)
    log("rebuilt", args.state, "for", args.instance_id, "deadline in", round((args.deadline_unix - time.time()) / 60, 1), "min")


def watchdog(args):
    s = Session(args.state)
    if getattr(args, "ready_file", None):
        tmp = args.ready_file + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(pid=os.getpid(), ready=True), fh)
        os.replace(tmp, args.ready_file)
    while True:
        s = Session(args.state)
        if s.r.get("termination_verified") or (s.r.get("launch_error") and not s.r.get("launch_pending")):
            log("watchdog: closed")
            return
        if s.r.get("launch_pending") and not s.r.get("instance_id"):
            name = s.r.get("name")
            try:
                hits = [i for i in api("GET", "/instances")["data"] if name and i.get("name") == name]
                if len(hits) == 1 and hits[0].get("id"):
                    s.update_for_attempt(name, instance_id=hits[0]["id"], launch_pending=False,
                                         launch_unknown=None, billing_unknown=False)
                else:
                    s.update_for_attempt(name, billing_unknown=True)
            except Exception as e:
                log("watchdog reconciliation failed", type(e).__name__)
            s = Session(args.state)
        if s.r.get("instance_id") and time.time() >= s.r["deadline_unix"]:
            s.terminate("watchdog_hard_deadline")
            if s.r.get("termination_verified"):
                return
        time.sleep(20)


def main():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit("SIGTERM")))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("launch")
    a.add_argument("--job", required=True)
    a.add_argument("--state", required=True)
    a.add_argument("--setup", required=True)
    a.add_argument("--run", action="append", required=True)
    a.add_argument("--done-phase", required=True)
    a.add_argument("--fetch", action="append", default=[])
    a.add_argument("--fail-phase", action="append", default=[], help="phase that ends the session early")
    a.add_argument("--upload", action="append", default=[], help="local text file PUT into the job dir once Jupyter is reachable")
    a.add_argument("--upload-binary", action="append", default=[],
                   help="local binary file sent as up_<name>.pNN parts plus up_<name>.json once Jupyter is reachable")
    a.add_argument("--types", nargs="+", default=None,
                   help="instance types to try, in order. Required for a launch (not with --adopt): there is no "
                        "default, so a launch never takes a type, and a price, that nobody named")
    paid.add_flag(a)
    a.add_argument("--allow-launch", action="store_true",
                   help="required for a launch (not with --adopt): the user approved this spend in this session")
    a.add_argument("--regions", nargs="+", default=None, help="preferred regions, tried first")
    a.add_argument("--max-minutes", type=float, default=75)
    a.add_argument("--max-hourly-usd", type=float)
    a.add_argument("--endpoint-wait", type=float, default=900)
    a.add_argument("--ssh-key", default=None, help="name of the account's SSH key (default: settings.json, else the "
                                                    "account's only key)")
    a.add_argument("--file-system", default=None, help="name of a Lambda filesystem to attach at launch (needs --fs-region)")
    a.add_argument("--fs-region", default=None, help="the filesystem's region; the launch is tried there only")
    a.add_argument("--stop-on-error", action="store_true")
    a.add_argument("--adopt", action="store_true", help="the receipt already holds the launched instance (launch.py start)")
    w = sub.add_parser("watchdog")
    w.add_argument("--state", required=True)
    w.add_argument("--ready-file", help="write PID readiness before watching receipts")
    r = sub.add_parser("rebuild", help="a session dir for a live instance, from the plan's records (fresh container)")
    r.add_argument("--state", required=True)
    r.add_argument("--instance-id", required=True)
    r.add_argument("--hourly-usd", type=float, required=True)
    r.add_argument("--launch-requested-unix", type=float, required=True)
    r.add_argument("--deadline-unix", type=float, required=True)
    r.add_argument("--fetch", action="append", default=[], help="the step's extra fetch patterns, e.g. 'nm_*'")
    r.add_argument("--source", default="", help="where the fields came from, e.g. 'plan notes, ledger row'")
    args = ap.parse_args()
    {"launch": launch, "watchdog": watchdog, "rebuild": rebuild}[args.cmd](args)


if __name__ == "__main__":
    main()
