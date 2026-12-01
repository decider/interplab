"""Keep a study's results off the container disk: upload finished units to the private HF dataset while the run goes on.

In one past run, 52 units of about 52 MB of npz each filled the container disk mid-run. ``run --hf-sync PREFIX`` uploads
finished unit results in the background and then deletes the local npz of units whose upload was verified (unless
``--keep-local`` is given). ``RawStore.capture`` fetches an evicted file back on demand (sha256 checked) into a bounded
cache (``fetch_cached``), so ``Study.load`` still works and a loop over every capture never refills the disk.

- One batch goes up after each wave and after every ``--hf-sync-every`` (default 20) finished units: every file in
  ``results/<unit_id>/`` not yet uploaded (or changed since), to ``<PREFIX>/results/<unit_id>/<file>``, in one commit.
- The batch is verified: each file must be listed in the repo with the local size before it counts as uploaded.
- ``<raw>/hf_sync.json`` is the manifest: repo, prefix and, per file, sha256, size, upload time, commit, ``verified`` and
  ``evicted``. A file is evicted only after it is verified and the manifest holding its sha256 is written.
- Uploads run in their own thread; the result handler only records the unit id. A failed upload is logged (never the
  token), counted in the manifest and retried every ``retry_s``; it never stops the run. ``close`` waits a bounded time.
- Json files are never evicted (health checks and analysis read them); only non-json files are.
- ``python -m interplab.exp hf-sync SPEC --hf-sync PREFIX`` uploads what a run left pending (a crash, a failed batch).

HF_TOKEN comes from the environment and is never printed. Tests pass an ``io`` object (``upload``, ``list``,
``download``) in place of ``HfStoreIO``.
"""
from __future__ import annotations

import os
import shutil
import threading
import time

from interplab.common import io as cio
from interplab.host import nm_orders

MANIFEST = "hf_sync.json"
DISK_MARGIN_GB = 2.0
DEFAULT_EVERY = 20


class HfStoreIO:
    """The real HF calls (``interplab/infra/hf_store.py``); imported late so a CPU run without HF never needs the library."""

    def upload(self, pairs, message):
        from interplab.infra import hf_store
        return hf_store.upload_pairs(pairs, message)

    def list(self, prefix):
        from interplab.infra import hf_store
        return hf_store.list_paths(prefix)

    def download(self, path_in_repo, dest):
        from interplab.infra import hf_store
        return hf_store.download_path(path_in_repo, dest)


def manifest_path(raw_root):
    return os.path.join(raw_root, MANIFEST)


def read_manifest(raw_root):
    return cio.read_json(manifest_path(raw_root), default=None, missing_ok=True)


def is_big(name):
    return not name.endswith(".json")


def _redact(text):
    tok = os.environ.get("HF_TOKEN")
    text = str(text)
    return text.replace(tok, "<token>") if tok else text


CACHE_DIR = ".hf_cache"
CACHE_MB_DEFAULT = 512.0
GUARD_FREE_GB = 3.0
FETCH_FREE_GB = 1.0      # a fetch waits for eviction when the disk has less free than this; the one copy of the default


def fetch_free_gb():
    """The free-disk guard in GB: ``$INTERPLAB_MIN_FREE_GB`` when set, else ``FETCH_FREE_GB``. ``launch.fetch``,
    ``lambda_session.retrieve_final`` and ``ensure_free`` all read it here."""
    return float(os.environ.get("INTERPLAB_MIN_FREE_GB") or FETCH_FREE_GB)
TEMP_SUFFIXES = (".part", ".hfpart", ".tmp")


def is_temp(name):
    """A file still being written: ends in a temp suffix, or has one before a writer's tag (``x.npz.tmp.2605``)."""
    base = os.path.basename(name)
    return base.endswith(TEMP_SUFFIXES) or any(s + "." in base for s in TEMP_SUFFIXES)


def cache_mb(default=None):
    """The read cache bound in MB: ``$INTERPLAB_EXP_CAPTURE_MB`` (``--capture-mb``), else the default 512."""
    v = os.environ.get("INTERPLAB_EXP_CAPTURE_MB")
    return float(v) if v not in (None, "") else (CACHE_MB_DEFAULT if default is None else float(default))


def cache_path(raw_root, rel):
    return os.path.join(raw_root, CACHE_DIR, rel)


def cache_bytes(raw_root):
    """Bytes held by the read cache right now."""
    tot = 0
    for d, _, fs in os.walk(os.path.join(raw_root, CACHE_DIR)):
        tot += sum(os.path.getsize(os.path.join(d, f)) for f in fs if os.path.exists(os.path.join(d, f)))
    return tot


STALE_SCRATCH_S = 3600.0


def _quiet(folder):
    """True when nothing under ``folder`` changed for the stale window (a live download keeps writing)."""
    newest = 0.0
    for d, _, fs in os.walk(folder):
        for f in fs:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(d, f)))
            except OSError:
                pass
    return time.time() - newest > STALE_SCRATCH_S


def trim_cache(raw_root, budget_mb, keep=None):
    """Delete the least recently used cached files until the cache fits ``budget_mb`` (0 empties it). ``keep`` is a
    path that is never dropped (the file being read). Stale partial files from a killed fetch always go."""
    files = []
    for d, sub, fs in os.walk(os.path.join(raw_root, CACHE_DIR)):
        for s in [s for s in sub if s.startswith(".hfdl-")]:   # a download in flight (hf_store.download_path)
            sub.remove(s)
            sp = os.path.join(d, s)
            if time.time() - os.path.getmtime(sp) > STALE_SCRATCH_S and _quiet(sp):   # left by a killed fetch
                shutil.rmtree(sp, ignore_errors=True)
        for f in fs:
            p = os.path.join(d, f)
            if is_temp(f):
                os.remove(p)
            else:
                files.append((os.path.getmtime(p), p, os.path.getsize(p)))
    files.sort()
    total, limit = sum(f[2] for f in files), budget_mb * 1e6
    for _, p, size in files:
        if total <= limit:
            break
        if p == keep:
            continue
        os.remove(p)
        total -= size


def fetch_cached(raw_root, rel, io=None, budget_mb=None):
    """The path of ``rel`` (e.g. ``results/w000_u0001/w000-u0001.npz``) for reading, or None when neither the disk nor
    the manifest has it. A local file wins and costs no network. An evicted file is fetched into
    ``<raw>/.hf_cache/<rel>`` (sha256 checked against the manifest), never into ``results/``, so the manifest's
    ``evicted`` flag stays true and a loop over every capture holds at most ``budget_mb`` (default 512, or
    ``$INTERPLAB_EXP_CAPTURE_MB``) of fetched files. A mismatch raises and leaves nothing behind."""
    local = os.path.join(raw_root, rel)
    if os.path.exists(local):
        return local
    m = read_manifest(raw_root)
    ent = ((m or {}).get("files") or {}).get(rel)
    if not ent:
        return None
    budget = cache_mb() if budget_mb is None else float(budget_mb)
    dest = cache_path(raw_root, rel)
    if os.path.exists(dest):
        if os.path.getsize(dest) == ent.get("size", os.path.getsize(dest)) and nm_orders.sha256_file(dest) == ent["sha256"]:
            os.utime(dest)                    # most recently used
            return dest
        os.remove(dest)
    io = io or HfStoreIO()
    tmp = dest + ".hfpart"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        io.download(f"{m['prefix']}/{rel}", tmp)
        got = nm_orders.sha256_file(tmp)
        if got != ent["sha256"]:
            raise RuntimeError(f"{rel}: sha256 {got[:12]} from HF differs from the manifest's {ent['sha256'][:12]}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    trim_cache(raw_root, budget, keep=dest)
    return dest


def release_cached(raw_root, path, budget_mb=None):
    """After a read: trim the cache to its bound (the file just read stays only while it fits)."""
    if path and os.path.abspath(path).startswith(os.path.join(os.path.abspath(raw_root), CACHE_DIR) + os.sep):
        trim_cache(raw_root, cache_mb() if budget_mb is None else budget_mb)


# ------------------------------------------------------------------------------------------------ manifest repair
def reconcile(raw_root, log=None):
    """Make every manifest ``evicted`` flag equal "the file is not present locally". Returns the number fixed."""
    m = read_manifest(raw_root)
    if not m:
        return 0
    fixed = 0
    for rel, ent in m.get("files", {}).items():
        gone = not os.path.exists(os.path.join(raw_root, rel))
        if bool(ent.get("evicted")) != gone:
            ent["evicted"] = gone
            fixed += 1
    if fixed:
        cio.write_json(manifest_path(raw_root), m)
        if log:
            log(f"hf-sync: reconcile fixed {fixed} stale evicted flag(s)")
    return fixed


def evict_now(raw_root, log=print):
    """Delete every local non-json file whose size and sha256 match a VERIFIED manifest entry, then reconcile the flags.
    Unverified, unlisted or changed files stay. Returns dict(evicted, bytes_freed, kept_changed, flags_fixed)."""
    m = read_manifest(raw_root)
    out = dict(evicted=0, bytes_freed=0, kept_changed=0, flags_fixed=0)
    if not m:
        log("hf-sync: no manifest, nothing to evict")
        return out
    for rel, ent in sorted(m.get("files", {}).items()):
        path = os.path.join(raw_root, rel)
        if not (ent.get("verified") and is_big(rel) and os.path.exists(path)):
            continue
        if os.path.getsize(path) != ent["size"] or nm_orders.sha256_file(path) != ent["sha256"]:
            out["kept_changed"] += 1
            continue
        os.remove(path)
        out["evicted"] += 1
        out["bytes_freed"] += ent["size"]
    out["flags_fixed"] = reconcile(raw_root)
    trim_cache(raw_root, 0)
    log(f"hf-sync: evict-now removed {out['evicted']} file(s), {out['bytes_freed'] / 1e6:.0f} MB freed, "
        f"{out['kept_changed']} changed file(s) kept, {out['flags_fixed']} flag(s) fixed")
    return out


def evicted_ok(raw_root, rel, size, sha256):
    """True when the manifest holds ``rel`` as uploaded and verified with this size and sha256 (so a local copy that
    hf-sync evicted needs no second download to pass an index check). The file may be local or gone."""
    ent = ((read_manifest(raw_root) or {}).get("files") or {}).get(rel)
    return bool(ent and ent.get("verified") and ent.get("size") == size and ent.get("sha256") == sha256)


class DiskLow(RuntimeError):
    """Free disk stayed under the guard after eviction; fetching more would fill the disk."""


def ensure_free(raw_root, min_free_gb=None, *, wait_s=600.0, poll_s=5.0, log=print, sleep=time.sleep, now=time.time,
                free=None):
    """Disk guard before a fetch: when free space on ``raw_root``'s disk is under ``min_free_gb`` (default
    ``$INTERPLAB_MIN_FREE_GB`` or ``FETCH_FREE_GB``), evict every verified npz (``evict_now``) and, if still low, wait up to
    ``wait_s`` for a background upload to free more. Raises ``DiskLow`` after that: a fetch never fills the disk (once a full disk
    kept the controller from writing the host's stop file). Returns the free bytes."""
    gb = fetch_free_gb() if min_free_gb is None else float(min_free_gb)
    free = free or (lambda: free_bytes(raw_root))
    if free() >= gb * 1e9:
        return free()
    log(f"hf-sync: free disk {free() / 1e9:.1f} GB is under {gb:g} GB; evicting verified files before the next fetch")
    evict_now(raw_root, log=log)
    end = now() + wait_s
    while free() < gb * 1e9:
        if now() >= end:
            raise DiskLow(f"free disk {free() / 1e9:.1f} GB stayed under {gb:g} GB after eviction and {wait_s:.0f} s; "
                          f"not fetching more (run `hf-sync --evict-now` or free space)")
        sleep(poll_s)
        evict_now(raw_root, log=lambda *a: None)
    return free()


# ------------------------------------------------------------------------------------------------ read guard
def evicted_bytes(raw_root, uids=None):
    """Bytes a whole-store read would fetch: manifest sizes of non-json files that are not local (optionally only for
    ``uids``)."""
    m = read_manifest(raw_root)
    tot = 0
    keep = None if uids is None else {f"results/{u}/" for u in uids}
    for rel, ent in ((m or {}).get("files") or {}).items():
        if not is_big(rel) or os.path.exists(os.path.join(raw_root, rel)):
            continue
        if keep is None or any(rel.startswith(k) for k in keep):
            tot += ent.get("size", 0)
    return tot


def read_budget_mb(raw_root, uids=None, log=print, min_free_gb=GUARD_FREE_GB, budget_mb=None):
    """The cache bound for a whole-store read. Normally the configured bound; when the free disk minus what the read
    would fetch is under ``min_free_gb``, the bound drops to 0 (each fetched file is removed after use) and one line says so."""
    budget = cache_mb() if budget_mb is None else float(budget_mb)
    need = evicted_bytes(raw_root, uids)
    if need and free_bytes(raw_root) - need < min_free_gb * 1e9:
        log(f"hf-sync: whole-store read would fetch {need / 1e9:.1f} GB with {free_bytes(raw_root) / 1e9:.1f} GB free: "
            f"bounded path, each file removed after it is read")
        return 0.0
    return budget


class HfSync:
    def __init__(self, raw_root, prefix, *, every=DEFAULT_EVERY, evict=False, io=None, log=print, retry_s=30.0,
                 now=time.time):
        self.root, self.prefix = os.path.abspath(raw_root), prefix.strip("/")
        self.every, self.evict, self.io, self.log, self.retry_s, self.now = max(int(every), 1), bool(evict), \
            io or HfStoreIO(), log, float(retry_s), now
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending = set()
        self._since = 0
        self._closing = False
        self._thread = None
        self._waiting = set()            # units held back while a temp file is being renamed into place
        self.failures = 0
        self.last_error = None
        reconcile(self.root, log)      # a stale ``evicted`` flag (a file fetched back or deleted by hand) is fixed first
        self.m = read_manifest(self.root) or dict(schema="hf_sync.v1", prefix=self.prefix, files={}, batches=[],
                                                  failures=0)
        if self.m["prefix"] != self.prefix:
            raise ValueError(f"{manifest_path(self.root)} records prefix {self.m['prefix']!r}, not {self.prefix!r}")

    # -- the result handler's side: cheap, never blocks on a network call
    def start(self):
        """Queue every finished unit the manifest does not cover (a restart, a failed earlier batch), start the thread."""
        res = os.path.join(self.root, "results")
        if os.path.isdir(res):
            for uid in sorted(os.listdir(res)):
                if self._uncovered(uid):
                    self._pending.add(uid)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="hf-sync")
        self._thread.start()
        if self._pending:
            self._wake.set()
        return self

    def notify(self, uid):
        with self._lock:
            self._pending.add(uid)
            self._since += 1
            if self._since >= self.every:
                self._since = 0
                self._wake.set()

    def kick(self):
        """A wave ended: upload what is pending now."""
        with self._lock:
            self._since = 0
        self._wake.set()

    def close(self, timeout=600.0):
        """Upload what is left, waiting up to ``timeout`` seconds; the summary. Units still pending stay uncovered in the
        manifest and go up on the next run or ``hf-sync``."""
        self.kick()
        end = time.time() + timeout
        while time.time() < end and self._pending and self._thread.is_alive():
            time.sleep(0.05)
        self._closing = True
        self._wake.set()
        self._thread.join(5.0)
        out = self.summary()
        if out["pending_units"]:
            self.log(f"hf-sync: {out['pending_units']} unit(s) not uploaded yet (last error: {self.last_error}); "
                     f"`python -m interplab.exp hf-sync SPEC --hf-sync {self.prefix}` retries")
        return out

    def summary(self):
        files = self.m["files"]
        with self._lock:
            pend = len(self._pending)
        return dict(prefix=self.prefix, files=len(files), uploaded=sum(1 for f in files.values() if f.get("verified")),
                    evicted=sum(1 for f in files.values() if f.get("evicted")), pending_units=pend,
                    failures=self.failures, last_error=self.last_error)

    # -- the thread
    def _local_files(self, uid):
        d = os.path.join(self.root, "results", uid)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def _busy(self, uid):
        """True while a unit still has a temp file younger than the stale window (a writer is renaming into place)."""
        d = os.path.join(self.root, "results", uid)
        for n in self._local_files(uid):
            if is_temp(n):
                try:
                    if self.now() - os.path.getmtime(os.path.join(d, n)) < STALE_SCRATCH_S:
                        return True
                except OSError:
                    pass
        return False

    def _uncovered(self, uid):
        names = [n for n in self._local_files(uid) if not is_temp(n)]
        if not any(n.endswith(".json") for n in names):
            return False             # not finished (the json lands last)
        for n in names:
            ent = self.m["files"].get(f"results/{uid}/{n}")
            if not ent or not ent.get("verified"):
                return True
        return False

    def _loop(self):
        while True:
            self._wake.wait(self.retry_s if ((self.last_error or self._waiting) and self._pending) else None)
            self._wake.clear()
            with self._lock:
                batch = sorted(self._pending)
            busy = {u for u in batch if self._busy(u)}
            ok = True
            if batch:
                ok = self._sync([u for u in batch if u not in busy])
                with self._lock:
                    if ok:
                        self._pending -= set(batch) - busy
            self._waiting = busy
            if self._closing and (not batch or not ok):
                return                          # nothing left to send, or a failure while closing (reported)
            if ok and self._pending - busy:
                self._wake.set()                # more arrived while this batch was going up

    def _write_manifest(self):
        self.m["failures"] = self.failures
        cio.write_json(manifest_path(self.root), self.m)

    def _sync(self, uids):
        """One batch. True when every file of ``uids`` is uploaded and verified; False after a failure (logged, counted)."""
        try:
            todo = []
            for uid in uids:
                for n in self._local_files(uid):
                    if is_temp(n):
                        continue
                    rel = f"results/{uid}/{n}"
                    path = os.path.join(self.root, rel)
                    if not os.path.exists(path):
                        continue
                    sha = nm_orders.sha256_file(path)
                    ent = self.m["files"].get(rel)
                    if ent and ent.get("verified") and ent["sha256"] == sha:
                        continue
                    todo.append((rel, path, sha, os.path.getsize(path)))
            if todo:
                msg = f"{os.path.basename(self.root)}: {len(todo)} result file(s) of {len(uids)} unit(s)"
                commit = self.io.upload([(p, f"{self.prefix}/{rel}") for rel, p, _, _ in todo], msg)
                listed = self.io.list(f"{self.prefix}/results")
                bad = [rel for rel, _, _, size in todo if listed.get(f"{self.prefix}/{rel}") != size]
                if bad:
                    raise RuntimeError(f"{len(bad)} uploaded file(s) not listed in the repo with the local size, "
                                       f"first {bad[0]}")
                t = round(self.now(), 3)
                for rel, _, sha, size in todo:
                    self.m["files"][rel] = dict(sha256=sha, size=size, uploaded_at=t, commit=str(commit), verified=True,
                                                evicted=False)
                self.m["batches"].append(dict(at=t, units=len(uids), files=len(todo), commit=str(commit)))
                self._write_manifest()           # the manifest holds the sha256 before any file is deleted
                self.log(f"hf-sync: uploaded {len(todo)} file(s) of {len(uids)} unit(s) to {self.prefix}")
            if self.evict:
                self._evict(uids)
            self.last_error = None
            return True
        except Exception as e:   # noqa: BLE001  never fatal: logged and retried
            self.failures += 1
            self.last_error = _redact(f"{type(e).__name__}: {e}")[:300]
            self.log(f"hf-sync: upload failed ({self.last_error}); retrying in {self.retry_s:g} s")
            try:
                self._write_manifest()
            except Exception:   # noqa: BLE001
                pass
            return False

    def _evict(self, uids):
        n = freed = 0
        for uid in uids:
            for name in self._local_files(uid):
                rel = f"results/{uid}/{name}"
                ent = self.m["files"].get(rel)
                path = os.path.join(self.root, rel)
                if not (ent and ent.get("verified") and is_big(name) and os.path.exists(path)):
                    continue
                if os.path.getsize(path) != ent["size"] or nm_orders.sha256_file(path) != ent["sha256"]:
                    continue                      # changed since the upload: keep it, it is uploaded again
                freed += ent["size"]
                os.remove(path)
                ent["evicted"] = True
                n += 1
        if n:
            self._write_manifest()
            self.log(f"hf-sync: evicted {n} local file(s), {freed / 1e6:.0f} MB freed")


# ------------------------------------------------------------------------------------------------ disk check
def unit_sizes_mb(raw_root, uids=None):
    """(mean MB of one unit's result files, mean MB of its json files) over the units in ``results/``."""
    res = os.path.join(raw_root, "results")
    tot = js = n = 0
    for uid in (uids if uids is not None else (sorted(os.listdir(res)) if os.path.isdir(res) else [])):
        d = os.path.join(res, uid)
        if not os.path.isdir(d):
            continue
        n += 1
        for f in os.listdir(d):
            sz = os.path.getsize(os.path.join(d, f))
            tot += sz
            if f.endswith(".json"):
                js += sz
    return (tot / n / 1e6, js / n / 1e6) if n else (0.0, 0.0)


def disk_problem(free_bytes, units, unit_mb, unit_json_mb=0.0, *, evict=False, every=DEFAULT_EVERY,
                 margin_gb=DISK_MARGIN_GB, total_mb=None):
    """A refusal message, or None. Needed space: the estimated output (``total_mb`` from a study hook, else ``units`` x
    ``unit_mb`` from the smoke receipt) plus ``margin_gb``. With ``evict`` the output need only fit between uploads:
    two batches of npz plus every unit's json. No estimate (no size, no unit count): None (the caller warns)."""
    if total_mb is None:
        if not units or not unit_mb:
            return None
        total_mb = units * unit_mb
    need_mb = total_mb + margin_gb * 1024
    covers = None
    if evict:
        covers = min(total_mb, 2 * every * unit_mb + units * unit_json_mb) + margin_gb * 1024
    free_mb = free_bytes / 1e6
    if free_mb >= need_mb:
        return None
    if evict and covers is not None and free_mb >= covers:
        return None
    hint = (f" Even with eviction (--hf-sync without --keep-local) the disk must hold two batches ({2 * every} units, "
            f"{covers / 1024:.1f} GB with the margin)."
            if evict and covers is not None else
            " Free space, or set --hf-sync PREFIX (without --keep-local) so finished units leave the disk as they land.")
    return (f"not enough free disk: {free_mb / 1024:.1f} GB free, the study's output is estimated at "
            f"{total_mb / 1024:.1f} GB plus a {margin_gb:g} GB margin = {need_mb / 1024:.1f} GB.{hint}")


def free_bytes(path):
    p = os.path.abspath(path)
    while not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free
