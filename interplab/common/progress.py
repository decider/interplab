"""Progress file and stack dumps for long jobs (every job over 5 minutes reports its progress).

    from interplab.common.progress import Progress

    with Progress("runs/x/progress.json", total=len(parts), label="read parts") as p:
        for name in parts:
            work(name)
            p.step(note=name)

The job writes a small JSON file (items done, rate per minute, ETA in minutes) at most every ``every_s`` seconds, and
always on the first update and when ``done`` reaches ``total``. Each write goes to a temp file and then ``os.replace``,
so a reader never sees half a file. Writing never raises into the job: a full disk or a bad path costs a write, not
the run. A clean exit from the ``with`` block writes ``finished: true``; an exception writes ``finished: false`` and
the error, so a watcher reports a crash instead of a finish.

By default the job also registers ``faulthandler`` on SIGUSR1 (see :func:`enable_stack_dumps`): ``kill -USR1 <pid>``
appends every thread's stack to ``<progress file stem>.stacks.txt``, named in the JSON as ``stack_dump``. Watch the
file with ``python -m interplab.common.watch <progress.json> --pid <pid>``.

Standard library only, so GPU hosts and stdlib-only callers can import it.
"""
import faulthandler
import json
import os
import signal
import threading
import time

SCHEMA = 1
_DUMP_FILES = {}   # path -> open file; faulthandler writes to the fd, so the file must stay open


def enable_stack_dumps(path):
    """Register ``faulthandler`` on SIGUSR1: each ``kill -USR1 <pid>`` appends all thread stacks to ``path``.

    Returns ``path``, or None when it could not be set up (no SIGUSR1 on this platform, or the file cannot be opened).
    Never raises."""
    sig = getattr(signal, "SIGUSR1", None)
    if sig is None:
        return None
    try:
        path = os.path.abspath(path)
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        f = _DUMP_FILES.get(path)
        if f is None or f.closed:
            f = open(path, "a")
            _DUMP_FILES[path] = f
        faulthandler.register(sig, file=f, all_threads=True, chain=False)
        return path
    except (OSError, ValueError, RuntimeError):
        return None


def default_dump_path(path):
    stem = path[:-5] if path.endswith(".json") else path
    return stem + ".stacks.txt"


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class Progress:
    """Items done, rate and ETA, written to ``path`` as JSON. Use as a context manager, or call :meth:`close`.

    ``total``: the item count, if known (it may be set later as ``p.total = n``). ``every_s``: the least time between
    writes. ``stack_dump``: True (default) registers SIGUSR1 stack dumps next to ``path``; a string names the dump
    file; False skips it. ``done``: the starting count (a resumed job); the rate counts only items done since start.
    """

    def __init__(self, path, total=None, every_s=60, label="", stack_dump=True, done=0, _clock=time.time):
        self.path, self.total, self.every_s, self.label = str(path), total, float(every_s), label
        self._clock = _clock
        self._lock = threading.Lock()
        self.done, self._done0, self.note = done, done, None
        self.started = self.changed = _clock()
        self.finished, self.error = False, None
        self._last_write, self._updates = None, 0
        self.stack_dump = None
        if stack_dump:
            self.stack_dump = enable_stack_dumps(stack_dump if isinstance(stack_dump, str)
                                                 else default_dump_path(self.path))
        self._write(force=True)

    # --------------------------------------------------------------------------------------------- updates
    def step(self, n=1, note=None):
        """Add ``n`` items done."""
        with self._lock:
            self._update(self.done + n, note)

    def set(self, done, note=None):
        """Set the count of items done."""
        with self._lock:
            self._update(done, note)

    def _update(self, done, note):
        now = self._clock()
        if done != self.done or (note is not None and note != self.note):
            self.changed = now
        self.done = done
        if note is not None:
            self.note = note
        self._updates += 1
        last = self.total is not None and done >= self.total
        self._write(force=self._updates == 1 or last, now=now)

    def close(self, error=None):
        """Write the final state: ``finished: true``, or ``finished: false`` and ``error`` when one is given."""
        with self._lock:
            if error is None:
                self.finished = True
            else:
                self.error = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
            self._write(force=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(error=exc if exc_type is not None else None)
        return False

    # --------------------------------------------------------------------------------------------- state
    def rate_per_min(self, now=None):
        now = self._clock() if now is None else now
        minutes = (now - self.started) / 60.0
        if minutes <= 0:
            return None
        return (self.done - self._done0) / minutes

    def eta_min(self, now=None):
        rate = self.rate_per_min(now)
        if self.total is None or not rate or rate <= 0:
            return None
        return max(0.0, (self.total - self.done) / rate)

    def state(self, now=None):
        now = self._clock() if now is None else now
        rate, eta = self.rate_per_min(now), self.eta_min(now)
        return dict(schema=SCHEMA, label=self.label, pid=os.getpid(), done=self.done, total=self.total,
                    rate_per_min=None if rate is None else round(rate, 4),
                    eta_min=None if eta is None else round(eta, 2), note=self.note,
                    started=round(self.started, 3), updated=round(now, 3), changed=round(self.changed, 3),
                    updated_utc=_iso(now), elapsed_min=round((now - self.started) / 60.0, 2),
                    finished=self.finished, error=self.error, stack_dump=self.stack_dump)

    def _write(self, force=False, now=None):
        now = self._clock() if now is None else now
        if not force and self._last_write is not None and now - self._last_write < self.every_s:
            return False
        tmp = f"{self.path}.tmp{os.getpid()}"
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(self.state(now), f, default=str)
                f.write("\n")
            os.replace(tmp, self.path)
            self._last_write = now
            return True
        except Exception:   # noqa: BLE001  a progress write must never stop the job
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False
