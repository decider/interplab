"""Event-log telemetry for long-running drivers.

One append-only JSON line per event. ``emit`` and ``span`` never raise into the caller: a full disk or a bad path
costs an event, never a run. ``usd`` is a change, never a running total.

Events file: the ``INTERPLAB_EVENTS`` env var, else ``<state>/events.jsonl`` once ``configure(state_dir)`` is called, else
nothing is written.
"""
import contextlib
import json
import os
import socket
import time

SCHEMA = 1
FIELDS = ("session", "actor", "step", "phase", "event", "wait", "n_items", "usd", "usd_kind", "ref", "note")
_STATE = {"dir": None, "step": None, "started": set()}


def _boot_id():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return None


def configure(state_dir=None, step=None):
    """Remember a default events dir and step name for this process."""
    if state_dir:
        _STATE["dir"] = state_dir
    if step:
        _STATE["step"] = step


def events_path():
    p = os.environ.get("INTERPLAB_EVENTS")
    if p:
        return p
    return os.path.join(_STATE["dir"], "events.jsonl") if _STATE["dir"] else None


def _git():
    return os.environ.get("GIT_SHA") or None


def _write(path, rec):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a") as f:   # one write per line; O_APPEND keeps concurrent lines whole
        f.write(json.dumps(rec, default=str) + "\n")


def _record(event, fields):
    t = time.time()
    rec = {"v": SCHEMA, "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z",
           "session": os.environ.get("CLAUDE_SESSION_ID") or os.environ.get("INTERPLAB_SESSION") or socket.gethostname(),
           "actor": "driver", "step": _STATE["step"], "phase": None, "event": event, "wait": None, "n_items": None,
           "usd": None, "usd_kind": None, "ref": None, "boot_id": _boot_id(), "pid": os.getpid(), "git": _git(),
           "note": None}
    for k, v in fields.items():
        rec[k] = v   # extra keys are kept, so callers can add small fields (for example n_checks)
    return rec


def emit(event, **fields):
    """Append one event. The first event of a process is a ``restart`` event. Returns True if written."""
    try:
        path = events_path()
        if not path:
            return False
        if path not in _STATE["started"] and event != "restart":
            _STATE["started"].add(path)
            _write(path, _record("restart", dict(note="process start")))
        _STATE["started"].add(path)
        _write(path, _record(event, fields))
        return True
    except Exception:
        return False


@contextlib.contextmanager
def span(phase, wait=None, **fields):
    """Write start and end events (``wait_start``/``wait_end`` when ``wait`` is set) around a block.

    The block may set ``info["n_items"]``, ``info["usd"]`` and so on on the dict it yields; they go on the end event.
    An exception writes an ``error`` event and is re-raised unchanged."""
    info = {}
    base = dict(fields, phase=phase, wait=wait)
    emit("wait_start" if wait else "start", **base)
    t0 = time.time()
    try:
        yield info
    except BaseException as e:
        emit("error", **dict(base, note=repr(e)[:200], seconds=round(time.time() - t0, 3)))
        raise
    emit("wait_end" if wait else "end", **dict(base, **info, seconds=round(time.time() - t0, 3)))
