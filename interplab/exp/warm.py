"""Keep-warm (off unless ``run --keep-warm MINUTES``): the rule, the registry of live warm hosts, and ``warm status``.

With ``--keep-warm``, a study on ``--backend lambda`` with one GPU leaves its host up idle after a normal end
(``compute.WarmHost``). This module records each such host in one file (``runs/exp/WARM_REGISTRY.json``, or ``$INTERPLAB_EXP_WARM_REGISTRY``), so the
next ``run`` can find it and attach, and ``warm status`` / ``warm release`` can list and close it. An entry is written
when a host is left up, and removed by ``release``, by a close, or when the host is found gone. The host's own idle stop
and deadline stay the real limits; the registry only remembers where the host is.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import time

from interplab.common import io as cio
from interplab.exp.records import RAW_ROOT

#: A host needs this many minutes beyond the study's ``--max-minutes`` before a study attaches to it.
ATTACH_MARGIN_MIN = 2.0
#: A host is never held within this many seconds of its deadline (``WarmHost.leave``).
DEADLINE_MARGIN_S = 120.0


def registry_path():
    return os.environ.get("INTERPLAB_EXP_WARM_REGISTRY") or os.path.join(RAW_ROOT, "WARM_REGISTRY.json")


@contextlib.contextmanager
def _locked(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def read(path=None):
    """The registry's entries (a list of dicts, one per warm host dir)."""
    doc = cio.read_json(path or registry_path(), None, missing_ok=True) or {}
    return list(doc.get("hosts") or [])


def _write(entries, path):
    cio.write_json(path, dict(hosts=entries, note="live warm GPU hosts; `python -m interplab.exp warm status`"))


def register(entry, path=None):
    """Add or replace the entry for ``entry['dir']``."""
    path = path or registry_path()
    with _locked(path):
        rows = [e for e in read(path) if e.get("dir") != entry["dir"]]
        rows.append(entry)
        _write(rows, path)


def unregister(dir, path=None):
    """Remove the entry for ``dir``; True if there was one."""
    path = path or registry_path()
    with _locked(path):
        rows = read(path)
        keep = [e for e in rows if e.get("dir") != os.path.abspath(dir)]
        if len(keep) != len(rows):
            _write(keep, path)
    if len(keep) != len(rows):
        _board_gone([e for e in rows if e.get("dir") == os.path.abspath(dir)])
    return len(keep) != len(rows)


def _board_gone(entries):
    """With a GPU board configured (``INTERPLAB_GPU_BOARD``): the host left the registry (released, closed, handed over),
    so drop its instance entry and withdraw any open offer. Does nothing without the board; never raises."""
    try:
        from interplab.infra import gpu_board as GB
        from interplab.infra import gpu_handoff as GH
        for e in entries:
            GH.stop_watcher(e["dir"])          # by exact PID; a no-op when there is none or it is this process
        if not GB.enabled():
            return
        board = GB.board_or_none()
        for e in entries:
            if board is not None and e.get("instance_id"):
                board.release(instance_id=e["instance_id"], why="warm host left the registry")
    except Exception as e:   # noqa: BLE001  the board must never break a release
        print(f"gpu board: not updated on release ({type(e).__name__})")


def entry_for(host, doc, raw_root, study_id, kind):
    """The registry row for a host left up with the WARM document ``doc`` (see ``WarmHost.leave``)."""
    rec = host.lambda_receipt() or {}
    return dict(dir=doc["dir"], kind=kind, instance_id=rec.get("instance_id") or (host.info() or {}).get("instance_id"),
                deadline_unix=host.deadline_unix(), until=doc["until"], since=doc["since"], minutes=doc["minutes"],
                hourly_usd=doc["hourly_usd"], worst_hold_usd=doc["worst_hold_usd"], study=study_id, raw_root=raw_root)


def classify_end(*, reason=None, incomplete=False, exception=None, host_exception=False, failed_units=0, oom=False):
    """How a study ended, as a keep-or-close decision for the warm host (a failed study must not throw away
    the boot). Returns ``dict(keep, kept_after, closed_because)``.

    KEEP: a normal end (``kept_after`` "normal"), or a study-level failure (``"study_failure"``): failed units, a health
    cancel, an exception in the study's own code or callbacks, a Ctrl-C of the driver.
    CLOSE at once: a cost cap or spend limit, any unfinished units (a deadline, a lost host), a pool or host failure
    (an exception inside the compute, GPU out of memory), or a stop reason this rule does not know."""
    def keep(after):
        return dict(keep=True, kept_after=after, closed_because=None)

    def close(why):
        return dict(keep=False, kept_after=None, closed_because=why)

    if exception is not None:
        if isinstance(exception, KeyboardInterrupt):
            return keep("study_failure")
        if host_exception:
            return close(f"host or pool failure during the run: {repr(exception)[:160]}")
        return keep("study_failure")
    r = str(reason or "")
    if r.startswith("spend") or "cap_usd" in r or "hard stop" in r:
        return close(f"cost cap: {r}")
    if r.startswith("pool error"):
        return close(f"host or pool failure: {r}")
    if r and not r.startswith("health check failed"):
        return close(f"unclassified stop reason, closed to be safe: {r}")
    if incomplete:
        return close("units left unfinished (a deadline or a lost host)")
    if oom:
        return close("GPU out of memory (the host may be wedged)")
    if r or failed_units:
        return keep("study_failure")
    return keep("normal")


def end_line(doc, hourly_usd=None):
    """The one line ``run`` prints at its end about the warm host. ``doc``: the summary's ``warm`` block."""
    if not doc:
        return None
    if not doc.get("kept", True) or doc.get("closed_because"):
        return f"warm host: closed ({doc.get('closed_because') or 'closed'})"
    after = "after a study failure" if doc.get("kept_after") == "study_failure" else "after a normal end"
    return (f"warm host: STILL UP {after}, idle up to {doc['minutes']:g} min, worst case {doc['worst_hold_usd']:.2f} USD idle. "
            f"Fix and rerun: `python -m interplab.exp run SPEC` (pass --keep-warm to attach to it). Close it: "
            f"`python -m interplab.exp warm release --all`")


def worst_idle_usd(minutes, hourly_usd):
    return round(float(minutes) / 60.0 * float(hourly_usd), 4)


def left_minutes(host, entry, now=time.time):
    """Minutes the host can still run: its own time left (deadline less its margin), and less than that for the hold
    window while the host sits idle (``entry['until']``)."""
    t = now()
    return max(0.0, min(host.time_left_s(), host.deadline_unix() - t - DEADLINE_MARGIN_S) / 60.0), \
        max(0.0, (float(entry.get("until") or 0) - t) / 60.0)


def check(entry, host_factory=None, now=time.time):
    """Is this entry's host still up? Returns ``(host, row)`` with ``row['live']`` and the minutes left, or ``(None, row)``
    for a host that is gone (no ``host.json``, closed, not alive, or past its deadline)."""
    from interplab.infra import shared_host as SH
    row = dict(entry, live=False)
    if not os.path.exists(os.path.join(entry["dir"], "host.json")):
        return None, row
    host = (host_factory or SH.SharedHost)(entry["dir"], log=lambda *a: None)
    try:
        up = host.is_open() and host.alive()
    except Exception:            # noqa: BLE001  an unreadable host record is a host we cannot attach to
        up = False
    if not up:
        return None, row
    host_min, hold_min = left_minutes(host, entry, now)
    if host_min <= 0:
        return None, row
    t = now()
    hourly = host.hourly_usd() or float(entry.get("hourly_usd") or 0.0)
    row.update(live=True, host_minutes_left=round(host_min, 1), hold_minutes_left=round(hold_min, 1),
               hourly_usd=hourly, held_usd=round(max(0.0, t - float(entry.get("since") or t)) / 3600.0 * hourly, 4),
               worst_idle_usd=worst_idle_usd(min(host_min, hold_min), hourly))
    return host, row


def live(host_factory=None, now=time.time, path=None, prune=True):
    """Every registered host that is up, as ``(host, row)``; entries whose host is gone are removed from the file."""
    path = path or registry_path()
    out, gone = [], []
    for e in read(path):
        host, row = check(e, host_factory, now)
        (out if host is not None else gone).append((host, row))
    if prune and gone:
        with _locked(path):
            dead = {r["dir"] for _, r in gone}
            _write([e for e in read(path) if e.get("dir") not in dead], path)
    return out


def pick(need_minutes, kind="lambda", host_factory=None, now=time.time, path=None):
    """The live warm host with the most time left that can carry a study of ``need_minutes`` (plus a margin), else None.
    Returns ``(host, row, why)``: ``why`` says in a few words why nothing was picked."""
    rows = live(host_factory, now, path)
    if not rows:
        return None, None, "no live warm host in the registry"
    fits = [(h, r) for h, r in rows if r["kind"] == kind and r["host_minutes_left"] >= need_minutes + ATTACH_MARGIN_MIN
            and r["hold_minutes_left"] > 1.0]
    if not fits:
        best = max(r["host_minutes_left"] for _, r in rows)
        short = best - ATTACH_MARGIN_MIN
        hint = (f"; a spec with hardware.max_minutes {short:g} or less would attach to it ({need_minutes - short:g} min "
                "shorter; a locked field, so the change needs `run --amend` with the user's words)"
                if short > 0 and need_minutes > short else "")
        return None, None, (f"no warm host fits (needs {need_minutes + ATTACH_MARGIN_MIN:g} min on a {kind} host; "
                            f"best has {best:g}{hint})")
    host, row = max(fits, key=lambda hr: hr[1]["host_minutes_left"])
    return host, row, "ok"


def resolve_keep_warm(backend, kind, max_gpus, keep_warm, no_keep_warm, hold_on_fail, shared_host, log=print):
    """The keep-warm minutes of a run. Keep-warm is off unless the user asks: ``--keep-warm MINUTES`` turns it on and is
    never second-guessed here (a bad explicit combination is refused where it always was). ``--no-keep-warm`` is the
    default now and does nothing more; it stays so that older command lines still work. The other arguments are kept
    for callers; no default depends on them any more."""
    if no_keep_warm or keep_warm is None:
        return 0.0
    return max(float(keep_warm), 0.0)


# -- hosts held after a failed health check (``run --hold-on-fail``): easy to miss, so they are listed too
HELD_FILE = "HELD.json"       # in the study's raw folder while the hold lasts


def held_registry_path():
    return os.environ.get("INTERPLAB_EXP_HELD_REGISTRY") or os.path.join(RAW_ROOT, "HELD_REGISTRY.json")


def held_read(path=None):
    """Hosts held now (dicts: raw_root, study, reason, instances, since, until, hourly_usd, release); empty when none."""
    return list((cio.read_json(path or held_registry_path(), None, missing_ok=True) or {}).get("held") or [])


def held_register(entry, path=None):
    path = path or held_registry_path()
    with _locked(path):
        rows = [e for e in held_read(path) if e.get("raw_root") != entry["raw_root"]] + [entry]
        cio.write_json(path, dict(held=rows, note="GPU hosts held after a failed health check; `python -m interplab.exp warm status`"))


def held_clear(raw_root, path=None):
    """Drop the entry for ``raw_root`` (the hold ended: resumed, released or ran out); True if there was one."""
    path = path or held_registry_path()
    with _locked(path):
        rows = held_read(path)
        keep = [e for e in rows if e.get("raw_root") != raw_root]
        if len(keep) != len(rows):
            cio.write_json(path, dict(held=keep, note="GPU hosts held after a failed health check; `python -m interplab.exp warm status`"))
    return len(keep) != len(rows)


def held_entry(raw_root, study, doc, spec_path):
    """The row for one hold: ``doc`` is the pool's hold document (``reason``, ``until``, ``since``, ``hourly_usd``, ``instances``)."""
    return dict(raw_root=raw_root, study=study, reason=doc.get("reason"), instances=list(doc.get("instances") or []), since=doc.get("since"),
                until=doc.get("until"), hourly_usd=doc.get("hourly_usd"),
                release=f"python -m interplab.exp release {spec_path}", resume=f"python -m interplab.exp resume {spec_path} --code-dir <fresh checkout>")


def held_text(rows, now=time.time):
    """The ``HOST HELD`` lines ``warm status`` prints (none when nothing is held)."""
    out = []
    for r in rows:
        left = (float(r.get("until") or 0) - now()) / 60.0
        out.append(f"HOST HELD: study {r.get('study')}, instance {', '.join(r.get('instances') or []) or '?'}, "
                   f"{'ends in %.1f min' % left if left > 0 else 'hold time is over (the host may already be closing)'}, "
                   f"{float(r.get('hourly_usd') or 0):.2f} USD/h; reason: {str(r.get('reason'))[:160]}; close now: `{r.get('release')}`")
    return out


def status_text(rows, now=time.time):
    """The lines ``warm status`` prints."""
    if not rows:
        return ["no live warm host"]
    out = []
    for r in rows:
        out.append(f"{r['dir']}: instance {r.get('instance_id') or '?'}, study {r.get('study')}, "
                   f"{r['host_minutes_left']:g} min to the host deadline, hold ends in {r['hold_minutes_left']:g} min, "
                   f"{r['hourly_usd']:.2f} USD/h; idle so far {r['held_usd']:.2f} USD; "
                   f"worst case still to come {r['worst_idle_usd']:.2f} USD "
                   f"({min(r['host_minutes_left'], r['hold_minutes_left']):g} min x {r['hourly_usd']:.2f} USD/h)")
    return out
