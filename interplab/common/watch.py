"""Watch a progress file (interplab/common/progress.py) for at most a few minutes and say whether the job is fine.

    python -m interplab.common.watch <progress.json> [--pid PID] [--stall-min 10] [--max-wait-min 5]

It returns early when the job finishes, dies or stalls, and otherwise after ``--max-wait-min`` minutes, so a caller can
loop on it and still receive messages between blocks (a long wait would hide a stall or a message). It prints one status line.

Exit codes:
  0  finished (``finished: true`` in the file)
  3  still running and not stalled
  4  stalled: no change in ``done`` or ``note`` for ``--stall-min`` minutes while the pid is alive (or no ``--pid``).
     With ``--pid`` it sends SIGUSR1, so a job that registered stack dumps writes every thread's stack, and it prints
     where the dump went (``stack_dump`` in the file).
  5  the pid died without ``finished`` (a crash; the file's ``error`` is printed when there is one)
  6  no readable progress file by the end of the wait

A loop for a wait:  while python -m interplab.common.watch p.json --pid 123; [ $? -eq 3 ]; do :; done
"""
import argparse
import json
import os
import signal
import sys
import time

FINISHED, RUNNING, STALLED, DIED, NO_FILE = 0, 3, 4, 5, 6


def pid_alive(pid):
    """True while ``pid`` runs. A zombie (exited, not yet reaped) counts as dead."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def read(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _fmt(x, nd=1):
    return "?" if x is None else f"{x:.{nd}f}"


def status_line(d, since_change_min, state):
    done, total = d.get("done"), d.get("total")
    count = f"{done}/{total}" if total else f"{done}/?"
    if total:
        try:
            count += f" ({100.0 * done / total:.0f}%)"
        except (TypeError, ZeroDivisionError):
            pass
    parts = [f"{state}: {d.get('label') or 'job'} {count}", f"{_fmt(d.get('rate_per_min'), 2)}/min",
             f"ETA {_fmt(d.get('eta_min'))} min", f"last change {_fmt(since_change_min)} min ago"]
    if d.get("note"):
        parts.append(f"note: {d['note']}")
    if d.get("error"):
        parts.append(f"error: {d['error']}")
    return " | ".join(parts)


def watch(path, pid=None, stall_s=600.0, max_wait_s=300.0, poll_s=5.0, out=print, clock=time.time, sleep=time.sleep):
    t0 = clock()
    last, last_key, last_change = None, None, None
    while True:
        now = clock()
        d = read(path)
        if d is not None:
            key = (d.get("done"), d.get("note"))
            if last is None:
                last_change = d.get("changed") or d.get("updated") or os.path.getmtime(path)
            elif key != last_key:
                last_change = max(now, d.get("changed") or 0)
            last, last_key = d, key
            if d.get("finished"):
                out(status_line(d, (now - last_change) / 60.0, "finished"))
                return FINISHED
        if pid is not None and not pid_alive(pid):
            d = read(path) or last   # the job may have written its finish just before exiting
            if d is not None and d.get("finished"):
                out(status_line(d, 0.0, "finished"))
                return FINISHED
            if d is None:
                out(f"died: pid {pid} is gone and there is no readable progress file at {path}")
            else:
                out(status_line(d, (now - last_change) / 60.0, f"died (pid {pid} gone, not finished)"))
            return DIED
        ref = last_change if last is not None else t0
        if last is not None and now - ref >= stall_s:
            out(status_line(last, (now - ref) / 60.0, "STALLED"))
            if pid is not None:
                _dump(pid, last.get("stack_dump"), out, sleep)
            return STALLED
        if now - t0 >= max_wait_s:
            if last is None:
                out(f"no progress file: nothing readable at {path} after {(now - t0) / 60.0:.1f} min")
                return NO_FILE
            out(status_line(last, (now - ref) / 60.0, "running"))
            return RUNNING
        sleep(max(0.05, min(poll_s, max_wait_s - (now - t0))))


def _dump(pid, dump, out, sleep):
    size0 = _size(dump)
    try:
        os.kill(pid, signal.SIGUSR1)
    except (ProcessLookupError, PermissionError, AttributeError) as e:
        out(f"could not send SIGUSR1 to pid {pid}: {e}")
        return
    if not dump:
        out(f"sent SIGUSR1 to pid {pid}; the progress file names no stack_dump, so look at the job's stderr")
        return
    for _ in range(20):   # up to 2 s for the dump to land
        sleep(0.1)
        if _size(dump) > size0:
            break
    grew = _size(dump) - size0
    out(f"sent SIGUSR1 to pid {pid}; stack dump: {dump} ({grew} new bytes)")


def _size(path):
    try:
        return os.path.getsize(path) if path else 0
    except OSError:
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("progress", help="the progress JSON file")
    ap.add_argument("--pid", type=int, help="the job's pid: checks it is alive, and signals it on a stall")
    ap.add_argument("--stall-min", type=float, default=10.0, help="minutes without change that count as a stall")
    ap.add_argument("--max-wait-min", type=float, default=5.0, help="longest wait before returning (default 5)")
    ap.add_argument("--poll-s", type=float, default=5.0, help=argparse.SUPPRESS)
    ap.add_argument("--stall-s", type=float, help=argparse.SUPPRESS)       # tests: seconds instead of minutes
    ap.add_argument("--max-wait-s", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    stall_s = a.stall_s if a.stall_s is not None else a.stall_min * 60.0
    max_wait_s = a.max_wait_s if a.max_wait_s is not None else a.max_wait_min * 60.0
    return watch(a.progress, pid=a.pid, stall_s=stall_s, max_wait_s=max_wait_s, poll_s=a.poll_s,
                 out=lambda m: print(m, flush=True))


if __name__ == "__main__":
    sys.exit(main())
