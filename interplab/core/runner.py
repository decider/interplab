"""The last command of every job on a rented GPU host: ``python runner.py finish``.

Host file: it runs flat in the job folder, uses the standard library only and reads no key.

``finish`` does two things, in this order:

1. It deletes the result files the sandbox already holds. The side fetcher (``interplab/core/launch.py``) lists every
   file it has fetched and verified in ``fetched_received.txt``; removing those here means the end-of-run retrieval
   does not download them a second time. Only result files are removed (names that start with ``nm_`` and do not end
   in ``.py``): never a job's code.
2. It writes ``status.json`` with phase ``all_done``. The session loop on the sandbox waits for that phase, fetches
   what is left and terminates the instance.
"""
import json
import os
import re
import sys
import time

OUT = os.path.dirname(os.path.abspath(__file__))
RESULT_RE = re.compile(r"nm_[A-Za-z0-9_.-]+(?<!\.py)")


def status(phase, **extra):
    """Write status.json atomically (the sandbox polls it)."""
    extra.update(phase=phase, t=time.time())
    tmp = os.path.join(OUT, "status.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(extra, fh)
    os.replace(tmp, os.path.join(OUT, "status.json"))


def drop_fetched():
    """Remove the result files named in fetched_received.txt. Returns how many were removed."""
    path = os.path.join(OUT, "fetched_received.txt")
    if not os.path.exists(path):
        return 0
    n = 0
    for name in open(path).read().split():
        full = os.path.join(OUT, name)
        if RESULT_RE.fullmatch(name) and os.path.exists(full):
            os.remove(full)
            n += 1
    return n


def main(argv):
    if len(argv) < 2 or argv[1] != "finish":
        print("usage: python runner.py finish", file=sys.stderr)
        return 2
    drop_fetched()
    status("all_done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
