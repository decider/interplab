"""Replacement controller for an instance whose original controller was stopped.

  python studygate/infra/attach_controller.py STATE_DIR DONE_PHASE --max-usd 20

Polls status.json. At the done phase, or 4 minutes before the effective deadline, it retrieves outputs and terminates
the instance. The effective deadline is the earlier of the receipt's deadline and the time at which the session
would cost --max-usd (the step's remaining cap) at the instance's hourly price. The independent watchdog still
enforces the receipt's hard deadline.

It exits without touching the instance once another writer has closed the session: the receipt shows
termination_verified, or terminate_accepted while the instance is gone from the listing (lambda_session's own
closed rule). The old loop once waited for a closed instance until its deadline.

Rule: extending a session so that a step exceeds its cap is the user's decision.
Pass --allow-over-cap only with the user's explicit approval.
"""
import argparse
import fnmatch
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from studygate.common.cliargs import amount
from studygate.infra import lambda_session as ls  # noqa: E402

from studygate.core.launch import FETCH  # noqa: E402

PATS = FETCH + ["status.json", "job.log", "scan_*.log"]   # plus the session's own extra patterns (fetch_extra.json)


def closed_elsewhere(receipt, unlisted=False):
    """True once another writer (the launcher or the watchdog) closed the session's instance. ``unlisted``: the
    instance is absent from the listing, which counts only after its termination request was accepted."""
    if not receipt.get("instance_id"):
        return False
    return bool(receipt.get("termination_verified") or (unlisted and receipt.get("terminate_accepted")))


def cost_deadline(receipt, max_usd):
    """The time at which ``max_usd`` is spent at the receipt's hourly price, counted from the launch request, or None
    when the receipt cannot say (no price, a price of 0, no launch time). It is wall-clock time times the price,
    not a metered bill."""
    price, t0 = receipt.get("hourly_usd"), receipt.get("launch_requested_unix")
    if not isinstance(price, (int, float)) or not isinstance(t0, (int, float)) or not price > 0:
        return None
    return t0 + float(max_usd) / price * 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("done_phase")
    ap.add_argument("--max-usd", type=amount, required=True, help="the step's remaining cap for this session")
    ap.add_argument("--allow-over-cap", action="store_true", help="only with the user's explicit approval")
    a = ap.parse_args()
    s = ls.Session(a.state)
    r = json.load(open(s.path))
    cap_deadline = cost_deadline(r, a.max_usd)
    if cap_deadline is None:    # a receipt with no price or launch time: only the deadline can be applied, so say it loudly
        print(time.strftime("%H:%M:%S"), "WARNING: the receipt has no hourly price or launch time, so the cost cap "
              "cannot be applied; the session's deadline still is", flush=True)
        cap_deadline = float("inf")
    elif r["deadline_unix"] > cap_deadline and not a.allow_over_cap:
        print(time.strftime("%H:%M:%S"), f"receipt deadline is past the ${a.max_usd} cap; using the cap deadline", flush=True)
    ok = False
    closed = False
    waiting = None   # the quiet wait last announced: "instance" or "jupyter"
    try:
        while True:
            s.r = json.load(open(s.path))
            if closed_elsewhere(s.r):
                closed = True
                break
            deadline = s.r["deadline_unix"] if a.allow_over_cap else min(s.r["deadline_unix"], cap_deadline)
            if time.time() > deadline - 240:
                print(time.strftime("%H:%M:%S"), "deadline approaching", flush=True)
                break
            try:
                inst = s.find() if s.r.get("instance_id") else None
                if inst is None:
                    s.r = json.load(open(s.path))   # the close may have landed during the lookup
                    if closed_elsewhere(s.r, unlisted=True):
                        closed = True
                        break
                    # No instance yet (the launcher is still waiting for capacity) or not listed yet: wait quietly.
                    if waiting != "instance":
                        print(time.strftime("%H:%M:%S"), "waiting for the instance to exist", flush=True)
                        waiting = "instance"
                    time.sleep(20)
                    continue
                j = ls.jupyter(inst)
                if j is None:
                    # The host is still booting: the listing has no Jupyter URL or token yet. Wait quietly.
                    if waiting != "jupyter":
                        print(time.strftime("%H:%M:%S"), "waiting for Jupyter on the booting host", flush=True)
                        waiting = "jupyter"
                    time.sleep(20)
                    continue
                waiting = None
                st = json.loads(ls.jget(j, "status.json"))
                if st.get("phase") == a.done_phase:
                    ok = True
                    print(time.strftime("%H:%M:%S"), "done phase reached", flush=True)
                    break
            except Exception as e:
                print("poll error", type(e).__name__, str(e)[:120], flush=True)
            time.sleep(20)
        if closed:
            # Another writer closed the instance: nothing is left to retrieve from or to terminate.
            print(time.strftime("%H:%M:%S"), "session closed elsewhere (receipt: termination_verified="
                  f"{bool(s.r.get('termination_verified'))}); exiting", flush=True)
            return
        out = os.path.join(a.state, "out")
        os.makedirs(out, exist_ok=True)
        extra_p = os.path.join(a.state, "fetch_extra.json")
        pats = PATS + (json.load(open(extra_p)) if os.path.exists(extra_p) else [])
        inst = s.find()
        j = ls.jupyter(inst) if inst is not None else None
        if j is None:
            print(time.strftime("%H:%M:%S"), "no Jupyter to retrieve from; nothing retrieved", flush=True)
        for n in (ls.jlist(j) if j is not None else []):
            if ".tmp" not in n and any(fnmatch.fnmatch(n, p) for p in pats):
                try:
                    data = ls.jget(j, n, binary=not n.endswith((".json", ".jsonl", ".log", ".txt")))
                    open(os.path.join(out, n), "wb").write(data)
                    print("retrieved", n, len(data), flush=True)
                except Exception as e:
                    print("retrieve failed", n, type(e).__name__, flush=True)
    finally:
        if not closed:
            s.r = json.load(open(s.path))
            s.terminate("completed" if ok else "stopped_at_deadline")


if __name__ == "__main__":
    main()
