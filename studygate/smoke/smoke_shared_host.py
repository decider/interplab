"""CPU smoke test of the shared GPU host (studygate/infra/shared_host.py, studygate/host/nm_shared.py).

  STUDYGATE_TEST=1 python -m studygate.smoke.smoke_shared_host --work runs/smoke_shared_host

No GPU, no API call, no network. The host is emulated on this machine (smoke/common.LocalHost running
``nm_shared.py serve`` on the job dir a launch would build). With torch and the tiny model in the HF cache it loads the
tiny model; without them (CI) a stub model from studygate/fixtures/shared/nm_shared_stub.py stands in, so the cache, the swap and
the hook check still run. Seven studies, each with its own config, attach to one host and run back to back:

  a  OrderSession client: touch, echo                                                            -> first load
  b  OrderSession client, another attention implementation: touch, echo                         -> model swap
  c  same model as b: touch, then an order that kills the worker every time                      -> reuse; c fails,
                                                                                                    the host lives
  d  re-attached from a fresh transport (a container restart): touch, echo, leave_hook           -> fresh load after
                                                                                                    the crash
  e  attaches and detaches before its slot starts                                                -> skipped, 0 s
  f  same model as d: touch                                                                      -> reload: d left a
                                                                                                    hook on the model
  g  touch, then its driver dies without detaching (a full disk, a kill)                         -> the slot ends at
                                                                                                    slot_idle_minutes
Then nothing is queued: the host stops itself after its idle minutes. The receipt check: each study's share plus the
shared idle line equals the host's total exactly, and each share equals the receipt the study got when it detached.
Writes <work>/smoke_shared_host_report.json and prints SMOKE OK.
"""
import argparse
import json
import os
import sys
import time

from studygate.infra import shared_host as SH
from studygate.smoke import common

FIX = os.path.join(common.PKG, "fixtures")
STUB = os.path.join(FIX, "shared", "nm_shared_stub.py")
ECHO = os.path.join(FIX, "echo", "nm_echo.py")
MODULES = ["nm_echo", "nm_shared_stub"]
REPORT = {}


def real_model():
    """True when torch and the tiny model are here (then the real loader runs); False: the stub model."""
    try:
        import torch  # noqa: F401
        from huggingface_hub import snapshot_download
        pin = common.smoke_config()["model.tiny"]
        snapshot_download(pin["repo"], revision=pin["revision"], local_files_only=True)
        return True
    except Exception:   # noqa: BLE001
        return False


def public(repo, rev, kind="model"):
    return dict(gated=False, private=False, sha=rev)


def study_cfg(attn):
    return common.smoke_config({"job.handler_modules": MODULES, "job.poll_seconds": 0.1,
                                "model.attn_implementation": attn})


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def fast_sleep(s):
    time.sleep(min(float(s), 0.2))


def transport(work, name, cfg, host_dir, files):
    from studygate.infra import gpu_pool as GP
    be = SH.SharedBackend(host_dir, cfg, files, name, repo_info=public, poll_s=0.2, sleep=fast_sleep)
    return GP.OrderSession(os.path.join(work, name, "transport"), cfg, be, 5, log=print, sleep=fast_sleep,
                                tick=0.1, poll_s=0.2), be


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/smoke_shared_host")
    ap.add_argument("--stub", action="store_true", help="use the stub model even when torch is here")
    a = ap.parse_args(argv)
    common.run_rules()
    work = common.work_dir(os.path.abspath(a.work))
    real = real_model() and not a.stub
    files = SH.host_job_files() + [ECHO, STUB]
    host_dir = os.path.join(work, "shared")
    host = SH.SharedHost(host_dir, sleep=fast_sleep)
    settings = dict(poll_seconds=0.2, progress_every_s=1.0, kill_grace_s=5.0, slot_idle_minutes=0.25,
                    loader_module=None if real else "nm_shared_stub")
    t0 = time.time()
    host.start("local", study_cfg("sdpa"), max_minutes=20, reserved_usd=1.00, hourly_usd=1.99, idle_minutes=0.2,
               python=sys.executable, files=files, settings=settings)
    REPORT["start"] = dict(seconds=round(time.time() - t0, 2), real_model=real)
    from studygate.infra.gpu_pool import OrderFailed

    # every study attaches first, so they queue in order a..f
    tr_a, _ = transport(work, "a", study_cfg("sdpa"), host_dir, files)
    tr_a.open()
    tr_b, _ = transport(work, "b", study_cfg("eager"), host_dir, files)
    tr_b.open()
    tr_c, _ = transport(work, "c", study_cfg("eager"), host_dir, files)
    tr_c.open()
    tr_d, _ = transport(work, "d", study_cfg("eager"), host_dir, files)
    tr_d.open()
    slot_d = tr_d.session.info["slot"]
    tr_e, _ = transport(work, "e", study_cfg("eager"), host_dir, files)
    tr_e.open()
    tr_f, _ = transport(work, "f", study_cfg("eager"), host_dir, files)
    tr_f.open()
    tr_g, _ = transport(work, "g", study_cfg("eager"), host_dir, files)
    tr_g.open()
    rows = host.queue()
    check([r["study"] for r in rows] == list("abcdefg"), f"queue order {rows}")

    receipts = {}
    receipts["e"] = tr_e.close()   # detached before its slot started
    check(receipts["e"]["seconds"] == 0.0 and receipts["e"]["reason"] == "detached_before_start", receipts["e"])

    touch = {}
    touch["a"] = tr_a.run("touch", {"s": "a"})
    tr_a.run("echo", {"s": "a"})
    receipts["a"] = tr_a.close()
    touch["b"] = tr_b.run("touch", {"s": "b"})
    tr_b.run("echo", {"s": "b"})
    receipts["b"] = tr_b.close()
    touch["c"] = tr_c.run("touch", {"s": "c"})
    failed = None
    try:
        tr_c.run("crash", {"always": True})
    except OrderFailed as e:
        failed = str(e)[:200]
    receipts["c"] = tr_c.close()
    check(failed is not None, "c's crashing order should fail")
    tr_d2, _ = transport(work, "d", study_cfg("eager"), host_dir, files)   # a fresh process re-attaches d's slot
    tr_d2.open()
    check(tr_d2.session.info["slot"] == slot_d, f"d re-attached to {tr_d2.session.info['slot']}, not {slot_d}")
    touch["d"] = tr_d2.run("touch", {"s": "d"})
    tr_d2.run("echo", {"s": "d"})
    tr_d2.run("leave_hook", {"s": "d"})
    receipts["d"] = tr_d2.close()
    touch["f"] = tr_f.run("touch", {"s": "f"})
    receipts["f"] = tr_f.close()
    touch["g"] = tr_g.run("touch", {"s": "g"})
    del tr_g   # g's driver dies here: it never detaches, so only the slot's idle stop frees the host
    deadline = time.time() + 90
    while host.read_doc("slotdone_0007.json") is None and time.time() < deadline:
        time.sleep(0.3)
    rows = {r["study"]: r for r in host.queue()}
    check(len(rows) == 7, f"one slot per study, no second slot for d: {sorted(rows)}")
    check(rows["g"]["reason"] == "idle" and 14 < rows["g"]["seconds"] < 60, rows["g"])

    # models: first load, swap, reuse, fresh after the crash, reload after a left hook
    check(touch["a"]["reused"] is False and touch["b"]["reused"] is False, touch)
    check(rows["b"]["swap"]["needed"] and rows["b"]["swap"]["unload_s"] is not None, rows["b"])
    check(touch["c"]["reused"] is True and touch["c"]["serial"] == touch["b"]["serial"], (touch["b"], touch["c"]))
    check(rows["c"]["model_reused"] is True and not rows["c"]["swap"]["needed"], rows["c"])   # kept across restarts
    check(touch["d"]["reused"] is False and touch["d"]["pid"] != touch["c"]["pid"], (touch["c"], touch["d"]))
    check(rows["d"]["swap"]["hooks_left"] is True, rows["d"])
    check(touch["f"]["reused"] is False and touch["f"]["serial"] != touch["d"]["serial"], (touch["d"], touch["f"]))
    check(all(touch[k]["stub"] is (not real) for k in touch), touch)
    REPORT["models"] = dict(touch={k: {f: v[f] for f in ("serial", "reused", "pid")} for k, v in touch.items()},
                            swap_b=rows["b"]["swap"], hooks_left_d=rows["d"]["swap"]["hooks_left"],
                            load_seconds={k: rows[k]["load_seconds"] for k in rows})
    REPORT["failure"] = dict(order_error=failed, slot_c_reason=rows["c"]["reason"], d_ran_after=bool(touch["d"]))

    # the idle stop: nothing queued, so the host ends by itself
    s = host.base_session()
    deadline = time.time() + 90
    while s.alive() and time.time() < deadline:
        time.sleep(0.3)
    check(not s.alive(), "the host did not stop itself when idle")
    job = host.info()["job"]
    events = [json.loads(x) for x in open(os.path.join(job, "shared_events.jsonl"))]
    stops = [e for e in events if e["kind"] == "host_stopping"]
    check(stops and stops[0]["why"] == "idle", f"stop reason {stops}")
    status = json.load(open(os.path.join(job, "status.json")))
    check(status["phase"] == "shared_stopped", status)
    prog = json.load(open(os.path.join(job, "shared_progress.json")))
    check(prog["total"] == 7 and prog["done"] == 7 and prog["finished"] is True, prog)
    crashes = [e for e in events if e["kind"] == "worker_crash"]
    check(len(crashes) >= 3, f"the crash order should have killed the worker more than twice: {crashes}")
    REPORT["idle_stop"] = dict(events=len(events), worker_crashes=len(crashes), progress_note=prog["note"])

    # money: shares + shared idle == total, and each share is what the study got at detach
    host.close()
    rec = host.receipts()
    check(rec["check"]["ok"], rec["check"])
    check(rec["studies"]["g"]["usd"] == SH.share_units(rows["g"]["seconds"], 1.99) / SH.UNIT, rec["studies"]["g"])
    for k, r in receipts.items():
        if k == "e":
            continue
        check(abs(rec["studies"][k]["usd"] - r["cost_usd"]) < 1e-9, (k, rec["studies"].get(k), r))
    check(rec["studies"]["e"]["usd"] == 0.0, rec["studies"]["e"])
    check(rec["shared_idle"]["usd"] >= 0, rec["shared_idle"])
    REPORT["receipt"] = dict(total_usd=rec["total_usd"], shared_idle=rec["shared_idle"],
                             studies={k: v["usd"] for k, v in rec["studies"].items()}, check=rec["check"])
    REPORT["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(work, "smoke_shared_host_report.json"), "w") as fh:
        json.dump(REPORT, fh, indent=1, default=str)
    print(json.dumps(REPORT["receipt"], indent=1))
    print("SMOKE OK")
    return REPORT


if __name__ == "__main__":
    main()
