"""CPU smoke test of the GPU board and a warm-host hand-over between two sessions (gpu_board.py, gpu_handoff.py).

  INTERPLAB_TEST=1 python -m interplab.infra.smoke_gpu_board --work runs/smoke_gpu_board

No GPU, no API call, no paid anything. Sessions are separate processes with separate work directories; they share one
bare git repo (the board remote) and one mocked Lambda account (a JSON file listing instances). The GPU host is the
emulated shared host (``nm_shared.py serve`` with a stub model, as in smoke_shared_host). Phases:

  1  race:      two processes claim the 6th slot at once (5 instances live): exactly one wins
  2  hand-over: session "alpha" claims, starts a host, runs a study, offers the idle host and watches the offer;
                session "beta" (same code) takes it, attaches its own stand-in controller and watchdog, runs a study
                on the same host, closes it; session "gamma" (other code) is refused with reasons
  3  checks:    the host was never unwatched, the offerer stopped its stand-ins only after the taker's attached record,
                the receipts of both sides add up to the host's whole cost

Writes <work>/smoke_gpu_board_report.json and prints SMOKE OK.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from interplab.common import io as cio
from interplab.infra import gpu_board as GB
from interplab.infra import gpu_handoff as H
from interplab.infra import shared_host as SH
from interplab.smoke import common
from interplab.smoke import smoke_shared_host as S

FILES = lambda: SH.host_job_files() + [S.ECHO, S.STUB]   # noqa: E731


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def fake_lambda(path):
    return cio.read_json(path, [], missing_ok=True)


def add_instance(path, iid, name):
    rows = fake_lambda(path)
    rows.append(dict(id=iid, status="active", name=name))
    cio.write_json(path, rows)


def wait_for(fn, what, limit=90.0, step=0.3):
    t0 = time.time()
    while time.time() - t0 < limit:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise AssertionError(f"timed out waiting for {what}")


def board_for(a, slug):
    return GB.Board(a.remote, slug, os.path.join(a.work, slug, "board_clone"), branch=a.branch, log=lambda *x: None)


# ------------------------------------------------------------------------------------------------ roles
def role_racer(a):
    b = board_for(a, a.session)
    wait_for(lambda: os.path.exists(os.path.join(a.work, "go")), "go", 30)
    try:
        c = b.claim_launch("race", "h100", rows=fake_lambda(a.lam))
        out = dict(session=a.session, won=True, claim=c["claim_id"], conflicts=b.conflicts)
    except GB.BoardRefused as e:
        out = dict(session=a.session, won=False, why=str(e), conflicts=b.conflicts)
    cio.write_json(os.path.join(a.work, f"race_{a.session}.json"), out)


def role_offerer(a, auto=False):
    common.run_rules()
    work = os.path.join(a.work, a.session)
    board = board_for(a, a.session)
    files = FILES()
    host_dir = os.path.join(work, "shared")
    host = SH.SharedHost(host_dir, sleep=S.fast_sleep, log=lambda *x: None)
    claim = board.claim_launch("STEP-A", "local", rows=fake_lambda(a.lam))   # the count rule before any launch
    settings = dict(poll_seconds=0.2, progress_every_s=1.0, kill_grace_s=5.0, slot_idle_minutes=0.5, loader_module="nm_shared_stub")
    host.start("local", S.study_cfg("sdpa"), max_minutes=20, reserved_usd=1.0, hourly_usd=1.99, idle_minutes=3.0,
               python=sys.executable, files=files, settings=settings)
    iid = f"local-{host.run_id()}"
    board.record_instance(claim["claim_id"], iid, step="STEP-A", gpu_type="local", deadline_unix=host.deadline_unix(), hourly_usd=1.99)
    add_instance(a.lam, iid, "gpu-a")
    tr, _ = S.transport(work, "a", S.study_cfg("sdpa"), host_dir, files)
    tr.open()
    touched = tr.run("touch", {"s": "a"})
    tr.close()
    registry = os.path.join(work, "WARM_REGISTRY.json")
    t_offer = time.time()
    offer = H.offer_host(board, host_dir, step="STEP-A", warm_until=t_offer + a.warm_s, registry=registry)
    helpers = dict(host.state().get("helpers") or {})
    sfx = "_auto" if auto else ""
    watcher = None
    cio.write_json(os.path.join(a.work, f"offer_posted{sfx}.json"), dict(offer=offer["offer_id"], t=t_offer))
    if auto:     # no manual command: the detached watcher (what WarmHost.leave starts) hands the host over
        watcher = H.start_watcher(host_dir, t_offer + a.warm_s)
        wait_for(lambda: [o for o in board.read(include_expired=True)["offers"] if o["offer_id"] == offer["offer_id"]][0]["state"]
                 == "handed_off", "the watcher's hand-over", 150)
        wait_for(lambda: not H.helper_up(watcher["pid"]), "the watcher to exit", 30)
    else:
        H.serve(board, host_dir, poll_s=0.3, registry=registry, log=lambda *x: None)
    st = host.state()
    mine = H.receipt_lines(board, host_dir, offer["offer_id"])
    final = [o for o in board.read(include_expired=True)["offers"] if o["offer_id"] == offer["offer_id"]][0]
    cio.write_json(os.path.join(a.work, f"report_offerer{sfx}.json"), dict(
        watcher=watcher, watcher_file_left=os.path.exists(os.path.join(host_dir, H.WATCHER_FILE)), touched=touched["serial"], offer=offer["offer_id"], helpers=helpers, record_status=st["status"],
        helpers_up_after={k: H.helper_up(v) for k, v in helpers.items()}, final_offer=final, receipt=mine,
        warm_registry_left=[e["dir"] for e in H.W.read(registry)], launch_unix=host.started_unix()))


def role_taker(a, identity_changed=False, auto=False):
    common.run_rules()
    work = os.path.join(a.work, a.session)
    board = board_for(a, a.session)
    files = FILES()
    cfg = S.study_cfg("sdpa")
    manifest, pins = SH.manifest(files), {k: cfg[k] for k in SH.PIN_KEYS}
    if identity_changed:
        manifest = dict(manifest, **{"nm_shared.py": "0" * 64})
    offer = wait_for(lambda: (board.offers() or [None])[0], "an offer")
    host_dir = os.path.join(work, "shared")
    registry = os.path.join(work, "WARM_REGISTRY.json")
    if identity_changed:
        try:
            H.take(board, offer["offer_id"], host_dir, reserved_usd=2.0, step="STEP-W", identity=(manifest, pins), log=lambda *x: None)
            out = dict(refused=False)
        except H.TakeRefused as e:
            out = dict(refused=True, why=str(e), own_takes=sum(1 for k in board.read(include_expired=True)["takes"] if k["session"] == a.session))
        cio.write_json(os.path.join(a.work, "report_mismatch.json"), out)
        return
    t0 = time.time()
    if auto:     # the study's launch path: look at the board first, no `take` command
        logs = []
        out = H.auto_take(board, files=files, cfg=cfg, step="STEP-B", reserved_usd=2.0, max_minutes=20, batch_minutes=1, workdir=work,
                          bound_s=120.0, registry=registry, log=logs.append, tick=lambda: time.sleep(0.3))
        check(out is not None, f"auto take found the offer: {logs}")
        host_dir = out["dir"]
    else:
        out = H.take(board, offer["offer_id"], host_dir, reserved_usd=2.0, step="STEP-B", identity=(manifest, pins),
                     tick=lambda: time.sleep(0.3), registry=registry, log=lambda *x: None)
    host = SH.SharedHost(host_dir, sleep=S.fast_sleep, log=lambda *x: None)
    helpers = dict(host.state().get("helpers") or {})
    tr, _ = S.transport(work, "b", S.study_cfg("sdpa"), host_dir, files)
    tr.open()
    touched = tr.run("touch", {"s": "b"})
    echoed = tr.run("echo", {"s": "b"})
    tr.close()
    up_during = {k: H.helper_up(v) for k, v in helpers.items()}
    host.close()
    mine = H.receipt_lines(board, host_dir, out["offer"])
    for pid in helpers.values():
        H.kill_pid(pid, expect=H.HELPER_MARK)
    cio.write_json(os.path.join(a.work, "report_taker_auto.json" if auto else "report_taker.json"), dict(
        take=out, take_seconds=round(time.time() - t0, 2), touched=touched["serial"], echo_ok=bool(echoed),
        helpers=helpers, helpers_up_during_study=up_during, receipt=mine, slot_numbers=[r["n"] for r in host.queue()]))


# ------------------------------------------------------------------------------------------------ the parent
def spawn(a, role, session, extra=()):
    env = common.run_env()
    env.update({GB.ENV_BOARD: a.remote, GB.ENV_SESSION: session, GB.ENV_BRANCH: a.branch,
                GB.ENV_DIR: os.path.join(a.work, session, "board_clone")})
    log = open(os.path.join(a.work, f"{role}_{session}.log"), "w")
    return subprocess.Popen([sys.executable, "-m", "interplab.infra.smoke_gpu_board", "--role", role, "--session", session,
                             "--work", a.work, "--remote", a.remote, "--lam", a.lam, "--branch", a.branch, *extra],
                            env=env, stdout=log, stderr=subprocess.STDOUT, cwd=common.ROOT)


def finish(procs, limit=240):
    t0 = time.time()
    for name, p in procs.items():
        try:
            p.wait(max(1, limit - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            raise AssertionError(f"{name} did not finish in {limit} s")
        check(p.returncode == 0, f"{name} exited {p.returncode}; see its .log in the work dir")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/smoke_gpu_board")
    ap.add_argument("--role", default="parent", choices=["parent", "racer", "offerer", "taker", "mismatch", "auto_offerer", "auto_taker"])
    ap.add_argument("--session", default="")
    ap.add_argument("--remote", default="")
    ap.add_argument("--lam", default="")
    ap.add_argument("--branch", default=GB.BRANCH)
    ap.add_argument("--warm-s", dest="warm_s", type=float, default=300.0)
    a = ap.parse_args(argv)
    a.work = os.path.abspath(a.work)
    os.environ["INTERPLAB_MAX_INSTANCES"] = "6"   # phase 1 races for the 6th slot; the user's setting is not under test
    if a.role == "racer":
        return role_racer(a)
    if a.role == "offerer":
        return role_offerer(a)
    if a.role == "auto_offerer":
        return role_offerer(a, auto=True)
    if a.role in ("taker", "mismatch", "auto_taker"):
        return role_taker(a, identity_changed=a.role == "mismatch", auto=a.role == "auto_taker")
    common.run_rules()
    work = common.work_dir(a.work)
    a.work = work
    a.remote, a.lam = os.path.join(work, "board_remote.git"), os.path.join(work, "lambda.json")
    subprocess.run(["git", "init", "-q", "--bare", a.remote], check=True)
    cio.write_json(a.lam, [dict(id=f"x{i}", status="active", name=f"other{i}") for i in range(5)])
    report = {}

    # 1  the race for the 6th slot (a separate branch, so its claims do not count in phase 2)
    race = argparse.Namespace(**dict(vars(a), branch="gpu-board-race"))
    procs = {s: spawn(race, "racer", s) for s in ("alpha", "beta")}
    time.sleep(3.0)
    open(os.path.join(work, "go"), "w").close()
    finish(procs, 120)
    res = {s: cio.read_json(os.path.join(work, f"race_{s}.json")) for s in procs}
    check(sorted(r["won"] for r in res.values()) == [False, True], f"exactly one claimer wins the 6th slot: {res}")
    report["race"] = res
    cio.write_json(a.lam, [dict(id=f"x{i}", status="active", name=f"other{i}") for i in range(4)])   # 4 live for phase 2

    # 2  the hand-over
    t0 = time.time()
    off = spawn(a, "offerer", "alpha", ("--warm-s", "300"))
    wait_for(lambda: os.path.exists(os.path.join(work, "offer_posted.json")), "the offer", 120)
    procs = {"beta": spawn(a, "taker", "beta"), "gamma": spawn(a, "mismatch", "gamma")}
    procs["alpha"] = off
    finish(procs, 240)
    A, B = (cio.read_json(os.path.join(work, f"report_{r}.json")) for r in ("offerer", "taker"))
    W = cio.read_json(os.path.join(work, "report_mismatch.json"))

    # 3  checks
    check(W["refused"] and "core host file differs" in W["why"] and W["own_takes"] == 0, f"the other-code taker is refused: {W}")
    fo = A["final_offer"]
    check(fo["state"] == "handed_off" and fo["granted_to"] == "beta", fo)
    check(fo["taker_attached_at"] <= fo["offerer_stopped_helpers_at"], "the offerer stopped before the taker had attached")
    check(all(A["helpers_up_after"][k] is False for k in A["helpers"]), f"the offerer's stand-ins should be stopped: {A['helpers_up_after']}")
    check(all(B["helpers_up_during_study"][k] for k in B["helpers"]), f"the taker's stand-ins run during its study: {B}")
    check(set(A["helpers"].values()).isdisjoint(B["helpers"].values()), "the two sides must watch with their own processes")
    check(A["record_status"] == "handed_off" and not A["warm_registry_left"], A)
    check(B["take"]["offerer_confirmed"] and B["echo_ok"], B)
    check(B["slot_numbers"] == [2], f"the taker's receipts cover only its own slot: {B['slot_numbers']}")
    Hh = B["take"]["handoff_unix"]
    check(abs(A["receipt"]["handoff_unix"] - Hh) < 1e-6 and A["receipt"]["role"] == "offerer" and B["receipt"]["role"] == "taker", "one instant")
    host_end = Hh + B["receipt"]["total_usd"] / 1.99 * 3600
    whole = (host_end - A["launch_unix"]) / 3600 * 1.99
    check(abs(A["receipt"]["total_usd"] + B["receipt"]["total_usd"] - whole) < 5e-4,
          f"receipts {A['receipt']['total_usd']} + {B['receipt']['total_usd']} vs whole {whole}")
    check(A["receipt"]["check"]["ok"] and B["receipt"]["check"]["ok"], "shares plus idle add up on both sides")
    # 4  fully automatic: a second session starts a study and lands on the first one's warm host, no manual command
    auto = argparse.Namespace(**dict(vars(a), branch="gpu-board-auto"))
    cio.write_json(a.lam, [dict(id=f"x{i}", status="active", name=f"other{i}") for i in range(4)])
    off2 = spawn(auto, "auto_offerer", "alpha-auto", ("--warm-s", "300"))
    wait_for(lambda: os.path.exists(os.path.join(work, "offer_posted_auto.json")), "the automatic offer", 120)
    tk2 = spawn(auto, "auto_taker", "beta-auto")
    finish({"alpha-auto": off2, "beta-auto": tk2}, 240)
    AA, BA = (cio.read_json(os.path.join(work, f"report_{r}_auto.json")) for r in ("offerer", "taker"))
    check(BA["take"]["path"].startswith("took offer ") and BA["take"]["offerer_confirmed"] and BA["echo_ok"], f"auto take: {BA['take']}")
    check(AA["final_offer"]["state"] == "handed_off" and AA["final_offer"]["granted_to"] == "beta-auto", AA["final_offer"])
    check(AA["watcher"] and not AA["watcher_file_left"], f"the watcher ended and removed its record: {AA['watcher']}")
    check(all(v is False for v in AA["helpers_up_after"].values()) and all(BA["helpers_up_during_study"].values()), "helpers moved over")
    check(abs(AA["receipt"]["handoff_unix"] - BA["take"]["handoff_unix"]) < 1e-6, "one instant (automatic path)")
    report["automatic"] = dict(path=BA["take"]["path"], take_seconds=BA["take_seconds"], watcher_pid=AA["watcher"]["pid"])
    final = GB.Board(a.remote, "alpha", os.path.join(work, "alpha", "board_clone"), branch=a.branch).read(include_expired=True)
    check(not any("://" in json.dumps(d) for d in final["sessions"].values()), "no link on the board")
    report.update(offerer=dict(helpers=A["helpers"], receipt_total=A["receipt"]["total_usd"], offer_state=fo["state"]),
                  taker=dict(take_seconds=B["take_seconds"], receipt_total=B["receipt"]["total_usd"], slot_numbers=B["slot_numbers"]),
                  mismatch=W, seconds=round(time.time() - t0, 1))
    cio.write_json(os.path.join(work, "smoke_gpu_board_report.json"), report)
    print(json.dumps(report, indent=1, default=str))
    print("SMOKE OK")
    return report


if __name__ == "__main__":
    main()
