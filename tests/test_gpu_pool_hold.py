"""Hold on fail: a failed health check keeps the booted GPU (``Pool.hold_on_fail``, ``interplab.exp run --hold-on-fail``).

Toy hosts only: no GPU, no network, no money. Holds last fractions of a minute (a 0.02 min hold is 1.2 s), so each test
takes a second or two; the pool's ``now``/``sleep`` stay real because the emulated hosts are real threads.
"""
import json
import os
import threading
import time

import pytest

from interplab.common import io as cio
from interplab.core import job_util
from interplab.exp import cli as exp_cli
from interplab.exp import ops as O
from interplab.exp import warm as WM
from interplab.exp.spec import spec_hash
from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from interplab.host import nm_exp_ops, nm_orders
from test_exp_framework import POOL_STUDY, exp_for, gpu_doc, make_study, pool_compute, quiet  # noqa: F401
from test_gpu_pool import Rig, all_done, no_leftover_hosts, wait_for  # noqa: F401  (the fixture is autouse)

TOY_REL = os.path.relpath(TOY.FIXTURE, job_util.ROOT)
FIXED = '''"""The fixed toy handler: same as the fixture, but every result says ``fixed``."""
import os
import time


def pool_toy(order, ctx):
    for u in order["args"]["units"]:
        if os.path.exists(os.path.join(ctx.out_dir, "STOP")):
            return
        time.sleep(float(u.get("sleep_s", 0.05)))
        ctx.write(f"{u['part']}.json", dict(unit_id=u["unit_id"], fixed=True))


HANDLERS = {"pool_toy": pool_toy}
'''


def buggy(order, ctx):
    """The host-side bug: results say ``bug``."""
    for u in order["args"]["units"]:
        if os.path.exists(os.path.join(ctx.out_dir, "STOP")):
            return
        time.sleep(float(u.get("sleep_s", 0.05)))
        ctx.write(f"{u['part']}.json", dict(unit_id=u["unit_id"], bug=True))


def fixed_checkout(tmp_path):
    """A fresh checkout holding only the fixed toy handler (the upload skips job files a checkout does not have)."""
    d = tmp_path / "fresh"
    dst = d / TOY_REL
    dst.parent.mkdir(parents=True)
    dst.write_text(FIXED)
    return str(d)


def held_rig(tmp_path, n=30, **over):
    """A one-GPU hold-open pool on a host that has the bug, running in a thread, with 3+ units done."""
    over.setdefault("batch_minutes", 40)
    over.setdefault("cancel_grace_s", 5)
    over.setdefault("hold", True)
    rig = Rig(tmp_path, [0], n=n, sleep_s=0.05, **over)
    inner = rig.factory

    def factory(wid):
        b = inner(wid)
        b.handlers = {"pool_toy": buggy}
        return b
    rig.pool.backend_factory = factory
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 3)
    return rig, t, out


def hold_settled(rig):
    c = rig.pool.queue.counts()
    return rig.pool.held() and c["claimed"] == 0 and nm_orders.CUT_NAME in rig.pool.workers["w01"].hs.sent


def test_hold_zero_cancels_and_closes_as_before(tmp_path):
    rig, t, out = held_rig(tmp_path)
    assert rig.pool.hold_on_fail("health check failed: error_share = 1", 0) is None
    wait_for(lambda: rig.pool.workers["w01"].state == "closed", timeout=10)
    t.join(10)
    w = rig.pool.workers["w01"]
    assert w.reason == "cancelled" and not rig.pool.held()
    assert not os.path.exists(os.path.join(rig.work, "HOLD"))
    assert os.path.exists(os.path.join(rig.work, "STOP")) and os.path.exists(os.path.join(rig.work, "CANCEL"))
    assert rig.backends[0].closed == [w.session.info["run_id"]]


def test_hold_keeps_the_worker_live_and_the_units_pending(tmp_path):
    rig, t, out = held_rig(tmp_path)
    first = sorted(u for u in rig.pool.queue.order if rig.pool.queue.state_of(u) == "done")[0]
    doc = rig.pool.hold_on_fail("health check failed: error_share = 1", 5, requeue=[first])
    assert doc and doc["workers"] == ["w01"] and doc["hourly_usd"] == 2.0 and doc["requeued"] == [first]
    wait_for(lambda: hold_settled(rig))
    time.sleep(0.2)                                            # the worker idles; it does not leave or claim
    w, q = rig.pool.workers["w01"], rig.pool.queue
    assert w.state == "live" and w.reason is None and t.is_alive() and w.alive()
    assert q.state_of(first) == "pending" and q.counts()["claimed"] == 0 and q.counts()["failed"] == 0
    assert q.counts()["pending"] > 20 and rig.gate.taken == 1 and rig.backends[0].closed == []
    assert not os.path.exists(os.path.join(rig.work, "STOP"))
    assert rig.pool.status()["hold"]["reason"].startswith("health check failed")
    rig.pool.cancel("test over")
    t.join(10)


def test_resume_reuploads_the_code_and_finishes_the_units_on_the_same_host(tmp_path):
    rig, t, out = held_rig(tmp_path)
    first = sorted(u for u in rig.pool.queue.order if rig.pool.queue.state_of(u) == "done")[0]
    assert rig.results(first)["bug"] is True
    rig.pool.hold_on_fail("health check failed", 5, requeue=[first])
    wait_for(lambda: hold_settled(rig))
    run_id = rig.pool.workers["w01"].session.info["run_id"]
    bad = rig.pool.resume(str(tmp_path / "no_such_checkout"))             # nothing to upload: still held
    assert bad["ok"] is False and "no job code files" in str(bad["errors"]) and rig.pool.held()
    res = rig.pool.resume(fixed_checkout(tmp_path))
    assert res == dict(ok=True, errors={}) and not rig.pool.held()
    wait_for(lambda: all_done(rig))
    w = rig.pool.workers["w01"]
    assert w.state == "live" and w.session.info["run_id"] == run_id and rig.gate.taken == 1   # same host, no relaunch
    host = rig.my_hosts()[0]
    assert "nm_pool_toy.py" in host.jlist() and nm_orders.reloaded_name(1) in host.jlist()
    assert rig.results(first).get("fixed") is True                        # the failed unit ran again on the fixed code
    assert rig.results("u029")["fixed"] is True
    assert sum(1 for u in rig.pool.queue.order if rig.results(u).get("bug")) >= 2   # earlier good-enough results stay
    assert nm_orders.CUT_NAME not in host.jlist()                         # the host dropped the cut file
    assert cio.read_json(os.path.join(w.dir, "code_uploads.json"))["nm_pool_toy.py"]
    rig.pool.release_hold()
    t.join(10)
    assert not t.is_alive() and out["summary"]["units"]["done"] == 30
    assert out["summary"]["held_minutes"] > 0


def test_resume_refuses_code_with_a_key_or_a_interplab_import_and_sends_nothing(tmp_path, monkeypatch):
    """A resume puts new code on a live paid host: it gets the launch checks (key scan, host-file checks) first."""
    secret = "sk-" + "live-resume-test-value-0123456789"      # built from parts: no key-shaped text in the file
    monkeypatch.setenv("HF_TOKEN", secret)
    rig, t, out = held_rig(tmp_path)
    rig.pool.hold_on_fail("health check failed", 5, requeue=[])
    wait_for(lambda: hold_settled(rig))
    host = rig.my_hosts()[0]
    before = sorted(host.jlist())
    cases = {"leak": FIXED + f"\nNOTE = {secret!r}\n",                     # the value of a key variable
             "named": FIXED + "\nKEY = os.environ.get('HF_TOKEN')\n",       # a host file that reads a key variable
             "pkg": FIXED.replace("import time\n", "import time\nfrom interplab.common import io\n")}
    for name, text in cases.items():
        d = tmp_path / name / TOY_REL
        d.parent.mkdir(parents=True)
        d.write_text(text)
        res = rig.pool.resume(str(tmp_path / name))
        err = str(res["errors"])
        assert res["ok"] is False and "refused: nothing was uploaded" in err and rig.pool.held(), (name, res)
        assert secret not in err                                           # the value is never echoed
        assert sorted(host.jlist()) == before                               # nothing uploaded, no reload asked for
    assert "holds the value of HF_TOKEN" in str(rig.pool.workers["w01"]._apply_resume(str(tmp_path / "leak")))
    res = rig.pool.resume(fixed_checkout(tmp_path))                       # clean code still resumes
    assert res == dict(ok=True, errors={}) and not rig.pool.held()
    rig.pool.release_hold()
    t.join(10)


def test_resume_scans_the_bytes_it_sends_not_the_file_on_disk(tmp_path, monkeypatch):
    """The checks run on the bytes already read for sending. A file swapped on disk while the scan runs (here: a clean
    copy put back after the leaky one was read) cannot carry a key to the host."""
    secret = "sk-" + "live-resume-race-value-0123456789"      # built from parts: no key-shaped text in the file
    monkeypatch.setenv("HF_TOKEN", secret)
    rig, t, out = held_rig(tmp_path)
    rig.pool.hold_on_fail("health check failed", 5, requeue=[])
    wait_for(lambda: hold_settled(rig))
    host = rig.my_hosts()[0]
    before = sorted(host.jlist())
    leaky = tmp_path / "swap" / TOY_REL
    leaky.parent.mkdir(parents=True)
    leaky.write_text(FIXED + f"\nNOTE = {secret!r}\n")
    real, swaps = GP.resume_code_problems, []

    def swap_then_scan(adapter, files, env=None):
        leaky.write_text(FIXED)                                            # the disk now holds a clean file
        swaps.append([name for name, _ in files])
        return real(adapter, files, env)
    monkeypatch.setattr(GP, "resume_code_problems", swap_then_scan)
    res = rig.pool.resume(str(tmp_path / "swap"))
    assert swaps and res["ok"] is False and rig.pool.held(), res
    assert "refused: nothing was uploaded" in str(res["errors"]) and secret not in json.dumps(res)
    assert any("holds the value of HF_TOKEN" in line for lines in res["problems"].values() for line in lines)
    assert sorted(host.jlist()) == before                                  # nothing uploaded, no reload asked for
    for name in host.jlist():
        assert secret.encode() not in host.jget(name, True), name
    monkeypatch.setattr(GP, "resume_code_problems", real)
    res = rig.pool.resume(fixed_checkout(tmp_path))                       # clean code still resumes
    assert res == dict(ok=True, errors={}) and not rig.pool.held()
    rig.pool.release_hold()
    t.join(10)


def test_resume_code_problems_reads_only_the_bytes_given(tmp_path):
    """No file is opened: a name and its bytes are all the checks see."""
    env = {"HF_TOKEN": "hf-value-for-the-bytes-test-0123"}
    adapter = object()                                                     # no host config: the kit's own lists
    clean = GP.resume_code_problems(adapter, [("nm_x.py", b"X = 1\n")], env)
    assert clean == []
    got = GP.resume_code_problems(adapter, [("nm_x.py", b"X = 'hf-value-for-the-bytes-test-0123'\n"),
                                            ("nm_y.py", b"from interplab.common import io\n"),
                                            ("notes.txt", b"import interplab  # not Python: only the key scan\n")], env)
    assert got == ["nm_x.py: holds the value of HF_TOKEN", "nm_y.py:1: imports from interplab.common"], got
    assert "does not parse" in GP.resume_code_problems(adapter, [("nm_z.py", b"def (:\n")], env)[0]


def test_a_hold_that_times_out_closes_and_terminates_and_writes_the_receipt(tmp_path):
    rig, t, out = held_rig(tmp_path)
    t0 = time.time()
    rig.pool.hold_on_fail("health check failed", 0.02)                     # 1.2 s
    wait_for(lambda: rig.pool.workers["w01"].state == "closed", timeout=10)
    t.join(10)
    assert not t.is_alive() and 0.8 < time.time() - t0 < 6
    w = rig.pool.workers["w01"]
    assert w.reason == "hold timed out" and w.closed_ok and rig.gate.taken == 1       # no replacement launched
    assert rig.backends[0].closed == [w.session.info["run_id"]]
    assert os.path.exists(os.path.join(rig.work, "STOP")) and not os.path.exists(os.path.join(rig.work, "HOLD"))
    rec = cio.read_json(os.path.join(rig.work, "receipts", "w01.json"))
    assert rec["held_minutes"] >= 0.01 and rec["hold_usd"] > 0 and rec["reason"] == "hold timed out"
    pr = cio.read_json(os.path.join(rig.work, "pool_receipt.json"))
    assert pr["held_minutes"] == pytest.approx(rec["held_minutes"]) and pr["hold_usd"] == rec["hold_usd"]
    assert pr["holds"][0]["outcome"] == "timeout" and pr["total_usd"] >= pr["hold_usd"]
    assert out["summary"]["hold_usd"] == pr["hold_usd"] and out["summary"]["left"] > 0


def test_release_closes_the_held_host_at_once(tmp_path):
    rig, t, out = held_rig(tmp_path)
    rig.pool.hold_on_fail("health check failed", 20)
    wait_for(lambda: hold_settled(rig))
    t0 = time.time()
    rig.pool.cancel("released by the user")
    wait_for(lambda: rig.pool.workers["w01"].state == "closed", timeout=10)
    t.join(10)
    assert time.time() - t0 < 3 and rig.pool.workers["w01"].reason in ("stop file", "cancelled")
    assert rig.backends[0].closed and not rig.pool.held()


def test_a_hold_never_runs_past_the_hosts_deadline(tmp_path):
    rig, t, out = held_rig(tmp_path, max_minutes=30)
    w = rig.pool.workers["w01"]
    w.host.time_left = lambda: 130.0                                       # 2 min 10 s left on the host
    doc = rig.pool.hold_on_fail("health check failed", 20)
    assert doc["minutes"] == pytest.approx(10 / 60, abs=0.01)             # time left minus the 120 s margin
    w.host.time_left = lambda: 60.0                                        # no room left: a plain cancel
    rig.pool.cancel("test over")
    t.join(10)
    (tmp_path / "b").mkdir()
    rig2, t2, _ = held_rig(tmp_path / "b")
    rig2.pool.workers["w01"].host.time_left = lambda: 100.0
    assert rig2.pool.hold_on_fail("health check failed", 20) is None
    t2.join(10)


# ------------------------------------------------------------------------------------------------ interplab/exp
@pytest.fixture
def toy_op_flag(monkeypatch):
    flag = dict(bug=True)

    def toy(unit, ctx):
        time.sleep(0.02)
        if flag["bug"] and unit["args"]["i"] < 2:
            raise RuntimeError("planted host-side bug")
        return dict(worker=ctx.run_id, i=unit["args"]["i"], fixed=not flag["bug"]), None
    monkeypatch.setitem(O.OPS, "toy", O.OpSpec("toy"))
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", toy)
    yield flag
    for h in list(TOY.ToyBackend.HOSTS.values()):
        h.kill()
    TOY.ToyBackend.HOSTS.clear()


def exp_run(tmp_path, hold_minutes, units=12):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5, after_units=2)])
    sp = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", f"per_wave = 1, {units}"))
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    exp.hold_on_fail_minutes, exp.hold_poll_s, exp.spec_path = hold_minutes, 0.05, sp
    comp, launches = pool_compute(tmp_path, 1, [0.0], batch_minutes=60, cancel_grace_s=5)
    box = {}

    def go():
        box["out"] = exp.run(comp)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return exp, comp, launches, t, box


def test_exp_hold_on_fail_then_resume_finishes_on_the_same_gpu(tmp_path, toy_op_flag, capsys):
    msgs = []
    exp, comp, launches, t, box = None, None, None, None, None
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5, after_units=2)])
    sp = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", "per_wave = 1, 12"))
    exp = exp_for(tmp_path, sp, log=msgs.append)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    exp.hold_on_fail_minutes, exp.hold_poll_s, exp.spec_path = 5.0, 0.05, sp
    comp, launches = pool_compute(tmp_path, 1, [0.0], batch_minutes=60, cancel_grace_s=5)
    box = {}
    t = threading.Thread(target=lambda: box.update(out=exp.run(comp)), daemon=True)
    t.start()
    wait_for(lambda: any("HOST HELD" in str(m) for m in msgs), timeout=15)
    line = next(str(m) for m in msgs if "HOST HELD" in str(m))
    assert "min," in line and "0.86 USD/h" in line and f"interplab.exp resume {sp} --code-dir" in line \
        and f"interplab.exp release {sp}" in line and "until " in line
    wait_for(lambda: comp.pool.queue.counts()["claimed"] == 0)
    assert t.is_alive() and comp.held() and comp.pool.workers["w01"].state == "live"
    assert comp.pool.queue.counts()["pending"] >= 2                       # failed and cut units are pending again
    assert os.listdir(exp.raw.path("failed_results"))                     # the failed results were kept aside
    toy_op_flag["bug"] = False                                            # the fix
    cio.write_json(exp.raw.path("RESUME"), dict(code_dir=job_util.ROOT))  # what `interplab.exp resume` writes
    wait_for(lambda: os.path.exists(exp.raw.path("RESUME_RESULT")), timeout=60)
    assert cio.read_json(exp.raw.path("RESUME_RESULT"))["ok"] is True
    t.join(20)
    assert not t.is_alive()
    out = box["out"]
    assert out["cancelled"] is None and out["done"] == 12 and len(launches) == 1
    res = [exp.raw.result(f"w000_u{i:04d}") for i in range(12)]
    assert all(r["status"] == "ok" for r in res) and all(r["fixed"] for r in res[:2])
    assert out["summary"]["held_minutes"] > 0 and out["summary"]["hold_usd"] >= 0   # cents of a hold this short round away


def test_exp_hold_timeout_ends_the_run_as_a_plain_cancel(tmp_path, toy_op_flag):
    exp, comp, launches, t, box = exp_run(tmp_path, 0.02)
    t.join(20)
    assert not t.is_alive()
    out = box["out"]
    # units 0 and 1 fail, the rest pass: a third unit can land before the check, so the share is 1 or 0.667 (both > 0.5)
    assert out["cancelled"].startswith("health check failed: error_share = ") and out["done"] < 12
    w = comp.pool.workers["w01"]
    assert w.state == "closed" and w.reason == "hold timed out" and len(launches) == 1
    assert out["summary"]["held_minutes"] > 0


def test_exp_release_closes_the_held_host_now(tmp_path, toy_op_flag):
    exp, comp, launches, t, box = exp_run(tmp_path, 20)
    wait_for(lambda: comp.pool is not None and comp.pool.held() and comp.pool.queue.counts()["claimed"] == 0, timeout=15)
    time.sleep(0.2)
    open(exp.raw.path("RELEASE"), "w").write("release\n")                 # what `interplab.exp release` writes
    t0 = time.time()
    t.join(15)
    assert not t.is_alive() and time.time() - t0 < 5
    assert box["out"]["cancelled"].startswith("health check failed")
    assert comp.pool.workers["w01"].state == "closed"


def test_a_held_host_is_flagged_in_its_raw_folder_and_listed_by_warm_status_until_it_ends(tmp_path, toy_op_flag, monkeypatch, capsys):
    monkeypatch.setenv("INTERPLAB_EXP_HELD_REGISTRY", str(tmp_path / "HELD_REGISTRY.json"))
    monkeypatch.setenv("INTERPLAB_EXP_WARM_REGISTRY", str(tmp_path / "WARM_REGISTRY.json"))
    exp, comp, launches, t, box = exp_run(tmp_path, 20)
    # the flag file is written first and the registry row right after it: wait for both (the check below once ran
    # between the two writes when the machine was busy, and failed)
    wait_for(lambda: os.path.exists(exp.raw.path("HELD.json")) and WM.held_read(), timeout=15)
    held = cio.read_json(exp.raw.path("HELD.json"))
    assert held["reason"].startswith("health check failed") and held["until"] > held["since"] and held["instances"]
    assert held["release"] == f"python -m interplab.exp release {exp.spec_path}" and held["raw_root"] == exp.raw.root
    assert [e["raw_root"] for e in WM.held_read()] == [exp.raw.root]
    assert exp_cli.main(["warm", "status"]) == 0
    out = capsys.readouterr().out
    assert "HOST HELD: study " in out and "health check failed" in out and f"interplab.exp release {exp.spec_path}" in out
    assert exp_cli.main(["warm", "status", "--json"]) == 0
    assert any(r.get("held") for r in json.loads(capsys.readouterr().out))
    wait_for(lambda: comp.pool.held() and comp.pool.queue.counts()["claimed"] == 0, timeout=15)
    open(exp.raw.path("RELEASE"), "w").write("release\n")
    t.join(15)
    assert not t.is_alive()
    assert not os.path.exists(exp.raw.path("HELD.json")) and WM.held_read() == []
    assert exp_cli.main(["warm", "status"]) == 0 and "HOST HELD" not in capsys.readouterr().out


def test_exp_without_the_flag_cancels_as_before(tmp_path, toy_op_flag):
    exp, comp, launches, t, box = exp_run(tmp_path, 0.0)
    t.join(20)
    out = box["out"]
    assert out["cancelled"].startswith("health check failed") and comp.pool.workers["w01"].reason == "cancelled"
    assert os.path.exists(exp.raw.path("STOP")) and not os.path.exists(exp.raw.path("HOLD"))
    assert out["summary"]["held_minutes"] == 0


def test_cli_flags_and_commands(tmp_path, capsys):
    doc = gpu_doc()
    sp = make_study(tmp_path, doc)
    assert exp_cli.main(["release", sp]) == 0
    assert "RELEASE written" in capsys.readouterr().out
    assert exp_cli.main(["resume", sp, "--code-dir", str(tmp_path / "nope")]) == 1
    assert "is not a folder" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ a bug in nm_job itself
def test_resume_restarts_the_host_when_the_bug_was_in_the_core_job_writer(tmp_path, monkeypatch):
    """A bug in nm_job.py's writer, which a running host never re-reads. The fix goes up with the
    code, the host restarts in place (same GPU, same worker), the cut file is gone and the pending units finish."""
    def bad_writer(name, data):
        raise TypeError("planted: the writer rejects this value")
    monkeypatch.setattr(TOY.ToyHost, "DEFAULT_WRITER", bad_writer)

    def failing(order, ctx):                      # a unit whose result the writer rejects fails its order
        for u in order["args"]["units"]:
            if os.path.exists(os.path.join(ctx.out_dir, "STOP")):
                return
            time.sleep(float(u.get("sleep_s", 0.05)))
            ctx.write(f"{u['part']}.json", dict(unit_id=u["unit_id"], fixed=True))
    rig = Rig(tmp_path, [0], n=12, sleep_s=0.3, batch_minutes=40, cancel_grace_s=5, hold=True)
    inner = rig.factory

    def factory(wid):
        b = inner(wid)
        b.handlers = {"pool_toy": failing}
        return b
    rig.pool.backend_factory = factory
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.st.get("u000", {}).get("tries", 0) >= 1, timeout=10)    # the writer bug failed the first order
    # (the exp health check would fire here; the unit has one try left, and the retry's 0.3 s sleep is still running)
    doc = rig.pool.hold_on_fail("health check failed: error_share = 1 > max 0", 5)
    assert doc
    wait_for(lambda: rig.pool.held() and rig.pool.queue.counts()["claimed"] == 0)
    w = rig.pool.workers["w01"]
    host = rig.my_hosts()[0]
    assert w.state == "live" and host.restarts == 0 and rig.pool.queue.counts()["done"] == 0
    d = tmp_path / "fresh"
    core = d / "interplab" / "host" / "nm_job.py"
    core.parent.mkdir(parents=True)
    core.write_text("def check(name, data):\n    pass\n")                     # the fixed writer
    run_id = w.session.info["run_id"]
    res = rig.pool.resume(str(d))
    assert res == dict(ok=True, errors={})
    wait_for(lambda: all_done(rig), timeout=15)
    assert host.restarts == 1 and w.state == "live" and w.session.info["run_id"] == run_id and rig.gate.taken == 1
    assert nm_orders.CUT_NAME not in host.jlist() and cio.read_json(os.path.join(host.dir, nm_orders.reloaded_name(1)))["ok"]
    assert all(rig.results(u)["fixed"] for u in rig.pool.queue.order)
    # a second resume with the same files uploads nothing and does not restart again
    rig.pool.hold_on_fail("again", 5)
    wait_for(lambda: rig.pool.held())
    assert rig.pool.resume(str(d))["ok"] and host.restarts == 1
    rig.pool.release_hold()
    t.join(10)
    assert not t.is_alive()


def test_the_real_host_answers_a_restart_reload_then_exits_with_the_restart_code(tmp_path):
    """``nm_job.apply_reloads``: ack first, drop the cut file, exit 75 (``serve`` restarts the worker at no cost)."""
    from interplab.host import nm_job
    d = tmp_path / "job"
    d.mkdir()
    (d / nm_orders.CUT_NAME).write_text("cut\n")
    (d / nm_orders.reload_name(1)).write_text(json.dumps(dict(files=["nm_job.py"], restart=True)))
    with pytest.raises(SystemExit) as e:
        nm_job.apply_reloads(str(d), {}, None, set())
    assert e.value.code == nm_job.RESTART_RC == 75
    ack = json.load(open(d / nm_orders.reloaded_name(1)))
    assert ack["ok"] and ack["restarting"] and not (d / nm_orders.CUT_NAME).exists()
    seen = set()      # a restarted worker finds the answered request and does not restart again
    nm_job.apply_reloads(str(d), {}, None, {1} | seen)
