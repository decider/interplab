"""Keep-warm, off unless asked for (interplab/exp/warm.py, cli, compute.WarmAttach): the default rule, the registry, auto-attach,
``warm status`` and ``warm release``. A fake shared host (test_exp_hf_sync_warm): no GPU, no network, no money."""
import json
import os
import time
import types

import pytest

from interplab.common import io as cio
from interplab.exp import cli as exp_cli
from interplab.exp import compute as CP
from interplab.exp import warm as W
from test_exp_framework import POOL_STUDY, exp_for, gpu_doc, make_study, pool_compute, quiet, toy_op  # noqa: F401
from test_exp_hf_sync_warm import FakeSharedHost, warm_registry, warm_run  # noqa: F401
from test_gpu_pool import no_leftover_hosts  # noqa: F401  (autouse)


# ------------------------------------------------------------------------------------------------ the default rule
@pytest.mark.parametrize("kw,want", [
    (dict(), 0.0),                                                    # off unless --keep-warm MINUTES is given
    (dict(no_keep_warm=True), 0.0),                                   # --no-keep-warm: a harmless no-op now
    (dict(no_keep_warm=True, keep_warm=10.0), 0.0),
    (dict(keep_warm=10.0), 10.0),                                     # --keep-warm M overrides the minutes
    (dict(keep_warm=0.0), 0.0),
    (dict(backend="local"), 0.0),                                     # other backends: off, no error
    (dict(backend="pool-local"), 0.0),
    (dict(kind="cpu"), 0.0),
    (dict(max_gpus=2), 0.0),                                          # multi-GPU: off, no error
    (dict(keep_warm=10.0, max_gpus=2), 10.0),                         # asked for: the minutes, whatever else is set
    (dict(hold_on_fail=5.0), 0.0),                                    # an explicit hold-on-fail wins
    (dict(shared_host="runs/shared_h1"), 0.0),                        # an explicit --shared-host wins
    (dict(backend="pool-local", keep_warm=5.0), 5.0),                 # explicit works on pool-local too
])
def test_the_default_rule(kw, want):
    a = dict(backend="lambda", kind="gpu", max_gpus=1, keep_warm=None, no_keep_warm=False, hold_on_fail=0.0, shared_host=None)
    a.update(kw)
    assert W.resolve_keep_warm(a["backend"], a["kind"], a["max_gpus"], a["keep_warm"], a["no_keep_warm"],
                               a["hold_on_fail"], a["shared_host"], log=quiet) == want


def test_keep_warm_and_no_keep_warm_together_are_refused_by_the_parser():
    with pytest.raises(SystemExit):
        exp_cli.main(["run", "x.json", "--keep-warm", "5", "--no-keep-warm"])


class StubExp:
    def __init__(self, kind="gpu", max_gpus=1):
        h = types.SimpleNamespace(max_gpus=max_gpus, max_minutes=60.0, worst_hourly_usd=0.86)
        self.spec = types.SimpleNamespace(kind=kind, hardware=h, id="stub", models={})
        self.hold_on_fail_minutes = self.keep_warm_minutes = 0.0
        self.warm_attach = None
        self.compute = "unset"
        self.record = types.SimpleNamespace(folder="runs/exp/stub")

    def missing_lock_problems(self):
        return []

    def run(self, compute, amend=None):
        self.compute = compute
        return dict(cancelled=None)


def run_cli(monkeypatch, argv, exp=None):
    exp = exp or StubExp()
    monkeypatch.setattr(exp_cli, "load_experiment", lambda path: exp)
    monkeypatch.setattr(exp_cli, "_compute", lambda e, a, raw=None: "compute")
    monkeypatch.setattr(exp_cli, "hf_sync_cfg", lambda a, spec: None)
    monkeypatch.setenv("LAMBDA_CLOUD_API", "fake-not-a-key")        # past run's key check; nothing is launched here
    return exp_cli.main(["run", "s.json", *argv]), exp


LAM = ["--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "5", "--no-ledger"]   # the ledger gate has its own tests


def test_run_keeps_the_host_only_when_asked_and_the_flags_change_it(monkeypatch, capsys):
    rc, e = run_cli(monkeypatch, LAM)
    assert rc == 0 and e.keep_warm_minutes == 0.0 and e.warm_attach is None          # the default: off
    assert "starting a new warm host" not in capsys.readouterr().out
    rc, e = run_cli(monkeypatch, LAM + ["--keep-warm", "30"])
    assert rc == 0 and e.keep_warm_minutes == 30.0
    out = capsys.readouterr().out
    assert "starting a new warm host" in out and "30 min x 0.86 USD/h = 0.43 USD" in out      # worst-case idle at launch
    assert run_cli(monkeypatch, LAM + ["--no-keep-warm"])[1].keep_warm_minutes == 0.0
    assert run_cli(monkeypatch, LAM + ["--keep-warm", "12"])[1].keep_warm_minutes == 12.0
    assert run_cli(monkeypatch, ["--backend", "local", "--real-model"])[1].keep_warm_minutes == 0.0
    rc, e = run_cli(monkeypatch, LAM + ["--hold-on-fail", "5"])                   # the default never conflicts
    assert rc == 0 and e.keep_warm_minutes == 0.0 and e.hold_on_fail_minutes == 5.0
    rc, e = run_cli(monkeypatch, LAM + ["--shared-host", "runs/h1"])
    assert rc == 0 and e.keep_warm_minutes == 0.0 and e.warm_attach is None
    rc, e = run_cli(monkeypatch, LAM + ["--keep-warm", "10", "--hold-on-fail", "5"])   # two explicit flags still conflict
    assert rc == 1 and e.compute == "unset"


# ------------------------------------------------------------------------------------------------ registry
def entries():
    return W.read()


def test_a_warm_host_left_up_is_registered_and_release_clears_it(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    [e] = entries()
    assert e["dir"] == d and e["instance_id"] == "i-fake" and e["kind"] == "local" and e["study"] == "warm"
    assert e["raw_root"] == os.path.abspath(exp.raw.root) and e["minutes"] == 30.0 and e["worst_hold_usd"] == pytest.approx(1.5)
    assert e["deadline_unix"] > time.time() and e["until"] > time.time()
    doc = CP.release_warm(exp.raw.root, log=quiet, host_factory=FakeSharedHost)
    assert entries() == [] and st["status"] == "closed" and doc["termination_verified"] is True


def test_nothing_is_registered_after_a_cost_cap_or_too_little_time(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path, cancel=True)
    exp.run(comp)
    assert entries() == [] and st["status"] == "closed"
    exp, comp, st, d = warm_run(tmp_path, left_s=60.0, name="short")
    exp.run(comp)
    assert entries() == [] and st["status"] == "closed"


def test_stale_entries_are_dropped_and_the_file_is_cleaned(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    good = entries()[0]
    W.register(dict(good, dir=str(tmp_path / "vanished")))                       # no host.json there
    other = tmp_path / "closed"
    other.mkdir()
    (other / "host.json").write_text("{}")
    FakeSharedHost.STATE[str(other)] = dict(status="closed", starts=1, closes=1, left_s=9999.0, idle=None)
    W.register(dict(good, dir=str(other)))
    rows = W.live(host_factory=FakeSharedHost)
    assert [r["dir"] for _, r in rows] == [d]
    assert [e["dir"] for e in entries()] == [d]
    assert not (tmp_path / "vanished").exists()                                  # the check never creates a folder


def test_a_host_past_its_deadline_is_not_live(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    st["left_s"] = -5.0
    assert W.live(host_factory=FakeSharedHost) == [] and entries() == []


# ------------------------------------------------------------------------------------------------ auto-attach
def host_dir(tmp_path, name, left_s, status="open"):
    d = str(tmp_path / name)
    os.makedirs(d)
    open(os.path.join(d, "host.json"), "w").write("{}")
    FakeSharedHost.STATE[d] = dict(status=status, starts=1, closes=0, left_s=left_s, idle=30.0)
    now = time.time()
    W.register(dict(dir=d, kind="lambda", instance_id=f"i-{name}", deadline_unix=now + left_s + 300, until=now + 1800,
                    since=now - 60, minutes=30.0, hourly_usd=3.0, worst_hold_usd=1.5, study=name, raw_root=d + "/raw"))
    return d


def test_pick_takes_a_live_host_with_enough_time_and_ignores_dead_or_short_ones(tmp_path):
    host_dir(tmp_path, "dead", 7200.0, status="closed")
    host_dir(tmp_path, "short", 1800.0)                       # 30 min: a 60-min study does not fit
    host, row, why = W.pick(60.0, "lambda", host_factory=FakeSharedHost)
    assert host is None and "no warm host fits" in why
    ok = host_dir(tmp_path, "ok", 7200.0)
    host, row, why = W.pick(60.0, "lambda", host_factory=FakeSharedHost)
    assert host.dir == ok and row["instance_id"] == "i-ok" and row["host_minutes_left"] == pytest.approx(120.0, abs=1)
    assert W.pick(60.0, "local", host_factory=FakeSharedHost)[0] is None           # another backend kind: no
    assert {e["study"] for e in entries()} == {"short", "ok"}                       # the dead entry is gone


def test_run_logs_the_attach_path_and_falls_back_to_a_new_host(tmp_path, monkeypatch, capsys):
    from interplab.infra import shared_host as SH
    monkeypatch.setattr(SH, "SharedHost", FakeSharedHost)
    KW = LAM + ["--keep-warm", "30"]
    rc, e = run_cli(monkeypatch, KW)
    assert e.warm_attach is None and "no live warm host in the registry; starting a new warm host" in capsys.readouterr().out
    ok = host_dir(tmp_path, "ok", 7200.0)
    rc, e = run_cli(monkeypatch, LAM)                                                 # keep-warm off: no registry lookup
    assert e.warm_attach is None and "attaching" not in capsys.readouterr().out
    rc, e = run_cli(monkeypatch, KW)
    out = capsys.readouterr().out
    assert e.warm_attach == ok and "attaching to the warm host" in out and "instance i-ok" in out
    rc, e = run_cli(monkeypatch, LAM + ["--no-keep-warm"])                            # no keep-warm: no attach
    assert e.warm_attach is None
    rc, e = run_cli(monkeypatch, KW + ["--shared-host", "runs/h1"])               # explicit host: no registry lookup
    assert e.warm_attach is None


def attach_run(tmp_path, d, name, cancel=False):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)])
    from interplab.exp.spec import spec_hash
    sp = make_study(tmp_path, doc, POOL_STUDY, sid=name)
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    exp.keep_warm_minutes = 30.0
    comp, launches = pool_compute(tmp_path, 1, [0.0])
    comp.warm = CP.WarmAttach(d, "local", 30.0, log=quiet, host_factory=FakeSharedHost)
    if cancel:
        exp.eval_cost = lambda raw=None: 99.0
    return exp, comp


def test_an_attached_study_starts_nothing_and_renews_the_hold_and_the_registry(tmp_path, toy_op):
    exp1, comp1, st, d = warm_run(tmp_path)
    exp1.run(comp1)
    first = entries()[0]
    time.sleep(0.01)
    exp2, comp2 = attach_run(tmp_path, d, "second")
    out = exp2.run(comp2)
    assert out["cancelled"] is None and st["starts"] == 1 and st["status"] == "open" and st["closes"] == 0
    [e] = entries()
    assert e["study"] == "second" and e["since"] > first["since"] and e["dir"] == d
    assert cio.read_json(exp2.raw.path("WARM.json"))["dir"] == d                  # `release SPEC` works from study 2 too


def test_an_attached_study_that_hits_a_cost_cap_closes_the_host_unless_others_are_queued(tmp_path, toy_op):
    exp1, comp1, st, d = warm_run(tmp_path)
    exp1.run(comp1)
    st["queue"] = [dict(state="queued", study="other")]
    exp2, comp2 = attach_run(tmp_path, d, "second", cancel=True)
    out = exp2.run(comp2)
    assert out["cancelled"].startswith("spend ") and st["status"] == "open"      # another study waits on it
    st["queue"] = []
    exp3, comp3 = attach_run(tmp_path, d, "third", cancel=True)
    exp3.run(comp3)
    assert st["status"] == "closed" and entries() == []


def test_a_dead_warm_host_stops_an_attached_study_before_it_starts(tmp_path, toy_op):
    exp1, comp1, st, d = warm_run(tmp_path)
    exp1.run(comp1)
    st["status"] = "closed"
    exp2, comp2 = attach_run(tmp_path, d, "second")
    with pytest.raises(SystemExit, match="no longer up"):
        exp2.run(comp2)


def test_make_compute_attach_builds_a_slot_on_the_registered_host(tmp_path, toy_op):
    exp1, comp1, st, d = warm_run(tmp_path)
    exp1.run(comp1)
    exp2, _ = attach_run(tmp_path, d, "second")
    c = CP.make_compute(exp2.spec, "pool-local", exp2.raw, cfg=comp1.cfg, max_gpus=1, keep_warm=30.0, warm_attach=d,
                        warm_factory=FakeSharedHost, log=quiet)
    assert isinstance(c.warm, CP.WarmAttach) and c.factory("w01").name == "shared"
    assert st["starts"] == 1
    with pytest.raises(SystemExit, match="keep-warm minutes"):
        CP.make_compute(exp2.spec, "pool-local", exp2.raw, cfg=comp1.cfg, max_gpus=1, keep_warm=0.0, warm_attach=d)


# ------------------------------------------------------------------------------------------------ warm status / release
def test_warm_status_lists_live_hosts_with_minutes_and_usd(tmp_path, monkeypatch, capsys):
    from interplab.infra import shared_host as SH
    monkeypatch.setattr(SH, "SharedHost", FakeSharedHost)
    assert exp_cli.main(["warm", "status"]) == 0 and "no live warm host" in capsys.readouterr().out
    host_dir(tmp_path, "ok", 7200.0)
    host_dir(tmp_path, "dead", 7200.0, status="closed")
    assert exp_cli.main(["warm", "status"]) == 0
    out = capsys.readouterr().out
    assert "i-ok" in out and "i-dead" not in out and "3.00 USD/h" in out and "idle so far 0.05 USD" in out
    assert "worst case still to come 1.50 USD (30 min x 3.00 USD/h)" in out
    assert exp_cli.main(["warm", "status", "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["live"] and row["worst_idle_usd"] == pytest.approx(1.5) and row["held_usd"] == pytest.approx(0.05, abs=0.01)


def test_warm_release_all_closes_every_host_records_the_hold_and_clears_the_registry(tmp_path, monkeypatch, capsys, toy_op):
    from interplab.infra import shared_host as SH
    monkeypatch.setattr(SH, "SharedHost", FakeSharedHost)
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    extra = host_dir(tmp_path, "extra", 7200.0)                                   # an entry with no WARM.json behind it
    assert exp_cli.main(["warm", "release", "--all"]) == 0
    assert FakeSharedHost.STATE[d]["status"] == "closed" and FakeSharedHost.STATE[extra]["status"] == "closed"
    assert entries() == []
    w = cio.read_json(exp.raw.path("WARM.json"))
    assert w["released"] and w["held_minutes"] is not None and w["hold_usd"] is not None and w["termination_verified"]
    assert "warm" in cio.read_json(exp.raw.path("pool_receipt.json")) and cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["hold_usd"] == w["hold_usd"]
    assert exp_cli.main(["warm", "release", "--all"]) == 0 and "no warm host in the registry" in capsys.readouterr().out


def test_warm_release_by_spec_and_argument_errors(tmp_path, monkeypatch, capsys, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    from interplab.infra import shared_host as SH
    monkeypatch.setattr(SH, "SharedHost", FakeSharedHost)
    monkeypatch.setattr(exp_cli, "load_experiment", lambda path: exp)
    assert exp_cli.main(["warm", "release"]) == 1 and "--all or one study.json" in capsys.readouterr().out
    assert exp_cli.main(["warm", "release", "--all", "s.json"]) == 1
    assert exp_cli.main(["warm", "release", "s.json"]) == 0
    assert st["status"] == "closed" and entries() == []
    assert exp_cli.main(["warm", "release", "s.json"]) == 0                       # idempotent: host already closed


# ------------------------------------------------------------------------------------------------ how a study ended
@pytest.mark.parametrize("kw,keep,why", [
    (dict(), True, "normal"),
    (dict(failed_units=2), True, "study_failure"),                                   # an error in a result
    (dict(reason="health check failed: error_share = 1 > max 0.5 after 3 units"), True, "study_failure"),
    (dict(exception=ValueError("bug in study code")), True, "study_failure"),
    (dict(exception=KeyboardInterrupt()), True, "study_failure"),                    # Ctrl-C of the driver
    (dict(exception=KeyboardInterrupt(), host_exception=True), True, "study_failure"),
    (dict(exception=OSError("jupyter lost"), host_exception=True), False, "host or pool failure"),
    (dict(reason="spend 5.00 USD reached cap_usd 4.00"), False, "cost cap"),
    (dict(reason="pool error: boom"), False, "host or pool failure"),
    (dict(reason="deadline reached"), False, "unclassified"),
    (dict(incomplete=True), False, "unfinished"),
    (dict(failed_units=3, oom=True), False, "out of memory"),
    (dict(reason="health check failed: x", incomplete=True), False, "unfinished"),     # the time rule wins over a failure
])
def test_classify_end(kw, keep, why):
    e = W.classify_end(**kw)
    assert e["keep"] is keep
    assert (e["kept_after"] == why) if keep else (why in e["closed_because"])


def test_a_study_exception_in_the_studys_own_code_keeps_the_host(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    plan = exp.next_units

    def broken(data):
        if data.raw.waves():
            raise RuntimeError("bug in the study's own planning")
        return plan(data)
    exp.next_units = broken
    with pytest.raises(RuntimeError, match="study's own planning"):
        exp.run(comp)
    assert st["status"] == "open" and st["closes"] == 0
    [e] = entries()
    assert e["dir"] == d
    assert cio.read_json(exp.raw.path("WARM.json"))["kept_after"] == "study_failure"
    assert cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["kept_after"] == "study_failure"


def test_an_exception_in_the_scoring_callback_keeps_the_host_but_one_in_the_compute_closes_it(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)

    def bad_score(uid, res, raw):
        raise ValueError("evaluator bug")
    exp.score = bad_score
    with pytest.raises(ValueError):
        exp.run(comp)
    assert st["status"] == "open" and st["closes"] == 0
    exp, comp, st, d = warm_run(tmp_path, name="hostfail")
    real, calls = comp.submit, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) > 1:
            raise OSError("jupyter connection lost")
        return real(*a, **k)
    comp.submit = flaky
    with pytest.raises(OSError):
        exp.run(comp)
    assert st["status"] == "closed" and st["closes"] == 1 and d not in [e["dir"] for e in entries()]


def test_ctrl_c_of_the_driver_keeps_the_host(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    plan = exp.next_units

    def interrupted(data):
        if data.raw.waves():
            raise KeyboardInterrupt()
        return plan(data)
    exp.next_units = interrupted
    with pytest.raises(KeyboardInterrupt):
        exp.run(comp)
    assert st["status"] == "open" and st["closes"] == 0 and len(entries()) == 1


def test_failed_units_keep_the_host_and_say_so(tmp_path, toy_op, monkeypatch):
    from interplab.host import nm_exp_ops

    def op(unit, ctx):
        if unit["args"].get("i") == 0:
            raise ValueError("bug in the op")
        return dict(i=unit["args"].get("i")), None
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", op)
    exp, comp, st, d = warm_run(tmp_path)
    exp.check_health = lambda data: None                   # no health cancel: the units just fail
    out = exp.run(comp)
    assert st["status"] == "open" and st["closes"] == 0
    assert out["summary"]["warm"]["kept_after"] == "study_failure"


def test_an_attached_study_that_fails_leaves_the_host_up(tmp_path, toy_op):
    exp1, comp1, st, d = warm_run(tmp_path)
    exp1.run(comp1)
    exp2, comp2 = attach_run(tmp_path, d, "second")
    exp2.check_health = lambda data: "health check failed: forced"
    out = exp2.run(comp2)
    assert out["cancelled"] and st["status"] == "open" and st["closes"] == 0
    assert out["summary"]["warm"]["kept_after"] == "study_failure"
    [e] = entries()
    assert e["study"] == "second" and e["dir"] == d


def test_a_dead_host_is_closed_not_kept_after_a_failure(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.check_health = lambda data: "health check failed: forced"
    comp.warm.host.alive = lambda: False
    out = exp.run(comp)
    assert out["summary"]["warm"]["kept"] is False and "not alive" in out["summary"]["warm"]["closed_because"]
    assert st["status"] == "closed" and entries() == []


def test_the_end_of_run_line():
    kept = dict(kept=True, kept_after="study_failure", minutes=30.0, worst_hold_usd=1.5)
    line = W.end_line(kept)
    assert "STILL UP after a study failure" in line and "30 min" in line and "1.50 USD" in line
    assert "run SPEC" in line and "warm release --all" in line
    assert "after a normal end" in W.end_line(dict(kept, kept_after="normal"))
    assert W.end_line(dict(kept=False, closed_because="cost cap: x")) == "warm host: closed (cost cap: x)"
    assert W.end_line(None) is None


def test_run_prints_the_warm_line(monkeypatch, capsys):
    e = StubExp()
    e.run = lambda compute, amend=None: dict(cancelled="health check failed: x", summary=dict(
        warm=dict(kept=True, kept_after="study_failure", minutes=30.0, worst_hold_usd=1.5)))
    rc, _ = run_cli(monkeypatch, LAM, exp=e)
    assert rc == 2 and "warm host: STILL UP after a study failure" in capsys.readouterr().out
