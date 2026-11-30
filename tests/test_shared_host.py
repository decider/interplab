"""The shared GPU host (interplab/infra/shared_host.py, interplab/host/nm_shared.py): CPU only, no torch needed.

The smoke test runs seven studies on one emulated host (stub model): back to back, a model swap, a reuse, a study whose
worker crashes, a re-attach, a skipped study, the idle stop and the receipt split. The unit tests check the pieces:
the receipt arithmetic, the refusals before launch and before attach, the default paths left as they were, and the
``--shared-host`` flag of ``exp run``.
"""
import json
import os
import time

import pytest

from interplab.infra import gpu_transport as GT
from interplab.infra import shared_host as SH
from interplab.host import nm_shared
from interplab.infra import backends, gpu_session
from interplab.smoke import common


def public(repo, rev, kind="model"):
    return dict(gated=False, private=False, sha=rev)


def tiny_cfg(**over):
    return common.smoke_config(dict({"job.handler_modules": ["nm_echo"]}, **over))


# ------------------------------------------------------------------------------------------------------ smoke
def test_smoke_shared_host_seven_studies_on_one_host(tmp_path, monkeypatch, capsys):
    from interplab.smoke import smoke_shared_host
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    saved = dict(os.environ)   # the smoke applies the run rules to this process; give the next test its environment back
    try:
        rep = smoke_shared_host.main(["--work", str(tmp_path / "work"), "--stub"])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert "SMOKE OK" in capsys.readouterr().out
    assert rep["receipt"]["check"]["ok"] and rep["failure"]["d_ran_after"]
    assert rep["models"]["swap_b"]["needed"] and rep["models"]["hooks_left_d"]
    assert rep["receipt"]["studies"]["e"] == 0.0 and rep["receipt"]["shared_idle"]["usd"] >= 0


# ------------------------------------------------------------------------------------------------------ receipts
def _closed_lambda_host(tmp_path, cost, seconds_by_study, hourly=3.29):
    """A closed Lambda shared host on disk: its receipt and the end-of-run retrieval (out/) with slot records."""
    d = tmp_path / "shared"
    sdir = d / "sessions" / "r1" / "session"
    out = sdir / "out"
    out.mkdir(parents=True)
    t0 = 1_000_000.0
    total_s = cost / hourly * 3600
    json.dump(dict(instance_id="i-1", type="gpu_1x_h100_pcie", hourly_usd=hourly, launch_requested_unix=t0,
                   deadline_unix=t0 + 14400, termination_verified=True, terminated_observed_unix=t0 + total_s,
                   cost_upper_bound_usd=cost), open(sdir / "receipt.json", "w"))
    json.dump(dict(status="closed", run_id="r1", info=dict(backend="lambda", dir=str(sdir)), hourly_usd=hourly,
                   reserved_usd=20.0, max_minutes=240, settings={}), open(d / "host.json", "w"))
    for n, (study, secs) in enumerate(seconds_by_study, 1):
        slot = f"s{n:04d}_{study}"
        json.dump(dict(n=n, slot=slot, study=study, max_minutes=60), open(out / nm_shared.queue_name(n), "w"))
        json.dump(dict(n=n, slot=slot, ok=True), open(out / nm_shared.accepted_name(n), "w"))
        json.dump(dict(n=n, slot=slot, study=study, reason="stop", seconds=secs), open(out / nm_shared.done_name(n), "w"))
    json.dump({}, open(out / "status.json", "w"))
    return SH.SharedHost(str(d))


def test_receipt_shares_and_shared_idle_add_up_to_the_host_total_exactly(tmp_path):
    h = _closed_lambda_host(tmp_path, 7.4931, [("study1", 3601.7), ("study2", 2711.3), ("study1", 5.0), ("study2", 0.0)])
    r = h.receipts()
    assert r["closed"] and r["check"]["ok"] and r["total_usd"] == 7.4931
    assert set(r["studies"]) == {"study1", "study2"} and r["studies"]["study1"]["slots"] == ["s0001_study1", "s0003_study1"]
    study1 = SH.share_units(3601.7, 3.29) + SH.share_units(5.0, 3.29)
    assert r["studies"]["study1"]["usd"] == study1 / SH.UNIT
    assert SH.units(r["studies"]["study1"]["usd"]) + SH.units(r["studies"]["study2"]["usd"]) + \
        SH.units(r["shared_idle"]["usd"]) == SH.units(r["total_usd"])
    assert r["shared_idle"]["usd"] > 0 and os.path.exists(os.path.join(h.dir, "shared_receipt.json"))


def test_receipt_with_unknown_host_cost_keeps_shares_and_flags_the_total(tmp_path):
    h = _closed_lambda_host(tmp_path, 1.0, [("study1", 100.0)])
    rp = os.path.join(h.info()["dir"], "receipt.json")
    r = json.load(open(rp))
    r.update(cost_upper_bound_usd=None, cost_unknown_reason="no price")
    json.dump(r, open(rp, "w"))
    out = h.receipts()
    assert out["total_usd"] is None and out["cost_unknown_reason"] == "no price" and out["shared_idle"] is None
    assert out["studies"]["study1"]["usd"] == SH.share_units(100.0, 3.29) / SH.UNIT


def test_detach_after_the_host_ended_reads_the_retrieved_slot_record(tmp_path):
    h = _closed_lambda_host(tmp_path, 2.0, [("study1", 1800.0)])
    be = SH.SharedBackend(h.dir, tiny_cfg(), [], "study1", repo_info=public, poll_s=0.01)
    s = SH.SlotSession(h, dict(backend="shared", slot="s0001_study1", n=1, run_id="x"), transport=object())
    got = be.close(s, timeout=0)
    assert got["cost_usd"] == SH.share_units(1800.0, 3.29) / SH.UNIT and got["reason"] == "stop"
    never = be.close(SH.SlotSession(h, dict(backend="shared", slot="s0009_x", n=9, run_id="y"), transport=object()),
                     timeout=0)
    assert never["cost_usd"] == 0.0 and never["reason"] == "never_started"   # the final retrieval has no start record


# ------------------------------------------------------------------------------------------------------ refusals
def test_start_refuses_above_the_reservation_and_a_lambda_launch_without_both_flags(tmp_path):
    h = SH.SharedHost(str(tmp_path / "shared"))
    with pytest.raises(SystemExit, match="reservation"):
        h.start("local", tiny_cfg(), max_minutes=240, reserved_usd=10.0, hourly_usd=3.29)
    with pytest.raises(SystemExit, match="allow-launch"):
        h.start("lambda", tiny_cfg(), max_minutes=120, reserved_usd=10.0, hourly_usd=3.29, wait_capacity=180)
    assert h.state() == {}   # nothing recorded, nothing launched


def test_attach_refuses_other_host_code_other_pins_and_keys(tmp_path):
    h = SH.SharedHost(str(tmp_path / "shared"))
    cfg = tiny_cfg()
    f = tmp_path / "nm_extra.py"
    f.write_text("X = 1\n")
    h.put(dict(status="open", run_id="r", info={}, manifest={"nm_extra.py": "0" * 64},
               pins={"pins.torch": "0.0.1"}))
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "job.json").write_text(json.dumps({"note": "hf_" + "a" * 34}))
    be = SH.SharedBackend(h.dir, cfg, [str(f), str(tmp_path / "nm_missing.py")], "study1", repo_info=public)
    (tmp_path / "nm_missing.py").write_text("")
    problems = " | ".join(be.check(str(prep)))
    assert "nm_extra.py: differs" in problems and "nm_missing.py: not on the shared host" in problems
    assert "pins.torch" in problems and "key pattern" in problems


def test_a_study_never_queues_on_a_host_whose_supervisor_stopped(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "status.json").write_text(json.dumps({"phase": "shared_stopped"}))
    (tmp_path / "job.host.json").write_text(json.dumps({"pid": os.getpid()}))   # the instance still answers
    h = SH.SharedHost(str(tmp_path / "shared"))
    h.put(dict(status="open", run_id="r", info=dict(backend="local", job=str(job)), hourly_usd=1.0, max_minutes=60))
    be = SH.SharedBackend(h.dir, tiny_cfg(), [], "late", repo_info=public, poll_s=0.01)
    with pytest.raises(SH.HostStopped, match="has stopped"):
        be.open("run-late", 30)
    assert not os.path.exists(os.path.join(h.dir, "clients"))   # nothing recorded or sent


def test_slot_minutes_are_cut_to_the_study_gpu_cap_at_the_host_price(tmp_path):
    h = SH.SharedHost(str(tmp_path / "shared"))
    h.put(dict(status="open", run_id="r", info={}, hourly_usd=3.29))
    assert SH.SharedBackend(h.dir, tiny_cfg(), [], "x", max_usd=3.29).minutes(120) == 60.0
    assert SH.SharedBackend(h.dir, tiny_cfg(), [], "x").minutes(120) == 120.0


# ------------------------------------------------------------------------------------------------------ the host side
def _base(tmp_path, **settings):
    b = tmp_path / "job"
    b.mkdir()
    json.dump(dict(run_id="h", deadline_unix=time.time() + 3600), open(b / "job.json", "w"))
    json.dump(dict(nm_shared.DEFAULTS, **settings), open(b / "shared.json", "w"))
    return str(b)


def _request(b, n, slot, cfg, minutes=30):
    p = os.path.join(b, f"cfg{n}.json")
    cfg.write(p)
    json.dump(dict(schema=nm_shared.SCHEMA, n=n, slot=slot, study=slot[6:], run_id=f"run{n}", config=open(p).read(),
                   config_hash=cfg.hash, job=dict(run_id=f"run{n}", max_minutes=minutes), max_minutes=minutes),
              open(os.path.join(b, nm_shared.queue_name(n)), "w"))


def test_supervisor_accepts_skips_a_detached_slot_refuses_a_bad_one_and_stops_when_idle(tmp_path):
    b = _base(tmp_path, idle_minutes=0.001, prefetch=False)
    clock = [1000.0]
    sup = nm_shared.Supervisor(b, clock=lambda: clock[0])
    _request(b, 1, "s0001_study1", tiny_cfg())
    _request(b, 2, "S0002 bad", tiny_cfg())
    sup.accept()
    assert nm_shared.read(nm_shared.accepted_name(1), base=b)["ok"]
    assert os.path.exists(os.path.join(b, "slots", "s0001_study1", "host_config.json"))
    assert nm_shared.read(nm_shared.done_name(2), base=b)["reason"] == "refused"
    open(os.path.join(b, "slots", "s0001_study1", "stop_0001.txt"), "w").write("stop\n")   # detached before its start
    sup.skip_detached()
    d1 = nm_shared.read(nm_shared.done_name(1), base=b)
    assert d1["reason"] == "detached_before_start" and d1["seconds"] == 0.0
    sup.check_stops()
    assert not sup.stopping
    clock[0] += 1.0   # past idle_minutes with nothing queued
    sup.check_stops()
    assert sup.stopping and sup.stop_reason == "idle"
    _request(b, 3, "s0003_study2", tiny_cfg())
    sup.accept()
    assert "host stopping" in nm_shared.read(nm_shared.accepted_name(3), base=b)["why"]


def test_a_config_whose_hash_differs_from_the_request_is_refused(tmp_path):
    b = _base(tmp_path, prefetch=False)
    sup = nm_shared.Supervisor(b)
    _request(b, 1, "s0001_study1", tiny_cfg())
    req = json.load(open(os.path.join(b, nm_shared.queue_name(1))))
    req["config_hash"] = "0" * 64
    json.dump(req, open(os.path.join(b, nm_shared.queue_name(1)), "w"))
    sup.accept()
    acc = nm_shared.read(nm_shared.accepted_name(1), base=b)
    assert not acc["ok"] and "config hash" in acc["why"] and not os.path.exists(os.path.join(b, "slots", "s0001_study1"))


def test_model_identity_hook_check_and_cache(tmp_path):
    from interplab.fixtures.shared import nm_shared_stub as stub
    a, b = tiny_cfg(), tiny_cfg(**{"model.attn_implementation": "eager"})
    assert nm_shared.model_identity(a) != nm_shared.model_identity(b)
    assert nm_shared.short_identity(nm_shared.model_identity(a)).endswith("float32 sdpa")
    base = _base(tmp_path)
    c = nm_shared.ModelCache(stub, base)
    m = stub.StubModel("k")
    c.put(nm_shared.model_identity(a), m)
    assert not c.changed()
    m.layers[0].register_forward_hook(lambda *x: None)   # a hook left behind, e.g. an adapter still on
    assert c.changed()
    assert c.release("test") is not None and c.model is None and c.release("again") is None


def test_finish_slot_writes_once(tmp_path):
    b = _base(tmp_path)
    json.dump(dict(n=1, slot="s0001_x", ok=True), open(os.path.join(b, nm_shared.accepted_name(1)), "w"))
    json.dump(dict(n=1, started_unix=time.time() - 5), open(os.path.join(b, nm_shared.start_name(1)), "w"))
    assert nm_shared.finish_slot(1, "stop", b) and not nm_shared.finish_slot(1, "worker_failed", b)
    d = nm_shared.read(nm_shared.done_name(1), base=b)
    assert d["reason"] == "stop" and 4.5 < d["seconds"] < 30


def test_the_stub_loader_is_refused_outside_test_mode(monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "0")
    with pytest.raises(ValueError, match="emulated tests only"):
        nm_shared.loader(dict(loader_module="nm_shared_stub"))


# ------------------------------------------------------------------------------------------------------ defaults kept
def test_default_launch_paths_are_unchanged_and_the_shared_launch_passes_the_prelaunch_check(tmp_path):
    from interplab.infra.backends import LambdaWaitBackend
    cfg = tiny_cfg()
    cmd = gpu_session.launch_command("spec.json", "runs/x", ["nm_job.py"], cfg, 60)
    runs = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--run"]
    assert runs == list(gpu_session.SERVE_RUNS) and LambdaWaitBackend.RUNS is None and LambdaWaitBackend.FETCH == ()
    files = SH.host_job_files()
    be = SH.SharedLambdaBackend(cfg, files, str(tmp_path / "s"), False, 180, 3.29, SH.host_settings(), 12.0)
    be.inner.repo_info = public
    spec, fs = be.job_files(str(tmp_path / "prep"), "r1", 120)
    assert any(f.endswith("shared.json") for f in fs) and be.controller_usd(120) == 12.0
    job = gpu_session.preview_job_dir(str(tmp_path / "prep"), spec, fs)
    assert os.path.exists(os.path.join(job, "nm_shared.py")) and os.path.exists(os.path.join(job, "progress.py"))
    assert gpu_session.prelaunch_check(job, cfg, repo_info=public, env={}, runs=SH.SHARED_RUNS) == []
    with pytest.raises(backends.LaunchRefused, match="allow-launch"):   # refused before any launch without the flag
        be.open("r1", 120)
    shared = gpu_session.launch_command(spec, "runs/x", fs, cfg, 60, runs=SH.SHARED_RUNS, fetch=SH.SHARED_FETCH)
    assert "python nm_shared.py serve" in shared and "slotdone_*.json" in shared


def test_lambda_transport_scoped_to_a_slot(monkeypatch):
    from interplab.infra import lambda_session as ls
    seen = []

    def http(m, url, body=None, headers=None, timeout=60, raw=False):
        seen.append((m, url))
        return {"content": [{"type": "file", "name": "a.json"}]} if m == "GET" else {}
    monkeypatch.setattr(ls, "http", http)
    j = ("https://h", {})
    assert ls.jlist(j) == ["a.json"] and seen[-1][1] == "https://h/api/contents/job?content=1"
    ls.jlist(j, "slots/s0001_x")
    assert seen[-1][1] == "https://h/api/contents/job/slots/s0001_x?content=1"
    t = gpu_session.LambdaTransport.__new__(gpu_session.LambdaTransport)
    t.ls, t.sub, t._jupyter = ls, "slots/s0001_x", lambda: j
    t.jput("orders_0001.jsonl", "x")
    assert seen[-1] == ("PUT", "https://h/api/contents/job/slots/s0001_x/orders_0001.jsonl")


def test_make_backend_attaches_with_the_flag_and_otherwise_is_unchanged(tmp_path):
    cfg = tiny_cfg()
    be = GT.make_backend("lambda", cfg, str(tmp_path / "study1" / "sessions"), shared_host=str(tmp_path / "shared"),
                         max_usd=5.0, files=[])
    assert isinstance(be, SH.SharedBackend) and be.study == "study1" and be.max_usd == 5.0 and be.name == "shared"
    assert type(GT.make_backend("local", cfg, str(tmp_path / "s"), files=[])).__name__ == "LocalBackend"


def test_exp_run_takes_the_shared_host_flag(capsys):
    from interplab.exp import cli as exp_cli
    with pytest.raises(SystemExit):
        exp_cli.main(["run", "--help"])
    out = capsys.readouterr().out
    assert "--shared-host" in out and "--keep-warm" in out
