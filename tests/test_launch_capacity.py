"""The capacity wait and launch of interplab.core.launch start, against a faked Lambda API (no network, no spend).

What these pin down: the 5 s default poll, the doubling pause after a 429 or a
failed read (up to 30 s, reset by a good read), one shared read per poll for every waiter on the machine, the launch
POST from the waiting process with a fresh slot check, every listed type tried in order, a refused launch that goes
back to waiting, the instance-limit reservation, acknowledged cleanup before POST, and the --adopt hand-off."""
import argparse
import io
import json
import os
import sys
import time
import urllib.error

import pytest

from interplab.core import launch
from interplab.infra import lambda_session as ls

T0 = 1_800_000_000.0


class Clock:
    """time.time and time.sleep together: sleeping moves the clock, so waits run instantly."""

    def __init__(self, t=T0):
        self.t, self.sleeps = t, []

    def time(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def http_error(code, body=b"{}"):
    return urllib.error.HTTPError("https://x/launch", code, "refused", {}, io.BytesIO(body))


def listing(free=(), prices=None):
    """GET /instance-types data: every type in `free` ({type: [regions]}) shows capacity there."""
    types = ["gpu_1x_a100_sxm4", "gpu_1x_h100_pcie", "gpu_1x_h100_sxm5"]
    prices = prices or {"gpu_1x_a100_sxm4": 199, "gpu_1x_h100_pcie": 329, "gpu_1x_h100_sxm5": 429}
    free = dict(free)
    return {t: {"instance_type": {"price_cents_per_hour": prices[t]},
                "regions_with_capacity_available": [{"name": r} for r in free.get(t, [])]} for t in types}


class FakeLambda:
    """The Lambda API as lambda_session.api sees it. `listings` is consumed one per GET /instance-types (the last one
    repeats); `launches` gives each POST's outcome in turn ("ok", an HTTP code, or an exception)."""

    def __init__(self, clock, listings, launches=("ok",), live=0):
        self.clock, self.listings, self.launches = clock, list(listings), list(launches)
        self.live, self.calls, self.instances = live, [], []

    def api(self, method, path, body=None, timeout=60):
        if (method, path) == ("GET", "/ssh-keys"):      # the launch request needs a key name: the account's only key
            return {"data": [{"name": "account-key"}]}
        self.calls.append((method, path, body["instance_type_name"] if body else None, self.clock.time()))
        if (method, path) == ("GET", "/instance-types"):
            data = self.listings.pop(0) if len(self.listings) > 1 else self.listings[0]
            if isinstance(data, Exception):
                raise data
            return {"data": data}
        if (method, path) == ("GET", "/instances"):
            return {"data": [{"id": f"x{i}", "status": "active"} for i in range(self.live)] + self.instances}
        if (method, path) == ("POST", "/instance-operations/launch"):
            out = self.launches.pop(0) if self.launches else "ok"
            if out == "ok" or out == "ok-but-timeout":
                iid = f"i-{len(self.instances)}"
                self.instances.append({"id": iid, "status": "booting", "name": body["name"]})
                if out == "ok-but-timeout":
                    raise TimeoutError("read timed out")
                return {"data": {"instance_ids": [iid]}}
            if isinstance(out, Exception):
                raise out
            raise http_error(out)
        raise AssertionError((method, path))

    def posts(self):
        return [c for c in self.calls if c[1] == "/instance-operations/launch"]


@pytest.fixture(autouse=True)
def no_ssh_key_setting(monkeypatch, tmp_path):
    """The key name comes from the account (the fake answers GET /ssh-keys), not from this machine's settings."""
    monkeypatch.delenv("INTERPLAB_LAMBDA_SSH_KEY", raising=False)
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "no_settings.json"))


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "time", c.time)
    monkeypatch.setattr(time, "sleep", c.sleep)
    return c


def start_args(tmp_path, **kw):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "x"}))
    a = dict(spec=str(spec), session=str(tmp_path / "s"), file=[], run=None, setup=None,
             types=["gpu_1x_a100_sxm4", "gpu_1x_h100_pcie", "gpu_1x_h100_sxm5"], max_minutes=60, fetch=[], upload=[],
             upload_binary=[], regions=None, wait_capacity=10, poll_seconds=launch.POLL_SECONDS,
             max_instances=6, launch_mode="direct", allow_launch=True, experimental=True)
    a.update(kw)
    return argparse.Namespace(**a)


def run_start(monkeypatch, tmp_path, fake, **kw):
    """launch.start with the fake API; returns (spawned commands, receipt). detached() logs each spawn into the
    fake's call list, so the test sees the order of API calls and process starts."""
    monkeypatch.setattr(ls, "api", fake.api)
    spawned = []

    class Proc:
        pid = 4242

        def poll(self):
            return None

        def terminate(self):
            fake.calls.append(("STOP", "watchdog", None, fake.clock.time()))

    def fake_detached(cmd, log_path, handle=False):
        spawned.append(cmd)
        fake.calls.append(("SPAWN", " ".join(cmd[2:4]), "--adopt" in cmd, fake.clock.time()))
        open(log_path, "a").close()
        if "--ready-file" in cmd:
            with open(cmd[cmd.index("--ready-file") + 1], "w") as stream:
                json.dump(dict(ready=True, pid=4242), stream)
        return Proc() if handle else 4242

    monkeypatch.setattr(launch, "detached", fake_detached)
    launch.start(start_args(tmp_path, **kw))
    return spawned, json.load(open(tmp_path / "s" / "receipt.json"))


# ------------------------------------------------------------------------------------------------ poll and backoff
def test_default_poll_is_five_seconds_and_every_driver_gets_it(monkeypatch, tmp_path):
    assert launch.POLL_SECONDS == 5.0
    got = {}
    monkeypatch.setattr(launch, "start", lambda a: got.update(vars(a)))
    monkeypatch.setattr(sys, "argv", ["launch", "start", "--spec", "x.json", "--session", str(tmp_path / "s"),
                                      "--types", "gpu_1x_a10", "--wait-capacity", "180", "--experimental"])
    launch.main()
    assert got["poll_seconds"] == 5.0 and got["launch_mode"] == "direct" and got["max_instances"] == 6
    assert got["types"] == ["gpu_1x_a10"]
    # the drivers build their command in gpu_session.launch_command and pass no --poll-seconds: they take it
    import inspect

    from interplab.infra import gpu_session
    assert "--poll-seconds" not in inspect.getsource(gpu_session.launch_command)


def test_wait_polls_every_five_seconds_until_capacity(clock):
    reads = iter([listing()] * 3 + [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    assert launch.wait_capacity(["gpu_1x_h100_pcie"], 5, read=lambda: next(reads))
    assert clock.sleeps == [5.0, 5.0, 5.0]


def test_wait_gives_up_after_its_minutes(clock):
    assert not launch.wait_capacity(["gpu_1x_h100_pcie"], 1, read=lambda: listing())
    assert sum(clock.sleeps) <= 60 and len(clock.sleeps) >= 10


def test_429_and_errors_double_the_pause_up_to_30s_and_a_good_read_resets_it(clock):
    seq = [http_error(429)] * 6 + [OSError("reset"), listing(), http_error(429), listing(),
                                     listing({"gpu_1x_h100_pcie": ["us-west-3"]})]

    def read():
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    assert launch.wait_capacity(["gpu_1x_h100_pcie"], 10, read=read)
    assert clock.sleeps == [10, 20, 30, 30, 30, 30, 30, 5, 10, 5]


def test_waiters_on_one_machine_share_one_read_per_poll(tmp_path, clock):
    path, n = str(tmp_path / "cap.json"), []

    def fetch():
        n.append(clock.time())
        return listing()
    for _ in range(5):   # five waiters asking within the same 2 s
        launch.read_capacity(2.0, path=path, fetch=fetch)
    assert len(n) == 1
    clock.sleep(2.0)
    launch.read_capacity(2.0, path=path, fetch=fetch)
    assert len(n) == 2


def test_a_failed_read_is_shared_so_every_waiter_backs_off(tmp_path, clock):
    path, n = str(tmp_path / "cap.json"), []

    def fetch():
        n.append(1)
        raise http_error(429)
    for _ in range(3):
        with pytest.raises(launch.CapacityReadError, match="429"):
            launch.read_capacity(2.0, path=path, fetch=fetch)
    assert len(n) == 1


# ------------------------------------------------------------------------------------------------ direct launch
def test_launch_has_acknowledged_cleanup_and_fresh_slot_before_post(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing(), listing(), listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    spawned, r = run_start(monkeypatch, tmp_path, fake)
    kinds = [(c[0], c[1]) for c in fake.calls]
    post = kinds.index(("POST", "/instance-operations/launch"))
    # A fresh count is protected by the shared launch reservation lock. The
    # watchdog is already acknowledged; the expensive controller starts later.
    assert kinds[post - 1] == ("GET", "/instances")
    assert fake.calls[post][3] == fake.calls[post - 1][3]   # same instant on the fake clock: no wait in the gap
    assert [c[1] for c in fake.calls[:post] if c[0] == "SPAWN"] == ["interplab.infra.lambda_session watchdog"]
    assert [c[1] for c in fake.calls[post + 1:]] == ["interplab.infra.lambda_session launch",
                                                       "interplab.core.launch fetch"]
    assert "--adopt" in spawned[1] and r["instance_id"] == "i-0" and r["type"] == "gpu_1x_h100_pcie"
    assert r["region"] == "us-west-3" and r["hourly_usd"] == 3.29
    assert r["deadline_unix"] == r["launch_requested_unix"] + 3600
    assert json.load(open(tmp_path / "s" / "pids.json"))["launch"] == 4242


def test_direct_launch_timing_separates_account_check_from_api_roundtrip(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    original_api = fake.api
    def api(method, path, body=None, timeout=60):
        if path == "/instances":
            clock.t += .75
        if method == "POST":
            clock.t += 1.25
        return original_api(method, path, body, timeout)
    fake.api = api
    monkeypatch.setattr(time, "monotonic", lambda: clock.t - T0 + 100)
    run_start(monkeypatch, tmp_path, fake)
    rows = [json.loads(line) for line in (tmp_path / "s" / "launch_timing.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["capacity_observed", "slot_check_start", "account_read_complete",
        "slot_check_end", "post_call_prepared", "post_call_returned"]
    assert rows[-1]["dispatch_seconds"] == .75
    assert rows[-1]["api_seconds"] == 1.25
    assert rows[-1]["api_call_enter"]["monotonic_seconds"] == rows[-2]["monotonic_seconds"]
    assert {r["observation_seq"] for r in rows} == {1}
    assert rows[3]["allowed"] is True and rows[3]["unlisted_reservations"] == 0
    assert clock.sleeps == []                  # no poll/agent wait after observing capacity


def test_refusal_timing_survives_receipt_deletion_and_has_no_payloads(monkeypatch, tmp_path, clock):
    job = tmp_path / "job"
    job.mkdir()
    fake = FakeLambda(clock, [], launches=[400])
    monkeypatch.setattr(ls, "api", fake.api)
    obj = ls.Launcher(str(tmp_path / "s"), str(job), "PRIVATE_SETUP", ["PRIVATE_RUN"], 30,
                      ["gpu_1x_h100_pcie"], ssh_key="PRIVATE_KEY_NAME")
    obj.timing.observe(1)
    assert obj.try_launch(listing({"gpu_1x_h100_pcie": ["us-west-3"]})) is False
    assert not (tmp_path / "s" / "receipt.json").exists()
    raw = (tmp_path / "s" / "launch_timing.jsonl").read_text()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["event"] for r in rows] == ["capacity_observed", "post_call_prepared", "post_http_error"]
    assert rows[-1]["http_status"] == 400 and rows[-1]["name"] == rows[-2]["name"]
    assert not any(text in raw for text in ("PRIVATE_", "user_data", "ssh_key", "Authorization", "body"))


@pytest.mark.parametrize("outcome", ["ok", "ok-but-timeout", 400])
def test_timing_write_failure_does_not_change_launch_ownership(monkeypatch, tmp_path, clock, outcome):
    job = tmp_path / "job"
    job.mkdir()
    fake = FakeLambda(clock, [], launches=[outcome])
    monkeypatch.setattr(ls, "api", fake.api)
    obj = ls.Launcher(str(tmp_path / "s"), str(job), "", [], 30, ["gpu_1x_h100_pcie"])
    def broken(*args):
        raise OSError("disk full")
    obj.timing.write = broken
    launched = obj.try_launch(listing({"gpu_1x_h100_pcie": ["us-west-3"]}))
    assert launched is (outcome != 400)
    assert len(fake.posts()) == 1
    if launched:
        assert obj.s.r["instance_id"] == "i-0" and not obj.s.r["billing_unknown"]
    else:
        assert not (tmp_path / "s" / "receipt.json").exists()


@pytest.mark.parametrize("outcome,event", [(503, "post_http_error"),
    (TimeoutError("PRIVATE_ERROR_DETAIL"), "post_call_exception")])
def test_uncertain_timing_survives_without_reposting_or_exception_text(monkeypatch, tmp_path, clock, outcome, event):
    job = tmp_path / "job"
    job.mkdir()
    fake = FakeLambda(clock, [], launches=[outcome])
    monkeypatch.setattr(ls, "api", fake.api)
    obj = ls.Launcher(str(tmp_path / "s"), str(job), "", [], 30, ["gpu_1x_h100_pcie"])
    with pytest.raises(ls.LaunchUnknown):
        obj.try_launch(listing({"gpu_1x_h100_pcie": ["us-west-3"]}))
    raw = (tmp_path / "s" / "launch_timing.jsonl").read_text()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows[-1]["event"] == event and "PRIVATE_ERROR_DETAIL" not in raw
    assert obj.s.r["launch_pending"] and obj.s.r["billing_unknown"]
    assert len(fake.posts()) == 1


def test_every_listed_type_is_tried_in_the_order_given(monkeypatch, tmp_path, clock):
    free = {"gpu_1x_h100_sxm5": ["us-east-1"], "gpu_1x_h100_pcie": ["us-west-3", "us-east-1"]}
    fake = FakeLambda(clock, [listing(free)], launches=[400, 400, "ok"])
    _, r = run_start(monkeypatch, tmp_path, fake)
    assert [c[2] for c in fake.posts()] == ["gpu_1x_h100_pcie", "gpu_1x_h100_pcie", "gpu_1x_h100_sxm5"]
    assert r["type"] == "gpu_1x_h100_sxm5" and r["hourly_usd"] == 4.29


def test_preferred_regions_go_first():
    data = listing({"gpu_1x_h100_pcie": ["us-west-3", "us-east-1"]})
    assert ls.candidates(data, ["gpu_1x_h100_pcie"], ["us-east-1"]) == [
        ("gpu_1x_h100_pcie", "us-east-1", 3.29), ("gpu_1x_h100_pcie", "us-west-3", 3.29)]


def test_a_refused_launch_goes_back_to_waiting(monkeypatch, tmp_path, clock, capsys):
    cap = listing({"gpu_1x_h100_pcie": ["us-west-3"]})
    fake = FakeLambda(clock, [cap, listing(), listing(), cap], launches=[400, "ok"])
    _, r = run_start(monkeypatch, tmp_path, fake)
    assert "capacity went before the launch landed; waiting again" in capsys.readouterr().out
    assert len(fake.posts()) == 2 and r["instance_id"] == "i-0"
    assert "launch_error" not in r


def test_a_relaunch_after_a_refusal_records_type_region_and_price(monkeypatch, tmp_path, clock):
    # A 400 on the first pass, then success on the same type, region and price. The refused
    # receipt was deleted but the Session still remembered it, so save() skipped the "unchanged" type, hourly_usd and
    # termination_verified; the cost controller and the close then failed on KeyError('hourly_usd').
    cap = listing({"gpu_1x_h100_pcie": ["us-west-3"]})
    fake = FakeLambda(clock, [cap, listing(), listing(), cap], launches=[400, "ok"])
    _, r = run_start(monkeypatch, tmp_path, fake)
    assert len(fake.posts()) == 2 and r["instance_id"] == "i-0"
    assert (r["type"], r["region"], r["hourly_usd"]) == ("gpu_1x_h100_pcie", "us-west-3", 3.29)
    assert r["termination_verified"] is False


def test_no_capacity_in_time_launches_nothing(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing()])
    with pytest.raises(SystemExit) as e:
        run_start(monkeypatch, tmp_path, fake, wait_capacity=1)
    assert e.value.code == 3 and not fake.posts()
    assert not os.path.exists(tmp_path / "s" / "receipt.json")
    assert any(c[0] == "STOP" and c[1] == "watchdog" for c in fake.calls)


def test_a_429_on_launch_ends_the_pass_and_holds_the_next_post_12s(monkeypatch, tmp_path, clock):
    cap = listing({"gpu_1x_h100_pcie": ["us-west-3"], "gpu_1x_h100_sxm5": ["us-east-1"]})
    fake = FakeLambda(clock, [cap], launches=[429, "ok"])
    _, r = run_start(monkeypatch, tmp_path, fake)
    posts = fake.posts()
    assert len(posts) == 2 and posts[1][3] - posts[0][3] >= ls.LAUNCH_GAP_S
    assert posts[1][2] == "gpu_1x_h100_pcie" and r["instance_id"] == "i-0"


def test_a_launch_that_timed_out_but_landed_is_adopted_not_doubled(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})], launches=["ok-but-timeout"])
    _, r = run_start(monkeypatch, tmp_path, fake)
    assert len(fake.posts()) == 1 and r["instance_id"] == "i-0" and len(fake.instances) == 1


def test_a_launch_with_unknown_outcome_stops_everything(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})], launches=[TimeoutError("x")])
    real = fake.api

    def api(method, path, body=None, timeout=60):
        if path == "/instances" and fake.posts():
            raise OSError("listing down")
        return real(method, path, body, timeout)
    fake.api = api
    with pytest.raises(ls.LaunchUnknown):
        run_start(monkeypatch, tmp_path, fake)
    r = json.load(open(tmp_path / "s" / "receipt.json"))
    assert "launch_unknown" in r and len(fake.posts()) == 1


def test_no_launch_while_six_instances_are_live(monkeypatch, tmp_path, clock, capsys):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})], live=6)
    with pytest.raises(SystemExit) as e:
        run_start(monkeypatch, tmp_path, fake, wait_capacity=3)
    assert e.value.code == 3 and not fake.posts()
    assert "6 GPU instances are live" in capsys.readouterr().out
    counts = [c[3] for c in fake.calls if c[1] == "/instances"]
    assert 3 <= len(counts) <= 5   # refreshed about once a minute during the wait, not once per poll


def test_the_instance_count_is_fresh_at_the_protected_launch(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing()] * 40 + [listing({"gpu_1x_h100_pcie": ["us-west-3"]})], live=2)
    run_start(monkeypatch, tmp_path, fake)
    kinds = [c[1] for c in fake.calls]
    post = kinds.index("/instance-operations/launch")
    assert kinds[post - 1] == "/instances" and kinds[post - 2] == "/instance-types"


def test_child_mode_keeps_the_old_path(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    monkeypatch.setattr(ls, "api", fake.api)
    spawned = []

    class Proc:
        pid = 1

        def poll(self):
            return None

    def fake_detached(cmd, log_path, handle=False):
        spawned.append(cmd)
        if "--ready-file" in cmd:
            with open(cmd[cmd.index("--ready-file") + 1], "w") as stream:
                json.dump(dict(ready=True, pid=1), stream)
        if "launch" in cmd:   # the old child writes the receipt once it launched
            json.dump({"instance_id": "i-9"}, open(tmp_path / "s" / "receipt.json", "w"))
        open(log_path, "a").close()
        return Proc() if handle else 1
    monkeypatch.setattr(launch, "detached", fake_detached)
    launch.start(start_args(tmp_path, launch_mode="child"))
    assert "--adopt" not in spawned[1] and not fake.posts()


# ------------------------------------------------------------------------------------------------ the session process
def test_adopt_runs_the_session_on_the_recorded_instance(monkeypatch, tmp_path):
    state = tmp_path / "s"
    state.mkdir()
    (state / "receipt.json").write_text(json.dumps(dict(instance_id="i-1", type="gpu_1x_h100_pcie", hourly_usd=3.29,
                                                        launch_requested_unix=T0, deadline_unix=T0 + 60,
                                                        termination_verified=False)))
    monkeypatch.setattr(ls, "api", lambda *a, **k: pytest.fail("adopt must not call the API before the session loop"))
    got = {}
    monkeypatch.setattr(ls, "run_session", lambda s, args: got.update(iid=s.r["instance_id"]))
    monkeypatch.setattr(sys, "argv", ["ls", "launch", "--job", str(tmp_path), "--state", str(state), "--setup", "x",
                                      "--run", "y", "--done-phase", "all_done", "--adopt"])
    ls.main()
    assert got == {"iid": "i-1"}


def test_adopt_refuses_without_an_open_instance(monkeypatch, tmp_path):
    args = argparse.Namespace(adopt=True, state=str(tmp_path / "s"))
    with pytest.raises(SystemExit, match="--adopt"):
        ls.launch(args)


def test_the_old_child_launch_still_tries_every_type_then_records_the_refusal(monkeypatch, tmp_path, clock):
    job = tmp_path / "job"
    job.mkdir()
    (job / "runner.py").write_text("print(1)\n")
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"], "gpu_1x_h100_sxm5": ["us-east-1"]})],
                      launches=[400, 400])
    monkeypatch.setattr(ls, "api", fake.api)
    args = argparse.Namespace(adopt=False, state=str(tmp_path / "s"), job=str(job), setup="x", run=["y"],
                              max_minutes=30, types=["gpu_1x_h100_pcie", "gpu_1x_h100_sxm5"], regions=None,
                              ssh_key="Lambda", allow_launch=True, experimental=True)
    with pytest.raises(SystemExit, match="launch failed"):
        ls.launch(args)
    assert len(fake.posts()) == 2
    assert json.load(open(tmp_path / "s" / "receipt.json"))["launch_error"] == "all regions refused"


def test_the_session_launch_itself_needs_the_approval_flag_and_named_types(monkeypatch, tmp_path):
    """`lambda_session launch` is the second way to start a GPU. It refuses, before any API call, without
    --allow-launch or without --types (it has no default type), and the core launcher passes both to it."""
    monkeypatch.setattr(ls, "api", lambda *a, **k: pytest.fail("a refused launch must not call the provider"))
    base = dict(adopt=False, state=str(tmp_path / "s"), job=str(tmp_path), setup="x", run=["y"], max_minutes=30,
                regions=None, ssh_key=None)
    with pytest.raises(SystemExit, match="--allow-launch"):
        ls.launch(argparse.Namespace(types=["gpu_1x_a10"], allow_launch=False, experimental=True, **base))
    with pytest.raises(SystemExit, match="--allow-launch"):
        ls.launch(argparse.Namespace(types=["gpu_1x_a10"], experimental=True, **base))             # a caller that never set the flag
    for types in (None, []):
        with pytest.raises(SystemExit, match="--types is required"):
            ls.launch(argparse.Namespace(types=types, allow_launch=True, experimental=True, **base))
    assert not os.path.exists(tmp_path / "s" / "receipt.json")
    monkeypatch.setattr(sys, "argv", ["ls", "launch", "--job", str(tmp_path), "--state", str(tmp_path / "s"),
                                      "--setup", "x", "--run", "y", "--done-phase", "all_done", "--types", "gpu_1x_a10", "--experimental"])
    with pytest.raises(SystemExit, match="--allow-launch"):                     # the command line too
        ls.main()
    import inspect
    assert '"launch", "--allow-launch"' in inspect.getsource(launch.start)      # the core launcher passes the flag on


def test_prebuilt_user_data_matches_a_fresh_boot_script(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "runner.py").write_text("print(1)\n")
    L = ls.Launcher(str(tmp_path / "s"), str(job), "setup", ["python runner.py scan"], 30, ["gpu_1x_h100_pcie"])
    assert L.user_data(T0) == ls.boot_script(None, "setup", ["python runner.py scan"],
                                             env={"INTERPLAB_DEADLINE_UNIX": round(T0, 1)}, blob=L.blob)
    import base64
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(L.blob)), mode="r:gz") as tar:
        assert tar.getnames() == ["runner.py"]
    assert "INTERPLAB_DEADLINE_UNIX=1800000000.0" in L.user_data(T0)


def test_price_ceiling_applies_to_actual_capacity_snapshot(monkeypatch, tmp_path, clock):
    cap = listing({"gpu_1x_h100_sxm5": ["us-east-1"]},
                  prices={"gpu_1x_a100_sxm4": 199, "gpu_1x_h100_pcie": 329,
                          "gpu_1x_h100_sxm5": 999})
    fake = FakeLambda(clock, [cap])
    with pytest.raises(SystemExit) as error:
        run_start(monkeypatch, tmp_path, fake, types=["gpu_1x_h100_sxm5"],
                  max_hourly_usd=4.29, wait_capacity=.1)
    assert error.value.code == 3 and not fake.posts()


def test_fresh_slot_blocks_stale_five_instance_count(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_sxm5": ["us-east-1"]})], live=5)
    original = fake.api
    counts = []
    def api(method, path, body=None, timeout=60):
        if path == "/instances":
            counts.append(1)
            if len(counts) > 1:
                fake.live = 6
        return original(method, path, body, timeout)
    fake.api = api
    with pytest.raises(SystemExit):
        run_start(monkeypatch, tmp_path, fake, wait_capacity=.1)
    assert len(counts) >= 2 and not fake.posts()


@pytest.mark.parametrize("pending", [True, False])
def test_slot_counts_unlisted_success_and_uncertain_launch(tmp_path, pending):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir(); second.mkdir()
    path = str(tmp_path / "slots.json")
    rows = [dict(id=str(i), status="active") for i in range(5)]
    with launch.launch_slot(str(first), 6, read=lambda: rows, path=path) as allowed:
        assert allowed
        receipt = dict(launch_pending=True, launch_unknown="timed out") if pending else dict(instance_id="sixth")
        (first / "receipt.json").write_text(json.dumps(receipt))
        # A concurrent waiter cannot enter the same count/POST transaction.
        with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as concurrent:
            assert not concurrent
    with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as allowed:
        assert not allowed
    (first / "receipt.json").write_text(json.dumps(dict(termination_verified=True)))
    with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as allowed:
        assert allowed


def test_visible_reserved_instance_is_not_double_counted(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir(); second.mkdir()
    path = str(tmp_path / "slots.json")
    rows = [dict(id=str(i), status="active") for i in range(4)]
    with launch.launch_slot(str(first), 6, read=lambda: rows, path=path) as allowed:
        assert allowed
        (first / "receipt.json").write_text(json.dumps(dict(instance_id="fifth")))
    rows.append(dict(id="fifth", status="active"))
    with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as allowed:
        assert allowed
    # A later incomplete listing cannot forget the still-open first receipt.
    rows[:] = [dict(id=str(i), status="active") for i in range(5)]
    with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as allowed:
        assert not allowed


def test_child_provisional_reservation_holds_a_slot(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir(); second.mkdir()
    path = str(tmp_path / "slots.json")
    rows = [dict(id=str(i), status="active") for i in range(5)]
    with launch.launch_slot(str(first), 6, read=lambda: rows, path=path) as allowed:
        assert allowed
        (first / "receipt.json").write_text(json.dumps(dict(launch_reserved=True)))
    with launch.launch_slot(str(second), 6, read=lambda: rows, path=path) as allowed:
        assert not allowed


def test_slow_fresh_slot_read_does_not_extend_free_wait(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_sxm5": ["us-east-1"]})])
    original = fake.api
    counts = []
    def api(method, path, body=None, timeout=60):
        if path == "/instances":
            counts.append(1)
            if len(counts) > 1:
                clock.sleep(30)
        return original(method, path, body, timeout)
    fake.api = api
    with pytest.raises(SystemExit) as error:
        run_start(monkeypatch, tmp_path, fake, wait_capacity=.1)
    assert error.value.code == 3 and not fake.posts()
    receipt = json.loads((tmp_path / "s" / "receipt.json").read_text())
    assert not receipt["launch_pending"] and not receipt["billing_unknown"]


def test_slot_fails_closed_when_fresh_instance_read_fails(tmp_path):
    def unavailable():
        raise OSError("account listing unavailable")
    with launch.launch_slot(str(tmp_path / "session"), 6, read=unavailable,
                            path=str(tmp_path / "slots.json")) as allowed:
        assert not allowed


def test_exited_child_before_post_releases_provisional_slot_and_watchdog(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing()])
    monkeypatch.setattr(ls, "api", fake.api)
    stopped = []
    class Guard:
        pid = 42
        def poll(self): return None
        def terminate(self): stopped.append(True)
    class Exited:
        pid = 43
        def poll(self): return 2
    def spawn(cmd, log_path, handle=False):
        open(log_path, "a").close()
        if "--ready-file" in cmd:
            with open(cmd[cmd.index("--ready-file") + 1], "w") as stream:
                json.dump(dict(pid=42, ready=True), stream)
            return Guard()
        return Exited()
    monkeypatch.setattr(launch, "detached", spawn)
    with pytest.raises(SystemExit) as error:
        launch.start(start_args(tmp_path, launch_mode="child", wait_capacity=0))
    assert error.value.code == 2 and stopped == [True] and not fake.posts()
    assert not (tmp_path / "s" / "receipt.json").exists()


def test_the_session_loop_rides_out_a_proxy_refusal_instead_of_terminating(monkeypatch, tmp_path):
    """One proxy 403 on the instance listing must not end a session and terminate a booted host."""
    import urllib.error
    state = tmp_path / "s"
    state.mkdir()
    now = [1000.0]
    monkeypatch.setattr(ls.time, "time", lambda: now[0])
    monkeypatch.setattr(ls.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    s = ls.Session(str(state))
    s.r.update(instance_id="i-1", deadline_unix=now[0] + 3600)
    s.save()
    calls = {"n": 0}

    def find():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise urllib.error.URLError(OSError("Tunnel connection failed: 403 Forbidden"))
        raise RuntimeError("stop the loop here")

    monkeypatch.setattr(s, "find", find)
    ended = []
    monkeypatch.setattr(s, "terminate", lambda why: ended.append(why))
    args = argparse.Namespace(upload=[], endpoint_wait=600, done_phase="all_done", fail_phase=[], stop_on_error=False,
                              fetch=[], state=str(state))
    with pytest.raises(RuntimeError, match="stop the loop"):
        ls.run_session(s, args)
    assert calls["n"] == 4 and ended == ["stopped_early"]


def test_the_session_loop_gives_up_after_a_long_outage(monkeypatch, tmp_path):
    import urllib.error
    state = tmp_path / "s"
    state.mkdir()
    now = [1000.0]
    monkeypatch.setattr(ls.time, "time", lambda: now[0])
    monkeypatch.setattr(ls.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    s = ls.Session(str(state))
    s.r.update(instance_id="i-1", deadline_unix=now[0] + 7200)
    s.save()

    def find():
        raise urllib.error.URLError(OSError("Tunnel connection failed: 403 Forbidden"))

    monkeypatch.setattr(s, "find", find)
    monkeypatch.setattr(s, "terminate", lambda why: None)
    args = argparse.Namespace(upload=[], endpoint_wait=600, done_phase="all_done", fail_phase=[], stop_on_error=False,
                              fetch=[], state=str(state))
    with pytest.raises(urllib.error.URLError):
        ls.run_session(s, args)
    assert now[0] - 1000.0 > ls.NET_DOWN_MAX_S


def test_real_http_answers_are_not_treated_as_transient():
    import urllib.error
    assert not ls.transient_net_error(urllib.error.HTTPError("u", 401, "no", None, None))
    assert ls.transient_net_error(urllib.error.HTTPError("u", 503, "busy", None, None))
    assert ls.transient_net_error(urllib.error.URLError(OSError("Tunnel connection failed: 403 Forbidden")))
    assert not ls.transient_net_error(RuntimeError("x"))


# ------------------------------------------------------------------------------------------------ the launch gate
def test_start_refuses_without_allow_launch_and_touches_nothing(monkeypatch, tmp_path):
    """A paid launch needs ``--allow-launch``: no API call, no session folder content, no process."""
    def no_api(*a, **k):
        raise AssertionError("the refused launch called the API")

    def no_spawn(*a, **k):
        raise AssertionError("the refused launch started a process")
    monkeypatch.setattr(ls, "api", no_api)
    monkeypatch.setattr(launch, "detached", no_spawn)
    for kw in (dict(allow_launch=False), dict(allow_launch=None)):
        with pytest.raises(SystemExit, match="--allow-launch"):
            launch.start(start_args(tmp_path, **kw))
    a = start_args(tmp_path)
    del a.allow_launch                       # a caller that never set the flag is refused too
    with pytest.raises(SystemExit, match="--allow-launch"):
        launch.start(a)
    assert not (tmp_path / "s").exists()


def test_the_command_line_flag_reaches_start(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(launch, "start", lambda a: seen.append(a.allow_launch))
    base = ["launch", "start", "--experimental", "--spec", "x.json", "--session", str(tmp_path / "s"), "--types", "gpu_1x_a10"]
    monkeypatch.setattr(sys, "argv", base)
    launch.main()
    monkeypatch.setattr(sys, "argv", base + ["--allow-launch"])
    launch.main()
    assert seen == [False, True]


def test_the_command_line_has_no_default_instance_type(monkeypatch, tmp_path, capsys):
    """A launch never takes a type, and so a price, that nobody named."""
    monkeypatch.setattr(launch, "start", lambda a: pytest.fail("start must not run"))
    monkeypatch.setattr(sys, "argv", ["launch", "start", "--allow-launch", "--experimental", "--spec", "x.json", "--session", str(tmp_path / "s")])
    with pytest.raises(SystemExit) as e:
        launch.main()
    assert e.value.code == 2 and "--types" in capsys.readouterr().err
    assert not hasattr(launch, "DEFAULT_TYPES")


def test_start_with_allow_launch_runs_the_launch(monkeypatch, tmp_path, clock):
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    spawned, receipt = run_start(monkeypatch, tmp_path, fake, types=["gpu_1x_h100_pcie"])
    assert receipt["instance_id"] and len(fake.posts()) == 1


FAKE_KEY = "not-a-real-key-" + "0123456789abcdef" * 2         # the value a key variable holds in these tests


def key_cases(tmp_path):
    """One launch for each way a key could ride along: (what the refusal must name, the start arguments)."""
    def holding(name):
        path = tmp_path / name
        path.write_text("first line\ntoken = " + FAKE_KEY + "\n")
        return str(path)
    return [("--setup", dict(setup="pip install x && login --token " + FAKE_KEY)),
            ("--run", dict(run=["python job.py --key " + FAKE_KEY])),
            ("extra.py", dict(file=[holding("extra.py")])),
            ("notes.txt", dict(upload=[holding("notes.txt")])),
            ("weights.bin", dict(upload_binary=[holding("weights.bin")]))]


@pytest.mark.parametrize("case", range(5))
def test_the_launcher_refuses_a_key_in_a_command_or_a_file_before_any_call(monkeypatch, tmp_path, clock, case):
    """A shell fills in `$HF_TOKEN` before the launcher starts, so a setup line written with the variable arrives
    holding the value. The launcher names the place and the variable, never the value, and rents nothing."""
    monkeypatch.setenv("HF_TOKEN", FAKE_KEY)
    where, kw = key_cases(tmp_path)[case]
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    with pytest.raises(SystemExit) as e:
        run_start(monkeypatch, tmp_path, fake, **kw)
    said = str(e.value)
    assert "refused" in said and where in said and "holds the value of HF_TOKEN" in said
    assert FAKE_KEY not in said, "the refusal must not print the key"
    assert fake.calls == [] and not os.path.exists(tmp_path / "s" / "receipt.json")


def test_the_launcher_refuses_text_shaped_like_a_key_even_when_no_key_is_set(monkeypatch, tmp_path, clock):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    shaped = "hf_" + "a" * 34
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    with pytest.raises(SystemExit) as e:
        run_start(monkeypatch, tmp_path, fake, setup="export HF_TOKEN=" + shaped)
    assert "--setup: matches key pattern" in str(e.value) and shaped not in str(e.value) and fake.calls == []


def test_a_launch_with_the_same_key_set_but_not_sent_still_goes(monkeypatch, tmp_path, clock):
    monkeypatch.setenv("HF_TOKEN", FAKE_KEY)
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    clean = tmp_path / "data.jsonl"
    clean.write_text('{"text": "no key here"}\n')
    _, r = run_start(monkeypatch, tmp_path, fake, setup="pip install x", upload=[str(clean)])
    assert len(fake.posts()) == 1 and r["launch_requested_unix"]


def test_a_key_that_crosses_two_pieces_of_a_large_file_is_found(tmp_path):
    """Uploaded files are read in pieces (a checkpoint can be many gigabytes): a key split by a piece's edge counts."""
    from interplab.infra import gpu_session
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * 50 + FAKE_KEY.encode() + b"y" * 300)
    env = {"HF_TOKEN": FAKE_KEY}
    for chunk in (64, 70, 4096):                               # the key starts at byte 50: split by the 64 and 70 edges
        got = gpu_session.file_key_problems(str(path), [], ["HF_TOKEN", "LAMBDA_CLOUD_API"], env, chunk=chunk, overlap=8)
        assert got == ["big.bin: holds the value of HF_TOKEN"], (chunk, got)
    shaped = tmp_path / "shaped.txt"
    shaped.write_bytes(b"z" * 60 + b"hf_" + b"a" * 34 + b"\n")
    assert gpu_session.file_key_problems(str(shaped), ["hf_[A-Za-z0-9]{30,}"], [], {}, chunk=64, overlap=64) == \
        ["shaped.txt: matches key pattern hf_[A-Za-z0-9]{30,}"]
    assert gpu_session.file_key_problems(str(path), ["hf_[A-Za-z0-9]{30,}"], ["HF_TOKEN"], {"HF_TOKEN": "short"}) == []
    assert gpu_session.text_key_problems("--run", "python job.py " + FAKE_KEY, [], ["HF_TOKEN"], env) == \
        ["--run: holds the value of HF_TOKEN"]


def test_an_upload_that_is_not_a_file_yet_stops_the_launch(monkeypatch, tmp_path, clock):
    """It could not be checked for keys, and the host would wait for it while it bills."""
    fake = FakeLambda(clock, [listing({"gpu_1x_h100_pcie": ["us-west-3"]})])
    with pytest.raises(SystemExit) as e:
        run_start(monkeypatch, tmp_path, fake, upload=[str(tmp_path / "not_written_yet.jsonl")])
    assert "not_written_yet.jsonl: the upload file does not exist" in str(e.value) and fake.calls == []


def test_the_session_launch_itself_runs_the_same_key_check(monkeypatch, tmp_path):
    """`lambda_session launch` started by hand checks its job folder, commands and uploads too, before any API call."""
    monkeypatch.setattr(ls, "api", lambda *a, **k: pytest.fail("a refused launch must not call the provider"))
    monkeypatch.setenv("LAMBDA_CLOUD_API", FAKE_KEY)
    job = tmp_path / "job"
    job.mkdir()
    (job / "runner.py").write_text("print(1)\n")
    base = dict(adopt=False, allow_launch=True, experimental=True, types=["gpu_1x_a10"], state=str(tmp_path / "s"), job=str(job),
                max_minutes=30, regions=None, ssh_key=None)
    with pytest.raises(SystemExit, match="--setup: holds the value of LAMBDA_CLOUD_API"):
        ls.launch(argparse.Namespace(setup="curl -H 'key: " + FAKE_KEY + "' x", run=["y"], **base))
    with pytest.raises(SystemExit, match="--run: holds the value of LAMBDA_CLOUD_API"):
        ls.launch(argparse.Namespace(setup="true", run=["y", "z " + FAKE_KEY], **base))
    (job / "env.sh").write_text("export LAMBDA_CLOUD_API=" + FAKE_KEY + "\n")
    with pytest.raises(SystemExit, match="env.sh: holds the value of LAMBDA_CLOUD_API") as e:
        ls.launch(argparse.Namespace(setup="true", run=["y"], **base))
    assert FAKE_KEY not in str(e.value) and not os.path.exists(tmp_path / "s" / "receipt.json")
