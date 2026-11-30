"""No-network cases for the cost-cap controller (interplab/infra/attach_controller.py): booting host, a session closed
by another writer, and the cap deadline on a live host."""
import json
import sys

import pytest

from interplab.infra import attach_controller as ac
from interplab.infra import lambda_session as ls

IID = "i-ctl"
START = 1000.0
CAP_DEADLINE = START + 1.5 / 3.0 * 3600   # --max-usd 1.5 at 3 USD/h: 30 minutes, before the receipt's 60


class Host:
    """A fake Lambda account and clock. ``step(host)`` runs before every listing, so a test can change the world."""

    def __init__(self, tmp_path, monkeypatch, step):
        self.state = str(tmp_path / "session")
        self.now = START
        self.inst = {"id": IID, "status": "booting"}
        self.posts = []
        self.jgets = []
        self.polls = 0
        self.step = step
        ls.Session(self.state).update(name="interplab-x", type="gpu", hourly_usd=3.0, launch_requested_unix=START,
                                      deadline_unix=START + 3600, termination_verified=False, instance_id=IID)
        monkeypatch.setattr(ls, "api", self.api)
        monkeypatch.setattr(ac.time, "time", lambda: self.now)
        monkeypatch.setattr(ac.time, "sleep", self.sleep)
        monkeypatch.setattr(ls, "jget", self.jget)
        monkeypatch.setattr(ls, "jlist", lambda j: ["status.json", "x.bin"])

    def sleep(self, s):
        self.now += s
        if self.now > START + 7200:
            pytest.fail("controller still looping two hours after launch")

    def api(self, method, path, body=None, timeout=60):
        if method == "GET":
            self.polls += 1
            self.step(self)
            return {"data": [self.inst] if self.inst else []}
        self.posts.append((self.now, path, body))
        if self.inst:
            self.inst = dict(self.inst, status="terminated")
        return {}

    def jget(self, j, rel, binary=False, timeout=300):
        self.jgets.append(rel)
        return json.dumps({"phase": self.inst.get("phase", "running")}).encode()

    def close_elsewhere(self, **fields):
        """What the launcher's lambda_session terminate() leaves behind after a normal close."""
        self.inst = None
        ls.Session(self.state).update(terminate_accepted=True, terminate_reason="completed", **fields)

    def boot(self):
        self.inst = dict(self.inst, status="active", jupyter_url="https://h.example/lab", jupyter_token="t")

    def receipt(self):
        return ls.Session(self.state).r

    def run(self, monkeypatch, *extra):
        monkeypatch.setattr(sys, "argv", ["attach_controller", self.state, "all_done", "--max-usd", "1.5", *extra])
        ac.main()


def test_booting_host_without_jupyter_waits_quietly(tmp_path, monkeypatch, capsys):
    def step(h):   # no Jupyter URL for ten minutes, then the launcher closes the session
        if h.now >= START + 600:
            h.close_elsewhere(termination_verified=True)
    h = Host(tmp_path, monkeypatch, step)
    h.run(monkeypatch)
    out = capsys.readouterr().out
    assert "poll error" not in out and out.count("waiting for Jupyter") == 1
    assert h.jgets == [] and h.posts == [] and h.polls > 20


def test_closed_session_exits_promptly_without_terminating(tmp_path, monkeypatch, capsys):
    def step(h):   # boots, runs, then the launcher fetches and closes it (receipt termination_verified, unlisted)
        if h.now >= START + 300 and h.inst and "jupyter_url" not in h.inst:
            h.boot()
        if h.now >= START + 900 and h.inst:
            h.close_elsewhere(termination_verified=True)
            h.closed_at = h.now
    h = Host(tmp_path, monkeypatch, step)
    h.run(monkeypatch)
    out = capsys.readouterr().out
    assert h.now - h.closed_at <= 20 and "session closed elsewhere" in out
    assert h.posts == [] and h.receipt()["terminate_reason"] == "completed"   # the launcher's record stays as written
    assert "retrieved" not in out and "poll error" not in out


def test_accepted_terminate_and_unlisted_instance_counts_as_closed(tmp_path, monkeypatch, capsys):
    def step(h):
        if h.inst and "jupyter_url" not in h.inst:
            h.boot()
        if h.now >= START + 600 and h.inst:
            h.close_elsewhere()   # accepted, not yet verified by the closer
    h = Host(tmp_path, monkeypatch, step)
    h.run(monkeypatch)
    assert h.now <= START + 640 and h.posts == [] and not h.receipt()["termination_verified"]
    assert "session closed elsewhere" in capsys.readouterr().out


def test_unlisted_instance_without_accepted_terminate_keeps_waiting(tmp_path, monkeypatch):
    """Listing absence alone is not a close (it happens just after launch): the cap deadline still ends the session."""
    h = Host(tmp_path, monkeypatch, lambda h: setattr(h, "inst", None))
    h.run(monkeypatch)
    assert CAP_DEADLINE - 240 < h.posts[0][0] <= CAP_DEADLINE - 220
    assert h.receipt()["termination_verified"] and h.receipt()["terminate_reason"] == "stopped_at_deadline"


def test_alive_host_past_cap_deadline_is_retrieved_and_terminated(tmp_path, monkeypatch, capsys):
    def step(h):
        if h.inst and "jupyter_url" not in h.inst and h.inst["status"] != "terminated":
            h.boot()
    h = Host(tmp_path, monkeypatch, step)
    monkeypatch.setattr(ac, "PATS", ["status.json"])
    h.run(monkeypatch)
    out = capsys.readouterr().out
    assert "deadline approaching" in out and "retrieved status.json" in out
    assert len(h.posts) == 1 and CAP_DEADLINE - 240 < h.posts[0][0] <= CAP_DEADLINE - 220
    r = h.receipt()
    assert r["termination_verified"] and r["terminate_reason"] == "stopped_at_deadline"


def test_done_phase_still_retrieves_and_terminates(tmp_path, monkeypatch, capsys):
    def step(h):
        if h.inst and "jupyter_url" not in h.inst and h.inst["status"] != "terminated":
            h.boot()
        if h.now >= START + 600 and h.inst and h.inst["status"] != "terminated":
            h.inst["phase"] = "all_done"
    h = Host(tmp_path, monkeypatch, step)
    h.run(monkeypatch)
    assert "done phase reached" in capsys.readouterr().out
    assert len(h.posts) == 1 and h.receipt()["terminate_reason"] == "completed"


@pytest.mark.parametrize("fields", [dict(hourly_usd=0), dict(hourly_usd=None), dict(launch_requested_unix=None)])
def test_a_receipt_without_a_price_does_not_kill_the_controller(tmp_path, monkeypatch, capsys, fields):
    """The cost deadline needs a price and a launch time. Without them the controller once crashed at start, before
    it could ever terminate the host. Now it says so and still ends the host at the session's own deadline."""
    def step(h):
        if h.inst and "jupyter_url" not in h.inst and h.inst["status"] != "terminated":
            h.boot()
    h = Host(tmp_path, monkeypatch, step)
    ls.Session(h.state).update(**fields)
    monkeypatch.setattr(ac, "PATS", ["status.json"])
    h.run(monkeypatch)
    out = capsys.readouterr().out
    assert "the cost cap cannot be applied" in out and "deadline approaching" in out
    assert len(h.posts) == 1 and START + 3600 - 240 < h.posts[0][0] <= START + 3600      # the receipt's deadline
    assert h.receipt()["termination_verified"]


def test_cost_deadline_is_time_times_price_from_the_launch_request():
    assert ac.cost_deadline(dict(hourly_usd=3.0, launch_requested_unix=START), 1.5) == CAP_DEADLINE
    for bad in (dict(), dict(hourly_usd=3.0), dict(hourly_usd=-1, launch_requested_unix=START),
                dict(hourly_usd="3", launch_requested_unix=START), dict(hourly_usd=float("nan"), launch_requested_unix=START)):
        assert ac.cost_deadline(bad, 1.5) is None
